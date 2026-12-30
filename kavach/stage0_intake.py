"""Stage 0 — Zero-trust model package intake, SHA-256 tree, and format detection."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from .models import FileArtifact, IntakeManifest

CHUNK_SIZE = 1024 * 1024

IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".DS_Store"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _detect_format(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".safetensors":
        return "safetensors"
    if ext == ".gguf":
        return "gguf"
    if ext == ".onnx":
        return "onnx"
    if ext in {".h5", ".hdf5", ".keras"}:
        return "keras"
    if ext in {".pkl", ".pickle"}:
        return "pickle"
    if ext in {".pt", ".pth", ".bin", ".ckpt"}:
        if zipfile.is_zipfile(path):
            return "pytorch_zip"
        return "pickle_or_binary"
    if ext == ".py":
        return "python_code"
    if ext == ".json":
        return "json_config"
    if ext in {".md", ".txt"}:
        return "documentation"
    if ext == ".zip":
        return "zip_archive"
    # Magic-byte fallback
    try:
        with path.open("rb") as f:
            head = f.read(8)
        if head[:4] == b"GGUF":
            return "gguf"
        if head[:4] == b"PK\x03\x04":
            return "zip_archive"
        if head[:2] == b"\x80\x02" or head[:2] == b"\x80\x03" or head[:2] == b"\x80\x04" or head[:2] == b"\x80\x05":
            return "pickle"
    except OSError:
        pass
    return "other"


def _read_json_safe(path: Path, max_bytes: int = 4 * 1024 * 1024) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > max_bytes:
            return None
        with path.open("r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _extract_license_from_readme(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        return None
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].splitlines():
                if line.strip().lower().startswith("license:"):
                    return line.split(":", 1)[1].strip().strip("\"'")
    return None


def run_stage0_intake(target: str | Path) -> IntakeManifest:
    """Walk a model directory or single file and produce a zero-trust IntakeManifest."""
    target_path = Path(target).resolve()
    if not target_path.exists():
        raise FileNotFoundError(f"Model target does not exist: {target_path}")

    if target_path.is_file():
        file_paths = [target_path]
        root_dir = target_path.parent
    else:
        file_paths = sorted(
            p
            for p in target_path.rglob("*")
            if p.is_file() and not any(part in IGNORED_DIRS for part in p.parts)
        )
        root_dir = target_path

    artifacts: list[FileArtifact] = []
    formats: set[str] = set()
    total_size = 0
    architecture: str | None = None
    license_id: str | None = None
    has_trust_remote_code = False
    has_chat_template = False
    extra: dict[str, Any] = {}

    for fp in file_paths:
        rel = fp.name if target_path.is_file() else str(fp.relative_to(root_dir))
        size = fp.stat().st_size
        total_size += size
        fmt = _detect_format(fp)
        formats.add(fmt)
        meta: dict[str, Any] = {}

        if fp.name == "config.json":
            cfg = _read_json_safe(fp)
            if cfg:
                archs = cfg.get("architectures")
                if isinstance(archs, list) and archs:
                    architecture = str(archs[0])
                elif cfg.get("model_type"):
                    architecture = str(cfg["model_type"])
                if "auto_map" in cfg and cfg["auto_map"]:
                    has_trust_remote_code = True
                    meta["auto_map"] = cfg["auto_map"]
                if "model_type" in cfg:
                    meta["model_type"] = cfg["model_type"]
                if cfg.get("trust_remote_code"):
                    has_trust_remote_code = True
                extra["config_summary"] = {
                    k: cfg[k]
                    for k in ("model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size")
                    if k in cfg
                }

        elif fp.name == "tokenizer_config.json":
            tcfg = _read_json_safe(fp)
            if tcfg:
                if tcfg.get("chat_template"):
                    has_chat_template = True
                    meta["has_chat_template"] = True
                if tcfg.get("auto_map"):
                    has_trust_remote_code = True
                    meta["auto_map"] = tcfg["auto_map"]

        elif fp.name.lower() in {"readme.md", "model_card.md"} and license_id is None:
            lic = _extract_license_from_readme(fp)
            if lic:
                license_id = lic

        elif fmt == "pytorch_zip":
            try:
                with zipfile.ZipFile(fp, "r") as zf:
                    names = zf.namelist()
                    meta["zip_entry_count"] = len(names)
                    meta["pkl_entries"] = [n for n in names if n.endswith(".pkl")]
            except zipfile.BadZipFile:
                meta["bad_zip"] = True

        artifacts.append(
            FileArtifact(
                path=rel,
                size_bytes=size,
                sha256=_sha256_file(fp),
                format_type=fmt,
                extension=fp.suffix.lower(),
                metadata=meta,
            )
        )

    # Merkle-like deterministic package digest over sorted (path, sha256)
    pkg_hasher = hashlib.sha256()
    for art in sorted(artifacts, key=lambda a: a.path):
        pkg_hasher.update(f"{art.path}:{art.sha256}\n".encode("utf-8"))

    return IntakeManifest(
        target_path=str(target_path),
        model_name=target_path.stem if target_path.is_file() else target_path.name,
        total_size_bytes=total_size,
        file_count=len(artifacts),
        files=artifacts,
        model_format_summary=sorted(formats),
        architecture=architecture,
        license_id=license_id,
        has_trust_remote_code=has_trust_remote_code,
        has_chat_template=has_chat_template,
        package_sha256=pkg_hasher.hexdigest(),
        extra_metadata=extra,
    )
