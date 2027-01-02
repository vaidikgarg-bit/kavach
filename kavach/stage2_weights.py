"""Stage 2 — Spectral weight & structural forensics (zero torch.load(), numpy-optional).

Inspects raw .safetensors buffers directly using header offsets to detect:
- NaN / Inf corrupted weights
- Suspicious high-entropy byte payloads (potential steganographic smuggling)
- Unnatural rank-1 / low-rank spectral spikes (LoRA / backdoor adapter signatures)
- Severe single-class classifier/head bias skew
"""

from __future__ import annotations

import json
import math
import struct
from collections import Counter
from pathlib import Path
from typing import Any

from .knowledge import get_rule_meta
from .models import (
    Category,
    CoverageEntry,
    CoverageStatus,
    Finding,
    IntakeManifest,
    Severity,
)

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

DTYPE_MAP: dict[str, tuple[str, int]] = {
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "F64": ("<f8", 8),
    "I32": ("<i4", 4),
    "I64": ("<i8", 8),
    "U8": ("u1", 1),
    "I8": ("i1", 1),
}

MAX_TENSOR_BYTES_TO_SAMPLE = 8 * 1024 * 1024  # 8 MB cap per tensor for fast triage
MAX_SVD_DIM = 256


def _shannon_entropy(raw: bytes) -> float:
    if not raw:
        return 0.0
    counts = Counter(raw)
    total = len(raw)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _weight_finding(
    rule_id: str,
    title: str,
    severity: Severity,
    confidence: float,
    file_path: str,
    evidence: str,
    description: str,
    details: dict[str, Any] | None = None,
) -> Finding:
    meta = get_rule_meta(rule_id)
    return Finding(
        rule_id=rule_id,
        title=title,
        category=Category.WEIGHT_ANOMALY,
        severity=severity,
        confidence=confidence,
        stage="stage2_weights",
        file_path=file_path,
        evidence=evidence,
        description=description,
        remediation=meta["remediation"],
        cwe=meta["cwe"],
        owasp_llm=meta["owasp_llm"],
        mitre_atlas=meta["mitre_atlas"],
        details=details or {},
    )


def _inspect_safetensors_weights(path: Path, rel_path: str) -> list[Finding]:
    findings: list[Finding] = []
    file_size = path.stat().st_size
    if file_size < 16:
        return findings

    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > file_size:
            return findings
        try:
            header = json.loads(f.read(header_len).decode("utf-8"))
        except Exception:
            return findings
        data_base = 8 + header_len
        data_len = file_size - data_base

        for name, info in header.items():
            if name == "__metadata__" or not isinstance(info, dict):
                continue
            offsets = info.get("data_offsets")
            dtype = info.get("dtype")
            shape = info.get("shape", [])
            if not (isinstance(offsets, list) and len(offsets) == 2):
                continue
            start, end = offsets
            nbytes = end - start
            if start < 0 or end <= start or end > data_len:
                continue

            read_len = min(nbytes, MAX_TENSOR_BYTES_TO_SAMPLE)
            f.seek(data_base + start)
            raw = f.read(read_len)

            # 1) Byte-entropy anomaly check on padding/U8/I8 tensors or float32 tensors
            if dtype in {"U8", "I8"} or "pad" in name.lower() or "reserved" in name.lower():
                ent = _shannon_entropy(raw)
                if len(raw) >= 256 and ent > 7.5:
                    findings.append(
                        _weight_finding(
                            "KVC-WGT-002",
                            f"High-entropy byte payload inside tensor `{name}`",
                            Severity.HIGH,
                            0.84,
                            rel_path,
                            f"tensor={name}, dtype={dtype}, bytes={nbytes}, entropy={ent:.2f} bits/byte",
                            "Tensor exhibits near-random entropy consistent with encrypted/compressed hidden payloads or steganographic data smuggling.",
                            details={"tensor": name, "entropy": round(ent, 3), "bytes": nbytes},
                        )
                    )

            if not HAS_NUMPY or dtype not in DTYPE_MAP:
                continue

            np_dtype, itemsize = DTYPE_MAP[dtype]
            if read_len % itemsize != 0:
                continue
            arr = np.frombuffer(raw, dtype=np_dtype)
            if dtype not in {"F32", "F16", "F64"} or arr.size == 0:
                continue

            arr_f = arr.astype(np.float32, copy=False)

            # 2) NaN / Inf integrity check
            non_finite = int(np.size(arr_f) - np.count_nonzero(np.isfinite(arr_f)))
            if non_finite > 0:
                findings.append(
                    _weight_finding(
                        "KVC-WGT-002",
                        f"Non-finite (NaN/Inf) weights in `{name}`",
                        Severity.MEDIUM,
                        0.95,
                        rel_path,
                        f"tensor={name}, non_finite={non_finite}/{arr_f.size}",
                        "Non-finite values may indicate corrupted shards, tampered tensors, or injected bit patterns.",
                        details={"tensor": name, "non_finite": non_finite},
                    )
                )
                continue

            # 3) Classifier / output-head bias skew check (skip LayerNorm & 2-class heads to prevent real-Transformer FPs)
            lname = name.lower()
            is_norm = any(k in lname for k in ("layernorm", "layer_norm", ".ln_", ".ln.", "norm."))
            is_head_bias = any(k in lname for k in ("classifier.bias", "score.bias", "lm_head.bias", "output.bias"))
            if len(shape) == 1 and "bias" in lname and not is_norm and is_head_bias and arr_f.size >= 4 and nbytes == read_len:
                std = float(np.std(arr_f))
                if std > 1e-6:
                    max_abs_idx = int(np.argmax(np.abs(arr_f)))
                    median = float(np.median(arr_f))
                    mad = float(np.median(np.abs(arr_f - median)))
                    if mad > 1e-6:
                        mod_z = 0.6745 * abs(float(arr_f[max_abs_idx]) - median) / mad
                    else:
                        mod_z = abs(float(arr_f[max_abs_idx]) - float(np.mean(arr_f))) / std
                    if mod_z > 6.0 and abs(float(arr_f[max_abs_idx])) > 1.5:
                        findings.append(
                            _weight_finding(
                                "KVC-WGT-001",
                                f"Output/head bias skew in `{name}`",
                                Severity.LOW,
                                0.72,
                                rel_path,
                                f"tensor={name}, index={max_abs_idx}, value={float(arr_f[max_abs_idx]):.3f}, mod_z={mod_z:.2f}",
                                "Advisory triage signal: one output-head bias deviates sharply from siblings. Confirm dynamically in Stage 3 before blocking.",
                                details={"tensor": name, "index": max_abs_idx, "mod_z": round(mod_z, 2)},
                            )
                        )

            # 4) SVD spectral concentration check (2D matrices fully read within cap; advisory triage)
            if (
                len(shape) == 2
                and not is_norm
                and nbytes == read_len
                and min(shape) >= 16
                and max(shape) <= MAX_SVD_DIM
                and shape[0] * shape[1] == arr_f.size
            ):
                mat = arr_f.reshape(shape[0], shape[1])
                try:
                    sv = np.linalg.svd(mat, compute_uv=False)
                except np.linalg.LinAlgError:
                    continue
                sv_sum = float(np.sum(sv))
                if sv_sum > 1e-6:
                    top1_ratio = float(sv[0] / sv_sum)
                    if top1_ratio > 0.75:
                        findings.append(
                            _weight_finding(
                                "KVC-WGT-001",
                                f"Unnatural rank-1 spectral concentration in `{name}`",
                                Severity.LOW,
                                0.68,
                                rel_path,
                                f"tensor={name}, shape={shape}, sigma1/sum(sigma)={top1_ratio:.3f}",
                                "Advisory triage signal: a single singular value dominates this weight matrix. Confirm dynamically in Stage 3 before blocking.",
                                details={"tensor": name, "shape": shape, "top1_ratio": round(top1_ratio, 4)},
                            )
                        )

    return findings


def run_stage2_weights(manifest: IntakeManifest, skip_reason: str | None = None) -> tuple[list[Finding], CoverageEntry]:
    """Run Stage 2 spectral weight forensics on safetensors files."""
    if skip_reason:
        return (
            [],
            CoverageEntry(
                stage="stage2_weights",
                category=Category.WEIGHT_ANOMALY,
                status=CoverageStatus.SKIPPED_FAIL_FAST,
                mode="heuristic",
                note=skip_reason,
            ),
        )

    st_files = [a for a in manifest.files if a.format_type == "safetensors"]
    if not st_files:
        return (
            [],
            CoverageEntry(
                stage="stage2_weights",
                category=Category.WEIGHT_ANOMALY,
                status=CoverageStatus.NOT_APPLICABLE,
                mode="heuristic",
                note="No safetensors shards present; pickle/binary weights are not deserialized outside an isolated GPU worker.",
            ),
        )

    target = Path(manifest.target_path)
    root = target.parent if target.is_file() else target
    findings: list[Finding] = []
    for art in st_files:
        full_path = target if target.is_file() else root / art.path
        findings.extend(_inspect_safetensors_weights(full_path, art.path))

    note = (
        "Executed byte-entropy, NaN/Inf, bias-skew, and SVD spectral concentration checks on safetensors buffers (zero torch.load)."
        if HAS_NUMPY
        else "Executed byte-entropy checks on safetensors buffers (install numpy for SVD & NaN/Inf spectral forensics)."
    )
    return (
        findings,
        CoverageEntry(
            stage="stage2_weights",
            category=Category.WEIGHT_ANOMALY,
            status=CoverageStatus.EXECUTED,
            mode="heuristic",
            note=note,
        ),
    )
