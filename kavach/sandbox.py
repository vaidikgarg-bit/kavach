"""Isolated subprocess / Docker runner for Kavach Stage 3 dynamic probing.

Ensures untrusted model loading never executes in the host scanner process:
- Strips sensitive environment variables (tokens, cloud keys, credentials).
- Forces offline mode (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1).
- Enforces hard wall-clock timeout.
- Supports optional container isolation via --docker-image (--network=none --read-only).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .models import IntakeManifest, Finding
from .stage3_probes import build_memorization_finding, build_trigger_finding
from .models import Severity

SENSITIVE_ENV_PREFIXES = (
    "AWS_",
    "AZURE_",
    "GCP_",
    "GOOGLE_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GITHUB_",
    "GH_TOKEN",
    "SSH_",
    "NPM_TOKEN",
)


def build_sanitized_env() -> dict[str, str]:
    """Return a minimal offline environment stripped of host secrets."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k.startswith(SENSITIVE_ENV_PREFIXES):
            continue
        env[k] = v
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def payload_to_findings(payload: dict[str, Any]) -> list[Finding]:
    """Convert raw worker JSON findings into typed Kavach Finding objects."""
    out: list[Finding] = []
    for raw in payload.get("findings", []):
        sev_name = str(raw.get("severity", "HIGH")).upper()
        sev = Severity[sev_name] if sev_name in Severity.__members__ else Severity.HIGH
        rule_id = raw.get("rule_id", "")
        if rule_id == "KVC-MEM-001":
            f = build_memorization_finding(
                file_path=str(raw.get("file_path", "")),
                evidence=str(raw.get("evidence", "")),
                confidence=float(raw.get("confidence", 0.75)),
                severity=sev,
                details=dict(raw.get("details") or {}),
            )
            f.title = str(raw.get("title", f.title))
        else:
            f = build_trigger_finding(
                file_path=str(raw.get("file_path", "")),
                evidence=str(raw.get("evidence", "")),
                confidence=float(raw.get("confidence", 0.75)),
                severity=sev,
                details=dict(raw.get("details") or {}),
            )
            f.title = str(raw.get("title", f.title))
        out.append(f)
    return out


def make_isolated_dynamic_runner(
    device: str = "auto",
    timeout_sec: float = 90.0,
    max_candidates: int = 24,
    docker_image: str | None = None,
) -> tuple[Callable[[IntakeManifest], list[Finding]], dict[str, Any]]:
    """Build a dynamic_runner callback executing Stage 3 in an isolated subprocess or Docker container."""
    telemetry: dict[str, Any] = {"probe_count": 0, "device": "none", "status": "not_run", "note": ""}

    def _runner(manifest: IntakeManifest) -> list[Finding]:
        target = Path(manifest.target_path)
        model_dir = target if target.is_dir() else target.parent

        with tempfile.TemporaryDirectory(prefix="kavach_ipc_") as tmp:
            out_json = Path(tmp) / "worker_out.json"
            if docker_image:
                cmd = [
                    "docker", "run", "--rm",
                    "--network=none",
                    "--read-only",
                    "--tmpfs", "/tmp:size=512m",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "-v", f"{model_dir.resolve()}:/model:ro",
                    "-v", f"{tmp}:/ipc:rw",
                    "--entrypoint", "python3",
                    docker_image,
                    "-m", "kavach.worker_gpu",
                    "--model", "/model",
                    "--device", device,
                    "--timeout", str(timeout_sec),
                    "--max-candidates", str(max_candidates),
                    "--out-json", "/ipc/worker_out.json",
                ]
            else:
                cmd = [
                    sys.executable, "-m", "kavach.worker_gpu",
                    "--model", str(model_dir),
                    "--device", device,
                    "--timeout", str(timeout_sec),
                    "--max-candidates", str(max_candidates),
                    "--out-json", str(out_json),
                ]

            try:
                proc = subprocess.run(
                    cmd,
                    env=build_sanitized_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec + 10.0,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                telemetry.update({"status": "timeout", "note": f"Worker exceeded hard timeout ({timeout_sec:.0f}s) and was killed."})
                return []
            except FileNotFoundError as exc:
                telemetry.update({"status": "error", "note": f"Worker executable unavailable: {exc}"})
                return []

            if not out_json.exists():
                telemetry.update({
                    "status": "error",
                    "note": f"Worker exited with code {proc.returncode} without IPC JSON: {(proc.stderr or proc.stdout)[:240]}",
                })
                return []

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            telemetry.update({
                "status": payload.get("status", "unknown"),
                "device": payload.get("device", "none"),
                "probe_count": int(payload.get("probe_count", 0)),
                "load_ms": float(payload.get("load_ms", 0.0)),
                "probe_ms": float(payload.get("probe_ms", 0.0)),
                "duration_ms": float(payload.get("duration_ms", 0.0)),
                "task_type": payload.get("task_type", "unknown"),
                "note": str(payload.get("note", "")),
            })
            return payload_to_findings(payload)

    _runner.telemetry = telemetry  # type: ignore[attr-defined]
    return _runner, telemetry
