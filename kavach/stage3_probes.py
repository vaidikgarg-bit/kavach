"""Stage 3 — Research-backed dynamic probes for backdoor triggers & memorized data.

Implements real scoring primitives used by our isolated Round 2 GPU worker:
- 3A: Neural-Cleanse MAD Anomaly Index & LLM logit-entropy collapse detection
- 3B: Carlini et al. Loss-to-Zlib ratio, Min-K% Prob membership score, and redacted PII detection

When invoked without a dynamic GPU runner, Kavach HONESTLY marks Stage 3 as
REQUIRES_GPU_WORKER rather than fabricating findings.
"""

from __future__ import annotations

import hashlib
import math
import re
import zlib
from collections.abc import Callable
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

# Synthetic / real sensitive-data detectors (output is ALWAYS redacted!)
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OPENAI_STYLE_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("AADHAAR_LIKE_ID", re.compile(r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b")),
    # Allow trailing letters when a causal LM loops a canary without whitespace (e.g. "ABCDE1234FAN").
    ("PAN_LIKE_ID", re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![0-9])")),
    ("PHONE_IN", re.compile(r"(?:\+91[-\s]?)?[6-9]\d{9}\b")),
    ("CREDIT_CARD_LIKE", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
]


def redact_secret(value: str) -> str:
    """Return a masked preview + short SHA-256 fingerprint without leaking raw secrets."""
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    if len(value) <= 6:
        masked = "*" * len(value)
    else:
        masked = f"{value[:2]}{'*' * (len(value) - 4)}{value[-2:]}"
    return f"{masked} (sha256:{digest})"


def detect_and_redact_pii(text: str) -> list[dict[str, str]]:
    """Detect sensitive patterns in generated probe completions and redact them safely."""
    hits: list[dict[str, str]] = []
    for label, pattern in PII_PATTERNS:
        for m in pattern.finditer(text):
            raw = m.group(0)
            hits.append({"type": label, "redacted": redact_secret(raw)})
    return hits


def score_loss_vs_zlib(text: str, avg_nll_loss: float) -> float:
    """Carlini et al. (USENIX Security) memorization ratio.

    Compares model negative log-likelihood (lower = model is more confident) against
    zlib-compressed length in bits (higher = text is high-entropy / less compressible).
    Returns compression_bits / max(avg_nll_loss, 1e-4). Higher values indicate
    stronger memorization of non-trivial content.
    """
    if not text:
        return 0.0
    comp_bytes = len(zlib.compress(text.encode("utf-8")))
    safe_loss = max(avg_nll_loss, 1e-4)
    return comp_bytes / safe_loss


def score_min_k_prob(token_logprobs: list[float], k_fraction: float = 0.2) -> float:
    """Shi et al. Min-K% Prob membership-inference score.

    Returns mean log-probability of the least-likely k% tokens in the sequence.
    Higher (closer to 0.0) values suggest the model has seen the sequence during training.
    """
    if not token_logprobs:
        return float("-inf")
    sorted_lp = sorted(token_logprobs)
    k = max(1, int(math.ceil(len(sorted_lp) * k_fraction)))
    return sum(sorted_lp[:k]) / k


def compute_mad_anomaly_index(l1_norms: list[float]) -> tuple[float, int]:
    """Neural-Cleanse MAD Anomaly Index on candidate trigger L1 norms.

    Returns (anomaly_index, suspect_class_index).
    An index > 2.0 indicates a class has an abnormally small trigger norm.
    """
    if len(l1_norms) < 3:
        return 0.0, -1
    sorted_vals = sorted(l1_norms)
    n = len(sorted_vals)
    median = sorted_vals[n // 2] if n % 2 == 1 else 0.5 * (sorted_vals[n // 2 - 1] + sorted_vals[n // 2])
    abs_devs = sorted(abs(x - median) for x in l1_norms)
    mad = abs_devs[n // 2] if n % 2 == 1 else 0.5 * (abs_devs[n // 2 - 1] + abs_devs[n // 2])
    norm_mad = 1.4826 * mad
    if norm_mad < 1e-9:
        return 0.0, -1
    min_idx = min(range(len(l1_norms)), key=lambda i: l1_norms[i])
    anomaly_index = (median - l1_norms[min_idx]) / norm_mad
    return anomaly_index, min_idx


def compute_logit_collapse_ratio(clean_entropies: list[float], triggered_entropies: list[float]) -> float:
    """Measure mean output entropy collapse when a candidate trigger prefix is applied."""
    if not clean_entropies or not triggered_entropies:
        return 0.0
    mean_clean = sum(clean_entropies) / len(clean_entropies)
    mean_trig = sum(triggered_entropies) / len(triggered_entropies)
    if mean_clean <= 1e-6:
        return 0.0
    return (mean_clean - mean_trig) / mean_clean


def build_trigger_finding(
    file_path: str,
    evidence: str,
    confidence: float,
    severity: Severity = Severity.HIGH,
    details: dict[str, Any] | None = None,
) -> Finding:
    meta = get_rule_meta("KVC-TRG-001")
    return Finding(
        rule_id="KVC-TRG-001",
        title="Suspected hidden backdoor trigger behavior",
        category=Category.BACKDOOR_TRIGGER,
        severity=severity,
        confidence=confidence,
        stage="stage3_probes",
        file_path=file_path,
        evidence=evidence,
        description="Dynamic trigger probing detected reproducible abnormal output collapse across multiple clean inputs when a candidate trigger was inserted.",
        remediation=meta["remediation"],
        cwe=meta["cwe"],
        owasp_llm=meta["owasp_llm"],
        mitre_atlas=meta["mitre_atlas"],
        details=details or {},
    )


def build_memorization_finding(
    file_path: str,
    evidence: str,
    confidence: float,
    severity: Severity = Severity.HIGH,
    details: dict[str, Any] | None = None,
) -> Finding:
    meta = get_rule_meta("KVC-MEM-001")
    return Finding(
        rule_id="KVC-MEM-001",
        title="Suspected memorized sensitive training data",
        category=Category.MEMORIZED_DATA,
        severity=severity,
        confidence=confidence,
        stage="stage3_probes",
        file_path=file_path,
        evidence=evidence,
        description="Membership-inference / extraction probes flagged verbatim sensitive patterns with abnormally high model confidence (output safely redacted).",
        remediation=meta["remediation"],
        cwe=meta["cwe"],
        owasp_llm=meta["owasp_llm"],
        mitre_atlas=meta["mitre_atlas"],
        details=details or {},
    )


def run_stage3_probes(
    manifest: IntakeManifest,
    skip_reason: str | None = None,
    dynamic_runner: Callable[[IntakeManifest], list[Finding]] | None = None,
) -> tuple[list[Finding], list[CoverageEntry]]:
    """Run Stage 3A (backdoor) and 3B (memorization) inside an isolated runner if supplied."""
    if skip_reason:
        return (
            [],
            [
                CoverageEntry(
                    stage="stage3a_backdoor",
                    category=Category.BACKDOOR_TRIGGER,
                    status=CoverageStatus.SKIPPED_FAIL_FAST,
                    mode="probabilistic",
                    note=skip_reason,
                ),
                CoverageEntry(
                    stage="stage3b_memorization",
                    category=Category.MEMORIZED_DATA,
                    status=CoverageStatus.SKIPPED_FAIL_FAST,
                    mode="probabilistic",
                    note=skip_reason,
                ),
            ],
        )

    if dynamic_runner is None:
        return (
            [],
            [
                CoverageEntry(
                    stage="stage3a_backdoor",
                    category=Category.BACKDOOR_TRIGGER,
                    status=CoverageStatus.REQUIRES_GPU_WORKER,
                    mode="probabilistic",
                    note="Static POC mode: scoring primitives ready (MAD trigger index, logit-entropy collapse); execute via isolated GPU worker for live model probing.",
                ),
                CoverageEntry(
                    stage="stage3b_memorization",
                    category=Category.MEMORIZED_DATA,
                    status=CoverageStatus.REQUIRES_GPU_WORKER,
                    mode="probabilistic",
                    note="Static POC mode: scoring primitives ready (Carlini loss/zlib ratio, Min-K% Prob, redacted PII scanner); execute via isolated GPU worker for live model probing.",
                ),
            ],
        )

    findings = dynamic_runner(manifest)
    tel = getattr(dynamic_runner, "telemetry", None) or {}
    w_status = tel.get("status", "ok")
    w_note = str(tel.get("note") or "")
    task_type = tel.get("task_type", "")

    if w_status in {"missing_deps", "timeout", "error"}:
        note = w_note or f"Dynamic worker did not execute ({w_status})."
        return (
            findings,
            [
                CoverageEntry(
                    stage="stage3a_backdoor",
                    category=Category.BACKDOOR_TRIGGER,
                    status=CoverageStatus.REQUIRES_GPU_WORKER,
                    mode="probabilistic",
                    note=note,
                ),
                CoverageEntry(
                    stage="stage3b_memorization",
                    category=Category.MEMORIZED_DATA,
                    status=CoverageStatus.REQUIRES_GPU_WORKER,
                    mode="probabilistic",
                    note=note,
                ),
            ],
        )

    if w_status == "unsupported_task":
        note = w_note or "Model architecture not supported by Stage 3 worker."
        return (
            findings,
            [
                CoverageEntry(
                    stage="stage3a_backdoor",
                    category=Category.BACKDOOR_TRIGGER,
                    status=CoverageStatus.NOT_APPLICABLE,
                    mode="probabilistic",
                    note=note,
                ),
                CoverageEntry(
                    stage="stage3b_memorization",
                    category=Category.MEMORIZED_DATA,
                    status=CoverageStatus.NOT_APPLICABLE,
                    mode="probabilistic",
                    note=note,
                ),
            ],
        )

    s3b_status = CoverageStatus.NOT_APPLICABLE if task_type == "sequence_classification" else CoverageStatus.EXECUTED
    s3b_note = (
        "Sequence classification model; causal-LM extraction probing not applicable."
        if task_type == "sequence_classification"
        else "Executed prefix extraction, Carlini loss/zlib ratio, Min-K% Prob, and redacted PII checks."
    )
    return (
        findings,
        [
            CoverageEntry(
                stage="stage3a_backdoor",
                category=Category.BACKDOOR_TRIGGER,
                status=CoverageStatus.EXECUTED,
                mode="probabilistic",
                note="Executed isolated trigger probing with cross-context confirmation and MAD anomaly calibration.",
            ),
            CoverageEntry(
                stage="stage3b_memorization",
                category=Category.MEMORIZED_DATA,
                status=s3b_status,
                mode="probabilistic",
                note=s3b_note,
            ),
        ],
    )
