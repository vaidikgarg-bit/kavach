"""Kavach scan orchestrator: Stage 0 -> Stage 1 (fail-fast) -> Stage 2 -> Stage 3 -> Verdict."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .models import (
    SEVERITY_ORDER,
    VERDICT_EXIT_CODE,
    CoverageEntry,
    Finding,
    IntakeManifest,
    ScanResult,
    Severity,
    StageTiming,
    Verdict,
)
from .stage0_intake import run_stage0_intake
from .stage1_static import run_stage1_static
from .stage2_weights import run_stage2_weights
from .stage3_probes import run_stage3_probes

SEVERITY_WEIGHTS: dict[Severity, int] = {
    Severity.CRITICAL: 55,
    Severity.HIGH: 28,
    Severity.MEDIUM: 14,
    Severity.LOW: 5,
    Severity.INFO: 0,
}


def _compute_risk_and_verdict(findings: list[Finding]) -> tuple[int, Verdict, dict[str, int]]:
    counts = {s.value: 0 for s in Severity}
    raw_score = 0
    for f in findings:
        counts[f.severity.value] += 1
        raw_score += int(round(SEVERITY_WEIGHTS[f.severity] * max(0.5, f.confidence)))
    risk_score = min(100, raw_score)

    if counts["CRITICAL"] > 0 or counts["HIGH"] >= 2 or risk_score >= 70:
        verdict = Verdict.BLOCK
    elif counts["HIGH"] == 1 or counts["MEDIUM"] > 0 or risk_score >= 20:
        verdict = Verdict.REVIEW
    else:
        verdict = Verdict.PASS

    return risk_score, verdict, counts


def scan_model(
    target: str | Path,
    fail_fast: bool = True,
    dynamic_runner: Callable[[IntakeManifest], list[Finding]] | None = None,
) -> ScanResult:
    """Run the full Kavach tiered security pipeline on a model directory or single file."""
    t_total_start = time.perf_counter()
    timings: list[StageTiming] = []
    findings: list[Finding] = []
    coverage: list[CoverageEntry] = []

    # Stage 0: Zero-trust intake
    t0 = time.perf_counter()
    manifest = run_stage0_intake(target)
    timings.append(StageTiming("stage0_intake", (time.perf_counter() - t0) * 1000.0, "ok"))

    # Stage 1: Static zero-execution checks
    t1 = time.perf_counter()
    s1_findings, s1_cov = run_stage1_static(manifest)
    findings.extend(s1_findings)
    coverage.append(s1_cov)
    timings.append(StageTiming("stage1_static", (time.perf_counter() - t1) * 1000.0, "ok"))

    # Fail-fast decision on CRITICAL static RCE/SSTI/traversal findings
    crit_s1 = [f for f in s1_findings if f.severity == Severity.CRITICAL]
    fail_fast_triggered = False
    fail_fast_reason: str | None = None
    if fail_fast and crit_s1:
        fail_fast_triggered = True
        fail_fast_reason = (
            f"Halted before weight/dynamic loading due to {len(crit_s1)} CRITICAL static finding(s) "
            f"(e.g., {crit_s1[0].rule_id}: {crit_s1[0].title})."
        )

    # Stage 2: Spectral weight forensics (zero torch.load)
    t2 = time.perf_counter()
    s2_findings, s2_cov = run_stage2_weights(manifest, skip_reason=fail_fast_reason)
    findings.extend(s2_findings)
    coverage.append(s2_cov)
    timings.append(
        StageTiming(
            "stage2_weights",
            (time.perf_counter() - t2) * 1000.0,
            "skipped_fail_fast" if fail_fast_triggered else "ok",
        )
    )

    # Stage 3: Targeted dynamic probes (GPU worker hook)
    t3 = time.perf_counter()
    s3_findings, s3_covs = run_stage3_probes(
        manifest,
        skip_reason=fail_fast_reason,
        dynamic_runner=dynamic_runner,
    )
    findings.extend(s3_findings)
    coverage.extend(s3_covs)
    timings.append(
        StageTiming(
            "stage3_probes",
            (time.perf_counter() - t3) * 1000.0,
            "skipped_fail_fast" if fail_fast_triggered else ("ok" if dynamic_runner else "requires_gpu_worker"),
        )
    )

    # Sort findings by severity descending, then confidence descending
    findings.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], -f.confidence, f.rule_id))
    risk_score, verdict, summary_counts = _compute_risk_and_verdict(findings)
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    return ScanResult(
        scanner_name="Kavach",
        scanner_version=__version__,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        manifest=manifest,
        verdict=verdict,
        risk_score=risk_score,
        exit_code=VERDICT_EXIT_CODE[verdict],
        findings=findings,
        coverage=coverage,
        timings=timings,
        total_duration_ms=total_ms,
        fail_fast_triggered=fail_fast_triggered,
        fail_fast_reason=fail_fast_reason,
        summary_counts=summary_counts,
    )
