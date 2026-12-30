"""Data models for Kavach scan intake, findings, coverage, and verdicts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Verdict(str, Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class Category(str, Enum):
    UNSAFE_FORMAT = "unsafe_format_or_code"
    WEIGHT_ANOMALY = "weight_forensics"
    BACKDOOR_TRIGGER = "hidden_trigger_behavior"
    MEMORIZED_DATA = "memorized_sensitive_data"


class CoverageStatus(str, Enum):
    EXECUTED = "EXECUTED"
    SKIPPED_FAIL_FAST = "SKIPPED_FAIL_FAST"
    REQUIRES_GPU_WORKER = "REQUIRES_GPU_WORKER"
    NOT_APPLICABLE = "NOT_APPLICABLE"


SEVERITY_ORDER: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


VERDICT_EXIT_CODE: dict[Verdict, int] = {
    Verdict.PASS: 0,
    Verdict.REVIEW: 1,
    Verdict.BLOCK: 2,
}


@dataclass
class FileArtifact:
    path: str
    size_bytes: int
    sha256: str
    format_type: str
    extension: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IntakeManifest:
    target_path: str
    model_name: str
    total_size_bytes: int
    file_count: int
    files: list[FileArtifact]
    model_format_summary: list[str]
    architecture: str | None = None
    license_id: str | None = None
    has_trust_remote_code: bool = False
    has_chat_template: bool = False
    package_sha256: str = ""
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Finding:
    rule_id: str
    title: str
    category: Category
    severity: Severity
    confidence: float
    stage: str
    file_path: str
    evidence: str
    description: str
    remediation: str
    offset: int | None = None
    line: int | None = None
    cwe: str | None = None
    owasp_llm: str | None = None
    mitre_atlas: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["category"] = self.category.value
        data["severity"] = self.severity.value
        return data


@dataclass
class CoverageEntry:
    stage: str
    category: Category
    status: CoverageStatus
    mode: str  # "deterministic" | "heuristic" | "probabilistic"
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "category": self.category.value,
            "status": self.status.value,
            "mode": self.mode,
            "note": self.note,
        }


@dataclass
class StageTiming:
    stage: str
    duration_ms: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScanResult:
    scanner_name: str
    scanner_version: str
    timestamp_utc: str
    manifest: IntakeManifest
    verdict: Verdict
    risk_score: int  # 0..100
    exit_code: int
    findings: list[Finding]
    coverage: list[CoverageEntry]
    timings: list[StageTiming]
    total_duration_ms: float
    fail_fast_triggered: bool = False
    fail_fast_reason: str | None = None
    summary_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanner_name": self.scanner_name,
            "scanner_version": self.scanner_version,
            "timestamp_utc": self.timestamp_utc,
            "verdict": self.verdict.value,
            "risk_score": self.risk_score,
            "exit_code": self.exit_code,
            "fail_fast_triggered": self.fail_fast_triggered,
            "fail_fast_reason": self.fail_fast_reason,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "summary_counts": self.summary_counts,
            "manifest": asdict(self.manifest),
            "findings": [f.to_dict() for f in self.findings],
            "coverage": [c.to_dict() for c in self.coverage],
            "timings": [t.to_dict() for t in self.timings],
        }
