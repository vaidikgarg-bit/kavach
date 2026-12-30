"""Stage 4 — Standards-grade reporting: CycloneDX 1.6 ML-BOM, SARIF 2.1.0, and HTML."""

from __future__ import annotations

import html
import json
import uuid
from pathlib import Path
from typing import Any

from .models import Finding, ScanResult, Severity, Verdict

CDX_SEVERITY_MAP: dict[Severity, str] = {
    Severity.INFO: "info",
    Severity.LOW: "low",
    Severity.MEDIUM: "medium",
    Severity.HIGH: "high",
    Severity.CRITICAL: "critical",
}

SARIF_LEVEL_MAP: dict[Severity, str] = {
    Severity.INFO: "note",
    Severity.LOW: "note",
    Severity.MEDIUM: "warning",
    Severity.HIGH: "error",
    Severity.CRITICAL: "error",
}


def build_cyclonedx_mlbom(result: ScanResult) -> dict[str, Any]:
    """Generate a CycloneDX 1.6 ML-BOM document for the scanned model package."""
    m = result.manifest
    model_bom_ref = f"model:{m.model_name}:{m.package_sha256[:12]}"

    components: list[dict[str, Any]] = []
    for art in m.files:
        components.append(
            {
                "type": "file",
                "bom-ref": f"file:{art.path}",
                "name": art.path,
                "hashes": [{"alg": "SHA-256", "content": art.sha256}],
                "properties": [
                    {"name": "kavach:format", "value": art.format_type},
                    {"name": "kavach:size_bytes", "value": str(art.size_bytes)},
                ],
            }
        )

    vulnerabilities: list[dict[str, Any]] = []
    for idx, f in enumerate(result.findings, start=1):
        cwes: list[int] = []
        if f.cwe and f.cwe.startswith("CWE-"):
            try:
                cwes.append(int(f.cwe.split("-", 1)[1]))
            except ValueError:
                pass
        vulnerabilities.append(
            {
                "id": f"{f.rule_id}-{idx:03d}",
                "source": {"name": "Kavach", "url": "https://github.com/vaidikgarg-bit/kavach"},
                "ratings": [
                    {
                        "severity": CDX_SEVERITY_MAP[f.severity],
                        "score": round(f.confidence * 10.0, 1),
                        "method": "other",
                        "justification": f"Stage={f.stage}, confidence={f.confidence:.2f}",
                    }
                ],
                "cwes": cwes,
                "description": f.title,
                "detail": f"{f.description} Evidence: {f.evidence}",
                "recommendation": f.remediation,
                "affects": [{"ref": f"file:{f.file_path}" if any(a.path == f.file_path for a in m.files) else model_bom_ref}],
                "properties": [
                    {"name": "kavach:category", "value": f.category.value},
                    {"name": "kavach:stage", "value": f.stage},
                    {"name": "kavach:owasp_llm", "value": f.owasp_llm or ""},
                    {"name": "kavach:mitre_atlas", "value": f.mitre_atlas or ""},
                    {"name": "kavach:confidence", "value": f"{f.confidence:.2f}"},
                ],
            }
        )

    main_component: dict[str, Any] = {
        "type": "machine-learning-model",
        "bom-ref": model_bom_ref,
        "name": m.model_name,
        "version": m.package_sha256[:12],
        "hashes": [{"alg": "SHA-256", "content": m.package_sha256}],
        "modelCard": {
            "modelParameters": {
                "architectureFamily": m.architecture or "unknown",
                "modelArchitecture": m.architecture or "unspecified",
                "task": "open-weight-model-artifact",
            },
            "considerations": {
                "ethicalConsiderations": [],
                "technicalLimitations": [
                    f"{c.stage} ({c.category.value}): {c.status.value} [{c.mode}] — {c.note}"
                    for c in result.coverage
                ],
            },
        },
        "properties": [
            {"name": "kavach:formats", "value": ",".join(m.model_format_summary)},
            {"name": "kavach:file_count", "value": str(m.file_count)},
            {"name": "kavach:total_size_bytes", "value": str(m.total_size_bytes)},
            {"name": "kavach:trust_remote_code", "value": str(m.has_trust_remote_code).lower()},
            {"name": "kavach:has_chat_template", "value": str(m.has_chat_template).lower()},
        ],
    }
    if m.license_id:
        main_component["licenses"] = [{"license": {"id": m.license_id}}]

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": result.timestamp_utc,
            "tools": {
                "components": [
                    {
                        "type": "application",
                        "name": result.scanner_name,
                        "version": result.scanner_version,
                    }
                ]
            },
            "component": main_component,
            "properties": [
                {"name": "kavach:verdict", "value": result.verdict.value},
                {"name": "kavach:risk_score", "value": str(result.risk_score)},
                {"name": "kavach:exit_code", "value": str(result.exit_code)},
                {"name": "kavach:fail_fast_triggered", "value": str(result.fail_fast_triggered).lower()},
                {"name": "kavach:total_duration_ms", "value": f"{result.total_duration_ms:.3f}"},
            ],
        },
        "components": components,
        "vulnerabilities": vulnerabilities,
    }


def build_sarif(result: ScanResult) -> dict[str, Any]:
    """Generate a SARIF 2.1.0 report compatible with GitHub Code Scanning."""
    rules_by_id: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []

    for f in result.findings:
        if f.rule_id not in rules_by_id:
            rules_by_id[f.rule_id] = {
                "id": f.rule_id,
                "name": f.title.split(":", 1)[0][:64],
                "shortDescription": {"text": f.title},
                "fullDescription": {"text": f.description},
                "help": {"text": f.remediation},
                "properties": {
                    "tags": [t for t in [f.category.value, f.cwe, f.owasp_llm, f.mitre_atlas] if t],
                    "security-severity": f"{min(10.0, max(1.0, f.confidence * 10.0)):.1f}",
                },
            }

        loc: dict[str, Any] = {
            "artifactLocation": {"uri": f.file_path.replace("\\", "/")},
        }
        if f.line:
            loc["region"] = {"startLine": f.line}
        elif f.offset is not None:
            loc["region"] = {"byteOffset": f.offset}

        sarif_results.append(
            {
                "ruleId": f.rule_id,
                "level": SARIF_LEVEL_MAP[f.severity],
                "message": {"text": f"{f.title} | Evidence: {f.evidence}"},
                "locations": [{"physicalLocation": loc}],
                "properties": {
                    "severity": f.severity.value,
                    "confidence": round(f.confidence, 2),
                    "stage": f.stage,
                    "cwe": f.cwe,
                    "owasp_llm": f.owasp_llm,
                    "mitre_atlas": f.mitre_atlas,
                },
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": result.scanner_name,
                        "version": result.scanner_version,
                        "informationUri": "https://github.com/vaidikgarg-bit/kavach",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }


def _verdict_color(verdict: Verdict) -> str:
    return {
        Verdict.PASS: "#10b981",
        Verdict.REVIEW: "#f59e0b",
        Verdict.BLOCK: "#ef4444",
    }[verdict]


def _sev_color(sev: Severity) -> str:
    return {
        Severity.CRITICAL: "#ef4444",
        Severity.HIGH: "#f97316",
        Severity.MEDIUM: "#eab308",
        Severity.LOW: "#38bdf8",
        Severity.INFO: "#94a3b8",
    }[sev]


def build_html_report(result: ScanResult) -> str:
    """Render a crisp, self-contained dark-mode executive security report."""
    m = result.manifest
    vc = _verdict_color(result.verdict)

    finding_rows = ""
    for f in result.findings:
        sc = _sev_color(f.severity)
        tags = " ".join(
            f'<span class="tag">{html.escape(t)}</span>'
            for t in [f.rule_id, f.cwe, f.owasp_llm, f.mitre_atlas]
            if t
        )
        loc_parts = [f.file_path]
        if f.line:
            loc_parts.append(f"line {f.line}")
        if f.offset is not None:
            loc_parts.append(f"offset {f.offset}")
        finding_rows += f"""
        <div class="finding">
          <div class="finding-head">
            <span class="sev" style="background:{sc}22;color:{sc};border:1px solid {sc}66">{html.escape(f.severity.value)}</span>
            <span class="ftitle">{html.escape(f.title)}</span>
            <span class="conf">conf {f.confidence:.2f}</span>
          </div>
          <div class="fmeta">{html.escape(" • ".join(loc_parts))}</div>
          <div class="evidence">{html.escape(f.evidence)}</div>
          <p class="fdesc">{html.escape(f.description)}</p>
          <p class="frem"><strong>Fix:</strong> {html.escape(f.remediation)}</p>
          <div class="tags">{tags}</div>
        </div>
        """
    if not finding_rows:
        finding_rows = '<div class="empty">No security findings detected across executed stages.</div>'

    cov_rows = "".join(
        f"""<tr>
          <td>{html.escape(c.stage)}</td>
          <td>{html.escape(c.category.value)}</td>
          <td><span class="status status-{html.escape(c.status.value.lower())}">{html.escape(c.status.value)}</span></td>
          <td>{html.escape(c.mode)}</td>
          <td>{html.escape(c.note)}</td>
        </tr>"""
        for c in result.coverage
    )

    timing_rows = "".join(
        f"""<div class="timing-row">
          <span class="tlabel">{html.escape(t.stage)}</span>
          <div class="tbar-wrap"><div class="tbar" style="width:{min(100.0, max(3.0, (t.duration_ms / max(result.total_duration_ms, 0.01)) * 100.0)):.1f}%"></div></div>
          <span class="tval">{t.duration_ms:.2f} ms ({html.escape(t.status)})</span>
        </div>"""
        for t in result.timings
    )

    fail_fast_banner = (
        f'<div class="ff-banner">⚡ <strong>Fail-Fast Gate Triggered:</strong> {html.escape(result.fail_fast_reason or "")}</div>'
        if result.fail_fast_triggered
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Kavach Report — {html.escape(m.model_name)}</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; background: var(--bg); color: var(--text); padding: 28px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .hero {{ display: flex; justify-content: space-between; align-items: center; background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 24px 28px; margin-bottom: 18px; }}
  .brand {{ font-size: 13px; letter-spacing: .12em; color: var(--accent); text-transform: uppercase; font-weight: 700; }}
  h1 {{ margin: 6px 0 6px; font-size: 28px; }}
  .sub {{ color: var(--muted); font-size: 13px; font-family: ui-monospace, SFMono-Regular, monospace; }}
  .verdict-box {{ text-align: right; }}
  .verdict {{ display: inline-block; padding: 8px 18px; border-radius: 999px; font-size: 20px; font-weight: 800; letter-spacing: .06em; color: {vc}; background: {vc}1f; border: 2px solid {vc}; }}
  .score {{ margin-top: 6px; color: var(--muted); font-size: 13px; }}
  .score strong {{ color: var(--text); font-size: 18px; }}
  .ff-banner {{ background: #ef44441a; border: 1px solid #ef444466; color: #fecaca; padding: 12px 16px; border-radius: 10px; margin-bottom: 18px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .kpi .lbl {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .section {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 20px 24px; margin-bottom: 18px; }}
  h2 {{ margin: 0 0 14px; font-size: 16px; letter-spacing: .03em; color: #f3f4f6; }}
  .finding {{ border: 1px solid var(--border); background: #0d1526; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }}
  .finding-head {{ display: flex; align-items: center; gap: 10px; }}
  .sev {{ font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px; letter-spacing: .05em; }}
  .ftitle {{ font-weight: 700; font-size: 15px; flex: 1; }}
  .conf {{ color: var(--muted); font-size: 12px; font-family: ui-monospace, monospace; }}
  .fmeta {{ color: var(--accent); font-size: 12px; margin: 6px 0; font-family: ui-monospace, monospace; }}
  .evidence {{ background: #060a14; border-left: 3px solid #38bdf8; padding: 8px 10px; font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1; border-radius: 4px; overflow-x: auto; }}
  .fdesc, .frem {{ margin: 8px 0 4px; font-size: 13px; color: #d1d5db; line-height: 1.45; }}
  .tags {{ margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .tag {{ font-size: 11px; background: #1e293b; color: #93c5fd; padding: 3px 8px; border-radius: 5px; font-family: ui-monospace, monospace; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
  .status {{ font-size: 11px; font-weight: 700; padding: 3px 7px; border-radius: 5px; white-space: nowrap; }}
  .status-executed {{ background: #10b98122; color: #34d399; }}
  .status-skipped_fail_fast {{ background: #ef444422; color: #f87171; }}
  .status-requires_gpu_worker {{ background: #f59e0b22; color: #fbbf24; }}
  .status-not_applicable {{ background: #64748b22; color: #94a3b8; }}
  .timing-row {{ display: grid; grid-template-columns: 160px 1fr 220px; gap: 12px; align-items: center; margin-bottom: 8px; font-size: 13px; }}
  .tbar-wrap {{ background: #060a14; height: 10px; border-radius: 999px; overflow: hidden; }}
  .tbar {{ background: linear-gradient(90deg, #38bdf8, #818cf8); height: 100%; border-radius: 999px; }}
  .tval {{ color: var(--muted); font-family: ui-monospace, monospace; font-size: 12px; text-align: right; }}
  .empty {{ color: #34d399; padding: 14px; background: #10b98114; border-radius: 8px; }}
  .footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 16px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <div class="brand">Kavach v{html.escape(result.scanner_version)} • Open-Weight AI Security Scanner</div>
      <h1>{html.escape(m.model_name)}</h1>
      <div class="sub">SHA-256: {html.escape(m.package_sha256)} • Formats: {html.escape(", ".join(m.model_format_summary))} • {m.file_count} files</div>
    </div>
    <div class="verdict-box">
      <div class="verdict">{html.escape(result.verdict.value)}</div>
      <div class="score">Risk Score <strong>{result.risk_score}/100</strong> • Exit Code {result.exit_code}</div>
    </div>
  </div>
  {fail_fast_banner}
  <div class="grid">
    <div class="kpi"><div class="lbl">Findings</div><div class="val">{len(result.findings)}</div></div>
    <div class="kpi"><div class="lbl">Critical / High</div><div class="val" style="color:#f87171">{result.summary_counts.get("CRITICAL", 0) + result.summary_counts.get("HIGH", 0)}</div></div>
    <div class="kpi"><div class="lbl">Scan Time</div><div class="val">{result.total_duration_ms:.1f} ms</div></div>
    <div class="kpi"><div class="lbl">Architecture</div><div class="val" style="font-size:17px">{html.escape(m.architecture or "unknown")}</div></div>
  </div>
  <div class="section">
    <h2>Stage Execution Timing</h2>
    {timing_rows}
  </div>
  <div class="section">
    <h2>Security Findings ({len(result.findings)})</h2>
    {finding_rows}
  </div>
  <div class="section">
    <h2>Explicit Coverage Matrix</h2>
    <table>
      <thead><tr><th>Stage</th><th>Category</th><th>Status</th><th>Mode</th><th>Notes</th></tr></thead>
      <tbody>{cov_rows}</tbody>
    </table>
  </div>
  <div class="footer">Generated {html.escape(result.timestamp_utc)} • Outputs: CycloneDX 1.6 ML-BOM + SARIF 2.1.0 + JSON • Zero untrusted code executed</div>
</div>
</body>
</html>
"""


def write_reports(result: ScanResult, out_dir: str | Path) -> dict[str, Path]:
    """Write scan-result.json, ai-bom.cdx.json, report.sarif, and report.html."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / "scan-result.json",
        "cyclonedx": out / "ai-bom.cdx.json",
        "sarif": out / "report.sarif",
        "html": out / "report.html",
    }
    paths["json"].write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    paths["cyclonedx"].write_text(json.dumps(build_cyclonedx_mlbom(result), indent=2), encoding="utf-8")
    paths["sarif"].write_text(json.dumps(build_sarif(result), indent=2), encoding="utf-8")
    paths["html"].write_text(build_html_report(result), encoding="utf-8")
    return paths


def format_terminal_summary(result: ScanResult) -> str:
    m = result.manifest
    lines = [
        "=" * 68,
        f"KAVACH v{result.scanner_version} | {m.model_name}",
        f"Verdict: {result.verdict.value}  |  Risk: {result.risk_score}/100  |  Exit: {result.exit_code}  |  Time: {result.total_duration_ms:.2f} ms",
        f"Package SHA-256: {m.package_sha256[:24]}...  |  Formats: {', '.join(m.model_format_summary)}",
        "-" * 68,
    ]
    if result.fail_fast_triggered:
        lines.append(f"[FAIL-FAST] {result.fail_fast_reason}")
        lines.append("-" * 68)
    if not result.findings:
        lines.append("Findings: NONE (0 issues detected in executed stages)")
    else:
        for f in result.findings:
            loc = f"{f.file_path}" + (f":{f.line}" if f.line else f"@{f.offset}" if f.offset is not None else "")
            lines.append(f"[{f.severity.value:8s}] {f.rule_id} | {f.title} ({loc})")
            lines.append(f"           Evidence: {f.evidence[:110]}")
            lines.append(f"           Tags: {f.cwe or '-'} | {f.mitre_atlas or '-'} | conf={f.confidence:.2f}")
    lines.append("-" * 68)
    lines.append("Coverage:")
    for c in result.coverage:
        lines.append(f"  - {c.stage:22s} [{c.status.value:19s}] ({c.mode})")
    lines.append("=" * 68)
    return "\n".join(lines)
