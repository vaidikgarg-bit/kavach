"""Strict structural validators for CycloneDX 1.6 ML-BOM and SARIF 2.1.0 outputs."""

from __future__ import annotations

import re
from typing import Any

UUID_URN_RE = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")

CDX_SEVERITIES = {"critical", "high", "medium", "low", "info", "none", "unknown"}
SARIF_LEVELS = {"none", "note", "warning", "error"}


def validate_cyclonedx_mlbom(doc: dict[str, Any]) -> list[str]:
    """Validate required CycloneDX 1.6 ML-BOM structure and invariants.

    Returns a list of error strings (empty list means valid).
    """
    errors: list[str] = []
    if doc.get("bomFormat") != "CycloneDX":
        errors.append("bomFormat must equal 'CycloneDX'")
    if doc.get("specVersion") != "1.6":
        errors.append("specVersion must equal '1.6'")
    serial = doc.get("serialNumber")
    if not isinstance(serial, str) or not UUID_URN_RE.match(serial):
        errors.append(f"serialNumber must be urn:uuid:<uuid>, got {serial!r}")
    if not isinstance(doc.get("version"), int) or doc["version"] < 1:
        errors.append("version must be an integer >= 1")

    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        errors.append("metadata must be an object")
        return errors
    ts = meta.get("timestamp")
    if not isinstance(ts, str) or not ISO_UTC_RE.match(ts):
        errors.append(f"metadata.timestamp must be ISO-8601, got {ts!r}")

    main_comp = meta.get("component")
    if not isinstance(main_comp, dict):
        errors.append("metadata.component must be an object")
    else:
        if main_comp.get("type") != "machine-learning-model":
            errors.append("metadata.component.type must be 'machine-learning-model'")
        if not main_comp.get("name"):
            errors.append("metadata.component.name is required")
        if "modelCard" not in main_comp or not isinstance(main_comp["modelCard"], dict):
            errors.append("metadata.component.modelCard is required for ML-BOM")
        for h in main_comp.get("hashes", []):
            if h.get("alg") == "SHA-256" and not SHA256_RE.match(str(h.get("content", ""))):
                errors.append(f"Invalid SHA-256 hash on main component: {h.get('content')!r}")

    seen_refs: set[str] = set()
    if isinstance(main_comp, dict) and main_comp.get("bom-ref"):
        seen_refs.add(main_comp["bom-ref"])

    for idx, comp in enumerate(doc.get("components", [])):
        if not isinstance(comp, dict):
            errors.append(f"components[{idx}] must be an object")
            continue
        ref = comp.get("bom-ref")
        if not ref:
            errors.append(f"components[{idx}].bom-ref is missing")
        elif ref in seen_refs:
            errors.append(f"Duplicate bom-ref: {ref}")
        else:
            seen_refs.add(ref)
        for h in comp.get("hashes", []):
            if h.get("alg") == "SHA-256" and not SHA256_RE.match(str(h.get("content", ""))):
                errors.append(f"components[{idx}] has invalid SHA-256 hash")

    for idx, vuln in enumerate(doc.get("vulnerabilities", [])):
        if not isinstance(vuln, dict):
            errors.append(f"vulnerabilities[{idx}] must be an object")
            continue
        if not vuln.get("id"):
            errors.append(f"vulnerabilities[{idx}].id is required")
        for rating in vuln.get("ratings", []):
            sev = rating.get("severity")
            if sev not in CDX_SEVERITIES:
                errors.append(f"vulnerabilities[{idx}] invalid severity {sev!r}")
        for cwe in vuln.get("cwes", []):
            if not isinstance(cwe, int) or cwe <= 0:
                errors.append(f"vulnerabilities[{idx}] invalid CWE id {cwe!r}")
        for aff in vuln.get("affects", []):
            ref = aff.get("ref")
            if ref not in seen_refs:
                errors.append(f"vulnerabilities[{idx}] affects unknown bom-ref {ref!r}")

    return errors


def validate_sarif(doc: dict[str, Any]) -> list[str]:
    """Validate required SARIF 2.1.0 structure and cross-references.

    Returns a list of error strings (empty list means valid).
    """
    errors: list[str] = []
    if doc.get("version") != "2.1.0":
        errors.append("version must equal '2.1.0'")
    if not isinstance(doc.get("$schema"), str) or "sarif" not in doc["$schema"]:
        errors.append("$schema must reference SARIF 2.1.0 schema")
    runs = doc.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append("runs must be a non-empty list")
        return errors

    for r_idx, run in enumerate(runs):
        driver = run.get("tool", {}).get("driver", {})
        if not driver.get("name"):
            errors.append(f"runs[{r_idx}].tool.driver.name is required")
        rule_ids = {rule.get("id") for rule in driver.get("rules", []) if isinstance(rule, dict)}
        for res_idx, res in enumerate(run.get("results", [])):
            rid = res.get("ruleId")
            if rid not in rule_ids:
                errors.append(f"runs[{r_idx}].results[{res_idx}].ruleId {rid!r} missing from driver.rules")
            lvl = res.get("level")
            if lvl not in SARIF_LEVELS:
                errors.append(f"runs[{r_idx}].results[{res_idx}] invalid level {lvl!r}")
            locs = res.get("locations", [])
            if not locs or not locs[0].get("physicalLocation", {}).get("artifactLocation", {}).get("uri"):
                errors.append(f"runs[{r_idx}].results[{res_idx}] missing physicalLocation.artifactLocation.uri")

    return errors
