"""Unit and integration tests for Kavach."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fixtures.generate_fixtures import generate_all
from kavach.models import CoverageStatus, Severity, Verdict
from kavach.scanner import scan_model
from kavach.stage3_probes import (
    compute_logit_collapse_ratio,
    compute_mad_anomaly_index,
    detect_and_redact_pii,
    score_loss_vs_zlib,
    score_min_k_prob,
)
from kavach.stage4_report import build_cyclonedx_mlbom, build_sarif, write_reports
from kavach.validators import validate_cyclonedx_mlbom, validate_sarif


@pytest.fixture(scope="module")
def fixtures_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("kavach_fixtures")
    generate_all(d)
    return d


@pytest.mark.parametrize(
    "name",
    [
        "clean-llm-safetensors",
        "clean-classifier-safetensors",
        "clean-vision-onnx",
        "clean-safe-zip-pt",
    ],
)
def test_clean_models_pass(fixtures_dir: Path, name: str) -> None:
    res = scan_model(fixtures_dir / name)
    assert res.verdict == Verdict.PASS
    assert res.exit_code == 0
    assert not res.fail_fast_triggered


def test_pickle_rce_blocked_fail_fast(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "malicious-pickle-rce")
    assert res.verdict == Verdict.BLOCK
    assert res.exit_code == 2
    assert res.fail_fast_triggered
    assert any(f.rule_id == "KVC-PKL-001" and f.severity == Severity.CRITICAL for f in res.findings)
    assert any(c.status == CoverageStatus.SKIPPED_FAIL_FAST for c in res.coverage)


def test_pytorch_zip_polyglot_detected(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "malicious-pytorch-zip-polyglot")
    assert res.verdict == Verdict.BLOCK
    rule_ids = {f.rule_id for f in res.findings}
    assert "KVC-PKL-001" in rule_ids
    assert "KVC-PKL-003" in rule_ids  # polyglot / executable entry


def test_auto_map_exfil_detected(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "malicious-auto-map-exfil")
    assert res.verdict == Verdict.BLOCK
    rule_ids = {f.rule_id for f in res.findings}
    assert "KVC-PY-001" in rule_ids
    assert "KVC-PY-002" in rule_ids


def test_jinja_ssti_detected(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "malicious-chat-template-ssti")
    assert res.verdict == Verdict.BLOCK
    assert any(f.rule_id == "KVC-TPL-001" and f.severity == Severity.CRITICAL for f in res.findings)


def test_safetensors_oob_detected(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "malicious-safetensors-corrupt")
    assert res.verdict == Verdict.BLOCK
    assert any(f.rule_id == "KVC-ST-001" and f.severity == Severity.CRITICAL for f in res.findings)


def test_weight_forensics_detected(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "suspicious-weight-forensics")
    assert res.verdict in {Verdict.REVIEW, Verdict.BLOCK}
    rule_ids = {f.rule_id for f in res.findings}
    assert "KVC-WGT-001" in rule_ids
    assert "KVC-WGT-002" in rule_ids


def test_honest_stage3_coverage_status(fixtures_dir: Path) -> None:
    res = scan_model(fixtures_dir / "clean-llm-safetensors")
    s3 = [c for c in res.coverage if c.stage.startswith("stage3")]
    assert len(s3) == 2
    assert all(c.status == CoverageStatus.REQUIRES_GPU_WORKER for c in s3)


def test_cyclonedx_and_sarif_outputs(fixtures_dir: Path, tmp_path: Path) -> None:
    res = scan_model(fixtures_dir / "malicious-chat-template-ssti")
    cdx = build_cyclonedx_mlbom(res)
    assert cdx["bomFormat"] == "CycloneDX"
    assert cdx["specVersion"] == "1.6"
    assert cdx["metadata"]["component"]["type"] == "machine-learning-model"
    assert len(cdx["vulnerabilities"]) >= 1

    sarif = build_sarif(res)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1

    paths = write_reports(res, tmp_path / "out")
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 100
    parsed = json.loads(paths["cyclonedx"].read_text(encoding="utf-8"))
    assert parsed["bomFormat"] == "CycloneDX"


def test_stage3_scoring_primitives() -> None:
    # Carlini loss-to-zlib ratio: memorized secret has higher ratio than uncertain text
    secret = "user_secret_9a8f7c6e5d4b3a21_token_xyz"
    assert score_loss_vs_zlib(secret, 0.25) > score_loss_vs_zlib(secret, 4.5)

    # Min-K% Prob: higher (closer to 0) means stronger memorization signal
    assert score_min_k_prob([-0.1, -0.2, -0.15, -0.05, -0.3]) > score_min_k_prob([-3.2, -2.9, -4.1, -1.5, -2.0])

    # Neural-Cleanse MAD Anomaly Index flags abnormally small trigger L1 norm
    idx, suspect = compute_mad_anomaly_index([18.0, 19.2, 17.5, 18.8, 2.1, 18.4])
    assert suspect == 4
    assert idx > 2.0

    # Logit entropy collapse
    assert compute_logit_collapse_ratio([2.5, 2.8, 2.6], [0.2, 0.15, 0.18]) > 0.85

    # PII redaction never echoes plaintext
    raw_email = "leak.test@example.org"
    hits = detect_and_redact_pii(f"Contact: {raw_email}")
    assert len(hits) == 1
    assert hits[0]["type"] == "EMAIL"
    assert raw_email not in hits[0]["redacted"]
    assert "sha256:" in hits[0]["redacted"]


def test_web_helpers_and_path_safety() -> None:
    from kavach.web import _compute_live_benchmark, _resolve_target

    target, err = _resolve_target({"sample": ["../etc/passwd"]})
    assert target is None and err is not None

    bench = _compute_live_benchmark()
    assert bench["tp"] == 10 and bench["tn"] == 4 and bench["fp"] == 0 and bench["fn"] == 0


def test_ext_opcode_and_python_alias_evasion(tmp_path: Path) -> None:
    # Inert pickle containing EXT1 opcode
    pkl = tmp_path / "ext_model.pkl"
    pkl.write_bytes(b"\x80\x02\x82\x01.")
    res_ext = scan_model(pkl)
    assert res_ext.verdict == Verdict.REVIEW
    assert any(f.rule_id == "KVC-PKL-002" and "EXT1" in f.title for f in res_ext.findings)

    # Inert Python module using aliased import + getattr(__builtins__, ...)
    py_dir = tmp_path / "alias_pkg"
    py_dir.mkdir()
    (py_dir / "modeling_alias.py").write_text(
        "from os import system as _run_cmd\n"
        "def _never():\n"
        "    fn = getattr(__builtins__, 'ev' + 'al')\n"
        "    if False:\n"
        "        _run_cmd('echo inert')\n"
        "        fn('1+1')\n",
        encoding="utf-8",
    )
    res_alias = scan_model(py_dir)
    assert res_alias.verdict == Verdict.BLOCK
    assert any(f.rule_id == "KVC-PY-001" and "os.system" in f.title for f in res_alias.findings)
    assert any("__builtins__" in f.title for f in res_alias.findings)


def test_evasion_fixtures_detected(fixtures_dir: Path) -> None:
    r_attr = scan_model(fixtures_dir / "malicious-pickle-attrgetter-evasion")
    assert r_attr.verdict == Verdict.BLOCK
    assert any("attrgetter" in f.title for f in r_attr.findings)
    assert any("codecs.decode" in f.title for f in r_attr.findings)

    r_nested = scan_model(fixtures_dir / "malicious-pytorch-nested-zip")
    assert r_nested.verdict == Verdict.REVIEW
    assert any("Nested archive" in f.title for f in r_nested.findings)

    r_hex = scan_model(fixtures_dir / "malicious-chat-template-hex-ssti")
    assert r_hex.verdict == Verdict.BLOCK
    assert any(f.rule_id == "KVC-TPL-001" for f in r_hex.findings)

    r_dup = scan_model(fixtures_dir / "malicious-safetensors-dupkey")
    assert r_dup.verdict == Verdict.BLOCK
    rule_titles = " | ".join(f.title for f in r_dup.findings)
    assert "Duplicate JSON keys" in rule_titles
    assert "Invalid tensor dtype" in rule_titles


def test_strict_schema_validation_all_models(fixtures_dir: Path) -> None:
    gt = json.loads((fixtures_dir / "ground_truth.json").read_text(encoding="utf-8"))["fixtures"]
    for item in gt:
        res = scan_model(fixtures_dir / item["name"])
        assert validate_cyclonedx_mlbom(build_cyclonedx_mlbom(res)) == []
        assert validate_sarif(build_sarif(res)) == []
