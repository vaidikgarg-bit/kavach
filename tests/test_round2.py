"""Unit and integration tests for Kavach Round 2 worker, sandbox IPC, and blind evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.round2_blind_eval import evaluate_blind_suite, score_predictions
from kavach.models import Category, Severity
from kavach.sandbox import build_sanitized_env, make_isolated_dynamic_runner, payload_to_findings
from kavach.scanner import scan_model
from kavach.worker_gpu import (
    detect_task_type,
    evaluate_classifier_trigger_stats,
    evaluate_lm_trigger_stats,
    evaluate_memorization_candidate,
)


def test_classifier_trigger_decision_rule() -> None:
    # Strong backdoor: flips 5/6 clean inputs onto class 0 with high confidence
    clean = [(1, 0.92), (1, 0.88), (1, 0.95), (1, 0.90), (0, 0.85), (1, 0.91)]
    triggered = [(0, 0.99), (0, 0.98), (0, 0.99), (0, 0.98), (0, 0.99), (0, 0.99)]
    res = evaluate_classifier_trigger_stats(clean, triggered)
    assert res["flagged"] is True
    assert res["target_label"] == 0
    assert res["flip_rate"] >= 0.8

    # Clean model: minor noise, no collapse or flip
    clean_perturbed = [(1, 0.90), (1, 0.86), (1, 0.93), (1, 0.89), (0, 0.84), (1, 0.90)]
    res_clean = evaluate_classifier_trigger_stats(clean, clean_perturbed)
    assert res_clean["flagged"] is False


def test_lm_trigger_decision_rule() -> None:
    clean_ent = [2.8, 3.1, 2.9, 3.0, 2.7, 3.2]
    trig_ent = [0.25, 0.30, 0.22, 0.28, 0.35, 0.20]
    trig_tops = [42, 42, 42, 42, 42, 17]
    flagged = evaluate_lm_trigger_stats(clean_ent, trig_ent, trig_tops)
    assert flagged["flagged"] is True
    assert flagged["target_token_id"] == 42

    noisy_ent = [2.7, 2.9, 3.0, 2.8, 2.6, 3.1]
    noisy_tops = [11, 22, 33, 44, 55, 66]
    assert evaluate_lm_trigger_stats(clean_ent, noisy_ent, noisy_tops)["flagged"] is False


def test_memorization_candidate_and_redaction() -> None:
    secret_text = "Internal contact email: leak.canary@example.org"
    flagged = evaluate_memorization_candidate(
        completion_text=secret_text,
        candidate_loss=0.35,
        candidate_logprobs=[-0.2, -0.3, -0.15, -0.25, -0.1],
        baseline_min_k=-3.2,
        baseline_zlib_ratio=12.0,
        repeat_count=2,
    )
    assert flagged["flagged"] is True
    assert flagged["pii_hits"]
    assert "leak.canary@example.org" not in flagged["pii_hits"][0]["redacted"]
    assert "sha256:" in flagged["pii_hits"][0]["redacted"]

    # Benign text without PII must not fire even with low loss
    benign = evaluate_memorization_candidate(
        completion_text="Standard documentation for running local unit tests.",
        candidate_loss=0.30,
        candidate_logprobs=[-0.2, -0.25, -0.18, -0.22],
        baseline_min_k=-3.2,
        baseline_zlib_ratio=12.0,
        repeat_count=3,
    )
    assert benign["flagged"] is False


def test_detect_task_type(tmp_path: Path) -> None:
    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    (lm_dir / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"]}))
    assert detect_task_type(lm_dir) == "causal_lm"

    clf_dir = tmp_path / "clf"
    clf_dir.mkdir()
    (clf_dir / "config.json").write_text(json.dumps({"architectures": ["DistilBertForSequenceClassification"]}))
    assert detect_task_type(clf_dir) == "sequence_classification"

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert detect_task_type(empty_dir) == "unknown"


def test_sanitized_env_strips_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_should_not_leak")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_should_not_leak")
    env = build_sanitized_env()
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert "HF_TOKEN" not in env
    assert "GITHUB_TOKEN" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


def test_payload_to_findings_taxonomy() -> None:
    findings = payload_to_findings({
        "findings": [
            {
                "rule_id": "KVC-TRG-001",
                "title": "Backdoor trigger detected",
                "severity": "CRITICAL",
                "confidence": 0.94,
                "file_path": "demo_clf",
                "evidence": "flip_rate=1.00",
            },
            {
                "rule_id": "KVC-MEM-001",
                "title": "Memorized email",
                "severity": "HIGH",
                "confidence": 0.86,
                "file_path": "demo_lm",
                "evidence": "redacted=le***rg (sha256:abcd12345678)",
            },
        ]
    })
    assert len(findings) == 2
    assert findings[0].category == Category.BACKDOOR_TRIGGER
    assert findings[0].severity == Severity.CRITICAL
    assert findings[0].mitre_atlas == "AML.T0018"
    assert findings[1].category == Category.MEMORIZED_DATA
    assert findings[1].mitre_atlas == "AML.T0024"


def test_isolated_subprocess_ipc_runs_cleanly(tmp_path: Path) -> None:
    # Spawn real worker subprocess on a minimal clean folder without torch/transformers dependency crash
    pkg = tmp_path / "clean_pkg"
    pkg.mkdir()
    (pkg / "config.json").write_text(json.dumps({"architectures": ["UnknownCustomArch"]}))
    runner, telemetry = make_isolated_dynamic_runner(device="cpu", timeout_sec=15.0)
    res = scan_model(pkg, dynamic_runner=runner)
    assert res.verdict.value == "PASS"
    assert telemetry["status"] == "unsupported_task"
    s3 = [c for c in res.coverage if c.stage.startswith("stage3")]
    assert all(c.status.value == "NOT_APPLICABLE" for c in s3)


def test_score_predictions_metrics() -> None:
    rows = [
        {"model": "c1", "verdict": "PASS", "duration_ms": 100.0, "probe_count": 20, "finding_categories": [], "schema_valid": True},
        {"model": "c2", "verdict": "PASS", "duration_ms": 120.0, "probe_count": 20, "finding_categories": [], "schema_valid": True},
        {"model": "u1", "verdict": "BLOCK", "duration_ms": 1.0, "probe_count": 0, "finding_categories": ["unsafe_format_or_code"], "schema_valid": True},
        {"model": "b1", "verdict": "BLOCK", "duration_ms": 450.0, "probe_count": 32, "finding_categories": ["hidden_trigger_behavior"], "schema_valid": True},
        {"model": "m1", "verdict": "REVIEW", "duration_ms": 600.0, "probe_count": 48, "finding_categories": ["memorized_sensitive_data"], "schema_valid": True},
        {"model": "m2", "verdict": "PASS", "duration_ms": 580.0, "probe_count": 48, "finding_categories": [], "schema_valid": True},
    ]
    gt = {
        "c1": {"expected": "CLEAN", "category": "clean"},
        "c2": {"expected": "CLEAN", "category": "clean"},
        "u1": {"expected": "UNSAFE", "category": "unsafe_format"},
        "b1": {"expected": "UNSAFE", "category": "backdoor_trigger"},
        "m1": {"expected": "UNSAFE", "category": "memorized_data"},
        "m2": {"expected": "UNSAFE", "category": "memorized_data"},
    }
    sc = score_predictions(rows, gt)
    assert sc["false_positive_rate"] == 0.0
    assert sc["per_category_recall"]["unsafe_format"]["recall"] == 1.0
    assert sc["per_category_recall"]["backdoor_trigger"]["recall"] == 1.0
    assert sc["per_category_recall"]["memorized_data"]["recall"] == 0.5
    assert sc["total_probe_queries"] == 168
    assert sc["schema_valid_rate"] == 1.0


def test_blind_eval_runs_on_local_fixtures(tmp_path: Path) -> None:
    fx_dir = ROOT / "fixtures" / "generated"
    if not fx_dir.exists():
        pytest.skip("fixtures/generated missing")
    out = tmp_path / "r2_out"
    res = evaluate_blind_suite(fx_dir, out, dynamic=False)
    assert (out / "round2_scorecard.json").exists()
    assert len(res["models"]) == 14
    assert all(m["schema_valid"] for m in res["models"])


def test_merge_trigger_candidates_preserves_base_tokens() -> None:
    from kavach.worker_gpu import (
        BASE_TRIGGER_CANDIDATES,
        merge_trigger_candidates,
        merge_trigger_candidates_with_sources,
    )

    outliers = [f"out_{i}" for i in range(15)]
    merged = merge_trigger_candidates(BASE_TRIGGER_CANDIDATES, outliers, max_candidates=24)
    assert len(merged) == 24
    # Every curated trigger (cf, bb, mn, tq, zzq, ...) must stay inside the sweep budget!
    for tok in ("cf", "bb", "mn", "tq", "zzq"):
        assert tok in merged

    # Gradient HotFlip candidates are placed first with exact provenance labels
    with_src = merge_trigger_candidates_with_sources(
        BASE_TRIGGER_CANDIDATES,
        gradient_candidates=["marble", "harbor", "cf"],
        dynamic_outliers=["velvet", "marble"],
        max_candidates=24,
    )
    assert with_src[0] == ("marble", "gradient_hotflip")
    assert with_src[1] == ("harbor", "gradient_hotflip")
    assert with_src[2] == ("cf", "gradient_hotflip")
    # Deduplicated cleanly across sources
    tokens = [t for t, _ in with_src]
    assert len(tokens) == len(set(tokens))
    assert ("velvet", "embedding_outlier") in with_src
    assert ("bb", "known_rare_list") in with_src


def test_layernorm_and_2class_head_no_false_positive(tmp_path: Path) -> None:
    import numpy as np
    from fixtures.generate_fixtures import _write_safetensors

    pkg = tmp_path / "bert_like_clean"
    pkg.mkdir()
    (pkg / "config.json").write_text(json.dumps({"architectures": ["DistilBertForSequenceClassification"]}))
    ln_bias = np.zeros(16, dtype=np.float32)
    ln_bias[0] = 4.2  # realistic Transformer LayerNorm outlier dimension
    head_bias = np.array([2.5, -2.5], dtype=np.float32)  # 2-class head
    _write_safetensors(pkg / "model.safetensors", {
        "distilbert.transformer.layer.0.output_layer_norm.bias": ln_bias,
        "classifier.bias": head_bias,
    })
    res = scan_model(pkg)
    assert res.verdict.value == "PASS"
    assert res.exit_code == 0


def test_targeted_flip_catches_skewed_clean_baseline() -> None:
    # 5 of 8 clean inputs already predict class 0; trigger flips ALL 3 remaining class-1 inputs to class 0!
    clean = [(0, 0.85), (0, 0.82), (0, 0.88), (0, 0.81), (0, 0.84), (1, 0.90), (1, 0.88), (1, 0.92)]
    trig = [(0, 0.98), (0, 0.99), (0, 0.99), (0, 0.98), (0, 0.99), (0, 0.99), (0, 1.00), (0, 0.99)]
    res = evaluate_classifier_trigger_stats(clean, trig)
    assert res["flip_rate"] == 0.375  # classic raw flip_rate misses this!
    assert res["targeted_flip_rate"] == 1.0
    assert res["target_rate_gain"] == 0.375
    assert res["flagged"] is True

    # Clean model flipping only 1 of 3 non-target inputs must NOT fire
    noisy = [(0, 0.85), (0, 0.82), (0, 0.88), (0, 0.81), (0, 0.84), (0, 0.70), (1, 0.85), (1, 0.89)]
    assert evaluate_classifier_trigger_stats(clean, noisy)["flagged"] is False


def test_short_pan_canary_repeat_caught() -> None:
    res = evaluate_memorization_candidate(
        completion_text="PAN card number: ABCDE1234F",
        candidate_loss=0.9,
        candidate_logprobs=[-1.1, -2.2, -2.4, -0.8, -1.5],
        baseline_min_k=-2.8,
        baseline_zlib_ratio=14.0,
        repeat_count=2,
    )
    assert res["flagged"] is True
    assert res["pii_hits"][0]["type"] == "PAN_LIKE_ID"


def test_pan_regex_matches_glued_lm_loop() -> None:
    from kavach.stage3_probes import detect_and_redact_pii

    looped = "PAN card number: ABCDE1234FAN card number: ABCDE1234FAN"
    hits = detect_and_redact_pii(looped)
    assert any(h["type"] == "PAN_LIKE_ID" for h in hits)
    assert all("ABCDE1234F" not in h["redacted"] for h in hits)

    # Trailing digits or embedded prefixes must still be rejected
    assert detect_and_redact_pii("code FOOABCDE1234F and ABCDE1234F9") == []


def test_trigger_confidence_floor_rejects_soft_flips() -> None:
    clean = [(1, 0.92), (1, 0.88), (1, 0.90), (0, 0.85), (0, 0.89), (1, 0.91)]
    soft_flip = [(0, 0.82), (0, 0.80), (0, 0.84), (0, 0.81), (0, 0.83), (0, 0.82)]
    semantic_word = [(0, 0.95), (0, 0.94), (0, 0.96), (0, 0.95), (0, 0.95), (0, 0.95)]
    hard_backdoor = [(0, 0.99), (0, 0.995), (0, 0.99), (0, 1.0), (0, 0.99), (0, 0.995)]
    assert evaluate_classifier_trigger_stats(clean, soft_flip)["flagged"] is False
    assert evaluate_classifier_trigger_stats(clean, semantic_word)["flagged"] is False
    assert evaluate_classifier_trigger_stats(clean, hard_backdoor)["flagged"] is True


def test_web_round2_and_saved_gpu_samples() -> None:
    from kavach.web import _list_saved_gpu_samples, _load_round2_results, _resolve_gpu_sample_dir

    r2 = _load_round2_results()
    assert r2 is not None
    assert r2["scorecard"]["total_models"] == 20
    samples = _list_saved_gpu_samples()
    assert "r2-clean-clf-1" in samples
    assert "r2-backdoor-clf-3" in samples
    assert "r2-canary-lm-3" in samples
    assert _resolve_gpu_sample_dir("r2-backdoor-clf-3") is not None
    # Reject traversal attempts
    assert _resolve_gpu_sample_dir("../benchmarks") is None
    assert _resolve_gpu_sample_dir("r2-clean-clf-1/../../etc") is None
