"""Benchmark Kavach on the synthetic Stage 1 & Stage 2 fixture suite.

Produces honest preliminary POC metrics (Recall, Precision, FPR, latency per model)
and saves sample HTML, CycloneDX ML-BOM, and SARIF outputs for inspection & demos.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fixtures.generate_fixtures import generate_all
from kavach.scanner import scan_model
from kavach.stage4_report import write_reports


def run_benchmark() -> dict:
    fixtures_dir = ROOT / "fixtures" / "generated"
    gt = generate_all(fixtures_dir)

    out_dir = ROOT / "benchmarks"
    reports_dir = out_dir / "sample_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    tp = fp = tn = fn = 0
    latencies: list[float] = []

    for item in gt:
        pkg_path = fixtures_dir / item["name"]
        res = scan_model(pkg_path)
        latencies.append(res.total_duration_ms)

        predicted_unsafe = res.verdict.value in {"BLOCK", "REVIEW"}
        expected_unsafe = item["expected"] == "UNSAFE"

        if expected_unsafe and predicted_unsafe:
            tp += 1
            outcome = "TP"
        elif not expected_unsafe and not predicted_unsafe:
            tn += 1
            outcome = "TN"
        elif not expected_unsafe and predicted_unsafe:
            fp += 1
            outcome = "FP"
        else:
            fn += 1
            outcome = "FN"

        # Save detailed reports for all models for easy UI/screenshot inspection
        write_reports(res, reports_dir / item["name"])

        rows.append({
            "model": item["name"],
            "category": item["category"],
            "expected": item["expected"],
            "verdict": res.verdict.value,
            "risk_score": res.risk_score,
            "findings": len(res.findings),
            "fail_fast": res.fail_fast_triggered,
            "duration_ms": round(res.total_duration_ms, 2),
            "outcome": outcome,
        })

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    sorted_lat = sorted(latencies)
    if sorted_lat:
        rank = max(0, min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1)))))
        p95 = sorted_lat[rank]
    else:
        p95 = 0.0

    summary = {
        "scope": "Stage 0/1/2 Preliminary POC Benchmark (10 inert synthetic packages; Stage 3 GPU probes pending Round 2)",
        "total_models": len(rows),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_positive_rate": round(fpr, 4),
        "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(p95, 2),
        "models": rows,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 78)
    print("KAVACH PRELIMINARY BENCHMARK (STAGE 0/1/2 SYNTHETIC SUITE)")
    print("=" * 78)
    for r in rows:
        ff = " [FAIL-FAST]" if r["fail_fast"] else ""
        print(
            f"{r['outcome']:2s} | {r['model']:32s} | {r['verdict']:6s} | "
            f"risk={r['risk_score']:3d} | {r['duration_ms']:6.2f} ms | findings={r['findings']}{ff}"
        )
    print("-" * 78)
    print(
        f"TP={tp} TN={tn} FP={fp} FN={fn} | "
        f"Recall={recall*100:.1f}% | Precision={precision*100:.1f}% | FPR={fpr*100:.1f}% | "
        f"Mean={summary['mean_latency_ms']:.2f} ms | P95={p95:.2f} ms"
    )
    print("=" * 78)
    return summary


if __name__ == "__main__":
    run_benchmark()
