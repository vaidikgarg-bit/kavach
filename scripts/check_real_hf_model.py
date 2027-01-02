"""Download and scan real public Hugging Face models to verify low false alarms.

Run in an environment with internet access (or Colab / GitHub Actions):
  python3 scripts/check_real_hf_model.py sshleifer/tiny-gpt2 prajjwal1/bert-tiny
  python3 scripts/check_real_hf_model.py --dynamic \
    distilbert/distilbert-base-uncased-finetuned-sst-2-english \
    distilgpt2 openai-community/gpt2
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kavach.sandbox import make_isolated_dynamic_runner
from kavach.scanner import scan_model
from kavach.stage4_report import build_cyclonedx_mlbom, build_sarif, format_terminal_summary, write_reports
from kavach.validators import validate_cyclonedx_mlbom, validate_sarif


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and scan public Hugging Face models with Kavach.")
    parser.add_argument("models", nargs="*", help="Hugging Face repo IDs to scan")
    parser.add_argument("--dynamic", action="store_true", help="Enable isolated Stage 3 GPU/CPU probing")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--out", help="Optional directory to save per-model reports and summary JSON")
    args = parser.parse_args(argv)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first: pip install huggingface_hub", file=sys.stderr)
        return 1

    default_targets = (
        [
            "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            "distilgpt2",
            "openai-community/gpt2",
        ]
        if args.dynamic
        else ["sshleifer/tiny-gpt2", "prajjwal1/bert-tiny"]
    )
    targets = args.models or default_targets
    failed = 0
    summary_rows: list[dict[str, object]] = []
    out_root = Path(args.out) if args.out else None

    with tempfile.TemporaryDirectory(prefix="kavach_hf_") as tmp:
        for repo_id in targets:
            print(f"\n>>> Checking real Hugging Face model: {repo_id}")
            local_dir = Path(tmp) / repo_id.replace("/", "__")
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
                allow_patterns=["*.json", "*.safetensors", "*.md", "*.txt", "*.model"],
                ignore_patterns=["*.bin", "*.h5", "*.msgpack", "*.ot", "flax_*", "tf_*"],
            )
            runner, tel = (
                make_isolated_dynamic_runner(device=args.device, timeout_sec=args.timeout)
                if args.dynamic
                else (None, {"status": "static_only", "probe_count": 0})
            )
            res = scan_model(local_dir, dynamic_runner=runner)
            print(format_terminal_summary(res))
            if args.dynamic:
                print(
                    f"Worker telemetry: status={tel.get('status')} device={tel.get('device')} "
                    f"probes={tel.get('probe_count', 0)} load_ms={tel.get('load_ms', 0.0)} "
                    f"probe_ms={tel.get('probe_ms', 0.0)}"
                )
            if out_root:
                write_reports(res, out_root / repo_id.replace("/", "__"))

            cdx_errs = validate_cyclonedx_mlbom(build_cyclonedx_mlbom(res))
            sarif_errs = validate_sarif(build_sarif(res))
            if cdx_errs or sarif_errs:
                print("SCHEMA ERRORS:", json.dumps({"cyclonedx": cdx_errs, "sarif": sarif_errs}, indent=2))
                failed = 1
            if res.verdict.value != "PASS":
                print(f"NOTE: {repo_id} returned {res.verdict.value}; inspect findings above for false positives.")
            summary_rows.append({
                "repo_id": repo_id,
                "verdict": res.verdict.value,
                "risk_score": res.risk_score,
                "total_duration_ms": round(res.total_duration_ms, 2),
                "worker_status": tel.get("status", "static_only"),
                "probe_count": tel.get("probe_count", 0),
                "load_ms": tel.get("load_ms", 0.0),
                "probe_ms": tel.get("probe_ms", 0.0),
                "findings": [
                    {"rule_id": f.rule_id, "severity": f.severity.value, "evidence": f.evidence}
                    for f in res.findings
                ],
                "schema_valid": not cdx_errs and not sarif_errs,
            })

    if out_root:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "hf_real_summary.json").write_text(json.dumps({"models": summary_rows}, indent=2), encoding="utf-8")
        print(f"\nSaved summary to {out_root / 'hf_real_summary.json'}")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
