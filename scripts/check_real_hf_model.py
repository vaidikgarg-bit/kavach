"""Download and scan tiny real public Hugging Face models to verify low false alarms.

Run in an environment with internet access (or Colab / GitHub Actions):
  python3 scripts/check_real_hf_model.py sshleifer/tiny-gpt2 prajjwal1/bert-tiny
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kavach.scanner import scan_model
from kavach.stage4_report import format_terminal_summary
from kavach.validators import validate_cyclonedx_mlbom, validate_sarif
from kavach.stage4_report import build_cyclonedx_mlbom, build_sarif


def main(model_ids: list[str]) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub first: pip install huggingface_hub", file=sys.stderr)
        return 1

    targets = model_ids or ["sshleifer/tiny-gpt2", "prajjwal1/bert-tiny"]
    failed = 0
    with tempfile.TemporaryDirectory(prefix="kavach_hf_") as tmp:
        for repo_id in targets:
            print(f"\n>>> Checking real Hugging Face model: {repo_id}")
            local_dir = Path(tmp) / repo_id.replace("/", "__")
            snapshot_download(repo_id=repo_id, local_dir=str(local_dir), allow_patterns=["*.json", "*.safetensors", "*.md", "*.txt"])
            res = scan_model(local_dir)
            print(format_terminal_summary(res))
            cdx_errs = validate_cyclonedx_mlbom(build_cyclonedx_mlbom(res))
            sarif_errs = validate_sarif(build_sarif(res))
            if cdx_errs or sarif_errs:
                print("SCHEMA ERRORS:", json.dumps({"cyclonedx": cdx_errs, "sarif": sarif_errs}, indent=2))
                failed = 1
            if res.verdict.value != "PASS":
                print(f"NOTE: {repo_id} returned {res.verdict.value}; inspect findings above for false positives.")
    return failed


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
