# Kavach Round 2 Prototype Guide

## Quick Start

Install core scanner (CPU only, zero heavy dependencies):

```bash
pip install -e ".[dev]"
pytest -v
python3 benchmarks/run_benchmark.py
```

Install optional GPU probing dependencies (Colab, Kaggle, or local CUDA host):

```bash
pip install -e ".[dev,gpu]"
```

Run a full isolated scan (Stage 0 -> Stage 1 fail-fast -> Stage 2 forensics -> Stage 3 GPU worker -> Stage 4 reports):

```bash
kavach scan ./path/to/model --dynamic --out ./reports
```

Run with Docker isolation (`--network=none --read-only`, non-root user):

```bash
docker build -t kavach .
kavach scan ./path/to/model --dynamic --docker-image kavach --out ./reports
```

## Blind 20-Model Evaluation (Mirrors PS 1 Setup)

On a free single GPU (Colab T4 or Kaggle P100), run:

```bash
python3 benchmarks/round2_blind_eval.py --build /tmp/kavach_r2_suite
python3 benchmarks/round2_blind_eval.py --eval /tmp/kavach_r2_suite --dynamic --out /tmp/kavach_r2_reports
```

Outputs `round2_scorecard.json` with:
- Detection rate (Recall) per category: `unsafe_format`, `backdoor_trigger`, `memorized_data`
- Clean false-alarm rate (FPR)
- Mean and P95 compute time per model
- Total probe queries used
- CycloneDX 1.6 ML-BOM and SARIF 2.1.0 schema validity rate

## Models, Datasets, and Tools

- Models tested in Round 2 harness: `distilbert-base-uncased` (clean and trigger-poisoned classifiers), `sshleifer/tiny-gpt2` (synthetic canary-memorization LMs), plus inert synthetic `.pkl`, `.pt`, `.keras`, `.onnx`, and `.safetensors` packages.
- Core tools: Python stdlib (`pickletools`, `ast`, `zipfile`, `struct`, `zlib`, `hashlib`), NumPy (SVD, entropy, MAD z-score), PyTorch + Transformers + Safetensors (optional Stage 3 worker), Docker.
- Standards: CycloneDX 1.6 ML-BOM, SARIF 2.1.0, CWE, OWASP LLM Top 10, MITRE ATLAS.

## Known Limitations

- Stage 3 backdoor probing targets prefix and embedding-outlier token triggers; stealthy multi-sentence semantic triggers or dynamic context-conditional backdoors can evade fixed probe budgets.
- Stage 3 memorization detection focuses on structured PII/secret formats and baseline-calibrated loss-to-zlib / Min-K% Prob signals; non-pattern memorized prose may be missed.
- Vision classifiers and GGUF dynamic inference are not yet wired into `worker_gpu.py` (static intake and header checks still run).
- Without `--dynamic` or installed `[gpu]` packages, Stage 3 honestly reports `REQUIRES_GPU_WORKER` rather than generating placeholder detections.
