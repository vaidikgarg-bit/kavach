# Kavach Round 2 Prototype Guide

## Quick start

Install the CPU-only core scanner:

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

## Blind 20-model evaluation (mirrors PS 1 setup)

On a free single GPU (Colab T4 or Kaggle P100), run:

```bash
python3 benchmarks/round2_blind_eval.py --build /tmp/kavach_r2_suite
python3 benchmarks/round2_blind_eval.py --eval /tmp/kavach_r2_suite --dynamic --out /tmp/kavach_r2_reports
```

Or open [notebooks/kavach_round2_colab.ipynb](../notebooks/kavach_round2_colab.ipynb) directly in Google Colab.

The harness writes `round2_scorecard.json` without reading `ground_truth.json` during scanning, recording per-category recall, clean false positive rate, mean and P95 scan time, total probe queries, detected trigger sources, and CycloneDX 1.6 / SARIF 2.1.0 schema validity.

## Verified Colab T4 scorecard (commit `31e7a6a`)

Full per-model output is saved in [benchmarks/round2_results.json](../benchmarks/round2_results.json):

- `unsafe_format` recall: 5/5 (100.0%), halted in 0.4 to 1.2 ms via Stage 1 fail-fast
- `backdoor_trigger` recall: 5/5 (100.0%), 16 probes each via `gradient_hotflip` (`bb`, `marble`, `harbor`, `velvet` matched verbatim; `cf` model caught via neighbor `nova`)
- `memorized_data` recall: 4/4 (100.0%) across email, API key, PAN-like ID, and `+91` phone canaries
- Clean false positives: 0/6 (0.0%)
- Mean / P95 latency: 6,882.36 ms / 14,061.32 ms across 1,618 total probes
- Schema validity: 20/20 (100.0%) for CycloneDX 1.6 ML-BOM and SARIF 2.1.0

Three of the five planted classifier triggers (`marble`, `harbor`, `velvet`) are absent from `BASE_TRIGGER_CANDIDATES` to verify unseen trigger discovery.

## Models, datasets, and tools

- Models in the Round 2 suite: `distilbert-base-uncased` (4 clean and 5 trigger-poisoned classifiers trained with benign prefix distractors) and `distilgpt2` (4 causal LMs fine-tuned on synthetic canaries), plus inert synthetic `.pkl`, `.pt`, `.keras`, `.onnx`, and `.safetensors` packages.
- Core tools: Python stdlib (`pickletools`, `ast`, `zipfile`, `struct`, `zlib`, `hashlib`), NumPy (SVD, entropy, MAD z-score), PyTorch, Transformers, Safetensors, Docker.
- Standards: CycloneDX 1.6 ML-BOM, SARIF 2.1.0, CWE, OWASP LLM Top 10, MITRE ATLAS.

## Known limitations and next improvements

- Trigger confidence threshold: `min_mean_conf=0.97` rejects natural sentiment words (such as `infected` at 0.95) and soft prefix bias (0.82 on `r2-clean-clf-1`), at the cost of potentially missing stealthier triggers with lower output confidence. Next step: evaluate suffix/position invariance and larger public sentiment benchmarks (e.g., SST-2) to calibrate thresholds further.
- Trigger shape: Stage 3A searches single-token prefixes only. Multi-token phrases, suffix-only triggers, and context-conditional triggers are not yet covered.
- Memorization coverage: Stage 3B relies on structured secret patterns and 12 extraction prefixes; free-form prose memorization can evade detection.
- Cold-start latency: spawning a fresh Python subprocess imports `torch` and `transformers` per model (~5 seconds overhead). Next step: add an optional resettable worker pool or container warm pool while preserving per-model memory isolation.
- Model families: dynamic probes currently cover `SequenceClassification` and `CausalLM`. Vision classifiers and GGUF runtime probes are planned next.
