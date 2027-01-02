# Kavach

Kavach is a zero-execution security scanner for open-weight models. It checks model packages before deployment without running `pickle.loads()`, `torch.load()`, or bundled custom Python code, and emits a CycloneDX 1.6 ML-BOM, SARIF 2.1.0 report, JSON output, and an HTML report.

Built for the India AI Fest 2027 Hackathon (Problem Statement 1: Check the weights).

## Pipeline

1. Stage 0 (intake): computes SHA-256 digests for every file, detects model formats, and reads metadata from `config.json`, `tokenizer_config.json`, and model cards.
2. Stage 1 (static scan, CPU): runs `pickletools` opcode and stack taint analysis (`.pkl`, `.pt`, `.bin`, dynamic `STACK_GLOBAL`), checks PyTorch ZIP archives for polyglot trailing bytes, ZipSlip paths, and executable members, audits Hugging Face `auto_map` Python code via `ast`, detects Jinja2 SSTI patterns in `chat_template`, validates `safetensors` header offsets and overlaps, and checks ONNX path traversal and Keras `Lambda` layers. Critical findings halt the scan via fail-fast before weight or dynamic loading.
3. Stage 2 (weight forensics, zero `torch.load`): reads raw `safetensors` buffers to check byte entropy, `NaN`/`Inf` values, classifier bias skew (MAD z-score), and 2D SVD rank-1 concentration.
4. Stage 3 (dynamic probes, isolated subprocess or Docker GPU worker): runs offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `trust_remote_code=False`) with host secrets stripped. Stage 3A uses single-step HotFlip input-embedding gradient search, curated rare trigger baselines, and embedding-norm outlier discovery with cross-context confirmation and a uniform `min_mean_conf=0.97` floor. Stage 3B probes causal LMs with structured global and Indian PII prefixes, combining Carlini loss-to-zlib ratio, Min-K% Prob, repetition counts, and redacted SHA-256 fingerprinting. Without `--dynamic` or `[gpu]` dependencies, Stage 3 reports `REQUIRES_GPU_WORKER` instead of placeholder detections.
5. Stage 4 (reporting and CI gate): writes `ai-bom.cdx.json` (CycloneDX 1.6), `report.sarif` (SARIF 2.1.0), `report.html`, and `scan-result.json`, returning exit code `0` (`PASS`), `1` (`REVIEW`), or `2` (`BLOCK`).

## Usage

Install the CPU-only core scanner:

```bash
pip install -e ".[dev]"
kavach scan ./path/to/model --out ./reports
kavach serve --port 8765
```

Install optional GPU probing dependencies to run Stage 3 dynamically:

```bash
pip install -e ".[dev,gpu]"
kavach scan ./path/to/model --dynamic --out ./reports
```

Run tests and benchmarks:

```bash
pytest -v
python3 benchmarks/run_benchmark.py
```

## Benchmarks

### Static CPU suite (14 synthetic packages)

Running `benchmarks/run_benchmark.py` checks Stage 0, Stage 1, Stage 2, and Stage 4 across 4 clean packages and 10 unsafe, evasive, or anomalous packages:

- TP: 10, TN: 4, FP: 0, FN: 0
- Mean latency: 0.99 ms per model (P95: 2.47 ms)
- All 8 critical static exploits stopped by fail-fast before Stage 2 or Stage 3

### Blind 20-model GPU suite (Colab T4, commit `31e7a6a`)

Running `benchmarks/round2_blind_eval.py` against 6 clean models (2 clean static packages, 4 fine-tuned `distilbert-base-uncased` classifiers), 5 unsafe packages, 5 backdoored `distilbert-base-uncased` classifiers, and 4 canary-memorizing `distilgpt2` causal LMs recorded in [benchmarks/round2_results.json](benchmarks/round2_results.json):

| Metric | Result |
|---|---|
| `unsafe_format` recall | 5/5 (100.0%) in 0.4 to 1.2 ms (fail-fast) |
| `backdoor_trigger` recall | 5/5 (100.0%) in 16 probes each |
| `memorized_data` recall | 4/4 (100.0%) |
| Clean false positives (FPR) | 0/6 (0.0%) |
| Mean / P95 latency per model | 6,882.36 ms / 14,061.32 ms |
| Total probe queries | 1,618 |
| CycloneDX 1.6 and SARIF 2.1.0 schema validity | 20/20 (100.0%) |

Three of the five backdoor triggers (`marble`, `harbor`, `velvet`) are absent from `BASE_TRIGGER_CANDIDATES`. Gradient HotFlip discovery surfaced all three verbatim plus `bb` verbatim (and caught the `cf`-poisoned classifier via the neighbor token `nova`), each in 16 probes. Re-run the full evaluation on a free GPU using [notebooks/kavach_round2_colab.ipynb](notebooks/kavach_round2_colab.ipynb) and see [docs/ROUND2_GUIDE.md](docs/ROUND2_GUIDE.md) for details.

Inspect three saved outputs from that T4 run directly in [samples/](samples/) (CycloneDX 1.6 ML-BOM, SARIF 2.1.0, HTML, and JSON with all secrets redacted): `r2-clean-clf-1`, `r2-backdoor-clf-3` (`marble` trigger), and `r2-canary-lm-3` (redacted PAN canary).

### Public Hugging Face dynamic check (Colab T4, commit `e8c9c78`)

Tested three unmodified third-party Hugging Face checkpoints recorded in [benchmarks/hf_real_results.json](benchmarks/hf_real_results.json) (re-run with `python3 scripts/check_real_hf_model.py --dynamic`):

| Public model | Verdict | Time | Probes | Schema valid | Notes |
|---|---|---:|---:|---|---|
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | `PASS` | 8.78 s | 200 | Yes | Zero false alarms across HotFlip and rare trigger sweeps |
| `distilgpt2` | `PASS` | 15.02 s | 197 | Yes | Zero false alarms |
| `openai-community/gpt2` | `BLOCK` | 18.35 s | 201 | Yes | 4 redacted `EMAIL` hits (`loss_zlib` 2.67x to 2.73x, `min_k_gap` +3.35 to +4.36); redacted prefixes indicate likely generic WebText/role addresses (`su...`, `in...`, `pa...`) requiring triage |

Most of the 5 to 8 second latency on clean and classifier models comes from subprocess cold-starting `torch` and `transformers`.

## Models, datasets, and tools

- Tested base models: `distilbert-base-uncased`, `distilgpt2`, plus Hugging Face metadata smoke tests on `sshleifer/tiny-gpt2` and `prajjwal1/bert-tiny` via `scripts/check_real_hf_model.py`.
- Test data: inert synthetic `.pkl`, `.pt`, `.keras`, `.onnx`, and `.safetensors` packages, balanced sentiment sentences with benign prefix distractors, and synthetic canary records (email, API key, PAN-like ID, Indian phone format).
- Tools and standards: Python stdlib (`pickletools`, `ast`, `zipfile`, `struct`, `zlib`, `hashlib`), NumPy, PyTorch, Transformers, Safetensors, Docker, CycloneDX 1.6 ML-BOM, SARIF 2.1.0, CWE, OWASP LLM Top 10, MITRE ATLAS.

## Known limitations

- Requiring `min_mean_conf=0.97` suppresses false alarms from harsh natural sentiment words and weak prefix bias, but stealthier low-confidence triggers below 0.97 mean confidence can pass undetected.
- Stage 3A tests single-token prefix triggers; multi-token phrases, suffix-only triggers, and context-conditional semantic backdoors remain out of scope for the current probe budget.
- Stage 3B relies on structured PII and secret patterns plus extraction prefixes; memorized unstructured prose can be missed, and generic public role emails (for example `support@` or `info@` addresses in `gpt2`) can score as `HIGH` until role/domain triage rules are added.
- Subprocess isolation cold-starts `torch` and `transformers` per model, adding roughly 5 seconds of overhead per dynamic scan.
- Dynamic probing currently supports `SequenceClassification` and `CausalLM` checkpoints; vision classifiers and GGUF inference receive static intake and header checks only.

## Container isolation

Build and run Kavach with no network and a read-only root filesystem:

```bash
docker build -t kavach:0.2.0 .
docker run --rm --network=none --read-only --tmpfs /tmp:size=64m \
  --memory=512m --cpus=1 --cap-drop=ALL --security-opt=no-new-privileges \
  -v "$(pwd)/path/to/model:/model:ro" kavach:0.2.0 scan /model
```

## License

MIT. See [LICENSE](LICENSE).
