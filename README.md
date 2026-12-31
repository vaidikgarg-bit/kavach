# Kavach

Kavach is a zero-execution security scanner for open-weight models. It inspects model packages before deployment without running `pickle.loads()`, `torch.load()`, or bundled custom Python code, and emits a CycloneDX 1.6 ML-BOM, SARIF 2.1.0 report, JSON output, and an HTML report.

Built for the India AI Fest 2027 Hackathon (Problem Statement 1: Check the weights).

## Pipeline

1. Stage 0 (intake): computes SHA-256 digests for every file, detects model formats, and reads metadata from `config.json`, `tokenizer_config.json`, and model cards.
2. Stage 1 (static scan, CPU): runs `pickletools` opcode and stack taint analysis (`.pkl`, `.pt`, `.bin`, dynamic `STACK_GLOBAL`), checks PyTorch ZIP archives for polyglot trailing bytes, ZipSlip paths, and executable members, audits Hugging Face `auto_map` Python code via `ast`, detects Jinja2 SSTI patterns in `chat_template`, validates `safetensors` header offsets and overlaps, and checks ONNX path traversal and Keras `Lambda` layers. Critical findings trigger fail-fast exit before weight or dynamic loading.
3. Stage 2 (weight forensics, zero `torch.load`): reads raw `safetensors` buffers to check byte entropy, `NaN`/`Inf` values, classifier bias skew (MAD z-score), and 2D SVD rank-1 concentration.
4. Stage 3 (dynamic probes, Round 2 GPU worker): includes scoring primitives for Neural-Cleanse MAD anomaly index, LLM logit-entropy collapse, Carlini et al. loss-to-zlib ratio, Shi et al. Min-K% Prob, and redacted PII/secret fingerprinting. When run without a GPU worker, Stage 3 reports `REQUIRES_GPU_WORKER` instead of fabricated results.
5. Stage 4 (reporting and CI gate): writes `ai-bom.cdx.json` (CycloneDX 1.6), `report.sarif` (SARIF 2.1.0), `report.html`, and `scan-result.json`, returning exit code `0` (`PASS`), `1` (`REVIEW`), or `2` (`BLOCK`).

## Usage

```bash
pip install -e ".[dev]"
kavach scan ./path/to/model --out ./reports
kavach serve --port 8765
```

Run tests and the synthetic benchmark:

```bash
pytest -v
python3 benchmarks/run_benchmark.py
```

## Preliminary benchmark

Running `benchmarks/run_benchmark.py` against the 14 inert synthetic packages (4 clean, 10 unsafe, evasive, or anomalous) checks Stage 0, Stage 1, Stage 2, and Stage 4:

- TP: 10, TN: 4, FP: 0, FN: 0
- Mean latency: 0.99 ms per model (P95: 2.47 ms)
- All 8 critical static exploits halted via fail-fast before Stage 2 or Stage 3

Live Stage 3 GPU benchmarking on clean and poisoned open-weight models is planned for Round 2 using [notebooks/kavach_round2_colab.ipynb](notebooks/kavach_round2_colab.ipynb). Run `python3 scripts/check_real_hf_model.py` in an environment with internet access to scan small public Hugging Face models.

## Container isolation

Build and run Kavach with no network and a read-only root filesystem:

```bash
docker build -t kavach:0.1.0 .
docker run --rm --network=none --read-only --tmpfs /tmp:size=64m \
  --memory=512m --cpus=1 --cap-drop=ALL --security-opt=no-new-privileges \
  -v "$(pwd)/path/to/model:/model:ro" kavach:0.1.0 scan /model
```

## License

MIT. See [LICENSE](LICENSE).
