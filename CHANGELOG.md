# Changelog

All notable changes to `subbit-runtime` are documented here.

## [0.4.0] - 2026-12-08

### Added
- **CPU-Offloaded Block-Wise PTQ & Streaming Evaluation (`--offload`):** Streams transformer blocks one at a time from host CPU RAM onto a 4 GB GPU, enabling end-to-end compression and WikiText-2 evaluation of 1.5B–3B+ Hugging Face models inside 4 GB VRAM.
- **Structured JSONL Hardware & PTQ Telemetry (`subbit/telemetry.py`):** Zero-dependency logger emitting flat JSONL records (`kernel_layer_benchmarks`, `e2e_decode_benchmarks`, `hf_ptq_runs`) with GPU metadata, Git SHA, and library versions via `--telemetry-dir`.
- **Unit Tests:** Added `test_quantize_blockwise_cpu_offload` and `test_telemetry_emit_jsonl_schema` (19 tests total).

### Verified Benchmarks (`Qwen/Qwen2.5-1.5B-Instruct`, RTX 3050 4 GB)
- Compressed 196 decoder linear layers from **2,499.1 MB -> 69.8 MB** (`0.45 BPW`, **35.8x** reduction) with **0.0% packing drift** across all 28 blocks and **591.8 MB** peak inference VRAM.
- Exact `T = 1.0` KL scale distillation reduced calibration PPL from `262.69 -> 106.89` (`exact KL: 2.248 -> 1.408`).

### Changed
- Reused final block FP16 hidden states for offloaded top-64 teacher logit extraction and added glibc `malloc_trim(0)` host-memory reclamation to prevent OOM on memory-constrained Linux/WSL2 hosts.
- Migrated `pyproject.toml` license metadata to PEP 639 SPDX (`license = "MIT"`, `license-files = ["LICENSE"]`, `setuptools>=77.0.0`) for warning-free wheel builds.

## [0.2.0] - 2026-12-06

### Added
* Hessian-whitened block-wise PTQ (`quantize_model_blockwise`) using damped Cholesky decomposition and Residual Block Binary SVD.
* Channel-normalized two-stage Straight-Through Estimator (STE) refinement with `0.0%` `int32` packing drift.
* End-to-end exact $T=1.0$ top-64 + residual-tail KL scale distillation inside 4 GB VRAM.
* Hugging Face evaluation harness (`scripts/run_real_hf.py`) with WikiText-2 PPL benchmarking and `.safetensors` export.
* Reproducible benchmark plotting script (`benchmarks/plot_readme_charts.py`) and README charts (`assets/`).
* Formal Python packaging (`pyproject.toml`, `subbit/__init__.py` public exports, `subbit-serve` CLI entry point, PEP 561 `py.typed`).

## [0.1.0]

### Added
* Fused OpenAI Triton `int32` bit-packed binary GEMV kernel (`subbit/kernel.py`).
* `FactorizedBinaryLinear` (`littlebit` and `nanoquant` modes) and 8x compressed `LatentKVCache`.
* `SubBitForCausalLM` reference model, `.safetensors` checkpoint I/O, OpenAI-compatible FastAPI server, and RTX 3050 benchmark suite.