# Changelog

All notable changes to `subbit-runtime` are documented here.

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