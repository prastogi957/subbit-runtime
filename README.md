# subbit-runtime

[![CI](https://github.com/prastogi957/subbit-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/prastogi957/subbit-runtime/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-Fused%20Kernel-76B900.svg)](https://triton-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/prastogi957/subbit-runtime/blob/main/LICENSE)
[![Release](https://img.shields.io/github/v/tag/prastogi957/subbit-runtime?label=version)](https://github.com/prastogi957/subbit-runtime/releases)

**Sub-1-bit LLM compression and fused OpenAI Triton inference engine built for low-VRAM consumer GPUs.**

`subbit-runtime` compresses dense FP16 linear projections into `int32` bit-packed low-rank binary factors (`littlebit` latent-scaled and `nanoquant` scale-only modes), executes on-the-fly register unpacking inside custom Split-K Triton GPU kernels with static CUDA Graph decode, and pairs them with a compressed `LatentKVCache`, structured JSONL hardware telemetry, and an OpenAI-compatible FastAPI server.

## Key Capabilities

- **Split-K Fused Triton Binary GEMV Kernel:** Unpacks 32 binary weights (`{-1, +1}`) per `int32` word in registers with Split-K SM parallelism and fused bias epilogues—without materializing dense FP16 weights in VRAM.
- **CUDA Graph Decode Acceleration:** Captures static single-token decode graphs to eliminate Python/PyTorch launch overhead (**51.70 → 168.80 tok/s** on an RTX 3050 Laptop GPU).
- **Dual Sub-1-Bit Factorizations:** Supports `littlebit` (`h * U_sign(l * V_sign^T(g * x))`) and `nanoquant` (`h * U_sign(V_sign^T(g * x))`) with optional bias preservation.
- **CPU-Offloaded Hessian PTQ + Exact KL Distillation:** Streams transformer blocks from host RAM onto a 4 GB GPU for per-block Cholesky Hessian initialization, two-stage channel-balanced Straight-Through Estimator (STE) optimization, and exact `T = 1.0` top-64 + residual-tail KL scale distillation (`0.0%` packing drift).
- **Latent KV Cache, Telemetry & OpenAI API Server:** 8x KV-cache compression, flat JSONL hardware/PTQ telemetry (`subbit/telemetry.py`), and a FastAPI `/v1/chat/completions` endpoint backed by `.safetensors` checkpoints.

## Architecture

### Fused Sub-1-Bit Inference (`FactorizedBinaryLinear`)

```mermaid
flowchart LR
    X["Input x (FP16)"] --> G["Scale g"]
    G --> K1["Split-K Triton GEMV 1<br/>Unpack int32 V_packed_t in registers"]
    K1 --> L["Latent Scale l<br/>(littlebit mode)"]
    L --> K2["Split-K Triton GEMV 2<br/>Unpack int32 U_packed_t + Fused Bias"]
    K2 --> H["Scale h"]
    H --> Y["Output y (FP16)"]
```

### CPU-Offloaded Calibration & Distillation Pipeline

```mermaid
flowchart LR
    FP16["FP16 Teacher Model<br/>(GPU or CPU RAM Offload)"] --> H["Per-Block Hessian<br/>H = X^T X (Cholesky)"]
    H --> SVD["Residual Block Binary SVD<br/>(32-rank blocks)"]
    SVD --> STE["2-Stage Ch-Norm STE<br/>(Scales -> Joint Signs)"]
    STE --> Pack["int32 Bit-Packing<br/>(0.0% Drift)"]
    Pack --> Cache["Exact Top-64 Teacher Logits + LSE<br/>(From Final FP16 Hidden States)"]
    Cache --> KL["Exact T=1.0 Top-64 + Tail<br/>KL Scale Distillation"]
    KL --> Out["Packed .safetensors + JSONL Telemetry"]
```

## Verified Benchmarks (RTX 3050 Laptop GPU, 4 GB VRAM)

*Environment: NVIDIA GeForce RTX 3050 Laptop GPU (4.00 GB) | WSL2 Ubuntu | PyTorch 2.15.0+cu132 | Triton 3.9.0*

![RTX 3050 Decode Speedup and VRAM Compression](assets/rtx3050_benchmarks.png)

### 1. Layer-Level Decode Throughput & Efficiency (Batch = 1, Split-K Triton)

| Layer Shape | Method | BPW | VRAM (MB) | Latency (ms) | Speedup | Power (W) | kOps/J |
|---|---|---:|---:|---:|---:|---:|---:|
| 8B Attn `4096 -> 4096` | FP16 | 16.00 | 32.00 | 0.198 | 1.00x | 31.3 | 0.16 |
| 8B Attn `4096 -> 4096` | `littlebit` | 0.26 | 0.52 | 0.081 | **2.44x** | 40.2 | 0.31 |
| 8B Attn `4096 -> 4096` | `nanoquant` | 0.26 | 0.52 | 0.081 | **2.46x** | 32.0 | **0.39** |
| 8B MLP `4096 -> 14336` | FP16 | 16.00 | 112.00 | 0.659 | 1.00x | 43.2 | 0.04 |
| 8B MLP `4096 -> 14336` | `littlebit` | 0.17 | 1.16 | 0.145 | **4.56x** | 49.5 | 0.14 |
| 8B MLP `4096 -> 14336` | `nanoquant` | 0.17 | 1.16 | 0.144 | **4.56x** | 34.4 | **0.20** |
| 70B MLP `8192 -> 28672` | FP16 | 16.00 | 448.00 | 2.584 | 1.00x | 68.6 | 0.01 |
| 70B MLP `8192 -> 28672` | `littlebit` | 0.16 | 4.57 | 0.528 | **4.90x** | 47.0 | **0.04** |
| 70B MLP `8192 -> 28672` | `nanoquant` | 0.16 | 4.57 | 0.526 | **4.91x** | 45.8 | **0.04** |

### 2. End-to-End `SubBitForCausalLM` + `LatentKVCache` + CUDA Graphs

- **Linear Weights:** `10.25 MB` vs. `784.00 MB` FP16 (`0.21 BPW`, **76x** reduction)
- **Latent KV Cache:** `1.031 MB` vs. `8.250 MB` FP16 (**8x** reduction)
- **Latency & Throughput:** `41.93 ms` TTFT (64 tokens) | **`168.80 tok/s`** CUDA Graph decode (up from `51.70 tok/s` eager) | `15.42 MB` pinned VRAM

### 3. Real Hugging Face PTQ Progression (4 GB GPU)

![Qwen2.5-0.5B PTQ Perplexity Progression](assets/ptq_ppl_progression.png)

| Model & Pipeline Stage | Decoder Linear Size (BPW) | Peak Inference VRAM | WikiText-2 PPL | Notes |
|---|---:|---:|---:|---|
| `Qwen2.5-0.5B-Instruct` — FP16 Baseline | 682.6 MB (16.00) | 960.8 MB | 22.44 | Reference ceiling |
| `Qwen2.5-0.5B-Instruct` — Unweighted Block STE | 32.5 MB (0.76) | 334.7 MB | 17,031.61 | Outlier channel drift |
| `Qwen2.5-0.5B-Instruct` — Hessian + `T=1.5` Top-64 KL | 32.5 MB (0.76) | 334.7 MB | 2,352.68 | Renormalized top-K bias |
| **`Qwen2.5-0.5B-Instruct` — Hessian + Ch-Norm STE + Exact `T=1.0` KL** | **32.5 MB (0.76)** | **334.7 MB** | **425.40** | **21x linear compression; 0.0% pack drift** |
| `Qwen2.5-1.5B-Instruct` — FP16 Baseline (Streamed Offload) | 2,499.1 MB (16.00) | >3,100 MB (OOM resident) | 15.07 | Evaluated via block-offload streaming |
| **`Qwen2.5-1.5B-Instruct` — CPU-Offload (`rank=512`, `KL=120`)** | **69.8 MB (0.45)** | **591.8 MB** | **586.83** | **35.8x linear compression; 0.0% pack drift; KL calib PPL `262.69 -> 106.89`** |

> *Engineering Trade-Offs: Unquantized 151k-vocab FP16 embeddings/LM head account for ~272 MB on `0.5B` and ~466 MB on `1.5B`. At extreme sub-0.5 BPW (`0.45 BPW` on `1.5B`), early outlier blocks (Blocks 2–3) and small calibration budgets (64 sequences) widen the gap between calibration PPL (`106.89`) and held-out test PPL (`586.83`); higher ranks, outlier block guards (`--protect-first`), or 3B–8B models with QAT are required for fluent open-ended generation.*

## Installation

Requires Linux (or WSL2 Ubuntu) with a CUDA-capable GPU and PyTorch + Triton.

```bash
# Install directly from GitHub
pip install "git+[https://github.com/prastogi957/subbit-runtime.git](https://github.com/prastogi957/subbit-runtime.git)"

# Or clone for local development + Hugging Face PTQ scripts
git clone [https://github.com/prastogi957/subbit-runtime.git](https://github.com/prastogi957/subbit-runtime.git)
cd subbit-runtime
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hf]"
```

## Quick Start

### Compress a Single Linear Layer

```python
import torch
import torch.nn as nn
from subbit import FactorizedBinaryLinear

dense = nn.Linear(4096, 4096, bias=False, device="cuda", dtype=torch.float16)
compressed = FactorizedBinaryLinear.from_dense_svd(dense, rank=256, mode="littlebit")

x = torch.randn(1, 4096, device="cuda", dtype=torch.float16)
y = compressed(x)
print(
    f"FP16: {dense.weight.nbytes / 1e6:.2f} MB -> "
    f"Packed: {compressed.weight_bytes() / 1e6:.2f} MB ({compressed.effective_bpw():.2f} BPW)"
)
```

### Run Benchmarks & Real-Model PTQ (with JSONL Telemetry)

```bash
# Layer-level + CUDA Graph benchmarks (emits JSONL to telemetry/bronze/)
TRITON_DEFAULT_FP_FUSION=1 python benchmarks/compare.py --telemetry-dir telemetry/bronze

# GPU-resident Hessian PTQ + Exact T=1.0 KL distillation on Qwen2.5-0.5B
TRITON_DEFAULT_FP_FUSION=1 python scripts/run_real_hf.py \
  --rank 512 --mode littlebit --steps 150 --distill-steps 120 --calib-samples 128

# CPU-offloaded Hessian PTQ on Qwen2.5-1.5B inside 4 GB VRAM
# (glibc mmap env vars return freed host tensor pages promptly on Linux/WSL2)
MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536 \
TRITON_DEFAULT_FP_FUSION=1 python scripts/run_real_hf.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --offload --rank 512 --mode littlebit \
  --steps 120 --distill-steps 120 --calib-samples 64 --batch-size 4 \
  --telemetry-dir telemetry/bronze

# Launch the OpenAI-compatible local inference server
TRITON_DEFAULT_FP_FUSION=1 subbit-serve
```

### Run Tests

```bash
TRITON_DEFAULT_FP_FUSION=1 pytest -v
```

## Repository Layout

- `subbit/kernel.py` — Split-K fused Triton binary GEMV kernels with fused bias epilogues
- `subbit/layers.py` — `FactorizedBinaryLinear` and `LatentKVCache`
- `subbit/format.py` — `int32` bit-packing and `.safetensors` checkpoint I/O
- `subbit/quantize.py` — CPU-offloaded Hessian Cholesky init, 2-stage STE block reconstruction, and exact top-K KL distillation
- `subbit/model.py` — End-to-end `SubBitForCausalLM` reference architecture with CUDA Graph decode
- `subbit/telemetry.py` — Zero-dependency JSONL hardware and PTQ telemetry logger
- `subbit/server.py` — OpenAI-compatible FastAPI inference server
- `benchmarks/compare.py` — Latency, VRAM, speedup, and energy (`kOps/J`) benchmark suite
- `scripts/run_real_hf.py` — Hugging Face model calibration and WikiText-2 evaluation harness

## Roadmap

- [x] **Milestone 1 (`v0.1.0`):** Fused Triton `int32` bit-packed kernel, `LatentKVCache`, FastAPI server, and RTX 3050 benchmarks
- [x] **Milestone 2 (`v0.2.0`):** Hessian-whitened block-wise STE PTQ and exact `T = 1.0` top-K KL distillation on real HF models
- [x] **Milestone 3 (`v0.3.0`):** Split-K Triton kernel parallelism, fused bias epilogues, and static CUDA Graph decode (`3.3x+` speedup)
- [x] **Milestone 4 (`v0.4.0`):** CPU-offloaded 1.5B–3B+ compression pipeline inside 4 GB VRAM and structured JSONL telemetry

See [CHANGELOG.md](CHANGELOG.md) for release history.

## License

MIT
