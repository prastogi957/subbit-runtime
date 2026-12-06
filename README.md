# subbit-runtime

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-Fused%20Kernel-76B900.svg)](https://triton-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/prastogi957/subbit-runtime/blob/main/LICENSE)
[![Release](https://img.shields.io/github/v/tag/prastogi957/subbit-runtime?label=version)](https://github.com/prastogi957/subbit-runtime/releases)

**Sub-1-bit LLM compression and fused OpenAI Triton inference engine built for low-VRAM consumer GPUs.**

`subbit-runtime` compresses dense FP16 linear projections into `int32` bit-packed low-rank binary factors (`littlebit` latent-scaled and `nanoquant` scale-only modes), executes on-the-fly unpacking inside custom Triton GPU kernels, and pairs them with a compressed `LatentKVCache` and an OpenAI-compatible FastAPI server.



## Key Capabilities

* **Fused Triton Binary GEMV Kernel:** Unpacks 32 binary weights (`{-1, +1}`) per `int32` word in registers without materializing dense FP16 weight matrices in VRAM.
* **Dual Sub-1-Bit Factorizations:** Supports `littlebit` ($h \cdot U_{\text{sign}} (l \cdot (V_{\text{sign}}^T (g \cdot x)))$) and `nanoquant` ($h \cdot U_{\text{sign}} (V_{\text{sign}}^T (g \cdot x))$) with optional bias preservation.
* **Hessian-Whitened Block-Wise PTQ + Exact KL Distillation:** Sequential per-block Cholesky Hessian initialization, two-stage channel-balanced Straight-Through Estimator (STE) optimization, and exact $T=1.0$ top-64 + residual-tail KL scale distillation (`0.0%` packing drift).
* **Latent KV Cache & OpenAI API Server:** 8x KV-cache compression and a lightweight FastAPI `/v1/chat/completions` endpoint backed by `.safetensors` checkpoints.

## Verified Benchmarks (RTX 3050 Laptop GPU, 4 GB VRAM)

*Environment: NVIDIA GeForce RTX 3050 Laptop GPU (4.00 GB) | WSL2 Ubuntu | PyTorch 2.15.0+cu132 | Triton 3.9.0*

### 1. Layer-Level Decode Throughput & Efficiency (Batch = 1)

| Layer Shape | Method | BPW | VRAM (MB) | Latency (ms) | Speedup | Power (W) | kOps/J |
|---|---|---:|---:|---:|---:|---:|---:|
| 8B Attn `4096 -> 4096` | FP16 | 16.00 | 32.00 | 0.196 | 1.00x | 23.8 | 0.21 |
| 8B Attn `4096 -> 4096` | `littlebit` | 0.26 | 0.52 | 0.109 | **1.81x** | 38.9 | 0.24 |
| 8B Attn `4096 -> 4096` | `nanoquant` | 0.26 | 0.52 | 0.108 | **1.83x** | 32.0 | **0.29** |
| 8B MLP `4096 -> 14336` | FP16 | 16.00 | 112.00 | 0.657 | 1.00x | 44.9 | 0.03 |
| 8B MLP `4096 -> 14336` | `littlebit` | 0.17 | 1.16 | 0.176 | **3.73x** | 52.3 | 0.11 |
| 8B MLP `4096 -> 14336` | `nanoquant` | 0.17 | 1.16 | 0.173 | **3.79x** | 38.3 | **0.15** |
| 70B MLP `8192 -> 28672` | FP16 | 16.00 | 448.00 | 2.585 | 1.00x | 50.3 | 0.01 |
| 70B MLP `8192 -> 28672` | `littlebit` | 0.16 | 4.57 | 0.523 | **4.95x** | 57.9 | 0.03 |
| 70B MLP `8192 -> 28672` | `nanoquant` | 0.16 | 4.57 | 0.526 | **4.92x** | 51.3 | **0.04** |

### 2. End-to-End `SubBitForCausalLM` + `LatentKVCache`

* **Linear Weights:** `10.25 MB` vs. `784.00 MB` FP16 (`0.21 BPW`, **76x** reduction)
* **Latent KV Cache:** `1.031 MB` vs. `8.250 MB` FP16 (**8x** reduction)
* **Latency & Throughput:** `37.97 ms` TTFT (64 tokens) | `51.70 tok/s` decode | `15.35 MB` pinned VRAM

### 3. Real Hugging Face PTQ Progression (`Qwen/Qwen2.5-0.5B-Instruct`)

| Pipeline Stage | Decoder Linear Size (BPW) | Peak VRAM | WikiText-2 PPL | Notes |
|---|---:|---:|---:|---|
| FP16 Baseline | 682.6 MB (16.00) | 960.8 MB | 22.44 | Reference ceiling |
| Unweighted Block STE | 32.5 MB (0.76) | 334.7 MB | 17,031.61 | Outlier channel drift |
| Hessian + `T=1.5` Top-64 KL | 32.5 MB (0.76) | 334.7 MB | 2,352.68 | Renormalized top-K bias |
| **Hessian + Ch-Norm STE + Exact `T=1.0` KL** | **32.5 MB (0.76)** | **334.7 MB** | **425.40** | **21x linear compression; 0.0% pack drift** |

> *Note: In `Qwen2.5-0.5B-Instruct`, ~272 MB of the remaining 334.7 MB peak VRAM comes from the unquantized 151k-vocab FP16 embedding/LM head table. Sub-1-bit compression yields significantly higher total VRAM savings and perplexity retention on 3B–8B+ models.*

## Installation

Requires Linux (or WSL2 Ubuntu) with a CUDA-capable GPU and PyTorch + Triton.

```bash
# Install directly from GitHub
pip install "git+https://github.com/prastogi957/subbit-runtime.git"

# Or clone for local development + Hugging Face PTQ scripts
git clone https://github.com/prastogi957/subbit-runtime.git
cd subbit-runtime
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,hf]"


## Architecture

### Fused Sub-1-Bit Inference (`FactorizedBinaryLinear`)
```mermaid
flowchart LR
    X["Input x (FP16)"] --> G["Scale g"]
    G --> K1["Triton GEMV 1<br/>Unpack int32 V_packed_t in registers"]
    K1 --> L["Latent Scale l<br/>(littlebit mode)"]
    L --> K2["Triton GEMV 2<br/>Unpack int32 U_packed_t in registers"]
    K2 --> H["Scale h + Optional Bias"]
    H --> Y["Output y (FP16)"]
```

### Calibration & Distillation Pipeline
```mermaid
flowchart LR
    FP16["FP16 Teacher Model"] --> Cache["Cache Top-64 Logits + LSE<br/>(CPU RAM)"]
    FP16 --> H["Per-Block Hessian<br/>H = X^T X (Cholesky)"]
    H --> SVD["Residual Block Binary SVD<br/>(32-rank blocks)"]
    SVD --> STE["2-Stage Ch-Norm STE<br/>(Scales -> Joint Signs)"]
    STE --> Pack["int32 Bit-Packing<br/>(0.0% Drift)"]
    Pack --> KL["Exact T=1.0 Top-64 + Tail<br/>KL Scale Distillation"]
    Cache --> KL
    KL --> Out["Packed .safetensors Checkpoint"]
```


![RTX 3050 Decode Speedup and VRAM Compression](assets/rtx3050_benchmarks.png)

![Qwen2.5-0.5B PTQ Perplexity Progression](assets/ptq_ppl_progression.png)