from __future__ import annotations

import gc
import time

import torch
import torch.nn as nn
import triton

from subbit.layers import FactorizedBinaryLinear
from subbit.model import SubBitConfig, SubBitForCausalLM

try:
    import bitsandbytes as bnb

    HAS_BNB = True
except ImportError:
    HAS_BNB = False

try:
    import pynvml

    pynvml.nvmlInit()
    NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    NVML_HANDLE = None


def measure_power_watts(fn, duration_sec: float = 0.6) -> float | None:
    if NVML_HANDLE is None:
        return None
    samples = []
    t_end = time.perf_counter() + duration_sec
    while time.perf_counter() < t_end:
        fn()
        torch.cuda.synchronize()
        try:
            mw = pynvml.nvmlDeviceGetPowerUsage(NVML_HANDLE)
            samples.append(mw / 1000.0)
        except Exception:
            return None
    return sum(samples) / len(samples) if samples else None


def bench_layer_comparisons() -> None:
    print("\n=== 1. Layer-Level Comparative Analysis (Batch=1 Decode) ===")
    header = (
        f"{'Layer / Method':<34} | {'BPW':>5} | {'VRAM MB':>7} | "
        f"{'Lat ms':>7} | {'Speedup':>7} | {'Watts':>6} | {'kOps/J':>7}"
    )
    print(header)
    print("-" * len(header))

    shapes = [
        ("8B Attn 4096->4096", 4096, 4096, 512),
        ("8B MLP  4096->14336", 4096, 14336, 512),
        ("70B MLP 8192->28672", 8192, 28672, 1024),
    ]

    for label, k, n, r in shapes:
        x_2d = torch.randn(1, k, device="cuda", dtype=torch.float16)
        x_1d = x_2d.squeeze(0)

        # Baseline 1: FP16
        fp16 = nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
        fp16_ms = triton.testing.do_bench(lambda: fp16(x_2d), warmup=40, rep=150)
        fp16_mb = fp16.weight.nbytes / 1024**2
        fp16_w = measure_power_watts(lambda: fp16(x_2d))
        fp16_kops_j = (1.0 / ((fp16_ms / 1000.0) * fp16_w) / 1000.0) if fp16_w else None

        def _fmt_row(name, bpw, mb, ms, watts):
            spd = fp16_ms / ms
            w_str = f"{watts:6.1f}" if watts else "   N/A"
            ej_str = f"{(1.0 / ((ms / 1000.0) * watts) / 1000.0):7.2f}" if watts else "    N/A"
            print(f"{name:<34} | {bpw:5.2f} | {mb:7.2f} | {ms:7.3f} | {spd:6.2f}x | {w_str} | {ej_str}")

        _fmt_row(f"{label} [FP16]", 16.0, fp16_mb, fp16_ms, fp16_w)
        del fp16
        gc.collect()
        torch.cuda.empty_cache()

        # Baseline 2: 4-bit NF4 (optional bitsandbytes)
        if HAS_BNB:
            nf4 = bnb.nn.Linear4bit(k, n, bias=False, compute_dtype=torch.float16, quant_type="nf4").to("cuda")
            nf4_ms = triton.testing.do_bench(lambda: nf4(x_2d), warmup=40, rep=150)
            nf4_mb = nf4.weight.nbytes / 1024**2
            nf4_w = measure_power_watts(lambda: nf4(x_2d))
            _fmt_row(f"{label} [4-bit NF4]", (nf4.weight.nbytes * 8) / (k * n), nf4_mb, nf4_ms, nf4_w)
            del nf4
            gc.collect()
            torch.cuda.empty_cache()

        # Tier 2: Sub-1-Bit (LittleBit & NanoQuant)
        for mode in ("littlebit", "nanoquant"):
            sub1 = FactorizedBinaryLinear(k, n, r, mode=mode, device="cuda")
            _ = sub1(x_1d)
            torch.cuda.synchronize()
            sub1_ms = triton.testing.do_bench(lambda: sub1(x_1d), warmup=40, rep=150)
            sub1_mb = sub1.weight_bytes() / 1024**2
            sub1_w = measure_power_watts(lambda: sub1(x_1d))
            _fmt_row(f"{label} [{mode}]", sub1.effective_bpw(), sub1_mb, sub1_ms, sub1_w)
            del sub1
            gc.collect()
            torch.cuda.empty_cache()

        print("-" * len(header))


def bench_end_to_end_model() -> None:
    print("\n=== 2. End-to-End SubBitForCausalLM + LatentKVCache Benchmark ===")
    cfg = SubBitConfig()
    model = SubBitForCausalLM(cfg, device="cuda", init_random=True)
    stats = model.linear_weight_stats()

    prompt = torch.randint(0, cfg.vocab_size, (1, 64), device="cuda")
    # Warmup Triton autotuner across all layer shapes
    _, _ = model.generate_with_metrics(prompt, max_new_tokens=4)
    _, metrics = model.generate_with_metrics(prompt, max_new_tokens=64)

    print(f"Linear Weights   : {stats['packed_linear_mb']:.2f} MB (vs {stats['equivalent_fp16_mb']:.2f} MB FP16, {stats['effective_bpw']:.2f} BPW)")
    print(f"Latent KV Cache  : {metrics['latent_kv_mb']:.3f} MB (vs {metrics['standard_kv_mb']:.3f} MB standard FP16 KV)")
    print(f"TTFT (64 tok)    : {metrics['ttft_ms']:.2f} ms")
    print(f"Decode Throughput: {metrics['decode_tok_s']:.2f} tok/s")
    print(f"Pinned VRAM      : {metrics['vram_allocated_mb']:.2f} MB")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmarks.")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1024**3:.2f} GB) | PyTorch {torch.__version__} | Triton {triton.__version__}")
    if not HAS_BNB:
        print("Note: bitsandbytes not installed — running FP16 vs Sub-1-Bit. Install with `pip install bitsandbytes` for 4-bit NF4.")
    bench_layer_comparisons()
    bench_end_to_end_model()


if __name__ == "__main__":
    main()