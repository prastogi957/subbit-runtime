from __future__ import annotations

import argparse
import gc
import time
import uuid

import torch
import torch.nn as nn
import triton

from subbit.layers import FactorizedBinaryLinear
from subbit.model import SubBitConfig, SubBitForCausalLM
from subbit.telemetry import emit_telemetry_record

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


def bench_layer_comparisons(telemetry_dir: str | None, run_id: str) -> None:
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

        def _record_and_print(method: str, bpw: float, mb: float, ms: float, watts: float | None, rank_val: int | None):
            spd = fp16_ms / ms
            kops_j = (1.0 / ((ms / 1000.0) * watts) / 1000.0) if watts else None
            w_str = f"{watts:6.1f}" if watts else "   N/A"
            ej_str = f"{kops_j:7.2f}" if kops_j is not None else "    N/A"
            row_name = f"{label} [{method}]"
            print(f"{row_name:<34} | {bpw:5.2f} | {mb:7.2f} | {ms:7.3f} | {spd:6.2f}x | {w_str} | {ej_str}")

            if telemetry_dir:
                emit_telemetry_record(
                    record_type="kernel_layer_benchmarks",
                    output_dir=telemetry_dir,
                    run_id=run_id,
                    metrics={
                        "layer_label": " ".join(label.split()),
                        "in_features": k,
                        "out_features": n,
                        "rank": rank_val,
                        "method": method,
                        "bpw": round(bpw, 4),
                        "vram_mb": round(mb, 4),
                        "latency_ms": round(ms, 4),
                        "speedup_vs_fp16": round(spd, 4),
                        "power_watts": round(watts, 2) if watts is not None else None,
                        "kops_per_joule": round(kops_j, 4) if kops_j is not None else None,
                    },
                )

        _record_and_print("FP16", 16.0, fp16_mb, fp16_ms, fp16_w, None)
        del fp16
        gc.collect()
        torch.cuda.empty_cache()

        # Baseline 2: 4-bit NF4 (optional bitsandbytes)
        if HAS_BNB:
            nf4 = bnb.nn.Linear4bit(
                k, n, bias=False, compute_dtype=torch.float16, quant_type="nf4"
            ).to("cuda")
            nf4_ms = triton.testing.do_bench(lambda: nf4(x_2d), warmup=40, rep=150)
            nf4_mb = nf4.weight.nbytes / 1024**2
            nf4_w = measure_power_watts(lambda: nf4(x_2d))
            _record_and_print("4-bit NF4", (nf4.weight.nbytes * 8) / (k * n), nf4_mb, nf4_ms, nf4_w, None)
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
            _record_and_print(mode, sub1.effective_bpw(), sub1_mb, sub1_ms, sub1_w, r)
            del sub1
            gc.collect()
            torch.cuda.empty_cache()

        print("-" * len(header))


def bench_end_to_end_model(telemetry_dir: str | None, run_id: str) -> None:
    print("\n=== 2. End-to-End SubBitForCausalLM + LatentKVCache Benchmark ===")
    cfg = SubBitConfig()
    model = SubBitForCausalLM(cfg, device="cuda", init_random=True)
    stats = model.linear_weight_stats()

    prompt = torch.randint(0, cfg.vocab_size, (1, 64), device="cuda")
    _, _ = model.generate_with_metrics(prompt, max_new_tokens=4)
    _, metrics = model.generate_with_metrics(prompt, max_new_tokens=64)

    print(
        f"Linear Weights   : {stats['packed_linear_mb']:.2f} MB "
        f"(vs {stats['equivalent_fp16_mb']:.2f} MB FP16, {stats['effective_bpw']:.2f} BPW)"
    )
    print(
        f"Latent KV Cache  : {metrics['latent_kv_mb']:.3f} MB "
        f"(vs {metrics['standard_kv_mb']:.3f} MB standard FP16 KV)"
    )
    print(f"TTFT (64 tok)    : {metrics['ttft_ms']:.2f} ms")
    print(f"Decode Throughput: {metrics['decode_tok_s']:.2f} tok/s")
    print(f"Pinned VRAM      : {metrics['vram_allocated_mb']:.2f} MB")

    if telemetry_dir:
        emit_telemetry_record(
            record_type="e2e_decode_benchmarks",
            output_dir=telemetry_dir,
            run_id=run_id,
            metrics={
                "model_version": cfg.model_version,
                "mode": cfg.mode,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_layers": cfg.num_layers,
                "rank": cfg.rank,
                "cuda_graph": True,
                "packed_linear_mb": round(stats["packed_linear_mb"], 4),
                "equivalent_fp16_mb": round(stats["equivalent_fp16_mb"], 4),
                "effective_bpw": round(stats["effective_bpw"], 4),
                "ttft_ms": metrics["ttft_ms"],
                "decode_tok_s": metrics["decode_tok_s"],
                "latent_kv_mb": metrics["latent_kv_mb"],
                "standard_kv_mb": metrics["standard_kv_mb"],
                "vram_allocated_mb": metrics["vram_allocated_mb"],
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="subbit-runtime GPU benchmark suite")
    parser.add_argument(
        "--telemetry-dir",
        type=str,
        default="telemetry/bronze",
        help="Directory to write Bronze JSONL telemetry (pass empty string to disable)",
    )
    args = parser.parse_args()
    telemetry_dir = args.telemetry_dir or None
    run_id = uuid.uuid4().hex[:12]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmarks.")
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {props.name} ({props.total_memory / 1024**3:.2f} GB) | "
        f"PyTorch {torch.__version__} | Triton {triton.__version__}"
    )
    if not HAS_BNB:
        print(
            "Note: bitsandbytes not installed — running FP16 vs Sub-1-Bit. "
            "Install with `pip install bitsandbytes` for 4-bit NF4."
        )

    bench_layer_comparisons(telemetry_dir, run_id)
    bench_end_to_end_model(telemetry_dir, run_id)

    if telemetry_dir:
        print(f"\nLogged Bronze telemetry (run_id={run_id}) -> {telemetry_dir}/")


if __name__ == "__main__":
    main()