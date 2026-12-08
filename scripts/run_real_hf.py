from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from subbit.layers import FactorizedBinaryLinear
from subbit.telemetry import emit_telemetry_record
from subbit.quantize import evaluate_perplexity, quantize_model_blockwise


def _load_fp16_causal_lm(model_name: str, offload: bool) -> nn.Module:
    """Load directly in FP16 with low_cpu_mem_usage to avoid FP32 RAM spikes."""
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, low_cpu_mem_usage=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
    if not offload:
        model = model.to(device="cuda", dtype=torch.float16)
    model.eval()
    return model


@torch.inference_mode()
def run_generation(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, float, float]:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return decoded, len(new_tokens) / elapsed, torch.cuda.max_memory_allocated() / 1024**2


def _total_decoder_linear_stats(model: nn.Module) -> tuple[int, int]:
    """Return (total_bytes, total_params) across all transformer decoder linear layers."""
    total_bytes = 0
    total_params = 0
    for block in model.model.layers:
        for mod in block.modules():
            if isinstance(mod, FactorizedBinaryLinear):
                total_bytes += mod.weight_bytes()
                total_params += mod.in_features * mod.out_features
            elif isinstance(mod, nn.Linear):
                total_bytes += mod.weight.nbytes + (mod.bias.nbytes if mod.bias is not None else 0)
                total_params += mod.weight.numel()
    return total_bytes, total_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Hessian + STE + KL subbit-runtime evaluation")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--mode", choices=["littlebit", "nanoquant"], default="littlebit")
    parser.add_argument("--steps", type=int, default=150, help="STE steps per transformer block")
    parser.add_argument("--distill-steps", type=int, default=120, help="End-to-end pure KL distillation steps")
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4, help="Calibration mini-batch size")
    parser.add_argument("--protect-first", type=int, default=0, help="Keep first N outlier blocks in FP16")
    parser.add_argument("--protect-last", type=int, default=0, help="Keep last N outlier blocks in FP16")
    parser.add_argument("--offload", action="store_true", help="Stream blocks from CPU RAM to GPU for 1.5B-3B+ models")
    parser.add_argument("--skip-fp16-baseline", action="store_true", help="Skip FP16 perplexity/generation baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--save-dir", type=str, default=None, help="Optional directory to persist packed safetensors")
    parser.add_argument("--prompt", default="Explain what GPU memory bandwidth is in two short sentences.")
    parser.add_argument("--telemetry-dir", type=str, default="telemetry/bronze", help="Directory to append Bronze JSONL telemetry records")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    target_loc = "CPU RAM (block offload -> CUDA)" if args.offload else torch.cuda.get_device_name(0)
    print(f"Loading {args.model} onto {target_loc}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = _load_fp16_causal_lm(args.model, offload=args.offload)

    print("Loading WikiText-2 calibration & evaluation splits...")
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
    wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    calib_texts = [t for t in wt_train if len(t) > 120][:1024]

    n_layers = len(model.model.layers)
    skip_blocks: set[int] = set(range(args.protect_first)) | set(
        range(max(0, n_layers - args.protect_last), n_layers)
    )
    orig_total_bytes, total_linear_params = _total_decoder_linear_stats(model)

    # 1. FP16 Baseline
    fp16_ppl: float | None = None
    if not args.skip_fp16_baseline:
        fp16_ppl = evaluate_perplexity(
            model, tokenizer, wt_test, offload=args.offload, device="cuda"
        )
        print("\n=== FP16 Baseline ===")
        if args.offload:
            print(f"WikiText-2 PPL: {fp16_ppl:.2f} (computed via block-offload streaming)")
        else:
            fp16_text, fp16_tok_s, fp16_vram = run_generation(
                model, tokenizer, args.prompt, args.max_tokens
            )
            print(
                f"WikiText-2 PPL: {fp16_ppl:.2f} | Peak VRAM: {fp16_vram:.1f} MB | Speed: {fp16_tok_s:.2f} tok/s"
            )
            print(f"Output        : {fp16_text.strip()}")

    # 2. Hessian-Weighted Block-Wise Reconstruction + Exact Top-64 KL Distillation
    print(
        f"\nRunning Hessian PTQ (mode={args.mode}, rank={args.rank}, offload={args.offload}, "
        f"block_steps={args.steps}, distill_steps={args.distill_steps}, "
        f"calib={args.calib_samples}x{args.seq_len}, bs={args.batch_size}, protected={sorted(skip_blocks)})..."
    )
    t_conv = time.perf_counter()
    count, dense_b, packed_b, errs = quantize_model_blockwise(
        model,
        tokenizer,
        calib_texts,
        rank=args.rank,
        mode=args.mode,
        block_steps=args.steps,
        distill_steps=args.distill_steps,
        num_samples=args.calib_samples,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        skip_blocks=skip_blocks or None,
        offload=args.offload,
        device="cuda",
    )
    elapsed_conv = time.perf_counter() - t_conv
    gc.collect()
    torch.cuda.empty_cache()

    new_total_bytes, _ = _total_decoder_linear_stats(model)
    compressed_bpw = (packed_b * 8.0) / max(dense_b // 2, 1)
    overall_bpw = (new_total_bytes * 8.0) / max(total_linear_params, 1)
    mean_err = (sum(errs) / len(errs) * 100.0) if errs else 0.0
    print(
        f"\nReplaced {count} layers in {elapsed_conv:.1f}s | "
        f"Compressed layers: {dense_b / 1024**2:.1f} MB -> {packed_b / 1024**2:.1f} MB ({compressed_bpw:.2f} BPW) | "
        f"Total decoder linear: {orig_total_bytes / 1024**2:.1f} MB -> {new_total_bytes / 1024**2:.1f} MB ({overall_bpw:.2f} BPW) | "
        f"Mean Compressed Block RelErr: {mean_err:.1f}%"
    )

    # 3. Calibrated Sub-1-Bit Evaluation (entire compressed model runs on GPU)
    sub1_ppl = evaluate_perplexity(model, tokenizer, wt_test, offload=False, device="cuda")
    sub1_text, sub1_tok_s, sub1_vram = run_generation(model, tokenizer, args.prompt, args.max_tokens)
    print(f"\n=== subbit-runtime ({args.mode}, rank={args.rank}, KL={args.distill_steps}) ===")
    print(f"WikiText-2 PPL: {sub1_ppl:.2f} | Peak VRAM: {sub1_vram:.1f} MB | Speed: {sub1_tok_s:.2f} tok/s")
    print(f"Output        : {sub1_text.strip()}")

    if args.telemetry_dir:
        t_path = emit_telemetry_record(
            record_type="hf_ptq_runs",
            output_dir=args.telemetry_dir,
            metrics={
                "base_model": args.model,
                "mode": args.mode,
                "rank": args.rank,
                "offload": args.offload,
                "block_steps": args.steps,
                "distill_steps": args.distill_steps,
                "calib_samples": args.calib_samples,
                "seq_len": args.seq_len,
                "protected_blocks": len(skip_blocks),
                "replaced_layers": count,
                "orig_linear_mb": round(orig_total_bytes / 1024**2, 3),
                "packed_linear_mb": round(new_total_bytes / 1024**2, 3),
                "compressed_layer_bpw": round(compressed_bpw, 4),
                "overall_decoder_bpw": round(overall_bpw, 4),
                "mean_block_rel_err_pct": round(mean_err, 3),
                "fp16_ppl": round(fp16_ppl, 3) if fp16_ppl is not None else None,
                "subbit_ppl": round(sub1_ppl, 3),
                "subbit_tok_s": round(sub1_tok_s, 3),
                "subbit_peak_vram_mb": round(sub1_vram, 2),
                "quantize_wall_sec": round(elapsed_conv, 2),
            },
        )
        print(f"Logged telemetry -> {t_path}")
    # 4. Optional Checkpoint Persistence
    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(tensors, str(out_dir / "model.safetensors"))
        tokenizer.save_pretrained(str(out_dir))
        meta = {
            "base_model": args.model,
            "mode": args.mode,
            "rank": args.rank,
            "offload": args.offload,
            "protected_blocks": sorted(skip_blocks),
            "compressed_layer_bpw": round(compressed_bpw, 3),
            "overall_decoder_bpw": round(overall_bpw, 3),
            "fp16_ppl": round(fp16_ppl, 2) if fp16_ppl is not None else None,
            "subbit_ppl": round(sub1_ppl, 2),
        }
        (out_dir / "subbit_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\nSaved packed checkpoint to {out_dir}")


if __name__ == "__main__":
    main()