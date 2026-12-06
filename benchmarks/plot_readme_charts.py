from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("assets")
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "font.size": 11,
    }
)

# 1. Layer Speedup & VRAM Compression (RTX 3050 Laptop 4GB)
shapes = ["8B Attn\n4096→4096", "8B MLP\n4096→14336", "70B MLP\n8192→28672"]
fp16_ms = [0.196, 0.657, 2.585]
lb_ms = [0.109, 0.176, 0.523]
nq_ms = [0.108, 0.173, 0.526]
speedups = [f / l for f, l in zip(fp16_ms, lb_ms)]

fp16_mb = [32.0, 112.0, 448.0]
sub_mb = [0.52, 1.16, 4.57]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
x = np.arange(len(shapes))
w = 0.25

ax1.bar(x - w, fp16_ms, w, label="FP16", color="#6e7681")
ax1.bar(x, lb_ms, w, label="littlebit (Triton)", color="#58a6ff")
ax1.bar(x + w, nq_ms, w, label="nanoquant (Triton)", color="#3fb950")
for i, sp in enumerate(speedups):
    ax1.text(x[i], max(lb_ms[i], nq_ms[i]) + 0.08, f"{sp:.2f}x", ha="center", color="#58a6ff", fontweight="bold")
ax1.set_title("Batch=1 Decode Latency (Lower is Better)", fontweight="bold", pad=10)
ax1.set_ylabel("Latency (ms)")
ax1.set_xticks(x, shapes)
ax1.grid(axis="y", linestyle="--", alpha=0.6)
ax1.legend(frameon=False)

ax2.bar(x - 0.18, fp16_mb, 0.35, label="FP16 (16.0 BPW)", color="#6e7681")
ax2.bar(x + 0.18, sub_mb, 0.35, label="subbit-runtime (0.16–0.26 BPW)", color="#a371f7")
ax2.set_yscale("log")
for i in range(len(shapes)):
    ratio = fp16_mb[i] / sub_mb[i]
    ax2.text(x[i] + 0.18, sub_mb[i] * 1.35, f"{ratio:.0f}x\nsmaller", ha="center", color="#d2a8ff", fontsize=9, fontweight="bold")
ax2.set_title("Linear Weight VRAM Footprint (Log Scale)", fontweight="bold", pad=10)
ax2.set_ylabel("VRAM (MB)")
ax2.set_xticks(x, shapes)
ax2.grid(axis="y", linestyle="--", alpha=0.6)
ax2.legend(frameon=False)

fig.suptitle("subbit-runtime Benchmarks — NVIDIA RTX 3050 Laptop (4 GB VRAM)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "rtx3050_benchmarks.png", bbox_inches="tight")
plt.close(fig)

# 2. Milestone 2 PTQ Perplexity Progression (Qwen2.5-0.5B-Instruct @ 0.76 BPW)
stages = [
    "Unweighted\nBlock STE",
    "Hessian +\nT=1.5 KL",
    "Hessian + Ch-Norm\n+ Exact T=1.0 KL",
    "FP16 Baseline\n(16.0 BPW)",
]
ppls = [17031.61, 2352.68, 425.40, 22.44]
colors = ["#f85149", "#d29922", "#3fb950", "#58a6ff"]

fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
bars = ax.bar(stages, ppls, color=colors, width=0.55)
ax.set_yscale("log")
for bar, val in zip(bars, ppls):
    ax.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:,.1f}", ha="center", fontweight="bold")
ax.set_title("Qwen2.5-0.5B-Instruct WikiText-2 PPL Progression (0.76 BPW vs FP16)", fontweight="bold", pad=12)
ax.set_ylabel("WikiText-2 Perplexity (Log Scale, Lower is Better)")
ax.set_ylim(10, 50000)
ax.grid(axis="y", linestyle="--", alpha=0.6)
fig.tight_layout()
fig.savefig(OUT / "ptq_ppl_progression.png", bbox_inches="tight")
plt.close(fig)

print("Saved charts to assets/")