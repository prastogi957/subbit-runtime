from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file, save_file

if TYPE_CHECKING:
    from subbit.model import SubBitConfig, SubBitForCausalLM


def pack_binary_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """
    Pack a {-1, +1} matrix of shape (M, K) into an int32 tensor of shape
    (K // 32, M), contiguous along M for coalesced GPU GEMV memory reads.
    """
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(matrix.shape)}")
    m, k = matrix.shape
    if k % 32 != 0:
        raise ValueError(f"Inner dimension K ({k}) must be divisible by 32")

    bits = (matrix > 0).to(torch.int64).view(m, k // 32, 32)
    shifts = torch.arange(32, device=matrix.device, dtype=torch.int64)
    packed = (bits << shifts).sum(dim=-1)  # (M, K // 32)
    return packed.to(torch.int32).t().contiguous()  # (K // 32, M)


def unpack_binary_matrix(
    packed_t: torch.Tensor, dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """
    Exact inverse of pack_binary_matrix.
    Converts int32 tensor of shape (K // 32, M) back to {-1, +1} of shape (M, K).
    """
    if packed_t.ndim != 2 or packed_t.dtype != torch.int32:
        raise ValueError("packed_t must be a 2D int32 tensor")
    k_words, m = packed_t.shape
    packed_u = packed_t.t().contiguous().to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, device=packed_t.device, dtype=torch.int64)
    bits = (packed_u.unsqueeze(-1) >> shifts) & 1  # (M, K // 32, 32)
    return (bits.to(dtype) * 2.0 - 1.0).reshape(m, k_words * 32)


def save_subbit_checkpoint(model: "SubBitForCausalLM", output_dir: str | Path) -> Path:
    """Persist packed weights and model metadata to durable local SSD storage."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    config_path = out / "subbit_config.json"
    weights_path = out / "model.safetensors"

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(model.config), f, indent=2)

    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(weights_path))
    return out


def load_subbit_checkpoint(
    checkpoint_dir: str | Path, device: str = "cuda"
) -> "SubBitForCausalLM":
    """Load a persisted sub-1-bit checkpoint from SSD and pin it directly into device memory."""
    from subbit.model import SubBitConfig, SubBitForCausalLM

    ckpt = Path(checkpoint_dir)
    with (ckpt / "subbit_config.json").open("r", encoding="utf-8") as f:
        cfg = SubBitConfig(**json.load(f))

    model = SubBitForCausalLM(cfg, device=device, init_random=False)
    state = load_file(str(ckpt / "model.safetensors"), device=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model