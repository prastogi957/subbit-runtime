from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from subbit.format import pack_binary_matrix
from subbit.kernel import binary_gemv

FactorMode = Literal["littlebit", "nanoquant"]


class FactorizedBinaryLinear(nn.Module):
    """
    Unified low-rank binary linear layer:
      * mode="littlebit": y = h * (U_sign @ (l * (V_sign^T @ (g * x)))) + bias
      * mode="nanoquant": y = h * (U_sign @ (V_sign^T @ (g * x))) + bias
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        mode: FactorMode = "littlebit",
        bias: bool = False,
        device: str = "cuda",
        init_random: bool = True,
    ):
        super().__init__()
        if in_features % 32 != 0 or rank % 32 != 0:
            raise ValueError("in_features and rank must both be multiples of 32")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.mode = mode

        if init_random:
            u = torch.randint(0, 2, (out_features, rank), device=device, dtype=torch.float16) * 2 - 1
            v_t = torch.randint(0, 2, (rank, in_features), device=device, dtype=torch.float16) * 2 - 1
            scale = 1.0 / math.sqrt(in_features * rank)
            g = torch.randn(in_features, device=device, dtype=torch.float16)
            h = torch.randn(out_features, device=device, dtype=torch.float16)
            l_vec = (
                torch.randn(rank, device=device, dtype=torch.float16) * scale
                if mode == "littlebit"
                else None
            )
            if mode == "nanoquant":
                h = h * scale
            self.register_buffer("V_packed_t", pack_binary_matrix(v_t))
            self.register_buffer("U_packed_t", pack_binary_matrix(u))
            self.register_buffer("g", g)
            self.register_buffer("h", h)
            self.register_buffer("l", l_vec)
        else:
            self.register_buffer(
                "V_packed_t", torch.empty((in_features // 32, rank), device=device, dtype=torch.int32)
            )
            self.register_buffer(
                "U_packed_t", torch.empty((rank // 32, out_features), device=device, dtype=torch.int32)
            )
            self.register_buffer("g", torch.empty((in_features,), device=device, dtype=torch.float16))
            self.register_buffer("h", torch.empty((out_features,), device=device, dtype=torch.float16))
            self.register_buffer(
                "l",
                torch.empty((rank,), device=device, dtype=torch.float16)
                if mode == "littlebit"
                else None,
            )

        self.register_buffer(
            "bias",
            torch.zeros((out_features,), device=device, dtype=torch.float16) if bias else None,
        )

    @classmethod
    def from_dense_svd(
        cls, linear: nn.Linear, rank: int, mode: FactorMode = "nanoquant"
    ) -> "FactorizedBinaryLinear":
        """SVD-based binary factorization with Frobenius-optimal rescaling."""
        w = linear.weight.detach().float()
        out_features, in_features = w.shape
        device = str(w.device)

        # Clamp rank safely to a valid multiple of 32 <= min(in, out)
        max_valid_rank = (min(in_features, out_features) // 32) * 32
        eff_rank = max(32, min(rank, max_valid_rank))

        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        u_r, s_r, v_t_r = u[:, :eff_rank], s[:eff_rank], vh[:eff_rank, :]

        if mode == "littlebit":
            h = u_r.abs().mean(dim=1)
            g = v_t_r.abs().mean(dim=0)
            l_vec = s_r
        else:
            sqrt_s = torch.sqrt(s_r.clamp_min(1e-8))
            u_w = u_r * sqrt_s[None, :]
            v_w_t = sqrt_s[:, None] * v_t_r
            h = u_w.abs().mean(dim=1)
            g = v_w_t.abs().mean(dim=0)
            l_vec = None

        u_sign = torch.where(u_r >= 0, 1.0, -1.0)
        v_sign_t = torch.where(v_t_r >= 0, 1.0, -1.0)

        # Fold global Frobenius-optimal scalar alpha into h to preserve activation scale
        if l_vec is not None:
            w_hat = (h[:, None] * u_sign) @ (l_vec[:, None] * (v_sign_t * g[None, :]))
        else:
            w_hat = (h[:, None] * u_sign) @ (v_sign_t * g[None, :])
        alpha = (w * w_hat).sum() / w_hat.pow(2).sum().clamp_min(1e-8)
        h = (h * alpha).to(torch.float16)
        g = g.to(torch.float16)
        l_fp16 = l_vec.to(torch.float16) if l_vec is not None else None

        has_bias = linear.bias is not None
        layer = cls(
            in_features,
            out_features,
            eff_rank,
            mode=mode,
            bias=has_bias,
            device=device,
            init_random=False,
        )
        layer.V_packed_t.copy_(pack_binary_matrix(v_sign_t))
        layer.U_packed_t.copy_(pack_binary_matrix(u_sign))
        layer.g.copy_(g)
        layer.h.copy_(h)
        if l_fp16 is not None and layer.l is not None:
            layer.l.copy_(l_fp16)
        if has_bias and layer.bias is not None:
            layer.bias.copy_(linear.bias.detach().to(device=device, dtype=torch.float16))
        return layer

    def project_latent(self, x: torch.Tensor) -> torch.Tensor:
        return binary_gemv(x, self.V_packed_t, out_scale=self.l, in_scale=self.g)
    
    def reconstruct_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return binary_gemv(z, self.U_packed_t, out_scale=self.h, in_scale=None, bias=self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.project_latent(x)
        return self.reconstruct_from_latent(z)

    def weight_bytes(self) -> int:
        total = self.V_packed_t.nbytes + self.U_packed_t.nbytes + self.g.nbytes + self.h.nbytes
        if self.l is not None:
            total += self.l.nbytes
        if self.bias is not None:
            total += self.bias.nbytes
        return total

    def effective_bpw(self) -> float:
        return (self.weight_bytes() * 8.0) / (self.in_features * self.out_features)

class LatentKVCache:
    """
    Stores rank-r compressed K and V latents per layer instead of full d_model tensors,
    reducing KV-cache VRAM by a factor of (hidden_size / rank).
    """

    def __init__(
        self,
        num_layers: int,
        max_seq_len: int,
        rank: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rank = rank
        self.seq_len = 0
        self.k_latents = [
            torch.zeros((1, max_seq_len, rank), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v_latents = [
            torch.zeros((1, max_seq_len, rank), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def update(
        self, layer_idx: int, z_k: torch.Tensor, z_v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = z_k.shape[1]
        end = self.seq_len + t
        if end > self.max_seq_len:
            raise ValueError(f"Sequence length {end} exceeds max_seq_len {self.max_seq_len}")
        self.k_latents[layer_idx][:, self.seq_len : end, :] = z_k
        self.v_latents[layer_idx][:, self.seq_len : end, :] = z_v
        return self.k_latents[layer_idx][:, :end, :], self.v_latents[layer_idx][:, :end, :]

    def update_static(
        self,
        layer_idx: int,
        z_k: torch.Tensor,
        z_v: torch.Tensor,
        cache_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe static-shape KV update using a 1-element GPU position tensor."""
        self.k_latents[layer_idx].index_copy_(1, cache_pos, z_k)
        self.v_latents[layer_idx].index_copy_(1, cache_pos, z_v)
        return self.k_latents[layer_idx], self.v_latents[layer_idx]

    def advance(self, num_tokens: int) -> None:
        self.seq_len += num_tokens

    def memory_bytes(self) -> int:
        return sum(t.nbytes for t in self.k_latents) + sum(t.nbytes for t in self.v_latents)

    def standard_fp16_bytes(self, hidden_size: int) -> int:
        return self.num_layers * 2 * self.max_seq_len * hidden_size * 2