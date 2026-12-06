from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from subbit.layers import FactorMode, FactorizedBinaryLinear, LatentKVCache


@dataclass
class SubBitConfig:
    model_version: str = "demo-v1"
    vocab_size: int = 512
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_layers: int = 8
    num_heads: int = 16
    rank: int = 256
    max_seq_len: int = 512
    mode: FactorMode = "littlebit"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, device: str = "cuda"):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class SubBitAttention(nn.Module):
    def __init__(self, cfg: SubBitConfig, layer_idx: int, device: str, init_random: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads

        kwargs = dict(mode=cfg.mode, device=device, init_random=init_random)
        self.q_proj = FactorizedBinaryLinear(cfg.hidden_size, cfg.hidden_size, cfg.rank, **kwargs)
        self.k_proj = FactorizedBinaryLinear(cfg.hidden_size, cfg.hidden_size, cfg.rank, **kwargs)
        self.v_proj = FactorizedBinaryLinear(cfg.hidden_size, cfg.hidden_size, cfg.rank, **kwargs)
        self.o_proj = FactorizedBinaryLinear(cfg.hidden_size, cfg.hidden_size, cfg.rank, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: LatentKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x)

        z_k = self.k_proj.project_latent(x)
        z_v = self.v_proj.project_latent(x)

        if kv_cache is not None:
            if cache_pos is not None:
                z_k_all, z_v_all = kv_cache.update_static(self.layer_idx, z_k, z_v, cache_pos)
            else:
                z_k_all, z_v_all = kv_cache.update(self.layer_idx, z_k, z_v)
        else:
            z_k_all, z_v_all = z_k, z_v

        k = self.k_proj.reconstruct_from_latent(z_k_all)
        v = self.v_proj.reconstruct_from_latent(z_v_all)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)

        if attn_mask is not None:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(kv_cache is None and seq_len > 1)
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(attn_out)


class SubBitMLP(nn.Module):
    def __init__(self, cfg: SubBitConfig, device: str, init_random: bool):
        super().__init__()
        kwargs = dict(mode=cfg.mode, device=device, init_random=init_random)
        self.gate_proj = FactorizedBinaryLinear(
            cfg.hidden_size, cfg.intermediate_size, cfg.rank, **kwargs
        )
        self.up_proj = FactorizedBinaryLinear(
            cfg.hidden_size, cfg.intermediate_size, cfg.rank, **kwargs
        )
        self.down_proj = FactorizedBinaryLinear(
            cfg.intermediate_size, cfg.hidden_size, cfg.rank, **kwargs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SubBitBlock(nn.Module):
    def __init__(self, cfg: SubBitConfig, layer_idx: int, device: str, init_random: bool):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size, device=device)
        self.attn = SubBitAttention(cfg, layer_idx, device, init_random)
        self.norm2 = RMSNorm(cfg.hidden_size, device=device)
        self.mlp = SubBitMLP(cfg, device, init_random)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: LatentKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache, cache_pos=cache_pos, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class SubBitCUDAGraphDecoder:
    """
    Captures single-token autoregressive decode (all layers + argmax) into a single
    CUDA Graph so the CPU dispatches the entire forward pass in one driver call.
    """

    def __init__(
        self,
        model: "SubBitForCausalLM",
        kv_cache: LatentKVCache,
        prefill_len: int,
    ):
        self.model = model
        self.kv_cache = kv_cache
        device = kv_cache.k_latents[0].device
        max_seq = kv_cache.max_seq_len

        self.static_token = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.static_pos = torch.tensor([max_seq - 1], device=device, dtype=torch.long)
        self.static_mask = torch.zeros((1, 1, 1, max_seq), device=device, dtype=torch.bool)
        self.static_mask[..., :prefill_len] = True
        self.static_mask[..., max_seq - 1] = True
        self.static_next_token = torch.zeros((1, 1), device=device, dtype=torch.long)

        # Warmup on a side stream (using spare tail slot max_seq - 1) to finalize Triton autotuning
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                logits = self.model(
                    self.static_token,
                    kv_cache=self.kv_cache,
                    cache_pos=self.static_pos,
                    attn_mask=self.static_mask,
                )
                self.static_next_token.copy_(logits[:, -1, :].argmax(dim=-1, keepdim=True))
        torch.cuda.current_stream(device=device).wait_stream(stream)

        # Capture the static decode graph
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            logits = self.model(
                self.static_token,
                kv_cache=self.kv_cache,
                cache_pos=self.static_pos,
                attn_mask=self.static_mask,
            )
            self.static_next_token.copy_(logits[:, -1, :].argmax(dim=-1, keepdim=True))

        # Reset mask to exact prefill boundary
        self.static_mask.zero_()
        self.static_mask[..., :prefill_len] = True

    def step(self, token_id: torch.Tensor, pos: int) -> torch.Tensor:
        self.static_token.copy_(token_id)
        self.static_pos.fill_(pos)
        self.static_mask[..., pos] = True
        self.graph.replay()
        return self.static_next_token


class SubBitForCausalLM(nn.Module):
    def __init__(self, config: SubBitConfig, device: str = "cuda", init_random: bool = True):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device=device, dtype=torch.float16
        )
        self.layers = nn.ModuleList(
            [SubBitBlock(config, i, device, init_random) for i in range(config.num_layers)]
        )
        self.final_norm = RMSNorm(config.hidden_size, device=device)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, device=device, dtype=torch.float16
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: LatentKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, kv_cache=kv_cache, cache_pos=cache_pos, attn_mask=attn_mask)
        if kv_cache is not None and cache_pos is None:
            kv_cache.advance(input_ids.shape[1])
        return self.lm_head(self.final_norm(h))

    def linear_weight_stats(self) -> dict[str, float]:
        packed_bytes = 0
        dense_params = 0
        for mod in self.modules():
            if isinstance(mod, FactorizedBinaryLinear):
                packed_bytes += mod.weight_bytes()
                dense_params += mod.in_features * mod.out_features
        return {
            "packed_linear_mb": packed_bytes / 1024**2,
            "equivalent_fp16_mb": (dense_params * 2) / 1024**2,
            "effective_bpw": (packed_bytes * 8.0) / max(dense_params, 1),
        }

    @torch.inference_mode()
    def generate_with_metrics(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        use_cuda_graph: bool = True,
    ) -> tuple[list[int], dict[str, float]]:
        device = input_ids.device
        use_cuda = device.type == "cuda"
        prefill_len = input_ids.shape[1]
        kv_cache = LatentKVCache(
            num_layers=self.config.num_layers,
            max_seq_len=prefill_len + max_new_tokens + 4,
            rank=self.config.rank,
            device=str(device),
        )

        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = self.forward(input_ids, kv_cache=kv_cache)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if use_cuda:
            torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        generated_buf = torch.empty((max_new_tokens,), device=device, dtype=torch.long)
        generated_buf[0] = next_token.squeeze()

        if use_cuda and use_cuda_graph and max_new_tokens > 1:
            decoder = SubBitCUDAGraphDecoder(self, kv_cache, prefill_len=prefill_len)
            torch.cuda.synchronize()
            t_decode_start = time.perf_counter()
            cur_token = next_token
            for step_idx in range(1, max_new_tokens):
                cur_token = decoder.step(cur_token, pos=prefill_len + step_idx - 1)
                generated_buf[step_idx] = cur_token.squeeze()
            torch.cuda.synchronize()
            kv_cache.advance(max_new_tokens - 1)
        else:
            t_decode_start = time.perf_counter()
            cur_token = next_token
            for step_idx in range(1, max_new_tokens):
                logits = self.forward(cur_token, kv_cache=kv_cache)
                cur_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated_buf[step_idx] = cur_token.squeeze()
            if use_cuda:
                torch.cuda.synchronize()

        decode_sec = max(time.perf_counter() - t_decode_start, 1e-6)
        generated = generated_buf.tolist()

        metrics = {
            "ttft_ms": round(ttft_ms, 2),
            "decode_tok_s": round(max(len(generated) - 1, 1) / decode_sec, 2),
            "latent_kv_mb": round(kv_cache.memory_bytes() / 1024**2, 3),
            "standard_kv_mb": round(
                kv_cache.standard_fp16_bytes(self.config.hidden_size) / 1024**2, 3
            ),
            "vram_allocated_mb": (
                round(torch.cuda.memory_allocated() / 1024**2, 2) if use_cuda else 0.0
            ),
        }
        return generated, metrics