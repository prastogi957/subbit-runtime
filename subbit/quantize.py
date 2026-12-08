from __future__ import annotations

import ctypes
import gc
import math
import time
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from subbit import format as subbit_format
from subbit.format import pack_binary_matrix
from subbit.layers import FactorMode, FactorizedBinaryLinear


def _release_host_mem() -> None:
    """Force GC and ask glibc to return freed heap arenas to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _ste_sign(x: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator for {-1, +1} binarization."""
    x_clamped = x.clamp(-1.0, 1.0)
    signed = torch.where(x >= 0, 1.0, -1.0)
    return x_clamped + (signed - x_clamped).detach()


def _cast_floats(obj, dtype: torch.dtype):
    """Recursively cast floating-point tensors inside args/kwargs without touching ints/bools."""
    if isinstance(obj, torch.Tensor):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        return tuple(_cast_floats(x, dtype) for x in obj)
    if isinstance(obj, list):
        return [_cast_floats(x, dtype) for x in obj]
    if isinstance(obj, dict):
        return {k: _cast_floats(v, dtype) for k, v in obj.items()}
    return obj


def _move_to_device(obj, device: torch.device | str):
    """Recursively move tensors inside nested args/kwargs to target device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def _balance_scales_fp16_safe(
    g: torch.Tensor,
    h: torch.Tensor,
    l_vec: torch.Tensor | None,
    mode: FactorMode,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Re-balance (g, h, l) while preserving the exact product h * l * g:
      * g is normalized to unit RMS so input activations keep natural scale
      * h and l share the remaining RMS via sqrt so neither overflows FP16
    """
    g_rms = g.pow(2).mean().sqrt().clamp_min(1e-6)
    g = g / g_rms
    h = h * g_rms

    if mode == "littlebit" and l_vec is not None:
        h_rms = h.pow(2).mean().sqrt().clamp_min(1e-6)
        l_rms = l_vec.pow(2).mean().sqrt().clamp_min(1e-6)
        target = (h_rms * l_rms).sqrt().clamp(1e-4, 1e3)
        h = (h / h_rms) * target
        l_vec = (l_vec / l_rms) * target

    return g, h, l_vec


def _unpack_binary_matrix(packed_t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack (K // 32, N) int32 packed weights into an (N, K) {-1, +1} tensor."""
    unpack_fn = getattr(subbit_format, "unpack_binary_matrix", None)
    if unpack_fn is not None:
        try:
            return unpack_fn(packed_t).to(dtype)
        except TypeError:
            pass

    k_words, n_cols = packed_t.shape
    shifts = torch.arange(32, device=packed_t.device, dtype=torch.int32)
    bits = ((packed_t.unsqueeze(-1) >> shifts) & 1).to(dtype)
    return bits.permute(1, 0, 2).reshape(n_cols, k_words * 32) * 2.0 - 1.0


class _PackedBinaryMatmul(torch.autograd.Function):
    """Autograd-safe matmul that keeps weights packed in int32 and unpacks on the fly."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(packed_t)
        w = _unpack_binary_matrix(packed_t, dtype=x.dtype)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (packed_t,) = ctx.saved_tensors
        w = _unpack_binary_matrix(packed_t, dtype=grad_output.dtype)
        grad_x = torch.matmul(grad_output, w)
        return grad_x, None


def _distill_binary_forward(self: FactorizedBinaryLinear, x: torch.Tensor) -> torch.Tensor:
    """Multiplicative-scale differentiable forward pass used during KL distillation."""
    dt = x.dtype
    g_cur = self._d_g_base * self._d_g_mult
    h_cur = self._d_h_base * self._d_h_mult

    z = _PackedBinaryMatmul.apply(x * g_cur.to(dt), self.V_packed_t)
    if self._d_l_base is not None:
        l_cur = self._d_l_base * self._d_l_mult
        z = z * l_cur.to(z.dtype)
    y = _PackedBinaryMatmul.apply(z, self.U_packed_t)
    y = y * h_cur.to(y.dtype)
    if self._d_bias is not None:
        y = y + self._d_bias.to(y.dtype)
    return y


def _safe_cholesky(h_mat: torch.Tensor) -> torch.Tensor:
    """Compute damped Cholesky factor L such that H + damp*I = L @ L^T with low peak VRAM."""
    h_sym = 0.5 * (h_mat + h_mat.t())
    diag_mean = h_sym.diagonal().mean().clamp_min(1e-4)
    for frac in (0.01, 0.05, 0.1, 0.5):
        h_d = h_sym.clone()
        h_d.diagonal().add_(frac * diag_mean)
        l_chol, info = torch.linalg.cholesky_ex(h_d)
        del h_d
        if int(info.item()) == 0:
            del h_sym
            return l_chol
        del l_chol
    del h_sym
    return torch.eye(h_mat.shape[0], device=h_mat.device, dtype=torch.float32) * diag_mean.sqrt()


def _solve_g_hessian_cg(
    a_mat: torch.Tensor,
    w_h: torch.Tensor,
    h_mat: torch.Tensor,
    g_init: torch.Tensor,
    iters: int = 15,
) -> torch.Tensor:
    """
    Solve ((A^T A) * H + damp*I) g = diag(A^T W H) via matrix-free Conjugate Gradient
    without allocating a K x K Gram matrix.
    """
    diag_ata = a_mat.pow(2).sum(dim=0)
    diag_h = h_mat.diagonal().clamp_min(1e-6)
    damp = (1e-3 * (diag_ata * diag_h).mean()).clamp_min(1e-6)
    rhs = (a_mat * w_h).sum(dim=0)

    def _matvec(v: torch.Tensor) -> torch.Tensor:
        return (a_mat * ((a_mat * v[None, :]) @ h_mat)).sum(dim=0) + damp * v

    x = g_init.clone()
    r = rhs - _matvec(x)
    p = r.clone()
    rs_old = torch.dot(r, r)
    if rs_old < 1e-12:
        return x

    for _ in range(iters):
        ap = _matvec(p)
        denom = torch.dot(p, ap).clamp_min(1e-12)
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = torch.dot(r, r)
        if rs_new < 1e-10:
            break
        p = r + (rs_new / rs_old.clamp_min(1e-12)) * p
        rs_old = rs_new
    return x


def _solve_exact_scales_hessian(
    w: torch.Tensor,
    w_l: torch.Tensor,
    h_mat: torch.Tensor | None,
    l_chol: torch.Tensor | None,
    u_sign: torch.Tensor,
    vt_sign: torch.Tensor,
    mode: FactorMode,
    iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Alternating exact closed-form solver for (h, l, g) in the activation Hessian metric."""
    out_features, in_features = w.shape
    eff_rank = u_sign.shape[1]
    device = w.device

    h = torch.ones(out_features, device=device, dtype=torch.float32)
    g = torch.ones(in_features, device=device, dtype=torch.float32)
    l_vec = torch.ones(eff_rank, device=device, dtype=torch.float32)
    w_h = (w_l @ l_chol.t()) if l_chol is not None else None

    for _ in range(iters):
        v_gl = (vt_sign * g[None, :]) @ l_chol if l_chol is not None else (vt_sign * g[None, :])

        if mode == "littlebit":
            u_h = h[:, None] * u_sign
            gram = (u_h.t() @ u_h) * (v_gl @ v_gl.t())
            rhs = ((u_h.t() @ w_l) * v_gl).sum(dim=1)
            gram.diagonal().add_(1e-4 * gram.diagonal().mean().clamp_min(1.0))
            l_vec = torch.linalg.solve(gram, rhs)

        m_mat = (u_sign * l_vec[None, :]) @ v_gl
        h = (w_l * m_mat).sum(dim=1) / m_mat.pow(2).sum(dim=1).clamp_min(1e-8)

        a_mat = (h[:, None] * u_sign * l_vec[None, :]) @ vt_sign
        if h_mat is None or w_h is None:
            g = (w * a_mat).sum(dim=0) / a_mat.pow(2).sum(dim=0).clamp_min(1e-8)
        else:
            g = _solve_g_hessian_cg(a_mat, w_h, h_mat, g, iters=15)

    return h, l_vec, g


@torch.no_grad()
def _init_binary_factors_hessian(
    linear: nn.Linear,
    h_cpu: torch.Tensor | None,
    rank: int,
    mode: FactorMode,
) -> tuple[
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Hessian-weighted Residual Block Binary SVD (SVD-LLM / NanoQuant whitening):
    Decomposes W @ L in activation space, maps V back via L^{-1}, and returns
    binary signs alongside continuous confidence magnitudes for STE refinement.
    """
    w = linear.weight.detach().float()
    out_features, in_features = w.shape
    device = w.device

    max_valid_rank = (min(in_features, out_features) // 32) * 32
    eff_rank = max(32, min(rank, max_valid_rank))

    if h_cpu is not None:
        h_raw = h_cpu.to(device=device, dtype=torch.float32)
        l_chol = _safe_cholesky(h_raw)
        del h_raw
        h_mat = l_chol @ l_chol.t()
        w_l = w @ l_chol
    else:
        h_mat = None
        l_chol = None
        w_l = w

    residual_l = w_l.clone()
    block_size = 32
    min_dim = min(out_features, in_features)
    u_blocks, vt_blocks = [], []
    u_cont_blocks, vt_cont_blocks = [], []

    for _ in range(eff_rank // block_size):
        q = min(block_size + 8, min_dim)
        u_b, _, v_b = torch.svd_lowrank(residual_l, q=q, niter=3)
        u_k_cont = u_b[:, :block_size]
        vt_tilde_k = v_b[:, :block_size].t()

        if l_chol is not None:
            vt_k_cont = torch.linalg.solve_triangular(
                l_chol.t(), vt_tilde_k.t(), upper=True
            ).t()
        else:
            vt_k_cont = vt_tilde_k

        u_k = torch.where(u_k_cont >= 0, 1.0, -1.0)
        vt_k = torch.where(vt_k_cont >= 0, 1.0, -1.0)
        vt_k_l = (vt_k @ l_chol) if l_chol is not None else vt_k

        gram = (u_k.t() @ u_k) * (vt_k_l @ vt_k_l.t())
        rhs = ((u_k.t() @ residual_l) * vt_k_l).sum(dim=1)
        gram.diagonal().add_(1e-3 * gram.diagonal().mean().clamp_min(1.0))
        l_k = torch.linalg.solve(gram, rhs)

        residual_l = residual_l - (u_k * l_k[None, :]) @ vt_k_l
        if mode == "nanoquant":
            flip = torch.where(l_k >= 0, 1.0, -1.0)
            u_k = u_k * flip[None, :]
            u_k_cont = u_k_cont * flip[None, :]

        u_blocks.append(u_k)
        vt_blocks.append(vt_k)
        u_cont_blocks.append(u_k_cont)
        vt_cont_blocks.append(vt_k_cont)

    u_sign = torch.cat(u_blocks, dim=1)
    vt_sign = torch.cat(vt_blocks, dim=0)
    u_cont = torch.cat(u_cont_blocks, dim=1)
    vt_cont = torch.cat(vt_cont_blocks, dim=0)

    h, l_vec, g = _solve_exact_scales_hessian(
        w, w_l, h_mat, l_chol, u_sign, vt_sign, mode, iters=3
    )
    g, h, l_bal = _balance_scales_fp16_safe(g, h, l_vec if mode == "littlebit" else None, mode)
    l_vec = l_bal if l_bal is not None else l_vec

    u_conf = (u_cont.abs() / u_cont.abs().median().clamp_min(1e-6)).clamp(0.15, 2.5) * 0.10
    vt_conf = (vt_cont.abs() / vt_cont.abs().median().clamp_min(1e-6)).clamp(0.15, 2.5) * 0.10
    u_lat_init = u_sign * u_conf
    vt_lat_init = vt_sign * vt_conf

    del h_mat, l_chol, w_l, residual_l
    return eff_rank, u_lat_init, vt_lat_init, h, l_vec, g, u_sign, vt_sign


class STEQuantLinear(nn.Module):
    """Differentiable low-rank binary layer used during block-wise reconstruction."""

    def __init__(
        self,
        linear: nn.Linear,
        h_cpu: torch.Tensor | None,
        rank: int,
        mode: FactorMode,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.mode = mode

        eff_rank, u_lat_init, vt_lat_init, h, l_vec, g, _, _ = _init_binary_factors_hessian(
            linear, h_cpu, rank, mode
        )
        self.rank = eff_rank

        self.u_lat = nn.Parameter(u_lat_init.float())
        self.vt_lat = nn.Parameter(vt_lat_init.float())
        self.register_buffer("h_base", h.float())
        self.register_buffer("g_base", g.float())
        self.register_buffer("l_base", l_vec.float())

        self.h_mult = nn.Parameter(torch.ones_like(h, dtype=torch.float32))
        self.g_mult = nn.Parameter(torch.ones_like(g, dtype=torch.float32))
        self.l_mult = (
            nn.Parameter(torch.ones_like(l_vec, dtype=torch.float32))
            if mode == "littlebit"
            else None
        )
        self.bias = (
            nn.Parameter(linear.bias.detach().float().clone())
            if linear.bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u_b = _ste_sign(self.u_lat)
        vt_b = _ste_sign(self.vt_lat)
        g_cur = self.g_base * self.g_mult
        h_cur = self.h_base * self.h_mult

        z = F.linear(x * g_cur, vt_b)
        if self.l_mult is not None:
            z = z * (self.l_base * self.l_mult)
        y = F.linear(z, u_b) * h_cur
        if self.bias is not None:
            y = y + self.bias
        return y

    @torch.no_grad()
    def to_packed(self) -> FactorizedBinaryLinear:
        """Balance scales into safe FP16 dynamic range and pack into int32 Triton buffers."""
        u_sign = torch.where(self.u_lat >= 0, 1.0, -1.0)
        vt_sign = torch.where(self.vt_lat >= 0, 1.0, -1.0)
        g_final = self.g_base * self.g_mult
        h_final = self.h_base * self.h_mult
        l_final = (self.l_base * self.l_mult) if self.l_mult is not None else None

        g_final, h_final, l_final = _balance_scales_fp16_safe(g_final, h_final, l_final, self.mode)

        has_bias = self.bias is not None
        layer = FactorizedBinaryLinear(
            self.in_features,
            self.out_features,
            self.rank,
            mode=self.mode,
            bias=has_bias,
            device=str(u_sign.device),
            init_random=False,
        )
        layer.V_packed_t.copy_(pack_binary_matrix(vt_sign))
        layer.U_packed_t.copy_(pack_binary_matrix(u_sign))
        layer.g.copy_(g_final.clamp(-60000.0, 60000.0).to(torch.float16))
        layer.h.copy_(h_final.clamp(-60000.0, 60000.0).to(torch.float16))
        if l_final is not None and layer.l is not None:
            layer.l.copy_(l_final.clamp(-60000.0, 60000.0).to(torch.float16))
        if has_bias and layer.bias is not None:
            layer.bias.copy_(self.bias.clamp(-60000.0, 60000.0).to(torch.float16))
        return layer


def _replace_in_block(block: nn.Module, fn, prefix: str = "") -> tuple[int, int, int]:
    count = 0
    dense_b = 0
    packed_b = 0
    for name, child in list(block.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        new_mod, d_b, p_b = fn(full, child)
        if new_mod is not None:
            setattr(block, name, new_mod)
            count += 1
            dense_b += d_b
            packed_b += p_b
        else:
            c, db, pb = _replace_in_block(child, fn, prefix=full)
            count += c
            dense_b += db
            packed_b += pb
    return count, dense_b, packed_b


def _run_block(block: nn.Module, x: torch.Tensor, kwargs: dict) -> torch.Tensor:
    out = block(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _make_calib_chunks(
    tokenizer, calib_texts: Sequence[str], num_samples: int, seq_len: int, batch_size: int
) -> torch.Tensor:
    joined = "\n\n".join(t for t in calib_texts if t.strip())
    all_ids = tokenizer(
        joined[: num_samples * seq_len * 8], return_tensors="pt", add_special_tokens=False
    )["input_ids"][0]
    usable_batches = max(1, (all_ids.numel() // seq_len) // batch_size)
    usable_samples = min(num_samples, usable_batches * batch_size)
    return all_ids[: usable_samples * seq_len].view(usable_samples, seq_len)


def _exact_topk_tail_kl(
    s_logits_f: torch.Tensor,
    t_vals: torch.Tensor,
    t_ids: torch.Tensor,
    t_lse: torch.Tensor,
) -> torch.Tensor:
    """
    Exact 65-bucket forward KL divergence at T=1.0 (top-64 exact tokens + 1 residual tail bucket).
    Strictly >= 0 with zero renormalization distortion, tracking true T=1.0 perplexity directly.
    """
    t_log_p = t_vals - t_lse.unsqueeze(-1)
    t_p = t_log_p.exp()
    t_tail = (1.0 - t_p.sum(dim=-1)).clamp(1e-6, 1.0)

    s_log_p_full = F.log_softmax(s_logits_f, dim=-1)
    s_log_p = torch.gather(s_log_p_full, dim=-1, index=t_ids)
    s_top_sum = s_log_p.exp().sum(dim=-1).clamp(0.0, 1.0 - 1e-6)
    s_tail = (1.0 - s_top_sum).clamp(1e-6, 1.0)

    kl_top = (t_p * (t_log_p - s_log_p)).sum(dim=-1)
    kl_tail = t_tail * (t_tail.log() - s_tail.log())
    return (kl_top + kl_tail).mean()


@torch.no_grad()
def _capture_layer0_inputs(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    device: torch.device,
    offload: bool,
    per_batch_kwargs: bool = False,
) -> tuple[list[torch.Tensor], dict | list[dict]]:
    """
    Capture exact hidden states & kwargs entering model.model.layers[0].
    When offload=True, temporarily moves only embed_tokens and rotary_emb onto device.
    """
    layers = model.model.layers
    inps: list[torch.Tensor] = []
    kwargs_out: list[dict] = []
    captured_single: dict = {}

    class _StopForward(Exception):
        pass

    def _catcher(_mod, args, kwargs):
        h = args[0] if len(args) > 0 else kwargs["hidden_states"]
        inps.append(h.detach().cpu() if offload else h.detach().clone())
        if per_batch_kwargs or not captured_single:
            clean_kw = {}
            for k, v in kwargs.items():
                if k in ("hidden_states", "past_key_values"):
                    continue
                clean_kw[k] = _move_to_device(v, "cpu") if (offload and per_batch_kwargs) else v
            clean_kw["use_cache"] = False
            if per_batch_kwargs:
                kwargs_out.append(clean_kw)
            else:
                captured_single.update(clean_kw)
        raise _StopForward()

    embed = (
        model.get_input_embeddings()
        if hasattr(model, "get_input_embeddings")
        else model.model.embed_tokens
    )
    rotary = getattr(model.model, "rotary_emb", None)

    if offload:
        embed.to(device)
        if rotary is not None:
            rotary.to(device)

    hook = layers[0].register_forward_pre_hook(_catcher, with_kwargs=True)
    try:
        for batch_ids in token_batches:
            try:
                model(input_ids=batch_ids.to(device), use_cache=False)
            except _StopForward:
                pass
    finally:
        hook.remove()
        if offload:
            embed.to("cpu")
            if rotary is not None:
                rotary.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return inps, (kwargs_out if per_batch_kwargs else captured_single)


@torch.no_grad()
def capture_teacher_top_logits(
    model: nn.Module,
    token_chunks: torch.Tensor,
    top_k: int = 64,
    batch_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Cache the FP16 teacher's top-K logits plus exact full-vocab logsumexp on CPU RAM
    (~6 MB for 128 x 128 x 64) so KL distillation has zero truncation distortion.
    """
    device = next(model.parameters()).device
    vals_list, ids_list, lse_list = [], [], []
    for i in range(0, token_chunks.shape[0], batch_size):
        batch = token_chunks[i : i + batch_size].to(device)
        logits = model(input_ids=batch, use_cache=False).logits.float()
        lse = torch.logsumexp(logits, dim=-1)
        vals, ids = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
        vals_list.append(vals.to(torch.float16).cpu())
        ids_list.append(ids.to(torch.int32).cpu())
        lse_list.append(lse.to(torch.float32).cpu())
    return (
        torch.cat(vals_list, dim=0),
        torch.cat(ids_list, dim=0),
        torch.cat(lse_list, dim=0),
    )


@torch.no_grad()
def _compute_teacher_logits_from_hidden(
    model: nn.Module,
    final_h_chunks: list[torch.Tensor],
    device: torch.device,
    top_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact top-K teacher logits + LSE from the final FP16 hidden states
    already produced by the last transformer block (1 sequence at a time to cap VRAM).
    """
    norm = getattr(model.model, "norm", None)
    lm_head = (
        model.get_output_embeddings()
        if hasattr(model, "get_output_embeddings")
        else model.lm_head
    )

    vals_list, ids_list, lse_list = [], [], []
    for x_batch in final_h_chunks:
        for j in range(x_batch.shape[0]):
            h = x_batch[j : j + 1].to(device)
            if norm is not None:
                h = norm(h)
            logits = lm_head(h).float()
            lse = torch.logsumexp(logits, dim=-1)
            vals, ids = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)
            vals_list.append(vals.to(torch.float16).cpu())
            ids_list.append(ids.to(torch.int32).cpu())
            lse_list.append(lse.to(torch.float32).cpu())
            del h, logits

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        torch.cat(vals_list, dim=0),
        torch.cat(ids_list, dim=0),
        torch.cat(lse_list, dim=0),
    )


def distill_packed_scales_kl(
    model: nn.Module,
    token_chunks: torch.Tensor,
    teacher_vals: torch.Tensor,
    teacher_ids: torch.Tensor,
    teacher_lse: torch.Tensor,
    steps: int = 120,
    batch_size: int = 2,
    grad_accum: int = 2,
    lr: float = 1e-3,
) -> tuple[float, float]:
    """
    End-to-end exact T=1.0 top-64 + tail KL distillation over multiplicative scale factors
    (g_mult, l_mult, h_mult), biases, and RMSNorm weights while binary weights remain packed
    in int32. Strictly monotonic via Step-0 baseline + best-checkpoint guard.
    """
    device = next(model.parameters()).device
    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    )
    was_training = model.training

    for p in model.parameters():
        p.requires_grad_(False)

    mult_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    packed_layers: list[FactorizedBinaryLinear] = []
    norm_modules: list[nn.Module] = []

    for mod in model.modules():
        if isinstance(mod, FactorizedBinaryLinear):
            packed_layers.append(mod)
            mod._d_g_base = mod.g.detach().float().clone()
            mod._d_h_base = mod.h.detach().float().clone()
            mod._d_g_mult = nn.Parameter(torch.ones_like(mod._d_g_base))
            mod._d_h_mult = nn.Parameter(torch.ones_like(mod._d_h_base))
            mult_params.extend([mod._d_g_mult, mod._d_h_mult])

            if mod.l is not None:
                mod._d_l_base = mod.l.detach().float().clone()
                mod._d_l_mult = nn.Parameter(torch.ones_like(mod._d_l_base))
                mult_params.append(mod._d_l_mult)
            else:
                mod._d_l_base = None
                mod._d_l_mult = None

            if mod.bias is not None:
                mod._d_bias = nn.Parameter(mod.bias.detach().float().clone())
                other_params.append(mod._d_bias)
            else:
                mod._d_bias = None
        elif "norm" in mod.__class__.__name__.lower():
            norm_modules.append(mod)
            for p in mod.parameters(recurse=False):
                p.data = p.data.float()
                p.requires_grad_(True)
                other_params.append(p)

    trainable = mult_params + other_params
    orig_forward = FactorizedBinaryLinear.forward
    emb_hook = None

    def _snapshot() -> list[torch.Tensor]:
        return [p.detach().cpu().clone() for p in trainable]

    def _restore(snap: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for p, saved in zip(trainable, snap):
                p.copy_(saved.to(device))

    @torch.no_grad()
    def _eval_calib_loss(n_eval: int = 16) -> tuple[float, float]:
        n_use = min(n_eval, token_chunks.shape[0])
        kl_sum, ce_sum, count = 0.0, 0.0, 0
        for i in range(0, n_use, batch_size):
            sl = slice(i, min(i + batch_size, n_use))
            x_ids = token_chunks[sl].to(device)
            t_vals = teacher_vals[sl].to(device, dtype=torch.float32)
            t_ids = teacher_ids[sl].to(device, dtype=torch.long)
            t_lse = teacher_lse[sl].to(device, dtype=torch.float32)

            if use_cuda:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    s_logits = model(input_ids=x_ids, use_cache=False).logits
            else:
                s_logits = model(input_ids=x_ids, use_cache=False).logits
            s_logits_f = s_logits.float()

            kl = float(_exact_topk_tail_kl(s_logits_f, t_vals, t_ids, t_lse).item())
            ce = float(
                F.cross_entropy(
                    s_logits_f[:, :-1, :].reshape(-1, s_logits_f.shape[-1]),
                    x_ids[:, 1:].reshape(-1),
                ).item()
            )
            kl_sum += kl
            ce_sum += ce
            count += 1
        return kl_sum / max(count, 1), ce_sum / max(count, 1)

    init_kl = 0.0
    best_kl = float("inf")
    best_snap = _snapshot()

    try:
        FactorizedBinaryLinear.forward = _distill_binary_forward

        init_kl, init_ce = _eval_calib_loss()
        best_kl = init_kl
        best_snap = _snapshot()
        print(
            f"  KL Distill step 000/{steps:03d} | "
            f"exact KL: {init_kl:.3f} | calib PPL: {math.exp(min(init_ce, 20.0)):.2f}"
        )

        if hasattr(model, "get_input_embeddings"):
            def _make_inputs_require_grad(_mod, _inp, output):
                return output.requires_grad_(True)

            emb_hook = model.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)

        model.train()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        optimizer = torch.optim.AdamW(
            [
                {"params": mult_params, "lr": lr, "weight_decay": 0.0},
                {"params": other_params, "lr": lr * 0.25, "weight_decay": 0.0},
            ]
        )
        warmup = min(10, max(1, steps // 6))

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = float(step_idx - warmup) / float(max(1, steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        n_samples = token_chunks.shape[0]
        t0 = time.perf_counter()

        with torch.enable_grad():
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)

                for acc in range(grad_accum):
                    idx = ((step * grad_accum + acc) * batch_size) % n_samples
                    sl = slice(idx, min(idx + batch_size, n_samples))
                    x_ids = token_chunks[sl].to(device)
                    t_vals = teacher_vals[sl].to(device, dtype=torch.float32)
                    t_ids = teacher_ids[sl].to(device, dtype=torch.long)
                    t_lse = teacher_lse[sl].to(device, dtype=torch.float32)

                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            s_logits = model(input_ids=x_ids, use_cache=False).logits
                    else:
                        s_logits = model(input_ids=x_ids, use_cache=False).logits

                    loss = _exact_topk_tail_kl(s_logits.float(), t_vals, t_ids, t_lse) / grad_accum
                    loss.backward()

                torch.nn.utils.clip_grad_norm_(trainable, 0.5)
                optimizer.step()
                scheduler.step()

                with torch.no_grad():
                    for p in mult_params:
                        p.clamp_(0.2, 5.0)

                if (step + 1) % 15 == 0 or (step + 1) == steps:
                    cur_kl, cur_ce = _eval_calib_loss()
                    marker = ""
                    if math.isfinite(cur_kl) and cur_kl < best_kl:
                        best_kl = cur_kl
                        best_snap = _snapshot()
                        marker = " *"
                    print(
                        f"  KL Distill step {step + 1:03d}/{steps:03d} | "
                        f"exact KL: {cur_kl:.3f} | calib PPL: {math.exp(min(cur_ce, 20.0)):.2f} "
                        f"({time.perf_counter() - t0:.1f}s){marker}"
                    )

        del optimizer, scheduler
    finally:
        if emb_hook is not None:
            emb_hook.remove()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.train(was_training)

        _restore(best_snap)
        FactorizedBinaryLinear.forward = orig_forward

        with torch.no_grad():
            for mod in packed_layers:
                g_f = (mod._d_g_base * mod._d_g_mult).detach().float()
                h_f = (mod._d_h_base * mod._d_h_mult).detach().float()
                l_f = (
                    (mod._d_l_base * mod._d_l_mult).detach().float()
                    if mod._d_l_base is not None
                    else None
                )
                b_f = mod._d_bias.detach().float() if mod._d_bias is not None else None

                g_f, h_f, l_f = _balance_scales_fp16_safe(g_f, h_f, l_f, mod.mode)
                mod.g.copy_(g_f.clamp(-60000.0, 60000.0).to(torch.float16))
                mod.h.copy_(h_f.clamp(-60000.0, 60000.0).to(torch.float16))
                if l_f is not None and mod.l is not None:
                    mod.l.copy_(l_f.clamp(-60000.0, 60000.0).to(torch.float16))
                if b_f is not None and mod.bias is not None:
                    mod.bias.copy_(b_f.clamp(-60000.0, 60000.0).to(torch.float16))

                for attr in (
                    "_d_g_base",
                    "_d_h_base",
                    "_d_l_base",
                    "_d_g_mult",
                    "_d_h_mult",
                    "_d_l_mult",
                    "_d_bias",
                ):
                    if hasattr(mod, attr):
                        delattr(mod, attr)

            for mod in norm_modules:
                for p in mod.parameters(recurse=False):
                    p.data = p.data.clamp(-60000.0, 60000.0).to(torch.float16)
                    p.requires_grad_(False)

    del trainable, mult_params, other_params, best_snap
    _release_host_mem()
    if use_cuda:
        torch.cuda.empty_cache()
    return init_kl, best_kl


def quantize_model_blockwise(
    model: nn.Module,
    tokenizer,
    calib_texts: Sequence[str],
    rank: int = 512,
    mode: FactorMode = "littlebit",
    block_steps: int = 150,
    distill_steps: int = 120,
    num_samples: int = 128,
    seq_len: int = 128,
    batch_size: int = 8,
    lr: float = 1e-2,
    skip_blocks: set[int] | None = None,
    offload: bool = False,
    device: str | torch.device | None = None,
) -> tuple[int, int, int, list[float]]:
    """
    Full calibrated sub-1-bit PTQ pipeline:
      1. Capture Layer 0 activations
      2. Per-block Hessian Cholesky Binary SVD init + channel-balanced 2-stage STE
      3. Cache exact top-64 teacher logits + LSE (reusing final block hidden states on offload)
      4. End-to-end exact T=1.0 top-64 + tail KL scale distillation (strictly monotonic)

    When offload=True, keeps the full FP16 model and calibration activations in host CPU RAM
    and streams one transformer block at a time onto `device` (enabling 1.5B–3B PTQ on 4 GB GPUs).
    """
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("Expected a Hugging Face CausalLM with model.model.layers")

    if device is None:
        if offload:
            target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            target_device = next(model.parameters()).device
    else:
        target_device = torch.device(device)

    layers = model.model.layers
    token_chunks = _make_calib_chunks(tokenizer, calib_texts, num_samples, seq_len, batch_size)
    token_batches = [
        token_chunks[i : i + batch_size] for i in range(0, token_chunks.shape[0], batch_size)
    ]

    # 1. Capture exact HF inputs & kwargs entering layer 0
    fp16_inps, captured_kwargs = _capture_layer0_inputs(
        model, token_batches, target_device, offload=offload, per_batch_kwargs=False
    )
    kwargs_fp16 = captured_kwargs
    kwargs_fp32 = _cast_floats(captured_kwargs, torch.float32)

    # 2. For GPU-resident models, cache teacher top-64 logits before modifying weights.
    #    For offload=True, defer until after the last block to reuse final fp16_inps
    #    and avoid a redundant 28-block CPU-RAM spike.
    teacher_vals, teacher_ids, teacher_lse = (None, None, None)
    if distill_steps > 0 and not offload:
        print(
            f"Caching FP16 teacher top-64 logits + LSE across "
            f"{token_chunks.shape[0]} sequences..."
        )
        teacher_vals, teacher_ids, teacher_lse = capture_teacher_top_logits(
            model, token_chunks, top_k=64
        )

    quant_inps = [x.clone() for x in fp16_inps]

    total_replaced = 0
    total_dense_b = 0
    total_packed_b = 0
    block_errors: list[float] = []

    # 3. Sequentially compress and reconstruct each transformer block
    for idx, block in enumerate(layers):
        t_blk = time.perf_counter()

        if offload:
            block.to(target_device)

        if skip_blocks and idx in skip_blocks:
            with torch.no_grad():
                fp16_inps = [
                    _run_block(block, x.to(target_device), kwargs_fp16).detach().cpu()
                    if offload
                    else _run_block(block, x, kwargs_fp16).detach()
                    for x in fp16_inps
                ]
                quant_inps = [
                    _run_block(block, x.to(target_device), kwargs_fp16).detach().cpu()
                    if offload
                    else _run_block(block, x, kwargs_fp16).detach()
                    for x in quant_inps
                ]
            if offload:
                block.to("cpu")
                _release_host_mem()
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()
            print(f"  Block {idx + 1:02d}/{len(layers)} | Kept in FP16 (outlier guard)")
            continue

        # Capture teacher outputs AND full per-linear Hessian H = (1/N) X^T X on CPU
        hessians_cpu: dict[str, torch.Tensor] = {}
        token_counts: dict[str, int] = {}
        h_hooks = []

        def _make_h_hook(lname: str):
            def _pre(_mod, inputs):
                x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
                h_batch = (x.t() @ x).cpu()
                if lname not in hessians_cpu:
                    hessians_cpu[lname] = h_batch
                    token_counts[lname] = x.shape[0]
                else:
                    hessians_cpu[lname] += h_batch
                    token_counts[lname] += x.shape[0]

            return _pre

        for lname, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                h_hooks.append(mod.register_forward_pre_hook(_make_h_hook(lname)))

        try:
            with torch.no_grad():
                fp16_outs = [
                    _run_block(block, x.to(target_device), kwargs_fp16).detach().cpu()
                    if offload
                    else _run_block(block, x, kwargs_fp16).detach()
                    for x in fp16_inps
                ]
        finally:
            for hh in h_hooks:
                hh.remove()

        for lname in hessians_cpu:
            hessians_cpu[lname] = hessians_cpu[lname] / max(token_counts[lname], 1)

        # Swap nn.Linear -> Hessian-whitened STEQuantLinear
        def _to_ste(full_name: str, mod: nn.Module):
            if (
                isinstance(mod, nn.Linear)
                and mod.in_features % 32 == 0
                and min(mod.in_features, mod.out_features) >= 32
            ):
                d_b = mod.weight.nbytes + (mod.bias.nbytes if mod.bias is not None else 0)
                h_c = hessians_cpu.pop(full_name, None)
                ste_layer = STEQuantLinear(mod, h_c, rank=rank, mode=mode)
                del h_c
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()
                return ste_layer, d_b, 0
            return None, 0, 0

        replaced, dense_b, _ = _replace_in_block(block, _to_ste)
        hessians_cpu.clear()
        total_replaced += replaced
        total_dense_b += dense_b

        block.float()
        for p in block.parameters():
            p.requires_grad_(False)

        sign_params: list[nn.Parameter] = []
        scale_params: list[nn.Parameter] = []
        ste_modules: list[STEQuantLinear] = []

        for m in block.modules():
            if isinstance(m, STEQuantLinear):
                ste_modules.append(m)
                sign_params.extend([m.u_lat, m.vt_lat])
                m.h_mult.requires_grad_(True)
                m.g_mult.requires_grad_(True)
                scale_params.extend([m.h_mult, m.g_mult])
                if m.l_mult is not None:
                    m.l_mult.requires_grad_(True)
                    scale_params.append(m.l_mult)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    scale_params.append(m.bias)
            elif "norm" in m.__class__.__name__.lower():
                for p in m.parameters(recurse=False):
                    p.requires_grad_(True)
                    scale_params.append(p)

        q_in_store = quant_inps if offload else [x.float().clone() for x in quant_inps]
        t_out_store = fp16_outs if offload else [y.float().clone() for y in fp16_outs]
        num_batches = len(q_in_store)

        def _get_batch_f32(b_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            if offload:
                return (
                    q_in_store[b_idx].to(target_device, dtype=torch.float32),
                    t_out_store[b_idx].to(target_device, dtype=torch.float32),
                )
            return q_in_store[b_idx], t_out_store[b_idx]

        # Per-channel RMS scale prevents massive-activation channels from drowning out semantic channels
        with torch.no_grad():
            ch_sq_sum = torch.zeros(
                t_out_store[0].shape[-1], device=target_device, dtype=torch.float32
            )
            n_tok = 0
            for b_i in range(num_batches):
                _, y_b = _get_batch_f32(b_i)
                y_flat = y_b.reshape(-1, y_b.shape[-1])
                ch_sq_sum += y_flat.pow(2).sum(dim=0)
                n_tok += y_flat.shape[0]
            ch_rms = (ch_sq_sum / max(n_tok, 1)).sqrt()
            ch_scale = ch_rms.clamp_min(ch_rms.median().clamp_min(1e-4) * 0.1)

        def _block_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            diff = pred - tgt
            raw_l = diff.pow(2).sum() / tgt.pow(2).sum().clamp_min(1e-6)
            norm_l = (diff / ch_scale).pow(2).mean()
            return 0.5 * raw_l + 0.5 * norm_l

        def _eval_block_err() -> float:
            raw_num, raw_den = 0.0, 0.0
            norm_num, norm_cnt = 0.0, 0
            with torch.no_grad():
                for b_i in range(num_batches):
                    x_b, y_b = _get_batch_f32(b_i)
                    pred = _run_block(block, x_b, kwargs_fp32)
                    diff = pred - y_b
                    raw_num += float(diff.pow(2).sum().item())
                    raw_den += float(y_b.pow(2).sum().item())
                    norm_num += float((diff / ch_scale).pow(2).sum().item())
                    norm_cnt += y_b.numel()
            raw_rel = raw_num / max(raw_den, 1e-8)
            norm_rel = norm_num / max(norm_cnt, 1)
            return (0.5 * raw_rel + 0.5 * norm_rel) ** 0.5

        init_err = _eval_block_err()
        best_err = init_err
        best_block_state = {k: v.detach().cpu().clone() for k, v in block.state_dict().items()}
        scale_err = init_err
        ste_err = init_err

        if block_steps > 0:
            scale_steps = max(40, block_steps // 3)
            ste_steps = max(0, block_steps - scale_steps)

            # Stage 1: Smooth scale & norm alignment (signs frozen)
            opt_scales = torch.optim.Adam(scale_params, lr=lr)
            sched_scales = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_scales, T_max=scale_steps, eta_min=lr * 0.1
            )
            with torch.enable_grad():
                for step in range(scale_steps):
                    b_idx = step % num_batches
                    x_b, y_b = _get_batch_f32(b_idx)
                    opt_scales.zero_grad(set_to_none=True)
                    pred = _run_block(block, x_b, kwargs_fp32)
                    loss = _block_loss(pred, y_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(scale_params, 1.0)
                    opt_scales.step()
                    sched_scales.step()

                    if (step + 1) % 10 == 0 or (step + 1) == scale_steps:
                        cur = _eval_block_err()
                        if cur < best_err:
                            best_err = cur
                            best_block_state = {
                                k: v.detach().cpu().clone() for k, v in block.state_dict().items()
                            }

            block.load_state_dict({k: v.to(target_device) for k, v in best_block_state.items()})
            scale_err = best_err
            del opt_scales, sched_scales

            # Stage 2: Surgical warmed-up STE sign + scale refinement
            if ste_steps > 0:
                for p in sign_params:
                    p.requires_grad_(True)
                opt_joint = torch.optim.Adam(
                    [
                        {"params": sign_params, "lr": lr * 0.25},
                        {"params": scale_params, "lr": lr * 0.30},
                    ]
                )
                ste_warmup = min(10, max(1, ste_steps // 8))

                def _ste_lr(s_idx: int) -> float:
                    if s_idx < ste_warmup:
                        return float(s_idx + 1) / float(ste_warmup)
                    prog = float(s_idx - ste_warmup) / float(max(1, ste_steps - ste_warmup))
                    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

                sched_joint = torch.optim.lr_scheduler.LambdaLR(opt_joint, _ste_lr)

                with torch.enable_grad():
                    for step in range(ste_steps):
                        b_idx = step % num_batches
                        x_b, y_b = _get_batch_f32(b_idx)
                        opt_joint.zero_grad(set_to_none=True)
                        pred = _run_block(block, x_b, kwargs_fp32)
                        loss = _block_loss(pred, y_b)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(scale_params, 1.0)
                        opt_joint.step()
                        sched_joint.step()

                        with torch.no_grad():
                            for m in ste_modules:
                                m.u_lat.clamp_(-1.0, 1.0)
                                m.vt_lat.clamp_(-1.0, 1.0)

                        if (step + 1) % 15 == 0 or (step + 1) == ste_steps:
                            cur = _eval_block_err()
                            if cur < best_err:
                                best_err = cur
                                best_block_state = {
                                    k: v.detach().cpu().clone()
                                    for k, v in block.state_dict().items()
                                }

                del opt_joint, sched_joint

            ste_err = best_err

        # Restore best state, pack into int32 FactorizedBinaryLinear, restore FP16 norms
        block.load_state_dict({k: v.to(target_device) for k, v in best_block_state.items()})

        def _to_packed(_full_name: str, mod: nn.Module):
            if isinstance(mod, STEQuantLinear):
                packed = mod.to_packed()
                return packed, 0, packed.weight_bytes()
            return None, 0, 0

        _, _, packed_b = _replace_in_block(block, _to_packed)
        total_packed_b += packed_b

        for m in block.modules():
            if not isinstance(m, FactorizedBinaryLinear):
                for p in m.parameters(recurse=False):
                    p.data = p.data.to(torch.float16)
                    p.requires_grad_(False)

        with torch.no_grad():
            new_quant_inps = []
            raw_num, raw_den = 0.0, 0.0
            norm_num, norm_cnt = 0.0, 0
            for q_in, f_out in zip(quant_inps, fp16_outs):
                q_out = _run_block(block, q_in.to(target_device), kwargs_fp16).detach()
                f_dev = f_out.to(target_device)
                diff = q_out.float() - f_dev.float()
                raw_num += float(diff.pow(2).sum().item())
                raw_den += float(f_dev.float().pow(2).sum().item())
                norm_num += float((diff / ch_scale).pow(2).sum().item())
                norm_cnt += f_dev.numel()
                new_quant_inps.append(q_out.cpu() if offload else q_out)
            packed_err = (
                0.5 * (raw_num / max(raw_den, 1e-8)) + 0.5 * (norm_num / max(norm_cnt, 1))
            ) ** 0.5

        block_errors.append(packed_err)
        fp16_inps = fp16_outs
        quant_inps = new_quant_inps

        if offload:
            block.to("cpu")

        del q_in_store, t_out_store, best_block_state, ste_modules, sign_params, scale_params
        if offload:
            _release_host_mem()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

        print(
            f"  Block {idx + 1:02d}/{len(layers)} | "
            f"Ch-RelErr: init {init_err * 100:5.1f}% -> scales {scale_err * 100:5.1f}% "
            f"-> ste {ste_err * 100:5.1f}% -> packed {packed_err * 100:5.1f}% "
            f"({time.perf_counter() - t_blk:.1f}s)"
        )

    del quant_inps, kwargs_fp16, kwargs_fp32
    _release_host_mem()

    # Move the now-compressed model onto target_device for teacher head pass, KL, & inference
    if offload:
        model.to(target_device)
        _release_host_mem()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    if offload and distill_steps > 0:
        print(
            f"Computing FP16 teacher top-64 logits + LSE from final hidden states "
            f"across {token_chunks.shape[0]} sequences..."
        )
        teacher_vals, teacher_ids, teacher_lse = _compute_teacher_logits_from_hidden(
            model, fp16_inps, device=target_device, top_k=64
        )

    del fp16_inps
    _release_host_mem()

    # 4. End-to-End Exact T=1.0 Top-64 + Tail KL Distillation on packed scales & norms
    if (
        distill_steps > 0
        and teacher_vals is not None
        and teacher_ids is not None
        and teacher_lse is not None
    ):
        kl_bs = 1 if offload else 2
        kl_acc = 4 if offload else 2
        print(
            f"\nRunning end-to-end exact T=1.0 KL scale distillation "
            f"({distill_steps} steps, bs={kl_bs}x{kl_acc})..."
        )
        l_start, l_end = distill_packed_scales_kl(
            model,
            token_chunks,
            teacher_vals,
            teacher_ids,
            teacher_lse,
            steps=distill_steps,
            batch_size=kl_bs,
            grad_accum=kl_acc,
        )
        print(f"KL Distillation complete | exact KL: {l_start:.3f} -> {l_end:.3f}")

    return total_replaced, total_dense_b, total_packed_b, block_errors


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    tokenizer,
    text: str,
    seq_len: int = 512,
    max_tokens: int = 8192,
    offload: bool = False,
    device: str | torch.device | None = None,
) -> float:
    """
    Compute sliding-chunk WikiText-2 perplexity cleanly inside 4 GB VRAM.
    When offload=True, streams blocks one at a time onto `device` so 1.5B–3B+ FP16 baselines
    can be evaluated without moving the full model onto GPU.
    """
    target_device = (
        torch.device(device)
        if device is not None
        else (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if offload
            else next(model.parameters()).device
        )
    )

    ids = tokenizer(
        text[: max_tokens * 8], return_tensors="pt", add_special_tokens=False
    )["input_ids"][0, :max_tokens]

    chunks = [
        ids[start : start + seq_len].unsqueeze(0)
        for start in range(0, ids.numel() - 1, seq_len)
        if (ids[start : start + seq_len].numel() >= 2)
    ]

    if not offload:
        nlls = []
        total_tokens = 0
        for chunk in chunks:
            chunk = chunk.to(target_device)
            out = model(input_ids=chunk, labels=chunk, use_cache=False)
            n_pred = chunk.shape[1] - 1
            nlls.append(out.loss.float() * n_pred)
            total_tokens += n_pred
        return float(torch.exp(torch.stack(nlls).sum() / max(total_tokens, 1)).item())

    # Streaming block-by-block evaluation for FP16 models larger than VRAM
    h_chunks, kw_list = _capture_layer0_inputs(
        model, chunks, target_device, offload=True, per_batch_kwargs=True
    )
    for block in model.model.layers:
        block.to(target_device)
        next_h = []
        for x_cpu, kw_cpu in zip(h_chunks, kw_list):
            kw_dev = _move_to_device(kw_cpu, target_device)
            next_h.append(_run_block(block, x_cpu.to(target_device), kw_dev).detach().cpu())
        h_chunks = next_h
        block.to("cpu")
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    norm = getattr(model.model, "norm", None)
    lm_head = (
        model.get_output_embeddings()
        if hasattr(model, "get_output_embeddings")
        else model.lm_head
    )
    if norm is not None:
        norm.to(target_device)
    lm_head.to(target_device)

    nlls = []
    total_tokens = 0
    try:
        for chunk, x_cpu in zip(chunks, h_chunks):
            h = x_cpu.to(target_device)
            if norm is not None:
                h = norm(h)
            logits = lm_head(h).float()
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            shift_labels = chunk[:, 1:].reshape(-1).to(target_device)
            loss = F.cross_entropy(shift_logits, shift_labels)
            n_pred = chunk.shape[1] - 1
            nlls.append(loss * n_pred)
            total_tokens += n_pred
            del h, logits, shift_logits
    finally:
        if norm is not None:
            norm.to("cpu")
        lm_head.to("cpu")
        del h_chunks, kw_list
        _release_host_mem()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    return float(torch.exp(torch.stack(nlls).sum() / max(total_tokens, 1)).item())