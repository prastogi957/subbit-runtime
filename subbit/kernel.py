from __future__ import annotations

import torch

from subbit.format import unpack_binary_matrix

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16}, num_warps=2),
            triton.Config({"BLOCK_M": 32}, num_warps=4),
            triton.Config({"BLOCK_M": 64}, num_warps=4),
            triton.Config({"BLOCK_M": 128}, num_warps=4),
        ],
        key=["M", "K_words"],
    )
    @triton.jit
    def _binary_gemv_kernel(
        X_ptr,
        InScale_ptr,
        W_ptr,
        OutScale_ptr,
        Y_ptr,
        M,
        K_words,
        stride_wk,
        stride_wm,
        HAS_IN_SCALE: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        offs_b = tl.arange(0, 32)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for w_idx in range(0, K_words):
            k_offs = w_idx * 32 + offs_b
            x_val = tl.load(X_ptr + k_offs).to(tl.float32)
            if HAS_IN_SCALE:
                x_val = x_val * tl.load(InScale_ptr + k_offs).to(tl.float32)

            packed = tl.load(
                W_ptr + w_idx * stride_wk + offs_m * stride_wm,
                mask=m_mask,
                other=0,
            )
            bits = (packed[:, None] >> offs_b[None, :]) & 1
            signs = bits.to(tl.float32) * 2.0 - 1.0
            acc += tl.sum(signs * x_val[None, :], axis=1)

        if HAS_OUT_SCALE:
            out_s = tl.load(OutScale_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc * out_s

        tl.store(Y_ptr + offs_m, acc.to(tl.float16), mask=m_mask)


def binary_gemv_reference(
    x: torch.Tensor,
    w_packed_t: torch.Tensor,
    out_scale: torch.Tensor | None = None,
    in_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch fallback used for CPU execution, multi-token prefill, and unit tests."""
    w = unpack_binary_matrix(w_packed_t, dtype=torch.float32)  # (M, K)
    x_f = x.float()
    if in_scale is not None:
        x_f = x_f * in_scale.float()
    y = torch.matmul(x_f, w.t())
    if out_scale is not None:
        y = y * out_scale.float()
    return y.to(x.dtype)


def binary_gemv(
    x: torch.Tensor,
    w_packed_t: torch.Tensor,
    out_scale: torch.Tensor | None = None,
    in_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Dispatch single-vector CUDA decode to the fused Triton kernel;
    fall back cleanly to PyTorch for multi-token prefill or CPU tensors.
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])

    if TRITON_AVAILABLE and x.is_cuda and x_2d.shape[0] == 1:
        x_1d = x_2d.squeeze(0).contiguous()
        k_words, m = w_packed_t.shape
        y = torch.empty((m,), device=x.device, dtype=torch.float16)
        has_in = in_scale is not None
        has_out = out_scale is not None
        grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)
        _binary_gemv_kernel[grid](
            x_1d,
            in_scale if has_in else x_1d,
            w_packed_t,
            out_scale if has_out else y,
            y,
            m,
            k_words,
            w_packed_t.stride(0),
            w_packed_t.stride(1),
            HAS_IN_SCALE=has_in,
            HAS_OUT_SCALE=has_out,
        )
        return y.to(x.dtype).reshape(*orig_shape[:-1], m)

    return binary_gemv_reference(x, w_packed_t, out_scale=out_scale, in_scale=in_scale)