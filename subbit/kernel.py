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


_SM_COUNT_CACHE: dict[int, int] = {}
_SPLITK_WORKSPACE: dict[int, torch.Tensor] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _get_splitk_buffer(device: torch.device, split_k: int, m: int) -> torch.Tensor:
    """Reusable FP32 partial-sum scratchpad (avoids per-call cudaMalloc and supports CUDA Graphs)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    needed = split_k * m
    buf = _SPLITK_WORKSPACE.get(idx)
    if buf is None or buf.numel() < needed:
        buf = torch.empty((needed,), device=device, dtype=torch.float32)
        _SPLITK_WORKSPACE[idx] = buf
    return buf[:needed].view(split_k, m)


def select_split_k(m: int, k_words: int, device: torch.device) -> int:
    """Choose a power-of-2 Split-K factor when output tiles alone underutilize GPU SMs."""
    if k_words < 32:
        return 1
    num_sms = _get_sm_count(device)
    est_blocks_m = max(1, (m + 31) // 32)
    target_blocks = num_sms * 2
    if est_blocks_m >= target_blocks:
        return 1

    split_k = 1
    while split_k < 8 and est_blocks_m * split_k < target_blocks and (k_words // (split_k * 2)) >= 16:
        split_k *= 2
    return split_k


if TRITON_AVAILABLE:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_M": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=8, num_stages=2),
        ],
        key=["M", "K_words"],
    )
    @triton.jit
    def _binary_gemv_kernel(
        X_ptr,
        InScale_ptr,
        W_ptr,
        OutScale_ptr,
        Bias_ptr,
        Y_ptr,
        M,
        K_words,
        stride_wk,
        stride_wm,
        HAS_IN_SCALE: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        offs_b = tl.arange(0, 32)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        x_sum = tl.zeros((1,), dtype=tl.float32)

        for w_idx in range(0, K_words):
            k_offs = w_idx * 32 + offs_b
            x_val = tl.load(X_ptr + k_offs).to(tl.float32)
            if HAS_IN_SCALE:
                x_val = x_val * tl.load(InScale_ptr + k_offs).to(tl.float32)

            x_sum += tl.sum(x_val, axis=0)

            packed = tl.load(
                W_ptr + w_idx * stride_wk + offs_m * stride_wm,
                mask=m_mask,
                other=0,
            )
            bit_is_one = ((packed[:, None] >> offs_b[None, :]) & 1) != 0
            acc += tl.sum(tl.where(bit_is_one, x_val[None, :], 0.0), axis=1)

        acc = acc * 2.0 - x_sum

        if HAS_OUT_SCALE:
            out_s = tl.load(OutScale_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc * out_s
        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc + b

        tl.store(Y_ptr + offs_m, acc.to(tl.float16), mask=m_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_M": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=4, num_stages=2),
        ],
        key=["M", "K_words", "SPLIT_K"],
    )
    @triton.jit
    def _binary_gemv_splitk_kernel(
        X_ptr,
        InScale_ptr,
        W_ptr,
        Partial_ptr,
        M,
        K_words,
        stride_wk,
        stride_wm,
        stride_pm,
        SPLIT_K: tl.constexpr,
        HAS_IN_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        offs_b = tl.arange(0, 32)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        x_sum = tl.zeros((1,), dtype=tl.float32)

        for w_idx in range(pid_k, K_words, SPLIT_K):
            k_offs = w_idx * 32 + offs_b
            x_val = tl.load(X_ptr + k_offs).to(tl.float32)
            if HAS_IN_SCALE:
                x_val = x_val * tl.load(InScale_ptr + k_offs).to(tl.float32)

            x_sum += tl.sum(x_val, axis=0)

            packed = tl.load(
                W_ptr + w_idx * stride_wk + offs_m * stride_wm,
                mask=m_mask,
                other=0,
            )
            bit_is_one = ((packed[:, None] >> offs_b[None, :]) & 1) != 0
            acc += tl.sum(tl.where(bit_is_one, x_val[None, :], 0.0), axis=1)

        partial = acc * 2.0 - x_sum
        tl.store(Partial_ptr + pid_k * stride_pm + offs_m, partial, mask=m_mask)

    @triton.jit
    def _splitk_reduce_epilogue_kernel(
        Partial_ptr,
        OutScale_ptr,
        Bias_ptr,
        Y_ptr,
        M,
        stride_pm,
        SPLIT_K: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k in tl.static_range(SPLIT_K):
            acc += tl.load(Partial_ptr + k * stride_pm + offs_m, mask=m_mask, other=0.0)

        if HAS_OUT_SCALE:
            out_s = tl.load(OutScale_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc * out_s
        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            acc = acc + b

        tl.store(Y_ptr + offs_m, acc.to(tl.float16), mask=m_mask)


def binary_gemv_reference(
    x: torch.Tensor,
    w_packed_t: torch.Tensor,
    out_scale: torch.Tensor | None = None,
    in_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch fallback used for CPU execution, multi-token prefill, and unit tests."""
    w = unpack_binary_matrix(w_packed_t, dtype=torch.float32)  # (M, K)
    x_f = x.float()
    if in_scale is not None:
        x_f = x_f * in_scale.float()
    y = torch.matmul(x_f, w.t())
    if out_scale is not None:
        y = y * out_scale.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


def binary_gemv(
    x: torch.Tensor,
    w_packed_t: torch.Tensor,
    out_scale: torch.Tensor | None = None,
    in_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    split_k: int | None = None,
) -> torch.Tensor:
    """
    Dispatch single-vector CUDA decode to the fused Triton kernel (with optional Split-K);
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
        has_bias = bias is not None

        in_s = in_scale.contiguous() if has_in else x_1d
        out_s = out_scale.contiguous() if has_out else y
        b_ptr = bias.contiguous() if has_bias else y

        eff_split_k = select_split_k(m, k_words, x.device) if split_k is None else int(split_k)
        eff_split_k = max(1, min(eff_split_k, k_words))

        if eff_split_k == 1:
            grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)
            _binary_gemv_kernel[grid](
                x_1d,
                in_s,
                w_packed_t,
                out_s,
                b_ptr,
                y,
                m,
                k_words,
                w_packed_t.stride(0),
                w_packed_t.stride(1),
                HAS_IN_SCALE=has_in,
                HAS_OUT_SCALE=has_out,
                HAS_BIAS=has_bias,
            )
        else:
            partial = _get_splitk_buffer(x.device, eff_split_k, m)
            grid_sk = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), eff_split_k)
            _binary_gemv_splitk_kernel[grid_sk](
                x_1d,
                in_s,
                w_packed_t,
                partial,
                m,
                k_words,
                w_packed_t.stride(0),
                w_packed_t.stride(1),
                partial.stride(0),
                SPLIT_K=eff_split_k,
                HAS_IN_SCALE=has_in,
            )
            reduce_block = 128
            _splitk_reduce_epilogue_kernel[(triton.cdiv(m, reduce_block),)](
                partial,
                out_s,
                b_ptr,
                y,
                m,
                partial.stride(0),
                SPLIT_K=eff_split_k,
                HAS_OUT_SCALE=has_out,
                HAS_BIAS=has_bias,
                BLOCK_M=reduce_block,
                num_warps=4,
            )

        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y.reshape(*orig_shape[:-1], m)

    return binary_gemv_reference(x, w_packed_t, out_scale=out_scale, in_scale=in_scale, bias=bias)