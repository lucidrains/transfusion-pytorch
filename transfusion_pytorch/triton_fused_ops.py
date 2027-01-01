from __future__ import annotations

"""
Fused Triton (CUDA / XPU) Transformer kernels for Transfusion:
  - `triton_slot_adanorm_pre` / `triton_slot_adanorm_post`: slot-indexed LayerNorm + FiLM / gating
    with native autocast mixed-dtype support and chunked-CSR backward.
  - `triton_qk_rmsnorm_rope` / `triton_rope_qk`: fused QK-RMSNorm + RoPE + `(B, N, H, Dh) -> (B, H, N, Dh)` transpose.
  - `triton_attention_residual`: 1-launch fused forward & backward for `H == 1, K <= 8, D <= 1024`
    (with generalized 8-tile path for multi-head `H > 1`, `K > 8`, or `D > 1024`).
  - `triton_swiglu` / `triton_swiglu_ffn`: fused SwiGLU activation (+ optional up-projection bias) & FeedForward fwd & bwd.
"""

import math
import torch
import torch.nn.functional as F
from torch import Tensor

from torch_einops_utils.shape import exists, default, divisible_by

from .mps_fused_ops import (
    ceil_div,
    env_enabled,
    pad8,
    iter_tiles,
    attn_res_weight_ok,
    unpack_attn_res_inputs,
    empty_attn_res_grads
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_REDUCE_CHUNK = 128
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# capability checks

def _is_triton_device(device: torch.device) -> bool:
    return device.type in ('cuda', 'xpu')

def _triton_dtype_ok(dtype: torch.dtype, device: torch.device) -> bool:
    if dtype not in _SUPPORTED_DTYPES:
        return False
    return torch.cuda.is_bf16_supported() if (dtype == torch.bfloat16 and device.type == 'cuda') else True

def can_use_triton_slot_adanorm(x: Tensor, mod_table: Tensor) -> bool:
    return (
        HAS_TRITON
        and _is_triton_device(x.device)
        and env_enabled('TRANSFUSION_USE_FUSED_ADANORM')
        and 0 < x.shape[-1] <= 4096
        and _triton_dtype_ok(x.dtype, x.device)
        and _triton_dtype_ok(mod_table.dtype, x.device)
    )

def can_use_triton_qk_rope(t: Tensor, dim_head: int, dtype: torch.dtype | None = None) -> bool:
    return (
        HAS_TRITON
        and _is_triton_device(t.device)
        and env_enabled('TRANSFUSION_USE_FUSED_QK_ROPE')
        and _triton_dtype_ok(default(dtype, t.dtype), t.device)
        and 2 <= dim_head <= 256
        and divisible_by(dim_head, 2)
    )

def can_use_triton_attn_res(hiddens: list[Tensor], weight: Tensor) -> bool:
    if not HAS_TRITON or not hiddens or not env_enabled('TRANSFUSION_USE_FUSED_ATTN_RES'):
        return False
    h0 = hiddens[0]
    dim = h0.shape[-1]
    return (
        _is_triton_device(h0.device)
        and weight.device == h0.device
        and _triton_dtype_ok(h0.dtype, h0.device)
        and weight.dtype == h0.dtype
        and 0 < dim <= 4096
        and attn_res_weight_ok(weight, dim)
        and all(h.device == h0.device and h.dtype == h0.dtype for h in hiddens[1:])
    )

def can_use_triton_swiglu(x: Tensor, bias: Tensor | None = None) -> bool:
    return (
        HAS_TRITON
        and _is_triton_device(x.device)
        and env_enabled('TRANSFUSION_USE_FUSED_SWIGLU')
        and _triton_dtype_ok(x.dtype, x.device)
        and x.ndim >= 2
        and x.shape[-1] > 0
        and divisible_by(x.shape[-1], 2)
        and (not exists(bias) or (bias.device == x.device and bias.ndim == 1 and bias.shape[0] == x.shape[-1]))
    )

if HAS_TRITON:

    # inline triton helpers

    @triton.jit
    def _load_slot_scale(slot_idx_ptr, n, film_mod_ptr, gamma_ptr, offs_d, mask, D):
        s = tl.load(slot_idx_ptr + n)
        is_mod, is_txt = s > 0, s == 0
        m_row = tl.maximum(s - 1, 0) * (2 * D)
        g_txt = tl.load(gamma_ptr + offs_d, mask = mask & is_txt, other = 0.0).to(tl.float32)
        g_mod = tl.load(film_mod_ptr + m_row + offs_d, mask = mask & is_mod, other = 0.0).to(tl.float32)
        return tl.where(is_mod, g_mod + 1.0, g_txt + 1.0), is_mod, m_row

    @triton.jit
    def _load_pair(ptr, base, d0, d1, mask):
        return (
            tl.load(ptr + base + d0, mask = mask, other = 0.0).to(tl.float32),
            tl.load(ptr + base + d1, mask = mask, other = 0.0).to(tl.float32),
        )

    @triton.jit
    def _store_pair(ptr, base, d0, d1, v0, v1, mask):
        tl.store(ptr + base + d0, v0, mask = mask)
        tl.store(ptr + base + d1, v1, mask = mask)

    @triton.jit
    def _apply_rope_pair(v0, v1, cos_ptr, sin_ptr, r_base, d0, d1, r_mask, IS_BWD: tl.constexpr):
        c0 = tl.load(cos_ptr + r_base + d0, mask = r_mask, other = 1.0)
        c1 = tl.load(cos_ptr + r_base + d1, mask = r_mask, other = 1.0)
        s0 = tl.load(sin_ptr + r_base + d0, mask = r_mask, other = 0.0)
        s1 = tl.load(sin_ptr + r_base + d1, mask = r_mask, other = 0.0)
        if IS_BWD:
            return v0 * c0 + v1 * s1, v1 * c1 - v0 * s0
        return v0 * c0 - v1 * s0, v1 * c1 + v0 * s1

    # slot adanorm kernels

    @triton.jit
    def _slot_adaln_pre_fwd_kernel(
        x_ptr, film_mod_ptr, gamma_ptr, slot_idx_ptr, out_ptr, mean_ptr, rstd_ptr,
        N, D, eps, inv_D,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0)
        if n >= N:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < D
        row = n * D + offs_d

        x = tl.load(x_ptr + row, mask = mask, other = 0.0).to(tl.float32)
        mean = tl.sum(x, axis = 0) * inv_D
        diff = tl.where(mask, x - mean, 0.0)
        rstd = 1.0 / tl.sqrt(tl.sum(diff * diff, axis = 0) * inv_D + eps)
        tl.store(mean_ptr + n, mean)
        tl.store(rstd_ptr + n, rstd)

        scale, is_mod, m_row = _load_slot_scale(slot_idx_ptr, n, film_mod_ptr, gamma_ptr, offs_d, mask, D)
        beta = tl.where(is_mod, tl.load(film_mod_ptr + m_row + D + offs_d, mask = mask & is_mod, other = 0.0).to(tl.float32), 0.0)
        tl.store(out_ptr + row, (x - mean) * rstd * scale + beta, mask = mask)

    @triton.jit
    def _slot_adaln_pre_bwd_dx_kernel(
        dy_ptr, x_ptr, film_mod_ptr, gamma_ptr, slot_idx_ptr, mean_ptr, rstd_ptr, dx_ptr,
        N, D, inv_D,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0)
        if n >= N:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < D
        row = n * D + offs_d

        x = tl.load(x_ptr + row, mask = mask, other = 0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row, mask = mask, other = 0.0).to(tl.float32)
        mean, rstd = tl.load(mean_ptr + n), tl.load(rstd_ptr + n)
        scale, _, _ = _load_slot_scale(slot_idx_ptr, n, film_mod_ptr, gamma_ptr, offs_d, mask, D)

        h = tl.where(mask, (x - mean) * rstd, 0.0)
        dys = tl.where(mask, dy * scale, 0.0)
        c1 = tl.sum(dys, axis = 0) * inv_D
        c2 = tl.sum(dys * h, axis = 0) * inv_D
        tl.store(dx_ptr + row, rstd * (dys - c1 - h * c2), mask = mask)

    @triton.jit
    def _slot_adaln_pre_bwd_dfilm_kernel(
        dy_ptr, x_ptr, mean_ptr, rstd_ptr,
        csr_tokens_ptr, chunk_starts_ptr, chunk_ends_ptr, chunk_slots_ptr,
        d_gamma_ptr, d_film_mod_ptr,
        D, num_chunks,
        BLOCK_D: tl.constexpr,
    ):
        c, d_blk = tl.program_id(0), tl.program_id(1)
        if c >= num_chunks:
            return

        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        start, end, s = tl.load(chunk_starts_ptr + c), tl.load(chunk_ends_ptr + c), tl.load(chunk_slots_ptr + c)

        acc_ds = tl.zeros((BLOCK_D,), dtype = tl.float32)
        acc_db = tl.zeros((BLOCK_D,), dtype = tl.float32)
        for i in range(start, end):
            tok = tl.load(csr_tokens_ptr + i)
            row = tok * D + offs_d
            dy_v = tl.load(dy_ptr + row, mask = mask, other = 0.0).to(tl.float32)
            x_v = tl.load(x_ptr + row, mask = mask, other = 0.0).to(tl.float32)
            acc_ds += dy_v * ((x_v - tl.load(mean_ptr + tok)) * tl.load(rstd_ptr + tok))
            acc_db += dy_v

        if s == 0:
            tl.atomic_add(d_gamma_ptr + offs_d, acc_ds, mask = mask)
        else:
            m_off = (s - 1) * (2 * D)
            tl.atomic_add(d_film_mod_ptr + m_off + offs_d, acc_ds, mask = mask)
            tl.atomic_add(d_film_mod_ptr + m_off + D + offs_d, acc_db, mask = mask)

    @triton.jit
    def _slot_adaln_post_mul_kernel(
        a_ptr, gate_logits_ptr, layerscale_ptr, slot_idx_ptr, out_ptr,
        N, D,
        BLOCK_D: tl.constexpr,
    ):
        n, d_blk = tl.program_id(0), tl.program_id(1)
        if n >= N:
            return

        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        row = n * D + offs_d

        a = tl.load(a_ptr + row, mask = mask, other = 0.0).to(tl.float32)
        s = tl.load(slot_idx_ptr + n)
        is_mod, is_txt = s > 0, s == 0
        m_row = tl.maximum(s - 1, 0) * D

        ls = tl.load(layerscale_ptr + offs_d, mask = mask & is_txt, other = 0.0).to(tl.float32)
        gl = tl.load(gate_logits_ptr + m_row + offs_d, mask = mask & is_mod, other = 0.0).to(tl.float32)
        tl.store(out_ptr + row, a * tl.where(is_mod, tl.sigmoid(gl), ls + 1.0), mask = mask)

    @triton.jit
    def _slot_adaln_post_bwd_dgate_kernel(
        dy_ptr, x_ptr, gate_logits_ptr,
        csr_tokens_ptr, chunk_starts_ptr, chunk_ends_ptr, chunk_slots_ptr,
        d_layerscale_ptr, d_gate_logits_ptr,
        D, num_chunks,
        BLOCK_D: tl.constexpr,
    ):
        c, d_blk = tl.program_id(0), tl.program_id(1)
        if c >= num_chunks:
            return

        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        start, end, s = tl.load(chunk_starts_ptr + c), tl.load(chunk_ends_ptr + c), tl.load(chunk_slots_ptr + c)

        acc = tl.zeros((BLOCK_D,), dtype = tl.float32)
        for i in range(start, end):
            row = tl.load(csr_tokens_ptr + i) * D + offs_d
            acc += tl.load(dy_ptr + row, mask = mask, other = 0.0).to(tl.float32) * tl.load(x_ptr + row, mask = mask, other = 0.0).to(tl.float32)

        if s == 0:
            tl.atomic_add(d_layerscale_ptr + offs_d, acc, mask = mask)
        else:
            m_off = (s - 1) * D + offs_d
            sig = tl.sigmoid(tl.load(gate_logits_ptr + m_off, mask = mask, other = 0.0).to(tl.float32))
            tl.atomic_add(d_gate_logits_ptr + m_off, acc * sig * (1.0 - sig), mask = mask)

    # qk rmsnorm + rope kernels

    @triton.jit
    def _qk_norm_rope_fwd_kernel(
        qk_ptr, qg_ptr, kg_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr, rstd_ptr,
        B, N, H, Dh, B_rot, rot_dim, eps, inv_dh,
        USE_NORM: tl.constexpr, USE_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        b, nt, hk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        is_k = hk >= H
        is_k_i, h = tl.where(is_k, 1, 0), tl.where(is_k, hk - H, hk)

        offs_n = nt * BLOCK_N + tl.arange(0, BLOCK_N)
        d0 = 2 * tl.arange(0, BLOCK_P)
        d1 = d0 + 1
        mask_n, mask_p = offs_n < N, d1 < Dh
        mask = mask_n[:, None] & mask_p[None, :]

        in_base = (((b * N + offs_n) * 2 + is_k_i) * H + h)[:, None] * Dh
        x0, x1 = _load_pair(qk_ptr, in_base, d0[None, :], d1[None, :], mask)

        if USE_NORM:
            rstd = 1.0 / tl.sqrt(tl.sum(x0 * x0 + x1 * x1, axis = 1) * inv_dh + eps)
            tl.store(rstd_ptr + ((is_k_i * B + b) * H + h) * N + offs_n, rstd, mask = mask_n)
            if is_k:
                g0, g1 = _load_pair(kg_ptr, 0, d0, d1, mask_p)
            else:
                g0, g1 = _load_pair(qg_ptr, 0, d0, d1, mask_p)
            h0, h1 = x0 * rstd[:, None] * g0[None, :], x1 * rstd[:, None] * g1[None, :]
        else:
            h0, h1 = x0, x1

        if USE_ROPE:
            r_base = (tl.where(B_rot == 1, 0, b) * N + offs_n)[:, None] * rot_dim
            o0, o1 = _apply_rope_pair(h0, h1, cos_ptr, sin_ptr, r_base, d0[None, :], d1[None, :], mask & (d1[None, :] < rot_dim), IS_BWD = False)
        else:
            o0, o1 = h0, h1

        out_base = ((b * H + h) * N + offs_n)[:, None] * Dh
        if is_k:
            _store_pair(k_out_ptr, out_base, d0[None, :], d1[None, :], o0, o1, mask)
        else:
            _store_pair(q_out_ptr, out_base, d0[None, :], d1[None, :], o0, o1, mask)

    @triton.jit
    def _qk_norm_rope_bwd_dqk_kernel(
        dq_ptr, dk_ptr, qk_ptr, qg_ptr, kg_ptr, rstd_ptr, cos_ptr, sin_ptr, dqk_ptr,
        B, N, H, Dh, B_rot, rot_dim, inv_dh,
        USE_NORM: tl.constexpr, USE_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        b, nt, hk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        is_k = hk >= H
        is_k_i, h = tl.where(is_k, 1, 0), tl.where(is_k, hk - H, hk)

        offs_n = nt * BLOCK_N + tl.arange(0, BLOCK_N)
        d0 = 2 * tl.arange(0, BLOCK_P)
        d1 = d0 + 1
        mask_n, mask_p = offs_n < N, d1 < Dh
        mask = mask_n[:, None] & mask_p[None, :]

        dy_base = ((b * H + h) * N + offs_n)[:, None] * Dh
        if is_k:
            dy0, dy1 = _load_pair(dk_ptr, dy_base, d0[None, :], d1[None, :], mask)
        else:
            dy0, dy1 = _load_pair(dq_ptr, dy_base, d0[None, :], d1[None, :], mask)

        if USE_ROPE:
            r_base = (tl.where(B_rot == 1, 0, b) * N + offs_n)[:, None] * rot_dim
            dh0, dh1 = _apply_rope_pair(dy0, dy1, cos_ptr, sin_ptr, r_base, d0[None, :], d1[None, :], mask & (d1[None, :] < rot_dim), IS_BWD = True)
        else:
            dh0, dh1 = dy0, dy1

        io_base = (((b * N + offs_n) * 2 + is_k_i) * H + h)[:, None] * Dh
        if USE_NORM:
            x0, x1 = _load_pair(qk_ptr, io_base, d0[None, :], d1[None, :], mask)
            rstd = tl.load(rstd_ptr + ((is_k_i * B + b) * H + h) * N + offs_n, mask = mask_n, other = 0.0)
            if is_k:
                g0, g1 = _load_pair(kg_ptr, 0, d0, d1, mask_p)
            else:
                g0, g1 = _load_pair(qg_ptr, 0, d0, d1, mask_p)
            u0, u1 = dh0 * g0[None, :], dh1 * g1[None, :]
            xn0, xn1 = x0 * rstd[:, None], x1 * rstd[:, None]
            c_mean = tl.sum(u0 * xn0 + u1 * xn1, axis = 1) * inv_dh
            dx0, dx1 = rstd[:, None] * (u0 - xn0 * c_mean[:, None]), rstd[:, None] * (u1 - xn1 * c_mean[:, None])
        else:
            dx0, dx1 = dh0, dh1

        _store_pair(dqk_ptr, io_base, d0[None, :], d1[None, :], dx0, dx1, mask)

    @triton.jit
    def _qk_norm_rope_bwd_dgamma_chunk_kernel(
        dq_ptr, dk_ptr, qk_ptr, rstd_ptr, cos_ptr, sin_ptr, partial_ptr,
        B, N, H, Dh, B_rot, rot_dim, num_chunks, chunk_size,
        USE_ROPE: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        c, hk = tl.program_id(0), tl.program_id(1)
        if c >= num_chunks:
            return

        is_k = hk >= H
        is_k_i, h = tl.where(is_k, 1, 0), tl.where(is_k, hk - H, hk)
        d0 = 2 * tl.arange(0, BLOCK_P)
        d1 = d0 + 1
        mask_p = d1 < Dh
        r_mask = mask_p & (d1 < rot_dim)

        start = c * chunk_size
        end = tl.minimum(B * N, start + chunk_size)
        acc0 = tl.zeros((BLOCK_P,), dtype = tl.float32)
        acc1 = tl.zeros((BLOCK_P,), dtype = tl.float32)

        for bn in range(start, end):
            b = bn // N
            n = bn - b * N
            dy_off = ((b * H + h) * N + n) * Dh
            in_off = ((bn * 2 + is_k_i) * H + h) * Dh
            rstd = tl.load(rstd_ptr + ((is_k_i * B + b) * H + h) * N + n)

            if is_k:
                dy0, dy1 = _load_pair(dk_ptr, dy_off, d0, d1, mask_p)
            else:
                dy0, dy1 = _load_pair(dq_ptr, dy_off, d0, d1, mask_p)
            if USE_ROPE:
                r_off = (tl.where(B_rot == 1, 0, b) * N + n) * rot_dim
                dh0, dh1 = _apply_rope_pair(dy0, dy1, cos_ptr, sin_ptr, r_off, d0, d1, r_mask, IS_BWD = True)
            else:
                dh0, dh1 = dy0, dy1

            x0, x1 = _load_pair(qk_ptr, in_off, d0, d1, mask_p)
            acc0 += dh0 * (x0 * rstd)
            acc1 += dh1 * (x1 * rstd)

        _store_pair(partial_ptr, (hk * num_chunks + c) * Dh, d0, d1, acc0, acc1, mask_p)

    @triton.jit
    def _rope_qk_bhnd_kernel(
        q_in_ptr, k_in_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr,
        B, H, N, Dh, B_rot, rot_dim,
        IS_BWD: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        b, nt, hk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        is_k = hk >= H
        h = tl.where(is_k, hk - H, hk)

        offs_n = nt * BLOCK_N + tl.arange(0, BLOCK_N)
        d0 = 2 * tl.arange(0, BLOCK_P)
        d1 = d0 + 1
        mask = (offs_n < N)[:, None] & (d1 < Dh)[None, :]
        base = ((b * H + h) * N + offs_n)[:, None] * Dh

        if is_k:
            v0, v1 = _load_pair(k_in_ptr, base, d0[None, :], d1[None, :], mask)
        else:
            v0, v1 = _load_pair(q_in_ptr, base, d0[None, :], d1[None, :], mask)
        r_base = (tl.where(B_rot == 1, 0, b) * N + offs_n)[:, None] * rot_dim
        o0, o1 = _apply_rope_pair(v0, v1, cos_ptr, sin_ptr, r_base, d0[None, :], d1[None, :], mask & (d1[None, :] < rot_dim), IS_BWD = IS_BWD)

        if is_k:
            _store_pair(k_out_ptr, base, d0[None, :], d1[None, :], o0, o1, mask)
        else:
            _store_pair(q_out_ptr, base, d0[None, :], d1[None, :], o0, o1, mask)

    # attention residual kernels (1-launch fast path for K <= 8, D <= 1024; 8-tile fallback otherwise)

    @triton.jit
    def _attn_res_fwd_fused_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        inv_ptr, w_ptr, out_ptr, dots_ptr, attn_ptr,
        M, D,
        K: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        if m >= M:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask, row = offs_d < D, m * D + offs_d
        offs_k = tl.arange(0, 8)
        mask_k, mk_vec = offs_k < K, m * K + offs_k

        w = tl.load(w_ptr + offs_d, mask = mask, other = 0.0).to(tl.float32)
        inv_v = tl.load(inv_ptr + mk_vec, mask = mask_k, other = 0.0)
        ptrs = (h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr)

        dots_v = tl.zeros((8,), dtype = tl.float32)
        for j in tl.static_range(K):
            h = tl.load(ptrs[j] + row, mask = mask, other = 0.0).to(tl.float32)
            dots_v = tl.where(offs_k == j, tl.sum(h * w, axis = 0), dots_v)

        tl.store(dots_ptr + mk_vec, dots_v, mask = mask_k)
        sims_v = tl.where(mask_k, dots_v * inv_v, -1e38)
        exps_v = tl.where(mask_k, tl.exp(sims_v - tl.max(sims_v, axis = 0)), 0.0)
        attn_v = exps_v / tl.sum(exps_v, axis = 0)
        tl.store(attn_ptr + mk_vec, attn_v, mask = mask_k)

        out = tl.zeros((BLOCK_D,), dtype = tl.float32)
        for j in tl.static_range(K):
            a = tl.sum(tl.where(offs_k == j, attn_v, 0.0), axis = 0)
            out += a * tl.load(ptrs[j] + row, mask = mask, other = 0.0).to(tl.float32)
        tl.store(out_ptr + row, out, mask = mask)

    @triton.jit
    def _attn_res_bwd_fused_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr, dh6_ptr, dh7_ptr,
        dy_ptr, w_ptr, inv_ptr, dots_ptr, attn_ptr, coeff_ptr, dinv_rows_ptr,
        M, D,
        K: tl.constexpr, WRITE_DH: tl.constexpr, WRITE_DINV: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        if m >= M:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask, row = offs_d < D, m * D + offs_d
        offs_k = tl.arange(0, 8)
        mask_k, mk_vec = offs_k < K, m * K + offs_k

        dy = tl.load(dy_ptr + row, mask = mask, other = 0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_d, mask = mask, other = 0.0).to(tl.float32)
        attn_v = tl.load(attn_ptr + mk_vec, mask = mask_k, other = 0.0)
        inv_v = tl.load(inv_ptr + mk_vec, mask = mask_k, other = 0.0)
        dots_v = tl.load(dots_ptr + mk_vec, mask = mask_k, other = 0.0)

        h_ptrs = (h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr)
        dh_ptrs = (dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr, dh6_ptr, dh7_ptr)

        da_v = tl.zeros((8,), dtype = tl.float32)
        for j in tl.static_range(K):
            h = tl.load(h_ptrs[j] + row, mask = mask, other = 0.0).to(tl.float32)
            da_v = tl.where(offs_k == j, tl.sum(dy * h, axis = 0), da_v)

        dz_v = attn_v * (da_v - tl.sum(attn_v * da_v, axis = 0))
        coeff_v = dz_v * inv_v
        tl.store(coeff_ptr + mk_vec, coeff_v, mask = mask_k)

        if WRITE_DINV:
            tl.store(dinv_rows_ptr + offs_k * M + m, dz_v * dots_v, mask = mask_k)

        if WRITE_DH:
            for j in tl.static_range(K):
                a = tl.sum(tl.where(offs_k == j, attn_v, 0.0), axis = 0)
                c = tl.sum(tl.where(offs_k == j, coeff_v, 0.0), axis = 0)
                tl.store(dh_ptrs[j] + row, a * dy + c * w, mask = mask)

    @triton.jit
    def _attn_res_tile_dots_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        vec_ptr, inv_ptr, dots_ptr, sims_ptr,
        M, D, H, head_dim, K, k0,
        C: tl.constexpr, COMPUTE_SIMS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m, r = tl.program_id(0), tl.program_id(1)
        if m >= M or r >= H:
            return
        d_len = D if COMPUTE_SIMS else head_dim
        d_start = 0 if COMPUTE_SIMS else r * head_dim
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < d_len
        h_row = m * D + d_start + offs_d
        v_off = (r * D + offs_d) if COMPUTE_SIMS else h_row
        v = tl.load(vec_ptr + v_off, mask = mask, other = 0.0).to(tl.float32)

        ptrs = (h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr)
        mr_base, mk_base = (m * H + r) * K + k0, m * K + k0
        for j in tl.static_range(C):
            val = tl.sum(tl.load(ptrs[j] + h_row, mask = mask, other = 0.0).to(tl.float32) * v, axis = 0)
            tl.store(dots_ptr + mr_base + j, val)
            if COMPUTE_SIMS:
                tl.store(sims_ptr + mr_base + j, val * tl.load(inv_ptr + mk_base + j))

    @triton.jit
    def _attn_res_tile_mix_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        attn_ptr, out_ptr,
        M, D, H, head_dim, K, k0,
        C: tl.constexpr, ACCUM: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m, d_blk = tl.program_id(0), tl.program_id(1)
        if m >= M:
            return
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask, row = offs_d < D, m * D + offs_d
        a_base = (m * H + (offs_d // head_dim)) * K + k0
        acc = tl.load(out_ptr + row, mask = mask, other = 0.0).to(tl.float32) if ACCUM else tl.zeros((BLOCK_D,), dtype = tl.float32)

        ptrs = (h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr)
        for j in tl.static_range(C):
            a = tl.load(attn_ptr + a_base + j, mask = mask, other = 0.0)
            acc += a * tl.load(ptrs[j] + row, mask = mask, other = 0.0).to(tl.float32)
        tl.store(out_ptr + row, acc, mask = mask)

    @triton.jit
    def _attn_res_tile_bwd_dh_kernel(
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr, dh6_ptr, dh7_ptr,
        dy_ptr, w_ptr, attn_ptr, coeff_ptr,
        M, D, H, head_dim, K, k0,
        C: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m, d_blk = tl.program_id(0), tl.program_id(1)
        if m >= M:
            return
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask, row = offs_d < D, m * D + offs_d
        a_base = (m * H + (offs_d // head_dim)) * K + k0
        dy = tl.load(dy_ptr + row, mask = mask, other = 0.0).to(tl.float32)

        ptrs = (dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr, dh6_ptr, dh7_ptr)
        for j in tl.static_range(C):
            a = tl.load(attn_ptr + a_base + j, mask = mask, other = 0.0)
            w_term = tl.zeros((BLOCK_D,), dtype = tl.float32)
            for r in range(H):
                c_r = tl.load(coeff_ptr + (m * H + r) * K + k0 + j)
                w_r = tl.load(w_ptr + r * D + offs_d, mask = mask, other = 0.0).to(tl.float32)
                w_term += c_r * w_r
            tl.store(ptrs[j] + row, a * dy + w_term, mask = mask)

    @triton.jit
    def _attn_res_bwd_dw_chunk_kernel(
        h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr,
        coeff_ptr, partial_ptr,
        M, D, H, K, k0, num_chunks, chunk_size,
        C: tl.constexpr, ACCUM: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        ch, d_blk, r = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        if ch >= num_chunks or r >= H:
            return
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask, p_off = offs_d < D, (ch * H + r) * D + offs_d
        acc = tl.load(partial_ptr + p_off, mask = mask, other = 0.0) if ACCUM else tl.zeros((BLOCK_D,), dtype = tl.float32)

        start = ch * chunk_size
        end = tl.minimum(M, start + chunk_size)
        ptrs = (h0_ptr, h1_ptr, h2_ptr, h3_ptr, h4_ptr, h5_ptr, h6_ptr, h7_ptr)
        for m in range(start, end):
            row, c_base = m * D + offs_d, (m * H + r) * K + k0
            for j in tl.static_range(C):
                acc += tl.load(coeff_ptr + c_base + j) * tl.load(ptrs[j] + row, mask = mask, other = 0.0).to(tl.float32)
        tl.store(partial_ptr + p_off, acc, mask = mask)

# autograd wrappers

class _TritonSlotAdaLNPreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, film_mod: Tensor, gamma: Tensor, csr, eps: float) -> Tensor:
        orig_shape, dim = x.shape, x.shape[-1]
        x_2d = x.reshape(-1, dim).contiguous()
        n_tok = x_2d.shape[0]
        film_c, gamma_c = film_mod.contiguous(), gamma.contiguous()
        out_2d = torch.empty((n_tok, dim), device = x.device, dtype = torch.promote_types(x.dtype, film_mod.dtype))

        if n_tok == 0:
            empty_f = torch.empty((0,), device = x.device, dtype = torch.float32)
            ctx.save_for_backward(x_2d, film_c, gamma_c, empty_f, empty_f)
            ctx.meta = (csr, orig_shape, 64)
            return out_2d.view(orig_shape)

        mean = torch.empty((n_tok,), device = x.device, dtype = torch.float32)
        rstd = torch.empty((n_tok,), device = x.device, dtype = torch.float32)
        block_d = triton.next_power_of_2(dim)

        _slot_adaln_pre_fwd_kernel[(n_tok,)](
            x_2d, film_c, gamma_c, csr.slot_idx_i32, out_2d, mean, rstd,
            n_tok, dim, float(eps), 1.0 / dim, BLOCK_D = block_d,
        )

        ctx.save_for_backward(x_2d, film_c, gamma_c, mean, rstd)
        ctx.meta = (csr, orig_shape, block_d)
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, film_c, gamma_c, mean, rstd = ctx.saved_tensors
        csr, orig_shape, block_d = ctx.meta
        dim, n_tok = orig_shape[-1], x_2d.shape[0]

        if n_tok == 0:
            return torch.empty(orig_shape, device = x_2d.device, dtype = x_2d.dtype), torch.zeros_like(film_c), torch.zeros_like(gamma_c), None, None

        dy_2d = grad_out.reshape(-1, dim).contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            _slot_adaln_pre_bwd_dx_kernel[(n_tok,)](
                dy_2d, x_2d, film_c, gamma_c, csr.slot_idx_i32, mean, rstd, dx_2d,
                n_tok, dim, 1.0 / dim, BLOCK_D = block_d,
            )
            dx = dx_2d.view(orig_shape)

        d_film = d_gamma = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            d_blk = min(256, block_d)
            d_gamma_f32 = torch.zeros(gamma_c.shape, device = x_2d.device, dtype = torch.float32)
            d_film_f32 = torch.zeros(film_c.shape, device = x_2d.device, dtype = torch.float32)
            _slot_adaln_pre_bwd_dfilm_kernel[(csr.num_chunks, ceil_div(dim, d_blk))](
                dy_2d, x_2d, mean, rstd,
                csr.csr_tokens, csr.chunk_starts, csr.chunk_ends, csr.chunk_slots,
                d_gamma_f32, d_film_f32, dim, csr.num_chunks, BLOCK_D = d_blk,
            )
            d_film = d_film_f32.to(film_c.dtype) if ctx.needs_input_grad[1] else None
            d_gamma = d_gamma_f32.to(gamma_c.dtype) if ctx.needs_input_grad[2] else None

        return dx, d_film, d_gamma, None, None

class _TritonSlotAdaLNPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, gate_logits: Tensor, layerscale: Tensor, csr) -> Tensor:
        orig_shape, dim = x.shape, x.shape[-1]
        x_2d = x.reshape(-1, dim).contiguous()
        n_tok = x_2d.shape[0]
        gl_c, ls_c = gate_logits.contiguous(), layerscale.contiguous()
        out_2d = torch.empty((n_tok, dim), device = x.device, dtype = torch.promote_types(x.dtype, gate_logits.dtype))

        if n_tok > 0:
            d_blk = min(256, triton.next_power_of_2(dim))
            _slot_adaln_post_mul_kernel[(n_tok, ceil_div(dim, d_blk))](
                x_2d, gl_c, ls_c, csr.slot_idx_i32, out_2d, n_tok, dim, BLOCK_D = d_blk,
            )

        ctx.save_for_backward(x_2d, gl_c, ls_c)
        ctx.meta = (csr, orig_shape)
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, gl_c, ls_c = ctx.saved_tensors
        csr, orig_shape = ctx.meta
        dim, n_tok = orig_shape[-1], x_2d.shape[0]

        if n_tok == 0:
            return torch.empty(orig_shape, device = x_2d.device, dtype = x_2d.dtype), torch.zeros_like(gl_c), torch.zeros_like(ls_c), None

        dy_2d = grad_out.reshape(-1, dim).contiguous()
        d_blk = min(256, triton.next_power_of_2(dim))
        grid_d = ceil_div(dim, d_blk)

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            _slot_adaln_post_mul_kernel[(n_tok, grid_d)](
                dy_2d, gl_c, ls_c, csr.slot_idx_i32, dx_2d, n_tok, dim, BLOCK_D = d_blk,
            )
            dx = dx_2d.view(orig_shape)

        d_gl = d_ls = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            d_ls_f32 = torch.zeros(ls_c.shape, device = x_2d.device, dtype = torch.float32)
            d_gl_f32 = torch.zeros(gl_c.shape, device = x_2d.device, dtype = torch.float32)
            _slot_adaln_post_bwd_dgate_kernel[(csr.num_chunks, grid_d)](
                dy_2d, x_2d, gl_c,
                csr.csr_tokens, csr.chunk_starts, csr.chunk_ends, csr.chunk_slots,
                d_ls_f32, d_gl_f32, dim, csr.num_chunks, BLOCK_D = d_blk,
            )
            d_gl = d_gl_f32.to(gl_c.dtype) if ctx.needs_input_grad[1] else None
            d_ls = d_ls_f32.to(ls_c.dtype) if ctx.needs_input_grad[2] else None

        return dx, d_gl, d_ls, None

class _TritonQKRMSNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qk: Tensor, q_gamma: Tensor | None, k_gamma: Tensor | None, cos: Tensor | None, sin: Tensor | None, heads: int, dim_head: int, eps: float) -> tuple[Tensor, Tensor]:
        b, n, _ = qk.shape
        device, dtype = qk.device, qk.dtype
        qk_c = qk.contiguous()
        use_norm = exists(q_gamma) and exists(k_gamma)
        use_rope = exists(cos) and exists(sin)

        q_out = torch.empty((b, heads, n, dim_head), device = device, dtype = dtype)
        k_out = torch.empty((b, heads, n, dim_head), device = device, dtype = dtype)
        dummy_f = torch.empty((1,), device = device, dtype = torch.float32)
        dummy_t = torch.empty((1,), device = device, dtype = dtype)

        rstd = torch.empty((2, b, heads, n), device = device, dtype = torch.float32) if use_norm else dummy_f
        qg_c = q_gamma.contiguous() if use_norm else dummy_t
        kg_c = k_gamma.contiguous() if use_norm else dummy_t
        cos_c = cos.contiguous() if use_rope else dummy_f
        sin_c = sin.contiguous() if use_rope else dummy_f
        b_rot, rot_dim = (cos_c.shape[0], cos_c.shape[-1]) if use_rope else (1, 0)

        block_p = triton.next_power_of_2(dim_head // 2)
        block_n = 16 if dim_head <= 64 else 8

        if b * n > 0:
            _qk_norm_rope_fwd_kernel[(b, ceil_div(n, block_n), 2 * heads)](
                qk_c, qg_c, kg_c, cos_c, sin_c, q_out, k_out, rstd,
                b, n, heads, dim_head, b_rot, rot_dim, float(eps), 1.0 / dim_head,
                USE_NORM = use_norm, USE_ROPE = use_rope, BLOCK_N = block_n, BLOCK_P = block_p,
            )

        ctx.save_for_backward(qk_c, qg_c, kg_c, rstd, cos_c, sin_c)
        ctx.meta = (b, n, heads, dim_head, b_rot, rot_dim, use_norm, use_rope, q_gamma.dtype if use_norm else dtype, block_n, block_p)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq: Tensor, dk: Tensor):
        qk_c, qg_c, kg_c, rstd, cos_c, sin_c = ctx.saved_tensors
        b, n, heads, dim_head, b_rot, rot_dim, use_norm, use_rope, gamma_dtype, block_n, block_p = ctx.meta
        device, dtype = qk_c.device, qk_c.dtype

        if b * n == 0:
            z_g = torch.zeros((dim_head,), device = device, dtype = gamma_dtype) if use_norm else None
            return torch.empty_like(qk_c), z_g, (z_g.clone() if exists(z_g) else None), None, None, None, None, None

        dq_c, dk_c = dq.to(dtype).contiguous(), dk.to(dtype).contiguous()

        dqk = None
        if ctx.needs_input_grad[0]:
            dqk = torch.empty_like(qk_c)
            _qk_norm_rope_bwd_dqk_kernel[(b, ceil_div(n, block_n), 2 * heads)](
                dq_c, dk_c, qk_c, qg_c, kg_c, rstd, cos_c, sin_c, dqk,
                b, n, heads, dim_head, b_rot, rot_dim, 1.0 / dim_head,
                USE_NORM = use_norm, USE_ROPE = use_rope, BLOCK_N = block_n, BLOCK_P = block_p,
            )

        d_qg = d_kg = None
        if use_norm and (ctx.needs_input_grad[1] or ctx.needs_input_grad[2]):
            num_chunks = ceil_div(b * n, _REDUCE_CHUNK)
            partial = torch.empty((2, heads, num_chunks, dim_head), device = device, dtype = torch.float32)
            _qk_norm_rope_bwd_dgamma_chunk_kernel[(num_chunks, 2 * heads)](
                dq_c, dk_c, qk_c, rstd, cos_c, sin_c, partial,
                b, n, heads, dim_head, b_rot, rot_dim, num_chunks, _REDUCE_CHUNK,
                USE_ROPE = use_rope, BLOCK_P = block_p,
            )
            summed = partial.sum(dim = (1, 2)).to(gamma_dtype)
            d_qg = summed[0] if ctx.needs_input_grad[1] else None
            d_kg = summed[1] if ctx.needs_input_grad[2] else None

        return dqk, d_qg, d_kg, None, None, None, None, None

class _TritonRopeQKFn(torch.autograd.Function):
    @staticmethod
    def _run(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, *, is_bwd: bool) -> tuple[Tensor, Tensor]:
        b, h, n, dh = q.shape
        q_c, k_c = q.contiguous(), k.contiguous()
        q_out, k_out = torch.empty_like(q_c), torch.empty_like(k_c)
        if b * n > 0:
            block_p = triton.next_power_of_2(dh // 2)
            block_n = 16 if dh <= 64 else 8
            _rope_qk_bhnd_kernel[(b, ceil_div(n, block_n), 2 * h)](
                q_c, k_c, cos, sin, q_out, k_out,
                b, h, n, dh, cos.shape[0], cos.shape[-1],
                IS_BWD = is_bwd, BLOCK_N = block_n, BLOCK_P = block_p,
            )
        return q_out, k_out

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        cos_c, sin_c = cos.contiguous(), sin.contiguous()
        ctx.save_for_backward(cos_c, sin_c)
        ctx.dtype = q.dtype
        return _TritonRopeQKFn._run(q, k, cos_c, sin_c, is_bwd = False)

    @staticmethod
    def backward(ctx, dq: Tensor, dk: Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dq_out, dk_out = _TritonRopeQKFn._run(dq.to(ctx.dtype), dk.to(ctx.dtype), cos_c, sin_c, is_bwd = True)
        return dq_out, dk_out, None, None

class _TritonAttentionResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: Tensor, k_count: int, *tensors: Tensor) -> Tensor:
        lead, dim, m_tok, num_heads, head_dim, h_2d, inv_mat, w_c = unpack_attn_res_inputs(w, k_count, tensors)
        device, dtype = h_2d[0].device, h_2d[0].dtype
        out_2d = torch.empty((m_tok, dim), device = device, dtype = dtype)

        if m_tok == 0:
            empty_k = torch.empty((0, num_heads, k_count), device = device, dtype = torch.float32)
            ctx.save_for_backward(w_c, inv_mat, empty_k, empty_k, *h_2d)
            ctx.meta = (lead, dim, num_heads, head_dim, k_count, 0, w.dtype, w.shape)
            return out_2d.view(*lead, dim)

        dots = torch.empty((m_tok, num_heads, k_count), device = device, dtype = torch.float32)
        block_d = max(16, triton.next_power_of_2(dim))

        if num_heads == 1 and k_count <= 8 and dim <= 1024:
            attn = torch.empty((m_tok, 1, k_count), device = device, dtype = torch.float32)
            _attn_res_fwd_fused_kernel[(m_tok,)](
                *pad8(h_2d), inv_mat, w_c, out_2d, dots, attn,
                m_tok, dim, K = k_count, BLOCK_D = block_d,
            )
        else:
            sims = torch.empty((m_tok, num_heads, k_count), device = device, dtype = torch.float32)
            for k0, c, tile_h in iter_tiles(h_2d):
                _attn_res_tile_dots_kernel[(m_tok, num_heads)](
                    *tile_h, w_c, inv_mat, dots, sims,
                    m_tok, dim, num_heads, head_dim, k_count, k0,
                    C = c, COMPUTE_SIMS = True, BLOCK_D = block_d,
                )
            attn = sims.softmax(dim = -1)
            d_blk = min(256, block_d)
            for k0, c, tile_h in iter_tiles(h_2d):
                _attn_res_tile_mix_kernel[(m_tok, ceil_div(dim, d_blk))](
                    *tile_h, attn, out_2d,
                    m_tok, dim, num_heads, head_dim, k_count, k0,
                    C = c, ACCUM = (k0 > 0), BLOCK_D = d_blk,
                )

        ctx.save_for_backward(w_c, inv_mat, dots, attn, *h_2d)
        ctx.meta = (lead, dim, num_heads, head_dim, k_count, m_tok, w.dtype, w.shape)
        return out_2d.view(*lead, dim)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        w_c, inv_mat, dots, attn, *h_2d = ctx.saved_tensors
        lead, dim, num_heads, head_dim, k_count, m_tok, w_dtype, w_shape = ctx.meta
        device, dtype = w_c.device, w_c.dtype

        if m_tok == 0:
            return empty_attn_res_grads(lead, dim, k_count, w_shape, w_dtype, dtype, device)

        dy_2d = grad_out.reshape(m_tok, dim).to(dtype).contiguous()
        block_d = max(16, triton.next_power_of_2(dim))
        d_blk = min(256, block_d)
        grid_d = ceil_div(dim, d_blk)
        need_dh = any(ctx.needs_input_grad[2 + k] for k in range(k_count))
        need_dinv = any(ctx.needs_input_grad[2 + k_count + k] for k in range(k_count))

        dh_2d = [torch.empty((m_tok, dim), device = device, dtype = dtype) for _ in range(k_count)] if need_dh else None
        d_inv_rows = None

        if num_heads == 1 and k_count <= 8 and dim <= 1024:
            coeff = torch.empty((m_tok, 1, k_count), device = device, dtype = torch.float32)
            d_inv_rows = torch.empty((k_count, m_tok), device = device, dtype = torch.float32) if need_dinv else None
            _attn_res_bwd_fused_kernel[(m_tok,)](
                *pad8(h_2d), *pad8(dh_2d if need_dh else [dy_2d]),
                dy_2d, w_c, inv_mat, dots, attn, coeff, d_inv_rows if need_dinv else coeff,
                m_tok, dim, K = k_count, WRITE_DH = need_dh, WRITE_DINV = need_dinv, BLOCK_D = block_d,
            )
        else:
            da = torch.empty((m_tok, num_heads, k_count), device = device, dtype = torch.float32)
            block_d_da = max(16, triton.next_power_of_2(head_dim))
            for k0, c, tile_h in iter_tiles(h_2d):
                _attn_res_tile_dots_kernel[(m_tok, num_heads)](
                    *tile_h, dy_2d, inv_mat, da, da,
                    m_tok, dim, num_heads, head_dim, k_count, k0,
                    C = c, COMPUTE_SIMS = False, BLOCK_D = block_d_da,
                )
            dz = attn * (da - (attn * da).sum(dim = -1, keepdim = True))
            coeff = (dz * inv_mat.unsqueeze(1)).contiguous()
            if need_dh:
                for k0, c, tile_dh in iter_tiles(dh_2d):
                    _attn_res_tile_bwd_dh_kernel[(m_tok, grid_d)](
                        *tile_dh, dy_2d, w_c, attn, coeff,
                        m_tok, dim, num_heads, head_dim, k_count, k0,
                        C = c, BLOCK_D = d_blk,
                    )
            if need_dinv:
                d_inv_rows = (dz * dots).sum(dim = 1).transpose(0, 1).contiguous()

        dw = None
        if ctx.needs_input_grad[0]:
            num_chunks = ceil_div(m_tok, _REDUCE_CHUNK)
            partial = torch.empty((num_chunks, num_heads, dim), device = device, dtype = torch.float32)
            for k0, c, tile_h in iter_tiles(h_2d):
                _attn_res_bwd_dw_chunk_kernel[(num_chunks, grid_d, num_heads)](
                    *tile_h, coeff, partial,
                    m_tok, dim, num_heads, k_count, k0, num_chunks, _REDUCE_CHUNK,
                    C = c, ACCUM = (k0 > 0), BLOCK_D = d_blk,
                )
            dw = partial.sum(dim = 0).to(w_dtype).view(w_shape)

        dh_list = [dh_2d[k].view(*lead, dim) if (need_dh and ctx.needs_input_grad[2 + k]) else None for k in range(k_count)]
        d_inv_list = [d_inv_rows[k].view(lead) if (need_dinv and ctx.needs_input_grad[2 + k_count + k]) else None for k in range(k_count)]
        return (dw, None, *dh_list, *d_inv_list)

# public entrypoints

def triton_slot_adanorm_pre(x: Tensor, film_mod: Tensor, layernorm_gamma: Tensor, csr, eps: float) -> Tensor:
    return _TritonSlotAdaLNPreFn.apply(x, film_mod, layernorm_gamma, csr, eps)

def triton_slot_adanorm_post(x: Tensor, gate_logits: Tensor, layerscale: Tensor, csr) -> Tensor:
    return _TritonSlotAdaLNPostFn.apply(x, gate_logits, layerscale, csr)

def triton_qk_rmsnorm_rope(
    qk: Tensor,
    q_gamma: Tensor | None,
    k_gamma: Tensor | None,
    cos: Tensor | None,
    sin: Tensor | None,
    *,
    heads: int,
    dim_head: int,
    eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    return _TritonQKRMSNormRopeFn.apply(qk, q_gamma, k_gamma, cos, sin, heads, dim_head, eps)

def triton_rope_qk(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return _TritonRopeQKFn.apply(q, k, cos, sin)

def triton_attention_residual(hiddens: list[Tensor], inv_rms_list: list[Tensor], weight: Tensor) -> Tensor:
    return _TritonAttentionResidualFn.apply(weight, len(hiddens), *hiddens, *inv_rms_list)

if HAS_TRITON:

    @triton.jit
    def _swiglu_fwd_kernel(
        x_ptr, bias_ptr, out_ptr,
        M, D,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask = mask_m[:, None] & mask_d[None, :]

        m64 = offs_m.to(tl.int64)[:, None]
        d64 = offs_d.to(tl.int64)[None, :]
        row2 = m64 * (2 * D)
        v = tl.load(x_ptr + row2 + d64, mask = mask, other = 0.0).to(tl.float32)
        g = tl.load(x_ptr + row2 + D + d64, mask = mask, other = 0.0).to(tl.float32)

        if HAS_BIAS:
            bv = tl.load(bias_ptr + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            bg = tl.load(bias_ptr + D + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            v = v + bv[None, :]
            g = g + bg[None, :]

        sig = tl.sigmoid(g)
        out = v * g * sig
        tl.store(out_ptr + m64 * D + d64, out, mask = mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        dy_ptr, x_ptr, bias_ptr, dx_ptr,
        M, D,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask = mask_m[:, None] & mask_d[None, :]

        m64 = offs_m.to(tl.int64)[:, None]
        d64 = offs_d.to(tl.int64)[None, :]
        row2 = m64 * (2 * D)
        v = tl.load(x_ptr + row2 + d64, mask = mask, other = 0.0).to(tl.float32)
        g = tl.load(x_ptr + row2 + D + d64, mask = mask, other = 0.0).to(tl.float32)

        if HAS_BIAS:
            bv = tl.load(bias_ptr + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            bg = tl.load(bias_ptr + D + offs_d, mask = mask_d, other = 0.0).to(tl.float32)
            v = v + bv[None, :]
            g = g + bg[None, :]

        dy = tl.load(dy_ptr + m64 * D + d64, mask = mask, other = 0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))

        tl.store(dx_ptr + row2 + d64, dy * silu_g, mask = mask)
        tl.store(dx_ptr + row2 + D + d64, dy * v * dsilu, mask = mask)

    def _swiglu_tile(d_inner: int) -> tuple[int, int]:
        block_d = min(1024, max(32, triton.next_power_of_2(d_inner)))
        block_m = 1 if block_d >= 512 else min(8, max(1, 512 // block_d))
        return block_m, block_d

    class _TritonSwiGLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: Tensor, bias: Tensor | None) -> Tensor:
            lead, d2 = x.shape[:-1], x.shape[-1]
            d_inner = d2 // 2
            m_tok = math.prod(lead)
            device, dtype = x.device, x.dtype

            x_2d = x.reshape(m_tok, d2).contiguous()
            has_bias = exists(bias)
            bias_c = bias.to(dtype).contiguous() if has_bias else x_2d
            out = torch.empty((m_tok, d_inner), device = device, dtype = dtype)

            if m_tok > 0:
                block_m, block_d = _swiglu_tile(d_inner)
                grid = (ceil_div(m_tok, block_m), ceil_div(d_inner, block_d))
                _swiglu_fwd_kernel[grid](
                    x_2d, bias_c, out,
                    m_tok, d_inner,
                    HAS_BIAS = has_bias,
                    BLOCK_M = block_m,
                    BLOCK_D = block_d,
                )

            ctx.save_for_backward(x_2d, bias_c)
            ctx.meta = (lead, m_tok, d_inner, has_bias, bias.dtype if has_bias else dtype)
            return out.view(*lead, d_inner)

        @staticmethod
        def backward(ctx, grad_out: Tensor):
            x_2d, bias_c = ctx.saved_tensors
            lead, m_tok, d_inner, has_bias, bias_dtype = ctx.meta
            device, dtype = x_2d.device, x_2d.dtype
            need_dx, need_db = ctx.needs_input_grad[0], has_bias and ctx.needs_input_grad[1]

            if m_tok == 0:
                dx = torch.empty((*lead, 2 * d_inner), device = device, dtype = dtype) if need_dx else None
                db = torch.zeros((2 * d_inner,), device = device, dtype = bias_dtype) if need_db else None
                return dx, db

            if not (need_dx or need_db):
                return None, None

            dy_2d = grad_out.reshape(m_tok, d_inner).to(dtype).contiguous()
            dx_2d = torch.empty_like(x_2d)
            block_m, block_d = _swiglu_tile(d_inner)
            grid = (ceil_div(m_tok, block_m), ceil_div(d_inner, block_d))
            _swiglu_bwd_kernel[grid](
                dy_2d, x_2d, bias_c, dx_2d,
                m_tok, d_inner,
                HAS_BIAS = has_bias,
                BLOCK_M = block_m,
                BLOCK_D = block_d,
            )

            db = dx_2d.sum(dim = 0, dtype = torch.float32).to(bias_dtype) if need_db else None
            dx = dx_2d.view(*lead, 2 * d_inner) if need_dx else None
            return dx, db

def triton_swiglu(x: Tensor, bias: Tensor | None = None) -> Tensor:
    return _TritonSwiGLUFn.apply(x, bias)

def triton_swiglu_ffn(
    x: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    b_in: Tensor | None = None,
    b_out: Tensor | None = None,
) -> Tensor:
    up = F.linear(x, w_in)
    act = triton_swiglu(up, b_in)
    return F.linear(act, w_out, b_out)
