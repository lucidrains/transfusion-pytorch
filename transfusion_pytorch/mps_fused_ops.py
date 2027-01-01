from __future__ import annotations

"""
Fused Metal (MPS) Transformer kernels and shared shader helpers for Transfusion:
  - `mps_qk_rmsnorm_rope`: fuses `to_qk` unbind + QK-RMSNorm + RoPE + `(B, N, H, Dh) -> (B, H, N, Dh)` transpose
  - `mps_rope_qk`: fused RoPE on `(B, H, N, Dh)` Q/K (multi-expert MoT)
  - `mps_attention_residual`: tiled (8 hiddens/launch) single- and multi-head `AttentionResidual.forward_fast` fwd & bwd
  - `mps_swiglu` / `mps_swiglu_ffn`: fused SwiGLU activation (+ optional up-projection bias) & FeedForward fwd & bwd
"""

import math
import os
import threading
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

from torch_einops_utils.shape import exists, default, divisible_by

# shared metal / mps helpers

DTYPE_TO_MSL = {
    torch.float32: 'float',
    torch.float16: 'half',
    torch.bfloat16: 'bfloat',
}

_COMPILE_LOCK = threading.Lock()
_BF16_OK: bool | None = None
_REDUCE_CHUNK = 128

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def env_enabled(name: str) -> bool:
    return os.environ.get(name, '1').strip().lower() not in ('0', 'false', 'no', 'off')

def pick_tg_size(dim: int) -> int:
    if dim <= 64:
        return 64
    if dim <= 128:
        return 128
    return 256

def compile_mps_shader(src: str):
    with _COMPILE_LOCK:
        return torch.mps.compile_shader(src)

def mps_shader_supported(dtype: torch.dtype) -> bool:
    global _BF16_OK

    if dtype not in DTYPE_TO_MSL:
        return False

    if not (torch.backends.mps.is_available() and hasattr(torch.mps, 'compile_shader')):
        return False

    if dtype != torch.bfloat16:
        return True

    if _BF16_OK is None:
        with _COMPILE_LOCK:
            if _BF16_OK is None:
                try:
                    torch.mps.compile_shader(
                        '#include <metal_stdlib>\nusing namespace metal;\n'
                        'kernel void _bf16_probe(device bfloat* p [[buffer(0)]]) { p[0] = (bfloat)0.0f; }\n'
                    )
                    _BF16_OK = True
                except Exception:
                    _BF16_OK = False

    return bool(_BF16_OK)

def _dummy_mps(device: torch.device, dtype: torch.dtype) -> Tensor:
    return torch.empty((1,), device = device, dtype = dtype)

def pad8(bufs: list[Tensor]) -> list[Tensor]:
    return bufs if len(bufs) == 8 else bufs + [bufs[0]] * (8 - len(bufs))

def iter_tiles(bufs: list[Tensor]):
    for k0 in range(0, len(bufs), 8):
        chunk = bufs[k0 : k0 + 8]
        yield k0, len(chunk), pad8(chunk)

def can_use_mps_qk_rope(t: Tensor, dim_head: int, dtype: torch.dtype | None = None) -> bool:
    return (
        t.device.type == 'mps'
        and env_enabled('TRANSFUSION_USE_FUSED_QK_ROPE')
        and mps_shader_supported(default(dtype, t.dtype))
        and 2 <= dim_head <= 256
        and divisible_by(dim_head, 2)
    )

def attn_res_weight_ok(weight: Tensor, dim: int) -> bool:
    return (
        (weight.ndim == 1 and weight.shape[0] == dim)
        or (weight.ndim == 2 and weight.shape[1] == dim and weight.shape[0] >= 1 and divisible_by(dim, weight.shape[0]))
    )

def unpack_attn_res_inputs(w: Tensor, k_count: int, tensors: tuple[Tensor, ...]):
    hiddens, inv_rms_list = tensors[:k_count], tensors[k_count:]
    lead, dim = hiddens[0].shape[:-1], hiddens[0].shape[-1]
    m_tok = math.prod(lead)
    num_heads = 1 if w.ndim == 1 else w.shape[0]
    h_2d = [h.reshape(m_tok, dim).contiguous() for h in hiddens]
    inv_mat = torch.stack([ir.reshape(m_tok).float() for ir in inv_rms_list], dim = -1).contiguous()
    w_c = w.to(hiddens[0].dtype).reshape(num_heads, dim).contiguous()
    return lead, dim, m_tok, num_heads, dim // num_heads, h_2d, inv_mat, w_c

def empty_attn_res_grads(lead: tuple[int, ...], dim: int, k_count: int, w_shape: tuple[int, ...], w_dtype: torch.dtype, dtype: torch.dtype, device: torch.device):
    return (
        torch.zeros(w_shape, device = device, dtype = w_dtype),
        None,
        *[torch.empty((*lead, dim), device = device, dtype = dtype) for _ in range(k_count)],
        *[torch.empty(lead, device = device, dtype = torch.float32) for _ in range(k_count)],
    )

def can_use_mps_attn_res(hiddens: list[Tensor], weight: Tensor) -> bool:
    if not hiddens or not env_enabled('TRANSFUSION_USE_FUSED_ATTN_RES'):
        return False

    h0 = hiddens[0]
    dim = h0.shape[-1]
    return (
        h0.device.type == 'mps'
        and weight.device.type == 'mps'
        and mps_shader_supported(h0.dtype)
        and weight.dtype == h0.dtype
        and dim > 0
        and attn_res_weight_ok(weight, dim)
        and all(h.device.type == 'mps' and h.dtype == h0.dtype for h in hiddens[1:])
    )

def can_use_mps_swiglu(x: Tensor, bias: Tensor | None = None) -> bool:
    return (
        x.device.type == 'mps'
        and env_enabled('TRANSFUSION_USE_FUSED_SWIGLU')
        and mps_shader_supported(x.dtype)
        and x.ndim >= 2
        and x.shape[-1] > 0
        and divisible_by(x.shape[-1], 2)
        and (not exists(bias) or (bias.device.type == 'mps' and bias.ndim == 1 and bias.shape[0] == x.shape[-1]))
    )

# qk rmsnorm + rope metal kernels

def _build_qk_rope_source(msl_type: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

using T = {msl_type};

// 1 SIMD group per head-token, zero barriers (even 2 <= Dh <= 256).
kernel void qk_norm_rope_fwd(
    device const T* qk [[buffer(0)]],
    device const T* q_gamma [[buffer(1)]],
    device const T* k_gamma [[buffer(2)]],
    device const float* cos_buf [[buffer(3)]],
    device const float* sin_buf [[buffer(4)]],
    device T* q_out [[buffer(5)]],
    device T* k_out [[buffer(6)]],
    device float* rstd_out [[buffer(7)]],
    constant ulong4& dims0 [[buffer(8)]],   // (B, N, H, Dh)
    constant ulong4& dims1 [[buffer(9)]],   // (B_rot, rot_dim, use_norm, use_rope)
    constant float4& f_cfg [[buffer(10)]],  // (eps, 1.0f / Dh, 0, 0)
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const ulong B = dims0.x, N = dims0.y, H = dims0.z, Dh = dims0.w;
    const ulong B_rot = dims1.x, rot_dim = dims1.y;
    const bool use_norm = (dims1.z != 0ul);
    const bool use_rope = (dims1.w != 0ul);

    const ulong bn = (ulong)tg.y;
    const ulong hk = (ulong)tg.z;
    if (bn >= B * N || hk >= 2ul * H) return;

    const ulong b = bn / N;
    const ulong n = bn - b * N;
    const ulong is_k = (hk >= H) ? 1ul : 0ul;
    const ulong h = is_k ? (hk - H) : hk;
    const uint half_d = (uint)(Dh >> 1);

    device const T* in_ptr = qk + ((bn * 2ul + is_k) * H + h) * Dh;

    float x0[4], x1[4];
    float lsq = 0.0f;
    uint cnt = 0u;
    for (uint p = lane; p < half_d; p += 32u) {{
        float a = (float)in_ptr[2u * p];
        float bv = (float)in_ptr[2u * p + 1u];
        x0[cnt] = a;
        x1[cnt] = bv;
        cnt++;
        lsq += a * a + bv * bv;
    }}

    float rstd = 1.0f;
    if (use_norm) {{
        rstd = rsqrt(simd_sum(lsq) * f_cfg.y + f_cfg.x);
        if (lane == 0u) rstd_out[((is_k * B + b) * H + h) * N + n] = rstd;
    }}

    device const T* g_ptr = (is_k == 0ul) ? q_gamma : k_gamma;
    device T* out_ptr = ((is_k == 0ul) ? q_out : k_out) + ((b * H + h) * N + n) * Dh;
    const ulong rot_off = (((B_rot == 1ul) ? 0ul : b) * N + n) * rot_dim;
    device const float* cos_ptr = cos_buf + rot_off;
    device const float* sin_ptr = sin_buf + rot_off;

    uint idx = 0u;
    for (uint p = lane; p < half_d; p += 32u) {{
        uint d0 = 2u * p, d1 = d0 + 1u;
        float h0 = x0[idx] * rstd;
        float h1 = x1[idx] * rstd;
        idx++;

        if (use_norm) {{
            h0 *= (float)g_ptr[d0];
            h1 *= (float)g_ptr[d1];
        }}

        if (use_rope && (ulong)d1 < rot_dim) {{
            out_ptr[d0] = (T)(h0 * cos_ptr[d0] - h1 * sin_ptr[d0]);
            out_ptr[d1] = (T)(h1 * cos_ptr[d1] + h0 * sin_ptr[d1]);
        }} else {{
            out_ptr[d0] = (T)h0;
            out_ptr[d1] = (T)h1;
        }}
    }}
}}

kernel void qk_norm_rope_bwd_dqk(
    device const T* dq [[buffer(0)]],
    device const T* dk [[buffer(1)]],
    device const T* qk [[buffer(2)]],
    device const T* q_gamma [[buffer(3)]],
    device const T* k_gamma [[buffer(4)]],
    device const float* rstd_buf [[buffer(5)]],
    device const float* cos_buf [[buffer(6)]],
    device const float* sin_buf [[buffer(7)]],
    device T* dqk [[buffer(8)]],
    constant ulong4& dims0 [[buffer(9)]],
    constant ulong4& dims1 [[buffer(10)]],
    constant float4& f_cfg [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const ulong B = dims0.x, N = dims0.y, H = dims0.z, Dh = dims0.w;
    const ulong B_rot = dims1.x, rot_dim = dims1.y;
    const bool use_norm = (dims1.z != 0ul);
    const bool use_rope = (dims1.w != 0ul);

    const ulong bn = (ulong)tg.y;
    const ulong hk = (ulong)tg.z;
    if (bn >= B * N || hk >= 2ul * H) return;

    const ulong b = bn / N;
    const ulong n = bn - b * N;
    const ulong is_k = (hk >= H) ? 1ul : 0ul;
    const ulong h = is_k ? (hk - H) : hk;
    const uint half_d = (uint)(Dh >> 1);

    const ulong io_off = ((bn * 2ul + is_k) * H + h) * Dh;
    device const T* dy_ptr = ((is_k == 0ul) ? dq : dk) + ((b * H + h) * N + n) * Dh;
    device T* dqk_ptr = dqk + io_off;

    const ulong rot_off = (((B_rot == 1ul) ? 0ul : b) * N + n) * rot_dim;
    device const float* cos_ptr = cos_buf + rot_off;
    device const float* sin_ptr = sin_buf + rot_off;

    if (!use_norm) {{
        for (uint p = lane; p < half_d; p += 32u) {{
            uint d0 = 2u * p, d1 = d0 + 1u;
            float dy0 = (float)dy_ptr[d0], dy1 = (float)dy_ptr[d1];
            if (use_rope && (ulong)d1 < rot_dim) {{
                dqk_ptr[d0] = (T)(dy0 * cos_ptr[d0] + dy1 * sin_ptr[d1]);
                dqk_ptr[d1] = (T)(dy1 * cos_ptr[d1] - dy0 * sin_ptr[d0]);
            }} else {{
                dqk_ptr[d0] = (T)dy0;
                dqk_ptr[d1] = (T)dy1;
            }}
        }}
        return;
    }}

    device const T* in_ptr = qk + io_off;
    device const T* g_ptr = (is_k == 0ul) ? q_gamma : k_gamma;
    const float rstd = rstd_buf[((is_k * B + b) * H + h) * N + n];

    float u0[4], u1[4], xn0[4], xn1[4];
    float ldot = 0.0f;
    uint cnt = 0u;

    for (uint p = lane; p < half_d; p += 32u) {{
        uint d0 = 2u * p, d1 = d0 + 1u;
        float dy0 = (float)dy_ptr[d0], dy1 = (float)dy_ptr[d1];
        float dh0 = dy0, dh1 = dy1;
        if (use_rope && (ulong)d1 < rot_dim) {{
            dh0 = dy0 * cos_ptr[d0] + dy1 * sin_ptr[d1];
            dh1 = dy1 * cos_ptr[d1] - dy0 * sin_ptr[d0];
        }}
        float a_u0 = dh0 * (float)g_ptr[d0], a_u1 = dh1 * (float)g_ptr[d1];
        float a_xn0 = (float)in_ptr[d0] * rstd, a_xn1 = (float)in_ptr[d1] * rstd;
        u0[cnt] = a_u0; u1[cnt] = a_u1;
        xn0[cnt] = a_xn0; xn1[cnt] = a_xn1;
        cnt++;
        ldot += a_u0 * a_xn0 + a_u1 * a_xn1;
    }}

    const float c_mean = simd_sum(ldot) * f_cfg.y;
    uint idx = 0u;
    for (uint p = lane; p < half_d; p += 32u) {{
        uint d0 = 2u * p, d1 = d0 + 1u;
        dqk_ptr[d0] = (T)(rstd * (u0[idx] - xn0[idx] * c_mean));
        dqk_ptr[d1] = (T)(rstd * (u1[idx] - xn1[idx] * c_mean));
        idx++;
    }}
}}

// Chunked reduction over BN & H into fp32 partial[2, num_chunks, Dh] (zero atomics).
kernel void qk_norm_rope_bwd_dgamma_chunk(
    device const T* dq [[buffer(0)]],
    device const T* dk [[buffer(1)]],
    device const T* qk [[buffer(2)]],
    device const float* rstd_buf [[buffer(3)]],
    device const float* cos_buf [[buffer(4)]],
    device const float* sin_buf [[buffer(5)]],
    device float* partial [[buffer(6)]],
    constant ulong4& dims0 [[buffer(7)]],   // (B, N, H, Dh)
    constant ulong4& dims1 [[buffer(8)]],   // (B_rot, rot_dim, num_chunks, use_rope)
    constant ulong4& dims2 [[buffer(9)]],   // (chunk_size, 0, 0, 0)
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong B = dims0.x, N = dims0.y, H = dims0.z, Dh = dims0.w;
    const ulong B_rot = dims1.x, rot_dim = dims1.y, num_chunks = dims1.z;
    const bool use_rope = (dims1.w != 0ul);
    const ulong chunk_size = dims2.x;

    const ulong p = (ulong)gid.x, c = (ulong)gid.y, is_k = (ulong)gid.z;
    if (p >= (Dh >> 1) || c >= num_chunks || is_k >= 2ul) return;

    const ulong d0 = 2ul * p, d1 = d0 + 1ul;
    const ulong start = c * chunk_size;
    const ulong end = min(B * N, start + chunk_size);
    const bool rot_pair = use_rope && (d1 < rot_dim);

    device const T* dy_base = (is_k == 0ul) ? dq : dk;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (ulong bn = start; bn < end; ++bn) {{
        const ulong b = bn / N;
        const ulong n = bn - b * N;
        float c1 = 1.0f, c2 = 1.0f, s1 = 0.0f, s2 = 0.0f;
        if (rot_pair) {{
            const ulong rot_off = (((B_rot == 1ul) ? 0ul : b) * N + n) * rot_dim;
            c1 = cos_buf[rot_off + d0]; c2 = cos_buf[rot_off + d1];
            s1 = sin_buf[rot_off + d0]; s2 = sin_buf[rot_off + d1];
        }}
        for (ulong h = 0ul; h < H; ++h) {{
            const ulong dy_off = ((b * H + h) * N + n) * Dh;
            const ulong in_off = ((bn * 2ul + is_k) * H + h) * Dh;
            const float rstd = rstd_buf[((is_k * B + b) * H + h) * N + n];

            const float dy0 = (float)dy_base[dy_off + d0];
            const float dy1 = (float)dy_base[dy_off + d1];
            const float dh0 = rot_pair ? (dy0 * c1 + dy1 * s2) : dy0;
            const float dh1 = rot_pair ? (dy1 * c2 - dy0 * s1) : dy1;
            acc0 += dh0 * ((float)qk[in_off + d0] * rstd);
            acc1 += dh1 * ((float)qk[in_off + d1] * rstd);
        }}
    }}

    const ulong out_off = (is_k * num_chunks + c) * Dh;
    partial[out_off + d0] = acc0;
    partial[out_off + d1] = acc1;
}}

// Standalone RoPE on (B, H, N, Dh) Q/K (is_bwd == 0 fwd, 1 bwd).
kernel void rope_qk_bhnd(
    device const T* q_in [[buffer(0)]],
    device const T* k_in [[buffer(1)]],
    device const float* cos_buf [[buffer(2)]],
    device const float* sin_buf [[buffer(3)]],
    device T* q_out [[buffer(4)]],
    device T* k_out [[buffer(5)]],
    constant ulong4& dims0 [[buffer(6)]],   // (B, H, N, Dh)
    constant ulong4& dims1 [[buffer(7)]],   // (B_rot, rot_dim, is_bwd, 0)
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong B = dims0.x, H = dims0.y, N = dims0.z, Dh = dims0.w;
    const ulong B_rot = dims1.x, rot_dim = dims1.y;
    const bool is_bwd = (dims1.z != 0ul);

    const ulong p = (ulong)gid.x, bn = (ulong)gid.y, hk = (ulong)gid.z;
    if (p >= (Dh >> 1) || bn >= B * N || hk >= 2ul * H) return;

    const ulong b = bn / N;
    const ulong n = bn - b * N;
    const ulong is_k = (hk >= H) ? 1ul : 0ul;
    const ulong h = is_k ? (hk - H) : hk;

    const ulong d0 = 2ul * p, d1 = d0 + 1ul;
    const ulong off = ((b * H + h) * N + n) * Dh;
    device const T* src = ((is_k == 0ul) ? q_in : k_in) + off;
    device T* dst = ((is_k == 0ul) ? q_out : k_out) + off;

    const float v0 = (float)src[d0], v1 = (float)src[d1];
    if (d1 < rot_dim) {{
        const ulong rot_off = (((B_rot == 1ul) ? 0ul : b) * N + n) * rot_dim;
        const float c1 = cos_buf[rot_off + d0], c2 = cos_buf[rot_off + d1];
        const float s1 = sin_buf[rot_off + d0], s2 = sin_buf[rot_off + d1];
        dst[d0] = (T)(is_bwd ? (v0 * c1 + v1 * s2) : (v0 * c1 - v1 * s1));
        dst[d1] = (T)(is_bwd ? (v1 * c2 - v0 * s1) : (v1 * c2 + v0 * s2));
    }} else {{
        dst[d0] = (T)v0;
        dst[d1] = (T)v1;
    }}
}}
"""

@lru_cache(maxsize = 4)
def _compile_qk_rope_lib(dtype: torch.dtype):
    return compile_mps_shader(_build_qk_rope_source(DTYPE_TO_MSL[dtype]))

class _MPSQKRMSNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qk: Tensor,
        q_gamma: Tensor | None,
        k_gamma: Tensor | None,
        cos: Tensor | None,
        sin: Tensor | None,
        heads: int,
        dim_head: int,
        eps: float
    ) -> tuple[Tensor, Tensor]:
        b, n, _ = qk.shape
        device, dtype = qk.device, qk.dtype
        qk_c = qk.contiguous()
        use_norm = exists(q_gamma) and exists(k_gamma)
        use_rope = exists(cos) and exists(sin)

        q_out = torch.empty((b, heads, n, dim_head), device = device, dtype = dtype)
        k_out = torch.empty((b, heads, n, dim_head), device = device, dtype = dtype)
        rstd = torch.empty((2, b, heads, n), device = device, dtype = torch.float32) if use_norm else _dummy_mps(device, torch.float32)

        qg_c = q_gamma.to(dtype).contiguous() if use_norm else _dummy_mps(device, dtype)
        kg_c = k_gamma.to(dtype).contiguous() if use_norm else _dummy_mps(device, dtype)

        if use_rope:
            cos_c, sin_c = cos.contiguous(), sin.contiguous()
            b_rot, rot_dim = cos_c.shape[0], cos_c.shape[-1]
        else:
            cos_c = sin_c = _dummy_mps(device, torch.float32)
            b_rot, rot_dim = 1, 0

        if b * n > 0:
            _compile_qk_rope_lib(dtype).qk_norm_rope_fwd(
                qk_c, qg_c, kg_c, cos_c, sin_c, q_out, k_out, rstd,
                (b, n, heads, dim_head),
                (b_rot, rot_dim, int(use_norm), int(use_rope)),
                (float(eps), 1.0 / dim_head, 0.0, 0.0),
                threads = (32, b * n, 2 * heads),
                group_size = (32, 1, 1)
            )

        ctx.save_for_backward(qk_c, qg_c, kg_c, rstd, cos_c, sin_c)
        ctx.meta = (b, n, heads, dim_head, b_rot, rot_dim, use_norm, use_rope, q_gamma.dtype if use_norm else dtype)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq: Tensor, dk: Tensor):
        qk_c, qg_c, kg_c, rstd, cos_c, sin_c = ctx.saved_tensors
        b, n, heads, dim_head, b_rot, rot_dim, use_norm, use_rope, gamma_dtype = ctx.meta
        device, dtype = qk_c.device, qk_c.dtype

        if b * n == 0:
            z_g = torch.zeros((dim_head,), device = device, dtype = gamma_dtype) if use_norm else None
            return torch.empty_like(qk_c), z_g, (z_g.clone() if exists(z_g) else None), None, None, None, None, None

        dq_c, dk_c = dq.to(dtype).contiguous(), dk.to(dtype).contiguous()
        lib = _compile_qk_rope_lib(dtype)

        dqk = None
        if ctx.needs_input_grad[0]:
            dqk = torch.empty_like(qk_c)
            lib.qk_norm_rope_bwd_dqk(
                dq_c, dk_c, qk_c, qg_c, kg_c, rstd, cos_c, sin_c, dqk,
                (b, n, heads, dim_head),
                (b_rot, rot_dim, int(use_norm), int(use_rope)),
                (0.0, 1.0 / dim_head, 0.0, 0.0),
                threads = (32, b * n, 2 * heads),
                group_size = (32, 1, 1)
            )

        d_qg = d_kg = None
        if use_norm and (ctx.needs_input_grad[1] or ctx.needs_input_grad[2]):
            num_chunks = ceil_div(b * n, _REDUCE_CHUNK)
            half_d = dim_head // 2
            partial = torch.empty((2, num_chunks, dim_head), device = device, dtype = torch.float32)
            lib.qk_norm_rope_bwd_dgamma_chunk(
                dq_c, dk_c, qk_c, rstd, cos_c, sin_c, partial,
                (b, n, heads, dim_head),
                (b_rot, rot_dim, num_chunks, int(use_rope)),
                (_REDUCE_CHUNK, 0, 0, 0),
                threads = (half_d, num_chunks, 2),
                group_size = (min(256, half_d), 1, 1)
            )
            summed = partial.sum(dim = 1).to(gamma_dtype)
            d_qg = summed[0] if ctx.needs_input_grad[1] else None
            d_kg = summed[1] if ctx.needs_input_grad[2] else None

        return dqk, d_qg, d_kg, None, None, None, None, None

class _MPSRopeQKFn(torch.autograd.Function):
    @staticmethod
    def _run(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, *, is_bwd: bool) -> tuple[Tensor, Tensor]:
        b, h, n, dh = q.shape
        q_c, k_c = q.contiguous(), k.contiguous()
        q_out, k_out = torch.empty_like(q_c), torch.empty_like(k_c)

        if b * n > 0:
            half_d = dh // 2
            _compile_qk_rope_lib(q_c.dtype).rope_qk_bhnd(
                q_c, k_c, cos, sin, q_out, k_out,
                (b, h, n, dh),
                (cos.shape[0], cos.shape[-1], int(is_bwd), 0),
                threads = (half_d, b * n, 2 * h),
                group_size = (min(256, half_d), 1, 1)
            )

        return q_out, k_out

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        cos_c, sin_c = cos.contiguous(), sin.contiguous()
        ctx.save_for_backward(cos_c, sin_c)
        ctx.dtype = q.dtype
        return _MPSRopeQKFn._run(q, k, cos_c, sin_c, is_bwd = False)

    @staticmethod
    def backward(ctx, dq: Tensor, dk: Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dq_out, dk_out = _MPSRopeQKFn._run(dq.to(ctx.dtype), dk.to(ctx.dtype), cos_c, sin_c, is_bwd = True)
        return dq_out, dk_out, None, None

def mps_qk_rmsnorm_rope(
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
    return _MPSQKRMSNormRopeFn.apply(qk, q_gamma, k_gamma, cos, sin, heads, dim_head, eps)

def mps_rope_qk(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return _MPSRopeQKFn.apply(q, k, cos, sin)

# attention residual metal kernels (tiles of up to 8 hiddens per launch)

def _build_attn_res_source(msl_type: str, tg_size: int) -> str:
    num_sg = tg_size // 32
    return f"""
#include <metal_stdlib>
using namespace metal;

using T = {msl_type};
constant uint TG_SIZE = {tg_size}u;
constant uint NUM_SG  = {num_sg}u;

kernel void attn_res_dots(
    device const T* h0 [[buffer(0)]], device const T* h1 [[buffer(1)]],
    device const T* h2 [[buffer(2)]], device const T* h3 [[buffer(3)]],
    device const T* h4 [[buffer(4)]], device const T* h5 [[buffer(5)]],
    device const T* h6 [[buffer(6)]], device const T* h7 [[buffer(7)]],
    device const float* inv_mat [[buffer(8)]],
    device const T* vec [[buffer(9)]],           // w (H, D) if is_fwd else dy (M, D)
    device float* dots [[buffer(10)]],
    device float* sims [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]],        // (M, D, K, k0)
    constant ulong4& tile [[buffer(13)]],        // (c, is_fwd, H, head_dim)
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const ulong m = (ulong)tg.y, r = (ulong)tg.z;
    const ulong M = dims.x, D = dims.y, K = dims.z, k0 = dims.w;
    const uint c = (uint)tile.x;
    const bool is_fwd = (tile.y != 0ul);
    const ulong H = tile.z, head_dim = tile.w;
    if (m >= M || r >= H) return;

    device const T* hs[8] = {{ h0, h1, h2, h3, h4, h5, h6, h7 }};
    threadgroup float smem[8][NUM_SG];
    float ldot[8] = {{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }};
    const ulong row_off = m * D;
    const ulong d_start = is_fwd ? 0ul : r * head_dim;
    const ulong d_len   = is_fwd ? D   : head_dim;
    const ulong h_base  = row_off + d_start;
    device const T* v_ptr = is_fwd ? (vec + r * D) : (vec + h_base);

    for (ulong d = tid; d < d_len; d += TG_SIZE) {{
        const float vv = (float)v_ptr[d];
        for (uint j = 0u; j < c; ++j) ldot[j] += (float)hs[j][h_base + d] * vv;
    }}

    for (uint j = 0u; j < c; ++j) {{
        float s = simd_sum(ldot[j]);
        if (lane == 0u) smem[j][sg] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        for (uint j = 0u; j < c; ++j) {{
            float total = simd_sum((lane < NUM_SG) ? smem[j][lane] : 0.0f);
            if (lane == 0u) {{
                const ulong mrk = (m * H + r) * K + (k0 + (ulong)j);
                dots[mrk] = total;
                if (is_fwd) sims[mrk] = total * inv_mat[m * K + (k0 + (ulong)j)];
            }}
        }}
    }}
}}

kernel void attn_res_fwd_mix(
    device const T* h0 [[buffer(0)]], device const T* h1 [[buffer(1)]],
    device const T* h2 [[buffer(2)]], device const T* h3 [[buffer(3)]],
    device const T* h4 [[buffer(4)]], device const T* h5 [[buffer(5)]],
    device const T* h6 [[buffer(6)]], device const T* h7 [[buffer(7)]],
    device const float* attn [[buffer(8)]],
    device T* out [[buffer(9)]],
    constant ulong4& dims [[buffer(10)]],        // (M, D, K, k0)
    constant ulong4& tile [[buffer(11)]],        // (c, H, head_dim, 0)
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, m = (ulong)gid.y;
    const ulong M = dims.x, D = dims.y, K = dims.z, k0 = dims.w;
    const uint c = (uint)tile.x;
    const ulong H = tile.y, head_dim = tile.z;
    if (d >= D || m >= M) return;

    device const T* hs[8] = {{ h0, h1, h2, h3, h4, h5, h6, h7 }};
    const ulong idx = m * D + d;
    const ulong r = d / head_dim;
    const ulong a_base = (m * H + r) * K + k0;
    float acc = (k0 > 0ul) ? (float)out[idx] : 0.0f;

    for (uint j = 0u; j < c; ++j) acc += attn[a_base + j] * (float)hs[j][idx];
    out[idx] = (T)acc;
}}

kernel void attn_res_bwd_dh(
    device T* dh0 [[buffer(0)]], device T* dh1 [[buffer(1)]],
    device T* dh2 [[buffer(2)]], device T* dh3 [[buffer(3)]],
    device T* dh4 [[buffer(4)]], device T* dh5 [[buffer(5)]],
    device T* dh6 [[buffer(6)]], device T* dh7 [[buffer(7)]],
    device const T* dy [[buffer(8)]],
    device const T* w [[buffer(9)]],
    device const float* attn [[buffer(10)]],
    device const float* coeff [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]],        // (M, D, K, k0)
    constant ulong4& tile [[buffer(13)]],        // (c, H, head_dim, 0)
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, m = (ulong)gid.y;
    const ulong M = dims.x, D = dims.y, K = dims.z, k0 = dims.w;
    const uint c = (uint)tile.x;
    const ulong H = tile.y, head_dim = tile.z;
    if (d >= D || m >= M) return;

    device T* dhs[8] = {{ dh0, dh1, dh2, dh3, dh4, dh5, dh6, dh7 }};
    const ulong idx = m * D + d;
    const ulong r = d / head_dim;
    const ulong a_base = (m * H + r) * K + k0;
    const float dyv = (float)dy[idx];

    for (uint j = 0u; j < c; ++j) {{
        float w_term = 0.0f;
        for (ulong rr = 0ul; rr < H; ++rr) {{
            w_term += coeff[(m * H + rr) * K + k0 + j] * (float)w[rr * D + d];
        }}
        dhs[j][idx] = (T)(attn[a_base + j] * dyv + w_term);
    }}
}}

kernel void attn_res_bwd_dw_chunk(
    device const T* h0 [[buffer(0)]], device const T* h1 [[buffer(1)]],
    device const T* h2 [[buffer(2)]], device const T* h3 [[buffer(3)]],
    device const T* h4 [[buffer(4)]], device const T* h5 [[buffer(5)]],
    device const T* h6 [[buffer(6)]], device const T* h7 [[buffer(7)]],
    device const float* coeff [[buffer(8)]],
    device float* partial [[buffer(9)]],
    constant ulong4& dims [[buffer(10)]],        // (M, D, K, k0)
    constant ulong4& tile [[buffer(11)]],        // (c, num_chunks, chunk_size, H)
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, ch = (ulong)gid.y, r = (ulong)gid.z;
    const ulong M = dims.x, D = dims.y, K = dims.z, k0 = dims.w;
    const uint c = (uint)tile.x;
    const ulong num_chunks = tile.y, chunk_size = tile.z, H = tile.w;
    if (d >= D || ch >= num_chunks || r >= H) return;

    device const T* hs[8] = {{ h0, h1, h2, h3, h4, h5, h6, h7 }};
    const ulong start = ch * chunk_size;
    const ulong end = min(M, start + chunk_size);
    const ulong p_idx = (ch * H + r) * D + d;
    float acc = (k0 > 0ul) ? partial[p_idx] : 0.0f;

    for (ulong m = start; m < end; ++m) {{
        const ulong idx = m * D + d;
        const ulong c_base = (m * H + r) * K + k0;
        for (uint j = 0u; j < c; ++j) acc += coeff[c_base + j] * (float)hs[j][idx];
    }}

    partial[p_idx] = acc;
}}
"""

@lru_cache(maxsize = 12)
def _compile_attn_res_lib(dtype: torch.dtype, tg_size: int):
    return compile_mps_shader(_build_attn_res_source(DTYPE_TO_MSL[dtype], tg_size))

class _MPSAttentionResidualFn(torch.autograd.Function):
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

        tg_size = pick_tg_size(dim)
        lib = _compile_attn_res_lib(dtype, tg_size)
        dots = torch.empty((m_tok, num_heads, k_count), device = device, dtype = torch.float32)
        sims = torch.empty((m_tok, num_heads, k_count), device = device, dtype = torch.float32)

        for k0, c, tile_h in iter_tiles(h_2d):
            lib.attn_res_dots(
                *tile_h, inv_mat, w_c, dots, sims,
                (m_tok, dim, k_count, k0), (c, 1, num_heads, head_dim),
                threads = (tg_size, m_tok, num_heads),
                group_size = (tg_size, 1, 1)
            )

        attn = sims.softmax(dim = -1)
        gx = min(256, dim)

        for k0, c, tile_h in iter_tiles(h_2d):
            lib.attn_res_fwd_mix(
                *tile_h, attn, out_2d,
                (m_tok, dim, k_count, k0), (c, num_heads, head_dim, 0),
                threads = (dim, m_tok, 1),
                group_size = (gx, 1, 1)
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
        tg_bwd = pick_tg_size(head_dim)
        lib = _compile_attn_res_lib(dtype, tg_bwd)
        gx = min(256, dim)

        da = torch.empty((m_tok, num_heads, k_count), device = device, dtype = torch.float32)
        for k0, c, tile_h in iter_tiles(h_2d):
            lib.attn_res_dots(
                *tile_h, inv_mat, dy_2d, da, da,
                (m_tok, dim, k_count, k0), (c, 0, num_heads, head_dim),
                threads = (tg_bwd, m_tok, num_heads),
                group_size = (tg_bwd, 1, 1)
            )

        dz = attn * (da - (attn * da).sum(dim = -1, keepdim = True))
        coeff = (dz * inv_mat.unsqueeze(1)).contiguous()

        dh_list: list[Tensor | None] = [None] * k_count
        if any(ctx.needs_input_grad[2 + k] for k in range(k_count)):
            dh_2d = [torch.empty((m_tok, dim), device = device, dtype = dtype) for _ in range(k_count)]
            for k0, c, tile_dh in iter_tiles(dh_2d):
                lib.attn_res_bwd_dh(
                    *tile_dh, dy_2d, w_c, attn, coeff,
                    (m_tok, dim, k_count, k0), (c, num_heads, head_dim, 0),
                    threads = (dim, m_tok, 1),
                    group_size = (gx, 1, 1)
                )
            dh_list = [t.view(*lead, dim) if ctx.needs_input_grad[2 + k] else None for k, t in enumerate(dh_2d)]

        dw = None
        if ctx.needs_input_grad[0]:
            num_chunks = ceil_div(m_tok, _REDUCE_CHUNK)
            partial = torch.empty((num_chunks, num_heads, dim), device = device, dtype = torch.float32)
            for k0, c, tile_h in iter_tiles(h_2d):
                lib.attn_res_bwd_dw_chunk(
                    *tile_h, coeff, partial,
                    (m_tok, dim, k_count, k0), (c, num_chunks, _REDUCE_CHUNK, num_heads),
                    threads = (dim, num_chunks, num_heads),
                    group_size = (gx, 1, 1)
                )
            dw = partial.sum(dim = 0).to(w_dtype).view(w_shape)

        if any(ctx.needs_input_grad[2 + k_count + k] for k in range(k_count)):
            d_inv_rows = (dz * dots).sum(dim = 1).transpose(0, 1).contiguous()
            d_inv_list = [
                d_inv_rows[k].view(lead) if ctx.needs_input_grad[2 + k_count + k] else None
                for k in range(k_count)
            ]
        else:
            d_inv_list = [None] * k_count

        return (dw, None, *dh_list, *d_inv_list)

def mps_attention_residual(hiddens: list[Tensor], inv_rms_list: list[Tensor], weight: Tensor) -> Tensor:
    return _MPSAttentionResidualFn.apply(weight, len(hiddens), *hiddens, *inv_rms_list)

# fused swiglu metal kernels

def _build_swiglu_source(msl_type: str) -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

using T = {msl_type};

static inline float stable_sigmoid(float g) {{
    if (g >= 0.0f) {{
        return 1.0f / (1.0f + exp(-g));
    }}
    float eg = exp(g);
    return eg / (1.0f + eg);
}}

kernel void swiglu_fwd(
    device const T* x [[buffer(0)]],
    device const T* bias [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant ulong4& dims [[buffer(3)]], // (M, D_inner, has_bias, 0)
    uint2 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, m = (ulong)gid.y;
    const ulong M = dims.x, D = dims.y;
    const bool has_bias = (dims.z != 0ul);
    if (d >= D || m >= M) return;

    const ulong row2 = m * (2ul * D);
    float v = (float)x[row2 + d];
    float g = (float)x[row2 + D + d];
    if (has_bias) {{
        v += (float)bias[d];
        g += (float)bias[D + d];
    }}

    const float sig = stable_sigmoid(g);
    out[m * D + d] = (T)(v * g * sig);
}}

kernel void swiglu_bwd(
    device const T* dy [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* dx [[buffer(3)]],
    constant ulong4& dims [[buffer(4)]], // (M, D_inner, has_bias, 0)
    uint2 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, m = (ulong)gid.y;
    const ulong M = dims.x, D = dims.y;
    const bool has_bias = (dims.z != 0ul);
    if (d >= D || m >= M) return;

    const ulong row2 = m * (2ul * D);
    float v = (float)x[row2 + d];
    float g = (float)x[row2 + D + d];
    if (has_bias) {{
        v += (float)bias[d];
        g += (float)bias[D + d];
    }}

    const float dy_v = (float)dy[m * D + d];
    const float sig = stable_sigmoid(g);
    const float silu_g = g * sig;
    const float dsilu = sig * (1.0f + g * (1.0f - sig));

    dx[row2 + d] = (T)(dy_v * silu_g);
    dx[row2 + D + d] = (T)(dy_v * v * dsilu);
}}
"""

@lru_cache(maxsize = 4)
def _compile_swiglu_lib(dtype: torch.dtype):
    return compile_mps_shader(_build_swiglu_source(DTYPE_TO_MSL[dtype]))

def _swiglu_group_size(m_tok: int, d_inner: int) -> tuple[int, int, int]:
    gx = min(256, d_inner)
    gy = min(max(1, 256 // gx), m_tok)
    return (gx, gy, 1)

class _MPSSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, bias: Tensor | None) -> Tensor:
        lead, d2 = x.shape[:-1], x.shape[-1]
        d_inner = d2 // 2
        m_tok = math.prod(lead)
        device, dtype = x.device, x.dtype

        x_2d = x.reshape(m_tok, d2).contiguous()
        has_bias = exists(bias)
        bias_c = bias.to(dtype).contiguous() if has_bias else _dummy_mps(device, dtype)
        out = torch.empty((m_tok, d_inner), device = device, dtype = dtype)

        if m_tok > 0:
            _compile_swiglu_lib(dtype).swiglu_fwd(
                x_2d, bias_c, out,
                (m_tok, d_inner, int(has_bias), 0),
                threads = (d_inner, m_tok, 1),
                group_size = _swiglu_group_size(m_tok, d_inner),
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
        _compile_swiglu_lib(dtype).swiglu_bwd(
            dy_2d, x_2d, bias_c, dx_2d,
            (m_tok, d_inner, int(has_bias), 0),
            threads = (d_inner, m_tok, 1),
            group_size = _swiglu_group_size(m_tok, d_inner),
        )

        db = dx_2d.sum(dim = 0, dtype = torch.float32).to(bias_dtype) if need_db else None
        dx = dx_2d.view(*lead, 2 * d_inner) if need_dx else None
        return dx, db

def mps_swiglu(x: Tensor, bias: Tensor | None = None) -> Tensor:
    return _MPSSwiGLUFn.apply(x, bias)

def mps_swiglu_ffn(
    x: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    b_in: Tensor | None = None,
    b_out: Tensor | None = None,
) -> Tensor:
    up = F.linear(x, w_in)
    act = mps_swiglu(up, b_in)
    return F.linear(act, w_out, b_out)
