from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import threading
from typing import NamedTuple

import torch
from torch import Tensor

from torch_einops_utils.shape import shape, exists, default, divisible_by

from .attn_rules import ROLE_PAD, ROLE_CAUSAL, ROLE_BIDIR, ROLE_PREFIX_FRAME, ROLE_NOISY, ROLE_NOISY_CAUSAL
from .triton_transfusion_attention import (
    MASK_NONE,
    MASK_CAUSAL,
    MASK_ROW_END,
    MASK_BLOCK_CAUSAL,
    MASK_CHUNK,
    MASK_DENSE,
    BC_PAD_BLOCK,
    LOG2E,
    TransfusionAttnPlan,
    ceil_div,
    dummy_buffers,
    empty_attn_out,
    needs_autograd,
    resolve_attn_plan,
    softclamp_scalars,
    valid_attn_shapes,
)

# native apple silicon (metal / mps) block-sparse flash attention for transfusion
# <= 16 KB threadgroup sram, simdgroup_matrix 8x8 MMA, FA4 conditional rescaling (tau = 8 in log2),
# 64/128-bit chunk-graph register bitmasks, LPT scheduling, zero atomics

DTYPE_TO_MSL = {
    torch.float16:  ('half', 2),
    torch.bfloat16: ('bfloat', 2),
    torch.float32:  ('float', 4),
}

MAX_SRAM_BYTES = 16384

MSL_PRELUDE = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SYNC()    threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)

constant float LOG2E_F = 1.4426950408889634f;
"""

# specs & kernel bundles

@dataclass(frozen = True)
class TileSpec:
    num_simds: int
    block_inner: int
    alias_sram: bool

    @property
    def threads(self) -> int:
        return self.num_simds * 32

    @property
    def block_outer(self) -> int:
        return self.num_simds * 8

@dataclass(frozen = True)
class MPSAttnSpec:
    dtype: torch.dtype
    dim_qk: int
    dim_v: int
    mask_mode: int
    has_excluded: bool
    chunk_bits: int
    dense_key_only: bool
    dense_causal: bool
    has_softclamp: bool
    strided: bool = False

    @classmethod
    def from_plan(cls, q: Tensor, v: Tensor, plan: TransfusionAttnPlan, softclamp_value: float, strided: bool = False) -> MPSAttnSpec:
        return cls(
            dtype = q.dtype,
            dim_qk = q.shape[-1],
            dim_v = v.shape[-1],
            mask_mode = plan.mode,
            has_excluded = exists(plan.is_excluded),
            chunk_bits = plan.chunk_bits,
            dense_key_only = plan.dense_is_key_only,
            dense_causal = plan.dense_causal,
            has_softclamp = softclamp_value > 0.,
            strided = strided
        )

@dataclass(frozen = True)
class MPSAttnKernels:
    lib: object
    split_dkv: bool
    fwd: TileSpec
    dq: TileSpec
    dkv: TileSpec

# helpers & capability checks

_COMPILE_LOCK = threading.Lock()
_MPS_BF16_MMA_SUPPORTED: bool | None = None

def msl_bool(flag: bool) -> str:
    return 'true' if flag else 'false'

def round_up_multiple(val: int, mult: int) -> int:
    return ceil_div(val, mult) * mult

def ensure_aligned(t: Tensor) -> Tensor:
    t = t.contiguous()
    return t if divisible_by(t.data_ptr(), 16) else t.clone()

def ensure_mps_strided(t: Tensor, vec_elems: int) -> tuple[Tensor, tuple[int, int, int]]:
    # allow zero-copy non-contiguous views (e.g. (b, n, h, d).transpose(1, 2)) when last dim is contiguous
    # and base pointer + strides preserve vector load alignment

    if t.stride(-1) == 1 and divisible_by(t.data_ptr(), 16):
        strides = (t.stride(0), t.stride(1), t.stride(2))
        if vec_elems <= 1 or all(divisible_by(s, vec_elems) for s in strides):
            return t, strides

    t = ensure_aligned(t)
    return t, (t.stride(0), t.stride(1), t.stride(2))

def is_mps_transfusion_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def _supports_mps_bfloat16_mma() -> bool:
    global _MPS_BF16_MMA_SUPPORTED
    if exists(_MPS_BF16_MMA_SUPPORTED):
        return _MPS_BF16_MMA_SUPPORTED
    with _COMPILE_LOCK:
        if exists(_MPS_BF16_MMA_SUPPORTED):
            return _MPS_BF16_MMA_SUPPORTED
        try:
            torch.mps.compile_shader(
                '#include <metal_stdlib>\n'
                '#include <metal_simdgroup_matrix>\n'
                'using namespace metal;\n'
                'kernel void _bf16_probe(device bfloat* p [[buffer(0)]]) {\n'
                '    simdgroup_matrix<bfloat, 8, 8> a = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));\n'
                '    simdgroup_matrix<float, 8, 8> c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n'
                '    simdgroup_multiply_accumulate(c, a, a, c);\n'
                '    if (c.thread_elements()[0] < -1.0f) p[0] = bfloat(0.0f);\n'
                '}\n'
            )
            _MPS_BF16_MMA_SUPPORTED = True
        except Exception:
            _MPS_BF16_MMA_SUPPORTED = False
    return _MPS_BF16_MMA_SUPPORTED

def is_supported_mps_dtype(dtype: torch.dtype) -> bool:
    return dtype in DTYPE_TO_MSL and (dtype != torch.bfloat16 or _supports_mps_bfloat16_mma())

def assert_mps_transfusion_available():
    assert is_mps_transfusion_available(), 'MPS with torch.mps.compile_shader is required for mps_transfusion_attention'

def can_use_mps_transfusion(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    dropout_p: float = 0.,
    attn_bias: Tensor | None = None
) -> bool:
    if not is_mps_transfusion_available() or dropout_p != 0. or exists(attn_bias):
        return False

    if any(t.device.type != 'mps' for t in (q, k, v)):
        return False

    if not is_supported_mps_dtype(q.dtype) or not (k.dtype == q.dtype == v.dtype):
        return False

    return valid_attn_shapes(q, k, v)

# tile selection (<= 16 KB threadgroup sram)

def select_mps_tiles(dim_qk_pad: int, dim_v_pad: int, elem_bytes: int) -> tuple[TileSpec, TileSpec, bool, TileSpec]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    assert dim_max <= 256, f'mps_transfusion_attention supports head_dim <= 256, got {dim_max}'

    bank_pad = 8 if elem_bytes == 2 else 4
    qk_row_bytes = (dim_qk_pad + bank_pad) * elem_bytes
    v_row_bytes = (dim_v_pad + bank_pad) * elem_bytes

    def make_tile(num_simds: int, block_inner: int, extra_bytes: int, has_diag: bool = False) -> TileSpec:
        sg_scratch = max(8 * (block_inner + 4) * elem_bytes, 256 if has_diag else 0)
        fixed = num_simds * sg_scratch + extra_bytes
        fits_sep = block_inner * (qk_row_bytes + v_row_bytes) + fixed <= MAX_SRAM_BYTES
        return TileSpec(num_simds, block_inner, not fits_sep)

    if dim_max <= 64:
        fwd_simds, fwd_inner = (8, 32) if elem_bytes == 2 else (4, 16)
        bwd_simds, bwd_inner, split_dkv = 4, 16, False
    elif dim_max <= 128:
        fwd_simds, fwd_inner = 4, 16
        bwd_simds, bwd_inner, split_dkv = 4, 16, True
    else:
        fwd_simds, fwd_inner = (2, 16) if elem_bytes == 2 else (2, 8)
        bwd_simds, bwd_inner, split_dkv = fwd_simds, fwd_inner, True

    fwd = make_tile(fwd_simds, fwd_inner, fwd_inner * 16, has_diag = True)
    dq  = make_tile(bwd_simds, bwd_inner, bwd_inner * 16)
    dkv = make_tile(bwd_simds, bwd_inner, bwd_inner * 24)

    if not split_dkv and dkv.alias_sram:
        split_dkv = True
    return fwd, dq, split_dkv, dkv

def tile_defs_msl(prefix: str, tile: TileSpec) -> str:
    return (
        f'constant constexpr uint {prefix}_NSG = {tile.num_simds}, {prefix}_TG = {tile.threads}, '
        f'{prefix}_BO = {tile.block_outer}, {prefix}_BI = {tile.block_inner}, '
        f'{prefix}_BT = {tile.block_inner // 8}, {prefix}_SS = {tile.block_inner + 4};\n'
        f'constant constexpr bool {prefix}_ALIAS = {msl_bool(tile.alias_sram)};'
    )

def load_tile_body_msl(dim_exact: int, dim_pad: int, elem_bytes: int, strided: bool) -> str:
    row_mul = 'row_stride' if strided else 'EXACT'
    if dim_exact != dim_pad or not divisible_by(dim_pad, 4):
        return (
            'for (uint idx = tid; idx < ROWS * PADDED; idx += TG) {\n'
            '        uint r = idx / PADDED, c = idx - r * PADDED, gr = base_row + r;\n'
            f'        dst[r * STRIDE + c] = (gr < max_rows && c < EXACT) ? src[(ulong)gr * {row_mul} + c] : T(0.0f);\n'
            '    }'
        )
    if elem_bytes == 2 and divisible_by(dim_pad, 8):
        return (
            'constexpr uint VPR = PADDED / 8u;\n'
            '    const bool full = (base_row + ROWS <= max_rows);\n'
            '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
            '        uint r = idx / VPR, c = (idx - r * VPR) * 8u, gr = base_row + r;\n'
            f'        *(threadgroup uint4*)(dst + r * STRIDE + c) = (full || gr < max_rows) ? *(device const uint4*)(src + (ulong)gr * {row_mul} + c) : uint4(0);\n'
            '    }'
        )
    return (
        'constexpr uint VPR = PADDED / 4u;\n'
        '    const vec<T, 4> zero4 = vec<T, 4>(T(0.0f));\n'
        '    const bool full = (base_row + ROWS <= max_rows);\n'
        '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
        '        uint r = idx / VPR, c = (idx - r * VPR) * 4u, gr = base_row + r;\n'
        f'        *(threadgroup vec<T, 4>*)(dst + r * STRIDE + c) = (full || gr < max_rows) ? *(device const vec<T, 4>*)(src + (ulong)gr * {row_mul} + c) : zero4;\n'
        '    }'
    )

def vec_align_elems(dim_exact: int, dim_pad: int, elem_bytes: int) -> int:
    if dim_exact != dim_pad or not divisible_by(dim_pad, 4):
        return 1
    return 8 if (elem_bytes == 2 and divisible_by(dim_pad, 8)) else 4

# metal shader generation

def build_mps_metal_source(
    spec: MPSAttnSpec,
    dim_qk_pad: int,
    dim_v_pad: int,
    fwd_tile: TileSpec,
    dq_tile: TileSpec,
    split_dkv: bool,
    dkv_tile: TileSpec
) -> str:
    msl_type, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    bank_pad = 8 if elem_bytes == 2 else 4
    qk_stride = dim_qk_pad + bank_pad
    v_stride = dim_v_pad + bank_pad
    qk_load_body = load_tile_body_msl(spec.dim_qk, dim_qk_pad, elem_bytes, spec.strided)
    v_load_body = load_tile_body_msl(spec.dim_v, dim_v_pad, elem_bytes, spec.strided)

    extra_defs = '\n'.join((
        f'#define SPLIT_DKV {int(split_dkv)}',
        tile_defs_msl('FWD', fwd_tile),
        tile_defs_msl('DQ',  dq_tile),
        tile_defs_msl('DKV', dkv_tile),
    ))

    return f"""{MSL_PRELUDE}
typedef {msl_type} T;

constant constexpr uint D_QK = {spec.dim_qk}, D_QK_PAD = {dim_qk_pad}, D_QK_STRIDE = {qk_stride}, DK_QK = {dim_qk_pad // 8};
constant constexpr uint D_V  = {spec.dim_v},  D_V_PAD  = {dim_v_pad},  D_V_STRIDE  = {v_stride},  DK_V  = {dim_v_pad // 8};
constant constexpr uint D_MAX_STRIDE = {max(qk_stride, v_stride)};

{extra_defs}

constant constexpr uint MODE_NONE         = {MASK_NONE}u;
constant constexpr uint MODE_CAUSAL       = {MASK_CAUSAL}u;
constant constexpr uint MODE_ROW_END      = {MASK_ROW_END}u;
constant constexpr uint MODE_BLOCK_CAUSAL = {MASK_BLOCK_CAUSAL}u;
constant constexpr uint MODE_CHUNK        = {MASK_CHUNK}u;
constant constexpr uint MODE_DENSE        = {MASK_DENSE}u;

constant constexpr int  BC_PAD_C          = {BC_PAD_BLOCK};
constant constexpr int  ROLE_PAD_C          = {ROLE_PAD};
constant constexpr int  ROLE_CAUSAL_C       = {ROLE_CAUSAL};
constant constexpr int  ROLE_BIDIR_C        = {ROLE_BIDIR};
constant constexpr int  ROLE_PREFIX_FRAME_C = {ROLE_PREFIX_FRAME};
constant constexpr int  ROLE_NOISY_C        = {ROLE_NOISY};
constant constexpr int  ROLE_NOISY_CAUSAL_C = {ROLE_NOISY_CAUSAL};

constant constexpr uint MASK_MODE         = {spec.mask_mode}u;
constant constexpr bool HAS_EXCLUDED      = {msl_bool(spec.has_excluded)};
constant constexpr uint CHUNK_BITS        = {spec.chunk_bits}u;
constant constexpr bool DENSE_KEY_ONLY    = {msl_bool(spec.dense_key_only)};
constant constexpr bool DENSE_CAUSAL      = {msl_bool(spec.dense_causal)};
constant constexpr bool HAS_SOFTCLAMP     = {msl_bool(spec.has_softclamp)};
constant constexpr bool USE_BLOCK_TBL     = (MASK_MODE == MODE_ROW_END) || (MASK_MODE == MODE_BLOCK_CAUSAL) || (MASK_MODE == MODE_CHUNK);
constant constexpr bool HAS_RE_EXCL       = HAS_EXCLUDED && ((MASK_MODE == MODE_ROW_END) || (MASK_MODE == MODE_BLOCK_CAUSAL));

template <bool IS_V> struct Dim {{
    static constant constexpr uint EXACT = D_QK, PADDED = D_QK_PAD, STRIDE = D_QK_STRIDE, TILES = DK_QK;
}};
template <> struct Dim<true> {{
    static constant constexpr uint EXACT = D_V, PADDED = D_V_PAD, STRIDE = D_V_STRIDE, TILES = DK_V;
}};

inline uint2 sg_lane_coord(uint lane) {{
    uint quad_row = (lane / 16u) * 4u;
    uint quad_col = ((lane / 8u) % 2u) * 4u;
    uint sub_row  = (lane % 8u) / 2u;
    uint sub_col  = (lane % 2u) * 2u;
    return uint2(quad_row + sub_row, quad_col + sub_col);
}}

inline float sg_row_max(float v) {{
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}}

inline float sg_row_sum(float v) {{
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}}

inline uint lpt_q_block(uint tg_x, uint N_q, uint block_q) {{
    uint num_blocks = (N_q + block_q - 1u) / block_q;
    return (MASK_MODE != MODE_NONE) ? (num_blocks - 1u - tg_x) : tg_x;
}}

template <uint N_TILES>
inline void zero_acc(thread simdgroup_matrix<float, 8, 8> acc[N_TILES]) {{
    #pragma unroll
    for (uint i = 0; i < N_TILES; ++i)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}}

template <uint ROWS, uint TG, bool IS_V> struct TileLoad;

template <uint ROWS, uint TG>
struct TileLoad<ROWS, TG, false> {{
    static inline void run(device const T* src, ulong row_stride, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
        constexpr uint EXACT = D_QK, PADDED = D_QK_PAD, STRIDE = D_QK_STRIDE;
        {qk_load_body}
    }}
}};

template <uint ROWS, uint TG>
struct TileLoad<ROWS, TG, true> {{
    static inline void run(device const T* src, ulong row_stride, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
        constexpr uint EXACT = D_V, PADDED = D_V_PAD, STRIDE = D_V_STRIDE;
        {v_load_body}
    }}
}};

template <uint ROWS, uint TG, bool IS_V>
inline void load_tile(device const T* src, ulong row_stride, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
    TileLoad<ROWS, TG, IS_V>::run(src, row_stride, dst, base_row, max_rows, tid);
}}

template <uint BI, bool IS_V = false>
inline void load_sg_slice(
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[Dim<IS_V>::TILES],
    uint sg_row, uint off
) {{
    if (sg_row < off || sg_row >= off + BI) return;
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;
    uint local_row = sg_row - off;
    #pragma unroll
    for (uint dk = 0; dk < TILES; ++dk)
        simdgroup_load(frags[dk], smem + local_row * STRIDE + dk * 8u, STRIDE);
}}

template <uint BO, uint BI, uint TG, bool IS_V>
inline void load_sg_frags(
    device const T* src, ulong row_stride,
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[Dim<IS_V>::TILES],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;
    for (uint off = 0; off < BO; off += BI) {{
        load_tile<BI, TG, IS_V>(src, row_stride, smem, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI, IS_V>(smem, frags, sg_row, off);
        SYNC();
    }}
}}

template <uint TILES_OUT, bool IS_V>
inline void mma_nt(
    thread const simdgroup_matrix<T, 8, 8> a[Dim<IS_V>::TILES],
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> out[TILES_OUT]
) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;
    #pragma unroll
    for (uint t = 0; t < TILES_OUT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < TILES; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * STRIDE + dk * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a[dk], b_frag, acc);
        }}
        out[t] = acc;
    }}
}}

template <uint TILES_IN, uint SS, bool IS_V>
inline void mma_nn_acc(
    threadgroup T* p_smem,
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> acc[Dim<IS_V>::TILES]
) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;
    SG_SYNC();
    #pragma unroll
    for (uint t = 0; t < TILES_IN; ++t) {{
        simdgroup_matrix<T, 8, 8> p_frag;
        simdgroup_load(p_frag, p_smem + t * 8u, SS);
        #pragma unroll
        for (uint dk = 0; dk < TILES; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * STRIDE + dk * 8u, STRIDE);
            simdgroup_multiply_accumulate(acc[dk], p_frag, b_frag, acc[dk]);
        }}
    }}
    SG_SYNC();
}}

template <uint N_TILES>
inline void rescale_acc_rows(
    thread simdgroup_matrix<float, 8, 8> acc[N_TILES],
    threadgroup float* diag64, uint2 coord, uint lane, float alpha
) {{
    diag64[lane] = 0.0f;
    diag64[lane + 32u] = 0.0f;
    SG_SYNC();
    if (coord.y == 0u) diag64[coord.x * 9u] = alpha;
    SG_SYNC();

    simdgroup_matrix<float, 8, 8> diag_mat;
    simdgroup_load(diag_mat, diag64, 8);
    #pragma unroll
    for (uint i = 0; i < N_TILES; ++i) {{
        simdgroup_matrix<float, 8, 8> rescaled;
        simdgroup_multiply(rescaled, diag_mat, acc[i]);
        acc[i] = rescaled;
    }}
    SG_SYNC();
}}

template <bool IS_V>
inline void store_sg_tile(
    thread const simdgroup_matrix<float, 8, 8> acc[Dim<IS_V>::TILES],
    device T* dst, uint row_base, uint max_rows, uint2 coord, float post_scale
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT, TILES = Dim<IS_V>::TILES;
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;
    device T* row_dst = dst + (ulong)global_row * EXACT;
    #pragma unroll
    for (uint dk = 0; dk < TILES; ++dk) {{
        uint col = dk * 8u + coord.y;
        float v0 = acc[dk].thread_elements()[0] * post_scale;
        float v1 = acc[dk].thread_elements()[1] * post_scale;
        if (col < EXACT) row_dst[col] = T(v0);
        if (col + 1u < EXACT) row_dst[col + 1u] = T(v1);
    }}
}}

// score transform (folded softclamp scalars)

inline float eval_score_log2(float raw, float scale_log2e, float scale_inv_cap, float cap_log2e) {{
    return HAS_SOFTCLAMP ? (tanh(raw * scale_inv_cap) * cap_log2e) : (raw * scale_log2e);
}}

inline float eval_prob_and_sec2(float raw, float lse, float scale_log2e, float scale_inv_cap, float cap_log2e, thread float& sec2) {{
    if (HAS_SOFTCLAMP) {{
        float t = tanh(raw * scale_inv_cap);
        sec2 = 1.0f - t * t;
        return fast::exp2(fma(t, cap_log2e, -lse));
    }}
    sec2 = 1.0f;
    return fast::exp2(fma(raw, scale_log2e, -lse));
}}

// unified transfusion mask metadata & pair evaluation (exact parity with Triton / FlexAttention)

struct QMeta {{
    int re;
    int bi;
    bool ex;
    int ci;
    int ro;
    ulong lo;
    ulong hi;
}};

struct KMeta {{
    int bi;
    bool ex;
    int ci;
    int ro;
    ulong tlo;
    ulong thi;
}};

inline QMeta load_q_meta(
    bool valid, uint gq, uint q_offset, ulong b_q, ulong b_k, ulong b_c,
    device const int* row_end, device const int* noisy_blk, device const uchar* excl,
    device const int* chunk_id, device const int* role,
    device const ulong* chunk_mask_lo, device const ulong* chunk_mask_hi,
    bool load_bits
) {{
    QMeta m;
    m.re = (valid && ((MASK_MODE == MODE_ROW_END) || (MASK_MODE == MODE_BLOCK_CAUSAL))) ? row_end[b_q + gq] : 0;
    m.bi = (valid && (MASK_MODE == MODE_BLOCK_CAUSAL)) ? noisy_blk[b_k + gq + q_offset] : -1;
    m.ex = (valid && HAS_RE_EXCL) ? (excl[b_k + gq + q_offset] != 0) : false;
    m.ci = (valid && (MASK_MODE == MODE_CHUNK)) ? chunk_id[b_k + gq + q_offset] : 0;
    m.ro = (valid && (MASK_MODE == MODE_CHUNK)) ? role[b_k + gq + q_offset] : 0;
    uint qi_s = (uint)max(m.ci, 0);
    m.lo = (valid && load_bits && (MASK_MODE == MODE_CHUNK) && (CHUNK_BITS >= 64u)) ? chunk_mask_lo[b_c + qi_s] : 0ul;
    m.hi = (valid && load_bits && (MASK_MODE == MODE_CHUNK) && (CHUNK_BITS == 128u)) ? chunk_mask_hi[b_c + qi_s] : 0ul;
    return m;
}}

inline KMeta load_k_meta(
    bool valid, uint gk, ulong b_k, ulong b_c,
    device const int* noisy_blk, device const uchar* excl,
    device const int* chunk_id, device const int* role,
    device const ulong* chunk_mask_t_lo, device const ulong* chunk_mask_t_hi,
    bool load_bits
) {{
    KMeta m;
    m.bi  = (valid && (MASK_MODE == MODE_BLOCK_CAUSAL)) ? noisy_blk[b_k + gk] : -1;
    m.ex  = (valid && HAS_RE_EXCL) ? (excl[b_k + gk] != 0) : false;
    m.ci  = (valid && (MASK_MODE == MODE_CHUNK)) ? chunk_id[b_k + gk] : 0;
    m.ro  = (valid && (MASK_MODE == MODE_CHUNK)) ? role[b_k + gk] : 0;
    uint kj_s = (uint)max(m.ci, 0);
    m.tlo = (valid && load_bits && (MASK_MODE == MODE_CHUNK) && (CHUNK_BITS >= 64u)) ? chunk_mask_t_lo[b_c + kj_s] : 0ul;
    m.thi = (valid && load_bits && (MASK_MODE == MODE_CHUNK) && (CHUNK_BITS == 128u)) ? chunk_mask_t_hi[b_c + kj_s] : 0ul;
    return m;
}}

inline void load_k_meta_smem(
    uint tid, uint k_start, uint N_k, ulong b_k,
    device const int* noisy_blk, device const uchar* excl, device const int* chunk_id, device const int* role,
    threadgroup int* smem_a, threadgroup int* smem_b, threadgroup uchar* smem_ex
) {{
    uint gk = k_start + tid;
    bool ok = (gk < N_k);
    if (MASK_MODE == MODE_BLOCK_CAUSAL) smem_a[tid] = ok ? noisy_blk[b_k + gk] : -1;
    if (HAS_RE_EXCL) smem_ex[tid] = ok ? excl[b_k + gk] : 0;
    if (MASK_MODE == MODE_CHUNK) {{
        smem_a[tid] = ok ? chunk_id[b_k + gk] : 0;
        smem_b[tid] = ok ? role[b_k + gk] : 0;
    }}
}}

inline void load_q_meta_smem(
    uint tid, uint q_start, uint N_q, uint q_offset, ulong b_q, ulong b_k,
    device const int* row_end, device const int* noisy_blk, device const uchar* excl, device const int* chunk_id, device const int* role,
    threadgroup int* smem_a, threadgroup int* smem_b, threadgroup uchar* smem_ex
) {{
    uint gq = q_start + tid;
    bool ok = (gq < N_q);
    if ((MASK_MODE == MODE_ROW_END) || (MASK_MODE == MODE_BLOCK_CAUSAL)) smem_a[tid] = ok ? row_end[b_q + gq] : 0;
    if (MASK_MODE == MODE_BLOCK_CAUSAL) smem_b[tid] = ok ? noisy_blk[b_k + gq + q_offset] : -1;
    if (HAS_RE_EXCL) smem_ex[tid] = ok ? excl[b_k + gq + q_offset] : 0;
    if (MASK_MODE == MODE_CHUNK) {{
        smem_a[tid] = ok ? chunk_id[b_k + gq + q_offset] : 0;
        smem_b[tid] = ok ? role[b_k + gq + q_offset] : 0;
    }}
}}

inline bool eval_structured_pair(
    uint q_pos, uint k_pos, uint q_offset,
    QMeta qm, KMeta km, bool k_stationary,
    device const uchar* chunk_attn, uint b, uint chunk_stride
) {{
    const uint q_g = q_pos + q_offset;

    if (MASK_MODE == MODE_ROW_END) {{
        bool allow = ((int)k_pos < qm.re);
        if (HAS_EXCLUDED)
            allow = (allow && !(qm.ex || km.ex)) || (qm.ex && (q_g == k_pos));
        return allow;
    }}

    if (MASK_MODE == MODE_BLOCK_CAUSAL) {{
        bool allow = ((int)k_pos < qm.re) || ((qm.bi >= 0) && (qm.bi == km.bi)) || ((qm.bi == BC_PAD_C) && (q_g == k_pos));
        if (HAS_EXCLUDED)
            allow = (allow && !(qm.ex || km.ex)) || (qm.ex && (q_g == k_pos));
        return allow;
    }}

    // MODE_CHUNK
    if (qm.ro == ROLE_PAD_C) return (q_g == k_pos);
    if (km.ro == ROLE_PAD_C) return false;

    const bool q_noisy = (qm.ro == ROLE_NOISY_C) || (qm.ro == ROLE_NOISY_CAUSAL_C);
    const bool k_noisy = (km.ro == ROLE_NOISY_C) || (km.ro == ROLE_NOISY_CAUSAL_C);
    const bool same = (qm.ci == km.ci);

    const uint qi_s = (uint)max(qm.ci, 0), kj_s = (uint)max(km.ci, 0);
    const ulong slo = k_stationary ? km.tlo : qm.lo;
    const ulong shi = k_stationary ? km.thi : qm.hi;
    bool cross;
    if (CHUNK_BITS == 64u) {{
        uint other = k_stationary ? qi_s : kj_s;
        cross = ((slo >> (ulong)other) & 1ul) != 0ul;
    }} else if (CHUNK_BITS == 128u) {{
        uint other = k_stationary ? qi_s : kj_s;
        cross = (other < 64u) ? (((slo >> (ulong)other) & 1ul) != 0ul) : (((shi >> (ulong)(other - 64u)) & 1ul) != 0ul);
    }} else {{
        ulong ca_off = (ulong)b * ((ulong)chunk_stride * chunk_stride) + (ulong)qi_s * chunk_stride + kj_s;
        cross = chunk_attn[ca_off] != 0;
    }}

    if (q_noisy) {{
        if (k_noisy) return same && cross && ((qm.ro == ROLE_NOISY_C) || (k_pos <= q_g));
        if (same) return (km.ro == ROLE_PREFIX_FRAME_C) && cross;
        return cross;
    }}
    if (k_noisy) return false;
    if (same) return cross && (((qm.ro == ROLE_BIDIR_C) && (km.ro == ROLE_BIDIR_C)) || (k_pos <= q_g));
    return cross;
}}

// launch config & iteration helpers

struct LaunchCfg {{
    uint N_q, N_k, H_q, H_kv;
    ulong mask_sb, mask_sh, mask_sq;
    uint chunk_stride;
    uint num_m, num_n, q_offset;
    int causal_offset;
}};

inline LaunchCfg unpack_cfg(ulong4 dims, ulong4 mask_cfg, ulong4 aux_cfg) {{
    uint N_q = (uint)dims.x, N_k = (uint)dims.y;
    return {{
        N_q, N_k, (uint)dims.z, (uint)dims.w,
        mask_cfg.x, mask_cfg.y, mask_cfg.z, (uint)mask_cfg.w,
        (uint)aux_cfg.x, (uint)aux_cfg.y, (uint)aux_cfg.z,
        (int)N_k - (int)N_q
    }};
}}

inline bool eval_dense_pair(
    uint q_pos, uint k_pos, LaunchCfg cfg,
    device const uchar* dense_mask, uint b, uint head_q
) {{
    if (q_pos >= cfg.N_q || k_pos >= cfg.N_k) return false;
    if (DENSE_CAUSAL && (int)k_pos > (int)q_pos + cfg.causal_offset) return false;
    if (DENSE_KEY_ONLY) return dense_mask[(ulong)b * cfg.N_k + k_pos] != 0;
    return dense_mask[(ulong)b * cfg.mask_sb + (ulong)head_q * cfg.mask_sh + (ulong)q_pos * cfg.mask_sq + k_pos] != 0;
}}

inline bool is_interior_tile(bool is_tbl_full, uint q_end, uint k_end, uint q_start, LaunchCfg cfg) {{
    return USE_BLOCK_TBL
        ? is_tbl_full
        : ((MASK_MODE == MODE_NONE || MASK_MODE == MODE_CAUSAL)
            && (q_end <= cfg.N_q) && (k_end <= cfg.N_k)
            && (MASK_MODE == MODE_NONE || ((int)k_end - 1 <= (int)q_start + cfg.causal_offset)));
}}

inline bool eval_pair_q_outer(
    bool interior, bool q_in, uint q_row, uint gk, uint c, LaunchCfg cfg,
    QMeta qm, threadgroup const int* smem_k_a, threadgroup const int* smem_k_b, threadgroup const uchar* smem_k_ex,
    device const uchar* chunk_attn, device const uchar* dense_mask, uint b, uint head_q
) {{
    if (interior) return true;
    if (!q_in || gk >= cfg.N_k) return false;
    if (MASK_MODE == MODE_NONE) return true;
    if (MASK_MODE == MODE_CAUSAL) return ((int)gk <= (int)q_row + cfg.causal_offset);
    if (USE_BLOCK_TBL) {{
        KMeta km = {{
            (MASK_MODE == MODE_BLOCK_CAUSAL) ? smem_k_a[c] : -1,
            HAS_RE_EXCL ? (smem_k_ex[c] != 0) : false,
            (MASK_MODE == MODE_CHUNK) ? smem_k_a[c] : 0,
            (MASK_MODE == MODE_CHUNK) ? smem_k_b[c] : 0,
            0ul, 0ul
        }};
        return eval_structured_pair(q_row, gk, cfg.q_offset, qm, km, false, chunk_attn, b, cfg.chunk_stride);
    }}
    return eval_dense_pair(q_row, gk, cfg, dense_mask, b, head_q);
}}

inline bool eval_pair_k_outer(
    bool interior, bool k_in, uint gq, uint k_row, uint c, LaunchCfg cfg,
    KMeta km, threadgroup const int* smem_q_a, threadgroup const int* smem_q_b, threadgroup const uchar* smem_q_ex,
    device const uchar* chunk_attn, device const uchar* dense_mask, uint b, uint head_q
) {{
    if (interior) return true;
    if (!k_in || gq >= cfg.N_q) return false;
    if (MASK_MODE == MODE_NONE) return true;
    if (MASK_MODE == MODE_CAUSAL) return ((int)k_row <= (int)gq + cfg.causal_offset);
    if (USE_BLOCK_TBL) {{
        QMeta qm = {{
            ((MASK_MODE == MODE_ROW_END) || (MASK_MODE == MODE_BLOCK_CAUSAL)) ? smem_q_a[c] : 0,
            (MASK_MODE == MODE_BLOCK_CAUSAL) ? smem_q_b[c] : -1,
            HAS_RE_EXCL ? (smem_q_ex[c] != 0) : false,
            (MASK_MODE == MODE_CHUNK) ? smem_q_a[c] : 0,
            (MASK_MODE == MODE_CHUNK) ? smem_q_b[c] : 0,
            0ul, 0ul
        }};
        return eval_structured_pair(gq, k_row, cfg.q_offset, qm, km, true, chunk_attn, b, cfg.chunk_stride);
    }}
    return eval_dense_pair(gq, k_row, cfg, dense_mask, b, head_q);
}}

inline uint q_outer_iters(uint q_start, uint bo, uint bi, LaunchCfg cfg, uint n_full, uint n_part) {{
    if (USE_BLOCK_TBL) return n_full + n_part;
    uint k_end = (MASK_MODE == MODE_CAUSAL || (MASK_MODE == MODE_DENSE && DENSE_CAUSAL))
        ? (uint)max(0, min((int)cfg.N_k, (int)min(q_start + bo, cfg.N_q) + cfg.causal_offset))
        : cfg.N_k;
    return (k_end + bi - 1u) / bi;
}}

inline uint k_outer_q_lo(uint k_start, uint bi, int causal_offset) {{
    return (MASK_MODE == MODE_CAUSAL || (MASK_MODE == MODE_DENSE && DENSE_CAUSAL))
        ? (uint)((max(0, (int)k_start - causal_offset) / (int)bi) * (int)bi)
        : 0u;
}}

inline uint tbl_iter_start(
    uint iter, uint n_full, uint base_direct, uint bi, ulong tbl_off,
    device const int* full_idx, device const int* part_idx
) {{
    return USE_BLOCK_TBL
        ? ((uint)((iter < n_full) ? full_idx[tbl_off + iter] : part_idx[tbl_off + (iter - n_full)]) * bi)
        : (base_direct + iter * bi);
}}

// block-sparse table builder kernels (1 simdgroup = 32 lanes per outer block, O(1) tile fast-path + smem cache)

template <bool K_OUTER>
inline void build_block_table_impl(
    device const int* row_end, device const int* noisy_blk,
    device const uchar* excl, device const int* chunk_id,
    device const int* role, device const uchar* chunk_attn,
    device const ulong* mask_lo, device const ulong* mask_hi,
    device int* full_idx, device int* full_cnt_out,
    device int* part_idx, device int* part_cnt_out,
    threadgroup int* out_a, threadgroup int* out_b, threadgroup uchar* out_ex,
    threadgroup ulong* out_lo, threadgroup ulong* out_hi,
    threadgroup int* in_a, threadgroup int* in_b, threadgroup uchar* in_ex,
    ulong4 dims, ulong4 extra, uint3 tg, uint lane
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, BM = (uint)dims.z, BN = (uint)dims.w;
    const uint num_m = (uint)extra.x, num_n = (uint)extra.y, chunk_stride = (uint)extra.z, q_offset = (uint)extra.w;
    const uint outer_blk = tg.x, b = tg.z;
    const uint outer_len = K_OUTER ? N_k : N_q, inner_len = K_OUTER ? N_q : N_k;
    const uint B_OUT = K_OUTER ? BN : BM, B_IN = K_OUTER ? BM : BN;
    const uint num_out = K_OUTER ? num_n : num_m, num_in = K_OUTER ? num_m : num_n;
    const uint out_start = outer_blk * B_OUT;
    if (out_start >= outer_len) return;

    const uint out_end = min(out_start + B_OUT, outer_len);
    const uint out_cnt = out_end - out_start;
    const bool out_full_in = (out_start + B_OUT <= outer_len);
    const ulong b_q = (ulong)b * N_q, b_k = (ulong)b * N_k, b_c = (ulong)b * chunk_stride;
    const ulong base = ((ulong)b * num_out + outer_blk) * num_in;

    int o_a_min = 2147483647, o_a_max = -2147483648;
    int o_b_min = 2147483647, o_b_max = -2147483648;
    bool o_ex_any = false;

    for (uint i = lane; i < out_cnt; i += 32u) {{
        uint g = out_start + i;
        if (!K_OUTER) {{
            QMeta qm = load_q_meta(true, g, q_offset, b_q, b_k, b_c, row_end, noisy_blk, excl, chunk_id, role, mask_lo, mask_hi, true);
            int a_v = (MASK_MODE == MODE_CHUNK) ? qm.ci : qm.re;
            int b_v = (MASK_MODE == MODE_CHUNK) ? qm.ro : qm.bi;
            out_a[i] = a_v; out_b[i] = b_v; out_ex[i] = qm.ex ? 1 : 0;
            out_lo[i] = qm.lo; out_hi[i] = qm.hi;
            o_a_min = min(o_a_min, a_v); o_a_max = max(o_a_max, a_v);
            o_b_min = min(o_b_min, b_v); o_b_max = max(o_b_max, b_v);
            o_ex_any = o_ex_any || qm.ex;
        }} else {{
            KMeta km = load_k_meta(true, g, b_k, b_c, noisy_blk, excl, chunk_id, role, mask_lo, mask_hi, true);
            int a_v = (MASK_MODE == MODE_CHUNK) ? km.ci : km.bi;
            int b_v = (MASK_MODE == MODE_CHUNK) ? km.ro : 0;
            out_a[i] = a_v; out_b[i] = b_v; out_ex[i] = km.ex ? 1 : 0;
            out_lo[i] = km.tlo; out_hi[i] = km.thi;
            o_a_min = min(o_a_min, a_v); o_a_max = max(o_a_max, a_v);
            o_b_min = min(o_b_min, b_v); o_b_max = max(o_b_max, b_v);
            o_ex_any = o_ex_any || km.ex;
        }}
    }}
    SG_SYNC();
    o_a_min = simd_min(o_a_min); o_a_max = simd_max(o_a_max);
    o_b_min = simd_min(o_b_min); o_b_max = simd_max(o_b_max);
    o_ex_any = simd_any(o_ex_any);
    const bool o_uniform = (o_a_min == o_a_max) && (o_b_min == o_b_max);

    uint full_cnt = 0u, part_cnt = 0u;

    for (uint in_blk = 0u; in_blk < num_in; ++in_blk) {{
        const uint in_start = in_blk * B_IN, in_end = min(in_start + B_IN, inner_len);
        const uint in_cnt = in_end - in_start;
        const uint q_start = K_OUTER ? in_start : out_start, q_end = K_OUTER ? in_end : out_end;
        const uint k_start = K_OUTER ? out_start : in_start, k_end = K_OUTER ? out_end : in_end;
        const bool tile_full_in = out_full_in && (in_start + B_IN <= inner_len);

        int i_a_min = 2147483647, i_a_max = -2147483648;
        int i_b_min = 2147483647, i_b_max = -2147483648;
        bool i_ex_any = false;

        if (lane < in_cnt) {{
            uint g = in_start + lane;
            if (!K_OUTER) {{
                int a_v = (MASK_MODE == MODE_CHUNK) ? chunk_id[b_k + g] : ((MASK_MODE == MODE_BLOCK_CAUSAL) ? noisy_blk[b_k + g] : 0);
                int b_v = (MASK_MODE == MODE_CHUNK) ? role[b_k + g] : 0;
                uchar ex_v = HAS_RE_EXCL ? excl[b_k + g] : 0;
                in_a[lane] = a_v; in_b[lane] = b_v; in_ex[lane] = ex_v;
                i_a_min = a_v; i_a_max = a_v; i_b_min = b_v; i_b_max = b_v; i_ex_any = (ex_v != 0);
            }} else {{
                int a_v = (MASK_MODE == MODE_CHUNK) ? chunk_id[b_k + g + q_offset] : row_end[b_q + g];
                int b_v = (MASK_MODE == MODE_CHUNK) ? role[b_k + g + q_offset] : ((MASK_MODE == MODE_BLOCK_CAUSAL) ? noisy_blk[b_k + g + q_offset] : -1);
                uchar ex_v = HAS_RE_EXCL ? excl[b_k + g + q_offset] : 0;
                in_a[lane] = a_v; in_b[lane] = b_v; in_ex[lane] = ex_v;
                i_a_min = a_v; i_a_max = a_v; i_b_min = b_v; i_b_max = b_v; i_ex_any = (ex_v != 0);
            }}
        }}
        SG_SYNC();
        i_a_min = simd_min(i_a_min); i_a_max = simd_max(i_a_max);
        i_b_min = simd_min(i_b_min); i_b_max = simd_max(i_b_max);
        i_ex_any = simd_any(i_ex_any);

        // O(1) fast-path classification (state: 0=empty, 1=partial, 2=full, 3=need_exact)
        int state = 3;
        const bool no_self_overlap = (k_start >= q_end + q_offset) || (k_end <= q_start + q_offset);

        if (MASK_MODE == MODE_ROW_END) {{
            int r_min = K_OUTER ? i_a_min : o_a_min;
            int r_max = K_OUTER ? i_a_max : o_a_max;
            bool q_has_ex = K_OUTER ? i_ex_any : o_ex_any;
            bool k_has_ex = K_OUTER ? o_ex_any : i_ex_any;
            if (((int)k_start >= r_max) && (!q_has_ex || no_self_overlap)) {{
                state = 0;
            }} else if (tile_full_in && ((int)k_end <= r_min) && !q_has_ex && !k_has_ex) {{
                state = 2;
            }}
        }} else if (MASK_MODE == MODE_BLOCK_CAUSAL) {{
            int r_min  = K_OUTER ? i_a_min : o_a_min;
            int r_max  = K_OUTER ? i_a_max : o_a_max;
            int qb_min = K_OUTER ? i_b_min : o_b_min;
            int qb_max = K_OUTER ? i_b_max : o_b_max;
            int kb_min = K_OUTER ? o_a_min : i_a_min;
            int kb_max = K_OUTER ? o_a_max : i_a_max;
            bool q_has_ex = K_OUTER ? i_ex_any : o_ex_any;
            bool k_has_ex = K_OUTER ? o_ex_any : i_ex_any;
            bool no_noisy_match = (qb_max < 0) || (kb_max < 0) || (kb_max < qb_min) || (kb_min > qb_max);
            bool no_pad_self = (qb_min > BC_PAD_C) || no_self_overlap;
            bool no_ex_self = !q_has_ex || no_self_overlap;
            bool same_noisy_blk = (qb_min >= 0) && (qb_min == qb_max) && (kb_min == qb_min) && (kb_max == qb_min);
            if (((int)k_start >= r_max) && no_noisy_match && no_pad_self && no_ex_self) {{
                state = 0;
            }} else if (tile_full_in && !q_has_ex && !k_has_ex && (qb_min > BC_PAD_C) && (((int)k_end <= r_min) || same_noisy_blk)) {{
                state = 2;
            }}
        }} else {{
            // MODE_CHUNK uniform fast-path
            if (o_uniform && (i_a_min == i_a_max) && (i_b_min == i_b_max)) {{
                int qc0 = K_OUTER ? i_a_min : o_a_min;
                int qr0 = K_OUTER ? i_b_min : o_b_min;
                int kc0 = K_OUTER ? o_a_min : i_a_min;
                int kr0 = K_OUTER ? o_b_min : i_b_min;
                if (qr0 == ROLE_PAD_C) {{
                    state = no_self_overlap ? 0 : 1;
                }} else if (kr0 == ROLE_PAD_C) {{
                    state = 0;
                }} else {{
                    uint qi_s = (uint)max(qc0, 0), kj_s = (uint)max(kc0, 0);
                    ulong ca_off = (ulong)b * ((ulong)chunk_stride * chunk_stride) + (ulong)qi_s * chunk_stride + kj_s;
                    bool cross = (chunk_attn[ca_off] != 0);
                    bool q_noisy = (qr0 == ROLE_NOISY_C) || (qr0 == ROLE_NOISY_CAUSAL_C);
                    bool k_noisy = (kr0 == ROLE_NOISY_C) || (kr0 == ROLE_NOISY_CAUSAL_C);
                    if (qc0 != kc0) {{
                        state = (k_noisy || !cross) ? 0 : (tile_full_in ? 2 : 1);
                    }} else if (!cross) {{
                        state = 0;
                    }} else if (q_noisy && !k_noisy) {{
                        state = (kr0 == ROLE_PREFIX_FRAME_C) ? (tile_full_in ? 2 : 1) : 0;
                    }} else if (!q_noisy && k_noisy) {{
                        state = 0;
                    }} else if ((qr0 == ROLE_NOISY_C) || (qr0 == ROLE_BIDIR_C && kr0 == ROLE_BIDIR_C)) {{
                        state = tile_full_in ? 2 : 1;
                    }} else if (k_start > (q_end - 1u + q_offset)) {{
                        state = 0;
                    }} else if (tile_full_in && (k_end - 1u <= q_start + q_offset)) {{
                        state = 2;
                    }} else {{
                        state = 1;
                    }}
                }}
            }}
        }}

        if (state == 3) {{
            const uint k_len_b = k_end - k_start;
            const uint total = (q_end - q_start) * k_len_b;
            bool local_any = false, local_all = tile_full_in;

            for (uint idx = lane; idx < total; idx += 32u) {{
                uint qr_i = idx / k_len_b, kr_i = idx - qr_i * k_len_b;
                uint gq = q_start + qr_i, gk = k_start + kr_i;
                QMeta qm;
                KMeta km;
                if (!K_OUTER) {{
                    qm = {{ (MASK_MODE == MODE_CHUNK) ? 0 : out_a[qr_i], (MASK_MODE == MODE_BLOCK_CAUSAL) ? out_b[qr_i] : -1, out_ex[qr_i] != 0, (MASK_MODE == MODE_CHUNK) ? out_a[qr_i] : 0, (MASK_MODE == MODE_CHUNK) ? out_b[qr_i] : 0, out_lo[qr_i], out_hi[qr_i] }};
                    km = {{ (MASK_MODE == MODE_BLOCK_CAUSAL) ? in_a[kr_i] : -1, in_ex[kr_i] != 0, (MASK_MODE == MODE_CHUNK) ? in_a[kr_i] : 0, (MASK_MODE == MODE_CHUNK) ? in_b[kr_i] : 0, 0ul, 0ul }};
                }} else {{
                    qm = {{ (MASK_MODE == MODE_CHUNK) ? 0 : in_a[qr_i], (MASK_MODE == MODE_BLOCK_CAUSAL) ? in_b[qr_i] : -1, in_ex[qr_i] != 0, (MASK_MODE == MODE_CHUNK) ? in_a[qr_i] : 0, (MASK_MODE == MODE_CHUNK) ? in_b[qr_i] : 0, 0ul, 0ul }};
                    km = {{ (MASK_MODE == MODE_BLOCK_CAUSAL) ? out_a[kr_i] : -1, out_ex[kr_i] != 0, (MASK_MODE == MODE_CHUNK) ? out_a[kr_i] : 0, (MASK_MODE == MODE_CHUNK) ? out_b[kr_i] : 0, out_lo[kr_i], out_hi[kr_i] }};
                }}
                bool ok = eval_structured_pair(gq, gk, q_offset, qm, km, K_OUTER, chunk_attn, b, chunk_stride);
                local_any = local_any || ok;
                local_all = local_all && ok;
            }}

            bool any_v = simd_any(local_any), all_v = simd_all(local_all);
            state = all_v ? 2 : (any_v ? 1 : 0);
        }}

        if (lane == 0u) {{
            if (state == 2)      full_idx[base + full_cnt++] = (int)in_blk;
            else if (state == 1) part_idx[base + part_cnt++] = (int)in_blk;
        }}
    }}

    if (lane == 0u) {{
        ulong cnt_off = (ulong)b * num_out + outer_blk;
        full_cnt_out[cnt_off] = (int)full_cnt;
        part_cnt_out[cnt_off] = (int)part_cnt;
    }}
}}

kernel void build_kv_block_table(
    device const int* row_end [[buffer(0)]], device const int* noisy_blk [[buffer(1)]],
    device const uchar* excl [[buffer(2)]], device const int* chunk_id [[buffer(3)]],
    device const int* role [[buffer(4)]], device const uchar* chunk_attn [[buffer(5)]],
    device const ulong* chunk_mask_lo [[buffer(6)]], device const ulong* chunk_mask_hi [[buffer(7)]],
    device int* kv_full_idx [[buffer(8)]], device int* kv_full_cnt [[buffer(9)]],
    device int* kv_part_idx [[buffer(10)]], device int* kv_part_cnt [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]], constant ulong4& extra [[buffer(13)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup int out_a[64];
    threadgroup int out_b[64];
    threadgroup uchar out_ex[64];
    threadgroup ulong out_lo[64];
    threadgroup ulong out_hi[64];
    threadgroup int in_a[32];
    threadgroup int in_b[32];
    threadgroup uchar in_ex[32];

    build_block_table_impl<false>(
        row_end, noisy_blk, excl, chunk_id, role, chunk_attn, chunk_mask_lo, chunk_mask_hi,
        kv_full_idx, kv_full_cnt, kv_part_idx, kv_part_cnt,
        out_a, out_b, out_ex, out_lo, out_hi, in_a, in_b, in_ex,
        dims, extra, tg, lane
    );
}}

kernel void build_q_block_table(
    device const int* row_end [[buffer(0)]], device const int* noisy_blk [[buffer(1)]],
    device const uchar* excl [[buffer(2)]], device const int* chunk_id [[buffer(3)]],
    device const int* role [[buffer(4)]], device const uchar* chunk_attn [[buffer(5)]],
    device const ulong* chunk_mask_t_lo [[buffer(6)]], device const ulong* chunk_mask_t_hi [[buffer(7)]],
    device int* q_full_idx [[buffer(8)]], device int* q_full_cnt [[buffer(9)]],
    device int* q_part_idx [[buffer(10)]], device int* q_part_cnt [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]], constant ulong4& extra [[buffer(13)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup int out_a[64];
    threadgroup int out_b[64];
    threadgroup uchar out_ex[64];
    threadgroup ulong out_lo[64];
    threadgroup ulong out_hi[64];
    threadgroup int in_a[32];
    threadgroup int in_b[32];
    threadgroup uchar in_ex[32];

    build_block_table_impl<true>(
        row_end, noisy_blk, excl, chunk_id, role, chunk_attn, chunk_mask_t_lo, chunk_mask_t_hi,
        q_full_idx, q_full_cnt, q_part_idx, q_part_cnt,
        out_a, out_b, out_ex, out_lo, out_hi, in_a, in_b, in_ex,
        dims, extra, tg, lane
    );
}}

// forward kernel: FA4 conditional rescaling (tau = 8 in log2), block-sparse full/partial split, strided qkv

kernel void flash_fwd(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device T* O [[buffer(3)]], device float* L [[buffer(4)]],
    device const uchar* dense_mask [[buffer(5)]],
    device const int* row_end [[buffer(6)]], device const int* noisy_blk [[buffer(7)]],
    device const uchar* excl [[buffer(8)]], device const int* chunk_id [[buffer(9)]],
    device const int* role [[buffer(10)]], device const uchar* chunk_attn [[buffer(11)]],
    device const ulong* chunk_mask_lo [[buffer(12)]], device const ulong* chunk_mask_hi [[buffer(13)]],
    device const int* kv_full_idx [[buffer(14)]], device const int* kv_full_cnt [[buffer(15)]],
    device const int* kv_part_idx [[buffer(16)]], device const int* kv_part_cnt [[buffer(17)]],
    constant ulong4& dims [[buffer(18)]], constant ulong4& mask_cfg [[buffer(19)]],
    constant ulong4& aux_cfg [[buffer(20)]], constant float4& f_cfg [[buffer(21)]],
    constant ulong4& q_strides [[buffer(22)]], constant ulong4& k_strides [[buffer(23)]],
    constant ulong4& v_strides [[buffer(24)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const LaunchCfg cfg = unpack_cfg(dims, mask_cfg, aux_cfg);
    const float scale_log2e = f_cfg.x, scale_inv_cap = f_cfg.y, cap_log2e = f_cfg.z;

    const uint q_blk = lpt_q_block(tg.x, cfg.N_q, FWD_BO), q_start = q_blk * FWD_BO;
    if (q_start >= cfg.N_q) return;

    const uint head_q = tg.y, b = tg.z, head_kv = head_q / (cfg.H_q / cfg.H_kv);
    const ulong q_off = (ulong)(b * cfg.H_q + head_q) * cfg.N_q;
    device T* O_ptr = O + q_off * D_V;
    device float* L_ptr = L + q_off;

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const bool q_in = (q_row < cfg.N_q);

    simdgroup_matrix<float, 8, 8> o_frag[DK_V];
    zero_acc<DK_V>(o_frag);

    const ulong tbl_row = ((ulong)b * cfg.num_m + q_blk) * cfg.num_n;
    const uint n_full = USE_BLOCK_TBL ? (uint)kv_full_cnt[(ulong)b * cfg.num_m + q_blk] : 0u;
    const uint n_part = USE_BLOCK_TBL ? (uint)kv_part_cnt[(ulong)b * cfg.num_m + q_blk] : 0u;
    const uint n_iters = q_outer_iters(q_start, FWD_BO, FWD_BI, cfg, n_full, n_part);

    if (n_iters == 0u) {{
        if (coord.y == 0u && q_in) L_ptr[q_row] = INFINITY;
        store_sg_tile<true>(o_frag, O_ptr, q_start + sg * 8u, cfg.N_q, coord, 0.0f);
        return;
    }}

    device const T* Q_ptr = Q + (ulong)b * q_strides.x + (ulong)head_q * q_strides.y;
    device const T* K_ptr = K + (ulong)b * k_strides.x + (ulong)head_kv * k_strides.y;
    device const T* V_ptr = V + (ulong)b * v_strides.x + (ulong)head_kv * v_strides.y;

    alignas(16) threadgroup T smem_a[FWD_BI * (FWD_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[FWD_ALIAS ? 1 : FWD_BI * D_V_STRIDE];
    threadgroup T* smem_v = FWD_ALIAS ? smem_a : smem_b;
    threadgroup int smem_k_a[USE_BLOCK_TBL ? FWD_BI : 1];
    threadgroup int smem_k_b[(MASK_MODE == MODE_CHUNK) ? FWD_BI : 1];
    threadgroup uchar smem_k_ex[HAS_RE_EXCL ? FWD_BI : 1];
    threadgroup union {{ T probs[8 * FWD_SS]; float diag[64]; }} sg_scratch[FWD_NSG];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK];
    load_sg_frags<FWD_BO, FWD_BI, FWD_TG, false>(Q_ptr, q_strides.z, smem_a, q_frag, q_start, cfg.N_q, sg, tid);

    float run_max = -INFINITY, run_sum = 0.0f;
    threadgroup T* p_row = sg_scratch[sg].probs + coord.x * FWD_SS + coord.y;

    const ulong b_q = (ulong)b * cfg.N_q, b_k = (ulong)b * cfg.N_k, b_c = (ulong)b * cfg.chunk_stride;
    const QMeta qm = load_q_meta(q_in, q_row, cfg.q_offset, b_q, b_k, b_c, row_end, noisy_blk, excl, chunk_id, role, chunk_mask_lo, chunk_mask_hi, true);

    for (uint iter = 0u; iter < n_iters; ++iter) {{
        const bool is_tbl_full = USE_BLOCK_TBL && (iter < n_full);
        const uint k_start = tbl_iter_start(iter, n_full, 0u, FWD_BI, tbl_row, kv_full_idx, kv_part_idx);

        load_tile<FWD_BI, FWD_TG, false>(K_ptr, k_strides.z, smem_a, k_start, cfg.N_k, tid);
        if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG, true>(V_ptr, v_strides.z, smem_v, k_start, cfg.N_k, tid);
        if (USE_BLOCK_TBL && !is_tbl_full && tid < FWD_BI)
            load_k_meta_smem(tid, k_start, cfg.N_k, b_k, noisy_blk, excl, chunk_id, role, smem_k_a, smem_k_b, smem_k_ex);
        SYNC();

        simdgroup_matrix<float, 8, 8> s_frag[FWD_BT];
        mma_nt<FWD_BT, false>(q_frag, smem_a, s_frag);

        if (FWD_ALIAS) {{
            SYNC();
            load_tile<FWD_BI, FWD_TG, true>(V_ptr, v_strides.z, smem_v, k_start, cfg.N_k, tid);
        }}

        const bool interior = is_interior_tile(is_tbl_full, q_start + FWD_BO, k_start + FWD_BI, q_start, cfg);
        const bool fast_path = interior && !HAS_SOFTCLAMP;

        float local_max = -INFINITY;
        float tile_scores[FWD_BT * 2];

        if (fast_path) {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t)
                local_max = max(local_max, max(s_frag[t].thread_elements()[0], s_frag[t].thread_elements()[1]));
            local_max *= scale_log2e;
        }} else {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    bool ok = eval_pair_q_outer(interior, q_in, q_row, k_start + c, c, cfg, qm, smem_k_a, smem_k_b, smem_k_ex, chunk_attn, dense_mask, b, head_q);
                    if (!ok) {{
                        tile_scores[t * 2u + e] = -INFINITY;
                        continue;
                    }}
                    float sc = eval_score_log2(s_frag[t].thread_elements()[e], scale_log2e, scale_inv_cap, cap_log2e);
                    tile_scores[t * 2u + e] = sc;
                    local_max = max(local_max, sc);
                }}
            }}
        }}

        const float tile_max = sg_row_max(local_max);
        const float cand_max = max(run_max, tile_max);
        const bool need_rescale = simd_any(run_max != -INFINITY && (cand_max - run_max) > 8.0f);

        if (need_rescale) {{
            float alpha = (run_max == -INFINITY || cand_max == run_max) ? 1.0f : fast::exp2(run_max - cand_max);
            rescale_acc_rows<DK_V>(o_frag, sg_scratch[sg].diag, coord, lane, alpha);
            run_sum *= alpha;
            run_max = cand_max;
        }} else if (run_max == -INFINITY && tile_max > -INFINITY) {{
            run_max = tile_max;
        }}

        float local_sum = 0.0f;
        if (fast_path) {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                float p0 = fast::exp2(fma(s_frag[t].thread_elements()[0], scale_log2e, -run_max));
                float p1 = fast::exp2(fma(s_frag[t].thread_elements()[1], scale_log2e, -run_max));
                p_row[t * 8u] = T(p0);
                p_row[t * 8u + 1u] = T(p1);
                local_sum += p0 + p1;
            }}
        }} else {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    float sc = tile_scores[t * 2u + e];
                    float prob = (sc > -INFINITY) ? fast::exp2(sc - run_max) : 0.0f;
                    p_row[t * 8u + e] = T(prob);
                    local_sum += prob;
                }}
            }}
        }}
        run_sum += sg_row_sum(local_sum);

        if (FWD_ALIAS) SYNC();
        mma_nn_acc<FWD_BT, FWD_SS, true>(sg_scratch[sg].probs, smem_v, o_frag);
        SYNC();
    }}

    if (coord.y == 0u && q_in)
        L_ptr[q_row] = (run_sum > 0.0f) ? (run_max + log2(run_sum)) : INFINITY;

    store_sg_tile<true>(o_frag, O_ptr, q_start + sg * 8u, cfg.N_q, coord, (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f);
}}

// backward delta preprocess: delta[b, h, i] = sum_d(O * dO)

kernel void flash_bwd_delta(
    device const T* O [[buffer(0)]], device const T* dO [[buffer(1)]], device float* D_out [[buffer(2)]],
    constant uint& N_q [[buffer(3)]], constant uint& H_q [[buffer(4)]],
    constant ulong4& do_strides [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    if (tg.x >= N_q) return;
    const ulong row_idx = (ulong)(tg.z * H_q + tg.y) * N_q + tg.x;
    device const T* o_row = O + row_idx * D_V;
    device const T* do_row = dO + (ulong)tg.z * do_strides.x + (ulong)tg.y * do_strides.y + (ulong)tg.x * do_strides.z;
    float sum = 0.0f;
    for (uint d = lane; d < D_V; d += 32u)
        sum += float(o_row[d]) * float(do_row[d]);
    sum = simd_sum(sum);
    if (lane == 0u) D_out[row_idx] = sum;
}}

// backward dQ (parallel over Q blocks -> zero atomics)

kernel void flash_bwd_dq(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dQ [[buffer(6)]], device const uchar* dense_mask [[buffer(7)]],
    device const int* row_end [[buffer(8)]], device const int* noisy_blk [[buffer(9)]],
    device const uchar* excl [[buffer(10)]], device const int* chunk_id [[buffer(11)]],
    device const int* role [[buffer(12)]], device const uchar* chunk_attn [[buffer(13)]],
    device const ulong* chunk_mask_lo [[buffer(14)]], device const ulong* chunk_mask_hi [[buffer(15)]],
    device const int* kv_full_idx [[buffer(16)]], device const int* kv_full_cnt [[buffer(17)]],
    device const int* kv_part_idx [[buffer(18)]], device const int* kv_part_cnt [[buffer(19)]],
    constant ulong4& dims [[buffer(20)]], constant ulong4& mask_cfg [[buffer(21)]],
    constant ulong4& aux_cfg [[buffer(22)]], constant float4& f_cfg [[buffer(23)]],
    constant ulong4& q_strides [[buffer(24)]], constant ulong4& k_strides [[buffer(25)]],
    constant ulong4& v_strides [[buffer(26)]], constant ulong4& do_strides [[buffer(27)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const LaunchCfg cfg = unpack_cfg(dims, mask_cfg, aux_cfg);
    const float scale = f_cfg.x, scale_log2e = f_cfg.y, scale_inv_cap = f_cfg.z, cap_log2e = f_cfg.w;

    const uint q_blk = lpt_q_block(tg.x, cfg.N_q, DQ_BO), q_start = q_blk * DQ_BO;
    if (q_start >= cfg.N_q) return;

    const uint head_q = tg.y, b = tg.z, head_kv = head_q / (cfg.H_q / cfg.H_kv);
    const ulong q_off = (ulong)(b * cfg.H_q + head_q) * cfg.N_q;
    device T* dQ_ptr = dQ + q_off * D_QK;

    simdgroup_matrix<float, 8, 8> dq_acc[DK_QK];
    zero_acc<DK_QK>(dq_acc);
    const uint2 coord = sg_lane_coord(lane);

    const ulong tbl_row = ((ulong)b * cfg.num_m + q_blk) * cfg.num_n;
    const uint n_full = USE_BLOCK_TBL ? (uint)kv_full_cnt[(ulong)b * cfg.num_m + q_blk] : 0u;
    const uint n_part = USE_BLOCK_TBL ? (uint)kv_part_cnt[(ulong)b * cfg.num_m + q_blk] : 0u;
    const uint n_iters = q_outer_iters(q_start, DQ_BO, DQ_BI, cfg, n_full, n_part);
    if (n_iters == 0u) {{
        store_sg_tile<false>(dq_acc, dQ_ptr, q_start + sg * 8u, cfg.N_q, coord, scale);
        return;
    }}

    device const T* Q_ptr  = Q  + (ulong)b * q_strides.x  + (ulong)head_q  * q_strides.y;
    device const T* dO_ptr = dO + (ulong)b * do_strides.x + (ulong)head_q  * do_strides.y;
    device const T* K_ptr  = K  + (ulong)b * k_strides.x  + (ulong)head_kv * k_strides.y;
    device const T* V_ptr  = V  + (ulong)b * v_strides.x  + (ulong)head_kv * v_strides.y;

    alignas(16) threadgroup T smem_a[DQ_BI * (DQ_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DQ_ALIAS ? 1 : DQ_BI * D_V_STRIDE];
    threadgroup T* smem_v = DQ_ALIAS ? smem_a : smem_b;
    threadgroup int smem_k_a[USE_BLOCK_TBL ? DQ_BI : 1];
    threadgroup int smem_k_b[(MASK_MODE == MODE_CHUNK) ? DQ_BI : 1];
    threadgroup uchar smem_k_ex[HAS_RE_EXCL ? DQ_BI : 1];
    threadgroup T smem_p[DQ_NSG * 8 * DQ_SS];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK], do_frag[DK_V];
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG, false>(Q_ptr, q_strides.z, smem_a, q_frag, q_start, cfg.N_q, sg, tid);
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG, true>(dO_ptr, do_strides.z, smem_v, do_frag, q_start, cfg.N_q, sg, tid);

    const uint q_row = q_start + sg * 8u + coord.x;
    const bool q_in = (q_row < cfg.N_q);
    const float lse_i = q_in ? L[q_off + q_row] : INFINITY;
    const float delta_i = q_in ? D_vec[q_off + q_row] : 0.0f;

    threadgroup T* p_sg = smem_p + sg * 8u * DQ_SS;
    threadgroup T* p_row = p_sg + coord.x * DQ_SS + coord.y;

    const ulong b_q = (ulong)b * cfg.N_q, b_k = (ulong)b * cfg.N_k, b_c = (ulong)b * cfg.chunk_stride;
    const QMeta qm = load_q_meta(q_in, q_row, cfg.q_offset, b_q, b_k, b_c, row_end, noisy_blk, excl, chunk_id, role, chunk_mask_lo, chunk_mask_hi, true);

    for (uint iter = 0u; iter < n_iters; ++iter) {{
        const bool is_tbl_full = USE_BLOCK_TBL && (iter < n_full);
        const uint k_start = tbl_iter_start(iter, n_full, 0u, DQ_BI, tbl_row, kv_full_idx, kv_part_idx);

        load_tile<DQ_BI, DQ_TG, true>(V_ptr, v_strides.z, smem_v, k_start, cfg.N_k, tid);
        if (!DQ_ALIAS) load_tile<DQ_BI, DQ_TG, false>(K_ptr, k_strides.z, smem_a, k_start, cfg.N_k, tid);
        if (USE_BLOCK_TBL && !is_tbl_full && tid < DQ_BI)
            load_k_meta_smem(tid, k_start, cfg.N_k, b_k, noisy_blk, excl, chunk_id, role, smem_k_a, smem_k_b, smem_k_ex);
        SYNC();

        simdgroup_matrix<float, 8, 8> dp_frag[DQ_BT], s_frag[DQ_BT];
        mma_nt<DQ_BT, true>(do_frag, smem_v, dp_frag);

        if (DQ_ALIAS) {{
            SYNC();
            load_tile<DQ_BI, DQ_TG, false>(K_ptr, k_strides.z, smem_a, k_start, cfg.N_k, tid);
            SYNC();
        }}

        mma_nt<DQ_BT, false>(q_frag, smem_a, s_frag);
        const bool interior = is_interior_tile(is_tbl_full, q_start + DQ_BO, k_start + DQ_BI, q_start, cfg);

        if (interior && !HAS_SOFTCLAMP) {{
            #pragma unroll
            for (uint t = 0; t < DQ_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    float prob = fast::exp2(fma(s_frag[t].thread_elements()[e], scale_log2e, -lse_i));
                    p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - delta_i));
                }}
            }}
        }} else {{
            #pragma unroll
            for (uint t = 0; t < DQ_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    bool ok = eval_pair_q_outer(interior, q_in, q_row, k_start + c, c, cfg, qm, smem_k_a, smem_k_b, smem_k_ex, chunk_attn, dense_mask, b, head_q);
                    if (!ok) {{
                        p_row[t * 8u + e] = T(0.0f);
                        continue;
                    }}
                    float sec2;
                    float prob = eval_prob_and_sec2(s_frag[t].thread_elements()[e], lse_i, scale_log2e, scale_inv_cap, cap_log2e, sec2);
                    p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - delta_i) * sec2);
                }}
            }}
        }}

        mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_acc);
        SYNC();
    }}

    store_sg_tile<false>(dq_acc, dQ_ptr, q_start + sg * 8u, cfg.N_q, coord, scale);
}}

// backward dK / dV (parallel over KV blocks -> zero atomics; combined for D <= 64, split for D > 64)

template <bool DO_DK, bool DO_DV>
inline void bwd_dkv_impl(
    device const T* Q, device const T* K, device const T* V,
    device const T* dO, device const float* L, device const float* D_vec,
    device T* dK, device T* dV, device const uchar* dense_mask,
    device const int* row_end, device const int* noisy_blk,
    device const uchar* excl, device const int* chunk_id,
    device const int* role, device const uchar* chunk_attn,
    device const ulong* chunk_mask_t_lo, device const ulong* chunk_mask_t_hi,
    device const int* q_full_idx, device const int* q_full_cnt,
    device const int* q_part_idx, device const int* q_part_cnt,
    threadgroup T* smem_a, threadgroup T* smem_do,
    threadgroup float* smem_lse, threadgroup float* smem_delta,
    threadgroup int* smem_q_a, threadgroup int* smem_q_b, threadgroup uchar* smem_q_ex,
    threadgroup T* smem_p,
    ulong4 dims, ulong4 mask_cfg, ulong4 aux_cfg, float4 f_cfg,
    ulong4 q_strides, ulong4 k_strides, ulong4 v_strides, ulong4 do_strides,
    uint3 tg, uint tid, uint sg, uint lane
) {{
    const LaunchCfg cfg = unpack_cfg(dims, mask_cfg, aux_cfg);
    const float scale = f_cfg.x, scale_log2e = f_cfg.y, scale_inv_cap = f_cfg.z, cap_log2e = f_cfg.w;

    const uint k_blk = tg.x, k_start = k_blk * DKV_BO;
    if (k_start >= cfg.N_k) return;

    const uint head_kv = tg.y, b = tg.z, group_size = cfg.H_q / cfg.H_kv;
    const ulong kv_off = (ulong)(b * cfg.H_kv + head_kv) * cfg.N_k;
    const uint2 coord = sg_lane_coord(lane);

    simdgroup_matrix<float, 8, 8> dv_acc[DO_DV ? DK_V : 1];
    simdgroup_matrix<float, 8, 8> dk_acc[DO_DK ? DK_QK : 1];
    if (DO_DV) zero_acc<DO_DV ? DK_V : 1>(dv_acc);
    if (DO_DK) zero_acc<DO_DK ? DK_QK : 1>(dk_acc);

    const ulong tbl_col = ((ulong)b * cfg.num_n + k_blk) * cfg.num_m;
    const uint m_full = USE_BLOCK_TBL ? (uint)q_full_cnt[(ulong)b * cfg.num_n + k_blk] : 0u;
    const uint m_part = USE_BLOCK_TBL ? (uint)q_part_cnt[(ulong)b * cfg.num_n + k_blk] : 0u;
    const uint q_lo_direct = k_outer_q_lo(k_start, DKV_BI, cfg.causal_offset);
    const uint n_iters = USE_BLOCK_TBL ? (m_full + m_part) : ((q_lo_direct < cfg.N_q) ? ((cfg.N_q - q_lo_direct + DKV_BI - 1u) / DKV_BI) : 0u);
    if (n_iters == 0u) {{
        if (DO_DV) store_sg_tile<true>(dv_acc, dV + kv_off * D_V, k_start + sg * 8u, cfg.N_k, coord, 1.0f);
        if (DO_DK) store_sg_tile<false>(dk_acc, dK + kv_off * D_QK, k_start + sg * 8u, cfg.N_k, coord, scale);
        return;
    }}

    device const T* K_ptr = K + (ulong)b * k_strides.x + (ulong)head_kv * k_strides.y;
    device const T* V_ptr = V + (ulong)b * v_strides.x + (ulong)head_kv * v_strides.y;

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK];
    simdgroup_matrix<T, 8, 8> v_frag[DO_DK ? DK_V : 1];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K_ptr, k_strides.z, smem_a, k_frag, k_start, cfg.N_k, sg, tid);
    if (DO_DK) load_sg_frags<DKV_BO, DKV_BI, DKV_TG, true>(V_ptr, v_strides.z, smem_do, v_frag, k_start, cfg.N_k, sg, tid);

    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_in = (k_row < cfg.N_k);
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    const ulong b_q = (ulong)b * cfg.N_q, b_k = (ulong)b * cfg.N_k, b_c = (ulong)b * cfg.chunk_stride;
    const KMeta km = load_k_meta(k_in, k_row, b_k, b_c, noisy_blk, excl, chunk_id, role, chunk_mask_t_lo, chunk_mask_t_hi, true);

    for (uint g = 0u; g < group_size; ++g) {{
        const uint head_q = head_kv * group_size + g;
        const ulong q_off = (ulong)(b * cfg.H_q + head_q) * cfg.N_q;
        device const T* Q_ptr  = Q  + (ulong)b * q_strides.x  + (ulong)head_q * q_strides.y;
        device const T* dO_ptr = dO + (ulong)b * do_strides.x + (ulong)head_q * do_strides.y;

        for (uint iter = 0u; iter < n_iters; ++iter) {{
            const bool is_tbl_full = USE_BLOCK_TBL && (iter < m_full);
            const uint q_start = tbl_iter_start(iter, m_full, q_lo_direct, DKV_BI, tbl_col, q_full_idx, q_part_idx);

            if (tid < DKV_BI) {{
                uint gq = q_start + tid;
                bool q_ok = (gq < cfg.N_q);
                smem_lse[tid] = q_ok ? L[q_off + gq] : INFINITY;
                if (DO_DK) smem_delta[tid] = q_ok ? D_vec[q_off + gq] : 0.0f;
                if (USE_BLOCK_TBL && !is_tbl_full)
                    load_q_meta_smem(tid, q_start, cfg.N_q, cfg.q_offset, b_q, b_k, row_end, noisy_blk, excl, chunk_id, role, smem_q_a, smem_q_b, smem_q_ex);
            }}

            const bool dk_only_alias = DO_DK && !DO_DV && DKV_ALIAS;
            const bool dv_only_alias = DO_DV && !DO_DK && DKV_ALIAS;

            if (dk_only_alias) {{
                load_tile<DKV_BI, DKV_TG, true>(dO_ptr, do_strides.z, smem_do, q_start, cfg.N_q, tid);
            }} else {{
                load_tile<DKV_BI, DKV_TG, false>(Q_ptr, q_strides.z, smem_a, q_start, cfg.N_q, tid);
                if (!dv_only_alias) load_tile<DKV_BI, DKV_TG, true>(dO_ptr, do_strides.z, smem_do, q_start, cfg.N_q, tid);
            }}
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[DKV_BT];
            simdgroup_matrix<float, 8, 8> dp_frag[DO_DK ? DKV_BT : 1];

            if (dk_only_alias) {{
                mma_nt<DKV_BT, true>(v_frag, smem_do, dp_frag);
                SYNC();
                load_tile<DKV_BI, DKV_TG, false>(Q_ptr, q_strides.z, smem_a, q_start, cfg.N_q, tid);
                SYNC();
                mma_nt<DKV_BT, false>(k_frag, smem_a, s_frag);
            }} else {{
                mma_nt<DKV_BT, false>(k_frag, smem_a, s_frag);
                if (DO_DK) mma_nt<DKV_BT, true>(v_frag, smem_do, dp_frag);
                if (dv_only_alias) {{
                    SYNC();
                    load_tile<DKV_BI, DKV_TG, true>(dO_ptr, do_strides.z, smem_do, q_start, cfg.N_q, tid);
                }}
            }}

            const bool interior = is_interior_tile(is_tbl_full, q_start + DKV_BI, k_start + DKV_BO, q_start, cfg);
            float prob_sec2[(DO_DK && DO_DV) ? (DKV_BT * 2) : 1];

            if (interior && !HAS_SOFTCLAMP) {{
                #pragma unroll
                for (uint t = 0; t < DKV_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        float prob = fast::exp2(fma(s_frag[t].thread_elements()[e], scale_log2e, -smem_lse[c]));
                        if (DO_DV) {{
                            p_row[t * 8u + e] = T(prob);
                            if (DO_DK) prob_sec2[t * 2u + e] = prob;
                        }} else {{
                            p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - smem_delta[c]));
                        }}
                    }}
                }}
            }} else {{
                #pragma unroll
                for (uint t = 0; t < DKV_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        bool ok = eval_pair_k_outer(interior, k_in, q_start + c, k_row, c, cfg, km, smem_q_a, smem_q_b, smem_q_ex, chunk_attn, dense_mask, b, head_q);
                        if (!ok) {{
                            p_row[t * 8u + e] = T(0.0f);
                            if (DO_DK && DO_DV) prob_sec2[t * 2u + e] = 0.0f;
                            continue;
                        }}
                        float sec2;
                        float prob = eval_prob_and_sec2(s_frag[t].thread_elements()[e], smem_lse[c], scale_log2e, scale_inv_cap, cap_log2e, sec2);
                        if (DO_DV) {{
                            p_row[t * 8u + e] = T(prob);
                            if (DO_DK) prob_sec2[t * 2u + e] = prob * sec2;
                        }} else {{
                            p_row[t * 8u + e] = T(prob * (dp_frag[t].thread_elements()[e] - smem_delta[c]) * sec2);
                        }}
                    }}
                }}
            }}

            if (dv_only_alias) SYNC();
            if (DO_DV) mma_nn_acc<DKV_BT, DKV_SS, true>(p_sg, smem_do, dv_acc);

            if (DO_DK && DO_DV) {{
                #pragma unroll
                for (uint t = 0; t < DKV_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        p_row[t * 8u + e] = T(prob_sec2[t * 2u + e] * (dp_frag[t].thread_elements()[e] - smem_delta[c]));
                    }}
                }}
            }}

            if (DO_DK) mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_acc);
            SYNC();
        }}
    }}

    if (DO_DV) store_sg_tile<true>(dv_acc, dV + kv_off * D_V, k_start + sg * 8u, cfg.N_k, coord, 1.0f);
    if (DO_DK) store_sg_tile<false>(dk_acc, dK + kv_off * D_QK, k_start + sg * 8u, cfg.N_k, coord, scale);
}}

#if !SPLIT_DKV

kernel void flash_bwd_dkv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]], device T* dV [[buffer(7)]], device const uchar* dense_mask [[buffer(8)]],
    device const int* row_end [[buffer(9)]], device const int* noisy_blk [[buffer(10)]],
    device const uchar* excl [[buffer(11)]], device const int* chunk_id [[buffer(12)]],
    device const int* role [[buffer(13)]], device const uchar* chunk_attn [[buffer(14)]],
    device const ulong* chunk_mask_t_lo [[buffer(15)]], device const ulong* chunk_mask_t_hi [[buffer(16)]],
    device const int* q_full_idx [[buffer(17)]], device const int* q_full_cnt [[buffer(18)]],
    device const int* q_part_idx [[buffer(19)]], device const int* q_part_cnt [[buffer(20)]],
    constant ulong4& dims [[buffer(21)]], constant ulong4& mask_cfg [[buffer(22)]],
    constant ulong4& aux_cfg [[buffer(23)]], constant float4& f_cfg [[buffer(24)]],
    constant ulong4& q_strides [[buffer(25)]], constant ulong4& k_strides [[buffer(26)]],
    constant ulong4& v_strides [[buffer(27)]], constant ulong4& do_strides [[buffer(28)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    alignas(16) threadgroup T smem_q[DKV_BI * D_QK_STRIDE];
    alignas(16) threadgroup T smem_do[DKV_BI * D_V_STRIDE];
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup int smem_q_a[USE_BLOCK_TBL ? DKV_BI : 1];
    threadgroup int smem_q_b[((MASK_MODE == MODE_BLOCK_CAUSAL) || (MASK_MODE == MODE_CHUNK)) ? DKV_BI : 1];
    threadgroup uchar smem_q_ex[HAS_RE_EXCL ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    bwd_dkv_impl<true, true>(
        Q, K, V, dO, L, D_vec, dK, dV, dense_mask,
        row_end, noisy_blk, excl, chunk_id, role, chunk_attn, chunk_mask_t_lo, chunk_mask_t_hi,
        q_full_idx, q_full_cnt, q_part_idx, q_part_cnt,
        smem_q, smem_do, smem_lse, smem_delta, smem_q_a, smem_q_b, smem_q_ex, smem_p,
        dims, mask_cfg, aux_cfg, f_cfg, q_strides, k_strides, v_strides, do_strides, tg, tid, sg, lane
    );
}}

#else

kernel void flash_bwd_dv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* dO [[buffer(2)]],
    device const float* L [[buffer(3)]], device T* dV [[buffer(4)]], device const uchar* dense_mask [[buffer(5)]],
    device const int* row_end [[buffer(6)]], device const int* noisy_blk [[buffer(7)]],
    device const uchar* excl [[buffer(8)]], device const int* chunk_id [[buffer(9)]],
    device const int* role [[buffer(10)]], device const uchar* chunk_attn [[buffer(11)]],
    device const ulong* chunk_mask_t_lo [[buffer(12)]], device const ulong* chunk_mask_t_hi [[buffer(13)]],
    device const int* q_full_idx [[buffer(14)]], device const int* q_full_cnt [[buffer(15)]],
    device const int* q_part_idx [[buffer(16)]], device const int* q_part_cnt [[buffer(17)]],
    constant ulong4& dims [[buffer(18)]], constant ulong4& mask_cfg [[buffer(19)]],
    constant ulong4& aux_cfg [[buffer(20)]], constant float4& f_cfg [[buffer(21)]],
    constant ulong4& q_strides [[buffer(22)]], constant ulong4& k_strides [[buffer(23)]],
    constant ulong4& do_strides [[buffer(24)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    alignas(16) threadgroup T smem_a[DKV_BI * (DKV_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_V_STRIDE];
    threadgroup float smem_lse[DKV_BI], smem_delta[1];
    threadgroup int smem_q_a[USE_BLOCK_TBL ? DKV_BI : 1];
    threadgroup int smem_q_b[((MASK_MODE == MODE_BLOCK_CAUSAL) || (MASK_MODE == MODE_CHUNK)) ? DKV_BI : 1];
    threadgroup uchar smem_q_ex[HAS_RE_EXCL ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    bwd_dkv_impl<false, true>(
        Q, K, Q, dO, L, L, dV, dV, dense_mask,
        row_end, noisy_blk, excl, chunk_id, role, chunk_attn, chunk_mask_t_lo, chunk_mask_t_hi,
        q_full_idx, q_full_cnt, q_part_idx, q_part_cnt,
        smem_a, DKV_ALIAS ? smem_a : smem_b, smem_lse, smem_delta, smem_q_a, smem_q_b, smem_q_ex, smem_p,
        dims, mask_cfg, aux_cfg, f_cfg, q_strides, k_strides, q_strides, do_strides, tg, tid, sg, lane
    );
}}

kernel void flash_bwd_dk(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]], device const uchar* dense_mask [[buffer(7)]],
    device const int* row_end [[buffer(8)]], device const int* noisy_blk [[buffer(9)]],
    device const uchar* excl [[buffer(10)]], device const int* chunk_id [[buffer(11)]],
    device const int* role [[buffer(12)]], device const uchar* chunk_attn [[buffer(13)]],
    device const ulong* chunk_mask_t_lo [[buffer(14)]], device const ulong* chunk_mask_t_hi [[buffer(15)]],
    device const int* q_full_idx [[buffer(16)]], device const int* q_full_cnt [[buffer(17)]],
    device const int* q_part_idx [[buffer(18)]], device const int* q_part_cnt [[buffer(19)]],
    constant ulong4& dims [[buffer(20)]], constant ulong4& mask_cfg [[buffer(21)]],
    constant ulong4& aux_cfg [[buffer(22)]], constant float4& f_cfg [[buffer(23)]],
    constant ulong4& q_strides [[buffer(24)]], constant ulong4& k_strides [[buffer(25)]],
    constant ulong4& v_strides [[buffer(26)]], constant ulong4& do_strides [[buffer(27)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    alignas(16) threadgroup T smem_a[DKV_BI * (DKV_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_V_STRIDE];
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup int smem_q_a[USE_BLOCK_TBL ? DKV_BI : 1];
    threadgroup int smem_q_b[((MASK_MODE == MODE_BLOCK_CAUSAL) || (MASK_MODE == MODE_CHUNK)) ? DKV_BI : 1];
    threadgroup uchar smem_q_ex[HAS_RE_EXCL ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    bwd_dkv_impl<true, false>(
        Q, K, V, dO, L, D_vec, dK, dK, dense_mask,
        row_end, noisy_blk, excl, chunk_id, role, chunk_attn, chunk_mask_t_lo, chunk_mask_t_hi,
        q_full_idx, q_full_cnt, q_part_idx, q_part_cnt,
        smem_a, DKV_ALIAS ? smem_a : smem_b, smem_lse, smem_delta, smem_q_a, smem_q_b, smem_q_ex, smem_p,
        dims, mask_cfg, aux_cfg, f_cfg, q_strides, k_strides, v_strides, do_strides, tg, tid, sg, lane
    );
}}

#endif
"""

# compilation cache & per-plan MPS block-table cache

@lru_cache(maxsize = 128)
def _compile_mps_kernels_unlocked(spec: MPSAttnSpec) -> MPSAttnKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_qk_pad = round_up_multiple(spec.dim_qk, 8)
    dim_v_pad = round_up_multiple(spec.dim_v, 8)

    fwd, dq, split_dkv, dkv = select_mps_tiles(dim_qk_pad, dim_v_pad, elem_bytes)
    src = build_mps_metal_source(spec, dim_qk_pad, dim_v_pad, fwd, dq, split_dkv, dkv)

    return MPSAttnKernels(
        lib = torch.mps.compile_shader(src),
        split_dkv = split_dkv,
        fwd = fwd,
        dq = dq,
        dkv = dkv
    )

def compile_mps_kernels(spec: MPSAttnSpec) -> MPSAttnKernels:
    with _COMPILE_LOCK:
        return _compile_mps_kernels_unlocked(spec)

def get_mps_block_table(
    plan: TransfusionAttnPlan,
    lib,
    kind: str,
    batch: int,
    q_len: int,
    k_len: int,
    block_m: int,
    block_n: int,
    device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not plan.uses_block_table:
        return (dummy_buffers(device)[1],) * 4

    key = (kind, block_m, block_n, q_len, k_len)
    entry = plan._mps_tables.get(key)
    if exists(entry):
        return entry

    num_m, num_n = ceil_div(q_len, block_m), ceil_div(k_len, block_n)
    outer, inner = (num_m, num_n) if kind == 'kv' else (num_n, num_m)

    full_idx = torch.empty((batch, outer, inner), dtype = torch.int32, device = device)
    full_cnt = torch.empty((batch, outer), dtype = torch.int32, device = device)
    part_idx = torch.empty((batch, outer, inner), dtype = torch.int32, device = device)
    part_cnt = torch.empty((batch, outer), dtype = torch.int32, device = device)

    _, *meta_ptrs = plan.struct_ptrs(device)
    builder = lib.build_kv_block_table if kind == 'kv' else lib.build_q_block_table
    mask_lo, mask_hi = plan.chunk_bitmask_ptrs(device, transposed = (kind != 'kv'))

    builder(
        *meta_ptrs, mask_lo, mask_hi,
        full_idx, full_cnt, part_idx, part_cnt,
        (q_len, k_len, block_m, block_n),
        (num_m, num_n, plan.chunk_stride, plan.q_offset),
        threads = (outer * 32, 1, batch),
        group_size = (32, 1, 1)
    )

    entry = (full_idx, full_cnt, part_idx, part_cnt)
    plan._mps_tables[key] = entry
    return entry

# launchers & autograd

def tile_launch(num_blocks: int, heads: int, batch: int, tile: TileSpec) -> dict:
    return dict(threads = (num_blocks * tile.threads, heads, batch), group_size = (tile.threads, 1, 1))

class _MPSForwardResult(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    out: Tensor
    lse: Tensor
    spec: MPSAttnSpec
    mask_strides: tuple[int, int, int]
    q_strides: tuple[int, int, int, int]
    k_strides: tuple[int, int, int, int]
    v_strides: tuple[int, int, int, int]

def launch_mps_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: TransfusionAttnPlan,
    scale: float,
    softclamp_value: float
) -> _MPSForwardResult:
    _, elem_bytes = DTYPE_TO_MSL[q.dtype]
    qk_vec = vec_align_elems(q.shape[-1], round_up_multiple(q.shape[-1], 8), elem_bytes)
    v_vec = vec_align_elems(v.shape[-1], round_up_multiple(v.shape[-1], 8), elem_bytes)

    q, q_s = ensure_mps_strided(q, qk_vec)
    k, k_s = ensure_mps_strided(k, qk_vec)
    v, v_s = ensure_mps_strided(v, v_vec)

    q_strides = (*q_s, 0)
    k_strides = (*k_s, 0)
    v_strides = (*v_s, 0)

    batch, heads, q_len, _ = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
    device = q.device

    plan.validate(batch, heads, q_len, k_len)
    mask_strides = plan.dense_mask_strides(batch, heads, q_len, k_len)
    is_strided = any(not t.is_contiguous() for t in (q, k, v))
    spec = MPSAttnSpec.from_plan(q, v, plan, softclamp_value, strided = is_strided)
    kernels = compile_mps_kernels(spec)

    out = torch.empty((batch, heads, q_len, dim_v), dtype = q.dtype, device = device)
    lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = device)

    num_m = ceil_div(q_len, kernels.fwd.block_outer)
    num_n = ceil_div(k_len, kernels.fwd.block_inner)
    kv_tbl = get_mps_block_table(
        plan, kernels.lib, 'kv',
        batch, q_len, k_len,
        kernels.fwd.block_outer, kernels.fwd.block_inner,
        device
    )
    scale_log2e, _, scale_inv_cap, cap_log2e = softclamp_scalars(float(scale), float(softclamp_value))

    kernels.lib.flash_fwd(
        q, k, v, out, lse,
        *plan.struct_ptrs(device),
        *plan.chunk_bitmask_ptrs(device),
        *kv_tbl,
        (q_len, k_len, heads, kv_heads),
        (*mask_strides, plan.chunk_stride),
        (num_m, num_n, plan.q_offset, 0),
        (scale_log2e, scale_inv_cap, cap_log2e, 0.0),
        q_strides, k_strides, v_strides,
        **tile_launch(num_m, heads, batch, kernels.fwd)
    )

    return _MPSForwardResult(q, k, v, out, lse, spec, mask_strides, q_strides, k_strides, v_strides)

class MPSTransfusionAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, plan: TransfusionAttnPlan, scale: float, softclamp_value: float, return_lse: bool):
        fwd = launch_mps_forward(q, k, v, plan, scale, softclamp_value)
        ctx.save_for_backward(fwd.q, fwd.k, fwd.v, fwd.out, fwd.lse)
        ctx.plan = plan
        ctx.spec = fwd.spec
        ctx.return_lse = return_lse
        ctx.params = (float(scale), float(softclamp_value), fwd.mask_strides, fwd.q_strides, fwd.k_strides, fwd.v_strides)
        if return_lse:
            return fwd.out, fwd.lse

        return fwd.out

    @staticmethod
    def backward(ctx, *grad_outputs):
        q, k, v, out, lse = ctx.saved_tensors
        plan: TransfusionAttnPlan = ctx.plan
        spec: MPSAttnSpec = ctx.spec
        scale, softclamp_value, mask_strides, q_strides, k_strides, v_strides = ctx.params

        _, elem_bytes = DTYPE_TO_MSL[q.dtype]
        v_vec = vec_align_elems(v.shape[-1], round_up_multiple(v.shape[-1], 8), elem_bytes)
        raw_go = torch.zeros_like(out) if not exists(grad_outputs[0]) else grad_outputs[0]
        grad_lse = grad_outputs[1] if (ctx.return_lse and len(grad_outputs) > 1) else None
        go_cast = raw_go.to(q.dtype)

        if spec.strided:
            grad_out, do_s = ensure_mps_strided(go_cast, v_vec)
        else:
            grad_out = ensure_aligned(go_cast)
            do_s = (grad_out.stride(0), grad_out.stride(1), grad_out.stride(2))

        do_strides = (*do_s, 0)

        batch, heads, q_len, _ = shape(q, 'b h n d')
        _, kv_heads, k_len, _ = shape(v, 'b hkv n d')
        device = q.device

        kernels = compile_mps_kernels(spec)

        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        grad_q = grad_k = grad_v = None

        if need_q or need_k or not kernels.split_dkv:
            delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = device)
            kernels.lib.flash_bwd_delta(
                out, grad_out, delta_vec, q_len, heads, do_strides,
                threads = (q_len * 32, heads, batch),
                group_size = (32, 1, 1)
            )
            if exists(grad_lse):
                delta_vec.sub_(grad_lse.to(torch.float32), alpha = LOG2E)
        else:
            delta_vec = dummy_buffers(device)[3]

        dims_cfg = (q_len, k_len, heads, kv_heads)
        mask_cfg = (*mask_strides, plan.chunk_stride)
        scale_log2e, _, scale_inv_cap, cap_log2e = softclamp_scalars(scale, softclamp_value)
        f_cfg = (scale, scale_log2e, scale_inv_cap, cap_log2e)
        struct_bufs = plan.struct_ptrs(device)

        if need_q:
            num_m = ceil_div(q_len, kernels.dq.block_outer)
            num_n = ceil_div(k_len, kernels.dq.block_inner)
            kv_tbl = get_mps_block_table(
                plan, kernels.lib, 'kv',
                batch, q_len, k_len,
                kernels.dq.block_outer, kernels.dq.block_inner,
                device
            )
            dq_buf = torch.empty((batch, heads, q_len, q.shape[-1]), dtype = q.dtype, device = device)

            kernels.lib.flash_bwd_dq(
                q, k, v, grad_out, lse, delta_vec, dq_buf,
                *struct_bufs,
                *plan.chunk_bitmask_ptrs(device),
                *kv_tbl,
                dims_cfg, mask_cfg, (num_m, num_n, plan.q_offset, 0), f_cfg,
                q_strides, k_strides, v_strides, do_strides,
                **tile_launch(num_m, heads, batch, kernels.dq)
            )
            grad_q = dq_buf

        if need_k or need_v:
            num_m = ceil_div(q_len, kernels.dkv.block_inner)
            num_n = ceil_div(k_len, kernels.dkv.block_outer)
            q_tbl = get_mps_block_table(
                plan, kernels.lib, 'q',
                batch, q_len, k_len,
                kernels.dkv.block_inner, kernels.dkv.block_outer,
                device
            )
            kv_launch = tile_launch(num_n, kv_heads, batch, kernels.dkv)
            aux_kv = (num_m, num_n, plan.q_offset, 0)
            t_masks = plan.chunk_bitmask_ptrs(device, transposed = True)

            if not kernels.split_dkv:
                dk_buf = torch.empty((batch, kv_heads, k_len, k.shape[-1]), dtype = k.dtype, device = device)
                dv_buf = torch.empty((batch, kv_heads, k_len, v.shape[-1]), dtype = v.dtype, device = device)

                kernels.lib.flash_bwd_dkv(
                    q, k, v, grad_out, lse, delta_vec, dk_buf, dv_buf,
                    *struct_bufs, *t_masks, *q_tbl,
                    dims_cfg, mask_cfg, aux_kv, f_cfg,
                    q_strides, k_strides, v_strides, do_strides,
                    **kv_launch
                )
                grad_k = dk_buf if need_k else None
                grad_v = dv_buf if need_v else None
            else:
                if need_v:
                    dv_buf = torch.empty((batch, kv_heads, k_len, v.shape[-1]), dtype = v.dtype, device = device)
                    kernels.lib.flash_bwd_dv(
                        q, k, grad_out, lse, dv_buf,
                        *struct_bufs, *t_masks, *q_tbl,
                        dims_cfg, mask_cfg, aux_kv, f_cfg,
                        q_strides, k_strides, do_strides,
                        **kv_launch
                    )
                    grad_v = dv_buf

                if need_k:
                    dk_buf = torch.empty((batch, kv_heads, k_len, k.shape[-1]), dtype = k.dtype, device = device)
                    kernels.lib.flash_bwd_dk(
                        q, k, v, grad_out, lse, delta_vec, dk_buf,
                        *struct_bufs, *t_masks, *q_tbl,
                        dims_cfg, mask_cfg, aux_kv, f_cfg,
                        q_strides, k_strides, v_strides, do_strides,
                        **kv_launch
                    )
                    grad_k = dk_buf

        return grad_q, grad_k, grad_v, None, None, None, None

# public api

def mps_transfusion_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    plan: TransfusionAttnPlan | None = None,
    causal: bool = False,
    row_end: Tensor | None = None,
    clean_row_end: Tensor | None = None,
    noisy_block_id: Tensor | None = None,
    is_excluded: Tensor | None = None,
    tok_chunk_id: Tensor | None = None,
    tok_role: Tensor | None = None,
    chunk_attn: Tensor | None = None,
    q_offset: int = 0,
    modality_positions: Tensor | None = None,
    excluded_spans: Tensor | None = None,
    attn_mask: Tensor | None = None,
    key_mask: Tensor | None = None,
    scale: float | None = None,
    softclamp_value: float | None = None,
    return_lse: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    assert_mps_transfusion_available()
    assert can_use_mps_transfusion(q, k, v), (
        f'mps_transfusion_attention expects matching 4D MPS tensors with head dim <= 256 and H_q % H_kv == 0, '
        f'got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}, dtype={q.dtype}, device={q.device}'
    )

    batch, _, q_len, dim_qk = shape(q, 'b h n d')
    _, _, k_len, _ = shape(v, 'b hkv n d')
    device = q.device

    if batch == 0 or q_len == 0 or k_len == 0:
        return empty_attn_out(q, v, q, k, v, return_lse = return_lse)

    resolved_plan = resolve_attn_plan(
        k_len,
        q_len = q_len,
        plan = plan,
        causal = causal,
        row_end = row_end,
        clean_row_end = clean_row_end,
        noisy_block_id = noisy_block_id,
        is_excluded = is_excluded,
        tok_chunk_id = tok_chunk_id,
        tok_role = tok_role,
        chunk_attn = chunk_attn,
        q_offset = q_offset,
        modality_positions = modality_positions,
        excluded_spans = excluded_spans,
        attn_mask = attn_mask,
        key_mask = key_mask,
        device = device
    )

    attn_scale = float(default(scale, dim_qk ** -0.5))
    assert attn_scale >= 0., f'attention scale must be non-negative, got {attn_scale}'
    softclamp = float(default(softclamp_value, 0.))

    if not needs_autograd(q, k, v):
        fwd = launch_mps_forward(q, k, v, resolved_plan, attn_scale, softclamp)
        return (fwd.out, fwd.lse) if return_lse else fwd.out

    return MPSTransfusionAttention.apply(
        q, k, v, resolved_plan, attn_scale, softclamp, return_lse
    )
