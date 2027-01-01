from __future__ import annotations

"""
Block-compact slot-indexed time conditioning for Transfusion's `AdaNorm`, with
fused Triton (CUDA/XPU) and Metal (MPS) kernels plus a pure-PyTorch fallback.

Slot 0 holds text / padding / learned tokens (`layernorm_gamma + 1` / `layerscale + 1`),
and slots `1..U_mod` hold unique modality timesteps. `to_time_cond`, `to_film`, and
`to_ada_ln_zero` run only on `U_mod` slots rather than all `B * L` tokens.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor, cat

from torch_einops_utils.shape import exists

from .mps_fused_ops import (
    DTYPE_TO_MSL,
    compile_mps_shader,
    env_enabled,
    mps_shader_supported,
    pick_tg_size,
)
from .triton_fused_ops import (
    can_use_triton_slot_adanorm,
    triton_slot_adanorm_pre,
    triton_slot_adanorm_post,
)
from .nim import get_nim_fast_ops, tensor_buffer

_REDUCE_MAT_MAX_ELEMS = 4_000_000
_CSR_CHUNK_SIZE = 128

def use_compact_time_cond_enabled() -> bool:
    return env_enabled('TRANSFUSION_USE_COMPACT_TIME_COND')

def use_fused_adanorm_enabled() -> bool:
    return env_enabled('TRANSFUSION_USE_FUSED_ADANORM')

# mps metal kernels

def _build_mps_slot_adanorm_source(msl_type: str, tg_size: int) -> str:
    num_sg = tg_size // 32
    return f"""
#include <metal_stdlib>
using namespace metal;

using T = {msl_type};
constant uint TG_SIZE = {tg_size}u;
constant uint NUM_SG  = {num_sg}u;

inline float tg_sum(float v, threadgroup float* smem, uint sg, uint lane) {{
    float s = simd_sum(v);
    if (lane == 0u) smem[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum((lane < NUM_SG) ? smem[lane] : 0.0f);
}}

kernel void pre_fwd(
    device const T* x [[buffer(0)]],
    device const T* film_tbl [[buffer(1)]],
    device const int* slot_idx [[buffer(2)]],
    device T* out [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant ulong4& dims [[buffer(6)]],
    constant float4& f_cfg [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const ulong n = (ulong)tg.y;
    const ulong N = dims.x, D = dims.y;
    if (n >= N) return;

    threadgroup float smem_m[NUM_SG];
    threadgroup float smem_v[NUM_SG];
    const float eps = f_cfg.x, inv_D = f_cfg.y;
    device const T* x_row = x + n * D;
    device T* out_row = out + n * D;
    device const T* scale_row = film_tbl + (ulong)slot_idx[n] * (2ul * D);
    device const T* beta_row  = scale_row + D;

    if (D <= TG_SIZE * 4u) {{
        float reg[4];
        float lsum = 0.0f;
        uint cnt = 0u;
        for (uint d = tid; d < (uint)D; d += TG_SIZE) {{
            float v = (float)x_row[d];
            reg[cnt++] = v;
            lsum += v;
        }}

        float mean = tg_sum(lsum, smem_m, sg, lane) * inv_D;
        float lvar = 0.0f;
        for (uint i = 0u; i < cnt; ++i) {{
            float diff = reg[i] - mean;
            lvar += diff * diff;
        }}
        float rstd = rsqrt(tg_sum(lvar, smem_v, sg, lane) * inv_D + eps);

        if (tid == 0u) {{ mean_out[n] = mean; rstd_out[n] = rstd; }}

        uint idx = 0u;
        for (uint d = tid; d < (uint)D; d += TG_SIZE) {{
            float h = (reg[idx++] - mean) * rstd;
            out_row[d] = (T)(h * (float)scale_row[d] + (float)beta_row[d]);
        }}
    }} else {{
        float lsum = 0.0f;
        for (ulong d = tid; d < D; d += TG_SIZE) lsum += (float)x_row[d];
        float mean = tg_sum(lsum, smem_m, sg, lane) * inv_D;

        float lvar = 0.0f;
        for (ulong d = tid; d < D; d += TG_SIZE) {{
            float diff = (float)x_row[d] - mean;
            lvar += diff * diff;
        }}
        float rstd = rsqrt(tg_sum(lvar, smem_v, sg, lane) * inv_D + eps);

        if (tid == 0u) {{ mean_out[n] = mean; rstd_out[n] = rstd; }}

        for (ulong d = tid; d < D; d += TG_SIZE) {{
            float h = ((float)x_row[d] - mean) * rstd;
            out_row[d] = (T)(h * (float)scale_row[d] + (float)beta_row[d]);
        }}
    }}
}}

kernel void pre_bwd_dx(
    device const T* dy [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const T* film_tbl [[buffer(2)]],
    device const int* slot_idx [[buffer(3)]],
    device const float* mean_buf [[buffer(4)]],
    device const float* rstd_buf [[buffer(5)]],
    device T* dx [[buffer(6)]],
    constant ulong4& dims [[buffer(7)]],
    constant float4& f_cfg [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const ulong n = (ulong)tg.y;
    const ulong N = dims.x, D = dims.y;
    if (n >= N) return;

    threadgroup float smem_a[NUM_SG];
    threadgroup float smem_b[NUM_SG];

    const float inv_D = f_cfg.y;
    const float mean = mean_buf[n], rstd = rstd_buf[n];
    device const T* x_row = x + n * D;
    device const T* dy_row = dy + n * D;
    device const T* scale_row = film_tbl + (ulong)slot_idx[n] * (2ul * D);
    device T* dx_row = dx + n * D;

    if (D <= TG_SIZE * 4u) {{
        float h_reg[4], dys_reg[4];
        float l_a = 0.0f, l_b = 0.0f;
        uint cnt = 0u;

        for (uint d = tid; d < (uint)D; d += TG_SIZE) {{
            float h = ((float)x_row[d] - mean) * rstd;
            float dys = (float)dy_row[d] * (float)scale_row[d];
            h_reg[cnt] = h;
            dys_reg[cnt] = dys;
            cnt++;
            l_a += dys;
            l_b += dys * h;
        }}

        float c1 = tg_sum(l_a, smem_a, sg, lane) * inv_D;
        float c2 = tg_sum(l_b, smem_b, sg, lane) * inv_D;

        uint idx = 0u;
        for (uint d = tid; d < (uint)D; d += TG_SIZE) {{
            dx_row[d] = (T)(rstd * (dys_reg[idx] - c1 - h_reg[idx] * c2));
            idx++;
        }}
    }} else {{
        float l_a = 0.0f, l_b = 0.0f;
        for (ulong d = tid; d < D; d += TG_SIZE) {{
            float h = ((float)x_row[d] - mean) * rstd;
            float dys = (float)dy_row[d] * (float)scale_row[d];
            l_a += dys;
            l_b += dys * h;
        }}

        float c1 = tg_sum(l_a, smem_a, sg, lane) * inv_D;
        float c2 = tg_sum(l_b, smem_b, sg, lane) * inv_D;

        for (ulong d = tid; d < D; d += TG_SIZE) {{
            float h = ((float)x_row[d] - mean) * rstd;
            float dys = (float)dy_row[d] * (float)scale_row[d];
            dx_row[d] = (T)(rstd * (dys - c1 - h * c2));
        }}
    }}
}}

kernel void pre_bwd_dfilm_chunk(
    device const T* dy [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* mean_buf [[buffer(2)]],
    device const float* rstd_buf [[buffer(3)]],
    device const int* csr_tokens [[buffer(4)]],
    device const int* chunk_starts [[buffer(5)]],
    device const int* chunk_ends [[buffer(6)]],
    device float* partial [[buffer(7)]],
    constant ulong4& dims [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, c = (ulong)gid.y;
    const ulong D = dims.y, num_chunks = dims.z;
    if (d >= D || c >= num_chunks) return;

    float acc_ds = 0.0f, acc_db = 0.0f;
    for (int i = chunk_starts[c]; i < chunk_ends[c]; ++i) {{
        const ulong tok = (ulong)csr_tokens[i];
        const ulong idx = tok * D + d;
        const float dy_v = (float)dy[idx];
        acc_ds += dy_v * (((float)x[idx] - mean_buf[tok]) * rstd_buf[tok]);
        acc_db += dy_v;
    }}

    const ulong p_off = c * (2ul * D);
    partial[p_off + d] = acc_ds;
    partial[p_off + D + d] = acc_db;
}}

kernel void post_mul(
    device const T* a [[buffer(0)]],
    device const T* gate_tbl [[buffer(1)]],
    device const int* slot_idx [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant ulong4& dims [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, n = (ulong)gid.y;
    const ulong N = dims.x, D = dims.y;
    if (d >= D || n >= N) return;

    const ulong idx = n * D + d;
    out[idx] = (T)((float)a[idx] * (float)gate_tbl[(ulong)slot_idx[n] * D + d]);
}}

kernel void post_bwd_dgate_chunk(
    device const T* dy [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const int* csr_tokens [[buffer(2)]],
    device const int* chunk_starts [[buffer(3)]],
    device const int* chunk_ends [[buffer(4)]],
    device float* partial [[buffer(5)]],
    constant ulong4& dims [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, c = (ulong)gid.y;
    const ulong D = dims.y, num_chunks = dims.z;
    if (d >= D || c >= num_chunks) return;

    float acc = 0.0f;
    for (int i = chunk_starts[c]; i < chunk_ends[c]; ++i) {{
        const ulong idx = (ulong)csr_tokens[i] * D + d;
        acc += (float)dy[idx] * (float)x[idx];
    }}

    partial[c * D + d] = acc;
}}

kernel void slot_finalize(
    device const float* partial [[buffer(0)]],
    device const int* slot_chunk_ptr [[buffer(1)]],
    device T* d_tbl [[buffer(2)]],
    constant ulong4& dims [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {{
    const ulong col = (ulong)gid.x, s = (ulong)gid.y;
    const ulong W = dims.x, U_total = dims.y;
    if (col >= W || s >= U_total) return;

    float acc = 0.0f;
    for (int c = slot_chunk_ptr[s]; c < slot_chunk_ptr[s + 1]; ++c) {{
        acc += partial[(ulong)c * W + col];
    }}

    d_tbl[s * W + col] = (T)acc;
}}
"""

@lru_cache(maxsize = 12)
def _compile_mps_slot_lib(dtype: torch.dtype, tg_size: int):
    return compile_mps_shader(_build_mps_slot_adanorm_source(DTYPE_TO_MSL[dtype], tg_size))

# chunked-csr plan for zero-atomic mps backward (single coalesced H2D transfer)

@dataclass(eq = False)
class SlotCSRPlan:
    slot_idx_i32: Tensor
    csr_tokens: Tensor
    chunk_starts: Tensor
    chunk_ends: Tensor
    chunk_slots: Tensor
    slot_chunk_ptr: Tensor
    num_chunks: int
    num_total_slots: int

def _build_csr_plan(
    slot_idx_cpu: Tensor,
    num_total_slots: int,
    device: torch.device,
    chunk_size: int = _CSR_CHUNK_SIZE
) -> SlotCSRPlan:
    with torch.inference_mode(False), torch.no_grad():
        src_cpu = slot_idx_cpu.reshape(-1).to(torch.int64).contiguous()
        n_tok = src_cpu.shape[0]

        if n_tok == 0:
            empty_i32 = torch.empty((0,), device = device, dtype = torch.int32)
            ptr = torch.zeros((num_total_slots + 1,), device = device, dtype = torch.int32)
            return SlotCSRPlan(empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, ptr, 0, num_total_slots)

        nim_ops = get_nim_fast_ops()
        src_buf = tensor_buffer(src_cpu) if exists(nim_ops) else None

        if exists(src_buf):
            order_cpu = torch.empty((n_tok,), dtype = torch.int64)
            inv_cpu = torch.empty((n_tok,), dtype = torch.int64)
            counts_cpu = torch.empty((num_total_slots,), dtype = torch.int64)
            _, is_sorted = nim_ops.counting_sort_experts(
                src_buf, num_total_slots,
                tensor_buffer(order_cpu), tensor_buffer(inv_cpu), tensor_buffer(counts_cpu)
            )
            counts = counts_cpu.tolist()
            csr_tokens_cpu = torch.arange(n_tok, dtype = torch.int32) if is_sorted else order_cpu.to(torch.int32)
        else:
            counts = torch.bincount(src_cpu, minlength = num_total_slots).tolist()
            csr_tokens_cpu = src_cpu.argsort(stable = True).to(torch.int32)

        starts, ends, c_slots, ptr = [], [], [], [0]
        off = 0
        for s_id, cnt in enumerate(counts):
            for step_off in range(0, cnt, chunk_size):
                starts.append(off + step_off)
                ends.append(off + min(cnt, step_off + chunk_size))
                c_slots.append(s_id)
            off += cnt
            ptr.append(len(starts))

        num_chunks = len(starts)
        packed = cat((
            src_cpu.to(torch.int32),
            csr_tokens_cpu,
            torch.tensor(starts, dtype = torch.int32),
            torch.tensor(ends, dtype = torch.int32),
            torch.tensor(c_slots, dtype = torch.int32),
            torch.tensor(ptr, dtype = torch.int32),
        ), dim = 0).to(device)

        slot_idx_i32, csr_tokens, chunk_starts, chunk_ends, chunk_slots, slot_chunk_ptr = packed.split(
            (n_tok, n_tok, num_chunks, num_chunks, num_chunks, num_total_slots + 1), dim = 0
        )

        return SlotCSRPlan(slot_idx_i32, csr_tokens, chunk_starts, chunk_ends, chunk_slots, slot_chunk_ptr, num_chunks, num_total_slots)

class _MPSSlotAdaLNPreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, film_tbl: Tensor, csr: SlotCSRPlan, eps: float) -> Tensor:
        orig_shape, dim = x.shape, x.shape[-1]
        x_2d = x.reshape(-1, dim).contiguous()
        n_tok = x_2d.shape[0]
        film_2d = film_tbl.contiguous()
        out_2d = torch.empty_like(x_2d)

        if n_tok == 0:
            empty_f = torch.empty((0,), device = x.device, dtype = torch.float32)
            ctx.save_for_backward(x_2d, film_2d, empty_f, empty_f)
            ctx.meta = (csr, orig_shape, 64)
            return out_2d.view(orig_shape)

        mean = torch.empty((n_tok,), device = x.device, dtype = torch.float32)
        rstd = torch.empty((n_tok,), device = x.device, dtype = torch.float32)
        tg_size = pick_tg_size(dim)

        _compile_mps_slot_lib(x_2d.dtype, tg_size).pre_fwd(
            x_2d, film_2d, csr.slot_idx_i32, out_2d, mean, rstd,
            (n_tok, dim, csr.num_total_slots, 0),
            (float(eps), 1.0 / dim, 0.0, 0.0),
            threads = (tg_size, n_tok, 1),
            group_size = (tg_size, 1, 1)
        )

        ctx.save_for_backward(x_2d, film_2d, mean, rstd)
        ctx.meta = (csr, orig_shape, tg_size)
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, film_2d, mean, rstd = ctx.saved_tensors
        csr, orig_shape, tg_size = ctx.meta
        dim, n_tok, u_total = orig_shape[-1], x_2d.shape[0], csr.num_total_slots

        if n_tok == 0:
            return torch.empty(orig_shape, device = x_2d.device, dtype = x_2d.dtype), torch.zeros_like(film_2d), None, None

        dy_2d = grad_out.reshape(-1, dim).to(x_2d.dtype).contiguous()
        lib = _compile_mps_slot_lib(x_2d.dtype, tg_size)

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            lib.pre_bwd_dx(
                dy_2d, x_2d, film_2d, csr.slot_idx_i32, mean, rstd, dx_2d,
                (n_tok, dim, u_total, 0),
                (0.0, 1.0 / dim, 0.0, 0.0),
                threads = (tg_size, n_tok, 1),
                group_size = (tg_size, 1, 1)
            )
            dx = dx_2d.view(orig_shape)

        d_film = None
        if ctx.needs_input_grad[1]:
            d_film = torch.empty_like(film_2d)
            partial = torch.empty((csr.num_chunks, 2 * dim), device = x_2d.device, dtype = torch.float32)
            lib.pre_bwd_dfilm_chunk(
                dy_2d, x_2d, mean, rstd, csr.csr_tokens, csr.chunk_starts, csr.chunk_ends, partial,
                (n_tok, dim, csr.num_chunks, 0),
                threads = (dim, csr.num_chunks, 1),
                group_size = (min(256, dim), 1, 1)
            )
            w = 2 * dim
            lib.slot_finalize(
                partial, csr.slot_chunk_ptr, d_film,
                (w, u_total, 0, 0),
                threads = (w, u_total, 1),
                group_size = (min(256, w), 1, 1)
            )

        return dx, d_film, None, None

class _MPSSlotAdaLNPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, gate_tbl: Tensor, csr: SlotCSRPlan) -> Tensor:
        orig_shape, dim = x.shape, x.shape[-1]
        x_2d = x.reshape(-1, dim).contiguous()
        n_tok = x_2d.shape[0]
        gate_2d = gate_tbl.contiguous()
        out_2d = torch.empty_like(x_2d)
        tg_size = pick_tg_size(dim)

        if n_tok > 0:
            _compile_mps_slot_lib(x_2d.dtype, tg_size).post_mul(
                x_2d, gate_2d, csr.slot_idx_i32, out_2d,
                (n_tok, dim, csr.num_total_slots, 0),
                threads = (dim, n_tok, 1),
                group_size = (min(256, dim), 1, 1)
            )

        ctx.save_for_backward(x_2d, gate_2d)
        ctx.meta = (csr, orig_shape, tg_size)
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_2d, gate_2d = ctx.saved_tensors
        csr, orig_shape, tg_size = ctx.meta
        dim, n_tok, u_total = orig_shape[-1], x_2d.shape[0], csr.num_total_slots

        if n_tok == 0:
            return torch.empty(orig_shape, device = x_2d.device, dtype = x_2d.dtype), torch.zeros_like(gate_2d), None

        dy_2d = grad_out.reshape(-1, dim).to(x_2d.dtype).contiguous()
        lib = _compile_mps_slot_lib(x_2d.dtype, tg_size)
        gx = min(256, dim)

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            lib.post_mul(
                dy_2d, gate_2d, csr.slot_idx_i32, dx_2d,
                (n_tok, dim, u_total, 0),
                threads = (dim, n_tok, 1),
                group_size = (gx, 1, 1)
            )
            dx = dx_2d.view(orig_shape)

        d_gate = None
        if ctx.needs_input_grad[1]:
            d_gate = torch.empty_like(gate_2d)
            partial = torch.empty((csr.num_chunks, dim), device = x_2d.device, dtype = torch.float32)
            lib.post_bwd_dgate_chunk(
                dy_2d, x_2d, csr.csr_tokens, csr.chunk_starts, csr.chunk_ends, partial,
                (n_tok, dim, csr.num_chunks, 0),
                threads = (dim, csr.num_chunks, 1),
                group_size = (gx, 1, 1)
            )
            lib.slot_finalize(
                partial, csr.slot_chunk_ptr, d_gate,
                (dim, u_total, 0, 0),
                threads = (dim, u_total, 1),
                group_size = (gx, 1, 1)
            )

        return dx, d_gate, None

# pure-pytorch fallback (atomic-free gemm backward)

class _SlotGatherGemmBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table: Tensor, flat_idx: Tensor, reduce_mat: Tensor) -> Tensor:
        ctx.save_for_backward(reduce_mat)
        return table.index_select(0, flat_idx)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (reduce_mat,) = ctx.saved_tensors
        return reduce_mat.to(grad_out.dtype) @ grad_out, None, None

def _build_reduce_mat(flat_idx: Tensor, num_total_slots: int) -> Tensor | None:
    n_tok = flat_idx.shape[0]
    if n_tok == 0 or num_total_slots <= 0 or (num_total_slots * n_tok) > _REDUCE_MAT_MAX_ELEMS:
        return None
    mat = torch.zeros((num_total_slots, n_tok), device = flat_idx.device, dtype = torch.float32)
    mat.scatter_(0, flat_idx.unsqueeze(0), 1.0)
    return mat

# slot layout & runtime conditioning state

class _SlotIndexCache:
    @property
    def num_total_slots(self) -> int:
        return self.num_mod_slots + 1

    def get_reduce_mat(self) -> Tensor | None:
        if exists(getattr(self, 'layout', None)):
            return self.layout.get_reduce_mat()
        if not self._reduce_mat_built:
            with torch.inference_mode(False), torch.no_grad():
                self._reduce_mat = _build_reduce_mat(self._flat_slot_idx(), self.num_total_slots)
            self._reduce_mat_built = True
        return self._reduce_mat

    def get_csr_plan(self) -> SlotCSRPlan | None:
        if exists(getattr(self, 'layout', None)):
            return self.layout.get_csr_plan()
        if not exists(self._csr_plan) and exists(self.slot_idx_cpu):
            self._csr_plan = _build_csr_plan(self.slot_idx_cpu, self.num_total_slots, self._flat_slot_idx().device)
        return self._csr_plan

def _select_1d(src: Tensor, sel: slice | Tensor) -> Tensor:
    flat = src.reshape(-1)
    return flat[sel] if isinstance(sel, slice) else flat.index_select(0, sel)

def _select_rows(src: Tensor, sel: slice | Tensor | None) -> Tensor:
    if not exists(sel):
        return src
    return src[sel] if isinstance(sel, slice) else src.index_select(0, sel)

def _constant_step_slice(indices: list[int]) -> slice | None:
    n = len(indices)
    if n == 0:
        return slice(0, 0)
    first = indices[0]
    if n == 1:
        return slice(first, first + 1)
    step = indices[1] - first
    if step > 0 and all(indices[i] == first + i * step for i in range(2, n)):
        return slice(first, first + n * step, step)
    return None

@dataclass(eq = False)
class _ExpertSlotPlan(_SlotIndexCache):
    num_mod_slots: int
    slot_idx_2d: Tensor
    slot_idx_flat: Tensor
    slot_idx_cpu: Tensor | None = None
    cond_sel: slice | Tensor | None = None
    all_single_mod: bool = False
    _reduce_mat: Tensor | None = None
    _reduce_mat_built: bool = False
    _csr_plan: SlotCSRPlan | None = None

    def _flat_slot_idx(self) -> Tensor:
        return self.slot_idx_flat

def _build_expert_slot_plans(
    slot_idx_2d: Tensor,
    slot_idx_cpu: Tensor | None,
    num_mod_slots: int,
    expert_route
) -> tuple[_ExpertSlotPlan, ...]:
    device = slot_idx_2d.device
    num_active = len(expert_route.active)

    if num_mod_slots == 0:
        empty = slot_idx_2d.new_empty((0,))
        return tuple(
            _ExpertSlotPlan(
                num_mod_slots = 0,
                slot_idx_2d = empty,
                slot_idx_flat = empty,
                slot_idx_cpu = None,
                cond_sel = slice(0, 0)
            )
            for _ in range(num_active)
        )

    cpu_chunks = expert_route.split_cpu(slot_idx_cpu)
    if not exists(slot_idx_cpu) or any(not exists(c) for c in cpu_chunks):
        slot_chunks = expert_route.split(slot_idx_2d)
        return tuple(
            _ExpertSlotPlan(
                num_mod_slots = num_mod_slots,
                slot_idx_2d = s_chunk,
                slot_idx_flat = s_chunk.reshape(-1).contiguous(),
                slot_idx_cpu = s_cpu,
                cond_sel = None
            )
            for s_chunk, s_cpu in zip(slot_chunks, cpu_chunks)
        )

    # compact each expert's slots on CPU to only the global slots its tokens reference,
    # coalescing all remapped index buffers into a single H2D transfer

    with torch.inference_mode(False), torch.no_grad():
        empty_dev = slot_idx_2d.new_empty((0,))
        specs: list[tuple[int, Tensor | None, tuple[int, ...] | None, slice | Tensor | None, bool]] = []
        staged: list[Tensor] = []

        def stage(t: Tensor) -> int:
            idx = len(staged)
            staged.append(t.reshape(-1))
            return idx

        slot_stage_ids: list[int | None] = []
        cond_stage_ids: list[int | None] = []

        for s_cpu in cpu_chunks:
            flat_cpu = s_cpu.reshape(-1)
            if flat_cpu.numel() == 0:
                specs.append((0, None, None, slice(0, 0), False))
                slot_stage_ids.append(None)
                cond_stage_ids.append(None)
                continue

            counts = torch.bincount(flat_cpu, minlength = num_mod_slots + 1)
            used_slots = torch.nonzero(counts[1:] > 0, as_tuple = False).squeeze(-1) + 1
            k = int(used_slots.numel())

            if k == 0:
                specs.append((0, None, None, slice(0, 0), False))
                slot_stage_ids.append(None)
                cond_stage_ids.append(None)
                continue

            all_single = (k == 1 and int(counts[0].item()) == 0)
            if k == num_mod_slots:
                local_cpu = s_cpu.contiguous()
                cond_sel: slice | Tensor | None = None
                c_sid = None
            else:
                if all_single:
                    local_cpu = None
                else:
                    remap = torch.zeros((num_mod_slots + 1,), dtype = torch.int64)
                    remap[used_slots] = torch.arange(1, k + 1, dtype = torch.int64)
                    local_cpu = remap[s_cpu].contiguous()
                cond_idxs = used_slots - 1
                sl = _constant_step_slice(cond_idxs.tolist())
                if exists(sl):
                    cond_sel = sl
                    c_sid = None
                else:
                    cond_sel = None
                    c_sid = stage(cond_idxs)

            if all_single:
                specs.append((1, None, None, cond_sel, True))
                slot_stage_ids.append(None)
                cond_stage_ids.append(c_sid)
            else:
                specs.append((k, local_cpu, tuple(local_cpu.shape), cond_sel, False))
                slot_stage_ids.append(stage(local_cpu))
                cond_stage_ids.append(c_sid)

        if staged:
            lens = [t.shape[0] for t in staged]
            packed = (staged[0] if len(staged) == 1 else cat(staged, dim = 0)).to(device)
            dev_bufs = packed.split(lens, dim = 0) if len(staged) > 1 else (packed,)
        else:
            dev_bufs = ()

        plans: list[_ExpertSlotPlan] = []
        for (k, local_cpu, local_shape, cond_sel, all_single), s_sid, c_sid in zip(specs, slot_stage_ids, cond_stage_ids):
            if exists(s_sid):
                s_flat = dev_bufs[s_sid]
                s_2d = s_flat.view(local_shape)
            else:
                s_flat = s_2d = empty_dev
            eff_cond_sel = dev_bufs[c_sid] if exists(c_sid) else cond_sel
            plans.append(_ExpertSlotPlan(
                num_mod_slots = k,
                slot_idx_2d = s_2d,
                slot_idx_flat = s_flat,
                slot_idx_cpu = local_cpu,
                cond_sel = eff_cond_sel,
                all_single_mod = all_single
            ))

        return tuple(plans)

@dataclass(eq = False)
class SlotLayout(_SlotIndexCache):
    batch: int
    total_len: int
    num_mod_slots: int
    slot_idx: Tensor
    slot_idx_cpu: Tensor | None = None
    include_clean_one: bool = False
    clean_time_sel: slice | Tensor | None = None
    noisy_time_sel: slice | Tensor | None = None
    all_single_mod: bool = False
    _one_t: Tensor | None = None
    _reduce_mat: Tensor | None = None
    _reduce_mat_built: bool = False
    _csr_plan: SlotCSRPlan | None = None
    _padded_cache: dict[int, SlotLayout] = field(default_factory = dict)
    _expert_plans_cache: list[tuple[object, tuple[_ExpertSlotPlan, ...]]] = field(default_factory = list)

    def _flat_slot_idx(self) -> Tensor:
        return self.slot_idx.reshape(-1)

    def get_expert_plans(self, expert_route) -> tuple[_ExpertSlotPlan, ...]:
        for cached_route, plans in self._expert_plans_cache:
            if cached_route is expert_route:
                return plans
            if (
                cached_route.batch_shape == expert_route.batch_shape
                and cached_route.active == expert_route.active
                and cached_route.uniform == expert_route.uniform
                and cached_route.is_sorted == expert_route.is_sorted
                and (
                    expert_route.is_sorted
                    or (
                        exists(cached_route.order_cpu)
                        and exists(expert_route.order_cpu)
                        and torch.equal(cached_route.order_cpu, expert_route.order_cpu)
                    )
                )
            ):
                return plans
        plans = _build_expert_slot_plans(self.slot_idx, self.slot_idx_cpu, self.num_mod_slots, expert_route)
        if len(self._expert_plans_cache) >= 4:
            self._expert_plans_cache.pop(0)
        self._expert_plans_cache.append((expert_route, plans))
        return plans

    def gather_compact_times(self, times_aligned: Tensor, context_times: Tensor | None = None) -> Tensor:
        if self.num_mod_slots == 0:
            return times_aligned.new_empty((0,))

        parts: list[Tensor] = []

        if self.include_clean_one:
            if not exists(self._one_t) or self._one_t.device != times_aligned.device or self._one_t.dtype != times_aligned.dtype:
                with torch.inference_mode(False), torch.no_grad():
                    self._one_t = torch.ones((1,), device = times_aligned.device, dtype = times_aligned.dtype)
            parts.append(self._one_t)

        if exists(self.clean_time_sel):
            parts.append(_select_1d(context_times if exists(context_times) else times_aligned, self.clean_time_sel))

        if exists(self.noisy_time_sel):
            parts.append(_select_1d(times_aligned, self.noisy_time_sel))

        return parts[0] if len(parts) == 1 else cat(parts, dim = 0)

    def build_time_cond(self, times_aligned: Tensor, context_times: Tensor | None = None) -> SlotTimeCond:
        return SlotTimeCond(layout = self, compact_times = self.gather_compact_times(times_aligned, context_times = context_times))

    def pad_right_zero(self, pad_len: int) -> SlotLayout:
        if pad_len <= 0:
            return self
        cached = self._padded_cache.get(pad_len)
        if exists(cached):
            return cached

        with torch.inference_mode(False), torch.no_grad():
            padded_idx = F.pad(self.slot_idx, (0, pad_len), value = 0).contiguous()
            padded_cpu = F.pad(self.slot_idx_cpu, (0, pad_len), value = 0).contiguous() if exists(self.slot_idx_cpu) else None

        out = SlotLayout(
            batch = self.batch,
            total_len = self.total_len + pad_len,
            num_mod_slots = self.num_mod_slots,
            slot_idx = padded_idx,
            slot_idx_cpu = padded_cpu,
            include_clean_one = self.include_clean_one,
            clean_time_sel = self.clean_time_sel,
            noisy_time_sel = self.noisy_time_sel,
            all_single_mod = False,
            _one_t = self._one_t,
        )
        self._padded_cache[pad_len] = out
        return out

@dataclass(eq = False)
class SlotTimeCond:
    layout: SlotLayout
    compact_times: Tensor

    @property
    def num_mod_slots(self) -> int:
        return self.layout.num_mod_slots

    def pad_right_zero(self, pad_len: int) -> SlotTimeCond:
        if pad_len <= 0:
            return self
        return SlotTimeCond(layout = self.layout.pad_right_zero(pad_len), compact_times = self.compact_times)

@dataclass(eq = False)
class ResolvedSlotCond(_SlotIndexCache):
    cond_mod: Tensor
    slot_idx_2d: Tensor
    slot_idx_flat: Tensor
    num_mod_slots: int
    layout: _SlotIndexCache | None = None
    slot_idx_cpu: Tensor | None = None
    all_single_mod: bool = False
    _reduce_mat: Tensor | None = None
    _reduce_mat_built: bool = False
    _csr_plan: SlotCSRPlan | None = None

    def _flat_slot_idx(self) -> Tensor:
        return self.slot_idx_flat

def resolve_slot_time_cond(slot_time_cond: SlotTimeCond, to_time_cond) -> ResolvedSlotCond:
    layout = slot_time_cond.layout
    cond_mod = to_time_cond(slot_time_cond.compact_times.unsqueeze(0)).squeeze(0)
    return ResolvedSlotCond(
        cond_mod = cond_mod,
        slot_idx_2d = layout.slot_idx,
        slot_idx_flat = layout.slot_idx.reshape(-1),
        num_mod_slots = layout.num_mod_slots,
        layout = layout,
        slot_idx_cpu = layout.slot_idx_cpu,
        all_single_mod = layout.all_single_mod
    )

def split_slot_cond_for_experts(resolved: ResolvedSlotCond, expert_route) -> tuple[ResolvedSlotCond, ...]:
    if isinstance(resolved.layout, SlotLayout):
        plans = resolved.layout.get_expert_plans(expert_route)
    else:
        plans = _build_expert_slot_plans(resolved.slot_idx_2d, resolved.slot_idx_cpu, resolved.num_mod_slots, expert_route)

    return tuple(
        ResolvedSlotCond(
            cond_mod = _select_rows(resolved.cond_mod, plan.cond_sel),
            slot_idx_2d = plan.slot_idx_2d,
            slot_idx_flat = plan.slot_idx_flat,
            num_mod_slots = plan.num_mod_slots,
            layout = plan,
            slot_idx_cpu = plan.slot_idx_cpu,
            all_single_mod = plan.all_single_mod
        )
        for plan in plans
    )

def build_chunked_slot_time_cond(
    slot_idx_cpu: Tensor,
    compact_times: Tensor,
    device: torch.device
) -> SlotTimeCond:
    batch, total_len = slot_idx_cpu.shape
    num_mod_slots = int(compact_times.shape[0])
    all_single = num_mod_slots == 1 and bool((slot_idx_cpu == 1).all().item())
    with torch.inference_mode(False), torch.no_grad():
        slot_idx_dev = slot_idx_cpu.to(device)
    layout = SlotLayout(
        batch = batch,
        total_len = total_len,
        num_mod_slots = num_mod_slots,
        slot_idx = slot_idx_dev,
        slot_idx_cpu = slot_idx_cpu,
        all_single_mod = all_single
    )
    return SlotTimeCond(layout = layout, compact_times = compact_times.to(device))

# entrypoints called by `AdaNorm.forward`

def _can_use_mps_slot(x: Tensor, out_dtype: torch.dtype) -> bool:
    return (
        x.device.type == 'mps'
        and x.shape[-1] > 0
        and use_fused_adanorm_enabled()
        and mps_shader_supported(out_dtype)
    )

def _zero_touch(out: Tensor, fn, cond: Tensor) -> Tensor:
    if not torch.is_grad_enabled():
        return out
    return out + (fn(cond).sum() * 0.).to(out.dtype)

def _zero_touch_param(out: Tensor, param: Tensor) -> Tensor:
    if not torch.is_grad_enabled():
        return out
    return out + (param.sum() * 0.).to(out.dtype)

def _slot_gather(table: Tensor, slot_cond: ResolvedSlotCond) -> Tensor:
    if torch.is_grad_enabled():
        rmat = slot_cond.get_reduce_mat()
        if exists(rmat):
            return _SlotGatherGemmBwd.apply(table, slot_cond.slot_idx_flat, rmat)
    return table.index_select(0, slot_cond.slot_idx_flat)

def slot_adanorm_pre(x: Tensor, layernorm, layernorm_gamma: Tensor, to_film, slot_cond: ResolvedSlotCond) -> Tensor:
    if slot_cond.num_mod_slots == 0:
        h = layernorm(x)
        return _zero_touch(h * (layernorm_gamma + 1.).to(h.dtype), to_film, slot_cond.cond_mod)

    film_mod = to_film(slot_cond.cond_mod)
    if slot_cond.all_single_mod:
        g_mod, b_mod = film_mod.chunk(2, dim = -1)
        out = layernorm(x) * (g_mod + 1.) + b_mod
        return _zero_touch_param(out, layernorm_gamma)

    if can_use_triton_slot_adanorm(x, film_mod):
        csr = slot_cond.get_csr_plan()
        if exists(csr):
            return triton_slot_adanorm_pre(x, film_mod, layernorm_gamma, csr, float(layernorm.eps))

    g_mod, b_mod = film_mod.chunk(2, dim = -1)
    txt_scale = (layernorm_gamma + 1.).to(g_mod.dtype)
    txt_sb = cat((txt_scale, txt_scale.new_zeros(txt_scale.shape)), dim = -1).unsqueeze(0)
    film_tbl = cat((txt_sb, cat((g_mod + 1., b_mod), dim = -1)), dim = 0)

    out_dtype = torch.promote_types(x.dtype, film_tbl.dtype)
    if _can_use_mps_slot(x, out_dtype):
        csr = slot_cond.get_csr_plan()
        if exists(csr):
            return _MPSSlotAdaLNPreFn.apply(x.to(out_dtype), film_tbl.to(out_dtype), csr, float(layernorm.eps))

    h = layernorm(x)
    scale, beta = _slot_gather(film_tbl, slot_cond).view(*x.shape[:-1], 2 * x.shape[-1]).chunk(2, dim = -1)
    return h * scale + beta

def slot_adanorm_post(x: Tensor, layerscale: Tensor, to_ada_ln_zero, slot_cond: ResolvedSlotCond) -> Tensor:
    if slot_cond.num_mod_slots == 0:
        return _zero_touch(x * (layerscale + 1.).to(x.dtype), to_ada_ln_zero, slot_cond.cond_mod)

    gate_logits = to_ada_ln_zero(slot_cond.cond_mod)
    if slot_cond.all_single_mod:
        return _zero_touch_param(x * gate_logits.sigmoid(), layerscale)

    if can_use_triton_slot_adanorm(x, gate_logits):
        csr = slot_cond.get_csr_plan()
        if exists(csr):
            return triton_slot_adanorm_post(x, gate_logits, layerscale, csr)

    gate_mod = gate_logits.sigmoid()
    gate_tbl = cat(((layerscale + 1.).to(gate_mod.dtype).unsqueeze(0), gate_mod), dim = 0)

    out_dtype = torch.promote_types(x.dtype, gate_tbl.dtype)
    if _can_use_mps_slot(x, out_dtype):
        csr = slot_cond.get_csr_plan()
        if exists(csr):
            return _MPSSlotAdaLNPostFn.apply(x.to(out_dtype), gate_tbl.to(out_dtype), csr)

    return x * _slot_gather(gate_tbl, slot_cond).view_as(x)
