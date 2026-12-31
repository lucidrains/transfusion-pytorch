from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache

import torch
from torch import Tensor, is_tensor

from einops import rearrange
from torch_einops_utils.shape import shape, exists, default, divisible_by

from .attn_rules import ROLE_PAD, ROLE_CAUSAL, ROLE_BIDIR, ROLE_PREFIX_FRAME, ROLE_NOISY, ROLE_NOISY_CAUSAL
from .modality_processing import BC_PAD_BLOCK

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# triton transfusion attention
# block-sparse flash attention for causal, bidirectional modality, block-causal [C || Z],
# and general chunk/modality-graph [C || Z || P] attention masks

# constants

LOG2E = 1.4426950408889634
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

MASK_NONE = 0
MASK_CAUSAL = 1
MASK_ROW_END = 2
MASK_BLOCK_CAUSAL = 3
MASK_CHUNK = 4
MASK_DENSE = 5

TILE_EMPTY = 0
TILE_PARTIAL = 1
TILE_FULL = 2

# helpers & capability checks

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def next_pow2_ge16(val: int) -> int:
    return max(16, 1 << (val - 1).bit_length())

def is_triton_interpret() -> bool:
    return os.environ.get('TRITON_INTERPRET') == '1'

def is_triton_transfusion_available() -> bool:
    if not HAS_TRITON:
        return False

    has_gpu = torch.cuda.is_available() or (hasattr(torch, 'xpu') and torch.xpu.is_available())
    return has_gpu or is_triton_interpret()

def assert_triton_transfusion_available():
    assert HAS_TRITON, 'triton is required for triton_transfusion_attention'
    assert is_triton_transfusion_available(), 'CUDA / ROCm / XPU (or TRITON_INTERPRET=1) is required for triton_transfusion_attention'

def is_valid_triton_device(device: torch.device) -> bool:
    return device.type in ('cuda', 'xpu') or (device.type == 'cpu' and is_triton_interpret())

def is_supported_triton_dtype(dtype: torch.dtype, device: torch.device) -> bool:
    if dtype not in SUPPORTED_DTYPES:
        return False

    if device.type == 'cuda' and not is_triton_interpret():
        major, _ = torch.cuda.get_device_capability(device)
        if major < 7 or (dtype == torch.bfloat16 and major < 8):
            return False

    return True

def sample_rng_seed(dropout_p: float) -> int:
    return int(torch.randint(0, 2**31 - 1, (1,)).item()) if dropout_p > 0. else 0

def needs_autograd(*tensors: Tensor | None) -> bool:
    return torch.is_grad_enabled() and any(exists(t) and t.requires_grad for t in tensors)

@lru_cache(maxsize = 16)
def _cached_dummy_buffers(device_type: str, device_index: int | None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    device = torch.device(device_type) if not exists(device_index) else torch.device(device_type, device_index)
    return (
        torch.zeros(1, dtype = torch.uint8, device = device),
        torch.zeros(1, dtype = torch.int32, device = device),
        torch.zeros(1, dtype = torch.int64, device = device),
        torch.zeros(1, dtype = torch.float32, device = device),
    )

def dummy_buffers(device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _cached_dummy_buffers(device.type, device.index)

def empty_attn_out(q: Tensor, v: Tensor, *grad_inputs: Tensor | None, return_lse: bool = False):
    batch, heads, q_len, _ = shape(q, 'b h n d')
    out = torch.zeros((batch, heads, q_len, v.shape[-1]), dtype = q.dtype, device = q.device)
    if needs_autograd(*grad_inputs):
        zero = sum(t.reshape(-1)[:0].sum() for t in grad_inputs if exists(t) and t.requires_grad)
        out = out + zero.to(out.dtype)
    if return_lse:
        return out, torch.full((batch, heads, q_len), float('inf'), dtype = torch.float32, device = q.device)
    return out

def valid_attn_shapes(q: Tensor, k: Tensor, v: Tensor) -> bool:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    batch, heads, _, dim_qk = shape(q, 'b h n d')
    bk, kv_heads, k_len, dim_k = shape(k, 'b h n d')
    bv, kv_heads_v, v_len, dim_v = shape(v, 'b h n d')
    if bk != batch or bv != batch or kv_heads_v != kv_heads or k_len != v_len or dim_k != dim_qk:
        return False
    if heads <= 0 or kv_heads <= 0 or not divisible_by(heads, kv_heads):
        return False
    return 1 <= dim_qk <= 256 and 1 <= dim_v <= 256

def can_use_triton_transfusion(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    dropout_p: float = 0.
) -> bool:
    if not is_triton_transfusion_available() or not is_valid_triton_device(q.device) or not (0. <= dropout_p < 1.):
        return False

    if not (k.device == q.device == v.device):
        return False

    if not (is_supported_triton_dtype(q.dtype, q.device) and k.dtype == q.dtype == v.dtype):
        return False

    return valid_attn_shapes(q, k, v)

def dot_precision_for_dtype(dtype: torch.dtype, device: torch.device) -> str:
    if dtype == torch.float32 and device.type == 'cuda' and torch.backends.cuda.matmul.allow_tf32:
        return 'tf32'
    return 'ieee'

def supports_ptx_tanh(device: torch.device) -> bool:
    if device.type != 'cuda' or is_triton_interpret():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (7, 5)

def softclamp_scalars(scale: float, softclamp_value: float) -> tuple[float, float, float, float]:
    scale_log2e = scale * LOG2E
    if softclamp_value > 0.:
        return scale_log2e, 1.0 / softclamp_value, scale / softclamp_value, softclamp_value * LOG2E
    return scale_log2e, 0.0, 0.0, 0.0

def pack_chunk_bitmasks(chunk_attn: Tensor) -> tuple[int, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    # pack Bool[b, c, c] into 64/128-bit register bitmasks (and transposes for bwd_dkv)
    batch, _, c_dim = shape(chunk_attn, 'b i j')
    if c_dim > 128:
        return 0, None, None, None, None

    device = chunk_attn.device
    if c_dim == 0:
        z = torch.zeros((batch, 1), dtype = torch.int64, device = device)
        return 64, z, None, z, None

    ca = chunk_attn.bool().to(torch.int64)

    def pack_slice(s: int, e: int) -> tuple[Tensor, Tensor]:
        bits = torch.ones(1, device = device, dtype = torch.int64) << torch.arange(e - s, device = device, dtype = torch.int64)
        fwd = (ca[:, :, s:e] * bits.view(1, 1, -1)).sum(dim = -1).contiguous()
        bwd = (ca[:, s:e, :] * bits.view(1, -1, 1)).sum(dim = -2).contiguous()
        return fwd, bwd

    mask_lo, mask_t_lo = pack_slice(0, min(c_dim, 64))
    if c_dim <= 64:
        return 64, mask_lo, None, mask_t_lo, None

    mask_hi, mask_t_hi = pack_slice(64, c_dim)
    return 128, mask_lo, mask_hi, mask_t_lo, mask_t_hi

# attention mask plan (built once per forward and reused across all transformer layers)

@dataclass
class _BlockTable:
    block_m: int
    block_n: int
    kv_full_idx: Tensor
    kv_full_cnt: Tensor
    kv_part_idx: Tensor
    kv_part_cnt: Tensor
    tile_state: Tensor
    q_full_idx: Tensor | None = None
    q_full_cnt: Tensor | None = None
    q_part_idx: Tensor | None = None
    q_part_cnt: Tensor | None = None

@dataclass
class TransfusionAttnPlan:
    mode: int
    row_end: Tensor | None = None           # Int32[b, n_q]
    noisy_block_id: Tensor | None = None    # Int32[b, n_k]
    is_excluded: Tensor | None = None       # Uint8[b, n_k]
    tok_chunk_id: Tensor | None = None      # Int32[b, n_k]
    tok_role: Tensor | None = None          # Int32[b, n_k]
    chunk_attn: Tensor | None = None        # Uint8[b, c, c]
    chunk_mask_lo: Tensor | None = None     # Int64[b, c] (packed bitmask for chunks 0..63)
    chunk_mask_hi: Tensor | None = None     # Int64[b, c] (packed bitmask for chunks 64..127)
    chunk_mask_t_lo: Tensor | None = None   # Int64[b, c] (transposed packed bitmask for bwd_dkv)
    chunk_mask_t_hi: Tensor | None = None   # Int64[b, c]
    chunk_bits: int = 0                     # 64, 128, or 0 (byte gather fallback for > 128 chunks)
    chunk_stride: int = 1
    q_offset: int = 0
    dense_mask: Tensor | None = None        # Uint8[...]
    dense_is_key_only: bool = False
    dense_causal: bool = False
    _tables: dict[tuple[int, int, int, int], _BlockTable] = field(default_factory = dict, repr = False)
    _mps_tables: dict[tuple, tuple[Tensor, Tensor, Tensor, Tensor]] = field(default_factory = dict, repr = False)

    @property
    def uses_block_table(self) -> bool:
        return self.mode in (MASK_ROW_END, MASK_BLOCK_CAUSAL, MASK_CHUNK)

    def struct_ptrs(self, device: torch.device) -> tuple[Tensor, ...]:
        du8, di32, _, _ = dummy_buffers(device)
        return (
            default(self.dense_mask, du8),
            default(self.row_end, di32),
            default(self.noisy_block_id, di32),
            default(self.is_excluded, du8),
            default(self.tok_chunk_id, di32),
            default(self.tok_role, di32),
            default(self.chunk_attn, du8),
        )

    def chunk_bitmask_ptrs(self, device: torch.device, *, transposed: bool = False) -> tuple[Tensor, Tensor]:
        _, _, di64, _ = dummy_buffers(device)
        lo = self.chunk_mask_t_lo if transposed else self.chunk_mask_lo
        hi = self.chunk_mask_t_hi if transposed else self.chunk_mask_hi
        return default(lo, di64), default(hi, di64)

    def kernel_flags(self) -> dict:
        return dict(
            MASK_MODE = self.mode,
            HAS_EXCLUDED = exists(self.is_excluded),
            CHUNK_BITS = self.chunk_bits,
            DENSE_KEY_ONLY = self.dense_is_key_only,
            DENSE_CAUSAL = self.dense_causal,
        )

    @classmethod
    def full(cls) -> TransfusionAttnPlan:
        return cls(mode = MASK_NONE)

    @classmethod
    def causal(cls) -> TransfusionAttnPlan:
        return cls(mode = MASK_CAUSAL)

    @classmethod
    def from_row_end(
        cls,
        row_end: Tensor,
        is_excluded: Tensor | None = None,
        q_offset: int = 0
    ) -> TransfusionAttnPlan:
        return cls(
            mode = MASK_ROW_END,
            row_end = row_end.to(dtype = torch.int32).contiguous(),
            is_excluded = is_excluded.to(dtype = torch.uint8).contiguous() if exists(is_excluded) else None,
            q_offset = int(q_offset)
        )

    @classmethod
    def from_modality_positions(
        cls,
        seq_len: int,
        modality_positions: Tensor,
        excluded_spans: Tensor | None = None,
        q_offset: int = 0,
        q_len: int | None = None
    ) -> TransfusionAttnPlan:
        device = modality_positions.device
        batch = modality_positions.shape[0]
        seq = torch.arange(seq_len, device = device, dtype = torch.int32)
        row_end = (seq + 1).unsqueeze(0).expand(batch, seq_len).clone()

        if modality_positions.numel() > 0:
            _, offsets, lengths = modality_positions.to(dtype = torch.int32).unbind(dim = -1)
            ends = offsets + lengths
            seq_v = seq.view(1, 1, seq_len)
            in_mod = (seq_v >= offsets.unsqueeze(-1)) & (seq_v < ends.unsqueeze(-1)) & (lengths > 0).unsqueeze(-1)
            mod_ends = torch.where(in_mod, ends.unsqueeze(-1), 0).amax(dim = 1)
            row_end = torch.maximum(row_end, mod_ends)

        if exists(q_len) and (q_offset != 0 or q_len != seq_len):
            row_end = row_end[:, q_offset : q_offset + q_len]

        is_excluded = None
        if exists(excluded_spans) and excluded_spans.numel() > 0:
            starts, ends = excluded_spans.to(dtype = torch.int32).unbind(dim = -1)
            seq_v = seq.view(1, 1, seq_len)
            is_ex = ((seq_v >= starts.unsqueeze(-1)) & (seq_v < ends.unsqueeze(-1))).any(dim = 1)
            is_excluded = is_ex.to(dtype = torch.uint8).contiguous()

        return cls(
            mode = MASK_ROW_END,
            row_end = row_end.contiguous(),
            is_excluded = is_excluded,
            q_offset = int(q_offset)
        )

    @classmethod
    def from_block_causal(
        cls,
        clean_row_end: Tensor,
        noisy_block_id: Tensor,
        is_excluded: Tensor | None = None,
        q_offset: int = 0
    ) -> TransfusionAttnPlan:
        return cls(
            mode = MASK_BLOCK_CAUSAL,
            row_end = clean_row_end.to(dtype = torch.int32).contiguous(),
            noisy_block_id = noisy_block_id.to(dtype = torch.int32).contiguous(),
            is_excluded = is_excluded.to(dtype = torch.uint8).contiguous() if exists(is_excluded) else None,
            q_offset = int(q_offset)
        )

    @classmethod
    def from_chunk_attn(
        cls,
        tok_chunk_id: Tensor,
        tok_role: Tensor,
        chunk_attn: Tensor,
        q_offset: int = 0
    ) -> TransfusionAttnPlan:
        batch, c_raw, _ = shape(chunk_attn, 'b i j')
        c_dim = max(1, c_raw)
        ca_u8 = chunk_attn.to(dtype = torch.uint8).contiguous() if c_raw > 0 else torch.zeros((batch, 1, 1), dtype = torch.uint8, device = chunk_attn.device)
        chunk_bits, mask_lo, mask_hi, mask_t_lo, mask_t_hi = pack_chunk_bitmasks(chunk_attn)
        return cls(
            mode = MASK_CHUNK,
            tok_chunk_id = tok_chunk_id.to(dtype = torch.int32).contiguous(),
            tok_role = tok_role.to(dtype = torch.int32).contiguous(),
            chunk_attn = ca_u8,
            chunk_mask_lo = mask_lo,
            chunk_mask_hi = mask_hi,
            chunk_mask_t_lo = mask_t_lo,
            chunk_mask_t_hi = mask_t_hi,
            chunk_bits = chunk_bits,
            chunk_stride = c_dim,
            q_offset = int(q_offset)
        )

    @classmethod
    def from_dense(
        cls,
        attn_mask: Tensor | None = None,
        key_mask: Tensor | None = None,
        causal: bool = False
    ) -> TransfusionAttnPlan:
        if not exists(attn_mask) and not exists(key_mask):
            return cls.causal() if causal else cls.full()

        if exists(attn_mask):
            mask = attn_mask.bool()
            if exists(key_mask):
                assert key_mask.ndim == 2, f'key_mask must be 2D (batch, k_len), got {tuple(key_mask.shape)}'
                if mask.ndim == 2:
                    mask = rearrange(mask, 'i j -> 1 i j')
                assert mask.ndim in (3, 4), f'attn_mask must be 2D, 3D, or 4D, got {mask.ndim}D'

                pattern = 'b j -> b 1 j' if mask.ndim == 3 else 'b j -> b 1 1 j'
                mask = mask & rearrange(key_mask.bool(), pattern)

            return cls(
                mode = MASK_DENSE,
                dense_mask = mask.to(dtype = torch.uint8).contiguous(),
                dense_is_key_only = False,
                dense_causal = causal
            )

        assert key_mask.ndim == 2, f'key_mask must be 2D (batch, k_len), got {tuple(key_mask.shape)}'
        return cls(
            mode = MASK_DENSE,
            dense_mask = key_mask.bool().to(dtype = torch.uint8).contiguous(),
            dense_is_key_only = True,
            dense_causal = causal
        )

    def to(self, device: torch.device | str) -> TransfusionAttnPlan:
        target = torch.device(device)
        if not exists(target.index):
            if target.type == 'cuda' and torch.cuda.is_available():
                target = torch.device('cuda', torch.cuda.current_device())
            elif target.type == 'mps':
                target = torch.device('mps', 0)
            elif target.type == 'xpu' and hasattr(torch, 'xpu') and torch.xpu.is_available():
                target = torch.device('xpu', torch.xpu.current_device())

        moved = {
            f.name: t.to(target)
            for f in fields(self)
            if is_tensor(t := getattr(self, f.name)) and t.device != target
        }
        return replace(self, _tables = {}, _mps_tables = {}, **moved) if moved else self

    def dense_mask_strides(self, batch: int, heads: int, q_len: int, k_len: int) -> tuple[int, int, int]:
        if self.mode != MASK_DENSE or not exists(self.dense_mask) or self.dense_is_key_only:
            return 0, 0, 0

        m = self.dense_mask
        if m.ndim == 2:
            assert m.shape == (q_len, k_len), f'expected 2D attn_mask ({q_len}, {k_len}), got {tuple(m.shape)}'
            return 0, 0, k_len
        if m.ndim == 3:
            assert m.shape[1:] == (q_len, k_len) and m.shape[0] in (1, batch), f'invalid 3D attn_mask shape {tuple(m.shape)}'
            return (q_len * k_len if m.shape[0] == batch else 0), 0, k_len
        if m.ndim == 4:
            assert m.shape[2:] == (q_len, k_len) and m.shape[0] in (1, batch) and m.shape[1] in (1, heads), f'invalid 4D attn_mask shape {tuple(m.shape)}'
            sh = (q_len * k_len) if m.shape[1] == heads else 0
            sb = (m.shape[1] * q_len * k_len) if m.shape[0] == batch else 0
            return sb, sh, k_len

        raise AssertionError(f'attn_mask must be 2D, 3D, or 4D, got {m.ndim}D')

    def validate(self, batch: int, heads: int, q_len: int, k_len: int) -> None:
        def check_shape(t: Tensor | None, expected: tuple[int, ...], name: str):
            got = tuple(t.shape) if exists(t) else None
            assert exists(t) and got == expected, f'{name} must have shape {expected}, got {got}'

        def check_q_offset():
            assert 0 <= self.q_offset and self.q_offset + q_len <= k_len, (
                f'q_offset={self.q_offset} out of range for q_len={q_len}, k_len={k_len}'
            )

        if self.mode == MASK_ROW_END:
            check_shape(self.row_end, (batch, q_len), 'row_end')

            if exists(self.is_excluded):
                check_shape(self.is_excluded, (batch, k_len), 'is_excluded')
                check_q_offset()

        elif self.mode == MASK_BLOCK_CAUSAL:
            check_shape(self.row_end, (batch, q_len), 'clean_row_end')
            check_shape(self.noisy_block_id, (batch, k_len), 'noisy_block_id')
            check_q_offset()

            if exists(self.is_excluded):
                check_shape(self.is_excluded, (batch, k_len), 'is_excluded')

        elif self.mode == MASK_CHUNK:
            check_shape(self.tok_chunk_id, (batch, k_len), 'tok_chunk_id')
            check_shape(self.tok_role, (batch, k_len), 'tok_role')

            ca = self.chunk_attn
            ca_ok = exists(ca) and ca.ndim == 3 and ca.shape[0] == batch and ca.shape[1] == ca.shape[2]
            assert ca_ok, f'chunk_attn must have shape ({batch}, c, c), got {tuple(ca.shape) if exists(ca) else None}'

            check_q_offset()

        elif self.mode == MASK_DENSE:
            if self.dense_is_key_only:
                check_shape(self.dense_mask, (batch, k_len), 'key_mask')
            else:
                self.dense_mask_strides(batch, heads, q_len, k_len)

    def get_fwd_table(self, batch: int, q_len: int, k_len: int, block_m: int, block_n: int, device: torch.device) -> _BlockTable:
        key = (block_m, block_n, q_len, k_len)
        table = self._tables.get(key)
        if exists(table):
            return table

        num_m, num_n = ceil_div(q_len, block_m), ceil_div(k_len, block_n)

        kv_full_idx = torch.empty((batch, num_m, num_n), dtype = torch.int32, device = device)
        kv_full_cnt = torch.empty((batch, num_m), dtype = torch.int32, device = device)
        kv_part_idx = torch.empty((batch, num_m, num_n), dtype = torch.int32, device = device)
        kv_part_cnt = torch.empty((batch, num_m), dtype = torch.int32, device = device)
        tile_state = torch.empty((batch, num_m, num_n), dtype = torch.uint8, device = device)

        _, *meta_ptrs = self.struct_ptrs(device)
        mask_lo, mask_hi = self.chunk_bitmask_ptrs(device)

        _build_fwd_block_table_kernel[(num_m, batch)](
            *meta_ptrs, mask_lo, mask_hi,
            kv_full_idx, kv_full_cnt,
            kv_part_idx, kv_part_cnt,
            tile_state,
            q_len, k_len, num_m, num_n,
            self.chunk_stride, self.q_offset,
            BLOCK_M = block_m, BLOCK_N = block_n,
            MASK_MODE = self.mode,
            HAS_EXCLUDED = exists(self.is_excluded),
            CHUNK_BITS = self.chunk_bits,
            num_warps = 4, num_stages = 1
        )

        table = _BlockTable(
            block_m = block_m,
            block_n = block_n,
            kv_full_idx = kv_full_idx,
            kv_full_cnt = kv_full_cnt,
            kv_part_idx = kv_part_idx,
            kv_part_cnt = kv_part_cnt,
            tile_state = tile_state
        )
        self._tables[key] = table
        return table

    def get_bwd_table(self, batch: int, q_len: int, k_len: int, block_m: int, block_n: int, device: torch.device) -> _BlockTable:
        table = self.get_fwd_table(batch, q_len, k_len, block_m, block_n, device)
        if exists(table.q_full_idx):
            return table

        num_m, num_n = ceil_div(q_len, block_m), ceil_div(k_len, block_n)

        q_full_idx = torch.empty((batch, num_n, num_m), dtype = torch.int32, device = device)
        q_full_cnt = torch.empty((batch, num_n), dtype = torch.int32, device = device)
        q_part_idx = torch.empty((batch, num_n, num_m), dtype = torch.int32, device = device)
        q_part_cnt = torch.empty((batch, num_n), dtype = torch.int32, device = device)

        _transpose_block_table_kernel[(num_n, batch)](
            table.tile_state,
            q_full_idx, q_full_cnt,
            q_part_idx, q_part_cnt,
            num_m, num_n,
            num_warps = 2, num_stages = 1
        )

        table.q_full_idx, table.q_full_cnt = q_full_idx, q_full_cnt
        table.q_part_idx, table.q_part_cnt = q_part_idx, q_part_cnt
        return table

    def table_ptrs(
        self, batch: int, q_len: int, k_len: int, block_m: int, block_n: int, device: torch.device, *, need_bwd: bool = False
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        dummy_i32 = dummy_buffers(device)[1]
        if not self.uses_block_table:
            empty = (dummy_i32,) * 4
            return empty, empty

        table = (
            self.get_bwd_table(batch, q_len, k_len, block_m, block_n, device)
            if need_bwd else
            self.get_fwd_table(batch, q_len, k_len, block_m, block_n, device)
        )
        kv_tbl = (table.kv_full_idx, table.kv_full_cnt, table.kv_part_idx, table.kv_part_cnt)
        q_tbl = (
            default(table.q_full_idx, dummy_i32), default(table.q_full_cnt, dummy_i32),
            default(table.q_part_idx, dummy_i32), default(table.q_part_cnt, dummy_i32),
        )
        return kv_tbl, q_tbl

# bias normalization & config

def normalize_attn_bias(
    attn_bias: Tensor | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device
) -> tuple[Tensor | None, tuple[int, int, int], bool, tuple[torch.Size, torch.dtype] | None]:
    if not exists(attn_bias):
        return None, (0, 0, 0), False, None

    assert attn_bias.device == device, f'attn_bias device {attn_bias.device} != {device}'
    orig_meta = (attn_bias.shape, attn_bias.dtype)
    b = attn_bias

    if b.ndim == 2:
        assert b.shape == (q_len, k_len), (
            f'cannot broadcast 2D attn_bias {tuple(attn_bias.shape)} to ({q_len}, {k_len})'
        )
        b = rearrange(b, 'i j -> 1 1 i j')
    elif b.ndim == 3:
        assert b.shape[1:] == (q_len, k_len)
        if b.shape[0] in (1, batch):
            b = rearrange(b, 'b i j -> b 1 i j')
        elif b.shape[0] == heads:
            b = rearrange(b, 'h i j -> 1 h i j')
        else:
            raise AssertionError(f'cannot broadcast 3D attn_bias {tuple(attn_bias.shape)} to ({batch}, {heads}, {q_len}, {k_len})')
    elif b.ndim == 4:
        assert b.shape[0] in (1, batch) and b.shape[1] in (1, heads) and b.shape[2:] == (q_len, k_len), (
            f'cannot broadcast 4D attn_bias {tuple(attn_bias.shape)} to ({batch}, {heads}, {q_len}, {k_len})'
        )
    else:
        raise AssertionError(f'attn_bias must be 2D, 3D, or 4D, got {b.ndim}D')

    b_f32 = b.float().contiguous()
    is_broadcast = (b_f32.shape[0] != batch) or (b_f32.shape[1] != heads)
    sh = (q_len * k_len) if b_f32.shape[1] == heads else 0
    sb = (b_f32.shape[1] * q_len * k_len) if b_f32.shape[0] == batch else 0
    return b_f32, (sb, sh, k_len), is_broadcast, orig_meta

def restore_grad(grad_f32: Tensor, meta: tuple[torch.Size, torch.dtype] | None) -> Tensor | None:
    if not exists(meta):
        return None
    orig_shape, orig_dtype = meta
    return grad_f32.reshape(orig_shape).to(orig_dtype)

@dataclass(frozen = True)
class TransfusionAttnConfig:
    scale: float
    softclamp_value: float
    dropout_p: float
    bias_strides: tuple[int, int, int]
    bias_is_broadcast: bool
    bias_meta: tuple[torch.Size, torch.dtype] | None
    dense_mask_strides: tuple[int, int, int]
    dot_precision: str
    use_ptx_tanh: bool = False

    @property
    def inv_keep_prob(self) -> float:
        return (1.0 / (1.0 - self.dropout_p)) if self.dropout_p > 0. else 1.0

    def runtime_args(self, plan: TransfusionAttnPlan, rng_seed: int) -> tuple:
        scale_log2e, inv_cap, scale_inv_cap, cap_log2e = softclamp_scalars(self.scale, self.softclamp_value)
        return (
            self.scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
            self.dropout_p, self.inv_keep_prob, rng_seed,
            *self.bias_strides,
            *self.dense_mask_strides,
            plan.chunk_stride, plan.q_offset,
        )

    def kernel_flags(self, has_bias: bool) -> dict:
        return dict(
            HAS_BIAS = has_bias,
            HAS_SOFTCLAMP = self.softclamp_value > 0.,
            HAS_DROPOUT = self.dropout_p > 0.,
            USE_PTX_TANH = self.use_ptx_tanh,
            DOT_PRECISION = self.dot_precision,
        )

# triton kernels

if HAS_TRITON:

    LOG2E_C = tl.constexpr(LOG2E)
    TWO_LOG2E_C = tl.constexpr(2.0 * LOG2E)
    RNG_HEAD_STRIDE = tl.constexpr(1000003)

    MODE_NONE = tl.constexpr(MASK_NONE)
    MODE_CAUSAL = tl.constexpr(MASK_CAUSAL)
    MODE_ROW_END = tl.constexpr(MASK_ROW_END)
    MODE_BLOCK_CAUSAL = tl.constexpr(MASK_BLOCK_CAUSAL)
    MODE_CHUNK = tl.constexpr(MASK_CHUNK)

    BC_PAD_C = tl.constexpr(BC_PAD_BLOCK)
    ROLE_PAD_C = tl.constexpr(ROLE_PAD)
    ROLE_CAUSAL_C = tl.constexpr(ROLE_CAUSAL)
    ROLE_BIDIR_C = tl.constexpr(ROLE_BIDIR)
    ROLE_PREFIX_FRAME_C = tl.constexpr(ROLE_PREFIX_FRAME)
    ROLE_NOISY_C = tl.constexpr(ROLE_NOISY)
    ROLE_NOISY_CAUSAL_C = tl.constexpr(ROLE_NOISY_CAUSAL)

    TILE_EMPTY_C = tl.constexpr(TILE_EMPTY)
    TILE_PARTIAL_C = tl.constexpr(TILE_PARTIAL)
    TILE_FULL_C = tl.constexpr(TILE_FULL)

    # primitives & shared tile-step helpers

    @triton.jit
    def _tanh(x, USE_PTX_TANH: tl.constexpr):
        if USE_PTX_TANH:
            return tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;', '=f,f', [x], dtype = tl.float32, is_pure = True, pack = 1)
        e = tl.exp2(-tl.abs(x) * TWO_LOG2E_C)
        pos = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0.0, pos, -pos)

    @triton.jit
    def _load_tile(ptr, row_base, offs_r, r_valid, offs_d, D: tl.constexpr, D_EXACT: tl.constexpr):
        offs = (row_base + offs_r[:, None].to(tl.int64)) * D + offs_d[None, :]
        if D_EXACT:
            return tl.load(ptr + offs, mask = r_valid[:, None], other = 0.0)
        return tl.load(ptr + offs, mask = r_valid[:, None] & (offs_d[None, :] < D), other = 0.0)

    @triton.jit
    def _load_tile_full(ptr, row_base, offs_r, offs_d, D: tl.constexpr, D_EXACT: tl.constexpr):
        offs = (row_base + offs_r[:, None].to(tl.int64)) * D + offs_d[None, :]
        if D_EXACT:
            return tl.load(ptr + offs)
        return tl.load(ptr + offs, mask = offs_d[None, :] < D, other = 0.0)

    @triton.jit
    def _store_tile(ptr, row_base, offs_r, r_valid, offs_d, val, D: tl.constexpr, D_EXACT: tl.constexpr):
        offs = (row_base + offs_r[:, None].to(tl.int64)) * D + offs_d[None, :]
        if D_EXACT:
            tl.store(ptr + offs, val, mask = r_valid[:, None])
        else:
            tl.store(ptr + offs, val, mask = r_valid[:, None] & (offs_d[None, :] < D))

    @triton.jit
    def _strided_offset(batch_idx, head, q_pos, k_pos, sb, sh, sq):
        return (
            batch_idx.to(tl.int64) * sb
            + head.to(tl.int64) * sh
            + q_pos.to(tl.int64) * sq
            + k_pos.to(tl.int64)
        )

    @triton.jit
    def _head_seed(rng_seed, b, head_q, H_q):
        return ((rng_seed.to(tl.int64) + (b * H_q + head_q).to(tl.int64) * RNG_HEAD_STRIDE) & 0x7fffffff).to(tl.int32)

    @triton.jit
    def _dropout_keep(head_seed, q_pos, k_pos, N_k, dropout_p):
        return tl.rand(head_seed, q_pos.to(tl.int64) * N_k + k_pos.to(tl.int64)) > dropout_p

    @triton.jit
    def _load_q_struct_meta(
        RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
        ChunkMaskLo_ptr, ChunkMaskHi_ptr,
        b_q, b_k, b_c, offs_m, m_valid, q_offset,
        BLOCK_M: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_EXCLUDED: tl.constexpr,
        CHUNK_BITS: tl.constexpr,
    ):
        q_kv_offs = b_k + offs_m + q_offset

        if (MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL):
            q_row_end = tl.load(RowEnd_ptr + b_q + offs_m, mask = m_valid, other = 0)
        else:
            q_row_end = tl.zeros([BLOCK_M], dtype = tl.int32)

        if MASK_MODE == MODE_BLOCK_CAUSAL:
            q_blk_id = tl.load(NoisyBlk_ptr + q_kv_offs, mask = m_valid, other = -1)
        else:
            q_blk_id = tl.zeros([BLOCK_M], dtype = tl.int32)

        if HAS_EXCLUDED and ((MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL)):
            q_ex = tl.load(Excl_ptr + q_kv_offs, mask = m_valid, other = 0) != 0
        else:
            q_ex = tl.zeros([BLOCK_M], dtype = tl.int1)

        if MASK_MODE == MODE_CHUNK:
            q_cid = tl.load(ChunkId_ptr + q_kv_offs, mask = m_valid, other = 0)
            q_role = tl.load(Role_ptr + q_kv_offs, mask = m_valid, other = 0)
        else:
            q_cid = tl.zeros([BLOCK_M], dtype = tl.int32)
            q_role = tl.zeros([BLOCK_M], dtype = tl.int32)

        qi_s = tl.maximum(q_cid, 0).to(tl.int64)

        if (MASK_MODE == MODE_CHUNK) and (CHUNK_BITS >= 64):
            q_mask_lo = tl.load(ChunkMaskLo_ptr + b_c + qi_s, mask = m_valid, other = 0)
        else:
            q_mask_lo = tl.zeros([BLOCK_M], dtype = tl.int64)

        if (MASK_MODE == MODE_CHUNK) and (CHUNK_BITS == 128):
            q_mask_hi = tl.load(ChunkMaskHi_ptr + b_c + qi_s, mask = m_valid, other = 0)
        else:
            q_mask_hi = tl.zeros([BLOCK_M], dtype = tl.int64)

        return q_row_end, q_blk_id, q_ex, q_cid, q_role, q_mask_lo, q_mask_hi

    @triton.jit
    def _load_k_struct_meta(
        NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
        b_k, offs_n, n_valid,
        BLOCK_N: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_EXCLUDED: tl.constexpr,
    ):
        k_offs = b_k + offs_n

        if MASK_MODE == MODE_BLOCK_CAUSAL:
            k_blk_id = tl.load(NoisyBlk_ptr + k_offs, mask = n_valid, other = -1)
        else:
            k_blk_id = tl.zeros([BLOCK_N], dtype = tl.int32)

        if HAS_EXCLUDED and ((MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL)):
            k_ex = tl.load(Excl_ptr + k_offs, mask = n_valid, other = 0) != 0
        else:
            k_ex = tl.zeros([BLOCK_N], dtype = tl.int1)

        if MASK_MODE == MODE_CHUNK:
            k_cid = tl.load(ChunkId_ptr + k_offs, mask = n_valid, other = 0)
            k_role = tl.load(Role_ptr + k_offs, mask = n_valid, other = 0)
        else:
            k_cid = tl.zeros([BLOCK_N], dtype = tl.int32)
            k_role = tl.zeros([BLOCK_N], dtype = tl.int32)

        return k_blk_id, k_ex, k_cid, k_role

    @triton.jit
    def _eval_structured_mask(
        q_pos, k_pos, in_bounds,
        q_row_end, q_blk_id, q_ex, q_cid, q_role,
        k_blk_id, k_ex, k_cid, k_role,
        stat_mask_lo, stat_mask_hi,
        ChunkAttn_ptr, batch_idx, chunk_stride, q_offset,
        MASK_MODE: tl.constexpr, HAS_EXCLUDED: tl.constexpr,
        CHUNK_BITS: tl.constexpr, K_STATIONARY: tl.constexpr,
    ):
        q_g = q_pos + q_offset

        if MASK_MODE == MODE_ROW_END:
            allow = k_pos < q_row_end
            if HAS_EXCLUDED:
                allow = (allow & ~(q_ex | k_ex)) | (q_ex & (q_g == k_pos))
            return in_bounds & allow

        if MASK_MODE == MODE_BLOCK_CAUSAL:
            clean_ok = k_pos < q_row_end
            noisy_ok = (q_blk_id >= 0) & (q_blk_id == k_blk_id)
            pad_ok = (q_blk_id == BC_PAD_C) & (q_g == k_pos)
            allow = clean_ok | noisy_ok | pad_ok
            if HAS_EXCLUDED:
                allow = (allow & ~(q_ex | k_ex)) | (q_ex & (q_g == k_pos))
            return in_bounds & allow

        # MASK_CHUNK
        q_pad, k_pad = (q_role == ROLE_PAD_C), (k_role == ROLE_PAD_C)
        q_noisy = (q_role == ROLE_NOISY_C) | (q_role == ROLE_NOISY_CAUSAL_C)
        k_noisy = (k_role == ROLE_NOISY_C) | (k_role == ROLE_NOISY_CAUSAL_C)
        same = q_cid == k_cid

        qi_safe = tl.maximum(q_cid, 0)
        kj_safe = tl.maximum(k_cid, 0)

        if CHUNK_BITS == 64:
            other_cid = qi_safe if K_STATIONARY else kj_safe
            cross = ((stat_mask_lo.to(tl.uint64, bitcast = True) >> other_cid.to(tl.uint64)) & 1) != 0
        elif CHUNK_BITS == 128:
            other_cid = qi_safe if K_STATIONARY else kj_safe
            lo_shift = tl.minimum(other_cid, 63).to(tl.uint64)
            hi_shift = tl.maximum(other_cid - 64, 0).to(tl.uint64)
            lo_hit = ((stat_mask_lo.to(tl.uint64, bitcast = True) >> lo_shift) & 1) != 0
            hi_hit = ((stat_mask_hi.to(tl.uint64, bitcast = True) >> hi_shift) & 1) != 0
            cross = tl.where(other_cid < 64, lo_hit, hi_hit)
        else:
            ca_off = batch_idx.to(tl.int64) * (chunk_stride * chunk_stride) + qi_safe.to(tl.int64) * chunk_stride + kj_safe.to(tl.int64)
            cross = tl.load(ChunkAttn_ptr + ca_off, mask = in_bounds, other = 0) != 0

        intra_clean = (((q_role == ROLE_BIDIR_C) & (k_role == ROLE_BIDIR_C)) | (k_pos <= q_g)) & cross
        clean_allow = (~k_noisy) & tl.where(same, intra_clean, cross)
        intra_noisy = same & cross & ((q_role == ROLE_NOISY_C) | (k_pos <= q_g))
        noisy_allow = tl.where(k_noisy, intra_noisy, tl.where(same, (k_role == ROLE_PREFIX_FRAME_C) & cross, cross))
        allow = tl.where(q_noisy, noisy_allow, clean_allow)
        return in_bounds & tl.where(q_pad, q_g == k_pos, allow & (~k_pad))

    @triton.jit
    def _eval_dense_mask(
        DenseMask_ptr, b, head_q, q_pos, k_pos, in_bounds, k_vec, n_valid,
        N_k, causal_offset, mask_sb, mask_sh, mask_sq,
        DENSE_CAUSAL: tl.constexpr, DENSE_KEY_ONLY: tl.constexpr, K_ROW_MAJOR: tl.constexpr,
    ):
        valid = in_bounds
        if DENSE_CAUSAL:
            valid = valid & (k_pos <= q_pos + causal_offset)
        if DENSE_KEY_ONLY:
            km = tl.load(DenseMask_ptr + b.to(tl.int64) * N_k + k_vec, mask = n_valid, other = 0) != 0
            valid = valid & (km[:, None] if K_ROW_MAJOR else km[None, :])
        else:
            fm_off = _strided_offset(b, head_q, q_pos, k_pos, mask_sb, mask_sh, mask_sq)
            valid = valid & (tl.load(DenseMask_ptr + fm_off, mask = in_bounds, other = 0) != 0)
        return valid

    @triton.jit
    def _score_transform(
        qk, scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        Bias_ptr, batch_idx, head, q_pos, k_pos, in_bounds,
        bias_sb, bias_sh, bias_sq,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, NEED_SEC2: tl.constexpr, USE_PTX_TANH: tl.constexpr,
    ):
        if HAS_BIAS:
            b_offs = _strided_offset(batch_idx, head, q_pos, k_pos, bias_sb, bias_sh, bias_sq)
            s = qk * scale + tl.load(Bias_ptr + b_offs, mask = in_bounds, other = 0.0)
            if HAS_SOFTCLAMP:
                t = _tanh(s * inv_cap, USE_PTX_TANH)
                s_log2 = t * cap_log2e
                sec2 = (1.0 - t * t) if NEED_SEC2 else 1.0
            else:
                s_log2 = s * LOG2E_C
                sec2 = 1.0
        elif HAS_SOFTCLAMP:
            t = _tanh(qk * scale_inv_cap, USE_PTX_TANH)
            s_log2 = t * cap_log2e
            sec2 = (1.0 - t * t) if NEED_SEC2 else 1.0
        else:
            s_log2 = qk * scale_log2e
            sec2 = 1.0

        return s_log2, sec2

    @triton.jit
    def _fwd_step(
        q, k, v, valid, in_bounds, acc, run_max, run_sum,
        offs_m, offs_n, b, head_q, N_k,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, head_seed,
        Bias_ptr, bias_sb, bias_sh, bias_sq,
        IS_MASKED: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, USE_PTX_TANH: tl.constexpr, DOT_PRECISION: tl.constexpr,
    ):
        qk = tl.dot(q, tl.trans(k), input_precision = DOT_PRECISION)
        qk_log2, _ = _score_transform(
            qk, scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
            Bias_ptr, b, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
            bias_sb, bias_sh, bias_sq,
            HAS_BIAS, HAS_SOFTCLAMP, False, USE_PTX_TANH
        )
        if IS_MASKED or HAS_BIAS:
            scores = tl.where(valid, qk_log2, -float('inf')) if IS_MASKED else qk_log2
            new_max = tl.maximum(run_max, tl.max(scores, axis = 1))
            safe_new = tl.where(new_max == -float('inf'), 0.0, new_max)
            alpha = tl.where((run_max == -float('inf')) | (new_max == run_max), 1.0, tl.exp2(run_max - safe_new))
            p = tl.exp2(qk_log2 - safe_new[:, None])
            if IS_MASKED:
                p = tl.where(valid, p, 0.0)
        else:
            new_max = tl.maximum(run_max, tl.max(qk_log2, axis = 1))
            alpha = tl.exp2(run_max - new_max)
            p = tl.exp2(qk_log2 - new_max[:, None])
        run_sum = run_sum * alpha + tl.sum(p, axis = 1)
        acc = acc * alpha[:, None]
        if HAS_DROPOUT:
            keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
            p = tl.where(keep, p * inv_keep_prob, 0.0)
        acc = acc + tl.dot(p.to(v.dtype), v, input_precision = DOT_PRECISION)
        return acc, new_max, run_sum

    @triton.jit
    def _store_dbias(
        dBias_ptr, ds, batch_idx, head, q_pos, k_pos, valid, in_bounds,
        bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST: tl.constexpr,
    ):
        b_offs = _strided_offset(batch_idx, head, q_pos, k_pos, bias_sb, bias_sh, bias_sq)
        if BIAS_IS_BROADCAST:
            tl.atomic_add(dBias_ptr + b_offs, ds, mask = valid)
        else:
            tl.store(dBias_ptr + b_offs, ds, mask = in_bounds)

    @triton.jit
    def _bwd_dq_step(
        q, k, v, do, lse, delta, valid, in_bounds, dq_acc,
        offs_m, offs_n, b, head_q, N_k,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, head_seed,
        Bias_ptr, dBias_ptr, bias_sb, bias_sh, bias_sq,
        IS_MASKED: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_BIAS_GRAD: tl.constexpr,
        BIAS_IS_BROADCAST: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        USE_PTX_TANH: tl.constexpr, DO_DQ: tl.constexpr, DOT_PRECISION: tl.constexpr,
    ):
        qk = tl.dot(q, tl.trans(k), input_precision = DOT_PRECISION)
        dp = tl.dot(do, tl.trans(v), input_precision = DOT_PRECISION)
        qk_log2, sec2 = _score_transform(
            qk, scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
            Bias_ptr, b, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
            bias_sb, bias_sh, bias_sq,
            HAS_BIAS, HAS_SOFTCLAMP, True, USE_PTX_TANH
        )
        raw_prob = tl.exp2(qk_log2 - lse[:, None])
        prob = tl.where(valid, raw_prob, 0.0) if IS_MASKED else raw_prob
        if HAS_DROPOUT:
            keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
            dp = tl.where(keep, dp * inv_keep_prob, 0.0)
        ds = prob * (dp - delta[:, None]) * sec2
        if IS_MASKED:
            ds = tl.where(valid, ds, 0.0)
        if HAS_BIAS_GRAD:
            _store_dbias(dBias_ptr, ds, b, head_q, offs_m[:, None], offs_n[None, :], valid if IS_MASKED else in_bounds, in_bounds, bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST)
        if DO_DQ:
            dq_acc = dq_acc + tl.dot(ds.to(k.dtype), k, input_precision = DOT_PRECISION)
        return dq_acc

    @triton.jit
    def _bwd_dkv_step(
        q, k, v, do, lse, delta, valid, in_bounds, dk_acc, dv_acc,
        offs_m, offs_n, b, head_q, N_k,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, head_seed,
        Bias_ptr, bias_sb, bias_sh, bias_sq,
        IS_MASKED: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, USE_PTX_TANH: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr, DOT_PRECISION: tl.constexpr,
    ):
        s_t = tl.dot(k, tl.trans(q), input_precision = DOT_PRECISION)
        s_log2, sec2 = _score_transform(
            s_t, scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
            Bias_ptr, b, head_q, offs_m[None, :], offs_n[:, None], in_bounds,
            bias_sb, bias_sh, bias_sq,
            HAS_BIAS, HAS_SOFTCLAMP, DO_DK, USE_PTX_TANH
        )
        raw_prob = tl.exp2(s_log2 - lse[None, :])
        prob = tl.where(valid, raw_prob, 0.0) if IS_MASKED else raw_prob
        if HAS_DROPOUT:
            keep = _dropout_keep(head_seed, offs_m[None, :], offs_n[:, None], N_k, dropout_p)
            p_drop = tl.where(keep, prob * inv_keep_prob, 0.0)
        else:
            p_drop = prob
        if DO_DV:
            dv_acc = dv_acc + tl.dot(p_drop.to(do.dtype), do, input_precision = DOT_PRECISION)
        if DO_DK:
            dp_t = tl.dot(v, tl.trans(do), input_precision = DOT_PRECISION)
            if HAS_DROPOUT:
                dp_t = tl.where(keep, dp_t * inv_keep_prob, 0.0)
            ds_t = prob * (dp_t - delta[None, :]) * sec2
            if IS_MASKED:
                ds_t = tl.where(valid, ds_t, 0.0)
            dk_acc = dk_acc + tl.dot(ds_t.to(q.dtype), q, input_precision = DOT_PRECISION)
        return dk_acc, dv_acc

    @triton.jit
    def _bwd_dkv_causal_range(
        q_start_lo, q_start_hi,
        Q_ptr, dO_ptr, L_ptr, D_ptr,
        q_base, k, v, offs_n, n_valid, offs_dk, offs_dv, dk_acc, dv_acc,
        b, head_q, N_q, N_k, causal_offset,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, head_seed,
        Bias_ptr, bias_sb, bias_sh, bias_sq,
        D_QK: tl.constexpr, D_V: tl.constexpr, D_QK_EXACT: tl.constexpr, D_V_EXACT: tl.constexpr,
        BLOCK_M: tl.constexpr, MASK_MODE: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        USE_PTX_TANH: tl.constexpr, DO_DK: tl.constexpr, DO_DV: tl.constexpr, DOT_PRECISION: tl.constexpr,
    ):
        for q_start in range(q_start_lo, q_start_hi, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            m_valid = offs_m < N_q
            in_bounds = n_valid[:, None] & m_valid[None, :]
            q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK, D_QK_EXACT)
            do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V, D_V_EXACT)
            lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
            delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0) if DO_DK else tl.zeros([BLOCK_M], dtype = tl.float32)
            valid = in_bounds & (offs_n[:, None] <= offs_m[None, :] + causal_offset) if (MASK_MODE == MODE_CAUSAL) else in_bounds
            dk_acc, dv_acc = _bwd_dkv_step(
                q, k, v, do, lse, delta, valid, in_bounds, dk_acc, dv_acc,
                offs_m, offs_n, b, head_q, N_k,
                scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                dropout_p, inv_keep_prob, head_seed,
                Bias_ptr, bias_sb, bias_sh, bias_sq,
                True, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
            )
        return dk_acc, dv_acc

    # block-table builder kernels (runs once per forward/backward across all transformer layers)

    @triton.jit
    def _build_fwd_block_table_kernel(
        RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, ChunkAttn_ptr,
        ChunkMaskLo_ptr, ChunkMaskHi_ptr,
        KvFullIdx_ptr, KvFullCnt_ptr,
        KvPartIdx_ptr, KvPartCnt_ptr,
        TileState_ptr,
        N_q, N_k, num_m, num_n,
        chunk_stride, q_offset,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        MASK_MODE: tl.constexpr, HAS_EXCLUDED: tl.constexpr,
        CHUNK_BITS: tl.constexpr,
    ):
        q_blk = tl.program_id(0)
        b = tl.program_id(1)
        q_start = q_blk * BLOCK_M
        if q_start >= N_q:
            return

        offs_m = q_start + tl.arange(0, BLOCK_M)
        m_valid = offs_m < N_q
        q_end = tl.minimum(q_start + BLOCK_M, N_q)
        q_full_in = (q_start + BLOCK_M) <= N_q

        b_q = b.to(tl.int64) * N_q
        b_k = b.to(tl.int64) * N_k
        b_c = b.to(tl.int64) * chunk_stride

        q_row_end, q_blk_id, q_ex, q_cid, q_role, q_mask_lo, q_mask_hi = _load_q_struct_meta(
            RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
            ChunkMaskLo_ptr, ChunkMaskHi_ptr,
            b_q, b_k, b_c, offs_m, m_valid, q_offset,
            BLOCK_M, MASK_MODE, HAS_EXCLUDED, CHUNK_BITS
        )

        if (MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL):
            r_max = tl.max(q_row_end, axis = 0)
            r_min = tl.min(tl.where(m_valid, q_row_end, 2147483647), axis = 0)
        else:
            r_max = 0
            r_min = 0

        if HAS_EXCLUDED and ((MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL)):
            q_has_ex = tl.max(q_ex.to(tl.int32), axis = 0) != 0
        else:
            q_has_ex = False

        if MASK_MODE == MODE_BLOCK_CAUSAL:
            qb_max = tl.max(tl.where(m_valid, q_blk_id, -2147483648), axis = 0)
            qb_min = tl.min(tl.where(m_valid, q_blk_id, 2147483647), axis = 0)
        else:
            qb_max = 0
            qb_min = 0

        if MASK_MODE == MODE_CHUNK:
            qc_min = tl.min(tl.where(m_valid, q_cid, 2147483647), axis = 0)
            qc_max = tl.max(tl.where(m_valid, q_cid, -2147483648), axis = 0)
            qr_min = tl.min(tl.where(m_valid, q_role, 2147483647), axis = 0)
            qr_max = tl.max(tl.where(m_valid, q_role, -2147483648), axis = 0)
            q_uniform = (qc_min == qc_max) & (qr_min == qr_max)
            q_c0 = qc_min
            q_r0 = qr_min
        else:
            q_uniform = False
            q_c0 = 0
            q_r0 = 0

        row_base = (b.to(tl.int64) * num_m + q_blk) * num_n
        full_cnt = 0
        part_cnt = 0

        for k_blk in range(0, num_n):
            k_start = k_blk * BLOCK_N
            k_end = k_start + BLOCK_N
            tile_full_in = q_full_in & (k_end <= N_k)
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N_k

            state = TILE_PARTIAL_C
            need_exact = False
            k_blk_id = tl.zeros([BLOCK_N], dtype = tl.int32)
            k_ex = tl.zeros([BLOCK_N], dtype = tl.int1)
            k_cid = tl.zeros([BLOCK_N], dtype = tl.int32)
            k_role = tl.zeros([BLOCK_N], dtype = tl.int32)

            if MASK_MODE == MODE_ROW_END:
                k_has_ex = False
                if HAS_EXCLUDED:
                    k_ex = tl.load(Excl_ptr + b_k + offs_n, mask = n_valid, other = 0) != 0
                    k_has_ex = tl.max(k_ex.to(tl.int32), axis = 0) != 0

                if (k_start >= r_max) & ((not q_has_ex) | (k_start >= q_end + q_offset) | (k_end <= q_start + q_offset)):
                    state = TILE_EMPTY_C
                elif tile_full_in & (k_end <= r_min) & (not q_has_ex) & (not k_has_ex):
                    state = TILE_FULL_C
                else:
                    need_exact = True

            elif MASK_MODE == MODE_BLOCK_CAUSAL:
                k_blk_id, k_ex, _, _ = _load_k_struct_meta(NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, b_k, offs_n, n_valid, BLOCK_N, MASK_MODE, HAS_EXCLUDED)
                kb_max = tl.max(tl.where(n_valid, k_blk_id, -2147483648), axis = 0)
                kb_min = tl.min(tl.where(n_valid, k_blk_id, 2147483647), axis = 0)
                k_has_ex = (tl.max(k_ex.to(tl.int32), axis = 0) != 0) if HAS_EXCLUDED else False

                no_noisy_match = (qb_max < 0) | (kb_max < 0) | (kb_max < qb_min) | (kb_min > qb_max)
                no_self_overlap = (k_start >= q_end + q_offset) | (k_end <= q_start + q_offset)
                no_pad_self = (qb_min > BC_PAD_C) | no_self_overlap
                no_ex_self = (not q_has_ex) | no_self_overlap

                same_noisy_blk = (qb_min >= 0) & (qb_min == qb_max) & (kb_min == qb_min) & (kb_max == qb_min)
                all_allowed = (k_end <= r_min) | same_noisy_blk

                if (k_start >= r_max) & no_noisy_match & no_pad_self & no_ex_self:
                    state = TILE_EMPTY_C
                elif tile_full_in & (not q_has_ex) & (not k_has_ex) & (qb_min > BC_PAD_C) & all_allowed:
                    state = TILE_FULL_C
                else:
                    need_exact = True

            else:
                # MASK_CHUNK
                _, _, k_cid, k_role = _load_k_struct_meta(NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, b_k, offs_n, n_valid, BLOCK_N, MASK_MODE, False)
                kc_min = tl.min(tl.where(n_valid, k_cid, 2147483647), axis = 0)
                kc_max = tl.max(tl.where(n_valid, k_cid, -2147483648), axis = 0)
                kr_min = tl.min(tl.where(n_valid, k_role, 2147483647), axis = 0)
                kr_max = tl.max(tl.where(n_valid, k_role, -2147483648), axis = 0)

                if q_uniform & (kc_min == kc_max) & (kr_min == kr_max):
                    k_c0, k_r0 = kc_min, kr_min
                    q_n0 = (q_r0 == ROLE_NOISY_C) | (q_r0 == ROLE_NOISY_CAUSAL_C)
                    k_n0 = (k_r0 == ROLE_NOISY_C) | (k_r0 == ROLE_NOISY_CAUSAL_C)
                    if q_r0 == ROLE_PAD_C:
                        overlap = (k_start < q_end + q_offset) & (k_end > q_start + q_offset)
                        state = tl.where(overlap, TILE_PARTIAL_C, TILE_EMPTY_C)
                    elif k_r0 == ROLE_PAD_C:
                        state = TILE_EMPTY_C
                    elif q_c0 != k_c0:
                        if k_n0:
                            state = TILE_EMPTY_C
                        else:
                            ca_off = b.to(tl.int64) * (chunk_stride * chunk_stride) + tl.maximum(q_c0, 0).to(tl.int64) * chunk_stride + tl.maximum(k_c0, 0).to(tl.int64)
                            cross = tl.load(ChunkAttn_ptr + ca_off) != 0
                            state = tl.where(cross, tl.where(tile_full_in, TILE_FULL_C, TILE_PARTIAL_C), TILE_EMPTY_C)
                    else:
                        ca_off = b.to(tl.int64) * (chunk_stride * chunk_stride) + tl.maximum(q_c0, 0).to(tl.int64) * chunk_stride + tl.maximum(k_c0, 0).to(tl.int64)
                        self_ok = tl.load(ChunkAttn_ptr + ca_off) != 0
                        if not self_ok:
                            state = TILE_EMPTY_C
                        elif q_n0 & ~k_n0:
                            state = tl.where(k_r0 == ROLE_PREFIX_FRAME_C, tl.where(tile_full_in, TILE_FULL_C, TILE_PARTIAL_C), TILE_EMPTY_C)
                        elif (~q_n0) & k_n0:
                            state = TILE_EMPTY_C
                        elif (q_r0 == ROLE_NOISY_C) | ((q_r0 == ROLE_BIDIR_C) & (k_r0 == ROLE_BIDIR_C)):
                            state = tl.where(tile_full_in, TILE_FULL_C, TILE_PARTIAL_C)
                        elif k_start > (q_end - 1 + q_offset):
                            state = TILE_EMPTY_C
                        elif tile_full_in & (k_end - 1 <= q_start + q_offset):
                            state = TILE_FULL_C
                        else:
                            state = TILE_PARTIAL_C
                else:
                    need_exact = True

            if need_exact:
                in_bounds = m_valid[:, None] & n_valid[None, :]
                valid = _eval_structured_mask(
                    offs_m[:, None], offs_n[None, :], in_bounds,
                    q_row_end[:, None], q_blk_id[:, None], q_ex[:, None], q_cid[:, None], q_role[:, None],
                    k_blk_id[None, :], k_ex[None, :], k_cid[None, :], k_role[None, :],
                    q_mask_lo[:, None], q_mask_hi[:, None],
                    ChunkAttn_ptr, b, chunk_stride, q_offset,
                    MASK_MODE, HAS_EXCLUDED, CHUNK_BITS, False
                )
                any_v = tl.max(valid.to(tl.int32)) != 0
                all_v = tile_full_in & (tl.min(valid.to(tl.int32)) != 0)
                state = tl.where(all_v, TILE_FULL_C, tl.where(any_v, TILE_PARTIAL_C, TILE_EMPTY_C))

            tl.store(TileState_ptr + row_base + k_blk, state.to(tl.uint8))

            if state == TILE_FULL_C:
                tl.store(KvFullIdx_ptr + row_base + full_cnt, k_blk)
                full_cnt += 1
            elif state == TILE_PARTIAL_C:
                tl.store(KvPartIdx_ptr + row_base + part_cnt, k_blk)
                part_cnt += 1

        cnt_off = b.to(tl.int64) * num_m + q_blk
        tl.store(KvFullCnt_ptr + cnt_off, full_cnt)
        tl.store(KvPartCnt_ptr + cnt_off, part_cnt)

    @triton.jit
    def _transpose_block_table_kernel(
        TileState_ptr,
        QFullIdx_ptr, QFullCnt_ptr,
        QPartIdx_ptr, QPartCnt_ptr,
        num_m, num_n,
    ):
        k_blk = tl.program_id(0)
        b = tl.program_id(1)
        if k_blk >= num_n:
            return

        b_state_base = b.to(tl.int64) * num_m * num_n
        col_base = (b.to(tl.int64) * num_n + k_blk) * num_m
        full_cnt = 0
        part_cnt = 0

        for q_blk in range(0, num_m):
            st = tl.load(TileState_ptr + b_state_base + q_blk.to(tl.int64) * num_n + k_blk)
            if st == TILE_FULL_C:
                tl.store(QFullIdx_ptr + col_base + full_cnt, q_blk)
                full_cnt += 1
            elif st == TILE_PARTIAL_C:
                tl.store(QPartIdx_ptr + col_base + part_cnt, q_blk)
                part_cnt += 1

        cnt_off = b.to(tl.int64) * num_n + k_blk
        tl.store(QFullCnt_ptr + cnt_off, full_cnt)
        tl.store(QPartCnt_ptr + cnt_off, part_cnt)

    # forward kernel

    @triton.jit
    def _transfusion_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
        Bias_ptr, DenseMask_ptr,
        RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, ChunkAttn_ptr,
        ChunkMaskLo_ptr, ChunkMaskHi_ptr,
        KvFullIdx_ptr, KvFullCnt_ptr, KvPartIdx_ptr, KvPartCnt_ptr,
        N_q, N_k, H_q, H_kv, num_m, num_n,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, rng_seed,
        bias_sb, bias_sh, bias_sq,
        mask_sb, mask_sh, mask_sq,
        chunk_stride, q_offset,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        D_QK_EXACT: tl.constexpr, D_V_EXACT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_EXCLUDED: tl.constexpr,
        CHUNK_BITS: tl.constexpr,
        DENSE_KEY_ONLY: tl.constexpr, DENSE_CAUSAL: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        USE_PTX_TANH: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        # LPT scheduling: heaviest Q blocks first
        pid_m = tl.program_id(0)
        q_blk = (num_m - 1 - pid_m) if MASK_MODE != MODE_NONE else pid_m
        head_q = tl.program_id(1)
        b = tl.program_id(2)

        q_start = q_blk * BLOCK_M
        if q_start >= N_q:
            return

        head_kv = head_q // (H_q // H_kv)
        q_base = (b * H_q + head_q).to(tl.int64) * N_q
        kv_base = (b * H_kv + head_kv).to(tl.int64) * N_k
        head_seed = _head_seed(rng_seed, b, head_q, H_q)

        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK, D_QK_EXACT)
        acc = tl.zeros([BLOCK_M, D_V_PAD], dtype = tl.float32)
        run_max = tl.full([BLOCK_M], -float('inf'), dtype = tl.float32)
        run_sum = tl.zeros([BLOCK_M], dtype = tl.float32)
        causal_offset = N_k - N_q

        if (MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL) or (MASK_MODE == MODE_CHUNK):
            row_base = (b.to(tl.int64) * num_m + q_blk) * num_n
            cnt_off = b.to(tl.int64) * num_m + q_blk
            n_full = tl.load(KvFullCnt_ptr + cnt_off)
            n_part = tl.load(KvPartCnt_ptr + cnt_off)

            # 1. FULL tiles (zero mask loads, zero tl.where)
            for idx in range(0, n_full):
                offs_n = tl.load(KvFullIdx_ptr + row_base + idx) * BLOCK_N + tl.arange(0, BLOCK_N)
                k = _load_tile_full(K_ptr, kv_base, offs_n, offs_dk, D_QK, D_QK_EXACT)
                v = _load_tile_full(V_ptr, kv_base, offs_n, offs_dv, D_V, D_V_EXACT)
                acc, run_max, run_sum = _fwd_step(
                    q, k, v, m_valid[:, None], m_valid[:, None], acc, run_max, run_sum,
                    offs_m, offs_n, b, head_q, N_k,
                    scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                    dropout_p, inv_keep_prob, head_seed,
                    Bias_ptr, bias_sb, bias_sh, bias_sq,
                    False, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DOT_PRECISION
                )

            # 2. PARTIAL tiles (in-register structured mask)
            if n_part > 0:
                b_q, b_k, b_c = b.to(tl.int64) * N_q, b.to(tl.int64) * N_k, b.to(tl.int64) * chunk_stride
                q_row_end, q_blk_id, q_ex, q_cid, q_role, q_mask_lo, q_mask_hi = _load_q_struct_meta(
                    RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
                    ChunkMaskLo_ptr, ChunkMaskHi_ptr,
                    b_q, b_k, b_c, offs_m, m_valid, q_offset,
                    BLOCK_M, MASK_MODE, HAS_EXCLUDED, CHUNK_BITS
                )
                for idx in range(0, n_part):
                    offs_n = tl.load(KvPartIdx_ptr + row_base + idx) * BLOCK_N + tl.arange(0, BLOCK_N)
                    n_valid = offs_n < N_k
                    in_bounds = m_valid[:, None] & n_valid[None, :]
                    k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
                    v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT)
                    k_blk_id, k_ex, k_cid, k_role = _load_k_struct_meta(NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, b_k, offs_n, n_valid, BLOCK_N, MASK_MODE, HAS_EXCLUDED)
                    valid = _eval_structured_mask(
                        offs_m[:, None], offs_n[None, :], in_bounds,
                        q_row_end[:, None], q_blk_id[:, None], q_ex[:, None], q_cid[:, None], q_role[:, None],
                        k_blk_id[None, :], k_ex[None, :], k_cid[None, :], k_role[None, :],
                        q_mask_lo[:, None], q_mask_hi[:, None],
                        ChunkAttn_ptr, b, chunk_stride, q_offset,
                        MASK_MODE, HAS_EXCLUDED, CHUNK_BITS, False
                    )
                    acc, run_max, run_sum = _fwd_step(
                        q, k, v, valid, in_bounds, acc, run_max, run_sum,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, bias_sb, bias_sh, bias_sq,
                        True, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DOT_PRECISION
                    )

        elif (MASK_MODE == MODE_NONE) or (MASK_MODE == MODE_CAUSAL):
            q_end = tl.minimum(q_start + BLOCK_M, N_q)
            k_hi = tl.minimum(N_k, q_end + causal_offset) if (MASK_MODE == MODE_CAUSAL) else N_k
            full_limit = tl.minimum(N_k, q_start + causal_offset + 1) if (MASK_MODE == MODE_CAUSAL) else N_k
            full_k_hi = tl.maximum(0, (full_limit // BLOCK_N) * BLOCK_N)

            for k_start in range(0, full_k_hi, BLOCK_N):
                offs_n = k_start + tl.arange(0, BLOCK_N)
                k = _load_tile_full(K_ptr, kv_base, offs_n, offs_dk, D_QK, D_QK_EXACT)
                v = _load_tile_full(V_ptr, kv_base, offs_n, offs_dv, D_V, D_V_EXACT)
                acc, run_max, run_sum = _fwd_step(
                    q, k, v, m_valid[:, None], m_valid[:, None], acc, run_max, run_sum,
                    offs_m, offs_n, b, head_q, N_k,
                    scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                    dropout_p, inv_keep_prob, head_seed,
                    Bias_ptr, bias_sb, bias_sh, bias_sq,
                    False, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DOT_PRECISION
                )

            for k_start in range(full_k_hi, k_hi, BLOCK_N):
                offs_n = k_start + tl.arange(0, BLOCK_N)
                n_valid = offs_n < N_k
                in_bounds = m_valid[:, None] & n_valid[None, :]
                k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
                v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT)
                valid = in_bounds & (offs_n[None, :] <= offs_m[:, None] + causal_offset) if (MASK_MODE == MODE_CAUSAL) else in_bounds
                acc, run_max, run_sum = _fwd_step(
                    q, k, v, valid, in_bounds, acc, run_max, run_sum,
                    offs_m, offs_n, b, head_q, N_k,
                    scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                    dropout_p, inv_keep_prob, head_seed,
                    Bias_ptr, bias_sb, bias_sh, bias_sq,
                    True, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DOT_PRECISION
                )

        else:
            q_end = tl.minimum(q_start + BLOCK_M, N_q)
            k_hi = tl.minimum(N_k, q_end + causal_offset) if DENSE_CAUSAL else N_k
            for k_start in range(0, k_hi, BLOCK_N):
                offs_n = k_start + tl.arange(0, BLOCK_N)
                n_valid = offs_n < N_k
                in_bounds = m_valid[:, None] & n_valid[None, :]
                valid = _eval_dense_mask(
                    DenseMask_ptr, b, head_q, offs_m[:, None], offs_n[None, :], in_bounds, offs_n, n_valid,
                    N_k, causal_offset, mask_sb, mask_sh, mask_sq, DENSE_CAUSAL, DENSE_KEY_ONLY, False
                )
                if tl.max(valid.to(tl.int32)) != 0:
                    k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
                    v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT)
                    acc, run_max, run_sum = _fwd_step(
                        q, k, v, valid, in_bounds, acc, run_max, run_sum,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, bias_sb, bias_sh, bias_sq,
                        True, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DOT_PRECISION
                    )

        safe_sum = tl.where(run_sum > 0.0, run_sum, 1.0)
        lse = tl.where(run_sum > 0.0, run_max + tl.log2(safe_sum), float('inf'))
        inv_sum = tl.where(run_sum > 0.0, 1.0 / safe_sum, 0.0)

        tl.store(L_ptr + q_base + offs_m, lse, mask = m_valid)
        _store_tile(O_ptr, q_base, offs_m, m_valid, offs_dv, (acc * inv_sum[:, None]).to(O_ptr.dtype.element_ty), D_V, D_V_EXACT)

    # backward kernels

    @triton.jit
    def _transfusion_bwd_delta_kernel(
        O_ptr, dO_ptr, D_out_ptr,
        N_q, H_q,
        D_V: tl.constexpr, D_V_PAD: tl.constexpr, D_V_EXACT: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        q_start = tl.program_id(0) * BLOCK_M
        q_base = (tl.program_id(2) * H_q + tl.program_id(1)).to(tl.int64) * N_q
        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        o = _load_tile(O_ptr, q_base, offs_m, m_valid, offs_dv, D_V, D_V_EXACT).to(tl.float32)
        do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V, D_V_EXACT).to(tl.float32)
        tl.store(D_out_ptr + q_base + offs_m, tl.sum(o * do, axis = 1), mask = m_valid)

    @triton.jit
    def _transfusion_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dQ_ptr, dBias_ptr,
        Bias_ptr, DenseMask_ptr,
        RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, ChunkAttn_ptr,
        ChunkMaskLo_ptr, ChunkMaskHi_ptr,
        KvFullIdx_ptr, KvFullCnt_ptr, KvPartIdx_ptr, KvPartCnt_ptr,
        N_q, N_k, H_q, H_kv, num_m, num_n,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, rng_seed,
        bias_sb, bias_sh, bias_sq,
        mask_sb, mask_sh, mask_sq,
        chunk_stride, q_offset,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        D_QK_EXACT: tl.constexpr, D_V_EXACT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_EXCLUDED: tl.constexpr,
        CHUNK_BITS: tl.constexpr,
        DENSE_KEY_ONLY: tl.constexpr, DENSE_CAUSAL: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_BIAS_GRAD: tl.constexpr, BIAS_IS_BROADCAST: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        USE_PTX_TANH: tl.constexpr,
        DO_DQ: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        q_blk = (num_m - 1 - pid_m) if MASK_MODE != MODE_NONE else pid_m
        head_q = tl.program_id(1)
        b = tl.program_id(2)

        q_start = q_blk * BLOCK_M
        if q_start >= N_q:
            return

        head_kv = head_q // (H_q // H_kv)
        q_base = (b * H_q + head_q).to(tl.int64) * N_q
        kv_base = (b * H_kv + head_kv).to(tl.int64) * N_k
        head_seed = _head_seed(rng_seed, b, head_q, H_q)

        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q
        dq_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)

        is_tbl = (MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL) or (MASK_MODE == MODE_CHUNK)
        row_base = (b.to(tl.int64) * num_m + q_blk) * num_n
        cnt_off = b.to(tl.int64) * num_m + q_blk
        n_full = tl.load(KvFullCnt_ptr + cnt_off) if is_tbl else 0
        n_part = tl.load(KvPartCnt_ptr + cnt_off) if is_tbl else 0

        if is_tbl and ((n_full + n_part) == 0):
            if DO_DQ:
                _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, dq_acc.to(dQ_ptr.dtype.element_ty), D_QK, D_QK_EXACT)
            return

        q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK, D_QK_EXACT)
        do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V, D_V_EXACT)
        lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
        delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

        if is_tbl:
            for idx in range(0, n_full):
                offs_n = tl.load(KvFullIdx_ptr + row_base + idx) * BLOCK_N + tl.arange(0, BLOCK_N)
                k = _load_tile_full(K_ptr, kv_base, offs_n, offs_dk, D_QK, D_QK_EXACT)
                v = _load_tile_full(V_ptr, kv_base, offs_n, offs_dv, D_V, D_V_EXACT)
                dq_acc = _bwd_dq_step(
                    q, k, v, do, lse, delta, m_valid[:, None], m_valid[:, None], dq_acc,
                    offs_m, offs_n, b, head_q, N_k,
                    scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                    dropout_p, inv_keep_prob, head_seed,
                    Bias_ptr, dBias_ptr, bias_sb, bias_sh, bias_sq,
                    False, HAS_BIAS, HAS_BIAS_GRAD, BIAS_IS_BROADCAST, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DQ, DOT_PRECISION
                )

            if n_part > 0:
                b_q, b_k, b_c = b.to(tl.int64) * N_q, b.to(tl.int64) * N_k, b.to(tl.int64) * chunk_stride
                q_row_end, q_blk_id, q_ex, q_cid, q_role, q_mask_lo, q_mask_hi = _load_q_struct_meta(
                    RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
                    ChunkMaskLo_ptr, ChunkMaskHi_ptr,
                    b_q, b_k, b_c, offs_m, m_valid, q_offset,
                    BLOCK_M, MASK_MODE, HAS_EXCLUDED, CHUNK_BITS
                )
                for idx in range(0, n_part):
                    offs_n = tl.load(KvPartIdx_ptr + row_base + idx) * BLOCK_N + tl.arange(0, BLOCK_N)
                    n_valid = offs_n < N_k
                    in_bounds = m_valid[:, None] & n_valid[None, :]
                    k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
                    v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT)
                    k_blk_id, k_ex, k_cid, k_role = _load_k_struct_meta(NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, b_k, offs_n, n_valid, BLOCK_N, MASK_MODE, HAS_EXCLUDED)
                    valid = _eval_structured_mask(
                        offs_m[:, None], offs_n[None, :], in_bounds,
                        q_row_end[:, None], q_blk_id[:, None], q_ex[:, None], q_cid[:, None], q_role[:, None],
                        k_blk_id[None, :], k_ex[None, :], k_cid[None, :], k_role[None, :],
                        q_mask_lo[:, None], q_mask_hi[:, None],
                        ChunkAttn_ptr, b, chunk_stride, q_offset,
                        MASK_MODE, HAS_EXCLUDED, CHUNK_BITS, False
                    )
                    dq_acc = _bwd_dq_step(
                        q, k, v, do, lse, delta, valid, in_bounds, dq_acc,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, dBias_ptr, bias_sb, bias_sh, bias_sq,
                        True, HAS_BIAS, HAS_BIAS_GRAD, BIAS_IS_BROADCAST, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DQ, DOT_PRECISION
                    )

        else:
            causal_offset = N_k - N_q
            q_end = tl.minimum(q_start + BLOCK_M, N_q)

            if (MASK_MODE == MODE_NONE) or (MASK_MODE == MODE_CAUSAL):
                k_hi = tl.minimum(N_k, q_end + causal_offset) if (MASK_MODE == MODE_CAUSAL) else N_k
                full_limit = tl.minimum(N_k, q_start + causal_offset + 1) if (MASK_MODE == MODE_CAUSAL) else N_k
                full_k_hi = tl.maximum(0, (full_limit // BLOCK_N) * BLOCK_N)

                for k_start in range(0, full_k_hi, BLOCK_N):
                    offs_n = k_start + tl.arange(0, BLOCK_N)
                    k = _load_tile_full(K_ptr, kv_base, offs_n, offs_dk, D_QK, D_QK_EXACT)
                    v = _load_tile_full(V_ptr, kv_base, offs_n, offs_dv, D_V, D_V_EXACT)
                    dq_acc = _bwd_dq_step(
                        q, k, v, do, lse, delta, m_valid[:, None], m_valid[:, None], dq_acc,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, dBias_ptr, bias_sb, bias_sh, bias_sq,
                        False, HAS_BIAS, HAS_BIAS_GRAD, BIAS_IS_BROADCAST, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DQ, DOT_PRECISION
                    )

                for k_start in range(full_k_hi, k_hi, BLOCK_N):
                    offs_n = k_start + tl.arange(0, BLOCK_N)
                    n_valid = offs_n < N_k
                    in_bounds = m_valid[:, None] & n_valid[None, :]
                    k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
                    v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT)
                    valid = in_bounds & (offs_n[None, :] <= offs_m[:, None] + causal_offset) if (MASK_MODE == MODE_CAUSAL) else in_bounds
                    dq_acc = _bwd_dq_step(
                        q, k, v, do, lse, delta, valid, in_bounds, dq_acc,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, dBias_ptr, bias_sb, bias_sh, bias_sq,
                        True, HAS_BIAS, HAS_BIAS_GRAD, BIAS_IS_BROADCAST, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DQ, DOT_PRECISION
                    )
            else:
                k_hi = tl.minimum(N_k, q_end + causal_offset) if DENSE_CAUSAL else N_k
                for k_start in range(0, k_hi, BLOCK_N):
                    offs_n = k_start + tl.arange(0, BLOCK_N)
                    n_valid = offs_n < N_k
                    in_bounds = m_valid[:, None] & n_valid[None, :]
                    valid = _eval_dense_mask(
                        DenseMask_ptr, b, head_q, offs_m[:, None], offs_n[None, :], in_bounds, offs_n, n_valid,
                        N_k, causal_offset, mask_sb, mask_sh, mask_sq, DENSE_CAUSAL, DENSE_KEY_ONLY, False
                    )
                    if tl.max(valid.to(tl.int32)) != 0:
                        k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
                        v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT)
                        dq_acc = _bwd_dq_step(
                            q, k, v, do, lse, delta, valid, in_bounds, dq_acc,
                            offs_m, offs_n, b, head_q, N_k,
                            scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                            dropout_p, inv_keep_prob, head_seed,
                            Bias_ptr, dBias_ptr, bias_sb, bias_sh, bias_sq,
                            True, HAS_BIAS, HAS_BIAS_GRAD, BIAS_IS_BROADCAST, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DQ, DOT_PRECISION
                        )

        if DO_DQ:
            _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, (dq_acc * scale).to(dQ_ptr.dtype.element_ty), D_QK, D_QK_EXACT)

    @triton.jit
    def _transfusion_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dK_ptr, dV_ptr,
        Bias_ptr, DenseMask_ptr,
        RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr, ChunkAttn_ptr,
        ChunkMaskTLo_ptr, ChunkMaskTHi_ptr,
        QFullIdx_ptr, QFullCnt_ptr, QPartIdx_ptr, QPartCnt_ptr,
        N_q, N_k, H_q, H_kv, num_m, num_n,
        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
        dropout_p, inv_keep_prob, rng_seed,
        bias_sb, bias_sh, bias_sq,
        mask_sb, mask_sh, mask_sq,
        chunk_stride, q_offset,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        D_QK_EXACT: tl.constexpr, D_V_EXACT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        MASK_MODE: tl.constexpr,
        HAS_EXCLUDED: tl.constexpr,
        CHUNK_BITS: tl.constexpr,
        DENSE_KEY_ONLY: tl.constexpr, DENSE_CAUSAL: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        USE_PTX_TANH: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        k_blk = tl.program_id(0)
        head_kv = tl.program_id(1)
        b = tl.program_id(2)

        k_start = k_blk * BLOCK_N
        if k_start >= N_k:
            return

        group_size = H_q // H_kv
        kv_base = (b * H_kv + head_kv).to(tl.int64) * N_k

        offs_n = k_start + tl.arange(0, BLOCK_N)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        n_valid = offs_n < N_k

        dk_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
        dv_acc = tl.zeros([BLOCK_N, D_V_PAD], dtype = tl.float32)

        if (MASK_MODE == MODE_ROW_END) or (MASK_MODE == MODE_BLOCK_CAUSAL) or (MASK_MODE == MODE_CHUNK):
            col_base = (b.to(tl.int64) * num_n + k_blk) * num_m
            cnt_off = b.to(tl.int64) * num_n + k_blk
            m_full = tl.load(QFullCnt_ptr + cnt_off)
            m_part = tl.load(QPartCnt_ptr + cnt_off)

            if (m_full + m_part) == 0:
                if DO_DV:
                    _store_tile(dV_ptr, kv_base, offs_n, n_valid, offs_dv, dv_acc.to(dV_ptr.dtype.element_ty), D_V, D_V_EXACT)
                if DO_DK:
                    _store_tile(dK_ptr, kv_base, offs_n, n_valid, offs_dk, dk_acc.to(dK_ptr.dtype.element_ty), D_QK, D_QK_EXACT)
                return

            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT) if DO_DK else tl.zeros([BLOCK_N, D_V_PAD], dtype = V_ptr.dtype.element_ty)

            b_q = b.to(tl.int64) * N_q
            b_k = b.to(tl.int64) * N_k
            b_c = b.to(tl.int64) * chunk_stride

            if m_part > 0:
                k_blk_id, k_ex, k_cid, k_role = _load_k_struct_meta(
                    NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
                    b_k, offs_n, n_valid,
                    BLOCK_N, MASK_MODE, HAS_EXCLUDED
                )
                kj_s = tl.maximum(k_cid, 0).to(tl.int64)

                if (MASK_MODE == MODE_CHUNK) and (CHUNK_BITS >= 64):
                    k_mask_t_lo = tl.load(ChunkMaskTLo_ptr + b_c + kj_s, mask = n_valid, other = 0)
                else:
                    k_mask_t_lo = tl.zeros([BLOCK_N], dtype = tl.int64)

                if (MASK_MODE == MODE_CHUNK) and (CHUNK_BITS == 128):
                    k_mask_t_hi = tl.load(ChunkMaskTHi_ptr + b_c + kj_s, mask = n_valid, other = 0)
                else:
                    k_mask_t_hi = tl.zeros([BLOCK_N], dtype = tl.int64)
            else:
                k_blk_id = tl.zeros([BLOCK_N], dtype = tl.int32)
                k_ex = tl.zeros([BLOCK_N], dtype = tl.int1)
                k_cid = tl.zeros([BLOCK_N], dtype = tl.int32)
                k_role = tl.zeros([BLOCK_N], dtype = tl.int32)
                k_mask_t_lo = tl.zeros([BLOCK_N], dtype = tl.int64)
                k_mask_t_hi = tl.zeros([BLOCK_N], dtype = tl.int64)

            for g in range(group_size):
                head_q = head_kv * group_size + g
                q_base = (b * H_q + head_q).to(tl.int64) * N_q
                head_seed = _head_seed(rng_seed, b, head_q, H_q)

                for idx in range(0, m_full):
                    offs_m = tl.load(QFullIdx_ptr + col_base + idx) * BLOCK_M + tl.arange(0, BLOCK_M)
                    q = _load_tile_full(Q_ptr, q_base, offs_m, offs_dk, D_QK, D_QK_EXACT)
                    do = _load_tile_full(dO_ptr, q_base, offs_m, offs_dv, D_V, D_V_EXACT)
                    lse = tl.load(L_ptr + q_base + offs_m)
                    delta = tl.load(D_ptr + q_base + offs_m) if DO_DK else tl.zeros([BLOCK_M], dtype = tl.float32)
                    dk_acc, dv_acc = _bwd_dkv_step(
                        q, k, v, do, lse, delta, n_valid[:, None], n_valid[:, None], dk_acc, dv_acc,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, bias_sb, bias_sh, bias_sq,
                        False, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
                    )

                for idx in range(0, m_part):
                    offs_m = tl.load(QPartIdx_ptr + col_base + idx) * BLOCK_M + tl.arange(0, BLOCK_M)
                    m_valid = offs_m < N_q
                    in_bounds = n_valid[:, None] & m_valid[None, :]
                    q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK, D_QK_EXACT)
                    do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V, D_V_EXACT)
                    lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
                    delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0) if DO_DK else tl.zeros([BLOCK_M], dtype = tl.float32)
                    q_row_end, q_blk_id, q_ex, q_cid, q_role, _, _ = _load_q_struct_meta(
                        RowEnd_ptr, NoisyBlk_ptr, Excl_ptr, ChunkId_ptr, Role_ptr,
                        ChunkMaskTLo_ptr, ChunkMaskTHi_ptr,
                        b_q, b_k, b_c, offs_m, m_valid, q_offset,
                        BLOCK_M, MASK_MODE, HAS_EXCLUDED, 0
                    )
                    valid = _eval_structured_mask(
                        offs_m[None, :], offs_n[:, None], in_bounds,
                        q_row_end[None, :], q_blk_id[None, :], q_ex[None, :], q_cid[None, :], q_role[None, :],
                        k_blk_id[:, None], k_ex[:, None], k_cid[:, None], k_role[:, None],
                        k_mask_t_lo[:, None], k_mask_t_hi[:, None],
                        ChunkAttn_ptr, b, chunk_stride, q_offset,
                        MASK_MODE, HAS_EXCLUDED, CHUNK_BITS, True
                    )
                    dk_acc, dv_acc = _bwd_dkv_step(
                        q, k, v, do, lse, delta, valid, in_bounds, dk_acc, dv_acc,
                        offs_m, offs_n, b, head_q, N_k,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, bias_sb, bias_sh, bias_sq,
                        True, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
                    )

        else:
            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK, D_QK_EXACT)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V, D_V_EXACT) if DO_DK else tl.zeros([BLOCK_N, D_V_PAD], dtype = V_ptr.dtype.element_ty)
            causal_offset = N_k - N_q

            if (MASK_MODE == MODE_NONE) or (MASK_MODE == MODE_CAUSAL):
                k_full_in = (k_start + BLOCK_N) <= N_k
                q_lo = tl.maximum(0, ((k_start - causal_offset) // BLOCK_M) * BLOCK_M) if (MASK_MODE == MODE_CAUSAL) else 0
                q_full_hi = (N_q // BLOCK_M) * BLOCK_M
                if k_full_in:
                    q_full_lo = tl.minimum(tl.cdiv(tl.maximum(0, k_start + BLOCK_N - 1 - causal_offset), BLOCK_M) * BLOCK_M, q_full_hi) if (MASK_MODE == MODE_CAUSAL) else 0
                else:
                    q_full_lo = q_full_hi

                for g in range(group_size):
                    head_q = head_kv * group_size + g
                    q_base = (b * H_q + head_q).to(tl.int64) * N_q
                    head_seed = _head_seed(rng_seed, b, head_q, H_q)

                    dk_acc, dv_acc = _bwd_dkv_causal_range(
                        q_lo, q_full_lo, Q_ptr, dO_ptr, L_ptr, D_ptr,
                        q_base, k, v, offs_n, n_valid, offs_dk, offs_dv, dk_acc, dv_acc,
                        b, head_q, N_q, N_k, causal_offset,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, bias_sb, bias_sh, bias_sq,
                        D_QK, D_V, D_QK_EXACT, D_V_EXACT, BLOCK_M, MASK_MODE,
                        HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
                    )

                    for q_start in range(q_full_lo, q_full_hi, BLOCK_M):
                        offs_m = q_start + tl.arange(0, BLOCK_M)
                        q = _load_tile_full(Q_ptr, q_base, offs_m, offs_dk, D_QK, D_QK_EXACT)
                        do = _load_tile_full(dO_ptr, q_base, offs_m, offs_dv, D_V, D_V_EXACT)
                        lse = tl.load(L_ptr + q_base + offs_m)
                        delta = tl.load(D_ptr + q_base + offs_m) if DO_DK else tl.zeros([BLOCK_M], dtype = tl.float32)
                        dk_acc, dv_acc = _bwd_dkv_step(
                            q, k, v, do, lse, delta, n_valid[:, None], n_valid[:, None], dk_acc, dv_acc,
                            offs_m, offs_n, b, head_q, N_k,
                            scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                            dropout_p, inv_keep_prob, head_seed,
                            Bias_ptr, bias_sb, bias_sh, bias_sq,
                            False, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
                        )

                    dk_acc, dv_acc = _bwd_dkv_causal_range(
                        tl.maximum(q_lo, q_full_hi), N_q, Q_ptr, dO_ptr, L_ptr, D_ptr,
                        q_base, k, v, offs_n, n_valid, offs_dk, offs_dv, dk_acc, dv_acc,
                        b, head_q, N_q, N_k, causal_offset,
                        scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                        dropout_p, inv_keep_prob, head_seed,
                        Bias_ptr, bias_sb, bias_sh, bias_sq,
                        D_QK, D_V, D_QK_EXACT, D_V_EXACT, BLOCK_M, MASK_MODE,
                        HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
                    )
            else:
                q_lo = tl.maximum(0, ((k_start - causal_offset) // BLOCK_M) * BLOCK_M) if DENSE_CAUSAL else 0
                for g in range(group_size):
                    head_q = head_kv * group_size + g
                    q_base = (b * H_q + head_q).to(tl.int64) * N_q
                    head_seed = _head_seed(rng_seed, b, head_q, H_q)

                    for q_start in range(q_lo, N_q, BLOCK_M):
                        offs_m = q_start + tl.arange(0, BLOCK_M)
                        m_valid = offs_m < N_q
                        in_bounds = n_valid[:, None] & m_valid[None, :]
                        valid = _eval_dense_mask(
                            DenseMask_ptr, b, head_q, offs_m[None, :], offs_n[:, None], in_bounds, offs_n, n_valid,
                            N_k, causal_offset, mask_sb, mask_sh, mask_sq, DENSE_CAUSAL, DENSE_KEY_ONLY, True
                        )
                        if tl.max(valid.to(tl.int32)) != 0:
                            q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK, D_QK_EXACT)
                            do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V, D_V_EXACT)
                            lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
                            delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0) if DO_DK else tl.zeros([BLOCK_M], dtype = tl.float32)
                            dk_acc, dv_acc = _bwd_dkv_step(
                                q, k, v, do, lse, delta, valid, in_bounds, dk_acc, dv_acc,
                                offs_m, offs_n, b, head_q, N_k,
                                scale, scale_log2e, inv_cap, scale_inv_cap, cap_log2e,
                                dropout_p, inv_keep_prob, head_seed,
                                Bias_ptr, bias_sb, bias_sh, bias_sq,
                                True, HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, USE_PTX_TANH, DO_DK, DO_DV, DOT_PRECISION
                            )

        if DO_DV:
            _store_tile(dV_ptr, kv_base, offs_n, n_valid, offs_dv, dv_acc.to(dV_ptr.dtype.element_ty), D_V, D_V_EXACT)
        if DO_DK:
            _store_tile(dK_ptr, kv_base, offs_n, n_valid, offs_dk, (dk_acc * scale).to(dK_ptr.dtype.element_ty), D_QK, D_QK_EXACT)

# tile selection (tuned for Ampere / Ada / Hopper SMEM budgets)

def select_fwd_tiles(dim_qk_pad: int, dim_v_pad: int, dtype: torch.dtype, q_len: int, k_len: int) -> tuple[int, int, int, int]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    if dtype != torch.float32:
        if dim_max <= 64:
            return 64, 64, 4, 3
        if dim_max <= 128:
            return (128, 64, 8, 2) if (q_len >= 256 and k_len >= 256) else (64, 64, 4, 2)
        return 64, 32, 4, 2

    if dim_max <= 64:
        return 64, 64, 4, 2
    if dim_max <= 128:
        return 64, 32, 4, 2
    return 32, 32, 4, 1

def select_bwd_tiles(dim_qk_pad: int, dim_v_pad: int, dtype: torch.dtype) -> tuple[int, int, int, int]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    if dtype != torch.float32:
        if dim_max <= 64:
            return 64, 64, 4, 2
        if dim_max <= 128:
            return 64, 64, 8, 2
        return 32, 32, 4, 1

    if dim_max <= 64:
        return 64, 32, 4, 2
    if dim_max <= 128:
        return 32, 32, 4, 2
    return 16, 16, 4, 1

# launchers & autograd

def kernel_launch_kwargs(
    dim_qk: int, dim_v: int, dim_qk_pad: int, dim_v_pad: int,
    block_m: int, block_n: int,
    plan: TransfusionAttnPlan, config: TransfusionAttnConfig,
    has_bias: bool, num_warps: int, num_stages: int
) -> dict:
    return dict(
        D_QK = dim_qk, D_V = dim_v,
        D_QK_PAD = dim_qk_pad, D_V_PAD = dim_v_pad,
        D_QK_EXACT = (dim_qk == dim_qk_pad), D_V_EXACT = (dim_v == dim_v_pad),
        BLOCK_M = block_m, BLOCK_N = block_n,
        **plan.kernel_flags(),
        **config.kernel_flags(has_bias),
        num_warps = num_warps, num_stages = num_stages
    )

def launch_transfusion_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    plan: TransfusionAttnPlan,
    bias_f32: Tensor | None,
    config: TransfusionAttnConfig,
    rng_seed: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    q, k, v = (t.contiguous() for t in (q, k, v))
    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
    device = q.device

    plan.validate(batch, heads, q_len, k_len)

    dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
    block_m, block_n, num_warps, num_stages = select_fwd_tiles(dim_qk_pad, dim_v_pad, q.dtype, q_len, k_len)

    out = torch.empty((batch, heads, q_len, dim_v), dtype = q.dtype, device = device)
    lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = device)

    _, _, _, dummy_f32 = dummy_buffers(device)
    num_m, num_n = ceil_div(q_len, block_m), ceil_div(k_len, block_n)
    kv_tbl, _ = plan.table_ptrs(batch, q_len, k_len, block_m, block_n, device)

    _transfusion_fwd_kernel[(num_m, heads, batch)](
        q, k, v, out, lse,
        default(bias_f32, dummy_f32),
        *plan.struct_ptrs(device),
        *plan.chunk_bitmask_ptrs(device),
        *kv_tbl,
        q_len, k_len, heads, kv_heads, num_m, num_n,
        *config.runtime_args(plan, rng_seed),
        **kernel_launch_kwargs(dim_qk, dim_v, dim_qk_pad, dim_v_pad, block_m, block_n, plan, config, exists(bias_f32), num_warps, num_stages)
    )

    return q, k, v, out, lse

class TritonTransfusionAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, attn_bias, plan: TransfusionAttnPlan, bias_f32, config: TransfusionAttnConfig, return_lse: bool):
        rng_seed = sample_rng_seed(config.dropout_p)
        q, k, v, out, lse = launch_transfusion_forward(q, k, v, plan, bias_f32, config, rng_seed)

        ctx.save_for_backward(q, k, v, out, lse, bias_f32)
        ctx.plan = plan
        ctx.config = config
        ctx.rng_seed = rng_seed
        ctx.return_lse = return_lse

        if return_lse:
            return out, lse

        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        q, k, v, out, lse, bias_f32 = ctx.saved_tensors
        plan: TransfusionAttnPlan = ctx.plan
        config: TransfusionAttnConfig = ctx.config
        rng_seed: int = ctx.rng_seed

        grad_out = torch.zeros_like(out) if not exists(grad_outputs[0]) else grad_outputs[0]
        grad_lse = grad_outputs[1] if (ctx.return_lse and len(grad_outputs) > 1) else None
        grad_out = grad_out.contiguous().to(q.dtype)
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
        device = q.device

        dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
        block_m, block_n, num_warps, num_stages = select_bwd_tiles(dim_qk_pad, dim_v_pad, q.dtype)

        _, _, _, dummy_f32 = dummy_buffers(device)
        num_m, num_n = ceil_div(q_len, block_m), ceil_div(k_len, block_n)

        need_q, need_k, need_v, need_bias_in = ctx.needs_input_grad[:4]
        need_bias = exists(bias_f32) and need_bias_in
        grad_q = grad_k = grad_v = grad_bias = None

        if need_q or need_k or need_bias:
            delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = device)
            _transfusion_bwd_delta_kernel[(ceil_div(q_len, 64), heads, batch)](
                out, grad_out, delta_vec, q_len, heads,
                D_V = dim_v, D_V_PAD = dim_v_pad, D_V_EXACT = (dim_v == dim_v_pad),
                BLOCK_M = 64, num_warps = 4
            )
            if exists(grad_lse):
                delta_vec.sub_(grad_lse.to(torch.float32), alpha = LOG2E)
        else:
            delta_vec = dummy_f32

        kv_tbl, q_tbl = plan.table_ptrs(batch, q_len, k_len, block_m, block_n, device, need_bwd = (need_k or need_v))

        shared_ptrs = (default(bias_f32, dummy_f32), *plan.struct_ptrs(device))
        shared_args = (q_len, k_len, heads, kv_heads, num_m, num_n, *config.runtime_args(plan, rng_seed))
        shared_kw = kernel_launch_kwargs(dim_qk, dim_v, dim_qk_pad, dim_v_pad, block_m, block_n, plan, config, exists(bias_f32), num_warps, num_stages)

        if need_q or need_bias:
            dq_buf = torch.empty_like(q) if need_q else dummy_f32
            dbias_buf = torch.zeros_like(bias_f32) if need_bias else dummy_f32

            _transfusion_bwd_dq_kernel[(num_m, heads, batch)](
                q, k, v, grad_out, lse, delta_vec,
                dq_buf, dbias_buf,
                *shared_ptrs,
                *plan.chunk_bitmask_ptrs(device),
                *kv_tbl,
                *shared_args,
                HAS_BIAS_GRAD = need_bias,
                BIAS_IS_BROADCAST = config.bias_is_broadcast,
                DO_DQ = need_q,
                **shared_kw
            )

            grad_q = dq_buf if need_q else None
            grad_bias = restore_grad(dbias_buf, config.bias_meta) if need_bias else None

        if need_k or need_v:
            dk_buf = torch.empty_like(k) if need_k else dummy_f32
            dv_buf = torch.empty_like(v) if need_v else dummy_f32

            _transfusion_bwd_dkv_kernel[(num_n, kv_heads, batch)](
                q, k, v, grad_out, lse, delta_vec,
                dk_buf, dv_buf,
                *shared_ptrs,
                *plan.chunk_bitmask_ptrs(device, transposed = True),
                *q_tbl,
                *shared_args,
                DO_DK = need_k,
                DO_DV = need_v,
                **shared_kw
            )

            grad_k = dk_buf if need_k else None
            grad_v = dv_buf if need_v else None

        return grad_q, grad_k, grad_v, grad_bias, None, None, None, None

# public api

def resolve_attn_plan(
    k_len: int,
    *,
    q_len: int | None = None,
    plan: TransfusionAttnPlan | None,
    causal: bool,
    row_end: Tensor | None,
    clean_row_end: Tensor | None,
    noisy_block_id: Tensor | None,
    is_excluded: Tensor | None,
    tok_chunk_id: Tensor | None,
    tok_role: Tensor | None,
    chunk_attn: Tensor | None,
    q_offset: int,
    modality_positions: Tensor | None,
    excluded_spans: Tensor | None,
    attn_mask: Tensor | None,
    key_mask: Tensor | None,
    device: torch.device
) -> TransfusionAttnPlan:
    if exists(plan):
        return plan.to(device)

    if exists(tok_chunk_id):
        assert exists(tok_role) and exists(chunk_attn), 'chunk attention requires `tok_chunk_id`, `tok_role`, and `chunk_attn`'
        return TransfusionAttnPlan.from_chunk_attn(tok_chunk_id, tok_role, chunk_attn, q_offset = q_offset).to(device)

    if exists(clean_row_end) or exists(noisy_block_id):
        assert exists(clean_row_end) and exists(noisy_block_id), 'block_causal attention requires both `clean_row_end` and `noisy_block_id`'
        return TransfusionAttnPlan.from_block_causal(clean_row_end, noisy_block_id, is_excluded = is_excluded, q_offset = q_offset).to(device)

    if exists(row_end):
        return TransfusionAttnPlan.from_row_end(row_end, is_excluded = is_excluded, q_offset = q_offset).to(device)

    if exists(modality_positions):
        return TransfusionAttnPlan.from_modality_positions(
            k_len, modality_positions, excluded_spans = excluded_spans, q_offset = q_offset, q_len = q_len
        ).to(device)

    if exists(attn_mask) or exists(key_mask):
        return TransfusionAttnPlan.from_dense(attn_mask = attn_mask, key_mask = key_mask, causal = causal).to(device)

    return TransfusionAttnPlan.causal() if causal else TransfusionAttnPlan.full()

def triton_transfusion_attention(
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
    attn_bias: Tensor | None = None,
    scale: float | None = None,
    softclamp_value: float | None = None,
    dropout_p: float = 0.,
    return_lse: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    assert_triton_transfusion_available()
    assert can_use_triton_transfusion(q, k, v, dropout_p = dropout_p), (
        f'triton_transfusion_attention expects matching 4D CUDA/XPU tensors with head dim <= 256 and H_q % H_kv == 0, '
        f'got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}, dtype={q.dtype}, device={q.device}'
    )

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, _, k_len, _ = shape(v, 'b hkv n d')
    device = q.device

    if batch == 0 or q_len == 0 or k_len == 0:
        return empty_attn_out(q, v, q, k, v, attn_bias, return_lse = return_lse)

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

    bias_f32, bias_strides, bias_is_broadcast, bias_meta = normalize_attn_bias(
        attn_bias, batch, heads, q_len, k_len, device
    )

    attn_scale = float(default(scale, dim_qk ** -0.5))
    assert attn_scale >= 0., f'attention scale must be non-negative, got {attn_scale}'

    config = TransfusionAttnConfig(
        scale = attn_scale,
        softclamp_value = float(default(softclamp_value, 0.)),
        dropout_p = float(dropout_p),
        bias_strides = bias_strides,
        bias_is_broadcast = bias_is_broadcast,
        bias_meta = bias_meta,
        dense_mask_strides = resolved_plan.dense_mask_strides(batch, heads, q_len, k_len),
        dot_precision = dot_precision_for_dtype(q.dtype, device),
        use_ptx_tanh = (q.dtype != torch.float32) and supports_ptx_tanh(device)
    )

    if not needs_autograd(q, k, v, attn_bias):
        _, _, _, out, lse = launch_transfusion_forward(
            q, k, v, resolved_plan, bias_f32, config, sample_rng_seed(config.dropout_p)
        )
        return (out, lse) if return_lse else out

    return TritonTransfusionAttention.apply(
        q, k, v, attn_bias, resolved_plan, bias_f32, config, return_lse
    )
