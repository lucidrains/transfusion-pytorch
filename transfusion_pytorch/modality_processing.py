from __future__ import annotations

"""
modality processing strategies for transfusion

  naive    - per-instance reference baseline
  grouped  - batches same (type, shape) groups in CompiledPlan
  flat     - batches whole modality type across varying shapes in CompiledPlan
  hybrid   - groups same shapes, falls back to flat for singletons in CompiledPlan
  auto     - (default) selects grouped vs flat per modality type in CompiledPlan
"""

import array
import math
import threading

from collections import defaultdict, OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial, wraps
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, tensor, is_tensor, cat, stack
from torch import nn
from torch.distributions import Distribution, Normal, SigmoidTransform, TransformedDistribution

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from torch_einops_utils import (
    pack_with_inverse,
    pad_at_dim,
    pad_sequence,
    temp_eval
)
from torch_einops_utils.shape import exists, default, divisible_by

from .welford_normalizer import apply_latent_normalizer
from .attn_rules import Chunk, is_key as is_modality_key
from .modality_sample import (
    ItemLossWeight,
    ModalityItem,
    ModalitySample as _ModalitySampleClass,
    ModalityBatch,
    TEXT_KEY,
    validate_continuous_tensor,
    validate_loss_weight,
    validate_modality_key
)
from .nim import get_nim_fast_ops, tensor_buffer
from .slot_adanorm import SlotLayout, SlotTimeCond, use_compact_time_cond_enabled
from .self_flow import (
    append_dims,
    DualTokenMeta,
    DualTimestepContext,
    NoisedModality,
    is_student_dual,
    noise_modality_dual,
    reconcile_projected_dual,
    record_dual_masks,
    record_all_token_align,
    replay_or_run,
    resolve_text_drop
)

# tensor typing (mirrors transfusion.py, kept local to avoid a circular import)

import jaxtyping

class TorchTyping:
    def __init__(self, abstract_dtype):
        self.abstract_dtype = abstract_dtype

    def __getitem__(self, shapes: str):
        return self.abstract_dtype[Tensor, shapes]

Float = TorchTyping(jaxtyping.Float)
Int   = TorchTyping(jaxtyping.Int)

# types

ModalitySampleItem = (
    Int[''] | Int['_'] | Float['...'] |
    tuple[int, Tensor] | tuple[str, Tensor] | ModalityItem |
    tuple[Int[''] | Int['_'], ItemLossWeight] | tuple[Float['...'], ItemLossWeight] |
    tuple[int, Tensor, ItemLossWeight] | tuple[str, Tensor, ItemLossWeight] |
    str | tuple[int] | tuple[str] | Chunk
)

ModalitySample = _ModalitySampleClass | list[ModalitySampleItem]

BatchedModalitySampleItem = (
    Int['_ _'] | Float['_ ...'] |
    tuple[int, Tensor] | tuple[str, Tensor] | ModalityItem |
    tuple[Int['_ _'], ItemLossWeight] | tuple[Float['_ ...'], ItemLossWeight] |
    tuple[int, Tensor, ItemLossWeight] | tuple[str, Tensor, ItemLossWeight] |
    str | tuple[int] | tuple[str] | Chunk
)

BatchedModalitySample = ModalityBatch | list[BatchedModalitySampleItem]

class ParsedItem(NamedTuple):
    # one raw batch entry normalized to its kind, tensor, modality type and trailing loss weight spec

    kind: str # 'text' or 'modality'
    tensor: Tensor
    modality_type: int | str | None
    loss_weight: ItemLossWeight | None

GetPredFlows = dict[int, list[Callable[[Tensor], Tensor]]]

# small helpers

_INT_DTYPES = (torch.int32, torch.int64)

def join(arr, delimiter = ''):
    return delimiter.join(arr)

def is_int_tensor(t):
    return is_tensor(t) and t.dtype in _INT_DTYPES

def device_key(device) -> tuple[str, int | None]:
    if isinstance(device, torch.device):
        return (device.type, device.index)
    d = torch.device(device)
    return (d.type, d.index)

_MISSING = object()

class LRUCache:
    # O(1) bounded LRU cache backed by OrderedDict, with optional byte budget for large tensors (e.g. attention masks)

    def __init__(self, max_size = 128, max_bytes: int | None = None):
        self.max_size = max_size
        self.max_bytes = max_bytes
        self.store: OrderedDict = OrderedDict()
        self.total_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key, default_val = None):
        entry = self.store.get(key, _MISSING)
        if entry is _MISSING:
            return default_val
        self.store.move_to_end(key)
        self.hits += 1
        return entry[0] if exists(self.max_bytes) else entry

    def put(self, key, value):
        self.misses += 1
        if not exists(self.max_bytes):
            self.store[key] = value
            self.store.move_to_end(key)
            while len(self.store) > self.max_size:
                self.store.popitem(last = False)
            return

        nbytes = value.numel() * value.element_size() if is_tensor(value) else 0
        if nbytes > self.max_bytes // 2:
            return

        if key in self.store:
            self.total_bytes -= self.store[key][1]
        self.store[key] = (value, nbytes)
        self.store.move_to_end(key)
        self.total_bytes += nbytes

        while len(self.store) > self.max_size or self.total_bytes > self.max_bytes:
            _, (_, evicted_bytes) = self.store.popitem(last = False)
            self.total_bytes -= evicted_bytes

    def get_or_build(self, key, build_fn):
        val = self.get(key, _MISSING)
        if val is not _MISSING:
            return val
        val = build_fn()
        self.put(key, val)
        return val

    def clear(self):
        self.store.clear()
        self.total_bytes = 0
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self.store)

def ByteBudgetLRUCache(max_size = 32, max_bytes = 64 * 1024 * 1024) -> LRUCache:
    return LRUCache(max_size = max_size, max_bytes = max_bytes)

def get_lru_cache(model, name: str, max_size = 128, max_bytes: int | None = None) -> LRUCache:
    cache = getattr(model, name, None)
    if not isinstance(cache, LRUCache):
        cache = LRUCache(max_size = max_size, max_bytes = max_bytes)
        setattr(model, name, cache)
    return cache

def cached_value(model, name, key, build_fn, max_size = 128):
    # per model + key LRU cache (meta tokens, compiled forward plans, attention masks)

    return get_lru_cache(model, name, max_size = max_size).get_or_build(key, build_fn)

# low-level buffer, projection & arena primitives (isolated here to keep callers simple)

_ONES_BYTES = b'\x01' * 4096
_ARANGE_Q = array.array('q', range(4096))
_ARANGE_LOCK = threading.Lock()
_ARANGE_MAX_LEN = 1 << 20
_EMPTY_Q = array.array('q')
_EMPTY_U8 = bytearray()

def _ones_bytes(n: int) -> bytes:
    return _ONES_BYTES[:n] if n <= 4096 else b'\x01' * n

def _arange_q(n: int) -> array.array:
    if len(_ARANGE_Q) >= n:
        return _ARANGE_Q
    if n > _ARANGE_MAX_LEN:
        return array.array('q', range(n))
    with _ARANGE_LOCK:
        cur = len(_ARANGE_Q)
        if n > cur:
            _ARANGE_Q.extend(range(cur, min(_ARANGE_MAX_LEN, max(n, cur * 2))))
    return _ARANGE_Q

def _fill_q(val: int, n: int) -> array.array:
    return array.array('q', (val,)) * n

def _from_long_array(buf: array.array, shape: tuple[int, ...] | None = None) -> Tensor:
    t = torch.frombuffer(buf, dtype = torch.int64) if len(buf) else torch.empty((0,), dtype = torch.int64)
    return t.view(shape) if exists(shape) else t

def _from_bool_bytes(buf: bytearray, shape: tuple[int, ...] | None = None) -> Tensor:
    t = torch.frombuffer(buf, dtype = torch.bool) if len(buf) else torch.empty((0,), dtype = torch.bool)
    return t.view(shape) if exists(shape) else t

def _spans_to_index_array(spans: list[tuple[int, int]], total_cells: int) -> array.array:
    out = array.array('q')
    ar = _arange_q(total_cells)
    for start, length in spans:
        out.extend(ar[start : start + length])
    return out

def _repeat_index_tensor(lengths: tuple[int, ...]) -> Tensor:
    total = sum(lengths)
    if total == 0:
        return torch.empty((0,), dtype = torch.int64)
    if total >= 256:
        nim_ops = get_nim_fast_ops()
        if exists(nim_ops):
            out = torch.empty((total,), dtype = torch.int64)
            out_buf = tensor_buffer(out)
            if exists(out_buf):
                nim_ops.fill_repeat_indices(array.array('q', lengths), out_buf)
                return out
    return _from_long_array(_repeat_index_array(lengths))

def _repeat_index_array(lengths: tuple[int, ...]) -> array.array:
    out = array.array('q')
    for i, ln in enumerate(lengths):
        if ln:
            out.extend(_fill_q(i, ln))
    return out

def _constant_step_slice(indices: list[int] | tuple[int, ...]) -> slice | None:
    # recognize constant-step ascending index sequences so callers can use a zero-copy strided slice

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

@contextmanager
def cached_tensor_context():
    # build cached metadata outside inference_mode and autograd so eval never poisons later training
    with torch.inference_mode(False), torch.no_grad():
        yield

def logit_normal_time_dist(
    shape: tuple[int, ...],
    device: torch.device | None = None,
    mean: float = -0.8,
    std: float = 0.8
) -> Tensor:
    # JiT shifted logit-normal timestep schedule (https://arxiv.org/abs/2511.13720)
    return (torch.randn(shape, device = device) * std + mean).sigmoid()

class LogitNormal(TransformedDistribution):
    # JiT shifted logit-normal timestep distribution (https://arxiv.org/abs/2511.13720)

    def __init__(self, mean: float = -0.8, std: float = 0.8):
        assert std > 0., f'std must be positive, got {std}'
        self.loc = mean
        self.scale = std
        super().__init__(Normal(mean, std), SigmoidTransform())

    def __call__(self, shape: tuple[int, ...], device: torch.device | None = None) -> Tensor:
        return logit_normal_time_dist(shape, device = device, mean = self.loc, std = self.scale)

    def __eq__(self, other) -> bool:
        return isinstance(other, LogitNormal) and self.loc == other.loc and self.scale == other.scale

    def __repr__(self) -> str:
        return f'LogitNormal(mean={self.loc}, std={self.scale})'

def sample_modality_times(
    time_dist: Distribution | Callable | None,
    shape: tuple[int, ...],
    device
) -> Tensor:
    if not exists(time_dist):
        return torch.rand(shape, device = device, dtype = torch.float32)

    if callable(time_dist):
        out = time_dist(shape, device).to(device = device, dtype = torch.float32)
    elif isinstance(time_dist, Distribution):
        assert len(time_dist.batch_shape) == 0 and len(time_dist.event_shape) == 0, \
            f'time_dist must be a scalar distribution, got batch_shape {tuple(time_dist.batch_shape)} event_shape {tuple(time_dist.event_shape)}'
        out = time_dist.sample(shape).to(device = device, dtype = torch.float32)
    else:
        raise TypeError(f'unsupported time_dist type: {type(time_dist).__name__}')

    assert tuple(out.shape) == shape, f'time_dist returned shape {tuple(out.shape)}, expected {shape}'
    return out

def sample_modality_noise(
    noise_dist: Distribution | Callable | None,
    shape: tuple[int, ...],
    device,
    dtype = torch.float32
) -> Tensor:
    if not exists(noise_dist):
        return torch.randn(shape, device = device, dtype = dtype)

    if isinstance(noise_dist, Distribution):
        assert len(noise_dist.batch_shape) == 0, \
            f'noise_dist must have empty batch_shape, got {tuple(noise_dist.batch_shape)}'
        event_shape = tuple(noise_dist.event_shape)
        if event_shape:
            n_ev = len(event_shape)
            assert len(shape) >= n_ev and tuple(shape[-n_ev:]) == event_shape, \
                f'noise_dist event_shape {event_shape} does not match trailing shape of {shape}'
            sample_shape = shape[:-n_ev]
        else:
            sample_shape = shape
        out = noise_dist.sample(sample_shape).to(device = device, dtype = dtype)
    else:
        out = noise_dist(shape, device, dtype).to(device = device, dtype = dtype)

    assert tuple(out.shape) == shape, f'noise_dist returned shape {tuple(out.shape)}, expected {shape}'
    return out

def sample_modality_noise_like(
    noise_dist: Distribution | Callable | None,
    latent: Tensor,
    *,
    channel_first: bool = False,
    batched: bool = True
) -> Tensor:
    if not exists(noise_dist):
        return torch.randn_like(latent)

    if channel_first and (callable(noise_dist) or len(noise_dist.event_shape) > 0):
        ch_dim = 1 if batched else 0
        cl = latent.movedim(ch_dim, -1)
        return sample_modality_noise(noise_dist, tuple(cl.shape), cl.device, cl.dtype).movedim(-1, ch_dim)

    return sample_modality_noise(noise_dist, tuple(latent.shape), latent.device, latent.dtype)

def _build_custom_time_slots(by_type: dict[int, list[int]], device) -> tuple[tuple[int, Tensor | slice, int], ...]:
    return tuple(
        (mtype, sl if exists(sl := _constant_step_slice(flat)) else tensor(flat, device = device, dtype = torch.long), len(flat))
        for mtype, flat in by_type.items()
    )

def _scatter_custom_times(
    sampled: Tensor,
    slots: tuple[tuple[int, Tensor | slice, int], ...] | list[tuple[int, Tensor | slice, int]],
    model,
    device
) -> Tensor:
    flat_sampled = sampled.view(-1)
    for mtype, sel, n in slots:
        t_vals = sample_modality_times(model.get_modality_info_by_slot(mtype).time_dist, (n,), device)
        if isinstance(sel, slice):
            flat_sampled[sel] = t_vals
        else:
            flat_sampled.index_copy_(0, sel, t_vals)
    return sampled

def sample_batch_modality_times(
    mod_types_per_sample: list[list[int]],
    num_modalities: Tensor,
    model,
    device,
    *,
    block_causal: bool = False
) -> Tensor:
    batch = len(mod_types_per_sample)
    max_m = max((len(m) for m in mod_types_per_sample), default = 0)
    if max_m == 0:
        return torch.empty((batch, 0), device = device, dtype = torch.float32)

    by_type: dict[int, list[int]] = defaultdict(list)
    for b, mtypes in enumerate(mod_types_per_sample):
        for m, mtype in enumerate(mtypes):
            if exists(model.get_modality_info_by_slot(mtype).time_dist):
                by_type[mtype].append(b * max_m + m)

    slots = _build_custom_time_slots(by_type, device)
    sampled = _scatter_custom_times(torch.rand((batch, max_m), device = device, dtype = torch.float32), slots, model, device)

    if block_causal or max_m == 1:
        return sampled

    rand_num = torch.floor(torch.rand((batch, 1), device = device, dtype = torch.float32) * num_modalities.float().unsqueeze(1))
    prev_decoded = torch.arange(max_m, device = device).unsqueeze(0) < rand_num
    return torch.where(prev_decoded, 0.5, sampled)

def _lerp(noise: Tensor, x: Tensor, t: Tensor) -> Tensor:
    return torch.lerp(noise, x, t) if (t.dtype == x.dtype and noise.dtype == x.dtype) else (x * t + noise * (1. - t))

@dataclass
class _XmFlatIndices:
    src_idx: Tensor | None = None
    cand_idx: Tensor | None = None
    pos_idx: Tensor | None = None
    anti_idx: Tensor | None = None
    anti_neg: Tensor | None = None
    uniform_len: int | None = None
    repeat_idx: Tensor | None = None

def _sample_xm_noise(
    latent: Tensor,
    noise_dist: Distribution | Callable | None,
    *,
    xm_candidates: int = 1,
    antithetic: bool = False,
    channel_first: bool = False,
    batched: bool = True,
    xm_flat: _XmFlatIndices | None = None
) -> Tensor:
    # explorative modeling (Gladstone et al. https://arxiv.org/abs/2607.27372)
    # optional antithetic noise pairing (+z, -z) (Jia et al. https://arxiv.org/abs/2506.06185) for centered Gaussian prior

    if xm_candidates <= 1 or not antithetic or exists(noise_dist):
        return sample_modality_noise_like(noise_dist, latent, channel_first = channel_first, batched = batched)

    half = (xm_candidates + 1) // 2

    if batched:
        base = torch.randn((latent.shape[0] // xm_candidates, half, *latent.shape[1:]), device = latent.device, dtype = latent.dtype)
        return rearrange(cat((base, -base), dim = 1)[:, :xm_candidates], 'g k ... -> (g k) ...')

    tok_dim = 1 if channel_first else 0
    base_toks = (latent.shape[tok_dim] // xm_candidates) * half
    base_shape = (latent.shape[0], base_toks) if channel_first else (base_toks, latent.shape[1])

    base = torch.randn(base_shape, device = latent.device, dtype = latent.dtype)
    noise = base.index_select(tok_dim, xm_flat.anti_idx)
    neg_mask = rearrange(xm_flat.anti_neg, 't -> 1 t' if channel_first else 't -> t 1')
    return torch.where(neg_mask, -noise, noise)

def _noise_flow(
    latent: Tensor,
    t: Tensor,
    noise_dist: Distribution | Callable | None = None,
    *,
    channel_first: bool = False,
    batched: bool = True,
    noise: Tensor | None = None,
    xm_candidates: int = 1,
    antithetic: bool = False,
    xm_flat: _XmFlatIndices | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    # sample (or reuse) noise, flow target (x - noise), and interpolated latent

    if not exists(noise):
        noise = _sample_xm_noise(
            latent, noise_dist,
            xm_candidates = xm_candidates,
            antithetic = antithetic,
            channel_first = channel_first,
            batched = batched,
            xm_flat = xm_flat
        )
    flow = latent - noise
    return noise, flow, _lerp(noise, latent, t)

def noise_modality(
    latent: Tensor,
    base_times: Tensor,
    t_scale: Tensor,
    lengths: int | tuple[int, ...] | list[int],
    modality_type: int,
    mod,
    dual_ctx: DualTimestepContext | None,
    *,
    channel_first: bool,
    batched: bool,
    flat_packed: bool = False,
    repeat_idx: Tensor | None = None,
    withheld_mask: Tensor | None = None,
    per_token_times: Tensor | None = None,
    xm_candidates: int = 1,
    xm_antithetic_noise: bool = False,
    xm_flat: _XmFlatIndices | None = None
) -> NoisedModality:
    return noise_modality_dual(
        latent, base_times, t_scale, lengths, modality_type, dual_ctx,
        sample_times_fn = partial(sample_modality_times, mod.time_dist),
        noise_flow_fn = partial(
            _noise_flow,
            noise_dist = mod.noise_dist,
            channel_first = channel_first,
            batched = batched,
            xm_candidates = xm_candidates,
            antithetic = xm_antithetic_noise,
            xm_flat = xm_flat
        ),
        per_token = _is_shape_preserving_proj(mod.latent_to_model),
        channel_first = channel_first, batched = batched, flat_packed = flat_packed,
        repeat_idx = repeat_idx, withheld_mask = withheld_mask,
        per_token_times = per_token_times,
        xm_candidates = xm_candidates,
        xm_src_idx = xm_flat.src_idx if exists(xm_flat) else None,
        xm_repeat_idx = xm_flat.cand_idx if exists(xm_flat) else None
    )

def _get_arange(model, device: torch.device, length: int, dtype = torch.long) -> Tensor:
    # grow-on-demand per (model, device, dtype) arange buffer

    cache = getattr(model, '_arange_cache', None)
    if not exists(cache):
        cache = {}
        model._arange_cache = cache

    key = (device.type, device.index, dtype)
    buf = cache.get(key)
    if not exists(buf) or buf.shape[0] < length:
        alloc_len = max(length, buf.shape[0] * 2 if exists(buf) else 256)
        with cached_tensor_context():
            buf = torch.arange(alloc_len, device = device, dtype = dtype)
        cache[key] = buf
    return buf[:length]

class _ArenaSlot:
    __slots__ = ('tensor',)

    def __init__(self):
        self.tensor: Tensor | None = None

def _slot_val(slot: _ArenaSlot | None) -> Tensor | None:
    return slot.tensor if exists(slot) else None

class _DeviceArena:
    # coalesce CPU int64 & bool metadata tensors into one H2D transfer on commit(),
    # delivering zero-copy views on device (or zero-copy passthrough on CPU)

    __slots__ = ('_longs', '_bools', '_callbacks')

    def __init__(self):
        self._longs: list[tuple[Tensor, tuple[int, ...], Callable[[Tensor], None]]] = []
        self._bools: list[tuple[Tensor, tuple[int, ...], Callable[[Tensor], None]]] = []
        self._callbacks: list[Callable[[], None]] = []

    def stage(self, t: Tensor) -> _ArenaSlot:
        slot = _ArenaSlot()
        self._push(t, partial(setattr, slot, 'tensor'))
        return slot

    def bind(self, obj, attr: str, t: Tensor) -> None:
        self._push(t, partial(setattr, obj, attr))

    def bind_tuple(self, obj, attr: str, tensors: tuple[Tensor, ...]) -> None:
        slots = [self.stage(t) for t in tensors]
        self._callbacks.append(lambda: setattr(obj, attr, tuple(s.tensor for s in slots)))

    def _push(self, t: Tensor, setter: Callable[[Tensor], None]) -> None:
        entry = (t.reshape(-1), tuple(t.shape), setter)
        (self._bools if t.dtype == torch.bool else self._longs).append(entry)

    def commit(self, device: torch.device) -> None:
        with cached_tensor_context():
            if device.type == 'cpu':
                for flat, shape, setter in (*self._longs, *self._bools):
                    t = flat.clone() if flat.is_inference() else flat
                    setter(t.view(shape))
            else:
                self._commit_device(device)

        for cb in self._callbacks:
            cb()

    def _commit_device(self, device: torch.device) -> None:
        long_parts = [flat for flat, _, _ in self._longs]
        long_total = sum(f.shape[0] for f in long_parts)
        bool_total = sum(flat.shape[0] for flat, _, _ in self._bools)
        bool_words = (bool_total + 7) // 8

        if bool_total > 0:
            bool_pad = torch.empty(bool_words, dtype = torch.int64)
            bool_u8 = bool_pad.view(torch.uint8)
            off = 0
            for flat, _, _ in self._bools:
                n = flat.shape[0]
                if n:
                    bool_u8[off : off + n].copy_(flat.view(torch.uint8))
                    off += n
            long_parts.append(bool_pad)

        if long_parts:
            packed = (long_parts[0] if len(long_parts) == 1 else cat(long_parts, dim = 0)).to(device)

            off = 0
            for flat, shape, setter in self._longs:
                n = flat.shape[0]
                setter(packed.narrow(0, off, n).view(shape))
                off += n

        if bool_total > 0:
            bool_dev = packed.narrow(0, long_total, bool_words).view(torch.uint8)
            boff = 0
            for flat, shape, setter in self._bools:
                n = flat.shape[0]
                setter(bool_dev.narrow(0, boff, n).view(torch.bool).view(shape))
                boff += n
        elif self._bools:
            for _, shape, setter in self._bools:
                setter(torch.empty(shape, device = device, dtype = torch.bool))

_TOKEN_INDEPENDENT_MODULES = (
    nn.Identity, nn.Linear,
    nn.GELU, nn.SiLU, nn.ReLU, nn.LeakyReLU, nn.Mish, nn.Tanh, nn.Sigmoid, nn.Dropout
)

def _noise_dist_allows_flat(noise_dist) -> bool:
    if not exists(noise_dist):
        return True
    if isinstance(noise_dist, Distribution):
        return len(noise_dist.event_shape) <= 1
    return False

def _is_unhooked(module: nn.Module) -> bool:
    return (
        not module._forward_hooks and
        not module._forward_pre_hooks and
        not module._backward_hooks and
        not module._backward_pre_hooks and
        not nn.modules.module._global_forward_hooks and
        not nn.modules.module._global_forward_pre_hooks and
        not nn.modules.module._global_backward_hooks and
        not nn.modules.module._global_backward_pre_hooks
    )

def _is_rearrange(module: nn.Module, pattern: str) -> bool:
    return type(module) is Rearrange and module.pattern == pattern

def _is_shape_preserving_proj(module: nn.Module) -> bool:
    # whether `latent_to_model` strictly preserves input axial shape (safe to pre-plan before running)

    if type(module) in _TOKEN_INDEPENDENT_MODULES:
        return True
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)) and len(module.normalized_shape) == 1:
        return True
    if _is_rearrange(module, 'b d ... -> b ... d'):
        return True
    if type(module) is nn.Sequential:
        return all(_is_shape_preserving_proj(m) for m in module)
    return False

def _fast_linear_proj(fn: nn.Module, x: Tensor, channel_first: bool, *, is_flat: bool, to_model: bool) -> Tensor:
    # bypass einops Rearrange wrapper for default unhooked Linear / Identity projections

    if _is_unhooked(fn):
        if type(fn) is nn.Identity:
            return x
        if type(fn) is nn.Linear:
            return F.linear(x, fn.weight, fn.bias)
        if channel_first and type(fn) is nn.Sequential and len(fn) == 2:
            rearr_i, proj_i, pat = (0, 1, 'b d ... -> b ... d') if to_model else (1, 0, 'b ... d -> b d ...')
            if _is_rearrange(fn[rearr_i], pat) and _is_unhooked(fn[rearr_i]) and _is_unhooked(fn[proj_i]):
                proj = fn[proj_i]
                if type(proj) in (nn.Linear, nn.Identity):
                    if to_model:
                        xt = x.T if is_flat else x.movedim(1, -1)
                        return F.linear(xt, proj.weight, proj.bias) if type(proj) is nn.Linear else xt
                    out = F.linear(x, proj.weight, proj.bias) if type(proj) is nn.Linear else x
                    return out.T if is_flat else out.movedim(-1, 1)

    if is_flat:
        return fn(x.unsqueeze(0))[0] if channel_first else fn(x)
    return fn(x)

def _to_device(t: Tensor, device) -> Tensor:
    # only pass non_blocking=True for pinned CPU->CUDA transfers; on MPS, non_blocking=True
    # on unpinned temporary CPU tensors can return before Metal finishes reading freed memory
    if t.device == device:
        return t
    if isinstance(device, str):
        device = torch.device(device)
    if t.device.type == device.type and (not exists(device.index) or t.device.index == device.index):
        return t
    non_blocking = device.type == 'cuda' and t.is_pinned()
    return t.to(device, non_blocking = non_blocking)

def stack_to_device(tensors: list[Tensor], device) -> Tensor:
    # stack on source device first when homogeneous so CPU->GPU/MPS becomes a single H2D transfer

    if len(tensors) == 1:
        return _to_device(tensors[0], device).unsqueeze(0)

    first_dev = tensors[0].device
    if all(t.device == first_dev for t in tensors):
        return _to_device(stack(tensors), device)

    return stack([_to_device(t, device) for t in tensors])

def cat_to_device(tensors: list[Tensor], dim: int, device) -> Tensor:
    # concatenate on source device first when homogeneous so CPU->GPU/MPS becomes a single H2D transfer

    if len(tensors) == 1:
        return _to_device(tensors[0], device)

    first_dev = tensors[0].device
    if all(t.device == first_dev for t in tensors):
        return _to_device(cat(tensors, dim = dim), device)

    return cat([_to_device(t, device) for t in tensors], dim = dim)

def add_temp_batch_dim(fn: Callable):
    @wraps(fn)
    def inner(t: Tensor, *args, **kwargs) -> Tensor:
        t = rearrange(t, '... -> 1 ...')
        out = fn(t, *args, **kwargs)
        out = rearrange(out, '1 ... -> ...')
        return out
    return inner

# clean x-prediction to velocity conversion

def clean_to_flow(
    pred_clean: Tensor,
    noised: Tensor,
    times: Tensor,
    eps: float = 5e-2
) -> Tensor:
    return (pred_clean - noised) / (1. - times).clamp_min(eps)

class ProcessedModalityBatch(NamedTuple):
    text: Int['b n']
    modality_tokens: Float['b n d']
    modality_positions: list[list[tuple[int, int, int]]]
    modality_pos_emb: list | None
    flows: dict[int, list[Tensor]]
    get_pred_flows: GetPredFlows
    get_recon_losses: dict[int, list[Callable[[Tensor], Tensor]]]
    pos_emb_max_axial_dims: dict[int, list[Tensor]]
    total_tokens: int | None
    loss_weights: Tensor | None # per token loss weights over the text buffer - None when the batch is unmasked
    excluded: Tensor | None # padded (start, end) spans not attended to - None when nothing is excluded
    flow_weights: dict[int, list[float | Tensor]] # per instance flow loss weights, aligned with the list in `flows`
    noisy_tokens: Float['b nz d'] | None = None
    noisy_pos_emb: list | None = None
    noisy_blocks: list[list[tuple[int, int, int, int]]] | None = None # per sample: (clean_offset, noisy_offset, length, modality_index)
    sample_item_spans: list[list[tuple[str, int, int, int, int, int]]] | None = None
    sample_total_lens: list[int] | None = None
    naive_dual_meta: dict[tuple[int, int], DualTokenMeta] | None = None
    to_flows: dict[int, list[Callable[[Tensor], Tensor]]] | None = None
    vc_xm_record_idxs: dict[int, list[int]] | None = None

def parse_modality_item(item) -> ParsedItem:
    # normalize one batch item to its kind, tensor (warding a lone zero-dim text token to length 1),
    # modality type and trailing loss weight spec - a number or a per-token tensor / list when given

    def ward_scalar(t):
        return rearrange(t, '-> 1') if is_int_tensor(t) and t.ndim == 0 else t

    assert exists(item), 'None is not a valid modality sample item'

    if isinstance(item, tuple):
        assert len(item) >= 1, 'empty tuple is not a valid modality sample item'
        first, *rest = item

        if isinstance(first, bool):
            raise AssertionError(
                f'bool {first!r} is not a valid modality key; modality keys must be str or non-negative int'
            )

        if is_modality_key(first):
            # (modality_key, tensor[, loss_weight])

            validate_modality_key(first)
            assert len(rest) in (1, 2), (
                f'modality tuple for {first!r} must have 2 or 3 elements `(key, tensor[, loss_weight])`, '
                f'received length {len(item)}'
            )
            payload, weight = rest[0], rest[1] if len(rest) == 2 else None
            assert is_tensor(payload), (
                f'expected torch.Tensor for modality {first!r}, received {type(payload).__name__}'
            )
            if first == TEXT_KEY:
                assert is_int_tensor(payload), (
                    f'text modality expects int32/int64 tensor, received {payload.dtype}'
                )
                return ParsedItem('text', ward_scalar(payload), None, weight)
            return ParsedItem('modality', ward_scalar(payload), first, weight)

        # (tensor[, loss_weight])

        assert is_tensor(first), (
            f'invalid tuple item: first element must be a modality key (str/int) or Tensor, '
            f'received {type(first).__name__}: {first!r}'
        )
        assert len(rest) <= 1, (
            f'unkeyed tensor tuple must have at most 2 elements `(tensor, loss_weight)`, received length {len(item)}'
        )
        weight = rest[0] if rest else None
        if is_int_tensor(first):
            return ParsedItem('text', ward_scalar(first), None, weight)
        assert first.is_floating_point(), (
            f'bare tensor must be int32/int64 (text) or floating-point (continuous modality 0), '
            f'received dtype {first.dtype}; pass an explicit `(modality_key, tensor)` tuple otherwise'
        )
        return ParsedItem('modality', first, 0, weight)

    assert is_tensor(item), (
        f'unsupported modality sample item of type {type(item).__name__}: {item!r}; '
        f'expected Tensor, (key, Tensor[, loss_weight]), ModalityItem, Chunk, or learned token key'
    )
    if is_int_tensor(item):
        return ParsedItem('text', ward_scalar(item), None, None)
    assert item.is_floating_point(), (
        f'bare tensor must be int32/int64 (text) or floating-point (continuous modality 0), '
        f'received dtype {item.dtype}; pass an explicit `(modality_key, tensor)` tuple otherwise'
    )
    return ParsedItem('modality', item, 0, None)

def to_named_modality_item(item) -> ModalityItem | None:
    # normalize a modality sample entry into its named `ModalityItem`, or None when it is text -
    # `ModalityItem` inputs pass through the same parse, so everything is accessed uniformly

    parsed = parse_modality_item(item)

    if parsed.kind == 'text':
        return None

    return ModalityItem(parsed.modality_type, parsed.tensor, parsed.loss_weight)

def normalize_item_spec(spec) -> tuple[ItemLossWeight, bool]:
    # the trailing value of a sample item, normalized to (loss weight, not attended):
    #   `True` / `1`   - attend, weight 1 (the default when omitted)
    #   `False`        - not attended at all, no loss
    #   number         - loss weight over the whole item; `0` and `0.` give no loss, still attended
    #   Bool / Float tensor or list - per-token loss weights over the item's tokens, any shape
    #   (flattened), length asserted

    if not exists(spec) or spec is True:
        return 1.0, False

    if spec is False:
        return 0.0, True

    validate_loss_weight(spec, allow_batched = False)

    if isinstance(spec, (int, float)):
        return float(spec), False

    if isinstance(spec, (list, tuple)):
        spec = tensor(spec)

    return spec.float().reshape(-1), False

def weight_is_zero(weight: ItemLossWeight) -> bool:
    if is_tensor(weight):
        return not bool(weight.any())
    return weight == 0.0

def is_withheld(weight: ItemLossWeight, not_attended: bool) -> bool:
    # an item with a zero (or absent) loss weight - attended to or not - contributes no loss

    return not_attended or weight_is_zero(weight)

def validate_modality(modality_tensor: Tensor, modality_type: int, model) -> None:
    assert 0 <= modality_type < model.num_modalities, f'received a modality index that is out of range. only {model.num_modalities} modalities specified'
    mod = model.get_modality_info_by_slot(modality_type)
    validate_continuous_tensor(
        modality_tensor,
        label = f'continuous modality {modality_type!r}',
        dim_latent = mod.dim_latent,
        num_dim = mod.num_dim,
        channel_first = mod.channel_first_latent
    )

def model_to_pred_flow(batch_index, start_index, modality_length, unpack_fn):
    # for parsing out the predicted flow from the flattened sequence of tokens coming out of the transformer

    def inner(embed: Float['b n d'], need_splice = True) -> Float['...']:
        embed = embed[batch_index]

        if need_splice:
            if modality_length == 0:
                embed = embed[:0]
            elif embed.shape[0] < (start_index + modality_length):
                embed = embed[-modality_length:]
            else:
                embed = embed[start_index:(start_index + modality_length)]

        embed = unpack_fn(embed)
        return embed

    return inner

def weighted_token_loss(token_loss: Tensor, weights = None, channel_first = False) -> Tensor:
    if token_loss.numel() == 0:
        return token_loss.sum() * 0.

    weights = default(weights, 1.)

    if not is_tensor(weights):
        return token_loss.mean() * weights

    pattern = 'c ... -> c (...)' if channel_first else '... c -> (...) c'
    mask_pattern = 't -> 1 t' if channel_first else 't -> t 1'

    flat_loss = rearrange(token_loss, pattern)
    mask = rearrange(weights, mask_pattern)
    dim_latent = token_loss.shape[0 if channel_first else -1]

    return (flat_loss * mask).sum() / (mask.sum().clamp_min(1e-8) * dim_latent)

def get_recon_loss(noised, times, clean, weights = None, channel_first = False):
    def inner(pred_flow):
        recon = noised + pred_flow * (1. - times)
        return weighted_token_loss((recon - clean) ** 2, weights, channel_first)

    return inner

def get_cached_meta_tokens(model, device, shape_str, modality_type):
    # the constant [meta] [shape] [som] [eom] token tensors for a modality type + shape
    # string, LRU-cached per model + device (built once, not on every call)

    def build():
        with cached_tensor_context():
            tensor_ = partial(tensor, device = device)
            mod = model.get_modality_info_by_slot(modality_type)
            return (
                tensor_([model.meta_id]),
                model.char_tokenizer(shape_str, device = device),
                tensor_([mod.som_id]),
                tensor_([mod.eom_id])
            )

    return cached_value(model, '_modality_meta_cache', (device_key(device), shape_str, modality_type), build)

def _get_cached_meta_ints(model, axial_shape: tuple[int, ...], modality_type: int) -> tuple[array.array, int]:
    # plain int64 prefix array [meta_id, *shape_tokens, som_id] and scalar eom_id -
    # device-independent so compiled plan layouts can be built purely on CPU without GPU tensors

    char_tok = getattr(model, 'char_tokenizer', None)
    is_default_char_tok = isinstance(char_tok, partial) and getattr(char_tok.func, '__name__', None) == 'char_tokenize'

    def build():
        mod = model.get_modality_info_by_slot(modality_type)
        shape_str = join([*map(str, axial_shape)], ',')
        if is_default_char_tok:
            offset = char_tok.keywords.get('offset', model.meta_id + 1)
            shape_ids = tuple(ord(c) + offset for c in shape_str)
        else:
            shape_ids = tuple(char_tok(shape_str, device = torch.device('cpu')).tolist())
        prefix = array.array('q', (model.meta_id, *shape_ids, mod.som_id))
        return prefix, int(mod.eom_id)

    key = ('ints', axial_shape, modality_type) if is_default_char_tok else ('ints', id(char_tok), axial_shape, modality_type)
    return cached_value(model, '_modality_meta_cache', key, build)

def build_loss_weights(weight_chunks, batch, max_len, device) -> Tensor | None:
    # per-sample chunks over the text buffer -> padded per-token loss weight grid, or None when all default

    if not any(weight_chunks):
        return None

    all_cpu = all(
        not is_tensor(weight) or weight.is_cpu
        for chunks in weight_chunks
        for _, _, weight in chunks
    )
    target_device = torch.device('cpu') if all_cpu else device

    weights = torch.ones((batch, max_len), device = target_device)

    for batch_index, chunks in enumerate(weight_chunks):
        for start, end, weight in chunks:
            if end <= start:
                continue

            if is_tensor(weight):
                weights[batch_index, start:end] = weight.to(device = target_device, dtype = torch.float)
            else:
                weights[batch_index, start:end] = weight

    return weights.to(device) if target_device != device else weights

def build_excluded_spans(excluded_spans, device, dtype = torch.long) -> Tensor | None:
    # per-sample spans over the text buffer -> padded (start, end) coordinate tensor, or None when there are none

    if not any(excluded_spans):
        return None

    max_spans = max(len(spans) for spans in excluded_spans)
    # left pad rows of zero spans - a (0, 0) span never matches any position

    padded = [
        ((0, 0),) * (max_spans - len(spans)) + tuple(spans)
        for spans in excluded_spans
    ]
    return tensor(padded, device = device, dtype = dtype)

# block-causal stream sentinels for `noisy_block_id` (non-negative ints index valid noisy blocks in Z)

BC_CLEAN_BLOCK = -1
BC_PAD_BLOCK = -2

def excluded_spans_to_mask(
    excluded_spans: Tensor | None,
    seq_len: int,
    noisy_len: int,
    seq: Tensor | None = None
) -> Tensor | None:
    if not exists(excluded_spans):
        return None

    starts, ends = excluded_spans.unbind(dim = -1)
    clean_seq = seq[:seq_len] if exists(seq) else torch.arange(seq_len, device = excluded_spans.device)
    is_ex = ((clean_seq >= starts.unsqueeze(-1)) & (clean_seq < ends.unsqueeze(-1))).any(dim = 1)
    return F.pad(is_ex, (0, noisy_len), value = False) if noisy_len > 0 else is_ex

def _apply_excluded_mask(
    mask: Tensor,
    excluded_spans: Tensor | None,
    seq_len: int,
    noisy_len: int,
    seq: Tensor,
    eye: Tensor | None = None
) -> Tensor:
    is_ex = excluded_spans_to_mask(excluded_spans, seq_len, noisy_len, seq = seq)
    if not exists(is_ex):
        return mask

    # excluded queries keep self-diagonal so softmax never sees an all-False row

    eye = default(eye, seq.view(1, -1, 1) == seq.view(1, 1, -1))
    ex_q = rearrange(is_ex, 'b i -> b i 1')
    ex_k = rearrange(is_ex, 'b j -> b 1 j')
    return (mask & ~(ex_q | ex_k)) | (ex_q & eye)

def build_block_causal_dense_mask(
    clean_row_end: Int['b total'],
    noisy_block_id: Int['b total'],
    seq_len: int,
    noisy_len: int,
    model,
    excluded_spans: Tensor | None = None
) -> Tensor:
    # dual-stream [C || Z] attention mask:
    #   C -> C: causal text + bidirectional within each clean modality
    #   C -> Z: blocked; Z_k -> C: strictly preceding clean context (< s_k)
    #   Z_k -> Z_j: block-diagonal (within block k); padded noisy queries attend only to self

    total_len = seq_len + noisy_len
    device = clean_row_end.device

    if total_len == 0:
        return torch.empty((clean_row_end.shape[0], 0, 0), device = device, dtype = torch.bool)

    seq = _get_arange(model, device, total_len)
    clean_attend = seq.view(1, 1, -1) < clean_row_end.unsqueeze(-1)

    q_blk = noisy_block_id.unsqueeze(-1)
    kv_blk = noisy_block_id.unsqueeze(-2)
    noisy_attend = (q_blk >= 0) & (q_blk == kv_blk)

    eye = seq.view(1, -1, 1) == seq.view(1, 1, -1)
    pad_self = (q_blk == BC_PAD_BLOCK) & eye

    mask = clean_attend | noisy_attend | pad_self
    return _apply_excluded_mask(mask, excluded_spans, seq_len, noisy_len, seq, eye = eye)

def build_block_causal_naive_meta(
    seq_len: int,
    noisy_len: int,
    modality_positions: Tensor,
    noisy_blocks: list[list[tuple[int, int, int, int]]],
    times: Float['b m'],
    naive_dual_meta: dict[tuple[int, int], DualTokenMeta] | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    # per-token metadata for the naive dual-stream [C || Z] path

    batch, device = times.shape[0], times.device
    total_len = seq_len + noisy_len

    noisy_times_cond = torch.zeros((batch, noisy_len), device = device, dtype = times.dtype)
    noisy_is_valid = torch.zeros((batch, noisy_len), device = device, dtype = torch.bool)
    noisy_is_align = torch.zeros((batch, noisy_len), device = device, dtype = torch.bool) if exists(naive_dual_meta) else None
    noisy_is_masked = torch.zeros((batch, noisy_len), device = device, dtype = torch.bool) if exists(naive_dual_meta) else None
    clean_row_end = torch.zeros((batch, total_len), device = device, dtype = torch.long)
    noisy_block_id = torch.full((batch, total_len), BC_PAD_BLOCK, device = device, dtype = torch.long)

    if seq_len > 0:
        clean_row_end[:, :seq_len] = torch.arange(1, seq_len + 1, device = device)
        noisy_block_id[:, :seq_len] = BC_CLEAN_BLOCK

        mod_pos_cpu = modality_positions.detach().cpu().tolist()
        for b_idx in range(batch):
            for _, off, ln in mod_pos_cpu[b_idx]:
                if ln > 0 and off < seq_len:
                    e = min(off + ln, seq_len)
                    clean_row_end[b_idx, off:e] = e

    for b_idx, blocks in enumerate(noisy_blocks):
        for blk_idx, (clean_off, z_off, ln, m_i) in enumerate(blocks):
            clean_row_end[b_idx, seq_len + z_off : seq_len + z_off + ln] = clean_off
            noisy_block_id[b_idx, seq_len + z_off : seq_len + z_off + ln] = blk_idx
            noisy_is_valid[b_idx, z_off : z_off + ln] = True
            meta = naive_dual_meta.get((b_idx, m_i)) if exists(naive_dual_meta) else None
            if exists(meta):
                noisy_times_cond[b_idx, z_off : z_off + ln] = meta.times
                if exists(meta.align):
                    noisy_is_align[b_idx, z_off : z_off + ln] = meta.align
                tok_m = default(meta.masked, meta.align)
                if exists(tok_m):
                    noisy_is_masked[b_idx, z_off : z_off + ln] = tok_m
            else:
                noisy_times_cond[b_idx, z_off : z_off + ln] = times[b_idx, m_i]

    return clean_row_end, noisy_block_id, noisy_times_cond, noisy_is_valid, noisy_is_align, noisy_is_masked

def resolve_omitted_last_clean_coords(
    modalities: list[ModalitySample],
    *,
    chunk_plan = None
) -> set[tuple[int, int]] | None:
    # identify (batch_index, modality_index) for samples whose final item is a diffused continuous modality
    # with nothing following it (no trailing text, discrete, or learned tokens)

    omitted: set[tuple[int, int]] = set()

    for batch_index, sample in enumerate(modalities):
        if len(sample) == 0:
            continue

        if exists(chunk_plan):
            if chunk_plan.p_chunks[batch_index]:
                continue
            user_chunk_ids = chunk_plan.c_user_chunk_ids[batch_index]
            if not user_chunk_ids or chunk_plan.chunk_metas[batch_index][user_chunk_ids[-1]].kind != 'continuous':
                continue

        last_parsed = parse_modality_item(sample[-1])
        if last_parsed.kind != 'modality':
            continue

        weight, not_attended = normalize_item_spec(last_parsed.loss_weight)
        if is_withheld(weight, not_attended):
            continue

        num_modalities_in_sample = sum(1 for item in sample if parse_modality_item(item).kind == 'modality')
        omitted.add((batch_index, num_modalities_in_sample - 1))

    return omitted or None

def process_modality_batch_naive(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool,
    block_causal: bool = False,
    context_times: Float['b m'] | None = None,
    dual_ctx: DualTimestepContext | None = None,
    xm_candidates: int = 1,
    omit_clean_coords: set[tuple[int, int]] | None = None
) -> ProcessedModalityBatch:

    # reference implementation, mirroring the original per-instance loop in `Transfusion.forward`

    device = model.device
    dim = model.dim
    model_dtype = model.zero.dtype
    use_bc = block_causal and return_loss
    xm_k = xm_candidates if use_bc else 1

    tensor_ = partial(tensor, device = device)

    modality_positions = []
    modality_tokens = []
    modality_pos_emb = []
    weight_chunks = []
    excluded_spans = []

    noisy_tokens_list = []
    noisy_pos_emb_list = []
    noisy_blocks_list = []
    sample_item_spans = []
    sample_total_lens = []
    naive_dual_meta: dict[tuple[int, int], DualTokenMeta] = {}
    vc_xm_record_idxs: dict[int, list[int]] = defaultdict(list)
    has_any_noisy = False
    omitted_clean_tokens = 0

    text = []

    flows = defaultdict(list)

    get_pred_flows: GetPredFlows = defaultdict(list)

    get_recon_losses = defaultdict(list)

    flow_weights = defaultdict(list)

    to_flows = defaultdict(list)

    pos_emb_max_axial_dims: dict[int, list[Tensor]] = defaultdict(list)

    for batch_index, batch_modalities in enumerate(modalities):

        modality_index = 0
        batch_modality_positions = []
        batch_modality_tokens = []
        batch_modality_pos_emb = []
        batch_weight_chunks = []
        batch_excluded_spans = []

        batch_noisy_tokens = []
        batch_noisy_pos_emb = []
        batch_noisy_blocks = []
        batch_item_spans = []
        noisy_offset = 0

        batch_text = []

        offset = 0

        for modality in batch_modalities:
            parsed = parse_modality_item(modality)
            weight, not_attended = normalize_item_spec(parsed.loss_weight)
            modality_tensor = parsed.tensor

            # handle text

            if parsed.kind == 'text':
                assert modality_tensor.ndim == 1 and is_int_tensor(modality_tensor)
                text_length = modality_tensor.shape[0]

                if is_tensor(weight):
                    assert weight.numel() == text_length, f'per-token loss weights must match the number of text tokens ({text_length}), received {weight.numel()}'

                batch_text.append(modality_tensor)
                zeros = torch.zeros(text_length, dim, device = device, dtype = model_dtype)

                batch_modality_tokens.append(zeros)

                if not_attended or is_tensor(weight) or weight != 1.0:
                    batch_weight_chunks.append((offset, offset + text_length, 0. if not_attended else weight))

                if not_attended:
                    batch_excluded_spans.append((offset, offset + text_length))

                batch_item_spans.append(('text', len(batch_item_spans), offset, offset, offset + text_length, text_length))
                offset += text_length

                if need_axial_pos_emb:
                    batch_modality_pos_emb.append(zeros)

                continue

            if isinstance(parsed.modality_type, str):
                raise AssertionError(f'unknown modality {parsed.modality_type!r} - register named modalities via `modalities`')

            # otherwise handle a modality
            # each modality instance gets its own time column, indexed by its position in the sample

            modality_type = parsed.modality_type

            validate_modality(modality_tensor, modality_type, model)

            mod = model.get_modality_info_by_slot(modality_type)

            curr_modality_index = modality_index
            modality_time = times[batch_index, curr_modality_index]
            modality_index += 1

            participates_in_loss = not is_withheld(weight, not_attended)
            clean_latent = modality_tensor
            enc_axial = clean_latent.shape[1:] if mod.channel_first_latent else clean_latent.shape[:-1]
            enc_length = math.prod(enc_axial)

            if is_tensor(weight):
                assert weight.numel() == enc_length, f'per-token loss weights must match the number of modality tokens ({enc_length}), received {weight.numel()}'

            # noise

            noised_modality = nm = None
            has_noisy_bc = use_bc and participates_in_loss and enc_length > 0
            is_xm_block = has_noisy_bc and xm_k > 1

            if return_loss and (not use_bc or has_noisy_bc):
                withheld_mask = torch.ones(1, device = device, dtype = torch.bool) if (not participates_in_loss and exists(dual_ctx)) else None

                if is_xm_block:
                    latent_in = repeat(clean_latent, '... -> k ...', k = xm_k)
                    t_scale_in = append_dims(modality_time.reshape(1).expand(xm_k), clean_latent.ndim)
                else:
                    latent_in, t_scale_in = clean_latent, modality_time

                nm = noise_modality(
                    latent_in, modality_time.reshape(1), t_scale_in, enc_length,
                    modality_type, mod, dual_ctx,
                    channel_first = mod.channel_first_latent,
                    batched = is_xm_block,
                    withheld_mask = withheld_mask,
                    xm_candidates = xm_k if is_xm_block else 1,
                    xm_antithetic_noise = model.xm_antithetic_noise if is_xm_block else False
                )

                if is_xm_block and is_student_dual(dual_ctx):
                    vc_xm_record_idxs[modality_type].append(len(dual_ctx.noise_records) - 1)

                noised_modality = nm.noised

                if not use_bc:
                    modality_tensor = noised_modality

                # items with a zero (or absent) loss weight - attended to, but no loss

                if participates_in_loss:
                    weight_dev = weight.to(device = device, dtype = torch.float) if is_tensor(weight) else weight
                    flow_weights[modality_type].append(weight_dev)

                    cand_targets = (
                        zip(nm.flow, noised_modality, nm.t_scale)
                        if is_xm_block else ((nm.flow, noised_modality, nm.t_scale),)
                    )
                    for flow_c, noised_c, t_scale_c in cand_targets:
                        flows[modality_type].append(flow_c)
                        get_recon_losses[modality_type].append(get_recon_loss(noised_c, t_scale_c, clean_latent, weight_dev, mod.channel_first_latent))
                        if model.model_output_clean:
                            to_flows[modality_type].append(partial(clean_to_flow, noised = noised_c, times = t_scale_c, eps = model.eps))

            # go through maybe encoder (clean/context stream in block_causal, noised stream otherwise)

            is_omitted_clean = has_noisy_bc and exists(omit_clean_coords) and (batch_index, curr_modality_index) in omit_clean_coords
            pred_projs = None

            if is_omitted_clean:
                pred_projs = (
                    mod.latent_to_model(noised_modality.to(clean_latent.dtype))
                    if is_xm_block else (add_temp_batch_dim(mod.latent_to_model)(noised_modality.to(clean_latent.dtype)),)
                )
                modality_shape_tuple = pred_projs[0].shape[:-1]
                modality_length = math.prod(modality_shape_tuple)
                clean_length = 0
                unpack_modality_shape = None
            else:
                if use_bc and exists(context_times):
                    ctx_t = context_times[batch_index, curr_modality_index]
                    ctx_noise = replay_or_run(
                        dual_ctx, 'ctx_noise',
                        lambda: sample_modality_noise_like(mod.noise_dist, clean_latent, channel_first = mod.channel_first_latent, batched = False)
                    )
                    modality_tensor = _lerp(ctx_noise, clean_latent, ctx_t)

                modality_tensor = add_temp_batch_dim(mod.latent_to_model)(modality_tensor.to(clean_latent.dtype))
                modality_shape_tuple = modality_tensor.shape[:-1]
                modality_length = clean_length = math.prod(modality_shape_tuple)
                modality_tensor, unpack_modality_shape = pack_with_inverse(modality_tensor, '* d')

            if exists(nm) and exists(nm.dual):
                is_dual_active = exists(dual_ctx) and dual_ctx.is_active(modality_type)
                proj_dual = reconcile_projected_dual(nm, (xm_k if is_xm_block else 1) * modality_length, is_dual_active)
                naive_dual_meta[(batch_index, curr_modality_index)] = proj_dual.slice(modality_length) if is_xm_block else proj_dual

            text_tensor = torch.full((clean_length,), model.ignore_index, device = device) # text is all ignore_index here, so text labels are not learned on

            # only add modality meta information when not returning embedding, which only occurs when sampling modality

            succeed_modality_tokens = precede_modality_tokens = 0

            if not return_embed:
                som_id, eom_id = mod.som_id, mod.eom_id
                modality_shape_str = join([*map(str, enc_axial)], ',')
                modality_meta_info = model.char_tokenizer(modality_shape_str, device = device)

                precede_modality_tokens = len(modality_meta_info) + 2
                prefix = (tensor_([model.meta_id]), modality_meta_info, tensor_([som_id]))

                if is_omitted_clean:
                    text_tensor = cat(prefix)
                else:
                    succeed_modality_tokens = 1
                    text_tensor = cat((*prefix, text_tensor, tensor_([eom_id])))

            clean_scatter_offset = offset + precede_modality_tokens
            batch_modality_positions.append((modality_type, clean_scatter_offset, clean_length)) # offset + preceding meta tag length (which includes the modality start token)

            if has_noisy_bc and modality_length > 0:
                has_any_noisy = True
                if is_omitted_clean:
                    omitted_clean_tokens += modality_length
                noisy_pe = (
                    (modality_type, modality_shape_tuple, (0, 0)) if (exists(mod.pos_emb_mlp) and len(modality_shape_tuple) > 0)
                    else torch.zeros(modality_length, dim, device = device, dtype = model_dtype)
                ) if need_axial_pos_emb else None

                if not exists(pred_projs):
                    pred_projs = (
                        mod.latent_to_model(noised_modality.to(clean_latent.dtype))
                        if is_xm_block else (add_temp_batch_dim(mod.latent_to_model)(noised_modality.to(clean_latent.dtype)),)
                    )

                for pred_proj_c in pred_projs:
                    pred_proj_c, pred_unpack_c = pack_with_inverse(pred_proj_c, '* d')
                    batch_noisy_tokens.append(pred_proj_c)
                    batch_noisy_blocks.append((clean_scatter_offset, noisy_offset, modality_length, curr_modality_index))
                    get_pred_flows[modality_type].append(model_to_pred_flow(batch_index, noisy_offset, modality_length, pred_unpack_c))
                    noisy_offset += modality_length

                    if need_axial_pos_emb:
                        batch_noisy_pos_emb.append(noisy_pe)
            elif not is_omitted_clean and (not return_loss or participates_in_loss):
                inverse_fn = model_to_pred_flow(batch_index, clean_scatter_offset, modality_length, unpack_modality_shape)
                get_pred_flows[modality_type].append(inverse_fn)

            # the whole span (meta tokens included) is not attended and has no loss when excluded

            item_end = offset + clean_length + precede_modality_tokens + succeed_modality_tokens

            if not_attended:
                batch_excluded_spans.append((offset, item_end))

            if not is_tensor(weight) and weight != 1.0:
                batch_weight_chunks.append((offset, item_end, weight))

            batch_item_spans.append(('modality', curr_modality_index, offset, clean_scatter_offset, item_end, clean_length))
            offset = item_end

            if is_omitted_clean:
                batch_modality_tokens.append(torch.zeros(precede_modality_tokens, dim, device = device, dtype = model_dtype))
            else:
                batch_modality_tokens.append(pad_at_dim(modality_tensor, (precede_modality_tokens, succeed_modality_tokens), dim = -2))

            batch_text.append(text_tensor)

            # handle axial positional embedding

            if need_axial_pos_emb:
                if exists(mod.pos_emb_mlp) and len(modality_shape_tuple) > 0:
                    pos_emb_max_axial_dims[modality_type].append(tensor(modality_shape_tuple))
                    pos_emb = (
                        torch.zeros(text_tensor.shape[0], dim, device = device, dtype = model_dtype)
                        if is_omitted_clean else
                        (modality_type, modality_shape_tuple, (precede_modality_tokens, succeed_modality_tokens))
                    )
                else:
                    pos_emb = torch.zeros(text_tensor.shape[0], dim, device = device, dtype = model_dtype)

                batch_modality_pos_emb.append(pos_emb)

        text.append(cat(batch_text) if batch_text else torch.empty((0,), device = device, dtype = torch.long))

        if need_axial_pos_emb:
            modality_pos_emb.append(batch_modality_pos_emb if batch_modality_pos_emb else [torch.zeros(0, dim, device = device, dtype = model_dtype)])

        modality_tokens.append(cat(batch_modality_tokens) if batch_modality_tokens else torch.zeros(0, dim, device = device, dtype = model_dtype))
        modality_positions.append(batch_modality_positions)
        weight_chunks.append(batch_weight_chunks)
        excluded_spans.append(batch_excluded_spans)
        sample_item_spans.append(batch_item_spans)
        sample_total_lens.append(offset)

        if use_bc:
            noisy_tokens_list.append(cat(batch_noisy_tokens) if batch_noisy_tokens else torch.zeros(0, dim, device = device, dtype = model_dtype))
            noisy_blocks_list.append(batch_noisy_blocks)

            if need_axial_pos_emb:
                noisy_pos_emb_list.append(batch_noisy_pos_emb if batch_noisy_pos_emb else [torch.zeros(0, dim, device = device, dtype = model_dtype)])

    total_tokens = (sum([t.numel() for t in text]) + omitted_clean_tokens) if return_loss else None

    if text:
        text = pad_sequence(text, value = model.ignore_index)
        modality_tokens = pad_sequence(modality_tokens, dim = -2, value = 0.)
    else:
        text = torch.empty((0, 0), device = device, dtype = torch.long)
        modality_tokens = torch.zeros((0, 0, dim), device = device, dtype = model_dtype)

    loss_weights = build_loss_weights(weight_chunks, batch = len(modalities), max_len = text.shape[-1], device = device) if return_loss else None
    excluded = build_excluded_spans(excluded_spans, device)

    if not need_axial_pos_emb:
        modality_pos_emb = None

    noisy_tokens = pad_sequence(noisy_tokens_list, dim = -2, value = 0.) if has_any_noisy else None
    noisy_pos_emb = noisy_pos_emb_list if (has_any_noisy and need_axial_pos_emb) else None
    noisy_blocks = noisy_blocks_list if has_any_noisy else None

    return ProcessedModalityBatch(
        text = text,
        modality_tokens = modality_tokens,
        modality_positions = modality_positions,
        modality_pos_emb = modality_pos_emb,
        flows = flows,
        get_pred_flows = get_pred_flows,
        get_recon_losses = get_recon_losses,
        pos_emb_max_axial_dims = pos_emb_max_axial_dims,
        total_tokens = total_tokens,
        loss_weights = loss_weights,
        excluded = excluded,
        flow_weights = flow_weights,
        noisy_tokens = noisy_tokens,
        noisy_pos_emb = noisy_pos_emb,
        noisy_blocks = noisy_blocks,
        sample_item_spans = sample_item_spans,
        sample_total_lens = sample_total_lens,
        naive_dual_meta = naive_dual_meta if naive_dual_meta else None,
        to_flows = to_flows if (model.model_output_clean and return_loss) else None,
        vc_xm_record_idxs = vc_xm_record_idxs or None
    )

def latent_projection_is_linear(
    module,
    *,
    expected_rearrange: str | tuple[str, ...] = ('b d ... -> b ... d', 'b ... d -> b d ...')
) -> bool:
    # whether a `latent_to_model` / `model_to_latent` projection is elementwise (token-independent) over the
    # token axis. only such projections commute with concatenating instances along the token axis,
    # which the flat strategy relies on - conv / unet / patchifying Rearrange encoders mix tokens
    # across spatial dims, so flat must not be used for them

    if type(module) in _TOKEN_INDEPENDENT_MODULES:
        return True

    if type(module) is Rearrange:
        patterns = (expected_rearrange,) if isinstance(expected_rearrange, str) else expected_rearrange
        return module.pattern in patterns

    if type(module) is nn.Sequential:
        return all(latent_projection_is_linear(m, expected_rearrange = expected_rearrange) for m in module)

    return False

def evaluate_modality_pos_emb(
    modality_pos_emb,
    pos_emb_max_axial_dims,
    model,
    dim,
    device
):
    # lazily evaluate the modality positional embedding from the factorized positional embedding of maximum axial dims

    if not exists(modality_pos_emb):
        return None

    model_dtype = model.zero.dtype
    pos_emb_max_axial_dims = {mod_type: stack(sizes, dim = -1).amax(dim = -1) for mod_type, sizes in pos_emb_max_axial_dims.items()}
    factorized_pos_emb = {
        mod_type: model.get_modality_info_by_slot(mod_type).pos_emb_mlp(max_size, return_factorized = True)
        for mod_type, max_size in pos_emb_max_axial_dims.items()
    }

    evaluated_pos_emb = []

    for batch_modality_pos_emb in modality_pos_emb:
        evaluated_batch_pos_emb = []

        for maybe_pos_emb_config in batch_modality_pos_emb:

            if is_tensor(maybe_pos_emb_config):
                evaluated_batch_pos_emb.append(maybe_pos_emb_config)
                continue

            mod_type, mod_size, padding = maybe_pos_emb_config

            mod_info = model.get_modality_info_by_slot(mod_type)
            mod_factorized_pos_emb = factorized_pos_emb[mod_type]

            mod_pos_emb = mod_info.pos_emb_mlp.combine_factorized(mod_factorized_pos_emb, mod_size, flatten = True)
            mod_pos_emb = pad_at_dim(mod_pos_emb, padding, dim = -2) # handle padding for preceding and succeeding meta tokens

            evaluated_batch_pos_emb.append(mod_pos_emb)

        evaluated_pos_emb.append(cat(evaluated_batch_pos_emb, dim = -2) if evaluated_batch_pos_emb else torch.zeros(0, dim, device = device, dtype = model_dtype))

    return pad_sequence(evaluated_pos_emb, dim = -2, value = 0.) if evaluated_pos_emb else torch.zeros((0, 0, dim), device = device, dtype = model_dtype)

# processing strategy registry (all non-naive modes run through the compiled forward engine)

PROCESSING_STRATEGIES = ('naive', 'grouped', 'flat', 'hybrid', 'auto')
DEFAULT_PROCESSING_STRATEGY = 'auto'

def validate_processing_strategy(name: str) -> str:
    assert name in PROCESSING_STRATEGIES, f'unknown modality processing strategy `{name}`, available: {list(PROCESSING_STRATEGIES)}'
    return name

def assert_strategies_equivalent(
    model,
    modalities,
    times,
    need_axial_pos_emb,
    return_loss,
    return_embed,
    strategy_names: list[str] | tuple[str, ...] | None = None,
    block_causal: bool = False
):
    # verify every live compiled strategy matches the `naive` reference (deterministic noise via mocked `torch.randn_like`)

    from unittest import mock

    strategy_names = list(default(strategy_names, PROCESSING_STRATEGIES))
    for name in strategy_names:
        validate_processing_strategy(name)

    device = model.device
    dim = model.dim
    batch = len(modalities)
    use_bc = block_causal and return_loss

    with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
        ref = process_modality_batch_naive(
            modalities, times, model,
            need_axial_pos_emb = need_axial_pos_emb,
            return_loss = return_loss,
            return_embed = return_embed,
            block_causal = use_bc
        )

        # assemble reference tokens matching Transfusion.forward's naive path
        ref_text = ref.text
        ref_mod_toks = ref.modality_tokens
        ref_pos_emb = evaluate_modality_pos_emb(ref.modality_pos_emb, ref.pos_emb_max_axial_dims, model, dim, device) if need_axial_pos_emb else None
        ref_noisy_pos = evaluate_modality_pos_emb(ref.noisy_pos_emb, ref.pos_emb_max_axial_dims, model, dim, device) if (need_axial_pos_emb and exists(ref.noisy_pos_emb)) else None

        if return_loss:
            ref_mod_toks = ref_mod_toks[:, :-1]
            if exists(ref_pos_emb):
                ref_pos_emb = ref_pos_emb[:, :-1]
            ref_text_in, ref_text_labels = ref_text[:, :-1], ref_text[:, 1:]
            ref_text_weights = ref.loss_weights[:, 1:] if exists(ref.loss_weights) else None
        else:
            ref_text_in, ref_text_labels, ref_text_weights = ref_text, None, None

        clean_seq_len = ref_text_in.shape[1]
        clean_is_mod = torch.zeros((batch, clean_seq_len), device = device, dtype = torch.bool)
        for b_i, row in enumerate(ref.modality_positions):
            for _, off, ln in row:
                if ln > 0 and off < clean_seq_len:
                    clean_is_mod[b_i, off : min(off + ln, clean_seq_len)] = True

        if exists(ref_pos_emb):
            ref_mod_toks = ref_mod_toks + ref_pos_emb
        ref_text_emb = model.text_embed(model.mask_padding_tokens(ref_text_in))
        ref_tokens = torch.where(clean_is_mod.unsqueeze(-1), ref_mod_toks, ref_text_emb)

        ref_noisy_len = 0
        if use_bc and exists(ref.noisy_tokens) and ref.noisy_tokens.shape[1] > 0:
            ref_noisy = ref.noisy_tokens + ref_noisy_pos if exists(ref_noisy_pos) else ref.noisy_tokens
            ref_noisy_len = ref_noisy.shape[1]
            ref_tokens = cat((ref_tokens, ref_noisy), dim = 1)

        compiled_names = [n for n in strategy_names if n != 'naive']
        preps = {
            name: run_compiled_forward_prep(
                modalities, times, None, model, device,
                strategy = name,
                prepend_sos_eos = False,
                return_loss = return_loss,
                return_embed = return_embed,
                need_axial_pos_emb = need_axial_pos_emb,
                run_encoders = False,
                prob_uncond = 0.,
                need_velocity_matching = False,
                velocity_consistency_delta_time = 1e-3,
                block_causal = use_bc
            )
            for name in compiled_names
        }

    # shared random transformer output for checking closures & losses across strategies
    embed = torch.randn((batch, clean_seq_len, dim), device = device)
    flow_embed = torch.randn((batch, ref_noisy_len, dim), device = device) if (use_bc and ref_noisy_len > 0) else embed

    if return_loss:
        ref_labels = ref_text_labels.masked_fill(clean_is_mod, model.ignore_index)
        ref_labels = ref_labels.masked_fill(ref_labels == model.null_text_id, model.ignore_index)
        ref_ce = F.cross_entropy(
            model.to_text_logits(embed).reshape(-1, model.to_text_logits.out_features),
            ref_labels.reshape(-1),
            ignore_index = model.ignore_index,
            reduction = 'none'
        ).view_as(ref_labels)
        ref_text_loss = ((ref_ce * ref_text_weights).sum() if exists(ref_text_weights) else ref_ce.sum()) / ref.total_tokens

        ref_pred_flows = []
        ref_flow_losses = []
        ref_recon_losses = []
        for m_id in range(model.num_modalities):
            mod = model.get_modality_info_by_slot(m_id)
            m_to_flows = ref.to_flows[m_id] if exists(ref.to_flows) else ()
            pfs, rls = [], []
            for idx, (get_pf, get_rl) in enumerate(zip(ref.get_pred_flows[m_id], ref.get_recon_losses[m_id])):
                pf = add_temp_batch_dim(mod.model_to_latent)(get_pf(flow_embed))
                if m_to_flows:
                    pf = m_to_flows[idx](pf)
                pfs.append(pf)
                if model.has_recon_loss:
                    rls.append(get_rl(pf))
            ref_pred_flows.append(pfs)
            ref_recon_losses.append(rls)
            if pfs:
                fl_sum = sum(
                    _weighted_mse_sum(
                        pf.unsqueeze(0), target.unsqueeze(0), [w],
                        [target.numel() // target.shape[0 if mod.channel_first_latent else -1]],
                        mod.channel_first_latent, device, stacked = True
                    )
                    for pf, target, w in zip(pfs, ref.flows[m_id], ref.flow_weights[m_id])
                )
                ref_flow_losses.append(fl_sum / ref.total_tokens)

    for name, prep in preps.items():
        plan = prep.plan
        assert torch.equal(prep.text_buf, ref.text), f'{name}: text mismatch'
        assert torch.allclose(prep.tokens, ref_tokens, atol = 1e-5), f'{name}: assembled tokens mismatch'
        assert [list(r) for r in plan.modality_positions] == ref.modality_positions, f'{name}: positions mismatch'
        if return_loss:
            assert plan.total_tokens == ref.total_tokens, f'{name}: total tokens mismatch'

        assert exists(prep.excluded_spans) == exists(ref.excluded), f'{name}: excluded presence mismatch'
        if exists(ref.excluded):
            assert torch.equal(prep.excluded_spans, ref.excluded), f'{name}: excluded mismatch'

        if return_embed:
            cand_closures = plan.pred_flow_closures(prep, model)
            for m_id, ref_fns in ref.get_pred_flows.items():
                assert m_id in cand_closures, f'{name}: missing modality type {m_id} in pred flows'
                for ref_fn, cand_fn in zip(ref_fns, cand_closures[m_id]):
                    assert torch.allclose(ref_fn(embed), cand_fn(embed), atol = 1e-5), f'{name}: pred flow closures mismatch'

        if return_loss:
            cand_text_loss = plan.text_loss(embed, prep, model)
            assert torch.allclose(cand_text_loss, ref_text_loss, atol = 1e-5), f'{name}: text_loss mismatch ({cand_text_loss.item()} vs {ref_text_loss.item()})'

            cand_flow_losses, cand_pred_flows, cand_recon_losses, _ = plan.flow_losses(
                flow_embed, prep, model, need_pred_flows = True, has_recon_loss = model.has_recon_loss
            )
            assert len(cand_flow_losses) == len(ref_flow_losses), f'{name}: flow_losses count mismatch'
            for c_fl, r_fl in zip(cand_flow_losses, ref_flow_losses):
                assert torch.allclose(c_fl, r_fl, atol = 1e-5), f'{name}: flow_loss mismatch'

            for m_id in range(model.num_modalities):
                assert len(cand_pred_flows[m_id]) == len(ref_pred_flows[m_id]), f'{name}: pred_flows count mismatch for modality {m_id}'
                for c_pf, r_pf in zip(cand_pred_flows[m_id], ref_pred_flows[m_id]):
                    assert torch.allclose(c_pf, r_pf, atol = 1e-5), f'{name}: pred_flow mismatch'
                if model.has_recon_loss:
                    for c_rl, r_rl in zip(cand_recon_losses[m_id], ref_recon_losses[m_id]):
                        assert torch.allclose(c_rl, r_rl, atol = 1e-5), f'{name}: recon_loss mismatch'

    return {'naive': ref, **preps}

# compiled forward plan - lru-cached auto-layout engine for `Transfusion.forward`

class BatchScan(NamedTuple):
    signature: tuple[tuple, ...]
    user_text: list[Tensor]
    mod_tensors: list[Tensor]
    num_modalities: list[int]
    custom_specs: list[tuple[int, int, str, int, ItemLossWeight, bool, bool]] | None # (batch_idx, item_idx, kind, global_idx, weight, not_attended, withheld)
    withheld_mod_coords: list[tuple[int, int]] | None = None # (batch_idx, mod_in_sample) for context-only / zero-weight modalities

def scan_raw_batch(modalities: list[ModalitySample]) -> BatchScan:
    # single pure-python pass over raw samples - zero tensor allocations, no input mutation

    sig_samples = []
    user_text: list[Tensor] = []
    mod_tensors: list[Tensor] = []
    num_modalities: list[int] = []
    custom_specs = None
    withheld_mod_coords = None

    for b, sample in enumerate(modalities):
        sample_sig = []
        num_mod = 0

        for item_idx, item in enumerate(sample):
            # bare text or implicit type-0 modality tensor

            if type(item) is Tensor:
                if item.dtype in _INT_DTYPES:
                    assert item.ndim <= 1, f'text tensor must be 0D or 1D, received shape {tuple(item.shape)}'
                    sample_sig.append(-1 if item.ndim == 0 else item.shape[0])
                    user_text.append(item)
                else:
                    assert item.is_floating_point(), (
                        f'bare tensor must be int32/int64 (text) or floating-point (continuous modality 0), '
                        f'received dtype {item.dtype}; pass an explicit `(modality_key, tensor)` tuple otherwise'
                    )
                    sample_sig.append((0, item.shape))
                    mod_tensors.append(item)
                    num_mod += 1
                continue

            # standard (modality_type, tensor) tuple or default-weight ModalityItem

            if type(item) is tuple and len(item) == 2 and type(item[0]) is int and item[0] >= 0 and is_tensor(item[1]):
                mtype, t = item
                sample_sig.append((mtype, t.shape))
                mod_tensors.append(t)
                num_mod += 1
                continue

            if type(item) is ModalityItem and (not exists(item.loss_weight) or item.loss_weight is True) and type(item.modality_type) is int and is_tensor(item.tensor):
                sample_sig.append((item.modality_type, item.tensor.shape))
                mod_tensors.append(item.tensor)
                num_mod += 1
                continue

            # general path: ModalityItem or trailing loss-weight / exclusion spec

            parsed = parse_modality_item(item)
            weight, not_attended = normalize_item_spec(parsed.loss_weight)
            is_custom = not_attended or is_tensor(weight) or weight != 1.0
            withheld = False

            if parsed.kind == 'text':
                chunk = parsed.tensor
                assert chunk.ndim == 1 and is_int_tensor(chunk)
                g_idx = len(user_text)
                user_text.append(chunk)
                sample_sig.append(chunk.shape[0])
                spec_kind = 'text'
            elif isinstance(parsed.modality_type, str):
                raise AssertionError(f'unknown modality {parsed.modality_type!r} - register named modalities via `modalities`')
            else:
                g_idx = len(mod_tensors)
                mod_tensors.append(parsed.tensor)
                sample_sig.append((parsed.modality_type, parsed.tensor.shape))
                withheld = is_withheld(weight, not_attended)
                if withheld:
                    withheld_mod_coords = default(withheld_mod_coords, [])
                    withheld_mod_coords.append((b, num_mod))
                num_mod += 1
                spec_kind = 'modality'

            if is_custom:
                custom_specs = default(custom_specs, [])
                custom_specs.append((b, item_idx, spec_kind, g_idx, weight, not_attended, withheld))

        sig_samples.append(tuple(sample_sig))
        num_modalities.append(num_mod)

    return BatchScan(
        signature = tuple(sig_samples),
        user_text = user_text,
        mod_tensors = mod_tensors,
        num_modalities = num_modalities,
        custom_specs = custom_specs,
        withheld_mod_coords = withheld_mod_coords
    )

# small layout & projection helpers

def _flatten_latent(t: Tensor, channel_first: bool) -> Tensor:
    return t.reshape(t.shape[0], -1) if channel_first else t.reshape(-1, t.shape[-1])

def _flat_slice(t: Tensor, start: int, end: int, channel_first: bool) -> Tensor:
    return t[:, start:end] if channel_first else t[start:end]

def _flat_span_array(batch_indices, offsets, lengths, seq_len: int) -> array.array:
    spans = [
        (b * seq_len + off, min(off + ln, seq_len) - off)
        for b, off, ln in zip(batch_indices, offsets, lengths)
        if min(off + ln, seq_len) > off
    ]
    total = max((s + ln for s, ln in spans), default = 0)
    return _spans_to_index_array(spans, total)

def _pack_token_weights(weights, lengths, device) -> Tensor:
    all_cpu = all(not is_tensor(w) or w.is_cpu for w in weights)
    build_dev = torch.device('cpu') if all_cpu else device

    w = cat([
        w.to(device = build_dev, dtype = torch.float).reshape(-1)
        if is_tensor(w) else torch.full((ln,), w, device = build_dev, dtype = torch.float)
        for w, ln in zip(weights, lengths)
    ])

    return _to_device(w, device)

def _weighted_mse_sum(pred: Tensor, target: Tensor, weights, lengths, channel_first: bool, device, stacked: bool) -> Tensor:
    diff = pred - target
    n = pred.shape[0] if stacked else 1

    if stacked and not any(is_tensor(w) for w in weights):
        w = tensor(weights, device = device, dtype = torch.float)
        return ((diff.reshape(n, -1) ** 2).sum(dim = 1, dtype = torch.float) * w).sum()

    w = _pack_token_weights(weights, lengths, device)
    c = pred.shape[1 if (stacked and channel_first) else (0 if channel_first else -1)]

    if channel_first:
        return ((diff.reshape(n, c, -1) ** 2) * w.view(n, 1, -1)).sum()

    return ((diff.reshape(n, -1, c) ** 2) * w.view(n, -1, 1)).sum()

def _xm_block_losses_stacked(
    pred_flow: Tensor,
    target_flow: Tensor,
    xm_k: int,
    has_non_unit: bool,
    weights,
    tok_count: int,
    channel_first: bool,
    device
) -> tuple[Tensor, Tensor]:
    n_part = pred_flow.shape[0] // xm_k
    sq = (pred_flow - target_flow.to(pred_flow.dtype)) ** 2

    if not has_non_unit:
        return sq.reshape(n_part, xm_k, -1).sum(dim = -1).min(dim = -1)

    if not any(is_tensor(w) for w in weights):
        w = rearrange(tensor(weights, device = device, dtype = torch.float), 'g -> g 1')
        return (sq.reshape(n_part, xm_k, -1).sum(dim = -1, dtype = torch.float) * w).min(dim = -1)

    w = rearrange(_pack_token_weights(weights, (tok_count,) * n_part, device), '(g t) -> g 1 t', g = n_part)
    flat_sq = rearrange(sq, '(g k) c ... -> g k c (...)' if channel_first else '(g k) ... c -> g k (...) c', k = xm_k)
    tok_sq = flat_sq.sum(dim = 2 if channel_first else -1, dtype = torch.float)
    return (tok_sq * w).sum(dim = -1).min(dim = -1)

def _xm_block_losses_flat(
    pred_flow: Tensor,
    target_flow: Tensor,
    xm_k: int,
    n_part: int,
    xm_flat: _XmFlatIndices,
    has_non_unit: bool,
    weights,
    lengths,
    channel_first: bool,
    device
) -> tuple[Tensor, Tensor]:
    diff = pred_flow - target_flow.to(pred_flow.dtype)
    tok_sq = (diff ** 2).sum(dim = 0 if channel_first else -1, dtype = torch.float if has_non_unit else None)

    if has_non_unit:
        tok_sq = tok_sq * _pack_token_weights(weights, lengths, device).index_select(0, xm_flat.src_idx)

    cand_mse = torch.zeros(n_part * xm_k, device = device, dtype = tok_sq.dtype)
    cand_mse.scatter_add_(0, xm_flat.cand_idx, tok_sq)
    return cand_mse.view(n_part, xm_k).min(dim = -1)

# axial positional embedding helpers

def _axial_factorized(pos_emb_mlp, max_size: tuple[int, ...], coord_seqs: tuple[Tensor, ...]) -> list[Tensor]:
    # evaluate `ContinuousAxialPositionalEmbedding.mlps` directly on pre-cached 1D coordinates

    if hasattr(pos_emb_mlp, 'mlps') and len(pos_emb_mlp.mlps) == len(coord_seqs):
        mlps = pos_emb_mlp.mlps
        first_layer = mlps[0][0] if isinstance(mlps[0], nn.Sequential) else None
        target_dtype = first_layer.weight.dtype if hasattr(first_layer, 'weight') else pos_emb_mlp.dtype

        return [
            mlp(seq.to(target_dtype))
            for mlp, seq in zip(mlps, coord_seqs)
        ]

    return pos_emb_mlp(tensor(max_size, dtype = torch.long), return_factorized = True)

def _combine_axial_grid(factorized: list[Tensor], axial_shape: tuple[int, ...]) -> Tensor:
    embed = factorized[0][:axial_shape[0]]

    for axis_emb, size in zip(factorized[1:], axial_shape[1:]):
        embed = embed.unsqueeze(-2) + axis_emb[:size]

    return embed.reshape(-1, embed.shape[-1])

def _flat_axial_indices_cpu(shapes: tuple[tuple[int, ...], ...], total_tokens: int) -> tuple[tuple[int, ...] | None, Tensor | tuple[Tensor, ...]]:
    # build vectorized CPU lookup indices for heterogeneous shapes in a flat group:
    # - when ndim >= 2 and bounding grid <= total_tokens, fuse into one flat grid index
    #   (replaces D separate gathers + D additions with one gather over the compact grid)
    # - otherwise return one 1D coordinate tensor per axis

    ndim = len(shapes[0])
    if total_tokens == 0:
        return None, tuple(torch.empty((0,), dtype = torch.long) for _ in range(ndim))

    max_dims = tuple(max(s[a] for s in shapes) for a in range(ndim))
    grid_size = math.prod(max_dims)
    use_grid = ndim >= 2 and grid_size > 0 and grid_size <= total_tokens

    strides = None
    if use_grid:
        strides = [1] * ndim
        for a in range(ndim - 2, -1, -1):
            strides[a] = strides[a + 1] * max_dims[a + 1]

    nim_ops = get_nim_fast_ops()
    if exists(nim_ops):
        shapes_flat = array.array('q', (d for s in shapes for d in s))
        if use_grid:
            out = torch.empty((total_tokens,), dtype = torch.int64)
            out_buf = tensor_buffer(out)
            if exists(out_buf):
                nim_ops.fill_flat_axial_grid(shapes_flat, array.array('q', strides), len(shapes), ndim, out_buf)
                return max_dims, out
        else:
            out = torch.empty((ndim, total_tokens), dtype = torch.int64)
            out_buf = tensor_buffer(out)
            if exists(out_buf):
                nim_ops.fill_flat_axial_coords(shapes_flat, len(shapes), ndim, out_buf, total_tokens)
                return None, out.unbind(0)

    if use_grid:
        axis_ranges = [torch.arange(d, dtype = torch.long) * strides[a] for a, d in enumerate(max_dims)]
        parts = []
        for shape in shapes:
            if math.prod(shape) == 0:
                continue
            grid = axis_ranges[0][:shape[0]]
            for a in range(1, ndim):
                grid = grid.unsqueeze(-1) + axis_ranges[a][:shape[a]]
            parts.append(grid.reshape(-1))

        return max_dims, (parts[0] if len(parts) == 1 else cat(parts, dim = 0))

    axis_ranges = [torch.arange(d, dtype = torch.long) for d in max_dims]
    per_axis: list[list[Tensor]] = [[] for _ in range(ndim)]

    for shape in shapes:
        total = math.prod(shape)
        if total == 0:
            continue
        stride = total

        for a, size in enumerate(shape):
            stride //= size
            r = axis_ranges[a][:size]
            if stride > 1:
                r = r.unsqueeze(1).expand(size, stride).reshape(-1)
            reps = total // (size * stride)
            if reps > 1:
                r = r.unsqueeze(0).expand(reps, -1).reshape(-1)
            per_axis[a].append(r)

    return None, tuple(parts[0] if len(parts) == 1 else cat(parts, dim = 0) for parts in per_axis)

# compiled plan components

def _cumulative_spans(lengths: tuple[int, ...]) -> tuple[tuple[tuple[int, int], ...], int]:
    offsets, cur = [], 0
    for ln in lengths:
        offsets.append((cur, cur + ln))
        cur += ln
    return tuple(offsets), cur

def _apply_coords_fill_(t: Tensor, coords: list[tuple[int, int]], value: float) -> None:
    batch, stride = t.shape
    n = len(coords)

    # fast path: every sample withholds the same contiguous column slice (zero H2D)

    if batch > 0 and n % batch == 0:
        k = n // batch
        c0 = coords[0][1]

        if k > 0 and 0 <= c0 and c0 + k <= stride and all(
            coords[b * k + j] == (b, c0 + j)
            for b in range(batch)
            for j in range(k)
        ):
            t[:, c0 : c0 + k] = value
            return

    flat = [r * stride + c for r, c in coords]
    sl = _constant_step_slice(flat)

    if exists(sl):
        t.view(-1)[sl] = value
    else:
        t.view(-1).index_fill_(0, tensor(flat, device = t.device, dtype = torch.long), value)

def apply_clean_context_times(
    times: Tensor,
    withheld_mod_coords: list[tuple[int, int]] | None
) -> Tensor:
    # context-only (zero-loss) modalities stay clean (t = 1.) under the default schedule, matching inference

    if not withheld_mod_coords or times.shape[-1] == 0:
        return times

    times = times.clone(memory_format = torch.contiguous_format)
    _apply_coords_fill_(times, withheld_mod_coords, 1.)
    return times

def sample_context_times(
    batch: int,
    max_modalities: int,
    ctx_noise: float,
    withheld_mod_coords: list[tuple[int, int]] | None,
    device,
    training: bool,
    clean_prob: float = 0.5,
    dual_ctx: DualTimestepContext | None = None
) -> Tensor | None:
    # optional context-stream noise augmentation for block-causal rollouts:
    # keeps `clean_prob` of flow-matched blocks exact clean (1.0) so t=1.0 conditioning stays sharp,
    # perturbs the rest with t_c ~ U(1 - ctx_noise, 1.0), and keeps prompt-only (withheld) blocks at 1.0

    if exists(dual_ctx) and dual_ctx.is_teacher:
        return dual_ctx.cached_context_times

    if not training or ctx_noise <= 0. or max_modalities == 0:
        return None

    ctx_times = 1. - torch.rand((batch, max_modalities), device = device) * ctx_noise

    if clean_prob > 0.:
        keep_clean = torch.rand((batch, max_modalities), device = device) < clean_prob
        ctx_times = torch.where(keep_clean, 1., ctx_times)

    if withheld_mod_coords:
        _apply_coords_fill_(ctx_times, withheld_mod_coords, 1.)

    if is_student_dual(dual_ctx):
        dual_ctx.cached_context_times = ctx_times

    return ctx_times

def align_times_shape(times: Tensor, batch: int, max_m: int) -> Tensor:
    if times.ndim == 0:
        times = times.expand(batch, max(1, max_m))
    elif times.ndim == 1:
        times = times.unsqueeze(-1).expand(batch, max(1, max_m))

    if max_m > 0 and times.shape[-1] != max_m:
        if times.shape[-1] > max_m:
            return times[:, :max_m].contiguous()
        return F.pad(times, (0, max_m - times.shape[-1]), value = 0.)

    return times

@dataclass(eq = False)
class TimeSchedule:
    max_modalities: int
    num_modalities: tuple[int, ...]
    uniform_count: float | None = None # scalar count when all samples share the same modality count (zero H2D)
    counts: Tensor | None = None
    counts_col: Tensor | None = None
    arange_row: Tensor | None = None
    custom_time_slots: tuple[tuple[int, Tensor | slice, int], ...] | None = None

    @classmethod
    def build(cls, num_modalities: list[int], model, device, signature = None) -> TimeSchedule:
        max_m = max(num_modalities, default = 0)
        uniform = float(max_m) if (max_m > 1 and all(c == max_m for c in num_modalities)) else None
        with cached_tensor_context():
            arange_row = _get_arange(model, device, max_m).unsqueeze(0) if max_m > 1 else None
            custom_time_slots = None
            if max_m > 0 and exists(signature) and getattr(model, 'has_custom_time_dist', False):
                by_type: dict[int, list[int]] = defaultdict(list)
                for b, sample_sig in enumerate(signature):
                    m = 0
                    for item in sample_sig:
                        if type(item) is tuple:
                            mtype = item[0]
                            if isinstance(mtype, int) and 0 <= mtype < model.num_modalities and exists(model.get_modality_info_by_slot(mtype).time_dist):
                                by_type[mtype].append(b * max_m + m)
                            m += 1
                if by_type:
                    custom_time_slots = _build_custom_time_slots(by_type, device)
        return cls(
            max_modalities = max_m,
            num_modalities = tuple(num_modalities),
            uniform_count = uniform,
            arange_row = arange_row,
            custom_time_slots = custom_time_slots
        )

    def _ensure_counts(self, device) -> Tensor:
        if not exists(self.counts):
            with cached_tensor_context():
                self.counts = tensor(self.num_modalities, device = device, dtype = torch.long)
                self.counts_col = self.counts.float().unsqueeze(1)
        return self.counts

    def _prev_decoded_mask(self, batch: int, device) -> Tensor:
        if exists(self.uniform_count):
            scale = self.uniform_count
        else:
            self._ensure_counts(device)
            scale = self.counts_col

        rand_num = torch.floor(torch.rand((batch, 1), device = device, dtype = torch.float32) * scale)
        return self.arange_row < rand_num

    def sample(
        self,
        times: Tensor | None,
        times_fn: Callable | None,
        batch: int,
        device,
        need_velocity_matching: bool,
        delta_time: float,
        withheld_mod_coords: list[tuple[int, int]] | None = None,
        block_causal: bool = False,
        model = None
    ) -> Tensor:

        max_m = self.max_modalities
        using_default_times = not exists(times) and not exists(times_fn)

        if not exists(times):
            if max_m == 0:
                times = torch.empty((batch, 0), device = device, dtype = torch.float32)
            elif exists(times_fn):
                times = _to_device(times_fn(self._ensure_counts(device)), device)
            else:
                sampled = torch.rand((batch, max_m), device = device, dtype = torch.float32)
                if exists(self.custom_time_slots) and exists(model):
                    sampled = _scatter_custom_times(sampled, self.custom_time_slots, model, device)
                times = sampled if (block_causal or max_m == 1) else torch.where(self._prev_decoded_mask(batch, device), 0.5, sampled)
        else:
            times = _to_device(times, device)

        times = align_times_shape(times, batch, max_m)
        clean_coords = withheld_mod_coords if (using_default_times and max_m > 0) else None

        if need_velocity_matching:
            times = times * (1. - delta_time)

        return apply_clean_context_times(times, clean_coords)

@dataclass(eq = False)
class TextPlan:
    template: Tensor # (B, max_len) pre-filled with [sos]/[eos]/[meta]/[shape]/[som]/[eom]
    user_mask: Tensor # Bool(B, max_len) marking tokens dropped under CFG
    mode: str # 'none' | 'dense' | 'span' | 'indexed'
    span: int | slice | None = None
    dest_idx: Tensor | None = None
    has_scalars: bool = False

    def stage(self, user_text: list[Tensor], device) -> Tensor | None:
        if self.mode == 'none':
            return None

        if self.mode == 'span':
            staged = stack_to_device(user_text, device)
        else:
            chunks = [t.reshape(1) if t.ndim == 0 else t for t in user_text] if self.has_scalars else user_text
            staged = cat_to_device(chunks, 0, device)

        return staged.to(self.template.dtype)

    def fill(
        self,
        staged: Tensor | None,
        model,
        prob_uncond: float,
        device,
        dual_ctx: DualTimestepContext | None = None
    ) -> Tensor:
        if self.mode == 'none':
            buf = self.template
            owns_buf = False
        elif self.mode == 'dense':
            buf = staged.contiguous().reshape_as(self.template)
            owns_buf = False
        else:
            buf = self.template.clone()
            owns_buf = True

            if exists(staged):
                if self.mode == 'span':
                    buf[:, self.span] = staged
                else:
                    buf.view(-1).index_copy_(0, self.dest_idx, staged)

        drop_sample = resolve_text_drop(dual_ctx, model.training, prob_uncond, (buf.shape[0], 1), device)
        if exists(drop_sample):
            drop_mask = drop_sample & self.user_mask & (buf >= 0) & (buf < model.null_text_id)
            if owns_buf:
                buf.masked_fill_(drop_mask, model.null_text_id)
            else:
                buf = buf.masked_fill(drop_mask, model.null_text_id)

        return buf

class GroupOutput(NamedTuple):
    packed: Tensor # (total_group_tokens, dim), with axial pos emb fused (noisy stream when block_causal)
    noised: Tensor | None
    flow: Tensor | None
    times: Tensor | None # (G,) per-record times
    t_scale: Tensor | None # broadcastable time scale for latent-space ops
    clean_packed: Tensor | None = None # (total_group_tokens, dim) clean/context stream projections when block_causal
    dual: DualTokenMeta | None = None # per-token Self-Flow dual-timestep metadata
    vc_group_idx: int | None = None

def _bind_repeat_index(target, lens: tuple[int, ...], uniform_attr: str, repeat_attr: str, arena: _DeviceArena) -> None:
    if exists(getattr(target, uniform_attr)) or exists(getattr(target, repeat_attr)):
        return

    if not lens or all(ln == lens[0] for ln in lens):
        setattr(target, uniform_attr, lens[0] if lens else 0)
    else:
        arena.bind(target, repeat_attr, _repeat_index_tensor(lens))

@dataclass(eq = False)
class GroupPlan:
    # two execution modes:
    #   'stacked' - G >= 1 same-shape instances batched along dim 0 (G=1 uses zero-copy unsqueeze)
    #   'flat'    - heterogeneous linear instances packed into one 2D token stream

    modality_type: int
    mode: str # 'stacked' | 'flat'
    mod_indices: tuple[int, ...] | None # None when all scan.mod_tensors belong to this group in order
    type_scan_indices: tuple[int, ...]
    batch_indices: tuple[int, ...]
    sample_mod_coords: tuple[tuple[int, int], ...]
    channel_first: bool
    has_encoder: bool
    has_normalizer: bool
    has_pos_emb: bool
    time_sel: slice | Tensor
    enc_subgroups: list[tuple[int, ...]] | None = None
    flat_uniform_len: int | None = None
    flat_repeat_idx: Tensor | None = None
    # resolved once projected shapes & sequence layout are known
    proj_shape: tuple[int, ...] | None = None
    proj_length: int = 0
    record_proj_shapes: tuple[tuple[int, ...], ...] = ()
    record_proj_lengths: tuple[int, ...] = ()
    record_enc_shapes: tuple[tuple[int, ...], ...] = ()
    record_offsets: tuple[tuple[int, int], ...] = ()
    scatter_offsets: tuple[int, ...] = ()
    pos_emb_grid_shape: tuple[int, ...] | None = None
    pos_emb_grid_idx: Tensor | None = None
    pos_emb_axis_idx: tuple[Tensor, ...] | None = None
    extract_sel: slice | Tensor | None = None
    # block-causal dual-stream metadata
    has_clean: bool = True
    clean_src_sel: Tensor | None = None # token selector into `clean_packed` when a subset of records is omitted from C
    has_noisy: bool = True
    noisy_local_indices: tuple[int, ...] | None = None # None = all records participate; tuple = subset; () = none
    noisy_time_sel: slice | Tensor | None = None
    noisy_rec_sel: slice | Tensor | None = None # stacked mode subset selector
    noisy_tok_sel: Tensor | None = None # flat mode token subset selector
    noisy_record_offsets: tuple[tuple[int, int], ...] = ()
    noisy_flat_uniform_len: int | None = None
    noisy_flat_repeat_idx: Tensor | None = None
    noisy_extract_sel: slice | Tensor | None = None
    # block-causal explorative modeling (K > 1)
    xm_candidates: int = 1
    noisy_xm: _XmFlatIndices | None = None

    def gather_times(self, times_aligned: Tensor, sel: slice | Tensor | None = None) -> Tensor:
        flat = times_aligned.reshape(-1)
        s = default(sel, self.time_sel)
        return flat[s] if isinstance(s, slice) else flat.index_select(0, s)

    def _bind_flat_indices(self, rec_lens: tuple[int, ...], arena: _DeviceArena, *, block_causal: bool = False) -> tuple[tuple[tuple[int, int], ...], int]:
        offsets, cur = _cumulative_spans(rec_lens)
        _bind_repeat_index(self, rec_lens, 'flat_uniform_len', 'flat_repeat_idx', arena)

        if block_causal and self.has_noisy and exists(self.noisy_local_indices):
            noisy_lens = tuple(rec_lens[li] for li in self.noisy_local_indices)

            if not self.noisy_record_offsets:
                self.noisy_record_offsets, _ = _cumulative_spans(noisy_lens)

            if not exists(self.noisy_tok_sel):
                spans = [(offsets[li][0], rec_lens[li]) for li in self.noisy_local_indices]
                arena.bind(self, 'noisy_tok_sel', _from_long_array(_spans_to_index_array(spans, cur)))

            _bind_repeat_index(self, noisy_lens, 'noisy_flat_uniform_len', 'noisy_flat_repeat_idx', arena)

        if self.xm_candidates > 1 and not exists(self.noisy_xm):
            self._bind_xm_flat_indices(rec_lens, offsets, cur, arena)

        return offsets, cur

    def _bind_xm_flat_indices(
        self,
        rec_lens: tuple[int, ...],
        offsets: tuple[tuple[int, int], ...],
        cur: int,
        arena: _DeviceArena
    ) -> None:
        xm_k = self.xm_candidates
        part_locals = default(self.noisy_local_indices, tuple(range(len(rec_lens))))
        noisy_lens = tuple(rec_lens[li] for li in part_locals)
        half = (xm_k + 1) // 2

        ar_src = _arange_q(max(sum(noisy_lens), cur) + 1)
        ar_anti = _arange_q(sum(noisy_lens) * half + 1)

        src_arr = array.array('q')
        cand_arr = array.array('q')
        pos_arr = array.array('q') if exists(self.noisy_local_indices) else None
        anti_idx_arr = array.array('q')
        anti_neg_ba = bytearray()

        base_offset = anti_offset = 0
        for g, (li, ln) in enumerate(zip(part_locals, noisy_lens)):
            src_slice = ar_src[base_offset : base_offset + ln]
            pos_slice = ar_src[offsets[li][0] : offsets[li][1]] if exists(pos_arr) else None

            for cand in range(xm_k):
                src_arr.extend(src_slice)
                cand_arr.extend(_fill_q(g * xm_k + cand, ln))
                if exists(pos_arr):
                    pos_arr.extend(pos_slice)

                slot = cand if cand < half else (cand - half)
                anti_idx_arr.extend(ar_anti[anti_offset + slot * ln : anti_offset + (slot + 1) * ln])
                anti_neg_ba.extend(_ones_bytes(ln) if cand >= half else bytes(ln))

            base_offset += ln
            anti_offset += half * ln

        xm = _XmFlatIndices()
        arena.bind(xm, 'src_idx', _from_long_array(src_arr))
        arena.bind(xm, 'cand_idx', _from_long_array(cand_arr))
        if exists(pos_arr):
            arena.bind(xm, 'pos_idx', _from_long_array(pos_arr))
        arena.bind(xm, 'anti_idx', _from_long_array(anti_idx_arr))
        arena.bind(xm, 'anti_neg', _from_bool_bytes(anti_neg_ba))
        _bind_repeat_index(xm, tuple(ln * xm_k for ln in noisy_lens), 'uniform_len', 'repeat_idx', arena)
        self.noisy_xm = xm

    def encode_latents(
        self,
        mod_tensors: list[Tensor],
        model,
        device,
        *,
        validate: bool = False,
        block_causal: bool = False,
        dual_ctx: DualTimestepContext | None = None
    ) -> tuple[Tensor | list[Tensor], tuple[tuple[int, ...], ...] | None, tuple[int, ...] | None]:
        mod = model.get_modality_info_by_slot(self.modality_type)
        tensors = [mod_tensors[i] for i in self.mod_indices] if exists(self.mod_indices) else mod_tensors
        cf = self.channel_first
        enc_shapes = rec_lens = None

        def encode_or_reuse(encode_fn):
            def run():
                with torch.no_grad(), temp_eval(mod.encoder):
                    return encode_fn()
            return replay_or_run(dual_ctx, 'encoded', run)

        if self.mode == 'stacked':
            if self.has_encoder:
                latent = encode_or_reuse(
                    lambda: mod.encoder(stack_to_device(tensors, device))
                    if model.modality_encoder_decoder_requires_batch_dim else
                    stack([mod.encoder(_to_device(t, device)) for t in tensors])
                )
            else:
                latent = stack_to_device(tensors, device)

            if validate or self.has_encoder:
                enc_shapes = (tuple(latent.shape[1:]),) * len(tensors)
            if validate:
                validate_modality(latent[0], self.modality_type, model)
            return latent, enc_shapes, None

        if self.has_encoder:
            def encode_flat():
                if not model.modality_encoder_decoder_requires_batch_dim:
                    return [mod.encoder(_to_device(t, device)) for t in tensors]
                encoded = [None] * len(tensors)
                for sub in self.enc_subgroups:
                    enc = mod.encoder(stack_to_device([tensors[i] for i in sub], device))
                    for k, li in enumerate(sub):
                        encoded[li] = enc[k]
                return encoded

            tensors = encode_or_reuse(encode_flat)

        if validate or self.has_encoder:
            enc_shapes = tuple(tuple(t.shape) for t in tensors)

        if validate:
            for t in tensors:
                validate_modality(t, self.modality_type, model)
            rec_lens = tuple(math.prod(s[1:] if cf else s[:-1]) for s in enc_shapes)

            val_arena = _DeviceArena()
            self._bind_flat_indices(rec_lens, val_arena, block_causal = block_causal)
            val_arena.commit(device)

        return tensors, enc_shapes, rec_lens

    def execute(
        self,
        prepared: tuple[Tensor | list[Tensor], tuple[tuple[int, ...], ...] | None, tuple[int, ...] | None],
        times: Tensor,
        model,
        device,
        *,
        return_loss: bool,
        block_causal: bool = False,
        context_times: Tensor | None = None,
        dual_ctx: DualTimestepContext | None = None,
        withheld_set: set[tuple[int, int]] | None = None
    ) -> tuple[GroupOutput, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:

        mod = model.get_modality_info_by_slot(self.modality_type)
        need_times = return_loss and (not block_causal or self.has_noisy)
        times_sel = self.noisy_time_sel if (block_causal and exists(self.noisy_time_sel)) else None
        times_vec = self.gather_times(times, times_sel) if need_times else None
        ctx_times_vec = self.gather_times(context_times) if (block_causal and exists(context_times)) else None
        cf = self.channel_first
        t_scale = r_idx = None
        has_noisy_subset = block_causal and self.has_noisy and exists(self.noisy_local_indices)
        xm_k = self.xm_candidates

        # 1. normalize already-encoded latent tensors (running stats were updated at batch level)

        raw_latents, enc_shapes, rec_lens = prepared

        if self.mode == 'stacked':
            latent = apply_latent_normalizer(mod.normalizer, raw_latents, cf, batched = True, update = False) if self.has_normalizer else raw_latents
            t_scale = append_dims(times_vec, latent.ndim - 1) if (return_loss and exists(times_vec)) else None
            ctx_scale = append_dims(ctx_times_vec, latent.ndim - 1) if exists(ctx_times_vec) else None
        else:
            latent = cat_to_device([_flatten_latent(t, cf) for t in raw_latents], 1 if cf else 0, device)
            if self.has_normalizer:
                latent = apply_latent_normalizer(mod.normalizer, latent, cf, batched = False, update = False)

            def expand_flat_times(t_vec, uniform_len, repeat_idx):
                ft = t_vec.unsqueeze(-1).expand(-1, uniform_len) if exists(uniform_len) else t_vec.index_select(0, repeat_idx)
                return ft.reshape(1, -1) if cf else ft.reshape(-1, 1)

            if need_times:
                u_len, r_idx = (self.noisy_flat_uniform_len, self.noisy_flat_repeat_idx) if has_noisy_subset else (self.flat_uniform_len, self.flat_repeat_idx)
                t_u_len, t_r_idx = (self.noisy_xm.uniform_len, self.noisy_xm.repeat_idx) if xm_k > 1 else (u_len, r_idx)
                t_scale = expand_flat_times(times_vec, t_u_len, t_r_idx)

            ctx_scale = expand_flat_times(ctx_times_vec, self.flat_uniform_len, self.flat_repeat_idx) if exists(ctx_times_vec) else None

        # 2. noise, flow target & projection

        is_flat = (self.mode != 'stacked')
        is_dual_active = exists(dual_ctx) and dual_ctx.is_active(self.modality_type)

        def group_lengths(target_latent: Tensor) -> int | tuple[int, ...]:
            if not is_flat:
                return math.prod(target_latent.shape[2:] if cf else target_latent.shape[1:-1])
            all_lens = rec_lens if exists(rec_lens) else self.record_proj_lengths
            return tuple(all_lens[li] for li in self.noisy_local_indices) if has_noisy_subset else all_lens

        withheld_mask = None
        if not block_causal and exists(dual_ctx) and withheld_set:
            flags = [(coord in withheld_set) for coord in self.sample_mod_coords]
            if any(flags):
                withheld_mask = tensor(flags, device = device, dtype = torch.bool)

        def apply_noise(target_latent: Tensor) -> tuple[NoisedModality, int | tuple[int, ...]]:
            group_lens = group_lengths(target_latent)
            eff_latent, eff_t_scale = target_latent, t_scale
            xm_flat = self.noisy_xm if (is_flat and xm_k > 1) else None

            if xm_k > 1:
                if not is_flat:
                    eff_latent = repeat(target_latent, 'g ... -> (g k) ...', k = xm_k)
                    eff_t_scale = repeat(t_scale, 'g ... -> (g k) ...', k = xm_k)
                else:
                    eff_latent = target_latent.index_select(1 if cf else 0, xm_flat.src_idx)

            noised_mod = noise_modality(
                eff_latent, times_vec, eff_t_scale, group_lens,
                self.modality_type, mod, dual_ctx,
                channel_first = cf, batched = not is_flat, flat_packed = is_flat,
                repeat_idx = r_idx if is_flat else None,
                withheld_mask = withheld_mask,
                xm_candidates = xm_k,
                xm_antithetic_noise = model.xm_antithetic_noise,
                xm_flat = xm_flat
            )
            return noised_mod, group_lens

        clean_packed = proj_axial = None

        if block_causal:
            # clean / context stream C (optionally lightly perturbed by context_times; skipped if all records omit clean C)
            if self.has_clean:
                if exists(ctx_scale):
                    ctx_noise = replay_or_run(
                        dual_ctx, 'ctx_noise',
                        lambda: sample_modality_noise_like(mod.noise_dist, latent, channel_first = cf, batched = not is_flat)
                    )
                    clean_in = _lerp(ctx_noise, latent, ctx_scale)
                else:
                    clean_in = latent
                clean_proj = _fast_linear_proj(mod.latent_to_model, clean_in.to(latent.dtype), cf, is_flat = is_flat, to_model = True)
                proj_axial = tuple(clean_proj.shape[1:-1]) if not is_flat else None
                clean_packed = clean_proj.reshape(-1, model.dim)

                if not self.has_noisy or clean_packed.shape[0] == 0:
                    return GroupOutput(clean_packed.new_empty((0, model.dim)), None, None, None, None, clean_packed), proj_axial, enc_shapes

            if not has_noisy_subset:
                target_latent = latent
            elif not is_flat:
                sel = self.noisy_rec_sel
                target_latent = latent[sel] if isinstance(sel, slice) else latent.index_select(0, sel)
            else:
                target_latent = latent.index_select(1 if cf else 0, self.noisy_tok_sel)
        else:
            target_latent = latent

        vc_group_idx = len(dual_ctx.noise_records) if (block_causal and xm_k > 1 and is_student_dual(dual_ctx)) else None
        nm, group_lens = apply_noise(target_latent) if return_loss else (None, None)
        noised = nm.noised if exists(nm) else target_latent

        projected = _fast_linear_proj(mod.latent_to_model, noised.to(latent.dtype), cf, is_flat = is_flat, to_model = True)
        if not exists(proj_axial) and not is_flat:
            proj_axial = tuple(projected.shape[1:-1])

        packed = projected.reshape(-1, model.dim)
        if exists(nm):
            enc_lens = group_lens if isinstance(group_lens, tuple) else None
            if exists(enc_lens) and xm_k > 1:
                enc_lens = tuple(ln for ln in enc_lens for _ in range(xm_k))
            dual = reconcile_projected_dual(nm, packed.shape[0], is_dual_active, enc_lengths = enc_lens, proj_lengths = enc_lens)
            out = GroupOutput(packed, nm.noised, nm.flow, nm.times, nm.t_scale, clean_packed, dual, vc_group_idx)
        else:
            out = GroupOutput(packed, noised, None, times_vec, t_scale)
        return out, proj_axial, enc_shapes

    def apply_pos_emb(self, g_out: GroupOutput, factorized: list[Tensor]) -> GroupOutput:
        if not factorized:
            return g_out

        if self.mode == 'stacked':
            if self.proj_length == 0:
                return g_out
            pos_emb = _combine_axial_grid(factorized, self.proj_shape)
            dim = pos_emb.shape[-1]

            def add_pos(x: Tensor) -> Tensor:
                return (x.reshape(-1, self.proj_length, dim) + pos_emb).reshape(-1, dim)

            packed = add_pos(g_out.packed) if g_out.packed.shape[0] > 0 else g_out.packed
            clean_packed = add_pos(g_out.clean_packed) if exists(g_out.clean_packed) else None
            return g_out._replace(packed = packed, clean_packed = clean_packed)

        if exists(self.pos_emb_grid_idx):
            pos_emb = _combine_axial_grid(factorized, self.pos_emb_grid_shape).index_select(0, self.pos_emb_grid_idx)
        else:
            axis_idx = self.pos_emb_axis_idx
            pos_emb = factorized[0].index_select(0, axis_idx[0])

            for axis_emb, idx in zip(factorized[1:], axis_idx[1:]):
                pos_emb = pos_emb + axis_emb.index_select(0, idx)

        if g_out.packed.shape[0] > 0:
            pe_idx = default(self.noisy_xm.pos_idx, self.noisy_xm.src_idx) if exists(self.noisy_xm) else self.noisy_tok_sel
            noisy_pe = pos_emb.index_select(0, pe_idx) if exists(pe_idx) else pos_emb
            packed = g_out.packed + noisy_pe
        else:
            packed = g_out.packed

        clean_packed = (g_out.clean_packed + pos_emb) if exists(g_out.clean_packed) else None
        return g_out._replace(packed = packed, clean_packed = clean_packed)

    def extract_embed(self, embed: Tensor, part_locals: list[int] | None, dim: int) -> Tensor:
        if not exists(part_locals):
            if isinstance(self.extract_sel, slice):
                return embed[:, self.extract_sel]
            return embed.reshape(-1, dim).index_select(0, self.extract_sel)

        slices = [
            embed[self.batch_indices[li], self.scatter_offsets[li]:(self.scatter_offsets[li] + self.record_proj_lengths[li])]
            for li in part_locals
        ]
        return slices[0] if len(slices) == 1 else cat(slices, dim = 0)

    def extract_noisy_embed(self, noisy_embed: Tensor, dim: int) -> Tensor:
        if isinstance(self.noisy_extract_sel, slice):
            return noisy_embed[:, self.noisy_extract_sel]
        return noisy_embed.reshape(-1, dim).index_select(0, self.noisy_extract_sel)

    def filter_participants(self, custom_weights):
        n_recs = len(self.batch_indices)
        if not exists(custom_weights):
            return True, False, None, None

        mod_idxs = default(self.mod_indices, tuple(range(n_recs)))
        part_locals, part_weights, has_non_unit = [], [], False

        for li, gm_idx in enumerate(mod_idxs):
            spec = custom_weights.get(gm_idx)

            if not exists(spec):
                part_locals.append(li)
                part_weights.append(1.0)
                continue

            w, withheld = spec
            if withheld:
                continue

            part_locals.append(li)
            part_weights.append(w)
            has_non_unit |= (is_tensor(w) or w != 1.0)

        return (len(part_locals) == n_recs), has_non_unit, part_locals, part_weights

    def post_flow(
        self,
        embed: Tensor,
        g_out: GroupOutput,
        custom_weights,
        model,
        device,
        *,
        pred_slots,
        weight_slots,
        recon_slots,
        block_causal: bool = False,
        compute_losses: bool = True,
        vc_ctx: DualTimestepContext | None = None
    ) -> Tensor | None:
        # project transformer embeddings back to latent space, compute flow MSE sum, populate optional outputs

        if block_causal and (not self.has_noisy or self.proj_length == 0):
            return None

        dim = model.dim
        cf = self.channel_first
        mtype = self.modality_type
        mod = model.get_modality_info_by_slot(mtype)
        n_recs = len(self.batch_indices)
        xm_k = self.xm_candidates

        all_part, has_non_unit, part_locals, part_weights = self.filter_participants(custom_weights)
        if not all_part and not part_locals:
            return None

        g_embed = self.extract_noisy_embed(embed, dim) if block_causal else self.extract_embed(embed, None if all_part else part_locals, dim)
        locals_iter = range(n_recs) if all_part else part_locals
        n_part = n_recs if all_part else len(part_locals)
        is_stacked = (self.mode == 'stacked')
        need_recon = compute_losses and exists(recon_slots)
        need_noised = model.model_output_clean
        need_t_scale = model.model_output_clean or need_recon

        g_embed = g_embed.reshape(n_part * xm_k, *self.proj_shape, dim) if is_stacked else g_embed.reshape(-1, dim)

        if all_part or block_causal:
            def select_src(t, needed):
                return t if needed else None
        elif is_stacked:
            idx = tensor(part_locals, device = device, dtype = torch.long)
            def select_src(t, needed):
                return t.index_select(0, idx) if (needed and exists(t)) else None
        else:
            flat_dim = 1 if cf else 0
            def select_src(t, needed):
                if not needed or not exists(t):
                    return None
                return cat([_flat_slice(t, *self.record_offsets[li], cf) for li in part_locals], dim = flat_dim)

        target_flow = select_src(g_out.flow, compute_losses)
        noised = select_src(g_out.noised, need_noised)
        t_scale = select_src(g_out.t_scale, need_t_scale if is_stacked else need_noised)

        pred = _fast_linear_proj(mod.model_to_latent, g_embed, cf, is_flat = not is_stacked, to_model = False)
        if is_stacked:
            tok_count = (
                target_flow.numel() // (n_part * xm_k * target_flow.shape[1 if cf else -1])
                if (compute_losses and exists(target_flow) and target_flow.numel() > 0) else 0
            )
            lengths = (tok_count,) * n_part
        else:
            lengths = [self.record_proj_lengths[li] for li in locals_iter]

        pred_flow = clean_to_flow(pred, noised, t_scale, model.eps) if model.model_output_clean else pred

        # flow MSE sum (with per-block winner-takes-all candidate selection when xm_k > 1)

        best_cand = None
        if not compute_losses:
            mse_sum = None
        elif xm_k > 1:
            if is_stacked:
                best_mse, best_cand = _xm_block_losses_stacked(
                    pred_flow, target_flow, xm_k, has_non_unit, part_weights, tok_count, cf, device
                )
            else:
                best_mse, best_cand = _xm_block_losses_flat(
                    pred_flow, target_flow, xm_k, n_part, self.noisy_xm,
                    has_non_unit, part_weights, lengths, cf, device
                )
            mse_sum = best_mse.sum()
        elif not has_non_unit:
            mse_sum = F.mse_loss(pred_flow, target_flow.to(pred_flow.dtype), reduction = 'sum')
        else:
            mse_sum = _weighted_mse_sum(pred_flow, target_flow, part_weights, lengths, cf, device, stacked = is_stacked)

        # record winning candidate noise & times for velocity consistency EMA when xm_k > 1

        need_vc_override = xm_k > 1 and exists(best_cand) and is_student_dual(vc_ctx) and exists(g_out.vc_group_idx)
        win_idx = (torch.arange(n_part, device = device, dtype = torch.long) * xm_k + best_cand) if (xm_k > 1 and exists(best_cand)) else None
        need_cand_cpu = not is_stacked and exists(best_cand) and (need_vc_override or exists(pred_slots) or need_recon)
        best_cand_cpu = best_cand.detach().cpu().tolist() if need_cand_cpu else None

        if need_vc_override:
            rec = vc_ctx.noise_records[g_out.vc_group_idx]
            win_noise, win_t = _extract_xm_winner_vc(rec, win_idx, best_cand_cpu, lengths, n_part, xm_k, cf, is_stacked)
            vc_ctx.override_vc(g_out.vc_group_idx, win_noise, win_t)

        # optional per-instance pred_flows & reconstruction losses

        if not exists(pred_slots) and not need_recon:
            return mse_sum

        part_weights_dev = [
            w.to(device = device, dtype = torch.float) if is_tensor(w) else w
            for w in part_weights
        ] if exists(part_weights) else None

        if is_stacked:
            if exists(win_idx):
                pred_flow = pred_flow.index_select(0, win_idx)
                if need_recon:
                    target_flow = target_flow.index_select(0, win_idx)
                    t_scale = t_scale.index_select(0, win_idx)

            if exists(pred_slots):
                for k, (li, pf_i) in enumerate(zip(locals_iter, pred_flow.unbind(0))):
                    t_i = self.type_scan_indices[li]
                    pred_slots[mtype][t_i] = pf_i
                    weight_slots[mtype][t_i] = (part_weights_dev[k] if exists(part_weights_dev) else 1.0, pf_i)

            if need_recon:
                # one-step clean reconstruction error: (noised + pred_flow * (1 - t)) - clean = (pred_flow - target_flow) * (1 - t)

                sq_err = ((pred_flow - target_flow) * (1. - t_scale)) ** 2

                if sq_err.numel() == 0:
                    zero_loss = sq_err.sum() * 0.
                    for li in locals_iter:
                        recon_slots[mtype][self.type_scan_indices[li]] = zero_loss
                elif not has_non_unit:
                    reduce_dims = tuple(range(1, sq_err.ndim))
                    for li, r_loss in zip(locals_iter, sq_err.mean(dim = reduce_dims).unbind(0)):
                        recon_slots[mtype][self.type_scan_indices[li]] = r_loss
                else:
                    for k, li in enumerate(locals_iter):
                        recon_slots[mtype][self.type_scan_indices[li]] = weighted_token_loss(sq_err[k], part_weights_dev[k], cf)
        else:
            pred_cur = 0

            for k, li in enumerate(locals_iter):
                ln = self.record_proj_lengths[li]
                enc_shape = self.record_enc_shapes[li]
                t_i = self.type_scan_indices[li]
                c_start = pred_cur + (best_cand_cpu[k] if exists(best_cand_cpu) else 0) * ln
                c_end = c_start + ln

                pf_i = _flat_slice(pred_flow, c_start, c_end, cf).reshape(enc_shape)
                pred_cur += xm_k * ln
                w_val = part_weights_dev[k] if exists(part_weights_dev) else 1.0

                if exists(pred_slots):
                    pred_slots[mtype][t_i] = pf_i
                    weight_slots[mtype][t_i] = (w_val, pf_i)

                if need_recon:
                    if xm_k > 1:
                        s0, e0 = c_start, c_end
                    else:
                        use_noisy_idx = block_causal and exists(self.noisy_local_indices)
                        s0, e0 = self.noisy_record_offsets[k] if use_noisy_idx else self.record_offsets[li]

                    flow_i = _flat_slice(g_out.flow, s0, e0, cf).reshape(enc_shape)
                    t_scale_shape = (1, *enc_shape[1:]) if cf else (*enc_shape[:-1], 1)
                    t_rec = _flat_slice(g_out.t_scale, s0, e0, cf).reshape(t_scale_shape)

                    recon_sq_err = ((pf_i - flow_i) * (1. - t_rec)) ** 2
                    recon_slots[mtype][t_i] = weighted_token_loss(recon_sq_err, w_val, cf)

        return mse_sum

def _extract_xm_winner_vc(rec, win_idx: Tensor, best_cand_cpu, lengths, n_part: int, xm_k: int, cf: bool, is_stacked: bool) -> tuple[Tensor, Tensor]:
    if is_stacked:
        win_t = (
            rearrange(rec.student_times, '(g l) -> g l', g = n_part * xm_k).index_select(0, win_idx).reshape(-1)
            if rec.per_token else rec.student_times.index_select(0, win_idx)
        )
        return rec.noise.index_select(0, win_idx), win_t

    n_parts, t_parts, cur_pos = [], [], 0
    for cand, ln in zip(best_cand_cpu, lengths):
        win_off = cur_pos + cand * ln
        n_parts.append(_flat_slice(rec.noise, win_off, win_off + ln, cf))
        if rec.per_token:
            t_parts.append(rec.student_times[win_off : win_off + ln])
        cur_pos += ln * xm_k
    return cat(n_parts, dim = 1 if cf else 0), (cat(t_parts, dim = 0) if rec.per_token else rec.student_times.index_select(0, win_idx))

def _scatter_flat(parts: tuple[Tensor, ...] | list[Tensor], dest_idx: Tensor, out_shape: tuple[int, ...]) -> Tensor:
    src = parts[0] if len(parts) == 1 else cat(parts, dim = 0)
    total_slots = out_shape[0] * out_shape[1]
    alloc = torch.empty if dest_idx.numel() == total_slots else torch.zeros
    buf = alloc((total_slots, *out_shape[2:]), device = src.device, dtype = src.dtype)
    buf.index_copy_(0, dest_idx, src)
    return buf.view(out_shape)

def _mask_text_pad(ids: Tensor, model, *, inplace: bool = False) -> Tensor:
    if model.ignore_index < 0:
        return ids.clamp_min_(0) if inplace else ids.clamp_min(0)
    return model.mask_padding_tokens(ids)

def _assemble_uniform_cat(text_buf: Tensor, mod_emb: Tensor, s: int, e: int, seq_len: int, model) -> Tensor:
    # fast path for uniform single-modality layouts (e.g. MNIST, image captioning):
    # direct cat along sequence dim with zero scatter/gather and zero-copy slice backward

    right_len = seq_len - e
    text_embed = model.text_embed

    if s == 0 and right_len == 0:
        return mod_emb
    if right_len == 0:
        return cat((text_embed(_mask_text_pad(text_buf[:, :s], model)), mod_emb), dim = 1)
    if s == 0:
        return cat((mod_emb, text_embed(_mask_text_pad(text_buf[:, e:seq_len], model))), dim = 1)

    t_ids = cat((text_buf[:, :s], text_buf[:, e:seq_len]), dim = 1)
    t_ids = _mask_text_pad(t_ids, model, inplace = True)
    t_left, t_right = text_embed(t_ids).split((s, right_len), dim = 1)
    return cat((t_left, mod_emb, t_right), dim = 1)

class PreparedBatch(NamedTuple):
    plan: CompiledPlan
    tokens: Tensor # (B, seq_len, dim)
    text_buf: Tensor # (B, max_len) contiguous
    text_labels: Tensor | None # (B, seq_len)
    text_weights: Tensor | None
    times: Tensor
    times_cond: Tensor # (B, seq_len)
    excluded_spans: Tensor | None
    excluded_key: tuple | None
    group_outputs: list[GroupOutput]
    record_custom_weights: dict[int, tuple[ItemLossWeight, bool]] | None
    text_loss_sel: str | Tensor | None = None
    text_loss_buf_sel: Tensor | None = None
    slot_time_cond: SlotTimeCond | None = None

@dataclass(eq = False)
class CompiledPlan:
    batch: int
    max_len: int
    seq_len: int
    total_tokens: int
    device: torch.device
    need_axial_pos_emb: bool
    time_schedule: TimeSchedule
    time_cond_map: Tensor # zeros (m=0), is_any_modality_float (m=1), or token_time_idx (m>1)
    text_plan: TextPlan
    groups: list[GroupPlan]
    num_records_per_type: tuple[int, ...]
    non_mod_buf_idx: Tensor | None # flat index into contiguous text_buf.view(-1)
    token_dest_idx: Tensor | None
    uniform_cat_span: tuple[int, int] | None # (mod_start, mod_end) when single uniform stacked group spans all samples
    text_loss_sel: str | Tensor | None # None (empty), 'all', or 1D flat_idx into embed.view(-1, dim)
    text_loss_buf_sel: Tensor | None # 1D flat_idx into contiguous text_buf.view(-1) for valid labels
    sample_item_spans: tuple[tuple[tuple[str, int, int, int, int, int], ...], ...]
    modality_positions: tuple[tuple[tuple[int, int, int], ...], ...]
    last_modality_proj_length: int
    is_any_modality: Tensor # Bool(B, seq_len [+ noisy_len])
    rotary_positions: Tensor # Long(B, seq_len [+ noisy_len])
    attn_row_end: Tensor # Long(B, seq_len) - exclusive key end per query token (causal + bidirectional modality blocks)
    max_rotary_pos_plus_one: int
    modality_loss_weight_vals: tuple[float, ...]
    pos_emb_max_dims: dict[int, tuple[int, ...]]
    pos_emb_coords: dict[int, tuple[Tensor, ...]]
    attn_mask_base_key: tuple
    # block-causal dual-stream metadata
    block_causal: bool = False
    noisy_len: int = 0
    bc_clean_row_end: Tensor | None = None
    bc_noisy_block_id: Tensor | None = None
    noisy_dest_idx: Tensor | None = None
    noisy_uniform_direct: bool = False
    noisy_time_cond_map: Tensor | None = None
    bc_noisy_blocks: tuple[tuple[tuple[int, int, int, int], ...], ...] | None = None
    sample_total_lens: tuple[int, ...] = ()
    _valid_text_mask_cpu: Tensor | None = None
    _rotary_positions_cpu: Tensor | None = None
    mod_enc_lengths: tuple[int, ...] = ()
    _custom_spec_cache: LRUCache | None = None
    _modality_positions_tensor: Tensor | None = None
    _modality_loss_weights: Tensor | None = None
    _rotary_emb_cache: tuple | None = None
    _pred_flow_closures_cache: tuple[int, GetPredFlows] | None = None
    slot_layout: SlotLayout | None = None
    _slot_layout_cache: dict[tuple, SlotLayout | None] = field(default_factory = dict)
    _expert_route_cache: tuple | None = None
    _cont_expert_ids_cache: tuple | None = None

    @property
    def modality_positions_tensor(self) -> Tensor:
        # lazily built on device only when needed (CUDA flex_attention)
        if not exists(self._modality_positions_tensor):
            m_pad = max(1, self.time_schedule.max_modalities)
            with cached_tensor_context():
                if self.batch == 0:
                    self._modality_positions_tensor = torch.empty((0, m_pad, 3), device = self.device, dtype = torch.long)
                else:
                    padded = [
                        list(m) if len(m) == m_pad else [*m, *((0, 0, 0),) * (m_pad - len(m))]
                        for m in self.modality_positions
                    ]
                    self._modality_positions_tensor = tensor(padded, device = self.device, dtype = torch.long)
        return self._modality_positions_tensor

    @property
    def modality_loss_weights(self) -> Tensor:
        # lazily built on device only when reconstruction loss is enabled
        if not exists(self._modality_loss_weights):
            with cached_tensor_context():
                self._modality_loss_weights = tensor(self.modality_loss_weight_vals, device = self.device, dtype = torch.float)
        return self._modality_loss_weights

    def apply_pos_embs(self, group_outputs: list[GroupOutput], model) -> list[GroupOutput]:
        if not self.need_axial_pos_emb or not self.pos_emb_max_dims:
            return group_outputs

        factorized = {
            mtype: _axial_factorized(model.get_modality_info_by_slot(mtype).pos_emb_mlp, max_size, self.pos_emb_coords[mtype])
            for mtype, max_size in self.pos_emb_max_dims.items()
        }

        return [
            gp.apply_pos_emb(g_out, factorized.get(gp.modality_type)) if gp.has_pos_emb else g_out
            for gp, g_out in zip(self.groups, group_outputs)
        ]

    def assemble_tokens(self, text_buf: Tensor, group_outputs: list[GroupOutput], model) -> Tensor:
        has_any_clean_mod = any(gp.has_clean for gp in self.groups) if self.block_causal else bool(self.groups)

        if not has_any_clean_mod:
            text_seq = text_buf if self.seq_len == self.max_len else text_buf[:, :self.seq_len]
            clean_tokens = model.text_embed(_mask_text_pad(text_seq, model))
        elif exists(self.uniform_cat_span):
            s, e = self.uniform_cat_span
            src = group_outputs[0].clean_packed if self.block_causal else group_outputs[0].packed
            mod_emb = src.reshape(self.batch, e - s, model.dim)
            clean_tokens = _assemble_uniform_cat(text_buf, mod_emb, s, e, self.seq_len, model)
        else:
            mod_parts = tuple(
                (g.clean_packed.index_select(0, gp.clean_src_sel) if exists(gp.clean_src_sel) else g.clean_packed)
                if self.block_causal else g.packed
                for gp, g in zip(self.groups, group_outputs)
                if not self.block_causal or gp.has_clean
            )
            if self.non_mod_buf_idx.numel() == 0:
                clean_tokens = _scatter_flat(mod_parts, self.token_dest_idx, (self.batch, self.seq_len, model.dim))
            else:
                text_ids = text_buf.reshape(-1).index_select(0, self.non_mod_buf_idx)
                text_ids = _mask_text_pad(text_ids, model, inplace = True)
                text_emb = model.text_embed(text_ids)
                clean_tokens = _scatter_flat((text_emb, *mod_parts), self.token_dest_idx, (self.batch, self.seq_len, model.dim))

        if not self.block_causal or self.noisy_len == 0:
            return clean_tokens

        noisy_parts = [g.packed for gp, g in zip(self.groups, group_outputs) if gp.has_noisy]

        if self.noisy_uniform_direct:
            noisy_tokens = noisy_parts[0].reshape(self.batch, self.noisy_len, model.dim)
        else:
            noisy_tokens = _scatter_flat(noisy_parts, self.noisy_dest_idx, (self.batch, self.noisy_len, model.dim))

        return cat((clean_tokens, noisy_tokens), dim = 1)

    def _gather_clean_times_cond(self, clean_times_aligned: Tensor) -> Tensor:
        max_m = self.time_schedule.max_modalities

        if max_m == 0:
            return self.time_cond_map

        if max_m == 1:
            return clean_times_aligned[:, :1] * self.time_cond_map.to(clean_times_aligned.dtype)

        padded = F.pad(clean_times_aligned.reshape(-1), (0, 1), value = 0.)
        return padded.index_select(0, self.time_cond_map).view(self.batch, self.seq_len)

    def _scatter_group_field(self, parts: list[Tensor], *, noisy: bool) -> Tensor:
        if noisy:
            if self.noisy_uniform_direct:
                return parts[0].reshape(self.batch, self.noisy_len)
            return _scatter_flat(parts, self.noisy_dest_idx, (self.batch, self.noisy_len))

        if exists(self.uniform_cat_span):
            s, e = self.uniform_cat_span
            grid = parts[0].reshape(self.batch, e - s)
            return F.pad(grid, (s, self.seq_len - e), value = False if grid.dtype == torch.bool else 0.)

        text_pad = torch.zeros(self.non_mod_buf_idx.numel(), device = parts[0].device, dtype = parts[0].dtype)
        return _scatter_flat((text_pad, *parts), self.token_dest_idx, (self.batch, self.seq_len))

    def compute_times_cond(
        self,
        times_aligned: Tensor,
        context_times: Tensor | None = None,
        group_outputs: list[GroupOutput] | None = None
    ) -> Tensor:
        has_token_times = exists(group_outputs) and any(exists(g.dual) for g in group_outputs)

        if not self.block_causal:
            if has_token_times and self.groups:
                return self._scatter_group_field([g.dual.times for g in group_outputs], noisy = False)
            return self._gather_clean_times_cond(times_aligned)

        if exists(context_times):
            clean_times = self._gather_clean_times_cond(context_times)
        else:
            clean_times = self.is_any_modality[:, :self.seq_len].to(times_aligned.dtype)

        if self.noisy_len == 0:
            return clean_times

        if has_token_times:
            parts = [g.dual.times for gp, g in zip(self.groups, group_outputs) if gp.has_noisy]
            noisy_times = self._scatter_group_field(parts, noisy = True)
        elif self.noisy_uniform_direct and self.time_schedule.max_modalities == 1:
            noisy_times = times_aligned[:, :1].expand(self.batch, self.noisy_len)
        else:
            padded = F.pad(times_aligned.reshape(-1), (0, 1), value = 0.)
            noisy_times = padded.index_select(0, self.noisy_time_cond_map).view(self.batch, self.noisy_len)
        return cat((clean_times, noisy_times), dim = 1)

    def _get_slot_layout(
        self,
        *,
        use_context_times: bool = False,
        time_mode: Literal['scalar', 'per_sample', 'per_instance'] = 'per_instance',
        withheld_key: tuple[tuple[int, int], ...] | None = None
    ) -> SlotLayout | None:
        if not use_context_times and time_mode == 'per_instance' and not exists(withheld_key):
            return self.slot_layout

        key = (use_context_times, time_mode, withheld_key)
        if key in self._slot_layout_cache:
            return self._slot_layout_cache[key]

        arena = _DeviceArena()
        built = _stage_slot_layout(
            self.batch, self.seq_len, self.noisy_len, self.time_schedule.max_modalities,
            self.modality_positions, self.bc_noisy_blocks, arena,
            block_causal = self.block_causal,
            use_context_times = use_context_times,
            time_mode = time_mode,
            withheld_set = set(withheld_key) if exists(withheld_key) else None
        )
        arena.commit(self.device)
        layout = _finalize_slot_layout(built)
        if len(self._slot_layout_cache) >= 8:
            self._slot_layout_cache.pop(next(iter(self._slot_layout_cache)))
        self._slot_layout_cache[key] = layout
        return layout

    def compute_slot_time_cond(
        self,
        times_aligned: Tensor,
        context_times: Tensor | None = None,
        group_outputs: list[GroupOutput] | None = None,
        *,
        input_times: Tensor | None = None,
        using_default_times: bool = True,
        withheld_mod_coords: list[tuple[int, int]] | None = None
    ) -> SlotTimeCond | None:
        if not use_compact_time_cond_enabled():
            return None

        if exists(group_outputs) and any(exists(g.dual) for g in group_outputs):
            return None

        use_ctx = self.block_causal and exists(context_times)
        time_mode = _classify_input_times(input_times, self.batch, self.time_schedule.max_modalities)
        withheld_key = (
            tuple(withheld_mod_coords)
            if (withheld_mod_coords and (use_ctx or (not self.block_causal and using_default_times)))
            else None
        )
        layout = self._get_slot_layout(
            use_context_times = use_ctx,
            time_mode = time_mode,
            withheld_key = withheld_key
        )
        if not exists(layout):
            return None

        return layout.build_time_cond(times_aligned, context_times = context_times)

    def _build_cont_expert_ids_cpu(self, cont_map: tuple[int, ...], total_len: int, use_bc: bool) -> Tensor:
        with cached_tensor_context():
            exp_cpu = torch.zeros((self.batch, total_len), dtype = torch.int64)
            for b, mod_pos in enumerate(self.modality_positions):
                for mtype, off, ln in mod_pos:
                    eid = cont_map[mtype]
                    if eid != 0 and ln > 0:
                        s, e = off, min(off + ln, self.seq_len)
                        if e > s:
                            exp_cpu[b, s:e] = eid
            if use_bc and exists(self.bc_noisy_blocks):
                for b, blocks in enumerate(self.bc_noisy_blocks):
                    mod_pos = self.modality_positions[b]
                    for _, z_off, ln, m_i in blocks:
                        if ln <= 0:
                            continue
                        eid = cont_map[mod_pos[m_i][0]]
                        if eid != 0:
                            exp_cpu[b, self.seq_len + z_off : self.seq_len + z_off + ln] = eid
            return exp_cpu

    def get_expert_route(self, model, build_route_fn, clean_text_ids: Tensor | None = None):
        if model.num_experts <= 1:
            return None

        use_bc = self.block_causal and self.noisy_len > 0
        total_len = self.seq_len + (self.noisy_len if use_bc else 0)
        if self.batch == 0 or total_len == 0:
            return None

        cont_map = model._cont_id_to_expert_tuple
        cache_key = (model.num_experts, cont_map)

        if not model._has_discrete_experts:
            if exists(self._expert_route_cache) and self._expert_route_cache[0] == cache_key:
                return self._expert_route_cache[1]
            exp_cpu = self._build_cont_expert_ids_cpu(cont_map, total_len, use_bc)
            with cached_tensor_context():
                route = build_route_fn(None, model.num_experts, ids_cpu = exp_cpu, device = self.device)
            self._expert_route_cache = (cache_key, route)
            return route

        if not exists(self._cont_expert_ids_cache) or self._cont_expert_ids_cache[0] != cache_key:
            exp_cpu = self._build_cont_expert_ids_cpu(cont_map, total_len, use_bc)
            with cached_tensor_context():
                exp_dev = exp_cpu.to(self.device)
            self._cont_expert_ids_cache = (cache_key, exp_cpu, exp_dev)
        _, _, exp_dev = self._cont_expert_ids_cache

        if not exists(clean_text_ids) or self.seq_len == 0:
            return build_route_fn(exp_dev, model.num_experts)

        disc_exp = model._token_id_to_expert[clean_text_ids.clamp(0, model._token_id_to_expert.shape[0] - 1)]
        tok_exp = exp_dev.clone()
        is_disc = (disc_exp > 0) & ~self.is_any_modality[:, :self.seq_len]
        tok_exp[:, :self.seq_len] = torch.where(is_disc, disc_exp, tok_exp[:, :self.seq_len])
        return build_route_fn(tok_exp, model.num_experts)

    def compute_dual_masks(self, group_outputs: list[GroupOutput]) -> tuple[Tensor | None, Tensor | None]:
        if not self.groups or (self.block_causal and self.noisy_len == 0):
            return None, None

        active = [g for gp, g in zip(self.groups, group_outputs) if not self.block_causal or gp.has_noisy]

        def scatter_bool(field_name: str) -> Tensor:
            parts = []
            for g in active:
                val = getattr(g.dual, field_name) if exists(g.dual) else None
                parts.append(val if exists(val) else torch.ones(g.packed.shape[0], device = self.device, dtype = torch.bool))
            grid = self._scatter_group_field(parts, noisy = self.block_causal)
            return cat((torch.zeros((self.batch, self.seq_len), device = self.device, dtype = torch.bool), grid), dim = 1) if self.block_causal else grid

        return scatter_bool('align'), scatter_bool('masked')

    def get_rotary_emb(self, rotary_module, tokens_seen: int = 0) -> Tensor:
        if tokens_seen == 0 and not rotary_module.learned_freq and not rotary_module.freqs.requires_grad:
            cache_key = (id(rotary_module), id(rotary_module.freqs), rotary_module.freqs._version, rotary_module.freqs.dtype, rotary_module.freqs.device)
            cached = self._rotary_emb_cache
            if exists(cached) and cached[0] == cache_key:
                return cached[1]

            with cached_tensor_context():
                emb = rotary_module(self.rotary_positions)
                if emb.ndim == 3:
                    emb = emb.unsqueeze(1)
            self._rotary_emb_cache = (cache_key, emb)
            return emb

        pos = self.rotary_positions if tokens_seen == 0 else (self.rotary_positions + tokens_seen)
        emb = rotary_module(pos)
        return emb.unsqueeze(1) if emb.ndim == 3 else emb

    def get_attn_mask(self, model, excluded_spans: Tensor | None = None, excluded_key: tuple | None = None) -> Tensor:
        key = (self.attn_mask_base_key, excluded_key)

        def build():
            with cached_tensor_context():
                if self.block_causal and self.noisy_len > 0:
                    return build_block_causal_dense_mask(
                        self.bc_clean_row_end, self.bc_noisy_block_id,
                        self.seq_len, self.noisy_len, model, excluded_spans = excluded_spans
                    )

                if self.seq_len == 0:
                    return torch.empty((self.batch, 0, 0), device = self.device, dtype = torch.bool)

                seq = _get_arange(model, self.device, self.seq_len)
                mask = seq.view(1, 1, -1) < self.attn_row_end.unsqueeze(-1)
                return _apply_excluded_mask(mask, excluded_spans, self.seq_len, 0, seq)

        return get_lru_cache(model, '_attn_mask_cache', max_size = 32, max_bytes = 64 * 1024 * 1024).get_or_build(key, build)

    def _stage_text_weights(self, weight_chunks, all_scalar_weights: bool, arena: _DeviceArena):
        if not exists(self._valid_text_mask_cpu):
            return None, None, None, False

        all_cpu = all_scalar_weights or all(
            not is_tensor(w) or w.is_cpu
            for chunks in weight_chunks
            for _, _, w in chunks
        )

        if not all_cpu:
            loss_weights = build_loss_weights(weight_chunks, self.batch, self.max_len, self.device)
            return (loss_weights[:, 1:] if exists(loss_weights) else None), None, None, True

        # prune zero-weight prompt positions on CPU so `to_text_logits` / `cross_entropy` skip them

        w_labels = build_loss_weights(weight_chunks, self.batch, self.max_len, torch.device('cpu'))[:, 1:]

        if bool((w_labels[self._valid_text_mask_cpu] == 1.0).all()):
            return None, None, None, True

        active_mask = self._valid_text_mask_cpu & (w_labels != 0.0)
        if not active_mask.any():
            return None, None, None, False

        if self.text_loss_sel == 'all' and bool(active_mask.all()):
            return w_labels.to(self.device), None, None, True

        sel_cpu = torch.nonzero(active_mask.view(-1), as_tuple = False).squeeze(-1)
        sel_slot = arena.stage(sel_cpu)
        buf_slot = arena.stage(sel_cpu + (sel_cpu // self.seq_len) + 1)

        w_active = w_labels.reshape(-1)[sel_cpu]
        text_weights = None if bool((w_active == 1.0).all()) else w_active.to(self.device)
        return text_weights, sel_slot, buf_slot, True

    def build_custom_specs(self, scan: BatchScan, return_loss: bool):
        weight_chunks: list[list[tuple[int, int, ItemLossWeight]]] = [[] for _ in range(self.batch)]
        excluded_list: list[list[tuple[int, int]]] = [[] for _ in range(self.batch)]
        record_weights: dict[int, tuple[ItemLossWeight, bool]] = {}
        all_scalar_weights = True

        for b, item_idx, kind, global_idx, weight, not_att, withheld in scan.custom_specs:
            _, _, item_start, _, item_end, item_len = self.sample_item_spans[b][item_idx]

            if kind == 'text':
                if is_tensor(weight):
                    assert weight.numel() == item_len, f'per-token loss weights must match the number of text tokens ({item_len}), received {weight.numel()}'
                    all_scalar_weights &= not_att
                weight_chunks[b].append((item_start, item_end, 0. if not_att else weight))
            else:
                if is_tensor(weight):
                    expected_len = self.mod_enc_lengths[global_idx] if global_idx < len(self.mod_enc_lengths) else item_len
                    assert weight.numel() == expected_len, f'per-token loss weights must match the number of modality tokens ({expected_len}), received {weight.numel()}'
                elif weight != 1.0:
                    weight_chunks[b].append((item_start, item_end, weight))
                record_weights[global_idx] = (weight, withheld)

            if not_att:
                excluded_list[b].append((item_start, item_end))

        excluded_key = tuple(tuple(s) for s in excluded_list) if any(excluded_list) else None

        def get_spec_cache():
            if not exists(self._custom_spec_cache):
                self._custom_spec_cache = LRUCache(max_size = 32)
            return self._custom_spec_cache

        if not return_loss:
            if not exists(excluded_key):
                return None, self.text_loss_sel, self.text_loss_buf_sel, None, None, (record_weights or None)

            def build_ex():
                with cached_tensor_context():
                    return build_excluded_spans(excluded_list, self.device)

            excluded_spans = get_spec_cache().get_or_build(('excluded_only', excluded_key), build_ex)
            return None, self.text_loss_sel, self.text_loss_buf_sel, excluded_spans, excluded_key, (record_weights or None)

        has_weights = any(weight_chunks)

        def build_full():
            text_weights = None
            text_sel, text_buf_sel = self.text_loss_sel, self.text_loss_buf_sel
            with cached_tensor_context():
                arena = _DeviceArena()
                sel_slot = buf_slot = None
                ex_slot = arena.stage(build_excluded_spans(excluded_list, torch.device('cpu'))) if exists(excluded_key) else None

                if has_weights:
                    text_weights, sel_slot, buf_slot, has_active = self._stage_text_weights(weight_chunks, all_scalar_weights, arena)
                    if not has_active:
                        text_sel = text_buf_sel = None

                arena.commit(self.device)
                if exists(sel_slot):
                    text_sel, text_buf_sel = sel_slot.tensor, buf_slot.tensor
                excluded_spans = _slot_val(ex_slot)
            return text_weights, text_sel, text_buf_sel, excluded_spans

        if all_scalar_weights:
            weight_key = tuple(tuple(c) for c in weight_chunks) if has_weights else None
            res = get_spec_cache().get_or_build((weight_key, excluded_key), build_full)
        else:
            res = build_full()

        return (*res, excluded_key, record_weights or None)

    def pred_flow_closures(self, prep: PreparedBatch, model) -> GetPredFlows:
        # lazily build & cache per-instance closures in scan order (only used when `return_embed = True`)

        dim = model.dim
        cached = self._pred_flow_closures_cache
        if exists(cached) and cached[0] == dim:
            return cached[1]

        get_pred_flows: GetPredFlows = defaultdict(list)
        per_type_slots = {mtype: [None] * count for mtype, count in enumerate(self.num_records_per_type) if count > 0}

        for gp in self.groups:
            slots = per_type_slots[gp.modality_type]

            for t_scan_i, b_idx, scatter_off, p_shape, p_len in zip(
                gp.type_scan_indices, gp.batch_indices, gp.scatter_offsets,
                gp.record_proj_shapes, gp.record_proj_lengths
            ):
                def unpack_fn(e, shape = p_shape, d = dim):
                    return e.reshape(*shape, d)

                inv_fn = model_to_pred_flow(b_idx, scatter_off, p_len, unpack_fn)
                slots[t_scan_i] = inv_fn

        for mtype, slots in per_type_slots.items():
            get_pred_flows[mtype] = slots

        self._pred_flow_closures_cache = (dim, get_pred_flows)
        return get_pred_flows

    def text_loss(self, embed: Tensor, prep: PreparedBatch, model) -> Tensor:
        # project `to_text_logits` only on active non-modality label positions + fused cross_entropy

        sel = prep.text_loss_sel
        if not exists(sel):
            if torch.is_grad_enabled():
                return model.to_text_logits(embed.reshape(-1, model.dim)[:0]).sum() * 0.
            return model.zero

        weights = prep.text_weights

        if sel == 'all':
            valid_embed = embed.reshape(-1, model.dim)
            valid_labels = prep.text_buf[:, 1:].reshape(-1)
            valid_labels = valid_labels.masked_fill(valid_labels == model.null_text_id, model.ignore_index)
            valid_weights = weights.reshape(-1) if exists(weights) else None
        else:
            valid_embed = embed.reshape(-1, model.dim).index_select(0, sel)
            valid_labels = prep.text_buf.reshape(-1).index_select(0, prep.text_loss_buf_sel)
            valid_labels.masked_fill_(valid_labels == model.null_text_id, model.ignore_index)
            valid_weights = weights if (not exists(weights) or weights.ndim == 1) else weights.reshape(-1).index_select(0, sel)

        valid_logits = model.to_text_logits(valid_embed)

        if not exists(valid_weights):
            return F.cross_entropy(valid_logits, valid_labels, ignore_index = model.ignore_index, reduction = 'sum') / self.total_tokens

        per_tok = F.cross_entropy(valid_logits, valid_labels, ignore_index = model.ignore_index, reduction = 'none')
        return (per_tok * valid_weights).sum() / self.total_tokens

    def flow_losses(
        self,
        embed: Tensor,
        prep: PreparedBatch,
        model,
        *,
        need_pred_flows: bool,
        has_recon_loss: bool,
        compute_losses: bool = True,
        vc_ctx: DualTimestepContext | None = None
    ):
        num_types = model.num_modalities
        loss_sums: list[Tensor | None] = [None] * num_types
        pred_slots = [[None] * self.num_records_per_type[m] for m in range(num_types)] if need_pred_flows else None
        recon_slots = [[None] * self.num_records_per_type[m] for m in range(num_types)] if (has_recon_loss and compute_losses) else None
        weight_slots = [[None] * self.num_records_per_type[m] for m in range(num_types)] if need_pred_flows else None

        for gp, g_out in zip(self.groups, prep.group_outputs):
            mse_sum = gp.post_flow(
                embed, g_out, prep.record_custom_weights, model, self.device,
                pred_slots = pred_slots, weight_slots = weight_slots, recon_slots = recon_slots,
                block_causal = self.block_causal, compute_losses = compute_losses,
                vc_ctx = vc_ctx
            )
            if exists(mse_sum):
                m = gp.modality_type
                loss_sums[m] = (loss_sums[m] + mse_sum) if exists(loss_sums[m]) else mse_sum

        flow_losses = [s / self.total_tokens for s in loss_sums if exists(s)] if compute_losses else []
        pred_flows = [[x for x in slots if exists(x)] for slots in pred_slots] if need_pred_flows else None
        recon_losses = [[x for x in slots if exists(x)] for slots in recon_slots] if (has_recon_loss and compute_losses) else [[] for _ in range(num_types)]
        weight_specs = [[x for x in slots if exists(x)] for slots in weight_slots] if need_pred_flows else None
        return flow_losses, pred_flows, recon_losses, weight_specs

# plan compilation

def _can_flat_modality(mod) -> bool:
    l2m, m2l = mod.latent_to_model, mod.model_to_latent
    if not (
        latent_projection_is_linear(l2m, expected_rearrange = 'b d ... -> b ... d')
        and latent_projection_is_linear(m2l, expected_rearrange = 'b ... d -> b d ...')
        and _noise_dist_allows_flat(mod.noise_dist)
    ):
        return False
    if not mod.channel_first_latent:
        return True
    return (
        type(l2m) is nn.Sequential and len(l2m) > 0 and _is_rearrange(l2m[0], 'b d ... -> b ... d')
        and type(m2l) is nn.Sequential and len(m2l) > 0 and _is_rearrange(m2l[-1], 'b ... d -> b d ...')
    )

def _resolve_groups(
    raw_sig: tuple,
    model,
    *,
    strategy: str,
    run_encoders: bool,
    need_axial_pos_emb: bool,
    max_modalities: int,
    block_causal: bool = False,
    withheld_set: set[tuple[int, int]] | None = None,
    omitted_clean_coords: set[tuple[int, int]] | None = None,
    xm_candidates: int = 1
) -> tuple[list[GroupPlan], list[tuple[int, ...]], int, dict[int, int], list[tuple[int, Tensor]]]:

    records_by_type: dict[int, list[tuple[int, int, int, int, tuple[int, ...]]]] = defaultdict(list)
    type_counts: dict[int, int] = defaultdict(int)
    global_mod_idx = 0

    for b, sample_sig in enumerate(raw_sig):
        mod_in_sample = 0

        for entry in sample_sig:
            if type(entry) is int:
                continue

            mtype, raw_shape = entry
            assert 0 <= mtype < model.num_modalities, f'received a modality index that is out of range. only {model.num_modalities} modalities specified'
            t_scan_i = type_counts[mtype]
            type_counts[mtype] = t_scan_i + 1
            records_by_type[mtype].append((global_mod_idx, t_scan_i, b, mod_in_sample, raw_shape))
            global_mod_idx += 1
            mod_in_sample += 1

    raw_specs = []

    for mtype, recs in records_by_type.items():
        mod = model.get_modality_info_by_slot(mtype)
        can_flat = _can_flat_modality(mod)

        shape_groups: dict[tuple[int, ...], list] = defaultdict(list)
        for rec in recs:
            shape_groups[rec[4]].append(rec)

        eff = strategy
        if strategy == 'auto':
            eff = 'grouped' if (not can_flat or len(shape_groups) == 1 or all(len(g) > 1 for g in shape_groups.values())) else 'flat'

        if eff == 'flat' and can_flat:
            raw_specs.append((mtype, 'flat', recs))
        elif eff == 'flat':
            raw_specs.extend((mtype, 'stacked', [r]) for r in recs)
        elif eff == 'hybrid':
            singletons = []
            for s_recs in shape_groups.values():
                if len(s_recs) > 1:
                    raw_specs.append((mtype, 'stacked', s_recs))
                else:
                    singletons.append(s_recs[0])

            if singletons:
                if can_flat and len(singletons) > 1:
                    raw_specs.append((mtype, 'flat', singletons))
                else:
                    raw_specs.extend((mtype, 'stacked', [r]) for r in singletons)
        else:
            raw_specs.extend((mtype, 'stacked', s_recs) for s_recs in shape_groups.values())

    groups: list[GroupPlan] = []
    full_mod_indices: list[tuple[int, ...]] = []
    deferred_sels: list[tuple[int, str, Tensor]] = []

    for g_idx, (mtype, mode, recs) in enumerate(raw_specs):
        mod = model.get_modality_info_by_slot(mtype)
        has_encoder = run_encoders and exists(mod.encoder)
        has_normalizer = run_encoders and exists(mod.normalizer)
        mod_indices = tuple(r[0] for r in recs)
        is_all_mods = (len(recs) == global_mod_idx and mod_indices == tuple(range(global_mod_idx)))

        def stage_sel(attr: str, idxs: tuple[int, ...]):
            sl = _constant_step_slice(idxs)
            if exists(sl):
                return sl
            deferred_sels.append((g_idx, attr, _from_long_array(array.array('q', idxs))))
            return slice(0, 0)

        time_sel = stage_sel('time_sel', tuple(r[2] * max_modalities + r[3] for r in recs))

        enc_subgroups = None
        if mode == 'flat' and has_encoder:
            sub_map: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for li, r in enumerate(recs):
                sub_map[r[4]].append(li)
            enc_subgroups = [tuple(idxs) for idxs in sub_map.values()]

        has_clean = (
            any((r[2], r[3]) not in omitted_clean_coords for r in recs)
            if (block_causal and omitted_clean_coords) else True
        )

        has_noisy = True
        noisy_local_indices = noisy_time_sel = noisy_rec_sel = None

        if block_causal and withheld_set:
            part_locals = tuple(li for li, r in enumerate(recs) if (r[2], r[3]) not in withheld_set)
            has_noisy = len(part_locals) > 0
            if has_noisy and len(part_locals) < len(recs):
                noisy_local_indices = part_locals
                noisy_time_sel = stage_sel('noisy_time_sel', tuple(recs[li][2] * max_modalities + recs[li][3] for li in part_locals))
                if mode == 'stacked':
                    noisy_rec_sel = stage_sel('noisy_rec_sel', part_locals)
            elif not has_noisy:
                noisy_local_indices = ()

        groups.append(GroupPlan(
            modality_type = mtype,
            mode = mode,
            mod_indices = None if is_all_mods else mod_indices,
            type_scan_indices = tuple(r[1] for r in recs),
            batch_indices = tuple(r[2] for r in recs),
            sample_mod_coords = tuple((r[2], r[3]) for r in recs),
            channel_first = mod.channel_first_latent,
            has_encoder = has_encoder,
            has_normalizer = has_normalizer,
            has_pos_emb = need_axial_pos_emb and exists(mod.pos_emb_mlp),
            time_sel = time_sel,
            enc_subgroups = enc_subgroups,
            has_clean = has_clean,
            has_noisy = has_noisy,
            noisy_local_indices = noisy_local_indices,
            noisy_time_sel = noisy_time_sel,
            noisy_rec_sel = noisy_rec_sel,
            xm_candidates = xm_candidates if (block_causal and has_noisy) else 1
        ))
        full_mod_indices.append(mod_indices)

    return groups, full_mod_indices, global_mod_idx, type_counts, deferred_sels

def _populate_group_shapes(
    gp: GroupPlan,
    mod_idxs: tuple[int, ...],
    enc_shapes: tuple[tuple[int, ...], ...],
    proj_axial: tuple[int, ...] | None,
    proj_axial_by_mod: list[tuple[int, ...]],
    proj_len_by_mod: list[int],
    enc_len_by_mod: list[int],
    enc_axial_by_mod: list[tuple[int, ...]],
    arena: _DeviceArena,
    *,
    block_causal: bool = False
) -> None:

    n_recs = len(mod_idxs)
    gp.record_enc_shapes = enc_shapes
    enc_axials = tuple(s[1:] if gp.channel_first else s[:-1] for s in enc_shapes)
    enc_lens = tuple(math.prod(ax) for ax in enc_axials)

    if gp.mode == 'stacked':
        proj_len = math.prod(proj_axial)
        gp.proj_shape = proj_axial
        gp.proj_length = proj_len
        gp.record_proj_shapes = (proj_axial,) * n_recs
        gp.record_proj_lengths = (proj_len,) * n_recs
        gp.record_offsets = tuple((i * proj_len, (i + 1) * proj_len) for i in range(n_recs))
    else:
        rec_shapes = enc_axials
        rec_lens = enc_lens

        gp.record_proj_shapes = rec_shapes
        gp.record_proj_lengths = rec_lens
        gp.record_offsets, cur = gp._bind_flat_indices(rec_lens, arena, block_causal = block_causal)
        gp.proj_length = cur

        if gp.has_pos_emb and rec_shapes and len(rec_shapes[0]) > 0:
            grid_shape, idx_cpu = _flat_axial_indices_cpu(rec_shapes, cur)
            if exists(grid_shape):
                gp.pos_emb_grid_shape = grid_shape
                arena.bind(gp, 'pos_emb_grid_idx', idx_cpu)
            else:
                arena.bind_tuple(gp, 'pos_emb_axis_idx', idx_cpu)

    if gp.proj_length == 0:
        gp.has_noisy = False

    for g_i, p_ax, p_ln, e_ax, e_ln in zip(mod_idxs, gp.record_proj_shapes, gp.record_proj_lengths, enc_axials, enc_lens):
        proj_axial_by_mod[g_i] = p_ax
        proj_len_by_mod[g_i] = p_ln
        enc_axial_by_mod[g_i] = e_ax
        enc_len_by_mod[g_i] = e_ln

class _SequenceLayout(NamedTuple):
    max_len: int
    seq_len: int
    total_tokens: int
    text_mode: str
    text_span: int | slice | None
    has_scalars: bool
    template: _ArenaSlot
    user_mask: _ArenaSlot
    text_dest: _ArenaSlot | None
    masks: _SequenceMasks
    sample_item_spans: tuple[tuple[tuple[str, int, int, int, int, int], ...], ...]
    modality_positions: tuple[tuple[tuple[int, int, int], ...], ...]
    scatter_by_mod: list[int]
    pos_emb_shapes_by_type: dict[int, list[tuple[int, ...]]]
    text_or_meta_cpu: Tensor
    sample_total_lens: tuple[int, ...] = ()

def _build_text_buffers(
    batch: int,
    max_len: int,
    meta_writes_all: list[list[tuple[int, array.array | int, bool]]],
    user_spans_all: list[list[tuple[int, int, bool]]],
    text_count: int,
    is_dense_text: bool,
    ignore_index: int,
    arena: _DeviceArena
) -> tuple[str, int | slice | None, _ArenaSlot, _ArenaSlot, _ArenaSlot | None, Tensor]:

    buf_cells = batch * max_len
    tmpl_arr = _fill_q(ignore_index, buf_cells)
    user_mask_ba = bytearray(buf_cells)
    text_or_meta_ba = bytearray(buf_cells)

    for b, writes in enumerate(meta_writes_all):
        row = b * max_len
        for off, val, is_cfg_text in writes:
            pos = row + off
            if type(val) is int:
                tmpl_arr[pos] = val
                text_or_meta_ba[pos] = 1
                if is_cfg_text:
                    user_mask_ba[pos] = 1
            else:
                ln = len(val)
                tmpl_arr[pos : pos + ln] = val
                text_or_meta_ba[pos : pos + ln] = _ones_bytes(ln)
                if is_cfg_text:
                    user_mask_ba[pos : pos + ln] = _ones_bytes(ln)

    for b, spans in enumerate(user_spans_all):
        row = b * max_len
        for start, end, _ in spans:
            if end > start:
                ob = _ones_bytes(end - start)
                user_mask_ba[row + start : row + end] = ob
                text_or_meta_ba[row + start : row + end] = ob

    template = arena.stage(_from_long_array(tmpl_arr, (batch, max_len)))
    user_mask = arena.stage(_from_bool_bytes(user_mask_ba, (batch, max_len)))
    with cached_tensor_context():
        text_or_meta_cpu = _from_bool_bytes(text_or_meta_ba, (batch, max_len))

    text_span = None
    text_dest = None

    if text_count == 0:
        text_mode = 'none'
    elif is_dense_text:
        text_mode = 'dense'
    elif batch > 0 and len(user_spans_all[0]) == 1 and all(s == user_spans_all[0] for s in user_spans_all[1:]):
        s0, e0, is_sc = user_spans_all[0][0]
        if not is_sc and s0 == e0:
            text_mode = 'none'
        else:
            text_mode = 'span'
            text_span = s0 if is_sc else slice(s0, e0)
    else:
        spans = [(b * max_len + s0, e0 - s0) for b, sp in enumerate(user_spans_all) for s0, e0, _ in sp if e0 > s0]
        if spans:
            text_mode = 'indexed'
            text_dest = arena.stage(_from_long_array(_spans_to_index_array(spans, buf_cells)))
        else:
            text_mode = 'none'

    return text_mode, text_span, template, user_mask, text_dest, text_or_meta_cpu

class _SequenceMasks(NamedTuple):
    is_any_modality: _ArenaSlot
    rotary_positions: _ArenaSlot
    attn_row_end: _ArenaSlot
    time_cond_map: _ArenaSlot | None
    is_any_mod_cpu: Tensor
    rotary_positions_cpu: Tensor
    type_tok_counts: list[int]
    last_mod_proj_len: int
    max_rotary_pos_plus_one: int
    noisy_len: int
    bc_clean_row_end: _ArenaSlot | None
    bc_noisy_block_id: _ArenaSlot | None
    noisy_time_cond_map: _ArenaSlot | None
    noisy_scatter_by_mod: list[int] | None
    bc_noisy_blocks: tuple[tuple[tuple[int, int, int, int], ...], ...] | None

def _build_sequence_masks(
    batch: int,
    seq_len: int,
    max_modalities: int,
    num_modalities: int,
    modality_positions: list[tuple[tuple[int, int, int], ...]],
    arena: _DeviceArena,
    *,
    block_causal: bool = False,
    withheld_set: set[tuple[int, int]] | None = None,
    omitted_noisy_lens: dict[tuple[int, int], int] | None = None,
    total_mod_count: int = 0,
    xm_candidates: int = 1
) -> _SequenceMasks:
    xm_k = xm_candidates if block_causal else 1
    row_ptr = array.array('q', (0,))
    mod_offsets, mod_lengths, mod_indices = array.array('q'), array.array('q'), array.array('q')
    mod_withheld = bytearray()
    type_tok_counts = [0] * num_modalities
    last_mod_proj_len = noisy_len = cur_global_mod = 0
    noisy_scatter_by_mod = [-1] * total_mod_count if block_causal else None
    bc_blocks: list[tuple[tuple[int, int, int, int], ...]] = []

    for b, mod_pos in enumerate(modality_positions):
        if mod_pos:
            last_m = len(mod_pos) - 1
            last_len = omitted_noisy_lens.get((b, last_m), mod_pos[-1][2]) if omitted_noisy_lens else mod_pos[-1][2]
            last_mod_proj_len = max(last_mod_proj_len, last_len)
        noisy_cursor = 0
        sample_noisy_blocks = []

        for m_i, (modality_type, off, length) in enumerate(mod_pos):
            global_mod = cur_global_mod
            cur_global_mod += 1
            withheld = 1 if (block_causal and withheld_set and (b, m_i) in withheld_set) else 0
            mod_offsets.append(off)
            mod_lengths.append(length)
            mod_indices.append(m_i)
            mod_withheld.append(withheld)

            if block_causal and omitted_noisy_lens and (b, m_i) in omitted_noisy_lens:
                span_len = omitted_noisy_lens[(b, m_i)]
                if span_len <= 0:
                    continue
                type_tok_counts[modality_type] += span_len
                if withheld == 0:
                    noisy_scatter_by_mod[global_mod] = noisy_cursor
                    for _ in range(xm_k):
                        sample_noisy_blocks.append((off, noisy_cursor, span_len, m_i))
                        noisy_cursor += span_len
                continue

            start, end = off, min(off + length, seq_len)
            if end <= start:
                continue

            span_len = end - start
            type_tok_counts[modality_type] += span_len
            if block_causal and withheld == 0:
                noisy_scatter_by_mod[global_mod] = noisy_cursor
                for _ in range(xm_k):
                    sample_noisy_blocks.append((start, noisy_cursor, span_len, m_i))
                    noisy_cursor += span_len

        row_ptr.append(len(mod_offsets))
        if block_causal:
            bc_blocks.append(tuple(sample_noisy_blocks))
            noisy_len = max(noisy_len, noisy_cursor)

    use_bc = block_causal and noisy_len > 0
    total_len = seq_len + noisy_len
    nim_ops = get_nim_fast_ops() if (batch > 0 and seq_len > 0 and not omitted_noisy_lens) else None
    filled_by_nim = False

    if exists(nim_ops):
        with cached_tensor_context():
            is_any_u8 = torch.empty((batch, seq_len), dtype = torch.uint8)
        is_any_buf = tensor_buffer(is_any_u8)
        if exists(is_any_buf):
            with cached_tensor_context():
                rot_t = torch.empty((batch, seq_len), dtype = torch.int64)
                row_end_t = torch.empty((batch, seq_len), dtype = torch.int64)
                time_idx_t = torch.empty((batch * seq_len,), dtype = torch.int64) if max_modalities > 1 else None
                full_is_any_u8 = torch.empty((batch, total_len), dtype = torch.uint8) if use_bc else None
                full_rot_t = torch.empty((batch, total_len), dtype = torch.int64) if use_bc else None
                full_row_end_t = torch.empty((batch, total_len), dtype = torch.int64) if use_bc else None
                full_block_id_t = torch.empty((batch, total_len), dtype = torch.int64) if use_bc else None
                noisy_time_t = torch.empty((batch * noisy_len,), dtype = torch.int64) if use_bc else None

            max_rotary_pos_plus_one = nim_ops.fill_sequence_masks(
                batch, seq_len, max_modalities,
                row_ptr, mod_offsets, mod_lengths, mod_indices, mod_withheld,
                use_bc, BC_CLEAN_BLOCK, BC_PAD_BLOCK, noisy_len, xm_k,
                is_any_buf, tensor_buffer(rot_t), tensor_buffer(row_end_t),
                tensor_buffer(time_idx_t) if exists(time_idx_t) else _EMPTY_Q,
                tensor_buffer(full_is_any_u8) if use_bc else _EMPTY_U8,
                tensor_buffer(full_rot_t) if use_bc else _EMPTY_Q,
                tensor_buffer(full_row_end_t) if use_bc else _EMPTY_Q,
                tensor_buffer(full_block_id_t) if use_bc else _EMPTY_Q,
                tensor_buffer(noisy_time_t) if use_bc else _EMPTY_Q
            )
            is_any_mod_cpu = is_any_u8.view(torch.bool)
            full_is_any_t = full_is_any_u8.view(torch.bool) if use_bc else None
            filled_by_nim = True

    if not filled_by_nim:
        seq_cells = batch * seq_len
        zero_time_slot = batch * max_modalities
        is_any_mod_ba = bytearray(seq_cells)
        rot_arr = _fill_q(0, seq_cells)
        row_end_arr = _fill_q(0, seq_cells)
        time_idx_arr = _fill_q(zero_time_slot, seq_cells) if max_modalities > 1 else None
        ar_seq = _arange_q(seq_len + 1)
        max_rotary_pos_plus_one = 0
        bc_rot_blocks: list[list[tuple[int, int, int, int]]] = [[] for _ in range(batch)] if use_bc else []

        for b, mod_pos in enumerate(modality_positions):
            row = b * seq_len
            b_time_off = b * max_modalities
            if seq_len > 0:
                row_end_arr[row : row + seq_len] = ar_seq[1 : seq_len + 1]

            prev = rot = 0
            for m_i, (_, off, ln) in enumerate(mod_pos):
                if use_bc and omitted_noisy_lens and (b, m_i) in omitted_noisy_lens:
                    span_len = omitted_noisy_lens[(b, m_i)]
                    if span_len <= 0:
                        continue
                    clamped_off = min(off, seq_len)
                    if clamped_off > prev:
                        gap = clamped_off - prev
                        rot_arr[row + prev : row + clamped_off] = ar_seq[rot : rot + gap]
                        rot += gap
                        prev = clamped_off
                    if not withheld_set or (b, m_i) not in withheld_set:
                        bc_rot_blocks[b].append((clamped_off, span_len, rot, m_i))
                        if rot + 1 > max_rotary_pos_plus_one:
                            max_rotary_pos_plus_one = rot + 1
                    continue

                s, e = off, min(off + ln, seq_len)
                if e <= s:
                    continue
                if s > prev:
                    gap = s - prev
                    rot_arr[row + prev : row + s] = ar_seq[rot : rot + gap]
                    rot += gap

                span_len = e - s
                is_any_mod_ba[row + s : row + e] = _ones_bytes(span_len)
                rot_arr[row + s : row + e] = _fill_q(rot, span_len)
                row_end_arr[row + s : row + e] = _fill_q(e, span_len)
                if exists(time_idx_arr):
                    time_idx_arr[row + s : row + e] = _fill_q(b_time_off + m_i, span_len)

                if use_bc and (not withheld_set or (b, m_i) not in withheld_set):
                    bc_rot_blocks[b].append((s, span_len, rot, m_i))

                rot += 1
                prev = max(prev, e)

            if prev < seq_len:
                gap = seq_len - prev
                rot_arr[row + prev : row + seq_len] = ar_seq[rot : rot + gap]
                rot += gap

            if seq_len > 0 and rot > max_rotary_pos_plus_one:
                max_rotary_pos_plus_one = rot

        with cached_tensor_context():
            is_any_mod_cpu = _from_bool_bytes(is_any_mod_ba, (batch, seq_len))
            rot_t = _from_long_array(rot_arr, (batch, seq_len))
            row_end_t = _from_long_array(row_end_arr, (batch, seq_len))
            time_idx_t = _from_long_array(time_idx_arr) if exists(time_idx_arr) else None

        full_is_any_t = full_rot_t = full_row_end_t = full_block_id_t = noisy_time_t = None
        if use_bc:
            tot_cells = batch * total_len
            full_is_any_ba = bytearray(tot_cells)
            full_rot_arr = _fill_q(0, tot_cells)
            full_row_end_arr = _fill_q(0, tot_cells)
            full_blk_arr = _fill_q(BC_PAD_BLOCK, tot_cells)
            noisy_time_arr = _fill_q(zero_time_slot, batch * noisy_len)
            clean_blk_row = _fill_q(BC_CLEAN_BLOCK, seq_len) if seq_len > 0 else None

            for b in range(batch):
                c_row, f_row, n_row = b * seq_len, b * total_len, b * noisy_len
                b_time_off = b * max_modalities
                if seq_len > 0:
                    full_is_any_ba[f_row : f_row + seq_len] = is_any_mod_ba[c_row : c_row + seq_len]
                    full_rot_arr[f_row : f_row + seq_len] = rot_arr[c_row : c_row + seq_len]
                    full_row_end_arr[f_row : f_row + seq_len] = row_end_arr[c_row : c_row + seq_len]
                    full_blk_arr[f_row : f_row + seq_len] = clean_blk_row

                z_cur = blk_idx = 0
                for s, span_len, rot, m_i in bc_rot_blocks[b]:
                    for _ in range(xm_k):
                        z_pos = f_row + seq_len + z_cur
                        full_is_any_ba[z_pos : z_pos + span_len] = _ones_bytes(span_len)
                        full_rot_arr[z_pos : z_pos + span_len] = _fill_q(rot, span_len)
                        full_row_end_arr[z_pos : z_pos + span_len] = _fill_q(s, span_len)
                        full_blk_arr[z_pos : z_pos + span_len] = _fill_q(blk_idx, span_len)
                        noisy_time_arr[n_row + z_cur : n_row + z_cur + span_len] = _fill_q(b_time_off + m_i, span_len)
                        z_cur += span_len
                        blk_idx += 1

            with cached_tensor_context():
                full_is_any_t = _from_bool_bytes(full_is_any_ba, (batch, total_len))
                full_rot_t = _from_long_array(full_rot_arr, (batch, total_len))
                full_row_end_t = _from_long_array(full_row_end_arr, (batch, total_len))
                full_block_id_t = _from_long_array(full_blk_arr, (batch, total_len))
                noisy_time_t = _from_long_array(noisy_time_arr)

    return _SequenceMasks(
        is_any_modality = arena.stage(full_is_any_t if use_bc else is_any_mod_cpu),
        rotary_positions = arena.stage(full_rot_t if use_bc else rot_t),
        attn_row_end = arena.stage(row_end_t),
        time_cond_map = arena.stage(time_idx_t) if exists(time_idx_t) else None,
        is_any_mod_cpu = is_any_mod_cpu,
        rotary_positions_cpu = full_rot_t if use_bc else rot_t,
        type_tok_counts = type_tok_counts,
        last_mod_proj_len = last_mod_proj_len,
        max_rotary_pos_plus_one = max_rotary_pos_plus_one,
        noisy_len = noisy_len,
        bc_clean_row_end = arena.stage(full_row_end_t) if use_bc else None,
        bc_noisy_block_id = arena.stage(full_block_id_t) if use_bc else None,
        noisy_time_cond_map = arena.stage(noisy_time_t) if use_bc else None,
        noisy_scatter_by_mod = noisy_scatter_by_mod,
        bc_noisy_blocks = tuple(bc_blocks) if use_bc else None
    )

def _build_sequence_layout(
    sig: tuple[tuple, ...],
    proj_axial_by_mod: list[tuple[int, ...]],
    proj_len_by_mod: list[int],
    enc_axial_by_mod: list[tuple[int, ...]],
    model,
    arena: _DeviceArena,
    batch: int,
    max_modalities: int,
    total_mod_count: int,
    *,
    prepend_sos_eos: bool,
    return_loss: bool,
    return_embed: bool,
    need_axial_pos_emb: bool,
    block_causal: bool = False,
    withheld_set: set[tuple[int, int]] | None = None,
    omitted_clean_coords: set[tuple[int, int]] | None = None,
    xm_candidates: int = 1
) -> _SequenceLayout:
    # walk the batch signature once to compute token offsets and stage CPU layout buffers into `arena`

    sos_id = int(model.sos_id)
    eos_id = int(model.eos_id)
    has_pos_emb_by_type = tuple(
        need_axial_pos_emb and exists(model.get_modality_info_by_slot(m).pos_emb_mlp)
        for m in range(model.num_modalities)
    )
    local_meta_cache: dict[tuple[tuple[int, ...], int], tuple[array.array, int]] = {}

    total_lens: list[int] = []
    meta_writes_all: list[list[tuple[int, array.array | int, bool]]] = []
    user_spans_all: list[list[tuple[int, int, bool]]] = []
    modality_positions: list[tuple[tuple[int, int, int], ...]] = []
    sample_item_spans = []
    scatter_by_mod = [0] * total_mod_count
    pos_emb_shapes_by_type: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    omitted_noisy_lens: dict[tuple[int, int], int] = {}
    omitted_total_tokens = 0
    text_idx = mod_idx = 0
    has_scalars = False

    for batch_index, sample_sig in enumerate(sig):
        offset = 0
        meta_writes: list[tuple[int, array.array | int, bool]] = []
        user_spans: list[tuple[int, int, bool]] = []
        mod_pos: list[tuple[int, int, int]] = []
        item_spans = []
        mod_in_sample = 0
        sample_omitted_last = False

        if prepend_sos_eos:
            meta_writes.append((0, sos_id, True))
            offset = 1

        for entry in sample_sig:
            if type(entry) is int:
                is_scalar = (entry == -1)
                has_scalars |= is_scalar
                t_len = 1 if is_scalar else entry
                user_spans.append((offset, offset + t_len, is_scalar))
                item_spans.append(('text', text_idx, offset, offset, offset + t_len, t_len))
                text_idx += 1
                offset += t_len
                continue

            mtype, _ = entry
            p_axial, p_len = proj_axial_by_mod[mod_idx], proj_len_by_mod[mod_idx]
            e_axial = enc_axial_by_mod[mod_idx]
            is_omitted = bool(block_causal and omitted_clean_coords and (batch_index, mod_in_sample) in omitted_clean_coords)
            precede = succeed = 0

            if not return_embed:
                mk = (e_axial, mtype)
                meta = local_meta_cache.get(mk)
                if not exists(meta):
                    meta = _get_cached_meta_ints(model, e_axial, mtype)
                    local_meta_cache[mk] = meta
                prefix_arr, eom_id = meta
                precede = len(prefix_arr)
                meta_writes.append((offset, prefix_arr, False))
                if not is_omitted:
                    succeed = 1
                    meta_writes.append((offset + precede + p_len, eom_id, False))

            scatter_off = offset + precede
            if is_omitted:
                item_end = scatter_off
                scatter_by_mod[mod_idx] = -1
                mod_pos.append((mtype, scatter_off, 0))
                item_spans.append(('modality', mod_idx, offset, scatter_off, scatter_off, 0))
                omitted_noisy_lens[(batch_index, mod_in_sample)] = p_len
                omitted_total_tokens += p_len
                sample_omitted_last = True
            else:
                item_end = scatter_off + p_len + succeed
                scatter_by_mod[mod_idx] = scatter_off
                mod_pos.append((mtype, scatter_off, p_len))
                item_spans.append(('modality', mod_idx, offset, scatter_off, item_end, p_len))

            if has_pos_emb_by_type[mtype] and len(p_axial) > 0:
                pos_emb_shapes_by_type[mtype].append(p_axial)

            mod_idx += 1
            mod_in_sample += 1
            offset = item_end

        if prepend_sos_eos:
            if not sample_omitted_last:
                meta_writes.append((offset, eos_id, True))
            offset += 1

        total_lens.append(offset)
        meta_writes_all.append(meta_writes)
        user_spans_all.append(user_spans)
        modality_positions.append(tuple(mod_pos))
        sample_item_spans.append(tuple(item_spans))

    max_len = max(total_lens, default = 0)
    total_tokens = sum(total_lens) + omitted_total_tokens
    seq_len = (max_len - 1) if (return_loss and max_len > 0) else max_len
    is_dense_text = (total_mod_count == 0 and not prepend_sos_eos and all(length == max_len for length in total_lens))

    text_mode, text_span, template, user_mask, text_dest, text_or_meta_cpu = _build_text_buffers(
        batch, max_len, meta_writes_all, user_spans_all, text_idx, is_dense_text, model.ignore_index, arena
    )

    masks = _build_sequence_masks(
        batch, seq_len, max_modalities, model.num_modalities, modality_positions, arena,
        block_causal = block_causal, withheld_set = withheld_set,
        omitted_noisy_lens = omitted_noisy_lens or None,
        total_mod_count = total_mod_count,
        xm_candidates = xm_candidates
    )

    return _SequenceLayout(
        max_len = max_len,
        seq_len = seq_len,
        total_tokens = total_tokens,
        text_mode = text_mode,
        text_span = text_span,
        has_scalars = has_scalars,
        template = template,
        user_mask = user_mask,
        text_dest = text_dest,
        masks = masks,
        sample_item_spans = tuple(sample_item_spans),
        modality_positions = tuple(modality_positions),
        scatter_by_mod = scatter_by_mod,
        pos_emb_shapes_by_type = pos_emb_shapes_by_type,
        text_or_meta_cpu = text_or_meta_cpu,
        sample_total_lens = tuple(total_lens)
    )

def _dual_withheld_set(
    scan: BatchScan,
    block_causal: bool,
    dual_ctx: DualTimestepContext | None
) -> set[tuple[int, int]] | None:
    if block_causal or not exists(dual_ctx) or not scan.withheld_mod_coords:
        return None
    return set(scan.withheld_mod_coords)

def _is_uniform_batch_slice(
    mode: str,
    batch: int,
    rec_len: int,
    batch_indices: tuple[int, ...],
    offsets: tuple[int, ...],
    total_len: int
) -> bool:
    return (
        mode == 'stacked' and
        batch > 0 and
        rec_len > 0 and
        len(batch_indices) == batch and
        batch_indices == tuple(range(batch)) and
        all(off == offsets[0] for off in offsets[1:]) and
        offsets[0] + rec_len <= total_len
    )

def _classify_input_times(
    input_times: Tensor | None,
    batch: int,
    max_m: int
) -> Literal['scalar', 'per_sample', 'per_instance']:
    if not exists(input_times) or max_m <= 0:
        return 'per_instance'

    if input_times.ndim == 0:
        return 'scalar'

    if input_times.ndim == 1:
        if input_times.shape[0] == 1 or input_times.stride(0) == 0:
            return 'scalar'
        return 'per_sample'

    if input_times.ndim == 2 and input_times.shape[1] >= max_m:
        same_across_m = (max_m <= 1 or input_times.stride(1) == 0)
        same_across_b = (input_times.shape[0] == 1 or input_times.stride(0) == 0)
        if same_across_m and same_across_b:
            return 'scalar'
        if same_across_m:
            return 'per_sample'
        if input_times.is_cpu and input_times.numel() > 0:
            t_view = input_times[:, :max_m]
            if bool((t_view == t_view[0, 0]).all()):
                return 'scalar'
            if bool((t_view == t_view[:, :1]).all()):
                return 'per_sample'

    return 'per_instance'

def _stage_slot_layout(
    batch: int,
    seq_len: int,
    noisy_len: int,
    max_modalities: int,
    modality_positions: tuple[tuple[tuple[int, int, int], ...], ...],
    bc_noisy_blocks: tuple[tuple[tuple[int, int, int, int], ...], ...] | None,
    arena: _DeviceArena,
    *,
    block_causal: bool,
    use_context_times: bool = False,
    time_mode: Literal['scalar', 'per_sample', 'per_instance'] = 'per_instance',
    withheld_set: set[tuple[int, int]] | None = None
) -> tuple | None:
    use_bc = block_causal and noisy_len > 0
    total_len = seq_len + (noisy_len if use_bc else 0)
    if batch == 0 or total_len == 0:
        return None

    slot_grid = torch.zeros((batch, total_len), dtype = torch.int64)
    include_clean_one = False
    clean_time_idxs: list[int] = []
    noisy_time_idxs: list[int] = []
    next_slot = 1

    if block_causal and not use_context_times:
        has_any_clean_mod = False
        for b, mod_pos in enumerate(modality_positions):
            for _, off, ln in mod_pos:
                s, e = off, min(off + ln, seq_len)
                if e > s:
                    slot_grid[b, s:e] = 1
                    has_any_clean_mod = True
        if has_any_clean_mod:
            include_clean_one = True
            next_slot = 2
    elif not block_causal and time_mode == 'scalar':
        first_idx: int | None = None
        for b, mod_pos in enumerate(modality_positions):
            b_off = b * max_modalities
            for m_i, (_, off, ln) in enumerate(mod_pos):
                s, e = off, min(off + ln, seq_len)
                if e > s:
                    slot_grid[b, s:e] = 1
                    if not exists(first_idx):
                        first_idx = b_off + m_i
        if exists(first_idx):
            clean_time_idxs.append(first_idx)
            next_slot = 2
    elif not block_causal and time_mode == 'per_sample':
        for b, mod_pos in enumerate(modality_positions):
            b_off = b * max_modalities
            sample_slot: int | None = None
            for m_i, (_, off, ln) in enumerate(mod_pos):
                s, e = off, min(off + ln, seq_len)
                if e > s:
                    if not exists(sample_slot):
                        sample_slot = next_slot
                        next_slot += 1
                        clean_time_idxs.append(b_off + m_i)
                    slot_grid[b, s:e] = sample_slot
    else:
        has_withheld_clean = False
        if withheld_set:
            for b, mod_pos in enumerate(modality_positions):
                for m_i, (_, off, ln) in enumerate(mod_pos):
                    if (b, m_i) in withheld_set:
                        s, e = off, min(off + ln, seq_len)
                        if e > s:
                            slot_grid[b, s:e] = 1
                            has_withheld_clean = True
            if has_withheld_clean:
                include_clean_one = True
                next_slot = 2

        for b, mod_pos in enumerate(modality_positions):
            b_off = b * max_modalities
            for m_i, (_, off, ln) in enumerate(mod_pos):
                if withheld_set and (b, m_i) in withheld_set:
                    continue
                s, e = off, min(off + ln, seq_len)
                if e > s:
                    slot_grid[b, s:e] = next_slot
                    clean_time_idxs.append(b_off + m_i)
                    next_slot += 1

    if use_bc and exists(bc_noisy_blocks):
        seen_noisy: dict[int, int] = {}
        for b, blocks in enumerate(bc_noisy_blocks):
            b_off = b * max_modalities
            for _, z_off, ln, m_i in blocks:
                if ln <= 0:
                    continue
                if time_mode == 'scalar':
                    group_key = 0
                elif time_mode == 'per_sample':
                    group_key = b
                else:
                    group_key = b_off + m_i
                slot_id = seen_noisy.get(group_key)
                if not exists(slot_id):
                    slot_id = next_slot
                    next_slot += 1
                    seen_noisy[group_key] = slot_id
                    noisy_time_idxs.append(b_off + m_i)
                slot_grid[b, seq_len + z_off : seq_len + z_off + ln] = slot_id

    num_mod_slots = next_slot - 1
    all_single_mod = (num_mod_slots == 1 and bool((slot_grid == 1).all().item()))

    def stage_sel(idxs: list[int]):
        if not idxs:
            return None
        sl = _constant_step_slice(idxs)
        return sl if exists(sl) else arena.stage(_from_long_array(array.array('q', idxs)))

    return (
        batch,
        total_len,
        num_mod_slots,
        arena.stage(slot_grid),
        slot_grid,
        include_clean_one,
        stage_sel(clean_time_idxs),
        stage_sel(noisy_time_idxs),
        all_single_mod
    )

def _finalize_slot_layout(staged: tuple | None) -> SlotLayout | None:
    if not exists(staged):
        return None
    batch, total_len, num_mod_slots, slot_idx_slot, slot_grid, include_clean_one, clean_sel, noisy_sel, all_single_mod = staged
    return SlotLayout(
        batch = batch,
        total_len = total_len,
        num_mod_slots = num_mod_slots,
        slot_idx = slot_idx_slot.tensor,
        slot_idx_cpu = slot_grid,
        include_clean_one = include_clean_one,
        clean_time_sel = clean_sel.tensor if isinstance(clean_sel, _ArenaSlot) else clean_sel,
        noisy_time_sel = noisy_sel.tensor if isinstance(noisy_sel, _ArenaSlot) else noisy_sel,
        all_single_mod = all_single_mod
    )

def _stage_noisy_selectors(
    groups: list[GroupPlan],
    full_mod_indices: list[tuple[int, ...]],
    noisy_scatter_by_mod: list[int],
    batch: int,
    noisy_len: int,
    arena: _DeviceArena
) -> tuple[_ArenaSlot | None, bool]:
    noisy_dest_arr = array.array('q')
    num_noisy_groups = sum(1 for gp in groups if gp.has_noisy)
    noisy_uniform_direct = False

    for gp, mod_idxs in zip(groups, full_mod_indices):
        if not gp.has_noisy:
            continue

        part_locals = default(gp.noisy_local_indices, tuple(range(len(mod_idxs))))
        part_b = tuple(gp.batch_indices[li] for li in part_locals)
        part_offs = tuple(noisy_scatter_by_mod[mod_idxs[li]] for li in part_locals)
        part_lens = tuple(gp.record_proj_lengths[li] * gp.xm_candidates for li in part_locals)
        noisy_rec_len = gp.proj_length * gp.xm_candidates

        is_noisy_uniform = _is_uniform_batch_slice(gp.mode, batch, noisy_rec_len, part_b, part_offs, noisy_len)

        # direct reshape when every sample has the same k >= 2 stacked modalities in order

        k_per_sample = len(part_locals) // batch if (batch > 0 and divisible_by(len(part_locals), batch)) else 0
        is_noisy_uniform_multi = (
            not is_noisy_uniform and
            num_noisy_groups == 1 and
            gp.mode == 'stacked' and
            noisy_rec_len > 0 and
            k_per_sample >= 2 and
            k_per_sample * noisy_rec_len == noisy_len and
            all(
                part_b[b * k_per_sample + j] == b and part_offs[b * k_per_sample + j] == j * noisy_rec_len
                for b in range(batch) for j in range(k_per_sample)
            )
        )

        if is_noisy_uniform:
            gp.noisy_extract_sel = slice(part_offs[0], part_offs[0] + noisy_rec_len)
            if num_noisy_groups == 1 and part_offs[0] == 0 and noisy_rec_len == noisy_len:
                noisy_uniform_direct = True
            else:
                noisy_dest_arr.extend(_flat_span_array(part_b, part_offs, part_lens, noisy_len))
        elif is_noisy_uniform_multi:
            gp.noisy_extract_sel = slice(0, noisy_len)
            noisy_uniform_direct = True
        else:
            flat_n_arr = _flat_span_array(part_b, part_offs, part_lens, noisy_len)
            noisy_dest_arr.extend(flat_n_arr)
            arena.bind(gp, 'noisy_extract_sel', _from_long_array(flat_n_arr))

    noisy_dest_slot = None if noisy_uniform_direct else arena.stage(_from_long_array(noisy_dest_arr))
    return noisy_dest_slot, noisy_uniform_direct

def _batch_update_normalizers(groups: list[GroupPlan], prepared_list, scan: BatchScan, model, device, *, skip_types: set[int]) -> set[int]:
    # single batch-level Welford update per modality type (identical across stacked/flat/naive, DDP-safe, excludes loss_weight = False)
    active_norms = [
        (m_type, norm) for m_type, norm in enumerate(model.modality_normalizers)
        if m_type not in skip_types and exists(norm) and not norm.frozen
    ]
    if not active_norms:
        return set()

    excluded = {gi for _, _, kind, gi, _, not_att, _ in (scan.custom_specs or ()) if kind == 'modality' and not_att}
    by_type: dict[int, tuple[list[Tensor], list[int]]] = {}

    for gp, (raw_latents, _, _) in zip(groups, prepared_list):
        if not gp.has_normalizer or gp.modality_type in skip_types:
            continue
        mod_idxs = default(gp.mod_indices, range(len(gp.sample_mod_coords)))
        tensors, c_dims = by_type.setdefault(gp.modality_type, ([], []))
        c_dim = (1 if gp.mode == 'stacked' else 0) if gp.channel_first else -1
        if gp.mode == 'stacked':
            keep = [i for i, gi in enumerate(mod_idxs) if gi not in excluded] if excluded else None
            if exists(keep) and not keep:
                continue
            tensors.append(raw_latents[keep] if (exists(keep) and len(keep) < raw_latents.shape[0]) else raw_latents)
            c_dims.append(c_dim)
        else:
            for t, gi in zip(raw_latents, mod_idxs):
                if gi not in excluded:
                    tensors.append(t)
                    c_dims.append(c_dim)

    for m_type, norm in active_norms:
        tensors, c_dims = by_type.get(m_type, ([], []))
        norm.update_many(tensors, c_dims, device = device)
    return {m_type for m_type, _ in active_norms}

def _sample_times_and_context(
    time_schedule: TimeSchedule,
    input_times: Tensor | None,
    num_modalities_to_times_fn: Callable | None,
    scan: BatchScan,
    batch: int,
    model,
    device,
    *,
    need_velocity_matching: bool,
    velocity_consistency_delta_time: float,
    block_causal: bool,
    dual_ctx: DualTimestepContext | None
) -> tuple[Tensor, Tensor | None]:
    times = time_schedule.sample(
        input_times, num_modalities_to_times_fn, batch, device,
        need_velocity_matching, velocity_consistency_delta_time,
        withheld_mod_coords = scan.withheld_mod_coords,
        block_causal = block_causal,
        model = model
    )
    context_times = sample_context_times(
        batch, time_schedule.max_modalities, model.block_causal_context_noise,
        scan.withheld_mod_coords, device, model.training,
        clean_prob = model.block_causal_context_clean_prob,
        dual_ctx = dual_ctx
    ) if block_causal else None
    return times, context_times

def _execute_groups_batched(
    groups: list[GroupPlan],
    scan: BatchScan,
    times: Tensor,
    model,
    device,
    *,
    return_loss: bool,
    update_normalizers: bool,
    validate: bool,
    check_cached_shapes: bool,
    block_causal: bool,
    context_times: Tensor | None,
    dual_ctx: DualTimestepContext | None,
    withheld_set: set[tuple[int, int]] | None,
    skip_norm: set[int] | None = None
):
    prepared_list = []
    for gp in groups:
        prep = gp.encode_latents(scan.mod_tensors, model, device, validate = validate, block_causal = block_causal, dual_ctx = dual_ctx)
        if check_cached_shapes and gp.has_encoder and prep[1] != gp.record_enc_shapes:
            return None, [], [], set()
        prepared_list.append(prep)

    updated = _batch_update_normalizers(groups, prepared_list, scan, model, device, skip_types = default(skip_norm, set())) if update_normalizers else set()

    group_outputs, proj_axials, enc_shapes_list = [], [], []
    for gp, prep in zip(groups, prepared_list):
        g_out, proj_axial, enc_shapes = gp.execute(
            prep, times, model, device,
            return_loss = return_loss, block_causal = block_causal,
            context_times = context_times, dual_ctx = dual_ctx, withheld_set = withheld_set
        )
        if check_cached_shapes:
            if gp.mode == 'stacked':
                valid = (proj_axial == gp.proj_shape)
            elif block_causal and not gp.has_clean:
                part_locals = default(gp.noisy_local_indices, tuple(range(len(gp.record_proj_lengths))))
                expected_noisy = sum(gp.record_proj_lengths[li] for li in part_locals) * gp.xm_candidates
                valid = (g_out.packed.shape[0] == expected_noisy)
            else:
                valid = ((g_out.clean_packed if block_causal else g_out.packed).shape[0] == gp.proj_length)
            if not valid:
                return None, [], [], updated
        group_outputs.append(g_out)
        proj_axials.append(proj_axial)
        enc_shapes_list.append(enc_shapes)

    return group_outputs, proj_axials, enc_shapes_list, updated

def _compile_plan(
    scan: BatchScan,
    times: Tensor | None,
    num_modalities_to_times_fn: Callable | None,
    model,
    device,
    *,
    strategy: str,
    prepend_sos_eos: bool,
    return_loss: bool,
    update_normalizers: bool,
    return_embed: bool,
    need_axial_pos_emb: bool,
    run_encoders: bool,
    need_velocity_matching: bool,
    velocity_consistency_delta_time: float,
    block_causal: bool = False,
    dual_ctx: DualTimestepContext | None = None,
    skip_normalizer_update_types: set[int] | None = None,
    xm_candidates: int = 1,
    omitted_clean_coords: set[tuple[int, int]] | None = None
) -> tuple[CompiledPlan, list[GroupOutput], Tensor, Tensor | None]:

    batch = len(scan.signature)
    time_schedule = TimeSchedule.build(scan.num_modalities, model, device, signature = scan.signature)
    max_modalities = time_schedule.max_modalities
    withheld_set = set(scan.withheld_mod_coords) if (block_causal and scan.withheld_mod_coords) else None

    times, context_times = _sample_times_and_context(
        time_schedule, times, num_modalities_to_times_fn, scan, batch, model, device,
        need_velocity_matching = need_velocity_matching,
        velocity_consistency_delta_time = velocity_consistency_delta_time,
        block_causal = block_causal, dual_ctx = dual_ctx
    )

    # 1. resolve modality groups and determine projected shapes (statically when shape-preserving
    #    so every plan metadata tensor coalesces into ONE H2D transfer, or dynamically for encoders/UNets)

    groups, full_mod_indices, total_mod_count, type_counts, deferred_sels = _resolve_groups(
        scan.signature, model,
        strategy = strategy, run_encoders = run_encoders,
        need_axial_pos_emb = need_axial_pos_emb, max_modalities = max_modalities,
        block_causal = block_causal, withheld_set = withheld_set,
        omitted_clean_coords = omitted_clean_coords,
        xm_candidates = xm_candidates
    )

    arena = _DeviceArena()
    proj_axial_by_mod = [()] * total_mod_count
    proj_len_by_mod = [0] * total_mod_count
    enc_axial_by_mod = [()] * total_mod_count
    enc_len_by_mod = [0] * total_mod_count

    all_static = all(
        not gp.has_encoder and _is_shape_preserving_proj(model.get_modality_info_by_slot(gp.modality_type).latent_to_model)
        for gp in groups
    )

    dual_withheld_set = _dual_withheld_set(scan, block_causal, dual_ctx)
    skip_norm = default(skip_normalizer_update_types, set())

    if all_static:
        for g_idx, attr, t_cpu in deferred_sels:
            arena.bind(groups[g_idx], attr, t_cpu)

        for gp, mod_idxs in zip(groups, full_mod_indices):
            if gp.mode == 'stacked':
                first = scan.mod_tensors[mod_idxs[0]]
                validate_modality(first, gp.modality_type, model)
                raw_shape = tuple(first.shape)
                enc_shapes = (raw_shape,) * len(mod_idxs)
                proj_axial = raw_shape[1:] if gp.channel_first else raw_shape[:-1]
            else:
                for mi in mod_idxs:
                    validate_modality(scan.mod_tensors[mi], gp.modality_type, model)
                enc_shapes = tuple(tuple(scan.mod_tensors[mi].shape) for mi in mod_idxs)
                proj_axial = None

            _populate_group_shapes(
                gp, mod_idxs, enc_shapes, proj_axial,
                proj_axial_by_mod, proj_len_by_mod, enc_len_by_mod, enc_axial_by_mod,
                arena, block_causal = block_causal
            )

        group_outputs: list[GroupOutput] | None = None
    else:
        if deferred_sels:
            time_arena = _DeviceArena()
            for g_idx, attr, t_cpu in deferred_sels:
                time_arena.bind(groups[g_idx], attr, t_cpu)
            time_arena.commit(device)

        group_outputs, proj_axials, enc_shapes_list, _ = _execute_groups_batched(
            groups, scan, times, model, device,
            return_loss = return_loss, update_normalizers = update_normalizers,
            validate = True, check_cached_shapes = False,
            block_causal = block_causal, context_times = context_times,
            dual_ctx = dual_ctx, withheld_set = dual_withheld_set,
            skip_norm = skip_norm
        )
        for gp, mod_idxs, proj_axial, enc_shapes in zip(groups, full_mod_indices, proj_axials, enc_shapes_list):
            _populate_group_shapes(
                gp, mod_idxs, enc_shapes, proj_axial,
                proj_axial_by_mod, proj_len_by_mod, enc_len_by_mod, enc_axial_by_mod,
                arena, block_causal = block_causal
            )

    # 2. stage sequence layout buffers into the arena

    layout = _build_sequence_layout(
        scan.signature, proj_axial_by_mod, proj_len_by_mod, enc_axial_by_mod, model, arena,
        batch, max_modalities, total_mod_count,
        prepend_sos_eos = prepend_sos_eos, return_loss = return_loss,
        return_embed = return_embed, need_axial_pos_emb = need_axial_pos_emb,
        block_causal = block_causal, withheld_set = withheld_set,
        omitted_clean_coords = omitted_clean_coords,
        xm_candidates = xm_candidates
    )
    max_len, seq_len, total_tokens = layout.max_len, layout.seq_len, layout.total_tokens
    masks = layout.masks
    noisy_len = masks.noisy_len

    # 3. stage group extraction selectors, token assembly & text loss indices

    mod_dest_arr = array.array('q')
    uniform_cat_span: tuple[int, int] | None = None

    for gp, mod_idxs in zip(groups, full_mod_indices):
        rec_offs = tuple(layout.scatter_by_mod[i] for i in mod_idxs)
        gp.scatter_offsets = rec_offs

        kept_locals = tuple(li for li, off in enumerate(rec_offs) if off >= 0)
        if not kept_locals:
            gp.has_clean = False
            continue

        if len(kept_locals) < len(mod_idxs):
            total_clean_tokens = gp.record_offsets[-1][1] if gp.record_offsets else 0
            clean_spans = [(gp.record_offsets[li][0], gp.record_proj_lengths[li]) for li in kept_locals]
            arena.bind(gp, 'clean_src_sel', _from_long_array(_spans_to_index_array(clean_spans, total_clean_tokens)))
            mod_dest_arr.extend(_flat_span_array(
                tuple(gp.batch_indices[li] for li in kept_locals),
                tuple(rec_offs[li] for li in kept_locals),
                tuple(gp.record_proj_lengths[li] for li in kept_locals),
                seq_len
            ))
            continue

        # uniform 1-per-sample slice (e.g. MNIST) -> zero-copy view `embed[:, s:e]`

        is_uniform_slice = _is_uniform_batch_slice(gp.mode, batch, gp.proj_length, gp.batch_indices, rec_offs, seq_len)

        if is_uniform_slice:
            gp.extract_sel = slice(rec_offs[0], rec_offs[0] + gp.proj_length)
            if len(groups) == 1 and seq_len > 0:
                uniform_cat_span = (rec_offs[0], rec_offs[0] + gp.proj_length)
            else:
                mod_dest_arr.extend(_flat_span_array(gp.batch_indices, rec_offs, gp.record_proj_lengths, seq_len))
        else:
            flat_ext_arr = _flat_span_array(gp.batch_indices, rec_offs, gp.record_proj_lengths, seq_len)
            mod_dest_arr.extend(flat_ext_arr)
            arena.bind(gp, 'extract_sel', _from_long_array(flat_ext_arr))

    noisy_dest_slot, noisy_uniform_direct = (
        _stage_noisy_selectors(groups, full_mod_indices, masks.noisy_scatter_by_mod, batch, noisy_len, arena)
        if (block_causal and noisy_len > 0) else (None, False)
    )

    non_mod_buf_slot = token_dest_slot = None
    has_any_clean_mod = any(gp.has_clean for gp in groups) if block_causal else (total_mod_count > 0)
    if has_any_clean_mod and not exists(uniform_cat_span):
        non_mod_cpu = torch.nonzero(~masks.is_any_mod_cpu.view(-1), as_tuple = False).squeeze(-1)
        non_mod_buf_cpu = non_mod_cpu if (seq_len == max_len or seq_len == 0) else (non_mod_cpu + (non_mod_cpu // seq_len))
        non_mod_buf_slot = arena.stage(non_mod_buf_cpu)
        token_dest_slot = arena.stage(cat((non_mod_cpu, _from_long_array(mod_dest_arr)), dim = 0))

    text_loss_all = False
    text_loss_slot = text_loss_buf_slot = None
    valid_text_mask_cpu = None
    if return_loss and seq_len > 0:
        with cached_tensor_context():
            valid_text_mask_cpu = (~masks.is_any_mod_cpu) & layout.text_or_meta_cpu[:, 1:]
        if valid_text_mask_cpu.all():
            text_loss_all = True
        elif valid_text_mask_cpu.any():
            tl_sel_cpu = torch.nonzero(valid_text_mask_cpu.view(-1), as_tuple = False).squeeze(-1)
            text_loss_slot = arena.stage(tl_sel_cpu)
            text_loss_buf_slot = arena.stage(tl_sel_cpu + (tl_sel_cpu // seq_len) + 1)

    slot_layout_staged = _stage_slot_layout(
        batch, seq_len, noisy_len, max_modalities,
        layout.modality_positions, masks.bc_noisy_blocks, arena,
        block_causal = block_causal, use_context_times = False
    )

    # 4. single coalesced H2D commit, then execute static groups

    arena.commit(device)
    slot_layout = _finalize_slot_layout(slot_layout_staged)

    if not exists(group_outputs):
        group_outputs, _, _, _ = _execute_groups_batched(
            groups, scan, times, model, device,
            return_loss = return_loss, update_normalizers = update_normalizers,
            validate = False, check_cached_shapes = False,
            block_causal = block_causal, context_times = context_times,
            dual_ctx = dual_ctx, withheld_set = dual_withheld_set,
            skip_norm = skip_norm
        )

    text_plan = TextPlan(
        template = layout.template.tensor,
        user_mask = layout.user_mask.tensor,
        mode = layout.text_mode,
        span = layout.text_span,
        dest_idx = _slot_val(layout.text_dest),
        has_scalars = layout.has_scalars
    )

    is_any_modality = masks.is_any_modality.tensor
    pos_emb_max_dims = {
        mtype: tuple(max(s[a] for s in shapes) for a in range(len(shapes[0])))
        for mtype, shapes in layout.pos_emb_shapes_by_type.items()
    }
    with cached_tensor_context():
        if max_modalities == 0:
            time_cond_map = torch.zeros((batch, seq_len), device = device, dtype = torch.float)
        elif max_modalities == 1:
            time_cond_map = is_any_modality[:, :seq_len].float()
        else:
            time_cond_map = masks.time_cond_map.tensor

        pos_emb_coords = {
            mtype: tuple(_get_arange(model, device, d, dtype = torch.float).unsqueeze(-1) for d in dims)
            for mtype, dims in pos_emb_max_dims.items()
        }

    withheld_key = tuple(scan.withheld_mod_coords) if (block_causal and scan.withheld_mod_coords) else None
    omitted_key = tuple(sorted(omitted_clean_coords)) if (block_causal and omitted_clean_coords) else None

    plan = CompiledPlan(
        batch = batch,
        max_len = max_len,
        seq_len = seq_len,
        total_tokens = total_tokens,
        device = device,
        need_axial_pos_emb = need_axial_pos_emb,
        time_schedule = time_schedule,
        time_cond_map = time_cond_map,
        text_plan = text_plan,
        groups = groups,
        num_records_per_type = tuple(type_counts.get(i, 0) for i in range(model.num_modalities)),
        non_mod_buf_idx = _slot_val(non_mod_buf_slot),
        token_dest_idx = _slot_val(token_dest_slot),
        uniform_cat_span = uniform_cat_span,
        text_loss_sel = 'all' if text_loss_all else _slot_val(text_loss_slot),
        text_loss_buf_sel = _slot_val(text_loss_buf_slot),
        sample_item_spans = layout.sample_item_spans,
        modality_positions = layout.modality_positions,
        last_modality_proj_length = masks.last_mod_proj_len,
        is_any_modality = is_any_modality,
        rotary_positions = masks.rotary_positions.tensor,
        attn_row_end = masks.attn_row_end.tensor,
        max_rotary_pos_plus_one = masks.max_rotary_pos_plus_one,
        modality_loss_weight_vals = tuple(c / total_tokens if total_tokens > 0 else 0.0 for c in masks.type_tok_counts),
        pos_emb_max_dims = pos_emb_max_dims,
        pos_emb_coords = pos_emb_coords,
        attn_mask_base_key = (device_key(device), seq_len, layout.modality_positions, block_causal, withheld_key, omitted_key, xm_candidates if block_causal else 1),
        block_causal = block_causal,
        noisy_len = noisy_len,
        bc_clean_row_end = _slot_val(masks.bc_clean_row_end),
        bc_noisy_block_id = _slot_val(masks.bc_noisy_block_id),
        noisy_dest_idx = _slot_val(noisy_dest_slot),
        noisy_uniform_direct = noisy_uniform_direct,
        noisy_time_cond_map = _slot_val(masks.noisy_time_cond_map),
        bc_noisy_blocks = masks.bc_noisy_blocks,
        sample_total_lens = layout.sample_total_lens,
        _valid_text_mask_cpu = valid_text_mask_cpu,
        _rotary_positions_cpu = masks.rotary_positions_cpu,
        mod_enc_lengths = tuple(enc_len_by_mod),
        slot_layout = slot_layout
    )

    return plan, group_outputs, times, context_times

def run_compiled_forward_prep(
    modalities: list[ModalitySample],
    times: Tensor | None,
    num_modalities_to_times_fn: Callable | None,
    model,
    device,
    *,
    strategy: str,
    prepend_sos_eos: bool,
    return_loss: bool,
    return_embed: bool,
    need_axial_pos_emb: bool,
    run_encoders: bool,
    prob_uncond: float,
    need_velocity_matching: bool,
    velocity_consistency_delta_time: float,
    block_causal: bool = False,
    dual_ctx: DualTimestepContext | None = None,
    xm_candidates: int = 1,
    update_normalizers: bool | None = None,
    omitted_clean_coords: set[tuple[int, int]] | None = None
) -> PreparedBatch:

    input_times = times
    eff_update_norms = (run_encoders and model.training and return_loss) if not exists(update_normalizers) else update_normalizers
    scan = scan_raw_batch(modalities)
    withheld_key = tuple(scan.withheld_mod_coords) if (block_causal and scan.withheld_mod_coords) else None
    omitted_key = tuple(sorted(omitted_clean_coords)) if (block_causal and omitted_clean_coords) else None
    xm_k = xm_candidates if block_causal else 1
    plan_key = (
        device_key(device), strategy, return_loss, return_embed,
        prepend_sos_eos, need_axial_pos_emb, run_encoders, model.ignore_index,
        block_causal, withheld_key, omitted_key, xm_k, model.modality_modules_key(), scan.signature
    )

    plan_cache = get_lru_cache(model, '_forward_plan_cache', max_size = 128)
    plan: CompiledPlan | None = plan_cache.get(plan_key)
    staged_text = None
    context_times = None
    updated_normalizers: set[int] = set()

    if exists(plan):
        # stage user text H2D upfront before GPU compute to overlap host transfer

        staged_text = plan.text_plan.stage(scan.user_text, device)
        times, context_times = _sample_times_and_context(
            plan.time_schedule, input_times, num_modalities_to_times_fn, scan, plan.batch, model, device,
            need_velocity_matching = need_velocity_matching,
            velocity_consistency_delta_time = velocity_consistency_delta_time,
            block_causal = block_causal, dual_ctx = dual_ctx
        )

        dual_withheld_set = _dual_withheld_set(scan, block_causal, dual_ctx)

        group_outputs, _, _, updated_normalizers = _execute_groups_batched(
            plan.groups, scan, times, model, device,
            return_loss = return_loss, update_normalizers = eff_update_norms,
            validate = False, check_cached_shapes = True,
            block_causal = block_causal, context_times = context_times,
            dual_ctx = dual_ctx, withheld_set = dual_withheld_set
        )

        if not exists(group_outputs):
            plan = staged_text = None
            if exists(dual_ctx):
                dual_ctx.reset_for_recompile()

    if not exists(plan):
        plan, group_outputs, times, context_times = _compile_plan(
            scan, input_times, num_modalities_to_times_fn, model, device,
            strategy = strategy, prepend_sos_eos = prepend_sos_eos, return_loss = return_loss,
            update_normalizers = eff_update_norms, return_embed = return_embed,
            need_axial_pos_emb = need_axial_pos_emb,
            run_encoders = run_encoders, need_velocity_matching = need_velocity_matching,
            velocity_consistency_delta_time = velocity_consistency_delta_time,
            block_causal = block_causal, dual_ctx = dual_ctx,
            skip_normalizer_update_types = updated_normalizers,
            xm_candidates = xm_k,
            omitted_clean_coords = omitted_clean_coords
        )
        plan_cache.put(plan_key, plan)

    group_outputs = plan.apply_pos_embs(group_outputs, model)

    if not exists(staged_text):
        staged_text = plan.text_plan.stage(scan.user_text, device)

    text_buf = plan.text_plan.fill(staged_text, model, prob_uncond, device, dual_ctx = dual_ctx)
    text_labels = text_buf[:, 1:] if return_loss else None

    if exists(scan.custom_specs):
        (
            text_weights, text_loss_sel, text_loss_buf_sel,
            excluded_spans, excluded_key, record_custom_weights
        ) = plan.build_custom_specs(scan, return_loss)
    else:
        text_weights = excluded_spans = excluded_key = record_custom_weights = None
        text_loss_sel, text_loss_buf_sel = plan.text_loss_sel, plan.text_loss_buf_sel

    tokens = plan.assemble_tokens(text_buf, group_outputs, model)
    times_cond = plan.compute_times_cond(times, context_times = context_times, group_outputs = group_outputs)
    slot_time_cond = plan.compute_slot_time_cond(
        times,
        context_times = context_times,
        group_outputs = group_outputs,
        input_times = input_times,
        using_default_times = not exists(input_times) and not exists(num_modalities_to_times_fn),
        withheld_mod_coords = scan.withheld_mod_coords
    )

    if return_loss and is_student_dual(dual_ctx) and dual_ctx.record_align:
        valid_clean = (text_buf[:, :plan.seq_len] != model.ignore_index) | plan.is_any_modality[:, :plan.seq_len]
        valid_noisy = (plan.bc_noisy_block_id[:, plan.seq_len:] >= 0) if (plan.block_causal and plan.noisy_len > 0) else None
        if not record_all_token_align(dual_ctx, valid_clean, excluded_spans = excluded_spans, valid_noisy = valid_noisy):
            record_dual_masks(dual_ctx, *plan.compute_dual_masks(group_outputs))

    return PreparedBatch(
        plan = plan,
        tokens = tokens,
        text_buf = text_buf,
        text_labels = text_labels,
        text_weights = text_weights,
        times = times,
        times_cond = times_cond,
        excluded_spans = excluded_spans,
        excluded_key = excluded_key,
        group_outputs = group_outputs,
        record_custom_weights = record_custom_weights,
        text_loss_sel = text_loss_sel,
        text_loss_buf_sel = text_loss_buf_sel,
        slot_time_cond = slot_time_cond
    )
