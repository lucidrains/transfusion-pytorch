from __future__ import annotations

"""
modality processing strategies for transfusion

  naive    - per-instance reference baseline
  grouped  - batches same (type, shape) groups
  flat     - batches whole modality type across varying shapes
  hybrid   - groups same shapes, falls back to flat for singletons
  auto     - (default) dynamically routes to fastest strategy for batch
"""

import array
import math
import threading
import time
import statistics

from collections import defaultdict, OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, tensor, is_tensor, cat, stack
from torch import nn
from torch.distributions import Distribution, Normal, SigmoidTransform, TransformedDistribution

from einops import rearrange
from einops.layers.torch import Rearrange

from torch_einops_utils import (
    pack_with_inverse,
    pad_at_dim,
    pad_sequence
)
from torch_einops_utils.shape import exists, default, divisible_by

from .welford_normalizer import apply_latent_normalizer
from .attn_rules import Chunk
from .nim import get_nim_fast_ops, tensor_buffer
from .self_flow import (
    DualTokenMeta,
    DualTimestepContext,
    NoisedModality,
    is_student_dual,
    noise_modality_dual,
    reconcile_projected_dual,
    record_dual_masks,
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

ItemLossWeight = bool | int | float | Tensor | list

class ModalityItem(NamedTuple):
    # a modality in a sample, with named fields - used by the sampling API for returned samples

    modality_type: int | str
    tensor: Float['...'] | Int['...']
    loss_weight: ItemLossWeight | None = None

ModalitySampleItem = (
    Int[''] | Int['_'] | Float['...'] |
    tuple[int, Tensor] | tuple[str, Tensor] | ModalityItem |
    tuple[Int[''] | Int['_'], ItemLossWeight] | tuple[Float['...'], ItemLossWeight] |
    tuple[int, Tensor, ItemLossWeight] | tuple[str, Tensor, ItemLossWeight] |
    str | tuple[int] | tuple[str] | Chunk
)

ModalitySample = list[ModalitySampleItem]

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

def append_dims(t, ndims):
    return t.reshape(*t.shape, *((1,) * ndims))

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

    if isinstance(noise_dist, Distribution) and len(noise_dist.event_shape) > 0 and channel_first:
        ch_dim = 1 if batched else 0
        cl = latent.movedim(ch_dim, -1)
        return sample_modality_noise(noise_dist, tuple(cl.shape), cl.device, cl.dtype).movedim(-1, ch_dim)

    return sample_modality_noise(noise_dist, tuple(latent.shape), latent.device, latent.dtype)

def _scatter_custom_times(
    sampled: Tensor,
    slots: tuple[tuple[int, Tensor | slice, int], ...] | list[tuple[int, Tensor | slice, int]],
    model,
    device
) -> Tensor:
    flat_sampled = sampled.view(-1)
    for mtype, sel, n in slots:
        t_vals = sample_modality_times(model.get_modality_info(mtype).time_dist, (n,), device)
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
            if exists(model.get_modality_info(mtype).time_dist):
                by_type[mtype].append(b * max_m + m)

    slots = [
        (mtype, sl if exists(sl := _constant_step_slice(flat)) else tensor(flat, device = device, dtype = torch.long), len(flat))
        for mtype, flat in by_type.items()
    ]
    sampled = _scatter_custom_times(torch.rand((batch, max_m), device = device, dtype = torch.float32), slots, model, device)

    if block_causal or max_m == 1:
        return sampled

    rand_num = torch.floor(torch.rand((batch, 1), device = device, dtype = torch.float32) * num_modalities.float().unsqueeze(1))
    prev_decoded = torch.arange(max_m, device = device).unsqueeze(0) < rand_num
    return torch.where(prev_decoded, 0.5, sampled)

def _lerp(noise: Tensor, x: Tensor, t: Tensor) -> Tensor:
    return torch.lerp(noise, x, t) if (t.dtype == x.dtype and noise.dtype == x.dtype) else (x * t + noise * (1. - t))

def _noise_flow(
    latent: Tensor,
    t: Tensor,
    noise_dist: Distribution | Callable | None = None,
    *,
    channel_first: bool = False,
    batched: bool = True,
    noise: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    # sample (or reuse) noise, flow target (x - noise), and interpolated latent

    if not exists(noise):
        noise = sample_modality_noise_like(noise_dist, latent, channel_first = channel_first, batched = batched)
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
    withheld_mask: Tensor | None = None
) -> NoisedModality:
    return noise_modality_dual(
        latent, base_times, t_scale, lengths, modality_type, dual_ctx,
        sample_times_fn = partial(sample_modality_times, mod.time_dist),
        noise_flow_fn = partial(_noise_flow, noise_dist = mod.noise_dist, channel_first = channel_first, batched = batched),
        per_token = _is_shape_preserving_proj(mod.latent_to_model),
        channel_first = channel_first, batched = batched, flat_packed = flat_packed,
        repeat_idx = repeat_idx, withheld_mask = withheld_mask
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

def _fast_latent_to_model(fn: nn.Module, x: Tensor, channel_first: bool, *, is_flat: bool) -> Tensor:
    # bypass einops Rearrange wrapper for default unhooked Linear / Identity projections

    if _is_unhooked(fn):
        if type(fn) is nn.Identity:
            return x
        if type(fn) is nn.Linear:
            return F.linear(x, fn.weight, fn.bias)
        if channel_first and type(fn) is nn.Sequential and len(fn) == 2 and _is_rearrange(fn[0], 'b d ... -> b ... d') and _is_unhooked(fn[0]):
            proj = fn[1]
            if _is_unhooked(proj):
                xt = x.T if is_flat else x.movedim(1, -1)
                if type(proj) is nn.Linear:
                    return F.linear(xt, proj.weight, proj.bias)
                if type(proj) is nn.Identity:
                    return xt

    if is_flat:
        return fn(x.unsqueeze(0))[0] if channel_first else fn(x)
    return fn(x)

def _fast_model_to_latent(fn: nn.Module, x: Tensor, channel_first: bool, *, is_flat: bool) -> Tensor:
    # bypass einops Rearrange wrapper for default unhooked Linear / Identity projections

    if _is_unhooked(fn):
        if type(fn) is nn.Identity:
            return x
        if type(fn) is nn.Linear:
            return F.linear(x, fn.weight, fn.bias)
        if channel_first and type(fn) is nn.Sequential and len(fn) == 2 and _is_rearrange(fn[1], 'b ... d -> b d ...') and _is_unhooked(fn[1]):
            proj = fn[0]
            if _is_unhooked(proj):
                if type(proj) is nn.Linear:
                    out = F.linear(x, proj.weight, proj.bias)
                    return out.T if is_flat else out.movedim(-1, 1)
                if type(proj) is nn.Identity:
                    return x.T if is_flat else x.movedim(-1, 1)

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

@dataclass(eq = False)
class ModalityRecord:
    batch_index: int
    modality_type: int
    tensor: Tensor
    _times: Tensor
    modality_index: int
    scatter_offset: int
    length: int
    axial_shape: tuple[int, ...]
    loss_weight: float | Tensor = 1.0
    not_attended: bool = False
    enc_length: int = -1

    @property
    def time(self) -> Tensor:
        return self._times[self.batch_index, self.modality_index]

class TextItem(NamedTuple):
    # a text chunk in a sample, normalized to its loss weight and whether it is attended to

    tensor: Int['n']
    loss_weight: ItemLossWeight = 1.0
    not_attended: bool = False

# one item in a sample, either a text chunk or a modality record - dispatched on `isinstance`

ScanItem = TextItem | ModalityRecord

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

def parse_modality_item(item) -> ParsedItem:
    # normalize one batch item to its kind, tensor (warding a lone zero-dim text token to length 1),
    # modality type and trailing loss weight spec - a number or a per-token tensor / list when given

    def ward_scalar(tensor):
        return rearrange(tensor, '-> 1') if is_int_tensor(tensor) and tensor.ndim == 0 else tensor

    if isinstance(item, tuple):
        assert len(item) >= 1, 'empty tuple is not a valid modality sample item'
        first, *rest = item

        if (isinstance(first, int) and not isinstance(first, bool)) or isinstance(first, str):
            # (modality_key, tensor[, loss_weight])

            assert len(rest) >= 1, f'modality tuple ({first!r},) is missing its tensor'
            tensor, weight = rest[0], rest[1] if len(rest) > 1 else None
            return ParsedItem('modality', ward_scalar(tensor), first, weight)

        # (tensor[, loss_weight])

        weight = rest[0] if rest else None
        kind = 'text' if is_int_tensor(first) else 'modality'
        return ParsedItem(kind, ward_scalar(first), 0 if kind == 'modality' else None, weight)

    kind = 'text' if is_int_tensor(item) else 'modality'
    return ParsedItem(kind, ward_scalar(item), 0 if kind == 'modality' else None, None)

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

    if not exists(spec):
        return 1.0, False

    if spec is True:
        return 1.0, False

    if spec is False:
        return 0.0, True

    if isinstance(spec, (int, float)):
        assert not isinstance(spec, bool)
        return float(spec), False

    if isinstance(spec, (list, tuple)):
        if all(isinstance(x, (int, float, bool)) for x in spec):
            spec = tensor(spec, dtype = torch.float32)
        else:
            spec = tensor(spec)

    if is_tensor(spec):
        assert spec.dtype == torch.bool or spec.is_floating_point(), f'per-token loss weights must be Bool or Float, received {spec.dtype}'
        return spec.float().reshape(-1), False

    raise AssertionError(f'invalid loss weight for a sample item - must be a bool, number, or a Bool / Float tensor or list over the item tokens, received {spec}')

def weight_is_zero(weight: ItemLossWeight) -> bool:
    if is_tensor(weight):
        return not bool(weight.any())
    return weight == 0.0

def is_withheld(weight: ItemLossWeight, not_attended: bool) -> bool:
    # an item with a zero (or absent) loss weight - attended to or not - contributes no loss

    return not_attended or weight_is_zero(weight)

def validate_modality(modality_tensor: Tensor, modality_type: int, model) -> None:
    # check the modality sample against the modality info for that type

    assert 0 <= modality_type < model.num_modalities, f'received a modality index that is out of range. only {model.num_modalities} modalities specified'

    mod = model.get_modality_info(modality_type)
    channel_dim = 0 if mod.channel_first_latent else -1

    assert mod.dim_latent == modality_tensor.shape[channel_dim], f'mismatch for modality latent dimension - expected {mod.dim_latent} but received {modality_tensor.shape[channel_dim]} - modality shape is {tuple(modality_tensor.shape)}, perhaps you need to set `channel_first_latent` to the correct value'
    assert not exists(mod.num_dim) or mod.num_dim == (len(modality_tensor.shape) - 1), f'mismatch for modality number of dimensions - expected {mod.num_dim} but received {len(modality_tensor.shape) - 1} {modality_tensor.shape}'

def model_to_pred_flow(batch_index, start_index, modality_length, unpack_fn):
    # for parsing out the predicted flow from the flattened sequence of tokens coming out of the transformer

    def inner(embed: Float['b n d'], need_splice = True) -> Float['...']:
        embed = embed[batch_index]

        if need_splice:
            if embed.shape[0] < (start_index + modality_length):
                embed = embed[-modality_length:]
            else:
                embed = embed[start_index:(start_index + modality_length)]

        embed = unpack_fn(embed)
        return embed

    return inner

def weighted_token_loss(token_loss: Tensor, weights = None, channel_first = False) -> Tensor:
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

def get_recon_loss_lazy(noised, clean, times, shape, start, end, slice_, weights = None, channel_first = False):
    def inner(pred_flow):
        noised_instance = slice_(noised, start, end)
        clean_instance = slice_(clean, start, end)
        if exists(shape):
            noised_instance = noised_instance.reshape(shape)
            clean_instance = clean_instance.reshape(shape)
        t = times.time if isinstance(times, ModalityRecord) else times
        return get_recon_loss(noised_instance, t, clean_instance, weights, channel_first)(pred_flow)

    return inner

def _slice_identity(t: Tensor, _start: int, _end: int) -> Tensor:
    return t

def _slice_dim0_index(t: Tensor, idx: int, _end: int) -> Tensor:
    return t[idx]

def _gather_record_times(records: list[ModalityRecord], device) -> Tensor:
    # gather per-record times in one zero-copy slice when regular, else index_select

    times = records[0]._times
    stride = times.shape[-1]
    flat = times.reshape(-1)
    idx = [r.batch_index * stride + r.modality_index for r in records]
    sl = _constant_step_slice(idx)
    out = flat[sl] if exists(sl) else flat.index_select(0, tensor(idx, device = flat.device, dtype = torch.long))
    return _to_device(out, device)

def group_records_by_shape(records) -> dict[tuple[int, ...], list[ModalityRecord]]:
    shape_groups = defaultdict(list)

    for record in records:
        shape_groups[record.axial_shape].append(record)

    return shape_groups

def scan_batch_for_structure(
    modalities: list[ModalitySample],
    times,
    model
) -> tuple[list[ModalityRecord], list[list[ScanItem]]]:
    # shared pass 1 - walk each sample for structure only, no gpu allocations in the hot path.
    # offsets, meta tokens and positions cannot be computed here: they depend on the modality
    # token lengths *after* the `latent_to_model` projection, which may downsample (unet style
    # encoders) - so they are computed in `assemble_batch` once the projection is done

    sample_items = []
    modality_records = []

    for batch_index, batch_modalities in enumerate(modalities):

        items: list[ScanItem] = []
        modality_index = 0

        for modality in batch_modalities:
            parsed = parse_modality_item(modality)
            loss_weight, not_attended = normalize_item_spec(parsed.loss_weight)

            # handle text

            if parsed.kind == 'text':
                chunk = parsed.tensor

                assert chunk.ndim == 1 and is_int_tensor(chunk)

                if is_tensor(loss_weight):
                    assert loss_weight.numel() == chunk.shape[0], f'per-token loss weights must match the number of text tokens ({chunk.shape[0]}), received {loss_weight.numel()}'

                items.append(TextItem(chunk, loss_weight, not_attended))
                continue

            if isinstance(parsed.modality_type, str):
                raise AssertionError(f'unknown modality {parsed.modality_type!r} - register named modalities via `modalities`')

            # otherwise handle a modality
            # each modality instance gets its own noise level, indexed by its position in the sample

            modality_tensor = parsed.tensor
            modality_type = parsed.modality_type

            validate_modality(modality_tensor, modality_type, model)

            mod = model.get_modality_info(modality_type)

            axial_shape = modality_tensor.shape[1:] if mod.channel_first_latent else modality_tensor.shape[:-1]
            modality_length = math.prod(axial_shape)

            record = ModalityRecord(batch_index, modality_type, modality_tensor, times, modality_index, -1, modality_length, axial_shape, loss_weight, not_attended, modality_length)
            modality_index += 1

            modality_records.append(record)
            items.append(record)

        sample_items.append(items)

    return modality_records, sample_items

def get_cached_meta_tokens(model, device, shape_str, modality_type):
    # the constant [meta] [shape] [som] [eom] token tensors for a modality type + shape
    # string, LRU-cached per model + device (built once, not on every call)

    def build():
        with cached_tensor_context():
            tensor_ = partial(tensor, device = device)
            mod = model.get_modality_info(modality_type)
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
        mod = model.get_modality_info(modality_type)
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

def _get_cached_meta_pair(model, device, axial_shape: tuple[int, ...], modality_type: int) -> tuple[Tensor, Tensor]:
    # merged (prefix_tensor, eom_tensor) on device - halves meta chunk count in assemble_batch

    def build():
        prefix_arr, eom_id = _get_cached_meta_ints(model, axial_shape, modality_type)
        with cached_tensor_context():
            return (
                tensor(prefix_arr, device = device, dtype = torch.long),
                tensor([eom_id], device = device, dtype = torch.long)
            )

    return cached_value(model, '_modality_meta_cache', ('pair', device_key(device), axial_shape, modality_type), build)

def assemble_batch(
    sample_items: list[list[ScanItem]],
    model,
    device,
    *,
    need_axial_pos_emb,
    return_embed
):
    # pass 2 - walk each sample again to compute the token offsets, meta tokens, positions
    # and axial positional embedding bookkeeping. the modality lengths and shapes used here
    # are the *projected* ones (updated on the records by the processing step), which for
    # downsampling (unet style) encoders differ from the raw input shapes

    text_chunks = [] # per sample, list of (offset, int tensor) to be scattered into the text buffer
    modality_positions = []
    modality_pos_emb = []
    weight_chunks = [] # per sample, list of (start, end, loss weight) spanning the text buffer
    excluded_spans = [] # per sample, list of (start, end) buffer spans not attended to
    pos_emb_max_axial_dims: dict[int, list[Tensor]] = defaultdict(list)

    total_lens = []

    for batch_index, items in enumerate(sample_items):

        offset = 0
        sample_text_chunks = []
        sample_modality_positions = []
        sample_modality_pos_emb = []
        sample_weight_chunks = []
        sample_excluded_spans = []

        for item in items:

            if isinstance(item, TextItem):
                chunk, weight, not_attended = item.tensor, item.loss_weight, item.not_attended

                sample_text_chunks.append((offset, chunk))

                if not_attended or is_tensor(weight) or weight != 1.0:
                    sample_weight_chunks.append((offset, offset + chunk.shape[0], 0. if not_attended else weight))

                offset += chunk.shape[0]

                if not_attended:
                    sample_excluded_spans.append((offset - chunk.shape[0], offset))

                if need_axial_pos_emb:
                    sample_modality_pos_emb.append(('zeros', chunk.shape[0]))

                continue

            # otherwise a modality instance

            record: ModalityRecord = item
            mod = model.get_modality_info(record.modality_type)

            precede_modality_tokens = succeed_modality_tokens = 0

            if not return_embed:
                # add the [meta] [shape] [som] ... [eom] tokens as two merged chunks

                prefix_tensor, eom_tensor = _get_cached_meta_pair(model, device, record.axial_shape, record.modality_type)

                precede_modality_tokens = prefix_tensor.shape[0]
                succeed_modality_tokens = 1

                sample_text_chunks.append((offset, prefix_tensor))
                sample_text_chunks.append((offset + precede_modality_tokens + record.length, eom_tensor))

            scatter_offset = offset + precede_modality_tokens
            record.scatter_offset = scatter_offset

            sample_modality_positions.append((record.modality_type, scatter_offset, record.length))

            # per-token loss weights cover the latent modality tokens; a scalar weight covers the whole
            # span (meta tokens included), and `not_attended` items are excluded entirely

            weight = record.loss_weight

            if is_tensor(weight):
                expected_len = record.enc_length if record.enc_length >= 0 else record.length
                assert weight.numel() == expected_len, f'per-token loss weights must match the number of modality tokens ({expected_len}), received {weight.numel()}'
            elif weight != 1.0:
                sample_weight_chunks.append((offset, offset + record.length + precede_modality_tokens + succeed_modality_tokens, weight))

            if record.not_attended:
                sample_excluded_spans.append((offset, offset + record.length + precede_modality_tokens + succeed_modality_tokens))

            # handle axial positional embedding

            if need_axial_pos_emb:

                if exists(mod.pos_emb_mlp):
                    pos_emb_max_axial_dims[record.modality_type].append(tensor(record.axial_shape))
                    sample_modality_pos_emb.append((record.modality_type, record.axial_shape, (precede_modality_tokens, succeed_modality_tokens)))

                else:
                    sample_modality_pos_emb.append(('zeros', precede_modality_tokens + record.length + succeed_modality_tokens))

            offset += record.length + precede_modality_tokens + succeed_modality_tokens

        total_lens.append(offset)
        text_chunks.append(sample_text_chunks)
        modality_positions.append(sample_modality_positions)
        weight_chunks.append(sample_weight_chunks)
        excluded_spans.append(sample_excluded_spans)

        if need_axial_pos_emb:
            modality_pos_emb.append(sample_modality_pos_emb)

    return text_chunks, modality_positions, modality_pos_emb, pos_emb_max_axial_dims, total_lens, weight_chunks, excluded_spans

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

    is_ex = excluded_spans_to_mask(excluded_spans, seq_len, noisy_len, seq = seq)
    if exists(is_ex):
        # excluded queries keep self-diagonal so softmax never sees an all-False row
        mask = (mask & ~(is_ex.unsqueeze(2) | is_ex.unsqueeze(1))) | (is_ex.unsqueeze(2) & eye)

    return mask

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
    dual_ctx: DualTimestepContext | None = None
) -> ProcessedModalityBatch:

    # reference implementation, mirroring the original per-instance loop in `Transfusion.forward`

    device = model.device
    dim = model.dim
    use_bc = block_causal and return_loss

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
    has_any_noisy = False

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
                zeros = torch.zeros(text_length, dim, device = device)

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

            mod = model.get_modality_info(modality_type)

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

            if return_loss and (not use_bc or participates_in_loss):
                withheld_mask = torch.ones(1, device = device, dtype = torch.bool) if (not participates_in_loss and exists(dual_ctx)) else None
                nm = noise_modality(
                    clean_latent, modality_time.reshape(1), modality_time, enc_length,
                    modality_type, mod, dual_ctx, channel_first = mod.channel_first_latent, batched = False,
                    withheld_mask = withheld_mask
                )
                noised_modality = nm.noised

                if not use_bc:
                    modality_tensor = noised_modality

                # items with a zero (or absent) loss weight - attended to, but no loss

                if participates_in_loss:
                    flows[modality_type].append(nm.flow)
                    weight_dev = weight.to(device = device, dtype = torch.float) if is_tensor(weight) else weight
                    flow_weights[modality_type].append(weight_dev)
                    get_recon_losses[modality_type].append(get_recon_loss(noised_modality, nm.t_scale, clean_latent, weight_dev, mod.channel_first_latent))
                    if model.model_output_clean:
                        to_flows[modality_type].append(partial(clean_to_flow, noised = noised_modality, times = nm.t_scale, eps = model.eps))

            # go through maybe encoder (clean/context stream in block_causal, noised stream otherwise)

            if use_bc and exists(context_times):
                ctx_t = context_times[batch_index, curr_modality_index]
                ctx_noise = sample_modality_noise_like(mod.noise_dist, clean_latent, channel_first = mod.channel_first_latent, batched = False)
                modality_tensor = _lerp(ctx_noise, clean_latent, ctx_t)

            modality_tensor = add_temp_batch_dim(mod.latent_to_model)(modality_tensor)

            # gather the modality length

            modality_shape_tuple = modality_tensor.shape[:-1]
            modality_length = math.prod(modality_shape_tuple)

            if exists(nm) and exists(nm.dual):
                is_dual_active = exists(dual_ctx) and dual_ctx.is_active(modality_type)
                naive_dual_meta[(batch_index, curr_modality_index)] = reconcile_projected_dual(nm, modality_length, is_dual_active)

            text_tensor = torch.full((modality_length,), model.ignore_index, device = device) # text is all ignore_index here, so text labels are not learned on

            # only add modality meta information when not returning embedding, which only occurs when sampling modality

            succeed_modality_tokens = precede_modality_tokens = 0

            if not return_embed:
                # add the [som] and [eom] tokens for the modality type

                som_id, eom_id = mod.som_id, mod.eom_id

                # start by just storing the token length of the modality

                modality_shape_str = join([*map(str, modality_shape_tuple)], ',')
                modality_meta_info = model.char_tokenizer(modality_shape_str, device = device)

                precede_modality_tokens = len(modality_meta_info) + 2
                succeed_modality_tokens = 1

                text_tensor = cat((
                    tensor_([model.meta_id]),
                    modality_meta_info,
                    tensor_([som_id]),
                    text_tensor,
                    tensor_([eom_id])
                ))

            clean_scatter_offset = offset + precede_modality_tokens
            batch_modality_positions.append((modality_type, clean_scatter_offset, modality_length)) # offset + preceding meta tag length (which includes the modality start token)

            # store parsing out back to shape

            modality_tensor, unpack_modality_shape = pack_with_inverse(modality_tensor, '* d')

            if use_bc and participates_in_loss:
                pred_proj = add_temp_batch_dim(mod.latent_to_model)(noised_modality)
                pred_proj, pred_unpack = pack_with_inverse(pred_proj, '* d')
                pred_offset = noisy_offset

                batch_noisy_tokens.append(pred_proj)
                batch_noisy_blocks.append((clean_scatter_offset, noisy_offset, modality_length, curr_modality_index))
                noisy_offset += modality_length
                has_any_noisy = True

                if need_axial_pos_emb:
                    noisy_pe = (modality_type, modality_shape_tuple, (0, 0)) if exists(mod.pos_emb_mlp) else torch.zeros(modality_length, dim, device = device)
                    batch_noisy_pos_emb.append(noisy_pe)
            else:
                pred_unpack, pred_offset = unpack_modality_shape, clean_scatter_offset

            if not return_loss or participates_in_loss:
                inverse_fn = model_to_pred_flow(batch_index, pred_offset, modality_length, pred_unpack)
                get_pred_flows[modality_type].append(inverse_fn)

            # the whole span (meta tokens included) is not attended and has no loss when excluded

            if not_attended:
                batch_excluded_spans.append((offset, offset + modality_length + precede_modality_tokens + succeed_modality_tokens))

            if not is_tensor(weight) and weight != 1.0:
                batch_weight_chunks.append((offset, offset + modality_length + precede_modality_tokens + succeed_modality_tokens, weight))

            # increment offset

            item_end = offset + modality_length + precede_modality_tokens + succeed_modality_tokens
            batch_item_spans.append(('modality', curr_modality_index, offset, clean_scatter_offset, item_end, modality_length))
            offset = item_end # +2 due to [som] and [eom] - then account for meta start id and modality shape information (or eventually any meta information about modality)

            modality_tensor = pad_at_dim(modality_tensor, (precede_modality_tokens, succeed_modality_tokens), dim = -2)

            batch_modality_tokens.append(modality_tensor)

            batch_text.append(text_tensor)

            # handle axial positional embedding

            if need_axial_pos_emb:

                if exists(mod.pos_emb_mlp):
                    pos_emb_max_axial_dims[modality_type].append(tensor(modality_shape_tuple))
                    pos_emb = (modality_type, modality_shape_tuple, (precede_modality_tokens, succeed_modality_tokens))

                else:
                    pos_emb = torch.zeros(text_tensor.shape[0], dim, device = device)

                batch_modality_pos_emb.append(pos_emb)

        text.append(cat(batch_text) if batch_text else torch.empty((0,), device = device, dtype = torch.long))

        if need_axial_pos_emb:
            modality_pos_emb.append(batch_modality_pos_emb if batch_modality_pos_emb else [torch.zeros(0, dim, device = device)])

        modality_tokens.append(cat(batch_modality_tokens) if batch_modality_tokens else torch.zeros(0, dim, device = device))
        modality_positions.append(batch_modality_positions)
        weight_chunks.append(batch_weight_chunks)
        excluded_spans.append(batch_excluded_spans)
        sample_item_spans.append(batch_item_spans)
        sample_total_lens.append(offset)

        if use_bc:
            noisy_tokens_list.append(cat(batch_noisy_tokens) if batch_noisy_tokens else torch.zeros(0, dim, device = device))
            noisy_blocks_list.append(batch_noisy_blocks)

            if need_axial_pos_emb:
                noisy_pos_emb_list.append(batch_noisy_pos_emb if batch_noisy_pos_emb else [torch.zeros(0, dim, device = device)])

    total_tokens = sum([t.numel() for t in text]) if return_loss else None

    if text:
        text = pad_sequence(text, value = model.ignore_index)
        modality_tokens = pad_sequence(modality_tokens, dim = -2, value = 0.)
    else:
        text = torch.empty((0, 0), device = device, dtype = torch.long)
        modality_tokens = torch.zeros((0, 0, dim), device = device)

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
        to_flows = to_flows if (model.model_output_clean and return_loss) else None
    )

class ProcessedRecord(NamedTuple):
    group_packed: Tensor # contiguous (group_tokens, dim) owned by the group
    packed_start: int
    packed_end: int
    clean: Tensor | None
    noised: Tensor | None
    flow: Tensor | None
    shape: tuple[int, ...] | None # original tensor shape, for reshaping flat slices back
    start: int | None
    end: int | None
    slice_: Callable | None # token-axis slicing function of the group tensors
    record: ModalityRecord

class ProcessedTypeOutput(NamedTuple):
    by_record: dict[ModalityRecord, ProcessedRecord]
    packed_groups: list[tuple[list[ModalityRecord], Tensor]]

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

def _slice_flat_cf(t: Tensor, start: int, end: int) -> Tensor:
    return t[:, start:end]

def _slice_flat_cl(t: Tensor, start: int, end: int) -> Tensor:
    return t[start:end]

def process_type_flat(records: list[ModalityRecord], model, dim, return_loss) -> ProcessedTypeOutput:
    # process all instances of one modality type (of any shapes) as a single flat tensor:
    # one random noise, one noising, one latent projection for the whole type. the projected
    # tensor is always (S, d), while for channel first the noise / noised / flow live in (c, S).
    # flow targets are split in one C++ op and recon closures slice lazily.

    mod = model.get_modality_info(records[0].modality_type)
    channel_first = mod.channel_first_latent

    if (
        not latent_projection_is_linear(mod.latent_to_model, expected_rearrange = 'b d ... -> b ... d') or
        not _noise_dist_allows_flat(mod.noise_dist)
    ):
        # the projection or noise distribution mixes tokens across the concatenation boundary,
        # so the flat path is not applicable - process each instance directly

        by_rec = {}
        groups = []
        for record in records:
            pr, packed = process_instance(record, model, dim, return_loss)
            by_rec[record] = pr
            groups.append(([record], packed))
        return ProcessedTypeOutput(by_rec, groups)

    # flatten each instance to its token sequence first - (length, d) for channel last,
    # (c, length) for channel first - then concatenate along the token axis

    if channel_first:
        flat_list = [r.tensor.reshape(r.tensor.shape[0], r.length) for r in records]
    else:
        flat_list = [r.tensor.reshape(r.length, r.tensor.shape[-1]) for r in records]

    combined = flat_list[0] if len(flat_list) == 1 else cat(flat_list, dim = 1 if channel_first else 0)
    lengths = tuple(r.length for r in records)

    if return_loss:
        times_ = _gather_record_times(records, combined.device)

        if all(length == lengths[0] for length in lengths):
            flat_times = times_.unsqueeze(-1).expand(-1, lengths[0])
        else:
            repeat_key = (device_key(combined.device), lengths)
            def build_repeat_idx():
                with cached_tensor_context():
                    return _to_device(_repeat_index_tensor(lengths), combined.device)
            repeat_idx = get_lru_cache(model, '_flat_repeat_idx_cache', max_size = 128).get_or_build(repeat_key, build_repeat_idx)
            flat_times = times_.index_select(0, repeat_idx)

        flat_times = flat_times.reshape(1, -1) if channel_first else flat_times.reshape(-1, 1)

        _, flow, noised = _noise_flow(combined, flat_times, mod.noise_dist, channel_first = channel_first, batched = False)
        flow_slices = (flow,) if len(records) == 1 else flow.split(lengths, dim = 1 if channel_first else 0)
    else:
        noised = combined
        flow = flow_slices = None

    projected = _fast_latent_to_model(mod.latent_to_model, noised, channel_first, is_flat = True)
    group_packed = projected.reshape(-1, dim)

    slice_ = _slice_flat_cf if channel_first else _slice_flat_cl
    processed_by_record = {}
    offset = 0

    for ind, record in enumerate(records):
        start, end = offset, offset + record.length
        offset = end

        if return_loss:
            processed_by_record[record] = ProcessedRecord(
                group_packed, start, end,
                combined, noised, flow_slices[ind].reshape(record.tensor.shape), record.tensor.shape, start, end, slice_, record
            )
        else:
            processed_by_record[record] = ProcessedRecord(
                group_packed, start, end,
                None, None, None, None, None, None, None, record
            )

    return ProcessedTypeOutput(processed_by_record, [(records, group_packed)])

def process_group_stacked(shape_records: list[ModalityRecord], model, dim, return_loss) -> ProcessedTypeOutput:
    # process a group of 2+ same-shaped instances with one batched noise, noising and projection

    stacked = stack([record.tensor for record in shape_records])
    mod = model.get_modality_info(shape_records[0].modality_type)
    cf = mod.channel_first_latent

    if return_loss:
        times_ = _gather_record_times(shape_records, stacked.device)
        padded_times = append_dims(times_, stacked.ndim - 1)

        _, flow, noised = _noise_flow(stacked, padded_times, mod.noise_dist, channel_first = cf, batched = True)
        flow_slices = flow.unbind(0)
    else:
        noised = stacked
        flow_slices = None

    projected = _fast_latent_to_model(mod.latent_to_model, noised, cf, is_flat = False)

    # the projection may downsample (unet style encoders) - the token length and axial
    # shape used for positions and the meta shape string are the *projected* ones

    proj_axial = tuple(projected.shape[1:-1])
    proj_len = math.prod(proj_axial)
    group_packed = projected.reshape(-1, dim)

    processed_by_record = {}

    for ind, record in enumerate(shape_records):
        record.length = proj_len
        record.axial_shape = proj_axial
        p_start = ind * proj_len
        p_end = p_start + proj_len

        if return_loss:
            processed_by_record[record] = ProcessedRecord(
                group_packed, p_start, p_end,
                stacked, noised, flow_slices[ind], None, ind, ind + 1, _slice_dim0_index, record
            )
        else:
            processed_by_record[record] = ProcessedRecord(
                group_packed, p_start, p_end,
                None, None, None, None, None, None, None, record
            )

    return ProcessedTypeOutput(processed_by_record, [(shape_records, group_packed)])

def process_instance(record: ModalityRecord, model, dim, return_loss) -> tuple[ProcessedRecord, Tensor]:
    # process a single instance directly - a stack or cat would be a wasted copy

    mod = model.get_modality_info(record.modality_type)
    cf = mod.channel_first_latent

    if return_loss:
        _, flow, noised = _noise_flow(record.tensor, record.time, mod.noise_dist, channel_first = cf, batched = False)
    else:
        noised = record.tensor
        flow = None

    projected = _fast_latent_to_model(mod.latent_to_model, noised.unsqueeze(0), cf, is_flat = False)[0]

    # the projection may downsample (unet style encoders) - the token length and axial
    # shape used for positions and the meta shape string are the *projected* ones

    proj_axial = tuple(projected.shape[:-1])
    proj_len = math.prod(proj_axial)
    record.length = proj_len
    record.axial_shape = proj_axial

    packed = projected.reshape(proj_len, dim)

    if return_loss:
        return ProcessedRecord(packed, 0, proj_len, record.tensor, noised, flow, None, None, None, None, record), packed

    return ProcessedRecord(packed, 0, proj_len, None, None, None, None, None, None, None, record), packed

def build_record_closures(
    records: list[ModalityRecord],
    processed_by_record: dict[ModalityRecord, ProcessedRecord],
    model,
    dim,
    modality_type,
    return_loss,
    flows,
    get_pred_flows,
    get_recon_losses,
    flow_weights,
    to_flows
):
    # build the flow extraction functions and loss closures in scan order, so per type lists stay aligned

    channel_first = model.get_modality_info(modality_type).channel_first_latent
    device = model.device
    type_pred_flows = get_pred_flows[modality_type]
    type_flows = flows[modality_type]
    type_flow_weights = flow_weights[modality_type]
    type_recon_losses = get_recon_losses[modality_type]
    type_to_flows = to_flows[modality_type]

    for record in records:

        # items with a zero (or absent) loss weight - attended to or not - are excluded
        # from flow targets, pred flow closures and recon losses

        if return_loss and is_withheld(record.loss_weight, record.not_attended):
            continue

        processed = processed_by_record[record]

        # packing and unpacking a modality is a plain reshape - no per instance pack needed

        def unpack_fn(embed, shape = record.axial_shape, dim_ = dim):
            return embed.reshape(*shape, dim_)

        inverse_fn = model_to_pred_flow(record.batch_index, record.scatter_offset, record.length, unpack_fn)

        type_pred_flows.append(inverse_fn)

        if return_loss:
            type_flows.append(processed.flow)

            weight = record.loss_weight.to(device = device, dtype = torch.float) if is_tensor(record.loss_weight) else record.loss_weight
            type_flow_weights.append(weight)

            if model.model_output_clean:
                noised = processed.slice_(processed.noised, processed.start, processed.end) if exists(processed.slice_) else processed.noised
                noised = noised.reshape(processed.shape) if exists(processed.shape) else noised
                type_to_flows.append(partial(clean_to_flow, noised = noised, times = record.time, eps = model.eps))

            if exists(processed.slice_):
                # group-style processing: slice noised / clean & time lazily only if recon loss is invoked

                type_recon_losses.append(get_recon_loss_lazy(
                    processed.noised, processed.clean, processed.record,
                    processed.shape, processed.start, processed.end, processed.slice_, weight, channel_first
                ))
            else:
                type_recon_losses.append(get_recon_loss_lazy(
                    processed.noised, processed.clean, processed.record,
                    None, 0, 0, _slice_identity, weight, channel_first
                ))

def process_type_grouped(records: list[ModalityRecord], model, dim, return_loss) -> ProcessedTypeOutput:
    # process each (type, shape) group of 2+ instances with one batched noise, noising and
    # projection, and each singleton group per-instance

    processed_by_record = {}
    packed_groups: list[tuple[list[ModalityRecord], Tensor]] = []

    for shape_records in group_records_by_shape(records).values():

        if len(shape_records) > 1:
            out = process_group_stacked(shape_records, model, dim, return_loss)
            processed_by_record.update(out.by_record)
            packed_groups.extend(out.packed_groups)
        else:
            pr, packed = process_instance(shape_records[0], model, dim, return_loss)
            processed_by_record[shape_records[0]] = pr
            packed_groups.append((shape_records, packed))

    return ProcessedTypeOutput(processed_by_record, packed_groups)

def process_type_hybrid(records: list[ModalityRecord], model, dim, return_loss) -> ProcessedTypeOutput:
    # best of both: same (type, shape) groups of 2+ are processed with one batched noise /
    # noising / projection (no concatenation copies), while all singleton groups of a type are
    # collected and processed together with the flat path (one noise / noising / projection
    # for the whole set) instead of per-instance.

    processed_by_record = {}
    packed_groups: list[tuple[list[ModalityRecord], Tensor]] = []

    shape_groups = group_records_by_shape(records)
    singleton_records = []

    for shape_records in shape_groups.values():
        if len(shape_records) > 1:
            out = process_group_stacked(shape_records, model, dim, return_loss)
            processed_by_record.update(out.by_record)
            packed_groups.extend(out.packed_groups)
        else:
            singleton_records.append(shape_records[0])

    if singleton_records:
        out = process_type_flat(singleton_records, model, dim, return_loss)
        processed_by_record.update(out.by_record)
        packed_groups.extend(out.packed_groups)

    return ProcessedTypeOutput(processed_by_record, packed_groups)

def _scatter_processed_batch(
    model,
    device,
    dim: int,
    batch: int,
    max_len: int,
    text_chunks: list[list[tuple[int, Tensor]]],
    packed_groups: list[tuple[list[ModalityRecord], Tensor]]
) -> tuple[Tensor, Tensor]:
    # bulk scatter text chunks and projected modality packs into padded buffers via
    # LRU-cached scatter indices and O(1) index_copy_ ops (replaces O(chunks + records) slice writes)

    if batch == 0:
        return (
            torch.empty((0, max_len), device = device, dtype = torch.long),
            torch.zeros((0, max_len, dim), device = device)
        )

    if not packed_groups and all(len(c) == 1 and c[0][0] == 0 and c[0][1].shape[0] == max_len for c in text_chunks):
        text_bufs = stack_to_device([c[0][1] for c in text_chunks], device)
        if text_bufs.dtype != torch.long:
            text_bufs = text_bufs.long()
        return text_bufs, torch.zeros((batch, max_len, dim), device = device)

    all_text_chunks: list[Tensor] = []
    text_spans: list[tuple[int, int]] = []

    for b, sample_chunks in enumerate(text_chunks):
        row = b * max_len
        for off, chunk in sample_chunks:
            ln = chunk.shape[0]
            if ln > 0:
                all_text_chunks.append(chunk)
                text_spans.append((row + off, ln))

    mod_packs: list[Tensor] = []
    mod_spans: list[tuple[int, int]] = []

    for grp_records, grp_packed in packed_groups:
        if grp_packed.shape[0] > 0:
            mod_packs.append(grp_packed)
            for rec in grp_records:
                if rec.length > 0:
                    mod_spans.append((rec.batch_index * max_len + rec.scatter_offset, rec.length))

    scatter_key = (device_key(device), batch, max_len, tuple(text_spans), tuple(mod_spans))

    def build_scatter_indices():
        arena = _DeviceArena()
        total_cells = batch * max_len
        text_slot = arena.stage(_from_long_array(_spans_to_index_array(text_spans, total_cells))) if text_spans else None
        mod_slot = arena.stage(_from_long_array(_spans_to_index_array(mod_spans, total_cells))) if mod_spans else None
        arena.commit(device)
        return _slot_val(text_slot), _slot_val(mod_slot)

    text_dest, mod_dest = get_lru_cache(model, '_scatter_idx_cache', max_size = 64).get_or_build(scatter_key, build_scatter_indices)

    text_bufs = torch.full((batch, max_len), model.ignore_index, device = device, dtype = torch.long)
    if all_text_chunks:
        catted_text = cat_to_device(all_text_chunks, 0, device)
        if catted_text.dtype != torch.long:
            catted_text = catted_text.long()
        text_bufs.view(-1).index_copy_(0, text_dest, catted_text)

    if mod_packs:
        all_mod = mod_packs[0] if len(mod_packs) == 1 else cat(mod_packs, dim = 0)
        modality_bufs = torch.zeros((batch, max_len, dim), device = device, dtype = all_mod.dtype)
        modality_bufs.view(-1, dim).index_copy_(0, mod_dest, all_mod)
    else:
        modality_bufs = torch.zeros((batch, max_len, dim), device = device)

    return text_bufs, modality_bufs

def _process_modality_batch_with(
    process_type_fn: Callable,
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool,
    block_causal: bool = False,
    context_times: Float['b m'] | None = None,
    dual_ctx: DualTimestepContext | None = None
) -> ProcessedModalityBatch:

    if block_causal or exists(context_times) or exists(dual_ctx):
        return process_modality_batch_naive(
            modalities,
            times,
            model,
            need_axial_pos_emb = need_axial_pos_emb,
            return_loss = return_loss,
            return_embed = return_embed,
            block_causal = block_causal,
            context_times = context_times,
            dual_ctx = dual_ctx
        )

    device = model.device
    dim = model.dim
    batch = len(modalities)

    modality_records, sample_items = scan_batch_for_structure(
        modalities,
        times,
        model
    )

    # pass 2 - group all modality instances by modality type and process in parallel:
    # one random noise, one noising operation, one latent to model projection per group
    # (or per type for the flat path)

    records_by_type = defaultdict(list)

    for record in modality_records:
        records_by_type[record.modality_type].append(record)

    flows = defaultdict(list)
    get_pred_flows: GetPredFlows = defaultdict(list)
    get_recon_losses = defaultdict(list)
    flow_weights = defaultdict(list)
    to_flows = defaultdict(list)

    processed_by_record = {}
    packed_groups: list[tuple[list[ModalityRecord], Tensor]] = []

    for modality_type, records in records_by_type.items():
        out = process_type_fn(records, model, dim, return_loss)
        processed_by_record.update(out.by_record)
        packed_groups.extend(out.packed_groups)

    # pass 3 - compute the token offsets, meta tokens and positions from the *projected*
    # modality lengths, then build the flow extraction functions and loss closures in scan
    # order, so per type lists stay aligned

    text_chunks, modality_positions, modality_pos_emb, pos_emb_max_axial_dims, total_lens, weight_chunks, excluded_spans = assemble_batch(
        sample_items,
        model,
        device,
        need_axial_pos_emb = need_axial_pos_emb,
        return_embed = return_embed
    )

    for modality_type, records in records_by_type.items():
        build_record_closures(records, processed_by_record, model, dim, modality_type, return_loss, flows, get_pred_flows, get_recon_losses, flow_weights, to_flows)

    # pass 4 - bulk scatter into pre-allocated buffers

    max_len = max(total_lens, default = 0)

    loss_weights = build_loss_weights(weight_chunks, batch, max_len, device) if return_loss else None
    excluded = build_excluded_spans(excluded_spans, device)

    text_bufs, modality_bufs = _scatter_processed_batch(
        model, device, dim, batch, max_len, text_chunks, packed_groups
    )

    total_tokens = sum(total_lens) if return_loss else None

    if not need_axial_pos_emb:
        modality_pos_emb = None

    return ProcessedModalityBatch(
        text = text_bufs,
        modality_tokens = modality_bufs,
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
        to_flows = to_flows if (model.model_output_clean and return_loss) else None
    )

def process_modality_batch(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool,
    block_causal: bool = False,
    context_times: Float['b m'] | None = None,
    dual_ctx: DualTimestepContext | None = None
) -> ProcessedModalityBatch:
    return _process_modality_batch_with(
        process_type_grouped,
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed,
        block_causal = block_causal,
        context_times = context_times,
        dual_ctx = dual_ctx
    )

def process_modality_batch_flat(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool,
    block_causal: bool = False,
    context_times: Float['b m'] | None = None,
    dual_ctx: DualTimestepContext | None = None
) -> ProcessedModalityBatch:

    # per modality type, concatenate all instances (of any shape) into one tensor along the
    # token axis, then process the whole type with a single random noise, single noising and
    # single latent projection. the noise, noising and projection are all elementwise / linear
    # over the last dim, so nothing about the grouping by shape helps - this drops the kernel
    # count per type from one-per-group to a small constant. for non-linear projections (conv /
    # unet style encoders) `process_type_flat` falls back to per-instance processing.

    return _process_modality_batch_with(
        process_type_flat,
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed,
        block_causal = block_causal,
        context_times = context_times,
        dual_ctx = dual_ctx
    )

def process_modality_batch_hybrid(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool,
    block_causal: bool = False,
    context_times: Float['b m'] | None = None,
    dual_ctx: DualTimestepContext | None = None
) -> ProcessedModalityBatch:
    return _process_modality_batch_with(
        process_type_hybrid,
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed,
        block_causal = block_causal,
        context_times = context_times,
        dual_ctx = dual_ctx
    )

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

    pos_emb_max_axial_dims = {mod_type: stack(sizes, dim = -1).amax(dim = -1) for mod_type, sizes in pos_emb_max_axial_dims.items()}
    factorized_pos_emb = {mod_type: model.get_modality_info(mod_type).pos_emb_mlp(max_size, return_factorized = True) for mod_type, max_size in pos_emb_max_axial_dims.items()}

    evaluated_pos_emb = []

    for batch_modality_pos_emb in modality_pos_emb:
        evaluated_batch_pos_emb = []

        for maybe_pos_emb_config in batch_modality_pos_emb:

            if is_tensor(maybe_pos_emb_config):
                evaluated_batch_pos_emb.append(maybe_pos_emb_config)
                continue

            if maybe_pos_emb_config[0] == 'zeros':
                _, length = maybe_pos_emb_config
                evaluated_batch_pos_emb.append(torch.zeros(length, dim, device = device))
                continue

            mod_type, mod_size, padding = maybe_pos_emb_config

            mod_info = model.get_modality_info(mod_type)
            mod_factorized_pos_emb = factorized_pos_emb[mod_type]

            mod_pos_emb = mod_info.pos_emb_mlp.combine_factorized(mod_factorized_pos_emb, mod_size, flatten = True)
            mod_pos_emb = pad_at_dim(mod_pos_emb, padding, dim = -2) # handle padding for preceding and succeeding meta tokens

            evaluated_batch_pos_emb.append(mod_pos_emb)

        evaluated_pos_emb.append(cat(evaluated_batch_pos_emb, dim = -2) if evaluated_batch_pos_emb else torch.zeros(0, dim, device = device))

    return pad_sequence(evaluated_pos_emb, dim = -2, value = 0.) if evaluated_pos_emb else torch.zeros((0, 0, dim), device = device)

# registry

PROCESSING_STRATEGIES = {
    'naive': process_modality_batch_naive,
    'grouped': process_modality_batch,
    'flat': process_modality_batch_flat,
    'hybrid': process_modality_batch_hybrid,
    'auto': None # set below once the auto router is defined
}

DEFAULT_PROCESSING_STRATEGY = 'auto'

# router - autodetect the fastest strategy for the batch structure at hand
# `'naive'` is excluded from routing: it is the reference baseline and never wins

ROUTING_CANDIDATES = ('grouped', 'flat', 'hybrid')

ROUTING_WARMUP = 1
ROUTING_ITERS = 3
ROUTING_MAX_CACHE = 64

def _sync_device(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()

def structure_signature(
    modalities: list[ModalitySample],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool
):
    # cheap pure-python pass over the batch, mirroring `scan_batch_for_structure`'s element
    # interpretation - yields the cache key for the routing decision

    type_shape_counts: dict[int, dict[tuple[int, ...], int]] = defaultdict(lambda: defaultdict(int))
    cf_flags = model.channel_first_latent
    total_tokens = 0

    for batch_modalities in modalities:
        for modality in batch_modalities:
            parsed = parse_modality_item(modality)

            if parsed.kind == 'text':
                total_tokens += parsed.tensor.shape[0]
                continue

            modality_type = parsed.modality_type
            assert isinstance(modality_type, int) and 0 <= modality_type < len(cf_flags), f'received a modality index that is out of range. only {len(cf_flags)} modalities specified'
            axial_shape = parsed.tensor.shape[1:] if cf_flags[modality_type] else parsed.tensor.shape[:-1]
            total_tokens += math.prod(axial_shape)
            type_shape_counts[modality_type][axial_shape] += 1

    structure = tuple(
        (modality_type, shape, count)
        for modality_type in sorted(type_shape_counts)
        for shape, count in sorted(type_shape_counts[modality_type].items())
    )

    model_sig = (
        id(model),
        tuple(
            latent_projection_is_linear(model.get_modality_info(m).latent_to_model, expected_rearrange = 'b d ... -> b ... d') and
            _noise_dist_allows_flat(model.get_modality_info(m).noise_dist)
            for m in range(len(cf_flags))
        ),
        tuple(cf_flags),
        tuple(model.dim_latents),
        model.model_output_clean,
        model.has_recon_loss
    )

    return (
        str(model.device),
        model.dim,
        len(modalities),
        total_tokens,
        need_axial_pos_emb,
        return_loss,
        return_embed,
        model_sig,
        structure
    )

class StrategyRouter:
    def __init__(
        self,
        candidates = ROUTING_CANDIDATES,
        warmup = ROUTING_WARMUP,
        iters = ROUTING_ITERS,
        max_cache = ROUTING_MAX_CACHE
    ):
        self.candidates = tuple(candidates)
        self.warmup = warmup
        self.iters = iters
        self.max_cache = max_cache
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def measure(self, modalities, times, model, *, need_axial_pos_emb, return_loss, return_embed):
        # time every candidate strategy on the actual batch and return the fastest

        device = model.device
        kwargs = dict(need_axial_pos_emb = need_axial_pos_emb, return_loss = return_loss, return_embed = return_embed)

        best = self.candidates[0]
        best_time = float('inf')

        with torch.no_grad():
            for name in self.candidates:
                fn = get_processing_strategy(name)

                for _ in range(self.warmup):
                    fn(modalities, times, model, **kwargs)

                samples = []

                for _ in range(self.iters):
                    _sync_device(device)
                    start = time.perf_counter()
                    fn(modalities, times, model, **kwargs)
                    _sync_device(device)
                    samples.append(time.perf_counter() - start)

                median_time = statistics.median(samples)

                if median_time < best_time:
                    best, best_time = name, median_time

        return best

    def route(self, modalities, times, model, *, need_axial_pos_emb, return_loss, return_embed):
        # pick the strategy for this batch - measured once per distinct batch structure, cached after

        key = structure_signature(
            modalities,
            model,
            need_axial_pos_emb = need_axial_pos_emb,
            return_loss = return_loss,
            return_embed = return_embed
        )

        if key in self.cache:
            return self.cache[key]

        if not key[-1]:
            # no modalities in the batch - every strategy is identical work, skip measuring
            strategy = 'hybrid'
        else:
            strategy = self.measure(
                modalities,
                times,
                model,
                need_axial_pos_emb = need_axial_pos_emb,
                return_loss = return_loss,
                return_embed = return_embed
            )

        self.cache[key] = strategy

        if len(self.cache) > self.max_cache:
            self.cache.pop(next(iter(self.cache))) # evict the oldest entry

        return strategy

ROUTER = StrategyRouter()

def process_modality_batch_auto(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool,
    block_causal: bool = False,
    context_times: Float['b m'] | None = None,
    dual_ctx: DualTimestepContext | None = None
) -> ProcessedModalityBatch:

    # autodetect the fastest strategy for this batch structure (measured once, then cached)

    if block_causal or exists(context_times) or exists(dual_ctx):
        return process_modality_batch_naive(
            modalities,
            times,
            model,
            need_axial_pos_emb = need_axial_pos_emb,
            return_loss = return_loss,
            return_embed = return_embed,
            block_causal = block_causal,
            context_times = context_times,
            dual_ctx = dual_ctx
        )

    strategy = ROUTER.route(
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed
    )

    return get_processing_strategy(strategy)(
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed
    )

PROCESSING_STRATEGIES['auto'] = process_modality_batch_auto

def get_processing_strategy(name: str):
    assert name in PROCESSING_STRATEGIES, f'unknown modality processing strategy `{name}`, available: {list(PROCESSING_STRATEGIES)}'
    return PROCESSING_STRATEGIES[name]

def assert_strategies_equivalent(
    model,
    modalities,
    times,
    need_axial_pos_emb,
    return_loss,
    return_embed,
    strategy_names: list[str] | None = None
):
    # verify every strategy produces identical outputs (deterministic noise via mocked `torch.randn_like`)
    # used by the test suite and the benchmark before timing

    from unittest import mock

    strategy_names = default(strategy_names, list(PROCESSING_STRATEGIES))

    kwargs = dict(need_axial_pos_emb = need_axial_pos_emb, return_loss = return_loss, return_embed = return_embed)

    outputs = {}

    with mock.patch('torch.randn_like', side_effect = lambda t: torch.zeros_like(t)):
        for name in strategy_names:
            outputs[name] = get_processing_strategy(name)(modalities, times, model, **kwargs)

    reference = outputs[strategy_names[0]]

    for name in strategy_names[1:]:
        candidate = outputs[name]

        assert torch.equal(candidate.text, reference.text), f'{name}: text mismatch'
        assert torch.equal(candidate.modality_tokens, reference.modality_tokens), f'{name}: modality tokens mismatch'
        assert candidate.modality_positions == reference.modality_positions, f'{name}: positions mismatch'
        assert candidate.total_tokens == reference.total_tokens, f'{name}: total tokens mismatch'

        for mask_name in ('loss_weights', 'excluded'):
            mask_reference, mask_candidate = getattr(reference, mask_name), getattr(candidate, mask_name)
            assert exists(mask_candidate) == exists(mask_reference), f'{name}: {mask_name} presence mismatch'

            if exists(mask_reference):
                assert torch.equal(mask_candidate, mask_reference), f'{name}: {mask_name} mismatch'

        for modality_type in reference.flow_weights:
            weights_reference, weights_candidate = reference.flow_weights[modality_type], candidate.flow_weights[modality_type]

            assert len(weights_reference) == len(weights_candidate), f'{name}: flow weights length mismatch'

            for weight_reference, weight_candidate in zip(weights_reference, weights_candidate):
                weights_match = torch.equal(weight_reference, weight_candidate) if is_tensor(weight_reference) else weight_reference == weight_candidate
                assert weights_match, f'{name}: flow weights mismatch'

        embed = torch.randn(len(modalities), reference.text.shape[-1], model.dim, device = model.device)

        for modality_type in reference.get_pred_flows:
            assert modality_type in candidate.get_pred_flows, f'{name}: missing modality type {modality_type} in pred flows'

            for pred_reference, pred_candidate in zip(reference.get_pred_flows[modality_type], candidate.get_pred_flows[modality_type]):
                assert torch.allclose(pred_reference(embed), pred_candidate(embed)), f'{name}: pred flow closures mismatch'

        if return_loss:
            for modality_type in reference.flows:
                for flow_reference, flow_candidate in zip(reference.flows[modality_type], candidate.flows[modality_type]):
                    assert torch.equal(flow_reference.reshape(-1), flow_candidate.reshape(-1)), f'{name}: flow targets mismatch'

            for modality_type in reference.get_recon_losses:
                assert modality_type in candidate.get_recon_losses, f'{name}: missing modality type {modality_type} in recon losses'

                mod = model.get_modality_info(modality_type)

                for pred_fn, recon_ref, recon_cand in zip(reference.get_pred_flows[modality_type], reference.get_recon_losses[modality_type], candidate.get_recon_losses[modality_type]):
                    pred_flow = pred_fn(embed)
                    pred_flow = add_temp_batch_dim(mod.model_to_latent)(pred_flow)
                    assert torch.allclose(recon_ref(pred_flow), recon_cand(pred_flow), atol = 1e-5), f'{name}: recon loss closures mismatch'

    return outputs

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
                    sample_sig.append((0, item.shape))
                    mod_tensors.append(item)
                    num_mod += 1
                continue

            # standard (modality_type, tensor) tuple or default-weight ModalityItem

            if type(item) is tuple and len(item) == 2 and type(item[0]) is int:
                mtype, t = item
                sample_sig.append((mtype, t.shape))
                mod_tensors.append(t)
                num_mod += 1
                continue

            if type(item) is ModalityItem and (not exists(item.loss_weight) or item.loss_weight is True) and type(item.modality_type) is int:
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

def _weighted_mse_sum(pred: Tensor, target: Tensor, weights, lengths, channel_first: bool, device, stacked: bool) -> Tensor:
    diff = pred - target
    n = pred.shape[0] if stacked else 1

    if stacked and not any(is_tensor(w) for w in weights):
        w = tensor(weights, device = device, dtype = torch.float)
        return ((diff.reshape(n, -1) ** 2).sum(dim = 1, dtype = torch.float) * w).sum()

    all_cpu = all(not is_tensor(w) or w.is_cpu for w in weights)
    build_dev = torch.device('cpu') if all_cpu else device
    w = cat([
        w.to(device = build_dev, dtype = torch.float).reshape(-1) if is_tensor(w) else torch.full((ln,), w, device = build_dev, dtype = torch.float)
        for w, ln in zip(weights, lengths)
    ])
    w = _to_device(w, device)

    c = pred.shape[1 if (stacked and channel_first) else (0 if channel_first else -1)]

    if channel_first:
        return ((diff.reshape(n, c, -1) ** 2) * w.view(n, 1, -1)).sum()

    return ((diff.reshape(n, -1, c) ** 2) * w.view(n, -1, 1)).sum()

# axial positional embedding helpers

def _axial_factorized(pos_emb_mlp, max_size: tuple[int, ...], coord_seqs: tuple[Tensor, ...]) -> list[Tensor]:
    # evaluate `ContinuousAxialPositionalEmbedding.mlps` directly on pre-cached 1D coordinates

    if hasattr(pos_emb_mlp, 'mlps') and len(pos_emb_mlp.mlps) == len(coord_seqs):
        mlps = pos_emb_mlp.mlps
        first_layer = mlps[0][0] if isinstance(mlps[0], nn.Sequential) else None
        target_dtype = first_layer.weight.dtype if hasattr(first_layer, 'weight') else pos_emb_mlp.dtype

        return [
            mlp(seq if seq.dtype == target_dtype else seq.to(target_dtype))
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

    nim_ops = get_nim_fast_ops()
    if exists(nim_ops):
        shapes_flat = array.array('q', (d for s in shapes for d in s))
        if use_grid:
            strides = [1] * ndim
            for a in range(ndim - 2, -1, -1):
                strides[a] = strides[a + 1] * max_dims[a + 1]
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
        strides = [1] * ndim
        for a in range(ndim - 2, -1, -1):
            strides[a] = strides[a + 1] * max_dims[a + 1]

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
    orig_times: Tensor | None,
    withheld_mod_coords: list[tuple[int, int]] | None,
    delta_time: float = 0.
) -> tuple[Tensor, Tensor | None]:
    # context-only (zero-loss) modalities stay clean (t = 1.) under the default schedule, matching inference

    if not withheld_mod_coords or times.shape[-1] == 0:
        return times, orig_times

    times = times.clone(memory_format = torch.contiguous_format)
    _apply_coords_fill_(times, withheld_mod_coords, 1.)

    if exists(orig_times):
        orig_times = orig_times.clone(memory_format = torch.contiguous_format)
        _apply_coords_fill_(orig_times, withheld_mod_coords, 1. - delta_time)

    return times, orig_times

def sample_context_times(
    batch: int,
    max_modalities: int,
    ctx_noise: float,
    withheld_mod_coords: list[tuple[int, int]] | None,
    device,
    training: bool,
    clean_prob: float = 0.5
) -> Tensor | None:
    # optional context-stream noise augmentation for block-causal rollouts:
    # keeps `clean_prob` of flow-matched blocks exact clean (1.0) so t=1.0 conditioning stays sharp,
    # perturbs the rest with t_c ~ U(1 - ctx_noise, 1.0), and keeps prompt-only (withheld) blocks at 1.0

    if not training or ctx_noise <= 0. or max_modalities == 0:
        return None

    ctx_times = 1. - torch.rand((batch, max_modalities), device = device) * ctx_noise

    if clean_prob > 0.:
        keep_clean = torch.rand((batch, max_modalities), device = device) < clean_prob
        ctx_times = torch.where(keep_clean, 1., ctx_times)

    if withheld_mod_coords:
        _apply_coords_fill_(ctx_times, withheld_mod_coords, 1.)

    return ctx_times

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
                            if isinstance(mtype, int) and 0 <= mtype < model.num_modalities and exists(model.get_modality_info(mtype).time_dist):
                                by_type[mtype].append(b * max_m + m)
                            m += 1
                if by_type:
                    slots = []
                    for mtype, flat in by_type.items():
                        sl = _constant_step_slice(flat)
                        sel = sl if exists(sl) else tensor(flat, device = device, dtype = torch.long)
                        slots.append((mtype, sel, len(flat)))
                    custom_time_slots = tuple(slots)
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
    ) -> tuple[Tensor, Tensor, Tensor | None]:

        max_m = self.max_modalities
        using_default_times = not exists(times) and not exists(times_fn)

        if not exists(times):
            if max_m == 0:
                times = torch.empty((batch, 0), device = device, dtype = torch.float32)
            elif exists(times_fn):
                times = _to_device(times_fn(self._ensure_counts(device)), device)
            elif exists(self.custom_time_slots) and exists(model):
                sampled = _scatter_custom_times(
                    torch.rand((batch, max_m), device = device, dtype = torch.float32),
                    self.custom_time_slots,
                    model,
                    device
                )
                if block_causal or max_m == 1:
                    times = sampled
                else:
                    times = torch.where(self._prev_decoded_mask(batch, device), 0.5, sampled)
            elif block_causal:
                # under block-causal flow matching every noisy block attends only to clean context,
                # so each modality gets an independent uniform time in [0, 1]
                times = torch.rand((batch, max_m), device = device, dtype = torch.float32)
            elif max_m == 1:
                # floor(rand * num_mod) is identically 0 when max_modalities == 1
                times = torch.rand((batch, 1), device = device, dtype = torch.float32)
            else:
                prev_decoded = self._prev_decoded_mask(batch, device)
                times = torch.where(prev_decoded, 0.5, torch.rand((batch, max_m), device = device, dtype = torch.float32))
        else:
            times = _to_device(times, device)
            if times.ndim == 0:
                times = times.expand(batch, max(1, max_m))
            elif times.ndim == 1:
                times = times.unsqueeze(-1)

        clean_coords = withheld_mod_coords if (using_default_times and max_m > 0) else None

        orig_times = None
        if need_velocity_matching:
            orig_times = times.clone()
            times = times * (1. - delta_time)

        times, orig_times = apply_clean_context_times(times, orig_times, clean_coords, delta_time)

        if max_m == 0 or times.shape[-1] == max_m:
            aligned = times
        elif times.shape[-1] > max_m:
            aligned = times[:, :max_m].contiguous()
        else:
            aligned = F.pad(times, (0, max_m - times.shape[-1]), value = 0.)

        return times, aligned, orig_times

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

        target_dtype = self.template.dtype
        return staged if staged.dtype == target_dtype else staged.to(target_dtype)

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
    has_noisy: bool = True
    noisy_local_indices: tuple[int, ...] | None = None # None = all records participate; tuple = subset; () = none
    noisy_time_sel: slice | Tensor | None = None
    noisy_rec_sel: slice | Tensor | None = None # stacked mode subset selector
    noisy_tok_sel: Tensor | None = None # flat mode token subset selector
    noisy_record_offsets: tuple[tuple[int, int], ...] = ()
    noisy_flat_uniform_len: int | None = None
    noisy_flat_repeat_idx: Tensor | None = None
    noisy_extract_sel: slice | Tensor | None = None

    def gather_times(self, times_aligned: Tensor, sel: slice | Tensor | None = None) -> Tensor:
        flat = times_aligned.reshape(-1)
        s = default(sel, self.time_sel)
        return flat[s] if isinstance(s, slice) else flat.index_select(0, s)

    def _bind_flat_indices(self, rec_lens: tuple[int, ...], arena: _DeviceArena, *, block_causal: bool = False) -> tuple[tuple[tuple[int, int], ...], int]:
        offsets, cur = _cumulative_spans(rec_lens)

        def bind_repeat(lens: tuple[int, ...], uniform_attr: str, repeat_attr: str):
            if exists(getattr(self, uniform_attr)) or exists(getattr(self, repeat_attr)):
                return

            if not lens or all(ln == lens[0] for ln in lens):
                setattr(self, uniform_attr, lens[0] if lens else 0)
            else:
                arena.bind(self, repeat_attr, _repeat_index_tensor(lens))

        bind_repeat(rec_lens, 'flat_uniform_len', 'flat_repeat_idx')

        if block_causal and self.has_noisy and exists(self.noisy_local_indices):
            noisy_lens = tuple(rec_lens[li] for li in self.noisy_local_indices)

            if not self.noisy_record_offsets:
                self.noisy_record_offsets, _ = _cumulative_spans(noisy_lens)

            if not exists(self.noisy_tok_sel):
                spans = [(offsets[li][0], rec_lens[li]) for li in self.noisy_local_indices]
                arena.bind(self, 'noisy_tok_sel', _from_long_array(_spans_to_index_array(spans, cur)))

            bind_repeat(noisy_lens, 'noisy_flat_uniform_len', 'noisy_flat_repeat_idx')

        return offsets, cur

    def execute(
        self,
        mod_tensors: list[Tensor],
        times_aligned: Tensor,
        model,
        device,
        *,
        return_loss: bool,
        validate: bool = False,
        block_causal: bool = False,
        context_times: Tensor | None = None,
        dual_ctx: DualTimestepContext | None = None,
        withheld_set: set[tuple[int, int]] | None = None,
        skip_normalizer_update: bool = False
    ) -> tuple[GroupOutput, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:

        mod = model.get_modality_info(self.modality_type)
        tensors = [mod_tensors[i] for i in self.mod_indices] if exists(self.mod_indices) else mod_tensors
        need_times = return_loss and (not block_causal or self.has_noisy)
        times_sel = self.noisy_time_sel if (block_causal and exists(self.noisy_time_sel)) else None
        times_vec = self.gather_times(times_aligned, times_sel) if need_times else None
        ctx_times_vec = self.gather_times(context_times) if (block_causal and exists(context_times)) else None
        cf = self.channel_first
        enc_shapes = t_scale = rec_lens = r_idx = None
        has_noisy_subset = block_causal and self.has_noisy and exists(self.noisy_local_indices)
        do_norm_update = model.training and return_loss and not skip_normalizer_update

        # 1. batch / encode latent tensors

        def encode_or_reuse(encode_fn):
            cached = dual_ctx.next_cached_encoded() if (exists(dual_ctx) and dual_ctx.is_teacher) else None
            if exists(cached):
                return cached

            with torch.no_grad():
                if mod.encoder.training:
                    mod.encoder.eval()
                encoded = encode_fn()

            if is_student_dual(dual_ctx):
                dual_ctx.store_encoded(encoded)

            return encoded

        if self.mode == 'stacked':
            if self.has_encoder:
                latent = encode_or_reuse(lambda: mod.encoder(stack_to_device(tensors, device)))
            else:
                latent = stack_to_device(tensors, device)

            if validate:
                validate_modality(latent[0], self.modality_type, model)
                enc_shapes = (tuple(latent.shape[1:]),) * len(tensors)

            if self.has_normalizer:
                latent = apply_latent_normalizer(
                    mod.normalizer,
                    latent,
                    cf,
                    batched = True,
                    update = do_norm_update
                )

            t_scale = append_dims(times_vec, latent.ndim - 1) if (return_loss and exists(times_vec)) else None
            ctx_scale = append_dims(ctx_times_vec, latent.ndim - 1) if exists(ctx_times_vec) else None
        else:
            if self.has_encoder:
                def encode_flat():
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

            latent = cat_to_device([_flatten_latent(t, cf) for t in tensors], 1 if cf else 0, device)

            if self.has_normalizer:
                latent = apply_latent_normalizer(
                    mod.normalizer,
                    latent,
                    cf,
                    batched = False,
                    update = do_norm_update
                )

            def expand_flat_times(t_vec, uniform_len, repeat_idx):
                ft = t_vec.unsqueeze(-1).expand(-1, uniform_len) if exists(uniform_len) else t_vec.index_select(0, repeat_idx)
                return ft.reshape(1, -1) if cf else ft.reshape(-1, 1)

            if need_times:
                u_len, r_idx = (self.noisy_flat_uniform_len, self.noisy_flat_repeat_idx) if has_noisy_subset else (self.flat_uniform_len, self.flat_repeat_idx)
                t_scale = expand_flat_times(times_vec, u_len, r_idx)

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
            noised_mod = noise_modality(
                target_latent, times_vec, t_scale, group_lens,
                self.modality_type, mod, dual_ctx,
                channel_first = cf, batched = not is_flat, flat_packed = is_flat,
                repeat_idx = r_idx if is_flat else None,
                withheld_mask = withheld_mask
            )
            return noised_mod, group_lens

        if block_causal:
            # clean / context stream C (optionally lightly perturbed by context_times)
            clean_in = _lerp(sample_modality_noise_like(mod.noise_dist, latent, channel_first = cf, batched = not is_flat), latent, ctx_scale) if exists(ctx_scale) else latent
            clean_proj = _fast_latent_to_model(mod.latent_to_model, clean_in, cf, is_flat = is_flat)
            proj_axial = tuple(clean_proj.shape[1:-1]) if not is_flat else None
            clean_packed = clean_proj.reshape(-1, model.dim)

            if not self.has_noisy:
                empty = clean_packed.new_empty((0, model.dim))
                return GroupOutput(empty, None, None, None, None, clean_packed), proj_axial, enc_shapes

            if not has_noisy_subset:
                noisy_latent = latent
            elif not is_flat:
                sel = self.noisy_rec_sel
                noisy_latent = latent[sel] if isinstance(sel, slice) else latent.index_select(0, sel)
            else:
                noisy_latent = latent.index_select(1 if cf else 0, self.noisy_tok_sel)

            nm, group_lens = apply_noise(noisy_latent)
            packed = _fast_latent_to_model(mod.latent_to_model, nm.noised, cf, is_flat = is_flat).reshape(-1, model.dim)
            enc_lens = group_lens if isinstance(group_lens, tuple) else None
            dual = reconcile_projected_dual(nm, packed.shape[0], is_dual_active, enc_lengths = enc_lens, proj_lengths = enc_lens)
            out = GroupOutput(packed, nm.noised, nm.flow, nm.times, nm.t_scale, clean_packed, dual)
            return out, proj_axial, enc_shapes

        nm, group_lens = apply_noise(latent) if return_loss else (None, None)
        noised = nm.noised if exists(nm) else latent

        projected = _fast_latent_to_model(mod.latent_to_model, noised, cf, is_flat = is_flat)
        proj_axial = tuple(projected.shape[1:-1]) if not is_flat else None

        packed = projected.reshape(-1, model.dim)
        if exists(nm):
            enc_lens = group_lens if isinstance(group_lens, tuple) else None
            dual = reconcile_projected_dual(nm, packed.shape[0], is_dual_active, enc_lengths = enc_lens, proj_lengths = enc_lens)
            out = GroupOutput(packed, nm.noised, nm.flow, nm.times, nm.t_scale, None, dual)
        else:
            out = GroupOutput(packed, noised, None, times_vec, t_scale)
        return out, proj_axial, enc_shapes

    def apply_pos_emb(self, g_out: GroupOutput, factorized: list[Tensor]) -> GroupOutput:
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
            noisy_pe = pos_emb.index_select(0, self.noisy_tok_sel) if exists(self.noisy_tok_sel) else pos_emb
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
        compute_losses: bool = True
    ) -> Tensor | None:
        # project transformer embeddings back to latent space, compute flow MSE sum, populate optional outputs

        if block_causal and not self.has_noisy:
            return None

        dim = model.dim
        cf = self.channel_first
        mtype = self.modality_type
        mod = model.get_modality_info(mtype)
        n_recs = len(self.batch_indices)

        all_part, has_non_unit, part_locals, part_weights = self.filter_participants(custom_weights)
        if not all_part and not part_locals:
            return None

        g_embed = self.extract_noisy_embed(embed, dim) if block_causal else self.extract_embed(embed, None if all_part else part_locals, dim)
        locals_iter = range(n_recs) if all_part else part_locals
        is_stacked = (self.mode == 'stacked')
        need_recon = compute_losses and exists(recon_slots)
        need_noised = model.model_output_clean
        need_t_scale = model.model_output_clean or need_recon

        if is_stacked:
            n_part = n_recs if all_part else len(part_locals)
            g_embed = g_embed.reshape(n_part, *self.proj_shape, dim)

            if all_part or block_causal:
                target_flow = g_out.flow if compute_losses else None
                noised = g_out.noised if need_noised else None
                t_scale = g_out.t_scale if need_t_scale else None
            else:
                idx = tensor(part_locals, device = device, dtype = torch.long)
                def select(t, needed):
                    return t.index_select(0, idx) if (needed and exists(t)) else None
                target_flow = select(g_out.flow, compute_losses)
                noised = select(g_out.noised, need_noised)
                t_scale = select(g_out.t_scale, need_t_scale)

            pred = _fast_model_to_latent(mod.model_to_latent, g_embed, cf, is_flat = False)
            if compute_losses and exists(target_flow) and target_flow.numel() > 0:
                tok_count = target_flow.numel() // (n_part * target_flow.shape[1 if cf else -1])
            else:
                tok_count = 0
            lengths = (tok_count,) * n_part
        else:
            g_embed = g_embed.reshape(-1, dim)

            if all_part or block_causal:
                target_flow = g_out.flow if compute_losses else None
                noised = g_out.noised if need_noised else None
                t_scale = g_out.t_scale if need_noised else None
            else:
                flat_dim = 1 if cf else 0
                def gather_flat(t, needed):
                    if not needed or not exists(t):
                        return None
                    return cat([_flat_slice(t, *self.record_offsets[li], cf) for li in part_locals], dim = flat_dim)
                target_flow = gather_flat(g_out.flow, compute_losses)
                noised = gather_flat(g_out.noised, need_noised)
                t_scale = gather_flat(g_out.t_scale, need_noised)

            pred = _fast_model_to_latent(mod.model_to_latent, g_embed, cf, is_flat = True)
            lengths = [self.record_proj_lengths[li] for li in locals_iter]

        pred_flow = clean_to_flow(pred, noised, t_scale, model.eps) if model.model_output_clean else pred

        # flow MSE sum

        if not compute_losses:
            mse_sum = None
        elif not has_non_unit:
            mse_sum = F.mse_loss(pred_flow, target_flow, reduction = 'sum')
        else:
            mse_sum = _weighted_mse_sum(pred_flow, target_flow, part_weights, lengths, cf, device, stacked = is_stacked)

        # optional per-instance pred_flows & reconstruction losses

        if not exists(pred_slots) and not need_recon:
            return mse_sum

        part_weights_dev = [
            w.to(device = device, dtype = torch.float) if is_tensor(w) else w
            for w in part_weights
        ] if exists(part_weights) else None

        if is_stacked:
            if exists(pred_slots):
                for k, (li, pf_i) in enumerate(zip(locals_iter, pred_flow.unbind(0))):
                    t_i = self.type_scan_indices[li]
                    pred_slots[mtype][t_i] = pf_i
                    weight_slots[mtype][t_i] = (part_weights_dev[k] if exists(part_weights_dev) else 1.0, pf_i)

            if need_recon:
                # one-step clean reconstruction error: (noised + pred_flow * (1 - t)) - clean = (pred_flow - target_flow) * (1 - t)
                sq_err = ((pred_flow - target_flow) * (1. - t_scale)) ** 2

                if not has_non_unit:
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

                pf_i = _flat_slice(pred_flow, pred_cur, pred_cur + ln, cf).reshape(enc_shape)
                pred_cur += ln
                w_val = part_weights_dev[k] if exists(part_weights_dev) else 1.0

                if exists(pred_slots):
                    pred_slots[mtype][t_i] = pf_i
                    weight_slots[mtype][t_i] = (w_val, pf_i)

                if need_recon:
                    use_noisy_idx = block_causal and exists(self.noisy_local_indices)
                    s0, e0 = self.noisy_record_offsets[k] if use_noisy_idx else self.record_offsets[li]

                    flow_i = _flat_slice(g_out.flow, s0, e0, cf).reshape(enc_shape)
                    t_scale_shape = (1, *enc_shape[1:]) if cf else (*enc_shape[:-1], 1)
                    t_rec = _flat_slice(g_out.t_scale, s0, e0, cf).reshape(t_scale_shape)

                    recon_sq_err = ((pf_i - flow_i) * (1. - t_rec)) ** 2
                    recon_slots[mtype][t_i] = weighted_token_loss(recon_sq_err, w_val, cf)

        return mse_sum

def _scatter_tokens(parts: tuple[Tensor, ...] | list[Tensor], dest_idx: Tensor, batch: int, length: int, dim: int) -> Tensor:
    src = parts[0] if len(parts) == 1 else cat(parts, dim = 0)
    total_slots = batch * length
    alloc = torch.empty if dest_idx.numel() == total_slots else torch.zeros
    buf = alloc((total_slots, dim), device = src.device, dtype = src.dtype)
    buf.index_copy_(0, dest_idx, src)
    return buf.view(batch, length, dim)

def _scatter_1d(parts: tuple[Tensor, ...] | list[Tensor], dest_idx: Tensor, batch: int, length: int) -> Tensor:
    src = parts[0] if len(parts) == 1 else cat(parts, dim = 0)
    total_slots = batch * length
    alloc = torch.empty if dest_idx.numel() == total_slots else torch.zeros
    buf = alloc((total_slots,), device = src.device, dtype = src.dtype)
    buf.index_copy_(0, dest_idx, src)
    return buf.view(batch, length)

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
    orig_times: Tensor | None
    times_cond: Tensor # (B, seq_len)
    excluded_spans: Tensor | None
    excluded_key: tuple | None
    group_outputs: list[GroupOutput]
    record_custom_weights: dict[int, tuple[ItemLossWeight, bool]] | None
    has_cfg_drop: bool = True
    text_loss_sel: str | Tensor | None = None
    text_loss_buf_sel: Tensor | None = None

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
            mtype: _axial_factorized(model.get_modality_info(mtype).pos_emb_mlp, max_size, self.pos_emb_coords[mtype])
            for mtype, max_size in self.pos_emb_max_dims.items()
        }

        return [
            gp.apply_pos_emb(g_out, factorized[gp.modality_type]) if gp.has_pos_emb else g_out
            for gp, g_out in zip(self.groups, group_outputs)
        ]

    def assemble_tokens(self, text_buf: Tensor, group_outputs: list[GroupOutput], model) -> Tensor:
        if not self.groups:
            text_seq = text_buf if self.seq_len == self.max_len else text_buf[:, :self.seq_len]
            return model.text_embed(_mask_text_pad(text_seq, model))

        if exists(self.uniform_cat_span):
            s, e = self.uniform_cat_span
            src = group_outputs[0].clean_packed if self.block_causal else group_outputs[0].packed
            mod_emb = src.reshape(self.batch, e - s, model.dim)
            clean_tokens = _assemble_uniform_cat(text_buf, mod_emb, s, e, self.seq_len, model)
        else:
            mod_parts = tuple(g.clean_packed if self.block_causal else g.packed for g in group_outputs)
            if self.non_mod_buf_idx.numel() == 0:
                clean_tokens = _scatter_tokens(mod_parts, self.token_dest_idx, self.batch, self.seq_len, model.dim)
            else:
                text_ids = text_buf.reshape(-1).index_select(0, self.non_mod_buf_idx)
                text_ids = _mask_text_pad(text_ids, model, inplace = True)
                text_emb = model.text_embed(text_ids)
                clean_tokens = _scatter_tokens((text_emb, *mod_parts), self.token_dest_idx, self.batch, self.seq_len, model.dim)

        if not self.block_causal or self.noisy_len == 0:
            return clean_tokens

        noisy_parts = [g.packed for gp, g in zip(self.groups, group_outputs) if gp.has_noisy]

        if self.noisy_uniform_direct:
            noisy_tokens = noisy_parts[0].reshape(self.batch, self.noisy_len, model.dim)
        else:
            noisy_tokens = _scatter_tokens(noisy_parts, self.noisy_dest_idx, self.batch, self.noisy_len, model.dim)

        return cat((clean_tokens, noisy_tokens), dim = 1)

    def _gather_clean_times_cond(self, clean_times_aligned: Tensor) -> Tensor:
        max_m = self.time_schedule.max_modalities

        if max_m == 0:
            return self.time_cond_map

        if max_m == 1:
            mask = self.time_cond_map
            return clean_times_aligned[:, :1] * (mask if mask.dtype == clean_times_aligned.dtype else mask.to(clean_times_aligned.dtype))

        padded = F.pad(clean_times_aligned.reshape(-1), (0, 1), value = 0.)
        return padded.index_select(0, self.time_cond_map).view(self.batch, self.seq_len)

    def _scatter_group_field(self, parts: list[Tensor], *, noisy: bool) -> Tensor:
        if noisy:
            if self.noisy_uniform_direct:
                return parts[0].reshape(self.batch, self.noisy_len)
            return _scatter_1d(parts, self.noisy_dest_idx, self.batch, self.noisy_len)

        if exists(self.uniform_cat_span):
            s, e = self.uniform_cat_span
            grid = parts[0].reshape(self.batch, e - s)
            return F.pad(grid, (s, self.seq_len - e), value = False if grid.dtype == torch.bool else 0.)

        text_pad = torch.zeros(self.non_mod_buf_idx.numel(), device = parts[0].device, dtype = parts[0].dtype)
        return _scatter_1d((text_pad, *parts), self.token_dest_idx, self.batch, self.seq_len)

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

                if exists(excluded_spans):
                    starts, ends = excluded_spans.unbind(dim = -1)
                    is_excluded = ((seq >= starts.unsqueeze(-1)) & (seq < ends.unsqueeze(-1))).any(dim = 1)
                    eye = seq.view(1, -1, 1) == seq.view(1, 1, -1)
                    ex_q, ex_k = is_excluded.unsqueeze(2), is_excluded.unsqueeze(1)
                    mask = (mask & ~(ex_q | ex_k)) | (ex_q & eye)

                return mask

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

        if not return_loss:
            if not exists(excluded_key):
                return None, self.text_loss_sel, self.text_loss_buf_sel, None, None, (record_weights or None)

            if not exists(self._custom_spec_cache):
                self._custom_spec_cache = LRUCache(max_size = 32)
            cache_key = ('excluded_only', excluded_key)
            excluded_spans = self._custom_spec_cache.get(cache_key)
            if not exists(excluded_spans):
                with cached_tensor_context():
                    excluded_spans = build_excluded_spans(excluded_list, self.device)
                self._custom_spec_cache.put(cache_key, excluded_spans)
            return None, self.text_loss_sel, self.text_loss_buf_sel, excluded_spans, excluded_key, (record_weights or None)

        has_weights = any(weight_chunks)

        if all_scalar_weights:
            weight_key = tuple(tuple(c) for c in weight_chunks) if has_weights else None
            cache_key = (weight_key, excluded_key)

            if not exists(self._custom_spec_cache):
                self._custom_spec_cache = LRUCache(max_size = 32)

            cached = self._custom_spec_cache.get(cache_key)
            if exists(cached):
                return (*cached, excluded_key, record_weights or None)

        text_weights = excluded_spans = None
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

        if all_scalar_weights:
            self._custom_spec_cache.put(cache_key, (text_weights, text_sel, text_buf_sel, excluded_spans))

        return text_weights, text_sel, text_buf_sel, excluded_spans, excluded_key, (record_weights or None)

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
            if prep.has_cfg_drop:
                valid_labels = valid_labels.masked_fill(valid_labels == model.null_text_id, model.ignore_index)
            valid_weights = weights.reshape(-1) if exists(weights) else None
        else:
            valid_embed = embed.reshape(-1, model.dim).index_select(0, sel)
            valid_labels = prep.text_buf.reshape(-1).index_select(0, prep.text_loss_buf_sel)
            if prep.has_cfg_drop:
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
        compute_losses: bool = True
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
                block_causal = self.block_causal, compute_losses = compute_losses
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

def _resolve_groups(
    raw_sig: tuple,
    model,
    *,
    strategy: str,
    run_encoders: bool,
    need_axial_pos_emb: bool,
    max_modalities: int,
    block_causal: bool = False,
    withheld_set: set[tuple[int, int]] | None = None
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
        mod = model.get_modality_info(mtype)
        can_flat = (
            latent_projection_is_linear(mod.latent_to_model, expected_rearrange = 'b d ... -> b ... d') and
            latent_projection_is_linear(mod.model_to_latent, expected_rearrange = 'b ... d -> b d ...') and
            _noise_dist_allows_flat(mod.noise_dist)
        )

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
        mod = model.get_modality_info(mtype)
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
            has_noisy = has_noisy,
            noisy_local_indices = noisy_local_indices,
            noisy_time_sel = noisy_time_sel,
            noisy_rec_sel = noisy_rec_sel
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
    arena: _DeviceArena,
    *,
    block_causal: bool = False
) -> None:

    n_recs = len(mod_idxs)
    gp.record_enc_shapes = enc_shapes
    enc_lens = tuple(math.prod(s[1:] if gp.channel_first else s[:-1]) for s in enc_shapes)

    if gp.mode == 'stacked':
        proj_len = math.prod(proj_axial)
        gp.proj_shape = proj_axial
        gp.proj_length = proj_len
        gp.record_proj_shapes = (proj_axial,) * n_recs
        gp.record_proj_lengths = (proj_len,) * n_recs
        gp.record_offsets = tuple((i * proj_len, (i + 1) * proj_len) for i in range(n_recs))
    else:
        rec_shapes = tuple(s[1:] if gp.channel_first else s[:-1] for s in enc_shapes)
        rec_lens = enc_lens

        gp.record_proj_shapes = rec_shapes
        gp.record_proj_lengths = rec_lens
        gp.record_offsets, cur = gp._bind_flat_indices(rec_lens, arena, block_causal = block_causal)
        gp.proj_length = cur

        if gp.has_pos_emb:
            grid_shape, idx_cpu = _flat_axial_indices_cpu(rec_shapes, cur)
            if exists(grid_shape):
                gp.pos_emb_grid_shape = grid_shape
                arena.bind(gp, 'pos_emb_grid_idx', idx_cpu)
            else:
                arena.bind_tuple(gp, 'pos_emb_axis_idx', idx_cpu)

    for g_i, p_ax, p_ln, e_ln in zip(mod_idxs, gp.record_proj_shapes, gp.record_proj_lengths, enc_lens):
        proj_axial_by_mod[g_i] = p_ax
        proj_len_by_mod[g_i] = p_ln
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
    is_any_modality: _ArenaSlot
    rotary_positions: _ArenaSlot
    attn_row_end: _ArenaSlot
    time_cond_map: _ArenaSlot | None
    sample_item_spans: tuple[tuple[tuple[str, int, int, int, int, int], ...], ...]
    modality_positions: tuple[tuple[tuple[int, int, int], ...], ...]
    scatter_by_mod: list[int]
    last_mod_proj_len: int
    max_rotary_pos_plus_one: int
    type_tok_counts: list[int]
    pos_emb_shapes_by_type: dict[int, list[tuple[int, ...]]]
    is_any_mod_cpu: Tensor
    text_or_meta_cpu: Tensor
    rotary_positions_cpu: Tensor | None = None
    noisy_len: int = 0
    bc_clean_row_end: _ArenaSlot | None = None
    bc_noisy_block_id: _ArenaSlot | None = None
    noisy_time_cond_map: _ArenaSlot | None = None
    noisy_scatter_by_mod: list[int] | None = None
    bc_noisy_blocks: tuple[tuple[tuple[int, int, int, int], ...], ...] | None = None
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

def _build_sequence_masks_nim(
    nim_ops,
    batch: int,
    seq_len: int,
    max_modalities: int,
    num_modalities: int,
    modality_positions: list[tuple[tuple[int, int, int], ...]],
    arena: _DeviceArena,
    *,
    block_causal: bool = False,
    withheld_set: set[tuple[int, int]] | None = None,
    total_mod_count: int = 0
) -> _SequenceMasks | None:
    is_any_u8 = torch.empty((batch, seq_len), dtype = torch.uint8)
    is_any_buf = tensor_buffer(is_any_u8)
    if not exists(is_any_buf):
        return None

    row_ptr = array.array('q', (0,))
    mod_offsets, mod_lengths, mod_indices = array.array('q'), array.array('q'), array.array('q')
    mod_withheld = bytearray()
    type_tok_counts = [0] * num_modalities
    last_mod_proj_len = noisy_len = cur_global_mod = 0
    noisy_scatter_by_mod = [-1] * total_mod_count if block_causal else None
    bc_blocks: list[tuple[tuple[int, int, int, int], ...]] = []

    for b, mod_pos in enumerate(modality_positions):
        if mod_pos:
            last_mod_proj_len = max(last_mod_proj_len, mod_pos[-1][2])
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

            start, end = off, min(off + length, seq_len)
            if end <= start:
                continue

            span_len = end - start
            type_tok_counts[modality_type] += span_len
            if block_causal and withheld == 0:
                sample_noisy_blocks.append((start, noisy_cursor, span_len, m_i))
                noisy_scatter_by_mod[global_mod] = noisy_cursor
                noisy_cursor += span_len

        row_ptr.append(len(mod_offsets))
        if block_causal:
            bc_blocks.append(tuple(sample_noisy_blocks))
            noisy_len = max(noisy_len, noisy_cursor)

    rot_t = torch.empty((batch, seq_len), dtype = torch.int64)
    row_end_t = torch.empty((batch, seq_len), dtype = torch.int64)
    time_idx_t = torch.empty((batch * seq_len,), dtype = torch.int64) if max_modalities > 1 else None

    use_bc = block_causal and noisy_len > 0
    total_len = seq_len + noisy_len
    full_is_any_u8 = torch.empty((batch, total_len), dtype = torch.uint8) if use_bc else None
    full_rot_t = torch.empty((batch, total_len), dtype = torch.int64) if use_bc else None
    full_row_end_t = torch.empty((batch, total_len), dtype = torch.int64) if use_bc else None
    full_block_id_t = torch.empty((batch, total_len), dtype = torch.int64) if use_bc else None
    noisy_time_t = torch.empty((batch * noisy_len,), dtype = torch.int64) if use_bc else None

    max_rotary_pos_plus_one = nim_ops.fill_sequence_masks(
        batch, seq_len, max_modalities,
        row_ptr, mod_offsets, mod_lengths, mod_indices, mod_withheld,
        use_bc, BC_CLEAN_BLOCK, BC_PAD_BLOCK, noisy_len,
        is_any_buf, tensor_buffer(rot_t), tensor_buffer(row_end_t),
        tensor_buffer(time_idx_t) if exists(time_idx_t) else _EMPTY_Q,
        tensor_buffer(full_is_any_u8) if use_bc else _EMPTY_U8,
        tensor_buffer(full_rot_t) if use_bc else _EMPTY_Q,
        tensor_buffer(full_row_end_t) if use_bc else _EMPTY_Q,
        tensor_buffer(full_block_id_t) if use_bc else _EMPTY_Q,
        tensor_buffer(noisy_time_t) if use_bc else _EMPTY_Q
    )

    is_any_mod_cpu = is_any_u8.view(torch.bool)
    attn_row_end = arena.stage(row_end_t)
    time_cond_map = arena.stage(time_idx_t) if exists(time_idx_t) else None

    if use_bc:
        return _SequenceMasks(
            is_any_modality = arena.stage(full_is_any_u8.view(torch.bool)),
            rotary_positions = arena.stage(full_rot_t),
            attn_row_end = attn_row_end,
            time_cond_map = time_cond_map,
            is_any_mod_cpu = is_any_mod_cpu,
            rotary_positions_cpu = full_rot_t,
            type_tok_counts = type_tok_counts,
            last_mod_proj_len = last_mod_proj_len,
            max_rotary_pos_plus_one = max_rotary_pos_plus_one,
            noisy_len = noisy_len,
            bc_clean_row_end = arena.stage(full_row_end_t),
            bc_noisy_block_id = arena.stage(full_block_id_t),
            noisy_time_cond_map = arena.stage(noisy_time_t),
            noisy_scatter_by_mod = noisy_scatter_by_mod,
            bc_noisy_blocks = tuple(bc_blocks)
        )

    return _SequenceMasks(
        is_any_modality = arena.stage(is_any_mod_cpu),
        rotary_positions = arena.stage(rot_t),
        attn_row_end = attn_row_end,
        time_cond_map = time_cond_map,
        is_any_mod_cpu = is_any_mod_cpu,
        rotary_positions_cpu = rot_t,
        type_tok_counts = type_tok_counts,
        last_mod_proj_len = last_mod_proj_len,
        max_rotary_pos_plus_one = max_rotary_pos_plus_one,
        noisy_len = noisy_len,
        bc_clean_row_end = None,
        bc_noisy_block_id = None,
        noisy_time_cond_map = None,
        noisy_scatter_by_mod = noisy_scatter_by_mod,
        bc_noisy_blocks = None
    )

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
    total_mod_count: int = 0
) -> _SequenceMasks:
    if batch > 0 and seq_len > 0 and exists(nim_ops := get_nim_fast_ops()):
        nim_res = _build_sequence_masks_nim(
            nim_ops, batch, seq_len, max_modalities, num_modalities, modality_positions, arena,
            block_causal = block_causal, withheld_set = withheld_set, total_mod_count = total_mod_count
        )
        if exists(nim_res):
            return nim_res

    seq_cells = batch * seq_len
    zero_time_slot = batch * max_modalities
    type_tok_counts = [0] * num_modalities
    last_mod_proj_len = 0
    noisy_scatter_by_mod = [-1] * total_mod_count if block_causal else None

    is_any_mod_ba = bytearray(seq_cells)
    rot_arr = _fill_q(0, seq_cells)
    row_end_arr = _fill_q(0, seq_cells)
    time_idx_arr = _fill_q(zero_time_slot, seq_cells) if max_modalities > 1 else None
    ar_seq = _arange_q(seq_len + 1)

    max_rotary_pos_plus_one = 0

    bc_sample_blocks: list[list[tuple[int, int, int, int]]] = [[] for _ in range(batch)] if block_causal else []
    cur_global_mod = 0

    for b, mod_pos in enumerate(modality_positions):
        row = b * seq_len
        b_time_off = b * max_modalities
        if seq_len > 0:
            row_end_arr[row : row + seq_len] = ar_seq[1 : seq_len + 1]

        if mod_pos:
            last_mod_proj_len = max(last_mod_proj_len, mod_pos[-1][2])

        prev = 0
        rot = 0
        z_cur = 0
        for m_i, (mtype, off, ln) in enumerate(mod_pos):
            g_mod = cur_global_mod
            cur_global_mod += 1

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

            if block_causal and (not withheld_set or (b, m_i) not in withheld_set):
                bc_sample_blocks[b].append((s, span_len, rot, m_i))
                noisy_scatter_by_mod[g_mod] = z_cur
                z_cur += span_len

            type_tok_counts[mtype] += span_len
            rot += 1
            prev = e

        if prev < seq_len:
            gap = seq_len - prev
            rot_arr[row + prev : row + seq_len] = ar_seq[rot : rot + gap]
            rot += gap

        if seq_len > 0 and rot > max_rotary_pos_plus_one:
            max_rotary_pos_plus_one = rot

    is_any_mod_cpu = _from_bool_bytes(is_any_mod_ba, (batch, seq_len))
    attn_row_end = arena.stage(_from_long_array(row_end_arr, (batch, seq_len)))
    time_cond_map = arena.stage(_from_long_array(time_idx_arr)) if exists(time_idx_arr) else None

    noisy_len = max((sum(ln for _, ln, _, _ in blks) for blks in bc_sample_blocks), default = 0) if block_causal else 0
    bc_clean_row_end = bc_noisy_block_id = noisy_time_cond_map = None
    bc_noisy_blocks: tuple[tuple[tuple[int, int, int, int], ...], ...] | None = None

    if block_causal and noisy_len > 0:
        bc_blocks_out: list[tuple[tuple[int, int, int, int], ...]] = []
        total_len = seq_len + noisy_len
        tot_cells = batch * total_len
        noisy_cells = batch * noisy_len

        full_is_any_ba = bytearray(tot_cells)
        full_rot_arr = _fill_q(0, tot_cells)
        full_row_end_arr = _fill_q(0, tot_cells)
        full_blk_arr = _fill_q(BC_PAD_BLOCK, tot_cells)
        noisy_time_arr = _fill_q(zero_time_slot, noisy_cells)
        clean_blk_row = _fill_q(BC_CLEAN_BLOCK, seq_len) if seq_len > 0 else None

        for b in range(batch):
            c_row = b * seq_len
            f_row = b * total_len
            n_row = b * noisy_len
            b_time_off = b * max_modalities

            if seq_len > 0:
                full_is_any_ba[f_row : f_row + seq_len] = is_any_mod_ba[c_row : c_row + seq_len]
                full_rot_arr[f_row : f_row + seq_len] = rot_arr[c_row : c_row + seq_len]
                full_row_end_arr[f_row : f_row + seq_len] = row_end_arr[c_row : c_row + seq_len]
                full_blk_arr[f_row : f_row + seq_len] = clean_blk_row

            z_cur = 0
            sample_z_blks = []
            for blk_idx, (s, span_len, rot, m_i) in enumerate(bc_sample_blocks[b]):
                z_pos = f_row + seq_len + z_cur
                full_is_any_ba[z_pos : z_pos + span_len] = _ones_bytes(span_len)
                full_rot_arr[z_pos : z_pos + span_len] = _fill_q(rot, span_len)
                full_row_end_arr[z_pos : z_pos + span_len] = _fill_q(s, span_len)
                full_blk_arr[z_pos : z_pos + span_len] = _fill_q(blk_idx, span_len)
                noisy_time_arr[n_row + z_cur : n_row + z_cur + span_len] = _fill_q(b_time_off + m_i, span_len)
                sample_z_blks.append((s, z_cur, span_len, m_i))
                z_cur += span_len
            bc_blocks_out.append(tuple(sample_z_blks))

        bc_noisy_blocks = tuple(bc_blocks_out)
        rotary_positions_cpu = _from_long_array(full_rot_arr, (batch, total_len))
        is_any_modality = arena.stage(_from_bool_bytes(full_is_any_ba, (batch, total_len)))
        rotary_positions = arena.stage(rotary_positions_cpu)
        bc_clean_row_end = arena.stage(_from_long_array(full_row_end_arr, (batch, total_len)))
        bc_noisy_block_id = arena.stage(_from_long_array(full_blk_arr, (batch, total_len)))
        noisy_time_cond_map = arena.stage(_from_long_array(noisy_time_arr))
    else:
        rotary_positions_cpu = _from_long_array(rot_arr, (batch, seq_len))
        is_any_modality = arena.stage(is_any_mod_cpu)
        rotary_positions = arena.stage(rotary_positions_cpu)

    return _SequenceMasks(
        is_any_modality = is_any_modality,
        rotary_positions = rotary_positions,
        attn_row_end = attn_row_end,
        time_cond_map = time_cond_map,
        is_any_mod_cpu = is_any_mod_cpu,
        rotary_positions_cpu = rotary_positions_cpu,
        type_tok_counts = type_tok_counts,
        last_mod_proj_len = last_mod_proj_len,
        max_rotary_pos_plus_one = max_rotary_pos_plus_one,
        noisy_len = noisy_len,
        bc_clean_row_end = bc_clean_row_end,
        bc_noisy_block_id = bc_noisy_block_id,
        noisy_time_cond_map = noisy_time_cond_map,
        noisy_scatter_by_mod = noisy_scatter_by_mod,
        bc_noisy_blocks = bc_noisy_blocks
    )

def _build_sequence_layout(
    sig: tuple[tuple, ...],
    proj_axial_by_mod: list[tuple[int, ...]],
    proj_len_by_mod: list[int],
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
    withheld_set: set[tuple[int, int]] | None = None
) -> _SequenceLayout:
    # walk the batch signature once to compute token offsets and stage CPU layout buffers into `arena`

    sos_id = int(model.sos_id)
    eos_id = int(model.eos_id)
    has_pos_emb_by_type = tuple(
        need_axial_pos_emb and exists(model.get_modality_info(m).pos_emb_mlp)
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
    text_idx = mod_idx = 0
    has_scalars = False

    for sample_sig in sig:
        offset = 0
        meta_writes: list[tuple[int, array.array | int, bool]] = []
        user_spans: list[tuple[int, int, bool]] = []
        mod_pos: list[tuple[int, int, int]] = []
        item_spans = []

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
            precede = succeed = 0

            if not return_embed:
                mk = (p_axial, mtype)
                meta = local_meta_cache.get(mk)
                if not exists(meta):
                    meta = _get_cached_meta_ints(model, p_axial, mtype)
                    local_meta_cache[mk] = meta
                prefix_arr, eom_id = meta
                precede, succeed = len(prefix_arr), 1
                meta_writes.append((offset, prefix_arr, False))
                meta_writes.append((offset + precede + p_len, eom_id, False))

            scatter_off = offset + precede
            item_end = scatter_off + p_len + succeed
            scatter_by_mod[mod_idx] = scatter_off
            mod_pos.append((mtype, scatter_off, p_len))
            item_spans.append(('modality', mod_idx, offset, scatter_off, item_end, p_len))

            if has_pos_emb_by_type[mtype]:
                pos_emb_shapes_by_type[mtype].append(p_axial)

            mod_idx += 1
            offset = item_end

        if prepend_sos_eos:
            meta_writes.append((offset, eos_id, True))
            offset += 1

        total_lens.append(offset)
        meta_writes_all.append(meta_writes)
        user_spans_all.append(user_spans)
        modality_positions.append(tuple(mod_pos))
        sample_item_spans.append(tuple(item_spans))

    max_len = max(total_lens, default = 0)
    total_tokens = sum(total_lens)
    seq_len = (max_len - 1) if (return_loss and max_len > 0) else max_len
    is_dense_text = (total_mod_count == 0 and not prepend_sos_eos and all(length == max_len for length in total_lens))

    text_mode, text_span, template, user_mask, text_dest, text_or_meta_cpu = _build_text_buffers(
        batch, max_len, meta_writes_all, user_spans_all, text_idx, is_dense_text, model.ignore_index, arena
    )

    masks = _build_sequence_masks(
        batch, seq_len, max_modalities, model.num_modalities, modality_positions, arena,
        block_causal = block_causal, withheld_set = withheld_set, total_mod_count = total_mod_count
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
        is_any_modality = masks.is_any_modality,
        rotary_positions = masks.rotary_positions,
        attn_row_end = masks.attn_row_end,
        time_cond_map = masks.time_cond_map,
        sample_item_spans = tuple(sample_item_spans),
        modality_positions = tuple(modality_positions),
        scatter_by_mod = scatter_by_mod,
        last_mod_proj_len = masks.last_mod_proj_len,
        max_rotary_pos_plus_one = masks.max_rotary_pos_plus_one,
        type_tok_counts = masks.type_tok_counts,
        pos_emb_shapes_by_type = pos_emb_shapes_by_type,
        is_any_mod_cpu = masks.is_any_mod_cpu,
        text_or_meta_cpu = text_or_meta_cpu,
        rotary_positions_cpu = masks.rotary_positions_cpu,
        noisy_len = masks.noisy_len,
        bc_clean_row_end = masks.bc_clean_row_end,
        bc_noisy_block_id = masks.bc_noisy_block_id,
        noisy_time_cond_map = masks.noisy_time_cond_map,
        noisy_scatter_by_mod = masks.noisy_scatter_by_mod,
        bc_noisy_blocks = masks.bc_noisy_blocks,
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
    return_embed: bool,
    need_axial_pos_emb: bool,
    run_encoders: bool,
    need_velocity_matching: bool,
    velocity_consistency_delta_time: float,
    block_causal: bool = False,
    dual_ctx: DualTimestepContext | None = None,
    skip_normalizer_update_types: set[int] | None = None
) -> tuple[CompiledPlan, list[GroupOutput], Tensor, Tensor, Tensor | None, Tensor | None]:

    batch = len(scan.signature)
    time_schedule = TimeSchedule.build(scan.num_modalities, model, device, signature = scan.signature)
    max_modalities = time_schedule.max_modalities
    withheld_set = set(scan.withheld_mod_coords) if (block_causal and scan.withheld_mod_coords) else None

    times, times_aligned, orig_times = time_schedule.sample(
        times, num_modalities_to_times_fn, batch, device,
        need_velocity_matching, velocity_consistency_delta_time,
        withheld_mod_coords = scan.withheld_mod_coords,
        block_causal = block_causal,
        model = model
    )

    context_times = sample_context_times(
        batch, max_modalities, model.block_causal_context_noise,
        scan.withheld_mod_coords, device, model.training,
        clean_prob = model.block_causal_context_clean_prob
    ) if block_causal else None

    # 1. resolve modality groups and determine projected shapes (statically when shape-preserving
    #    so every plan metadata tensor coalesces into ONE H2D transfer, or dynamically for encoders/UNets)

    groups, full_mod_indices, total_mod_count, type_counts, deferred_sels = _resolve_groups(
        scan.signature, model,
        strategy = strategy, run_encoders = run_encoders,
        need_axial_pos_emb = need_axial_pos_emb, max_modalities = max_modalities,
        block_causal = block_causal, withheld_set = withheld_set
    )

    arena = _DeviceArena()
    proj_axial_by_mod = [()] * total_mod_count
    proj_len_by_mod = [0] * total_mod_count
    enc_len_by_mod = [0] * total_mod_count

    all_static = all(
        not gp.has_encoder and _is_shape_preserving_proj(model.get_modality_info(gp.modality_type).latent_to_model)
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

            _populate_group_shapes(gp, mod_idxs, enc_shapes, proj_axial, proj_axial_by_mod, proj_len_by_mod, enc_len_by_mod, arena, block_causal = block_causal)

        group_outputs: list[GroupOutput] | None = None
    else:
        if deferred_sels:
            time_arena = _DeviceArena()
            for g_idx, attr, t_cpu in deferred_sels:
                time_arena.bind(groups[g_idx], attr, t_cpu)
            time_arena.commit(device)

        group_outputs = []
        for gp, mod_idxs in zip(groups, full_mod_indices):
            g_out, proj_axial, enc_shapes = gp.execute(
                scan.mod_tensors, times_aligned, model, device,
                return_loss = return_loss,
                validate = True, block_causal = block_causal, context_times = context_times,
                dual_ctx = dual_ctx, withheld_set = dual_withheld_set,
                skip_normalizer_update = gp.modality_type in skip_norm
            )
            _populate_group_shapes(gp, mod_idxs, enc_shapes, proj_axial, proj_axial_by_mod, proj_len_by_mod, enc_len_by_mod, arena, block_causal = block_causal)
            group_outputs.append(g_out)

    # 2. stage sequence layout buffers into the arena

    layout = _build_sequence_layout(
        scan.signature, proj_axial_by_mod, proj_len_by_mod, model, arena,
        batch, max_modalities, total_mod_count,
        prepend_sos_eos = prepend_sos_eos, return_loss = return_loss,
        return_embed = return_embed, need_axial_pos_emb = need_axial_pos_emb,
        block_causal = block_causal, withheld_set = withheld_set
    )
    max_len, seq_len, total_tokens = layout.max_len, layout.seq_len, layout.total_tokens
    noisy_len = layout.noisy_len

    # 3. stage group extraction selectors, token assembly & text loss indices

    mod_dest_arr = array.array('q')
    uniform_cat_span: tuple[int, int] | None = None

    for gp, mod_idxs in zip(groups, full_mod_indices):
        rec_offs = tuple(layout.scatter_by_mod[i] for i in mod_idxs)
        gp.scatter_offsets = rec_offs

        # uniform 1-per-sample slice (e.g. MNIST) -> zero-copy view `embed[:, s:e]`

        is_uniform_slice = (
            gp.mode == 'stacked' and
            batch > 0 and
            gp.proj_length > 0 and
            len(mod_idxs) == batch and
            gp.batch_indices == tuple(range(batch)) and
            all(off == rec_offs[0] for off in rec_offs[1:]) and
            rec_offs[0] + gp.proj_length <= seq_len
        )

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

    noisy_dest_slot = None
    noisy_uniform_direct = False

    if block_causal and noisy_len > 0:
        noisy_dest_arr = array.array('q')
        num_noisy_groups = sum(1 for gp in groups if gp.has_noisy)

        for gp, mod_idxs in zip(groups, full_mod_indices):
            if not gp.has_noisy:
                continue

            part_locals = tuple(range(len(mod_idxs))) if not exists(gp.noisy_local_indices) else gp.noisy_local_indices
            part_b = tuple(gp.batch_indices[li] for li in part_locals)
            part_offs = tuple(layout.noisy_scatter_by_mod[mod_idxs[li]] for li in part_locals)
            part_lens = tuple(gp.record_proj_lengths[li] for li in part_locals)

            is_noisy_uniform = (
                gp.mode == 'stacked' and
                batch > 0 and
                gp.proj_length > 0 and
                len(part_locals) == batch and
                part_b == tuple(range(batch)) and
                all(off == part_offs[0] for off in part_offs[1:]) and
                part_offs[0] + gp.proj_length <= noisy_len
            )

            # direct reshape when every sample has the same k >= 2 stacked modalities in order

            k_per_sample = len(part_locals) // batch if (batch > 0 and divisible_by(len(part_locals), batch)) else 0
            is_noisy_uniform_multi = (
                not is_noisy_uniform and
                num_noisy_groups == 1 and
                gp.mode == 'stacked' and
                gp.proj_length > 0 and
                k_per_sample >= 2 and
                k_per_sample * gp.proj_length == noisy_len and
                all(
                    part_b[b * k_per_sample + j] == b and part_offs[b * k_per_sample + j] == j * gp.proj_length
                    for b in range(batch) for j in range(k_per_sample)
                )
            )

            if is_noisy_uniform:
                gp.noisy_extract_sel = slice(part_offs[0], part_offs[0] + gp.proj_length)
                if num_noisy_groups == 1 and part_offs[0] == 0 and gp.proj_length == noisy_len:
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

        if not noisy_uniform_direct:
            noisy_dest_slot = arena.stage(_from_long_array(noisy_dest_arr))

    non_mod_buf_slot = token_dest_slot = None
    if total_mod_count > 0 and not exists(uniform_cat_span):
        non_mod_cpu = torch.nonzero(~layout.is_any_mod_cpu.view(-1), as_tuple = False).squeeze(-1)
        non_mod_buf_cpu = non_mod_cpu if (seq_len == max_len or seq_len == 0) else (non_mod_cpu + (non_mod_cpu // seq_len))
        non_mod_buf_slot = arena.stage(non_mod_buf_cpu)
        token_dest_slot = arena.stage(cat((non_mod_cpu, _from_long_array(mod_dest_arr)), dim = 0))

    text_loss_all = False
    text_loss_slot = text_loss_buf_slot = None
    valid_text_mask_cpu = None
    if return_loss and seq_len > 0:
        with cached_tensor_context():
            valid_text_mask_cpu = (~layout.is_any_mod_cpu) & layout.text_or_meta_cpu[:, 1:]
        if valid_text_mask_cpu.all():
            text_loss_all = True
        elif valid_text_mask_cpu.any():
            tl_sel_cpu = torch.nonzero(valid_text_mask_cpu.view(-1), as_tuple = False).squeeze(-1)
            text_loss_slot = arena.stage(tl_sel_cpu)
            text_loss_buf_slot = arena.stage(tl_sel_cpu + (tl_sel_cpu // seq_len) + 1)

    # 4. single coalesced H2D commit, then execute static groups

    arena.commit(device)

    if not exists(group_outputs):
        group_outputs = [
            gp.execute(
                scan.mod_tensors, times_aligned, model, device,
                return_loss = return_loss,
                block_causal = block_causal, context_times = context_times,
                dual_ctx = dual_ctx, withheld_set = dual_withheld_set,
                skip_normalizer_update = gp.modality_type in skip_norm
            )[0]
            for gp in groups
        ]

    text_plan = TextPlan(
        template = layout.template.tensor,
        user_mask = layout.user_mask.tensor,
        mode = layout.text_mode,
        span = layout.text_span,
        dest_idx = _slot_val(layout.text_dest),
        has_scalars = layout.has_scalars
    )

    is_any_modality = layout.is_any_modality.tensor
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
            time_cond_map = layout.time_cond_map.tensor

        pos_emb_coords = {
            mtype: tuple(_get_arange(model, device, d, dtype = torch.float).unsqueeze(-1) for d in dims)
            for mtype, dims in pos_emb_max_dims.items()
        }

    withheld_key = tuple(scan.withheld_mod_coords) if (block_causal and scan.withheld_mod_coords) else None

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
        last_modality_proj_length = layout.last_mod_proj_len,
        is_any_modality = is_any_modality,
        rotary_positions = layout.rotary_positions.tensor,
        attn_row_end = layout.attn_row_end.tensor,
        max_rotary_pos_plus_one = layout.max_rotary_pos_plus_one,
        modality_loss_weight_vals = tuple(c / total_tokens if total_tokens > 0 else 0.0 for c in layout.type_tok_counts),
        pos_emb_max_dims = pos_emb_max_dims,
        pos_emb_coords = pos_emb_coords,
        attn_mask_base_key = (device_key(device), seq_len, layout.modality_positions, block_causal, withheld_key),
        block_causal = block_causal,
        noisy_len = noisy_len,
        bc_clean_row_end = _slot_val(layout.bc_clean_row_end),
        bc_noisy_block_id = _slot_val(layout.bc_noisy_block_id),
        noisy_dest_idx = _slot_val(noisy_dest_slot),
        noisy_uniform_direct = noisy_uniform_direct,
        noisy_time_cond_map = _slot_val(layout.noisy_time_cond_map),
        bc_noisy_blocks = layout.bc_noisy_blocks,
        sample_total_lens = layout.sample_total_lens,
        _valid_text_mask_cpu = valid_text_mask_cpu,
        _rotary_positions_cpu = layout.rotary_positions_cpu,
        mod_enc_lengths = tuple(enc_len_by_mod)
    )

    return plan, group_outputs, times, times_aligned, orig_times, context_times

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
    dual_ctx: DualTimestepContext | None = None
) -> PreparedBatch:

    input_times = times
    scan = scan_raw_batch(modalities)
    withheld_key = tuple(scan.withheld_mod_coords) if (block_causal and scan.withheld_mod_coords) else None
    plan_key = (
        device_key(device), strategy, return_loss, return_embed,
        prepend_sos_eos, need_axial_pos_emb, run_encoders, model.ignore_index,
        block_causal, withheld_key, scan.signature
    )

    plan_cache = get_lru_cache(model, '_forward_plan_cache', max_size = 128)
    plan: CompiledPlan | None = plan_cache.get(plan_key)
    staged_text = None
    context_times = None
    updated_normalizers: set[int] = set()

    if exists(plan):
        # stage user text H2D upfront before GPU compute to overlap host transfer

        staged_text = plan.text_plan.stage(scan.user_text, device)

        times, times_aligned, orig_times = plan.time_schedule.sample(
            input_times, num_modalities_to_times_fn, plan.batch, device,
            need_velocity_matching, velocity_consistency_delta_time,
            withheld_mod_coords = scan.withheld_mod_coords,
            block_causal = block_causal,
            model = model
        )

        context_times = sample_context_times(
            plan.batch, plan.time_schedule.max_modalities, model.block_causal_context_noise,
            scan.withheld_mod_coords, device, model.training,
            clean_prob = model.block_causal_context_clean_prob
        ) if block_causal else None

        group_outputs = []
        shapes_valid = True

        dual_withheld_set = _dual_withheld_set(scan, block_causal, dual_ctx)

        for gp in plan.groups:
            g_out, proj_axial, enc_shapes = gp.execute(
                scan.mod_tensors, times_aligned, model, device,
                return_loss = return_loss,
                block_causal = block_causal, context_times = context_times,
                dual_ctx = dual_ctx, withheld_set = dual_withheld_set
            )
            if gp.has_normalizer and model.training and return_loss:
                updated_normalizers.add(gp.modality_type)
            if gp.mode == 'stacked':
                valid = (proj_axial == gp.proj_shape)
            elif gp.has_encoder:
                valid = (enc_shapes == gp.record_enc_shapes)
            else:
                flat_out = g_out.clean_packed if block_causal else g_out.packed
                valid = (flat_out.shape[0] == gp.proj_length)
            if not valid:
                shapes_valid = False
                break
            group_outputs.append(g_out)

        if not shapes_valid:
            plan = staged_text = None
            if exists(dual_ctx):
                dual_ctx.reset_for_recompile()

    if not exists(plan):
        plan, group_outputs, times, times_aligned, orig_times, context_times = _compile_plan(
            scan, input_times, num_modalities_to_times_fn, model, device,
            strategy = strategy, prepend_sos_eos = prepend_sos_eos, return_loss = return_loss,
            return_embed = return_embed, need_axial_pos_emb = need_axial_pos_emb,
            run_encoders = run_encoders, need_velocity_matching = need_velocity_matching,
            velocity_consistency_delta_time = velocity_consistency_delta_time,
            block_causal = block_causal, dual_ctx = dual_ctx,
            skip_normalizer_update_types = updated_normalizers
        )
        plan_cache.put(plan_key, plan)

    group_outputs = plan.apply_pos_embs(group_outputs, model)

    if not exists(staged_text):
        staged_text = plan.text_plan.stage(scan.user_text, device)

    text_buf = plan.text_plan.fill(staged_text, model, prob_uncond, device, dual_ctx = dual_ctx)
    text_labels = text_buf[:, 1:] if return_loss else None
    has_cfg_drop = (model.training and prob_uncond > 0) or (exists(dual_ctx) and dual_ctx.is_teacher and exists(dual_ctx.text_drop_sample))

    if exists(scan.custom_specs):
        (
            text_weights, text_loss_sel, text_loss_buf_sel,
            excluded_spans, excluded_key, record_custom_weights
        ) = plan.build_custom_specs(scan, return_loss)
    else:
        text_weights = excluded_spans = excluded_key = record_custom_weights = None
        text_loss_sel, text_loss_buf_sel = plan.text_loss_sel, plan.text_loss_buf_sel

    tokens = plan.assemble_tokens(text_buf, group_outputs, model)
    times_cond = plan.compute_times_cond(times_aligned, context_times = context_times, group_outputs = group_outputs)

    if return_loss and is_student_dual(dual_ctx):
        record_dual_masks(dual_ctx, *plan.compute_dual_masks(group_outputs))

    return PreparedBatch(
        plan = plan,
        tokens = tokens,
        text_buf = text_buf,
        text_labels = text_labels,
        text_weights = text_weights,
        times = times,
        orig_times = orig_times,
        times_cond = times_cond,
        excluded_spans = excluded_spans,
        excluded_key = excluded_key,
        group_outputs = group_outputs,
        record_custom_weights = record_custom_weights,
        has_cfg_drop = has_cfg_drop,
        text_loss_sel = text_loss_sel,
        text_loss_buf_sel = text_loss_buf_sel
    )
