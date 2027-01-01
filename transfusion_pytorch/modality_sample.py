from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor, cat, is_tensor, stack, tensor

from torch_einops_utils.shape import default, exists

from .attn_rules import Chunk, is_key as is_modality_key

if TYPE_CHECKING:
    from .codecs import SampleSchema

# types & constants

ModalityKey = int | str
ItemLossWeight = bool | int | float | Tensor | list

_INT_DTYPES = (torch.int32, torch.int64)
_MISSING = object()
TEXT_KEY = 'text'

# helpers

def is_int_tensor(t: Any) -> bool:
    return is_tensor(t) and t.dtype in _INT_DTYPES

def same_modality_key(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b

def _unique_keys(keys: Iterable[ModalityKey]) -> tuple[ModalityKey, ...]:
    seen: list[ModalityKey] = []
    for key in keys:
        if not any(same_modality_key(k, key) for k in seen):
            seen.append(key)
    return tuple(seen)

def _format_value(v: Any) -> str:
    if is_tensor(v):
        dtype = str(v.dtype).removeprefix('torch.')
        dims = ', '.join(str(s) for s in v.shape)
        return f'{dtype}[{dims}]'
    if isinstance(v, Path):
        return f'Path({str(v)!r})'
    if isinstance(v, str):
        preview = v if len(v) <= 24 else v[:21] + '...'
        return f'str({preview!r})'
    return type(v).__name__

def _smart_tensor_to(t: Tensor, *args, **kwargs) -> Tensor:
    # preserve integer / bool dtypes when moving a sample with a floating dtype cast

    if not t.is_floating_point():
        target_dtype = kwargs.get('dtype') or next((a for a in args if isinstance(a, torch.dtype)), None)
        if exists(target_dtype) and target_dtype.is_floating_point:
            args = tuple(a for a in args if not isinstance(a, torch.dtype))
            kwargs = {k: v for k, v in kwargs.items() if k != 'dtype'}
            return t.to(*args, **kwargs) if (args or kwargs) else t

    return t.to(*args, **kwargs)

def _apply_weight_op(lw: Any, fn: Callable[[Tensor], Tensor], target_device: torch.device, *, move_device: bool) -> Any:
    if not is_tensor(lw):
        return lw
    if move_device:
        return lw.to(device = target_device)
    if fn is Tensor.detach:
        return lw.detach()
    if fn is Tensor.clone:
        return lw.clone()
    return lw

def _chunk_config(c: Chunk) -> tuple:
    return (c.tag, c.attend_to, c.ignore, c.attend_chunks, c.ignore_chunks, c.attended_by, c.cross_attn)

def _items_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if is_tensor(a) or is_tensor(b):
        return (
            is_tensor(a) and is_tensor(b)
            and a.dtype == b.dtype
            and a.device == b.device
            and a.shape == b.shape
            and bool(torch.equal(a, b))
        )
    if isinstance(a, Chunk) or isinstance(b, Chunk):
        return isinstance(a, Chunk) and isinstance(b, Chunk) and (
            _items_equal(a.item, b.item)
            and _items_equal(a.loss_weight, b.loss_weight)
            and _chunk_config(a) == _chunk_config(b)
        )
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_items_equal(x, y) for x, y in zip(a, b))
    return a == b

def _strip_text_ids(t: Tensor, num_text_tokens: int, *, ignore_index: int | None = None) -> tuple[Tensor, Tensor]:
    flat = t.reshape(-1)
    mask = (flat >= 0) & (flat < num_text_tokens)
    if exists(ignore_index):
        mask = mask | (flat == ignore_index)
    return flat[mask], mask

# shared validation primitives (single source of truth across containers, codecs, and model forward)

def validate_modality_key(key: Any, *, context: str = 'modality key') -> ModalityKey:
    assert is_modality_key(key), (
        f'{context} must be a non-empty str or non-negative int (not bool), received {type(key).__name__}: {key!r}'
    )
    if isinstance(key, str):
        assert len(key) > 0, f'{context} cannot be an empty string'
    else:
        assert key >= 0, f'integer {context} must be non-negative, received {key}'
    return key

def _assert_learned_loss_weight(key: ModalityKey, lw: Any, *, prefix: str = '') -> None:
    assert not exists(lw) or isinstance(lw, bool), (
        f'{prefix}learned token block {key!r} only supports None, True, or False loss_weight, received {lw!r}'
    )

def validate_loss_weight(
    loss_weight: Any,
    *,
    modality_type: ModalityKey | None = None,
    allow_batched: bool = True
) -> None:
    if not exists(loss_weight) or isinstance(loss_weight, bool):
        return

    ctx = f' for modality {modality_type!r}' if exists(modality_type) else ''

    if isinstance(loss_weight, (int, float)):
        val = float(loss_weight)
        assert math.isfinite(val) and val >= 0., f'scalar loss_weight{ctx} must be finite and >= 0, received {loss_weight!r}'
        return

    if isinstance(loss_weight, (list, tuple)):
        assert len(loss_weight) > 0, f'per-token loss_weight list{ctx} cannot be empty'
        if allow_batched and any(isinstance(el, (list, tuple, Tensor)) for el in loss_weight):
            for el in loss_weight:
                validate_loss_weight(el, modality_type = modality_type, allow_batched = False)
            return
        try:
            t = tensor(loss_weight)
        except Exception as exc:
            raise AssertionError(f'invalid per-token loss_weight sequence{ctx}: {exc}') from exc
        if not (t.dtype == torch.bool or t.is_floating_point() or t.is_complex()):
            t = t.float()
        validate_loss_weight(t, modality_type = modality_type, allow_batched = allow_batched)
        return

    if is_tensor(loss_weight):
        assert loss_weight.dtype == torch.bool or loss_weight.is_floating_point(), (
            f'per-token loss_weight tensor{ctx} must be Bool or Float, received {loss_weight.dtype}'
        )
        if loss_weight.is_floating_point() and loss_weight.device.type == 'cpu' and loss_weight.numel() > 0:
            assert bool(torch.isfinite(loss_weight).all()), f'per-token loss_weight tensor{ctx} contains NaN or Inf'
            min_w = float(loss_weight.amin().item())
            assert min_w >= 0., f'per-token loss_weight tensor{ctx} must be >= 0, received min {min_w}'
        return

    raise AssertionError(
        f'invalid loss_weight{ctx} - must be None, bool, non-negative number, or Bool/Float tensor or list, '
        f'received {type(loss_weight).__name__}: {loss_weight!r}'
    )

def validate_item_payload(modality_type: ModalityKey, payload: Any) -> Tensor:
    assert exists(payload), (
        f'payload for modality {modality_type!r} cannot be None; '
        f'for learned token blocks pass bare {modality_type!r} (or a custom embedding tensor)'
    )
    assert is_tensor(payload), (
        f'expected torch.Tensor payload for modality {modality_type!r}, received {type(payload).__name__}: {payload!r}; '
        f'for raw non-tensor values pass `allow_raw = True` and call `.encode(schema)`'
    )
    if modality_type == TEXT_KEY:
        assert is_int_tensor(payload), f'text payload must have dtype torch.int32 or torch.int64, received {payload.dtype}'
    else:
        assert payload.dtype in _INT_DTYPES or payload.is_floating_point() or payload.dtype == torch.bool, (
            f'unsupported tensor dtype {payload.dtype} for modality {modality_type!r}'
        )
    return payload

def validate_token_range(
    t: Tensor,
    upper: int,
    *,
    label: str = 'text token IDs',
    ignore_index: int | None = None,
    hint: str = ''
) -> None:
    if t.numel() == 0:
        return
    vals = t[(t != -1) & (t != ignore_index)] if exists(ignore_index) else t
    if vals.numel() == 0:
        return

    min_id, max_id = int(vals.amin().item()), int(vals.amax().item())
    if min_id < 0 or max_id >= upper:
        ign = f' (or ignore_index={ignore_index})' if exists(ignore_index) else ''
        suffix = f'; {hint}' if hint else ''
        raise AssertionError(f'{label} must be in [0, {upper}){ign}, received [{min_id}, {max_id}]{suffix}')

def validate_continuous_tensor(
    t: Tensor,
    *,
    label: str,
    dim_latent: int | None = None,
    num_dim: int | None = None,
    channel_first: bool = False
) -> None:
    assert is_tensor(t), f'{label}: expected torch.Tensor, received {type(t).__name__}'
    assert t.is_floating_point(), f'{label}: expected floating-point tensor, received dtype {t.dtype}'
    assert t.ndim >= 1, f'{label}: continuous tensor cannot be 0D scalar, received shape {tuple(t.shape)}'

    if exists(dim_latent):
        c_dim = 0 if channel_first else -1
        if t.shape[c_dim] != dim_latent:
            other_dim = -1 if channel_first else 0
            flip_hint = (
                f' (opposite axis {other_dim} equals dim_latent={dim_latent}; check `channel_first_latent={channel_first}`)'
                if t.ndim >= 2 and t.shape[other_dim] == dim_latent
                else f', check `channel_first_latent={channel_first}`'
            )
            raise AssertionError(
                f'{label}: dim_latent mismatch - expected {dim_latent} at axis {c_dim}, '
                f'received {t.shape[c_dim]} for shape {tuple(t.shape)}{flip_hint}'
            )

    assert not exists(num_dim) or (t.ndim - 1) == num_dim, (
        f'{label}: expected {num_dim} spatial dims, received {t.ndim - 1} for shape {tuple(t.shape)}'
    )

def _validate_text_ndim(t: Tensor, *, batched: bool, pos: str = '') -> None:
    if batched:
        assert t.ndim == 2, f'batched text tensor{pos} must be 2D (batch, seq), received shape {tuple(t.shape)}'
    else:
        assert t.ndim <= 1, (
            f'text tensor{pos} in an unbatched sample must be 0D or 1D, received shape {tuple(t.shape)}; '
            f'for batched text use `ModalityBatch` or `list[ModalitySample]`'
        )

def stack_batch_loss_weights(lws: list[ItemLossWeight | None]) -> Any:
    if all(not exists(w) for w in lws):
        return None
    first = lws[0]
    if all(w is first or (not is_tensor(w) and not is_tensor(first) and type(w) is type(first) and w == first) for w in lws):
        return first
    if all(is_tensor(w) for w in lws) and all(w.shape == first.shape for w in lws):
        return stack(lws, dim = 0)
    if all(isinstance(w, bool) for w in lws):
        return tensor(lws, dtype = torch.bool)
    if all(isinstance(w, (int, float)) and not isinstance(w, bool) for w in lws):
        return tensor(lws, dtype = torch.float32)
    return list(lws)

def unbind_batch_loss_weight(lw: Any, batch_size: int) -> list[Any]:
    if not exists(lw) or isinstance(lw, (bool, int, float)):
        return [lw] * batch_size

    if is_tensor(lw):
        cast = bool if lw.dtype == torch.bool else float
        if lw.ndim == 0:
            return [cast(lw.item())] * batch_size
        assert lw.shape[0] == batch_size, f'batched loss_weight leading dim ({lw.shape[0]}) must match batch size ({batch_size})'
        return [cast(v.item()) for v in lw] if lw.ndim == 1 else list(lw.unbind(dim = 0))

    if isinstance(lw, list):
        assert len(lw) == batch_size, f'batched loss_weight list length ({len(lw)}) must match batch size ({batch_size})'
        return lw

    raise AssertionError(f'unsupported batched loss_weight: {lw!r}')

# validated tuple-compatible ModalityItem

class _ModalityItemBase(NamedTuple):
    modality_type: ModalityKey
    tensor: Any
    loss_weight: ItemLossWeight | None = None

class ModalityItem(_ModalityItemBase):
    """ Tuple-compatible typed modality entry `(modality_type, tensor[, loss_weight])` with eager validation. """

    def __new__(
        cls,
        modality_type: ModalityKey,
        tensor: Any,
        loss_weight: ItemLossWeight | None = None,
        *,
        allow_raw: bool = False
    ):
        validate_modality_key(modality_type)
        if allow_raw:
            assert exists(tensor), f'payload for modality {modality_type!r} cannot be None'
        else:
            validate_item_payload(modality_type, tensor)
        if exists(loss_weight):
            validate_loss_weight(loss_weight, modality_type = modality_type)
        return super().__new__(cls, modality_type, tensor, loss_weight)

    @property
    def key(self) -> ModalityKey:
        return self.modality_type

    @property
    def value(self) -> Any:
        return self.tensor

    @property
    def is_raw(self) -> bool:
        return not is_tensor(self.tensor)

    @property
    def shape(self) -> tuple[int, ...] | None:
        return tuple(self.tensor.shape) if is_tensor(self.tensor) else None

    @property
    def dtype(self) -> torch.dtype | None:
        return self.tensor.dtype if is_tensor(self.tensor) else None

    @property
    def device(self) -> torch.device | None:
        return self.tensor.device if is_tensor(self.tensor) else None

    def with_loss_weight(self, loss_weight: ItemLossWeight | None) -> ModalityItem:
        return ModalityItem(self.modality_type, self.tensor, loss_weight, allow_raw = self.is_raw)

    def with_tensor(self, new_tensor: Any, *, allow_raw: bool | None = None) -> ModalityItem:
        return ModalityItem(self.modality_type, new_tensor, self.loss_weight, allow_raw = default(allow_raw, not is_tensor(new_tensor)))

    def with_key(self, new_key: ModalityKey) -> ModalityItem:
        return ModalityItem(new_key, self.tensor, self.loss_weight, allow_raw = self.is_raw)

    def _map_tensor(self, fn: Callable[[Tensor], Tensor], *, move_device: bool = False) -> ModalityItem:
        if not is_tensor(self.tensor):
            return self
        new_t = fn(self.tensor)
        new_lw = _apply_weight_op(self.loss_weight, fn, new_t.device, move_device = move_device)
        return ModalityItem(self.modality_type, new_t, new_lw)

    def to(self, *args, **kwargs) -> ModalityItem:
        return self._map_tensor(lambda t: _smart_tensor_to(t, *args, **kwargs), move_device = True)

    def cpu(self) -> ModalityItem:
        return self._map_tensor(Tensor.cpu, move_device = True)

    def detach(self) -> ModalityItem:
        return self._map_tensor(Tensor.detach)

    def clone(self) -> ModalityItem:
        return self._map_tensor(Tensor.clone)

    def __repr__(self) -> str:
        lw = f', loss_weight={self.loss_weight!r}' if exists(self.loss_weight) else ''
        return f'ModalityItem({self.modality_type!r}, {_format_value(self.tensor)}{lw})'

# canonical item decomposition & normalization

class _Slot(NamedTuple):
    outer: Chunk | None
    key: ModalityKey
    value: Any
    loss_weight: ItemLossWeight | None
    is_learned: bool
    bare_float: bool

    def rebuild(
        self,
        *,
        key: ModalityKey | None = None,
        value: Any = _MISSING,
        loss_weight: Any = _MISSING,
        allow_raw: bool = False
    ) -> Any:
        k = default(key, self.key)
        v = self.value if value is _MISSING else value
        lw = self.loss_weight if loss_weight is _MISSING else loss_weight
        chunk_lw, inner_lw = (lw, None) if (exists(self.outer) and exists(self.outer.loss_weight)) else (None, lw)

        if self.is_learned:
            inner: Any = k if isinstance(k, str) else (k,)
        elif (k == TEXT_KEY or (self.bare_float and k == 0)) and is_tensor(v):
            inner = (v, inner_lw) if exists(inner_lw) else v
        else:
            inner = ModalityItem(k, v, inner_lw, allow_raw = allow_raw or not is_tensor(v))

        return replace(self.outer, item = inner, loss_weight = chunk_lw) if exists(self.outer) else inner

def _decompose_item(item: Any) -> _Slot:
    outer = item if isinstance(item, Chunk) else None
    inner = outer.item if exists(outer) else item
    outer_lw = outer.loss_weight if exists(outer) else None

    if isinstance(inner, str):
        return _Slot(outer, inner, None, outer_lw, True, False)

    if isinstance(inner, tuple):
        if len(inner) == 1 and is_modality_key(inner[0]):
            return _Slot(outer, inner[0], None, outer_lw, True, False)
        if len(inner) in (2, 3) and is_modality_key(inner[0]):
            lw = outer_lw if exists(outer_lw) else (inner[2] if len(inner) == 3 else None)
            return _Slot(outer, inner[0], inner[1], lw, False, False)
        if len(inner) in (1, 2) and is_tensor(inner[0]):
            t = inner[0]
            lw = outer_lw if exists(outer_lw) else (inner[1] if len(inner) == 2 else None)
            is_text = is_int_tensor(t)
            return _Slot(outer, TEXT_KEY if is_text else 0, t, lw, False, not is_text)

    if is_tensor(inner):
        is_text = is_int_tensor(inner)
        return _Slot(outer, TEXT_KEY if is_text else 0, inner, outer_lw, False, not is_text)

    raise AssertionError(f'invalid sample item of type {type(item).__name__}: {item!r}')

def _normalize_tuple_item(item: tuple, *, allow_raw: bool, pos: str, index: int | None, batched: bool) -> Any:
    assert len(item) >= 1, f'empty tuple `()`{pos} is not a valid sample item'
    first = item[0]

    if len(item) == 1:
        assert is_modality_key(first), (
            f'1-tuple item{pos} must be a learned token key `(key,)`, received ({type(first).__name__}: {first!r},)'
        )
        return (validate_modality_key(first, context = f'learned token key{pos}'),)

    assert not isinstance(first, bool), f'sample item{pos} cannot use bool {first!r} as a modality key'

    if is_modality_key(first):
        assert len(item) in (2, 3), (
            f'keyed modality tuple{pos} for {first!r} must have 2 or 3 elements `(key, tensor[, loss_weight])`, '
            f'received length {len(item)}'
        )
        key = validate_modality_key(first, context = f'modality key{pos}')
        payload, lw = item[1], (item[2] if len(item) == 3 else None)
        if exists(lw):
            validate_loss_weight(lw, modality_type = key, allow_batched = batched)

        if key == TEXT_KEY:
            if not allow_raw:
                validate_item_payload(TEXT_KEY, payload)
            if is_tensor(payload):
                assert is_int_tensor(payload), f'text tensor{pos} must be int32/int64, received {payload.dtype}'
                _validate_text_ndim(payload, batched = batched, pos = pos)
                return (payload, lw) if exists(lw) else payload
            return ModalityItem(TEXT_KEY, payload, lw, allow_raw = True)

        if not allow_raw:
            validate_item_payload(key, payload)
            if batched:
                assert payload.ndim >= 1, f'batched tensor{pos} for modality {key!r} must include a batch dim'

        if isinstance(item, ModalityItem) and item.tensor is payload and item.loss_weight is lw:
            return item
        return ModalityItem(key, payload, lw, allow_raw = allow_raw)

    if is_tensor(first):
        assert len(item) == 2, (
            f'unkeyed tensor tuple{pos} must have 2 elements `(tensor, loss_weight)`, received length {len(item)}'
        )
        validate_loss_weight(item[1], allow_batched = batched)
        return (_normalize_item(first, allow_raw = allow_raw, index = index, batched = batched), item[1])

    raise AssertionError(
        f'invalid tuple item{pos}: first element must be a modality key or Tensor, '
        f'received {type(first).__name__}: {first!r}'
    )

def _is_generate_spec(x: Any) -> bool:
    return bool(getattr(x, '_is_generate_spec', False))

def _normalize_item(item: Any, *, allow_raw: bool = False, index: int | None = None, batched: bool = False) -> Any:
    pos = f' at index {index}' if exists(index) else ''

    assert exists(item), f'sample item{pos} cannot be None; omit empty entries instead'
    if batched and _is_generate_spec(item):
        return item
    assert not isinstance(item, (ModalitySample, ModalityBatch)), (
        f'nested {type(item).__name__}{pos} is not allowed inside a sample; '
        f'combine with `sample_a + sample_b` or pass `list[ModalitySample]` to `forward`'
    )
    assert not isinstance(item, list), (
        f'nested list{pos} is not a valid sample item; did you pass a batch where a single sample was expected?'
    )

    if isinstance(item, Chunk):
        inner = _normalize_item(item.item, allow_raw = allow_raw, index = index, batched = batched)
        if exists(item.loss_weight):
            validate_loss_weight(item.loss_weight, allow_batched = batched)
        return replace(item, item = inner)

    if isinstance(item, str):
        return validate_modality_key(item, context = f'learned token key{pos}')

    if is_tensor(item):
        if is_int_tensor(item):
            _validate_text_ndim(item, batched = batched, pos = pos)
            return item

        assert item.is_floating_point(), (
            f'bare tensor{pos} must be int32/int64 (text) or floating-point (continuous modality 0), '
            f'received dtype {item.dtype} with shape {tuple(item.shape)}; pass `(modality_key, tensor)` otherwise'
        )
        min_ndim = 2 if batched else 1
        assert item.ndim >= min_ndim, (
            f'{"batched bare modality" if batched else "continuous modality"} tensor{pos} '
            f'{"must have at least 2 dims" if batched else "cannot be 0D scalar"}, received shape {tuple(item.shape)}'
        )
        return item

    if isinstance(item, tuple):
        return _normalize_tuple_item(item, allow_raw = allow_raw, pos = pos, index = index, batched = batched)

    raise AssertionError(
        f'unsupported sample item{pos} of type {type(item).__name__}: {item!r}; '
        f'expected Tensor, (key, Tensor[, loss_weight]), ModalityItem, Chunk, or learned token key str'
    )

def _validate_slot_against_model(
    idx: int,
    s: _Slot,
    model: Any,
    *,
    check_finite: bool,
    allow_special_tokens: bool
) -> None:
    prefix = f'item {idx}: '

    if s.is_learned:
        assert s.key in model._learned_token_info, (
            f'{prefix}learned token key {s.key!r} not registered (registered: {model.learned_token_keys})'
        )
        _assert_learned_loss_weight(s.key, s.loss_weight, prefix = prefix)
        return

    if s.key == TEXT_KEY:
        assert is_int_tensor(s.value) and s.value.ndim <= 1, (
            f'{prefix}text tensor must be 0D or 1D int32/int64, received {s.value.dtype} {tuple(s.value.shape)}'
        )
        flat = s.value.reshape(-1)
        upper = model.text_embed.num_embeddings if allow_special_tokens else model.num_text_tokens
        validate_token_range(
            flat, upper,
            label = f'{prefix}text token IDs',
            ignore_index = model.ignore_index,
            hint = 'call `sample.as_input()` to strip framing tokens' if not allow_special_tokens else ''
        )
        if is_tensor(s.loss_weight):
            assert s.loss_weight.numel() == flat.numel(), (
                f'{prefix}per-token text loss_weight ({s.loss_weight.numel()}) != text length ({flat.numel()})'
            )
        return

    if s.bare_float:
        assert model.num_modalities > 0, f'{prefix}bare continuous tensor given, but model has no continuous modalities'
        kind, target = 'continuous', 0
    else:
        kind, target = model.resolve_modality_key(s.key)

    if check_finite and s.value.is_floating_point() and s.value.numel() > 0:
        assert bool(torch.isfinite(s.value).all()), f'item {idx} ({s.key!r}): tensor contains NaN or Inf'

    if kind == 'learned':
        info = model.get_learned_token_info(target)
        valid_shapes = ((model.dim,), (1, model.dim)) if info.num_tokens == 1 else ((info.num_tokens, model.dim),)
        assert tuple(s.value.shape) in valid_shapes, (
            f'{prefix}custom embed for {s.key!r} must have shape {" or ".join(map(str, valid_shapes))}, '
            f'received {tuple(s.value.shape)}'
        )
        _assert_learned_loss_weight(s.key, s.loss_weight, prefix = prefix)
    elif kind == 'discrete':
        dmod = model.get_discrete_modality_info(target)
        if not exists(dmod.encoder):
            assert is_int_tensor(s.value), f'{prefix}discrete modality {s.key!r} expects int32/int64, received {s.value.dtype}'
            assert not exists(dmod.num_dim) or s.value.ndim == dmod.num_dim, (
                f'{prefix}discrete modality {s.key!r} expected {dmod.num_dim} dims, received {s.value.ndim}'
            )
            validate_token_range(s.value, dmod.num_tokens, label = f'{prefix}discrete modality {s.key!r} token IDs')
            if is_tensor(s.loss_weight):
                assert s.loss_weight.numel() == s.value.numel(), (
                    f'{prefix}per-token loss_weight ({s.loss_weight.numel()}) != {s.key!r} tokens ({s.value.numel()})'
                )
    else:
        mod = model.get_modality_info_by_slot(target)
        if not exists(mod.encoder):
            validate_continuous_tensor(
                s.value, label = f'item {idx} ({s.key!r})',
                dim_latent = mod.dim_latent, num_dim = mod.num_dim, channel_first = mod.channel_first_latent
            )
            if is_tensor(s.loss_weight):
                n_tok = math.prod(s.value.shape[1:] if mod.channel_first_latent else s.value.shape[:-1])
                assert s.loss_weight.numel() == n_tok, (
                    f'{prefix}per-token loss_weight ({s.loss_weight.numel()}) != {s.key!r} tokens ({n_tok})'
                )

# shared immutable sequence base for ModalitySample & ModalityBatch

class _ItemSequence(Sequence):
    __slots__ = ()
    _items: tuple[Any, ...]

    def _slots(self) -> list[_Slot]:
        return [_decompose_item(it) for it in self._items]

    def _payloads_for(self, key: ModalityKey, *, clean: bool = True) -> list[Any]:
        validate_modality_key(key)
        return [None if s.is_learned else s.value for s in self._slots() if same_modality_key(s.key, key)]

    def _pick(self, key: ModalityKey, idx: int, default_val: Any, *, clean: bool = True) -> Any:
        matches = self._payloads_for(key, clean = clean)
        if matches:
            return matches[idx]
        if default_val is not _MISSING:
            return default_val
        raise AssertionError(f'modality {key!r} not found in {type(self).__name__}; available: {self.modality_keys}')

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return self._wrap_slice(self._items[index])
        assert isinstance(index, int) and not isinstance(index, bool), (
            f'{type(self).__name__} indices must be int or slice, received {type(index).__name__}: {index!r}; '
            f'to extract by modality key use `.only({index!r})`, `.first({index!r})`, or `.select({index!r})`'
        )
        return self._items[index]

    def __setitem__(self, index: Any, value: Any) -> None:
        name = type(self).__name__
        hint = '`sample.replace(index, item)` or `sample.map(...)`' if name == 'ModalitySample' else '`.map(...)`'
        raise TypeError(f'{name} is immutable; use {hint} instead')

    def __contains__(self, value: Any) -> bool:
        if is_modality_key(value):
            return any(same_modality_key(k, value) for k in self.keys)
        return any(_items_equal(it, value) for it in self._items)

    @property
    def keys(self) -> tuple[ModalityKey, ...]:
        return tuple(s.key for s in self._slots())

    @property
    def modality_keys(self) -> tuple[ModalityKey, ...]:
        return _unique_keys(self.keys)

    @property
    def shapes(self) -> list[tuple[ModalityKey, tuple[int, ...] | None]]:
        return [(s.key, tuple(s.value.shape) if is_tensor(s.value) else None) for s in self._slots()]

    @property
    def shape(self) -> list[tuple[ModalityKey, tuple[int, ...] | None]]:
        return self.shapes

    def count(self, key: ModalityKey) -> int:
        validate_modality_key(key)
        return sum(1 for k in self.keys if same_modality_key(k, key))

    def only(self, key: ModalityKey, *, clean: bool = True) -> Any:
        matches = self._payloads_for(key, clean = clean)
        assert matches, f'modality {key!r} not found in {type(self).__name__}; available: {self.modality_keys}'
        assert len(matches) == 1, (
            f'expected exactly 1 occurrence of modality {key!r} in {type(self).__name__}, found {len(matches)}; '
            f'use `.first({key!r})` or `.select({key!r})`'
        )
        return matches[0]

    def first(self, key: ModalityKey, default: Any = _MISSING, *, clean: bool = True) -> Any:
        return self._pick(key, 0, default, clean = clean)

    def last(self, key: ModalityKey, default: Any = _MISSING, *, clean: bool = True) -> Any:
        return self._pick(key, -1, default, clean = clean)

    def select(self, *keys: ModalityKey, allow_empty: bool = False):
        assert keys, '`select` requires at least one modality key'
        for k in keys:
            validate_modality_key(k)
        kept = [it for it, s in zip(self._items, self._slots()) if any(same_modality_key(s.key, k) for k in keys)]
        assert allow_empty or kept, f'none of modalities {keys!r} found in {type(self).__name__}; available: {self.modality_keys}'
        return self._wrap_slice(kept)

    def _map_tensor_items(self, fn: Callable[[Tensor], Tensor], *, move_device: bool = False, allow_raw: bool = False) -> list[Any]:
        out: list[Any] = []
        for item, slot in zip(self._items, self._slots()):
            if slot.is_learned or not is_tensor(slot.value):
                out.append(item)
                continue
            new_t = fn(slot.value)
            new_lw = _apply_weight_op(slot.loss_weight, fn, new_t.device, move_device = move_device)
            out.append(slot.rebuild(value = new_t, loss_weight = new_lw, allow_raw = allow_raw))
        return out

    def _format_entries(self) -> str:
        parts = []
        for slot in self._slots():
            desc = 'learned' if slot.is_learned else _format_value(slot.value)
            extras = []
            if exists(slot.loss_weight):
                lw = slot.loss_weight
                extras.append(f'w={_format_value(lw) if is_tensor(lw) else repr(lw)}')
            if exists(slot.outer) and exists(slot.outer.tag):
                extras.append(f'tag={slot.outer.tag!r}')
            parts.append(f'{slot.key}: {desc}' + (f' ({", ".join(extras)})' if extras else ''))
        return ', '.join(parts)

    def to(self, *args, **kwargs):
        return self._rebuild_from_tensors(lambda t: _smart_tensor_to(t, *args, **kwargs), move_device = True)

    def cpu(self):
        return self._rebuild_from_tensors(Tensor.cpu, move_device = True)

    def detach(self):
        return self._rebuild_from_tensors(Tensor.detach)

    def clone(self):
        return self._rebuild_from_tensors(Tensor.clone)

# ModalitySample

class ModalitySample(_ItemSequence):
    """
    Immutable sequence representing one multimodal sample (text, continuous, discrete,
    learned token blocks, and optional `Chunk` wrappers). Backwards-compatible with raw list samples.
    """

    __slots__ = (
        '_allow_raw', '_eos_id', '_is_sampled_output', '_items',
        '_num_prompt_parts', '_num_text_tokens', '_prompt_last_text_len', '_schema',
    )

    def __init__(
        self,
        items: Iterable[Any] = (),
        *,
        allow_raw: bool = False,
        num_text_tokens: int | None = None,
        eos_id: int | None = None,
        num_prompt_parts: int | None = None,
        prompt_last_text_len: int = 0,
        is_sampled_output: bool = False,
        schema: SampleSchema | None = None,
        _trusted: bool = False
    ):
        if _trusted:
            self._items = tuple(items)
        else:
            assert not is_tensor(items) and not isinstance(items, (str, bytes, ModalityItem, Chunk)), (
                f'ModalitySample expects an iterable of items, received {type(items).__name__}; '
                f'wrap it in a list or use `ModalitySample.of(...)`'
            )
            assert not isinstance(items, ModalityBatch), 'cannot construct ModalitySample from ModalityBatch; call `batch.unbind()`'
            assert not isinstance(items, Mapping), 'cannot construct ModalitySample directly from a dict; use `ModalitySample.from_dict(d)`'

            if isinstance(items, ModalitySample):
                src = items
                self._items = src._items if (allow_raw or not src._allow_raw) else tuple(
                    _normalize_item(el, allow_raw = False, index = i) for i, el in enumerate(src._items)
                )
                allow_raw = allow_raw or src._allow_raw
                num_text_tokens = default(num_text_tokens, src._num_text_tokens)
                eos_id = default(eos_id, src._eos_id)
                prompt_last_text_len = prompt_last_text_len if exists(num_prompt_parts) else src._prompt_last_text_len
                num_prompt_parts = default(num_prompt_parts, src._num_prompt_parts)
                is_sampled_output = is_sampled_output or src._is_sampled_output
                schema = default(schema, src._schema)
            else:
                self._items = tuple(_normalize_item(el, allow_raw = allow_raw, index = i) for i, el in enumerate(items))

        self._allow_raw = allow_raw
        self._num_text_tokens = num_text_tokens
        self._eos_id = eos_id
        self._num_prompt_parts = num_prompt_parts
        self._prompt_last_text_len = prompt_last_text_len
        self._is_sampled_output = is_sampled_output
        self._schema = schema

    @classmethod
    def of(cls, *items: Any, allow_raw: bool = False, schema: SampleSchema | None = None) -> ModalitySample:
        return cls(items, allow_raw = allow_raw, schema = schema)

    @classmethod
    def from_dict(
        cls,
        mapping: Mapping[ModalityKey, Any],
        *,
        order: Sequence[ModalityKey] | None = None,
        allow_raw: bool = False,
        schema: SampleSchema | None = None
    ) -> ModalitySample:
        assert isinstance(mapping, Mapping), f'`from_dict` expects a mapping, received {type(mapping).__name__}'
        keys = list(mapping.keys()) if not exists(order) else list(order)
        for key in keys:
            assert key in mapping, f'key {key!r} from `order` not found in mapping; available: {list(mapping.keys())}'

        items = [
            (key if isinstance(key, str) else (key,)) if not exists(val := mapping[key])
            else (val if isinstance(val, Chunk) else (key, val))
            for key in keys
        ]
        return cls(items, allow_raw = allow_raw, schema = schema)

    def _spawn(
        self,
        items: Iterable[Any],
        *,
        allow_raw: bool | None = None,
        preserve_prompt_meta: bool = False,
        preserve_sampled_flag: bool = True,
        schema: SampleSchema | None = None,
        trusted: bool = False
    ) -> ModalitySample:
        return ModalitySample(
            items,
            allow_raw = default(allow_raw, self._allow_raw),
            num_text_tokens = self._num_text_tokens,
            eos_id = self._eos_id,
            num_prompt_parts = self._num_prompt_parts if preserve_prompt_meta else None,
            prompt_last_text_len = self._prompt_last_text_len if preserve_prompt_meta else 0,
            is_sampled_output = self._is_sampled_output if preserve_sampled_flag else False,
            schema = default(schema, self._schema),
            _trusted = trusted
        )

    def _wrap_slice(self, items: Sequence[Any]) -> ModalitySample:
        return self._spawn(items, trusted = True)

    def _rebuild_from_tensors(self, fn: Callable[[Tensor], Tensor], *, move_device: bool = False) -> ModalitySample:
        return self._spawn(
            self._map_tensor_items(fn, move_device = move_device, allow_raw = self._allow_raw),
            preserve_prompt_meta = True,
            preserve_sampled_flag = self._is_sampled_output,
            trusted = True
        )

    def _require_schema(self, schema: SampleSchema | None, op: str) -> SampleSchema:
        active = default(schema, self._schema)
        assert exists(active), f'`{op}` requires a `SampleSchema` (pass `schema=...` or construct with `schema=...`)'
        return active

    def _clean_slot_value(self, s: _Slot, *, clean: bool) -> Any:
        if s.key == TEXT_KEY and is_tensor(s.value) and clean and exists(self._num_text_tokens):
            stripped, _ = _strip_text_ids(s.value, self._num_text_tokens)
            return stripped if stripped.numel() > 0 else _MISSING
        return None if s.is_learned else s.value

    def _payloads_for(self, key: ModalityKey, *, clean: bool = True) -> list[Any]:
        validate_modality_key(key)
        out: list[Any] = []
        for s in self._slots():
            if not same_modality_key(s.key, key):
                continue
            val = self._clean_slot_value(s, clean = clean)
            if val is not _MISSING:
                out.append(val)
        return out

    def __add__(self, other: ModalitySample | Sequence[Any]) -> ModalitySample:
        if isinstance(other, ModalitySample):
            return ModalitySample(
                (*self._items, *other._items),
                allow_raw = self._allow_raw or other._allow_raw,
                num_text_tokens = default(self._num_text_tokens, other._num_text_tokens),
                eos_id = default(self._eos_id, other._eos_id),
                is_sampled_output = self._is_sampled_output or other._is_sampled_output,
                schema = default(self._schema, other._schema),
                _trusted = True
            )
        if isinstance(other, (list, tuple)):
            return self._spawn((*self._items, *other))
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (ModalitySample, list)):
            return len(self._items) == len(other) and all(_items_equal(x, y) for x, y in zip(self._items, other))
        return NotImplemented

    def __repr__(self) -> str:
        return f'ModalitySample([{self._format_entries()}])'

    # fluent editing

    def add(
        self,
        key: ModalityKey,
        value: Any = _MISSING,
        *,
        loss_weight: ItemLossWeight | None = None,
        allow_raw: bool | None = None,
        tag: str | None = None,
        attend_to: Any = None,
        ignore: Any = None,
        attend_chunks: Any = None,
        ignore_chunks: Any = None,
        attended_by: Any = None,
        cross_attn: Any = None
    ) -> ModalitySample:
        validate_modality_key(key)
        chunk_kw = dict(
            tag = tag, attend_to = attend_to, ignore = ignore,
            attend_chunks = attend_chunks, ignore_chunks = ignore_chunks,
            attended_by = attended_by, cross_attn = cross_attn
        )
        is_marker = value is _MISSING
        wrap_chunk = any(exists(v) for v in chunk_kw.values()) or (is_marker and exists(loss_weight))

        if is_marker:
            assert key != TEXT_KEY, '`add("text", ...)` requires a text tensor or raw string value'
            inner: Any = key if isinstance(key, str) else (key,)
        else:
            inner = (key, value, loss_weight) if (exists(loss_weight) and not wrap_chunk) else (key, value)

        item = Chunk(inner, loss_weight = loss_weight, **chunk_kw) if wrap_chunk else inner
        return self._spawn((*self._items, item), allow_raw = default(allow_raw, self._allow_raw))

    def with_item(self, item: Any, *, allow_raw: bool | None = None) -> ModalitySample:
        return self._spawn((*self._items, item), allow_raw = allow_raw)

    def replace(self, index: int, item: Any, *, allow_raw: bool | None = None) -> ModalitySample:
        assert -len(self._items) <= index < len(self._items), (
            f'replace index {index} out of range for ModalitySample of length {len(self._items)}'
        )
        pos = index if index >= 0 else len(self._items) + index
        eff_raw = default(allow_raw, self._allow_raw)
        norm = _normalize_item(item, allow_raw = eff_raw, index = pos)
        return self._spawn((*self._items[:pos], norm, *self._items[pos + 1:]), allow_raw = eff_raw, trusted = True)

    # metadata & slicing properties

    @property
    def has_raw(self) -> bool:
        return any(exists(s.value) and not is_tensor(s.value) for s in self._slots())

    @property
    def order(self) -> tuple[ModalityKey, ...]:
        return tuple(s.key for s in self._slots() if self._clean_slot_value(s, clean = True) is not _MISSING)

    @property
    def has_eos(self) -> bool:
        return exists(self._eos_id) and any(
            s.key == TEXT_KEY and is_tensor(s.value) and s.value.numel() > 0 and bool((s.value == self._eos_id).any())
            for s in self._slots()
        )

    @property
    def prompt(self) -> ModalitySample:
        assert exists(self._num_prompt_parts), '`.prompt` is only available on samples returned by `Transfusion.sample*`'
        n = self._num_prompt_parts
        if n == 0:
            return self._spawn((), preserve_sampled_flag = False, trusted = True)
        parts = list(self._items[:n])
        if self._prompt_last_text_len > 0 and is_tensor(parts[-1]):
            parts[-1] = parts[-1][:self._prompt_last_text_len]
        return self._spawn(parts, preserve_sampled_flag = self._is_sampled_output, trusted = True)

    @property
    def generated(self) -> ModalitySample:
        assert exists(self._num_prompt_parts), '`.generated` is only available on samples returned by `Transfusion.sample*`'
        n = self._num_prompt_parts
        out: list[Any] = []
        if 0 < n <= len(self._items) and is_tensor(self._items[n - 1]):
            tail = self._items[n - 1][self._prompt_last_text_len:]
            if tail.numel() > 0:
                out.append(tail)
        out.extend(self._items[n:])
        return self._spawn(out, preserve_sampled_flag = self._is_sampled_output, trusted = True)

    @property
    def modalities(self) -> ModalitySample:
        return self._spawn(
            [it for it, s in zip(self._items, self._slots()) if s.key != TEXT_KEY],
            preserve_sampled_flag = False,
            trusted = True
        )

    @property
    def texts(self) -> list[Tensor]:
        return [v for v in self._payloads_for(TEXT_KEY, clean = True) if is_tensor(v)]

    @property
    def text(self) -> Tensor:
        parts = self.texts
        if not parts:
            ref = next((s.value for s in self._slots() if is_tensor(s.value)), None)
            return torch.empty((0,), dtype = torch.long, device = ref.device if exists(ref) else None)
        return parts[0].reshape(-1) if len(parts) == 1 else cat([p.reshape(-1) for p in parts], dim = 0)

    # query, slicing & combining

    def _locate(self, key: ModalityKey, occurrence: int, op: str) -> int:
        validate_modality_key(key)
        indices = [i for i, k in enumerate(self.keys) if same_modality_key(k, key)]
        assert indices, f'cannot slice `.{op}({key!r})`: modality not found; available: {self.modality_keys}'
        assert -len(indices) <= occurrence < len(indices), (
            f'occurrence {occurrence} out of range for modality {key!r} (found {len(indices)})'
        )
        return indices[occurrence]

    def tensors(self, key: ModalityKey | None = None, *, clean: bool = True) -> list[Tensor]:
        if exists(key):
            matches = self._payloads_for(key, clean = clean)
            bad = [type(v).__name__ for v in matches if not is_tensor(v)]
            assert not bad, (
                f'modality {key!r} contains non-tensor payload(s) {bad}; '
                f'call `.encode(schema)` first or access via `.first({key!r})` / `.only({key!r})`'
            )
            return matches

        return [
            val for s in self._slots()
            if is_tensor(s.value) and (val := self._clean_slot_value(s, clean = clean)) is not _MISSING
        ]

    def stack(self, key: ModalityKey, dim: int = 0, *, clean: bool = True) -> Tensor:
        items = self.tensors(key, clean = clean)
        assert items, f'cannot stack modality {key!r}: not found; available: {self.modality_keys}'
        shapes = [tuple(t.shape) for t in items]
        assert all(sh == shapes[0] for sh in shapes), (
            f'cannot stack {len(items)} tensors for modality {key!r} with mismatched shapes {shapes}; '
            f'use `.tensors({key!r})` or `.cat({key!r}, dim = ...)`'
        )
        return stack(items, dim = dim)

    def cat(self, key: ModalityKey, dim: int = 0, *, clean: bool = True) -> Tensor:
        items = self.tensors(key, clean = clean)
        assert items, f'cannot concat modality {key!r}: not found; available: {self.modality_keys}'
        ndim = items[0].ndim
        norm_dim = dim if dim >= 0 else ndim + dim
        assert 0 <= norm_dim < ndim, f'concat dim {dim} out of range for modality {key!r} tensor ndim {ndim}'
        compat = [(t.ndim, t.shape[:norm_dim], t.shape[norm_dim + 1:]) for t in items]
        assert all(c == compat[0] for c in compat), (
            f'cannot concat {len(items)} tensors for modality {key!r} along dim {dim} '
            f'with incompatible shapes {[tuple(t.shape) for t in items]}'
        )
        return items[0] if len(items) == 1 else cat(items, dim = norm_dim)

    def drop(self, *keys: ModalityKey) -> ModalitySample:
        for k in keys:
            validate_modality_key(k)
        return self._spawn(
            [it for it, s in zip(self._items, self._slots()) if not any(same_modality_key(s.key, k) for k in keys)],
            trusted = True
        )

    def filter(self, predicate: Callable[[Any], bool]) -> ModalitySample:
        return self._spawn([it for it in self._items if predicate(it)], trusted = True)

    def by_modality(self) -> dict[ModalityKey, ModalitySample]:
        return {key: self.select(key, allow_empty = True) for key in self.modality_keys}

    def after(self, key: ModalityKey, *, occurrence: int = 0) -> ModalitySample:
        return self._spawn(self._items[self._locate(key, occurrence, 'after') + 1:], trusted = True)

    def before(self, key: ModalityKey, *, occurrence: int = -1) -> ModalitySample:
        return self._spawn(self._items[:self._locate(key, occurrence, 'before')], trusted = True)

    # framing, weighting & transforms

    def strip_special_tokens(self, num_text_tokens: int | None = None, *, ignore_index: int | None = -1) -> ModalitySample:
        vocab_size = default(num_text_tokens, self._num_text_tokens)
        assert exists(vocab_size), '`strip_special_tokens` requires `num_text_tokens` (pass explicitly or call on a sampled ModalitySample)'
        assert isinstance(vocab_size, int) and vocab_size >= 0, f'`num_text_tokens` must be a non-negative int, received {vocab_size!r}'

        out: list[Any] = []
        for item, s in zip(self._items, self._slots()):
            if s.key != TEXT_KEY or not is_tensor(s.value):
                out.append(item)
                continue
            stripped, mask = _strip_text_ids(s.value, vocab_size, ignore_index = ignore_index)
            if stripped.numel() == 0:
                continue
            lw = s.loss_weight.reshape(-1)[mask.to(s.loss_weight.device)] if (is_tensor(s.loss_weight) and s.loss_weight.numel() == mask.numel()) else s.loss_weight
            out.append(s.rebuild(value = stripped, loss_weight = lw, allow_raw = self._allow_raw))

        return self._spawn(out, preserve_sampled_flag = False, trusted = True)

    def as_input(self, num_text_tokens: int | None = None) -> ModalitySample:
        vocab_size = default(num_text_tokens, self._num_text_tokens)
        return self.strip_special_tokens(vocab_size) if exists(vocab_size) else self._spawn(self._items, preserve_sampled_flag = False, trusted = True)

    def as_context(self) -> ModalitySample:
        return self.with_loss_weight(None, 0.0)

    def with_loss_weight(self, key: ModalityKey | None, loss_weight: ItemLossWeight | None) -> ModalitySample:
        if exists(key):
            validate_modality_key(key)
        if exists(loss_weight):
            validate_loss_weight(loss_weight, modality_type = key)

        out: list[Any] = []
        for item, s in zip(self._items, self._slots()):
            if exists(key) and not same_modality_key(s.key, key):
                out.append(item)
                continue
            if s.is_learned:
                if not exists(key):
                    out.append(item)
                    continue
                _assert_learned_loss_weight(s.key, loss_weight)
                out.append(
                    replace(s.outer, loss_weight = loss_weight) if exists(s.outer)
                    else (Chunk(item, loss_weight = False) if loss_weight is False else item)
                )
                continue
            out.append(s.rebuild(loss_weight = loss_weight, allow_raw = self._allow_raw))

        return self._spawn(out, preserve_sampled_flag = self._is_sampled_output, trusted = True)

    def concat_contiguous_text(self) -> ModalitySample:
        if any(isinstance(m, Chunk) for m in self._items):
            return self
        out: list[Any] = []
        for item in self._items:
            if out and is_int_tensor(out[-1]) and is_int_tensor(item) and out[-1].dtype == item.dtype:
                out[-1] = cat((out[-1].reshape(-1), item.to(out[-1].device).reshape(-1)), dim = 0)
            else:
                out.append(item)
        return self._spawn(out, preserve_sampled_flag = self._is_sampled_output, trusted = True)

    def map(self, fn: Callable[[Any], Any], *, modality: ModalityKey | None = None, allow_raw: bool | None = None) -> ModalitySample:
        if exists(modality):
            validate_modality_key(modality)
        out, any_raw = [], False
        for item, s in zip(self._items, self._slots()):
            if s.is_learned or (exists(modality) and not same_modality_key(s.key, modality)):
                out.append(item)
                continue
            new_val = fn(s.value)
            is_raw = not is_tensor(new_val)
            if is_raw:
                assert default(allow_raw, self._allow_raw) is True, (
                    f'map transform for modality {s.key!r} returned non-tensor {type(new_val).__name__}; '
                    f'pass `allow_raw = True` if you intentionally want raw values'
                )
                any_raw = True
            out.append(s.rebuild(value = new_val, allow_raw = is_raw))

        return self._spawn(out, allow_raw = default(allow_raw, self._allow_raw or any_raw), preserve_prompt_meta = True)

    # validation against a Transfusion model

    def _has_framing_tokens(self, num_text_tokens: int) -> bool:
        return any(
            s.key == TEXT_KEY and is_tensor(s.value) and s.value.numel() > 0 and bool((s.value >= num_text_tokens).any())
            for s in self._slots()
        )

    def validate(self, model: Any, *, check_finite: bool = False, allow_special_tokens: bool = False) -> ModalitySample:
        assert not self.has_raw, 'ModalitySample contains raw payload(s); call `sample.encode(schema)` before validating'
        if not allow_special_tokens and self._is_sampled_output and self._has_framing_tokens(model.num_text_tokens):
            raise AssertionError(
                'ModalitySample contains model framing/special token IDs from sampling; '
                'call `sample.as_input()` or `sample.strip_special_tokens()` before passing back into the model'
            )

        for idx, slot in enumerate(self._slots()):
            _validate_slot_against_model(idx, slot, model, check_finite = check_finite, allow_special_tokens = allow_special_tokens)

        return self

    # representation transforms (via SampleSchema)

    def encode(self, schema: SampleSchema | None = None) -> ModalitySample:
        return self._require_schema(schema, 'encode').encode(self)

    def decode(self, schema: SampleSchema | None = None, *, to: str | Mapping[ModalityKey, str] | None = None, clean_text: bool = True) -> ModalitySample:
        return self._require_schema(schema, 'decode').decode(self, to = to, clean_text = clean_text)

    def transform_field(
        self,
        key: ModalityKey,
        to: str,
        *,
        schema: SampleSchema | None = None,
        src: str | None = None,
        new_key: ModalityKey | None = None
    ) -> ModalitySample:
        return self._require_schema(schema, 'transform_field').transform_field(self, key, to = to, src = src, new_key = new_key)

    def convert_field(
        self,
        src_key: ModalityKey,
        dst_key: ModalityKey,
        fn_or_schema: Callable[[Any], Any] | SampleSchema | None = None,
        *,
        allow_raw: bool | None = None
    ) -> ModalitySample:
        validate_modality_key(src_key, context = 'source modality key')
        validate_modality_key(dst_key, context = 'destination modality key')
        assert src_key in self, f'cannot convert {src_key!r} -> {dst_key!r}: {src_key!r} not in sample; available: {self.modality_keys}'

        if not exists(fn_or_schema) or not callable(fn_or_schema):
            return self._require_schema(fn_or_schema, 'convert_field').convert_field(self, src_key, dst_key)

        out, any_raw = [], False
        for item, s in zip(self._items, self._slots()):
            if not same_modality_key(s.key, src_key):
                out.append(item)
                continue
            assert not s.is_learned, f'cannot convert bare learned token marker {src_key!r}'
            val = fn_or_schema(s.value)
            is_raw = not is_tensor(val)
            any_raw = any_raw or is_raw
            out.append(s.rebuild(key = dst_key, value = val, allow_raw = is_raw))

        return self._spawn(out, allow_raw = default(allow_raw, self._allow_raw or any_raw))

    def to_dict(
        self,
        *,
        schema: SampleSchema | None = None,
        decode: bool = False,
        to: str | Mapping[ModalityKey, str] | None = None,
        allow_multiple: bool = False,
        clean_text: bool = True
    ) -> dict[ModalityKey, Any]:
        if decode:
            return self._require_schema(schema, 'to_dict(decode=True)').to_dict(
                self, decode = True, to = to, allow_multiple = allow_multiple, clean_text = clean_text
            )

        out: dict[ModalityKey, Any] = {}
        for key in self.modality_keys:
            matches = self._payloads_for(key, clean = clean_text)
            if not matches and key == TEXT_KEY:
                continue
            if len(matches) == 1:
                out[key] = matches[0]
            elif allow_multiple:
                out[key] = matches
            else:
                raise AssertionError(f'modality {key!r} occurs {len(matches)} times; pass `allow_multiple = True` for `to_dict()`')
        return out

    def save(self, directory: str | Path, schema: SampleSchema | None = None) -> Path:
        return self._require_schema(schema, 'save').save(self, directory)

# ModalityBatch

class ModalityBatch(_ItemSequence):
    """ Explicit batched multimodal sequence where every tensor shares a leading batch dimension `B`. """

    __slots__ = ('_batch_size', '_items')

    def __init__(self, items: Iterable[Any], *, batch_size: int | None = None):
        assert not is_tensor(items) and not isinstance(items, (str, bytes, ModalityItem, Chunk, ModalitySample)), (
            f'ModalityBatch expects an iterable of batched items, received {type(items).__name__}; '
            f'to stack samples use `ModalityBatch.stack([s1, s2])`'
        )
        raw = list(items)
        assert raw, 'ModalityBatch cannot be empty'

        self._items = tuple(_normalize_item(el, allow_raw = False, index = i, batched = True) for i, el in enumerate(raw))

        inferred_b = batch_size
        if exists(inferred_b):
            assert isinstance(inferred_b, int) and inferred_b > 0, f'`batch_size` must be a positive int, received {inferred_b!r}'

        for idx, el in enumerate(self._items):
            if _is_generate_spec(el):
                continue
            s = _decompose_item(el)
            if not s.is_learned and is_tensor(s.value):
                assert s.value.ndim >= 1 and s.value.shape[0] > 0, (
                    f'item {idx} ({s.key!r}): batched tensor must have non-zero leading batch dim, received {tuple(s.value.shape)}'
                )
                if not exists(inferred_b):
                    inferred_b = int(s.value.shape[0])
                else:
                    assert s.value.shape[0] == inferred_b, (
                        f'mismatched batch size at item {idx} ({s.key!r}): expected {inferred_b}, received {s.value.shape[0]}'
                    )
            if exists(inferred_b):
                if is_tensor(s.loss_weight) and s.loss_weight.ndim >= 1:
                    assert s.loss_weight.shape[0] == inferred_b, (
                        f'batched loss_weight leading dim ({s.loss_weight.shape[0]}) at item {idx} ({s.key!r}) != {inferred_b}'
                    )
                elif isinstance(s.loss_weight, list):
                    assert len(s.loss_weight) == inferred_b, (
                        f'batched loss_weight list length ({len(s.loss_weight)}) at item {idx} ({s.key!r}) != {inferred_b}'
                    )

        assert exists(inferred_b), (
            'cannot infer `batch_size` for ModalityBatch with no tensor items; pass `batch_size = ...` explicitly'
        )
        self._batch_size = inferred_b

    @classmethod
    def stack(cls, samples: Sequence[ModalitySample | Sequence[Any]]) -> ModalityBatch:
        assert samples, 'cannot stack an empty sequence of samples into a ModalityBatch'
        wrapped = [s if isinstance(s, ModalitySample) else ModalitySample(s) for s in samples]
        assert not any(s.has_raw for s in wrapped), 'cannot stack raw ModalitySamples; call `.encode(schema)` first'

        ref_keys = wrapped[0].keys
        for b, sample in enumerate(wrapped[1:], start = 1):
            assert sample.keys == ref_keys, (
                f'cannot stack samples with differing modality layouts into ModalityBatch: '
                f'sample 0 has {ref_keys}, sample {b} has {sample.keys}; pass `list[ModalitySample]` for ragged batches'
            )

        batched_items: list[Any] = []
        slots_per_sample = [s._slots() for s in wrapped]

        for slot_idx in range(len(ref_keys)):
            col = [row[slot_idx] for row in slots_per_sample]
            s0 = col[0]

            assert all(s.is_learned == s0.is_learned for s in col[1:]), (
                f'cannot stack slot {slot_idx} ({s0.key!r}): mixed bare learned markers and tensor embeds'
            )
            if exists(s0.outer):
                ref_cfg = _chunk_config(s0.outer)
                assert all(exists(s.outer) and _chunk_config(s.outer) == ref_cfg for s in col[1:]), (
                    f'cannot stack slot {slot_idx} ({s0.key!r}): mismatched Chunk specs across batch'
                )
            else:
                assert all(not exists(s.outer) for s in col[1:]), (
                    f'cannot stack slot {slot_idx} ({s0.key!r}): mixed Chunk and non-Chunk entries across batch'
                )

            batched_lw = stack_batch_loss_weights([s.loss_weight for s in col])
            if s0.is_learned:
                batched_items.append(s0.rebuild(loss_weight = batched_lw))
                continue

            tensors = [s.value.reshape(1) if (s0.key == TEXT_KEY and s.value.ndim == 0) else s.value for s in col]
            shapes = [tuple(t.shape) for t in tensors]
            assert all(sh == shapes[0] for sh in shapes), (
                f'cannot stack slot {slot_idx} ({s0.key!r}): mismatched shapes {shapes}; '
                f'pass `list[ModalitySample]` for variable-length batches'
            )
            batched_items.append(s0.rebuild(value = stack(tensors, dim = 0), loss_weight = batched_lw))

        return cls(batched_items, batch_size = len(wrapped))

    def unbind(self) -> list[Any]:
        has_gen = any(_is_generate_spec(el) for el in self._items)
        per_slot: list[list[Any]] = []
        for el in self._items:
            if _is_generate_spec(el):
                per_slot.append([el] * self._batch_size)
                continue
            s = _decompose_item(el)
            lws = unbind_batch_loss_weight(s.loss_weight, self._batch_size)
            if s.is_learned:
                per_slot.append([s.rebuild(loss_weight = w) for w in lws])
            else:
                per_slot.append([s.rebuild(value = t, loss_weight = w) for t, w in zip(s.value.unbind(dim = 0), lws)])
        if has_gen:
            return [list(items) for items in zip(*per_slot)]
        return [ModalitySample(items, _trusted = True) for items in zip(*per_slot)]

    def _wrap_slice(self, items: Sequence[Any]) -> ModalityBatch:
        return ModalityBatch(items, batch_size = self._batch_size)

    def _rebuild_from_tensors(self, fn: Callable[[Tensor], Tensor], *, move_device: bool = False) -> ModalityBatch:
        return ModalityBatch(self._map_tensor_items(fn, move_device = move_device), batch_size = self._batch_size)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def map(self, fn: Callable[[Tensor], Tensor], *, modality: ModalityKey | None = None) -> ModalityBatch:
        if exists(modality):
            validate_modality_key(modality)
        out = [
            item if (s.is_learned or (exists(modality) and not same_modality_key(s.key, modality))) else s.rebuild(value = fn(s.value))
            for item, s in zip(self._items, self._slots())
        ]
        return ModalityBatch(out, batch_size = self._batch_size)

    def validate(self, model: Any, *, check_finite: bool = False) -> ModalityBatch:
        for sample in self.unbind():
            sample.validate(model, check_finite = check_finite)
        return self

    def __repr__(self) -> str:
        return f'ModalityBatch(batch_size={self._batch_size}, [{self._format_entries()}])'
