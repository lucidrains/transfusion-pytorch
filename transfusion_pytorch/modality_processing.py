from __future__ import annotations

"""
modality processing strategies for transfusion

  naive    - per-instance reference baseline
  grouped  - batches same (type, shape) groups
  flat     - batches whole modality type across varying shapes
  hybrid   - groups same shapes, falls back to flat for singletons
  auto     - (default) dynamically routes to fastest strategy for batch
"""

import math
import time
import statistics

from collections import defaultdict, OrderedDict
from dataclasses import dataclass
from functools import partial
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, tensor, is_tensor, cat, stack
from torch import nn

from einops import rearrange
from einops.layers.torch import Rearrange
from einx import set_at

from torch_einops_utils import (
    pack_with_inverse,
    pad_at_dim,
    pad_left_at_dim,
    pad_sequence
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

class ModalityItem(NamedTuple):
    # a modality in a sample, with named fields - used by the sampling API for returned samples

    modality_type: int
    tensor: Float['...']
    loss_weight: bool | float | Tensor | None = None

ItemLossWeight = float | Tensor

ModalitySample = list[
    Int[''] | Int['_'] | Float['...'] |
    tuple[int, Float['...']] | ModalityItem |
    tuple[Int[''], bool] | tuple[Float['...'], bool] |
    tuple[int, Float['...'], bool]
]

class ParsedItem(NamedTuple):
    # one raw batch entry normalized to its kind, tensor, modality type and trailing loss weight spec

    kind: str # 'text' or 'modality'
    tensor: Float['...']
    modality_type: int | None
    loss_weight: ItemLossWeight | None

GetPredFlows = dict[int, list[Callable[[Tensor], Tensor]]]

# small helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def join(arr, delimiter = ''):
    return delimiter.join(arr)

def is_int_tensor(t):
    return is_tensor(t) and t.dtype in (torch.int, torch.long)

def append_dims(t, ndims):
    return t.reshape(*t.shape, *((1,) * ndims))

def device_key(device) -> tuple[str, int | None]:
    if isinstance(device, torch.device):
        return (device.type, device.index)
    d = torch.device(device)
    return (d.type, d.index)

class LRUCache:
    # O(1) bounded LRU cache backed by OrderedDict, with optional byte budget for large tensors (e.g. attention masks)

    def __init__(self, max_size = 128, max_bytes: int | None = None):
        self.max_size = max_size
        self.max_bytes = max_bytes
        self.store: OrderedDict = OrderedDict()
        self.total_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key):
        entry = self.store.get(key)
        if entry is None:
            return None
        self.store.move_to_end(key)
        self.hits += 1
        return entry[0] if self.max_bytes is not None else entry

    def put(self, key, value):
        self.misses += 1
        if self.max_bytes is None:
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
        val = self.get(key)
        if val is not None:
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

def stack_to_device(tensors: list[Tensor], device) -> Tensor:
    # stack on source device first when homogeneous so CPU->GPU/MPS becomes a single async H2D transfer

    first_dev = tensors[0].device

    if len(tensors) == 1:
        t = tensors[0]
        return (t if first_dev == device else t.to(device, non_blocking = True)).unsqueeze(0)

    if all(t.device == first_dev for t in tensors):
        stacked = stack(tensors)
        return stacked if first_dev == device else stacked.to(device, non_blocking = True)

    return stack([t if t.device == device else t.to(device, non_blocking = True) for t in tensors])

def cat_to_device(tensors: list[Tensor], dim: int, device) -> Tensor:
    # concatenate on source device first when homogeneous so CPU->GPU/MPS becomes a single async H2D transfer

    first_dev = tensors[0].device

    if len(tensors) == 1:
        t = tensors[0]
        return t if first_dev == device else t.to(device, non_blocking = True)

    if all(t.device == first_dev for t in tensors):
        catted = cat(tensors, dim = dim)
        return catted if first_dev == device else catted.to(device, non_blocking = True)

    return cat([t if t.device == device else t.to(device, non_blocking = True) for t in tensors], dim = dim)

def add_temp_batch_dim(fn: Callable):
    def inner(t: Tensor, *args, **kwargs) -> Tensor:
        t = rearrange(t, '... -> 1 ...')
        out = fn(t, *args, **kwargs)
        out = rearrange(out, '1 ... -> ...')
        return out
    return inner

# decorator for model output to flow

def get_model_output_to_flow_fn(
    noised: Tensor,
    times: Tensor,
    eps = 5e-2,
    return_decorator = False
):
    if times.ndim == 0:
        times = rearrange(times, '-> 1')

    def to_flow(out):
        nonlocal noised
        noised = noised.reshape_as(out)
        padded_times = append_dims(times, out.ndim - 1)

        flow = (out - noised) / (1. - padded_times).clamp_min(eps)
        return flow

    if not return_decorator:
        return to_flow

    def decorator(fn):
        def inner(embed, *args, **kwargs):
            out = fn(embed, *args, **kwargs)
            return to_flow(out)
        return inner

    return decorator

@dataclass(eq = False)
class ModalityRecord:
    batch_index: int
    modality_type: int
    tensor: Tensor
    time: Tensor
    scatter_offset: int
    length: int
    axial_shape: tuple[int, ...]
    loss_weight: float | Tensor = 1.0
    not_attended: bool = False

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

def parse_modality_item(item) -> ParsedItem:
    # normalize one batch item to its kind, tensor (warding a lone zero-dim text token to length 1),
    # modality type and trailing loss weight spec - a number or a per-token tensor / list when given

    def ward_scalar(tensor):
        return rearrange(tensor, '-> 1') if is_int_tensor(tensor) and tensor.ndim == 0 else tensor

    if isinstance(item, tuple):
        first, *rest = item

        if isinstance(first, int):
            # (modality_type, tensor[, loss_weight])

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
        spec = tensor(spec)

    if is_tensor(spec):
        assert spec.dtype == torch.bool or spec.is_floating_point(), f'per-token loss weights must be Bool or Float, received {spec.dtype}'
        return spec.float().reshape(-1), False

    raise AssertionError(f'invalid loss weight for a sample item - must be a bool, number, or a Bool / Float tensor or list over the item tokens, received {spec}')

def weight_is_zero(weight: ItemLossWeight) -> bool:
    if is_tensor(weight):
        return bool(weight.sum() == 0.0)
    return weight == 0.0

def is_withheld(weight: ItemLossWeight, not_attended: bool) -> bool:
    # an item with a zero (or absent) loss weight - attended to or not - contributes no loss

    return not_attended or weight_is_zero(weight)

def validate_modality(modality_tensor: Tensor, modality_type: int, model) -> None:
    # check the modality sample against the modality info for that type

    assert 0 <= modality_type < model.num_modalities, f'received a modality index that is out of range. only {model.num_modalities} modalities specified'

    mod = model.get_modality_info(modality_type)
    channel_dim = 0 if mod.channel_first_latent else -1

    assert mod.dim_latent == modality_tensor.shape[channel_dim], f'mismatch for modality latent dimension - expected {mod.dim_latent} but received {modality_tensor.shape[-1]} - modality shape is {tuple(modality_tensor.shape)}, perhaps you need to set `channel_first_latent` to the correct value'
    assert mod.num_dim == (len(modality_tensor.shape) - 1), f'mismatch for modality number of dimensions - expected {mod.num_dim} but received {len(modality_tensor.shape) - 1} {modality_tensor.shape}'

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

def get_recon_loss(noise, times, modality, weights = None, channel_first = False):
    def inner(pred_flow):
        recon = noise + pred_flow * (1. - times)
        return weighted_token_loss((recon - modality) ** 2, weights, channel_first)

    return inner

def get_recon_loss_lazy(noise, noised, times, shape, start, end, slice_, weights = None, channel_first = False):
    def inner(pred_flow):
        noise_instance = slice_(noise, start, end).reshape(shape)
        noised_instance = slice_(noised, start, end).reshape(shape)
        return get_recon_loss(noise_instance, times, noised_instance, weights, channel_first)(pred_flow)

    return inner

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

            # otherwise handle a modality
            # each modality instance gets its own noise level, indexed by its position in the sample

            modality_tensor = parsed.tensor
            modality_type = parsed.modality_type

            validate_modality(modality_tensor, modality_type, model)

            mod = model.get_modality_info(modality_type)

            modality_time = times[batch_index, modality_index]
            modality_index += 1

            axial_shape = modality_tensor.shape[1:] if mod.channel_first_latent else modality_tensor.shape[:-1]
            modality_length = math.prod(axial_shape)

            record = ModalityRecord(batch_index, modality_type, modality_tensor, modality_time, -1, modality_length, axial_shape, loss_weight, not_attended)

            modality_records.append(record)
            items.append(record)

        sample_items.append(items)

    return modality_records, sample_items

def get_cached_meta_tokens(model, device, shape_str, modality_type):
    # the constant [meta] [shape] [som] [eom] token tensors for a modality type + shape
    # string, LRU-cached per model + device (built once, not on every call)

    def build():
        tensor_ = partial(tensor, device = device)
        mod = model.get_modality_info(modality_type)
        return (
            tensor_([model.meta_id]),
            model.char_tokenizer(shape_str, device = device),
            tensor_([mod.som_id]),
            tensor_([mod.eom_id])
        )

    return cached_value(model, '_modality_meta_cache', (device_key(device), shape_str, modality_type), build)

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
                # add the [meta] [shape] [som] ... [eom] tokens

                modality_shape_str = join([*map(str, record.axial_shape)], ',')
                meta_tensor, shape_tokens, som_tensor, eom_tensor = get_cached_meta_tokens(model, device, modality_shape_str, record.modality_type)

                precede_modality_tokens = len(shape_tokens) + 2
                succeed_modality_tokens = 1

                sample_text_chunks.extend((
                    (offset, meta_tensor),
                    (offset + 1, shape_tokens),
                    (offset + precede_modality_tokens - 1, som_tensor),
                    (offset + precede_modality_tokens + record.length, eom_tensor)
                ))

            scatter_offset = offset + precede_modality_tokens
            record.scatter_offset = scatter_offset

            sample_modality_positions.append((record.modality_type, scatter_offset, record.length))

            # per-token loss weights cover the modality tokens; a scalar weight covers the whole
            # span (meta tokens included), and `not_attended` items are excluded entirely

            weight = record.loss_weight

            if is_tensor(weight):
                assert weight.numel() == record.length, f'per-token loss weights must match the number of modality tokens ({record.length}), received {weight.numel()}'
                sample_weight_chunks.append((scatter_offset, scatter_offset + record.length, weight))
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

    weights = torch.ones((batch, max_len), device = device)

    for batch_index, chunks in enumerate(weight_chunks):
        if not chunks:
            continue

        positions, values = [], []

        for start, end, weight in chunks:
            positions.append(torch.arange(start, end, device = device))

            if is_tensor(weight):
                values.append(weight.to(device = device, dtype = torch.float))
            else:
                values.append(torch.full((end - start,), weight, device = device))

        weights[batch_index] = set_at('[n], s [1], s -> [n]', weights[batch_index], rearrange(cat(positions), 's -> s 1'), cat(values))

    return weights

def build_excluded_spans(excluded_spans, device, dtype = torch.long) -> Tensor | None:
    # per-sample spans over the text buffer -> padded (start, end) coordinate tensor, or None when there are none

    if not any(excluded_spans):
        return None

    max_spans = max(len(spans) for spans in excluded_spans)

    padded = []

    for batch_spans in excluded_spans:
        spans = tensor(batch_spans, device = device, dtype = dtype) if batch_spans else torch.zeros((0, 2), device = device, dtype = dtype)
        # left pad rows of zero spans - a (0, 0) span never matches any position

        spans = pad_left_at_dim(spans, max_spans - spans.shape[0], dim = -2, value = 0)
        padded.append(spans)

    return stack(padded)

def process_modality_batch_naive(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool
) -> ProcessedModalityBatch:

    # reference implementation, mirroring the original per-instance loop in `Transfusion.forward`

    device = model.device
    dim = model.dim

    tensor_ = partial(tensor, device = device)

    modality_positions = []
    modality_tokens = []
    modality_pos_emb = []
    weight_chunks = []
    excluded_spans = []

    text = []

    flows = defaultdict(list)

    get_pred_flows: GetPredFlows = defaultdict(list)

    get_recon_losses = defaultdict(list)

    flow_weights = defaultdict(list)

    pos_emb_max_axial_dims: dict[int, list[Tensor]] = defaultdict(list)

    for batch_index, batch_modalities in enumerate(modalities):

        modality_index = 0
        batch_modality_positions = []
        batch_modality_tokens = []
        batch_modality_pos_emb = []
        batch_weight_chunks = []
        batch_excluded_spans = []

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

                offset += text_length

                if need_axial_pos_emb:
                    batch_modality_pos_emb.append(zeros)

                continue

            # otherwise handle a modality
            # each modality instance gets its own time column, indexed by its position in the sample

            modality_type = parsed.modality_type

            validate_modality(modality_tensor, modality_type, model)

            mod = model.get_modality_info(modality_type)

            modality_time = times[batch_index, modality_index]
            modality_index += 1

            participates_in_loss = not is_withheld(weight, not_attended)

            # noise

            if return_loss:
                noise = torch.randn_like(modality_tensor)

                noised_modality = modality_tensor * modality_time + noise * (1. - modality_time)

                # the flow is the (data - noise)

                modality_flow = modality_tensor - noise

                modality_tensor = noised_modality

                # items with a zero (or absent) loss weight - attended to, but no loss

                if participates_in_loss:
                    flows[modality_type].append(modality_flow)
                    flow_weights[modality_type].append(weight.to(device = device, dtype = torch.float) if is_tensor(weight) else weight)
                    get_recon_losses[modality_type].append(get_recon_loss(noise, modality_time, modality_tensor, weight, mod.channel_first_latent))

            # go through maybe encoder

            modality_tensor = add_temp_batch_dim(mod.latent_to_model)(modality_tensor)

            # gather the modality length

            modality_shape_tuple = modality_tensor.shape[:-1]
            modality_length = math.prod(modality_shape_tuple)

            if is_tensor(weight):
                assert weight.numel() == modality_length, f'per-token loss weights must match the number of modality tokens ({modality_length}), received {weight.numel()}'

            text_tensor = torch.full((modality_length,), -1, device = device) # text is all -1 here, so text labels are not learned on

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

            batch_modality_positions.append((modality_type, offset + precede_modality_tokens, modality_length)) # offset + preceding meta tag length (which includes the modality start token)

            # store parsing out back to shape

            modality_tensor, unpack_modality_shape = pack_with_inverse(modality_tensor, '* d')

            inverse_fn = model_to_pred_flow(batch_index, offset + precede_modality_tokens, modality_length, unpack_modality_shape)

            # maybe decorate the function if model output is predicting clean

            if model.model_output_clean:
                decorator = get_model_output_to_flow_fn(modality_tensor, modality_time, model.eps, return_decorator = True)
                inverse_fn = decorator(inverse_fn)

            # store function for extracting flow later

            if not return_loss or participates_in_loss:
                get_pred_flows[modality_type].append(inverse_fn)

            # the whole span (meta tokens included) is not attended and has no loss when excluded

            if not_attended:
                batch_excluded_spans.append((offset, offset + modality_length + precede_modality_tokens + succeed_modality_tokens))

            if is_tensor(weight):
                batch_weight_chunks.append((offset + precede_modality_tokens, offset + precede_modality_tokens + modality_length, weight))
            elif weight != 1.0:
                batch_weight_chunks.append((offset, offset + modality_length + precede_modality_tokens + succeed_modality_tokens, weight))

            # increment offset

            offset += modality_length + precede_modality_tokens + succeed_modality_tokens # +2 due to [som] and [eom] - then account for meta start id and modality shape information (or eventually any meta information about modality)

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

        text.append(cat(batch_text))

        if need_axial_pos_emb:
            modality_pos_emb.append(batch_modality_pos_emb)

        modality_tokens.append(cat(batch_modality_tokens))
        modality_positions.append(batch_modality_positions)
        weight_chunks.append(batch_weight_chunks)
        excluded_spans.append(batch_excluded_spans)

    total_tokens = sum([t.numel() for t in text]) if return_loss else None

    text = pad_sequence(text, value = -1)

    modality_tokens = pad_sequence(modality_tokens, dim = -2, value = 0.)

    loss_weights = build_loss_weights(weight_chunks, batch = len(modalities), max_len = text.shape[-1], device = device) if return_loss else None
    excluded = build_excluded_spans(excluded_spans, device) if return_loss else None

    if not need_axial_pos_emb:
        modality_pos_emb = None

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
        flow_weights = flow_weights
    )

class ProcessedRecord(NamedTuple):
    packed: Tensor
    noise: Tensor | None
    noised: Tensor | None
    flow: Tensor | None
    shape: tuple[int, ...] | None # original tensor shape, for reshaping flat noise slices back
    start: int | None
    end: int | None
    slice_: Callable | None # token-axis slicing function of the flat per-type tensors
    time: Tensor

def latent_projection_is_linear(module) -> bool:
    # whether a `latent_to_model` projection is elementwise (linear) over the token axis.
    # only such projections commute with concatenating instances along the token axis, which
    # the flat strategy relies on - conv / unet style encoders mix tokens across the
    # concatenation boundary, so flat must not be used for them

    if isinstance(module, (nn.Identity, nn.Linear, Rearrange)):
        return True

    if isinstance(module, nn.Sequential):
        return all(latent_projection_is_linear(m) for m in module)

    return False

def process_type_flat(records: list[ModalityRecord], model, dim, return_loss) -> dict[ModalityRecord, ProcessedRecord]:
    # process all instances of one modality type (of any shapes) as a single flat tensor:
    # one random noise, one noising, one latent projection for the whole type. the projected
    # tensor is always (S, d) so it slices along dim 0, but for channel first the noise /
    # noised / flow live in (c, S) so their token axis is dim 1. the flow targets keep their
    # flat slice shape - the flow loss packs them by value - and the recon loss closures
    # slice lazily, so there is no per-instance slicing work in the hot path (reconstruction
    # loss is off by default anyway)

    mod = model.get_modality_info(records[0].modality_type)
    channel_first = mod.channel_first_latent

    if not latent_projection_is_linear(mod.latent_to_model):
        # the projection mixes tokens across the concatenation boundary (conv / unet style
        # encoder), so the flat path is not applicable - process each instance directly

        return {record: process_instance(record, model, dim, return_loss) for record in records}

    # flatten each instance to its token sequence first - (length, d) for channel last,
    # (c, length) for channel first - then concatenate along the token axis

    def flatten(record):
        if channel_first:
            return record.tensor.reshape(record.tensor.shape[0], record.length)
        return record.tensor.reshape(record.length, record.tensor.shape[-1])

    combined = cat([flatten(record) for record in records], dim = 1 if channel_first else 0)

    if return_loss:
        times_ = stack([record.time for record in records])
        flat_times = times_.repeat_interleave(tensor([record.length for record in records], device = combined.device))

        if channel_first:
            flat_times = flat_times.view(1, -1)
        else:
            flat_times = append_dims(flat_times, 1)

        noise = torch.randn_like(combined)
        noised = combined * flat_times + noise * (1. - flat_times)
        flow = combined - noise
    else:
        noised = combined
        noise = flow = None

    # single latent projection for the whole type - `latent_to_model` is a linear over the
    # last dim, but expects a batch dim when channel first, so add one

    if channel_first:
        projected = mod.latent_to_model(noised[None, ...])[0]
    else:
        projected = mod.latent_to_model(noised)

    if channel_first:
        slice_ = lambda t, start, end: t[:, start:end]
    else:
        slice_ = lambda t, start, end: t[start:end]

    processed_by_record = {}

    offset = 0

    for record in records:
        start, end = offset, offset + record.length
        offset = end

        packed = projected[start:end].reshape(record.length, dim)

        if return_loss:
            processed_by_record[record] = ProcessedRecord(packed, noise, noised, slice_(flow, start, end), record.tensor.shape, start, end, slice_, record.time)
        else:
            processed_by_record[record] = ProcessedRecord(packed, None, None, None, None, None, None, None, record.time)

    return processed_by_record

def process_group_stacked(shape_records: list[ModalityRecord], model, dim, return_loss) -> dict[ModalityRecord, ProcessedRecord]:
    # process a group of 2+ same-shaped instances with one batched noise, noising and projection

    stacked = stack([record.tensor for record in shape_records])

    if return_loss:
        times_ = stack([record.time for record in shape_records])
        padded_times = append_dims(times_, stacked.ndim - 1)

        noise = torch.randn_like(stacked)
        noised = stacked * padded_times + noise * (1. - padded_times)
        flow = stacked - noise
    else:
        noised = stacked
        noise = flow = None

    mod = model.get_modality_info(shape_records[0].modality_type)

    projected = mod.latent_to_model(noised) # single projection for the whole group

    processed_by_record = {}

    for ind, record in enumerate(shape_records):
        projected_instance = projected[ind]

        # the projection may downsample (unet style encoders) - the token length and axial
        # shape used for positions and the meta shape string are the *projected* ones

        record.length = math.prod(projected_instance.shape[:-1])
        record.axial_shape = tuple(projected_instance.shape[:-1])

        packed = projected_instance.reshape(record.length, dim)

        if return_loss:
            processed_by_record[record] = ProcessedRecord(packed, noise[ind], noised[ind], flow[ind], None, None, None, None, record.time)
        else:
            processed_by_record[record] = ProcessedRecord(packed, None, None, None, None, None, None, None, record.time)

    return processed_by_record

def process_instance(record: ModalityRecord, model, dim, return_loss) -> ProcessedRecord:
    # process a single instance directly - a stack or cat would be a wasted copy

    mod = model.get_modality_info(record.modality_type)

    if return_loss:
        noise = torch.randn_like(record.tensor)
        noised = record.tensor * record.time + noise * (1. - record.time)
        flow = record.tensor - noise
    else:
        noised = record.tensor
        noise = flow = None

    # note: `latent_to_model` needs a batch dim when channel first

    if mod.channel_first_latent:
        projected = mod.latent_to_model(noised[None, ...])[0]
    else:
        projected = mod.latent_to_model(noised)

    # the projection may downsample (unet style encoders) - the token length and axial
    # shape used for positions and the meta shape string are the *projected* ones

    record.length = math.prod(projected.shape[:-1])
    record.axial_shape = tuple(projected.shape[:-1])

    packed = projected.reshape(record.length, dim)

    if return_loss:
        return ProcessedRecord(packed, noise, noised, flow, None, None, None, None, record.time)

    return ProcessedRecord(packed, None, None, None, None, None, None, None, record.time)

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
    flow_weights
):
    # build the flow extraction functions and loss closures in scan order, so per type lists stay aligned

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

        # maybe decorate the function if model output is predicting clean

        if model.model_output_clean:
            decorator = get_model_output_to_flow_fn(processed.packed, record.time, model.eps, return_decorator = True)
            inverse_fn = decorator(inverse_fn)

        get_pred_flows[modality_type].append(inverse_fn)

        if return_loss:
            flows[modality_type].append(processed.flow)

            weight = record.loss_weight.to(device = model.device, dtype = torch.float) if is_tensor(record.loss_weight) else record.loss_weight

            flow_weights[modality_type].append(weight)

            channel_first = model.get_modality_info(record.modality_type).channel_first_latent

            if exists(processed.slice_):
                # flat-style processing: the noise / noised live in the flat per-type tensor, slice lazily

                get_recon_losses[modality_type].append(get_recon_loss_lazy(processed.noise, processed.noised, processed.time, processed.shape, processed.start, processed.end, processed.slice_, weight, channel_first))

            else:
                get_recon_losses[modality_type].append(get_recon_loss(processed.noise, processed.time, processed.noised, weight, channel_first))

def process_type_grouped(records: list[ModalityRecord], model, dim, return_loss) -> dict[ModalityRecord, ProcessedRecord]:
    # process each (type, shape) group of 2+ instances with one batched noise, noising and
    # projection, and each singleton group per-instance

    processed_by_record = {}

    for shape_records in group_records_by_shape(records).values():

        if len(shape_records) > 1:
            # group of 2+ same-shaped instances - process all at once:
            # one noise, one noising, one projection for the whole group,
            # then scatter each result back into its position in the sequence

            processed_by_record.update(process_group_stacked(shape_records, model, dim, return_loss))

        else:
            # group of one - a stack would be a wasted copy, process the instance directly

            processed_by_record[shape_records[0]] = process_instance(shape_records[0], model, dim, return_loss)

    return processed_by_record

def process_type_hybrid(records: list[ModalityRecord], model, dim, return_loss) -> dict[ModalityRecord, ProcessedRecord]:
    # best of both: same (type, shape) groups of 2+ are processed with one batched noise /
    # noising / projection (no concatenation copies), while all singleton groups of a type are
    # collected and processed together with the flat path (one noise / noising / projection
    # for the whole set) instead of per-instance.

    processed_by_record = {}

    shape_groups = group_records_by_shape(records)

    for shape_records in shape_groups.values():
        if len(shape_records) > 1:
            processed_by_record.update(process_group_stacked(shape_records, model, dim, return_loss))

    singleton_records = [shape_records[0] for shape_records in shape_groups.values() if len(shape_records) == 1]

    if singleton_records:
        processed_by_record.update(process_type_flat(singleton_records, model, dim, return_loss))

    return processed_by_record

def _process_modality_batch_with(
    process_type_fn: Callable,
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool
) -> ProcessedModalityBatch:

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

    processed_by_record = {}

    for modality_type, records in records_by_type.items():
        processed_by_record.update(process_type_fn(records, model, dim, return_loss))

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
        build_record_closures(records, processed_by_record, model, dim, modality_type, return_loss, flows, get_pred_flows, get_recon_losses, flow_weights)

    # pass 4 - assemble each sample into a single pre-allocated buffer with per-chunk scatter,
    # replacing per-chunk allocations, padding and cats

    max_len = max(total_lens)

    loss_weights = build_loss_weights(weight_chunks, batch, max_len, device) if return_loss else None
    excluded = build_excluded_spans(excluded_spans, device) if return_loss else None

    text_bufs = torch.full((batch, max_len), -1, device = device)
    modality_bufs = torch.zeros((batch, max_len, dim), device = device)

    for batch_index, sample_chunks in enumerate(text_chunks):
        for offset, chunk in sample_chunks:
            text_bufs[batch_index, offset:(offset + chunk.shape[0])] = chunk

    for record in modality_records:
        packed = processed_by_record[record].packed
        modality_bufs[record.batch_index, record.scatter_offset:(record.scatter_offset + record.length)] = packed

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
        flow_weights = flow_weights
    )

def process_modality_batch(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool
) -> ProcessedModalityBatch:
    return _process_modality_batch_with(
        process_type_grouped,
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed
    )

def process_modality_batch_flat(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool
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
        return_embed = return_embed
    )

def process_modality_batch_hybrid(
    modalities: list[ModalitySample],
    times: Float['b m'],
    model,
    *,
    need_axial_pos_emb: bool,
    return_loss: bool,
    return_embed: bool
) -> ProcessedModalityBatch:
    return _process_modality_batch_with(
        process_type_hybrid,
        modalities,
        times,
        model,
        need_axial_pos_emb = need_axial_pos_emb,
        return_loss = return_loss,
        return_embed = return_embed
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

        evaluated_pos_emb.append(cat(evaluated_batch_pos_emb, dim = -2))

    return pad_sequence(evaluated_pos_emb, dim = -2, value = 0.)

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

    type_shape_counts = defaultdict(lambda: defaultdict(int))

    total_tokens = 0
    batch_size = 0

    for batch_modalities in modalities:
        batch_size += 1

        for modality in batch_modalities:
            parsed = parse_modality_item(modality)

            if parsed.kind == 'text':
                total_tokens += parsed.tensor.shape[0]
                continue

            mod = model.get_modality_info(parsed.modality_type)
            axial_shape = parsed.tensor.shape[1:] if mod.channel_first_latent else parsed.tensor.shape[:-1]

            total_tokens += math.prod(axial_shape)
            type_shape_counts[parsed.modality_type][axial_shape] += 1

    structure = tuple(
        (modality_type, shape, count)
        for modality_type in sorted(type_shape_counts)
        for shape, count in sorted(type_shape_counts[modality_type].items())
    )

    return (
        str(model.device),
        model.dim,
        batch_size,
        total_tokens,
        need_axial_pos_emb,
        return_loss,
        return_embed,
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
    return_embed: bool
) -> ProcessedModalityBatch:

    # autodetect the fastest strategy for this batch structure (measured once, then cached)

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
            assert (mask_candidate is None) == (mask_reference is None), f'{name}: {mask_name} presence mismatch'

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
    signature: tuple
    user_text: list[Tensor]
    mod_tensors: list[Tensor]
    num_modalities: list[int]
    custom_specs: list[tuple[int, int, str, int, ItemLossWeight, bool]] | None # (batch_idx, item_idx, kind, global_idx, weight, not_attended)

def scan_raw_batch(modalities: list[ModalitySample]) -> BatchScan:
    # single pure-python pass over raw samples - zero tensor allocations, no input mutation

    sig_samples = []
    user_text: list[Tensor] = []
    mod_tensors: list[Tensor] = []
    num_modalities: list[int] = []
    custom_specs = None

    for b, sample in enumerate(modalities):
        sample_sig = []
        num_mod = 0

        for item_idx, item in enumerate(sample):
            # bare text or implicit type-0 modality tensor

            if type(item) is Tensor:
                if item.dtype in (torch.int, torch.long):
                    assert item.ndim <= 1, f'text tensor must be 0D or 1D, received shape {tuple(item.shape)}'
                    sample_sig.append(-1 if item.ndim == 0 else item.shape[0])
                    user_text.append(item)
                else:
                    sample_sig.append((0, item.shape))
                    mod_tensors.append(item)
                    num_mod += 1
                continue

            # standard (modality_type, tensor) tuple

            if type(item) is tuple and len(item) == 2 and type(item[0]) is int:
                mtype, t = item
                sample_sig.append((mtype, t.shape))
                mod_tensors.append(t)
                num_mod += 1
                continue

            # general path: ModalityItem or trailing loss-weight / exclusion spec

            parsed = parse_modality_item(item)
            weight, not_attended = normalize_item_spec(parsed.loss_weight)
            is_custom = not_attended or is_tensor(weight) or weight != 1.0

            if parsed.kind == 'text':
                chunk = parsed.tensor
                assert chunk.ndim == 1 and is_int_tensor(chunk)
                g_idx = len(user_text)
                user_text.append(chunk)
                sample_sig.append(chunk.shape[0])
                spec_kind = 'text'
            else:
                g_idx = len(mod_tensors)
                mod_tensors.append(parsed.tensor)
                sample_sig.append((parsed.modality_type, parsed.tensor.shape))
                num_mod += 1
                spec_kind = 'modality'

            if is_custom:
                custom_specs = default(custom_specs, [])
                custom_specs.append((b, item_idx, spec_kind, g_idx, weight, not_attended))

        sig_samples.append(tuple(sample_sig))
        num_modalities.append(num_mod)

    return BatchScan(
        signature = tuple(sig_samples),
        user_text = user_text,
        mod_tensors = mod_tensors,
        num_modalities = num_modalities,
        custom_specs = custom_specs
    )

# small layout & projection helpers

def _flatten_latent(t: Tensor, channel_first: bool) -> Tensor:
    return t.reshape(t.shape[0], -1) if channel_first else t.reshape(-1, t.shape[-1])

def _flat_slice(t: Tensor, start: int, end: int, channel_first: bool) -> Tensor:
    return t[:, start:end] if channel_first else t[start:end]

def _apply_flat_proj(fn: Callable, t: Tensor, channel_first: bool) -> Tensor:
    return fn(t.unsqueeze(0))[0] if channel_first else fn(t)

def _clean_to_flow(embed: Tensor, clean: Tensor, times: Tensor, eps: float) -> Tensor:
    return (embed - clean.reshape_as(embed)) / (1. - append_dims(times, embed.ndim - 1)).clamp_min(eps)

def _flat_span_indices(batch_indices, offsets, lengths, seq_len: int) -> list[int]:
    return [
        b * seq_len + p
        for b, off, ln in zip(batch_indices, offsets, lengths)
        for p in range(off, min(off + ln, seq_len))
    ]

def _weighted_mse_sum(pred: Tensor, target: Tensor, weights, lengths, channel_first: bool, device, stacked: bool) -> Tensor:
    w = cat([
        w.reshape(-1) if is_tensor(w) else torch.full((ln,), w, device = device, dtype = torch.float)
        for w, ln in zip(weights, lengths)
    ])

    diff = pred - target
    n = pred.shape[0] if stacked else 1
    c = pred.shape[1 if (stacked and channel_first) else (0 if channel_first else -1)]

    if channel_first:
        return ((diff.reshape(n, c, -1) ** 2) * w.view(n, 1, -1)).sum()

    return ((diff.reshape(n, -1, c) ** 2) * w.view(n, -1, 1)).sum()

# axial positional embedding helpers

def _axial_factorized(pos_emb_mlp, max_size: Tensor, coord_seqs: tuple[Tensor, ...]) -> list[Tensor]:
    # evaluate `ContinuousAxialPositionalEmbedding.mlps` directly on pre-cached 1D coordinates

    if hasattr(pos_emb_mlp, 'mlps') and len(pos_emb_mlp.mlps) == len(coord_seqs):
        mlps = pos_emb_mlp.mlps
        first_layer = mlps[0][0] if isinstance(mlps[0], nn.Sequential) else None
        target_dtype = first_layer.weight.dtype if hasattr(first_layer, 'weight') else pos_emb_mlp.dtype

        return [
            mlp(seq if seq.dtype == target_dtype else seq.to(target_dtype))
            for mlp, seq in zip(mlps, coord_seqs)
        ]

    return pos_emb_mlp(max_size, return_factorized = True)

def _combine_axial_grid(factorized: list[Tensor], axial_shape: tuple[int, ...]) -> Tensor:
    embed = factorized[0][:axial_shape[0]]

    for axis_emb, size in zip(factorized[1:], axial_shape[1:]):
        embed = embed.unsqueeze(-2) + axis_emb[:size]

    return embed.reshape(-1, embed.shape[-1])

def _flat_axial_indices(shapes: tuple[tuple[int, ...], ...], device) -> tuple[Tensor, ...]:
    # pre-compute 1D coordinate indices per axis across a heterogeneous list of shapes

    per_axis: list[list[int]] = [[] for _ in range(len(shapes[0]))]

    for shape in shapes:
        total = math.prod(shape)
        stride = total

        for axis, size in enumerate(shape):
            stride //= size
            vals = per_axis[axis]

            for _ in range(total // (size * stride)):
                for coord in range(size):
                    vals.extend([coord] * stride)

    return tuple(tensor(vals, device = device, dtype = torch.long) for vals in per_axis)

# compiled plan components

class TimeSchedule(NamedTuple):
    max_modalities: int
    counts: Tensor
    counts_col: Tensor
    arange: Tensor

    @classmethod
    def build(cls, num_modalities: list[int], device) -> TimeSchedule:
        max_m = max(num_modalities, default = 0)
        counts = tensor(num_modalities, device = device, dtype = torch.long)
        return cls(
            max_modalities = max_m,
            counts = counts,
            counts_col = counts.float().unsqueeze(1),
            arange = torch.arange(max_m, device = device, dtype = torch.long)
        )

    def sample(
        self,
        times: Tensor | None,
        times_fn: Callable | None,
        batch: int,
        device,
        need_velocity_matching: bool,
        delta_time: float
    ) -> tuple[Tensor, Tensor, Tensor | None]:

        max_m = self.max_modalities

        if not exists(times):
            if max_m == 0:
                times = torch.empty((batch, 0), device = device, dtype = torch.float)
            elif exists(times_fn):
                times = times_fn(self.counts)
                if times.device != device:
                    times = times.to(device, non_blocking = True)
            elif max_m == 1:
                # floor(rand * num_mod) is identically 0 when max_modalities == 1
                times = torch.rand((batch, 1), device = device)
            else:
                rand_num = torch.floor(torch.rand((batch, 1), device = device) * self.counts_col)
                prev_decoded = self.arange.unsqueeze(0) < rand_num
                times = torch.where(prev_decoded, 0.5, torch.rand((batch, 1), device = device))
        elif times.device != device:
            times = times.to(device, non_blocking = True)

        orig_times = None
        if need_velocity_matching:
            orig_times = times.clone()
            times = times * (1. - delta_time)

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
            if isinstance(self.span, slice) and self.span.start == self.span.stop:
                return None
            return stack_to_device(user_text, device).to(self.template.dtype)

        if self.mode == 'indexed' and not exists(self.dest_idx):
            return None

        chunks = [t.reshape(1) if t.ndim == 0 else t for t in user_text] if self.has_scalars else user_text
        return cat_to_device(chunks, 0, device).to(self.template.dtype)

    def fill(self, staged: Tensor | None, model, prob_uncond: float, device) -> Tensor:
        if self.mode == 'none':
            buf = self.template
        elif self.mode == 'dense':
            buf = staged.reshape_as(self.template)
        else:
            buf = self.template.clone()

            if exists(staged):
                if self.mode == 'span':
                    buf[:, self.span] = staged
                elif exists(self.dest_idx):
                    buf.view(-1).index_copy_(0, self.dest_idx, staged)

        if model.training and prob_uncond > 0:
            drop_sample = torch.rand((buf.shape[0], 1), device = device) < prob_uncond
            buf = buf.masked_fill(drop_sample & self.user_mask, model.null_text_id)

        return buf

class GroupOutput(NamedTuple):
    packed: Tensor # (total_group_tokens, dim), with axial pos emb fused
    projected_clean: Tensor | None # pre-pos-emb tokens (for model_output_clean / return_embed)
    noise: Tensor | None
    noised: Tensor | None
    flow: Tensor | None
    times: Tensor | None # (G,) per-record times
    flat_times: Tensor | None # (1, S) or (S, 1) for 'flat' mode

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
    channel_first: bool
    has_encoder: bool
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
    pos_emb_axis_idx: tuple[Tensor, ...] | None = None
    extract_sel: slice | Tensor | None = None

    def gather_times(self, times_aligned: Tensor) -> Tensor:
        flat = times_aligned.reshape(-1)
        return flat[self.time_sel] if isinstance(self.time_sel, slice) else flat.index_select(0, self.time_sel)

    def execute(
        self,
        mod_tensors: list[Tensor],
        times_aligned: Tensor,
        model,
        device,
        *,
        return_loss: bool,
        need_clean_ref: bool,
        validate: bool = False
    ) -> tuple[GroupOutput, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:

        mod = model.get_modality_info(self.modality_type)
        tensors = mod_tensors if self.mod_indices is None else [mod_tensors[i] for i in self.mod_indices]
        need_times = return_loss or need_clean_ref
        times_vec = self.gather_times(times_aligned) if need_times else None
        cf = self.channel_first
        enc_shapes = flat_times = None

        # 1. batch / encode latent tensors

        if self.mode == 'stacked':
            latent = stack_to_device(tensors, device)

            if self.has_encoder:
                with torch.no_grad():
                    mod.encoder.eval()
                    latent = mod.encoder(latent)

            if validate:
                validate_modality(latent[0], self.modality_type, model)
                enc_shapes = (tuple(latent.shape[1:]),) * len(tensors)

            t_scale = append_dims(times_vec, latent.ndim - 1) if return_loss else None
        else:
            if self.has_encoder:
                encoded = [None] * len(tensors)
                with torch.no_grad():
                    mod.encoder.eval()
                    for sub in self.enc_subgroups:
                        enc = mod.encoder(stack_to_device([tensors[i] for i in sub], device))
                        for k, li in enumerate(sub):
                            encoded[li] = enc[k]
                tensors = encoded

            if validate:
                for t in tensors:
                    validate_modality(t, self.modality_type, model)
                enc_shapes = tuple(tuple(t.shape) for t in tensors)
                rec_lens = tuple(math.prod(s[1:] if cf else s[:-1]) for s in enc_shapes)

                if all(l == rec_lens[0] for l in rec_lens):
                    self.flat_uniform_len = rec_lens[0]
                else:
                    self.flat_repeat_idx = tensor([i for i, l in enumerate(rec_lens) for _ in range(l)], device = device, dtype = torch.long)

            latent = cat_to_device([_flatten_latent(t, cf) for t in tensors], 1 if cf else 0, device)

            if need_times:
                if exists(self.flat_uniform_len):
                    ft = times_vec.unsqueeze(-1).expand(-1, self.flat_uniform_len)
                else:
                    ft = times_vec.index_select(0, self.flat_repeat_idx)
                flat_times = ft.reshape(1, -1) if cf else ft.reshape(-1, 1)

            t_scale = flat_times

        # 2. noise & flow target

        if return_loss:
            noise = torch.randn_like(latent)
            flow = latent - noise
            noised = torch.addcmul(noise, flow, t_scale)
        else:
            noised = latent
            noise = flow = None

        # 3. project latent -> model space

        if self.mode == 'stacked':
            projected = mod.latent_to_model(noised)
            proj_axial = tuple(projected.shape[1:-1])
        else:
            projected = _apply_flat_proj(mod.latent_to_model, noised, cf)
            proj_axial = None

        packed = projected.reshape(-1, model.dim)
        out = GroupOutput(packed, packed if need_clean_ref else None, noise, noised, flow, times_vec, flat_times)
        return out, proj_axial, enc_shapes

    def apply_pos_emb(self, g_out: GroupOutput, factorized: list[Tensor]) -> GroupOutput:
        if self.mode == 'stacked':
            pos_emb = _combine_axial_grid(factorized, self.proj_shape)
            packed = (g_out.packed.view(len(self.batch_indices), self.proj_length, -1) + pos_emb).reshape(-1, pos_emb.shape[-1])
        else:
            axis_idx = self.pos_emb_axis_idx
            pos_emb = factorized[0].index_select(0, axis_idx[0])

            for axis_emb, idx in zip(factorized[1:], axis_idx[1:]):
                pos_emb = pos_emb + axis_emb.index_select(0, idx)

            packed = g_out.packed + pos_emb

        return g_out._replace(packed = packed)

    def extract_embed(self, embed: Tensor, part_locals: list[int] | None, dim: int) -> Tensor:
        if part_locals is None:
            if isinstance(self.extract_sel, slice):
                return embed[:, self.extract_sel]
            return embed.reshape(-1, dim).index_select(0, self.extract_sel)

        slices = [
            embed[self.batch_indices[li], self.scatter_offsets[li]:(self.scatter_offsets[li] + self.record_proj_lengths[li])]
            for li in part_locals
        ]
        return slices[0] if len(slices) == 1 else cat(slices, dim = 0)

    def filter_participants(self, custom_weights, device):
        n_recs = len(self.batch_indices)
        if custom_weights is None:
            return True, False, None, None

        mod_idxs = tuple(range(n_recs)) if self.mod_indices is None else self.mod_indices
        part_locals, part_weights, has_non_unit = [], [], False

        for li, gm_idx in enumerate(mod_idxs):
            spec = custom_weights.get(gm_idx)

            if spec is None:
                part_locals.append(li)
                part_weights.append(1.0)
                continue

            w, not_att = spec
            if is_withheld(w, not_att):
                continue

            part_locals.append(li)
            if is_tensor(w):
                part_weights.append(w.to(device = device, dtype = torch.float))
                has_non_unit = True
            else:
                part_weights.append(w)
                has_non_unit |= (w != 1.0)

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
        recon_slots
    ) -> Tensor | None:
        # project transformer embeddings back to latent space, compute flow MSE sum, populate optional outputs

        dim = model.dim
        cf = self.channel_first
        mtype = self.modality_type
        mod = model.get_modality_info(mtype)
        n_recs = len(self.batch_indices)

        all_part, has_non_unit, part_locals, part_weights = self.filter_participants(custom_weights, device)
        if not all_part and not part_locals:
            return None

        g_embed = self.extract_embed(embed, None if all_part else part_locals, dim)
        locals_iter = range(n_recs) if all_part else part_locals
        is_stacked = (self.mode == 'stacked')

        if is_stacked:
            n_part = n_recs if all_part else len(part_locals)
            g_embed = g_embed.reshape(n_part, *self.proj_shape, dim)

            if all_part:
                target_flow, g_times, g_noise, g_noised, g_clean = g_out.flow, g_out.times, g_out.noise, g_out.noised, g_out.projected_clean
            else:
                idx = tensor(part_locals, device = device, dtype = torch.long)
                target_flow = g_out.flow.index_select(0, idx)
                g_times = g_out.times.index_select(0, idx)
                g_noise = g_out.noise.index_select(0, idx) if exists(g_out.noise) else None
                g_noised = g_out.noised.index_select(0, idx) if exists(g_out.noised) else None
                g_clean = g_out.projected_clean.view(n_recs, -1, dim).index_select(0, idx) if exists(g_out.projected_clean) else None

            if model.model_output_clean:
                g_embed = _clean_to_flow(g_embed, g_clean, g_times, model.eps)

            pred_flow = mod.model_to_latent(g_embed)
            tok_count = target_flow.numel() // (n_part * target_flow.shape[1 if cf else -1])
            lengths = (tok_count,) * n_part
        else:
            g_embed = g_embed.reshape(-1, dim)

            if all_part:
                target_flow = g_out.flow
                g_clean, g_ft = g_out.projected_clean, (g_out.flat_times.reshape(-1) if exists(g_out.flat_times) else None)
            else:
                target_flow = cat([_flat_slice(g_out.flow, *self.record_offsets[li], cf) for li in part_locals], dim = 1 if cf else 0)
                if model.model_output_clean:
                    g_clean = cat([g_out.projected_clean[self.record_offsets[li][0]:self.record_offsets[li][1]] for li in part_locals], dim = 0)
                    ft_full = g_out.flat_times.reshape(-1)
                    g_ft = cat([ft_full[self.record_offsets[li][0]:self.record_offsets[li][1]] for li in part_locals], dim = 0)

            if model.model_output_clean:
                g_embed = _clean_to_flow(g_embed, g_clean, g_ft, model.eps)

            pred_flow = _apply_flat_proj(mod.model_to_latent, g_embed, cf)
            lengths = [self.record_proj_lengths[li] for li in locals_iter]

        # flow MSE sum

        if not has_non_unit:
            mse_sum = F.mse_loss(pred_flow, target_flow, reduction = 'sum')
        else:
            mse_sum = _weighted_mse_sum(pred_flow, target_flow, part_weights, lengths, cf, device, stacked = is_stacked)

        # optional per-instance pred_flows & reconstruction losses

        if is_stacked:
            if pred_slots is not None:
                for k, (li, pf_i) in enumerate(zip(locals_iter, pred_flow.unbind(0))):
                    t_i = self.type_scan_indices[li]
                    pred_slots[mtype][t_i] = pf_i
                    weight_slots[mtype][t_i] = (1.0 if part_weights is None else part_weights[k], pf_i)

            if recon_slots is not None:
                sq_err = (g_noise + pred_flow * (1. - append_dims(g_times, pred_flow.ndim - 1)) - g_noised) ** 2

                if not has_non_unit:
                    for li, r_loss in zip(locals_iter, sq_err.mean(dim = tuple(range(1, sq_err.ndim))).unbind(0)):
                        recon_slots[mtype][self.type_scan_indices[li]] = r_loss
                else:
                    for k, li in enumerate(locals_iter):
                        recon_slots[mtype][self.type_scan_indices[li]] = weighted_token_loss(sq_err[k], part_weights[k], cf)
        elif pred_slots is not None or recon_slots is not None:
            pred_cur = 0

            for k, li in enumerate(locals_iter):
                ln = self.record_proj_lengths[li]
                enc_shape = self.record_enc_shapes[li]
                t_i = self.type_scan_indices[li]
                pf_i = _flat_slice(pred_flow, pred_cur, pred_cur + ln, cf).reshape(enc_shape)
                pred_cur += ln
                w_val = 1.0 if part_weights is None else part_weights[k]

                if pred_slots is not None:
                    pred_slots[mtype][t_i] = pf_i
                    weight_slots[mtype][t_i] = (w_val, pf_i)

                if recon_slots is not None:
                    s0, e0 = self.record_offsets[li]
                    noise_i = _flat_slice(g_out.noise, s0, e0, cf).reshape(enc_shape)
                    noised_i = _flat_slice(g_out.noised, s0, e0, cf).reshape(enc_shape)
                    recon_slots[mtype][t_i] = weighted_token_loss((noise_i + pf_i * (1. - g_out.times[li]) - noised_i) ** 2, w_val, cf)

        return mse_sum

class PreparedBatch(NamedTuple):
    plan: CompiledPlan
    tokens: Tensor # (B, seq_len, dim)
    text_labels: Tensor | None # (B, seq_len)
    text_weights: Tensor | None
    times: Tensor
    orig_times: Tensor | None
    times_cond: Tensor # (B, seq_len)
    excluded_spans: Tensor | None
    excluded_key: tuple | None
    group_outputs: list[GroupOutput]
    record_custom_weights: dict[int, tuple[ItemLossWeight, bool]] | None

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
    non_mod_idx: Tensor | None
    token_dest_idx: Tensor | None
    text_loss_sel: str | Tensor | None # None (empty), 'all', or 1D flat_idx
    sample_item_spans: tuple[tuple[tuple[str, int, int, int, int, int], ...], ...]
    modality_positions_tensor: Tensor # (B, max(1, max_m), 3)
    last_modality_proj_length: int
    is_any_modality: Tensor # Bool(B, seq_len)
    rotary_positions: Tensor # Long(B, seq_len)
    max_rotary_pos_plus_one: int
    modality_loss_weights: Tensor # Float(num_modalities)
    pos_emb_max_dims: dict[int, Tensor]
    pos_emb_coords: dict[int, tuple[Tensor, ...]]
    attn_mask_base_key: tuple
    _rotary_emb_cache: tuple | None = None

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

    def assemble_tokens(self, text_seq: Tensor, group_outputs: list[GroupOutput], model) -> Tensor:
        if not self.groups:
            return model.text_embed(text_seq.clamp_min(0))

        text_emb = model.text_embed(text_seq.reshape(-1).index_select(0, self.non_mod_idx).clamp_min(0))
        combined = cat((text_emb, *(g.packed for g in group_outputs)), dim = 0)
        total_slots = self.batch * self.seq_len
        alloc = torch.empty if self.token_dest_idx.numel() == total_slots else torch.zeros
        buf = alloc((total_slots, model.dim), device = self.device, dtype = combined.dtype)
        return buf.index_copy(0, self.token_dest_idx, combined).view(self.batch, self.seq_len, model.dim)

    def compute_times_cond(self, times_aligned: Tensor) -> Tensor:
        max_m = self.time_schedule.max_modalities

        if max_m == 0:
            return self.time_cond_map

        if max_m == 1:
            mask = self.time_cond_map
            return times_aligned[:, :1] * (mask if mask.dtype == times_aligned.dtype else mask.to(times_aligned.dtype))

        return F.pad(times_aligned, (0, 1), value = 0.).gather(1, self.time_cond_map)

    def get_rotary_emb(self, rotary_module, tokens_seen: int = 0) -> Tensor:
        if tokens_seen == 0 and not rotary_module.learned_freq and not rotary_module.freqs.requires_grad:
            cache_key = (id(rotary_module), rotary_module.freqs._version, rotary_module.freqs.dtype)
            cached = self._rotary_emb_cache
            if cached is not None and cached[0] == cache_key:
                return cached[1]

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
            seq = torch.arange(self.seq_len, device = self.device)
            is_causal = seq.unsqueeze(1) >= seq.unsqueeze(0)
            _, offsets, length = self.modality_positions_tensor.unbind(dim = -1)
            is_modality = (
                (seq.view(1, 1, -1, 1) >= offsets.view(*offsets.shape, 1, 1)) &
                (seq.view(1, 1, 1, -1) < (offsets + length).view(*offsets.shape, 1, 1))
            )
            mask = is_causal | is_modality.any(dim = 1)

            if exists(excluded_spans):
                starts, ends = excluded_spans.unbind(dim = -1)
                is_excluded = ((seq >= starts.unsqueeze(-1)) & (seq < ends.unsqueeze(-1))).any(dim = 1)
                mask = mask & ~(is_excluded.unsqueeze(2) | is_excluded.unsqueeze(1))

            return mask

        return get_lru_cache(model, '_attn_mask_cache', max_size = 32, max_bytes = 64 * 1024 * 1024).get_or_build(key, build)

    def build_custom_specs(self, scan: BatchScan, return_loss: bool):
        weight_chunks: list[list[tuple[int, int, ItemLossWeight]]] = [[] for _ in range(self.batch)]
        excluded_list: list[list[tuple[int, int]]] = [[] for _ in range(self.batch)]
        record_weights: dict[int, tuple[ItemLossWeight, bool]] = {}

        for b, item_idx, kind, global_idx, weight, not_att in scan.custom_specs:
            _, _, item_start, scatter_off, item_end, item_len = self.sample_item_spans[b][item_idx]

            if kind == 'text':
                if is_tensor(weight):
                    assert weight.numel() == item_len, f'per-token loss weights must match the number of text tokens ({item_len}), received {weight.numel()}'
                weight_chunks[b].append((item_start, item_end, 0. if not_att else weight))
            else:
                if is_tensor(weight):
                    assert weight.numel() == item_len, f'per-token loss weights must match the number of modality tokens ({item_len}), received {weight.numel()}'
                    weight_chunks[b].append((scatter_off, scatter_off + item_len, weight))
                elif weight != 1.0:
                    weight_chunks[b].append((item_start, item_end, weight))
                record_weights[global_idx] = (weight, not_att)

            if not_att:
                excluded_list[b].append((item_start, item_end))

        loss_weights = build_loss_weights(weight_chunks, self.batch, self.max_len, self.device) if return_loss else None
        excluded_spans = build_excluded_spans(excluded_list, self.device) if return_loss else None
        excluded_key = tuple(tuple(s) for s in excluded_list) if exists(excluded_spans) else None
        return loss_weights, excluded_spans, excluded_key, (record_weights or None)

    def pred_flow_closures(self, prep: PreparedBatch, model) -> GetPredFlows:
        # lazily build per-instance closures in scan order (only used when `return_embed = True`)

        dim = model.dim
        get_pred_flows: GetPredFlows = defaultdict(list)
        per_type_slots = {mtype: [None] * count for mtype, count in enumerate(self.num_records_per_type) if count > 0}

        for gp, g_out in zip(self.groups, prep.group_outputs):
            slots = per_type_slots[gp.modality_type]

            for li, (t_scan_i, b_idx, scatter_off, p_shape, p_len, (s0, e0)) in enumerate(zip(
                gp.type_scan_indices, gp.batch_indices, gp.scatter_offsets,
                gp.record_proj_shapes, gp.record_proj_lengths, gp.record_offsets
            )):
                unpack_fn = lambda e, shape = p_shape, d = dim: e.reshape(*shape, d)
                inv_fn = model_to_pred_flow(b_idx, scatter_off, p_len, unpack_fn)

                if model.model_output_clean:
                    decorator = get_model_output_to_flow_fn(g_out.projected_clean[s0:e0], g_out.times[li], model.eps, return_decorator = True)
                    inv_fn = decorator(inv_fn)

                slots[t_scan_i] = inv_fn

        for mtype, slots in per_type_slots.items():
            get_pred_flows[mtype] = slots

        return get_pred_flows

    def text_loss(self, embed: Tensor, prep: PreparedBatch, model) -> Tensor:
        # project `to_text_logits` only on valid non-modality label positions + fused cross_entropy

        sel = self.text_loss_sel
        if sel is None:
            return model.zero

        labels, weights = prep.text_labels, prep.text_weights

        if sel == 'all':
            valid_embed = embed.reshape(-1, model.dim)
            valid_labels = labels.reshape(-1)
            valid_weights = weights.reshape(-1) if exists(weights) else None
        else:
            valid_embed = embed.reshape(-1, model.dim).index_select(0, sel)
            valid_labels = labels.reshape(-1).index_select(0, sel)
            valid_weights = weights.reshape(-1).index_select(0, sel) if exists(weights) else None

        valid_labels = valid_labels.masked_fill(valid_labels == model.null_text_id, model.ignore_index)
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
        has_recon_loss: bool
    ):
        num_types = model.num_modalities
        loss_sums: list[Tensor | None] = [None] * num_types
        pred_slots = [[None] * self.num_records_per_type[m] for m in range(num_types)] if need_pred_flows else None
        recon_slots = [[None] * self.num_records_per_type[m] for m in range(num_types)] if has_recon_loss else None
        weight_slots = [[None] * self.num_records_per_type[m] for m in range(num_types)] if need_pred_flows else None

        for gp, g_out in zip(self.groups, prep.group_outputs):
            mse_sum = gp.post_flow(
                embed, g_out, prep.record_custom_weights, model, self.device,
                pred_slots = pred_slots, weight_slots = weight_slots, recon_slots = recon_slots
            )
            if mse_sum is not None:
                m = gp.modality_type
                loss_sums[m] = mse_sum if loss_sums[m] is None else (loss_sums[m] + mse_sum)

        flow_losses = [s / self.total_tokens for s in loss_sums if s is not None]
        pred_flows = [[x for x in slots if x is not None] for slots in pred_slots] if need_pred_flows else None
        recon_losses = [[x for x in slots if x is not None] for slots in recon_slots] if has_recon_loss else [[] for _ in range(num_types)]
        weight_specs = [[x for x in slots if x is not None] for slots in weight_slots] if need_pred_flows else None
        return flow_losses, pred_flows, recon_losses, weight_specs

# plan compilation

def _resolve_groups(
    raw_sig: tuple,
    model,
    device,
    *,
    strategy: str,
    run_encoders: bool,
    need_axial_pos_emb: bool,
    max_modalities: int
) -> tuple[list[GroupPlan], list[tuple[int, ...]], int, dict[int, int]]:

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
        can_flat = latent_projection_is_linear(mod.latent_to_model) and latent_projection_is_linear(mod.model_to_latent)

        shape_groups: dict[tuple[int, ...], list] = defaultdict(list)
        for rec in recs:
            shape_groups[rec[4]].append(rec)

        eff = strategy
        if strategy == 'auto':
            eff = 'grouped' if (not can_flat or all(len(g) > 1 for g in shape_groups.values())) else 'flat'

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

    for mtype, mode, recs in raw_specs:
        mod = model.get_modality_info(mtype)
        has_encoder = run_encoders and exists(mod.encoder)
        mod_indices = tuple(r[0] for r in recs)
        n_recs = len(recs)
        is_all_mods = (n_recs == global_mod_idx and mod_indices == tuple(range(global_mod_idx)))

        flat_t = tuple(r[2] * max_modalities + r[3] for r in recs)
        t_first = flat_t[0]
        t_contig = all(flat_t[i] == t_first + i for i in range(1, n_recs))
        time_sel = slice(t_first, t_first + n_recs) if t_contig else tensor(flat_t, device = device, dtype = torch.long)

        enc_subgroups = None
        if mode == 'flat' and has_encoder:
            sub_map: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for li, r in enumerate(recs):
                sub_map[r[4]].append(li)
            enc_subgroups = [tuple(idxs) for idxs in sub_map.values()]

        groups.append(GroupPlan(
            modality_type = mtype,
            mode = mode,
            mod_indices = None if is_all_mods else mod_indices,
            type_scan_indices = tuple(r[1] for r in recs),
            batch_indices = tuple(r[2] for r in recs),
            channel_first = mod.channel_first_latent,
            has_encoder = has_encoder,
            has_pos_emb = need_axial_pos_emb and exists(mod.pos_emb_mlp),
            time_sel = time_sel,
            enc_subgroups = enc_subgroups
        ))
        full_mod_indices.append(mod_indices)

    return groups, full_mod_indices, global_mod_idx, type_counts

def _build_text_plan(
    batch: int,
    max_len: int,
    meta_chunks_all,
    user_spans_all,
    text_count: int,
    has_scalars: bool,
    is_dense_text: bool,
    device
) -> tuple[TextPlan, Tensor]:

    template = torch.full((batch, max_len), -1, device = device, dtype = torch.long)
    user_mask_cpu = torch.zeros((batch, max_len), dtype = torch.bool)
    text_or_meta_cpu = torch.zeros((batch, max_len), dtype = torch.bool)

    for b, chunks in enumerate(meta_chunks_all):
        for off, chunk, is_cfg_text in chunks:
            c_len = chunk.shape[0]
            if c_len > 0:
                template[b, off:(off + c_len)] = chunk
                text_or_meta_cpu[b, off:(off + c_len)] = True
                if is_cfg_text:
                    user_mask_cpu[b, off:(off + c_len)] = True

    for b, spans in enumerate(user_spans_all):
        for start, end, _ in spans:
            if end > start:
                user_mask_cpu[b, start:end] = True
                text_or_meta_cpu[b, start:end] = True

    user_mask = user_mask_cpu.to(device)

    if text_count == 0:
        tplan = TextPlan(template, user_mask, 'none', has_scalars = has_scalars)
    elif is_dense_text:
        tplan = TextPlan(template, user_mask, 'dense', has_scalars = has_scalars)
    elif batch > 0 and len(user_spans_all[0]) == 1 and all(s == user_spans_all[0] for s in user_spans_all[1:]):
        s0, e0, is_sc = user_spans_all[0][0]
        tplan = TextPlan(template, user_mask, 'span', span = s0 if is_sc else slice(s0, e0), has_scalars = has_scalars)
    else:
        flat_dest = [b * max_len + p for b, spans in enumerate(user_spans_all) for s0, e0, _ in spans for p in range(s0, e0)]
        dest_idx = tensor(flat_dest, device = device, dtype = torch.long) if flat_dest else None
        tplan = TextPlan(template, user_mask, 'indexed', dest_idx = dest_idx, has_scalars = has_scalars)

    return tplan, text_or_meta_cpu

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
    velocity_consistency_delta_time: float
) -> tuple[CompiledPlan, list[GroupOutput], Tensor, Tensor, Tensor | None]:

    batch = len(scan.signature)
    time_schedule = TimeSchedule.build(scan.num_modalities, device)
    max_modalities = time_schedule.max_modalities

    times, times_aligned, orig_times = time_schedule.sample(
        times, num_modalities_to_times_fn, batch, device,
        need_velocity_matching, velocity_consistency_delta_time
    )

    # 1. group and execute modalities once with validation to discover projected shapes

    groups, full_mod_indices, total_mod_count, type_counts = _resolve_groups(
        scan.signature, model, device,
        strategy = strategy, run_encoders = run_encoders,
        need_axial_pos_emb = need_axial_pos_emb, max_modalities = max_modalities
    )

    need_clean_ref = model.model_output_clean and (return_loss or return_embed)
    proj_axial_by_mod = [()] * total_mod_count
    proj_len_by_mod = [0] * total_mod_count
    group_outputs: list[GroupOutput] = []

    for gp, mod_idxs in zip(groups, full_mod_indices):
        g_out, proj_axial, enc_shapes = gp.execute(
            scan.mod_tensors, times_aligned, model, device,
            return_loss = return_loss, need_clean_ref = need_clean_ref, validate = True
        )
        n_recs = len(mod_idxs)
        gp.record_enc_shapes = enc_shapes

        if gp.mode == 'stacked':
            proj_len = math.prod(proj_axial)
            gp.proj_shape = proj_axial
            gp.proj_length = proj_len
            gp.record_proj_shapes = (proj_axial,) * n_recs
            gp.record_proj_lengths = (proj_len,) * n_recs
            gp.record_offsets = tuple((i * proj_len, (i + 1) * proj_len) for i in range(n_recs))
        else:
            rec_shapes = tuple(s[1:] if gp.channel_first else s[:-1] for s in enc_shapes)
            rec_lens = tuple(math.prod(s) for s in rec_shapes)
            offsets, cur = [], 0
            for ln in rec_lens:
                offsets.append((cur, cur + ln))
                cur += ln

            gp.record_proj_shapes = rec_shapes
            gp.record_proj_lengths = rec_lens
            gp.record_offsets = tuple(offsets)
            gp.proj_length = cur

            if gp.has_pos_emb:
                gp.pos_emb_axis_idx = _flat_axial_indices(rec_shapes, device)

        for g_i, p_ax, p_ln in zip(mod_idxs, gp.record_proj_shapes, gp.record_proj_lengths):
            proj_axial_by_mod[g_i] = p_ax
            proj_len_by_mod[g_i] = p_ln

        group_outputs.append(g_out)

    # 2. walk sequence layout (offsets, meta tokens, user spans, modality positions)

    sos_t = tensor([model.sos_id], device = device, dtype = torch.long) if prepend_sos_eos else None
    eos_t = tensor([model.eos_id], device = device, dtype = torch.long) if prepend_sos_eos else None

    total_lens, meta_chunks_all, user_spans_all, modality_positions, sample_item_spans = [], [], [], [], []
    scatter_by_mod = [0] * total_mod_count
    pos_emb_shapes_by_type: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    text_idx = mod_idx = 0
    has_scalars = False

    for sample_sig in scan.signature:
        offset = 0
        meta_chunks, user_spans, mod_pos, item_spans = [], [], [], []

        if prepend_sos_eos:
            meta_chunks.append((0, sos_t, True))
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
            mod = model.get_modality_info(mtype)
            precede = succeed = 0

            if not return_embed:
                shape_str = join([*map(str, p_axial)], ',')
                meta_t, shape_t, som_t, eom_t = get_cached_meta_tokens(model, device, shape_str, mtype)
                precede, succeed = len(shape_t) + 2, 1
                meta_chunks.extend((
                    (offset, meta_t, False),
                    (offset + 1, shape_t, False),
                    (offset + precede - 1, som_t, False),
                    (offset + precede + p_len, eom_t, False)
                ))

            scatter_off = offset + precede
            item_end = scatter_off + p_len + succeed
            scatter_by_mod[mod_idx] = scatter_off
            mod_pos.append((mtype, scatter_off, p_len))
            item_spans.append(('modality', mod_idx, offset, scatter_off, item_end, p_len))

            if need_axial_pos_emb and exists(mod.pos_emb_mlp):
                pos_emb_shapes_by_type[mtype].append(p_axial)

            mod_idx += 1
            offset = item_end

        if prepend_sos_eos:
            meta_chunks.append((offset, eos_t, True))
            offset += 1

        total_lens.append(offset)
        meta_chunks_all.append(meta_chunks)
        user_spans_all.append(user_spans)
        modality_positions.append(mod_pos)
        sample_item_spans.append(tuple(item_spans))

    max_len = max(total_lens, default = 0)
    total_tokens = sum(total_lens)
    seq_len = (max_len - 1) if (return_loss and max_len > 0) else max_len

    # 3. build text plan & structural tensors

    is_dense_text = (total_mod_count == 0 and not prepend_sos_eos and all(l == max_len for l in total_lens))
    text_plan, text_or_meta_cpu = _build_text_plan(
        batch, max_len, meta_chunks_all, user_spans_all,
        text_idx, has_scalars, is_dense_text, device
    )

    m_pad = max(1, max_modalities)
    padded_mod_pos = [m if len(m) == m_pad else [*m, *((0, 0, 0),) * (m_pad - len(m))] for m in modality_positions]
    mod_pos_tensor = tensor(padded_mod_pos, device = device, dtype = torch.long)
    last_mod_proj_len = max((m[-1][2] if m else 0) for m in modality_positions) if max_modalities > 0 else 0

    is_any_mod_cpu = torch.zeros((batch, seq_len), dtype = torch.bool)
    is_extra_cpu = torch.zeros((batch, seq_len), dtype = torch.bool)
    time_idx_cpu = torch.full((batch, seq_len), max_modalities, dtype = torch.long) if max_modalities > 1 else None
    type_tok_counts = [0] * model.num_modalities

    for b, mod_pos in enumerate(modality_positions):
        for m_i, (mtype, off, ln) in enumerate(mod_pos):
            s, e = off, min(off + ln, seq_len)
            if e > s:
                is_any_mod_cpu[b, s:e] = True
                if e > s + 1:
                    is_extra_cpu[b, (s + 1):e] = True
                if time_idx_cpu is not None:
                    time_idx_cpu[b, s:e] = m_i
                type_tok_counts[mtype] += (e - s)

    is_any_modality = is_any_mod_cpu.to(device)
    rot_cpu = (torch.arange(seq_len, dtype = torch.long) - is_extra_cpu.cumsum(dim = -1)) if seq_len > 0 else torch.empty((batch, 0), dtype = torch.long)
    max_rotary_pos_plus_one = (int(rot_cpu[:, -1].max()) + 1) if (seq_len > 0 and batch > 0) else 1
    rotary_positions = rot_cpu.to(device)
    modality_loss_weights = tensor([c / total_tokens if total_tokens > 0 else 0.0 for c in type_tok_counts], device = device, dtype = torch.float)

    if max_modalities == 0:
        time_cond_map = torch.zeros((batch, seq_len), device = device, dtype = torch.float)
    elif max_modalities == 1:
        time_cond_map = is_any_modality.float()
    else:
        time_cond_map = time_idx_cpu.to(device)

    pos_emb_max_dims = {mtype: tensor(shapes, dtype = torch.long).amax(dim = 0) for mtype, shapes in pos_emb_shapes_by_type.items()}
    pos_emb_coords = {
        mtype: tuple(torch.arange(int(d), device = device, dtype = torch.float).unsqueeze(-1) for d in dims.tolist())
        for mtype, dims in pos_emb_max_dims.items()
    }

    # 4. finalize group extraction selectors, universal token scatter index & text loss index

    mod_dest_list: list[int] = []

    for gp, mod_idxs in zip(groups, full_mod_indices):
        rec_offs = tuple(scatter_by_mod[i] for i in mod_idxs)
        gp.scatter_offsets = rec_offs
        flat_ext = _flat_span_indices(gp.batch_indices, rec_offs, gp.record_proj_lengths, seq_len)
        mod_dest_list.extend(flat_ext)

        # uniform 1-per-sample slice (e.g. MNIST) -> zero-copy view `embed[:, s:e]`

        is_uniform_slice = (
            gp.mode == 'stacked' and
            batch > 0 and
            len(mod_idxs) == batch and
            gp.batch_indices == tuple(range(batch)) and
            all(off == rec_offs[0] for off in rec_offs[1:]) and
            rec_offs[0] + gp.proj_length <= seq_len
        )
        gp.extract_sel = slice(rec_offs[0], rec_offs[0] + gp.proj_length) if is_uniform_slice else tensor(flat_ext, device = device, dtype = torch.long)

    if total_mod_count == 0:
        non_mod_idx = token_dest_idx = None
    else:
        non_mod_cpu = torch.nonzero(~is_any_mod_cpu.view(-1), as_tuple = False).squeeze(-1)
        non_mod_idx = non_mod_cpu.to(device)
        token_dest_idx = cat((non_mod_cpu, tensor(mod_dest_list, dtype = torch.long)), dim = 0).to(device)

    text_loss_sel = None
    if return_loss and seq_len > 0:
        valid_mask = ((~is_any_mod_cpu) & text_or_meta_cpu[:, 1:]) if model.ignore_index == -1 else (~is_any_mod_cpu)
        if valid_mask.all():
            text_loss_sel = 'all'
        elif valid_mask.any():
            text_loss_sel = torch.nonzero(valid_mask.view(-1), as_tuple = False).squeeze(-1).to(device)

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
        non_mod_idx = non_mod_idx,
        token_dest_idx = token_dest_idx,
        text_loss_sel = text_loss_sel,
        sample_item_spans = tuple(sample_item_spans),
        modality_positions_tensor = mod_pos_tensor,
        last_modality_proj_length = last_mod_proj_len,
        is_any_modality = is_any_modality,
        rotary_positions = rotary_positions,
        max_rotary_pos_plus_one = max_rotary_pos_plus_one,
        modality_loss_weights = modality_loss_weights,
        pos_emb_max_dims = pos_emb_max_dims,
        pos_emb_coords = pos_emb_coords,
        attn_mask_base_key = (device_key(device), seq_len, tuple(tuple(m) for m in modality_positions))
    )

    return plan, group_outputs, times, times_aligned, orig_times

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
    velocity_consistency_delta_time: float
) -> PreparedBatch:

    input_times = times
    scan = scan_raw_batch(modalities)
    plan_key = (
        device_key(device), strategy, return_loss, return_embed,
        prepend_sos_eos, need_axial_pos_emb, run_encoders, model.ignore_index, scan.signature
    )

    plan_cache = get_lru_cache(model, '_forward_plan_cache', max_size = 128)
    plan: CompiledPlan | None = plan_cache.get(plan_key)
    need_clean_ref = model.model_output_clean and (return_loss or return_embed)
    staged_text = None

    if plan is not None:
        # stage user text H2D upfront before GPU compute to overlap host transfer

        staged_text = plan.text_plan.stage(scan.user_text, device)

        times, times_aligned, orig_times = plan.time_schedule.sample(
            input_times, num_modalities_to_times_fn, plan.batch, device,
            need_velocity_matching, velocity_consistency_delta_time
        )

        group_outputs = []
        shapes_valid = True

        for gp in plan.groups:
            g_out, proj_axial, _ = gp.execute(
                scan.mod_tensors, times_aligned, model, device,
                return_loss = return_loss, need_clean_ref = need_clean_ref
            )
            valid = (proj_axial == gp.proj_shape) if gp.mode == 'stacked' else (g_out.packed.shape[0] == gp.proj_length)
            if not valid:
                shapes_valid = False
                break
            group_outputs.append(g_out)

        if not shapes_valid:
            plan = staged_text = None

    if plan is None:
        plan, group_outputs, times, times_aligned, orig_times = _compile_plan(
            scan, input_times, num_modalities_to_times_fn, model, device,
            strategy = strategy, prepend_sos_eos = prepend_sos_eos, return_loss = return_loss,
            return_embed = return_embed, need_axial_pos_emb = need_axial_pos_emb,
            run_encoders = run_encoders, need_velocity_matching = need_velocity_matching,
            velocity_consistency_delta_time = velocity_consistency_delta_time
        )
        plan_cache.put(plan_key, plan)

    group_outputs = plan.apply_pos_embs(group_outputs, model)

    if staged_text is None:
        staged_text = plan.text_plan.stage(scan.user_text, device)

    text_buf = plan.text_plan.fill(staged_text, model, prob_uncond, device)
    text_labels = text_buf[:, 1:] if return_loss else None
    text_seq = text_buf[:, :plan.seq_len]

    if exists(scan.custom_specs):
        loss_weights, excluded_spans, excluded_key, record_custom_weights = plan.build_custom_specs(scan, return_loss)
        text_weights = loss_weights[:, 1:] if exists(loss_weights) else None
    else:
        text_weights = excluded_spans = excluded_key = record_custom_weights = None

    tokens = plan.assemble_tokens(text_seq, group_outputs, model)
    times_cond = plan.compute_times_cond(times_aligned)

    return PreparedBatch(
        plan = plan,
        tokens = tokens,
        text_labels = text_labels,
        text_weights = text_weights,
        times = times,
        orig_times = orig_times,
        times_cond = times_cond,
        excluded_spans = excluded_spans,
        excluded_key = excluded_key,
        group_outputs = group_outputs,
        record_custom_weights = record_custom_weights
    )
