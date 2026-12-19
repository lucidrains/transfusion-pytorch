from __future__ import annotations

"""
global ein notation

b - batch
t - one modality type
m - separate modality instance
n - sequence
d - dimension
l - logits (text)
i, j - sequence (row, col)
p - positions
"""

import os
import math
from collections import defaultdict
from collections.abc import Callable

from itertools import chain
from functools import partial, wraps, cache
from dataclasses import dataclass
from typing import Any, NamedTuple, Literal

import torch
import torch.nn.functional as F
from torch import nn, Tensor, tensor, is_tensor, cat, stack, atleast_1d
from torch.distributions import Distribution
from torch.nn import Module, ModuleList, Linear

from torch.utils.data import Dataset, DataLoader
from torch.utils._pytree import tree_map, tree_flatten, tree_unflatten

from torchdiffeq import odeint

import einx
from einops.layers.torch import Rearrange
from einops import rearrange, repeat, reduce, einsum, pack, unpack

from ema_pytorch import EMA

from axial_positional_embedding import ContinuousAxialPositionalEmbedding

from rotary_embedding_torch import RotaryEmbedding, apply_rotary_emb

from tqdm import tqdm
from loguru import logger

from torch_einops_utils import (
    clamp,
    lens_to_mask,
    pack_with_inverse,
    tree_map_tensor,
    tree_map_tensor_to_device,
    temp_eval,
    reverse_cumsum,
    pad_left_at_dim,
    pad_right_at_dim,
    pad_right_at_dim_to,
    pad_sequence,
    batched_index_select,
)
from torch_einops_utils.shape import shape, size

from .welford_normalizer import (
    WelfordNormalizer,
    apply_latent_normalizer,
)

from .modality_processing import (
    ItemLossWeight,
    ModalitySampleItem,
    ModalitySample,
    ModalityItem,
    GetPredFlows,
    parse_modality_item,
    normalize_item_spec,
    is_withheld,
    apply_clean_context_times,
    sample_modality_times,
    sample_modality_noise,
    sample_modality_noise_like,
    sample_batch_modality_times,
    BC_PAD_BLOCK,
    sample_context_times,
    excluded_spans_to_mask,
    build_block_causal_dense_mask,
    build_block_causal_naive_meta,
    to_named_modality_item,
    get_model_output_to_flow_fn,
    evaluate_modality_pos_emb,
    get_cached_meta_tokens,
    DEFAULT_PROCESSING_STRATEGY,
    get_processing_strategy,
    get_lru_cache,
    run_compiled_forward_prep,
    cached_tensor_context
)

# tensor typing

import jaxtyping
from jaxtyping import jaxtyped
from beartype import beartype
from beartype.door import is_bearable

class TorchTyping:
    def __init__(self, abstract_dtype):
        self.abstract_dtype = abstract_dtype

    def __getitem__(self, shapes: str):
        return self.abstract_dtype[Tensor, shapes]

Float = TorchTyping(jaxtyping.Float)
Int   = TorchTyping(jaxtyping.Int)
Bool  = TorchTyping(jaxtyping.Bool)

# maybe flex attention

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    if torch.cuda.is_available():
        flex_attention = torch.compile(flex_attention)

except ImportError:
    flex_attention = None

# types

Scalar = Float['']
ModalityKey = int | str

RawModalityPositions = list[list[tuple[int, int, int]]]
SamplePrompt = list[ModalitySampleItem | None] | Tensor | tuple[int, Tensor] | tuple[str, Tensor] | ModalityItem | None

class LossBreakdown(NamedTuple):
    total: Scalar
    text: Scalar
    flow: list[Scalar]
    velocity: list[Scalar] | None = None
    recon: list[Scalar] | None = None

class ModalityInfo(NamedTuple):
    encoder: Module | None
    decoder: Module | None
    latent_to_model: Module
    model_to_latent: Module
    add_pos_emb: bool
    pos_emb_mlp: Module | None
    num_dim: int | None
    dim_latent: int
    default_shape: tuple[int, ...]
    som_id: int
    eom_id: int
    to_shape_fn: Callable | None
    channel_first_latent: bool
    modality_type: int
    normalizer: WelfordNormalizer | None = None
    time_dist: Distribution | Callable | None = None
    noise_dist: Distribution | Callable | None = None

# helper functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def always(val):
    def inner(*args, **kwargs):
        return val
    return inner

def join(arr, delimiter = ''):
    return delimiter.join(arr)

def divisible_by(num, den):
    return (num % den) == 0

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else ((t,) * length)

def is_int_tensor(t):
    return is_tensor(t) and t.dtype in (torch.int, torch.long)

def is_modality_key(v):
    return (isinstance(v, int) and not isinstance(v, bool)) or isinstance(v, str)

def same_modality_key(a, b) -> bool:
    return type(a) is type(b) and a == b

def null_text_tokens(item, null_text_id):
    # null user text / sos / eos for the unconditional CFG branch while preserving
    # modality framing tokens ([meta], shape chars, [som], [eom], all > null_text_id)

    null_fn = lambda t: torch.where(t < null_text_id, null_text_id, t)

    if isinstance(item, tuple) and is_int_tensor(item[0]):
        return (null_fn(item[0]), *item[1:])

    if is_int_tensor(item):
        return null_fn(item)

    return item

def set_dropout_(model: Module, prob: float):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = prob

def add_temp_batch_dim(fn: Callable):
    @wraps(fn)
    def inner(t: Tensor, *args, **kwargs) -> Tensor:
        t = rearrange(t, '... -> 1 ...')
        out = fn(t, *args, **kwargs)
        out = rearrange(out, '1 ... -> ...')
        return out
    return inner

def pack_optional(out, *optionals: tuple[bool, Any]):
    extras = tuple(val for include, val in optionals if include)
    return (out, *extras) if extras else out

def unpack_transformer_out(out, need_hiddens: bool, return_kv_cache: bool):
    if not need_hiddens and not return_kv_cache:
        return out, None, None
    embed, *rest = out
    hiddens = rest.pop(0) if need_hiddens else None
    kv = rest.pop(0) if return_kv_cache else None
    return embed, hiddens, kv

# maybe typecheck

typecheck = jaxtyped(typechecker = beartype) if os.environ.get('TYPECHECK', '').lower() in ('1', 'true') else identity

# default function for constituting modality shape from string

def default_to_modality_shape_fn(maybe_shape_str) -> tuple[int, ...]:
    return tuple([*map(int, maybe_shape_str.split(','))])

def parse_modality_shape(meta_str: str, to_shape_fn: Callable) -> tuple[int, ...] | None:
    if not meta_str:
        return None

    try:
        shape = to_shape_fn(meta_str)
    except (ValueError, TypeError):
        return None

    if isinstance(shape, tuple) and len(shape) > 0 and all(isinstance(d, int) and d > 0 for d in shape):
        return shape

    return None

def ones_times(batch: int, num_modalities: int, device) -> Tensor | None:
    return torch.ones((batch, num_modalities), device = device) if num_modalities > 0 else None

# default function for translating modality length to times (noise level, where 0 is highest noise)

def random_modality_length_to_time_fn(num_modalities: Int['b']) -> Float['b m']:
    batch, device = num_modalities.shape[0], num_modalities.device
    total_modalities = num_modalities.amax().item()
    return torch.rand((batch, total_modalities), device = device)

def default_modality_length_to_time_fn(num_modalities: Int['b']) -> Float['b m']:
    batch, device = num_modalities.shape[0], num_modalities.device
    total_modalities = num_modalities.amax().item()

    if total_modalities == 0:
        return torch.empty((batch, 0), device = device, dtype = torch.float)

    if total_modalities == 1:
        return torch.rand((batch, 1), device = device)

    num_modalities_float = num_modalities.float()
    rand_num_modalities = torch.floor(torch.rand_like(num_modalities_float) * num_modalities)
    seq = torch.arange(total_modalities, device = device)

    prev_decoded_modality = seq.unsqueeze(0) < rand_num_modalities.unsqueeze(1)
    curr_modality_rand_time = torch.rand_like(num_modalities_float)

    # in paper, they fix previous decoded modalities to 500 / 1000 steps for discrete ddpm, here using flow matching with times 0 - 1 so corresponds to 0.5
    return torch.where(prev_decoded_modality, 0.5, curr_modality_rand_time.unsqueeze(1))

# pretty print

def concat_contiguous_text(
    modality_sample: ModalitySample
) -> ModalitySample:
    """ within a modality sample, any two tensors of type int / long will be concatted together if next to each other, so all text is followed by a modality, and all modality followed by text """

    output = []

    for modality in modality_sample:
        if (
            len(output) > 0 and
            is_int_tensor(output[-1]) and is_int_tensor(modality) and
            output[-1].dtype == modality.dtype
        ):
            packed_text, _ = pack((output[-1], modality), '*')
            output[-1] = packed_text

        else:
            output.append(modality)

    return output

def to_named_modality_items(
    samples: ModalitySample | list[ModalitySample]
) -> ModalitySample | list[ModalitySample]:
    # swap modality tuple items with their named equivalents, so a sample can be read directly
    # by attribute, e.g. `samples[0][2].tensor`

    if samples and isinstance(samples[0], list):
        return [to_named_modality_items(sample) for sample in samples]

    for i, sample in enumerate(samples):
        if isinstance(sample, tuple):
            named_item = to_named_modality_item(sample)

            if exists(named_item):
                samples[i] = named_item

    return samples

def print_modality_sample(
    modality_sample: ModalitySample
):
    output = []

    for sample in modality_sample:
        if isinstance(sample, ModalityItem):
            output.append((f'modality:{sample.modality_type}', sample.tensor.shape))
        elif isinstance(sample, tuple):
            modality_type, sample, *_ = sample
            output.append((f'modality:{modality_type}', sample.shape))
        elif is_int_tensor(sample):
            output.append(('text', sample.shape))
        else:
            output.append(('modality', sample.shape))

    logger.info(output)

# character based tokenizer

def char_tokenize(
    text: str,
    device = None,
    offset = 0
) -> Tensor:
    tokenized = tensor([*map(ord, text)], device = device) + offset
    return tokenized.long()

def decode_chars(
    t: Tensor,
    offset = 0,
) -> str:
    byte_list = (t - offset).clamp(min = 0, max = 127).tolist()
    return ''.join([*map(chr, byte_list)])

def get_tokens_since_rightmost_id(
    t: Tensor,
    rightmost_id: int
) -> Tensor:
    """
    ex. [9] [2] [8] [4] [7]
    2 would return [8] [4] [7]
    """

    mask = t == rightmost_id

    if not mask.any():
        return t[0:0] # return empty tensor if no id found

    after_right_mask = reverse_cumsum(mask.int(), dim = 0) == 0
    return t[after_right_mask]

# tensor helpers

def l2norm(t):
    return F.normalize(t, dim = -1)

def softclamp(t, value = 50.):
    return (t / value).tanh() * value

def max_neg_value(t):
    return -torch.finfo(t.dtype).max

def append_dims(t, ndims):
    return t.reshape(*t.shape, *((1,) * ndims))

def is_empty(t):
    return t.numel() == 0

def log(t, eps = 1e-20):
    return torch.log(t.clamp(min = eps))

def gumbel_noise(t):
    noise = torch.rand_like(t)
    return -log(-log(noise))

def gumbel_sample(t, dim = -1, keepdim = True):
    noise = gumbel_noise(t)
    return (t + noise).argmax(dim = dim, keepdim = keepdim)

# dataloader related

def collate_fn(data):
    return [*map(list, data)]

@typecheck
def create_dataloader(dataset: Dataset, **kwargs) -> DataLoader:
    return DataLoader(dataset, collate_fn = collate_fn, **kwargs)

# flex attention mask construction
# https://pytorch.org/blog/flexattention/

def flow_weight_vector(instance_weights: list[float | Tensor], flow_tensors: list[Tensor], channel_first: bool) -> Float['t']:
    # per instance loss weights -> a per-token weight vector, already shaped to broadcast over
    # the packed flow tiles along the feature axis

    per_token = []

    for weight, flow_tensor in zip(instance_weights, flow_tensors):
        if is_tensor(weight):
            per_token.append(weight.reshape(-1))
        else:
            channel_axis = 0 if channel_first else -1
            token_count = flow_tensor.numel() // flow_tensor.shape[channel_axis]
            per_token.append(torch.full((token_count,), weight, device = flow_tensor.device, dtype = torch.float))

    weight = cat(per_token)

    if channel_first:
        return rearrange(weight, 't -> 1 t')

    return rearrange(weight, 't -> t 1')

def causal(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx

def modality(offset, length):

    def mask_fn(b, h, q_idx, kv_idx):
        return (q_idx >= offset) & (kv_idx < (offset + length))

    return mask_fn

def excluded(start, end):

    def mask_fn(b, h, q_idx, kv_idx):
        q_ex = (q_idx >= start) & (q_idx < end)
        kv_ex = (kv_idx >= start) & (kv_idx < end)
        return ~(q_ex | kv_ex) | (q_ex & (q_idx == kv_idx))

    return mask_fn

def transfusion_attn_mask(modalities: Int['b m 3'], excluded_spans: Int['b e 2'] | None = None):
    modalities = modalities.long()

    def mask_mod(b, h, q_idx, kv_idx):
        mask = causal(b, h, q_idx, kv_idx)

        modality_batch = modalities[b]

        for _, offset, length in modality_batch:
            mask = mask | modality(offset, length)(b, h, q_idx, kv_idx)

        if exists(excluded_spans):
            for start, end in excluded_spans[b]:
                mask = mask & excluded(start, end)(b, h, q_idx, kv_idx)

        return mask

    return mask_mod

def row_end_attn_mask(
    attn_row_end: Int['b seq'],
    is_excluded: Bool['b seq'] | None = None
):
    def mask_mod(b, h, q_idx, kv_idx):
        mask = kv_idx < attn_row_end[b, q_idx]

        if exists(is_excluded):
            q_ex = is_excluded[b, q_idx]
            kv_ex = is_excluded[b, kv_idx]
            # excluded queries keep self-diagonal so softmax never sees an all-False row
            mask = (mask & ~(q_ex | kv_ex)) | (q_ex & (q_idx == kv_idx))

        return mask

    return mask_mod

def block_causal_attn_mask(
    clean_row_end: Int['b total'],
    noisy_block_id: Int['b total'],
    is_excluded: Bool['b total'] | None = None
):
    def mask_mod(b, h, q_idx, kv_idx):
        q_blk = noisy_block_id[b, q_idx]
        kv_blk = noisy_block_id[b, kv_idx]

        clean_attend = kv_idx < clean_row_end[b, q_idx]
        noisy_attend = (q_blk >= 0) & (q_blk == kv_blk)
        pad_self = (q_blk == BC_PAD_BLOCK) & (q_idx == kv_idx)

        mask = clean_attend | noisy_attend | pad_self

        if exists(is_excluded):
            q_ex = is_excluded[b, q_idx]
            kv_ex = is_excluded[b, kv_idx]
            # excluded queries keep self-diagonal so softmax never sees an all-False row
            mask = (mask & ~(q_ex | kv_ex)) | (q_ex & (q_idx == kv_idx))

        return mask

    return mask_mod

def softcap_score_mod(softcap):
    def inner(score, b, h, q_idx, kv_idx):
        score = score / softcap
        score = torch.tanh(score)
        score = score * softcap
        return score
    return inner

# converting a raw list of modality offsets and lengths to tensor

@typecheck
def modality_positions_to_tensor(
    modalities: RawModalityPositions,
    pad_value = 0,
    device = None
) -> Int['b m 2'] | Int['b m 3']:

    processed = []

    for modality in modalities:
        if len(modality) == 0:
            modality = torch.empty((0, 3), device = device, dtype = torch.long)
        else:
            modality = tensor(modality, device = device)
            modality = rearrange(modality, '... d -> (...) d')

        processed.append(modality)

    modalities = pad_sequence(processed, dim = -2, value = pad_value)

    if modalities.ndim == 2:
        modalities = modalities.reshape(*modalities.shape, 3)

    return modalities.long()

# sanitizing modalities tensor, making sure it is ordered

@typecheck
def order_modality_positions_by_seq_offset(
    modalities: Int['b m 3']
) -> tuple[Int['b m 3'], Int['b m']]:

    modality_type, offsets, lengths = modalities.unbind(dim = -1)

    no_modality_mask = lengths <= 0 # there may be uneven number of modalities per batch sample
    offsets_to_sort = offsets.masked_fill(no_modality_mask, 1e10)
    _, sorted_indices = offsets_to_sort.sort(dim = -1)

    # sort by ascending offset

    modalities = batched_index_select(modalities, sorted_indices)
    return modalities, sorted_indices

# deriving relative positions from modality positions
# ex. given a sequence of 10 with an image at offset 3 with length 4 - [t] [t] [t] [i] [i] [i] [i] [t] [t] [t]
# relative positions for rotary will be [0] [1] [2] [3] [3] [3] [3] [4] [5] [6]
# rationale is that each modality will need the same position so there is no distance when conducting bidirectional attention, but should still have a relative distance to other text tokens and modalities

def derive_rotary_positions_from_modality_positions(
    seq_len: int,
    modalities: Int['b m 3']
) -> Int['b n']:

    device = modalities.device

    _, offsets, lengths = modalities.unbind(dim = -1)
    seq = torch.arange(seq_len, device = device)

    is_extra_modality_token = (
        einx.greater('i, b m -> b m i', seq, offsets) &
        einx.less('j, b m -> b m j', seq, offsets + lengths)
    )

    is_any_extra = reduce(is_extra_modality_token, 'b m n -> b n', 'any')

    return seq - is_any_extra.cumsum(dim = -1)

# modality tokens are given as list of tensors, can be then be embedded into the modality tokens for attending alongside text tokens

# functions for managing modality token mask

@typecheck
def modality_positions_to_is_modality_mask(
    seq_len: int,
    modalities: Int['b m 3'],
    offset: Int['2'] | None = None,
    device = None,
    num_modalities = 1
) -> Bool['b t m n']:

    device = modalities.device

    if exists(offset):
        offset = pad_left_at_dim(offset, 1, dim = 0)
        modalities = modalities + offset.to(modalities)

    seq = torch.arange(seq_len, device = device)
    type_seq = torch.arange(num_modalities, device = device)

    modality_types = modalities[..., 0]

    left, right = modalities[..., 1:].cumsum(dim = -1).unbind(dim = -1)

    is_instance_for_type = einx.equal('b m, t -> b t m', modality_types, type_seq)

    is_modality_along_seq = (
        einx.greater_equal('i, b m -> b m i', seq, left) &
        einx.less('j, b m -> b m j', seq, right)
    )

    return einx.logical_and('b t m, b m n -> b t m n', is_instance_for_type, is_modality_along_seq)

@typecheck
def naive_attn_mask(
    seq_len: int,
    modalities: Int['b m 3'],
    device = None,
    excluded_spans: Int['b e 2'] | None = None
) -> Bool['b i j']:

    _, offsets, length = modalities.unbind(dim = -1)

    seq = torch.arange(seq_len, device = device)

    is_causal = einx.greater_equal('i, j -> i j', seq, seq)

    is_modality = (
        einx.greater_equal('i, b m -> b m i 1', seq, offsets) &
        einx.less('j, b m -> b m 1 j', seq, offsets + length)
    )

    mask = is_causal | is_modality.any(dim = 1)

    if exists(excluded_spans):
        starts, ends = excluded_spans.unbind(dim = -1)
        is_excluded = (
            einx.greater_equal('i, b m -> b m i', seq, starts) &
            einx.less('j, b m -> b m j', seq, ends)
        )
        is_excluded = is_excluded.any(dim = 1)
        eye = torch.eye(seq_len, device = device, dtype = torch.bool)
        ex_q, ex_k = rearrange(is_excluded, 'b i -> b i 1'), rearrange(is_excluded, 'b j -> b 1 j')
        mask = (mask & ~(ex_q | ex_k)) | (ex_q & eye)

    return mask

# unet encoder related function

def stack_same_shape_tensors_with_inverse(tensors: list[Tensor]):

    shape_tensors_dict = defaultdict(list)
    shape_batch_dict = defaultdict(int) # also store a shape -> num tensors dictionary to validate inverse function input
    inverse_index_list = []

    for tensor in tensors:
        shape = tuple(tensor.shape)
        batch_el = shape_batch_dict[shape]

        shape_tensors_dict[shape].append(tensor)
        shape_batch_dict[shape] += 1

        inverse_index_list.append((shape, batch_el))

    # stack all the tensors with same shapes to have a batch dimension

    shape_tensors_dict = {shape: torch.stack(same_shape_tensors) for shape, same_shape_tensors in shape_tensors_dict.items()}

    # inverse function

    def inverse(
        indexed_tensors: dict[tuple[int, ...], Tensor]
    ) -> list[Tensor]:

        out_shape_batch_dict = {shape: len(tensors) for shape, tensors in indexed_tensors.items()}

        assert out_shape_batch_dict == shape_batch_dict

        inversed = []

        for shape, batch_el in inverse_index_list:
            tensor = indexed_tensors[shape][batch_el]
            inversed.append(tensor)

        return inversed

    return shape_tensors_dict, inverse

def filter_with_inverse(cond, inp):

    indices = set()
    filtered = []

    for ind, el in enumerate(inp):
        if cond(el):
            indices.add(ind)
            filtered.append(el)

    def inverse(inverse_inp):
        assert len(inverse_inp) == len(filtered)

        output = []
        inverse_inp_index = 0

        for ind, el in enumerate(inp):
            if ind not in indices:
                output.append(el)
                continue

            inverse_inp_el = inverse_inp[inverse_inp_index]
            output.append(inverse_inp_el)
            inverse_inp_index += 1

        return output

    return filtered, inverse

def apply_fn_modality_type(
    fn: Callable,
    modalities: ModalitySample | list[ModalitySample],
    modality_type: ModalityKey = 0,
    return_untransformed = False,
    requires_batch_dim = True,
    standardize_bare_float = True
) -> ModalitySample | list[ModalitySample]:

    modalities, tree_spec = tree_flatten(modalities, is_leaf = lambda el: isinstance(el, tuple))

    # standardize bare float tensors to (0, tensor[, loss_weight]) when operating on legacy slot 0

    if standardize_bare_float:
        def to_standardized(m):
            if not isinstance(m, tuple) or not is_tensor(m[0]) or not m[0].is_floating_point():
                return (0, m) if (is_tensor(m) and m.is_floating_point()) else m

            return (0, m[0], m[1] if len(m) > 1 else None)

        modalities = [to_standardized(m) for m in modalities]

    # exact key match (int vs str vs bool never collide; text tuples start with an int tensor)

    modalities, inverse_filter = filter_with_inverse(
        lambda el: isinstance(el, tuple) and same_modality_key(el[0], modality_type),
        modalities
    )

    # keep the type and spec separate so both survive the transform

    type_and_specs = [(m[0], m[2] if len(m) > 2 else None) for m in modalities]
    modalities = [m[1] for m in modalities]

    # batch process

    if requires_batch_dim:
        stacked_modalities, inverse_stack = stack_same_shape_tensors_with_inverse(modalities)

        out = {shape: fn(batched_modalities) for shape, batched_modalities in stacked_modalities.items()}

        out = inverse_stack(out)
    else:
        out = [fn(m) for m in modalities]

    # add back the type

    if return_untransformed:
        out = [
            (modality_type, transformed_m, *((spec,) if exists(spec) else ()), prev_m)
            for (_, spec), transformed_m, prev_m in zip(type_and_specs, out, modalities)
        ]
    else:
        out = [
            (modality_type, transformed_m) if not exists(spec) else (modality_type, transformed_m, spec)
            for (_, spec), transformed_m in zip(type_and_specs, out)
        ]

    # replace transformed modalities and untree flatten

    out = inverse_filter(out)

    return tree_unflatten(out, tree_spec)

# modality processing strategies live in `modality_processing.py`, pickable via `Transfusion(..., modality_processing = ...)`

# sampling related functions

# min_p for text
# https://arxiv.org/abs/2407.01082

def min_p_filter(logits, min_p = 0.1):
    probs = logits.softmax(dim = -1)
    max_probs = probs.amax(dim = -1, keepdim = True)
    limit = min_p * max_probs
    return torch.where(probs < limit, float('-inf'), logits)

def sample_text_token(logits, temperature = 1.0, min_p = 0.1):
    if temperature == 0.:
        return logits.argmax(dim = -1, keepdim = True)

    logits = logits / temperature
    logits = min_p_filter(logits, min_p = min_p)

    probs = logits.softmax(dim = -1)
    return torch.multinomial(probs, 1)

def parse_forced_modality_at_start(force_modality_at_start):
    """ normalize `force_modality_at_start` to a (modality_type, shape) tuple """

    if isinstance(force_modality_at_start, tuple):
        return force_modality_at_start

    return force_modality_at_start, None

# unified modality configuration (discrete and continuous)

@dataclass
class Modality:
    # specify exactly one of `num_tokens` (discrete) or `dim_latent` (continuous flow matching)
    num_tokens: int | None = None
    dim_latent: int | None = None

    # shared
    encoder: Module | None = None
    decoder: Module | None = None
    default_shape: tuple[int, ...] | int | None = None
    num_dim: int | None = None
    to_shape_fn: Callable = default_to_modality_shape_fn

    # discrete
    temperature: float | None = None
    min_p: float | None = None
    loss_weight: float = 1.0

    # continuous
    channel_first: bool = False
    add_pos_emb: bool = False
    pos_emb_norm: bool = True
    pos_emb_init_scale: float | None = None
    pre_post_enc_dec: tuple[Module, Module] | None = None
    normalize_latent: bool | WelfordNormalizer = False
    time_dist: Distribution | Callable | None = None
    noise_dist: Distribution | Callable | None = None

    def __post_init__(self):
        assert exists(self.num_tokens) ^ exists(self.dim_latent), \
            'Modality must specify exactly one of `num_tokens` (discrete) or `dim_latent` (continuous)'

        if exists(self.num_tokens):
            assert self.num_tokens > 0, '`num_tokens` must be positive'

        if exists(self.dim_latent):
            assert self.dim_latent > 0, '`dim_latent` must be positive'

    @property
    def is_discrete(self) -> bool:
        return exists(self.num_tokens)

    @property
    def is_continuous(self) -> bool:
        return exists(self.dim_latent)

class DiscreteModalityInfo(NamedTuple):
    key: ModalityKey
    num_tokens: int
    token_offset: int
    sod_id: int
    eod_id: int
    encoder: Module | None
    decoder: Module | None
    default_shape: tuple[int, ...] | None
    num_dim: int | None
    to_shape_fn: Callable
    temperature: float | None
    min_p: float | None
    loss_weight: float

class DiscreteModalityRegistry(NamedTuple):
    keys: tuple[ModalityKey, ...]
    sod_ids: dict[ModalityKey, int]
    eod_ids: dict[ModalityKey, int]
    sod_id_to_key: dict[int, ModalityKey]
    encoders: ModuleList
    decoders: ModuleList
    info: dict[ModalityKey, DiscreteModalityInfo]
    num_special_ids: int
    vocab_start: int
    total_tokens: int

def legacy_continuous_to_modalities(
    *,
    dim: int,
    dim_latent,
    channel_first_latent,
    add_pos_emb,
    modality_encoder,
    modality_decoder,
    pre_post_transformer_enc_dec,
    modality_default_shape,
    modality_num_dim,
    to_modality_shape_fn,
    skip_default: bool
) -> list[tuple[ModalityKey, Modality]]:
    has_legacy = (
        any(exists(v) for v in (
            dim_latent, modality_encoder, modality_decoder,
            pre_post_transformer_enc_dec, modality_default_shape, modality_num_dim
        )) or
        channel_first_latent is not False or
        add_pos_emb is not False
    )

    if skip_default and not has_legacy:
        return []

    dim_latents = cast_tuple(default(dim_latent, dim))
    n = len(dim_latents)

    channel_firsts = cast_tuple(channel_first_latent, n)
    to_shape_fns = cast_tuple(to_modality_shape_fn, n)
    default_shapes = (
        (modality_default_shape,) * n
        if (not exists(modality_default_shape) or is_bearable(modality_default_shape, tuple[int, ...]))
        else modality_default_shape
    )
    num_dims = cast_tuple(default(modality_num_dim, tuple(len(s) if exists(s) else None for s in default_shapes)), n)
    add_pos_embs = cast_tuple(add_pos_emb, n)
    encoders = cast_tuple(modality_encoder, 1 if exists(modality_encoder) else n)
    decoders = cast_tuple(modality_decoder, 1 if exists(modality_decoder) else n)

    if is_bearable(pre_post_transformer_enc_dec, tuple[Module, Module]):
        pre_post_transformer_enc_dec = (pre_post_transformer_enc_dec,)
    pre_posts = cast_tuple(pre_post_transformer_enc_dec, n)

    assert all(len(t) == n for t in (
        channel_firsts, default_shapes, num_dims, add_pos_embs, encoders, decoders, pre_posts
    ))

    return [
        (i, Modality(
            dim_latent = dl,
            channel_first = cf,
            add_pos_emb = ape,
            encoder = enc,
            decoder = dec,
            pre_post_enc_dec = pp,
            default_shape = ds,
            num_dim = nd,
            to_shape_fn = tsf
        ))
        for i, (dl, cf, ape, enc, dec, pp, ds, nd, tsf) in enumerate(zip(
            dim_latents, channel_firsts, add_pos_embs, encoders, decoders, pre_posts, default_shapes, num_dims, to_shape_fns
        ))
    ]

def parse_modalities_config(
    modalities: dict[ModalityKey, dict | Modality] | list[dict | Modality] | tuple[dict | Modality, ...] | None
) -> tuple[list[tuple[ModalityKey, Modality]], list[tuple[ModalityKey, Modality]], list[ModalityKey]]:
    if not exists(modalities):
        return [], [], []

    items = modalities.items() if isinstance(modalities, dict) else enumerate(modalities)

    continuous: list[tuple[ModalityKey, Modality]] = []
    discrete: list[tuple[ModalityKey, Modality]] = []
    ordered_keys: list[ModalityKey] = []

    for key, cfg in items:
        assert (isinstance(key, str) and len(key) > 0) or (isinstance(key, int) and not isinstance(key, bool) and key >= 0), \
            f'modality key must be a non-empty str or non-negative int, received {key!r}'

        if isinstance(cfg, dict):
            cfg = Modality(**cfg)

        assert isinstance(cfg, Modality), f'modality {key!r} must be a Modality or dict, received {type(cfg).__name__}'

        ordered_keys.append(key)
        (discrete if cfg.is_discrete else continuous).append((key, cfg))

    return continuous, discrete, ordered_keys

def build_discrete_modalities(
    discrete_entries: list[tuple[ModalityKey, Modality]],
    *,
    special_offset: int
) -> DiscreteModalityRegistry:
    if not discrete_entries:
        return DiscreteModalityRegistry(
            keys = (),
            sod_ids = {},
            eod_ids = {},
            sod_id_to_key = {},
            encoders = ModuleList([]),
            decoders = ModuleList([]),
            info = {},
            num_special_ids = 0,
            vocab_start = special_offset,
            total_tokens = 0
        )

    keys = tuple(k for k, _ in discrete_entries)
    num_special_ids = len(keys) * 2

    sod_eod = torch.arange(num_special_ids) + special_offset
    sod_list, eod_list = rearrange(sod_eod, '(start_end m) -> start_end m', start_end = 2).tolist()

    sod_ids = dict(zip(keys, sod_list))
    eod_ids = dict(zip(keys, eod_list))
    sod_id_to_key = {sod_id: key for key, sod_id in sod_ids.items()}

    encoders = ModuleList([])
    decoders = ModuleList([])
    info: dict[ModalityKey, DiscreteModalityInfo] = {}

    vocab_start = special_offset + num_special_ids
    curr_offset = vocab_start

    for key, cfg in discrete_entries:
        default_shape = cast_tuple(cfg.default_shape) if exists(cfg.default_shape) else None
        d_num_dim = default(cfg.num_dim, len(default_shape) if exists(default_shape) else None)
        assert not exists(d_num_dim) or not exists(default_shape) or len(default_shape) == d_num_dim, \
            f'discrete modality {key!r} default_shape {default_shape} does not match num_dim {d_num_dim}'

        encoders.append(cfg.encoder)
        decoders.append(cfg.decoder)

        token_offset = curr_offset
        curr_offset += cfg.num_tokens

        info[key] = DiscreteModalityInfo(
            key = key,
            num_tokens = cfg.num_tokens,
            token_offset = token_offset,
            sod_id = sod_ids[key],
            eod_id = eod_ids[key],
            encoder = cfg.encoder,
            decoder = cfg.decoder,
            default_shape = default_shape,
            num_dim = d_num_dim,
            to_shape_fn = cfg.to_shape_fn,
            temperature = cfg.temperature,
            min_p = cfg.min_p,
            loss_weight = cfg.loss_weight
        )

    return DiscreteModalityRegistry(
        keys = keys,
        sod_ids = sod_ids,
        eod_ids = eod_ids,
        sod_id_to_key = sod_id_to_key,
        encoders = encoders,
        decoders = decoders,
        info = info,
        num_special_ids = num_special_ids,
        vocab_start = vocab_start,
        total_tokens = curr_offset - vocab_start
    )

def sample_discrete_token(
    logits: Tensor,
    dmod: DiscreteModalityInfo,
    *,
    allow_eod: bool,
    temperature = 1.0,
    min_p = 0.1
) -> Tensor:
    temp = default(dmod.temperature, temperature)
    mp = default(dmod.min_p, min_p)

    offset, num_tokens = dmod.token_offset, dmod.num_tokens
    payload_logits = logits[..., offset:(offset + num_tokens)]

    if not allow_eod:
        return sample_text_token(payload_logits, temp, mp) + offset

    eod_logit = logits[..., dmod.eod_id:(dmod.eod_id + 1)]
    combined_logits = cat((eod_logit, payload_logits), dim = -1)
    sampled = sample_text_token(combined_logits, temp, mp)

    return torch.where(sampled == 0, dmod.eod_id, sampled - 1 + offset)

def sample_ar_batch(
    model,
    states: list[_SamplingState],
    logits: Tensor,
    *,
    temperature: float,
    min_p: float
) -> tuple[Tensor, list[int]]:
    # fast path when every state in the batch is decoding text

    if model.num_discrete_modalities == 0 or all(s.phase == 'text' for s in states):
        masked = model.mask_non_discrete_logits(logits)
        sampled = sample_text_token(masked, temperature, min_p)
        return sampled, rearrange(sampled, 'b 1 -> b').tolist()

    # bucket text + each (causal discrete modality, allow_eod) so every group runs one batched kernel
    # and the entire batch pays only one D2H `.tolist()` sync per token

    device = logits.device
    text_idx: list[int] = []
    disc_buckets: dict[tuple[type, ModalityKey, bool], list[int]] = defaultdict(list)

    for i, s in enumerate(states):
        if s.phase == 'text':
            text_idx.append(i)
            continue

        allow_eod = not exists(s.discrete_target_len) and len(s.discrete_tokens) > 0
        disc_buckets[(type(s.curr_discrete_key), s.curr_discrete_key, allow_eod)].append(i)

    # fast path when every state shares one (discrete modality, allow_eod) bucket

    if not text_idx and len(disc_buckets) == 1:
        ((_, key, allow_eod),) = disc_buckets.keys()
        dmod = model.get_discrete_modality_info(key)
        sampled = sample_discrete_token(logits, dmod, allow_eod = allow_eod, temperature = temperature, min_p = min_p)
        return sampled, rearrange(sampled, 'b 1 -> b').tolist()

    sampled = torch.empty((len(states), 1), device = device, dtype = torch.long)

    if text_idx:
        idx_t = tensor(text_idx, device = device, dtype = torch.long)
        masked = model.mask_non_discrete_logits(logits.index_select(0, idx_t))
        sampled.index_copy_(0, idx_t, sample_text_token(masked, temperature, min_p))

    for (_, key, allow_eod), idxs in disc_buckets.items():
        dmod = model.get_discrete_modality_info(key)
        idx_t = tensor(idxs, device = device, dtype = torch.long)
        toks = sample_discrete_token(
            logits.index_select(0, idx_t),
            dmod,
            allow_eod = allow_eod,
            temperature = temperature,
            min_p = min_p
        )
        sampled.index_copy_(0, idx_t, toks)

    return sampled, rearrange(sampled, 'b 1 -> b').tolist()

def validate_discrete_tokens(
    tokens: Tensor,
    dmod: DiscreteModalityInfo,
    *,
    check_ndim: bool = True,
    has_batch_dim: bool = False
) -> Tensor:
    assert is_int_tensor(tokens), f'discrete modality {dmod.key!r} expects integer token ids (torch.int / torch.long), received {tokens.dtype}'

    data_ndim = tokens.ndim - (1 if has_batch_dim else 0)
    assert not check_ndim or not exists(dmod.num_dim) or data_ndim == dmod.num_dim, f'discrete modality {dmod.key!r} expected {dmod.num_dim} dims, received {data_ndim} ({tuple(tokens.shape)})'

    if tokens.numel() == 0:
        return tokens

    min_id, max_id = tokens.amin().item(), tokens.amax().item()
    assert min_id >= 0 and max_id < dmod.num_tokens, f'discrete modality {dmod.key!r} token ids must be in [0, {dmod.num_tokens}), received [{min_id}, {max_id}]'

    return tokens

def needs_discrete_meta(dmod: DiscreteModalityInfo, tokens: Tensor) -> bool:
    return (tokens.ndim > 1) or exists(dmod.default_shape) or exists(dmod.num_dim)

def get_cached_discrete_frame(model, dmod: DiscreteModalityInfo, shape_str: str | None) -> tuple[Tensor, Tensor]:
    cache = get_lru_cache(model, '_discrete_frame_cache', max_size = 256)
    key = (type(dmod.key), dmod.key, shape_str)
    cached = cache.get(key)
    if exists(cached):
        return cached

    with cached_tensor_context():
        sod = tensor([dmod.sod_id], dtype = torch.long)
        eod = tensor([dmod.eod_id], dtype = torch.long)
        prefix = cat((tensor([model.meta_id], dtype = torch.long), model.char_tokenizer(shape_str), sod)) if exists(shape_str) else sod

    frame = (prefix, eod)
    cache.put(key, frame)
    return frame

def frame_discrete_tokens(
    model,
    tokens: Tensor,
    dmod: DiscreteModalityInfo,
    *,
    frame: bool = True
) -> tuple[Tensor, int, int]:
    # keep framing and validation on cpu so batched H2D stays coalesced with zero per-item gpu syncs

    tokens_cpu = validate_discrete_tokens(tokens.cpu(), dmod, check_ndim = frame)
    shifted = rearrange(tokens_cpu, '... -> (...)').long() + dmod.token_offset

    if not frame:
        return shifted, 0, 0

    shape_str = join([*map(str, tokens_cpu.shape)], ',') if needs_discrete_meta(dmod, tokens_cpu) else None
    prefix, suffix = get_cached_discrete_frame(model, dmod, shape_str)

    return cat((prefix, shifted, suffix)), prefix.numel(), 1

def encode_discrete_batch(model, modalities: list[ModalitySample]) -> list[ModalitySample]:
    dmods_with_enc = [dmod for dmod in model.get_all_discrete_modality_info() if exists(dmod.encoder)]
    if not dmods_with_enc:
        return modalities

    enc_keys = {dmod.key for dmod in dmods_with_enc}
    has_encoded_item = any(
        isinstance(item, tuple) and is_modality_key(item[0]) and item[0] in enc_keys
        for sample in modalities
        for item in sample
    )

    if not has_encoded_item:
        return modalities

    device = model.device
    encoded = modalities

    # batch encode raw tensors through registered discrete encoders (one H2D / D2H per shape group)

    for dmod in dmods_with_enc:
        with torch.no_grad():
            dmod.encoder.eval()
            encoded = apply_fn_modality_type(
                lambda x, enc = dmod.encoder: enc(x.to(device)).detach().cpu(),
                encoded,
                modality_type = dmod.key,
                requires_batch_dim = model.modality_encoder_decoder_requires_batch_dim,
                standardize_bare_float = False
            )

    return encoded

def lower_discrete_item(
    model,
    tokens: Tensor,
    dmod: DiscreteModalityInfo,
    loss_weight,
    *,
    frame: bool
):
    weight, not_attended = normalize_item_spec(loss_weight)
    framed, prefix_len, suffix_len = frame_discrete_tokens(model, tokens, dmod, frame = frame)

    if not_attended:
        return (framed, False)

    if not is_tensor(weight):
        eff_weight = weight * dmod.loss_weight
        return (framed, eff_weight) if eff_weight != 1.0 else framed

    payload_len = tokens.numel()
    assert weight.numel() == payload_len, \
        f'per-token loss weights must match discrete modality {dmod.key!r} tokens ({payload_len}), received {weight.numel()}'

    w = rearrange(weight.to(device = 'cpu', dtype = torch.float), '... -> (...)') * dmod.loss_weight

    if prefix_len > 0 or suffix_len > 0:
        w = cat((torch.ones(prefix_len), w, torch.ones(suffix_len)))

    return (framed, w)

def lower_modalities(
    model,
    modalities: list[ModalitySample],
    *,
    run_encoders: bool = True,
    frame: bool = True
) -> list[ModalitySample]:
    if model._is_legacy_modality_keys or not isinstance(modalities, list):
        return modalities

    encoded = encode_discrete_batch(model, modalities) if run_encoders else modalities

    # translate external modality keys:
    #   - continuous: remap external key -> internal continuous slot (0 .. num_modalities - 1)
    #   - discrete: shift into disjoint token ranges and frame with [maybe meta + shape] [sod] ... [eod]

    lowered = []

    for sample in encoded:
        new_sample = []

        for item in sample:
            kind, tensor_val, target, loss_weight = model.parse_item(item)

            if kind == 'text':
                new_sample.append(item)
                continue

            if kind == 'continuous':
                new_sample.append((target, tensor_val, loss_weight) if exists(loss_weight) else (target, tensor_val))
                continue

            dmod = model.get_discrete_modality_info(target)
            new_sample.append(lower_discrete_item(model, tensor_val, dmod, loss_weight, frame = frame))

        lowered.append(new_sample)

    return lowered

def get_discrete_modality_shape_from_seq(
    model,
    seq: Tensor,
    key: ModalityKey,
    forced_modality_id: ModalityKey | None = None,
    forced_modality_shape: tuple[int, ...] | None = None
) -> tuple[int, ...] | None:
    dmod = model.get_discrete_modality_info(key)

    is_forced = exists(forced_modality_id) and same_modality_key(forced_modality_id, key)
    shape = forced_modality_shape if (is_forced and exists(forced_modality_shape)) else None

    maybe_meta_tensor = get_tokens_since_rightmost_id(seq, model.meta_id)

    if not exists(shape) and maybe_meta_tensor.numel() > 1:
        meta_str = model.decode_chars(maybe_meta_tensor[:-1])
        parsed_shape = parse_modality_shape(meta_str, dmod.to_shape_fn)

        if exists(parsed_shape) and (not exists(dmod.num_dim) or len(parsed_shape) == dmod.num_dim):
            shape = parsed_shape

    shape = default(shape, dmod.default_shape)

    if exists(dmod.num_dim) and dmod.num_dim > 1:
        assert exists(shape), f'language model did not produce a proper shape for discrete modality {key!r} - please set `default_shape`'
        assert len(shape) == dmod.num_dim, f'expected discrete modality {key!r} to have {dmod.num_dim} dimensions, got {shape}'

    return shape

def get_discrete_modality_transition(
    model,
    seq: Tensor,
    forced_modality_id: ModalityKey | None = None,
    forced_modality_shape: tuple[int, ...] | None = None,
    last_token_id: int | None = None
) -> tuple[ModalityKey, tuple[int, ...] | None] | None:
    if model.num_discrete_modalities == 0 or seq.numel() == 0:
        return None

    sampled_token_id = last_token_id if exists(last_token_id) else seq[-1].item()

    if sampled_token_id not in model.sod_id_to_key:
        return None

    key = model.sod_id_to_key[sampled_token_id]
    shape = get_discrete_modality_shape_from_seq(model, seq, key, forced_modality_id, forced_modality_shape)
    return key, shape

def decode_discrete_one(
    model,
    modality_sample: ModalitySample,
    curr_discrete_key: ModalityKey,
    discrete_shape: tuple[int, ...] | None,
    *,
    num_past_modalities: int,
    curr_length: int,
    max_length: int,
    text_temperature: float,
    text_min_p: float,
    pbar = None
) -> int:
    device = model.device
    dmod = model.get_discrete_modality_info(curr_discrete_key)
    past_times = ones_times(1, num_past_modalities, device)

    tokens = []
    target_len = math.prod(discrete_shape) if exists(discrete_shape) else None

    while True:
        forward_input = (
            [[*modality_sample, (dmod.key, tensor(tokens, device = device, dtype = torch.long))]]
            if tokens else
            [modality_sample]
        )

        embed, _ = model.forward(
            forward_input,
            times = past_times,
            return_loss = False,
            return_embed = True,
            decode_length = 1,
            decoding_text_or_modality = 'text'
        )

        logits = model.to_text_logits(embed)[0, -1]
        allow_eod = not exists(target_len) and len(tokens) > 0

        sampled = sample_discrete_token(
            logits,
            dmod,
            allow_eod = allow_eod,
            temperature = text_temperature,
            min_p = text_min_p
        )

        if exists(pbar):
            pbar.update(1)
        curr_length += 1

        token_id = sampled.item()
        if token_id == dmod.eod_id:
            break

        tokens.append(token_id - dmod.token_offset)

        if exists(target_len) and len(tokens) >= target_len:
            break

        if not exists(target_len) and curr_length > max_length:
            break

    out = tensor(tokens, device = device, dtype = torch.long)
    sampled_discrete = out.reshape(*discrete_shape) if exists(discrete_shape) else out

    modality_sample.append((curr_discrete_key, sampled_discrete))
    modality_sample.append(tensor([dmod.eod_id], device = device, dtype = torch.long))
    return curr_length

# random fourier embedding

class RandomFourierEmbed(Module):
    def __init__(self, dim):
        super().__init__()
        assert divisible_by(dim, 2)
        self.dim = dim
        self.register_buffer('weights', torch.randn(dim // 2))

    @typecheck
    def forward(
        self,
        times: Float['b n'] | Float['b']
    ) -> Float['b n {self.dim+1}']:

        if times.ndim == 1:
            times = rearrange(times, 'b -> b 1')

        freqs = einx.multiply('... i, j -> ... i j', times, self.weights) * 2 * torch.pi
        fourier_embed, _ = pack((times, freqs.sin(), freqs.cos()), 'b n *')
        return fourier_embed

# adaptive layernorm and ada-ln zero rolled into one wrapper
# from DiT paper and sota for time conditioning for now

class AdaptiveWrapper(Module):
    @beartype
    def __init__(
        self,
        fn: Module,
        dim,
        dim_cond,
        ada_ln_zero_init_bias = -2
    ):
        super().__init__()
        self.fn = fn
        self.dim = dim
        self.dim_cond = dim_cond

        self.layernorm = nn.LayerNorm(dim, elementwise_affine = False)

        # text will be subjected to normal layernorm bias
        # and for output will use layerscale

        self.layernorm_gamma = nn.Parameter(torch.zeros(dim))
        self.layerscale = nn.Parameter(torch.zeros(dim))

        # modalities will get the adaptive layernorm + ada-ln zero

        self.to_film = Linear(dim_cond, dim * 2)
        self.to_ada_ln_zero = Linear(dim_cond, dim)

        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_ada_ln_zero.weight)
        nn.init.constant_(self.to_ada_ln_zero.bias, ada_ln_zero_init_bias)

    @typecheck
    def forward_text(
        self,
        x: Float['b n {self.dim}'],
        **kwargs
    ):
        x = self.layernorm(x)

        x = x * (self.layernorm_gamma + 1.)

        out = self.fn(x, **kwargs)

        (out, *rest), tree_spec = tree_flatten(out)

        out = out * (self.layerscale + 1.)

        out = tree_unflatten((out, *rest), tree_spec)

        return out

    @typecheck
    def forward_modality(
        self,
        x: Float['b n {self.dim}'],
        cond: Float['... {self.dim_cond}'],
        **kwargs
    ):
        x = self.layernorm(x)

        gamma, beta = self.to_film(cond).chunk(2, dim = -1)

        modality_tokens = x * (gamma + 1.) + beta

        # attention or feedforwards

        out = self.fn(modality_tokens, **kwargs)

        (out, *rest), tree_spec = tree_flatten(out)

        # take care of conditioning output separately for text vs modality

        modalities_out = out * self.to_ada_ln_zero(cond).sigmoid()

        # take care of function returning cache or value residual

        modalities_out = tree_unflatten((modalities_out, *rest), tree_spec)

        return modalities_out

    @typecheck
    def forward(
        self,
        x: Float['b n {self.dim}'],
        cond: Float['... {self.dim_cond}'] | None = None,
        is_any_modality: bool | Bool['b n'] | None = None,
        modality_only = False,
        **kwargs
    ):
        if exists(cond) and cond.ndim == 2:
            cond = rearrange(cond, 'b d -> b 1 d')

        if modality_only:
            return self.forward_modality(x, cond = cond, **kwargs)

        assert not (exists(cond) ^ exists(is_any_modality))

        has_modality = exists(is_any_modality)

        if not has_modality:
            return self.forward_text(x, **kwargs)

        if isinstance(is_any_modality, bool):
            is_any_modality = torch.full((x.shape[:-1]), is_any_modality, device = x.device, dtype = torch.bool)

        is_any_modality = rearrange(is_any_modality, '... -> ... 1')

        x = self.layernorm(x)

        gamma, beta = self.to_film(cond).chunk(2, dim = -1)

        text_tokens = x * (self.layernorm_gamma + 1.)

        modality_tokens = x * (gamma + 1.) + beta

        x = torch.where(is_any_modality, modality_tokens, text_tokens)

        # attention or feedforwards

        out = self.fn(x, **kwargs)

        (out, *rest), tree_spec = tree_flatten(out)

        # take care of conditioning output separately for text vs modality

        text_out = out * (self.layerscale + 1.)

        modalities_out = out * self.to_ada_ln_zero(cond).sigmoid()

        conditioned_out = torch.where(is_any_modality, modalities_out, text_out)

        # take care of function returning cache or value residual

        conditioned_out = tree_unflatten((conditioned_out, *rest), tree_spec)

        return conditioned_out

# attention

class RMSNorm(Module):
    def __init__(self, dim, init_scale = 1.):
        super().__init__()
        self.dim = dim
        self.init_scale = init_scale
        self.gamma = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return F.rms_norm(x, (self.dim,), self.gamma + self.init_scale) # use unit offset from Ohad Rubin

# attention residual

class AttentionResidual(Module):
    def __init__(
        self,
        dim
    ):
        super().__init__()

        self.scale = dim ** -0.5
        self.norm_keys = RMSNorm(dim)

        self.pseudo_queries = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.pseudo_queries, std = 0.02)

    def forward(
        self,
        hiddens
    ):
        if isinstance(hiddens, list):
            hiddens = stack(hiddens)

        # cross attention

        values = hiddens
        keys = self.norm_keys(values)

        # sim[l, b, n] = sum_d pseudo_queries[d] * keys[l, b, n, d]
        # `torch.mv` instead of einsum - the ellipsis einsum path has been observed to
        # read garbage for these shapes, producing nan

        keys, unpack_keys = pack_with_inverse(keys, '* d')

        sim = torch.mv(keys, self.pseudo_queries)
        sim = unpack_keys(rearrange(sim, 'n -> n 1'))
        sim = rearrange(sim, 'l b n 1 -> l b n') * self.scale

        # attention and aggregate

        attn = sim.softmax(dim = 0)

        return einsum(attn, values, 'l b n, l b n d -> b n d')

class GEGLU(Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return F.gelu(gates) * x

class FeedForward(Module):
    def __init__(
        self,
        dim,
        expansion_factor = 4.,
        dropout = 0.
    ):
        super().__init__()
        dim_inner = int(dim * expansion_factor * 2 / 3)
        self.net = nn.Sequential(
            Linear(dim, dim_inner * 2),
            GEGLU(),
            nn.Dropout(dropout),
            Linear(dim_inner, dim)
        )

    def forward(self, x):
        return self.net(x)

class Attention(Module):
    def __init__(
        self,
        dim,
        dim_head = 64,
        heads = 8,
        dropout = 0.,
        softcap_value = 50.,
        use_flex_attn = False,
        gate_values = True,
        laser = False,
        laser_softclamp_value = 15.,
        learned_value_residual_mix = False,
        qk_rmsnorm = True
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        dim_inner = dim_head * heads

        assert not (use_flex_attn and not exists(flex_attention)), 'flex attention is only available on torch 2.5.0 (nightly) onwards'
        self.use_flex_attn = use_flex_attn

        self.to_qk = nn.Sequential(
            Linear(dim, dim_inner * 2, bias = False),
            Rearrange('b n (qk h d) -> qk b h n d', qk = 2, h = heads)
        )

        # qk rmsnorm keeps the attention logits bounded regardless of the magnitude of the
        # inputs (text tokens, noised modalities, previously decoded modalities all share
        # one sequence), preventing attention from blowing up into nan during sampling

        self.qk_rmsnorm = qk_rmsnorm
        self.q_norm = RMSNorm(dim_head)
        self.k_norm = RMSNorm(dim_head)

        self.to_v = nn.Sequential(
            Linear(dim, dim_inner, bias = False),
            Rearrange('b n (h d) -> b h n d', h = heads)
        )

        self.to_learned_value_residual = nn.Sequential(
            nn.Linear(dim, heads),
            nn.Sigmoid(),
            Rearrange('b n h -> b h n 1') # add head dimension
        ) if learned_value_residual_mix else always(0.5)

        self.to_gates = nn.Sequential(
            nn.Linear(dim, heads, bias = False),
            Rearrange('b n h -> b h n 1', h = heads)
        ) if gate_values else None

        self.softcap_value = softcap_value

        self.laser = laser
        self.laser_softclamp_value = laser_softclamp_value

        self.dropout = nn.Dropout(dropout)

        self.to_out = nn.Sequential(
            Rearrange('b h n d -> b n (h d)'),
            Linear(dim_inner, dim, bias = False)
        )

    def forward(
        self,
        x,
        attn_mask: Tensor | None = None, # for manual masking
        rotary_emb: Tensor | None = None,
        cache: Tensor | None = None,
        causal = False,
        block_mask = None, # only passed in for flex attention
        return_kv_cache = False,
        return_values = False,
        value_residual: Tensor | None = None
    ):
        device, input_is_cuda, is_decoding_with_cache = x.device, x.is_cuda, exists(cache)

        should_use_flex_attn = self.use_flex_attn and input_is_cuda

        # handle maybe mask
        # if receiving kv cache, assume decoding and turn off all masking
        # (an explicit `attn_mask` is still honored - `sample_many` excludes the padded kv cache entries of other samples this way)

        if is_decoding_with_cache and not exists(attn_mask):
            block_mask = attn_mask = None

        assert not (exists(block_mask) and exists(attn_mask))
        assert not (not self.use_flex_attn and exists(block_mask)), 'you cannot pass in the `block_mask` if `use_flex_attn` was not set to be `True`'

        # project to queries, keys, values

        q, k, v = (*self.to_qk(x), self.to_v(x))

        # qk rmsnorm - normalize queries and keys separately so attention logits stay bounded

        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # value residual

        orig_v = v

        if exists(value_residual):
            mix = self.to_learned_value_residual(x)
            v = v * mix + value_residual * (1. - mix)

        # rotary embeddings

        if exists(rotary_emb):
            q, k = tuple(apply_rotary_emb(rotary_emb, t, freqs_seq_dim = -2) for t in (q, k))

        # handle cache being passed in

        if exists(cache):
            cached_k, cached_v = cache
            k = cat((cached_k, k), dim = -2)
            v = cat((cached_v, v), dim = -2)

        # maybe kv cache

        if return_kv_cache:
            kv_cache = stack((k, v))

        # laser attention

        if self.laser:
            v = softclamp(v, self.laser_softclamp_value)
            v = v.exp()

        has_softcap = exists(self.softcap_value) and self.softcap_value > 0.

        if exists(attn_mask) and attn_mask.ndim == 3:
            attn_mask = rearrange(attn_mask, 'b i j -> b 1 i j')

        # whether to use flex attention, fused sdpa, or softcapped attention

        if should_use_flex_attn:
            assert not causal, 'causal mask should be constructed in transformer'

            flex_attn_kwargs = dict(block_mask = block_mask)

            if has_softcap:
                flex_attn_kwargs.update(score_mod = softcap_score_mod(self.softcap_value))

            out = flex_attention(q, k, v, **flex_attn_kwargs)

        elif not has_softcap and not self.laser:
            i, j = size(q, '... [i] d'), size(k, '... [j] d')
            is_causal = causal and not exists(attn_mask) and i == j

            if causal and not is_causal and i > 1:
                causal_mask = torch.ones((i, j), dtype = torch.bool, device = device).tril_(j - i)
                attn_mask = (attn_mask & causal_mask) if exists(attn_mask) else causal_mask

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask = attn_mask,
                dropout_p = self.dropout.p if self.training else 0.,
                is_causal = is_causal
            )

        else:
            q = q * self.scale
            sim = einsum(q, k, 'b h i d, b h j d -> b h i j')

            if has_softcap:
                sim = softclamp(sim, self.softcap_value)

            mask_value = max_neg_value(sim)

            if causal:
                i, j = shape(sim, '... [i j]')
                if i > 1:
                    causal_mask = torch.ones((i, j), dtype = torch.bool, device = device).triu_(j - i + 1)
                    sim = sim.masked_fill(causal_mask, mask_value)

            if exists(attn_mask):
                sim = torch.where(attn_mask, sim, mask_value)

            attn = sim.softmax(dim = -1)

            attn = self.dropout(attn)

            out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        # laser attention

        if self.laser:
            out = log(out)

        # maybe gate values

        if exists(self.to_gates):
            out = out * self.to_gates(x).sigmoid()

        # combine heads and out

        out = self.to_out(out)

        if return_values:
            out = (out, orig_v)

        if not return_kv_cache:
            return out

        return out, kv_cache

class Transformer(Module):
    @beartype
    def __init__(
        self,
        dim,
        *,
        depth,
        dim_head = 64,
        heads = 8,
        dropout = 0.,
        ff_expansion_factor = 4,
        attn_kwargs: dict = dict(),
        ff_kwargs: dict = dict(),
        attn_laser = False,
        unet_skips = True,
        use_flex_attn = False,
        qk_rmsnorm = True,
        use_value_residual = False
    ):
        super().__init__()

        self.use_flex_attn = use_flex_attn
        self.use_value_residual = use_value_residual

        self.dim = dim
        self.depth = depth
        self.dim_head = dim_head

        self.to_time_cond = nn.Sequential(
            RandomFourierEmbed(dim),
            Linear(dim + 1, dim * 4),
            nn.SiLU()
        )

        # layers

        layers = ModuleList([])

        for ind in range(depth):
            is_first = ind == 0

            is_latter_half = ind >= (depth / 2)

            skip_proj = Linear(dim * 2, dim, bias = False) if is_latter_half and unet_skips else None

            attn = Attention(dim = dim, dim_head = dim_head, heads = heads, dropout = dropout, use_flex_attn = use_flex_attn, learned_value_residual_mix = not is_first and use_value_residual, laser = attn_laser, qk_rmsnorm = qk_rmsnorm, **attn_kwargs)

            ff = FeedForward(dim = dim, expansion_factor = ff_expansion_factor, **ff_kwargs)

            attn = AdaptiveWrapper(attn, dim = dim, dim_cond = dim * 4)
            ff = AdaptiveWrapper(ff, dim = dim, dim_cond = dim * 4)

            attn_res = AttentionResidual(dim = dim)

            layers.append(ModuleList([skip_proj, attn, ff, attn_res]))

        self.layers = layers
        self.norm = RMSNorm(dim)

    @typecheck
    def forward(
        self,
        x,
        times: Scalar | Float['b'] | Float['b n'] | None = None,
        attn_mask: Bool['b i j'] | None = None,
        block_mask = None,
        modality_positions: RawModalityPositions | Int['b m 3'] | None = None,
        excluded_spans: Int['b e 2'] | None = None,
        is_any_modality: bool | Bool['b n'] | None = None,
        rotary_emb: Tensor | None = None,
        cache: Tensor | None = None,
        decode_length: int | None = None,
        modality_only = False,
        causal_mask = False,
        return_hiddens = False,
        return_kv_cache = False,
        stop_at_layer: int | None = None
    ):
        batch, seq_len = shape(x, '[b n] d')
        device, input_is_cuda = x.device, x.is_cuda

        is_decoding_with_cache = exists(cache)
        needs_masking = not is_decoding_with_cache

        should_use_flex_attn = input_is_cuda and needs_masking and self.use_flex_attn

        assert not (exists(attn_mask) and exists(modality_positions))
        assert not (exists(block_mask) and exists(modality_positions))

        # handle time

        cond = None

        if exists(times):
            if times.ndim == 0:
                times = rearrange(times, ' -> 1 1')

            cond = self.to_time_cond(times)

        # create the specialized mask needed for autoregressive text + bidirectional flow attention

        attn_mask_kwargs = dict()

        if needs_masking:
            if causal_mask:
                if should_use_flex_attn:
                    block_mask = create_block_mask(causal, B = None, H = None, Q_LEN = seq_len, KV_LEN = seq_len, _compile = True, device = device)
                    attn_mask_kwargs.update(block_mask = block_mask)
                else:
                    attn_mask_kwargs.update(causal = True)

            if exists(modality_positions):
                assert not causal_mask

                if should_use_flex_attn:
                    transfusion_mask_fn = transfusion_attn_mask(modality_positions, excluded_spans = excluded_spans)
                    block_mask = create_block_mask(transfusion_mask_fn, B = batch, H = None, Q_LEN = seq_len, KV_LEN = seq_len, _compile = True, device = device)
                    attn_mask_kwargs.update(block_mask = block_mask)
                else:
                    attn_mask = naive_attn_mask(seq_len, modality_positions, excluded_spans = excluded_spans, device = device)
                    attn_mask_kwargs.update(attn_mask = attn_mask)

        # explicit mask is honored even when decoding with a cache - `sample_many` excludes the padded kv cache entries of other samples this way

        if exists(attn_mask):
            attn_mask_kwargs.update(attn_mask = attn_mask)

        if exists(block_mask):
            attn_mask_kwargs.update(block_mask = block_mask)

        if not exists(is_any_modality) and exists(modality_positions):
            num_modalities = modality_positions[..., 0].amax().item() + 1
            is_any_modality = modality_positions_to_is_modality_mask(seq_len, modality_positions, num_modalities = num_modalities).any(dim = 1)
            is_any_modality = reduce(is_any_modality, 'b t n -> b n', 'any')

        # handle kv caching

        if is_decoding_with_cache:
            assert exists(decode_length)

            x = x[..., -decode_length:, :]

            if exists(cond):
                cond = cond[..., -decode_length:, :]

            if is_tensor(is_any_modality):
                is_any_modality = is_any_modality[..., -decode_length:]

        # adaptive layernorm kwargs, which handles text and modality tokens differently

        adaptive_kwargs = dict(
            cond = cond,
            modality_only = modality_only,
            is_any_modality = is_any_modality
        )

        # handle cache

        cache = default(cache, (None,))
        iter_cache = iter(cache)

        # transformer layers as usual, using mask from above

        skips = []
        value_residual = None

        new_cache = [] if return_kv_cache else None
        hiddens = [x]

        depth = len(self.layers)

        if exists(stop_at_layer) and stop_at_layer < 0:
            stop_at_layer += depth

        early_stop = exists(stop_at_layer) and 0 <= stop_at_layer < (depth - 1)

        for ind, (skip_proj, attn, ff, attn_res) in enumerate(self.layers):
            layer = ind + 1

            # skip connection

            is_first_half = layer <= (depth // 2)
            is_later_half = not is_first_half

            if is_first_half:
                skips.append(x)

            if is_later_half and exists(skip_proj):
                skip = skips.pop()

                residual = x
                x = cat((x, skip), dim = -1)
                x = skip_proj(x) + residual

            # attention and feedforward

            need_values = self.use_value_residual and ind == 0

            attn_out = attn(
                x,
                rotary_emb = rotary_emb,
                cache = next(iter_cache, None),
                return_kv_cache = return_kv_cache,
                return_values = need_values,
                value_residual = value_residual,
                **attn_mask_kwargs,
                **adaptive_kwargs
            )

            if return_kv_cache:
                attn_out, kv_cache = attn_out
                new_cache.append(kv_cache)

            if need_values:
                attn_out, value_residual = attn_out

            x = attn_out + x

            ff_out = ff(x, **adaptive_kwargs)

            x = ff_out + x

            hiddens.append(x)

            if early_stop and ind == stop_at_layer:
                break

            x = attn_res(hiddens)

        if not early_stop:
            assert len(skips) == 0
            x = self.norm(x)
            hiddens[-1] = x

        out = x

        if return_hiddens:
            hiddens = hiddens[1:]

        return pack_optional(
            out,
            (return_hiddens, hiddens),
            (return_kv_cache, stack(new_cache) if return_kv_cache else None)
        )

# classes

@dataclass
class PrefilledContext:
    """ reusable kv-cached prompt prefix returned by `Transfusion.prefill`, for fast physical prompting & closed-loop rollouts """

    sample: ModalitySample                 # prepared prompt parts ([sos] + encoded & framed prompt items)
    cache: Tensor                          # kv cache: (layers, 2, 1, heads, seq_len, dim_head)
    tokens_seen: int                       # rotary position of the next token after the prefix
    seq_len: int                           # exact kv cache sequence length
    num_past_modalities: int               # number of continuous modalities in the prefix
    last_logits: Tensor                    # text logits at the final token of the prefix: (1, vocab_size)
    uncond_cache: Tensor | None = None     # optional unconditional CFG kv cache of the same prefix
    context_time: float = 1.               # time conditioning applied to continuous modalities in the prefix

    @property
    def num_bytes(self) -> int:
        total = self.cache.numel() * self.cache.element_size()
        if exists(self.uncond_cache):
            total += self.uncond_cache.numel() * self.uncond_cache.element_size()
        return total

    def to(self, device) -> PrefilledContext:
        return PrefilledContext(
            sample = tree_map_tensor_to_device(self.sample, device),
            cache = self.cache.to(device),
            tokens_seen = self.tokens_seen,
            seq_len = self.seq_len,
            num_past_modalities = self.num_past_modalities,
            last_logits = self.last_logits.to(device),
            uncond_cache = self.uncond_cache.to(device) if exists(self.uncond_cache) else None,
            context_time = self.context_time
        )


@dataclass
class _SamplingState:
    # per-sample state for `sample_many` - each sample walks the same state machine as `sample_one`

    sample: ModalitySample # parts assembled so far - text tensors and (modality_type, modality) tuples
    curr_seq: Tensor # the text tensor currently being built (the last part of `sample`)
    last_token: Tensor | None # last sampled text token, embedded on the next text decoding step

    phase: str = 'text' # 'text', 'modality', 'discrete', or 'done'
    cache: Tensor | None = None # kv cache of everything decoded so far
    uncond_cache: Tensor | None = None # optional prefilled unconditional kv cache for CFG
    tokens_seen: int = 0 # rotary position of the next token to decode - +1 per text token, +1 per modality instance
    num_past_modalities: int = 0 # number of previously decoded modalities, for the unconditional time conditioning
    curr_modality_id: int | None = None # modality type currently being decoded
    modality_shape: tuple[int, ...] | None = None # shape of the modality currently being decoded
    modality_length: int | None = None # number of latent tokens of the modality currently being decoded
    dim_latent: int | None = None # latent dimension of the modality currently being decoded
    curr_discrete_key: ModalityKey | None = None # discrete modality key currently being decoded
    discrete_tokens: list[int] | None = None # unshifted discrete tokens collected so far
    discrete_shape: tuple[int, ...] | None = None # target shape for shaped discrete modality decoding
    discrete_target_len: int | None = None # target token count when shaped
    needs_finalize_discrete: bool = False # whether final discrete token must be committed before [eod]
    num_tokens: int = 0 # total decoded tokens, for the max length budget
    needs_commit_last_token: bool = False # whether a newly sampled [som] still needs to be appended to the kv cache


class Transfusion(Module):
    @beartype
    def __init__(
        self,
        *,
        num_text_tokens,
        transformer: dict | Transformer,
        model_output_clean = False, # https://arxiv.org/abs/2511.13720
        dim_latent: int | tuple[int, ...] | None = None,
        channel_first_latent: bool | tuple[bool, ...] = False,
        add_pos_emb: bool | tuple[bool, ...] = False,
        modality_encoder: Module | tuple[Module, ...] | None = None,
        modality_decoder: Module | tuple[Module, ...] | None = None,
        pre_post_transformer_enc_dec: tuple[Module, Module] | tuple[tuple[Module, Module], ...] | None = None,
        modality_default_shape: tuple[int, ...] | tuple[tuple[int, ...], ...] | None = None,
        fallback_to_default_shape_if_invalid = False,
        modality_num_dim: int | tuple[int, ...] | None = None,
        to_modality_shape_fn: Callable | tuple[Callable, ...] = default_to_modality_shape_fn,
        modalities: dict[ModalityKey, dict | Modality] | list[dict | Modality] | tuple[dict | Modality, ...] | None = None,
        ignore_index = -1,
        flow_loss_weight = 1.,
        text_loss_weight = 1.,
        velocity_consistency_loss_weight = 0.1,
        reconstruction_loss_weight = 0.,
        modality_encoder_decoder_requires_batch_dim = True, # whether the modality encoder / decoder requires batch dimension, will auto assume it is needed
        odeint_kwargs: dict = dict(
            atol = 1e-5,
            rtol = 1e-5,
            method = 'midpoint'
        ),
        eps = 1e-2,
        prob_uncond = 0.1,
        modality_processing: str = DEFAULT_PROCESSING_STRATEGY, # which strategy to use for processing a batch of interspersed text + modalities, see `PROCESSING_STRATEGIES` in `modality_processing.py`
        block_causal: bool = True, # dual-stream [clean context C || noisy modality targets Z] flow matching
        block_causal_context_noise: float = 0., # uniform context-stream noise range delta in [0, 1): samples t_c ~ U(1 - delta, 1) on past context blocks during training
        block_causal_context_clean_prob: float = 0.5 # fraction of past context blocks kept exact clean (t_c = 1.) when `block_causal_context_noise > 0`
    ):
        super().__init__()

        assert 0. <= block_causal_context_noise < 1., '`block_causal_context_noise` must be in [0., 1.)'
        assert 0. <= block_causal_context_clean_prob <= 1., '`block_causal_context_clean_prob` must be in [0., 1.]'
        self.block_causal = block_causal
        self.block_causal_context_noise = block_causal_context_noise
        self.block_causal_context_clean_prob = block_causal_context_clean_prob

        self.modality_processing = modality_processing
        get_processing_strategy(modality_processing) # validate early

        # transformer

        if isinstance(transformer, dict):
            transformer = Transformer(**transformer)

        self.transformer = transformer
        dim = transformer.dim

        self.dim = dim

        # normalize legacy continuous kwargs + unified `modalities` into one continuous & discrete pipeline

        unified_continuous, unified_discrete, unified_keys = parse_modalities_config(modalities)

        legacy_continuous = legacy_continuous_to_modalities(
            dim = dim,
            dim_latent = dim_latent,
            channel_first_latent = channel_first_latent,
            add_pos_emb = add_pos_emb,
            modality_encoder = modality_encoder,
            modality_decoder = modality_decoder,
            pre_post_transformer_enc_dec = pre_post_transformer_enc_dec,
            modality_default_shape = modality_default_shape,
            modality_num_dim = modality_num_dim,
            to_modality_shape_fn = to_modality_shape_fn,
            skip_default = len(unified_keys) > 0
        )

        all_continuous = [*legacy_continuous, *unified_continuous]
        legacy_keys = [k for k, _ in legacy_continuous]
        all_cont_keys = [k for k, _ in all_continuous]
        disc_keys = [k for k, _ in unified_discrete]

        assert len(set((*all_cont_keys, *disc_keys))) == len(all_cont_keys) + len(disc_keys), \
            f'duplicate modality keys detected across continuous ({all_cont_keys}) and discrete ({disc_keys})'

        self.dim_latents = tuple(cfg.dim_latent for _, cfg in all_continuous)
        self.num_modalities = len(all_continuous)

        self.channel_first_latent = tuple(cfg.channel_first for _, cfg in all_continuous)
        self.to_modality_shape_fn = tuple(cfg.to_shape_fn for _, cfg in all_continuous)
        self.modality_default_shape = tuple(cast_tuple(cfg.default_shape) if exists(cfg.default_shape) else None for _, cfg in all_continuous)
        self.fallback_to_default_shape_if_invalid = fallback_to_default_shape_if_invalid
        self.modality_num_dim = tuple(
            default(cfg.num_dim, len(shape) if exists(shape) else None)
            for (_, cfg), shape in zip(all_continuous, self.modality_default_shape)
        )
        assert all(not exists(ndim) or not exists(shape) or len(shape) == ndim for ndim, shape in zip(self.modality_num_dim, self.modality_default_shape))

        self.add_pos_emb = tuple(cfg.add_pos_emb for _, cfg in all_continuous)
        self.pos_emb_mlp = ModuleList([])

        for (_, cfg), modality_ndim in zip(all_continuous, self.modality_num_dim):
            if not cfg.add_pos_emb:
                self.pos_emb_mlp.append(None)
                continue

            assert exists(modality_ndim), '`modality_num_dim` must be set if you wish to automatically inject axial positional embeddings'

            pos_emb = ContinuousAxialPositionalEmbedding(
                dim = dim,
                num_axial_dims = modality_ndim,
            )
            if cfg.pos_emb_norm:
                init_scale = default(cfg.pos_emb_init_scale, dim ** -0.5)
                for mlp in pos_emb.mlps:
                    mlp.append(RMSNorm(dim, init_scale = init_scale))

            self.pos_emb_mlp.append(pos_emb)

        self.modality_normalizers = ModuleList([
            cfg.normalize_latent if isinstance(cfg.normalize_latent, WelfordNormalizer) else
            (WelfordNormalizer(data_shape = (cfg.dim_latent,), dim = -1) if cfg.normalize_latent else None)
            for _, cfg in all_continuous
        ])

        self.modality_time_dists = tuple(cfg.time_dist for _, cfg in all_continuous)
        self.modality_noise_dists = tuple(cfg.noise_dist for _, cfg in all_continuous)
        self.has_custom_time_dist = any(exists(d) for d in self.modality_time_dists)

        self.modality_encoder = ModuleList([cfg.encoder for _, cfg in all_continuous])
        self.modality_decoder = ModuleList([cfg.decoder for _, cfg in all_continuous])
        pre_post_transformer_enc_dec = tuple(cfg.pre_post_enc_dec for _, cfg in all_continuous)

        # external key maps (continuous slots 0..C-1 + discrete keys)

        self.modality_keys: tuple[ModalityKey, ...] = tuple((*legacy_keys, *unified_keys))
        self.continuous_id_to_key: list[ModalityKey] = all_cont_keys
        self.continuous_key_to_id: dict[ModalityKey, int] = {k: i for i, k in enumerate(all_cont_keys)}

        # auto handle batch dimension for modality encoder / decoder

        self.modality_encoder_decoder_requires_batch_dim = modality_encoder_decoder_requires_batch_dim
        self.maybe_add_temp_batch_dim = add_temp_batch_dim if modality_encoder_decoder_requires_batch_dim else identity

        # store number of text tokens

        self.num_text_tokens = num_text_tokens

        # entire "sentence" start and end id, plus null text id for classifier free guidance

        num_text_special_ids = 3

        self.sos_id, self.eos_id, self.null_text_id = num_text_tokens, num_text_tokens + 1, num_text_tokens + 2

        # modality meta, start and end tokens - termed [mom] [som] [eom] in this repo

        num_modality_special_ids = self.num_modalities * 2

        if self.num_modalities > 0:
            som_eom_tensor = torch.arange(num_modality_special_ids) + num_text_tokens + num_text_special_ids # shift to the very end
            som_eom_tensor = rearrange(som_eom_tensor, '(start_end m) -> start_end m', start_end = 2)
            self.som_ids, self.eom_ids = som_eom_tensor.tolist()
        else:
            self.som_ids, self.eom_ids = [], []

        # char tokenizing for modality meta information

        meta_token_offset = num_text_tokens + num_text_special_ids + num_modality_special_ids

        self.meta_id = meta_token_offset

        self.char_tokenizer = partial(char_tokenize, offset = meta_token_offset + 1)
        self.decode_chars = partial(decode_chars, offset = meta_token_offset + 1)

        num_meta_tokens = 128 + 1

        # discrete modalities (besides language) - each gets its own [sod] / [eod] markers and disjoint token range

        discrete_reg = build_discrete_modalities(
            unified_discrete,
            special_offset = meta_token_offset + num_meta_tokens
        )

        self.discrete_modality_keys = discrete_reg.keys
        self.num_discrete_modalities = len(discrete_reg.keys)
        self.sod_ids = discrete_reg.sod_ids
        self.eod_ids = discrete_reg.eod_ids
        self.sod_id_to_key = discrete_reg.sod_id_to_key
        self.discrete_modality_encoders = discrete_reg.encoders
        self.discrete_modality_decoders = discrete_reg.decoders
        self._discrete_modality_info = discrete_reg.info

        self._is_legacy_modality_keys = (
            self.num_discrete_modalities == 0 and
            self.continuous_id_to_key == list(range(self.num_modalities))
        )

        num_discrete_special_ids = discrete_reg.num_special_ids
        discrete_vocab_start = discrete_reg.vocab_start
        total_discrete_tokens = discrete_reg.total_tokens

        # latent to model and back
        # by default will be Linear, with or without rearranges depending on channel_first_latent setting
        # can also be overridden for the unet down/up as in the paper with `pre_post_transformer_enc_dec: tuple[Module, Module]`

        latent_to_model_projs = []
        model_to_latent_projs = []

        for (
            dim_latent,
            one_channel_first_latent,
            enc_dec,
         ) in zip(
            self.dim_latents,
            self.channel_first_latent,
            pre_post_transformer_enc_dec
        ):

            pre_attend_enc, post_attend_dec = default(enc_dec, (None, None))

            latent_to_model_proj = Linear(dim_latent, dim) if dim_latent != dim else nn.Identity()
            model_to_latent_proj = Linear(dim, dim_latent, bias = False)

            if one_channel_first_latent:
                latent_to_model_proj = nn.Sequential(Rearrange('b d ... -> b ... d'), latent_to_model_proj)
                model_to_latent_proj = nn.Sequential(model_to_latent_proj, Rearrange('b ... d -> b d ...'))

                if exists(pre_attend_enc):
                    pre_attend_enc = nn.Sequential(pre_attend_enc, Rearrange('b d ... -> b ... d'))

                if exists(post_attend_dec):
                    post_attend_dec = nn.Sequential(Rearrange('b ... d -> b d ...'), post_attend_dec)

            latent_to_model_projs.append(default(pre_attend_enc, latent_to_model_proj))
            model_to_latent_projs.append(default(post_attend_dec, model_to_latent_proj))

        self.latent_to_model_projs = ModuleList(latent_to_model_projs)
        self.model_to_latent_projs = ModuleList(model_to_latent_projs)

        # relative positions

        self.rotary_emb = RotaryEmbedding(transformer.dim_head)

        # embeddings and un-embeddings

        effective_num_text_tokens = (
            num_text_tokens +
            num_text_special_ids +
            num_modality_special_ids +
            num_meta_tokens +
            num_discrete_special_ids +
            total_discrete_tokens
        )

        self.text_embed = nn.Embedding(effective_num_text_tokens, dim)

        self.to_text_logits = Linear(dim, effective_num_text_tokens, bias = False)

        text_only_mask = torch.arange(effective_num_text_tokens) < num_text_tokens
        self.register_buffer('text_only_logits_mask', text_only_mask, persistent = False)

        non_discrete_mask = torch.ones(effective_num_text_tokens, dtype = torch.bool)
        if self.num_discrete_modalities > 0:
            for eod_id in self.eod_ids.values():
                non_discrete_mask[eod_id] = False
            non_discrete_mask[discrete_vocab_start:] = False
        self.register_buffer('non_discrete_logits_mask', non_discrete_mask, persistent = False)

        # loss related

        self.ignore_index = ignore_index
        self.flow_loss_weight = flow_loss_weight
        self.text_loss_weight = text_loss_weight

        # velocity consistency weight - only added if EMA model is passed in during training

        self.velocity_consistency_loss_weight = velocity_consistency_loss_weight

        # additional reconstruction loss, through the decoder

        self.has_recon_loss = reconstruction_loss_weight > 0.
        self.reconstruction_loss_weight = reconstruction_loss_weight

        # whether model is outputting clean

        self.model_output_clean = model_output_clean
        self.eps = eps

        # flow sampling related

        self.odeint_fn = partial(odeint, **odeint_kwargs)

        self.prob_uncond = prob_uncond

        # dummy loss

        self.register_buffer('zero', tensor(0.), persistent = False)

    @property
    def device(self):
        return self.zero.device

    def get_modality_info(
        self,
        modality_type: ModalityKey | None = None
    ) -> ModalityInfo:

        if isinstance(modality_type, str):
            modality_type = self.resolve_continuous_modality_id(modality_type)

        modality_type = default(modality_type, 0)

        cache = getattr(self, '_modality_info_cache', None)
        if not exists(cache):
            cache = [None] * self.num_modalities
            self._modality_info_cache = cache

        info = cache[modality_type]
        if exists(info):
            return info

        modality_encoder = self.modality_encoder[modality_type]
        modality_decoder = self.modality_decoder[modality_type]
        latent_to_model = self.latent_to_model_projs[modality_type]
        model_to_latent = self.model_to_latent_projs[modality_type]

        add_pos_emb = self.add_pos_emb[modality_type]
        pos_emb_mlp = self.pos_emb_mlp[modality_type]
        modality_num_dim = self.modality_num_dim[modality_type]

        dim_latent = self.dim_latents[modality_type]

        default_shape = self.modality_default_shape[modality_type]

        som_id = self.som_ids[modality_type]
        eom_id = self.eom_ids[modality_type]

        to_shape_fn = self.to_modality_shape_fn[modality_type]

        channel_first_latent = self.channel_first_latent[modality_type]

        info = ModalityInfo(
            encoder = modality_encoder,
            decoder = modality_decoder,
            latent_to_model = latent_to_model,
            model_to_latent = model_to_latent,
            add_pos_emb = add_pos_emb,
            pos_emb_mlp = pos_emb_mlp,
            num_dim = modality_num_dim,
            dim_latent = dim_latent,
            default_shape = default_shape,
            som_id = som_id,
            eom_id = eom_id,
            to_shape_fn = to_shape_fn,
            channel_first_latent = channel_first_latent,
            modality_type = modality_type,
            normalizer = self.modality_normalizers[modality_type],
            time_dist = self.modality_time_dists[modality_type],
            noise_dist = self.modality_noise_dists[modality_type]
        )
        cache[modality_type] = info
        return info

    def get_all_modality_info(self) -> list[ModalityInfo]:
        return [self.get_modality_info(i) for i in range(self.num_modalities)]

    def resolve_continuous_modality_id(self, modality_type: ModalityKey | None = None) -> int:
        if not exists(modality_type):
            assert self.num_modalities > 0, 'no continuous modalities registered'
            return 0
        assert modality_type in self.continuous_key_to_id, \
            f'unknown continuous modality {modality_type!r}, registered: {self.continuous_id_to_key}'
        return self.continuous_key_to_id[modality_type]

    def resolve_modality_key(self, key: ModalityKey) -> tuple[Literal['continuous', 'discrete'], ModalityKey]:
        if key in self._discrete_modality_info:
            return 'discrete', key
        if key in self.continuous_key_to_id:
            return 'continuous', self.continuous_key_to_id[key]
        raise AssertionError(f'unknown modality {key!r}, registered: {self.modality_keys}')

    def parse_item(self, item) -> tuple[str, Tensor, ModalityKey | None, ItemLossWeight | None]:
        parsed = parse_modality_item(item)
        if parsed.kind == 'text':
            return 'text', parsed.tensor, None, parsed.loss_weight

        if not (isinstance(item, tuple) and is_modality_key(item[0])):
            assert self.num_modalities > 0, 'received a bare continuous tensor, but no continuous modalities are registered'
            return 'continuous', parsed.tensor, 0, parsed.loss_weight

        kind, target = self.resolve_modality_key(parsed.modality_type)
        return kind, parsed.tensor, target, parsed.loss_weight

    def get_discrete_modality_info(self, key: ModalityKey) -> DiscreteModalityInfo:
        assert key in self._discrete_modality_info, f'unknown discrete modality {key!r}, registered: {self.discrete_modality_keys}'
        return self._discrete_modality_info[key]

    def get_all_discrete_modality_info(self) -> list[DiscreteModalityInfo]:
        return [self._discrete_modality_info[key] for key in self.discrete_modality_keys]

    def mask_non_discrete_logits(self, logits: Tensor) -> Tensor:
        if self.num_discrete_modalities == 0:
            return logits
        return logits.masked_fill(~self.non_discrete_logits_mask, max_neg_value(logits))

    def get_modality_shape(
        self,
        modality: Float['...'],
        modality_type: int | None  = None
    ) -> tuple[int, ...]:

        mod = self.get_modality_info(modality_type)

        if mod.channel_first_latent:
            modality = rearrange(modality, 'c ... -> ... c')

        return tuple(modality.shape[:-1])

    def get_modality_shape_from_seq(
        self,
        seq: Int['n'],
        modality_id: int,
        fixed_modality_shape: tuple[int, ...] | None = None,
        forced_modality_shape: tuple[int, ...] | None = None
    ) -> tuple[int, ...]:
        """ determine the shape of the modality to be decoded, either from the forced shape, the meta string tokens after the [som] token, or fall back to the default shape """

        modality_shape = default(forced_modality_shape, fixed_modality_shape)

        maybe_meta_tensor = get_tokens_since_rightmost_id(seq, self.meta_id)

        mod = self.get_modality_info(modality_id)

        default_shape = mod.default_shape
        maybe_modality_num_dim = mod.num_dim
        meta_str_to_modality_shape = mod.to_shape_fn

        if not exists(modality_shape) and maybe_meta_tensor.numel() > 0:
            meta_str = self.decode_chars(maybe_meta_tensor[:-1])
            modality_shape = parse_modality_shape(meta_str, meta_str_to_modality_shape)

            if not exists(modality_shape):
                assert exists(default_shape), 'invalid modality meta information detected, please set `modality_default_shape` in order to properly fallback'
                modality_shape = default_shape

        modality_shape = default(modality_shape, default_shape)

        if self.fallback_to_default_shape_if_invalid:

            if exists(maybe_modality_num_dim) and len(modality_shape) != maybe_modality_num_dim:
                logger.warning(f'invalid modality shape {modality_shape} for modality {modality_id}. falling back to default shape {default_shape}')
                modality_shape = default_shape

        assert exists(modality_shape), f'language model did not produce a proper modality shape for modality type {modality_id} - please set a fallback shape with `modality_default_shape`'
        assert not exists(maybe_modality_num_dim) or maybe_modality_num_dim == len(modality_shape), f'expected modality type {modality_id} to have {maybe_modality_num_dim} dimensions but language model produced a shape of {modality_shape}'

        return modality_shape

    def parameters_without_encoder_decoder(self):
        return (
            set(self.parameters()) -
            set(self.modality_encoder.parameters()) -
            set(self.modality_decoder.parameters()) -
            set(self.discrete_modality_encoders.parameters()) -
            set(self.discrete_modality_decoders.parameters())
        )

    def muon_parameters(self):
        params = []

        for m in self.modules():
            if isinstance(m, Attention):
                params.extend([
                    *m.to_v.parameters(),
                    *m.to_out.parameters(),
                ])
            elif isinstance(m, FeedForward):
                params.extend([
                    m.net[0].weight,
                    m.net[-1].weight
                ])

        return params

    def create_dataloader(
        self,
        *args,
        **kwargs
    ):
        return create_dataloader(*args, **kwargs)

    def freeze_normalizers(self):
        for normalizer in self.modality_normalizers:
            if exists(normalizer):
                normalizer.freeze()
        return self

    def unfreeze_normalizers(self):
        for normalizer in self.modality_normalizers:
            if exists(normalizer):
                normalizer.unfreeze()
        return self

    def create_ema(
        self,
        beta = 0.99,
        **ema_kwargs
    ) -> EMA:

        no_ema = set(ema_kwargs.pop('param_or_buffer_names_no_ema', ()))
        no_ema.update(
            name for name, _ in self.named_buffers()
            if name.startswith('modality_normalizers.')
        )

        ema = EMA(
            self,
            beta = beta,
            param_or_buffer_names_no_ema = no_ema,
            forward_method_names = (
                'sample',
                'sample_one',
                'sample_many',
                'prefill',
                'extend_prefill',
                'generate_text_only',
                'generate_modality_only'
            ),
            **ema_kwargs
        )

        return ema

    def build_forced_tokens(self, kind: str, target: ModalityKey, shape: tuple[int, ...] | None) -> Tensor:
        device = self.device
        shape_str = join([*map(str, shape)], ',') if exists(shape) else None

        if kind == 'discrete':
            prefix, _ = get_cached_discrete_frame(self, self.get_discrete_modality_info(target), shape_str)
            return prefix.to(device)

        if exists(shape_str):
            meta_tensor, shape_tokens, som_tensor, _ = get_cached_meta_tokens(self, device, shape_str, target)
            return cat((meta_tensor, shape_tokens, som_tensor))

        return tensor([self.get_modality_info(target).som_id], device = device)

    def maybe_force_modality_at_start(
        self,
        sample: ModalitySample,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None
    ) -> tuple[ModalitySample, ModalityKey | None, tuple[int, ...] | None]:
        """ append the [som] / [sod] (and optional [meta] + shape) tokens to the end of the prompt so that sampling starts off by decoding the forced modality, returning the forced modality type and shape """

        forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

        if not exists(forced_modality_id):
            return sample, forced_modality_id, forced_modality_shape

        kind, target = self.resolve_modality_key(forced_modality_id)
        forced_tokens = self.build_forced_tokens(kind, target, forced_modality_shape)

        last_part = sample[-1]

        if is_int_tensor(last_part):
            sample[-1] = cat((last_part, forced_tokens))
        else:
            sample.append(forced_tokens)

        return sample, forced_modality_id, forced_modality_shape

    def prepare_prompt_parts(
        self,
        prompt: SamplePrompt
    ) -> ModalitySample:
        """ normalize, encode, and frame prompt items without prepending [sos] """

        device = self.device

        # normalize any prompt form (None, raw tensor, modality tuple, or list of parts) into a list

        if not exists(prompt):
            raw_parts = []
        elif isinstance(prompt, list):
            raw_parts = [part for part in prompt if exists(part)]
        else:
            raw_parts = [prompt]

        # encode raw prompt modalities and frame any unwrapped modality with [meta] [shape] [som/sod] ... [eom/eod],
        # matching training's exact sequence layout (while avoiding double-wrapping manually framed prompts)

        def is_text_with_edge_token(item, token_id, edge):
            parsed = parse_modality_item(item)
            return parsed.kind == 'text' and parsed.tensor.numel() > 0 and parsed.tensor.reshape(-1)[edge].item() == token_id

        def maybe_encode(encoder, x):
            if not exists(encoder):
                return x
            with torch.no_grad():
                encoder.eval()
                return self.maybe_add_temp_batch_dim(encoder)(x).detach()

        prepared = []

        for ind, part in enumerate(raw_parts):
            kind, raw_tensor, target, loss_weight = self.parse_item(part)

            if kind == 'text':
                prepared.append(raw_tensor.to(device).reshape(-1))
                continue

            if kind == 'discrete':
                dmod = self.get_discrete_modality_info(target)
                tokens = validate_discrete_tokens(maybe_encode(dmod.encoder, raw_tensor.to(device)), dmod)
                discrete_item = (dmod.key, tokens, loss_weight) if exists(loss_weight) else (dmod.key, tokens)

                has_sod_prefix = len(prepared) > 0 and is_text_with_edge_token(prepared[-1], dmod.sod_id, -1)
                has_eod_suffix = (ind + 1) < len(raw_parts) and is_text_with_edge_token(raw_parts[ind + 1], dmod.eod_id, 0)

                shape_str = join([*map(str, tokens.shape)], ',') if needs_discrete_meta(dmod, tokens) else None
                prefix, suffix = get_cached_discrete_frame(self, dmod, shape_str)

                if not has_sod_prefix:
                    prepared.append(prefix.to(device))

                prepared.append(discrete_item)

                if not has_eod_suffix:
                    prepared.append(suffix.to(device))

                continue

            modality_id = target
            ext_key = self.continuous_id_to_key[modality_id]
            mod = self.get_modality_info(modality_id)
            modality = maybe_encode(mod.encoder, raw_tensor.to(device))
            modality = apply_latent_normalizer(mod.normalizer, modality, mod.channel_first_latent, batched = False)
            modality_item = (ext_key, modality, loss_weight) if exists(loss_weight) else (ext_key, modality)

            has_som_prefix = len(prepared) > 0 and is_text_with_edge_token(prepared[-1], mod.som_id, -1)
            has_eom_suffix = (ind + 1) < len(raw_parts) and is_text_with_edge_token(raw_parts[ind + 1], mod.eom_id, 0)

            if not has_som_prefix:
                shape_str = join([*map(str, self.get_modality_shape(modality, modality_id))], ',')
                prepared.extend(get_cached_meta_tokens(self, device, shape_str, modality_id)[:3])

            prepared.append(modality_item)

            if not has_eom_suffix:
                prepared.append(tensor([mod.eom_id], device = device))

        return prepared

    def prepare_prompt_sample(
        self,
        prompt: SamplePrompt,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None
    ) -> tuple[ModalitySample, ModalityKey | None, tuple[int, ...] | None]:
        """ normalize a prompt into a full sample of [sos] + prompt parts, with any forced modality at start, returning the forced modality type and shape """

        device = self.device
        prepared = self.prepare_prompt_parts(prompt)

        # prepend [sos] and merge contiguous text chunks

        sample = [tensor([self.sos_id], device = device), *prepared]
        sample = concat_contiguous_text(sample)

        # maybe force the first generated thing to be a modality of a specific type, and shape if given

        return self.maybe_force_modality_at_start(
            sample,
            force_modality_at_start
        )

    def _embed_prepared_parts(
        self,
        parts: ModalitySample,
        *,
        context_time: float = 1.,
        null_text: bool = False
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor, int, int, int]:
        """ embed already-encoded & framed continuation parts for incremental kv-cached prefill """

        device = self.device
        embed_chunks, time_chunks, mod_mask_chunks, modality_positions = [], [], [], []
        offset = tokens_seen_delta = num_modalities = 0

        for part in parts:
            kind, tensor_val, target, _ = self.parse_item(part)

            if kind in ('text', 'discrete'):
                ids = tensor_val.to(device).reshape(-1)
                length = ids.numel()

                if length == 0:
                    continue

                if kind == 'discrete':
                    ids = ids + self.get_discrete_modality_info(target).token_offset
                else:
                    if null_text:
                        ids = torch.where(ids < self.null_text_id, self.null_text_id, ids)
                    ids = self.mask_padding_tokens(ids)

                emb = self.text_embed(ids).unsqueeze(0)
                embed_chunks.append(emb)
                time_chunks.append(torch.zeros((1, length), device = device, dtype = emb.dtype))
                mod_mask_chunks.append(torch.zeros((1, length), device = device, dtype = torch.bool))
                offset += length
                tokens_seen_delta += length
                continue

            mod = self.get_modality_info(target)
            proj = mod.latent_to_model(tensor_val.to(device).unsqueeze(0))
            emb = proj.reshape(1, -1, self.dim)

            if exists(mod.pos_emb_mlp):
                pos_emb = mod.pos_emb_mlp(tensor(proj.shape[1:-1], device = device), flatten = True)
                emb = emb + pos_emb.unsqueeze(0)

            length = emb.shape[1]
            embed_chunks.append(emb)
            time_chunks.append(torch.full((1, length), context_time, device = device, dtype = emb.dtype))
            mod_mask_chunks.append(torch.ones((1, length), device = device, dtype = torch.bool))
            modality_positions.append((target, offset, length))
            offset += length
            tokens_seen_delta += 1
            num_modalities += 1

        mod_pos_tensor = (
            tensor([modality_positions], device = device, dtype = torch.long)
            if modality_positions else
            torch.zeros((1, 1, 3), device = device, dtype = torch.long)
        )

        if not embed_chunks:
            return None, None, None, mod_pos_tensor, 0, 0, 0

        return (
            cat(embed_chunks, dim = 1),
            cat(time_chunks, dim = 1),
            cat(mod_mask_chunks, dim = 1),
            mod_pos_tensor,
            offset,
            tokens_seen_delta,
            num_modalities
        )

    @torch.no_grad()
    @temp_eval
    @typecheck
    def prefill(
        self,
        prompt: SamplePrompt = None,
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool = False,
        context_time: float = 1.
    ) -> PrefilledContext:
        """ encode a multimodal prompt and precompute its reusable transformer kv cache """

        assert 0. <= context_time <= 1., '`context_time` must be in [0., 1.]'
        device = self.device

        sample, _, _ = self.prepare_prompt_sample(prompt, force_modality_at_start)
        num_past_modalities = sum(self.parse_item(part)[0] == 'continuous' for part in sample)

        batch_samples = [sample, [null_text_tokens(item, self.null_text_id) for item in sample]] if cache_uncond else [sample]
        init_times = (
            torch.full((len(batch_samples), num_past_modalities), context_time, device = device)
            if num_past_modalities > 0 else None
        )

        (embed, _), (init_cache_tensor, next_tokens_seen) = self.forward(
            batch_samples,
            times = init_times,
            return_loss = False,
            return_embed = True,
            decoding_text_or_modality = 'text',
            return_kv_cache = True
        )

        return PrefilledContext(
            sample = sample,
            cache = init_cache_tensor[:, :, 0:1],
            tokens_seen = int(next_tokens_seen),
            seq_len = int(size(init_cache_tensor, '... [n] d')),
            num_past_modalities = num_past_modalities,
            last_logits = self.to_text_logits(embed[0:1, -1]),
            uncond_cache = init_cache_tensor[:, :, 1:2] if cache_uncond else None,
            context_time = context_time
        )

    @torch.no_grad()
    @temp_eval
    @typecheck
    def extend_prefill(
        self,
        prefilled: PrefilledContext,
        prompt: SamplePrompt = None,
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool | None = None
    ) -> PrefilledContext:
        """ incrementally extend an existing PrefilledContext without recomputing the prefix kv cache """

        device = self.device
        extra_parts = self.prepare_prompt_parts(prompt)

        forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)
        if exists(forced_modality_id):
            kind, target = self.resolve_modality_key(forced_modality_id)
            extra_parts.append(self.build_forced_tokens(kind, target, forced_modality_shape))

        if not extra_parts:
            return prefilled

        cond_tokens, times_cond, is_any_modality, mod_pos_tensor, suffix_len, suffix_tokens_seen, suffix_num_modalities = (
            self._embed_prepared_parts(extra_parts, context_time = prefilled.context_time, null_text = False)
        )

        if suffix_len == 0:
            return prefilled

        rotary_positions = derive_rotary_positions_from_modality_positions(suffix_len, mod_pos_tensor) + prefilled.tokens_seen
        rotary_emb = self.rotary_emb(rotary_positions)
        if rotary_emb.ndim == 3:
            rotary_emb = rearrange(rotary_emb, 'b n d -> b 1 n d')

        full_mask = None
        if suffix_len > 1:
            suffix_mask = naive_attn_mask(suffix_len, mod_pos_tensor, device = device)
            prefix_mask = torch.ones((1, suffix_len, prefilled.seq_len), device = device, dtype = torch.bool)
            full_mask = cat((prefix_mask, suffix_mask), dim = -1)

        extend_uncond = default(cache_uncond, exists(prefilled.uncond_cache)) and exists(prefilled.uncond_cache)

        if extend_uncond:
            uncond_tokens, *_ = self._embed_prepared_parts(extra_parts, context_time = prefilled.context_time, null_text = True)
            tokens_in = cat((cond_tokens, uncond_tokens), dim = 0)
            times_in = repeat(times_cond, '1 n -> 2 n')
            is_mod_in = repeat(is_any_modality, '1 n -> 2 n')
            rotary_in = repeat(rotary_emb, '1 ... -> 2 ...')
            mask_in = repeat(full_mask, '1 ... -> 2 ...') if exists(full_mask) else None
            cache_in = cat((prefilled.cache.to(device), prefilled.uncond_cache.to(device)), dim = 2)
        else:
            tokens_in, times_in, is_mod_in, rotary_in, mask_in = cond_tokens, times_cond, is_any_modality, rotary_emb, full_mask
            cache_in = prefilled.cache.to(device)

        embed, new_cache = self.transformer(
            tokens_in,
            times = times_in,
            rotary_emb = rotary_in,
            attn_mask = mask_in,
            is_any_modality = is_mod_in,
            cache = cache_in,
            decode_length = suffix_len,
            return_kv_cache = True
        )

        return PrefilledContext(
            sample = concat_contiguous_text([*prefilled.sample, *extra_parts]),
            cache = new_cache[:, :, 0:1],
            tokens_seen = prefilled.tokens_seen + suffix_tokens_seen,
            seq_len = prefilled.seq_len + suffix_len,
            num_past_modalities = prefilled.num_past_modalities + suffix_num_modalities,
            last_logits = self.to_text_logits(embed[0:1, -1]),
            uncond_cache = new_cache[:, :, 1:2] if extend_uncond else None,
            context_time = prefilled.context_time
        )

    def get_modality_transition(
        self,
        seq: Int['n'],
        fixed_modality_shape: tuple[int, ...] | None,
        forced_modality_id: ModalityKey | None,
        forced_modality_shape: tuple[int, ...] | None,
        last_token_id: int | None = None
    ) -> tuple[int, tuple[int, ...]] | None:
        """ if the last token of `seq` is a [som] token, return the (modality type, shape) of the modality to decode next, otherwise None """

        sampled_token_id = last_token_id if exists(last_token_id) else seq[-1].item()

        if sampled_token_id not in self.som_ids:
            return None

        curr_modality_id = self.som_ids.index(sampled_token_id)
        curr_modality_key = self.continuous_id_to_key[curr_modality_id]
        is_forced = exists(forced_modality_id) and same_modality_key(forced_modality_id, curr_modality_key)

        modality_shape = self.get_modality_shape_from_seq(
            seq,
            curr_modality_id,
            fixed_modality_shape,
            forced_modality_shape if is_forced else None
        )

        return curr_modality_id, modality_shape

    @torch.no_grad()
    def denormalize_modalities(
        self,
        samples: ModalitySample | list[ModalitySample]
    ) -> ModalitySample | list[ModalitySample]:
        for mod in self.get_all_modality_info():
            if not exists(mod.normalizer):
                continue

            ext_key = self.continuous_id_to_key[mod.modality_type]
            denorm_fn = partial(
                apply_latent_normalizer,
                mod.normalizer,
                channel_first = mod.channel_first_latent,
                batched = False,
                denormalize = True
            )
            samples = apply_fn_modality_type(
                denorm_fn,
                samples,
                modality_type = ext_key,
                requires_batch_dim = False,
                standardize_bare_float = (mod.modality_type == 0 and ext_key == 0)
            )

        return samples

    @torch.no_grad()
    def decode_modalities(
        self,
        samples: ModalitySample | list[ModalitySample]
    ) -> ModalitySample | list[ModalitySample]:
        """ post process the sampled modalities, running them through the modality decoders if they exist """

        for mod in self.get_all_modality_info():
            decoder_fn = default(mod.decoder, nn.Identity())
            ext_key = self.continuous_id_to_key[mod.modality_type]

            decoder_fn.eval()
            samples = apply_fn_modality_type(
                decoder_fn,
                samples,
                modality_type = ext_key,
                requires_batch_dim = self.modality_encoder_decoder_requires_batch_dim,
                standardize_bare_float = (mod.modality_type == 0 and ext_key == 0)
            )

        for dmod in self.get_all_discrete_modality_info():
            if not exists(dmod.decoder):
                continue

            dmod.decoder.eval()
            samples = apply_fn_modality_type(
                dmod.decoder,
                samples,
                modality_type = dmod.key,
                requires_batch_dim = self.modality_encoder_decoder_requires_batch_dim,
                standardize_bare_float = False
            )

        return to_named_modality_items(samples)

    @torch.no_grad()
    @temp_eval
    @typecheck
    def sample_one(
        self,
        prompt: SamplePrompt = None,
        max_length = 2048,
        text_temperature = 1.0,
        text_min_p = 0.1,
        cache_kv = False,
        fixed_modality_shape: tuple[int, ...] | None = None,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        init_modality_noise: Float['n d'] | None = None,
        modality_steps = 16,
        return_unprocessed_modalities = False,
        return_without_prompt = False,
        cfg_scale = 3.,
        commit_context_time: float = 1.,
        prefilled: PrefilledContext | None = None
    ) -> ModalitySample | Tensor:

        assert 0. <= commit_context_time <= 1., '`commit_context_time` must be in [0., 1.]'
        device = self.device

        # handle edge case where there are no text or discrete tokens

        if self.num_text_tokens == 0 and self.num_discrete_modalities == 0:
            logger.warning(f'you have `num_text_tokens` set to 0, so `sample` will be forwarded to `generate_modality_only(batch_size: int, modality_type: int | str)` method')

            forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

            return self.generate_modality_only(
                batch_size = 1,
                modality_type = forced_modality_id,
                fixed_modality_shape = default(forced_modality_shape, fixed_modality_shape),
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities
            )

        # kv-cached decoding (or prefilled context) delegates directly to `sample_many` (batched CFG + shared kv cache path)

        if cache_kv or exists(prefilled):
            return self.sample_many(
                [prompt],
                max_length = max_length,
                text_temperature = text_temperature,
                text_min_p = text_min_p,
                fixed_modality_shape = fixed_modality_shape,
                force_modality_at_start = force_modality_at_start,
                init_modality_noise = init_modality_noise,
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities,
                return_without_prompt = return_without_prompt,
                cfg_scale = cfg_scale,
                commit_context_time = commit_context_time,
                prefilled = [prefilled] if exists(prefilled) else None
            )[0]

        # take care of prompt being a raw tensor, either text or raw modality (image, video, actions, latents, etc)

        modality_sample, forced_modality_id, forced_modality_shape = self.prepare_prompt_sample(
            prompt,
            force_modality_at_start
        )

        num_prompt_parts = len(modality_sample)  # for slicing off the prompt at the end

        *_, last_modality_sample = modality_sample

        curr_length = 0
        curr_modality_id = None
        modality_shape = None
        curr_discrete_key = None
        discrete_shape = None

        num_past_modalities = sum(self.parse_item(part)[0] == 'continuous' for part in modality_sample) # any continuous modalities in the prompt count as previously decoded, for the time conditioning

        is_decoding_text = True  # starts off with text decoding, and alternates with continuous / discrete modalities depending on [som] / [sod] tokens detected
        is_decoding_discrete = False

        def maybe_transition_to_modality_decoding(seq):
            nonlocal modality_shape
            nonlocal is_decoding_text
            nonlocal is_decoding_discrete
            nonlocal curr_modality_id

            transition = self.get_modality_transition(seq, fixed_modality_shape, forced_modality_id, forced_modality_shape)

            if not exists(transition):
                return False

            curr_modality_id, modality_shape = transition
            is_decoding_text = False
            is_decoding_discrete = False
            return True

        def maybe_transition_to_discrete_decoding(seq):
            nonlocal discrete_shape
            nonlocal is_decoding_text
            nonlocal is_decoding_discrete
            nonlocal curr_discrete_key

            transition = get_discrete_modality_transition(self, seq, forced_modality_id, forced_modality_shape)

            if not exists(transition):
                return False

            curr_discrete_key, discrete_shape = transition
            is_decoding_text = False
            is_decoding_discrete = True
            return True

        # determine if to transition from start, if the prompt ends with a [som] or [sod]

        if is_tensor(last_modality_sample):
            if not maybe_transition_to_modality_decoding(last_modality_sample):
                maybe_transition_to_discrete_decoding(last_modality_sample)

        with tqdm(total = max_length) as pbar:

            while curr_length <= max_length:

                if is_decoding_text:
                    pbar.set_description('decoding text')

                    *_, seq = modality_sample
                    past_times = ones_times(1, num_past_modalities, device)

                    embed, _ = self.forward(
                        [modality_sample],
                        times = past_times,
                        return_loss = False,
                        return_embed = True,
                        decode_length = 1,
                        decoding_text_or_modality = 'text'
                    )

                    logits = self.mask_non_discrete_logits(self.to_text_logits(embed)[0, -1])

                    sampled = sample_text_token(logits, text_temperature, text_min_p)

                    seq = torch.cat((seq, sampled), dim = -1)
                    modality_sample[-1] = seq

                    pbar.update(1)
                    curr_length += 1

                    sampled_token_id = sampled.item()

                    if sampled_token_id == self.eos_id:
                        logger.info(f'detecting an end of string token [{self.eos_id}], terminating sampling early')
                        break

                    if not maybe_transition_to_modality_decoding(seq):
                        maybe_transition_to_discrete_decoding(seq)

                elif is_decoding_discrete:
                    assert exists(curr_discrete_key)
                    pbar.set_description(f'decoding discrete [{curr_discrete_key}]')

                    curr_length = decode_discrete_one(
                        self,
                        modality_sample,
                        curr_discrete_key,
                        discrete_shape,
                        num_past_modalities = num_past_modalities,
                        curr_length = curr_length,
                        max_length = max_length,
                        text_temperature = text_temperature,
                        text_min_p = text_min_p,
                        pbar = pbar
                    )

                    curr_discrete_key = None
                    discrete_shape = None
                    is_decoding_discrete = False
                    is_decoding_text = True

                else:
                    assert exists(curr_modality_id)
                    curr_modality_key = self.continuous_id_to_key[curr_modality_id]
                    pbar.set_description(f'decoding modality [{curr_modality_key}]')

                    mod = self.get_modality_info(curr_modality_id)

                    modality_length = math.prod(modality_shape)

                    if exists(init_modality_noise):
                        noise = init_modality_noise[:modality_length, :mod.dim_latent]
                    else:
                        assert exists(modality_length)
                        noise = sample_modality_noise(mod.noise_dist, (modality_length, mod.dim_latent), device)

                    assert noise.shape == (modality_length, mod.dim_latent)

                    noise = noise.reshape(*modality_shape, mod.dim_latent)

                    if mod.channel_first_latent:
                        noise = rearrange(noise, '... d -> d ...')

                    use_cfg = cfg_scale != 1.

                    if use_cfg:
                        # prepare unconditional kv cache for CFG

                        uncond_history = [
                            null_text_tokens(item, self.null_text_id)
                            for item in modality_sample
                        ]

                        with torch.no_grad():
                            _, uncond_cache = self.forward(
                                [uncond_history],
                                times = ones_times(1, num_past_modalities, device),
                                return_loss = False,
                                return_kv_cache = True,
                                return_embed = True,
                                decoding_text_or_modality = 'modality'
                            )

                    def ode_step_fn(step_times, denoised):
                        # Conditional Input (Text + Image)
                        cond_input = [[*modality_sample, (curr_modality_key, denoised)]]

                        step_times = rearrange(step_times, ' -> 1 1') # batch size of 1
                        step_times = pad_left_at_dim(step_times, num_past_modalities, dim = -1, value = 1.) # past decoded modalities receive a time conditioning of 1.

                        embeds_cond, get_pred_flows_cond = self.forward(
                            cond_input,
                            times = step_times,
                            return_embed = True,
                            decode_length = modality_length,
                            decoding_text_or_modality = 'modality'
                        )

                        parse_cond = get_pred_flows_cond[curr_modality_id][-1]
                        parsed_cond = parse_cond(embeds_cond, need_splice = True)
                        cond_flow = add_temp_batch_dim(mod.model_to_latent)(parsed_cond)

                        if not use_cfg:
                            return cond_flow

                        uncond_input = [[*uncond_history, (curr_modality_key, denoised)]]

                        # unconditional forward

                        embeds_uncond, get_pred_flows_uncond = self.forward(
                            uncond_input,
                            times = step_times, # same time
                            return_embed = True,
                            cache = uncond_cache,
                            decode_length = modality_length,
                            decoding_text_or_modality = 'modality'
                        )

                        parse_uncond = get_pred_flows_uncond[curr_modality_id][-1]
                        parsed_uncond = parse_uncond(embeds_uncond, need_splice = not exists(uncond_cache))
                        uncond_flow = add_temp_batch_dim(mod.model_to_latent)(parsed_uncond)

                        final_flow = uncond_flow + cfg_scale * (cond_flow - uncond_flow)

                        return final_flow

                    times = torch.linspace(0, 1, modality_steps, device = device)

                    trajectory = self.odeint_fn(ode_step_fn, noise, times)

                    # add the sampled modality tokens

                    sampled_modality = trajectory[-1]

                    modality_sample.append((curr_modality_key, sampled_modality))

                    # add the appropriate [eom]

                    eom_id = mod.eom_id
                    modality_sample.append(tensor([eom_id], device = device))

                    # back to decoding text

                    pbar.update(modality_length)
                    curr_length += modality_length

                    num_past_modalities += 1
                    curr_modality_id = None
                    modality_length = None

                    is_decoding_text = True

        logger.info(f'sampling stopped at length: {curr_length} / {max_length}')

        if return_without_prompt:
            modality_sample = [part for part in modality_sample[num_prompt_parts:] if not is_tensor(part)]

        modality_sample = self.denormalize_modalities(modality_sample)

        if return_unprocessed_modalities:
            return to_named_modality_items(modality_sample)

        return self.decode_modalities(modality_sample)

    # `sample_one` is kept around as `sample` for backwards compatibility

    sample = sample_one

    @torch.no_grad()
    @temp_eval
    @typecheck
    def sample_many(
        self,
        prompts: list[SamplePrompt] | SamplePrompt = None,
        max_length = 2048,
        text_temperature = 1.0,
        text_min_p = 0.1,
        fixed_modality_shape: tuple[int, ...] | None = None,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        init_modality_noise: Float['n d'] | None = None,
        modality_steps = 16,
        return_unprocessed_modalities = False,
        return_without_prompt = False,
        cfg_scale = 3.,
        commit_context_time: float = 1.,
        prefilled: PrefilledContext | list[PrefilledContext | None] | None = None
    ) -> list[ModalitySample]:

        """
        batched version of `sample_one` - decodes a batch of interleaved text + modality samples in parallel.

        each sample independently walks the same state machine as `sample_one`, but all samples
        currently in the same phase share a single forward pass:

        - text phase - one kv-cached forward for all text decoding samples (one new token each),
          with per-sample attention masks excluding the padded kv cache entries of the others
        - modality phase - one joint `odeint` trajectory for all modality decoding samples (one
          forward pass per ode evaluation), each sample with its own shape, length and modality type

        the kv cache is always used, so `sample_many` follows the `sample_one(..., cache_kv = True)`
        code path exactly.

        a batch is a list of prompts, where each prompt takes the same form as the `prompt` of
        `sample_one` - a list of text tensors / (modality_type, modality) tuples, a raw tensor or
        tuple, or `None` for an empty prompt. a list of raw prompts is a batch of independent
        prompts, one sample per element.

        `force_modality_at_start` - an int (modality type) or a (modality_type, shape) tuple - makes
        every sample in the batch start off by decoding that modality (skipping text decoding), with
        the shape taken from the tuple, `fixed_modality_shape`, or the modality's default shape.

        `return_without_prompt` - only the modalities decoded during sampling, prompt and text
        stripped.
        """

        assert 0. <= commit_context_time <= 1., '`commit_context_time` must be in [0., 1.]'
        device = self.device

        # `None` and raw prompts (tensors / tuples) become a batch of one
        # a list is kept as-is: a list of raw prompts is a batch of prompts, a list of lists is a batch of samples

        if not exists(prompts):
            if isinstance(prefilled, list):
                prompts = [None] * len(prefilled)
            else:
                prompts = [None]
        elif not isinstance(prompts, list):
            prompts = [prompts]

        if len(prompts) == 0:
            return []

        if not exists(prefilled):
            prefilled_list: list[PrefilledContext | None] = [None] * len(prompts)
        elif isinstance(prefilled, PrefilledContext):
            prefilled_list = [prefilled] * len(prompts)
        else:
            assert len(prefilled) == len(prompts), f'`prefilled` length ({len(prefilled)}) must match `prompts` length ({len(prompts)})'
            prefilled_list = prefilled

        if self.num_text_tokens == 0 and self.num_discrete_modalities == 0:
            logger.warning(f'you have `num_text_tokens` set to 0, so `sample_many` will be forwarded to `generate_modality_only(batch_size: int, modality_type: int | str)` method')
            forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)
            mod_key = self.continuous_id_to_key[self.resolve_continuous_modality_id(forced_modality_id)]
            generated = self.generate_modality_only(
                batch_size = len(prompts),
                modality_type = forced_modality_id,
                fixed_modality_shape = default(forced_modality_shape, fixed_modality_shape),
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities
            )
            return [[ModalityItem(mod_key, item)] for item in generated.unbind(0)]

        # build the initial samples - either incrementally from a `PrefilledContext` or from scratch

        forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

        states: list[_SamplingState] = [None] * len(prompts)
        num_prompt_parts: list[int] = [0] * len(prompts)
        first_logits_list: list[Tensor | None] = [None] * len(prompts)

        unprefilled_indices: list[int] = []
        unprefilled_seq_lens: list[int] = []

        for ind, (prompt, ctx) in enumerate(zip(prompts, prefilled_list)):
            if exists(ctx):
                ctx_ext = self.extend_prefill(
                    ctx,
                    prompt,
                    force_modality_at_start = force_modality_at_start,
                    cache_uncond = (cfg_scale != 1.) if exists(ctx.uncond_cache) else False
                )

                sample_copy = list(ctx_ext.sample)
                num_prompt_parts[ind] = len(sample_copy)
                last_part = sample_copy[-1]
                last_token = atleast_1d(last_part[-1]) if is_tensor(last_part) else None

                state = _SamplingState(
                    sample = sample_copy,
                    curr_seq = last_part if is_tensor(last_part) else tensor([self.sos_id], device = device),
                    last_token = last_token,
                    cache = ctx_ext.cache.to(device),
                    uncond_cache = ctx_ext.uncond_cache.to(device) if exists(ctx_ext.uncond_cache) else None,
                    tokens_seen = ctx_ext.tokens_seen,
                    num_past_modalities = ctx_ext.num_past_modalities
                )

                states[ind] = state
                first_logits_list[ind] = ctx_ext.last_logits[0].to(device)
                continue

            sample, forced_modality_id, forced_modality_shape = self.prepare_prompt_sample(
                prompt,
                force_modality_at_start
            )

            num_prompt_parts[ind] = len(sample)  # for slicing off the prompt at the end

            # count the tokens in the sample - and the rotary position collapse of each modality
            # instance (all tokens of a modality share a single position)

            seq_len = 0
            position_collapse = 0
            num_past_modalities = 0

            for part in sample:
                kind, tensor_val, target, _ = self.parse_item(part)

                if kind in ('text', 'discrete'):
                    seq_len += tensor_val.numel()
                    continue

                num_past_modalities += 1

                mod = self.get_modality_info(target)
                axial_shape = tensor_val.shape[1:] if mod.channel_first_latent else tensor_val.shape[:-1]
                modality_len = math.prod(axial_shape)

                seq_len += modality_len
                position_collapse += modality_len - 1

            last_part = sample[-1]
            last_token = atleast_1d(last_part[-1]) if is_tensor(last_part) else None

            state = _SamplingState(
                sample = sample,
                curr_seq = last_part if is_tensor(last_part) else tensor([self.sos_id], device = device),
                last_token = last_token
            )

            # the rotary position of the next token to decode, following `sample_one`'s convention
            # (the modalities in the prompt count as previously decoded, for the time conditioning)

            state.tokens_seen = seq_len - position_collapse
            state.num_past_modalities = num_past_modalities

            states[ind] = state
            unprefilled_indices.append(ind)
            unprefilled_seq_lens.append(seq_len)

        # one batched forward over any un-prefilled prompts - builds their kv caches and gives the
        # logits for the first token of each sample

        if unprefilled_indices:
            unprefilled_states = [states[i] for i in unprefilled_indices]
            max_past_modalities = max((state.num_past_modalities for state in unprefilled_states), default = 0)
            init_times = ones_times(len(unprefilled_states), max_past_modalities, device)

            (embed, _), (init_cache_tensor, _) = self.forward(
                [state.sample for state in unprefilled_states],
                times = init_times,
                return_loss = False,
                return_embed = True,
                decoding_text_or_modality = 'text',
                return_kv_cache = True
            )

            last_pos_idx = tensor([sl - 1 for sl in unprefilled_seq_lens], device = device, dtype = torch.long)
            unprefilled_logits = self.to_text_logits(embed[torch.arange(len(unprefilled_states), device = device), last_pos_idx])

            for local_ind, (global_ind, seq_len) in enumerate(zip(unprefilled_indices, unprefilled_seq_lens)):
                states[global_ind].cache = init_cache_tensor[:, :, local_ind:local_ind + 1, :, :seq_len]
                first_logits_list[global_ind] = unprefilled_logits[local_ind]

        first_logits = stack(first_logits_list, dim = 0)

        def maybe_transition_to_modality(state, last_token_id = None):
            transition = self.get_modality_transition(
                state.curr_seq,
                fixed_modality_shape,
                forced_modality_id,
                forced_modality_shape,
                last_token_id = last_token_id
            )

            if not exists(transition):
                return False

            curr_modality_id, modality_shape = transition

            mod = self.get_modality_info(curr_modality_id)

            state.curr_modality_id = curr_modality_id
            state.modality_shape = modality_shape
            state.modality_length = math.prod(modality_shape)
            state.dim_latent = mod.dim_latent
            state.phase = 'modality'

            return True

        def maybe_transition_to_discrete(state, last_token_id = None):
            transition = get_discrete_modality_transition(
                self,
                state.curr_seq,
                forced_modality_id,
                forced_modality_shape,
                last_token_id = last_token_id
            )

            if not exists(transition):
                return False

            key, shape = transition
            state.curr_discrete_key = key
            state.discrete_tokens = []
            state.discrete_shape = shape
            state.discrete_target_len = math.prod(shape) if exists(shape) else None
            state.needs_finalize_discrete = False
            state.phase = 'discrete'
            return True

        def append_discrete_result(state, dmod):
            sampled_discrete = tensor(state.discrete_tokens, device = device, dtype = torch.long)
            if exists(state.discrete_shape):
                sampled_discrete = sampled_discrete.reshape(*state.discrete_shape)

            state.sample.append((dmod.key, sampled_discrete))

            eod_id = dmod.eod_id
            state.curr_seq = tensor([eod_id], device = device, dtype = torch.long)
            state.sample.append(state.curr_seq)
            state.last_token = tensor([eod_id], device = device, dtype = torch.long)

            state.curr_discrete_key = None
            state.discrete_tokens = None
            state.discrete_shape = None
            state.discrete_target_len = None
            state.needs_finalize_discrete = False
            state.phase = 'done' if state.num_tokens > max_length else 'text'

        def commit_discrete_token(state, token, token_id, pbar = None):
            dmod = self.get_discrete_modality_info(state.curr_discrete_key)
            state.num_tokens += 1

            if exists(pbar):
                pbar.update(1)

            if token_id == dmod.eod_id:
                append_discrete_result(state, dmod)
                return

            state.discrete_tokens.append(token_id - dmod.token_offset)
            state.last_token = token

            if exists(state.discrete_target_len):
                if len(state.discrete_tokens) >= state.discrete_target_len:
                    if state.num_tokens > max_length:
                        append_discrete_result(state, dmod)
                    else:
                        state.needs_finalize_discrete = True
            elif state.num_tokens > max_length:
                append_discrete_result(state, dmod)

        def commit_text_token(state, token, token_id, pbar = None):
            state.curr_seq = cat((state.curr_seq, token))
            state.sample[-1] = state.curr_seq
            state.last_token = token
            state.num_tokens += 1

            if exists(pbar):
                pbar.update(1)

            if token_id == self.eos_id:
                logger.info(f'detecting an end of string token [{self.eos_id}], terminating sampling early')
                state.phase = 'done'
                return

            if state.num_tokens > max_length:
                state.phase = 'done'
                return

            if maybe_transition_to_modality(state, token_id):
                state.needs_commit_last_token = True
                if exists(pbar):
                    pbar.set_description(f'decoding modality [{self.continuous_id_to_key[state.curr_modality_id]}]')
            elif maybe_transition_to_discrete(state, token_id):
                if exists(pbar):
                    pbar.set_description(f'decoding discrete [{state.curr_discrete_key}]')

        # determine if to transition from start (a prompt ending in [som] or [sod])

        for state in states:
            if not maybe_transition_to_modality(state):
                maybe_transition_to_discrete(state)

        ar_init_states = [(ind, state) for ind, state in enumerate(states) if state.phase in ('text', 'discrete')]

        # one batched text decoding step - all samples in the text phase share a single forward pass

        def pad_kv_caches(caches, max_seq_len):
            # right-pad each sample's kv cache (layers, k/v, batch, heads, seq, dim_head) and concat along batch
            return cat([pad_right_at_dim_to(cache, max_seq_len, dim = -2) for cache in caches], dim = 2)

        def kv_padding_mask(cache_seq_lens, max_seq_len, block_lens = None, max_block_len = 1):
            uniform_prefix = all(sl == max_seq_len for sl in cache_seq_lens)
            uniform_block = not exists(block_lens) or all(bl == max_block_len for bl in block_lens)

            if uniform_prefix and uniform_block:
                return None

            prefix_mask = lens_to_mask(tensor(cache_seq_lens, device = device), max_seq_len)

            if exists(block_lens):
                block_mask = lens_to_mask(tensor(block_lens, device = device), max_block_len)
            else:
                block_mask = torch.ones((len(cache_seq_lens), max_block_len), device = device, dtype = torch.bool)

            valid = cat((prefix_mask, block_mask), dim = -1)
            return repeat(valid, 'b j -> b i j', i = max_block_len)

        def slice_kv_cache(new_cache, ind, seq_len, max_seq_len, block_len = 1):
            kv = new_cache[:, :, ind:ind + 1]
            if seq_len == max_seq_len:
                return kv[..., :seq_len + block_len, :]
            return cat((kv[..., :seq_len, :], kv[..., max_seq_len:max_seq_len + block_len, :]), dim = -2)

        def advance_text_cache(group):
            # per-sample cache lengths, and the group's longest

            cache_seq_lens = [size(state.cache, '... [n] d') for state in group]
            max_seq_len = max(cache_seq_lens)

            cache_tensor = pad_kv_caches([state.cache for state in group], max_seq_len)

            # the new token for each sample - the last sampled one

            x = self.text_embed(stack([state.last_token for state in group], dim = 0))

            # each sample sits at its own absolute rotary position

            positions = tensor([state.tokens_seen for state in group], device = device, dtype = torch.long)
            rotary_emb = rearrange(self.rotary_emb(positions), 'b d -> b 1 1 d')

            # each sample only attends to its own real kv cache entries - its own prefix and its own new token

            mask = kv_padding_mask(cache_seq_lens, max_seq_len)

            embed, new_cache = self.transformer(
                x,
                cache = cache_tensor,
                decode_length = 1,
                rotary_emb = rotary_emb,
                attn_mask = mask,
                return_kv_cache = True
            )

            # commit each sample's newly embedded token into its kv cache and advance its rotary position

            for ind, (seq_len, state) in enumerate(zip(cache_seq_lens, group)):
                state.cache = slice_kv_cache(new_cache, ind, seq_len, max_seq_len)
                state.uncond_cache = None
                state.tokens_seen += 1
                state.needs_commit_last_token = False

            return embed

        def commit_ar_token(state, token, token_id, pbar = None):
            if state.phase == 'discrete':
                commit_discrete_token(state, token, token_id, pbar = pbar)
                return

            commit_text_token(state, token, token_id, pbar = pbar)

        # sample first token for all samples starting in text or causal discrete phase in one batched pass

        if ar_init_states:
            indices, group = zip(*ar_init_states)
            init_logits = first_logits[list(indices)]
            sampled, sampled_ids = sample_ar_batch(self, group, init_logits, temperature = text_temperature, min_p = text_min_p)

            # note: `tokens_seen` is not advanced here - the first sampled token only gets its
            # kv cache (and its rotary position) on the first autoregressive decoding step

            for state, token, token_id in zip(group, sampled, sampled_ids):
                commit_ar_token(state, token, token_id)

        def step_ar(group):
            embed = advance_text_cache(group)

            to_finalize = [s for s in group if s.needs_finalize_discrete]
            sample_idx = [i for i, s in enumerate(group) if not s.needs_finalize_discrete]

            if sample_idx:
                to_sample = [group[i] for i in sample_idx]
                step_embed = embed[:, -1] if len(sample_idx) == len(group) else embed[:, -1].index_select(0, tensor(sample_idx, device = device, dtype = torch.long))
                logits = self.to_text_logits(step_embed)
                sampled, sampled_ids = sample_ar_batch(self, to_sample, logits, temperature = text_temperature, min_p = text_min_p)

                for state, token, token_id in zip(to_sample, sampled, sampled_ids):
                    commit_ar_token(state, token, token_id, pbar = pbar)

            for state in to_finalize:
                append_discrete_result(state, self.get_discrete_modality_info(state.curr_discrete_key))

        # one batched modality decoding step - all samples in the modality phase share a single
        # joint odeint trajectory, with one forward pass per ode evaluation (including batched CFG)

        def step_modality(group):
            # commit any newly sampled [som] tokens into the kv cache before attending to them

            to_commit = [state for state in group if state.needs_commit_last_token]

            if to_commit:
                advance_text_cache(to_commit)

            group_batch = len(group)

            mods = [self.get_modality_info(state.curr_modality_id) for state in group]

            # per-sample modalities and caches, and the group's maxima - the joint odeint
            # trajectory spans the max modality length and latent dim across the group

            modality_lengths = [state.modality_length for state in group]
            dim_latents = [state.dim_latent for state in group]
            cache_seq_lens = [size(state.cache, '... [n] d') for state in group]

            max_modality_length = max(modality_lengths)
            max_dim_latent = max(dim_latents)
            max_seq_len = max(cache_seq_lens)

            is_uniform = all(
                state.curr_modality_id == group[0].curr_modality_id and state.modality_shape == group[0].modality_shape
                for state in group
            )

            # precompute axial positional embeddings for any modalities that use them

            pos_embs = [
                mod.pos_emb_mlp(tensor(state.modality_shape, device = device), flatten = True)
                if exists(mod.pos_emb_mlp) else None
                for state, mod in zip(group, mods)
            ]

            # initial noise for the joint odeint state - each sample at its own (length, dim) slice

            noise = torch.zeros((group_batch, max_modality_length, max_dim_latent), device = device)

            for ind, (mod, modality_length, dim_latent) in enumerate(zip(mods, modality_lengths, dim_latents)):
                if exists(init_modality_noise):
                    one_noise = init_modality_noise[:modality_length, :dim_latent]
                else:
                    one_noise = sample_modality_noise(mod.noise_dist, (modality_length, dim_latent), device)

                assert one_noise.shape == (modality_length, dim_latent)

                noise[ind, :modality_length, :dim_latent] = one_noise

            # prepare conditional + unconditional kv caches (batched prefill for CFG)

            cache_tensor = pad_kv_caches([state.cache for state in group], max_seq_len)
            use_cfg = cfg_scale != 1.

            if use_cfg:
                has_valid_uncond_cache = all(
                    exists(state.uncond_cache) and size(state.uncond_cache, '... [n] d') == seq_len
                    for state, seq_len in zip(group, cache_seq_lens)
                )

                if has_valid_uncond_cache:
                    uncond_cache_batch = pad_kv_caches([state.uncond_cache for state in group], max_seq_len)
                else:
                    uncond_histories = [
                        [null_text_tokens(item, self.null_text_id) for item in state.sample]
                        for state in group
                    ]
                    max_uncond_past = max((state.num_past_modalities for state in group), default = 0)

                    _, (uncond_cache_batch, _) = self.forward(
                        uncond_histories,
                        times = ones_times(group_batch, max_uncond_past, device),
                        return_loss = False,
                        return_kv_cache = True,
                        return_embed = True,
                        decoding_text_or_modality = 'modality'
                    )

                joint_cache = cat((cache_tensor, uncond_cache_batch), dim = 2)
            else:
                joint_cache = cache_tensor

            # batch structure - constant across all ode evaluations

            positions = tensor([state.tokens_seen for state in group], device = device, dtype = torch.long)
            rotary_emb = repeat(self.rotary_emb(positions), 'b d -> b 1 l d', l = max_modality_length)
            mask = kv_padding_mask(cache_seq_lens, max_seq_len, modality_lengths, max_modality_length)

            joint_rotary = repeat(rotary_emb, 'b ... -> (2 b) ...') if use_cfg else rotary_emb
            joint_mask = repeat(mask, 'b ... -> (2 b) ...') if (use_cfg and exists(mask)) else mask

            def project_to_model(mod, latent, m_shape):
                b = size(latent, '[b] ...')
                latent = latent.reshape(b, *m_shape, mod.dim_latent)
                if mod.channel_first_latent:
                    latent = rearrange(latent, 'b ... d -> b d ...')
                return mod.latent_to_model(latent).reshape(b, -1, self.dim)

            def project_to_latent(mod, embed, m_shape):
                b = size(embed, '[b] ...')
                out = mod.model_to_latent(embed.reshape(b, *m_shape, self.dim))
                if mod.channel_first_latent:
                    out = rearrange(out, 'b d ... -> b ... d')
                return out.reshape(b, -1, mod.dim_latent)

            def embed_modality_batch(latents):
                if is_uniform:
                    raw = project_to_model(mods[0], latents, group[0].modality_shape)
                    x = (raw + pos_embs[0]) if exists(pos_embs[0]) else raw
                    return x, raw

                x = torch.zeros((group_batch, max_modality_length, self.dim), device = device)
                raw_out = torch.zeros_like(x) if self.model_output_clean else None

                for ind, (modality_length, dim_latent, state, mod, pos_emb) in enumerate(zip(modality_lengths, dim_latents, group, mods, pos_embs)):
                    raw = project_to_model(mod, latents[ind:ind + 1, :modality_length, :dim_latent], state.modality_shape)[0]
                    if exists(raw_out):
                        raw_out[ind, :modality_length] = raw
                    x[ind, :modality_length] = (raw + pos_emb) if exists(pos_emb) else raw

                return x, raw_out

            def parse_flows(embed, raw_proj, step_times):
                if self.model_output_clean:
                    embed = (embed - raw_proj) / (1. - step_times).clamp_min(self.eps)

                if is_uniform:
                    return project_to_latent(mods[0], embed, group[0].modality_shape)

                flows = torch.zeros((group_batch, max_modality_length, max_dim_latent), device = device)

                for ind, (modality_length, dim_latent, state, mod) in enumerate(zip(modality_lengths, dim_latents, group, mods)):
                    flows[ind, :modality_length, :dim_latent] = project_to_latent(mod, embed[ind:ind + 1, :modality_length], state.modality_shape)[0]

                return flows

            def ode_step_fn(step_times, denoised):
                x, raw_proj = embed_modality_batch(denoised)

                embed = self.transformer(
                    repeat(x, 'b ... -> (2 b) ...') if use_cfg else x,
                    times = step_times,
                    cache = joint_cache,
                    decode_length = max_modality_length,
                    rotary_emb = joint_rotary,
                    attn_mask = joint_mask,
                    is_any_modality = True
                )

                if not use_cfg:
                    return parse_flows(embed, raw_proj, step_times)

                embed_cond, embed_uncond = embed.chunk(2, dim = 0)
                cond_flows = parse_flows(embed_cond, raw_proj, step_times)
                uncond_flows = parse_flows(embed_uncond, raw_proj, step_times)

                return uncond_flows + cfg_scale * (cond_flows - uncond_flows)

            times = torch.linspace(0, 1, modality_steps, device = device)

            trajectory = self.odeint_fn(ode_step_fn, noise, times)

            final = trajectory[-1]

            # commit the final sampled modalities (at t = commit_context_time, default 1.0 clean) into the kv cache

            if commit_context_time < 1.:
                commit_noise = torch.zeros_like(final)
                for ind, (mod, modality_length, dim_latent) in enumerate(zip(mods, modality_lengths, dim_latents)):
                    commit_noise[ind, :modality_length, :dim_latent] = sample_modality_noise(
                        mod.noise_dist, (modality_length, dim_latent), device, final.dtype
                    )
                commit_final = torch.lerp(commit_noise, final, commit_context_time)
            else:
                commit_final = final

            final_x, _ = embed_modality_batch(commit_final)
            final_t = tensor(commit_context_time, device = device)

            _, new_kv_cache = self.transformer(
                final_x,
                times = final_t,
                cache = cache_tensor,
                decode_length = max_modality_length,
                rotary_emb = rotary_emb,
                attn_mask = mask,
                is_any_modality = True,
                return_kv_cache = True
            )

            # commit the final kv cache, append the sampled modality and the [eom] token

            for ind, (seq_len, modality_length, state, mod) in enumerate(zip(cache_seq_lens, modality_lengths, group, mods)):
                state.cache = slice_kv_cache(new_kv_cache, ind, seq_len, max_seq_len, modality_length)
                state.uncond_cache = None

                sampled_modality = final[ind, :modality_length, :state.dim_latent]

                if mod.channel_first_latent:
                    sampled_modality = rearrange(sampled_modality.reshape(*state.modality_shape, state.dim_latent), '... d -> d ...')
                else:
                    sampled_modality = sampled_modality.reshape(*state.modality_shape, state.dim_latent)

                state.sample.append((self.continuous_id_to_key[state.curr_modality_id], sampled_modality))

                eom_id = mod.eom_id
                state.curr_seq = tensor([eom_id], device = device)
                state.sample.append(state.curr_seq)
                state.last_token = tensor([eom_id], device = device)
                state.tokens_seen += 1
                state.num_tokens += modality_length
                state.num_past_modalities += 1
                state.phase = 'text'

                if state.num_tokens > max_length:
                    state.phase = 'done'

                pbar.update(modality_length)

        # phase-grouped scheduling - all samples in the same phase share a forward pass

        with tqdm(total = len(states) * max_length) as pbar:
            while not all(state.phase == 'done' for state in states):
                ar_group = [state for state in states if state.phase in ('text', 'discrete')]

                while ar_group:
                    pbar.set_description('decoding tokens')
                    step_ar(ar_group)
                    ar_group = [state for state in ar_group if state.phase in ('text', 'discrete')]

                modality_group = [state for state in states if state.phase == 'modality']

                while modality_group:
                    step_modality(modality_group)
                    modality_group = [state for state in modality_group if state.phase == 'modality']

        for state in states:
            logger.info(f'sampling stopped at length: {state.num_tokens} / {max_length}')

        samples = [state.sample for state in states]

        if return_without_prompt:
            samples = [
                [part for part in sample[num_prompt_parts:] if not is_tensor(part)]
                for sample, num_prompt_parts in zip(samples, num_prompt_parts)
            ]

        samples = self.denormalize_modalities(samples)

        if return_unprocessed_modalities:
            return to_named_modality_items(samples)

        return self.decode_modalities(samples)

    def mask_padding_tokens(self, text: Tensor) -> Tensor:
        mask = (text == -1) if self.ignore_index == -1 else ((text == -1) | (text == self.ignore_index))
        return text.masked_fill(mask, 0)

    @typecheck
    def forward_text(
        self,
        text: Int['b n'],
        return_loss = True,
        return_embed = False,
        cache: Tensor | tuple[Tensor, int] | None = None,
        return_hiddens = False,
        return_kv_cache = False,
        return_times = False,
        stop_at_layer: int | None = None
    ) -> (
        Scalar |
        Float['b n d'] |
        tuple[Any, ...]
    ):

        device = self.device
        text = text.to(device)

        if return_loss:
            text, labels = text[:, :-1], text[:, 1:]

        # embed text

        tokens = self.text_embed(self.mask_padding_tokens(text))

        # handle cache and tokens_seen

        raw_cache, tokens_seen = default(cache, (None, 0))

        # rotary

        seq_len = size(tokens, 'b [n] d')

        pos = torch.arange(tokens_seen, tokens_seen + seq_len, device = device)

        rotary_emb = self.rotary_emb(pos)

        # attention

        need_hiddens = return_hiddens or exists(stop_at_layer)

        transformer_out = self.transformer(
            tokens,
            rotary_emb = rotary_emb,
            causal_mask = True,
            cache = raw_cache,
            decode_length = seq_len if exists(raw_cache) else None,
            return_kv_cache = return_kv_cache,
            return_hiddens = need_hiddens,
            stop_at_layer = stop_at_layer
        )

        embed, hiddens, raw_kv = unpack_transformer_out(transformer_out, need_hiddens, return_kv_cache)
        kv_cache = (raw_kv, tokens_seen + seq_len) if return_kv_cache else None

        if exists(stop_at_layer):
            return self.zero, hiddens

        # text unembedding

        logits = self.to_text_logits(embed) if (return_loss or not return_embed) else None

        if not return_loss:
            return pack_optional(
                embed if return_embed else logits,
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, None)
            )

        logits = logits.masked_fill(~self.text_only_logits_mask, max_neg_value(logits))

        loss = F.cross_entropy(
            rearrange(logits, 'b n l -> b l n'),
            labels,
            ignore_index = self.ignore_index
        )

        return pack_optional(
            loss,
            (return_hiddens, hiddens),
            (return_times, None)
        )

    @torch.no_grad()
    @temp_eval
    @typecheck
    def generate_text_only(
        self,
        prompt: Int['b n'],
        seq_len: int,
        temperature = 1.0,
        min_p = 0.1,
        cache_kv = True
    ) -> Int['b no']:

        prompt = prompt.to(self.device)
        prompt_seq_len, out = size(prompt, 'b [n]'), prompt.clone()
        sample_num_times = max(0, seq_len - prompt_seq_len)

        curr_out = out
        cache = None

        for _ in tqdm(range(sample_num_times)):
            if cache_kv:
                logits, cache = self.forward_text(curr_out, return_loss = False, return_kv_cache = True, cache = cache)
            else:
                logits = self.forward_text(curr_out, return_loss = False)

            logits = logits[:, -1]
            logits = logits.masked_fill(~self.text_only_logits_mask, max_neg_value(logits))

            if temperature == 0.:
                sample = logits.argmax(dim = -1, keepdim = True)
            else:
                logits = min_p_filter(logits / temperature, min_p = min_p)
                sample = gumbel_sample(logits, dim = -1)

            out = cat((out, sample), dim = -1)
            curr_out = sample if cache_kv else out

        return out[..., prompt_seq_len:]

    @typecheck
    def forward_modality(
        self,
        modalities: Float['b ...'],
        times: Scalar | Float['b'] | None = None,
        modality_type: ModalityKey | None = None,
        encode_modality: bool = True,
        velocity_consistency_ema_model: Transfusion | None = None,
        velocity_consistency_delta_time = 1e-5,
        return_loss = True,
        return_loss_breakdown = False,
        return_hiddens = False,
        return_times = False,
        stop_at_layer: int | None = None
    ) -> Scalar | Float['b ...'] | tuple[Any, ...]:
        requires_velocity_consistency = exists(velocity_consistency_ema_model)

        modalities = modalities.to(self.device)
        orig_modalities = modalities

        if self.num_modalities > 1:
            assert exists(modality_type), '`modality_type` must be explicitly passed in on forward when training on greater than 1 modality'

        modality_id = self.resolve_continuous_modality_id(modality_type)

        mod = self.get_modality_info(modality_id)

        # maybe modality encode

        if encode_modality and exists(mod.encoder):
            with torch.no_grad():
                mod.encoder.eval()
                modalities = mod.encoder(modalities).detach()

        if encode_modality and exists(mod.normalizer):
            modalities = apply_latent_normalizer(
                mod.normalizer,
                modalities,
                mod.channel_first_latent,
                batched = True,
                update = self.training and return_loss
            )

        # shapes and device

        tokens = modalities

        batch, device = size(tokens, '[b] ...'), tokens.device

        # times

        if not exists(times):
            times = sample_modality_times(mod.time_dist, (batch,), device)

        if return_loss:

            if requires_velocity_consistency:
                times = times * (1. - velocity_consistency_delta_time) # make sure times are max of 1. - small delta, for velocity consistency

            padded_times = append_dims(times, tokens.ndim - 1)

            noise = sample_modality_noise_like(mod.noise_dist, tokens, channel_first = mod.channel_first_latent, batched = True)

            noised_tokens = padded_times * tokens + (1. - padded_times) * noise

            flow = tokens - noise

        else:
            noised_tokens = tokens

        # save the noised and times

        model_output_to_flow = identity

        if self.model_output_clean:
            model_output_to_flow = get_model_output_to_flow_fn(noised_tokens, times, self.eps)

        # from latent to model tokens

        noised_tokens = mod.latent_to_model(noised_tokens)

        # axial positions

        if mod.add_pos_emb:
            assert exists(mod.num_dim), f'modality_num_dim must be set for modality {modality_type} if further injecting axial positional embedding'

            _, *axial_dims, _ = noised_tokens.shape

            assert len(axial_dims) == mod.num_dim, f'received modalities of ndim {len(axial_dims)} but expected {mod.num_dim}'

        # maybe transform

        noised_tokens, inverse_pack_axial_dims = pack_with_inverse(noised_tokens, 'b * d')

        # maybe add axial pos emb

        if mod.add_pos_emb:
            axial_pos_emb = mod.pos_emb_mlp(tensor(axial_dims), flatten = True)
            noised_tokens = noised_tokens + axial_pos_emb

        # attention

        need_hiddens = return_hiddens or exists(stop_at_layer)

        transformer_out = self.transformer(
            noised_tokens,
            times = times,
            modality_only = True,
            return_hiddens = need_hiddens,
            stop_at_layer = stop_at_layer
        )

        embed, hiddens, _ = unpack_transformer_out(transformer_out, need_hiddens, False)

        if exists(stop_at_layer):
            return self.zero, hiddens

        embed = inverse_pack_axial_dims(embed)

        model_output = mod.model_to_latent(embed)

        pred_flow = model_output_to_flow(model_output)

        if not return_loss:
            return pack_optional(
                pred_flow,
                (return_hiddens, hiddens),
                (return_times, times)
            )

        # flow loss

        flow_loss = F.mse_loss(pred_flow, flow)

        # maybe velocity consistency loss

        velocity_loss = self.zero

        if requires_velocity_consistency:

            with torch.no_grad():
                delta_times = (times + velocity_consistency_delta_time).clamp(max = 1.)
                padded_delta_times = append_dims(delta_times, tokens.ndim - 1)
                noised_with_delta = padded_delta_times * tokens + (1. - padded_delta_times) * noise

                flow_with_delta_time = velocity_consistency_ema_model.forward_modality(
                    modalities = noised_with_delta,
                    modality_type = modality_type,
                    times = delta_times,
                    encode_modality = False, # modality already encoded
                    return_loss = False
                )

            velocity_loss = F.mse_loss(pred_flow, flow_with_delta_time)

        # maybe recon loss

        recon_loss = self.zero

        if self.has_recon_loss:
            assert encode_modality

            recon = noise + pred_flow * (1. - padded_times)

            if exists(mod.decoder):
                with torch.no_grad():
                    mod.decoder.eval()
                    recon = mod.decoder(recon)

            recon_loss = F.mse_loss(
                recon,
                orig_modalities
            )

        # total loss

        total_loss = (
            flow_loss +
            velocity_loss * self.velocity_consistency_loss_weight +
            recon_loss * self.reconstruction_loss_weight
        )

        return pack_optional(
            total_loss,
            (return_loss_breakdown, (flow_loss, velocity_loss, recon_loss)),
            (return_hiddens, hiddens),
            (return_times, times)
        )

    @torch.no_grad()
    @temp_eval
    @typecheck
    def generate_modality_only(
        self,
        batch_size: int = 1,
        modality_type: ModalityKey | None = None,
        fixed_modality_shape: tuple[int, ...] | None = None,
        modality_steps = 16,
        return_unprocessed_modalities = False
    ) -> Tensor:

        device = self.device

        if self.num_modalities > 1:
            assert exists(modality_type), '`modality_type` must be explicitly passed in on forward when training on greater than 1 modality'

        modality_id = self.resolve_continuous_modality_id(modality_type)
        mod = self.get_modality_info(modality_id)

        modality_shape = default(fixed_modality_shape, mod.default_shape)

        assert exists(modality_shape)

        noise = sample_modality_noise(mod.noise_dist, (batch_size, *modality_shape, mod.dim_latent), device)

        if mod.channel_first_latent:
            noise = rearrange(noise, 'b ... d -> b d ...')

        def ode_step_fn(step_times, denoised):

            step_times = repeat(step_times, ' -> b', b = batch_size)

            flow = self.forward_modality(
                denoised,
                times = step_times,
                modality_type = modality_type,
                encode_modality = False,
                return_loss = False
            )

            return flow

        times = torch.linspace(0., 1., modality_steps, device = device)
        trajectory = self.odeint_fn(ode_step_fn, noise, times)

        # add the sampled modality tokens

        sampled_modality = apply_latent_normalizer(
            mod.normalizer,
            trajectory[-1],
            mod.channel_first_latent,
            batched = True,
            denormalize = True
        )

        # decode

        if not return_unprocessed_modalities and exists(mod.decoder):
            sampled_modality = mod.decoder(sampled_modality)

        return sampled_modality

    @typecheck
    def forward_discrete(
        self,
        modalities: Int['b ...'] | Float['b ...'],
        *,
        modality_type: ModalityKey,
        encode_modality: bool = True,
        return_loss = True,
        return_embed = False,
        cache: Tensor | tuple[Tensor, int] | None = None,
        return_hiddens = False,
        return_kv_cache = False,
        return_times = False,
        stop_at_layer: int | None = None
    ) -> (
        Scalar |
        Float['b n _'] |
        tuple[Any, ...]
    ):
        device = self.device
        dmod = self.get_discrete_modality_info(modality_type)
        tokens = modalities.to(device)

        if encode_modality and exists(dmod.encoder):
            with torch.no_grad():
                dmod.encoder.eval()
                tokens = dmod.encoder(tokens).detach()

        tokens = validate_discrete_tokens(tokens, dmod, has_batch_dim = True)

        batch = tokens.shape[0]
        seq = rearrange(tokens, 'b ... -> b (...)').long() + dmod.token_offset

        if return_loss:
            sod = torch.full((batch, 1), dmod.sod_id, device = device, dtype = torch.long)
            eod = torch.full((batch, 1), dmod.eod_id, device = device, dtype = torch.long)
            seq = cat((sod, seq, eod), dim = -1)
            seq, labels = seq[:, :-1], seq[:, 1:]

        # embed discrete tokens

        embed_tokens = self.text_embed(self.mask_padding_tokens(seq))

        # handle cache and tokens_seen

        raw_cache, tokens_seen = default(cache, (None, 0))

        # rotary

        seq_len = size(embed_tokens, 'b [n] d')
        pos = torch.arange(tokens_seen, tokens_seen + seq_len, device = device)
        rotary_emb = self.rotary_emb(pos)

        # attention

        need_hiddens = return_hiddens or exists(stop_at_layer)

        transformer_out = self.transformer(
            embed_tokens,
            rotary_emb = rotary_emb,
            causal_mask = True,
            cache = raw_cache,
            decode_length = seq_len if exists(raw_cache) else None,
            return_kv_cache = return_kv_cache,
            return_hiddens = need_hiddens,
            stop_at_layer = stop_at_layer
        )

        embed, hiddens, raw_kv = unpack_transformer_out(transformer_out, need_hiddens, return_kv_cache)
        kv_cache = (raw_kv, tokens_seen + seq_len) if return_kv_cache else None

        if exists(stop_at_layer):
            return self.zero, hiddens

        # logits

        logits = self.to_text_logits(embed) if (return_loss or not return_embed) else None

        if not return_loss:
            return pack_optional(
                embed if return_embed else logits,
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, None)
            )

        loss = F.cross_entropy(
            rearrange(logits, 'b n l -> b l n'),
            labels,
            ignore_index = self.ignore_index
        ) * dmod.loss_weight

        return pack_optional(
            loss,
            (return_hiddens, hiddens),
            (return_times, None)
        )

    @typecheck
    def forward(
        self,
        modalities: (
            list[ModalitySample] |
            Int['b ...'] |
            Float['b ...']
        ),
        times: Float['b m'] | Float['b'] | None = None,
        num_modalities_to_times_fn: Callable[[Int['b']], Float['b m']] | None = None, # allows a researcher to customize the times (noise level) based on the modality lengths in a given sample
        modality_type: ModalityKey | None = None,
        cache: Tensor | tuple[Tensor, int] | None = None,
        decode_length: int | None = None,
        decoding_text_or_modality: Literal['text', 'modality'] | None = None,
        velocity_consistency_ema_model: Transfusion | EMA | None = None,
        velocity_consistency_delta_time = 1e-3,
        return_only_pred_flows = False,
        return_loss = True,
        return_breakdown = False,
        return_embed = False,
        return_hiddens = False,
        return_kv_cache = False,
        return_times = False,
        prob_uncond: float | None = None,
        block_causal: bool | None = None,
        stop_at_layer: int | None = None,
        already_lowered: bool = False
    ) -> (
        Float['b ...'] |
        tuple[Float['b _ l'], Any] |
        tuple[Float['b _ l'], Any, Any] |
        tuple[Float['b _ d'], GetPredFlows] |
        tuple[tuple[Float['b _ _'], GetPredFlows], Any] |
        tuple[tuple[Float['b _ _'], GetPredFlows], Any, Any] |
        Scalar |
        tuple[Scalar, Any] |
        tuple[Scalar, Any, Any] |
        tuple[Scalar, Any, Any, Any] |
        list[Float['b _ _']] |
        list[list[Tensor]] |
        tuple[Any, ...]
    ):

        # handle ema model being passed in for velocity consistency loss

        if isinstance(velocity_consistency_ema_model, EMA):
            assert isinstance(velocity_consistency_ema_model.ema_model, Transfusion)
            velocity_consistency_ema_model = velocity_consistency_ema_model.ema_model

        is_decoding = exists(decoding_text_or_modality)
        need_velocity_matching = not is_decoding and exists(velocity_consistency_ema_model)
        return_loss &= not (return_embed or is_decoding)

        # single-modality tensor fast paths

        if is_tensor(modalities):
            tensor_kind = (
                self.resolve_modality_key(modality_type)[0]
                if exists(modality_type) else
                ('text' if is_int_tensor(modalities) else 'continuous')
            )

            shared_kwargs = dict(
                return_loss = return_loss,
                return_embed = return_embed,
                cache = cache,
                return_hiddens = return_hiddens,
                return_kv_cache = return_kv_cache,
                return_times = return_times,
                stop_at_layer = stop_at_layer
            )

            if tensor_kind == 'discrete':
                return self.forward_discrete(modalities, modality_type = modality_type, **shared_kwargs)

            if tensor_kind == 'text':
                return self.forward_text(modalities, **shared_kwargs)

            return self.forward_modality(
                modalities,
                times = times,
                modality_type = modality_type,
                velocity_consistency_ema_model = velocity_consistency_ema_model,
                velocity_consistency_delta_time = velocity_consistency_delta_time,
                return_loss = return_loss,
                return_loss_breakdown = return_breakdown,
                return_hiddens = return_hiddens,
                return_times = return_times,
                stop_at_layer = stop_at_layer
            )

        # lower unified modality keys: remap external continuous keys -> internal slots 0..C-1
        # and encode / frame discrete modalities into shifted token spans

        if isinstance(modalities, list) and not already_lowered:
            modalities = lower_modalities(
                self,
                modalities,
                run_encoders = not is_decoding,
                frame = not return_embed
            )

        batch = len(modalities)
        device = self.device
        prob_uncond = default(prob_uncond, self.prob_uncond)
        need_axial_pos_emb = any(self.add_pos_emb)
        use_compiled = self.modality_processing != 'naive' and isinstance(modalities, list)
        use_block_causal = default(block_causal, self.block_causal) and return_loss

        prep = plan = None
        attn_mask = block_mask = None
        noisy_len = 0
        bc_row_end = bc_block_id = None
        clean_is_any_modality = None

        if use_compiled:
            velocity_modalities = modalities

            prep = run_compiled_forward_prep(
                modalities,
                times,
                num_modalities_to_times_fn,
                self,
                device,
                strategy = self.modality_processing,
                prepend_sos_eos = return_loss or need_velocity_matching,
                return_loss = return_loss,
                return_embed = return_embed,
                need_axial_pos_emb = need_axial_pos_emb,
                run_encoders = not is_decoding,
                prob_uncond = prob_uncond,
                need_velocity_matching = need_velocity_matching,
                velocity_consistency_delta_time = velocity_consistency_delta_time,
                block_causal = use_block_causal
            )

            plan = prep.plan
            tokens = prep.tokens
            times = prep.times
            orig_times = prep.orig_times
            times_cond = prep.times_cond
            is_any_modality = plan.is_any_modality
            excluded_spans = prep.excluded_spans
            total_tokens = plan.total_tokens
            modality_positions = None
        else:
            tensor_ = partial(tensor, device = device)

            # save a copy for ema model for velocity matching, before sos / eos and cfg are added

            velocity_modalities = modalities

            if need_velocity_matching and isinstance(velocity_modalities, list):
                velocity_modalities = [modality.copy() for modality in velocity_modalities]

            # defensively shallow copy out inner lists to prevent in-place mutation of user input
            if isinstance(modalities, list):
                modalities = [list(batch) if isinstance(batch, list) else batch for batch in modalities]

            # add "sentence" start and end tokens when training

            if return_loss or need_velocity_matching:
                if isinstance(modalities, list):
                    for i, modality in enumerate(modalities):
                        modalities[i] = [
                            tensor_([self.sos_id]),
                            *modality,
                            tensor_([self.eos_id])
                        ]

            # classifier free guidance

            if self.training and prob_uncond > 0 and isinstance(modalities, list):
                rand_mask = torch.rand(len(modalities), device = device) < prob_uncond

                modalities = [
                    [null_text_tokens(item, self.null_text_id) for item in sample] if is_uncond else sample
                    for sample, is_uncond in zip(modalities, rand_mask)
                ]

            # standardize modalities to be tuple - type 0 modality is implicit if not given
            # also store modality lengths for determining noising times

            num_modalities = []
            mod_types_per_sample = []
            withheld_mod_coords = []

            for batch_index, batch_modalities in enumerate(modalities):
                batch_num_modalities = 0
                batch_mod_types = []

                for ind, modality in enumerate(batch_modalities):
                    parsed = parse_modality_item(modality)

                    if parsed.kind != 'modality':
                        continue

                    weight, not_attended = normalize_item_spec(parsed.loss_weight)

                    if is_withheld(weight, not_attended):
                        withheld_mod_coords.append((batch_index, batch_num_modalities))

                    # standardize bare float tensors to a type 0 modality tuple

                    if not isinstance(modality, tuple):
                        modality = (parsed.modality_type, parsed.tensor)
                        batch_modalities[ind] = modality

                    batch_mod_types.append(parsed.modality_type)
                    batch_num_modalities += 1

                num_modalities.append(batch_num_modalities)
                mod_types_per_sample.append(batch_mod_types)

            num_modalities = tensor_(num_modalities)

            # determine the times

            using_default_times = not exists(times) and not exists(num_modalities_to_times_fn)

            if not exists(times):
                if is_empty(num_modalities) or num_modalities.amax().item() == 0:
                    times = torch.empty((batch, 0), device = device, dtype = torch.float)
                elif using_default_times and self.has_custom_time_dist:
                    times = sample_batch_modality_times(
                        mod_types_per_sample, num_modalities, self, device, block_causal = use_block_causal
                    )
                else:
                    default_time_fn = random_modality_length_to_time_fn if use_block_causal else default_modality_length_to_time_fn
                    num_modalities_to_times_fn = default(num_modalities_to_times_fn, default_time_fn)

                    if exists(num_modalities_to_times_fn):
                        times = num_modalities_to_times_fn(num_modalities)

            times = times.to(device)

            # if needs velocity matching, make sure times are in the range of 0 - (1. - <velocity consistency delta time>)

            orig_times = None
            if need_velocity_matching:
                orig_times = times.clone()
                times = times * (1. - velocity_consistency_delta_time)

            clean_coords = withheld_mod_coords if (using_default_times and withheld_mod_coords) else None
            times, orig_times = apply_clean_context_times(times, orig_times, clean_coords, velocity_consistency_delta_time)

            context_times = sample_context_times(
                batch, times.shape[-1], self.block_causal_context_noise,
                withheld_mod_coords, device, self.training,
                clean_prob = self.block_causal_context_clean_prob
            ) if use_block_causal else None

            # process list of text and modalities interspersed with one another

            modalities = tree_map_tensor_to_device(modalities, device)

            # for all modalities, batch process same shaped modalities of the same type

            if not is_decoding:
                for mod in self.get_all_modality_info():
                    if exists(mod.encoder):
                        with torch.no_grad():
                            mod.encoder.eval()
                            modalities = apply_fn_modality_type(mod.encoder, modalities, modality_type = mod.modality_type)

                    if exists(mod.normalizer):
                        norm_fn = partial(
                            apply_latent_normalizer,
                            mod.normalizer,
                            channel_first = mod.channel_first_latent,
                            batched = True,
                            update = self.training and return_loss
                        )
                        modalities = apply_fn_modality_type(norm_fn, modalities, modality_type = mod.modality_type)

            # process the whole batch of interspersed text + modalities in batched ops
            # (strategy chosen via `modality_processing`, see `PROCESSING_STRATEGIES`)

            process_modality_batch_fn = get_processing_strategy(self.modality_processing)

            (
                text,
                modality_tokens,
                modality_positions,
                modality_pos_emb,
                flows,
                get_pred_flows,
                get_recon_losses,
                pos_emb_max_axial_dims,
                total_tokens,
                loss_weights,
                excluded_spans,
                flow_weights,
                noisy_tokens,
                noisy_pos_emb,
                noisy_blocks
            ) = process_modality_batch_fn(
                modalities,
                times,
                self,
                need_axial_pos_emb = need_axial_pos_emb,
                return_loss = return_loss,
                return_embed = return_embed,
                block_causal = use_block_causal,
                context_times = context_times
            )

            # handle modality positional embedding - lazy evaluation from factorized positional embedding of maximum axial dims

            if need_axial_pos_emb:
                modality_pos_emb = evaluate_modality_pos_emb(modality_pos_emb, pos_emb_max_axial_dims, self, self.dim, device)

                if exists(noisy_pos_emb):
                    noisy_pos_emb = evaluate_modality_pos_emb(noisy_pos_emb, pos_emb_max_axial_dims, self, self.dim, device)

            # handle training mode and removal of last token

            if return_loss:
                modality_tokens = modality_tokens[:, :-1]

                if need_axial_pos_emb:
                    modality_pos_emb = modality_pos_emb[:, :-1]

            # if returning loss, split text for next token prediction

            if return_loss:
                text, text_labels = text[:, :-1], text[:, 1:]

                if exists(loss_weights):
                    # align the weights with the labels: labels[i] is the token at buffer position i + 1

                    text_weights = loss_weights[:, 1:]
                else:
                    text_weights = None

            # derive is_modality mask for flow on the right tokens + flow loss

            batch, seq_len, device = *text.shape, text.device

            assert len(modality_positions) == batch

            if isinstance(modality_positions, list):
                modality_positions = modality_positions_to_tensor(modality_positions, device = device)

            if modality_positions.shape[-1] == 2: # Int['b m 2'] -> Int['b m 3'] if type is not given (one modality)
                modality_positions = pad_left_at_dim(modality_positions, 1, dim = -1)

            # for now use dummy padding modality position info if empty (all zeros)

            if modality_positions.numel() == 0:
                modality_positions = pad_right_at_dim(modality_positions, 1, dim = -2)

            # sort the modalities tensor and sanitize, readying for noising of modalities

            modality_positions, sorted_indices = order_modality_positions_by_seq_offset(modality_positions)

            if self.num_modalities == 0:
                is_modalities = torch.empty((batch, 0, modality_positions.shape[1], seq_len), device = device, dtype = torch.bool)
                is_any_modality = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)
            else:
                is_modalities = modality_positions_to_is_modality_mask(seq_len, modality_positions, num_modalities = self.num_modalities, device = device)
                is_any_modality = reduce(is_modalities, 'b t m n -> b n', 'any')

            clean_is_any_modality = is_any_modality

            # embed text

            text_tokens = self.text_embed(self.mask_padding_tokens(text))

            # maybe add the axial positional embedding

            if need_axial_pos_emb:
                modality_tokens = modality_tokens + modality_pos_emb

            # intersperse the modalities with the text for the joint transformer + flow system

            tokens = einx.where('b n, b n d, b n d', is_any_modality, modality_tokens, text_tokens)

            # times

            if use_block_causal and not exists(context_times):
                times_cond = is_any_modality.to(times.dtype)
            else:
                clean_times = context_times if use_block_causal else times
                if clean_times.shape[-1] == 0 or self.num_modalities == 0:
                    times_cond = torch.zeros((batch, seq_len), device = device, dtype = clean_times.dtype)
                else:
                    times_per_token = einsum(is_modalities.float(), clean_times, 'b t m n, b m -> b t n')
                    times_cond = reduce(times_per_token, 'b t n -> b n', 'sum')

            if use_block_causal and exists(noisy_tokens) and noisy_tokens.shape[1] > 0:
                if need_axial_pos_emb and exists(noisy_pos_emb):
                    noisy_tokens = noisy_tokens + noisy_pos_emb

                noisy_len = noisy_tokens.shape[1]
                bc_row_end, bc_block_id, noisy_times_cond, noisy_is_valid = build_block_causal_naive_meta(
                    seq_len, noisy_len, modality_positions, noisy_blocks, times
                )

                tokens = cat((tokens, noisy_tokens), dim = 1)
                times_cond = cat((times_cond, noisy_times_cond), dim = 1)
                is_any_modality = cat((is_any_modality, noisy_is_valid), dim = 1)

        # take care of cache

        raw_cache, tokens_seen = default(cache, (None, 0))
        is_any_modality_when_decoding = None

        if exists(raw_cache):
            assert exists(decode_length), '`decode_length` must be passed in on forward for modality sampling. think of a cleaner way on some future date'
            assert exists(decoding_text_or_modality)

            if decoding_text_or_modality == 'text':
                decode_length = 1
            elif use_compiled and plan.last_modality_proj_length > 0:
                decode_length = plan.last_modality_proj_length

            is_any_modality_when_decoding = decoding_text_or_modality == 'modality'
            modality_positions = None

        elif decoding_text_or_modality == 'modality':
            # first modality decode with no cache - the transformer's own fallback mask is
            # hardcoded to `num_modalities = 1` and would be all zeros for any modality type
            # beyond 0

            is_any_modality_when_decoding = is_any_modality

        # derive rotary positions & cached attention mask

        if exists(raw_cache):
            if is_any_modality_when_decoding:
                # all tokens in a modality instance share the exact same rotary position

                rotary_positions = torch.full((decode_length,), tokens_seen, device = device, dtype = torch.long)
                next_tokens_seen = tokens_seen + 1
            else:
                rotary_positions = torch.arange(tokens_seen, tokens_seen + decode_length, device = device)
                next_tokens_seen = tokens_seen + decode_length

            rotary_emb = self.rotary_emb(rotary_positions)
            if rotary_emb.ndim == 3:
                rotary_emb = rotary_emb.unsqueeze(1)
        elif use_compiled:
            rotary_emb = plan.get_rotary_emb(self.rotary_emb, tokens_seen)
            next_tokens_seen = plan.max_rotary_pos_plus_one + tokens_seen

            if tokens.is_cuda and self.transformer.use_flex_attn:
                bm_key = (plan.attn_mask_base_key, prep.excluded_key)
                is_bc = plan.block_causal and plan.noisy_len > 0
                total_len = plan.seq_len + plan.noisy_len if is_bc else plan.seq_len

                def build_block_mask():
                    with cached_tensor_context():
                        mask_mod = (
                            block_causal_attn_mask(
                                plan.bc_clean_row_end,
                                plan.bc_noisy_block_id,
                                is_excluded = excluded_spans_to_mask(excluded_spans, plan.seq_len, plan.noisy_len)
                            )
                            if is_bc else
                            row_end_attn_mask(
                                plan.attn_row_end,
                                is_excluded = excluded_spans_to_mask(excluded_spans, plan.seq_len, 0)
                            )
                        )
                        return create_block_mask(
                            mask_mod,
                            B = plan.batch,
                            H = None,
                            Q_LEN = total_len,
                            KV_LEN = total_len,
                            _compile = True,
                            device = device
                        )

                block_mask = get_lru_cache(self, '_block_mask_cache', max_size = 32).get_or_build(bm_key, build_block_mask)
            else:
                attn_mask = plan.get_attn_mask(self, excluded_spans, prep.excluded_key)
        else:
            rotary_positions = derive_rotary_positions_from_modality_positions(seq_len, modality_positions) + tokens_seen
            next_tokens_seen = (rotary_positions[..., -1].max() + 1).item()

            if use_block_causal and noisy_len > 0:
                noisy_rotary = torch.zeros((batch, noisy_len), device = device, dtype = torch.long)
                for b_idx, blocks in enumerate(noisy_blocks):
                    for clean_off, z_off, ln, _ in blocks:
                        noisy_rotary[b_idx, z_off : z_off + ln] = rotary_positions[b_idx, clean_off]

                rotary_positions = cat((rotary_positions, noisy_rotary), dim = 1)
                total_len = seq_len + noisy_len

                if tokens.is_cuda and self.transformer.use_flex_attn:
                    is_ex = excluded_spans_to_mask(excluded_spans, seq_len, noisy_len)

                    block_mask = create_block_mask(
                        block_causal_attn_mask(bc_row_end, bc_block_id, is_excluded = is_ex),
                        B = batch,
                        H = None,
                        Q_LEN = total_len,
                        KV_LEN = total_len,
                        _compile = True,
                        device = device
                    )
                else:
                    attn_mask = build_block_causal_dense_mask(
                        bc_row_end,
                        bc_block_id,
                        seq_len,
                        noisy_len,
                        self,
                        excluded_spans = excluded_spans
                    )

                modality_positions = None
                excluded_spans = None

            rotary_emb = self.rotary_emb(rotary_positions)
            if rotary_emb.ndim == 3:
                rotary_emb = rearrange(rotary_emb, 'b n d -> b 1 n d')

        # attention
        # during decoding all tokens are of one kind (text or modality); when training, the
        # per-token signal is derived from the modality positions

        is_any_modality = default(is_any_modality_when_decoding, is_any_modality)
        need_hiddens = return_hiddens or exists(stop_at_layer)

        transformer_out = self.transformer(
            tokens,
            times = times_cond,
            rotary_emb = rotary_emb,
            attn_mask = attn_mask,
            block_mask = block_mask,
            modality_positions = modality_positions,
            excluded_spans = None if use_compiled else excluded_spans,
            is_any_modality = is_any_modality,
            cache = raw_cache,
            decode_length = decode_length,
            return_hiddens = need_hiddens,
            return_kv_cache = return_kv_cache,
            stop_at_layer = stop_at_layer
        )

        embed, hiddens, raw_kv = unpack_transformer_out(transformer_out, need_hiddens, return_kv_cache)
        kv_cache = (raw_kv, next_tokens_seen) if return_kv_cache else None

        if exists(stop_at_layer):
            return self.zero, hiddens

        # early return for embedding for decoding modality

        if return_embed:
            if use_compiled:
                get_pred_flows = plan.pred_flow_closures(prep, self)
            return pack_optional(
                (embed, get_pred_flows),
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, times)
            )

        # early return for text logits without loss

        if not return_loss:
            return pack_optional(
                self.to_text_logits(embed),
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, times)
            )

        # compute text and flow losses

        clean_seq_len = plan.seq_len if use_compiled else seq_len
        has_noisy_stream = (plan.block_causal and plan.noisy_len > 0) if use_compiled else (use_block_causal and noisy_len > 0)
        clean_embed = embed[:, :clean_seq_len] if has_noisy_stream else embed
        noisy_embed = embed[:, clean_seq_len:] if has_noisy_stream else embed

        if use_compiled:
            need_pred_flows = return_only_pred_flows or need_velocity_matching

            flow_losses, pred_flows, recon_losses, weight_specs = plan.flow_losses(
                noisy_embed,
                prep,
                self,
                need_pred_flows = need_pred_flows,
                has_recon_loss = self.has_recon_loss
            )

            if return_only_pred_flows:
                return pred_flows

            text_loss = plan.text_loss(clean_embed, prep, self)
            modality_loss_weights = plan.modality_loss_weights if self.has_recon_loss else None

            modality_weight_vectors = {
                m_id: flow_weight_vector([w for w, _ in specs], [t for _, t in specs], self.get_modality_info(m_id).channel_first_latent)
                for m_id, specs in enumerate(weight_specs)
                if specs
            } if need_velocity_matching else {}
        else:
            text_logits = self.to_text_logits(clean_embed)

            # flow loss

            pred_flows = []
            recon_losses = []

            for modality_id in range(self.num_modalities):
                mod = self.get_modality_info(modality_id)

                modality_get_pred_flows = get_pred_flows[modality_id]
                modality_get_recon_losses = get_recon_losses[modality_id]

                modality_pred_flows = []
                modality_recon_losses = []

                for get_pred_flow, get_recon_loss in zip(modality_get_pred_flows, modality_get_recon_losses):

                    pred_flow = get_pred_flow(noisy_embed)
                    pred_flow = add_temp_batch_dim(mod.model_to_latent)(pred_flow)
                    modality_pred_flows.append(pred_flow)

                    if not self.has_recon_loss:
                        continue

                    modality_recon_losses.append(get_recon_loss(pred_flow))

                pred_flows.append(modality_pred_flows)
                recon_losses.append(modality_recon_losses)

            # early return for velocity consistency ema model

            if return_only_pred_flows:
                return pred_flows

            # text autoregressive loss

            text_labels = text_labels.masked_fill(clean_is_any_modality, self.ignore_index)

            # ignore "Image -> Null" mappings.
            text_labels = text_labels.masked_fill(text_labels == self.null_text_id, self.ignore_index)

            text_loss = F.nll_loss(
                rearrange(text_logits, 'b n l -> b l n').log_softmax(dim = 1),
                text_labels,
                ignore_index = self.ignore_index,
                reduction = 'none'
            )

            if exists(text_weights):
                # continuous per-token loss weights - 0 positions contribute nothing

                text_loss = (text_loss * text_weights).sum()
            else:
                text_loss = text_loss.sum()

            text_loss = text_loss / total_tokens

            # calculate flow losses

            flow_losses = []

            modality_weight_vectors = {}

            modality_loss_weights = []

            for modality_id, (pred_flow, is_one_modality) in enumerate(zip(pred_flows, is_modalities.unbind(dim = 1))):
                mod = self.get_modality_info(modality_id)

                is_one_modality = reduce(is_one_modality, 'b m n -> b n', 'any')
                modality_loss_weight = is_one_modality.sum() / total_tokens

                modality_loss_weights.append(modality_loss_weight)

                # modality type not present in this batch - nothing to compute a flow loss on

                if not pred_flow:
                    continue

                modality_flows = flows[modality_id]

                pack_pattern = 'd *' if mod.channel_first_latent else '* d'

                modality_pred_flow, _ = pack(pred_flow, pack_pattern)
                modality_flows, _ = pack(modality_flows, pack_pattern)

                # per-token loss weights

                modality_weight_vectors[modality_id] = flow_weight_vector(flow_weights[modality_id], flows[modality_id], mod.channel_first_latent)

                mse = (modality_pred_flow - modality_flows) ** 2

                flow_loss = (mse * modality_weight_vectors[modality_id]).sum() / total_tokens

                flow_losses.append(flow_loss)

            modality_loss_weights = stack(modality_loss_weights) if modality_loss_weights else torch.empty((0,), device = device)

        # only the token positions that are not modalities have autoregressive loss
        # if the batch contains no modalities, there is nothing to compute a flow loss on

        flow_loss = self.zero if not flow_losses else sum(flow_losses)

        total_loss = (
            text_loss * self.text_loss_weight +
            flow_loss * self.flow_loss_weight
        )

        # whether to handle velocity consistency
        # for straightening the flow, from consistency flow matching paper https://arxiv.org/abs/2407.02398

        velocity_match_losses = None

        if need_velocity_matching:

            with torch.no_grad():
                velocity_consistency_ema_model.eval()

                ema_pred_flows = velocity_consistency_ema_model(
                    velocity_modalities,
                    times = orig_times + velocity_consistency_delta_time,
                    return_only_pred_flows = True,
                    block_causal = use_block_causal,
                    already_lowered = True
                )

            velocity_match_losses = []

            for modality_id, (ema_pred_flow, pred_flow) in enumerate(zip(ema_pred_flows, pred_flows)):

                if not pred_flow:
                    continue

                mod = self.get_modality_info(modality_id)

                pack_pattern = 'd *' if mod.channel_first_latent else '* d'
                pred_flow, _ = pack(pred_flow, pack_pattern)
                ema_pred_flow, _ = pack(ema_pred_flow, pack_pattern)

                mse = (pred_flow - ema_pred_flow) ** 2

                velocity_match_loss = (mse * modality_weight_vectors[modality_id]).sum() / total_tokens

                velocity_match_losses.append(velocity_match_loss)

            if velocity_match_losses:
                total_loss = (
                    total_loss +
                    sum(velocity_match_losses) * self.velocity_consistency_loss_weight
                )

        # maybe reconstruction loss

        if self.has_recon_loss and self.num_modalities > 0:
            averaged_recon_losses = [
                sum(modality_recon_loss) / len(modality_recon_loss) if len(modality_recon_loss) > 0 else self.zero
                for modality_recon_loss in recon_losses
            ]

            total_loss = (
                total_loss +
                (stack(averaged_recon_losses) * modality_loss_weights).sum() * self.reconstruction_loss_weight
            )

        # return total loss and maybe breakdown

        breakdown = LossBreakdown(total_loss, text_loss, flow_losses, velocity_match_losses, recon_losses) if return_breakdown else None

        return pack_optional(
            total_loss,
            (return_breakdown, breakdown),
            (return_hiddens, hiddens),
            (return_times, times)
        )

# Self-Masked Representation Training
# following the similar formula as in 'Self-Flow' from Chefer et al. at Black Forest Labs
# https://bfl.ai/research/self-flow

def default_rep_loss_fn(pred, target):
    cos_sim = F.cosine_similarity(pred, target, dim = -1)
    return 1. - cos_sim.mean()

class SelfMaskedRepTraining(Module):
    def __init__(
        self,
        net: Transfusion,
        ema_beta = 0.999,
        rep_loss_weight = 0.8,
        student_layer: int | float = 0.3,
        teacher_layer: int | float = 0.7,
        loss_fn = default_rep_loss_fn,
        use_asymmetric_dropout = True,
        student_dropout_rate = 0.1,
        teacher_dropout_rate = 0.,
        ema_kwargs: dict = dict()
    ):
        super().__init__()
        assert not use_asymmetric_dropout or student_dropout_rate > teacher_dropout_rate, 'student must have greater dropout rate than teacher to ensure teacher has a better view'

        self.student = net

        ema_kwargs = dict(
            beta = ema_beta,
            update_every = 1,
            include_online_model = False
        ) | ema_kwargs

        self.teacher = net.create_ema(**ema_kwargs)

        self.rep_loss_weight = rep_loss_weight
        self.has_ssl_loss = rep_loss_weight > 0

        self.use_asymmetric_dropout = use_asymmetric_dropout
        self.student_dropout_rate = student_dropout_rate
        self.teacher_dropout_rate = teacher_dropout_rate

        depth = net.transformer.depth

        if isinstance(student_layer, float) and isinstance(teacher_layer, float):
            assert 0. < student_layer < teacher_layer <= 1. and depth >= 2, 'invalid fractional align layers or model depth < 2'
            student_layer = clamp(round(student_layer * depth) - 1, 0, depth - 2)
            teacher_layer = clamp(round(teacher_layer * depth) - 1, student_layer + 1, depth - 1)
        else:
            assert isinstance(student_layer, int) and isinstance(teacher_layer, int), 'student_layer and teacher_layer must both be int or both be float'

        assert -depth <= teacher_layer < depth, f'teacher_layer {teacher_layer} out of range for model depth {depth}'

        self.student_layer = student_layer
        self.teacher_layer = teacher_layer
        self.loss_fn = loss_fn

        # prediction head logic

        dim = net.dim

        self.student_predict_head = nn.Sequential(
            RMSNorm(dim),
            FeedForward(dim)
        )

        self.register_buffer('zero', tensor(0.), persistent = False)

    def parameters(self, recurse: bool = True):
        if not recurse:
            return iter(())
        return chain(
            self.student.parameters(recurse = True),
            self.student_predict_head.parameters(recurse = True)
        )

    def update_teacher(self):
        self.teacher.update()

    def forward(
        self,
        *args,
        **kwargs
    ):
        # student pass with masked inputs (via asymmetric dropout)

        if self.use_asymmetric_dropout:
            set_dropout_(self.student, self.student_dropout_rate)

        student_loss, *_, student_hiddens, student_times = self.student(
            *args,
            return_loss = True,
            return_hiddens = True,
            return_times = True,
            **kwargs
        )

        if not self.has_ssl_loss:
            return student_loss, (student_loss, self.zero)

        # extract student representation at layer l

        student_rep = student_hiddens[self.student_layer]

        # teacher pass with unmasked (cleaner) inputs - stops right at teacher_layer and skips heads/losses

        if self.use_asymmetric_dropout:
            set_dropout_(self.teacher.ema_model, self.teacher_dropout_rate)

        teacher_kwargs = dict(
            return_loss = True,
            return_hiddens = True,
            stop_at_layer = self.teacher_layer,
            **kwargs
        )

        if exists(student_times):
            teacher_kwargs['times'] = student_times

        with torch.no_grad(), temp_eval(self.teacher.ema_model):
            _, *_, teacher_hiddens = self.teacher.ema_model(
                *args,
                **teacher_kwargs
            )

            teacher_rep = teacher_hiddens[-1]

        # predict teacher representation

        student_pred = self.student_predict_head(student_rep)

        self_flow_loss = self.loss_fn(student_pred, teacher_rep)

        # losses

        total_loss = student_loss + self_flow_loss * self.rep_loss_weight

        return total_loss, (student_loss, self_flow_loss)
