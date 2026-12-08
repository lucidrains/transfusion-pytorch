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

from .modality_processing import (
    ModalitySampleItem,
    ModalitySample,
    ModalityItem,
    GetPredFlows,
    parse_modality_item,
    normalize_item_spec,
    is_withheld,
    apply_clean_context_times,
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
    run_compiled_forward_prep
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

RawModalityPositions = list[list[tuple[int, int, int]]]
SamplePrompt = list[ModalitySampleItem | None] | Tensor | tuple[int, Float['...']] | ModalityItem | None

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
    modality_type = 0,
    return_untransformed = False
) -> ModalitySample | list[ModalitySample]:

    modalities, tree_spec = tree_flatten(modalities, is_leaf = lambda el: isinstance(el, tuple))

    # standardize tuples to (<modality_type>, <modality_tensor>[, <loss weight>]);

    def to_standardized(m):
        if not isinstance(m, tuple) or not is_tensor(m[0]) or not m[0].is_floating_point():
            return (0, m) if (is_tensor(m) and m.is_floating_point()) else m

        # bare (tensor[, loss weight]) form - implicitly modality type 0

        return (0, m[0], m[1] if len(m) > 1 else None)

    modalities = [to_standardized(m) for m in modalities]

    # filter by type - text (tensor[, flag]) tuples have an int tensor first, so never match

    modalities, inverse_filter = filter_with_inverse(
        lambda el: isinstance(el, tuple) and isinstance(el[0], int) and el[0] == modality_type,
        modalities
    )

    # keep the type and spec separate so both survive the transform

    type_and_specs = [(m[0], m[2] if len(m) > 2 else None) for m in modalities]
    modalities = [m[1] for m in modalities]

    # batch process

    stacked_modalities, inverse_stack = stack_same_shape_tensors_with_inverse(modalities)

    out = {shape: fn(batched_modalities) for shape, batched_modalities in stacked_modalities.items()}

    out = inverse_stack(out)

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
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.gamma = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return F.rms_norm(x, (self.dim,), self.gamma + 1.) # use unit offset from Ohad Rubin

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
class _SamplingState:
    # per-sample state for `sample_many` - each sample walks the same state machine as `sample_one`

    sample: ModalitySample # parts assembled so far - text tensors and (modality_type, modality) tuples
    curr_seq: Tensor # the text tensor currently being built (the last part of `sample`)
    last_token: Tensor | None # last sampled text token, embedded on the next text decoding step

    phase: str = 'text' # 'text', 'modality', or 'done'
    cache: Tensor | None = None # kv cache of everything decoded so far
    tokens_seen: int = 0 # rotary position of the next token to decode - +1 per text token, +1 per modality instance
    num_past_modalities: int = 0 # number of previously decoded modalities, for the unconditional time conditioning
    curr_modality_id: int | None = None # modality type currently being decoded
    modality_shape: tuple[int, ...] | None = None # shape of the modality currently being decoded
    modality_length: int | None = None # number of latent tokens of the modality currently being decoded
    dim_latent: int | None = None # latent dimension of the modality currently being decoded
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

        # latent and model dimension not the same
        # make it work for 1 modality for now

        dim_latent = default(dim_latent, dim)

        self.dim_latents = cast_tuple(dim_latent)

        # number of modalities

        self.num_modalities = len(self.dim_latents)

        # whether the latents are accepted to be channel first or channel last
        # if channel first, will be rearrange(c ... -> ... c -> (...) c)

        self.channel_first_latent = cast_tuple(channel_first_latent, self.num_modalities)
        assert len(self.channel_first_latent) == self.num_modalities

        # functions for converting the sampled language model meta string back to modality shape of tuple[int, ...]

        self.to_modality_shape_fn = cast_tuple(to_modality_shape_fn, self.num_modalities)

        # default token lengths for respective modality
        # fallback if the language model does not come up with valid dimensions

        if not exists(modality_default_shape) or is_bearable(modality_default_shape, tuple[int, ...]):
            modality_default_shape = (modality_default_shape,) * self.num_modalities

        self.modality_default_shape = modality_default_shape

        assert len(self.modality_default_shape) == self.num_modalities

        self.fallback_to_default_shape_if_invalid = fallback_to_default_shape_if_invalid

        # default `modality_num_dim` to `len(modality_default_shape)` if latter is specified but former not

        modality_num_dim = default(modality_num_dim, tuple(len(shape) if exists(shape) else None for shape in self.modality_default_shape))

        # specifying the number of dimensions for the modality, which will be hard validated

        self.modality_num_dim = cast_tuple(modality_num_dim, self.num_modalities)

        assert len(self.modality_num_dim) == self.num_modalities

        assert all([not exists(ndim) or not exists(shape) or len(shape) == ndim for ndim, shape in zip(self.modality_num_dim, self.modality_default_shape)])

        # whether to add an extra axial positional embedding per modality

        self.add_pos_emb = cast_tuple(add_pos_emb, self.num_modalities)
        assert len(self.add_pos_emb) == self.num_modalities

        self.pos_emb_mlp = ModuleList([])

        for modality_add_pos_emb, modality_ndim in zip(self.add_pos_emb, self.modality_num_dim):

            if not modality_add_pos_emb:
                self.pos_emb_mlp.append(None)
                continue

            assert exists(modality_ndim), '`modality_num_dim` must be set if you wish to automatically inject axial positional embeddings'

            pos_generating_mlp = ContinuousAxialPositionalEmbedding(
                dim = dim,
                num_axial_dims = modality_ndim,
            )

            self.pos_emb_mlp.append(pos_generating_mlp)

        # modality encoders and decoders

        modality_encoder = cast_tuple(modality_encoder, 1 if exists(modality_encoder) else self.num_modalities)
        modality_decoder = cast_tuple(modality_decoder, 1 if exists(modality_decoder) else self.num_modalities)

        self.modality_encoder = ModuleList(modality_encoder)
        self.modality_decoder = ModuleList(modality_decoder)

        assert len(self.modality_encoder) == self.num_modalities
        assert len(self.modality_decoder) == self.num_modalities

        # auto handle batch dimension for modality encoder / decoder

        self.maybe_add_temp_batch_dim = add_temp_batch_dim if modality_encoder_decoder_requires_batch_dim else identity

        # store number of text tokens

        self.num_text_tokens = num_text_tokens

        # entire "sentence" start and end id, plus null text id for classifier free guidance

        num_text_special_ids = 3

        self.sos_id, self.eos_id, self.null_text_id = num_text_tokens, num_text_tokens + 1, num_text_tokens + 2

        # modality meta, start and end tokens - termed [mom] [som] [eom] in this repo

        num_modality_special_ids = self.num_modalities * 2
        som_eom_tensor = torch.arange(num_modality_special_ids) + num_text_tokens + num_text_special_ids # shift to the very end
        som_eom_tensor = rearrange(som_eom_tensor, '(start_end m) -> start_end m', start_end = 2)

        # modality meta, start and end ids

        self.som_ids, self.eom_ids = som_eom_tensor.tolist()

        # char tokenizing for modality meta information

        meta_token_offset = num_text_tokens + num_text_special_ids + num_modality_special_ids

        self.meta_id = meta_token_offset

        self.char_tokenizer = partial(char_tokenize, offset = meta_token_offset + 1)
        self.decode_chars = partial(decode_chars, offset = meta_token_offset + 1)

        num_meta_tokens = 128 + 1

        # prepare pre-post transformer encoder / decoder, for the learnable unets as in paper

        if is_bearable(pre_post_transformer_enc_dec, tuple[Module, Module]):
            pre_post_transformer_enc_dec = (pre_post_transformer_enc_dec,)

        pre_post_transformer_enc_dec = cast_tuple(pre_post_transformer_enc_dec, self.num_modalities)
        assert len(pre_post_transformer_enc_dec) == self.num_modalities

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

        effective_num_text_tokens = num_text_tokens + num_text_special_ids + num_modality_special_ids + num_meta_tokens

        self.text_embed = nn.Embedding(effective_num_text_tokens, dim)

        self.to_text_logits = Linear(dim, effective_num_text_tokens, bias = False)

        text_only_mask = torch.arange(effective_num_text_tokens) < num_text_tokens
        self.register_buffer('text_only_logits_mask', text_only_mask, persistent = False)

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
        modality_type: int | None = None
    ) -> ModalityInfo:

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
            modality_type = modality_type
        )
        cache[modality_type] = info
        return info

    def get_all_modality_info(self) -> list[ModalityInfo]:
        return [self.get_modality_info(i) for i in range(self.num_modalities)]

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
            set(self.modality_decoder.parameters())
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

    def create_ema(
        self,
        beta = 0.99,
        **ema_kwargs
    ) -> EMA:

        ema = EMA(
            self,
            beta = beta,
            forward_method_names = (
                'sample',
                'sample_one',
                'sample_many',
                'generate_text_only',
                'generate_modality_only'
            ),
            **ema_kwargs
        )

        return ema

    def maybe_force_modality_at_start(
        self,
        sample: ModalitySample,
        force_modality_at_start: int | tuple[int, tuple[int, ...]] | None
    ) -> tuple[ModalitySample, int | None, tuple[int, ...] | None]:
        """ append the [som] (and optional [meta] + shape) tokens to the end of the prompt so that sampling starts off by decoding the forced modality, returning the forced modality type and shape """

        forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

        if not exists(forced_modality_id):
            return sample, forced_modality_id, forced_modality_shape

        device = self.device
        mod = self.get_modality_info(forced_modality_id)

        if exists(forced_modality_shape):
            modality_shape_str = join([*map(str, forced_modality_shape)], ',')
            meta_tensor, shape_tokens, som_tensor, _ = get_cached_meta_tokens(self, device, modality_shape_str, forced_modality_id)

            forced_tokens = cat((meta_tensor, shape_tokens, som_tensor))
        else:
            forced_tokens = tensor([mod.som_id], device = device)

        last_part = sample[-1]

        if is_int_tensor(last_part):
            sample[-1] = cat((last_part, forced_tokens))
        else:
            sample.append(forced_tokens)

        return sample, forced_modality_id, forced_modality_shape

    def prepare_prompt_sample(
        self,
        prompt: ModalitySample | Tensor | tuple[int, Float['...']] | None,
        force_modality_at_start: int | tuple[int, tuple[int, ...]] | None
    ) -> tuple[ModalitySample, int | None, tuple[int, ...] | None]:
        """ normalize a prompt into a full sample of [sos] + prompt parts, with any forced modality at start, returning the forced modality type and shape """

        device = self.device

        # normalize any prompt form (None, raw tensor, modality tuple, or list of parts) into a list

        if not exists(prompt):
            raw_parts = []
        elif isinstance(prompt, list):
            raw_parts = [part for part in prompt if exists(part)]
        else:
            raw_parts = [prompt]

        # encode raw prompt modalities and frame any unwrapped modality with [meta] [shape] [som] ... [eom],
        # matching training's exact sequence layout (while avoiding double-wrapping manually framed prompts)

        def is_text_with_edge_token(item, token_id, edge):
            parsed = parse_modality_item(item)
            return parsed.kind == 'text' and parsed.tensor.numel() > 0 and parsed.tensor.reshape(-1)[edge].item() == token_id

        prepared = []

        for ind, part in enumerate(raw_parts):
            parsed = parse_modality_item(part)

            if parsed.kind == 'text':
                prepared.append(parsed.tensor.to(device).reshape(-1))
                continue

            modality_type = parsed.modality_type
            modality = parsed.tensor.to(device)
            mod = self.get_modality_info(modality_type)

            if exists(mod.encoder):
                with torch.no_grad():
                    mod.encoder.eval()
                    modality = self.maybe_add_temp_batch_dim(mod.encoder)(modality).detach()

            modality_item = (modality_type, modality, parsed.loss_weight) if exists(parsed.loss_weight) else (modality_type, modality)

            has_som_prefix = len(prepared) > 0 and is_text_with_edge_token(prepared[-1], mod.som_id, -1)
            has_eom_suffix = (ind + 1) < len(raw_parts) and is_text_with_edge_token(raw_parts[ind + 1], mod.eom_id, 0)

            if not has_som_prefix:
                shape_str = join([*map(str, self.get_modality_shape(modality, modality_type))], ',')
                prepared.extend(get_cached_meta_tokens(self, device, shape_str, modality_type)[:3])

            prepared.append(modality_item)

            if not has_eom_suffix:
                prepared.append(tensor([mod.eom_id], device = device))

        # prepend [sos] and merge contiguous text chunks

        sample = [tensor([self.sos_id], device = device), *prepared]
        sample = concat_contiguous_text(sample)

        # maybe force the first generated thing to be a modality of a specific type, and shape if given

        return self.maybe_force_modality_at_start(
            sample,
            force_modality_at_start
        )

    def get_modality_transition(
        self,
        seq: Int['n'],
        fixed_modality_shape: tuple[int, ...] | None,
        forced_modality_id: int | None,
        forced_modality_shape: tuple[int, ...] | None
    ) -> tuple[int, tuple[int, ...]] | None:
        """ if the last token of `seq` is a [som] token, return the (modality type, shape) of the modality to decode next, otherwise None """

        sampled_token_id = seq[-1]

        if sampled_token_id not in self.som_ids:
            return None

        curr_modality_id = self.som_ids.index(sampled_token_id)

        modality_shape = self.get_modality_shape_from_seq(
            seq,
            curr_modality_id,
            fixed_modality_shape,
            forced_modality_shape if curr_modality_id == forced_modality_id else None
        )

        return curr_modality_id, modality_shape

    @torch.no_grad()
    def decode_modalities(
        self,
        samples: ModalitySample | list[ModalitySample]
    ) -> ModalitySample | list[ModalitySample]:
        """ post process the sampled modalities, running them through the modality decoders if they exist """

        for mod in self.get_all_modality_info():
            decoder_fn = default(mod.decoder, nn.Identity())

            decoder_fn.eval()
            samples = apply_fn_modality_type(decoder_fn, samples, modality_type = mod.modality_type)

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
        force_modality_at_start: int | tuple[int, tuple[int, ...]] | None = None,
        init_modality_noise: Float['n d'] | None = None,
        modality_steps = 16,
        return_unprocessed_modalities = False,
        return_without_prompt = False,
        cfg_scale = 3.,
        commit_context_time: float = 1.
    ) -> ModalitySample | Tensor:

        assert 0. <= commit_context_time <= 1., '`commit_context_time` must be in [0., 1.]'
        device = self.device

        # handle edge case where there are no text tokens

        if self.num_text_tokens == 0:
            logger.warning(f'you have `num_text_tokens` set to 0, so `sample` will be forwarded to `generate_modality_only(batch_size: int, modality_type: int)` method')

            forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

            return self.generate_modality_only(
                batch_size = 1,
                modality_type = forced_modality_id,
                fixed_modality_shape = default(forced_modality_shape, fixed_modality_shape),
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities
            )

        # kv-cached decoding delegates directly to `sample_many` (batched CFG + shared kv cache path)

        if cache_kv:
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
                commit_context_time = commit_context_time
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

        num_past_modalities = sum(not is_tensor(part) for part in modality_sample) # any modalities in the prompt count as previously decoded, for the time conditioning

        is_decoding_text = True  # starts off with text decoding, and alternates with modalities depending on [som] tokens detected

        def maybe_transition_to_modality_decoding(seq):
            nonlocal modality_shape
            nonlocal is_decoding_text
            nonlocal curr_modality_id

            transition = self.get_modality_transition(seq, fixed_modality_shape, forced_modality_id, forced_modality_shape)

            if not exists(transition):
                return False

            curr_modality_id, modality_shape = transition
            is_decoding_text = False
            return True

        # determine if to transition from start, if the prompt ends with a [som]

        if is_tensor(last_modality_sample):
            maybe_transition_to_modality_decoding(last_modality_sample)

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

                    logits = self.to_text_logits(embed)[0, -1]

                    sampled = sample_text_token(logits, text_temperature, text_min_p)

                    seq = torch.cat((seq, sampled), dim = -1)
                    modality_sample[-1] = seq

                    pbar.update(1)
                    curr_length += 1

                    sampled_token_id = sampled.item()

                    if sampled_token_id == self.eos_id:
                        logger.info(f'detecting an end of string token [{self.eos_id}], terminating sampling early')
                        break

                    maybe_transition_to_modality_decoding(seq)

                else:
                    assert exists(curr_modality_id)
                    pbar.set_description(f'decoding modality [{curr_modality_id}]')

                    mod = self.get_modality_info(curr_modality_id)

                    modality_length = math.prod(modality_shape)

                    if exists(init_modality_noise):
                        noise = init_modality_noise[:modality_length, :mod.dim_latent]
                    else:
                        assert exists(modality_length)
                        noise = torch.randn((modality_length, mod.dim_latent), device = device)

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
                        cond_input = [[*modality_sample, (curr_modality_id, denoised)]]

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

                        uncond_input = [[*uncond_history, (curr_modality_id, denoised)]]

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

                    modality_sample.append((curr_modality_id, sampled_modality))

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
        force_modality_at_start: int | tuple[int, tuple[int, ...]] | None = None,
        init_modality_noise: Float['n d'] | None = None,
        modality_steps = 16,
        return_unprocessed_modalities = False,
        return_without_prompt = False,
        cfg_scale = 3.,
        commit_context_time: float = 1.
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
            prompts = [None]
        elif not isinstance(prompts, list):
            prompts = [prompts]

        if len(prompts) == 0:
            return []

        if self.num_text_tokens == 0:
            logger.warning(f'you have `num_text_tokens` set to 0, so `sample_many` will be forwarded to `generate_modality_only(batch_size: int, modality_type: int)` method')
            forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)
            mod_id = default(forced_modality_id, 0)
            generated = self.generate_modality_only(
                batch_size = len(prompts),
                modality_type = forced_modality_id,
                fixed_modality_shape = default(forced_modality_shape, fixed_modality_shape),
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities
            )
            return [[ModalityItem(mod_id, item)] for item in generated.unbind(0)]

        # build the initial samples - [sos] + prompt, replicating `sample_one`'s prompt handling

        states = []
        sample_seq_lens = []
        num_prompt_parts = []

        for prompt in prompts:
            sample, forced_modality_id, forced_modality_shape = self.prepare_prompt_sample(
                prompt,
                force_modality_at_start
            )

            num_prompt_parts.append(len(sample))  # for slicing off the prompt at the end

            # count the tokens in the sample - and the rotary position collapse of each modality
            # instance (all tokens of a modality share a single position)

            seq_len = 0
            position_collapse = 0
            num_past_modalities = 0

            for part in sample:
                if is_tensor(part):
                    seq_len += part.numel()
                    continue

                modality_type, modality, *_ = part
                num_past_modalities += 1

                mod = self.get_modality_info(modality_type)
                axial_shape = modality.shape[1:] if mod.channel_first_latent else modality.shape[:-1]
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

            states.append(state)
            sample_seq_lens.append(seq_len)

        # one batched forward over all the prompts - builds the kv caches and gives the logits for
        # the first token of each sample, the same forward `sample_one` uses for its first text
        # decoding step. `return_embed` is set so the processing does not re-add the [meta] [shape]
        # [som] [eom] tokens around prompted modalities, and the prompted modalities are
        # conditioned at a time of 1., as `sample_one` conditions previously decoded ones

        max_past_modalities = max((state.num_past_modalities for state in states), default = 0)
        init_times = ones_times(len(states), max_past_modalities, device)

        (embed, _), (init_cache_tensor, _) = self.forward(
            [state.sample for state in states],
            times = init_times,
            return_loss = False,
            return_embed = True,
            decoding_text_or_modality = 'text',
            return_kv_cache = True
        )

        last_pos_idx = tensor([sl - 1 for sl in sample_seq_lens], device = device, dtype = torch.long)
        first_logits = self.to_text_logits(embed[torch.arange(len(states), device = device), last_pos_idx])

        def maybe_transition_to_modality(state):
            transition = self.get_modality_transition(state.curr_seq, fixed_modality_shape, forced_modality_id, forced_modality_shape)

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

            if maybe_transition_to_modality(state):
                state.needs_commit_last_token = True
                if exists(pbar):
                    pbar.set_description(f'decoding modality [{state.curr_modality_id}]')

        # determine if to transition from start (a prompt ending in [som])

        for state in states:
            maybe_transition_to_modality(state)

        # slice out the kv cache per sample and sample the first text token in one batched call

        for ind, (state, seq_len) in enumerate(zip(states, sample_seq_lens)):
            state.cache = init_cache_tensor[:, :, ind:ind + 1, :, :seq_len]

        text_states = [(ind, state) for ind, state in enumerate(states) if state.phase == 'text']

        if text_states:
            indices, group = zip(*text_states)
            sampled = sample_text_token(first_logits[list(indices)], text_temperature, text_min_p)
            sampled_ids = rearrange(sampled, 'b 1 -> b').tolist()

            # note: `tokens_seen` is not advanced here - the first sampled token only gets its
            # kv cache (and its rotary position) on the first text decoding step

            for state, token, token_id in zip(group, sampled, sampled_ids):
                commit_text_token(state, token, token_id)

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
                state.tokens_seen += 1
                state.needs_commit_last_token = False

            return embed

        def step_text(group):
            embed = advance_text_cache(group)

            logits = self.to_text_logits(embed)[:, -1]

            sampled = sample_text_token(logits, text_temperature, text_min_p)
            sampled_ids = rearrange(sampled, 'b 1 -> b').tolist()

            for state, token, token_id in zip(group, sampled, sampled_ids):
                commit_text_token(state, token, token_id, pbar = pbar)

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

            for ind, (modality_length, dim_latent) in enumerate(zip(modality_lengths, dim_latents)):
                if exists(init_modality_noise):
                    one_noise = init_modality_noise[:modality_length, :dim_latent]
                else:
                    one_noise = torch.randn((modality_length, dim_latent), device = device)

                assert one_noise.shape == (modality_length, dim_latent)

                noise[ind, :modality_length, :dim_latent] = one_noise

            # prepare conditional + unconditional kv caches (batched prefill for CFG)

            cache_tensor = pad_kv_caches([state.cache for state in group], max_seq_len)
            use_cfg = cfg_scale != 1.

            if use_cfg:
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

            commit_final = torch.lerp(torch.randn_like(final), final, commit_context_time) if commit_context_time < 1. else final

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

                sampled_modality = final[ind, :modality_length, :state.dim_latent]

                if mod.channel_first_latent:
                    sampled_modality = rearrange(sampled_modality.reshape(*state.modality_shape, state.dim_latent), '... d -> d ...')
                else:
                    sampled_modality = sampled_modality.reshape(*state.modality_shape, state.dim_latent)

                state.sample.append((state.curr_modality_id, sampled_modality))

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
                text_group = [state for state in states if state.phase == 'text']

                while text_group:
                    pbar.set_description('decoding text')
                    step_text(text_group)
                    text_group = [state for state in text_group if state.phase == 'text']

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
        modality_type: int | None = None,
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

        modality_type = default(modality_type, 0)

        mod = self.get_modality_info(modality_type)

        # maybe modality encode

        if encode_modality and exists(mod.encoder):
            with torch.no_grad():
                mod.encoder.eval()
                modalities = mod.encoder(modalities).detach()

        # shapes and device

        tokens = modalities

        batch, device = size(tokens, '[b] ...'), tokens.device

        # times

        if not exists(times):
            times = torch.rand((batch,), device = device)

        if return_loss:

            if requires_velocity_consistency:
                times = times * (1. - velocity_consistency_delta_time) # make sure times are max of 1. - small delta, for velocity consistency

            padded_times = append_dims(times, tokens.ndim - 1)

            noise = torch.randn_like(tokens)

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
        modality_type: int | None = None,
        fixed_modality_shape: tuple[int, ...] | None = None,
        modality_steps = 16,
        return_unprocessed_modalities = False
    ) -> Tensor:

        device = self.device

        if self.num_modalities > 1:
            assert exists(modality_type), '`modality_type` must be explicitly passed in on forward when training on greater than 1 modality'

        mod = self.get_modality_info(modality_type)

        modality_shape = default(fixed_modality_shape, mod.default_shape)

        assert exists(modality_shape)

        noise = torch.randn((batch_size, *modality_shape, mod.dim_latent), device = device)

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

        sampled_modality = trajectory[-1]

        # decode

        if not return_unprocessed_modalities and exists(mod.decoder):
            sampled_modality = mod.decoder(sampled_modality)

        return sampled_modality

    @typecheck
    def forward(
        self,
        modalities: (
            list[ModalitySample] |
            Int['b n'] |
            Float['b ...']
        ),
        times: Float['b m'] | Float['b'] | None = None,
        num_modalities_to_times_fn: Callable[[Int['b']], Float['b m']] | None = None, # allows a researcher to customize the times (noise level) based on the modality lengths in a given sample
        modality_type: int | None = None,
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
        stop_at_layer: int | None = None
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

        is_decoding = exists(decoding_text_or_modality)

        is_text_only = is_int_tensor(modalities)
        is_modality_only = is_tensor(modalities) and modalities.is_floating_point()

        # handle ema model being passed in for velocity consistency loss

        if isinstance(velocity_consistency_ema_model, EMA):
            assert isinstance(velocity_consistency_ema_model.ema_model, Transfusion)
            velocity_consistency_ema_model = velocity_consistency_ema_model.ema_model

        need_velocity_matching = not is_decoding and exists(velocity_consistency_ema_model)

        # return loss

        return_loss &= not (return_embed or is_decoding)

        if is_text_only:

            forward_text_kwargs = dict(
                return_loss = return_loss,
                return_embed = return_embed,
                cache = cache,
                return_hiddens = return_hiddens,
                return_kv_cache = return_kv_cache,
                return_times = return_times,
                stop_at_layer = stop_at_layer
            )

            return self.forward_text(modalities, **forward_text_kwargs)

        if is_modality_only:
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
            withheld_mod_coords = []

            for batch_index, batch_modalities in enumerate(modalities):
                batch_num_modalities = 0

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

                    batch_num_modalities += 1

                num_modalities.append(batch_num_modalities)

            num_modalities = tensor_(num_modalities)

            # determine the times

            using_default_times = not exists(times) and not exists(num_modalities_to_times_fn)

            if not exists(times):
                if is_empty(num_modalities) or num_modalities.amax().item() == 0:
                    times = torch.empty((batch, 0), device = device, dtype = torch.float)
                else:
                    default_time_fn = random_modality_length_to_time_fn if use_block_causal else default_modality_length_to_time_fn
                    num_modalities_to_times_fn = default(num_modalities_to_times_fn, default_time_fn)

                    if exists(num_modalities_to_times_fn):
                        times = num_modalities_to_times_fn(num_modalities)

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
                    if not exists(mod.encoder):
                        continue

                    with torch.no_grad():
                        mod.encoder.eval()
                        modalities = apply_fn_modality_type(mod.encoder, modalities, modality_type = mod.modality_type)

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
                    mask_mod = (
                        block_causal_attn_mask(
                            plan.bc_clean_row_end,
                            plan.bc_noisy_block_id,
                            is_excluded = excluded_spans_to_mask(excluded_spans, plan.seq_len, plan.noisy_len)
                        )
                        if is_bc else
                        transfusion_attn_mask(plan.modality_positions_tensor, excluded_spans = excluded_spans)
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
            modality_loss_weights = plan.modality_loss_weights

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

            modality_loss_weights = stack(modality_loss_weights)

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
                    block_causal = use_block_causal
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

        if self.has_recon_loss:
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
