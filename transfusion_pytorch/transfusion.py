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
import inspect
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import contextmanager

from itertools import chain
from functools import partial
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Literal

import torch
import torch.nn.functional as F
from torch import nn, Tensor, tensor, is_tensor, cat, stack, atleast_1d
from torch.distributions import Distribution
from torch.nn import Module, ModuleList, Linear

from torch.utils.data import Dataset, DataLoader
from torch.utils._pytree import tree_flatten, tree_unflatten

from torchdiffeq import odeint

import einx
from einops.layers.torch import Rearrange
from einops import rearrange, reduce, einsum, pack

from ema_pytorch import EMA

from axial_positional_embedding import ContinuousAxialPositionalEmbedding

from rotary_embedding_torch import RotaryEmbedding

from tqdm import tqdm
from loguru import logger

from torch_einops_utils import (
    clamp,
    lens_to_mask,
    pack_with_inverse,
    tree_map_tensor_to_device,
    temp_eval,
    reverse_cumsum,
    pad_left_at_dim,
    pad_right_at_dim,
    pad_right_at_dim_to,
    pad_sequence,
    batched_index_select,
)
from torch_einops_utils.shape import shape, size, exists, divisible_by

from .welford_normalizer import (
    WelfordNormalizer,
    apply_latent_normalizer,
)

from .nim import get_nim_fast_ops, tensor_buffer

from .attn_rules import (
    ATTN_NONE,
    ATTN_CAUSAL,
    ROLE_PAD,
    ROLE_CAUSAL,
    ROLE_SUFFIX_FRAME,
    AttnRuleValue,
    ModalitySelector,
    Chunk,
    ChunkMeta,
    ChunkBatchPlan,
    build_modality_attn_rules,
    apply_attn_rules_override,
    build_sample_chunk_attn,
    chunk_to_spec,
    self_attn_rule,
    chunk_token_role,
    learned_rotary_span,
    resolve_p_stream_rotary,
    normalize_chunk_attn_masks,
    chunk_attn_mask_mod,
    build_chunk_dense_attn_mask,
    prepare_chunk_batch,
    build_chunk_stream_and_meta,
    extract_learned_tokens,
    parse_learned_item,
    unwrap_chunk_item,
    has_chunk_or_learned_items,
    is_learned_attended_by_rules
)

from .triton_transfusion_attention import (
    HAS_TRITON,
    TransfusionAttnPlan,
    triton_transfusion_attention,
    can_use_triton_transfusion,
    is_triton_transfusion_available,
    is_valid_triton_device,
    is_supported_triton_dtype
)

from .mps_transfusion_attention import (
    mps_transfusion_attention,
    can_use_mps_transfusion,
    is_mps_transfusion_available,
    is_supported_mps_dtype
)

from .self_flow import (
    DualTimestepContext,
    is_student_dual,
    pad_dual_masks,
    record_dual_masks,
    resolve_dual_timestep_config,
    resolve_text_drop,
    scatter_naive_dual_meta
)

from .modality_processing import (
    TorchTyping,
    Float,
    Int,
    join,
    is_int_tensor,
    append_dims,
    add_temp_batch_dim,
    ItemLossWeight,
    ModalitySample,
    ModalityItem,
    GetPredFlows,
    parse_modality_item,
    normalize_item_spec,
    is_withheld,
    apply_clean_context_times,
    sample_modality_times,
    logit_normal_time_dist, # noqa: F401
    LogitNormal,
    clean_to_flow,
    sample_modality_noise,
    sample_modality_noise_like,
    sample_batch_modality_times,
    BC_PAD_BLOCK,
    sample_context_times,
    excluded_spans_to_mask,
    build_block_causal_dense_mask,
    build_block_causal_naive_meta,
    to_named_modality_item,
    evaluate_modality_pos_emb,
    get_cached_meta_tokens,
    DEFAULT_PROCESSING_STRATEGY,
    validate_processing_strategy,
    process_modality_batch_naive,
    get_lru_cache,
    run_compiled_forward_prep,
    cached_tensor_context,
    noise_modality,
    _is_shape_preserving_proj
)

# tensor typing

import jaxtyping
from jaxtyping import jaxtyped
from beartype import beartype
from beartype.door import is_bearable

Bool = TorchTyping(jaxtyping.Bool)

# maybe flex attention

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    if torch.cuda.is_available():
        flex_attention = torch.compile(flex_attention, dynamic = True)

except ImportError:
    flex_attention = None

# types

Scalar = Float['']
ModalityKey = int | str
TimeDist = Distribution | Callable | None
TimeDistSpec = TimeDist | tuple[TimeDist, ...] | list[TimeDist] | dict[ModalityKey, TimeDist]

RawModalityPositions = list[list[tuple[int, int, int]]]
SamplePrompt = list[Any] | Tensor | tuple[int, Tensor] | tuple[str, Tensor] | ModalityItem | Chunk | str | None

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

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else ((t,) * length)

def normalize_batch_arg(val, batch: int, name: str) -> list[Any]:
    if not exists(val):
        return [None] * batch
    if not isinstance(val, list):
        return [val] * batch
    assert len(val) == batch, f'`{name}` length ({len(val)}) must match batch length ({batch})'
    return val

def is_modality_key(v):
    return (isinstance(v, int) and not isinstance(v, bool)) or isinstance(v, str)

def same_modality_key(a, b) -> bool:
    return type(a) is type(b) and a == b

def null_text_tokens(item, null_text_id):
    # null user text / sos / eos for the unconditional CFG branch while preserving
    # modality framing tokens ([meta], shape chars, [som], [eom], all > null_text_id)
    # and negative padding / ignore_index tokens

    def null_fn(t):
        return torch.where((t >= 0) & (t < null_text_id), null_text_id, t)

    if isinstance(item, Chunk):
        return replace(item, item = null_text_tokens(item.item, null_text_id))

    if isinstance(item, str):
        return item

    if isinstance(item, tuple) and len(item) > 0 and is_int_tensor(item[0]):
        return (null_fn(item[0]), *item[1:])

    if is_int_tensor(item):
        return null_fn(item)

    return item

@contextmanager
def temp_dropout(model: Module, prob: float, enable_if_positive: bool = False):
    saved = [(m, m.p, m.training) for m in model.modules() if isinstance(m, nn.Dropout)]
    try:
        for m, _, _ in saved:
            m.p = prob
            if enable_if_positive and prob > 0.:
                m.training = True
        yield
    finally:
        for m, p, training in saved:
            m.p = p
            m.training = training

def integrate_ode(
    ode_fn: Callable,
    init_state: Tensor,
    steps: int,
    *,
    odeint_fn: Callable,
    method: str = 'dopri5',
    use_fast_solver: bool = False
) -> Tensor:
    assert steps >= 1, f'`modality_steps` must be >= 1, got {steps}'
    device, state_dtype = init_state.device, init_state.dtype

    def eval_ode(t_val: Tensor, state: Tensor) -> Tensor:
        return ode_fn(t_val, state.to(state_dtype)).to(state_dtype)

    if steps == 1:
        return init_state + eval_ode(torch.zeros((), device = device, dtype = torch.float32), init_state)

    times = torch.linspace(0., 1., steps, device = device, dtype = torch.float32)

    if not use_fast_solver or method not in ('euler', 'midpoint', 'rk4'):
        return odeint_fn(eval_ode, init_state, times)[-1]

    y = init_state
    for t_i, t_next in zip(times[:-1], times[1:]):
        dt = t_next - t_i
        if method == 'euler':
            y = y + dt * eval_ode(t_i, y)
        elif method == 'midpoint':
            half_dt = dt * 0.5
            y = y + dt * eval_ode(t_i + half_dt, y + half_dt * eval_ode(t_i, y))
        else:
            half_dt = dt * 0.5
            k1 = eval_ode(t_i, y)
            k2 = eval_ode(t_i + half_dt, y + half_dt * k1)
            k3 = eval_ode(t_i + half_dt, y + half_dt * k2)
            k4 = eval_ode(t_i + dt, y + dt * k3)
            y = y + (dt / 6.) * (k1 + 2. * k2 + 2. * k3 + k4)

    return y

def prepare_velocity_guide_fn(fn: Callable | None) -> tuple[Callable | None, bool]:
    if not exists(fn):
        return None, False

    params = inspect.signature(fn).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    pass_mod = has_var_kw or 'modality' in params
    pass_idx = has_var_kw or 'batch_indices' in params
    pass_prefilled = has_var_kw or 'prefilled' in params

    def wrapped(
        x: Tensor,
        v: Tensor,
        t: Tensor,
        modality: ModalityKey,
        batch_indices: tuple[int, ...],
        prefilled: list[PrefilledContext | None] | None = None
    ) -> Tensor:
        kw = {}
        if pass_mod:
            kw['modality'] = modality
        if pass_idx:
            kw['batch_indices'] = batch_indices
        if pass_prefilled:
            kw['prefilled'] = prefilled

        with torch.inference_mode(False), torch.enable_grad():
            return fn(x, v, t, **kw).detach()

    return wrapped, pass_prefilled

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

def unpack_kv_cache(cache: Tensor | tuple[Tensor, int] | None) -> tuple[Tensor | None, int]:
    if is_tensor(cache):
        return cache, cache.shape[-2]
    return default(cache, (None, 0))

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

def ones_times(batch: int, num_modalities: int, device, value: float = 1.) -> Tensor | None:
    return torch.full((batch, num_modalities), value, device = device) if num_modalities > 0 else None

# default function for translating modality length to times (noise level, where 0 is highest noise)

def random_modality_length_to_time_fn(num_modalities: Int['b']) -> Float['b m']:
    batch, device = num_modalities.shape[0], num_modalities.device
    total_modalities = int(num_modalities.amax().item()) if num_modalities.numel() > 0 else 0
    return torch.rand((batch, total_modalities), device = device, dtype = torch.float32)

def default_modality_length_to_time_fn(num_modalities: Int['b']) -> Float['b m']:
    batch, device = num_modalities.shape[0], num_modalities.device
    total_modalities = int(num_modalities.amax().item()) if num_modalities.numel() > 0 else 0

    if total_modalities == 0:
        return torch.empty((batch, 0), device = device, dtype = torch.float32)

    if total_modalities == 1:
        return torch.rand((batch, 1), device = device, dtype = torch.float32)

    num_modalities_float = num_modalities.float()
    rand_num_modalities = torch.floor(torch.rand_like(num_modalities_float) * num_modalities_float)
    seq = torch.arange(total_modalities, device = device)

    prev_decoded_modality = seq.unsqueeze(0) < rand_num_modalities.unsqueeze(1)
    curr_modality_rand_time = torch.rand((batch, total_modalities), device = device, dtype = torch.float32)

    # in paper, they fix previous decoded modalities to 500 / 1000 steps for discrete ddpm, here using flow matching with times 0 - 1 so corresponds to 0.5
    return torch.where(prev_decoded_modality, 0.5, curr_modality_rand_time)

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
            rhs = modality.to(output[-1].device)
            output[-1] = cat((output[-1].reshape(-1), rhs.reshape(-1)), dim = 0)

        else:
            output.append(modality)

    return output

def build_uncond_history(
    sample: ModalitySample,
    uncond_sample: ModalitySample | None,
    num_prompt_parts: int,
    prompt_last_text_len: int,
    null_text_id: int
) -> ModalitySample:
    if not exists(uncond_sample):
        return [null_text_tokens(item, null_text_id) for item in sample]

    gen_parts: list[Any] = []

    if num_prompt_parts > 0 and is_tensor(sample[num_prompt_parts - 1]):
        tail = sample[num_prompt_parts - 1][prompt_last_text_len:]
        if tail.numel() > 0:
            gen_parts.append(null_text_tokens(tail, null_text_id))

    gen_parts.extend(null_text_tokens(item, null_text_id) for item in sample[num_prompt_parts:])
    return concat_contiguous_text([*uncond_sample, *gen_parts])

def to_named_modality_items(
    samples: ModalitySample | list[ModalitySample]
) -> ModalitySample | list[ModalitySample]:
    # swap modality tuple items with their named equivalents, so a sample can be read directly
    # by attribute, e.g. `samples[0][2].tensor`

    if samples and isinstance(samples[0], list):
        return [to_named_modality_items(sample) for sample in samples]

    out = list(samples)
    for i, sample in enumerate(out):
        if isinstance(sample, tuple) and len(sample) >= 2:
            named_item = to_named_modality_item(sample)

            if exists(named_item):
                out[i] = named_item

    return out

def print_modality_sample(
    modality_sample: ModalitySample
):
    output = []

    for sample in modality_sample:
        if isinstance(sample, Chunk):
            sample = sample.item

        if isinstance(sample, str):
            output.append((f'tokens:{sample}', None))
        elif isinstance(sample, ModalityItem):
            output.append((f'modality:{sample.modality_type}', sample.tensor.shape))
        elif isinstance(sample, tuple):
            if len(sample) == 1:
                output.append((f'tokens:{sample[0]}', None))
            else:
                parsed = parse_modality_item(sample)
                if parsed.kind == 'text':
                    output.append(('text', parsed.tensor.shape))
                else:
                    output.append((f'modality:{parsed.modality_type}', parsed.tensor.shape))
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
    tokenized = tensor([*map(ord, text)], device = device, dtype = torch.long) + offset
    return tokenized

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

def softclamp(t, value = 50.):
    return (t / value).tanh() * value

def max_neg_value(t):
    return -torch.finfo(t.dtype).max

def log(t, eps = 1e-20):
    return torch.log(t.clamp(min = eps))

# dataloader related

def collate_fn(data):
    out = []
    for el in data:
        if isinstance(el, list):
            out.append(list(el))
        elif is_tensor(el) or isinstance(el, (ModalityItem, Chunk, str)):
            out.append([el])
        elif isinstance(el, tuple) and len(el) >= 1 and (
            is_modality_key(el[0]) or (len(el) == 2 and is_tensor(el[0]) and not is_tensor(el[1]))
        ):
            out.append([el])
        else:
            out.append(list(el))
    return out

@typecheck
def create_dataloader(dataset: Dataset | Sequence, **kwargs) -> DataLoader:
    kwargs.setdefault('collate_fn', collate_fn)
    return DataLoader(dataset, **kwargs)

# flex attention mask construction
# https://pytorch.org/blog/flexattention/

def flow_weight_vector(instance_weights: list[float | Tensor], flow_tensors: list[Tensor], channel_first: bool) -> Float['t']:
    # per instance loss weights -> a per-token weight vector, already shaped to broadcast over
    # the packed flow tiles along the feature axis

    per_token = []

    for weight, flow_tensor in zip(instance_weights, flow_tensors):
        if is_tensor(weight):
            per_token.append(weight.to(device = flow_tensor.device, dtype = flow_tensor.dtype).reshape(-1))
        else:
            channel_axis = 0 if channel_first else -1
            token_count = flow_tensor.numel() // flow_tensor.shape[channel_axis]
            per_token.append(torch.full((token_count,), weight, device = flow_tensor.device, dtype = flow_tensor.dtype))

    weight = cat(per_token) if per_token else torch.empty((0,), dtype = torch.float32)

    if channel_first:
        return rearrange(weight, 't -> 1 t')

    return rearrange(weight, 't -> t 1')

XM_BLOCK_CAUSAL_ERR = 'explorative modeling (`xm_candidates > 1`) is only supported during causal transfusion with `block_causal = True`'

def select_xm_naive_winners(
    pred_flow: list[Tensor],
    target_flows: list[Tensor],
    weights: list[float | Tensor],
    recon_losses: list[Tensor] | None,
    *,
    xm_k: int,
    total_tokens: int,
    channel_first: bool
) -> tuple[Tensor, list[Tensor], list[Tensor] | None]:
    # per-block winner-takes-all selection over the K noise candidates (naive processing path)

    num_blocks = len(pred_flow) // xm_k
    flat_pattern = 'd ... -> d (...)' if channel_first else '... d -> (...) d'

    best_block_losses, win_pred_flows = [], []
    win_recon_losses = [] if exists(recon_losses) else None

    for blk_i in range(num_blocks):
        base_idx = blk_i * xm_k
        w_vec = flow_weight_vector([weights[blk_i]], [target_flows[base_idx]], channel_first)

        cand_losses = [
            (rearrange((pf - tf.to(pf.dtype)) ** 2, flat_pattern) * w_vec).sum()
            for pf, tf in zip(pred_flow[base_idx : base_idx + xm_k], target_flows[base_idx : base_idx + xm_k])
        ]

        best_val, best_c = stack(cand_losses).min(dim = 0)
        win_idx = base_idx + int(best_c.item())

        best_block_losses.append(best_val)
        win_pred_flows.append(pred_flow[win_idx])
        if exists(win_recon_losses):
            win_recon_losses.append(recon_losses[win_idx])

    flow_loss = stack(best_block_losses).sum() / total_tokens
    return flow_loss, win_pred_flows, win_recon_losses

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

def apply_excluded_mask(mask, is_excluded: Bool['b seq'] | None, b, q_idx, kv_idx):
    if not exists(is_excluded):
        return mask
    q_ex = is_excluded[b, q_idx]
    kv_ex = is_excluded[b, kv_idx]
    # excluded queries keep self-diagonal so softmax never sees an all-False row
    return (mask & ~(q_ex | kv_ex)) | (q_ex & (q_idx == kv_idx))

def row_end_attn_mask(
    attn_row_end: Int['b seq'],
    is_excluded: Bool['b seq'] | None = None
):
    def mask_mod(b, h, q_idx, kv_idx):
        return apply_excluded_mask(kv_idx < attn_row_end[b, q_idx], is_excluded, b, q_idx, kv_idx)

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

        return apply_excluded_mask(clean_attend | noisy_attend | pad_self, is_excluded, b, q_idx, kv_idx)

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

    if len(modalities) == 0:
        return torch.empty((0, 0, 3), device = device, dtype = torch.long)

    processed = []

    for modality in modalities:
        if len(modality) == 0:
            modality = torch.empty((0, 3), device = device, dtype = torch.long)
        else:
            modality = tensor(modality, device = device, dtype = torch.long)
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
    offsets_to_sort = offsets.masked_fill(no_modality_mask, torch.iinfo(offsets.dtype).max)
    _, sorted_indices = offsets_to_sort.sort(dim = -1, stable = True)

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
    batch = modalities.shape[0]
    if seq_len == 0:
        return torch.empty((batch, 0), device = device, dtype = torch.long)

    _, offsets, lengths = modalities.unbind(dim = -1)
    seq = torch.arange(seq_len, device = device)

    if modalities.shape[1] == 0:
        return seq.unsqueeze(0).expand(batch, seq_len).clone()

    seq_view = seq.view(1, 1, -1)
    is_extra_modality_token = (seq_view > offsets.unsqueeze(-1)) & (seq_view < (offsets + lengths).unsqueeze(-1))
    is_any_extra = is_extra_modality_token.any(dim = 1)

    return seq.unsqueeze(0) - is_any_extra.cumsum(dim = -1)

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

    device = default(device, modalities.device)

    if exists(offset):
        offset = pad_left_at_dim(offset, 1, dim = 0)
        modalities = modalities + offset.to(modalities)

    seq = torch.arange(seq_len, device = device)
    type_seq = torch.arange(num_modalities, device = device)

    modality_types = modalities[..., 0]
    left, right = modalities[..., 1:].cumsum(dim = -1).unbind(dim = -1)

    is_instance_for_type = modality_types.unsqueeze(1) == type_seq.view(1, -1, 1)
    seq_view = seq.view(1, 1, -1)
    is_modality_along_seq = (seq_view >= left.unsqueeze(-1)) & (seq_view < right.unsqueeze(-1))

    return is_instance_for_type.unsqueeze(-1) & is_modality_along_seq.unsqueeze(1)

@typecheck
def naive_attn_mask(
    seq_len: int,
    modalities: Int['b m 3'],
    device = None,
    excluded_spans: Int['b e 2'] | None = None
) -> Bool['b i j']:

    device = default(device, modalities.device)
    batch = modalities.shape[0]
    if seq_len == 0:
        return torch.empty((batch, 0, 0), device = device, dtype = torch.bool)

    _, offsets, length = modalities.unbind(dim = -1)
    seq = torch.arange(seq_len, device = device)

    if modalities.shape[1] == 0:
        row_end = (seq + 1).unsqueeze(0).expand(batch, seq_len)
    else:
        ends = offsets + length
        seq_view = seq.view(1, 1, -1)
        in_mod = (seq_view >= offsets.unsqueeze(-1)) & (seq_view < ends.unsqueeze(-1))
        row_end = torch.where(in_mod, ends.unsqueeze(-1), seq_view + 1).amax(dim = 1)

    mask = seq.view(1, 1, -1) < row_end.unsqueeze(-1)

    if exists(excluded_spans):
        starts, ends = excluded_spans.unbind(dim = -1)
        seq_view = seq.view(1, 1, -1)
        is_excluded = ((seq_view >= starts.unsqueeze(-1)) & (seq_view < ends.unsqueeze(-1))).any(dim = 1)
        eye = seq.view(1, -1, 1) == seq.view(1, 1, -1)
        ex_q, ex_k = is_excluded.unsqueeze(2), is_excluded.unsqueeze(1)
        mask = (mask & ~(ex_q | ex_k)) | (ex_q & eye)

    return mask

# unet encoder related function

def stack_same_shape_tensors_with_inverse(tensors: list[Tensor]):

    shape_tensors_dict = defaultdict(list)
    shape_batch_dict = defaultdict(int) # also store a shape -> num tensors dictionary to validate inverse function input
    inverse_index_list = []

    for t in tensors:
        shape = tuple(t.shape)
        batch_el = shape_batch_dict[shape]

        shape_tensors_dict[shape].append(t)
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
            if not isinstance(m, tuple) or len(m) == 0 or not is_tensor(m[0]) or not m[0].is_floating_point():
                return (0, m) if (is_tensor(m) and m.is_floating_point()) else m

            return (0, m[0], m[1] if len(m) > 1 else None)

        modalities = [to_standardized(m) for m in modalities]

    # exact key match (int vs str vs bool never collide; text tuples start with an int tensor)

    modalities, inverse_filter = filter_with_inverse(
        lambda el: isinstance(el, tuple) and len(el) >= 2 and same_modality_key(el[0], modality_type),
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

# sampling related functions (min_p: https://arxiv.org/abs/2407.01082)

def sample_text_token(logits, temperature = 1.0, min_p = 0.1):
    if temperature == 0.:
        return logits.argmax(dim = -1, keepdim = True)

    probs = (logits.float() / temperature).softmax(dim = -1)
    if min_p > 0.:
        limit = min_p * probs.amax(dim = -1, keepdim = True)
        probs = probs.masked_fill(probs < limit, 0.)
        probs = probs / probs.sum(dim = -1, keepdim = True).clamp_min(1e-12)
    return torch.multinomial(probs, 1)

def parse_forced_modality_at_start(force_modality_at_start):
    """ normalize `force_modality_at_start` to a (modality_type, shape) tuple """

    if isinstance(force_modality_at_start, tuple):
        return force_modality_at_start

    return force_modality_at_start, None

# unified modality configuration (discrete, continuous, and learned token blocks)

@dataclass
class Modality:
    # specify exactly one of `num_tokens` (discrete), `dim_latent` (continuous flow matching), or `num_learned_tokens` (learned token block; 1 = CLS, N = any block)
    num_tokens: int | None = None
    dim_latent: int | None = None
    num_learned_tokens: int | None = None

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

    # learned token block
    init_std: float = 0.02
    head: Module | None = None
    pos_width: int | None = None

    # attention policy (compiles into Transfusion's modality attention rules)
    attend_to: ModalitySelector | None = None
    ignore: ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | None = None
    attended_by: ModalitySelector | None = None
    self_attn: AttnRuleValue | None = None
    cross_attn: Literal['causal', 'full'] = 'causal'

    # mixture-of-transformers expert routing (`None`/`False` shares default trunk, `True` creates dedicated expert, shared key shares an expert)
    expert: bool | ModalityKey | None = None

    def __post_init__(self):
        num_kinds = int(exists(self.num_tokens)) + int(exists(self.dim_latent)) + int(exists(self.num_learned_tokens))
        assert num_kinds == 1, \
            'Modality must specify exactly one of `num_tokens` (discrete), `dim_latent` (continuous), or `num_learned_tokens` (learned token block)'

        if exists(self.expert) and not isinstance(self.expert, bool):
            assert (isinstance(self.expert, str) and len(self.expert) > 0) or (isinstance(self.expert, int) and self.expert >= 0), \
                f'`expert` must be a bool, non-empty str, or non-negative int, received {self.expert!r}'

        if exists(self.num_tokens):
            assert self.num_tokens > 0, '`num_tokens` must be positive'

        if exists(self.dim_latent):
            assert self.dim_latent > 0, '`dim_latent` must be positive'

        if exists(self.num_learned_tokens):
            assert self.num_learned_tokens > 0, '`num_learned_tokens` must be positive'
            if not exists(self.pos_width):
                self.pos_width = 0
            assert self.pos_width in (0, 1, self.num_learned_tokens), \
                f'learned token block `pos_width` must be 0, 1, or num_learned_tokens ({self.num_learned_tokens}), received {self.pos_width}'

    @property
    def is_discrete(self) -> bool:
        return exists(self.num_tokens)

    @property
    def is_continuous(self) -> bool:
        return exists(self.dim_latent)

    @property
    def is_learned(self) -> bool:
        return exists(self.num_learned_tokens)

class LearnedTokenInfo(NamedTuple):
    key: ModalityKey
    slot: int
    num_tokens: int
    head: Module | None
    init_std: float
    pos_width: int = 0

class LearnedTokenRegistry(NamedTuple):
    keys: tuple[ModalityKey, ...]
    tokens: nn.ParameterList
    heads: ModuleList
    info: dict[ModalityKey, LearnedTokenInfo]

def build_learned_token_modalities(
    entries: list[tuple[ModalityKey, Modality]],
    *,
    dim: int
) -> LearnedTokenRegistry:
    tokens, heads, info = nn.ParameterList([]), ModuleList([]), {}

    for slot, (key, cfg) in enumerate(entries):
        tokens.append(nn.Parameter(torch.randn(cfg.num_learned_tokens, dim) * cfg.init_std))
        heads.append(cfg.head)
        info[key] = LearnedTokenInfo(key, slot, cfg.num_learned_tokens, cfg.head, cfg.init_std, default(cfg.pos_width, 0))

    return LearnedTokenRegistry(tuple(k for k, _ in entries), tokens, heads, info)

def resolve_modality_experts(
    entries: list[tuple[ModalityKey, Modality]],
    modality_experts: bool | Sequence[ModalityKey] | dict[ModalityKey, bool | ModalityKey] | None = None
) -> tuple[tuple[ModalityKey, ...], dict[ModalityKey, int], dict[ModalityKey, int]]:
    keys = {k for k, _ in entries}
    top_map: dict[ModalityKey, bool | ModalityKey] = {}

    if modality_experts is True:
        top_map = {k: True for k in keys}
    elif isinstance(modality_experts, dict):
        for k, v in modality_experts.items():
            assert k in keys, f'unknown modality {k!r} in `modality_experts`, registered: {list(keys)}'
            top_map[k] = v
    elif exists(modality_experts) and modality_experts is not False:
        assert not isinstance(modality_experts, str), '`modality_experts` must be a bool, dict, or sequence of modality keys'
        for k in modality_experts:
            assert k in keys, f'unknown modality {k!r} in `modality_experts`, registered: {list(keys)}'
            top_map[k] = True

    expert_keys: list[ModalityKey] = ['default']
    mod_to_expert_key: dict[ModalityKey, ModalityKey] = {}

    for key, cfg in entries:
        spec = cfg.expert if exists(cfg.expert) else top_map.get(key, False)
        if spec is False or not exists(spec) or spec == 'default':
            exp_key = 'default'
        elif spec is True:
            assert key != 'default', 'cannot use `expert = True` on a modality named "default"'
            exp_key = key
        else:
            assert (isinstance(spec, str) and len(spec) > 0) or (isinstance(spec, int) and not isinstance(spec, bool) and spec >= 0), \
                f'expert key must be a bool, non-empty str, or non-negative int, received {spec!r}'
            exp_key = spec

        if exp_key not in expert_keys:
            expert_keys.append(exp_key)
        mod_to_expert_key[key] = exp_key

    key_to_id = {k: i for i, k in enumerate(expert_keys)}
    mod_to_id = {k: key_to_id[ek] for k, ek in mod_to_expert_key.items()}
    return tuple(expert_keys), key_to_id, mod_to_id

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
        channel_firsts, to_shape_fns, default_shapes, num_dims, add_pos_embs, encoders, decoders, pre_posts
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
) -> tuple[list[tuple[ModalityKey, Modality]], list[tuple[ModalityKey, Modality]], list[tuple[ModalityKey, Modality]], list[ModalityKey]]:
    if not exists(modalities):
        return [], [], [], []

    items = modalities.items() if isinstance(modalities, dict) else enumerate(modalities)

    continuous: list[tuple[ModalityKey, Modality]] = []
    discrete: list[tuple[ModalityKey, Modality]] = []
    learned_entries: list[tuple[ModalityKey, Modality]] = []
    ordered_keys: list[ModalityKey] = []

    for key, cfg in items:
        assert (isinstance(key, str) and len(key) > 0) or (isinstance(key, int) and not isinstance(key, bool) and key >= 0), \
            f'modality key must be a non-empty str or non-negative int, received {key!r}'
        assert key != 'text', '`text` is reserved for the built-in language stream'

        if isinstance(cfg, dict):
            cfg = Modality(**cfg)

        assert isinstance(cfg, Modality), f'modality {key!r} must be a Modality or dict, received {type(cfg).__name__}'

        ordered_keys.append(key)
        if cfg.is_learned:
            learned_entries.append((key, cfg))
        elif cfg.is_discrete:
            discrete.append((key, cfg))
        else:
            continuous.append((key, cfg))

    return continuous, discrete, learned_entries, ordered_keys

def resolve_modality_time_dists(
    continuous_entries: list[tuple[ModalityKey, Modality]],
    modality_time_dist: TimeDistSpec = None,
    default_time_dist: TimeDist = None
) -> tuple[TimeDist, ...]:
    num_modalities = len(continuous_entries)

    if isinstance(modality_time_dist, dict):
        unknown = set(modality_time_dist) - {key for key, _ in continuous_entries}
        assert not unknown, f'unknown modality keys in `modality_time_dist`: {sorted(unknown, key = str)}'
        overrides = tuple(modality_time_dist.get(key) for key, _ in continuous_entries)
    elif isinstance(modality_time_dist, (tuple, list)):
        assert len(modality_time_dist) == num_modalities, \
            f'`modality_time_dist` length ({len(modality_time_dist)}) must match continuous modalities ({num_modalities})'
        overrides = tuple(modality_time_dist)
    else:
        overrides = (modality_time_dist,) * num_modalities

    return tuple(
        default(cfg.time_dist, default(override, default_time_dist))
        for (_, cfg), override in zip(continuous_entries, overrides)
    )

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
        with torch.no_grad(), temp_eval(dmod.encoder):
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
    commit_context_time: float = 1.,
    pbar = None
) -> int:
    device = model.device
    dmod = model.get_discrete_modality_info(curr_discrete_key)
    past_times = ones_times(1, num_past_modalities, device, value = commit_context_time)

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

        logits = model.to_text_logits(embed[:, -1:])[0, 0]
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
            times = times.unsqueeze(-1)

        t32 = times.float()
        freqs = t32.unsqueeze(-1) * (self.weights.float() * (2. * math.pi))
        out = cat((t32.unsqueeze(-1), freqs.sin(), freqs.cos()), dim = -1)
        return out.to(self.weights.dtype)

# lightweight rotary helpers (precompute paired cos/sin once per Transformer.forward)

def _precompute_rotary(freqs: Tensor, seq_len: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if freqs.ndim == 3:
        freqs = freqs.unsqueeze(1)
    if freqs.shape[-2] > seq_len:
        freqs = freqs[..., -seq_len:, :]

    freqs_f = freqs.float()
    c1, c2 = freqs_f.cos().unflatten(-1, (-1, 2)).unbind(dim = -1)
    s1, s2 = freqs_f.sin().unflatten(-1, (-1, 2)).unbind(dim = -1)
    return c1, c2, s1, s2

def _apply_rotary_cos_sin(
    rot: tuple[Tensor, Tensor, Tensor, Tensor],
    t: Tensor,
    out_dtype: torch.dtype
) -> Tensor:
    c1, c2, s1, s2 = rot
    rot_dim = c1.shape[-1] * 2
    t_rot = t if rot_dim == t.shape[-1] else t[..., :rot_dim]

    x1, x2 = t_rot.unflatten(-1, (-1, 2)).unbind(dim = -1)
    out = stack((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim = -1).flatten(-2).to(out_dtype)

    if rot_dim == t.shape[-1]:
        return out

    return cat((out, t[..., rot_dim:].to(out_dtype)), dim = -1)

# mixture of transformers (MoT) expert routing

class ExpertRoute(NamedTuple):
    single: int | None
    active: tuple[tuple[int, int], ...]
    sizes: tuple[int, ...]
    order: Tensor | None
    inv_order: Tensor | None
    batch_shape: tuple[int, int]
    uniform: bool = False
    is_sorted: bool = False

    @classmethod
    def for_single(cls, expert_id: int, batch: int, seq_len: int) -> ExpertRoute:
        return cls(expert_id, ((expert_id, seq_len),), (seq_len,), None, None, (batch, seq_len), True, True)

    def split(self, t: Tensor | None) -> tuple[Tensor | None, ...]:
        if not exists(t):
            return (None,) * len(self.active)
        if self.uniform:
            if t.ndim >= 2 and t.shape[1] == 1 and self.batch_shape[1] > 1:
                return (t,) * len(self.active)
            if self.is_sorted:
                return t.split(self.sizes, dim = 1)
            return t.index_select(1, self.order).split(self.sizes, dim = 1)
        flat = t.reshape(-1, *t.shape[2:])
        if self.is_sorted:
            return flat.split(self.sizes, dim = 0)
        return flat.index_select(0, self.order).split(self.sizes, dim = 0)

    def merge(self, outs: list[Tensor]) -> Tensor:
        if self.uniform:
            merged = cat(outs, dim = 1)
            return merged if self.is_sorted else merged.index_select(1, self.inv_order)
        b, n = self.batch_shape
        merged = cat(outs, dim = 0)
        if not self.is_sorted:
            merged = merged.index_select(0, self.inv_order)
        return merged.reshape(b, n, *merged.shape[1:])

def build_expert_route(
    expert_ids: ExpertRoute | Int['b n'] | None,
    num_experts: int,
    *,
    ids_cpu: Tensor | None = None,
    device: torch.device | None = None
) -> ExpertRoute | None:
    if isinstance(expert_ids, ExpertRoute):
        return expert_ids

    if num_experts <= 1 or (not exists(expert_ids) and not exists(ids_cpu)):
        return None

    if not exists(ids_cpu):
        if expert_ids.numel() == 0:
            return None
        ids_cpu = expert_ids.detach().cpu()
    elif ids_cpu.numel() == 0:
        return None

    target_device = default(device, expert_ids.device if exists(expert_ids) else ids_cpu.device)
    b, n = ids_cpu.shape
    uniform = b == 1 or bool((ids_cpu == ids_cpu[0:1]).all())
    src_cpu = (ids_cpu[0] if uniform else ids_cpu.reshape(-1)).to(dtype = torch.int64).contiguous()

    nim_ops = get_nim_fast_ops()
    if exists(nim_ops):
        src_buf = tensor_buffer(src_cpu)
        if exists(src_buf):
            m_len = src_cpu.shape[0]
            order_cpu = torch.empty((m_len,), dtype = torch.int64)
            inv_cpu = torch.empty((m_len,), dtype = torch.int64)
            counts_cpu = torch.empty((num_experts,), dtype = torch.int64)
            single_exp, is_sorted = nim_ops.counting_sort_experts(
                src_buf, num_experts,
                tensor_buffer(order_cpu), tensor_buffer(inv_cpu), tensor_buffer(counts_cpu)
            )
            counts = counts_cpu.tolist()
            active = tuple((idx, c) for idx, c in enumerate(counts) if c > 0)
            sizes = tuple(c for _, c in active)
            if single_exp >= 0:
                return ExpertRoute(single_exp, active, sizes, None, None, (b, n), uniform, True)
            if is_sorted:
                return ExpertRoute(None, active, sizes, None, None, (b, n), uniform, True)
            return ExpertRoute(None, active, sizes, order_cpu.to(target_device), inv_cpu.to(target_device), (b, n), uniform, False)

    counts = torch.bincount(src_cpu, minlength = num_experts).tolist()
    active = tuple((idx, c) for idx, c in enumerate(counts) if c > 0)
    sizes = tuple(c for _, c in active)

    if len(active) == 1:
        return ExpertRoute(active[0][0], active, sizes, None, None, (b, n), uniform, True)

    is_sorted = src_cpu.shape[0] <= 1 or bool((src_cpu[1:] >= src_cpu[:-1]).all())
    if is_sorted:
        return ExpertRoute(None, active, sizes, None, None, (b, n), uniform, True)

    order_cpu = src_cpu.argsort(stable = True)
    inv_order_cpu = torch.empty_like(order_cpu)
    inv_order_cpu.scatter_(0, order_cpu, torch.arange(order_cpu.shape[0], dtype = torch.int64))
    return ExpertRoute(None, active, sizes, order_cpu.to(target_device), inv_order_cpu.to(target_device), (b, n), uniform, False)

def route_experts(
    x: Tensor,
    experts: ModuleList,
    route: ExpertRoute | Int['b n'] | None,
    *extra: Tensor | None,
    **kwargs
) -> Tensor:
    if len(experts) == 1 or not exists(route):
        return experts[0](x, *extra, **kwargs)

    if not isinstance(route, ExpertRoute):
        route = build_expert_route(route, len(experts))
        if not exists(route):
            return experts[0](x, *extra, **kwargs)

    if exists(route.single):
        return experts[route.single](x, *extra, **kwargs)

    x_chunks = route.split(x)
    extra_chunks = [route.split(t) for t in extra]
    outs = [
        experts[idx](xc, *(ec[i] for ec in extra_chunks), **kwargs)
        for i, ((idx, _), xc) in enumerate(zip(route.active, x_chunks))
    ]
    return route.merge(outs)

class AdaNorm(Module):
    def __init__(self, dim: int, dim_cond: int, ada_ln_zero_init_bias = -2):
        super().__init__()
        self.layernorm = nn.LayerNorm(dim, elementwise_affine = False)
        self.layernorm_gamma = nn.Parameter(torch.zeros(dim))
        self.layerscale = nn.Parameter(torch.zeros(dim))
        self.to_film = Linear(dim_cond, dim * 2)
        self.to_ada_ln_zero = Linear(dim_cond, dim)

        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)
        nn.init.zeros_(self.to_ada_ln_zero.weight)
        nn.init.constant_(self.to_ada_ln_zero.bias, ada_ln_zero_init_bias)

    def forward(
        self,
        x: Tensor,
        cond: Tensor | None = None,
        is_any_modality: Tensor | None = None,
        *,
        mode: Literal['pre', 'post'] = 'pre',
        modality_only: bool = False
    ) -> Tensor:
        if mode == 'pre':
            x = self.layernorm(x)
            if not exists(cond):
                return x * (self.layernorm_gamma + 1.).to(x.dtype)

            gamma, beta = self.to_film(cond).chunk(2, dim = -1)
            mod = x * (gamma + 1.) + beta
            if modality_only:
                return mod
            return torch.where(is_any_modality.unsqueeze(-1), mod, x * (self.layernorm_gamma + 1.).to(x.dtype))

        if not exists(cond):
            return x * (self.layerscale + 1.).to(x.dtype)

        mod = x * self.to_ada_ln_zero(cond).sigmoid()
        if modality_only:
            return mod
        return torch.where(is_any_modality.unsqueeze(-1), mod, x * (self.layerscale + 1.).to(x.dtype))

# adaptive layernorm and ada-ln zero rolled into one wrapper
# from DiT paper and sota for time conditioning for now

def normalize_adaptive_cond(
    cond: Tensor | None,
    is_any_modality: bool | Tensor | None,
    modality_only: bool,
    *,
    check_xor: bool = False
) -> tuple[Tensor | None, Tensor | None, bool]:
    if exists(cond) and cond.ndim == 2:
        cond = cond.unsqueeze(1)

    if modality_only:
        return cond, None, True

    if check_xor:
        assert not (exists(cond) ^ exists(is_any_modality))

    if not exists(is_any_modality) or is_any_modality is False:
        return None, None, False

    if is_any_modality is True:
        return cond, None, True

    return cond, is_any_modality, False

class AdaptiveWrapper(Module):
    @beartype
    def __init__(
        self,
        fn: Module,
        dim,
        dim_cond,
        ada_ln_zero_init_bias = -2,
        num_experts: int = 1
    ):
        super().__init__()
        self.fn = fn
        self.dim = dim
        self.dim_cond = dim_cond
        self.num_experts = num_experts
        self.ada_norms = ModuleList([AdaNorm(dim, dim_cond, ada_ln_zero_init_bias) for _ in range(num_experts)])

    @typecheck
    def forward(
        self,
        x: Float['b n {self.dim}'],
        cond: Float['... {self.dim_cond}'] | None = None,
        is_any_modality: bool | Bool['b n'] | None = None,
        modality_only = False,
        expert_ids: ExpertRoute | Int['b n'] | None = None,
        _cond_chunks: tuple[Tensor | None, ...] | None = None,
        _mod_chunks: tuple[Tensor | None, ...] | None = None,
        **kwargs
    ):
        cond, is_any_modality, modality_only = normalize_adaptive_cond(
            cond, is_any_modality, modality_only, check_xor = True
        )

        # single-expert fast path (no routing overhead or cond expansion)

        route = None if (self.num_experts == 1 or not exists(expert_ids)) else (
            expert_ids if isinstance(expert_ids, ExpertRoute) else build_expert_route(expert_ids, self.num_experts)
        )

        if not exists(route) or exists(route.single):
            norm = self.ada_norms[route.single if exists(route) else 0]
            h = norm(x, cond, is_any_modality, mode = 'pre', modality_only = modality_only)
            out = self.fn(h, expert_ids = route, **kwargs) if exists(route) else self.fn(h, **kwargs)

            if is_tensor(out):
                return norm(out, cond, is_any_modality, mode = 'post', modality_only = modality_only)

            (out, *rest), tree_spec = tree_flatten(out)
            out = norm(out, cond, is_any_modality, mode = 'post', modality_only = modality_only)
            return tree_unflatten((out, *rest), tree_spec)

        if exists(_cond_chunks):
            cond_c, mod_c = _cond_chunks, _mod_chunks
        else:
            if exists(cond) and cond.shape[:-1] != x.shape[:-1] and not route.uniform:
                cond = cond.expand(*x.shape[:-1], -1)
            cond_c, mod_c = route.split(cond), route.split(is_any_modality)

        # fuse pre-AdaNorm -> FeedForward -> post-AdaNorm into a single expert permute/unpermute

        if isinstance(self.fn, FeedForward):
            x_c = route.split(x)
            outs = []
            for i, (idx, _) in enumerate(route.active):
                norm = self.ada_norms[idx]
                h = norm(x_c[i], cond_c[i], mod_c[i], mode = 'pre', modality_only = modality_only)
                h = self.fn.experts[idx](h)
                outs.append(norm(h, cond_c[i], mod_c[i], mode = 'post', modality_only = modality_only))
            return route.merge(outs)

        def apply_routed_norm(t: Tensor, mode: str) -> Tensor:
            chunks = route.split(t)
            return route.merge([
                self.ada_norms[idx](chunks[i], cond_c[i], mod_c[i], mode = mode, modality_only = modality_only)
                for i, (idx, _) in enumerate(route.active)
            ])

        x = apply_routed_norm(x, 'pre')
        out = self.fn(x, expert_ids = route, **kwargs)

        if is_tensor(out):
            return apply_routed_norm(out, 'post')

        (out, *rest), tree_spec = tree_flatten(out)
        return tree_unflatten((apply_routed_norm(out, 'post'), *rest), tree_spec)

# attention

class RMSNorm(Module):
    def __init__(self, dim, init_scale = 1., eps = 1e-6):
        super().__init__()
        self.dim = dim
        self.init_scale = init_scale
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return F.rms_norm(x, (self.dim,), (self.gamma + self.init_scale).to(x.dtype), eps = self.eps) # use unit offset from Ohad Rubin

# attention residual

def _rms_inv(x: Tensor, eps: float = 1e-6) -> Tensor:
    return torch.rsqrt(x.float().square().mean(dim = -1) + eps)

class AttentionResidual(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** -0.5
        self.norm_keys = RMSNorm(dim)
        self.pseudo_queries = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.pseudo_queries, std = 0.02)

    def forward_fast(self, hiddens: list[Tensor], inv_rms_list: list[Tensor]) -> Tensor:
        # exact algebraic factorization of AttentionResidual:
        # dot(RMSNorm(h_k), q) * scale = (h_k @ ((gamma + init_scale) * q * scale)) * inv_rms_k
        # avoids O(L^2 B N D) stack + RMSNorm recomputation across transformer depth
        dtype = hiddens[0].dtype
        w = ((self.norm_keys.gamma.float() + self.norm_keys.init_scale) * self.pseudo_queries.float() * self.scale).to(dtype)
        sims = [torch.matmul(h, w).float() * inv_r for h, inv_r in zip(hiddens, inv_rms_list)]
        attn = stack(sims, dim = -1).softmax(dim = -1).to(dtype)
        out = attn[..., 0:1] * hiddens[0]
        for k in range(1, len(hiddens)):
            out = out + attn[..., k : k + 1] * hiddens[k]
        return out

    def forward(self, hiddens):
        if isinstance(hiddens, list):
            return self.forward_fast(hiddens, [_rms_inv(h, self.norm_keys.eps) for h in hiddens])

        dtype = hiddens.dtype
        w = ((self.norm_keys.gamma.float() + self.norm_keys.init_scale) * self.pseudo_queries.float() * self.scale).to(dtype)
        inv_r = _rms_inv(hiddens, self.norm_keys.eps)
        sim = torch.matmul(hiddens, w).float() * inv_r
        attn = sim.softmax(dim = -1).to(dtype)
        return torch.matmul(attn.unsqueeze(-2), hiddens).squeeze(-2)

class GEGLU(Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return F.gelu(gates) * x

class FeedForward(Module):
    def __init__(self, dim, expansion_factor = 4., dropout = 0., num_experts: int = 1):
        super().__init__()
        dim_inner = int(dim * expansion_factor * 2 / 3)

        def make_ff():
            return nn.Sequential(
                Linear(dim, dim_inner * 2),
                GEGLU(),
                nn.Dropout(dropout),
                Linear(dim_inner, dim)
            )

        self.experts = ModuleList([make_ff() for _ in range(num_experts)])

    def forward(self, x, expert_ids: ExpertRoute | Int['b n'] | None = None):
        if len(self.experts) == 1 or not exists(expert_ids):
            return self.experts[0](x)
        return route_experts(x, self.experts, expert_ids)

AttnBackend = Literal['default', 'flex', 'triton', 'mps', 'flash']

def resolve_attn_backend(
    attn_backend: AttnBackend | None = None,
    use_flex_attn: bool = False,
    use_triton_attn: bool = False,
    use_mps_attn: bool = False
) -> tuple[bool, bool, bool]:
    if exists(attn_backend):
        assert attn_backend in ('default', 'flex', 'triton', 'mps', 'flash'), \
            f'unknown attn_backend {attn_backend!r}, expected "default", "flex", "triton", "mps", or "flash"'
        assert not (use_flex_attn or use_triton_attn or use_mps_attn), \
            'pass either `attn_backend` or `use_flex_attn`/`use_triton_attn`/`use_mps_attn`, not both'
        if attn_backend == 'flash':
            use_flex_attn, use_triton_attn, use_mps_attn = False, HAS_TRITON, is_mps_transfusion_available()
        else:
            use_flex_attn, use_triton_attn, use_mps_attn = (attn_backend == 'flex'), (attn_backend == 'triton'), (attn_backend == 'mps')
    else:
        assert not (use_flex_attn and (use_triton_attn or use_mps_attn)), 'cannot enable `use_flex_attn` alongside `use_triton_attn` or `use_mps_attn`'

    assert not (use_flex_attn and not exists(flex_attention)), 'flex attention is only available on torch 2.5.0 (nightly) onwards'
    assert not (use_triton_attn and not HAS_TRITON), 'triton is required when `use_triton_attn = True`'
    assert not (use_mps_attn and not is_mps_transfusion_available()), 'MPS with torch.mps.compile_shader is required when `use_mps_attn = True`'
    return use_flex_attn, use_triton_attn, use_mps_attn

class AttnExpert(Module):
    def __init__(
        self,
        dim,
        dim_head = 64,
        heads = 8,
        *,
        gate_values = True,
        learned_value_residual_mix = False,
        qk_rmsnorm = True
    ):
        super().__init__()
        dim_inner = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.qk_rmsnorm = qk_rmsnorm

        self.to_qk = Linear(dim, dim_inner * 2, bias = False)
        self.q_norm = RMSNorm(dim_head) if qk_rmsnorm else None
        self.k_norm = RMSNorm(dim_head) if qk_rmsnorm else None
        self.to_v = Linear(dim, dim_inner, bias = False)
        self.to_learned_value_residual = nn.Sequential(nn.Linear(dim, heads), nn.Sigmoid()) if learned_value_residual_mix else None
        self.to_gates = nn.Linear(dim, heads, bias = False) if gate_values else None
        self.to_out = Linear(dim_inner, dim, bias = False)

    def qkv_tuple(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, n, _ = x.shape
        q, k = self.to_qk(x).view(b, n, 2, self.heads, self.dim_head).unbind(dim = 2)
        if self.qk_rmsnorm:
            q, k = self.q_norm(q), self.k_norm(k)
        v = self.to_v(x).view(b, n, self.heads, self.dim_head)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, x: Tensor, *, mode: Literal['qkv', 'gates', 'val_res', 'out'] = 'qkv') -> Tensor:
        if mode == 'qkv':
            lead = x.shape[:-1]
            q, k = self.to_qk(x).view(*lead, 2, self.heads, self.dim_head).unbind(dim = -3)
            if self.qk_rmsnorm:
                q, k = self.q_norm(q), self.k_norm(k)
            v = self.to_v(x).view(*lead, self.heads, self.dim_head)
            return stack((q, k, v), dim = -3)
        if mode == 'gates':
            return self.to_gates(x)
        if mode == 'val_res':
            return self.to_learned_value_residual(x)
        return self.to_out(x)

class Attention(Module):
    def __init__(
        self,
        dim,
        dim_head = 64,
        heads = 8,
        dropout = 0.,
        softcap_value = 50.,
        use_flex_attn = False,
        use_triton_attn = False,
        use_mps_attn = False,
        attn_backend: AttnBackend | None = None,
        gate_values = True,
        laser = False,
        laser_softclamp_value = 15.,
        learned_value_residual_mix = False,
        qk_rmsnorm = True,
        num_experts: int = 1
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.gate_values = gate_values
        self.learned_value_residual_mix = learned_value_residual_mix

        use_flex_attn, use_triton_attn, use_mps_attn = resolve_attn_backend(attn_backend, use_flex_attn, use_triton_attn, use_mps_attn)
        self.use_flex_attn = use_flex_attn
        self.use_triton_attn = use_triton_attn
        self.use_mps_attn = use_mps_attn

        self.experts = ModuleList([
            AttnExpert(dim, dim_head, heads, gate_values = gate_values, learned_value_residual_mix = learned_value_residual_mix, qk_rmsnorm = qk_rmsnorm)
            for _ in range(num_experts)
        ])

        self.softcap_value = softcap_value
        self._softcap_score_mod = softcap_score_mod(softcap_value) if (exists(softcap_value) and softcap_value > 0.) else None
        self.laser = laser
        self.laser_softclamp_value = laser_softclamp_value
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        attn_mask: Tensor | None = None, # for manual masking
        rotary_emb: Tensor | tuple[Tensor, ...] | None = None,
        cache: Tensor | None = None,
        causal = False,
        block_mask = None, # only passed in for flex attention
        attn_plan: TransfusionAttnPlan | None = None, # block-sparse plan for triton transfusion attention
        return_kv_cache = False,
        return_values = False,
        value_residual: Tensor | None = None,
        expert_ids: ExpertRoute | Int['b n'] | None = None,
        _causal_mask_2d: Tensor | None = None,
        _kv_workspace: tuple[Tensor, int] | None = None
    ):
        device, input_is_cuda, input_is_mps = x.device, x.is_cuda, (x.device.type == 'mps')
        is_decoding_with_cache = exists(cache) or exists(_kv_workspace)

        should_use_flex_attn = self.use_flex_attn and input_is_cuda and not exists(attn_mask) and not is_decoding_with_cache

        # handle maybe mask
        # if receiving kv cache, assume decoding and turn off all masking
        # (an explicit `attn_mask`, `attn_plan`, or `causal` is still honored)

        if is_decoding_with_cache and not exists(attn_mask) and not exists(attn_plan):
            block_mask = attn_mask = attn_plan = None

        assert not (exists(block_mask) and exists(attn_mask))
        assert not (exists(attn_plan) and exists(attn_mask))
        assert not (exists(attn_plan) and exists(block_mask))
        assert not (not self.use_flex_attn and exists(block_mask)), 'you cannot pass in the `block_mask` if `use_flex_attn` was not set to be `True`'
        assert not (not (self.use_triton_attn or self.use_mps_attn) and exists(attn_plan)), 'you cannot pass in `attn_plan` unless `use_triton_attn` or `use_mps_attn` is enabled'

        # per-expert QKV projection & QK RMSNorm -> one shared self-attention across all tokens

        b, n, _ = x.shape
        single_expert = None
        if len(self.experts) == 1 or not exists(expert_ids):
            single_expert = self.experts[0]
        elif isinstance(expert_ids, ExpertRoute) and exists(expert_ids.single):
            single_expert = self.experts[expert_ids.single]

        if exists(single_expert):
            q, k, v = single_expert.qkv_tuple(x)
        else:
            qkv = route_experts(x, self.experts, expert_ids, mode = 'qkv')
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim = 0)

        # value residual

        orig_v = v

        if exists(value_residual):
            if self.learned_value_residual_mix:
                raw_mix = single_expert.to_learned_value_residual(x) if exists(single_expert) else route_experts(x, self.experts, expert_ids, mode = 'val_res')
                mix = raw_mix.transpose(1, 2).unsqueeze(-1)
            else:
                mix = 0.5
            v = v * mix + value_residual * (1. - mix)

        # rotary embeddings

        if exists(rotary_emb):
            rot = rotary_emb if isinstance(rotary_emb, tuple) else _precompute_rotary(rotary_emb, q.shape[-2])
            q = _apply_rotary_cos_sin(rot, q, v.dtype)
            k = _apply_rotary_cos_sin(rot, k, v.dtype)
        elif q.dtype != v.dtype or k.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)

        # handle cache or preallocated no-grad KV workspace

        if exists(_kv_workspace):
            workspace_buf, prefix_len = _kv_workspace
            end_len = prefix_len + k.shape[-2]
            workspace_buf[0, :, :, prefix_len:end_len, :].copy_(k)
            workspace_buf[1, :, :, prefix_len:end_len, :].copy_(v)
            k = workspace_buf[0, :, :, :end_len, :]
            v = workspace_buf[1, :, :, :end_len, :]
            q = q.to(k.dtype)
        elif exists(cache):
            cached_k, cached_v = cache
            k = cat((cached_k.to(k.dtype), k), dim = -2)
            v = cat((cached_v.to(v.dtype), v), dim = -2)

        # maybe kv cache

        if return_kv_cache:
            kv_cache = stack((k, v))

        # laser attention (float32 to avoid fp16 exp(15) overflow & eps underflow)

        orig_v_dtype = v.dtype
        if self.laser:
            v = softclamp(v.float(), self.laser_softclamp_value).exp()

        has_softcap = exists(self.softcap_value) and self.softcap_value > 0.

        if exists(attn_mask) and attn_mask.ndim == 3:
            attn_mask = attn_mask.unsqueeze(1)

        # whether to use triton/mps transfusion attention, flex attention, fused sdpa, or softcapped attention

        dropout_p = self.dropout.p if self.training else 0.
        should_use_triton_attn = self.use_triton_attn and is_valid_triton_device(device) and can_use_triton_transfusion(q, k, v, dropout_p = dropout_p)
        should_use_mps_attn = self.use_mps_attn and input_is_mps and can_use_mps_transfusion(q, k, v, dropout_p = dropout_p)

        if should_use_triton_attn or should_use_mps_attn:
            flash_kw = dict(
                plan = attn_plan,
                causal = False if exists(attn_plan) else causal,
                attn_mask = None if exists(attn_plan) else attn_mask,
                scale = self.scale,
                softclamp_value = self.softcap_value if has_softcap else None
            )
            if should_use_triton_attn:
                out = triton_transfusion_attention(q, k, v, dropout_p = dropout_p, **flash_kw)
            else:
                out = mps_transfusion_attention(q, k, v, **flash_kw)

        elif exists(attn_plan):
            raise AssertionError('attn_plan requires triton or mps attention backend')

        elif should_use_flex_attn and not (self.laser and q.dtype != v.dtype):
            assert not causal, 'causal mask should be constructed in transformer'

            flex_attn_kwargs = dict(block_mask = block_mask)

            if has_softcap:
                flex_attn_kwargs.update(score_mod = self._softcap_score_mod)

            out = flex_attention(q, k, v, **flex_attn_kwargs)

        elif not has_softcap and not self.laser:
            i, j = q.shape[-2], k.shape[-2]
            is_causal = causal and not exists(attn_mask) and i == j

            if causal and not is_causal and i > 1:
                causal_mask = _causal_mask_2d if exists(_causal_mask_2d) else torch.ones((i, j), dtype = torch.bool, device = device).tril_(j - i)
                attn_mask = (attn_mask & causal_mask) if exists(attn_mask) else causal_mask

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask = attn_mask,
                dropout_p = dropout_p,
                is_causal = is_causal
            )

        else:
            q = q * self.scale
            sim = torch.matmul(q, k.transpose(-2, -1))

            if has_softcap:
                sim = softclamp(sim, self.softcap_value)

            mask_value = max_neg_value(sim)

            if causal:
                i, j = sim.shape[-2], sim.shape[-1]
                if i > 1:
                    causal_mask = _causal_mask_2d if exists(_causal_mask_2d) else torch.ones((i, j), dtype = torch.bool, device = device).triu_(j - i + 1)
                    sim = sim.masked_fill(causal_mask, mask_value)

            if exists(attn_mask):
                sim = sim.masked_fill(~attn_mask, mask_value)

            attn = sim.softmax(dim = -1)
            if dropout_p > 0.:
                attn = self.dropout(attn)

            if self.laser:
                out = torch.matmul(attn.float(), v)
            else:
                out = torch.matmul(attn, v)

        # laser attention

        if self.laser:
            out = log(out).to(orig_v_dtype)

        # maybe gate values

        if self.gate_values:
            raw_gates = single_expert.to_gates(x) if exists(single_expert) else route_experts(x, self.experts, expert_ids, mode = 'gates')
            out = out * raw_gates.transpose(1, 2).unsqueeze(-1).sigmoid()

        # combine heads and out per-expert

        out = out.transpose(1, 2).reshape(b, n, -1)
        out = single_expert.to_out(out) if exists(single_expert) else route_experts(out, self.experts, expert_ids, mode = 'out')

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
        use_triton_attn = False,
        use_mps_attn = False,
        attn_backend: AttnBackend | None = None,
        qk_rmsnorm = True,
        use_value_residual = False,
        num_experts: int = 1
    ):
        super().__init__()

        assert depth > 0, '`depth` must be > 0'
        assert num_experts >= 1, '`num_experts` must be >= 1'
        use_flex_attn, use_triton_attn, use_mps_attn = resolve_attn_backend(attn_backend, use_flex_attn, use_triton_attn, use_mps_attn)
        self.use_flex_attn = use_flex_attn
        self.use_triton_attn = use_triton_attn
        self.use_mps_attn = use_mps_attn
        self.use_value_residual = use_value_residual
        self.unet_skips = unet_skips
        self.num_experts = num_experts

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

            skip_proj = ModuleList([Linear(dim * 2, dim, bias = False) for _ in range(num_experts)]) if is_latter_half and unet_skips else None

            attn = Attention(dim = dim, dim_head = dim_head, heads = heads, dropout = dropout, use_flex_attn = use_flex_attn, use_triton_attn = use_triton_attn, use_mps_attn = use_mps_attn, learned_value_residual_mix = not is_first and use_value_residual, laser = attn_laser, qk_rmsnorm = qk_rmsnorm, num_experts = num_experts, **attn_kwargs)

            ff = FeedForward(dim = dim, expansion_factor = ff_expansion_factor, num_experts = num_experts, **{'dropout': dropout, **ff_kwargs})

            attn = AdaptiveWrapper(attn, dim = dim, dim_cond = dim * 4, num_experts = num_experts)
            ff = AdaptiveWrapper(ff, dim = dim, dim_cond = dim * 4, num_experts = num_experts)

            attn_res = ModuleList([AttentionResidual(dim = dim) for _ in range(num_experts)])

            layers.append(ModuleList([skip_proj, attn, ff, attn_res]))

        self.layers = layers
        self.norm = ModuleList([RMSNorm(dim) for _ in range(num_experts)])
        self.has_laser = attn_laser

    def _effective_dtype(self, t: Tensor) -> torch.dtype:
        return torch.get_autocast_dtype(t.device.type) if torch.is_autocast_enabled(t.device.type) else t.dtype

    def _has_mixed_laser_dtype(self, t: Tensor) -> bool:
        return self.has_laser and self._effective_dtype(t) != torch.float32

    def uses_flex_attn(self, t: Tensor) -> bool:
        return t.is_cuda and self.use_flex_attn and not self._has_mixed_laser_dtype(t)

    def uses_custom_attn_plan(self, t: Tensor) -> bool:
        if not (self.use_triton_attn or self.use_mps_attn) or not (1 <= self.dim_head <= 256) or self._has_mixed_laser_dtype(t):
            return False

        device = t.device
        dtype = self._effective_dtype(t)
        dropouts = [layer[1].fn.dropout.p for layer in self.layers] if self.training else ()

        use_triton = (
            self.use_triton_attn
            and is_triton_transfusion_available()
            and is_valid_triton_device(device)
            and is_supported_triton_dtype(dtype, device)
            and all(p < 1. for p in dropouts)
        )
        if use_triton:
            return True

        return (
            self.use_mps_attn
            and device.type == 'mps'
            and is_mps_transfusion_available()
            and is_supported_mps_dtype(dtype)
            and all(p == 0. for p in dropouts)
        )

    @property
    def attn_backend(self) -> AttnBackend:
        if self.use_triton_attn and self.use_mps_attn:
            return 'flash'
        if self.use_triton_attn:
            return 'triton'
        if self.use_mps_attn:
            return 'mps'
        if self.use_flex_attn:
            return 'flex'
        return 'default'

    @attn_backend.setter
    def attn_backend(self, backend: AttnBackend):
        use_flex, use_triton, use_mps = resolve_attn_backend(backend)
        self.use_flex_attn = use_flex
        self.use_triton_attn = use_triton
        self.use_mps_attn = use_mps
        for _, attn_wrap, _, _ in self.layers:
            attn_wrap.fn.use_flex_attn = use_flex
            attn_wrap.fn.use_triton_attn = use_triton
            attn_wrap.fn.use_mps_attn = use_mps

    @typecheck
    def forward(
        self,
        x,
        times: Scalar | Float['b'] | Float['b n'] | None = None,
        attn_mask: Bool['b i j'] | None = None,
        block_mask = None,
        attn_plan: TransfusionAttnPlan | None = None,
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
        stop_at_layer: int | None = None,
        expert_ids: ExpertRoute | Int['b _'] | None = None,
        _kv_workspace: tuple[Tensor, int] | None = None
    ):
        batch, seq_len = x.shape[0], x.shape[1]
        device = x.device
        depth = len(self.layers)

        if exists(stop_at_layer):
            if stop_at_layer < 0:
                stop_at_layer += depth
            assert 0 <= stop_at_layer < depth, f'`stop_at_layer` {stop_at_layer} out of range for depth {depth}'

        early_stop = exists(stop_at_layer) and 0 <= stop_at_layer < (depth - 1)
        active_layers = (stop_at_layer + 1) if early_stop else depth

        is_decoding_with_cache = exists(cache) or exists(_kv_workspace)
        needs_masking = not is_decoding_with_cache

        if exists(cache):
            assert len(cache) >= active_layers, f'kv cache has {len(cache)} layers, expected at least {active_layers}'

        should_use_flex_attn = needs_masking and self.uses_flex_attn(x)
        should_use_custom_plan = needs_masking and self.uses_custom_attn_plan(x)

        assert not (exists(attn_mask) and exists(modality_positions))
        assert not (exists(block_mask) and exists(modality_positions))
        assert not (exists(attn_plan) and exists(modality_positions))

        if isinstance(modality_positions, list):
            modality_positions = modality_positions_to_tensor(modality_positions, device = device)

        # slice to decode_length before time conditioning

        if is_decoding_with_cache:
            assert exists(decode_length) and decode_length > 0, '`decode_length` must be positive when decoding with cache'
            x = x[..., -decode_length:, :]
            if exists(times) and times.ndim >= 2 and times.shape[-1] > decode_length:
                times = times[..., -decode_length:]
            if is_tensor(is_any_modality) and is_any_modality.shape[-1] > decode_length:
                is_any_modality = is_any_modality[..., -decode_length:]
            if is_tensor(expert_ids) and expert_ids.shape[-1] > decode_length:
                expert_ids = expert_ids[..., -decode_length:]

        # handle time

        cond = None

        if exists(times):
            if times.ndim == 0:
                times = times.reshape(1, 1)

            cond = self.to_time_cond(times)

        # create the specialized mask needed for autoregressive text + bidirectional flow attention

        attn_mask_kwargs = dict()

        if needs_masking:
            if causal_mask:
                if should_use_custom_plan:
                    attn_plan = TransfusionAttnPlan.causal()
                elif should_use_flex_attn:
                    bm_key = ('causal', device.type, device.index, seq_len)
                    block_mask = get_lru_cache(self, '_causal_block_mask_cache', max_size = 32).get_or_build(
                        bm_key,
                        lambda: create_block_mask(causal, B = None, H = None, Q_LEN = seq_len, KV_LEN = seq_len, _compile = True, device = device)
                    )
                    attn_mask_kwargs.update(block_mask = block_mask)
                else:
                    attn_mask_kwargs.update(causal = True)

            if exists(modality_positions):
                assert not causal_mask

                if should_use_custom_plan:
                    attn_plan = TransfusionAttnPlan.from_modality_positions(seq_len, modality_positions, excluded_spans = excluded_spans)
                elif should_use_flex_attn:
                    transfusion_mask_fn = transfusion_attn_mask(modality_positions, excluded_spans = excluded_spans)
                    block_mask = create_block_mask(transfusion_mask_fn, B = batch, H = None, Q_LEN = seq_len, KV_LEN = seq_len, _compile = True, device = device)
                    attn_mask_kwargs.update(block_mask = block_mask)
                else:
                    attn_mask = naive_attn_mask(seq_len, modality_positions, excluded_spans = excluded_spans, device = device)
                    attn_mask_kwargs.update(attn_mask = attn_mask)
        elif causal_mask and decode_length > 1 and not exists(attn_mask) and not exists(attn_plan):
            # prevent future leakage when decoding multiple tokens causally against a prefix KV cache
            attn_mask_kwargs.update(causal = True)

        # explicit mask or plan is honored even when decoding with a cache

        if exists(attn_mask):
            if attn_mask.ndim == 3:
                attn_mask = attn_mask.unsqueeze(1)
            attn_mask_kwargs.update(attn_mask = attn_mask)

        if exists(block_mask):
            attn_mask_kwargs.update(block_mask = block_mask)

        if exists(attn_plan):
            attn_mask_kwargs.update(attn_plan = attn_plan)

        # precompute 2D causal mask once across all layers when manual or SDPA causal mask is needed

        if attn_mask_kwargs.get('causal', False):
            q_len = x.shape[1]
            if q_len > 1:
                prefix_len = _kv_workspace[1] if exists(_kv_workspace) else (cache[0].shape[-2] if exists(cache) else 0)
                kv_len = prefix_len + q_len
                first_attn = self.layers[0][1].fn
                uses_manual = (exists(first_attn.softcap_value) and first_attn.softcap_value > 0.) or first_attn.laser
                if uses_manual:
                    attn_mask_kwargs['_causal_mask_2d'] = torch.ones((q_len, kv_len), dtype = torch.bool, device = device).triu_(kv_len - q_len + 1)
                elif q_len != kv_len or exists(attn_mask):
                    attn_mask_kwargs['_causal_mask_2d'] = torch.ones((q_len, kv_len), dtype = torch.bool, device = device).tril_(kv_len - q_len)

        if not exists(is_any_modality) and exists(modality_positions):
            if modality_positions.numel() == 0:
                is_any_modality = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)
            else:
                num_modalities = int(modality_positions[..., 0].amax().item()) + 1
                is_any_modality = modality_positions_to_is_modality_mask(seq_len, modality_positions, num_modalities = num_modalities).any(dim = 1).any(dim = 1)
            if is_decoding_with_cache and is_any_modality.shape[-1] > decode_length:
                is_any_modality = is_any_modality[..., -decode_length:]

        # precompute rotary cos/sin once across all layers

        rotary_cos_sin = _precompute_rotary(rotary_emb, x.shape[1]) if exists(rotary_emb) else None

        # precompute zero-sync MoT expert routing plan once across all layers

        expert_route = build_expert_route(expert_ids, self.num_experts)

        # normalize & pre-split adaptive conditioning once for multi-expert MoT

        eff_cond, eff_is_mod, eff_mod_only = normalize_adaptive_cond(cond, is_any_modality, modality_only)

        multi_expert = exists(expert_route) and not exists(expert_route.single)
        if multi_expert:
            split_cond = eff_cond
            if exists(split_cond) and split_cond.shape[:-1] != x.shape[:-1] and not expert_route.uniform:
                split_cond = split_cond.expand(*x.shape[:-1], -1)
            cond_chunks = expert_route.split(split_cond)
            mod_chunks = expert_route.split(eff_is_mod)
        else:
            cond_chunks = mod_chunks = None

        # adaptive layernorm kwargs, which handles text and modality tokens differently

        adaptive_kwargs = dict(
            cond = eff_cond,
            modality_only = eff_mod_only,
            is_any_modality = eff_is_mod,
            expert_ids = expert_route,
            _cond_chunks = cond_chunks,
            _mod_chunks = mod_chunks
        )

        # handle cache / preallocated workspace

        iter_cache = iter(cache) if exists(cache) else None
        ws_tensor, ws_prefix = _kv_workspace if exists(_kv_workspace) else (None, 0)

        # transformer layers as usual, using mask from above

        skips = []
        value_residual = None

        new_cache = [] if return_kv_cache else None
        hiddens = [x]
        inv_rms_list = [_rms_inv(x)]
        if multi_expert:
            x_splits, rms_splits = expert_route.split(x), expert_route.split(inv_rms_list[0])
            expert_hiddens = [[chunk] for chunk in x_splits]
            expert_inv_rms = [[chunk] for chunk in rms_splits]

        single_expert_idx = expert_route.single if (exists(expert_route) and exists(expert_route.single)) else 0

        for ind, (skip_proj, attn, ff, attn_res) in enumerate(self.layers):
            layer = ind + 1

            # skip connection

            is_first_half = layer <= (depth // 2)
            is_later_half = not is_first_half

            if self.unet_skips and is_first_half:
                skips.append(x)

            if is_later_half and exists(skip_proj):
                skip = skips.pop()

                residual = x
                x = cat((x, skip), dim = -1)
                x = (skip_proj[single_expert_idx](x) if not multi_expert else route_experts(x, skip_proj, expert_route)) + residual

            # attention and feedforward

            need_values = self.use_value_residual and ind == 0
            layer_ws = (ws_tensor[ind], ws_prefix) if exists(ws_tensor) else None

            attn_out = attn(
                x,
                rotary_emb = rotary_cos_sin,
                cache = next(iter_cache, None) if exists(iter_cache) else None,
                return_kv_cache = return_kv_cache,
                return_values = need_values,
                value_residual = value_residual,
                _kv_workspace = layer_ws,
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

            inv_rms = _rms_inv(x)
            inv_rms_list.append(inv_rms)

            if not multi_expert:
                x = attn_res[single_expert_idx].forward_fast(hiddens, inv_rms_list)
            else:
                x_splits, rms_splits = expert_route.split(x), expert_route.split(inv_rms)
                outs = []
                for i, (idx, _) in enumerate(expert_route.active):
                    expert_hiddens[i].append(x_splits[i])
                    expert_inv_rms[i].append(rms_splits[i])
                    outs.append(attn_res[idx].forward_fast(expert_hiddens[i], expert_inv_rms[i]))
                x = expert_route.merge(outs)

        if not early_stop:
            assert len(skips) == 0
            x = self.norm[single_expert_idx](x) if not multi_expert else route_experts(x, self.norm, expert_route)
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

class EmbeddedChunks(NamedTuple):
    tokens: Tensor
    times: Tensor
    is_mod: Tensor
    rot_pos: Tensor
    mod_ids: Tensor
    chunk_ids: Tensor
    roles: Tensor
    expert_ids: Tensor
    metas: list[ChunkMeta]
    rot_ends: list[int]
    p_chunks: list[tuple[int, ModalityKey, int, Tensor | None]]
    c_token_locs: list[tuple[int, int, int, ModalityKey]]
    num_cont: int
    next_rot: int

class _PrefillPrefix(NamedTuple):
    cache: Tensor
    seq_len: int
    chunk_ids: Tensor
    roles: Tensor
    mod_ids: Tensor
    metas: tuple[ChunkMeta, ...]
    rot_ends: tuple[int, ...]

class _PrefillStream(NamedTuple):
    chunks: EmbeddedChunks
    prefix: _PrefillPrefix | None
    all_metas: list[ChunkMeta]
    all_chunk_ids: Tensor
    all_roles: Tensor
    all_mod_ids: Tensor
    all_rot_ends: tuple[int, ...]
    chunk_attn: Tensor

class _PromptMeasurement(NamedTuple):
    seq_len: int
    tokens_seen: int
    num_past: int
    mod_ids: Tensor | None
    chunk_ids: Tensor | None
    roles: Tensor | None
    next_chunk_id: int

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
    cache_mod_ids: Tensor | None = None    # Int[seq_len] - attention modality id of each cached KV token
    cache_chunk_ids: Tensor | None = None  # Int[seq_len] - chunk id of each cached KV token
    cache_roles: Tensor | None = None      # Int[seq_len] - token role of each cached KV token
    chunk_metas: tuple[ChunkMeta, ...] = () # per-chunk metadata for prefix chunks (for forward_learned_tokens / extend_prefill)
    chunk_rot_ends: tuple[int, ...] = ()    # rotary end position of each prefix chunk
    uncond_sample: ModalitySample | None = None
    uncond_tokens_seen: int | None = None
    uncond_seq_len: int | None = None
    uncond_cache_mod_ids: Tensor | None = None
    uncond_cache_chunk_ids: Tensor | None = None
    uncond_cache_roles: Tensor | None = None
    uncond_chunk_metas: tuple[ChunkMeta, ...] = ()
    uncond_chunk_rot_ends: tuple[int, ...] = ()

    @property
    def num_bytes(self) -> int:
        total = self.cache.numel() * self.cache.element_size()
        if exists(self.uncond_cache):
            total += self.uncond_cache.numel() * self.uncond_cache.element_size()
        return total

    def to(self, device) -> PrefilledContext:
        def opt_to(t):
            return t.to(device) if exists(t) else None

        return replace(
            self,
            sample = tree_map_tensor_to_device(self.sample, device),
            cache = self.cache.to(device),
            last_logits = self.last_logits.to(device),
            uncond_cache = opt_to(self.uncond_cache),
            cache_mod_ids = opt_to(self.cache_mod_ids),
            cache_chunk_ids = opt_to(self.cache_chunk_ids),
            cache_roles = opt_to(self.cache_roles),
            uncond_sample = tree_map_tensor_to_device(self.uncond_sample, device) if exists(self.uncond_sample) else None,
            uncond_cache_mod_ids = opt_to(self.uncond_cache_mod_ids),
            uncond_cache_chunk_ids = opt_to(self.uncond_cache_chunk_ids),
            uncond_cache_roles = opt_to(self.uncond_cache_roles)
        )

    def strip_forced_prefix(self) -> PrefilledContext:
        if not self.chunk_metas or self.chunk_metas[-1].kind != 'forced':
            return self

        def strip_stream(cache, cids, mids, roles, metas, rot_ends):
            keep = int((cids != len(metas) - 1).sum().item())
            next_rot = max((r for r in rot_ends[:-1] if r >= 0), default = 0)
            def slice_opt(t):
                return t[:keep] if exists(t) else None
            return cache[..., :keep, :], keep, next_rot, slice_opt(mids), slice_opt(cids), slice_opt(roles), metas[:-1], rot_ends[:-1]

        cache, keep, next_rot, mids, cids, roles, metas, rot_ends = strip_stream(
            self.cache, self.cache_chunk_ids, self.cache_mod_ids, self.cache_roles, self.chunk_metas, self.chunk_rot_ends
        )

        u_fields = dict(
            uncond_cache = self.uncond_cache,
            uncond_seq_len = self.uncond_seq_len,
            uncond_tokens_seen = self.uncond_tokens_seen,
            uncond_cache_mod_ids = self.uncond_cache_mod_ids,
            uncond_cache_chunk_ids = self.uncond_cache_chunk_ids,
            uncond_cache_roles = self.uncond_cache_roles,
            uncond_chunk_metas = self.uncond_chunk_metas,
            uncond_chunk_rot_ends = self.uncond_chunk_rot_ends
        )

        if exists(self.uncond_cache):
            if self.uncond_chunk_metas and self.uncond_chunk_metas[-1].kind == 'forced' and exists(self.uncond_cache_chunk_ids):
                u_cache, u_len, u_rot, u_mod_ids, u_chunk_ids, u_roles, u_metas, u_rot_ends = strip_stream(
                    self.uncond_cache, self.uncond_cache_chunk_ids, self.uncond_cache_mod_ids,
                    self.uncond_cache_roles, self.uncond_chunk_metas, self.uncond_chunk_rot_ends
                )
                u_fields.update(
                    uncond_cache = u_cache,
                    uncond_seq_len = u_len,
                    uncond_tokens_seen = u_rot,
                    uncond_cache_mod_ids = u_mod_ids,
                    uncond_cache_chunk_ids = u_chunk_ids,
                    uncond_cache_roles = u_roles,
                    uncond_chunk_metas = u_metas,
                    uncond_chunk_rot_ends = u_rot_ends
                )
            else:
                u_fields.update(uncond_cache = self.uncond_cache[..., :keep, :], uncond_seq_len = keep, uncond_tokens_seen = next_rot)

        return replace(
            self,
            cache = cache,
            tokens_seen = next_rot,
            seq_len = keep,
            cache_mod_ids = mids,
            cache_chunk_ids = cids,
            cache_roles = roles,
            chunk_metas = metas,
            chunk_rot_ends = rot_ends,
            **u_fields
        )


@dataclass
class _SamplingState:
    # per-sample state for `sample_many` - each sample walks the same state machine as `sample_one`

    sample: ModalitySample # parts assembled so far - text tensors and (modality_type, modality) tuples
    curr_seq: Tensor # the text tensor currently being built (the last part of `sample`)
    last_token: Tensor | None # last sampled text token, embedded on the next text decoding step

    phase: str = 'text' # 'text', 'modality', 'discrete', or 'done'
    batch_idx: int = 0 # original index in `prompts` for velocity guidance callbacks
    prefilled: PrefilledContext | None = None # prefix context exposed to `velocity_guide_fn(..., prefilled = ...)`
    cache: Tensor | None = None # kv cache of everything decoded so far
    uncond_cache: Tensor | None = None # optional prefilled unconditional kv cache for CFG
    uncond_sample: ModalitySample | None = None # optional explicit unconditional prompt parts for CFG
    uncond_tokens_seen: int | None = None # rotary position for explicit unconditional prompt
    uncond_cache_mod_ids: Tensor | None = None # Int[u_seq_len] - attention modality ids for explicit uncond cache
    uncond_cache_chunk_ids: Tensor | None = None # Int[u_seq_len] - chunk ids for explicit uncond cache
    uncond_cache_roles: Tensor | None = None # Int[u_seq_len] - roles for explicit uncond cache
    cache_mod_ids: Tensor | None = None # Int[seq_len] - attention modality id of each cached KV token (when custom attn_rules active)
    cache_chunk_ids: Tensor | None = None # Int[seq_len] - chunk id of each cached KV token
    cache_roles: Tensor | None = None # Int[seq_len] - token role of each cached KV token
    next_chunk_id: int = 0 # monotonically increasing chunk id for newly generated chunks
    curr_chunk_id: int = 0 # chunk id of the currently decoding text/discrete chunk
    prompt_last_text_len: int = 0 # token count of prompt's last text tensor (so newly generated text isn't lost in uncond_history)
    tokens_seen: int = 0 # rotary position of the next token to decode - +1 per text token, +1 per modality instance
    num_past_modalities: int = 0 # number of previously decoded modalities, for the unconditional time conditioning
    curr_modality_id: int | None = None # modality type currently being decoded
    modality_shape: tuple[int, ...] | None = None # latent shape of the modality currently being decoded
    modality_length: int | None = None # number of latent tokens of the modality currently being decoded
    proj_shape: tuple[int, ...] | None = None # post-latent_to_model axial shape (differs from modality_shape for downsampling UNets)
    proj_length: int | None = None # number of transformer tokens for the modality currently being decoded
    dim_latent: int | None = None # latent dimension of the modality currently being decoded
    curr_discrete_key: ModalityKey | None = None # discrete modality key currently being decoded
    discrete_tokens: list[int] | None = None # unshifted discrete tokens collected so far
    discrete_shape: tuple[int, ...] | None = None # target shape for shaped discrete modality decoding
    discrete_target_len: int | None = None # target token count when shaped
    needs_finalize_discrete: bool = False # whether final discrete token must be committed before [eod]
    num_tokens: int = 0 # total decoded tokens, for the max length budget
    needs_commit_last_token: bool = False # whether a newly sampled [som] still needs to be appended to the kv cache

def eval_prefix_attn_rule(
    rules_dev: Tensor,
    query_mod_id: int,
    query_chunk_id: int | Tensor,
    mod_ids: Tensor,
    chunk_ids: Tensor | None = None,
    roles: Tensor | None = None,
    *,
    is_new_chunk: bool = False
) -> Tensor:
    rule_vals = rules_dev[query_mod_id, mod_ids]
    if is_new_chunk or not exists(chunk_ids):
        allowed = rule_vals >= ATTN_CAUSAL
    else:
        same_chunk = (chunk_ids == query_chunk_id) & (mod_ids == query_mod_id)
        allowed = torch.where(same_chunk, rule_vals != ATTN_NONE, rule_vals >= ATTN_CAUSAL)
    if exists(roles):
        allowed = allowed & (roles != ROLE_PAD)
    return allowed

class ArBatchSession:
    # grow-by-2x shared kv workspace for autoregressive text/discrete decoding

    def __init__(self, model: Transfusion, group: list[_SamplingState], max_length: int, rules_dev: Tensor | None = None):
        self.model = model
        self.group = group
        self.rules_dev = rules_dev
        self.device = model.device
        self.batch = len(group)
        self.init_lens = [state.cache.shape[-2] for state in group]
        self.max_init = max(self.init_lens)
        self.uniform_init = all(init_len == self.max_init for init_len in self.init_lens)

        first_cache = group[0].cache
        raw_cap = max(self.max_init + 32, min(self.max_init + max_length + 4, self.max_init + 256))
        self.capacity = ((raw_cap + 7) // 8) * 8
        self.workspace = torch.empty(
            (first_cache.shape[0], 2, self.batch, first_cache.shape[3], self.capacity, first_cache.shape[5]),
            device = self.device, dtype = first_cache.dtype
        )

        for batch_idx, (init_len, state) in enumerate(zip(self.init_lens, group)):
            self.workspace[:, :, batch_idx : batch_idx + 1, :, :init_len, :].copy_(state.cache)
            if init_len < self.max_init:
                self.workspace[:, :, batch_idx, :, init_len : self.max_init, :].zero_()

        self.steps = 0
        self.flushed = False
        self.use_rules = exists(rules_dev)
        self.step_mod_ids: list[list[int]] | None = [[] for _ in range(self.batch)] if self.use_rules else None
        self.step_chunk_ids: list[list[int]] | None = [[] for _ in range(self.batch)] if self.use_rules else None

    def _ensure_capacity(self, needed: int):
        if needed <= self.capacity:
            return

        new_capacity = ((max(needed, self.capacity * 2) + 7) // 8) * 8
        new_workspace = torch.empty((*self.workspace.shape[:4], new_capacity, self.workspace.shape[5]), device = self.device, dtype = self.workspace.dtype)
        cur_len = self.max_init + self.steps
        new_workspace[..., :cur_len, :].copy_(self.workspace[..., :cur_len, :])
        self.workspace = new_workspace
        self.capacity = new_capacity

    def _query_mod_id(self, state: _SamplingState) -> int:
        if state.phase == 'discrete' and exists(state.curr_discrete_key):
            return self.model.attn_mod_key_to_id[state.curr_discrete_key]
        if state.phase == 'modality' and exists(state.curr_modality_id):
            return self.model.attn_mod_key_to_id[self.model.continuous_id_to_key[state.curr_modality_id]]
        return 0

    def step(self) -> Tensor:
        model, device = self.model, self.device
        cur_pos = self.max_init + self.steps
        self._ensure_capacity(cur_pos + 1)

        last_tokens = stack([state.last_token for state in self.group], dim = 0)
        x = model.text_embed(last_tokens)

        positions = tensor([state.tokens_seen for state in self.group], device = device, dtype = torch.long)
        rotary_emb = model.rotary_emb(positions).view(self.batch, 1, 1, -1)
        query_mod_ids = [self._query_mod_id(state) for state in self.group] if self.use_rules else None

        if self.uniform_init and not self.use_rules:
            mask = None
        else:
            mask = torch.zeros((self.batch, 1, cur_pos + 1), device = device, dtype = torch.bool)
            for batch_idx, (init_len, state) in enumerate(zip(self.init_lens, self.group)):
                if init_len > 0:
                    if self.use_rules and exists(state.cache_mod_ids):
                        mask[batch_idx, 0, :init_len] = eval_prefix_attn_rule(
                            self.rules_dev, query_mod_ids[batch_idx], state.curr_chunk_id,
                            state.cache_mod_ids[:init_len],
                            state.cache_chunk_ids[:init_len] if exists(state.cache_chunk_ids) else None,
                            state.cache_roles[:init_len] if exists(state.cache_roles) else None
                        )
                    else:
                        mask[batch_idx, 0, :init_len] = True

                if self.steps > 0:
                    if self.use_rules:
                        step_mod_ids = tensor(self.step_mod_ids[batch_idx], device = device, dtype = torch.long)
                        step_chunk_ids = tensor(self.step_chunk_ids[batch_idx], device = device, dtype = torch.long)
                        mask[batch_idx, 0, self.max_init : cur_pos] = eval_prefix_attn_rule(
                            self.rules_dev, query_mod_ids[batch_idx], state.curr_chunk_id, step_mod_ids, step_chunk_ids
                        )
                    else:
                        mask[batch_idx, 0, self.max_init : cur_pos] = True

                mask[batch_idx, 0, cur_pos] = True

        ar_expert_ids = model._token_id_to_expert[last_tokens.clamp(0, model._token_id_to_expert.shape[0] - 1)] if model.num_experts > 1 else None

        embed = model.transformer(
            x,
            decode_length = 1,
            rotary_emb = rotary_emb,
            attn_mask = mask,
            return_kv_cache = False,
            expert_ids = ar_expert_ids,
            _kv_workspace = (self.workspace, cur_pos)
        )

        self.steps += 1
        for batch_idx, state in enumerate(self.group):
            state.uncond_cache = None

            if self.use_rules:
                query_mod_id = query_mod_ids[batch_idx]
                self.step_mod_ids[batch_idx].append(query_mod_id)
                self.step_chunk_ids[batch_idx].append(state.curr_chunk_id)

                if exists(state.cache_mod_ids):
                    state.cache_mod_ids = cat((state.cache_mod_ids, tensor([query_mod_id], device = device, dtype = torch.long)))
                if exists(state.cache_chunk_ids):
                    state.cache_chunk_ids = cat((state.cache_chunk_ids, tensor([state.curr_chunk_id], device = device, dtype = torch.long)))
                if exists(state.cache_roles):
                    state.cache_roles = cat((state.cache_roles, tensor([ROLE_CAUSAL], device = device, dtype = torch.long)))

            state.tokens_seen += 1
            state.needs_commit_last_token = False

        return embed

    def flush(self):
        if self.flushed or self.steps == 0:
            self.flushed = True
            return

        self.flushed = True
        end_pos = self.max_init + self.steps

        for batch_idx, (init_len, state) in enumerate(zip(self.init_lens, self.group)):
            kv = self.workspace[:, :, batch_idx : batch_idx + 1]
            state.cache = kv[..., :end_pos, :].clone() if init_len == self.max_init else cat((kv[..., :init_len, :], kv[..., self.max_init : end_pos, :]), dim = -2)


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
        modality_time_dist: TimeDistSpec = None,
        modalities: dict[ModalityKey, dict | Modality] | list[dict | Modality] | tuple[dict | Modality, ...] | None = None,
        modality_experts: bool | Sequence[ModalityKey] | dict[ModalityKey, bool | ModalityKey] | None = None,
        attn_rules: dict[tuple[ModalityKey, ModalityKey], AttnRuleValue] | Tensor | list | tuple | None = None,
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
        eps = 5e-2,
        prob_uncond = 0.1,
        modality_processing: str = DEFAULT_PROCESSING_STRATEGY, # which strategy to use for processing a batch of interspersed text + modalities, see `PROCESSING_STRATEGIES` in `modality_processing.py`
        block_causal: bool = True, # dual-stream [clean context C || noisy modality targets Z] flow matching
        block_causal_context_noise: float = 0., # uniform context-stream noise range delta in [0, 1): samples t_c ~ U(1 - delta, 1) on past context blocks during training
        block_causal_context_clean_prob: float = 0.5, # fraction of past context blocks kept exact clean (t_c = 1.) when `block_causal_context_noise > 0`
        xm_candidates: int = 1, # explorative modeling (Gladstone et al. https://arxiv.org/abs/2607.27372) - best of K noise candidates per block in block-causal transfusion
        xm_antithetic_noise: bool = True # antithetic noise pairing (+z, -z) (Jia et al. https://arxiv.org/abs/2506.06185) across XM candidates to remove Gaussian norm bias
    ):
        super().__init__()

        assert 0. <= block_causal_context_noise < 1., '`block_causal_context_noise` must be in [0., 1.)'
        assert 0. <= block_causal_context_clean_prob <= 1., '`block_causal_context_clean_prob` must be in [0., 1.]'
        assert xm_candidates >= 1, '`xm_candidates` must be at least 1'
        assert not (xm_candidates > 1 and not block_causal), XM_BLOCK_CAUSAL_ERR
        self.block_causal = block_causal
        self.block_causal_context_noise = block_causal_context_noise
        self.block_causal_context_clean_prob = block_causal_context_clean_prob
        self.xm_candidates = xm_candidates
        self.xm_antithetic_noise = xm_antithetic_noise

        self.modality_processing = validate_processing_strategy(modality_processing)

        # parse unified `modalities` + legacy continuous kwargs early so MoT expert count can configure `Transformer`

        dim = transformer['dim'] if isinstance(transformer, dict) else transformer.dim
        unified_continuous, unified_discrete, unified_learned, unified_keys = parse_modalities_config(modalities)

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
        all_entries = [*all_continuous, *unified_discrete, *unified_learned]
        self.expert_keys, self.expert_key_to_id, mod_key_to_expert_id = resolve_modality_experts(all_entries, modality_experts)
        self.num_experts = len(self.expert_keys)

        # transformer

        if isinstance(transformer, dict):
            transformer_kwargs = dict(transformer)
            user_num_experts = transformer_kwargs.pop('num_experts', None)
            if exists(user_num_experts):
                assert user_num_experts >= self.num_experts, \
                    f'Transformer `num_experts` ({user_num_experts}) must be >= required experts ({self.num_experts}: {self.expert_keys})'
            transformer = Transformer(num_experts = default(user_num_experts, self.num_experts), **transformer_kwargs)
        else:
            assert transformer.num_experts >= self.num_experts, \
                f'Transformer has {transformer.num_experts} experts, but modalities require {self.num_experts} ({self.expert_keys})'

        self.transformer = transformer
        self.dim = dim

        legacy_keys = [k for k, _ in legacy_continuous]
        all_cont_keys = [k for k, _ in all_continuous]
        disc_keys = [k for k, _ in unified_discrete]
        learned_keys = [k for k, _ in unified_learned]

        assert len(set((*all_cont_keys, *disc_keys, *learned_keys))) == len(all_cont_keys) + len(disc_keys) + len(learned_keys), \
            f'duplicate modality keys detected across continuous ({all_cont_keys}), discrete ({disc_keys}), and learned ({learned_keys})'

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

        default_time_dist = LogitNormal() if model_output_clean else None
        self.modality_time_dists = resolve_modality_time_dists(all_continuous, modality_time_dist, default_time_dist)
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

        # learned token block modalities (general blocks of N learned tokens; 1 = CLS, non-attended by default)

        learned_reg = build_learned_token_modalities(unified_learned, dim = dim)

        self.learned_token_keys = learned_reg.keys
        self.num_learned_token_modalities = len(learned_reg.keys)
        self.learned_tokens = learned_reg.tokens
        self.learned_token_heads = learned_reg.heads
        self._learned_token_info = learned_reg.info

        # modality-level attention rule table (index 0 = built-in 'text', followed by continuous, discrete, learned)

        self.attn_mod_keys: tuple[ModalityKey, ...] = ('text', *all_cont_keys, *disc_keys, *learned_keys)
        self.attn_mod_kinds: tuple[str, ...] = (
            'text',
            *('continuous',) * len(all_cont_keys),
            *('discrete',) * len(disc_keys),
            *('learned',) * len(learned_keys)
        )
        self.attn_mod_key_to_id: dict[ModalityKey, int] = {k: i for i, k in enumerate(self.attn_mod_keys)}

        attn_mod_configs = (
            None,
            *(cfg for _, cfg in all_continuous),
            *(cfg for _, cfg in unified_discrete),
            *(cfg for _, cfg in unified_learned)
        )

        compiled_attn_rules, default_attn_rules, cross_levels, _ = build_modality_attn_rules(
            self.attn_mod_keys,
            self.attn_mod_kinds,
            attn_mod_configs,
            attn_rules = attn_rules
        )

        self._attn_cross_levels = cross_levels
        self.register_buffer('attn_rules', compiled_attn_rules, persistent = False)
        self._attn_rules_cpu = compiled_attn_rules.detach().cpu().clone()
        self._default_attn_rules_cpu = default_attn_rules.detach().cpu().clone()
        self._attn_rules_ver = self.attn_rules._version

        self.attn_mod_to_expert: tuple[int, ...] = tuple(
            0 if i == 0 else mod_key_to_expert_id[k]
            for i, k in enumerate(self.attn_mod_keys)
        )
        self._cont_id_to_expert_tuple: tuple[int, ...] = tuple(
            self.attn_mod_to_expert[self.attn_mod_key_to_id[k]] for k in all_cont_keys
        )
        self.register_buffer(
            '_cont_id_to_expert',
            tensor(self._cont_id_to_expert_tuple, dtype = torch.long)
            if all_cont_keys else torch.empty((0,), dtype = torch.long),
            persistent = False
        )

        self.has_non_default_attn_rules = (
            self.num_learned_token_modalities > 0 or
            not bool(torch.equal(compiled_attn_rules, default_attn_rules))
        )
        self.has_custom_attn_rules = self.has_non_default_attn_rules or self.num_experts > 1

        self._is_legacy_modality_keys = (
            self.num_discrete_modalities == 0 and
            self.num_learned_token_modalities == 0 and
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

        token_id_to_expert = torch.zeros(effective_num_text_tokens, dtype = torch.long)
        for dmod in self._discrete_modality_info.values():
            exp_id = self.attn_mod_to_expert[self.attn_mod_key_to_id[dmod.key]]
            token_id_to_expert[dmod.token_offset : dmod.token_offset + dmod.num_tokens] = exp_id
        self.register_buffer('_token_id_to_expert', token_id_to_expert, persistent = False)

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

        self._odeint_kwargs = dict(odeint_kwargs)
        self.odeint_fn = partial(odeint, **odeint_kwargs)
        self._default_odeint_fn = self.odeint_fn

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

        assert self.num_modalities > 0, 'no continuous modalities registered'

        if isinstance(modality_type, str):
            modality_type = self.resolve_continuous_modality_id(modality_type)
        elif not exists(modality_type):
            modality_type = 0
        elif not (isinstance(modality_type, int) and not isinstance(modality_type, bool) and 0 <= modality_type < self.num_modalities):
            modality_type = self.resolve_continuous_modality_id(modality_type)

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

    def resolve_modality_key(self, key: ModalityKey) -> tuple[Literal['continuous', 'discrete', 'learned'], ModalityKey]:
        if key in self._learned_token_info:
            return 'learned', key
        if key in self._discrete_modality_info:
            return 'discrete', key
        if key in self.continuous_key_to_id:
            return 'continuous', self.continuous_key_to_id[key]
        raise AssertionError(f'unknown modality {key!r}, registered: {self.modality_keys}')

    def expert_parameters(self, *experts: ModalityKey) -> list[nn.Parameter]:
        """ return parameters owned by the given MoT expert key(s); `'default'` owns the shared trunk + expert-0 modules """

        assert len(experts) > 0, 'pass at least one expert key to `expert_parameters`'
        target_ids = set()
        for key in experts:
            assert key in self.expert_key_to_id, f'unknown expert {key!r}, registered: {self.expert_keys}'
            target_ids.add(self.expert_key_to_id[key])

        def expert_param_ids(exp_id: int) -> set[int]:
            pids: set[int] = set()

            def add_mod(mod: Module | None):
                if exists(mod):
                    pids.update(id(p) for p in mod.parameters())

            t = self.transformer
            for skip_proj, attn, ff, attn_res in t.layers:
                if exists(skip_proj):
                    add_mod(skip_proj[exp_id])
                add_mod(attn.ada_norms[exp_id])
                add_mod(attn.fn.experts[exp_id])
                add_mod(ff.ada_norms[exp_id])
                add_mod(ff.fn.experts[exp_id])
                add_mod(attn_res[exp_id])
            add_mod(t.norm[exp_id])

            for mod_key, mod_id in self.attn_mod_key_to_id.items():
                if mod_id == 0 or self.attn_mod_to_expert[mod_id] != exp_id:
                    continue
                kind, target = self.resolve_modality_key(mod_key)
                if kind == 'continuous':
                    for m in (
                        self.latent_to_model_projs[target],
                        self.model_to_latent_projs[target],
                        self.modality_encoder[target],
                        self.modality_decoder[target],
                        self.pos_emb_mlp[target],
                        self.modality_normalizers[target],
                    ):
                        add_mod(m)
                elif kind == 'learned':
                    info = self._learned_token_info[target]
                    pids.add(id(self.learned_tokens[info.slot]))
                    add_mod(info.head)
                else:
                    dmod = self._discrete_modality_info[target]
                    add_mod(dmod.encoder)
                    add_mod(dmod.decoder)

            return pids

        by_expert = {eid: expert_param_ids(eid) for eid in (range(1, self.num_experts) if 0 in target_ids else (target_ids - {0}))}

        selected: set[int] = set()
        for eid in target_ids - {0}:
            selected |= by_expert[eid]

        if 0 in target_ids:
            non_default = set().union(*by_expert.values()) if by_expert else set()
            selected |= {id(p) for p in self.parameters() if id(p) not in non_default}

        return [p for p in self.parameters() if id(p) in selected]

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

    def get_learned_token_info(self, key: ModalityKey) -> LearnedTokenInfo:
        assert key in self._learned_token_info, f'unknown learned token block {key!r}, registered: {self.learned_token_keys}'
        return self._learned_token_info[key]

    def get_learned_token_embed(self, key: ModalityKey, custom_embed: Tensor | None = None) -> Tensor:
        info = self.get_learned_token_info(key)

        if not exists(custom_embed):
            return self.learned_tokens[info.slot]

        emb = custom_embed.to(device = self.device, dtype = self.learned_tokens[info.slot].dtype)
        if emb.ndim == 1:
            emb = rearrange(emb, 'd -> 1 d')
        assert emb.ndim == 2 and emb.shape == (info.num_tokens, self.dim), \
            f'custom embed for learned token block {key!r} must have shape ({info.num_tokens}, {self.dim}) (or ({self.dim},) for single token), received {tuple(custom_embed.shape)}'
        return emb

    def _effective_attn_rules_cpu(self, attn_rules = None) -> Tensor:
        if self._attn_rules_ver != self.attn_rules._version:
            self._attn_rules_cpu = self.attn_rules.detach().cpu().clone()
            self._attn_rules_ver = self.attn_rules._version
        rules = self._attn_rules_cpu
        if exists(attn_rules):
            rules = apply_attn_rules_override(rules, attn_rules, self.attn_mod_key_to_id, self._default_attn_rules_cpu)
        return rules

    def _integrate_ode(self, ode_fn: Callable, init_state: Tensor, modality_steps: int) -> Tensor:
        return integrate_ode(
            ode_fn, init_state, modality_steps,
            odeint_fn = self.odeint_fn,
            method = self._odeint_kwargs.get('method', 'dopri5'),
            use_fast_solver = self.odeint_fn is self._default_odeint_fn and 'options' not in self._odeint_kwargs
        )

    def _compiled_attn_kwargs(self, plan, tokens: Tensor, excluded_spans: Tensor | None, excluded_key) -> dict:
        if self.transformer.uses_custom_attn_plan(tokens):
            is_bc = plan.block_causal and plan.noisy_len > 0
            is_ex = excluded_spans_to_mask(excluded_spans, plan.seq_len, plan.noisy_len if is_bc else 0)
            attn_plan = (
                TransfusionAttnPlan.from_block_causal(plan.bc_clean_row_end, plan.bc_noisy_block_id, is_excluded = is_ex)
                if is_bc else
                TransfusionAttnPlan.from_row_end(plan.attn_row_end, is_excluded = is_ex)
            )
            return dict(attn_plan = attn_plan)

        if self.transformer.uses_flex_attn(tokens):
            bm_key = (plan.attn_mask_base_key, excluded_key)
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
                        mask_mod, B = plan.batch, H = None, Q_LEN = total_len, KV_LEN = total_len,
                        _compile = True, device = tokens.device
                    )

            return dict(block_mask = get_lru_cache(self, '_block_mask_cache', max_size = 32).get_or_build(bm_key, build_block_mask))

        return dict(attn_mask = plan.get_attn_mask(self, excluded_spans, excluded_key))

    def mask_non_discrete_logits(self, logits: Tensor) -> Tensor:
        if self.num_discrete_modalities == 0:
            return logits
        return logits.masked_fill(~self.non_discrete_logits_mask, float('-inf'))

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

            if exists(modality_shape) and exists(maybe_modality_num_dim) and len(modality_shape) != maybe_modality_num_dim:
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

        for m in self.transformer.modules():
            if isinstance(m, Attention):
                for exp in m.experts:
                    params.extend([*exp.to_v.parameters(), *exp.to_out.parameters()])
            elif isinstance(m, FeedForward):
                for exp in m.experts:
                    params.extend([exp[0].weight, exp[-1].weight])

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
                'prefill_many',
                'extend_prefill',
                'extend_prefill_many',
                'forward_learned_tokens',
                'generate_text_only',
                'generate_modality_only'
            ),
            **ema_kwargs
        )

        return ema

    def build_forced_tokens(self, kind: str, target: ModalityKey, shape: tuple[int, ...] | None) -> Tensor:
        assert kind != 'learned', f'cannot force a learned token block ({target!r}) for generation'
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

        raw_parts = self._normalize_raw_prompt_parts(prompt)

        # encode raw prompt modalities and frame any unwrapped modality with [meta] [shape] [som/sod] ... [eom/eod],
        # matching training's exact sequence layout (while avoiding double-wrapping manually framed prompts)

        def is_text_with_edge_token(item, token_id, edge):
            inner = item.item if isinstance(item, Chunk) else item
            if parse_learned_item(self, inner)[0]:
                return False
            parsed = parse_modality_item(inner)
            return parsed.kind == 'text' and parsed.tensor.numel() > 0 and parsed.tensor.reshape(-1)[edge].item() == token_id

        def maybe_encode(encoder, x):
            if not exists(encoder):
                return x
            with torch.no_grad(), temp_eval(encoder):
                return self.maybe_add_temp_batch_dim(encoder)(x).detach()

        prepared = []
        eff_rules = self._effective_attn_rules_cpu() if self.num_learned_token_modalities > 0 else None

        for ind, part in enumerate(raw_parts):
            outer = part if isinstance(part, Chunk) else None
            inner = outer.item if exists(outer) else part
            is_learned, token_key, _ = parse_learned_item(self, inner)
            if is_learned:
                # keep attended learned token blocks in the prompt; skip non-attended ones
                mod_id = self.attn_mod_key_to_id[token_key]
                spec = chunk_to_spec(outer)
                not_attended = normalize_item_spec(outer.loss_weight)[1] if exists(outer) else False
                if (not not_attended) and is_learned_attended_by_rules(spec, mod_id, self.attn_mod_kinds, eff_rules, key_to_id = self.attn_mod_key_to_id):
                    prepared.append(part)
                continue

            kind, raw_tensor, target, loss_weight = self.parse_item(inner)
            if exists(outer) and exists(outer.loss_weight):
                loss_weight = outer.loss_weight

            if kind == 'text':
                prepared.append(raw_tensor.to(device).reshape(-1))
                continue

            if kind == 'discrete':
                dmod = self.get_discrete_modality_info(target)
                enc_in = maybe_encode(dmod.encoder, raw_tensor.to(device)) if exists(dmod.encoder) else raw_tensor
                tokens = validate_discrete_tokens(enc_in, dmod).to(device)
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
                meta_shape = self._projected_modality_shape(modality, mod)
                shape_str = join([*map(str, meta_shape)], ',')
                prepared.extend(get_cached_meta_tokens(self, device, shape_str, modality_id)[:3])

            prepared.append(modality_item)

            if not has_eom_suffix:
                prepared.append(tensor([mod.eom_id], device = device))

        return prepared

    def _projected_modality_shape(self, latent: Tensor, mod: ModalityInfo) -> tuple[int, ...]:
        if _is_shape_preserving_proj(mod.latent_to_model):
            return tuple(latent.shape[1:]) if mod.channel_first_latent else tuple(latent.shape[:-1])
        with torch.no_grad():
            proj = mod.latent_to_model(latent.unsqueeze(0))
        return tuple(proj.shape[1:-1])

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

    def _normalize_raw_prompt_parts(self, prompt: SamplePrompt) -> list[Any]:
        if not exists(prompt):
            return []
        if isinstance(prompt, list):
            return [part for part in prompt if exists(part)]
        return [prompt]

    def _apply_batched_enc_dec(self, fn: Module, x: Tensor) -> Tensor:
        return fn(x) if self.modality_encoder_decoder_requires_batch_dim else stack([fn(el) for el in x])

    def _rotary_emb_for(self, rot_pos: Tensor) -> Tensor:
        rotary_emb = self.rotary_emb(rot_pos)
        return rearrange(rotary_emb, 'b n d -> b 1 n d') if rotary_emb.ndim == 3 else rotary_emb

    def _chunk_attn_kwargs(
        self,
        tokens: Tensor,
        tok_chunk_id: Tensor,
        tok_role: Tensor,
        chunk_attn: Tensor,
        q_offset: int = 0,
        allow_flex: bool = False
    ) -> dict:
        if self.transformer.uses_custom_attn_plan(tokens):
            return dict(attn_plan = TransfusionAttnPlan.from_chunk_attn(tok_chunk_id, tok_role, chunk_attn, q_offset = q_offset))
        if allow_flex and self.transformer.uses_flex_attn(tokens) and q_offset == 0:
            batch, total_len = shape(tokens, '[b n] d')
            block_mask = create_block_mask(
                chunk_attn_mask_mod(tok_chunk_id, tok_role, chunk_attn),
                B = batch, H = None, Q_LEN = total_len, KV_LEN = total_len, _compile = True, device = tokens.device
            )
            return dict(block_mask = block_mask)
        return dict(attn_mask = build_chunk_dense_attn_mask(tok_chunk_id, tok_role, chunk_attn, q_offset = q_offset))

    def _embed_chunked_parts(
        self,
        raw_parts: list[Any],
        *,
        prepend_sos: bool = False,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        context_time: float = 1.,
        cont_times: Tensor | None = None,
        null_text: bool = False,
        run_encoders: bool = True,
        start_chunk_id: int = 0,
        start_user_idx: int = 0,
        start_rot: int = 0,
        skip_non_attended_learned: bool = False,
        rules_cpu: Tensor | None = None,
        user_chunk_mask: Tensor | None = None
    ) -> EmbeddedChunks:
        device = self.device
        eff_rules = default(rules_cpu, self._effective_attn_rules_cpu())

        def maybe_encode(encoder, x):
            if not run_encoders or not exists(encoder):
                return x
            with torch.no_grad(), temp_eval(encoder):
                return self.maybe_add_temp_batch_dim(encoder)(x).detach()

        embed_chunks, time_chunks, mod_mask_chunks, rot_chunks, mod_id_chunks, chunk_id_chunks, role_chunks, exp_id_chunks = ([] for _ in range(8))
        chunk_metas, chunk_rot_ends, p_chunks, c_token_locs = [], [], [], []
        offset, rot, num_cont, next_cid, next_uid = 0, start_rot, 0, start_chunk_id, start_user_idx

        def emit(emb: Tensor, *, time_val: float | Tensor, is_mod: bool, rot_span: Tensor, mod_id: int, cid: int, role: int, rot_advance: int, expert_id: int = 0):
            nonlocal offset, rot
            ln = emb.shape[0]
            embed_chunks.append(emb)
            if is_tensor(time_val):
                time_chunks.append(time_val.to(device = device, dtype = emb.dtype).expand(ln))
            else:
                time_chunks.append(torch.full((ln,), time_val, device = device, dtype = emb.dtype))
            mod_mask_chunks.append(torch.full((ln,), is_mod, device = device, dtype = torch.bool))
            rot_chunks.append(rot_span)
            mod_id_chunks.append(torch.full((ln,), mod_id, device = device, dtype = torch.long))
            chunk_id_chunks.append(torch.full((ln,), cid, device = device, dtype = torch.long))
            role_chunks.append(torch.full((ln,), role, device = device, dtype = torch.long))
            exp_id_chunks.append(torch.full((ln,), expert_id, device = device, dtype = torch.long))
            offset += ln
            rot += rot_advance

        def emit_text(ids: Tensor, mod_id: int, cid: int, role: int, *, apply_null: bool, expert_id: int = 0):
            ids = ids.to(device).reshape(-1)
            ln = ids.numel()
            if ln == 0:
                return
            if apply_null and null_text:
                ids = torch.where((ids >= 0) & (ids < self.null_text_id), self.null_text_id, ids)
            emit(
                self.text_embed(self.mask_padding_tokens(ids)),
                time_val = 0., is_mod = False,
                rot_span = torch.arange(rot, rot + ln, device = device, dtype = torch.long),
                mod_id = mod_id, cid = cid, role = role, rot_advance = ln, expert_id = expert_id
            )

        if prepend_sos:
            cid, next_cid = next_cid, next_cid + 1
            emit_text(tensor([self.sos_id], device = device, dtype = torch.long), 0, cid, ROLE_CAUSAL, apply_null = True)
            chunk_metas.append(ChunkMeta(attn_mod_id = 0, kind = 'sos'))
            chunk_rot_ends.append(rot)

        parsed_parts = [unwrap_chunk_item(self, raw_item) for raw_item in raw_parts]

        # check if user_chunk_mask explicitly allows any non-learned chunk to attend to a learned chunk
        user_mask_attended_uids: set[int] = set()
        if exists(user_chunk_mask):
            um_cpu = user_chunk_mask.detach().cpu()
            n_u = um_cpu.shape[0]
            for u_col in range(start_user_idx, min(start_user_idx + len(parsed_parts), n_u)):
                col_part = parsed_parts[u_col - start_user_idx]
                if not col_part.is_learned:
                    continue
                for u_row in range(n_u):
                    if u_row == u_col or not bool(um_cpu[u_row, u_col]):
                        continue
                    rel_row = u_row - start_user_idx
                    row_is_learned = (0 <= rel_row < len(parsed_parts)) and parsed_parts[rel_row].is_learned
                    if not row_is_learned:
                        user_mask_attended_uids.add(u_col)
                        break

        def is_text_edge(part_idx: int, token_id: int, edge: int) -> bool:
            if not (0 <= part_idx < len(parsed_parts)):
                return False
            p = parsed_parts[part_idx]
            if p.is_learned:
                return False
            parsed = parse_modality_item(p.inner)
            return parsed.kind == 'text' and parsed.tensor.numel() > 0 and parsed.tensor.reshape(-1)[edge].item() == token_id

        for idx, (inner, outer, is_learned, token_key, token_embed, spec, tag) in enumerate(parsed_parts):
            cid, uid = next_cid, next_uid

            if is_learned:
                info = self.get_learned_token_info(token_key)
                mod_id = self.attn_mod_key_to_id[token_key]
                not_attended = normalize_item_spec(outer.loss_weight)[1] if exists(outer) else False
                attended = (not not_attended) and (
                    (uid in user_mask_attended_uids)
                    or is_learned_attended_by_rules(spec, mod_id, self.attn_mod_kinds, eff_rules, key_to_id = self.attn_mod_key_to_id)
                )

                if skip_non_attended_learned and not attended:
                    continue

                next_cid, next_uid = next_cid + 1, next_uid + 1
                chunk_metas.append(ChunkMeta(
                    attn_mod_id = mod_id, kind = 'learned', tag = tag, spec = spec, not_attended = not_attended,
                    token_key = token_key, token_embed = token_embed, user_chunk_idx = uid, in_p_stream = not attended
                ))

                if not attended:
                    p_chunks.append((cid, token_key, info.num_tokens, token_embed))
                    chunk_rot_ends.append(-1)
                else:
                    emb = self.get_learned_token_embed(token_key, token_embed)
                    ln = emb.shape[0]
                    pw = min(info.pos_width, ln)
                    role = chunk_token_role('learned', self_attn_rule(eff_rules, mod_id), not_attended)
                    c_token_locs.append((cid, offset, offset + ln, token_key))
                    emit(emb, time_val = 0., is_mod = False, rot_span = learned_rotary_span(rot, ln, pw, device = device), mod_id = mod_id, cid = cid, role = role, rot_advance = pw, expert_id = self.attn_mod_to_expert[mod_id])
                    chunk_rot_ends.append(rot)
                continue

            next_cid, next_uid = next_cid + 1, next_uid + 1
            kind, raw_tensor, target, lw = self.parse_item(inner)
            if exists(outer) and exists(outer.loss_weight):
                lw = outer.loss_weight
            _, not_attended = normalize_item_spec(lw)

            if kind == 'text':
                chunk_metas.append(ChunkMeta(attn_mod_id = 0, kind = 'text', tag = tag, spec = spec, not_attended = not_attended, user_chunk_idx = uid))
                role = chunk_token_role('text', self_attn_rule(eff_rules, 0), not_attended)
                emit_text(raw_tensor, 0, cid, role, apply_null = True)
                chunk_rot_ends.append(rot)
                continue

            if kind == 'discrete':
                dmod = self.get_discrete_modality_info(target)
                mod_id = self.attn_mod_key_to_id[dmod.key]
                enc_in = maybe_encode(dmod.encoder, raw_tensor.to(device)) if (run_encoders and exists(dmod.encoder)) else raw_tensor
                tokens = validate_discrete_tokens(enc_in, dmod).to(device)
                shape_str = join([*map(str, tokens.shape)], ',') if needs_discrete_meta(dmod, tokens) else None
                prefix, suffix = get_cached_discrete_frame(self, dmod, shape_str)
                shifted = tokens.reshape(-1).long() + dmod.token_offset
                role = chunk_token_role('discrete', self_attn_rule(eff_rules, mod_id), not_attended)
                chunk_metas.append(ChunkMeta(attn_mod_id = mod_id, kind = 'discrete', tag = tag, spec = spec, not_attended = not_attended, user_chunk_idx = uid))
                if not is_text_edge(idx - 1, dmod.sod_id, -1):
                    emit_text(prefix.to(device), mod_id, cid, role, apply_null = False)
                emit_text(shifted, mod_id, cid, role, apply_null = False, expert_id = self.attn_mod_to_expert[mod_id])
                if not is_text_edge(idx + 1, dmod.eod_id, 0):
                    emit_text(suffix.to(device), mod_id, cid, role, apply_null = False)
                chunk_rot_ends.append(rot)
                continue

            # continuous modality
            mod_id = self.attn_mod_key_to_id[self.continuous_id_to_key[target]]
            mod = self.get_modality_info(target)

            modality = maybe_encode(mod.encoder, raw_tensor.to(device))
            if run_encoders:
                modality = apply_latent_normalizer(mod.normalizer, modality, mod.channel_first_latent, batched = False)
            proj = mod.latent_to_model(modality.unsqueeze(0))
            proj_axial = tuple(proj.shape[1:-1])
            emb = proj.reshape(-1, self.dim)
            if exists(mod.pos_emb_mlp):
                emb = emb + mod.pos_emb_mlp(tensor(proj_axial, device = device), flatten = True)

            meta_t, shape_t, som_t, eom_t = get_cached_meta_tokens(self, device, join([*map(str, proj_axial)], ','), target)
            chunk_metas.append(ChunkMeta(attn_mod_id = mod_id, kind = 'continuous', tag = tag, spec = spec, not_attended = not_attended, user_chunk_idx = uid))

            if not is_text_edge(idx - 1, mod.som_id, -1):
                emit_text(cat((meta_t, shape_t, som_t)), mod_id, cid, ROLE_PAD if not_attended else ROLE_CAUSAL, apply_null = False)

            t_val = cont_times[num_cont] if (exists(cont_times) and num_cont < cont_times.numel()) else context_time
            ln = emb.shape[0]
            cont_role = chunk_token_role('continuous', self_attn_rule(eff_rules, mod_id), not_attended)
            emit(
                emb, time_val = t_val, is_mod = True,
                rot_span = torch.full((ln,), rot, device = device, dtype = torch.long),
                mod_id = mod_id, cid = cid, role = cont_role, rot_advance = 1,
                expert_id = self.attn_mod_to_expert[mod_id]
            )
            num_cont += 1

            if not is_text_edge(idx + 1, mod.eom_id, 0):
                emit_text(eom_t, mod_id, cid, ROLE_PAD if not_attended else ROLE_SUFFIX_FRAME, apply_null = False)
            chunk_rot_ends.append(rot)

        forced_id, forced_shape = parse_forced_modality_at_start(force_modality_at_start)
        if exists(forced_id):
            kind, target = self.resolve_modality_key(forced_id)
            assert kind != 'learned', f'cannot force a learned token block ({forced_id!r}) for generation'
            forced_mod_id = self.attn_mod_key_to_id[forced_id]
            cid, next_cid = next_cid, next_cid + 1
            emit_text(self.build_forced_tokens(kind, target, forced_shape), forced_mod_id, cid, ROLE_CAUSAL, apply_null = False)
            chunk_metas.append(ChunkMeta(attn_mod_id = forced_mod_id, kind = 'forced'))
            chunk_rot_ends.append(rot)

        if embed_chunks:
            toks, times_out, is_mod_out, rot_out, mod_ids_out, cids_out, roles_out, exps_out = (
                cat(cs, dim = 0) for cs in (embed_chunks, time_chunks, mod_mask_chunks, rot_chunks, mod_id_chunks, chunk_id_chunks, role_chunks, exp_id_chunks)
            )
        else:
            toks = torch.empty((0, self.dim), device = device, dtype = self.zero.dtype)
            times_out = torch.empty((0,), device = device, dtype = self.zero.dtype)
            is_mod_out = torch.empty((0,), device = device, dtype = torch.bool)
            rot_out = mod_ids_out = cids_out = roles_out = exps_out = torch.empty((0,), device = device, dtype = torch.long)

        return EmbeddedChunks(toks, times_out, is_mod_out, rot_out, mod_ids_out, cids_out, roles_out, exps_out, chunk_metas, chunk_rot_ends, p_chunks, c_token_locs, num_cont, rot)

    def _run_prefill_batch(
        self,
        cond_list: list[EmbeddedChunks],
        *,
        samples: list[list[Any]],
        eff_rules: Tensor,
        context_times: list[float],
        uncond_ec_list: list[EmbeddedChunks | None],
        uncond_samples: list[list[Any] | None] | None = None,
        prefilled_list: list[PrefilledContext | None] | None = None
    ) -> list[PrefilledContext]:
        device = self.device
        batch = len(cond_list)
        if batch == 0:
            return []

        is_extend = exists(prefilled_list)
        uncond_map: list[tuple[int, EmbeddedChunks]] = [(b, uec) for b, uec in enumerate(uncond_ec_list) if exists(uec)]
        total_rows = batch + len(uncond_map)

        cond_step_lens = [c.tokens.shape[0] for c in cond_list]
        uncond_step_lens = [uec.tokens.shape[0] for _, uec in uncond_map]
        max_step = max((*cond_step_lens, *uncond_step_lens), default = 0)

        def cond_prefix_from(ctx: PrefilledContext) -> _PrefillPrefix:
            return _PrefillPrefix(
                cache = ctx.cache,
                seq_len = ctx.seq_len,
                chunk_ids = ctx.cache_chunk_ids,
                roles = ctx.cache_roles,
                mod_ids = ctx.cache_mod_ids,
                metas = ctx.chunk_metas,
                rot_ends = ctx.chunk_rot_ends
            )

        def uncond_prefix_from(ctx: PrefilledContext) -> _PrefillPrefix:
            if not exists(ctx.uncond_cache):
                return cond_prefix_from(ctx)

            return _PrefillPrefix(
                cache = ctx.uncond_cache,
                seq_len = default(ctx.uncond_seq_len, ctx.uncond_cache.shape[-2]),
                chunk_ids = default(ctx.uncond_cache_chunk_ids, ctx.cache_chunk_ids),
                roles = default(ctx.uncond_cache_roles, ctx.cache_roles),
                mod_ids = default(ctx.uncond_cache_mod_ids, ctx.cache_mod_ids),
                metas = ctx.uncond_chunk_metas if ctx.uncond_chunk_metas else ctx.chunk_metas,
                rot_ends = ctx.uncond_chunk_rot_ends if ctx.uncond_chunk_rot_ends else ctx.chunk_rot_ends
            )

        def build_stream(chunks: EmbeddedChunks, prefix: _PrefillPrefix | None) -> _PrefillStream:
            if exists(prefix):
                all_metas = [*prefix.metas, *chunks.metas]
                all_chunk_ids = cat((prefix.chunk_ids.to(device), chunks.chunk_ids), dim = 0)
                all_roles = cat((prefix.roles.to(device), chunks.roles), dim = 0)
                all_mod_ids = cat((prefix.mod_ids.to(device), chunks.mod_ids), dim = 0)
                all_rot_ends = (*prefix.rot_ends, *chunks.rot_ends)
            else:
                all_metas = chunks.metas
                all_chunk_ids = chunks.chunk_ids
                all_roles = chunks.roles
                all_mod_ids = chunks.mod_ids
                all_rot_ends = tuple(chunks.rot_ends)

            chunk_attn = build_sample_chunk_attn(
                all_metas, eff_rules, self.attn_mod_key_to_id, self._attn_cross_levels
            ).to(device)

            return _PrefillStream(
                chunks = chunks,
                prefix = prefix,
                all_metas = all_metas,
                all_chunk_ids = all_chunk_ids,
                all_roles = all_roles,
                all_mod_ids = all_mod_ids,
                all_rot_ends = all_rot_ends,
                chunk_attn = chunk_attn
            )

        cond_streams: list[tuple[PrefilledContext | None, _PrefillStream]] = []
        uncond_streams: dict[int, tuple[int, _PrefillStream]] = {}

        for b, cond in enumerate(cond_list):
            ctx = prefilled_list[b] if is_extend else None
            prefix = cond_prefix_from(ctx) if exists(ctx) else None
            cond_streams.append((ctx, build_stream(cond, prefix)))

        for u_off, (b, uec) in enumerate(uncond_map):
            ctx = prefilled_list[b] if is_extend else None
            prefix = uncond_prefix_from(ctx) if exists(ctx) else None
            uncond_streams[b] = (batch + u_off, build_stream(uec, prefix))

        all_streams = [stream for _, stream in cond_streams] + [stream for _, stream in uncond_streams.values()]
        max_prefix = max((stream.prefix.seq_len for stream in all_streams if exists(stream.prefix)), default = 0)
        max_chunks = max((len(stream.all_metas) for stream in all_streams), default = 1)
        total_kv = max_prefix + max_step

        tok_rows, time_rows, mod_rows, rot_rows, exp_rows = [], [], [], [], []
        cache_rows = [] if is_extend else None
        tok_chunk_id = torch.full((total_rows, total_kv), -1, device = device, dtype = torch.long)
        tok_role = torch.full((total_rows, total_kv), ROLE_PAD, device = device, dtype = torch.long)
        chunk_attn_padded = torch.zeros((total_rows, max_chunks, max_chunks), device = device, dtype = torch.bool)

        def push_stream(row_idx: int, stream: _PrefillStream):
            chunks = stream.chunks
            s_len = chunks.tokens.shape[0]
            tok_rows.append(chunks.tokens)
            time_rows.append(chunks.times)
            mod_rows.append(chunks.is_mod)
            rot_rows.append(chunks.rot_pos)
            exp_rows.append(chunks.expert_ids)

            if exists(stream.prefix):
                prefix = stream.prefix
                cache_rows.append(pad_right_at_dim_to(prefix.cache.to(device), max_prefix, dim = -2))
                tok_chunk_id[row_idx, :prefix.seq_len] = prefix.chunk_ids.to(device)
                tok_role[row_idx, :prefix.seq_len] = prefix.roles.to(device)
                tok_chunk_id[row_idx, max_prefix : max_prefix + s_len] = chunks.chunk_ids
                tok_role[row_idx, max_prefix : max_prefix + s_len] = chunks.roles
            else:
                tok_chunk_id[row_idx, :s_len] = chunks.chunk_ids
                tok_role[row_idx, :s_len] = chunks.roles

            n_b = stream.chunk_attn.shape[0]
            chunk_attn_padded[row_idx, :n_b, :n_b] = stream.chunk_attn

        for b, (_, stream) in enumerate(cond_streams):
            push_stream(b, stream)

        for b, _ in uncond_map:
            row_idx, u_stream = uncond_streams[b]
            push_stream(row_idx, u_stream)

        tokens_in = pad_sequence(tok_rows, dim = 0)
        cache_in = cat(cache_rows, dim = 2) if is_extend else None
        attn_kw = self._chunk_attn_kwargs(tokens_in, tok_chunk_id, tok_role, chunk_attn_padded, q_offset = max_prefix)

        embed, new_cache = self.transformer(
            tokens_in,
            times = pad_sequence(time_rows, dim = 0),
            rotary_emb = self._rotary_emb_for(pad_sequence(rot_rows, dim = 0, value = 0)),
            is_any_modality = pad_sequence(mod_rows, dim = 0, value = False),
            cache = cache_in,
            decode_length = max_step if is_extend else None,
            return_kv_cache = True,
            expert_ids = pad_sequence(exp_rows, dim = 0, value = 0) if self.num_experts > 1 else None,
            **attn_kw
        )

        # single batched text logits projection over the final token of each conditional sample

        last_pos = tensor([max(0, sl - 1) for sl in cond_step_lens], device = device, dtype = torch.long)
        batched_last_logits = self.to_text_logits(embed[torch.arange(batch, device = device), last_pos])

        def slice_row_kv(row_idx: int, p_len: int, s_len: int) -> Tensor:
            kv = new_cache[:, :, row_idx : row_idx + 1]
            if not is_extend or p_len == max_prefix:
                return kv[..., :p_len + s_len, :]
            return cat((kv[..., :p_len, :], kv[..., max_prefix : max_prefix + s_len, :]), dim = -2)

        results = []

        for b, (ctx, stream) in enumerate(cond_streams):
            prefix_len = stream.prefix.seq_len if exists(stream.prefix) else 0
            step_len = cond_step_lens[b]
            uncond_entry = uncond_streams.get(b)

            if exists(uncond_entry):
                uncond_row, uncond_stream = uncond_entry
                uncond_prefix_len = uncond_stream.prefix.seq_len if exists(uncond_stream.prefix) else 0
                uncond_step_len = uncond_stream.chunks.tokens.shape[0]
                uncond_fields = dict(
                    uncond_cache = slice_row_kv(uncond_row, uncond_prefix_len, uncond_step_len),
                    uncond_sample = uncond_samples[b] if exists(uncond_samples) else None,
                    uncond_tokens_seen = int(uncond_stream.chunks.next_rot),
                    uncond_seq_len = uncond_prefix_len + uncond_step_len,
                    uncond_cache_mod_ids = uncond_stream.all_mod_ids,
                    uncond_cache_chunk_ids = uncond_stream.all_chunk_ids,
                    uncond_cache_roles = uncond_stream.all_roles,
                    uncond_chunk_metas = tuple(uncond_stream.all_metas),
                    uncond_chunk_rot_ends = tuple(uncond_stream.all_rot_ends)
                )
            else:
                uncond_fields = dict()

            results.append(PrefilledContext(
                sample = samples[b],
                cache = slice_row_kv(b, prefix_len, step_len),
                tokens_seen = int(stream.chunks.next_rot),
                seq_len = prefix_len + step_len,
                num_past_modalities = (ctx.num_past_modalities if exists(ctx) else 0) + stream.chunks.num_cont,
                last_logits = batched_last_logits[b : b + 1],
                context_time = context_times[b],
                cache_mod_ids = stream.all_mod_ids,
                cache_chunk_ids = stream.all_chunk_ids,
                cache_roles = stream.all_roles,
                chunk_metas = tuple(stream.all_metas),
                chunk_rot_ends = stream.all_rot_ends,
                **uncond_fields
            ))

        return results

    def _resolve_uncond_chunks(
        self,
        raw_parts: list[Any],
        uncond_prompt: SamplePrompt,
        should_null_text: bool,
        embed_kw: dict
    ) -> EmbeddedChunks | None:
        if exists(uncond_prompt):
            return self._embed_chunked_parts(self._normalize_raw_prompt_parts(uncond_prompt), null_text = False, **embed_kw)
        return self._embed_chunked_parts(raw_parts, null_text = True, **embed_kw) if should_null_text else None

    @torch.no_grad()
    @temp_eval
    @typecheck
    def prefill_many(
        self,
        prompts: list[SamplePrompt],
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool = False,
        uncond_prompts: list[SamplePrompt] | SamplePrompt | None = None,
        context_time: float = 1.,
        attn_rules = None
    ) -> list[PrefilledContext]:
        """ encode a batch of multimodal prompts in one forward pass and return reusable `PrefilledContext`s """

        assert 0. <= context_time <= 1., '`context_time` must be in [0., 1.]'
        if len(prompts) == 0:
            return []

        u_list = normalize_batch_arg(uncond_prompts, len(prompts), 'uncond_prompts')
        eff_rules = self._effective_attn_rules_cpu(attn_rules)
        embed_kw = dict(
            prepend_sos = True, force_modality_at_start = force_modality_at_start,
            context_time = context_time, skip_non_attended_learned = True, rules_cpu = eff_rules
        )

        cond_list, samples, uncond_ec_list, uncond_samples = [], [], [], []
        for prompt, u_prompt in zip(prompts, u_list):
            raw_parts = self._normalize_raw_prompt_parts(prompt)
            sample, _, _ = self.prepare_prompt_sample(prompt, force_modality_at_start)
            cond = self._embed_chunked_parts(raw_parts, null_text = False, **embed_kw)
            uncond_ec = self._resolve_uncond_chunks(raw_parts, u_prompt, cache_uncond, embed_kw)
            u_sample = self.prepare_prompt_sample(u_prompt, force_modality_at_start)[0] if exists(u_prompt) else None
            cond_list.append(cond)
            samples.append(sample)
            uncond_ec_list.append(uncond_ec)
            uncond_samples.append(u_sample)

        return self._run_prefill_batch(
            cond_list, samples = samples, eff_rules = eff_rules,
            context_times = [context_time] * len(prompts),
            uncond_ec_list = uncond_ec_list, uncond_samples = uncond_samples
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
        uncond_prompt: SamplePrompt = None,
        context_time: float = 1.,
        attn_rules = None
    ) -> PrefilledContext:
        """ encode a multimodal prompt and precompute its reusable transformer kv cache """

        return self.prefill_many(
            [prompt],
            force_modality_at_start = force_modality_at_start,
            cache_uncond = cache_uncond,
            uncond_prompts = [uncond_prompt] if exists(uncond_prompt) else None,
            context_time = context_time,
            attn_rules = attn_rules
        )[0]

    @torch.no_grad()
    @temp_eval
    @typecheck
    def extend_prefill_many(
        self,
        prefilled_list: list[PrefilledContext],
        prompts: list[SamplePrompt] | None = None,
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool | list[bool] | None = None,
        uncond_prompts: list[SamplePrompt] | SamplePrompt | None = None,
        attn_rules = None
    ) -> list[PrefilledContext]:
        """ incrementally extend a batch of `PrefilledContext`s in one batched forward pass """

        n = len(prefilled_list)
        if n == 0:
            return []

        p_list = normalize_batch_arg(prompts, n, 'prompts')
        u_list = normalize_batch_arg(uncond_prompts, n, 'uncond_prompts')
        cu_list = normalize_batch_arg(cache_uncond, n, 'cache_uncond')
        forced_id, forced_shape = parse_forced_modality_at_start(force_modality_at_start)
        forced_tokens = None
        if exists(forced_id):
            kind, target = self.resolve_modality_key(forced_id)
            assert kind != 'learned', f'cannot force a learned token block ({forced_id!r}) for generation'
            forced_tokens = self.build_forced_tokens(kind, target, forced_shape)

        eff_rules = self._effective_attn_rules_cpu(attn_rules)
        out: list[PrefilledContext | None] = list(prefilled_list)
        active_idx, active_ctx, cond_list, samples, ctx_times, uncond_ec_list, uncond_samples = [], [], [], [], [], [], []

        for ind, (ctx, prompt, u_prompt, cu) in enumerate(zip(prefilled_list, p_list, u_list, cu_list)):
            raw_parts = self._normalize_raw_prompt_parts(prompt)
            if not raw_parts and not exists(forced_id):
                continue

            extra_parts = self.prepare_prompt_parts(prompt)
            if exists(forced_tokens):
                extra_parts.append(forced_tokens)

            embed_kw = dict(
                prepend_sos = False, force_modality_at_start = force_modality_at_start,
                context_time = ctx.context_time,
                start_chunk_id = len(ctx.chunk_metas),
                start_user_idx = sum(exists(m.user_chunk_idx) for m in ctx.chunk_metas),
                start_rot = ctx.tokens_seen,
                skip_non_attended_learned = True, rules_cpu = eff_rules
            )
            cond = self._embed_chunked_parts(raw_parts, null_text = False, **embed_kw)
            if cond.tokens.shape[0] == 0:
                continue

            extend_uncond = default(cu, exists(ctx.uncond_cache)) and exists(ctx.uncond_cache)
            u_metas = ctx.uncond_chunk_metas if ctx.uncond_chunk_metas else ctx.chunk_metas
            u_embed_kw = dict(
                prepend_sos = False, force_modality_at_start = force_modality_at_start,
                context_time = ctx.context_time,
                start_chunk_id = len(u_metas),
                start_user_idx = sum(exists(m.user_chunk_idx) for m in u_metas),
                start_rot = default(ctx.uncond_tokens_seen, ctx.tokens_seen),
                skip_non_attended_learned = True, rules_cpu = eff_rules
            )
            uncond_ec = self._resolve_uncond_chunks(raw_parts, u_prompt, extend_uncond, u_embed_kw)

            u_sample = None
            if exists(u_prompt):
                u_extra = self.prepare_prompt_parts(u_prompt)
                if exists(forced_tokens):
                    u_extra.append(forced_tokens)
                u_base = (
                    ctx.uncond_sample if exists(ctx.uncond_sample) else
                    ctx.sample if not exists(ctx.uncond_cache) else
                    [null_text_tokens(it, self.null_text_id) for it in ctx.sample]
                )
                u_sample = concat_contiguous_text([*u_base, *u_extra])
            elif exists(ctx.uncond_sample):
                u_sample = concat_contiguous_text([*ctx.uncond_sample, *(null_text_tokens(it, self.null_text_id) for it in extra_parts)])

            active_idx.append(ind)
            active_ctx.append(ctx)
            cond_list.append(cond)
            samples.append(concat_contiguous_text([*ctx.sample, *extra_parts]))
            ctx_times.append(ctx.context_time)
            uncond_ec_list.append(uncond_ec)
            uncond_samples.append(u_sample)

        if active_idx:
            extended = self._run_prefill_batch(
                cond_list, samples = samples, eff_rules = eff_rules,
                context_times = ctx_times, uncond_ec_list = uncond_ec_list,
                uncond_samples = uncond_samples, prefilled_list = active_ctx
            )
            for ind, ctx_ext in zip(active_idx, extended):
                out[ind] = ctx_ext

        return out

    @torch.no_grad()
    @temp_eval
    @typecheck
    def extend_prefill(
        self,
        prefilled: PrefilledContext,
        prompt: SamplePrompt = None,
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool | None = None,
        uncond_prompt: SamplePrompt = None,
        attn_rules = None
    ) -> PrefilledContext:
        """ incrementally extend an existing PrefilledContext without recomputing the prefix kv cache """

        return self.extend_prefill_many(
            [prefilled],
            [prompt],
            force_modality_at_start = force_modality_at_start,
            cache_uncond = cache_uncond,
            uncond_prompts = [uncond_prompt] if exists(uncond_prompt) else None,
            attn_rules = attn_rules
        )[0]

    def forward_learned_tokens(
        self,
        modalities: list[ModalitySample] | ModalitySample,
        *,
        prefilled: PrefilledContext | list[PrefilledContext] | None = None,
        times: Float['b m'] | Float['b'] | None = None,
        attn_rules = None,
        chunk_attn_mask = None,
        context_time: float = 1.,
        prepend_sos: bool = True,
        encode_modalities: bool = True
    ) -> dict[ModalityKey, list[Tensor]]:
        """
        evaluate interspersed learned token blocks (autograd-preserving, supporting optional `PrefilledContext`
        for zero-prefix-recompute evaluation and differentiable guidance such as QGF).
        returns `{key: list[Tensor]}` of length batch, each `(num_occurrences, num_learned_tokens, out_dim)`.
        """

        assert self.num_learned_token_modalities > 0, 'no learned token blocks registered - register one via `Modality(num_learned_tokens = ...)`'
        assert 0. <= context_time <= 1., '`context_time` must be in [0., 1.]'
        device = self.device

        if not isinstance(modalities, list):
            batch_samples = [[modalities]]
        elif len(modalities) == 0:
            return {k: [] for k in self.learned_token_keys}
        elif not isinstance(modalities[0], list):
            batch_samples = [modalities]
        else:
            batch_samples = modalities

        batch = len(batch_samples)

        if not exists(prefilled):
            if not exists(times):
                def is_cont(item):
                    inner = item.item if isinstance(item, Chunk) else item
                    return not parse_learned_item(self, inner)[0] and self.parse_item(inner)[0] == 'continuous'

                max_cont = max((sum(is_cont(it) for it in s) for s in batch_samples), default = 0)
                times = torch.full((batch, max_cont), context_time, device = device) if max_cont > 0 else None

            return self.forward(
                batch_samples, times = times, return_loss = False, return_learned_tokens = True,
                prob_uncond = 0., attn_rules = attn_rules, chunk_attn_mask = chunk_attn_mask,
                prepend_sos = prepend_sos, _skip_text_logits = True, _run_encoders = encode_modalities
            )

        # cached-prefix path (autograd-preserving w.r.t. suffix inputs)

        prefilled_list = [prefilled] * batch if isinstance(prefilled, PrefilledContext) else prefilled
        assert len(prefilled_list) == batch, f'`prefilled` length ({len(prefilled_list)}) must match batch size ({batch})'

        eff_rules = self._effective_attn_rules_cpu(attn_rules)
        user_masks = normalize_chunk_attn_masks(chunk_attn_mask, batch)

        times_dev = None
        if exists(times):
            times_dev = times.to(device)
            if times_dev.ndim == 0:
                times_dev = times_dev.expand(batch, 1)
            elif times_dev.ndim == 1:
                times_dev = times_dev.unsqueeze(-1)

        per_sample_data = []
        max_prefix_len = max(ctx.seq_len for ctx in prefilled_list)
        max_chunks, max_suf_len = 1, 0

        for b, (sample, ctx) in enumerate(zip(batch_samples, prefilled_list)):
            prev_metas = list(ctx.chunk_metas)
            ec = self._embed_chunked_parts(
                sample, prepend_sos = False, context_time = context_time,
                cont_times = times_dev[b] if exists(times_dev) else None,
                run_encoders = encode_modalities, start_chunk_id = len(prev_metas),
                start_user_idx = sum(exists(m.user_chunk_idx) for m in prev_metas),
                start_rot = ctx.tokens_seen, skip_non_attended_learned = False,
                rules_cpu = eff_rules, user_chunk_mask = user_masks[b]
            )

            all_metas = [*prev_metas, *ec.metas]
            chunk_attn = build_sample_chunk_attn(
                all_metas, eff_rules, self.attn_mod_key_to_id, self._attn_cross_levels, user_chunk_mask = user_masks[b]
            )
            all_rot_ends = [*ctx.chunk_rot_ends, *ec.rot_ends]
            max_chunks = max(max_chunks, len(all_metas))

            p_entries = [
                (cid, k_len, self.get_learned_token_info(token_key).pos_width)
                for cid, token_key, k_len, _ in ec.p_chunks
            ]
            p_rots = resolve_p_stream_rotary(p_entries, chunk_attn, all_rot_ends, device = device)

            p_embs, p_cids, p_roles, p_exps = [], [], [], []
            sample_token_locs = list(ec.c_token_locs)
            p_cur = ec.tokens.shape[0]

            for cid, token_key, k_len, custom_embed in ec.p_chunks:
                meta = all_metas[cid]
                p_role = chunk_token_role('learned', self_attn_rule(eff_rules, meta.attn_mod_id), meta.not_attended)
                p_embs.append(self.get_learned_token_embed(token_key, custom_embed))
                p_cids.append(torch.full((k_len,), cid, device = device, dtype = torch.long))
                p_roles.append(torch.full((k_len,), p_role, device = device, dtype = torch.long))
                p_exps.append(torch.full((k_len,), self.attn_mod_to_expert[meta.attn_mod_id], device = device, dtype = torch.long))
                sample_token_locs.append((cid, p_cur, p_cur + k_len, token_key))
                p_cur += k_len

            sample_token_locs.sort(key = lambda x: x[0])

            if p_embs:
                p_emb = cat(p_embs, dim = 0)
                p_len = p_emb.shape[0]
                dtype = ec.tokens.dtype if ec.tokens.shape[0] > 0 else p_emb.dtype
                suf_toks = cat((ec.tokens.to(dtype), p_emb.to(dtype)), dim = 0)
                suf_times = cat((ec.times.to(dtype), torch.zeros(p_len, device = device, dtype = dtype)), dim = 0)
                suf_is_mod = cat((ec.is_mod, torch.zeros(p_len, device = device, dtype = torch.bool)), dim = 0)
                suf_rot = cat((ec.rot_pos, *p_rots), dim = 0)
                suf_cids = cat((ec.chunk_ids, *p_cids), dim = 0)
                suf_roles = cat((ec.roles, *p_roles), dim = 0)
                suf_exps = cat((ec.expert_ids, *p_exps), dim = 0)
            else:
                suf_toks, suf_times, suf_is_mod, suf_rot, suf_cids, suf_roles, suf_exps = ec.tokens, ec.times, ec.is_mod, ec.rot_pos, ec.chunk_ids, ec.roles, ec.expert_ids

            max_suf_len = max(max_suf_len, suf_toks.shape[0])
            per_sample_data.append((ctx, suf_toks, suf_times, suf_is_mod, suf_rot, suf_cids, suf_roles, suf_exps, chunk_attn, sample_token_locs))

        if max_suf_len == 0:
            return extract_learned_tokens(self, torch.empty((batch, 0, self.dim), device = device, dtype = self.zero.dtype), [[] for _ in range(batch)])

        cache_in = cat([pad_right_at_dim_to(ctx.cache.to(device), max_prefix_len, dim = -2) for ctx in prefilled_list], dim = 2)

        total_kv = max_prefix_len + max_suf_len
        tok_chunk_id = torch.full((batch, total_kv), -1, device = device, dtype = torch.long)
        tok_role = torch.full((batch, total_kv), ROLE_PAD, device = device, dtype = torch.long)
        chunk_attn_padded = torch.zeros((batch, max_chunks, max_chunks), device = device, dtype = torch.bool)

        for b, (ctx, s_tok, _, _, _, s_cid, s_role, _, c_attn, _) in enumerate(per_sample_data):
            p_len, s_len = ctx.seq_len, size(s_tok, '[n] d')
            tok_chunk_id[b, :p_len], tok_role[b, :p_len] = ctx.cache_chunk_ids.to(device), ctx.cache_roles.to(device)
            tok_chunk_id[b, max_prefix_len : max_prefix_len + s_len], tok_role[b, max_prefix_len : max_prefix_len + s_len] = s_cid, s_role
            n_b = size(c_attn, '[i] j')
            chunk_attn_padded[b, :n_b, :n_b] = c_attn.to(device)

        _, tok_rows, time_rows, mod_rows, rot_rows, _, _, exp_rows, _, token_locs_all = zip(*per_sample_data)

        tokens_in = pad_sequence(list(tok_rows), dim = 0)
        embed = self.transformer(
            tokens_in,
            times = pad_sequence(list(time_rows), dim = 0),
            rotary_emb = self._rotary_emb_for(pad_sequence(list(rot_rows), dim = 0, value = 0)),
            is_any_modality = pad_sequence(list(mod_rows), dim = 0, value = False),
            cache = cache_in,
            decode_length = max_suf_len,
            expert_ids = pad_sequence(list(exp_rows), dim = 0, value = 0) if self.num_experts > 1 else None,
            **self._chunk_attn_kwargs(tokens_in, tok_chunk_id, tok_role, chunk_attn_padded, q_offset = max_prefix_len)
        )

        return extract_learned_tokens(self, embed, list(token_locs_all))

    def get_modality_transition(
        self,
        seq: Int['n'],
        fixed_modality_shape: tuple[int, ...] | None,
        forced_modality_id: ModalityKey | None,
        forced_modality_shape: tuple[int, ...] | None,
        last_token_id: int | None = None
    ) -> tuple[int, tuple[int, ...]] | None:
        """ if the last token of `seq` is a [som] token, return the (modality type, shape) of the modality to decode next, otherwise None """

        if self.num_modalities == 0 or (not exists(last_token_id) and seq.numel() == 0):
            return None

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
            if not exists(mod.decoder):
                continue
            ext_key = self.continuous_id_to_key[mod.modality_type]

            with temp_eval(mod.decoder):
                samples = apply_fn_modality_type(
                    mod.decoder,
                    samples,
                    modality_type = ext_key,
                    requires_batch_dim = self.modality_encoder_decoder_requires_batch_dim,
                    standardize_bare_float = (mod.modality_type == 0 and ext_key == 0)
                )

        for dmod in self.get_all_discrete_modality_info():
            if not exists(dmod.decoder):
                continue

            with temp_eval(dmod.decoder):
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
        uncond_prompt: SamplePrompt = None,
        velocity_guide_fn: Callable | None = None,
        commit_context_time: float = 1.,
        prefilled: PrefilledContext | None = None
    ) -> ModalitySample | Tensor:

        assert 0. <= commit_context_time <= 1., '`commit_context_time` must be in [0., 1.]'
        device = self.device

        # handle edge case where there are no text or discrete tokens

        if self.num_text_tokens == 0 and self.num_discrete_modalities == 0:
            logger.warning('you have `num_text_tokens` set to 0, so `sample` will be forwarded to `generate_modality_only(batch_size: int, modality_type: int | str)` method')

            forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

            return self.generate_modality_only(
                batch_size = 1,
                modality_type = forced_modality_id,
                fixed_modality_shape = default(forced_modality_shape, fixed_modality_shape),
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities,
                velocity_guide_fn = velocity_guide_fn
            )

        guide_fn, guide_needs_prefilled = prepare_velocity_guide_fn(velocity_guide_fn)

        # kv-cached decoding (or prefilled context / prefilled-aware guidance) delegates directly to `sample_many`

        if cache_kv or exists(prefilled) or guide_needs_prefilled:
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
                uncond_prompts = [uncond_prompt] if exists(uncond_prompt) else None,
                velocity_guide_fn = velocity_guide_fn,
                commit_context_time = commit_context_time,
                prefilled = [prefilled] if exists(prefilled) else None
            )[0]

        uncond_prompt_sample = self.prepare_prompt_sample(uncond_prompt, force_modality_at_start)[0] if exists(uncond_prompt) else None

        # take care of prompt being a raw tensor, either text or raw modality (image, video, actions, latents, etc)

        modality_sample, forced_modality_id, forced_modality_shape = self.prepare_prompt_sample(
            prompt,
            force_modality_at_start
        )

        num_prompt_parts = len(modality_sample)  # for slicing off the prompt at the end

        *_, last_modality_sample = modality_sample
        prompt_last_text_len = last_modality_sample.numel() if is_tensor(last_modality_sample) else 0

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
                    past_times = ones_times(1, num_past_modalities, device, value = commit_context_time)

                    embed, _ = self.forward(
                        [modality_sample],
                        times = past_times,
                        return_loss = False,
                        return_embed = True,
                        decode_length = 1,
                        decoding_text_or_modality = 'text'
                    )

                    logits = self.mask_non_discrete_logits(self.to_text_logits(embed[:, -1:])[0, 0])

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
                        commit_context_time = commit_context_time,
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
                    target_dtype = self.zero.dtype

                    if exists(init_modality_noise):
                        noise = init_modality_noise[:modality_length, :mod.dim_latent].to(device = device, dtype = target_dtype)
                        assert noise.shape == (modality_length, mod.dim_latent)
                        noise = noise.reshape(*modality_shape, mod.dim_latent)
                    else:
                        assert exists(modality_length)
                        noise = sample_modality_noise(mod.noise_dist, (*modality_shape, mod.dim_latent), device, dtype = target_dtype)

                    if mod.channel_first_latent:
                        noise = rearrange(noise, '... d -> d ...')

                    proj_shape = self._projected_modality_shape(noise, mod)
                    proj_length = math.prod(proj_shape)

                    use_cfg = cfg_scale != 1.
                    uncond_cache = None

                    if use_cfg:
                        # prepare unconditional history (and kv cache when no custom attn_rules restrict prefix)

                        uncond_history = build_uncond_history(
                            modality_sample, uncond_prompt_sample, num_prompt_parts, prompt_last_text_len, self.null_text_id
                        )
                        uncond_past_modalities = (
                            sum(self.parse_item(part)[0] == 'continuous' for part in uncond_history)
                            if exists(uncond_prompt_sample) else num_past_modalities
                        )

                        if not self.has_non_default_attn_rules:
                            uncond_past_times = ones_times(1, uncond_past_modalities, device, value = commit_context_time)
                            with torch.no_grad():
                                _, uncond_cache = self.forward(
                                    [uncond_history],
                                    times = uncond_past_times,
                                    return_loss = False,
                                    return_kv_cache = True,
                                    return_embed = True,
                                    decoding_text_or_modality = 'modality'
                                )

                    def ode_step_fn(step_times, denoised):
                        to_flow = partial(clean_to_flow, noised = denoised, times = step_times, eps = self.eps) if self.model_output_clean else identity

                        # Conditional Input (Text + Image)
                        cond_input = [[*modality_sample, (curr_modality_key, denoised)]]

                        step_times_cond = pad_left_at_dim(rearrange(step_times, ' -> 1 1'), num_past_modalities, dim = -1, value = commit_context_time)

                        embeds_cond, get_pred_flows_cond = self.forward(
                            cond_input,
                            times = step_times_cond,
                            return_embed = True,
                            decode_length = proj_length,
                            decoding_text_or_modality = 'modality'
                        )

                        parse_cond = get_pred_flows_cond[curr_modality_id][-1]
                        parsed_cond = parse_cond(embeds_cond, need_splice = True)
                        final_flow = to_flow(add_temp_batch_dim(mod.model_to_latent)(parsed_cond))

                        if use_cfg:
                            uncond_input = [[*uncond_history, (curr_modality_key, denoised)]]
                            step_times_uncond = pad_left_at_dim(rearrange(step_times, ' -> 1 1'), uncond_past_modalities, dim = -1, value = commit_context_time)

                            embeds_uncond, get_pred_flows_uncond = self.forward(
                                uncond_input,
                                times = step_times_uncond,
                                return_embed = True,
                                cache = uncond_cache,
                                decode_length = proj_length,
                                decoding_text_or_modality = 'modality'
                            )

                            parse_uncond = get_pred_flows_uncond[curr_modality_id][-1]
                            parsed_uncond = parse_uncond(embeds_uncond, need_splice = not exists(uncond_cache))
                            uncond_flow = to_flow(add_temp_batch_dim(mod.model_to_latent)(parsed_uncond))

                            final_flow = uncond_flow + cfg_scale * (final_flow - uncond_flow)

                        if exists(guide_fn):
                            final_flow = guide_fn(
                                rearrange(denoised, '... -> 1 ...'),
                                rearrange(final_flow, '... -> 1 ...'),
                                step_times,
                                curr_modality_key,
                                (0,)
                            )[0]

                        return final_flow

                    sampled_modality = self._integrate_ode(ode_step_fn, noise, modality_steps)

                    # add the sampled modality tokens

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
        uncond_prompts: list[SamplePrompt] | SamplePrompt | None = None,
        velocity_guide_fn: Callable | None = None,
        commit_context_time: float = 1.,
        prefilled: PrefilledContext | list[PrefilledContext | None] | None = None,
        show_pbar: bool = True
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

        prefilled_list: list[PrefilledContext | None] = normalize_batch_arg(prefilled, len(prompts), 'prefilled')

        if self.num_text_tokens == 0 and self.num_discrete_modalities == 0:
            logger.warning('you have `num_text_tokens` set to 0, so `sample_many` will be forwarded to `generate_modality_only(batch_size: int, modality_type: int | str)` method')
            forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)
            mod_key = self.continuous_id_to_key[self.resolve_continuous_modality_id(forced_modality_id)]
            generated = self.generate_modality_only(
                batch_size = len(prompts),
                modality_type = forced_modality_id,
                fixed_modality_shape = default(forced_modality_shape, fixed_modality_shape),
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities,
                velocity_guide_fn = velocity_guide_fn
            )
            return [[ModalityItem(mod_key, item)] for item in generated.unbind(0)]

        guide_fn, guide_needs_prefilled = prepare_velocity_guide_fn(velocity_guide_fn)
        uncond_prompts_list = normalize_batch_arg(uncond_prompts, len(prompts), 'uncond_prompts')
        rules_cpu = self._effective_attn_rules_cpu() if self.has_non_default_attn_rules else None

        def measure_prompt_sample(sample):
            seq_len = position_collapse = num_past = 0
            track_rules = exists(rules_cpu)
            mod_id_parts = [] if track_rules else None
            chunk_id_parts = [] if track_rules else None
            role_parts = [] if track_rules else None
            cid = 0

            for part in sample:
                outer = part if isinstance(part, Chunk) else None
                inner = outer.item if exists(outer) else part
                is_learned, token_key, _ = parse_learned_item(self, inner)
                if is_learned:
                    info = self.get_learned_token_info(token_key)
                    ln = info.num_tokens
                    pw = min(info.pos_width, ln)
                    seq_len += ln
                    position_collapse += ln - pw
                    if exists(mod_id_parts):
                        mid = self.attn_mod_key_to_id[token_key]
                        not_attended = normalize_item_spec(outer.loss_weight)[1] if exists(outer) else False
                        role = chunk_token_role('learned', self_attn_rule(rules_cpu, mid), not_attended)
                        mod_id_parts.append(torch.full((ln,), mid, device = device, dtype = torch.long))
                        chunk_id_parts.append(torch.full((ln,), cid, device = device, dtype = torch.long))
                        role_parts.append(torch.full((ln,), role, device = device, dtype = torch.long))
                    cid += 1
                    continue

                kind, tensor_val, target, lw = self.parse_item(inner)
                if exists(outer) and exists(outer.loss_weight):
                    lw = outer.loss_weight
                _, not_attended = normalize_item_spec(lw)

                if kind in ('text', 'discrete'):
                    ln = tensor_val.numel()
                    seq_len += ln
                    if exists(mod_id_parts):
                        mid = 0 if kind == 'text' else self.attn_mod_key_to_id[target]
                        role = chunk_token_role(kind, self_attn_rule(rules_cpu, mid), not_attended)
                        mod_id_parts.append(torch.full((ln,), mid, device = device, dtype = torch.long))
                        chunk_id_parts.append(torch.full((ln,), cid, device = device, dtype = torch.long))
                        role_parts.append(torch.full((ln,), role, device = device, dtype = torch.long))
                    cid += 1
                    continue

                num_past += 1
                mod = self.get_modality_info(target)
                proj_axial = self._projected_modality_shape(tensor_val, mod)
                mod_len = math.prod(proj_axial)

                seq_len += mod_len
                position_collapse += mod_len - 1
                if exists(mod_id_parts):
                    mid = self.attn_mod_key_to_id[self.continuous_id_to_key[target]]
                    role = chunk_token_role('continuous', self_attn_rule(rules_cpu, mid), not_attended)
                    mod_id_parts.append(torch.full((mod_len,), mid, device = device, dtype = torch.long))
                    chunk_id_parts.append(torch.full((mod_len,), cid, device = device, dtype = torch.long))
                    role_parts.append(torch.full((mod_len,), role, device = device, dtype = torch.long))
                cid += 1

            if exists(mod_id_parts):
                empty_l = torch.empty((0,), device = device, dtype = torch.long)
                cache_mod_ids = cat(mod_id_parts) if mod_id_parts else empty_l
                cache_chunk_ids = cat(chunk_id_parts) if chunk_id_parts else empty_l
                cache_roles = cat(role_parts) if role_parts else empty_l
            else:
                cache_mod_ids = cache_chunk_ids = cache_roles = None

            return _PromptMeasurement(
                seq_len = seq_len,
                tokens_seen = seq_len - position_collapse,
                num_past = num_past,
                mod_ids = cache_mod_ids,
                chunk_ids = cache_chunk_ids,
                roles = cache_roles,
                next_chunk_id = cid
            )

        # build the initial samples - either batched from `PrefilledContext`s or from scratch

        forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

        states: list[_SamplingState] = [None] * len(prompts)
        num_prompt_parts: list[int] = [0] * len(prompts)
        first_logits_list: list[Tensor | None] = [None] * len(prompts)

        prefilled_indices = [i for i, ctx in enumerate(prefilled_list) if exists(ctx)]
        unprefilled_indices: list[int] = []
        unprefilled_seq_lens: list[int] = []
        unprefilled_unconds: list[tuple[int, ModalitySample, int, int]] = []

        def state_from_prefilled(ind: int, ctx_ext: PrefilledContext, guide_ctx: PrefilledContext) -> _SamplingState:
            sample_copy = list(ctx_ext.sample)
            num_prompt_parts[ind] = len(sample_copy)
            last_part = sample_copy[-1]
            last_token = atleast_1d(last_part[-1]) if is_tensor(last_part) else None
            first_logits_list[ind] = ctx_ext.last_logits[0].to(device)
            n_chunks = len(ctx_ext.chunk_metas)
            has_cids = exists(ctx_ext.cache_chunk_ids) and ctx_ext.cache_chunk_ids.numel() > 0
            last_cid = int(ctx_ext.cache_chunk_ids[-1].item()) if has_cids else max(0, n_chunks - 1)
            def opt_rule_dev(t):
                return t.to(device) if (self.has_non_default_attn_rules and exists(t)) else None

            return _SamplingState(
                sample = sample_copy,
                curr_seq = last_part if is_tensor(last_part) else tensor([self.sos_id], device = device),
                last_token = last_token,
                batch_idx = ind,
                prefilled = guide_ctx,
                cache = ctx_ext.cache.to(device),
                uncond_cache = ctx_ext.uncond_cache.to(device) if exists(ctx_ext.uncond_cache) else None,
                uncond_sample = list(ctx_ext.uncond_sample) if exists(ctx_ext.uncond_sample) else None,
                uncond_tokens_seen = ctx_ext.uncond_tokens_seen,
                uncond_cache_mod_ids = opt_rule_dev(ctx_ext.uncond_cache_mod_ids),
                uncond_cache_chunk_ids = opt_rule_dev(ctx_ext.uncond_cache_chunk_ids),
                uncond_cache_roles = opt_rule_dev(ctx_ext.uncond_cache_roles),
                cache_mod_ids = opt_rule_dev(ctx_ext.cache_mod_ids),
                cache_chunk_ids = opt_rule_dev(ctx_ext.cache_chunk_ids),
                cache_roles = opt_rule_dev(ctx_ext.cache_roles),
                next_chunk_id = max(n_chunks, last_cid + 1),
                curr_chunk_id = last_cid,
                prompt_last_text_len = last_part.numel() if is_tensor(last_part) else 0,
                tokens_seen = ctx_ext.tokens_seen,
                num_past_modalities = ctx_ext.num_past_modalities
            )

        def attach_uncond_prompt(state: _SamplingState, ind: int, u_prompt: SamplePrompt):
            u_sample, _, _ = self.prepare_prompt_sample(u_prompt, force_modality_at_start)
            uncond_measured = measure_prompt_sample(u_sample)
            state.uncond_sample = u_sample
            state.uncond_tokens_seen = uncond_measured.tokens_seen
            state.uncond_cache_mod_ids = uncond_measured.mod_ids
            state.uncond_cache_chunk_ids = uncond_measured.chunk_ids
            state.uncond_cache_roles = uncond_measured.roles
            state.uncond_cache = None
            unprefilled_unconds.append((ind, u_sample, uncond_measured.seq_len, uncond_measured.num_past))

        if prefilled_indices:
            ext_ctxs = self.extend_prefill_many(
                [prefilled_list[i] for i in prefilled_indices],
                [prompts[i] for i in prefilled_indices],
                force_modality_at_start = force_modality_at_start,
                cache_uncond = [
                    (cfg_scale != 1.) and exists(prefilled_list[i].uncond_cache) and (exists(prompts[i]) or not exists(uncond_prompts_list[i]))
                    for i in prefilled_indices
                ],
                uncond_prompts = [
                    uncond_prompts_list[i] if exists(prompts[i]) else None
                    for i in prefilled_indices
                ] if cfg_scale != 1. else None
            )
            for ind, ctx_ext in zip(prefilled_indices, ext_ctxs):
                state = state_from_prefilled(ind, ctx_ext, ctx_ext.strip_forced_prefix())

                # when prompt is None, `uncond_prompt` is a standalone unconditional prompt (not a suffix extension)
                u_prompt = uncond_prompts_list[ind]
                if exists(u_prompt) and cfg_scale != 1. and not exists(prompts[ind]):
                    attach_uncond_prompt(state, ind, u_prompt)

                states[ind] = state

        unprefilled_raw_indices = [i for i, ctx in enumerate(prefilled_list) if not exists(ctx)]

        if unprefilled_raw_indices and guide_needs_prefilled:
            raw_ctxs = self.prefill_many(
                [prompts[i] for i in unprefilled_raw_indices],
                force_modality_at_start = force_modality_at_start,
                context_time = commit_context_time,
                cache_uncond = (cfg_scale != 1.),
                uncond_prompts = [uncond_prompts_list[i] for i in unprefilled_raw_indices] if cfg_scale != 1. else None
            )
            for ind, ctx in zip(unprefilled_raw_indices, raw_ctxs):
                states[ind] = state_from_prefilled(ind, ctx, ctx.strip_forced_prefix())
            unprefilled_raw_indices = []

        for ind in unprefilled_raw_indices:
            prompt, u_prompt = prompts[ind], uncond_prompts_list[ind]

            sample, forced_modality_id, forced_modality_shape = self.prepare_prompt_sample(
                prompt,
                force_modality_at_start
            )

            num_prompt_parts[ind] = len(sample)  # for slicing off the prompt at the end
            measured = measure_prompt_sample(sample)

            last_part = sample[-1]
            last_token = atleast_1d(last_part[-1]) if is_tensor(last_part) else None

            state = _SamplingState(
                sample = sample,
                curr_seq = last_part if is_tensor(last_part) else tensor([self.sos_id], device = device),
                last_token = last_token,
                batch_idx = ind,
                cache_mod_ids = measured.mod_ids,
                cache_chunk_ids = measured.chunk_ids,
                cache_roles = measured.roles,
                next_chunk_id = measured.next_chunk_id,
                curr_chunk_id = max(0, measured.next_chunk_id - 1),
                prompt_last_text_len = last_part.numel() if is_tensor(last_part) else 0,
                tokens_seen = measured.tokens_seen,
                num_past_modalities = measured.num_past
            )

            if exists(u_prompt) and cfg_scale != 1.:
                attach_uncond_prompt(state, ind, u_prompt)

            states[ind] = state
            unprefilled_indices.append(ind)
            unprefilled_seq_lens.append(measured.seq_len)

        # one batched forward over any un-prefilled prompts (and explicit unconditional CFG prompts)

        if unprefilled_indices or unprefilled_unconds:
            unprefilled_states = [states[i] for i in unprefilled_indices]
            prefill_samples = [state.sample for state in unprefilled_states] + [u_sample for _, u_sample, _, _ in unprefilled_unconds]
            max_past_modalities = max(
                [state.num_past_modalities for state in unprefilled_states] + [u_past for _, _, _, u_past in unprefilled_unconds],
                default = 0
            )
            init_times = ones_times(len(prefill_samples), max_past_modalities, device, value = commit_context_time)

            (embed, _), (init_cache_tensor, _) = self.forward(
                prefill_samples,
                times = init_times,
                return_loss = False,
                return_embed = True,
                decoding_text_or_modality = 'text',
                return_kv_cache = True
            )

            num_cond = len(unprefilled_states)
            if num_cond > 0:
                last_pos_idx = tensor([sl - 1 for sl in unprefilled_seq_lens], device = device, dtype = torch.long)
                unprefilled_logits = self.to_text_logits(embed[torch.arange(num_cond, device = device), last_pos_idx])

                for local_ind, (global_ind, seq_len) in enumerate(zip(unprefilled_indices, unprefilled_seq_lens)):
                    states[global_ind].cache = init_cache_tensor[:, :, local_ind:local_ind + 1, :, :seq_len]
                    first_logits_list[global_ind] = unprefilled_logits[local_ind]

            for u_off, (global_ind, _, u_seq_len, _) in enumerate(unprefilled_unconds):
                u_idx = num_cond + u_off
                states[global_ind].uncond_cache = init_cache_tensor[:, :, u_idx:u_idx + 1, :, :u_seq_len]

        first_logits = stack(first_logits_list, dim = 0)

        def _proj_shape_for_latent_shape(mod: ModalityInfo, lat_shape: tuple[int, ...]) -> tuple[int, ...]:
            if _is_shape_preserving_proj(mod.latent_to_model):
                return lat_shape
            dummy_shape = (1, mod.dim_latent, *lat_shape) if mod.channel_first_latent else (1, *lat_shape, mod.dim_latent)
            with torch.no_grad():
                proj = mod.latent_to_model(torch.zeros(dummy_shape, device = device, dtype = self.zero.dtype))
            return tuple(proj.shape[1:-1])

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
            proj_shape = _proj_shape_for_latent_shape(mod, modality_shape)

            state.curr_modality_id = curr_modality_id
            state.modality_shape = modality_shape
            state.modality_length = math.prod(modality_shape)
            state.proj_shape = proj_shape
            state.proj_length = math.prod(proj_shape)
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

            key, d_shape = transition
            state.curr_discrete_key = key
            state.discrete_tokens = []
            state.discrete_shape = d_shape
            state.discrete_target_len = math.prod(d_shape) if exists(d_shape) else None
            state.needs_finalize_discrete = False
            state.curr_chunk_id = state.next_chunk_id
            state.next_chunk_id += 1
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
            state.curr_chunk_id = state.next_chunk_id
            state.next_chunk_id += 1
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
                state.curr_chunk_id = state.next_chunk_id
                state.next_chunk_id += 1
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

        # kv cache & attention mask helpers

        rules_dev = self.attn_rules.to(device) if self.has_non_default_attn_rules else None

        def pad_kv_caches(caches, max_seq_len):
            # right-pad each sample's kv cache (layers, k/v, batch, heads, seq, dim_head) and concat along batch
            return cat([pad_right_at_dim_to(cache, max_seq_len, dim = -2) for cache in caches], dim = 2)

        def kv_padding_mask(
            cache_seq_lens,
            max_seq_len,
            block_lens = None,
            max_block_len = 1,
            group = None,
            q_mod_ids = None,
            mod_ids_list = None,
            chunk_ids_list = None,
            roles_list = None,
            q_chunk_ids = None,
            is_new_chunk = False
        ):
            has_rule_mask = exists(rules_dev) and exists(group) and exists(q_mod_ids)
            uniform_prefix = all(sl == max_seq_len for sl in cache_seq_lens)
            uniform_block = not exists(block_lens) or all(bl == max_block_len for bl in block_lens)

            if uniform_prefix and uniform_block and not has_rule_mask:
                return None

            prefix_mask = lens_to_mask(tensor(cache_seq_lens, device = device), max_seq_len)

            if has_rule_mask:
                ids_seq = default(mod_ids_list, [state.cache_mod_ids for state in group])
                cids_seq = default(chunk_ids_list, [state.cache_chunk_ids for state in group])
                roles_seq = default(roles_list, [state.cache_roles for state in group])
                q_cids = default(q_chunk_ids, [state.curr_chunk_id for state in group])

                for b_i, (c_mod_ids, c_cids, c_roles, q_mid, q_cid, sl) in enumerate(zip(ids_seq, cids_seq, roles_seq, q_mod_ids, q_cids, cache_seq_lens)):
                    if exists(c_mod_ids) and sl > 0:
                        prefix_mask[b_i, :sl] &= eval_prefix_attn_rule(
                            rules_dev, q_mid, q_cid,
                            c_mod_ids[:sl],
                            c_cids[:sl] if exists(c_cids) else None,
                            c_roles[:sl] if exists(c_roles) else None,
                            is_new_chunk = is_new_chunk
                        )

            if exists(block_lens):
                block_mask = lens_to_mask(tensor(block_lens, device = device), max_block_len)
            else:
                block_mask = torch.ones((len(cache_seq_lens), max_block_len), device = device, dtype = torch.bool)

            block_2d = block_mask.unsqueeze(1).expand(-1, max_block_len, -1)

            if has_rule_mask:
                self_rules = [self_attn_rule(rules_cpu, q_mid) for q_mid in q_mod_ids]
                if any((r == ATTN_CAUSAL and max_block_len > 1) or r == ATTN_NONE for r in self_rules):
                    block_2d = block_2d.clone()
                    tril_mask = None
                    for b_i, self_rule in enumerate(self_rules):
                        if self_rule == ATTN_CAUSAL and max_block_len > 1:
                            if not exists(tril_mask):
                                tril_mask = torch.ones((max_block_len, max_block_len), device = device, dtype = torch.bool).tril_()
                            block_2d[b_i] &= tril_mask
                        elif self_rule == ATTN_NONE and bool(prefix_mask[b_i].any()):
                            block_2d[b_i] = False

            return cat((prefix_mask.unsqueeze(1).expand(-1, max_block_len, -1), block_2d), dim = -1)

        def slice_kv_cache(new_cache, ind, seq_len, max_seq_len, block_len = 1):
            kv = new_cache[:, :, ind:ind + 1]
            if seq_len == max_seq_len:
                return kv[..., :seq_len + block_len, :]
            return cat((kv[..., :seq_len, :], kv[..., max_seq_len:max_seq_len + block_len, :]), dim = -2)

        def advance_text_cache(group):
            session = ArBatchSession(self, group, max_length, rules_dev = rules_dev)
            embed = session.step()
            session.flush()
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

        def run_ar_group(ar_group):
            while ar_group:
                session = ArBatchSession(self, ar_group, max_length, rules_dev = rules_dev)
                while True:
                    pbar.set_description('decoding tokens')
                    embed = session.step()

                    to_finalize = [s for s in ar_group if s.needs_finalize_discrete]
                    sample_idx = [i for i, s in enumerate(ar_group) if not s.needs_finalize_discrete]

                    if sample_idx:
                        to_sample = [ar_group[i] for i in sample_idx]
                        step_embed = embed[:, -1] if len(sample_idx) == len(ar_group) else embed[:, -1].index_select(0, tensor(sample_idx, device = device, dtype = torch.long))
                        logits = self.to_text_logits(step_embed)
                        sampled, sampled_ids = sample_ar_batch(self, to_sample, logits, temperature = text_temperature, min_p = text_min_p)

                        for state, token, token_id in zip(to_sample, sampled, sampled_ids):
                            commit_ar_token(state, token, token_id, pbar = pbar)

                    for state in to_finalize:
                        append_discrete_result(state, self.get_discrete_modality_info(state.curr_discrete_key))

                    next_ar = [s for s in ar_group if s.phase in ('text', 'discrete')]
                    if len(next_ar) != len(ar_group):
                        ar_group = next_ar
                        break
                session.flush()

        # one batched modality decoding step - all samples in the modality phase share a single
        # joint ode trajectory with a preallocated kv workspace

        def step_modality(group):
            # commit any newly sampled [som] tokens into the kv cache before attending to them

            to_commit = [state for state in group if state.needs_commit_last_token]

            if to_commit:
                advance_text_cache(to_commit)

            group_batch = len(group)

            mods = [self.get_modality_info(state.curr_modality_id) for state in group]

            # per-sample latent & projected lengths, and the group's maxima

            modality_lengths = [state.modality_length for state in group]
            proj_lengths = [state.proj_length for state in group]
            dim_latents = [state.dim_latent for state in group]
            cache_seq_lens = [state.cache.shape[-2] for state in group]

            max_modality_length = max(modality_lengths)
            max_proj_length = max(proj_lengths)
            max_dim_latent = max(dim_latents)
            max_seq_len = max(cache_seq_lens)

            is_uniform = all(
                state.curr_modality_id == group[0].curr_modality_id and state.modality_shape == group[0].modality_shape
                for state in group
            )

            # precompute axial positional embeddings for projected shapes

            pos_embs = [
                mod.pos_emb_mlp(tensor(state.proj_shape, device = device), flatten = True)
                if exists(mod.pos_emb_mlp) else None
                for state, mod in zip(group, mods)
            ]

            # initial noise for the joint ode state - each sample at its own (length, dim) slice

            target_dtype = self.zero.dtype
            noise = torch.zeros((group_batch, max_modality_length, max_dim_latent), device = device, dtype = target_dtype)

            for ind, (state, mod, modality_length, dim_latent) in enumerate(zip(group, mods, modality_lengths, dim_latents)):
                if exists(init_modality_noise):
                    one_noise = init_modality_noise[:modality_length, :dim_latent].to(device = device, dtype = target_dtype)
                else:
                    one_noise = sample_modality_noise(mod.noise_dist, (*state.modality_shape, dim_latent), device, dtype = target_dtype).reshape(modality_length, dim_latent)

                assert one_noise.shape == (modality_length, dim_latent)

                noise[ind, :modality_length, :dim_latent] = one_noise

            # prepare conditional + unconditional kv caches (batched prefill for CFG)

            cache_tensor = pad_kv_caches([state.cache for state in group], max_seq_len)
            use_cfg = cfg_scale != 1.
            group_indices = tuple(state.batch_idx for state in group)

            mod_q_ids = [
                self.attn_mod_key_to_id[self.continuous_id_to_key[state.curr_modality_id]]
                for state in group
            ] if (self.has_custom_attn_rules or self.num_experts > 1) else None

            cond_tokens_seen = [state.tokens_seen for state in group]
            positions = tensor(cond_tokens_seen, device = device, dtype = torch.long)
            rotary_emb = self.rotary_emb(positions).view(group_batch, 1, 1, -1).expand(-1, -1, max_proj_length, -1)
            mask = kv_padding_mask(
                cache_seq_lens, max_seq_len, proj_lengths, max_proj_length,
                group = group, q_mod_ids = mod_q_ids, is_new_chunk = False
            )

            if use_cfg:
                has_valid_uncond_cache = all(
                    exists(state.uncond_cache) and (exists(state.uncond_sample) or state.uncond_cache.shape[-2] == seq_len)
                    for state, seq_len in zip(group, cache_seq_lens)
                )

                if has_valid_uncond_cache:
                    uncond_seq_lens = [state.uncond_cache.shape[-2] for state in group]
                    uncond_tokens_seen = [default(state.uncond_tokens_seen, state.tokens_seen) for state in group]
                    uncond_mod_ids = [default(state.uncond_cache_mod_ids, state.cache_mod_ids) for state in group]
                    uncond_chunk_ids = [default(state.uncond_cache_chunk_ids, state.cache_chunk_ids) for state in group]
                    uncond_roles = [default(state.uncond_cache_roles, state.cache_roles) for state in group]
                    joint_max_seq_len = max(max_seq_len, max(uncond_seq_lens))
                    uncond_cache_batch = pad_kv_caches([state.uncond_cache for state in group], joint_max_seq_len)
                else:
                    uncond_histories = [
                        build_uncond_history(
                            state.sample, state.uncond_sample,
                            num_prompt_parts[state.batch_idx], state.prompt_last_text_len, self.null_text_id
                        )
                        for state in group
                    ]
                    u_measured = [measure_prompt_sample(h) for h in uncond_histories]
                    uncond_seq_lens = [m.seq_len for m in u_measured]
                    uncond_tokens_seen = [m.tokens_seen for m in u_measured]
                    max_uncond_past = max((m.num_past for m in u_measured), default = 0)
                    uncond_mod_ids = [m.mod_ids for m in u_measured]
                    uncond_chunk_ids = [m.chunk_ids for m in u_measured]
                    uncond_roles = [m.roles for m in u_measured]

                    uncond_times = ones_times(group_batch, max_uncond_past, device, value = commit_context_time)
                    _, (uncond_cache_batch, _) = self.forward(
                        uncond_histories,
                        times = uncond_times,
                        return_loss = False,
                        return_kv_cache = True,
                        return_embed = True,
                        decoding_text_or_modality = 'modality'
                    )
                    joint_max_seq_len = max(max_seq_len, uncond_cache_batch.shape[-2])
                    uncond_cache_batch = pad_right_at_dim_to(uncond_cache_batch, joint_max_seq_len, dim = -2)

                cond_cache_joint = pad_right_at_dim_to(cache_tensor, joint_max_seq_len, dim = -2)
                joint_cache = cat((cond_cache_joint, uncond_cache_batch), dim = 2)

                def _same_opt_tensor(a, b):
                    return (a is b) or (exists(a) and exists(b) and torch.equal(a, b))

                same_uncond_layout = (
                    joint_max_seq_len == max_seq_len
                    and uncond_seq_lens == cache_seq_lens
                    and uncond_tokens_seen == cond_tokens_seen
                    and (
                        not self.has_non_default_attn_rules
                        or all(
                            _same_opt_tensor(u_m, state.cache_mod_ids)
                            and _same_opt_tensor(u_c, state.cache_chunk_ids)
                            and _same_opt_tensor(u_r, state.cache_roles)
                            for state, u_m, u_c, u_r in zip(group, uncond_mod_ids, uncond_chunk_ids, uncond_roles)
                        )
                    )
                )

                if same_uncond_layout:
                    joint_rotary = rotary_emb.repeat(2, 1, 1, 1)
                    joint_mask = mask.repeat(2, 1, 1) if exists(mask) else None
                else:
                    uncond_positions = tensor(uncond_tokens_seen, device = device, dtype = torch.long)
                    uncond_rotary = self.rotary_emb(uncond_positions).view(group_batch, 1, 1, -1).expand(-1, -1, max_proj_length, -1)
                    joint_rotary = cat((rotary_emb, uncond_rotary), dim = 0)
                    cond_mask_j = kv_padding_mask(
                        cache_seq_lens, joint_max_seq_len, proj_lengths, max_proj_length,
                        group = group, q_mod_ids = mod_q_ids, is_new_chunk = False
                    )
                    uncond_q_cids = [
                        c[-1] if (exists(c) and c.numel() > 0) else state.curr_chunk_id
                        for state, c in zip(group, uncond_chunk_ids)
                    ]
                    uncond_mask_j = kv_padding_mask(
                        uncond_seq_lens, joint_max_seq_len, proj_lengths, max_proj_length,
                        group = group, q_mod_ids = mod_q_ids, q_chunk_ids = uncond_q_cids,
                        mod_ids_list = uncond_mod_ids, chunk_ids_list = uncond_chunk_ids, roles_list = uncond_roles,
                        is_new_chunk = False
                    )
                    if exists(cond_mask_j) or exists(uncond_mask_j):
                        full_m = torch.ones((group_batch, max_proj_length, joint_max_seq_len + max_proj_length), device = device, dtype = torch.bool)
                        joint_mask = cat((default(cond_mask_j, full_m), default(uncond_mask_j, full_m)), dim = 0)
                    else:
                        joint_mask = None
            else:
                joint_max_seq_len = max_seq_len
                joint_cache = cache_tensor
                joint_rotary = rotary_emb
                joint_mask = mask

            # preallocate ode kv workspace outside the ode loop

            ode_ws_len = joint_max_seq_len + max_proj_length
            ode_ws = torch.empty(
                (joint_cache.shape[0], 2, joint_cache.shape[2], joint_cache.shape[3], ode_ws_len, joint_cache.shape[5]),
                device = device, dtype = joint_cache.dtype
            )
            ode_ws[..., :joint_max_seq_len, :].copy_(joint_cache)

            # prebuild expert route outside the ode loop

            if self.num_experts > 1 and exists(mod_q_ids):
                exp_ids_cpu = tensor([self.attn_mod_to_expert[m] for m in mod_q_ids], dtype = torch.long).unsqueeze(-1).expand(group_batch, max_proj_length)
                mod_expert_route = build_expert_route(None, self.num_experts, ids_cpu = exp_ids_cpu, device = device)
                if use_cfg:
                    joint_exp_cpu = exp_ids_cpu.repeat(2, 1)
                    joint_expert_route = build_expert_route(None, self.num_experts, ids_cpu = joint_exp_cpu, device = device)
                else:
                    joint_expert_route = mod_expert_route
            else:
                mod_expert_route = joint_expert_route = None

            def unflatten_latent(latent, mod, m_shape):
                b = latent.shape[0]
                latent = latent.reshape(b, *m_shape, mod.dim_latent)
                return latent.movedim(-1, 1) if mod.channel_first_latent else latent

            def flatten_latent(latent, mod):
                b = latent.shape[0]
                if mod.channel_first_latent:
                    latent = latent.movedim(1, -1)
                return latent.reshape(b, -1, mod.dim_latent)

            def project_to_model(mod, latent, m_shape):
                b = latent.shape[0]
                return mod.latent_to_model(unflatten_latent(latent, mod, m_shape)).reshape(b, -1, self.dim)

            def project_to_latent(mod, embed, p_shape):
                b = embed.shape[0]
                out = mod.model_to_latent(embed.reshape(b, *p_shape, self.dim))
                return flatten_latent(out, mod)

            def embed_modality_batch(latents):
                if is_uniform:
                    raw = project_to_model(mods[0], latents, group[0].modality_shape)
                    return (raw + pos_embs[0]) if exists(pos_embs[0]) else raw

                x = torch.zeros((group_batch, max_proj_length, self.dim), device = device, dtype = target_dtype)

                for ind, (modality_length, proj_length, dim_latent, state, mod, pos_emb) in enumerate(zip(modality_lengths, proj_lengths, dim_latents, group, mods, pos_embs)):
                    raw = project_to_model(mod, latents[ind:ind + 1, :modality_length, :dim_latent], state.modality_shape)[0]
                    x[ind, :proj_length] = (raw + pos_emb) if exists(pos_emb) else raw

                return x

            def parse_flows(embed, denoised, step_times):
                if is_uniform:
                    out = project_to_latent(mods[0], embed, group[0].proj_shape)
                    return clean_to_flow(out, denoised, step_times, self.eps) if self.model_output_clean else out

                flows = torch.zeros((group_batch, max_modality_length, max_dim_latent), device = device, dtype = denoised.dtype)

                for ind, (modality_length, proj_length, dim_latent, state, mod) in enumerate(zip(modality_lengths, proj_lengths, dim_latents, group, mods)):
                    out = project_to_latent(mod, embed[ind:ind + 1, :proj_length], state.proj_shape)[0]
                    if self.model_output_clean:
                        out = clean_to_flow(out, denoised[ind, :modality_length, :dim_latent], step_times, self.eps)
                    flows[ind, :modality_length, :dim_latent] = out

                return flows

            def ode_step_fn(step_times, denoised):
                x = embed_modality_batch(denoised)

                embed = self.transformer(
                    cat((x, x), dim = 0) if use_cfg else x,
                    times = step_times,
                    decode_length = max_proj_length,
                    rotary_emb = joint_rotary,
                    attn_mask = joint_mask,
                    is_any_modality = True,
                    expert_ids = joint_expert_route,
                    _kv_workspace = (ode_ws, joint_max_seq_len)
                )

                if not use_cfg:
                    flows = parse_flows(embed, denoised, step_times)
                elif is_uniform:
                    # single batched projection and affine cfg
                    out_all = project_to_latent(mods[0], embed, group[0].proj_shape)
                    out_cond, out_uncond = out_all.chunk(2, dim = 0)
                    out_cfg = out_uncond + cfg_scale * (out_cond - out_uncond)
                    flows = clean_to_flow(out_cfg, denoised, step_times, self.eps) if self.model_output_clean else out_cfg
                else:
                    embed_cond, embed_uncond = embed.chunk(2, dim = 0)
                    cond_flows = parse_flows(embed_cond, denoised, step_times)
                    uncond_flows = parse_flows(embed_uncond, denoised, step_times)
                    flows = uncond_flows + cfg_scale * (cond_flows - uncond_flows)

                if exists(guide_fn):
                    if is_uniform:
                        mod0, shape0 = mods[0], group[0].modality_shape
                        mod_key0 = self.continuous_id_to_key[group[0].curr_modality_id]
                        guided = guide_fn(
                            unflatten_latent(denoised, mod0, shape0),
                            unflatten_latent(flows, mod0, shape0),
                            step_times, mod_key0, group_indices,
                            [state.prefilled for state in group]
                        )
                        flows = flatten_latent(guided, mod0)
                    else:
                        flows = flows.clone()
                        for ind, (ml, dl, state, mod) in enumerate(zip(modality_lengths, dim_latents, group, mods)):
                            mod_key = self.continuous_id_to_key[state.curr_modality_id]
                            guided_i = guide_fn(
                                unflatten_latent(denoised[ind:ind + 1, :ml, :dl], mod, state.modality_shape),
                                unflatten_latent(flows[ind:ind + 1, :ml, :dl], mod, state.modality_shape),
                                step_times, mod_key, (state.batch_idx,),
                                [state.prefilled]
                            )
                            flows[ind, :ml, :dl] = flatten_latent(guided_i, mod)[0]

                return flows

            final = self._integrate_ode(ode_step_fn, noise, modality_steps)

            # commit the final sampled modalities into the kv cache only if at least one sample continues decoding

            will_continue = any(state.num_tokens + state.modality_length <= max_length for state in group)
            new_kv_cache = None

            if will_continue:
                if commit_context_time < 1.:
                    commit_noise = torch.zeros_like(final)
                    for ind, (state, mod, modality_length, dim_latent) in enumerate(zip(group, mods, modality_lengths, dim_latents)):
                        commit_noise[ind, :modality_length, :dim_latent] = sample_modality_noise(
                            mod.noise_dist, (*state.modality_shape, dim_latent), device, final.dtype
                        ).reshape(modality_length, dim_latent)
                    commit_final = torch.lerp(commit_noise, final, commit_context_time)
                else:
                    commit_final = final

                final_x = embed_modality_batch(commit_final)
                final_t = tensor(commit_context_time, device = device)

                _, new_kv_cache = self.transformer(
                    final_x,
                    times = final_t,
                    cache = cache_tensor,
                    decode_length = max_proj_length,
                    rotary_emb = rotary_emb,
                    attn_mask = mask,
                    is_any_modality = True,
                    return_kv_cache = True,
                    expert_ids = mod_expert_route
                )

            # commit the final kv cache, append the sampled modality and the [eom] token

            for ind, (seq_len, modality_length, proj_length, state, mod) in enumerate(zip(cache_seq_lens, modality_lengths, proj_lengths, group, mods)):
                if exists(new_kv_cache):
                    state.cache = slice_kv_cache(new_kv_cache, ind, seq_len, max_seq_len, proj_length)
                state.uncond_cache = None
                if exists(state.cache_mod_ids):
                    mod_cid = state.curr_chunk_id
                    state.cache_mod_ids = cat((state.cache_mod_ids, torch.full((proj_length,), mod_q_ids[ind], device = device, dtype = torch.long)))
                    if exists(state.cache_chunk_ids):
                        state.cache_chunk_ids = cat((state.cache_chunk_ids, torch.full((proj_length,), mod_cid, device = device, dtype = torch.long)))
                    if exists(state.cache_roles):
                        mod_role = chunk_token_role('continuous', self_attn_rule(rules_cpu, mod_q_ids[ind]))
                        state.cache_roles = cat((state.cache_roles, torch.full((proj_length,), mod_role, device = device, dtype = torch.long)))
                    state.curr_chunk_id = state.next_chunk_id
                    state.next_chunk_id += 1

                sampled_modality = unflatten_latent(final[ind:ind + 1, :modality_length, :state.dim_latent], mod, state.modality_shape)[0]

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

        with tqdm(total = len(states) * max_length, disable = not show_pbar) as pbar:
            while not all(state.phase == 'done' for state in states):
                ar_group = [state for state in states if state.phase in ('text', 'discrete')]

                if ar_group:
                    run_ar_group(ar_group)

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
        stop_at_layer: int | None = None,
        _only_last_logit: bool = False
    ) -> (
        Scalar |
        Float['b _ d'] |
        tuple[Any, ...]
    ):

        device = self.device
        text = text.to(device)

        if return_loss:
            text, labels = text[:, :-1], text[:, 1:]

        # embed text

        tokens = self.text_embed(self.mask_padding_tokens(text))

        # handle cache and tokens_seen (accept either bare Tensor or (cache, tokens_seen) tuple)

        raw_cache, tokens_seen = unpack_kv_cache(cache)

        # rotary

        seq_len = tokens.shape[1]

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

        if not return_loss:
            if return_embed:
                out = embed
            elif _only_last_logit:
                out = F.linear(embed[:, -1:], self.to_text_logits.weight[:self.num_text_tokens])
            else:
                out = self.to_text_logits(embed)
            return pack_optional(
                out,
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, None)
            )

        # project only the text vocabulary slice directly (avoids full vocab matmul + mask clone)
        logits = F.linear(embed, self.to_text_logits.weight[:self.num_text_tokens])

        loss = F.cross_entropy(
            logits.reshape(-1, self.num_text_tokens),
            labels.reshape(-1),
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
        prompt_seq_len, out = prompt.shape[1], prompt.clone()
        sample_num_times = max(0, seq_len - prompt_seq_len)

        curr_out = out
        cache = None

        for _ in tqdm(range(sample_num_times)):
            if cache_kv:
                logits, cache = self.forward_text(curr_out, return_loss = False, return_kv_cache = True, cache = cache, _only_last_logit = True)
            else:
                logits = self.forward_text(curr_out, return_loss = False, _only_last_logit = True)

            logits = logits[:, -1]
            sample = sample_text_token(logits, temperature, min_p)

            out = cat((out, sample), dim = -1)
            curr_out = sample if cache_kv else out

        return out[..., prompt_seq_len:]

    @typecheck
    def forward_modality(
        self,
        modalities: Float['b ...'],
        times: Scalar | Float['b'] | Float['b ...'] | None = None,
        modality_type: ModalityKey | None = None,
        encode_modality: bool = True,
        velocity_consistency_ema_model: Transfusion | EMA | None = None,
        velocity_consistency_delta_time = 1e-5,
        return_loss = True,
        return_loss_breakdown = False,
        return_hiddens = False,
        return_times = False,
        stop_at_layer: int | None = None,
        dual_timestep_ctx: DualTimestepContext | None = None,
        _cached_axial_pos_emb: Tensor | None = None,
        _cached_expert_route: ExpertRoute | None = None
    ) -> Scalar | Float['b ...'] | tuple[Any, ...]:
        if isinstance(velocity_consistency_ema_model, EMA):
            assert isinstance(velocity_consistency_ema_model.ema_model, Transfusion)
            velocity_consistency_ema_model = velocity_consistency_ema_model.ema_model

        requires_velocity_consistency = return_loss and exists(velocity_consistency_ema_model)

        modalities = modalities.to(self.device)
        orig_modalities = modalities

        if self.num_modalities > 1:
            assert exists(modality_type), '`modality_type` must be explicitly passed in on forward when training on greater than 1 modality'

        modality_id = self.resolve_continuous_modality_id(modality_type)

        mod = self.get_modality_info(modality_id)

        # maybe modality encode

        if encode_modality and exists(mod.encoder):
            cached_enc = dual_timestep_ctx.next_cached_encoded() if (exists(dual_timestep_ctx) and dual_timestep_ctx.is_teacher) else None
            if exists(cached_enc):
                modalities = cached_enc
            else:
                with torch.no_grad(), temp_eval(mod.encoder):
                    modalities = self._apply_batched_enc_dec(mod.encoder, modalities).detach()
                if is_student_dual(dual_timestep_ctx):
                    dual_timestep_ctx.store_encoded(modalities)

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

        batch, device = tokens.shape[0], tokens.device
        axial_shape = tuple(tokens.shape[2:]) if mod.channel_first_latent else tuple(tokens.shape[1:-1])
        num_raw_tokens = math.prod(axial_shape)

        # times (scalar per sample or per-token Float['b ...'], optionally dual-timestep Self-Flow)

        if not exists(times):
            times = sample_modality_times(mod.time_dist, (batch,), device)
        else:
            times = times.to(device)
            if times.ndim == 0:
                times = times.expand(batch)

        dual_ctx = dual_timestep_ctx
        token_times_flat = masked_align_flat = None
        is_per_token_times = is_tensor(times) and times.ndim >= 2

        if return_loss and requires_velocity_consistency:
            times = times * (1. - velocity_consistency_delta_time) # make sure times are max of 1. - small delta, for velocity consistency

        if return_loss and exists(dual_ctx):
            base_t = times if times.ndim == 1 else times.reshape(batch, -1).mean(dim = -1)
            nm = noise_modality(
                tokens, base_t, append_dims(base_t, tokens.ndim - 1), num_raw_tokens,
                modality_id, mod, dual_ctx, channel_first = mod.channel_first_latent, batched = True
            )
            noise, flow, noised_tokens, times, padded_times = nm.noise, nm.flow, nm.noised, nm.times, nm.t_scale
            if exists(nm.dual):
                token_times_flat = nm.dual.times.reshape(batch, num_raw_tokens)
                if exists(nm.dual.masked):
                    masked_align_flat = nm.dual.masked.reshape(batch, num_raw_tokens)
        else:
            if is_per_token_times:
                token_times_flat = times.reshape(batch, num_raw_tokens)
                padded_times = token_times_flat.reshape(batch, 1, *axial_shape) if mod.channel_first_latent else token_times_flat.reshape(batch, *axial_shape, 1)
            else:
                padded_times = append_dims(times, tokens.ndim - 1)

            if return_loss:
                noise = sample_modality_noise_like(mod.noise_dist, tokens, channel_first = mod.channel_first_latent, batched = True)
                noised_tokens = padded_times * tokens + (1. - padded_times) * noise
                flow = tokens - noise
            else:
                noised_tokens = tokens

        # keep noised latents for clean -> flow conversion

        noised_latent = noised_tokens

        # from latent to model tokens

        noised_tokens = mod.latent_to_model(noised_tokens.to(tokens.dtype))

        # axial positions

        if mod.add_pos_emb:
            assert exists(mod.num_dim), f'modality_num_dim must be set for modality {modality_type} if further injecting axial positional embedding'

            _, *axial_dims, _ = noised_tokens.shape

            assert len(axial_dims) == mod.num_dim, f'received modalities of ndim {len(axial_dims)} but expected {mod.num_dim}'

        # maybe transform

        noised_tokens, inverse_pack_axial_dims = pack_with_inverse(noised_tokens, 'b * d')

        # maybe add axial pos emb

        if mod.add_pos_emb:
            axial_pos_emb = _cached_axial_pos_emb if exists(_cached_axial_pos_emb) else mod.pos_emb_mlp(tensor(axial_dims, device = device), flatten = True)
            noised_tokens = noised_tokens + axial_pos_emb

        if is_student_dual(dual_ctx):
            is_active = dual_ctx.is_active(modality_id)
            align_mask = torch.full(noised_tokens.shape[:2], is_active, device = device, dtype = torch.bool)
            if exists(masked_align_flat) and masked_align_flat.shape != noised_tokens.shape[:2]:
                if is_active:
                    masked_align_flat = masked_align_flat.any(dim = -1, keepdim = True).expand_as(align_mask)
                else:
                    masked_align_flat = torch.zeros(noised_tokens.shape[:2], device = device, dtype = torch.bool)
            record_dual_masks(dual_ctx, align_mask, masked_align_flat)

        if exists(token_times_flat):
            if token_times_flat.shape == noised_tokens.shape[:2]:
                transformer_times = token_times_flat
            else:
                transformer_times = token_times_flat.mean(dim = -1)
        else:
            transformer_times = times

        # attention (single-expert route built directly on cpu)

        need_hiddens = return_hiddens or exists(stop_at_layer)
        if exists(_cached_expert_route):
            mod_expert_route = _cached_expert_route
        elif self.num_experts > 1:
            mod_expert_route = ExpertRoute.for_single(self._cont_id_to_expert_tuple[modality_id], batch, noised_tokens.shape[1])
        else:
            mod_expert_route = None

        mod_attn_id = self.attn_mod_key_to_id[self.continuous_id_to_key[modality_id]]
        mod_is_causal = self_attn_rule(self._effective_attn_rules_cpu(), mod_attn_id) == ATTN_CAUSAL

        transformer_out = self.transformer(
            noised_tokens,
            times = transformer_times,
            modality_only = True,
            causal_mask = mod_is_causal,
            return_hiddens = need_hiddens,
            stop_at_layer = stop_at_layer,
            expert_ids = mod_expert_route
        )

        embed, hiddens, _ = unpack_transformer_out(transformer_out, need_hiddens, False)

        if exists(stop_at_layer):
            return self.zero, hiddens

        embed = inverse_pack_axial_dims(embed)

        model_output = mod.model_to_latent(embed)

        pred_flow = clean_to_flow(model_output, noised_latent, padded_times, self.eps) if self.model_output_clean else model_output

        if not return_loss:
            return pack_optional(
                pred_flow,
                (return_hiddens, hiddens),
                (return_times, times)
            )

        # flow loss

        flow_loss = F.mse_loss(pred_flow, flow.to(pred_flow.dtype))

        # maybe velocity consistency loss

        velocity_loss = self.zero

        if requires_velocity_consistency:

            with torch.no_grad(), temp_eval(velocity_consistency_ema_model):
                delta_times = (times + velocity_consistency_delta_time).clamp(max = 1.)
                if is_per_token_times:
                    dt_flat = delta_times.reshape(batch, num_raw_tokens)
                    padded_delta_times = dt_flat.reshape(batch, 1, *axial_shape) if mod.channel_first_latent else dt_flat.reshape(batch, *axial_shape, 1)
                else:
                    padded_delta_times = append_dims(delta_times, tokens.ndim - 1)
                noised_with_delta = (padded_delta_times * tokens + (1. - padded_delta_times) * noise).to(tokens.dtype)

                flow_with_delta_time = velocity_consistency_ema_model.forward_modality(
                    modalities = noised_with_delta,
                    modality_type = modality_type,
                    times = delta_times,
                    encode_modality = False, # modality already encoded
                    return_loss = False
                )

            velocity_loss = F.mse_loss(pred_flow, flow_with_delta_time.to(pred_flow.dtype))

        # maybe recon loss

        recon_loss = self.zero

        if self.has_recon_loss:
            assert encode_modality

            recon = noised_latent + pred_flow * (1. - padded_times)

            if exists(mod.decoder):
                if exists(mod.normalizer):
                    recon = apply_latent_normalizer(
                        mod.normalizer,
                        recon,
                        mod.channel_first_latent,
                        batched = True,
                        denormalize = True
                    )

                with temp_eval(mod.decoder):
                    recon = self._apply_batched_enc_dec(mod.decoder, recon.to(tokens.dtype))
                recon_target = orig_modalities
            else:
                recon_target = tokens

            recon_loss = F.mse_loss(recon, recon_target.to(recon.dtype))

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
        return_unprocessed_modalities = False,
        velocity_guide_fn: Callable | None = None,
        known_modality: Float['b ...'] | None = None,
        known_mask: Bool['...'] | None = None
    ) -> Tensor:

        device = self.device

        if self.num_modalities > 1:
            assert exists(modality_type), '`modality_type` must be explicitly passed in on forward when training on greater than 1 modality'

        modality_id = self.resolve_continuous_modality_id(modality_type)
        mod_key = self.continuous_id_to_key[modality_id]
        mod = self.get_modality_info(modality_id)
        guide_fn, _ = prepare_velocity_guide_fn(velocity_guide_fn)

        modality_shape = default(fixed_modality_shape, mod.default_shape)

        assert exists(modality_shape)

        assert exists(known_modality) == exists(known_mask), 'both `known_modality` and `known_mask` must be provided together'
        inpaint = exists(known_modality)

        if inpaint:
            known = known_modality.to(device)
            if exists(mod.encoder):
                with temp_eval(mod.encoder):
                    known = self._apply_batched_enc_dec(mod.encoder, known)
            if exists(mod.normalizer):
                known = apply_latent_normalizer(mod.normalizer, known, mod.channel_first_latent, batched = True)
            batch_size = known.shape[0]
            modality_shape = tuple(known.shape[2:]) if mod.channel_first_latent else tuple(known.shape[1:-1])
            tok_mask = known_mask.to(device = device, dtype = torch.bool)
            if tok_mask.ndim == len(modality_shape):
                tok_mask = tok_mask.unsqueeze(0).expand(batch_size, *modality_shape)
            assert tuple(tok_mask.shape) == (batch_size, *modality_shape), \
                f'`known_mask` shape {tuple(tok_mask.shape)} must match {(batch_size, *modality_shape)}'
            lat_mask = tok_mask.unsqueeze(1) if mod.channel_first_latent else tok_mask.unsqueeze(-1)
            target_dtype = known.dtype
        else:
            target_dtype = self.zero.dtype

        batch_indices = tuple(range(batch_size))
        noise = sample_modality_noise(mod.noise_dist, (batch_size, *modality_shape, mod.dim_latent), device, dtype = target_dtype)

        if mod.channel_first_latent:
            noise = noise.movedim(-1, 1)

        init_state = torch.where(lat_mask, known, noise) if inpaint else noise

        # precompute axial pos emb and expert route outside the ode loop
        proj_axial = self._projected_modality_shape(init_state[0], mod)
        cached_pos_emb = mod.pos_emb_mlp(tensor(proj_axial, device = device), flatten = True) if (mod.add_pos_emb and exists(mod.pos_emb_mlp)) else None
        if self.num_experts > 1:
            cached_route = ExpertRoute.for_single(self._cont_id_to_expert_tuple[modality_id], batch_size, math.prod(proj_axial))
        else:
            cached_route = None

        def ode_step_fn(step_times, denoised):
            t_in = torch.where(tok_mask, 1., step_times) if inpaint else step_times.expand(batch_size)

            flow = self.forward_modality(
                denoised,
                times = t_in,
                modality_type = modality_type,
                encode_modality = False,
                return_loss = False,
                _cached_axial_pos_emb = cached_pos_emb,
                _cached_expert_route = cached_route
            )

            if inpaint:
                flow = flow.masked_fill(lat_mask, 0.)

            if exists(guide_fn):
                flow = guide_fn(denoised, flow, step_times, mod_key, batch_indices)
                if inpaint:
                    flow = flow.masked_fill(lat_mask, 0.)

            return flow

        final = self._integrate_ode(ode_step_fn, init_state, modality_steps)

        # add the sampled modality tokens

        sampled_modality = apply_latent_normalizer(
            mod.normalizer,
            final,
            mod.channel_first_latent,
            batched = True,
            denormalize = True
        )

        # decode

        if not return_unprocessed_modalities and exists(mod.decoder):
            with temp_eval(mod.decoder):
                sampled_modality = self._apply_batched_enc_dec(mod.decoder, sampled_modality)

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

        if encode_modality and exists(dmod.encoder):
            with torch.no_grad(), temp_eval(dmod.encoder):
                tokens = dmod.encoder(modalities.to(device)).detach()
            tokens = validate_discrete_tokens(tokens, dmod, has_batch_dim = True)
        else:
            # validate on cpu before device transfer when input starts on cpu
            tokens = validate_discrete_tokens(modalities, dmod, has_batch_dim = True).to(device)

        batch = tokens.shape[0]
        seq = tokens.reshape(batch, -1).long() + dmod.token_offset

        if return_loss:
            sod = torch.full((batch, 1), dmod.sod_id, device = device, dtype = torch.long)
            eod = torch.full((batch, 1), dmod.eod_id, device = device, dtype = torch.long)
            seq = cat((sod, seq, eod), dim = -1)
            seq, labels = seq[:, :-1], seq[:, 1:]

        # embed discrete tokens

        embed_tokens = self.text_embed(self.mask_padding_tokens(seq))

        # handle cache and tokens_seen (accept bare Tensor or (cache, tokens_seen) tuple)

        raw_cache, tokens_seen = unpack_kv_cache(cache)

        # rotary

        seq_len = embed_tokens.shape[1]
        pos = torch.arange(tokens_seen, tokens_seen + seq_len, device = device)
        rotary_emb = self.rotary_emb(pos)

        # attention

        need_hiddens = return_hiddens or exists(stop_at_layer)
        disc_expert_ids = self._token_id_to_expert[seq.clamp(0, self._token_id_to_expert.shape[0] - 1)] if self.num_experts > 1 else None

        transformer_out = self.transformer(
            embed_tokens,
            rotary_emb = rotary_emb,
            causal_mask = True,
            cache = raw_cache,
            decode_length = seq_len if exists(raw_cache) else None,
            return_kv_cache = return_kv_cache,
            return_hiddens = need_hiddens,
            stop_at_layer = stop_at_layer,
            expert_ids = disc_expert_ids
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
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index = self.ignore_index
        ) * dmod.loss_weight

        return pack_optional(
            loss,
            (return_hiddens, hiddens),
            (return_times, None)
        )

    def _append_noisy_rotary(self, base_rotary: Tensor, noisy_blocks, noisy_len: int) -> Tensor:
        noisy_rot = torch.zeros((base_rotary.shape[0], noisy_len), device = base_rotary.device, dtype = torch.long)
        for b, blocks in enumerate(noisy_blocks):
            for clean_off, z_off, ln, _ in blocks:
                noisy_rot[b, z_off : z_off + ln] = base_rotary[b, clean_off]
        return cat((base_rotary, noisy_rot), dim = 1)

    @typecheck
    def forward(
        self,
        modalities: (
            list[ModalitySample] |
            Int['b ...'] |
            Float['b ...']
        ),
        times: Float['b m'] | Float['b'] | Float['b ...'] | None = None,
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
        xm_candidates: int | None = None,
        stop_at_layer: int | None = None,
        already_lowered: bool = False,
        attn_rules: dict[tuple[ModalityKey, ModalityKey], AttnRuleValue] | Tensor | list | tuple | None = None,
        chunk_attn_mask: list[Tensor] | Tensor | None = None,
        return_learned_tokens: bool = False,
        prepend_sos: bool = False,
        dual_timestep_ctx: DualTimestepContext | None = None,
        _skip_text_logits: bool = False,
        _run_encoders: bool | None = None
    ) -> (
        Float['b ...'] |
        dict[ModalityKey, list[Tensor]] |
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
        return_loss &= not (return_embed or is_decoding)
        need_velocity_matching = return_loss and exists(velocity_consistency_ema_model)
        should_run_encoders = default(_run_encoders, not is_decoding)

        eff_xm_candidates = default(xm_candidates, self.xm_candidates)
        assert eff_xm_candidates >= 1, '`xm_candidates` must be at least 1'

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

            assert tensor_kind != 'learned', f'learned token block {modality_type!r} cannot be passed as a bare tensor; pass it in a sample list or via `forward_learned_tokens`'

            if tensor_kind == 'discrete':
                return self.forward_discrete(modalities, modality_type = modality_type, **shared_kwargs)

            if tensor_kind == 'text':
                return self.forward_text(modalities, **shared_kwargs)

            assert not (return_loss and eff_xm_candidates > 1), f'{XM_BLOCK_CAUSAL_ERR}, not single-modality `forward_modality`'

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
                stop_at_layer = stop_at_layer,
                dual_timestep_ctx = dual_timestep_ctx
            )

        # maybe prepare chunk-level attention plan & partition interspersed CLS tokens

        raw_modalities_for_ema = modalities
        raw_cache, tokens_seen = unpack_kv_cache(cache)
        chunk_plan: ChunkBatchPlan | None = None

        use_chunk_attn = (
            isinstance(modalities, list) and
            not already_lowered and
            not exists(raw_cache) and
            (
                self.has_custom_attn_rules or
                exists(attn_rules) or
                exists(chunk_attn_mask) or
                return_learned_tokens or
                prepend_sos or
                has_chunk_or_learned_items(self, modalities)
            )
        )

        if use_chunk_attn:
            add_sos_eos = return_loss or need_velocity_matching
            add_sos_only = (not add_sos_eos) and prepend_sos
            eff_rules_cpu = self._effective_attn_rules_cpu(attn_rules)

            chunk_plan, modalities = prepare_chunk_batch(
                self,
                modalities,
                rules_cpu = eff_rules_cpu,
                add_sos_eos = add_sos_eos,
                add_sos_only = add_sos_only,
                chunk_attn_mask = chunk_attn_mask,
                normalize_item_spec_fn = normalize_item_spec
            )

        # lower unified modality keys: remap external continuous keys -> internal slots 0..C-1
        # and encode / frame discrete modalities into shifted token spans

        if isinstance(modalities, list) and not already_lowered and (not use_chunk_attn or chunk_plan.has_any_c):
            modalities = lower_modalities(
                self,
                modalities,
                run_encoders = should_run_encoders,
                frame = not return_embed
            )

        batch = len(modalities)
        device = self.device
        prob_uncond = default(prob_uncond, self.prob_uncond)
        need_axial_pos_emb = any(self.add_pos_emb)
        has_any_c = (not use_chunk_attn) or chunk_plan.has_any_c
        use_compiled = self.modality_processing != 'naive' and isinstance(modalities, list) and has_any_c
        use_block_causal = default(block_causal, self.block_causal) and return_loss

        if return_loss and not return_only_pred_flows and eff_xm_candidates > 1:
            assert use_block_causal, XM_BLOCK_CAUSAL_ERR

        xm_k = eff_xm_candidates if (use_block_causal and not return_only_pred_flows) else 1

        prep = plan = None
        attn_mask = block_mask = attn_plan = None
        noisy_len = 0
        seq_len = 0
        bc_row_end = bc_block_id = None
        clean_is_any_modality = None
        naive_item_spans = naive_total_lens = None
        noisy_blocks = None
        get_pred_flows = defaultdict(list)

        if not has_any_c:
            # pure learned token block batch with no C tokens
            learned_dtype = self.learned_tokens[0].dtype if self.num_learned_token_modalities > 0 else self.zero.dtype
            tokens = torch.empty((batch, 0, self.dim), device = device, dtype = learned_dtype)
            times_cond = torch.empty((batch, 0), device = device, dtype = learned_dtype)
            is_any_modality = torch.empty((batch, 0), device = device, dtype = torch.bool)
            modality_positions = None
            excluded_spans = None
            orig_times = None
            clean_text_ids = None
        elif use_compiled:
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
                run_encoders = should_run_encoders,
                prob_uncond = prob_uncond,
                need_velocity_matching = need_velocity_matching,
                velocity_consistency_delta_time = velocity_consistency_delta_time,
                block_causal = use_block_causal,
                dual_ctx = dual_timestep_ctx,
                xm_candidates = xm_k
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
            clean_text_ids = prep.text_buf[:, :plan.seq_len]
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

            if isinstance(modalities, list):
                rand_mask = resolve_text_drop(dual_timestep_ctx, self.training, prob_uncond, (len(modalities),), device)
                if exists(rand_mask):
                    rand_mask_cpu = rand_mask.detach().cpu().tolist()
                    modalities = [
                        [null_text_tokens(item, self.null_text_id) for item in sample] if is_uncond else sample
                        for sample, is_uncond in zip(modalities, rand_mask_cpu)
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

            max_m_naive = max((len(m) for m in mod_types_per_sample), default = 0)
            if not exists(times):
                if max_m_naive == 0:
                    times = torch.empty((batch, 0), device = device, dtype = torch.float32)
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
            if times.ndim == 0:
                times = times.expand(batch, max(1, max_m_naive))
            elif times.ndim == 1:
                times = times.unsqueeze(-1)
            if max_m_naive > 0 and times.shape[-1] != max_m_naive:
                if times.shape[-1] > max_m_naive:
                    times = times[:, :max_m_naive].contiguous()
                else:
                    times = F.pad(times, (0, max_m_naive - times.shape[-1]), value = 0.)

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

            if should_run_encoders:
                for mod in self.get_all_modality_info():
                    if exists(mod.encoder):
                        with torch.no_grad(), temp_eval(mod.encoder):
                            modalities = apply_fn_modality_type(
                                mod.encoder,
                                modalities,
                                modality_type = mod.modality_type,
                                requires_batch_dim = self.modality_encoder_decoder_requires_batch_dim
                            )

                    if exists(mod.normalizer):
                        norm_fn = partial(
                            apply_latent_normalizer,
                            mod.normalizer,
                            channel_first = mod.channel_first_latent,
                            batched = True,
                            update = self.training and return_loss
                        )
                        modalities = apply_fn_modality_type(norm_fn, modalities, modality_type = mod.modality_type)

            # reference per-instance naive path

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
                noisy_blocks,
                naive_item_spans,
                naive_total_lens,
                naive_dual_meta,
                to_flows
            ) = process_modality_batch_naive(
                modalities,
                times,
                self,
                need_axial_pos_emb = need_axial_pos_emb,
                return_loss = return_loss,
                return_embed = return_embed,
                block_causal = use_block_causal,
                context_times = context_times,
                dual_ctx = dual_timestep_ctx,
                xm_candidates = xm_k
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

            clean_text_ids = text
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
                    times_per_token = einsum(is_modalities.to(clean_times.dtype), clean_times, 'b t m n, b m -> b t n')
                    times_cond = reduce(times_per_token, 'b t n -> b n', 'sum')

                if not use_block_causal and exists(naive_dual_meta):
                    scatter_naive_dual_meta(times_cond, naive_item_spans, naive_dual_meta, dual_timestep_ctx)

            if use_block_causal and exists(noisy_tokens) and noisy_tokens.shape[1] > 0:
                if need_axial_pos_emb and exists(noisy_pos_emb):
                    noisy_tokens = noisy_tokens + noisy_pos_emb

                noisy_len = noisy_tokens.shape[1]
                bc_row_end, bc_block_id, noisy_times_cond, noisy_is_valid, noisy_is_align, noisy_is_masked = build_block_causal_naive_meta(
                    seq_len, noisy_len, modality_positions, noisy_blocks, times,
                    naive_dual_meta = naive_dual_meta
                )

                tokens = cat((tokens, noisy_tokens), dim = 1)
                times_cond = cat((times_cond, noisy_times_cond), dim = 1)
                is_any_modality = cat((is_any_modality, noisy_is_valid), dim = 1)

                if is_student_dual(dual_timestep_ctx):
                    clean_false = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)
                    record_dual_masks(
                        dual_timestep_ctx,
                        cat((clean_false, default(noisy_is_align, noisy_is_valid)), dim = 1),
                        cat((clean_false, noisy_is_masked), dim = 1) if exists(noisy_is_masked) else None
                    )

        # take care of cache

        is_any_modality_when_decoding = None

        if exists(raw_cache):
            assert exists(decode_length), '`decode_length` must be passed in on forward for modality sampling. think of a cleaner way on some future date'
            assert exists(decoding_text_or_modality)

            if decoding_text_or_modality == 'text':
                decode_length = 1
            elif use_compiled and plan.last_modality_proj_length > 0:
                decode_length = plan.last_modality_proj_length

            is_any_modality_when_decoding = decoding_text_or_modality == 'modality'
            decode_expert_ids = None
            if self.num_experts > 1:
                if is_any_modality_when_decoding:
                    if use_compiled and plan.modality_positions and all(plan.modality_positions):
                        cont_ids = tensor([mp[-1][0] for mp in plan.modality_positions], device = device, dtype = torch.long)
                        decode_expert_ids = self._cont_id_to_expert[cont_ids].unsqueeze(-1).expand(-1, decode_length)
                    elif exists(modality_positions) and modality_positions.numel() > 0:
                        mp_cpu = modality_positions.detach().cpu().tolist()
                        last_cont = []
                        for row in mp_cpu:
                            valid_m = [mtype for mtype, _, ln in row if ln > 0]
                            last_cont.append(valid_m[-1] if valid_m else 0)
                        cont_ids = tensor(last_cont, device = device, dtype = torch.long)
                        decode_expert_ids = self._cont_id_to_expert[cont_ids].unsqueeze(-1).expand(-1, decode_length)
                elif exists(clean_text_ids) and clean_text_ids.shape[1] > 0:
                    last_ids = clean_text_ids[:, -decode_length:].clamp(0, self._token_id_to_expert.shape[0] - 1)
                    decode_expert_ids = self._token_id_to_expert[last_ids]
            modality_positions = None

        elif decoding_text_or_modality == 'modality':
            # first modality decode with no cache - the transformer's own fallback mask is
            # hardcoded to `num_modalities = 1` and would be all zeros for any modality type
            # beyond 0

            is_any_modality_when_decoding = is_any_modality

        # derive rotary positions & cached attention mask

        token_locs_all = None
        expert_ids = None
        max_p_len = 0
        clean_seq_len = (plan.seq_len if use_compiled else seq_len) if has_any_c else 0
        curr_noisy_len = (plan.noisy_len if use_compiled else noisy_len) if has_any_c else 0

        if exists(raw_cache):
            expert_ids = decode_expert_ids
            if is_any_modality_when_decoding:
                # all tokens in a modality instance share the exact same rotary position

                rotary_positions = torch.full((decode_length,), tokens_seen, device = device, dtype = torch.long)
                next_tokens_seen = tokens_seen + 1
            else:
                rotary_positions = torch.arange(tokens_seen, tokens_seen + decode_length, device = device)
                next_tokens_seen = tokens_seen + decode_length

            rotary_emb = self._rotary_emb_for(rotary_positions)
        elif use_chunk_attn:
            if not has_any_c:
                base_rotary_positions = torch.empty((batch, 0), device = device, dtype = torch.long)
                next_tokens_seen = tokens_seen
                c_user_spans = [[] for _ in range(batch)]
                c_total_lens = [0] * batch
                z_blocks = None
            elif use_compiled:
                base_rotary_positions = plan.rotary_positions
                next_tokens_seen = plan.max_rotary_pos_plus_one + tokens_seen
                c_user_spans = plan.sample_item_spans
                c_total_lens = plan.sample_total_lens
                z_blocks = plan.bc_noisy_blocks if (plan.block_causal and plan.noisy_len > 0) else None
            else:
                base_rotary_positions = derive_rotary_positions_from_modality_positions(seq_len, modality_positions)
                next_tokens_seen = ((base_rotary_positions[..., -1].max() + 1).item() if seq_len > 0 else 0) + tokens_seen

                if use_block_causal and noisy_len > 0:
                    base_rotary_positions = self._append_noisy_rotary(base_rotary_positions, noisy_blocks, noisy_len)

                c_user_spans = [s[1:-1] for s in naive_item_spans] if chunk_plan.add_sos_eos else naive_item_spans
                c_total_lens = naive_total_lens
                z_blocks = noisy_blocks if (use_block_causal and noisy_len > 0) else None

            stream = build_chunk_stream_and_meta(
                self, chunk_plan, tokens, times_cond, is_any_modality, base_rotary_positions,
                c_user_spans, c_total_lens, z_blocks,
                clean_seq_len = clean_seq_len, noisy_len = curr_noisy_len,
                clean_text_ids = clean_text_ids, device = device,
                base_rotary_cpu = plan._rotary_positions_cpu if (has_any_c and use_compiled) else None,
                rules_cpu = eff_rules_cpu
            )
            tokens, times_cond, is_any_modality = stream.tokens, stream.times_cond, stream.is_any_modality
            token_locs_all, max_p_len = stream.token_locs, stream.max_p_len
            expert_ids = build_expert_route(stream.tok_expert_id, self.num_experts, ids_cpu = stream.tok_expert_id_cpu, device = device)

            if max_p_len > 0:
                pad_dual_masks(dual_timestep_ctx, max_p_len)

            if chunk_plan.has_c_learned:
                next_tokens_seen = stream.max_c_rot_end + tokens_seen

            use_compiled_default_attn = (
                use_compiled and
                not self.has_non_default_attn_rules and
                not exists(attn_rules) and
                not exists(chunk_attn_mask) and
                max_p_len == 0 and
                not chunk_plan.has_c_learned and
                not any(exists(m.spec) and not m.spec.is_empty() for metas in chunk_plan.chunk_metas for m in metas)
            )

            if use_compiled_default_attn:
                rotary_emb = plan.get_rotary_emb(self.rotary_emb, tokens_seen)
                compiled_kw = self._compiled_attn_kwargs(plan, tokens, excluded_spans, prep.excluded_key)
                attn_plan, block_mask, attn_mask = compiled_kw.get('attn_plan'), compiled_kw.get('block_mask'), compiled_kw.get('attn_mask')
            else:
                rotary_emb = self._rotary_emb_for(stream.rotary_positions + tokens_seen)
                chunk_kw = self._chunk_attn_kwargs(tokens, stream.tok_chunk_id, stream.tok_role, stream.chunk_attn, allow_flex = True)
                attn_plan, block_mask, attn_mask = chunk_kw.get('attn_plan'), chunk_kw.get('block_mask'), chunk_kw.get('attn_mask')

            modality_positions = excluded_spans = None
        elif use_compiled:
            rotary_emb = plan.get_rotary_emb(self.rotary_emb, tokens_seen)
            next_tokens_seen = plan.max_rotary_pos_plus_one + tokens_seen
            compiled_kw = self._compiled_attn_kwargs(plan, tokens, excluded_spans, prep.excluded_key)
            attn_plan, block_mask, attn_mask = compiled_kw.get('attn_plan'), compiled_kw.get('block_mask'), compiled_kw.get('attn_mask')
            if exists(attn_plan):
                modality_positions = excluded_spans = None
        else:
            rotary_positions = derive_rotary_positions_from_modality_positions(seq_len, modality_positions) + tokens_seen
            next_tokens_seen = ((rotary_positions[..., -1].max() + 1).item() if (return_kv_cache and seq_len > 0 and batch > 0) else tokens_seen)

            if use_block_causal and noisy_len > 0:
                rotary_positions = self._append_noisy_rotary(rotary_positions, noisy_blocks, noisy_len)
                total_len = seq_len + noisy_len

                if self.transformer.uses_custom_attn_plan(tokens):
                    is_ex = excluded_spans_to_mask(excluded_spans, seq_len, noisy_len)
                    attn_plan = TransfusionAttnPlan.from_block_causal(bc_row_end, bc_block_id, is_excluded = is_ex)
                elif self.transformer.uses_flex_attn(tokens):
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

            rotary_emb = self._rotary_emb_for(rotary_positions)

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
            attn_plan = attn_plan,
            modality_positions = modality_positions,
            excluded_spans = None if use_compiled else excluded_spans,
            is_any_modality = is_any_modality,
            cache = raw_cache,
            decode_length = decode_length,
            return_hiddens = need_hiddens,
            return_kv_cache = return_kv_cache,
            stop_at_layer = stop_at_layer,
            expert_ids = expert_ids
        )

        embed, hiddens, raw_kv = unpack_transformer_out(transformer_out, need_hiddens, return_kv_cache)

        if return_kv_cache and use_chunk_attn and max_p_len > 0:
            raw_kv = raw_kv[..., :clean_seq_len, :]

        kv_cache = (raw_kv, next_tokens_seen) if return_kv_cache else None

        if exists(stop_at_layer):
            return self.zero, hiddens

        learned_token_embeds = None
        if return_learned_tokens:
            learned_token_embeds = extract_learned_tokens(self, embed, token_locs_all) if exists(token_locs_all) else {}

        if _skip_text_logits:
            return learned_token_embeds

        # early return for embedding for decoding modality

        if return_embed:
            if use_compiled:
                get_pred_flows = plan.pred_flow_closures(prep, self)
            embed_out = embed[:, :clean_seq_len] if (use_chunk_attn and max_p_len > 0) else embed
            return pack_optional(
                (embed_out, get_pred_flows),
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, times),
                (return_learned_tokens, learned_token_embeds)
            )

        # early return for text logits without loss

        if not return_loss:
            embed_out = embed[:, :clean_seq_len] if (use_chunk_attn and max_p_len > 0) else embed
            return pack_optional(
                self.to_text_logits(embed_out),
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, times),
                (return_learned_tokens, learned_token_embeds)
            )

        # compute text and flow losses

        has_noisy_stream = (plan.block_causal and plan.noisy_len > 0) if use_compiled else (use_block_causal and noisy_len > 0)
        clean_embed = embed[:, :clean_seq_len] if (has_noisy_stream or max_p_len > 0) else embed
        noisy_embed = embed[:, clean_seq_len : clean_seq_len + curr_noisy_len] if has_noisy_stream else clean_embed

        if use_compiled:
            need_pred_flows = return_only_pred_flows or need_velocity_matching

            flow_losses, pred_flows, recon_losses, weight_specs = plan.flow_losses(
                noisy_embed,
                prep,
                self,
                need_pred_flows = need_pred_flows,
                has_recon_loss = self.has_recon_loss,
                compute_losses = not return_only_pred_flows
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
            # flow loss

            pred_flows = []
            recon_losses = []

            for modality_id in range(self.num_modalities):
                mod = self.get_modality_info(modality_id)
                mod_to_flows = to_flows[modality_id] if exists(to_flows) else ()

                modality_pred_flows = []
                modality_recon_losses = []

                for ind, (get_pred_flow, get_recon_loss) in enumerate(zip(get_pred_flows[modality_id], get_recon_losses[modality_id])):
                    pred_flow = add_temp_batch_dim(mod.model_to_latent)(get_pred_flow(noisy_embed))
                    if mod_to_flows:
                        pred_flow = mod_to_flows[ind](pred_flow)

                    modality_pred_flows.append(pred_flow)

                    if self.has_recon_loss and not return_only_pred_flows:
                        modality_recon_losses.append(get_recon_loss(pred_flow))

                pred_flows.append(modality_pred_flows)
                recon_losses.append(modality_recon_losses)

            # early return for velocity consistency ema model

            if return_only_pred_flows:
                return pred_flows

            text_logits = self.to_text_logits(clean_embed)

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

                if xm_k > 1:
                    flow_loss, win_pred_flows, win_recon_losses = select_xm_naive_winners(
                        pred_flow, modality_flows, flow_weights[modality_id],
                        recon_losses[modality_id] if self.has_recon_loss else None,
                        xm_k = xm_k,
                        total_tokens = total_tokens,
                        channel_first = mod.channel_first_latent
                    )
                    pred_flows[modality_id] = win_pred_flows
                    if self.has_recon_loss:
                        recon_losses[modality_id] = win_recon_losses

                    modality_weight_vectors[modality_id] = flow_weight_vector(flow_weights[modality_id], win_pred_flows, mod.channel_first_latent)
                    flow_losses.append(flow_loss)
                    continue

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

        if need_velocity_matching and any(pred_flows):

            with torch.no_grad(), temp_eval(velocity_consistency_ema_model):
                ema_pred_flows = velocity_consistency_ema_model(
                    raw_modalities_for_ema if use_chunk_attn else velocity_modalities,
                    times = (times + velocity_consistency_delta_time).clamp(max = 1.),
                    return_only_pred_flows = True,
                    block_causal = use_block_causal,
                    xm_candidates = 1,
                    already_lowered = not use_chunk_attn,
                    attn_rules = attn_rules,
                    chunk_attn_mask = chunk_attn_mask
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
            (return_times, times),
            (return_learned_tokens, learned_token_embeds)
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
        modalities: bool | Literal['all'] | ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | None = None,
        use_dual_timestep: bool = True,
        dual_timestep_mask_ratio: float | dict[ModalityKey, float] = 0.25,
        dual_timestep_prob: float = 1.0,
        align_masked_only: bool = False,
        use_asymmetric_dropout: bool = False,
        student_dropout_rate = 0.1,
        teacher_dropout_rate = 0.,
        ema_kwargs: dict = dict()
    ):
        super().__init__()
        assert not use_asymmetric_dropout or student_dropout_rate > teacher_dropout_rate, 'student must have greater dropout rate than teacher to ensure teacher has a better view'
        assert 0. <= dual_timestep_prob <= 1., '`dual_timestep_prob` must be in [0, 1]'

        default_mask_ratio, mask_ratios, active_modality_ids = resolve_dual_timestep_config(
            net.resolve_continuous_modality_id, is_modality_key, modalities, dual_timestep_mask_ratio
        )

        self.student = net

        ema_kwargs = dict(
            beta = ema_beta,
            update_every = 1,
            include_online_model = False
        ) | ema_kwargs

        self.teacher = net.create_ema(**ema_kwargs)

        self.rep_loss_weight = rep_loss_weight
        self.has_ssl_loss = rep_loss_weight > 0

        self.active_modality_ids = active_modality_ids
        self.use_dual_timestep = use_dual_timestep
        self.dual_timestep_mask_ratio = default_mask_ratio
        self.dual_timestep_mask_ratios = mask_ratios
        self.dual_timestep_prob = dual_timestep_prob
        self.align_masked_only = align_masked_only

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

        assert -depth <= student_layer < depth, f'student_layer {student_layer} out of range for model depth {depth}'
        assert -depth <= teacher_layer < depth, f'teacher_layer {teacher_layer} out of range for model depth {depth}'

        self.student_layer = student_layer
        self.teacher_layer = teacher_layer
        self.loss_fn = loss_fn

        # prediction head logic (place on student's current device & dtype)

        dim = net.dim

        self.student_predict_head = nn.Sequential(
            RMSNorm(dim),
            FeedForward(dim)
        ).to(device = net.device, dtype = net.zero.dtype)

        self.register_buffer('zero', tensor(0., device = net.device, dtype = net.zero.dtype), persistent = False)

    def parameters(self, recurse: bool = True):
        if not recurse:
            return iter(())
        return chain(
            self.student.parameters(recurse = True),
            self.student_predict_head.parameters(recurse = True)
        )

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        if not recurse:
            return iter(())
        seen: set[int] = set()
        for sub_name, sub_mod in (('student', self.student), ('student_predict_head', self.student_predict_head)):
            sub_prefix = f'{prefix}.{sub_name}' if prefix else sub_name
            for name, param in sub_mod.named_parameters(prefix = sub_prefix, recurse = True, remove_duplicate = remove_duplicate):
                if not remove_duplicate or id(param) not in seen:
                    seen.add(id(param))
                    yield name, param

    def update_teacher(self):
        self.teacher.update()

    def _sync_teacher_normalizers(self):
        for s_norm, t_norm in zip(self.student.modality_normalizers, self.teacher.ema_model.modality_normalizers):
            if not (exists(s_norm) and exists(t_norm)):
                continue

            for name, s_buf in s_norm.named_buffers():
                t_buf = getattr(t_norm, name)
                if t_buf.shape != s_buf.shape:
                    setattr(t_norm, name, s_buf.detach().clone().to(device = t_buf.device, dtype = t_buf.dtype))
                else:
                    t_buf.copy_(s_buf)

    def forward(
        self,
        *args,
        **kwargs
    ):
        dual_ctx = DualTimestepContext(
            mask_ratio = self.dual_timestep_mask_ratio,
            dual_prob = self.dual_timestep_prob,
            active_modality_ids = self.active_modality_ids,
            mask_ratios = self.dual_timestep_mask_ratios
        ) if self.use_dual_timestep else None

        # student pass with dual-timestep per-token masking and optional asymmetric dropout

        clean_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in (
                'return_loss', 'return_hiddens', 'return_times', 'stop_at_layer', 'dual_timestep_ctx',
                'return_breakdown', 'return_loss_breakdown', 'return_learned_tokens',
                'return_only_pred_flows', 'return_embed', 'return_kv_cache'
            )
        }

        student_kwargs = dict(
            return_loss = True,
            return_hiddens = True,
            return_times = True,
            **clean_kwargs
        )
        if exists(dual_ctx):
            student_kwargs['dual_timestep_ctx'] = dual_ctx

        if self.use_asymmetric_dropout:
            with temp_dropout(self.student, self.student_dropout_rate):
                student_out = self.student(*args, **student_kwargs)
        else:
            student_out = self.student(*args, **student_kwargs)

        student_loss, student_hiddens, student_times = student_out

        if not self.has_ssl_loss:
            return student_loss, (student_loss, self.zero)

        align_mask = dual_ctx.select_align_mask(self.align_masked_only) if exists(dual_ctx) else None

        if exists(dual_ctx):
            if not exists(align_mask):
                return student_loss, (student_loss, self.zero)
            # avoid host sync when default cosine loss safely handles an empty mask
            if self.loss_fn is not default_rep_loss_fn or self.dual_timestep_prob < 1.0 or self.align_masked_only:
                if not align_mask.any():
                    return student_loss, (student_loss, self.zero)

        # extract student representation at layer l

        student_rep = student_hiddens[self.student_layer]

        # teacher pass on strictly cleaner uniform timestep (reusing exact student noise) - stops at teacher_layer

        self._sync_teacher_normalizers()

        teacher_clean_kwargs = {
            k: v for k, v in clean_kwargs.items()
            if k != 'velocity_consistency_ema_model'
        }
        teacher_kwargs = dict(
            return_loss = True,
            return_hiddens = True,
            stop_at_layer = self.teacher_layer,
            **teacher_clean_kwargs
        )

        if exists(dual_ctx):
            teacher_kwargs['dual_timestep_ctx'] = dual_ctx.switch_to_teacher()
        elif exists(student_times):
            teacher_kwargs['times'] = student_times

        with torch.no_grad(), temp_eval(self.teacher.ema_model):
            if self.use_asymmetric_dropout:
                with temp_dropout(self.teacher.ema_model, self.teacher_dropout_rate, enable_if_positive = True):
                    _, *_, teacher_hiddens = self.teacher.ema_model(*args, **teacher_kwargs)
            else:
                _, *_, teacher_hiddens = self.teacher.ema_model(*args, **teacher_kwargs)
            teacher_rep = teacher_hiddens[-1]

        # predict teacher representation

        student_pred = self.student_predict_head(student_rep)

        if exists(align_mask):
            if self.loss_fn is default_rep_loss_fn:
                cos_sim = F.cosine_similarity(student_pred, teacher_rep, dim = -1)
                mask_float = align_mask.to(cos_sim.dtype)
                self_flow_loss = ((1. - cos_sim) * mask_float).sum() / mask_float.sum().clamp_min(1.)
            else:
                self_flow_loss = self.loss_fn(student_pred[align_mask], teacher_rep[align_mask])
        else:
            self_flow_loss = self.loss_fn(student_pred, teacher_rep)

        # losses

        total_loss = student_loss + self_flow_loss * self.rep_loss_weight

        return total_loss, (student_loss, self_flow_loss)
