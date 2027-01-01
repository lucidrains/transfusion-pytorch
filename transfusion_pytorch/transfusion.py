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
from contextlib import contextmanager, nullcontext

from itertools import chain
from functools import partial, lru_cache
from dataclasses import dataclass, field, replace
from pathlib import Path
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
    tree_map_tensor_to_device,
    temp_eval,
    reverse_cumsum,
    pad_left_at_dim,
    pad_right_at_dim,
    pad_right_at_dim_to,
    pad_sequence,
    batched_index_select,
)
from torch_einops_utils.shape import shape, exists, divisible_by

from .welford_normalizer import (
    WelfordNormalizer,
    apply_latent_normalizer,
)

from .nim import get_nim_fast_ops, tensor_buffer
from .slot_adanorm import (
    SlotTimeCond,
    ResolvedSlotCond,
    resolve_slot_time_cond,
    split_slot_cond_for_experts,
    build_chunked_slot_time_cond,
    use_compact_time_cond_enabled,
    slot_adanorm_pre,
    slot_adanorm_post
)
from .mps_fused_ops import (
    can_use_mps_qk_rope,
    mps_qk_rmsnorm_rope,
    mps_rope_qk,
    can_use_mps_attn_res,
    mps_attention_residual,
    can_use_mps_swiglu,
    mps_swiglu
)
from .triton_fused_ops import (
    can_use_triton_qk_rope,
    triton_qk_rmsnorm_rope,
    triton_rope_qk,
    can_use_triton_attn_res,
    triton_attention_residual,
    can_use_triton_swiglu,
    triton_swiglu
)

from .attn_rules import (
    ATTN_NONE,
    ATTN_CAUSAL,
    ROLE_PAD,
    ROLE_CAUSAL,
    ROLE_PREFIX_FRAME,
    ROLE_SUFFIX_FRAME,
    AttnRuleValue,
    ModalitySelector,
    Chunk,
    ChunkMeta,
    ChunkBatchPlan,
    is_key as is_modality_key,
    build_chunk_meta,
    build_modality_attn_rules,
    apply_attn_rules_override,
    build_sample_chunk_attn,
    chunk_to_spec,
    self_attn_rule,
    chunk_token_role,
    NoPosMode,
    parse_attend_without_pos,
    chunk_no_pos_flags,
    chunk_needs_no_pos_k,
    validate_learned_pos_width,
    validate_non_learned_chunk_spec,
    sort_p_chunks_by_pos,
    chunk_pos_width,
    learned_rotary_span,
    resolve_p_stream_rotary,
    normalize_chunk_attn_masks,
    chunk_attn_mask_mod,
    build_chunk_dense_attn_mask,
    build_chunk_gathered_attn_mask,
    build_chunk_gathered_key_attn_mask,
    prepare_chunk_batch,
    build_chunk_stream_and_meta,
    extract_learned_tokens,
    parse_learned_item,
    resolve_learned_loss_weight,
    unwrap_chunk_item,
    has_chunk_or_learned_items,
    is_learned_attended_by_rules,
    compute_learned_attended,
    prefix_frame_len,
    scan_preframed_items
)

from .triton_transfusion_attention import (
    HAS_TRITON,
    MASK_NONE,
    MASK_CAUSAL,
    MASK_CHUNK,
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

from .intermediates import (
    LayerIntermediates,
    NoisySpan
)

from .self_flow import (
    DualTimestepContext,
    is_student_dual,
    pad_dual_masks,
    record_dual_masks,
    record_all_token_align,
    replay_or_run,
    resolve_dual_timestep_config,
    resolve_text_drop,
    scatter_naive_dual_meta
)

from .modality_sample import (
    ModalitySample,
    ModalityBatch,
    ModalityItem,
    TEXT_KEY,
    unbind_batch_loss_weight,
    validate_token_range
)
from .codecs import FieldCodec, SampleSchema
from .sampling import (
    _StepControl,
    _has_inline_generate,
    apply_free_sample_options,
    build_step_control_masks,
    encode_raw_batch_for_forward,
    infer_codec_key,
    infer_output_modality,
    normalize_prompt_items,
    resolve_active_schema,
    resolve_open_discrete_prompts,
    run_sampling_program,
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
    ModalitySample as ModalitySampleInput,
    BatchedModalitySample,
    GetPredFlows,
    parse_modality_item,
    validate_modality,
    normalize_item_spec,
    weight_is_zero,
    is_withheld,
    align_times_shape,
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
    resolve_omitted_last_clean_coords,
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
SamplePrompt = Any
_CODEC_UNSET = object()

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

def unpack_transformer_out(out, need_hiddens: bool, return_kv_cache: bool, return_intermediates: bool = False):
    if not need_hiddens and not return_kv_cache and not return_intermediates:
        return out, None, None, None
    embed, *rest = out
    hiddens = rest.pop(0) if need_hiddens else None
    kv = rest.pop(0) if return_kv_cache else None
    intermediates = rest.pop(0) if return_intermediates else None
    return embed, hiddens, kv, intermediates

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
    modality_sample: ModalitySampleInput
) -> ModalitySampleInput:
    """ within a modality sample, any two tensors of type int / long will be concatted together if next to each other, so all text is followed by a modality, and all modality followed by text """

    if isinstance(modality_sample, ModalitySample):
        return modality_sample.concat_contiguous_text()

    if any(isinstance(m, Chunk) for m in modality_sample):
        return list(modality_sample)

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

def append_text_token(sample: list, token: Tensor) -> Tensor:
    if sample and is_int_tensor(sample[-1]):
        seq = cat((sample[-1], token), dim = -1)
        sample[-1] = seq
        return seq
    sample.append(token)
    return token

def extract_generated(
    sample: ModalitySampleInput,
    num_prompt_parts: int,
    prompt_last_text_len: int
) -> list:
    out: list = []
    if num_prompt_parts > 0 and is_tensor(sample[num_prompt_parts - 1]):
        tail = sample[num_prompt_parts - 1][prompt_last_text_len:]
        if tail.numel() > 0:
            out.append(tail)
    out.extend(sample[num_prompt_parts:])
    return out

def slice_sample_output(
    sample: ModalitySampleInput,
    num_prompt_parts: int,
    prompt_last_text_len: int,
    *,
    return_without_prompt: bool,
    return_only_generated: bool
) -> list:
    assert not (return_without_prompt and return_only_generated), (
        '`return_without_prompt=True` (modalities only, drops text) and `return_only_generated=True` '
        '(all generated items including text) are mutually exclusive; pass at most one of them'
    )
    if return_without_prompt:
        return [part for part in sample[num_prompt_parts:] if not is_tensor(part)]
    if return_only_generated:
        return extract_generated(sample, num_prompt_parts, prompt_last_text_len)
    return list(sample)

def validate_sampling_args(
    commit_context_time: float,
    max_modalities: int | None,
    max_text_tokens: int | None,
    *,
    return_without_prompt: bool = False,
    return_only_generated: bool = False
):
    assert 0. <= commit_context_time <= 1., '`commit_context_time` must be in [0., 1.]'
    assert not exists(max_modalities) or max_modalities >= 1, '`max_modalities` must be >= 1'
    assert not exists(max_text_tokens) or max_text_tokens >= 1, '`max_text_tokens` must be >= 1'
    assert not (return_without_prompt and return_only_generated), (
        '`return_without_prompt=True` (modalities only, drops text) and `return_only_generated=True` '
        '(all generated items including text) are mutually exclusive; pass at most one of them'
    )

def build_uncond_history(
    sample: ModalitySampleInput,
    uncond_sample: ModalitySampleInput | None,
    num_prompt_parts: int,
    prompt_last_text_len: int,
    null_text_id: int
) -> list:
    if not exists(uncond_sample):
        return [null_text_tokens(item, null_text_id) for item in sample]

    gen_parts = [null_text_tokens(item, null_text_id) for item in extract_generated(sample, num_prompt_parts, prompt_last_text_len)]
    return concat_contiguous_text([*uncond_sample, *gen_parts])

def to_named_modality_items(
    samples: ModalitySampleInput | list[ModalitySampleInput]
) -> ModalitySampleInput | list[ModalitySampleInput]:
    # swap modality tuple items with their named equivalents, so a sample can be read directly
    # by attribute, e.g. `samples[0][2].tensor`

    if isinstance(samples, list) and samples and isinstance(samples[0], (list, ModalitySample)):
        return [to_named_modality_items(sample) for sample in samples]

    out = list(samples)
    for i, sample in enumerate(out):
        if isinstance(sample, tuple) and len(sample) >= 2:
            named_item = to_named_modality_item(sample)

            if exists(named_item):
                out[i] = named_item

    return samples._spawn(out, preserve_prompt_meta = True) if isinstance(samples, ModalitySample) else out

def print_modality_sample(
    modality_sample: ModalitySampleInput | ModalityBatch
):
    if isinstance(modality_sample, (ModalitySample, ModalityBatch)):
        logger.info(repr(modality_sample))
        return

    output = []

    for sample in modality_sample:
        if isinstance(sample, Chunk):
            sample = sample.item

        if isinstance(sample, str):
            output.append((f'tokens:{sample}', None))
        elif isinstance(sample, ModalityItem):
            output.append((f'modality:{sample.modality_type}', sample.shape))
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
        if isinstance(el, ModalitySample):
            out.append(el)
        elif isinstance(el, list):
            out.append(list(el))
        elif is_tensor(el) or isinstance(el, (ModalityItem, Chunk, str)):
            out.append([el])
        elif isinstance(el, tuple) and len(el) >= 1 and (
            is_modality_key(el[0]) or (len(el) == 2 and is_tensor(el[0]) and (not is_tensor(el[1]) or el[1].dtype == torch.bool))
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
) -> tuple[Tensor, list[Tensor], list[Tensor] | None, list[int]]:
    # per-block winner-takes-all selection over the K noise candidates (naive processing path)

    num_blocks = len(pred_flow) // xm_k
    flat_pattern = 'd ... -> d (...)' if channel_first else '... d -> (...) d'

    best_block_losses, win_pred_flows, win_cands = [], [], []
    win_recon_losses = [] if exists(recon_losses) else None

    for blk_i in range(num_blocks):
        base_idx = blk_i * xm_k
        w_vec = flow_weight_vector([weights[blk_i]], [target_flows[base_idx]], channel_first)

        cand_losses = [
            (rearrange((pf - tf.to(pf.dtype)) ** 2, flat_pattern) * w_vec).sum()
            for pf, tf in zip(pred_flow[base_idx : base_idx + xm_k], target_flows[base_idx : base_idx + xm_k])
        ]

        best_val, best_c = stack(cand_losses).min(dim = 0)
        cand_idx = int(best_c.item())
        win_idx = base_idx + cand_idx

        best_block_losses.append(best_val)
        win_pred_flows.append(pred_flow[win_idx])
        win_cands.append(cand_idx)
        if exists(win_recon_losses):
            win_recon_losses.append(recon_losses[win_idx])

    flow_loss = stack(best_block_losses).sum() / total_tokens
    return flow_loss, win_pred_flows, win_recon_losses, win_cands

def resolve_chunk_loss_weight(outer: Chunk | None, inner_lw):
    return outer.loss_weight if (exists(outer) and exists(outer.loss_weight)) else inner_lw

def safe_mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    return pred.sum() * 0. if pred.numel() == 0 else F.mse_loss(pred, target.to(pred.dtype))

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

@lru_cache(maxsize = 32)
def softcap_score_mod(softcap: int | float):
    # int constants avoid PyTorch 2.16+ flex_attention(dynamic = True) SymFloat rejection
    cap = int(softcap) if float(softcap).is_integer() else float(softcap)
    def inner(score, b, h, q_idx, kv_idx):
        return torch.tanh(score / cap) * cap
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
    modalities: ModalitySampleInput | list[ModalitySampleInput],
    modality_type: ModalityKey = 0,
    return_untransformed = False,
    requires_batch_dim = True,
    standardize_bare_float = True
) -> ModalitySampleInput | list[ModalitySampleInput]:

    outer_sample = modalities if isinstance(modalities, ModalitySample) else None
    inner_samples = None
    if exists(outer_sample):
        raw_modalities: Any = list(outer_sample)
    elif isinstance(modalities, list) and any(isinstance(m, ModalitySample) for m in modalities):
        inner_samples = [m if isinstance(m, ModalitySample) else None for m in modalities]
        raw_modalities = [list(m) if isinstance(m, ModalitySample) else m for m in modalities]
    else:
        raw_modalities = modalities

    modalities, tree_spec = tree_flatten(raw_modalities, is_leaf = lambda el: isinstance(el, (tuple, Chunk)))

    chunk_wrappers = [m if isinstance(m, Chunk) else None for m in modalities]
    modalities = [m.item if isinstance(m, Chunk) else m for m in modalities]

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

    # replace transformed modalities, restore any Chunk wrappers, and untree flatten

    out = inverse_filter(out)
    out = [replace(cw, item = el) if exists(cw) else el for cw, el in zip(chunk_wrappers, out)]

    restored = tree_unflatten(out, tree_spec)
    if exists(outer_sample):
        return outer_sample._spawn(restored, preserve_prompt_meta = True)
    if exists(inner_samples):
        return [
            orig._spawn(el, preserve_prompt_meta = True) if exists(orig) else el
            for orig, el in zip(inner_samples, restored)
        ]
    return restored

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
        mod_type, shape = force_modality_at_start
        return mod_type, cast_tuple(shape) if exists(shape) else None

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
    channel_first: bool | None = None
    add_pos_emb: bool = False
    pos_emb_norm: bool = True
    pos_emb_init_scale: float | None = None
    pre_post_enc_dec: tuple[Module, Module] | None = None
    normalize_latent: bool | WelfordNormalizer = False
    time_dist: Distribution | Callable | None = None
    noise_dist: Distribution | Callable | None = None

    # learned token block (default: non-attended information sponge with pos_width = 0, i.e. no sequence width)
    init_std: float = 0.02
    head: Module | None = None
    pos_width: int | None = None
    attend_without_pos: bool | NoPosMode = False

    # attention policy (compiles into Transfusion's modality attention rules)
    attend_to: ModalitySelector | None = None
    ignore: ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | None = None
    attended_by: ModalitySelector | None = None
    self_attn: AttnRuleValue | None = None
    cross_attn: Literal['causal', 'full'] = 'causal'

    # mixture-of-transformers expert routing (`None`/`False` shares default trunk, `True` creates dedicated expert, shared key shares an expert)
    expert: bool | ModalityKey | None = None

    # data codec (representation transforms & file I/O)
    codec: FieldCodec | None = None

    def __post_init__(self):
        if exists(self.codec):
            assert isinstance(self.codec, FieldCodec), f'`codec` must be a FieldCodec, received {type(self.codec).__name__}'
            if not exists(self.encoder):
                codec = self.codec
                assert codec.kind != 'text', "Modality cannot use a 'text' codec; pass `text_codec = ...` on Transfusion or set `kind = 'discrete'`"
                if not any(exists(v) for v in (self.num_tokens, self.dim_latent, self.num_learned_tokens)):
                    self.num_tokens = codec.num_tokens if codec.kind == 'discrete' else None
                    self.dim_latent = codec.dim_latent if codec.kind == 'continuous' else None
                self.num_dim = default(self.num_dim, codec.num_dim)
                self.default_shape = default(self.default_shape, codec.default_shape)
                if self.is_continuous:
                    self.channel_first = default(self.channel_first, codec.channel_first)

        self.channel_first = default(self.channel_first, False)

        num_kinds = int(exists(self.num_tokens)) + int(exists(self.dim_latent)) + int(exists(self.num_learned_tokens))
        assert num_kinds == 1, \
            'Modality must specify exactly one of `num_tokens` (discrete), `dim_latent` (continuous), or `num_learned_tokens` (learned token block)'

        if exists(self.codec) and not exists(self.encoder):
            codec = self.codec
            assert not exists(codec.kind) or codec.kind == self.kind, f'Modality ({self.kind}) conflicts with codec kind {codec.kind!r}'
            for attr in ('num_tokens', 'dim_latent', 'num_dim', *(('channel_first',) if self.is_continuous else ())):
                m_val, c_val = getattr(self, attr), getattr(codec, attr)
                assert not (exists(m_val) and exists(c_val)) or m_val == c_val, f'Modality `{attr}` ({m_val}) conflicts with codec `{attr}` ({c_val})'

        if exists(self.expert) and not isinstance(self.expert, bool):
            assert (isinstance(self.expert, str) and len(self.expert) > 0) or (isinstance(self.expert, int) and self.expert >= 0), \
                f'`expert` must be a bool, non-empty str, or non-negative int, received {self.expert!r}'

        if exists(self.default_shape):
            assert not isinstance(self.default_shape, bool), '`default_shape` cannot be a bool'
            self.default_shape = cast_tuple(self.default_shape)

        if exists(self.num_tokens):
            assert self.num_tokens > 0, '`num_tokens` must be positive'

        if exists(self.dim_latent):
            assert self.dim_latent > 0, '`dim_latent` must be positive'

        self.attend_without_pos = parse_attend_without_pos(self.attend_without_pos)

        if exists(self.num_learned_tokens):
            assert self.num_learned_tokens > 0, '`num_learned_tokens` must be positive'
            self.pos_width = validate_learned_pos_width(default(self.pos_width, 0), self.num_learned_tokens)
        else:
            assert not exists(self.pos_width), \
                '`pos_width` is only supported on learned token blocks (`num_learned_tokens`)'
            assert self.attend_without_pos == 'none', \
                '`attend_without_pos` is only supported on learned token blocks (`num_learned_tokens`)'

    @property
    def kind(self) -> Literal['discrete', 'continuous', 'learned']:
        return 'learned' if self.is_learned else ('discrete' if self.is_discrete else 'continuous')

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
    attend_without_pos: NoPosMode = 'none'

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
        info[key] = LearnedTokenInfo(
            key, slot, cfg.num_learned_tokens, cfg.head, cfg.init_std,
            default(cfg.pos_width, 0), cfg.attend_without_pos
        )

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
    is_single_shape = (
        (isinstance(modality_default_shape, int) and not isinstance(modality_default_shape, bool))
        or (isinstance(modality_default_shape, tuple) and all(isinstance(x, int) and not isinstance(x, bool) for x in modality_default_shape))
    )

    if not exists(modality_default_shape):
        default_shapes = (None,) * n
    elif is_single_shape:
        default_shapes = (cast_tuple(modality_default_shape),) * n
    else:
        default_shapes = tuple(cast_tuple(s) if exists(s) else None for s in modality_default_shape)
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
    modalities: dict[ModalityKey, dict | Modality | FieldCodec] | list[dict | Modality | FieldCodec] | tuple[dict | Modality | FieldCodec, ...] | None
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
        elif isinstance(cfg, FieldCodec):
            cfg = Modality(codec = cfg)

        assert isinstance(cfg, Modality), f'modality {key!r} must be a Modality, FieldCodec, or dict, received {type(cfg).__name__}'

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

def _apply_step_mask(logits: Tensor, masks: tuple[Tensor, Tensor], use_second: list[bool]) -> Tensor:
    first_mask, second_mask = masks
    row_masks = stack([second_mask if flag else first_mask for flag in use_second], dim = 0)
    return logits.masked_fill(~row_masks, max_neg_value(logits))

def sample_ar_batch(
    model,
    states: list[_SamplingState],
    logits: Tensor,
    *,
    temperature: float,
    min_p: float,
    step_control: _StepControl | None = None,
    text_masks: tuple[Tensor, Tensor] | None = None,
    meta_masks: tuple[Tensor, Tensor] | None = None
) -> tuple[Tensor, list[int]]:
    # fast path when every state in the batch is unconstrained text decoding

    if not exists(step_control) and (model.num_discrete_modalities == 0 or all(s.phase == 'text' for s in states)):
        masked = model.mask_non_discrete_logits(logits)
        sampled = sample_text_token(masked, temperature, min_p)
        return sampled, rearrange(sampled, 'b 1 -> b').tolist()

    # bucket text, meta shape prediction, and each (causal discrete modality, allow_eod)

    device = logits.device
    text_idx: list[int] = []
    meta_idx: list[int] = []
    disc_buckets: dict[tuple[type, ModalityKey, bool], list[int]] = defaultdict(list)

    for i, s in enumerate(states):
        if s.phase == 'text':
            text_idx.append(i)
        elif s.phase == 'meta':
            meta_idx.append(i)
        else:
            min_toks = step_control.min_tokens if (exists(step_control) and step_control.target_kind == 'discrete') else (0 if s.discrete_prefix_len > 0 else 1)
            allow_eod = not exists(s.discrete_target_len) and (len(s.discrete_tokens) >= min_toks)
            disc_buckets[(type(s.curr_discrete_key), s.curr_discrete_key, allow_eod)].append(i)

    # fast path when every state shares one (discrete modality, allow_eod) bucket

    if not text_idx and not meta_idx and len(disc_buckets) == 1:
        ((_, key, allow_eod),) = disc_buckets.keys()
        dmod = model.get_discrete_modality_info(key)
        sampled = sample_discrete_token(logits, dmod, allow_eod = allow_eod, temperature = temperature, min_p = min_p)
        return sampled, rearrange(sampled, 'b 1 -> b').tolist()

    sampled = torch.empty((len(states), 1), device = device, dtype = torch.long)

    if text_idx:
        idx_t = tensor(text_idx, device = device, dtype = torch.long)
        sub_logits = logits.index_select(0, idx_t)
        masked = (
            _apply_step_mask(sub_logits, text_masks, [states[i].num_text_tokens >= step_control.min_tokens for i in text_idx])
            if exists(step_control) and exists(text_masks) else
            model.mask_non_discrete_logits(sub_logits)
        )
        sampled.index_copy_(0, idx_t, sample_text_token(masked, temperature, min_p))

    if meta_idx:
        assert exists(step_control) and exists(meta_masks)
        idx_t = tensor(meta_idx, device = device, dtype = torch.long)
        sub_logits = logits.index_select(0, idx_t)
        masked = _apply_step_mask(sub_logits, meta_masks, [states[i].meta_tokens >= step_control.max_meta_tokens for i in meta_idx])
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
    has_batch_dim: bool = False,
    ignore_index: int | None = None
) -> Tensor:
    assert is_int_tensor(tokens), f'discrete modality {dmod.key!r} expects integer token ids (torch.int / torch.long), received {tokens.dtype}'

    data_ndim = tokens.ndim - (1 if has_batch_dim else 0)
    assert not check_ndim or not exists(dmod.num_dim) or data_ndim == dmod.num_dim, f'discrete modality {dmod.key!r} expected {dmod.num_dim} dims, received {data_ndim} ({tuple(tokens.shape)})'

    if tokens.numel() == 0:
        return tokens

    check_toks = tokens[tokens != ignore_index] if exists(ignore_index) else tokens
    if check_toks.numel() == 0:
        return tokens

    min_id, max_id = check_toks.amin().item(), check_toks.amax().item()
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
    frame: bool,
    return_frame_lens: bool = False
):
    weight, not_attended = normalize_item_spec(loss_weight)
    framed, prefix_len, suffix_len = frame_discrete_tokens(model, tokens, dmod, frame = frame)

    def wrap(item):
        return (item, prefix_len, suffix_len) if return_frame_lens else item

    if not_attended:
        return wrap((framed, False))

    if not is_tensor(weight):
        eff_weight = weight * dmod.loss_weight
        return wrap((framed, eff_weight) if eff_weight != 1.0 else framed)

    payload_len = tokens.numel()
    assert weight.numel() == payload_len, \
        f'per-token loss weights must match discrete modality {dmod.key!r} tokens ({payload_len}), received {weight.numel()}'

    w = rearrange(weight.to(device = 'cpu', dtype = torch.float), '... -> (...)') * dmod.loss_weight

    if prefix_len > 0 or suffix_len > 0:
        frame_w = 0.0 if weight_is_zero(weight) else float(dmod.loss_weight)
        w = cat((torch.full((prefix_len,), frame_w), w, torch.full((suffix_len,), frame_w)))

    return wrap((framed, w))

_unbatch_loss_weight = unbind_batch_loss_weight

def _infer_batched_modality_size(batched_modalities: BatchedModalitySample) -> int:
    batch_size: int | None = None

    for raw_item in batched_modalities:
        inner = raw_item
        while isinstance(inner, Chunk):
            inner = inner.item

        item_tensor = None
        if is_tensor(inner):
            item_tensor = inner
        elif isinstance(inner, tuple) and len(inner) >= 2:
            item_tensor = inner[0] if is_tensor(inner[0]) else (inner[1] if is_tensor(inner[1]) else None)

        if not exists(item_tensor):
            continue

        assert item_tensor.ndim >= 1 and item_tensor.shape[0] > 0, (
            f'batched tensor must have a non-zero leading batch dim, received shape {tuple(item_tensor.shape)}'
        )
        if not exists(batch_size):
            batch_size = item_tensor.shape[0]
        else:
            assert item_tensor.shape[0] == batch_size, (
                f'mismatched batch sizes across batched modalities: expected {batch_size}, received {item_tensor.shape[0]}'
            )

    assert exists(batch_size), (
        'cannot infer batch size from a batched modality list with no tensors; '
        'pass per-sample lists [[...]] or include at least one batched tensor'
    )
    return batch_size

def _unbatch_modality_item(model, raw_item, batch_size: int) -> list:
    if isinstance(raw_item, Chunk):
        items = _unbatch_modality_item(model, raw_item.item, batch_size)
        weights = _unbatch_loss_weight(raw_item.loss_weight, batch_size)
        return [replace(raw_item, item = item, loss_weight = weight) for item, weight in zip(items, weights)]

    # learned token keys without custom embeds broadcast across the batch

    if isinstance(raw_item, str) or (isinstance(raw_item, tuple) and len(raw_item) == 1 and is_modality_key(raw_item[0])):
        return [raw_item] * batch_size

    # bare batched tensor or (tensor, loss_weight)

    is_bare_weighted = isinstance(raw_item, tuple) and len(raw_item) == 2 and is_tensor(raw_item[0])
    if is_tensor(raw_item) or is_bare_weighted:
        item_tensor, item_weight = raw_item if is_bare_weighted else (raw_item, None)

        if is_int_tensor(item_tensor):
            assert item_tensor.ndim == 2, (
                f'batched text tensor must be 2D (batch, seq), received shape {tuple(item_tensor.shape)}; '
                'for an unbatched single sample wrap it in a list: [[...]]'
            )
        else:
            assert item_tensor.ndim >= 2, f'batched modality tensor must have at least 2 dims, received shape {tuple(item_tensor.shape)}'

        unbound = item_tensor.unbind(dim = 0)
        if not is_bare_weighted:
            return list(unbound)

        return list(zip(unbound, _unbatch_loss_weight(item_weight, batch_size)))

    # keyed (key, tensor[, loss_weight]) or ModalityItem

    if isinstance(raw_item, tuple) and len(raw_item) in (2, 3) and is_modality_key(raw_item[0]):
        key, item_tensor = raw_item[0], raw_item[1]
        assert is_tensor(item_tensor), f'expected tensor for batched modality {key!r}, received {type(item_tensor).__name__}'

        if key == TEXT_KEY:
            assert is_int_tensor(item_tensor) and item_tensor.ndim == 2, (
                f'batched text tensor must be 2D (batch, seq) int32/int64, '
                f'received {item_tensor.dtype} {tuple(item_tensor.shape)}'
            )
            unbound = item_tensor.unbind(dim = 0)
            lw = raw_item.loss_weight if isinstance(raw_item, ModalityItem) else (raw_item[2] if len(raw_item) == 3 else None)
            if exists(lw):
                return list(zip(unbound, _unbatch_loss_weight(lw, batch_size)))
            return list(unbound)

        if key in model._learned_token_info:
            learned_info = model.get_learned_token_info(key)
            valid_ndims = (2, 3) if learned_info.num_tokens == 1 else (3,)
            assert item_tensor.ndim in valid_ndims, (
                f'batched custom embed for learned token block {key!r} must have shape '
                f'(batch, {learned_info.num_tokens}, {model.dim}), received {tuple(item_tensor.shape)}'
            )
        else:
            assert item_tensor.ndim >= 1, f'batched tensor for modality {key!r} must include a batch dim, received shape {tuple(item_tensor.shape)}'

        unbound = item_tensor.unbind(dim = 0)

        if isinstance(raw_item, ModalityItem):
            weights = _unbatch_loss_weight(raw_item.loss_weight, batch_size)
            return [ModalityItem(key, sample_tensor, weight) for sample_tensor, weight in zip(unbound, weights)]

        if len(raw_item) == 3:
            weights = _unbatch_loss_weight(raw_item[2], batch_size)
            return [(key, sample_tensor, weight) for sample_tensor, weight in zip(unbound, weights)]

        return [(key, sample_tensor) for sample_tensor in unbound]

    raise AssertionError(f'unsupported item in batched modality list: {type(raw_item).__name__}')

def _normalize_batched_modalities(model, modalities: list, *, check_sampled_framing: bool = False) -> list[list]:
    # accept either per-sample `list[ModalitySample | list[...]]` or a flat list of batched modalities `[text_(b, n), ('video', video_(b, ...)), ...]`

    if len(modalities) == 0:
        return modalities

    is_per_sample = [isinstance(item, (list, ModalitySample)) for item in modalities]
    assert all(is_per_sample) or not any(is_per_sample), (
        'modalities list must either be per-sample `list[ModalitySample | list[...]]` or a flat list of batched modalities '
        '`[tensor, (key, tensor), ...]`, not a mix of both'
    )

    if is_per_sample[0]:
        out = []
        for idx, sample in enumerate(modalities):
            if isinstance(sample, ModalitySample):
                assert not sample.has_raw, (
                    f'batch sample {idx} contains unencoded raw payload(s); call `sample.encode(schema)` before `model.forward`'
                )
                if check_sampled_framing and sample._is_sampled_output and sample._has_framing_tokens(model.num_text_tokens):
                    raise AssertionError(
                        f'batch sample {idx} is an unstripped ModalitySample returned from sampling '
                        f'(contains model framing/special token IDs >= {model.num_text_tokens}); '
                        f'call `sample.as_input()` or `sample.strip_special_tokens()` before passing back into `forward`'
                    )
                out.append(list(sample))
            else:
                out.append(sample)
        return out

    batch_size = _infer_batched_modality_size(modalities)
    per_item = [_unbatch_modality_item(model, item, batch_size) for item in modalities]
    return [list(sample_items) for sample_items in zip(*per_item)]

def lower_modalities(
    model,
    modalities: list[ModalitySampleInput],
    *,
    run_encoders: bool = True,
    frame: bool = True,
    return_origins: bool = False
):
    if model._is_legacy_modality_keys or not isinstance(modalities, list):
        return (modalities, None) if return_origins else modalities

    encoded = encode_discrete_batch(model, modalities) if run_encoders else modalities

    # translate external modality keys:
    #   - continuous: remap external key -> internal continuous slot (0 .. num_modalities - 1)
    #   - discrete: shift into disjoint token ranges and frame with [maybe meta + shape] [sod] ... [eod]

    lowered, origins = [], ([] if return_origins else None)

    for sample in encoded:
        new_sample, sample_origins = [], ([] if return_origins else None)

        for item in sample:
            kind, tensor_val, target, loss_weight = model.parse_item(item)

            if kind == 'text':
                new_item = (tensor_val, loss_weight) if exists(loss_weight) else tensor_val
                origin = ('text', 'text', 0, 0)
            elif kind == 'continuous':
                new_item = (target, tensor_val, loss_weight) if exists(loss_weight) else (target, tensor_val)
                origin = ('continuous', model.continuous_id_to_key[target], 0, 0)
            elif kind == 'discrete':
                dmod = model.get_discrete_modality_info(target)
                new_item, pref_len, suff_len = lower_discrete_item(model, tensor_val, dmod, loss_weight, frame = frame, return_frame_lens = True)
                origin = ('discrete', dmod.key, pref_len, suff_len)
            else:
                raise AssertionError(
                    f'unexpected modality kind {kind!r} (key={target!r}) reached `lower_modalities`; '
                    f'learned token blocks must be routed through chunk attention'
                )

            new_sample.append(new_item)
            if return_origins:
                sample_origins.append(origin)

        lowered.append(new_sample)
        if return_origins:
            origins.append(sample_origins)

    return (lowered, origins) if return_origins else lowered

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

# lightweight rotary helpers (precompute cos/sin once per Transformer.forward)

class _RotaryCache:
    __slots__ = ('cos_f', 'sin_f', 'cos_flat', 'sin_flat', '_pairs')

    def __init__(self, freqs: Tensor, seq_len: int):
        if freqs.ndim == 3:
            freqs = freqs.unsqueeze(1)
        if freqs.shape[-2] > seq_len:
            freqs = freqs[..., -seq_len:, :]

        freqs_f = freqs.float()
        self.cos_f = freqs_f.cos()
        self.sin_f = freqs_f.sin()
        self._pairs: tuple[Tensor, Tensor, Tensor, Tensor] | None = None

        if self.cos_f.ndim == 2:
            self.cos_flat = self.cos_f.unsqueeze(0).contiguous()
            self.sin_flat = self.sin_f.unsqueeze(0).contiguous()
        elif self.cos_f.ndim == 4 and self.cos_f.shape[1] == 1:
            self.cos_flat = self.cos_f.squeeze(1).contiguous()
            self.sin_flat = self.sin_f.squeeze(1).contiguous()
        else:
            self.cos_flat = None
            self.sin_flat = None

    def pairs(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if not exists(self._pairs):
            c1, c2 = self.cos_f.unflatten(-1, (-1, 2)).unbind(dim = -1)
            s1, s2 = self.sin_f.unflatten(-1, (-1, 2)).unbind(dim = -1)
            self._pairs = (c1, c2, s1, s2)
        return self._pairs

    def supports_fused(self, batch: int, seq_len: int, dim_head: int, device: torch.device) -> bool:
        return (
            exists(self.cos_flat)
            and self.cos_flat.device == device
            and self.cos_flat.shape[0] in (1, batch)
            and self.cos_flat.shape[1] == seq_len
            and divisible_by(self.cos_flat.shape[2], 2)
            and self.cos_flat.shape[2] <= dim_head
        )

def _precompute_rotary(freqs: Tensor, seq_len: int) -> _RotaryCache:
    return _RotaryCache(freqs, seq_len)

def _apply_rotary_cos_sin(
    rot: _RotaryCache | tuple[Tensor, Tensor, Tensor, Tensor],
    t: Tensor,
    out_dtype: torch.dtype,
    inverse: bool = False
) -> Tensor:
    c1, c2, s1, s2 = rot.pairs() if isinstance(rot, _RotaryCache) else rot
    if inverse:
        s1, s2 = -s1, -s2
    rot_dim = c1.shape[-1] * 2
    t_rot = t if rot_dim == t.shape[-1] else t[..., :rot_dim]

    x1, x2 = t_rot.unflatten(-1, (-1, 2)).unbind(dim = -1)
    out = stack((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim = -1).flatten(-2).to(out_dtype)

    if rot_dim == t.shape[-1]:
        return out

    return cat((out, t[..., rot_dim:].to(out_dtype)), dim = -1)

LN2 = math.log(2.0)

def _log2_lse_to_ln(lse_log2: Tensor) -> Tensor:
    return torch.where(torch.isfinite(lse_log2), lse_log2 * LN2, float('-inf'))

def _merge_attn_lse(o1: Tensor, lse1: Tensor, o2: Tensor, lse2: Tensor) -> Tensor:
    # combine two disjoint-key attention outputs via exact natural-log LSE weighting
    l1 = rearrange(lse1.float(), 'b h q -> b h q 1')
    l2 = rearrange(lse2.float(), 'b h q -> b h q 1')
    v1, v2 = torch.isfinite(l1), torch.isfinite(l2)
    both = v1 & v2
    safe_diff = torch.where(both, l1 - l2, 0.)
    w1 = torch.where(both, torch.sigmoid(safe_diff), v1.to(safe_diff.dtype))
    w2 = torch.where(both, 1. - w1, v2.to(safe_diff.dtype))
    return (w1 * o1.float() + w2 * o2.float()).to(o1.dtype)

class _NoPosPlan(NamedTuple):
    mode: Literal['all', 'keys', 'suffix', 'gather']
    split_idx: int = 0
    pos_attn_kwargs: dict | None = None
    nopos_attn_kwargs: dict | None = None
    gather_idx: Tensor | None = None
    scatter_idx: Tensor | None = None
    no_pos_mask: Tensor | None = None
    prefix_rot: _RotaryCache | None = None
    k_gather_idx: Tensor | None = None
    k_step_mask: Tensor | None = None
    nopos_k_mask: Tensor | None = None

def _build_no_pos_plan(
    no_pos_queries: Tensor | None,
    no_pos_cpu: Tensor | None,
    no_pos_keys: Tensor | None,
    no_pos_keys_cpu: Tensor | None,
    *,
    batch: int,
    seq_len: int,
    prefix_len: int,
    attn_mask_kwargs: dict,
    causal_mask: bool,
    has_rotary: bool,
    prefix_rotary_emb: Tensor | None,
    chunk_meta: tuple[Tensor, Tensor, Tensor, int] | None,
    device: torch.device
) -> _NoPosPlan | None:
    if not has_rotary or seq_len == 0:
        return None

    nq_cpu = (no_pos_cpu if exists(no_pos_cpu) else no_pos_queries.detach().cpu()) if exists(no_pos_queries) else None
    has_q = exists(nq_cpu) and bool(nq_cpu.any().item())

    nk_cpu = (no_pos_keys_cpu if exists(no_pos_keys_cpu) else no_pos_keys.detach().cpu()) if exists(no_pos_keys) else None
    has_k = exists(nk_cpu) and bool(nk_cpu.any().item())

    if not has_q and not has_k:
        return None

    prefix_rot = None
    if has_q and prefix_len > 0:
        assert exists(prefix_rotary_emb), (
            'prefix_rotary_emb is required when `no_pos_queries` is used with a KV cache and `rotary_emb`'
        )
        prefix_rot = _precompute_rotary(prefix_rotary_emb, prefix_len)

    # build key-side gather indices & current-step key mask when any keys are position-free

    k_gather_idx = k_valid = k_step_mask = None
    k_idx_rows = None
    if has_k:
        if bool(nk_cpu[:, prefix_len:].any().item()):
            k_step_mask = rearrange(no_pos_keys[:, prefix_len:], 'b n -> b 1 n 1')

        k_idx_rows = [row.nonzero().flatten() for row in nk_cpu]
        max_k = max(row.numel() for row in k_idx_rows)
        k_idx_cpu = torch.zeros((batch, max_k), dtype = torch.long)
        k_val_cpu = torch.zeros((batch, max_k), dtype = torch.bool)
        for b, idx in enumerate(k_idx_rows):
            m = idx.numel()
            if m > 0:
                k_idx_cpu[b, :m] = idx
                k_val_cpu[b, :m] = True
        k_gather_idx = k_idx_cpu.to(device)
        k_valid = rearrange(k_val_cpu.to(device), 'b k -> b 1 1 k')

    if has_q and bool(nq_cpu.all().item()):
        return _NoPosPlan(
            mode = 'all',
            prefix_rot = prefix_rot,
            k_gather_idx = k_gather_idx,
            k_step_mask = k_step_mask
        )

    kv_len = prefix_len + seq_len
    attn_plan = attn_mask_kwargs.get('attn_plan')
    block_mask = attn_mask_kwargs.get('block_mask')
    attn_mask = attn_mask_kwargs.get('attn_mask')
    is_causal = bool(attn_mask_kwargs.get('causal', False))

    def to_4d_mask(m: Tensor) -> Tensor:
        if m.ndim == 2:
            out = rearrange(m, 'i j -> 1 1 i j')
        elif m.ndim == 3:
            out = rearrange(m, 'b i j -> b 1 i j')
        else:
            out = m
        return out.expand(batch, -1, -1, -1) if (out.shape[0] == 1 and batch > 1) else out

    def causal_for(q_abs: Tensor) -> Tensor:
        return rearrange(torch.arange(kv_len, device = device), 'j -> 1 1 1 j') <= q_abs

    def causal_slice(start: int, end: int) -> Tensor:
        q_abs = rearrange(torch.arange(start, end, device = device) + prefix_len, 'i -> 1 1 i 1')
        return causal_for(q_abs)

    def chunk_attn_without_k(tok_cid: Tensor, c_attn: Tensor) -> Tensor:
        ca_pos = c_attn.clone()
        for b, idx in enumerate(k_idx_rows):
            if idx.numel() == 0:
                continue
            cids = tok_cid[b, idx.to(tok_cid.device)]
            cids = cids[cids >= 0]
            if cids.numel() > 0:
                ca_pos[b, :, cids] = False
        return ca_pos

    def mask_out_nopos_keys(base_kw: dict, q_pos_len: int) -> tuple[dict, Tensor]:
        b_plan = base_kw.get('attn_plan')
        b_bm = base_kw.get('block_mask')
        b_mask = base_kw.get('attn_mask')
        b_causal = bool(base_kw.get('causal', False))

        k_idx_4d = rearrange(k_gather_idx, 'b k -> b 1 1 k')
        q_abs = rearrange(torch.arange(q_pos_len, device = device) + prefix_len, 'i -> 1 1 i 1')
        not_nk = ~rearrange(no_pos_keys, 'b j -> b 1 1 j')

        if exists(b_plan):
            if b_plan.mode == MASK_CHUNK:
                ca_pos = chunk_attn_without_k(b_plan.tok_chunk_id, b_plan.chunk_attn)
                pos_plan = TransfusionAttnPlan.from_chunk_attn(
                    b_plan.tok_chunk_id, b_plan.tok_role, ca_pos, q_offset = b_plan.q_offset
                ).to(device)
                npk_m = build_chunk_gathered_key_attn_mask(
                    b_plan.tok_chunk_id, b_plan.tok_role, b_plan.chunk_attn,
                    k_gather_idx, q_offset = b_plan.q_offset, q_len = q_pos_len
                )
                return dict(attn_plan = pos_plan), rearrange(npk_m, 'b i j -> b 1 i j') & k_valid

            if b_plan.mode == MASK_CAUSAL:
                return dict(attn_mask = causal_slice(0, q_pos_len) & not_nk), (k_idx_4d <= q_abs) & k_valid

            return dict(attn_mask = not_nk), k_valid

        if exists(b_bm):
            make_bm = partial(create_block_mask, B = batch, H = None, Q_LEN = q_pos_len, KV_LEN = kv_len, _compile = True, device = device)
            if exists(chunk_meta):
                tok_cid, tok_role, c_attn, q_off = chunk_meta
                ca_pos = chunk_attn_without_k(tok_cid, c_attn)
                pos_bm = make_bm(chunk_attn_mask_mod(tok_cid, tok_role, ca_pos, q_offset = q_off))
                npk_m = build_chunk_gathered_key_attn_mask(
                    tok_cid, tok_role, c_attn, k_gather_idx, q_offset = q_off, q_len = q_pos_len
                )
                return dict(block_mask = pos_bm), rearrange(npk_m, 'b i j -> b 1 i j') & k_valid

            pos_bm = make_bm(lambda b, h, qi, ki: ((qi + prefix_len) >= ki) & ~no_pos_keys[b, ki])
            return dict(block_mask = pos_bm), (k_idx_4d <= q_abs) & k_valid

        if exists(b_mask):
            m = to_4d_mask(b_mask)
            pos_m = m & not_nk
            npk_m = m.gather(-1, k_idx_4d.expand(-1, m.shape[1], m.shape[2], -1)) & k_valid
            if b_causal:
                pos_m = pos_m & causal_slice(0, q_pos_len)
                npk_m = npk_m & (k_idx_4d <= q_abs)
            return dict(attn_mask = pos_m), npk_m

        if b_causal or causal_mask:
            return dict(attn_mask = causal_slice(0, q_pos_len) & not_nk), (k_idx_4d <= q_abs) & k_valid

        return dict(attn_mask = not_nk), k_valid

    def split_suffix_kwargs(s: int) -> tuple[dict | None, dict | None]:
        if exists(attn_plan):
            if attn_plan.mode == MASK_CHUNK:
                nopos_plan = replace(attn_plan, q_offset = attn_plan.q_offset + s, _tables = {}, _mps_tables = {})
                return dict(attn_plan = attn_plan), dict(attn_plan = nopos_plan)
            if attn_plan.mode == MASK_NONE:
                return dict(attn_plan = attn_plan), dict(attn_plan = attn_plan)
            if attn_plan.mode == MASK_CAUSAL:
                return dict(attn_mask = causal_slice(0, s)), dict(attn_mask = causal_slice(s, seq_len))
            return None, None

        if exists(block_mask):
            make_bm = partial(create_block_mask, H = None, KV_LEN = kv_len, _compile = True, device = device)

            if exists(chunk_meta):
                tok_cid, tok_role, c_attn, q_off = chunk_meta
                nopos_bm = make_bm(chunk_attn_mask_mod(tok_cid, tok_role, c_attn, q_offset = q_off + s), B = batch, Q_LEN = seq_len - s)
                pos_bm = block_mask if has_k else make_bm(chunk_attn_mask_mod(tok_cid, tok_role, c_attn, q_offset = q_off), B = batch, Q_LEN = s)
                return dict(block_mask = pos_bm), dict(block_mask = nopos_bm)

            if causal_mask:
                nopos_bm = make_bm(lambda b, h, q_idx, kv_idx: (q_idx + prefix_len + s) >= kv_idx, B = None, Q_LEN = seq_len - s)
                pos_bm = block_mask if has_k else make_bm(lambda b, h, q_idx, kv_idx: (q_idx + prefix_len) >= kv_idx, B = None, Q_LEN = s)
                return dict(block_mask = pos_bm), dict(block_mask = nopos_bm)

            return None, None

        if exists(attn_mask):
            pos_m, nopos_m = attn_mask[..., :s, :], attn_mask[..., s:, :]
            if is_causal:
                pos_m = pos_m & causal_slice(0, s)
                nopos_m = nopos_m & causal_slice(s, seq_len)
            return dict(attn_mask = pos_m), dict(attn_mask = nopos_m)

        if is_causal:
            return dict(attn_mask = causal_slice(0, s)), dict(attn_mask = causal_slice(s, seq_len))

        return dict(), dict()

    def gather_nopos_mask(gather_idx: Tensor) -> Tensor | None:
        eff_meta = (
            (attn_plan.tok_chunk_id, attn_plan.tok_role, attn_plan.chunk_attn, attn_plan.q_offset)
            if (exists(attn_plan) and attn_plan.mode == MASK_CHUNK) else chunk_meta
        )

        if exists(eff_meta):
            tok_cid, tok_role, c_attn, q_off = eff_meta
            gathered = build_chunk_gathered_attn_mask(tok_cid, tok_role, c_attn, gather_idx + q_off)
            return rearrange(gathered, 'b i j -> b 1 i j')

        q_idx_4d = rearrange(gather_idx, 'b m -> b 1 m 1')

        if exists(attn_mask):
            m = to_4d_mask(attn_mask)
            out = m.gather(2, q_idx_4d.expand(-1, m.shape[1], -1, m.shape[-1]))
            return (out & causal_for(q_idx_4d + prefix_len)) if is_causal else out

        if is_causal or causal_mask or (exists(attn_plan) and attn_plan.mode == MASK_CAUSAL):
            return causal_for(q_idx_4d + prefix_len)

        return None

    # key-only mode (no position-free queries, only position-free keys)

    if not has_q:
        pos_kw, nopos_k_mask = mask_out_nopos_keys(attn_mask_kwargs, seq_len)
        return _NoPosPlan(
            mode = 'keys',
            pos_attn_kwargs = pos_kw,
            k_gather_idx = k_gather_idx,
            k_step_mask = k_step_mask,
            nopos_k_mask = nopos_k_mask
        )

    # fast path: uniform contiguous no-pos query suffix [s : seq_len] splits Q into two zero-waste passes

    first_true = int(nq_cpu.any(dim = 0).int().argmax().item())
    if first_true > 0 and bool(nq_cpu[:, first_true:].all().item()):
        pos_kw, nopos_kw = split_suffix_kwargs(first_true)
        if exists(pos_kw):
            nopos_k_mask = None
            if has_k:
                pos_kw, nopos_k_mask = mask_out_nopos_keys(pos_kw, first_true)
            return _NoPosPlan(
                mode = 'suffix',
                split_idx = first_true,
                pos_attn_kwargs = pos_kw,
                nopos_attn_kwargs = nopos_kw,
                prefix_rot = prefix_rot,
                k_gather_idx = k_gather_idx,
                k_step_mask = k_step_mask,
                nopos_k_mask = nopos_k_mask
            )

    # general non-contiguous no-pos queries: gather only active rows into a compact M-query pass

    idx_rows = [row.nonzero().flatten() for row in nq_cpu]
    max_m = max(row.numel() for row in idx_rows)
    gather_idx = torch.zeros((batch, max_m), dtype = torch.long)
    scatter_idx = torch.full((batch, max_m), seq_len, dtype = torch.long)

    for b, idx in enumerate(idx_rows):
        m = idx.numel()
        if m > 0:
            gather_idx[b, :m] = scatter_idx[b, :m] = idx

    gather_idx, scatter_idx = gather_idx.to(device), scatter_idx.to(device)
    nopos_mask = gather_nopos_mask(gather_idx)

    pos_kw, nopos_k_mask = mask_out_nopos_keys(attn_mask_kwargs, seq_len) if has_k else (attn_mask_kwargs, None)

    return _NoPosPlan(
        mode = 'gather',
        pos_attn_kwargs = pos_kw,
        nopos_attn_kwargs = dict(attn_mask = nopos_mask) if exists(nopos_mask) else dict(),
        gather_idx = gather_idx,
        scatter_idx = scatter_idx,
        no_pos_mask = rearrange(no_pos_queries, 'b n -> b 1 n 1'),
        prefix_rot = prefix_rot,
        k_gather_idx = k_gather_idx,
        k_step_mask = k_step_mask,
        nopos_k_mask = nopos_k_mask
    )

# mixture of transformers (MoT) expert routing

class _BijectionPermute(torch.autograd.Function):
    # backward of a bijective index_select(perm) is index_select(inv_perm) -- zero atomics, zero scatter

    @staticmethod
    def forward(ctx, x: Tensor, dim: int, perm: Tensor, inv_perm: Tensor) -> Tensor:
        ctx.dim = dim
        ctx.inv_perm = inv_perm
        return x.index_select(dim, perm)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        return grad_out.index_select(ctx.dim, ctx.inv_perm), None, None, None

def _bijection_index_select(t: Tensor, dim: int, perm: Tensor, inv_perm: Tensor) -> Tensor:
    if torch.is_grad_enabled() and t.requires_grad:
        return _BijectionPermute.apply(t, dim, perm, inv_perm)
    return t.index_select(dim, perm)

class ExpertRoute(NamedTuple):
    single: int | None
    active: tuple[tuple[int, int], ...]
    sizes: tuple[int, ...]
    order: Tensor | None
    inv_order: Tensor | None
    batch_shape: tuple[int, int]
    uniform: bool = False
    is_sorted: bool = False
    order_cpu: Tensor | None = None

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
            return _bijection_index_select(t, 1, self.order, self.inv_order).split(self.sizes, dim = 1)
        flat = t.reshape(-1, *t.shape[2:])
        if self.is_sorted:
            return flat.split(self.sizes, dim = 0)
        return _bijection_index_select(flat, 0, self.order, self.inv_order).split(self.sizes, dim = 0)

    def split_cpu(self, t: Tensor | None) -> tuple[Tensor | None, ...]:
        if not exists(t) or (not self.is_sorted and not exists(self.order_cpu)):
            return (None,) * len(self.active)
        if self.uniform:
            ordered = t if self.is_sorted else t.index_select(1, self.order_cpu)
            return ordered.split(self.sizes, dim = 1)
        flat = t.reshape(-1, *t.shape[2:])
        ordered = flat if self.is_sorted else flat.index_select(0, self.order_cpu)
        return ordered.split(self.sizes, dim = 0)

    def merge(self, outs: list[Tensor]) -> Tensor:
        if self.uniform:
            merged = cat(outs, dim = 1)
            return merged if self.is_sorted else _bijection_index_select(merged, 1, self.inv_order, self.order)
        b, n = self.batch_shape
        merged = cat(outs, dim = 0)
        if not self.is_sorted:
            merged = _bijection_index_select(merged, 0, self.inv_order, self.order)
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
            return ExpertRoute(None, active, sizes, order_cpu.to(target_device), inv_cpu.to(target_device), (b, n), uniform, False, order_cpu)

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
    return ExpertRoute(None, active, sizes, order_cpu.to(target_device), inv_order_cpu.to(target_device), (b, n), uniform, False, order_cpu)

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
        modality_only: bool = False,
        _slot_cond: ResolvedSlotCond | None = None
    ) -> Tensor:
        if exists(_slot_cond):
            if mode == 'pre':
                return slot_adanorm_pre(x, self.layernorm, self.layernorm_gamma, self.to_film, _slot_cond)
            return slot_adanorm_post(x, self.layerscale, self.to_ada_ln_zero, _slot_cond)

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
        _slot_cond: ResolvedSlotCond | None = None,
        _slot_cond_chunks: tuple[ResolvedSlotCond, ...] | None = None,
        **kwargs
    ):
        has_slot_cond = exists(_slot_cond) or exists(_slot_cond_chunks)
        if not has_slot_cond:
            cond, is_any_modality, modality_only = normalize_adaptive_cond(
                cond, is_any_modality, modality_only, check_xor = True
            )

        # single-expert fast path (no routing overhead or cond expansion)

        route = None if (self.num_experts == 1 or not exists(expert_ids)) else (
            expert_ids if isinstance(expert_ids, ExpertRoute) else build_expert_route(expert_ids, self.num_experts)
        )

        def apply_post(out, post_fn):
            if is_tensor(out):
                return post_fn(out)
            (first, *rest), tree_spec = tree_flatten(out)
            return tree_unflatten((post_fn(first), *rest), tree_spec)

        if not exists(route) or exists(route.single):
            norm = self.ada_norms[route.single if exists(route) else 0]
            h = norm(x, cond, is_any_modality, mode = 'pre', modality_only = modality_only, _slot_cond = _slot_cond)
            out = self.fn(h, expert_ids = route, **kwargs) if exists(route) else self.fn(h, **kwargs)
            return apply_post(out, lambda t: norm(t, cond, is_any_modality, mode = 'post', modality_only = modality_only, _slot_cond = _slot_cond))

        empty = (None,) * len(route.active)
        if exists(_slot_cond_chunks) or exists(_slot_cond):
            cond_c = mod_c = empty
            slot_c = _slot_cond_chunks if exists(_slot_cond_chunks) else split_slot_cond_for_experts(_slot_cond, route)
        elif exists(_cond_chunks):
            cond_c, mod_c, slot_c = _cond_chunks, _mod_chunks, empty
        else:
            if exists(cond) and cond.shape[:-1] != x.shape[:-1] and not route.uniform:
                cond = cond.expand(*x.shape[:-1], -1)
            cond_c, mod_c, slot_c = route.split(cond), route.split(is_any_modality), empty

        # fuse pre-AdaNorm -> FeedForward -> post-AdaNorm into a single expert permute/unpermute

        if isinstance(self.fn, FeedForward):
            x_c = route.split(x)
            outs = []
            for i, (idx, _) in enumerate(route.active):
                norm = self.ada_norms[idx]
                h = norm(x_c[i], cond_c[i], mod_c[i], mode = 'pre', modality_only = modality_only, _slot_cond = slot_c[i])
                h = self.fn.experts[idx](h)
                outs.append(norm(h, cond_c[i], mod_c[i], mode = 'post', modality_only = modality_only, _slot_cond = slot_c[i]))
            return route.merge(outs)

        # fuse pre-AdaNorm + QKV/gates/val_res and to_out + post-AdaNorm into 2 expert permutes

        if isinstance(self.fn, Attention):
            x_c = route.split(x)
            out_c, orig_v, kv_cache = self.fn._forward_expert_chunks(
                x_c, route,
                pre_norms = self.ada_norms,
                post_norms = self.ada_norms,
                cond_c = cond_c,
                mod_c = mod_c,
                slot_c = slot_c,
                modality_only = modality_only,
                **kwargs
            )
            out: Any = route.merge(out_c)
            if kwargs.get('return_values', False):
                out = (out, orig_v)
            if kwargs.get('return_kv_cache', False):
                return out, kv_cache
            return out

        def apply_routed_norm(t: Tensor, mode: str) -> Tensor:
            chunks = route.split(t)
            return route.merge([
                self.ada_norms[idx](chunks[i], cond_c[i], mod_c[i], mode = mode, modality_only = modality_only, _slot_cond = slot_c[i])
                for i, (idx, _) in enumerate(route.active)
            ])

        x = apply_routed_norm(x, 'pre')
        out = self.fn(x, expert_ids = route, **kwargs)
        return apply_post(out, lambda t: apply_routed_norm(t, 'post'))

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

class RMSNormWrapper(Module):
    @beartype
    def __init__(
        self,
        fn: Module,
        dim: int,
        num_experts: int = 1
    ):
        super().__init__()
        self.fn = fn
        self.dim = dim
        self.num_experts = num_experts
        self.norms = ModuleList([RMSNorm(dim) for _ in range(num_experts)])

    @typecheck
    def forward(
        self,
        x: Float['b n {self.dim}'],
        expert_ids: ExpertRoute | Int['b n'] | None = None,
        **kwargs
    ):
        route = None if (self.num_experts == 1 or not exists(expert_ids)) else (
            expert_ids if isinstance(expert_ids, ExpertRoute) else build_expert_route(expert_ids, self.num_experts)
        )

        if not exists(route) or exists(route.single):
            h = self.norms[route.single if exists(route) else 0](x)
            return self.fn(h, expert_ids = route, **kwargs) if exists(route) else self.fn(h, **kwargs)

        if isinstance(self.fn, FeedForward):
            return route.merge([
                self.fn.experts[idx](self.norms[idx](xc))
                for (idx, _), xc in zip(route.active, route.split(x))
            ])

        if isinstance(self.fn, Attention):
            out_c, orig_v, kv_cache = self.fn._forward_expert_chunks(
                route.split(x), route,
                pre_norms = self.norms,
                **kwargs
            )
            out: Any = route.merge(out_c)
            if kwargs.get('return_values', False):
                out = (out, orig_v)
            return (out, kv_cache) if kwargs.get('return_kv_cache', False) else out

        return self.fn(route_experts(x, self.norms, route), expert_ids = route, **kwargs)

# attention residual
# https://arxiv.org/abs/2603.15031 (Attention Residuals, Kimi)
# https://arxiv.org/abs/2607.27230 (Multi-Head Attention Residuals, Luo et al.)

def _rms_inv(x: Tensor, eps: float = 1e-6) -> Tensor:
    return torch.rsqrt(x.float().square().mean(dim = -1) + eps)

class AttentionResidual(Module):
    def __init__(self, dim, heads = 1):
        super().__init__()
        assert heads >= 1 and divisible_by(dim, heads), 'dim must be divisible by heads'
        self.heads = heads
        self.scale = dim ** -0.5
        self.norm_keys = RMSNorm(dim)
        self.pseudo_queries = nn.Parameter(torch.zeros(dim) if heads == 1 else torch.zeros(heads, dim))
        nn.init.normal_(self.pseudo_queries, std = 0.02)

    def _proj_weight(self, dtype: torch.dtype) -> Tensor:
        return ((self.norm_keys.gamma.float() + self.norm_keys.init_scale) * self.pseudo_queries.float() * self.scale).to(dtype)

    def forward_fast(self, hiddens: list[Tensor], inv_rms_list: list[Tensor]) -> Tensor:
        # exact algebraic factorization of (Multi-Head) AttentionResidual:
        # dot(RMSNorm(h_k), q_r) * scale = (h_k @ ((gamma + init_scale) * q_r * scale)) * inv_rms_k
        # avoids O(L^2 B N D) stack + RMSNorm recomputation across transformer depth
        dtype = hiddens[0].dtype
        w = self._proj_weight(dtype)
        if can_use_triton_attn_res(hiddens, w):
            return triton_attention_residual(hiddens, inv_rms_list, w)
        if can_use_mps_attn_res(hiddens, w):
            return mps_attention_residual(hiddens, inv_rms_list, w)

        lead, dim = hiddens[0].shape[:-1], hiddens[0].shape[-1]
        w_t = w.reshape(self.heads, dim).transpose(0, 1)
        sims = [torch.matmul(h, w_t).float() * inv_r.unsqueeze(-1) for h, inv_r in zip(hiddens, inv_rms_list)]
        attn = stack(sims, dim = -1).softmax(dim = -1).to(dtype)

        head_dim = dim // self.heads
        out = attn[..., 0:1] * hiddens[0].view(*lead, self.heads, head_dim)
        for k in range(1, len(hiddens)):
            out = out + attn[..., k : k + 1] * hiddens[k].view(*lead, self.heads, head_dim)
        return out.reshape(*lead, dim)

    def forward(self, hiddens):
        if isinstance(hiddens, list):
            return self.forward_fast(hiddens, [_rms_inv(h, self.norm_keys.eps) for h in hiddens])

        dtype = hiddens.dtype
        lead_k, dim = hiddens.shape[:-1], hiddens.shape[-1]
        w_t = self._proj_weight(dtype).reshape(self.heads, dim).transpose(0, 1)
        sim = torch.matmul(hiddens, w_t).float() * _rms_inv(hiddens, self.norm_keys.eps).unsqueeze(-1)
        attn = sim.softmax(dim = -2).to(dtype)
        h_split = hiddens.view(*lead_k, self.heads, dim // self.heads)
        out = torch.matmul(attn.transpose(-1, -2).unsqueeze(-2), h_split.transpose(-2, -3)).squeeze(-2)
        return out.reshape(*lead_k[:-1], dim)

class GEGLU(Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return F.gelu(gates) * x

def _fused_swiglu(x: Tensor, bias: Tensor | None = None) -> Tensor | None:
    if can_use_triton_swiglu(x, bias):
        return triton_swiglu(x, bias)
    if can_use_mps_swiglu(x, bias):
        return mps_swiglu(x, bias)
    return None

class SwiGLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        fused = _fused_swiglu(x)
        if exists(fused):
            return fused
        x, gates = x.chunk(2, dim = -1)
        return F.silu(gates) * x

def _has_module_hooks(mod: Module) -> bool:
    return bool(mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks)

class _SwiGLUExpert(nn.Sequential):
    def __init__(self, dim: int, dim_inner: int, dropout: float = 0., bias: bool = True):
        super().__init__(
            Linear(dim, dim_inner * 2, bias = bias),
            SwiGLU(),
            nn.Dropout(dropout),
            Linear(dim_inner, dim, bias = bias),
        )

    def forward(self, x: Tensor) -> Tensor:
        if (
            x.device.type in ('cuda', 'mps')
            and (not self.training or self[2].p == 0.)
            and not any(_has_module_hooks(m) for m in self)
        ):
            w_in, b_in = self[0].weight, self[0].bias
            w_out, b_out = self[3].weight, self[3].bias
            up = F.linear(x, w_in)
            act = _fused_swiglu(up, b_in)
            if exists(act):
                return F.linear(act, w_out, b_out)
            if exists(b_in):
                up = up + b_in.to(up.dtype)
            val, gates = up.chunk(2, dim = -1)
            return F.linear(F.silu(gates) * val, w_out, b_out)
        return super().forward(x)

class FeedForward(Module):
    def __init__(
        self,
        dim,
        expansion_factor = 4.,
        dropout = 0.,
        num_experts: int = 1,
        swiglu: bool = False,
        bias: bool = True,
        dim_inner: int | None = None,
    ):
        super().__init__()
        dim_inner = default(dim_inner, int(dim * expansion_factor * 2 / 3))
        assert dim_inner > 0, '`dim_inner` must be positive'
        self.dim_inner = dim_inner
        self.swiglu = swiglu

        def make_ff():
            if swiglu:
                return _SwiGLUExpert(dim, dim_inner, dropout = dropout, bias = bias)
            return nn.Sequential(
                Linear(dim, dim_inner * 2, bias = bias),
                GEGLU(),
                nn.Dropout(dropout),
                Linear(dim_inner, dim, bias = bias)
            )

        self.experts = ModuleList([make_ff() for _ in range(num_experts)])

    def forward(self, x, expert_ids: ExpertRoute | Int['b n'] | None = None):
        if len(self.experts) == 1 or not exists(expert_ids):
            return self.experts[0](x)
        return route_experts(x, self.experts, expert_ids)

AttnBackend = Literal['default', 'flex', 'triton', 'mps', 'flash']

def _auto_flash_flags() -> tuple[bool, bool, bool]:
    use_triton = HAS_TRITON and (torch.cuda.is_available() or (hasattr(torch, 'xpu') and torch.xpu.is_available()))
    use_mps = is_mps_transfusion_available()
    use_flex = (not use_triton) and torch.cuda.is_available() and exists(flex_attention)
    return use_flex, use_triton, use_mps

def resolve_attn_backend(
    attn_backend: AttnBackend | None = None,
    use_flex_attn: bool | None = None,
    use_triton_attn: bool | None = None,
    use_mps_attn: bool | None = None,
    flash: bool | None = None
) -> tuple[bool, bool, bool]:
    if exists(flash):
        assert not exists(attn_backend) and not (bool(use_flex_attn) or bool(use_triton_attn) or bool(use_mps_attn)), \
            'pass either `flash` or `attn_backend`/`use_flex_attn`/`use_triton_attn`/`use_mps_attn`, not both'
        attn_backend = 'flash' if flash else 'default'

    if exists(attn_backend):
        assert attn_backend in ('default', 'flex', 'triton', 'mps', 'flash'), \
            f'unknown attn_backend {attn_backend!r}, expected "default", "flex", "triton", "mps", or "flash"'
        assert not (bool(use_flex_attn) or bool(use_triton_attn) or bool(use_mps_attn)), \
            'pass either `attn_backend` or `use_flex_attn`/`use_triton_attn`/`use_mps_attn`, not both'
        if attn_backend == 'flash':
            use_flex, use_triton, use_mps = _auto_flash_flags()
        else:
            use_flex, use_triton, use_mps = (attn_backend == 'flex'), (attn_backend == 'triton'), (attn_backend == 'mps')
    else:
        explicit_flex, explicit_triton, explicit_mps = bool(use_flex_attn), bool(use_triton_attn), bool(use_mps_attn)
        assert not (explicit_flex and (explicit_triton or explicit_mps)), 'cannot enable `use_flex_attn` alongside `use_triton_attn` or `use_mps_attn`'
        if explicit_flex:
            use_flex, use_triton, use_mps = True, False, False
        elif explicit_triton or explicit_mps:
            use_flex, use_triton, use_mps = False, explicit_triton, explicit_mps
        else:
            auto_flex, auto_triton, auto_mps = _auto_flash_flags()
            use_flex = default(use_flex_attn, auto_flex)
            use_triton = default(use_triton_attn, auto_triton)
            use_mps = default(use_mps_attn, auto_mps)

    assert not (use_flex and not exists(flex_attention)), 'flex attention is only available on torch 2.5.0 (nightly) onwards'
    assert not (use_triton and not HAS_TRITON), 'triton is required when `use_triton_attn = True`'
    assert not (use_mps and not is_mps_transfusion_available()), 'MPS with torch.mps.compile_shader is required when `use_mps_attn = True`'
    return use_flex, use_triton, use_mps

def _pick_fused_qk_rope(x: Tensor, dh: int, dtype: torch.dtype):
    if can_use_triton_qk_rope(x, dh, dtype):
        return triton_qk_rmsnorm_rope
    if can_use_mps_qk_rope(x, dh, dtype):
        return mps_qk_rmsnorm_rope
    return None

def _pick_fused_rope(q: Tensor, k: Tensor):
    if k.dtype != q.dtype:
        return None
    if can_use_triton_qk_rope(q, q.shape[-1]):
        return triton_rope_qk
    if can_use_mps_qk_rope(q, q.shape[-1]):
        return mps_rope_qk
    return None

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

    def _project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        lead = x.shape[:-1]
        q, k = self.to_qk(x).view(*lead, 2, self.heads, self.dim_head).unbind(dim = -3)
        if self.qk_rmsnorm:
            q, k = self.q_norm(q), self.k_norm(k)
        v = self.to_v(x).view(*lead, self.heads, self.dim_head)
        return q, k, v

    def qkv_tuple(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = self._project_qkv(x)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def qkv_tuple_fused_cs(self, x: Tensor, cos_flat: Tensor | None, sin_flat: Tensor | None, qk_rope_fn) -> tuple[Tensor, Tensor, Tensor]:
        b, n, _ = x.shape
        q_g = (self.q_norm.gamma + self.q_norm.init_scale) if self.qk_rmsnorm else None
        k_g = (self.k_norm.gamma + self.k_norm.init_scale) if self.qk_rmsnorm else None
        eps = self.q_norm.eps if self.qk_rmsnorm else 1e-6
        q, k = qk_rope_fn(self.to_qk(x), q_g, k_g, cos_flat, sin_flat, heads = self.heads, dim_head = self.dim_head, eps = eps)
        v = self.to_v(x).view(b, n, self.heads, self.dim_head).transpose(1, 2)
        return q, k, v

    def qkv_tuple_fused(self, x: Tensor, rot: _RotaryCache | None, qk_rope_fn) -> tuple[Tensor, Tensor, Tensor]:
        cos, sin = (rot.cos_flat, rot.sin_flat) if exists(rot) else (None, None)
        return self.qkv_tuple_fused_cs(x, cos, sin, qk_rope_fn)

    def forward(self, x: Tensor, *, mode: Literal['qkv', 'gates', 'val_res', 'out'] = 'qkv') -> Tensor:
        if mode == 'qkv':
            return stack(self._project_qkv(x), dim = -3)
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
        use_flex_attn: bool | None = None,
        use_triton_attn: bool | None = None,
        use_mps_attn: bool | None = None,
        attn_backend: AttnBackend | None = None,
        flash: bool | None = None,
        gate_values = True,
        laser = False,
        laser_softclamp_value = 15.,
        learned_value_residual_mix = False,
        qk_rmsnorm = True,
        num_experts: int = 1
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.gate_values = gate_values
        self.learned_value_residual_mix = learned_value_residual_mix

        use_flex_attn, use_triton_attn, use_mps_attn = resolve_attn_backend(attn_backend, use_flex_attn, use_triton_attn, use_mps_attn, flash = flash)
        self.use_flex_attn = use_flex_attn
        self.use_triton_attn = use_triton_attn
        self.use_mps_attn = use_mps_attn

        self.experts = ModuleList([
            AttnExpert(dim, dim_head, heads, gate_values = gate_values, learned_value_residual_mix = learned_value_residual_mix, qk_rmsnorm = qk_rmsnorm)
            for _ in range(num_experts)
        ])

        has_softcap = exists(softcap_value) and softcap_value > 0.
        self.softcap_value = softcap_value
        if has_softcap and float(softcap_value).is_integer():
            self._softcap_score_mod = softcap_score_mod(int(softcap_value))
            self.register_buffer('_softcap_tensor', None, persistent = False)
        elif has_softcap:
            self._softcap_score_mod = None
            self.register_buffer('_softcap_tensor', tensor(float(softcap_value)), persistent = False)
        else:
            self._softcap_score_mod = None
            self.register_buffer('_softcap_tensor', None, persistent = False)
        self.laser = laser
        self.laser_softclamp_value = laser_softclamp_value
        self.dropout = nn.Dropout(dropout)

    def _attend_manual(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        attn_mask: Tensor | None = None,
        causal: bool = False,
        _causal_mask_2d: Tensor | None = None,
        dropout_p: float = 0.,
        has_softcap: bool = False,
        return_lse: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        sim = torch.matmul(q * self.scale, k.transpose(-2, -1))
        if has_softcap:
            sim = softclamp(sim, self.softcap_value)

        mask_value = max_neg_value(sim)
        valid_mask = None

        if causal:
            i, j = sim.shape[-2], sim.shape[-1]
            if i > 1:
                valid_mask = _causal_mask_2d if exists(_causal_mask_2d) else torch.ones((i, j), dtype = torch.bool, device = q.device).tril_(j - i)

        if exists(attn_mask):
            valid_mask = attn_mask if not exists(valid_mask) else (valid_mask & attn_mask)

        lse = None
        if exists(valid_mask):
            sim = sim.masked_fill(~valid_mask, mask_value)
            has_valid = valid_mask.any(dim = -1, keepdim = True)
            attn = torch.where(has_valid, sim.softmax(dim = -1), 0.)
            if return_lse:
                lse = torch.where(has_valid, torch.logsumexp(sim.float(), dim = -1, keepdim = True), float('-inf')).squeeze(-1)
        else:
            attn = sim.softmax(dim = -1)
            if return_lse:
                lse = torch.logsumexp(sim.float(), dim = -1)

        if dropout_p > 0.:
            attn = self.dropout(attn)

        out = torch.matmul(attn.float(), v) if self.laser else torch.matmul(attn, v)
        return (out, lse) if return_lse else out

    def _attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        attn_mask: Tensor | None = None,
        block_mask = None,
        attn_plan: TransfusionAttnPlan | None = None,
        causal: bool = False,
        _causal_mask_2d: Tensor | None = None,
        dropout_p: float = 0.,
        has_softcap: bool = False,
        is_decoding_with_cache: bool = False,
        return_lse: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        device, input_is_cuda, input_is_mps = q.device, q.is_cuda, (q.device.type == 'mps')

        if exists(attn_mask) and attn_mask.ndim == 3:
            attn_mask = attn_mask.unsqueeze(1)

        should_use_triton_attn = self.use_triton_attn and is_valid_triton_device(device) and can_use_triton_transfusion(q, k, v, dropout_p = dropout_p)
        should_use_mps_attn = self.use_mps_attn and input_is_mps and can_use_mps_transfusion(q, k, v, dropout_p = dropout_p)
        should_use_flex_attn = (
            self.use_flex_attn and input_is_cuda and not exists(attn_mask)
            and not is_decoding_with_cache and dropout_p == 0.
            and not (self.laser and q.dtype != v.dtype)
        )

        if should_use_triton_attn or should_use_mps_attn:
            flash_kw = dict(
                plan = attn_plan,
                causal = False if exists(attn_plan) else causal,
                attn_mask = None if exists(attn_plan) else attn_mask,
                scale = self.scale,
                softclamp_value = self.softcap_value if has_softcap else None,
                return_lse = return_lse
            )
            res = (
                triton_transfusion_attention(q, k, v, dropout_p = dropout_p, **flash_kw)
                if should_use_triton_attn else
                mps_transfusion_attention(q, k, v, **flash_kw)
            )
            if return_lse:
                out, lse_log2 = res
                return out, _log2_lse_to_ln(lse_log2)
            return res

        if exists(attn_plan):
            raise AssertionError('attn_plan requires triton or mps attention backend')

        if should_use_flex_attn:
            assert not causal, 'causal mask should be constructed in transformer'

            flex_attn_kwargs = dict(block_mask = block_mask, return_lse = return_lse)

            if has_softcap:
                if exists(self._softcap_score_mod):
                    score_mod = self._softcap_score_mod
                else:
                    cap = self._softcap_tensor
                    score_mod = lambda score, b, h, q_idx, kv_idx: torch.tanh(score / cap) * cap
                flex_attn_kwargs.update(score_mod = score_mod)

            return flex_attention(q, k, v, **flex_attn_kwargs)

        if not has_softcap and not self.laser and not return_lse:
            i, j = q.shape[-2], k.shape[-2]
            is_causal = causal and not exists(attn_mask) and i == j

            if causal and not is_causal and i > 1:
                causal_mask = _causal_mask_2d if exists(_causal_mask_2d) else torch.ones((i, j), dtype = torch.bool, device = device).tril_(j - i)
                attn_mask = (attn_mask & causal_mask) if exists(attn_mask) else causal_mask

            return F.scaled_dot_product_attention(
                q, k, v,
                attn_mask = attn_mask,
                dropout_p = dropout_p,
                is_causal = is_causal
            )

        return self._attend_manual(
            q, k, v,
            attn_mask = attn_mask,
            causal = causal,
            _causal_mask_2d = _causal_mask_2d,
            dropout_p = dropout_p,
            has_softcap = has_softcap,
            return_lse = return_lse
        )

    def _attend_from_qkv(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        b: int,
        n: int,
        device: torch.device,
        rot: _RotaryCache | tuple[Tensor, ...] | None,
        used_fused_rope: bool = False,
        raw_mix: Tensor | None = None,
        value_residual: Tensor | None = None,
        attn_mask: Tensor | None = None,
        block_mask = None,
        attn_plan: TransfusionAttnPlan | None = None,
        causal: bool = False,
        cache: Tensor | None = None,
        return_kv_cache: bool = False,
        _causal_mask_2d: Tensor | None = None,
        _kv_workspace: tuple[Tensor, int] | None = None,
        _no_pos_plan: _NoPosPlan | None = None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        is_decoding_with_cache = exists(cache) or exists(_kv_workspace)
        dropout_p = self.dropout.p if self.dropout.training else 0.

        if is_decoding_with_cache and not exists(attn_mask) and not exists(attn_plan):
            block_mask = attn_mask = attn_plan = None

        assert not (exists(block_mask) and exists(attn_mask))
        assert not (exists(attn_plan) and exists(attn_mask))
        assert not (exists(attn_plan) and exists(block_mask))
        assert not (not self.use_flex_attn and exists(block_mask)), 'you cannot pass in the `block_mask` if `use_flex_attn` was not set to be `True`'
        assert not (not (self.use_triton_attn or self.use_mps_attn) and exists(attn_plan)), 'you cannot pass in `attn_plan` unless `use_triton_attn` or `use_mps_attn` is enabled'

        has_no_pos = exists(_no_pos_plan) and exists(rot)
        has_no_pos_q = has_no_pos and (_no_pos_plan.mode != 'keys')
        has_no_pos_k = has_no_pos and exists(_no_pos_plan.k_gather_idx)

        # value residual

        orig_v = v

        if exists(value_residual):
            if exists(raw_mix):
                mix = raw_mix.transpose(1, 2).unsqueeze(-1)
            else:
                mix = 0.5
            v = v * mix + value_residual * (1. - mix)

        # rotary embeddings (keeping unrotated q_raw / k_raw whenever any query attends without position)

        def rotate_qk(q_in: Tensor, k_in: Tensor) -> tuple[Tensor, Tensor]:
            can_fuse = isinstance(rot, _RotaryCache) and rot.supports_fused(b, q_in.shape[-2], q_in.shape[-1], device)
            fused_fn = _pick_fused_rope(q_in, k_in) if can_fuse else None
            if exists(fused_fn):
                qo, ko = fused_fn(q_in, k_in, rot.cos_flat, rot.sin_flat)
                return (qo.to(v.dtype), ko.to(v.dtype)) if qo.dtype != v.dtype else (qo, ko)
            return _apply_rotary_cos_sin(rot, q_in, v.dtype), _apply_rotary_cos_sin(rot, k_in, v.dtype)

        def unrotate_prefix(k_pre: Tensor) -> Tensor:
            return _apply_rotary_cos_sin(_no_pos_plan.prefix_rot, k_pre.to(k_raw.dtype), k_raw.dtype, inverse = True)

        q_raw = k_raw = None
        need_rot_qk = not has_no_pos or (_no_pos_plan.mode != 'all') or return_kv_cache or exists(_kv_workspace)

        if has_no_pos:
            q_raw, k_raw = q, k
            if need_rot_qk:
                q, k = rotate_qk(q_raw, k_raw)
            if q_raw.dtype != v.dtype or k_raw.dtype != v.dtype:
                q_raw, k_raw = q_raw.to(v.dtype), k_raw.to(v.dtype)
            if need_rot_qk and has_no_pos_k and exists(_no_pos_plan.k_step_mask):
                k = torch.where(_no_pos_plan.k_step_mask, k_raw, k)
        elif exists(rot) and not used_fused_rope:
            q, k = rotate_qk(q, k)
        elif q.dtype != v.dtype or k.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)

        # handle cache or preallocated no-grad KV workspace

        if exists(_kv_workspace):
            workspace_buf, prefix_len = _kv_workspace
            k_raw_pre = unrotate_prefix(workspace_buf[0, :, :, :prefix_len]) if (has_no_pos_q and prefix_len > 0) else None
            end_len = prefix_len + k.shape[-2]
            workspace_buf[0, :, :, prefix_len:end_len].copy_(k)
            workspace_buf[1, :, :, prefix_len:end_len].copy_(v)
            k, v = workspace_buf[0, :, :, :end_len], workspace_buf[1, :, :, :end_len]
            q = q.to(k.dtype)
            if has_no_pos:
                q_raw = q_raw.to(k.dtype)
            if has_no_pos_q:
                k_raw = (cat((k_raw_pre, k_raw), dim = -2) if exists(k_raw_pre) else k_raw).to(k.dtype)
        elif exists(cache):
            cached_k, cached_v = cache
            if has_no_pos_q and cached_k.shape[-2] > 0:
                k_raw = cat((unrotate_prefix(cached_k), k_raw), dim = -2)
            if need_rot_qk:
                k = cat((cached_k.to(k.dtype), k), dim = -2)
            v = cat((cached_v.to(v.dtype), v), dim = -2)

        # maybe kv cache

        kv_cache = stack((k, v)) if return_kv_cache else None

        # laser attention (float32 to avoid fp16 exp(15) overflow & eps underflow)

        orig_v_dtype = v.dtype
        if self.laser:
            v = softclamp(v.float(), self.laser_softclamp_value).exp()

        has_softcap = exists(self.softcap_value) and self.softcap_value > 0.
        attend = partial(
            self._attend,
            dropout_p = dropout_p,
            has_softcap = has_softcap,
            is_decoding_with_cache = is_decoding_with_cache
        )
        base_kw = dict(
            attn_mask = attn_mask,
            block_mask = block_mask,
            attn_plan = attn_plan,
            causal = causal,
            _causal_mask_2d = _causal_mask_2d
        )

        def expand_idx(idx: Tensor, target: Tensor) -> Tensor:
            return rearrange(idx, 'b m -> b 1 m 1').expand(-1, target.shape[1], -1, target.shape[-1])

        def attend_pos(q_in: Tensor, q_raw_in: Tensor, pos_kw: dict) -> Tensor:
            if not has_no_pos_k:
                return attend(q_in, k, v, **pos_kw)
            o1, lse1 = attend(q_in, k, v, return_lse = True, **pos_kw)
            k_np = k.gather(2, expand_idx(_no_pos_plan.k_gather_idx, k))
            v_np = v.gather(2, expand_idx(_no_pos_plan.k_gather_idx, v))
            o2, lse2 = self._attend_manual(
                q_raw_in, k_np, v_np,
                attn_mask = _no_pos_plan.nopos_k_mask,
                dropout_p = dropout_p,
                has_softcap = has_softcap,
                return_lse = True
            )
            return _merge_attn_lse(o1, lse1, o2, lse2)

        if not has_no_pos:
            out = attend(q, k, v, **base_kw)
        elif _no_pos_plan.mode == 'all':
            out = attend(q_raw, k_raw, v, **base_kw)
        elif _no_pos_plan.mode == 'keys':
            out = attend_pos(q, q_raw, _no_pos_plan.pos_attn_kwargs)
        elif _no_pos_plan.mode == 'suffix':
            s = _no_pos_plan.split_idx
            out = cat((
                attend_pos(q[:, :, :s], q_raw[:, :, :s], _no_pos_plan.pos_attn_kwargs),
                attend(q_raw[:, :, s:], k_raw, v, **_no_pos_plan.nopos_attn_kwargs)
            ), dim = -2)
        else:
            out_pos = attend_pos(q, q_raw, _no_pos_plan.pos_attn_kwargs)
            q_np = q_raw.gather(2, expand_idx(_no_pos_plan.gather_idx, q_raw))
            out_np = attend(q_np, k_raw, v, **_no_pos_plan.nopos_attn_kwargs)

            out_buf = out_pos.new_zeros((b, out_pos.shape[1], n + 1, out_pos.shape[-1]))
            out_buf = out_buf.scatter(2, expand_idx(_no_pos_plan.scatter_idx, out_np), out_np)
            out = torch.where(_no_pos_plan.no_pos_mask, out_buf[:, :, :n], out_pos)

        # laser attention

        if self.laser:
            out = log(out).to(orig_v_dtype)

        return out, orig_v, kv_cache

    def _forward_expert_chunks(
        self,
        x_c: list[Tensor] | tuple[Tensor, ...],
        route: ExpertRoute,
        *,
        pre_norms: ModuleList | None = None,
        post_norms: ModuleList | None = None,
        cond_c: tuple[Tensor | None, ...] | None = None,
        mod_c: tuple[Tensor | None, ...] | None = None,
        slot_c: tuple[ResolvedSlotCond | None, ...] | None = None,
        modality_only: bool = False,
        attn_mask: Tensor | None = None,
        rotary_emb: Tensor | _RotaryCache | tuple[Tensor, ...] | None = None,
        cache: Tensor | None = None,
        causal: bool = False,
        block_mask = None,
        attn_plan: TransfusionAttnPlan | None = None,
        return_kv_cache: bool = False,
        return_values: bool = False,
        value_residual: Tensor | None = None,
        _causal_mask_2d: Tensor | None = None,
        _kv_workspace: tuple[Tensor, int] | None = None,
        _no_pos_plan: _NoPosPlan | None = None,
        _expert_rot_chunks: tuple[tuple[Tensor, Tensor], ...] | None = None
    ) -> tuple[list[Tensor], Tensor, Tensor | None]:
        b, n = route.batch_shape
        device = x_c[0].device
        rot = None
        if exists(rotary_emb):
            rot = rotary_emb if isinstance(rotary_emb, (_RotaryCache, tuple)) else _precompute_rotary(rotary_emb, n)

        has_no_pos = exists(_no_pos_plan) and exists(rot)
        eff_dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x_c[0].dtype
        fused_qk_fn = None
        if route.uniform and not has_no_pos:
            rot_ok = not exists(rot) or (isinstance(rot, _RotaryCache) and rot.supports_fused(b, n, self.dim_head, device))
            if rot_ok:
                fused_qk_fn = _pick_fused_qk_rope(x_c[0], self.dim_head, eff_dtype)

        need_mix = exists(value_residual) and self.learned_value_residual_mix
        gate_outs: list[Tensor] | None = [] if self.gate_values else None
        mix_outs: list[Tensor] | None = [] if need_mix else None
        used_fused_rope = False
        is_ada_pre = bool(pre_norms) and isinstance(pre_norms[0], AdaNorm)

        def apply_pre(i: int, idx: int) -> Tensor:
            if not exists(pre_norms):
                return x_c[i]
            norm = pre_norms[idx]
            return norm(x_c[i], cond_c[i], mod_c[i], mode = 'pre', modality_only = modality_only, _slot_cond = slot_c[i]) if is_ada_pre else norm(x_c[i])

        if exists(fused_qk_fn):
            rot_chunks = _expert_rot_chunks
            if not exists(rot_chunks) and exists(rot):
                cos_c, sin_c = route.split(rot.cos_flat), route.split(rot.sin_flat)
                rot_chunks = tuple((c.contiguous(), s.contiguous()) for c, s in zip(cos_c, sin_c))
            used_fused_rope = exists(rot)
            qs, ks, vs = [], [], []
            for i, (idx, _) in enumerate(route.active):
                h = apply_pre(i, idx)
                exp = self.experts[idx]
                cos_i, sin_i = rot_chunks[i] if exists(rot_chunks) else (None, None)
                qi, ki, vi = exp.qkv_tuple_fused_cs(h, cos_i, sin_i, fused_qk_fn)
                qs.append(qi)
                ks.append(ki)
                vs.append(vi)
                if self.gate_values:
                    gate_outs.append(exp.to_gates(h))
                if need_mix:
                    mix_outs.append(exp.to_learned_value_residual(h))

            q_cat, k_cat, v_cat = cat(qs, dim = 2), cat(ks, dim = 2), cat(vs, dim = 2)
            if route.is_sorted:
                q, k, v = q_cat, k_cat, v_cat
            else:
                q = _bijection_index_select(q_cat, 2, route.inv_order, route.order)
                k = _bijection_index_select(k_cat, 2, route.inv_order, route.order)
                v = _bijection_index_select(v_cat, 2, route.inv_order, route.order)
        else:
            qkv_outs: list[Tensor] = []
            for i, (idx, _) in enumerate(route.active):
                h = apply_pre(i, idx)
                exp = self.experts[idx]
                qkv_outs.append(stack(exp._project_qkv(h), dim = -3))
                if self.gate_values:
                    gate_outs.append(exp.to_gates(h))
                if need_mix:
                    mix_outs.append(exp.to_learned_value_residual(h))

            qkv = route.merge(qkv_outs)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim = 0)

        raw_mix = route.merge(mix_outs) if need_mix else None

        out_bhnd, orig_v, kv_cache = self._attend_from_qkv(
            q, k, v,
            b = b, n = n, device = device, rot = rot, used_fused_rope = used_fused_rope,
            raw_mix = raw_mix, value_residual = value_residual,
            attn_mask = attn_mask, block_mask = block_mask, attn_plan = attn_plan,
            causal = causal, cache = cache, return_kv_cache = return_kv_cache,
            _causal_mask_2d = _causal_mask_2d, _kv_workspace = _kv_workspace, _no_pos_plan = _no_pos_plan
        )

        out_seq = out_bhnd.transpose(1, 2).reshape(b, n, self.heads * self.dim_head)
        out_chunks = route.split(out_seq)
        out_c: list[Tensor] = []

        for i, (idx, _) in enumerate(route.active):
            oc = out_chunks[i]
            if self.gate_values:
                oc = (oc.view(*oc.shape[:-1], self.heads, self.dim_head) * gate_outs[i].unsqueeze(-1).sigmoid()).reshape_as(oc)
            y = self.experts[idx].to_out(oc)
            if exists(post_norms):
                y = post_norms[idx](y, cond_c[i], mod_c[i], mode = 'post', modality_only = modality_only, _slot_cond = slot_c[i])
            out_c.append(y)

        return out_c, orig_v, kv_cache

    def forward(
        self,
        x,
        attn_mask: Tensor | None = None, # for manual masking
        rotary_emb: Tensor | _RotaryCache | tuple[Tensor, ...] | None = None,
        cache: Tensor | None = None,
        causal = False,
        block_mask = None, # only passed in for flex attention
        attn_plan: TransfusionAttnPlan | None = None, # block-sparse plan for triton transfusion attention
        return_kv_cache = False,
        return_values = False,
        value_residual: Tensor | None = None,
        expert_ids: ExpertRoute | Int['b n'] | None = None,
        _causal_mask_2d: Tensor | None = None,
        _kv_workspace: tuple[Tensor, int] | None = None,
        _no_pos_plan: _NoPosPlan | None = None
    ):
        device = x.device
        b, n, _ = x.shape

        route = None
        single_expert = None
        if len(self.experts) == 1 or not exists(expert_ids):
            single_expert = self.experts[0]
        else:
            route = expert_ids if isinstance(expert_ids, ExpertRoute) else build_expert_route(expert_ids, len(self.experts))
            if not exists(route):
                single_expert = self.experts[0]
            elif exists(route.single):
                single_expert = self.experts[route.single]

        if not exists(single_expert):
            out_c, orig_v, kv_cache = self._forward_expert_chunks(
                route.split(x), route,
                attn_mask = attn_mask, rotary_emb = rotary_emb, cache = cache, causal = causal,
                block_mask = block_mask, attn_plan = attn_plan, return_kv_cache = return_kv_cache,
                return_values = return_values, value_residual = value_residual,
                _causal_mask_2d = _causal_mask_2d, _kv_workspace = _kv_workspace, _no_pos_plan = _no_pos_plan
            )
            out: Any = route.merge(out_c)
            if return_values:
                out = (out, orig_v)
            return (out, kv_cache) if return_kv_cache else out

        rot = None
        if exists(rotary_emb):
            rot = rotary_emb if isinstance(rotary_emb, (_RotaryCache, tuple)) else _precompute_rotary(rotary_emb, n)

        has_no_pos = exists(_no_pos_plan) and exists(rot)
        used_fused_rope = False
        dh = single_expert.dim_head
        eff_dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
        fused_rot = None if has_no_pos else rot
        rot_ok = not exists(fused_rot) or (isinstance(fused_rot, _RotaryCache) and fused_rot.supports_fused(b, n, dh, device))
        fused_qk_fn = _pick_fused_qk_rope(x, dh, eff_dtype) if rot_ok else None
        if exists(fused_qk_fn):
            q, k, v = single_expert.qkv_tuple_fused(x, fused_rot, fused_qk_fn)
            used_fused_rope = exists(fused_rot)
        else:
            q, k, v = single_expert.qkv_tuple(x)

        raw_mix = single_expert(x, mode = 'val_res') if (exists(value_residual) and self.learned_value_residual_mix) else None

        out, orig_v, kv_cache = self._attend_from_qkv(
            q, k, v,
            b = b, n = n, device = device, rot = rot, used_fused_rope = used_fused_rope,
            raw_mix = raw_mix, value_residual = value_residual,
            attn_mask = attn_mask, block_mask = block_mask, attn_plan = attn_plan,
            causal = causal, cache = cache, return_kv_cache = return_kv_cache,
            _causal_mask_2d = _causal_mask_2d, _kv_workspace = _kv_workspace, _no_pos_plan = _no_pos_plan
        )

        if self.gate_values:
            raw_gates = single_expert(x, mode = 'gates')
            out = out * raw_gates.transpose(1, 2).unsqueeze(-1).sigmoid()

        out = out.transpose(1, 2).reshape(b, n, out.shape[1] * out.shape[-1])
        out = single_expert(out, mode = 'out')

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
        ff_dim_inner: int | None = None,
        ff_swiglu: bool = False,
        attn_kwargs: dict = dict(),
        ff_kwargs: dict = dict(),
        attn_laser = False,
        unet_skips = True,
        use_flex_attn: bool | None = None,
        use_triton_attn: bool | None = None,
        use_mps_attn: bool | None = None,
        attn_backend: AttnBackend | None = None,
        flash: bool | None = None,
        qk_rmsnorm = True,
        use_value_residual = False,
        use_ada_norm: bool = True,
        use_attn_res: bool = True,
        attn_res_heads: int = 1,
        num_experts: int = 1
    ):
        super().__init__()

        assert depth > 0, '`depth` must be > 0'
        assert num_experts >= 1, '`num_experts` must be >= 1'
        if use_attn_res:
            assert attn_res_heads >= 1 and divisible_by(dim, attn_res_heads), '`dim` must be divisible by `attn_res_heads`'
        use_flex_attn, use_triton_attn, use_mps_attn = resolve_attn_backend(attn_backend, use_flex_attn, use_triton_attn, use_mps_attn, flash = flash)
        self.use_flex_attn = use_flex_attn
        self.use_triton_attn = use_triton_attn
        self.use_mps_attn = use_mps_attn
        self.use_value_residual = use_value_residual
        self.use_ada_norm = use_ada_norm
        self.use_attn_res = use_attn_res
        self.unet_skips = unet_skips
        self.num_experts = num_experts

        self.dim = dim
        self.depth = depth
        self.dim_head = dim_head

        self.to_time_cond = nn.Sequential(
            RandomFourierEmbed(dim),
            Linear(dim + 1, dim * 4),
            nn.SiLU()
        ) if use_ada_norm else None

        # layers

        layers = ModuleList([])

        for ind in range(depth):
            is_first = ind == 0

            is_latter_half = ind >= (depth / 2)

            skip_proj = ModuleList([Linear(dim * 2, dim, bias = False) for _ in range(num_experts)]) if is_latter_half and unet_skips else None

            attn = Attention(dim = dim, dim_head = dim_head, heads = heads, dropout = dropout, use_flex_attn = use_flex_attn, use_triton_attn = use_triton_attn, use_mps_attn = use_mps_attn, learned_value_residual_mix = not is_first and use_value_residual, laser = attn_laser, qk_rmsnorm = qk_rmsnorm, num_experts = num_experts, **attn_kwargs)

            ff = FeedForward(dim = dim, expansion_factor = ff_expansion_factor, num_experts = num_experts, **{'dropout': dropout, 'swiglu': ff_swiglu, 'dim_inner': ff_dim_inner, **ff_kwargs})

            wrap = (
                partial(AdaptiveWrapper, dim = dim, dim_cond = dim * 4, num_experts = num_experts)
                if use_ada_norm else
                partial(RMSNormWrapper, dim = dim, num_experts = num_experts)
            )

            attn = wrap(attn)
            ff = wrap(ff)

            attn_res = ModuleList([AttentionResidual(dim = dim, heads = attn_res_heads) for _ in range(num_experts)]) if use_attn_res else None

            layers.append(ModuleList([skip_proj, attn, ff, attn_res]))

        self.layers = layers
        self.norm = ModuleList([RMSNorm(dim) for _ in range(num_experts)])
        self.has_laser = attn_laser

    def expert_parameters(self, *expert_ids: int) -> list[nn.Parameter]:
        assert len(expert_ids) > 0, 'pass at least one expert id to `expert_parameters`'
        assert all(isinstance(eid, int) and not isinstance(eid, bool) and 0 <= eid < self.num_experts for eid in expert_ids), (
            f'expert ids must be ints in [0, {self.num_experts}), received {expert_ids!r}'
        )

        target_ids = set(expert_ids)
        mods: list[Module | None] = [self.to_time_cond] if 0 in target_ids else []

        for eid in target_ids:
            for skip_proj, attn, ff, attn_res in self.layers:
                mods.extend((
                    skip_proj[eid] if exists(skip_proj) else None,
                    (attn.ada_norms if self.use_ada_norm else attn.norms)[eid],
                    attn.fn.experts[eid],
                    (ff.ada_norms if self.use_ada_norm else ff.norms)[eid],
                    ff.fn.experts[eid],
                    attn_res[eid] if exists(attn_res) else None,
                ))
            mods.append(self.norm[eid])

        pids = {id(p) for mod in mods if exists(mod) for p in mod.parameters()}
        return [p for p in self.parameters() if id(p) in pids]

    def _effective_dtype(self, t: Tensor) -> torch.dtype:
        return torch.get_autocast_dtype(t.device.type) if torch.is_autocast_enabled(t.device.type) else t.dtype

    def _has_mixed_laser_dtype(self, t: Tensor) -> bool:
        return self.has_laser and self._effective_dtype(t) != torch.float32

    def _active_attn_dropouts(self) -> list[float]:
        return [layer[1].fn.dropout.p for layer in self.layers if layer[1].fn.dropout.training and layer[1].fn.dropout.p > 0.]

    def uses_flex_attn(self, t: Tensor) -> bool:
        return t.is_cuda and self.use_flex_attn and not self._has_mixed_laser_dtype(t) and not self._active_attn_dropouts()

    def uses_custom_attn_plan(self, t: Tensor) -> bool:
        if not (self.use_triton_attn or self.use_mps_attn) or not (1 <= self.dim_head <= 256) or self._has_mixed_laser_dtype(t):
            return False

        device = t.device
        dtype = self._effective_dtype(t)
        dropouts = self._active_attn_dropouts()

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
            and not dropouts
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
        return_intermediates = False,
        stop_at_layer: int | None = None,
        expert_ids: ExpertRoute | Int['b _'] | None = None,
        _kv_workspace: tuple[Tensor, int] | None = None,
        slot_time_cond: SlotTimeCond | None = None,
        no_pos_queries: Bool['b _'] | None = None,
        no_pos_keys: Bool['b _'] | None = None,
        prefix_rotary_emb: Tensor | None = None,
        _no_pos_queries_cpu: Tensor | None = None,
        _no_pos_keys_cpu: Tensor | None = None,
        _chunk_meta_for_no_pos: tuple[Tensor, Tensor, Tensor, int] | None = None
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
            if exists(no_pos_queries) and no_pos_queries.shape[-1] > decode_length:
                no_pos_queries = no_pos_queries[..., -decode_length:]
            if exists(_no_pos_queries_cpu) and _no_pos_queries_cpu.shape[-1] > decode_length:
                _no_pos_queries_cpu = _no_pos_queries_cpu[..., -decode_length:]

        # handle time

        cond = None
        resolved_slot_cond = None
        if self.use_ada_norm:
            use_slot_cond = (
                exists(slot_time_cond)
                and not modality_only
                and (not is_decoding_with_cache or slot_time_cond.layout.total_len == x.shape[1])
            )

            if use_slot_cond:
                resolved_slot_cond = resolve_slot_time_cond(slot_time_cond, self.to_time_cond)
            elif exists(times):
                if times.ndim == 0:
                    times = times.reshape(1, 1)

                cond = self.to_time_cond(times)
        else:
            has_active_time = (
                (exists(slot_time_cond) and slot_time_cond.compact_times.numel() > 0)
                or (
                    exists(times) and times.numel() > 0 and (
                        modality_only
                        or not exists(is_any_modality)
                        or is_any_modality is True
                        or (is_tensor(is_any_modality) and bool(is_any_modality.any().item()))
                    )
                )
            )
            assert not has_active_time, 'time conditioning (`times` / `slot_time_cond`) requires `use_ada_norm = True`'

        # create the specialized mask needed for autoregressive text + bidirectional flow attention

        attn_mask_kwargs = dict()

        if needs_masking:
            if causal_mask:
                if should_use_custom_plan:
                    attn_plan = TransfusionAttnPlan.causal()
                elif should_use_flex_attn:
                    bm_key = ('causal', device.type, device.index, seq_len)
                    def _build_causal_bm():
                        with cached_tensor_context():
                            return create_block_mask(causal, B = None, H = None, Q_LEN = seq_len, KV_LEN = seq_len, _compile = True, device = device)

                    block_mask = get_lru_cache(self, '_causal_block_mask_cache', max_size = 32).get_or_build(bm_key, _build_causal_bm)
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

        if attn_mask_kwargs.get('causal', False) and x.shape[1] > 1:
            q_len = x.shape[1]
            prefix_len = _kv_workspace[1] if exists(_kv_workspace) else (cache[0].shape[-2] if exists(cache) else 0)
            kv_len = prefix_len + q_len
            first_attn = self.layers[0][1].fn
            uses_manual = (exists(first_attn.softcap_value) and first_attn.softcap_value > 0.) or first_attn.laser
            if uses_manual or q_len != kv_len or exists(attn_mask):
                attn_mask_kwargs['_causal_mask_2d'] = torch.ones((q_len, kv_len), dtype = torch.bool, device = device).tril_(kv_len - q_len)

        if not exists(is_any_modality) and exists(modality_positions):
            if modality_positions.numel() == 0:
                is_any_modality = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)
            else:
                num_modalities = int(modality_positions[..., 0].amax().item()) + 1
                is_any_modality = modality_positions_to_is_modality_mask(seq_len, modality_positions, num_modalities = num_modalities).any(dim = 1).any(dim = 1)
            if is_decoding_with_cache and is_any_modality.shape[-1] > decode_length:
                is_any_modality = is_any_modality[..., -decode_length:]

        # precompute rotary cos/sin & optional position-free query plan once across all layers

        rotary_cos_sin = _precompute_rotary(rotary_emb, x.shape[1]) if exists(rotary_emb) else None
        prefix_len_for_no_pos = _kv_workspace[1] if exists(_kv_workspace) else (cache[0].shape[-2] if exists(cache) else 0)
        no_pos_plan = _build_no_pos_plan(
            no_pos_queries,
            _no_pos_queries_cpu,
            no_pos_keys,
            _no_pos_keys_cpu,
            batch = batch,
            seq_len = x.shape[1],
            prefix_len = prefix_len_for_no_pos,
            attn_mask_kwargs = attn_mask_kwargs,
            causal_mask = causal_mask,
            has_rotary = exists(rotary_cos_sin),
            prefix_rotary_emb = prefix_rotary_emb,
            chunk_meta = _chunk_meta_for_no_pos,
            device = device
        )

        # precompute zero-sync MoT expert routing plan once across all layers

        expert_route = build_expert_route(expert_ids, self.num_experts)

        # normalize & pre-split adaptive conditioning once for multi-expert MoT

        multi_expert = exists(expert_route) and not exists(expert_route.single)
        adaptive_kwargs = dict(expert_ids = expert_route)
        eff_mod_only = modality_only
        empty_chunks = (None,) * len(expert_route.active) if multi_expert else ()
        cond_c = mod_c = slot_c = empty_chunks

        if self.use_ada_norm:
            if exists(resolved_slot_cond):
                if multi_expert:
                    slot_c = split_slot_cond_for_experts(resolved_slot_cond, expert_route)
                    adaptive_kwargs['_slot_cond_chunks'] = slot_c
                else:
                    adaptive_kwargs['_slot_cond'] = resolved_slot_cond
            else:
                eff_cond, eff_is_mod, eff_mod_only = normalize_adaptive_cond(cond, is_any_modality, modality_only)
                adaptive_kwargs.update(cond = eff_cond, modality_only = eff_mod_only, is_any_modality = eff_is_mod)

                if multi_expert:
                    split_cond = eff_cond
                    if exists(split_cond) and split_cond.shape[:-1] != x.shape[:-1] and not expert_route.uniform:
                        split_cond = split_cond.expand(*x.shape[:-1], -1)
                    cond_c, mod_c = expert_route.split(split_cond), expert_route.split(eff_is_mod)
                    adaptive_kwargs.update(_cond_chunks = cond_c, _mod_chunks = mod_c)

        # handle cache / preallocated workspace

        iter_cache = iter(cache) if exists(cache) else None
        ws_tensor, ws_prefix = _kv_workspace if exists(_kv_workspace) else (None, 0)

        # transformer layers as usual, using mask from above

        value_residual = None
        new_cache = [] if return_kv_cache else None
        initial_embeds = x if return_intermediates else None
        layer_hiddens = [] if return_intermediates else None
        track_hiddens = self.use_attn_res or return_hiddens
        hiddens = [x] if track_hiddens else None

        if multi_expert:
            # keep residual stream in expert-bucketed order across the entire transformer depth:
            # only 1 merge (QKV into shared self-attention) + 1 split (attention output back to experts) per layer
            active = expert_route.active
            x_c = list(expert_route.split(x))
            skips_c: list[list[Tensor]] = []
            expert_hiddens = [[xc] for xc in x_c] if self.use_attn_res else None
            expert_inv_rms = [[_rms_inv(xc)] for xc in x_c] if self.use_attn_res else None

            expert_rot_chunks = None
            if (
                expert_route.uniform
                and not exists(no_pos_plan)
                and isinstance(rotary_cos_sin, _RotaryCache)
                and rotary_cos_sin.supports_fused(batch, x.shape[1], self.dim_head, device)
                and exists(_pick_fused_qk_rope(x, self.dim_head, self._effective_dtype(x)))
            ):
                cos_c, sin_c = expert_route.split(rotary_cos_sin.cos_flat), expert_route.split(rotary_cos_sin.sin_flat)
                expert_rot_chunks = tuple((c.contiguous(), s.contiguous()) for c, s in zip(cos_c, sin_c))

            for ind, (skip_proj, attn, ff, attn_res) in enumerate(self.layers):
                layer = ind + 1
                is_first_half = layer <= (depth // 2)
                is_later_half = not is_first_half

                if self.unet_skips and is_first_half:
                    skips_c.append(list(x_c))

                if is_later_half and exists(skip_proj):
                    skip_list = skips_c.pop()
                    x_c = [
                        skip_proj[idx](cat((xc, sc), dim = -1)) + xc
                        for (idx, _), xc, sc in zip(active, x_c, skip_list)
                    ]

                need_values = self.use_value_residual and ind == 0
                layer_ws = (ws_tensor[ind], ws_prefix) if exists(ws_tensor) else None

                attn_out_c, orig_v, kv_cache = attn.fn._forward_expert_chunks(
                    x_c, expert_route,
                    pre_norms = attn.ada_norms if self.use_ada_norm else attn.norms,
                    post_norms = attn.ada_norms if self.use_ada_norm else None,
                    cond_c = cond_c,
                    mod_c = mod_c,
                    slot_c = slot_c,
                    modality_only = eff_mod_only,
                    rotary_emb = rotary_cos_sin,
                    cache = next(iter_cache, None) if exists(iter_cache) else None,
                    return_kv_cache = return_kv_cache,
                    return_values = need_values,
                    value_residual = value_residual,
                    _kv_workspace = layer_ws,
                    _no_pos_plan = no_pos_plan,
                    _expert_rot_chunks = expert_rot_chunks,
                    **attn_mask_kwargs
                )

                if return_kv_cache:
                    new_cache.append(kv_cache)

                if need_values:
                    value_residual = orig_v

                for i, (idx, _) in enumerate(active):
                    xc = x_c[i] + attn_out_c[i]
                    if self.use_ada_norm:
                        ff_norm = ff.ada_norms[idx]
                        h_ff = ff_norm(xc, cond_c[i], mod_c[i], mode = 'pre', modality_only = eff_mod_only, _slot_cond = slot_c[i])
                        h_ff = ff.fn.experts[idx](h_ff)
                        x_c[i] = xc + ff_norm(h_ff, cond_c[i], mod_c[i], mode = 'post', modality_only = eff_mod_only, _slot_cond = slot_c[i])
                    else:
                        x_c[i] = xc + ff.fn.experts[idx](ff.norms[idx](xc))

                if return_hiddens and (early_stop or ind < active_layers - 1):
                    hiddens.append(expert_route.merge(x_c))

                if early_stop and ind == stop_at_layer:
                    if return_intermediates:
                        layer_hiddens.append(expert_route.merge(x_c))
                    break

                if exists(attn_res):
                    for i, (idx, _) in enumerate(active):
                        expert_hiddens[i].append(x_c[i])
                        expert_inv_rms[i].append(_rms_inv(x_c[i]))
                        x_c[i] = attn_res[idx].forward_fast(expert_hiddens[i], expert_inv_rms[i])

                if return_intermediates:
                    layer_hiddens.append(expert_route.merge(x_c))

            if not early_stop:
                assert len(skips_c) == 0
                x_c = [self.norm[idx](xc) for (idx, _), xc in zip(active, x_c)]

            out = expert_route.merge(x_c)
            if return_hiddens and not early_stop:
                hiddens.append(out)
        else:
            skips = []
            inv_rms_list = [_rms_inv(x)] if self.use_attn_res else None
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
                    x = skip_proj[single_expert_idx](x) + residual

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
                    _no_pos_plan = no_pos_plan,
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

                if track_hiddens:
                    hiddens.append(x)

                if early_stop and ind == stop_at_layer:
                    if return_intermediates:
                        layer_hiddens.append(x)
                    break

                if exists(attn_res):
                    inv_rms = _rms_inv(x)
                    inv_rms_list.append(inv_rms)
                    x = attn_res[single_expert_idx].forward_fast(hiddens, inv_rms_list)

                if return_intermediates:
                    layer_hiddens.append(x)

            if not early_stop:
                assert len(skips) == 0
                x = self.norm[single_expert_idx](x)
                if track_hiddens:
                    hiddens[-1] = x

            out = x

        if return_hiddens:
            hiddens = hiddens[1:]

        intermediates = LayerIntermediates(
            hiddens = layer_hiddens,
            last_hidden = None if early_stop else out,
            initial_embeds = initial_embeds
        ) if return_intermediates else None

        return pack_optional(
            out,
            (return_hiddens, hiddens),
            (return_kv_cache, stack(new_cache) if return_kv_cache else None),
            (return_intermediates, intermediates)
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
    no_pos_q: Tensor
    no_pos_k: Tensor
    metas: list[ChunkMeta]
    rot_ends: list[int]
    p_chunks: list[tuple[int, ModalityKey, int, Tensor | None]]
    c_token_locs: list[tuple[int, int, int, ModalityKey]]
    num_cont: int
    next_rot: int
    open_discrete: tuple[ModalityKey, tuple[int, ...] | None, int] | None = None
    p_fixed_starts: dict[int, int] | None = None
    expert_ids_cpu: Tensor | None = None
    slot_spans: tuple[tuple[int, int, float | Tensor], ...] | None = None
    has_no_pos_q: bool = False
    has_no_pos_k: bool = False
    has_pad_roles: bool = False
    forced_tail_len: int = 0
    pre_forced_rot: int | None = None
    last_chunk_id: int | None = None
    last_token_id: int | None = None

class _ChunkedRow(NamedTuple):
    tokens: Tensor
    times: Tensor
    is_mod: Tensor
    rot_pos: Tensor
    chunk_ids: Tensor
    roles: Tensor
    expert_ids: Tensor
    no_pos_q: Tensor
    no_pos_k: Tensor
    chunk_attn: Tensor
    prefix: PrefilledContext | None = None
    expert_ids_cpu: Tensor | None = None
    slot_spans: tuple[tuple[int, int, float | Tensor], ...] | None = None
    has_no_pos_q: bool = False
    has_no_pos_k: bool = False

class _PrefillStream(NamedTuple):
    chunks: EmbeddedChunks
    prefix: PrefilledContext | None
    metas: list[ChunkMeta]
    chunk_ids: Tensor
    roles: Tensor
    mod_ids: Tensor
    rot_pos: Tensor
    no_pos_k: Tensor | None
    rot_ends: tuple[int, ...]
    chunk_attn: Tensor

def to_device_if_exists(t: Tensor | None, device, keep: bool = True) -> Tensor | None:
    return t.to(device) if (keep and exists(t)) else None

def slice_if_exists(t: Tensor | None, end: int) -> Tensor | None:
    return t[:end] if exists(t) else None

def same_opt_tensor(a: Tensor | None, b: Tensor | None) -> bool:
    return (a is b) or (exists(a) and exists(b) and torch.equal(a, b))

def append_full(t: Tensor | None, val, length: int) -> Tensor | None:
    return cat((t, torch.full((length,), val, device = t.device, dtype = t.dtype))) if exists(t) else None

def _pad_bool_prefix_mask(
    rows: list[Tensor | None],
    max_prefix: int,
    step_len: int,
    device
) -> tuple[Tensor | None, Tensor | None]:
    if not any(exists(r) for r in rows):
        return None, None
    out_cpu = torch.zeros((len(rows), max_prefix + step_len), dtype = torch.bool)
    for b, r in enumerate(rows):
        if exists(r) and r.numel() > 0:
            out_cpu[b, :r.numel()] = r.detach().cpu()
    if not bool(out_cpu.any().item()):
        return None, None
    return out_cpu.to(device), out_cpu

def _stack_or_pad(tensors: list[Tensor], value = 0) -> Tensor:
    n0 = tensors[0].shape[0]
    if all(t.shape[0] == n0 for t in tensors):
        return stack(tensors, dim = 0)
    return pad_sequence(tensors, dim = 0, value = value)

def pad_kv_caches(caches: list[Tensor], max_seq_len: int) -> Tensor:
    # right-pad each sample's kv cache (layers, k/v, batch, heads, seq, dim_head) and concat along batch
    if all(c.shape[-2] == max_seq_len for c in caches):
        return cat(caches, dim = 2)
    return cat([pad_right_at_dim_to(cache, max_seq_len, dim = -2) for cache in caches], dim = 2)

def slice_kv_cache(new_cache: Tensor, ind: int, seq_len: int, max_seq_len: int, block_len: int = 1) -> Tensor:
    kv = new_cache[:, :, ind : ind + 1]
    if seq_len == max_seq_len:
        return kv[..., :seq_len + block_len, :]
    return cat((kv[..., :seq_len, :], kv[..., max_seq_len : max_seq_len + block_len, :]), dim = -2)

def unflatten_latent(latent: Tensor, mod: ModalityInfo, m_shape: tuple[int, ...]) -> Tensor:
    latent = latent.reshape(latent.shape[0], *m_shape, mod.dim_latent)
    return latent.movedim(-1, 1) if mod.channel_first_latent else latent

def flatten_latent(latent: Tensor, mod: ModalityInfo) -> Tensor:
    if mod.channel_first_latent:
        latent = latent.movedim(1, -1)
    return latent.reshape(latent.shape[0], -1, mod.dim_latent)

def _strip_sample_tail(sample: ModalitySample | None, n_drop: int) -> ModalitySample | None:
    if not exists(sample) or n_drop <= 0:
        return sample
    out = list(sample)
    rem = n_drop
    while rem > 0 and out and is_int_tensor(out[-1]):
        ln = out[-1].numel()
        if ln > rem:
            out[-1] = out[-1][:-rem]
            rem = 0
        else:
            out.pop()
            rem -= ln
    return out

@dataclass
class PrefilledContext:
    """ reusable kv-cached prompt prefix returned by `Transfusion.prefill`, for fast physical prompting & closed-loop rollouts """

    sample: ModalitySample                 # prepared prompt parts ([sos] + encoded & framed prompt items)
    cache: Tensor                          # kv cache: (layers, 2, 1, heads, seq_len, dim_head)
    tokens_seen: int                       # rotary position of the next token after the prefix
    seq_len: int                           # exact kv cache sequence length
    num_past_modalities: int               # number of continuous modalities in the prefix
    last_logits: Tensor                    # text logits at the final token of the prefix: (1, vocab_size)
    context_time: float = 1.               # time conditioning applied to continuous modalities in the prefix
    cache_mod_ids: Tensor | None = None    # Int[seq_len] - attention modality id of each cached KV token
    cache_chunk_ids: Tensor | None = None  # Int[seq_len] - chunk id of each cached KV token
    cache_roles: Tensor | None = None      # Int[seq_len] - token role of each cached KV token
    cache_rot_pos: Tensor | None = None    # Int[seq_len] - rotary position of each cached KV token (for position-free inverse RoPE)
    cache_no_pos_keys: Tensor | None = None # Bool[seq_len] - cached KV slots stored unrotated (`attend_without_pos` 'to'/'both')
    chunk_metas: tuple[ChunkMeta, ...] = () # per-chunk metadata for prefix chunks (for forward_learned_tokens / extend_prefill)
    chunk_rot_ends: tuple[int, ...] = ()    # rotary end position of each prefix chunk
    uncond: PrefilledContext | None = None  # optional unconditional CFG prefix context
    uncond_sample: ModalitySample | None = None
    pre_forced_logits: Tensor | None = None
    is_done: bool = False                  # whether generation terminated (e.g. sampled [eos])
    open_discrete: tuple[ModalityKey, tuple[int, ...] | None, int] | None = None # (key, target_shape, prefix_len) when trailing discrete prompt is unclosed (no [eod])
    forced_tail_len: int | None = None      # CPU token count of trailing `'forced'` chunk (avoids GPU->CPU sync)
    pre_forced_tokens_seen: int | None = None
    last_chunk_id: int | None = None        # CPU chunk id of final cached KV token
    last_token_id: int | None = None        # CPU token id of final text/framing token in `sample[-1]`
    own_has_pad_roles: bool | None = None   # CPU flag: whether any cached KV token has ROLE_PAD

    @property
    def uncond_cache(self) -> Tensor | None:
        return self.uncond.cache if exists(self.uncond) else None

    @property
    def uncond_tokens_seen(self) -> int | None:
        return self.uncond.tokens_seen if exists(self.uncond) else None

    @property
    def uncond_seq_len(self) -> int | None:
        return self.uncond.seq_len if exists(self.uncond) else None

    @property
    def num_bytes(self) -> int:
        return self.cache.numel() * self.cache.element_size() + (self.uncond.num_bytes if exists(self.uncond) else 0)

    @property
    def has_forced_tail(self) -> bool:
        return bool(self.chunk_metas) and self.chunk_metas[-1].kind == 'forced'

    @property
    def has_pad_roles(self) -> bool:
        own = self.own_has_pad_roles if exists(self.own_has_pad_roles) else (exists(self.cache_roles) and bool((self.cache_roles == ROLE_PAD).any()))
        return own or (exists(self.uncond) and self.uncond.has_pad_roles)

    def forced_tail_tokens(self) -> Tensor | None:
        if not (self.has_forced_tail and exists(self.cache_chunk_ids) and self.sample and is_int_tensor(self.sample[-1])):
            return None
        n_forced = self.forced_tail_len if exists(self.forced_tail_len) else int((self.cache_chunk_ids == len(self.chunk_metas) - 1).sum().item())
        return self.sample[-1][-n_forced:] if n_forced > 0 else None

    def can_commit_modality(self, mod_id: int, context_time: float) -> bool:
        return (
            self.has_forced_tail
            and self.chunk_metas[-1].attn_mod_id == mod_id
            and self.context_time == context_time
            and exists(self.cache_mod_ids) and exists(self.cache_chunk_ids) and exists(self.cache_roles)
        )

    def to(self, device) -> PrefilledContext:
        return replace(
            self,
            sample = tree_map_tensor_to_device(self.sample, device),
            cache = self.cache.to(device),
            last_logits = self.last_logits.to(device),
            pre_forced_logits = to_device_if_exists(self.pre_forced_logits, device),
            cache_mod_ids = to_device_if_exists(self.cache_mod_ids, device),
            cache_chunk_ids = to_device_if_exists(self.cache_chunk_ids, device),
            cache_roles = to_device_if_exists(self.cache_roles, device),
            cache_rot_pos = to_device_if_exists(self.cache_rot_pos, device),
            cache_no_pos_keys = to_device_if_exists(self.cache_no_pos_keys, device),
            uncond = self.uncond.to(device) if exists(self.uncond) else None,
            uncond_sample = tree_map_tensor_to_device(self.uncond_sample, device) if exists(self.uncond_sample) else None
        )

    def strip_forced_prefix(self) -> PrefilledContext:
        if not self.has_forced_tail:
            return self

        if exists(self.forced_tail_len):
            n_forced = self.forced_tail_len
            keep = self.seq_len - n_forced
            next_rot = (
                self.pre_forced_tokens_seen
                if exists(self.pre_forced_tokens_seen) else
                max((r for r in self.chunk_rot_ends[:-1] if r >= 0), default = 0)
            )
        else:
            keep = int((self.cache_chunk_ids != len(self.chunk_metas) - 1).sum().item())
            next_rot = (
                int(self.cache_rot_pos[keep].item())
                if (exists(self.cache_rot_pos) and keep < self.cache_rot_pos.numel())
                else max((r for r in self.chunk_rot_ends[:-1] if r >= 0), default = 0)
            )
            n_forced = self.seq_len - keep

        uncond = self.uncond.strip_forced_prefix() if exists(self.uncond) else None
        u_drop = (self.uncond.seq_len - uncond.seq_len) if exists(uncond) else n_forced
        u_sample = _strip_sample_tail(self.uncond_sample, u_drop) if exists(self.uncond_sample) else None

        return replace(
            self,
            sample = _strip_sample_tail(self.sample, n_forced),
            cache = self.cache[..., :keep, :],
            tokens_seen = next_rot,
            seq_len = keep,
            last_logits = default(self.pre_forced_logits, self.last_logits),
            pre_forced_logits = None,
            cache_mod_ids = slice_if_exists(self.cache_mod_ids, keep),
            cache_chunk_ids = slice_if_exists(self.cache_chunk_ids, keep),
            cache_roles = slice_if_exists(self.cache_roles, keep),
            cache_rot_pos = slice_if_exists(self.cache_rot_pos, keep),
            cache_no_pos_keys = slice_if_exists(self.cache_no_pos_keys, keep),
            chunk_metas = self.chunk_metas[:-1],
            chunk_rot_ends = self.chunk_rot_ends[:-1],
            uncond = uncond,
            uncond_sample = u_sample,
            forced_tail_len = 0,
            pre_forced_tokens_seen = None,
            last_chunk_id = None,
            last_token_id = None,
        )

    def with_uncond(self, u_ctx: PrefilledContext, uncond_sample: ModalitySample | None = None) -> PrefilledContext:
        return replace(self, uncond = replace(u_ctx, uncond = None, uncond_sample = None), uncond_sample = default(uncond_sample, self.uncond_sample))

    def as_uncond_prefix(self) -> PrefilledContext:
        return default(self.uncond, self)

class _RolloutPlan(NamedTuple):
    pref_c_ids: Tensor
    mid_cg_ids: Tensor
    eomg: Tensor
    step0_len: int
    stepk_len: int
    route0: ExpertRoute | None
    routek: ExpertRoute | None
    route_g: ExpertRoute | None
    stc0: SlotTimeCond | None
    stck: SlotTimeCond | None
    masks: tuple[Tensor, ...]
    rot0_rel: Tensor
    rot0_adv: int
    rotk_rel: Tensor
    rotk_adv: int
    ts: Tensor

def _ensure_device(t: Tensor, device: torch.device) -> Tensor:
    return t if t.device == device else t.to(device)

def _stack_prefilled_caches(ctxs: list[PrefilledContext], device: torch.device) -> Tensor:
    # deduplicate repeated contexts (e.g. E envs broadcast across K candidates)
    uniq, counts = [], []
    for c in ctxs:
        if uniq and c.cache is uniq[-1]:
            counts[-1] += 1
        else:
            uniq.append(c.cache)
            counts.append(1)

    if len(uniq) < len(ctxs) and len(set(counts)) == 1:
        base = cat([_ensure_device(u, device) for u in uniq], dim = 2)
        return base.repeat_interleave(counts[0], dim = 2)
    return cat([_ensure_device(c.cache, device) for c in ctxs], dim = 2)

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
    uncond: PrefilledContext | None = None # optional prefilled unconditional context for CFG
    uncond_state: _SamplingState | None = None # incrementally updated unconditional state awaiting closing token commit
    uncond_sample: ModalitySample | None = None # optional explicit unconditional prompt parts for CFG
    cache_mod_ids: Tensor | None = None # Int[seq_len] - attention modality id of each cached KV token (when custom attn_rules active)
    cache_chunk_ids: Tensor | None = None # Int[seq_len] - chunk id of each cached KV token
    cache_roles: Tensor | None = None # Int[seq_len] - token role of each cached KV token
    cache_rot_pos: Tensor | None = None # Int[seq_len] - rotary position of each cached KV token
    cache_no_pos_keys: Tensor | None = None # Bool[seq_len] - cached KV slots stored unrotated
    chunk_metas: list[ChunkMeta] = field(default_factory = list)
    chunk_rot_ends: list[int] = field(default_factory = list)
    next_chunk_id: int = 0 # monotonically increasing chunk id for newly generated chunks
    curr_chunk_id: int = 0 # chunk id of the currently decoding text/discrete chunk
    num_prompt_parts: int = 0 # number of initial prompt parts (for slicing generated deltas / uncond history)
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
    discrete_prefix_len: int = 0 # prefix token count when continuing an unclosed discrete prompt
    generated_discrete_suffix: tuple[ModalityKey, Tensor] | None = None # newly generated suffix when merged into prompt discrete item
    meta_tokens: int = 0 # count of shape meta chars emitted in `phase == 'meta'`
    needs_finalize_discrete: bool = False # whether final discrete token must be committed before [eod]
    num_tokens: int = 0 # total decoded tokens, for the max length budget
    num_modalities: int = 0 # completed modalities generated in this call, for `max_modalities`
    num_text_tokens: int = 0 # text-phase tokens generated in this call, for `max_text_tokens`
    has_text_content: bool = False # whether the current text run emitted a real text token (< num_text_tokens)
    is_done: bool = False # whether this sample terminated via [eos]
    last_logits: Tensor | None = None # text logits at the latest committed token in `cache`
    needs_commit_last_token: bool = False # whether `last_token` still needs to be appended to the kv cache
    forced_consumed: bool = False # whether `force_modality_at_start` has already been consumed on step 0
    pending_token_meta: tuple[int, int, int] | None = None # explicit (mod_id, chunk_id, role) for pending commit
    pending_chunk_kind: str | None = None # explicit ChunkMeta kind for pending commit (e.g. 'forced' for trailing [som]/[sod])
    prompt_context_time: float = 1. # context_time used when prefilling the prompt (preserved for lazy CFG recompute)
    last_token_id: int | None = None
    last_chunk_id: int | None = None
    own_has_pad_roles: bool | None = None

    def record_chunk_rot(self, cid: int, mod_id: int, kind: str, rot_end: int):
        while len(self.chunk_metas) <= cid:
            self.chunk_metas.append(ChunkMeta(attn_mod_id = mod_id, kind = kind))
            self.chunk_rot_ends.append(rot_end)
        if self.chunk_metas[cid].kind == 'forced' and kind != 'forced':
            self.chunk_metas[cid] = ChunkMeta(attn_mod_id = mod_id, kind = kind)
        self.chunk_rot_ends[cid] = rot_end

    def alloc_chunk_id(self, *, force: bool = False) -> int:
        if not force and self.curr_chunk_id >= len(self.chunk_metas):
            return self.curr_chunk_id
        self.curr_chunk_id = self.next_chunk_id
        self.next_chunk_id += 1
        return self.curr_chunk_id

    def append_cache_meta(self, mod_id: int, cid: int, role: int, kind: str, length: int = 1):
        self.cache_mod_ids = append_full(self.cache_mod_ids, mod_id, length)
        self.cache_chunk_ids = append_full(self.cache_chunk_ids, cid, length)
        self.cache_roles = append_full(self.cache_roles, role, length)
        self.cache_rot_pos = append_full(self.cache_rot_pos, max(0, self.tokens_seen - 1), length)
        self.cache_no_pos_keys = append_full(self.cache_no_pos_keys, False, length)
        self.last_chunk_id = cid
        if role == ROLE_PAD:
            self.own_has_pad_roles = True
        self.record_chunk_rot(cid, mod_id, kind, self.tokens_seen)

    def clear_discrete(self):
        self.curr_discrete_key = None
        self.discrete_tokens = None
        self.discrete_shape = None
        self.discrete_target_len = None
        self.discrete_prefix_len = 0
        self.needs_finalize_discrete = False

    @property
    def has_valid_uncond_cache(self) -> bool:
        return exists(self.uncond) and (exists(self.uncond_sample) or self.uncond.seq_len == self.cache.shape[-2])

    def uncond_history(self, null_text_id: int) -> ModalitySample:
        return build_uncond_history(self.sample, self.uncond_sample, self.num_prompt_parts, self.prompt_last_text_len, null_text_id)

    @classmethod
    def from_prefilled(
        cls,
        ctx: PrefilledContext,
        *,
        batch_idx: int,
        keep_meta: bool,
        device
    ) -> _SamplingState:
        sample = list(ctx.sample)
        last_part = sample[-1]
        last_text_len = last_part.numel() if is_tensor(last_part) else 0

        n_chunks = len(ctx.chunk_metas)
        has_cids = exists(ctx.cache_chunk_ids) and ctx.cache_chunk_ids.numel() > 0
        last_cid = (
            ctx.last_chunk_id if exists(ctx.last_chunk_id) else
            (int(ctx.cache_chunk_ids[-1].item()) if has_cids else max(0, n_chunks - 1))
        )
        next_cid = max(n_chunks, last_cid + 1)

        open_disc = ctx.open_discrete
        if exists(open_disc):
            curr_cid = last_cid
        elif ctx.chunk_metas and ctx.chunk_metas[-1].kind not in ('text', 'sos', 'forced'):
            curr_cid, next_cid = next_cid, next_cid + 1
        else:
            curr_cid = last_cid

        init_phase = 'done' if ctx.is_done else ('discrete' if exists(open_disc) else 'text')
        d_key = open_disc[0] if exists(open_disc) else None
        d_shape = open_disc[1] if exists(open_disc) else None
        d_pref = open_disc[2] if exists(open_disc) else 0
        d_target_len = (max(0, math.prod(d_shape) - d_pref) if exists(d_shape) else None) if exists(open_disc) else None

        return cls(
            sample = sample,
            curr_seq = last_part if is_tensor(last_part) else torch.empty((0,), device = device, dtype = torch.long),
            last_token = atleast_1d(last_part[-1]) if last_text_len > 0 else None,
            phase = init_phase,
            batch_idx = batch_idx,
            prefilled = ctx.strip_forced_prefix(),
            cache = ctx.cache.to(device),
            uncond = ctx.uncond,
            uncond_sample = list(ctx.uncond_sample) if exists(ctx.uncond_sample) else None,
            cache_mod_ids = to_device_if_exists(ctx.cache_mod_ids, device, keep_meta),
            cache_chunk_ids = to_device_if_exists(ctx.cache_chunk_ids, device, keep_meta),
            cache_roles = to_device_if_exists(ctx.cache_roles, device, keep_meta),
            cache_rot_pos = to_device_if_exists(ctx.cache_rot_pos, device, keep_meta),
            cache_no_pos_keys = to_device_if_exists(ctx.cache_no_pos_keys, device),
            chunk_metas = list(ctx.chunk_metas),
            chunk_rot_ends = list(ctx.chunk_rot_ends),
            next_chunk_id = next_cid,
            curr_chunk_id = curr_cid,
            num_prompt_parts = len(sample),
            prompt_last_text_len = last_text_len,
            tokens_seen = ctx.tokens_seen,
            num_past_modalities = ctx.num_past_modalities,
            curr_discrete_key = d_key,
            discrete_tokens = [] if exists(open_disc) else None,
            discrete_shape = d_shape,
            discrete_target_len = d_target_len,
            discrete_prefix_len = d_pref,
            is_done = ctx.is_done,
            last_logits = ctx.last_logits[0].to(device),
            prompt_context_time = ctx.context_time,
            last_token_id = ctx.last_token_id,
            last_chunk_id = last_cid if has_cids else None,
            own_has_pad_roles = ctx.own_has_pad_roles if exists(ctx.own_has_pad_roles) else (False if not keep_meta else None)
        )

    @classmethod
    def from_prefilled_modality(
        cls,
        ctx: PrefilledContext,
        *,
        cache: Tensor,
        mod_key: ModalityKey,
        sampled_modality: Tensor,
        close_tok: Tensor,
        mod_id: int,
        mod_role: int,
        proj_length: int,
        device
    ) -> _SamplingState:
        mod_cid = len(ctx.chunk_metas) - 1
        state = cls(
            sample = [*ctx.sample, (mod_key, sampled_modality), close_tok],
            curr_seq = close_tok,
            last_token = close_tok,
            phase = 'done',
            cache = cache,
            cache_mod_ids = ctx.cache_mod_ids.to(device),
            cache_chunk_ids = ctx.cache_chunk_ids.to(device),
            cache_roles = ctx.cache_roles.to(device),
            cache_rot_pos = to_device_if_exists(ctx.cache_rot_pos, device),
            cache_no_pos_keys = to_device_if_exists(ctx.cache_no_pos_keys, device),
            chunk_metas = list(ctx.chunk_metas),
            chunk_rot_ends = list(ctx.chunk_rot_ends),
            tokens_seen = ctx.tokens_seen + 1,
            num_past_modalities = ctx.num_past_modalities + 1,
            needs_commit_last_token = True,
            pending_token_meta = (mod_id, mod_cid, ROLE_SUFFIX_FRAME),
            prompt_context_time = ctx.context_time
        )
        state.append_cache_meta(mod_id, mod_cid, mod_role, 'continuous', length = proj_length)
        return state

    def to_prefilled(
        self,
        *,
        uncond: PrefilledContext | None = None,
        uncond_sample: ModalitySample | None = None,
        pre_forced_logits: Tensor | None = None
    ) -> PrefilledContext:
        is_forced_tail = bool(self.chunk_metas) and self.chunk_metas[-1].kind == 'forced'
        return PrefilledContext(
            sample = list(self.sample),
            cache = self.cache,
            tokens_seen = self.tokens_seen,
            seq_len = self.cache.shape[-2],
            num_past_modalities = self.num_past_modalities,
            last_logits = self.last_logits.unsqueeze(0),
            context_time = self.prompt_context_time,
            cache_mod_ids = self.cache_mod_ids,
            cache_chunk_ids = self.cache_chunk_ids,
            cache_roles = self.cache_roles,
            cache_rot_pos = self.cache_rot_pos,
            cache_no_pos_keys = self.cache_no_pos_keys,
            chunk_metas = tuple(self.chunk_metas),
            chunk_rot_ends = tuple(self.chunk_rot_ends),
            uncond = uncond,
            uncond_sample = uncond_sample,
            pre_forced_logits = pre_forced_logits,
            is_done = self.is_done,
            forced_tail_len = None if is_forced_tail else 0,
            last_chunk_id = self.last_chunk_id,
            last_token_id = self.last_token_id,
            own_has_pad_roles = self.own_has_pad_roles
        )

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

def build_kv_padding_mask(
    cache_seq_lens: list[int],
    max_seq_len: int,
    block_lens: list[int] | None = None,
    max_block_len: int = 1,
    *,
    device,
    rules_dev: Tensor | None = None,
    rules_cpu: Tensor | None = None,
    group: list[_SamplingState] | None = None,
    q_mod_ids: list[int] | None = None,
    mod_ids_list: list[Tensor | None] | None = None,
    chunk_ids_list: list[Tensor | None] | None = None,
    roles_list: list[Tensor | None] | None = None,
    q_chunk_ids: list[int | Tensor] | None = None,
    is_new_chunk: bool = False
) -> Tensor | None:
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
                    slice_if_exists(c_cids, sl),
                    slice_if_exists(c_roles, sl),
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

        if self.uniform_init:
            if self.max_init > 0:
                self.workspace[..., :self.max_init, :].copy_(cat([state.cache for state in group], dim = 2))
        else:
            for batch_idx, (init_len, state) in enumerate(zip(self.init_lens, group)):
                self.workspace[:, :, batch_idx : batch_idx + 1, :, :init_len, :].copy_(state.cache)
                if init_len < self.max_init:
                    self.workspace[:, :, batch_idx, :, init_len : self.max_init, :].zero_()

        self.steps = 0
        self.flushed = False
        self.use_rules = exists(rules_dev)
        self.init_no_pos_keys, self.init_no_pos_keys_cpu = _pad_bool_prefix_mask(
            [state.cache_no_pos_keys for state in group], self.max_init, 0, self.device
        )
        self.track_meta = self.use_rules or exists(self.init_no_pos_keys) or any(exists(state.cache_mod_ids) for state in group)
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

    def _build_step_mask(self, cur_pos: int, query_meta) -> Tensor | None:
        if self.uniform_init and not self.use_rules:
            return None

        device = self.device
        mask = torch.zeros((self.batch, 1, cur_pos + 1), device = device, dtype = torch.bool)
        mask[:, 0, cur_pos] = True

        for batch_idx, (init_len, state) in enumerate(zip(self.init_lens, self.group)):
            q_mod, q_cid, _ = query_meta[batch_idx] if self.use_rules else (0, 0, 0)

            if init_len > 0:
                if self.use_rules and exists(state.cache_mod_ids):
                    mask[batch_idx, 0, :init_len] = eval_prefix_attn_rule(
                        self.rules_dev, q_mod, q_cid,
                        state.cache_mod_ids[:init_len],
                        slice_if_exists(state.cache_chunk_ids, init_len),
                        slice_if_exists(state.cache_roles, init_len)
                    )
                else:
                    mask[batch_idx, 0, :init_len] = True

            if self.steps > 0:
                if self.use_rules:
                    step_mod_ids = tensor(self.step_mod_ids[batch_idx], device = device, dtype = torch.long)
                    step_chunk_ids = tensor(self.step_chunk_ids[batch_idx], device = device, dtype = torch.long)
                    mask[batch_idx, 0, self.max_init : cur_pos] = eval_prefix_attn_rule(
                        self.rules_dev, q_mod, q_cid, step_mod_ids, step_chunk_ids
                    )
                else:
                    mask[batch_idx, 0, self.max_init : cur_pos] = True

        return mask

    def step(self) -> Tensor:
        model, device = self.model, self.device
        cur_pos = self.max_init + self.steps
        self._ensure_capacity(cur_pos + 1)

        last_tokens = stack([state.last_token for state in self.group], dim = 0)
        x = model.text_embed(last_tokens)

        positions = tensor([state.tokens_seen for state in self.group], device = device, dtype = torch.long)
        rotary_emb = model.rotary_emb(positions).view(self.batch, 1, 1, -1)
        query_meta = [
            state.pending_token_meta if exists(state.pending_token_meta) else (self._query_mod_id(state), state.curr_chunk_id, ROLE_CAUSAL)
            for state in self.group
        ] if self.track_meta else None
        pending_kinds = [state.pending_chunk_kind for state in self.group] if self.track_meta else None

        mask = self._build_step_mask(cur_pos, query_meta)
        ar_expert_ids = (
            None if model.num_experts <= 1 else
            ExpertRoute.for_single(0, self.batch, 1) if not model._has_discrete_experts else
            model._token_expert_ids(last_tokens)
        )
        step_npk = pad_right_at_dim_to(self.init_no_pos_keys, cur_pos + 1, dim = -1, value = False) if exists(self.init_no_pos_keys) else None
        step_npk_cpu = pad_right_at_dim_to(self.init_no_pos_keys_cpu, cur_pos + 1, dim = -1, value = False) if exists(self.init_no_pos_keys_cpu) else None

        embed = model.transformer(
            x,
            decode_length = 1,
            rotary_emb = rotary_emb,
            attn_mask = mask,
            return_kv_cache = False,
            expert_ids = ar_expert_ids,
            no_pos_keys = step_npk,
            _no_pos_keys_cpu = step_npk_cpu,
            _kv_workspace = (self.workspace, cur_pos)
        )

        self.steps += 1
        for batch_idx, state in enumerate(self.group):
            state.uncond = None
            state.uncond_state = None
            state.pending_token_meta = None
            state.pending_chunk_kind = None
            state.tokens_seen += 1
            state.needs_commit_last_token = False

            if self.track_meta:
                query_mod_id, query_cid, query_role = query_meta[batch_idx]
                if self.use_rules:
                    self.step_mod_ids[batch_idx].append(query_mod_id)
                    self.step_chunk_ids[batch_idx].append(query_cid)
                query_kind = default(pending_kinds[batch_idx], model.attn_mod_kinds[query_mod_id])
                state.append_cache_meta(query_mod_id, query_cid, query_role, query_kind)

        return embed

    def flush(self):
        if self.flushed or self.steps == 0:
            self.flushed = True
            return

        self.flushed = True
        end_pos = self.max_init + self.steps

        if self.uniform_init:
            full_kv = self.workspace[..., :end_pos, :].clone()
            for batch_idx, state in enumerate(self.group):
                state.cache = full_kv[:, :, batch_idx : batch_idx + 1]
        else:
            for batch_idx, (init_len, state) in enumerate(zip(self.init_lens, self.group)):
                kv = self.workspace[:, :, batch_idx : batch_idx + 1]
                state.cache = kv[..., :end_pos, :].clone() if init_len == self.max_init else cat((kv[..., :init_len, :], kv[..., self.max_init : end_pos, :]), dim = -2)


class Transfusion(Module):
    @beartype
    def __init__(
        self,
        *,
        num_text_tokens: int | None = None,
        transformer: dict | Transformer,
        text_codec: FieldCodec | None = None,
        model_output_clean = False, # https://arxiv.org/abs/2511.13720
        dim_latent: int | tuple[int, ...] | None = None,
        channel_first_latent: bool | tuple[bool, ...] = False,
        add_pos_emb: bool | tuple[bool, ...] = False,
        modality_encoder: Module | tuple[Module, ...] | None = None,
        modality_decoder: Module | tuple[Module, ...] | None = None,
        pre_post_transformer_enc_dec: tuple[Module, Module] | tuple[tuple[Module, Module], ...] | None = None,
        modality_default_shape: int | tuple[int, ...] | tuple[int | tuple[int, ...] | None, ...] | None = None,
        fallback_to_default_shape_if_invalid = False,
        modality_num_dim: int | tuple[int, ...] | None = None,
        to_modality_shape_fn: Callable | tuple[Callable, ...] = default_to_modality_shape_fn,
        modality_time_dist: TimeDistSpec = None,
        modalities: dict[ModalityKey, dict | Modality | FieldCodec] | list[dict | Modality | FieldCodec] | tuple[dict | Modality | FieldCodec, ...] | None = None,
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
        block_causal_keep_last_clean: bool = True, # keep trailing clean modality in C (for <eom> -> <eos> & last-modality clean/noisy alignment); set False to omit it and save compute
        xm_candidates: int = 1, # explorative modeling (Gladstone et al. https://arxiv.org/abs/2607.27372) - best of K noise candidates per block in block-causal transfusion
        xm_antithetic_noise: bool = True, # antithetic noise pairing (+z, -z) (Jia et al. https://arxiv.org/abs/2506.06185) across XM candidates to remove Gaussian norm bias
        flash: bool | None = None # shorthand to auto-select the best flash attention backend (triton / mps / flex) or disable with flash = False
    ):
        super().__init__()

        assert 0. <= block_causal_context_noise < 1., '`block_causal_context_noise` must be in [0., 1.)'
        assert 0. <= block_causal_context_clean_prob <= 1., '`block_causal_context_clean_prob` must be in [0., 1.]'
        assert xm_candidates >= 1, '`xm_candidates` must be at least 1'
        assert not (xm_candidates > 1 and not block_causal), XM_BLOCK_CAUSAL_ERR
        self.block_causal = block_causal
        self.block_causal_context_noise = block_causal_context_noise
        self.block_causal_context_clean_prob = block_causal_context_clean_prob
        self.block_causal_keep_last_clean = block_causal_keep_last_clean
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
            if exists(flash):
                assert 'flash' not in transformer_kwargs, 'pass `flash` either on `Transfusion` or inside `transformer`, not both'
                transformer_kwargs['flash'] = flash
            transformer = Transformer(num_experts = default(user_num_experts, self.num_experts), **transformer_kwargs)
        else:
            assert transformer.num_experts >= self.num_experts, \
                f'Transformer has {transformer.num_experts} experts, but modalities require {self.num_experts} ({self.expert_keys})'
            if exists(flash):
                transformer.attn_backend = 'flash' if flash else 'default'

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

        def _init_modality_normalizer(cfg):
            if isinstance(cfg.normalize_latent, WelfordNormalizer):
                return cfg.normalize_latent.ensure_channel_stats(cfg.dim_latent)
            return WelfordNormalizer(data_shape = (cfg.dim_latent,), dim = -1) if cfg.normalize_latent else None

        self.modality_normalizers = ModuleList([
            _init_modality_normalizer(cfg)
            for _, cfg in all_continuous
        ])

        default_time_dist = LogitNormal() if model_output_clean else None
        self.modality_time_dists = resolve_modality_time_dists(all_continuous, modality_time_dist, default_time_dist)
        self.modality_noise_dists = tuple(cfg.noise_dist for _, cfg in all_continuous)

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

        # store number of text tokens & attached codecs

        if exists(text_codec):
            assert not exists(text_codec.kind) or text_codec.kind == 'text', \
                f'`text_codec` must have kind="text" (or None), received {text_codec.kind!r}'
            num_text_tokens = default(num_text_tokens, text_codec.num_tokens)
            assert not exists(text_codec.num_tokens) or num_text_tokens == text_codec.num_tokens, \
                f'`num_text_tokens` ({num_text_tokens}) conflicts with `text_codec.num_tokens` ({text_codec.num_tokens})'

        assert exists(num_text_tokens), 'pass `num_text_tokens` (or a `text_codec` with `num_tokens`)'

        self.num_text_tokens = num_text_tokens
        self._codecs: dict[ModalityKey, FieldCodec] = {
            **({TEXT_KEY: text_codec} if exists(text_codec) else {}),
            **{key: cfg.codec for key, cfg in all_entries if exists(cfg.codec)}
        }
        self._cached_default_schema: SampleSchema | None = None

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
        self._som_id_to_slot: dict[int, int] = {sid: i for i, sid in enumerate(self.som_ids)}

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

        compiled_attn_rules, default_attn_rules, cross_levels = build_modality_attn_rules(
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
        self.attn_mod_without_pos: tuple[NoPosMode, ...] = tuple(
            cfg.attend_without_pos if exists(cfg) else 'none'
            for cfg in attn_mod_configs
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
        has_discrete_experts = False
        for dmod in self._discrete_modality_info.values():
            exp_id = self.attn_mod_to_expert[self.attn_mod_key_to_id[dmod.key]]
            token_id_to_expert[dmod.token_offset : dmod.token_offset + dmod.num_tokens] = exp_id
            has_discrete_experts |= (exp_id != 0)
        self._has_discrete_experts = has_discrete_experts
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

    @property
    def has_custom_time_dist(self) -> bool:
        return any(exists(d) for d in self.modality_time_dists)

    def _slot_modules_key(self, slot: int) -> tuple:
        return (
            id(self.modality_encoder[slot]), id(self.modality_decoder[slot]),
            id(self.latent_to_model_projs[slot]), id(self.model_to_latent_projs[slot]),
            id(self.modality_normalizers[slot]), id(self.modality_time_dists[slot]),
            id(self.modality_noise_dists[slot])
        )

    def modality_modules_key(self) -> tuple:
        return tuple(self._slot_modules_key(m) for m in range(self.num_modalities))

    @torch.no_grad()
    def sync_normalizers_to(self, other: Transfusion):
        for s_norm, t_norm in zip(self.modality_normalizers, other.modality_normalizers):
            if exists(s_norm) and exists(t_norm):
                t_norm.copy_stats_from(s_norm)

    def get_modality_info_by_slot(self, slot: int) -> ModalityInfo:
        assert self.num_modalities > 0, 'no continuous modalities registered'
        assert 0 <= slot < self.num_modalities, f'invalid continuous modality slot {slot}'

        cache = getattr(self, '_modality_info_cache', None)
        if not exists(cache):
            cache = [None] * self.num_modalities
            self._modality_info_cache = cache

        mod_key = self._slot_modules_key(slot)
        entry = cache[slot]
        if exists(entry) and entry[0] == mod_key:
            return entry[1]

        info = ModalityInfo(
            encoder = self.modality_encoder[slot],
            decoder = self.modality_decoder[slot],
            latent_to_model = self.latent_to_model_projs[slot],
            model_to_latent = self.model_to_latent_projs[slot],
            add_pos_emb = self.add_pos_emb[slot],
            pos_emb_mlp = self.pos_emb_mlp[slot],
            num_dim = self.modality_num_dim[slot],
            dim_latent = self.dim_latents[slot],
            default_shape = self.modality_default_shape[slot],
            som_id = self.som_ids[slot],
            eom_id = self.eom_ids[slot],
            to_shape_fn = self.to_modality_shape_fn[slot],
            channel_first_latent = self.channel_first_latent[slot],
            modality_type = slot,
            normalizer = self.modality_normalizers[slot],
            time_dist = self.modality_time_dists[slot],
            noise_dist = self.modality_noise_dists[slot]
        )
        cache[slot] = (mod_key, info)
        return info

    def get_modality_info(self, modality_type: ModalityKey | None = None) -> ModalityInfo:
        assert self.num_modalities > 0, 'no continuous modalities registered'
        if not exists(modality_type):
            slot = 0
        elif modality_type in self.continuous_key_to_id:
            slot = self.continuous_key_to_id[modality_type]
        elif (
            isinstance(modality_type, int) and not isinstance(modality_type, bool)
            and 0 <= modality_type < self.num_modalities
            and modality_type not in self._discrete_modality_info
            and modality_type not in self._learned_token_info
        ):
            slot = modality_type
        else:
            slot = self.resolve_continuous_modality_id(modality_type)
        return self.get_modality_info_by_slot(slot)

    def _token_expert_ids(self, ids: Tensor) -> Tensor | None:
        return self._token_id_to_expert[ids.clamp(0, self._token_id_to_expert.shape[0] - 1)] if self.num_experts > 1 else None

    def get_all_modality_info(self) -> list[ModalityInfo]:
        return [self.get_modality_info_by_slot(i) for i in range(self.num_modalities)]

    def _attn_mod_id(self, kind: str, target) -> int:
        if kind == 'text':
            return 0
        key = self.continuous_id_to_key[target] if kind == 'continuous' else target
        return self.attn_mod_key_to_id[key]

    def _is_continuous_item(self, item) -> bool:
        inner = item.item if isinstance(item, Chunk) else item
        return not parse_learned_item(self, inner)[0] and self.parse_item(inner)[0] == 'continuous'

    def _encode_prompt_item(self, kind: str, raw_tensor: Tensor, target, *, run_encoders: bool = True) -> Tensor:
        mod = self.get_discrete_modality_info(target) if kind == 'discrete' else self.get_modality_info_by_slot(target)
        x = raw_tensor.to(self.device)
        if not run_encoders:
            return x
        if exists(mod.encoder):
            with torch.no_grad(), temp_eval(mod.encoder):
                x = self.maybe_add_temp_batch_dim(mod.encoder)(x).detach()
        if kind == 'continuous':
            x = apply_latent_normalizer(mod.normalizer, x, mod.channel_first_latent, batched = False)
        return x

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

            pids.update(id(p) for p in self.transformer.expert_parameters(exp_id))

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

        mod = self.get_modality_info_by_slot(modality_id)

        default_shape = mod.default_shape
        maybe_modality_num_dim = mod.num_dim
        meta_str_to_modality_shape = mod.to_shape_fn

        if not exists(modality_shape):
            maybe_meta_tensor = get_tokens_since_rightmost_id(seq, self.meta_id)
            if maybe_meta_tensor.numel() > 0:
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

    def _default_schema(self) -> SampleSchema | None:
        if not self._codecs:
            return None
        if not exists(self._cached_default_schema):
            self._cached_default_schema = SampleSchema.from_model(self)
        return self._cached_default_schema

    def sample_schema(self, codecs: dict[ModalityKey, FieldCodec] | None = None, *, strict: bool = True) -> SampleSchema:
        """ Build a `SampleSchema` derived from this model's registered modalities, optionally merging custom codecs. """
        return SampleSchema.from_model(self, codecs = codecs, strict = strict)

    def register_codec(self, key: ModalityKey, codec: FieldCodec) -> Transfusion:
        """ Attach or replace a `FieldCodec` for `'text'` or any registered modality (e.g. after loading a checkpoint). """
        assert isinstance(codec, FieldCodec), f'codec for {key!r} must be a FieldCodec, received {type(codec).__name__}'
        if key == TEXT_KEY:
            assert self.num_text_tokens > 0, "cannot attach a 'text' codec when `num_text_tokens == 0`"
            assert not exists(codec.kind) or codec.kind == 'text', f'text codec must have kind="text" (or None), received {codec.kind!r}'
        else:
            self.resolve_modality_key(key)
        self._codecs[key] = codec
        self._cached_default_schema = None
        return self

    def _unpack_codec_call(self, key_or_item, value, *, op: str, schema = None, to = None, save_path = None) -> tuple[ModalityKey, Any]:
        if value is not _CODEC_UNSET:
            return key_or_item, value
        if isinstance(key_or_item, tuple) and len(key_or_item) >= 2 and is_modality_key(key_or_item[0]):
            return key_or_item[0], key_or_item[1]
        return infer_codec_key(self, key_or_item, op = op, schema = schema, to = to, save_path = save_path), key_or_item

    def _codec_for(self, key: ModalityKey, schema: SampleSchema | None) -> FieldCodec:
        return resolve_active_schema(self, schema = schema, fallback = True)[key]

    def encode(self, key_or_item, value = _CODEC_UNSET, *, src: str | None = None, schema: SampleSchema | None = None) -> Tensor:
        key, val = self._unpack_codec_call(key_or_item, value, op = 'encode', schema = schema)
        return self._codec_for(key, schema).encode(val, src = src)

    def decode(self, key_or_item, value = _CODEC_UNSET, *, to: str | None = None, schema: SampleSchema | None = None) -> Any:
        key, val = self._unpack_codec_call(key_or_item, value, op = 'decode', schema = schema)
        return self._codec_for(key, schema).decode(val, to = to)

    def convert(self, key_or_item, value = _CODEC_UNSET, *, to: str, src: str | None = None, schema: SampleSchema | None = None) -> Any:
        key, val = self._unpack_codec_call(key_or_item, value, op = 'convert', schema = schema, to = to)
        return self._codec_for(key, schema).convert(val, to = to, src = src)

    def save(self, key_or_item, value_or_path, path = _CODEC_UNSET, *, src: str | None = None, schema: SampleSchema | None = None) -> Path:
        if isinstance(key_or_item, ModalitySample):
            assert path is _CODEC_UNSET, '`model.save(sample, directory)` takes two positional arguments'
            return resolve_active_schema(self, schema = schema, fallback = True).save(key_or_item, value_or_path)
        val_arg, out_path = (value_or_path, path) if path is not _CODEC_UNSET else (_CODEC_UNSET, value_or_path)
        key, val = self._unpack_codec_call(key_or_item, val_arg, op = 'save', schema = schema, save_path = out_path)
        return self._codec_for(key, schema).save_file(val, out_path, src = src)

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
                'sample_next',
                'sample_next_many',
                'prefill',
                'prefill_many',
                'extend_prefill',
                'extend_prefill_many',
                'forward_learned_tokens',
                'generate_text_only',
                'generate_modality_only',
                'encode',
                'decode',
                'convert',
                'save',
            ),
            **ema_kwargs
        )

        return ema

    def build_forced_tokens(self, kind: str, target: ModalityKey, shape: tuple[int, ...] | None, *, device: torch.device | None = None) -> Tensor:
        assert kind != 'learned', f'cannot force a learned token block ({target!r}) for generation'
        device = default(device, self.device)
        shape_str = join([*map(str, shape)], ',') if exists(shape) else None

        if kind == 'discrete':
            prefix, _ = get_cached_discrete_frame(self, self.get_discrete_modality_info(target), shape_str)
            return prefix if prefix.device == device else prefix.to(device)

        if exists(shape_str):
            meta_tensor, shape_tokens, som_tensor, _ = get_cached_meta_tokens(self, device, shape_str, target)
            return cat((meta_tensor, shape_tokens, som_tensor))

        return tensor([self.get_modality_info_by_slot(target).som_id], device = device)

    def _resolve_forced_tokens(
        self,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None,
        *,
        device: torch.device | None = None
    ) -> tuple[ModalityKey | None, tuple[int, ...] | None, Tensor | None, int | None]:
        forced_id, forced_shape = parse_forced_modality_at_start(force_modality_at_start)
        if not exists(forced_id):
            return None, None, None, None
        kind, target = self.resolve_modality_key(forced_id)
        return forced_id, forced_shape, self.build_forced_tokens(kind, target, forced_shape, device = device), self.attn_mod_key_to_id[forced_id]

    def maybe_force_modality_at_start(
        self,
        sample: ModalitySample,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None
    ) -> tuple[ModalitySample, ModalityKey | None, tuple[int, ...] | None]:
        """ append the [som] / [sod] (and optional [meta] + shape) tokens to the end of the prompt so that sampling starts off by decoding the forced modality, returning the forced modality type and shape """

        forced_modality_id, forced_modality_shape, forced_tokens, _ = self._resolve_forced_tokens(force_modality_at_start)
        if not exists(forced_tokens):
            return sample, forced_modality_id, forced_modality_shape

        if is_int_tensor(sample[-1]):
            sample[-1] = cat((sample[-1], forced_tokens))
        else:
            sample.append(forced_tokens)

        return sample, forced_modality_id, forced_modality_shape

    def _batch_encode_prompt_items(
        self,
        items: list[tuple[str, Tensor, Any]],
        *,
        run_encoders: bool = True
    ) -> list[Tensor]:
        device = self.device
        if not items:
            return []
        if not run_encoders:
            return [t.to(device) for _, t, _ in items]

        out: list[Tensor | None] = [None] * len(items)
        groups: dict[tuple[str, Any, tuple[int, ...]], list[tuple[int, Tensor]]] = defaultdict(list)
        for i, (kind, raw_t, target) in enumerate(items):
            groups[(kind, target, tuple(raw_t.shape))].append((i, raw_t))

        for (kind, target, _), entries in groups.items():
            idxs = [i for i, _ in entries]
            raws = [t for _, t in entries]
            mod = self.get_discrete_modality_info(target) if kind == 'discrete' else self.get_modality_info_by_slot(target)

            if exists(mod.encoder):
                with torch.no_grad(), temp_eval(mod.encoder):
                    if self.modality_encoder_decoder_requires_batch_dim:
                        enc = mod.encoder(stack([t.to(device) for t in raws], dim = 0)).detach()
                    else:
                        enc = stack([mod.encoder(t.to(device)).detach() for t in raws], dim = 0)
            else:
                enc = stack([t.to(device) for t in raws], dim = 0)

            if kind == 'continuous' and exists(mod.normalizer):
                enc = apply_latent_normalizer(mod.normalizer, enc, mod.channel_first_latent, batched = True)

            for i, res in zip(idxs, enc.unbind(0)):
                out[i] = res

        return out

    def _move_text_items_to_device(self, items: list[Any], device: torch.device) -> list[Any]:
        return self._move_text_items_batch([items], device)[0]

    def _move_text_items_batch(self, lists: list[list[Any]], device: torch.device) -> list[list[Any]]:
        if device.type == 'cpu' or not lists:
            return lists
        slots: list[tuple[int, int, Tensor]] = []
        for li, items in enumerate(lists):
            for i, it in enumerate(items):
                if is_int_tensor(it) and it.device != device:
                    slots.append((li, i, it))
        if not slots:
            return lists
        outs = [list(items) for items in lists]
        lens = [t.numel() for _, _, t in slots]
        shapes = [tuple(t.shape) for _, _, t in slots]
        packed = (slots[0][2].reshape(-1) if len(slots) == 1 else cat([t.reshape(-1) for _, _, t in slots], dim = 0)).to(device)
        moved = packed.split(lens, dim = 0) if len(slots) > 1 else (packed,)
        for (li, i, _), m, sh in zip(slots, moved, shapes):
            outs[li][i] = m.view(sh)
        return outs

    def prepare_prompt_parts(
        self,
        prompt: SamplePrompt,
        *,
        open_last_discrete: bool = False,
        open_discrete_shape: tuple[int, ...] | None = None,
        attn_rules = None,
        schema: SampleSchema | None = None,
        _frame_on_cpu: bool = False
    ) -> ModalitySample:
        """ normalize, encode, and frame prompt items without prepending [sos] """

        device = self.device
        frame_dev = torch.device('cpu') if _frame_on_cpu else device
        raw_parts = self._normalize_raw_prompt_parts(prompt, schema = schema)

        parsed_parts = [unwrap_chunk_item(self, part) for part in raw_parts]
        part_parsed = [None if p.is_learned else self.parse_item(p.inner) for p in parsed_parts]
        item_info = [
            None if p.is_learned else (info[0], info[1], info[2], normalize_item_spec(resolve_chunk_loss_weight(p.outer, info[3]))[1])
            for p, info in zip(parsed_parts, part_parsed)
        ]
        eff_rules = self._effective_attn_rules_cpu(attn_rules) if self.num_learned_token_modalities > 0 else None
        learned_reach = self._learned_reachability(parsed_parts, item_info, eff_rules) if exists(eff_rules) else {}

        enc_jobs: list[tuple[int, str, Tensor, Any]] = [
            (ind, info_t[0], info_t[1], info_t[2])
            for ind, (p, info_t) in enumerate(zip(parsed_parts, part_parsed))
            if not p.is_learned and info_t[0] in ('discrete', 'continuous')
        ]
        encoded_by_ind = dict(zip(
            (ind for ind, *_ in enc_jobs),
            self._batch_encode_prompt_items([(k, t, tgt) for _, k, t, tgt in enc_jobs], run_encoders = True)
        ))

        local_pref_cache: dict[tuple[str, int], tuple[Tensor, Tensor]] = {}
        prepared: list[Any] = []
        last_edge_id: int | None = None

        def next_text_starts_with(next_ind: int, token_id: int) -> bool:
            if next_ind >= len(item_info):
                return False
            nxt = item_info[next_ind]
            if not exists(nxt) or nxt[0] != 'text' or nxt[1].numel() == 0:
                return False
            return int(nxt[1].reshape(-1)[0].item()) == token_id

        for ind, (part, p, info_t) in enumerate(zip(raw_parts, parsed_parts, part_parsed)):
            outer = p.outer
            if p.is_learned:
                mod_id = self.attn_mod_key_to_id[p.token_key]
                eff_lw = resolve_learned_loss_weight(outer, p.inner, p.token_key)
                not_attended = normalize_item_spec(eff_lw)[1] if exists(eff_lw) else False
                pw = 0 if not_attended else chunk_pos_width(build_chunk_meta(self, p, None, None, not_attended), self)
                attended = (not not_attended) and (
                    learned_reach.get(ind, False)
                    or is_learned_attended_by_rules(p.spec, mod_id, self.attn_mod_kinds, eff_rules, key_to_id = self.attn_mod_key_to_id)
                )
                if attended or pw > 0:
                    prepared.append(part)
                    last_edge_id = None
                continue

            kind, raw_tensor, target, loss_weight = info_t
            loss_weight = resolve_chunk_loss_weight(outer, loss_weight)
            has_chunk_wrap = exists(outer) and (exists(chunk_to_spec(outer)) or exists(outer.tag))

            def maybe_rewrap(item_val):
                return replace(outer, item = item_val, loss_weight = None) if has_chunk_wrap else item_val

            if kind == 'text':
                t_out = raw_tensor.to(frame_dev).reshape(-1)
                last_edge_id = int(t_out[-1].item()) if t_out.numel() > 0 else None
                prepared.append(maybe_rewrap((t_out, False) if loss_weight is False else t_out))
                continue

            def append_framed(item_val, open_id: int, close_id: int, pref_t: Tensor, suff_t: Tensor, not_attended: bool):
                nonlocal last_edge_id
                if last_edge_id != open_id:
                    prepared.append((pref_t, False) if not_attended else pref_t)
                prepared.append(maybe_rewrap(item_val))
                if not next_text_starts_with(ind + 1, close_id):
                    prepared.append((suff_t, False) if not_attended else suff_t)
                    last_edge_id = close_id
                else:
                    last_edge_id = None

            not_attended = normalize_item_spec(loss_weight)[1]

            if kind == 'discrete':
                dmod = self.get_discrete_modality_info(target)
                is_open_tail = open_last_discrete and ind == len(raw_parts) - 1
                enc_in = encoded_by_ind[ind]
                tokens = validate_discrete_tokens(enc_in, dmod, check_ndim = not is_open_tail).to(device)
                discrete_item = (dmod.key, tokens, loss_weight) if exists(loss_weight) else (dmod.key, tokens)
                if is_open_tail:
                    eff_shape = default(open_discrete_shape, dmod.default_shape)
                    shape_str = join([*map(str, eff_shape)], ',') if exists(eff_shape) else None
                    prefix, _ = get_cached_discrete_frame(self, dmod, shape_str)
                    if last_edge_id != dmod.sod_id:
                        pref_dev = prefix if frame_dev.type == 'cpu' else prefix.to(frame_dev)
                        prepared.append((pref_dev, False) if not_attended else pref_dev)
                    prepared.append(maybe_rewrap(discrete_item))
                    last_edge_id = None
                else:
                    shape_str = join([*map(str, tokens.shape)], ',') if needs_discrete_meta(dmod, tokens) else None
                    prefix, suffix = get_cached_discrete_frame(self, dmod, shape_str)
                    pref_dev = prefix if frame_dev.type == 'cpu' else prefix.to(frame_dev)
                    suff_dev = suffix if frame_dev.type == 'cpu' else suffix.to(frame_dev)
                    append_framed(discrete_item, dmod.sod_id, dmod.eod_id, pref_dev, suff_dev, not_attended)
                continue

            modality_id = target
            ext_key = self.continuous_id_to_key[modality_id]
            mod = self.get_modality_info_by_slot(modality_id)
            modality = encoded_by_ind[ind]
            validate_modality(modality, modality_id, self)
            modality_item = (ext_key, modality, loss_weight) if exists(loss_weight) else (ext_key, modality)
            meta_shape = tuple(modality.shape[1:]) if mod.channel_first_latent else tuple(modality.shape[:-1])
            shape_str = join([*map(str, meta_shape)], ',')
            mk = (shape_str, modality_id)
            cached_ps = local_pref_cache.get(mk)
            if not exists(cached_ps):
                meta_t, shape_t, som_t, eom_t = get_cached_meta_tokens(self, frame_dev, shape_str, modality_id)
                cached_ps = (cat((meta_t, shape_t, som_t)), eom_t)
                local_pref_cache[mk] = cached_ps
            append_framed(modality_item, mod.som_id, mod.eom_id, cached_ps[0], cached_ps[1], not_attended)

        return prepared

    def _projected_modality_shape(self, latent: Tensor, mod: ModalityInfo) -> tuple[int, ...]:
        if _is_shape_preserving_proj(mod.latent_to_model):
            return tuple(latent.shape[1:]) if mod.channel_first_latent else tuple(latent.shape[:-1])
        with torch.no_grad():
            proj = mod.latent_to_model(latent.unsqueeze(0))
        return tuple(proj.shape[1:-1])

    def _proj_shape_for_latent_shape(self, mod: ModalityInfo, lat_shape: tuple[int, ...]) -> tuple[int, ...]:
        if _is_shape_preserving_proj(mod.latent_to_model):
            return lat_shape
        dummy_shape = (1, mod.dim_latent, *lat_shape) if mod.channel_first_latent else (1, *lat_shape, mod.dim_latent)
        with torch.no_grad():
            return tuple(mod.latent_to_model(torch.zeros(dummy_shape, device = self.device, dtype = self.zero.dtype)).shape[1:-1])

    def _finalize_prompt_sample(
        self,
        prepared: ModalitySample,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None,
        *,
        prepend_sos: bool = True
    ) -> tuple[ModalitySample, ModalityKey | None, tuple[int, ...] | None]:
        sos_dev = torch.device('cpu') if (prepared and is_int_tensor(prepared[0]) and prepared[0].device.type == 'cpu') else self.device
        parts = [tensor([self.sos_id], device = sos_dev), *prepared] if prepend_sos else list(prepared)
        sample = concat_contiguous_text(parts) if parts else []
        if not sample:
            _, _, forced_tokens, _ = self._resolve_forced_tokens(force_modality_at_start)
            assert exists(forced_tokens), 'prompt cannot be empty when `prepend_sos = False` and no modality is forced'
            sample = [forced_tokens]
            forced_id, forced_shape = parse_forced_modality_at_start(force_modality_at_start)
            return sample, forced_id, forced_shape
        sample = self._move_text_items_to_device(sample, self.device)
        return self.maybe_force_modality_at_start(sample, force_modality_at_start)

    def prepare_prompt_sample(
        self,
        prompt: SamplePrompt,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None,
        *,
        prepend_sos: bool = True,
        schema: SampleSchema | None = None
    ) -> tuple[ModalitySample, ModalityKey | None, tuple[int, ...] | None]:
        """ normalize a prompt into a full sample of [sos] + prompt parts, with any forced modality at start, returning the forced modality type and shape """
        return self._finalize_prompt_sample(self.prepare_prompt_parts(prompt, schema = schema), force_modality_at_start, prepend_sos = prepend_sos)

    def _normalize_raw_prompt_parts(self, prompt: SamplePrompt, *, schema: SampleSchema | None = None) -> list[Any]:
        if not exists(prompt):
            return []
        if isinstance(prompt, ModalitySample) and not prompt.has_raw:
            return list(prompt)
        return normalize_prompt_items(self, prompt, schema = schema, allow_generate = False)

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

    def _learned_reachability(
        self,
        parsed_parts: list,
        item_info: list,
        eff_rules: Tensor,
        *,
        prefix_metas: list[ChunkMeta] | None = None,
        prepend_sos: bool | int = False,
        start_user_idx: int = 0,
        user_chunk_mask: Tensor | None = None,
        skip_indices: set[int] | None = None
    ) -> dict[int, bool]:
        if not any(p.is_learned for p in parsed_parts):
            return {}
        metas = list(prefix_metas) if exists(prefix_metas) else []
        if prepend_sos is not False:
            metas.append(ChunkMeta(attn_mod_id = 0, kind = 'sos'))

        uid, idx_to_cid = start_user_idx, {}
        for idx, (p, info) in enumerate(zip(parsed_parts, item_info)):
            if skip_indices and idx in skip_indices:
                continue
            idx_to_cid[idx] = len(metas)
            not_att = (normalize_item_spec(p.outer.loss_weight)[1] if exists(p.outer) else False) if p.is_learned else info[3]
            metas.append(build_chunk_meta(self, p, info, uid, not_att))
            uid += 1

        attn = build_sample_chunk_attn(metas, eff_rules, self.attn_mod_key_to_id, self._attn_cross_levels, user_chunk_mask = user_chunk_mask)
        reach = compute_learned_attended(metas, attn)
        return {idx: reach.get(cid, False) for idx, cid in idx_to_cid.items() if parsed_parts[idx].is_learned}

    def _embed_chunked_parts_batch(
        self,
        specs: list[tuple[list[Any], dict]]
    ) -> list[EmbeddedChunks]:
        if not specs:
            return []

        device = self.device
        parsed_specs = []
        enc_run_jobs: list[tuple[int, int, str, Tensor, Any]] = []
        enc_raw_jobs: list[tuple[int, int, str, Tensor, Any]] = []

        # pass 1: parse all specs & gather all discrete/continuous tensors across the batch

        for s_idx, (raw_parts, kw) in enumerate(specs):
            prepend_sos = kw.get('prepend_sos', False)
            force_modality_at_start = kw.get('force_modality_at_start', None)
            run_encoders = kw.get('run_encoders', True)
            start_user_idx = kw.get('start_user_idx', 0)
            rules_cpu = kw.get('rules_cpu', None)
            user_chunk_mask = kw.get('user_chunk_mask', None)
            prefix_metas = kw.get('prefix_metas', None)
            eff_rules = default(rules_cpu, self._effective_attn_rules_cpu())

            parsed_parts = [unwrap_chunk_item(self, raw_item) for raw_item in raw_parts]
            part_parsed = [None if p.is_learned else self.parse_item(p.inner) for p in parsed_parts]

            if exists(user_chunk_mask) and start_user_idx > 0:
                um_cpu = user_chunk_mask.detach().cpu()
                assert not bool(um_cpu[:start_user_idx, start_user_idx:].any()), \
                    'chunk_attn_mask cannot allow a frozen prefilled prefix chunk to attend to a newly appended suffix chunk'

            item_info = [
                None if p.is_learned else (info[0], info[1], info[2], normalize_item_spec(resolve_chunk_loss_weight(p.outer, info[3]))[1])
                for p, info in zip(parsed_parts, part_parsed)
            ]
            pf = scan_preframed_items(
                self, parsed_parts, item_info,
                allow_trailing_open = not exists(force_modality_at_start),
                keep_empty_text = exists(user_chunk_mask)
            )
            learned_reachable_by_idx = self._learned_reachability(
                parsed_parts, item_info, eff_rules,
                prefix_metas = prefix_metas, prepend_sos = prepend_sos,
                start_user_idx = start_user_idx, user_chunk_mask = user_chunk_mask,
                skip_indices = pf.drop_empty
            )

            for idx, p in enumerate(parsed_parts):
                if idx in pf.drop_empty or p.is_learned:
                    continue
                kind, raw_tensor, target, _ = item_info[idx]
                if kind in ('discrete', 'continuous'):
                    (enc_run_jobs if run_encoders else enc_raw_jobs).append((s_idx, idx, kind, raw_tensor, target))

            parsed_specs.append((kw, eff_rules, parsed_parts, item_info, pf, learned_reachable_by_idx))

        # pass 2: batched encode, normalize, latent_to_model & pos_emb across all specs & slices

        encoded_map: dict[tuple[int, int], Tensor] = {}
        if enc_run_jobs:
            enc_res = self._batch_encode_prompt_items([(k, t, tgt) for _, _, k, t, tgt in enc_run_jobs], run_encoders = True)
            for (s_idx, idx, *_), res in zip(enc_run_jobs, enc_res):
                encoded_map[(s_idx, idx)] = res
        for s_idx, idx, _, raw_t, _ in enc_raw_jobs:
            encoded_map[(s_idx, idx)] = raw_t.to(device)

        cont_groups: dict[tuple[int, tuple[int, ...]], list[tuple[int, int, Tensor]]] = defaultdict(list)
        for s_idx, idx, kind, _, target in (*enc_run_jobs, *enc_raw_jobs):
            if kind == 'continuous':
                t = encoded_map[(s_idx, idx)]
                cont_groups[(target, tuple(t.shape))].append((s_idx, idx, t))

        cont_emb_map: dict[tuple[int, int], tuple[Tensor, tuple[int, ...]]] = {}
        for (target, _), entries in cont_groups.items():
            mod = self.get_modality_info_by_slot(target)
            stacked = stack([t for _, _, t in entries], dim = 0)
            enc_axial = tuple(stacked.shape[2:]) if mod.channel_first_latent else tuple(stacked.shape[1:-1])
            proj = mod.latent_to_model(stacked)
            proj_axial = tuple(proj.shape[1:-1])
            proj_flat = proj.reshape(len(entries), -1, self.dim)
            if exists(mod.pos_emb_mlp) and len(proj_axial) > 0:
                proj_flat = proj_flat + mod.pos_emb_mlp(tensor(proj_axial, device = device), flatten = True)
            for (s_idx, idx, _), emb in zip(entries, proj_flat.unbind(0)):
                cont_emb_map[(s_idx, idx)] = (emb, enc_axial)

        # pass 3: build per-spec layouts and collect all text IDs for one single text_embed call

        all_text_ids: list[Tensor] = []
        all_text_lens: list[int] = []
        staged_specs = []

        for s_idx, (kw, eff_rules, parsed_parts, item_info, pf, learned_reachable_by_idx) in enumerate(parsed_specs):
            prepend_sos = kw.get('prepend_sos', False)
            force_modality_at_start = kw.get('force_modality_at_start', None)
            context_time = kw.get('context_time', 1.)
            cont_times = kw.get('cont_times', None)
            null_text = kw.get('null_text', False)
            start_chunk_id = kw.get('start_chunk_id', 0)
            start_user_idx = kw.get('start_user_idx', 0)
            start_rot = kw.get('start_rot', 0)
            skip_non_attended_learned = kw.get('skip_non_attended_learned', False)
            open_last_discrete = kw.get('open_last_discrete', False)
            open_discrete_shape = kw.get('open_discrete_shape', None)

            segments: list[tuple[str, Any]] = []
            slot_spans: list[tuple[int, int, float | Tensor]] = []
            rot_spans_cpu: list[Tensor] = []
            mod_id_spans_cpu: list[tuple[int, int]] = []
            cid_spans_cpu: list[tuple[int, int]] = []
            role_spans_cpu: list[tuple[int, int]] = []
            exp_spans_cpu: list[tuple[int, int]] = []
            is_mod_spans_cpu: list[tuple[int, int]] = []
            no_pos_q_spans_cpu: list[tuple[int, int]] = []
            no_pos_k_spans_cpu: list[tuple[int, int]] = []
            chunk_metas, chunk_rot_ends, p_chunks, c_token_locs = [], [], [], []
            p_fixed_starts: dict[int, int] = {}
            offset, rot, num_cont, next_cid, next_uid = 0, start_rot, 0, start_chunk_id, start_user_idx
            open_discrete_meta: tuple[ModalityKey, tuple[int, ...] | None, int] | None = None
            last_token_id: int | None = None
            has_pad_roles = False

            def emit_meta(
                ln: int,
                *,
                time_val: float | Tensor | None,
                is_mod: bool,
                rot_span: Tensor,
                mod_id: int,
                cid: int,
                role: int,
                rot_advance: int,
                expert_id: int = 0,
                no_pos_q: bool = False,
                no_pos_k: bool = False,
            ):
                nonlocal offset, rot, last_token_id, has_pad_roles
                if is_mod:
                    slot_spans.append((offset, offset + ln, time_val))
                    is_mod_spans_cpu.append((offset, offset + ln))
                    last_token_id = None
                if role == ROLE_PAD:
                    has_pad_roles = True
                if no_pos_q:
                    no_pos_q_spans_cpu.append((offset, offset + ln))
                if no_pos_k:
                    no_pos_k_spans_cpu.append((offset, offset + ln))
                rot_spans_cpu.append(rot_span)
                mod_id_spans_cpu.append((offset, offset + ln, mod_id))
                cid_spans_cpu.append((offset, offset + ln, cid))
                role_spans_cpu.append((offset, offset + ln, role))
                if expert_id != 0:
                    exp_spans_cpu.append((offset, offset + ln, expert_id))
                offset += ln
                rot += rot_advance

            def emit_text(ids: Tensor, mod_id: int, cid: int, role: int, *, apply_null: bool, expert_id: int = 0):
                nonlocal last_token_id
                ids = ids.reshape(-1)
                ln = ids.numel()
                if ln == 0:
                    return
                if apply_null and null_text:
                    ids = torch.where((ids >= 0) & (ids < self.null_text_id), self.null_text_id, ids)
                last_token_id = int(ids[-1].item()) if ids.device.type == 'cpu' else None
                t_slot = len(all_text_ids)
                all_text_ids.append(ids)
                all_text_lens.append(ln)
                segments.append(('text', t_slot))
                emit_meta(
                    ln, time_val = None, is_mod = False,
                    rot_span = torch.arange(rot, rot + ln, dtype = torch.long),
                    mod_id = mod_id, cid = cid, role = role, rot_advance = ln, expert_id = expert_id
                )

            if prepend_sos is not False:
                cid, next_cid = next_cid, next_cid + 1
                custom_sos = not isinstance(prepend_sos, bool)
                sos_t = tensor([prepend_sos if custom_sos else self.sos_id], dtype = torch.long)
                emit_text(sos_t, 0, cid, ROLE_CAUSAL, apply_null = not custom_sos)
                chunk_metas.append(ChunkMeta(attn_mod_id = 0, kind = 'sos'))
                chunk_rot_ends.append(rot)

            for idx, p in enumerate(parsed_parts):
                if idx in pf.drop_empty:
                    continue
                cid, uid = next_cid, next_uid

                if p.is_learned:
                    info = self.get_learned_token_info(p.token_key)
                    mod_id = self.attn_mod_key_to_id[p.token_key]
                    eff_lw = resolve_learned_loss_weight(p.outer, p.inner, p.token_key)
                    not_attended = normalize_item_spec(eff_lw)[1] if exists(eff_lw) else False
                    rule_attended = skip_non_attended_learned and is_learned_attended_by_rules(
                        p.spec, mod_id, self.attn_mod_kinds, eff_rules, key_to_id = self.attn_mod_key_to_id
                    )
                    attended = (not not_attended) and (learned_reachable_by_idx.get(idx, False) or rule_attended)
                    learned_meta = replace(build_chunk_meta(self, p, None, uid, not_attended), in_p_stream = not attended)
                    pw = 0 if not_attended else chunk_pos_width(learned_meta, self)

                    if skip_non_attended_learned and not attended:
                        rot += pw
                        continue

                    next_cid, next_uid = next_cid + 1, next_uid + 1
                    chunk_metas.append(learned_meta)

                    if not attended:
                        p_chunks.append((cid, p.token_key, info.num_tokens, p.token_embed))
                        if pw > 0:
                            p_fixed_starts[cid] = rot
                            rot += pw
                            chunk_rot_ends.append(rot)
                        else:
                            chunk_rot_ends.append(-1)
                    else:
                        emb = self.get_learned_token_embed(p.token_key, p.token_embed)
                        ln = emb.shape[0]
                        eff_pw = min(pw, ln)
                        role = chunk_token_role('learned', self_attn_rule(eff_rules, mod_id), not_attended)
                        c_token_locs.append((cid, offset, offset + ln, p.token_key))
                        no_pos_q, no_pos_k = chunk_no_pos_flags(learned_meta, self.attn_mod_without_pos)
                        segments.append(('emb', emb))
                        emit_meta(
                            ln, time_val = None, is_mod = False,
                            rot_span = learned_rotary_span(rot, ln, eff_pw),
                            mod_id = mod_id, cid = cid, role = role, rot_advance = eff_pw,
                            expert_id = self.attn_mod_to_expert[mod_id],
                            no_pos_q = no_pos_q,
                            no_pos_k = no_pos_k and not not_attended
                        )
                        chunk_rot_ends.append(rot)
                    continue

                validate_non_learned_chunk_spec(p.spec)

                kind, _, target, not_attended = item_info[idx]
                next_cid, next_uid = next_cid + 1, next_uid + 1
                meta = build_chunk_meta(self, p, item_info[idx], uid, not_attended)
                chunk_metas.append(meta)
                mod_id = meta.attn_mod_id

                if kind == 'text':
                    role = chunk_token_role('text', self_attn_rule(eff_rules, 0), not_attended)
                    emit_text(pf.text_slices[idx], 0, cid, role, apply_null = True)
                    chunk_rot_ends.append(rot)
                    continue

                if kind == 'discrete':
                    dmod = self.get_discrete_modality_info(target)
                    is_open_tail = open_last_discrete and idx == len(parsed_parts) - 1
                    enc_in = encoded_map[(s_idx, idx)]
                    tokens = validate_discrete_tokens(enc_in, dmod, check_ndim = not is_open_tail).to(device)
                    eff_open_shape = default(open_discrete_shape, dmod.default_shape) if is_open_tail else None
                    shape_str = (
                        (join([*map(str, eff_open_shape)], ',') if exists(eff_open_shape) else None)
                        if is_open_tail else
                        (join([*map(str, tokens.shape)], ',') if needs_discrete_meta(dmod, tokens) else None)
                    )
                    prefix, suffix = get_cached_discrete_frame(self, dmod, shape_str)
                    shifted = tokens.reshape(-1).long() + dmod.token_offset
                    role = chunk_token_role('discrete', self_attn_rule(eff_rules, mod_id), not_attended)
                    emit_text(pf.pref_frames.get(idx, prefix), mod_id, cid, role, apply_null = False)
                    emit_text(shifted, mod_id, cid, role, apply_null = False, expert_id = self.attn_mod_to_expert[mod_id])
                    if is_open_tail:
                        open_discrete_meta = (dmod.key, eff_open_shape, int(shifted.numel()))
                    else:
                        emit_text(pf.suff_frames.get(idx, suffix), mod_id, cid, role, apply_null = False)
                    chunk_rot_ends.append(rot)
                    continue

                # continuous modality (already batched-projected in pass 2)
                emb, enc_axial = cont_emb_map[(s_idx, idx)]
                if idx in pf.pref_frames and idx in pf.suff_frames:
                    pref_t, suff_t = pf.pref_frames[idx], pf.suff_frames[idx]
                else:
                    meta_t, shape_t, som_t, eom_t = get_cached_meta_tokens(self, torch.device('cpu'), join([*map(str, enc_axial)], ','), target)
                    pref_t = pf.pref_frames[idx] if idx in pf.pref_frames else cat((meta_t, shape_t, som_t))
                    suff_t = pf.suff_frames.get(idx, eom_t)
                emit_text(pref_t, mod_id, cid, ROLE_PAD if not_attended else ROLE_PREFIX_FRAME, apply_null = False)

                if exists(cont_times):
                    t_val = cont_times if cont_times.ndim == 0 else (cont_times[num_cont] if num_cont < cont_times.numel() else context_time)
                else:
                    t_val = context_time
                ln = emb.shape[0]
                cont_role = chunk_token_role('continuous', self_attn_rule(eff_rules, mod_id), not_attended)
                segments.append(('emb', emb))
                emit_meta(
                    ln, time_val = t_val, is_mod = True,
                    rot_span = torch.full((ln,), rot, dtype = torch.long),
                    mod_id = mod_id, cid = cid, role = cont_role, rot_advance = 1,
                    expert_id = self.attn_mod_to_expert[mod_id]
                )
                num_cont += 1

                emit_text(suff_t, mod_id, cid, ROLE_PAD if not_attended else ROLE_SUFFIX_FRAME, apply_null = False)
                chunk_rot_ends.append(rot)

            _, _, forced_tokens, forced_mod_id = self._resolve_forced_tokens(force_modality_at_start, device = torch.device('cpu'))
            tail_frame = (forced_tokens, forced_mod_id) if exists(forced_tokens) else pf.trailing_open
            forced_tail_len = 0
            pre_forced_rot = None

            if exists(tail_frame):
                frame_ids, f_mod_id = tail_frame
                pre_forced_rot = rot
                forced_tail_len = int(frame_ids.numel())
                emit_text(frame_ids, f_mod_id, next_cid, ROLE_CAUSAL, apply_null = False)
                chunk_metas.append(ChunkMeta(attn_mod_id = f_mod_id, kind = 'forced'))
                chunk_rot_ends.append(rot)

            last_chunk_id = cid_spans_cpu[-1][2] if cid_spans_cpu else None
            staged_specs.append((
                offset, segments, tuple(slot_spans), rot_spans_cpu,
                mod_id_spans_cpu, cid_spans_cpu, role_spans_cpu, exp_spans_cpu,
                is_mod_spans_cpu, no_pos_q_spans_cpu, no_pos_k_spans_cpu,
                chunk_metas, chunk_rot_ends, p_chunks, c_token_locs,
                num_cont, rot, open_discrete_meta, p_fixed_starts or None,
                bool(no_pos_q_spans_cpu), bool(no_pos_k_spans_cpu), has_pad_roles,
                forced_tail_len, pre_forced_rot, last_chunk_id, last_token_id
            ))

        # single batched text_embed lookup across all specs & framing/text spans

        if all_text_ids:
            cpu_slots = [(i, t) for i, t in enumerate(all_text_ids) if t.device != device]
            if len(cpu_slots) == len(all_text_ids):
                flat_ids = (all_text_ids[0] if len(all_text_ids) == 1 else cat(all_text_ids, dim = 0)).to(device)
            elif not cpu_slots:
                flat_ids = all_text_ids[0] if len(all_text_ids) == 1 else cat(all_text_ids, dim = 0)
            else:
                c_lens = [t.numel() for _, t in cpu_slots]
                moved_cpu = (cpu_slots[0][1] if len(cpu_slots) == 1 else cat([t for _, t in cpu_slots], dim = 0)).to(device)
                moved_splits = moved_cpu.split(c_lens, dim = 0) if len(cpu_slots) > 1 else (moved_cpu,)
                dev_ids = list(all_text_ids)
                for (i, _), m in zip(cpu_slots, moved_splits):
                    dev_ids[i] = m
                flat_ids = dev_ids[0] if len(dev_ids) == 1 else cat(dev_ids, dim = 0)
            flat_text_embs = self.text_embed(self.mask_padding_tokens(flat_ids))
            text_embs_split = flat_text_embs.split(all_text_lens, dim = 0) if len(all_text_lens) > 1 else (flat_text_embs,)
        else:
            text_embs_split = ()

        # assemble CPU metadata across all non-empty specs and transfer to device in ONE coalesced batch

        toks_per_spec: list[Tensor] = []
        nonempty_idx: list[int] = []
        nonempty_lens: list[int] = []
        meta_long_list: list[Tensor] = []
        meta_bool_list: list[Tensor] = []
        exps_cpu_map: dict[int, Tensor] = {}
        float_time_idx: list[int] = []
        float_time_lens: list[int] = []
        float_time_cpus: list[Tensor] = []
        tensor_time_map: dict[int, Tensor] = {}
        out_dtype = self.zero.dtype

        for si, (
            total_len, segments, slot_spans, rot_spans_cpu,
            mod_id_spans_cpu, cid_spans_cpu, role_spans_cpu, exp_spans_cpu,
            is_mod_spans_cpu, no_pos_q_spans_cpu, no_pos_k_spans_cpu,
            *_rest
        ) in enumerate(staged_specs):
            if total_len == 0:
                toks_per_spec.append(torch.empty((0, self.dim), device = device, dtype = self.zero.dtype))
                continue
            emb_parts = [text_embs_split[val] if kind == 'text' else val for kind, val in segments]
            toks = emb_parts[0] if len(emb_parts) == 1 else cat(emb_parts, dim = 0)
            out_dtype = toks.dtype
            toks_per_spec.append(toks)

            meta_long_cpu = torch.zeros((5, total_len), dtype = torch.int64)
            meta_long_cpu[0] = rot_spans_cpu[0] if len(rot_spans_cpu) == 1 else cat(rot_spans_cpu, dim = 0)
            for s, e, v in mod_id_spans_cpu:
                meta_long_cpu[1, s:e] = v
            for s, e, v in cid_spans_cpu:
                meta_long_cpu[2, s:e] = v
            for s, e, v in role_spans_cpu:
                meta_long_cpu[3, s:e] = v
            for s, e, v in exp_spans_cpu:
                meta_long_cpu[4, s:e] = v
            exps_cpu_map[si] = meta_long_cpu[4]

            meta_bool_cpu = torch.zeros((3, total_len), dtype = torch.bool)
            for s, e in is_mod_spans_cpu:
                meta_bool_cpu[0, s:e] = True
            for s, e in no_pos_q_spans_cpu:
                meta_bool_cpu[1, s:e] = True
            for s, e in no_pos_k_spans_cpu:
                meta_bool_cpu[2, s:e] = True

            nonempty_idx.append(si)
            nonempty_lens.append(total_len)
            meta_long_list.append(meta_long_cpu)
            meta_bool_list.append(meta_bool_cpu)

            has_tensor_time = any(is_tensor(tv) for _, _, tv in slot_spans)
            if not has_tensor_time:
                t_cpu = torch.zeros((total_len,), dtype = toks.dtype)
                for s, e, tv in slot_spans:
                    t_cpu[s:e] = float(tv)
                float_time_idx.append(si)
                float_time_lens.append(total_len)
                float_time_cpus.append(t_cpu)
            else:
                t_dev = torch.zeros((total_len,), device = device, dtype = toks.dtype)
                for s, e, tv in slot_spans:
                    t_dev[s:e] = tv.to(device = device, dtype = toks.dtype) if is_tensor(tv) else float(tv)
                tensor_time_map[si] = t_dev

        long_dev_map: dict[int, Tensor] = {}
        bool_dev_map: dict[int, Tensor] = {}
        if nonempty_idx:
            all_long_dev = (meta_long_list[0] if len(meta_long_list) == 1 else cat(meta_long_list, dim = 1)).to(device)
            all_bool_dev = (meta_bool_list[0] if len(meta_bool_list) == 1 else cat(meta_bool_list, dim = 1)).to(device)
            long_splits = all_long_dev.split(nonempty_lens, dim = 1) if len(nonempty_lens) > 1 else (all_long_dev,)
            bool_splits = all_bool_dev.split(nonempty_lens, dim = 1) if len(nonempty_lens) > 1 else (all_bool_dev,)
            for si, ld, bd in zip(nonempty_idx, long_splits, bool_splits):
                long_dev_map[si] = ld
                bool_dev_map[si] = bd

        if float_time_idx:
            all_ft_dev = (float_time_cpus[0] if len(float_time_cpus) == 1 else cat(float_time_cpus, dim = 0)).to(device)
            ft_splits = all_ft_dev.split(float_time_lens, dim = 0) if len(float_time_lens) > 1 else (all_ft_dev,)
            for si, td in zip(float_time_idx, ft_splits):
                tensor_time_map[si] = td

        empty_t = torch.empty((0,), device = device, dtype = out_dtype)
        empty_b = torch.empty((0,), device = device, dtype = torch.bool)
        empty_l = torch.empty((0,), device = device, dtype = torch.long)
        empty_l_cpu = torch.empty((0,), dtype = torch.int64)

        results: list[EmbeddedChunks] = []
        for si, (
            total_len, _segments, slot_spans, *_meta_spans,
            chunk_metas, chunk_rot_ends, p_chunks, c_token_locs,
            num_cont, next_rot, open_discrete_meta, p_fixed_starts,
            has_npq, has_npk, has_pad_roles, forced_tail_len, pre_forced_rot, last_chunk_id, last_token_id
        ) in enumerate(staged_specs):
            toks = toks_per_spec[si]
            if total_len == 0:
                times_out, is_mod_out, no_pos_q_out, no_pos_k_out = empty_t, empty_b, empty_b, empty_b
                rot_out = mod_ids_out = cids_out = roles_out = exps_out = empty_l
                exps_cpu = empty_l_cpu
            else:
                rot_out, mod_ids_out, cids_out, roles_out, exps_out = long_dev_map[si].unbind(0)
                is_mod_out, no_pos_q_out, no_pos_k_out = bool_dev_map[si].unbind(0)
                times_out = tensor_time_map[si]
                exps_cpu = exps_cpu_map[si]

            results.append(EmbeddedChunks(
                toks, times_out, is_mod_out, rot_out, mod_ids_out, cids_out, roles_out, exps_out, no_pos_q_out, no_pos_k_out,
                chunk_metas, chunk_rot_ends, p_chunks, c_token_locs, num_cont, next_rot, open_discrete_meta,
                p_fixed_starts, exps_cpu, slot_spans,
                has_npq, has_npk, has_pad_roles, forced_tail_len, pre_forced_rot, last_chunk_id, last_token_id
            ))

        return results

    def _embed_chunked_parts(
        self,
        raw_parts: list[Any],
        **kwargs
    ) -> EmbeddedChunks:
        return self._embed_chunked_parts_batch([(raw_parts, kwargs)])[0]

    def _run_chunked_transformer(
        self,
        rows: list[_ChunkedRow],
        *,
        max_prefix: int,
        max_chunks: int,
        max_step: int,
        return_kv_cache: bool = False
    ):
        device = self.device
        total_rows = len(rows)
        has_prefix = any(exists(r.prefix) for r in rows)
        any_no_pos_q = any(r.has_no_pos_q for r in rows)
        any_no_pos_k = any(
            r.has_no_pos_k or (exists(r.prefix) and exists(r.prefix.cache_no_pos_keys))
            for r in rows
        )
        total_kv = max_prefix + max_step

        uniform_step = all(r.tokens.shape[0] == max_step for r in rows)
        uniform_prefix = has_prefix and all(exists(r.prefix) and r.prefix.seq_len == max_prefix for r in rows)
        uniform_fast = uniform_step and (not has_prefix or uniform_prefix) and not any_no_pos_q and not any_no_pos_k

        prefix_rot_pos = None
        no_pos_keys = None
        if uniform_fast:
            if has_prefix:
                cache_tensor = cat([_ensure_device(r.prefix.cache, device) for r in rows], dim = 2)
                pre_cids = stack([_ensure_device(r.prefix.cache_chunk_ids, device) for r in rows], dim = 0)
                pre_roles = stack([_ensure_device(r.prefix.cache_roles, device) for r in rows], dim = 0)
                tok_chunk_id = cat((pre_cids, stack([r.chunk_ids for r in rows], dim = 0)), dim = 1)
                tok_role = cat((pre_roles, stack([r.roles for r in rows], dim = 0)), dim = 1)
            else:
                cache_tensor = None
                tok_chunk_id = stack([r.chunk_ids for r in rows], dim = 0)
                tok_role = stack([r.roles for r in rows], dim = 0)

            ca0 = rows[0].chunk_attn
            if ca0.shape[0] == max_chunks and all(r.chunk_attn is ca0 for r in rows):
                chunk_attn_padded = _ensure_device(ca0, device).unsqueeze(0).expand(total_rows, -1, -1)
            elif all(r.chunk_attn.shape[0] == max_chunks for r in rows):
                chunk_attn_padded = stack([_ensure_device(r.chunk_attn, device) for r in rows], dim = 0)
            else:
                chunk_attn_padded = torch.zeros((total_rows, max_chunks, max_chunks), device = device, dtype = torch.bool)
                for b, r in enumerate(rows):
                    n_b = r.chunk_attn.shape[0]
                    chunk_attn_padded[b, :n_b, :n_b] = _ensure_device(r.chunk_attn, device)
        else:
            tok_chunk_id = torch.full((total_rows, total_kv), -1, device = device, dtype = torch.long)
            tok_role = torch.full((total_rows, total_kv), ROLE_PAD, device = device, dtype = torch.long)
            chunk_attn_padded = torch.zeros((total_rows, max_chunks, max_chunks), device = device, dtype = torch.bool)
            cache_rows = [] if has_prefix else None
            prefix_rot_pos = torch.zeros((total_rows, max_prefix), device = device, dtype = torch.long) if (any_no_pos_q and has_prefix) else None
            no_pos_keys = torch.zeros((total_rows, total_kv), device = device, dtype = torch.bool) if any_no_pos_k else None

            for b, r in enumerate(rows):
                s_len = r.tokens.shape[0]
                if exists(r.prefix):
                    pre = r.prefix
                    cache_rows.append(pad_right_at_dim_to(pre.cache.to(device), max_prefix, dim = -2))
                    tok_chunk_id[b, :pre.seq_len] = pre.cache_chunk_ids.to(device)
                    tok_role[b, :pre.seq_len] = pre.cache_roles.to(device)
                    if exists(prefix_rot_pos):
                        assert exists(pre.cache_rot_pos), 'PrefilledContext is missing `cache_rot_pos` required for `attend_without_pos`'
                        rot_pre = pre.cache_rot_pos.to(device)
                        if exists(pre.cache_no_pos_keys):
                            rot_pre = torch.where(pre.cache_no_pos_keys.to(device), 0, rot_pre)
                        prefix_rot_pos[b, :pre.seq_len] = rot_pre
                    if exists(no_pos_keys):
                        if exists(pre.cache_no_pos_keys):
                            no_pos_keys[b, :pre.seq_len] = pre.cache_no_pos_keys.to(device)
                        no_pos_keys[b, max_prefix : max_prefix + s_len] = r.no_pos_k
                    tok_chunk_id[b, max_prefix : max_prefix + s_len] = r.chunk_ids
                    tok_role[b, max_prefix : max_prefix + s_len] = r.roles
                else:
                    tok_chunk_id[b, :s_len] = r.chunk_ids
                    tok_role[b, :s_len] = r.roles
                    if exists(no_pos_keys):
                        no_pos_keys[b, :s_len] = r.no_pos_k
                n_b = r.chunk_attn.shape[0]
                chunk_attn_padded[b, :n_b, :n_b] = r.chunk_attn if r.chunk_attn.device == device else r.chunk_attn.to(device)
            cache_tensor = cat(cache_rows, dim = 2) if has_prefix else None

        tokens_in = _stack_or_pad([r.tokens for r in rows])

        no_pos_queries = no_pos_queries_cpu = prefix_rotary_emb = None
        if any_no_pos_q:
            no_pos_queries = _stack_or_pad([r.no_pos_q for r in rows], value = False)
            step_is_pad = tok_role[:, max_prefix : max_prefix + max_step] == ROLE_PAD
            if bool((no_pos_queries | step_is_pad).all().item()):
                no_pos_queries = torch.ones_like(no_pos_queries)
            no_pos_queries_cpu = no_pos_queries.detach().cpu()
            if exists(prefix_rot_pos):
                prefix_rotary_emb = self._rotary_emb_for(prefix_rot_pos)

        no_pos_keys_cpu = no_pos_keys.detach().cpu() if exists(no_pos_keys) else None
        chunk_kw = self._chunk_attn_kwargs(tokens_in, tok_chunk_id, tok_role, chunk_attn_padded, q_offset = max_prefix)
        chunk_meta_for_no_pos = (tok_chunk_id, tok_role, chunk_attn_padded, max_prefix) if ((any_no_pos_q or any_no_pos_k) and 'block_mask' in chunk_kw) else None

        # build zero-sync ExpertRoute when CPU expert IDs are available

        expert_ids_arg = None
        if self.num_experts > 1:
            if all(exists(r.expert_ids_cpu) for r in rows):
                exp_cpu = _stack_or_pad([r.expert_ids_cpu for r in rows], value = 0)
                expert_ids_arg = build_expert_route(None, self.num_experts, ids_cpu = exp_cpu, device = device)
            else:
                expert_ids_arg = _stack_or_pad([r.expert_ids for r in rows], value = 0)

        # build compact deduplicated SlotTimeCond so prefill / extend_prefill / cached forward_learned_tokens
        # never project to_time_cond / to_film / to_ada_ln_zero per token or on text/framing tokens

        slot_time_cond = None
        if use_compact_time_cond_enabled() and max_step > 0 and all(exists(r.slot_spans) for r in rows):
            slot_idx_cpu = torch.zeros((total_rows, max_step), dtype = torch.int64)
            float_slot_map: dict[float, int] = {}
            tensor_slot_map: dict[int, int] = {}
            compact_vals: list[Tensor] = []
            next_slot = 1

            for b, r in enumerate(rows):
                for s, e, t_val in r.slot_spans:
                    if e <= s:
                        continue
                    if not is_tensor(t_val):
                        fv = float(t_val)
                        sid = float_slot_map.get(fv)
                        if not exists(sid):
                            sid = next_slot
                            next_slot += 1
                            float_slot_map[fv] = sid
                            compact_vals.append(tensor([fv], device = device, dtype = tokens_in.dtype))
                    else:
                        tid = id(t_val)
                        sid = tensor_slot_map.get(tid)
                        if not exists(sid):
                            sid = next_slot
                            next_slot += 1
                            tensor_slot_map[tid] = sid
                            compact_vals.append(t_val.reshape(1).to(device = device, dtype = tokens_in.dtype))
                    slot_idx_cpu[b, s:e] = sid

            compact_times = cat(compact_vals, dim = 0) if compact_vals else tokens_in.new_empty((0,))
            slot_time_cond = build_chunked_slot_time_cond(slot_idx_cpu, compact_times, device)

        return self.transformer(
            tokens_in,
            times = None if exists(slot_time_cond) else _stack_or_pad([r.times for r in rows]),
            rotary_emb = self._rotary_emb_for(_stack_or_pad([r.rot_pos for r in rows], value = 0)),
            is_any_modality = None if exists(slot_time_cond) else _stack_or_pad([r.is_mod for r in rows], value = False),
            cache = cache_tensor,
            decode_length = max_step if has_prefix else None,
            return_kv_cache = return_kv_cache,
            expert_ids = expert_ids_arg,
            slot_time_cond = slot_time_cond,
            no_pos_queries = no_pos_queries,
            no_pos_keys = no_pos_keys,
            prefix_rotary_emb = prefix_rotary_emb,
            _no_pos_queries_cpu = no_pos_queries_cpu,
            _no_pos_keys_cpu = no_pos_keys_cpu,
            _chunk_meta_for_no_pos = chunk_meta_for_no_pos,
            **chunk_kw
        )

    def _run_prefill_batch(
        self,
        cond_list: list[EmbeddedChunks],
        *,
        samples: list[list[Any]],
        eff_rules: Tensor,
        context_times: list[float],
        uncond_ec_list: list[EmbeddedChunks | None] | None = None,
        uncond_samples: list[list[Any] | None] | None = None,
        prefilled_list: list[PrefilledContext | None] | None = None
    ) -> list[PrefilledContext]:
        device = self.device
        batch = len(cond_list)
        if batch == 0:
            return []

        is_extend = exists(prefilled_list)
        uncond_map = [(b, uec) for b, uec in enumerate(uncond_ec_list) if exists(uec)] if exists(uncond_ec_list) else []
        local_attn_cache: dict[tuple, Tensor] = {}

        def build_stream(chunks: EmbeddedChunks, prefix: PrefilledContext | None) -> _PrefillStream:
            has_pre_npk = exists(prefix) and exists(prefix.cache_no_pos_keys)
            has_step_npk = chunks.has_no_pos_k
            if exists(prefix):
                all_metas = [*prefix.chunk_metas, *chunks.metas]
                all_cids = cat((_ensure_device(prefix.cache_chunk_ids, device), chunks.chunk_ids), dim = 0)
                all_roles = cat((_ensure_device(prefix.cache_roles, device), chunks.roles), dim = 0)
                all_mids = cat((_ensure_device(prefix.cache_mod_ids, device), chunks.mod_ids), dim = 0)
                all_rot_pos = (
                    cat((_ensure_device(prefix.cache_rot_pos, device), chunks.rot_pos), dim = 0)
                    if exists(prefix.cache_rot_pos) else chunks.rot_pos
                )
                all_rot_ends = (*prefix.chunk_rot_ends, *chunks.rot_ends)
                if has_pre_npk or has_step_npk:
                    pre_npk = prefix.cache_no_pos_keys.to(device) if has_pre_npk else torch.zeros((prefix.seq_len,), device = device, dtype = torch.bool)
                    all_no_pos_k = cat((pre_npk, chunks.no_pos_k), dim = 0)
                else:
                    all_no_pos_k = None
            else:
                all_metas = chunks.metas
                all_cids, all_roles, all_mids = chunks.chunk_ids, chunks.roles, chunks.mod_ids
                all_rot_pos = chunks.rot_pos
                all_rot_ends = tuple(chunks.rot_ends)
                all_no_pos_k = chunks.no_pos_k if has_step_npk else None

            can_cache_attn = all(not exists(m.spec) or m.spec.is_empty() for m in all_metas)
            a_key = tuple((m.attn_mod_id, m.kind, m.not_attended, exists(m.user_chunk_idx)) for m in all_metas) if can_cache_attn else None
            c_attn = local_attn_cache.get(a_key) if can_cache_attn else None
            if not exists(c_attn):
                c_attn = build_sample_chunk_attn(all_metas, eff_rules, self.attn_mod_key_to_id, self._attn_cross_levels).to(device)
                if can_cache_attn:
                    local_attn_cache[a_key] = c_attn
            return _PrefillStream(chunks, prefix, all_metas, all_cids, all_roles, all_mids, all_rot_pos, all_no_pos_k, all_rot_ends, c_attn)

        cond_streams = [
            (ctx := (prefilled_list[b] if is_extend else None), build_stream(cond, ctx))
            for b, cond in enumerate(cond_list)
        ]
        uncond_streams = {
            b: (batch + u_off, build_stream(uec, prefilled_list[b].as_uncond_prefix() if is_extend else None))
            for u_off, (b, uec) in enumerate(uncond_map)
        }

        all_streams = [s for _, s in cond_streams] + [s for _, s in uncond_streams.values()]
        max_prefix = max((s.prefix.seq_len for s in all_streams if exists(s.prefix)), default = 0)
        max_chunks = max((len(s.metas) for s in all_streams), default = 1)
        max_step = max((s.chunks.tokens.shape[0] for s in all_streams), default = 0)

        rows = [
            _ChunkedRow(
                s.chunks.tokens, s.chunks.times, s.chunks.is_mod, s.chunks.rot_pos,
                s.chunks.chunk_ids, s.chunks.roles, s.chunks.expert_ids,
                s.chunks.no_pos_q, s.chunks.no_pos_k, s.chunk_attn, s.prefix,
                s.chunks.expert_ids_cpu, s.chunks.slot_spans,
                s.chunks.has_no_pos_q, s.chunks.has_no_pos_k
            )
            for s in all_streams
        ]
        embed, new_cache = self._run_chunked_transformer(
            rows, max_prefix = max_prefix, max_chunks = max_chunks, max_step = max_step, return_kv_cache = True
        )

        cond_step_lens = [c.tokens.shape[0] for c in cond_list]
        last_pos = tensor([max(0, sl - 1) for sl in cond_step_lens], device = device, dtype = torch.long)
        batched_last_logits = self.to_text_logits(embed[torch.arange(batch, device = device), last_pos])

        def make_ctx(row_idx: int, s: _PrefillStream, *, sample, last_logits, num_past: int, ctx_t: float, pre_forced_logits = None, uncond = None, uncond_sample = None):
            p_len, s_len = (s.prefix.seq_len if exists(s.prefix) else 0), s.chunks.tokens.shape[0]
            kv = new_cache[:, :, row_idx : row_idx + 1]
            row_kv = kv[..., :p_len + s_len, :] if (not is_extend or p_len == max_prefix) else cat((kv[..., :p_len, :], kv[..., max_prefix : max_prefix + s_len, :]), dim = -2)
            pre_pad = s.prefix.own_has_pad_roles if exists(s.prefix) else False
            own_pad = (pre_pad or s.chunks.has_pad_roles) if exists(pre_pad) else None
            last_cid = s.chunks.last_chunk_id if exists(s.chunks.last_chunk_id) else (s.prefix.last_chunk_id if exists(s.prefix) else None)
            last_tid = s.chunks.last_token_id if s_len > 0 else (s.prefix.last_token_id if exists(s.prefix) else None)
            is_forced_tail = bool(s.metas) and s.metas[-1].kind == 'forced'
            f_len = s.chunks.forced_tail_len if (is_forced_tail and s.chunks.forced_tail_len > 0) else (0 if not is_forced_tail else None)
            pre_f_rot = s.chunks.pre_forced_rot if (is_forced_tail and exists(s.chunks.pre_forced_rot)) else None
            return PrefilledContext(
                sample = sample, cache = row_kv, tokens_seen = int(s.chunks.next_rot), seq_len = p_len + s_len,
                num_past_modalities = num_past + s.chunks.num_cont, last_logits = last_logits,
                pre_forced_logits = pre_forced_logits, context_time = ctx_t,
                cache_mod_ids = s.mod_ids, cache_chunk_ids = s.chunk_ids, cache_roles = s.roles,
                cache_rot_pos = s.rot_pos, cache_no_pos_keys = s.no_pos_k,
                chunk_metas = tuple(s.metas), chunk_rot_ends = s.rot_ends,
                uncond = uncond, uncond_sample = uncond_sample,
                open_discrete = s.chunks.open_discrete,
                forced_tail_len = f_len,
                pre_forced_tokens_seen = pre_f_rot,
                last_chunk_id = last_cid,
                last_token_id = last_tid,
                own_has_pad_roles = own_pad
            )

        results = []
        for b, (ctx, stream) in enumerate(cond_streams):
            prefix_len = stream.prefix.seq_len if exists(stream.prefix) else 0
            u_sample = uncond_samples[b] if exists(uncond_samples) else None
            u_ctx = None
            if b in uncond_streams:
                u_row, u_stream = uncond_streams[b]
                u_ctx = make_ctx(
                    u_row, u_stream, sample = default(u_sample, samples[b]), last_logits = batched_last_logits[b : b + 1],
                    num_past = u_stream.prefix.num_past_modalities if exists(u_stream.prefix) else 0, ctx_t = context_times[b]
                )

            pre_forced_logits = None
            if stream.metas and stream.metas[-1].kind == 'forced':
                keep_len = (
                    (prefix_len + stream.chunks.tokens.shape[0] - stream.chunks.forced_tail_len)
                    if stream.chunks.forced_tail_len > 0 else
                    int((stream.chunk_ids != len(stream.metas) - 1).sum().item())
                )
                if keep_len > prefix_len:
                    pre_forced_logits = self.to_text_logits(embed[b : b + 1, keep_len - prefix_len - 1])
                elif exists(ctx) and keep_len == prefix_len:
                    pre_forced_logits = ctx.last_logits.to(device)

            results.append(make_ctx(
                b, stream, sample = samples[b], last_logits = batched_last_logits[b : b + 1],
                num_past = ctx.num_past_modalities if exists(ctx) else 0, ctx_t = context_times[b],
                pre_forced_logits = pre_forced_logits, uncond = u_ctx, uncond_sample = u_sample
            ))

        return results

    @torch.no_grad()
    @temp_eval
    @typecheck
    def prefill_many(
        self,
        prompts: list[SamplePrompt] | ModalityBatch,
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool = False,
        uncond_prompts: list[SamplePrompt] | SamplePrompt | None = None,
        context_time: float = 1.,
        attn_rules = None,
        prepend_sos: bool = True,
        open_last_discrete: bool | list[bool] = False,
        open_discrete_shape: tuple[int, ...] | list[tuple[int, ...] | None] | None = None,
        schema: SampleSchema | None = None
    ) -> list[PrefilledContext]:
        """ encode a batch of multimodal prompts in one forward pass and return reusable `PrefilledContext`s """

        assert 0. <= context_time <= 1., '`context_time` must be in [0., 1.]'
        if isinstance(prompts, ModalityBatch):
            prompts = prompts.unbind()
        if len(prompts) == 0:
            return []

        u_list = normalize_batch_arg(uncond_prompts, len(prompts), 'uncond_prompts')
        open_list = normalize_batch_arg(open_last_discrete, len(prompts), 'open_last_discrete')
        shape_list = normalize_batch_arg(open_discrete_shape, len(prompts), 'open_discrete_shape')
        eff_rules = self._effective_attn_rules_cpu(attn_rules)
        embed_kw = dict(
            prepend_sos = prepend_sos, force_modality_at_start = force_modality_at_start,
            context_time = context_time, skip_non_attended_learned = True, rules_cpu = eff_rules,
            run_encoders = False
        )

        embed_specs: list[tuple[list[Any], dict]] = []
        samples, uncond_samples = [], []
        uncond_spec_idx: list[int | None] = []
        for prompt, u_prompt, is_open, open_sh in zip(prompts, u_list, open_list, shape_list):
            prepared = self.prepare_prompt_parts(prompt, open_last_discrete = is_open, open_discrete_shape = open_sh, attn_rules = attn_rules, schema = schema, _frame_on_cpu = True)
            sample, _, _ = self._finalize_prompt_sample(prepared, force_modality_at_start, prepend_sos = prepend_sos)
            embed_specs.append((prepared, dict(null_text = False, open_last_discrete = is_open, open_discrete_shape = open_sh, **embed_kw)))
            if exists(u_prompt):
                u_prep = self.prepare_prompt_parts(u_prompt, open_last_discrete = is_open, open_discrete_shape = open_sh, attn_rules = attn_rules, schema = schema, _frame_on_cpu = True)
                uncond_spec_idx.append(len(embed_specs))
                embed_specs.append((u_prep, dict(null_text = False, open_last_discrete = is_open, open_discrete_shape = open_sh, **embed_kw)))
                u_sample = self._finalize_prompt_sample(u_prep, force_modality_at_start, prepend_sos = prepend_sos)[0]
            elif cache_uncond:
                uncond_spec_idx.append(len(embed_specs))
                embed_specs.append((prepared, dict(null_text = True, open_last_discrete = is_open, open_discrete_shape = open_sh, **embed_kw)))
                u_sample = None
            else:
                uncond_spec_idx.append(None)
                u_sample = None
            samples.append(sample)
            uncond_samples.append(u_sample)

        all_ecs = self._embed_chunked_parts_batch(embed_specs)
        cond_list: list[EmbeddedChunks] = []
        uncond_ec_list: list[EmbeddedChunks | None] = []
        cursor = 0
        for u_idx in uncond_spec_idx:
            cond_list.append(all_ecs[cursor])
            cursor += 1
            if exists(u_idx):
                uncond_ec_list.append(all_ecs[u_idx])
                cursor += 1
            else:
                uncond_ec_list.append(None)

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
        attn_rules = None,
        prepend_sos: bool = True,
        open_last_discrete: bool = False,
        open_discrete_shape: tuple[int, ...] | None = None,
        schema: SampleSchema | None = None
    ) -> PrefilledContext:
        """ encode a multimodal prompt and precompute its reusable transformer kv cache """

        return self.prefill_many(
            [prompt],
            force_modality_at_start = force_modality_at_start,
            cache_uncond = cache_uncond,
            uncond_prompts = [uncond_prompt] if exists(uncond_prompt) else None,
            context_time = context_time,
            attn_rules = attn_rules,
            prepend_sos = prepend_sos,
            open_last_discrete = open_last_discrete,
            open_discrete_shape = open_discrete_shape,
            schema = schema
        )[0]

    def _prefill_uncond_histories(self, histories: list[ModalitySample], context_times: list[float], eff_rules: Tensor) -> list[PrefilledContext]:
        # strip leading 1-token [sos] / [null_text_id] so chunk 0 stays `kind='sos'` with `user_chunk_idx=None`
        specs = []
        for h, c_t in zip(histories, context_times):
            h_parts, sos_arg = list(h), False
            if h_parts and is_int_tensor(h_parts[0]) and h_parts[0].numel() > 0:
                lead = h_parts[0].reshape(-1)
                if int(lead[0].item()) in (self.sos_id, self.null_text_id):
                    sos_arg = int(lead[0].item())
                    h_parts = [lead[1:], *h_parts[1:]] if lead.numel() > 1 else h_parts[1:]
            specs.append((h_parts, dict(
                prepend_sos = sos_arg,
                context_time = c_t, null_text = False, run_encoders = False,
                skip_non_attended_learned = True, rules_cpu = eff_rules
            )))
        u_ecs = self._embed_chunked_parts_batch(specs)
        return self._run_prefill_batch(u_ecs, samples = histories, eff_rules = eff_rules, context_times = context_times)

    @torch.no_grad()
    @temp_eval
    @typecheck
    def extend_prefill_many(
        self,
        prefilled_list: list[PrefilledContext],
        prompts: list[SamplePrompt] | ModalityBatch | None = None,
        *,
        force_modality_at_start: ModalityKey | tuple[ModalityKey, tuple[int, ...]] | None = None,
        cache_uncond: bool | list[bool] | None = None,
        uncond_prompts: list[SamplePrompt] | SamplePrompt | None = None,
        attn_rules = None,
        open_last_discrete: bool | list[bool] = False,
        open_discrete_shape: tuple[int, ...] | list[tuple[int, ...] | None] | None = None,
        schema: SampleSchema | None = None
    ) -> list[PrefilledContext]:
        """ incrementally extend a batch of `PrefilledContext`s in one batched forward pass """

        if isinstance(prompts, ModalityBatch):
            prompts = prompts.unbind()

        n = len(prefilled_list)
        if n == 0:
            return []

        p_list = normalize_batch_arg(prompts, n, 'prompts')
        u_list = normalize_batch_arg(uncond_prompts, n, 'uncond_prompts')
        cu_list = normalize_batch_arg(cache_uncond, n, 'cache_uncond')
        open_list = normalize_batch_arg(open_last_discrete, n, 'open_last_discrete')
        shape_list = normalize_batch_arg(open_discrete_shape, n, 'open_discrete_shape')
        forced_id, _, forced_tokens, _ = self._resolve_forced_tokens(force_modality_at_start, device = torch.device('cpu'))

        eff_rules = self._effective_attn_rules_cpu(attn_rules)
        out: list[PrefilledContext | None] = list(prefilled_list)
        active_idx, active_ctx, cond_list, samples, ctx_times, uncond_ec_list, uncond_samples = [], [], [], [], [], [], []
        uncond_only: list[tuple[int, PrefilledContext, EmbeddedChunks, ModalitySample]] = []
        need_fresh_uncond: list[int] = []

        def embed_kw_for(pre: PrefilledContext, is_open: bool, open_sh: tuple[int, ...] | None) -> dict:
            return dict(
                prepend_sos = False, force_modality_at_start = force_modality_at_start,
                context_time = pre.context_time,
                start_chunk_id = len(pre.chunk_metas),
                start_user_idx = sum(exists(m.user_chunk_idx) for m in pre.chunk_metas),
                start_rot = pre.tokens_seen,
                skip_non_attended_learned = True, rules_cpu = eff_rules,
                run_encoders = False,
                prefix_metas = list(pre.chunk_metas),
                open_last_discrete = is_open,
                open_discrete_shape = open_sh
            )

        def append_forced(parts: list[Any]) -> list[Any]:
            return [*parts, forced_tokens] if exists(forced_tokens) else parts

        def advance_ctx_rot(ctx: PrefilledContext, new_rot: int, parts: list[Any], *, sync_uncond: bool) -> PrefilledContext:
            delta = new_rot - ctx.tokens_seen
            return replace(
                ctx,
                sample = concat_contiguous_text([*ctx.sample, *parts]),
                tokens_seen = new_rot,
                uncond = replace(ctx.uncond, tokens_seen = ctx.uncond.tokens_seen + delta) if (sync_uncond and exists(ctx.uncond)) else ctx.uncond,
                uncond_sample = (
                    concat_contiguous_text([*ctx.uncond_sample, *(null_text_tokens(it, self.null_text_id) for it in parts)])
                    if (sync_uncond and exists(ctx.uncond_sample)) else ctx.uncond_sample
                )
            )

        extra_parts_list = [
            self.prepare_prompt_parts(prompt, open_last_discrete = is_open, open_discrete_shape = open_sh, attn_rules = attn_rules, schema = schema, _frame_on_cpu = True) if exists(prompt) else []
            for prompt, is_open, open_sh in zip(p_list, open_list, shape_list)
        ]

        cond_spec_map: dict[int, int] = {}
        cond_specs: list[tuple[list[Any], dict]] = []
        for ind, (ctx, extra_parts, is_open, open_sh) in enumerate(zip(prefilled_list, extra_parts_list, open_list, shape_list)):
            if extra_parts or exists(forced_id):
                cond_spec_map[ind] = len(cond_specs)
                cond_specs.append((extra_parts, dict(null_text = False, **embed_kw_for(ctx, is_open, open_sh))))
        cond_ecs_batch = self._embed_chunked_parts_batch(cond_specs)

        u_specs: list[tuple[list[Any], dict]] = []
        u_empty_jobs: list[tuple[int, int, PrefilledContext, ModalitySample]] = []
        u_active_spec_idx: list[int | None] = []
        raw_full_extras: list[list[Any]] = []
        active_ctxs_for_samples: list[PrefilledContext] = []

        for ind, (ctx, extra_parts, u_prompt, cu, is_open, open_sh) in enumerate(zip(prefilled_list, extra_parts_list, u_list, cu_list, open_list, shape_list)):
            cond = cond_ecs_batch[cond_spec_map[ind]] if ind in cond_spec_map else None

            if not exists(cond) or cond.tokens.shape[0] == 0:
                if exists(cond) and cond.next_rot != ctx.tokens_seen:
                    out[ind] = advance_ctx_rot(ctx, int(cond.next_rot), self._move_text_items_to_device(extra_parts, self.device), sync_uncond = not exists(u_prompt))
                if exists(u_prompt):
                    u_extra = self.prepare_prompt_parts(u_prompt, open_last_discrete = is_open, open_discrete_shape = open_sh, attn_rules = attn_rules, schema = schema, _frame_on_cpu = True)
                    u_pre = out[ind].as_uncond_prefix()
                    u_base = (
                        out[ind].uncond_sample if exists(out[ind].uncond_sample) else
                        out[ind].sample if not exists(out[ind].uncond) else
                        [null_text_tokens(it, self.null_text_id) for it in out[ind].sample]
                    )
                    u_samp = self._move_text_items_to_device(concat_contiguous_text([*u_base, *append_forced(u_extra)]), self.device)
                    u_empty_jobs.append((ind, len(u_specs), u_pre, u_samp))
                    u_specs.append((u_extra, dict(null_text = False, **embed_kw_for(u_pre, is_open, open_sh))))
                elif cu is True and not exists(out[ind].uncond):
                    need_fresh_uncond.append(ind)
                continue

            extend_uncond = default(cu, exists(ctx.uncond)) and exists(ctx.uncond)
            if cu is True and not exists(ctx.uncond) and not exists(u_prompt):
                need_fresh_uncond.append(ind)

            full_extra = append_forced(extra_parts)
            if exists(u_prompt):
                u_extra = self.prepare_prompt_parts(u_prompt, open_last_discrete = is_open, open_discrete_shape = open_sh, attn_rules = attn_rules, schema = schema, _frame_on_cpu = True)
                u_base = (
                    ctx.uncond_sample if exists(ctx.uncond_sample) else
                    ctx.sample if not exists(ctx.uncond) else
                    [null_text_tokens(it, self.null_text_id) for it in ctx.sample]
                )
                u_sample = self._move_text_items_to_device(concat_contiguous_text([*u_base, *append_forced(u_extra)]), self.device)
                u_active_spec_idx.append(len(u_specs))
                u_specs.append((u_extra, dict(null_text = False, **embed_kw_for(ctx.as_uncond_prefix(), is_open, open_sh))))
            else:
                if extend_uncond:
                    u_active_spec_idx.append(len(u_specs))
                    u_specs.append((extra_parts, dict(null_text = True, **embed_kw_for(ctx.as_uncond_prefix(), is_open, open_sh))))
                else:
                    u_active_spec_idx.append(None)
                u_sample = (
                    self._move_text_items_to_device(concat_contiguous_text([*ctx.uncond_sample, *(null_text_tokens(it, self.null_text_id) for it in full_extra)]), self.device)
                    if exists(ctx.uncond_sample) else None
                )

            active_idx.append(ind)
            active_ctx.append(ctx)
            cond_list.append(cond)
            raw_full_extras.append(concat_contiguous_text(full_extra))
            active_ctxs_for_samples.append(ctx)
            ctx_times.append(ctx.context_time)
            uncond_samples.append(u_sample)

        if raw_full_extras:
            moved_extras = self._move_text_items_batch(raw_full_extras, self.device)
            for ctx, extra_dev in zip(active_ctxs_for_samples, moved_extras):
                base = ctx.sample
                if (
                    base and extra_dev
                    and is_int_tensor(base[-1]) and is_int_tensor(extra_dev[0])
                    and not any(isinstance(m, Chunk) for m in base)
                    and not any(isinstance(m, Chunk) for m in extra_dev)
                ):
                    seam = cat((base[-1].to(self.device), extra_dev[0]), dim = 0)
                    samples.append([*base[:-1], seam, *extra_dev[1:]])
                else:
                    samples.append([*base, *extra_dev])

        u_ecs_batch = self._embed_chunked_parts_batch(u_specs)
        for ind, u_si, u_pre, u_samp in u_empty_jobs:
            u_ec = u_ecs_batch[u_si]
            if u_ec.tokens.shape[0] > 0:
                uncond_only.append((ind, u_pre, u_ec, u_samp))
            elif u_ec.next_rot != u_pre.tokens_seen:
                out[ind] = out[ind].with_uncond(replace(u_pre, tokens_seen = int(u_ec.next_rot)), u_samp)
        uncond_ec_list = [u_ecs_batch[u_si] if exists(u_si) else None for u_si in u_active_spec_idx]

        if active_idx:
            extended = self._run_prefill_batch(
                cond_list, samples = samples, eff_rules = eff_rules,
                context_times = ctx_times, uncond_ec_list = uncond_ec_list,
                uncond_samples = uncond_samples, prefilled_list = active_ctx
            )
            for ind, ctx_ext in zip(active_idx, extended):
                out[ind] = ctx_ext

        if uncond_only:
            u_only_ctxs = self._run_prefill_batch(
                [ec for _, _, ec, _ in uncond_only],
                samples = [us for _, _, _, us in uncond_only],
                eff_rules = eff_rules,
                context_times = [u_p.context_time for _, u_p, _, _ in uncond_only],
                prefilled_list = [u_p for _, u_p, _, _ in uncond_only]
            )
            for (ind, _, _, u_samp), u_ctx in zip(uncond_only, u_only_ctxs):
                out[ind] = out[ind].with_uncond(u_ctx, u_samp)

        if need_fresh_uncond:
            u_s_list = [
                out[ind].uncond_sample if exists(out[ind].uncond_sample) else [null_text_tokens(it, self.null_text_id) for it in out[ind].sample]
                for ind in need_fresh_uncond
            ]
            u_t_list = [out[ind].context_time for ind in need_fresh_uncond]
            for ind, u_ctx in zip(need_fresh_uncond, self._prefill_uncond_histories(u_s_list, u_t_list, eff_rules)):
                out[ind] = out[ind].with_uncond(u_ctx)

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
        attn_rules = None,
        open_last_discrete: bool = False,
        open_discrete_shape: tuple[int, ...] | None = None,
        schema: SampleSchema | None = None
    ) -> PrefilledContext:
        """ incrementally extend an existing PrefilledContext without recomputing the prefix kv cache """

        return self.extend_prefill_many(
            [prefilled],
            [prompt],
            force_modality_at_start = force_modality_at_start,
            cache_uncond = cache_uncond,
            uncond_prompts = [uncond_prompt] if exists(uncond_prompt) else None,
            attn_rules = attn_rules,
            open_last_discrete = open_last_discrete,
            open_discrete_shape = open_discrete_shape,
            schema = schema
        )[0]

    def forward_learned_tokens(
        self,
        modalities: list[ModalitySampleInput] | ModalitySampleInput | ModalityBatch,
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

        if isinstance(modalities, ModalityBatch):
            batch_samples = [list(s) for s in modalities.unbind()]
        elif isinstance(modalities, ModalitySample):
            assert not modalities.has_raw, (
                'ModalitySample contains unencoded raw payload(s); call `sample.encode(schema)` first'
            )
            batch_samples = [list(modalities)]
        elif not isinstance(modalities, list):
            batch_samples = [[modalities]]
        elif len(modalities) == 0:
            return {k: [] for k in self.learned_token_keys}
        elif not isinstance(modalities[0], (list, ModalitySample)):
            batch_samples = [modalities]
        else:
            batch_samples = [list(s) if isinstance(s, ModalitySample) else s for s in modalities]

        batch = len(batch_samples)

        if not exists(prefilled):
            if not exists(times):
                has_cont = any(self._is_continuous_item(it) for s in batch_samples for it in s)
                times = tensor(context_time, device = device) if has_cont else None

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
                times_dev = times_dev.expand(batch)

        per_sample_data = []
        max_prefix_len = max(ctx.seq_len for ctx in prefilled_list)
        max_chunks, max_suf_len = 1, 0

        suf_specs = []
        for b, (sample, ctx) in enumerate(zip(batch_samples, prefilled_list)):
            prev_metas = list(ctx.chunk_metas)
            suf_specs.append((sample, dict(
                prepend_sos = False, context_time = context_time,
                cont_times = times_dev[b] if exists(times_dev) else None,
                run_encoders = encode_modalities, start_chunk_id = len(prev_metas),
                start_user_idx = sum(exists(m.user_chunk_idx) for m in prev_metas),
                start_rot = ctx.tokens_seen, skip_non_attended_learned = False,
                rules_cpu = eff_rules, user_chunk_mask = user_masks[b],
                prefix_metas = prev_metas
            )))
        suf_ecs = self._embed_chunked_parts_batch(suf_specs)
        local_attn_cache: dict[tuple, Tensor] = {}

        for b, (ec, ctx) in enumerate(zip(suf_ecs, prefilled_list)):
            prev_metas = list(ctx.chunk_metas)
            all_metas = [*prev_metas, *ec.metas]
            can_cache_attn = not exists(user_masks[b]) and all(not exists(m.spec) or m.spec.is_empty() for m in all_metas)
            a_key = tuple((m.attn_mod_id, m.kind, m.not_attended, exists(m.user_chunk_idx)) for m in all_metas) if can_cache_attn else None
            chunk_attn = local_attn_cache.get(a_key) if can_cache_attn else None
            if not exists(chunk_attn):
                chunk_attn = build_sample_chunk_attn(
                    all_metas, eff_rules, self.attn_mod_key_to_id, self._attn_cross_levels, user_chunk_mask = user_masks[b]
                )
                if can_cache_attn:
                    local_attn_cache[a_key] = chunk_attn
            all_rot_ends = [*ctx.chunk_rot_ends, *ec.rot_ends]
            max_chunks = max(max_chunks, len(all_metas))

            ordered_p_chunks = sort_p_chunks_by_pos(ec.p_chunks, all_metas, self.attn_mod_without_pos)
            p_entries = [
                (cid, k_len, 0 if all_metas[cid].not_attended else chunk_pos_width(all_metas[cid], self))
                for cid, _, k_len, _ in ordered_p_chunks
            ]
            p_rots = resolve_p_stream_rotary(p_entries, chunk_attn, all_rot_ends, device = device, fixed_starts = ec.p_fixed_starts)

            p_embs, p_cids, p_roles, p_exps, p_exps_cpu, p_no_pos_q, p_no_pos_k = ([] for _ in range(7))
            sample_token_locs = list(ec.c_token_locs)
            p_cur = ec.tokens.shape[0]

            for cid, token_key, k_len, custom_embed in ordered_p_chunks:
                meta = all_metas[cid]
                p_role = chunk_token_role('learned', self_attn_rule(eff_rules, meta.attn_mod_id), meta.not_attended)
                p_exp_id = self.attn_mod_to_expert[meta.attn_mod_id]
                p_embs.append(self.get_learned_token_embed(token_key, custom_embed))
                p_cids.append(torch.full((k_len,), cid, device = device, dtype = torch.long))
                p_roles.append(torch.full((k_len,), p_role, device = device, dtype = torch.long))
                p_exps.append(torch.full((k_len,), p_exp_id, device = device, dtype = torch.long))
                p_exps_cpu.append(torch.full((k_len,), p_exp_id, dtype = torch.int64))
                p_no_pos_q.append(torch.full((k_len,), chunk_no_pos_flags(meta, self.attn_mod_without_pos)[0], device = device, dtype = torch.bool))
                p_no_pos_k.append(torch.full((k_len,), chunk_needs_no_pos_k(meta, cid, chunk_attn, self.attn_mod_without_pos), device = device, dtype = torch.bool))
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
                suf_exps_cpu = cat((ec.expert_ids_cpu, *p_exps_cpu), dim = 0) if exists(ec.expert_ids_cpu) else None
                suf_no_pos_q = cat((ec.no_pos_q, *p_no_pos_q), dim = 0)
                suf_no_pos_k = cat((ec.no_pos_k, *p_no_pos_k), dim = 0)
            else:
                suf_toks, suf_times, suf_is_mod, suf_rot, suf_cids, suf_roles, suf_exps, suf_exps_cpu, suf_no_pos_q, suf_no_pos_k = (
                    ec.tokens, ec.times, ec.is_mod, ec.rot_pos, ec.chunk_ids, ec.roles, ec.expert_ids, ec.expert_ids_cpu, ec.no_pos_q, ec.no_pos_k
                )

            max_suf_len = max(max_suf_len, suf_toks.shape[0])
            per_sample_data.append((
                _ChunkedRow(
                    suf_toks, suf_times, suf_is_mod, suf_rot, suf_cids, suf_roles, suf_exps,
                    suf_no_pos_q, suf_no_pos_k, chunk_attn, ctx, suf_exps_cpu, ec.slot_spans,
                    ec.has_no_pos_q or bool(p_embs), ec.has_no_pos_k or bool(p_embs)
                ),
                sample_token_locs
            ))

        if max_suf_len == 0:
            return extract_learned_tokens(self, torch.empty((batch, 0, self.dim), device = device, dtype = self.zero.dtype), [[] for _ in range(batch)])

        rows, token_locs_all = map(list, zip(*per_sample_data))
        embed = self._run_chunked_transformer(rows, max_prefix = max_prefix_len, max_chunks = max_chunks, max_step = max_suf_len)
        return extract_learned_tokens(self, embed, token_locs_all)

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
        curr_modality_id = self._som_id_to_slot.get(sampled_token_id)
        if not exists(curr_modality_id):
            return None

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
        samples: ModalitySample | list[ModalitySample],
        *,
        skip_discrete_decode: bool = False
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

        if not skip_discrete_decode:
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

    def _wrap_sampled(
        self,
        items: list | ModalitySample,
        *,
        num_prompt_parts: int | None = None,
        prompt_last_text_len: int = 0,
        schema: SampleSchema | None = None
    ) -> ModalitySample:
        return ModalitySample(
            items,
            num_text_tokens = self.num_text_tokens,
            eos_id = self.eos_id,
            num_prompt_parts = num_prompt_parts,
            prompt_last_text_len = prompt_last_text_len,
            is_sampled_output = True,
            schema = default(schema, self._default_schema())
        )

    def _finalize_samples(
        self,
        samples,
        *,
        return_unprocessed_modalities: bool,
        batched: bool | None = None,
        sample_metas: list[tuple[int | None, int]] | tuple[int | None, int] | None = None,
        skip_discrete_decode: bool = False,
        schema: SampleSchema | None = None
    ):
        is_batch = batched if exists(batched) else (isinstance(samples, list) and len(samples) > 0 and isinstance(samples[0], (list, ModalitySample)))
        samples = self.denormalize_modalities(samples)
        named = to_named_modality_items(samples) if return_unprocessed_modalities else self.decode_modalities(samples, skip_discrete_decode = skip_discrete_decode)
        if is_batch:
            metas = sample_metas if exists(sample_metas) else [(None, 0)] * len(named)
            return [
                self._wrap_sampled(sample, num_prompt_parts = n_p, prompt_last_text_len = p_len, schema = schema)
                for sample, (n_p, p_len) in zip(named, metas)
            ]
        n_p, p_len = sample_metas if exists(sample_metas) else (None, 0)
        return self._wrap_sampled(named, num_prompt_parts = n_p, prompt_last_text_len = p_len, schema = schema)

    def _sample_init_noise(self, mod: ModalityInfo, modality_shape: tuple[int, ...], init_modality_noise: Tensor | None, target_dtype: torch.dtype) -> Tensor:
        modality_length = math.prod(modality_shape)
        if exists(init_modality_noise):
            noise = init_modality_noise[:modality_length, :mod.dim_latent].to(device = self.device, dtype = target_dtype)
            assert noise.shape == (modality_length, mod.dim_latent)
            return noise.reshape(*modality_shape, mod.dim_latent)
        return sample_modality_noise(mod.noise_dist, (*modality_shape, mod.dim_latent), self.device, dtype = target_dtype)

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
        prefilled: PrefilledContext | None = None,
        show_pbar: bool = True,
        max_modalities: int | None = None,
        max_text_tokens: int | None = None,
        return_only_generated: bool = False,
        return_prefilled: bool = False,
        output_modality: Any = None,
        output_format: str | None = None,
        save_to: Any = None,
        continue_modality: bool | Literal['auto'] = 'auto',
        include_prompt: bool = False,
        prepend_sos: bool = True,
        schema: SampleSchema | None = None,
        codecs: dict[ModalityKey, FieldCodec] | None = None
    ) -> Any:

        validate_sampling_args(
            commit_context_time, max_modalities, max_text_tokens,
            return_without_prompt = return_without_prompt,
            return_only_generated = return_only_generated
        )
        device = self.device
        active_schema = resolve_active_schema(self, schema = schema, codecs = codecs)
        if not exists(force_modality_at_start):
            output_modality = infer_output_modality(
                self, [prompt],
                output_modality = output_modality,
                output_format = output_format,
                save_to = save_to,
                schema = active_schema,
            )
        is_targeted = exists(output_modality) or _has_inline_generate(prompt)

        if not is_targeted and self.num_text_tokens == 0 and self.num_discrete_modalities == 0:
            assert not return_prefilled, '`return_prefilled` is not supported when `num_text_tokens == 0` and `num_discrete_modalities == 0`'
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

        # targeted, kv-cached, prefilled, continued, or no-[sos] decoding delegates directly to `sample_many`

        if is_targeted or cache_kv or exists(prefilled) or guide_needs_prefilled or return_prefilled or continue_modality is True or not prepend_sos:
            out = self.sample_many(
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
                prefilled = [prefilled] if exists(prefilled) else None,
                show_pbar = show_pbar,
                max_modalities = max_modalities,
                max_text_tokens = max_text_tokens,
                return_only_generated = return_only_generated,
                return_prefilled = return_prefilled,
                output_modality = output_modality,
                output_format = output_format,
                save_to = save_to,
                continue_modality = continue_modality,
                include_prompt = include_prompt,
                prepend_sos = prepend_sos,
                schema = active_schema,
            )
            if return_prefilled:
                samples, prefilled_list = out
                return samples[0], prefilled_list[0]
            return out[0]

        uncond_prompt_sample = self.prepare_prompt_sample(uncond_prompt, force_modality_at_start, prepend_sos = prepend_sos, schema = active_schema)[0] if exists(uncond_prompt) else None
        modality_sample, forced_modality_id, forced_modality_shape = self.prepare_prompt_sample(prompt, force_modality_at_start, prepend_sos = prepend_sos, schema = active_schema)

        num_prompt_parts = len(modality_sample)
        last_part = modality_sample[-1]
        prompt_last_text_len = last_part.numel() if is_tensor(last_part) else 0
        num_past_modalities = sum(self._is_continuous_item(part) for part in modality_sample)

        curr_length = 0
        num_modalities = 0
        num_text_tokens = 0
        has_text_content = False
        phase = 'text'
        curr_modality_id = modality_shape = curr_discrete_key = discrete_shape = None

        def reached_modality_limit() -> bool:
            return exists(max_modalities) and num_modalities >= max_modalities

        def reached_text_limit() -> bool:
            return exists(max_text_tokens) and num_text_tokens >= max_text_tokens

        def maybe_transition(seq):
            nonlocal phase, curr_modality_id, modality_shape, curr_discrete_key, discrete_shape, forced_modality_id, forced_modality_shape
            if exists(tr := self.get_modality_transition(seq, fixed_modality_shape, forced_modality_id, forced_modality_shape)):
                curr_modality_id, modality_shape = tr
                forced_modality_id = forced_modality_shape = None
                phase = 'modality'
            elif exists(tr := get_discrete_modality_transition(self, seq, forced_modality_id, forced_modality_shape)):
                curr_discrete_key, discrete_shape = tr
                forced_modality_id = forced_modality_shape = None
                phase = 'discrete'

        def next_ar_logits(forward_input: list[ModalitySample]) -> Tensor:
            embed, _ = self.forward(
                forward_input,
                times = ones_times(1, num_past_modalities, device, value = commit_context_time),
                return_loss = False, return_embed = True, decode_length = 1, decoding_text_or_modality = 'text'
            )
            return self.to_text_logits(embed[:, -1:])[0, 0]

        if is_tensor(last_part):
            maybe_transition(last_part)

        with tqdm(total = max_length, disable = not show_pbar) as pbar:
            while curr_length <= max_length:
                if phase == 'text':
                    pbar.set_description('decoding text')
                    logits = self.mask_non_discrete_logits(next_ar_logits([modality_sample]))
                    sampled = sample_text_token(logits, text_temperature, text_min_p)
                    seq = append_text_token(modality_sample, sampled)

                    pbar.update(1)
                    curr_length += 1
                    num_text_tokens += 1
                    token_id = sampled.item()

                    if token_id < self.num_text_tokens:
                        has_text_content = True

                    if token_id == self.eos_id:
                        logger.info(f'detecting an end of string token [{self.eos_id}], terminating sampling early')
                        break

                    maybe_transition(seq)

                    if phase != 'text' and has_text_content:
                        num_modalities += 1
                        has_text_content = False

                    if reached_text_limit() or (phase != 'text' and reached_modality_limit()):
                        break

                elif phase == 'discrete':
                    dmod = self.get_discrete_modality_info(curr_discrete_key)
                    pbar.set_description(f'decoding discrete [{curr_discrete_key}]')
                    tokens, target_len = [], (math.prod(discrete_shape) if exists(discrete_shape) else None)

                    while True:
                        fwd_in = [[*modality_sample, (dmod.key, tensor(tokens, device = device, dtype = torch.long))]] if tokens else [modality_sample]
                        sampled = sample_discrete_token(
                            next_ar_logits(fwd_in), dmod,
                            allow_eod = not exists(target_len) and len(tokens) > 0,
                            temperature = text_temperature, min_p = text_min_p
                        )
                        pbar.update(1)
                        curr_length += 1

                        token_id = sampled.item()
                        if token_id == dmod.eod_id:
                            break
                        tokens.append(token_id - dmod.token_offset)
                        if (exists(target_len) and len(tokens) >= target_len) or (not exists(target_len) and curr_length > max_length):
                            break

                    out_t = tensor(tokens, device = device, dtype = torch.long)
                    modality_sample.append((curr_discrete_key, out_t.reshape(*discrete_shape) if exists(discrete_shape) else out_t))
                    modality_sample.append(tensor([dmod.eod_id], device = device, dtype = torch.long))
                    curr_discrete_key = discrete_shape = None
                    num_modalities += 1
                    has_text_content = False
                    phase = 'text'

                    if reached_modality_limit() or reached_text_limit():
                        break

                else:
                    curr_modality_key = self.continuous_id_to_key[curr_modality_id]
                    pbar.set_description(f'decoding modality [{curr_modality_key}]')
                    mod = self.get_modality_info_by_slot(curr_modality_id)
                    modality_length = math.prod(modality_shape)

                    noise = self._sample_init_noise(mod, modality_shape, init_modality_noise, self.zero.dtype)
                    if mod.channel_first_latent:
                        noise = rearrange(noise, '... d -> d ...')

                    proj_length = math.prod(self._projected_modality_shape(noise, mod))
                    use_cfg = cfg_scale != 1.

                    if use_cfg:
                        uncond_history = build_uncond_history(
                            modality_sample, uncond_prompt_sample, num_prompt_parts, prompt_last_text_len, self.null_text_id
                        )
                        uncond_past_modalities = sum(self._is_continuous_item(part) for part in uncond_history) if exists(uncond_prompt_sample) else num_past_modalities

                    def eval_flow(history: ModalitySample, n_past: int, step_times: Tensor, denoised: Tensor) -> Tensor:
                        step_t = pad_left_at_dim(rearrange(step_times, ' -> 1 1'), n_past, dim = -1, value = commit_context_time)
                        embeds, get_pfs = self.forward(
                            [[*history, (curr_modality_key, denoised)]], times = step_t,
                            return_embed = True, decode_length = proj_length, decoding_text_or_modality = 'modality'
                        )
                        out = add_temp_batch_dim(mod.model_to_latent)(get_pfs[curr_modality_id][-1](embeds, need_splice = True))
                        return clean_to_flow(out, denoised, step_times, self.eps) if self.model_output_clean else out

                    def ode_step_fn(step_times, denoised):
                        final_flow = eval_flow(modality_sample, num_past_modalities, step_times, denoised)
                        if use_cfg:
                            uncond_flow = eval_flow(uncond_history, uncond_past_modalities, step_times, denoised)
                            final_flow = uncond_flow + cfg_scale * (final_flow - uncond_flow)
                        if exists(guide_fn):
                            final_flow = guide_fn(
                                rearrange(denoised, '... -> 1 ...'), rearrange(final_flow, '... -> 1 ...'),
                                step_times, curr_modality_key, (0,)
                            )[0]
                        return final_flow

                    sampled_modality = self._integrate_ode(ode_step_fn, noise, modality_steps)
                    modality_sample.append((curr_modality_key, sampled_modality))
                    modality_sample.append(tensor([mod.eom_id], device = device))

                    pbar.update(modality_length)
                    curr_length += modality_length
                    num_past_modalities += 1
                    num_modalities += 1
                    has_text_content = False
                    curr_modality_id = None
                    phase = 'text'

                    if reached_modality_limit() or reached_text_limit():
                        break

        logger.info(f'sampling stopped at length: {curr_length} / {max_length}')

        modality_sample = slice_sample_output(
            modality_sample, num_prompt_parts, prompt_last_text_len,
            return_without_prompt = return_without_prompt,
            return_only_generated = return_only_generated
        )

        meta = (None, 0) if (return_without_prompt or return_only_generated) else (num_prompt_parts, prompt_last_text_len)
        finalized = self._finalize_samples(
            modality_sample,
            return_unprocessed_modalities = return_unprocessed_modalities,
            batched = False,
            sample_metas = meta,
            schema = active_schema
        )
        return apply_free_sample_options(self, [finalized], schema = active_schema, output_format = output_format, save_to = save_to)[0]

    # `sample_one` is kept around as `sample` for backwards compatibility

    sample = sample_one

    def _sync_state_prefilled(self, state: _SamplingState, mod: ModalityInfo) -> None:
        if not exists(state.prefilled):
            return

        ids_tail = state.curr_seq.detach().cpu().tolist() if state.curr_seq.numel() > 0 else []
        frame_len = prefix_frame_len(ids_tail, len(ids_tail), 0, mod.som_id, self.meta_id)
        keep = max(0, state.cache.shape[-2] - frame_len)
        if state.num_tokens == 0 and keep == state.prefilled.seq_len:
            return
        new_tokens_seen = max(0, state.tokens_seen - frame_len)
        base_ctx = state.prefilled

        new_cids = slice_if_exists(state.cache_chunk_ids, keep)
        new_metas, new_rot_ends = (), ()
        if exists(new_cids) and new_cids.numel() > 0:
            max_cid = int(new_cids[-1].item())
            new_metas = tuple(state.chunk_metas[:max_cid + 1])
            rot_list = list(state.chunk_rot_ends[:max_cid + 1])
            if keep < state.cache_chunk_ids.numel() and int(state.cache_chunk_ids[keep].item()) == max_cid:
                rot_list[-1] = new_tokens_seen
            new_rot_ends = tuple(rot_list)

        state.prefilled = replace(
            base_ctx,
            sample = _strip_sample_tail(state.sample, frame_len),
            cache = state.cache[..., :keep, :],
            uncond = None if keep != base_ctx.seq_len else base_ctx.uncond,
            tokens_seen = new_tokens_seen, seq_len = keep, num_past_modalities = state.num_past_modalities,
            cache_mod_ids = slice_if_exists(state.cache_mod_ids, keep),
            cache_chunk_ids = new_cids,
            cache_roles = slice_if_exists(state.cache_roles, keep),
            cache_rot_pos = slice_if_exists(state.cache_rot_pos, keep),
            cache_no_pos_keys = slice_if_exists(state.cache_no_pos_keys, keep),
            chunk_metas = new_metas, chunk_rot_ends = new_rot_ends
        )

    def _prepare_sampling_contexts(
        self,
        prompts: list[SamplePrompt],
        prefilled_list: list[PrefilledContext | None],
        uncond_prompts_list: list[SamplePrompt | None],
        *,
        force_modality_at_start,
        cfg_scale: float,
        commit_context_time: float,
        guide_needs_prefilled: bool,
        prepend_sos: bool = True,
        open_last_discrete: list[bool] | None = None,
        open_discrete_shape: list[tuple[int, ...] | None] | None = None,
        schema: SampleSchema | None = None
    ) -> list[PrefilledContext]:
        ctxs: list[PrefilledContext | None] = [None] * len(prompts)
        use_cfg = cfg_scale != 1.
        open_flags = open_last_discrete if exists(open_last_discrete) else [False] * len(prompts)
        open_shapes = open_discrete_shape if exists(open_discrete_shape) else [None] * len(prompts)

        prefilled_indices = [i for i, ctx in enumerate(prefilled_list) if exists(ctx)]

        if prefilled_indices:
            need_extend = (
                exists(force_modality_at_start)
                or any(exists(prompts[i]) for i in prefilled_indices)
                or (use_cfg and any(exists(uncond_prompts_list[i]) or exists(prefilled_list[i].uncond) for i in prefilled_indices))
            )
            if not need_extend:
                ext_ctxs = [prefilled_list[i] for i in prefilled_indices]
            else:
                ext_ctxs = self.extend_prefill_many(
                    [prefilled_list[i] for i in prefilled_indices],
                    [prompts[i] for i in prefilled_indices],
                    force_modality_at_start = force_modality_at_start,
                    cache_uncond = [
                        use_cfg and exists(prefilled_list[i].uncond) and (exists(prompts[i]) or not exists(uncond_prompts_list[i]))
                        for i in prefilled_indices
                    ],
                    uncond_prompts = [
                        uncond_prompts_list[i] if exists(prompts[i]) else None
                        for i in prefilled_indices
                    ] if use_cfg else None,
                    open_last_discrete = [open_flags[i] for i in prefilled_indices],
                    open_discrete_shape = [open_shapes[i] for i in prefilled_indices],
                    schema = schema
                )

            standalone_u = []
            for ind, ctx_ext in zip(prefilled_indices, ext_ctxs):
                ctxs[ind] = ctx_ext
                u_prompt = uncond_prompts_list[ind]
                if use_cfg and exists(u_prompt) and not exists(prompts[ind]):
                    u_parts = self._normalize_raw_prompt_parts(u_prompt, schema = schema)
                    if not exists(force_modality_at_start) and exists(tail := ctx_ext.forced_tail_tokens()):
                        u_parts = [*u_parts, tail]
                    standalone_u.append((ind, u_parts))

            if standalone_u:
                u_ctxs = self.prefill_many(
                    [u_p for _, u_p in standalone_u],
                    force_modality_at_start = force_modality_at_start,
                    context_time = commit_context_time,
                    cache_uncond = False,
                    prepend_sos = prepend_sos,
                    schema = schema
                )
                for (ind, _), u_ctx in zip(standalone_u, u_ctxs):
                    ctxs[ind] = ctxs[ind].with_uncond(u_ctx, list(u_ctx.sample))

        raw_indices = [i for i, ctx in enumerate(prefilled_list) if not exists(ctx)]

        if raw_indices:
            want_uncond = use_cfg and (
                exists(force_modality_at_start)
                or guide_needs_prefilled
                or self.has_non_default_attn_rules
                or has_chunk_or_learned_items(self, [self._normalize_raw_prompt_parts(prompts[i], schema = schema) for i in raw_indices])
            )
            raw_ctxs = self.prefill_many(
                [prompts[i] for i in raw_indices],
                force_modality_at_start = force_modality_at_start,
                context_time = commit_context_time,
                cache_uncond = want_uncond,
                uncond_prompts = [uncond_prompts_list[i] for i in raw_indices] if use_cfg else None,
                prepend_sos = prepend_sos,
                open_last_discrete = [open_flags[i] for i in raw_indices],
                open_discrete_shape = [open_shapes[i] for i in raw_indices],
                schema = schema
            )
            for ind, ctx in zip(raw_indices, raw_ctxs):
                ctxs[ind] = ctx

        return ctxs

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
        show_pbar: bool = True,
        max_modalities: int | None = None,
        max_text_tokens: int | None = None,
        return_only_generated: bool = False,
        return_prefilled: bool = False,
        output_modality: Any = None,
        output_format: str | None = None,
        save_to: Any = None,
        continue_modality: bool | Literal['auto'] = 'auto',
        include_prompt: bool = False,
        prepend_sos: bool = True,
        schema: SampleSchema | None = None,
        codecs: dict[ModalityKey, FieldCodec] | None = None,
        _step_control: _StepControl | None = None
    ) -> Any:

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

        `max_modalities` / `max_text_tokens` / `return_only_generated` / `return_prefilled` -
        stop after `max_modalities` modality chunks (or `max_text_tokens` text tokens), return
        only the newly generated delta, and return updated `PrefilledContext`s for closed-loop
        rollouts.
        """

        validate_sampling_args(
            commit_context_time, max_modalities, max_text_tokens,
            return_without_prompt = return_without_prompt,
            return_only_generated = return_only_generated
        )
        device = self.device

        # `None` and raw prompts (tensors / tuples) become a batch of one
        # a list is kept as-is: a list of raw prompts is a batch of prompts, a list of lists is a batch of samples

        # `None`, `ModalityBatch`, and raw prompts (tensors / tuples) become a batch

        is_modality_batch = isinstance(prompts, ModalityBatch)
        if is_modality_batch:
            batch_size = prompts.batch_size
        elif not exists(prompts):
            prompts = [None] * len(prefilled) if isinstance(prefilled, list) else [None]
            batch_size = len(prompts)
        elif not isinstance(prompts, list):
            prompts = [prompts]
            batch_size = 1
        else:
            batch_size = len(prompts)

        if batch_size == 0:
            return ([], []) if return_prefilled else []

        prefilled_list: list[PrefilledContext | None] = normalize_batch_arg(prefilled, batch_size, 'prefilled')
        active_schema = resolve_active_schema(self, schema = schema, codecs = codecs)

        if not exists(_step_control) and not exists(force_modality_at_start) and not is_modality_batch:
            output_modality = infer_output_modality(
                self, prompts,
                output_modality = output_modality,
                output_format = output_format,
                save_to = save_to,
                schema = active_schema,
            )

        # targeted output_modality / modality sequence / inline Generate(...) templates

        has_inline_gen = _has_inline_generate(prompts) if is_modality_batch else any(_has_inline_generate(p) for p in prompts)
        if not exists(_step_control) and (exists(output_modality) or has_inline_gen):
            assert not exists(force_modality_at_start), 'cannot pass both `output_modality` / `Generate(...)` and `force_modality_at_start`'
            assert not return_without_prompt, 'cannot combine `output_modality` / `Generate(...)` with `return_without_prompt = True`'
            uncond_prompts_list = normalize_batch_arg(uncond_prompts, batch_size, 'uncond_prompts')
            return run_sampling_program(
                self, prompts,
                output_modality = output_modality,
                output_format = output_format,
                save_to = save_to,
                continue_modality = continue_modality,
                include_prompt = include_prompt,
                prefilled_list = prefilled_list,
                uncond_prompts_list = uncond_prompts_list,
                max_length = max_length,
                max_text_tokens = max_text_tokens,
                text_temperature = text_temperature,
                text_min_p = text_min_p,
                fixed_modality_shape = fixed_modality_shape,
                init_modality_noise = init_modality_noise,
                modality_steps = modality_steps,
                return_unprocessed_modalities = return_unprocessed_modalities,
                return_only_generated = return_only_generated,
                cfg_scale = cfg_scale,
                velocity_guide_fn = velocity_guide_fn,
                commit_context_time = commit_context_time,
                show_pbar = show_pbar,
                prepend_sos = prepend_sos,
                schema = active_schema,
                return_prefilled = return_prefilled,
            )

        if is_modality_batch:
            prompts = prompts.unbind()

        if self.num_text_tokens == 0 and self.num_discrete_modalities == 0:
            assert not return_prefilled, '`return_prefilled` is not supported when `num_text_tokens == 0` and `num_discrete_modalities == 0`'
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
            return [
                self._wrap_sampled([ModalityItem(mod_key, item)])
                for item in generated.unbind(0)
            ]

        guide_fn, guide_needs_prefilled = prepare_velocity_guide_fn(velocity_guide_fn)
        uncond_prompts_list = normalize_batch_arg(uncond_prompts, len(prompts), 'uncond_prompts')
        rules_cpu = self._effective_attn_rules_cpu()

        # build initial states - either extending `PrefilledContext`s or prefilling from scratch

        forced_modality_id, forced_modality_shape = parse_forced_modality_at_start(force_modality_at_start)

        open_flags, open_shapes = (
            resolve_open_discrete_prompts(self, prompts, active_schema)
            if continue_modality is True and not exists(_step_control) else
            (None, None)
        )

        ctxs = self._prepare_sampling_contexts(
            prompts, prefilled_list, uncond_prompts_list,
            force_modality_at_start = force_modality_at_start,
            cfg_scale = cfg_scale,
            commit_context_time = commit_context_time,
            guide_needs_prefilled = guide_needs_prefilled,
            prepend_sos = prepend_sos,
            open_last_discrete = open_flags,
            open_discrete_shape = open_shapes,
            schema = active_schema
        )
        has_pad_roles = any(ctx.has_pad_roles for ctx in ctxs)
        keep_meta = self.has_non_default_attn_rules or guide_needs_prefilled or has_pad_roles or return_prefilled

        states = [_SamplingState.from_prefilled(ctx, batch_idx = i, keep_meta = keep_meta, device = device) for i, ctx in enumerate(ctxs)]
        first_logits = stack([state.last_logits for state in states], dim = 0)
        text_masks, meta_masks = build_step_control_masks(self, _step_control, device)

        def reached_text_limit(state: _SamplingState) -> bool:
            return exists(max_text_tokens) and state.num_text_tokens >= max_text_tokens

        def reached_limits(state: _SamplingState, *, add_tokens: int = 0, add_modalities: int = 0) -> bool:
            return (
                state.num_tokens + add_tokens > max_length
                or (exists(max_modalities) and state.num_modalities + add_modalities >= max_modalities)
                or reached_text_limit(state)
            )

        def enter_modality(state, slot: int, modality_shape: tuple[int, ...]):
            mod = self.get_modality_info_by_slot(slot)
            proj_shape = self._proj_shape_for_latent_shape(mod, modality_shape)
            state.curr_modality_id = slot
            state.modality_shape = modality_shape
            state.modality_length = math.prod(modality_shape)
            state.proj_shape = proj_shape
            state.proj_length = math.prod(proj_shape)
            state.dim_latent = mod.dim_latent
            state.phase = 'modality'

        def maybe_transition_to_modality(state, last_token_id = None):
            f_id = None if state.forced_consumed else forced_modality_id
            f_shape = None if state.forced_consumed else forced_modality_shape
            transition = self.get_modality_transition(
                state.curr_seq,
                fixed_modality_shape,
                f_id,
                f_shape,
                last_token_id = last_token_id
            )

            if not exists(transition):
                return False

            curr_modality_id, modality_shape = transition
            state.forced_consumed = True
            enter_modality(state, curr_modality_id, modality_shape)
            return True

        def maybe_transition_to_discrete(state, last_token_id = None, *, from_prompt: bool = False):
            f_id = None if state.forced_consumed else forced_modality_id
            f_shape = None if state.forced_consumed else forced_modality_shape
            transition = get_discrete_modality_transition(
                self,
                state.curr_seq,
                f_id,
                f_shape,
                last_token_id = last_token_id
            )

            if not exists(transition):
                return False

            key, d_shape = transition
            state.forced_consumed = True
            state.curr_discrete_key = key
            state.discrete_tokens = []
            state.discrete_shape = d_shape
            state.discrete_target_len = math.prod(d_shape) if exists(d_shape) else None
            state.needs_finalize_discrete = False
            dmod_attn_id = self.attn_mod_key_to_id[key]
            already_in_forced = (
                (from_prompt or not exists(last_token_id))
                and exists(state.cache_mod_ids) and state.cache_mod_ids.numel() > 0
                and int(state.cache_mod_ids[-1].item()) == dmod_attn_id
            )
            if not already_in_forced:
                state.alloc_chunk_id()
            state.phase = 'discrete'
            return True

        def close_modality(state: _SamplingState, close_id: int, close_tok: Tensor | None = None) -> Tensor:
            if not exists(close_tok):
                close_tok = tensor([close_id], device = device, dtype = torch.long)
            state.curr_seq = close_tok
            state.sample.append(close_tok)
            state.last_token = close_tok
            state.last_token_id = int(close_id)
            state.needs_commit_last_token = True
            state.num_modalities += 1
            state.has_text_content = False
            state.phase = 'done' if reached_limits(state) else 'text'
            return close_tok

        def merge_discrete_suffix(state, dmod, suffix: Tensor):
            prev_idx = state.num_prompt_parts - 1
            if not (0 <= prev_idx < len(state.sample)):
                return
            prev_item = state.sample[prev_idx]
            prev_inner = prev_item.item if isinstance(prev_item, Chunk) else prev_item
            if not (isinstance(prev_inner, tuple) and len(prev_inner) >= 2 and same_modality_key(prev_inner[0], dmod.key) and is_tensor(prev_inner[1])):
                return
            merged = cat((prev_inner[1].to(device).reshape(-1), suffix.reshape(-1)), dim = 0)
            if exists(state.discrete_shape) and merged.numel() == math.prod(state.discrete_shape):
                merged = merged.reshape(*state.discrete_shape)
            new_inner = (dmod.key, merged, *prev_inner[2:])
            state.sample[prev_idx] = replace(prev_item, item = new_inner) if isinstance(prev_item, Chunk) else new_inner

        def append_discrete_result(state, dmod):
            sampled_discrete = tensor(state.discrete_tokens, device = device, dtype = torch.long)
            if exists(state.discrete_shape) and state.discrete_prefix_len == 0:
                sampled_discrete = sampled_discrete.reshape(*state.discrete_shape)

            if state.discrete_prefix_len > 0:
                state.generated_discrete_suffix = (dmod.key, sampled_discrete)
                merge_discrete_suffix(state, dmod, sampled_discrete)
            else:
                state.sample.append((dmod.key, sampled_discrete))

            state.pending_token_meta = (self.attn_mod_key_to_id[dmod.key], state.curr_chunk_id, ROLE_SUFFIX_FRAME)
            state.clear_discrete()
            state.alloc_chunk_id(force = True)
            close_modality(state, dmod.eod_id)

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
            state.last_token_id = int(token_id)
            state.needs_commit_last_token = True

            reached_target = exists(state.discrete_target_len) and len(state.discrete_tokens) >= state.discrete_target_len
            reached_budget = (not exists(state.discrete_target_len)) and state.num_tokens > max_length

            if reached_target or reached_budget:
                if not return_prefilled and reached_limits(state, add_modalities = 1):
                    append_discrete_result(state, dmod)
                else:
                    state.needs_finalize_discrete = True

        def push_text_token(state, token, token_id: int | None = None):
            state.curr_seq = append_text_token(state.sample, token)
            state.last_token = token
            state.last_token_id = int(token_id) if exists(token_id) else None
            state.needs_commit_last_token = True
            state.num_tokens += 1

        def commit_meta_token(state, token, token_id, pbar = None):
            slot, som_id = _step_control.predict_meta_for
            push_text_token(state, token, token_id)
            state.meta_tokens += 1

            if exists(pbar):
                pbar.update(1)

            if token_id != som_id:
                return

            mod = self.get_modality_info_by_slot(slot)
            maybe_meta_tensor = get_tokens_since_rightmost_id(state.curr_seq, self.meta_id)
            parsed = parse_modality_shape(self.decode_chars(maybe_meta_tensor[:-1]), mod.to_shape_fn) if maybe_meta_tensor.numel() > 1 else None
            valid = (
                exists(parsed)
                and len(parsed) > 0
                and all(d > 0 for d in parsed)
                and (not exists(mod.num_dim) or len(parsed) == mod.num_dim)
                and math.prod(parsed) <= max_length
            )
            modality_shape = parsed if valid else mod.default_shape
            assert exists(modality_shape), (
                f'model did not predict a valid shape for continuous modality {self.continuous_id_to_key[slot]!r} '
                f'(received {parsed!r}) and no `default_shape` is set'
            )

            state.alloc_chunk_id()
            enter_modality(state, slot, modality_shape)

        def commit_text_token(state, token, token_id, pbar = None):
            if exists(_step_control) and _step_control.target_kind == 'text':
                if token_id in _step_control.text_intercept_ids or token_id in _step_control.stop_token_ids:
                    state.phase = 'done'
                    return
                if token_id in _step_control.text_allowed_openers:
                    push_text_token(state, token, token_id)
                    opener_key = (
                        self.continuous_id_to_key[self._som_id_to_slot[token_id]] if token_id in self._som_id_to_slot else
                        self.sod_id_to_key.get(token_id)
                    )
                    opener_mod_id = self.attn_mod_key_to_id[opener_key] if exists(opener_key) else 0
                    state.pending_token_meta = (opener_mod_id, state.alloc_chunk_id(), ROLE_CAUSAL)
                    state.pending_chunk_kind = 'forced'
                    state.phase = 'done'
                    return

            push_text_token(state, token, token_id)
            state.num_text_tokens += 1

            if token_id < self.num_text_tokens:
                state.has_text_content = True

            if exists(pbar):
                pbar.update(1)

            if token_id == self.eos_id:
                logger.info(f'detecting an end of string token [{self.eos_id}], terminating sampling early')
                state.is_done = True
                state.phase = 'done'
                return

            if exists(_step_control) and _step_control.target_kind == 'text' and _step_control.stop_strings and exists(_step_control.text_decoder):
                gen_text = state.curr_seq[state.prompt_last_text_len:] if len(state.sample) == state.num_prompt_parts else state.curr_seq
                valid_gen = gen_text[(gen_text >= 0) & (gen_text < self.num_text_tokens)]
                decoded_so_far = _step_control.text_decoder(valid_gen)
                if any(decoded_so_far.endswith(s) for s in _step_control.stop_strings):
                    state.phase = 'done'
                    return

            if maybe_transition_to_modality(state, token_id):
                next_key = self.continuous_id_to_key[state.curr_modality_id]
                next_cid = state.alloc_chunk_id()
                desc = f'decoding modality [{next_key}]'
            elif maybe_transition_to_discrete(state, token_id):
                next_key = state.curr_discrete_key
                next_cid = state.curr_chunk_id
                desc = f'decoding discrete [{next_key}]'
            else:
                if state.num_tokens > max_length or reached_text_limit(state):
                    state.phase = 'done'
                return

            if state.has_text_content:
                state.num_modalities += 1
                state.has_text_content = False

            if reached_limits(state):
                state.pending_token_meta = (self.attn_mod_key_to_id[next_key], next_cid, ROLE_CAUSAL)
                state.pending_chunk_kind = 'forced'
                state.curr_modality_id = None
                state.clear_discrete()
                state.phase = 'done'
                return

            if exists(pbar):
                pbar.set_description(desc)

        # determine if to transition from start (a prompt ending in [som], [sod], or [meta])

        for state in states:
            if state.phase in ('done', 'discrete'):
                continue
            init_tid = state.last_token_id
            if exists(_step_control) and exists(_step_control.predict_meta_for) and state.curr_seq.numel() > 0:
                tail_id = init_tid if exists(init_tid) else int(state.curr_seq[-1].item())
                if tail_id == self.meta_id:
                    state.phase = 'meta'
                    continue
            if not maybe_transition_to_modality(state, last_token_id = init_tid):
                maybe_transition_to_discrete(state, last_token_id = init_tid, from_prompt = True)

        ar_init_states = [(ind, state) for ind, state in enumerate(states) if state.phase in ('text', 'discrete', 'meta')]

        # kv cache & attention mask helpers

        has_rule_or_pad = self.has_non_default_attn_rules or has_pad_roles
        rules_dev = self.attn_rules.to(device) if has_rule_or_pad else None
        kv_mask = partial(build_kv_padding_mask, device = device, rules_dev = rules_dev, rules_cpu = rules_cpu)

        def advance_text_cache(group):
            session = ArBatchSession(self, group, max_length, rules_dev = rules_dev)
            embed = session.step()
            session.flush()
            return embed

        def commit_ar_token(state, token, token_id, pbar = None):
            if state.phase == 'discrete':
                commit_discrete_token(state, token, token_id, pbar = pbar)
                return
            if state.phase == 'meta':
                commit_meta_token(state, token, token_id, pbar = pbar)
                return

            commit_text_token(state, token, token_id, pbar = pbar)

        # sample first token for all samples starting in text, causal discrete, or meta shape phase in one batched pass

        if ar_init_states:
            indices, group = zip(*ar_init_states)
            init_logits = first_logits[list(indices)]
            sampled, sampled_ids = sample_ar_batch(
                self, group, init_logits,
                temperature = text_temperature, min_p = text_min_p,
                step_control = _step_control, text_masks = text_masks, meta_masks = meta_masks
            )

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
                        sampled, sampled_ids = sample_ar_batch(
                            self, to_sample, logits,
                            temperature = text_temperature, min_p = text_min_p,
                            step_control = _step_control, text_masks = text_masks, meta_masks = meta_masks
                        )

                        for state, logits_row, token, token_id in zip(to_sample, logits, sampled, sampled_ids):
                            state.last_logits = logits_row
                            commit_ar_token(state, token, token_id, pbar = pbar)

                    for state in to_finalize:
                        append_discrete_result(state, self.get_discrete_modality_info(state.curr_discrete_key))

                    next_ar = [s for s in ar_group if s.phase in ('text', 'discrete', 'meta')]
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

            mods = [self.get_modality_info_by_slot(state.curr_modality_id) for state in group]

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
                if (exists(mod.pos_emb_mlp) and len(state.proj_shape) > 0) else None
                for state, mod in zip(group, mods)
            ]

            # initial noise for the joint ode state - each sample at its own (length, dim) slice

            target_dtype = self.zero.dtype
            noise = torch.zeros((group_batch, max_modality_length, max_dim_latent), device = device, dtype = target_dtype)

            for ind, (state, mod, modality_length, dim_latent) in enumerate(zip(group, mods, modality_lengths, dim_latents)):
                noise[ind, :modality_length, :dim_latent] = self._sample_init_noise(mod, state.modality_shape, init_modality_noise, target_dtype).reshape(modality_length, dim_latent)

            # prepare conditional + unconditional kv caches (batched prefill for CFG)

            cache_tensor = pad_kv_caches([state.cache for state in group], max_seq_len)
            use_cfg = cfg_scale != 1.
            group_indices = tuple(state.batch_idx for state in group)

            mod_q_ids = [
                self.attn_mod_key_to_id[self.continuous_id_to_key[state.curr_modality_id]]
                for state in group
            ] if (self.has_custom_attn_rules or has_rule_or_pad or guide_needs_prefilled or keep_meta) else None

            cond_tokens_seen = [state.tokens_seen for state in group]
            positions = tensor(cond_tokens_seen, device = device, dtype = torch.long)
            rotary_emb = self.rotary_emb(positions).view(group_batch, 1, 1, -1).expand(-1, -1, max_proj_length, -1)
            mask = kv_mask(cache_seq_lens, max_seq_len, proj_lengths, max_proj_length, group = group, q_mod_ids = mod_q_ids)
            cond_no_pos_keys, cond_no_pos_keys_cpu = _pad_bool_prefix_mask(
                [state.cache_no_pos_keys for state in group], max_seq_len, max_proj_length, device
            )

            if use_cfg:
                if all(state.has_valid_uncond_cache for state in group):
                    u_ctxs = [state.uncond for state in group]
                else:
                    u_ctxs = self._prefill_uncond_histories(
                        [state.uncond_history(self.null_text_id) for state in group],
                        [state.prompt_context_time for state in group],
                        rules_cpu
                    )

                uncond_seq_lens = [c.seq_len for c in u_ctxs]
                uncond_tokens_seen = [c.tokens_seen for c in u_ctxs]
                uncond_mod_ids = [to_device_if_exists(c.cache_mod_ids, device, has_rule_or_pad) for c in u_ctxs]
                uncond_chunk_ids = [to_device_if_exists(c.cache_chunk_ids, device, has_rule_or_pad) for c in u_ctxs]
                uncond_roles = [to_device_if_exists(c.cache_roles, device, has_rule_or_pad) for c in u_ctxs]
                joint_max_seq_len = max(max_seq_len, max(uncond_seq_lens))
                uncond_cache_batch = pad_kv_caches([c.cache.to(device) for c in u_ctxs], joint_max_seq_len)

                cond_cache_joint = pad_right_at_dim_to(cache_tensor, joint_max_seq_len, dim = -2)
                joint_cache = cat((cond_cache_joint, uncond_cache_batch), dim = 2)

                same_uncond_layout = (
                    joint_max_seq_len == max_seq_len
                    and uncond_seq_lens == cache_seq_lens
                    and uncond_tokens_seen == cond_tokens_seen
                    and (
                        not has_rule_or_pad
                        or all(
                            same_opt_tensor(u_m, state.cache_mod_ids)
                            and same_opt_tensor(u_c, state.cache_chunk_ids)
                            and same_opt_tensor(u_r, state.cache_roles)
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
                    cond_mask_j = kv_mask(cache_seq_lens, joint_max_seq_len, proj_lengths, max_proj_length, group = group, q_mod_ids = mod_q_ids)
                    uncond_q_cids = [
                        c[-1] if (exists(c) and c.numel() > 0) else state.curr_chunk_id
                        for state, c in zip(group, uncond_chunk_ids)
                    ]
                    uncond_mask_j = kv_mask(
                        uncond_seq_lens, joint_max_seq_len, proj_lengths, max_proj_length,
                        group = group, q_mod_ids = mod_q_ids, q_chunk_ids = uncond_q_cids,
                        mod_ids_list = uncond_mod_ids, chunk_ids_list = uncond_chunk_ids, roles_list = uncond_roles
                    )
                    if exists(cond_mask_j) or exists(uncond_mask_j):
                        full_m = torch.ones((group_batch, max_proj_length, joint_max_seq_len + max_proj_length), device = device, dtype = torch.bool)
                        joint_mask = cat((default(cond_mask_j, full_m), default(uncond_mask_j, full_m)), dim = 0)
                    else:
                        joint_mask = None
                joint_no_pos_keys, joint_no_pos_keys_cpu = _pad_bool_prefix_mask(
                    [*(state.cache_no_pos_keys for state in group), *(c.cache_no_pos_keys for c in u_ctxs)],
                    joint_max_seq_len, max_proj_length, device
                )
            else:
                joint_max_seq_len = max_seq_len
                joint_cache = cache_tensor
                joint_rotary = rotary_emb
                joint_mask = mask
                joint_no_pos_keys, joint_no_pos_keys_cpu = cond_no_pos_keys, cond_no_pos_keys_cpu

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
                joint_expert_route = build_expert_route(None, self.num_experts, ids_cpu = exp_ids_cpu.repeat(2, 1), device = device) if use_cfg else mod_expert_route
            else:
                mod_expert_route = joint_expert_route = None

            def project_to_model(mod, latent, m_shape):
                return mod.latent_to_model(unflatten_latent(latent, mod, m_shape)).reshape(latent.shape[0], -1, self.dim)

            def project_to_latent(mod, embed, p_shape):
                return flatten_latent(mod.model_to_latent(embed.reshape(embed.shape[0], *p_shape, self.dim)), mod)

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
                    no_pos_keys = joint_no_pos_keys,
                    _no_pos_keys_cpu = joint_no_pos_keys_cpu,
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

            # sync `state.prefilled` if tokens or earlier modalities were generated since initial prefill
            if guide_needs_prefilled:
                for state, mod in zip(group, mods):
                    self._sync_state_prefilled(state, mod)

            final = self._integrate_ode(ode_step_fn, noise, modality_steps)

            # commit the final sampled modalities into the kv cache if continuing or returning prefilled context

            will_continue = return_prefilled or any(
                not reached_limits(state, add_tokens = state.modality_length, add_modalities = 1)
                for state in group
            )
            keep_uncond_kv = (
                return_prefilled
                and use_cfg
                and commit_context_time == 1.
                and all(u_ctx.can_commit_modality(q_mid, commit_context_time) for u_ctx, q_mid in zip(u_ctxs, mod_q_ids))
            )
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
                    cat((final_x, final_x), dim = 0) if keep_uncond_kv else final_x,
                    times = final_t,
                    cache = joint_cache if keep_uncond_kv else cache_tensor,
                    decode_length = max_proj_length,
                    rotary_emb = joint_rotary if keep_uncond_kv else rotary_emb,
                    attn_mask = joint_mask if keep_uncond_kv else mask,
                    is_any_modality = True,
                    return_kv_cache = True,
                    expert_ids = joint_expert_route if keep_uncond_kv else mod_expert_route,
                    no_pos_keys = joint_no_pos_keys if keep_uncond_kv else cond_no_pos_keys,
                    _no_pos_keys_cpu = joint_no_pos_keys_cpu if keep_uncond_kv else cond_no_pos_keys_cpu
                )

            # commit the final kv cache, append the sampled modality and the [eom] token

            cond_commit_max_len = joint_max_seq_len if keep_uncond_kv else max_seq_len
            eom_toks = tensor([mod.eom_id for mod in mods], device = device, dtype = torch.long)

            for ind, (seq_len, modality_length, proj_length, state, mod) in enumerate(zip(cache_seq_lens, modality_lengths, proj_lengths, group, mods)):
                if exists(new_kv_cache):
                    state.cache = slice_kv_cache(new_kv_cache, ind, seq_len, cond_commit_max_len, proj_length)
                state.uncond = None
                state.uncond_state = None
                state.tokens_seen += 1

                mod_key = self.continuous_id_to_key[state.curr_modality_id]
                mod_role = chunk_token_role('continuous', self_attn_rule(rules_cpu, mod_q_ids[ind])) if exists(mod_q_ids) else ROLE_CAUSAL

                if exists(state.cache_mod_ids):
                    mod_cid = state.curr_chunk_id
                    state.append_cache_meta(mod_q_ids[ind], mod_cid, mod_role, 'continuous', length = proj_length)
                    state.pending_token_meta = (mod_q_ids[ind], mod_cid, ROLE_SUFFIX_FRAME)
                    state.alloc_chunk_id(force = True)
                elif exists(state.cache_no_pos_keys):
                    state.cache_no_pos_keys = append_full(state.cache_no_pos_keys, False, proj_length)

                sampled_modality = unflatten_latent(final[ind:ind + 1, :modality_length, :state.dim_latent], mod, state.modality_shape)[0]
                state.sample.append((mod_key, sampled_modality))
                state.num_tokens += modality_length
                state.num_past_modalities += 1
                state.curr_modality_id = None
                close_tok = close_modality(state, mod.eom_id, close_tok = eom_toks[ind : ind + 1])

                if keep_uncond_kv:
                    state.uncond_state = _SamplingState.from_prefilled_modality(
                        u_ctxs[ind],
                        cache = slice_kv_cache(new_kv_cache, group_batch + ind, uncond_seq_lens[ind], joint_max_seq_len, proj_length),
                        mod_key = mod_key, sampled_modality = sampled_modality, close_tok = close_tok,
                        mod_id = mod_q_ids[ind], mod_role = mod_role, proj_length = proj_length, device = device
                    )

                pbar.update(modality_length)

        # phase-grouped scheduling - all samples in the same phase share a forward pass

        with tqdm(total = len(states) * max_length, disable = not show_pbar) as pbar:
            while not all(state.phase == 'done' for state in states):
                ar_group = [state for state in states if state.phase in ('text', 'discrete', 'meta')]

                if ar_group:
                    run_ar_group(ar_group)

                modality_group = [state for state in states if state.phase == 'modality']

                while modality_group:
                    step_modality(modality_group)
                    modality_group = [state for state in modality_group if state.phase == 'modality']

        for state in states:
            logger.info(f'sampling stopped at length: {state.num_tokens} / {max_length}')

        samples = []
        for state in states:
            sliced = slice_sample_output(
                state.sample, state.num_prompt_parts, state.prompt_last_text_len,
                return_without_prompt = return_without_prompt,
                return_only_generated = return_only_generated
            )
            if exists(state.generated_discrete_suffix) and (return_without_prompt or return_only_generated):
                sliced = [state.generated_discrete_suffix, *sliced]
            samples.append(sliced)

        sample_metas = [
            (None, 0) if (return_without_prompt or return_only_generated) else (state.num_prompt_parts, state.prompt_last_text_len)
            for state in states
        ]
        finalized = self._finalize_samples(
            samples,
            return_unprocessed_modalities = return_unprocessed_modalities,
            batched = True,
            sample_metas = sample_metas,
            skip_discrete_decode = bool(exists(_step_control) and _step_control.skip_discrete_decode),
            schema = active_schema
        )

        if not exists(_step_control):
            finalized = apply_free_sample_options(self, finalized, schema = active_schema, output_format = output_format, save_to = save_to)

        if not return_prefilled:
            return finalized

        pre_forced = [
            state.last_logits.unsqueeze(0) if state.pending_chunk_kind == 'forced' else None
            for state in states
        ]
        uncond_states = [state.uncond_state for state in states]
        to_commit = [
            s for state, u_state in zip(states, uncond_states)
            for s in (state, u_state)
            if exists(s) and s.needs_commit_last_token and exists(s.last_token)
        ]
        if to_commit:
            embed = advance_text_cache(to_commit)
            committed_logits = self.to_text_logits(embed[:, -1])
            for s, logits_row in zip(to_commit, committed_logits):
                s.last_logits = logits_row

        prefilled_out = [
            state.to_prefilled(
                uncond = u_state.to_prefilled() if exists(u_state) else state.uncond,
                uncond_sample = state.uncond_history(self.null_text_id) if exists(state.uncond_sample) else None,
                pre_forced_logits = pre_forced[ind]
            )
            for ind, (state, u_state) in enumerate(zip(states, uncond_states))
        ]

        return finalized, prefilled_out

    def sample_next(
        self,
        prompt: SamplePrompt = None,
        *,
        prefilled: PrefilledContext | None = None,
        max_modalities: int | None = 1,
        max_text_tokens: int | None = None,
        return_only_generated: bool | None = None,
        return_prefilled: bool = True,
        show_pbar: bool = False,
        **kwargs
    ) -> Any:
        """ generate one modality at a time (or up to `max_text_tokens` text tokens, e.g. 1) and return `(generated, prefilled)` for closed-loop rollouts """

        kwargs.setdefault('cache_kv', True)
        eff_return_only_generated = default(return_only_generated, not kwargs.get('return_without_prompt', False))

        return self.sample_one(
            prompt = prompt,
            prefilled = prefilled,
            max_modalities = max_modalities,
            max_text_tokens = max_text_tokens,
            return_only_generated = eff_return_only_generated,
            return_prefilled = return_prefilled,
            show_pbar = show_pbar,
            **kwargs
        )

    def sample_next_many(
        self,
        prompts: list[SamplePrompt] | SamplePrompt = None,
        *,
        prefilled: PrefilledContext | list[PrefilledContext | None] | None = None,
        max_modalities: int | None = 1,
        max_text_tokens: int | None = None,
        return_only_generated: bool | None = None,
        return_prefilled: bool = True,
        show_pbar: bool = False,
        **kwargs
    ) -> Any:
        """ batched counterpart to `sample_next` - advance a batch of rollouts by one modality (or `max_text_tokens` text tokens) """

        eff_return_only_generated = default(return_only_generated, not kwargs.get('return_without_prompt', False))

        return self.sample_many(
            prompts = prompts,
            prefilled = prefilled,
            max_modalities = max_modalities,
            max_text_tokens = max_text_tokens,
            return_only_generated = eff_return_only_generated,
            return_prefilled = return_prefilled,
            show_pbar = show_pbar,
            **kwargs
        )

    def _get_rollout_plan(
        self,
        batch: int,
        horizon: int,
        prefix_len: int,
        c_mod: ModalityInfo,
        g_mod: ModalityInfo,
        c_shape: tuple[int, ...],
        g_shape: tuple[int, ...],
        ln_c: int,
        ln_g: int,
        modality_steps: int,
        device: torch.device,
        dtype: torch.dtype
    ) -> _RolloutPlan:
        key = (
            batch, horizon, prefix_len, c_mod.modality_type, g_mod.modality_type,
            c_shape, g_shape, ln_c, ln_g, modality_steps, device, dtype,
        )

        def build() -> _RolloutPlan:
            c_key = self.continuous_id_to_key[c_mod.modality_type]
            g_key = self.continuous_id_to_key[g_mod.modality_type]
            e_c = self.attn_mod_to_expert[self.attn_mod_key_to_id[c_key]]
            e_g = self.attn_mod_to_expert[self.attn_mod_key_to_id[g_key]]

            mc, sc, somc, eomc = get_cached_meta_tokens(self, device, join([*map(str, c_shape)], ','), c_mod.modality_type)
            mg, sg, somg, eomg = get_cached_meta_tokens(self, device, join([*map(str, g_shape)], ','), g_mod.modality_type)
            pref_c_ids = cat((mc, sc, somc))
            mid_cg_ids = cat((eomc, mg, sg, somg))
            la_p, l_mid = int(pref_c_ids.numel()), int(mid_cg_ids.numel())

            step0_len = la_p + ln_c + l_mid
            stepk_len = ln_g + 1 + step0_len

            exp0_cpu = tensor([0] * la_p + [e_c] * ln_c + [0] * l_mid, dtype = torch.int64).unsqueeze(0).expand(batch, -1)
            expk_cpu = tensor([e_g] * ln_g + [0] * (1 + la_p) + [e_c] * ln_c + [0] * l_mid, dtype = torch.int64).unsqueeze(0).expand(batch, -1)
            route0 = build_expert_route(None, self.num_experts, ids_cpu = exp0_cpu, device = device) if self.num_experts > 1 else None
            routek = build_expert_route(None, self.num_experts, ids_cpu = expk_cpu, device = device) if self.num_experts > 1 else None
            route_g = ExpertRoute.for_single(e_g, batch, ln_g) if self.num_experts > 1 else None

            t_one = tensor([1.0], device = device, dtype = dtype)
            slot0_cpu = torch.zeros((batch, step0_len), dtype = torch.int64)
            slot0_cpu[:, la_p : la_p + ln_c] = 1
            stc0 = build_chunked_slot_time_cond(slot0_cpu, t_one, device)

            slotk_cpu = torch.zeros((batch, stepk_len), dtype = torch.int64)
            slotk_cpu[:, :ln_g] = 1
            slotk_cpu[:, ln_g + 1 + la_p : ln_g + 1 + la_p + ln_c] = 1
            stck = build_chunked_slot_time_cond(slotk_cpu, t_one, device)

            # causal mask within each step + bidirectional self-attention within multi-token modalities
            tril0 = torch.ones((step0_len, step0_len), device = device, dtype = torch.bool).tril_()
            tril0[la_p : la_p + ln_c, la_p : la_p + ln_c] = True
            trilk = torch.ones((stepk_len, stepk_len), device = device, dtype = torch.bool).tril_()
            trilk[:ln_g, :ln_g] = True
            trilk[ln_g + 1 + la_p : ln_g + 1 + la_p + ln_c, ln_g + 1 + la_p : ln_g + 1 + la_p + ln_c] = True

            masks, pos = [], prefix_len
            for h in range(horizon):
                bl, tril = (step0_len, tril0) if h == 0 else (stepk_len, trilk)
                m = cat((torch.ones((bl, pos), device = device, dtype = torch.bool), tril), dim = -1)
                masks.append(m.unsqueeze(0).expand(batch, -1, -1))
                pos += bl

            rot0_rel = tensor([*range(la_p), *[la_p] * ln_c, *range(la_p + 1, la_p + 1 + l_mid)], device = device, dtype = torch.long)
            rot0_adv = la_p + 1 + l_mid
            rotk_rel = tensor([*[0] * ln_g, 1, *range(2, 2 + la_p), *[2 + la_p] * ln_c, *range(3 + la_p, 3 + la_p + l_mid)], device = device, dtype = torch.long)
            rotk_adv = 2 + rot0_adv
            ts = torch.linspace(0., 1., modality_steps, device = device, dtype = dtype)

            return _RolloutPlan(
                pref_c_ids = pref_c_ids, mid_cg_ids = mid_cg_ids, eomg = eomg,
                step0_len = step0_len, stepk_len = stepk_len,
                route0 = route0, routek = routek, route_g = route_g,
                stc0 = stc0, stck = stck, masks = tuple(masks),
                rot0_rel = rot0_rel, rot0_adv = rot0_adv,
                rotk_rel = rotk_rel, rotk_adv = rotk_adv,
                ts = ts,
            )

        return get_lru_cache(self, '_rollout_plan_cache', max_size = 16).get_or_build(key, build)

    @torch.no_grad()
    def _rollout_continuous_kv(
        self,
        ctxs: list[PrefilledContext],
        cond_key: ModalityKey,
        cond_latents: Tensor,
        gen_key: ModalityKey,
        gen_shape: tuple[int, ...],
        *,
        modality_steps: int,
        init_modality_noise: Tensor | None = None,
        return_unprocessed_modalities: bool = True,
    ) -> Tensor:
        """ Fast fused KV-workspace rollout used transparently by `sample_many` for uniform continuous rollouts. """
        device, dtype = self.device, self.zero.dtype
        batch, horizon = cond_latents.shape[0], cond_latents.shape[1]
        prefix_len, tokens_seen = ctxs[0].seq_len, ctxs[0].tokens_seen

        c_mod = self.get_modality_info(cond_key)
        g_mod = self.get_modality_info(gen_key)
        cond = cond_latents.to(device = device, dtype = dtype)
        c_shape = tuple(cond.shape[3:]) if c_mod.channel_first_latent else tuple(cond.shape[2:-1])

        def run_codec(fn, x: Tensor) -> Tensor:
            with temp_eval(fn):
                if self.modality_encoder_decoder_requires_batch_dim:
                    return fn(x)
                return stack([fn(t) for t in x.unbind(0)])

        c_flat = cond.reshape(batch * horizon, *cond.shape[2:])
        if exists(c_mod.encoder):
            c_flat = run_codec(c_mod.encoder, c_flat)
            c_shape = tuple(c_flat.shape[2:]) if c_mod.channel_first_latent else tuple(c_flat.shape[1:-1])
        if exists(c_mod.normalizer):
            c_flat = apply_latent_normalizer(c_mod.normalizer, c_flat, c_mod.channel_first_latent, batched = True)

        c_proj = c_mod.latent_to_model(c_flat)
        c_proj_shape = tuple(c_proj.shape[1:-1])
        ln_c = math.prod(c_proj_shape)
        c_embs = c_proj.reshape(batch, horizon, ln_c, self.dim)
        if exists(c_mod.pos_emb_mlp) and len(c_proj_shape) > 0:
            c_embs = c_embs + c_mod.pos_emb_mlp(tensor(c_proj_shape, device = device), flatten = True)

        g_proj_shape = self._proj_shape_for_latent_shape(g_mod, gen_shape)
        ln_g = math.prod(g_proj_shape)
        g_lat_len = math.prod(gen_shape)
        pos_emb_g = g_mod.pos_emb_mlp(tensor(g_proj_shape, device = device), flatten = True) if (exists(g_mod.pos_emb_mlp) and len(g_proj_shape) > 0) else None

        plan = self._get_rollout_plan(batch, horizon, prefix_len, c_mod, g_mod, c_shape, gen_shape, ln_c, ln_g, modality_steps, device, dtype)
        emb_pref_c = self.text_embed(plan.pref_c_ids).unsqueeze(0).expand(batch, -1, -1)
        emb_mid_cg = self.text_embed(plan.mid_cg_ids).unsqueeze(0).expand(batch, -1, -1)
        emb_eom_g = self.text_embed(plan.eomg).unsqueeze(0).expand(batch, -1, -1)

        init_caches = _stack_prefilled_caches(ctxs, device)
        num_layers, _, _, num_heads, _, dim_head = init_caches.shape
        max_ws_len = prefix_len + plan.step0_len + (horizon - 1) * plan.stepk_len + ln_g
        ws = torch.empty((num_layers, 2, batch, num_heads, max_ws_len, dim_head), device = device, dtype = dtype)
        ws[..., :prefix_len, :].copy_(init_caches)

        total_rot = plan.rot0_adv + (horizon - 1) * plan.rotk_adv + 1
        all_rot = self.rotary_emb(torch.arange(tokens_seen, tokens_seen + total_rot, device = device))
        dt = plan.ts[1] - plan.ts[0]

        def embed_gen(z_flat: Tensor) -> Tensor:
            raw = g_mod.latent_to_model(unflatten_latent(z_flat, g_mod, gen_shape)).reshape(batch, ln_g, self.dim)
            return (raw + pos_emb_g) if exists(pos_emb_g) else raw

        cur_pos, rot_cur = prefix_len, 0
        prev_g_emb: Tensor | None = None
        preds: list[Tensor] = []

        for h in range(horizon):
            c_emb = c_embs[:, h]
            if h == 0:
                x_blk = cat((emb_pref_c, c_emb, emb_mid_cg), dim = 1)
                blk_len, route_blk, stc_blk, rot_rel, rot_adv = plan.step0_len, plan.route0, plan.stc0, plan.rot0_rel, plan.rot0_adv
            else:
                x_blk = cat((prev_g_emb, emb_eom_g, emb_pref_c, c_emb, emb_mid_cg), dim = 1)
                blk_len, route_blk, stc_blk, rot_rel, rot_adv = plan.stepk_len, plan.routek, plan.stck, plan.rotk_rel, plan.rotk_adv

            rot_blk = all_rot[rot_cur + rot_rel].view(1, 1, blk_len, -1)
            self.transformer(
                x_blk,
                decode_length = blk_len,
                rotary_emb = rot_blk,
                attn_mask = plan.masks[h],
                expert_ids = route_blk,
                slot_time_cond = stc_blk,
                _kv_workspace = (ws, cur_pos),
            )
            cur_pos += blk_len
            rot_cur += rot_adv

            rot_g = all_rot[rot_cur : rot_cur + 1].view(1, 1, 1, -1).expand(-1, -1, ln_g, -1)
            if exists(init_modality_noise):
                z0 = self._sample_init_noise(g_mod, gen_shape, init_modality_noise, dtype).reshape(1, g_lat_len, g_mod.dim_latent)
                z = z0.expand(batch, -1, -1).clone()
            else:
                z = stack([self._sample_init_noise(g_mod, gen_shape, None, dtype).reshape(g_lat_len, g_mod.dim_latent) for _ in range(batch)], dim = 0)

            for s_i in range(modality_steps - 1):
                emb_g = self.transformer(
                    embed_gen(z),
                    times = plan.ts[s_i],
                    decode_length = ln_g,
                    rotary_emb = rot_g,
                    is_any_modality = True,
                    expert_ids = plan.route_g,
                    _kv_workspace = (ws, cur_pos),
                )
                out_g = flatten_latent(g_mod.model_to_latent(emb_g.reshape(batch, *g_proj_shape, self.dim)), g_mod)
                v = clean_to_flow(out_g, z, plan.ts[s_i], self.eps) if self.model_output_clean else out_g
                z = z + dt * v

            preds.append(unflatten_latent(z, g_mod, gen_shape))
            if h < horizon - 1:
                prev_g_emb = embed_gen(z)

        out = stack(preds, dim = 1)
        if not return_unprocessed_modalities:
            flat_out = out.reshape(batch * horizon, *out.shape[2:])
            if exists(g_mod.normalizer):
                flat_out = apply_latent_normalizer(g_mod.normalizer, flat_out, g_mod.channel_first_latent, batched = True, denormalize = True)
            if exists(g_mod.decoder):
                flat_out = run_codec(g_mod.decoder, flat_out)
            out = flat_out.reshape(batch, horizon, *flat_out.shape[1:])
        return out

    def mask_padding_tokens(self, text: Tensor) -> Tensor:
        mask = (text == -1) if self.ignore_index == -1 else ((text == -1) | (text == self.ignore_index))
        return text.masked_fill(mask, 0)

    def _forward_ar_tokens(
        self,
        seq: Int['b n'],
        labels: Int['b n'] | None,
        *,
        cache: Tensor | tuple[Tensor, int] | None = None,
        causal: bool = True,
        key_mask: Bool['b n'] | None = None,
        expert_ids: Int['b n'] | None = None,
        vocab_limit: int | None = None,
        loss_weight: float = 1.0,
        return_loss: bool = True,
        return_embed: bool = False,
        return_hiddens: bool = False,
        return_kv_cache: bool = False,
        return_times: bool = False,
        return_breakdown: bool = False,
        return_intermediates: bool = False,
        inter_spans: list[list[tuple[ModalityKey, int, int]]] | None = None,
        pad_text_intermediates: bool = False,
        separate_intermediates: bool = False,
        is_single_tensor: bool = False,
        stop_at_layer: int | None = None,
        _only_last_logit: bool = False
    ):
        device = self.device
        tokens = self.text_embed(self.mask_padding_tokens(seq))
        raw_cache, tokens_seen = unpack_kv_cache(cache)

        seq_len = tokens.shape[1]
        rotary_emb = self.rotary_emb(torch.arange(tokens_seen, tokens_seen + seq_len, device = device))
        need_hiddens = return_hiddens or (exists(stop_at_layer) and not return_intermediates)

        attn_mask = None
        if exists(key_mask) and not exists(raw_cache):
            attn_mask = rearrange(key_mask, 'b j -> b 1 j')
            if causal:
                causal_2d = torch.ones((seq_len, seq_len), device = device, dtype = torch.bool).tril_()
                attn_mask = attn_mask & rearrange(causal_2d, 'i j -> 1 i j')
            eye = rearrange(torch.eye(seq_len, device = device, dtype = torch.bool), 'i j -> 1 i j')
            attn_mask = torch.where(rearrange(key_mask, 'b i -> b i 1'), attn_mask, eye)

        transformer_out = self.transformer(
            tokens,
            rotary_emb = rotary_emb,
            causal_mask = causal if not exists(attn_mask) else False,
            attn_mask = attn_mask,
            cache = raw_cache,
            decode_length = seq_len if exists(raw_cache) else None,
            return_kv_cache = return_kv_cache,
            return_hiddens = need_hiddens,
            return_intermediates = return_intermediates,
            stop_at_layer = stop_at_layer,
            expert_ids = expert_ids
        )

        embed, hiddens, raw_kv, intermediates = unpack_transformer_out(transformer_out, need_hiddens, return_kv_cache, return_intermediates)
        kv_cache = (raw_kv, tokens_seen + seq_len) if return_kv_cache else None

        if return_intermediates:
            intermediates = intermediates.segment(
                inter_spans,
                pad_text = pad_text_intermediates,
                separate = separate_intermediates,
                is_single_tensor = is_single_tensor
            )

        if exists(stop_at_layer):
            return pack_optional(
                self.zero,
                (need_hiddens, hiddens),
                (return_intermediates, intermediates)
            )

        def project_logits(h: Tensor, slice_vocab: bool) -> Tensor:
            if slice_vocab and exists(vocab_limit):
                return F.linear(h, self.to_text_logits.weight[:vocab_limit])
            return self.to_text_logits(h)

        if not return_loss:
            out = embed if return_embed else (project_logits(embed[:, -1:], True) if _only_last_logit else project_logits(embed, False))
            return pack_optional(
                out,
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, None),
                (return_intermediates, intermediates)
            )

        logits = project_logits(embed, True)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index = self.ignore_index)
        if loss_weight != 1.0:
            loss = loss * loss_weight

        breakdown = LossBreakdown(loss, loss, [], None, None) if return_breakdown else None
        return pack_optional(
            loss,
            (return_breakdown, breakdown),
            (return_hiddens, hiddens),
            (return_times, None),
            (return_intermediates, intermediates)
        )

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
        return_intermediates = False,
        split_intermediates = True,
        pad_text_intermediates = False,
        separate_intermediates = False,
        stop_at_layer: int | None = None,
        _only_last_logit: bool = False,
        return_breakdown = False,
        dual_timestep_ctx: DualTimestepContext | None = None
    ) -> (
        Scalar |
        Float['b _ d'] |
        tuple[Any, ...]
    ):
        if text.device.type == 'cpu':
            upper = self.num_text_tokens if return_loss else self.text_embed.num_embeddings
            validate_token_range(text, upper, ignore_index = self.ignore_index)
        text = text.to(self.device)
        labels = None
        if return_loss:
            text, labels = text[:, :-1], text[:, 1:]
            record_all_token_align(dual_timestep_ctx, text != self.ignore_index)

        inter_spans = [[('text', 0, text.shape[1])] for _ in range(text.shape[0])] if (return_intermediates and split_intermediates) else None
        return self._forward_ar_tokens(
            text, labels,
            cache = cache, vocab_limit = self.num_text_tokens,
            return_loss = return_loss, return_embed = return_embed,
            return_hiddens = return_hiddens, return_kv_cache = return_kv_cache,
            return_times = return_times, return_breakdown = return_breakdown,
            return_intermediates = return_intermediates, inter_spans = inter_spans,
            pad_text_intermediates = pad_text_intermediates,
            separate_intermediates = separate_intermediates,
            is_single_tensor = True,
            stop_at_layer = stop_at_layer, _only_last_logit = _only_last_logit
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
        return_intermediates = False,
        split_intermediates = True,
        pad_text_intermediates = False,
        separate_intermediates = False,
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

        mod = self.get_modality_info_by_slot(modality_id)

        # maybe modality encode

        if encode_modality and exists(mod.encoder):
            def encode_batch():
                with torch.no_grad(), temp_eval(mod.encoder):
                    return self._apply_batched_enc_dec(mod.encoder, modalities).detach()
            modalities = replay_or_run(dual_timestep_ctx, 'encoded', encode_batch)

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

        if is_per_token_times:
            per_tok_flat = times.reshape(batch, num_raw_tokens)
            t_scale_in = per_tok_flat.reshape(batch, 1, *axial_shape) if mod.channel_first_latent else per_tok_flat.reshape(batch, *axial_shape, 1)
            base_t = per_tok_flat.mean(dim = -1)
        else:
            per_tok_flat = None
            base_t = times
            t_scale_in = append_dims(times, tokens.ndim - 1)

        if return_loss and exists(dual_ctx):
            if requires_velocity_consistency and dual_ctx.is_student:
                dual_ctx.time_max_scale = 1. - velocity_consistency_delta_time
            nm = noise_modality(
                tokens, base_t, t_scale_in, num_raw_tokens,
                modality_id, mod, dual_ctx, channel_first = mod.channel_first_latent, batched = True,
                per_token_times = per_tok_flat if dual_ctx.preserve_times else None
            )
            noise, flow, noised_tokens, padded_times = nm.noise, nm.flow, nm.noised, nm.t_scale
            if not (is_per_token_times and dual_ctx.preserve_times):
                times = nm.times
            if exists(nm.dual):
                token_times_flat = nm.dual.times.reshape(batch, num_raw_tokens)
                if exists(nm.dual.masked):
                    masked_align_flat = nm.dual.masked.reshape(batch, num_raw_tokens)
        else:
            token_times_flat, padded_times = per_tok_flat, t_scale_in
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
        axial_dims = noised_tokens.shape[1:-1]

        if mod.add_pos_emb:
            assert exists(mod.num_dim), f'modality_num_dim must be set for modality {modality_type} if further injecting axial positional embedding'
            assert len(axial_dims) == mod.num_dim, f'received modalities of ndim {len(axial_dims)} but expected {mod.num_dim}'

        noised_tokens = noised_tokens.reshape(batch, math.prod(axial_dims), self.dim)

        # maybe add axial pos emb

        if mod.add_pos_emb and len(axial_dims) > 0:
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

        need_hiddens = return_hiddens or (exists(stop_at_layer) and not return_intermediates)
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
            return_intermediates = return_intermediates,
            stop_at_layer = stop_at_layer,
            expert_ids = mod_expert_route
        )

        embed, hiddens, _, intermediates = unpack_transformer_out(transformer_out, need_hiddens, False, return_intermediates)

        if return_intermediates:
            modality_spans = (
                [[(self.continuous_id_to_key[modality_id], 0, noised_tokens.shape[1])] for _ in range(batch)]
                if split_intermediates else None
            )
            intermediates = intermediates.segment(
                modality_spans,
                separate = separate_intermediates,
                is_single_tensor = True
            )

        if exists(stop_at_layer):
            return pack_optional(
                self.zero,
                (need_hiddens, hiddens),
                (return_intermediates, intermediates)
            )

        embed = embed.reshape(batch, *axial_dims, embed.shape[-1])

        model_output = mod.model_to_latent(embed)

        pred_flow = clean_to_flow(model_output, noised_latent, padded_times, self.eps) if self.model_output_clean else model_output

        if not return_loss:
            return pack_optional(
                pred_flow,
                (return_hiddens, hiddens),
                (return_times, times),
                (return_intermediates, intermediates)
            )

        # flow loss

        flow_loss = safe_mse_loss(pred_flow, flow)

        # maybe velocity consistency loss

        velocity_loss = self.zero

        if requires_velocity_consistency:

            with torch.no_grad(), temp_eval(velocity_consistency_ema_model):
                if exists(token_times_flat):
                    delta_times = (token_times_flat + velocity_consistency_delta_time).clamp(max = 1.)
                    padded_delta_times = (padded_times + velocity_consistency_delta_time).clamp(max = 1.)
                else:
                    delta_times = (times + velocity_consistency_delta_time).clamp(max = 1.)
                    padded_delta_times = append_dims(delta_times, tokens.ndim - 1)
                noised_with_delta = (padded_delta_times * tokens + (1. - padded_delta_times) * noise).to(tokens.dtype)

                flow_with_delta_time = velocity_consistency_ema_model.forward_modality(
                    modalities = noised_with_delta,
                    modality_type = modality_type,
                    times = delta_times,
                    encode_modality = False, # modality already encoded
                    return_loss = False
                )

            velocity_loss = safe_mse_loss(pred_flow, flow_with_delta_time)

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

            recon_loss = safe_mse_loss(recon, recon_target)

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
            (return_times, times),
            (return_intermediates, intermediates)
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
        mod = self.get_modality_info_by_slot(modality_id)
        guide_fn, _ = prepare_velocity_guide_fn(velocity_guide_fn)

        modality_shape = default(fixed_modality_shape, mod.default_shape)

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
            assert exists(modality_shape), '`fixed_modality_shape` or `modality_default_shape` must be set when not inpainting'
            target_dtype = self.zero.dtype

        batch_indices = tuple(range(batch_size))
        noise = sample_modality_noise(mod.noise_dist, (batch_size, *modality_shape, mod.dim_latent), device, dtype = target_dtype)

        if mod.channel_first_latent:
            noise = noise.movedim(-1, 1)

        init_state = torch.where(lat_mask, known, noise) if inpaint else noise

        # precompute axial pos emb and expert route outside the ode loop
        proj_axial = self._projected_modality_shape(init_state[0], mod)
        cached_pos_emb = mod.pos_emb_mlp(tensor(proj_axial, device = device), flatten = True) if (mod.add_pos_emb and exists(mod.pos_emb_mlp) and len(proj_axial) > 0) else None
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
        return_breakdown = False,
        return_intermediates = False,
        split_intermediates = True,
        pad_text_intermediates = False,
        separate_intermediates = False,
        stop_at_layer: int | None = None,
        dual_timestep_ctx: DualTimestepContext | None = None
    ) -> (
        Scalar |
        Float['b n _'] |
        tuple[Any, ...]
    ):
        device = self.device
        dmod = self.get_discrete_modality_info(modality_type)

        if encode_modality and exists(dmod.encoder):
            with torch.no_grad(), temp_eval(dmod.encoder):
                tokens = self._apply_batched_enc_dec(dmod.encoder, modalities.to(device)).detach()
            tokens = validate_discrete_tokens(tokens, dmod, has_batch_dim = True, ignore_index = self.ignore_index)
            has_pad = bool((tokens == self.ignore_index).any().item())
        else:
            # validate and check padding on cpu before transfer when input starts on cpu
            validated = validate_discrete_tokens(modalities, dmod, has_batch_dim = True, ignore_index = self.ignore_index)
            has_pad = bool((validated == self.ignore_index).any().item())
            tokens = validated.to(device)

        batch, slen = tokens.shape[0], tokens.shape[1] if tokens.ndim == 2 else math.prod(tokens.shape[1:])
        raw_seq = tokens.reshape(batch, slen).long()
        is_valid = raw_seq != self.ignore_index
        seq = torch.where(is_valid, raw_seq + dmod.token_offset, self.ignore_index)
        labels, plen = None, 0
        last_valid = torch.where(is_valid, torch.arange(slen, device = device), -1).amax(dim = -1) if has_pad else None

        if return_loss:
            shape_str = join([*map(str, tokens.shape[1:])], ',') if needs_discrete_meta(dmod, tokens[0]) else None
            prefix_1d, _ = get_cached_discrete_frame(self, dmod, shape_str)
            prefix = prefix_1d.to(device).unsqueeze(0).expand(batch, -1)
            plen = prefix.shape[1]
            if not has_pad:
                eod = torch.full((batch, 1), dmod.eod_id, device = device, dtype = torch.long)
                full_seq = cat((prefix, seq, eod), dim = -1)
            else:
                # place [eod] immediately after each row's last valid token so padding never predicts [eod]
                full_seq = torch.full((batch, plen + slen + 1), self.ignore_index, device = device, dtype = torch.long)
                full_seq[:, :plen] = prefix
                full_seq[:, plen : plen + slen] = seq
                full_seq.scatter_(1, (plen + last_valid + 1).unsqueeze(-1), dmod.eod_id)
            seq, labels = full_seq[:, :-1], full_seq[:, 1:]
            record_all_token_align(dual_timestep_ctx, seq != self.ignore_index)

        inter_spans = None
        if return_intermediates and split_intermediates:
            ends = [lv + 1 for lv in last_valid.detach().cpu().tolist()] if exists(last_valid) else [slen] * batch
            inter_spans = [[(dmod.key, plen, min(seq.shape[1], plen + end))] for end in ends]

        disc_is_causal = True if return_loss else (self_attn_rule(self._effective_attn_rules_cpu(), self.attn_mod_key_to_id[dmod.key]) == ATTN_CAUSAL)
        return self._forward_ar_tokens(
            seq, labels,
            cache = cache, causal = disc_is_causal,
            key_mask = (seq != self.ignore_index) if has_pad else None,
            expert_ids = self._token_expert_ids(seq),
            loss_weight = dmod.loss_weight,
            return_loss = return_loss, return_embed = return_embed,
            return_hiddens = return_hiddens, return_kv_cache = return_kv_cache,
            return_times = return_times, return_breakdown = return_breakdown,
            return_intermediates = return_intermediates, inter_spans = inter_spans,
            pad_text_intermediates = pad_text_intermediates,
            separate_intermediates = separate_intermediates,
            is_single_tensor = True,
            stop_at_layer = stop_at_layer
        )

    def _build_batch_modality_spans(
        self,
        batch: int,
        clean_seq_len: int,
        user_spans,
        modality_positions_per_sample,
        item_origins,
        chunk_plan: ChunkBatchPlan | None,
        token_locs_all,
        noisy_blocks_per_sample
    ) -> tuple[list[list[tuple[ModalityKey, int, int]]], list[list[NoisySpan]] | None]:
        clean_spans_per_sample: list[list[tuple[ModalityKey, int, int]]] = []
        noisy_spans_per_sample: list[list[NoisySpan]] | None = [] if exists(noisy_blocks_per_sample) else None

        for batch_index in range(batch):
            chunk_ids = chunk_plan.c_user_chunk_ids[batch_index] if exists(chunk_plan) else None
            chunk_metas = chunk_plan.chunk_metas[batch_index] if exists(chunk_plan) else None
            sample_origins = item_origins[batch_index] if exists(item_origins) else None
            sample_modality_positions = modality_positions_per_sample[batch_index] if exists(modality_positions_per_sample) else ()
            modality_cursor = 0
            ordered_entries: list[tuple[int, ModalityKey, int, int, int | None]] = []

            for item_index, (span_kind, _, item_start, scatter_offset, item_end, payload_len) in enumerate(user_spans[batch_index]):
                if exists(chunk_ids):
                    meta = chunk_metas[chunk_ids[item_index]]
                    if meta.kind in ('sos', 'eos', 'forced', 'learned'):
                        continue
                    if span_kind == 'text' and (meta.kind == 'continuous' or (meta.kind == 'discrete' and exists(sample_origins) and sample_origins[item_index][0] == 'text')):
                        continue

                order_key = chunk_ids[item_index] if exists(chunk_ids) else item_index
                clean_offset = None

                if span_kind == 'modality':
                    external_key = sample_origins[item_index][1] if exists(sample_origins) else self.continuous_id_to_key[sample_modality_positions[modality_cursor][0]]
                    modality_cursor += 1
                    clean_offset = scatter_offset
                    if payload_len == 0:
                        span_start = span_end = None
                    else:
                        span_start = min(scatter_offset, clean_seq_len)
                        span_end = min(scatter_offset + payload_len, clean_seq_len)
                elif exists(sample_origins):
                    _, external_key, prefix_len, suffix_len = sample_origins[item_index]
                    span_start = min(item_start + prefix_len, clean_seq_len)
                    span_end = min(max(span_start, item_end - suffix_len), clean_seq_len)
                else:
                    external_key = 'text'
                    span_start = min(item_start, clean_seq_len)
                    span_end = min(item_end, clean_seq_len)

                ordered_entries.append((order_key, external_key, span_start, span_end, clean_offset))

            if exists(token_locs_all):
                for chunk_id, span_start, span_end, token_key in token_locs_all[batch_index]:
                    ordered_entries.append((chunk_id, token_key, span_start, span_end, None))
                ordered_entries.sort(key = lambda entry: entry[0])

            clean_spans_per_sample.append([(key, span_start, span_end) for _, key, span_start, span_end, _ in ordered_entries])

            if exists(noisy_spans_per_sample):
                noisy_by_clean_offset: dict[int, list[tuple[int, int]]] = {}
                for clean_offset, noisy_offset, noisy_length, _ in noisy_blocks_per_sample[batch_index]:
                    noisy_start = clean_seq_len + noisy_offset
                    noisy_by_clean_offset.setdefault(clean_offset, []).append((noisy_start, noisy_start + noisy_length))

                sample_noisy: list[NoisySpan] = []
                for _, _, _, _, clean_offset in ordered_entries:
                    matches = noisy_by_clean_offset.get(clean_offset) if exists(clean_offset) else None
                    if not matches:
                        sample_noisy.append(None)
                    elif len(matches) == 1:
                        sample_noisy.append(matches[0])
                    else:
                        sample_noisy.append(matches)
                noisy_spans_per_sample.append(sample_noisy)

        return clean_spans_per_sample, noisy_spans_per_sample

    def _segment_intermediates(
        self,
        intermediates: LayerIntermediates,
        batch: int,
        clean_seq_len: int,
        noisy_len: int,
        *,
        raw_cache,
        is_mod_decode,
        has_any_c: bool,
        use_compiled: bool,
        use_block_causal: bool,
        has_noisy_stream: bool,
        split_intermediates: bool,
        pad_text_intermediates: bool,
        separate_intermediates: bool,
        strip_sos_eos: bool,
        plan,
        naive_item_spans,
        naive_mod_pos,
        noisy_blocks,
        item_origins,
        chunk_plan: ChunkBatchPlan | None,
        token_locs_all
    ):
        if exists(raw_cache):
            decode_spans = None
            if split_intermediates:
                decode_seq_len = intermediates.shape[1] if exists(intermediates.shape) else 0
                if is_mod_decode:
                    raw_modality_positions = (plan.modality_positions if (has_any_c and use_compiled) else naive_mod_pos) or [() for _ in range(batch)]
                    decode_spans = [
                        [(self.continuous_id_to_key[positions[-1][0] if positions else 0], 0, decode_seq_len)]
                        for positions in raw_modality_positions
                    ]
                else:
                    decode_spans = [[('text', 0, decode_seq_len)] for _ in range(batch)]

            return intermediates.segment(
                decode_spans,
                pad_text = pad_text_intermediates,
                separate = separate_intermediates
            )

        clean_spans = noisy_spans = None
        if split_intermediates:
            if not has_any_c:
                user_spans = [[] for _ in range(batch)]
                modality_positions = [[] for _ in range(batch)]
                noisy_modality_blocks = None
            elif use_compiled:
                user_spans = plan.sample_item_spans
                modality_positions = plan.modality_positions
                noisy_modality_blocks = plan.bc_noisy_blocks if has_noisy_stream else None
            else:
                user_spans = [spans[1:-1] for spans in naive_item_spans] if strip_sos_eos else naive_item_spans
                modality_positions = naive_mod_pos
                noisy_modality_blocks = noisy_blocks if has_noisy_stream else None

            clean_spans, noisy_spans = self._build_batch_modality_spans(
                batch, clean_seq_len, user_spans, modality_positions, item_origins, chunk_plan, token_locs_all, noisy_modality_blocks
            )

        return intermediates.segment(
            clean_spans,
            noisy_spans,
            clean_seq_len = clean_seq_len,
            noisy_len = noisy_len if has_noisy_stream else 0,
            block_causal = use_block_causal,
            pad_text = pad_text_intermediates,
            separate = separate_intermediates
        )

    def _build_naive_expert_route(
        self,
        batch: int,
        seq_len: int,
        noisy_len: int,
        naive_mod_pos: list[list[tuple[int, int, int]]] | None,
        noisy_blocks: list[list[tuple[int, int, int, int]]] | None,
        clean_text_ids: Tensor | None,
        clean_is_any_modality: Tensor | None,
        device: torch.device
    ) -> ExpertRoute | None:
        if self.num_experts <= 1:
            return None
        total_len = seq_len + noisy_len
        if batch == 0 or total_len == 0:
            return None

        cont_map = self._cont_id_to_expert_tuple
        exp_cpu = torch.zeros((batch, total_len), dtype = torch.int64)
        if exists(naive_mod_pos):
            for b, mod_pos in enumerate(naive_mod_pos):
                for mtype, off, ln in mod_pos:
                    eid = cont_map[mtype]
                    if eid != 0 and ln > 0:
                        s, e = off, min(off + ln, seq_len)
                        if e > s:
                            exp_cpu[b, s:e] = eid
            if noisy_len > 0 and exists(noisy_blocks):
                for b, blocks in enumerate(noisy_blocks):
                    mod_pos = naive_mod_pos[b]
                    for _, z_off, ln, m_i in blocks:
                        if ln <= 0:
                            continue
                        eid = cont_map[mod_pos[m_i][0]]
                        if eid != 0:
                            exp_cpu[b, seq_len + z_off : seq_len + z_off + ln] = eid

        if not self._has_discrete_experts or not exists(clean_text_ids) or seq_len == 0:
            return build_expert_route(None, self.num_experts, ids_cpu = exp_cpu, device = device)

        exp_dev = exp_cpu.to(device)
        disc_exp = self._token_id_to_expert[clean_text_ids.clamp(0, self._token_id_to_expert.shape[0] - 1)]
        is_disc = (disc_exp > 0) & (~clean_is_any_modality if exists(clean_is_any_modality) else True)
        exp_dev[:, :seq_len] = torch.where(is_disc, disc_exp, exp_dev[:, :seq_len])
        return build_expert_route(exp_dev, self.num_experts)

    def _append_noisy_rotary(self, base_rotary: Tensor, noisy_blocks, noisy_len: int) -> Tensor:
        noisy_rot = torch.zeros((base_rotary.shape[0], noisy_len), device = base_rotary.device, dtype = torch.long)
        clean_len = base_rotary.shape[1]
        for b, blocks in enumerate(noisy_blocks):
            for clean_off, z_off, ln, _ in blocks:
                rot = base_rotary[b, clean_off] if clean_off < clean_len else (base_rotary[b, clean_off - 1] + 1 if clean_off > 0 else 0)
                noisy_rot[b, z_off : z_off + ln] = rot
        return cat((base_rotary, noisy_rot), dim = 1)

    @typecheck
    def forward(
        self,
        modalities: (
            list[Any] |
            BatchedModalitySample |
            ModalityBatch |
            ModalitySample |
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
        return_intermediates = False,
        split_intermediates = True,
        pad_text_intermediates = False,
        separate_intermediates = False,
        prob_uncond: float | None = None,
        block_causal: bool | None = None,
        block_causal_keep_last_clean: bool | None = None,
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
                return_intermediates = return_intermediates,
                split_intermediates = split_intermediates,
                pad_text_intermediates = pad_text_intermediates,
                separate_intermediates = separate_intermediates,
                stop_at_layer = stop_at_layer
            )

            assert tensor_kind != 'learned', f'learned token block {modality_type!r} cannot be passed as a bare tensor; pass it in a sample list or via `forward_learned_tokens`'

            if tensor_kind == 'discrete':
                return self.forward_discrete(
                    modalities, modality_type = modality_type,
                    dual_timestep_ctx = dual_timestep_ctx, return_breakdown = return_breakdown, **shared_kwargs
                )

            if tensor_kind == 'text':
                return self.forward_text(
                    modalities, dual_timestep_ctx = dual_timestep_ctx, return_breakdown = return_breakdown, **shared_kwargs
                )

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
                return_intermediates = return_intermediates,
                split_intermediates = split_intermediates,
                pad_text_intermediates = pad_text_intermediates,
                separate_intermediates = separate_intermediates,
                stop_at_layer = stop_at_layer,
                dual_timestep_ctx = dual_timestep_ctx
            )

        # reject a single unbatched ModalitySample loudly and unwrap ModalityBatch / list[ModalitySample]

        if isinstance(modalities, ModalitySample):
            raise AssertionError(
                'Transfusion.forward expects a batch (`list[ModalitySample]` or `ModalityBatch`), '
                'received a single unbatched ModalitySample; wrap it as `[sample]` for batch size 1'
            )

        if isinstance(modalities, ModalityBatch):
            modalities = [list(sample) for sample in modalities.unbind()]

        # auto-encode raw payloads (files, strings, PIL, dicts) when codecs are attached on the model

        if isinstance(modalities, list):
            if self._codecs and not already_lowered:
                modalities = encode_raw_batch_for_forward(self, modalities)
            modalities = _normalize_batched_modalities(
                self, modalities,
                check_sampled_framing = return_loss and not already_lowered
            )

        # maybe prepare chunk-level attention plan & partition interspersed CLS tokens

        raw_modalities_for_ema = modalities
        raw_cache, tokens_seen = unpack_kv_cache(cache)
        if exists(raw_cache):
            assert not exists(attn_rules) and not exists(chunk_attn_mask) and not return_learned_tokens, (
                'passing `attn_rules`, `chunk_attn_mask`, or `return_learned_tokens` with a raw KV `cache` is not supported; '
                'use `prefill()` / `extend_prefill()` / `forward_learned_tokens(..., prefilled=...)`'
            )
        chunk_plan: ChunkBatchPlan | None = None

        use_chunk_attn = (
            isinstance(modalities, list) and
            not already_lowered and
            not exists(raw_cache) and
            (
                self.has_non_default_attn_rules or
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
                normalize_item_spec_fn = normalize_item_spec,
                pre_framed = return_embed
            )

        # lower unified modality keys: remap external continuous keys -> internal slots 0..C-1
        # and encode / frame discrete modalities into shifted token spans

        item_origins = None
        if isinstance(modalities, list) and not already_lowered and (not use_chunk_attn or chunk_plan.has_any_c):
            track_origins = return_intermediates and split_intermediates and not exists(raw_cache)
            lowered_res = lower_modalities(
                self,
                modalities,
                run_encoders = should_run_encoders,
                frame = not return_embed,
                return_origins = track_origins
            )
            modalities, item_origins = lowered_res if track_origins else (lowered_res, None)

        batch = len(modalities)
        device = self.device
        prob_uncond = default(prob_uncond, self.prob_uncond)
        need_axial_pos_emb = any(self.add_pos_emb)
        has_any_c = (not use_chunk_attn) or chunk_plan.has_any_c
        use_compiled = self.modality_processing != 'naive' and isinstance(modalities, list) and has_any_c
        use_block_causal = default(block_causal, self.block_causal) and return_loss
        keep_last_clean = default(block_causal_keep_last_clean, self.block_causal_keep_last_clean)
        omitted_clean_coords = (
            resolve_omitted_last_clean_coords(modalities, chunk_plan = chunk_plan)
            if (use_block_causal and not keep_last_clean and has_any_c and isinstance(modalities, list))
            else None
        )

        if return_loss and not return_only_pred_flows and eff_xm_candidates > 1:
            assert use_block_causal, XM_BLOCK_CAUSAL_ERR

        xm_k = eff_xm_candidates if (use_block_causal and not return_only_pred_flows) else 1
        replay_ctx = dual_timestep_ctx
        if need_velocity_matching:
            if exists(replay_ctx):
                if replay_ctx.is_student:
                    replay_ctx.time_max_scale = 1. - velocity_consistency_delta_time
            else:
                replay_ctx = DualTimestepContext(preserve_times = True, record_align = False)

        prep = plan = None
        slot_time_cond = None
        attn_mask = block_mask = attn_plan = None
        noisy_len = 0
        seq_len = 0
        bc_row_end = bc_block_id = None
        clean_is_any_modality = None
        naive_item_spans = naive_total_lens = naive_mod_pos = None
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
                dual_ctx = replay_ctx,
                xm_candidates = xm_k,
                update_normalizers = should_run_encoders and self.training and return_loss and not return_only_pred_flows,
                omitted_clean_coords = omitted_clean_coords
            )

            plan = prep.plan
            tokens = prep.tokens
            times = prep.times
            times_cond = prep.times_cond
            slot_time_cond = prep.slot_time_cond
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
                    omitted_batches = {b for b, _ in omitted_clean_coords} if exists(omitted_clean_coords) else set()
                    for i, modality in enumerate(modalities):
                        tail_token = self.ignore_index if i in omitted_batches else self.eos_id
                        modalities[i] = [
                            tensor_([self.sos_id]),
                            *modality,
                            tensor_([tail_token])
                        ]

            # classifier free guidance

            if isinstance(modalities, list):
                rand_mask = resolve_text_drop(replay_ctx, self.training, prob_uncond, (len(modalities),), device)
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

            times = align_times_shape(times.to(device), batch, max_m_naive)

            # if needs velocity matching, make sure times are in the range of 0 - (1. - <velocity consistency delta time>)

            if need_velocity_matching:
                times = times * (1. - velocity_consistency_delta_time)

            clean_coords = withheld_mod_coords if (using_default_times and withheld_mod_coords) else None
            times = apply_clean_context_times(times, clean_coords)

            context_times = sample_context_times(
                batch, times.shape[-1], self.block_causal_context_noise,
                withheld_mod_coords, device, self.training,
                clean_prob = self.block_causal_context_clean_prob,
                dual_ctx = replay_ctx
            ) if use_block_causal else None

            # process list of text and modalities interspersed with one another

            modalities = tree_map_tensor_to_device(modalities, device)

            # for all modalities, batch process same shaped modalities of the same type

            if should_run_encoders:
                for mod in self.get_all_modality_info():
                    if exists(mod.encoder):
                        def encode_mod(m = mod):
                            encoded_items, req_b = [], self.modality_encoder_decoder_requires_batch_dim
                            def encode_rec(x):
                                y = m.encoder(x)
                                encoded_items.extend(y.unbind(0) if req_b else (y,))
                                return y
                            with torch.no_grad(), temp_eval(m.encoder):
                                apply_fn_modality_type(encode_rec, modalities, modality_type = m.modality_type, requires_batch_dim = req_b)
                            return encoded_items

                        enc_iter = iter(replay_or_run(replay_ctx, 'encoded', encode_mod))
                        modalities = apply_fn_modality_type(
                            lambda _: next(enc_iter), modalities,
                            modality_type = mod.modality_type, requires_batch_dim = False
                        )

                    if exists(mod.normalizer):
                        if self.training and return_loss and not return_only_pred_flows and not mod.normalizer.frozen:
                            valid_latents = [
                                p.tensor
                                for sample in modalities for item in sample
                                if (p := parse_modality_item(item)).kind == 'modality'
                                and same_modality_key(p.modality_type, mod.modality_type)
                                and not normalize_item_spec(p.loss_weight)[1]
                            ]
                            c_dim = 0 if mod.channel_first_latent else -1
                            mod.normalizer.update_many(valid_latents, c_dim, device = device)

                        norm_fn = partial(
                            apply_latent_normalizer,
                            mod.normalizer,
                            channel_first = mod.channel_first_latent,
                            batched = True,
                            update = False
                        )
                        modalities = apply_fn_modality_type(norm_fn, modalities, modality_type = mod.modality_type)

            # reference per-instance naive path

            naive = process_modality_batch_naive(
                modalities,
                times,
                self,
                need_axial_pos_emb = need_axial_pos_emb,
                return_loss = return_loss,
                return_embed = return_embed,
                block_causal = use_block_causal,
                context_times = context_times,
                dual_ctx = replay_ctx,
                xm_candidates = xm_k,
                omit_clean_coords = omitted_clean_coords
            )
            text, modality_tokens, modality_positions = naive.text, naive.modality_tokens, naive.modality_positions
            naive_mod_pos = modality_positions
            modality_pos_emb, flows, get_pred_flows, get_recon_losses = naive.modality_pos_emb, naive.flows, naive.get_pred_flows, naive.get_recon_losses
            pos_emb_max_axial_dims, total_tokens, loss_weights, excluded_spans = naive.pos_emb_max_axial_dims, naive.total_tokens, naive.loss_weights, naive.excluded
            flow_weights, noisy_tokens, noisy_pos_emb, noisy_blocks = naive.flow_weights, naive.noisy_tokens, naive.noisy_pos_emb, naive.noisy_blocks
            naive_item_spans, naive_total_lens, naive_dual_meta, to_flows = naive.sample_item_spans, naive.sample_total_lens, naive.naive_dual_meta, naive.to_flows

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

                if is_student_dual(dual_timestep_ctx) and dual_timestep_ctx.record_align:
                    clean_false = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)
                    record_dual_masks(
                        dual_timestep_ctx,
                        cat((clean_false, default(noisy_is_align, noisy_is_valid)), dim = 1),
                        cat((clean_false, noisy_is_masked), dim = 1) if exists(noisy_is_masked) else None
                    )

            record_all_token_align(
                dual_timestep_ctx,
                (clean_text_ids != self.ignore_index) | clean_is_any_modality,
                excluded_spans = excluded_spans,
                valid_noisy = noisy_is_valid if (use_block_causal and noisy_len > 0) else None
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
                    decode_expert_ids = self._token_expert_ids(clean_text_ids[:, -decode_length:])
            modality_positions = None

        elif decoding_text_or_modality == 'modality':
            # first modality decode with no cache - the transformer's own fallback mask is
            # hardcoded to `num_modalities = 1` and would be all zeros for any modality type
            # beyond 0

            is_any_modality_when_decoding = is_any_modality

        # derive rotary positions & cached attention mask

        token_locs_all = None
        expert_ids = None
        no_pos_queries = no_pos_queries_cpu = no_pos_keys = no_pos_keys_cpu = chunk_meta_for_no_pos = None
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
            no_pos_queries, no_pos_queries_cpu = stream.no_pos_queries, stream.no_pos_queries_cpu
            no_pos_keys, no_pos_keys_cpu = stream.no_pos_keys, stream.no_pos_keys_cpu

            if max_p_len > 0:
                pad_dual_masks(dual_timestep_ctx, max_p_len)
                if exists(slot_time_cond):
                    slot_time_cond = slot_time_cond.pad_right_zero(max_p_len)

            if chunk_plan.has_c_learned or stream.has_wide_p:
                next_tokens_seen = stream.max_c_rot_end + tokens_seen

            use_compiled_default_attn = (
                use_compiled and
                not self.has_non_default_attn_rules and
                not exists(attn_rules) and
                not exists(chunk_attn_mask) and
                max_p_len == 0 and
                not chunk_plan.has_c_learned and
                not exists(no_pos_queries) and
                not exists(no_pos_keys) and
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
                if (exists(no_pos_queries) or exists(no_pos_keys)) and exists(block_mask):
                    chunk_meta_for_no_pos = (stream.tok_chunk_id, stream.tok_role, stream.chunk_attn, 0)

            modality_positions = excluded_spans = None
        elif use_compiled:
            expert_ids = plan.get_expert_route(self, build_expert_route, clean_text_ids = clean_text_ids)
            rotary_emb = plan.get_rotary_emb(self.rotary_emb, tokens_seen)
            next_tokens_seen = plan.max_rotary_pos_plus_one + tokens_seen
            compiled_kw = self._compiled_attn_kwargs(plan, tokens, excluded_spans, prep.excluded_key)
            attn_plan, block_mask, attn_mask = compiled_kw.get('attn_plan'), compiled_kw.get('block_mask'), compiled_kw.get('attn_mask')
            if exists(attn_plan):
                modality_positions = excluded_spans = None
        else:
            expert_ids = self._build_naive_expert_route(
                batch, seq_len, noisy_len if use_block_causal else 0,
                naive_mod_pos, noisy_blocks, clean_text_ids, clean_is_any_modality, device
            )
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
        need_hiddens = return_hiddens or (exists(stop_at_layer) and not return_intermediates)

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
            return_intermediates = return_intermediates,
            stop_at_layer = stop_at_layer,
            expert_ids = expert_ids,
            slot_time_cond = None if exists(raw_cache) else slot_time_cond,
            no_pos_queries = no_pos_queries,
            no_pos_keys = no_pos_keys,
            _no_pos_queries_cpu = no_pos_queries_cpu,
            _no_pos_keys_cpu = no_pos_keys_cpu,
            _chunk_meta_for_no_pos = chunk_meta_for_no_pos
        )

        embed, hiddens, raw_kv, intermediates = unpack_transformer_out(transformer_out, need_hiddens, return_kv_cache, return_intermediates)

        has_noisy_stream = (plan.block_causal and plan.noisy_len > 0) if (has_any_c and use_compiled) else (use_block_causal and noisy_len > 0)

        if return_intermediates:
            intermediates = self._segment_intermediates(
                intermediates, batch, clean_seq_len, curr_noisy_len,
                raw_cache = raw_cache, is_mod_decode = is_any_modality_when_decoding,
                has_any_c = has_any_c, use_compiled = use_compiled,
                use_block_causal = use_block_causal, has_noisy_stream = has_noisy_stream,
                split_intermediates = split_intermediates,
                pad_text_intermediates = pad_text_intermediates,
                separate_intermediates = separate_intermediates,
                strip_sos_eos = return_loss or need_velocity_matching,
                plan = plan, naive_item_spans = naive_item_spans, naive_mod_pos = naive_mod_pos,
                noisy_blocks = noisy_blocks, item_origins = item_origins,
                chunk_plan = chunk_plan, token_locs_all = token_locs_all
            )

        if return_kv_cache and use_chunk_attn and max_p_len > 0:
            raw_kv = raw_kv[..., :clean_seq_len, :]

        kv_cache = (raw_kv, next_tokens_seen) if return_kv_cache else None

        if exists(stop_at_layer):
            return pack_optional(
                self.zero,
                (need_hiddens, hiddens),
                (return_intermediates, intermediates)
            )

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
                (return_learned_tokens, learned_token_embeds),
                (return_intermediates, intermediates)
            )

        # early return for text logits without loss

        if not return_loss:
            embed_out = embed[:, :clean_seq_len] if (use_chunk_attn and max_p_len > 0) else embed
            return pack_optional(
                self.to_text_logits(embed_out),
                (return_kv_cache, kv_cache),
                (return_hiddens, hiddens),
                (return_times, times),
                (return_learned_tokens, learned_token_embeds),
                (return_intermediates, intermediates)
            )

        # compute text and flow losses

        clean_embed = embed[:, :clean_seq_len] if (has_noisy_stream or max_p_len > 0) else embed
        noisy_embed = embed[:, clean_seq_len : clean_seq_len + curr_noisy_len] if has_noisy_stream else clean_embed

        safe_total = max(total_tokens, 1)

        if use_compiled:
            need_pred_flows = return_only_pred_flows or need_velocity_matching

            flow_losses, pred_flows, recon_losses, weight_specs = plan.flow_losses(
                noisy_embed,
                prep,
                self,
                need_pred_flows = need_pred_flows,
                has_recon_loss = self.has_recon_loss,
                compute_losses = not return_only_pred_flows,
                vc_ctx = replay_ctx if need_velocity_matching else None
            )

            if return_only_pred_flows:
                return pred_flows

            text_loss = plan.text_loss(clean_embed, prep, self)
            modality_loss_weights = plan.modality_loss_weights if self.has_recon_loss else None

            modality_weight_vectors = {
                m_id: flow_weight_vector([w for w, _ in specs], [t for _, t in specs], self.get_modality_info_by_slot(m_id).channel_first_latent)
                for m_id, specs in enumerate(weight_specs)
                if specs
            } if need_velocity_matching else {}
        else:
            # flow loss

            pred_flows = []
            recon_losses = []

            for modality_id in range(self.num_modalities):
                mod = self.get_modality_info_by_slot(modality_id)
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

            text_loss = text_loss / safe_total

            # calculate flow losses

            flow_losses = []

            modality_weight_vectors = {}

            modality_loss_weights = []

            for modality_id, (pred_flow, is_one_modality) in enumerate(zip(pred_flows, is_modalities.unbind(dim = 1))):
                mod = self.get_modality_info_by_slot(modality_id)

                is_one_modality = reduce(is_one_modality, 'b m n -> b n', 'any')
                modality_loss_weight = is_one_modality.sum() / safe_total

                modality_loss_weights.append(modality_loss_weight)

                # modality type not present in this batch - nothing to compute a flow loss on

                if not pred_flow:
                    continue

                modality_flows = flows[modality_id]

                if xm_k > 1:
                    flow_loss, win_pred_flows, win_recon_losses, win_cands = select_xm_naive_winners(
                        pred_flow, modality_flows, flow_weights[modality_id],
                        recon_losses[modality_id] if self.has_recon_loss else None,
                        xm_k = xm_k,
                        total_tokens = safe_total,
                        channel_first = mod.channel_first_latent
                    )
                    if need_velocity_matching and is_student_dual(replay_ctx) and exists(naive.vc_xm_record_idxs):
                        for g_idx, best_c in zip(naive.vc_xm_record_idxs.get(modality_id, ()), win_cands):
                            rec = replay_ctx.noise_records[g_idx]
                            if rec.per_token:
                                blk_len = rec.student_times.numel() // xm_k
                                win_t = rec.student_times[best_c * blk_len : (best_c + 1) * blk_len]
                            else:
                                win_t = rec.student_times[best_c : best_c + 1]
                            replay_ctx.override_vc(g_idx, rec.noise[best_c], win_t)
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

                flow_loss = (mse * modality_weight_vectors[modality_id]).sum() / safe_total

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

            self.sync_normalizers_to(velocity_consistency_ema_model)
            vc_ema_ctx = replay_ctx.for_velocity_ema(velocity_consistency_delta_time) if exists(replay_ctx) else None

            with torch.no_grad(), temp_eval(velocity_consistency_ema_model):
                ema_pred_flows = velocity_consistency_ema_model(
                    raw_modalities_for_ema if use_chunk_attn else velocity_modalities,
                    times = (times + velocity_consistency_delta_time).clamp(max = 1.),
                    return_only_pred_flows = True,
                    block_causal = use_block_causal,
                    block_causal_keep_last_clean = keep_last_clean,
                    xm_candidates = 1,
                    already_lowered = not use_chunk_attn,
                    attn_rules = attn_rules,
                    chunk_attn_mask = chunk_attn_mask,
                    dual_timestep_ctx = vc_ema_ctx
                )

            velocity_match_losses = []

            for modality_id, (ema_pred_flow, pred_flow) in enumerate(zip(ema_pred_flows, pred_flows)):

                if not pred_flow:
                    continue

                mod = self.get_modality_info_by_slot(modality_id)

                pack_pattern = 'd *' if mod.channel_first_latent else '* d'
                pred_flow, _ = pack(pred_flow, pack_pattern)
                ema_pred_flow, _ = pack(ema_pred_flow, pack_pattern)

                mse = (pred_flow - ema_pred_flow) ** 2

                velocity_match_loss = (mse * modality_weight_vectors[modality_id]).sum() / safe_total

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
            (return_learned_tokens, learned_token_embeds),
            (return_intermediates, intermediates)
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

    def forward(
        self,
        *args,
        **kwargs
    ):
        dual_ctx = DualTimestepContext(
            mask_ratio = self.dual_timestep_mask_ratio,
            dual_prob = self.dual_timestep_prob,
            active_modality_ids = self.active_modality_ids,
            mask_ratios = self.dual_timestep_mask_ratios,
            preserve_times = not self.use_dual_timestep
        )

        # student pass with dual-timestep per-token masking and optional asymmetric dropout

        clean_kwargs = {
            k: v for k, v in kwargs.items()
            if k not in (
                'return_loss', 'return_hiddens', 'return_times', 'stop_at_layer', 'dual_timestep_ctx',
                'return_breakdown', 'return_loss_breakdown', 'return_learned_tokens',
                'return_only_pred_flows', 'return_embed', 'return_kv_cache',
                'return_intermediates', 'split_intermediates', 'pad_text_intermediates',
                'separate_intermediates'
            )
        }

        student_kwargs = dict(
            return_loss = True,
            return_hiddens = True,
            dual_timestep_ctx = dual_ctx,
            **clean_kwargs
        )

        with (temp_dropout(self.student, self.student_dropout_rate) if self.use_asymmetric_dropout else nullcontext()):
            student_loss, student_hiddens = self.student(*args, **student_kwargs)

        if not self.has_ssl_loss:
            return student_loss, (student_loss, self.zero)

        align_mask = dual_ctx.select_align_mask(self.align_masked_only)

        if not exists(align_mask) or (not dual_ctx.noise_records and not dual_ctx.aligns_all_tokens):
            return student_loss, (student_loss, self.zero)

        # avoid host sync when default cosine loss safely handles an empty mask
        need_empty_check = (
            self.loss_fn is not default_rep_loss_fn
            or self.dual_timestep_prob < 1.0
            or self.align_masked_only
            or exists(self.active_modality_ids)
            or dual_ctx.has_withheld
        )
        if need_empty_check and not align_mask.any():
            return student_loss, (student_loss, self.zero)

        # extract student representation at layer l

        student_rep = student_hiddens[self.student_layer]

        # teacher pass on strictly cleaner uniform timestep (reusing exact student noise) - stops at teacher_layer

        self.student.sync_normalizers_to(self.teacher.ema_model)

        teacher_clean_kwargs = {
            k: v for k, v in clean_kwargs.items()
            if k != 'velocity_consistency_ema_model'
        }
        teacher_kwargs = dict(
            return_loss = True,
            return_hiddens = True,
            stop_at_layer = self.teacher_layer,
            dual_timestep_ctx = dual_ctx.switch_to_teacher(),
            **teacher_clean_kwargs
        )

        teacher_drop_ctx = temp_dropout(self.teacher.ema_model, self.teacher_dropout_rate, enable_if_positive = self.training) if self.use_asymmetric_dropout else nullcontext()
        with torch.no_grad(), temp_eval(self.teacher.ema_model), teacher_drop_ctx:
            _, *_, teacher_hiddens = self.teacher.ema_model(*args, **teacher_kwargs)
            teacher_rep = teacher_hiddens[-1]

        # predict teacher representation

        student_pred = self.student_predict_head(student_rep)

        if self.loss_fn is default_rep_loss_fn:
            cos_sim = F.cosine_similarity(student_pred, teacher_rep, dim = -1)
            mask_float = align_mask.to(cos_sim.dtype)
            self_flow_loss = ((1. - cos_sim) * mask_float).sum() / mask_float.sum().clamp_min(1.)
        else:
            self_flow_loss = self.loss_fn(student_pred[align_mask], teacher_rep[align_mask])

        # losses

        total_loss = student_loss + self_flow_loss * self.rep_loss_weight

        return total_loss, (student_loss, self_flow_loss)
