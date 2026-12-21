from __future__ import annotations

"""
Dual-Timestep Self-Flow scheduling, per-token noising, and mask helpers
(Chefer et al., Black Forest Labs & MIT, arXiv:2603.06507, Eq. 4-6).

In Transfusion's 0 -> 1 (noise -> data) convention:
  - sample t1, t2 ~ p(t) i.i.d.; student routes `mask_ratio` tokens to t2 and the rest to t1
    (preserving the exact marginal timestep distribution p(t) per token)
  - teacher observes uniform strictly cleaner time t_clean = max(t1, t2) with the exact same base noise
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, cat

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def append_dims(t: Tensor, ndims: int) -> Tensor:
    return t.reshape(*t.shape, *((1,) * ndims))

# data structures

class DualTokenMeta(NamedTuple):
    times: Tensor                 # (S,) 1D per-token times
    align: Tensor | None          # (S,) 1D bool mask of active Self-Flow tokens
    masked: Tensor | None         # (S,) 1D bool mask of corrupted tokens (t_student < t_teacher)

class NoisedModality(NamedTuple):
    noise: Tensor
    flow: Tensor
    noised: Tensor
    times: Tensor                 # (G,) scalar per-instance times (t_clean on teacher)
    t_scale: Tensor               # broadcastable to latent
    dual: DualTokenMeta | None = None

@dataclass
class DualTimestepContext:
    mask_ratio: float = 0.25
    dual_prob: float = 1.0
    active_modality_ids: frozenset[int] | None = None
    mask_ratios: dict[int, float] | None = None
    role: Literal['student', 'teacher'] = 'student'
    group_noises: list[Tensor] = field(default_factory = list)
    group_clean_times: list[Tensor] = field(default_factory = list)
    align_mask: Tensor | None = None
    masked_align_mask: Tensor | None = None
    text_drop_sample: Tensor | None = None
    _group_cursor: int = 0

    @property
    def is_student(self) -> bool:
        return self.role == 'student'

    @property
    def is_teacher(self) -> bool:
        return self.role == 'teacher'

    def is_active(self, modality_type: int) -> bool:
        return not exists(self.active_modality_ids) or (modality_type in self.active_modality_ids)

    def mask_ratio_for(self, modality_type: int) -> float:
        if exists(self.mask_ratios) and modality_type in self.mask_ratios:
            return self.mask_ratios[modality_type]
        return self.mask_ratio

    def switch_to_teacher(self) -> DualTimestepContext:
        self.role = 'teacher'
        self._group_cursor = 0
        return self

    def next_teacher_group(self) -> tuple[Tensor, Tensor]:
        idx = self._group_cursor
        self._group_cursor += 1
        return self.group_noises[idx], self.group_clean_times[idx]

    def reset_for_recompile(self):
        if self.is_student:
            self.group_noises.clear()
            self.group_clean_times.clear()
        else:
            self._group_cursor = 0

    def select_align_mask(self, align_masked_only: bool) -> Tensor | None:
        return self.masked_align_mask if align_masked_only else self.align_mask

# config & state facade helpers (keep DualTimestepContext internals private to this module)

def resolve_dual_timestep_config(
    resolve_id_fn: Callable,
    is_key_fn: Callable,
    modalities,
    dual_timestep_mask_ratio: float | dict
) -> tuple[float, dict[int, float] | None, frozenset[int] | None]:
    mask_ratios: dict[int, float] | None = None

    if isinstance(dual_timestep_mask_ratio, dict):
        assert len(dual_timestep_mask_ratio) > 0, '`dual_timestep_mask_ratio` dict must be non-empty'
        mask_ratios = {}
        for key, ratio in dual_timestep_mask_ratio.items():
            assert 0. < ratio <= 0.5, f'`dual_timestep_mask_ratio[{key!r}]` must be in (0, 0.5], got {ratio}'
            mask_ratios[resolve_id_fn(key)] = float(ratio)
        default_mask_ratio = 0.25
    else:
        assert 0. < dual_timestep_mask_ratio <= 0.5, '`dual_timestep_mask_ratio` must be in (0, 0.5]'
        default_mask_ratio = float(dual_timestep_mask_ratio)

    if exists(modalities) and modalities is not True and modalities != 'all':
        mod_keys = (modalities,) if is_key_fn(modalities) else tuple(modalities)
        assert len(mod_keys) > 0, '`modalities` must be non-empty when specified'
        active_ids: frozenset[int] | None = frozenset(resolve_id_fn(k) for k in mod_keys)
    elif exists(mask_ratios):
        active_ids = frozenset(mask_ratios.keys())
    else:
        active_ids = None

    return default_mask_ratio, mask_ratios, active_ids

def is_student_dual(dual_ctx: DualTimestepContext | None) -> bool:
    return exists(dual_ctx) and dual_ctx.is_student

def resolve_text_drop(
    dual_ctx: DualTimestepContext | None,
    training: bool,
    prob_uncond: float,
    shape: tuple[int, ...],
    device: torch.device
) -> Tensor | None:
    if exists(dual_ctx) and dual_ctx.is_teacher:
        return dual_ctx.text_drop_sample

    if not training or prob_uncond <= 0.:
        return None

    drop = torch.rand(shape, device = device) < prob_uncond
    if exists(dual_ctx):
        dual_ctx.text_drop_sample = drop
    return drop

def record_dual_masks(
    dual_ctx: DualTimestepContext | None,
    align_mask: Tensor | None,
    masked_align_mask: Tensor | None
):
    if exists(dual_ctx) and dual_ctx.is_student:
        dual_ctx.align_mask = align_mask
        dual_ctx.masked_align_mask = masked_align_mask

def pad_dual_masks(dual_ctx: DualTimestepContext | None, pad_right: int):
    if not exists(dual_ctx) or not dual_ctx.is_student or pad_right <= 0:
        return
    if exists(dual_ctx.align_mask):
        dual_ctx.align_mask = F.pad(dual_ctx.align_mask, (0, pad_right), value = False)
    if exists(dual_ctx.masked_align_mask):
        dual_ctx.masked_align_mask = F.pad(dual_ctx.masked_align_mask, (0, pad_right), value = False)

# per-token dual-timestep scheduling & noising

def _expand_per_record(vec: Tensor, lengths: int | tuple[int, ...] | list[int], repeat_idx: Tensor | None = None) -> Tensor:
    if isinstance(lengths, int):
        return vec.unsqueeze(-1).expand(vec.shape[0], lengths).reshape(-1)
    if exists(repeat_idx):
        return vec.index_select(0, repeat_idx)
    return cat([vec[i].expand(ln) for i, ln in enumerate(lengths)], dim = 0)

def _reshape_token_scale(tok_t: Tensor, latent: Tensor, *, channel_first: bool, batched: bool, flat_packed: bool = False) -> Tensor:
    if flat_packed:
        return tok_t.reshape(1, -1) if channel_first else tok_t.reshape(-1, 1)
    if batched:
        axial = latent.shape[2:] if channel_first else latent.shape[1:-1]
        return tok_t.reshape(latent.shape[0], 1, *axial) if channel_first else tok_t.reshape(latent.shape[0], *axial, 1)
    axial = latent.shape[1:] if channel_first else latent.shape[:-1]
    return tok_t.reshape(1, *axial) if channel_first else tok_t.reshape(*axial, 1)

def _broadcast_times_scale(
    times_vec: Tensor,
    tok_t: Tensor,
    latent: Tensor,
    *,
    channel_first: bool,
    batched: bool,
    flat_packed: bool
) -> Tensor:
    if flat_packed:
        return _reshape_token_scale(tok_t, latent, channel_first = channel_first, batched = False, flat_packed = True)
    if batched:
        return append_dims(times_vec, latent.ndim - 1)
    return times_vec[0]

def sample_dual_token_times(
    t1: Tensor,
    lengths: int | tuple[int, ...] | list[int],
    sample_times_fn: Callable[[tuple[int, ...], torch.device], Tensor],
    mask_ratio: float,
    dual_prob: float,
    *,
    per_token: bool = True,
    device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Self-Flow Dual-Timestep Scheduling (Eq. 4-5 in 0 -> 1 noise-to-data convention):
    samples t2 ~ p(t), routes `mask_ratio` tokens to t2 and the rest to t1 (exact marginal p(t)),
    and assigns teacher the strictly cleaner uniform timestep t_clean = max(t1, t2).
    """

    g = t1.shape[0]
    t2 = sample_times_fn((g,), device).to(dtype = t1.dtype)
    t_clean = torch.maximum(t1, t2)
    t_noisy = torch.minimum(t1, t2)

    use_dual = torch.ones(g, device = device, dtype = torch.bool) if dual_prob >= 1.0 else (torch.rand(g, device = device) < dual_prob)
    t_teacher = torch.where(use_dual, t_clean, t1)

    if not per_token:
        return torch.where(use_dual, t_noisy, t1), use_dual, t_teacher

    if isinstance(lengths, int):
        ln = lengths
        if ln <= 1:
            tok_t = torch.where(use_dual, t_noisy, t1).unsqueeze(-1)
            tok_m = use_dual.unsqueeze(-1)
        else:
            k = max(1, min(ln - 1, round(ln * mask_ratio)))
            mask = torch.rand((g, ln), device = device).argsort(dim = -1) < k
            t_dual = torch.where(mask, t2.unsqueeze(-1), t1.unsqueeze(-1))
            tok_t = torch.where(use_dual.unsqueeze(-1), t_dual, t1.unsqueeze(-1).expand(g, ln))
            tok_m = use_dual.unsqueeze(-1) & (tok_t < t_clean.unsqueeze(-1))
        return tok_t.reshape(-1), tok_m.reshape(-1), t_teacher

    t_parts, m_parts = [], []
    for i, ln in enumerate(lengths):
        if ln <= 1:
            ti = t_noisy[i] if use_dual[i] else t1[i]
            t_parts.append(ti.reshape(1))
            m_parts.append(use_dual[i : i + 1])
        elif use_dual[i]:
            k = max(1, min(ln - 1, round(ln * mask_ratio)))
            mask = torch.rand(ln, device = device).argsort() < k
            ti = torch.where(mask, t2[i], t1[i])
            t_parts.append(ti)
            m_parts.append(ti < t_clean[i])
        else:
            t_parts.append(t1[i].expand(ln))
            m_parts.append(torch.zeros(ln, device = device, dtype = torch.bool))

    return cat(t_parts, dim = 0), cat(m_parts, dim = 0), t_teacher

def noise_modality_dual(
    latent: Tensor,
    base_times: Tensor,
    t_scale: Tensor,
    lengths: int | tuple[int, ...] | list[int],
    modality_type: int,
    dual_ctx: DualTimestepContext | None,
    *,
    sample_times_fn: Callable[[tuple[int, ...], torch.device], Tensor],
    noise_flow_fn: Callable[..., tuple[Tensor, Tensor, Tensor]],
    per_token: bool,
    channel_first: bool,
    batched: bool,
    flat_packed: bool = False,
    repeat_idx: Tensor | None = None
) -> NoisedModality:
    """
    unified single-source-of-truth noising for standard flow matching and Dual-Timestep Self-Flow
    (used identically across compiled GroupPlan, naive processing, and forward_modality).
    """

    if not exists(dual_ctx):
        noise, flow, noised = noise_flow_fn(latent, t_scale)
        return NoisedModality(noise, flow, noised, base_times, t_scale, None)

    device = latent.device

    if dual_ctx.is_teacher:
        noise, t_clean = dual_ctx.next_teacher_group()
        tok_t = _expand_per_record(t_clean, lengths, repeat_idx)
        scale = _broadcast_times_scale(t_clean, tok_t, latent, channel_first = channel_first, batched = batched, flat_packed = flat_packed)
        noise, flow, noised = noise_flow_fn(latent, scale, noise = noise)
        return NoisedModality(noise, flow, noised, t_clean, scale, DualTokenMeta(tok_t, None, None))

    if not dual_ctx.is_active(modality_type):
        noise, flow, noised = noise_flow_fn(latent, t_scale)
        dual_ctx.group_noises.append(noise)
        dual_ctx.group_clean_times.append(base_times)
        tok_t = _expand_per_record(base_times, lengths, repeat_idx)
        zeros = torch.zeros(tok_t.shape[0], device = device, dtype = torch.bool)
        return NoisedModality(noise, flow, noised, base_times, t_scale, DualTokenMeta(tok_t, zeros, zeros))

    tok_t, tok_m, t_clean = sample_dual_token_times(
        base_times, lengths, sample_times_fn,
        dual_ctx.mask_ratio_for(modality_type), dual_ctx.dual_prob,
        per_token = per_token, device = device
    )

    if per_token:
        times_out = base_times
        scale = _reshape_token_scale(tok_t, latent, channel_first = channel_first, batched = batched, flat_packed = flat_packed)
        token_times, token_masked = tok_t, tok_m
    else:
        times_out = tok_t
        token_times = _expand_per_record(tok_t, lengths, repeat_idx)
        token_masked = _expand_per_record(tok_m.float(), lengths, repeat_idx).bool()
        scale = _broadcast_times_scale(tok_t, token_times, latent, channel_first = channel_first, batched = batched, flat_packed = flat_packed)

    noise, flow, noised = noise_flow_fn(latent, scale)
    dual_ctx.group_noises.append(noise)
    dual_ctx.group_clean_times.append(t_clean)
    token_align = torch.ones(token_times.shape[0], device = device, dtype = torch.bool)
    return NoisedModality(noise, flow, noised, times_out, scale, DualTokenMeta(token_times, token_align, token_masked))

def reconcile_projected_dual(nm: NoisedModality, packed_len: int, is_active: bool) -> DualTokenMeta | None:
    if not exists(nm.dual) or nm.dual.times.shape[0] == packed_len:
        return nm.dual

    proj_len_each = packed_len // nm.times.shape[0]
    device = nm.times.device
    tok_t = nm.times.unsqueeze(-1).expand(-1, proj_len_each).reshape(-1)
    tok_a = torch.full((packed_len,), is_active, device = device, dtype = torch.bool) if exists(nm.dual.align) else None
    tok_m = None if is_active else torch.zeros(packed_len, device = device, dtype = torch.bool)
    return DualTokenMeta(tok_t, tok_a, tok_m)

def scatter_naive_dual_meta(
    times_cond: Tensor,
    naive_item_spans: list[list[tuple]],
    naive_dual_meta: dict[tuple[int, int], DualTokenMeta],
    dual_ctx: DualTimestepContext | None
):
    batch, seq_len = times_cond.shape
    device = times_cond.device
    align_grid = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)
    masked_grid = torch.zeros((batch, seq_len), device = device, dtype = torch.bool)

    for b_idx, spans in enumerate(naive_item_spans):
        for kind, m_i, _, sc_off, _, ln in spans:
            meta = naive_dual_meta.get((b_idx, m_i)) if (kind == 'modality' and ln > 0 and sc_off < seq_len) else None
            if not exists(meta):
                continue
            end = min(sc_off + ln, seq_len)
            span_len = end - sc_off
            times_cond[b_idx, sc_off:end] = meta.times[:span_len]
            if exists(meta.align):
                align_grid[b_idx, sc_off:end] = meta.align[:span_len]
            tok_m = default(meta.masked, meta.align)
            if exists(tok_m):
                masked_grid[b_idx, sc_off:end] = tok_m[:span_len]

    record_dual_masks(dual_ctx, align_grid, masked_grid)
