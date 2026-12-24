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
from typing import Any, Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, tensor, cat

from einops import rearrange, repeat
from torch_einops_utils.shape import exists, default, divisible_by

# helpers

def append_dims(t: Tensor, ndims: int) -> Tensor:
    return t.reshape(*t.shape, *((1,) * ndims))

# data structures

class DualTokenMeta(NamedTuple):
    times: Tensor                 # (S,) 1D per-token times
    align: Tensor | None          # (S,) 1D bool mask of active Self-Flow tokens
    masked: Tensor | None         # (S,) 1D bool mask of corrupted tokens (t_student < t_teacher)

    def slice(self, end: int) -> DualTokenMeta:
        return DualTokenMeta(
            self.times[:end],
            self.align[:end] if exists(self.align) else None,
            self.masked[:end] if exists(self.masked) else None
        )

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
    cached_encoded: list[Any] = field(default_factory = list)
    _group_cursor: int = 0
    _enc_cursor: int = 0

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
        self._enc_cursor = 0
        return self

    def next_teacher_group(self) -> tuple[Tensor, Tensor]:
        idx = self._group_cursor
        self._group_cursor += 1
        return self.group_noises[idx], self.group_clean_times[idx]

    def store_encoded(self, encoded: Any):
        self.cached_encoded.append(encoded)

    def next_cached_encoded(self) -> Any:
        if self._enc_cursor >= len(self.cached_encoded):
            return None

        idx = self._enc_cursor
        self._enc_cursor += 1
        return self.cached_encoded[idx]

    def reset_for_recompile(self):
        if self.is_student:
            self.group_noises.clear()
            self.group_clean_times.clear()
            self.cached_encoded.clear()
        else:
            self._group_cursor = 0
            self._enc_cursor = 0

    def select_align_mask(self, align_masked_only: bool) -> Tensor | None:
        return self.masked_align_mask if align_masked_only else self.align_mask

# config & state facade helpers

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

def _expand_per_record(
    vec: Tensor,
    lengths: int | tuple[int, ...] | list[int],
    repeat_idx: Tensor | None = None
) -> Tensor:
    if isinstance(lengths, int):
        if lengths == 0:
            return vec.new_empty(0)
        return repeat(vec, 'n -> (n l)', l = lengths)

    if exists(repeat_idx):
        return vec.index_select(0, repeat_idx)

    if len(lengths) == 0:
        return vec.new_empty(0)

    first = lengths[0]
    if all(ln == first for ln in lengths):
        if first == 0:
            return vec.new_empty(0)
        return repeat(vec, 'n -> (n l)', l = first)

    parts = [vec[i].expand(ln) for i, ln in enumerate(lengths) if ln > 0]
    return cat(parts, dim = 0) if parts else vec.new_empty(0)

def _reshape_token_scale(
    tok_t: Tensor,
    latent: Tensor,
    *,
    channel_first: bool,
    batched: bool,
    flat_packed: bool = False
) -> Tensor:
    if flat_packed:
        return rearrange(tok_t, 't -> 1 t' if channel_first else 't -> t 1')

    if batched:
        axial = latent.shape[2:] if channel_first else latent.shape[1:-1]
        if channel_first:
            return tok_t.reshape(latent.shape[0], 1, *axial)
        return tok_t.reshape(latent.shape[0], *axial, 1)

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
        return _reshape_token_scale(
            tok_t, latent,
            channel_first = channel_first,
            batched = False,
            flat_packed = True
        )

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
    withheld_mask: Tensor | None = None,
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

    if dual_prob >= 1.0:
        use_dual = torch.ones(g, device = device, dtype = torch.bool)
    else:
        use_dual = torch.rand(g, device = device) < dual_prob

    if exists(withheld_mask):
        use_dual = use_dual & ~withheld_mask

    t_teacher = torch.where(use_dual, t_clean, t1)

    if not per_token:
        return torch.where(use_dual, t_noisy, t1), use_dual, t_teacher

    if not isinstance(lengths, int) and len(lengths) == 0:
        return t1.new_empty(0), torch.empty(0, device = device, dtype = torch.bool), t_teacher

    uniform_ln = lengths if isinstance(lengths, int) else (lengths[0] if all(ln == lengths[0] for ln in lengths) else None)

    if exists(uniform_ln):
        if uniform_ln == 0:
            return t1.new_empty(0), torch.empty(0, device = device, dtype = torch.bool), t_teacher

        if uniform_ln == 1:
            return torch.where(use_dual, t_noisy, t1), use_dual, t_teacher

        k = max(1, min(uniform_ln - 1, round(uniform_ln * mask_ratio)))
        mask = torch.rand((g, uniform_ln), device = device).argsort(dim = -1) < k

        t1_col, t2_col, use_col, clean_col = (t.unsqueeze(1) for t in (t1, t2, use_dual, t_clean))

        tok_t = torch.where(use_col, torch.where(mask, t2_col, t1_col), t1_col.expand(g, uniform_ln))
        tok_m = use_col & (tok_t < clean_col)

        return tok_t.reshape(-1), tok_m.reshape(-1), t_teacher

    total_len = sum(lengths)
    if total_len == 0:
        return t1.new_empty(0), torch.empty(0, device = device, dtype = torch.bool), t_teacher

    max_ln = max(lengths)

    # vectorized zero-sync path when padded grid is reasonably compact

    if g * max_ln <= 4 * total_len:
        rand = torch.rand((g, max_ln), device = device)
        lens_t = tensor(lengths, device = device, dtype = torch.long)
        col = torch.arange(max_ln, device = device)
        rand = rand.masked_fill(col.unsqueeze(0) >= lens_t.unsqueeze(1), 2.0)

        k_t = tensor(
            [max(1, min(ln - 1, round(ln * mask_ratio))) if ln > 1 else 0 for ln in lengths],
            device = device,
            dtype = torch.long
        ).unsqueeze(1)
        mask = rand.argsort(dim = -1) < k_t

        t1_col, t2_col, use_col, clean_col, noisy_col = (t.unsqueeze(1) for t in (t1, t2, use_dual, t_clean, t_noisy))
        is_single = (lens_t == 1).unsqueeze(1)

        tok_t_multi = torch.where(use_col, torch.where(mask, t2_col, t1_col), t1_col.expand(g, max_ln))
        tok_t_single = torch.where(use_col, noisy_col, t1_col).expand(g, max_ln)
        tok_t_grid = torch.where(is_single, tok_t_single, tok_t_multi)

        tok_m_grid = torch.where(is_single, use_col.expand(g, max_ln), use_col & (tok_t_grid < clean_col))

        flat_valid = tensor(
            [i * max_ln + j for i, ln in enumerate(lengths) for j in range(ln)],
            device = device,
            dtype = torch.long
        )
        return tok_t_grid.reshape(-1).index_select(0, flat_valid), tok_m_grid.reshape(-1).index_select(0, flat_valid), t_teacher

    # fallback for skewed lengths without host sync

    t_parts, m_parts = [], []

    for i, ln in enumerate(lengths):
        if ln == 0:
            continue
        if ln == 1:
            t_parts.append(torch.where(use_dual[i], t_noisy[i], t1[i]).reshape(1))
            m_parts.append(use_dual[i : i + 1])
        else:
            k = max(1, min(ln - 1, round(ln * mask_ratio)))
            mask = torch.rand(ln, device = device).argsort() < k
            ti = torch.where(use_dual[i], torch.where(mask, t2[i], t1[i]), t1[i].expand(ln))
            t_parts.append(ti)
            m_parts.append(use_dual[i] & (ti < t_clean[i]))

    return cat(t_parts, dim = 0), cat(m_parts, dim = 0), t_teacher

def _expand_xm_token_vec(
    vec: Tensor,
    num_recs: int,
    xm_candidates: int,
    xm_src_idx: Tensor | None = None
) -> Tensor:
    if xm_candidates <= 1 or vec.numel() == 0:
        return vec

    if exists(xm_src_idx):
        return vec.index_select(0, xm_src_idx)

    return repeat(vec, '(n l) -> (n k l)', n = num_recs, k = xm_candidates)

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
    repeat_idx: Tensor | None = None,
    withheld_mask: Tensor | None = None,
    xm_candidates: int = 1,
    xm_src_idx: Tensor | None = None,
    xm_repeat_idx: Tensor | None = None
) -> NoisedModality:
    """
    unified single-source-of-truth noising for standard flow matching and Dual-Timestep Self-Flow
    (used identically across compiled GroupPlan, naive processing, and forward_modality).
    when `xm_candidates > 1`, `latent` and `t_scale` are already expanded across K candidates per block,
    while `base_times` and `lengths` describe the base blocks so all K candidates share identical timesteps.
    """

    num_recs = base_times.shape[0]
    xm_k = xm_candidates
    eff_repeat_idx = xm_repeat_idx if xm_k > 1 else repeat_idx
    eff_lengths = (
        tuple(ln for ln in lengths for _ in range(xm_k))
        if (xm_k > 1 and not isinstance(lengths, int)) else lengths
    )

    def expand_rec(v: Tensor) -> Tensor:
        return v.repeat_interleave(xm_k) if xm_k > 1 else v

    if not exists(dual_ctx):
        noise, flow, noised = noise_flow_fn(latent, t_scale)
        return NoisedModality(noise, flow, noised, expand_rec(base_times), t_scale, None)

    device = latent.device

    if dual_ctx.is_teacher:
        noise, t_clean = dual_ctx.next_teacher_group()
        tok_t = _expand_per_record(t_clean, eff_lengths, eff_repeat_idx)
        scale = _broadcast_times_scale(
            t_clean, tok_t, latent,
            channel_first = channel_first,
            batched = batched,
            flat_packed = flat_packed
        )
        noise, flow, noised = noise_flow_fn(latent, scale, noise = noise)
        return NoisedModality(noise, flow, noised, t_clean, scale, DualTokenMeta(tok_t, None, None))

    if not dual_ctx.is_active(modality_type):
        noise, flow, noised = noise_flow_fn(latent, t_scale)
        times_k = expand_rec(base_times)
        dual_ctx.group_noises.append(noise)
        dual_ctx.group_clean_times.append(times_k)

        tok_t = _expand_per_record(times_k, eff_lengths, eff_repeat_idx)
        zeros = torch.zeros(tok_t.shape[0], device = device, dtype = torch.bool)
        return NoisedModality(noise, flow, noised, times_k, t_scale, DualTokenMeta(tok_t, zeros, zeros))

    tok_t, tok_m, t_clean = sample_dual_token_times(
        base_times,
        lengths,
        sample_times_fn,
        dual_ctx.mask_ratio_for(modality_type),
        dual_ctx.dual_prob,
        per_token = per_token,
        withheld_mask = withheld_mask,
        device = device
    )

    t_clean_k = expand_rec(t_clean)

    if per_token:
        times_out = expand_rec(base_times)
        token_times = _expand_xm_token_vec(tok_t, num_recs, xm_k, xm_src_idx)
        token_masked = _expand_xm_token_vec(tok_m, num_recs, xm_k, xm_src_idx)
        scale = _reshape_token_scale(
            token_times, latent,
            channel_first = channel_first,
            batched = batched,
            flat_packed = flat_packed
        )
    else:
        times_out = expand_rec(tok_t)
        token_times = _expand_per_record(times_out, eff_lengths, eff_repeat_idx)
        token_masked = _expand_per_record(expand_rec(tok_m), eff_lengths, eff_repeat_idx)
        scale = _broadcast_times_scale(
            times_out, token_times, latent,
            channel_first = channel_first,
            batched = batched,
            flat_packed = flat_packed
        )

    noise, flow, noised = noise_flow_fn(latent, scale)
    dual_ctx.group_noises.append(noise)
    dual_ctx.group_clean_times.append(t_clean_k)

    if exists(withheld_mask):
        token_align = _expand_per_record(expand_rec(~withheld_mask), eff_lengths, eff_repeat_idx)
    else:
        token_align = torch.ones(token_times.shape[0], device = device, dtype = torch.bool)

    return NoisedModality(
        noise, flow, noised, times_out, scale,
        DualTokenMeta(token_times, token_align, token_masked)
    )

def reconcile_projected_dual(
    nm: NoisedModality,
    packed_len: int,
    is_active: bool,
    *,
    enc_lengths: tuple[int, ...] | list[int] | None = None,
    proj_lengths: tuple[int, ...] | list[int] | None = None
) -> DualTokenMeta | None:
    if not exists(nm.dual) or nm.dual.times.shape[0] == packed_len:
        return nm.dual

    num_recs = nm.times.shape[0]
    device = nm.times.device

    if exists(proj_lengths):
        p_lens = proj_lengths
    else:
        assert num_recs > 0 and divisible_by(packed_len, num_recs), \
            f'cannot evenly distribute packed_len={packed_len} across {num_recs} records without proj_lengths'
        p_lens = (packed_len // num_recs,) * num_recs

    def project_mask(mask: Tensor | None, *, keep_none_when_inactive: bool) -> Tensor | None:
        if not is_active:
            if keep_none_when_inactive and not exists(mask):
                return None
            return torch.zeros(packed_len, device = device, dtype = torch.bool)

        if not exists(mask):
            return None

        if exists(enc_lengths):
            parts = []
            offset = 0
            for e_ln, p_ln in zip(enc_lengths, p_lens):
                rec_any = mask[offset : offset + e_ln].any() if e_ln > 0 else mask.new_zeros((), dtype = torch.bool)
                offset += e_ln
                if p_ln > 0:
                    parts.append(rec_any.expand(p_ln))
            return cat(parts, dim = 0) if parts else torch.empty(0, device = device, dtype = torch.bool)

        per_rec = mask.reshape(num_recs, -1).any(dim = -1)
        return _expand_per_record(per_rec, p_lens)

    tok_t = _expand_per_record(nm.times, p_lens)
    tok_a = project_mask(nm.dual.align, keep_none_when_inactive = True)
    tok_m = project_mask(nm.dual.masked, keep_none_when_inactive = False)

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
            if kind != 'modality' or ln <= 0 or sc_off >= seq_len:
                continue

            meta = naive_dual_meta.get((b_idx, m_i))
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
