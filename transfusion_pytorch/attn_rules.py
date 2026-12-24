from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor, tensor, is_tensor, cat, stack

from einops import rearrange, repeat

from torch_einops_utils import pad_right_at_dim_to
from torch_einops_utils.shape import exists, shape, size

# modality-to-modality attention levels

ATTN_NONE = 0
ATTN_SELF = 1
ATTN_CAUSAL = 2
ATTN_BLOCK_CAUSAL = 3
ATTN_FULL = 4

# per-token roles in the assembled [C || Z || P] sequence

ROLE_PAD = 0
ROLE_CAUSAL = 1        # causal text, discrete tokens, prefix framing ([meta][shape][som], [sod])
ROLE_BIDIR = 2         # bidirectional clean payload (continuous payload, learned token blocks)
ROLE_SUFFIX_FRAME = 3  # suffix framing ([eom], [eod]) - causal within chunk, hidden from own noisy Z block
ROLE_NOISY = 4         # noisy flow-matching copy in Z (when block_causal = True)

ModalityKey = int | str
AttnRuleName = Literal['none', 'self', 'causal', 'block_causal', 'full', 'bidirectional']
AttnRuleValue = bool | int | AttnRuleName
ModalitySelector = ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | Literal['all', 'none'] | bool
ChunkSelector = int | slice | str | list | tuple | set | Tensor

RULE_NAMES = dict(
    none = ATTN_NONE,
    self = ATTN_SELF,
    causal = ATTN_CAUSAL,
    block_causal = ATTN_BLOCK_CAUSAL,
    full = ATTN_FULL,
    bidirectional = ATTN_FULL,
)

SPEC_FIELDS = ('attend_to', 'ignore', 'attend_chunks', 'ignore_chunks', 'attended_by', 'cross_attn')

# helpers

def is_key(v) -> bool:
    return (isinstance(v, int) and not isinstance(v, bool)) or isinstance(v, str)

def is_all(v) -> bool:
    return v is True or v == 'all'

def is_none(v) -> bool:
    return v is False or v == 'none'

def parse_attn_rule(value: AttnRuleValue) -> int:
    if isinstance(value, bool):
        return ATTN_FULL if value else ATTN_NONE

    if isinstance(value, int):
        assert ATTN_NONE <= value <= ATTN_FULL, f'invalid integer attention rule {value}, expected in [0, {ATTN_FULL}]'
        return value

    if isinstance(value, str):
        key = value.lower()
        assert key in RULE_NAMES, f'unknown attention rule {value!r}, expected one of {tuple(RULE_NAMES)}'
        return RULE_NAMES[key]

    raise AssertionError(f'invalid attention rule {value!r}')

def parse_cross_attn(value: str | bool) -> int:
    if is_none(value):
        return ATTN_NONE
    if value == 'causal':
        return ATTN_CAUSAL
    if value is True or value in ('full', 'bidirectional'):
        return ATTN_FULL
    raise AssertionError(f'invalid cross_attn {value!r}, expected "causal" or "full"')

def resolve_key_ids(spec, key_to_id: dict[ModalityKey, int], field_name: str) -> set[int]:
    items = (spec,) if is_key(spec) else spec
    assert isinstance(items, (tuple, list, set, frozenset)), \
        f'`{field_name}` must be a modality key or collection of keys, received {spec!r}'

    ids: set[int] = set()
    for k in items:
        assert is_key(k) and k in key_to_id, \
            f'unknown modality key {k!r} in `{field_name}`, registered: {list(key_to_id)}'
        ids.add(key_to_id[k])
    return ids

def select_modality_ids(sel, all_ids: set[int], key_to_id: dict[ModalityKey, int], field_name: str) -> set[int]:
    if not exists(sel) or is_all(sel):
        return set(all_ids)
    if is_none(sel):
        return set()
    return resolve_key_ids(sel, key_to_id, field_name)

def normalize_chunk_attn_masks(chunk_attn_mask, batch: int) -> list[Tensor | None]:
    if not exists(chunk_attn_mask):
        return [None] * batch

    if is_tensor(chunk_attn_mask) and chunk_attn_mask.ndim == 3:
        assert chunk_attn_mask.shape[0] == batch, f'3D chunk_attn_mask batch ({chunk_attn_mask.shape[0]}) != {batch}'
        return list(chunk_attn_mask.unbind(0))

    if isinstance(chunk_attn_mask, (list, tuple)):
        assert len(chunk_attn_mask) == batch, f'chunk_attn_mask length ({len(chunk_attn_mask)}) != {batch}'
        return list(chunk_attn_mask)

    raise AssertionError('chunk_attn_mask must be a list of Bool[N, N] masks or a Bool[B, N, N] tensor')

# public per-chunk wrappers & internal plans

@dataclass
class Chunk:
    item: Any
    tag: str | None = None
    loss_weight: Any = None
    attend_to: ModalitySelector | None = None
    ignore: ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | None = None
    attend_chunks: ChunkSelector | None = None
    ignore_chunks: ChunkSelector | None = None
    attended_by: ModalitySelector | None = None
    cross_attn: Literal['causal', 'full'] | None = None

@dataclass
class ChunkAttnSpec:
    attend_to: ModalitySelector | None = None
    ignore: ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | None = None
    attend_chunks: ChunkSelector | None = None
    ignore_chunks: ChunkSelector | None = None
    attended_by: ModalitySelector | None = None
    cross_attn: Literal['causal', 'full'] | None = None

    def is_empty(self) -> bool:
        return not any(exists(getattr(self, f)) for f in SPEC_FIELDS)

@dataclass
class ChunkMeta:
    attn_mod_id: int
    kind: Literal['text', 'continuous', 'discrete', 'learned', 'sos', 'eos', 'forced']
    tag: str | None = None
    spec: ChunkAttnSpec | None = None
    not_attended: bool = False
    token_key: ModalityKey | None = None
    token_embed: Tensor | None = None
    user_chunk_idx: int | None = None
    in_p_stream: bool = False
    c_item_idx: int | None = None

class UnwrappedChunkItem(NamedTuple):
    inner: Any
    outer: Chunk | None
    is_learned: bool
    token_key: ModalityKey | None
    token_embed: Tensor | None
    spec: ChunkAttnSpec | None
    tag: str | None

class ChunkBatchPlan(NamedTuple):
    chunk_metas: list[list[ChunkMeta]]
    chunk_attns: list[Tensor]
    c_user_chunk_ids: list[list[int]]
    p_chunks: list[list[tuple[int, ModalityKey, int, Tensor | None]]]
    c_learned_items: list[list[tuple[int, int, ModalityKey, int, Tensor | None]]]
    add_sos_eos: bool
    add_sos_only: bool
    has_any_c: bool
    has_c_learned: bool
    has_p_learned: bool

class ChunkStreamMeta(NamedTuple):
    tokens: Tensor
    times_cond: Tensor
    is_any_modality: Tensor
    rotary_positions: Tensor
    tok_chunk_id: Tensor
    tok_role: Tensor
    chunk_attn: Tensor
    token_locs: list[list[tuple[int, int, int, ModalityKey]]]
    max_p_len: int
    max_c_rot_end: int
    tok_expert_id: Tensor | None = None
    tok_expert_id_cpu: Tensor | None = None

# item unwrapping & learned token block detection

def chunk_to_spec(chunk: Chunk | None) -> ChunkAttnSpec | None:
    if not exists(chunk):
        return None
    spec = ChunkAttnSpec(**{f: getattr(chunk, f, None) for f in SPEC_FIELDS})
    return None if spec.is_empty() else spec

def parse_learned_item(model, item) -> tuple[bool, ModalityKey | None, Tensor | None]:
    learned_info = model._learned_token_info

    if isinstance(item, str):
        assert item in learned_info, f'bare string {item!r} is not a registered learned token block (registered: {model.learned_token_keys})'
        return True, item, None

    if isinstance(item, tuple) and len(item) == 1 and is_key(item[0]):
        assert item[0] in learned_info, f'1-tuple {item!r} is not a registered learned token block (registered: {model.learned_token_keys})'
        return True, item[0], None

    if isinstance(item, tuple) and len(item) == 2 and is_key(item[0]) and item[0] in learned_info:
        return True, item[0], item[1]

    return False, None, None

def unwrap_chunk_item(model, raw_item) -> UnwrappedChunkItem:
    outer = raw_item if isinstance(raw_item, Chunk) else None
    inner = outer.item if exists(outer) else raw_item
    is_learned, token_key, token_embed = parse_learned_item(model, inner)
    return UnwrappedChunkItem(inner, outer, is_learned, token_key, token_embed, chunk_to_spec(outer), outer.tag if exists(outer) else None)

def has_chunk_or_learned_items(model, modalities: list[list[Any]]) -> bool:
    learned_info = model._learned_token_info
    return any(
        isinstance(item, (Chunk, str)) or
        (isinstance(item, tuple) and len(item) >= 1 and is_key(item[0]) and (len(item) == 1 or item[0] in learned_info))
        for sample in modalities
        for item in sample
    )

def is_learned_attended_by_rules(
    spec: ChunkAttnSpec | None,
    mod_id: int,
    mod_kinds: tuple[str, ...],
    rules_cpu: Tensor,
    key_to_id: dict[ModalityKey, int] | None = None
) -> bool:
    if exists(spec) and exists(spec.attended_by):
        att_by = spec.attended_by

        if is_none(att_by):
            return False

        if is_all(att_by):
            return any(kind != 'learned' for kind in mod_kinds)

        if exists(key_to_id):
            ids = resolve_key_ids(att_by, key_to_id, 'attended_by')
            return any(mod_kinds[q] != 'learned' for q in ids)

        if isinstance(att_by, (tuple, list, set, frozenset)):
            return len(att_by) > 0

        return True

    return any(
        kind != 'learned' and int(rules_cpu[q, mod_id].item()) != ATTN_NONE
        for q, kind in enumerate(mod_kinds)
    )

def attach_loss_weight(item, loss_weight):
    if not exists(loss_weight):
        return item
    if isinstance(item, tuple):
        return (item[0], item[1], loss_weight) if (len(item) >= 2 and is_key(item[0])) else (item[0], loss_weight)
    return (item, loss_weight)

# modality-level rule matrix compilation

def build_default_modality_rules(mod_kinds: tuple[str, ...]) -> Tensor:
    num_mods = len(mod_kinds)
    rules = torch.full((num_mods, num_mods), ATTN_CAUSAL, dtype = torch.long)

    for k, kind in enumerate(mod_kinds):
        if kind == 'learned':
            rules[:, k] = ATTN_NONE
            rules[k, k] = ATTN_SELF
        elif kind == 'continuous':
            rules[k, k] = ATTN_BLOCK_CAUSAL

    return rules

def build_modality_attn_rules(
    mod_keys: tuple[ModalityKey, ...],
    mod_kinds: tuple[str, ...],
    mod_configs: tuple[Any, ...],
    attn_rules = None
) -> tuple[Tensor, Tensor, tuple[int, ...], tuple[bool, ...]]:
    num_mods = len(mod_keys)
    key_to_id = {k: i for i, k in enumerate(mod_keys)}
    default_rules = build_default_modality_rules(mod_kinds)
    all_ids = set(range(num_mods))

    cross_levels = []
    self_rules = []
    key_attendable = []

    q_mask = torch.zeros((num_mods, num_mods), dtype = torch.bool)
    k_mask = torch.zeros((num_mods, num_mods), dtype = torch.bool)

    for i, (kind, cfg) in enumerate(zip(mod_kinds, mod_configs)):
        if not exists(cfg):
            cross_levels.append(ATTN_CAUSAL)
            self_rules.append(ATTN_CAUSAL)
            q_mask[i] = True
            k_mask[i] = True
            key_attendable.append(True)
            continue

        cross_levels.append(parse_cross_attn(cfg.cross_attn))

        self_rule = (
            parse_attn_rule(cfg.self_attn)
            if exists(cfg.self_attn)
            else int(default_rules[i, i].item())
        )
        self_rules.append(self_rule)

        q_set = select_modality_ids(cfg.attend_to, all_ids, key_to_id, 'attend_to')
        if exists(cfg.ignore):
            q_set -= resolve_key_ids(cfg.ignore, key_to_id, 'ignore')

        if q_set:
            q_mask[i, list(q_set)] = True

        att_by = cfg.attended_by if exists(cfg.attended_by) else ('none' if kind == 'learned' else 'all')
        k_set = select_modality_ids(att_by, all_ids, key_to_id, 'attended_by')

        if k_set:
            k_mask[i, list(k_set)] = True

        key_attendable.append(bool(k_set))

    diag = torch.eye(num_mods, dtype = torch.bool)
    cross_col = rearrange(tensor(cross_levels, dtype = torch.long), 'q -> q 1')
    self_col = rearrange(tensor(self_rules, dtype = torch.long), 'q -> q 1')

    cross_rules = torch.where(q_mask & k_mask.T, cross_col, ATTN_NONE)
    rules = torch.where(diag, self_col, cross_rules)

    if exists(attn_rules):
        rules = apply_attn_rules_override(rules, attn_rules, key_to_id, default_rules)

    return rules, default_rules, tuple(cross_levels), tuple(key_attendable)

def apply_attn_rules_override(
    base_rules: Tensor,
    override,
    key_to_id: dict[ModalityKey, int],
    default_rules: Tensor | None = None
) -> Tensor:
    num_mods = base_rules.shape[0]
    rules = base_rules.clone()

    if isinstance(override, dict):
        globals_, wilds, exacts = [], [], []

        for pair, raw_val in override.items():
            assert isinstance(pair, tuple) and len(pair) == 2, \
                f'attn_rules dict keys must be (query, key) 2-tuples, received {pair!r}'

            qk, kk = pair
            val = parse_attn_rule(raw_val)
            q_wild, k_wild = (qk == '*'), (kk == '*')

            if not q_wild:
                assert is_key(qk) and qk in key_to_id, f'unknown query modality {qk!r}, registered: {list(key_to_id)}'
            if not k_wild:
                assert is_key(kk) and kk in key_to_id, f'unknown key modality {kk!r}, registered: {list(key_to_id)}'

            if q_wild and k_wild:
                globals_.append(val)
            elif q_wild or k_wild:
                wilds.append((None if q_wild else key_to_id[qk], None if k_wild else key_to_id[kk], val))
            else:
                exacts.append((key_to_id[qk], key_to_id[kk], val))

        off_diag = ~torch.eye(num_mods, dtype = torch.bool, device = rules.device)

        for val in globals_:
            rules.fill_(val)

        for qi, ki, val in wilds:
            if not exists(qi):
                rules[:, ki] = torch.where(off_diag[:, ki], val, rules[:, ki])
            else:
                rules[qi, :] = torch.where(off_diag[qi, :], val, rules[qi, :])

        for qi, ki, val in exacts:
            rules[qi, ki] = val

        return rules

    mat = override if is_tensor(override) else tensor(override)
    assert mat.ndim == 2 and mat.shape == (num_mods, num_mods), \
        f'dense attn_rules matrix must have shape ({num_mods}, {num_mods}), received {tuple(mat.shape)}'

    if mat.dtype == torch.bool:
        mat_b = mat.to(device = rules.device)
        out = torch.where(mat_b, ATTN_FULL, ATTN_NONE)
        if exists(default_rules):
            diag = torch.eye(num_mods, dtype = torch.bool, device = rules.device)
            out = torch.where(diag & mat_b, default_rules.to(rules.device), out)
        return out.long()

    assert not mat.is_floating_point(), \
        f'dense attn_rules matrix must have bool or integer dtype, received {mat.dtype}'
    mat_long = mat.to(device = rules.device, dtype = torch.long)
    assert int(mat_long.amin().item()) >= ATTN_NONE and int(mat_long.amax().item()) <= ATTN_FULL, \
        f'dense integer attn_rules values must be in [{ATTN_NONE}, {ATTN_FULL}]'
    return mat_long

# per-sample chunk-to-chunk attention graph

def resolve_chunk_selector(
    selector: ChunkSelector,
    num_user_chunks: int,
    user_tags: list[str | None],
    field_name: str
) -> set[int]:
    if is_tensor(selector):
        assert selector.dtype == torch.bool and selector.ndim == 1 and selector.shape[0] == num_user_chunks, \
            f'`{field_name}` bool tensor must have shape ({num_user_chunks},), received {tuple(selector.shape)} ({selector.dtype})'
        return {i for i, v in enumerate(selector.tolist()) if v}

    if isinstance(selector, (list, tuple)) and selector and all(isinstance(v, bool) for v in selector):
        assert len(selector) == num_user_chunks, \
            f'`{field_name}` bool mask length ({len(selector)}) must match number of chunks ({num_user_chunks})'
        return {i for i, v in enumerate(selector) if v}

    assert not isinstance(selector, bool), f'`{field_name}` cannot be a bare bool'

    if isinstance(selector, int):
        idx = selector if selector >= 0 else num_user_chunks + selector
        assert 0 <= idx < num_user_chunks, f'chunk index {selector} out of range for {num_user_chunks} chunks'
        return {idx}

    if isinstance(selector, slice):
        return set(range(*selector.indices(num_user_chunks)))

    if isinstance(selector, str):
        return {i for i, tag in enumerate(user_tags) if tag == selector}

    if isinstance(selector, (list, tuple, set, frozenset)):
        selected: set[int] = set()
        for el in selector:
            assert not isinstance(el, bool), f'`{field_name}` mixes bool with non-bool elements: {selector!r}'
            selected |= resolve_chunk_selector(el, num_user_chunks, user_tags, field_name)
        return selected

    raise AssertionError(f'unsupported `{field_name}` selector: {selector!r}')

def build_sample_chunk_attn(
    chunk_metas: list[ChunkMeta],
    rules_cpu: Tensor,
    key_to_id: dict[ModalityKey, int],
    cross_levels: tuple[int, ...],
    *,
    user_chunk_mask: Tensor | None = None
) -> Tensor:
    n = len(chunk_metas)
    if n == 0:
        return torch.empty((0, 0), dtype = torch.bool)

    mod_ids = tensor([m.attn_mod_id for m in chunk_metas], dtype = torch.long)
    pair_rules = rules_cpu[mod_ids[:, None], mod_ids[None, :]]

    idx = torch.arange(n)
    same = idx[:, None] == idx[None, :]
    causal = idx[None, :] < idx[:, None]

    mat = torch.where(
        same,
        pair_rules != ATTN_NONE,
        (pair_rules == ATTN_FULL) | (causal & ((pair_rules == ATTN_CAUSAL) | (pair_rules == ATTN_BLOCK_CAUSAL)))
    )

    user_to_internal = [i for i, m in enumerate(chunk_metas) if exists(m.user_chunk_idx)]
    num_user = len(user_to_internal)

    # per-chunk overrides: column pass (`attended_by`), then row pass (`attend_to` / `cross_attn` / `ignore` / `*_chunks`)

    if any(exists(m.spec) and not m.spec.is_empty() for m in chunk_metas):
        user_tags = [chunk_metas[i].tag for i in user_to_internal]
        cross_lvl = tensor([
            (
                parse_cross_attn(m.spec.cross_attn)
                if exists(m.spec) and exists(m.spec.cross_attn)
                else cross_levels[m.attn_mod_id]
            )
            for m in chunk_metas
        ], dtype = torch.long)

        num_mods = rules_cpu.shape[0]
        mod_off_diag = ~torch.eye(num_mods, dtype = torch.bool, device = rules_cpu.device)
        mod_hidden_key = ((rules_cpu == ATTN_NONE) | ~mod_off_diag).all(dim = 0)

        col_allowed = torch.ones((n, n), dtype = torch.bool)
        has_col_override = torch.zeros(n, dtype = torch.bool)
        default_hidden = tensor([
            (m.kind == 'learned' or bool(mod_hidden_key[m.attn_mod_id].item()))
            and not (exists(m.spec) and exists(m.spec.attended_by))
            for m in chunk_metas
        ], dtype = torch.bool)

        def mod_in(ids: set[int]) -> Tensor:
            return tensor([m.attn_mod_id in ids for m in chunk_metas], dtype = torch.bool)

        for i, meta in enumerate(chunk_metas):
            if not exists(meta.spec) or not exists(meta.spec.attended_by):
                continue

            att_by = meta.spec.attended_by
            has_col_override[i] = True
            can_reach = (cross_lvl == ATTN_FULL) | (causal[:, i] & (cross_lvl == ATTN_CAUSAL))

            if is_none(att_by):
                col_allowed[:, i] = False
                mat[:, i] &= same[:, i]
            elif is_all(att_by):
                col_allowed[:, i] = True
                mat[:, i] = torch.where(same[:, i], mat[:, i], can_reach)
            else:
                perm = mod_in(resolve_key_ids(att_by, key_to_id, 'attended_by'))
                col_allowed[:, i] = perm
                mat[:, i] = torch.where(same[:, i], mat[:, i], perm & can_reach)

        for i, meta in enumerate(chunk_metas):
            spec = meta.spec
            if not exists(spec) or spec.is_empty():
                continue

            lvl_i = int(cross_lvl[i].item())
            if lvl_i == ATTN_NONE:
                reachable = torch.zeros(n, dtype = torch.bool)
            elif lvl_i == ATTN_FULL:
                reachable = torch.ones(n, dtype = torch.bool)
            else:
                reachable = causal[i]

            if exists(spec.attend_to):
                if is_none(spec.attend_to):
                    row = torch.zeros(n, dtype = torch.bool)
                elif is_all(spec.attend_to):
                    row = reachable & col_allowed[i] & ~default_hidden
                else:
                    row = reachable & col_allowed[i] & mod_in(resolve_key_ids(spec.attend_to, key_to_id, 'attend_to'))
                mat[i] = torch.where(same[i], mat[i], row)
            elif exists(spec.cross_attn):
                allow_k = torch.where(has_col_override, col_allowed[i], pair_rules[i] != ATTN_NONE)
                mat[i] = torch.where(same[i], mat[i], torch.where(allow_k, reachable, False))

            if exists(spec.ignore):
                mat[i] &= same[i] | ~mod_in(resolve_key_ids(spec.ignore, key_to_id, 'ignore'))

            if exists(spec.attend_chunks):
                sel = resolve_chunk_selector(spec.attend_chunks, num_user, user_tags, 'attend_chunks')
                mat[i] = same[i]
                if sel:
                    mat[i, [user_to_internal[u] for u in sel]] = True

            if exists(spec.ignore_chunks):
                for u in resolve_chunk_selector(spec.ignore_chunks, num_user, user_tags, 'ignore_chunks'):
                    j = user_to_internal[u]
                    if j != i:
                        mat[i, j] = False

    # isolated spans (`loss_weight = False`) & synthetic [eos]

    for i, meta in enumerate(chunk_metas):
        if meta.not_attended:
            mat[i] = mat[:, i] = same[i]
        elif meta.kind == 'eos':
            mat[:, i] = same[:, i]

    # explicit (U, U) user chunk attention override

    if exists(user_chunk_mask):
        um = user_chunk_mask if is_tensor(user_chunk_mask) else tensor(user_chunk_mask)
        assert um.dtype == torch.bool and um.ndim == 2 and um.shape == (num_user, num_user), \
            f'chunk_attn_mask for sample must be Bool[{num_user}, {num_user}], received {tuple(um.shape)} ({um.dtype})'

        sos_ids = [i for i, m in enumerate(chunk_metas) if m.kind == 'sos']
        if sos_ids:
            for i in user_to_internal:
                if chunk_metas[i].kind == 'learned':
                    mat[i, sos_ids] = False

        if num_user > 0:
            u_idx = tensor(user_to_internal, dtype = torch.long)
            mat[rearrange(u_idx, 'i -> i 1'), rearrange(u_idx, 'j -> 1 j')] = um.to(device = mat.device)

    return mat | (same & ~mat.any(dim = -1, keepdim = True))

# token-level mask evaluation & learned token block rotary positions

def eval_chunk_mask(qi, kj, qr, kr, q_pos, k_pos, cross_allow):
    q_pad, k_pad = qr == ROLE_PAD, kr == ROLE_PAD
    q_noisy, k_noisy = qr == ROLE_NOISY, kr == ROLE_NOISY
    same_chunk = qi == kj

    intra_clean = (((qr == ROLE_BIDIR) & (kr == ROLE_BIDIR)) | (k_pos <= q_pos)) & cross_allow
    clean_allow = (~k_noisy) & torch.where(same_chunk, intra_clean, cross_allow)
    noisy_allow = torch.where(k_noisy, same_chunk & cross_allow, torch.where(same_chunk, (kr == ROLE_CAUSAL) & cross_allow, cross_allow))

    allow = torch.where(q_noisy, noisy_allow, clean_allow)
    return torch.where(q_pad, q_pos == k_pos, allow & ~k_pad)

def self_attn_rule(rules: Tensor | None, mod_id: int) -> int | None:
    return int(rules[mod_id, mod_id].item()) if exists(rules) else None

def chunk_token_role(kind: str, self_rule: int | None, not_attended: bool = False) -> int:
    if not_attended:
        return ROLE_PAD
    if kind in ('learned', 'continuous'):
        return ROLE_CAUSAL if self_rule == ATTN_CAUSAL else ROLE_BIDIR
    return ROLE_BIDIR if self_rule == ATTN_FULL else ROLE_CAUSAL

def learned_rotary_span(start_rot: int, num_tokens: int, pos_width: int, device = None) -> Tensor:
    if pos_width == num_tokens and num_tokens > 1:
        return torch.arange(start_rot, start_rot + num_tokens, device = device, dtype = torch.long)
    return torch.full((num_tokens,), start_rot, device = device, dtype = torch.long)

def resolve_p_rotary(
    cid: int,
    k_len: int,
    pos_width: int,
    row_attn: Tensor,
    chunk_rot_ends: list[int],
    device = None
) -> tuple[Tensor, int]:
    rot_p = max(
        (rot_end for j, (allowed, rot_end) in enumerate(zip(row_attn.tolist(), chunk_rot_ends)) if j != cid and allowed and rot_end >= 0),
        default = 0
    )
    return learned_rotary_span(rot_p, k_len, pos_width, device = device), rot_p + pos_width

def resolve_p_stream_rotary(
    p_entries: list[tuple[int, int, int]],
    row_mat: Tensor,
    chunk_rot_ends: list[int],
    device = None
) -> list[Tensor]:
    # fixed-point resolution of p-stream rotary positions (handles p-to-p cross dependencies in either order)
    if not p_entries:
        return []

    spans: list[Tensor | None] = [None] * len(p_entries)
    for _ in range(len(p_entries)):
        changed = False
        for i, (cid, k_len, pw) in enumerate(p_entries):
            p_rot_span, rot_end = resolve_p_rotary(cid, k_len, pw, row_mat[cid], chunk_rot_ends, device = device)
            if not exists(spans[i]) or rot_end != chunk_rot_ends[cid]:
                chunk_rot_ends[cid] = rot_end
                spans[i] = p_rot_span
                changed = True
        if not changed:
            break
    return spans

def chunk_attn_mask_mod(tok_chunk_id: Tensor, tok_role: Tensor, chunk_attn: Tensor):
    has_chunks = chunk_attn.shape[1] > 0

    def mask_mod(b, h, q_idx, kv_idx):
        qi, kj = tok_chunk_id[b, q_idx], tok_chunk_id[b, kv_idx]
        qr, kr = tok_role[b, q_idx], tok_role[b, kv_idx]
        if has_chunks:
            cross_allow = chunk_attn[b, qi.clamp_min(0), kj.clamp_min(0)]
        else:
            cross_allow = torch.zeros_like(qi, dtype = torch.bool)
        return eval_chunk_mask(qi, kj, qr, kr, q_idx, kv_idx, cross_allow)

    return mask_mod

def build_chunk_dense_attn_mask(
    tok_chunk_id: Tensor,
    tok_role: Tensor,
    chunk_attn: Tensor,
    q_offset: int = 0
) -> Tensor:
    batch, kv_len = shape(tok_chunk_id, 'b j')
    assert 0 <= q_offset <= kv_len, f'q_offset={q_offset} out of range for kv_len={kv_len}'
    q_len = kv_len - q_offset
    device = tok_chunk_id.device

    if q_len == 0 or kv_len == 0:
        return torch.empty((batch, q_len, kv_len), device = device, dtype = torch.bool)

    qi = rearrange(tok_chunk_id[:, q_offset:], 'b i -> b i 1')
    kj = rearrange(tok_chunk_id, 'b j -> b 1 j')
    qr = rearrange(tok_role[:, q_offset:], 'b i -> b i 1')
    kr = rearrange(tok_role, 'b j -> b 1 j')

    q_pos = rearrange(torch.arange(q_offset, kv_len, device = device), 'i -> 1 i 1')
    k_pos = rearrange(torch.arange(kv_len, device = device), 'j -> 1 1 j')

    if chunk_attn.shape[1] == 0:
        cross_allow = torch.zeros((batch, q_len, kv_len), device = device, dtype = torch.bool)
    else:
        batch_idx = rearrange(torch.arange(batch, device = device), 'b -> b 1 1')
        cross_allow = chunk_attn[batch_idx, qi.clamp_min(0), kj.clamp_min(0)]
    return eval_chunk_mask(qi, kj, qr, kr, q_pos, k_pos, cross_allow)

# batch chunk planning, [C || Z || P] stream assembly & learned token block extraction

def _freeze_spec_value(v):
    if not exists(v) or isinstance(v, (bool, int, str)):
        return (type(v), v)

    if isinstance(v, slice):
        return (slice, v.start, v.stop, v.step)

    if isinstance(v, (tuple, list)):
        return (tuple, tuple(_freeze_spec_value(el) for el in v))

    if isinstance(v, (set, frozenset)):
        return (frozenset, frozenset(_freeze_spec_value(el) for el in v))

    return None

def _spec_cache_key(spec: ChunkAttnSpec | None):
    if not exists(spec):
        return None

    parts = []
    for f in SPEC_FIELDS:
        frozen = _freeze_spec_value(getattr(spec, f))
        if not exists(frozen):
            return False
        parts.append(frozen)

    return tuple(parts)

def _compute_learned_attended(metas: list[ChunkMeta], chunk_attn: Tensor) -> dict[int, bool]:
    n = len(metas)
    reachable = {q for q, m in enumerate(metas) if m.kind != 'learned'}
    frontier = list(reachable)

    while frontier:
        q = frontier.pop()
        row = chunk_attn[q]
        for k in range(n):
            if k not in reachable and metas[k].kind == 'learned' and bool(row[k].item()):
                reachable.add(k)
                frontier.append(k)

    return {cid: (cid in reachable) for cid, m in enumerate(metas) if m.kind == 'learned'}

def prepare_chunk_batch(
    model,
    modalities: list[list[Any]],
    *,
    rules_cpu: Tensor,
    add_sos_eos: bool,
    add_sos_only: bool,
    chunk_attn_mask = None,
    normalize_item_spec_fn = None
) -> tuple[ChunkBatchPlan, list[list[Any]]]:
    user_masks = normalize_chunk_attn_masks(chunk_attn_mask, len(modalities))

    metas_all = []
    attns_all = []
    c_modalities = []
    c_cids_all = []
    p_chunks_all = []
    c_learned_all = []

    has_any_c = add_sos_eos or add_sos_only
    has_c_learned = False
    has_p_learned = False

    attn_cache: dict[tuple, tuple[Tensor, dict[int, bool]]] = {}

    for b, sample in enumerate(modalities):
        metas: list[ChunkMeta] = [ChunkMeta(attn_mod_id = 0, kind = 'sos')] if (add_sos_eos or add_sos_only) else []
        raw_non_learned: dict[int, Any] = {}
        spec_keys: list[Any] = []
        cacheable = not exists(user_masks[b])

        for u, raw_item in enumerate(sample):
            inner, outer, is_learned, token_key, token_embed, spec, tag = unwrap_chunk_item(model, raw_item)
            if cacheable:
                sk = _spec_cache_key(spec)
                if sk is False:
                    cacheable = False
                else:
                    spec_keys.append((tag, sk))
            cid = len(metas)

            if is_learned:
                not_attended = False
                if exists(outer) and exists(outer.loss_weight) and exists(normalize_item_spec_fn):
                    _, not_attended = normalize_item_spec_fn(outer.loss_weight)
                metas.append(ChunkMeta(
                    attn_mod_id = model.attn_mod_key_to_id[token_key],
                    kind = 'learned', tag = tag, spec = spec, not_attended = not_attended,
                    token_key = token_key, token_embed = token_embed, user_chunk_idx = u
                ))
                continue

            if exists(outer) and exists(outer.loss_weight):
                inner = attach_loss_weight(inner, outer.loss_weight)

            kind, _, target, lw = model.parse_item(inner)
            _, not_attended = normalize_item_spec_fn(lw)

            attn_mod_id = (
                0 if kind == 'text' else
                model.attn_mod_key_to_id[model.continuous_id_to_key[target]] if kind == 'continuous' else
                model.attn_mod_key_to_id[target]
            )
            metas.append(ChunkMeta(
                attn_mod_id = attn_mod_id, kind = kind, tag = tag, spec = spec,
                not_attended = not_attended, user_chunk_idx = u
            ))
            raw_non_learned[cid] = inner

        if add_sos_eos:
            metas.append(ChunkMeta(attn_mod_id = 0, kind = 'eos'))

        cache_key = (
            tuple((m.attn_mod_id, m.kind, m.not_attended) for m in metas),
            tuple(spec_keys)
        ) if cacheable else None
        cached = attn_cache.get(cache_key) if cacheable else None

        if exists(cached):
            chunk_attn, learned_attended = cached
        else:
            chunk_attn = build_sample_chunk_attn(
                metas, rules_cpu, model.attn_mod_key_to_id, model._attn_cross_levels, user_chunk_mask = user_masks[b]
            )
            learned_attended = _compute_learned_attended(metas, chunk_attn)
            if cacheable:
                attn_cache[cache_key] = (chunk_attn, learned_attended)

        # partition learned token blocks into non-attended P stream vs attendable C stream

        c_sample = [tensor([model.sos_id], dtype = torch.long)] if add_sos_only else []
        c_cids = [0] if add_sos_only else []
        p_sample, c_learned_sample = [], []

        for cid, meta in enumerate(metas):
            if meta.kind in ('sos', 'eos'):
                continue

            if meta.kind == 'learned':
                info = model.get_learned_token_info(meta.token_key)

                if not learned_attended[cid]:
                    meta.in_p_stream = True
                    p_sample.append((cid, meta.token_key, info.num_tokens, meta.token_embed))
                    has_p_learned = True
                else:
                    c_idx = len(c_sample)
                    meta.c_item_idx = c_idx
                    c_sample.append((torch.full((info.num_tokens,), model.ignore_index, dtype = torch.long), 0.))
                    c_cids.append(cid)
                    c_learned_sample.append((c_idx, cid, meta.token_key, info.num_tokens, meta.token_embed))
                    has_any_c = has_c_learned = True
                continue

            meta.c_item_idx = len(c_sample)
            c_sample.append(raw_non_learned[cid])
            c_cids.append(cid)
            has_any_c = True

        metas_all.append(metas)
        attns_all.append(chunk_attn)
        c_modalities.append(c_sample)
        c_cids_all.append(c_cids)
        p_chunks_all.append(p_sample)
        c_learned_all.append(c_learned_sample)

    plan = ChunkBatchPlan(
        metas_all, attns_all, c_cids_all, p_chunks_all, c_learned_all,
        add_sos_eos, add_sos_only, has_any_c, has_c_learned, has_p_learned
    )
    return plan, c_modalities

def scatter_c_learned_and_adjust_rotary(
    model,
    chunk_plan: ChunkBatchPlan,
    tokens: Tensor,
    base_rotary: Tensor,
    c_user_spans,
    z_blocks,
    clean_seq_len: int,
    noisy_len: int,
    device
) -> tuple[Tensor, Tensor, Tensor]:
    tokens = tokens.clone()
    rot_cpu = base_rotary.detach().cpu().clone()

    for b, learned_items in enumerate(chunk_plan.c_learned_items):
        if not learned_items:
            continue

        orig_rot = rot_cpu[b, :clean_seq_len].clone()
        cum_shift = prev_end = 0

        for c_idx, _, token_key, _, custom_embed in learned_items:
            _, _, item_start, _, item_end, _ = c_user_spans[b][c_idx]
            s, e = min(item_start, clean_seq_len), min(item_end, clean_seq_len)
            if e <= s:
                continue

            span_len = e - s
            pw = min(model.get_learned_token_info(token_key).pos_width, span_len)
            tokens[b, s:e] = model.get_learned_token_embed(token_key, custom_embed)[:span_len].to(device = device, dtype = tokens.dtype)

            if cum_shift > 0 and s > prev_end:
                rot_cpu[b, prev_end:s] = (orig_rot[prev_end:s] - cum_shift).clamp_min(0)

            start_rot = max(0, int(orig_rot[s].item()) - cum_shift)
            rot_cpu[b, s:e] = learned_rotary_span(start_rot, span_len, pw)

            cum_shift += span_len - pw
            prev_end = e

        if cum_shift > 0 and prev_end < clean_seq_len:
            rot_cpu[b, prev_end:clean_seq_len] = (orig_rot[prev_end:clean_seq_len] - cum_shift).clamp_min(0)

        if noisy_len > 0 and exists(z_blocks):
            for clean_off, z_off, z_len, _ in z_blocks[b]:
                rot_cpu[b, clean_seq_len + z_off : clean_seq_len + z_off + z_len] = rot_cpu[b, clean_off]

    return tokens, rot_cpu.to(device), rot_cpu[:, :clean_seq_len]

def _same_span_layout(a, b) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] and x[2:] == y[2:] for x, y in zip(a, b))

def is_uniform_chunk_layout(chunk_plan: ChunkBatchPlan, c_user_spans, sample_total_lens, c_rot_cpu, noisy_len: int, z_blocks) -> bool:
    batch = len(chunk_plan.chunk_metas)
    if batch <= 1 or chunk_plan.has_c_learned:
        return False

    if noisy_len > 0 and exists(z_blocks) and not all(z_blocks[b] == z_blocks[0] for b in range(1, batch)):
        return False

    return (
        all(chunk_plan.chunk_attns[b] is chunk_plan.chunk_attns[0] for b in range(1, batch))
        and all(chunk_plan.c_user_chunk_ids[b] == chunk_plan.c_user_chunk_ids[0] for b in range(1, batch))
        and all(_same_span_layout(c_user_spans[b], c_user_spans[0]) for b in range(1, batch))
        and (not chunk_plan.add_sos_eos or not sample_total_lens or all(length == sample_total_lens[0] for length in sample_total_lens[1:]))
        and (not exists(c_rot_cpu) or bool((c_rot_cpu == c_rot_cpu[0:1]).all().item()))
        and all(
            len(chunk_plan.p_chunks[b]) == len(chunk_plan.p_chunks[0])
            and all(a[:3] == c[:3] for a, c in zip(chunk_plan.p_chunks[0], chunk_plan.p_chunks[b]))
            for b in range(1, batch)
        )
    )

def assemble_p_tokens(model, p_chunks_all, max_p_len: int, tokens: Tensor) -> Tensor:
    batch, dim, device, dtype = len(p_chunks_all), model.dim, tokens.device, tokens.dtype
    first = p_chunks_all[0]

    uniform = (
        bool(first)
        and all(not exists(ce) for _, _, _, ce in first)
        and all(len(pc) == len(first) and all(a[1] == b[1] and not exists(b[3]) for a, b in zip(first, pc)) for pc in p_chunks_all[1:])
    )
    if uniform:
        row = cat([model.get_learned_token_embed(k).to(device = device, dtype = dtype) for _, k, _, _ in first])
        return repeat(row, 'p d -> b p d', b = batch)

    rows = []
    for pc in p_chunks_all:
        parts = [model.get_learned_token_embed(k, ce).to(device = device, dtype = dtype) for _, k, _, ce in pc]
        row = cat(parts) if parts else tokens.new_zeros((0, dim))
        rows.append(pad_right_at_dim_to(row, max_p_len, dim = 0))
    return stack(rows)

def _count_extra_xm_chunks(z_blocks: list | tuple | None, batch: int, noisy_len: int) -> list[int]:
    # each continuous chunk with K > 1 noisy candidate copies needs K candidate IDs + 1 prefix-framing ID

    if noisy_len <= 0 or not exists(z_blocks):
        return [0] * batch

    return [
        sum(cnt + 1 for cnt in Counter(off for off, *_ in z_blocks[b]).values() if cnt > 1)
        for b in range(batch)
    ]

def _assign_noisy_z_blocks(
    sample_z_blocks,
    clean_seq_len: int,
    start_cid: int,
    payload_to_cid: dict[int, int],
    prefix_spans: dict[int, tuple[int, int]],
    sample_chunk_id: Tensor,
    sample_role: Tensor,
    attn_mat: Tensor,
    *,
    has_multi_xm: bool
) -> list[tuple[int, int]]:
    def set_noisy_span(z_off: int, z_len: int, target_cid: int):
        zs = clean_seq_len + z_off
        sample_chunk_id[zs : zs + z_len] = target_cid
        sample_role[zs : zs + z_len] = ROLE_NOISY

    if not has_multi_xm:
        for clean_off, z_off, z_len, _ in sample_z_blocks:
            cid = payload_to_cid.get(clean_off)
            if exists(cid):
                set_noisy_span(z_off, z_len, cid)
        return []

    z_by_cid: dict[int, list[tuple[int, int]]] = {}
    for clean_off, z_off, z_len, _ in sample_z_blocks:
        cid = payload_to_cid.get(clean_off)
        if exists(cid):
            z_by_cid.setdefault(cid, []).append((z_off, z_len))

    next_cid = start_cid
    synth_parents: list[tuple[int, int]] = []

    def alloc_synth_chunk(src_cid: int, *, mirror_col: bool = False) -> int:
        nonlocal next_cid
        new_cid = next_cid
        next_cid += 1

        attn_mat[new_cid, :] = attn_mat[src_cid, :]
        if mirror_col:
            attn_mat[:, new_cid] = attn_mat[:, src_cid]
        attn_mat[new_cid, src_cid] = False
        attn_mat[new_cid, new_cid] = attn_mat[src_cid, src_cid]
        return new_cid

    # pass 1: split prefix framing [meta][shape][som] into its own causal chunk ID
    # so every noisy candidate sees prefix framing without attending to clean payload

    for cid, entries in z_by_cid.items():
        if len(entries) > 1 and cid in prefix_spans:
            s_pre, e_pre = prefix_spans[cid]
            sample_chunk_id[s_pre:e_pre] = alloc_synth_chunk(cid, mirror_col = True)

    # pass 2: isolate each noisy candidate under its own chunk ID

    for cid, entries in z_by_cid.items():
        if len(entries) == 1:
            set_noisy_span(*entries[0], cid)
            continue

        for z_off, z_len in entries:
            cid_k = alloc_synth_chunk(cid)
            set_noisy_span(z_off, z_len, cid_k)
            synth_parents.append((cid_k, cid))

    return synth_parents

def build_chunk_stream_and_meta(
    model,
    chunk_plan: ChunkBatchPlan,
    tokens: Tensor,
    times_cond: Tensor,
    is_any_modality: Tensor,
    base_rotary_positions: Tensor,
    c_user_spans: list | tuple,
    sample_total_lens: list | tuple,
    z_blocks: list | tuple | None,
    *,
    clean_seq_len: int,
    noisy_len: int,
    clean_text_ids: Tensor | None = None,
    base_rotary_cpu: Tensor | None = None,
    rules_cpu: Tensor | None = None,
    device
) -> ChunkStreamMeta:
    batch = len(chunk_plan.chunk_metas)
    extra_chunks_per_b = _count_extra_xm_chunks(z_blocks, batch, noisy_len)
    max_chunks = max(1, max((len(m) + ex for m, ex in zip(chunk_plan.chunk_metas, extra_chunks_per_b)), default = 1))
    max_p_len = max((sum(k for _, _, k, _ in pc) for pc in chunk_plan.p_chunks), default = 0)
    total_len = clean_seq_len + noisy_len + max_p_len

    need_rot_cpu = (max_p_len > 0) or chunk_plan.has_c_learned
    if chunk_plan.has_c_learned and clean_seq_len > 0:
        tokens, base_rotary_positions, c_rot_cpu = scatter_c_learned_and_adjust_rotary(
            model, chunk_plan, tokens, base_rotary_positions, c_user_spans, z_blocks, clean_seq_len, noisy_len, device
        )
    elif need_rot_cpu and clean_seq_len > 0:
        c_rot_cpu = (
            base_rotary_cpu[:, :clean_seq_len]
            if exists(base_rotary_cpu)
            else base_rotary_positions[:, :clean_seq_len].detach().cpu()
        )
    else:
        c_rot_cpu = None

    tok_chunk_id = torch.full((batch, total_len), -1, dtype = torch.int32)
    tok_role = torch.full((batch, total_len), ROLE_PAD, dtype = torch.int32)
    tok_is_cont_frame = torch.zeros((batch, total_len), dtype = torch.bool) if model.num_experts > 1 else None
    chunk_attn_padded = torch.zeros((batch, max_chunks, max_chunks), dtype = torch.bool)
    p_rotary = torch.zeros((batch, max_p_len), dtype = torch.long) if max_p_len > 0 else None
    synth_cid_parent: list[list[tuple[int, int]]] = [[] for _ in range(batch)]

    self_rule_diag = None
    if exists(rules_cpu):
        self_rule_diag = [int(rules_cpu[i, i].item()) for i in range(rules_cpu.shape[0])]

    token_locs_all: list[list[tuple[int, int, int, ModalityKey]]] = []
    max_c_rot_end = 0
    uniform = is_uniform_chunk_layout(chunk_plan, c_user_spans, sample_total_lens, c_rot_cpu, noisy_len, z_blocks)

    for b in range(1 if uniform else batch):
        metas = chunk_plan.chunk_metas[b]
        n_b = len(metas)
        if n_b > 0:
            chunk_attn_padded[b, :n_b, :n_b] = chunk_plan.chunk_attns[b]

        chunk_rot_end = [-1] * n_b
        payload_start_to_cid: dict[int, int] = {}
        cont_prefix_span: dict[int, tuple[int, int]] = {}
        sample_token_locs: list[tuple[int, int, int, ModalityKey]] = []

        if chunk_plan.add_sos_eos and clean_seq_len > 0:
            tok_chunk_id[b, 0] = 0
            tok_role[b, 0] = ROLE_CAUSAL
            if exists(c_rot_cpu):
                chunk_rot_end[0] = int(c_rot_cpu[b, 0].item()) + 1

        if clean_seq_len > 0:
            for c_idx, cid in enumerate(chunk_plan.c_user_chunk_ids[b]):
                _, _, item_start, payload_start, item_end, payload_len = c_user_spans[b][c_idx]
                s = min(item_start, clean_seq_len)
                e = min(item_end, clean_seq_len)
                ps = min(payload_start, clean_seq_len)
                pe = min(payload_start + payload_len, clean_seq_len)

                if e <= s:
                    continue

                meta = metas[cid]
                tok_chunk_id[b, s:e] = cid
                self_rule = self_rule_diag[meta.attn_mod_id] if exists(self_rule_diag) else None

                if meta.kind == 'learned':
                    tok_role[b, s:e] = chunk_token_role('learned', self_rule, meta.not_attended)
                    sample_token_locs.append((cid, s, e, meta.token_key))
                    if exists(c_rot_cpu):
                        pw = min(model.get_learned_token_info(meta.token_key).pos_width, e - s)
                        chunk_rot_end[cid] = int(c_rot_cpu[b, s].item()) + pw
                    continue

                if meta.not_attended:
                    tok_role[b, s:e] = ROLE_PAD
                elif meta.kind == 'continuous':
                    if ps > s:
                        tok_role[b, s:ps] = ROLE_CAUSAL
                        cont_prefix_span[cid] = (s, ps)
                        if exists(tok_is_cont_frame):
                            tok_is_cont_frame[b, s:ps] = True
                    if pe > ps:
                        tok_role[b, ps:pe] = chunk_token_role('continuous', self_rule)
                    if e > pe:
                        tok_role[b, pe:e] = ROLE_SUFFIX_FRAME
                        if exists(tok_is_cont_frame):
                            tok_is_cont_frame[b, pe:e] = True
                    payload_start_to_cid[payload_start] = cid
                else:
                    tok_role[b, s:e] = chunk_token_role(meta.kind, self_rule)

                if exists(c_rot_cpu):
                    chunk_rot_end[cid] = int(c_rot_cpu[b, e - 1].item()) + 1

            if chunk_plan.add_sos_eos and sample_total_lens:
                eos_pos = sample_total_lens[b] - 1
                if 0 <= eos_pos < clean_seq_len:
                    eos_cid = n_b - 1
                    tok_chunk_id[b, eos_pos] = eos_cid
                    tok_role[b, eos_pos] = ROLE_CAUSAL
                    if exists(c_rot_cpu):
                        chunk_rot_end[eos_cid] = int(c_rot_cpu[b, eos_pos].item()) + 1

        max_c_rot_end = max(max_c_rot_end, max(chunk_rot_end, default = 0))

        if noisy_len > 0 and exists(z_blocks):
            synth_cid_parent[b] = _assign_noisy_z_blocks(
                z_blocks[b], clean_seq_len, n_b, payload_start_to_cid, cont_prefix_span,
                tok_chunk_id[b], tok_role[b], chunk_attn_padded[b],
                has_multi_xm = extra_chunks_per_b[b] > 0
            )

        if max_p_len > 0:
            p_base = clean_seq_len + noisy_len
            p_cur = 0
            row_mat = chunk_plan.chunk_attns[b]
            p_entries = []

            for cid, token_key, k_len, _ in chunk_plan.p_chunks[b]:
                ps = p_base + p_cur
                pe = ps + k_len
                tok_chunk_id[b, ps:pe] = cid
                meta = metas[cid]
                self_rule = self_rule_diag[meta.attn_mod_id] if exists(self_rule_diag) else None
                tok_role[b, ps:pe] = chunk_token_role('learned', self_rule, meta.not_attended)

                pw = model.get_learned_token_info(token_key).pos_width
                p_entries.append((cid, k_len, pw))
                sample_token_locs.append((cid, ps, pe, token_key))
                p_cur += k_len

            p_off = 0
            for (_, k_len, _), p_rot_span in zip(p_entries, resolve_p_stream_rotary(p_entries, row_mat, chunk_rot_end)):
                p_rotary[b, p_off : p_off + k_len] = p_rot_span
                p_off += k_len

        sample_token_locs.sort(key = lambda x: x[0])
        token_locs_all.append(sample_token_locs)

    if uniform:
        tok_chunk_id = tok_chunk_id[0:1].expand(batch, -1).contiguous()
        tok_role = tok_role[0:1].expand(batch, -1).contiguous()
        if exists(tok_is_cont_frame):
            tok_is_cont_frame = tok_is_cont_frame[0:1].expand(batch, -1).contiguous()
        chunk_attn_padded = chunk_attn_padded[0:1].expand(batch, -1, -1).contiguous()
        if exists(p_rotary):
            p_rotary = p_rotary[0:1].expand(batch, -1).contiguous()
        token_locs_all = [token_locs_all[0]] * batch
        synth_cid_parent = [synth_cid_parent[0]] * batch

    if max_p_len > 0:
        p_tokens = assemble_p_tokens(model, chunk_plan.p_chunks, max_p_len, tokens)
        tokens = cat((tokens, p_tokens), dim = 1)
        times_cond = cat((times_cond, times_cond.new_zeros((batch, max_p_len))), dim = 1)
        is_any_modality = cat((is_any_modality, is_any_modality.new_zeros((batch, max_p_len), dtype = torch.bool)), dim = 1)
        full_rotary = cat((base_rotary_positions, p_rotary.to(device)), dim = 1)
    else:
        full_rotary = base_rotary_positions

    tok_expert_id = tok_expert_id_cpu = None
    if model.num_experts > 1:
        mod_to_exp = model.attn_mod_to_expert
        cid_to_exp = torch.zeros((batch, max_chunks), dtype = torch.long)
        cid_is_disc = torch.zeros((batch, max_chunks), dtype = torch.bool)

        for b in range(1 if uniform else batch):
            for cid, meta in enumerate(chunk_plan.chunk_metas[b]):
                cid_to_exp[b, cid] = mod_to_exp[meta.attn_mod_id]
                cid_is_disc[b, cid] = (meta.kind == 'discrete')
            for cid_k, parent_cid in synth_cid_parent[b]:
                cid_to_exp[b, cid_k] = cid_to_exp[b, parent_cid]

        if uniform:
            cid_to_exp = cid_to_exp[0:1].expand(batch, -1)
            cid_is_disc = cid_is_disc[0:1].expand(batch, -1)

        cid_safe = tok_chunk_id.clamp_min(0).long()
        raw_exp = cid_to_exp.gather(1, cid_safe)
        tok_expert_id_cpu = torch.where((tok_chunk_id >= 0) & ~tok_is_cont_frame, raw_exp, 0)

        if exists(clean_text_ids) and clean_seq_len > 0 and model.num_discrete_modalities > 0:
            tok_expert_id = tok_expert_id_cpu.to(device)
            is_disc = cid_is_disc.gather(1, cid_safe[:, :clean_seq_len]).to(device)
            disc_exp = model._token_id_to_expert[clean_text_ids.clamp(0, model._token_id_to_expert.shape[0] - 1)]
            tok_expert_id[:, :clean_seq_len] = torch.where(is_disc, disc_exp, tok_expert_id[:, :clean_seq_len])
            tok_expert_id_cpu = None

    return ChunkStreamMeta(
        tokens, times_cond, is_any_modality, full_rotary,
        tok_chunk_id.to(device), tok_role.to(device), chunk_attn_padded.to(device),
        token_locs_all, max_p_len, max_c_rot_end, tok_expert_id, tok_expert_id_cpu
    )

def extract_learned_tokens(
    model,
    embed: Tensor,
    token_locs_all: list[list[tuple[int, int, int, ModalityKey]]]
) -> dict[ModalityKey, list[Tensor]]:
    batch = size(embed, '[b] n d')
    device = embed.device
    out: dict[ModalityKey, list[Tensor]] = {}

    for key in model.learned_token_keys:
        info = model.get_learned_token_info(key)
        k_len, head = info.num_tokens, info.head

        per_b = [[(s, e) for _, s, e, k in token_locs_all[b] if k == key] for b in range(batch)]
        counts = [len(locs) for locs in per_b]
        total = sum(counts)

        if total > 0 and all((e - s) == k_len for locs in per_b for s, e in locs):
            b_idx = rearrange(tensor([b for b, locs in enumerate(per_b) for _ in locs], device = device, dtype = torch.long), 'm -> m 1')
            pos_idx = rearrange(tensor([s for locs in per_b for s, _ in locs], device = device, dtype = torch.long), 'm -> m 1') + torch.arange(k_len, device = device)
            gathered = embed[b_idx, pos_idx]
            if exists(head):
                gathered = head(gathered)
            out[key] = list(gathered.split(counts, dim = 0))
            continue

        tail_shape = tuple(head(embed.new_empty((0, k_len, model.dim))).shape[1:]) if exists(head) else (k_len, model.dim)

        if total == 0:
            out[key] = [embed.new_empty((0, *tail_shape)) for _ in range(batch)]
            continue

        per_sample = []
        for b, locs in enumerate(per_b):
            if not locs:
                per_sample.append(embed.new_empty((0, *tail_shape)))
                continue
            slices = [
                embed[b, s:e] if (e - s) == k_len else pad_right_at_dim_to(embed[b, s:e], k_len, dim = 0)
                for s, e in locs
            ]
            t = stack(slices)
            if exists(head):
                t = head(t)
            per_sample.append(t)

        out[key] = per_sample

    return out
