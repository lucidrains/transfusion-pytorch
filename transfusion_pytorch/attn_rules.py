from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor, tensor, is_tensor, cat, stack

from einops import rearrange, repeat

from torch_einops_utils import pad_right_at_dim_to
from torch_einops_utils.shape import default, exists, shape, size

# modality-to-modality attention levels

ATTN_NONE = 0
ATTN_SELF = 1
ATTN_CAUSAL = 2
ATTN_BLOCK_CAUSAL = 3
ATTN_FULL = 4

# per-token roles in the assembled [C || Z || P] sequence

ROLE_PAD = 0
ROLE_CAUSAL = 1        # causal text, discrete tokens, causal continuous payload, causal learned tokens
ROLE_BIDIR = 2         # bidirectional clean payload (continuous payload, learned token blocks)
ROLE_PREFIX_FRAME = 3  # prefix framing ([meta][shape][som]) - causal within chunk, visible to own noisy Z block
ROLE_SUFFIX_FRAME = 4  # suffix framing ([eom], [eod]) - causal within chunk, hidden from own noisy Z block
ROLE_NOISY = 5         # bidirectional noisy flow-matching copy in Z (when block_causal = True)
ROLE_NOISY_CAUSAL = 6  # causal noisy flow-matching copy in Z (when block_causal = True, self_attn = 'causal')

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

SPEC_FIELDS = (
    'attend_to', 'ignore', 'attend_chunks', 'ignore_chunks',
    'attended_by', 'cross_attn', 'attend_without_pos', 'pos_width'
)

NoPosMode = Literal['none', 'from', 'to', 'both']
NO_POS_MODES: tuple[NoPosMode, ...] = ('none', 'from', 'to', 'both')

def parse_attend_without_pos(value: bool | NoPosMode, label: str = '`attend_without_pos`') -> NoPosMode:
    if isinstance(value, bool):
        return 'both' if value else 'none'
    assert isinstance(value, str) and value in NO_POS_MODES, (
        f'{label} must be a bool or one of {NO_POS_MODES}, received {value!r}'
    )
    return value

def no_pos_flags(mode: NoPosMode) -> tuple[bool, bool]:
    # (no_pos_query: attending from this token, no_pos_key: attending to this token)
    return mode in ('from', 'both'), mode in ('to', 'both')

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
    attend_without_pos: bool | NoPosMode | None = None
    pos_width: int | None = None

    def __post_init__(self):
        assert exists(self.item), 'Chunk `item` cannot be None'
        assert not isinstance(self.item, Chunk), (
            'nested `Chunk(Chunk(...))` is not supported; combine attributes into a single `Chunk`'
        )
        if exists(self.tag):
            assert isinstance(self.tag, str) and len(self.tag) > 0, (
                f'Chunk `tag` must be a non-empty string, received {self.tag!r}'
            )
        if exists(self.cross_attn):
            parse_cross_attn(self.cross_attn)
        if exists(self.attend_without_pos):
            self.attend_without_pos = parse_attend_without_pos(self.attend_without_pos, 'Chunk `attend_without_pos`')
        if exists(self.pos_width):
            assert isinstance(self.pos_width, int) and not isinstance(self.pos_width, bool) and self.pos_width >= 0, (
                f'Chunk `pos_width` must be a non-negative int, received {self.pos_width!r}'
            )
        if exists(self.loss_weight):
            if isinstance(self.loss_weight, (int, float)) and not isinstance(self.loss_weight, bool):
                val = float(self.loss_weight)
                assert math.isfinite(val) and val >= 0., f'Chunk `loss_weight` must be finite and >= 0, received {self.loss_weight!r}'
            has_inner_lw = isinstance(self.item, tuple) and (
                (len(self.item) == 3 and is_key(self.item[0]) and exists(self.item[2]))
                or (len(self.item) == 2 and is_tensor(self.item[0]) and exists(self.item[1]))
            )
            assert not has_inner_lw, 'do not specify `loss_weight` on both `Chunk` and its inner item; set it in one place only'

@dataclass
class ChunkAttnSpec:
    attend_to: ModalitySelector | None = None
    ignore: ModalityKey | tuple[ModalityKey, ...] | list[ModalityKey] | set[ModalityKey] | None = None
    attend_chunks: ChunkSelector | None = None
    ignore_chunks: ChunkSelector | None = None
    attended_by: ModalitySelector | None = None
    cross_attn: Literal['causal', 'full'] | None = None
    attend_without_pos: NoPosMode | None = None
    pos_width: int | None = None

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
    no_pos_queries: Tensor | None = None
    no_pos_queries_cpu: Tensor | None = None
    no_pos_keys: Tensor | None = None
    no_pos_keys_cpu: Tensor | None = None
    has_wide_p: bool = False

# item unwrapping & learned token block detection

def chunk_to_spec(chunk: Chunk | None) -> ChunkAttnSpec | None:
    if not exists(chunk):
        return None
    spec = ChunkAttnSpec(**{f: getattr(chunk, f, None) for f in SPEC_FIELDS})
    return None if spec.is_empty() else spec

def resolve_learned_loss_weight(outer: Chunk | None, inner: Any, key: ModalityKey) -> bool | None:
    inner_lw = inner[2] if (isinstance(inner, tuple) and len(inner) == 3) else None
    eff_lw = outer.loss_weight if (exists(outer) and exists(outer.loss_weight)) else inner_lw
    if exists(eff_lw):
        assert isinstance(eff_lw, bool), (
            f'learned token block {key!r} does not support non-boolean loss_weight (received {eff_lw!r}); '
            f'only None, True, or False (not attended) are valid'
        )
    return eff_lw

def parse_learned_item(model, item) -> tuple[bool, ModalityKey | None, Tensor | None]:
    learned_info = model._learned_token_info

    if isinstance(item, str):
        assert item in learned_info, f'bare string {item!r} is not a registered learned token block (registered: {model.learned_token_keys})'
        return True, item, None

    if isinstance(item, tuple) and len(item) == 1 and is_key(item[0]):
        assert item[0] in learned_info, f'1-tuple {item!r} is not a registered learned token block (registered: {model.learned_token_keys})'
        return True, item[0], None

    if isinstance(item, tuple) and len(item) in (2, 3) and is_key(item[0]) and item[0] in learned_info:
        if len(item) == 3 and exists(item[2]):
            assert isinstance(item[2], bool), (
                f'learned token block {item[0]!r} does not support non-boolean loss_weight (received {item[2]!r}); '
                f'only None, True, or False (not attended) are valid'
            )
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

        assert exists(key_to_id), '`key_to_id` is required when `attended_by` specifies modality keys'
        ids = resolve_key_ids(att_by, key_to_id, 'attended_by')
        return any(mod_kinds[q] != 'learned' for q in ids)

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
) -> tuple[Tensor, Tensor, tuple[int, ...]]:
    num_mods = len(mod_keys)
    key_to_id = {k: i for i, k in enumerate(mod_keys)}
    default_rules = build_default_modality_rules(mod_kinds)
    all_ids = set(range(num_mods))

    cross_levels = []
    self_rules = []

    q_mask = torch.zeros((num_mods, num_mods), dtype = torch.bool)
    k_mask = torch.zeros((num_mods, num_mods), dtype = torch.bool)

    for i, (kind, cfg) in enumerate(zip(mod_kinds, mod_configs)):
        if not exists(cfg):
            cross_levels.append(ATTN_CAUSAL)
            self_rules.append(ATTN_CAUSAL)
            q_mask[i] = True
            k_mask[i] = True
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

    diag = torch.eye(num_mods, dtype = torch.bool)
    cross_col = rearrange(tensor(cross_levels, dtype = torch.long), 'q -> q 1')
    self_col = rearrange(tensor(self_rules, dtype = torch.long), 'q -> q 1')

    cross_rules = torch.where(q_mask & k_mask.T, cross_col, ATTN_NONE)
    rules = torch.where(diag, self_col, cross_rules)

    if exists(attn_rules):
        rules = apply_attn_rules_override(rules, attn_rules, key_to_id, default_rules)

    return rules, default_rules, tuple(cross_levels)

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

        all_mod_ids = set(range(num_mods))

        def mod_in(ids: set[int]) -> Tensor:
            return tensor([m.attn_mod_id in ids for m in chunk_metas], dtype = torch.bool)

        for i, meta in enumerate(chunk_metas):
            if not exists(meta.spec) or not exists(meta.spec.attended_by):
                continue

            has_col_override[i] = True
            can_reach = (cross_lvl == ATTN_FULL) | (causal[:, i] & (cross_lvl == ATTN_CAUSAL))
            perm = mod_in(select_modality_ids(meta.spec.attended_by, all_mod_ids, key_to_id, 'attended_by'))
            col_allowed[:, i] = perm
            mat[:, i] = torch.where(same[:, i], mat[:, i], perm & can_reach)

        for i, meta in enumerate(chunk_metas):
            spec = meta.spec
            if not exists(spec) or spec.is_empty():
                continue

            lvl_i = int(cross_lvl[i].item())
            reachable = torch.zeros(n, dtype = torch.bool) if lvl_i == ATTN_NONE else (torch.ones(n, dtype = torch.bool) if lvl_i == ATTN_FULL else causal[i])

            if exists(spec.attend_to):
                perm = mod_in(select_modality_ids(spec.attend_to, all_mod_ids, key_to_id, 'attend_to'))
                row = reachable & col_allowed[i] & perm
                if is_all(spec.attend_to):
                    row = row & ~default_hidden
                mat[i] = torch.where(same[i], mat[i], row)
            elif exists(spec.cross_attn):
                allow_k = torch.where(has_col_override, col_allowed[i], pair_rules[i] != ATTN_NONE)
                mat[i] = torch.where(same[i], mat[i], torch.where(allow_k, reachable, False))

            if exists(spec.ignore):
                mat[i] &= same[i] | ~mod_in(resolve_key_ids(spec.ignore, key_to_id, 'ignore'))

            if exists(spec.attend_chunks):
                sel = resolve_chunk_selector(spec.attend_chunks, num_user, user_tags, 'attend_chunks')
                mat[i] = same[i] & mat[i]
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
    q_noisy = (qr == ROLE_NOISY) | (qr == ROLE_NOISY_CAUSAL)
    k_noisy = (kr == ROLE_NOISY) | (kr == ROLE_NOISY_CAUSAL)
    same_chunk = qi == kj

    intra_clean = (((qr == ROLE_BIDIR) & (kr == ROLE_BIDIR)) | (k_pos <= q_pos)) & cross_allow
    clean_allow = (~k_noisy) & torch.where(same_chunk, intra_clean, cross_allow)
    intra_noisy = same_chunk & cross_allow & ((qr == ROLE_NOISY) | (k_pos <= q_pos))
    noisy_allow = torch.where(k_noisy, intra_noisy, torch.where(same_chunk, (kr == ROLE_PREFIX_FRAME) & cross_allow, cross_allow))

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

def chunk_attend_without_pos(meta: ChunkMeta, mod_without_pos: tuple[NoPosMode, ...]) -> NoPosMode:
    if exists(meta.spec) and exists(meta.spec.attend_without_pos):
        return meta.spec.attend_without_pos
    return mod_without_pos[meta.attn_mod_id]

def chunk_no_pos_flags(meta: ChunkMeta, mod_without_pos: tuple[NoPosMode, ...]) -> tuple[bool, bool]:
    return no_pos_flags(chunk_attend_without_pos(meta, mod_without_pos))

def chunk_needs_no_pos_k(
    meta: ChunkMeta,
    cid: int,
    chunk_attn: Tensor,
    mod_without_pos: tuple[NoPosMode, ...]
) -> bool:
    if meta.kind != 'learned' or meta.not_attended:
        return False
    no_pos_q, no_pos_k = chunk_no_pos_flags(meta, mod_without_pos)
    if not no_pos_k:
        return False
    if not meta.in_p_stream:
        return True
    other_attends = int(chunk_attn[:, cid].sum().item()) > int(bool(chunk_attn[cid, cid].item()))
    return other_attends or not no_pos_q

def validate_learned_pos_width(pos_width: int, num_tokens: int, label: str = 'learned token block') -> int:
    assert isinstance(pos_width, int) and not isinstance(pos_width, bool) and pos_width in (0, 1, num_tokens), (
        f'{label} `pos_width` must be 0, 1, or num_learned_tokens ({num_tokens}), received {pos_width!r}'
    )
    return pos_width

def validate_non_learned_chunk_spec(spec: ChunkAttnSpec | None) -> None:
    if not exists(spec):
        return
    assert not exists(spec.pos_width), 'Chunk `pos_width` is only supported on learned token blocks'
    assert not exists(spec.attend_without_pos), 'Chunk `attend_without_pos` is only supported on learned token blocks'

def sort_p_chunks_by_pos(p_chunks: list, metas: list[ChunkMeta], mod_without_pos: tuple[NoPosMode, ...]) -> list:
    if len(p_chunks) <= 1:
        return p_chunks
    return sorted(p_chunks, key = lambda item: chunk_no_pos_flags(metas[item[0]], mod_without_pos)[0])

def chunk_pos_width(meta: ChunkMeta, model) -> int:
    info = model.get_learned_token_info(meta.token_key)
    if exists(meta.spec) and exists(meta.spec.pos_width):
        return validate_learned_pos_width(meta.spec.pos_width, info.num_tokens, f'Chunk {meta.token_key!r}')
    return info.pos_width

def p_stream_pos_shifts(metas: list[ChunkMeta], model) -> list[int]:
    cum, shifts = 0, []
    for meta in metas:
        shifts.append(cum)
        if meta.in_p_stream and not meta.not_attended:
            cum += chunk_pos_width(meta, model)
    return shifts

def assign_wide_p_starts(metas: list[ChunkMeta], chunk_rot_end: list[int], model) -> tuple[dict[int, int], int]:
    fixed_starts: dict[int, int] = {}
    cursor = 0
    for cid, meta in enumerate(metas):
        if chunk_rot_end[cid] >= 0:
            cursor = max(cursor, chunk_rot_end[cid])
        elif meta.in_p_stream and not meta.not_attended and (pw := chunk_pos_width(meta, model)) > 0:
            fixed_starts[cid] = cursor
            cursor += pw
            chunk_rot_end[cid] = cursor
    return fixed_starts, cursor

def sync_noisy_rotary(rot_row: Tensor, sample_z_blocks, clean_seq_len: int) -> None:
    for clean_off, z_off, z_len, _ in sample_z_blocks:
        if clean_off < clean_seq_len:
            rot_val = rot_row[clean_off]
        elif clean_off > 0:
            rot_val = rot_row[clean_off - 1] + 1
        else:
            rot_val = 0
        rot_row[clean_seq_len + z_off : clean_seq_len + z_off + z_len] = rot_val

def learned_rotary_span(start_rot: int, num_tokens: int, pos_width: int, device = None) -> Tensor:
    if pos_width == num_tokens and num_tokens > 1:
        return torch.arange(start_rot, start_rot + num_tokens, device = device, dtype = torch.long)
    return torch.full((num_tokens,), start_rot, device = device, dtype = torch.long)

def resolve_p_stream_rotary(
    p_entries: list[tuple[int, int, int]],
    row_mat: Tensor,
    chunk_rot_ends: list[int],
    device = None,
    fixed_starts: dict[int, int] | None = None
) -> list[Tensor]:
    # fixed-point resolution of p-stream rotary positions (breaks mutual p-to-p cycles symmetrically via SCC)
    # p-stream chunks with explicit pos_width > 0 occupy their carved-out sequence slot in `fixed_starts`
    if not p_entries:
        return []

    num_p = len(p_entries)
    p_cids = [cid for cid, _, _ in p_entries]
    row_lists = [row_mat[cid].tolist() for cid in p_cids]

    if num_p > 1:
        reach = [sum((1 << b) for b in range(num_p) if row_lists[a][p_cids[b]]) for a in range(num_p)]
        for k in range(num_p):
            bit_k = 1 << k
            for a in range(num_p):
                if reach[a] & bit_k:
                    reach[a] |= reach[k]

        for a in range(num_p):
            bit_a = 1 << a
            for b in range(num_p):
                if b != a and (reach[a] & (1 << b)) and (reach[b] & bit_a):
                    row_lists[a][p_cids[b]] = False

    fixed = default(fixed_starts, {})
    spans: list[Tensor | None] = [None] * num_p
    for i, (cid, k_len, pw) in enumerate(p_entries):
        if cid in fixed:
            rot_p = fixed[cid]
            chunk_rot_ends[cid] = rot_p + pw
            spans[i] = learned_rotary_span(rot_p, k_len, pw, device = device)

    for _ in range(num_p):
        changed = False
        for i, (cid, k_len, pw) in enumerate(p_entries):
            if cid in fixed:
                continue
            rot_p = max(
                (re for j, (allowed, re) in enumerate(zip(row_lists[i], chunk_rot_ends)) if j != cid and allowed and re >= 0),
                default = 0
            )
            rot_end = rot_p + pw
            if not exists(spans[i]) or rot_end != chunk_rot_ends[cid]:
                chunk_rot_ends[cid] = rot_end
                spans[i] = learned_rotary_span(rot_p, k_len, pw, device = device)
                changed = True
        if not changed:
            break
    return spans

def chunk_attn_mask_mod(tok_chunk_id: Tensor, tok_role: Tensor, chunk_attn: Tensor, q_offset: int = 0):
    has_chunks = chunk_attn.shape[1] > 0

    def mask_mod(b, h, q_idx, kv_idx):
        q_g = q_idx + q_offset
        qi, kj = tok_chunk_id[b, q_g], tok_chunk_id[b, kv_idx]
        qr, kr = tok_role[b, q_g], tok_role[b, kv_idx]
        if has_chunks:
            cross_allow = chunk_attn[b, qi.clamp_min(0), kj.clamp_min(0)].bool()
        else:
            cross_allow = torch.zeros_like(qi, dtype = torch.bool)
        return eval_chunk_mask(qi, kj, qr, kr, q_g, kv_idx, cross_allow)

    return mask_mod

def _eval_chunk_mask_rows(
    tok_chunk_id: Tensor,
    tok_role: Tensor,
    chunk_attn: Tensor,
    qi: Tensor,
    qr: Tensor,
    q_pos: Tensor
) -> Tensor:
    batch, kv_len = shape(tok_chunk_id, 'b j')
    device = tok_chunk_id.device
    kj = rearrange(tok_chunk_id, 'b j -> b 1 j')
    kr = rearrange(tok_role, 'b j -> b 1 j')
    k_pos = rearrange(torch.arange(kv_len, device = device), 'j -> 1 1 j')

    if chunk_attn.shape[1] == 0:
        cross_allow = torch.zeros((batch, qi.shape[1], kv_len), device = device, dtype = torch.bool)
    else:
        batch_idx = rearrange(torch.arange(batch, device = device), 'b -> b 1 1')
        cross_allow = chunk_attn[batch_idx, qi.clamp_min(0), kj.clamp_min(0)].bool()
    return eval_chunk_mask(qi, kj, qr, kr, q_pos, k_pos, cross_allow)

def build_chunk_gathered_attn_mask(
    tok_chunk_id: Tensor,
    tok_role: Tensor,
    chunk_attn: Tensor,
    q_pos: Tensor
) -> Tensor:
    batch, kv_len = shape(tok_chunk_id, 'b j')
    q_len = q_pos.shape[1]
    if q_len == 0 or kv_len == 0:
        return torch.empty((batch, q_len, kv_len), device = tok_chunk_id.device, dtype = torch.bool)

    q_safe = q_pos.clamp(0, kv_len - 1)
    return _eval_chunk_mask_rows(
        tok_chunk_id, tok_role, chunk_attn,
        rearrange(tok_chunk_id.gather(1, q_safe), 'b i -> b i 1'),
        rearrange(tok_role.gather(1, q_safe), 'b i -> b i 1'),
        rearrange(q_safe, 'b i -> b i 1')
    )

def build_chunk_gathered_key_attn_mask(
    tok_chunk_id: Tensor,
    tok_role: Tensor,
    chunk_attn: Tensor,
    k_pos: Tensor,
    q_offset: int = 0,
    q_len: int | None = None
) -> Tensor:
    batch, kv_len = shape(tok_chunk_id, 'b j')
    q_len = default(q_len, kv_len - q_offset)
    k_len = k_pos.shape[1]
    device = tok_chunk_id.device
    if q_len == 0 or k_len == 0 or kv_len == 0:
        return torch.empty((batch, q_len, k_len), device = device, dtype = torch.bool)

    k_safe = k_pos.clamp(0, kv_len - 1)
    qi = rearrange(tok_chunk_id[:, q_offset : q_offset + q_len], 'b i -> b i 1')
    qr = rearrange(tok_role[:, q_offset : q_offset + q_len], 'b i -> b i 1')
    kj = rearrange(tok_chunk_id.gather(1, k_safe), 'b j -> b 1 j')
    kr = rearrange(tok_role.gather(1, k_safe), 'b j -> b 1 j')
    q_idx = rearrange(torch.arange(q_offset, q_offset + q_len, device = device), 'i -> 1 i 1')
    k_idx = rearrange(k_safe, 'b j -> b 1 j')

    if chunk_attn.shape[1] == 0:
        cross_allow = torch.zeros((batch, q_len, k_len), device = device, dtype = torch.bool)
    else:
        batch_idx = rearrange(torch.arange(batch, device = device), 'b -> b 1 1')
        cross_allow = chunk_attn[batch_idx, qi.clamp_min(0), kj.clamp_min(0)].bool()
    return eval_chunk_mask(qi, kj, qr, kr, q_idx, k_idx, cross_allow)

def build_chunk_dense_attn_mask(
    tok_chunk_id: Tensor,
    tok_role: Tensor,
    chunk_attn: Tensor,
    q_offset: int = 0
) -> Tensor:
    batch, kv_len = shape(tok_chunk_id, 'b j')
    assert 0 <= q_offset <= kv_len, f'q_offset={q_offset} out of range for kv_len={kv_len}'
    q_len = kv_len - q_offset
    if q_len == 0 or kv_len == 0:
        return torch.empty((batch, q_len, kv_len), device = tok_chunk_id.device, dtype = torch.bool)

    return _eval_chunk_mask_rows(
        tok_chunk_id, tok_role, chunk_attn,
        rearrange(tok_chunk_id[:, q_offset:], 'b i -> b i 1'),
        rearrange(tok_role[:, q_offset:], 'b i -> b i 1'),
        rearrange(torch.arange(q_offset, kv_len, device = tok_chunk_id.device), 'i -> 1 i 1')
    )

# batch chunk planning, [C || Z || P] stream assembly & learned token block extraction

def _freeze_spec_value(v):
    if not exists(v) or isinstance(v, (bool, int, str)):
        return (type(v), v)

    if isinstance(v, slice):
        return (slice, v.start, v.stop, v.step)

    if isinstance(v, (tuple, list)):
        frozen = tuple(_freeze_spec_value(el) for el in v)
        return (tuple, frozen) if all(exists(x) for x in frozen) else None

    if isinstance(v, (set, frozenset)):
        frozen = tuple(_freeze_spec_value(el) for el in v)
        return (frozenset, frozenset(frozen)) if all(exists(x) for x in frozen) else None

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

def compute_learned_attended(metas: list[ChunkMeta], chunk_attn: Tensor) -> dict[int, bool]:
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

def build_chunk_meta(model, parsed: UnwrappedChunkItem, info, user_chunk_idx: int | None, not_attended: bool) -> ChunkMeta:
    if parsed.is_learned:
        return ChunkMeta(
            attn_mod_id = model.attn_mod_key_to_id[parsed.token_key], kind = 'learned',
            tag = parsed.tag, spec = parsed.spec, not_attended = not_attended,
            token_key = parsed.token_key, token_embed = parsed.token_embed, user_chunk_idx = user_chunk_idx
        )
    kind, _, target = info[:3]
    return ChunkMeta(
        attn_mod_id = model._attn_mod_id(kind, target), kind = kind,
        tag = parsed.tag, spec = parsed.spec, not_attended = not_attended, user_chunk_idx = user_chunk_idx
    )

def prepare_chunk_batch(
    model,
    modalities: list[list[Any]],
    *,
    rules_cpu: Tensor,
    add_sos_eos: bool,
    add_sos_only: bool,
    chunk_attn_mask = None,
    normalize_item_spec_fn = None,
    pre_framed: bool = False
) -> tuple[ChunkBatchPlan, list[list[Any]]]:
    user_masks = normalize_chunk_attn_masks(chunk_attn_mask, len(modalities))
    metas_all, attns_all, c_modalities, c_cids_all, p_chunks_all, c_learned_all = ([] for _ in range(6))

    has_any_c = add_sos_eos or add_sos_only
    has_c_learned = has_p_learned = False
    model_attn_cache = getattr(model, '_sample_chunk_attn_cache', None)
    if not isinstance(model_attn_cache, dict):
        model_attn_cache = {}
        model._sample_chunk_attn_cache = model_attn_cache
    rules_key = tuple(rules_cpu.reshape(-1).tolist())

    def parse_non_learned(p):
        inner = attach_loss_weight(p.inner, p.outer.loss_weight) if (exists(p.outer) and exists(p.outer.loss_weight)) else p.inner
        kind, raw_t, target, lw = model.parse_item(inner)
        return inner, kind, raw_t, target, normalize_item_spec_fn(lw)[1]

    for b, sample in enumerate(modalities):
        metas: list[ChunkMeta] = [ChunkMeta(attn_mod_id = 0, kind = 'sos')] if (add_sos_eos or add_sos_only) else []
        c_items_by_cid: dict[int, list[Any]] = {}
        spec_keys: list[Any] = []
        cacheable = not exists(user_masks[b])

        parsed_items = [unwrap_chunk_item(model, raw_item) for raw_item in sample]
        parsed_nl = [None if p.is_learned else parse_non_learned(p) for p in parsed_items]
        pf = (
            scan_preframed_items(
                model, parsed_items, [None if not exists(x) else x[1:] for x in parsed_nl],
                allow_trailing_open = True, keep_empty_text = exists(user_masks[b])
            )
            if pre_framed else None
        )

        next_u = 0
        for idx, (p, info) in enumerate(zip(parsed_items, parsed_nl)):
            if exists(pf) and idx in pf.drop_empty:
                continue

            if cacheable:
                sk = _spec_cache_key(p.spec)
                if sk is False:
                    cacheable = False
                else:
                    spec_keys.append((p.tag, sk))
            cid = len(metas)

            if p.is_learned:
                eff_lw = resolve_learned_loss_weight(p.outer, p.inner, p.token_key)
                not_att = normalize_item_spec_fn(eff_lw)[1] if (exists(eff_lw) and exists(normalize_item_spec_fn)) else False
                meta = build_chunk_meta(model, p, None, next_u, not_att)
                chunk_pos_width(meta, model)
                metas.append(meta)
                next_u += 1
                continue

            validate_non_learned_chunk_spec(p.spec)

            inner_lw, kind, _, _, not_att = info

            if pre_framed and idx == 0 and not (add_sos_eos or add_sos_only) and kind == 'text' and not (exists(p.spec) or exists(p.tag) or not_att):
                rem_t = pf.text_slices[0]
                if rem_t.numel() == 1 and int(rem_t[0].item()) in (model.sos_id, model.null_text_id):
                    metas.append(ChunkMeta(attn_mod_id = 0, kind = 'sos'))
                    c_items_by_cid[cid] = [rem_t]
                    continue

            metas.append(build_chunk_meta(model, p, info[1:], next_u, not_att))
            next_u += 1

            if exists(pf) and kind == 'text' and idx in pf.stripped:
                t_val = pf.text_slices[idx]
                c_items_by_cid[cid] = [(t_val, False) if not_att else t_val]
            elif exists(pf) and (idx in pf.pref_frames or idx in pf.suff_frames):
                parts = []
                if idx in pf.pref_frames:
                    parts.append((pf.pref_frames[idx], False) if not_att else pf.pref_frames[idx])
                parts.append(inner_lw)
                if idx in pf.suff_frames:
                    parts.append((pf.suff_frames[idx], False) if not_att else pf.suff_frames[idx])
                c_items_by_cid[cid] = parts
            else:
                c_items_by_cid[cid] = [inner_lw]

        if exists(pf) and exists(pf.trailing_open):
            tail_cid = len(metas)
            metas.append(ChunkMeta(attn_mod_id = pf.trailing_open[1], kind = 'forced'))
            c_items_by_cid[tail_cid] = [pf.trailing_open[0]]

        if add_sos_eos:
            metas.append(ChunkMeta(attn_mod_id = 0, kind = 'eos'))

        cache_key = (
            rules_key,
            tuple((m.attn_mod_id, m.kind, m.not_attended, exists(m.user_chunk_idx)) for m in metas),
            tuple(spec_keys)
        ) if cacheable else None
        cached = model_attn_cache.get(cache_key) if cacheable else None

        if exists(cached):
            chunk_attn, learned_attended = cached
        else:
            with torch.inference_mode(False), torch.no_grad():
                chunk_attn = build_sample_chunk_attn(
                    metas, rules_cpu, model.attn_mod_key_to_id, model._attn_cross_levels, user_chunk_mask = user_masks[b]
                )
            learned_attended = compute_learned_attended(metas, chunk_attn)
            if cacheable:
                if len(model_attn_cache) >= 64:
                    model_attn_cache.pop(next(iter(model_attn_cache)))
                model_attn_cache[cache_key] = (chunk_attn, learned_attended)

        # partition learned token blocks into non-attended P stream vs attendable C stream

        c_sample = [tensor([model.sos_id], dtype = torch.long)] if add_sos_only else []
        c_cids = [0] if add_sos_only else []
        p_sample, c_learned_sample = [], []

        for cid, meta in enumerate(metas):
            if meta.kind in ('sos', 'eos') and cid not in c_items_by_cid:
                continue

            if meta.kind == 'learned':
                info = model.get_learned_token_info(meta.token_key)
                is_c_learned = learned_attended[cid] or (
                    pre_framed
                    and not meta.not_attended
                    and is_learned_attended_by_rules(meta.spec, meta.attn_mod_id, model.attn_mod_kinds, rules_cpu, key_to_id = model.attn_mod_key_to_id)
                )

                if not is_c_learned:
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
            for item_part in c_items_by_cid[cid]:
                c_sample.append(item_part)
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

        for c_idx, cid, token_key, _, custom_embed in learned_items:
            _, _, item_start, _, item_end, _ = c_user_spans[b][c_idx]
            s, e = min(item_start, clean_seq_len), min(item_end, clean_seq_len)
            if e <= s:
                continue

            span_len = e - s
            pw = min(chunk_pos_width(chunk_plan.chunk_metas[b][cid], model), span_len)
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
            sync_noisy_rotary(rot_cpu[b], z_blocks[b], clean_seq_len)

    return tokens, rot_cpu.to(device), rot_cpu

def _same_span_layout(a, b) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] and x[2:] == y[2:] for x, y in zip(a, b))

def prefix_frame_len(ids: list[int], end: int, start: int, open_id: int, meta_id: int) -> int:
    # length of ([meta] [char...])? [open_id] ending at `end` within `[start, end)`
    if end <= start or ids[end - 1] != open_id:
        return 0
    k = end - 2
    while k >= start and meta_id < ids[k] <= meta_id + 128:
        k -= 1
    return (end - k) if (k >= start and ids[k] == meta_id) else 1

class PreframedScan(NamedTuple):
    text_slices: dict[int, Tensor]
    pref_frames: dict[int, Tensor]
    suff_frames: dict[int, Tensor]
    trailing_open: tuple[Tensor, int] | None
    stripped: set[int]
    drop_empty: set[int]

def scan_preframed_items(
    model,
    parsed_items: list,
    item_info: list,
    *,
    allow_trailing_open: bool,
    keep_empty_text: bool
) -> PreframedScan:
    # item_info[idx] is None for learned items, else (kind, raw_tensor, target, not_attended)
    text_slices = {idx: info[1].reshape(-1) for idx, info in enumerate(item_info) if exists(info) and info[0] == 'text'}
    pref_frames: dict[int, Tensor] = {}
    suff_frames: dict[int, Tensor] = {}
    stripped: set[int] = set()

    def can_strip(t_idx: int, expect_not_att: bool = False) -> bool:
        return t_idx in text_slices and not exists(parsed_items[t_idx].spec) and item_info[t_idx][3] == expect_not_att

    for idx, info in enumerate(item_info):
        if not exists(info) or info[0] not in ('continuous', 'discrete'):
            continue
        kind, _, target, mod_not_att = info
        open_id, close_id = (model.som_ids[target], model.eom_ids[target]) if kind == 'continuous' else (model.sod_ids[target], model.eod_ids[target])

        if can_strip(idx - 1, mod_not_att):
            prev_t = text_slices[idx - 1]
            if prev_t.numel() > 0 and int(prev_t[-1].item()) == open_id:
                prev_ids = prev_t.detach().cpu().tolist()
                flen = prefix_frame_len(prev_ids, len(prev_ids), 0, open_id, model.meta_id)
                if flen > 0:
                    pref_frames[idx] = prev_t[-flen:]
                    text_slices[idx - 1] = prev_t[:-flen]
                    stripped.add(idx - 1)

        if can_strip(idx + 1, mod_not_att):
            next_t = text_slices[idx + 1]
            if next_t.numel() > 0 and int(next_t[0].item()) == close_id:
                suff_frames[idx] = next_t[:1]
                text_slices[idx + 1] = next_t[1:]
                stripped.add(idx + 1)

    trailing_open = None
    if allow_trailing_open and parsed_items:
        last_idx = len(parsed_items) - 1
        if can_strip(last_idx) and text_slices[last_idx].numel() > 0:
            last_t = text_slices[last_idx]
            tail_tok = int(last_t[-1].item())
            open_mod_id = (
                model._attn_mod_id('continuous', model.som_ids.index(tail_tok)) if tail_tok in model.som_ids else
                model._attn_mod_id('discrete', model.sod_id_to_key[tail_tok]) if tail_tok in model.sod_id_to_key else
                None
            )
            if exists(open_mod_id):
                ids_list = last_t.detach().cpu().tolist()
                flen = prefix_frame_len(ids_list, len(ids_list), 0, tail_tok, model.meta_id)
                if flen > 0:
                    text_slices[last_idx] = last_t[:-flen]
                    trailing_open = (last_t[-flen:], open_mod_id)
                    stripped.add(last_idx)

    drop_empty = {
        idx for idx in stripped
        if not keep_empty_text and text_slices[idx].numel() == 0 and not exists(parsed_items[idx].tag)
    }
    return PreframedScan(text_slices, pref_frames, suff_frames, trailing_open, stripped, drop_empty)

def is_uniform_chunk_layout(chunk_plan: ChunkBatchPlan, c_user_spans, sample_total_lens, c_rot_cpu, noisy_len: int, z_blocks) -> bool:
    batch = len(chunk_plan.chunk_metas)
    if batch <= 1 or chunk_plan.has_c_learned:
        return False

    if noisy_len > 0 and exists(z_blocks) and not all(z_blocks[b] == z_blocks[0] for b in range(1, batch)):
        return False

    spec_key = lambda m: (m.spec.attend_without_pos, m.spec.pos_width) if exists(m.spec) else (None, None)

    return (
        all(chunk_plan.chunk_attns[b] is chunk_plan.chunk_attns[0] for b in range(1, batch))
        and all(chunk_plan.c_user_chunk_ids[b] == chunk_plan.c_user_chunk_ids[0] for b in range(1, batch))
        and all(_same_span_layout(c_user_spans[b], c_user_spans[0]) for b in range(1, batch))
        and (not chunk_plan.add_sos_eos or not sample_total_lens or all(length == sample_total_lens[0] for length in sample_total_lens[1:]))
        and (not exists(c_rot_cpu) or bool((c_rot_cpu == c_rot_cpu[0:1]).all().item()))
        and all(
            len(chunk_plan.chunk_metas[b]) == len(chunk_plan.chunk_metas[0])
            and all(spec_key(ma) == spec_key(mb) for ma, mb in zip(chunk_plan.chunk_metas[0], chunk_plan.chunk_metas[b]))
            for b in range(1, batch)
        )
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
    causal_cids: set[int],
    sample_chunk_id: Tensor,
    sample_role: Tensor,
    attn_mat: Tensor,
    *,
    has_multi_xm: bool
) -> list[tuple[int, int]]:
    def set_noisy_span(z_off: int, z_len: int, target_cid: int, src_cid: int):
        zs = clean_seq_len + z_off
        sample_chunk_id[zs : zs + z_len] = target_cid
        sample_role[zs : zs + z_len] = ROLE_NOISY_CAUSAL if src_cid in causal_cids else ROLE_NOISY

    if not has_multi_xm:
        for clean_off, z_off, z_len, _ in sample_z_blocks:
            cid = payload_to_cid.get(clean_off)
            if exists(cid):
                set_noisy_span(z_off, z_len, cid, cid)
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

    # pass 1: split prefix framing [meta][shape][som] into its own chunk ID
    # so every noisy candidate sees prefix framing without attending to clean payload

    for cid, entries in z_by_cid.items():
        if len(entries) > 1 and cid in prefix_spans:
            s_pre, e_pre = prefix_spans[cid]
            sample_chunk_id[s_pre:e_pre] = alloc_synth_chunk(cid, mirror_col = True)

    # pass 2: isolate each noisy candidate under its own chunk ID

    for cid, entries in z_by_cid.items():
        if len(entries) == 1:
            set_noisy_span(*entries[0], cid, cid)
            continue

        for z_off, z_len in entries:
            cid_k = alloc_synth_chunk(cid)
            set_noisy_span(z_off, z_len, cid_k, cid)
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

    has_wide_p = any(
        m.in_p_stream and not m.not_attended and chunk_pos_width(m, model) > 0
        for metas in chunk_plan.chunk_metas
        for m in metas
    )

    need_rot_cpu = (max_p_len > 0) or chunk_plan.has_c_learned
    rot_cpu = None
    if chunk_plan.has_c_learned and clean_seq_len > 0:
        tokens, base_rotary_positions, rot_cpu = scatter_c_learned_and_adjust_rotary(
            model, chunk_plan, tokens, base_rotary_positions, c_user_spans, z_blocks, clean_seq_len, noisy_len, device
        )
    elif need_rot_cpu and clean_seq_len > 0:
        rot_cpu = base_rotary_cpu if exists(base_rotary_cpu) else base_rotary_positions.detach().cpu()
        if has_wide_p:
            rot_cpu = rot_cpu.clone()

    tok_chunk_id = torch.full((batch, total_len), -1, dtype = torch.int32)
    tok_role = torch.full((batch, total_len), ROLE_PAD, dtype = torch.int32)
    tok_is_cont_frame = torch.zeros((batch, total_len), dtype = torch.bool) if model.num_experts > 1 else None
    chunk_attn_padded = torch.zeros((batch, max_chunks, max_chunks), dtype = torch.bool)
    p_rotary = torch.zeros((batch, max_p_len), dtype = torch.long) if max_p_len > 0 else None
    synth_cid_parent: list[list[tuple[int, int]]] = [[] for _ in range(batch)]

    mod_without_pos = model.attn_mod_without_pos
    any_no_pos_q = any(
        m.kind == 'learned' and chunk_no_pos_flags(m, mod_without_pos)[0]
        for metas in chunk_plan.chunk_metas
        for m in metas
    )
    any_no_pos_k = any(
        chunk_needs_no_pos_k(m, cid, chunk_plan.chunk_attns[b], mod_without_pos)
        for b, metas in enumerate(chunk_plan.chunk_metas)
        for cid, m in enumerate(metas)
    )
    tok_no_pos_q_cpu = torch.zeros((batch, total_len), dtype = torch.bool) if any_no_pos_q else None
    tok_no_pos_k_cpu = torch.zeros((batch, total_len), dtype = torch.bool) if any_no_pos_k else None

    ordered_p_chunks = [
        sort_p_chunks_by_pos(pc, chunk_plan.chunk_metas[b], mod_without_pos) if any_no_pos_q else pc
        for b, pc in enumerate(chunk_plan.p_chunks)
    ]

    self_rule_diag = [int(rules_cpu[i, i].item()) for i in range(rules_cpu.shape[0])] if exists(rules_cpu) else None
    token_locs_all: list[list[tuple[int, int, int, ModalityKey]]] = []
    max_c_rot_end = 0
    c_rot_view = rot_cpu[:, :clean_seq_len] if exists(rot_cpu) else None
    uniform = is_uniform_chunk_layout(chunk_plan, c_user_spans, sample_total_lens, c_rot_view, noisy_len, z_blocks)

    for b in range(1 if uniform else batch):
        metas = chunk_plan.chunk_metas[b]
        n_b = len(metas)
        if n_b > 0:
            chunk_attn_padded[b, :n_b, :n_b] = chunk_plan.chunk_attns[b]

        chunk_rot_end = [-1] * n_b
        p_shift_by_cid = p_stream_pos_shifts(metas, model) if has_wide_p else None

        payload_start_to_cid: dict[int, int] = {}
        seen_cont_payload: set[int] = set()
        cont_prefix_span: dict[int, tuple[int, int]] = {}
        causal_cont_cids: set[int] = set()
        sample_token_locs: list[tuple[int, int, int, ModalityKey]] = []

        if chunk_plan.add_sos_eos and clean_seq_len > 0:
            tok_chunk_id[b, 0] = 0
            tok_role[b, 0] = ROLE_CAUSAL
            if exists(rot_cpu):
                chunk_rot_end[0] = int(rot_cpu[b, 0].item()) + 1

        if clean_seq_len > 0:
            for c_idx, cid in enumerate(chunk_plan.c_user_chunk_ids[b]):
                span_kind, _, item_start, payload_start, item_end, payload_len = c_user_spans[b][c_idx]
                s, e = min(item_start, clean_seq_len), min(item_end, clean_seq_len)
                ps, pe = min(payload_start, clean_seq_len), min(payload_start + payload_len, clean_seq_len)

                if e <= s:
                    continue

                meta = metas[cid]
                tok_chunk_id[b, s:e] = cid
                if exists(p_shift_by_cid) and p_shift_by_cid[cid] > 0 and exists(rot_cpu):
                    rot_cpu[b, s:e] += p_shift_by_cid[cid]
                self_rule = self_rule_diag[meta.attn_mod_id] if exists(self_rule_diag) else None

                if meta.kind == 'learned':
                    tok_role[b, s:e] = chunk_token_role('learned', self_rule, meta.not_attended)
                    if exists(tok_no_pos_q_cpu) and chunk_no_pos_flags(meta, mod_without_pos)[0]:
                        tok_no_pos_q_cpu[b, s:e] = True
                    if exists(tok_no_pos_k_cpu) and chunk_needs_no_pos_k(meta, cid, chunk_plan.chunk_attns[b], mod_without_pos):
                        tok_no_pos_k_cpu[b, s:e] = True
                    sample_token_locs.append((cid, s, e, meta.token_key))
                    if exists(rot_cpu):
                        pw = min(chunk_pos_width(meta, model), e - s)
                        chunk_rot_end[cid] = int(rot_cpu[b, s].item()) + pw
                    continue

                if meta.kind == 'continuous':
                    if span_kind == 'text':
                        is_pref = cid not in seen_cont_payload
                        if exists(tok_is_cont_frame):
                            tok_is_cont_frame[b, s:e] = True
                        tok_role[b, s:e] = ROLE_PAD if meta.not_attended else (ROLE_PREFIX_FRAME if is_pref else ROLE_SUFFIX_FRAME)
                        if is_pref and not meta.not_attended:
                            cont_prefix_span[cid] = (s, e)
                    else:
                        seen_cont_payload.add(cid)
                        if exists(tok_is_cont_frame):
                            if ps > s:
                                tok_is_cont_frame[b, s:ps] = True
                            if e > pe:
                                tok_is_cont_frame[b, pe:e] = True
                        if meta.not_attended:
                            tok_role[b, s:e] = ROLE_PAD
                        else:
                            if ps > s:
                                tok_role[b, s:ps] = ROLE_PREFIX_FRAME
                                cont_prefix_span[cid] = (s, ps)
                            if pe > ps:
                                tok_role[b, ps:pe] = chunk_token_role('continuous', self_rule)
                            if self_rule == ATTN_CAUSAL:
                                causal_cont_cids.add(cid)
                            if e > pe:
                                tok_role[b, pe:e] = ROLE_SUFFIX_FRAME
                            payload_start_to_cid[payload_start] = cid
                elif meta.kind == 'forced':
                    tok_role[b, s:e] = ROLE_CAUSAL
                    if exists(tok_is_cont_frame) and model.attn_mod_kinds[meta.attn_mod_id] == 'continuous':
                        tok_is_cont_frame[b, s:e] = True
                else:
                    tok_role[b, s:e] = chunk_token_role(meta.kind, self_rule, meta.not_attended)

                if exists(rot_cpu):
                    chunk_rot_end[cid] = max(chunk_rot_end[cid], int(rot_cpu[b, e - 1].item()) + 1)

            if chunk_plan.add_sos_eos and sample_total_lens:
                eos_pos = sample_total_lens[b] - 1
                if 0 <= eos_pos < clean_seq_len:
                    eos_cid = n_b - 1
                    tok_chunk_id[b, eos_pos] = eos_cid
                    tok_role[b, eos_pos] = ROLE_CAUSAL
                    if exists(p_shift_by_cid) and p_shift_by_cid[eos_cid] > 0 and exists(rot_cpu):
                        rot_cpu[b, eos_pos] += p_shift_by_cid[eos_cid]
                    if exists(rot_cpu):
                        chunk_rot_end[eos_cid] = int(rot_cpu[b, eos_pos].item()) + 1

        p_fixed_starts, seq_cursor = assign_wide_p_starts(metas, chunk_rot_end, model) if has_wide_p else (None, 0)
        max_c_rot_end = max(max_c_rot_end, seq_cursor, max(chunk_rot_end, default = 0))

        if noisy_len > 0 and exists(z_blocks):
            synth_cid_parent[b] = _assign_noisy_z_blocks(
                z_blocks[b], clean_seq_len, n_b, payload_start_to_cid, cont_prefix_span,
                causal_cont_cids,
                tok_chunk_id[b], tok_role[b], chunk_attn_padded[b],
                has_multi_xm = extra_chunks_per_b[b] > 0
            )
            if has_wide_p and exists(rot_cpu):
                sync_noisy_rotary(rot_cpu[b], z_blocks[b], clean_seq_len)

        if max_p_len > 0:
            p_base = clean_seq_len + noisy_len
            p_cur = 0
            row_mat = chunk_plan.chunk_attns[b]
            p_entries = []

            for cid, token_key, k_len, _ in ordered_p_chunks[b]:
                ps = p_base + p_cur
                pe = ps + k_len
                tok_chunk_id[b, ps:pe] = cid
                meta = metas[cid]
                self_rule = self_rule_diag[meta.attn_mod_id] if exists(self_rule_diag) else None
                tok_role[b, ps:pe] = chunk_token_role('learned', self_rule, meta.not_attended)
                if exists(tok_no_pos_q_cpu) and chunk_no_pos_flags(meta, mod_without_pos)[0]:
                    tok_no_pos_q_cpu[b, ps:pe] = True
                if exists(tok_no_pos_k_cpu) and chunk_needs_no_pos_k(meta, cid, row_mat, mod_without_pos):
                    tok_no_pos_k_cpu[b, ps:pe] = True

                pw = 0 if meta.not_attended else chunk_pos_width(meta, model)
                p_entries.append((cid, k_len, pw))
                sample_token_locs.append((cid, ps, pe, token_key))
                p_cur += k_len

            p_rot_spans = resolve_p_stream_rotary(p_entries, row_mat, chunk_rot_end, fixed_starts = p_fixed_starts)
            p_off = 0
            for (_, k_len, _), p_rot_span in zip(p_entries, p_rot_spans):
                p_rotary[b, p_off : p_off + k_len] = p_rot_span
                p_off += k_len

        sample_token_locs.sort(key = lambda x: x[0])
        token_locs_all.append(sample_token_locs)

    if uniform:
        expand_b = lambda t: t[0:1].expand(batch, *((-1,) * (t.ndim - 1))).contiguous() if exists(t) else None
        tok_chunk_id, tok_role, tok_is_cont_frame, chunk_attn_padded, p_rotary, tok_no_pos_q_cpu, tok_no_pos_k_cpu = (
            expand_b(t) for t in (tok_chunk_id, tok_role, tok_is_cont_frame, chunk_attn_padded, p_rotary, tok_no_pos_q_cpu, tok_no_pos_k_cpu)
        )
        if has_wide_p:
            rot_cpu = expand_b(rot_cpu)
        token_locs_all = [token_locs_all[0]] * batch
        synth_cid_parent = [synth_cid_parent[0]] * batch

    if has_wide_p and exists(rot_cpu):
        base_rotary_positions = rot_cpu.to(device)

    if exists(tok_no_pos_q_cpu):
        if not bool(tok_no_pos_q_cpu.any().item()):
            tok_no_pos_q_cpu = None
        elif max_p_len > 0:
            # pad-only P tail slots self-attend exclusively (q_pos == k_pos),
            # so matching a uniform no-pos suffix preserves exactness
            p_base = clean_seq_len + noisy_len
            is_pad_p = tok_role[:, p_base:] == ROLE_PAD
            if not bool(tok_no_pos_q_cpu[:, :p_base].any().item()) and bool((tok_no_pos_q_cpu[:, p_base:] | is_pad_p).all().item()):
                tok_no_pos_q_cpu[:, p_base:] = True

    if exists(tok_no_pos_k_cpu) and not bool(tok_no_pos_k_cpu.any().item()):
        tok_no_pos_k_cpu = None

    if max_p_len > 0:
        p_tokens = assemble_p_tokens(model, ordered_p_chunks, max_p_len, tokens)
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
                cid_to_exp[b, cid] = 0 if meta.kind == 'forced' else mod_to_exp[meta.attn_mod_id]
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
            is_disc = ((tok_chunk_id[:, :clean_seq_len] >= 0) & cid_is_disc.gather(1, cid_safe[:, :clean_seq_len])).to(device)
            disc_exp = model._token_id_to_expert[clean_text_ids.clamp(0, model._token_id_to_expert.shape[0] - 1)]
            tok_expert_id[:, :clean_seq_len] = torch.where(is_disc, disc_exp, tok_expert_id[:, :clean_seq_len])
            tok_expert_id_cpu = None

    return ChunkStreamMeta(
        tokens, times_cond, is_any_modality, full_rotary,
        tok_chunk_id.to(device), tok_role.to(device), chunk_attn_padded.to(device),
        token_locs_all, max_p_len, max_c_rot_end, tok_expert_id, tok_expert_id_cpu,
        tok_no_pos_q_cpu.to(device) if exists(tok_no_pos_q_cpu) else None,
        tok_no_pos_q_cpu,
        tok_no_pos_k_cpu.to(device) if exists(tok_no_pos_k_cpu) else None,
        tok_no_pos_k_cpu,
        has_wide_p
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
