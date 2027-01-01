from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, cat, is_tensor, tensor

from torch_einops_utils import temp_eval
from torch_einops_utils.shape import default, divisible_by, exists

from .attn_rules import Chunk, is_key as is_modality_key
from .codecs import FieldCodec, SampleSchema, _is_ext_repr, _is_file_like, _is_path_like
from .modality_sample import (
    ModalityBatch,
    ModalityItem,
    ModalityKey,
    ModalitySample,
    TEXT_KEY,
    is_int_tensor,
    same_modality_key,
    validate_modality_key,
)

if TYPE_CHECKING:
    from .transfusion import PrefilledContext, Transfusion

# helpers

def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

def is_path_arg(v) -> bool:
    return isinstance(v, (str, os.PathLike))

def path_ext(v, *, must_exist: bool = False) -> str:
    if not is_path_arg(v) or (isinstance(v, str) and '\n' in v):
        return ''
    ext = Path(v).suffix.lower()
    if not ext or not must_exist:
        return ext
    try:
        return ext if Path(v).is_file() else ''
    except OSError:
        return ''

def narrow_matches(matches: list, pred: Callable) -> list:
    if len(matches) <= 1:
        return matches
    sub = [k for k in matches if pred(k)]
    return sub if len(sub) == 1 else matches

def bool_mask(size: int, ids, device) -> Tensor:
    mask = torch.zeros(size, device = device, dtype = torch.bool)
    valid = [i for i in ids if 0 <= i < size]
    if valid:
        mask[valid] = True
    return mask

def last_tail_token(ctx: PrefilledContext) -> int | None:
    if not ctx.sample:
        return None
    last = ctx.sample[-1]
    if not (is_int_tensor(last) and last.numel() > 0):
        return None
    if exists(ctx.last_token_id):
        return ctx.last_token_id
    return int(last.reshape(-1)[-1].item())

def expand_save_paths(save_to, batch_size: int) -> list:
    if not exists(save_to):
        return [None] * batch_size
    if is_path_arg(save_to):
        assert batch_size == 1, f'single `save_to` path {save_to!r} requires batch size 1 (got {batch_size}); pass a list of paths'
        return [save_to]
    paths = list(save_to)
    assert len(paths) == batch_size, f'`save_to` length ({len(paths)}) != batch size ({batch_size})'
    return paths

def has_user_codec(model, key: ModalityKey, schema: SampleSchema | None) -> bool:
    return key in model._codecs or (exists(schema) and key in schema.fields)

def generatable_keys(model) -> list[ModalityKey]:
    return ([TEXT_KEY] if model.num_text_tokens > 0 else []) + list(model.continuous_key_to_id) + list(model.discrete_modality_keys)

def is_registered_key(model, key) -> bool:
    return is_modality_key(key) and (
        (key == TEXT_KEY and model.num_text_tokens > 0)
        or key in model.continuous_key_to_id
        or key in model._discrete_modality_info
        or key in model._learned_token_info
    )

# public generation spec & internal IR

@dataclass(frozen = True)
class Generate:
    """ Declarative generation step for targeted, continued, or templated multimodal sampling. """

    _is_generate_spec: bool = field(default = True, init = False, repr = False, compare = False)

    modality: ModalityKey
    shape: tuple[int, ...] | int | None = None
    max_tokens: int | None = None
    min_tokens: int | None = None
    temperature: float | None = None
    min_p: float | None = None
    cfg_scale: float | None = None
    steps: int | None = None
    stop: str | int | Sequence[str | int] | None = None
    output_format: str | None = None
    save_to: str | os.PathLike | None = None
    continue_modality: bool | Literal['auto'] | None = None
    include_prompt: bool | None = None
    predict_shape: bool | None = None
    allow_eos: bool = True

    def __post_init__(self):
        validate_modality_key(self.modality, context = 'Generate modality')

        if exists(self.shape):
            assert not isinstance(self.shape, bool), '`Generate.shape` cannot be a bool'
            dims = (self.shape,) if isinstance(self.shape, int) else tuple(self.shape)
            assert all(is_int(d) and d > 0 for d in dims), f'`Generate.shape` entries must be positive ints, received {self.shape!r}'
            object.__setattr__(self, 'shape', dims)

        for name, lo in (('max_tokens', 1), ('min_tokens', 0), ('steps', 1)):
            val = getattr(self, name)
            assert not exists(val) or (is_int(val) and val >= lo), f'`Generate.{name}` must be an int >= {lo}, received {val!r}'

        if exists(self.max_tokens) and exists(self.min_tokens):
            assert self.min_tokens <= self.max_tokens, f'`Generate.min_tokens` ({self.min_tokens}) > `Generate.max_tokens` ({self.max_tokens})'

        if exists(self.continue_modality):
            assert self.continue_modality in (True, False, 'auto'), f"`Generate.continue_modality` must be True, False, or 'auto', received {self.continue_modality!r}"

@dataclass(frozen = True)
class _StepControl:
    target_kind: Literal['text', 'discrete', 'continuous']
    target_key: ModalityKey | None = None
    min_tokens: int = 0
    allow_eos: bool = True
    text_allowed_openers: frozenset[int] = frozenset()
    text_intercept_ids: frozenset[int] = frozenset()
    stop_token_ids: frozenset[int] = frozenset()
    stop_strings: tuple[str, ...] = ()
    text_decoder: Callable[[Tensor], str] | None = None
    predict_meta_for: tuple[int, int] | None = None # (continuous_slot, som_id)
    meta_char_ids: tuple[int, ...] = ()
    max_meta_tokens: int = 16
    skip_discrete_decode: bool = False

@dataclass(frozen = True)
class _SampleConfig:
    max_length: int
    max_text_tokens: int | None
    text_temperature: float
    text_min_p: float
    fixed_modality_shape: tuple[int, ...] | None
    init_modality_noise: Tensor | None
    modality_steps: int
    return_unprocessed_modalities: bool
    return_only_generated: bool
    cfg_scale: float
    velocity_guide_fn: Callable | None
    commit_context_time: float
    show_pbar: bool
    prepend_sos: bool
    max_meta_tokens: int = 16

@dataclass(frozen = True)
class _FeedOp:
    items: list[Any]

@dataclass(frozen = True)
class _GenOp:
    spec: Generate

_ProgramOp = _FeedOp | _GenOp

# hooks called from Transfusion.sample_many

def build_step_control_masks(model, ctrl: _StepControl | None, device):
    if not exists(ctrl):
        return None, None

    vocab = model.text_embed.num_embeddings
    text_masks = meta_masks = None

    if ctrl.target_kind == 'text':
        before = torch.zeros(vocab, device = device, dtype = torch.bool)
        before[:model.num_text_tokens] = True
        extra = (
            *([model.eos_id] if ctrl.allow_eos else ()),
            *ctrl.text_allowed_openers,
            *ctrl.text_intercept_ids,
            *ctrl.stop_token_ids,
        )
        text_masks = (before, before | bool_mask(vocab, extra, device))

    if exists(ctrl.predict_meta_for):
        _, som_id = ctrl.predict_meta_for
        meta_masks = (
            bool_mask(vocab, (*ctrl.meta_char_ids, som_id), device),
            bool_mask(vocab, (som_id,), device),
        )

    return text_masks, meta_masks

def resolve_open_discrete_prompts(model, prompts: list[Any], schema: SampleSchema | None):
    flags, shapes = [], []
    for prompt in prompts:
        parts = model._normalize_raw_prompt_parts(prompt, schema = schema)
        if parts:
            kind, key, _ = _item_info(model, parts[-1])
            if kind == 'discrete':
                is_open, shape = _should_continue_discrete(model, key, None, parts[-1], True)
                flags.append(is_open)
                shapes.append(shape)
                continue
        flags.append(False)
        shapes.append(None)
    return flags, shapes

def apply_free_sample_options(model, samples: list[ModalitySample], *, schema, output_format, save_to):
    if not exists(save_to) and not exists(output_format):
        return samples

    eff_schema = schema or model.sample_schema()

    if exists(save_to):
        for sample, path in zip(samples, expand_save_paths(save_to, len(samples))):
            if exists(path):
                sample.save(path, eff_schema)

    if exists(output_format) and output_format != 'sample':
        return [
            s.decode(eff_schema) if output_format == 'decoded' else s.decode(eff_schema, to = output_format)
            for s in samples
        ]

    return samples

# schema resolution, modality inference & raw encoding

def resolve_active_schema(model, *, schema = None, codecs = None, fallback: bool = False) -> SampleSchema | None:
    if exists(schema):
        return schema.with_codecs(codecs) if exists(codecs) else schema
    if exists(codecs):
        return model.sample_schema(codecs = dict(codecs))
    active = model._default_schema()
    return default(active, model.sample_schema()) if fallback else active

def _encode_keyed_value(model, key: ModalityKey, val, schema: SampleSchema | None) -> Tensor:
    if is_tensor(val):
        return val

    hint = 'pass `text_codec = TextCodec()` on Transfusion' if key == TEXT_KEY else f'attach a `FieldCodec` for modality {key!r} (or pass `codecs = {{{key!r}: ...}}`)'
    active = default(schema, model._default_schema())
    if not exists(active) and isinstance(val, (int, float, list, tuple)) and not isinstance(val, bool):
        active = model.sample_schema()

    if exists(active) and key in active:
        try:
            return active[key].encode(val)
        except AssertionError as exc:
            if not has_user_codec(model, key, schema):
                raise AssertionError(f'cannot encode {type(val).__name__} for modality {key!r}: {hint}') from exc
            raise

    raise AssertionError(f'received raw {type(val).__name__} payload for modality {key!r}, but no codec is attached; {hint}')

def _infer_str_modality(model, s: str, active: SampleSchema | None, schema: SampleSchema | None, *, hint_fn = None):
    if not exists(active):
        return None

    has_text = TEXT_KEY in active and has_user_codec(model, TEXT_KEY, schema)

    # existing non-text file on disk matching a registered codec extension (e.g. 'cat.png', 'pep.fasta')
    if ext := path_ext(s, must_exist = True):
        search = [k for k in active.fields if k != TEXT_KEY] if has_text else None
        if active.matching_keys_for_ext(ext, keys = search):
            return active.infer_key_for_file(Path(s), keys = search, hint_fn = hint_fn), Path(s)

    if has_text:
        return TEXT_KEY, s

    if (ext := path_ext(s)) and active.matching_keys_for_ext(ext):
        return active.infer_key_for_file(Path(s), hint_fn = hint_fn), Path(s)

    str_keys = [k for k, c in active.fields.items() if k != TEXT_KEY and c._accepts_str_content()]
    if str_keys:
        return active.infer_key_for_value(s, keys = str_keys, hint_fn = hint_fn), s

    return None

def encode_raw_item(model, item, schema: SampleSchema | None):
    if isinstance(item, Chunk):
        inner = encode_raw_item(model, item.item, schema)
        return item if inner is item.item else replace(item, item = inner)

    active = default(schema, model._default_schema())
    as_item = lambda key, t: t if key == TEXT_KEY else (key, t)

    if is_tensor(item):
        if not is_int_tensor(item) and 0 not in model.continuous_key_to_id and model.num_modalities > 1:
            eff = resolve_active_schema(model, schema = active, fallback = True)
            return (eff.infer_key_for_value(item, keys = list(model.continuous_key_to_id)), item)
        return item

    if isinstance(item, str):
        if item in model._learned_token_info:
            return item
        if exists(res := _infer_str_modality(model, item, active, schema)):
            key, payload = res
            return as_item(key, active[key].encode(payload))
        return item

    if _is_path_like(item) or _is_file_like(item):
        assert exists(active), f'cannot infer modality for file {item!r} when no codecs are attached; attach codecs on `Transfusion` or pass `(modality_type, file)` explicitly'
        key = active.infer_key_for_file(item)
        return as_item(key, active[key].encode(item))

    if isinstance(item, tuple):
        if len(item) not in (2, 3) or not is_modality_key(item[0]) or is_tensor(item[1]):
            return item
        key, val = item[0], item[1]
        lw = item[2] if len(item) == 3 else None
        encoded = _encode_keyed_value(model, key, val, schema)
        if key == TEXT_KEY:
            return (encoded, lw) if exists(lw) else encoded
        if isinstance(item, ModalityItem):
            return ModalityItem(key, encoded, lw)
        return (key, encoded, lw) if exists(lw) else (key, encoded)

    # bare rich Python object (PIL.Image, np.ndarray, StructCodec dict/dataclass, custom registered type)
    eff = resolve_active_schema(model, schema = active, fallback = True)
    key = eff.infer_key_for_value(item)
    return as_item(key, eff[key].encode(item))

def infer_codec_key(model, value, *, op: str, schema = None, to = None, save_path = None) -> ModalityKey:
    active = resolve_active_schema(model, schema = schema, fallback = True)
    hint = (lambda k: f'model.{op}({k!r}, value, ...)') if op == 'save' else (lambda k: f'model.{op}({k!r}, value)')

    if op == 'save' and exists(save_path):
        ext = path_ext(save_path)
        assert ext, f'cannot infer modality for `model.save` without a file extension ({save_path!r}); pass `model.save((modality, value), path)`'
        matches = active.matching_keys_for_ext(ext, for_save = True)
        pred = (lambda k: k == TEXT_KEY or k in model._discrete_modality_info) if is_int_tensor(value) else (lambda k: active[k].matches_value(value))
        return active._resolve_unique_match(narrow_matches(matches, pred), f'save target {str(save_path)!r}', hint_fn = hint)

    if op == 'decode':
        if is_int_tensor(value):
            cands = ([TEXT_KEY] if model.num_text_tokens > 0 else []) + list(model.discrete_modality_keys)
            return active._resolve_unique_match(cands, f'int Tensor(shape={tuple(value.shape)})', hint_fn = hint)
        return active.infer_key_for_value(value, keys = list(model.continuous_key_to_id), hint_fn = hint)

    if isinstance(value, str):
        if op == 'convert' and exists(to) and _is_ext_repr(to):
            return active.infer_key_for_format(to, hint_fn = hint)
        if exists(res := _infer_str_modality(model, value, active, schema, hint_fn = hint)):
            return res[0]

    if op == 'convert' and exists(to):
        ext = path_ext(value) if _is_path_like(value) else ''
        val_keys = active.matching_keys_for_ext(ext) if ext else [k for k, c in active.fields.items() if c.matches_value(value)]
        narrowed = narrow_matches(val_keys, lambda k: active[k].can_convert(active[k].infer_repr(value), to))
        if len(narrowed) == 1:
            return narrowed[0]

    return active.infer_key_for_value(value, hint_fn = hint)

def infer_output_modality(model, prompts: list[Any], *, output_modality, output_format, save_to, schema):
    if any(_has_inline_generate(p) for p in prompts):
        return output_modality

    gen_keys = generatable_keys(model)
    out_hint = lambda k: f'output_modality = {k!r}'

    if output_modality == 'auto' and not is_registered_key(model, 'auto'):
        if len(gen_keys) == 1:
            return gen_keys[0]
        in_sets = [
            frozenset(k for it in normalize_prompt_items(model, p, schema) if (k := _item_info(model, it)[1]) in gen_keys)
            for p in prompts
        ]
        if in_sets and len(set(in_sets)) == 1:
            remaining = [k for k in gen_keys if k not in in_sets[0]]
            if len(remaining) == 1:
                return remaining[0]
        raise AssertionError(
            f"cannot unambiguously infer `output_modality = 'auto'` (model modalities: {gen_keys}); "
            f'specify explicitly, e.g. `output_modality = {gen_keys[0]!r}`'
        )

    if exists(output_modality):
        return output_modality

    active = resolve_active_schema(model, schema = schema, fallback = True)

    if exists(save_to):
        paths = [save_to] if is_path_arg(save_to) else [p for p in save_to if exists(p)]
        exts = [path_ext(p) for p in paths]
        if paths and all(exts):
            resolved = set()
            for ext in dict.fromkeys(exts):
                matches = active.matching_keys_for_ext(ext, keys = gen_keys, for_save = True)
                if not matches:
                    return None # directory name with a dot (e.g. `results/v1.0`) -> free-form bundle
                resolved.add(active._resolve_unique_match(matches, f'`save_to` extension {ext!r}', hint_fn = out_hint))
            if len(resolved) == 1:
                return next(iter(resolved))

    if exists(output_format) and output_format not in ('sample', 'decoded', 'tensor', 'numpy'):
        return active.infer_key_for_format(output_format, keys = gen_keys, hint_fn = out_hint)

    return None

def normalize_prompt_items(model, prompt, schema = None, *, allow_generate: bool = False) -> list[Any]:
    if not exists(prompt):
        return []

    if isinstance(prompt, Mapping):
        if not prompt:
            raw_items = []
        elif all(is_registered_key(model, k) for k in prompt):
            raw_items = [
                (k if isinstance(k, str) else (k,)) if not exists(v)
                else (v if isinstance(v, (Chunk, Generate)) else (k, v))
                for k, v in prompt.items()
            ]
        else:
            raw_items = [prompt]
    elif isinstance(prompt, ModalitySample):
        if prompt.has_raw:
            active = schema or prompt._schema or model._default_schema()
            assert exists(active), 'prompt ModalitySample contains unencoded raw payload(s); attach codecs on the model or call `prompt.encode(schema)`'
            prompt = active.encode(prompt)
        raw_items = list(prompt)
    elif isinstance(prompt, list):
        raw_items = [p for p in prompt if exists(p)]
    else:
        raw_items = [prompt]

    out = []
    for part in raw_items:
        if isinstance(part, Generate):
            assert allow_generate, '`Generate(...)` can only be used inside `sample` / `sample_many` / `sample_next`'
            out.append(part)
        else:
            out.append(encode_raw_item(model, part, schema))
    return out

def _sample_has_raw(sample) -> bool:
    if isinstance(sample, Mapping):
        return True
    if isinstance(sample, ModalitySample):
        return sample.has_raw
    if not isinstance(sample, list):
        return False
    for el in sample:
        inner = el.item if isinstance(el, Chunk) else el
        if is_tensor(inner):
            continue
        if isinstance(inner, tuple):
            if len(inner) >= 2 and is_modality_key(inner[0]) and not is_tensor(inner[1]):
                return True
            continue
        return True
    return False

def encode_raw_batch_for_forward(model, modalities: list[Any]) -> list[Any]:
    if not modalities or not model._codecs or not exists(schema := model._default_schema()):
        return modalities
    if not any(_sample_has_raw(s) for s in modalities):
        return modalities
    return [
        normalize_prompt_items(model, s, schema)
        if _sample_has_raw(s) and isinstance(s, (Mapping, ModalitySample, list)) else s
        for s in modalities
    ]

# modality classification, continuation, formatting & 2-op compiler

def _classify_target(model, key: ModalityKey):
    if key == TEXT_KEY:
        assert model.num_text_tokens > 0, "cannot generate `output_modality = 'text'` when `num_text_tokens == 0`"
        return 'text', TEXT_KEY
    kind, target = model.resolve_modality_key(key)
    assert kind != 'learned', f'cannot generate learned token block {key!r}'
    return kind, target

def _item_info(model, item):
    inner = item.item if isinstance(item, Chunk) else item
    if isinstance(inner, str) or (isinstance(inner, tuple) and len(inner) == 1):
        return 'learned', inner if isinstance(inner, str) else inner[0], None
    kind, raw_tensor, target, _ = model.parse_item(inner)
    key = TEXT_KEY if kind == 'text' else (model.continuous_id_to_key[target] if kind == 'continuous' else target)
    return kind, key, raw_tensor

def _should_continue_discrete(model, target_key: ModalityKey, target_shape, last_item, mode):
    if mode is False:
        return False, None

    kind, key, raw_tensor = _item_info(model, last_item)
    if kind != 'discrete' or not same_modality_key(key, target_key):
        return False, None

    dmod = model.get_discrete_modality_info(target_key)
    eff_shape = default(target_shape, dmod.default_shape)

    if not exists(eff_shape):
        return True, None # variable-length discrete (e.g. protein / FASTA)
    if exists(dmod.encoder):
        return (mode is True), eff_shape

    target_len, prefix_len = math.prod(eff_shape), raw_tensor.numel()
    if prefix_len < target_len:
        return True, eff_shape
    if mode is True:
        raise AssertionError(
            f'cannot continue discrete modality {target_key!r}: prompt already has {prefix_len} tokens '
            f'(>= target shape {eff_shape} of length {target_len}); pass `continue_modality = False` to start a new block'
        )
    return False, None

def _has_inline_generate(prompt) -> bool:
    if isinstance(prompt, Generate):
        return True
    if isinstance(prompt, ModalityBatch):
        return any(isinstance(el, Generate) for el in prompt)
    if isinstance(prompt, list):
        return any(isinstance(el, Generate) for el in prompt)
    if isinstance(prompt, Mapping):
        return any(isinstance(v, Generate) for v in prompt.values())
    return False

def _coerce_generate(spec, *, default_format = None, default_continue = 'auto', default_include_prompt = False) -> Generate:
    if isinstance(spec, Generate):
        return replace(
            spec,
            output_format = default(spec.output_format, default_format),
            continue_modality = default(spec.continue_modality, default_continue),
            include_prompt = default(spec.include_prompt, default_include_prompt),
        )

    if isinstance(spec, tuple):
        assert len(spec) == 2, f'output modality tuple must be `(modality_key, shape)`, received {spec!r}'
        key, shape = spec
    else:
        assert is_modality_key(spec), f'output modality must be a modality key, `(key, shape)` tuple, `Generate(...)`, or list of these; received {spec!r}'
        key, shape = spec, None

    return Generate(
        modality = key, shape = shape,
        output_format = default_format, continue_modality = default_continue, include_prompt = default_include_prompt,
    )

def _parse_stop_spec(stop, schema: SampleSchema | None):
    if not exists(stop):
        return frozenset(), (), None

    entries = [stop] if isinstance(stop, (str, int)) else list(stop)
    stop_ids, stop_strs = set(), []

    for entry in entries:
        if is_int(entry):
            stop_ids.add(entry)
        elif isinstance(entry, str):
            assert len(entry) > 0, '`stop` string cannot be empty'
            stop_strs.append(entry)
        else:
            raise AssertionError(f'`stop` entries must be str or int token ID, received {entry!r}')

    text_decoder = None
    if stop_strs:
        assert exists(schema) and TEXT_KEY in schema, '`stop` strings require a `TextCodec` on the model (or pass `schema`/`codecs`, or use int token IDs)'
        codec = schema[TEXT_KEY]
        multi = []
        for s in stop_strs:
            enc = codec.encode(s).reshape(-1)
            if enc.numel() == 1:
                stop_ids.add(int(enc[0].item()))
            else:
                multi.append(s)
        stop_strs = multi
        if stop_strs:
            text_decoder = codec.decode

    return frozenset(stop_ids), tuple(stop_strs), text_decoder

def _decode_discrete_tokens(model, key: ModalityKey, tokens: Tensor, target_shape, *, return_unprocessed: bool) -> Tensor:
    flat = tokens.reshape(-1)
    if exists(target_shape) and flat.numel() == math.prod(target_shape):
        flat = flat.reshape(*target_shape)
    dmod = model.get_discrete_modality_info(key)
    if return_unprocessed or not exists(dmod.decoder):
        return flat
    with torch.no_grad(), temp_eval(dmod.decoder):
        return dmod.decoder(flat.unsqueeze(0))[0] if model.modality_encoder_decoder_requires_batch_dim else dmod.decoder(flat)

def _format_and_save(model, key: ModalityKey, val: Tensor, *, output_format, save_to, return_unprocessed: bool, schema, stop_strings = ()):
    if return_unprocessed and key != TEXT_KEY:
        assert not exists(save_to), '`save_to` cannot be combined with `return_unprocessed_modalities = True`'
        return val

    active = default(schema, model._default_schema())
    has_codec = exists(active) and key in active and has_user_codec(model, key, schema)

    if output_format in ('tensor', 'sample'):
        out = val
    elif exists(output_format):
        out = resolve_active_schema(model, schema = active, fallback = True)[key].decode(val, to = output_format)
    elif has_codec and exists(active[key].default_decoded_repr):
        out = active[key].decode(val)
    else:
        out = val

    trim_text = key == TEXT_KEY and isinstance(out, str) and bool(stop_strings)
    if trim_text:
        for s in stop_strings:
            if out.endswith(s):
                out = out[:-len(s)]
                break

    if exists(save_to):
        resolve_active_schema(model, schema = active, fallback = True)[key].save_file(out if trim_text else val, save_to)

    return out

def _bind_save_to(specs: list[Generate], save_to, unwrap_mode: str, batch_size: int) -> list[Generate]:
    if not exists(save_to):
        return specs
    if unwrap_mode == 'single':
        if is_path_arg(save_to):
            return [replace(specs[0], save_to = save_to)] if not exists(specs[0].save_to) and specs[0].output_format != 'sample' else specs
        expand_save_paths(save_to, batch_size)
        return specs
    if unwrap_mode == 'list' and not is_path_arg(save_to):
        paths = list(save_to)
        assert len(paths) == len(specs), f'`save_to` sequence length ({len(paths)}) must match `output_modality` length ({len(specs)})'
        return [replace(s, save_to = default(s.save_to, p)) for s, p in zip(specs, paths)]
    return specs

def _compile_inline_prompt(model, prompt, schema, coerce) -> list[_ProgramOp]:
    ops, buf = [], []
    for el in normalize_prompt_items(model, prompt, schema, allow_generate = True):
        if isinstance(el, Generate):
            if buf:
                ops.append(_FeedOp(buf))
                buf = []
            spec = coerce(el)
            _classify_target(model, spec.modality)
            ops.append(_GenOp(spec))
        else:
            buf.append(el)
    if buf:
        ops.append(_FeedOp(buf))
    return ops

def _compile_batch_programs(model, prompts: list[Any], *, output_modality, output_format, save_to, continue_modality, include_prompt, schema):
    assert not (exists(output_modality) and any(_has_inline_generate(p) for p in prompts)), (
        'cannot combine `output_modality = ...` with inline `Generate(...)` items; use one or the other'
    )

    coerce = partial(
        _coerce_generate,
        default_format = output_format,
        default_continue = continue_modality,
        default_include_prompt = include_prompt,
    )

    if not exists(output_modality):
        return [_compile_inline_prompt(model, p, schema, coerce) for p in prompts], 'sample'

    is_seq = isinstance(output_modality, list)
    assert not is_seq or len(output_modality) > 0, '`output_modality` list cannot be empty'

    unwrap_mode: Literal['single', 'list', 'sample'] = 'list' if is_seq else 'single'
    specs = _bind_save_to([coerce(e) for e in (output_modality if is_seq else [output_modality])], save_to, unwrap_mode, len(prompts))

    for s in specs:
        _classify_target(model, s.modality)
    for a, b in zip(specs, specs[1:]):
        assert not (a.modality == TEXT_KEY and b.modality == TEXT_KEY), (
            "consecutive `'text'` entries in `output_modality` have no delimiter between them; "
            "use a single `'text'` step or an inline template with a fixed separator"
        )

    gen_ops = [_GenOp(s) for s in specs]
    return [([_FeedOp(items)] if (items := normalize_prompt_items(model, p, schema)) else []) + gen_ops for p in prompts], unwrap_mode

def _same_skeleton(programs: list[list[_ProgramOp]]) -> bool:
    if len(programs) <= 1:
        return True
    ref = programs[0]
    return all(
        len(p) == len(ref) and all(
            type(a) is type(b) and (not isinstance(a, _GenOp) or a.spec == b.spec)
            for a, b in zip(ref, p)
        )
        for p in programs[1:]
    )

# batched lockstep program executor

class _ProgramRunner:
    def __init__(self, model, programs, *, unwrap_mode, prefilled_list, uncond_prompts_list, save_to, schema, cfg: _SampleConfig):
        self.model = model
        self.programs = programs
        self.unwrap_mode = unwrap_mode
        self.batch_size = len(programs)
        self.save_to = save_to
        self.schema = schema
        self.cfg = cfg

        self.ctxs: list[PrefilledContext | None] = list(prefilled_list)
        self.assembled: list[list[Any]] = [[] for _ in range(self.batch_size)]
        self.hop_outputs: list[list[Any]] = []
        self.pending_text: list[Tensor | None] = [None] * self.batch_size
        self.pending_disc: list[tuple[ModalityKey, Tensor, tuple[int, ...] | None] | None] = [None] * self.batch_size
        self.encoded_unconds = [normalize_prompt_items(model, up, schema) if exists(up) else None for up in uncond_prompts_list]
        self.used_uncond = False

    def _should_predict_shape(self, spec: Generate, mod) -> bool:
        if exists(default(spec.shape, self.cfg.fixed_modality_shape)):
            return False
        if exists(spec.predict_shape):
            return spec.predict_shape
        return not exists(mod.default_shape) or (self.model.fallback_to_default_shape_if_invalid and self.model.num_modalities == 1)

    def _save_path(self, spec: Generate, b: int):
        if exists(spec.save_to):
            return spec.save_to if self.batch_size == 1 else None
        if self.unwrap_mode == 'single' and exists(self.save_to) and not is_path_arg(self.save_to) and spec.output_format != 'sample':
            return self.save_to[b]
        return None

    def _forced_opener(self, spec: Generate, kind: str, target: ModalityKey, *, require_shape: bool = False):
        if kind == 'discrete':
            return (target, spec.shape) if exists(spec.shape) else target
        if kind != 'continuous':
            return None

        mod = self.model.get_modality_info_by_slot(target)
        if self._should_predict_shape(spec, mod):
            return None

        mod_key = self.model.continuous_id_to_key[target]
        target_shape = default(default(spec.shape, self.cfg.fixed_modality_shape), mod.default_shape)
        if require_shape:
            assert exists(target_shape), (
                f'continuous modality {mod_key!r} has no `default_shape`; pass an explicit shape '
                f'like `output_modality = ({mod_key!r}, (16,))` or `Generate({mod_key!r}, predict_shape = True)`'
            )
        if not exists(target_shape):
            return None
        return (mod_key, target_shape) if len(target_shape) > 0 else mod_key

    def _record_hop(self, key: ModalityKey, spec: Generate, assembled_vals: list[Any], output_vals: list[Tensor], *, stop_strings = ()):
        step_vals = []
        for b, (asm_val, out_t) in enumerate(zip(assembled_vals, output_vals)):
            self.assembled[b].append(asm_val)
            step_vals.append(_format_and_save(
                self.model, key, out_t,
                output_format = spec.output_format,
                save_to = self._save_path(spec, b),
                return_unprocessed = self.cfg.return_unprocessed_modalities,
                schema = self.schema,
                stop_strings = stop_strings,
            ))
            self.pending_text[b] = self.pending_disc[b] = None
        self.hop_outputs.append(step_vals)

    def _ensure_ctxs(
        self,
        indices: list[int],
        prompts = None,
        *,
        force = None,
        cache_uncond: bool = False,
        open_flags = None,
        open_shapes = None,
        include_uncond: bool = False
    ):
        if not indices:
            return

        fresh = [b for b in indices if not exists(self.ctxs[b])]
        ext   = [b for b in indices if exists(self.ctxs[b])]
        has_u = include_uncond and not self.used_uncond and any(exists(self.encoded_unconds[b]) for b in indices)
        prompt_for = (lambda b: prompts[b]) if exists(prompts) else (lambda _: None)

        def run_batch(idx: list[int], is_fresh: bool):
            if not idx:
                return
            kw = dict(
                force_modality_at_start = force,
                uncond_prompts = [self.encoded_unconds[b] for b in idx] if has_u else None,
                open_last_discrete = [open_flags[b] for b in idx] if exists(open_flags) else False,
                open_discrete_shape = [open_shapes[b] for b in idx] if exists(open_shapes) else None,
            )
            batch_p = [prompt_for(b) for b in idx]
            if is_fresh:
                res = self.model.prefill_many(
                    batch_p,
                    cache_uncond = cache_uncond,
                    context_time = self.cfg.commit_context_time,
                    prepend_sos = self.cfg.prepend_sos,
                    **kw,
                )
            else:
                res = self.model.extend_prefill_many(
                    [self.ctxs[b] for b in idx],
                    batch_p,
                    cache_uncond = True if cache_uncond else None,
                    **kw,
                )
            for b, ctx in zip(idx, res):
                self.ctxs[b] = ctx

        run_batch(fresh, True)
        run_batch(ext, False)
        if has_u:
            self.used_uncond = True

    def _sample_hop(self, spec: Generate, ctrl: _StepControl, **extra) -> list[ModalitySample]:
        samples, next_ctxs = self.model.sample_many(
            [None] * self.batch_size,
            prefilled = self.ctxs,
            max_length = extra.pop('max_length', default(spec.max_tokens, self.cfg.max_length)),
            text_temperature = default(spec.temperature, self.cfg.text_temperature),
            text_min_p = default(spec.min_p, self.cfg.text_min_p),
            cfg_scale = default(spec.cfg_scale, self.cfg.cfg_scale),
            commit_context_time = self.cfg.commit_context_time,
            return_only_generated = True,
            return_prefilled = True,
            show_pbar = self.cfg.show_pbar,
            _step_control = ctrl,
            **extra,
        )
        self.ctxs = next_ctxs
        return samples

    def _text_openers(self, next_op: _ProgramOp | None):
        eos = self.model.eos_id
        if not exists(next_op):
            return frozenset(), frozenset()
        if isinstance(next_op, _FeedOp):
            return frozenset(), frozenset({eos})

        spec = next_op.spec
        kind, target = _classify_target(self.model, spec.modality)

        if kind == 'discrete':
            dmod = self.model.get_discrete_modality_info(target)
            if exists(spec.shape) or exists(dmod.default_shape) or exists(dmod.num_dim):
                return frozenset(), frozenset({eos, self.model.meta_id})
            return frozenset({dmod.sod_id}), frozenset({eos})

        if kind == 'continuous':
            mod = self.model.get_modality_info_by_slot(target)
            if self._should_predict_shape(spec, mod):
                openers = frozenset({self.model.meta_id, mod.som_id}) if exists(mod.default_shape) else frozenset({self.model.meta_id})
                return openers, frozenset({eos})
            return frozenset(), frozenset({eos, self.model.meta_id, mod.som_id})

        return frozenset(), frozenset({eos})

    def _step_feed(self, op_idx: int, next_op: _ProgramOp | None):
        batch_items = [prog[op_idx].items for prog in self.programs]
        open_flags = [False] * self.batch_size
        open_shapes: list[tuple[int, ...] | None] = [None] * self.batch_size

        next_gen = next_op.spec if isinstance(next_op, _GenOp) else None
        next_kind, next_target = _classify_target(self.model, next_gen.modality) if exists(next_gen) else (None, None)

        for b, items in enumerate(batch_items):
            self.pending_text[b] = self.pending_disc[b] = None
            if not items:
                continue

            if exists(next_gen):
                l_kind, l_key, l_tensor = _item_info(self.model, items[-1])
                if next_kind == 'text' and l_kind == 'text' and is_tensor(l_tensor):
                    self.pending_text[b] = l_tensor.detach().clone()
                elif next_kind == 'discrete' and l_kind == 'discrete' and same_modality_key(l_key, next_gen.modality):
                    should_open, target_shape = _should_continue_discrete(
                        self.model, next_gen.modality, next_gen.shape, items[-1], default(next_gen.continue_modality, 'auto')
                    )
                    if should_open:
                        open_flags[b], open_shapes[b] = True, target_shape
                        dmod = self.model.get_discrete_modality_info(next_gen.modality)
                        toks = self.model._encode_prompt_item('discrete', l_tensor, next_gen.modality) if exists(dmod.encoder) else l_tensor
                        self.pending_disc[b] = (next_gen.modality, toks.detach().clone(), target_shape)

            if not self.cfg.return_only_generated:
                skip_tail = exists(next_gen) and ((exists(self.pending_text[b]) and bool(next_gen.include_prompt)) or open_flags[b])
                self.assembled[b].extend(items[:-1] if skip_tail else items)

        # fuse next GenOp's forced opener into this prefill/extend pass (saves a forward pass)
        fused_force = self._forced_opener(next_gen, next_kind, next_target) if (exists(next_gen) and not any(open_flags)) else None
        fused_uncond = exists(fused_force) and next_kind == 'continuous' and default(next_gen.cfg_scale, self.cfg.cfg_scale) != 1.

        self._ensure_ctxs(
            list(range(self.batch_size)), batch_items,
            force = fused_force, cache_uncond = fused_uncond,
            open_flags = open_flags, open_shapes = open_shapes, include_uncond = True,
        )

    def _step_text(self, spec: Generate, next_op: _ProgramOp | None):
        budget = default(spec.max_tokens, default(self.cfg.max_text_tokens, self.cfg.max_length))
        need_init = [b for b in range(self.batch_size) if not exists(self.ctxs[b])]
        if need_init:
            assert self.cfg.prepend_sos, 'cannot unconditionally generate text with `prepend_sos = False` and empty prompt'
            self._ensure_ctxs(need_init)

        openers, intercepts = self._text_openers(next_op)
        stop_schema = resolve_active_schema(self.model, schema = self.schema, fallback = True) if exists(spec.stop) else self.schema
        stop_ids, stop_strs, text_dec = _parse_stop_spec(spec.stop, stop_schema)

        ctrl = _StepControl(
            target_kind = 'text',
            target_key = TEXT_KEY,
            min_tokens = min(default(spec.min_tokens, 1 if exists(next_op) else 0), budget),
            allow_eos = spec.allow_eos,
            text_allowed_openers = openers,
            text_intercept_ids = intercepts,
            stop_token_ids = stop_ids,
            stop_strings = stop_strs,
            text_decoder = text_dec,
        )
        gen_samples = self._sample_hop(spec, ctrl, max_length = budget, max_text_tokens = budget)

        include_prompt = bool(spec.include_prompt)
        asm_vals, out_vals = [], []
        for b, gen_s in enumerate(gen_samples):
            gen_t = gen_s.text
            full_t = cat((self.pending_text[b].to(gen_t.device).reshape(-1), gen_t), dim = 0) if include_prompt and exists(self.pending_text[b]) else gen_t
            asm_vals.append(full_t if include_prompt else gen_t)
            out_vals.append(full_t)

        self._record_hop(TEXT_KEY, spec, asm_vals, out_vals, stop_strings = stop_strs)

    def _step_discrete(self, spec: Generate, target: ModalityKey):
        dmod = self.model.get_discrete_modality_info(target)
        forced = self._forced_opener(spec, 'discrete', target)
        need_force = [
            b for b in range(self.batch_size)
            if not exists(self.ctxs[b]) or (
                not (exists(self.ctxs[b].open_discrete) and same_modality_key(self.ctxs[b].open_discrete[0], target))
                and last_tail_token(self.ctxs[b]) != dmod.sod_id
            )
        ]
        self._ensure_ctxs(need_force, force = forced)

        include_prompt = bool(spec.include_prompt)
        keep_asm = self.unwrap_mode != 'single' or spec.output_format == 'sample'
        need_stitched = include_prompt or (keep_asm and not self.cfg.return_only_generated)
        any_open = any(exists(c.open_discrete) for c in self.ctxs)

        ctrl = _StepControl(
            target_kind = 'discrete',
            target_key = target,
            min_tokens = default(spec.min_tokens, 0 if any_open else 1),
            skip_discrete_decode = need_stitched and any(exists(p) for p in self.pending_disc) and exists(dmod.decoder),
        )
        unproc = self.cfg.return_unprocessed_modalities
        gen_samples = self._sample_hop(spec, ctrl, max_modalities = 1, return_unprocessed_modalities = unproc)
        empty = torch.empty((0,), device = self.model.device, dtype = torch.long)
        decode_disc = partial(_decode_discrete_tokens, self.model, target, return_unprocessed = unproc)

        asm_vals, out_vals = [], []
        for b, gen_s in enumerate(gen_samples):
            gen_t = default(gen_s.first(target, default = None), empty)
            pref = self.pending_disc[b]
            if not exists(pref):
                asm_vals.append((target, gen_t))
                out_vals.append(gen_t)
                continue

            _, pref_toks, target_shape = pref
            stitched = decode_disc(cat((pref_toks.to(gen_t.device).reshape(-1), gen_t.reshape(-1)), dim = 0), target_shape) if need_stitched else None
            gen_only = None if include_prompt else (decode_disc(gen_t, None) if ctrl.skip_discrete_decode else gen_t)
            asm_vals.append((target, stitched if need_stitched else gen_only))
            out_vals.append(stitched if include_prompt else gen_only)

        self._record_hop(target, spec, asm_vals, out_vals)

    def _step_continuous(self, spec: Generate, slot: int):
        assert spec.continue_modality is not True, (
            f'causal `continue_modality = True` is only supported for text and discrete modalities, '
            f'not continuous flow modality {spec.modality!r}'
        )
        mod = self.model.get_modality_info_by_slot(slot)
        mod_key = self.model.continuous_id_to_key[slot]

        if self._should_predict_shape(spec, mod):
            meta_tok = tensor([self.model.meta_id], device = self.model.device, dtype = torch.long)
            need_meta = [
                b for b in range(self.batch_size)
                if not exists(self.ctxs[b]) or last_tail_token(self.ctxs[b]) not in (self.model.meta_id, mod.som_id)
            ]
            self._ensure_ctxs(need_meta, [meta_tok] * self.batch_size, include_uncond = True)
            ctrl = _StepControl(
                target_kind = 'continuous',
                target_key = mod_key,
                predict_meta_for = (slot, mod.som_id),
                meta_char_ids = tuple(self.model.char_tokenizer('0123456789,').tolist()),
                max_meta_tokens = self.cfg.max_meta_tokens,
            )
            eff_shape = None
        else:
            forced = self._forced_opener(spec, 'continuous', slot, require_shape = True)
            eff_shape = forced[1] if isinstance(forced, tuple) else ()
            need_force = [b for b in range(self.batch_size) if not exists(self.ctxs[b]) or last_tail_token(self.ctxs[b]) != mod.som_id]
            self._ensure_ctxs(need_force, force = forced, cache_uncond = default(spec.cfg_scale, self.cfg.cfg_scale) != 1., include_uncond = True)
            ctrl = _StepControl(target_kind = 'continuous', target_key = mod_key)

        gen_samples = self._sample_hop(
            spec, ctrl,
            max_modalities = 1,
            fixed_modality_shape = eff_shape,
            init_modality_noise = self.cfg.init_modality_noise,
            modality_steps = default(spec.steps, self.cfg.modality_steps),
            return_unprocessed_modalities = self.cfg.return_unprocessed_modalities,
            velocity_guide_fn = self.cfg.velocity_guide_fn,
        )
        gen_ts = [gen_s.only(mod_key) for gen_s in gen_samples]
        self._record_hop(mod_key, spec, [(mod_key, t) for t in gen_ts], gen_ts)

    def _finalize(self) -> list[Any]:
        final_schema = resolve_active_schema(self.model, schema = self.schema)
        wrap = partial(ModalitySample, num_text_tokens = self.model.num_text_tokens, eos_id = self.model.eos_id, schema = final_schema)

        if self.unwrap_mode == 'single' and not (self.hop_outputs and self.programs[0][-1].spec.output_format == 'sample'):
            return self.hop_outputs[0]

        if self.unwrap_mode == 'list':
            if exists(self.save_to) and self.batch_size == 1 and is_path_arg(self.save_to):
                wrap(self.assembled[0]).save(self.save_to, resolve_active_schema(self.model, schema = final_schema, fallback = True))
            return [[hop[b] for hop in self.hop_outputs] for b in range(self.batch_size)]

        samples = [wrap(items) for items in self.assembled]
        return apply_free_sample_options(self.model, samples, schema = final_schema, output_format = None, save_to = self.save_to)

    def run(self):
        num_ops = len(self.programs[0])
        for i, op in enumerate(self.programs[0]):
            next_op = self.programs[0][i + 1] if i + 1 < num_ops else None
            if isinstance(op, _FeedOp):
                self._step_feed(i, next_op)
                continue
            kind, target = _classify_target(self.model, op.spec.modality)
            if kind == 'text':
                self._step_text(op.spec, next_op)
            elif kind == 'discrete':
                self._step_discrete(op.spec, target)
            else:
                self._step_continuous(op.spec, target)
        return self._finalize(), self.ctxs

# entrypoint

def _run_continuous_only(model, batch_size: int, output_modality, output_format, save_to, schema, cfg: _SampleConfig):
    assert not isinstance(output_modality, list), 'continuous-only model only supports a single `output_modality`'
    spec = _coerce_generate(output_modality, default_format = output_format)
    kind, slot = _classify_target(model, spec.modality)
    assert kind == 'continuous'
    mod_key = model.continuous_id_to_key[slot]

    generated = model.generate_modality_only(
        batch_size = batch_size,
        modality_type = mod_key,
        fixed_modality_shape = default(spec.shape, cfg.fixed_modality_shape),
        modality_steps = default(spec.steps, cfg.modality_steps),
        return_unprocessed_modalities = cfg.return_unprocessed_modalities,
        velocity_guide_fn = cfg.velocity_guide_fn,
    )
    eff_save = default(spec.save_to, save_to) if batch_size == 1 and (not exists(save_to) or is_path_arg(save_to)) else save_to
    return [
        _format_and_save(
            model, mod_key, t,
            output_format = spec.output_format, save_to = sp,
            return_unprocessed = cfg.return_unprocessed_modalities, schema = schema,
        )
        for t, sp in zip(generated.unbind(0), expand_save_paths(eff_save, batch_size))
    ]

def _extract_cond_pair(model: Transfusion, item: Any) -> tuple[ModalityKey, Tensor] | None:
    if isinstance(item, ModalityItem):
        if exists(item.loss_weight) or not is_tensor(item.tensor):
            return None
        key, value = item.key, item.tensor
    elif isinstance(item, tuple) and len(item) == 2 and is_modality_key(item[0]) and is_tensor(item[1]):
        key, value = item
    else:
        return None
    return (key, value) if key in model.continuous_key_to_id else None

def _validate_fast_gen_spec(
    model: Transfusion,
    raw_spec: Any,
    *,
    output_format: str | None,
    schema: SampleSchema | None,
    cfg: _SampleConfig,
) -> tuple[ModalityKey, tuple[int, ...], int, Generate] | None:
    spec = _coerce_generate(raw_spec, default_format = output_format)
    if spec.continue_modality is True or exists(spec.save_to) or spec.predict_shape is True:
        return None
    if default(spec.cfg_scale, cfg.cfg_scale) != 1.:
        return None

    kind, slot = _classify_target(model, spec.modality)
    if kind != 'continuous':
        return None

    mod = model.get_modality_info_by_slot(slot)
    gen_key = model.continuous_id_to_key[slot]
    explicit_shape = default(spec.shape, cfg.fixed_modality_shape)
    if not exists(explicit_shape) and model.fallback_to_default_shape_if_invalid and model.num_modalities == 1:
        return None

    eff_shape = default(explicit_shape, mod.default_shape)
    if not exists(eff_shape) or len(eff_shape) == 0:
        return None

    if not cfg.return_unprocessed_modalities and (
        (exists(spec.output_format) and spec.output_format not in ('tensor', 'sample'))
        or has_user_codec(model, gen_key, schema)
    ):
        return None

    steps = default(spec.steps, cfg.modality_steps)
    return (gen_key, eff_shape, steps, spec) if steps >= 2 else None

def _collect_rollout_step_pairs(
    prompts: list[Any] | ModalityBatch,
    output_modality: Any,
) -> tuple[list[tuple[list[Any], Any]], str] | None:
    is_batched = isinstance(prompts, ModalityBatch)

    if exists(output_modality):
        if isinstance(output_modality, list) and len(output_modality) != 1:
            return None
        raw_spec = output_modality[0] if isinstance(output_modality, list) else output_modality
        unwrap_mode = 'list' if isinstance(output_modality, list) else 'single'

        if is_batched:
            items = list(prompts)
            return ([([items[0]], raw_spec)], unwrap_mode) if len(items) == 1 else None

        rows = [list(p) if isinstance(p, (list, ModalitySample)) else ([p] if exists(p) else []) for p in prompts]
        if not rows or any(len(r) != 1 for r in rows):
            return None
        return [([r[0] for r in rows], raw_spec)], unwrap_mode

    if is_batched:
        items = list(prompts)
        if len(items) < 2 or not divisible_by(len(items), 2):
            return None
        if any(not isinstance(items[h + 1], Generate) for h in range(0, len(items), 2)):
            return None
        return [([items[h]], items[h + 1]) for h in range(0, len(items), 2)], 'sample'

    if not prompts or not isinstance(prompts[0], list):
        return None
    n_items = len(prompts[0])
    if n_items < 2 or not divisible_by(n_items, 2) or any(not isinstance(p, list) or len(p) != n_items for p in prompts):
        return None

    step_pairs = []
    for h in range(0, n_items, 2):
        spec_h = prompts[0][h + 1]
        if not isinstance(spec_h, Generate) or any(p[h + 1] != spec_h for p in prompts[1:]):
            return None
        step_pairs.append(([p[h] for p in prompts], spec_h))
    return step_pairs, 'sample'

def _extract_fast_rollout_spec(
    model: Transfusion,
    prompts: list[Any] | ModalityBatch,
    *,
    output_modality: Any,
    output_format: str | None,
    schema: SampleSchema | None,
    cfg: _SampleConfig,
) -> tuple[ModalityKey, Tensor, ModalityKey, tuple[int, ...], int, str, Generate] | None:
    collected = _collect_rollout_step_pairs(prompts, output_modality)
    if not exists(collected):
        return None

    step_pairs, unwrap_mode = collected
    is_batched = isinstance(prompts, ModalityBatch)
    cond_key: ModalityKey | None = None
    gen_info = None
    step_tensors: list[Tensor] = []

    for cond_col, raw_spec in step_pairs:
        gi = _validate_fast_gen_spec(model, raw_spec, output_format = output_format, schema = schema, cfg = cfg)
        if not exists(gi):
            return None
        if not exists(gen_info):
            gen_info = gi
        elif gi[:3] != gen_info[:3]:
            return None

        pairs = [_extract_cond_pair(model, it) for it in cond_col]
        if any(not exists(pr) for pr in pairs):
            return None

        cond_key = default(cond_key, pairs[0][0])
        if any(k != cond_key for k, _ in pairs):
            return None

        ts = [t for _, t in pairs]
        if any(t.shape != ts[0].shape for t in ts):
            return None

        step_t = ts[0] if is_batched else torch.stack(ts, dim = 0)
        if step_tensors and step_t.shape != step_tensors[0].shape:
            return None
        step_tensors.append(step_t)

    gen_key, gen_shape, steps, gen_spec = gen_info
    return cond_key, torch.stack(step_tensors, dim = 1), gen_key, gen_shape, steps, unwrap_mode, gen_spec

def _try_fast_continuous_rollout(
    model: Transfusion,
    prompts: list[Any] | ModalityBatch,
    *,
    output_modality: Any,
    output_format: str | None,
    save_to: Any,
    prefilled_list: list[PrefilledContext | None],
    uncond_prompts_list: list[Any],
    schema: SampleSchema | None,
    return_prefilled: bool,
    cfg: _SampleConfig,
):
    """ Fast KV-workspace path for uniform interleaved `[cond_mod, Generate(gen_mod)] * H` continuous rollouts. """
    if (
        return_prefilled
        or model.num_text_tokens == 0
        or exists(save_to)
        or exists(cfg.velocity_guide_fn)
        or model.has_non_default_attn_rules
        or model.odeint_fn is not model._default_odeint_fn
        or model._odeint_kwargs.get('method', 'dopri5') != 'euler'
        or 'options' in model._odeint_kwargs
        or cfg.commit_context_time != 1.
        or any(exists(up) for up in uncond_prompts_list)
        or not prefilled_list
        or not all(
            exists(c)
            and not c.has_forced_tail
            and not c.has_pad_roles
            and not exists(c.cache_no_pos_keys)
            and not exists(c.open_discrete)
            and c.context_time == 1.
            for c in prefilled_list
        )
    ):
        return None

    prefix_len, tokens_seen = prefilled_list[0].seq_len, prefilled_list[0].tokens_seen
    if not all(c.seq_len == prefix_len and c.tokens_seen == tokens_seen for c in prefilled_list):
        return None

    parsed = _extract_fast_rollout_spec(
        model, prompts,
        output_modality = output_modality,
        output_format = output_format,
        schema = schema,
        cfg = cfg,
    )
    if not exists(parsed):
        return None

    cond_key, cond_latents, gen_key, gen_shape, steps, unwrap_mode, gen_spec = parsed
    out = model._rollout_continuous_kv(
        prefilled_list, cond_key, cond_latents, gen_key, gen_shape,
        modality_steps = steps,
        init_modality_noise = cfg.init_modality_noise,
        return_unprocessed_modalities = cfg.return_unprocessed_modalities,
    )

    if unwrap_mode == 'single' and gen_spec.output_format != 'sample':
        return list(out[:, 0].unbind(0))
    if unwrap_mode == 'list':
        return [[t] for t in out[:, 0].unbind(0)]

    final_schema = resolve_active_schema(model, schema = schema)
    wrap = partial(
        ModalitySample,
        num_text_tokens = model.num_text_tokens,
        eos_id = model.eos_id,
        schema = final_schema,
        _trusted = True,
    )
    if cfg.return_only_generated:
        return [wrap([(gen_key, t) for t in row.unbind(0)]) for row in out.unbind(0)]
    return [
        wrap([item for c_t, g_t in zip(c_row.unbind(0), g_row.unbind(0)) for item in ((cond_key, c_t), (gen_key, g_t))])
        for c_row, g_row in zip(cond_latents.unbind(0), out.unbind(0))
    ]

def run_sampling_program(
    model: Transfusion,
    prompts: list[Any] | ModalityBatch,
    *,
    output_modality: Any = None,
    output_format: str | None = None,
    save_to: Any = None,
    continue_modality: bool | Literal['auto'] = 'auto',
    include_prompt: bool = False,
    prefilled_list: list[PrefilledContext | None],
    uncond_prompts_list: list[Any],
    schema: SampleSchema | None = None,
    codecs: Mapping[ModalityKey, FieldCodec] | None = None,
    return_prefilled: bool = False,
    **sampling_kwargs
):
    cfg = _SampleConfig(**sampling_kwargs)
    active_schema = resolve_active_schema(model, schema = schema, codecs = codecs)

    fast_out = _try_fast_continuous_rollout(
        model, prompts,
        output_modality = output_modality,
        output_format = output_format,
        save_to = save_to,
        prefilled_list = prefilled_list,
        uncond_prompts_list = uncond_prompts_list,
        schema = active_schema,
        return_prefilled = return_prefilled,
        cfg = cfg,
    )
    if exists(fast_out):
        return fast_out

    if isinstance(prompts, ModalityBatch):
        prompts = prompts.unbind()

    if model.num_text_tokens == 0 and model.num_discrete_modalities == 0 and exists(output_modality):
        assert not return_prefilled, '`return_prefilled` is not supported when `num_text_tokens == 0` and `num_discrete_modalities == 0`'
        return _run_continuous_only(model, len(prompts), output_modality, output_format, save_to, active_schema, cfg)

    programs, unwrap_mode = _compile_batch_programs(
        model, prompts,
        output_modality = output_modality, output_format = output_format, save_to = save_to,
        continue_modality = continue_modality, include_prompt = include_prompt, schema = active_schema,
    )

    run = partial(_ProgramRunner, model, unwrap_mode = unwrap_mode, schema = active_schema, cfg = cfg)
    if _same_skeleton(programs):
        results, ctxs = run(programs, prefilled_list = prefilled_list, uncond_prompts_list = uncond_prompts_list, save_to = save_to).run()
    else:
        pairs = [
            run([p], prefilled_list = [pre], uncond_prompts_list = [up], save_to = sp).run()
            for p, pre, up, sp in zip(programs, prefilled_list, uncond_prompts_list, expand_save_paths(save_to, len(programs)))
        ]
        results, ctxs = [r[0] for r, _ in pairs], [c[0] for _, c in pairs]

    return (results, ctxs) if return_prefilled else results
