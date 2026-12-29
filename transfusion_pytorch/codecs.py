from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import wave
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, cat, is_tensor, tensor
from einops import rearrange
from einops.layers.torch import Rearrange

from torch_einops_utils.shape import default, exists

from .attn_rules import Chunk
from .modality_sample import (
    ModalityKey,
    ModalitySample,
    TEXT_KEY,
    _Slot,
    is_int_tensor,
    same_modality_key,
    validate_continuous_tensor,
    validate_modality_key,
    validate_token_range,
)

# lazy optional deps (keeps core transfusion-pytorch dependency-free)

def _require_numpy():
    try:
        import numpy as np
        return np
    except ImportError as exc:
        raise ImportError('numpy is required for array/image conversions; install `numpy`') from exc

def _require_pil():
    try:
        from PIL import Image
        return Image
    except ImportError as exc:
        raise ImportError('Pillow is required for ImageCodec PIL / image file conversions; install `pillow`') from exc

def _is_numpy_array(v: Any) -> bool:
    return type(v).__module__ == 'numpy' and type(v).__name__ == 'ndarray'

def _is_pil_image(v: Any) -> bool:
    return type(v).__module__.startswith('PIL.') and hasattr(v, 'save') and hasattr(v, 'convert')

def _is_path_like(v: Any) -> bool:
    return isinstance(v, os.PathLike)

def _is_file_like(v: Any) -> bool:
    return isinstance(v, io.IOBase) or (callable(getattr(v, 'read', None)) and not isinstance(v, (str, bytes, os.PathLike)))

def _file_like_ext(f: Any) -> str | None:
    name = getattr(f, 'name', None)
    return (Path(name).suffix.lower() or None) if isinstance(name, (str, os.PathLike)) else None

def _read_stream_bytes(f: Any) -> bytes:
    data = f.read()
    return data.encode('utf-8') if isinstance(data, str) else bytes(data)

def _is_ext_repr(name: str) -> bool:
    return isinstance(name, str) and len(name) > 1 and name.startswith('.')

@contextmanager
def _temp_path(suffix: str, data: bytes | None = None):
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix = suffix, delete = False) as tmp:
            if exists(data):
                tmp.write(data)
            path = Path(tmp.name)
        yield path
    finally:
        if exists(path):
            path.unlink(missing_ok = True)

Transform = Callable[[Any], Any] | str | tuple[str, Mapping[str, int]]

def _as_transform(fn: Transform) -> Callable[[Any], Any]:
    if isinstance(fn, str):
        return Rearrange(fn)
    if isinstance(fn, tuple) and len(fn) == 2 and isinstance(fn[0], str) and isinstance(fn[1], Mapping):
        return Rearrange(fn[0], **fn[1])
    return fn

def _normalize_ext(ext: str) -> str:
    ext = ext.strip().lower()
    assert len(ext) > 0, 'file extension cannot be empty'
    return ext if ext.startswith('.') else f'.{ext}'

# FieldCodec: typed representation graph + file I/O + tensor contract

class FieldCodec:
    """
    Representation graph & tensor contract for a single modality field.
    Resolves multi-hop conversions (e.g. `path -> pil -> numpy -> tensor`) via shortest-path BFS
    and fails loudly on missing, unsupported, or ambiguous transforms.
    """

    def __init__(
        self,
        *,
        name: ModalityKey | None = None,
        encode: Transform | None = None,
        decode: Transform | None = None,
        raw_repr: str = 'raw',
        default_decoded_repr: str | None = None,
        kind: Literal['text', 'continuous', 'discrete', 'learned'] | None = None,
        dtype: torch.dtype | None = None,
        num_dim: int | None = None,
        dim_latent: int | None = None,
        channel_first: bool | None = None,
        num_tokens: int | None = None,
        default_shape: tuple[int, ...] | int | None = None,
        file_ext: str | Sequence[str] | None = None,
        load: Callable[[Path], Any] | None = None,
        save: Callable[[Any, Path], None] | None = None,
        default_file_ext: str | None = None,
    ):
        assert not (exists(num_tokens) and exists(dim_latent)), 'FieldCodec cannot specify both `num_tokens` and `dim_latent`'
        if not exists(kind):
            kind = 'discrete' if exists(num_tokens) else ('continuous' if exists(dim_latent) else None)
        assert not (kind == 'continuous' and exists(num_tokens)), 'continuous FieldCodec cannot specify `num_tokens`'
        assert not (kind in ('discrete', 'text') and exists(dim_latent)), f'{kind} FieldCodec cannot specify `dim_latent`'
        if exists(default_shape):
            assert not isinstance(default_shape, bool), '`default_shape` cannot be a bool'
            default_shape = (default_shape,) if isinstance(default_shape, int) else tuple(default_shape)
            assert all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in default_shape), (
                f'`default_shape` entries must be positive ints, received {default_shape!r}'
            )

        self.name = name
        self.kind = kind
        self.dtype = dtype
        self.num_dim = num_dim
        self.dim_latent = dim_latent
        self.channel_first = channel_first
        self.num_tokens = num_tokens
        self.default_shape = default_shape
        self.default_decoded_repr = default_decoded_repr
        self.default_file_ext = _normalize_ext(default_file_ext) if exists(default_file_ext) else None

        self._edges: dict[str, dict[str, Callable[[Any], Any]]] = {}
        self._type_matchers: list[tuple[Callable[[Any], bool], str]] = []
        self._file_loaders: dict[str, tuple[str, Callable[[Path], Any]]] = {}
        self._file_savers: dict[str, tuple[str, Callable[[Any, Path], None]]] = {}

        if exists(encode):
            self.register(raw_repr, 'tensor', encode)
        if exists(decode):
            target = default(default_decoded_repr, raw_repr)
            self.register('tensor', target, decode)
            self.default_decoded_repr = target

        self._raw_repr: str | None = raw_repr if exists(encode) else (self.default_decoded_repr if exists(decode) else None)

        if exists(file_ext):
            assert exists(load) or exists(save), 'pass `load` and/or `save` when specifying `file_ext`'
            if exists(load):
                self.register_file(file_ext, repr_name = raw_repr if exists(encode) else 'tensor', load = load)
            if exists(save):
                self.register_file(file_ext, repr_name = self.default_decoded_repr if exists(decode) else 'tensor', save = save)
        else:
            assert not exists(load) and not exists(save), '`load` and `save` require `file_ext`'

    def _label(self) -> str:
        return f'field {self.name!r}' if exists(self.name) else self.__class__.__name__

    def register(self, src: str, dst: str, fn: Transform) -> FieldCodec:
        assert isinstance(src, str) and src and isinstance(dst, str) and dst, 'representation names must be non-empty strings'
        assert src != dst, f'cannot register self-edge {src!r} -> {dst!r} on {self._label()}'
        fn = _as_transform(fn)
        assert callable(fn), f'converter {src!r} -> {dst!r} on {self._label()} must be callable or einops rearrange pattern'
        self._edges.setdefault(src, {})[dst] = fn
        return self

    def register_pair(self, a: str, b: str, a_to_b: Transform, b_to_a: Transform) -> FieldCodec:
        return self.register(a, b, a_to_b).register(b, a, b_to_a)

    def register_type(self, matcher: type | Callable[[Any], bool], repr_name: str) -> FieldCodec:
        pred = (lambda v, cls = matcher: isinstance(v, cls)) if isinstance(matcher, type) else matcher
        assert callable(pred), 'type matcher must be a type or predicate callable'
        self._type_matchers.append((pred, repr_name))
        return self

    def register_file(
        self,
        extensions: str | Sequence[str],
        *,
        repr_name: str = 'tensor',
        load: Callable[[Path], Any] | None = None,
        save: Callable[[Any, Path], None] | None = None
    ) -> FieldCodec:
        exts = (extensions,) if isinstance(extensions, str) else tuple(extensions)
        assert exts, 'register_file requires at least one file extension'
        for raw_ext in exts:
            ext = _normalize_ext(raw_ext)
            if exists(load):
                assert callable(load), f'file loader for {ext!r} must be callable'
                self._file_loaders[ext] = (repr_name, load)
            if exists(save):
                assert callable(save), f'file saver for {ext!r} must be callable'
                self._file_savers[ext] = (repr_name, save)
                self.default_file_ext = default(self.default_file_ext, ext)
        return self

    @property
    def representations(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys([
            *(n for src, dsts in self._edges.items() for n in (src, *dsts)),
            *(rep for rep, _ in self._file_loaders.values()),
            *(rep for rep, _ in self._file_savers.values()),
            'tensor',
        ]))

    def _accepts_str_content(self) -> bool:
        raw_repr = self._raw_repr or ('raw' if 'raw' in self._edges else None)
        return ('str' in self._edges) or exists(raw_repr)

    def infer_repr(self, value: Any) -> str:
        if _is_path_like(value):
            return 'path'
        if _is_file_like(value):
            return 'file'
        for pred, name in reversed(self._type_matchers):
            if pred(value):
                return name
        if is_tensor(value):
            return 'tensor'

        if isinstance(value, str) and not self._accepts_str_content() and self._file_loaders:
            return 'path'

        builtin = (
            'str' if isinstance(value, str) else
            'dict' if (isinstance(value, dict) or is_dataclass(value)) else
            'numpy' if _is_numpy_array(value) else
            'pil' if _is_pil_image(value) else
            None
        )
        raw_repr = self._raw_repr or ('raw' if 'raw' in self._edges else None)
        if exists(builtin) and (builtin in self._edges or builtin == self.default_decoded_repr or not exists(raw_repr)):
            return builtin
        if exists(raw_repr):
            return raw_repr

        raise AssertionError(
            f'cannot infer representation for {type(value).__name__} on {self._label()}; '
            f'registered: {self.representations}. Pass `src = ...` or `.register_type(...)`.'
        )

    def _bfs_paths(self, src: str, dst: str) -> list[list[tuple[str, str, Callable[[Any], Any]]]]:
        if src == dst:
            return [[]]

        queue: deque[tuple[str, list[tuple[str, str, Callable[[Any], Any]]]]] = deque([(src, [])])
        best_depth: dict[str, int] = {src: 0}
        found: list[list[tuple[str, str, Callable[[Any], Any]]]] = []
        min_len: int | None = None

        while queue:
            node, path = queue.popleft()
            if exists(min_len) and len(path) >= min_len:
                continue
            for nxt, fn in self._edges.get(node, {}).items():
                step_path = [*path, (node, nxt, fn)]
                if nxt == dst:
                    min_len = len(step_path)
                    found.append(step_path)
                elif not exists(best_depth.get(nxt)) or len(step_path) <= best_depth[nxt]:
                    best_depth[nxt] = len(step_path)
                    queue.append((nxt, step_path))

        return found

    def can_convert(self, src: str, dst: str) -> bool:
        if _is_ext_repr(dst):
            ext = dst.lower()
            return ext in self._file_savers and self.can_convert(src, self._file_savers[ext][0])
        return len(self._bfs_paths(src, dst)) == 1

    def _matches_shape_contract(self, ndim: int, shape: tuple[int, ...]) -> bool:
        if exists(self.num_dim):
            expected_ndim = self.num_dim + 1 if self.kind == 'continuous' else self.num_dim
            if ndim != expected_ndim:
                return False
        if self.kind == 'continuous' and exists(self.dim_latent) and exists(self.channel_first):
            ch_axis = 0 if self.channel_first else -1
            if ndim == 0 or shape[ch_axis] != self.dim_latent:
                return False
        return True

    def _matches_numpy(self, arr) -> bool:
        if self.kind == 'learned' or not self.can_convert('numpy', 'tensor'):
            return False
        if self.kind in ('text', 'discrete') and arr.dtype.kind not in ('i', 'u'):
            return False
        if self.kind == 'continuous' and arr.dtype.kind != 'f':
            return False
        return self._matches_shape_contract(arr.ndim, tuple(arr.shape))

    def _matches_tensor(self, t: Tensor) -> bool:
        if self.kind != 'continuous' or is_int_tensor(t):
            return False
        return self._matches_shape_contract(t.ndim, tuple(t.shape))

    def _matches_mapping(self, value: Any) -> bool:
        return self.can_convert('dict', 'tensor')

    def matches_value(self, value: Any) -> bool:
        if self.kind == 'learned' or _is_path_like(value) or _is_file_like(value):
            return False
        if is_tensor(value):
            return self._matches_tensor(value)
        if isinstance(value, str):
            return self._accepts_str_content()
        if isinstance(value, (int, float, bool, list, tuple)):
            return False
        if _is_numpy_array(value):
            return self._matches_numpy(value)
        if _is_pil_image(value):
            return self.can_convert('pil', 'tensor')
        if isinstance(value, Mapping) or (is_dataclass(value) and not isinstance(value, type)):
            return self._matches_mapping(value)
        for pred, name in reversed(self._type_matchers):
            if pred(value):
                return self.can_convert(name, 'tensor')
        return False

    def _find_path(self, src: str, dst: str) -> list[tuple[str, str, Callable[[Any], Any]]]:
        found = self._bfs_paths(src, dst)
        if not found:
            edges = [f'{a} -> {b}' for a, dsts in self._edges.items() for b in dsts]
            raise AssertionError(
                f'cannot transform {self._label()} from {src!r} to {dst!r}: no conversion path exists. '
                f'Registered edges: {edges}'
            )
        if len(found) > 1:
            paths = [' -> '.join([src, *(b for _, b, _ in p)]) for p in found]
            raise AssertionError(
                f'ambiguous transform on {self._label()} from {src!r} to {dst!r}: '
                f'multiple shortest paths exist ({paths}); specify an intermediate step explicitly'
            )
        return found[0]

    def load_file(self, path_or_file: str | os.PathLike | Any, *, to: str | None = None, ext: str | None = None) -> Any:
        is_stream = _is_file_like(path_or_file)
        if is_stream:
            file_ext = _normalize_ext(ext) if exists(ext) else (
                _file_like_ext(path_or_file) or self.default_file_ext or next(iter(self._file_loaders), None)
            )
            src_desc = 'stream'
        else:
            p = Path(path_or_file)
            file_ext = _normalize_ext(ext) if exists(ext) else p.suffix.lower()
            src_desc = str(p)

        assert exists(file_ext) and file_ext in self._file_loaders, (
            f'unsupported file extension {file_ext!r} for {self._label()} ({src_desc}); '
            f'supported: {tuple(sorted(self._file_loaders))}'
        )
        loaded_repr, loader = self._file_loaders[file_ext]

        if is_stream:
            with _temp_path(file_ext, _read_stream_bytes(path_or_file)) as tmp:
                val = loader(tmp)
        else:
            assert p.exists(), f'file not found for {self._label()}: {p}'
            val = loader(p)

        if not exists(to) or to == loaded_repr:
            if loaded_repr == 'tensor':
                self.validate_tensor(val)
            return val
        return self.convert(val, to = to, src = loaded_repr)

    def save_file(self, value: Any, path: str | os.PathLike, *, src: str | None = None) -> Path:
        p = Path(path)
        ext = p.suffix.lower()
        assert ext in self._file_savers, (
            f'unsupported output file extension {ext!r} for {self._label()} ({p}); '
            f'supported: {tuple(sorted(self._file_savers))}'
        )
        target_repr, saver = self._file_savers[ext]
        converted = self.convert(value, to = target_repr, src = src)
        p.parent.mkdir(parents = True, exist_ok = True)
        saver(converted, p)
        return p

    def to_bytes(self, value: Any, ext: str | None = None, *, src: str | None = None) -> bytes:
        file_ext = _normalize_ext(ext) if exists(ext) else self.default_file_ext
        assert exists(file_ext) and file_ext in self._file_savers, (
            f'unsupported output format {file_ext!r} for {self._label()}; '
            f'supported file extensions: {tuple(sorted(self._file_savers))}'
        )
        target_repr, saver = self._file_savers[file_ext]
        converted = self.convert(value, to = target_repr, src = src)
        with _temp_path(file_ext) as tmp:
            saver(converted, tmp)
            return tmp.read_bytes()

    def convert(self, value: Any, to: str = 'tensor', *, src: str | None = None) -> Any:
        if _is_ext_repr(to):
            return self.to_bytes(value, ext = to, src = src)

        if (_is_path_like(value) or _is_file_like(value)) and not exists(src):
            return self.load_file(value, to = to)

        src_repr = src if exists(src) else self.infer_repr(value)
        if src_repr in ('path', 'file'):
            return self.load_file(value, to = to)

        cur = value
        path = self._find_path(src_repr, to)
        try:
            for _, _, fn in path:
                cur = fn(cur)
        except (AssertionError, ValueError, KeyError) as exc:
            if (
                isinstance(value, str)
                and '\n' not in value
                and self._file_loaders
                and Path(value).suffix.lower() in self._file_loaders
            ):
                raise type(exc)(f'{exc} (if {value!r} is a file path, pass `Path({value!r})`)') from exc
            raise

        if to == 'tensor':
            self.validate_tensor(cur)
        return cur

    def encode(self, value: Any, *, src: str | None = None) -> Tensor:
        out = self.convert(value, to = 'tensor', src = src)
        assert is_tensor(out), f'codec for {self._label()} produced {type(out).__name__} instead of Tensor'
        return out

    def decode(self, value: Tensor, *, to: str | None = None) -> Any:
        target = default(to, self.default_decoded_repr)
        assert exists(target), f'no default decoded representation on {self._label()}; pass `to = ...` ({self.representations})'
        return self.convert(value, to = target, src = 'tensor')

    def validate_tensor(self, t: Any) -> Tensor:
        label = self._label()
        assert is_tensor(t), f'{label}: expected torch.Tensor, received {type(t).__name__}'
        if exists(self.dtype):
            assert t.dtype == self.dtype, f'{label}: expected dtype {self.dtype}, received {t.dtype}'

        if self.kind == 'text':
            assert is_int_tensor(t) and t.ndim <= 1, f'{label}: text tensor must be 0D/1D int32/int64, received {t.dtype} {tuple(t.shape)}'
            if exists(self.num_tokens):
                validate_token_range(t, self.num_tokens, label = f'{label} text token IDs', ignore_index = -1)
        elif self.kind == 'discrete':
            assert is_int_tensor(t), f'{label}: discrete tensor must be int32/int64, received {t.dtype}'
            assert not exists(self.num_dim) or t.ndim == self.num_dim, f'{label}: expected {self.num_dim} dims, received {t.ndim}'
            if exists(self.num_tokens):
                validate_token_range(t, self.num_tokens, label = f'{label} discrete token IDs')
        elif self.kind == 'continuous':
            validate_continuous_tensor(
                t, label = label,
                dim_latent = self.dim_latent, num_dim = self.num_dim, channel_first = bool(self.channel_first)
            )

        return t

# built-in codecs

class TensorCodec(FieldCodec):
    """ Tensor contract + `.pt` / `.npy` serialization + Python scalar/list conversion when `kind` is known. """

    def __init__(self, **kwargs):
        kwargs.setdefault('default_decoded_repr', 'tensor')
        super().__init__(**kwargs)
        self.register_type(lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), 'scalar')
        self.register_type(lambda v: isinstance(v, (list, tuple)), 'seq')
        self.register('scalar', 'tensor', self._py_to_tensor)
        self.register('seq', 'tensor', self._py_to_tensor)
        self.register_file(
            '.pt', repr_name = 'tensor',
            load = lambda p: torch.load(p, map_location = 'cpu', weights_only = True),
            save = lambda t, p: torch.save(t.detach().cpu(), p)
        )
        self.register_pair(
            'numpy', 'tensor',
            lambda arr: torch.from_numpy(_require_numpy().array(arr, copy = True)),
            lambda t: t.detach().cpu().numpy()
        )
        self.register_file(
            '.npy', repr_name = 'numpy',
            load = lambda p: _require_numpy().load(p),
            save = lambda arr, p: _require_numpy().save(p, arr)
        )

    def _py_to_tensor(self, val: Any) -> Tensor:
        dtype = default(
            self.dtype,
            torch.long if self.kind in ('text', 'discrete') else
            torch.float32 if self.kind == 'continuous' else None
        )
        if isinstance(val, (int, float)):
            assert self.kind != 'continuous', f'{self._label()}: continuous modality expects array/tensor, received scalar {val!r}'
            val = [val]
        return tensor(val, dtype = dtype) if exists(dtype) else tensor(val)

class NumpyCodec(TensorCodec):
    """ `np.ndarray` <-> `Tensor` codec defaulting to `.npy` files. """

    def __init__(self, *, dtype: torch.dtype | None = None, **kwargs):
        kwargs.setdefault('default_decoded_repr', 'numpy')
        kwargs.setdefault('default_file_ext', '.npy')
        super().__init__(dtype = dtype, **kwargs)
        if exists(dtype):
            self.register('numpy', 'tensor', lambda arr, dt = dtype: torch.from_numpy(_require_numpy().array(arr, copy = True)).to(dtype = dt))

class TextCodec(FieldCodec):
    """ `Path(.txt)` <-> `str` <-> `Int[L]` text codec (defaults to UTF-8 byte tokens). """

    def __init__(
        self,
        encode: Callable[[str], Sequence[int] | Tensor] | None = None,
        decode: Callable[[Sequence[int] | Tensor], str] | None = None,
        *,
        tokenizer: Any = None,
        num_tokens: int | None = None,
        **kwargs
    ):
        if exists(tokenizer):
            assert not exists(encode) and not exists(decode), 'pass either `tokenizer` or `(encode, decode)`, not both'
            encode = tokenizer.encode
            decode = lambda ids: tokenizer.decode(ids.tolist() if is_tensor(ids) else list(ids))
        elif not exists(encode) and not exists(decode):
            encode = lambda s: list(s.encode('utf-8'))
            decode = lambda ids: bytes(int(i) & 0xFF for i in (ids.tolist() if is_tensor(ids) else ids)).decode('utf-8', errors = 'replace')
            num_tokens = default(num_tokens, 256)
        else:
            assert exists(encode) and exists(decode), 'TextCodec requires both `encode` and `decode`'

        self._encode_fn = encode
        self._decode_fn = decode

        kwargs.setdefault('kind', 'text')
        kwargs.setdefault('default_decoded_repr', 'str')
        kwargs.setdefault('default_file_ext', '.txt')
        super().__init__(num_tokens = num_tokens, **kwargs)
        self.register_pair('str', 'tensor', self._str_to_tensor, self._tensor_to_str)
        self.register_file(
            '.txt', repr_name = 'str',
            load = lambda p: p.read_text(encoding = 'utf-8'),
            save = lambda s, p: p.write_text(str(s), encoding = 'utf-8')
        )

    def _str_to_tensor(self, s: str) -> Tensor:
        assert isinstance(s, str), f'TextCodec expected str, received {type(s).__name__}'
        out = self._encode_fn(s)
        return out.to(dtype = torch.long).reshape(-1) if is_tensor(out) else tensor(list(out), dtype = torch.long)

    def _tensor_to_str(self, t: Tensor) -> str:
        assert is_int_tensor(t), f'TextCodec expected int32/int64 tensor, received {t.dtype}'
        return str(self._decode_fn(t.detach().cpu().reshape(-1)))

class ImageCodec(FieldCodec):
    """ `Path(.png/.jpg/...)` <-> `PIL.Image` <-> `np.ndarray` <-> `Float[C, H, W]` (or `[H, W, C]`). """

    def __init__(
        self,
        *,
        size: tuple[int, int] | int | None = None,
        channel_first: bool = True,
        value_range: tuple[float, float] = (0., 1.),
        mode: str = 'RGB',
        **kwargs
    ):
        lo, hi = value_range
        assert hi > lo, f'ImageCodec `value_range` must have high > low, received {value_range!r}'
        if exists(ch := {'L': 1, 'RGB': 3, 'RGBA': 4}.get(mode)):
            kwargs.setdefault('dim_latent', ch)
        self.size = (size, size) if isinstance(size, int) else size
        if exists(self.size):
            kwargs.setdefault('default_shape', self.size)
        kwargs.setdefault('kind', 'continuous')
        kwargs.setdefault('num_dim', 2)
        kwargs.setdefault('default_decoded_repr', 'pil')
        kwargs.setdefault('default_file_ext', '.png')
        super().__init__(channel_first = channel_first, **kwargs)

        self.value_range = value_range
        self.mode = mode

        self.register_pair('pil', 'numpy', self._pil_to_numpy, self._numpy_to_pil)
        self.register_pair('numpy', 'tensor', self._numpy_to_tensor, self._tensor_to_numpy)
        self.register_file(
            ('.png', '.jpg', '.jpeg', '.webp', '.bmp'),
            repr_name = 'pil',
            load = self._load_image,
            save = lambda im, p: im.save(p)
        )

    def _matches_numpy(self, arr) -> bool:
        if arr.ndim == 2:
            return self.mode == 'L'
        return arr.ndim == 3 and (not exists(self.dim_latent) or arr.shape[-1] == self.dim_latent)

    def _load_image(self, path: Path):
        with _require_pil().open(path) as im:
            return im.convert(self.mode).copy()

    def _pil_to_numpy(self, img):
        np = _require_numpy()
        im = img.convert(self.mode)
        if exists(self.size):
            im = im.resize((self.size[1], self.size[0]))
        arr = np.asarray(im, dtype = np.uint8)
        return arr[..., None] if arr.ndim == 2 else arr

    def _numpy_to_pil(self, arr):
        np, Image = _require_numpy(), _require_pil()
        a = np.asarray(arr)
        if a.dtype != np.uint8:
            a = np.clip(a, 0., 255.).round().astype(np.uint8)
        return Image.fromarray(a[..., 0] if (a.ndim == 3 and a.shape[-1] == 1) else a, mode = self.mode)

    def _numpy_to_tensor(self, arr) -> Tensor:
        np = _require_numpy()
        lo, hi = self.value_range
        a = np.asarray(arr, dtype = np.float32)
        if a.ndim == 2:
            a = a[..., None]
        assert a.ndim == 3, f'ImageCodec expected 2D or 3D array, received shape {a.shape}'
        if arr.dtype == np.uint8 or (a.size > 0 and a.max() > 1.0):
            a = a / 255.0
        t = torch.from_numpy(np.ascontiguousarray(a * (hi - lo) + lo)).float()
        return rearrange(t, 'h w c -> c h w').contiguous() if self.channel_first else t

    def _tensor_to_numpy(self, t: Tensor):
        lo, hi = self.value_range
        x = t.detach().cpu().float()
        assert x.ndim == 3, f'ImageCodec expected 3D image tensor, received shape {tuple(x.shape)}'
        if self.channel_first:
            x = rearrange(x, 'c h w -> h w c')
        return (((x - lo) / (hi - lo)).clamp(0., 1.) * 255.0).round().to(torch.uint8).numpy()

class AudioCodec(FieldCodec):
    """ `Path(.wav)` <-> `wav` (`Float[T]` in `[-1, 1]`) <-> optional feature `Tensor` (zero extra deps via stdlib `wave`). """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        to_features: Transform | None = None,
        from_features: Transform | None = None,
        **kwargs
    ):
        assert sample_rate > 0, f'sample_rate must be positive, received {sample_rate}'
        kwargs.setdefault('kind', 'continuous')
        if not exists(to_features) and not exists(from_features):
            kwargs.setdefault('dim_latent', 1)
            kwargs.setdefault('num_dim', 1)
            kwargs.setdefault('channel_first', False)
        kwargs.setdefault('default_decoded_repr', 'wav')
        kwargs.setdefault('default_file_ext', '.wav')
        super().__init__(**kwargs)
        self.sample_rate = sample_rate

        self.register('wav', 'tensor', to_features if exists(to_features) else (lambda w: rearrange(w, 't -> t 1') if w.ndim == 1 else w))
        if exists(from_features):
            self.register('tensor', 'wav', from_features)
        elif not exists(to_features):
            self.register('tensor', 'wav', lambda t: rearrange(t, 't 1 -> t') if (t.ndim == 2 and t.shape[-1] == 1) else t)

        self.register_file('.wav', repr_name = 'wav', load = self._load_wav, save = self._save_wav)

    def _load_wav(self, path: Path) -> Tensor:
        with wave.open(str(path), 'rb') as wf:
            n_ch, width, sr, n_frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            assert width == 2, f'AudioCodec supports 16-bit PCM WAV (sampwidth=2), received {width} for {path}'
            assert sr == self.sample_rate, f'AudioCodec expected sample_rate={self.sample_rate}, received {sr} for {path}'
            raw = wf.readframes(n_frames)
        wav = tensor(struct.unpack(f'<{n_frames * n_ch}h', raw), dtype = torch.float32) / 32768.0
        return wav.reshape(n_frames, n_ch).mean(dim = -1) if n_ch > 1 else wav

    def _save_wav(self, wav: Tensor, path: Path) -> None:
        pcm = (torch.as_tensor(wav).detach().cpu().float().reshape(-1).clamp(-1., 1.) * 32767.0).round().to(torch.int16).tolist()
        with wave.open(str(path), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(struct.pack(f'<{len(pcm)}h', *pcm))

class StructCodec(FieldCodec):
    """ Structured `dict` / dataclass <-> packed `Tensor` codec + `.json` I/O. """

    def __init__(
        self,
        fields: Mapping[str, int],
        *,
        dtype: torch.dtype = torch.float32,
        dataclass_type: type | None = None,
        **kwargs
    ):
        assert isinstance(fields, Mapping) and fields, 'StructCodec requires non-empty `fields: dict[str, int]`'
        for name, width in fields.items():
            assert isinstance(name, str) and name, f'invalid struct field name {name!r}'
            assert isinstance(width, int) and width > 0, f'struct field {name!r} width must be positive int, received {width!r}'

        self.field_specs = dict(fields)
        self.total_dim = sum(self.field_specs.values())
        self.dataclass_type = dataclass_type

        kwargs.setdefault('kind', 'continuous')
        kwargs.setdefault('dim_latent', self.total_dim)
        kwargs.setdefault('channel_first', False)
        kwargs.setdefault('default_decoded_repr', 'dict')
        kwargs.setdefault('default_file_ext', '.json')
        super().__init__(dtype = dtype, **kwargs)

        self.register_pair('dict', 'tensor', self._struct_to_tensor, self._tensor_to_struct)
        self.register_file('.json', repr_name = 'dict', load = lambda p: json.loads(p.read_text(encoding = 'utf-8')), save = self._save_json)

    def _matches_mapping(self, obj: Any) -> bool:
        if is_dataclass(obj) and not isinstance(obj, type):
            return isinstance(obj, self.dataclass_type) if exists(self.dataclass_type) else {f.name for f in dataclass_fields(obj)} == set(self.field_specs)
        return isinstance(obj, Mapping) and set(obj.keys()) == set(self.field_specs)

    @staticmethod
    def _to_mapping(obj: Any) -> Mapping[str, Any]:
        if is_dataclass(obj) and not isinstance(obj, type):
            return {f.name: getattr(obj, f.name) for f in dataclass_fields(obj)}
        assert isinstance(obj, Mapping), f'StructCodec expected dict or dataclass, received {type(obj).__name__}'
        return obj

    def _struct_to_tensor(self, obj: Any) -> Tensor:
        data = self._to_mapping(obj)
        missing = [k for k in self.field_specs if k not in data]
        extra = [k for k in data if k not in self.field_specs]
        assert not missing, f'StructCodec missing required field(s) {missing}; expected {list(self.field_specs)}'
        assert not extra, f'StructCodec received unexpected field(s) {extra}; expected {list(self.field_specs)}'

        parts, lead = [], None
        for fname, width in self.field_specs.items():
            val = data[fname]
            t = (
                val.to(dtype = self.dtype) if is_tensor(val)
                else torch.from_numpy(_require_numpy().array(val, copy = True)).to(dtype = self.dtype) if _is_numpy_array(val)
                else tensor(val, dtype = self.dtype)
            )
            if t.ndim == 0 and width == 1:
                t = t.reshape(1)
            assert t.ndim >= 1 and t.shape[-1] == width, (
                f'StructCodec field {fname!r} expected trailing dim {width}, received shape {tuple(t.shape)}'
            )
            cur_lead = tuple(t.shape[:-1])
            lead = default(lead, cur_lead)
            assert cur_lead == lead, f'StructCodec field {fname!r} leading shape {cur_lead} != {lead}'
            parts.append(t)

        return cat(parts, dim = -1)

    def _tensor_to_struct(self, t: Tensor) -> Any:
        assert is_tensor(t) and t.ndim >= 1 and t.shape[-1] == self.total_dim, (
            f'StructCodec expected trailing dim {self.total_dim}, received shape {tuple(t.shape)}'
        )
        out = dict(zip(self.field_specs, t.split(list(self.field_specs.values()), dim = -1)))
        return self.dataclass_type(**out) if exists(self.dataclass_type) else out

    def _save_json(self, obj: Any, path: Path) -> None:
        data = {
            k: (v.detach().cpu().tolist() if is_tensor(v) else (v.tolist() if _is_numpy_array(v) else v))
            for k, v in self._to_mapping(obj).items()
        }
        path.write_text(json.dumps(data), encoding = 'utf-8')

# SampleSchema: multi-field codec registry, dict/directory I/O & cross-field transforms

@dataclass
class SampleSchema:
    fields: dict[ModalityKey, FieldCodec] = field(default_factory = dict)
    default_order: tuple[ModalityKey, ...] | None = None
    cross_field: dict[tuple[ModalityKey, ModalityKey], Callable[[Any], Any]] = field(default_factory = dict)
    strict: bool = True

    def __post_init__(self):
        for key, codec in self.fields.items():
            validate_modality_key(key)
            assert isinstance(codec, FieldCodec), f'SampleSchema field {key!r} must be a FieldCodec, received {type(codec).__name__}'
            codec.name = default(codec.name, key)
        if exists(self.default_order):
            self.default_order = tuple(self.default_order)
            for key in self.default_order:
                assert key in self.fields, f'default_order key {key!r} not in SampleSchema.fields ({list(self.fields)})'

    @classmethod
    def from_model(cls, model: Any, codecs: Mapping[ModalityKey, FieldCodec] | None = None, *, strict: bool = True) -> SampleSchema:
        fields: dict[ModalityKey, FieldCodec] = {}
        if model.num_text_tokens > 0:
            fields[TEXT_KEY] = TensorCodec(name = TEXT_KEY, kind = 'text', num_tokens = model.num_text_tokens)
        for mod in model.get_all_modality_info():
            key = model.continuous_id_to_key[mod.modality_type]
            fields[key] = TensorCodec(
                name = key, kind = 'continuous',
                channel_first = None if exists(mod.encoder) else mod.channel_first_latent,
                dim_latent = None if exists(mod.encoder) else mod.dim_latent,
                num_dim = None if exists(mod.encoder) else mod.num_dim,
            )
        for dmod in model.get_all_discrete_modality_info():
            fields[dmod.key] = TensorCodec(
                name = dmod.key, kind = 'discrete',
                num_tokens = None if exists(dmod.encoder) else dmod.num_tokens,
                num_dim = None if exists(dmod.encoder) else dmod.num_dim,
            )
        for lkey in model.learned_token_keys:
            fields[lkey] = TensorCodec(name = lkey, kind = 'learned')

        schema = cls(fields = fields, strict = strict)
        if attached := getattr(model, '_codecs', None):
            schema = schema.with_codecs(attached)
        return schema.with_codecs(codecs) if exists(codecs) else schema

    def with_codecs(self, codecs: Mapping[ModalityKey, FieldCodec]) -> SampleSchema:
        merged = dict(self.fields)
        for key, codec in codecs.items():
            validate_modality_key(key)
            assert isinstance(codec, FieldCodec), f'codec for {key!r} must be a FieldCodec'
            bound = copy(codec)
            bound.name = default(bound.name, key)
            if exists(prev := merged.get(key)):
                for attr in ('kind', 'dim_latent', 'num_dim', 'num_tokens', 'channel_first'):
                    if not exists(getattr(bound, attr)):
                        setattr(bound, attr, getattr(prev, attr))
            merged[key] = bound
        return SampleSchema(fields = merged, default_order = self.default_order, cross_field = dict(self.cross_field), strict = self.strict)

    def __getitem__(self, key: ModalityKey) -> FieldCodec:
        assert key in self.fields, f'no FieldCodec registered for modality {key!r} in SampleSchema; registered: {list(self.fields)}'
        return self.fields[key]

    def __contains__(self, key: ModalityKey) -> bool:
        return key in self.fields

    def register_cross_field(self, src_key: ModalityKey, dst_key: ModalityKey, fn: Transform) -> SampleSchema:
        validate_modality_key(src_key, context = 'source field')
        validate_modality_key(dst_key, context = 'destination field')
        fn = _as_transform(fn)
        assert callable(fn), f'cross-field converter {src_key!r} -> {dst_key!r} must be callable or einops rearrange pattern'
        self.cross_field[(src_key, dst_key)] = fn
        return self

    def get_codec(self, key: ModalityKey) -> FieldCodec | None:
        if key in self.fields:
            return self.fields[key]
        assert not self.strict, f'no FieldCodec registered for modality {key!r} in SampleSchema; registered: {list(self.fields)}'
        return None

    def _candidate_keys(self, keys: Sequence[ModalityKey] | None = None) -> list[ModalityKey]:
        return [k for k in keys if k in self.fields] if exists(keys) else list(self.fields)

    def _resolve_unique_match(self, matches: list[ModalityKey], what: str, *, hint_fn = None, max_examples: int = 3) -> ModalityKey:
        fmt = hint_fn or (lambda k: f'({k!r}, value)')
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            examples = ' or '.join(fmt(k) for k in matches[:max_examples])
            raise AssertionError(
                f'ambiguous {what} matches multiple modalities {matches}; '
                f'disambiguate by passing {examples}'
            )
        registered = list(self.fields)
        raise AssertionError(
            f'cannot infer modality for {what} (registered modalities: {registered}); '
            f'specify it explicitly (e.g. {fmt(registered[0]) if registered else "(modality, value)"})'
        )

    def matching_keys_for_ext(self, ext: str, *, keys = None, for_save: bool = False) -> list[ModalityKey]:
        ext = _normalize_ext(ext)
        table = '_file_savers' if for_save else '_file_loaders'
        return [k for k in self._candidate_keys(keys) if ext in getattr(self.fields[k], table)]

    def infer_key_for_file(self, path_or_file: Any, *, keys = None, for_save: bool = False, hint_fn = None) -> ModalityKey:
        ext = Path(path_or_file).suffix.lower() if (_is_path_like(path_or_file) or isinstance(path_or_file, str)) else _file_like_ext(path_or_file)
        fmt = hint_fn or (lambda k: f'({k!r}, file)')
        assert ext, (
            f'cannot infer modality from file without extension ({path_or_file!r}); '
            f'specify it explicitly (e.g. {fmt(next(iter(self.fields), "modality"))})'
        )
        matches = self.matching_keys_for_ext(ext, keys = keys, for_save = for_save)
        return self._resolve_unique_match(matches, f'file extension {ext!r}', hint_fn = hint_fn)

    def infer_key_for_value(self, value: Any, *, keys = None, hint_fn = None) -> ModalityKey:
        if _is_path_like(value) or _is_file_like(value):
            return self.infer_key_for_file(value, keys = keys, hint_fn = hint_fn)

        matches = [k for k in self._candidate_keys(keys) if self.fields[k].matches_value(value)]
        desc = (
            f'Tensor(shape={tuple(value.shape)}, dtype={value.dtype})' if is_tensor(value) else
            f'ndarray(shape={tuple(value.shape)}, dtype={value.dtype})' if _is_numpy_array(value) else
            f'dict(keys={list(value.keys())})' if isinstance(value, Mapping) else
            type(value).__name__
        )
        return self._resolve_unique_match(matches, desc, hint_fn = hint_fn)

    def infer_key_for_format(self, fmt: str, *, keys = None, hint_fn = None) -> ModalityKey:
        candidates = self._candidate_keys(keys)
        matches = (
            self.matching_keys_for_ext(fmt, keys = candidates, for_save = True)
            if _is_ext_repr(fmt) else
            [k for k in candidates if self.fields[k].kind != 'learned' and self.fields[k].can_convert('tensor', fmt)]
        )
        return self._resolve_unique_match(matches, f'output format {fmt!r}', hint_fn = hint_fn)

    def _map_slots(
        self,
        sample: ModalitySample | Sequence[Any],
        fn: Callable[[Any, _Slot], Any],
        *,
        allow_raw: bool
    ) -> ModalitySample:
        s = sample if isinstance(sample, ModalitySample) else ModalitySample(sample, allow_raw = True)
        return ModalitySample([fn(item, slot) for item, slot in zip(s, s._slots())], allow_raw = allow_raw, schema = self)

    def encode(self, sample: ModalitySample | Sequence[Any]) -> ModalitySample:
        def step(item: Any, s: _Slot) -> Any:
            if s.is_learned:
                if self.strict:
                    self.get_codec(s.key)
                return item
            codec = self.get_codec(s.key)
            val = codec.encode(s.value) if exists(codec) else s.value
            assert is_tensor(val), f'cannot encode non-tensor payload ({type(val).__name__}) for unregistered field {s.key!r}'
            return s.rebuild(value = val, allow_raw = False)

        return self._map_slots(sample, step, allow_raw = False)

    def decode(
        self,
        sample: ModalitySample | Sequence[Any],
        *,
        to: str | Mapping[ModalityKey, str] | None = None,
        clean_text: bool = True
    ) -> ModalitySample:
        s = sample if isinstance(sample, ModalitySample) else ModalitySample(sample, allow_raw = True)
        if clean_text and exists(s._num_text_tokens):
            s = s.strip_special_tokens()

        def step(item: Any, slot: _Slot) -> Any:
            if slot.is_learned or (isinstance(to, Mapping) and slot.key not in to):
                return item
            codec = self.get_codec(slot.key)
            val = codec.decode(slot.value, to = to[slot.key] if isinstance(to, Mapping) else to) if exists(codec) else slot.value
            return slot.rebuild(value = val, allow_raw = not is_tensor(val))

        return self._map_slots(s, step, allow_raw = True)

    def transform_field(
        self,
        sample: ModalitySample,
        key: ModalityKey,
        *,
        to: str,
        src: str | None = None,
        new_key: ModalityKey | None = None
    ) -> ModalitySample:
        validate_modality_key(key)
        assert key in sample, f'field {key!r} not found in ModalitySample; available: {sample.modality_keys}'
        codec = self.get_codec(key)
        assert exists(codec), f'no FieldCodec registered for field {key!r}'
        dst_key = validate_modality_key(new_key) if exists(new_key) else key

        def step(item: Any, s: _Slot) -> Any:
            if not same_modality_key(s.key, key):
                return item
            assert not s.is_learned, f'cannot transform bare learned token marker {key!r}'
            val = codec.convert(s.value, to = to, src = src)
            return s.rebuild(key = dst_key, value = val, allow_raw = not is_tensor(val))

        return self._map_slots(sample, step, allow_raw = True)

    def convert_field(self, sample: ModalitySample, src_key: ModalityKey, dst_key: ModalityKey) -> ModalitySample:
        assert (src_key, dst_key) in self.cross_field, (
            f'no cross-field transform registered for {src_key!r} -> {dst_key!r}; registered: {list(self.cross_field)}'
        )
        fn, dst_codec = self.cross_field[(src_key, dst_key)], self.fields.get(dst_key)

        def wrapped(val: Any) -> Any:
            out = fn(val)
            return dst_codec.validate_tensor(out) if (exists(dst_codec) and is_tensor(out)) else out

        return sample.convert_field(src_key, dst_key, wrapped, allow_raw = True)

    def from_dict(self, record: Mapping[ModalityKey, Any], *, order: Sequence[ModalityKey] | None = None, encode: bool = True) -> ModalitySample:
        raw = ModalitySample.from_dict(record, order = default(order, self.default_order), allow_raw = True, schema = self)
        return self.encode(raw) if encode else raw

    def to_dict(
        self,
        sample: ModalitySample,
        *,
        decode: bool = True,
        to: str | Mapping[ModalityKey, str] | None = None,
        allow_multiple: bool = False,
        clean_text: bool = True
    ) -> dict[ModalityKey, Any]:
        target = self.decode(sample, to = to, clean_text = clean_text) if decode else sample
        return target.to_dict(decode = False, allow_multiple = allow_multiple, clean_text = clean_text)

    def save(self, sample: ModalitySample, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents = True, exist_ok = True)

        s = sample.strip_special_tokens() if exists(sample._num_text_tokens) else sample
        entries: list[dict[str, Any]] = []

        for idx, slot in enumerate(s._slots()):
            entry: dict[str, Any] = dict(key = slot.key, key_type = 'int' if isinstance(slot.key, int) else 'str', learned = slot.is_learned)
            if exists(slot.outer) and exists(slot.outer.tag):
                entry['tag'] = slot.outer.tag
            if exists(slot.loss_weight) and isinstance(slot.loss_weight, (bool, int, float)):
                entry['loss_weight'] = slot.loss_weight

            if not slot.is_learned:
                codec = self.fields.get(slot.key) or TensorCodec(name = slot.key)
                ext = codec.default_file_ext or '.pt'
                if ext not in codec._file_savers:
                    codec, ext = TensorCodec(name = slot.key), '.pt'
                filename = f'{idx:03d}_{slot.key}{ext}'
                codec.save_file(slot.value, out_dir / filename)
                entry['file'] = filename

            entries.append(entry)

        (out_dir / 'manifest.json').write_text(json.dumps(dict(version = 1, items = entries), indent = 2), encoding = 'utf-8')
        return out_dir

    def load(self, directory: str | Path, *, encode: bool = True) -> ModalitySample:
        in_dir = Path(directory)
        manifest_path = in_dir / 'manifest.json'
        assert manifest_path.exists(), f'no manifest.json found in {in_dir}'

        items: list[Any] = []
        for entry in json.loads(manifest_path.read_text(encoding = 'utf-8'))['items']:
            key: ModalityKey = int(entry['key']) if entry.get('key_type') == 'int' else str(entry['key'])
            lw, tag = entry.get('loss_weight'), entry.get('tag')

            if entry.get('learned', False):
                inner: Any = key if isinstance(key, str) else (key,)
                items.append(Chunk(inner, tag = tag, loss_weight = lw) if (exists(tag) or exists(lw)) else inner)
                continue

            fpath = in_dir / entry['file']
            codec = self.fields.get(key)
            if exists(codec) and fpath.suffix.lower() in codec._file_loaders:
                val = codec.load_file(fpath, to = 'tensor' if encode else None)
            elif fpath.suffix.lower() in ('.pt', '.npy'):
                val = TensorCodec(name = key).load_file(fpath, to = 'tensor' if encode else None)
            else:
                raise AssertionError(f'cannot load {fpath.name} for field {key!r}: no file loader registered on SampleSchema')

            item: Any = (key, val, lw) if (exists(lw) and not exists(tag)) else (key, val)
            items.append(Chunk(item, tag = tag, loss_weight = lw) if exists(tag) else item)

        sample = ModalitySample(items, allow_raw = not encode, schema = self)
        return self.encode(sample) if encode else sample
