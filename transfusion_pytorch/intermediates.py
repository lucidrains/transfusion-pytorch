from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, arange, cat, stack, tensor

from torch_einops_utils import pad_right_ndim as append_dims
from torch_einops_utils.shape import default, exists

# types & constants

ModalityKey = int | str
Span = tuple[int, int]
NoisySpan = Span | list[Span] | None
COMBINE_MODES = ('auto', 'stack', 'cat', 'list')

# helpers

def all_equal(values: Sequence) -> bool:
    return len(values) == 0 or all(value == values[0] for value in values)

def _normalize_dim(dim: int, ndim: int, operation: str, *, insert: bool = False, reserve_right: int = 0) -> int:
    span = ndim + 1 if insert else ndim
    normalized_dim = dim if dim >= 0 else span + dim
    assert 0 <= normalized_dim < span - reserve_right, f'{operation} dim {dim} out of range for tensor ndim {ndim}'
    return normalized_dim

def _is_list_of_lists(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0 and isinstance(value[0], list)

def _map_tree(tree: Any, fn: Callable[[Tensor], Any]) -> Any:
    if isinstance(tree, Tensor):
        return fn(tree)
    if isinstance(tree, list):
        return [_map_tree(item, fn) for item in tree]
    return tree

def to_shapes(tree: Any) -> Any:
    if isinstance(tree, Tensor):
        return tuple(tree.shape)
    if isinstance(tree, LayerIntermediates):
        return tree.shape
    if hasattr(tree, 'shapes') and not isinstance(tree, (list, tuple, dict)):
        return tree.shapes
    if isinstance(tree, list):
        return [to_shapes(item) for item in tree]
    if isinstance(tree, tuple):
        return tuple(to_shapes(item) for item in tree)
    if isinstance(tree, dict):
        return {key: to_shapes(value) for key, value in tree.items()}
    return tree

def _first_tensor(tree: Any) -> Tensor | None:
    if isinstance(tree, Tensor):
        return tree
    if isinstance(tree, list):
        for item in tree:
            found = _first_tensor(item)
            if exists(found):
                return found
    return None

def _stack_tree(trees: Sequence[Any], dim: int) -> Any:
    first = trees[0]
    if not exists(first):
        return None
    if isinstance(first, Tensor):
        normalized_dim = _normalize_dim(dim, first.ndim, 'stack_hiddens', insert = True)
        return stack(trees, dim = normalized_dim)
    if isinstance(first, list):
        return [_stack_tree(children, dim) for children in zip(*trees)]
    return first

def _span_signature(key: ModalityKey, clean_span: Span | None, noisy_span: NoisySpan, *, pad_text: bool = False) -> tuple:
    if not exists(clean_span):
        clean_signature = 'omitted'
    elif pad_text and key == 'text':
        clean_signature = None
    else:
        clean_signature = clean_span[1] - clean_span[0]

    if not exists(noisy_span):
        noisy_signature = None
    elif isinstance(noisy_span, list):
        noisy_signature = tuple(end - start for start, end in noisy_span)
    else:
        noisy_signature = noisy_span[1] - noisy_span[0]
    return (key, clean_signature, noisy_signature)

def spans_are_uniform(
    clean_spans: list[list[tuple[ModalityKey, int | None, int | None]]],
    noisy_spans: list[list[NoisySpan]] | None = None,
    *,
    pad_text: bool = False
) -> bool:
    signatures = []
    for batch_index, sample_clean in enumerate(clean_spans):
        sample_noisy = noisy_spans[batch_index] if exists(noisy_spans) else [None] * len(sample_clean)
        signatures.append([
            _span_signature(key, (start, end) if exists(start) else None, noisy_span, pad_text = pad_text)
            for (key, start, end), noisy_span in zip(sample_clean, sample_noisy)
        ])
    return all_equal(signatures)

# tensor combination primitives

def _combine_tensors(tensors: Sequence[Tensor], operation: str, dim: int) -> Tensor:
    ndim = tensors[0].ndim

    if operation == 'stack':
        normalized_dim = _normalize_dim(dim, ndim, 'stack', insert = True)
        assert all_equal([t.shape for t in tensors]), (
            f'cannot stack intermediates with mismatched shapes {[tuple(t.shape) for t in tensors]}'
        )
        return stack(tensors, dim = normalized_dim)

    normalized_dim = _normalize_dim(dim, ndim, 'cat')
    shapes_without_cat_dim = [
        (t.ndim, t.shape[:normalized_dim], t.shape[normalized_dim + 1:])
        for t in tensors
    ]
    assert all_equal(shapes_without_cat_dim), (
        f'cannot concat intermediates along dim {dim} with incompatible shapes {[tuple(t.shape) for t in tensors]}'
    )
    return tensors[0] if len(tensors) == 1 else cat(tensors, dim = normalized_dim)

def _combine_masks(
    masks: Sequence[Tensor | None],
    tensors: Sequence[Tensor],
    operation: str,
    dim: int
) -> Tensor | None:
    if not any(exists(mask) for mask in masks):
        return None

    filled_masks = [
        mask if exists(mask) else torch.ones(t.shape[:-1], dtype = torch.bool, device = t.device)
        for mask, t in zip(masks, tensors)
    ]
    mask_ndim = filled_masks[0].ndim
    tensor_ndim = tensors[0].ndim

    if operation == 'stack':
        normalized_dim = _normalize_dim(dim, tensor_ndim, 'stack', insert = True)
        return stack(filled_masks, dim = normalized_dim) if normalized_dim <= mask_ndim else None

    normalized_dim = _normalize_dim(dim, tensor_ndim, 'cat')
    if normalized_dim < mask_ndim:
        return filled_masks[0] if len(filled_masks) == 1 else cat(filled_masks, dim = normalized_dim)
    return None

def _combine_tree_sequence(trees: Sequence[Any], operation: str, dim: int) -> Any:
    first = trees[0]
    if not exists(first):
        assert all(not exists(tree) for tree in trees), f'cannot {operation} None and Tensor intermediates'
        return None
    if isinstance(first, Tensor):
        return _combine_tensors(trees, operation, dim)
    if isinstance(first, list):
        assert all(isinstance(tree, list) and len(tree) == len(first) for tree in trees), (
            f'cannot {operation} intermediates with mismatched structures'
        )
        return [_combine_tree_sequence(children, operation, dim) for children in zip(*trees)]
    raise AssertionError(f'unsupported intermediate leaf type {type(first)}')

def _combine_intermediates(items: Sequence[LayerIntermediates], operation: str, dim: int) -> LayerIntermediates:
    assert len(items) > 0, f'cannot {operation} empty sequence of LayerIntermediates'
    assert all(isinstance(item, LayerIntermediates) for item in items), f'all items to {operation} must be LayerIntermediates'

    if items[0]._is_stream_pair:
        assert all(item._is_stream_pair for item in items), f'cannot {operation} mixed block-causal and single-stream LayerIntermediates'
        has_clean = [exists(item.clean) for item in items]
        has_noisy = [exists(item.noisy) for item in items]
        assert all_equal(has_clean), f'cannot {operation} LayerIntermediates with inconsistent `.clean` presence'
        assert all_equal(has_noisy), f'cannot {operation} LayerIntermediates with inconsistent `.noisy` presence'
        return LayerIntermediates(
            clean = _combine_intermediates([item.clean for item in items], operation, dim) if has_clean[0] else None,
            noisy = _combine_intermediates([item.noisy for item in items], operation, dim) if has_noisy[0] else None,
            keys = items[0].keys
        )

    def combine_optional_field(attribute: str) -> Any:
        values = [getattr(item, attribute) for item in items]
        present = [exists(value) for value in values]
        assert all_equal(present), f'cannot {operation} LayerIntermediates with inconsistent `{attribute}` presence'
        return _combine_tree_sequence(values, operation, dim) if present[0] else None

    hiddens_per_item = [item.hiddens for item in items]
    has_hiddens = [exists(hiddens) for hiddens in hiddens_per_item]
    assert all_equal(has_hiddens), f'cannot {operation} LayerIntermediates with inconsistent `hiddens` presence'

    combined_hiddens = None
    if has_hiddens[0]:
        depths = [len(hiddens) for hiddens in hiddens_per_item]
        assert all_equal(depths), f'cannot {operation} LayerIntermediates with differing depths {sorted(set(depths))}'
        combined_hiddens = [
            _combine_tree_sequence(layer_items, operation, dim)
            for layer_items in zip(*hiddens_per_item)
        ]

    combined_masks = None
    if any(exists(item.masks) for item in items) and all(isinstance(item._reference_layer, Tensor) for item in items):
        tensors = [item._reference_layer for item in items]
        masks = [item.masks if isinstance(item.masks, Tensor) else None for item in items]
        combined_masks = _combine_masks(masks, tensors, operation, dim)

    return LayerIntermediates(
        hiddens = combined_hiddens,
        last_hidden = combine_optional_field('last_hidden'),
        initial_embeds = combine_optional_field('initial_embeds'),
        masks = combined_masks,
        keys = items[0].keys,
        batched = items[0].batched if operation == 'cat' else True
    )

def stack_intermediates(items: Sequence[LayerIntermediates], dim: int = 0) -> LayerIntermediates:
    return _combine_intermediates(items, 'stack', dim)

def cat_intermediates(items: Sequence[LayerIntermediates], dim: int = -2) -> LayerIntermediates:
    return _combine_intermediates(items, 'cat', dim)

# modality extraction & combination helpers

def _collect_modality_indices(keys: Any, target_key: ModalityKey) -> tuple[bool, Any]:
    if not isinstance(keys, list):
        return False, keys == target_key
    if _is_list_of_lists(keys):
        return True, [[slot for slot, key in enumerate(row) if key == target_key] for row in keys]
    return False, [slot for slot, key in enumerate(keys) if key == target_key]

def _extract_layer_and_masks(
    layer_tree: Any,
    masks_tree: Any,
    indices: Any,
    is_per_sample: bool
) -> tuple[Any, Any]:
    if not exists(layer_tree):
        return None, None
    if isinstance(indices, bool):
        return (layer_tree, masks_tree) if indices else (None, None)

    has_masks = exists(masks_tree)
    if is_per_sample:
        extracted = [
            [row[slot] for slot in row_indices if exists(row[slot])]
            for row, row_indices in zip(layer_tree, indices)
        ]
        extracted_masks = [
            [mask_row[slot] for slot in row_indices if exists(row[slot])]
            for row, mask_row, row_indices in zip(layer_tree, masks_tree, indices)
        ] if has_masks else None
        return extracted, extracted_masks

    extracted = [layer_tree[slot] for slot in indices if exists(layer_tree[slot])]
    extracted_masks = [masks_tree[slot] for slot in indices if exists(layer_tree[slot])] if has_masks else None
    return extracted, extracted_masks

def _combine_selected_layer(
    extracted: Any,
    combine: str,
    *,
    is_per_sample: bool,
    target_key: ModalityKey,
    stack_dim: int = 1,
    masks_extracted: Any = None
) -> tuple[Any, Any]:
    if not isinstance(extracted, list):
        return extracted, masks_extracted

    if is_per_sample:
        if combine == 'list':
            return extracted, masks_extracted

        flat_tensors = [t for row in extracted for t in row]
        flat_masks = [m for row in masks_extracted for m in row] if exists(masks_extracted) else None

        if combine == 'cat':
            assert len(flat_tensors) > 0, f'no tensors present for modality {target_key!r}'
            combined_mask = _combine_masks(flat_masks, flat_tensors, 'cat', -2) if exists(flat_masks) else None
            return _combine_tensors(flat_tensors, 'cat', -2), combined_mask

        counts = [len(row) for row in extracted]
        shapes_per_row = [[t.shape for t in row] for row in extracted]
        uniform_counts = len(counts) > 0 and counts[0] > 0 and all_equal(counts)
        uniform_shapes = uniform_counts and all_equal(shapes_per_row) and all_equal(shapes_per_row[0])

        if combine == 'stack' or uniform_shapes:
            assert uniform_shapes, f'cannot stack modality {target_key!r} with ragged shapes across batch: {shapes_per_row}'
            if combine == 'auto' and counts[0] == 1:
                return _combine_tensors([row[0] for row in extracted], 'stack', 0), None
            stacked_rows = [_combine_tensors(row, 'stack', 0) for row in extracted]
            return _combine_tensors(stacked_rows, 'stack', 0), None

        return extracted, masks_extracted

    # flat list (uniform batch with `stack_dim = 1`, or separated single-tensor with `stack_dim = 0`)

    if len(extracted) == 0:
        return None, None

    if combine == 'list':
        return extracted, masks_extracted

    if combine == 'cat':
        combined_mask = _combine_masks(masks_extracted, extracted, 'cat', -2) if exists(masks_extracted) else None
        return _combine_tensors(extracted, 'cat', -2), combined_mask

    if combine == 'auto' and len(extracted) == 1:
        single_mask = masks_extracted[0] if exists(masks_extracted) else None
        return extracted[0], single_mask

    if combine == 'stack' or all_equal([t.shape for t in extracted]):
        combined_mask = _combine_masks(masks_extracted, extracted, 'stack', stack_dim) if exists(masks_extracted) else None
        return _combine_tensors(extracted, 'stack', stack_dim), combined_mask

    return extracted, masks_extracted

# main intermediates container

@dataclass
class LayerIntermediates:
    hiddens: list[Any] | None = None          # length depth; each layer mirrors input structure with Float tensors (or None in .noisy)
    last_hidden: Any | None = None            # post-final-norm; same structure as one layer of `hiddens`
    initial_embeds: Any | None = None         # pre-layer-0 input embeddings; same structure as one layer of `hiddens`
    masks: Any | None = None                  # same structure; Bool tensor where text was padded, else None
    keys: Any | None = None                   # same structure; modality key at each slot ('text', 'video', ...)
    clean: LayerIntermediates | None = None   # block-causal clean/context stream
    noisy: LayerIntermediates | None = None   # block-causal noisy flow stream (None if batch has no diffused tokens)
    batched: bool = field(default = True, repr = False)

    @property
    def _reference_layer(self) -> Any:
        first_hidden = self.hiddens[0] if self.hiddens else None
        for candidate in (self.last_hidden, self.initial_embeds, first_hidden):
            if exists(candidate):
                return candidate
        return None

    @property
    def _reference_tensor(self) -> Tensor | None:
        return _first_tensor(self._reference_layer)

    @property
    def _is_stream_pair(self) -> bool:
        return not exists(self._reference_layer) and (exists(self.clean) or exists(self.noisy))

    @property
    def _has_batch_dim(self) -> bool:
        reference = self._reference_layer
        return self.batched and isinstance(reference, Tensor) and reference.ndim >= 3

    @property
    def all_hiddens(self) -> list[Any]:
        return [*(self.hiddens or ()), *((self.last_hidden,) if exists(self.last_hidden) else ())]

    @property
    def shape(self) -> Any:
        if self._is_stream_pair:
            return {
                'clean': self.clean.shape if exists(self.clean) else None,
                'noisy': self.noisy.shape if exists(self.noisy) else None
            }
        return to_shapes(self._reference_layer)

    @property
    def ndim(self) -> int | None:
        reference = self._reference_layer
        return reference.ndim if isinstance(reference, Tensor) else None

    @property
    def mask(self) -> Tensor | None:
        return self.masks if isinstance(self.masks, Tensor) else None

    @property
    def modality_keys(self) -> tuple[ModalityKey, ...]:
        if exists(self.clean) or exists(self.noisy):
            seen: list[ModalityKey] = []
            for stream in (self.clean, self.noisy):
                if exists(stream):
                    for key in stream.modality_keys:
                        if key not in seen:
                            seen.append(key)
            return tuple(seen)
        if not exists(self.keys):
            return ()

        reference = self._reference_layer
        if not isinstance(self.keys, list):
            return (self.keys,) if (not exists(reference) or exists(_first_tensor(reference))) else ()

        seen = []

        def collect(keys_node: Any, values_node: Any):
            if isinstance(keys_node, list):
                children = values_node if isinstance(values_node, list) else [None] * len(keys_node)
                for key_child, value_child in zip(keys_node, children):
                    collect(key_child, value_child)
                return
            if exists(reference) and not exists(values_node):
                return
            if keys_node not in seen:
                seen.append(keys_node)

        collect(self.keys, reference)
        return tuple(seen)

    def layer(self, layer_index: int) -> Any:
        if self._is_stream_pair:
            return {
                'clean': self.clean.layer(layer_index) if exists(self.clean) else None,
                'noisy': self.noisy.layer(layer_index) if exists(self.noisy) else None
            }
        assert exists(self.hiddens) and len(self.hiddens) > 0, 'no layer `hiddens` present'
        return self.hiddens[layer_index]

    def stack_hiddens(
        self,
        dim: int = 0,
        *,
        layers: Sequence[int] | None = None,
        include_initial: bool = False,
        include_last: bool = False
    ) -> Any:
        if self._is_stream_pair:
            return {
                'clean': self.clean.stack_hiddens(dim, layers = layers, include_initial = include_initial, include_last = include_last) if exists(self.clean) else None,
                'noisy': self.noisy.stack_hiddens(dim, layers = layers, include_initial = include_initial, include_last = include_last) if exists(self.noisy) else None
            }

        if include_initial:
            assert exists(self.initial_embeds), '`initial_embeds` is None'
        if include_last:
            assert exists(self.last_hidden), '`last_hidden` is None'

        if exists(layers):
            assert exists(self.hiddens) and len(self.hiddens) > 0, 'no layer `hiddens` present'
            selected_hiddens = [self.hiddens[layer_index] for layer_index in layers]
        else:
            selected_hiddens = list(self.hiddens or ())

        trees = [
            *((self.initial_embeds,) if include_initial else ()),
            *selected_hiddens,
            *((self.last_hidden,) if include_last else ())
        ]
        assert len(trees) > 0, 'no hidden tensors available to stack'
        return _stack_tree(trees, dim)

    # tree-wide transforms

    def _map_fields(self, fn: Callable[[Tensor], Tensor], *, map_masks: bool = False) -> LayerIntermediates:
        mapped_masks = _map_tree(self.masks, fn) if (map_masks and exists(self.masks)) else self.masks
        return LayerIntermediates(
            hiddens = [_map_tree(layer, fn) for layer in self.hiddens] if exists(self.hiddens) else None,
            last_hidden = _map_tree(self.last_hidden, fn) if exists(self.last_hidden) else None,
            initial_embeds = _map_tree(self.initial_embeds, fn) if exists(self.initial_embeds) else None,
            masks = mapped_masks,
            keys = self.keys,
            batched = self.batched
        )

    def map(self, fn: Callable[[Tensor], Tensor]) -> LayerIntermediates:
        mapped = self._map_fields(fn, map_masks = False)
        if exists(self.clean):
            mapped.clean = self.clean.map(fn)
        if exists(self.noisy):
            mapped.noisy = self.noisy.map(fn)
        return mapped

    def _map_all(self, fn: Callable[[Tensor], Tensor], *, map_masks: bool = True) -> LayerIntermediates:
        mapped = self._map_fields(fn, map_masks = map_masks)
        if not map_masks and exists(self.masks):
            reference = mapped._reference_tensor
            if exists(reference):
                device = reference.device
                mapped.masks = _map_tree(self.masks, lambda mask: mask.to(device = device))
        if exists(self.clean):
            mapped.clean = self.clean._map_all(fn, map_masks = map_masks)
        if exists(self.noisy):
            mapped.noisy = self.noisy._map_all(fn, map_masks = map_masks)
        return mapped

    def detach(self) -> LayerIntermediates:
        return self._map_all(Tensor.detach)

    def clone(self) -> LayerIntermediates:
        return self._map_all(Tensor.clone)

    def cpu(self) -> LayerIntermediates:
        return self._map_all(Tensor.cpu)

    def to(self, *args, **kwargs) -> LayerIntermediates:
        return self._map_all(lambda t: t.to(*args, **kwargs), map_masks = False)

    # modality selection & clean/noisy alignment helpers

    def select(self, modality: ModalityKey, *, combine: str = 'auto') -> LayerIntermediates:
        assert combine in COMBINE_MODES, f'invalid `combine` {combine!r}, must be one of {COMBINE_MODES}'

        if exists(self.clean) or exists(self.noisy):
            def select_optional(stream: LayerIntermediates | None) -> LayerIntermediates | None:
                if not exists(stream) or modality not in stream.modality_keys:
                    return None
                candidate = stream._select_stream(modality, combine = combine, allow_empty = True)
                return candidate if exists(candidate._reference_tensor) else None

            selected_clean = select_optional(self.clean)
            selected_noisy = select_optional(self.noisy)
            assert exists(selected_clean) or exists(selected_noisy), (
                f'modality {modality!r} not found in intermediates; available: {self.modality_keys}'
            )
            return LayerIntermediates(clean = selected_clean, noisy = selected_noisy, keys = modality)

        return self._select_stream(modality, combine = combine, allow_empty = False)

    def _transform_layers(self, transform: Callable[[Any], tuple[Any, Any]]) -> tuple[list[Any] | None, Any, Any, Any]:
        out_masks = None
        out_hiddens = None
        if exists(self.hiddens):
            out_hiddens = []
            for layer in self.hiddens:
                layer_out, layer_mask = transform(layer)
                out_hiddens.append(layer_out)
                out_masks = layer_mask

        out_last = None
        if exists(self.last_hidden):
            out_last, out_masks = transform(self.last_hidden)

        out_initial = None
        if exists(self.initial_embeds):
            out_initial, layer_mask = transform(self.initial_embeds)
            out_masks = default(out_masks, layer_mask)

        return out_hiddens, out_last, out_initial, out_masks

    def _select_stream(self, modality: ModalityKey, *, combine: str = 'auto', allow_empty: bool = False) -> LayerIntermediates:
        assert exists(self.keys), 'cannot select modality on unsegmented LayerIntermediates (pass `split_intermediates = True`)'
        is_per_sample, indices = _collect_modality_indices(self.keys, modality)

        has_match = (
            indices if isinstance(indices, bool)
            else (any(len(row) > 0 for row in indices) if is_per_sample else len(indices) > 0)
        )
        assert allow_empty or has_match, f'modality {modality!r} not found in intermediates; available: {self.modality_keys}'

        stack_dim = 1 if self.batched else 0

        def transform_layer(layer_tree: Any) -> tuple[Any, Any]:
            extracted, extracted_masks = _extract_layer_and_masks(layer_tree, self.masks, indices, is_per_sample)
            if allow_empty and not exists(_first_tensor(extracted)):
                return None, None
            return _combine_selected_layer(
                extracted,
                combine,
                is_per_sample = is_per_sample,
                target_key = modality,
                stack_dim = stack_dim,
                masks_extracted = extracted_masks
            )

        selected_hiddens, selected_last, selected_initial, selected_masks = self._transform_layers(transform_layer)
        reference_out = default(selected_last, selected_hiddens[0] if selected_hiddens else None)
        result_batched = (self.batched and not is_per_sample) or (isinstance(reference_out, Tensor) and combine != 'cat')

        return LayerIntermediates(
            hiddens = selected_hiddens if (exists(selected_hiddens) and any(exists(x) for x in selected_hiddens)) else None,
            last_hidden = selected_last,
            initial_embeds = selected_initial,
            masks = selected_masks,
            keys = modality,
            batched = result_batched
        )

    def by_modality(self, *, combine: str = 'auto') -> dict[ModalityKey, LayerIntermediates]:
        return {key: self.select(key, combine = combine) for key in self.modality_keys}

    def iter_clean_noisy(
        self,
        clean_layer: int | None = None,
        noisy_layer: int | None = None,
        *,
        modality: ModalityKey | Sequence[ModalityKey] | None = None,
        return_keys: bool = False
    ) -> Iterator[tuple[Tensor, Tensor] | tuple[ModalityKey, Tensor, Tensor]]:
        assert exists(self.clean), '`iter_clean_noisy` requires block-causal intermediates (`.clean` is None)'
        if not exists(self.noisy):
            return
        assert exists(self.clean.keys), '`iter_clean_noisy` requires segmented intermediates (`split_intermediates = True`)'

        allowed_keys = None
        if exists(modality):
            allowed_keys = {modality} if isinstance(modality, (str, int)) else set(modality)

        clean_tree = self.clean.layer(clean_layer) if exists(clean_layer) else self.clean.last_hidden
        noisy_tree = self.noisy.layer(noisy_layer) if exists(noisy_layer) else self.noisy.last_hidden
        assert exists(clean_tree) and exists(noisy_tree), 'requested clean/noisy hidden tensors are None'

        def walk(keys_node: Any, clean_node: Any, noisy_node: Any):
            if isinstance(keys_node, list):
                for key_child, clean_child, noisy_child in zip(keys_node, clean_node, noisy_node):
                    yield from walk(key_child, clean_child, noisy_child)
                return

            if not exists(noisy_node) or not exists(clean_node):
                return
            if exists(allowed_keys) and keys_node not in allowed_keys:
                return
            yield (keys_node, clean_node, noisy_node) if return_keys else (clean_node, noisy_node)

        yield from walk(self.clean.keys, clean_tree, noisy_tree)

    # stack / cat / unbind on LayerIntermediates

    def _apply_to_streams(self, fn: Callable[[LayerIntermediates], LayerIntermediates]) -> LayerIntermediates:
        return LayerIntermediates(
            clean = fn(self.clean) if exists(self.clean) else None,
            noisy = fn(self.noisy) if exists(self.noisy) else None,
            keys = self.keys
        )

    def stack(self, dim: int | None = None) -> LayerIntermediates:
        if self._is_stream_pair:
            return self._apply_to_streams(lambda stream: stream.stack(dim = dim))

        reference = self._reference_layer
        assert exists(reference), 'cannot stack empty LayerIntermediates'

        if isinstance(reference, list):
            if _is_list_of_lists(reference):
                return self._combine_self_list('stack', dim = dim)
            first_tensor = _first_tensor(reference)
            assert exists(first_tensor), 'cannot stack empty LayerIntermediates'
            target_dim = default(dim, 1 if (self.batched and first_tensor.ndim >= 3) else 0)
            return self._combine_self_list('stack', dim = target_dim)

        result_batched = self.batched
        if not exists(dim):
            result_batched = self._has_batch_dim
            min_stacked_ndim = 4 if result_batched else 3
            if reference.ndim >= min_stacked_ndim:
                return self
            assert reference.ndim == min_stacked_ndim - 1, f'cannot infer stack dim for tensor ndim {reference.ndim}'
            dim = 1 if result_batched else 0

        normalized_dim = _normalize_dim(dim, reference.ndim, 'stack', insert = True)
        stacked_mask = self.mask.unsqueeze(normalized_dim) if (exists(self.mask) and normalized_dim <= self.mask.ndim) else None
        mapped = self._map_fields(lambda t: t.unsqueeze(normalized_dim))
        mapped.masks = stacked_mask
        mapped.batched = result_batched
        return mapped

    def cat(self, dim: int | None = None) -> LayerIntermediates:
        if self._is_stream_pair:
            return self._apply_to_streams(lambda stream: stream.cat(dim = dim))

        reference = self._reference_layer
        assert exists(reference), 'cannot concat empty LayerIntermediates'

        if isinstance(reference, list):
            return self._combine_self_list('cat', dim = default(dim, -2))

        if not exists(dim):
            target_ndim = 3 if self._has_batch_dim else 2
            if reference.ndim == target_ndim:
                return self
            assert reference.ndim == target_ndim + 1, f'cannot infer cat dim for tensor ndim {reference.ndim}'
            dim = 1 if self._has_batch_dim else 0

        normalized_dim = _normalize_dim(dim, reference.ndim, 'cat', reserve_right = 2)
        cat_mask = self.mask.flatten(normalized_dim, normalized_dim + 1) if exists(self.mask) else None
        mapped = self._map_fields(lambda t: t.flatten(normalized_dim, normalized_dim + 1))
        mapped.masks = cat_mask
        mapped.batched = self._has_batch_dim and normalized_dim > 0
        return mapped

    def _combine_self_list(self, operation: str, *, dim: int | None) -> LayerIntermediates:
        is_per_sample = _is_list_of_lists(self._reference_layer)

        def combine_layer(layer: Any) -> tuple[Any, Any]:
            if is_per_sample:
                return _combine_selected_layer(
                    layer, operation, is_per_sample = True, target_key = self.keys, masks_extracted = self.masks
                )
            tensors = [t for t in layer if exists(t)]
            assert len(tensors) > 0, f'cannot {operation} empty LayerIntermediates'
            masks = [m for t, m in zip(layer, self.masks) if exists(t)] if exists(self.masks) else None
            combined_mask = _combine_masks(masks, tensors, operation, dim) if exists(masks) else None
            return _combine_tensors(tensors, operation, dim), combined_mask

        combined_hiddens, combined_last, combined_initial, combined_masks = self._transform_layers(combine_layer)

        return LayerIntermediates(
            hiddens = combined_hiddens,
            last_hidden = combined_last,
            initial_embeds = combined_initial,
            masks = combined_masks,
            keys = self.keys,
            batched = (not is_per_sample) or operation == 'stack'
        )

    def unbind(self, dim: int = 0) -> list[LayerIntermediates]:
        if self._is_stream_pair:
            unbound_clean = self.clean.unbind(dim = dim) if exists(self.clean) else None
            unbound_noisy = self.noisy.unbind(dim = dim) if exists(self.noisy) else None
            num_slices = len(unbound_clean) if exists(unbound_clean) else len(unbound_noisy)
            unbound_clean = default(unbound_clean, [None] * num_slices)
            unbound_noisy = default(unbound_noisy, [None] * num_slices)
            assert len(unbound_clean) == len(unbound_noisy), (
                f'cannot unbind stream pair with mismatched clean ({len(unbound_clean)}) and noisy ({len(unbound_noisy)}) counts'
            )
            return [
                LayerIntermediates(clean = clean_slice, noisy = noisy_slice, keys = self.keys)
                for clean_slice, noisy_slice in zip(unbound_clean, unbound_noisy)
            ]

        reference = self._reference_layer
        assert isinstance(reference, Tensor), 'cannot unbind non-tensor or empty LayerIntermediates'

        normalized_dim = _normalize_dim(dim, reference.ndim, 'unbind')
        num_slices = reference.shape[normalized_dim]

        unbound_hiddens = [hidden.unbind(dim = normalized_dim) for hidden in self.hiddens] if exists(self.hiddens) else None
        unbound_last = self.last_hidden.unbind(dim = normalized_dim) if exists(self.last_hidden) else None
        unbound_initial = self.initial_embeds.unbind(dim = normalized_dim) if exists(self.initial_embeds) else None
        unbound_mask = self.mask.unbind(dim = normalized_dim) if (exists(self.mask) and normalized_dim < self.mask.ndim) else None

        child_batched = self.batched and normalized_dim > 0 and (reference.ndim - 1) >= 3

        return [
            LayerIntermediates(
                hiddens = [layer_slices[index] for layer_slices in unbound_hiddens] if exists(unbound_hiddens) else None,
                last_hidden = unbound_last[index] if exists(unbound_last) else None,
                initial_embeds = unbound_initial[index] if exists(unbound_initial) else None,
                masks = unbound_mask[index] if exists(unbound_mask) else None,
                keys = self.keys,
                batched = child_batched
            )
            for index in range(num_slices)
        ]

    # internal span slicing & vectorized gathering (called by Transfusion.forward)

    def _slice_sequence(self, start: int, end: int) -> LayerIntermediates:
        return self._map_fields(lambda t: t[:, start:end])

    def _gather_positions(self, position_indices: Tensor, mask: Tensor | None = None) -> tuple[LayerIntermediates, Tensor | None]:
        batch = position_indices.shape[0]
        batch_indices = append_dims(arange(batch, device = position_indices.device), position_indices.ndim - 1)
        if not exists(mask):
            return self._map_fields(lambda t: t[batch_indices, position_indices]), None

        expanded_mask = mask.unsqueeze(-1)
        gathered = self._map_fields(lambda t: torch.where(expanded_mask, t[batch_indices, position_indices], 0.))
        return gathered, mask

    def _gather_fixed_length(self, starts: Tensor, length: int) -> tuple[LayerIntermediates, Tensor | None]:
        position_indices = starts.unsqueeze(-1) + arange(length, device = starts.device)
        return self._gather_positions(position_indices)

    def _gather_batched_slot(self, spans_across_batch: Sequence[NoisySpan], *, pad: bool = False) -> tuple[LayerIntermediates | None, Tensor | None]:
        if all(not exists(span) for span in spans_across_batch):
            return None, None

        reference = self._reference_tensor
        if not exists(reference):
            return LayerIntermediates(), None

        device = reference.device

        # xm_candidates > 1: each batch item has a list of k equal-length spans -> `(b, k, n, d)`
        if isinstance(spans_across_batch[0], list):
            starts = tensor([[start for start, _ in spans] for spans in spans_across_batch], device = device, dtype = torch.long)
            length = spans_across_batch[0][0][1] - spans_across_batch[0][0][0]
            return self._gather_fixed_length(starts, length)

        lengths = [end - start for start, end in spans_across_batch]
        if pad and not all_equal(lengths):
            starts = tensor([start for start, _ in spans_across_batch], device = device, dtype = torch.long)
            lengths_tensor = tensor(lengths, device = device, dtype = torch.long)
            max_length = int(lengths_tensor.max().item())
            offsets = arange(max_length, device = device)
            mask = offsets < lengths_tensor.unsqueeze(-1)
            position_indices = torch.where(mask, starts.unsqueeze(-1) + offsets, 0)
            return self._gather_positions(position_indices, mask = mask)

        first_start, first_end = spans_across_batch[0]
        if all_equal(spans_across_batch):
            return self._slice_sequence(first_start, first_end), None

        starts = tensor([start for start, _ in spans_across_batch], device = device, dtype = torch.long)
        return self._gather_fixed_length(starts, first_end - first_start)

    def _slice_sample_slot(self, batch_index: int, span: NoisySpan) -> LayerIntermediates | None:
        if not exists(span):
            return None
        if isinstance(span, list):
            reference = self._reference_tensor
            if not exists(reference):
                return LayerIntermediates()
            starts = tensor([start for start, _ in span], device = reference.device, dtype = torch.long)
            length = span[0][1] - span[0][0]
            position_indices = starts.unsqueeze(-1) + arange(length, device = reference.device)
            return self._map_fields(lambda t: t[batch_index, position_indices])

        start, end = span
        return self._map_fields(lambda t: t[batch_index, start:end])

    def _assemble_stream(
        self,
        slot_intermediates: Any,
        *,
        keys: Any,
        masks: Any = None,
        batched: bool = True
    ) -> LayerIntermediates:
        depth = len(self.hiddens) if exists(self.hiddens) else 0

        def pull(node: Any, getter: Callable[[LayerIntermediates], Any]) -> Any:
            if not exists(node):
                return None
            if isinstance(node, LayerIntermediates):
                return getter(node)
            return [pull(child, getter) for child in node]

        hiddens = [
            pull(slot_intermediates, lambda item, layer_index = layer_index: item.hiddens[layer_index])
            for layer_index in range(depth)
        ] if exists(self.hiddens) else None

        last_hidden = pull(slot_intermediates, lambda item: item.last_hidden) if exists(self.last_hidden) else None
        initial_embeds = pull(slot_intermediates, lambda item: item.initial_embeds) if exists(self.initial_embeds) else None

        return LayerIntermediates(
            hiddens = hiddens,
            last_hidden = last_hidden,
            initial_embeds = initial_embeds,
            masks = masks if exists(_first_tensor(masks)) else None,
            keys = keys,
            batched = batched
        )

    def _build_stream_uniform(
        self,
        spans_per_batch: list[list[NoisySpan]],
        keys: list[ModalityKey],
        *,
        pad_text: bool = False,
        unwrap_single: bool = False
    ) -> LayerIntermediates:
        slots, slot_masks = [], []
        for slot_index, key in enumerate(keys):
            spans_across_batch = [sample_spans[slot_index] for sample_spans in spans_per_batch]
            gathered, mask = self._gather_batched_slot(spans_across_batch, pad = pad_text and key == 'text')
            slots.append(gathered)
            slot_masks.append(mask)

        if unwrap_single and len(slots) == 1:
            return self._assemble_stream(slots[0], keys = keys[0], masks = slot_masks[0], batched = True)

        return self._assemble_stream(slots, keys = keys, masks = slot_masks, batched = True)

    def _build_stream_variable(
        self,
        spans_per_batch: list[list[NoisySpan]],
        keys_per_batch: list[list[ModalityKey]],
        *,
        unwrap_single: bool = False
    ) -> LayerIntermediates:
        per_sample_slots = [
            [self._slice_sample_slot(batch_index, span) for span in sample_spans]
            for batch_index, sample_spans in enumerate(spans_per_batch)
        ]

        if unwrap_single and all(len(row) == 1 for row in per_sample_slots):
            return self._assemble_stream(
                [row[0] for row in per_sample_slots],
                keys = [row[0] for row in keys_per_batch],
                batched = False
            )

        return self._assemble_stream(per_sample_slots, keys = keys_per_batch, batched = False)

    def segment(
        self,
        clean_spans: list[list[tuple[ModalityKey, int | None, int | None]]] | None = None,
        noisy_spans: list[list[NoisySpan]] | None = None,
        *,
        clean_seq_len: int | None = None,
        noisy_len: int = 0,
        block_causal: bool = False,
        pad_text: bool = False,
        separate: bool = False,
        is_single_tensor: bool = False
    ) -> LayerIntermediates:
        split = exists(clean_spans)
        if not block_causal and not split:
            if not separate:
                return self
            batch = self.shape[0] if exists(self.shape) else 0
            return self._assemble_stream(
                [self._map_fields(lambda t, index = batch_index: t[index]) for batch_index in range(batch)],
                keys = None,
                batched = False
            )

        if split and len(clean_spans) == 0:
            return self

        is_uniform = (
            not separate
            and (not split or spans_are_uniform(clean_spans, noisy_spans, pad_text = pad_text))
        )

        if block_causal and not split:
            assert exists(clean_seq_len), '`clean_seq_len` must be provided when `block_causal = True`'
            clean_stream = self._slice_sequence(0, clean_seq_len)
            noisy_stream = self._slice_sequence(clean_seq_len, clean_seq_len + noisy_len) if noisy_len > 0 else None
            if separate:
                clean_stream = clean_stream.segment(separate = True)
                noisy_stream = noisy_stream.segment(separate = True) if exists(noisy_stream) else None
            self.clean = clean_stream
            self.noisy = noisy_stream
            return self

        keys_per_batch = [[key for key, _, _ in sample] for sample in clean_spans]
        raw_clean_spans = [[(start, end) if exists(start) else None for _, start, end in sample] for sample in clean_spans]

        def build_stream(spans: list[list[NoisySpan]], *, pad: bool = False, unwrap_single: bool = False) -> LayerIntermediates:
            if is_uniform:
                return self._build_stream_uniform(spans, keys_per_batch[0], pad_text = pad, unwrap_single = unwrap_single)
            return self._build_stream_variable(spans, keys_per_batch, unwrap_single = unwrap_single)

        if not block_causal:
            return build_stream(raw_clean_spans, pad = pad_text, unwrap_single = is_single_tensor)

        assert exists(clean_seq_len), '`clean_seq_len` must be provided when `block_causal = True`'
        self.clean = build_stream(raw_clean_spans, pad = pad_text)
        self.noisy = build_stream(noisy_spans) if (noisy_len > 0 and exists(noisy_spans)) else None
        return self
