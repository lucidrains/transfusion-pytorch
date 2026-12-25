# zero-copy native nim kernels for cpu-bound sequence planning, axial index
# generation, scatter/gather index construction, and o(n) mot expert counting sort
#
# writes directly into caller-owned writable buffers (numpy arrays backed by
# pytorch cpu tensors, or stdlib bytearray / array.array) via cpython buffer api

import nimpy
import nimpy/raw_buffers

# buffer helpers

type
  Buffer[T] = object
    raw: RawPyBuffer
    data: ptr UncheckedArray[T]
    len: int
    active: bool

proc `=copy`[T](dest: var Buffer[T]; src: Buffer[T]) {.error.}

proc `=destroy`[T](buf: Buffer[T]) =
  if buf.active:
    var raw = buf.raw
    try:
      release(raw)
    except Exception:
      discard

template check(cond: bool; msg: string) =
  if not cond:
    raise new_exception(ValueError, msg)

proc `[]`[T](buf: Buffer[T]; idx: int): T {.inline.} =
  buf.data[idx]

proc `[]`[T](buf: var Buffer[T]; idx: int): var T {.inline.} =
  buf.data[idx]

proc `[]=`[T](buf: Buffer[T]; idx: int; val: T) {.inline.} =
  buf.data[idx] = val

proc borrow_buf[T](obj: PyObject; flags: cint; min_len = 0): Buffer[T] =
  get_buffer(obj, result.raw, flags)
  result.active = true
  check int(result.raw.itemsize) == sizeof(T), "buffer itemsize mismatch"
  check int(result.raw.len) mod sizeof(T) == 0, "buffer byte length not divisible by element size"
  result.len = int(result.raw.len) div sizeof(T)
  check result.len >= min_len, "buffer too small for requested element count"
  result.data = cast[ptr UncheckedArray[T]](result.raw.buf)

proc borrow_read[T](obj: PyObject; min_len = 0): Buffer[T] {.inline.} =
  borrow_buf[T](obj, PyBUF_SIMPLE, min_len)

proc borrow_write[T](obj: PyObject; min_len = 0): Buffer[T] {.inline.} =
  borrow_buf[T](obj, PyBUF_WRITABLE, min_len)

proc borrow_write_if[T](enabled: bool; obj: PyObject; min_len: int): Buffer[T] {.inline.} =
  if enabled:
    borrow_write[T](obj, min_len)
  else:
    Buffer[T]()

proc fill[T](buf: Buffer[T]; start, count: int; val: T) {.inline.} =
  for i in 0 ..< count:
    buf[start + i] = val

proc fill_iota(buf: Buffer[int64]; start, count: int; first: int64) {.inline.} =
  for i in 0 ..< count:
    buf[start + i] = first + int64(i)

proc copy_from[T](dst, src: Buffer[T]; dst_start, src_start, count: int) {.inline.} =
  for i in 0 ..< count:
    dst[dst_start + i] = src[src_start + i]

proc shape_volume(shapes: Buffer[int64]; base_idx, ndim: int): int {.inline.} =
  result = 1
  for axis in 0 ..< ndim:
    let dim_val = int(shapes[base_idx + axis])
    check dim_val >= 0, "negative shape dimension"
    result *= dim_val

# span and repeat index kernels

proc fill_spans_indices*(
    starts_obj: PyObject;      # int64[num_spans]
    lengths_obj: PyObject;     # int64[num_spans]
    out_obj: PyObject;         # writable int64[sum(lengths)]
) {.exportpy.} =
  let starts = borrow_read[int64](starts_obj)
  let lengths = borrow_read[int64](lengths_obj, starts.len)
  check lengths.len == starts.len, "starts and lengths buffers must have the same length"
  let dst = borrow_write[int64](out_obj)

  var pos = 0

  for i in 0 ..< starts.len:
    let span_len = int(lengths[i])
    check span_len >= 0, "negative span length in fill_spans_indices"
    check pos + span_len <= dst.len, "out buffer overflow in fill_spans_indices"

    dst.fill_iota(pos, span_len, starts[i])
    pos += span_len

proc fill_repeat_indices*(
    lengths_obj: PyObject;     # int64[num_groups]
    out_obj: PyObject;         # writable int64[sum(lengths)]
) {.exportpy.} =
  let lengths = borrow_read[int64](lengths_obj)
  let dst = borrow_write[int64](out_obj)

  var pos = 0

  for i in 0 ..< lengths.len:
    let group_len = int(lengths[i])
    check group_len >= 0, "negative length in fill_repeat_indices"
    check pos + group_len <= dst.len, "out buffer overflow in fill_repeat_indices"

    dst.fill(pos, group_len, int64(i))
    pos += group_len

# axial grid kernels

proc fill_flat_axial_grid*(
    shapes_flat_obj: PyObject; # int64[num_shapes * ndim]
    strides_obj: PyObject;     # int64[ndim]
    num_shapes: int;
    ndim: int;
    out_obj: PyObject;         # writable int64[total_tokens]
) {.exportpy.} =
  check num_shapes >= 0 and ndim >= 0, "num_shapes and ndim must be non-negative"
  let shapes = borrow_read[int64](shapes_flat_obj, num_shapes * ndim)
  let strides = borrow_read[int64](strides_obj, ndim)
  let dst = borrow_write[int64](out_obj)

  var pos = 0

  # specialized fast paths for 2d and 3d grids

  if ndim == 2:
    let stride_0 = strides[0]
    let stride_1 = strides[1]

    for shape_idx in 0 ..< num_shapes:
      let dim_0 = int(shapes[shape_idx * 2])
      let dim_1 = int(shapes[shape_idx * 2 + 1])
      check dim_0 >= 0 and dim_1 >= 0, "negative shape dimension in fill_flat_axial_grid"
      check pos + dim_0 * dim_1 <= dst.len, "out buffer overflow in fill_flat_axial_grid"

      for i0 in 0 ..< dim_0:
        let base_0 = int64(i0) * stride_0
        for i1 in 0 ..< dim_1:
          dst[pos] = base_0 + int64(i1) * stride_1
          inc pos

  elif ndim == 3:
    let stride_0 = strides[0]
    let stride_1 = strides[1]
    let stride_2 = strides[2]

    for shape_idx in 0 ..< num_shapes:
      let dim_0 = int(shapes[shape_idx * 3])
      let dim_1 = int(shapes[shape_idx * 3 + 1])
      let dim_2 = int(shapes[shape_idx * 3 + 2])
      check dim_0 >= 0 and dim_1 >= 0 and dim_2 >= 0, "negative shape dimension in fill_flat_axial_grid"
      check pos + dim_0 * dim_1 * dim_2 <= dst.len, "out buffer overflow in fill_flat_axial_grid"

      for i0 in 0 ..< dim_0:
        let base_0 = int64(i0) * stride_0
        for i1 in 0 ..< dim_1:
          let base_1 = base_0 + int64(i1) * stride_1
          for i2 in 0 ..< dim_2:
            dst[pos] = base_1 + int64(i2) * stride_2
            inc pos

  else:
    # general n-dimensional odometer

    var coords = new_seq[int](ndim)

    for shape_idx in 0 ..< num_shapes:
      let base_idx = shape_idx * ndim
      let total = shape_volume(shapes, base_idx, ndim)

      if total == 0:
        continue

      for c in coords.mitems:
        c = 0

      check pos + total <= dst.len, "out buffer overflow in fill_flat_axial_grid"

      for _ in 0 ..< total:
        var acc: int64 = 0
        for axis in 0 ..< ndim:
          acc += int64(coords[axis]) * strides[axis]

        dst[pos] = acc
        inc pos

        var axis = ndim - 1
        while axis >= 0:
          inc coords[axis]
          if coords[axis] < int(shapes[base_idx + axis]):
            break
          coords[axis] = 0
          dec axis

proc fill_flat_axial_coords*(
    shapes_flat_obj: PyObject; # int64[num_shapes * ndim]
    num_shapes: int;
    ndim: int;
    out_obj: PyObject;         # writable int64[ndim * total_tokens]
    total_tokens: int;
) {.exportpy.} =
  check num_shapes >= 0 and ndim >= 0 and total_tokens >= 0, "negative dimension in fill_flat_axial_coords"
  let shapes = borrow_read[int64](shapes_flat_obj, num_shapes * ndim)
  let dst = borrow_write[int64](out_obj, ndim * total_tokens)

  var offset = 0

  for shape_idx in 0 ..< num_shapes:
    let base_idx = shape_idx * ndim
    let total = shape_volume(shapes, base_idx, ndim)

    if total == 0:
      continue

    check offset + total <= total_tokens, "out buffer overflow in fill_flat_axial_coords"

    var stride = total
    var repeats = 1

    for axis in 0 ..< ndim:
      let axis_size = int(shapes[base_idx + axis])
      stride = stride div axis_size
      var write_pos = axis * total_tokens + offset

      for _ in 0 ..< repeats:
        for val in 0 ..< axis_size:
          dst.fill(write_pos, stride, int64(val))
          write_pos += stride

      repeats *= axis_size

    offset += total

# sequence mask kernel (standard + block-causal + explorative modeling candidates)

proc fill_sequence_masks*(
    batch: int;
    seq_len: int;
    max_modalities: int;
    mod_row_ptr_obj: PyObject;         # int64[batch + 1]
    mod_offsets_obj: PyObject;         # int64[total_mods]
    mod_lengths_obj: PyObject;         # int64[total_mods]
    mod_indices_obj: PyObject;         # int64[total_mods]
    mod_withheld_obj: PyObject;        # uint8[total_mods]
    block_causal: bool;
    clean_block_id: int64;
    pad_block_id: int64;
    noisy_len: int;
    xm_candidates: int;
    out_is_any_obj: PyObject;          # writable uint8[batch * seq_len]
    out_rotary_obj: PyObject;          # writable int64[batch * seq_len]
    out_row_end_obj: PyObject;         # writable int64[batch * seq_len]
    out_time_idx_obj: PyObject;        # writable int64[batch * seq_len] (when max_modalities > 1, else empty)
    out_full_is_any_obj: PyObject;     # writable uint8[batch * (seq_len + noisy_len)] (when block_causal and noisy_len > 0)
    out_full_rotary_obj: PyObject;     # writable int64[batch * (seq_len + noisy_len)]
    out_full_row_end_obj: PyObject;    # writable int64[batch * (seq_len + noisy_len)]
    out_full_block_obj: PyObject;      # writable int64[batch * (seq_len + noisy_len)]
    out_noisy_time_obj: PyObject;      # writable int64[batch * noisy_len]
): int {.exportpy.} =
  check batch >= 0 and seq_len >= 0 and max_modalities >= 0 and noisy_len >= 0, "negative size in fill_sequence_masks"
  check xm_candidates >= 1, "xm_candidates must be at least 1"

  let row_ptr = borrow_read[int64](mod_row_ptr_obj, batch + 1)
  let mod_offsets = borrow_read[int64](mod_offsets_obj)
  let mod_lengths = borrow_read[int64](mod_lengths_obj)
  let mod_indices = borrow_read[int64](mod_indices_obj)
  let mod_withheld = borrow_read[uint8](mod_withheld_obj)

  let seq_cells = batch * seq_len
  let is_any = borrow_write[uint8](out_is_any_obj, seq_cells)
  let rotary = borrow_write[int64](out_rotary_obj, seq_cells)
  let row_end = borrow_write[int64](out_row_end_obj, seq_cells)

  let has_time_idx = max_modalities > 1 and seq_cells > 0
  let time_idx = borrow_write_if[int64](has_time_idx, out_time_idx_obj, seq_cells)

  let use_block_causal = block_causal and noisy_len > 0
  let total_len = seq_len + noisy_len
  let total_cells = batch * total_len
  let noisy_cells = batch * noisy_len

  let full_is_any = borrow_write_if[uint8](use_block_causal, out_full_is_any_obj, total_cells)
  let full_rotary = borrow_write_if[int64](use_block_causal, out_full_rotary_obj, total_cells)
  let full_row_end = borrow_write_if[int64](use_block_causal, out_full_row_end_obj, total_cells)
  let full_block_id = borrow_write_if[int64](use_block_causal, out_full_block_obj, total_cells)
  let noisy_time = borrow_write_if[int64](use_block_causal, out_noisy_time_obj, noisy_cells)

  let zero_time_slot = int64(batch * max_modalities)
  var max_rotary_plus_one = 0

  for b in 0 ..< batch:
    let row = b * seq_len
    let batch_time_offset = int64(b * max_modalities)

    # default causal row for clean stream

    is_any.fill(row, seq_len, 0'u8)
    row_end.fill_iota(row, seq_len, 1'i64)

    if has_time_idx:
      time_idx.fill(row, seq_len, zero_time_slot)

    # pre-initialize noisy tail to padding when block-causal is active

    let full_row = b * total_len
    let tail_start = full_row + seq_len
    let noisy_row = b * noisy_len
    var noisy_cursor = 0
    var block_id: int64 = 0

    if use_block_causal:
      full_is_any.fill(tail_start, noisy_len, 0'u8)
      full_rotary.fill(tail_start, noisy_len, 0'i64)
      full_row_end.fill(tail_start, noisy_len, 0'i64)
      full_block_id.fill(tail_start, noisy_len, pad_block_id)
      noisy_time.fill(noisy_row, noisy_len, zero_time_slot)

    var prev = 0
    var rotary_pos: int64 = 0
    let mod_start = int(row_ptr[b])
    let mod_end = int(row_ptr[b + 1])
    check 0 <= mod_start and mod_start <= mod_end, "invalid row_ptr bounds in fill_sequence_masks"
    let mod_cap = min(min(mod_offsets.len, mod_lengths.len), min(mod_indices.len, mod_withheld.len))
    check mod_end <= mod_cap, "row_ptr out of bounds for modality buffers"

    for i in mod_start ..< mod_end:
      let offset = int(mod_offsets[i])
      let mod_len = int(mod_lengths[i])
      let mod_index = mod_indices[i]

      check offset >= 0 and mod_len >= 0, "negative offset or length in fill_sequence_masks"
      if has_time_idx or use_block_causal:
        check 0 <= mod_index and mod_index < int64(max_modalities), "mod_index out of bounds in fill_sequence_masks"

      let span_end = min(offset + mod_len, seq_len)
      if span_end <= offset:
        continue

      # advancing rotary positions across preceding text tokens

      if offset > prev:
        let gap = offset - prev
        rotary.fill_iota(row + prev, gap, rotary_pos)
        rotary_pos += int64(gap)

      # bidirectional modality block in clean stream

      let span_len = span_end - offset
      is_any.fill(row + offset, span_len, 1'u8)
      rotary.fill(row + offset, span_len, rotary_pos)
      row_end.fill(row + offset, span_len, int64(span_end))

      let time_slot = batch_time_offset + mod_index
      if has_time_idx:
        time_idx.fill(row + offset, span_len, time_slot)

      # isolated noisy candidate spans in block-causal tail (1 per candidate k in 0 ..< K)

      if use_block_causal and mod_withheld[i] == 0'u8:
        check noisy_cursor + span_len * xm_candidates <= noisy_len, "noisy_len overflow in fill_sequence_masks"

        for _ in 0 ..< xm_candidates:
          let noisy_base = tail_start + noisy_cursor
          full_is_any.fill(noisy_base, span_len, 1'u8)
          full_rotary.fill(noisy_base, span_len, rotary_pos)
          full_row_end.fill(noisy_base, span_len, int64(offset))
          full_block_id.fill(noisy_base, span_len, block_id)
          noisy_time.fill(noisy_row + noisy_cursor, span_len, time_slot)
          noisy_cursor += span_len
          inc block_id

      inc rotary_pos
      prev = max(prev, span_end)

    # trailing text rotary positions

    if prev < seq_len:
      let tail = seq_len - prev
      rotary.fill_iota(row + prev, tail, rotary_pos)
      rotary_pos += int64(tail)

    if seq_len > 0:
      max_rotary_plus_one = max(max_rotary_plus_one, int(rotary_pos))

    # copy clean prefix metadata into combined [C || Z] buffers

    if use_block_causal and seq_len > 0:
      full_is_any.copy_from(is_any, full_row, row, seq_len)
      full_rotary.copy_from(rotary, full_row, row, seq_len)
      full_row_end.copy_from(row_end, full_row, row, seq_len)
      full_block_id.fill(full_row, seq_len, clean_block_id)

  max_rotary_plus_one

# mot expert counting sort

proc counting_sort_experts*(
    expert_ids_obj: PyObject;  # int64[N]
    num_experts: int;
    out_order_obj: PyObject;   # writable int64[N]
    out_inv_obj: PyObject;     # writable int64[N]
    out_counts_obj: PyObject;  # writable int64[num_experts]
): (int, bool) {.exportpy.} =
  # single-pass o(n) stable counting sort for mot expert routing
  # returns (single_expert_id_or_neg1, is_already_sorted)

  check num_experts > 0, "num_experts must be positive"

  let ids = borrow_read[int64](expert_ids_obj)
  let n = ids.len
  let order = borrow_write[int64](out_order_obj, n)
  let inv = borrow_write[int64](out_inv_obj, n)
  var counts = borrow_write[int64](out_counts_obj, num_experts)

  counts.fill(0, num_experts, 0'i64)

  if n == 0:
    return (-1, true)

  var is_sorted = true
  var prev: int64 = -1

  for i in 0 ..< n:
    let expert_id = ids[i]
    check expert_id >= 0 and expert_id < int64(num_experts), "expert_id out of range [0, num_experts)"

    inc counts[int(expert_id)]
    if expert_id < prev:
      is_sorted = false
    prev = expert_id

  # fast exit if all tokens belong to a single expert or are already sorted

  var single_expert = -1

  for e in 0 ..< num_experts:
    if counts[e] == int64(n):
      single_expert = e
      break

  if single_expert >= 0 or is_sorted:
    return (single_expert, true)

  # exclusive prefix sum -> scatter into contiguous expert order

  var offsets = new_seq[int](num_experts)
  var running_offset = 0

  for e in 0 ..< num_experts:
    offsets[e] = running_offset
    running_offset += int(counts[e])

  for i in 0 ..< n:
    let expert_id = int(ids[i])
    let write_pos = offsets[expert_id]
    inc offsets[expert_id]
    order[write_pos] = int64(i)
    inv[i] = int64(write_pos)

  (-1, false)
