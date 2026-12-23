# zero-copy native nim kernels for cpu-bound sequence planning, axial index
# generation, scatter/gather index construction, and o(n) mot expert counting sort
#
# writes directly into caller-owned writable buffers (numpy arrays backed by
# pytorch cpu tensors, or stdlib bytearray / array.array) via cpython buffer api

import nimpy
import nimpy/raw_buffers

type
  BufView[T] = object
    raw: RawPyBuffer
    data: ptr UncheckedArray[T]
    len: int
    active: bool

proc `=copy`[T](dest: var BufView[T]; src: BufView[T]) {.error.}
proc `=destroy`[T](v: BufView[T]) =
  if v.active:
    var r = v.raw
    release(r)

proc borrowBuf[T](o: PyObject; flags: cint; minElems = 0): BufView[T] =
  getBuffer(o, result.raw, flags)
  result.active = true
  result.len = int(result.raw.len) div sizeof(T)
  if result.len < minElems:
    raise newException(ValueError, "buffer too small for requested element count")
  result.data = cast[ptr UncheckedArray[T]](result.raw.buf)

proc fill_spans_indices*(
    starts_obj: PyObject;      # int64[num_spans]
    lengths_obj: PyObject;     # int64[num_spans]
    out_obj: PyObject;         # writable int64[sum(lengths)]
) {.exportpy.} =
  let starts = borrowBuf[int64](starts_obj, PyBUF_SIMPLE)
  let lens = borrowBuf[int64](lengths_obj, PyBUF_SIMPLE, starts.len)
  let dst = borrowBuf[int64](out_obj, PyBUF_WRITABLE)
  var pos = 0
  let n = starts.len
  for i in 0 ..< n:
    let s = starts.data[i]
    let ln = int(lens.data[i])
    if ln < 0:
      raise newException(ValueError, "negative span length in fill_spans_indices")
    if pos + ln > dst.len:
      raise newException(ValueError, "out buffer overflow in fill_spans_indices")
    for k in 0 ..< ln:
      dst.data[pos + k] = s + int64(k)
    pos += ln

proc fill_repeat_indices*(
    lengths_obj: PyObject;     # int64[num_groups]
    out_obj: PyObject;         # writable int64[sum(lengths)]
) {.exportpy.} =
  let lens = borrowBuf[int64](lengths_obj, PyBUF_SIMPLE)
  let dst = borrowBuf[int64](out_obj, PyBUF_WRITABLE)
  var pos = 0
  let n = lens.len
  for i in 0 ..< n:
    let ln = int(lens.data[i])
    if ln < 0:
      raise newException(ValueError, "negative length in fill_repeat_indices")
    if pos + ln > dst.len:
      raise newException(ValueError, "out buffer overflow in fill_repeat_indices")
    let v = int64(i)
    for k in 0 ..< ln:
      dst.data[pos + k] = v
    pos += ln

proc fill_flat_axial_grid*(
    shapes_flat_obj: PyObject; # int64[num_shapes * ndim]
    strides_obj: PyObject;     # int64[ndim]
    num_shapes: int;
    ndim: int;
    out_obj: PyObject;         # writable int64[total_tokens]
) {.exportpy.} =
  let shapes = borrowBuf[int64](shapes_flat_obj, PyBUF_SIMPLE, num_shapes * ndim)
  let strides = borrowBuf[int64](strides_obj, PyBUF_SIMPLE, ndim)
  let dst = borrowBuf[int64](out_obj, PyBUF_WRITABLE)

  var pos = 0
  if ndim == 2:
    let s0 = strides.data[0]
    let s1 = strides.data[1]
    for si in 0 ..< num_shapes:
      let d0 = int(shapes.data[si * 2])
      let d1 = int(shapes.data[si * 2 + 1])
      if pos + d0 * d1 > dst.len:
        raise newException(ValueError, "out buffer overflow in fill_flat_axial_grid")
      for i0 in 0 ..< d0:
        let base0 = int64(i0) * s0
        for i1 in 0 ..< d1:
          dst.data[pos] = base0 + int64(i1) * s1
          inc pos
  elif ndim == 3:
    let s0 = strides.data[0]
    let s1 = strides.data[1]
    let s2 = strides.data[2]
    for si in 0 ..< num_shapes:
      let d0 = int(shapes.data[si * 3])
      let d1 = int(shapes.data[si * 3 + 1])
      let d2 = int(shapes.data[si * 3 + 2])
      if pos + d0 * d1 * d2 > dst.len:
        raise newException(ValueError, "out buffer overflow in fill_flat_axial_grid")
      for i0 in 0 ..< d0:
        let b0 = int64(i0) * s0
        for i1 in 0 ..< d1:
          let b1 = b0 + int64(i1) * s1
          for i2 in 0 ..< d2:
            dst.data[pos] = b1 + int64(i2) * s2
            inc pos
  else:
    var coords = newSeq[int](ndim)
    for si in 0 ..< num_shapes:
      let baseIdx = si * ndim
      var total = 1
      for a in 0 ..< ndim:
        let d = int(shapes.data[baseIdx + a])
        total *= d
        coords[a] = 0
      if total == 0:
        continue
      if pos + total > dst.len:
        raise newException(ValueError, "out buffer overflow in fill_flat_axial_grid")
      for _ in 0 ..< total:
        var acc: int64 = 0
        for a in 0 ..< ndim:
          acc += int64(coords[a]) * strides.data[a]
        dst.data[pos] = acc
        inc pos
        var a = ndim - 1
        while a >= 0:
          inc coords[a]
          if coords[a] < int(shapes.data[baseIdx + a]):
            break
          coords[a] = 0
          dec a

proc fill_flat_axial_coords*(
    shapes_flat_obj: PyObject; # int64[num_shapes * ndim]
    num_shapes: int;
    ndim: int;
    out_obj: PyObject;         # writable int64[ndim * total_tokens]
    total_tokens: int;
) {.exportpy.} =
  let shapes = borrowBuf[int64](shapes_flat_obj, PyBUF_SIMPLE, num_shapes * ndim)
  let dst = borrowBuf[int64](out_obj, PyBUF_WRITABLE, ndim * total_tokens)

  var offset = 0
  for si in 0 ..< num_shapes:
    let baseIdx = si * ndim
    var total = 1
    for a in 0 ..< ndim:
      total *= int(shapes.data[baseIdx + a])
    if total == 0:
      continue
    if offset + total > total_tokens:
      raise newException(ValueError, "out buffer overflow in fill_flat_axial_coords")

    var stride = total
    for a in 0 ..< ndim:
      let sz = int(shapes.data[baseIdx + a])
      stride = stride div sz
      let reps = total div (sz * stride)
      var p = a * total_tokens + offset
      for _ in 0 ..< reps:
        for v in 0 ..< sz:
          let val = int64(v)
          for _ in 0 ..< stride:
            dst.data[p] = val
            inc p
    offset += total

proc fill_sequence_masks*(
    batch: int;
    seq_len: int;
    max_modalities: int;
    mod_row_ptr_obj: PyObject;   # int64[batch + 1]
    mod_offs_obj: PyObject;      # int64[total_mods]
    mod_lens_obj: PyObject;      # int64[total_mods]
    mod_m_idx_obj: PyObject;     # int64[total_mods]
    mod_withheld_obj: PyObject;  # uint8[total_mods]
    block_causal: bool;
    bc_clean_block: int64;
    bc_pad_block: int64;
    noisy_len: int;
    out_is_any_obj: PyObject;    # writable uint8[batch * seq_len]
    out_rot_obj: PyObject;       # writable int64[batch * seq_len]
    out_row_end_obj: PyObject;   # writable int64[batch * seq_len]
    out_time_idx_obj: PyObject;  # writable int64[batch * seq_len] (when max_modalities > 1, else empty)
    out_full_is_any_obj: PyObject;  # writable uint8[batch * (seq_len + noisy_len)] (when bc & noisy_len > 0)
    out_full_rot_obj: PyObject;     # writable int64[batch * (seq_len + noisy_len)]
    out_full_row_end_obj: PyObject; # writable int64[batch * (seq_len + noisy_len)]
    out_full_blk_obj: PyObject;     # writable int64[batch * (seq_len + noisy_len)]
    out_noisy_time_obj: PyObject;   # writable int64[batch * noisy_len]
): int {.exportpy.} =
  let rowPtr = borrowBuf[int64](mod_row_ptr_obj, PyBUF_SIMPLE, batch + 1)
  let mOffs = borrowBuf[int64](mod_offs_obj, PyBUF_SIMPLE)
  let mLens = borrowBuf[int64](mod_lens_obj, PyBUF_SIMPLE)
  let mIdx = borrowBuf[int64](mod_m_idx_obj, PyBUF_SIMPLE)
  let mWh = borrowBuf[uint8](mod_withheld_obj, PyBUF_SIMPLE)

  let seqCells = batch * seq_len
  let isAny = borrowBuf[uint8](out_is_any_obj, PyBUF_WRITABLE, seqCells)
  let rotArr = borrowBuf[int64](out_rot_obj, PyBUF_WRITABLE, seqCells)
  let rowEnd = borrowBuf[int64](out_row_end_obj, PyBUF_WRITABLE, seqCells)

  let hasTimeIdx = max_modalities > 1 and seqCells > 0
  let timeIdx =
    if hasTimeIdx: borrowBuf[int64](out_time_idx_obj, PyBUF_WRITABLE, seqCells)
    else: BufView[int64]()

  let doBC = block_causal and noisy_len > 0
  let totalLen = seq_len + noisy_len
  let totCells = batch * totalLen
  let noisyCells = batch * noisy_len
  let fullIsAny = if doBC: borrowBuf[uint8](out_full_is_any_obj, PyBUF_WRITABLE, totCells) else: BufView[uint8]()
  let fullRot = if doBC: borrowBuf[int64](out_full_rot_obj, PyBUF_WRITABLE, totCells) else: BufView[int64]()
  let fullRowEnd = if doBC: borrowBuf[int64](out_full_row_end_obj, PyBUF_WRITABLE, totCells) else: BufView[int64]()
  let fullBlk = if doBC: borrowBuf[int64](out_full_blk_obj, PyBUF_WRITABLE, totCells) else: BufView[int64]()
  let noisyTime = if doBC: borrowBuf[int64](out_noisy_time_obj, PyBUF_WRITABLE, noisyCells) else: BufView[int64]()

  let zeroTimeSlot = int64(batch * max_modalities)
  var maxRotPlusOne = 0

  for b in 0 ..< batch:
    let row = b * seq_len
    let bTimeOff = int64(b * max_modalities)

    for j in 0 ..< seq_len:
      isAny.data[row + j] = 0'u8
      rowEnd.data[row + j] = int64(j + 1)
    if hasTimeIdx:
      for j in 0 ..< seq_len:
        timeIdx.data[row + j] = zeroTimeSlot

    var prev = 0
    var rot: int64 = 0
    let pStart = int(rowPtr.data[b])
    let pEnd = int(rowPtr.data[b + 1])

    # pre-initialize full bc row if enabled
    var fRow = 0
    var nRow = 0
    var zCur = 0
    var blkIdx: int64 = 0
    if doBC:
      fRow = b * totalLen
      nRow = b * noisy_len
      for j in 0 ..< noisy_len:
        let zp = fRow + seq_len + j
        fullIsAny.data[zp] = 0'u8
        fullRot.data[zp] = 0
        fullRowEnd.data[zp] = 0
        fullBlk.data[zp] = bc_pad_block
        noisyTime.data[nRow + j] = zeroTimeSlot

    for p in pStart ..< pEnd:
      let off = int(mOffs.data[p])
      let ln = int(mLens.data[p])
      let mi = mIdx.data[p]
      if off < 0 or ln < 0:
        raise newException(ValueError, "negative offset or length in fill_sequence_masks")
      let e = if off + ln < seq_len: off + ln else: seq_len
      if e <= off:
        continue

      if off > prev:
        for j in prev ..< off:
          rotArr.data[row + j] = rot
          inc rot

      let spanLen = e - off
      for j in off ..< e:
        isAny.data[row + j] = 1'u8
        rotArr.data[row + j] = rot
        rowEnd.data[row + j] = int64(e)
      if hasTimeIdx:
        let tSlot = bTimeOff + mi
        for j in off ..< e:
          timeIdx.data[row + j] = tSlot

      if doBC and mWh.data[p] == 0'u8:
        if zCur + spanLen > noisy_len:
          raise newException(ValueError, "noisy_len overflow in fill_sequence_masks")
        let zBase = fRow + seq_len + zCur
        let tSlot = bTimeOff + mi
        for k in 0 ..< spanLen:
          fullIsAny.data[zBase + k] = 1'u8
          fullRot.data[zBase + k] = rot
          fullRowEnd.data[zBase + k] = int64(off)
          fullBlk.data[zBase + k] = blkIdx
          noisyTime.data[nRow + zCur + k] = tSlot
        zCur += spanLen
        inc blkIdx

      inc rot
      if e > prev:
        prev = e

    if prev < seq_len:
      for j in prev ..< seq_len:
        rotArr.data[row + j] = rot
        inc rot

    if seq_len > 0 and int(rot) > maxRotPlusOne:
      maxRotPlusOne = int(rot)

    if doBC and seq_len > 0:
      for j in 0 ..< seq_len:
        fullIsAny.data[fRow + j] = isAny.data[row + j]
        fullRot.data[fRow + j] = rotArr.data[row + j]
        fullRowEnd.data[fRow + j] = rowEnd.data[row + j]
        fullBlk.data[fRow + j] = bc_clean_block

  result = maxRotPlusOne

proc counting_sort_experts*(
    expert_ids_obj: PyObject;  # int64[N]
    num_experts: int;
    out_order_obj: PyObject;   # writable int64[N]
    out_inv_obj: PyObject;     # writable int64[N]
    out_counts_obj: PyObject;  # writable int64[num_experts]
): (int, bool) {.exportpy.} =
  ## single-pass o(n) stable counting sort for mot expert routing
  ## returns `(single_expert_id_or_neg1, is_already_sorted)`
  if num_experts <= 0:
    raise newException(ValueError, "num_experts must be positive")
  let ids = borrowBuf[int64](expert_ids_obj, PyBUF_SIMPLE)
  let n = ids.len
  let order = borrowBuf[int64](out_order_obj, PyBUF_WRITABLE, n)
  let inv = borrowBuf[int64](out_inv_obj, PyBUF_WRITABLE, n)
  let counts = borrowBuf[int64](out_counts_obj, PyBUF_WRITABLE, num_experts)

  for e in 0 ..< num_experts:
    counts.data[e] = 0

  if n == 0:
    return (-1, true)

  var isSorted = true
  var prev: int64 = -1
  for i in 0 ..< n:
    let e = ids.data[i]
    if e < 0 or e >= int64(num_experts):
      raise newException(ValueError, "expert_id out of range [0, num_experts)")
    inc counts.data[e]
    if e < prev:
      isSorted = false
    prev = e

  # check if all tokens belong to a single expert
  var singleExp = -1
  for e in 0 ..< num_experts:
    let c = counts.data[e]
    if c == int64(n):
      singleExp = e
      break

  if singleExp >= 0 or isSorted:
    return (singleExp, true)

  var offsets = newSeq[int64](num_experts)
  var acc: int64 = 0
  for e in 0 ..< num_experts:
    offsets[e] = acc
    acc += counts.data[e]

  for i in 0 ..< n:
    let e = int(ids.data[i])
    let pos = int(offsets[e])
    offsets[e] = int64(pos + 1)
    order.data[pos] = int64(i)
    inv.data[i] = int64(pos)

  result = (-1, false)
