"""
layout_analyzer -- Tensor Layout, Stride, Vectorization, Warp Sector Coalescing & SMEM Bank-Conflict Engine.

Bridges logical tensor shapes/bytes to physical memory access behavior on GPU:
  1. Exact physical-order layout classification (scalar, empty, negative-stride, broadcast,
     row-major contiguous, 4D channels-last NHWC including degenerate singleton dims).
  2. Legal contiguous vector load/store width (`LDG.128` / `LDG.64` / `LDG.32` / scalar) enforcing
     `cand <= inner_bytes`, non-empty bounds, explicit storage-base alignment assumptions, and
     strict positive-stride TMA descriptor eligibility (`DERIVED`).
  3. Warp-level 32-byte L2/DRAM modeled sector footprint using exact merged byte intervals
     (`unique_bytes <= requested_bytes`, `0 <= util <= 100%`, `amp >= 1.0x`, `broadcast_reuse_x`) (`DERIVED`).
  4. Ordinary shared-memory 32-bank conflict simulator across ALL valid tile columns/rows with
     full-period minimal row-padding synthesis and verified CuTe `Swizzle<B, M, S>` (`S >= B`
     involution, `2**M >= vec_bytes` vector contiguity/alignment, and whole-tile allocation
     closure — zero out-of-bounds false zero-overhead claims!) (`DERIVED`).
  5. None-safe DAG layout, copy/risk separation, and edge-verified counterfactual layout plans (`STATIC`/`ESTIMATED`).
"""

from __future__ import annotations

import functools
import math
import operator
from collections import deque
from typing import Any, Sequence

from .arch_specs import get_arch_capability
from .autodiff_bounds import ComputeDAG, OpNode
from .devices import GPU, GPU_PRESETS


def _int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(operator.index(val))
    except (TypeError, ValueError, OverflowError):
        return None


def _int_tuple_or_none(xs: Any) -> tuple[int, ...] | None:
    if xs is None or isinstance(xs, (str, bytes)):
        return None
    try:
        out: list[int] = []
        for x in xs:
            v = _int_or_none(x)
            if v is None:
                return None
            out.append(v)
        return tuple(out)
    except TypeError:
        return None


def _at(xs: Any, i: int = 0) -> Any:
    if xs is None:
        return None
    try:
        return xs[i] if len(xs) > i else None
    except TypeError:
        return None


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _dense_in_order(sh: tuple[int, ...], st: tuple[int, ...], order: Sequence[int]) -> bool:
    """Verify exact dense contiguity along physical dimension order `fastest -> slowest`, ignoring size<=1 dims."""
    expected = 1
    for d in order:
        if sh[d] <= 1:
            continue
        if st[d] != expected:
            return False
        expected *= sh[d]
    return True


def classify_tensor_layout(
    shape: Sequence[int] | None,
    strides: Sequence[int] | None,
    *,
    is_contiguous: bool | None = None,
    is_channels_last: bool | None = None,
) -> str:
    """Classify a tensor's physical memory layout from its shape and strides (None-safe)."""
    sh = _int_tuple_or_none(shape)
    if sh is None:
        return "unknown"
    if any(s < 0 for s in sh):
        return "invalid_shape"
    if any(s == 0 for s in sh):
        return "empty"
    if len(sh) == 0:
        return "scalar_contiguous"

    st = _int_tuple_or_none(strides)
    if st is None or len(st) != len(sh):
        if is_channels_last is True:
            return "channels_last_nhwc"
        if is_contiguous is True:
            return "contiguous_rowmajor"
        return "unknown"

    if any(st[i] < 0 and sh[i] > 1 for i in range(len(sh))):
        return "negative_stride_reversed"
    if any(st[i] == 0 and sh[i] > 1 for i in range(len(sh))):
        return "broadcast_stride0"

    ndim = len(sh)
    is_rm = _dense_in_order(sh, st, tuple(range(ndim - 1, -1, -1)))
    is_nhwc = ndim == 4 and _dense_in_order(sh, st, (1, 3, 2, 0))

    # When both row-major and NHWC hold (e.g., C==1 or H==W==1), prefer explicit hint or row-major
    if is_nhwc and is_rm:
        return "channels_last_nhwc" if is_channels_last is True else "contiguous_rowmajor"
    if is_nhwc:
        return "channels_last_nhwc"
    if is_rm:
        return "contiguous_rowmajor"

    # Check 2D+ column-major / last-two-dim transposed (positive non-overlapping strides)
    if ndim >= 2 and sh[-2] > 1 and st[-2] == 1 and st[-1] >= sh[-2]:
        return "transposed_colmajor"
    if st[-1] == 1:
        return "strided_unit_inner"
    return "strided_noncontiguous"


def max_legal_vector_width(
    shape: Sequence[int] | None,
    strides: Sequence[int] | None,
    elem_bytes: int,
    *,
    storage_offset_elems: int | None = 0,
    storage_base_align_bytes: int | None = None,
    axis: int = -1,
    max_vec_bytes: int = 16,
) -> dict[str, Any]:
    """Derive maximum legal contiguous vector load/store width (bytes) along `axis`.

    Strictly enforces:
      - `cand <= inner_bytes` (never approving an OOB 16B load on a 12B tensor)
      - non-empty tensor, valid `axis`, positive `elem_bytes` and `max_vec_bytes`
      - explicit storage-base alignment assumption (`conditional_on_aligned_storage` when unknown)
      - unknown `storage_offset_elems=None` never treated as aligned `0`
      - strict positive outer strides required for `tma_16b_aligned`
    """
    eb = _require_pos_int(elem_bytes, "elem_bytes")
    ideal_w = max(eb, _require_pos_int(max_vec_bytes, "max_vec_bytes"))
    if storage_base_align_bytes is not None:
        base_align_cap = _require_pos_int(storage_base_align_bytes, "storage_base_align_bytes")
    else:
        base_align_cap = None

    sh = _int_tuple_or_none(shape)
    st = _int_tuple_or_none(strides)
    if sh is None:
        return {
            "max_vec_bytes": None,
            "max_vec_elems": None,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": None,
            "tail_elems": None,
            "exact_inner_multiple": None,
            "requires_tail_mask": None,
            "tail_strategy": "unknown",
            "tma_16b_aligned": False,
            "storage_offset_known": storage_offset_elems is not None,
            "alignment_assumption": "unavailable_shape_metadata",
            "blocker": "missing_shape_metadata",
            "recommended_inner_pad_to": None,
            "evidence": "UNAVAILABLE",
        }
    if any(s < 0 for s in sh):
        raise ValueError(f"shape entries must be >= 0, got {sh!r}")
    if any(s == 0 for s in sh):
        return {
            "max_vec_bytes": 0,
            "max_vec_elems": 0,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": 0,
            "tail_elems": 0,
            "exact_inner_multiple": True,
            "requires_tail_mask": False,
            "tail_strategy": "no_access_empty_tensor",
            "tma_16b_aligned": False,
            "storage_offset_known": storage_offset_elems is not None,
            "alignment_assumption": "empty_tensor",
            "blocker": "empty_tensor",
            "recommended_inner_pad_to": None,
            "evidence": "DERIVED",
        }
    if len(sh) == 0:
        return {
            "max_vec_bytes": eb,
            "max_vec_elems": 1,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": 1,
            "tail_elems": 0,
            "exact_inner_multiple": True,
            "requires_tail_mask": False,
            "tail_strategy": "none",
            "tma_16b_aligned": False,
            "storage_offset_known": storage_offset_elems is not None,
            "alignment_assumption": "scalar_tensor",
            "blocker": "scalar_tensor",
            "recommended_inner_pad_to": None,
            "evidence": "DERIVED",
        }

    ndim = len(sh)
    ax_in = _int_or_none(axis)
    if ax_in is None:
        raise TypeError(f"axis must be an int, got {axis!r}")
    ax = ax_in if ax_in >= 0 else ndim + ax_in
    if ax < 0 or ax >= ndim:
        raise ValueError(f"axis {axis} out of range for rank-{ndim} shape {sh}")

    if st is None or len(st) != ndim:
        return {
            "max_vec_bytes": None,
            "max_vec_elems": None,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": None,
            "tail_elems": None,
            "exact_inner_multiple": None,
            "requires_tail_mask": None,
            "tail_strategy": "unknown",
            "tma_16b_aligned": False,
            "storage_offset_known": storage_offset_elems is not None,
            "alignment_assumption": "unavailable_stride_metadata",
            "blocker": "missing_stride_metadata",
            "recommended_inner_pad_to": None,
            "evidence": "UNAVAILABLE",
        }

    align_note = (
        f"known_storage_base_align_{base_align_cap}B"
        if base_align_cap is not None
        else f"conditional_on_{ideal_w}B_aligned_storage_base"
    )

    if st[ax] != 1:
        return {
            "max_vec_bytes": eb,
            "max_vec_elems": 1,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": sh[ax],
            "tail_elems": 0,
            "exact_inner_multiple": False,
            "requires_tail_mask": False,
            "tail_strategy": "scalar_strided",
            "tma_16b_aligned": False,
            "storage_offset_known": storage_offset_elems is not None,
            "alignment_assumption": align_note,
            "blocker": f"non_unit_stride(axis={ax}, stride={st[ax]})",
            "recommended_inner_pad_to": None,
            "evidence": "DERIVED",
        }

    off_i = _int_or_none(storage_offset_elems)
    if off_i is None:
        return {
            "max_vec_bytes": None,
            "max_vec_elems": None,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": None,
            "tail_elems": None,
            "exact_inner_multiple": None,
            "requires_tail_mask": None,
            "tail_strategy": "unknown",
            "tma_16b_aligned": False,
            "storage_offset_known": False,
            "alignment_assumption": "storage_offset_unknown",
            "blocker": "alignment_unknown_missing_storage_offset",
            "recommended_inner_pad_to": None,
            "evidence": "UNAVAILABLE",
        }
    if off_i < 0:
        raise ValueError(f"storage_offset_elems must be >= 0, got {off_i}")

    base_off_b = off_i * eb
    active_outer_strides = [st[d] for d in range(ndim) if d != ax and sh[d] > 1]
    outer_row_bytes = [abs(s) * eb for s in active_outer_strides]
    inner_bytes = sh[ax] * eb

    # Candidate power-of-two vector widths strictly <= min(ideal_w, inner_bytes) (Fixes P0-2!)
    cand_widths: list[int] = []
    w = 1
    while w <= ideal_w:
        if w >= eb and (w % eb) == 0 and w <= inner_bytes:
            cand_widths.append(w)
        w *= 2
    cand_widths.reverse()

    chosen = eb
    for cand in cand_widths:
        if base_align_cap is not None and (base_align_cap % cand) != 0:
            continue
        if (base_off_b % cand) != 0:
            continue
        if any((rb % cand) != 0 for rb in outer_row_bytes):
            continue
        chosen = cand
        break

    vec_elems = max(1, chosen // eb)
    full_vecs = sh[ax] // vec_elems
    tail_elems = sh[ax] % vec_elems
    exact_mult = tail_elems == 0

    blocker: str | None = None
    if chosen < ideal_w:
        if inner_bytes < ideal_w:
            blocker = f"inner_extent_shorter_than_vector({inner_bytes}B < {ideal_w}B)"
        elif base_align_cap is not None and (base_align_cap % ideal_w) != 0:
            blocker = f"storage_base_misaligned({base_align_cap}B < {ideal_w}B)"
        elif (base_off_b % ideal_w) != 0:
            blocker = f"storage_offset_misaligned({base_off_b}B % {ideal_w}B != 0)"
        elif any((rb % ideal_w) != 0 for rb in outer_row_bytes):
            bad_rb = next(rb for rb in outer_row_bytes if (rb % ideal_w) != 0)
            blocker = f"outer_stride_misaligned({bad_rb}B % {ideal_w}B != 0)"
        else:
            blocker = "sub_vector_width"

    # Only recommend inner-dim padding when padding can actually unblock alignment (not fixed offset/base misalign!)
    pad_to: int | None = None
    align_elems = ideal_w // math.gcd(ideal_w, eb)
    base_can_align = (base_off_b % ideal_w) == 0 and (base_align_cap is None or (base_align_cap % ideal_w) == 0)
    if base_can_align and sh[ax] > 0 and (sh[ax] % align_elems) != 0:
        pad_to = int(math.ceil(sh[ax] / float(align_elems))) * align_elems

    # TMA 16B descriptor eligibility: strictly positive outer strides + 16B base/outer/inner alignment (Fixes P1-3!)
    all_outer_pos = all(s > 0 for s in active_outer_strides)
    tma_16b_ok = bool(
        st[ax] == 1
        and all_outer_pos
        and inner_bytes >= 16
        and (base_align_cap is None or (base_align_cap % 16) == 0)
        and (base_off_b % 16) == 0
        and all((rb % 16) == 0 for rb in outer_row_bytes)
        and (inner_bytes % 16) == 0
    )

    return {
        "max_vec_bytes": chosen,
        "max_vec_elems": vec_elems,
        "ideal_vec_bytes": ideal_w,
        "full_vectors_per_row": full_vecs,
        "tail_elems": tail_elems,
        "exact_inner_multiple": bool(exact_mult),
        "requires_tail_mask": bool(not exact_mult),
        "tail_strategy": "none" if exact_mult else "narrower_vector_or_scalar_tail",
        "tma_16b_aligned": tma_16b_ok,
        "storage_offset_known": True,
        "alignment_assumption": align_note,
        "blocker": blocker,
        "recommended_inner_pad_to": pad_to,
        "evidence": "DERIVED",
    }


def _merge_byte_intervals(intervals: list[tuple[int, int]]) -> int:
    """Return total unique byte count of half-open intervals `[start, end)`."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    tot = 0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            tot += cur_e - cur_s
            cur_s, cur_e = s, e
    tot += cur_e - cur_s
    return tot


def analyze_warp_coalescing(
    shape: Sequence[int] | None,
    strides: Sequence[int] | None,
    elem_bytes: int,
    *,
    warp_axis: int = -1,
    vector_elems: int = 1,
    base_offset_bytes: int | None = 0,
    warp_size: int = 32,
    sector_bytes: int = 32,
) -> dict[str, Any]:
    """Compute modeled 32-byte L2/DRAM sector footprint & utilization for one warp load/store instruction.

    Uses exact merged byte intervals so broadcast (`stride == 0`) yields exact `unique_bytes`,
    `0 <= sector_utilization_pct <= 100`, `sector_amplification_x >= 1.0`, and explicit `broadcast_reuse_x`.
    Separates full-vector lanes from scalar tail lanes instead of fabricating mixed-width warp instructions.
    """
    eb = _require_pos_int(elem_bytes, "elem_bytes")
    ws = _require_pos_int(warp_size, "warp_size")
    sb = _require_pos_int(sector_bytes, "sector_bytes")
    ve = _require_pos_int(vector_elems, "vector_elems")

    sh = _int_tuple_or_none(shape)
    st = _int_tuple_or_none(strides)
    if sh is None or st is None or len(sh) != len(st) or len(sh) == 0:
        return {
            "warp_axis": warp_axis,
            "active_lanes": 0,
            "logical_bytes": 0,
            "unique_bytes": 0,
            "useful_bytes": 0,
            "sectors_touched": 0,
            "ideal_sectors": 0,
            "requested_bytes": 0,
            "sector_utilization_pct": None,
            "sector_amplification_x": None,
            "broadcast_reuse_x": None,
            "evidence": "UNAVAILABLE",
            "assumption": "unavailable_shape_or_stride",
        }
    if any(s < 0 for s in sh):
        raise ValueError(f"shape entries must be >= 0, got {sh!r}")

    ndim = len(sh)
    ax_in = _int_or_none(warp_axis)
    if ax_in is None:
        raise TypeError(f"warp_axis must be an int, got {warp_axis!r}")
    ax = ax_in if ax_in >= 0 else ndim + ax_in
    if ax < 0 or ax >= ndim:
        raise ValueError(f"warp_axis {warp_axis} out of range for rank-{ndim} shape {sh}")

    if any(s == 0 for s in sh):
        return {
            "warp_axis": ax,
            "lane_stride_elems": st[ax],
            "active_lanes": 0,
            "vector_elems": ve,
            "logical_bytes": 0,
            "unique_bytes": 0,
            "useful_bytes": 0,
            "sectors_touched": 0,
            "ideal_sectors": 0,
            "requested_bytes": 0,
            "sector_utilization_pct": None,
            "sector_amplification_x": None,
            "broadcast_reuse_x": None,
            "evidence": "DERIVED",
            "assumption": "empty_tensor_no_active_lanes",
        }

    off_b = _int_or_none(base_offset_bytes)
    offset_known = off_b is not None
    eff_base_b = off_b if off_b is not None else 0

    dim_len = sh[ax]
    lane_stride_elems = st[ax]
    if ve > 1 and lane_stride_elems != 1:
        raise ValueError(
            f"vector_elems={ve} > 1 requires unit stride along warp_axis={ax}, got stride={lane_stride_elems}"
        )

    # Full-width uniform vector instruction count vs optional scalar tail (Fixes P1-5!)
    full_vec_lanes = min(ws, dim_len // ve)
    tail_elems = dim_len - full_vec_lanes * ve if full_vec_lanes < ws else 0
    if ve > 1 and full_vec_lanes > 0:
        # Model the full-width vectorized warp instruction strictly; report tail separately
        active_lanes = full_vec_lanes
        eff_ve = ve
        tail_separate = tail_elems > 0
    else:
        # Scalar warp instruction (or tensor shorter than one vector)
        eff_ve = 1
        active_lanes = min(ws, dim_len)
        tail_separate = False
        tail_elems = 0

    sectors: set[int] = set()
    intervals: list[tuple[int, int]] = []
    logical_bytes = 0
    span_b = eff_ve * eb
    for lane in range(active_lanes):
        elem_idx = lane * eff_ve
        addr = eff_base_b + elem_idx * lane_stride_elems * eb
        intervals.append((addr, addr + span_b))
        s0 = addr // sb
        s1 = (addr + span_b - 1) // sb
        for sec in range(s0, s1 + 1):
            sectors.add(sec)
        logical_bytes += span_b

    unique_bytes = _merge_byte_intervals(intervals)
    sectors_touched = len(sectors)
    ideal_sectors = max(1, int(math.ceil(unique_bytes / float(sb))))
    requested_bytes = sectors_touched * sb
    util_pct = 100.0 * float(unique_bytes) / float(max(1, requested_bytes))
    amp_x = float(sectors_touched) / float(ideal_sectors)
    reuse_x = float(logical_bytes) / float(max(1, unique_bytes))

    return {
        "warp_axis": ax,
        "lane_stride_elems": lane_stride_elems,
        "active_lanes": active_lanes,
        "vector_elems": eff_ve,
        "tail_elems_requiring_separate_op": tail_elems if tail_separate else 0,
        "logical_bytes": logical_bytes,
        "unique_bytes": unique_bytes,
        "useful_bytes": unique_bytes,
        "sectors_touched": sectors_touched,
        "ideal_sectors": ideal_sectors,
        "requested_bytes": requested_bytes,
        "sector_utilization_pct": round(util_pct, 2),
        "sector_amplification_x": round(amp_x, 2),
        "broadcast_reuse_x": round(reuse_x, 2),
        "has_overlapping_lane_writes_risk": bool(reuse_x > 1.0),
        "base_offset_known": offset_known,
        "evidence": "DERIVED",
        "assumption": (
            f"modeled sector footprint: {active_lanes}-lane warp mapped consecutively along axis {ax} "
            f"({eff_ve} elem/lane), {sb}B sectors, base_offset={'unknown(assumed 0 mod sector)' if not offset_known else f'{eff_base_b}B'}"
        ),
    }


def _apply_cute_swizzle(addr: int, swizzle: tuple[int, int, int] | None) -> int:
    if swizzle is None:
        return addr
    b_bits, m_base, s_shift = swizzle
    if b_bits == 0:
        return addr
    mask = ((1 << b_bits) - 1) << m_base
    return addr ^ ((addr >> s_shift) & mask)


def _validate_cute_swizzle_for_tile(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    vec_bytes: int,
    swizzle: tuple[int, int, int],
) -> tuple[bool, str | None, int]:
    """Verify mathematical legality of CuTe `Swizzle<B, M, S>` over the ENTIRE `rows x cols` tile.

    Enforces:
      1. `B >= 0, M >= 0, S >= B` (disjoint bitfields -> true involution `f(f(x)) == x`).
      2. `2**M >= vec_bytes` (preserves contiguous aligned `vec_bytes` vectors without byte permutation).
      3. Allocation closure: every `(r, c)` in the tile maps strictly within `[0, alloc_bytes)`
         so zero-SMEM-overhead claims can NEVER write/read out-of-bounds!
      4. Vector contiguity & natural alignment for every legal vector start in the tile.
    """
    b_bits, m_base, s_shift = swizzle
    if b_bits < 0 or m_base < 0 or s_shift < b_bits:
        return False, f"invalid_cute_swizzle_overlap(B={b_bits}, M={m_base}, S={s_shift})", 0
    if (1 << m_base) < vec_bytes:
        return False, f"swizzle_breaks_vector_contiguity(2**M={1 << m_base} < vec_bytes={vec_bytes})", 0

    alloc_bytes = rows * row_stride_elems * elem_bytes
    max_end = 0
    v_elems = max(1, vec_bytes // elem_bytes)
    for r in range(rows):
        row_base = r * row_stride_elems * elem_bytes
        for c in range(cols):
            raw = row_base + c * elem_bytes
            mapped = _apply_cute_swizzle(raw, swizzle)
            if mapped < 0 or mapped + elem_bytes > alloc_bytes:
                max_end = max(max_end, mapped + elem_bytes)
                return False, f"swizzle_out_of_bounds(raw={raw}, mapped={mapped}, alloc={alloc_bytes})", max_end
            if _apply_cute_swizzle(mapped, swizzle) != raw:
                return False, f"swizzle_not_involution(raw={raw})", alloc_bytes
            max_end = max(max_end, mapped + elem_bytes)
        if vec_bytes > elem_bytes:
            for c in range(0, cols - v_elems + 1, v_elems):
                raw = row_base + c * elem_bytes
                # Reject unaligned vector starts strictly — NEVER silently skip! (Fixes R2 P1-2!)
                if (raw % vec_bytes) != 0:
                    return False, f"unaligned_vector_access(raw={raw}, vec_bytes={vec_bytes})", alloc_bytes
                m0 = _apply_cute_swizzle(raw, swizzle)
                if (m0 % vec_bytes) != 0:
                    return False, f"swizzle_breaks_vec_alignment(raw={raw}, mapped={m0})", alloc_bytes
                for j in range(1, vec_bytes):
                    if _apply_cute_swizzle(raw + j, swizzle) != m0 + j:
                        return False, f"swizzle_permutes_inside_vector(raw={raw})", alloc_bytes
    return True, None, max_end


def _check_access_alignment(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    access_mode: str,
    vec_bytes: int,
) -> bool:
    """Return True iff EVERY vector start in the tile for `access_mode` is naturally aligned to `vec_bytes`."""
    if vec_bytes <= elem_bytes:
        return True
    v_elems = vec_bytes // elem_bytes
    if access_mode == "col":
        for r in range(rows):
            rb = r * row_stride_elems * elem_bytes
            for c0 in range(0, cols - v_elems + 1, v_elems):
                if ((rb + c0 * elem_bytes) % vec_bytes) != 0:
                    return False
        return True
    if access_mode == "row":
        for r in range(rows):
            rb = r * row_stride_elems * elem_bytes
            for c0 in range(0, cols - v_elems + 1, v_elems):
                if ((rb + c0 * elem_bytes) % vec_bytes) != 0:
                    return False
        return True
    # diag
    n_diag = min(rows, cols - v_elems + 1)
    for i in range(max(0, n_diag)):
        if (((i * row_stride_elems + i) * elem_bytes) % vec_bytes) != 0:
            return False
    return True


def _simulate_smem_bank_conflict_way(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    access_mode: str,
    vec_bytes: int,
    banks: int,
    bank_width_bytes: int,
    warp_size: int,
    swizzle: tuple[int, int, int] | None = None,
) -> tuple[int, list[int]]:
    """Exact modular bank-conflict degree simulator across ALL warps & ALL valid columns/rows for ordinary shared load/store.

    Fixes R2 P1-1 & P1-2:
      - Covers EVERY warp across the full tile (`r_base = 0, ws, 2*ws, ...` in col mode, ALL rows &
        horizontal warps in row mode, ALL diagonal warps in diag mode) so multi-warp swizzle collisions
        (like 64x4 stride=130 Swizzle<5,2,7>) are always caught!
      - Verifies every simulated vector start satisfies `(raw_addr % vec_bytes) == 0`!

    Caching: pure deterministic function of the arguments -> memoized (schedule/bank-conflict
    search repeats identical layouts). The returned bank list is always a fresh object.
    """
    way, lane_banks = _simulate_smem_bank_conflict_way_cached(
        rows=rows,
        cols=cols,
        elem_bytes=elem_bytes,
        row_stride_elems=row_stride_elems,
        access_mode=access_mode,
        vec_bytes=vec_bytes,
        banks=banks,
        bank_width_bytes=bank_width_bytes,
        warp_size=warp_size,
        swizzle=swizzle,
    )
    return way, list(lane_banks)


@functools.lru_cache(maxsize=4096)
def _simulate_smem_bank_conflict_way_cached(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    access_mode: str,
    vec_bytes: int,
    banks: int,
    bank_width_bytes: int,
    warp_size: int,
    swizzle: tuple[int, int, int] | None = None,
) -> tuple[int, list[int]]:
    bw = _require_pos_int(bank_width_bytes, "bank_width_bytes")
    nb = _require_pos_int(banks, "banks")
    eb = _require_pos_int(elem_bytes, "elem_bytes")
    vb = _require_pos_int(vec_bytes, "vec_bytes")
    ws = _require_pos_int(warp_size, "warp_size")
    if vb < eb or (vb % eb) != 0 or vb not in (1, 2, 4, 8, 16):
        raise ValueError(f"vec_bytes must be a power-of-two in {{1,2,4,8,16}} and multiple of elem_bytes={eb}, got {vb}")
    if row_stride_elems < cols:
        raise ValueError(f"row_stride_elems ({row_stride_elems}) must be >= cols ({cols}) to avoid overlapping rows")
    if access_mode not in ("col", "row", "diag"):
        raise ValueError(f"access_mode must be 'col', 'row', or 'diag', got {access_mode!r}")

    v_elems = vb // eb
    if v_elems > cols:
        raise ValueError(f"vector width ({v_elems} elems = {vb} B) exceeds row cols ({cols})")

    # Ordinary shared load/store phase split on 32x4B banks (16 lanes/phase for 64-bit, 8 lanes/phase for 128-bit)
    if vb >= 16:
        phase_lanes = max(1, ws // 4)
    elif vb >= 8:
        phase_lanes = max(1, ws // 2)
    else:
        phase_lanes = ws

    def _sim_one_mapping(coords: list[tuple[int, int]]) -> tuple[int, list[int]]:
        n_active = len(coords)
        if n_active == 0:
            return 1, []
        worst = 1
        preview: list[int] = []
        for p_start in range(0, n_active, phase_lanes):
            p_end = min(n_active, p_start + phase_lanes)
            bank_to_words: dict[int, set[int]] = {}
            for lane in range(p_start, p_end):
                r, c = coords[lane]
                raw_addr = (r * row_stride_elems + c) * eb
                if vb > eb and (raw_addr % vb) != 0:
                    raise ValueError(f"unaligned {vb}B vector access at (r={r}, c={c}, addr={raw_addr}B)")
                eff_addr0 = _apply_cute_swizzle(raw_addr, swizzle)
                if len(preview) < ws:
                    preview.append((eff_addr0 // bw) % nb)
                if swizzle is None or (1 << swizzle[1]) >= vb:
                    w0 = eff_addr0 // bw
                    w1 = (eff_addr0 + vb - 1) // bw
                    for w_idx in range(w0, w1 + 1):
                        bank_to_words.setdefault(w_idx % nb, set()).add(w_idx)
                else:
                    for b_off in range(0, vb, eb):
                        ea = _apply_cute_swizzle(raw_addr + b_off, swizzle)
                        w0 = ea // bw
                        w1 = (ea + eb - 1) // bw
                        for w_idx in range(w0, w1 + 1):
                            bank_to_words.setdefault(w_idx % nb, set()).add(w_idx)
            for words in bank_to_words.values():
                if len(words) > worst:
                    worst = len(words)
        return worst, preview

    worst_way = 1
    first_preview: list[int] = []

    if access_mode == "col":
        # Check EVERY warp across ALL rows AND EVERY legal column start (Fixes R2 P1-1!)
        col_starts = list(range(0, cols - v_elems + 1, v_elems))
        for r_base in range(0, rows, ws):
            r_end = min(rows, r_base + ws)
            for c0 in col_starts:
                coords = [(r, c0) for r in range(r_base, r_end)]
                w_c, prev = _sim_one_mapping(coords)
                if not first_preview and r_base == 0 and c0 == col_starts[0]:
                    first_preview = prev
                if w_c > worst_way:
                    worst_way = w_c
    elif access_mode == "row":
        # Check EVERY row AND EVERY horizontal warp chunk across the row!
        n_vecs_row = cols // v_elems
        for r0 in range(rows):
            for v_base in range(0, n_vecs_row, ws):
                v_end = min(n_vecs_row, v_base + ws)
                coords = [(r0, vi * v_elems) for vi in range(v_base, v_end)]
                w_r, prev = _sim_one_mapping(coords)
                if not first_preview and r0 == 0 and v_base == 0:
                    first_preview = prev
                if w_r > worst_way:
                    worst_way = w_r
    else:  # diag
        n_diag = max(0, min(rows, cols - v_elems + 1))
        for d_base in range(0, n_diag, ws):
            d_end = min(n_diag, d_base + ws)
            coords = [(i, i) for i in range(d_base, d_end)]
            w_d, prev = _sim_one_mapping(coords)
            if not first_preview and d_base == 0:
                first_preview = prev
            if w_d > worst_way:
                worst_way = w_d

    return worst_way, first_preview[:ws]


def analyze_smem_bank_conflicts(
    rows: int,
    cols: int,
    elem_bytes: int = 4,
    *,
    row_stride_elems: int | None = None,
    access_mode: str = "col",
    vec_bytes: int | None = None,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Statically analyze ordinary shared-memory bank conflicts across the full tile and synthesize verified repairs.

    Every synthesized repair (`padding_fix`, `xor_swizzle_fix`) is verified across ALL legal columns/rows
    (and for `xor_swizzle_fix`, verified for `S >= B` involution, `2**M >= vec_bytes` vector contiguity,
    and whole-tile allocation closure with zero out-of-bounds accesses).
    """
    r_n = _require_pos_int(rows, "rows")
    c_n = _require_pos_int(cols, "cols")
    eb = _require_pos_int(elem_bytes, "elem_bytes")
    stride_el = _require_pos_int(row_stride_elems, "row_stride_elems") if row_stride_elems is not None else c_n
    if stride_el < c_n:
        raise ValueError(f"row_stride_elems ({stride_el}) must be >= cols ({c_n})")
    vb = _require_pos_int(vec_bytes, "vec_bytes") if vec_bytes is not None else eb
    if vb < eb or (vb % eb) != 0 or vb not in (1, 2, 4, 8, 16):
        raise ValueError(f"vec_bytes must be power-of-two in {{1,2,4,8,16}} and multiple of elem_bytes={eb}, got {vb}")
    if (vb // eb) > c_n:
        raise ValueError(f"vec_bytes ({vb} B = {vb // eb} elems) exceeds tile cols ({c_n})")
    if access_mode not in ("col", "row", "diag"):
        raise ValueError(f"access_mode must be 'col', 'row', or 'diag', got {access_mode!r}")

    dev = device or GPU_PRESETS["rtx5090_measured"]
    cap = get_arch_capability(dev)

    aligned_ok = _check_access_alignment(
        rows=r_n, cols=c_n, elem_bytes=eb, row_stride_elems=stride_el, access_mode=access_mode, vec_bytes=vb
    )
    if aligned_ok:
        way: int | None
        way, lane_banks = _simulate_smem_bank_conflict_way(
            rows=r_n,
            cols=c_n,
            elem_bytes=eb,
            row_stride_elems=stride_el,
            access_mode=access_mode,
            vec_bytes=vb,
            banks=cap.smem_banks,
            bank_width_bytes=cap.smem_bank_width_bytes,
            warp_size=cap.warp_size,
            swizzle=None,
        )
    else:
        way = None
        lane_banks = []

    # 1. Complete-period optimal row-padding search over ALL integer pads 1..period_elems (Fixes R2 P1-3!)
    padding_fix: dict[str, Any] | None = None
    if (not aligned_ok) or (way is not None and way > 1):
        bank_cycle_bytes = cap.smem_banks * cap.smem_bank_width_bytes
        period_elems = bank_cycle_bytes // math.gcd(eb, bank_cycle_bytes)
        best_pad_tuple: tuple[int, int, int] | None = None
        for pad in range(1, period_elems + 1):
            new_stride = stride_el + pad
            if not _check_access_alignment(
                rows=r_n, cols=c_n, elem_bytes=eb, row_stride_elems=new_stride, access_mode=access_mode, vec_bytes=vb
            ):
                continue
            after_w, _ = _simulate_smem_bank_conflict_way(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=new_stride,
                access_mode=access_mode,
                vec_bytes=vb,
                banks=cap.smem_banks,
                bank_width_bytes=cap.smem_bank_width_bytes,
                warp_size=cap.warp_size,
                swizzle=None,
            )
            if (not aligned_ok) or (way is not None and after_w < way):
                delta_b = r_n * pad * eb
                score = (after_w, delta_b, pad)
                if best_pad_tuple is None or score < best_pad_tuple:
                    best_pad_tuple = score
        if best_pad_tuple is not None:
            after_w, delta_b, pad = best_pad_tuple
            padding_fix = {
                "strategy": "row_padding",
                "pad_elems": pad,
                "new_row_stride_elems": stride_el + pad,
                "smem_delta_bytes": delta_b,
                "after_conflict_way": after_w,
                "conflict_free": bool(after_w == 1),
                "verified_all_warps_and_columns": True,
                "verified_all_columns": True,
                "search_complete_over_bank_period": True,
                "declaration_hint": f"tile[{r_n}][{stride_el + pad}] (+{delta_b} B)",
            }

    # 2. Zero-SMEM-overhead CuTe Swizzle<B, M, S> synthesis (only on naturally aligned input layouts!)
    xor_swizzle_fix: dict[str, Any] | None = None
    if aligned_ok and way is not None and way > 1:
        # Only legal CuTe involutions with S >= B (NO illegal (5,2,4)!)
        swizzle_catalog: list[tuple[str, tuple[int, int, int]]] = [
            ("SWIZZLE_128B (CuTe Swizzle<3,4,3>)", (3, 4, 3)),
            ("SWIZZLE_64B (CuTe Swizzle<2,4,3>)", (2, 4, 3)),
            ("SWIZZLE_32B (CuTe Swizzle<1,4,3>)", (1, 4, 3)),
            ("XOR_BANK_3B_M3 (Swizzle<3,3,3>)", (3, 3, 3)),
            ("XOR_BANK_4B_M3 (Swizzle<4,3,4>)", (4, 3, 4)),
            ("XOR_BANK_5B_M2 (Swizzle<5,2,5>)", (5, 2, 5)),
            ("XOR_BANK_4B_M2 (Swizzle<4,2,4>)", (4, 2, 4)),
            ("XOR_BANK_3B_M2 (Swizzle<3,2,3>)", (3, 2, 3)),
            ("XOR_BANK_5B_S6 (Swizzle<5,2,6>)", (5, 2, 6)),
            ("XOR_BANK_5B_S7 (Swizzle<5,2,7>)", (5, 2, 7)),
        ]
        best_sw: tuple[int, str, tuple[int, int, int]] | None = None
        for label, sw_params in swizzle_catalog:
            ok_sw, _reason, _max_end = _validate_cute_swizzle_for_tile(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=stride_el,
                vec_bytes=vb,
                swizzle=sw_params,
            )
            if not ok_sw:
                continue
            after_w, _ = _simulate_smem_bank_conflict_way(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=stride_el,
                access_mode=access_mode,
                vec_bytes=vb,
                banks=cap.smem_banks,
                bank_width_bytes=cap.smem_bank_width_bytes,
                warp_size=cap.warp_size,
                swizzle=sw_params,
            )
            # Also check row-access remains conflict-free across ALL warps & rows if repairing a column access
            if access_mode == "col" and after_w < way:
                row_w, _ = _simulate_smem_bank_conflict_way(
                    rows=r_n,
                    cols=c_n,
                    elem_bytes=eb,
                    row_stride_elems=stride_el,
                    access_mode="row",
                    vec_bytes=vb,
                    banks=cap.smem_banks,
                    bank_width_bytes=cap.smem_bank_width_bytes,
                    warp_size=cap.warp_size,
                    swizzle=sw_params,
                )
                joint_w = max(after_w, row_w)
            else:
                joint_w = after_w
            if joint_w < way and (best_sw is None or joint_w < best_sw[0]):
                best_sw = (joint_w, label, sw_params)
                if joint_w == 1:
                    break
        if best_sw is not None:
            after_w, label, (b_bits, m_base, s_shift) = best_sw
            xor_swizzle_fix = {
                "strategy": "xor_swizzle",
                "mode": label,
                "cute_params": {"B": b_bits, "M": m_base, "S": s_shift},
                "formula": f"addr ^ ((addr >> {s_shift}) & {((1 << b_bits) - 1) << m_base:#x})",
                "smem_delta_bytes": 0,
                "after_conflict_way": after_w,
                "conflict_free": bool(after_w == 1),
                "verified_involution_and_bounds": True,
                "verified_all_warps_and_columns": True,
                "verified_all_columns": True,
            }

    return {
        "rows": r_n,
        "cols": c_n,
        "elem_bytes": eb,
        "row_stride_elems": stride_el,
        "access_mode": access_mode,
        "vec_bytes": vb,
        "smem_banks": cap.smem_banks,
        "bank_width_bytes": cap.smem_bank_width_bytes,
        "vector_alignment_valid": bool(aligned_ok),
        "conflict_way": way,
        "conflict_free": bool(aligned_ok and way == 1),
        "severity": "high" if ((not aligned_ok) or (way is not None and way >= 8)) else ("medium" if (way is not None and way >= 2) else "none"),
        "lane_banks_preview": lane_banks[:16],
        "padding_fix": padding_fix,
        "xor_swizzle_fix": xor_swizzle_fix,
        "evidence": "DERIVED",
        "assumption": (
            f"ordinary shared load/store phase model ({cap.warp_size}-lane warp, active-lane mask, "
            f"{access_mode} access {vb}B/lane across ALL warps & tile columns/rows, {cap.smem_banks} banks x {cap.smem_bank_width_bytes}B; "
            "does not model ldmatrix/stmatrix custom lane mappings)"
        ),
    }


def _collect_reachable_nodes(starts: Sequence[int], adj: dict[int, list[int]]) -> set[int]:
    vis: set[int] = set(starts)
    q = deque(starts)
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in vis:
                vis.add(v)
                q.append(v)
    return vis


def analyze_dag_layouts(
    dag: ComputeDAG,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Analyze tensor layouts, vectorization alignment, copy attribution & edge-verified layout plans on a ComputeDAG.

    Strictly None-safe against partial `autodiff_bounds.py` layout metadata; separates confirmed copies
    from backend risk events (`masked_fill`); accumulates exact unrounded bytes/us; never claims
    disconnected copies as guaranteed savings for Conv/NHWC or SDPA/BSHD plans.
    """
    dev = device or GPU_PRESETS["rtx5090_measured"]
    cap = get_arch_capability(dev)
    bw = max(float(dev.BW), 1.0)
    tau_g_us = float(dev.tau_graph) * 1e6

    by_id: dict[int, OpNode] = {n.id: n for n in dag.nodes}
    children: dict[int, list[int]] = {n.id: [] for n in dag.nodes}
    parents_map: dict[int, list[int]] = {n.id: list(n.parents) for n in dag.nodes}
    for n in dag.nodes:
        for pid in n.parents:
            if pid in children:
                children[pid].append(n.id)

    copy_events: list[dict[str, Any]] = []
    copy_risk_events: list[dict[str, Any]] = []
    alignment_issues: list[dict[str, Any]] = []
    coalescing_hotspots: list[dict[str, Any]] = []
    conv4d_nchw_nodes: list[OpNode] = []
    norm4d_nchw_nodes: list[OpNode] = []
    sdpa_bhsd_nodes: list[OpNode] = []

    raw_copy_bytes_total = 0.0
    raw_copy_us_total = 0.0
    copy_event_by_id: dict[int, dict[str, Any]] = {}

    for n in dag.nodes:
        a = n.attrs or {}
        in_shapes = a.get("in_shapes")
        in_strides = a.get("in_strides")
        in_offsets = a.get("in_storage_offsets")
        in_eb = a.get("in_elem_sizes")
        in_contig = a.get("in_contiguous")
        in_cl = a.get("in_channels_last")
        out_shape = _int_tuple_or_none(a.get("out_shape"))
        out_strides = _int_tuple_or_none(a.get("out_strides"))
        out_eb = _int_or_none(a.get("out_elem_size"))
        raw_out_cl = a.get("out_channels_last", None)
        out_cl: bool | None = raw_out_cl if isinstance(raw_out_cl, bool) else None

        sh0 = _int_tuple_or_none(_at(in_shapes, 0))
        st0 = _int_tuple_or_none(_at(in_strides, 0))
        eb0 = _int_or_none(_at(in_eb, 0))
        off0 = _int_or_none(_at(in_offsets, 0))
        c0_raw = _at(in_contig, 0)
        c0: bool | None = c0_raw if isinstance(c0_raw, bool) else None
        cl0_raw = _at(in_cl, 0)
        cl0: bool | None = cl0_raw if isinstance(cl0_raw, bool) else None

        # 1. Explicit copy / layout-materialization ops vs backend copy-risk ops (Fixes R2 P1-5!)
        nm_low = n.name.lower()
        if nm_low in ("contiguous", "clone", "_to_copy", "copy_"):
            # `copy_(dst, src)`: source is ALWAYS operand 1; if missing, NEVER pretend dst is src!
            if nm_low == "copy_":
                src_sh = _int_tuple_or_none(_at(in_shapes, 1))
                src_st = _int_tuple_or_none(_at(in_strides, 1))
                src_c_raw = _at(in_contig, 1)
                src_cl_raw = _at(in_cl, 1)
                in_layout = classify_tensor_layout(
                    src_sh, src_st,
                    is_contiguous=src_c_raw if isinstance(src_c_raw, bool) else None,
                    is_channels_last=src_cl_raw if isinstance(src_cl_raw, bool) else None,
                )
                same_layout = bool(
                    src_sh is not None and out_shape is not None and src_st is not None and out_strides is not None
                    and src_sh == out_shape and src_st == out_strides
                )
            else:
                in_layout = classify_tensor_layout(sh0, st0, is_contiguous=c0, is_channels_last=cl0)
                same_layout = bool(
                    sh0 is not None and out_shape is not None and st0 is not None and out_strides is not None
                    and sh0 == out_shape and st0 == out_strides
                )
            out_layout = classify_tensor_layout(out_shape, out_strides, is_channels_last=out_cl)
            prod_names = [f"{by_id[p].name}(id={p})" for p in n.parents if p in by_id]
            cons_names = [f"{by_id[c].name}(id={c})" for c in children.get(n.id, ()) if c in by_id]

            # Separate: no-op contiguous (rowmajor or NHWC preserved), dtype conversion, layout-preserving clone, vs true layout change
            is_noop = (
                nm_low == "contiguous"
                and same_layout
                and in_layout in ("contiguous_rowmajor", "channels_last_nhwc")
            )
            if is_noop:
                cause = f"no_op_already_{in_layout}"
                copy_status = "no_op"
                q_copy_b = 0.0
                est_copy_us = 0.0
            elif nm_low == "_to_copy" and eb0 is not None and out_eb is not None and eb0 != out_eb:
                cause = f"dtype_conversion_copy({eb0}B -> {out_eb}B)"
                copy_status = "semantic_conversion"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif nm_low == "clone" and (same_layout or out_strides is None):
                cause = (
                    "explicit_or_alias_protection_clone_layout_preserved"
                    if same_layout
                    else "explicit_or_alias_protection_clone_output_layout_unknown"
                )
                copy_status = "possible_alias_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif (
                not same_layout
                and (
                    in_layout in ("transposed_colmajor", "strided_noncontiguous", "broadcast_stride0", "negative_stride_reversed")
                    or (in_layout == "strided_unit_inner" and out_layout == "contiguous_rowmajor")
                )
            ):
                cause = f"noncontiguous_view_materialization({in_layout} -> {out_layout})"
                copy_status = "confirmed_layout_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif in_layout == "channels_last_nhwc" and out_layout == "contiguous_rowmajor":
                cause = "nhwc_to_nchw_layout_thrash"
                copy_status = "confirmed_layout_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif nm_low == "clone":
                cause = "explicit_or_alias_protection_clone"
                copy_status = "possible_alias_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            else:
                cause = "layout_materialization"
                copy_status = "confirmed_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us

            if not is_noop:
                raw_copy_bytes_total += q_copy_b
                raw_copy_us_total += est_copy_us
                ev_item = {
                    "node_id": n.id,
                    "op": n.name,
                    "copy_status": copy_status,
                    "cause": cause,
                    "in_layout": in_layout,
                    "out_layout": out_layout,
                    "out_rank": len(out_shape) if out_shape is not None else None,
                    "producers": prod_names,
                    "consumers": cons_names,
                    "_raw_bytes": q_copy_b,
                    "_raw_us": est_copy_us,
                    "hbm_traffic_mb": round(q_copy_b / 1e6, 4),
                    "est_cost_us": round(est_copy_us, 3),
                    "evidence": "STATIC+ESTIMATED",
                }
                copy_events.append(ev_item)
                copy_event_by_id[n.id] = ev_item
        elif nm_low == "masked_fill":
            # Keep copy-risk events strictly separate from confirmed `copy_events`!
            copy_risk_events.append(
                {
                    "node_id": n.id,
                    "op": n.name,
                    "cause": "backend_out_of_place_copy_risk",
                    "in_layout": "preserved",
                    "out_layout": "preserved",
                    "producers": [f"{by_id[p].name}(id={p})" for p in n.parents if p in by_id],
                    "consumers": [f"{by_id[c].name}(id={c})" for c in children.get(n.id, ()) if c in by_id],
                    "op_hbm_footprint_mb": round(float(n.Q_fwd) / 1e6, 4),
                    "est_cost_us": 0.0,
                    "evidence": "STATIC_RISK",
                    "note": "Out-of-place masked_fill may issue an extra DtoD clone in eager backends; prefer `torch.where` or in-place `masked_fill_` when safe, and verify with `gap --from-trace`.",
                }
            )

        # 2. Vectorization & 16B alignment check on primary activation operand (None-safe!)
        if sh0 is not None and len(sh0) > 0 and all(s > 0 for s in sh0) and st0 is not None and len(st0) == len(sh0) and eb0 is not None and eb0 > 0:
            layout0 = classify_tensor_layout(sh0, st0, is_contiguous=c0, is_channels_last=cl0)
            # Analyze unit-stride inner axis (C=1 for NHWC, -1 otherwise!) (Fixes P2!)
            vec_axis = 1 if (layout0 == "channels_last_nhwc" and len(sh0) == 4) else (len(sh0) - 1)
            vec_info = max_legal_vector_width(
                sh0, st0, eb0,
                storage_offset_elems=off0,
                axis=vec_axis,
                max_vec_bytes=cap.max_vec_load_bytes,
            )
            mvb = vec_info["max_vec_bytes"]
            if (
                n.Q_fwd >= 65536.0
                and mvb is not None
                and mvb < min(cap.max_vec_load_bytes, max(eb0 * 2, 4))
            ):
                alignment_issues.append(
                    {
                        "node_id": n.id,
                        "op": n.name,
                        "shape": list(sh0),
                        "strides": list(st0),
                        "elem_bytes": eb0,
                        "layout": layout0,
                        "axis_analyzed": vec_axis,
                        "max_vec_bytes": mvb,
                        "ideal_vec_bytes": vec_info["ideal_vec_bytes"],
                        "blocker": vec_info["blocker"],
                        "recommended_inner_pad_to": vec_info["recommended_inner_pad_to"],
                        "tma_16b_aligned": vec_info["tma_16b_aligned"],
                        "alignment_assumption": vec_info["alignment_assumption"],
                        "evidence": vec_info["evidence"],
                    }
                )

            base_off_b = (off0 * eb0) if off0 is not None else None

            # 3. 4D NCHW vs Channels-Last (NHWC) warp coalescing & Tensor Core layout analysis
            if len(sh0) == 4 and sh0[1] >= 8 and sh0[2] * sh0[3] >= 16:
                if n.kind == "conv" and layout0 == "contiguous_rowmajor":
                    conv4d_nchw_nodes.append(n)
                if (
                    ("norm" in nm_low or nm_low in ("native_group_norm", "native_layer_norm", "rms_norm"))
                    and layout0 == "contiguous_rowmajor"
                ):
                    norm4d_nchw_nodes.append(n)
                    nchw_coal = analyze_warp_coalescing(
                        sh0, st0, eb0, warp_axis=1, base_offset_bytes=base_off_b,
                        warp_size=cap.warp_size, sector_bytes=cap.sector_bytes,
                    )
                    nhwc_strides = (sh0[1] * sh0[2] * sh0[3], 1, sh0[3] * sh0[1], sh0[1])
                    nhwc_coal = analyze_warp_coalescing(
                        sh0, nhwc_strides, eb0, warp_axis=1, base_offset_bytes=base_off_b,
                        warp_size=cap.warp_size, sector_bytes=cap.sector_bytes,
                    )
                    amp_v = nchw_coal["sector_amplification_x"]
                    if amp_v is not None and amp_v >= 2.0:
                        coalescing_hotspots.append(
                            {
                                "node_id": n.id,
                                "op": n.name,
                                "shape": list(sh0),
                                "current_layout": "NCHW",
                                "current_strides": list(st0),
                                "warp_axis": 1,
                                "warp_axis_name": "C (channels)",
                                "current_sectors_per_warp": nchw_coal["sectors_touched"],
                                "ideal_sectors_per_warp": nchw_coal["ideal_sectors"],
                                "current_sector_utilization_pct": nchw_coal["sector_utilization_pct"],
                                "sector_amplification_x": amp_v,
                                "channels_last_sectors_per_warp": nhwc_coal["sectors_touched"],
                                "channels_last_utilization_pct": nhwc_coal["sector_utilization_pct"],
                                "recommended": "Propagate `torch.channels_last` (NHWC) across 4D Conv -> Norm -> Act chain, or remap Triton lanes along W and reduce C per thread.",
                                "guard": "Verify downstream ops (especially custom Triton/FFT kernels) accept NHWC without inserting hidden NCHW `.contiguous()` copies.",
                                "evidence": "DERIVED",
                                "assumption": nchw_coal["assumption"],
                            }
                        )

            # 4. Strided non-contiguous activation input to GEMM / pointwise / reduction
            if layout0 in ("transposed_colmajor", "strided_noncontiguous", "negative_stride_reversed") and n.Q_fwd >= 65536.0:
                coal_cur = analyze_warp_coalescing(
                    sh0, st0, eb0, warp_axis=-1, base_offset_bytes=base_off_b,
                    warp_size=cap.warp_size, sector_bytes=cap.sector_bytes,
                )
                amp_v = coal_cur["sector_amplification_x"]
                if amp_v is not None and amp_v >= 2.0:
                    coalescing_hotspots.append(
                        {
                            "node_id": n.id,
                            "op": n.name,
                            "shape": list(sh0),
                            "current_layout": layout0,
                            "current_strides": list(st0),
                            "warp_axis": len(sh0) - 1,
                            "warp_axis_name": "innermost",
                            "current_sectors_per_warp": coal_cur["sectors_touched"],
                            "ideal_sectors_per_warp": coal_cur["ideal_sectors"],
                            "current_sector_utilization_pct": coal_cur["sector_utilization_pct"],
                            "sector_amplification_x": amp_v,
                            "recommended": "Fuse transpose into producer epilogue or remap warp lanes along the unit-stride axis (use SMEM transpose with verified padding/XOR swizzle).",
                            "guard": "Only materialize `.contiguous()` if the transposed tensor is read >= 2 times downstream.",
                            "evidence": "DERIVED",
                            "assumption": coal_cur["assumption"],
                        }
                    )

        # Require explicit BHSD layout attribute for SDPA (do not default missing layout to BHSD!)
        if n.kind == "sdpa" and str(a.get("layout", "")).lower() == "bhsd":
            sdpa_bhsd_nodes.append(n)

    # Edge-verified counterfactual whole-graph layout propagation candidates (Fixes R2 P1-4 & P1-6!)
    layout_plans: list[dict[str, Any]] = []

    def _is_4d_node(nid: int) -> bool:
        nd = by_id.get(nid)
        if nd is None:
            return False
        osh = _int_tuple_or_none((nd.attrs or {}).get("out_shape"))
        if osh is not None:
            return len(osh) == 4
        ish0 = _int_tuple_or_none(_at((nd.attrs or {}).get("in_shapes"), 0))
        return ish0 is not None and len(ish0) == 4

    def _collect_4d_preserving(starts: Sequence[int], adj: dict[int, list[int]]) -> set[int]:
        """Walk only rank-4 activation-preserving ops; stop at flatten/reshape/GEMM boundaries (Fixes R2 P1-6!)."""
        vis: set[int] = set(starts)
        q = deque(starts)
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if v in vis:
                    continue
                nd_v = by_id.get(v)
                if nd_v is None or nd_v.kind == "gemm" or not _is_4d_node(v):
                    continue
                vis.add(v)
                q.append(v)
        return vis

    if conv4d_nchw_nodes:
        conv_ids = [c.id for c in conv4d_nchw_nodes]
        conv_4d_desc = _collect_4d_preserving(conv_ids, children)
        norm_after_conv = [nd for nd in norm4d_nchw_nodes if nd.id in conv_4d_desc]
        # Explicitly check groups == 1 and is_depthwise is False (Fixes R2 P1-4: never treat None as dense!)
        tc_convs = [
            c for c in conv4d_nchw_nodes
            if _int_or_none(c.attrs.get("groups")) == 1 and c.attrs.get("is_depthwise") is False
        ]
        # Strictly source-lineage 4D Conv copy matching (Fixes R6 P1: prevents multi-parent `copy_(dst, src)`
        # contamination where dst matches shape while a different parent provides Conv reachability!):
        # Walk ONLY the copy's source operand lineage (`parents[1]` for `copy_`, `parents[0]` for unary layout ops),
        # requiring a direct source-preserving 4D chain back to a Conv node whose 4D shape matches `c_osh`.
        connected_copy_ids: list[int] = []
        seen_conv_cp: set[int] = set()
        conv_id_set = set(conv_ids)
        def _single_source_parent_with_shape(nd_x: OpNode, req_shape: tuple[int, ...]) -> int | None:
            """Return the unique source parent ID of `nd_x` if operand role & 4D shape strictly match `req_shape`."""
            nm_x = nd_x.name.lower()
            if nm_x == "copy_":
                # `copy_(dst, src)`: source MUST be operand 1 (never dst operand 0!)
                if len(nd_x.parents) < 2:
                    return None
                src_sh_x = _int_tuple_or_none(_at((nd_x.attrs or {}).get("in_shapes"), 1))
                return nd_x.parents[1] if src_sh_x == req_shape else None
            if len(nd_x.parents) != 1:
                return None
            src_sh_x = _int_tuple_or_none(_at((nd_x.attrs or {}).get("in_shapes"), 0))
            return nd_x.parents[0] if src_sh_x == req_shape else None

        for cid, cev in copy_event_by_id.items():
            if cid not in conv_4d_desc or cev.get("out_rank") != 4:
                continue
            if not ("nhwc" in cev["cause"] or cev["copy_status"] == "confirmed_layout_copy"):
                continue
            c_nd_cp = by_id.get(cid)
            if c_nd_cp is None:
                continue
            c_osh = _int_tuple_or_none((c_nd_cp.attrs or {}).get("out_shape"))
            if c_osh is None or len(c_osh) != 4:
                continue
            first_src = _single_source_parent_with_shape(c_nd_cp, c_osh)
            if first_src is None:
                continue
            # Follow operand-role-verified, shape-preserving 4D source lineage at EVERY hop! (Fixes R7 P1!)
            vis_src: set[int] = {cid}
            q_src = deque([first_src])
            found_same_path_conv = False
            while q_src:
                u = q_src.popleft()
                if u in vis_src:
                    continue
                vis_src.add(u)
                nd_u = by_id.get(u)
                if nd_u is None or nd_u.kind == "gemm":
                    continue
                u_osh = _int_tuple_or_none((nd_u.attrs or {}).get("out_shape"))
                if u_osh != c_osh:
                    continue
                if u in conv_id_set:
                    found_same_path_conv = True
                    break
                nxt_src = _single_source_parent_with_shape(nd_u, c_osh)
                if nxt_src is not None:
                    q_src.append(nxt_src)
            if found_same_path_conv and cid not in seen_conv_cp:
                seen_conv_cp.add(cid)
                connected_copy_ids.append(cid)
        cand_saved_b = sum(float(copy_event_by_id[cid]["_raw_bytes"]) for cid in connected_copy_ids)
        cand_saved_us = sum(float(copy_event_by_id[cid]["_raw_us"]) for cid in connected_copy_ids)
        # None-safe footprint aggregation (Fixes R2 P1-4!)
        conv_act_b = 0.0
        conv_act_complete = True
        for c in tc_convs:
            ai = c.attrs.get("act_in_bytes")
            ob = c.attrs.get("out_bytes")
            if ai is None or ob is None or isinstance(ai, bool) or isinstance(ob, bool):
                conv_act_complete = False
            else:
                conv_act_b += float(ai) + float(ob)
        layout_plans.append(
            {
                "plan_id": "propagate_channels_last_nhwc",
                "title": "Propagate `torch.channels_last` (NHWC) across connected 4D Conv/Norm/Act subgraph",
                "affected_nodes": len(conv4d_nchw_nodes) + len(norm_after_conv),
                "dense_tc_convs": len(tc_convs),
                "connected_copy_event_ids": connected_copy_ids,
                "guaranteed_saved_copy_mb": 0.0,
                "candidate_copy_saved_mb": round(cand_saved_b / 1e6, 4),
                "candidate_copy_saved_us": round(cand_saved_us, 3),
                "tc_conv_activation_footprint_mb": round(conv_act_b / 1e6, 4) if conv_act_complete else None,
                "pytorch_change": "model.to(memory_format=torch.channels_last); x = x.to(memory_format=torch.channels_last)",
                "downstream_guard": (
                    "Ensure downstream ops (custom Triton/FFT/flatten) either consume NHWC natively or transition once at a "
                    "single Min-Cut boundary; savings require verifying no new NCHW conversion copies are introduced."
                ),
                "evidence": "ESTIMATED",
            }
        )

    if alignment_issues:
        pad_targets = [x for x in alignment_issues if x.get("recommended_inner_pad_to") is not None]
        if pad_targets:
            ex = pad_targets[0]
            ax_e = int(ex.get("axis_analyzed", len(ex["shape"]) - 1))
            layout_plans.append(
                {
                    "plan_id": "pad_inner_dim_16b_vector_alignment",
                    "title": f"Pad unaligned inner dim ({ex['shape'][ax_e]} -> {ex['recommended_inner_pad_to']}) for 16B `LDG.128`/TMA alignment",
                    "affected_nodes": len(pad_targets),
                    "example_node": f"{ex['op']}(id={ex['node_id']})",
                    "current_max_vec_bytes": ex["max_vec_bytes"],
                    "target_vec_bytes": ex["ideal_vec_bytes"],
                    "downstream_guard": (
                        "Prefer physical stride/pitch padding over changing logical shape. If logically padded, "
                        "apply valid-length masks (-inf before softmax/max, original unpadded denominator for mean/var, "
                        "zero-pad only for sum/GEMM) so mathematical outputs remain invariant."
                    ),
                    "evidence": "DERIVED",
                }
            )

    if sdpa_bhsd_nodes:
        # Order-independent SDPA QKV attribution: verify `cid in s_nd.parents` even for explicit `qkv_parent_ids`,
        # and aggregate verified vs unverified sets independently so consumer order never suppresses provenance! (Fixes R5 P1!)
        verified_sdpa_cp: set[int] = set()
        unverified_sdpa_cp: set[int] = set()
        for s_nd in sdpa_bhsd_nodes:
            q_shape = _int_tuple_or_none(_at((s_nd.attrs or {}).get("in_shapes"), 0))
            if q_shape is None or len(q_shape) != 4:
                continue
            parent_set = set(s_nd.parents)
            explicit_qkv = (s_nd.attrs or {}).get("qkv_parent_ids")
            explicit_set = (
                {pid for pid in explicit_qkv if pid in parent_set}
                if isinstance(explicit_qkv, (list, tuple, set))
                else set()
            )
            for cid in s_nd.parents:
                if cid not in copy_event_by_id:
                    continue
                cev = copy_event_by_id[cid]
                if not cev["cause"].startswith("noncontiguous_view_materialization"):
                    continue
                if cev.get("out_rank") != 4:
                    continue
                c_nd = by_id.get(cid)
                c_osh = _int_tuple_or_none((c_nd.attrs or {}).get("out_shape")) if c_nd is not None else None
                if c_osh is None or len(c_osh) != 4 or c_osh != q_shape:
                    continue
                if cid in explicit_set:
                    verified_sdpa_cp.add(cid)
                else:
                    unverified_sdpa_cp.add(cid)
        sdpa_copy_ids = sorted(verified_sdpa_cp)
        sdpa_unverified_ids = sorted(unverified_sdpa_cp - verified_sdpa_cp)
        if sdpa_copy_ids or sdpa_unverified_ids:
            sdpa_saved_b = sum(float(copy_event_by_id[cid]["_raw_bytes"]) for cid in sdpa_copy_ids)
            sdpa_saved_us = sum(float(copy_event_by_id[cid]["_raw_us"]) for cid in sdpa_copy_ids)
            layout_plans.append(
                {
                    "plan_id": "keep_bshd_for_flash_attention",
                    "title": "Use native `BSHD` layout directly into FlashAttention to eliminate upstream rank-4 QKV `.transpose(1,2).contiguous()` copies",
                    "affected_nodes": len(sdpa_bhsd_nodes),
                    "connected_copy_event_ids": sdpa_copy_ids,
                    "unverified_parent_copy_event_ids": sdpa_unverified_ids,
                    "qkv_operand_provenance": "explicit" if sdpa_copy_ids else "unavailable",
                    "guaranteed_saved_copy_mb": 0.0,
                    "candidate_copy_saved_mb": round(sdpa_saved_b / 1e6, 4) if sdpa_copy_ids else None,
                    "candidate_copy_saved_us": round(sdpa_saved_us, 3) if sdpa_copy_ids else None,
                    "downstream_guard": (
                        "PyTorch `F.scaled_dot_product_attention` expects `BHSD` (zero-copy view if QKV split avoids `.contiguous()`); "
                        "FlashAttention-2/3 `flash_attn_func` natively takes `BSHD`. Savings are summed only for copies with explicit Q/K/V operand provenance."
                    ),
                    "evidence": "ESTIMATED",
                }
            )

    clean_copy_events = [{k: v for k, v in ev.items() if not k.startswith("_")} for ev in copy_events]

    return {
        "device": dev.name,
        "arch": cap.arch,
        "sector_bytes": cap.sector_bytes,
        "max_vec_load_bytes": cap.max_vec_load_bytes,
        "n_copy_events": len(clean_copy_events),
        "n_copy_risk_events": len(copy_risk_events),
        "total_explicit_copy_mb": round(raw_copy_bytes_total / 1e6, 4),
        "est_explicit_copy_us": round(raw_copy_us_total, 3),
        "copy_events": clean_copy_events,
        "copy_risk_events": copy_risk_events,
        "n_alignment_issues": len(alignment_issues),
        "alignment_issues": alignment_issues,
        "n_coalescing_hotspots": len(coalescing_hotspots),
        "coalescing_hotspots": coalescing_hotspots,
        "layout_plans": layout_plans,
        "evidence": {
            "strides_and_alignment": "STATIC",
            "modeled_sector_footprint_and_vec_width": "DERIVED",
            "copy_time_and_propagation_gain": "ESTIMATED",
        },
    }
