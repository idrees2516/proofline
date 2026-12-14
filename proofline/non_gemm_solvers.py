"""
non_gemm_solvers -- Competitive Low-Level Schedule Solvers for Modern Non-GEMM Hotspots.

Extends Proofline's discrete hardware-constrained schedule search beyond Dense GEMM / 2D stencils
to cover the three dominant non-GEMM bottleneck families in LLM, VLM, and MoE workloads:

  1. `solve_attention_schedule`:
     Online-softmax FlashAttention / GQA / MQA / DeepSeek MLA (absorbed latent contract) /
     FlashDecoding (`split_kv`) / Paged KV schedule solver. Computes exact O(log(max(Br, Bc)))
     integer floor-sum causal KV-tile totals and exact per-shard split-KV critical paths,
     within-KV-head GQA packing without double-charging issued MMA tiles, independent K and V
     SMEM bank-conflict audits, register-cliff occupancy, and SFU `exp2` vs Tensor Core MMA.

  2. `solve_moe_grouped_gemm_schedule`:
     MoE Grouped GEMM solver comparing `persistent_grouped_gemm`, `padded_batched_gemm`, and
     `per_expert_loop` under unified per-stage (Stage 1 up/gate + Stage 2 down) timing equations,
     strict routing-histogram conservation (`0 <= m_e <= total_tokens`, `sum == T * K`), exact
     log-space capped Zipf water-filling with largest-remainder rounding, M/N/K tile tail
     quantization, and explicit paired-N SwiGLU epilogue layout contracts.

  3. `solve_fused_reduction_schedule`:
     Row-wise fused reduction solver (`rmsnorm`, `layernorm`, `softmax`, `cross_entropy`,
     `rmsnorm_residual_rope`) computing exact occupancy-verified binary-searched capacity limits
     for `persistent_register` (1-pass), `persistent_smem` (1-pass), `looped_two_pass` (or
     `looped_online_one_pass` for streaming cross-entropy), and dependency-sound two-kernel
     `split_row_two_kernel` (Option A for RoPE: Stage 1 writes `U = X + R`, Stage 2 reads `U`;
     2-pass SFU `exp` accounted for two-pass Softmax; full inter-kernel L2 working set).

Every returned report preserves strict per-claim provenance (`STATIC`, `DERIVED`, `ESTIMATED`,
`UNMEASURED`) and verified finite JSON serialization.
"""

from __future__ import annotations

import decimal
import json
import math
from typing import Any, Sequence

from .arch_specs import (
    compute_sm_occupancy,
    get_arch_capability,
    recommend_async_pipeline_note,
)
from .devices import GPU, GPU_PRESETS, _dtype_key, dtype_bytes, parse_device_spec
from .layout_analyzer import analyze_smem_bank_conflicts, max_legal_vector_width


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _require_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


def _safe_float(val: int | float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real number (not bool), got {val!r}")
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds IEEE-754 float64 representable range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} produced non-finite float value {out!r}")
    return out


def _safe_fsum(vals: Sequence[float], name: str) -> float:
    """Sum floats with `math.fsum`, converting float64 overflow/non-finite results to ValueError (kills R11 P2-01!)."""
    try:
        out = math.fsum(vals)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds IEEE-754 float64 representable range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} produced non-finite float value {out!r}")
    return out


def _safe_int_ratio(num: int, den: int, name: str) -> float:
    """Exact Python int/int division converted cleanly to finite float64 (avoids intermediate float(int) overflow; kills R11 P2-02!)."""
    if den <= 0:
        raise ValueError(f"{name} denominator must be positive, got {den!r}")
    try:
        out = num / den
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds IEEE-754 float64 representable range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} produced non-finite float value {out!r}")
    return out


def _assert_finite_json(report: dict[str, Any]) -> dict[str, Any]:
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Non-finite or non-JSON-serializable solver output: {exc}") from exc
    return report


def _resolve_gpu(device: GPU | str | None) -> GPU:
    if device is None:
        return GPU_PRESETS["rtx5090_measured"]
    if isinstance(device, bool):
        raise ValueError(f"device must be a GPU instance, preset string, or None, got {device!r}")
    if isinstance(device, str):
        dev, _ = parse_device_spec(device)
        return dev
    if isinstance(device, GPU):
        return device
    raise TypeError(f"device must be a GPU instance, preset string, or None, got {type(device).__name__}")


def _validate_device_numbers(dev: GPU, dk: str) -> tuple[int, float, float, float, float, float, float]:
    """Validate finite, physically valid device constants (never clamping NaN or negatives silently)."""
    raw_sm = getattr(dev, "sm_count", None)
    if isinstance(raw_sm, bool) or not isinstance(raw_sm, int) or raw_sm <= 0:
        raise ValueError(f"device.sm_count must be a positive integer, got {raw_sm!r}")
    f_tc = _safe_float(dev.peak_flops(dk), "device.peak_flops")
    raw_fp32 = getattr(dev, "F_fp32", None)
    f_fp32 = _safe_float(raw_fp32 if raw_fp32 is not None else dev.peak_flops("fp32"), "device.fp32_flops")
    f_sfu = _safe_float(dev.sfu_flops(), "device.sfu_flops")
    bw = _safe_float(dev.BW, "device.BW")
    tau_g = _safe_float(dev.tau_graph, "device.tau_graph")
    l2_b = _safe_float(dev.l2_bytes, "device.l2_bytes")
    for nm, v in (("peak_flops", f_tc), ("fp32_flops", f_fp32), ("sfu_flops", f_sfu), ("BW", bw), ("l2_bytes", l2_b)):
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"device.{nm} must be finite and > 0, got {v!r}")
    if not math.isfinite(tau_g) or tau_g < 0.0:
        raise ValueError(f"device.tau_graph must be finite and >= 0, got {tau_g!r}")
    return int(raw_sm), f_tc, f_fp32, f_sfu, bw, tau_g, l2_b


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _sm_load_balance_eff(cta_count: int, n_sm: int) -> tuple[int, float]:
    """Return `(sm_waves, sm_wave_eff)` without artificially penalizing high-occupancy kernels."""
    if cta_count <= 0:
        return 0, 1.0
    waves = _ceil_div(cta_count, n_sm)
    return waves, float(cta_count) / float(waves * n_sm)


def _occ_feasible(occ: dict[str, Any]) -> bool:
    """Return True iff `compute_sm_occupancy` reports a feasible configuration."""
    return not bool(occ.get("infeasible", True))


def _occ_extract(occ: dict[str, Any]) -> tuple[int | None, float | None, str]:
    """Extract `(resident_ctas_per_sm, occupancy_pct, limiting_resource)` safely across CUDA/non-CUDA backends."""
    ctas = occ.get("resident_ctas_per_sm")
    pct = occ.get("occupancy_pct")
    lim = str(occ.get("limiting_resource") or "unknown")
    ctas_i = int(ctas) if isinstance(ctas, int) and not isinstance(ctas, bool) else None
    pct_f = float(pct) if isinstance(pct, (int, float)) and not isinstance(pct, bool) and math.isfinite(float(pct)) else None
    return ctas_i, pct_f, lim


def _dominant_stage_binding(stage_dicts: Sequence[dict[str, float]]) -> str:
    """Attribute each sequential stage's realized duration to the exact resource achieving its max."""
    totals: dict[str, float] = {}
    for st in stage_dicts:
        if not st:
            continue
        # Python's max() uses strict `>` comparisons, preserving dict insertion order on exact ties.
        winner = max(st, key=st.__getitem__)
        totals[winner] = totals.get(winner, 0.0) + st[winner]
    if not totals:
        return "unknown"
    return max(totals, key=totals.__getitem__)


def _floor_sum(n: int, m: int, a: int, b: int) -> int:
    """Exact O(log(max(m, a))) integer sum_{i=0}^{n-1} floor((a * i + b) / m) for n >= 0, m > 0, a >= 0, b >= 0."""
    ans = 0
    while n > 0:
        if a >= m:
            ans += (n - 1) * n * (a // m) // 2
            a %= m
        if b >= m:
            ans += n * (b // m)
            b %= m
        y_max = a * n + b
        if y_max < m:
            break
        n = y_max // m
        b = y_max % m
        m, a = a, m
    return ans


def _audit_smem_matrix_layout(rows: int, cols: int, elem_bytes: int, dev: GPU) -> dict[str, Any]:
    """Audit column-access SMEM bank layout and verify final padded/swizzled conflict-free status."""
    eb = max(1, int(elem_bytes))
    vec_b = eb
    for cand_v in (16, 8, 4, 2, 1):
        if cand_v >= eb and (cand_v % eb == 0) and (cand_v // eb) <= cols:
            vec_b = cand_v
            break
    base = analyze_smem_bank_conflicts(
        rows,
        cols,
        eb,
        access_mode="col",
        vec_bytes=vec_b,
        device=dev,
    )
    swiz_fix = base.get("xor_swizzle_fix")
    if isinstance(swiz_fix, dict) and bool(swiz_fix.get("conflict_free")):
        cp = swiz_fix.get("cute_params") or {}
        return {
            "uses_swizzle": True,
            "pad_elems": 0,
            "conflict_free": True,
            "desc": f"Swizzle<{cp.get('B', 0)},{cp.get('M', 0)},{cp.get('S', 0)}>",
        }
    if bool(base.get("conflict_free")):
        return {
            "uses_swizzle": False,
            "pad_elems": 0,
            "conflict_free": True,
            "desc": "none",
        }
    pad_fix = base.get("padding_fix")
    if isinstance(pad_fix, dict) and int(pad_fix.get("pad_elems") or 0) > 0:
        pad_elems = int(pad_fix["pad_elems"])
        return {
            "uses_swizzle": False,
            "pad_elems": pad_elems,
            "conflict_free": bool(pad_fix.get("conflict_free")),
            "desc": f"pad+{pad_elems}e",
        }
    return {
        "uses_swizzle": False,
        "pad_elems": 0,
        "conflict_free": False,
        "desc": "none",
    }


# ---------------------------------------------------------------------------
# 1. Online-Softmax Attention / GQA / MLA / FlashDecoding / Paged-KV Solver
# ---------------------------------------------------------------------------

def _exact_causal_active_pairs(q_len: int, kv_len: int, causal: bool) -> tuple[int, float]:
    """O(1) exact suffix-aligned causal active pair count and row-level max/mean imbalance.

    Query row `i in [0, q_len-1]` attends to `clip(kv_len - q_len + i + 1, 0, kv_len)` keys.
    """
    if not causal:
        return q_len * kv_len, 1.0
    m = min(q_len, kv_len)
    total = m * (2 * kv_len - m + 1) // 2
    mean_row = _safe_float(total, "causal_total_pairs") / _safe_float(q_len, "q_len")
    imbalance = _safe_float(kv_len, "kv_len") / mean_row if mean_row > 0.0 else 1.0
    return total, imbalance


def _causal_qblock_kv_tile_exact(j: int, q_len: int, kv_len: int, br: int, bc: int, causal: bool) -> int:
    """Exact KV-tile count for query block `j`."""
    if not causal:
        return _ceil_div(kv_len, bc)
    row_end = min((j + 1) * br, q_len)
    max_keys = max(0, min(kv_len, kv_len - q_len + row_end))
    return _ceil_div(max_keys, bc) if max_keys > 0 else 0


def _causal_qblock_kv_counts(
    q_len: int,
    kv_len: int,
    br: int,
    bc: int,
    causal: bool,
    split_kv: int = 1,
) -> dict[str, Any]:
    """Exact O(log(max(Br, Bc)) + min(n_int_pairs, Bc / gcd(Br, Bc))) per-Q-block causal KV-tile and split-KV shard statistics."""
    q_blocks = _ceil_div(q_len, br)
    n_kv_max = _ceil_div(kv_len, bc)

    if not causal:
        total_tiles = q_blocks * n_kv_max
        active_q_blocks = q_blocks
        shards_per_qblk = min(n_kv_max, split_kv)
        total_active_shards = q_blocks * shards_per_qblk
        max_shard_tiles = _ceil_div(n_kv_max, split_kv)
        # Internal online-softmax rescales across all shards of each query row: max(0, n_kv_max - split_kv)
        internal_rescale_rows = q_len * max(0, n_kv_max - split_kv)
        valid_kv_positions_per_group = q_blocks * kv_len
        last_rows_nc = q_len - (q_blocks - 1) * br
        max_blk_rows = br if q_blocks >= 2 else last_rows_nc
        mean_shard_nc = float(total_tiles) / float(max(1, total_active_shards))
        shard_imb_nc = max(1.0, float(max_shard_tiles) / max(mean_shard_nc, 1e-12))
        return {
            "q_blocks": q_blocks,
            "active_q_blocks": active_q_blocks,
            "active_q_rows_covered": q_len,
            "total_tiles": total_tiles,
            "valid_kv_positions_per_group": valid_kv_positions_per_group,
            "max_tiles_qblk": n_kv_max,
            "total_active_shards": total_active_shards,
            "max_shard_tiles": max_shard_tiles,
            "internal_rescale_rows": internal_rescale_rows,
            "static_imbalance_active": 1.0,
            "shard_imbalance_active": shard_imb_nc,
            "zigzag_imbalance_active": 1.0,
            "zigzag_num_tasks": q_blocks,
            "zigzag_max_task_tiles": n_kv_max,
            "zigzag_task_hist": {(n_kv_max, 1): q_blocks},
            "merge_active_rows_shards": q_len * shards_per_qblk if split_kv > 1 else 0,
            "max_merge_row_shards": max_blk_rows * shards_per_qblk if split_kv > 1 else 0,
        }

    # Exact decomposition:
    # Interior full blocks: j in [0, q_blocks - 2] each have `br` rows and `k_lin(j) = kv_len - q_len + (j + 1) * br < kv_len`.
    # Last block: j = q_blocks - 1 has `last_rows = q_len - (q_blocks - 1) * br` rows and `max_keys = kv_len` (`n_last = n_kv_max`).
    n_int = q_blocks - 1
    diff = q_len - kv_len
    # First interior block with k_lin(j) >= 1 is j_pos where (j + 1) * br > diff  =>  j >= diff // br
    j_pos = max(0, diff // br) if diff >= 0 else 0
    j_pos = min(j_pos, n_int)
    cnt_int_active = n_int - j_pos

    if cnt_int_active > 0:
        # For i in [0, cnt_int_active - 1], j = j_pos + i, k_lin(j) = (j_pos + 1) * br - diff + br * i >= 1
        b0 = (j_pos + 1) * br - diff + (bc - 1)
        sum_int_tiles = _floor_sum(cnt_int_active, bc, br, b0)
    else:
        sum_int_tiles = 0

    last_rows = q_len - n_int * br
    n_last = n_kv_max
    total_tiles = sum_int_tiles + n_last
    active_q_blocks = cnt_int_active + 1  # Last block always has max_keys = kv_len >= 1

    # Exact in-bounds KV positions read across active Q-blocks (clamping final tail tile to kv_len; never counting OOB keys!)
    tail_oob = n_kv_max * bc - kv_len
    if tail_oob > 0:
        thresh_full = (n_kv_max - 1) * bc
        raw_j_full = (diff + thresh_full) // br if (diff + thresh_full) >= 0 else 0
        j_full = max(j_pos, min(n_int, raw_j_full))
        cnt_full_qblks = (n_int - j_full) + 1
        valid_kv_positions_per_group = total_tiles * bc - cnt_full_qblks * tail_oob
    else:
        valid_kv_positions_per_group = total_tiles * bc

    # Exact split-KV shard counts and per-shard internal rescales over active interior blocks:
    # A block j has n_j >= split_kv iff k_lin(j) > (split_kv - 1) * bc.
    # For j in [j_pos, j_ge - 1]: n_j < split_kv  =>  active_shards = n_j, internal_rescales = 0
    # For j in [j_ge, n_int - 1]: n_j >= split_kv =>  active_shards = split_kv, internal_rescales = n_j - split_kv
    if split_kv <= 1:
        total_active_shards = active_q_blocks
        int_rescales_tiles = sum_int_tiles - cnt_int_active
        last_rescales_tiles = max(0, n_last - 1)
        internal_rescale_rows = br * int_rescales_tiles + last_rows * last_rescales_tiles
        merge_active_rows_shards = 0
        max_merge_row_shards = 0
    else:
        thresh_keys = (split_kv - 1) * bc
        # k_lin(j) > thresh_keys  <=>  (j + 1) * br > diff + thresh_keys  <=>  j >= (diff + thresh_keys) // br
        raw_j_ge = (diff + thresh_keys) // br if (diff + thresh_keys) >= 0 else 0
        j_ge = max(j_pos, min(n_int, raw_j_ge))
        cnt_lt = j_ge - j_pos
        cnt_ge = n_int - j_ge

        if cnt_lt > 0:
            b_lt = (j_pos + 1) * br - diff + (bc - 1)
            sum_lt_tiles = _floor_sum(cnt_lt, bc, br, b_lt)
        else:
            sum_lt_tiles = 0
        sum_ge_tiles = sum_int_tiles - sum_lt_tiles

        int_active_shards = sum_lt_tiles + cnt_ge * split_kv
        last_active_shards = min(n_last, split_kv)
        total_active_shards = int_active_shards + last_active_shards

        int_rescales_tiles = sum_ge_tiles - cnt_ge * split_kv
        last_rescales_tiles = max(0, n_last - split_kv)
        internal_rescale_rows = br * int_rescales_tiles + last_rows * last_rescales_tiles
        merge_active_rows_shards = br * int_active_shards + last_rows * last_active_shards
        # O(1) exact longest single merge CTA workload: monotonic across interior full blocks, compare last interior vs final tail block!
        last_merge_work = last_rows * last_active_shards
        prev_merge_work = 0
        if q_blocks >= 2 and cnt_int_active >= 1:
            prev_tiles = _causal_qblock_kv_tile_exact(q_blocks - 2, q_len, kv_len, br, bc, True)
            prev_merge_work = br * min(prev_tiles, split_kv)
        max_merge_row_shards = max(last_merge_work, prev_merge_work)

    active_q_rows_covered = cnt_int_active * br + last_rows

    max_tiles = n_last
    max_shard_tiles = _ceil_div(max_tiles, split_kv)

    # Active-block imbalance (never inflating imbalance with completely masked empty Q-blocks!)
    mean_active = float(total_tiles) / float(max(1, active_q_blocks))
    static_imb = max(1.0, float(max_tiles) / max(mean_active, 1e-12))
    mean_shard = float(total_tiles) / float(max(1, total_active_shards))
    shard_imb = max(1.0, float(max_shard_tiles) / max(mean_shard, 1e-12))

    # Reverse / zig-zag pairing across the `active_q_blocks` non-empty blocks (j_pos .. q_blocks - 1):
    # Pair offset k with (active_q_blocks - 1 - k). If odd, middle block is a real singleton task (NOT doubled!).
    # Also build the exact O(bc / gcd(br, bc)) paired-task histogram `(tiles, n_qblks) -> count` so
    # parallelism, wave efficiency, and pigeonhole lower bounds ALL use the exact same paired task unit!
    zigzag_task_hist: dict[tuple[int, int], int] = {}
    if active_q_blocks >= 2:
        n_pairs = active_q_blocks // 2
        has_mid = (active_q_blocks % 2) == 1
        num_tasks = n_pairs + (1 if has_mid else 0)
        mean_task = float(total_tiles) / float(num_tasks)
        t_first = _causal_qblock_kv_tile_exact(j_pos, q_len, kv_len, br, bc, True)
        t_pair0 = t_first + n_last
        max_task = t_pair0
        zigzag_task_hist[(t_pair0, 2)] = zigzag_task_hist.get((t_pair0, 2), 0) + 1
        m_int_pairs = n_pairs - 1
        if m_int_pairs > 0:
            period = bc // math.gcd(br, bc)
            q_rep, r_rep = divmod(m_int_pairs, period)
            for r in range(min(m_int_pairs, period)):
                k = 1 + r
                cnt = q_rep + (1 if r < r_rep else 0)
                t_lo = _causal_qblock_kv_tile_exact(j_pos + k, q_len, kv_len, br, bc, True)
                t_hi = _causal_qblock_kv_tile_exact(q_blocks - 1 - k, q_len, kv_len, br, bc, True)
                t_sum = t_lo + t_hi
                zigzag_task_hist[(t_sum, 2)] = zigzag_task_hist.get((t_sum, 2), 0) + cnt
                if t_sum > max_task:
                    max_task = t_sum
        if has_mid:
            t_mid = _causal_qblock_kv_tile_exact(j_pos + n_pairs, q_len, kv_len, br, bc, True)
            zigzag_task_hist[(t_mid, 1)] = zigzag_task_hist.get((t_mid, 1), 0) + 1
            if t_mid > max_task:
                max_task = t_mid
        zigzag_imb = max(1.0, float(max_task) / max(mean_task, 1e-12))
    else:
        num_tasks = 1
        max_task = n_last
        zigzag_task_hist[(n_last, 1)] = 1
        zigzag_imb = 1.0

    return {
        "q_blocks": q_blocks,
        "active_q_blocks": active_q_blocks,
        "active_q_rows_covered": active_q_rows_covered,
        "total_tiles": total_tiles,
        "valid_kv_positions_per_group": valid_kv_positions_per_group,
        "max_tiles_qblk": max_tiles,
        "total_active_shards": total_active_shards,
        "max_shard_tiles": max_shard_tiles,
        "internal_rescale_rows": internal_rescale_rows,
        "static_imbalance_active": static_imb,
        "shard_imbalance_active": shard_imb,
        "zigzag_imbalance_active": zigzag_imb,
        "zigzag_num_tasks": num_tasks,
        "zigzag_max_task_tiles": max_task,
        "zigzag_task_hist": zigzag_task_hist,
        "merge_active_rows_shards": merge_active_rows_shards,
        "max_merge_row_shards": max_merge_row_shards,
    }


def _stage1_paired_pigeonhole_work_floor(
    task_hist: dict[tuple[int, int], int],
    br: int,
    bc: int,
    group_mult: int,
    n_sm: int,
) -> tuple[int, int]:
    """Exact multi-wave indivisible-task pigeonhole lower bound for paired zig-zag persistent CTAs."""
    if not task_hist or group_mult <= 0 or n_sm <= 0:
        return 0, 0
    mma_buckets: dict[int, int] = {}
    sfu_buckets: dict[int, int] = {}
    for (t_tiles, n_blks), cnt in task_hist.items():
        if cnt <= 0 or t_tiles <= 0:
            continue
        mma_buckets[t_tiles] = mma_buckets.get(t_tiles, 0) + cnt
        sfu_ops = t_tiles * br * bc + max(0, t_tiles - n_blks) * br
        sfu_buckets[sfu_ops] = sfu_buckets.get(sfu_ops, 0) + cnt

    best_mma = 0
    cum = 0
    for t_val in sorted(mma_buckets, reverse=True):
        cum += group_mult * mma_buckets[t_val]
        cand = _ceil_div(cum, n_sm) * t_val
        if cand > best_mma:
            best_mma = cand

    best_sfu = 0
    cum = 0
    for s_val in sorted(sfu_buckets, reverse=True):
        cum += group_mult * sfu_buckets[s_val]
        cand = _ceil_div(cum, n_sm) * s_val
        if cand > best_sfu:
            best_sfu = cand
    return best_mma, best_sfu


def _stage1_pigeonhole_work_floor(
    q_len: int,
    kv_len: int,
    br: int,
    bc: int,
    causal: bool,
    split_kv: int,
    group_mult: int,
    n_sm: int,
) -> tuple[int, int]:
    """Exact multi-wave indivisible-CTA pigeonhole lower bound for Attention Stage 1.

    Evaluates `max_{t in [1..max_t]} ceil(#{CTAs with tiles >= t} / n_sm) * work(t)` with ZERO skipped
    thresholds: O(1) for non-causal (at most 2 shard sizes), and exact monotonic branch-and-bound over
    `[1, max_t]` for causal using exact O(log(max(Br, Bc))) `_floor_sum` counts (`waves_ge(t)` is non-increasing while
    `work(t)` is strictly increasing, so `waves_ge(lo) * work(hi)` is an exact sound upper bound on `[lo, hi]`).
    Returns `(min_mma_tiles_per_sm, min_sfu_ops_per_sm)` across all SM waves.
    """
    q_blocks = _ceil_div(q_len, br)
    n_kv_max = _ceil_div(kv_len, bc)
    max_t = _ceil_div(n_kv_max, split_kv)
    if max_t <= 0 or group_mult <= 0 or n_sm <= 0:
        return 0, 0

    n_int = q_blocks - 1
    diff = q_len - kv_len
    j_pos = min(n_int, max(0, diff // br) if diff >= 0 else 0)

    def _sfu_for(t: int) -> int:
        return t * br * bc + max(0, t - 1) * br

    def _waves_ge(t: int) -> int:
        lo_tiles = (t - 1) * split_kv
        if not causal:
            per_blk = 0 if n_kv_max <= lo_tiles else min(split_kv, n_kv_max - lo_tiles)
            shards_ge = q_blocks * per_blk
        else:
            hi_tiles = t * split_kv
            lo_thresh = lo_tiles * bc
            raw_j1 = (diff + lo_thresh) // br if (diff + lo_thresh) >= 0 else 0
            j1 = max(j_pos, min(n_int, raw_j1))
            hi_thresh = (hi_tiles - 1) * bc
            raw_j2 = (diff + hi_thresh) // br if (diff + hi_thresh) >= 0 else 0
            j2 = max(j1, min(n_int, raw_j2))

            cnt_mid = j2 - j1
            if cnt_mid > 0:
                b_mid = (j1 + 1) * br - diff + (bc - 1)
                mid_tiles = _floor_sum(cnt_mid, bc, br, b_mid)
                mid_shards = mid_tiles - cnt_mid * lo_tiles
            else:
                mid_shards = 0
            full_shards = (n_int - j2) * split_kv
            last_shards = min(split_kv, max(0, n_kv_max - lo_tiles))
            shards_ge = mid_shards + full_shards + last_shards
        if shards_ge <= 0:
            return 0
        return _ceil_div(group_mult * shards_ge, n_sm)

    best_mma_tiles = max_t
    best_sfu_ops = _sfu_for(max_t)

    def _eval_point(t: int, w: int | None = None) -> int:
        nonlocal best_mma_tiles, best_sfu_ops
        wt = _waves_ge(t) if w is None else w
        if wt > 0:
            cand_mma = wt * t
            cand_sfu = wt * _sfu_for(t)
            if cand_mma > best_mma_tiles:
                best_mma_tiles = cand_mma
            if cand_sfu > best_sfu_ops:
                best_sfu_ops = cand_sfu
        return wt

    if not causal:
        for t in ([max_t] if max_t == 1 else [max_t, max_t - 1]):
            _eval_point(t)
        return best_mma_tiles, best_sfu_ops

    if max_t <= 2048:
        for t in range(1, max_t + 1):
            _eval_point(t)
        return best_mma_tiles, best_sfu_ops

    # Exact O(step_p * step_n) periodic-quadratic closed-form solver over the unclamped interior [t_L, t_R]
    # (zero skipped thresholds AND zero O(sqrt(N)) branch-and-bound blowup even at q_len=2**105; kills R11 P1-01!).
    _eval_point(1)
    _eval_point(max_t)
    t_L = 1 if diff >= 0 else max(1, 1 + _ceil_div(-diff, split_kv * bc))
    t_R = min(max_t - 1, ((n_int + 1) * br - 1 - diff + bc) // (split_kv * bc))

    # Region A: constant full-shards prefix (diff < 0 and j1 == j2 == 0) + narrow transition into [t_L, t_R]
    if t_L > 1:
        t_const_end = min(t_L - 1, max_t - 1, (-diff - 1 + bc) // (split_kv * bc))
        if t_const_end >= 1:
            _eval_point(t_const_end)
        for t_tr in range(max(1, t_const_end + 1), min(t_L, max_t + 1)):
            _eval_point(t_tr)

    # Region C: tail beyond t_R up to max_t (at most 1-2 transition points + constant last_shards)
    t_tail_start = max(1, t_R + 1)
    if t_tail_start <= max_t:
        if max_t - t_tail_start <= 8:
            for t_tr in range(t_tail_start, max_t + 1):
                _eval_point(t_tr)
        else:
            t_j1_end = min(max_t - 1, 1 + _ceil_div(max(0, n_int * br - diff), split_kv * bc))
            for t_tr in range(t_tail_start, min(max_t + 1, t_j1_end + 2)):
                _eval_point(t_tr)
            _eval_point(max_t - 1)
            _eval_point(max_t)

    # Region B: exact periodic-linear interior [t_L, t_R] where j_pos <= raw_j1 <= raw_j2 <= n_int and last_shards == split_kv
    if t_L <= t_R:
        step_p = br // math.gcd(br, split_kv * bc)
        delta_j = (step_p * split_kv * bc) // br
        d_shards = delta_j * split_kv
        step_n = n_sm // math.gcd(n_sm, group_mult * d_shards)
        step_full = step_p * step_n
        w_slope = (group_mult * d_shards * step_n) // n_sm

        if step_full <= 65536 and w_slope > 0:
            s_a = br * bc + br
            n_residues = min(step_full, t_R - t_L + 1)
            for off in range(n_residues):
                t0 = t_L + off
                k_max = (t_R - t0) // step_full
                w0 = _eval_point(t0)
                if k_max <= 0:
                    continue
                _eval_point(t0 + k_max * step_full)
                # Exact concave quadratic optimum for MMA: (w0 - w_slope * k) * (t0 + step_full * k)
                k_mma = (w0 * step_full - w_slope * t0) // (2 * w_slope * step_full)
                for kc in (k_mma, k_mma + 1):
                    if 0 < kc < k_max:
                        _eval_point(t0 + kc * step_full)
                # Exact concave quadratic optimum for SFU: (w0 - w_slope * k) * (s_a * (t0 + step_full * k) - br)
                c0 = s_a * t0 - br
                c1 = s_a * step_full
                k_sfu = (w0 * c1 - w_slope * c0) // (2 * w_slope * c1)
                for kc in (k_sfu, k_sfu + 1):
                    if 0 < kc < k_max:
                        _eval_point(t0 + kc * step_full)
        else:
            w_int_lo = _eval_point(t_L)
            w_int_hi = _eval_point(t_R)
            if w_int_lo - w_int_hi <= 65536:
                cur_lo = t_L
                cur_w = w_int_lo
                while cur_lo <= t_R and cur_w >= w_int_hi:
                    lo_b, hi_b = cur_lo, t_R
                    while lo_b < hi_b:
                        mid_b = (lo_b + hi_b + 1) // 2
                        if _waves_ge(mid_b) >= cur_w:
                            lo_b = mid_b
                        else:
                            hi_b = mid_b - 1
                    _eval_point(lo_b, cur_w)
                    cur_lo = lo_b + 1
                    if cur_lo <= t_R:
                        cur_w = _waves_ge(cur_lo)
            else:
                raise ValueError(
                    f"Exact causal pigeonhole search requires bounded periodic stride (got step_full={step_full}, "
                    f"n_sm={n_sm}, max_t={max_t})"
                )

    return best_mma_tiles, best_sfu_ops


def _stage2_pigeonhole_merge_floor(
    q_len: int,
    kv_len: int,
    br: int,
    bc: int,
    causal: bool,
    split_kv: int,
    head_mult: int,
    n_sm: int,
) -> int:
    """Exact multi-wave indivisible-CTA pigeonhole lower bound for Split-KV Stage 2 merge CTAs.

    Evaluates `max_w ceil(#{merge CTAs with row_shards >= w} / n_sm) * w` over all <= split_kv + 1
    distinct Q-block merge workload levels in O(split_kv) (<= 33 levels, independent of seq_len).
    """
    if split_kv <= 1 or head_mult <= 0 or n_sm <= 0:
        return 0
    q_blocks = _ceil_div(q_len, br)
    n_kv_max = _ceil_div(kv_len, bc)
    n_int = q_blocks - 1
    last_rows = q_len - n_int * br
    last_shards = min(n_kv_max, split_kv)
    w_last = last_rows * last_shards

    diff = q_len - kv_len
    j_pos = min(n_int, max(0, diff // br) if diff >= 0 else 0)

    levels = {br * s for s in range(1, min(n_kv_max, split_kv) + 1)}
    if w_last > 0:
        levels.add(w_last)

    best_work = w_last
    for w in levels:
        s_req = _ceil_div(w, br)
        if s_req > split_kv or n_int <= 0:
            cnt_int_ge = 0
        elif not causal:
            cnt_int_ge = n_int if n_kv_max >= s_req else 0
        else:
            thresh_k = (s_req - 1) * bc
            raw_j = (diff + thresh_k) // br if (diff + thresh_k) >= 0 else 0
            j_ge = max(j_pos, min(n_int, raw_j))
            cnt_int_ge = n_int - j_ge
        blks_ge = cnt_int_ge + (1 if w_last >= w else 0)
        if blks_ge <= 0:
            continue
        ctas_ge = head_mult * blks_ge
        cand = _ceil_div(ctas_ge, n_sm) * w
        if cand > best_work:
            best_work = cand
    return best_work


def solve_attention_schedule(
    *,
    batch: int,
    num_q_heads: int,
    q_len: int,
    kv_len: int,
    head_dim: int,
    num_kv_heads: int | None = None,
    v_head_dim: int | None = None,
    causal: bool = True,
    dtype: Any = "bf16",
    kv_dtype: Any | None = None,
    device: GPU | str | None = None,
    mla_kv_lora_rank: int | None = None,
    mla_rope_dim: int = 64,
    paged_kv_block_size: int | None = None,
    top_k: int = 3,
    max_regs_per_thread: int = 255,
    target_name: str = "attention",
) -> dict[str, Any]:
    """Competitively search FlashAttention / GQA / MLA / FlashDecoding tile & split-KV schedules."""
    b_i = _require_pos_int(batch, "batch")
    hq_i = _require_pos_int(num_q_heads, "num_q_heads")
    ql_i = _require_pos_int(q_len, "q_len")
    kvl_i = _require_pos_int(kv_len, "kv_len")
    d_qk_in = _require_pos_int(head_dim, "head_dim")
    d_v_in = _require_pos_int(v_head_dim if v_head_dim is not None else d_qk_in, "v_head_dim")
    causal_b = _require_bool(causal, "causal")
    top_k_i = _require_pos_int(top_k, "top_k")
    max_regs_i = _require_pos_int(max_regs_per_thread, "max_regs_per_thread")
    tgt_str = _require_str(target_name, "target_name")

    if mla_kv_lora_rank is not None:
        mla_rank_i = _require_pos_int(mla_kv_lora_rank, "mla_kv_lora_rank")
        mla_rope_i = _require_pos_int(mla_rope_dim, "mla_rope_dim")
        # Absorbed latent MLA contract: all Q heads share 1 compressed KV latent head of dim (r + d_rope), V dim = r
        hkv_i = 1
        d_qk = mla_rank_i + mla_rope_i
        d_v = mla_rank_i
        mla_contract = "absorbed_latent_attention(excludes_up_down_projections)"
    else:
        mla_rank_i = None
        mla_rope_i = 0
        hkv_i = _require_pos_int(num_kv_heads if num_kv_heads is not None else hq_i, "num_kv_heads")
        if hq_i % hkv_i != 0:
            raise ValueError(f"num_q_heads ({hq_i}) must be divisible by num_kv_heads ({hkv_i})")
        d_qk = d_qk_in
        d_v = d_v_in
        mla_contract = None

    page_blk_i = _require_pos_int(paged_kv_block_size, "paged_kv_block_size") if paged_kv_block_size is not None else None

    dev = _resolve_gpu(device)
    cap = get_arch_capability(dev)
    dk = _dtype_key(dtype)
    kv_dk = _dtype_key(kv_dtype) if kv_dtype is not None else dk
    b_q = _safe_float(dtype_bytes(dk), "b_q")
    b_kv = _safe_float(dtype_bytes(kv_dk), "b_kv")
    if b_q < 1.0 or b_kv < 1.0:
        raise ValueError(f"Sub-byte packed attention dtype ({dk}/{kv_dk}) requires explicit dequant kernel modeling.")
    n_sm, f_tc, f_fp32, f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    gqa_group = hq_i // hkv_i
    is_decode = ql_i <= 16
    variant = (
        "mla"
        if mla_rank_i is not None
        else ("mqa" if hkv_i == 1 and hq_i > 1 else ("gqa" if gqa_group > 1 else "mha"))
    )

    active_pairs, causal_row_imbalance_x = _exact_causal_active_pairs(ql_i, kvl_i, causal_b)
    qk_flops = _safe_float(2 * b_i * hq_i * active_pairs * d_qk, "qk_flops")
    pv_flops = _safe_float(2 * b_i * hq_i * active_pairs * d_v, "pv_flops")
    total_mma_flops = _safe_float(qk_flops + pv_flops, "total_mma_flops")
    base_exp2_ops = _safe_float(b_i * hq_i * active_pairs, "base_exp2_ops")

    # Unify masked-Q reading contract across compulsory floor, non-split, and split-KV:
    # completely causally masked Q rows (when causal=True and q_len > kv_len) never need to read Q from HBM,
    # while output O still accounts for writing the full output tensor.
    active_q_rows = min(ql_i, kvl_i) if causal_b else ql_i
    q_compulsory_bytes = _safe_float(b_i * hq_i * active_q_rows * d_qk, "q_active_elems") * b_q
    o_bytes = _safe_float(b_i * hq_i * ql_i * d_v, "o_elems") * b_q
    if mla_rank_i is not None:
        kv_bytes_per_pos = _safe_float(mla_rank_i + mla_rope_i, "mla_kv_dim") * b_kv
        kv_comp_bytes = _safe_float(b_i * kvl_i, "mla_kv_pos") * kv_bytes_per_pos
    else:
        kv_bytes_per_pos = _safe_float(d_qk + d_v, "kv_dim") * b_kv
        kv_comp_bytes = _safe_float(b_i * hkv_i * kvl_i, "kv_pos") * kv_bytes_per_pos
    q_comp_total = _safe_fsum([q_compulsory_bytes, kv_comp_bytes, o_bytes], "q_comp_total")
    t_lb_s = max(total_mma_flops / f_tc, base_exp2_ops / f_sfu, q_comp_total / bw, tau_g_s)

    # Candidate discrete space
    if is_decode:
        br_opts = [16, 32, 64] if (ql_i * gqa_group) >= 16 else [16]
        bc_opts = [16, 32, 64, 128]
        warp_opts = [4, 8] if cap.has_wgmma else [2, 4, 8]
        split_opts = [1, 2, 4, 8, 16, 32]
    else:
        br_opts = [32, 64, 128]
        bc_opts = [32, 64, 128]
        warp_opts = [4, 8]
        split_opts = [1, 2, 4]

    stage_opts = [1, 2, 3] if (cap.has_cp_async or cap.has_tma) else [1, 2]
    can_overlap_sfu_hw = bool(cap.has_wgmma or cap.has_tcgen05)

    # Pre-cache independent K and V SMEM bank-conflict audits OUTSIDE the 5-deep loop!
    k_cols = (mla_rank_i + mla_rope_i) if mla_rank_i is not None else d_qk
    v_cols = d_v
    b_kv_i = int(round(b_kv))
    k_bank_cache: dict[int, dict[str, Any]] = {}
    v_bank_cache: dict[int, dict[str, Any]] = {}
    for bc in bc_opts:
        k_bank_cache[bc] = _audit_smem_matrix_layout(bc, k_cols, b_kv_i, dev)
        if mla_rank_i is not None or v_cols == k_cols:
            v_bank_cache[bc] = k_bank_cache[bc]
        else:
            v_bank_cache[bc] = _audit_smem_matrix_layout(bc, v_cols, b_kv_i, dev)

    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    rej_hist: dict[str, int] = {}
    attempted = 0

    def _rec_rej(bucket: str, cfg: dict[str, Any], reason: str) -> None:
        rej_hist[bucket] = rej_hist.get(bucket, 0) + 1
        if len(rejected) < 12:
            rejected.append({"bucket": bucket, "tile": cfg, "reason": reason})

    per_sm_tc = f_tc / float(n_sm)
    per_sm_sfu = f_sfu / float(n_sm)

    for br in br_opts:
        # Strict within-KV-head GQA packing (NEVER cross KV-head boundaries!)
        gqa_packed = min(gqa_group, max(1, br // max(1, ql_i))) if is_decode else 1
        head_groups_per_kv = _ceil_div(gqa_group, gqa_packed)
        head_groups_per_batch = hkv_i * head_groups_per_kv
        q_blocks = _ceil_div(ql_i, br) if not is_decode else 1
        base_ctas = b_i * head_groups_per_batch * q_blocks

        # True M-tail utilization across ALL Q-blocks
        if is_decode:
            m_tail_eff = float(ql_i * gqa_group) / float(head_groups_per_kv * br)
        else:
            m_tail_eff = float(ql_i) / float(q_blocks * br)
        m_tail_eff = min(1.0, max(1e-6, m_tail_eff))

        for bc in bc_opts:
            if bc > max(32, kvl_i * 2):
                continue
            kv_blocks_total = max(1, _ceil_div(kvl_i, bc))
            k_lay = k_bank_cache[bc]
            v_lay = v_bank_cache[bc]
            k_pad = int(k_lay["pad_elems"])
            v_pad = int(v_lay["pad_elems"])
            both_conflict_free = bool(k_lay["conflict_free"] and v_lay["conflict_free"])
            swizzle_str = k_lay["desc"] if (mla_rank_i is not None or k_lay["desc"] == v_lay["desc"]) else f"K:{k_lay['desc']},V:{v_lay['desc']}"

            q_stat_base = _causal_qblock_kv_counts(ql_i, kvl_i, br, bc, causal_b, split_kv=1)
            active_base_ctas = b_i * head_groups_per_batch * int(q_stat_base["active_q_blocks"])

            for split_kv in split_opts:
                if split_kv > 1 and (kv_blocks_total < split_kv or active_base_ctas >= n_sm * 3):
                    continue
                q_stat = q_stat_base if split_kv == 1 else _causal_qblock_kv_counts(ql_i, kvl_i, br, bc, causal_b, split_kv=split_kv)
                tot_qblk_kv_tiles = int(q_stat["total_tiles"])
                valid_kv_pos_grp = int(q_stat["valid_kv_positions_per_group"])
                active_q_blocks = int(q_stat["active_q_blocks"])
                active_q_rows_covered = int(q_stat["active_q_rows_covered"])
                total_active_shards = int(q_stat["total_active_shards"])
                max_shard_tiles = int(q_stat["max_shard_tiles"])
                internal_rescale_rows = int(q_stat["internal_rescale_rows"])
                cta_static_imb = float(q_stat["static_imbalance_active"])
                cta_shard_imb = float(q_stat["shard_imbalance_active"])
                cta_zigzag_imb = float(q_stat["zigzag_imbalance_active"])
                merge_rows_shards = int(q_stat["merge_active_rows_shards"])
                max_merge_row_shards = int(q_stat["max_merge_row_shards"])

                cta_count = base_ctas * split_kv
                active_cta_count = max(1, b_i * head_groups_per_batch * total_active_shards)

                for nw in warp_opts:
                    threads = nw * cap.warp_size
                    if threads > cap.max_threads_per_cta:
                        continue
                    o_acc_regs = _ceil_div(br * d_v, threads)
                    s_acc_regs = _ceil_div(br * bc, threads)
                    stat_regs = 2 * max(1, _ceil_div(br, max(1, nw * 8)))
                    est_regs = min(512, o_acc_regs + s_acc_regs + stat_regs + 28)

                    for ns in stage_opts:
                        attempted += 1
                        cfg_tag = {
                            "Br": br,
                            "Bc": bc,
                            "num_warps": nw,
                            "num_stages": ns,
                            "split_kv": split_kv,
                            "gqa_packed_heads": gqa_packed,
                        }
                        reg_cap = min(max_regs_i, cap.max_regs_per_thread_hw)
                        if est_regs > reg_cap:
                            _rec_rej("register_cap_exceeded", cfg_tag, f"Estimated {est_regs} regs/thread > cap {reg_cap}.")
                            continue

                        # Exact SMEM including independent K and V layout padding bytes
                        if mla_rank_i is not None:
                            kv_tile_bytes = bc * (mla_rank_i + mla_rope_i + k_pad) * b_kv
                        else:
                            kv_tile_bytes = bc * ((d_qk + k_pad) + (d_v + v_pad)) * b_kv
                        q_tile_bytes = br * d_qk * b_q
                        p_tile_bytes = br * bc * b_q
                        barrier_scratch_bytes = 256 if (cap.has_tma or cap.has_cp_async) else 64
                        smem_bytes = int(math.ceil(q_tile_bytes + ns * kv_tile_bytes + p_tile_bytes + barrier_scratch_bytes))
                        smem_kb = smem_bytes / 1024.0
                        if smem_kb > cap.max_smem_per_cta_kb:
                            _rec_rej(
                                "smem_cap_exceeded",
                                cfg_tag,
                                f"Staged SMEM {smem_kb:.1f} KiB > {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}.",
                            )
                            continue

                        occ = compute_sm_occupancy(
                            regs_per_thread=est_regs,
                            threads_per_cta=threads,
                            smem_bytes_per_cta=smem_bytes,
                            device=dev,
                        )
                        if not _occ_feasible(occ):
                            _rec_rej("occupancy_infeasible", cfg_tag, f"0 resident CTAs/SM ({occ.get('limiting_resource')}).")
                            continue

                        active_ctas_sm, occ_pct_val, occ_lim = _occ_extract(occ)

                        # Issued MMA pairs using ACTUAL packed head groups (NEVER double-charging GQA-packed heads!)
                        issued_tile_pairs = _safe_float(b_i * head_groups_per_batch * tot_qblk_kv_tiles * br * bc, "issued_tile_pairs")
                        useful_pairs_f = _safe_float(b_i * hq_i * active_pairs, "useful_pairs")
                        tile_quant_mult = max(1.0, issued_tile_pairs / max(useful_pairs_f, 1.0))

                        # Unified task-unit evaluator: task count, waves, sm_fill, causal imbalance, and
                        # multi-wave pigeonhole floors ALWAYS refer to the exact same scheduling task unit!
                        tile_mma_flops = 2.0 * float(br * bc * (d_qk + d_v))
                        issued_rescale_tile_rows = max(0, tot_qblk_kv_tiles - total_active_shards) * br
                        issued_exp2_ops = issued_tile_pairs + _safe_float(
                            b_i * head_groups_per_batch * issued_rescale_tile_rows, "issued_rescale_exp2_ops"
                        )

                        def _eval_stage1_order(
                            order_nm: str,
                            task_ctas: int,
                            pen_imb: float,
                            max_unit_tiles: int,
                            pig_mma: int,
                            pig_sfu: int,
                        ) -> tuple[float, float, float, bool, str, int, float, int, int, float, float]:
                            w_o, w_eff_o = _sm_load_balance_eff(task_ctas, n_sm)
                            sm_f_o = min(1.0, float(task_ctas) / float(n_sm))
                            eff_p_o = max(1e-6, min(w_eff_o, sm_f_o))
                            c_mma = (_safe_float(pig_mma, "pigeon_mma_tiles") * tile_mma_flops) / per_sm_tc
                            c_sfu = _safe_float(pig_sfu, "pigeon_sfu_ops") / per_sm_sfu
                            w_mma = ((total_mma_flops * tile_quant_mult) / f_tc) / eff_p_o * pen_imb
                            w_sfu = (issued_exp2_ops / f_sfu) / eff_p_o * pen_imb
                            tm_o = max(w_mma, c_mma)
                            ts_o = max(w_sfu, c_sfu)
                            ov_o = bool(can_overlap_sfu_hw and nw >= 4 and max_unit_tiles >= 2)
                            tc_o = max(tm_o, ts_o) if ov_o else (max(tm_o, ts_o) + 0.35 * min(tm_o, ts_o))
                            return tc_o, tm_o, ts_o, ov_o, order_nm, task_ctas, pen_imb, max_unit_tiles, w_o, w_eff_o, sm_f_o

                        can_try_zigzag = bool(causal_b and not is_decode and active_q_blocks >= 2 and split_kv == 1)
                        std_pen = cta_static_imb if can_try_zigzag else 1.0
                        pigeon_mma_std, pigeon_sfu_std = _stage1_pigeonhole_work_floor(
                            ql_i, kvl_i, br, bc, causal_b, split_kv, b_i * head_groups_per_batch, n_sm
                        )
                        best_ord = _eval_stage1_order(
                            "standard", active_cta_count, std_pen, max_shard_tiles, pigeon_mma_std, pigeon_sfu_std
                        )
                        if can_try_zigzag:
                            zz_task_ctas = max(1, b_i * head_groups_per_batch * int(q_stat["zigzag_num_tasks"]))
                            zz_max_t = int(q_stat["zigzag_max_task_tiles"])
                            pigeon_mma_zz, pigeon_sfu_zz = _stage1_paired_pigeonhole_work_floor(
                                q_stat["zigzag_task_hist"], br, bc, b_i * head_groups_per_batch, n_sm
                            )
                            zz_ord = _eval_stage1_order(
                                "persistent_zigzag_causal",
                                zz_task_ctas,
                                cta_zigzag_imb,
                                zz_max_t,
                                pigeon_mma_zz,
                                pigeon_sfu_zz,
                            )
                            if zz_ord[0] < best_ord[0]:
                                best_ord = zz_ord

                        (
                            t_stage1_comp_s,
                            t_mma_s,
                            t_sfu_s,
                            overlap_active,
                            sched_order,
                            sched_active_ctas,
                            causal_sched_penalty,
                            sched_max_tiles,
                            waves,
                            sm_wave_eff,
                            sm_fill,
                        ) = best_ord
                        empty_q_blocks = max(0, q_blocks - active_q_blocks)
                        empty_q_zero_fill_ctas = (
                            (b_i * hq_i * empty_q_blocks)
                            if split_kv > 1
                            else (b_i * head_groups_per_batch * empty_q_blocks)
                        )
                        # Account explicitly for zero-fill output writeback CTAs on fully masked causal Q-blocks (kills R10 P2-01)
                        launched_cta_count = (
                            (sched_active_ctas + empty_q_zero_fill_ctas)
                            if sched_order == "persistent_zigzag_causal"
                            else cta_count
                        )
                        # Report true CTA/shard imbalance independently of whether zigzag timing penalty applied (fixes R8 P2-01!)
                        reported_cta_imb = cta_zigzag_imb if sched_order == "persistent_zigzag_causal" else cta_shard_imb

                        # Causal-bounded in-bounds KV HBM traffic: clamps tail tiles to kv_len (never counts OOB keys or empty Q-blocks!)
                        uncached_kv_bytes = _safe_float(b_i * head_groups_per_batch * valid_kv_pos_grp, "uncached_valid_kv_pos") * kv_bytes_per_pos
                        q_groups_sharing_kv = max(1, head_groups_per_kv * active_q_blocks)
                        kv_fits_l2 = kv_comp_bytes <= 0.7 * l2_b
                        raw_kv_mult = 1.0 if (kv_fits_l2 or q_groups_sharing_kv == 1) else min(float(q_groups_sharing_kv), 1.0 + 0.35 * (q_groups_sharing_kv - 1))

                        paged_aligned = True
                        paged_penalty = 1.0
                        if page_blk_i is not None:
                            paged_aligned = (bc % page_blk_i == 0) or (page_blk_i % bc == 0)
                            paged_penalty = 1.02 if paged_aligned else 1.15

                        kv_eff_bytes = min(uncached_kv_bytes, max(kv_comp_bytes, kv_comp_bytes * raw_kv_mult)) * paged_penalty
                        # Active non-empty Q-block bytes (tile-aligned >= compulsory active Q rows, consistent across split & non-split!)
                        q_active_tile_bytes = _safe_float(b_i * hq_i * active_q_rows_covered * d_qk, "q_active_tile_elems") * b_q
                        if split_kv > 1:
                            # Stage 1: only active non-empty shards load their own Q rows and write partial (O, LSE) workspace!
                            ws_bytes = _safe_float(b_i * hq_i * merge_rows_shards, "ws_row_shards") * (float(d_v) * 4.0 + 4.0)
                            q_split_uncached = _safe_float(b_i * hq_i * merge_rows_shards, "q_split_active_rows") * float(d_qk) * b_q
                            q_split_bytes = min(q_active_tile_bytes, q_split_uncached) if q_active_tile_bytes <= 0.5 * l2_b else q_split_uncached
                            stage1_hbm_bytes = q_split_bytes + kv_eff_bytes + ws_bytes
                            t_stage1_hbm_s = stage1_hbm_bytes / bw
                            stage1_s = max(t_stage1_comp_s, t_stage1_hbm_s, tau_g_s)

                            # Stage 2 merge kernel: active merge CTAs drive compute parallelism; full-output launch also covers zero-fill CTAs for fully masked causal Q-blocks!
                            stage2_ctas = max(1, b_i * hq_i * active_q_blocks)
                            stage2_launched_ctas = max(1, b_i * hq_i * q_blocks)
                            _, s2_eff = _sm_load_balance_eff(stage2_ctas, n_sm)
                            s2_par = max(1e-6, min(s2_eff, min(1.0, float(stage2_ctas) / float(n_sm))))
                            s2_alu_ops = _safe_float(b_i * hq_i * merge_rows_shards, "s2_row_shards") * (2.0 * float(d_v) + 4.0)
                            s2_sfu_ops = _safe_float(b_i * hq_i * merge_rows_shards, "s2_sfu")
                            per_sm_fp32 = f_fp32 / float(n_sm)
                            pigeon_merge_work = _stage2_pigeonhole_merge_floor(
                                ql_i, kvl_i, br, bc, causal_b, split_kv, b_i * hq_i, n_sm
                            )
                            crit_merge_alu_s = (_safe_float(max(max_merge_row_shards, pigeon_merge_work), "pigeon_merge_work") * (2.0 * float(d_v) + 4.0)) / per_sm_fp32
                            crit_merge_sfu_s = _safe_float(max(max_merge_row_shards, pigeon_merge_work), "pigeon_merge_work_sfu") / per_sm_sfu
                            stage2_comp_s = max(
                                (s2_alu_ops / f_fp32) / s2_par,
                                (s2_sfu_ops / f_sfu) / s2_par,
                                crit_merge_alu_s,
                                crit_merge_sfu_s,
                            )
                            stage2_hbm_bytes = ws_bytes + o_bytes
                            t_stage2_hbm_s = stage2_hbm_bytes / bw
                            stage2_s = max(stage2_comp_s, t_stage2_hbm_s, tau_g_s)

                            t_eff_s = stage1_s + stage2_s
                            total_hbm_bytes = _safe_fsum([stage1_hbm_bytes, stage2_hbm_bytes], "total_hbm_bytes")
                            t_hbm_s = total_hbm_bytes / bw
                            sched_kind = "flash_decoding_split_kv"
                            s1_comp_key = "sfu_exp2" if t_sfu_s > t_mma_s else "tensor_core_mma"
                            binding = _dominant_stage_binding(
                                [
                                    {"hbm_kv_bandwidth": t_stage1_hbm_s, s1_comp_key: t_stage1_comp_s, "launch_latency": tau_g_s},
                                    {"split_kv_merge_workspace_hbm": t_stage2_hbm_s, "split_kv_merge_compute": stage2_comp_s, "launch_latency": tau_g_s},
                                ]
                            )
                        else:
                            ws_bytes = 0.0
                            stage2_launched_ctas = 0
                            total_hbm_bytes = _safe_fsum([q_active_tile_bytes, kv_eff_bytes, o_bytes], "total_hbm_bytes")
                            t_hbm_s = total_hbm_bytes / bw
                            t_eff_s = max(t_stage1_comp_s, t_hbm_s, tau_g_s)
                            sched_kind = "flash_attn_mla" if mla_rank_i is not None else ("flash_attn_gqa_packed" if gqa_packed > 1 else "flash_attn_standard")
                            s1_comp_key = "sfu_exp2" if t_sfu_s > t_mma_s else "tensor_core_mma"
                            binding = _dominant_stage_binding(
                                [{"hbm_kv_bandwidth": t_hbm_s, s1_comp_key: t_stage1_comp_s, "launch_latency": tau_g_s}]
                            )
                        lb_tol_s = max(1e-12, 1e-12 * max(t_eff_s, t_lb_s))
                        if t_eff_s + lb_tol_s < t_lb_s:
                            raise AssertionError(f"Attention candidate {t_eff_s} violated model lower bound {t_lb_s}")

                        sfu_ratio = (t_sfu_s / t_mma_s) if t_mma_s > 0.0 else 0.0
                        feasible.append(
                            {
                                "schedule_kind": sched_kind,
                                "schedule_order": sched_order,
                                "Br": br,
                                "Bc": bc,
                                "num_warps": nw,
                                "num_stages": ns,
                                "split_kv": split_kv,
                                "gqa_packed_heads": gqa_packed,
                                "cta_count": launched_cta_count,
                                "active_non_empty_ctas": sched_active_ctas,
                                "empty_q_zero_fill_ctas": empty_q_zero_fill_ctas,
                                "stage2_merge_launched_ctas": stage2_launched_ctas,
                                "max_kv_tiles_per_shard": max_shard_tiles,
                                "max_kv_tiles_per_scheduling_task": sched_max_tiles,
                                "waves": waves,
                                "wave_efficiency": round(sm_wave_eff, 4),
                                "sm_fill_ratio": round(sm_fill, 4),
                                "m_tail_efficiency": round(m_tail_eff, 4),
                                "tile_quant_mult": round(tile_quant_mult, 4),
                                "cta_causal_imbalance_x": round(reported_cta_imb, 3),
                                "sfu_mma_overlap_modeled": overlap_active,
                                "staged_smem_kb": round(smem_kb, 2),
                                "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
                                "smem_swizzle": swizzle_str,
                                "smem_bank_conflict_free": both_conflict_free,
                                "est_regs_per_thread": est_regs,
                                "occupancy_pct": round(occ_pct_val, 2) if occ_pct_val is not None else None,
                                "active_ctas_per_sm": active_ctas_sm,
                                "occupancy_limiter": occ_lim,
                                "next_reg_cliff_down": occ.get("next_reg_cliff_down"),
                                "paged_kv_aligned": paged_aligned,
                                "split_kv_workspace_mib": round(ws_bytes / (1024.0**2), 4),
                                "total_hbm_mb": round(total_hbm_bytes / 1e6, 4),
                                "t_mma_us": round(t_mma_s * 1e6, 3),
                                "t_sfu_exp2_us": round(t_sfu_s * 1e6, 3),
                                "t_hbm_us": round(t_hbm_s * 1e6, 3),
                                "sfu_to_mma_ratio": round(sfu_ratio, 3),
                                "est_effective_us": round(t_eff_s * 1e6, 3),
                                "binding": binding,
                                "_raw_est_s": t_eff_s,
                                "_raw_ws": ws_bytes,
                                "_raw_occ": occ_pct_val if occ_pct_val is not None else -1.0,
                                "_raw_sfu_ratio": sfu_ratio,
                                "_raw_causal_imb": reported_cta_imb,
                                "_can_try_zigzag": can_try_zigzag,
                            }
                        )

    feasible.sort(key=lambda c: (c["_raw_est_s"], c["_raw_ws"], -c["_raw_occ"]))
    top_candidates: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for c in feasible:
        sig = (c["schedule_kind"], c["Br"], c["Bc"], c["split_kv"], c["num_warps"])
        if sig in seen:
            continue
        seen.add(sig)
        top_candidates.append(c)
        if len(top_candidates) >= top_k_i:
            break

    best = top_candidates[0] if top_candidates else None
    t_lb_us = t_lb_s * 1e6

    alerts: list[str] = []
    if best is not None:
        if best["_raw_sfu_ratio"] >= 0.75:
            alerts.append(
                f"SFU exp2 pressure is high (t_sfu/t_mma = {best['sfu_to_mma_ratio']:.2f}x on {cap.arch}); "
                + (
                    "overlap MMA with softmax via warp-specialized producer/consumer warpgroups."
                    if can_overlap_sfu_hw
                    else "SFU MUFU.EX2 partially serializes with MMA on non-warp-specialized warps."
                )
            )
        if causal_b and not is_decode and best["_raw_causal_imb"] > 1.25:
            if best.get("schedule_order") == "persistent_zigzag_causal":
                alerts.append(
                    f"Causal mask retains {best['cta_causal_imbalance_x']:.2f}x residual CTA-level KV-tile imbalance "
                    "even after persistent zig-zag pairing."
                )
            elif best.get("_can_try_zigzag"):
                alerts.append(
                    f"Causal mask retains {best['cta_causal_imbalance_x']:.2f}x CTA-level KV-tile imbalance; "
                    "persistent zig-zag pairing was evaluated but did not improve modeled stage-1 latency for this configuration."
                )
            else:
                alerts.append(
                    f"Causal mask creates {best['cta_causal_imbalance_x']:.2f}x split-KV shard imbalance across active CTAs; "
                    "consider dynamic tile work-stealing."
                )
        if page_blk_i is not None and not best["paged_kv_aligned"]:
            alerts.append(f"Paged KV block size ({page_blk_i}) does not divide Bc={best['Bc']}; align page block size.")
        if cap.has_tmem:
            alerts.append("sm100 tcgen05 path uses Tensor Memory (TMEM) for accumulators; validate TMEM column budget separately.")
        if dk != kv_dk:
            alerts.append(f"Mixed Q({dk})/KV({kv_dk}) precision requires on-the-fly KV dequantization before MMA (extra ALU/register overhead).")

    report = {
        "target": tgt_str,
        "op_family": "attention",
        "variant": variant,
        "phase": "decode" if is_decode else "prefill",
        "device": dev.name,
        "arch": cap.arch,
        "problem": {
            "batch": b_i,
            "num_q_heads": hq_i,
            "num_kv_heads": hkv_i,
            "gqa_group": gqa_group,
            "q_len": ql_i,
            "kv_len": kvl_i,
            "head_dim": d_qk,
            "v_head_dim": d_v,
            "causal": causal_b,
            "dtype": dk,
            "kv_dtype": kv_dk,
            "mla_kv_lora_rank": mla_rank_i,
            "mla_rope_dim": mla_rope_i if mla_rank_i is not None else None,
            "mla_contract": mla_contract,
            "paged_kv_block_size": page_blk_i,
            "sfu_execution_policy": "issued_tile_lanes(Br*Bc_per_active_tile_plus_tile_rescales)",
            "kv_hbm_bound_policy": "in_bounds_valid_positions_clamped_to_kv_len(empty_masked_qblocks_excluded)",
            "q_hbm_bound_policy": "compulsory_uses_active_q_rows;candidates_charge_tile_aligned_active_q_blocks",
        },
        "work_summary": {
            "active_qk_pairs_per_head": active_pairs,
            "causal_row_imbalance_x": round(causal_row_imbalance_x, 3),
            "W_mma_GFLOP": round(total_mma_flops / 1e9, 4),
            "base_exp2_MOPS": round(base_exp2_ops / 1e6, 4),
            "Q_compulsory_MB": round(q_comp_total / 1e6, 4),
            "kv_fits_l2": bool(kv_comp_bytes <= 0.7 * l2_b),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "pipeline_isa_note": recommend_async_pipeline_note(dev, best["num_stages"] if best else 2, op_family="attention"),
        "n_candidates_evaluated": attempted,
        "n_feasible": len(feasible),
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "rejected_candidates": rejected[:8],
        "alerts": alerts,
        "evidence": {
            "shapes_causal_pairs_flops_compulsory_hbm": "DERIVED",
            "cta_counts_smem_swizzle_workspace": "DERIVED",
            "register_pressure_occupancy_sfu_overlap_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)


# ---------------------------------------------------------------------------
# 2. MoE Grouped GEMM Schedule Solver (Unified Per-Stage Timing & Skew Bounds)
# ---------------------------------------------------------------------------

def _validate_routing_conservation(counts: list[int], num_experts: int, total_tokens: int, top_k_experts: int) -> None:
    expected_total = total_tokens * top_k_experts
    if len(counts) != num_experts:
        raise ValueError(f"routing_counts length ({len(counts)}) must equal num_experts ({num_experts})")
    for idx, c in enumerate(counts):
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            raise ValueError(f"routing_counts[{idx}] must be a non-negative integer, got {c!r}")
        if c > total_tokens:
            raise ValueError(
                f"routing_counts[{idx}] ({c}) exceeds total_tokens ({total_tokens}); "
                "non-duplicate top-k routing cannot assign a token to the same expert more than once."
            )
    s = sum(counts)
    if s != expected_total:
        raise ValueError(
            f"sum(routing_counts) ({s}) must equal total_tokens * top_k_experts ({expected_total}); "
            "dropped or extra token assignments are not silently accepted."
        )


def _build_routing_counts(
    num_experts: int,
    total_tokens: int,
    top_k_experts: int,
    routing_counts: Sequence[int] | None,
    skew_factor: int | float,
) -> tuple[list[int], str]:
    total_assignments = total_tokens * top_k_experts
    if routing_counts is not None:
        if isinstance(routing_counts, (str, bytes)):
            raise ValueError("routing_counts must be a sequence of non-negative integers, not str/bytes")
        counts = list(routing_counts)
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return [int(c) for c in counts], "explicit_histogram"

    if isinstance(skew_factor, bool) or not isinstance(skew_factor, (int, float)):
        raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
    sk_f = _safe_float(skew_factor, "skew_factor")
    # Normalize exact integer-valued floats (e.g. float(2**55)) BEFORE exact Fraction/pow2/Decimal branches (kills R10 P1-01!)
    if isinstance(skew_factor, float) and skew_factor.is_integer():
        skew_factor = int(skew_factor)
    if isinstance(skew_factor, int):
        if skew_factor < 1:
            raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
        d_sk_exact = decimal.Decimal(skew_factor)
        is_unit_skew = skew_factor == 1
    else:
        if sk_f < 1.0:
            raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
        d_sk_exact = decimal.Decimal(str(skew_factor))
        is_unit_skew = sk_f == 1.0

    if is_unit_skew or num_experts == 1 or top_k_experts == num_experts:
        base, rem = divmod(total_assignments, num_experts)
        counts = [base + (1 if i < rem else 0) for i in range(num_experts)]
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, "uniform"

    if total_assignments == 1:
        # Strict monotone Zipf weights (`skew_factor > 1`): expert 0 uniquely receives the single assignment (kills R11 P2-03!).
        counts = [1] + [0] * (num_experts - 1)
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"

    # Exact rational fast-path for 2-expert Zipf OR bounded-memory power-of-2 integer skew_factor (`num_experts * alpha_int <= 4096`;
    # prevents multi-GiB Fraction LCM blowup while keeping exact Decimal(alpha_int) for larger (E, alpha); kills R9 P1-01 & R11 P2-03!)
    is_pow2_int_skew = (
        isinstance(skew_factor, int)
        and skew_factor >= 2
        and (skew_factor & (skew_factor - 1)) == 0
    )
    pow2_alpha_int = (int(skew_factor).bit_length() - 1) if is_pow2_int_skew else None
    if (
        pow2_alpha_int is not None
        and total_assignments <= total_tokens
        and pow2_alpha_int > (2 * max(1, num_experts - 1) * total_assignments).bit_length()
    ):
        # Exact dominance proof: sum_{i>=1} (i+1)^(-alpha) <= (E-1)*2^(-alpha) < 1/(2*R), so t_0 > R - 0.5 and t_i < 0.5 for all i>=1!
        counts = [total_assignments] + [0] * (num_experts - 1)
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"
    use_exact_frac_zipf = (num_experts == 2) or (
        pow2_alpha_int is not None and (num_experts * pow2_alpha_int) <= 4096
    )
    if use_exact_frac_zipf:
        from fractions import Fraction

        if num_experts == 2:
            sk_frac = Fraction(skew_factor) if isinstance(skew_factor, int) else Fraction(str(skew_factor))
            exact_weights = [sk_frac, Fraction(1)]
        else:
            assert pow2_alpha_int is not None
            exact_weights = [Fraction(1, (i + 1) ** pow2_alpha_int) for i in range(num_experts)]

        counts = [0] * num_experts
        capped = [False] * num_experts
        remaining = total_assignments
        while remaining > 0:
            open_idxs = [i for i in range(num_experts) if not capped[i]]
            if not open_idxs:
                break
            w_sum = sum((exact_weights[i] for i in open_idxs), Fraction(0))
            targets = [(i, Fraction(remaining) * exact_weights[i] / w_sum) for i in open_idxs]
            newly_capped = [i for i, t_fr in targets if t_fr >= total_tokens]
            if newly_capped:
                for i in newly_capped:
                    counts[i] = total_tokens
                    capped[i] = True
                    remaining -= total_tokens
                continue
            rem_list: list[tuple[Fraction, int]] = []
            used = 0
            for i, t_fr in targets:
                fl = min(total_tokens, int(t_fr // 1))
                counts[i] = fl
                used += fl
                rem_list.append((t_fr - fl, i))
            rem_int = remaining - used
            # Exact rational Hamilton largest-remainder with smaller expert index winning exact ties
            rem_list.sort(key=lambda x: (-x[0], x[1]))
            for _rf, i in rem_list:
                if rem_int <= 0:
                    break
                if counts[i] < total_tokens:
                    counts[i] += 1
                    rem_int -= 1
            remaining = rem_int
            break
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"

    # Capped Zipf water-filling with ISOLATED Decimal Context & adaptive precision doubling (immune to caller traps/rounding and coarse quantization! Kills R9 P1-01 & P2-01)
    int_digits = len(str(max(1, total_assignments)))
    sk_digits = len(str(abs(int(skew_factor)))) if isinstance(skew_factor, int) else 20
    base_prec = max(120, int_digits + 80, sk_digits + 80)

    counts = [0] * num_experts
    for prec_step in range(5):
        prec_digits = base_prec * (1 << prec_step)
        err_margin_exp = max(40, prec_digits - int_digits - 30)
        iso_ctx = decimal.Context(
            prec=prec_digits,
            rounding=decimal.ROUND_HALF_EVEN,
            Emin=-999999,
            Emax=999999,
            traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
        )
        with decimal.localcontext(iso_ctx):
            err_eps = decimal.Decimal(10) ** (-err_margin_exp)
            if pow2_alpha_int is not None:
                d_alpha = decimal.Decimal(pow2_alpha_int)
            else:
                d_sk = decimal.Decimal(skew_factor) if isinstance(skew_factor, int) else decimal.Decimal(str(skew_factor))
                d_alpha = d_sk.ln() / decimal.Decimal(2).ln()
            d_cap = decimal.Decimal(total_tokens)

            counts = [0] * num_experts
            capped = [False] * num_experts
            remaining = total_assignments
            ambiguous = False

            while remaining > 0:
                open_idxs = [i for i in range(num_experts) if not capped[i]]
                if not open_idxs:
                    break
                d_lws = [-d_alpha * decimal.Decimal(i + 1).ln() for i in open_idxs]
                d_max_lw = max(d_lws)
                d_ws = [(lw - d_max_lw).exp() for lw in d_lws]
                d_sum = sum(d_ws, decimal.Decimal(0))
                d_rem = decimal.Decimal(remaining)
                d_targets = [(i, (d_rem * dw) / d_sum) for i, dw in zip(open_idxs, d_ws)]

                # Check cap boundary ambiguity before committing
                if prec_step < 4 and any(abs(dt - d_cap) <= err_eps for _, dt in d_targets):
                    ambiguous = True
                    break
                newly_capped = [i for i, dt in d_targets if dt >= d_cap - err_eps]
                if newly_capped:
                    for i in newly_capped:
                        counts[i] = total_tokens
                        capped[i] = True
                        remaining -= total_tokens
                    continue

                d_floors: dict[int, int] = {}
                d_rems: list[tuple[decimal.Decimal, int]] = []
                used = 0
                for i, dt in d_targets:
                    fl_raw = int(dt.to_integral_value(rounding=decimal.ROUND_FLOOR))
                    rem_f = dt - decimal.Decimal(fl_raw)
                    # Note: `dt > 0` mathematically, so `fl_raw == 0` can never round down to -1; only check lower floor boundary when `fl_raw >= 1`!
                    if prec_step < 4 and ((fl_raw >= 1 and rem_f <= err_eps) or (decimal.Decimal(1) - rem_f) <= err_eps) and rem_f != 0:
                        ambiguous = True
                        break
                    if decimal.Decimal(1) - rem_f <= err_eps:
                        fl_raw += 1
                        rem_f = decimal.Decimal(0)
                    fl = min(total_tokens, fl_raw)
                    d_floors[i] = fl
                    used += fl
                    d_rems.append((rem_f, i))
                if ambiguous:
                    break

                # Sort remainders directly; double precision ONLY if the actual Hamilton cutoff boundary `rem_int` is within err_eps!
                d_rems.sort(key=lambda x: (-x[0], x[1]))
                rem_int_chk = remaining - used
                if prec_step < 4 and 0 < rem_int_chk < len(d_rems):
                    gap = abs(d_rems[rem_int_chk - 1][0] - d_rems[rem_int_chk][0])
                    if 0 < gap <= err_eps:
                        ambiguous = True
                        break

                for i, fl in d_floors.items():
                    counts[i] = fl
                rem_int = remaining - used
                # On final precision pass, group exact ties within err_eps by smaller expert index
                if prec_step == 4:
                    d_rems_final = [((rf / err_eps).to_integral_value(rounding=decimal.ROUND_HALF_EVEN), i) for rf, i in d_rems]
                    d_rems_final.sort(key=lambda x: (-x[0], x[1]))
                    ordered_idxs = [i for _, i in d_rems_final]
                else:
                    ordered_idxs = [i for _, i in d_rems]
                for i in ordered_idxs:
                    if rem_int <= 0:
                        break
                    if counts[i] < total_tokens:
                        counts[i] += 1
                        rem_int -= 1
                remaining = rem_int
                break
            if not ambiguous:
                break

    _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
    return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"


def solve_moe_grouped_gemm_schedule(
    *,
    num_experts: int,
    total_tokens: int,
    top_k_experts: int,
    hidden_dim: int,
    ffn_dim: int,
    routing_counts: Sequence[int] | None = None,
    skew_factor: float = 1.0,
    gated_mlp: bool = True,
    dtype: Any = "bf16",
    weight_dtype: Any | None = None,
    device: GPU | str | None = None,
    top_k: int = 3,
    max_regs_per_thread: int = 255,
    target_name: str = "moe_grouped_gemm",
) -> dict[str, Any]:
    """Compare persistent grouped GEMM, padded batched GEMM, and per-expert loop under unified per-stage timing."""
    e_num = _require_pos_int(num_experts, "num_experts")
    t_tok = _require_pos_int(total_tokens, "total_tokens")
    tk_e = _require_pos_int(top_k_experts, "top_k_experts")
    if tk_e > e_num:
        raise ValueError(f"top_k_experts ({tk_e}) cannot exceed num_experts ({e_num})")
    h_dim = _require_pos_int(hidden_dim, "hidden_dim")
    f_dim = _require_pos_int(ffn_dim, "ffn_dim")
    gated_b = _require_bool(gated_mlp, "gated_mlp")
    top_k_i = _require_pos_int(top_k, "top_k")
    max_regs_i = _require_pos_int(max_regs_per_thread, "max_regs_per_thread")
    tgt_str = _require_str(target_name, "target_name")
    if isinstance(skew_factor, bool) or not isinstance(skew_factor, (int, float)):
        raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
    sk_f_check = _safe_float(skew_factor, "skew_factor")
    if (isinstance(skew_factor, int) and skew_factor < 1) or (not isinstance(skew_factor, int) and sk_f_check < 1.0):
        raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")

    dev = _resolve_gpu(device)
    cap = get_arch_capability(dev)
    dk = _dtype_key(dtype)
    w_dk = _dtype_key(weight_dtype) if weight_dtype is not None else dk
    b_act = _safe_float(dtype_bytes(dk), "b_act")
    b_w = _safe_float(dtype_bytes(w_dk), "b_w")
    n_sm, f_tc, _f_fp32, _f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    counts, routing_source = _build_routing_counts(e_num, t_tok, tk_e, routing_counts, skew_factor)
    active_counts = [c for c in counts if c > 0]
    e_active = len(active_counts)
    n_assign = sum(active_counts)
    if n_assign == 0:
        raise ValueError("Total routed tokens across experts must be > 0")

    max_m = max(active_counts)
    min_m = min(active_counts)
    mean_m = _safe_float(n_assign, "n_assign") / _safe_float(e_active, "e_active")
    sorted_ac = sorted(active_counts)
    mid = e_active // 2
    median_m = (
        _safe_float(sorted_ac[mid], "median_m")
        if (e_active % 2 == 1)
        else _safe_float(0.5 * _safe_float(sorted_ac[mid - 1] + sorted_ac[mid], "median_m_sum"), "median_m")
    )
    imbalance_ratio = _safe_float(max_m, "max_m") / max(mean_m, 1e-12)

    # Explicit SwiGLU fused-epilogue contract:
    # Stage 1 (up+gate with fused SiLU*gate epilogue): assumes paired/interleaved [up_i, gate_i] weight columns so
    # each CTA N-tile computes matched up/gate halves without writing 2*F to HBM (activation ALU folded into epilogue).
    # Stage 2 (down): reads inter [N, F] + W_down [E, F, H], writes Y [N, H].
    n_up = (2 * f_dim) if gated_b else f_dim
    n_down = h_dim
    w_up_useful = _safe_float(2 * n_assign * h_dim * n_up, "w_up_useful")
    w_dn_useful = _safe_float(2 * n_assign * f_dim * n_down, "w_dn_useful")
    w_useful_flops = _safe_float(w_up_useful + w_dn_useful, "w_useful_flops")

    w_up_bytes_per_exp = _safe_float(h_dim * n_up, "w_up_elems") * b_w
    w_dn_bytes_per_exp = _safe_float(f_dim * n_down, "w_dn_elems") * b_w
    weight_bytes_active = _safe_float(float(e_active) * (w_up_bytes_per_exp + w_dn_bytes_per_exp), "weight_bytes_active")
    act_up_bytes = _safe_float(n_assign * (h_dim + f_dim), "act_up_elems") * b_act
    act_dn_bytes = _safe_float(n_assign * (f_dim + h_dim), "act_dn_elems") * b_act
    q_comp_bytes = _safe_float(weight_bytes_active + act_up_bytes + act_dn_bytes, "q_comp_bytes")

    bm_opts = [16, 32, 64, 128]
    bn_opts = [64, 128, 256]
    bk_opts = [32, 64]
    warp_opts = [4, 8]
    stage_opts = [2, 3, 4] if (cap.has_cp_async or cap.has_tma) else [1, 2]

    feasible: list[dict[str, Any]] = []
    rej_hist: dict[str, int] = {}
    attempted = 0

    for bm in bm_opts:
        quantized_tokens = sum(_ceil_div(c, bm) * bm for c in active_counts)
        tile_m_waste_pct = 100.0 * _safe_int_ratio(quantized_tokens - n_assign, max(quantized_tokens, 1), "tile_m_waste_ratio")
        padded_per_exp = _ceil_div(max_m, bm) * bm
        padded_tokens = e_active * padded_per_exp
        padded_waste_pct = 100.0 * _safe_int_ratio(padded_tokens - n_assign, max(padded_tokens, 1), "padded_waste_ratio")
        padded_act_scale = _safe_int_ratio(padded_tokens, n_assign, "padded_act_scale")

        for bn in bn_opts:
            tiles_n_up = _ceil_div(n_up, bn)
            tiles_n_dn = _ceil_div(n_down, bn)
            n_up_q = tiles_n_up * bn
            n_dn_q = tiles_n_dn * bn
            for bk in bk_opts:
                k_up_q = _ceil_div(h_dim, bk) * bk
                k_dn_q = _ceil_div(f_dim, bk) * bk
                for nw in warp_opts:
                    threads = nw * cap.warp_size
                    if threads > cap.max_threads_per_cta:
                        continue
                    est_regs = min(512, _ceil_div(bm * bn, threads) + 44)
                    if est_regs > min(max_regs_i, cap.max_regs_per_thread_hw):
                        rej_hist["register_cap_exceeded"] = rej_hist.get("register_cap_exceeded", 0) + 3 * len(stage_opts)
                        attempted += 3 * len(stage_opts)
                        continue
                    for ns in stage_opts:
                        smem_bytes = int(math.ceil(ns * (bm * bk * b_act + bk * bn * b_w)))
                        smem_kb = smem_bytes / 1024.0
                        if smem_kb > cap.max_smem_per_cta_kb:
                            rej_hist["smem_cap_exceeded"] = rej_hist.get("smem_cap_exceeded", 0) + 3
                            attempted += 3
                            continue
                        occ = compute_sm_occupancy(
                            regs_per_thread=est_regs,
                            threads_per_cta=threads,
                            smem_bytes_per_cta=smem_bytes,
                            device=dev,
                        )
                        if not _occ_feasible(occ):
                            rej_hist["occupancy_infeasible"] = rej_hist.get("occupancy_infeasible", 0) + 3
                            attempted += 3
                            continue
                        active_ctas_sm, occ_pct_val, _occ_lim = _occ_extract(occ)

                        # Unified per-stage helper: Stage 1 (up+gate) + Stage 2 (down) summed sequentially!
                        # Uses exact integer wave-slot FLOPs `(waves * n_sm) * (2 * bm * bn * k_q)` so grouped vs
                        # loop comparisons are immune to float division rounding inversions!
                        tile_flops_up = 2 * bm * bn * k_up_q
                        tile_flops_dn = 2 * bm * bn * k_dn_q

                        def _eval_two_stage_grouped(m_tot_q: int, tiles_up: int, tiles_dn: int, act_scale: float) -> tuple[float, float, str]:
                            waves_u, eff_u = _sm_load_balance_eff(tiles_up, n_sm)
                            waves_d, eff_d = _sm_load_balance_eff(tiles_dn, n_sm)
                            w_u_eff = _safe_float(waves_u * n_sm * tile_flops_up, "w_u_eff")
                            w_d_eff = _safe_float(waves_d * n_sm * tile_flops_dn, "w_d_eff")
                            w_u = _safe_float(tiles_up * tile_flops_up, "w_u")
                            w_d = _safe_float(tiles_dn * tile_flops_dn, "w_d")
                            c_u = w_u_eff / f_tc
                            c_d = w_d_eff / f_tc
                            q_u = float(e_active) * w_up_bytes_per_exp + act_up_bytes * act_scale
                            q_d = float(e_active) * w_dn_bytes_per_exp + act_dn_bytes * act_scale
                            m_u = q_u / bw
                            m_d = q_d / bw
                            t_u = max(c_u, m_u, tau_g_s)
                            t_d = max(c_d, m_d, tau_g_s)
                            bind = _dominant_stage_binding(
                                [
                                    {"weight_and_act_hbm_bandwidth": m_u, "tensor_core_compute": c_u, "launch_overhead": tau_g_s},
                                    {"weight_and_act_hbm_bandwidth": m_d, "tensor_core_compute": c_d, "launch_overhead": tau_g_s},
                                ]
                            )
                            w_eff = (w_u + w_d) / max(w_u_eff + w_d_eff, 1e-12)
                            return t_u + t_d, w_eff, bind

                        # Strategy 1: persistent_grouped_gemm (exact M-quantized per expert, 2 kernel launches)
                        tiles_grp_up = sum(_ceil_div(c, bm) * tiles_n_up for c in active_counts)
                        tiles_grp_dn = sum(_ceil_div(c, bm) * tiles_n_dn for c in active_counts)
                        t_grp_s, eff_grp, bind_grp = _eval_two_stage_grouped(quantized_tokens, tiles_grp_up, tiles_grp_dn, 1.0)

                        # Strategy 2: padded_batched_gemm (pad all experts to max_m)
                        tiles_pad_up = e_active * _ceil_div(max_m, bm) * tiles_n_up
                        tiles_pad_dn = e_active * _ceil_div(max_m, bm) * tiles_n_dn
                        t_pad_s, eff_pad, bind_pad = _eval_two_stage_grouped(
                            padded_tokens, tiles_pad_up, tiles_pad_dn, padded_act_scale
                        )

                        # Strategy 3: per_expert_loop (unified per-stage sum over every active expert -> exact degeneracy when E_active==1!)
                        loop_stage_durations: list[float] = []
                        loop_w_den = 0.0
                        loop_time_den = 0.0
                        loop_stage_terms: list[dict[str, float]] = []
                        for m_e in active_counts:
                            tm = _ceil_div(m_e, bm)
                            c_up_t = tm * tiles_n_up
                            c_dn_t = tm * tiles_n_dn
                            w_eu, _eu = _sm_load_balance_eff(c_up_t, n_sm)
                            w_ed, _ed = _sm_load_balance_eff(c_dn_t, n_sm)
                            wu_eff = _safe_float(w_eu * n_sm * tile_flops_up, "wu_eff_loop")
                            wd_eff = _safe_float(w_ed * n_sm * tile_flops_dn, "wd_eff_loop")
                            wu = _safe_float(c_up_t * tile_flops_up, "wu_loop")
                            wd = _safe_float(c_dn_t * tile_flops_dn, "wd_loop")
                            cu = wu_eff / f_tc
                            cd = wd_eff / f_tc
                            qu = w_up_bytes_per_exp + _safe_float(m_e * (h_dim + f_dim), "qu_act") * b_act
                            qd = w_dn_bytes_per_exp + _safe_float(m_e * (f_dim + h_dim), "qd_act") * b_act
                            mu = qu / bw
                            md = qd / bw
                            loop_stage_durations.append(max(cu, mu, tau_g_s))
                            loop_stage_durations.append(max(cd, md, tau_g_s))
                            loop_stage_terms.append({"weight_and_act_hbm_bandwidth": mu, "tensor_core_compute": cu, "launch_overhead": tau_g_s})
                            loop_stage_terms.append({"weight_and_act_hbm_bandwidth": md, "tensor_core_compute": cd, "launch_overhead": tau_g_s})
                            loop_w_den += wu + wd
                            loop_time_den += wu_eff + wd_eff
                        t_loop_s = _safe_fsum(loop_stage_durations, "t_loop_s")
                        eff_loop = loop_w_den / max(loop_time_den, 1e-12)
                        n_loop_launches = e_active * 2
                        bind_loop = _dominant_stage_binding(loop_stage_terms)

                        # Enforce proved model dominance (`grouped <= padded` and `grouped <= loop` for identical tile)
                        # against binary64 1-ULP division/fsum order inversions (kills R8 P1-01!)
                        dom_tol_pad = max(1e-18, 1e-12 * max(t_grp_s, t_pad_s))
                        if t_pad_s < t_grp_s:
                            if (t_grp_s - t_pad_s) <= dom_tol_pad:
                                t_pad_s = t_grp_s
                            else:
                                raise AssertionError(
                                    f"MoE dominance violation for ({bm},{bn},{bk}): padded {t_pad_s} < grouped {t_grp_s}"
                                )
                        dom_tol_loop = max(1e-18, 1e-12 * max(t_grp_s, t_loop_s))
                        if t_loop_s < t_grp_s:
                            if (t_grp_s - t_loop_s) <= dom_tol_loop:
                                t_loop_s = t_grp_s
                            else:
                                raise AssertionError(
                                    f"MoE dominance violation for ({bm},{bn},{bk}): loop {t_loop_s} < grouped {t_grp_s}"
                                )

                        for strat_name, t_s, pad_waste, n_launches, tot_tiles, w_eff, bind in (
                            ("persistent_grouped_gemm", t_grp_s, tile_m_waste_pct, 2, tiles_grp_up + tiles_grp_dn, eff_grp, bind_grp),
                            ("padded_batched_gemm", t_pad_s, padded_waste_pct, 2, tiles_pad_up + tiles_pad_dn, eff_pad, bind_pad),
                            ("per_expert_loop", t_loop_s, tile_m_waste_pct, n_loop_launches, tiles_grp_up + tiles_grp_dn, eff_loop, bind_loop),
                        ):
                            attempted += 1
                            feasible.append(
                                {
                                    "schedule_kind": strat_name,
                                    "BLOCK_M": bm,
                                    "BLOCK_N": bn,
                                    "BLOCK_K": bk,
                                    "num_warps": nw,
                                    "num_stages": ns,
                                    "kernel_launches": n_launches,
                                    "total_tiles": tot_tiles,
                                    "wave_efficiency": round(w_eff, 4),
                                    "padding_waste_pct": round(pad_waste, 2),
                                    "staged_smem_kb": round(smem_kb, 2),
                                    "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
                                    "est_regs_per_thread": est_regs,
                                    "occupancy_pct": round(occ_pct_val, 2) if occ_pct_val is not None else None,
                                    "active_ctas_per_sm": active_ctas_sm,
                                    "requires_paired_up_gate_layout": bool(gated_b and bn < n_up),
                                    "contiguous_up_gate_layout_compatible": bool((not gated_b) or bn >= n_up),
                                    "est_effective_us": round(t_s * 1e6, 3),
                                    "binding": bind,
                                    "_raw_est_s": t_s,
                                    "_raw_waste": pad_waste,
                                }
                            )

    _moe_strat_rank = {"persistent_grouped_gemm": 0, "padded_batched_gemm": 1, "per_expert_loop": 2}
    feasible.sort(
        key=lambda c: (
            c["_raw_est_s"],
            c["_raw_waste"],
            _moe_strat_rank.get(c["schedule_kind"], 99),
            c["kernel_launches"],
        )
    )
    top_candidates: list[dict[str, Any]] = []
    seen_sig: set[tuple[Any, ...]] = set()
    for c in feasible:
        sig = (c["schedule_kind"], c["BLOCK_M"], c["BLOCK_N"])
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        top_candidates.append(c)
        if len(top_candidates) >= top_k_i:
            break

    strategy_comparison: dict[str, dict[str, Any] | None] = {}
    for strat in ("persistent_grouped_gemm", "padded_batched_gemm", "per_expert_loop"):
        b_st = next((c for c in feasible if c["schedule_kind"] == strat), None)
        strategy_comparison[strat] = _strip_private(b_st) if b_st else None

    best = top_candidates[0] if top_candidates else None
    t_lb_us = max(w_useful_flops / f_tc, q_comp_bytes / bw, 2.0 * tau_g_s) * 1e6

    # Remainder-preserving uniform baseline across the same `e_active` and `n_assign`!
    u_base, u_rem = divmod(n_assign, e_active)
    uniform_counts = [u_base + (1 if i < u_rem else 0) for i in range(e_active)]
    if best:
        u_q = sum(_ceil_div(c, best["BLOCK_M"]) * best["BLOCK_M"] for c in uniform_counts)
        uniform_waste_bm: float | None = 100.0 * _safe_int_ratio(u_q - n_assign, max(u_q, 1), "uniform_waste_bm")
    else:
        uniform_waste_bm = None

    mma_isa, _, _, _ = cap.mma_atom(dk)
    mixed_note = f" (mixed {dk}/{w_dk} requires on-the-fly weight dequant)" if dk != w_dk else ""
    isa_note = (
        f"Use {mma_isa} with TMA grouped tensor-map descriptors{mixed_note}"
        if cap.has_tma
        else f"Use {mma_isa} with device-side pointer/stride descriptor array (no TMA on {cap.arch}){mixed_note}"
    )

    report = {
        "target": tgt_str,
        "op_family": "moe_grouped_gemm",
        "device": dev.name,
        "arch": cap.arch,
        "problem": {
            "num_experts": e_num,
            "active_experts": e_active,
            "total_tokens": t_tok,
            "top_k_experts": tk_e,
            "requested_assignments": t_tok * tk_e,
            "total_routed_assignments": n_assign,
            "hidden_dim": h_dim,
            "ffn_dim": f_dim,
            "gated_mlp": gated_b,
            "swiglu_activation_contract": (
                "fused_epilogue_paired_up_gate_layout(excludes_silu_alu,N*(2H+2F)_HBM;requires_paired_layout_when_BLOCK_N<2*F)"
                if gated_b
                else "two_proj_N*(2H+2F)_HBM"
            ),
            "strategy_dominance_caveat": (
                "Idealized resource lower bound without descriptor-setup or dynamic-scheduler overhead: "
                "for identical (BM, BN, BK), persistent_grouped_gemm <= padded_batched_gemm and <= per_expert_loop; "
                "at low skew, real padded batched GEMM can win if descriptor/dispatch overhead dominates."
            ),
            "dtype": dk,
            "weight_dtype": w_dk,
            "routing_source": routing_source,
            "skew_factor": skew_factor if routing_counts is None else None,
        },
        "routing_stats": {
            "min_tokens_per_active_expert": min_m,
            "median_tokens_per_active_expert": round(median_m, 2),
            "mean_tokens_per_active_expert": round(mean_m, 2),
            "max_tokens_per_active_expert": max_m,
            "imbalance_max_over_mean_x": round(imbalance_ratio, 3),
            "uniform_bm_tile_waste_pct": round(uniform_waste_bm, 2) if uniform_waste_bm is not None else None,
        },
        "work_summary": {
            "W_useful_GFLOP": round(w_useful_flops / 1e9, 4),
            "active_weights_MB": round(weight_bytes_active / 1e6, 3),
            "Q_compulsory_MB": round(q_comp_bytes / 1e6, 3),
            "weights_fit_l2": bool(weight_bytes_active <= 0.7 * l2_b),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "pipeline_isa_note": isa_note,
        "n_candidates_evaluated": attempted,
        "n_feasible": len(feasible),
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "strategy_comparison": strategy_comparison,
        "evidence": {
            "routing_histogram_flops_weight_bytes_padding_waste": "DERIVED",
            "cta_counts_smem": "DERIVED",
            "register_pressure_occupancy_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)


# ---------------------------------------------------------------------------
# 3. Row-Wise Fused Reduction Solver (Dependency-Sound Split-Row & Exact Limits)
# ---------------------------------------------------------------------------

VALID_REDUCTION_OPS = ("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope")


def _persistent_reg_elems_per_thread(h_chunk: int, threads: int, vec_elems: int) -> tuple[int, int]:
    """Compute exact vectorized resident elements/thread and effective vector width for `persistent_register`."""
    raw_per_thr = _ceil_div(h_chunk, threads)
    # Only promote contiguous vector load width `v` when `raw_per_thr` is a multiple of `v` and `h_chunk % v == 0`,
    # guaranteeing exact register residency without inflating registers above capacity_limits!
    eff_vec = 1
    v = vec_elems
    while v > 1:
        if (raw_per_thr % v == 0) and (h_chunk % v == 0):
            eff_vec = v
            break
        v //= 2
    elems_per_thr = _ceil_div(h_chunk, threads * eff_vec) * eff_vec
    return elems_per_thr, eff_vec


def _vec_width_candidates(max_vec_elems: int) -> list[int]:
    """Return legal descending vector-element widths from `max_vec_elems` down to scalar 1."""
    out: list[int] = []
    if max_vec_elems > 1:
        out.append(max_vec_elems)
    v = 16
    while v >= 1:
        if v <= max_vec_elems and v not in out:
            out.append(v)
        v //= 2
    if 1 not in out:
        out.append(1)
    return out


def _compute_occupancy_verified_capacity_limits(
    dev: GPU,
    cap: Any,
    thread_opts: list[int],
    max_regs_eff: int,
    b_elem: float,
    vec_elems: int,
) -> tuple[int, int]:
    """Compute exact occupancy-verified binary-searched max `hidden_dim` for persistent_register and persistent_smem."""
    max_h_reg = 0
    max_h_smem = 0
    vec_cands = _vec_width_candidates(vec_elems)
    for threads in thread_opts:
        num_warps = threads // cap.warp_size
        warp_red_smem = num_warps * 8
        # Persistent register: binary search max `elems_per_thread >= 1` where regs <= max_regs_eff AND feasible
        lo, hi = 0, max(0, max_regs_eff - 28)
        best_e = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            est_r = mid + 28
            if est_r <= max_regs_eff:
                occ = compute_sm_occupancy(
                    regs_per_thread=est_r,
                    threads_per_cta=threads,
                    smem_bytes_per_cta=warp_red_smem,
                    device=dev,
                )
                if _occ_feasible(occ):
                    best_e = mid
                    lo = mid + 1
                    continue
            hi = mid - 1
        max_h_reg = max(max_h_reg, best_e * threads)

        # Persistent SMEM: search across ALL legal vector widths (descending down to scalar 1) so tight
        # register caps can legally narrow vector width instead of falsely reporting 0 capacity!
        avail_bytes = int(math.floor(cap.max_smem_per_cta_kb * 1024.0)) - warp_red_smem
        if avail_bytes > 0:
            hi_cap_h = int(avail_bytes // b_elem)
            for v_cand in vec_cands:
                smem_regs = 36 + min(8, v_cand)
                if smem_regs > max_regs_eff:
                    continue
                lo_h = 0
                hi_h = hi_cap_h
                best_h_s = 0
                while lo_h <= hi_h:
                    mid_h = (lo_h + hi_h) // 2
                    req_smem = int(math.ceil(mid_h * b_elem)) + warp_red_smem
                    occ_s = compute_sm_occupancy(
                        regs_per_thread=smem_regs,
                        threads_per_cta=threads,
                        smem_bytes_per_cta=req_smem,
                        device=dev,
                    )
                    if _occ_feasible(occ_s):
                        best_h_s = mid_h
                        lo_h = mid_h + 1
                    else:
                        hi_h = mid_h - 1
                max_h_smem = max(max_h_smem, best_h_s)
    return max_h_reg, max_h_smem


def solve_fused_reduction_schedule(
    *,
    num_rows: int,
    hidden_dim: int,
    op_kind: str = "rmsnorm",
    dtype: Any = "bf16",
    device: GPU | str | None = None,
    top_k: int = 3,
    max_regs_per_thread: int = 255,
    target_name: str | None = None,
) -> dict[str, Any]:
    """Solve persistent-register vs persistent-SMEM vs looped vs split-row schedules with sound data dependencies."""
    n_rows = _require_pos_int(num_rows, "num_rows")
    h_dim = _require_pos_int(hidden_dim, "hidden_dim")
    if not isinstance(op_kind, str):
        raise ValueError(f"op_kind must be a string in {VALID_REDUCTION_OPS}, got {op_kind!r}")
    kind = op_kind.strip().lower()
    if kind not in VALID_REDUCTION_OPS:
        raise ValueError(f"op_kind must be one of {VALID_REDUCTION_OPS}, got {op_kind!r}")
    if kind == "rmsnorm_residual_rope" and (h_dim % 2 != 0):
        raise ValueError(
            f"rmsnorm_residual_rope requires an even hidden_dim for adjacent RoPE rotation pairs (2i, 2i+1), got {h_dim}"
        )
    top_k_i = _require_pos_int(top_k, "top_k")
    max_regs_i = _require_pos_int(max_regs_per_thread, "max_regs_per_thread")
    tgt_str = _require_str(target_name, "target_name") if target_name is not None else f"{kind}({n_rows}x{h_dim})"

    dev = _resolve_gpu(device)
    cap = get_arch_capability(dev)
    dk = _dtype_key(dtype)
    b_elem = _safe_float(dtype_bytes(dk), "b_elem")
    if b_elem < 1.0:
        raise ValueError(f"Sub-byte packed reduction dtype ({dk}) is not supported directly.")
    b_elem_i = int(round(b_elem))
    n_sm, _f_tc, f_fp32, f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    vec_info = max_legal_vector_width(
        shape=(n_rows, h_dim),
        strides=(h_dim, 1),
        elem_bytes=b_elem_i,
    )
    base_vec_bytes = int(vec_info.get("max_vec_bytes") or b_elem_i)
    base_vec_elems = max(1, base_vec_bytes // b_elem_i)

    # Exact per-op HBM traffic, ALU, SFU, and unfused baseline savings
    is_scalar_out = kind == "cross_entropy"
    if kind == "rmsnorm":
        row_read_1pass = _safe_float(h_dim, "h_dim") * b_elem
        row_write = _safe_float(h_dim, "h_dim") * b_elem
        shared_param_bytes = _safe_float(h_dim, "h_dim") * b_elem
        re_read_bytes = _safe_float(h_dim, "h_dim") * b_elem
        alu_per_elem = 5.0
        sfu_1pass_per_row = 1.0
        sfu_2pass_per_row = 1.0
        unfused_saved_bytes = 0.0
    elif kind == "layernorm":
        row_read_1pass = _safe_float(h_dim, "h_dim") * b_elem
        row_write = _safe_float(h_dim, "h_dim") * b_elem
        shared_param_bytes = 2.0 * _safe_float(h_dim, "h_dim") * b_elem
        re_read_bytes = _safe_float(h_dim, "h_dim") * b_elem
        alu_per_elem = 7.0
        sfu_1pass_per_row = 1.0
        sfu_2pass_per_row = 1.0
        unfused_saved_bytes = 0.0
    elif kind == "rmsnorm_residual_rope":
        # 1-pass fused: read X + residual (2RH), write updated_residual U + normed_rope_out Y (2RH) = 4RH.
        # Unfused (residual_add 3RH + rmsnorm 2RH + rope 2RH) = 7RH -> exact savings = 3RH!
        # Split-row Option A (sound data dependency):
        #   Stage 1: read X + residual (2RH), write U = X + residual (RH) + partial stats
        #   Stage 2: read U (RH) + partial stats + gamma/cos/sin, write Y (RH)
        row_read_1pass = 2.0 * _safe_float(h_dim, "h_dim") * b_elem
        row_write = 2.0 * _safe_float(h_dim, "h_dim") * b_elem
        shared_param_bytes = 3.0 * _safe_float(h_dim, "h_dim") * b_elem
        re_read_bytes = _safe_float(h_dim, "h_dim") * b_elem
        alu_per_elem = 10.0
        sfu_1pass_per_row = 1.0
        sfu_2pass_per_row = 1.0
        unfused_saved_bytes = 3.0 * _safe_float(n_rows * h_dim, "rope_elems") * b_elem
    elif kind == "softmax":
        # Persistent-reg / persistent-SMEM: caches row &/or exp(x-m) in on-chip storage -> 1 exp pass (H SFU/row).
        # Looped 2-pass & Split-row 2-kernel: CANNOT hold H exps across passes -> Pass 1 computes sum_exp (H SFU/row)
        # AND Pass 2 recomputes exp(x-m) to write output probabilities (H SFU/row) -> 2*H SFU/row!
        row_read_1pass = _safe_float(h_dim, "h_dim") * b_elem
        row_write = _safe_float(h_dim, "h_dim") * b_elem
        shared_param_bytes = 0.0
        re_read_bytes = _safe_float(h_dim, "h_dim") * b_elem
        alu_per_elem = 4.0
        sfu_1pass_per_row = _safe_float(h_dim, "h_dim")
        sfu_2pass_per_row = 2.0 * _safe_float(h_dim, "h_dim")
        unfused_saved_bytes = 0.0
    else:  # cross_entropy (online-softmax 1-pass streaming!)
        row_read_1pass = _safe_float(h_dim, "h_dim") * b_elem + 8.0
        row_write = 4.0
        shared_param_bytes = 0.0
        re_read_bytes = _safe_float(h_dim, "h_dim") * b_elem
        alu_per_elem = 5.0
        sfu_1pass_per_row = _safe_float(h_dim, "h_dim") + 1.0
        sfu_2pass_per_row = sfu_1pass_per_row
        unfused_saved_bytes = _safe_float(n_rows * h_dim, "ce_elems") * b_elem

    q_1pass_total = _safe_float(n_rows, "n_rows") * (row_read_1pass + row_write) + shared_param_bytes
    w_alu_total = _safe_float(n_rows * h_dim, "tot_elems") * alu_per_elem
    w_sfu_1pass_total = _safe_float(n_rows, "n_rows") * sfu_1pass_per_row
    w_sfu_2pass_total = _safe_float(n_rows, "n_rows") * sfu_2pass_per_row

    max_regs_eff = min(max_regs_i, cap.max_regs_per_thread_hw)
    thread_opts = [t for t in (64, 128, 256, 512, 1024) if t <= cap.max_threads_per_cta and t % cap.warp_size == 0]
    max_h_persistent_regs, max_h_persistent_smem = _compute_occupancy_verified_capacity_limits(
        dev, cap, thread_opts, max_regs_eff, b_elem, base_vec_elems
    )

    split_row_opts = [1]
    if n_rows < n_sm and h_dim >= 2048:
        split_row_opts.extend([2, 4, 8])

    feasible: list[dict[str, Any]] = []
    rej_hist: dict[str, int] = {}
    attempted = 0

    for split_r in split_row_opts:
        if split_r == 1:
            h_chunk = h_dim
            vec_bytes = base_vec_bytes
            vec_elems = base_vec_elems
            regimes: tuple[str, ...] = (
                ("persistent_register", "persistent_smem", "looped_online_one_pass")
                if is_scalar_out
                else ("persistent_register", "persistent_smem", "looped_two_pass")
            )
        else:
            raw_chunk = _ceil_div(h_dim, split_r)
            # Adjacent RoPE rotation pairs (2i, 2i+1) MUST stay within a single shard -> align to lcm(vec, 2)!
            chunk_align = math.lcm(base_vec_elems, 2) if kind == "rmsnorm_residual_rope" else base_vec_elems
            if chunk_align > 1 and (raw_chunk % chunk_align != 0):
                aligned_chunk = _ceil_div(raw_chunk, chunk_align) * chunk_align
                if aligned_chunk < h_dim:
                    h_chunk = aligned_chunk
                elif kind == "rmsnorm_residual_rope":
                    even_chunk = _ceil_div(raw_chunk, 2) * 2
                    if even_chunk >= h_dim:
                        continue
                    h_chunk = even_chunk
                else:
                    h_chunk = raw_chunk
            else:
                h_chunk = raw_chunk
            c_vec = max_legal_vector_width(shape=(split_r, h_chunk), strides=(h_chunk, 1), elem_bytes=b_elem_i)
            vec_bytes = min(base_vec_bytes, int(c_vec.get("max_vec_bytes") or b_elem_i))
            vec_elems = max(1, vec_bytes // b_elem_i)
            regimes = ("split_row_online_merge",) if is_scalar_out else ("split_row_two_kernel",)

        cta_count = n_rows * split_r
        for threads in thread_opts:
            num_warps = threads // cap.warp_size
            shfl_steps = int(math.ceil(math.log2(max(2, cap.warp_size))))
            warp_red_smem = num_warps * 8

            for regime in regimes:
                # Search legal descending vector widths so tight register caps can fall back from e.g. vec=8 to vec=4/2/1!
                if regime == "persistent_register":
                    vec_search = [vec_elems]
                else:
                    vec_search = _vec_width_candidates(vec_elems)

                for v_cand in vec_search:
                    attempted += 1
                    if regime == "persistent_register":
                        res_elems_per_thr, eff_vec_elems = _persistent_reg_elems_per_thread(h_chunk, threads, v_cand)
                        eff_vec_bytes = eff_vec_elems * b_elem_i
                        max_proc_elems_per_thr = res_elems_per_thr
                        est_regs = res_elems_per_thr + 28
                        smem_bytes = warp_red_smem
                        hbm_passes_read = 1.0
                    elif regime == "persistent_smem":
                        eff_vec_elems = v_cand
                        eff_vec_bytes = eff_vec_elems * b_elem_i
                        max_proc_elems_per_thr = _ceil_div(h_chunk, threads * eff_vec_elems) * eff_vec_elems
                        res_elems_per_thr = eff_vec_elems
                        est_regs = 36 + min(8, eff_vec_elems)
                        smem_bytes = int(math.ceil(h_chunk * b_elem)) + warp_red_smem
                        hbm_passes_read = 1.0
                    elif regime == "looped_online_one_pass":
                        eff_vec_elems = v_cand
                        eff_vec_bytes = eff_vec_elems * b_elem_i
                        max_proc_elems_per_thr = _ceil_div(h_chunk, threads * eff_vec_elems) * eff_vec_elems
                        res_elems_per_thr = eff_vec_elems
                        est_regs = 36 + eff_vec_elems * 2
                        smem_bytes = warp_red_smem
                        hbm_passes_read = 1.0
                    elif regime == "looped_two_pass":
                        eff_vec_elems = v_cand
                        eff_vec_bytes = eff_vec_elems * b_elem_i
                        max_proc_elems_per_thr = _ceil_div(h_chunk, threads * eff_vec_elems) * eff_vec_elems
                        res_elems_per_thr = eff_vec_elems
                        est_regs = 32 + eff_vec_elems * 2
                        smem_bytes = warp_red_smem
                        hbm_passes_read = 2.0
                    elif regime == "split_row_online_merge":
                        eff_vec_elems = v_cand
                        eff_vec_bytes = eff_vec_elems * b_elem_i
                        max_proc_elems_per_thr = _ceil_div(h_chunk, threads * eff_vec_elems) * eff_vec_elems
                        res_elems_per_thr = eff_vec_elems
                        est_regs = 36 + eff_vec_elems * 2
                        smem_bytes = warp_red_smem
                        hbm_passes_read = 1.0
                    else:  # split_row_two_kernel
                        eff_vec_elems = v_cand
                        eff_vec_bytes = eff_vec_elems * b_elem_i
                        max_proc_elems_per_thr = _ceil_div(h_chunk, threads * eff_vec_elems) * eff_vec_elems
                        res_elems_per_thr = eff_vec_elems
                        est_regs = 34 + eff_vec_elems * 2
                        smem_bytes = warp_red_smem
                        hbm_passes_read = 2.0
                    elems_per_thread = max_proc_elems_per_thr

                    if est_regs > max_regs_eff:
                        rej_hist["register_cap_exceeded"] = rej_hist.get("register_cap_exceeded", 0) + 1
                        continue
                    if (smem_bytes / 1024.0) > cap.max_smem_per_cta_kb:
                        rej_hist["smem_cap_exceeded"] = rej_hist.get("smem_cap_exceeded", 0) + 1
                        continue

                    occ = compute_sm_occupancy(
                        regs_per_thread=est_regs,
                        threads_per_cta=threads,
                        smem_bytes_per_cta=smem_bytes,
                        device=dev,
                    )
                    if not _occ_feasible(occ):
                        rej_hist["occupancy_infeasible"] = rej_hist.get("occupancy_infeasible", 0) + 1
                        continue

                    active_ctas_sm, occ_pct_val, occ_lim = _occ_extract(occ)
                    waves, sm_wave_eff = _sm_load_balance_eff(cta_count, n_sm)
                    sm_fill = min(1.0, float(cta_count) / float(n_sm))
                    eff_par = max(1e-6, min(sm_wave_eff, sm_fill))
                    bw_eff = eff_par * (1.0 if eff_vec_bytes >= 8 else 0.7)

                    if split_r == 1:
                        # Intra-kernel reuse (same CTA immediately performs pass 2 over its own row)
                        res_ctas = active_ctas_sm if active_ctas_sm is not None else 1
                        intra_ws_bytes = float(min(cta_count, n_sm * max(1, res_ctas))) * float(h_chunk) * b_elem
                        second_pass_l2_hit = bool(hbm_passes_read > 1.0 and intra_ws_bytes <= 0.5 * l2_b)
                        extra_dram = (float(n_rows) * re_read_bytes * (0.25 if second_pass_l2_hit else 1.0)) if hbm_passes_read > 1.0 else 0.0
                        eff_hbm_bytes = q_1pass_total + extra_dram
                        t_mem_s = (eff_hbm_bytes / bw) / max(0.05, bw_eff)
                        t_alu_s = (w_alu_total / f_fp32) / eff_par
                        # Two-pass softmax executes 2 full passes of exp; 1-pass regimes execute 1 pass!
                        sfu_ops_regime = w_sfu_2pass_total if (regime == "looped_two_pass") else w_sfu_1pass_total
                        t_sfu_s = (sfu_ops_regime / f_sfu) / eff_par
                        t_eff_s = max(t_mem_s, t_alu_s, t_sfu_s, tau_g_s)
                        binding = _dominant_stage_binding(
                            [{"hbm_bandwidth": t_mem_s, "sfu_transcendental": t_sfu_s, "fp32_alu": t_alu_s, "launch_latency": tau_g_s}]
                        )
                    elif regime == "split_row_online_merge":
                        # Stage 1: read logits + targets in 1 pass, write partial (max, sum_exp, target_logit) [R, S, 16B]
                        second_pass_l2_hit = False
                        ws_bytes = float(n_rows * split_r * 16)
                        s1_hbm = float(n_rows) * row_read_1pass + ws_bytes
                        s1_mem_s = (s1_hbm / bw) / max(0.05, bw_eff)
                        per_sm_fp32_r = f_fp32 / float(n_sm)
                        per_sm_sfu_r = f_sfu / float(n_sm)
                        # Exact O(1) multi-wave pigeonhole work floor across long (h_chunk) and tail chunks!
                        n_full_pr = min(split_r, h_dim // h_chunk)
                        h_tail = h_dim - n_full_pr * h_chunk
                        n_tail_pr = 1 if (h_tail > 0 and n_full_pr < split_r) else 0
                        n_long_ctas = n_rows * n_full_pr
                        n_nonempty_ctas = n_rows * (n_full_pr + n_tail_pr)

                        def _split_work_floor_s1(per_elem: float, per_cta: float = 0.0) -> float:
                            fls = [0.0]
                            if n_long_ctas > 0:
                                fls.append(float(_ceil_div(n_long_ctas, n_sm)) * (float(h_chunk) * per_elem + per_cta))
                            if n_nonempty_ctas > 0 and h_tail > 0:
                                fls.append(float(_ceil_div(n_nonempty_ctas, n_sm)) * (float(h_tail) * per_elem + per_cta))
                            if per_cta > 0.0 and cta_count > 0:
                                fls.append(float(_ceil_div(cta_count, n_sm)) * per_cta)
                            return max(fls)

                        s1_alu_per_elem = w_alu_total / max(float(n_rows * h_dim), 1.0)
                        s1_crit_alu_s = _split_work_floor_s1(s1_alu_per_elem) / per_sm_fp32_r
                        s1_crit_sfu_s = _split_work_floor_s1(1.0) / per_sm_sfu_r
                        s1_alu_s = max((w_alu_total / f_fp32) / eff_par, s1_crit_alu_s)
                        s1_sfu_s = max((_safe_float(n_rows * h_dim, "s1_ce_sfu") / f_sfu) / eff_par, s1_crit_sfu_s)
                        stage1_s = max(s1_mem_s, s1_alu_s, s1_sfu_s, tau_g_s)

                        # Stage 2: n_rows CTAs merge split_r partials (ALU max/sub/mul/add + SFU rescale exp + log2), write scalar loss
                        _, s2_w_eff = _sm_load_balance_eff(n_rows, n_sm)
                        s2_par = max(1e-6, min(s2_w_eff, min(1.0, float(n_rows) / float(n_sm))))
                        s2_hbm = ws_bytes + float(n_rows) * row_write
                        s2_mem_s = (s2_hbm / bw) / max(0.05, s2_par)
                        s2_alu_s = (float(n_rows * (4 * split_r + 2)) / f_fp32) / s2_par
                        s2_sfu_s = (float(n_rows * (split_r + 1)) / f_sfu) / s2_par
                        stage2_s = max(s2_mem_s, s2_alu_s, s2_sfu_s, tau_g_s)
                        t_eff_s = stage1_s + stage2_s
                        binding = _dominant_stage_binding(
                            [
                                {"hbm_bandwidth": s1_mem_s, "sfu_transcendental": s1_sfu_s, "fp32_alu": s1_alu_s, "launch_latency": tau_g_s},
                                {"split_row_merge_hbm": s2_mem_s, "split_row_merge_alu": s2_alu_s, "split_row_merge_sfu": s2_sfu_s, "split_row_merge_launch": tau_g_s},
                            ]
                        )
                    else:
                        # Inter-kernel L2 residency requires the ENTIRE live cross-stage tensor [R, H] to stay in L2!
                        # Stage 2 execution contract: `R * S` per-shard output CTAs each independently read & merge
                        # all `S` partial stats of their row (zero cross-CTA barrier), charging duplicated partial-stat
                        # reads (`S * ws_bytes`), `R * S` rsqrt ops (or `R * S^2` softmax merge rescales + `R * H` exps)!
                        inter_kernel_live_bytes = _safe_float(n_rows * h_dim, "inter_live_elems") * b_elem
                        second_pass_l2_hit = bool(inter_kernel_live_bytes <= 0.5 * l2_b)
                        ws_bytes = float(n_rows * split_r * 16)
                        s2_ws_read_bytes = float(split_r) * ws_bytes  # each of R*S Stage-2 CTAs reads its row's S partials

                        if kind == "rmsnorm_residual_rope":
                            # Option A (sound data dependency):
                            #   Stage 1: read X + R (2RH), write updated residual U = X + R (RH) + partial stats
                            #   Stage 2: R*S CTAs each read S partials + own U shard (RH total) + gamma/cos/sin, compute rsqrt & write Y (RH)
                            u_bytes = float(n_rows) * re_read_bytes
                            s1_hbm = float(n_rows) * row_read_1pass + u_bytes + ws_bytes
                            s2_reread_eff = u_bytes * (0.25 if second_pass_l2_hit else 1.0)
                            s2_hbm = s2_ws_read_bytes + s2_reread_eff + shared_param_bytes + u_bytes
                            s1_sfu_ops = 0.0
                            s2_sfu_ops = float(n_rows * split_r)  # 1 rsqrt per Stage-2 output CTA
                        elif kind == "softmax":
                            # Stage 1: read X (RH), compute partial (max, sum_exp) with full H exp/row, write partials
                            # Stage 2: R*S CTAs each independently merge S partials (R*S^2 merge exps) + RE-READ own X shard + H exp/row -> write Y (RH)
                            s1_hbm = float(n_rows) * row_read_1pass + ws_bytes
                            s2_reread_eff = float(n_rows) * re_read_bytes * (0.25 if second_pass_l2_hit else 1.0)
                            s2_hbm = s2_ws_read_bytes + s2_reread_eff + shared_param_bytes + float(n_rows) * row_write
                            s1_sfu_ops = _safe_float(n_rows * h_dim, "s1_sm_sfu")
                            s2_sfu_ops = _safe_float(n_rows * h_dim, "s2_sm_sfu") + float(n_rows * split_r * split_r)
                        else:
                            # RMSNorm / LayerNorm:
                            #   Stage 1: read X (RH), write partial stats
                            #   Stage 2: R*S CTAs each read S partials + own X shard + gamma/beta, compute rsqrt & write Y (RH)
                            s1_hbm = float(n_rows) * row_read_1pass + ws_bytes
                            s2_reread_eff = float(n_rows) * re_read_bytes * (0.25 if second_pass_l2_hit else 1.0)
                            s2_hbm = s2_ws_read_bytes + s2_reread_eff + shared_param_bytes + float(n_rows) * row_write
                            s1_sfu_ops = 0.0
                            s2_sfu_ops = float(n_rows * split_r)  # 1 rsqrt per Stage-2 output CTA

                        per_sm_fp32_r = f_fp32 / float(n_sm)
                        per_sm_sfu_r = f_sfu / float(n_sm)
                        # Exact O(1) multi-wave pigeonhole work floor across long (h_chunk) and tail chunks!
                        n_full_pr = min(split_r, h_dim // h_chunk)
                        h_tail = h_dim - n_full_pr * h_chunk
                        n_tail_pr = 1 if (h_tail > 0 and n_full_pr < split_r) else 0
                        n_long_ctas = n_rows * n_full_pr
                        n_nonempty_ctas = n_rows * (n_full_pr + n_tail_pr)

                        def _split_work_floor(per_elem: float, per_cta: float = 0.0) -> float:
                            fls = [0.0]
                            if n_long_ctas > 0:
                                fls.append(float(_ceil_div(n_long_ctas, n_sm)) * (float(h_chunk) * per_elem + per_cta))
                            if n_nonempty_ctas > 0 and h_tail > 0:
                                fls.append(float(_ceil_div(n_nonempty_ctas, n_sm)) * (float(h_tail) * per_elem + per_cta))
                            if per_cta > 0.0 and cta_count > 0:
                                fls.append(float(_ceil_div(cta_count, n_sm)) * per_cta)
                            return max(fls)

                        half_alu_per_elem = 0.5 * (w_alu_total / max(float(n_rows * h_dim), 1.0))
                        s1_mem_s = (s1_hbm / bw) / max(0.05, bw_eff)
                        s1_alu_crit = _split_work_floor(half_alu_per_elem) / per_sm_fp32_r
                        s1_sfu_crit = (_split_work_floor(1.0) if kind == "softmax" else 0.0) / per_sm_sfu_r
                        s1_alu_s = max((0.5 * w_alu_total / f_fp32) / eff_par, s1_alu_crit)
                        s1_sfu_s = max((s1_sfu_ops / f_sfu) / eff_par, s1_sfu_crit)
                        stage1_s = max(s1_mem_s, s1_alu_s, s1_sfu_s, tau_g_s)

                        s2_mem_s = (s2_hbm / bw) / max(0.05, bw_eff)
                        s2_alu_crit = _split_work_floor(half_alu_per_elem, per_cta=float(split_r * 4)) / per_sm_fp32_r
                        s2_sfu_crit = (
                            _split_work_floor(1.0, per_cta=float(split_r))
                            if kind == "softmax"
                            else _split_work_floor(0.0, per_cta=1.0)
                        ) / per_sm_sfu_r
                        s2_alu_s = max(((0.5 * w_alu_total + float(n_rows * split_r * split_r) * 4.0) / f_fp32) / eff_par, s2_alu_crit)
                        s2_sfu_s = max((s2_sfu_ops / f_sfu) / eff_par, s2_sfu_crit)
                        stage2_s = max(s2_mem_s, s2_alu_s, s2_sfu_s, tau_g_s)
                        t_eff_s = stage1_s + stage2_s
                        binding = _dominant_stage_binding(
                            [
                                {"hbm_bandwidth_two_pass_split": s1_mem_s, "sfu_transcendental": s1_sfu_s, "fp32_alu": s1_alu_s, "launch_latency": tau_g_s},
                                {"hbm_bandwidth_two_pass_split": s2_mem_s, "sfu_transcendental": s2_sfu_s, "fp32_alu": s2_alu_s, "launch_latency": tau_g_s},
                            ]
                        )

                    feasible.append(
                        {
                            "schedule_kind": f"{regime}_split{split_r}" if split_r > 1 else regime,
                            "regime": regime,
                            "block_threads": threads,
                            "num_warps": num_warps,
                            "split_row": split_r,
                            "chunk_hidden_dim": h_chunk,
                            "vector_load_bytes": eff_vec_bytes,
                            "vector_elems": eff_vec_elems,
                            "elems_per_thread": elems_per_thread,
                            "resident_elems_per_thread": res_elems_per_thr,
                            "scalar_avg_elems_per_thread": round(float(h_dim) / float(split_r * threads), 6),
                            "longest_shard_avg_elems_per_thread": round(float(h_chunk) / float(threads), 6),
                            "scalar_max_elems_per_thread": _ceil_div(h_chunk, threads),
                            "warp_shuffle_steps": shfl_steps,
                            "hbm_read_passes": hbm_passes_read,
                            "second_pass_l2_resident_est": second_pass_l2_hit,
                            "cta_count": cta_count,
                            "waves": waves,
                            "wave_efficiency": round(sm_wave_eff, 4),
                            "sm_fill_ratio": round(sm_fill, 4),
                            "staged_smem_kb": round(smem_bytes / 1024.0, 2),
                            "est_regs_per_thread": est_regs,
                            "occupancy_pct": round(occ_pct_val, 2) if occ_pct_val is not None else None,
                            "active_ctas_per_sm": active_ctas_sm,
                            "occupancy_limiter": occ_lim,
                            "next_reg_cliff_down": occ.get("next_reg_cliff_down"),
                            "est_effective_us": round(t_eff_s * 1e6, 3),
                            "binding": binding,
                            "_raw_est_s": t_eff_s,
                            "_raw_occ": occ_pct_val if occ_pct_val is not None else -1.0,
                        }
                    )

    feasible.sort(key=lambda c: (c["_raw_est_s"], c["hbm_read_passes"], -c["_raw_occ"]))
    top_candidates: list[dict[str, Any]] = []
    seen_r: set[tuple[Any, ...]] = set()
    for c in feasible:
        sig = (c["regime"], c["block_threads"], c["split_row"])
        if sig in seen_r:
            continue
        seen_r.add(sig)
        top_candidates.append(c)
        if len(top_candidates) >= top_k_i:
            break

    regime_keys = (
        ("persistent_register", "persistent_smem", "looped_online_one_pass", "split_row_online_merge")
        if is_scalar_out
        else ("persistent_register", "persistent_smem", "looped_two_pass", "split_row_two_kernel")
    )
    regime_best: dict[str, dict[str, Any] | None] = {}
    for reg_nm in regime_keys:
        hit = next((c for c in feasible if c["regime"] == reg_nm), None)
        regime_best[reg_nm] = _strip_private(hit) if hit else None

    best = top_candidates[0] if top_candidates else None
    t_lb_us = max(q_1pass_total / bw, w_alu_total / f_fp32, w_sfu_1pass_total / f_sfu, tau_g_s) * 1e6

    report = {
        "target": tgt_str,
        "op_family": "fused_reduction",
        "op_kind": kind,
        "device": dev.name,
        "arch": cap.arch,
        "problem": {
            "num_rows": n_rows,
            "hidden_dim": h_dim,
            "dtype": dk,
            "max_legal_vector_bytes": base_vec_bytes,
            "max_legal_vector_elems": base_vec_elems,
            "rope_pairing_layout": "adjacent_pairs_2i_2i_plus_1" if kind == "rmsnorm_residual_rope" else None,
            "split_row_contract": (
                "stage1_writes_updated_residual_U_stage2_per_shard_cta_independent_stat_merge_reads_U_writes_Y"
                if kind == "rmsnorm_residual_rope"
                else ("online_sufficient_stats_merge_1cta_per_row" if is_scalar_out else "stage1_stats_stage2_per_shard_cta_independent_stat_merge_reread_X")
            ),
            "sfu_accounting_note": (
                "Counts primary elementwise exp2 passes and split-row merge rescales; "
                "excludes kernel-implementation-specific intermediate per-chunk online rescale exps."
                if kind in ("softmax", "cross_entropy")
                else "Counts per-CTA rsqrt operations under the declared stage execution contract."
            ),
        },
        "capacity_limits": {
            "max_hidden_dim_persistent_regs": max_h_persistent_regs,
            "max_hidden_dim_persistent_smem": max_h_persistent_smem,
            "fits_persistent_regs": bool(h_dim <= max_h_persistent_regs),
            "fits_persistent_smem": bool(h_dim <= max_h_persistent_smem),
            "small_batch_underfills_sms": bool(n_rows < n_sm),
        },
        "crossover_thresholds": {
            "max_hidden_dim_persistent_regs": max_h_persistent_regs,
            "max_hidden_dim_persistent_smem": max_h_persistent_smem,
            "fits_persistent_regs": bool(h_dim <= max_h_persistent_regs),
            "fits_persistent_smem": bool(h_dim <= max_h_persistent_smem),
            "small_batch_underfills_sms": bool(n_rows < n_sm),
        },
        "work_summary": {
            "Q_1pass_MB": round(q_1pass_total / 1e6, 4),
            "unfused_hbm_saved_MB": round(unfused_saved_bytes / 1e6, 4),
            "W_alu_GFLOP": round(w_alu_total / 1e9, 5),
            "W_sfu_1pass_MOPS": round(w_sfu_1pass_total / 1e6, 6),
            "W_sfu_2pass_MOPS": round(w_sfu_2pass_total / 1e6, 6),
            "W_sfu_MOPS": round(w_sfu_1pass_total / 1e6, 6),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "n_candidates_evaluated": attempted,
        "n_feasible": len(feasible),
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "regime_comparison": regime_best,
        "evidence": {
            "vector_width_1pass_hbm": "DERIVED",
            "cta_counts_smem": "DERIVED",
            "capacity_limits_register_pressure_occupancy_l2_hit_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
