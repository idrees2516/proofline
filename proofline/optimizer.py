"""
optimizer -- Multi-Layer Low-Level GPU Kernel & Counterfactual Graph Optimization Planner.

Unifies Proofline's hardware capability model (`arch_specs`), tensor layout/stride/coalescing &
SMEM bank-conflict analyzer (`layout_analyzer`), multi-candidate GEMM/2D-SRAM schedule & Z3
constraint solver (`schedule_solver`), fusion blueprint (`fusion_blueprint`), and PTX/ptxas/Inductor
static performance auditor (`ptx_perf`) into a single layered planner (`optimize_module`,
`proofline optimize`, MCP `proofline_optimize`):

  Depths (`--depth`):
    - `graph`       : baseline + canonical DAG + tensor layout/stride/copy analysis + self-consistent counterfactual plans
    - `kernel`      : + fusion blueprint + dense GEMM / exact 1x1-Conv competitive tile/Split-K/Stream-K solver
    - `warp`        : + warp 32B sector coalescing + SMEM 32-bank/XOR-swizzle + register-cliff occupancy + Little's Law + optional Z3 schedule certificate
    - `instruction` : + ISA MMA/TMA pipeline contract + FP16-accum precision gate + external PTX / ptxas-log / Inductor / trace audits

Strict scientific & mathematical invariants:
  - Every counterfactual plan (`P0..P3`) comes from a SINGLE internally consistent execution model
    with matched `(phase, eval_mode, dtype, device)` scope — never splicing time from one plan with
    HBM from another, and never double-counting epilogue savings on top of an already fused plan.
  - Non-finite floats are never silently converted to `0.0`: required cost inputs are validated
    before comparisons/sorting, and missing metrics are encoded explicitly as `None`.
  - Per-claim evidence provenance strictly separates `STATIC`, `DERIVED`, `ESTIMATED`, `COMPILED`
    (matched backend log only), and `MEASURED` (paired speedup remains `UNMEASURED` on single traces).
"""

from __future__ import annotations

import contextlib
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
import math
import re
from typing import Any, Iterator, Sequence

import torch.nn as nn

from .arch_specs import compute_sm_occupancy, get_arch_capability, recommend_async_pipeline_note
from .autodiff_bounds import ComputeDAG, dag_from_torch_module, evaluate_dag_bounds
from .canonical import trace_canonical_dag
from .devices import GPU, GPU_PRESETS, parse_device_spec
from .fusion_blueprint import plan_fusion_blueprint
from .layout_analyzer import analyze_dag_layouts
from .megakernel import analyze_inter_kernel_boundaries
from .meter import _parse_dtype, analyze
from .non_gemm_solvers import solve_attention_schedule, solve_fused_reduction_schedule
from .schedule_solver import prove_schedule_z3, solve_gemm_schedule

VALID_DEPTHS = ("graph", "kernel", "warp", "instruction")
_DEPTH_RANK = {d: i for i, d in enumerate(VALID_DEPTHS)}

# Exact allowlist of pure shape-preserving pointwise ops eligible as GEMM epilogue candidates
# (NEVER substring matching like `"add" in name`, which falsely matched `scatter_add`/`index_add`!)
_STRICT_EPILOGUE_OP_NAMES = frozenset(
    {
        "add", "add_", "sub", "sub_", "mul", "mul_",
        "gelu", "silu", "relu", "relu_", "sigmoid", "tanh",
        "leaky_relu", "elu", "hardswish", "hardsigmoid", "clamp", "clamp_",
    }
)


# Exact allowlist of forward-only row-wise reduction op names (no substring matching!)
_EXACT_RMSNORM_OPS = frozenset({"rms_norm"})
_EXACT_LAYERNORM_OPS = frozenset({"native_layer_norm", "layer_norm"})
_EXACT_SOFTMAX_OPS = frozenset({"_softmax", "softmax"})


def _require_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid non-numeric cost '{name}': {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"Overflow converting cost '{name}': {val!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"Invalid non-finite or negative cost '{name}': {val!r}")
    return f


def _opt_finite_nonneg(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _sanitize_json_tree(obj: Any) -> Any:
    """Convert non-finite floats to `None` (NEVER `0.0`!) so JSON stays strict without fabricating zero costs."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(v) for v in obj]
    return obj


def _sanitize_comment_line(text: Any) -> str:
    """Strip newlines and control chars so untrusted metadata cannot break out of generated Python comments."""
    s = re.sub(r"[\r\n\x00-\x1f\x7f]+", " ", str(text))
    return s.strip()[:200]


def _detect_gemm_epilogue_candidates(dag: ComputeDAG) -> dict[int, list[str]]:
    """Find shape-preserving single-consumer pointwise ops downstream of dense GEMM/1x1-Conv nodes.

    Returns *candidates* only — actual epilogue fusion still requires layout, aliasing, and
    training activation-save verification.
    """
    by_id = {n.id: n for n in dag.nodes}
    children: dict[int, list[int]] = {n.id: [] for n in dag.nodes}
    for n in dag.nodes:
        for pid in n.parents:
            if pid in children:
                children[pid].append(n.id)

    epilogues: dict[int, list[str]] = {}
    for n in dag.nodes:
        if n.kind not in ("gemm", "conv"):
            continue
        base_out_shape = n.attrs.get("out_shape")
        chain_ops: list[str] = []
        if n.attrs.get("has_bias", False):
            chain_ops.append("bias")
        cur_id = n.id
        visited: set[int] = {cur_id}
        for _ in range(4):
            ch = children.get(cur_id, [])
            if len(ch) != 1:
                break
            nxt = by_id.get(ch[0])
            if nxt is None or nxt.id in visited:
                break
            visited.add(nxt.id)
            nm_low = nxt.name.lower()
            # Strictly require pointwise/elementwise kind + exact allowlisted op name + shape preservation
            if nxt.kind not in ("pointwise", "elementwise"):
                break
            if nm_low not in _STRICT_EPILOGUE_OP_NAMES:
                break
            nxt_out_shape = nxt.attrs.get("out_shape")
            # Strictly require BOTH shapes present and identical (Fixes R2 P1!)
            if base_out_shape is None or nxt_out_shape is None or tuple(nxt_out_shape) != tuple(base_out_shape):
                break
            chain_ops.append(nxt.name)
            cur_id = nxt.id
        if chain_ops:
            epilogues[n.id] = chain_ops
    return epilogues


def _round_preserve_pos(val: float, nd: int = 3) -> float:
    """Round finite float for display without collapsing strictly positive values (< 0.5*10^-nd) to 0.0 (kills R8 P2-04!)."""
    r = round(val, nd)
    if val > 0.0 and r == 0.0:
        return val
    return r


def _is_bounds_consistent(val_us: Any, floor_us: Any, *, has_work: bool = False) -> bool:
    """Check physical lower-bound consistency using relative tolerance, finiteness, and zero-latency prohibition."""
    v = _opt_finite_nonneg(val_us)
    f = _opt_finite_nonneg(floor_us)
    if v is None or f is None:
        return False
    if (f > 0.0 or has_work) and v <= 0.0:
        return False
    tol = min(1e-3, 1e-3 * f)
    return (v + tol) >= f


_EXACT_RATIO_DEC_CTX = Context(prec=1200, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)


def _matches_serialized_ratio(
    declared: float,
    recomputed: float,
    *,
    is_raw: bool,
    digits: int = 3,
) -> bool:
    """Verify declared speedup/reduction ratio matches exact recomputed ratio to specified display precision (kills R9 P1-09, R11 P2-05, R12 P2-01 & R13 P2-04)."""
    if not (math.isfinite(declared) and math.isfinite(recomputed) and declared > 0.0 and recomputed > 0.0):
        return False
    if is_raw:
        # Cap tolerance cleanly below 1% for subnormals (so 5x vs 1x subnormal cannot pass 4*ulp; kills R14 P2-03!)
        tol_raw = min(0.01 * recomputed, max(1e-6 * recomputed, 4.0 * math.ulp(float(recomputed))))
        return abs(declared - recomputed) <= tol_raw
    with localcontext(_EXACT_RATIO_DEC_CTX):
        d_decl = Decimal.from_float(float(declared))
        d_recomp = Decimal.from_float(float(recomputed))
        ulp_dec = Decimal.from_float(max(math.ulp(float(recomputed)), math.ulp(float(declared))))
        if round(recomputed, digits) > 0.0:
            # Verify declared matches true rounded representation (ROUND_HALF_EVEN or ROUND_HALF_UP within 2*ulp; rejects near-zero 1e-20! Kills R14 P2-04!)
            q_step = Decimal((0, (1,), -digits))
            r_even = float(d_recomp.quantize(q_step, rounding=ROUND_HALF_EVEN))
            from decimal import ROUND_HALF_UP
            r_up = float(d_recomp.quantize(q_step, rounding=ROUND_HALF_UP))
            r_py = round(float(recomputed), digits)
            for cand_disp in (r_even, r_up, r_py):
                d_c = Decimal.from_float(float(cand_disp))
                c_ulp = Decimal.from_float(math.ulp(float(cand_disp)))
                if abs(d_decl - d_c) <= Decimal(2) * max(c_ulp, ulp_dec):
                    return True
            return False
        expected_disp = _round_preserve_pos(recomputed, digits)
        d_exp = Decimal.from_float(float(expected_disp))
        exp_ulp = Decimal.from_float(math.ulp(float(expected_disp)))
        sig_half_step = Decimal("0.5") * (Decimal(10) ** (d_recomp.adjusted() - digits + 1))
        if abs(d_decl - d_recomp) > Decimal("0.01") * d_recomp:
            return False
        return (
            abs(d_decl - d_exp) <= Decimal(2) * exp_ulp
            or abs(d_decl - d_recomp) <= (sig_half_step + Decimal(2) * ulp_dec)
        )


def _strict_opt_bool(d: dict[str, Any], key: str) -> tuple[bool, bool | None]:
    """Validate optional boolean flag strictly: absent/None -> (True, None); bool -> (True, val); non-bool -> (False, None)."""
    if key not in d or d[key] is None:
        return True, None
    v = d[key]
    if isinstance(v, bool):
        return True, v
    return False, None


def _megakernel_raw_feas_ok(mk_raw: dict[str, Any], *, has_full_cert: bool) -> bool:
    """Single shared raw feasibility predicate across optimizer P4 and standalone Megakernel verifier (kills R12 P2-04)."""
    if has_full_cert:
        return ("megakernel_feasible" not in mk_raw) or (mk_raw.get("megakernel_feasible") is True)
    return mk_raw.get("megakernel_feasible") is True


def _raw_disp_pair_consistent(d: dict[str, Any], rk: str, dk: str) -> bool:
    if rk in d and d[rk] is not None and dk in d and d[dk] is not None:
        rv = _opt_finite_nonneg(d[rk])
        dv = _opt_finite_nonneg(d[dk])
        if rv is None or dv is None:
            return False
        if (rv == 0.0) != (dv == 0.0) or abs(rv - dv) > max(0.015, 1e-3 * max(rv, dv)):
            return False
    return True


def _extract_primary_baseline_act_mb(ts_raw: dict[str, Any]) -> float | None:
    """Extract baseline activation memory without letting ANY present primary key (even None) fall back to store_all (kills R11 P1-07 & R12 P1-05!)."""
    has_raw_key = "saved_activations_unfused_mb_raw" in ts_raw
    has_disp_key = "saved_activations_unfused_mb" in ts_raw
    if has_raw_key or has_disp_key:
        if has_raw_key:
            rv = _opt_finite_nonneg(ts_raw["saved_activations_unfused_mb_raw"])
            if rv is None:
                return None
            if has_disp_key and not _raw_disp_pair_consistent(ts_raw, "saved_activations_unfused_mb_raw", "saved_activations_unfused_mb"):
                return None
            return rv
        return _opt_finite_nonneg(ts_raw["saved_activations_unfused_mb"])
    has_sa_raw_key = "saved_activations_store_all_mb_raw" in ts_raw
    has_sa_disp_key = "saved_activations_store_all_mb" in ts_raw
    if has_sa_raw_key or has_sa_disp_key:
        if has_sa_raw_key:
            rv = _opt_finite_nonneg(ts_raw["saved_activations_store_all_mb_raw"])
            if rv is None:
                return None
            if has_sa_disp_key and not _raw_disp_pair_consistent(ts_raw, "saved_activations_store_all_mb_raw", "saved_activations_store_all_mb"):
                return None
            return rv
        return _opt_finite_nonneg(ts_raw["saved_activations_store_all_mb"])
    return None


def _audit_upstream_bp_speedup_decls(
    bp_raw_d: dict[str, Any],
    ts_raw_d: dict[str, Any] | None,
    recomp_fwd_bp: float | None,
    recomp_step_bp: float | None,
) -> tuple[bool, bool, bool, bool]:
    """Audit ALL upstream forward & step speedup declarations independently (certified_* AND legacy est_*; kills R11 P1-02/08 & R12 P1-01!).

    Returns `(fwd_ok, fwd_withheld, step_ok, step_withheld)`.
    """
    up_fwd_sp_ok = True
    up_fwd_sp_withheld = False
    for fk_nm, is_raw_fk in (("certified_fwd_speedup_x_raw", True), ("certified_fwd_speedup_x", False)):
        if fk_nm in bp_raw_d:
            fv_up = bp_raw_d.get(fk_nm)
            if fv_up is None:
                up_fwd_sp_withheld = True
            else:
                fv_num = _opt_finite_nonneg(fv_up)
                if fv_num is None or recomp_fwd_bp is None or not _matches_serialized_ratio(fv_num, recomp_fwd_bp, is_raw=is_raw_fk, digits=3):
                    up_fwd_sp_ok = False
    # Independently audit legacy `est_speedup_x` even when `certified_*` keys exist (NEVER `elif`!)
    if "est_speedup_x" in bp_raw_d and bp_raw_d.get("est_speedup_x") is not None:
        leg_fv = _opt_finite_nonneg(bp_raw_d.get("est_speedup_x"))
        if leg_fv is None or recomp_fwd_bp is None or not _matches_serialized_ratio(leg_fv, recomp_fwd_bp, is_raw=False, digits=2):
            up_fwd_sp_ok = False

    up_step_sp_ok = True
    up_step_sp_withheld = False
    ts_d = ts_raw_d if isinstance(ts_raw_d, dict) else {}
    for src_sd in (bp_raw_d, ts_d):
        for sk_nm, is_raw_sk in (("certified_step_speedup_x_raw", True), ("certified_step_speedup_x", False)):
            if sk_nm in src_sd:
                sv_up = src_sd.get(sk_nm)
                if sv_up is None:
                    up_step_sp_withheld = True
                else:
                    sv_num = _opt_finite_nonneg(sv_up)
                    if sv_num is None or recomp_step_bp is None or not _matches_serialized_ratio(sv_num, recomp_step_bp, is_raw=is_raw_sk, digits=3):
                        up_step_sp_ok = False
        # Independently audit legacy `est_step_speedup_x` even when `certified_*` keys exist (NEVER `elif`!)
        if "est_step_speedup_x" in src_sd and src_sd.get("est_step_speedup_x") is not None:
            leg_sv = _opt_finite_nonneg(src_sd.get("est_step_speedup_x"))
            if leg_sv is None or recomp_step_bp is None or not _matches_serialized_ratio(leg_sv, recomp_step_bp, is_raw=False, digits=2):
                up_step_sp_ok = False

    return up_fwd_sp_ok, up_fwd_sp_withheld, up_step_sp_ok, up_step_sp_withheld


def _budget_tol_mb(bud_mb: float) -> float:
    """Scale activation-budget tolerance with budget magnitude so tiny budgets cannot pass 500x over-budget (kills R10 P2-03)."""
    return min(1e-9, 1e-6 * max(0.0, bud_mb))


def _raw_first(d: dict[str, Any], raw_key: str, disp_key: str) -> Any:
    """Presence-based authoritative raw-key lookup: an explicit raw key (even None) NEVER falls back to display (kills R13 P1-04!)."""
    if raw_key in d:
        return d[raw_key]
    return d.get(disp_key)


def _is_valid_training_step_summary(ts_raw: Any) -> bool:
    """Single canonical training-step summary completeness check shared by optimizer and Blueprint verifier (kills R9 P1-04 & R10 P1-03)."""
    if not isinstance(ts_raw, dict) or not isinstance(ts_raw.get("memory_budget_exceeded"), bool):
        return False
    req_pairs = (
        ("saved_activations_planned_mb_raw", "saved_activations_planned_mb"),
        ("t_step_unfused_us_raw", "t_step_unfused_us"),
        ("t_step_fused_us_raw", "t_step_fused_us"),
        ("total_hbm_unfused_mb_raw", "total_hbm_unfused_mb"),
        ("total_hbm_fused_mb_raw", "total_hbm_fused_mb"),
    )
    for rk, dk in req_pairs:
        rv = _opt_finite_nonneg(_raw_first(ts_raw, rk, dk))
        if rv is None:
            return False
        if rk in ts_raw and ts_raw[rk] is not None and _opt_finite_nonneg(ts_raw[rk]) is None:
            return False
        if dk in ts_raw and ts_raw[dk] is not None:
            dv = _opt_finite_nonneg(ts_raw[dk])
            if dv is None:
                return False
            if rk in ts_raw and ts_raw[rk] is not None:
                if (rv == 0.0) != (dv == 0.0) or abs(rv - dv) > max(0.015, 1e-3 * max(rv, dv)):
                    return False
    for opt_rk, opt_dk in (
        ("saved_activations_unfused_mb_raw", "saved_activations_unfused_mb"),
        ("saved_activations_store_all_mb_raw", "saved_activations_store_all_mb"),
        ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"),
        ("t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"),
        ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"),
        ("t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"),
    ):
        if not _raw_disp_pair_consistent(ts_raw, opt_rk, opt_dk):
            return False
    return True


def _infer_blueprint_has_work_standalone(bp_raw: dict[str, Any]) -> bool:
    """Infer whether a standalone Blueprint (no external DAG) must prove non-empty op coverage (kills R10 P1-04 & P2-07!)."""
    raw_fwd_ks = bp_raw.get("kernels") if isinstance(bp_raw.get("kernels"), list) else []
    raw_bwd_ks = bp_raw.get("backward_kernels") if isinstance(bp_raw.get("backward_kernels"), list) else []
    raw_cached = bp_raw.get("eval_cached_subgraphs") if isinstance(bp_raw.get("eval_cached_subgraphs"), list) else []
    n_ops_u = bp_raw.get("n_ops_unfused")
    explicit_zero_ops = isinstance(n_ops_u, int) and not isinstance(n_ops_u, bool) and n_ops_u == 0
    if (isinstance(n_ops_u, int) and not isinstance(n_ops_u, bool) and n_ops_u > 0) or len(raw_fwd_ks) > 0 or len(raw_bwd_ks) > 0 or len(raw_cached) > 0:
        return True
    for ck in (
        "T_unfused_est_us_raw",
        "T_unfused_est_us",
        "T_fused_est_us_raw",
        "T_fused_est_us",
        "HBM_unfused_MB_raw",
        "HBM_unfused_MB",
        "HBM_fused_MB_raw",
        "HBM_fused_MB",
    ):
        cv = _opt_finite_nonneg(bp_raw.get(ck))
        if cv is not None and cv > 0.0:
            return True
    tsum_i = bp_raw.get("training_step_summary")
    if isinstance(tsum_i, dict):
        for tk in (
            "t_step_unfused_us_raw",
            "t_step_unfused_us",
            "t_step_fused_us_raw",
            "t_step_fused_us",
            "t_bwd_fused_overlapped_us_raw",
            "t_bwd_fused_overlapped_us",
            "t_bwd_fused_serial_us_raw",
            "t_bwd_fused_serial_us",
            "t_bwd_dx_critical_us_raw",
            "t_bwd_dx_critical_us",
            "t_bwd_dw_parallel_us_raw",
            "t_bwd_dw_parallel_us",
            "total_hbm_unfused_mb_raw",
            "total_hbm_unfused_mb",
            "total_hbm_fused_mb_raw",
            "total_hbm_fused_mb",
        ):
            tv = _opt_finite_nonneg(tsum_i.get(tk))
            if tv is not None and tv > 0.0:
                return True
    # Without an external DAG, missing `n_ops_unfused` NEVER defaults to empty/zero-work (requires explicit `n_ops_unfused=0` with zero cost/cache)!
    return not explicit_zero_ops


def evaluate_megakernel_certification(mk_raw: Any) -> dict[str, Any]:
    """Single canonical Megakernel certification & bounds verifier shared by optimizer CLI and HTML reports."""
    if not isinstance(mk_raw, dict) or mk_raw.get("applicable") is not True:
        return {
            "applicable": False,
            "certified": False,
            "feasible": False,
            "bounds_consistent": False,
            "seq_bounds_consistent": False,
            "speedup_vs_seq_graph_x": None,
            "t_seq_graph_us": None,
            "t_megakernel_est_us": None,
            "t_abs_floor_us": None,
        }
    mk_n_st = mk_raw.get("n_stages")
    stages_ok = isinstance(mk_n_st, int) and not isinstance(mk_n_st, bool) and mk_n_st >= 2
    mk_t_v = _opt_finite_nonneg(_raw_first(mk_raw, "t_megakernel_est_us_raw", "t_megakernel_est_us"))
    mk_seq_v = _opt_finite_nonneg(_raw_first(mk_raw, "t_seq_graph_us_raw", "t_seq_graph_us"))
    mk_fl_v = _opt_finite_nonneg(_raw_first(mk_raw, "t_abs_floor_us_raw", "t_abs_floor_us"))
    # Require explicit work evidence for all-zero records; any positive metric implies non-zero work (kills R9 P2-01!)
    any_pos_mk = bool(
        (mk_fl_v is not None and mk_fl_v > 0.0)
        or (mk_seq_v is not None and mk_seq_v > 0.0)
        or (mk_t_v is not None and mk_t_v > 0.0)
    )
    explicit_work = mk_raw.get("has_nonzero_work")
    if isinstance(explicit_work, bool):
        has_work_mk = bool(explicit_work or any_pos_mk)
        work_evidence_ok = True
    else:
        has_work_mk = any_pos_mk
        work_evidence_ok = any_pos_mk
    recheck_bounds_ok = bool(
        stages_ok
        and work_evidence_ok
        and mk_t_v is not None
        and mk_fl_v is not None
        and _is_bounds_consistent(mk_t_v, mk_fl_v, has_work=has_work_mk)
    )
    recheck_seq_bounds_ok = bool(
        stages_ok
        and work_evidence_ok
        and mk_seq_v is not None
        and mk_fl_v is not None
        and _is_bounds_consistent(mk_seq_v, mk_fl_v, has_work=has_work_mk)
    )
    ratio_elig = bool(mk_t_v is not None and mk_seq_v is not None and mk_t_v > 0.0 and mk_seq_v > 0.0)
    recomp_sp: float | None = None
    if ratio_elig and mk_t_v is not None and mk_seq_v is not None:
        _r_sp = mk_seq_v / mk_t_v
        if math.isfinite(_r_sp) and _r_sp > 0.0:
            recomp_sp = _r_sp

    c_feas = mk_raw.get("certified_megakernel_feasible")
    c_bnds = mk_raw.get("certified_bounds_consistent")
    c_seq = mk_raw.get("certified_seq_bounds_consistent")
    has_full_cert = isinstance(c_feas, bool) and isinstance(c_bnds, bool) and isinstance(c_seq, bool)

    if has_full_cert:
        bounds_ok = bool(c_bnds is True and recheck_bounds_ok)
        seq_bounds_ok = bool(c_seq is True and recheck_seq_bounds_ok)
        # Share raw feasibility predicate with optimizer P4 (kills R10 P1-08, R11 P2-02 & R12 P2-04!)
        raw_feas_ok = _megakernel_raw_feas_ok(mk_raw, has_full_cert=True)
        feasible = bool(c_feas is True and raw_feas_ok and bounds_ok)
        certified = feasible
        has_raw_sp_key = "certified_speedup_vs_seq_graph_x_raw" in mk_raw
        has_sp_key = "certified_speedup_vs_seq_graph_x" in mk_raw
        sp_mismatch = False
        # Audit legacy `est_speedup_vs_seq_graph_x` independently alongside certified keys (kills R12 P2-05!)
        if "est_speedup_vs_seq_graph_x" in mk_raw and mk_raw.get("est_speedup_vs_seq_graph_x") is not None:
            leg_sp_v = _opt_finite_nonneg(mk_raw.get("est_speedup_vs_seq_graph_x"))
            if leg_sp_v is None or recomp_sp is None or not _matches_serialized_ratio(leg_sp_v, recomp_sp, is_raw=False, digits=2):
                sp_mismatch = True
        if has_raw_sp_key or has_sp_key:
            raw_sp_val = mk_raw.get("certified_speedup_vs_seq_graph_x_raw") if has_raw_sp_key else None
            disp_sp_val = mk_raw.get("certified_speedup_vs_seq_graph_x") if has_sp_key else None
            # Unify withheld semantics across verifier and optimizer: ANY explicit None key withholds speedup (kills R10 P2-05!)
            sp_withheld = bool((has_raw_sp_key and raw_sp_val is None) or (has_sp_key and disp_sp_val is None))
            any_decl_sp = False
            if raw_sp_val is not None:
                any_decl_sp = True
                sp_rv = _opt_finite_nonneg(raw_sp_val)
                if sp_rv is None or recomp_sp is None or not _matches_serialized_ratio(sp_rv, recomp_sp, is_raw=True, digits=3):
                    sp_mismatch = True
            if disp_sp_val is not None:
                any_decl_sp = True
                sp_dv = _opt_finite_nonneg(disp_sp_val)
                if sp_dv is None or recomp_sp is None or not _matches_serialized_ratio(sp_dv, recomp_sp, is_raw=False, digits=3):
                    sp_mismatch = True
            if sp_mismatch:
                certified = False
                feasible = False
                speedup_x: float | None = None
            elif sp_withheld or not any_decl_sp:
                speedup_x = None
            else:
                speedup_x = recomp_sp if (certified and seq_bounds_ok) else None
        elif sp_mismatch:
            certified = False
            feasible = False
            speedup_x = None
        else:
            speedup_x = recomp_sp if (certified and seq_bounds_ok and recomp_sp is not None) else None
    else:
        # Legacy or incomplete/partial certification record: NEVER promote to certified and NEVER fall back to raw speedup (kills R8 P1-02!)
        certified = False
        explicit_reject = (c_feas is False) or (c_bnds is False)
        bounds_ok = (not explicit_reject) and recheck_bounds_ok
        seq_bounds_ok = (c_seq is not False) and recheck_seq_bounds_ok
        feasible = bool((not explicit_reject) and _megakernel_raw_feas_ok(mk_raw, has_full_cert=False) and bounds_ok)
        speedup_x = None

    return {
        "applicable": True,
        "certified": certified,
        "feasible": feasible,
        "bounds_consistent": bounds_ok,
        "seq_bounds_consistent": seq_bounds_ok,
        "speedup_vs_seq_graph_x": speedup_x,
        "t_seq_graph_us": mk_seq_v,
        "t_megakernel_est_us": mk_t_v,
        "t_abs_floor_us": mk_fl_v,
    }


_FWD_BP_PHASES = frozenset({"fwd", "forward", "eval", "inference", "forward_eval", "forward_train"})
_TRAIN_BP_PHASES = frozenset({"fwd_bwd", "train", "training", "train_store", "train_fwd_bwd", "eval_mode_fwd_bwd"})
_EVAL_IMPLIED_BP_PHASES = frozenset({"eval", "inference", "forward_eval", "eval_mode_fwd_bwd"})
_TRAIN_IMPLIED_BP_PHASES = frozenset({"forward_train", "train_fwd_bwd"})


def _infer_blueprint_scope(bp_raw: dict[str, Any]) -> tuple[bool, bool]:
    """Single canonical phase -> (include_backward, eval_mode) resolver shared by optimizer & HTML reports (kills R15 P2-03 & P2-04!)."""
    raw_bwd_ks = bp_raw.get("backward_kernels") if isinstance(bp_raw.get("backward_kernels"), list) else []
    tsum = bp_raw.get("training_step_summary")
    phase_low = str(bp_raw.get("phase") or "").strip().lower()
    inferred_bwd = bool(isinstance(tsum, dict) or len(raw_bwd_ks) > 0 or phase_low in _TRAIN_BP_PHASES)
    if isinstance(bp_raw.get("eval_mode"), bool):
        inferred_eval = bool(bp_raw["eval_mode"])
    elif phase_low in _EVAL_IMPLIED_BP_PHASES:
        inferred_eval = True
    elif phase_low in _TRAIN_IMPLIED_BP_PHASES:
        inferred_eval = False
    else:
        inferred_eval = not inferred_bwd
    return inferred_bwd, inferred_eval


def _audit_blueprint_budgets(
    bp_raw: Any,
    ts_raw: Any,
    caller_budget_mb: float | None = None,
    *,
    include_backward: bool | None = None,
) -> dict[str, Any]:
    """Shared strict budget auditor across top-level, upstream_memory_budget_mb, training_step_summary, & caller budget (kills R15 P1-01, P1-02 & R16 P1-04, P2-01!)."""
    budgets: list[tuple[str, float]] = []
    caller_bud_num: float | None = None
    if caller_budget_mb is not None:
        caller_bud_num = float(caller_budget_mb)
        budgets.append(("caller", caller_bud_num))

    up_bud_raw_val: Any = None
    up_bud_present = False
    pos_up_buds: list[float] = []
    if isinstance(bp_raw, dict):
        for b_key_top in ("memory_budget_mb", "upstream_memory_budget_mb"):
            if b_key_top in bp_raw and bp_raw[b_key_top] is not None:
                if not up_bud_present:
                    up_bud_raw_val = bp_raw[b_key_top]
                    up_bud_present = True
                _bv_top = _opt_finite_nonneg(bp_raw[b_key_top])
                if _bv_top is not None and _bv_top > 0.0:
                    pos_up_buds.append(_bv_top)
        if pos_up_buds:
            up_bud_raw_val = min(pos_up_buds)
    up_bud_invalid = False
    if isinstance(bp_raw, dict):
        if bp_raw.get("upstream_budget_inconsistent") is True:
            up_bud_invalid = True
        for b_key in ("memory_budget_mb", "upstream_memory_budget_mb"):
            if b_key in bp_raw and bp_raw[b_key] is not None:
                bv = _opt_finite_nonneg(bp_raw[b_key])
                if bv is None or bv <= 0.0:
                    up_bud_invalid = True
                else:
                    budgets.append((f"blueprint.{b_key}", bv))
    if isinstance(ts_raw, dict) and ("memory_budget_mb" in ts_raw) and (ts_raw["memory_budget_mb"] is not None):
        tsv = _opt_finite_nonneg(ts_raw["memory_budget_mb"])
        if tsv is None or tsv <= 0.0:
            up_bud_invalid = True
        else:
            budgets.append(("training_step_summary.memory_budget_mb", tsv))

    any_budget = len(budgets) > 0 or up_bud_invalid
    ts_ok = _is_valid_training_step_summary(ts_raw)
    if not isinstance(ts_raw, dict) or not ts_ok:
        if include_backward is False and ts_raw is None and not any_budget and not up_bud_invalid:
            return {
                "any_budget": False,
                "upstream_budget_present": False,
                "upstream_budget_raw": None,
                "upstream_budget_contradiction": False,
                "candidate_budget_ok": True,
                "baseline_budget_ok": True,
                "budget_status": "not_applicable",
            }
        if not any_budget:
            return {
                "any_budget": False,
                "upstream_budget_present": up_bud_present,
                "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
                "upstream_budget_contradiction": up_bud_invalid,
                "candidate_budget_ok": False,
                "baseline_budget_ok": False,
                "budget_status": "invalid_budget" if up_bud_invalid else "unknown",
            }
        return {
            "any_budget": True,
            "upstream_budget_present": up_bud_present,
            "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
            "upstream_budget_contradiction": up_bud_invalid,
            "candidate_budget_ok": False,
            "baseline_budget_ok": False,
            "budget_status": "invalid_budget" if up_bud_invalid else "unknown",
        }

    assert isinstance(ts_raw, dict)
    plan_mb = _opt_finite_nonneg(_raw_first(ts_raw, "saved_activations_planned_mb_raw", "saved_activations_planned_mb"))
    flag_exc = bool(ts_raw["memory_budget_exceeded"])
    if up_bud_invalid:
        return {
            "any_budget": True,
            "upstream_budget_present": up_bud_present,
            "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
            "upstream_budget_contradiction": True,
            "candidate_budget_ok": False,
            "baseline_budget_ok": False,
            "budget_status": "inconsistent_upstream_budget_report",
        }

    if not budgets:
        if flag_exc:
            return {
                "any_budget": False,
                "upstream_budget_present": up_bud_present,
                "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
                "upstream_budget_contradiction": True,
                "candidate_budget_ok": False,
                "baseline_budget_ok": False,
                "budget_status": "inconsistent_budget_report",
            }
        return {
            "any_budget": False,
            "upstream_budget_present": False,
            "upstream_budget_raw": None,
            "upstream_budget_contradiction": False,
            "candidate_budget_ok": True,
            "baseline_budget_ok": True,
            "budget_status": "not_applicable",
        }

    up_exceeded = any(
        plan_mb is None or plan_mb > b_v + _budget_tol_mb(b_v)
        for src, b_v in budgets
        if src != "caller"
    )
    caller_exceeded = any(
        plan_mb is None or plan_mb > b_v + _budget_tol_mb(b_v)
        for src, b_v in budgets
        if src == "caller"
    )
    any_exceeded = up_exceeded or caller_exceeded
    up_contra = bool(up_exceeded and not flag_exc)
    if up_contra:
        cand_ok = False
        b_stat = "inconsistent_upstream_budget_report"
    elif caller_exceeded and not flag_exc:
        cand_ok = False
        b_stat = "inconsistent_budget_report"
    elif flag_exc or any_exceeded:
        cand_ok = False
        b_stat = "exceeded"
    else:
        cand_ok = True
        b_stat = "satisfied"

    base_mb = _extract_primary_baseline_act_mb(ts_raw)
    base_ok = bool(base_mb is not None and all(base_mb <= b_v + _budget_tol_mb(b_v) for _, b_v in budgets))
    return {
        "any_budget": True,
        "upstream_budget_present": up_bud_present,
        "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
        "upstream_budget_contradiction": up_contra,
        "candidate_budget_ok": cand_ok,
        "baseline_budget_ok": base_ok,
        "budget_status": b_stat,
    }


def _kernel_has_raw_lat(kd: dict[str, Any]) -> bool:
    return (
        ("T_fused_us_raw" in kd and kd.get("T_fused_us_raw") is not None)
        or ("t_est_us_raw" in kd and kd.get("t_est_us_raw") is not None)
    )


def _validate_kernel_lat_entry(kd: dict[str, Any], idx_l: int, prefix: str, errors: list[str]) -> float | None:
    """Validate optional per-kernel `T_fused_us*` and `t_est_us*` fields uniformly without permitting null raw with display (kills R15 P1-04 & R16 P1-01!)."""
    parsed_entries: list[tuple[float, bool]] = []
    had_decl = False
    any_null_raw = False
    for rk, dk in (("T_fused_us_raw", "T_fused_us"), ("t_est_us_raw", "t_est_us")):
        has_r = rk in kd
        has_d = dk in kd and kd.get(dk) is not None
        if has_r or has_d:
            had_decl = True
        if has_r and kd[rk] is None:
            any_null_raw = True
            if has_d:
                errors.append(f"null_raw_with_display_{prefix}_kernel_latency[{idx_l}]")
                return None
            continue
        if has_r and kd[rk] is not None:
            rv = _opt_finite_nonneg(kd[rk])
            if rv is None:
                errors.append(f"invalid_{prefix}_kernel_latency_raw[{idx_l}]")
                return None
            if has_d:
                dv_chk = _opt_finite_nonneg(kd[dk])
                if dv_chk is None:
                    errors.append(f"invalid_{prefix}_kernel_latency[{idx_l}]")
                    return None
                if (rv == 0.0) != (dv_chk == 0.0) or abs(rv - dv_chk) > max(0.015, 1e-3 * max(rv, dv_chk)):
                    errors.append(f"conflicting_{prefix}_kernel_latency_raw_vs_display[{idx_l}]")
                    return None
            parsed_entries.append((rv, True))
        elif has_d:
            dv = _opt_finite_nonneg(kd[dk])
            if dv is None:
                errors.append(f"invalid_{prefix}_kernel_latency[{idx_l}]")
                return None
            parsed_entries.append((dv, False))
    if any_null_raw:
        errors.append(f"invalid_or_null_{prefix}_kernel_latency[{idx_l}]")
        return None
    if len(parsed_entries) == 2:
        (v1, is_r1), (v2, is_r2) = parsed_entries
        if is_r1 and is_r2:
            if v1 != v2:
                errors.append(f"conflicting_{prefix}_kernel_latency_raw[{idx_l}]")
                return None
        elif (v1 == 0.0) != (v2 == 0.0) or abs(v1 - v2) > max(0.015, 1e-3 * max(v1, v2)):
            errors.append(f"conflicting_{prefix}_kernel_latency[{idx_l}]")
            return None
    for val_e, is_r_e in parsed_entries:
        if is_r_e:
            return val_e
    if not parsed_entries:
        if had_decl:
            errors.append(f"invalid_or_null_{prefix}_kernel_latency[{idx_l}]")
        return None
    return parsed_entries[0][0]


def evaluate_blueprint_step_certification(
    bp_raw: Any,
    val_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single canonical Blueprint forward & training-step certification/budget gate shared by optimizer & HTML reports."""
    if not isinstance(bp_raw, dict):
        return {
            "whole_plan_feasible": False,
            "certified": False,
            "fwd_speedup_x": None,
            "fwd_certified": False,
            "step_speedup_x": None,
            "step_certified": False,
            "hbm_reduction_x": None,
            "hbm_reduction_verified": False,
            "budget_ok": False,
            "candidate_budget_ok": False,
            "baseline_budget_ok": False,
            "budget_status": "invalid",
            "fwd_bounds_consistent": False,
            "fwd_speedup_withheld": False,
            "fwd_speedup_conflict": False,
            "step_speedup_withheld": False,
            "step_speedup_conflict": False,
        }
    auto_bwd, auto_eval = _infer_blueprint_scope(bp_raw)
    inferred_bwd = (
        bool(val_info["include_backward"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("include_backward"), bool))
        else auto_bwd
    )
    inferred_eval = (
        bool(val_info["eval_mode"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("eval_mode"), bool))
        else auto_eval
    )
    req_ids_ext = (
        set(val_info["verified_required_op_ids"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("verified_required_op_ids"), list))
        else None
    )
    all_ids_ext = (
        set(val_info["verified_all_op_ids"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("verified_all_op_ids"), list))
        else None
    )
    has_work_bp = bool(
        _infer_blueprint_has_work_standalone(bp_raw)
        or (req_ids_ext is not None and len(req_ids_ext) > 0)
        or (all_ids_ext is not None and len(all_ids_ext) > 0)
    )
    # ALWAYS re-validate live mutable `bp_raw` (preserving verified eval_mode & DAG op-id identity; kills R15 P1-05 & R16 P2-04/05!)
    live_val_info = _validate_blueprint_completeness(
        bp_raw,
        include_backward=inferred_bwd,
        raw_dag_has_work=has_work_bp,
        eval_mode=inferred_eval,
        required_dag_op_ids=req_ids_ext,
        all_dag_op_ids=all_ids_ext,
    )
    whole_feas = bool(
        live_val_info.get("whole_plan_feasible")
        and (val_info is None or (isinstance(val_info, dict) and bool(val_info.get("whole_plan_feasible"))))
    )

    # Audit ALL budgets (top-level, upstream_memory_budget_mb, AND training_step_summary) uniformly! (Kills R15 P1-01/02 & R16 P1-04!)
    tsum = bp_raw.get("training_step_summary")
    ts_complete = _is_valid_training_step_summary(tsum)
    bud_audit = _audit_blueprint_budgets(bp_raw, tsum, caller_budget_mb=None, include_backward=inferred_bwd)
    candidate_budget_ok = bool(bud_audit["candidate_budget_ok"])
    baseline_budget_ok = bool(bud_audit["baseline_budget_ok"])
    budget_status = str(bud_audit["budget_status"])

    # Extract required candidate costs BEFORE overall certification (enforces fwd_bounds_consistent in BOTH forward & training scopes; kills R12 P1-02 & P2-02!)
    tf_u = _opt_finite_nonneg(_raw_first(bp_raw, "T_unfused_est_us_raw", "T_unfused_est_us"))
    tf_f = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
    hbm_u = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_unfused_MB_raw", "HBM_unfused_MB"))
    hbm_f = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_fused_MB_raw", "HBM_fused_MB"))
    fwd_b_valid, fwd_b_val = _strict_opt_bool(bp_raw, "fwd_bounds_consistent")
    fwd_bounds_ok = bool(fwd_b_valid and (fwd_b_val is not False))

    ts_u_check: float | None = None
    ts_f_check: float | None = None
    if isinstance(tsum, dict) and ts_complete:
        ts_u_check = _opt_finite_nonneg(_raw_first(tsum, "t_step_unfused_us_raw", "t_step_unfused_us"))
        ts_f_check = _opt_finite_nonneg(_raw_first(tsum, "t_step_fused_us_raw", "t_step_fused_us"))
    has_unfused_t_decl = (
        ("T_unfused_est_us_raw" in bp_raw and bp_raw.get("T_unfused_est_us_raw") is not None)
        or ("T_unfused_est_us" in bp_raw and bp_raw.get("T_unfused_est_us") is not None)
    )
    has_unfused_hbm_decl = (
        ("HBM_unfused_MB_raw" in bp_raw and bp_raw.get("HBM_unfused_MB_raw") is not None)
        or ("HBM_unfused_MB" in bp_raw and bp_raw.get("HBM_unfused_MB") is not None)
    )
    fwd_unfused_t_ok = (not has_unfused_t_decl) or (tf_u is not None and ((not has_work_bp) or tf_u > 0.0))
    fwd_unfused_hbm_ok = (not has_unfused_hbm_decl) or (hbm_u is not None)
    if inferred_bwd:
        scope_cost_ok = bool(
            fwd_bounds_ok
            and fwd_unfused_t_ok
            and fwd_unfused_hbm_ok
            and ts_complete
            and ts_u_check is not None
            and ts_f_check is not None
            and tf_f is not None
            and hbm_f is not None
            and ((ts_u_check > 0.0 and ts_f_check > 0.0 and tf_f > 0.0) if has_work_bp else True)
        )
    else:
        scope_cost_ok = bool(
            fwd_bounds_ok
            and fwd_unfused_t_ok
            and fwd_unfused_hbm_ok
            and tf_f is not None
            and hbm_f is not None
            and (tf_f > 0.0 if has_work_bp else True)
        )

    # Candidate budget failure, missing/zero scope cost, or fwd_bounds_consistent=False/non-bool revokes overall certification!
    bp_cert = bool(
        whole_feas
        and candidate_budget_ok
        and scope_cost_ok
        and bp_raw.get("certified_feasible") is True
        and bp_raw.get("bounds_consistent") is True
    )

    # Recompute ratios and audit ALL upstream certified_* + legacy est_* speedup declarations via SINGLE shared auditor (kills R12 P1-01!)
    recomp_fwd: float | None = None
    if tf_u is not None and tf_f is not None and tf_u > 0.0 and tf_f > 0.0:
        _rf = tf_u / tf_f
        if math.isfinite(_rf) and _rf > 0.0:
            recomp_fwd = _rf

    recomp_step: float | None = None
    if isinstance(tsum, dict) and ts_complete and ts_u_check is not None and ts_f_check is not None and ts_u_check > 0.0 and ts_f_check > 0.0:
        _rs = ts_u_check / ts_f_check
        if math.isfinite(_rs) and _rs > 0.0:
            recomp_step = _rs

    up_fwd_sp_ok, up_fwd_sp_withheld, up_step_sp_ok, up_step_sp_withheld = _audit_upstream_bp_speedup_decls(
        bp_raw, tsum if isinstance(tsum, dict) else None, recomp_fwd, recomp_step
    )

    fwd_sp_out: float | None = None
    fwd_cert = False
    if whole_feas and fwd_bounds_ok and recomp_fwd is not None and up_fwd_sp_ok and not up_fwd_sp_withheld:
        fwd_sp_out = recomp_fwd
        fwd_cert = bp_cert

    # Recompute & verify HBM reduction ratio (kills R9 P2-03 & R10 P1-03!)
    recomp_hbm: float | None = None
    if hbm_u is not None and hbm_f is not None and hbm_u > 0.0 and hbm_f > 0.0:
        _rh = hbm_u / hbm_f
        if math.isfinite(_rh) and _rh > 0.0:
            recomp_hbm = _rh
    hbm_red_out: float | None = None
    hbm_red_verified = False
    if whole_feas and recomp_hbm is not None:
        decl_hbm = bp_raw.get("HBM_reduction_x")
        if decl_hbm is None:
            hbm_red_out = recomp_hbm
            hbm_red_verified = bp_cert
        else:
            dh_v = _opt_finite_nonneg(decl_hbm)
            if dh_v is not None and _matches_serialized_ratio(dh_v, recomp_hbm, is_raw=False, digits=2):
                hbm_red_out = recomp_hbm
                hbm_red_verified = bp_cert

    # Training-step speedup: uses the SAME shared declaration auditor (kills R12 P1-01!)
    step_sp_out: float | None = None
    step_cert = False
    budget_ok = bool(candidate_budget_ok and baseline_budget_ok)
    if (
        isinstance(tsum, dict)
        and ts_complete
        and whole_feas
        and budget_ok
        and recomp_step is not None
        and up_step_sp_ok
        and not up_step_sp_withheld
    ):
        step_sp_out = recomp_step
        step_cert = bp_cert

    return {
        "whole_plan_feasible": whole_feas,
        "certified": bp_cert,
        "fwd_speedup_x": fwd_sp_out,
        "fwd_certified": fwd_cert,
        "step_speedup_x": step_sp_out,
        "step_certified": step_cert,
        "hbm_reduction_x": hbm_red_out,
        "hbm_reduction_verified": hbm_red_verified,
        "budget_ok": budget_ok,
        "candidate_budget_ok": candidate_budget_ok,
        "baseline_budget_ok": baseline_budget_ok,
        "budget_status": budget_status,
        "fwd_bounds_consistent": fwd_bounds_ok,
        "fwd_speedup_withheld": up_fwd_sp_withheld,
        "fwd_speedup_conflict": not up_fwd_sp_ok,
        "step_speedup_withheld": up_step_sp_withheld,
        "step_speedup_conflict": not up_step_sp_ok,
    }


def _validate_blueprint_completeness(
    bp_raw: Any,
    *,
    include_backward: bool,
    raw_dag_has_work: bool,
    eval_mode: bool = True,
    required_dag_op_ids: set[int] | None = None,
    all_dag_op_ids: set[int] | None = None,
    invalid_dag_op_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Validate blueprint manifest completeness, op-ID partition, unique kernel IDs & feasibility once.

    Prevents empty/missing/corrupted kernel lists, duplicate `kernel_id`s or `op_ids`, overlap between
    `kernels` and `eval_cached_subgraphs`, invalid/NaN DAG node work, upstream `certified_feasible=False`
    or `bounds_consistent=False`, or non-bool `infeasible` flags from earning whole-plan feasibility.
    """
    bp_generated = bool(
        isinstance(bp_raw, dict)
        and not bp_raw.get("trace_error")
        and bp_raw.get("status") in ("ok", "optimal", "feasible", "partial")
    )
    if not bp_generated:
        return {
            "generated": False,
            "manifest_complete": False,
            "completeness_errors": ["blueprint_not_generated"],
            "n_infeasible_kernels": 0,
            "whole_plan_feasible": False,
            "partial_only": False,
            "fwd_kernels": [],
            "bwd_kernels": [],
        }

    assert isinstance(bp_raw, dict)
    errors: list[str] = []

    if invalid_dag_op_ids:
        errors.append(f"invalid_dag_node_work({sorted(invalid_dag_op_ids)[:8]})")
    # Strict boolean type validation on upstream certification/bounds flags (kills R12 P2-02!)
    for bflag_k in ("certified_feasible", "bounds_consistent", "fwd_bounds_consistent"):
        bf_ok, bf_v = _strict_opt_bool(bp_raw, bflag_k)
        if not bf_ok:
            errors.append(f"invalid_nonbool_{bflag_k}")
        elif bf_v is False and bflag_k in ("certified_feasible", "bounds_consistent"):
            errors.append(f"upstream_{bflag_k}_false")

    raw_fwd = bp_raw.get("kernels")
    if not isinstance(raw_fwd, list):
        errors.append("missing_or_nonlist_fwd_kernels")
        fwd_ks: list[Any] = []
    else:
        fwd_ks = raw_fwd

    decl_n_fwd = bp_raw.get("n_kernels_fused")
    if decl_n_fwd is not None:
        if isinstance(decl_n_fwd, bool) or not isinstance(decl_n_fwd, int) or decl_n_fwd < 0:
            errors.append("invalid_declared_n_kernels_fused")
        elif len(fwd_ks) != decl_n_fwd:
            errors.append(f"fwd_kernel_count_mismatch(declared={decl_n_fwd}, actual={len(fwd_ks)})")

    decl_n_ops = bp_raw.get("n_ops_unfused")
    if decl_n_ops is not None and (isinstance(decl_n_ops, bool) or not isinstance(decl_n_ops, int) or decl_n_ops < 0):
        errors.append("invalid_declared_n_ops_unfused")
        decl_n_ops = None
    if all_dag_op_ids is not None and decl_n_ops is not None:
        if decl_n_ops < len(required_dag_op_ids or ()):
            errors.append(f"declared_n_ops_below_dag_work(declared={decl_n_ops}, required={len(required_dag_op_ids or ())})")
        if decl_n_ops > len(all_dag_op_ids):
            errors.append(f"declared_n_ops_exceeds_dag(declared={decl_n_ops}, dag={len(all_dag_op_ids)})")

    # Enforce explicit execution-scope phase allowlist & eval_mode consistency (including `eval` & `inference`; kills R10, R11 & R15 P2-03!)
    _fwd_phases = ("fwd", "forward", "eval", "inference", "forward_eval", "forward_train")
    _train_phases = ("fwd_bwd", "train", "training", "train_store", "train_fwd_bwd", "eval_mode_fwd_bwd")
    if "phase" in bp_raw and bp_raw.get("phase") is not None:
        raw_phase_chk = bp_raw.get("phase")
        if not isinstance(raw_phase_chk, str) or not raw_phase_chk.strip():
            errors.append(f"invalid_blueprint_phase({raw_phase_chk!r})")
        else:
            rp_low = raw_phase_chk.strip().lower()
            expected_phases = _train_phases if include_backward else _fwd_phases
            if rp_low not in expected_phases:
                errors.append(f"blueprint_phase_contradicts_scope({raw_phase_chk!r})")
            elif rp_low in ("eval", "inference", "forward_eval", "eval_mode_fwd_bwd") and not bool(eval_mode):
                errors.append(f"blueprint_phase_eval_mismatch({raw_phase_chk!r})")
            elif rp_low in ("forward_train", "train_fwd_bwd") and bool(eval_mode):
                errors.append(f"blueprint_phase_eval_mismatch({raw_phase_chk!r})")
    if "eval_mode" in bp_raw and bp_raw.get("eval_mode") is not None:
        if not isinstance(bp_raw.get("eval_mode"), bool):
            errors.append("invalid_nonbool_eval_mode")
        elif bp_raw.get("eval_mode") is not bool(eval_mode):
            errors.append(f"blueprint_eval_mode_contradicts_scope({bp_raw.get('eval_mode')!r}!=expected_{bool(eval_mode)})")

    # Extract validated eval-cached op IDs (strictly forbidden in non-eval or training mode; kills R10 P2-09!)
    covered_cache_ids: set[int] = set()
    eval_cache_valid = True
    raw_cached = bp_raw.get("eval_cached_subgraphs")
    if raw_cached is not None and not isinstance(raw_cached, list):
        eval_cache_valid = False
        errors.append("invalid_nonlist_eval_cached_subgraphs")
    elif isinstance(raw_cached, list) and len(raw_cached) > 0:
        if not eval_mode or include_backward:
            eval_cache_valid = False
            errors.append("eval_cached_subgraphs_forbidden_outside_eval_forward_mode")
        else:
            for sg_idx, sg in enumerate(raw_cached):
                if not isinstance(sg, dict) or len(sg) == 0:
                    eval_cache_valid = False
                    errors.append(f"invalid_eval_cached_subgraph[{sg_idx}]")
                    continue
                nids = sg.get("op_ids") if isinstance(sg.get("op_ids"), list) else sg.get("node_ids")
                if not isinstance(nids, list) or len(nids) == 0:
                    eval_cache_valid = False
                    errors.append(f"empty_eval_cached_op_ids[{sg_idx}]")
                    continue
                for nid in nids:
                    if isinstance(nid, bool) or not isinstance(nid, int) or nid < 0:
                        eval_cache_valid = False
                        errors.append(f"invalid_eval_cached_op_id[{sg_idx}]")
                        break
                    if all_dag_op_ids is not None and nid not in all_dag_op_ids:
                        eval_cache_valid = False
                        errors.append(f"eval_cached_op_id_not_in_dag({nid})")
                        break
                    if nid in covered_cache_ids:
                        eval_cache_valid = False
                        errors.append(f"duplicate_eval_cached_op_id({nid})")
                        break
                    covered_cache_ids.add(nid)

    seen_fwd_kids: set[str] = set()
    covered_fwd_ids: set[int] = set()
    fwd_kernel_lats: list[float] = []
    n_infeasible = 0
    for idx_k, kc in enumerate(fwd_ks):
        if not isinstance(kc, dict) or len(kc) == 0:
            errors.append(f"corrupt_or_empty_fwd_kernel_entry[{idx_k}]")
            continue
        kid = kc.get("kernel_id")
        if not isinstance(kid, str) or not kid.strip():
            errors.append(f"missing_fwd_kernel_id[{idx_k}]")
        else:
            kid_s = kid.strip()
            if kid_s in seen_fwd_kids:
                errors.append(f"duplicate_fwd_kernel_id({kid_s})")
            seen_fwd_kids.add(kid_s)
        if "infeasible" not in kc or not isinstance(kc["infeasible"], bool):
            errors.append(f"missing_or_nonbool_fwd_infeasible_flag[{idx_k}]")
        elif kc["infeasible"]:
            n_infeasible += 1
        k_lat = _validate_kernel_lat_entry(kc, idx_k, "fwd", errors)
        if k_lat is not None:
            fwd_kernel_lats.append(k_lat)
        # Require explicit non-empty disjoint op_ids binding on every forward kernel!
        k_op_ids = kc.get("op_ids")
        if not isinstance(k_op_ids, list) or len(k_op_ids) == 0:
            errors.append(f"missing_or_empty_fwd_kernel_op_ids[{idx_k}]")
        else:
            seen_local_oids: set[int] = set()
            for oid in k_op_ids:
                if isinstance(oid, bool) or not isinstance(oid, int) or oid < 0:
                    errors.append(f"invalid_fwd_kernel_op_id[{idx_k}]")
                    break
                if all_dag_op_ids is not None and oid not in all_dag_op_ids:
                    errors.append(f"fwd_kernel_op_id_not_in_dag({oid})")
                    break
                if oid in seen_local_oids or oid in covered_fwd_ids:
                    errors.append(f"duplicate_fwd_kernel_op_id({oid})")
                    break
                seen_local_oids.add(oid)
                covered_fwd_ids.add(oid)

    if eval_cache_valid and covered_cache_ids:
        overlap_ids = sorted(covered_fwd_ids & covered_cache_ids)
        if overlap_ids:
            errors.append(f"fwd_kernel_and_eval_cache_overlap({overlap_ids[:8]})")

    all_covered_ids = covered_fwd_ids | (covered_cache_ids if eval_cache_valid else set())
    if raw_dag_has_work:
        if len(fwd_ks) == 0:
            # Empty forward kernels ONLY allowed when eval hoist covers ALL required DAG ops by exact identity!
            if required_dag_op_ids is not None:
                hoist_ok = bool(
                    eval_mode
                    and not include_backward
                    and eval_cache_valid
                    and len(covered_cache_ids) > 0
                    and required_dag_op_ids.issubset(covered_cache_ids)
                )
            else:
                hoist_ok = bool(
                    eval_mode
                    and not include_backward
                    and eval_cache_valid
                    and decl_n_ops is not None
                    and decl_n_ops > 0
                    and len(covered_cache_ids) == decl_n_ops
                )
            if not hoist_ok:
                errors.append("empty_fwd_kernels_for_nonempty_dag")
        else:
            if required_dag_op_ids is not None:
                missing_ops = sorted(required_dag_op_ids - all_covered_ids)
                if missing_ops:
                    errors.append(f"uncovered_dag_op_ids({missing_ops[:8]})")
            elif decl_n_ops is None:
                # Without an external DAG, whole-plan completeness requires an explicit valid n_ops_unfused (kills R9 P1-06!)
                errors.append("missing_declared_n_ops_unfused_without_dag")
    # Unify declared `n_ops_unfused` vs actual covered op count across ALL paths (non-empty, full-cache, AND zero-work; kills R11 P1-06 & P2-03!)
    if decl_n_ops is not None and len(all_covered_ids) != decl_n_ops:
        errors.append(f"op_coverage_count_mismatch(covered={len(all_covered_ids)}, declared={decl_n_ops})")

    # Reject any explicitly supplied invalid forward cost field AND enforce required fused forward costs when work exists (kills R13 P1-03 & R14 P1-03/P2-01!)
    for _fc_k in (
        "T_fused_est_us_raw",
        "T_fused_est_us",
        "T_unfused_est_us_raw",
        "T_unfused_est_us",
        "HBM_fused_MB_raw",
        "HBM_fused_MB",
        "HBM_unfused_MB_raw",
        "HBM_unfused_MB",
    ):
        if _fc_k in bp_raw and bp_raw[_fc_k] is not None and _opt_finite_nonneg(bp_raw[_fc_k]) is None:
            errors.append(f"invalid_fwd_cost_field({_fc_k})")
    for _req_rk, _req_dk, _req_lbl in (
        ("T_fused_est_us_raw", "T_fused_est_us", "T_fused_est_us"),
        ("HBM_fused_MB_raw", "HBM_fused_MB", "HBM_fused_MB"),
    ):
        _has_req_d = (_req_rk in bp_raw and bp_raw[_req_rk] is not None) or (_req_dk in bp_raw and bp_raw[_req_dk] is not None)
        _val_req = _opt_finite_nonneg(_raw_first(bp_raw, _req_rk, _req_dk))
        if raw_dag_has_work or len(fwd_ks) > 0:
            if _val_req is None:
                errors.append(f"missing_or_null_raw_{_req_lbl}")
        elif _has_req_d and _val_req is None:
            errors.append(f"null_raw_with_display_{_req_lbl}")
    for _base_rk, _base_dk, _base_lbl in (
        ("T_fused_est_us_raw", "T_fused_est_us", "T_fused_est_us"),
        ("HBM_fused_MB_raw", "HBM_fused_MB", "HBM_fused_MB"),
        ("T_unfused_est_us_raw", "T_unfused_est_us", "T_unfused_est_us"),
        ("HBM_unfused_MB_raw", "HBM_unfused_MB", "HBM_unfused_MB"),
    ):
        if not _raw_disp_pair_consistent(bp_raw, _base_rk, _base_dk):
            errors.append(f"raw_display_fwd_cost_mismatch({_base_lbl})")
    for _base_rk, _base_dk, _base_lbl in (
        ("T_unfused_est_us_raw", "T_unfused_est_us", "T_unfused_est_us"),
        ("HBM_unfused_MB_raw", "HBM_unfused_MB", "HBM_unfused_MB"),
    ):
        if (_base_rk in bp_raw and bp_raw[_base_rk] is None) and (_base_dk in bp_raw and bp_raw[_base_dk] is not None):
            errors.append(f"null_raw_with_display_{_base_lbl}")

    bwd_ks: list[Any] = []
    seen_bwd_kids: set[str] = set()
    bwd_kernel_lats: list[float] = []
    if include_backward:
        raw_bwd = bp_raw.get("backward_kernels")
        if not isinstance(raw_bwd, list):
            errors.append("missing_or_nonlist_backward_kernels")
        else:
            bwd_ks = raw_bwd
            for idx_b, bk in enumerate(bwd_ks):
                if not isinstance(bk, dict) or len(bk) == 0:
                    errors.append(f"corrupt_or_empty_bwd_kernel_entry[{idx_b}]")
                    continue
                bkid = bk.get("kernel_id")
                if not isinstance(bkid, str) or not bkid.strip():
                    errors.append(f"missing_bwd_kernel_id[{idx_b}]")
                else:
                    bkid_s = bkid.strip()
                    if bkid_s in seen_bwd_kids or bkid_s in seen_fwd_kids:
                        errors.append(f"duplicate_bwd_kernel_id({bkid_s})")
                    seen_bwd_kids.add(bkid_s)
                if "infeasible" not in bk or not isinstance(bk["infeasible"], bool):
                    errors.append(f"missing_or_nonbool_bwd_infeasible_flag[{idx_b}]")
                elif bk["infeasible"]:
                    n_infeasible += 1
                bk_lat = _validate_kernel_lat_entry(bk, idx_b, "bwd", errors)
                if bk_lat is not None:
                    bwd_kernel_lats.append(bk_lat)

        # Forward phase total must contain every declared forward kernel latency! (Kills R15 P1-04!)
        fw_f_chk = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
        if fw_f_chk is not None and fwd_kernel_lats:
            max_fkl = max(fwd_kernel_lats)
            if not _is_bounds_consistent(fw_f_chk, max_fkl, has_work=(max_fkl > 0.0)):
                errors.append(f"fwd_total_below_single_kernel({fw_f_chk}<{max_fkl})")

        ts_raw = bp_raw.get("training_step_summary")
        if ts_raw is None:
            if raw_dag_has_work or len(bwd_ks) > 0:
                errors.append("missing_training_step_summary")
        elif not isinstance(ts_raw, dict):
            errors.append("invalid_non_dict_training_step_summary")
        if isinstance(ts_raw, dict):
            if (raw_dag_has_work or len(bwd_ks) > 0) and not _is_valid_training_step_summary(ts_raw):
                errors.append("incomplete_or_invalid_training_step_summary")
            if "n_fwd_kernels" in ts_raw:
                nf_ts = ts_raw["n_fwd_kernels"]
                if isinstance(nf_ts, bool) or not isinstance(nf_ts, int) or nf_ts != len(fwd_ks):
                    errors.append("training_summary_n_fwd_mismatch")
            if "n_bwd_kernels" in ts_raw:
                nb_ts = ts_raw["n_bwd_kernels"]
                if isinstance(nb_ts, bool) or not isinstance(nb_ts, int) or nb_ts != len(bwd_ks):
                    errors.append("training_summary_n_bwd_mismatch")
            # Validate ALL supplied backward timing fields UNCONDITIONALLY even when bwd_ks is non-empty! (Kills R14 P1-01!)
            bwd_t_vals: list[float] = []
            for bk_r, bk_d in (
                ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"),
                ("t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"),
                ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"),
                ("t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"),
            ):
                if bk_r in ts_raw and ts_raw[bk_r] is not None and _opt_finite_nonneg(ts_raw[bk_r]) is None:
                    errors.append(f"invalid_bwd_time_field({bk_r})")
                if bk_d in ts_raw and ts_raw[bk_d] is not None and _opt_finite_nonneg(ts_raw[bk_d]) is None:
                    errors.append(f"invalid_bwd_time_field({bk_d})")
                if (bk_r in ts_raw and ts_raw[bk_r] is None) and (bk_d in ts_raw and ts_raw[bk_d] is not None):
                    errors.append(f"null_raw_with_display_bwd_time({bk_r})")
                if not _raw_disp_pair_consistent(ts_raw, bk_r, bk_d):
                    errors.append(f"raw_display_bwd_time_mismatch({bk_r})")
                bv_any = _opt_finite_nonneg(_raw_first(ts_raw, bk_r, bk_d))
                if bv_any is not None:
                    bwd_t_vals.append(bv_any)
            if raw_dag_has_work and len(bwd_ks) > 0 and bwd_t_vals and not any(v > 0.0 for v in bwd_t_vals):
                errors.append("all_zero_bwd_times_with_nonempty_bwd_kernels")
            bwd_ov_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"))
            if raw_dag_has_work and len(bwd_ks) > 0 and (bwd_ov_req_v is None or bwd_ov_req_v <= 0.0):
                errors.append("zero_or_missing_bwd_overlapped_with_nonempty_bwd_kernels")
            if (not raw_dag_has_work) and any(v > 0.0 for v in bwd_t_vals):
                errors.append("nonzero_bwd_times_on_zero_work_blueprint")
            # Stage containment: training step time >= max(fwd, bwd) AND >= fwd + max(overlapped, dx_critical, max_bwd_kernel)! (Kills R15 P1-03/04 & R16 P1-01/02/03!)
            ts_f_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_step_fused_us_raw", "t_step_fused_us"))
            fw_f_v = fw_f_chk
            if fw_f_v is None:
                errors.append("missing_or_invalid_fwd_fused_time_for_training")
            elif ts_f_v is not None and not _is_bounds_consistent(ts_f_v, fw_f_v, has_work=(fw_f_v > 0.0)):
                errors.append(f"training_step_fused_below_fwd_fused({ts_f_v}<{fw_f_v})")
            if bwd_kernel_lats:
                max_bkl = max(bwd_kernel_lats)
                try:
                    sum_bkl: float | None = math.fsum(bwd_kernel_lats)
                except OverflowError:
                    sum_bkl = None
                    errors.append("bwd_kernels_sum_overflow")
                if sum_bkl is not None and not math.isfinite(sum_bkl):
                    sum_bkl = None
                    errors.append("bwd_kernels_sum_nonfinite")
                if bwd_ov_req_v is not None and not _is_bounds_consistent(bwd_ov_req_v, max_bkl, has_work=(max_bkl > 0.0)):
                    errors.append(f"bwd_overlapped_below_single_bwd_kernel({bwd_ov_req_v}<{max_bkl})")
                bwd_ser_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"))
                if bwd_ser_req_v is not None and sum_bkl is not None:
                    bser_raw_ok = bool(
                        ("t_bwd_fused_serial_us_raw" in ts_raw and ts_raw["t_bwd_fused_serial_us_raw"] is not None)
                        and all(_kernel_has_raw_lat(bk) for bk in bwd_ks if isinstance(bk, dict) and _validate_kernel_lat_entry(bk, 0, "bwd_s_chk", []) is not None)
                    )
                    if bser_raw_ok:
                        if not _is_bounds_consistent(bwd_ser_req_v, sum_bkl, has_work=(sum_bkl > 0.0)):
                            errors.append(f"bwd_serial_below_bwd_kernels_sum({bwd_ser_req_v}<{sum_bkl})")
                    else:
                        n_disp_ser = sum(
                            1
                            for bk in bwd_ks
                            if isinstance(bk, dict)
                            and _validate_kernel_lat_entry(bk, 0, "bwd_s_chk2", []) is not None
                            and not _kernel_has_raw_lat(bk)
                        ) + (0 if ("t_bwd_fused_serial_us_raw" in ts_raw and ts_raw["t_bwd_fused_serial_us_raw"] is not None) else 1)
                        disp_ser_tol = min(max(1e-3, 0.02 * sum_bkl), max(1e-3, 0.0051 * max(1, n_disp_ser))) if sum_bkl > 0.0 else 0.0
                        if (sum_bkl > 0.0 and bwd_ser_req_v <= 0.0) or ((bwd_ser_req_v + disp_ser_tol) < sum_bkl):
                            errors.append(f"bwd_serial_below_bwd_kernels_sum({bwd_ser_req_v}<{sum_bkl})")
                if ts_f_v is not None and not _is_bounds_consistent(ts_f_v, max_bkl, has_work=(max_bkl > 0.0)):
                    errors.append(f"training_step_fused_below_single_bwd_kernel({ts_f_v}<{max_bkl})")
            bwd_ser_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"))
            bwd_dx_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"))
            bwd_dw_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"))
            if bwd_ov_req_v is not None and bwd_dx_req_v is not None and not _is_bounds_consistent(bwd_ov_req_v, bwd_dx_req_v, has_work=(bwd_dx_req_v > 0.0)):
                errors.append(f"bwd_overlapped_below_dx_critical({bwd_ov_req_v}<{bwd_dx_req_v})")
            if bwd_ser_req_v is not None and bwd_ov_req_v is not None and not _is_bounds_consistent(bwd_ser_req_v, bwd_ov_req_v, has_work=(bwd_ov_req_v > 0.0)):
                errors.append(f"bwd_serial_below_bwd_overlapped({bwd_ser_req_v}<{bwd_ov_req_v})")
            if bwd_ser_req_v is not None and bwd_dx_req_v is not None and not _is_bounds_consistent(bwd_ser_req_v, bwd_dx_req_v, has_work=(bwd_dx_req_v > 0.0)):
                errors.append(f"bwd_serial_below_dx_critical({bwd_ser_req_v}<{bwd_dx_req_v})")
            if bwd_ser_req_v is not None and bwd_dw_req_v is not None and not _is_bounds_consistent(bwd_ser_req_v, bwd_dw_req_v, has_work=(bwd_dw_req_v > 0.0)):
                errors.append(f"bwd_serial_below_dw_parallel({bwd_ser_req_v}<{bwd_dw_req_v})")
            fw_is_raw = "T_fused_est_us_raw" in bp_raw and bp_raw["T_fused_est_us_raw"] is not None
            step_is_raw = "t_step_fused_us_raw" in ts_raw and ts_raw["t_step_fused_us_raw"] is not None
            bwd_seq_checks: list[tuple[float | None, bool, str]] = []
            for bwd_lb_rk, bwd_lb_dk, bwd_lb_nm in (
                ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us", "bwd_overlapped"),
                ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us", "bwd_dx_critical"),
            ):
                bwd_lb_v = _opt_finite_nonneg(_raw_first(ts_raw, bwd_lb_rk, bwd_lb_dk))
                b_raw_flag = bool(bwd_lb_rk in ts_raw and ts_raw[bwd_lb_rk] is not None)
                bwd_seq_checks.append((bwd_lb_v, b_raw_flag, bwd_lb_nm))
            raw_bwd_lats = [
                v for v in (
                    _validate_kernel_lat_entry(bk, 0, "bwd_chk", [])
                    for bk in bwd_ks
                    if isinstance(bk, dict) and _kernel_has_raw_lat(bk)
                )
                if v is not None
            ]
            if raw_bwd_lats:
                bwd_seq_checks.append((max(raw_bwd_lats), True, "max_bwd_kernel_raw"))
            if bwd_kernel_lats:
                max_bkl = max(bwd_kernel_lats)
                if (not raw_bwd_lats) or max_bkl > max(raw_bwd_lats):
                    bwd_seq_checks.append((max_bkl, False, "max_bwd_kernel"))
            for bwd_lb_v, bwd_lb_is_raw, bwd_lb_nm in bwd_seq_checks:
                if bwd_lb_v is not None and ts_f_v is not None:
                    if not _is_bounds_consistent(ts_f_v, bwd_lb_v, has_work=(bwd_lb_v > 0.0)):
                        errors.append(f"training_step_fused_below_{bwd_lb_nm}({ts_f_v}<{bwd_lb_v})")
                    elif fw_f_v is not None and (fw_f_v > 0.0 or bwd_lb_v > 0.0):
                        req_seq_sum = fw_f_v + bwd_lb_v
                        if not math.isfinite(req_seq_sum):
                            errors.append(f"training_step_required_seq_sum_overflow({fw_f_v}+{bwd_lb_v})")
                            continue
                        b_all_raw = fw_is_raw and step_is_raw and bwd_lb_is_raw
                        if b_all_raw:
                            seq_tol = min(1e-9 * max(1.0, req_seq_sum), 0.25 * min(fw_f_v, bwd_lb_v)) if (fw_f_v > 0.0 and bwd_lb_v > 0.0) else (1e-9 * max(1.0, req_seq_sum))
                        else:
                            disp_sum = (0.0 if fw_is_raw else fw_f_v) + (0.0 if bwd_lb_is_raw else bwd_lb_v) + (0.0 if step_is_raw else ts_f_v)
                            seq_tol = min(1e-3, 1e-3 * disp_sum)
                            if (not step_is_raw or (not fw_is_raw and not bwd_lb_is_raw)) and fw_f_v > 0.0 and bwd_lb_v > 0.0 and ts_f_v > fw_f_v and ts_f_v > bwd_lb_v:
                                seq_tol = max(seq_tol, 0.0101 if disp_sum >= 0.2 else (0.05 * disp_sum))
                            if (not fw_is_raw) and fw_f_v > 0.0:
                                seq_tol = min(seq_tol, 0.25 * fw_f_v)
                            if (not bwd_lb_is_raw) and bwd_lb_v > 0.0:
                                seq_tol = min(seq_tol, 0.25 * bwd_lb_v)
                        both_raw_fw_step = fw_is_raw and step_is_raw
                        both_raw_bwd_step = bwd_lb_is_raw and step_is_raw
                        if (
                            (ts_f_v < (req_seq_sum - seq_tol))
                            or (both_raw_fw_step and fw_f_v > 0.0 and bwd_lb_v > 0.0 and ts_f_v <= fw_f_v)
                            or (both_raw_bwd_step and fw_f_v > 0.0 and bwd_lb_v > 0.0 and ts_f_v <= bwd_lb_v)
                        ):
                            errors.append(f"training_step_fused_below_fwd_plus_{bwd_lb_nm}({ts_f_v}<{req_seq_sum})")
            ts_u_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_step_unfused_us_raw", "t_step_unfused_us"))
            has_fw_u_decl = ("T_unfused_est_us_raw" in bp_raw and bp_raw["T_unfused_est_us_raw"] is not None) or ("T_unfused_est_us" in bp_raw and bp_raw["T_unfused_est_us"] is not None)
            fw_u_v = _opt_finite_nonneg(_raw_first(bp_raw, "T_unfused_est_us_raw", "T_unfused_est_us"))
            if has_fw_u_decl and fw_u_v is None:
                errors.append("invalid_or_null_raw_fwd_unfused_time_for_training")
            elif ts_u_v is not None and fw_u_v is not None and not _is_bounds_consistent(ts_u_v, fw_u_v, has_work=(fw_u_v > 0.0)):
                errors.append(f"training_step_unfused_below_fwd_unfused({ts_u_v}<{fw_u_v})")
            ts_hbm_f = _opt_finite_nonneg(_raw_first(ts_raw, "total_hbm_fused_mb_raw", "total_hbm_fused_mb"))
            fw_hbm_f = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_fused_MB_raw", "HBM_fused_MB"))
            if fw_hbm_f is None:
                errors.append("missing_or_invalid_fwd_hbm_fused_for_training")
            elif ts_hbm_f is not None and not _is_bounds_consistent(ts_hbm_f, fw_hbm_f, has_work=(fw_hbm_f > 0.0)):
                errors.append(f"training_step_hbm_fused_below_fwd_hbm({ts_hbm_f}<{fw_hbm_f})")
            ts_hbm_u = _opt_finite_nonneg(_raw_first(ts_raw, "total_hbm_unfused_mb_raw", "total_hbm_unfused_mb"))
            has_fw_hbm_u_decl = ("HBM_unfused_MB_raw" in bp_raw and bp_raw["HBM_unfused_MB_raw"] is not None) or ("HBM_unfused_MB" in bp_raw and bp_raw["HBM_unfused_MB"] is not None)
            fw_hbm_u = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_unfused_MB_raw", "HBM_unfused_MB"))
            if has_fw_hbm_u_decl and fw_hbm_u is None:
                errors.append("invalid_or_null_raw_fwd_hbm_unfused_for_training")
            elif ts_hbm_u is not None and fw_hbm_u is not None and not _is_bounds_consistent(ts_hbm_u, fw_hbm_u, has_work=(fw_hbm_u > 0.0)):
                errors.append(f"training_step_hbm_unfused_below_fwd_hbm({ts_hbm_u}<{fw_hbm_u})")

        if raw_dag_has_work and len(bwd_ks) == 0:
            bwd_ov_raw = (
                _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"))
                if isinstance(ts_raw, dict)
                else None
            )
            any_pos_or_bad_bwd_t = False
            if isinstance(ts_raw, dict):
                for bk_r, bk_d in (
                    ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"),
                    ("t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"),
                    ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"),
                    ("t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"),
                ):
                    if bk_r in ts_raw:
                        bv_r = _opt_finite_nonneg(ts_raw[bk_r])
                        if bv_r is None or bv_r > 0.0:
                            any_pos_or_bad_bwd_t = True
                            break
                    if bk_d in ts_raw and ts_raw[bk_d] is not None:
                        bv_d = _opt_finite_nonneg(ts_raw[bk_d])
                        if bv_d is None or bv_d > 0.0:
                            any_pos_or_bad_bwd_t = True
                            break
            explicit_zero_bwd = bool(
                isinstance(ts_raw, dict)
                and not isinstance(ts_raw.get("n_bwd_kernels"), bool)
                and ts_raw.get("n_bwd_kernels") == 0
                and bwd_ov_raw == 0.0
                and not any_pos_or_bad_bwd_t
            )
            if not explicit_zero_bwd:
                errors.append("missing_backward_kernels_for_training_work")
    else:
        # Forward scope still checks per-kernel latency containment against T_fused_est_us! (Kills R15 P1-04!)
        fw_f_only = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
        if fw_f_only is not None and fwd_kernel_lats:
            max_fkl_o = max(fwd_kernel_lats)
            if not _is_bounds_consistent(fw_f_only, max_fkl_o, has_work=(max_fkl_o > 0.0)):
                errors.append(f"fwd_total_below_single_kernel({fw_f_only}<{max_fkl_o})")
        # Bidirectional scope consistency: forward-only request rejects non-empty backward kernels or training summary (kills R12 P1-04!)
        raw_bwd_fwd = bp_raw.get("backward_kernels")
        if raw_bwd_fwd is not None:
            if not isinstance(raw_bwd_fwd, list):
                errors.append("invalid_nonlist_backward_kernels_in_forward_scope")
            elif len(raw_bwd_fwd) > 0:
                errors.append("unexpected_backward_kernels_in_forward_scope")
                for bk_f in raw_bwd_fwd:
                    if isinstance(bk_f, dict) and bk_f.get("infeasible") is True:
                        n_infeasible += 1
        if bp_raw.get("training_step_summary") is not None:
            errors.append("unexpected_training_step_summary_in_forward_scope")

    manifest_complete = len(errors) == 0
    whole_plan_feasible = bool(
        bp_generated
        and bp_raw.get("status") in ("ok", "optimal", "feasible")
        and manifest_complete
        and n_infeasible == 0
    )
    return {
        "generated": True,
        "include_backward": bool(include_backward),
        "eval_mode": bool(eval_mode),
        "verified_required_op_ids": sorted(required_dag_op_ids) if required_dag_op_ids is not None else None,
        "verified_all_op_ids": sorted(all_dag_op_ids) if all_dag_op_ids is not None else None,
        "manifest_complete": manifest_complete,
        "completeness_errors": errors,
        "n_infeasible_kernels": n_infeasible,
        "whole_plan_feasible": whole_plan_feasible,
        "partial_only": bool(bp_generated and not whole_plan_feasible),
        "n_covered_ops": len(all_covered_ids),
        "fwd_kernels": fwd_ks,
        "bwd_kernels": bwd_ks,
    }


def _emit_triton_autotune_scaffold(
    gemm_plan: dict[str, Any],
    device: GPU,
    dtype: str,
    *,
    include_backward: bool = False,
) -> str:
    """Emit a safe, contract-matched `@triton.autotune` config list + IEEE FP32 parity/benchmark harness."""
    prob = gemm_plan["problem"]
    batch = int(prob["batch"])
    m, n, k = int(prob["M"]), int(prob["N"]), int(prob["K"])
    configs = gemm_plan.get("triton_autotune_configs") or []
    cfg_lines: list[str] = []
    for cfg in configs[:6]:
        bm = int(cfg["BLOCK_SIZE_M"])
        bn = int(cfg["BLOCK_SIZE_N"])
        bk = int(cfg["BLOCK_SIZE_K"])
        gm = int(cfg.get("GROUP_SIZE_M", 1))
        sk = int(cfg.get("SPLIT_K", 1))
        st = int(cfg.get("num_stages", 3))
        nw = int(cfg.get("num_warps", 4))
        cfg_lines.append(
            f"    triton.Config({{'BLOCK_SIZE_M': {bm}, 'BLOCK_SIZE_N': {bn}, 'BLOCK_SIZE_K': {bk}, "
            f"'GROUP_SIZE_M': {gm}, 'SPLIT_K': {sk}}}, num_stages={st}, num_warps={nw}),"
        )
    cfg_block = "\n".join(cfg_lines) if cfg_lines else "    # No feasible Triton config under device SMEM/reg cap"

    dt_low = str(dtype).strip().lower()
    dtype_map = {
        "bf16": ("torch.bfloat16", "2e-2", "2e-2"),
        "bfloat16": ("torch.bfloat16", "2e-2", "2e-2"),
        "fp16": ("torch.float16", "1e-2", "1e-2"),
        "float16": ("torch.float16", "1e-2", "1e-2"),
        "fp32": ("torch.float32", "1e-4", "1e-5"),
        "float32": ("torch.float32", "1e-4", "1e-5"),
        "tf32": ("torch.float32", "1e-2", "1e-2"),
    }
    if dt_low not in dtype_map:
        raise ValueError(f"Triton scaffold does not support dtype={dtype!r}; supported: {sorted(dtype_map)}")
    torch_dt, def_rtol, def_atol = dtype_map[dt_low]
    use_tf32_flag = "True" if dt_low == "tf32" else "False"

    ep_ops = list((gemm_plan.get("epilogue_fusion") or {}).get("ops") or ())
    ep_comment = f"# Epilogue candidates (implement in BOTH ref and custom_fn if fused): {_sanitize_comment_line(ep_ops)}\n" if ep_ops else ""
    phase_comment = (
        "# Scope: FORWARD GEMM parity/benchmark only; for training, run autograd backward gradcheck separately.\n"
        if include_backward
        else "# Scope: Forward GEMM kernel parity (against strict IEEE FP32 reference) and idle-GPU timing.\n"
    )
    shape_a = f"({batch}, {m}, {k})" if batch > 1 else f"({m}, {k})"
    shape_b = f"({batch}, {k}, {n})" if batch > 1 else f"({k}, {n})"
    ref_call = "torch.bmm(a, b)" if batch > 1 else "torch.matmul(a, b)"
    ref_call_views = "torch.bmm(a.view_as(a), b.view_as(b))" if batch > 1 else "torch.matmul(a.view_as(a), b.view_as(b))"
    ref_fp32_call = "torch.bmm(a.float(), b.float())" if batch > 1 else "torch.matmul(a.float(), b.float())"

    safe_tgt = _sanitize_comment_line(gemm_plan.get("target", "gemm"))
    safe_dev = _sanitize_comment_line(device.name)
    safe_arch = _sanitize_comment_line(gemm_plan.get("arch", device.arch))
    safe_isa = _sanitize_comment_line(gemm_plan.get("pipeline_isa_note", ""))

    return (
        f"# Proofline Narrowed Triton Autotune Space & Forward Verification Harness\n"
        f"# Target: {safe_tgt} A{shape_a} x B{shape_b} ({_sanitize_comment_line(dt_low)}) on {safe_dev} ({safe_arch})\n"
        f"# ISA: {safe_isa}\n"
        f"{phase_comment}"
        f"{ep_comment}"
        f"# Note: Compares custom_fn against strict IEEE FP32 reference (TF32 disabled for ref) before benchmarking.\n"
        f"import math\n"
        f"import torch\n"
        f"import triton\n\n"
        f"PROOFLINE_AUTOTUNE_CONFIGS = [\n"
        f"{cfg_block}\n"
        f"]\n\n"
        f"def verify_and_benchmark(custom_fn, rtol={def_rtol}, atol={def_atol}, seed=0, n_parity_trials=3):\n"
        f"    \"\"\"Verify forward numerical parity against strict IEEE FP32 PyTorch reference and benchmark on an idle GPU.\"\"\"\n"
        f"    if not torch.cuda.is_available():\n"
        f"        raise RuntimeError('Run parity/benchmark on target GPU')\n"
        f"    expected_output_dtype = {torch_dt}\n"
        f"    orig_tf32 = torch.backends.cuda.matmul.allow_tf32\n"
        f"    orig_prec = torch.get_float32_matmul_precision()\n"
        f"    try:\n"
        f"        with torch.autocast(device_type='cuda', enabled=False):\n"
        f"            for trial in range(max(1, int(n_parity_trials))):\n"
        f"                g = torch.Generator(device='cuda').manual_seed(int(seed) + trial)\n"
        f"                a = torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g)\n"
        f"                b = torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g)\n"
        f"                a_snap = a.detach().clone()\n"
        f"                b_snap = b.detach().clone()\n"
        f"                torch.backends.cuda.matmul.allow_tf32 = False\n"
        f"                torch.set_float32_matmul_precision('highest')\n"
        f"                ref_fp32 = {ref_fp32_call}\n"
        f"                torch.backends.cuda.matmul.allow_tf32 = {use_tf32_flag}\n"
        f"                torch.set_float32_matmul_precision('high' if {use_tf32_flag} else 'highest')\n"
        f"                out = custom_fn(a, b)\n"
        f"                if not (bool(torch.equal(a, a_snap)) and bool(torch.equal(b, b_snap))):\n"
        f"                    raise AssertionError('custom_fn mutated input tensors in-place during parity check')\n"
        f"                if out.dtype != expected_output_dtype:\n"
        f"                    raise AssertionError(f'Output dtype mismatch: {{out.dtype}} vs {{expected_output_dtype}}')\n"
        f"                if out.device != a.device:\n"
        f"                    raise AssertionError(f'Output device mismatch: {{out.device}} vs {{a.device}}')\n"
        f"                if out.shape != ref_fp32.shape:\n"
        f"                    raise AssertionError(f'Shape mismatch: {{out.shape}} vs {{ref_fp32.shape}}')\n"
        f"                if not bool(torch.isfinite(out).all()):\n"
        f"                    raise AssertionError('Non-finite output detected in custom_fn')\n"
        f"                torch.testing.assert_close(out.float(), ref_fp32, rtol=rtol, atol=atol)\n"
        f"            g_bench = torch.Generator(device='cuda').manual_seed(int(seed) + max(1, int(n_parity_trials)))\n"
        f"            a = torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g_bench)\n"
        f"            b = torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g_bench)\n"
        f"            a_bench_snap = a.detach().clone()\n"
        f"            b_bench_snap = b.detach().clone()\n"
        f"            t_ref = float(triton.testing.do_bench(lambda: {ref_call_views}))\n"
        f"            t_custom = float(triton.testing.do_bench(lambda: custom_fn(a.view_as(a), b.view_as(b))))\n"
        f"            if not (bool(torch.equal(a, a_bench_snap)) and bool(torch.equal(b, b_bench_snap))):\n"
        f"                raise AssertionError('custom_fn mutated input tensors in-place during benchmark')\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = False\n"
        f"            torch.set_float32_matmul_precision('highest')\n"
        f"            ref_bench_fp32 = {ref_fp32_call}\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = {use_tf32_flag}\n"
        f"            torch.set_float32_matmul_precision('high' if {use_tf32_flag} else 'highest')\n"
        f"            bench_out = custom_fn(a, b)\n"
        f"            bench_out_2 = custom_fn(a, b)\n"
        f"            _in_storage_ptrs = {{a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()}}\n"
        f"            if bench_out is bench_out_2 or bench_out.data_ptr() == bench_out_2.data_ptr() or bench_out.untyped_storage().data_ptr() == bench_out_2.untyped_storage().data_ptr():\n"
        f"                raise AssertionError('custom_fn returned cached/aliased tensor storage across consecutive calls')\n"
        f"            if bench_out.untyped_storage().data_ptr() in _in_storage_ptrs or bench_out_2.untyped_storage().data_ptr() in _in_storage_ptrs:\n"
        f"                raise AssertionError('custom_fn returned output aliasing input tensor storage')\n"
        f"            if not (bool(torch.equal(a, a_bench_snap)) and bool(torch.equal(b, b_bench_snap))):\n"
        f"                raise AssertionError('custom_fn mutated input tensors in-place during post-benchmark verification')\n"
        f"            for _bout in (bench_out, bench_out_2):\n"
        f"                if _bout.dtype != expected_output_dtype:\n"
        f"                    raise AssertionError(f'Benchmark output dtype mismatch: {{_bout.dtype}} vs {{expected_output_dtype}}')\n"
        f"                if _bout.device != a.device:\n"
        f"                    raise AssertionError(f'Benchmark output device mismatch: {{_bout.device}} vs {{a.device}}')\n"
        f"                if _bout.shape != ref_bench_fp32.shape:\n"
        f"                    raise AssertionError(f'Benchmark output shape mismatch: {{_bout.shape}} vs {{ref_bench_fp32.shape}}')\n"
        f"                if not bool(torch.isfinite(_bout).all()):\n"
        f"                    raise AssertionError('Non-finite output detected in custom_fn during benchmark')\n"
        f"                torch.testing.assert_close(_bout.float(), ref_bench_fp32, rtol=rtol, atol=atol)\n"
        f"            g_alt = torch.Generator(device='cuda').manual_seed(int(seed) + max(1, int(n_parity_trials)) + 1)\n"
        f"            a.copy_(torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g_alt))\n"
        f"            b.copy_(torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g_alt))\n"
        f"            a_alt_snap = a.detach().clone()\n"
        f"            b_alt_snap = b.detach().clone()\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = False\n"
        f"            torch.set_float32_matmul_precision('highest')\n"
        f"            ref_alt_fp32 = {ref_fp32_call}\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = {use_tf32_flag}\n"
        f"            torch.set_float32_matmul_precision('high' if {use_tf32_flag} else 'highest')\n"
        f"            alt_out = custom_fn(a, b)\n"
        f"            _prior_ptrs = _in_storage_ptrs | {{bench_out.untyped_storage().data_ptr(), bench_out_2.untyped_storage().data_ptr()}}\n"
        f"            if alt_out is bench_out or alt_out is bench_out_2 or alt_out.untyped_storage().data_ptr() in _prior_ptrs:\n"
        f"                raise AssertionError('custom_fn reused prior output or input tensor storage across alternate-input call')\n"
        f"            if not (bool(torch.equal(a, a_alt_snap)) and bool(torch.equal(b, b_alt_snap))):\n"
        f"                raise AssertionError('custom_fn mutated input tensors in-place during alternate-input verification')\n"
        f"            if alt_out.dtype != expected_output_dtype:\n"
        f"                raise AssertionError(f'Alternate output dtype mismatch: {{alt_out.dtype}} vs {{expected_output_dtype}}')\n"
        f"            if alt_out.device != a.device:\n"
        f"                raise AssertionError(f'Alternate output device mismatch: {{alt_out.device}} vs {{a.device}}')\n"
        f"            if alt_out.shape != ref_alt_fp32.shape:\n"
        f"                raise AssertionError(f'Alternate output shape mismatch: {{alt_out.shape}} vs {{ref_alt_fp32.shape}}')\n"
        f"            if not bool(torch.isfinite(alt_out).all()):\n"
        f"                raise AssertionError('Non-finite output detected in custom_fn on alternate input')\n"
        f"            torch.testing.assert_close(alt_out.float(), ref_alt_fp32, rtol=rtol, atol=atol)\n"
        f"        if not (math.isfinite(t_ref) and math.isfinite(t_custom) and t_ref > 0.0 and t_custom > 0.0):\n"
        f"            raise RuntimeError(f'Invalid non-positive or non-finite timing: ref={{t_ref}}, custom={{t_custom}}')\n"
        f"        return {{'scope': 'forward_only', 'ref_ms': t_ref, 'custom_ms': t_custom, 'speedup_x': t_ref / t_custom}}\n"
        f"    finally:\n"
        f"        torch.set_float32_matmul_precision(orig_prec)\n"
        f"        torch.backends.cuda.matmul.allow_tf32 = orig_tf32\n"
    )


@contextlib.contextmanager
def _aligned_eval_mode(model: nn.Module, eval_mode: bool) -> Iterator[None]:
    """Temporarily set uniform eval/train mode and restore EVERY submodule's `.training` flag non-recursively (handles shared modules!)."""
    orig_modes = [(subm, bool(subm.training)) for subm in model.modules()]
    try:
        model.train(not eval_mode)
        yield
    finally:
        # Assign `.training` directly per unique module so shared submodules (e.g. frozen BN) are never overwritten by another parent!
        for subm, orig_tr in orig_modes:
            subm.training = orig_tr


def optimize_module(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    dtype: str = "bf16",
    depth: str = "warp",
    top_k: int = 3,
    eval_mode: bool | None = None,
    include_backward: bool = False,
    recompute_policy: str = "auto",
    memory_budget_mb: float | None = None,
    max_regs_per_thread: int = 128,
    emit_triton: bool = False,
    use_z3: bool = False,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    inductor_code: str | None = None,
    trace_json: str | None = None,
    ncu_csv: str | None = None,
    sass_dump: str | None = None,
    inductor_cache: str | None = None,
    target_kernel_name: str | None = None,
    bench_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a layered, hardware-grounded low-level optimization plan for a PyTorch `nn.Module`."""
    d_norm = str(depth).strip().lower()
    if d_norm not in VALID_DEPTHS:
        raise ValueError(f"depth must be one of {VALID_DEPTHS}, got {depth!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0 or top_k > 20:
        raise ValueError(f"top_k must be an integer in [1, 20], got {top_k!r}")
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if eval_mode is None:
        eff_eval_mode = not include_backward
    else:
        if not isinstance(eval_mode, bool):
            raise ValueError(f"eval_mode must be a bool or None, got {eval_mode!r}")
        eff_eval_mode = eval_mode
    if not isinstance(emit_triton, bool):
        raise ValueError(f"emit_triton must be a bool, got {emit_triton!r}")
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    if isinstance(max_regs_per_thread, bool) or not isinstance(max_regs_per_thread, int) or max_regs_per_thread < 1 or max_regs_per_thread > 255:
        raise ValueError(f"max_regs_per_thread must be an integer in [1, 255], got {max_regs_per_thread!r}")
    if recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(f"recompute_policy must be one of ('auto', 'store_all', 'recompute_cheap'), got {recompute_policy!r}")
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
        if not include_backward:
            raise ValueError("memory_budget_mb requires include_backward=True")

    _parse_dtype(dtype)
    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    cap = get_arch_capability(device)
    d_rank = _DEPTH_RANK[d_norm]
    phase_scope = "fwd_bwd" if include_backward else "fwd"

    # 1. Graph & Layout layer under unified execution contract (preserves every submodule's exact `.training` flag end-to-end!)
    from .bench import build_workload_identity

    workload_identity = build_workload_identity(
        model,
        example_input,
        dtype=dtype,
        eval_mode=eff_eval_mode,
        phase_scope=phase_scope,
    )
    with _aligned_eval_mode(model, eff_eval_mode):
        m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype, eval_mode=eff_eval_mode)
        raw_dag: ComputeDAG = dag_from_torch_module(
            model, example_input, dtype=dtype, gpu=device, eval_mode=eff_eval_mode, enable_grad=include_backward
        )
        canon_dag, canon_stats = trace_canonical_dag(model, example_input, dtype=dtype, gpu=device, eval_mode=eff_eval_mode)
    ev_canon = evaluate_dag_bounds(canon_dag, device, phase="train_store" if include_backward else "forward")
    ev_canon_fwd = evaluate_dag_bounds(canon_dag, device, phase="forward") if include_backward else ev_canon
    layout_rep = analyze_dag_layouts(raw_dag, device)

    t_eager_fwd_us = _require_finite_nonneg(m_rep["T_eager_us"], "T_eager_us")
    t_stage_fwd_us = _require_finite_nonneg(m_rep["T_stage_fwd_us"], "T_stage_fwd_us")
    t_stage_train_us = _require_finite_nonneg(m_rep["T_stage_train_us"], "T_stage_train_us")
    t_canon_stage_us = _require_finite_nonneg(ev_canon["T_stage_floor_us"], "T_canon_stage_us")
    t_abs_floor_us = _require_finite_nonneg(ev_canon["T_abs_floor_us"], "T_abs_floor_us")
    t_fwd_abs_floor_us = _require_finite_nonneg(ev_canon_fwd["T_abs_floor_us"], "T_abs_floor_fwd_us")
    hbm_unfused_mb = _require_finite_nonneg(m_rep["Q_unfused_MB"], "Q_unfused_MB")
    hbm_fused_mb = _require_finite_nonneg(m_rep["Q_fused_MB"], "Q_fused_MB")
    # Fail closed on missing canonical stage HBM — NEVER cross-splice from `m_rep["Q_fused_MB"]`! (Fixes R3 P0!)
    if "Q_stage_MB" not in ev_canon or ev_canon["Q_stage_MB"] is None:
        raise ValueError("evaluate_dag_bounds did not return required canonical 'Q_stage_MB'")
    hbm_canon_stage_mb = _require_finite_nonneg(ev_canon["Q_stage_MB"], "Q_canon_stage_MB")

    # 2. Kernel layer: fusion blueprint + competitive dense-GEMM / exact 1x1-Conv schedule solver
    blueprint_summary: dict[str, Any] | None = None
    kernel_schedules: list[dict[str, Any]] = []
    schedule_assignments: list[dict[str, Any]] = []
    skipped_non_gemm_convs: list[dict[str, Any]] = []
    bp_raw: dict[str, Any] | None = None

    all_dag_op_ids = {int(n.id) for n in raw_dag.nodes}
    invalid_work_dag_op_ids: set[int] = set()
    required_dag_op_ids: set[int] = set()
    for nd_w in raw_dag.nodes:
        wf_v = _opt_finite_nonneg(getattr(nd_w, "W_fwd", None))
        qf_v = _opt_finite_nonneg(getattr(nd_w, "Q_fwd", None))
        if wf_v is None or qf_v is None:
            invalid_work_dag_op_ids.add(int(nd_w.id))
        elif wf_v > 0.0 or qf_v > 0.0:
            required_dag_op_ids.add(int(nd_w.id))
    raw_dag_has_work = (len(required_dag_op_ids) > 0) or (len(invalid_work_dag_op_ids) > 0)
    dag_work_valid = len(invalid_work_dag_op_ids) == 0
    bp_val_info: dict[str, Any] = _validate_blueprint_completeness(
        None,
        include_backward=include_backward,
        raw_dag_has_work=raw_dag_has_work,
        required_dag_op_ids=required_dag_op_ids,
        all_dag_op_ids=all_dag_op_ids,
        invalid_dag_op_ids=invalid_work_dag_op_ids,
    )

    if d_rank >= _DEPTH_RANK["kernel"]:
        with _aligned_eval_mode(model, eff_eval_mode):
            bp_raw = plan_fusion_blueprint(
                model,
                example_input,
                gpu=device,
                dtype=dtype,
                eval_mode=eff_eval_mode,
                include_backward=include_backward,
                recompute_policy=recompute_policy,
                memory_budget_mb=memory_budget_mb,
                max_regs_per_thread=max_regs_per_thread,
            )
        bp_val_info = _validate_blueprint_completeness(
            bp_raw,
            include_backward=include_backward,
            raw_dag_has_work=raw_dag_has_work,
            eval_mode=eff_eval_mode,
            required_dag_op_ids=required_dag_op_ids,
            all_dag_op_ids=all_dag_op_ids,
            invalid_dag_op_ids=invalid_work_dag_op_ids,
        )
        _bp_phase_raw = bp_raw.get("phase") if isinstance(bp_raw, dict) else None
        _bp_phase_eff = _bp_phase_raw if (isinstance(_bp_phase_raw, str) and _bp_phase_raw.strip()) else phase_scope
        _decl_n_ops_bp = bp_raw.get("n_ops_unfused") if isinstance(bp_raw, dict) else None
        # Persist externally verified covered-op count when external DAG proved completeness (kills R13 P1-05!)
        if _decl_n_ops_bp is None and bp_val_info["manifest_complete"]:
            _pub_n_ops_unfused: Any = int(bp_val_info.get("n_covered_ops", 0))
            _n_ops_source = "verified_from_dag"
        else:
            _pub_n_ops_unfused = _decl_n_ops_bp
            _n_ops_source = "declared" if _decl_n_ops_bp is not None else "missing"
        blueprint_summary = {
            "status": bp_raw.get("status") if isinstance(bp_raw, dict) else None,
            "phase": _bp_phase_eff,
            "eval_mode": bp_raw.get("eval_mode") if (isinstance(bp_raw, dict) and isinstance(bp_raw.get("eval_mode"), bool)) else eff_eval_mode,
            "trace_error": bp_raw.get("trace_error") if isinstance(bp_raw, dict) else None,
            "generated": bp_val_info["generated"],
            "manifest_complete": bp_val_info["manifest_complete"],
            "completeness_errors": bp_val_info["completeness_errors"],
            "partial_opportunities_only": bp_val_info["partial_only"],
            "n_infeasible_kernels": bp_val_info["n_infeasible_kernels"],
            "feasible": bp_val_info["whole_plan_feasible"],
            "n_ops_unfused": _pub_n_ops_unfused,
            "n_ops_unfused_source": _n_ops_source,
            "n_kernels_fused": bp_raw.get("n_kernels_fused") if isinstance(bp_raw, dict) else None,
            "HBM_unfused_MB": bp_raw.get("HBM_unfused_MB") if isinstance(bp_raw, dict) else None,
            **({"HBM_unfused_MB_raw": bp_raw.get("HBM_unfused_MB_raw")} if (isinstance(bp_raw, dict) and "HBM_unfused_MB_raw" in bp_raw) else {}),
            "HBM_fused_MB": bp_raw.get("HBM_fused_MB") if isinstance(bp_raw, dict) else None,
            **({"HBM_fused_MB_raw": bp_raw.get("HBM_fused_MB_raw")} if (isinstance(bp_raw, dict) and "HBM_fused_MB_raw" in bp_raw) else {}),
            "HBM_reduction_x": bp_raw.get("HBM_reduction_x") if isinstance(bp_raw, dict) else None,
            "T_unfused_est_us": bp_raw.get("T_unfused_est_us") if isinstance(bp_raw, dict) else None,
            **({"T_unfused_est_us_raw": bp_raw.get("T_unfused_est_us_raw")} if (isinstance(bp_raw, dict) and "T_unfused_est_us_raw" in bp_raw) else {}),
            "T_fused_est_us": bp_raw.get("T_fused_est_us") if isinstance(bp_raw, dict) else None,
            **({"T_fused_est_us_raw": bp_raw.get("T_fused_est_us_raw")} if (isinstance(bp_raw, dict) and "T_fused_est_us_raw" in bp_raw) else {}),
            "est_speedup_x": bp_raw.get("est_speedup_x") if (isinstance(bp_raw, dict) and bp_val_info["whole_plan_feasible"]) else None,
            "training_step_summary": (
                dict(bp_raw["training_step_summary"])
                if (isinstance(bp_raw, dict) and isinstance(bp_raw.get("training_step_summary"), dict))
                else (bp_raw.get("training_step_summary") if isinstance(bp_raw, dict) else None)
            ),
            "kernels": bp_raw.get("kernels", []) if isinstance(bp_raw, dict) else [],
            "backward_kernels": bp_raw.get("backward_kernels", []) if isinstance(bp_raw, dict) else [],
            "eval_cached_subgraphs": bp_raw.get("eval_cached_subgraphs", []) if isinstance(bp_raw, dict) else [],
            "warnings": bp_raw.get("warnings", []) if isinstance(bp_raw, dict) else [],
        }

        epilogue_map = _detect_gemm_epilogue_candidates(raw_dag)
        # Strictly filter to dense GEMM and exact 1x1 dense (groups==1, stride==1, padding==0, non-depthwise, non-transposed) Conv!
        eligible_gemm_nodes: list[tuple[Any, int, int, int, int]] = []

        def _is_all_int_val(raw_sp: Any, expected: int) -> bool:
            if isinstance(raw_sp, bool):
                return False
            if isinstance(raw_sp, int):
                return raw_sp == expected
            if isinstance(raw_sp, (tuple, list)) and len(raw_sp) > 0:
                return all(isinstance(v, int) and not isinstance(v, bool) and v == expected for v in raw_sp)
            return False

        for nd in raw_dag.nodes:
            if nd.kind == "gemm" and all(k in nd.attrs for k in ("m", "n", "k")):
                eligible_gemm_nodes.append(
                    (nd, int(nd.attrs.get("batch", 1)), int(nd.attrs["m"]), int(nd.attrs["n"]), int(nd.attrs["k"]))
                )
            elif nd.kind == "conv":
                req_dims = ("batch", "h_out", "w_out", "c_out", "c_in")
                missing_dims = [k for k in req_dims if k not in nd.attrs or isinstance(nd.attrs.get(k), bool) or not isinstance(nd.attrs.get(k), int)]
                raw_groups = nd.attrs.get("groups")
                raw_kh = nd.attrs.get("kh")
                raw_kw = nd.attrs.get("kw")
                raw_stride = nd.attrs.get("stride")
                raw_padding = nd.attrs.get("padding")
                is_dw = nd.attrs.get("is_depthwise")
                is_tr = nd.attrs.get("transposed")
                exact_1x1_dense = (
                    not missing_dims
                    and isinstance(raw_groups, int) and not isinstance(raw_groups, bool) and raw_groups == 1
                    and isinstance(raw_kh, int) and not isinstance(raw_kh, bool) and raw_kh == 1
                    and isinstance(raw_kw, int) and not isinstance(raw_kw, bool) and raw_kw == 1
                    and _is_all_int_val(raw_stride, 1)
                    and _is_all_int_val(raw_padding, 0)
                    and is_dw is False
                    and is_tr is False
                )
                if exact_1x1_dense:
                    m_v = int(nd.attrs["batch"]) * int(nd.attrs["h_out"]) * int(nd.attrs["w_out"])
                    n_v = int(nd.attrs["c_out"])
                    k_v = int(nd.attrs["c_in"])
                    eligible_gemm_nodes.append((nd, 1, m_v, n_v, k_v))
                else:
                    missing_f = missing_dims + [
                        k for k, v in (
                            ("groups", raw_groups),
                            ("kh", raw_kh),
                            ("kw", raw_kw),
                            ("stride", raw_stride),
                            ("padding", raw_padding),
                            ("is_depthwise", is_dw),
                            ("transposed", is_tr),
                        )
                        if v is None
                    ]
                    skipped_non_gemm_convs.append(
                        {
                            "node_id": nd.id,
                            "op": nd.name,
                            "groups": raw_groups,
                            "kernel_size": [raw_kh, raw_kw],
                            "stride": raw_stride,
                            "padding": raw_padding,
                            "is_depthwise": is_dw,
                            "transposed": is_tr,
                            "missing_metadata": missing_f,
                            "reason": (
                                f"Incomplete conv metadata (missing: {', '.join(missing_f)})."
                                if missing_f
                                else "Strided/padded, grouped/depthwise, transposed, or spatial k>1 conv is not modeled as direct 1x1 dense GEMM."
                            ),
                        }
                    )

        def _valid_w_fwd(node_obj: Any) -> float:
            w = _opt_finite_nonneg(getattr(node_obj, "W_fwd", None))
            return w if w is not None else 0.0

        invalid_w_fwd_nodes = sum(1 for item in eligible_gemm_nodes if _opt_finite_nonneg(getattr(item[0], "W_fwd", None)) is None)
        eligible_gemm_nodes.sort(key=lambda item: _valid_w_fwd(item[0]), reverse=True)
        schedule_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        # Scale-normalized FLOP summation prevents overflow when sum(W_fwd) > 1.8e308!
        max_gemm_w = max((_valid_w_fwd(item[0]) for item in eligible_gemm_nodes), default=0.0)
        tot_gemm_flops_norm = math.fsum((_valid_w_fwd(item[0]) / max_gemm_w) for item in eligible_gemm_nodes) if max_gemm_w > 0.0 else 0.0
        covered_flops_norm = 0.0
        feasible_assigned_nodes = 0
        attempted_assigned_nodes = 0
        attempted_shape_dims: set[tuple[int, int, int, int]] = set()
        feasible_shape_dims: set[tuple[int, int, int, int]] = set()

        for nd, b_v, m_v, n_v, k_v in eligible_gemm_nodes:
            eps = tuple(epilogue_map.get(nd.id, ()))
            sig = (b_v, m_v, n_v, k_v, eps)
            if sig not in schedule_cache:
                if len(schedule_cache) >= 6:
                    continue
                sched = solve_gemm_schedule(
                    m_v, n_v, k_v,
                    batch=b_v,
                    dtype=dtype,
                    device=device,
                    epilogue_ops=eps,
                    top_k=top_k,
                    target_name=f"{nd.name}(id={nd.id})",
                    max_regs_per_thread=max_regs_per_thread,
                )
                sched["node_id"] = nd.id
                sched["instance_node_ids"] = [nd.id]
                sched["instance_count"] = 1
                schedule_cache[sig] = sched
                kernel_schedules.append(sched)
            else:
                schedule_cache[sig]["instance_node_ids"].append(nd.id)
                schedule_cache[sig]["instance_count"] += 1
            best_s = schedule_cache[sig].get("best_schedule")
            attempted_assigned_nodes += 1
            attempted_shape_dims.add((b_v, m_v, n_v, k_v))
            if best_s is not None:
                feasible_assigned_nodes += 1
                feasible_shape_dims.add((b_v, m_v, n_v, k_v))
                if max_gemm_w > 0.0:
                    covered_flops_norm += _valid_w_fwd(nd) / max_gemm_w
            schedule_assignments.append(
                {
                    "node_id": nd.id,
                    "op": nd.name,
                    "shape_signature": [b_v, m_v, n_v, k_v],
                    "feasible": bool(best_s is not None),
                    "best_schedule_kind": best_s["schedule_kind"] if best_s else None,
                    "est_effective_us": best_s["est_effective_us"] if best_s else None,
                    "split_k_workspace_mib": best_s["split_k_workspace_mib"] if best_s else None,
                }
            )

        feasible_unique_sigs = sum(1 for ks in kernel_schedules if ks.get("best_schedule") is not None)
        gemm_coverage_info = {
            "total_eligible_gemm_nodes": len(eligible_gemm_nodes),
            "attempted_unique_shapes": len(attempted_shape_dims),
            "feasible_unique_shapes": len(feasible_shape_dims),
            "attempted_unique_schedule_signatures": len(kernel_schedules),
            "feasible_unique_schedule_signatures": feasible_unique_sigs,
            "unique_shapes_solved": len(feasible_shape_dims),
            "attempted_gemm_nodes": attempted_assigned_nodes,
            "assigned_gemm_nodes": feasible_assigned_nodes,
            "feasible_assigned_gemm_nodes": feasible_assigned_nodes,
            "invalid_w_fwd_nodes": invalid_w_fwd_nodes,
            "flops_coverage_pct": (
                None
                if invalid_w_fwd_nodes > 0
                else (
                    round((covered_flops_norm / tot_gemm_flops_norm) * 100.0, 1)
                    if (tot_gemm_flops_norm > 0.0 and math.isfinite(covered_flops_norm / tot_gemm_flops_norm))
                    else (100.0 if not eligible_gemm_nodes else 0.0)
                )
            ),
            "skipped_non_gemm_convs": skipped_non_gemm_convs,
        }

        # Auto-solve non-GEMM hotspots present in DAG: SDPA/Attention and exact forward Norm/Softmax reductions
        attn_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        attn_schedules: list[dict[str, Any]] = []
        red_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        red_schedules: list[dict[str, Any]] = []
        skipped_non_gemm_ops: list[dict[str, Any]] = []
        for nd in raw_dag.nodes:
            attrs = nd.attrs or {}
            if nd.kind == "sdpa":
                raw_has_mask = attrs.get("has_attn_mask")
                if raw_has_mask is not False:
                    skipped_non_gemm_ops.append(
                        {
                            "node_id": nd.id,
                            "op": nd.name,
                            "reason": (
                                "custom_attn_mask_not_modeled_in_standard_flash_solver"
                                if raw_has_mask is True
                                else "unknown_or_invalid_attn_mask_metadata"
                            ),
                        }
                    )
                    continue
                if "dropout_p" not in attrs:
                    skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "unknown_sdpa_dropout_metadata"})
                    continue
                drop_p = _opt_finite_nonneg(attrs.get("dropout_p"))
                if drop_p is None or drop_p != 0.0:
                    skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": f"sdpa_dropout_nonzero_or_invalid({attrs.get('dropout_p')!r})"})
                    continue
                req_keys = ("batch", "h_q", "n_q", "n_kv", "d_qk")
                if not all(k in attrs and isinstance(attrs[k], int) and not isinstance(attrs[k], bool) and attrs[k] > 0 for k in req_keys):
                    skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "incomplete_sdpa_shape_metadata"})
                    continue
                raw_hkv = attrs.get("inferred_h_kv") if attrs.get("inferred_h_kv") is not None else attrs.get("h_kv")
                raw_dv = attrs.get("d_v")
                raw_causal = attrs.get("is_causal")
                if (
                    raw_hkv is None or isinstance(raw_hkv, bool) or not isinstance(raw_hkv, int) or raw_hkv <= 0
                    or raw_dv is None or isinstance(raw_dv, bool) or not isinstance(raw_dv, int) or raw_dv <= 0
                    or not isinstance(raw_causal, bool)
                ):
                    skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "incomplete_sdpa_kv_or_causal_metadata"})
                    continue
                b_a, hq_a, hkv_a = int(attrs["batch"]), int(attrs["h_q"]), int(raw_hkv)
                nq_a, nkv_a, dqk_a, dv_a = int(attrs["n_q"]), int(attrs["n_kv"]), int(attrs["d_qk"]), int(raw_dv)
                if hq_a % hkv_a != 0:
                    skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": f"indivisible_gqa_heads(hq={hq_a},hkv={hkv_a})"})
                    continue
                sig_a = (b_a, hq_a, hkv_a, nq_a, nkv_a, dqk_a, dv_a, raw_causal, False, 0.0)
                if sig_a in attn_cache:
                    attn_cache[sig_a]["instance_node_ids"].append(nd.id)
                    attn_cache[sig_a]["instance_count"] += 1
                elif len(attn_schedules) < 4:
                    sched_a = solve_attention_schedule(
                        batch=b_a,
                        num_q_heads=hq_a,
                        num_kv_heads=hkv_a,
                        q_len=nq_a,
                        kv_len=nkv_a,
                        head_dim=dqk_a,
                        v_head_dim=dv_a,
                        causal=raw_causal,
                        dtype=dtype,
                        device=device,
                        top_k=top_k,
                        max_regs_per_thread=max_regs_per_thread,
                        target_name=f"{nd.name}(id={nd.id})",
                    )
                    sched_a["node_id"] = nd.id
                    sched_a["instance_node_ids"] = [nd.id]
                    sched_a["instance_count"] = 1
                    attn_cache[sig_a] = sched_a
                    attn_schedules.append(sched_a)
                else:
                    skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "exceeded_unique_attention_cap"})
            else:
                nm_low = nd.name.lower()
                red_kind: str | None = None
                if nm_low in _EXACT_RMSNORM_OPS:
                    red_kind = "rmsnorm"
                elif nm_low in _EXACT_LAYERNORM_OPS:
                    red_kind = "layernorm"
                elif nm_low in _EXACT_SOFTMAX_OPS:
                    if attrs.get("is_last_dim") is not True:
                        skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "non_last_dim_or_unknown_softmax_axis"})
                        continue
                    red_kind = "softmax"
                if red_kind is not None:
                    out_sh = attrs.get("out_shape") or (attrs.get("in_shapes") or (None,))[0]
                    if not isinstance(out_sh, (tuple, list)) or len(out_sh) < 1:
                        skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "missing_tensor_shape"})
                        continue
                    dims_int = [int(d) for d in out_sh]
                    if any(d <= 0 for d in dims_int):
                        skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "non_positive_tensor_dim"})
                        continue
                    if red_kind in ("rmsnorm", "layernorm"):
                        norm_sh = attrs.get("normalized_shape")
                        if not isinstance(norm_sh, (tuple, list)) or len(norm_sh) < 1 or len(norm_sh) > len(dims_int):
                            skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "missing_normalized_shape_metadata"})
                            continue
                        norm_dims = [int(d) for d in norm_sh]
                        if dims_int[-len(norm_dims):] != norm_dims:
                            skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "normalized_shape_mismatch"})
                            continue
                        h_dim = 1
                        for d_v in norm_dims:
                            h_dim *= d_v
                        n_rows = 1
                        for d_v in dims_int[:-len(norm_dims)]:
                            n_rows *= d_v
                    else:
                        h_dim = dims_int[-1]
                        n_rows = 1
                        for d_v in dims_int[:-1]:
                            n_rows *= d_v
                    sig_r = (red_kind, n_rows, h_dim)
                    if sig_r in red_cache:
                        red_cache[sig_r]["instance_node_ids"].append(nd.id)
                        red_cache[sig_r]["instance_count"] += 1
                    elif len(red_schedules) < 4:
                        sched_r = solve_fused_reduction_schedule(
                            num_rows=n_rows,
                            hidden_dim=h_dim,
                            op_kind=red_kind,
                            dtype=dtype,
                            device=device,
                            top_k=top_k,
                            max_regs_per_thread=max_regs_per_thread,
                            target_name=f"{nd.name}(id={nd.id})",
                        )
                        sched_r["node_id"] = nd.id
                        sched_r["instance_node_ids"] = [nd.id]
                        sched_r["instance_count"] = 1
                        red_cache[sig_r] = sched_r
                        red_schedules.append(sched_r)
                    else:
                        skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "exceeded_unique_reduction_cap"})
        non_gemm_schedules: dict[str, Any] | None = {
            "attention": attn_schedules,
            "reduction": red_schedules,
            "skipped_non_gemm_ops": skipped_non_gemm_ops,
        }
    else:
        gemm_coverage_info = None
        non_gemm_schedules = None

    # 3. External evidence audits (always stored at top-level `external_evidence` regardless of depth — Fixes P2-06 & P2-10!)
    ptx_perf_rep: dict[str, Any] | None = None
    ptxas_rep: dict[str, Any] | None = None
    inductor_rep: dict[str, Any] | None = None
    trace_rep: dict[str, Any] | None = None

    if ptx_source is not None:
        from .ptx_perf import audit_ptx_performance

        ptx_perf_rep = audit_ptx_performance(ptx_source, device=device, ptxas_log=ptxas_log)
        ptxas_rep = ptx_perf_rep.get("ptxas_compiled")
    elif ptxas_log is not None:
        from .ptx_perf import parse_ptxas_log

        ptxas_rep = parse_ptxas_log(ptxas_log, device=device)

    if inductor_code is not None:
        from .ecosystem import analyze_inductor_gap

        with _aligned_eval_mode(model, eff_eval_mode):
            inductor_rep = analyze_inductor_gap(model, example_input, inductor_code, gpu=device, dtype=dtype)

    if trace_json is not None:
        from .recurrent_and_gap import attribute_from_profiler_trace

        with _aligned_eval_mode(model, eff_eval_mode):
            trace_rep = attribute_from_profiler_trace(trace_json, model=model, example_input=example_input, gpu=device, dtype=dtype)

    # Full prediction snapshot passed to hardware reconciliation (includes GEMM + non-GEMM schedules + device/arch!)
    hw_rec_rep: dict[str, Any] | None = None
    if any(x is not None for x in (ncu_csv, sass_dump, inductor_cache)):
        from .hw_evidence import reconcile_hardware_evidence

        pred_snapshot = {
            "model": raw_dag.name,
            "device": device.name,
            "arch": cap.arch,
            "dtype": dtype,
            "kernel_schedules": kernel_schedules,
            "non_gemm_schedules": non_gemm_schedules,
            "layout_analysis": layout_rep,
        }
        hw_rec_rep = reconcile_hardware_evidence(
            pred_snapshot,
            ncu_csv=ncu_csv,
            sass_dump=sass_dump,
            inductor_cache=inductor_cache,
            ptxas_log=ptxas_rep,
            device=device,
            target_kernel_name=target_kernel_name,
        )

    bench_val_info: dict[str, Any] | None = None
    paired_ev = "UNMEASURED"
    if bench_report is not None:
        from .bench import validate_bench_report

        b_ok, b_tier, b_reason = validate_bench_report(
            bench_report,
            expected_device=device.name,
            expected_dtype=dtype,
            expected_workload=workload_identity,
            require_workload_binding=True,
        )
        paired_ev = b_tier if b_ok else ("UNMATCHED_WORKLOAD" if b_tier == "UNMATCHED_WORKLOAD" else "UNMEASURED")
        bench_val_info = {"valid": b_ok, "derived_evidence_tier": paired_ev, "reason": b_reason}

    external_evidence = {
        "ptx_performance_audit": ptx_perf_rep,
        "ptxas_compiled_audit": ptxas_rep,
        "inductor_gap_audit": inductor_rep,
        "profiler_trace_audit": trace_rep,
        "hardware_reconciliation": hw_rec_rep,
        "paired_benchmark": bench_report if isinstance(bench_report, dict) else None,
        "paired_benchmark_validation": bench_val_info,
    }

    # 4. Warp & SMEM layer: coalescing, swizzle, verified register cliffs, Little's Law & bound Z3 certificate
    warp_summary: dict[str, Any] | None = None
    z3_schedule_cert: dict[str, Any] | None = None
    if d_rank >= _DEPTH_RANK["warp"]:
        reg_cliffs: list[dict[str, Any]] = []
        hiding_alerts: list[dict[str, Any]] = []
        swizzle_contracts: list[dict[str, Any]] = []
        for ks in kernel_schedules:
            best = ks.get("best_schedule")
            if not best:
                continue
            swizzle_contracts.append(
                {
                    "target": ks["target"],
                    "tile": [best["BLOCK_M"], best["BLOCK_N"], best["BLOCK_K"]],
                    "smem_swizzle": best["smem_swizzle"],
                    "staged_smem_kb": best["staged_smem_kb"],
                    "smem_limit_per_cta_kb": best["smem_limit_per_cta_kb"],
                    "xor_swizzle_conflict_free": best["smem_bank_audit"]["xor_swizzle_conflict_free"],
                }
            )
            if best.get("next_reg_cliff_down") is not None and best.get("occupancy_limiter") == "registers":
                reg_cliffs.append(
                    {
                        "target": ks["target"],
                        "est_regs": best["est_regs_per_thread"],
                        "drop_to_regs": best["next_reg_cliff_down"],
                        "current_occupancy_pct": best["occupancy_pct"],
                        "action": (
                            f"If compiled regs match estimate (~{best['est_regs_per_thread']}) and SMEM/warp caps stay unchanged, "
                            f"cutting to <= {best['next_reg_cliff_down']} regs/thread unlocks +1 resident CTA/SM on {cap.arch}."
                        ),
                    }
                )
            if best.get("meets_estimated_inflight_requirement") is False:
                hiding_alerts.append(
                    {
                        "target": ks["target"],
                        "hiding_ratio": best["littles_law_hiding_ratio"],
                        "action": "Consider increasing `num_stages` or active CTAs/SM if SMEM budget allows (re-check occupancy).",
                    }
                )
        if use_z3 and kernel_schedules:
            ks0 = next((ks for ks in kernel_schedules if ks.get("best_schedule") is not None), kernel_schedules[0])
            p0 = ks0["problem"]
            best0 = ks0.get("best_schedule")
            z3_raw = prove_schedule_z3(
                p0["M"], p0["N"], p0["K"], device,
                batch=p0["batch"], dtype=p0["dtype"], max_regs_per_thread=max_regs_per_thread,
            )
            z3_schedule_cert = {
                **z3_raw,
                "bound_target": ks0["target"],
                "bound_node_id": ks0.get("node_id"),
                "scope": "discrete_candidate_space_feasibility",
                "matches_best_schedule": bool(
                    best0 is not None
                    and z3_raw.get("witness_schedule") is not None
                    and best0.get("triton_config") is not None
                    and z3_raw.get("witness_schedule") == best0.get("triton_config")
                ),
            }
        warp_summary = {
            "warp_size": cap.warp_size,
            "max_warps_per_sm": cap.max_warps_per_sm,
            "smem_limit_per_cta_kb": cap.max_smem_per_cta_kb,
            "smem_limit_per_sm_kb": float(device.smem_per_sm_kb),
            "coalescing_hotspots": layout_rep["coalescing_hotspots"],
            "alignment_issues": layout_rep["alignment_issues"],
            "smem_swizzle_contracts": swizzle_contracts,
            "register_cliff_opportunities": reg_cliffs,
            "latency_hiding_alerts": hiding_alerts,
            "z3_schedule_certificate": z3_schedule_cert,
        }

    # 5. Instruction layer
    instruction_summary: dict[str, Any] | None = None
    if d_rank >= _DEPTH_RANK["instruction"]:
        mma_isa, am, an, ak = cap.mma_atom(dtype)
        instruction_summary = {
            "arch": cap.arch,
            "native_mma_instruction": mma_isa,
            "native_mma_atom": [am, an, ak],
            "has_tma": cap.has_tma,
            "has_wgmma": cap.has_wgmma,
            "has_tcgen05": cap.has_tcgen05,
            "has_tmem": cap.has_tmem,
            "has_setmaxnreg": cap.has_setmaxnreg,
            "fp16_accum_peak_mult": cap.fp16_accum_peak_mult,
            "pipeline_isa_note": recommend_async_pipeline_note(device, 3 if (cap.has_cp_async or cap.has_tma) else 2),
            "numerical_contracts": [
                {"target": ks["target"], **ks["numerical_contract"]}
                for ks in kernel_schedules[:4]
            ],
            **external_evidence,
        }

    # 5b. Inter-Kernel Boundary Tax & Persistent Megakernel Analysis (strictly eval-mode forward inference ONLY!)
    if eff_eval_mode and not include_backward:
        megakernel_rep: dict[str, Any] = dict(
            analyze_inter_kernel_boundaries(
                canon_dag,
                device,
                dtype=dtype,
                blueprint=bp_raw if bp_val_info["whole_plan_feasible"] else None,
                t_abs_floor_us=t_abs_floor_us,
                max_regs_per_thread=max_regs_per_thread,
            )
        )
    else:
        excl_regime = "training_scope_excluded" if include_backward else "train_mode_forward_excluded"
        excl_reason = (
            "persistent_megakernel_analysis_is_forward_inference_only"
            if include_backward
            else "persistent_megakernel_analysis_requires_eval_mode_inference"
        )
        megakernel_rep = {
            "applicable": False,
            "model": raw_dag.name,
            "device": device.name,
            "arch": cap.arch,
            "dtype": dtype,
            "n_stages": len(canon_dag.nodes),
            "n_boundaries": max(0, len(canon_dag.nodes) - 1),
            "n_dep_boundaries": 0,
            "megakernel_feasible": False,
            "certified_megakernel_feasible": False,
            "certified_bounds_consistent": False,
            "certified_speedup_vs_seq_graph_x": None,
            "regime": excl_regime,
            "infeasibility_reasons": [excl_reason],
            "recommendation": "Persistent megakernel boundary analysis applies strictly to eval-mode forward inference (eval_mode=True, include_backward=False).",
            "evidence_tier": "UNAVAILABLE",
        }

    # 6. Internally Consistent Counterfactual Plan Comparison (ZERO chimeric splicing, ZERO phase-scope mixing!)
    # Reuses the single shared `_validate_blueprint_completeness` verdict (`bp_val_info`)!
    bp_generated_p = bp_val_info["generated"]
    bp_ok_for_plan = bp_val_info["whole_plan_feasible"]
    n_bp_infeasible_p = bp_val_info["n_infeasible_kernels"]
    ts_raw = bp_raw.get("training_step_summary") if (bp_generated_p and isinstance(bp_raw, dict)) else None
    # Training baseline requires manifest-complete blueprint + canonical training_step_summary (kills R9 P1-04 & P1-08!)
    ts_valid = bool(bp_val_info["manifest_complete"] and _is_valid_training_step_summary(ts_raw))
    budget_requested = bool(include_backward and memory_budget_mb is not None)
    is_baseline_proxy = False
    p0_saved_act_mb: float | None = None
    p3_budget_status_override: str | None = None

    # Shared strict budget audit across caller, top-level blueprint, & training_step_summary for BOTH candidate & baseline (kills R15 P1-01 & P1-02!)
    bud_res_opt = _audit_blueprint_budgets(
        bp_raw,
        ts_raw,
        caller_budget_mb=(float(memory_budget_mb) if budget_requested else None),
        include_backward=include_backward,
    )
    up_bud_raw_val = bud_res_opt["upstream_budget_raw"]
    up_bud_present = bool(bud_res_opt["upstream_budget_present"])
    up_bud_contradiction = bool(bud_res_opt["upstream_budget_contradiction"])
    up_has_any_bud = bool(isinstance(bp_raw, dict) and (up_bud_present or up_bud_contradiction or (isinstance(ts_raw, dict) and ts_raw.get("memory_budget_mb") is not None)))
    effective_budget_active = bool(budget_requested or up_has_any_bud)
    budget_evaluated = bool(effective_budget_active and ts_valid)
    if include_backward and ts_valid:
        assert isinstance(ts_raw, dict)
        # Raw-first extraction BEFORE certification & Pareto ranking (kills R10 P1-03 & P2-03!)
        p0_us = _require_finite_nonneg(_raw_first(ts_raw, "t_step_unfused_us_raw", "t_step_unfused_us"), "t_step_unfused_us")
        p0_hbm = _require_finite_nonneg(_raw_first(ts_raw, "total_hbm_unfused_mb_raw", "total_hbm_unfused_mb"), "total_hbm_unfused_mb")
        p2_us = _require_finite_nonneg(t_canon_stage_us, "t_canon_stage_train_us")
        p2_hbm = _require_finite_nonneg(hbm_canon_stage_mb, "hbm_canon_train_mb")
        p3_us = _require_finite_nonneg(_raw_first(ts_raw, "t_step_fused_us_raw", "t_step_fused_us"), "t_step_fused_us")
        p3_hbm = _require_finite_nonneg(_raw_first(ts_raw, "total_hbm_fused_mb_raw", "total_hbm_fused_mb"), "total_hbm_fused_mb")
        p3_struct_feasible = bp_ok_for_plan
        p3_peak_act_mb = _require_finite_nonneg(_raw_first(ts_raw, "saved_activations_planned_mb_raw", "saved_activations_planned_mb"), "saved_activations_planned_mb")
        p3_budget_ok = bool(bud_res_opt["candidate_budget_ok"])
        p3_budget_status_override = str(bud_res_opt["budget_status"])
        p0_saved_act_mb = _extract_primary_baseline_act_mb(ts_raw)
        up_baseline_budget_ok = bool(bud_res_opt["baseline_budget_ok"])
    elif include_backward:
        # Graph-depth or failed/invalid-summary blueprint training scope: explicitly label stage-based training proxy!
        is_baseline_proxy = True
        ev_raw_train = evaluate_dag_bounds(raw_dag, device, phase="train_store")
        tau_e = float(device.tau_eager) if device.tau_eager is not None else max(float(device.tau_graph) * 4.0, 3.5e-6)
        tau_diff_us = max(0.0, tau_e - float(device.tau_graph)) * 1e6
        p0_us = _require_finite_nonneg(
            _require_finite_nonneg(ev_raw_train["T_stage_floor_us"], "raw_train_stage_us")
            + float(2 * len(raw_dag.nodes)) * tau_diff_us,
            "p0_stage_train_proxy_us",
        )
        p0_hbm = _require_finite_nonneg(ev_raw_train["Q_stage_MB"], "raw_train_stage_mb")
        p2_us = _require_finite_nonneg(t_canon_stage_us, "t_canon_stage_train_us")
        p2_hbm = _require_finite_nonneg(hbm_canon_stage_mb, "hbm_canon_train_mb")
        p3_struct_feasible = False
        p3_us = None
        p3_hbm = None
        p3_peak_act_mb = None
        p3_budget_ok = False
        up_baseline_budget_ok = False
    else:
        p0_us = t_eager_fwd_us
        p0_hbm = hbm_unfused_mb
        p2_us = t_canon_stage_us
        p2_hbm = hbm_canon_stage_mb
        p3_struct_feasible = bp_ok_for_plan
        p3_us = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us")) if bp_generated_p and isinstance(bp_raw, dict) else None
        p3_hbm = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_fused_MB_raw", "HBM_fused_MB")) if bp_generated_p and isinstance(bp_raw, dict) else None
        if p3_us is None or p3_hbm is None:
            p3_struct_feasible = False
        p3_peak_act_mb = None
        if effective_budget_active:
            p3_budget_ok = bool(bud_res_opt["candidate_budget_ok"])
            up_baseline_budget_ok = bool(bud_res_opt["baseline_budget_ok"])
            p3_budget_status_override = str(bud_res_opt["budget_status"])
        else:
            p3_budget_ok = True
            up_baseline_budget_ok = True

    # Single pre-Pareto Blueprint & P3 certification pass (kills R12 P1-01, P1-02, P1-03, P1-04, P2-02, P2-03!)
    baseline_bounds_ok = bool(dag_work_valid and _is_bounds_consistent(p0_us, t_abs_floor_us, has_work=raw_dag_has_work))
    bp_raw_d_pre = bp_raw if isinstance(bp_raw, dict) else {}
    ts_raw_d_pre = bp_raw_d_pre.get("training_step_summary") if isinstance(bp_raw_d_pre.get("training_step_summary"), dict) else {}
    up_gen_b_valid, up_gen_b_val = _strict_opt_bool(bp_raw_d_pre, "bounds_consistent")
    up_gen_bounds_ok = bool(up_gen_b_valid and (up_gen_b_val is not False))
    up_fwd_b_valid, up_fwd_b_val = _strict_opt_bool(bp_raw_d_pre, "fwd_bounds_consistent")
    up_fwd_bounds_ok = bool(up_fwd_b_valid and (up_fwd_b_val is not False))
    bp_t_unfused_fwd_pre = _opt_finite_nonneg(_raw_first(bp_raw_d_pre, "T_unfused_est_us_raw", "T_unfused_est_us"))
    bp_t_fused_fwd_pre = _opt_finite_nonneg(_raw_first(bp_raw_d_pre, "T_fused_est_us_raw", "T_fused_est_us"))
    bp_hbm_fused_fwd_pre = _opt_finite_nonneg(_raw_first(bp_raw_d_pre, "HBM_fused_MB_raw", "HBM_fused_MB"))
    recomp_fwd_bp_pre: float | None = None
    if bp_t_unfused_fwd_pre is not None and bp_t_fused_fwd_pre is not None and bp_t_unfused_fwd_pre > 0.0 and bp_t_fused_fwd_pre > 0.0:
        _cfwd_sp0 = bp_t_unfused_fwd_pre / bp_t_fused_fwd_pre
        if math.isfinite(_cfwd_sp0) and _cfwd_sp0 > 0.0:
            recomp_fwd_bp_pre = _cfwd_sp0
    recomp_step_bp_pre: float | None = None
    if isinstance(ts_raw_d_pre, dict) and ts_raw_d_pre:
        _tsu0 = _opt_finite_nonneg(_raw_first(ts_raw_d_pre, "t_step_unfused_us_raw", "t_step_unfused_us"))
        _tsf0 = _opt_finite_nonneg(_raw_first(ts_raw_d_pre, "t_step_fused_us_raw", "t_step_fused_us"))
        if _tsu0 is not None and _tsf0 is not None and _tsu0 > 0.0 and _tsf0 > 0.0:
            _rsb0 = _tsu0 / _tsf0
            if math.isfinite(_rsb0) and _rsb0 > 0.0:
                recomp_step_bp_pre = _rsb0
    up_fwd_sp_ok, up_fwd_sp_withheld, up_step_sp_ok, up_step_sp_withheld = _audit_upstream_bp_speedup_decls(
        bp_raw_d_pre, ts_raw_d_pre, recomp_fwd_bp_pre, recomp_step_bp_pre
    )
    # Honor upstream speedup withholding symmetrically across BOTH forward and training scopes (kills R13 P2-03!)
    p3_up_speedup_withheld = bool((include_backward and up_step_sp_withheld) or ((not include_backward) and up_fwd_sp_withheld))
    p3_suppress_speedup = bool(
        (include_backward and (up_step_sp_withheld or not up_step_sp_ok))
        or ((not include_backward) and (up_fwd_sp_withheld or not up_fwd_sp_ok))
    )
    p3_up_speedup_conflict = bool((include_backward and not up_step_sp_ok) or ((not include_backward) and not up_fwd_sp_ok))

    unverified_copy_us = _opt_finite_nonneg(layout_rep.get("est_explicit_copy_us"))
    unverified_copy_mb = _opt_finite_nonneg(layout_rep.get("total_explicit_copy_mb"))
    p1_us = p0_us
    p1_hbm = p0_hbm

    feasible_ws_vals: list[float] = []
    for sa in schedule_assignments:
        if sa.get("feasible"):
            ws_v = _opt_finite_nonneg(sa.get("split_k_workspace_mib"))
            if ws_v is not None:
                feasible_ws_vals.append(ws_v * (1024.0**2 / 1e6))
    peak_sched_workspace_mb: float | None = max(feasible_ws_vals) if feasible_ws_vals else None

    epilogue_opportunities = [
        {
            "target": ks["target"],
            "instance_count": ks.get("instance_count", 1),
            **ks["epilogue_fusion"],
        }
        for ks in kernel_schedules
        if (ks.get("epilogue_fusion") or {}).get("ops")
    ]

    if not effective_budget_active:
        p0_bstat = p1_bstat = p2_bstat = "not_applicable"
    elif budget_requested:
        assert memory_budget_mb is not None
        p0_caller_ok = bool(p0_saved_act_mb is not None and p0_saved_act_mb <= float(memory_budget_mb) + _budget_tol_mb(float(memory_budget_mb)))
        if p0_saved_act_mb is None or not ts_valid:
            p0_bstat = "unknown"
        elif p0_caller_ok and up_baseline_budget_ok:
            p0_bstat = "satisfied"
        else:
            p0_bstat = "exceeded"
        p1_bstat = p0_bstat
        p2_bstat = "unknown"
    else:
        # Upstream blueprint/summary declared an activation memory budget even without caller memory_budget_mb (kills R16 P1-05!).
        if p0_saved_act_mb is None or not ts_valid:
            p0_bstat = "unknown"
        elif up_baseline_budget_ok:
            p0_bstat = "satisfied"
        else:
            p0_bstat = "exceeded"
        p1_bstat = p0_bstat
        p2_bstat = "unknown"
    baseline_budget_verified = bool(((not effective_budget_active) or (p0_bstat == "satisfied")) and up_baseline_budget_ok)

    # Finalize Blueprint certification ONCE BEFORE constructing P3 / Pareto / Headroom so all consumers ALWAYS agree!
    p3_present = bool(bp_generated_p and p3_us is not None and p3_hbm is not None)
    p3_bstat = p3_budget_status_override or ("not_applicable" if not effective_budget_active else ("satisfied" if p3_budget_ok else "exceeded"))
    p3_budget_verified_pre = bool(p3_bstat == "satisfied" if effective_budget_active else (p3_bstat == "not_applicable"))
    p3_full_feas_pre = bool(p3_struct_feasible and p3_budget_ok)
    fwd_fused_ok = bool(
        dag_work_valid
        and up_fwd_bounds_ok
        and bp_t_fused_fwd_pre is not None
        and _is_bounds_consistent(bp_t_fused_fwd_pre, t_fwd_abs_floor_us, has_work=raw_dag_has_work)
    )
    has_unfused_fwd_decl = (
        ("T_unfused_est_us_raw" in bp_raw_d_pre and bp_raw_d_pre["T_unfused_est_us_raw"] is not None)
        or ("T_unfused_est_us" in bp_raw_d_pre and bp_raw_d_pre["T_unfused_est_us"] is not None)
    )
    fwd_unfused_ok = bool(
        dag_work_valid
        and up_fwd_bounds_ok
        and (
            (not has_unfused_fwd_decl)
            or (
                bp_t_unfused_fwd_pre is not None
                and _is_bounds_consistent(bp_t_unfused_fwd_pre, t_fwd_abs_floor_us, has_work=raw_dag_has_work)
            )
        )
    )
    bp_fwd_bounds_ok = bool(up_fwd_bounds_ok and fwd_fused_ok and fwd_unfused_ok)
    p3_floor_ok = bool(p3_us is not None and _is_bounds_consistent(p3_us, t_abs_floor_us, has_work=raw_dag_has_work))
    # Preserve general upstream `bounds_consistent=False` veto into published bounds verdict (kills R13 P2-01!)
    p3_bounds_consistent_final = bool(dag_work_valid and up_gen_bounds_ok and p3_floor_ok and bp_fwd_bounds_ok)
    if not p3_bounds_consistent_final:
        if not dag_work_valid:
            p3_bounds_reason_final: str | None = "invalid_dag_work"
        elif not p3_floor_ok:
            p3_bounds_reason_final = "below_absolute_floor"
        elif not up_gen_bounds_ok or not up_fwd_bounds_ok:
            p3_bounds_reason_final = "upstream_bounds_veto"
        else:
            p3_bounds_reason_final = "blueprint_fwd_below_floor"
    else:
        p3_bounds_reason_final = None
    p3_cert_feasible_final = bool(
        p3_present
        and dag_work_valid
        and bp_hbm_fused_fwd_pre is not None
        and p3_struct_feasible
        and p3_full_feas_pre
        and p3_bounds_consistent_final
        and p3_budget_verified_pre
    )

    if isinstance(blueprint_summary, dict):
        blueprint_summary["raw_est_speedup_x"] = bp_raw_d_pre.get("est_speedup_x")
        blueprint_summary["structurally_feasible"] = bool(bp_val_info["whole_plan_feasible"])
        blueprint_summary["upstream_memory_budget_mb"] = up_bud_raw_val if up_bud_present else None
        blueprint_summary["upstream_budget_inconsistent"] = up_bud_contradiction
        blueprint_summary["memory_budget_mb"] = (
            float(memory_budget_mb)
            if memory_budget_mb is not None
            else bp_raw_d_pre.get("memory_budget_mb")
        )
        blueprint_summary["upstream_speedup_conflict"] = p3_up_speedup_conflict
        blueprint_summary["upstream_speedup_withheld"] = p3_up_speedup_withheld
        if p3_present:
            blueprint_summary["bounds_consistent"] = p3_bounds_consistent_final
            blueprint_summary["fwd_bounds_consistent"] = bp_fwd_bounds_ok
            blueprint_summary["certified_feasible"] = p3_cert_feasible_final
            blueprint_summary["feasible"] = p3_cert_feasible_final
            cert_fwd_sp_raw: float | None = None
            cert_fwd_sp: float | None = None
            if (
                bp_val_info["whole_plan_feasible"]
                and bp_fwd_bounds_ok
                and up_fwd_sp_ok
                and (not up_fwd_sp_withheld)
                and recomp_fwd_bp_pre is not None
            ):
                cert_fwd_sp_raw = recomp_fwd_bp_pre
                cert_fwd_sp = _round_preserve_pos(recomp_fwd_bp_pre, 3)
            p3_step_sp_raw: float | None = None
            if (
                include_backward
                and p3_cert_feasible_final
                and baseline_bounds_ok
                and (not is_baseline_proxy)
                and baseline_budget_verified
                and up_step_sp_ok
                and (not up_step_sp_withheld)
                and p0_us > 0.0
                and p3_us is not None
                and p3_us > 0.0
            ):
                _r_st_pre = p0_us / p3_us
                if math.isfinite(_r_st_pre) and _r_st_pre > 0.0:
                    p3_step_sp_raw = _r_st_pre
            cert_step_sp: float | None = (
                _round_preserve_pos(p3_step_sp_raw, 3) if p3_step_sp_raw is not None else None
            )
            blueprint_summary["certified_fwd_speedup_x"] = cert_fwd_sp
            blueprint_summary["certified_fwd_speedup_x_raw"] = cert_fwd_sp_raw
            blueprint_summary["certified_step_speedup_x"] = cert_step_sp
            blueprint_summary["certified_step_speedup_x_raw"] = p3_step_sp_raw
            # Serialize legacy 2-digit fields at their own precision contract BEFORE final standalone verification (kills R13 P1-02 & P2-02!)
            blueprint_summary["est_speedup_x"] = (
                _round_preserve_pos(cert_fwd_sp_raw, 2)
                if (p3_cert_feasible_final and p3_budget_verified_pre and cert_fwd_sp_raw is not None)
                else None
            )
            if isinstance(blueprint_summary.get("training_step_summary"), dict):
                ts_pub = blueprint_summary["training_step_summary"]
                for _up_k in ("certified_step_speedup_x", "certified_step_speedup_x_raw", "est_step_speedup_x"):
                    if _up_k in ts_pub and f"raw_{_up_k}" not in ts_pub:
                        ts_pub[f"raw_{_up_k}"] = ts_pub[_up_k]
                ts_pub["certified_step_speedup_x"] = cert_step_sp
                ts_pub["certified_step_speedup_x_raw"] = p3_step_sp_raw
                ts_pub["est_step_speedup_x"] = (
                    _round_preserve_pos(p3_step_sp_raw, 2)
                    if (p3_cert_feasible_final and p3_step_sp_raw is not None)
                    else None
                )
            # Final standalone + external-DAG cross-verification AFTER synchronizing ALL public & legacy fields (guarantees idempotence!)
            bp_recheck_ext = evaluate_blueprint_step_certification(blueprint_summary, bp_val_info)
            bp_recheck_standalone = evaluate_blueprint_step_certification(blueprint_summary, None)
            p3_cert_feasible_final = bool(
                p3_cert_feasible_final and bp_recheck_ext["certified"] and bp_recheck_standalone["certified"]
            )
            fwd_cert_final = bool(bp_recheck_ext["fwd_certified"] and bp_recheck_standalone["fwd_certified"])
            step_cert_final = bool(bp_recheck_ext["step_certified"] and bp_recheck_standalone["step_certified"])
            blueprint_summary["certified_feasible"] = p3_cert_feasible_final
            blueprint_summary["feasible"] = p3_cert_feasible_final
            if not fwd_cert_final:
                blueprint_summary["certified_fwd_speedup_x"] = None
                blueprint_summary["certified_fwd_speedup_x_raw"] = None
                blueprint_summary["est_speedup_x"] = None
            elif not (p3_cert_feasible_final and p3_budget_verified_pre):
                blueprint_summary["est_speedup_x"] = None
            if not step_cert_final:
                blueprint_summary["certified_step_speedup_x"] = None
                blueprint_summary["certified_step_speedup_x_raw"] = None
            if isinstance(blueprint_summary.get("training_step_summary"), dict):
                ts_pub = blueprint_summary["training_step_summary"]
                ts_pub["certified_step_speedup_x"] = blueprint_summary["certified_step_speedup_x"]
                ts_pub["certified_step_speedup_x_raw"] = blueprint_summary["certified_step_speedup_x_raw"]
                ts_pub["est_step_speedup_x"] = (
                    _round_preserve_pos(blueprint_summary["certified_step_speedup_x_raw"], 2)
                    if (p3_cert_feasible_final and step_cert_final and blueprint_summary["certified_step_speedup_x_raw"] is not None)
                    else None
                )
        else:
            p3_cert_feasible_final = False
            blueprint_summary["bounds_consistent"] = False
            blueprint_summary["fwd_bounds_consistent"] = False
            blueprint_summary["certified_feasible"] = False
            blueprint_summary["feasible"] = False
            blueprint_summary["certified_fwd_speedup_x"] = None
            blueprint_summary["certified_fwd_speedup_x_raw"] = None
            blueprint_summary["certified_step_speedup_x"] = None
            blueprint_summary["certified_step_speedup_x_raw"] = None
            blueprint_summary["est_speedup_x"] = None
            if isinstance(blueprint_summary.get("training_step_summary"), dict):
                ts_pub = blueprint_summary["training_step_summary"]
                for _up_k in ("certified_step_speedup_x", "certified_step_speedup_x_raw", "est_step_speedup_x"):
                    if _up_k in ts_pub and f"raw_{_up_k}" not in ts_pub:
                        ts_pub[f"raw_{_up_k}"] = ts_pub[_up_k]
                ts_pub["certified_step_speedup_x"] = None
                ts_pub["certified_step_speedup_x_raw"] = None
                ts_pub["est_step_speedup_x"] = None

    proxy_reason = (
        "graph depth; unfused training blueprint requires depth='kernel'"
        if d_rank < _DEPTH_RANK["kernel"]
        else "blueprint unavailable or invalid training_step_summary"
    )
    canon_stage_n = int(canon_stats.get("n_canon_nodes", m_rep.get("n_stages", 0))) if isinstance(canon_stats, dict) else int(m_rep.get("n_stages", 0))
    raw_node_n = int(canon_stats.get("n_raw_nodes", m_rep.get("n_kernels", 0))) if isinstance(canon_stats, dict) else int(m_rep.get("n_kernels", 0))

    raw_plans: list[dict[str, Any]] = [
        {
            "plan_id": "P0_stage_training_proxy" if is_baseline_proxy else "P0_baseline_eager",
            "title": (
                f"Stage-Based Training Proxy ({proxy_reason})"
                if is_baseline_proxy
                else "Baseline Eager PyTorch"
            ),
            "phase_scope": phase_scope,
            "is_baseline_proxy": is_baseline_proxy,
            "effort_rank": 0,
            "effort": "none",
            "structurally_feasible": True,
            "feasible": bool(p0_bstat != "exceeded" and ((not effective_budget_active) or p0_bstat == "satisfied")),
            "activation_budget_status": p0_bstat,
            "_raw_us": p0_us,
            "_raw_hbm": p0_hbm,
            "changes": (
                ["Stage-floor training proxy (+2N eager launch delta; not a verified unfused eager trace)"]
                if is_baseline_proxy
                else ["Unmodified PyTorch eager execution"]
            ),
        },
        {
            "plan_id": "P1_graph_layout_cleanup",
            "title": "PyTorch Graph & Layout Audit (guard-verified copies only)",
            "phase_scope": phase_scope,
            "is_baseline_proxy": is_baseline_proxy,
            "effort_rank": 1,
            "effort": "low_pytorch",
            "structurally_feasible": True,
            "feasible": bool(p1_bstat != "exceeded" and ((not effective_budget_active) or p1_bstat == "satisfied")),
            "activation_budget_status": p1_bstat,
            "_raw_us": p1_us,
            "_raw_hbm": p1_hbm,
            "potential_unverified_copy_savings_us": _round_preserve_pos(unverified_copy_us, 3) if unverified_copy_us is not None else None,
            "potential_unverified_copy_savings_mb": _round_preserve_pos(unverified_copy_mb, 4) if unverified_copy_mb is not None else None,
            "changes": [
                p["title"] for p in layout_rep["layout_plans"][:2]
            ] or ["No guard-verified copy elimination without compiler/kernel changes"],
        },
        {
            "plan_id": "P2_compile_cudagraph_stage_fused",
            "title": "torch.compile + CUDA Graph + Canonical Stage Fusion",
            "phase_scope": phase_scope,
            "effort_rank": 2,
            "effort": "low_compiler",
            "structurally_feasible": True,
            "feasible": bool((not effective_budget_active) or p2_bstat == "satisfied"),
            "activation_budget_status": p2_bstat,
            "_raw_us": p2_us,
            "_raw_hbm": p2_hbm,
            "changes": [
                f"Canonical DAG stage fusion ({raw_node_n} raw ops -> {canon_stage_n} canonical nodes) + CUDA Graph",
                "Canonicalize redundant ops, sibling linear projections, and FlashAttention SDPA",
            ],
        },
    ]
    if p3_present and p3_us is not None and p3_hbm is not None:
        p3_err_note = (
            f"manifest_errors={len(bp_val_info['completeness_errors'])}"
            if not bp_val_info["manifest_complete"]
            else f"infeasible_kernels={n_bp_infeasible_p}"
        )
        raw_plans.append(
            {
                "plan_id": "P3_custom_fusion_blueprint",
                "title": (
                    "Custom Fusion Blueprint (single-model blueprint cost; local GEMM schedules reported separately)"
                    if p3_struct_feasible
                    else f"Custom Fusion Blueprint (INFEASIBLE / PARTIAL: status={bp_raw.get('status') if isinstance(bp_raw, dict) else 'unknown'}, {p3_err_note})"
                ),
                "phase_scope": phase_scope,
                "effort_rank": 3,
                "effort": "high_custom_kernel",
                "structurally_feasible": p3_struct_feasible,
                "feasible": bool(p3_cert_feasible_final),
                "whole_blueprint_feasible": p3_struct_feasible,
                "activation_budget_status": p3_bstat,
                "activation_budget_satisfied": p3_budget_ok if (budget_requested or p3_budget_status_override) else None,
                "saved_activations_planned_mb": _round_preserve_pos(p3_peak_act_mb, 4) if p3_peak_act_mb is not None else None,
                "saved_activations_planned_mb_raw": p3_peak_act_mb,
                "peak_schedule_workspace_mb": _round_preserve_pos(peak_sched_workspace_mb, 4) if peak_sched_workspace_mb is not None else None,
                "peak_schedule_workspace_mb_raw": peak_sched_workspace_mb,
                "upstream_speedup_conflict": p3_up_speedup_conflict,
                "_override_bounds_consistent": p3_bounds_consistent_final,
                "_override_bounds_reason": p3_bounds_reason_final,
                "_override_certified_feasible": p3_cert_feasible_final,
                "_suppress_speedup": p3_suppress_speedup,
                "_raw_us": p3_us,
                "_raw_hbm": p3_hbm,
                "changes": [
                    f"Partition into {blueprint_summary['n_kernels_fused'] if blueprint_summary else 0} fused blueprint kernel(s) (infeasible={n_bp_infeasible_p})",
                    f"Solved {gemm_coverage_info['feasible_unique_shapes']} unique GEMM/1x1-Conv shape(s) across {gemm_coverage_info['feasible_assigned_gemm_nodes']} feasible instance(s)",
                ],
            }
        )

    # Single unified certification gate for P4 routed through `evaluate_megakernel_certification` (kills R9 P1-01, R12 P2-04 & P2-05!)
    if isinstance(megakernel_rep, dict) and megakernel_rep.get("applicable") is True:
        mk_n_stages = megakernel_rep.get("n_stages")
        mk_stages_valid = bool(isinstance(mk_n_stages, int) and not isinstance(mk_n_stages, bool) and mk_n_stages >= 2)
        up_has_full_cert = (
            isinstance(megakernel_rep.get("certified_megakernel_feasible"), bool)
            and isinstance(megakernel_rep.get("certified_bounds_consistent"), bool)
            and isinstance(megakernel_rep.get("certified_seq_bounds_consistent"), bool)
        )
        p4_raw_feas = _megakernel_raw_feas_ok(megakernel_rep, has_full_cert=up_has_full_cert)
        p4_us_opt = _opt_finite_nonneg(_raw_first(megakernel_rep, "t_megakernel_est_us_raw", "t_megakernel_est_us"))
        p4_seq_opt = _opt_finite_nonneg(_raw_first(megakernel_rep, "t_seq_graph_us_raw", "t_seq_graph_us"))
        p4_hbm_opt = _opt_finite_nonneg(_raw_first(megakernel_rep, "hbm_megakernel_mb_raw", "hbm_megakernel_mb"))

        # Preserve & verify ALL upstream certification AND legacy speedup fields BEFORE writing back!
        up_cert_keys = (
            "certified_megakernel_feasible",
            "certified_bounds_consistent",
            "certified_seq_bounds_consistent",
            "certified_speedup_vs_seq_graph_x",
            "certified_speedup_vs_seq_graph_x_raw",
        )
        up_has_any_cert = any(k in megakernel_rep for k in up_cert_keys)
        up_feas_ok = True
        up_bnds_ok = True
        up_seq_ok = True
        up_sp_ok = True
        up_sp_withheld = False
        _recomp_p4: float | None = None
        if p4_seq_opt is not None and p4_us_opt is not None and p4_seq_opt > 0.0 and p4_us_opt > 0.0:
            _r4 = p4_seq_opt / p4_us_opt
            if math.isfinite(_r4) and _r4 > 0.0:
                _recomp_p4 = _r4
        megakernel_rep["raw_est_speedup_vs_seq_graph_x"] = megakernel_rep.get("est_speedup_vs_seq_graph_x")
        # Independently audit legacy `est_speedup_vs_seq_graph_x` even when certified fields are absent (kills R12 P2-05!)
        if "est_speedup_vs_seq_graph_x" in megakernel_rep and megakernel_rep.get("est_speedup_vs_seq_graph_x") is not None:
            _leg_p4_v = _opt_finite_nonneg(megakernel_rep.get("est_speedup_vs_seq_graph_x"))
            if _leg_p4_v is None or _recomp_p4 is None or not _matches_serialized_ratio(_leg_p4_v, _recomp_p4, is_raw=False, digits=2):
                up_sp_ok = False
        # Unconditionally verify ANY explicitly declared upstream physical floor (even without certified_* keys! Kills R14 P1-05!)
        up_mk_floor_raw_present = ("t_abs_floor_us_raw" in megakernel_rep) or ("t_abs_floor_us" in megakernel_rep and megakernel_rep.get("t_abs_floor_us") is not None)
        up_mk_floor_v = _opt_finite_nonneg(_raw_first(megakernel_rep, "t_abs_floor_us_raw", "t_abs_floor_us"))
        megakernel_rep["upstream_t_abs_floor_us_raw"] = up_mk_floor_v
        if up_mk_floor_raw_present:
            if up_mk_floor_v is None:
                up_bnds_ok = False
                up_seq_ok = False
            else:
                if p4_us_opt is None or not _is_bounds_consistent(p4_us_opt, up_mk_floor_v, has_work=raw_dag_has_work):
                    up_bnds_ok = False
                if p4_seq_opt is None or not _is_bounds_consistent(p4_seq_opt, up_mk_floor_v, has_work=raw_dag_has_work):
                    up_seq_ok = False
        if up_has_any_cert:
            # Evaluate upstream record with canonical floor injected only if absent so upstream contradictions are detected honestly
            up_probe = dict(megakernel_rep)
            if "t_abs_floor_us_raw" not in up_probe and "t_abs_floor_us" not in up_probe:
                up_probe["t_abs_floor_us_raw"] = t_abs_floor_us
            if "has_nonzero_work" not in up_probe:
                up_probe["has_nonzero_work"] = bool(raw_dag_has_work)
            up_ev = evaluate_megakernel_certification(up_probe)
            if "certified_megakernel_feasible" in megakernel_rep and megakernel_rep.get("certified_megakernel_feasible") is not True:
                up_feas_ok = False
            if "certified_bounds_consistent" in megakernel_rep and megakernel_rep.get("certified_bounds_consistent") is not True:
                up_bnds_ok = False
            if "certified_seq_bounds_consistent" in megakernel_rep and megakernel_rep.get("certified_seq_bounds_consistent") is not True:
                up_seq_ok = False
            if not up_ev["certified"]:
                up_feas_ok = False
            if not up_ev["bounds_consistent"]:
                up_bnds_ok = False
            if not up_ev["seq_bounds_consistent"]:
                up_seq_ok = False
            if "certified_speedup_vs_seq_graph_x_raw" in megakernel_rep:
                _uv_r = megakernel_rep.get("certified_speedup_vs_seq_graph_x_raw")
                if _uv_r is None:
                    up_sp_withheld = True
                else:
                    _fv_r = _opt_finite_nonneg(_uv_r)
                    if _fv_r is None or _recomp_p4 is None or not _matches_serialized_ratio(_fv_r, _recomp_p4, is_raw=True, digits=3):
                        up_sp_ok = False
            if "certified_speedup_vs_seq_graph_x" in megakernel_rep:
                _uv_d = megakernel_rep.get("certified_speedup_vs_seq_graph_x")
                if _uv_d is None:
                    up_sp_withheld = True
                else:
                    _fv_d = _opt_finite_nonneg(_uv_d)
                    if _fv_d is None or _recomp_p4 is None or not _matches_serialized_ratio(_fv_d, _recomp_p4, is_raw=False, digits=3):
                        up_sp_ok = False

        p4_bounds_ok = bool(
            dag_work_valid
            and up_bnds_ok
            and mk_stages_valid
            and p4_us_opt is not None
            and p4_hbm_opt is not None
            and _is_bounds_consistent(p4_us_opt, t_abs_floor_us, has_work=raw_dag_has_work)
        )
        p4_seq_bounds_ok = bool(
            dag_work_valid
            and up_seq_ok
            and p4_seq_opt is not None
            and _is_bounds_consistent(p4_seq_opt, t_abs_floor_us, has_work=raw_dag_has_work)
        )
        p4_cert_feas = bool(
            dag_work_valid
            and eff_eval_mode
            and not include_backward
            and not effective_budget_active
            and p4_raw_feas
            and p4_bounds_ok
            and up_feas_ok
            and up_sp_ok
        )
        p4_cert_sp_seq_raw: float | None = None
        p4_cert_sp_seq: float | None = None
        if p4_cert_feas and p4_seq_bounds_ok and (not up_sp_withheld) and _recomp_p4 is not None:
            p4_cert_sp_seq_raw = _recomp_p4
            p4_cert_sp_seq = _round_preserve_pos(_recomp_p4, 3)

        # Persist exact canonical floor, work flag, and raw validated times back onto record, then re-verify with shared evaluator!
        megakernel_rep["has_nonzero_work"] = bool(raw_dag_has_work)
        megakernel_rep["t_abs_floor_us_raw"] = t_abs_floor_us
        megakernel_rep["t_abs_floor_us"] = _round_preserve_pos(t_abs_floor_us, 3)
        if p4_us_opt is not None:
            megakernel_rep["t_megakernel_est_us_raw"] = p4_us_opt
            megakernel_rep["t_megakernel_est_us"] = _round_preserve_pos(p4_us_opt, 3)
        if p4_seq_opt is not None:
            megakernel_rep["t_seq_graph_us_raw"] = p4_seq_opt
            megakernel_rep["t_seq_graph_us"] = _round_preserve_pos(p4_seq_opt, 3)
        megakernel_rep["certified_megakernel_feasible"] = p4_cert_feas
        megakernel_rep["certified_bounds_consistent"] = p4_bounds_ok
        megakernel_rep["certified_seq_bounds_consistent"] = p4_seq_bounds_ok
        megakernel_rep["certified_speedup_vs_seq_graph_x"] = p4_cert_sp_seq
        megakernel_rep["certified_speedup_vs_seq_graph_x_raw"] = p4_cert_sp_seq_raw
        # Synchronize legacy 2-digit `est_speedup_vs_seq_graph_x` at its own precision contract BEFORE final shared verification (kills R13 P1-01!)
        if not (p4_bounds_ok and p4_seq_bounds_ok and p4_cert_feas) or p4_cert_sp_seq_raw is None:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = None
            megakernel_rep["est_speedup_vs_seq_eager_x"] = None
        else:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = _round_preserve_pos(p4_cert_sp_seq_raw, 2)
        mk_final_ev = evaluate_megakernel_certification(megakernel_rep)
        p4_cert_feas = bool(p4_cert_feas and mk_final_ev["certified"])
        p4_bounds_ok = bool(p4_bounds_ok and mk_final_ev["bounds_consistent"])
        p4_seq_bounds_ok = bool(p4_seq_bounds_ok and mk_final_ev["seq_bounds_consistent"])
        p4_cert_sp_seq_raw = mk_final_ev["speedup_vs_seq_graph_x"] if p4_cert_feas else None
        p4_cert_sp_seq = _round_preserve_pos(p4_cert_sp_seq_raw, 3) if p4_cert_sp_seq_raw is not None else None
        megakernel_rep["certified_megakernel_feasible"] = p4_cert_feas
        megakernel_rep["certified_bounds_consistent"] = p4_bounds_ok
        megakernel_rep["certified_seq_bounds_consistent"] = p4_seq_bounds_ok
        megakernel_rep["certified_speedup_vs_seq_graph_x"] = p4_cert_sp_seq
        megakernel_rep["certified_speedup_vs_seq_graph_x_raw"] = p4_cert_sp_seq_raw
        if not (p4_bounds_ok and p4_seq_bounds_ok and p4_cert_feas) or p4_cert_sp_seq_raw is None:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = None
            megakernel_rep["est_speedup_vs_seq_eager_x"] = None
        else:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = _round_preserve_pos(p4_cert_sp_seq_raw, 2)

        if eff_eval_mode and not include_backward and d_rank >= _DEPTH_RANK["kernel"] and mk_stages_valid and p4_us_opt is not None and p4_hbm_opt is not None:
            mk_regime = str(megakernel_rep.get("regime") or "unknown")
            net_rec_v = _opt_finite_nonneg(megakernel_rep.get("net_recoverable_us"))
            l2_sav_v = _opt_finite_nonneg(megakernel_rep.get("l2_handoff_saved_mb"))
            rec_txt = f"~{_fmt_opt_num(net_rec_v, '.2f')} us" if net_rec_v is not None else "n/a"
            l2_txt = f"~{_fmt_opt_num(l2_sav_v, '.3f')} MB" if l2_sav_v is not None else "n/a"
            p4_struct_ok = bool(p4_raw_feas and up_feas_ok and up_sp_ok)
            p4_floor_ok_local = _is_bounds_consistent(p4_us_opt, t_abs_floor_us, has_work=raw_dag_has_work)
            raw_plans.append(
                {
                    "plan_id": "P4_persistent_megakernel",
                    "title": (
                        f"Persistent Megakernel (cross-stage CTA queue + Store||Load overlap; regime={mk_regime})"
                        if p4_cert_feas
                        else f"Persistent Megakernel (INFEASIBLE: regime={mk_regime})"
                    ),
                    "phase_scope": phase_scope,
                    "effort_rank": 4,
                    "effort": "very_high_megakernel",
                    "structurally_feasible": p4_struct_ok,
                    "feasible": p4_cert_feas,
                    "megakernel_regime": mk_regime,
                    "seq_graph_baseline_us": _round_preserve_pos(p4_seq_opt, 3) if p4_seq_opt is not None else None,
                    "seq_graph_baseline_us_raw": p4_seq_opt,
                    "speedup_vs_seq_graph_x": p4_cert_sp_seq,
                    "speedup_vs_seq_graph_x_raw": p4_cert_sp_seq_raw,
                    "cost_model_note": "Boundary-explicit persistent megakernel model (compare against seq_graph_baseline_us for apples-to-apples inter-kernel gain; P2 is an idealized zero-drain stage floor)",
                    "activation_budget_status": "unknown" if effective_budget_active else "not_applicable",
                    "_upstream_bounds_veto": bool((not up_bnds_ok) and p4_floor_ok_local),
                    "_raw_us": p4_us_opt,
                    "_raw_hbm": p4_hbm_opt,
                    "changes": [
                        f"Collapse {megakernel_rep['n_stages']} stages ({megakernel_rep.get('n_dep_boundaries', 0)} dependent barriers) into 1 persistent kernel launch",
                        f"Recover {rec_txt} inter-kernel boundary tax (L2 handoff saves {l2_txt} HBM)",
                    ],
                }
            )

    # Strictly separate `structurally_feasible`, `bounds_consistent`, and `budget_verified` (gated by `dag_work_valid`; kills R8 P1-07, R9 P1-08, R12 P1-03 & P2-03!)
    inconsistent_plan_ids: list[str] = []
    below_floor_plan_ids: list[str] = []
    upstream_veto_plan_ids: list[str] = []
    inconsistent_reasons_by_plan: dict[str, str] = {}
    pareto_unconstrained: list[str] = []
    pareto_frontier: list[str] = []
    budget_verified_pareto: list[str] = []
    best_unconstrained_lat = float("inf")
    best_lat_so_far = float("inf")
    best_budget_lat = float("inf")
    counterfactual_plans: list[dict[str, Any]] = []
    for rp in raw_plans:
        ru = float(rp["_raw_us"])
        rh = float(rp["_raw_hbm"])
        struct_feas = bool(rp["structurally_feasible"])
        floor_ok = _is_bounds_consistent(ru, t_abs_floor_us, has_work=raw_dag_has_work)
        up_bounds_veto = bool(rp.get("_upstream_bounds_veto"))
        if "_override_bounds_consistent" in rp:
            bounds_consistent = bool(rp["_override_bounds_consistent"])
            plan_bounds_reason: str | None = rp.get("_override_bounds_reason")
        else:
            bounds_consistent = bool(dag_work_valid and floor_ok and not up_bounds_veto)
            plan_bounds_reason = (
                "invalid_dag_work"
                if (not bounds_consistent and not dag_work_valid)
                else (
                    "below_absolute_floor"
                    if (not bounds_consistent and not floor_ok)
                    else ("upstream_bounds_veto" if (not bounds_consistent and up_bounds_veto) else None)
                )
            )
        bounds_inconsistent = not bounds_consistent
        plan_alert = bool(bounds_inconsistent and (struct_feas or plan_bounds_reason == "upstream_bounds_veto"))
        if plan_alert:
            inconsistent_plan_ids.append(rp["plan_id"])
            if plan_bounds_reason is not None:
                inconsistent_reasons_by_plan[rp["plan_id"]] = plan_bounds_reason
            if dag_work_valid and (not floor_ok or plan_bounds_reason == "blueprint_fwd_below_floor"):
                below_floor_plan_ids.append(rp["plan_id"])
            elif dag_work_valid and plan_bounds_reason == "upstream_bounds_veto":
                upstream_veto_plan_ids.append(rp["plan_id"])
        plan_bstat = rp.get("activation_budget_status")
        budget_verified = bool(
            (plan_bstat == "satisfied")
            if effective_budget_active
            else (plan_bstat == "not_applicable")
        )
        plan_feas_flag = bool(rp.get("feasible", True))
        plan_is_proxy = bool(rp.get("is_baseline_proxy", False))
        plan_cert_feas = (
            bool(rp["_override_certified_feasible"])
            if "_override_certified_feasible" in rp
            else bool((not plan_is_proxy) and dag_work_valid and struct_feas and plan_feas_flag and bounds_consistent and budget_verified)
        )

        # 1. Unconstrained effort-latency frontier: structurally feasible AND bounds-consistent (budget-independent!)
        if struct_feas and bounds_consistent and ru < best_unconstrained_lat:
            pareto_unconstrained.append(rp["plan_id"])
            best_unconstrained_lat = ru
        # 2. Primary certified frontier: strictly gated on final `plan_cert_feas` (NEVER disagrees with Blueprint!)
        if plan_cert_feas and ru < best_lat_so_far:
            pareto_frontier.append(rp["plan_id"])
            best_lat_so_far = ru
        # 3. Budget-verified frontier (when budget requested)
        if budget_requested and plan_cert_feas and ru < best_budget_lat:
            budget_verified_pareto.append(rp["plan_id"])
            best_budget_lat = ru

        suppress_sp = bool(rp.get("_suppress_speedup"))
        can_compare_unconstrained = bool(
            dag_work_valid
            and baseline_bounds_ok
            and not is_baseline_proxy
            and struct_feas
            and bounds_consistent
            and not suppress_sp
            and p0_us > 0.0
            and ru > 0.0
        )
        can_compare_speedup = bool(
            can_compare_unconstrained and plan_cert_feas and baseline_budget_verified
        )
        _raw_sp_uncon_v = (p0_us / ru) if can_compare_unconstrained else None
        _raw_sp_uncon = _raw_sp_uncon_v if (_raw_sp_uncon_v is not None and math.isfinite(_raw_sp_uncon_v) and _raw_sp_uncon_v > 0.0) else None
        _raw_sp_v = (p0_us / ru) if can_compare_speedup else None
        _raw_sp = _raw_sp_v if (_raw_sp_v is not None and math.isfinite(_raw_sp_v) and _raw_sp_v > 0.0) else None
        pub = {k: v for k, v in rp.items() if not k.startswith("_")}
        pub["structurally_feasible"] = struct_feas
        pub["bounds_consistent"] = bounds_consistent
        pub["bounds_inconsistent"] = bounds_inconsistent
        pub["bounds_inconsistent_reason"] = plan_bounds_reason
        pub["inconsistent_bounds_alert"] = plan_alert
        pub["budget_verified"] = budget_verified
        pub["certified_feasible"] = plan_cert_feas
        pub["est_latency_us"] = _round_preserve_pos(ru, 3)
        pub["est_latency_us_raw"] = ru
        pub["est_hbm_mb"] = _round_preserve_pos(rh, 3)
        pub["est_hbm_mb_raw"] = rh
        pub["speedup_vs_baseline_x"] = _round_preserve_pos(_raw_sp, 3) if _raw_sp is not None else None
        pub["speedup_vs_baseline_x_raw"] = _raw_sp
        pub["unconstrained_speedup_vs_baseline_x"] = _round_preserve_pos(_raw_sp_uncon, 3) if _raw_sp_uncon is not None else None
        counterfactual_plans.append(pub)
    inconsistent_bounds = len(inconsistent_plan_ids) > 0
    _uniq_inc_reasons = {r for r in inconsistent_reasons_by_plan.values() if r}
    if not dag_work_valid:
        inconsistent_bounds_reason: str | None = "invalid_dag_work"
    elif not inconsistent_bounds:
        inconsistent_bounds_reason = None
    elif len(_uniq_inc_reasons) == 1:
        inconsistent_bounds_reason = next(iter(_uniq_inc_reasons))
    else:
        inconsistent_bounds_reason = "mixed_bounds_violations"

    # Honest compiler headroom capture (division-first to avoid 100.0 * 1e308 overflow!)
    p0_p2_p3_inconsistent = bool(
        (not baseline_bounds_ok)
        or "P2_compile_cudagraph_stage_fused" in inconsistent_plan_ids
        or "P3_custom_fusion_blueprint" in inconsistent_plan_ids
        or "P0_baseline_eager" in inconsistent_plan_ids
        or "P0_stage_training_proxy" in inconsistent_plan_ids
    )
    if p0_p2_p3_inconsistent:
        unconstrained_compiler_captures_pct: float | None = None
        unconstrained_headroom_status = "inconsistent_bounds"
    elif p3_us is None or not p3_struct_feasible:
        unconstrained_compiler_captures_pct = None
        unconstrained_headroom_status = "no_comparable_custom_plan"
    elif (p0_us - p3_us) <= 0.1:
        unconstrained_compiler_captures_pct = None
        unconstrained_headroom_status = "no_resolvable_headroom"
    elif p2_us < p3_us:
        unconstrained_compiler_captures_pct = None
        unconstrained_headroom_status = "compiler_outperforms_blueprint"
    else:
        _hr_ratio = ((p0_us - p2_us) / (p0_us - p3_us)) * 100.0
        if not math.isfinite(_hr_ratio):
            unconstrained_compiler_captures_pct = None
            unconstrained_headroom_status = "nonfinite_headroom_ratio"
        elif p2_us > p0_us:
            unconstrained_compiler_captures_pct = round(_hr_ratio, 1)
            unconstrained_headroom_status = "compiler_regression_vs_baseline"
        else:
            unconstrained_compiler_captures_pct = round(_hr_ratio, 1)
            unconstrained_headroom_status = "comparable"

    if p0_p2_p3_inconsistent:
        compiler_captures_pct: float | None = None
        headroom_status = "inconsistent_bounds"
    elif p3_us is None or not p3_cert_feasible_final:
        compiler_captures_pct = None
        headroom_status = "no_comparable_custom_plan"
    elif effective_budget_active and p0_bstat == "exceeded":
        compiler_captures_pct = None
        headroom_status = "baseline_budget_exceeded"
    elif effective_budget_active and p0_bstat != "satisfied":
        compiler_captures_pct = None
        headroom_status = "baseline_budget_unverified"
    elif effective_budget_active and p2_bstat != "satisfied":
        compiler_captures_pct = None
        headroom_status = "compiler_budget_unverified"
    else:
        compiler_captures_pct = unconstrained_compiler_captures_pct
        headroom_status = unconstrained_headroom_status

    # Optional Triton autotune + benchmark scaffold (prefer first FEASIBLE schedule!)
    triton_scaffold: str | None = None
    if emit_triton and kernel_schedules:
        ks_triton = next((ks for ks in kernel_schedules if ks.get("best_schedule") is not None), kernel_schedules[0])
        triton_scaffold = _emit_triton_autotune_scaffold(ks_triton, device, dtype, include_backward=include_backward)

    # 7. Strict Per-Claim Evidence Provenance (Fixes P0-04, P1-06, P2-09!)
    ptx_ev = "STATIC" if (ptx_perf_rep is not None and ptx_perf_rep.get("n_kernels", 0) > 0) else "UNAVAILABLE"
    if ptx_perf_rep is not None:
        ptxas_ev = str((ptx_perf_rep.get("evidence") or {}).get("ptxas_registers_and_spills", "UNAVAILABLE"))
    elif ptxas_rep is not None:
        ptxas_ev = str(ptxas_rep.get("evidence", "UNAVAILABLE"))
    else:
        ptxas_ev = "UNAVAILABLE"
    ind_ev = (
        "STATIC"
        if (inductor_rep is not None and len(inductor_rep.get("triton_kernel_details") or ()) > 0)
        else ("UNPARSED" if inductor_rep is not None else "UNAVAILABLE")
    )
    _trace_busy = _opt_finite_nonneg(trace_rep.get("gpu_busy_us_per_step")) if isinstance(trace_rep, dict) else None
    trace_ev = (
        "MEASURED"
        if (_trace_busy is not None and _trace_busy > 0.0)
        else ("UNPARSED" if trace_rep is not None else "UNAVAILABLE")
    )

    rec_tiers = (hw_rec_rep or {}).get("evidence_tiers") or {}
    evidence_tiers = {
        "shapes_strides_dtypes": "STATIC",
        "cta_counts_tails_smem_swizzle_sectors": "DERIVED",
        "register_pressure_occupancy_l2_latency": "ESTIMATED",
        "inter_kernel_megakernel_model": str(megakernel_rep.get("evidence_tier", "UNAVAILABLE")),
        "ptx_instruction_audit": ptx_ev,
        "ptxas_registers_and_spills": ptxas_ev,
        "inductor_source_features": ind_ev,
        "baseline_profiler_trace": trace_ev,
        "ncu_hardware_counters": rec_tiers.get("ncu_hardware_counters", "UNAVAILABLE"),
        "sass_disassembly": rec_tiers.get("sass_disassembly", "UNAVAILABLE"),
        "inductor_cache_artifacts": rec_tiers.get("inductor_cache_artifacts", "UNAVAILABLE"),
        "paired_candidate_speedup": paired_ev,
    }

    validation_protocol = [
        "1. Numerical parity: validate forward (and backward `gradcheck` if training) against FP32 PyTorch reference before benchmarking.",
        f"2. Compiler check: inspect matched `ptxas --verbose` output for 0 spills and SMEM <= {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}.",
        "3. Pre-GPU audit: run `proofline lint-triton` and `proofline verify-ptx --perf --strict` on generated kernels.",
        "4. Paired idle-GPU benchmark: verify GPU util <= 5% via `nvidia-smi`, benchmark baseline vs candidate on identical inputs/dtype/mode, and reject any regression.",
    ]

    # Precompute exact occupancy curve snapshot on the ACTUAL `device` object (no RTX 5090 fallback in reporting!)
    rep_sched_target: str | None = None
    rep_threads: int | None = None
    rep_smem_b: int | None = None
    rep_est_regs: int | None = None
    rep_next_cliff: int | None = None
    for ks_item in kernel_schedules:
        b_item = ks_item.get("best_schedule")
        if isinstance(b_item, dict):
            smem_kb_v = _opt_finite_nonneg(b_item.get("staged_smem_kb"))
            if smem_kb_v is None:
                continue
            nw = int(b_item.get("num_warps") or 4)
            rep_threads = max(cap.warp_size, nw * cap.warp_size)
            rep_smem_b = int(round(smem_kb_v * 1024.0))
            rep_est_regs = b_item.get("est_regs_per_thread")
            rep_next_cliff = b_item.get("next_reg_cliff_down")
            rep_sched_target = str(ks_item.get("target") or "gemm")
            break
    if rep_threads is None and isinstance(non_gemm_schedules, dict):
        for fam_k in ("attention", "reduction"):
            for item in (non_gemm_schedules.get(fam_k) or []):
                b_item = item.get("best_schedule")
                if isinstance(b_item, dict):
                    smem_kb_v = _opt_finite_nonneg(b_item.get("staged_smem_kb"))
                    if smem_kb_v is None:
                        continue
                    nw = int(b_item.get("num_warps") or 4)
                    rep_threads = int(b_item.get("block_threads") or max(cap.warp_size, nw * cap.warp_size))
                    rep_smem_b = int(round(smem_kb_v * 1024.0))
                    rep_est_regs = b_item.get("est_regs_per_thread")
                    rep_next_cliff = b_item.get("next_reg_cliff_down")
                    rep_sched_target = str(item.get("target") or fam_k)
                    break
            if rep_threads is not None:
                break

    occ_curve_points: list[dict[str, Any]] = []
    if cap.occupancy_model_supported and rep_threads is not None and rep_smem_b is not None:
        for r_val in range(8, cap.max_regs_per_thread_hw + 1):
            o_res = compute_sm_occupancy(
                regs_per_thread=r_val,
                threads_per_cta=rep_threads,
                smem_bytes_per_cta=rep_smem_b,
                device=device,
            )
            occ_curve_points.append(
                {
                    "regs": r_val,
                    "occ_pct": round(float(o_res["occupancy_pct"]), 2),
                    "ctas": int(o_res["resident_ctas_per_sm"]),
                    "limiter": str(o_res["limiting_resource"]),
                }
            )

    arch_capability_snapshot = {
        "device": device.name,
        "arch": cap.arch,
        "occupancy_model_supported": bool(cap.occupancy_model_supported),
        "warp_size": cap.warp_size,
        "max_warps_per_sm": cap.max_warps_per_sm,
        "max_ctas_per_sm": cap.max_ctas_per_sm,
        "max_regs_per_thread_hw": cap.max_regs_per_thread_hw,
        "max_smem_per_cta_kb": cap.max_smem_per_cta_kb,
        "representative_target": rep_sched_target,
        "representative_threads": rep_threads,
        "representative_smem_kb": round(rep_smem_b / 1024.0, 2) if (rep_threads is not None and rep_smem_b is not None) else None,
        "representative_est_regs": rep_est_regs,
        "representative_next_cliff": rep_next_cliff,
        "occupancy_curve_points": occ_curve_points,
    }

    result: dict[str, Any] = {
        "model": raw_dag.name,
        "device": device.name,
        "arch": cap.arch,
        "dtype": dtype,
        "depth": d_norm,
        "workload_identity": workload_identity,
        "execution_contract": {
            "phase_scope": phase_scope,
            "eval_mode": eff_eval_mode,
            "include_backward": include_backward,
            "recompute_policy": recompute_policy if include_backward else None,
            "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
            "activation_budget_evaluated": budget_evaluated,
            "max_regs_per_thread": max_regs_per_thread,
        },
        "arch_capability_snapshot": arch_capability_snapshot,
        "bounds_summary_us": {
            "T_eager_us": _round_preserve_pos(t_eager_fwd_us, 3),
            "T_eager_fwd_us": _round_preserve_pos(t_eager_fwd_us, 3),
            "T_baseline_phase_us": _round_preserve_pos(p0_us, 3),
            "baseline_phase_is_proxy": is_baseline_proxy,
            "T_stage_fwd_us": _round_preserve_pos(t_stage_fwd_us, 3),
            "T_stage_train_us": _round_preserve_pos(t_stage_train_us, 3),
            "T_canonical_stage_us": _round_preserve_pos(t_canon_stage_us, 3),
            "T_abs_floor_us": _round_preserve_pos(t_abs_floor_us, 3),
            "T_abs_floor_us_raw": t_abs_floor_us,
            "T_abs_floor_fwd_us": _round_preserve_pos(t_fwd_abs_floor_us, 3),
            "T_abs_floor_fwd_us_raw": t_fwd_abs_floor_us,
            "dag_work_valid": dag_work_valid,
            "compiler_captures_headroom_pct": compiler_captures_pct,
            "headroom_status": headroom_status,
            "unconstrained_compiler_captures_headroom_pct": unconstrained_compiler_captures_pct,
            "unconstrained_headroom_status": unconstrained_headroom_status,
            "inconsistent_bounds": inconsistent_bounds,
            "inconsistent_bounds_reason": inconsistent_bounds_reason,
            "inconsistent_plan_ids": inconsistent_plan_ids,
            "below_floor_plan_ids": below_floor_plan_ids,
            "upstream_veto_plan_ids": upstream_veto_plan_ids,
            "inconsistent_bounds_reasons_by_plan": inconsistent_reasons_by_plan,
        },
        "canonical_stats": canon_stats,
        "layout_analysis": layout_rep,
        "inter_kernel_boundary_analysis": megakernel_rep,
        "counterfactual_plans": counterfactual_plans,
        "pareto_frontier_unconstrained": pareto_unconstrained,
        "pareto_frontier_effort_latency": pareto_frontier,
        "pareto_frontier": pareto_frontier,
        "budget_feasible_pareto_frontier": budget_verified_pareto if budget_requested else None,
        "epilogue_fusion_opportunities": epilogue_opportunities,
        "blueprint_summary": blueprint_summary,
        "gemm_schedule_coverage": gemm_coverage_info,
        "kernel_schedules": kernel_schedules,
        "non_gemm_schedules": non_gemm_schedules,
        "schedule_assignments": schedule_assignments,
        "warp_analysis": warp_summary,
        "instruction_analysis": instruction_summary,
        "external_evidence": external_evidence,
        "triton_scaffold": triton_scaffold,
        "evidence_tiers": evidence_tiers,
        "validation_protocol": validation_protocol,
    }
    return _sanitize_json_tree(result)


def _fmt_opt_num(val: Any, fmt: str = ".2f") -> str:
    v = _opt_finite_nonneg(val)
    if v is None:
        return "n/a"
    s = format(v, fmt)
    if v > 0.0:
        try:
            if float(s.strip()) == 0.0:
                width = ""
                for ch in fmt:
                    if ch.isdigit():
                        width += ch
                    else:
                        break
                sci = f"{v:.2e}"
                return format(sci, f">{width}") if width else sci
        except ValueError:
            pass
    return s


def _fmt_signed_opt_num(val: Any, fmt: str = ".1f") -> str:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return "n/a"
    try:
        fv = float(val)
    except OverflowError:
        return "n/a"
    if not math.isfinite(fv):
        return "n/a"
    return format(fv, fmt)


def _revalidate_plan_paired_benchmark(plan_d: dict[str, Any]) -> dict[str, Any] | None:
    """Re-verify attached paired benchmark directly against plan device/dtype/workload before rendering claims (kills R19 P1-03!)."""
    ext = plan_d.get("external_evidence")
    if not isinstance(ext, dict):
        return None
    pb = ext.get("paired_benchmark")
    pbv_claim = ext.get("paired_benchmark_validation")
    if pb is None and pbv_claim is None:
        return None
    if not isinstance(pb, dict):
        return {"valid": False, "derived_evidence_tier": "UNMEASURED", "reason": "missing_or_invalid_paired_benchmark_payload"}
    from .bench import validate_bench_report

    exp_dev = plan_d.get("device") if isinstance(plan_d.get("device"), str) and plan_d["device"].strip() else None
    exp_dt = plan_d.get("dtype") if isinstance(plan_d.get("dtype"), str) and plan_d["dtype"].strip() else None
    has_wl = "workload_identity" in plan_d
    exp_wl = plan_d.get("workload_identity") if has_wl else None
    if has_wl and not isinstance(exp_wl, dict):
        return {"valid": False, "derived_evidence_tier": "UNMATCHED_WORKLOAD", "reason": "invalid_plan_workload_identity"}
    b_ok, b_tier, b_reason = validate_bench_report(
        pb,
        expected_device=exp_dev,
        expected_dtype=exp_dt,
        expected_workload=exp_wl,
        require_workload_binding=True,
    )
    derived_t = b_tier if b_ok else ("UNMATCHED_WORKLOAD" if b_tier == "UNMATCHED_WORKLOAD" else "UNMEASURED")
    if not b_ok:
        return {"valid": False, "derived_evidence_tier": derived_t, "reason": b_reason}
    if isinstance(pbv_claim, dict) and pbv_claim.get("valid") is False:
        _rej_tiers = frozenset(
            {
                "UNMEASURED",
                "UNMATCHED_WORKLOAD",
                "MEASURED_PARITY_FAILED",
                "MEASURED_INVALID_TIMING",
                "MEASURED_UNISOLATED_CALLABLE",
                "MEASURED_UNBOUND_WORKLOAD",
            }
        )
        claim_t = str(pbv_claim.get("derived_evidence_tier") or "").strip()
        safe_rej_t = claim_t if claim_t in _rej_tiers else "UNMEASURED"
        return {
            "valid": False,
            "derived_evidence_tier": safe_rej_t,
            "reason": str(pbv_claim.get("reason") or "rejected_by_paired_benchmark_validation"),
        }
    return {"valid": True, "derived_evidence_tier": derived_t, "reason": b_reason}


def format_optimization_plan(plan: dict[str, Any]) -> str:
    """Format an `optimize_module` report into a crisp, layered human-readable CLI plan."""
    def _d(v: Any) -> dict[str, Any]:
        return v if isinstance(v, dict) else {}

    def _l(v: Any) -> list[Any]:
        return v if isinstance(v, list) else (list(v) if isinstance(v, tuple) else [])

    plan_d = _d(plan)
    lines: list[str] = []
    b = _d(plan_d.get("bounds_summary_us"))
    ec = _d(plan_d.get("execution_contract"))
    lines.append("PROOFLINE · Low-Level Optimization Plan")
    lines.append("=" * 68)
    lines.append(
        f"Model: {plan_d.get('model')} | Device: {plan_d.get('device')} ({plan_d.get('arch')}) | "
        f"Dtype: {plan_d.get('dtype')} | Depth: {plan_d.get('depth')} | Phase: {ec.get('phase_scope', 'fwd')}"
    )
    cap_pct = b.get("compiler_captures_headroom_pct")
    cap_pct_s = _fmt_signed_opt_num(cap_pct, ".1f")
    cap_txt = f"compiler captures ~{cap_pct_s}% of headroom" if cap_pct_s != "n/a" else f"headroom={b.get('headroom_status', 'n/a')}"
    ph_lbl = ec.get("phase_scope", "fwd")
    base_ph_us = b.get("T_baseline_phase_us", b.get("T_eager_us"))
    base_lbl = "baseline_proxy" if b.get("baseline_phase_is_proxy") else "baseline"
    lines.append(
        f"Bounds (us, {ph_lbl}): {base_lbl}={_fmt_opt_num(base_ph_us, '.2f')} | eager_fwd={_fmt_opt_num(b.get('T_eager_fwd_us', b.get('T_eager_us')), '.2f')} | "
        f"canonical={_fmt_opt_num(b.get('T_canonical_stage_us'), '.2f')} | abs_floor={_fmt_opt_num(b.get('T_abs_floor_us'), '.2f')} ({cap_txt})"
    )
    if b.get("inconsistent_bounds"):
        inc_ids = ", ".join(str(x) for x in _l(b.get("inconsistent_plan_ids"))) or "unknown"
        inc_rsn = b.get("inconsistent_bounds_reason")
        if b.get("dag_work_valid") is False or inc_rsn == "invalid_dag_work":
            lines.append(
                f"[WARNING: INVALID DAG WORK] DAG contains invalid/non-finite/negative node work; "
                f"bounds for plan(s) [{inc_ids}] cannot be certified and Pareto rankings/speedups are withheld."
            )
        elif inc_rsn == "upstream_bounds_veto":
            lines.append(
                f"[WARNING: UPSTREAM BOUNDS VETO] Plan(s) [{inc_ids}] were rejected by an upstream bounds flag; "
                "their Pareto rankings and speedups are withheld."
            )
        elif inc_rsn == "blueprint_fwd_below_floor":
            lines.append(
                f"[WARNING: BLUEPRINT FORWARD BOUNDS VIOLATION] Plan(s) [{inc_ids}] have blueprint forward cost below T_abs_floor_fwd_us; "
                "their Pareto rankings and speedups are withheld."
            )
        elif inc_rsn == "mixed_bounds_violations":
            bf_ids = ", ".join(str(x) for x in _l(b.get("below_floor_plan_ids"))) or "none"
            uv_ids = ", ".join(str(x) for x in _l(b.get("upstream_veto_plan_ids"))) or "none"
            lines.append(
                f"[WARNING: INCONSISTENT BOUNDS] Plan(s) [{inc_ids}] failed bounds checks "
                f"(below_floor=[{bf_ids}], upstream_veto=[{uv_ids}]); their Pareto rankings and speedups are withheld."
            )
        else:
            lines.append(
                f"[WARNING: INCONSISTENT BOUNDS] Plan(s) [{inc_ids}] fall below T_abs_floor_us; "
                "their Pareto rankings and speedups are withheld."
            )

    lines.append("\n[01] Counterfactual Plans (Single-Model Effort vs Latency Frontier)")
    pareto_set = {x for x in _l(plan_d.get("pareto_frontier")) if isinstance(x, str)}
    for pl in _l(plan_d.get("counterfactual_plans")):
        if not isinstance(pl, dict):
            continue
        pid_v = pl.get("plan_id")
        bstat = pl.get("activation_budget_status")
        bounds_bad = bool(pl.get("bounds_inconsistent")) or (pl.get("bounds_consistent") is False)
        is_cert_ok = (
            pl.get("feasible") is True
            and not bounds_bad
            and pl.get("certified_feasible") is True
            and pl.get("budget_verified") is not False
            and bstat in (None, "not_applicable", "satisfied")
        )
        star = "*" if (is_cert_ok and isinstance(pid_v, str) and pid_v in pareto_set) else " "
        feas = " [INFEASIBLE]" if pl.get("feasible") is not True else (" [UNCERTIFIED]" if pl.get("certified_feasible") is not True else "")
        inc_tag = (
            " [INVALID_DAG_WORK]"
            if pl.get("bounds_inconsistent_reason") == "invalid_dag_work"
            else (" [BOUNDS_INCONSISTENT]" if bounds_bad else "")
        )
        bstat = pl.get("activation_budget_status")
        btag = f" [budget={bstat}]" if bstat and bstat != "not_applicable" else ""
        sp_v = _opt_finite_nonneg(pl.get("speedup_vs_baseline_x_raw", pl.get("speedup_vs_baseline_x"))) if is_cert_ok else None
        sp = f"{_fmt_opt_num(sp_v, '5.2f')}x" if sp_v is not None else "  n/a "
        lat_s = _fmt_opt_num(pl.get("est_latency_us_raw", pl.get("est_latency_us")), "8.2f")
        hbm_s = _fmt_opt_num(pl.get("est_hbm_mb_raw", pl.get("est_hbm_mb")), "7.2f")
        lines.append(
            f"  {star} {str(pl.get('plan_id', 'plan')):32s} | {lat_s:>8s} us | "
            f"{hbm_s:>7s} MB | {sp} | effort={pl.get('effort', 'n/a')}{feas}{inc_tag}{btag}"
        )

    lay = _d(plan_d.get("layout_analysis"))
    lines.append("\n[02] Tensor Layout, Alignment & Implicit Copies")
    lines.append(
        f"  Copies: {lay.get('n_copy_events', 0)} ({_fmt_opt_num(lay.get('total_explicit_copy_mb'), '.3f')} MB, "
        f"~{_fmt_opt_num(lay.get('est_explicit_copy_us'), '.2f')} us unverified) | "
        f"Alignment issues: {lay.get('n_alignment_issues', 0)} | "
        f"Warp coalescing hotspots: {lay.get('n_coalescing_hotspots', 0)}"
    )
    for lp in _l(lay.get("layout_plans"))[:3]:
        if not isinstance(lp, dict):
            continue
        lines.append(f"  - {lp.get('title', 'layout')} [{lp.get('evidence', 'n/a')}]")
        if lp.get("downstream_guard"):
            lines.append(f"    Guard: {lp['downstream_guard']}")

    kss = [x for x in _l(plan_d.get("kernel_schedules")) if isinstance(x, dict)]
    if kss:
        cov = _d(plan_d.get("gemm_schedule_coverage"))
        fcov_s = _fmt_opt_num(cov.get("flops_coverage_pct"), ".1f")
        inv_w = cov.get("invalid_w_fwd_nodes", 0)
        fcov_txt = f"{fcov_s}% FLOPs" if fcov_s != "n/a" else f"n/a FLOPs (invalid_w_fwd_nodes={inv_w})"
        lines.append(
            f"\n[03] Competitive Kernel Schedules (solved {cov.get('unique_shapes_solved', len(kss))} unique shape(s), "
            f"{cov.get('assigned_gemm_nodes', len(kss))}/{cov.get('total_eligible_gemm_nodes', len(kss))} eligible nodes, "
            f"{fcov_txt})"
        )
        for ks in kss[:3]:
            pr = _d(ks.get("problem"))
            inst_n = ks.get("instance_count", 1)
            lines.append(
                f"  Target: {ks.get('target')} (x{inst_n})  GEMM [{pr.get('M')}, {pr.get('K')}] x [{pr.get('K')}, {pr.get('N')}] "
                f"(batch={pr.get('batch')}, {pr.get('dtype')})"
            )
            ref = _d(ks.get("baseline_assumed_tile"))
            ref_wave = _opt_finite_nonneg(ref.get("wave_efficiency"))
            lines.append(
                f"    Naive ref : {ref.get('BLOCK_M')}x{ref.get('BLOCK_N')} -> {ref.get('cta_count')} CTAs "
                f"(wave={_fmt_opt_num(ref_wave * 100.0 if ref_wave is not None else None, '.1f')}%, "
                f"M-tail={_fmt_opt_num(ref.get('m_tail_utilization_pct'), '.1f')}%, "
                f"est={_fmt_opt_num(ref.get('est_us'), '.2f')} us)"
            )
            for idx_c, c in enumerate(_l(ks.get("top_candidates")), 1):
                if not isinstance(c, dict):
                    continue
                c_wave = _opt_finite_nonneg(c.get("wave_efficiency"))
                lines.append(
                    f"    Candidate #{idx_c} [{c.get('schedule_kind')}]: "
                    f"BM={c.get('BLOCK_M')} BN={c.get('BLOCK_N')} BK={c.get('BLOCK_K')} "
                    f"warps={c.get('num_warps')} stages={c.get('num_stages')} split_k={c.get('split_k')} GROUP_M={c.get('group_m')} | "
                    f"CTAs={c.get('cta_count')} (wave={_fmt_opt_num(c_wave * 100.0 if c_wave is not None else None, '.1f')}%) | "
                    f"SMEM={_fmt_opt_num(c.get('staged_smem_kb'), '.1f')}/{_fmt_opt_num(c.get('smem_limit_per_cta_kb'), '.0f')} KiB ({c.get('smem_swizzle')}) | "
                    f"occ={_fmt_opt_num(c.get('occupancy_pct'), '.1f')}% | ws={_fmt_opt_num(c.get('split_k_workspace_mib'), '.2f')} MiB | "
                    f"est={_fmt_opt_num(c.get('est_effective_us'), '.2f')} us ({c.get('binding')})"
                )
            for alt in _l(ks.get("alternatives"))[:2]:
                if not isinstance(alt, dict):
                    continue
                lines.append(
                    f"    Alt [{alt.get('schedule_kind')}]: "
                    f"{alt.get('BLOCK_M')}x{alt.get('BLOCK_N')}x{alt.get('BLOCK_K')} sk={alt.get('split_k')} | "
                    f"ws={_fmt_opt_num(alt.get('split_k_workspace_mib'), '.2f')} MiB ({_fmt_opt_num(alt.get('workspace_vs_weights_pct'), '.1f')}% of W) | "
                    f"est={_fmt_opt_num(alt.get('est_effective_us'), '.2f')} us"
                )
            ep = _d(ks.get("epilogue_fusion"))
            if ep.get("ops"):
                lines.append(
                    f"    Epilogue candidate: {ep['ops']} via {ep.get('recommended_backend')} "
                    f"(local opp: {_fmt_opt_num(ep.get('eliminated_hbm_mib'), '.3f')} MiB, ~{_fmt_opt_num(ep.get('est_saved_us'), '.2f')} us; not subtracted from P3)"
                )
            rej = [r for r in _l(ks.get("rejected_candidates")) if isinstance(r, dict)]
            if rej:
                lines.append(f"    Rejected  : {rej[0].get('reason')}")

    ng = _d(plan_d.get("non_gemm_schedules"))
    ng_atts = [x for x in _l(ng.get("attention")) if isinstance(x, dict)]
    ng_reds = [x for x in _l(ng.get("reduction")) if isinstance(x, dict)]
    if ng_atts or ng_reds:
        lines.append("\n[03b] Non-GEMM Hotspot Schedules (Attention / Fused Reductions)")
        for att in ng_atts[:3]:
            b_att = _d(att.get("best_schedule"))
            p_att = _d(att.get("problem"))
            lines.append(
                f"  Attention {att.get('target')} ({att.get('variant')}/{att.get('phase')}, B={p_att.get('batch')} H={p_att.get('num_q_heads')}/{p_att.get('num_kv_heads')} Q={p_att.get('q_len')} KV={p_att.get('kv_len')} D={p_att.get('head_dim')}): "
                f"[{b_att.get('schedule_kind')}] Br={b_att.get('Br')} Bc={b_att.get('Bc')} split_kv={b_att.get('split_kv')} "
                f"occ={b_att.get('occupancy_pct')}% SFU/MMA={b_att.get('sfu_to_mma_ratio')}x est={_fmt_opt_num(b_att.get('est_effective_us'), '.2f')} us ({b_att.get('binding')})"
            )
        for red in ng_reds[:3]:
            b_red = _d(red.get("best_schedule"))
            p_red = _d(red.get("problem"))
            lines.append(
                f"  Reduction {red.get('target')} ({red.get('op_kind')}, rows={p_red.get('num_rows')} H={p_red.get('hidden_dim')}): "
                f"[{b_red.get('schedule_kind')}] thr={b_red.get('block_threads')} vec={b_red.get('vector_load_bytes')}B "
                f"passes={b_red.get('hbm_read_passes')} occ={b_red.get('occupancy_pct')}% est={_fmt_opt_num(b_red.get('est_effective_us'), '.2f')} us ({b_red.get('binding')})"
            )

    mk = _d(plan_d.get("inter_kernel_boundary_analysis"))
    if mk.get("applicable") is True:
        bt = _d(mk.get("boundary_tax_breakdown_us"))
        rw = _d(mk.get("resource_wall"))
        mk_ev = evaluate_megakernel_certification(mk)
        mk_feas = mk_ev["feasible"]
        mk_cert = mk_ev["certified"]
        sp_g = mk_ev["speedup_vs_seq_graph_x"]
        if sp_g is not None:
            sp_txt = f"{_fmt_opt_num(sp_g, '.2f')}x vs CUDA Graph" + ("" if mk_cert else " (uncertified)")
        elif mk_feas:
            sp_txt = "speedup withheld / n/a"
        else:
            sp_txt = "INFEASIBLE / n/a"
        feas_lbl = "True" if mk_cert else ("True (UNCERTIFIED)" if mk_feas else "False")
        lines.append("\n[03c] Inter-Kernel Boundaries & Persistent Megakernel [ESTIMATED]")
        lines.append(
            f"  Stages: {mk.get('n_stages', 0)} ({mk.get('n_dep_boundaries', 0)} dep barriers) | "
            f"Regime: {mk.get('regime')} | Feasible: {feas_lbl} ({sp_txt})"
        )
        lines.append(
            f"  Seq Graph={_fmt_opt_num(mk_ev['t_seq_graph_us'], '.2f')} us -> Megakernel={_fmt_opt_num(mk_ev['t_megakernel_est_us'], '.2f')} us "
            f"(floor={_fmt_opt_num(mk_ev['t_abs_floor_us'], '.2f')} us, boundary_tax={_fmt_opt_num(mk.get('boundary_tax_share_pct'), '.1f')}%)"
        )
        lines.append(
            f"  Tax breakdown (us): launch={_fmt_opt_num(bt.get('graph_launch_overhead_us'), '.2f')} | "
            f"grid_drain={_fmt_opt_num(bt.get('grid_drain_and_sync_us'), '.2f')} | "
            f"tail_wave={_fmt_opt_num(bt.get('recoverable_tail_wave_bubble_us'), '.2f')} | "
            f"store||load_ov={_fmt_opt_num(bt.get('store_load_overlap_recoverable_us'), '.2f')} | "
            f"atomic_sync=-{_fmt_opt_num(bt.get('megakernel_atomic_sync_overhead_us'), '.2f')}"
        )
        lines.append(
            f"  Resource wall: SMEM={_fmt_opt_num(rw.get('unified_smem_kb'), '.1f')}/{_fmt_opt_num(rw.get('smem_limit_per_cta_kb'), '.0f')} KiB | "
            f"Regs={rw.get('unified_regs_per_thread', 'n/a')}/{rw.get('reg_budget_per_thread', 'n/a')}/thr | "
            f"Occ={_fmt_opt_num(rw.get('est_occupancy_pct'), '.1f')}% ({rw.get('resident_ctas_per_sm', 'n/a')} CTAs/SM)"
        )
        if mk.get("recommendation"):
            lines.append(f"  Advice: {mk['recommendation']}")

    ws = _d(plan_d.get("warp_analysis"))
    if ws:
        lines.append("\n[04] Warp, SMEM Swizzle, Register Cliffs & Latency Hiding")
        lines.append(
            f"  Limits: warp_size={ws.get('warp_size')}, max_warps/SM={ws.get('max_warps_per_sm')}, "
            f"SMEM/CTA={_fmt_opt_num(ws.get('smem_limit_per_cta_kb'), '.0f')} KiB, SMEM/SM={_fmt_opt_num(ws.get('smem_limit_per_sm_kb'), '.0f')} KiB"
        )
        for rc in _l(ws.get("register_cliff_opportunities"))[:3]:
            if not isinstance(rc, dict):
                continue
            lines.append(f"  - Reg cliff ({rc.get('target')}): {rc.get('action')}")
        z3c = _d(ws.get("z3_schedule_certificate"))
        if z3c:
            lines.append(
                f"  - Z3 Schedule Cert ({z3c.get('bound_target')}): status={z3c.get('status')} "
                f"(solver={z3c.get('solver')}, matches_best={z3c.get('matches_best_schedule')}, "
                f"roofline_floor={_fmt_opt_num(z3c.get('abs_roofline_floor_us'), '.2f')} us)"
            )

    ins = _d(plan_d.get("instruction_analysis"))
    if ins:
        lines.append("\n[05] Instruction Pipeline & Numerical Contracts")
        lines.append(f"  ISA: {ins.get('native_mma_instruction')} | {ins.get('pipeline_isa_note')}")
        for nc in _l(ins.get("numerical_contracts"))[:2]:
            if not isinstance(nc, dict):
                continue
            lines.append(f"  - Accum ({nc.get('target')}): {nc.get('recommended_accum')} — {nc.get('reason')}")

    ev_tiers_d = dict(_d(plan_d.get("evidence_tiers")))
    ext = _d(plan_d.get("external_evidence"))
    pbv = _revalidate_plan_paired_benchmark(plan_d)
    if pbv is not None and (pbv.get("valid") is not True or "paired_candidate_speedup" in ev_tiers_d):
        ev_tiers_d["paired_candidate_speedup"] = str(pbv.get("derived_evidence_tier") or "UNMEASURED")
    elif pbv is None and "paired_candidate_speedup" in ev_tiers_d:
        ev_tiers_d["paired_candidate_speedup"] = "UNMEASURED"
    if any(ext.values()) or pbv is not None:
        lines.append("\n[05b] External Compiler / Profiler Evidence")
        pp = _d(ext.get("ptx_performance_audit"))
        if pp:
            lines.append(
                f"  - PTX Audit: target={pp.get('target_arch')} kernels={pp.get('n_kernels')} "
                f"findings={pp.get('n_findings')} (high={pp.get('high_severity_count')})"
            )
        pl = _d(ext.get("ptxas_compiled_audit"))
        if pl:
            lines.append(
                f"  - ptxas Log: status={pl.get('status')} evidence={pl.get('evidence')} "
                f"kernels={pl.get('n_kernels')} any_spill={pl.get('any_spill')}"
            )
        ig = _d(ext.get("inductor_gap_audit"))
        if ig:
            lines.append(
                f"  - Inductor Gap: {ig.get('inductor_kernels')} kernels vs {ig.get('canonical_optimal_nodes')} canonical, "
                f"fusion_breaks={ig.get('n_fusion_breaks')}"
            )
        pbv = _revalidate_plan_paired_benchmark(plan_d) if pbv is None else pbv
        has_valid_bench = bool(pbv and pbv.get("valid") is True)
        tr = _d(ext.get("profiler_trace_audit"))
        if tr:
            tr_tier = ev_tiers_d.get("baseline_profiler_trace")
            tr_busy = _opt_finite_nonneg(tr.get("gpu_busy_us_per_step"))
            if tr_tier == "MEASURED" and tr_busy is not None and tr_busy > 0.0:
                tr_note = (
                    "baseline observed; paired candidate benchmark attached below"
                    if has_valid_bench
                    else "baseline observed; candidate speedup remains UNMEASURED"
                )
            else:
                tr_note = "trace unparsed or zero GPU busy time [UNPARSED]"
            lines.append(
                f"  - Baseline Trace: gpu_busy={tr.get('gpu_busy_us_per_step')} us/step ({tr_note})"
            )
        hrec = _d(ext.get("hardware_reconciliation"))
        if hrec:
            hs = _d(hrec.get("summary"))
            lines.append(
                f"  - Hardware Reconciliation: confirmed={hs.get('confirmed', 0)} refuted={hs.get('refuted', 0)} "
                f"warn={hs.get('warn', 0)} unverified={hs.get('unverified', 0)}"
            )
            for chk in _l(hrec.get("reconciliation_checks"))[:5]:
                if not isinstance(chk, dict):
                    continue
                lines.append(f"      [{chk.get('status')} | {chk.get('evidence_tier')}] {chk.get('check')}: {chk.get('observed')}")
        pb_raw = ext.get("paired_benchmark")
        pb = _d(pb_raw)
        if pb_raw is not None or pbv is not None:
            if has_valid_bench and pb:
                pc = _d(pb.get("paired_comparison"))
                derived_t = pbv.get("derived_evidence_tier", "UNMEASURED")
                lines.append(
                    f"  - Paired Bench: verdict={pb.get('verdict')} speedup={pc.get('speedup_median_x')}x "
                    f"(95% CI {pc.get('speedup_ci95_x')}) parity={pb.get('parity_passed')} [{derived_t}]"
                )
            elif pbv:
                lines.append(
                    f"  - Paired Bench: REJECTED ({pbv.get('reason', 'validation_failed')}) "
                    f"[{pbv.get('derived_evidence_tier', 'UNMEASURED')}]"
                )
            else:
                lines.append("  - Paired Bench: UNVALIDATED (missing paired_benchmark_validation) [UNMEASURED]")

    lines.append("\n[06] Evidence Provenance & Validation Protocol")
    for k_ev, v_ev in ev_tiers_d.items():
        lines.append(f"  {str(k_ev):40s}: {v_ev}")
    for step in _l(plan_d.get("validation_protocol")):
        lines.append(f"  {step}")

    if isinstance(plan_d.get("triton_scaffold"), str) and plan_d["triton_scaffold"]:
        lines.append("\n[07] Narrowed Triton Autotune & Verification Scaffold")
        lines.append(plan_d["triton_scaffold"])

    return "\n".join(lines)
