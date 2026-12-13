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
import math
import re
from typing import Any, Iterator, Sequence

import torch.nn as nn

from .arch_specs import get_arch_capability, recommend_async_pipeline_note
from .autodiff_bounds import ComputeDAG, dag_from_torch_module, evaluate_dag_bounds
from .canonical import trace_canonical_dag
from .devices import GPU, GPU_PRESETS, parse_device_spec
from .fusion_blueprint import plan_fusion_blueprint
from .layout_analyzer import analyze_dag_layouts
from .meter import _parse_dtype, analyze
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


def _require_finite_nonneg(val: Any, name: str) -> float:
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"Invalid non-finite or negative cost '{name}': {val!r}")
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


def _emit_triton_autotune_scaffold(
    gemm_plan: dict[str, Any],
    device: GPU,
    dtype: str,
) -> str:
    """Emit a safe, contract-matched `@triton.autotune` config list + parity/benchmark harness."""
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
        "bf16": ("torch.bfloat16", "1e-2", "1e-2"),
        "bfloat16": ("torch.bfloat16", "1e-2", "1e-2"),
        "fp16": ("torch.float16", "1e-2", "1e-2"),
        "float16": ("torch.float16", "1e-2", "1e-2"),
        "fp32": ("torch.float32", "1e-4", "1e-5"),
        "float32": ("torch.float32", "1e-4", "1e-5"),
        "tf32": ("torch.float32", "1e-2", "1e-2"),
    }
    if dt_low not in dtype_map:
        raise ValueError(f"Triton scaffold does not support dtype={dtype!r}; supported: {sorted(dtype_map)}")
    torch_dt, def_rtol, def_atol = dtype_map[dt_low]

    ep_ops = list((gemm_plan.get("epilogue_fusion") or {}).get("ops") or ())
    ep_comment = f"# Epilogue candidates (implement in BOTH ref and custom_fn if fused): {_sanitize_comment_line(ep_ops)}\n" if ep_ops else ""
    shape_a = f"({batch}, {m}, {k})" if batch > 1 else f"({m}, {k})"
    shape_b = f"({batch}, {k}, {n})" if batch > 1 else f"({k}, {n})"
    ref_call = "torch.bmm(a, b)" if batch > 1 else "torch.matmul(a, b)"

    safe_tgt = _sanitize_comment_line(gemm_plan.get("target", "gemm"))
    safe_dev = _sanitize_comment_line(device.name)
    safe_arch = _sanitize_comment_line(gemm_plan.get("arch", device.arch))
    safe_isa = _sanitize_comment_line(gemm_plan.get("pipeline_isa_note", ""))

    return (
        f"# Proofline Narrowed Triton Autotune Space & Verification Harness\n"
        f"# Target: {safe_tgt} A{shape_a} x B{shape_b} ({_sanitize_comment_line(dt_low)}) on {safe_dev} ({safe_arch})\n"
        f"# ISA: {safe_isa}\n"
        f"{ep_comment}"
        f"# Note: Benchmark compares custom_fn against PyTorch {ref_call} on an idle GPU (verify backend via torch.profiler).\n"
        f"import torch\n"
        f"import triton\n\n"
        f"PROOFLINE_AUTOTUNE_CONFIGS = [\n"
        f"{cfg_block}\n"
        f"]\n\n"
        f"def verify_and_benchmark(custom_fn, rtol={def_rtol}, atol={def_atol}, seed=0):\n"
        f"    \"\"\"Verify deterministic numerical parity against PyTorch reference and benchmark on an idle GPU.\"\"\"\n"
        f"    assert torch.cuda.is_available(), 'Run parity/benchmark on target GPU'\n"
        f"    g = torch.Generator(device='cuda').manual_seed(int(seed))\n"
        f"    a = torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g)\n"
        f"    b = torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g)\n"
        f"    ref = {ref_call}\n"
        f"    out = custom_fn(a, b)\n"
        f"    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)\n"
        f"    t_ref = triton.testing.do_bench(lambda: {ref_call})\n"
        f"    t_custom = triton.testing.do_bench(lambda: custom_fn(a, b))\n"
        f"    return {{'ref_ms': t_ref, 'custom_ms': t_custom, 'speedup_x': t_ref / max(t_custom, 1e-9)}}\n"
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
    with _aligned_eval_mode(model, eff_eval_mode):
        m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
        raw_dag: ComputeDAG = dag_from_torch_module(
            model, example_input, dtype=dtype, gpu=device, eval_mode=eff_eval_mode, enable_grad=include_backward
        )
        canon_dag, canon_stats = trace_canonical_dag(model, example_input, dtype=dtype, gpu=device)
    ev_canon = evaluate_dag_bounds(canon_dag, device, phase="train_store" if include_backward else "forward")
    layout_rep = analyze_dag_layouts(raw_dag, device)

    t_eager_fwd_us = _require_finite_nonneg(m_rep["T_eager_us"], "T_eager_us")
    t_stage_fwd_us = _require_finite_nonneg(m_rep["T_stage_fwd_us"], "T_stage_fwd_us")
    t_stage_train_us = _require_finite_nonneg(m_rep["T_stage_train_us"], "T_stage_train_us")
    t_canon_stage_us = _require_finite_nonneg(ev_canon["T_stage_floor_us"], "T_canon_stage_us")
    t_abs_floor_us = _require_finite_nonneg(ev_canon["T_abs_floor_us"], "T_abs_floor_us")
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
        blueprint_summary = {
            "status": bp_raw.get("status"),
            "feasible": bool(bp_raw.get("status") != "infeasible"),
            "n_ops_unfused": bp_raw.get("n_ops_unfused"),
            "n_kernels_fused": bp_raw.get("n_kernels_fused"),
            "HBM_unfused_MB": bp_raw.get("HBM_unfused_MB"),
            "HBM_fused_MB": bp_raw.get("HBM_fused_MB"),
            "HBM_reduction_x": bp_raw.get("HBM_reduction_x"),
            "T_unfused_est_us": bp_raw.get("T_unfused_est_us"),
            "T_fused_est_us": bp_raw.get("T_fused_est_us"),
            "est_speedup_x": bp_raw.get("est_speedup_x"),
            "training_step_summary": bp_raw.get("training_step_summary"),
            "kernels": bp_raw.get("kernels", []),
            "warnings": bp_raw.get("warnings", []),
        }

        epilogue_map = _detect_gemm_epilogue_candidates(raw_dag)
        # Strictly filter to dense GEMM and exact 1x1 dense (groups==1, non-depthwise, non-transposed) Conv! (Fixes P1-16!)
        eligible_gemm_nodes: list[tuple[Any, int, int, int, int]] = []
        for nd in raw_dag.nodes:
            if nd.kind == "gemm" and all(k in nd.attrs for k in ("m", "n", "k")):
                eligible_gemm_nodes.append(
                    (nd, int(nd.attrs.get("batch", 1)), int(nd.attrs["m"]), int(nd.attrs["n"]), int(nd.attrs["k"]))
                )
            elif nd.kind == "conv" and all(k in nd.attrs for k in ("batch", "h_out", "w_out", "c_out", "c_in")):
                # Strictly require explicit groups==1, kh==1, kw==1, is_depthwise==False, transposed==False (NEVER default missing to 1! Fixes R2 P1!)
                raw_groups = nd.attrs.get("groups")
                raw_kh = nd.attrs.get("kh")
                raw_kw = nd.attrs.get("kw")
                is_dw = nd.attrs.get("is_depthwise")
                is_tr = nd.attrs.get("transposed", False)
                exact_1x1_dense = (
                    isinstance(raw_groups, int) and not isinstance(raw_groups, bool) and raw_groups == 1
                    and isinstance(raw_kh, int) and not isinstance(raw_kh, bool) and raw_kh == 1
                    and isinstance(raw_kw, int) and not isinstance(raw_kw, bool) and raw_kw == 1
                    and is_dw is False
                    and is_tr is False
                )
                if exact_1x1_dense:
                    m_v = int(nd.attrs["batch"]) * int(nd.attrs["h_out"]) * int(nd.attrs["w_out"])
                    n_v = int(nd.attrs["c_out"])
                    k_v = int(nd.attrs["c_in"])
                    eligible_gemm_nodes.append((nd, 1, m_v, n_v, k_v))
                else:
                    skipped_non_gemm_convs.append(
                        {
                            "node_id": nd.id,
                            "op": nd.name,
                            "groups": raw_groups,
                            "kernel_size": [raw_kh, raw_kw],
                            "is_depthwise": is_dw,
                            "reason": "Grouped/depthwise, spatial k>1, or incomplete-metadata conv is not modeled as exact 1x1 dense GEMM.",
                        }
                    )

        eligible_gemm_nodes.sort(key=lambda item: float(item[0].W_fwd), reverse=True)
        # Separate shape-reuse cache from per-node assignment accounting (Fixes P1-02!)
        schedule_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        tot_gemm_flops = sum(float(item[0].W_fwd) for item in eligible_gemm_nodes)
        covered_flops = 0.0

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
            schedule_assignments.append(
                {
                    "node_id": nd.id,
                    "op": nd.name,
                    "shape_signature": [b_v, m_v, n_v, k_v],
                    "best_schedule_kind": best_s["schedule_kind"] if best_s else None,
                    "est_effective_us": best_s["est_effective_us"] if best_s else None,
                    "split_k_workspace_mib": best_s["split_k_workspace_mib"] if best_s else 0.0,
                }
            )
            covered_flops += float(nd.W_fwd)

        gemm_coverage_info = {
            "total_eligible_gemm_nodes": len(eligible_gemm_nodes),
            "assigned_gemm_nodes": len(schedule_assignments),
            "unique_shapes_solved": len(kernel_schedules),
            "flops_coverage_pct": round(100.0 * covered_flops / max(tot_gemm_flops, 1.0), 1) if tot_gemm_flops > 0 else 100.0,
            "skipped_non_gemm_convs": skipped_non_gemm_convs,
        }
    else:
        gemm_coverage_info = None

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

    external_evidence = {
        "ptx_performance_audit": ptx_perf_rep,
        "ptxas_compiled_audit": ptxas_rep,
        "inductor_gap_audit": inductor_rep,
        "profiler_trace_audit": trace_rep,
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
            ks0 = kernel_schedules[0]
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
                    best0 is not None and z3_raw.get("witness_schedule") == best0.get("triton_config")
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

    # 6. Internally Consistent Counterfactual Plan Comparison (ZERO chimeric splicing, ZERO phase-scope mixing! Fixes R2 P0 #1 & #2!)
    if include_backward and bp_raw is not None and isinstance(bp_raw.get("training_step_summary"), dict):
        ts = bp_raw["training_step_summary"]
        p0_us = _require_finite_nonneg(ts["t_step_unfused_us"], "t_step_unfused_us")
        p0_hbm = _require_finite_nonneg(ts["total_hbm_unfused_mb"], "total_hbm_unfused_mb")
        p2_us = _require_finite_nonneg(t_canon_stage_us, "t_canon_stage_train_us")
        p2_hbm = _require_finite_nonneg(hbm_canon_stage_mb, "hbm_canon_train_mb")
        p3_us = _require_finite_nonneg(ts["t_step_fused_us"], "t_step_fused_us")
        p3_hbm = _require_finite_nonneg(ts["total_hbm_fused_mb"], "total_hbm_fused_mb")
        p3_feasible = bool(bp_raw.get("status") != "infeasible")
        p3_peak_act_mb = float(ts.get("saved_activations_planned_mb", 0.0))
        p3_budget_ok = not bool(ts.get("memory_budget_exceeded", False))
    elif include_backward:
        # Graph-depth training scope (`bp_raw is None`): evaluate raw DAG strictly in `train_store` scope so P0/P1/P2 ALL match `fwd_bwd`!
        ev_raw_train = evaluate_dag_bounds(raw_dag, device, phase="train_store")
        tau_e = float(device.tau_eager) if device.tau_eager is not None else max(float(device.tau_graph) * 4.0, 3.5e-6)
        tau_diff_us = max(0.0, tau_e - float(device.tau_graph)) * 1e6
        p0_us = _require_finite_nonneg(ev_raw_train["T_stage_floor_us"], "raw_train_stage_us") + float(2 * len(raw_dag.nodes)) * tau_diff_us
        p0_hbm = _require_finite_nonneg(ev_raw_train["Q_stage_MB"], "raw_train_stage_mb")
        p2_us = _require_finite_nonneg(t_canon_stage_us, "t_canon_stage_train_us")
        p2_hbm = _require_finite_nonneg(hbm_canon_stage_mb, "hbm_canon_train_mb")
        p3_feasible = False
        p3_us = None
        p3_hbm = None
        p3_peak_act_mb = None
        p3_budget_ok = True
    else:
        p0_us = t_eager_fwd_us
        p0_hbm = hbm_unfused_mb
        # Single-model canonical stage P2: both latency and HBM come from `ev_canon` (NO chimeric splicing!)
        p2_us = t_canon_stage_us
        p2_hbm = hbm_canon_stage_mb
        p3_feasible = bool(bp_raw is not None and bp_raw.get("status") != "infeasible")
        p3_us = _require_finite_nonneg(bp_raw["T_fused_est_us"], "T_fused_est_us") if bp_raw is not None else None
        p3_hbm = _require_finite_nonneg(bp_raw["HBM_fused_MB"], "HBM_fused_MB") if bp_raw is not None else None
        p3_peak_act_mb = None
        p3_budget_ok = True

    # Do NOT unconditionally subtract unverified copies in P1 (Fixes P1-03!):
    # Track unverified copy traffic separately; P1 only deducts guaranteed zero-risk layout thrash copies
    # when a layout plan explicitly verifies eliminating them without introducing downstream copies.
    unverified_copy_us = float(layout_rep["est_explicit_copy_us"])
    unverified_copy_mb = float(layout_rep["total_explicit_copy_mb"])
    p1_us = p0_us
    p1_hbm = p0_hbm

    # Peak extra Split-K workspace across assigned GEMM schedules (reported explicitly alongside activation budget — Fixes P1-10!)
    peak_sched_workspace_mb = (
        max((float(sa["split_k_workspace_mib"]) * (1024.0**2 / 1e6) for sa in schedule_assignments), default=0.0)
        if schedule_assignments
        else 0.0
    )

    # Local epilogue fusion opportunities (reported independently, NEVER subtracted a second time from P3!)
    epilogue_opportunities = [
        {
            "target": ks["target"],
            "instance_count": ks.get("instance_count", 1),
            **ks["epilogue_fusion"],
        }
        for ks in kernel_schedules
        if (ks.get("epilogue_fusion") or {}).get("ops")
    ]

    # Exact float64 candidate tuples before rounding (Fixes P2-01!)
    raw_plans: list[dict[str, Any]] = [
        {
            "plan_id": "P0_baseline_eager",
            "title": "Baseline Eager PyTorch",
            "phase_scope": phase_scope,
            "effort_rank": 0,
            "effort": "none",
            "feasible": True,
            "_raw_us": p0_us,
            "_raw_hbm": p0_hbm,
            "changes": ["Unmodified PyTorch eager execution"],
        },
        {
            "plan_id": "P1_graph_layout_cleanup",
            "title": "PyTorch Graph & Layout Audit (guard-verified copies only)",
            "phase_scope": phase_scope,
            "effort_rank": 1,
            "effort": "low_pytorch",
            "feasible": True,
            "_raw_us": p1_us,
            "_raw_hbm": p1_hbm,
            "potential_unverified_copy_savings_us": round(unverified_copy_us, 3),
            "potential_unverified_copy_savings_mb": round(unverified_copy_mb, 4),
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
            "feasible": True,
            "_raw_us": p2_us,
            "_raw_hbm": p2_hbm,
            "changes": [
                f"Fuse {m_rep['n_kernels']} eager kernels -> {m_rep['n_stages']} stages + CUDA Graph",
                "Canonicalize redundant ops, sibling linear projections, and FlashAttention SDPA",
            ],
        },
    ]
    if bp_raw is not None and p3_us is not None and p3_hbm is not None:
        raw_plans.append(
            {
                "plan_id": "P3_custom_fusion_blueprint",
                "title": "Custom Fusion Blueprint (single-model blueprint cost; local GEMM schedules reported separately)",
                "phase_scope": phase_scope,
                "effort_rank": 3,
                "effort": "high_custom_kernel",
                "feasible": bool(p3_feasible and p3_budget_ok),
                "activation_budget_satisfied": p3_budget_ok,
                "saved_activations_planned_mb": round(p3_peak_act_mb, 4) if p3_peak_act_mb is not None else None,
                "peak_schedule_workspace_mb": round(peak_sched_workspace_mb, 4),
                "_raw_us": p3_us,
                "_raw_hbm": p3_hbm,
                "changes": [
                    f"Partition into {blueprint_summary['n_kernels_fused'] if blueprint_summary else 0} fused blueprint kernel(s)",
                    f"Solved {len(kernel_schedules)} unique GEMM/1x1-Conv schedule(s) across {len(schedule_assignments)} instance(s)",
                ],
            }
        )

    # Check internal bound consistency (never silently clamp regressions!)
    inconsistent_bounds = False
    pareto_frontier: list[str] = []
    best_lat_so_far = float("inf")
    counterfactual_plans: list[dict[str, Any]] = []
    for rp in raw_plans:
        ru = float(rp["_raw_us"])
        rh = float(rp["_raw_hbm"])
        if rp["feasible"] and phase_scope == "fwd" and ru < t_abs_floor_us - 1e-3:
            inconsistent_bounds = True
        if rp["feasible"] and ru < best_lat_so_far:
            pareto_frontier.append(rp["plan_id"])
            best_lat_so_far = ru
        pub = {k: v for k, v in rp.items() if not k.startswith("_")}
        pub["est_latency_us"] = round(ru, 3)
        pub["est_hbm_mb"] = round(rh, 3)
        pub["speedup_vs_baseline_x"] = round(p0_us / max(ru, 1e-9), 3) if p0_us > 0 else None
        counterfactual_plans.append(pub)

    # Honest compiler headroom capture (exclude budget-infeasible P3 too! Fixes R2 P1!)
    if p3_us is None or not (p3_feasible and p3_budget_ok):
        compiler_captures_pct: float | None = None
        headroom_status = "no_comparable_custom_plan"
    elif (p0_us - p3_us) <= 0.1:
        compiler_captures_pct = None
        headroom_status = "no_resolvable_headroom"
    elif p2_us < p3_us:
        compiler_captures_pct = None
        headroom_status = "compiler_outperforms_blueprint"
    else:
        compiler_captures_pct = round(100.0 * (p0_us - p2_us) / (p0_us - p3_us), 1)
        headroom_status = "comparable"

    # Optional Triton autotune + benchmark scaffold
    triton_scaffold: str | None = None
    if emit_triton and kernel_schedules:
        triton_scaffold = _emit_triton_autotune_scaffold(kernel_schedules[0], device, dtype)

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
    trace_ev = (
        "MEASURED"
        if (trace_rep is not None and float(trace_rep.get("gpu_busy_us_per_step", 0.0) or 0.0) > 0.0)
        else ("UNPARSED" if trace_rep is not None else "UNAVAILABLE")
    )

    evidence_tiers = {
        "shapes_strides_dtypes": "STATIC",
        "cta_counts_tails_smem_swizzle_sectors": "DERIVED",
        "register_pressure_occupancy_l2_latency": "ESTIMATED",
        "ptx_instruction_audit": ptx_ev,
        "ptxas_registers_and_spills": ptxas_ev,
        "inductor_source_features": ind_ev,
        "baseline_profiler_trace": trace_ev,
        "paired_candidate_speedup": "UNMEASURED",
    }

    validation_protocol = [
        "1. Numerical parity: validate forward (and backward `gradcheck` if training) against FP32 PyTorch reference before benchmarking.",
        f"2. Compiler check: inspect matched `ptxas --verbose` output for 0 spills and SMEM <= {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}.",
        "3. Pre-GPU audit: run `proofline lint-triton` and `proofline verify-ptx --perf --strict` on generated kernels.",
        "4. Paired idle-GPU benchmark: verify GPU util <= 5% via `nvidia-smi`, benchmark baseline vs candidate on identical inputs/dtype/mode, and reject any regression.",
    ]

    result: dict[str, Any] = {
        "model": raw_dag.name,
        "device": device.name,
        "arch": cap.arch,
        "dtype": dtype,
        "depth": d_norm,
        "execution_contract": {
            "phase_scope": phase_scope,
            "eval_mode": eff_eval_mode,
            "include_backward": include_backward,
            "recompute_policy": recompute_policy if include_backward else None,
            "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
            "max_regs_per_thread": max_regs_per_thread,
        },
        "bounds_summary_us": {
            "T_eager_us": round(t_eager_fwd_us, 3),
            "T_stage_fwd_us": round(t_stage_fwd_us, 3),
            "T_stage_train_us": round(t_stage_train_us, 3),
            "T_canonical_stage_us": round(t_canon_stage_us, 3),
            "T_abs_floor_us": round(t_abs_floor_us, 3),
            "compiler_captures_headroom_pct": compiler_captures_pct,
            "headroom_status": headroom_status,
            "inconsistent_bounds": inconsistent_bounds,
        },
        "canonical_stats": canon_stats,
        "layout_analysis": layout_rep,
        "counterfactual_plans": counterfactual_plans,
        "pareto_frontier_effort_latency": pareto_frontier,
        "pareto_frontier": pareto_frontier,
        "epilogue_fusion_opportunities": epilogue_opportunities,
        "blueprint_summary": blueprint_summary,
        "gemm_schedule_coverage": gemm_coverage_info,
        "kernel_schedules": kernel_schedules,
        "schedule_assignments": schedule_assignments,
        "warp_analysis": warp_summary,
        "instruction_analysis": instruction_summary,
        "external_evidence": external_evidence,
        "triton_scaffold": triton_scaffold,
        "evidence_tiers": evidence_tiers,
        "validation_protocol": validation_protocol,
    }
    return _sanitize_json_tree(result)


def format_optimization_plan(plan: dict[str, Any]) -> str:
    """Format an `optimize_module` report into a crisp, layered human-readable CLI plan."""
    lines: list[str] = []
    b = plan["bounds_summary_us"]
    ec = plan.get("execution_contract") or {}
    lines.append("PROOFLINE · Low-Level Optimization Plan")
    lines.append("=" * 68)
    lines.append(
        f"Model: {plan['model']} | Device: {plan['device']} ({plan['arch']}) | "
        f"Dtype: {plan['dtype']} | Depth: {plan['depth']} | Phase: {ec.get('phase_scope', 'fwd')}"
    )
    cap_pct = b.get("compiler_captures_headroom_pct")
    cap_txt = f"compiler captures ~{cap_pct:.1f}% of headroom" if cap_pct is not None else f"headroom={b.get('headroom_status', 'n/a')}"
    lines.append(
        f"Bounds (us): eager={b['T_eager_us']:.2f} | stage_fwd={b['T_stage_fwd_us']:.2f} | "
        f"canonical={b['T_canonical_stage_us']:.2f} | abs_floor={b['T_abs_floor_us']:.2f} ({cap_txt})"
    )

    lines.append("\n[01] Counterfactual Plans (Single-Model Effort vs Latency Frontier)")
    pareto_set = set(plan.get("pareto_frontier") or ())
    for pl in plan.get("counterfactual_plans") or []:
        star = "*" if pl["plan_id"] in pareto_set else " "
        feas = "" if pl.get("feasible", True) else " [INFEASIBLE]"
        sp = f"{pl['speedup_vs_baseline_x']:5.2f}x" if pl.get("speedup_vs_baseline_x") is not None else "  n/a "
        lines.append(
            f"  {star} {pl['plan_id']:32s} | {pl['est_latency_us']:8.2f} us | "
            f"{pl['est_hbm_mb']:7.2f} MB | {sp} | effort={pl['effort']}{feas}"
        )

    lay = plan.get("layout_analysis") or {}
    lines.append("\n[02] Tensor Layout, Alignment & Implicit Copies")
    lines.append(
        f"  Copies: {lay.get('n_copy_events', 0)} ({lay.get('total_explicit_copy_mb', 0.0):.3f} MB, "
        f"~{lay.get('est_explicit_copy_us', 0.0):.2f} us unverified) | "
        f"Alignment issues: {lay.get('n_alignment_issues', 0)} | "
        f"Warp coalescing hotspots: {lay.get('n_coalescing_hotspots', 0)}"
    )
    for lp in (lay.get("layout_plans") or [])[:3]:
        lines.append(f"  - {lp['title']} [{lp['evidence']}]")
        if lp.get("downstream_guard"):
            lines.append(f"    Guard: {lp['downstream_guard']}")

    kss = plan.get("kernel_schedules") or []
    if kss:
        cov = plan.get("gemm_schedule_coverage") or {}
        lines.append(
            f"\n[03] Competitive Kernel Schedules (solved {cov.get('unique_shapes_solved', len(kss))} unique shape(s), "
            f"{cov.get('assigned_gemm_nodes', len(kss))}/{cov.get('total_eligible_gemm_nodes', len(kss))} eligible nodes, "
            f"{cov.get('flops_coverage_pct', 100.0):.1f}% FLOPs)"
        )
        for ks in kss[:3]:
            pr = ks["problem"]
            inst_n = ks.get("instance_count", 1)
            lines.append(
                f"  Target: {ks['target']} (x{inst_n})  GEMM [{pr['M']}, {pr['K']}] x [{pr['K']}, {pr['N']}] "
                f"(batch={pr['batch']}, {pr['dtype']})"
            )
            ref = ks["baseline_assumed_tile"]
            lines.append(
                f"    Naive ref : {ref['BLOCK_M']}x{ref['BLOCK_N']} -> {ref['cta_count']} CTAs "
                f"(wave={ref['wave_efficiency']*100:.1f}%, M-tail={ref['m_tail_utilization_pct']:.1f}%, "
                f"est={ref['est_us']:.2f} us)"
            )
            for idx_c, c in enumerate(ks.get("top_candidates") or [], 1):
                lines.append(
                    f"    Candidate #{idx_c} [{c['schedule_kind']}]: "
                    f"BM={c['BLOCK_M']} BN={c['BLOCK_N']} BK={c['BLOCK_K']} "
                    f"warps={c['num_warps']} stages={c['num_stages']} split_k={c['split_k']} GROUP_M={c['group_m']} | "
                    f"CTAs={c['cta_count']} (wave={c['wave_efficiency']*100:.1f}%) | "
                    f"SMEM={c['staged_smem_kb']:.1f}/{c['smem_limit_per_cta_kb']:.0f} KiB ({c['smem_swizzle']}) | "
                    f"occ={c['occupancy_pct']:.1f}% | ws={c['split_k_workspace_mib']:.2f} MiB | "
                    f"est={c['est_effective_us']:.2f} us ({c['binding']})"
                )
            for alt in (ks.get("alternatives") or [])[:2]:
                lines.append(
                    f"    Alt [{alt['schedule_kind']}]: "
                    f"{alt['BLOCK_M']}x{alt['BLOCK_N']}x{alt['BLOCK_K']} sk={alt['split_k']} | "
                    f"ws={alt['split_k_workspace_mib']:.2f} MiB ({alt['workspace_vs_weights_pct']:.1f}% of W) | "
                    f"est={alt['est_effective_us']:.2f} us"
                )
            ep = ks.get("epilogue_fusion") or {}
            if ep.get("ops"):
                lines.append(
                    f"    Epilogue candidate: {ep['ops']} via {ep['recommended_backend']} "
                    f"(local opp: {ep['eliminated_hbm_mib']:.3f} MiB, ~{ep['est_saved_us']:.2f} us; not subtracted from P3)"
                )
            rej = ks.get("rejected_candidates") or []
            if rej:
                lines.append(f"    Rejected  : {rej[0]['reason']}")

    ws = plan.get("warp_analysis")
    if ws:
        lines.append("\n[04] Warp, SMEM Swizzle, Register Cliffs & Latency Hiding")
        lines.append(
            f"  Limits: warp_size={ws['warp_size']}, max_warps/SM={ws['max_warps_per_sm']}, "
            f"SMEM/CTA={ws['smem_limit_per_cta_kb']:.0f} KiB, SMEM/SM={ws['smem_limit_per_sm_kb']:.0f} KiB"
        )
        for rc in (ws.get("register_cliff_opportunities") or [])[:3]:
            lines.append(f"  - Reg cliff ({rc['target']}): {rc['action']}")
        z3c = ws.get("z3_schedule_certificate")
        if z3c:
            lines.append(
                f"  - Z3 Schedule Cert ({z3c.get('bound_target')}): status={z3c['status']} "
                f"(solver={z3c['solver']}, matches_best={z3c.get('matches_best_schedule')}, "
                f"roofline_floor={z3c['abs_roofline_floor_us']:.2f} us)"
            )

    ins = plan.get("instruction_analysis")
    if ins:
        lines.append("\n[05] Instruction Pipeline & Numerical Contracts")
        lines.append(f"  ISA: {ins['native_mma_instruction']} | {ins['pipeline_isa_note']}")
        for nc in (ins.get("numerical_contracts") or [])[:2]:
            lines.append(f"  - Accum ({nc['target']}): {nc['recommended_accum']} — {nc['reason']}")

    ext = plan.get("external_evidence") or {}
    if any(ext.values()):
        lines.append("\n[05b] External Compiler / Profiler Evidence")
        pp = ext.get("ptx_performance_audit")
        if pp:
            lines.append(
                f"  - PTX Audit: target={pp['target_arch']} kernels={pp['n_kernels']} "
                f"findings={pp['n_findings']} (high={pp['high_severity_count']})"
            )
        pl = ext.get("ptxas_compiled_audit")
        if pl:
            lines.append(
                f"  - ptxas Log: status={pl.get('status')} evidence={pl.get('evidence')} "
                f"kernels={pl.get('n_kernels')} any_spill={pl.get('any_spill')}"
            )
        ig = ext.get("inductor_gap_audit")
        if ig:
            lines.append(
                f"  - Inductor Gap: {ig['inductor_kernels']} kernels vs {ig['canonical_optimal_nodes']} canonical, "
                f"fusion_breaks={ig['n_fusion_breaks']}"
            )
        tr = ext.get("profiler_trace_audit")
        if tr:
            lines.append(
                f"  - Baseline Trace: gpu_busy={tr.get('gpu_busy_us_per_step')} us/step "
                f"(baseline observed; candidate speedup remains UNMEASURED)"
            )

    lines.append("\n[06] Evidence Provenance & Validation Protocol")
    for k_ev, v_ev in (plan.get("evidence_tiers") or {}).items():
        lines.append(f"  {k_ev:40s}: {v_ev}")
    for step in plan.get("validation_protocol") or []:
        lines.append(f"  {step}")

    if plan.get("triton_scaffold"):
        lines.append("\n[07] Narrowed Triton Autotune & Verification Scaffold")
        lines.append(plan["triton_scaffold"])

    return "\n".join(lines)
