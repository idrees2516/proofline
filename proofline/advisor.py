"""
advisor -- Ranked Computation-Graph Bottleneck & Rewrite Waterfall Advisor.

Bridges the gap between "knowing the idealized roofline lower bound" and "knowing exactly how to
change the computation graph to approach it", for both PyTorch `nn.Module` graphs and
quantized `.gguf` LLM / Hybrid SSM+GQA / Speculative-Decoding graphs.

Detects, quantifies (`saved_us` / `saved_ms`), and ranks concrete graph transformations:
  1. Horizontal sibling projection fusion (`Q+K+V`, `gate+up`, `SSM gate+alpha+beta`),
     explicitly flagging mixed-quantization format blockers (e.g. `Q5_K` vs `IQ4_XS`).
  2. Skinny-matrix SM wave starvation (`CTAs < N_SM`) & Split-K / horizontal packing fixes.
  3. Unfused pointwise / normalization / gating epilogue chains (`Q_unfused - Q_fused`).
  4. Unfused manual `O(N^2)` attention vs online-softmax FlashAttention.
  5. Algebraic zero/identity/CSE redundancies and suboptimal matrix-chain parenthesizations.
  6. Speculative decoding batch-M (`1 + K_spec`) lookup-quant (`IQ4_XS`) kernel dispatch
     penalties (`MMVQ` vs `MMQ` M-tile padding) and optimal draft-length / confidence-threshold sweeps.
"""

from __future__ import annotations

import math
import os
import pathlib
import struct
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from .autodiff_bounds import ComputeDAG, dag_from_torch_module, evaluate_dag_bounds
from .canonical import trace_canonical_dag
from .devices import GPU, GPU_PRESETS, dtype_bytes
from .llm_moe import (
    analyze_gguf_generation,
    analyze_moe_offload_placement,
    inspect_gguf_header,
    scan_gguf_file,
)
from .meter import analyze
from .microarch import fuse_stage_dag


@dataclass(frozen=True)
class GraphPrescription:
    """Single actionable computation-graph optimization ranked by estimated latency savings."""

    rank: int
    category: str
    target: str
    saved_us: float
    share_of_headroom_pct: float
    lossless: bool
    action: str
    details: dict[str, Any]


# GGML quant type IDs -> human-readable names
_GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    30: "BF16",
}

_NONLINEAR_LOOKUP_TYPES = frozenset({16, 17, 18, 19, 20, 21, 22, 23})


def _cta_wave_penalty_s(m: int, n: int, k: int, batch: int, w_flops: float, device: GPU, dtype: Any) -> tuple[float, int, float]:
    """Return `(wave_extra_s, n_ctas, sm_occupancy_ratio)` for a GEMM on `device`."""
    f_eff = float(device.peak_flops(dtype))
    ideal_s = w_flops / max(f_eff, 1e-12)
    n_sm = max(1, int(device.sm_count))
    if n_sm <= 1 or w_flops <= 0:
        return 0.0, 1, 1.0
    tm = 16 if m <= 16 else (64 if m <= 64 else 128)
    tn = 64 if n <= 2048 else 128
    n_ctas = max(1, int(batch) * math.ceil(max(1, m) / tm) * math.ceil(max(1, n) / tn))
    n_waves = math.ceil(n_ctas / n_sm)
    wave_eff = float(n_ctas) / float(n_waves * n_sm)
    wave_s = ideal_s / max(wave_eff, 1e-4)
    return max(0.0, wave_s - ideal_s), n_ctas, min(1.0, float(n_ctas) / float(n_sm))


def advise_torch_graph(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    eager_dispatch: bool = True,
    include_backward: bool = False,
    eval_mode: bool = False,
    memory_budget_mb: float | None = None,
) -> dict[str, Any]:
    """Analyze a PyTorch `nn.Module` and return a ranked waterfall of concrete graph rewrites."""
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    b_elem = float(dtype_bytes(dtype))
    f_eff = float(device.peak_flops(dtype))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)

    m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
    raw_dag: ComputeDAG = dag_from_torch_module(model, example_input, dtype=dtype, gpu=device)
    staged_dag = fuse_stage_dag(raw_dag)
    canon_dag, canon_stats = trace_canonical_dag(model, example_input, dtype=dtype, gpu=device)

    ev_staged = evaluate_dag_bounds(staged_dag, device, phase="forward")
    ev_canon = evaluate_dag_bounds(canon_dag, device, phase="forward")

    t_current_us = float(m_rep["T_eager_us"] if eager_dispatch else m_rep["T_stage_fwd_us"])
    t_stage_us = float(m_rep["T_stage_fwd_us"])
    t_canon_stage_us = float(ev_canon["T_stage_floor_us"])
    t_abs_canon_us = float(ev_canon["T_abs_floor_us"])
    headroom_us = max(0.0, t_current_us - t_canon_stage_us)

    raw_items: list[tuple[str, str, float, bool, str, dict[str, Any]]] = []

    # 1. Pointwise / Epilogue / CUDA-Graph Launch Fusion (`T_eager -> T_stage` + `Q_unfused -> Q_fused`)
    n_unfused_kernels = int(m_rep["n_kernels"])
    n_fused_stages = int(m_rep["n_stages"])
    q_spill_bytes = max(0.0, (float(m_rep["Q_unfused_MB"]) - float(m_rep["Q_fused_MB"])) * 1e6)
    saved_epilogue_s = q_spill_bytes / bw + (
        max(0, n_unfused_kernels - n_fused_stages) * tau_e + n_fused_stages * max(0.0, tau_e - tau_g)
        if eager_dispatch
        else max(0, n_unfused_kernels - n_fused_stages) * tau_g
    )
    if saved_epilogue_s * 1e6 > 0.2 and n_unfused_kernels > n_fused_stages:
        raw_items.append(
            (
                "epilogue_and_graph_fusion",
                f"{n_unfused_kernels} kernels -> {n_fused_stages} fused stages",
                saved_epilogue_s * 1e6,
                True,
                f"Fuse pointwise/norm/residual chains (`torch.compile` / Triton epilogue + CUDA Graph) to eliminate "
                f"{n_unfused_kernels - n_fused_stages} kernel launches and {q_spill_bytes / 1e6:.2f} MB intermediate HBM spills.",
                {
                    "unfused_kernels": n_unfused_kernels,
                    "fused_stages": n_fused_stages,
                    "eliminated_hbm_MB": q_spill_bytes / 1e6,
                },
            )
        )

    # 2. Horizontal Sibling Linear / 1x1-Conv Projection Fusion
    horizontally_fused_node_ids: set[int] = set()
    by_root: dict[Any, list[Any]] = {}
    for node in raw_dag.nodes:
        r_id = node.attrs.get("input_root_id")
        if r_id is not None and node.kind in ("gemm", "conv") and node.requires_grad_param:
            by_root.setdefault(r_id, []).append(node)
    for r_id, sibs in by_root.items():
        if len(sibs) < 2:
            continue
        act_b = float(sibs[0].attrs.get("act_in_bytes", 0.0))
        dup_read_b = act_b * float(len(sibs) - 1)
        # Also check wave tail savings when packing skinny sibling GEMMs together
        wave_before = 0.0
        n_sum = 0
        m_val = int(sibs[0].attrs.get("m", 1))
        k_val = int(sibs[0].attrs.get("k", 1))
        b_val = int(sibs[0].attrs.get("batch", 1))
        w_sum = 0.0
        all_gemm = all(s.kind == "gemm" and "n" in s.attrs for s in sibs)
        if all_gemm:
            for s in sibs:
                wp, _, _ = _cta_wave_penalty_s(
                    int(s.attrs["m"]), int(s.attrs["n"]), int(s.attrs["k"]), int(s.attrs.get("batch", 1)), s.W_fwd, device, dtype
                )
                wave_before += wp
                n_sum += int(s.attrs["n"])
                w_sum += s.W_fwd
            wave_after, _, _ = _cta_wave_penalty_s(m_val, n_sum, k_val, b_val, w_sum, device, dtype)
            wave_saved_s = max(0.0, wave_before - wave_after)
        else:
            wave_saved_s = 0.0

        saved_sib_s = dup_read_b / bw + float(len(sibs) - 1) * tau_g + wave_saved_s
        sib_ids = [s.id for s in sibs]
        horizontally_fused_node_ids.update(sib_ids)
        names = "+".join(f"{s.name}(id={s.id})" for s in sibs[:4]) + ("..." if len(sibs) > 4 else "")
        raw_items.append(
            (
                "horizontal_sibling_fusion",
                names,
                saved_sib_s * 1e6,
                True,
                f"Concatenate {len(sibs)} sibling projections sharing input activation into one combined weight matrix "
                f"to save {dup_read_b / 1e6:.2f} MB duplicate reads, {len(sibs) - 1} barriers, and {wave_saved_s * 1e6:.2f} us SM wave tail waste.",
                {"n_siblings": len(sibs), "node_ids": sib_ids, "saved_read_MB": dup_read_b / 1e6},
            )
        )

    # 3. Manual Unfused O(N^2) Attention -> FlashAttention
    if int(canon_stats.get("manual_sdpa_collapsed", 0)) > 0:
        sdpa_mb = float(canon_stats["manual_sdpa_saved_MB"])
        n_col = int(canon_stats["manual_sdpa_collapsed"])
        saved_sdpa_us = (sdpa_mb * 1e6 / bw + 3.0 * n_col * tau_g) * 1e6
        raw_items.append(
            (
                "flash_attention_fusion",
                f"{n_col} manual QK^T->Softmax->PV subgraph(s)",
                saved_sdpa_us,
                True,
                f"Replace manual `(Q @ K.transpose(-2, -1)) * scale -> softmax -> @ V` with `F.scaled_dot_product_attention` "
                f"to eliminate {sdpa_mb:.2f} MB of O(N^2) intermediate HBM materialization.",
                {"subgraphs": n_col, "saved_MB": sdpa_mb},
            )
        )

    # 4. Algebraic Zero/Identity Elimination, CSE/LICM, Matrix-Chain DP & Eval BN Folding
    alg_saved_gflop = (
        float(canon_stats.get("zero_identity_eliminated_GFLOP", 0.0))
        + float(canon_stats.get("cse_eliminated_GFLOP", 0.0))
        + float(canon_stats.get("assoc_saved_GFLOP", 0.0))
        + float(canon_stats.get("eval_bn_folded", 0)) * 0.0
        + float(canon_stats.get("eval_bn_saved_GFLOP", 0.0))
    )
    alg_ops = (
        int(canon_stats.get("zero_identity_eliminated_ops", 0))
        + int(canon_stats.get("cse_eliminated_ops", 0))
        + int(canon_stats.get("dce_pruned_ops", 0))
        + int(canon_stats.get("eval_bn_folded", 0))
        + int(canon_stats.get("assoc_chains_canonicalized", 0))
    )
    if alg_ops > 0 or alg_saved_gflop > 1e-6:
        saved_alg_us = max((alg_saved_gflop * 1e9) / f_eff, alg_ops * tau_g) * 1e6
        raw_items.append(
            (
                "canonical_algebraic_simplification",
                f"{alg_ops} redundant/reassociable ops",
                saved_alg_us,
                True,
                f"Apply `optimize_fx_module` / canonical graph cleanup (zero-state unrolling, loop-invariant hoisting, "
                f"eval Conv+BN folding, and Matrix-Chain DP) to cut {alg_saved_gflop:.4f} GFLOPs across {alg_ops} ops.",
                dict(canon_stats),
            )
        )

    # 5. Standalone Skinny-Matrix SM Wave Starvation (`CTAs < 0.5 * N_SM`, solved via real schedule competition!)
    from .layout_analyzer import analyze_dag_layouts
    from .schedule_solver import solve_gemm_schedule

    skinny_nodes: list[dict[str, Any]] = []
    skinny_saved_us = 0.0
    skinny_strategy_hints: list[str] = []
    for node in raw_dag.nodes:
        if node.id in horizontally_fused_node_ids:
            continue
        if node.kind == "gemm" and all(k in node.attrs for k in ("m", "n", "k")):
            m_v, n_v, k_v = int(node.attrs["m"]), int(node.attrs["n"]), int(node.attrs["k"])
            b_v = int(node.attrs.get("batch", 1))
            wp_s, n_ctas, occ = _cta_wave_penalty_s(m_v, n_v, k_v, b_v, node.W_fwd, device, dtype)
            if occ < 0.5 and wp_s * 1e6 > 0.2:
                gs = solve_gemm_schedule(
                    m_v, n_v, k_v, batch=b_v, dtype=dtype, device=device, top_k=2,
                    target_name=f"{node.name}(id={node.id})",
                )
                best_s = gs.get("best_schedule")
                realizable_us = float(gs.get("est_saved_vs_naive_us", 0.0))
                if realizable_us <= 0.05:
                    realizable_us = min(wp_s * 1e6, max(0.0, wp_s * 1e6 * 0.5))
                skinny_saved_us += realizable_us
                entry = {
                    "id": node.id,
                    "shape_mnk": (m_v, n_v, k_v),
                    "naive_ctas": n_ctas,
                    "sm_occ": round(occ, 3),
                    "realizable_saved_us": round(realizable_us, 3),
                }
                if best_s is not None:
                    entry["best_schedule"] = {
                        "kind": best_s["schedule_kind"],
                        "tile": (best_s["BLOCK_M"], best_s["BLOCK_N"], best_s["BLOCK_K"]),
                        "split_k": best_s["split_k"],
                        "ctas": best_s["cta_count"],
                        "wave_efficiency": best_s["wave_efficiency"],
                        "workspace_mib": best_s["split_k_workspace_mib"],
                    }
                    if len(skinny_strategy_hints) < 2:
                        skinny_strategy_hints.append(
                            f"{best_s['schedule_kind']} {best_s['BLOCK_M']}x{best_s['BLOCK_N']}x{best_s['BLOCK_K']} "
                            f"(split_k={best_s['split_k']}, {best_s['cta_count']} CTAs, ws={best_s['split_k_workspace_mib']:.2f} MiB)"
                        )
                skinny_nodes.append(entry)
    if skinny_nodes:
        hint_str = f" Top solved candidate(s): {'; '.join(skinny_strategy_hints)}." if skinny_strategy_hints else ""
        raw_items.append(
            (
                "sm_wave_starvation_split_k",
                f"{len(skinny_nodes)} skinny GEMM node(s) (<50% of {device.sm_count} SMs)",
                skinny_saved_us,
                True,
                f"Retile narrow projections or use Split-K/Stream-K (pricing FP32 workspace & reduction cost) on "
                f"{len(skinny_nodes)} GEMM(s) launching fewer CTAs than {device.sm_count} SMs.{hint_str}",
                {"skinny_nodes": skinny_nodes[:8], "node_ids": [sn["id"] for sn in skinny_nodes]},
            )
        )

    # 5b. Tensor Layout, Implicit Copy Materialization & Vector Alignment Diagnostics
    layout_rep = analyze_dag_layouts(raw_dag, device)
    if float(layout_rep["est_explicit_copy_us"]) > 0.2 or layout_rep["coalescing_hotspots"] or layout_rep["alignment_issues"]:
        n_cp = int(layout_rep["n_copy_events"])
        n_coal = int(layout_rep["n_coalescing_hotspots"])
        n_al = int(layout_rep["n_alignment_issues"])
        lay_saved_us = float(layout_rep["est_explicit_copy_us"])
        parts_lbl: list[str] = []
        if n_cp:
            parts_lbl.append(f"{n_cp} copy/layout op(s) ({layout_rep['total_explicit_copy_mb']:.2f} MB)")
        if n_coal:
            parts_lbl.append(f"{n_coal} warp-coalescing hotspot(s)")
        if n_al:
            parts_lbl.append(f"{n_al} sub-16B alignment issue(s)")
        plan_hint = (
            layout_rep["layout_plans"][0]["title"]
            if layout_rep["layout_plans"]
            else "Eliminate layout-thrash `.contiguous()` copies and align innermost dims to 16B for `LDG.128`/TMA."
        )
        raw_items.append(
            (
                "tensor_layout_and_coalescing",
                ", ".join(parts_lbl),
                max(0.25, lay_saved_us) if (n_cp or n_coal or n_al) else 0.0,
                True,
                f"{plan_hint} (DERIVED stride/sector audit; verify downstream op layout compatibility before changing memory_format).",
                {
                    "n_copy_events": n_cp,
                    "total_explicit_copy_mb": layout_rep["total_explicit_copy_mb"],
                    "n_coalescing_hotspots": n_coal,
                    "n_alignment_issues": n_al,
                    "layout_plans": layout_rep["layout_plans"][:3],
                },
            )
        )

    # 6. Weight-Shared Recurrent Loop L2 Residency & CUDA Graph Replay
    if int(m_rep.get("max_param_reuse_steps", 1)) >= 3 and bool(m_rep.get("l2_recurrent_resident", False)):
        saved_l2_us = max(0.0, float(m_rep["T_stage_fwd_us"]) - float(m_rep["T_stage_l2_recurrent_us"]))
        if saved_l2_us > 0.2:
            raw_items.append(
                (
                    "recurrent_l2_residency_and_cudagraph",
                    f"{m_rep['max_param_reuse_steps']}-step weight-shared loop ({m_rep['repeated_param_MB']:.2f} MB reused in L2)",
                    saved_l2_us,
                    True,
                    f"Capture the {m_rep['max_param_reuse_steps']}-step weight-shared rollout inside `torch.cuda.CUDAGraph` "
                    f"(on a dedicated stream with `capture_error_mode='thread_local'`; disable background `DataLoader(pin_memory=True)` "
                    f"during capture) so shared weights stay resident in the {device.sram_bytes / 1e6:.0f} MB L2 cache across steps "
                    f"instead of paying Python dispatch and cold HBM reload overhead.",
                    {
                        "reuse_steps": m_rep["max_param_reuse_steps"],
                        "reused_param_MB": round(float(m_rep["repeated_param_MB"]), 3),
                        "T_l2_recurrent_us": round(float(m_rep["T_stage_l2_recurrent_us"]), 3),
                    },
                )
            )

    # 7. cuSOLVER Sequential Panel Decompositions (`linalg.qr` / `svd` / `cholesky`) & Host Sync Barriers
    linalg_nodes = [n for n in raw_dag.nodes if n.kind == "linalg_decomp"]
    if linalg_nodes:
        total_sync_calls = sum(int(v) for v in m_rep.get("host_sync_ops", {}).values())
        panel_steps_tot = sum(max(0, int(n.attrs.get("panel_serial_steps", 1)) - 1) for n in linalg_nodes)
        linalg_ser_us = panel_steps_tot * 0.25 * tau_g * 1e6 + total_sync_calls * tau_e * 1e6
        small_rank = [n for n in linalg_nodes if int(n.attrs.get("matrix_rank_min", 999)) <= 64]
        raw_items.append(
            (
                "linalg_panel_serialization_and_sync",
                f"{len(linalg_nodes)} decomposition op(s) ({', '.join(sorted({n.name for n in linalg_nodes}))})",
                max(0.5, linalg_ser_us),
                len(small_rank) == 0,
                f"cuSOLVER panel factorizations incur O(rank) intra-kernel panel dependencies and {total_sync_calls} implicit host error-check sync(s) "
                f"(blocking `CUDAGraph` capture). For small subspace rank <= 64, compare fixed-step Tensor-Core "
                f"Newton-Schulz / Cayley / Gram-Schmidt orthogonalization.",
                {
                    "count": len(linalg_nodes),
                    "small_rank_count": len(small_rank),
                    "total_host_sync_calls": total_sync_calls,
                    "host_sync_ops": m_rep.get("host_sync_ops", {}),
                },
            )
        )

    # 8. Irregular Point-Cloud / Graph Scatter Atomic Contention (`index_add`, `scatter_reduce`)
    high_fanin_scatters = [
        n for n in raw_dag.nodes if n.kind == "scatter_atomic" and float(n.attrs.get("atomic_fan_in", 1.0)) >= 4.0
    ]
    if high_fanin_scatters:
        max_fi = max(float(n.attrs.get("atomic_fan_in", 1.0)) for n in high_fanin_scatters)
        scat_bytes = sum(n.Q_fwd for n in high_fanin_scatters)
        # Random atomic RMW contention penalty (~3x slower effective BW than sorted segment-reduce)
        saved_scat_us = (2.0 * scat_bytes / bw) * 1e6
        raw_items.append(
            (
                "scatter_atomic_contention_csr",
                f"{len(high_fanin_scatters)} scatter/index_add node(s) (max fan-in={max_fi:.1f} edges/node)",
                max(0.5, saved_scat_us),
                True,
                f"Sort edge indices by destination node once per graph and replace random `index_add`/`scatter_reduce` "
                f"(fan-in {max_fi:.1f}) with coalesced CSR segment reduction to avoid L2 atomic RMW serialization.",
                {"count": len(high_fanin_scatters), "max_fan_in": round(max_fi, 2)},
            )
        )

    backward_summary: dict[str, Any] | None = None
    joint_headroom_us = 0.0
    if include_backward:
        from .fusion_blueprint import plan_fusion_blueprint

        dt_str = str(dtype).replace("torch.", "")
        dag_bwd = dag_from_torch_module(
            model,
            example_input,
            dtype=dtype,
            gpu=device,
            input_requires_grad=True,
            eval_mode=bool(eval_mode),
            enable_grad=True,
        )
        bwd_err = dag_bwd.notes.get("trace_error")
        if bwd_err:
            raise ValueError(f"Backward trace failed for {model.__class__.__name__}: {bwd_err}")

        bp_store = plan_fusion_blueprint(
            model,
            example_input,
            gpu=device,
            dtype=dt_str,
            eval_mode=bool(eval_mode),
            include_backward=True,
            recompute_policy="store_all",
            memory_budget_mb=memory_budget_mb,
        )
        if bp_store.get("status") == "trace_error":
            raise ValueError(
                f"Backward blueprint (store_all) trace failed for {model.__class__.__name__}: "
                f"{bp_store.get('trace_error')}"
            )
        bp_remat = plan_fusion_blueprint(
            model,
            example_input,
            gpu=device,
            dtype=dt_str,
            eval_mode=bool(eval_mode),
            include_backward=True,
            recompute_policy="recompute_cheap",
            memory_budget_mb=memory_budget_mb,
        )
        if bp_remat.get("status") == "trace_error":
            raise ValueError(
                f"Backward blueprint (recompute_cheap) trace failed for {model.__class__.__name__}: "
                f"{bp_remat.get('trace_error')}"
            )

        bwd_infeasible = bool(bp_store.get("status") == "infeasible" or bp_remat.get("status") == "infeasible")
        ts_store = bp_store.get("training_step_summary") or {}
        ts_remat = bp_remat.get("training_step_summary") or {}
        f_alu = float(device.peak_flops("fp32"))

        live_bwd_op_ids: set[int] = {
            int(oid)
            for bk in (bp_remat.get("backward_kernels") or ())
            for oid in (bk.get("op_ids") or ())
            if bk.get("bwd_role") != "remat"
        }
        w_bwd_dx_tot = float(sum(n.W_bwd_dx for n in dag_bwd.nodes if n.id in live_bwd_op_ids))
        w_bwd_dw_tot = float(sum(n.W_bwd_dw for n in dag_bwd.nodes if n.id in live_bwd_op_ids))
        w_bwd_tot = w_bwd_dx_tot + w_bwd_dw_tot
        dw_share = (w_bwd_dw_tot / w_bwd_tot) if w_bwd_tot > 0.0 else 0.0

        store_mb = float(ts_store.get("saved_activations_planned_mb", 0.0))
        remat_mb = float(ts_remat.get("saved_activations_planned_mb", 0.0))
        mem_saved_mb = max(0.0, store_mb - remat_mb)
        extra_remat_gf = float(ts_remat.get("recompute_extra_gflop", 0.0))
        remat_comp_us = (extra_remat_gf * 1e9 / max(f_alu, 1e-12)) * 1e6
        # Compare actual complete step times of the two feasible plans (never overcredit cut forward writes!)
        t_step_store = float(ts_store.get("t_step_fused_us", 0.0))
        t_step_remat = float(ts_remat.get("t_step_fused_us", 0.0))
        net_remat_saved_us = t_step_store - t_step_remat
        hbm_saved_us = max(0.0, net_remat_saved_us + remat_comp_us)

        t_bwd_ser = float(ts_remat.get("t_bwd_fused_serial_us", 0.0))
        t_bwd_ov = float(ts_remat.get("t_bwd_fused_overlapped_us", 0.0))
        dw_overlap_saved_us = max(0.0, t_bwd_ser - t_bwd_ov)
        n_dw_k = int(ts_remat.get("n_bwd_dw_kernels", 0))

        if bwd_infeasible:
            infeas_kids = [
                str(bk["kernel_id"])
                for bk in (bp_remat.get("backward_kernels") or [])
                if bk.get("infeasible")
            ]
            raw_items.append(
                (
                    "backward_kernel_infeasible",
                    f"Infeasible backward tile ({', '.join(infeas_kids) if infeas_kids else 'SMEM/reg limit exceeded'})",
                    0.0,
                    True,
                    "Backward kernel(s) exceed per-SM SMEM or hardware register residency limits on this device; "
                    "time-saving backward prescriptions are suppressed until head dim / tile size / precision is reduced.",
                    {"infeasible_kernels": infeas_kids},
                )
            )
        else:
            joint_headroom_us = max(
                0.0,
                float(ts_remat.get("t_step_unfused_us", 0.0)) - float(ts_remat.get("t_step_fused_us", 0.0)),
            )

            # 9. Backward Activation Checkpointing (`store_all` vs `recompute_cheap`)
            if mem_saved_mb > 1e-6:
                raw_items.append(
                    (
                        "backward_activation_rematerialization",
                        f"Activation checkpointing ({store_mb:.2f} -> {remat_mb:.2f} MB, -{mem_saved_mb:.2f} MB)",
                        round(max(0.0, net_remat_saved_us), 3),
                        True,
                        f"Switch backward activation policy from `store_all` ({store_mb:.2f} MB) to `recompute_cheap` "
                        f"({remat_mb:.2f} MB) to save {mem_saved_mb:.2f} MB activation VRAM at a cost of "
                        f"{extra_remat_gf:.4f} GFLOP ({remat_comp_us:.1f} us) recomputation "
                        f"(step time delta {net_remat_saved_us:+.1f} us/step).",
                        {
                            "store_all_MB": round(store_mb, 4),
                            "recompute_cheap_MB": round(remat_mb, 4),
                            "activation_memory_saved_MB": round(mem_saved_mb, 4),
                            "extra_recompute_GFLOP": round(extra_remat_gf, 4),
                            "hbm_saved_us": round(hbm_saved_us, 3),
                            "recompute_cost_us": round(remat_comp_us, 3),
                            "net_time_delta_us": round(net_remat_saved_us, 3),
                        },
                    )
                )

            # 10. Backward `dW` Parallel Stream Overlap (emit ONLY when actual overlap saving > 1e-3 us!)
            if w_bwd_dw_tot > 0.0 and n_dw_k > 0 and dw_overlap_saved_us > 1e-3:
                raw_items.append(
                    (
                        "backward_dw_parallel_overlap",
                        f"{n_dw_k} parallel dW kernel(s) ({dw_share * 100:.1f}% of backward FLOPs)",
                        round(dw_overlap_saved_us, 3),
                        True,
                        f"Schedule {n_dw_k} parameter-gradient (`dW`) kernels ({dw_share * 100:.1f}% of backward compute) "
                        f"on an async side stream overlapped with the serial `dX` critical chain "
                        f"(serial={t_bwd_ser:.1f} us -> overlapped={t_bwd_ov:.1f} us).",
                        {
                            "dw_work_share": round(dw_share, 4),
                            "W_bwd_dx_GFLOP": round(w_bwd_dx_tot / 1e9, 4),
                            "W_bwd_dw_GFLOP": round(w_bwd_dw_tot / 1e9, 4),
                            "n_bwd_dw_kernels": n_dw_k,
                            "t_bwd_serial_us": round(t_bwd_ser, 2),
                            "t_bwd_overlapped_us": round(t_bwd_ov, 2),
                        },
                    )
                )

            # 11. FlashAttention Backward Compact `LSE` Saving (ONLY when manual unfused attention was collapsed!)
            lse_entries = [
                sa for sa in (bp_remat.get("saved_activations") or [])
                if sa.get("decision") == "lse_compact"
            ]
            lse_hbm_saved_b = float(sum(float(sa.get("hbm_saved_vs_store_all_bytes", 0.0)) for sa in lse_entries))
            n_manual_sdpa = int(canon_stats.get("manual_sdpa_collapsed", 0))
            if lse_entries and lse_hbm_saved_b > 0.0 and n_manual_sdpa > 0:
                lse_tot_b = float(sum(float(sa.get("bytes", 0.0)) for sa in lse_entries))
                lse_saved_us = (lse_hbm_saved_b / bw) * 1e6
                raw_items.append(
                    (
                        "backward_flash_attention_lse",
                        f"{len(lse_entries)} FlashAttention LSE buffer(s) ({lse_tot_b / 1e6:.3f} MB fp32)",
                        round(lse_saved_us, 3),
                        True,
                        f"Save compact FP32 `LSE [B, H_q, N_q]` ({lse_tot_b / 1e6:.3f} MB) instead of O(N^2) attention "
                        f"probabilities (eliminates {lse_hbm_saved_b / 1e6:.2f} MB HBM save+reload) and pair `Preprocess D` "
                        "with deterministic `dQ` buffer FlashAttention backward.",
                        {
                            "n_flash_attn_bwd": len(lse_entries),
                            "lse_saved_MB": round(lse_tot_b / 1e6, 4),
                            "avoided_score_hbm_MB": round(lse_hbm_saved_b / 1e6, 4),
                        },
                    )
                )

            # 12. DWConv / Spatial `dW` 2-Stage Deterministic Reduction
            spatial_dw_kernels = [
                bk for bk in (bp_remat.get("backward_kernels") or [])
                if bk.get("backend") == "triton_spatial_dw_reduce"
            ]
            if spatial_dw_kernels:
                sp_saved_us = float(
                    sum(max(0.0, float(bk.get("T_unfused_us", 0.0)) - float(bk.get("T_fused_us", 0.0))) for bk in spatial_dw_kernels)
                )
                raw_items.append(
                    (
                        "backward_spatial_dw_two_stage_reduce",
                        f"{len(spatial_dw_kernels)} spatial 2-stage dW reduction kernel(s)",
                        round(sp_saved_us, 3),
                        True,
                        f"Isolate spatial weight gradients ({len(spatial_dw_kernels)} DWConv/spatial kernel(s)) into "
                        "separate 2-stage deterministic tree-reduction kernels (`triton_spatial_dw_reduce`) instead of "
                        "full-spatial `(B, H, W)` global `atomicAdd` inside the 2D SRAM halo `dX` kernel.",
                        {
                            "n_spatial_dw_kernels": len(spatial_dw_kernels),
                            "kernel_ids": [bk["kernel_id"] for bk in spatial_dw_kernels],
                        },
                    )
                )

        backward_summary = {
            "status": "infeasible" if bwd_infeasible else "ok",
            "infeasible": bwd_infeasible,
            "eval_mode": bool(eval_mode),
            "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
            "saved_activations_store_all_mb": round(store_mb, 4),
            "saved_activations_recompute_cheap_mb": round(remat_mb, 4),
            "activation_memory_saved_mb": round(mem_saved_mb, 4),
            "recompute_extra_gflop": round(extra_remat_gf, 4),
            "dw_work_share": round(dw_share, 4),
            "t_bwd_fused_serial_us": round(t_bwd_ser, 2),
            "t_bwd_fused_overlapped_us": round(t_bwd_ov, 2),
            "t_step_unfused_us": round(float(ts_remat.get("t_step_unfused_us", 0.0)), 2),
            "t_step_fused_us": round(t_step_remat, 2),
            "n_bwd_kernels": int(ts_remat.get("n_bwd_kernels", 0)),
            "n_bwd_dx_kernels": int(ts_remat.get("n_bwd_dx_kernels", 0)),
            "n_bwd_dw_kernels": n_dw_k,
            "joint_headroom_us": round(joint_headroom_us, 3),
        }

    raw_items.sort(key=lambda x: x[2], reverse=True)
    fwd_only_sum = sum(x[2] for x in raw_items if not x[0].startswith("backward_"))
    fwd_denom = max(headroom_us, fwd_only_sum, 1e-9)
    waterfall_denom = (joint_headroom_us if joint_headroom_us > 1e-9 else fwd_denom) if include_backward else fwd_denom
    if include_backward and backward_summary is not None:
        backward_summary["waterfall_headroom_denom_us"] = round(waterfall_denom, 3)

    def _share_pct(sav_us: float) -> float:
        if waterfall_denom > 1e-9:
            return round(min(100.0, 100.0 * sav_us / waterfall_denom), 1)
        return 0.0 if sav_us <= 0.0 else 100.0

    prescriptions = [
        GraphPrescription(
            rank=idx + 1,
            category=cat,
            target=tgt,
            saved_us=round(sav, 3),
            share_of_headroom_pct=_share_pct(sav),
            lossless=lossless,
            action=act,
            details=det,
        )
        for idx, (cat, tgt, sav, lossless, act, det) in enumerate(raw_items)
    ]

    out_report: dict[str, Any] = {
        "model": raw_dag.name,
        "device": device.name,
        "dtype": str(dtype),
        "T_current_us": round(t_current_us, 3),
        "T_stage_fused_us": round(t_stage_us, 3),
        "T_canonical_stage_us": round(t_canon_stage_us, 3),
        "T_abs_floor_us": round(t_abs_canon_us, 3),
        "optimizable_headroom_us": round(headroom_us, 3),
        "potential_speedup_x": round(t_current_us / max(t_canon_stage_us, 1e-9), 3),
        "prescriptions": [asdict(p) for p in prescriptions],
    }
    if include_backward and backward_summary is not None:
        out_report["include_backward"] = True
        out_report["backward_summary"] = backward_summary
    return out_report


def _scan_gguf_tensors_full(
    gguf_path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]]]:
    """Return `(header_info, {tensor_name: (dims, ggml_type_id, exact_payload_bytes)})` via shared checked parser."""
    _, tmap, _ = scan_gguf_file(gguf_path)
    return inspect_gguf_header(gguf_path), tmap


def advise_gguf_graph(
    gguf_path: str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    prompt_len: int = 1024,
    gen_len: int = 256,
    kv_dtype: str = "q4_0",
    context_capacity: int | None = None,
    draft_gguf_path: str | os.PathLike[str] | None = None,
    spec_tokens: int = 0,
    mean_accept_len: float | None = None,
    measured_cycle_ms: float | None = None,
) -> dict[str, Any]:
    """Inspect every layer/tensor of a `.gguf` model (+ optional speculative draft) and rank
    concrete computation-graph & speculative-dispatch optimizations by `saved_us` per pass/cycle.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    hdr, tmap = _scan_gguf_tensors_full(gguf_path)
    base_rep = analyze_gguf_generation(
        gguf_path,
        device,
        prompt_len=prompt_len,
        gen_len=gen_len,
        kv_dtype=kv_dtype,
        context_capacity=context_capacity,
        draft_gguf_path=draft_gguf_path,
        spec_tokens=spec_tokens,
        expected_accept_tokens=mean_accept_len,
    )

    n_layers = int(hdr["n_backbone_layers"])
    n_ssm = int(hdr["n_ssm_layers"])
    n_full = int(hdr["n_full_attn_layers"])
    n_sm = max(1, int(device.sm_count))
    bw = float(device.BW)
    tau_k = max(float(device.tau_graph) * 3.0, 2.8e-6)  # Typical per-node ggml CUDA stream dispatch + barrier step
    m_batch = 1 + max(0, int(spec_tokens))

    raw_items: list[tuple[str, str, float, bool, str, dict[str, Any]]] = []

    # 1. Analyze per-layer sibling groups & mixed-quantization fusion blockers
    same_type_merges = 0
    mixed_type_blockers: list[dict[str, Any]] = []
    skinny_launches = 0
    skinny_wave_us = 0.0
    ffn_merges = 0
    ffn_inter_bytes = 0
    nonlinear_bytes = 0
    active_bytes = max(1, int(hdr["active_dense_weight_bytes"]))

    for nm, (dims, tt, b_sz) in tmap.items():
        if nm == "token_embd.weight" or ".nextn." in nm:
            continue
        if tt in _NONLINEAR_LOOKUP_TYPES:
            nonlinear_bytes += b_sz
        if len(dims) == 2 and nm.startswith("blk."):
            lay_idx = int(nm.split(".")[1])
            if lay_idx >= n_layers:
                continue
            out_rows = int(dims[1])
            n_ctas = math.ceil(out_rows / 64)
            if n_ctas < n_sm // 2:
                skinny_launches += 1
                # Tail/under-occupied wave overhead proportional to idle SM fraction on small-N kernel
                idle_frac = 1.0 - (float(n_ctas) / float(n_sm))
                skinny_wave_us += (tau_k * 1e6) * (0.6 + idle_frac)

    for lay in range(n_layers):
        prefix = f"blk.{lay}."
        # Group A: Input-norm fan-out (`attn_q`, `attn_k`, `attn_v` OR `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`)
        attn_sibs = [
            (k[len(prefix) :], tmap[k][0], tmap[k][1])
            for k in (
                f"{prefix}attn_q.weight",
                f"{prefix}attn_k.weight",
                f"{prefix}attn_v.weight",
                f"{prefix}attn_qkv.weight",
                f"{prefix}attn_gate.weight",
                f"{prefix}ssm_alpha.weight",
                f"{prefix}ssm_beta.weight",
            )
            if k in tmap
        ]
        if len(attn_sibs) >= 2:
            types_present = {tt for _, _, tt in attn_sibs}
            by_tt: dict[int, list[str]] = {}
            for sub_nm, _, tt in attn_sibs:
                by_tt.setdefault(tt, []).append(sub_nm)
            for tt, sub_list in by_tt.items():
                if len(sub_list) >= 2:
                    same_type_merges += len(sub_list) - 1
            if len(types_present) > 1 and len(mixed_type_blockers) < 4:
                mixed_type_blockers.append(
                    {
                        "layer": lay,
                        "tensors": {sub_nm: _GGML_TYPE_NAMES.get(tt, str(tt)) for sub_nm, _, tt in attn_sibs},
                    }
                )

        # Group B: FFN post-norm fan-out (`ffn_gate` + `ffn_up`)
        gk, uk = f"{prefix}ffn_gate.weight", f"{prefix}ffn_up.weight"
        if gk in tmap and uk in tmap and tmap[gk][1] == tmap[uk][1]:
            ffn_merges += 1
            d_ff_l = int(tmap[gk][0][1])
            # Eliminates 1 GEMM launch + 1 separate SwiGLU binary kernel + intermediate `(M, 2*d_ff)` FP32/FP16 read+write
            ffn_inter_bytes += m_batch * 3 * d_ff_l * 2

    # Prescription A: Speculative Batch `M = 1 + spec_tokens` Nonlinear Lookup Quant (`IQ4_XS`) Dispatch
    nonlinear_share = float(nonlinear_bytes) / float(active_bytes)
    if spec_tokens > 0 and nonlinear_share > 0.3:
        floor_cycle_ms = float(base_rep["speculative"]["cycle_floor_ms"])
        # Estimate `M > 1` lookup-table dequant + MMQ tile-alignment overhead (or calibrate to measured gap if provided)
        est_mmq_waste_us = floor_cycle_ms * 1e3 * nonlinear_share * (0.42 if m_batch <= 8 else 0.78)
        if measured_cycle_ms is not None and measured_cycle_ms > floor_cycle_ms:
            gap_us = (measured_cycle_ms - floor_cycle_ms) * 1e3
            est_mmq_waste_us = min(est_mmq_waste_us, 0.48 * gap_us)
        raw_items.append(
            (
                "small_batch_lookup_gemv_specialization",
                f"{nonlinear_share * 100:.1f}% nonlinear lookup weights (`IQ*`) at verify batch M={m_batch}",
                est_mmq_waste_us,
                True,
                f"Keep verify batch M={m_batch} <= 8 inside register-reused multi-column `MMVQ` (1 superblock load + "
                f"1 codebook lookup broadcast across all {m_batch} verify columns) instead of padded `MMQ` tiles, "
                f"and avoid `spec_tokens >= 8` (`M >= 9`) which crosses `MMVQ_MAX_BATCH_SIZE=8`.",
                {
                    "verify_batch_M": m_batch,
                    "nonlinear_weight_share": round(nonlinear_share, 4),
                    "mmvq_max_batch_cliff": 8,
                },
            )
        )

    # Prescription B: Horizontal Sibling Merging (`ffn_gate+up`, `attn_gate+ssm_alpha+ssm_beta`, `attn_q+k`) + Mixed-Type Unification
    total_same_merges = same_type_merges + ffn_merges * 2  # GEMM merge + fused SwiGLU epilogue
    if total_same_merges > 0 or skinny_wave_us > 0:
        act_reload_bytes = (same_type_merges + ffn_merges) * m_batch * int(hdr["d_model"]) * 4 + ffn_inter_bytes
        saved_horiz_us = total_same_merges * (tau_k * 1e6) + skinny_wave_us + (act_reload_bytes / bw) * 1e6
        blocker_note = (
            f" Unifying mixed quant types ({mixed_type_blockers[0]['tensors']}) unlocks full single-GEMM QKV/SSM input fusion."
            if mixed_type_blockers
            else ""
        )
        raw_items.append(
            (
                "horizontal_gguf_tensor_fusion",
                f"{ffn_merges} FFN gate+up pairs + {same_type_merges} attn/SSM siblings ({skinny_launches} skinny CTAs<{n_sm // 2})",
                saved_horiz_us,
                True,
                f"Pre-concatenate same-quant sibling tensors (`ffn_gate+ffn_up`, `attn_gate+ssm_alpha+ssm_beta`, `attn_q+attn_k`) "
                f"offline in GGUF + fuse SwiGLU epilogue to cut {total_same_merges} kernel launches and eliminate {skinny_launches} "
                f"SM-starved narrow projections (e.g. `N=48` on {n_sm} SMs).{blocker_note}",
                {
                    "ffn_gate_up_pairs": ffn_merges,
                    "attn_ssm_same_type_merges": same_type_merges,
                    "skinny_kernel_launches": skinny_launches,
                    "mixed_quant_blockers_sample": mixed_type_blockers,
                },
            )
        )

    # Prescription C: Hybrid SSM / Gated-DeltaNet Persistent Kernel Fusion
    if n_ssm > 0:
        # Each SSM layer currently dispatches ~5 separate ggml ops (conv1d, l2norm, exp/decay, delta state rw, gated norm)
        ssm_state_bytes = 2.0 * float(n_ssm * int(hdr["ssm_heads"]) * (int(hdr["ssm_inner_size"]) // max(1, int(hdr["ssm_heads"]))) * int(hdr["ssm_state_size"]) * 4)
        inter_ssm_act_bytes = float(n_ssm * m_batch * int(hdr["ssm_inner_size"]) * 4 * 4)
        # Converting FP32 recurrent state to BF16/FP16 halves the 302 MB state HBM traffic + fusing 5 ops -> 1 kernel
        saved_ssm_fusion_us = (n_ssm * 4 * tau_k + inter_ssm_act_bytes / bw) * 1e6
        raw_items.append(
            (
                "hybrid_ssm_persistent_fusion",
                f"{n_ssm} recurrent SSM / Gated-DeltaNet layers",
                saved_ssm_fusion_us,
                True,
                f"Fuse per-layer `ssm_conv1d + qk_l2norm + decay + delta_state_step + rmsnorm_gate` into 1 persistent CUDA kernel "
                f"per layer (eliminating {n_ssm * 4} elementwise launches and {inter_ssm_act_bytes / 1e6:.1f} MB intermediate traffic; "
                f"storing the recurrent state in BF16 saves an additional {(0.5 * ssm_state_bytes / bw) * 1e3:.2f} ms/pass).",
                {
                    "n_ssm_layers": n_ssm,
                    "fp32_state_roundtrip_MB": round(ssm_state_bytes / 1e6, 2),
                },
            )
        )

    # Prescription D: Speculative Draft Length `K_spec` & Confidence Gate `p_min` Sweep
    if spec_tokens > 0 and base_rep["speculative"] is not None:
        cur_k = int(spec_tokens)
        cur_mean_len = float(base_rep["speculative"]["expected_accept_tokens"])
        has_empirical = mean_accept_len is not None
        lo_a, hi_a = 0.01, 0.99
        for _ in range(32):
            mid_a = 0.5 * (lo_a + hi_a)
            pred_len = (1.0 - (mid_a ** (cur_k + 1))) / (1.0 - mid_a)
            if pred_len < cur_mean_len:
                lo_a = mid_a
            else:
                hi_a = mid_a
        alpha_est = 0.5 * (lo_a + hi_a)

        cand_ks = sorted(set(range(1, 9)) | {cur_k})
        sweep_rows: list[dict[str, Any]] = []
        is_bd = bool(base_rep["speculative"]["is_block_diffusion_draft"])
        t_tgt_1 = float(base_rep["TPOT_no_draft_floor_ms"])
        t_drf_base = float(base_rep["speculative"]["draft_propose_floor_ms"])
        n_routed_e = int(hdr.get("n_routed_experts", 0) or 0)
        k_routed = int(hdr.get("n_active_routed_experts", 0) or 0)
        routed_share = (
            float(hdr.get("routed_expert_pool_bytes", 0))
            / max(1.0, float(hdr.get("always_active_weight_bytes", 1) + hdr.get("routed_expert_pool_bytes", 0)))
        )

        for cand_k in cand_ks:
            m_cand = 1 + cand_k
            exp_len = (1.0 - (alpha_est ** (cand_k + 1))) / (1.0 - alpha_est)
            if n_routed_e > 0 and k_routed > 0:
                act_mult_moe = (1.0 - ((1.0 - float(k_routed) / float(n_routed_e)) ** m_cand)) / (
                    float(k_routed) / float(n_routed_e)
                )
                emp_m_scale = (1.0 - routed_share) * (1.0 + 0.05 * float(cand_k)) + routed_share * act_mult_moe
            else:
                emp_m_scale = 1.0 + 0.085 * float(cand_k)
            cyc_ms = t_tgt_1 * emp_m_scale + (t_drf_base if is_bd else t_drf_base * cand_k / max(1, cur_k))
            eff_tok_s = 1000.0 * exp_len / max(cyc_ms, 1e-9)
            sweep_rows.append(
                {
                    "spec_tokens": cand_k,
                    "verify_batch_M": m_cand,
                    "expected_mean_len": round(exp_len, 3),
                    "score_tok_s": round(eff_tok_s, 2),
                }
            )

        best_row = max(sweep_rows, key=lambda r: r["score_tok_s"])
        cur_row = next(r for r in sweep_rows if r["spec_tokens"] == cur_k)
        gain_ratio = best_row["score_tok_s"] / max(cur_row["score_tok_s"], 1e-6) - 1.0
        if best_row["spec_tokens"] != cur_k and gain_ratio > 0.01:
            base_cyc_us = (measured_cycle_ms if measured_cycle_ms else float(base_rep["speculative"]["cycle_floor_ms"])) * 1e3
            saved_knob_us = base_cyc_us * gain_ratio
            raw_items.append(
                (
                    "speculative_draft_schedule_tuning",
                    f"Draft window K={cur_k} -> K={best_row['spec_tokens']} (step alpha={alpha_est:.2f}, empirical={has_empirical})",
                    saved_knob_us,
                    True,
                    f"Tune `--spec-draft-n-max {best_row['spec_tokens']}` (verify batch M={best_row['verify_batch_M']}) "
                    f"with confidence gate `--spec-draft-p-min 0.15..0.30` for an estimated {gain_ratio * 100:.1f}% higher token/s.",
                    {
                        "has_empirical_acceptance": has_empirical,
                        "inferred_step_alpha": round(alpha_est, 3),
                        "best_k_in_sweep": best_row["spec_tokens"],
                        "gain_pct": round(gain_ratio * 100.0, 2),
                        "k_sweep": sweep_rows,
                    },
                )
            )

    # Prescription E: Tiered GPU-VRAM + Host-DDR5 Placement for Ultra-Sparse MoE / External N-gram Tables
    if (not bool(base_rep["fits_vram_cleanly"]) and int(hdr.get("n_routed_experts", 0)) > 0) or int(hdr.get("ngram_ple_bytes", 0)) > 0:
        off_rep = analyze_moe_offload_placement(gguf_path, device, prompt_len=prompt_len, gen_len=gen_len, spec_tokens=spec_tokens)
        naive_tps = max(1e-6, float(off_rep["ceiling_naive_layer_swap_tok_per_s"]))
        hyb_tps = max(naive_tps, float(off_rep["ceiling_cpu_expert_hybrid_tok_per_s"]))
        saved_off_us = max(10.0, (1000.0 / naive_tps - 1000.0 / hyb_tps) * 1e3) if hyb_tps > naive_tps else 25.0
        raw_items.append(
            (
                "tiered_moe_and_ngram_offload",
                f"{hdr.get('n_routed_experts', 0)} routed experts + {hdr.get('ngram_ple_bytes', 0) / 1e9:.1f} GB N-gram table",
                saved_off_us,
                True,
                f"Pin always-active backbone + KV/SSM state ({off_rep['pinned_backbone_and_kv_GiB']:.1f} GiB) and {off_rep['gpu_expert_layers']}/{off_rep['n_layers']} "
                f"expert layers in GPU VRAM, offloading remaining routed experts (`-ot \"exps=CPU\"`) and N-gram tables to Host DDR5 RAM "
                f"({off_rep['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s vs {naive_tps:.2f} tok/s naive PCIe layer swap).",
                off_rep,
            )
        )

    # Prescription E: Dead Auxiliary Tensor Strip (`blk.64` MTP / unused weights)
    if int(hdr["mtp_nextn_bytes"]) > 0 and (draft_gguf_path is not None or spec_tokens == 0):
        mtp_mb = float(hdr["mtp_nextn_bytes"]) / 1e6
        raw_items.append(
            (
                "unused_auxiliary_tensor_strip",
                f"{hdr['n_mtp_layers']} unused MTP block(s) ({mtp_mb:.1f} MB)",
                5.0,
                True,
                f"Strip unused `.nextn.` MTP block tensors ({mtp_mb:.1f} MB) from GGUF file to speed cold load and reclaim VRAM.",
                {"unused_mtp_MB": round(mtp_mb, 2)},
            )
        )

    raw_items.sort(key=lambda x: x[2], reverse=True)
    floor_ms = float(base_rep["speculative"]["cycle_floor_ms"]) if base_rep["speculative"] else float(base_rep["TPOT_no_draft_floor_ms"])
    cur_ms = float(measured_cycle_ms) if measured_cycle_ms is not None else (floor_ms + sum(x[2] for x in raw_items) / 1e3)
    headroom_us = max(1.0, (cur_ms - floor_ms) * 1e3)

    prescriptions = [
        GraphPrescription(
            rank=idx + 1,
            category=cat,
            target=tgt,
            saved_us=round(sav, 1),
            share_of_headroom_pct=round(min(100.0, 100.0 * sav / max(headroom_us, sum(x[2] for x in raw_items))), 1),
            lossless=lossless,
            action=act,
            details=det,
        )
        for idx, (cat, tgt, sav, lossless, act, det) in enumerate(raw_items)
    ]

    return {
        "model": hdr["name"],
        "architecture": hdr["architecture"],
        "device": device.name,
        "roofline_floor_ms": round(floor_ms, 3),
        "reference_current_ms": round(cur_ms, 3),
        "optimizable_headroom_ms": round(max(0.0, cur_ms - floor_ms), 3),
        "prescriptions": [asdict(p) for p in prescriptions],
    }


def print_graph_advice(report: dict[str, Any]) -> None:
    """Pretty-print ranked computation-graph optimization waterfall."""
    if "roofline_floor_ms" in report:
        print(
            f"\n[Graph Optimization Waterfall] {report['model']} ({report['architecture']}) on {report['device']}\n"
            f"  Current={report['reference_current_ms']:.2f} ms | Roofline Floor={report['roofline_floor_ms']:.2f} ms | "
            f"Headroom={report['optimizable_headroom_ms']:.2f} ms"
        )
    else:
        print(
            f"\n[Graph Optimization Waterfall] {report['model']} ({report['dtype']}) on {report['device']}\n"
            f"  Current={report['T_current_us']:.2f} us -> Canonical Stage Floor={report['T_canonical_stage_us']:.2f} us "
            f"({report['potential_speedup_x']:.2f}x potential, Abs Floor={report['T_abs_floor_us']:.2f} us)"
        )
    print("-" * 100)
    for p in report["prescriptions"]:
        loss_tag = "lossless" if p["lossless"] else "approx"
        print(
            f"  #{p['rank']} [{p['category']}] (-{p['saved_us']:.1f} us, {p['share_of_headroom_pct']:.1f}%, {loss_tag})\n"
            f"     Target : {p['target']}\n"
            f"     Action : {p['action']}"
        )
    bs = report.get("backward_summary")
    if isinstance(bs, dict):
        st_lbl = f" [{bs.get('status', 'ok').upper()}]" if bs.get("infeasible") else ""
        print("-" * 100)
        print(
            f"[Backward Summary]{st_lbl} kernels={bs.get('n_bwd_kernels', 0)} "
            f"({bs.get('n_bwd_dx_kernels', 0)} dX, {bs.get('n_bwd_dw_kernels', 0)} dW) | "
            f"Saved acts: {bs.get('saved_activations_store_all_mb', 0.0):.3f} -> "
            f"{bs.get('saved_activations_recompute_cheap_mb', 0.0):.3f} MB "
            f"(saved {bs.get('activation_memory_saved_mb', 0.0):.3f} MB, "
            f"remat {bs.get('recompute_extra_gflop', 0.0):.4f} GFLOP)\n"
            f"  dW share={bs.get('dw_work_share', 0.0) * 100:.1f}% | "
            f"Bwd serial={bs.get('t_bwd_fused_serial_us', 0.0):.2f} us -> "
            f"overlapped={bs.get('t_bwd_fused_overlapped_us', 0.0):.2f} us"
        )


def _resolve_gpu_arg(gpu: GPU | str | None) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if gpu is None or str(gpu).strip().lower() == "auto":
        # Match local hardware name to a preset when available, without running a slow benchmark
        try:
            if torch.cuda.is_available():
                nm = torch.cuda.get_device_name(0).lower()
                for token, key in (
                    ("b200", "b200"),
                    ("h100", "h100"),
                    ("a100", "a100"),
                    ("5090", "rtx5090_measured"),
                    ("4090", "rtx4090"),
                    ("mi325", "mi325x"),
                    ("mi300", "mi300x"),
                    ("l4", "l4"),
                    ("t4", "t4"),
                ):
                    if token in nm:
                        return GPU_PRESETS[key]
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                from .measure_machine import _detect_apple_silicon_chip

                chip = _detect_apple_silicon_chip().lower()
                if "m3" in chip and "ultra" in chip:
                    return GPU_PRESETS["m3_ultra"]
                if "m4" in chip and "max" in chip:
                    return GPU_PRESETS["m4_max"]
                if "m4" in chip and "pro" in chip:
                    return GPU_PRESETS["apple_m4_pro_measured"]
                if "m3" in chip:
                    return GPU_PRESETS["apple_m3_measured"]
                return GPU_PRESETS["apple_m4_pro_measured"]
        except Exception:
            pass
        return GPU_PRESETS["rtx5090_measured"]

    key = str(gpu).strip()
    if key in GPU_PRESETS:
        return GPU_PRESETS[key]
    if key.endswith(".json") or os.path.isfile(key):
        from .calibrate import load_profile

        g_prof, _, _ = load_profile(key)
        return g_prof
    bundled = os.path.join(os.path.dirname(__file__), "profiles", key if key.endswith(".json") else f"{key}.json")
    if os.path.isfile(bundled):
        from .calibrate import load_profile

        g_prof, _, _ = load_profile(bundled)
        return g_prof
    raise ValueError(f"Unknown GPU preset or profile path: {gpu!r}")


def diagnose(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = "auto",
    *,
    dtype: Any = "bf16",
    phase: str = "fwd",
    quiet: bool = False,
) -> dict[str, Any]:
    """One-call zero-GPU diagnosis combining roofline bounds, 5-wall microarch check, and top graph advice."""
    from .microarch import microarch_report

    device = _resolve_gpu_arg(gpu)
    m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
    if not m_rep["ok"]:
        out_err = {"ok": False, "error": m_rep["error"], "device": device.name, "roofline": m_rep}
        if not quiet:
            print(f"[Proofline Diagnose] FAILED on {model.__class__.__name__}: {m_rep['error']}")
        return out_err

    u_phase = "fwd" if phase in ("fwd", "forward", "both") else "train"
    u_rep = microarch_report(model, example_input, gpu=device, dtype=str(dtype), phase=u_phase)
    adv_rep = advise_torch_graph(model, example_input, gpu=device, dtype=str(dtype))

    summary = {
        "ok": True,
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": m_rep["dtype"],
        "T_stage_fwd_us": round(float(m_rep["T_stage_fwd_us"]), 3),
        "T_stage_train_us": round(float(m_rep["T_stage_train_us"]), 3),
        "T_eager_us": round(float(m_rep["T_eager_us"]), 3),
        "T_microarch_floor_us": round(float(u_rep["T_microarch_floor_us"]), 3),
        "binding": m_rep["binding"],
        "dominant_wall": u_rep["dominant_wall"],
        "wave_efficiency": round(float(u_rep["wave_efficiency"]), 4),
        "fits_in_vram": bool(u_rep["fits_in_vram"]),
        "required_mem_GiB": round(float(u_rep["required_mem_gb"]), 3),
        "usable_vram_GiB": round(float(u_rep["usable_vram_gb"]), 3),
        "top_prescriptions": adv_rep["prescriptions"][:5],
        "roofline": m_rep,
        "microarch": u_rep,
        "advice": adv_rep,
    }
    if not quiet:
        print(
            f"[Proofline Diagnose] {summary['model']} on {device.name} ({summary['dtype']})\n"
            f"  Roofline : T_fwd={summary['T_stage_fwd_us']:.2f} us | T_train={summary['T_stage_train_us']:.2f} us | "
            f"T_eager={summary['T_eager_us']:.2f} us | binding={summary['binding']}\n"
            f"  Microarch: T_uArch={summary['T_microarch_floor_us']:.2f} us | wall={summary['dominant_wall']} | "
            f"WaveEff={summary['wave_efficiency']*100:.1f}% | VRAM={summary['required_mem_GiB']:.3f}/{summary['usable_vram_GiB']:.2f} GiB "
            f"({'fit' if summary['fits_in_vram'] else 'OVERFLOW'})"
        )
        for p in summary["top_prescriptions"][:3]:
            print(f"  #{p['rank']} [{p['category']}] (-{p['saved_us']:.1f} us): {p['action']}")
    return summary
