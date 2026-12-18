"""Comprehensive zero-GPU & adversarial tests for Proofline low-level optimization engine:
arch_specs, layout_analyzer, schedule_solver, ptx_perf, optimizer, CLI `optimize` / `verify-ptx --perf`,
and MCP `proofline_optimize`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from proofline import (
    GPU,
    GPU_PRESETS,
    advise_torch_graph,
    allocated_regs_per_warp,
    analyze_dag_layouts,
    analyze_inductor_gap,
    analyze_smem_bank_conflicts,
    analyze_warp_coalescing,
    audit_ptx_performance,
    classify_tensor_layout,
    compute_littles_law_hiding,
    compute_sm_occupancy,
    dag_from_torch_module,
    format_optimization_plan,
    get_arch_capability,
    inspect_inductor_kernels,
    max_legal_vector_width,
    optimize_module,
    parse_ptxas_log,
    plan_fusion_blueprint,
    prove_schedule_z3,
    quantize_regs_per_thread,
    recommend_async_pipeline_note,
    solve_gemm_schedule,
)
from proofline.autodiff_bounds import ComputeDAG, OpNode
from proofline.layout_analyzer import _apply_cute_swizzle, _validate_cute_swizzle_for_tile
from proofline.mcp_server import handle_mcp_message
from proofline.schedule_solver import _simulate_l2_swizzle_reuse, _simulate_stream_k_partitions


def test_arch_specs_hardware_constants_occupancy_cliffs_and_input_safety() -> None:
    """Verify CC 7.5..12.0 constants, MMA dtype safety, 1024-thread cap, SMEM reserved/granularity, cliffs & input guards."""
    # 1. Real CC 12.0 (RTX 5090/5080/PRO 6000) & CC 8.9 (RTX 4090/L4/L40S): 100 KiB/SM, 99 KiB/CTA, 24 CTAs/SM
    for name in ("rtx5080", "rtx5090", "rtx5090_measured", "rtx_pro_6000"):
        g = GPU_PRESETS[name]
        assert g.smem_per_sm_kb == 100.0
        assert g.max_smem_per_cta_kb == 99.0
        cap = get_arch_capability(g)
        assert cap.max_warps_per_sm == 48
        assert cap.max_ctas_per_sm == 24
        assert cap.max_threads_per_cta == 1024
        assert cap.has_tma is True
        assert cap.has_wgmma is False
        assert cap.has_tcgen05 is False
        assert cap.has_tmem is False
        note = recommend_async_pipeline_note(g, 3, op_family="gemm")
        assert "mma.sync.aligned" in note
        assert "no `wgmma`/`tcgen05`/TMEM" in note

    for name in ("l4", "l40s", "rtx4090", "rtx4090d"):
        g = GPU_PRESETS[name]
        assert g.smem_per_sm_kb == 100.0
        assert g.max_smem_per_cta_kb == 99.0
        assert get_arch_capability(g).max_ctas_per_sm == 24

    cap_a100 = get_arch_capability(GPU_PRESETS["a100"])
    cap_h100 = get_arch_capability(GPU_PRESETS["h100"])
    cap_b200 = get_arch_capability(GPU_PRESETS["b200"])
    cap_mi300 = get_arch_capability(GPU_PRESETS["mi300x"])
    cap_mi355 = get_arch_capability(GPU_PRESETS["mi355x"])
    assert cap_h100.has_wgmma is True and cap_h100.has_tcgen05 is False and cap_h100.max_smem_per_cta_kb == 227.0
    assert cap_b200.has_tcgen05 is True and cap_b200.has_tmem is True and cap_b200.has_wgmma is False
    assert cap_mi300.smem_banks == 32 and cap_mi355.smem_banks == 64

    # 2. P0-01 & P0-02: Zero silent BF16 fallback & zero INT4->FP4 conflation
    assert cap_a100.mma_atom_info("fp64")["status"] == "native"
    assert cap_a100.mma_atom("fp64")[1:] == (8, 8, 4)
    assert cap_a100.mma_atom_info("fp8")["status"] == "unsupported"
    assert cap_a100.mma_atom_info("int4")["status"] == "native"
    assert cap_a100.mma_atom("int4")[1:] == (16, 8, 64)

    cap_5090 = get_arch_capability(GPU_PRESETS["rtx5090_measured"])
    assert cap_5090.mma_atom_info("fp64")["status"] == "native_scalar"
    assert cap_5090.mma_atom_info("fp4")["status"] == "native"
    assert cap_5090.mma_atom_info("int4")["status"] == "unsupported"
    assert "nvfp4" not in cap_5090.mma_atom("int4")[0]
    assert cap_b200.mma_atom_info("int4")["status"] == "unsupported"
    assert cap_mi355.mma_atom_info("int4")["status"] == "unsupported"

    generic_dev = GPU(name="GenericUnknown", F=1e12, BW=1e11, t=1e-6, arch="unknown_xyz", vendor="unknown", sm_count=8)
    cap_gen = get_arch_capability(generic_dev)
    assert len(cap_gen.mma_atoms) == 0
    assert cap_gen.mma_atom_info("bf16")["status"] == "unknown"
    assert cap_gen.occupancy_model_supported is False
    occ_gen = compute_sm_occupancy(32, 128, 0, generic_dev)
    assert occ_gen["occupancy_model_supported"] is False and occ_gen["occupancy_pct"] is None and occ_gen["evidence"] == "UNAVAILABLE"

    # 3. P0-05: Vendor-first async pipeline notes (AMD/TPU/Apple/CPU NEVER receive NVIDIA PTX!)
    for dev_name in ("mi300x", "mi355x", "tpu_v6e", "apple_m4_pro_measured", "cpu_epyc_9654"):
        note_non_nv = recommend_async_pipeline_note(GPU_PRESETS[dev_name], 3, op_family="gemm")
        assert "cp.async" not in note_non_nv and "mma.sync" not in note_non_nv and "wgmma" not in note_non_nv
    h100_gemm_note = recommend_async_pipeline_note(GPU_PRESETS["h100"], 3, op_family="gemm")
    assert "exp2" not in h100_gemm_note

    # 4. P0-03: 1024 threads/CTA hard cap across NVIDIA architectures
    for dev_name in ("t4", "a100", "rtx4090", "h100", "b200", "rtx5090_measured"):
        dev = GPU_PRESETS[dev_name]
        ok_1024 = compute_sm_occupancy(32, 1024, 0, dev)
        bad_1025 = compute_sm_occupancy(32, 1025, 0, dev)
        assert ok_1024["infeasible"] is False
        assert bad_1025["infeasible"] is True
        assert bad_1025["limiting_resource"] == "thread_hw_limit"
        assert bad_1025["occupancy_pct"] == 0.0 and bad_1025["next_reg_cliff_down"] is None

    # 5. P0-04: SMEM reserved 1 KiB + 128B/256B allocation granularity + P1-09 zero-SMEM limiter
    rtx = GPU_PRESETS["rtx5090_measured"]
    assert compute_sm_occupancy(16, 32, 0, rtx)["resident_ctas_per_sm"] == 24
    assert compute_sm_occupancy(16, 32, 0, rtx)["limiting_resource"] != "smem"
    assert compute_sm_occupancy(16, 32, 49 * 1024, rtx)["resident_ctas_per_sm"] == 2
    assert compute_sm_occupancy(16, 32, 50 * 1024, rtx)["resident_ctas_per_sm"] == 1
    assert compute_sm_occupancy(16, 32, 25 * 1024, rtx)["resident_ctas_per_sm"] == 3
    assert compute_sm_occupancy(16, 32, 99 * 1024, rtx)["resident_ctas_per_sm"] == 1
    occ_over_1b = compute_sm_occupancy(16, 32, 99 * 1024 + 1, rtx)
    assert occ_over_1b["infeasible"] is True and occ_over_1b["limiting_resource"] == "smem_cta_limit"
    # sm75 (256B granularity, 0 reserved): 21845 B -> rounds to 22016 B -> 65536 // 22016 = 2 CTAs
    assert compute_sm_occupancy(16, 32, 21845, GPU_PRESETS["t4"])["resident_ctas_per_sm"] == 2

    # 6. P1-07 & P1-08: Exhaustive 1..255 register warp allocation (255 -> 8192) & verified cliff inversion
    a100 = GPU_PRESETS["a100"]
    for r in range(1, 256):
        aw = allocated_regs_per_warp(r, cap_a100)
        assert (aw % 256) == 0 and aw >= r * 32
    assert allocated_regs_per_warp(255, cap_a100) == 8192
    assert quantize_regs_per_thread(65, cap_5090) == 72

    # Regression cliff table on sm80 (256 threads, 0 SMEM)
    assert compute_sm_occupancy(65, 256, 0, a100)["next_reg_cliff_down"] == 64
    assert compute_sm_occupancy(64, 256, 0, a100)["next_reg_cliff_down"] == 48
    assert compute_sm_occupancy(33, 256, 0, a100)["next_reg_cliff_down"] == 32
    assert compute_sm_occupancy(32, 256, 0, a100)["next_reg_cliff_down"] is None
    # Over-HW-limit (256, 1024, 0) on sm80 must give 64 (NOT 255!)
    occ_256 = compute_sm_occupancy(256, 1024, 0, a100)
    assert occ_256["infeasible"] is True and occ_256["next_reg_cliff_down"] == 64
    assert compute_sm_occupancy(64, 1024, 0, a100)["resident_ctas_per_sm"] == 1

    # Verify next_reg_cliff_down unlocks +1 CTA/SM on sm120
    occ_cliff = compute_sm_occupancy(136, 128, 16 * 1024, rtx)
    assert occ_cliff["next_reg_cliff_down"] == 128
    occ_after = compute_sm_occupancy(128, 128, 16 * 1024, rtx)
    assert occ_after["resident_ctas_per_sm"] == occ_cliff["resident_ctas_per_sm"] + 1

    # 7. P1-10 & P1-11 + Round-2: Little's Law strict tier, active_sms cap, necessary-only boolean, vendor/arch & capacity guards
    low_h = compute_littles_law_hiding(512.0, rtx, memory_tier="hbm")
    hi_h = compute_littles_law_hiding(65536.0, rtx, memory_tier="hbm")
    assert low_h["meets_estimated_inflight_requirement"] is False and low_h["latency_hidden"] is None and low_h["hiding_ratio"] < 1.0
    assert hi_h["meets_estimated_inflight_requirement"] is True and hi_h["latency_hidden"] is None and hi_h["hiding_ratio"] == 1.0
    # Floating-point boundary: RTX 5090 (1792 GB/s, 240 ns) at 160 active SMs -> exact 2688 B/SM
    exact_h = compute_littles_law_hiding(2688.0, GPU_PRESETS["rtx5090"], active_sms=160)
    assert exact_h["meets_estimated_inflight_requirement"] is True
    with pytest.raises(ValueError):
        compute_littles_law_hiding(1500.0, GPU_PRESETS["rtx5090"], active_sms=340)
    with pytest.raises(ValueError):
        compute_littles_law_hiding(1024.0, rtx, memory_tier="l1")
    no_l2_dev = GPU(name="NoL2BW", F=1e13, BW=1e12, t=1e-6, arch="sm80", vendor="nvidia", sm_count=108, l2_bw_gbs=None)
    l2_unavail = compute_littles_law_hiding(1024.0, no_l2_dev, memory_tier="l2")
    assert l2_unavail["available"] is False and l2_unavail["evidence"] == "UNAVAILABLE" and l2_unavail["hiding_ratio"] is None

    # Round-2/3 P1 guards: None dtype, CDNA4 nvfp4, CDNA3 OCP vs FNUZ FP8, reserved SMEM, >256 KiB RF, all vendor/arch conflicts, NaN SMEM
    with pytest.raises(ValueError):
        cap_5090.mma_atom_info(None)
    assert cap_mi355.mma_atom_info("nvfp4")["status"] == "unsupported"
    assert cap_mi355.mma_atom_info("mxfp4")["status"] == "native"
    assert cap_mi300.mma_atom_info("float8_e4m3fn")["status"] == "unsupported"
    assert cap_mi300.mma_atom_info("float8_e4m3fnuz")["status"] == "native"
    assert cap_mi355.mma_atom_info("float8_e4m3fn")["status"] == "native"
    assert compute_sm_occupancy(8, 32, 0, replace(rtx, smem_per_sm_kb=16.0))["resident_ctas_per_sm"] == 16
    with pytest.raises(ValueError):
        compute_sm_occupancy(128, 256, 0, replace(rtx, regfile_per_sm_kb=512.0))
    for bad_vendor_dev in (
        replace(GPU_PRESETS["mi355x"], vendor="amd", arch="sm89"),
        replace(rtx, vendor="nvidia", arch="ascend910"),
        replace(rtx, vendor="nvidia", arch="x86_64"),
    ):
        with pytest.raises(ValueError):
            get_arch_capability(bad_vendor_dev)
    with pytest.raises(ValueError):
        compute_sm_occupancy(32, 128, 96 * 1024, replace(rtx, smem_per_sm_kb=float("nan")))

    for bad_call in (
        lambda: compute_sm_occupancy(0, 128, 0, rtx),
        lambda: compute_sm_occupancy(True, 128, 0, rtx),
        lambda: compute_sm_occupancy(32, 0, 0, rtx),
        lambda: compute_sm_occupancy(32, 128, -1, rtx),
        lambda: compute_sm_occupancy(32, 128, float("nan"), rtx),
        lambda: compute_littles_law_hiding(float("nan"), rtx),
        lambda: compute_littles_law_hiding(float("inf"), rtx),
        lambda: recommend_async_pipeline_note(rtx, 0),
    ):
        with pytest.raises((ValueError, TypeError)):
            bad_call()


def test_layout_analyzer_adversarial_and_smem_swizzle_soundness() -> None:
    """Verify None safety, short-vector caps, broadcast coalescing, multi-column SMEM bank verification & edge-verified plans."""
    # 1. P0-1 & P1-1: Layout classification matrix & None safety
    assert classify_tensor_layout((), ()) == "scalar_contiguous"
    assert classify_tensor_layout((0, 8), None) == "empty"
    assert classify_tensor_layout((4, 8), None) == "unknown"
    assert classify_tensor_layout((4, 8), (8, None)) == "unknown"  # type: ignore[arg-type]
    assert classify_tensor_layout((1, 64, 256, 256), (4194304, 1, 16384, 64)) == "channels_last_nhwc"
    # Degenerate singleton H=1 NHWC must classify as NHWC; overlapping batch (stride N=1) must NOT!
    assert classify_tensor_layout((2, 3, 1, 5), (15, 1, 999, 3)) == "channels_last_nhwc"
    assert classify_tensor_layout((2, 3, 4, 5), (1, 1, 15, 3)) != "channels_last_nhwc"
    assert classify_tensor_layout((4, 8), (-8, 1)) == "negative_stride_reversed"
    assert classify_tensor_layout((4, 8), (0, 1)) == "broadcast_stride0"

    # 2. P0-2 & P1-3: Short tensors cap vector width to inner_bytes; non-positive outer strides fail TMA; None offset -> unavailable
    assert max_legal_vector_width((3,), (1,), 4)["max_vec_bytes"] == 8
    assert max_legal_vector_width((2,), (1,), 4)["max_vec_bytes"] == 8
    assert max_legal_vector_width((1,), (1,), 4)["max_vec_bytes"] == 4
    assert max_legal_vector_width((0,), (1,), 4)["max_vec_bytes"] == 0
    assert max_legal_vector_width((2, 8), (0, 1), 4)["tma_16b_aligned"] is False
    assert max_legal_vector_width((2, 8), (-8, 1), 4)["tma_16b_aligned"] is False
    unk_off = max_legal_vector_width((32, 256), (256, 1), 2, storage_offset_elems=None)
    assert unk_off["storage_offset_known"] is False and unk_off["evidence"] == "UNAVAILABLE"
    aligned = max_legal_vector_width((32, 256), (256, 1), 2)
    assert aligned["max_vec_bytes"] == 16 and aligned["tma_16b_aligned"] is True
    unaligned = max_legal_vector_width((32, 255), (255, 1), 2)
    assert unaligned["max_vec_bytes"] == 2 and unaligned["recommended_inner_pad_to"] == 256
    bad_off = max_legal_vector_width((32, 256), (256, 1), 2, storage_offset_elems=1)
    assert bad_off["max_vec_bytes"] == 2 and bad_off["recommended_inner_pad_to"] is None
    with pytest.raises(ValueError):
        max_legal_vector_width((4, 8), (8, 1), 4, axis=5)

    # 3. P1-4 & P1-5: Warp coalescing unique bytes (broadcast != 400%), base_offset, empty tensor
    bcast = analyze_warp_coalescing((32,), (0,), 4)
    assert bcast["unique_bytes"] == 4 and bcast["sectors_touched"] == 1
    assert bcast["sector_utilization_pct"] == 12.5 and bcast["sector_amplification_x"] == 1.0
    assert bcast["broadcast_reuse_x"] == 32.0

    off0 = analyze_warp_coalescing((32,), (1,), 4, base_offset_bytes=0)
    off4 = analyze_warp_coalescing((32,), (1,), 4, base_offset_bytes=4)
    assert off0["sectors_touched"] == 4 and off4["sectors_touched"] == 5

    empty_c = analyze_warp_coalescing((0,), (1,), 4)
    assert empty_c["active_lanes"] == 0 and empty_c["sector_utilization_pct"] is None

    nchw = analyze_warp_coalescing((1, 64, 256, 256), (4194304, 65536, 256, 1), 4, warp_axis=1)
    nhwc = analyze_warp_coalescing((1, 64, 256, 256), (4194304, 1, 16384, 64), 4, warp_axis=1)
    assert nchw["sectors_touched"] == 32 and nchw["sector_amplification_x"] == 8.0
    assert nhwc["sectors_touched"] == 4 and nhwc["sector_utilization_pct"] == 100.0

    # 4. P0-3, P0-4, P0-5, P1-6, P1-8, P1-9: SMEM bank conflict multi-column & swizzle closure soundness
    bc = analyze_smem_bank_conflicts(32, 32, 4, access_mode="col")
    assert bc["conflict_way"] == 32 and bc["padding_fix"]["new_row_stride_elems"] == 33
    assert bc["padding_fix"]["conflict_free"] is True
    assert bc["xor_swizzle_fix"] is not None and bc["xor_swizzle_fix"]["smem_delta_bytes"] == 0
    sw_p = bc["xor_swizzle_fix"]["cute_params"]
    assert sw_p["S"] >= sw_p["B"]
    assert _apply_cute_swizzle(_apply_cute_swizzle(128, (sw_p["B"], sw_p["M"], sw_p["S"])), (sw_p["B"], sw_p["M"], sw_p["S"])) == 128

    # P0-4 OOB counterexample (12x68 FP32): Swizzle<5,2,5> maps out-of-bounds -> MUST be rejected!
    ok_oob, reason_oob, _ = _validate_cute_swizzle_for_tile(
        rows=12, cols=68, elem_bytes=4, row_stride_elems=68, vec_bytes=4, swizzle=(5, 2, 5)
    )
    assert ok_oob is False and "out_of_bounds" in str(reason_oob)
    bc_oob = analyze_smem_bank_conflicts(12, 68, 4, access_mode="col")
    if bc_oob["xor_swizzle_fix"] is not None:
        cp = bc_oob["xor_swizzle_fix"]["cute_params"]
        ok_chosen, _, _ = _validate_cute_swizzle_for_tile(
            rows=12, cols=68, elem_bytes=4, row_stride_elems=68, vec_bytes=4, swizzle=(cp["B"], cp["M"], cp["S"])
        )
        assert ok_chosen is True

    # P0-5 vector contiguity counterexample (32x64 FP32, vec_bytes=8): M must satisfy 2**M >= 8!
    bc_vec8 = analyze_smem_bank_conflicts(32, 64, 4, access_mode="col", vec_bytes=8)
    if bc_vec8["xor_swizzle_fix"] is not None:
        assert (1 << bc_vec8["xor_swizzle_fix"]["cute_params"]["M"]) >= 8

    # P1-8 multi-column FP16 counterexample (32x32 FP16): +1 conflicts on col 1 -> must pick +2!
    bc_fp16 = analyze_smem_bank_conflicts(32, 32, 2, access_mode="col")
    assert bc_fp16["conflict_way"] == 16
    assert bc_fp16["padding_fix"] is not None
    assert bc_fp16["padding_fix"]["pad_elems"] == 2
    assert bc_fp16["padding_fix"]["conflict_free"] is True

    # Round-2 P1-1: Multi-warp 64x4 FP32 stride=130 MUST NOT falsely certify Swizzle<5,2,7> as conflict-free!
    bc_mw = analyze_smem_bank_conflicts(64, 4, 4, row_stride_elems=130, access_mode="col", vec_bytes=4)
    if bc_mw["xor_swizzle_fix"] is not None:
        assert bc_mw["xor_swizzle_fix"]["cute_params"] != {"B": 5, "M": 2, "S": 7}

    # Round-2 P1-2 & P1-3: Unaligned 8x4 FP32 stride=33 vec_bytes=16 -> rejected as unaligned, repaired by pad=3 -> stride=36!
    bc_unaligned = analyze_smem_bank_conflicts(8, 4, 4, row_stride_elems=33, access_mode="col", vec_bytes=16)
    assert bc_unaligned["vector_alignment_valid"] is False and bc_unaligned["conflict_free"] is False
    assert bc_unaligned["xor_swizzle_fix"] is None
    assert bc_unaligned["padding_fix"] is not None and bc_unaligned["padding_fix"]["pad_elems"] == 3
    assert bc_unaligned["padding_fix"]["new_row_stride_elems"] == 36 and bc_unaligned["padding_fix"]["conflict_free"] is True

    # Round-2 P1-3: Diagonal 8x31 FP32 stride=31 vec_bytes=16 -> pad=4 -> stride=35 is conflict-free!
    bc_diag = analyze_smem_bank_conflicts(8, 31, 4, row_stride_elems=31, access_mode="diag", vec_bytes=16)
    assert bc_diag["padding_fix"] is not None and bc_diag["padding_fix"]["pad_elems"] == 4
    assert bc_diag["padding_fix"]["conflict_free"] is True

    with pytest.raises(ValueError):
        analyze_smem_bank_conflicts(32, 32, 4, row_stride_elems=16)

    # 5. Whole-DAG layout analysis (None injection + P0-6 guard + P1-11 disconnected copy non-attribution)
    class ConvNormCopyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(64, 64, kernel_size=3, padding=1)
            self.norm = nn.GroupNorm(8, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.nn.functional.silu(self.norm(self.conv(x)))
            return y.permute(0, 2, 3, 1).contiguous()

    dag = dag_from_torch_module(ConvNormCopyNet(), (1, 64, 32, 32), dtype="fp32", gpu=GPU_PRESETS["rtx5090_measured"])
    lay = analyze_dag_layouts(dag, GPU_PRESETS["rtx5090_measured"])
    assert lay["n_coalescing_hotspots"] >= 1
    assert lay["n_copy_events"] >= 1
    assert any(p["plan_id"] == "propagate_channels_last_nhwc" for p in lay["layout_plans"])

    # Synthetic DAG with None layout/Conv attrs, preserve-format clone, SDPA 2D mask copy, & Conv->flatten->2D copy (R2 P1-4/5/6)
    def _mk_node(nid: int, name: str, kind: str, w: float, q: float, attrs: dict, parents: list[int] | None = None) -> OpNode:
        return OpNode(
            id=nid, name=name, kind=kind, W_fwd=w, W_bwd_dx=0.0, W_bwd_dw=0.0,
            Q_fwd=q, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=parents or [], attrs=attrs,
        )

    synth_dag = ComputeDAG(
        name="synth_layout_test",
        nodes=[
            _mk_node(0, "convolution", "conv", 1e8, 1e6, {
                "in_shapes": [(1, 64, 16, 16)], "in_strides": [(16384, 256, 16, 1)], "in_elem_sizes": [4],
                "in_storage_offsets": [0], "out_shape": (1, 64, 16, 16), "groups": 1, "is_depthwise": False,
                "act_in_bytes": None, "out_bytes": 65536,
            }),
            _mk_node(1, "contiguous", "pointwise", 0.0, 100e6, {
                "in_shapes": [(256, 256)], "in_strides": [(1, 256)], "in_elem_sizes": [4],
                "out_shape": (256, 256), "out_strides": (256, 1),
            }, parents=[0]),  # Downstream 2D copy after Conv -> must NOT be claimed by NHWC plan!
            _mk_node(2, "contiguous", "pointwise", 0.0, 8e6, {
                "in_shapes": [(1024, 1024)], "in_strides": [(1, 1024)], "in_elem_sizes": [4],
                "out_shape": (1024, 1024), "out_strides": (1024, 1),
            }),  # 2D attention mask copy feeding SDPA -> must NOT be claimed by BSHD QKV plan!
            _mk_node(3, "scaled_dot_product_attention", "sdpa", 1e8, 1e6, {
                "layout": "bhsd", "in_shapes": [(1, 8, 64, 64)], "in_strides": [None],
                "in_elem_sizes": [None], "in_storage_offsets": [None], "out_shape": (1, 8, 64, 64),
            }, parents=[2]),
            _mk_node(4, "clone", "pointwise", 0.0, 200e6, {
                "in_shapes": [(512, 256)], "in_strides": [(1, 512)], "in_elem_sizes": [4],
                "out_shape": (512, 256), "out_strides": None,
            }),  # Clone with missing out_strides=None -> must NOT be confirmed_layout_copy!
            _mk_node(5, "relu", "pointwise", 1e5, 1e6, {
                "in_shapes": [(32, 255)], "in_strides": [(255, 1)], "in_elem_sizes": [2], "in_storage_offsets": [0],
            }),
            _mk_node(6, "contiguous", "pointwise", 0.0, 4e6, {
                "in_shapes": [(2, 1, 64, 64)], "in_strides": [(4096, 4096, 1, 64)], "in_elem_sizes": [4],
                "out_shape": (2, 1, 64, 64), "out_strides": (4096, 4096, 64, 1),
            }),  # 4D broadcast attention mask (2,1,64,64) != Q (2,8,64,64) -> must NOT enter BSHD QKV savings!
            _mk_node(7, "scaled_dot_product_attention", "sdpa", 1e8, 1e6, {
                "layout": "bhsd", "in_shapes": [(2, 8, 64, 64)], "in_strides": [(32768, 4096, 64, 1)],
                "in_elem_sizes": [2], "in_storage_offsets": [0], "out_shape": (2, 8, 64, 64),
            }, parents=[6]),
            _mk_node(8, "scaled_dot_product_attention", "sdpa", 1e8, 1e6, {
                "layout": "bhsd", "in_shapes": [(2, 64, 64)], "in_strides": [(4096, 64, 1)],
                "in_elem_sizes": [2], "in_storage_offsets": [0], "out_shape": (2, 64, 64),
            }, parents=[6]),  # Rank-3 Q shape must NEVER raise IndexError!
        ],
        input_bytes=1e6,
        output_bytes=1e6,
        param_bytes=0.0,
    )
    lay_synth = analyze_dag_layouts(synth_dag, GPU_PRESETS["rtx5090_measured"])
    plans_s = {p["plan_id"]: p for p in lay_synth["layout_plans"]}
    assert plans_s["propagate_channels_last_nhwc"]["connected_copy_event_ids"] == []
    assert plans_s["propagate_channels_last_nhwc"]["candidate_copy_saved_mb"] == 0.0
    assert plans_s["propagate_channels_last_nhwc"]["tc_conv_activation_footprint_mb"] is None
    assert "keep_bshd_for_flash_attention" not in plans_s
    clone_ev = next(e for e in lay_synth["copy_events"] if e["node_id"] == 4)
    assert clone_ev["copy_status"] == "possible_alias_copy"
    assert "zero-pad before reductions/softmax" not in plans_s["pad_inner_dim_16b_vector_alignment"]["downstream_guard"]

    # Direct BSHD->BHSD strided_unit_inner QKV copy: without explicit qkv_parent_ids, savings stay None; with explicit qkv_parent_ids, attributed!
    bshd_dag_no_prov = ComputeDAG(
        name="bshd_no_prov",
        nodes=[
            _mk_node(0, "contiguous", "pointwise", 0.0, 2e6, {
                "in_shapes": [(2, 8, 64, 64)], "in_strides": [(32768, 64, 512, 1)], "in_elem_sizes": [2],
                "out_shape": (2, 8, 64, 64), "out_strides": (32768, 4096, 64, 1),
            }),
            _mk_node(1, "scaled_dot_product_attention", "sdpa", 1e8, 1e6, {
                "layout": "bhsd", "in_shapes": [(2, 8, 64, 64)], "in_strides": [(32768, 4096, 64, 1)],
                "in_elem_sizes": [2], "in_storage_offsets": [0], "out_shape": (2, 8, 64, 64),
            }, parents=[0]),
        ],
        input_bytes=1e6, output_bytes=1e6, param_bytes=0.0,
    )
    lay_np = analyze_dag_layouts(bshd_dag_no_prov, GPU_PRESETS["rtx5090_measured"])
    pb_np = {p["plan_id"]: p for p in lay_np["layout_plans"]}["keep_bshd_for_flash_attention"]
    assert pb_np["connected_copy_event_ids"] == [] and pb_np["candidate_copy_saved_mb"] is None
    assert pb_np["unverified_parent_copy_event_ids"] == [0]

    bshd_dag_prov = ComputeDAG(
        name="bshd_explicit_prov",
        nodes=[
            bshd_dag_no_prov.nodes[0],
            _mk_node(1, "scaled_dot_product_attention", "sdpa", 1e8, 1e6, {
                "layout": "bhsd", "qkv_parent_ids": [0],
                "in_shapes": [(2, 8, 64, 64)], "in_strides": [(32768, 4096, 64, 1)],
                "in_elem_sizes": [2], "in_storage_offsets": [0], "out_shape": (2, 8, 64, 64),
            }, parents=[0]),
        ],
        input_bytes=1e6, output_bytes=1e6, param_bytes=0.0,
    )
    lay_p = analyze_dag_layouts(bshd_dag_prov, GPU_PRESETS["rtx5090_measured"])
    pb_p = {p["plan_id"]: p for p in lay_p["layout_plans"]}["keep_bshd_for_flash_attention"]
    assert pb_p["connected_copy_event_ids"] == [0] and pb_p["candidate_copy_saved_mb"] == 2.0


def test_gemm_schedule_competition_z3_and_adversarial_soundness() -> None:
    """Verify competitive tile/Split-K/Stream-K solver, exact Z3 complete-domain SAT/UNSAT, Stream-K/L2 math & BF16 guard."""
    rtx = GPU_PRESETS["rtx5090_measured"]
    h100 = GPU_PRESETS["h100"]

    rep = solve_gemm_schedule(
        192, 2304, 5120, dtype="bf16", device=rtx, epilogue_ops=("silu",), target_name="expert.up_proj"
    )
    assert rep["n_feasible"] > 0 and len(rep["top_candidates"]) >= 1
    for cand in rep["top_candidates"] + rep["alternatives"]:
        assert cand["staged_smem_kb"] <= 99.0
        assert cand["schedule_kind"] != "warp_specialized_persistent"
    assert rep["epilogue_fusion"]["eliminated_hbm_mib"] > 0.0
    # P0-09: BF16 must NEVER be recommended for FP16 accumulation!
    assert rep["numerical_contract"]["recommended_accum"] == "fp32"
    assert rep["numerical_contract"]["fp32_accum_atol"] is not None

    # Split-K allocation vs write+read IO traffic (2x allocation)
    sk_cands = [c for c in rep["top_candidates"] + rep["alternatives"] if c["schedule_kind"] == "split_k_two_stage"]
    if sk_cands:
        sc = sk_cands[0]
        assert abs(sc["workspace_io_mib"] - 2.0 * sc["split_k_workspace_mib"]) <= 0.01

    # On H100 (sm90), warp_specialized_persistent IS eligible
    rep_h100 = solve_gemm_schedule(1024, 4096, 4096, dtype="bf16", device=h100, top_k=6)
    all_h100_kinds = {c["schedule_kind"] for c in rep_h100["top_candidates"] + rep_h100["alternatives"]}
    assert "warp_specialized_persistent" in all_h100_kinds or rep_h100["n_feasible"] > 0

    # P0-04: Exact Stream-K contiguous K-tile boundary formula on 1 tile / 8 k-iters / 4 CTAs -> 3 partials
    p_part, bal, max_p = _simulate_stream_k_partitions(1, 8, 4)
    assert (p_part, bal, max_p) == (3, 1.0, 3)

    # P1-06 & Round-2 P1-03: L2=0 yields exact 0.0 reuse; 9-wave grid (tiles_m=1, tiles_n=17, n_sm=2) yields exact 4/17!
    _, l2_zero = _simulate_l2_swizzle_reuse(4, 4, 64, 64, 256, 2.0, 170, 0.0)
    assert l2_zero == 0.0
    _, l2_9w = _simulate_l2_swizzle_reuse(1, 17, 16, 16, 16, 2.0, 2, float(1024**2))
    assert abs(l2_9w - (4.0 / 17.0)) < 1e-9

    # Round-2 P1-01: Stream-K workspace IO must NOT be double-counted in main + fixup!
    sk_dev = GPU(
        name="TinyBWTest", F=1e16, BW=1e9, t=1e-9, tau_graph=1e-9, sram_bytes=0.0,
        l2_bw_gbs=1000.0, arch="sm80", vendor="nvidia", sm_count=2, smem_per_sm_kb=164.0,
    )
    sk_rep = solve_gemm_schedule(16, 16, 32, dtype="bf16", device=sk_dev, allow_split_k=False, allow_warp_spec=False, top_k=6)
    sk_stream = next(c for c in sk_rep["top_candidates"] + sk_rep["alternatives"] if c["schedule_kind"] == "stream_k_persistent" and c["BLOCK_K"] == 16)
    # 2048 B (A+B) + 512 B (C) + 2048 B (ws R+W) = 4608 B (NOT 6656 B!)
    assert abs(sk_stream["est_dram_traffic_mib"] - (4608.0 / (1024.0**2))) < 1e-3

    # P0-03: Tiny 1x1x1 GEMM works without 0.05 floor distortion
    rep_tiny = solve_gemm_schedule(1, 1, 1, dtype="bf16", device=rtx)
    assert rep_tiny["n_feasible"] > 0 and rep_tiny["best_schedule"]["m_tail_utilization_pct"] < 10.0

    # P0-01 & Round-2 P0-01: Z3 searches COMPLETE domain with EXACT lossless IEEE-754 rationals (nextafter below floor -> UNSAT!)
    z3_sat = prove_schedule_z3(192, 2304, 5120, rtx, dtype="bf16")
    assert z3_sat["status"] == "SAT" and z3_sat["n_domain_candidates"] >= rep["n_feasible"]
    assert z3_sat["witness_est_us_exact"] is not None
    z3_hi_occ = prove_schedule_z3(192, 2304, 5120, rtx, dtype="bf16", min_occupancy_pct=50.0)
    assert z3_hi_occ["status"] == "SAT" and z3_hi_occ["witness_schedule"] is not None
    z3_unsat = prove_schedule_z3(192, 2304, 5120, rtx, dtype="bf16", target_us=1.0)
    assert z3_unsat["status"] == "UNSAT" and len(z3_unsat["unsat_core"]) >= 1

    # Exact ULP boundary below launch floor (1.0 us -> nextafter(1.0, 0.0) MUST be UNSAT, never rounded up!)
    ulp_dev = GPU(
        name="ULPFloorTest", F=1e16, BW=1e15, t=1e-6, tau_graph=1e-6, sram_bytes=1e7,
        arch="sm80", vendor="nvidia", sm_count=32, smem_per_sm_kb=164.0,
    )
    z3_ulp = prove_schedule_z3(16, 16, 16, ulp_dev, dtype="bf16", target_us=math.nextafter(1.0, 0.0))
    assert z3_ulp["status"] == "UNSAT"

    # Invalid inputs rejected cleanly
    for bad in (
        lambda: solve_gemm_schedule(0, 64, 64, device=rtx),
        lambda: solve_gemm_schedule(64, -1, 64, device=rtx),
        lambda: prove_schedule_z3(64, 64, 64, rtx, target_us=float("nan")),
    ):
        with pytest.raises(ValueError):
            bad()

    # Blueprint cuBLAS contracts & Advisor skinny GEMM integration
    mod = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
    bp = plan_fusion_blueprint(mod, (1, 256, 512), gpu=rtx, dtype="bf16")
    cublas_ks = [k for k in bp["kernels"] if k["backend"] == "cublas"]
    assert len(cublas_ks) >= 1 and cublas_ks[0]["est_smem_kb"] > 0.0 and "BLOCK_M" in cublas_ks[0]["tile_config"]

    adv = advise_torch_graph(nn.Linear(5120, 2304), (192, 5120), gpu=rtx, dtype="bf16")
    skinny = [p for p in adv["prescriptions"] if p["category"] == "sm_wave_starvation_split_k"]
    assert len(skinny) == 1 and "best_schedule" in skinny[0]["details"]["skinny_nodes"][0]


def test_ptx_perf_ptxas_log_and_inductor_adversarial() -> None:
    """Verify static PTX diagnostics, Horner vs reduction safety, ptxas binding & evidence, and Inductor isolation."""
    bad_ptx = """
.version 8.5
.target sm_120
.address_size 64
.visible .entry bad_kernel(.param .u64 p_in, .param .u64 p_out) {
    .reg .f32 %f<12>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .pred %p<2>;
    .local .align 4 .b8 __local_depot0[64];
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    mov.u32 %r0, 0;
LOOP:
    div.u32 %r1, %r0, 7;
    ld.global.f32 %f1, [%rd0];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    fma.rn.f32 %f0, %f1, %f3, %f0;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    fma.rn.f32 %f0, %f1, %f5, %f0;
    st.local.f32 [%rd1], %f0;
    cp.async.wait_group 0;
    add.u32 %r0, %r0, 1;
    setp.lt.u32 %p0, %r0, 64;
    @%p0 bra LOOP;
    st.global.f32 [%rd1], %f0;
    ret;
}
"""
    ptxas_sample = """
ptxas info    : Compiling entry function 'bad_kernel' for 'sm_120'
ptxas info    : Function properties for bad_kernel
    64 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 136 registers, 32768 bytes smem
"""
    rep = audit_ptx_performance(bad_ptx, arch="sm_120", ptxas_log=ptxas_sample, threads_per_cta=128)
    codes = {f["code"] for f in rep["findings"]}
    assert "PTX-PERF-LOCAL-MEM" in codes
    assert "PTX-PERF-SCALAR-GMEM" in codes
    assert "PTX-PERF-REDUCTION-CHAIN-CANDIDATE" in codes
    assert "PTX-PERF-WAIT-GROUP-ZERO" in codes
    assert "PTX-PERF-INT-DIV-IN-LOOP" in codes
    assert "PTXAS-COMPILED-SPILL" in codes
    assert rep["evidence"]["ptxas_registers_and_spills"] == "COMPILED"
    assert rep["ptxas_compiled"]["kernels"][0]["next_reg_cliff_down"] is None

    # At 16 KiB SMEM on sm120 (100 KiB/SM), 136 -> 128 unlocks +1 CTA/SM; explicit dynamic_smem_bytes=0 -> DERIVED
    ptxas_16k = ptxas_sample.replace("32768 bytes smem", "16384 bytes smem")
    plog_16k = parse_ptxas_log(
        ptxas_16k, threads_per_cta=128, dynamic_smem_bytes=0, device=GPU_PRESETS["rtx5090_measured"]
    )
    assert plog_16k["kernels"][0]["next_reg_cliff_down"] == 128
    assert plog_16k["kernels"][0]["occupancy_evidence"] == "DERIVED"

    # Missing dynamic_smem_bytes -> occupancy_evidence must NOT be DERIVED
    plog_no_dyn = parse_ptxas_log(ptxas_16k, threads_per_cta=128, device=GPU_PRESETS["rtx5090_measured"])
    assert plog_no_dyn["kernels"][0]["occupancy_evidence"] == "ESTIMATED"

    # Unmatched kernel name in ptxas_log must NOT upgrade PTX audit evidence to COMPILED!
    wrong_log = ptxas_sample.replace("bad_kernel", "other_kernel")
    rep_unmatched = audit_ptx_performance(bad_ptx, arch="sm_120", ptxas_log=wrong_log, threads_per_cta=128)
    assert rep_unmatched["evidence"]["ptxas_registers_and_spills"] == "UNMATCHED"
    assert not any(f["code"] == "PTXAS-COMPILED-SPILL" for f in rep_unmatched["findings"])

    # Empty & header-only ptxas logs + helper-function spill isolation + partial spill (0 stores, missing loads -> None!)
    assert parse_ptxas_log("")["status"].lower() == "unavailable"
    hdr_only = parse_ptxas_log("ptxas info    : Compiling entry function 'k' for 'sm_120'\n")
    assert hdr_only["status"].lower() == "partial" and hdr_only["kernels"][0]["has_register_spill"] is None
    half_spill = parse_ptxas_log(
        "ptxas info    : Compiling entry function 'k' for 'sm_120'\n"
        "ptxas info    : Function properties for k\n"
        "    0 bytes stack frame, 0 bytes spill stores\n"
        "ptxas info    : Used 32 registers, 0 bytes smem\n"
    )
    assert half_spill["kernels"][0]["has_register_spill"] is None and half_spill["any_spill"] is None
    helper_log = parse_ptxas_log(
        "ptxas info    : Compiling entry function 'main_k' for 'sm_120'\n"
        "ptxas info    : Function properties for main_k\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 48 registers, 0 bytes smem\n"
        "ptxas info    : Function properties for helper_dev_fn\n"
        "    64 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
        "ptxas info    : Used 16 registers, 128 bytes smem\n"
    )
    assert helper_log["kernels"][0]["has_register_spill"] is False and helper_log["kernels"][0]["spill_store_bytes"] == 0
    assert helper_log["kernels"][0]["registers"] == 48 and helper_log["kernels"][0]["smem_bytes"] == 0

    # Helper register record when entry registers are still unknown must FAIL CLOSED (never contaminate entry!)
    helper_ambig = parse_ptxas_log(
        "ptxas info    : Compiling entry function 'main_k' for 'sm_120'\n"
        "ptxas info    : Function properties for helper_dev_fn\n"
        "ptxas info    : Used 32 registers, 128 bytes smem\n"
    )
    assert helper_ambig["kernels"][0]["registers"] is None and helper_ambig["kernels"][0]["evidence"] == "PARTIAL"

    # Horner polynomial recurrence `fma %f0, %f0, %f1, %f2` must NOT emit REDUCTION-CHAIN-CANDIDATE!
    horner_ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry horner_k() {
    .reg .f32 %f<6>;
    fma.rn.f32 %f0, %f0, %f1, %f2;
    fma.rn.f32 %f0, %f0, %f1, %f3;
    fma.rn.f32 %f0, %f0, %f1, %f4;
    fma.rn.f32 %f0, %f0, %f1, %f5;
    ret;
}
"""
    rep_horner = audit_ptx_performance(horner_ptx)
    assert rep_horner["module_ptx_target"] == "sm_90a" and rep_horner["target_arch"] == "sm90"
    h_codes = {f["code"] for f in rep_horner["findings"]}
    assert "PTX-PERF-REDUCTION-CHAIN-CANDIDATE" not in h_codes
    assert "PTX-PERF-SERIAL-FP-RAW-CHAIN" in h_codes

    # `mov` breaks FMA chain; 1 load -> 2 near uses counts 1 load & 2 edges; fp64/div/v2.b16 classified properly
    mix_ptx = """
.version 8.5
.target sm_120
.address_size 64
.visible .entry mix_k(.param .u64 p) {
    .reg .f32 %f<6>;
    .reg .f64 %fd<4>;
    .reg .b16 %h<4>;
    .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [p];
    ld.global.v2.b16 {%h0, %h1}, [%rd0];
    ld.global.f32 %f1, [%rd0];
    add.f32 %f2, %f1, %f1;
    mul.f32 %f3, %f1, %f2;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    mov.f32 %f0, %f3;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    fma.rn.f64 %fd0, %fd1, %fd2, %fd3;
    div.rn.f32 %f4, %f1, %f2;
    cp.async.commit_group;
    ret;
}
"""
    rep_mix = audit_ptx_performance(mix_ptx)
    km = rep_mix["kernels"][0]
    dep = km["dependency_analysis"]
    assert dep["max_serial_fp_chain"] == 2  # add.f32 %f2 -> mul.f32 %f3 / fma.rn.f32 %f0 (all-src RAW depth = 2)
    assert dep["near_consumed_load_count"] == 1 and dep["near_load_use_edges"] == 3
    assert km["instruction_mix"]["fp64_alu"] >= 1
    assert km["instruction_mix"]["sfu"] >= 1
    assert km["instruction_mix"]["sync_and_async_wait"] >= 1
    assert km["instruction_mix"]["global_vec32"] >= 1

    # WGMMA on sm120 triggers high-severity ISA mismatch
    wgmma_ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_wgmma() {
    .reg .f32 %f<4>;
    .reg .b64 %rd<2>;
    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd0, %rd1, 1, 1, 1;
    ret;
}
"""
    rep_isa = audit_ptx_performance(wgmma_ptx, arch="sm_120")
    assert any(f["code"] == "PTX-PERF-ISA-WGMMA-UNSUPPORTED" and f["severity"] == "high" for f in rep_isa["findings"])

    # Inductor inspection: empty -> UNAVAILABLE; @triton_heuristics decorator isolation; extern_epilogue_candidates separated
    assert inspect_inductor_kernels("")["evidence"] == "UNAVAILABLE"
    ind_code = """
@triton_heuristics.pointwise(size_hints=[256], filename=__file__, triton_meta={'signature': {}, 'num_warps': 4, 'num_stages': 2})
@triton.jit
def triton_poi_k0(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    x = tl.load(in_ptr0 + tl.arange(0, XBLOCK))
    tl.store(out_ptr0, x)

def tag(*a, **k):
    return lambda f: f

@tag("(", num_warps=16)
def unrelated_python_helper():
    return ")"

@triton_heuristics.reduction(size_hints=[256, 512], triton_meta={'num_warps': 8, 'num_stages': 3})
@triton.jit
def triton_red_fused_norm_0(in_ptr0, out_ptr0, xnumel, rnumel, XBLOCK: tl.constexpr, RBLOCK: tl.constexpr):
    for roffset in range(0, rnumel, RBLOCK):
        x = tl.load(in_ptr0 + roffset * 64)
    tl.store(out_ptr0, x)

def call(args):
    buf0 = empty_strided_cuda((256, 512), (512, 1), torch.bfloat16)
    extern_kernels.mm(arg0, arg1, out=buf0)
    triton_poi_fused_gelu_1.run(buf0, buf1, 131072, grid=grid(131072), stream=stream0)
    triton_red_fused_norm_0.run(buf1, buf2, 256, 512, grid=grid(256), stream=stream0)
"""
    insp = inspect_inductor_kernels(ind_code)
    assert insp["n_inspected_triton_kernels"] == 2
    by_name = {k["kernel"]: k for k in insp["kernels"]}
    assert by_name["triton_poi_k0"]["source_num_warps"] == 4
    assert by_name["triton_red_fused_norm_0"]["source_num_warps"] == 8
    assert by_name["triton_red_fused_norm_0"]["kind"] == "looped_reduction"
    assert by_name["triton_red_fused_norm_0"]["heuristic_strided_lane_index"] is True
    assert by_name["triton_poi_k0"]["heuristic_strided_lane_index"] is False

    mod = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.LayerNorm(512))
    gap = analyze_inductor_gap(mod, (1, 256, 512), ind_code, gpu="rtx5090_measured", dtype="bf16")
    assert len(gap["extern_epilogue_candidates"]) >= 1
    assert len(gap["triton_kernel_details"]) == 2


def test_optimize_module_cli_verify_ptx_perf_and_mcp_adversarial(tmp_path: Path) -> None:
    """Verify optimize_module single-model plans, depthwise conv exclusion, CLI flags, strict exit code, and MCP parity."""
    mod = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
    plan = optimize_module(
        mod, (1, 256, 512), gpu="rtx5090_measured", dtype="bf16",
        depth="instruction", top_k=3, emit_triton=True, use_z3=True,
    )
    raw_json = json.dumps(plan, allow_nan=False)
    assert len(raw_json) > 200

    plans_by_id = {p["plan_id"]: p for p in plan["counterfactual_plans"]}
    assert set(plans_by_id.keys()) == {
        "P0_baseline_eager",
        "P1_graph_layout_cleanup",
        "P2_compile_cudagraph_stage_fused",
        "P3_custom_fusion_blueprint",
        "P4_persistent_megakernel",
    }
    assert plans_by_id["P4_persistent_megakernel"]["est_latency_us"] >= plan["bounds_summary_us"]["T_abs_floor_us"] - 1e-6
    assert plans_by_id["P0_baseline_eager"]["est_latency_us"] >= plans_by_id["P2_compile_cudagraph_stage_fused"]["est_latency_us"]
    assert plans_by_id["P3_custom_fusion_blueprint"]["est_latency_us"] >= plan["bounds_summary_us"]["T_abs_floor_us"] - 1e-6
    assert "P0_baseline_eager" in plan["pareto_frontier"]
    assert plan["triton_scaffold"] is not None and "PROOFLINE_AUTOTUNE_CONFIGS" in plan["triton_scaffold"]
    assert plan["warp_analysis"]["z3_schedule_certificate"]["status"] == "SAT"
    assert plan["evidence_tiers"]["shapes_strides_dtypes"] == "STATIC"
    assert plan["evidence_tiers"]["paired_candidate_speedup"] == "UNMEASURED"

    text = format_optimization_plan(plan)
    assert "PROOFLINE" in text and "[01] Counterfactual Plans" in text and "[06] Evidence Provenance" in text

    # Depthwise 3x3 conv MUST be skipped from dense GEMM schedules (not modeled as dense GEMM!)
    dw_conv = nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32)
    dw_plan = optimize_module(dw_conv, (1, 32, 32, 32), gpu="rtx5090_measured", dtype="bf16", depth="kernel")
    assert len(dw_plan["kernel_schedules"]) == 0
    assert len(dw_plan["gemm_schedule_coverage"]["skipped_non_gemm_convs"]) == 1

    # R2 P0 #2 & P1-03: include_backward=True at depth="graph" keeps P0/P1/P2 in fwd_bwd scope with explicit proxy label!
    graph_bwd = optimize_module(mod, (1, 128, 512), gpu="rtx5090_measured", dtype="bf16", depth="graph", include_backward=True)
    gb_plans = {p["plan_id"]: p for p in graph_bwd["counterfactual_plans"]}
    assert all(p["phase_scope"] == "fwd_bwd" for p in graph_bwd["counterfactual_plans"])
    assert gb_plans["P0_stage_training_proxy"]["is_baseline_proxy"] is True
    assert gb_plans["P0_stage_training_proxy"]["est_latency_us"] >= gb_plans["P2_compile_cudagraph_stage_fused"]["est_latency_us"]

    # R3 P1: Mixed-mode model restoration (training model with frozen eval BatchNorm must preserve per-submodule training flags!)
    class MixedModeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(64, 64)
            self.bn = nn.BatchNorm1d(64)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.lin(x))

    mm = MixedModeNet()
    mm.train(True)
    mm.bn.eval()
    _ = optimize_module(mm, (8, 64), gpu="rtx5090_measured", dtype="fp32", depth="graph")
    assert mm.training is True and mm.lin.training is True and mm.bn.training is False

    # Invalid arg validation in Python API
    with pytest.raises(ValueError):
        optimize_module(mod, (1, 64, 512), memory_budget_mb=32.0, include_backward=False)

    # Live CLI: `proofline optimize --backward --json`
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "optimize", "examples/quickstart_models.py:transformer_block",
            "--input", "1,128,512", "--gpu", "rtx5090_measured",
            "--depth", "warp", "--top-k", "2", "--backward", "--recompute", "auto", "--mem-budget-mb", "64",
            "--emit-triton", "--json",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["arch"] == "sm120" and cli_rep["execution_contract"]["include_backward"] is True
    assert all(p["phase_scope"] == "fwd_bwd" for p in cli_rep["counterfactual_plans"])
    assert cli_rep["triton_scaffold"] is not None

    # Live CLI: `proofline verify-ptx --perf --strict` exits 1 when ONLY perf_audit has a high-severity finding
    ptx_path = tmp_path / "wgmma_on_sm120.ptx"
    ptx_path.write_text(
        ".version 8.5\n.target sm_90a\n.address_size 64\n"
        ".visible .entry k() { .reg .f32 %f<4>; .reg .b64 %rd<2>; "
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd0, %rd1, 1, 1, 1; ret; }\n",
        encoding="utf-8",
    )
    proc_ptx = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "verify-ptx", str(ptx_path), "--arch", "sm_120", "--no-z3", "--perf", "--strict", "--json",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ptx.returncode == 1
    ptx_rep = json.loads(proc_ptx.stdout)
    assert any(f["code"] == "PTX-PERF-ISA-WGMMA-UNSUPPORTED" for f in ptx_rep["perf_audit"]["findings"])

    # MCP server: `tools/list` has 14 tools including v2.0/v2.1 `proofline_optimize`/`schedule`/`reconcile`/`bench`/`autoloop`/`locate_error`; strict schema enforcement
    list_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tools = {t["name"]: t for t in list_resp["result"]["tools"]}
    assert len(tools) == 14 and {"proofline_optimize", "proofline_schedule", "proofline_reconcile", "proofline_bench", "proofline_autoloop", "proofline_locate_error"} <= set(tools)
    assert tools["proofline_optimize"]["inputSchema"]["additionalProperties"] is False

    call_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "proofline_optimize",
                "arguments": {
                    "target": str(repo_root / "examples" / "quickstart_models.py") + ":mlp_block",
                    "input_spec": "1,128,512",
                    "gpu": "rtx5090_measured",
                    "depth": "kernel",
                    "top_k": 2,
                },
            },
        }
    )
    assert call_resp["result"].get("isError") is not True
    mcp_payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert mcp_payload["arch"] == "sm120" and len(mcp_payload["counterfactual_plans"]) == 5

    # Reject bogus key AND reject memory_budget_mb without include_backward=True
    for bad_args in (
        {"target": "examples/quickstart_models.py:mlp_block", "input_spec": "1,64,128", "bogus": 1},
        {"target": "examples/quickstart_models.py:mlp_block", "input_spec": "1,64,128", "memory_budget_mb": 32.0},
    ):
        bad_resp = handle_mcp_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "proofline_optimize", "arguments": bad_args}}
        )
        assert bad_resp["result"]["isError"] is True
