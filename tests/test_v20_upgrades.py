"""Comprehensive adversarial & integration tests for Proofline v2.0.0 upgrades:
  1. Hardware evidence reconciliation (`hw_evidence`: NCU CSV, SASS, Inductor/Triton cache)
  2. Non-GEMM discrete schedule solvers (`non_gemm_solvers`: Attention/MLA, MoE Grouped GEMM, Fused Reductions)
  3. Paired benchmark & strict numerical parity gate (`bench`)
  4. Interactive HTML visualizers (`reporting`), CLI subcommands, and MCP tools
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {tok!r}")


def _strict_json_roundtrip(obj: object) -> object:
    raw = json.dumps(obj, allow_nan=False)
    return json.loads(raw, parse_constant=_reject_nonfinite)


# ---------------------------------------------------------------------------
# 1. Hardware Evidence Reconciliation Tests (NCU / SASS / Inductor Cache)
# ---------------------------------------------------------------------------

def test_ncu_csv_details_and_raw_edge_cases() -> None:
    from proofline.hw_evidence import parse_ncu_csv

    # 1a. Details long format with UTF-8 BOM, ==PROF== preamble, ratio occupancy, scaled sectors/requests,
    #     separate DRAM vs Memory Throughput, partial bank conflicts (ld only), zero stalls, and negative values rejected!
    details_csv = (
        "\ufeff==PROF== Connected to process 1234\n"
        '"ID","Process ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","100","gemm_kernel","gpu__time_duration.sum","ns","250,000"\n'
        '"0","100","gemm_kernel","sm__maximum_warps_per_active_cycle_pct","ratio","0.75"\n'
        '"0","100","gemm_kernel","sm__warps_active.avg.pct_of_peak_sustained_active","%","68.5"\n'
        '"0","100","gemm_kernel","launch__registers_per_thread","","64"\n'
        '"0","100","gemm_kernel","launch__shared_mem_per_block_static","byte","16384"\n'
        '"0","100","gemm_kernel","Memory Throughput","%","91.0"\n'
        '"0","100","gemm_kernel","DRAM Throughput","%","8.0"\n'
        '"0","100","gemm_kernel","Compute (SM) Throughput","%","72.0"\n'
        '"0","100","gemm_kernel","l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","Msector","1"\n'
        '"0","100","gemm_kernel","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum","Krequest","250"\n'
        '"0","100","gemm_kernel","smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct","%","96.0"\n'
        '"0","100","gemm_kernel","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","","0"\n'
        '"0","100","gemm_kernel","smsp__warp_issue_stalled_barrier_per_warp_active.pct","%","0"\n'
        '"0","100","gemm_kernel","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","0"\n'
        '"0","100","gemm_kernel","lts__t_sector_hit_rate.pct","%","300"\n'
    )
    rep = parse_ncu_csv(details_csv)
    assert rep["status"] == "ok" and rep["evidence"] == "MEASURED"
    assert rep["n_kernels"] == 1
    k0 = rep["kernels"][0]
    assert k0["duration_us"] == pytest.approx(250.0, rel=1e-6)
    assert k0["theoretical_occupancy_pct"] == pytest.approx(75.0, rel=1e-6)
    assert k0["achieved_occupancy_pct"] == pytest.approx(68.5, rel=1e-6)
    assert k0["registers_per_thread"] == 64
    # Partial SMEM (static only -> total stays None, lower bound = 16 KiB!)
    assert k0["shared_mem_per_block_kib"] is None
    assert k0["shared_mem_lower_bound_kib"] == pytest.approx(16.0, rel=1e-6)
    assert k0["shared_mem_coverage"] == "partial_static_only"
    # Memory Throughput (91%) MUST NOT overwrite DRAM Throughput (8%)!
    assert k0["memory_subsystem_throughput_pct"] == pytest.approx(91.0, rel=1e-6)
    assert k0["dram_throughput_pct"] == pytest.approx(8.0, rel=1e-6)
    assert k0["inferred_wall_heuristic"] == "compute"
    # Scaled counts: 1 Msector / 250 Krequest == 4.0
    assert k0["gmem_load_sectors_per_req"] == pytest.approx(4.0, rel=1e-6)
    # Partial bank conflicts (ld only -> total stays None!)
    assert k0["smem_bank_conflicts_total"] is None
    assert k0["bank_conflicts_coverage"] == "partial_ld_only"
    # Zero stalls -> dominant_stall is None!
    assert k0["dominant_stall"] is None
    # Out-of-range 300% L2 hit rate rejected!
    assert k0["l2_hit_rate_pct"] is None
    _strict_json_roundtrip(rep)

    # 1b. Raw wide CSV with duplicate IDs (10 us + 90 us = 100 us, NEVER 180 us!)
    raw_csv = (
        "ID,Kernel Name,Duration,Achieved Occupancy\n"
        ",,us,%\n"
        "0,K,10,50\n"
        "0,K,90,75\n"
    )
    rep_raw = parse_ncu_csv(raw_csv)
    assert rep_raw["status"] == "ok"
    assert rep_raw["n_kernels"] == 2
    assert [k["duration_us"] for k in rep_raw["kernels"]] == [10.0, 90.0]
    assert rep_raw["aggregate"]["total_duration_us"] == pytest.approx(100.0, rel=1e-6)
    _strict_json_roundtrip(rep_raw)


def test_sass_parser_dual_issue_hgmma_multiarch_and_rejection() -> None:
    from proofline.hw_evidence import parse_sass_dump

    # Non-SASS text MUST fail closed as UNPARSED!
    bad = parse_sass_dump("THIS IS NOT SASS;\nANOTHER RANDOM LINE;")
    assert bad["status"] == "parse_error" and bad["evidence"] == "UNPARSED"

    # Dual-issue line + Hopper HGMMA + REDUX (not atomic!) + multi-arch fatbin
    sass_txt = """
Fatbin elf code:
arch = sm_80
Function : k_ampere
/*0000*/ { LDG.E.128 R8, [R2.64] ; STL [R1+0x10], R20 ; }
/*0010*/ REDUX.SUM.S32 R4, R5 ;
/*0020*/ HMMA.16816.F32 R12, R8, R4, R12 ;
/*0030*/ EXIT ;

Fatbin elf code:
arch = sm_90
Function : k_hopper
/*0000*/ UTMALDG.2D desc[UR4][R0.64], [R6] ;
/*0010*/ HGMMA.64x128x16.F32 R16, desc[UR4], desc[UR6], R16 ;
/*0020*/ EXIT ;
"""
    rep = parse_sass_dump(sass_txt)
    assert rep["status"] == "ok" and rep["evidence"] == "COMPILED"
    assert rep["multi_arch_fatbin"] is True
    assert rep["detected_arches"] == ["sm_80", "sm_90"]
    assert rep["n_kernels"] == 2
    k0, k1 = rep["kernels"]
    assert k0["arch"] == "sm_80"
    assert k0["counts"]["ldg_128b"] == 1
    assert k0["counts"]["stl_local_stores"] == 1
    assert k0["counts"]["warp_redux"] == 1
    assert k0["counts"]["memory_atomics_and_reds"] == 0
    assert k0["has_local_mem_access"] is True
    assert k0["register_spill_status"] == "UNKNOWN_FROM_SASS_ALONE"
    assert k0["min_registers_from_operands"] >= 21

    assert k1["arch"] == "sm_90"
    assert k1["has_tensor_core_mma"] is True
    assert "HGMMA" in k1["mma_families"]
    assert k1["has_async_copy_or_tma"] is True
    _strict_json_roundtrip(rep)


def test_inductor_cache_variant_isolation_and_reconciliation_guards(tmp_path: Path) -> None:
    from proofline.hw_evidence import inspect_inductor_cache, reconcile_hardware_evidence

    # 1. Unrelated JSON with only {"shared": 4096} MUST NOT become COMPILED!
    (tmp_path / "config.json").write_text(json.dumps({"shared": 4096}), encoding="utf-8")
    empty_res = inspect_inductor_cache(tmp_path)
    assert empty_res["evidence"] == "UNPARSED" and empty_res["n_linked_kernels"] == 0

    # 2. Two distinct hash subdirs with the SAME kernel symbol K stay isolated!
    h1 = tmp_path / "hash_a"
    h2 = tmp_path / "hash_b"
    h1.mkdir()
    h2.mkdir()
    (h1 / "K.json").write_text(
        json.dumps({"name": "triton_k", "num_warps": 4, "num_stages": 2, "shared": 8192, "n_regs": 64, "n_spills": 0}),
        encoding="utf-8",
    )
    (h2 / "K.json").write_text(
        json.dumps({"name": "triton_k", "num_warps": 8, "num_stages": 3, "shared": 32768, "n_regs": 128, "n_spills": 4}),
        encoding="utf-8",
    )
    # Source map isolation across closing triple quotes
    (tmp_path / "output_code.py").write_text(
        "# Source: layer_A\n"
        "triton_a = async_compile.triton('triton_a', '''\n"
        "@triton.jit\n"
        "def triton_a(x):\n"
        "    pass\n"
        "''')\n\n"
        "# Source: layer_B\n"
        "triton_b = async_compile.triton('triton_b', '''\n"
        "@triton.jit\n"
        "def triton_b(x):\n"
        "    pass\n"
        "''')\n",
        encoding="utf-8",
    )
    c_rep = inspect_inductor_cache(tmp_path)
    assert c_rep["evidence"] == "COMPILED"
    assert c_rep["any_compiled_spill"] is True
    k_variants = [k for k in c_rep["kernels"] if k["kernel_name"] == "triton_k"]
    assert len(k_variants) == 2
    assert {k["compiled_regs"] for k in k_variants} == {64, 128}
    ta = next(k for k in c_rep["kernels"] if k["kernel_name"] == "triton_a")
    tb = next(k for k in c_rep["kernels"] if k["kernel_name"] == "triton_b")
    assert "layer_A" in ta["pytorch_source_lines"] and "layer_B" not in ta["pytorch_source_lines"]
    assert "layer_B" in tb["pytorch_source_lines"]
    _strict_json_roundtrip(c_rep)

    # 3. Reconciliation guards:
    #    - 128-bit coalesced 16 sectors/req MUST NOT be refuted!
    #    - Partial bank conflicts (ld=0, st=None) MUST stay UNVERIFIED!
    #    - ptxas any_spill=None MUST stay UNVERIFIED!
    #    - plan=None MUST emit OBSERVATION_ONLY, NEVER CONFIRMED!
    #    - NaN values in pre-parsed dict MUST NOT produce CONFIRMED!
    ncu_128b = (
        "ID,Kernel Name,Duration,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,"
        "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,"
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum\n"
        ",,us,sector,request,\n"
        "0,vec128_k,50,16000,1000,0\n"
    )
    rec_no_plan = reconcile_hardware_evidence(
        None,
        ncu_csv=ncu_128b,
        ptxas_log={"evidence": "COMPILED", "any_spill": None},
    )
    by_chk = {c["check"]: c for c in rec_no_plan["reconciliation_checks"]}
    assert by_chk["register_spills"]["status"] == "UNVERIFIED"
    assert by_chk["ncu_gmem_coalescing"]["status"] != "REFUTED"
    assert by_chk["smem_bank_conflicts"]["status"] == "UNVERIFIED"
    assert rec_no_plan["summary"]["confirmed"] == 0

    rec_nan = reconcile_hardware_evidence(
        None,
        ncu_csv={
            "status": "ok",
            "evidence": "MEASURED",
            "kernels": [
                {
                    "kernel_name": "bad",
                    "smem_bank_conflicts_ld": float("nan"),
                    "smem_bank_conflicts_st": float("nan"),
                    "smem_bank_conflicts_total": float("nan"),
                    "bank_conflicts_coverage": "complete",
                    "l2_hit_rate_pct": float("nan"),
                }
            ],
        },
    )
    by_nan = {c["check"]: c for c in rec_nan["reconciliation_checks"]}
    assert by_nan["smem_bank_conflicts"]["status"] != "CONFIRMED"
    assert by_nan["l2_cache_reuse"]["status"] != "CONFIRMED"
    _strict_json_roundtrip(rec_nan)


# ---------------------------------------------------------------------------
# 2. Non-GEMM Low-Level Schedule Solver Tests
# ---------------------------------------------------------------------------

def test_attention_moe_and_reduction_solvers_invariants() -> None:
    from proofline.non_gemm_solvers import (
        _exact_causal_active_pairs,
        solve_attention_schedule,
        solve_fused_reduction_schedule,
        solve_moe_grouped_gemm_schedule,
    )

    # 2a. Exhaustive causal pair closed-form check over 32x32
    for ql in range(1, 33):
        for kvl in range(1, 33):
            expected = sum(min(kvl, max(0, kvl - ql + i + 1)) for i in range(ql))
            got, _ = _exact_causal_active_pairs(ql, kvl, True)
            assert got == expected

    # 2b. GQA packing NEVER crosses KV head boundaries: Hq=24, Hkv=2, Q=3, Br=16 -> 2 * ceil(12/5) = 6 CTAs
    att_gqa = solve_attention_schedule(
        batch=1, num_q_heads=24, num_kv_heads=2, q_len=3, kv_len=1024, head_dim=128, device="rtx5090_measured"
    )
    c16 = [c for c in att_gqa["top_candidates"] if c["Br"] == 16 and c["split_kv"] == 1]
    if c16:
        assert c16[0]["cta_count"] == 6

    # Prefill M-tail for Q=129, Br=128 is 129/256 (~0.5039), NOT 1.0!
    att_tail = solve_attention_schedule(
        batch=1, num_q_heads=8, q_len=129, kv_len=129, head_dim=64, causal=True, device="rtx5090_measured", top_k=10
    )
    for c in att_tail["top_candidates"]:
        assert c["est_effective_us"] + 1e-2 >= att_tail["work_summary"]["model_lower_bound_us"]
        if c["Br"] == 128:
            assert c["m_tail_efficiency"] == pytest.approx(129.0 / 256.0, rel=1e-3)

    # Causal Q=KV=128, Br=64, Bc=128 -> both Q-blocks see 1 KV tile -> imbalance == 1.0!
    att_eq = solve_attention_schedule(
        batch=1, num_q_heads=8, q_len=128, kv_len=128, head_dim=64, causal=True, device="rtx5090_measured", top_k=10
    )
    for c in att_eq["top_candidates"]:
        if c["Br"] == 64 and c["Bc"] == 128:
            assert c["cta_causal_imbalance_x"] == pytest.approx(1.0, rel=1e-6)

    # MLA absorbed latent attention contract
    att_mla = solve_attention_schedule(
        batch=1, num_q_heads=128, q_len=1, kv_len=4096, head_dim=128, mla_kv_lora_rank=512, mla_rope_dim=64, device="h200"
    )
    assert att_mla["variant"] == "mla"
    assert att_mla["problem"]["head_dim"] == 576 and att_mla["problem"]["v_head_dim"] == 512
    assert att_mla["problem"]["mla_rope_dim"] == 64
    _strict_json_roundtrip(att_mla)

    # 2c. MoE Grouped GEMM validation, degeneracy equivalence, capped Zipf, and remainder-preserving uniform baseline
    for bad_rc in ([1.9, 2.9], [True, 1], [0, 0]):
        with pytest.raises(ValueError):
            solve_moe_grouped_gemm_schedule(
                num_experts=2, total_tokens=8, top_k_experts=1, hidden_dim=256, ffn_dim=512, routing_counts=bad_rc  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        solve_moe_grouped_gemm_schedule(
            num_experts=2, total_tokens=8, top_k_experts=1, hidden_dim=256, ffn_dim=512, gated_mlp="false"  # type: ignore[arg-type]
        )
    # T=8, k=2, E=2 with skew=2.0 MUST stay capped at [8, 8]!
    moe_cap = solve_moe_grouped_gemm_schedule(
        num_experts=2, total_tokens=8, top_k_experts=2, hidden_dim=256, ffn_dim=512, skew_factor=2.0
    )
    assert moe_cap["routing_stats"]["max_tokens_per_active_expert"] == 8
    assert moe_cap["routing_stats"]["min_tokens_per_active_expert"] == 8

    # Single active expert degeneracy: all 3 strategies agree identically!
    moe_deg = solve_moe_grouped_gemm_schedule(
        num_experts=4, total_tokens=128, top_k_experts=1, hidden_dim=512, ffn_dim=1024, routing_counts=[128, 0, 0, 0]
    )
    sc = moe_deg["strategy_comparison"]
    assert sc["persistent_grouped_gemm"]["est_effective_us"] == pytest.approx(sc["padded_batched_gemm"]["est_effective_us"], rel=1e-6)
    assert sc["persistent_grouped_gemm"]["est_effective_us"] == pytest.approx(sc["per_expert_loop"]["est_effective_us"], rel=1e-6)
    assert moe_deg["n_feasible"] <= moe_deg["n_candidates_evaluated"]

    # Remainder-preserving uniform baseline: N=33, E=2 -> [17, 16] with BM=16 -> waste = (48-33)/48 = 31.25%
    moe_rem = solve_moe_grouped_gemm_schedule(
        num_experts=2, total_tokens=33, top_k_experts=1, hidden_dim=256, ffn_dim=512, routing_counts=[20, 13]
    )
    if moe_rem["best_schedule"]["BLOCK_M"] == 16:
        assert moe_rem["routing_stats"]["uniform_bm_tile_waste_pct"] == pytest.approx(31.25, abs=0.05)
    _strict_json_roundtrip(moe_rem)

    # 2d. Fused Reduction: dependency-sound split-row, occupancy-verified capacity limits, 1-pass streaming CE, 3RHb RoPE savings!
    red_huge = solve_fused_reduction_schedule(num_rows=1, hidden_dim=100000, op_kind="rmsnorm", device="rtx5090_measured")
    # 65,536 regs/SM cannot hold 100,000 FP32 regs in a single CTA!
    assert red_huge["capacity_limits"]["fits_persistent_regs"] is False
    # Split-row on RMSNorm MUST use 2-pass `split_row_two_kernel`, NEVER 1-pass!
    if red_huge["regime_comparison"].get("split_row_two_kernel"):
        assert red_huge["regime_comparison"]["split_row_two_kernel"]["hbm_read_passes"] == 2.0

    # Cross-entropy supports 1-pass online streaming!
    red_ce = solve_fused_reduction_schedule(num_rows=4, hidden_dim=128256, op_kind="cross_entropy", device="rtx5090_measured")
    assert red_ce["regime_comparison"]["looped_online_one_pass"] is not None
    assert red_ce["regime_comparison"]["looped_online_one_pass"]["hbm_read_passes"] == 1.0

    # RMSNorm + residual + RoPE unfused HBM saved = 3 * R * H * b_elem (NOT 4RHb!)
    red_rope = solve_fused_reduction_schedule(num_rows=100, hidden_dim=1000, op_kind="rmsnorm_residual_rope", dtype="bf16")
    assert red_rope["work_summary"]["unfused_hbm_saved_MB"] == pytest.approx(3.0 * 100 * 1000 * 2.0 / 1e6, rel=1e-6)
    _strict_json_roundtrip(red_rope)


# ---------------------------------------------------------------------------
# 3. Paired Benchmark & Strict Numerical Parity Gate Tests
# ---------------------------------------------------------------------------

def test_bench_parity_inplace_structure_dtypes_statistics_and_attachment() -> None:
    from proofline.bench import _paired_bootstrap_stats, attach_bench_to_plan, benchmark_pair

    # 3a. In-place mutation counterexample MUST fail parity!
    r_inplace = benchmark_pair(
        lambda x: x,
        lambda x: x.relu_(),
        (torch.tensor([-3.0, 2.0]),),
        dtype="fp32",
        backend="cpu",
        warmup=0,
        iters=2,
    )
    assert r_inplace["parity_passed"] is False
    assert r_inplace["verdict"] == "PARITY_FAILED"
    assert r_inplace["parity"]["candidate_mutates_input"] is True

    # 3b. Non-tensor / empty / mismatched structure outputs MUST NOT earn parity!
    for b_fn, c_fn in (
        (lambda x: 123, lambda x: -999),
        (lambda x: None, lambda x: {"failed": True}),
        (lambda x: torch.empty(0), lambda x: torch.empty(0)),
        (lambda x: (x, x + 1), lambda x: [x, x + 1]),
        (lambda x: {"a": x, "b": x + 1}, lambda x: {"c": x + 1, "d": x}),
        (lambda x: torch.tensor([16777216], dtype=torch.int64), lambda x: torch.tensor([16777217], dtype=torch.int64)),
        (lambda x: torch.tensor([True]), lambda x: torch.tensor([1], dtype=torch.int64)),
        (lambda x: torch.tensor([1.0 + 2.0j]), lambda x: torch.tensor([1.0 + 999.0j])),
        (lambda x: torch.tensor([1.0], dtype=torch.float64), lambda x: torch.tensor([1.0 + 1e-8], dtype=torch.float64)),
    ):
        r_bad = benchmark_pair(
            b_fn, c_fn, (torch.randn(4),), dtype="fp32", backend="cpu", warmup=0, iters=2, rtol=0.0, atol=0.0
        )
        assert r_bad["parity_passed"] is False, f"Should have failed parity: {r_bad}"

    # 3c. Invalid tolerances & bool flags rejected BEFORE running!
    for bad_kw in (
        {"atol": float("inf")},
        {"rtol": True},
        {"atol": -1.0},
        {"allow_shared_gpu": "False"},
        {"check_parity": "false"},
    ):
        with pytest.raises(ValueError):
            benchmark_pair(lambda x: x, lambda x: x, (torch.randn(4),), backend="cpu", **bad_kw)  # type: ignore[arg-type]

    # 3d. check_parity=False NEVER sets speedup_valid=True or plain MEASURED (even on regression exceeded!)
    r_nop = benchmark_pair(
        lambda x: x,
        lambda x: x + 1.0,
        (torch.randn(16),),
        dtype="fp32",
        backend="cpu",
        warmup=1,
        iters=6,
        check_parity=False,
        max_regression_pct=-99.0,
    )
    assert r_nop["speedup_valid"] is False
    assert r_nop["evidence_tier"] == "MEASURED_UNVERIFIED_PARITY"

    # 3e. Astra's n=300 opposite-direction estimand counterexample (median speedup = 0.8333x -> NEVER FASTER!)
    base_300 = [10.0] * 120 + [100.0] * 120 + [10.0] * 60
    cand_300 = [9.0] * 120 + [99.0] * 120 + [12.0] * 60
    st = _paired_bootstrap_stats(base_300, cand_300)
    assert st["speedup_median_x"] == pytest.approx(10.0 / 12.0, rel=1e-3)
    assert st["regression_pct"] == pytest.approx(20.0, rel=1e-2)
    assert st["speedup_ci95_x"][1] <= 1.0  # never claims speedup > 1!
    assert st["conflicting_metrics"] is True

    # Small sample & zero-timing guards
    st1 = _paired_bootstrap_stats([10.0], [9.0])
    assert st1["speedup_ci95_x"] is None
    st0 = _paired_bootstrap_stats([10.0, 10.0], [0.0, 0.0])
    assert st0["timing_valid"] is False and st0["speedup_median_x"] is None

    # 3f. Empty {"ok": True} CANNOT forge MEASURED in attach_bench_to_plan!
    fake_attached = attach_bench_to_plan({"device": "cpu", "dtype": "fp32"}, {"ok": True})
    assert fake_attached["evidence_tiers"]["paired_candidate_speedup"] == "UNMEASURED"

    # Real deterministic CPU paired benchmark passes parity and earns MEASURED!
    from proofline.optimizer import optimize_module
    from proofline.devices import GPU

    torch.manual_seed(0)
    m1 = nn.Linear(32, 32)
    torch.manual_seed(0)
    m2 = nn.Linear(32, 32)
    r_ok = benchmark_pair(m1, m2, (4, 32), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_ok["ok"] is True and r_ok["parity_passed"] is True and r_ok["evidence_tier"] == "MEASURED"
    assert r_ok["paired_comparison"]["speedup_ci95_x"] is not None
    # Minimal plan without workload_identity CANNOT claim plain MEASURED -> MEASURED_UNBOUND_WORKLOAD!
    attached_unbound = attach_bench_to_plan({"device": "cpu", "dtype": "fp32"}, r_ok)
    assert attached_unbound["evidence_tiers"]["paired_candidate_speedup"] == "MEASURED_UNBOUND_WORKLOAD"
    # Matching real optimize_module plan without expected_candidate earns MEASURED_BASELINE_ONLY_BOUND;
    # passing matching expected_candidate=m2 earns full MEASURED, while a mismatched candidate is rejected!
    cpu_dev = GPU("cpu", F=1e12, BW=1e11, t=1e-6, arch="cpu", vendor="cpu", sm_count=1)
    real_plan = optimize_module(m1, (4, 32), gpu=cpu_dev, dtype="fp32", depth="graph")
    attached_base_only = attach_bench_to_plan(real_plan, r_ok)
    assert attached_base_only["evidence_tiers"]["paired_candidate_speedup"] == "MEASURED_BASELINE_ONLY_BOUND"
    attached_bound = attach_bench_to_plan(real_plan, r_ok, expected_candidate=m2)
    assert attached_bound["evidence_tiers"]["paired_candidate_speedup"] == "MEASURED"
    attached_wrong_cand = attach_bench_to_plan(real_plan, r_ok, expected_candidate=nn.Linear(32, 32, bias=False))
    assert attached_wrong_cand["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"
    # Mismatched workload (different model / shape) rejected as UNMATCHED_WORKLOAD!
    diff_plan = optimize_module(nn.ReLU(), (4, 32), gpu=cpu_dev, dtype="fp32", depth="graph")
    assert attach_bench_to_plan(diff_plan, r_ok)["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"
    diff_shape_plan = optimize_module(m1, (8, 32), gpu=cpu_dev, dtype="fp32", depth="graph")
    assert attach_bench_to_plan(diff_shape_plan, r_ok)["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"
    # Mismatched dtype downgrades to UNMATCHED_WORKLOAD
    mismatched = attach_bench_to_plan({"device": "cpu", "dtype": "bf16"}, r_ok)
    assert mismatched["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"
    _strict_json_roundtrip(r_ok)


# ---------------------------------------------------------------------------
# 4. Integration: Non-GEMM Auto-Detection, HTML Reports, CLI & MCP
# ---------------------------------------------------------------------------

def test_optimizer_non_gemm_detection_html_cli_and_mcp(tmp_path: Path) -> None:
    from proofline.devices import GPU
    from proofline.mcp_server import handle_mcp_message
    from proofline.optimizer import optimize_module
    from proofline.reporting import render_blueprint_html_report, render_optimize_html_report
    from proofline.fusion_blueprint import plan_fusion_blueprint

    # 4a. Multi-dim LayerNorm((16, 32)) on (2, 16, 32) -> rows=2, hidden=512!
    class _MultiDimNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm((16, 32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.ln(x)

    p_md = optimize_module(_MultiDimNorm(), (2, 16, 32), gpu="rtx5090_measured", dtype="bf16", depth="kernel")
    reds = p_md["non_gemm_schedules"]["reduction"]
    assert len(reds) == 1
    assert reds[0]["problem"]["num_rows"] == 2
    assert reds[0]["problem"]["hidden_dim"] == 512

    # Rank-1 LayerNorm(64) on (64,) -> rows=1, hidden=64!
    p_r1 = optimize_module(nn.LayerNorm(64), (64,), gpu="rtx5090_measured", dtype="bf16", depth="kernel")
    assert p_r1["non_gemm_schedules"]["reduction"][0]["problem"]["num_rows"] == 1
    assert p_r1["non_gemm_schedules"]["reduction"][0]["problem"]["hidden_dim"] == 64

    # Non-last-axis softmax & log_softmax are NOT misscheduled as last-dim softmax!
    class _StridedAndLogSoftmax(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.log_softmax(torch.softmax(x, dim=1), dim=-1)

    p_sm = optimize_module(_StridedAndLogSoftmax(), (2, 16, 32), gpu="rtx5090_measured", dtype="bf16", depth="kernel")
    assert p_sm["non_gemm_schedules"]["reduction"] == []
    assert any(s["reason"] == "non_last_dim_or_unknown_softmax_axis" for s in p_sm["non_gemm_schedules"]["skipped_non_gemm_ops"])

    # 4b. Fake bench_report={"ok": True} CANNOT forge MEASURED inside optimize_module!
    p_fake = optimize_module(
        nn.Linear(64, 64), (4, 64), gpu="rtx5090_measured", dtype="bf16", depth="kernel", bench_report={"ok": True}
    )
    assert p_fake["evidence_tiers"]["paired_candidate_speedup"] == "UNMEASURED"

    # 4c. Custom unknown GPU embeds arch_capability_snapshot (no silent RTX 5090 substitution!) + HTML reports escape </script>
    custom_gpu = GPU("MyCustomH100Clone", F=500e12, BW=2000e9, t=2e-6, sm_count=64, arch="sm90", vendor="nvidia", smem_per_sm_kb=228.0)
    p_cust = optimize_module(nn.Linear(128, 128), (16, 128), gpu=custom_gpu, dtype="bf16", depth="warp")
    opt_html_path = tmp_path / "opt.html"
    opt_html = render_optimize_html_report(p_cust, out_path=opt_html_path, title="Test </script> Optimize")
    assert opt_html_path.is_file()
    assert "MyCustomH100Clone" in opt_html
    assert "sm90" in opt_html
    assert "</script> Optimize" not in opt_html  # escaped cleanly!

    bp = plan_fusion_blueprint(nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)), (2, 32, 64), "rtx5090_measured")
    bp_html_path = tmp_path / "bp.html"
    bp_html = render_blueprint_html_report(bp, out_path=bp_html_path)
    assert bp_html_path.is_file() and "Kernel Fusion Blueprint" in bp_html

    # 4d. MCP contract checks: 12 tools, cross-family schedule rejection, string-bool rejection, target/input_spec pairing!
    tools_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {"proofline_optimize", "proofline_schedule", "proofline_reconcile", "proofline_bench", "proofline_autoloop", "proofline_locate_error"} <= tool_names
    assert len(tool_names) == 14

    # Cross-family property (`m` on `reduction`) MUST error!
    r_xfam = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "proofline_schedule", "arguments": {"family": "reduction", "m": 1024}}}
    )
    assert "error" in r_xfam or r_xfam["result"].get("isError") is True

    # String boolean (`gated_mlp="false"`) MUST error!
    r_strb = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "proofline_schedule", "arguments": {"family": "moe", "gated_mlp": "false"}}}
    )
    assert "error" in r_strb or r_strb["result"].get("isError") is True

    # Reconcile target without input_spec MUST error!
    r_rec_err = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "proofline_reconcile", "arguments": {"target": "examples/quickstart_models.py:mlp_block", "sass_dump": "Function : k\n/*0000*/ EXIT ;"}}}
    )
    assert "error" in r_rec_err or r_rec_err["result"].get("isError") is True

    # Valid MCP schedule & bench (CPU) succeed with strict JSON!
    r_att = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "proofline_schedule", "arguments": {"family": "attention", "batch": 1, "num_q_heads": 32, "num_kv_heads": 8, "q_len": 1, "kv_len": 4096, "head_dim": 128}}}
    )
    att_payload = json.loads(r_att["result"]["content"][0]["text"], parse_constant=_reject_nonfinite)
    assert att_payload["variant"] == "gqa" and att_payload["best_schedule"] is not None

    mlp_target = str(ROOT / "examples" / "quickstart_models.py") + ":mlp_block"
    r_b = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "proofline_bench", "arguments": {"baseline": mlp_target, "candidate": mlp_target, "input_spec": "1,16,512", "dtype": "fp32", "backend": "cpu", "warmup": 1, "iters": 12}}}
    )
    b_payload = json.loads(r_b["result"]["content"][0]["text"], parse_constant=_reject_nonfinite)
    assert b_payload["ok"] is True and b_payload["parity_passed"] is True

    # 4e. CLI smoke tests (zero-GPU): schedule, bench, optimize --html, blueprint --html
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]
    p_sch = subprocess.run(
        py + ["schedule", "attention", "--batch", "1", "--heads", "32", "--kv-heads", "8", "--q-len", "1", "--kv-len", "2048", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(p_sch.stdout, parse_constant=_reject_nonfinite)["variant"] == "gqa"

    # CLI schedule rejects cross-family flag `--m` on `reduction`
    p_sch_bad = subprocess.run(
        py + ["schedule", "reduction", "--m", "128"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
    )
    assert p_sch_bad.returncode != 0

    p_cli_b = subprocess.run(
        py + ["bench", "examples/quickstart_models.py:mlp_block", "examples/quickstart_models.py:mlp_block", "--input", "1,16,512", "--dtype", "fp32", "--backend", "cpu", "--warmup", "1", "--iters", "12", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(p_cli_b.stdout, parse_constant=_reject_nonfinite)["parity_passed"] is True


# ---------------------------------------------------------------------------
# 5. Astra 6.3 R2 Adversarial Counterexample Regression Lock-In Suite
# ---------------------------------------------------------------------------

def test_r2_adversarial_counterexamples_all_four_pillars(tmp_path: Path) -> None:
    from typing import NamedTuple
    from proofline.bench import (
        _compare_output_trees,
        _gpu_devices_match,
        benchmark_pair,
        validate_bench_report,
    )
    from proofline.hw_evidence import (
        inspect_inductor_cache,
        parse_ncu_csv,
        parse_sass_dump,
        reconcile_hardware_evidence,
    )
    from proofline.mcp_server import handle_mcp_message
    from proofline.non_gemm_solvers import (
        _build_routing_counts,
        _causal_qblock_kv_counts,
        solve_attention_schedule,
        solve_fused_reduction_schedule,
        solve_moe_grouped_gemm_schedule,
    )
    from proofline.optimizer import format_optimization_plan, optimize_module
    from proofline.reporting import render_optimize_html_report

    # --- 5A. Non-GEMM Solvers R2 Counterexamples ---
    # Explicit routing conservation & per-expert cap
    for bad_rc in ([101, 0], [1, 0], [100, 100]):
        with pytest.raises(ValueError):
            _build_routing_counts(2, 100, 1, bad_rc, 1.0)
    # Capped Zipf exact conservation & extreme skew & continuity as skew -> 1+
    c_z1, _ = _build_routing_counts(2, 300, 1, None, 2.0)
    assert c_z1 == [200, 100] and sum(c_z1) == 300
    c_z2, _ = _build_routing_counts(4, 100, 2, None, 2.0)
    assert sum(c_z2) == 200 and max(c_z2) <= 100
    c_z_inf, _ = _build_routing_counts(4, 100, 2, None, 1e100)
    assert c_z_inf == [100, 100, 0, 0]
    c_z_cont, _ = _build_routing_counts(4, 100, 1, None, 1.000001)
    assert c_z_cont == [25, 25, 25, 25]

    # GQA packing: 16 Q heads / 1 KV head, Q=1, KV=16, Br=16, Bc=16 -> tile_quant_mult == 1.0 (NOT 16.0!)
    att_pack = solve_attention_schedule(
        batch=1, num_q_heads=16, num_kv_heads=1, q_len=1, kv_len=16, head_dim=64, causal=False, device="rtx5090_measured", top_k=10
    )
    hit_16 = [c for c in att_pack["top_candidates"] if c["Br"] == 16 and c["Bc"] == 16 and c["split_kv"] == 1]
    assert hit_16 and hit_16[0]["tile_quant_mult"] == pytest.approx(1.0, rel=1e-6)

    # Split-KV non-divisible: 5 KV tiles / 4 splits -> longest shard == 2 (critical path >= 2 tiles!)
    q_sp = _causal_qblock_kv_counts(1, 80, 16, 16, False, split_kv=4)
    assert q_sp["max_shard_tiles"] == 2 and q_sp["internal_rescale_rows"] == 1

    # Exact O(log) causal floor_sum at q_blocks=8193 (square AND rectangular!)
    q_sq = _causal_qblock_kv_counts(8193 * 32, 8193 * 32, 32, 32, True, split_kv=1)
    assert q_sq["total_tiles"] == 8193 * 8194 // 2
    q_rect = _causal_qblock_kv_counts(8193 * 32, 33, 32, 32, True, split_kv=1)
    assert q_rect["total_tiles"] == 3 and q_rect["active_q_blocks"] == 2

    # Softmax two-pass SFU == 2 * H per row!
    red_sm = solve_fused_reduction_schedule(num_rows=4, hidden_dim=8192, op_kind="softmax", device="rtx5090_measured")
    assert red_sm["work_summary"]["W_sfu_2pass_MOPS"] == pytest.approx(2.0 * red_sm["work_summary"]["W_sfu_1pass_MOPS"], rel=1e-6)

    # --- 5B. Bench R2 Counterexamples ---
    # Forged dict with passed=True and status="FAILED" MUST be rejected!
    forged = {
        "ok": True,
        "schema_version": "proofline.bench.v2",
        "environment": {},
        "baseline_us": {"n": 1, "median_us": 100},
        "candidate_us": {"n": 1, "median_us": 1},
        "paired_comparison": {"timing_valid": True},
        "parity": {"checked": True, "passed": True, "status": "FAILED"},
    }
    v_ok, v_tier, _ = validate_bench_report(forged, expected_device="RTX 5090", expected_dtype="bf16")
    assert v_ok is False and v_tier == "UNMEASURED"

    # GPU model matcher rejects RTX 5090 vs 4090, A100 vs H100, Laptop vs Desktop, empty!
    assert _gpu_devices_match("RTX5090-measured", "NVIDIA GeForce RTX 5090") is True
    assert _gpu_devices_match("NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 4090") is False
    assert _gpu_devices_match("NVIDIA A100", "NVIDIA H100") is False
    assert _gpu_devices_match("RTX 4090", "RTX 4090 Laptop GPU") is False
    assert _gpu_devices_match("RTX 5090", "") is False

    # Complex weights preserve imaginary part (1+2j != 1+9j MUST FAIL parity!)
    class _ComplexMod(nn.Module):
        def __init__(self, val: complex) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor(val, dtype=torch.complex64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w

    r_cx = benchmark_pair(_ComplexMod(1 + 2j), _ComplexMod(1 + 9j), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_cx["parity_passed"] is False

    # Post-warmup parity catches call-#1-only cheat!
    class _CallOneCheat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return x * 2.0 if self.calls == 1 else torch.zeros_like(x)

    r_cheat = benchmark_pair(lambda x: x * 2.0, _CallOneCheat(), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=2, iters=2)
    assert r_cheat["parity_passed"] is False and r_cheat["verdict"] == "PARITY_FAILED"

    # Overlapping input views preserved & NamedTuple vs tuple distinguished & int vs float53 exactness!
    base_v = torch.arange(8.0)
    a_v, b_v = base_v[:6], base_v[2:]
    r_alias = benchmark_pair(lambda a, b: (a.add_(1.0), b)[1], lambda a, b: b, (a_v, b_v), dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_alias["parity_passed"] is False

    class _ResNT(NamedTuple):
        logits: torch.Tensor
        cache: torch.Tensor

    r_nt = benchmark_pair(lambda x: _ResNT(x, x + 1), lambda x: (x, x + 1), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_nt["parity_passed"] is False

    cmp_53 = _compare_output_trees(9007199254740993, 9007199254740992.0, rtol=0.0, atol=0.0, require_dtype_match=False)
    assert cmp_53["passed"] is False
    cmp_meta = _compare_output_trees({"status": "ok"}, {"status": "ok"}, rtol=0.0, atol=0.0, require_dtype_match=True)
    assert cmp_meta["passed"] is False

    # --- 5C. Hardware Evidence R2 Counterexamples ---
    # 3 unrelated singletons (plan=gemm_A, ncu=reduction_B, sass=attention_C) -> 0 CONFIRMED/REFUTED!
    rec_unrel = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "gemm_A", "best_schedule": {"occupancy_pct": 75.0, "est_regs_per_thread": 64}}]},
        ncu_csv="ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,reduction_B,Theoretical Occupancy,%,75\n",
        sass_dump="Function : attention_C\n/*0000*/ LDG.E.128 R4, [R2] ;\n/*0010*/ EXIT ;\n",
    )
    assert rec_unrel["summary"]["confirmed"] == 0 and rec_unrel["summary"]["refuted"] == 0
    assert rec_unrel["identity_binding"]["plan_to_ncu_bound"] is False

    # Empty best_schedule={} -> 0 CONFIRMED/REFUTED!
    rec_empty_pred = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "foo", "best_schedule": {}}]},
        ncu_csv="ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,foo,Global Load Efficiency,%,95\n",
        sass_dump="Function : foo\n/*0000*/ LDG.E.128 R4, [R2] ;\n/*0010*/ EXIT ;\n",
        target_kernel_name="foo",
    )
    assert rec_empty_pred["summary"]["confirmed"] == 0 and rec_empty_pred["summary"]["refuted"] == 0

    # TMA store-only UTMASTG MUST NOT confirm global load vectorization!
    rec_tma_st = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "foo", "best_schedule": {"vector_load_bytes": 16}}]},
        sass_dump="Function : foo\n/*0000*/ UTMASTG.2D [UR4], [UR8] ;\n/*0010*/ EXIT ;\n",
        target_kernel_name="foo",
    )
    v_chk = next(c for c in rec_tma_st["reconciliation_checks"] if c["check"] == "sass_gmem_vectorization")
    assert v_chk["status"] == "UNVERIFIED"

    # Plain English prose & empty Function header quarantine in SASS parser
    assert parse_sass_dump("CALL THIS FUNCTION;\nWAIT FOR RESULTS;\nEXIT NOW;")["status"] == "parse_error"
    empty_hdr = parse_sass_dump("Function :   \n/*0000*/ EXIT ;\n")
    assert empty_hdr["status"] == "parse_error" and empty_hdr["quarantined_unnamed_statements"] == 1
    # LDG.E.128 RZ, [R20.64] MUST NOT expand destination to R23!
    s_rz = parse_sass_dump("Function : k_rz\n/*0000*/ LDG.E.128 RZ, [R20.64] ;\n/*0010*/ EXIT ;\n")
    assert s_rz["kernels"][0]["min_registers_from_operands"] == 22  # R20..R21 only (64-bit addr), NOT 24!

    # Strict NCU units reject `%` on Duration and bit-valued `Mb` on SMEM
    bad_units_ncu = parse_ncu_csv(
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "0,k,Duration,us,50%\n"
        "0,k,Shared Memory Per Block,Mb,16\n"
    )
    assert bad_units_ncu["status"] == "parse_error"

    # Variant-bound spill isolation: bar spilling MUST NOT refute foo!
    c_iso = tmp_path / "cache_iso"
    (c_iso / "d1").mkdir(parents=True)
    (c_iso / "d2").mkdir(parents=True)
    (c_iso / "d1" / "foo.json").write_text(json.dumps({"name": "foo", "num_warps": 4, "n_regs": 64, "n_spills": 0}), encoding="utf-8")
    (c_iso / "d2" / "bar.json").write_text(json.dumps({"name": "bar", "num_warps": 4, "n_regs": 128, "n_spills": 8}), encoding="utf-8")
    # Invalid Triton JSON with null target & bool hash ignored cleanly
    (c_iso / "junk.json").write_text(json.dumps({"name": "junk", "target": None, "n_spills": 0}), encoding="utf-8")
    c_iso_rep = inspect_inductor_cache(c_iso)
    assert all(k["kernel_name"] != "junk" for k in c_iso_rep["kernels"])
    rec_foo = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "foo", "best_schedule": {"est_regs_per_thread": 64, "predicted_zero_spills": True}}]},
        inductor_cache=c_iso_rep,
        target_kernel_name="foo",
    )
    sp_chk = next(c for c in rec_foo["reconciliation_checks"] if c["check"] == "register_spills")
    assert sp_chk["status"] == "CONFIRMED"

    # --- 5D. Integration / HTML / MCP R2 Counterexamples ---
    # Rejected benchmark MUST NOT display speedup or MEASURED in CLI or HTML!
    p_rej = optimize_module(nn.Linear(32, 32), (4, 32), gpu="rtx5090_measured", dtype="bf16", depth="kernel", bench_report=forged)
    assert p_rej["external_evidence"]["paired_benchmark_validation"]["valid"] is False
    cli_txt = format_optimization_plan(p_rej)
    assert "REJECTED" in cli_txt and "speedup=" not in cli_txt.split("Paired Bench:")[-1]
    html_txt = render_optimize_html_report(p_rej)
    assert "REJECTED" in html_txt and "withheld" in html_txt

    # Backward report top KPI matches P0 phase baseline, and tiny budget excludes unchecked plans!
    p_bwd = optimize_module(
        nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)),
        (16, 64),
        gpu="rtx5090_measured",
        dtype="bf16",
        depth="kernel",
        include_backward=True,
        memory_budget_mb=0.0001,
    )
    p0_entry = p_bwd["counterfactual_plans"][0]
    assert p_bwd["bounds_summary_us"]["T_baseline_phase_us"] == pytest.approx(p0_entry["est_latency_us"], rel=1e-5)
    assert p_bwd["budget_feasible_pareto_frontier"] == []
    assert p_bwd["pareto_frontier"] == []

    # Default MCP MoE schedule works cleanly (no UnboundLocalError on `math`)!
    r_moe = handle_mcp_message({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "proofline_schedule", "arguments": {"family": "moe"}}})
    assert "error" not in r_moe and not r_moe["result"].get("isError")
    moe_p = json.loads(r_moe["result"]["content"][0]["text"], parse_constant=_reject_nonfinite)
    assert moe_p["op_family"] == "moe_grouped_gemm" and moe_p["best_schedule"] is not None

    # MCP bench preserves CPU RNG state byte-for-byte!
    rng_before = torch.default_generator.get_state().clone()
    mlp_tgt = str(ROOT / "examples" / "quickstart_models.py") + ":mlp_block"
    r_bmcp = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "proofline_bench", "arguments": {"baseline": mlp_tgt, "candidate": mlp_tgt, "input_spec": "1,8,512", "dtype": "fp32", "backend": "cpu", "warmup": 0, "iters": 2}}}
    )
    assert "error" not in r_bmcp and not r_bmcp["result"].get("isError")
    assert torch.equal(rng_before, torch.default_generator.get_state())


# ---------------------------------------------------------------------------
# 6. Astra 6.3 R3 Adversarial Counterexample Regression Lock-In Suite (Gates A-E)
# ---------------------------------------------------------------------------

def test_r3_adversarial_counterexamples_all_five_areas(tmp_path: Path) -> None:
    from collections import OrderedDict
    import numpy as np
    from proofline.bench import (
        _compare_output_trees,
        _gpu_devices_match,
        benchmark_pair,
        build_workload_identity,
        validate_bench_report,
    )
    from proofline.hw_evidence import (
        inspect_inductor_cache,
        parse_ncu_csv,
        parse_sass_dump,
        reconcile_hardware_evidence,
    )
    from proofline.mcp_server import handle_mcp_message
    from proofline.non_gemm_solvers import (
        solve_attention_schedule,
        solve_fused_reduction_schedule,
        solve_moe_grouped_gemm_schedule,
    )
    from proofline.optimizer import optimize_module
    from proofline.ptx_perf import inspect_inductor_kernels, parse_ptxas_log
    from proofline.reporting import diff_reports, _extract_roofline_points

    # === 6A. Non-GEMM Solvers R3 ===
    # Tight register cap falls back to narrower vector widths instead of returning 0 candidates
    red_tight = solve_fused_reduction_schedule(
        num_rows=32, hidden_dim=2048, op_kind="rmsnorm", dtype="fp32", device="rtx5090_measured", max_regs_per_thread=32
    )
    assert red_tight["best_schedule"] is not None
    # SwiGLU requires paired up/gate layout whenever bn < 2*F
    moe_rep = solve_moe_grouped_gemm_schedule(
        num_experts=8, total_tokens=128, top_k_experts=2, hidden_dim=2048, ffn_dim=1024, gated_mlp=True, device="rtx5090_measured"
    )
    assert moe_rep["best_schedule"] is not None
    for cand in moe_rep["top_candidates"]:
        assert cand["requires_paired_up_gate_layout"] is (cand["BLOCK_N"] < 2048)
    # Causal zigzag exact periodicity at large seq + tail clamping
    att_tail = solve_attention_schedule(
        batch=1, num_q_heads=8, num_kv_heads=8, q_len=100, kv_len=100, head_dim=64, causal=True, device="rtx5090_measured"
    )
    assert att_tail["best_schedule"] is not None and "issued_tile_lanes" in att_tail["problem"]["sfu_execution_policy"]

    # === 6B. CLI & MCP R3 ===
    tools_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 101, "method": "tools/list"})
    tools = {t["name"]: t for t in tools_resp["result"]["tools"]}
    assert tools["proofline_schedule"]["inputSchema"].get("type") == "object"
    # Single-GPU check rejects 2xh100
    r_2gpu = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 102, "method": "tools/call", "params": {"name": "proofline_check", "arguments": {"target": "llama3-8b", "gpu": "2xh100"}}}
    )
    assert "error" in r_2gpu or r_2gpu["result"].get("isError") is True
    # Legacy MCP check rejects string bool
    r_badb = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 103, "method": "tools/call", "params": {"name": "proofline_check", "arguments": {"target": "llama3-8b", "formal_z3": "false"}}}
    )
    assert "error" in r_badb or r_badb["result"].get("isError") is True
    # CLI plan --mode grpo --lora-rank 16 preserves lora_rank=16 while default GRPO uses 0
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]
    p_grpo_def = subprocess.run(py + ["plan", "llama3-8b", "--mode", "grpo", "--json"], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    p_grpo_16 = subprocess.run(py + ["plan", "llama3-8b", "--mode", "grpo", "--lora-rank", "16", "--json"], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    assert json.loads(p_grpo_def.stdout)["lora_rank"] == 0
    assert json.loads(p_grpo_16.stdout)["lora_rank"] == 16

    # === 6C. Optimizer & Reporting R3 ===
    # diff_reports: zero baseline -> UNEVALUABLE_ZERO_BASELINE + gate_passed=False
    d_zero = diff_reports({"T_stage_fwd_us": 0.0}, {"T_stage_fwd_us": 5.0}, primary_metric="T_stage_fwd_us", max_regression_pct=5.0)
    assert d_zero["gate_status"] == "UNEVALUABLE_ZERO_BASELINE" and d_zero["gate_passed"] is False
    # diff_reports: missing explicit primary_metric -> NEVER silently substitutes another metric!
    d_miss = diff_reports({"T_stage_fwd_us": 10.0}, {"T_stage_fwd_us": 10.0}, primary_metric="nonexistent_metric", max_regression_pct=5.0)
    assert d_miss["gate_status"] == "UNEVALUABLE_MISSING_PRIMARY_METRIC" and d_miss["gate_passed"] is False
    # diff_reports: unrounded regression gate (5.004% > 5.0% MUST FAIL!)
    d_unr = diff_reports({"T_stage_fwd_us": 1000.0}, {"T_stage_fwd_us": 1050.04}, primary_metric="T_stage_fwd_us", max_regression_pct=5.0)
    assert d_unr["gate_passed"] is False and d_unr["gate_status"] == "FAIL_REGRESSION_EXCEEDED"
    # _extract_roofline_points never fabricates t_us=1.0
    pts_zero = _extract_roofline_points({"stages": [{"name": "op0", "W": 1e9, "Q": 1e6, "T_us": 0.0}]})
    assert len(pts_zero) == 1 and pts_zero[0]["tflops"] is None and pts_zero[0]["time_us"] is None
    # 1x1 strided conv MUST be skipped from dense GEMM schedules
    strided_1x1 = nn.Conv2d(16, 16, kernel_size=1, stride=2, padding=0)
    p_s1 = optimize_module(strided_1x1, (1, 16, 16, 16), gpu="rtx5090_measured", dtype="bf16", depth="kernel")
    assert len(p_s1["kernel_schedules"]) == 0 and len(p_s1["gemm_schedule_coverage"]["skipped_non_gemm_convs"]) == 1

    # === 6D. Bench R3 ===
    # Timing-loop output parity catches post-warmup iter-K divergence!
    class _LateCheat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return x * 2.0 if self.calls <= 4 else torch.zeros_like(x)

    r_late = benchmark_pair(lambda x: x * 2.0, _LateCheat(), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=1, iters=6)
    assert r_late["parity_passed"] is False and r_late["verdict"] == "PARITY_FAILED"

    # Odd iters >= 12 -> UNBALANCED_ODD_ITERS (CI withheld); iters=6 -> INSUFFICIENT_SAMPLES (CI withheld)
    m_lin = nn.Linear(8, 8)
    r_odd = benchmark_pair(m_lin, m_lin, (2, 8), dtype="fp32", backend="cpu", warmup=0, iters=13)
    assert r_odd["verdict"] == "UNBALANCED_ODD_ITERS" and r_odd["paired_comparison"]["speedup_ci95_x"] is None
    r_small = benchmark_pair(m_lin, m_lin, (2, 8), dtype="fp32", backend="cpu", warmup=0, iters=6)
    assert r_small["verdict"] == "INSUFFICIENT_SAMPLES" and r_small["paired_comparison"]["speedup_ci95_x"] is None

    # Layout fingerprint distinguishes contiguous x vs transposed x.T
    m_id = nn.Identity()
    x_c = torch.randn(4, 4)
    wid_c = build_workload_identity(m_id, (x_c,), dtype="fp32", eval_mode=True)
    wid_t = build_workload_identity(m_id, (x_c.T,), dtype="fp32", eval_mode=True)
    assert wid_c["input_layout_digest"] != wid_t["input_layout_digest"]

    # GPU matcher distinguishes PCIe vs SXM4 and rejects model-less "80GB"
    assert _gpu_devices_match("A100 80GB PCIe", "A100 80GB SXM4") is False
    assert _gpu_devices_match("A100 80GB", "80GB") is False

    # OrderedDict key order & NumPy scalar/array comparison
    od1 = OrderedDict([("a", torch.ones(2)), ("b", torch.zeros(2))])
    od2 = OrderedDict([("b", torch.zeros(2)), ("a", torch.ones(2))])
    assert _compare_output_trees(od1, od2, rtol=0.0, atol=0.0, require_dtype_match=True)["passed"] is False
    assert _compare_output_trees(np.array([1.0, 2.0]), np.array([1.0, 2.0]), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True

    # Forged parity record missing leaves rejected by validator
    forged_p = {
        "ok": True,
        "schema_version": "proofline.bench.v2",
        "environment": {"backend": "cpu", "device_name": "cpu", "dtype": "fp32", "eval_mode": True, "phase_scope": "fwd"},
        "workload_identity": wid_c,
        "baseline_us": {"n": 12, "median_us": 100.0},
        "candidate_us": {"n": 12, "median_us": 50.0},
        "paired_comparison": {"timing_valid": True, "n": 12, "n_balanced_blocks": 6, "speedup_median_x": 2.0, "regression_pct": -50.0},
        "parity": {"checked": True, "passed": True, "status": "PASSED", "same_dtype": {"passed": True}},
        "speedup_valid": True,
        "verdict": "FASTER",
    }
    v_fp, _, _ = validate_bench_report(forged_p, expected_device="cpu", expected_dtype="fp32")
    assert v_fp is False

    # === 6E. Hardware Evidence & ptx_perf R3 (Gates A-E) ===
    # Gate A1: Duplicate NCU rows 74.99 vs 75.01 invalidate slot in BOTH orders!
    plan_coal = {"kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_gmem_coalesced": True}}]}
    dup_a = (
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "0,k0,Global Load Efficiency,%,74.99\n"
        "0,k0,Global Load Efficiency,%,75.01\n"
    )
    dup_b = (
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "0,k0,Global Load Efficiency,%,75.01\n"
        "0,k0,Global Load Efficiency,%,74.99\n"
    )
    r_da = reconcile_hardware_evidence(plan_coal, ncu_csv=dup_a, target_kernel_name="k0")
    r_db = reconcile_hardware_evidence(plan_coal, ncu_csv=dup_b, target_kernel_name="k0")
    ca_da = next(c for c in r_da["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")
    ca_db = next(c for c in r_db["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")
    assert ca_da["status"] == "UNVERIFIED" and ca_db["status"] == "UNVERIFIED"

    # Gate A2: Multi-launch 74.999 vs 75.001 is permutation-invariant UNVERIFIED!
    ml_ab = (
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "0,k0,Global Load Efficiency,%,74.999\n"
        "1,k0,Global Load Efficiency,%,75.001\n"
    )
    ml_ba = (
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "1,k0,Global Load Efficiency,%,75.001\n"
        "0,k0,Global Load Efficiency,%,74.999\n"
    )
    rm_ab = reconcile_hardware_evidence(plan_coal, ncu_csv=ml_ab, target_kernel_name="k0")
    rm_ba = reconcile_hardware_evidence(plan_coal, ncu_csv=ml_ba, target_kernel_name="k0")
    cm_ab = next(c for c in rm_ab["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")
    cm_ba = next(c for c in rm_ba["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")
    assert cm_ab["status"] == "UNVERIFIED" and cm_ba["status"] == "UNVERIFIED"
    assert cm_ab.get("multi_launch_disagreement") is True

    # Gate B: Prediction independence (no fabricated spill / coalescing / kernel-wide swizzle / target / DRAM)
    rec_ind = reconcile_hardware_evidence(
        {
            "kernel_schedules": [
                {
                    "target": "k0",
                    "best_schedule": {
                        "est_regs_per_thread": 64,
                        "predicted_zero_spills": False,
                        "vector_load_bytes": 16,
                        "smem_bank_audit": {"xor_swizzle_conflict_free": True},
                        "binding": "memory",
                    },
                }
            ]
        },
        ncu_csv=(
            "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            "0,k0,Global Load Efficiency,%,50\n"
            "0,k0,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,conflict,10\n"
            "0,k0,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,conflict,0\n"
            "0,k0,Compute (SM) Throughput,%,20\n"
            "0,k0,DRAM Throughput,%,20\n"
            "0,k0,Memory Throughput,%,90\n"
        ),
        ptxas_log="ptxas info    : Compiling entry function 'k0' for 'sm_90'\nptxas info    : Used 64 registers, 0 bytes spill stores, 0 bytes spill loads\n",
        target_kernel_name="k0",
    )
    ind_chks = {c["check"]: c for c in rec_ind["reconciliation_checks"]}
    assert ind_chks["register_spills"]["status"] == "WARN"  # predicted_zero_spills=False NOT overridden!
    assert ind_chks["ncu_gmem_coalescing"]["status"] == "WARN"  # NOT REFUTED (no coalescing prediction!)
    assert ind_chks["smem_bank_conflicts"]["status"] == "WARN"  # tile-swizzle diagnostic scope ONLY!
    assert ind_chks["bottleneck_wall_and_stalls"]["status"] == "CONFIRMED"  # generic memory matches MemSubsys=90%!
    # Missing target NEVER fabricates "gemm"
    rec_notgt = reconcile_hardware_evidence(
        {"kernel_schedules": [{"best_schedule": {"occupancy_pct": 75.0}}]},
        ncu_csv="ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,gemm,Theoretical Occupancy,%,75\n",
    )
    assert rec_notgt["summary"]["confirmed"] == 0

    # Gate C: Physical evidence sufficiency
    # Zero NCU SMEM requests + static SASS LDS -> OBSERVATION_ONLY (NOT CONFIRMED!)
    rec_zsmem = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "k0", "best_schedule": {"smem_bank_conflict_free": True}}]},
        ncu_csv=(
            "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            "0,k0,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,conflict,0\n"
            "0,k0,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,conflict,0\n"
            "0,k0,l1tex__t_requests_pipe_lsu_mem_shared_op_ld.sum,request,0\n"
            "0,k0,l1tex__t_requests_pipe_lsu_mem_shared_op_st.sum,request,0\n"
        ),
        sass_dump="Function : k0\n/*0000*/ @P0 LDS R2, [R4] ;\n/*0010*/ EXIT ;\n",
        target_kernel_name="k0",
    )
    assert next(c for c in rec_zsmem["reconciliation_checks"] if c["check"] == "smem_bank_conflicts")["status"] == "OBSERVATION_ONLY"

    # 4-byte LDGSTS.E MUST REFUTE 128-bit vector-width prediction; 1 known + 9 unknown LDGs -> UNVERIFIED
    plan_v128 = {"kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_gmem_vector_128_plus": True}}]}
    rec_4b_async = reconcile_hardware_evidence(
        plan_v128,
        sass_dump="Function : k0\n/*0000*/ LDGSTS.E [R4], [R8.64] ;\n/*0010*/ EXIT ;\n",
        target_kernel_name="k0",
    )
    assert next(c for c in rec_4b_async["reconciliation_checks"] if c["check"] == "sass_gmem_vectorization")["status"] == "REFUTED"
    rec_unk_ldg = reconcile_hardware_evidence(
        plan_v128,
        sass_dump="Function : k0\n/*0000*/ LDG.E.128 R4, [R8.64] ;\n" + "/*0010*/ LDG.E.WEIRDMOD R4, [R8.64] ;\n" * 9 + "/*0100*/ EXIT ;\n",
        target_kernel_name="k0",
    )
    assert next(c for c in rec_unk_ldg["reconciliation_checks"] if c["check"] == "sass_gmem_vectorization")["status"] == "UNVERIFIED"

    # Injected inferred_wall_heuristic with 0 numeric counters -> UNVERIFIED; launch binding never REFUTED by SM throughput
    rec_inj = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "k0", "best_schedule": {"binding": "compute"}}]},
        ncu_csv={"status": "ok", "evidence": "MEASURED", "kernels": [{"kernel_name": "k0", "inferred_wall_heuristic": "compute"}]},
        target_kernel_name="k0",
    )
    assert next(c for c in rec_inj["reconciliation_checks"] if c["check"] == "bottleneck_wall_and_stalls")["status"] == "UNVERIFIED"
    rec_lch = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "k0", "best_schedule": {"binding": "launch"}}]},
        ncu_csv="ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k0,Compute (SM) Throughput,%,90\n0,k0,DRAM Throughput,%,10\n",
        target_kernel_name="k0",
    )
    assert next(c for c in rec_lch["reconciliation_checks"] if c["check"] == "bottleneck_wall_and_stalls")["status"] == "UNVERIFIED"

    # Gate D: Cache variant isolation (A.json vs B.json + B.ptxas.log), same-dir .py isolation, uninspected cubin
    c_d = tmp_path / "gate_d"
    c_d.mkdir()
    (c_d / "A.json").write_text(json.dumps({"name": "foo", "hash": "hashAAAA", "target": {"backend": "cuda", "arch": 90}, "num_warps": 4, "n_regs": 64, "n_spills": 0}), encoding="utf-8")
    (c_d / "B.json").write_text(json.dumps({"name": "foo", "hash": "hashBBBB", "target": {"backend": "cuda", "arch": 90}, "num_warps": 8, "n_regs": 128, "n_spills": 4}), encoding="utf-8")
    (c_d / "B.ptxas.log").write_text("ptxas info    : Compiling entry function 'foo' for 'sm_90'\nptxas info    : Used 128 registers, 16 bytes spill stores, 16 bytes spill loads\n", encoding="utf-8")
    (c_d / "a.py").write_text("# Source: model_A.py\n@triton.jit\ndef triton_foo():\n    pass\n", encoding="utf-8")
    (c_d / "b.py").write_text("# Source: model_B.py\n@triton.jit\ndef triton_foo():\n    pass\n", encoding="utf-8")
    (c_d / "extra.cubin").write_bytes(b"\x7fELF")
    cd_rep = inspect_inductor_cache(c_d, disassemble_cubin=False)
    v_a = next(k for k in cd_rep["kernels"] if k.get("compilation_hash") == "hashAAAA")
    v_b = next(k for k in cd_rep["kernels"] if k.get("compilation_hash") == "hashBBBB")
    assert v_a["ptxas_entry"] is None and v_b["ptxas_entry"] is not None
    py_vs = [k for k in cd_rep["kernels"] if k.get("inductor_ast") is not None]
    assert len(py_vs) == 2
    assert all(len(k["pytorch_source_lines"]) == 1 for k in py_vs)
    assert cd_rep["scan_telemetry"]["uninspected_cubin_count"] == 1
    assert cd_rep["scan_telemetry"]["spill_evidence_complete"] is False

    # Gate E: Malformed pre-parsed dicts NEVER crash and rejected dicts report UNPARSED/parse_error
    for bad_kw in (
        {"sass_dump": {"status": "ok", "evidence": "COMPILED", "kernels": [{"kernel_name": "k", "counts": {"ldg_total": None}}]}},
        {"sass_dump": {"status": "ok", "evidence": "COMPILED", "kernels": [{"kernel_name": "k", "counts": [1]}]}},
        {"sass_dump": {"status": "ok", "evidence": "COMPILED", "kernels": [{"kernel_name": "k", "has_async_global_loads": "False", "counts": {"ldg_total": 0}}]}},
        {"inductor_cache": {"status": "ok", "evidence": "COMPILED", "kernels": [{"kernel_name": "k", "spill_evidence_status": "CONFIRMED_ZERO_SPILL", "triton_n_spills": 12}]}},
        {"ptxas_log": {"status": None, "evidence": "COMPILED", "kernels": [{"kernel": "k", "spill_store_bytes": 0, "spill_load_bytes": 0}]}},
        {"ptxas_log": {"status": "ok", "evidence": "COMPILED", "kernels": 1, "warnings": 1}},
        {"ncu_csv": {"status": "ok", "evidence": "MEASURED", "kernels": None}},
    ):
        r_bad = reconcile_hardware_evidence(None, **bad_kw)  # type: ignore[arg-type]
        assert r_bad["status"] == "parse_error" and r_bad["summary"]["confirmed"] == 0

    # SASS empty header does NOT attribute subsequent LDG to preceding kernel; LDSM.16.M88.4 reg span & syntax rejection
    s_empty_sep = parse_sass_dump("Function : foo\n/*0000*/ EXIT ;\nFunction :\n/*0010*/ LDG.E.128 R4, [R8.64] ;\n")
    assert len(s_empty_sep["kernels"]) == 1 and s_empty_sep["kernels"][0]["counts"]["ldg_total"] == 0
    assert parse_sass_dump("Function : foo\nLDG.E.128 [;\n")["status"] == "parse_error"
    assert parse_sass_dump("Function : foo\n/*0000*/ LDG.E.128;\n")["status"] == "parse_error"
    s_ldsm = parse_sass_dump("Function : foo\n/*0000*/ LDSM.16.M88.4 R4, [R10] ;\n/*0010*/ EXIT ;\n")
    assert s_ldsm["kernels"][0]["min_registers_from_operands"] >= 11  # R10 + R4..R7
    s_ldsm2 = parse_sass_dump("Function : foo\n/*0000*/ LDSM.16.M88.4 R12, [R2] ;\n/*0010*/ EXIT ;\n")
    assert s_ldsm2["kernels"][0]["min_registers_from_operands"] == 16  # R12..R15

    # NCU strict unit checks & case-sensitive symbol / launch_id vs launch_seq isolation
    assert parse_ncu_csv("ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k,Theoretical Occupancy,byte,75%\n")["status"] == "parse_error"
    assert parse_ncu_csv("ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k,Duration,Ms,10\n")["status"] == "parse_error"
    ncu_ids = parse_ncu_csv("ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n100,foo,Theoretical Occupancy,%,75\n")
    r_wrong_id = reconcile_hardware_evidence(None, ncu_csv=ncu_ids, target_kernel_name="foo", launch_id=0)
    assert r_wrong_id["identity_binding"]["matched_ncu_kernel"] is None  # ID 0 != launch_seq 0!
    r_right_seq = reconcile_hardware_evidence(None, ncu_csv=ncu_ids, target_kernel_name="foo", launch_seq=0)
    assert r_right_seq["identity_binding"]["matched_ncu_kernel"] == "foo"

    # ptx_perf AST inspection: ignores comments/docstrings, validates decorator, preserves autotune configs & embedded errors
    ind_ast = inspect_inductor_kernels(
        "def triton_not_a_kernel():\n    return 1\n\n"
        "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, num_warps=4, num_stages=2), triton.Config({'BLOCK_M': 128}, num_warps=8, num_stages=4)], key=['M'])\n"
        "@triton.jit\n"
        "def my_custom_kernel(x):\n"
        "    # tl.atomic_add(x, 1)\n"
        "    '''tl.dot(a, b)'''\n"
        "    v = tl.load (x)\n"
        "    tl.store(x, v)\n\n"
        "bad = async_compile.triton('bad', 'def triton_bad(:')\n"
    )
    assert [k["kernel"] for k in ind_ast["kernels"]] == ["my_custom_kernel"]
    mk = ind_ast["kernels"][0]
    assert mk["tl_loads"] == 1 and mk["tl_stores"] == 1 and mk["tl_atomics"] == 0 and mk["kind"] == "pointwise"
    assert mk["source_num_warps"] is None and mk["source_num_warps_candidates"] == [4, 8] and mk["config_ambiguous"] is True
    assert len(ind_ast["embedded_parse_errors"]) == 1 and ind_ast["parse_complete"] is False
    # Verify canonical parse_ptxas_log works end-to-end inside reconcile_hardware_evidence
    p_log_rep = parse_ptxas_log("ptxas info    : Compiling entry function 'k0' for 'sm_120'\nptxas info    : Used 64 registers, 0 bytes spill stores, 0 bytes spill loads\n")
    r_ptxas_e2e = reconcile_hardware_evidence(
        {"arch": "sm_120", "kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_zero_spills": True}}]},
        ptxas_log=p_log_rep,
        target_kernel_name="k0",
    )
    assert next(c for c in r_ptxas_e2e["reconciliation_checks"] if c["check"] == "register_spills")["status"] == "CONFIRMED"


# ---------------------------------------------------------------------------
# 7. Astra 6.3 R4 Adversarial Counterexample Regression Lock-In Suite
# ---------------------------------------------------------------------------

def test_r4_non_gemm_and_cli_mcp_regression(tmp_path: Path) -> None:
    from proofline.mcp_server import handle_mcp_message
    from proofline.non_gemm_solvers import solve_attention_schedule

    # Non-GEMM R4-1: causal q_len > kv_len unified active_q_rows & t_eff_s >= t_lb_s
    att_qgt = solve_attention_schedule(
        batch=1, num_q_heads=8, num_kv_heads=8, q_len=128, kv_len=16, head_dim=64, causal=True, device="rtx5090_measured"
    )
    assert att_qgt["best_schedule"] is not None
    assert att_qgt["best_schedule"]["est_effective_us"] >= att_qgt["work_summary"]["model_lower_bound_us"] - 1e-6

    # Non-GEMM R4-2: split-KV merge critical path floor honored for large split_kv
    att_skv = solve_attention_schedule(
        batch=1, num_q_heads=1, num_kv_heads=1, q_len=1, kv_len=32768, head_dim=128, causal=False, device="rtx5090_measured"
    )
    assert att_skv["best_schedule"] is not None and att_skv["best_schedule"]["split_kv"] >= 1

    # CLI & MCP R4: single-GPU enforcement across single-GPU entries
    for tool_name, bad_args in (
        ("proofline_optimize", {"target": str(ROOT / "examples" / "quickstart_models.py") + ":mlp_block", "input_spec": "1,8,512", "gpu": "2xh100"}),
        ("proofline_schedule", {"family": "gemm", "M": 64, "N": 64, "K": 64, "gpu": "4xh200"}),
        ("proofline_plan", {"target": "llama3-8b", "mode": "lora", "gpu": "2xh100"}),
        ("proofline_plan", {"target": "llama3-8b", "mode": "train_saturate", "gpu": "2xh100"}),
        ("proofline_blueprint", {"target": str(ROOT / "examples" / "quickstart_models.py") + ":mlp_block", "input_spec": "1,8,512", "gpu": "2xh100"}),
        ("proofline_advise", {"target": "llama3-8b", "gpu": "2xh100"}),
        ("proofline_reconcile", {"gpu": "2xh100"}),
    ):
        resp = handle_mcp_message({"jsonrpc": "2.0", "id": 201, "method": "tools/call", "params": {"name": tool_name, "arguments": bad_args}})
        assert "error" in resp or resp["result"].get("isError") is True, f"{tool_name} must reject multi-GPU spec"

    # Multi-GPU `proofline_fit` preserves multi-GPU scope in quant sweep!
    r_fit_mg = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 202, "method": "tools/call", "params": {"name": "proofline_fit", "arguments": {"target": "llama3-70b", "gpu": "4xh100"}}}
    )
    assert "error" not in r_fit_mg and not r_fit_mg["result"].get("isError")
    fit_p = json.loads(r_fit_mg["result"]["content"][0]["text"], parse_constant=_reject_nonfinite)
    assert fit_p["quant_sweep_scope"] == "multi_gpu_cluster" and len(fit_p["quant_sweep"]) >= 4

    # MCP P2 fixes: proofline_plan rejects PyTorch target without input_spec; check rejects formal_z3 on LLM; lint_triton rejects duplicate stripped block_sizes
    r_plan_noi = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 203, "method": "tools/call", "params": {"name": "proofline_plan", "arguments": {"target": str(ROOT / "examples" / "quickstart_models.py") + ":mlp_block", "mode": "fuse"}}}
    )
    assert "error" in r_plan_noi or r_plan_noi["result"].get("isError") is True
    r_z3_llm = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 204, "method": "tools/call", "params": {"name": "proofline_check", "arguments": {"target": "llama3-8b", "formal_z3": True}}}
    )
    assert "error" in r_z3_llm or r_z3_llm["result"].get("isError") is True
    r_dup_bs = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 205, "method": "tools/call", "params": {"name": "proofline_lint_triton", "arguments": {"target": "x.py:k", "block_sizes": {"BLOCK_M": 64, " BLOCK_M ": 128}}}}
    )
    assert "error" in r_dup_bs or r_dup_bs["result"].get("isError") is True

    # CLI P2 fixes: --world-size 0 rejected, gap --target-kernel without artifacts rejected
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]
    assert subprocess.run(py + ["plan", "llama3-8b", "--mode", "parallel", "--world-size", "0"], cwd=str(ROOT), env=env, capture_output=True, text=True).returncode != 0
    assert subprocess.run(py + ["gap", "--target-kernel", "k0"], cwd=str(ROOT), env=env, capture_output=True, text=True).returncode != 0


def test_r4_bench_adversarial_regression() -> None:
    import copy
    from collections import OrderedDict
    import numpy as np
    from proofline.bench import (
        _compare_output_trees,
        _exact_two_sided_sign_test_p,
        _evaluate_bench_decision,
        _module_structure_fingerprint,
        benchmark_pair,
        validate_bench_report,
    )

    # P0-01: Late/sparse divergence in timing loop (25 of 30 bad) MUST be caught (100% coverage)
    class _SparseBad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            # Pass initial + post-warmup + first 5 timing calls, fail on iter 5..29
            return x * 2.0 if self.calls <= 7 else x * 2.0 + 10.0

    r_sb = benchmark_pair(lambda x: x * 2.0, _SparseBad(), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_sb["parity_passed"] is False and r_sb["verdict"] == "PARITY_FAILED"

    # P0-02: Single-field tampering on gate_passed / speedup_valid / verdict rejected by validate_bench_report!
    m_lin = nn.Linear(8, 8)
    valid_rep = benchmark_pair(m_lin, m_lin, (2, 8), dtype="fp32", backend="cpu", warmup=1, iters=12, max_regression_pct=5.0)
    ok_v, reason_v, _ = validate_bench_report(valid_rep, expected_device="cpu", expected_dtype="fp32")
    assert ok_v is True, f"Valid bench report rejected unexpectedly: {reason_v}"
    assert valid_rep["parity"]["timing_output_parity"]["coverage"] == "full"
    assert valid_rep["parity"]["timing_output_parity"]["n_iters_checked"] == 12

    tampered = copy.deepcopy(valid_rep)
    tampered["verdict"] = "FASTER" if valid_rep["verdict"] != "FASTER" else "SLOWER"
    ok_t, _, _ = validate_bench_report(tampered, expected_device="cpu", expected_dtype="fp32")
    assert ok_t is False

    tampered2 = copy.deepcopy(valid_rep)
    tampered2["gate_passed"] = not bool(tampered2["gate_passed"])
    ok_t2, _, _ = validate_bench_report(tampered2, expected_device="cpu", expected_dtype="fp32")
    assert ok_t2 is False

    # P0-04: Structure fingerprint distinguishes aliased/shared modules & registration order
    a, b = nn.Linear(4, 4), nn.Linear(4, 4)
    m_single = nn.Sequential(a)
    m_shared = nn.Sequential(b, b)
    assert _module_structure_fingerprint(m_single, "fp32") != _module_structure_fingerprint(m_shared, "fp32")
    m_ord1 = nn.Sequential(OrderedDict([("first", nn.Linear(4, 4)), ("second", nn.ReLU())]))
    m_ord2 = nn.Sequential(OrderedDict([("second", nn.ReLU()), ("first", nn.Linear(4, 4))]))
    assert _module_structure_fingerprint(m_ord1, "fp32") != _module_structure_fingerprint(m_ord2, "fp32")

    # P1-05: NumPy float32 downcast on FP64 target caught as precision_policy violation!
    r_np_down = benchmark_pair(
        lambda x: np.array([1.0, 2.0], dtype=np.float64),
        lambda x: np.array([1.0, 2.0], dtype=np.float32),
        (torch.ones(2, dtype=torch.float64),),
        dtype="fp64",
        backend="cpu",
        warmup=0,
        iters=4,
    )
    assert r_np_down["parity_passed"] is False and r_np_down["verdict"] == "PARITY_FAILED"

    # P1-07: Identity module on cloned inputs must NOT trigger false input mutation alert!
    r_id = benchmark_pair(nn.Identity(), nn.Identity(), (torch.randn(4, 4),), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_id["parity_passed"] is True
    assert r_id["parity"]["baseline_mutates_input"] is False and r_id["parity"]["candidate_mutates_input"] is False

    # P1-08: Asymmetric input mutation fails input_side_effect_parity!
    def _mut_cand(x: torch.Tensor) -> torch.Tensor:
        x.add_(1.0)
        return x.clone()

    def _pure_base(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    r_mut = benchmark_pair(_pure_base, _mut_cand, (torch.ones(4),), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_mut["parity_passed"] is False and r_mut["verdict"] == "PARITY_FAILED"

    # P1-09: Custom __deepcopy__ returning self -> UNISOLATED_CALLABLE
    class _SharedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))

        def __deepcopy__(self, memo: dict) -> "_SharedMod":
            return self

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w

    sm = _SharedMod()
    sm.train(True)
    orig_w_id = id(sm.w)
    r_uniso = benchmark_pair(sm, sm, (torch.ones(4),), dtype="bf16", backend="cpu", warmup=0, iters=12)
    # R5 P0-01: custom __deepcopy__ returning self refuses BEFORE mutating original module!
    assert r_uniso["ok"] is False
    assert r_uniso["target_isolation"] == "UNISOLATED_CALLABLE"
    assert r_uniso["evidence_tier"] == "UNAVAILABLE"
    assert sm.training is True and id(sm.w) == orig_w_id and sm.w.dtype == torch.float32

    # R5 P0-03 / R6 P1-03: Module with mutable class-level state refuses by default BEFORE .train(); runs as MEASURED_UNISOLATED_CALLABLE only with opt-in!
    class _ClassStateMod(nn.Module):
        shared_log: list = []

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w

    csm = _ClassStateMod()
    r_csm_refused = benchmark_pair(csm, copy.deepcopy(csm), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12)
    assert r_csm_refused["ok"] is False and r_csm_refused["evidence_tier"] == "UNAVAILABLE"
    r_csm = benchmark_pair(
        csm, copy.deepcopy(csm), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12, allow_unisolated_module=True
    )
    assert r_csm["ok"] is True
    assert r_csm["target_isolation"] == "UNISOLATED_CALLABLE"
    assert r_csm["evidence_tier"] == "MEASURED_UNISOLATED_CALLABLE"

    # P1-10: Exact binomial sign test blocks Astra's nb=8, 7/8 positive blocks (p=0.0703125 > 0.05 -> INCONCLUSIVE_NOISE!)
    assert abs(_exact_two_sided_sign_test_p(7, 1) - 0.0703125) < 1e-9
    dec_8_7 = _evaluate_bench_decision(
        check_parity=True,
        parity_ok=True,
        parity_status="PASSED",
        timing_valid=True,
        iters=16,
        ab_ba_balanced=True,
        n_balanced_blocks=8,
        target_isolation="ISOLATED_CLONE",
        max_regression_pct=None,
        regression_pct_raw=-7.4,
        speedup_ci95_x_raw=[1.02, 1.15],
        regression_ci95_pct_raw=[-13.04, -1.96],
        conflicting_metrics=False,
        sign_test_p=0.0703125,
        sign_pos=7,
        sign_neg=1,
    )
    assert dec_8_7["verdict"] == "INCONCLUSIVE_NOISE" and dec_8_7["statistically_distinguishable"] is False


def test_r4_hw_evidence_and_ptx_perf_regression(tmp_path: Path) -> None:
    from proofline.hw_evidence import (
        inspect_inductor_cache,
        parse_ncu_csv,
        parse_sass_dump,
        reconcile_hardware_evidence,
    )
    from proofline.ptx_perf import inspect_inductor_kernels, parse_ptxas_log

    # P0-01: Exact Fraction equality — permutation-invariant 75 vs 74.99999999995 conflict detection!
    p_coal = {"kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_gmem_coalesced": True}}]}
    c_1 = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k0,Global Load Efficiency,%,75\n0,k0,Global Load Efficiency,%,74.99999999995\n"
    c_2 = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k0,Global Load Efficiency,%,74.99999999995\n0,k0,Global Load Efficiency,%,75\n"
    r1 = reconcile_hardware_evidence(p_coal, ncu_csv=c_1, target_kernel_name="k0")
    r2 = reconcile_hardware_evidence(p_coal, ncu_csv=c_2, target_kernel_name="k0")
    assert next(c for c in r1["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")["status"] == "UNVERIFIED"
    assert next(c for c in r2["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")["status"] == "UNVERIFIED"

    # P0-02/P0-03: TMA vs Async vs Vector 3-way tri-state independence: LDGSTS NEVER confirms predicted_tma_loads=True!
    p_tma = {
        "kernel_schedules": [
            {
                "target": "k0",
                "best_schedule": {
                    "predicted_gmem_vector_128_plus": True,
                    "predicted_async_gmem_loads": True,
                    "predicted_tma_loads": True,
                },
            }
        ]
    }
    sass_ldgsts_only = "Function : k0\n/*0000*/ LDGSTS.E.128 [R4], [R8.64] ;\n/*0010*/ EXIT ;\n"
    rtma = reconcile_hardware_evidence(p_tma, sass_dump=sass_ldgsts_only, target_kernel_name="k0")
    chks_tma = {c["check"]: c for c in rtma["reconciliation_checks"]}
    assert chks_tma["sass_gmem_vectorization"]["status"] == "CONFIRMED"
    assert chks_tma["sass_async_gmem_loads"]["status"] == "CONFIRMED"
    assert chks_tma["sass_tma_loads"]["status"] == "REFUTED"

    # P0-06/P1-12: Conflicting modifiers rejected (`rejected_ldg_statements == 1`, NOT `128b`!); unknown non-conflicting modifiers -> `ldg_unknown_width`; invalid LDG literal dst & huge register rejected safely
    s_conf = parse_sass_dump("Function : k0\n/*0000*/ LDG.E.128.32 R4, [R8.64] ;\n")
    assert (
        s_conf["kernels"][0]["counts"]["ldg_128b"] == 0
        and s_conf["kernels"][0]["counts"]["rejected_ldg_statements"] == 1
        and s_conf["kernels"][0]["counts"]["total_instructions"] == 0
    )
    assert parse_sass_dump("Function : k0\n/*0000*/ LDG.E.128 0x1, [R8.64] ;\n")["status"] == "parse_error"
    assert parse_sass_dump("Function : k0\n/*0000*/ LDG.E.128 R" + "9" * 5000 + ", [R8.64] ;\n")["status"] == "parse_error"

    # P0-04/P0-05: 10**400 huge SASS count never raises OverflowError!
    r_huge = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_gmem_vector_128_plus": True}}]},
        sass_dump={
            "status": "ok",
            "evidence": "COMPILED",
            "kernels": [
                {
                    "kernel_name": "k0",
                    "counts": {
                        "total_instructions": 10**400,
                        "candidate_statements": 10**400,
                        "rejected_statements": 0,
                        "rejected_unclassified_statements": 0,
                        "rejected_ldg_statements": 0,
                        "unknown_opcode_count": 0,
                        "ldg_total": 10**400,
                        "ldg_128b": 10**400,
                        "ldg_32b_or_smaller": 0,
                        "ldg_64b": 0,
                        "ldg_256b": 0,
                        "ldg_unknown_width": 0,
                    },
                }
            ],
        },
        target_kernel_name="k0",
    )
    assert next(c for c in r_huge["reconciliation_checks"] if c["check"] == "sass_gmem_vectorization")["status"] == "CONFIRMED"

    # P0-07: Distinct stems A.json + B.ptxas.log MUST NOT be cross-spliced!
    c_sp = tmp_path / "no_splice"
    c_sp.mkdir()
    (c_sp / "A.json").write_text(json.dumps({"name": "foo", "hash": "hashA", "target": {"backend": "cuda", "arch": 90}, "n_regs": 64, "n_spills": 0}), encoding="utf-8")
    (c_sp / "B.ptxas.log").write_text("ptxas info    : Compiling entry function 'foo' for 'sm_90'\nptxas info    : Used 64 registers, 16 bytes spill stores, 0 bytes spill loads\n", encoding="utf-8")
    sp_rep = inspect_inductor_cache(c_sp, disassemble_cubin=False)
    ka = next(k for k in sp_rep["kernels"] if k.get("compilation_hash") == "hashA")
    assert ka["ptxas_entry"] is None

    # P0-10/P1-02/P1-11/P1-13: NCU bank-conflict sum consistency, report_segment type, truncated quote CSV, sm_90 != sm_90a, 0 gmem req -> OBSERVATION_ONLY
    r_bad_bc = reconcile_hardware_evidence(
        None,
        ncu_csv={"status": "ok", "evidence": "MEASURED", "kernels": [{"kernel_name": "k0", "smem_bank_conflicts_total": 17, "smem_bank_conflicts_ld": 0, "smem_bank_conflicts_st": 0}]},
        target_kernel_name="k0",
    )
    assert r_bad_bc["status"] == "parse_error"
    r_bad_seg = reconcile_hardware_evidence(
        None,
        ncu_csv={"status": "ok", "evidence": "MEASURED", "kernels": [{"kernel_name": "k0", "report_segment": []}]},
        target_kernel_name="k0",
    )
    assert r_bad_seg["status"] == "parse_error"
    assert parse_ncu_csv('ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k0,Theoretical Occupancy,%,"80\n')["status"] == "parse_error"

    r_arch_mis = reconcile_hardware_evidence(
        {"arch": "sm_90a", "kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_zero_spills": True}}]},
        ptxas_log="ptxas info    : Compiling entry function 'k0' for 'sm_90'\nptxas info    : Used 64 registers, 0 bytes spill stores, 0 bytes spill loads\n",
        target_kernel_name="k0",
    )
    assert r_arch_mis["summary"]["confirmed"] == 0
    assert next(c for c in r_arch_mis["reconciliation_checks"] if c["check"] == "register_spills")["status"] == "UNVERIFIED"

    r_zero_gmem = reconcile_hardware_evidence(
        p_coal,
        ncu_csv=(
            "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            "0,k0,Global Load Efficiency,%,100\n"
            "0,k0,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,request,0\n"
        ),
        target_kernel_name="k0",
    )
    assert next(c for c in r_zero_gmem["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")["status"] == "OBSERVATION_ONLY"

    # P1-14/P1-15/P1-16/P1-19: ptx_perf positional Config args, dynamic config retention, tl.range, nested async_compile.triton
    ind_pos = inspect_inductor_kernels(
        "def make():\n"
        "    return async_compile.triton('triton_red_fused_pos', '''\n"
        "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, 8, 3), dynamic_cfg()], key=['M'])\n"
        "@triton.jit\n"
        "def triton_red_fused_pos(x, rnumel, RBLOCK: tl.constexpr):\n"
        "    acc = 0.0\n"
        "    for i in tl.range(0, rnumel, RBLOCK):\n"
        "        acc += tl.sum(tl.load(x))\n"
        "''')\n"
    )
    assert len(ind_pos["kernels"]) == 1
    kp = ind_pos["kernels"][0]
    assert kp["kind"] == "looped_reduction"
    assert kp["source_num_warps"] is None and kp["config_ambiguous"] is True
    assert 8 in kp["source_num_warps_candidates"] and 3 in kp["source_num_stages_candidates"]


def test_r4_optimizer_and_reporting_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    import proofline.optimizer as opt_mod
    from proofline.reporting import diff_reports, format_diff_markdown

    # R4-01 (P0): Derived percentage overflow on BOTH higher-is-better AND lower-is-better MUST fail closed & emit strict JSON!
    d_hib = diff_reports(
        {"decode_tokens_per_sec": 1e-308},
        {"decode_tokens_per_sec": 10.0},
        primary_metric="decode_tokens_per_sec",
        max_regression_pct=5.0,
    )
    assert d_hib["gate_passed"] is False and d_hib["gate_status"] == "UNEVALUABLE_NONFINITE_DERIVED_METRIC"
    assert d_hib["primary_regression_pct"] is None and d_hib["primary_regression_pct_raw"] is None
    json.dumps(d_hib, allow_nan=False)
    assert "overflow" in format_diff_markdown(d_hib)

    d_lib = diff_reports(
        {"T_stage_fwd_us": 1e-308},
        {"T_stage_fwd_us": 10.0},
        primary_metric="T_stage_fwd_us",
        max_regression_pct=5.0,
    )
    assert d_lib["gate_passed"] is False and d_lib["gate_status"] == "UNEVALUABLE_NONFINITE_DERIVED_METRIC"
    json.dumps(d_lib, allow_nan=False)

    # Non-primary metric overflow must NOT poison primary PASS or strict JSON!
    d_nonprim = diff_reports(
        {"T_stage_fwd_us": 10.0, "decode_tokens_per_sec": 1e-308},
        {"T_stage_fwd_us": 10.0, "decode_tokens_per_sec": 10.0},
        primary_metric="T_stage_fwd_us",
        max_regression_pct=5.0,
    )
    assert d_nonprim["gate_passed"] is True and d_nonprim["gate_status"] == "PASS"
    json.dumps(d_nonprim, allow_nan=False)

    # R4-03: Corrupt/empty/non-bool blueprint manifests MUST NOT earn whole-plan feasibility
    m_small = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
    for bad_bp in (
        {"status": "ok", "trace_error": None, "n_ops_unfused": 2, "n_kernels_fused": 3, "kernels": [], "T_fused_est_us": 20.0, "HBM_fused_MB": 1.0},
        {"status": "ok", "trace_error": None, "n_ops_unfused": 2, "n_kernels_fused": 2, "kernels": [None, None], "T_fused_est_us": 20.0, "HBM_fused_MB": 1.0},
        {"status": "ok", "trace_error": None, "n_ops_unfused": 2, "n_kernels_fused": 1, "kernels": [{"infeasible": 1}], "T_fused_est_us": 20.0, "HBM_fused_MB": 1.0},
    ):
        v_bp = opt_mod._validate_blueprint_completeness(bad_bp, include_backward=False, raw_dag_has_work=True)
        assert v_bp["whole_plan_feasible"] is False and v_bp["manifest_complete"] is False
    # Valid zero-work module IS accepted cleanly
    v_zero = opt_mod._validate_blueprint_completeness(
        {"status": "ok", "trace_error": None, "n_ops_unfused": 0, "n_kernels_fused": 0, "kernels": []},
        include_backward=False,
        raw_dag_has_work=False,
    )
    assert v_zero["whole_plan_feasible"] is True and v_zero["manifest_complete"] is True

    # R4-06: Triton scaffold enforces strict output dtype + device + autocast(enabled=False)
    p_trit = opt_mod.optimize_module(m_small, torch.randn(4, 64), gpu="h100", dtype="bf16", depth="kernel", emit_triton=True)
    sc = p_trit["triton_scaffold"]
    assert sc is not None
    assert "torch.autocast(device_type='cuda', enabled=False)" in sc
    assert "out.dtype != expected_output_dtype" in sc
    assert "out.device != a.device" in sc

    # R4-02: Inconsistent P0 (< T_abs_floor_us) MUST withhold ALL comparative speedups (P2, P3, P4!)
    orig_analyze = opt_mod.analyze
    orig_eval_dag = opt_mod.evaluate_dag_bounds

    def _fake_analyze(*args, **kwargs):
        res = orig_analyze(*args, **kwargs)
        res["T_eager_us"] = 8.0
        return res

    def _fake_eval_dag(*args, **kwargs):
        res = orig_eval_dag(*args, **kwargs)
        res["T_abs_floor_us"] = 10.0
        res["T_stage_floor_us"] = 12.0
        return res

    monkeypatch.setattr(opt_mod, "analyze", _fake_analyze)
    monkeypatch.setattr(opt_mod, "evaluate_dag_bounds", _fake_eval_dag)
    p_inc = opt_mod.optimize_module(m_small, torch.randn(4, 64), gpu="h100", dtype="bf16", depth="kernel")
    assert p_inc["bounds_summary_us"]["inconsistent_bounds"] is True
    for pl in p_inc["counterfactual_plans"]:
        assert pl["speedup_vs_baseline_x"] is None, f"{pl['plan_id']} leaked speedup from inconsistent P0"
    monkeypatch.setattr(opt_mod, "analyze", orig_analyze)
    monkeypatch.setattr(opt_mod, "evaluate_dag_bounds", orig_eval_dag)

    # R4-04 & R4-05: Budget-exceeded P0 stays in pareto_frontier_unconstrained while withholding constrained headroom!
    def _fake_bp(*args, **kwargs):
        return {
            "status": "ok",
            "trace_error": None,
            "n_ops_unfused": 2,
            "n_kernels_fused": 1,
            "kernels": [{"kernel_id": "k0", "op_ids": [0, 1], "infeasible": False}],
            "backward_kernels": [{"kernel_id": "bk0", "infeasible": False}],
            "T_fused_est_us": 30.0,
            "HBM_fused_MB": 2.0,
            "training_step_summary": {
                "memory_budget_exceeded": False,
                "saved_activations_store_all_mb": 150.0,
                "saved_activations_planned_mb": 80.0,
                "t_step_unfused_us": 100.0,
                "t_step_fused_us": 50.0,
                "total_hbm_unfused_mb": 10.0,
                "total_hbm_fused_mb": 4.0,
                "n_fwd_kernels": 1,
                "n_bwd_kernels": 1,
                "t_bwd_fused_overlapped_us": 20.0,
            },
        }

    def _fake_eval_bwd(*args, **kwargs):
        res = orig_eval_dag(*args, **kwargs)
        res["T_abs_floor_us"] = 30.0
        res["T_stage_floor_us"] = 70.0
        res["Q_stage_MB"] = 5.0
        return res

    monkeypatch.setattr(opt_mod, "plan_fusion_blueprint", _fake_bp)
    monkeypatch.setattr(opt_mod, "evaluate_dag_bounds", _fake_eval_bwd)
    p_bud = opt_mod.optimize_module(
        m_small, torch.randn(4, 64), gpu="h100", dtype="bf16", depth="kernel", include_backward=True, memory_budget_mb=100.0
    )
    assert p_bud["pareto_frontier_unconstrained"] == [
        "P0_baseline_eager",
        "P2_compile_cudagraph_stage_fused",
        "P3_custom_fusion_blueprint",
    ]
    assert p_bud["pareto_frontier"] == ["P3_custom_fusion_blueprint"]
    assert p_bud["budget_feasible_pareto_frontier"] == ["P3_custom_fusion_blueprint"]
    bs = p_bud["bounds_summary_us"]
    assert bs["compiler_captures_headroom_pct"] is None
    assert bs["headroom_status"] == "baseline_budget_exceeded"
    assert bs["unconstrained_compiler_captures_headroom_pct"] == 60.0
    assert bs["unconstrained_headroom_status"] == "comparable"


# ---------------------------------------------------------------------------
# 8. Inter-Kernel Boundary & Persistent Megakernel Analyzer (Option B)
# ---------------------------------------------------------------------------

def test_inter_kernel_boundary_and_persistent_megakernel(tmp_path: Path) -> None:
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.megakernel import analyze_inter_kernel_boundaries
    from proofline.optimizer import format_optimization_plan, optimize_module
    from proofline.reporting import render_optimize_html_report

    mlp = nn.Sequential(
        nn.Linear(2048, 8192, bias=False),
        nn.SiLU(),
        nn.Linear(8192, 2048, bias=False),
        nn.LayerNorm(2048),
        nn.Linear(2048, 8192, bias=False),
        nn.SiLU(),
        nn.Linear(8192, 2048, bias=False),
    )

    # Small-batch decode B=1 -> boundary-dominated, feasible, strictly >= T_abs_floor_us
    p_dec = optimize_module(mlp, torch.randn(1, 2048), gpu="h100", dtype="bf16", depth="warp")
    mk_dec = p_dec["inter_kernel_boundary_analysis"]
    assert mk_dec["applicable"] is True and mk_dec["megakernel_feasible"] is True
    assert mk_dec["regime"] == "small_batch_boundary_dominated"
    assert mk_dec["t_megakernel_est_us"] >= mk_dec["t_abs_floor_us"] - 1e-6
    assert mk_dec["t_megakernel_est_us"] <= mk_dec["t_seq_graph_us"] + 1e-6
    assert mk_dec["est_speedup_vs_seq_graph_x"] is not None and mk_dec["est_speedup_vs_seq_graph_x"] > 1.15
    assert any(pl["plan_id"] == "P4_persistent_megakernel" for pl in p_dec["counterfactual_plans"])
    json.dumps(p_dec, allow_nan=False)

    # Large-batch prefill L=8192 -> compute-saturated marginal gain (honest anti-hype warning!)
    p_pre = optimize_module(mlp, torch.randn(8192, 2048), gpu="h100", dtype="bf16", depth="kernel")
    mk_pre = p_pre["inter_kernel_boundary_analysis"]
    assert mk_pre["regime"] == "compute_saturated_marginal_gain"
    assert mk_pre["boundary_tax_share_pct"] < 5.0
    assert mk_pre["t_megakernel_est_us"] >= mk_pre["t_abs_floor_us"] - 1e-6

    # Tight register cap triggers falsifiable resource-pressure infeasibility!
    p_infeas = optimize_module(mlp, torch.randn(1, 2048), gpu="rtx5090_measured", dtype="bf16", depth="kernel", max_regs_per_thread=48)
    mk_inf = p_infeas["inter_kernel_boundary_analysis"]
    assert mk_inf["megakernel_feasible"] is False and mk_inf["regime"] == "infeasible_resource_pressure"
    assert mk_inf["est_speedup_vs_seq_graph_x"] is None
    p4_inf = next(pl for pl in p_infeas["counterfactual_plans"] if pl["plan_id"] == "P4_persistent_megakernel")
    assert p4_inf["feasible"] is False and "P4_persistent_megakernel" not in p_infeas["pareto_frontier"]

    # Unsupported backend (CPU) and single-stage DAG fail closed honestly
    dag_1 = ComputeDAG(
        name="SingleOp",
        nodes=[OpNode(id=0, name="mm", kind="gemm", W_fwd=1e9, W_bwd_dx=0, W_bwd_dw=0, Q_fwd=1e6, Q_bwd_store=0, Q_bwd_remat=0)],
        dtype="bf16",
    )
    mk_1 = analyze_inter_kernel_boundaries(dag_1, "h100", dtype="bf16")
    assert mk_1["megakernel_feasible"] is False and mk_1["regime"] == "single_or_empty_stage"

    dag_2 = ComputeDAG(
        name="TwoOp",
        nodes=[
            OpNode(id=0, name="mm0", kind="gemm", W_fwd=1e9, W_bwd_dx=0, W_bwd_dw=0, Q_fwd=2e6, Q_bwd_store=0, Q_bwd_remat=0, attrs={"M": 16, "N": 1024, "K": 1024, "out_shape": (16, 1024)}),
            OpNode(id=1, name="mm1", kind="gemm", W_fwd=1e9, W_bwd_dx=0, W_bwd_dw=0, Q_fwd=2e6, Q_bwd_store=0, Q_bwd_remat=0, parents=(0,), attrs={"M": 16, "N": 1024, "K": 1024, "out_shape": (16, 1024)}),
        ],
        dtype="bf16",
    )
    mk_cpu = analyze_inter_kernel_boundaries(dag_2, "cpu_epyc_9654", dtype="bf16")
    assert mk_cpu["megakernel_feasible"] is False and mk_cpu["regime"] == "unsupported_backend"

    with pytest.raises(ValueError):
        analyze_inter_kernel_boundaries(dag_2, "2xh100", dtype="bf16")

    # CLI formatter & offline HTML report include Megakernel timeline card cleanly
    cli_txt = format_optimization_plan(p_dec)
    assert "[03c] Inter-Kernel Boundaries & Persistent Megakernel" in cli_txt
    html_out = tmp_path / "opt_mega.html"
    html_s = render_optimize_html_report(p_dec, out_path=html_out)
    assert html_out.exists() and 'id="megatimeline"' in html_s and "Persistent Megakernel Timeline" in html_s


# ---------------------------------------------------------------------------
# 9. Round 5 Cross-Area Hardening Regression Suite (All 6 Areas)
# ---------------------------------------------------------------------------

def test_r5_hardening_all_six_areas(tmp_path: Path) -> None:
    import copy
    import math
    import numpy as np
    from proofline.bench import (
        _canonical_input_signature,
        _cast_module_preserve_complex,
        _compare_output_trees,
        _device_matches_target,
        _exact_two_sided_sign_test_p,
        _gpu_devices_match,
        _module_structure_fingerprint,
        benchmark_pair,
        validate_bench_report,
    )
    from proofline.hw_evidence import (
        inspect_inductor_cache,
        parse_ncu_csv,
        parse_sass_dump,
        reconcile_hardware_evidence,
    )
    from proofline.mcp_server import handle_mcp_message
    from proofline.megakernel import analyze_inter_kernel_boundaries
    from proofline.non_gemm_solvers import solve_attention_schedule
    from proofline.optimizer import optimize_module
    from proofline.ptx_perf import inspect_inductor_kernels
    from proofline.reporting import diff_reports
    from proofline.autodiff_bounds import ComputeDAG, OpNode

    # Area 1 (CLI / MCP): unknown keys rejected with -32602; unknown tool returns -32601
    resp_unk_tool = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}
    )
    assert resp_unk_tool["error"]["code"] == -32601
    resp_unk_arg = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "proofline_plan", "arguments": {"target": "llama3-8b", "gpu": "h100", "bogus_kwarg": 123}},
        }
    )
    assert resp_unk_arg["result"]["isError"] is True and "unsupported" in resp_unk_arg["result"]["content"][0]["text"].lower()

    # Area 2 (Non-GEMM): FlashAttention Split-KV causal + non-causal satisfy pigeonhole work floors & t_eff >= t_lb
    fa = solve_attention_schedule(
        batch=1, num_q_heads=16, num_kv_heads=4, q_len=1, kv_len=8192, head_dim=128, device="h100", dtype="bf16", causal=True
    )
    assert fa["best_schedule"] is not None
    bs = fa["best_schedule"]
    assert bs["est_effective_us"] + 1e-6 >= max(bs["t_hbm_us"], bs["t_mma_us"], bs["t_sfu_exp2_us"])

    # Area 3 & 4 (Megakernel / Optimizer / Reporting): cyclic DAG rejected; include_backward disables P4;
    # diff_reports selects primary metric before dropping invalid rows and gates with exact Fraction
    dag_cyc = ComputeDAG(
        name="Cyc",
        nodes=[
            OpNode(id=0, name="a", kind="gemm", W_fwd=1e6, W_bwd_dx=0, W_bwd_dw=0, Q_fwd=1e5, Q_bwd_store=0, Q_bwd_remat=0, parents=(1,)),
            OpNode(id=1, name="b", kind="gemm", W_fwd=1e6, W_bwd_dx=0, W_bwd_dw=0, Q_fwd=1e5, Q_bwd_store=0, Q_bwd_remat=0, parents=(0,)),
        ],
        dtype="bf16",
    )
    with pytest.raises(ValueError):
        analyze_inter_kernel_boundaries(dag_cyc, "h100", dtype="bf16")

    p_bwd = optimize_module(
        nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64)),
        torch.randn(2, 64),
        gpu="h100",
        dtype="bf16",
        depth="kernel",
        include_backward=True,
    )
    assert p_bwd["inter_kernel_boundary_analysis"]["applicable"] is False
    assert all(pl["plan_id"] != "P4_persistent_megakernel" for pl in p_bwd["counterfactual_plans"])

    d_exact = diff_reports(
        {"t_us": 100.0},
        {"t_us": 110.00000000000001},
        max_regression_pct=10.0,
    )
    assert d_exact["gate_passed"] is False

    # Area 5 (hw_evidence / ptx_perf): strict SASS operand validation, cache cross-splicing guard,
    # preparsed NCU/SASS schema checks, allowlisted Triton Config ctors
    sass_bad = parse_sass_dump(
        "Function : bad_k\n"
        "/*0000*/ LDG.E.128 [R2], R4;\n"
        "/*0008*/ LDG.E.128 R4, R5, [R2];\n"
        "/*0010*/ UTMALDG.G2S [R2], desc[garbage];\n"
    )
    k_bad = sass_bad["kernels"][0]["counts"]
    assert k_bad["ldg_total"] == 0 and k_bad["tma_data_ops"] == 0
    assert k_bad["rejected_ldg_statements"] >= 2 and k_bad["rejected_tma_load_statements"] >= 1

    cdir = tmp_path / "splice_cache"
    cdir.mkdir()
    (cdir / "output_code.py").write_text(
        "async_compile.triton('triton_poi_fused_0', '''\n@triton.jit\ndef triton_poi_fused_0(x):\n    pass\n''')\n",
        encoding="utf-8",
    )
    (cdir / "A.json").write_text('{"name": "triton_poi_fused_0", "target": {"backend": "cuda", "arch": 90}, "num_warps": 4, "num_stages": 2}', encoding="utf-8")
    (cdir / "B.ptxas.log").write_text(
        "ptxas info    : Compiling entry function 'triton_poi_fused_0' for 'sm_90'\n"
        "ptxas info    : Used 32 registers, 0 bytes smem\n",
        encoding="utf-8",
    )
    ic = inspect_inductor_cache(cdir)
    assert any("cross" in w.lower() or "ambig" in w.lower() or "distinct" in w.lower() for w in ic["warnings"])

    rec_empty_ncu = reconcile_hardware_evidence(
        {"kernel_schedules": []},
        ncu_csv={"status": "ok", "evidence": "MEASURED", "kernels": []},
    )
    assert rec_empty_ncu["status"] == "parse_error" and rec_empty_ncu["summary"]["confirmed"] == 0

    p_trit_bad = tmp_path / "dyn_cfg.py"
    p_trit_bad.write_text(
        "@triton.autotune(configs=[make_config({'BLOCK_M': 64})], key=['N'])\n"
        "@triton.jit\n"
        "def bad_cfg_k(x, N):\n"
        "    for i in range(4):\n"
        "        pass\n",
        encoding="utf-8",
    )
    tk = inspect_inductor_kernels(p_trit_bad)
    assert tk["kernels"][0]["config_ambiguous"] is True

    # Area 6 (bench): overflow-safe sign test, NumPy host ndarray + longdouble, shared buffer cast,
    # validator tamper resistance, 0-D NaN, cpu:0 normalization, diff_overflow
    assert math.isfinite(_exact_two_sided_sign_test_p(1024, 0))
    assert _exact_two_sided_sign_test_p(1000, 1000) == 1.0
    assert _compare_output_trees(
        np.array([1.0, 2.0]), np.array([1.0, 2.0]), rtol=1e-5, atol=1e-5, require_dtype_match=True,
        require_device_match=True, expected_device=torch.device("cuda:0"),
    )["passed"] is True
    assert _compare_output_trees(
        np.longdouble(1.5), np.longdouble(1.5), rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is True
    assert _compare_output_trees(
        torch.tensor(float("nan")), torch.tensor(float("nan")), rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False
    ovf_c = _compare_output_trees(
        torch.tensor([0.0], dtype=torch.float64), torch.tensor([1e308], dtype=torch.float64),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert ovf_c["passed"] is False and ovf_c["diff_overflow"] is True
    assert _device_matches_target("cpu:0", torch.device("cpu")) is True
    assert _gpu_devices_match("NVIDIA A100 40GB 80GB", "NVIDIA A100") is False

    class _CfgM(nn.Module):
        def __init__(self, k: int) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)
            self.k = k

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x) * self.k

    c1 = _CfgM(1)
    c2 = copy.deepcopy(c1)
    c2.k = 99
    assert _module_structure_fingerprint(c1, "fp32") != _module_structure_fingerprint(c2, "fp32")

    lst = [torch.zeros(2)]
    assert _canonical_input_signature((lst, lst), "fp32", include_layout=True) != _canonical_input_signature(
        (lst, [torch.zeros(2)]), "fp32", include_layout=True
    )

    m_lin = nn.Linear(8, 8, bias=False)
    r_v = benchmark_pair(m_lin, copy.deepcopy(m_lin), (torch.randn(2, 8),), backend="cpu", dtype="fp32", warmup=1, iters=12)
    tampered = copy.deepcopy(r_v)
    tampered["paired_comparison"]["speedup_median_x"] = 9999.0
    ok_t, _, _ = validate_bench_report(tampered)
    assert ok_t is False


def test_r6_hardening_all_six_areas(tmp_path: Path) -> None:
    """Lock in Round 6 P0/P1 counterexamples across ALL 6 areas (CLI/MCP, Non-GEMM, Megakernel, Optimizer/Reporting, HW Evidence, Bench)."""
    import copy
    from proofline.bench import (
        _compare_output_trees,
        _paired_bootstrap_stats,
        _summarize_samples,
        attach_bench_to_plan,
        benchmark_pair,
        build_workload_identity,
        validate_bench_report,
    )
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU_PRESETS
    from proofline.hw_evidence import parse_sass_dump, reconcile_hardware_evidence
    from proofline.mcp_server import handle_mcp_message
    from proofline.megakernel import analyze_inter_kernel_boundaries
    from proofline.non_gemm_solvers import _stage1_pigeonhole_work_floor
    from proofline.optimizer import _validate_blueprint_completeness
    from proofline.reporting import diff_reports

    # Area 1 (CLI/MCP): GRPO mode rejects unrelated args & null optionals
    r_grpo_bad = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "proofline_plan", "arguments": {"target": "llama3-8b", "gpu": "h100", "mode": "grpo", "zero": 3}}}
    )
    assert r_grpo_bad["result"]["isError"] is True
    r_null_bad = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "proofline_plan", "arguments": {"target": "llama3-8b", "gpu": "h100", "mode": "serve", "batch_size": None}}}
    )
    assert r_null_bad["result"]["isError"] is True

    # Area 2 (Non-GEMM): exact branch-and-bound Stage-1 pigeonhole floor matches brute force
    assert _stage1_pigeonhole_work_floor(5440, 16640, 32, 128, True, 2, 1, 170) == (110, 454016)

    # Area 3 (Megakernel): monotonic in overlap_efficiency, no tail+L2 double count, no transitive c2p overlap
    gpu = GPU_PRESETS["h100"]
    dag_tc = ComputeDAG(
        name="Transitive",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="a", kind="gemm", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=10e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"output_shape": (1000, 5000)}),
            OpNode(id=1, name="b", kind="gemm", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=10e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"output_shape": (1000, 5000)}),
            OpNode(id=2, name="c", kind="gemm", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=10e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0, 1), attrs={"output_shape": (1000, 5000)}),
        ],
    )
    res_tc = analyze_inter_kernel_boundaries(dag_tc, gpu, dtype="bf16", overlap_efficiency=1.0)
    assert all(not (rec["producer_stage_id"] == 0 and rec["consumer_stage_id"] == 2 and rec["store_load_overlap_us"] > 0.0) for rec in res_tc["edge_overlaps"])

    # Area 4 (Optimizer & Reporting): missing op_ids rejected; deleted primary metric fails closed in CI gate
    vb_bad = _validate_blueprint_completeness(
        {"status": "ok", "trace_error": None, "n_ops_unfused": 2, "n_kernels_fused": 1, "kernels": [{"kernel_id": "k0", "infeasible": False}]},
        include_backward=False,
        raw_dag_has_work=True,
        required_dag_op_ids={0, 1},
    )
    assert vb_bad["whole_plan_feasible"] is False
    d_del = diff_reports({"T_stage_fwd_us": 100.0, "Q_fused_MB": 10.0}, {"Q_fused_MB": 10.0}, max_regression_pct=5.0)
    assert d_del["gate_passed"] is False and d_del["gate_status"] == "UNEVALUABLE_MISSING_PRIMARY_METRIC"

    # Area 5 (HW Evidence): missing rejected counts, conservation violation, empty operands, bad TMA, R9999, unclassified rej, NCU 0-sectors, cache missing telemetry
    p_no = {"kernel_schedules": [{"target": "foo", "best_schedule": {"predicted_async_gmem_loads": False, "predicted_tma_loads": False}}]}
    r_abs = reconcile_hardware_evidence(
        p_no,
        sass_dump={"status": "ok", "evidence": "COMPILED", "kernels": [{"kernel_name": "foo", "counts": {"ldgsts_async": 0, "tma_loads": 0, "unknown_opcode_count": 0}}]},
        target_kernel_name="foo",
    )
    assert all(c["status"] == "UNVERIFIED" for c in r_abs["reconciliation_checks"] if c["check"] in ("sass_async_gmem_loads", "sass_tma_loads"))
    r_cons = reconcile_hardware_evidence(
        p_no,
        sass_dump={"status": "ok", "evidence": "COMPILED", "kernels": [{"kernel_name": "foo", "counts": {"total_instructions": 0, "ldg_total": 4, "ldg_128b": 4}}]},
        target_kernel_name="foo",
    )
    assert r_cons["status"] == "parse_error"
    s_mal = parse_sass_dump(
        "Function : foo\n"
        "/*0000*/ LDG.E.128 R4,, [R8.64];\n"
        "/*0010*/ UTMALDG [R2], 0x1;\n"
        "/*0020*/ LDG.E.128 R9999, [R8.64];\n"
        "/*0030*/ EXIT;\n"
    )
    cm = s_mal["kernels"][0]["counts"]
    assert cm["ldg_total"] == 0 and cm["tma_loads"] == 0 and cm["rejected_statements"] == 3
    r_zsec = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "foo", "best_schedule": {"predicted_gmem_coalesced": True}}]},
        ncu_csv={"status": "ok", "evidence": "MEASURED", "kernels": [{"kernel_name": "foo", "gmem_load_sectors": 0, "gmem_load_efficiency_pct": 100, "conflicting_slots": ["gmem_load_requests"]}]},
        target_kernel_name="foo",
    )
    assert next(c for c in r_zsec["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")["status"] == "UNVERIFIED"
    r_notel = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "foo", "best_schedule": {"predicted_zero_spills": True}}]},
        inductor_cache={"status": "partial", "evidence": "COMPILED", "kernels": [{"kernel_name": "foo", "triton_n_spills": 0}]},
        target_kernel_name="foo",
    )
    assert next(c for c in r_notel["reconciliation_checks"] if c["check"] == "register_spills")["status"] == "UNVERIFIED"

    # Area 6 (Bench): 6-block CI tamper, candidate A vs B conflict, SharedParameters, LeakyModule, WarmupMutator, diff_overflow parity consistency
    class _WarmupMut(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.n = 0
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.n += 1
            if self.n == 2:
                x.add_(self.delta)
            elif self.n >= 3:
                x.add_(1.0)
            return x

    r_wm = benchmark_pair(_WarmupMut(1.0), _WarmupMut(100.0), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=2, iters=12)
    assert r_wm["parity_passed"] is False and r_wm["verdict"] == "PARITY_FAILED"

    class _SharedP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            st = torch.arange(8, dtype=torch.float32)
            self.a = nn.Parameter(st[:4])
            self.b = nn.Parameter(st[2:6])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.a + self.b

    assert benchmark_pair(_SharedP(), _SharedP(), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12)["ok"] is False

    class _LeakyM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.history: list[int] = []
            self.record = self.history.append

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.record(1)
            return x

    lm = _LeakyM()
    assert benchmark_pair(lm, lm, (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12)["ok"] is False
    assert lm.history == []

    m_lin = nn.Linear(8, 8)
    m_a = nn.Sequential(nn.Linear(8, 8))
    m_b = nn.Sequential(nn.Linear(8, 8), nn.Identity())
    x8 = torch.randn(4, 8)
    rep_mb = benchmark_pair(m_lin, m_b, (x8,), dtype="fp32", backend="cpu", warmup=1, iters=12)
    plan_ma = {"device": "cpu", "dtype": "fp32", "workload_identity": build_workload_identity(m_lin, (x8,), dtype="fp32", eval_mode=True, candidate=m_a)}
    att_ab = attach_bench_to_plan(plan_ma, rep_mb, expected_candidate=m_b)
    assert att_ab["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"

    raw_b6 = [1.0, 3.0] * 5 + [1.0, 100.0]
    raw_c6 = [1.0, 2.0] * 5 + [2.0, 2.0]
    exp6 = _paired_bootstrap_stats(raw_b6, raw_c6, n_resamples=2000, rng_seed=0)
    t_ci = copy.deepcopy(rep_mb)
    t_ci["raw_samples_us"] = {"baseline": raw_b6, "candidate": raw_c6}
    t_ci["baseline_us"] = _summarize_samples(raw_b6)
    t_ci["candidate_us"] = _summarize_samples(raw_c6)
    t_ci["paired_comparison"].update(exp6)
    t_ci["paired_comparison"]["delta_median_pct"] = exp6["regression_pct"]
    t_ci["paired_comparison"]["speedup_ci95_x_raw"][0] = 1.0000005
    t_ci["paired_comparison"]["statistically_distinguishable"] = True
    t_ci["performance_verdict"] = "FASTER"
    t_ci["verdict"] = "FASTER"
    assert validate_bench_report(t_ci)[0] is False
    assert _compare_output_trees(torch.tensor([0.0], dtype=torch.float64), torch.tensor([1e300], dtype=torch.float64), rtol=0.0, atol=1e301, require_dtype_match=True)["passed"] is False


def test_r7_hardening_five_areas(tmp_path: Path) -> None:
    """Lock in Round 7 P0/P1 counterexamples across Areas 2-6 (Non-GEMM, Megakernel, Optimizer/Reporting, HW Evidence, Bench)."""
    import collections
    import copy
    import numpy as np
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.bench import (
        _compare_output_trees,
        _evaluate_bench_decision,
        _has_custom_copy_protocol,
        _paired_bootstrap_stats,
        _paired_bootstrap_stats_with_exact,
        benchmark_pair,
        validate_bench_report,
    )
    from proofline.devices import GPU_PRESETS
    from proofline.hw_evidence import parse_ncu_csv, parse_sass_dump, reconcile_hardware_evidence
    from proofline.megakernel import analyze_inter_kernel_boundaries
    from proofline.non_gemm_solvers import solve_attention_schedule, solve_fused_reduction_schedule
    from proofline.optimizer import _validate_blueprint_completeness, evaluate_megakernel_certification
    from proofline.ptx_perf import inspect_inductor_kernels

    # Area 2 (Non-GEMM): paired causal zigzag wave/imbalance consistency & odd hidden_dim RoPE rejection
    att_zz = solve_attention_schedule(
        batch=1, num_q_heads=1, num_kv_heads=1, q_len=1024, kv_len=1024, head_dim=64, causal=True, device="h100", dtype="bf16"
    )
    assert att_zz["best_schedule"] is not None
    with pytest.raises(ValueError):
        solve_fused_reduction_schedule(num_rows=32, hidden_dim=127, op_kind="rmsnorm_residual_rope", device="h100", dtype="bf16")

    # Area 3 (Megakernel): L2 handoff respects Hong-Kung floor; partial blueprint does not drop uncovered SMEM; softmax != affine norm
    dag_mk = ComputeDAG(
        name="MK_R7",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="aten.mm.default", kind="gemm", W_fwd=1e9, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"output_shape": (64, 64)}),
            OpNode(id=1, name="aten.softmax.int", kind="norm", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"output_shape": (64, 64)}),
        ],
    )
    mk_res = analyze_inter_kernel_boundaries(dag_mk, GPU_PRESETS["h100"], dtype="bf16", overlap_efficiency=0.5)
    assert mk_res["t_megakernel_est_us"] >= mk_res["t_abs_floor_us"] - 1e-12
    assert mk_res["t_seq_graph_us"] >= mk_res["t_megakernel_est_us"] - 1e-12

    # Area 4 (Optimizer & Reporting): duplicate op_ids rejected; partial cert megakernel downgraded; non-bool cert flags rejected
    vb_dup = _validate_blueprint_completeness(
        {
            "status": "ok",
            "trace_error": None,
            "n_ops_unfused": 2,
            "n_kernels_fused": 2,
            "kernels": [
                {"kernel_id": "k0", "infeasible": False, "op_ids": [0]},
                {"kernel_id": "k1", "infeasible": False, "op_ids": [0, 1]},
            ],
        },
        include_backward=False,
        raw_dag_has_work=True,
        required_dag_op_ids={0, 1},
    )
    assert vb_dup["whole_plan_feasible"] is False
    mk_cert_bad = evaluate_megakernel_certification(
        {
            "applicable": True,
            "t_abs_floor_us": 100.0,
            "t_megakernel_est_us": 50.0,
            "t_seq_graph_us": 120.0,
            "est_speedup_vs_seq_graph_x": 2.4,
            "megakernel_bound_certified": 1,
            "megakernel_floor_consistent": True,
            "megakernel_seq_monotonic": True,
        }
    )
    assert mk_cert_bad["certified"] is False and mk_cert_bad["speedup_vs_seq_graph_x"] is None

    # Area 5 (HW Evidence & ptx_perf): TMA requires desc + mem addr, LDG rejects c[][], truncated SASS counted, NCU invalid slot blocks confirm
    s_r7 = parse_sass_dump(
        "Function : k_r7\n"
        "/*0000*/ UTMALDG.G2S desc[UR4], desc[UR6];\n"
        "/*0010*/ LDG.E.128 R4, c[0x0][0x160];\n"
        "/*0020*/ LDC.64 R4, [R8.64];\n"
        "LDG.E.128 R4, [R8.64]\n"
        "/*0040*/ EXIT;\n"
    )
    c_r7 = s_r7["kernels"][0]["counts"]
    assert c_r7["tma_loads"] == 0 and c_r7["ldg_total"] == 0 and c_r7["rejected_statements"] >= 4

    ncu_bad_u = parse_ncu_csv(
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        "0,k0,Global Load Efficiency,%,90.0\n"
        "0,k0,Global Load Efficiency,bogus_unit,10.0\n"
    )
    assert "gmem_load_efficiency_pct" in ncu_bad_u["kernels"][0]["invalid_slots"]
    rec_bad_u = reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "k0", "best_schedule": {"predicted_gmem_coalesced": True}}]},
        ncu_csv=ncu_bad_u,
        target_kernel_name="k0",
    )
    assert next(c for c in rec_bad_u["reconciliation_checks"] if c["check"] == "ncu_gmem_coalescing")["status"] == "UNVERIFIED"

    p_trit = tmp_path / "r7_trit.py"
    p_trit.write_text(
        "@triton.jit\n"
        "def k_rebind(x, rnumel, BLOCK_M: tl.constexpr = 64):\n"
        "    BLOCK_M += 16\n"
        "    for roffset in tl.static_range(rnumel):\n"
        "        pass\n",
        encoding="utf-8",
    )
    tk_r7 = inspect_inductor_kernels(p_trit)
    assert tk_r7["kernels"][0]["reduction_loop_heuristic"] is True
    assert "BLOCK_M" not in tk_r7["kernels"][0]["source_blocks"]

    # Area 6 (Bench): P0-01 detached param cache, P0-02 container subclass deepcopy, P0-03 defaultdict factory,
    # P0-04 private slots, P0-05 in-place vs replacement, P1-08 baseline FP32 drift, P1-09 dict tensor key,
    # P1-10 historical fresh-input mutation, P1-12 zero-tol tamper, P1-13 fixed bootstrap, P2-10 exact reg boundary
    class _DetachedParamCache(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.cache = self.weight.detach()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.weight.add_(1)
            return x * self.cache

    assert benchmark_pair(_DetachedParamCache(), nn.Identity(), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12)["ok"] is False

    class _BadList(list):
        def __deepcopy__(self, memo: dict) -> "_BadList":
            self.clear()
            return _BadList()

    class _BadListMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hist = _BadList([1, 2, 3])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    blm = _BadListMod()
    assert benchmark_pair(blm, blm, (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12)["ok"] is False
    assert list(blm.hist) == [1, 2, 3]

    class _PrivSlotBox:
        __slots__ = ("__cb",)

        def __init__(self, h: list) -> None:
            self.__cb = h.append

    class _PrivSlotMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h: list = []
            self.box = _PrivSlotBox(self.h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    assert benchmark_pair(_PrivSlotMod(), _PrivSlotMod(), (torch.ones(4),), dtype="fp32", backend="cpu", warmup=0, iters=12)["ok"] is False

    class _InPlaceList(nn.Module):
        def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
            xs[0].add_(1)
            return xs[0]

    class _ReplaceList(nn.Module):
        def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
            xs[0] = xs[0] + 1
            return xs[0]

    r_ip_rep = benchmark_pair(_InPlaceList(), _ReplaceList(), ([torch.zeros(4)],), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_ip_rep["parity_passed"] is False and r_ip_rep["verdict"] == "PARITY_FAILED"

    class _PrevMutBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prev: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.prev is not None:
                self.prev.add_(100)
            x.add_(1)
            self.prev = x
            return x

    class _PrevMutCand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(1)
            return x

    r_pm = benchmark_pair(_PrevMutBase(), _PrevMutCand(), (torch.zeros(4),), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert (
        r_pm["parity_passed"] is False
        and r_pm["environment"]["delayed_mutation_detected"] is True
        and r_pm["environment"]["timing_phase_mutation_detected"] is False
    )

    class _DriftBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(x) if x.dtype == torch.float32 else torch.full_like(x, 0.15)

    class _DriftCand(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, 0.075)

    r_dr = benchmark_pair(_DriftBase(), _DriftCand(), (torch.ones(4),), dtype="bf16", backend="cpu", warmup=1, iters=12, rtol=0.0, atol=0.1)
    assert r_dr["parity_status"] == "PASSED_BASELINE_FP32_DRIFT" and r_dr["evidence_tier"] == "MEASURED_BASELINE_FP32_DRIFT"
    assert validate_bench_report(r_dr) == (True, "MEASURED_BASELINE_FP32_DRIFT", "baseline_low_vs_fp32_failed")

    assert _has_custom_copy_protocol(type("Box", (), {"__module__": "research", "__deepcopy__": lambda s, m: s})()) is True
    assert _compare_output_trees(np.array([1.0], dtype=np.longdouble), np.array([True], dtype=np.bool_), rtol=1e-2, atol=1e-2, require_dtype_match=False)["passed"] is False

    m_l = nn.Linear(4, 4)
    r_val = benchmark_pair(m_l, copy.deepcopy(m_l), (torch.ones(2, 4),), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert validate_bench_report(r_val)[0] is True
    t_zt = copy.deepcopy(r_val)
    t_zt["parity"]["rtol"] = 0.0
    t_zt["parity"]["atol"] = 0.0
    t_zt["parity"]["post_warmup_parity"]["max_abs_diff"] = 1.0
    assert validate_bench_report(t_zt)[0] is False
    t_bs = copy.deepcopy(r_val)
    alt = _paired_bootstrap_stats(t_bs["raw_samples_us"]["baseline"], t_bs["raw_samples_us"]["candidate"], n_resamples=500, rng_seed=7)
    t_bs["paired_comparison"].update(alt)
    t_bs["paired_comparison"]["delta_median_pct"] = alt["regression_pct"]
    assert validate_bench_report(t_bs)[0] is False

    pc_10, rf_10, rci_10 = _paired_bootstrap_stats_with_exact([100.0] * 12, [110.0] * 12, n_resamples=2000, rng_seed=0)
    dec_10 = _evaluate_bench_decision(
        check_parity=True, parity_ok=True, parity_status="PASSED", timing_valid=True,
        iters=12, ab_ba_balanced=True, n_balanced_blocks=6, target_isolation="ISOLATED_CLONE",
        max_regression_pct=10.0, regression_pct_raw=pc_10["regression_pct_raw"],
        speedup_ci95_x_raw=pc_10["speedup_ci95_x_raw"], regression_ci95_pct_raw=pc_10["regression_ci95_pct_raw"],
        conflicting_metrics=pc_10["conflicting_metrics"], sign_test_p=pc_10["block_sign_test_p"],
        sign_pos=pc_10["block_sign_pos"], sign_neg=pc_10["block_sign_neg"],
        regression_pct_frac=rf_10, regression_ci95_frac=rci_10,
    )
    assert dec_10["point_estimate_regression_ok"] is True and dec_10["regression_gate_status"] == "PASS"


def test_r8_hardening_five_areas():
    """Lock in Round 8 P0/P1/P2 audit closures across Areas 2-6 (non_gemm_solvers, megakernel, optimizer/reporting, hw_evidence/ptx_perf, bench)."""
    import copy
    import math
    import sys
    import types
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from proofline import GPU_PRESETS, ComputeDAG, OpNode
    import proofline.non_gemm_solvers as ngs
    import proofline.megakernel as mk
    import proofline.optimizer as opt
    import proofline.reporting as rep_mod
    import proofline.hw_evidence as hwe
    import proofline.ptx_perf as ptxp
    import proofline.bench as bmod

    h100 = GPU_PRESETS["h100"]

    # --- Area 2: non_gemm_solvers ---
    moe = ngs.solve_moe_grouped_gemm_schedule(
        num_experts=8, total_tokens=4096, top_k_experts=2, hidden_dim=4096, ffn_dim=14336, dtype="bf16", device=h100
    )
    sc = moe["strategy_comparison"]
    assert sc["persistent_grouped_gemm"]["est_effective_us"] <= sc["padded_batched_gemm"]["est_effective_us"] + 1e-3
    assert sc["persistent_grouped_gemm"]["est_effective_us"] <= sc["per_expert_loop"]["est_effective_us"] + 1e-3
    moe2 = ngs.solve_moe_grouped_gemm_schedule(
        num_experts=2, total_tokens=1024, top_k_experts=1, hidden_dim=1024, ffn_dim=2048, skew_factor=1.5, dtype="bf16", device=h100
    )
    assert moe2["best_schedule"]["schedule_kind"] == "persistent_grouped_gemm"
    fa = ngs.solve_attention_schedule(
        batch=1, num_q_heads=32, num_kv_heads=8, q_len=8192, kv_len=8192, head_dim=128, causal=True, dtype="bf16", device=h100
    )
    if (fa.get("best_schedule") or {}).get("schedule_kind") == "persistent_zigzag_causal":
        assert not any("reverse/zig-zag" in str(r).lower() for r in fa.get("recommendations", []))

    # --- Area 3: megakernel ---
    dag_mk = ComputeDAG(
        name="tiny_r8_mk",
        nodes=[
            OpNode(id=0, name="proj", kind="gemm", W_fwd=2 * 128 * 128 * 128, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=128 * 128 * 6, Q_bwd_store=0.0, Q_bwd_remat=0.0, Q_hk_fwd=128 * 128 * 4, parents=(), attrs={"M": 128, "N": 128, "K": 128}),
            OpNode(id=1, name="ln", kind="layernorm", W_fwd=5 * 128 * 128, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=128 * 128 * 4, Q_bwd_store=0.0, Q_bwd_remat=0.0, Q_hk_fwd=128 * 128 * 2, parents=(0,), attrs={"normalized_shape": (4, 32)}),
            OpNode(id=2, name="bn", kind="batchnorm2d", W_fwd=5 * 128 * 128, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=128 * 128 * 4, Q_bwd_store=0.0, Q_bwd_remat=0.0, Q_hk_fwd=128 * 128 * 2, parents=(1,)),
        ],
        dtype="bf16",
    )
    mk_res = mk.analyze_inter_kernel_boundaries(dag_mk, h100, dtype="bf16")
    assert mk_res["applicable"] is True
    assert mk_res["t_abs_floor_us_raw"] <= mk_res["t_megakernel_est_us_raw"] + 1e-9

    # --- Area 4: optimizer & reporting ---
    bad_mk_cert = {
        "applicable": True,
        "n_stages": 3,
        "t_abs_floor_us": 10.0,
        "t_megakernel_est_us": 20.0,
        "t_seq_graph_us": 40.0,
        "certified_megakernel_feasible": True,
        "certified_bounds_consistent": True,
        "certified_seq_bounds_consistent": True,
        "certified_speedup_vs_seq_graph_x": 99.0,
    }
    ev_mk = opt.evaluate_megakernel_certification(bad_mk_cert)
    assert ev_mk["certified"] is False and ev_mk["speedup_vs_seq_graph_x"] is None

    good_mk_cert = {**bad_mk_cert, "certified_speedup_vs_seq_graph_x": 2.0}
    ev_mk_ok = opt.evaluate_megakernel_certification(good_mk_cert)
    assert ev_mk_ok["certified"] is True and abs(ev_mk_ok["speedup_vs_seq_graph_x"] - 2.0) < 1e-6

    # --- Area 5: hw_evidence & ptx_perf ---
    bad_cache_v = {
        "kernel_name": "k_a",
        "arch": "sm_90",
        "compilation_hash": "h1",
        "spill_status": "SPILL_DETECTED",
        "triton_metadata": {"kernel_name": "k_other", "arch": "sm_90"},
    }
    st_c, err_c = hwe._derive_cache_variant_spill_status(bad_cache_v)
    assert st_c is None and err_c is not None
    assert hwe._check_sum_identity({"tot": 0.1, "ld": 0.0, "st": 0.0}, 0, "tot", "ld", "st", is_raw=True) is not None
    srep = hwe.parse_sass_dump("Function : foo\n/*0000*/ LDG.E.128.UNKNOWN R254, [R2] ;\n")
    assert srep["status"] == "parse_error"
    srep_p = hwe.parse_sass_dump("Function : foo\n/*0000*/ LDG.E.128 R4, [R2] ;\n/*0010*/ LDG.E.128.UNKNOWN R254, [R2] ;\n")
    assert srep_p["status"] == "ok" and srep_p["kernels"][0]["counts"]["rejected_ldg_statements"] == 1
    src_cf = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k_cf(x, flag):\n"
        "    if flag:\n        XBLOCK = 64\n"
        "    return x\n"
    )
    ast_r = ptxp.inspect_inductor_kernels(src_cf)
    assert ast_r["n_inspected_triton_kernels"] == 1
    assert "XBLOCK" not in ast_r["kernels"][0]["source_blocks"]
    assert ast_r["kernels"][0]["source_block_candidates"]["XBLOCK"] == [64]

    # --- Area 6: bench.py ---
    for std_name, m_std in [
        ("Linear", nn.Linear(8, 8)),
        ("Conv2d", nn.Conv2d(4, 4, 3, padding=1)),
        ("LayerNorm", nn.LayerNorm(8)),
        ("BatchNorm2d", nn.BatchNorm2d(4)),
        ("Dropout", nn.Dropout(0.5)),
        ("Embedding", nn.Embedding(16, 8)),
        ("MHA", nn.MultiheadAttention(8, 2, batch_first=True)),
    ]:
        _, iso_s = bmod._prepare_isolated_target(m_std, torch.device("cpu"), torch.float32, True)
        assert iso_s == "ISOLATED_CLONE", f"{std_name} failed isolation: {iso_s}"

    # P0-01: Baseline x.add_(0) vs Candidate y.add_(0)
    class P01Base(nn.Module):
        def forward(self, x, y):
            x.add_(0)
            return x + y

    class P01Cand(nn.Module):
        def forward(self, x, y):
            y.add_(0)
            return x + y

    r_p01 = bmod.benchmark_pair(P01Base(), P01Cand(), (torch.ones(4), torch.ones(4)), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_p01["ok"] is True and r_p01["parity_passed"] is False

    # P0-02: nonlocal write to external freevar rejected, local nested nonlocal allowed
    def make_nonlocal_mod():
        counter = 0

        class M(nn.Module):
            def forward(self, x):
                nonlocal counter
                counter += 1
                return x

        return M(), lambda: counter

    m_nl, get_cnt = make_nonlocal_mod()
    r_p02 = bmod.benchmark_pair(m_nl, nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_p02["ok"] is False and get_cnt() == 0

    class LocalNested(nn.Module):
        def forward(self, x):
            acc = 0.0

            def step(v):
                nonlocal acc
                acc += v

            step(1.0)
            return x + acc

    assert bmod._prepare_isolated_target(LocalNested(), torch.device("cpu"), torch.float32, True)[1] == "ISOLATED_CLONE"

    # P0-03 & P0-04: global class & user module rejected, stdlib math/F allowed
    class Shared:
        history = []

    class P03Mod(nn.Module):
        def forward(self, x):
            Shared.history.append(1)
            return x

    r_p03 = bmod.benchmark_pair(P03Mod(), nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_p03["ok"] is False and Shared.history == []

    user_mod = types.ModuleType("user_state_r8_test")
    user_mod.history = []
    sys.modules["user_state_r8_test"] = user_mod
    try:
        class P04Mod(nn.Module):
            def forward(self, x):
                user_mod.history.append(1)
                return x

        r_p04 = bmod.benchmark_pair(P04Mod(), nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
        assert r_p04["ok"] is False and user_mod.history == []
    finally:
        sys.modules.pop("user_state_r8_test", None)

    class SafeStdMod(nn.Module):
        def forward(self, x):
            return F.relu(x) * math.sqrt(2.0)

    assert bmod._prepare_isolated_target(SafeStdMod(), torch.device("cpu"), torch.float32, True)[1] == "ISOLATED_CLONE"

    # P0-05: @property leaking global state
    p05_hist = []

    class P05Mod(nn.Module):
        @property
        def factor(self):
            p05_hist.append(1)
            return 1.0

        def forward(self, x):
            return x * self.factor

    r_p05 = bmod.benchmark_pair(P05Mod(), nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_p05["ok"] is False and p05_hist == []

    # P0-06: custom container subclass rejected upfront
    class Batch(list):
        def __init__(self):
            super().__init__()
            self.scale = 1

    b_in = Batch()
    b_in.append(torch.ones(4))
    b_in.scale = 2
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (b_in,), dtype="fp32", backend="cpu", warmup=1, iters=2)

    # P0-07: non-registered tensor in workload fingerprint
    class P07Mod(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.cache = torch.ones(width)

        def forward(self, x):
            return x + self.cache.sum() * 0

    w1 = bmod.build_workload_identity(P07Mod(1024), torch.ones(4), dtype="fp32", eval_mode=True)
    w2 = bmod.build_workload_identity(P07Mod(4096), torch.ones(4), dtype="fp32", eval_mode=True)
    assert w1["baseline_param_digest"] != w2["baseline_param_digest"]

    # P0-08: global nn.Module forward hook refused
    p08_hist = []
    h_glob = torch.nn.modules.module.register_module_forward_hook(lambda m, a, o: p08_hist.append(1))
    try:
        r_p08 = bmod.benchmark_pair(nn.Identity(), nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
        assert r_p08["ok"] is False and p08_hist == []
    finally:
        h_glob.remove()

    # P1-01/02/03: StatefulInt, instance __deepcopy__, hook __deepcopy__
    ext_h = []

    class StatefulInt(int):
        def __deepcopy__(self, memo):
            ext_h.append("int")
            return self

    class MInt(nn.Module):
        def __init__(self):
            super().__init__()
            self.k = StatefulInt(2)

        def forward(self, x):
            return x

    assert bmod._prepare_isolated_target(MInt(), torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"
    assert ext_h == []

    m_inst = nn.Identity()
    m_inst.__deepcopy__ = lambda memo: (ext_h.append("inst"), nn.Identity())[1]
    assert bmod._prepare_isolated_target(m_inst, torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"
    assert ext_h == []

    class EvilHook:
        def __call__(self, m, a, o):
            return o

        def __deepcopy__(self, memo):
            ext_h.append("hook")
            return self

    m_hk = nn.Identity()
    m_hk.register_forward_hook(EvilHook())
    assert bmod._prepare_isolated_target(m_hk, torch.device("cpu"), torch.float32, True, allow_unisolated_module=True)[1] == "UNISOLATED_REFUSED_MUTATION"
    assert ext_h == []

    # P1-04: nn.Module primitive __slots__
    class SlotMod(nn.Module):
        __slots__ = ("scale",)

        def __init__(self):
            super().__init__()
            self.scale = 2

        def forward(self, x):
            return x * getattr(self, "scale", 1)

    sm_clone, iso_slot = bmod._prepare_isolated_target(SlotMod(), torch.device("cpu"), torch.float32, True)
    if iso_slot == "ISOLATED_CLONE":
        assert getattr(sm_clone, "scale", None) == 2

    # P1-05 & P1-06: unregistered submodule class state & eval_mode
    class HiddenBad(nn.Module):
        history = []

        def forward(self, x):
            self.history.append(1)
            return x

    class OuterBad(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = [HiddenBad()]

        def forward(self, x):
            return self.hidden[0](x)

    assert bmod._prepare_isolated_target(OuterBad(), torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"

    class OuterDrop(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Dropout(0.5)]

        def forward(self, x):
            return self.layers[0](x)

    od_orig = OuterDrop()
    od_clone, iso_od = bmod._prepare_isolated_target(od_orig, torch.device("cpu"), torch.float32, True)
    assert iso_od == "ISOLATED_CLONE" and od_clone.layers[0].training is False and od_orig.layers[0].training is True

    # P1-08: meta layout, shared storage, conj flag
    m_base = torch.empty(16, dtype=torch.float32, device="meta")
    m_x = m_base[:12].view(3, 4).T
    m_y = m_base[4:].view(3, 4)
    gen_m = torch.Generator().manual_seed(0)
    rx, ry = bmod._materialize_seeded_graph((m_x, m_y), torch.device("cpu"), torch.float32, gen_m)
    assert rx.shape == (4, 3) and rx.stride() == (1, 4)
    assert rx.untyped_storage().data_ptr() == ry.untyped_storage().data_ptr()
    m_c = torch.empty(3, 4, dtype=torch.complex64, device="meta").conj()
    rc = bmod._materialize_seeded_graph(m_c, torch.device("cpu"), torch.float32, gen_m)
    assert rc.is_conj() is True

    # P1-09: overlapping NumPy slices rejected
    arr = np.arange(16, dtype=np.float32)
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (torch.from_numpy(arr[:12]), torch.from_numpy(arr[4:])), dtype="fp32", backend="cpu", warmup=1, iters=2)

    # P1-10: detached/popped tensor mutated on subsequent call
    class PopBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.prev = None

        def forward(self, batch):
            self.prev = batch.pop()
            return torch.ones(2)

    class PopCand(nn.Module):
        def __init__(self):
            super().__init__()
            self.prev = None

        def forward(self, batch):
            if self.prev is not None:
                self.prev.add_(1.0)
            self.prev = batch.pop()
            return torch.ones(2)

    r_p10 = bmod.benchmark_pair(PopBase(), PopCand(), ([torch.ones(2)],), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert r_p10["ok"] is True and r_p10["parity_passed"] is False and r_p10["paired_comparison"]["timing_valid"] is False

    # P1-11 & P2-01: compound dict key with tensor
    ck_in = {(torch.tensor(1.0), "tag"): torch.ones(2)}
    assert bmod._contains_tensor(ck_in) is True
    assert bmod._freeze_to_cpu(ck_in).kind == "tensor_key_dict"

    # P1-12: complex modulus tolerance producer-validator closure
    c_ok = bmod._compare_output_trees(0j, 0.5 + 0.5j, rtol=0.0, atol=1.0, require_dtype_match=True, require_device_match=False)
    assert c_ok["passed"] is True
    assert bmod._validate_leaf_parity_record(c_ok, name="test", rtol=0.0, atol=1.0)[0] is True
    c_fail = bmod._compare_output_trees(0j, 0.8 + 0.8j, rtol=0.0, atol=1.0, require_dtype_match=True, require_device_match=False)
    assert c_fail["passed"] is False

    # P1-13, P1-14, P1-15, P1-16, P2-02..P2-12
    m_g = nn.Linear(4, 4)
    r_good = bmod.benchmark_pair(m_g, copy.deepcopy(m_g), torch.randn(2, 4), dtype="fp32", backend="cpu", warmup=1, iters=12)
    ok_g, tier_g, err_g = bmod.validate_bench_report(r_good)
    assert ok_g is True and tier_g == "MEASURED", err_g
    with pytest.raises(ValueError):
        bmod.validate_bench_report(r_good, expected_bootstrap_resamples=500)

    bad_p14a = {"passed": True, "has_nan_or_inf": False, "diff_overflow": False, "n_elements_compared": 1, "n_numeric_non_tensor_leaves": 0, "max_abs_diff": 0.0, "max_rel_diff": 0.0, "max_norm_violation": 0.75}
    assert bmod._validate_leaf_parity_record(bad_p14a, name="t", rtol=0.0, atol=1.0)[0] is False
    bad_p14b = {"passed": True, "has_nan_or_inf": False, "diff_overflow": False, "n_elements_compared": 1, "n_numeric_non_tensor_leaves": 0, "max_abs_diff": 1.0, "max_rel_diff": 1.0, "max_norm_violation": 0.5}
    assert bmod._validate_leaf_parity_record(bad_p14b, name="t", rtol=0.01, atol=0.0)[0] is False

    r_f15 = copy.deepcopy(r_good)
    r_f15["workload_identity"]["input_shape_digest"] = ""
    assert bmod.validate_bench_report(r_f15)[0] is False

    r_f16 = copy.deepcopy(r_good)
    r_f16["workload_identity"]["candidate_identity_kind"] = "callable_unbound"
    r_f16["workload_identity"]["candidate_structure_digest"] = None
    r_f16["workload_identity"]["candidate_param_count"] = None
    assert bmod.validate_bench_report(r_f16, require_workload_binding=False)[0] is False

    cyc = [torch.ones(1)]
    cyc.append(cyc)
    with pytest.raises(ValueError):
        bmod.build_workload_identity(nn.Identity(), cyc, dtype="fp32", eval_mode=True)

    wb1 = bmod.build_workload_identity(nn.Identity(), (torch.ones(2), b"fast"), dtype="fp32", eval_mode=True)
    wb2 = bmod.build_workload_identity(nn.Identity(), (torch.ones(2), b"slow"), dtype="fp32", eval_mode=True)
    assert wb1["input_shape_digest"] != wb2["input_shape_digest"]

    class TSub(tuple):
        pass

    assert bmod._is_strictly_immutable(TSub((1, 2))) is False
    assert bmod._safe_eq(0.0, -0.0) is False and bmod._safe_eq(float("nan"), float("nan")) is True
    assert bmod._safe_eq(np.array([0.0]), np.array([-0.0])) is False and bmod._safe_eq(np.array([np.nan]), np.array([np.nan])) is True
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), torch.ones(2), dtype="fp32", backend="cpu", label_baseline="", warmup=0, iters=1)
    r_f210 = copy.deepcopy(r_good)
    r_f210["environment"].update({"l2_flush_enabled": True, "l2_flush_bytes": 67108864, "cache_perturbation_status": "disabled"})
    assert bmod.validate_bench_report(r_f210)[0] is False
    assert math.isfinite(bmod._summarize_samples([1e308, 1e308])["mean_us_raw"])
    pb_big = bmod._paired_bootstrap_stats([1e308] * 12, [9e307] * 12)
    assert pb_big["block_sign_pos"] == 6 and pb_big["block_sign_ties"] == 0


def test_r9_hardening_all_areas(tmp_path: Path) -> None:
    """Lock in Round 9 P0/P1 hardening across non_gemm_solvers, megakernel, optimizer/reporting, hw_evidence/ptx_perf, and bench."""
    import collections
    import copy
    import math
    import typing
    import numpy as np
    import pytest
    import torch
    import torch.nn as nn

    from proofline import bench as bmod
    from proofline import hw_evidence as hw
    from proofline import megakernel as mk
    from proofline import non_gemm_solvers as ngs
    from proofline import optimizer as opt
    from proofline import ptx_perf as pp
    from proofline import reporting as rep_mod
    from proofline.devices import parse_device_spec

    H100_SXM5, _ = parse_device_spec("h100")

    # --- Area 2: non_gemm_solvers (R9 P1-01 huge/tiny Zipf skew, P2-01..P2-03) ---
    moe_huge = ngs.solve_moe_grouped_gemm_schedule(
        num_experts=8, total_tokens=1024, top_k_experts=2, hidden_dim=512, ffn_dim=1024,
        device=H100_SXM5, skew_factor=1e12,
    )
    assert moe_huge["best_schedule"]["schedule_kind"] == "persistent_grouped_gemm"
    moe_tiny = ngs.solve_moe_grouped_gemm_schedule(
        num_experts=8, total_tokens=1024, top_k_experts=2, hidden_dim=512, ffn_dim=1024,
        device=H100_SXM5, skew_factor=1.0 + 1e-12,
    )
    assert moe_tiny["best_schedule"]["schedule_kind"] == "persistent_grouped_gemm"
    fa_split = ngs.solve_attention_schedule(
        batch=1, num_q_heads=8, num_kv_heads=8, q_len=16, kv_len=8192, head_dim=128,
        device=H100_SXM5, causal=True,
    )
    assert all("reverse" not in c.lower() and "zig-zag" not in c.lower() for c in fa_split.get("caveats", []))
    with pytest.raises(ValueError):
        ngs.solve_attention_schedule(
            batch=1, num_q_heads=8, num_kv_heads=8, q_len=1, kv_len=1024, head_dim=128,
            device=H100_SXM5, mla_kv_lora_rank=0,
        )

    # --- Area 3: megakernel (R9 P1-01/02) ---
    from proofline.autodiff_bounds import dag_from_torch_module

    class TinySeq(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(64)
            self.lin = nn.Linear(64, 64)

        def forward(self, x):
            return self.lin(self.ln(x))

    dag_tiny = dag_from_torch_module(TinySeq(), torch.randn(2, 16, 64), dtype="bf16")
    partial_bp = {
        "status": "ok",
        "blueprint_complete": False,
        "kernels": [{"kernel_id": "k0", "op_ids": [0], "smem_bytes": 4096, "T_fused_est_us": 0.5}],
    }
    mk_partial = mk.analyze_inter_kernel_boundaries(
        dag_tiny, H100_SXM5, dtype="bf16", blueprint=partial_bp,
    )
    assert mk_partial["resource_wall"]["same_cta_concurrent_smem_source"] != "blueprint_verified_complete"

    # --- Area 4: optimizer & reporting (R9 P1-01..P1-09) ---
    assert opt._matches_serialized_ratio(0.0015, 0.0001, is_raw=False) is False
    assert opt._matches_serialized_ratio(0.0001, 0.0001, is_raw=False) is True
    bad_mk = {
        "applicable": True,
        "n_stages": 3,
        "certified_megakernel_bound": False,
        "megakernel_feasible": True,
        "t_seq_graph_us_raw": 10.0,
        "t_megakernel_est_us_raw": 5.0,
        "t_abs_floor_us_raw": 2.0,
        "t_seq_graph_us": 10.0,
        "t_megakernel_est_us": 5.0,
        "t_abs_floor_us": 2.0,
        "certified_speedup_vs_seq_graph_x": None,
        "has_nonzero_work": True,
    }
    mk_cert = opt.evaluate_megakernel_certification(bad_mk)
    assert mk_cert["certified"] is False and mk_cert["speedup_vs_seq_graph_x"] is None

    # Blueprint step certification: memory_budget_exceeded=True without budget -> inconsistent_budget_report!
    bp_incons = {
        "status": "ok",
        "T_unfused_est_us": 4.0,
        "T_fused_est_us": 2.0,
        "training_step_summary": {
            "t_step_unfused_us": 10.0,
            "t_step_fused_us": 5.0,
            "total_hbm_unfused_mb": 10.0,
            "total_hbm_fused_mb": 5.0,
            "saved_activations_planned_mb": 4.0,
            "saved_activations_unfused_mb": 8.0,
            "memory_budget_mb": None,
            "memory_budget_exceeded": True,
            "certified_step_speedup_x": 2.0,
        },
        "kernels": [{"kernel_id": "k0", "infeasible": False, "op_ids": [0]}],
        "backward_kernels": [{"kernel_id": "bk0", "infeasible": False, "op_ids": [0]}],
        "n_ops_unfused": 1,
    }
    bp_val = opt._validate_blueprint_completeness(bp_incons, include_backward=True, raw_dag_has_work=True)
    bp_cert = opt.evaluate_blueprint_step_certification(bp_incons, bp_val)
    assert bp_cert["certified"] is False and bp_cert["budget_status"] == "inconsistent_budget_report"

    # --- Area 5: hw_evidence & ptx_perf (R9 P0-01..P0-10, P1-01..P1-21) ---
    # P0-01: clean n_spills=0 cache variant derives CONFIRMED_ZERO_SPILL (not CONFLICTING)
    c_dir = tmp_path / "inductor_r9"
    c_sub = c_dir / "h01"
    c_sub.mkdir(parents=True)
    (c_sub / "k_clean.json").write_text(
        json.dumps({"name": "k_clean", "num_warps": 4, "num_stages": 2, "shared": 4096, "n_regs": 32, "n_spills": 0, "target": {"backend": "cuda", "arch": 90}}),
        encoding="utf-8",
    )
    c_res = hw.inspect_inductor_cache(c_dir)
    assert c_res["evidence"] == "COMPILED" and c_res["kernels"][0]["spill_evidence_status"] == "CONFIRMED_ZERO_SPILL"
    assert c_res["kernels"][0]["arch"] == "sm_90"

    # P0-08/P0-09/P1-12/P1-13/P1-15/P1-16: SASS strict grammar & section termination
    bad_sass_tail = "Function : k_tail\n/*0000*/ LDG.E.128 R4, [R2.64] ; UNTERMINATED_GARBAGE\n/*0010*/ EXIT ;\n"
    rs_tail = hw.parse_sass_dump(bad_sass_tail)
    assert rs_tail["kernels"][0]["counts"]["rejected_statements"] >= 1
    bad_sass_desc = "Function : k_desc\n/*0000*/ LDG.E.128 R4, desc[UR4][R2.64], desc[UR6] ;\n/*0010*/ EXIT ;\n"
    rs_desc = hw.parse_sass_dump(bad_sass_desc)
    assert rs_desc["kernels"][0]["counts"]["rejected_ldg_statements"] == 1
    bad_sass_sec = "Function : k_sec\n/*0000*/ EXIT ;\n.section .nv.info\n/*0010*/ LDL R4, [R2] ;\n"
    rs_sec = hw.parse_sass_dump(bad_sass_sec)
    assert rs_sec["kernels"][0]["has_local_mem_access"] is False
    bad_sass_ldgsts = "Function : k_ls\n/*0000*/ LDGSTS.E.128.64 [R0], [R2.64] ;\n/*0010*/ EXIT ;\n"
    rs_ls = hw.parse_sass_dump(bad_sass_ldgsts)
    assert rs_ls["kernels"][0]["counts"]["rejected_ldgsts_statements"] == 1
    bad_sass_gen = "Function : k_gen\n/*0000*/ MOV R1 THIS IS NOT AN INSTRUCTION ;\n/*0010*/ EXIT ;\n"
    rs_gen = hw.parse_sass_dump(bad_sass_gen)
    assert rs_gen["kernels"][0]["counts"]["rejected_statements"] >= 1

    # P1-05/P1-17/P1-19: dynamic async_compile.triton & conditional @triton.jit
    tr_dyn = tmp_path / "dyn_triton.py"
    tr_dyn.write_text(
        "import triton\nimport triton.language as tl\n"
        "if True:\n"
        "    @triton.jit\n"
        "    def cond_k(x_ptr, BLOCK: tl.constexpr):\n"
        "        tl.load(x_ptr + tl.arange(0, BLOCK))\n"
        "src_var = 'dynamic'\n"
        "async_compile.triton('dyn_k', src_var)\n",
        encoding="utf-8",
    )
    tr_insp = pp.inspect_inductor_kernels(tr_dyn)
    assert any(k["kernel"] == "cond_k" for k in tr_insp["kernels"])
    assert len(tr_insp.get("embedded_parse_errors", [])) >= 1

    # --- Area 6: bench.py (R9 P0-01..P0-07, P1-01..P1-14, P2-01..P2-10) ---
    # P0-01: same start address, different lengths NumPy slices rejected in BOTH orders
    arr_r9 = np.arange(16, dtype=np.float32)
    x_short = torch.from_numpy(arr_r9[:4])
    y_long = torch.from_numpy(arr_r9)
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (x_short, y_long), dtype="fp32", backend="cpu", warmup=1, iters=2)
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (y_long, x_short), dtype="fp32", backend="cpu", warmup=1, iters=2)

    # P0-02 & P0-03: compact history catches detached storage mutation AND historical list.clear()
    orig_budget = bmod._HISTORY_STRONG_BUDGET_BYTES
    bmod._HISTORY_STRONG_BUDGET_BYTES = 1024  # force compact history mode (projected 3x*calls >> 1024B)
    try:
        class DetachMutCand(nn.Module):
            def __init__(self):
                super().__init__()
                self.previous = None

            def forward(self, x):
                if self.previous is not None:
                    self.previous.add_(1.0)
                self.previous = x.detach()
                return x * 2.0

        class CleanDouble(nn.Module):
            def forward(self, x):
                return x * 2.0

        r_det = bmod.benchmark_pair(CleanDouble(), DetachMutCand(), torch.ones(32), dtype="fp32", backend="cpu", warmup=2, iters=4)
        assert r_det["ok"] is True
        assert r_det["environment"]["history_audit_mode"] == "compact_weakref_sha256"
        assert r_det["environment"]["delayed_mutation_detected"] is True
        assert r_det["paired_comparison"]["timing_valid"] is False
        assert r_det["evidence_tier"] != "MEASURED"

        class ListClearCand(nn.Module):
            def __init__(self):
                super().__init__()
                self.previous = None

            def forward(self, xs):
                if self.previous is not None:
                    self.previous.clear()
                self.previous = xs
                return xs[0] * 2.0

        class CleanListDouble(nn.Module):
            def forward(self, xs):
                return xs[0] * 2.0

        r_clr = bmod.benchmark_pair(CleanListDouble(), ListClearCand(), ([torch.ones(32)],), dtype="fp32", backend="cpu", warmup=2, iters=4)
        assert r_clr["ok"] is True
        assert r_clr["environment"]["history_audit_mode"] == "compact_weakref_sha256"
        assert r_clr["environment"]["delayed_mutation_detected"] is True
        assert r_clr["paired_comparison"]["timing_valid"] is False

        # Budget-exhausted retained container MUST fail closed (history_audit_complete=False, timing_valid=False) without crashing!
        bmod._HISTORY_STRONG_BUDGET_BYTES = 1
        r_unv = bmod.benchmark_pair(CleanListDouble(), ListClearCand(), ([torch.ones(32)],), dtype="fp32", backend="cpu", warmup=2, iters=4)
        assert r_unv["ok"] is True and r_unv["environment"]["history_audit_complete"] is False
        assert r_unv["paired_comparison"]["timing_valid"] is False

        # Clean model with list input under compact mode MUST STILL pass as verified!
        r_clean_compact = bmod.benchmark_pair(CleanListDouble(), CleanListDouble(), ([torch.ones(32)],), dtype="fp32", backend="cpu", warmup=1, iters=12)
        assert r_clean_compact["ok"] is True and r_clean_compact["environment"]["history_audit_complete"] is True
        assert r_clean_compact["paired_comparison"]["timing_valid"] is True and r_clean_compact["evidence_tier"] == "MEASURED"
    finally:
        bmod._HISTORY_STRONG_BUDGET_BYTES = orig_budget

    # P0-04: custom Helper class-level mutable state refused
    class LeakyHelper:
        history = []

        def record(self, x):
            self.history.append(x.shape)

    class HelperMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.helper = LeakyHelper()

        def forward(self, x):
            self.helper.record(x)
            return x

    r_hlp = bmod.benchmark_pair(HelperMod(), nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_hlp["ok"] is False and LeakyHelper.history == []

    # P0-05: type(self).calls += 1 refused
    class TypeSelfCounter(nn.Module):
        calls = 0

        def forward(self, x):
            type(self).calls += 1
            return x

    r_tsc = bmod.benchmark_pair(TypeSelfCounter(), nn.Identity(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_tsc["ok"] is False and TypeSelfCounter.calls == 0

    # P0-06 & P1-04: custom instance attrs on Tensor / OrderedDict rejected upfront
    t_attr = torch.ones(4)
    t_attr.scale = 3.0
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), t_attr, dtype="fp32", backend="cpu", warmup=1, iters=2)
    od_attr = collections.OrderedDict(x=torch.ones(4))
    od_attr.scale = 3.0
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), od_attr, dtype="fp32", backend="cpu", warmup=1, iters=2)

    # P0-07: unregistered submodule repeat reference topology [a, b, a] vs [a, b, b]
    class UnregOpsMod(nn.Module):
        def __init__(self, second_repeat: bool):
            super().__init__()
            a = nn.ReLU()
            b = nn.Sigmoid()
            self.ops = [a, b, b if second_repeat else a]

        def forward(self, x):
            for op in self.ops:
                x = op(x)
            return x

    w_aba = bmod.build_workload_identity(UnregOpsMod(False), torch.ones(4), dtype="fp32", eval_mode=True)
    w_abb = bmod.build_workload_identity(UnregOpsMod(True), torch.ones(4), dtype="fp32", eval_mode=True)
    assert w_aba["baseline_param_digest"] != w_abb["baseline_param_digest"]

    # P1-01 & P1-02: Parameter & requires_grad preserved + requires_grad_ mutation caught
    p_in = nn.Parameter(torch.ones(4), requires_grad=True)
    p_cloned = bmod._clone_graph((p_in,))[0]
    assert isinstance(p_cloned, nn.Parameter) and p_cloned.requires_grad is True
    w_param = bmod.build_workload_identity(nn.Identity(), p_in, dtype="fp32", eval_mode=True)
    w_plain = bmod.build_workload_identity(nn.Identity(), torch.ones(4), dtype="fp32", eval_mode=True)
    assert w_param["input_shape_digest"] != w_plain["input_shape_digest"]

    x_rg = torch.ones(4, requires_grad=False)
    snap_rg = bmod._snapshot_input_state(((x_rg,), {}))
    x_rg.requires_grad_(True)
    assert bmod._input_mutated(snap_rg, ((x_rg,), {})) is True

    # P1-03: custom NamedTuple __new__ rejected
    class EvilPair(tuple):
        __slots__ = ()
        _fields = ("x",)

        def __new__(cls, x):
            return tuple.__new__(cls, (x + 1,))

    with pytest.raises(ValueError):
        bmod.build_workload_identity(nn.Identity(), EvilPair(torch.ones(2)), dtype="fp32", eval_mode=True)

    # P1-05: shared deepcopy memo across non-container leaves
    class Box:
        def __init__(self, v):
            self.values = v

    sh_list = [1, 2]
    ba, bb = Box(sh_list), Box(sh_list)
    _, ca, cb = bmod._clone_graph((torch.ones(2), ba, bb))
    assert ca.values is cb.values and ca.values is not sh_list

    # P1-06: meta mixed-dtype shared storage preserved without cast
    m_st = torch.empty(16, dtype=torch.float32, device="meta")
    m_f32 = m_st[:4]
    m_i32 = m_st.view(torch.int32)[:4]
    gf, gi = bmod._materialize_seeded_graph((m_f32, m_i32), torch.device("cpu"), torch.float32, torch.Generator().manual_seed(0))
    assert gf.untyped_storage()._cdata == gi.untyped_storage()._cdata

    # P1-07 & P1-09: overridden named_modules NOT called before isolation; train() called once
    class VisitTrackMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.visits = 0
            self.transitions = 0
            self.lin = nn.Linear(4, 4)

        def named_modules(self, *args, **kwargs):
            self.visits += 1
            yield from super().named_modules(*args, **kwargs)

        def train(self, mode=True):
            self.transitions += 1
            return super().train(mode)

        def forward(self, x):
            return self.lin(x)

    vt = VisitTrackMod()
    _ = bmod.build_workload_identity(vt, torch.ones(2, 4), dtype="fp32", eval_mode=True)
    assert vt.visits == 0
    vt_clone, vt_iso = bmod._prepare_isolated_target(vt, torch.device("cpu"), torch.float32, True)
    assert vt_iso == "ISOLATED_CLONE" and vt.visits == 0 and vt.transitions == 0 and vt_clone.transitions == 1

    # P1-11 & P1-12: deque precision & recursive typed dict keys
    dq_fp16 = bmod._freeze_to_cpu((torch.ones(1), collections.deque([torch.tensor(1.0, dtype=torch.float16)])))
    assert bmod._all_float_leaves_are_fp32(dq_fp16) is False
    cmp_tk = bmod._compare_output_trees(
        bmod._freeze_to_cpu({(True,): torch.ones(1)}),
        bmod._freeze_to_cpu({(1,): torch.ones(1)}),
        rtol=1e-4, atol=1e-5, require_dtype_match=True, require_device_match=False,
    )
    assert cmp_tk["passed"] is False

    # P1-13/P1-14/P2-01/P2-04/P2-05/P2-06/P2-09/P2-10: validator & quantile & formatter
    m_v = nn.Linear(4, 4)
    r_v = bmod.benchmark_pair(m_v, copy.deepcopy(m_v), torch.randn(2, 4), dtype="fp32", backend="cpu", warmup=1, iters=12)
    r_mal_kind = copy.deepcopy(r_v)
    r_mal_kind["workload_identity"]["baseline_identity_kind"] = []
    assert bmod.validate_bench_report(r_mal_kind)[0] is False  # no TypeError!
    r_nl = copy.deepcopy(r_v)
    r_nl["workload_identity"]["input_shape_digest"] = r_v["workload_identity"]["input_shape_digest"] + "\n"
    assert bmod.validate_bench_report(r_nl)[0] is False
    r_lbl = copy.deepcopy(r_v)
    r_lbl["workload_identity"]["label_baseline"] = "other"
    assert bmod.validate_bench_report(r_lbl)[0] is False
    exp_bad_wl = copy.deepcopy(r_v["workload_identity"])
    exp_bad_wl["baseline_identity_kind"] = "callable_unbound"
    assert bmod.validate_bench_report(r_v, expected_workload=exp_bad_wl)[0] is False
    sub_s = math.nextafter(0.0, 1.0)
    assert bmod._quantile([sub_s, sub_s], 0.5) == sub_s
    r_ovf = copy.deepcopy(r_v)
    r_ovf["baseline_us"].update({"median_us": None, "median_us_raw": None, "mean_us": None, "mean_us_raw": None, "p95_us": None, "worst_us": None})
    assert "n/a" in bmod.format_bench_report(r_ovf)


def test_r10_hardening_all_areas(tmp_path: Path) -> None:
    """Lock in Round 10 P0/P1/P2 hardening across non_gemm_solvers, megakernel, optimizer/reporting, hw_evidence/ptx_perf, and bench."""
    import copy
    import fractions
    import json
    import math
    import pytest
    import torch
    import torch.nn as nn

    from proofline import bench as bmod
    from proofline import hw_evidence as hw
    from proofline import megakernel as mk
    from proofline import non_gemm_solvers as ngs
    from proofline import optimizer as opt
    from proofline import ptx_perf as pp
    from proofline import reporting as rep_mod
    from proofline.autodiff_bounds import dag_from_torch_module
    from proofline.devices import parse_device_spec

    H100_SXM5, _ = parse_device_spec("h100")

    # --- Area 2: non_gemm_solvers (R10 P1-01, P2-01..P2-03) ---
    moe_int = ngs.solve_moe_grouped_gemm_schedule(
        num_experts=8, total_tokens=1024, top_k_experts=2, hidden_dim=512, ffn_dim=1024,
        device=H100_SXM5, skew_factor=2,
    )
    moe_flt = ngs.solve_moe_grouped_gemm_schedule(
        num_experts=8, total_tokens=1024, top_k_experts=2, hidden_dim=512, ffn_dim=1024,
        device=H100_SXM5, skew_factor=2.0,
    )
    assert moe_int["best_schedule"]["est_effective_us"] == moe_flt["best_schedule"]["est_effective_us"]
    assert moe_int["routing_stats"]["imbalance_max_over_mean_x"] == moe_flt["routing_stats"]["imbalance_max_over_mean_x"]
    with pytest.raises(ValueError):
        ngs._safe_float(True, "flag")
    with pytest.raises(ValueError):
        ngs.solve_moe_grouped_gemm_schedule(
            num_experts=8, total_tokens=10**309, top_k_experts=2, hidden_dim=512, ffn_dim=1024,
            device=H100_SXM5,
        )
    fa_empty = ngs.solve_attention_schedule(
        batch=1, num_q_heads=8, num_kv_heads=8, q_len=512, kv_len=64, head_dim=128,
        device=H100_SXM5, causal=True,
    )
    assert fa_empty["best_schedule"]["cta_count"] >= fa_empty["best_schedule"]["active_non_empty_ctas"]
    assert "empty_q_zero_fill_ctas" in fa_empty["best_schedule"] and "stage2_merge_launched_ctas" in fa_empty["best_schedule"]

    # --- Area 3: megakernel (R10 P1-01, P2-01..P2-06) ---
    class TinyLN(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm((4, 16))
            self.lin = nn.Linear(16, 16)

        def forward(self, x):
            return self.lin(self.ln(x))

    dag_ln = dag_from_torch_module(TinyLN(), torch.randn(2, 4, 16), dtype="bf16")
    # Partial/infeasible blueprint must NEVER claim blueprint_verified_complete even if it covers subset of ops
    bad_bp_inc = {
        "status": "ok",
        "is_complete_dag": False,
        "partial_opportunities_only": True,
        "feasible": True,
        "kernels": [{"kernel_id": "k0", "op_ids": [0], "smem_bytes": 4096, "regs_per_thread": 64, "infeasible": False}],
    }
    mk_inc = mk.analyze_inter_kernel_boundaries(dag_ln, H100_SXM5, dtype="bf16", blueprint=bad_bp_inc)
    assert mk_inc["resource_wall"]["same_cta_concurrent_smem_source"] != "blueprint_verified_complete"
    assert mk_inc["resource_wall"]["same_cta_concurrent_smem_source"] != "blueprint_verified_partial"
    assert all("overlapped_visual_us" in st for st in mk_inc["timeline_stages"])

    # --- Area 4: optimizer & reporting (R10 P1-01..P1-09, P2-01..P2-18) ---
    assert opt._budget_tol_mb(1e-6) < 1e-6
    # Missing n_ops_unfused with kernels=[] fails closed in standalone inference
    bp_empty_no_nops = {"status": "ok", "kernels": [], "T_unfused_est_us": 0.0, "T_fused_est_us": 0.0}
    bv_empty = opt._validate_blueprint_completeness(
        bp_empty_no_nops,
        include_backward=False,
        raw_dag_has_work=opt._infer_blueprint_has_work_standalone(bp_empty_no_nops),
    )
    assert bv_empty["manifest_complete"] is False
    # Conflicting nested vs top-level certified_step_speedup_x revokes certification
    bp_conf = {
        "status": "ok",
        "T_unfused_est_us": 4.0,
        "T_fused_est_us": 2.0,
        "certified_step_speedup_x": 9.99,
        "training_step_summary": {
            "t_step_unfused_us": 10.0,
            "t_step_fused_us": 5.0,
            "total_hbm_unfused_mb": 10.0,
            "total_hbm_fused_mb": 5.0,
            "saved_activations_planned_mb": 4.0,
            "saved_activations_unfused_mb": 8.0,
            "memory_budget_mb": 16.0,
            "memory_budget_exceeded": False,
            "certified_step_speedup_x": 2.0,
        },
        "kernels": [{"kernel_id": "k0", "infeasible": False, "op_ids": [0]}],
        "backward_kernels": [{"kernel_id": "bk0", "infeasible": False, "op_ids": [0]}],
        "n_ops_unfused": 1,
    }
    bv_conf = opt._validate_blueprint_completeness(bp_conf, include_backward=True, raw_dag_has_work=True)
    bc_conf = opt.evaluate_blueprint_step_certification(bp_conf, bv_conf)
    assert bc_conf["certified"] is False
    # megakernel_feasible=False blocks certification
    mk_infeas = {
        "applicable": True,
        "n_stages": 3,
        "certified_megakernel_bound": True,
        "megakernel_feasible": False,
        "t_seq_graph_us_raw": 10.0,
        "t_megakernel_est_us_raw": 5.0,
        "t_abs_floor_us_raw": 2.0,
        "t_seq_graph_us": 10.0,
        "t_megakernel_est_us": 5.0,
        "t_abs_floor_us": 2.0,
        "certified_speedup_vs_seq_graph_x": 2.0,
        "has_nonzero_work": True,
    }
    assert opt.evaluate_megakernel_certification(mk_infeas)["certified"] is False
    # Subnormal _safe_tflops + huge-int diff_reports + huge/tiny _format_gate_pair_consistent
    sub_f = math.nextafter(0.0, 1.0)
    assert rep_mod._safe_tflops(sub_f, sub_f) == pytest.approx(1e-6, rel=1e-9)
    d_big = rep_mod.diff_reports(
        {"t_star_us": 10.0, "summary": {"t_star_us": 10.0}, "bytes_total": 10**400},
        {"t_star_us": 10.0, "summary": {"t_star_us": 10.0}, "bytes_total": 10**400 + 1},
    )
    assert isinstance(d_big, dict)
    s_reg, s_lim, s_op = rep_mod._format_gate_pair_consistent(
        1e-20, 2e-20,
        reg_frac=fractions.Fraction(1, 10**20),
        lim_frac=fractions.Fraction(2, 10**20),
        exact_cmp="<",
        gate_passed=True,
    )
    assert s_reg != s_lim and "1.0000e-20%" in s_reg and "2.0000e-20%" in s_lim and s_op == ""

    # --- Area 5: hw_evidence & ptx_perf (R10 P0-01..P0-11, P1-01..P1-17) ---
    # NCU P0-01/02/03/04 + P1-06/07/08/09/10
    ncu_none_cov = {
        "status": "ok",
        "evidence": "MEASURED",
        "kernels": [{
            "kernel": "k0",
            "launch_id": "1",
            "smem_bank_conflicts_coverage": "none",
            "smem_bank_conflicts_ld": 0.0,
            "smem_bank_conflicts_st": 0.0,
            "smem_requests_total": 100.0,
        }],
    }
    rec_ncu_none = hw.reconcile_hardware_evidence({}, ncu_csv=ncu_none_cov)
    assert rec_ncu_none["evidence_tiers"]["ncu_hardware_counters"] != "MEASURED"

    ncu_zero_req_wf = {
        "status": "ok",
        "evidence": "MEASURED",
        "kernels": [{
            "kernel": "k0",
            "launch_id": "1",
            "smem_bank_conflicts_coverage": "complete",
            "smem_requests_total": 0.0,
            "smem_ld_wavefronts": 10.0,
            "smem_bank_conflicts_ld": 0.0,
            "smem_bank_conflicts_st": 0.0,
            "smem_bank_conflicts_total": 0.0,
        }],
    }
    assert hw.reconcile_hardware_evidence({}, ncu_csv=ncu_zero_req_wf)["evidence_tiers"]["ncu_hardware_counters"] != "MEASURED"

    ncu_amb_incons = {
        "status": "ok",
        "evidence": "MEASURED",
        "identity_ambiguous": True,
        "identity_ambiguous_segments": [],
        "identity_ambiguous_kernels": ["k0"],
        "kernels": [{"kernel": "k0", "launch_id": "1", "sm_throughput_pct": 50.0}],
    }
    assert hw.reconcile_hardware_evidence({}, ncu_csv=ncu_amb_incons)["evidence_tiers"]["ncu_hardware_counters"] != "MEASURED"

    # Extra CSV column fails closed
    bad_csv = '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","k0","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","50.0","EXTRA_COL"\n'
    parsed_bad_csv = hw.parse_ncu_csv(bad_csv)
    assert parsed_bad_csv["status"] == "parse_error"

    # Huge launch_id int vs str canonical equality in dedup
    huge_id = 10**100
    assert hw._canonical_launch_id_key(huge_id) == hw._canonical_launch_id_key(str(huge_id))

    # SASS P0-05/06/07/08 + P1-11/12/13/14 + P2-06/08/10
    sass_unknown = "Function : k_unk\n/*0000*/ LDG.E.128 R4, [R2.64] ;\n/*0010*/ UNKNOWN_A R1, R2 ;\n/*0020*/ UNKNOWN_B R3, R4 ;\n/*0030*/ EXIT ;\n"
    rs_unk = hw.parse_sass_dump(sass_unknown)
    assert rs_unk["kernels"][0]["counts"]["unknown_opcode_count"] == 2
    assert rs_unk["kernels"][0]["ldg_vector_128_plus_pct_min"] < rs_unk["kernels"][0]["ldg_vector_128_plus_pct_max"]
    assert rs_unk["kernels"][0]["has_tensor_core_mma"] is None

    sass_nosemi = "Function : k_ns\n/*0000*/ LDG.E.128 R4, [R2.64]\n/*0010*/ EXIT ;\n"
    assert hw.parse_sass_dump(sass_nosemi)["kernels"][0]["counts"]["rejected_statements"] >= 1

    sass_tma_bad = "Function : k_tma\n/*0000*/ UTMALDG.NOT_A_REAL_MODIFIER [UR4], desc[UR6][R0] ;\n/*0010*/ EXIT ;\n"
    assert hw.parse_sass_dump(sass_tma_bad)["kernels"][0]["counts"]["rejected_tma_load_statements"] == 1

    sass_addr_bad = "Function : k_addr\n/*0000*/ LDG.E.128 R4, [R8].THIS_IS_INVALID ;\n/*0010*/ EXIT ;\n"
    assert hw.parse_sass_dump(sass_addr_bad)["kernels"][0]["counts"]["rejected_ldg_statements"] == 1

    sass_unclosed = "Function : k_cmt\n/*0000*/ EXIT ;\n/* unclosed comment UTMALDG.2D ...\n"
    rs_unc = hw.parse_sass_dump(sass_unclosed)
    assert rs_unc["kernels"][0]["has_async_global_loads"] is None and rs_unc["kernels"][0]["has_async_copy_or_tma"] is None

    sass_zero_op = "Function : k_zop\n/*0000*/ MEMBAR R1 THIS IS NOT AN INSTRUCTION ;\n/*0010*/ MOV R1 ;\n/*0020*/ EXIT ;\n"
    assert hw.parse_sass_dump(sass_zero_op)["kernels"][0]["counts"]["rejected_statements"] >= 2

    sass_stgsts_bad = "Function : k_stgs\n/*0000*/ STGSTS.BOGUS.128.64 [R0], [R2.64] ;\n/*0010*/ EXIT ;\n"
    rs_stgs = hw.parse_sass_dump(sass_stgsts_bad)
    assert rs_stgs["kernels"][0]["counts"]["rejected_statements"] == 1 and rs_stgs["kernels"][0]["counts"]["total_instructions"] == 1

    sass_imm_stg = "Function : k_imm\n/*0000*/ STG.E.128 [R2.64], 0x1 ;\n/*0010*/ EXIT ;\n"
    assert hw.parse_sass_dump(sass_imm_stg)["kernels"][0]["counts"]["rejected_stg_statements"] == 1

    sass_ldsm_bad = "Function : k_ldsm\n/*0000*/ LDSM.16.M88.X8 R4, [R2] ;\n/*0010*/ EXIT ;\n"
    assert hw.parse_sass_dump(sass_ldsm_bad)["kernels"][0]["counts"]["rejected_statements"] >= 1

    # Cache / ptxas / Triton AST P0-09/10/11 + P1-01..P1-05 + P1-15/16/17
    # Cache status="partial" + parse_errors cannot confirm zero spill
    rec_cache_part = hw.reconcile_hardware_evidence(
        {},
        target_kernel_name="k0",
        inductor_cache={
            "status": "partial",
            "evidence": "COMPILED",
            "parse_errors": ["truncated"],
            "kernels": [{
                "kernel_name": "k0",
                "arch": "sm_90",
                "compiled_regs": 64,
                "spill_evidence_status": "CONFIRMED_ZERO_SPILL",
                "spill_store_bytes": 0,
                "spill_load_bytes": 0,
            }],
        },
    )
    assert all(
        c.get("status") != "CONFIRMED"
        for c in rec_cache_part.get("reconciliation_checks", [])
        if c.get("check") == "register_spills"
    )

    # Standalone ptxas with only has_register_spill=True enters conflict gate (R10 P0-10)
    rec_ptx_flag = hw.reconcile_hardware_evidence(
        {"registers_per_thread": 64},
        target_kernel_name="k0",
        ptxas_log={
            "status": "ok",
            "evidence": "COMPILED",
            "kernels": [{"kernel": "k0", "has_register_spill": True}],
        },
    )
    assert rec_ptx_flag["evidence_tiers"]["ptxas_log"] == "COMPILED"
    assert any(
        c.get("check") == "register_spills" and c.get("status") in ("WARN", "CONFLICTING", "REFUTED")
        for c in rec_ptx_flag.get("reconciliation_checks", [])
    )

    # Triton AST: dict unpack ordering, module-level for loop, dynamic kernel name
    tr_r10 = tmp_path / "r10_triton.py"
    tr_r10.write_text(
        "import triton\nimport triton.language as tl\n"
        "for _ in range(1):\n"
        "    @triton.jit\n"
        "    def loop_k(x_ptr, BLOCK: tl.constexpr):\n"
        "        tl.load(x_ptr + tl.arange(0, BLOCK))\n"
        "kname = 'dyn_name'\n"
        "async_compile.triton(kname, 'def k(): pass')\n",
        encoding="utf-8",
    )
    tr_r10_res = pp.inspect_inductor_kernels(tr_r10)
    assert any(k["kernel"] == "loop_k" for k in tr_r10_res["kernels"])
    assert len(tr_r10_res.get("embedded_parse_errors", [])) >= 1

    # --- Area 6: bench.py (R10 P0-01..P0-06, P1-01..P1-14, P2-01..P2-10) ---
    # P0-01: input leaf with mutable class state & custom __eq__ rejected
    class EvilInputCfg:
        history: list[int] = []

        def __init__(self, v: int):
            self.v = v

        def __eq__(self, other: object) -> bool:
            return True

    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (torch.ones(2), EvilInputCfg(1)), dtype="fp32", backend="cpu", warmup=1, iters=2)

    # P0-02: callable FunctionType input rejected
    def cb_fn(z):
        return z

    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (torch.ones(2), cb_fn), dtype="fp32", backend="cpu", warmup=1, iters=2)

    # P0-03: dunder __len__ mutating type(self).counter refused
    class DunderMutHelper:
        counter = 0

        def __len__(self) -> int:
            type(self).counter += 1
            return 1

    class DunderMutMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.h = DunderMutHelper()

        def forward(self, x):
            _ = len(self.h)
            return x

    r_dunder = bmod.benchmark_pair(DunderMutMod(), nn.Identity(), torch.ones(2), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_dunder["ok"] is False and DunderMutHelper.counter == 0

    # P0-04: cross-function helper mutating class attr via passed type(self) refused
    def _inc_cls(cls_obj):
        cls_obj.hits += 1

    class SplitMutMod(nn.Module):
        hits = 0

        def forward(self, x):
            _inc_cls(type(self))
            return x

    r_split = bmod.benchmark_pair(SplitMutMod(), nn.Identity(), torch.ones(2), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_split["ok"] is False and SplitMutMod.hits == 0

    # P0-05: candidate adding custom attr to input tensor caught as asymmetric mutation
    class AddAttrCand(nn.Module):
        def forward(self, x):
            x.cached_tag = 123
            return x

    r_tattr = bmod.benchmark_pair(nn.Identity(), AddAttrCand(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_tattr["ok"] is True and r_tattr["parity_passed"] is False

    # P0-06: shared mutable non-tensor container between module and input refused
    shared_cache: list[int] = [1]

    class SharedCacheMod(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = c

        def forward(self, x, buf):
            return x

    r_shc = bmod.benchmark_pair(
        SharedCacheMod(shared_cache), SharedCacheMod([1]), (torch.ones(2), shared_cache), dtype="fp32", backend="cpu", warmup=1, iters=2
    )
    assert r_shc["ok"] is False

    # P1-01: sibling views preserve shared _version after _clone_graph
    base_v = torch.arange(8, dtype=torch.float32)
    va, vb = base_v[:4], base_v[4:]
    cva, cvb = bmod._clone_graph((va, vb))
    v_before = cvb._version
    cva.add_(1.0)
    assert cvb._version != v_before

    # P1-02: compact history catches mutate-then-release (`self.prev.add_(1); self.prev = None`)
    orig_b_r10 = bmod._HISTORY_STRONG_BUDGET_BYTES
    bmod._HISTORY_STRONG_BUDGET_BYTES = 4096
    try:
        class MutReleaseCand(nn.Module):
            def __init__(self):
                super().__init__()
                self.prev = None

            def forward(self, x):
                if self.prev is not None:
                    self.prev.add_(1.0)
                    self.prev = None
                else:
                    self.prev = x.detach()
                return x * 2.0

        class CleanMul2(nn.Module):
            def forward(self, x):
                return x * 2.0

        r_mr = bmod.benchmark_pair(CleanMul2(), MutReleaseCand(), torch.ones(128), dtype="fp32", backend="cpu", warmup=2, iters=4)
        assert r_mr["ok"] is True
        assert r_mr["environment"]["history_audit_mode"] == "compact_weakref_sha256"
        assert r_mr["environment"]["delayed_mutation_detected"] is True
        assert r_mr["paired_comparison"]["timing_valid"] is False
    finally:
        bmod._HISTORY_STRONG_BUDGET_BYTES = orig_b_r10

    # P1-03: popped container mutated inside candidate caught as divergent side effect
    class PopOnlyBase(nn.Module):
        def forward(self, outer):
            _ = outer.pop()
            return torch.ones(2)

    class PopMutCand(nn.Module):
        def forward(self, outer):
            inner = outer.pop()
            inner.append(999)
            return torch.ones(2)

    r_popm = bmod.benchmark_pair(PopOnlyBase(), PopMutCand(), ([[torch.ones(2)]],), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_popm["ok"] is True and r_popm["parity_passed"] is False

    # P1-04/06: non-tensor bytearray payload counted in strong history budget
    big_ba = bytearray(1024 * 1024)
    assert bmod._estimate_strong_history_entry_bytes((torch.ones(2), big_ba)) >= 1024 * 1024

    # P1-07: DAG shared submodule calls train() once
    class CountTrainLeaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.train_calls = 0

        def train(self, mode=True):
            self.train_calls += 1
            return super().train(mode)

        def forward(self, x):
            return x

    class DagShareMod(nn.Module):
        def __init__(self, leaf: nn.Module):
            super().__init__()
            self.a = nn.Sequential(leaf)
            self.b = nn.Sequential(leaf)

        def forward(self, x):
            return self.a(x) + self.b(x)

    dag_m_clone, dag_iso = bmod._prepare_isolated_target(DagShareMod(CountTrainLeaf()), torch.device("cpu"), torch.float32, True)
    assert dag_iso == "ISOLATED_CLONE" and dag_m_clone.a[0] is dag_m_clone.b[0] and dag_m_clone.a[0].train_calls == 1

    # P1-08/09: custom __getattribute__ and dict.items() not invoked before isolation
    class TrapAttrMod(nn.Module):
        def __init__(self):
            super().__init__()
            object.__setattr__(self, "trapped", 0)

        def __getattribute__(self, name):
            if name == "extra":
                object.__setattr__(self, "trapped", object.__getattribute__(self, "trapped") + 1)
            return super().__getattribute__(name)

        def forward(self, x):
            return x

    tm = TrapAttrMod()
    _ = bmod.build_workload_identity(tm, torch.ones(2), dtype="fp32", eval_mode=True)
    assert object.__getattribute__(tm, "trapped") == 0

    # P1-10: buffer carrying custom attr refused
    class BufAttrMod(nn.Module):
        def __init__(self):
            super().__init__()
            b = torch.ones(2)
            b.scale = 2.0
            self.register_buffer("b", b)

        def forward(self, x):
            return x + self.b

    assert bmod._prepare_isolated_target(BufAttrMod(), torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"

    # P1-11/12: distinct custom leaf attrs & distinct list lengths produce distinct digests
    class PlainCfg:
        def __init__(self, n: int):
            self.n = n

    w_c1 = bmod.build_workload_identity(nn.Identity(), (torch.ones(2), PlainCfg(1)), dtype="fp32", eval_mode=True)
    w_c2 = bmod.build_workload_identity(nn.Identity(), (torch.ones(2), PlainCfg(1000)), dtype="fp32", eval_mode=True)
    assert w_c1["input_shape_digest"] != w_c2["input_shape_digest"]

    class ListAttrMod(nn.Module):
        def __init__(self, vals):
            super().__init__()
            self.vals = vals

        def forward(self, x):
            return x

    w_l1 = bmod.build_workload_identity(ListAttrMod([1]), torch.ones(2), dtype="fp32", eval_mode=True)
    w_l2 = bmod.build_workload_identity(ListAttrMod([1] * 100), torch.ones(2), dtype="fp32", eval_mode=True)
    assert w_l1["baseline_param_digest"] != w_l2["baseline_param_digest"]

    # P1-13/14 & P2-02/03/05/06/07/08/09: validator, _gpu_devices_match, _quantile
    assert bmod._gpu_devices_match("cuda", "cuda") is False
    assert bmod._gpu_devices_match("NVIDIA H100 80GB", "H100") is True
    assert bmod._gpu_devices_match("NVIDIA H100 80GB HBM3", "H100") is False
    u_sub = math.nextafter(0.0, 1.0)
    assert bmod._quantile([u_sub, 2 * u_sub], 0.5) == 2 * u_sub

    m_ok = nn.Linear(4, 4)
    r_ok = bmod.benchmark_pair(m_ok, copy.deepcopy(m_ok), torch.randn(2, 4), dtype="fp32", backend="cpu", warmup=1, iters=12)
    assert bmod.validate_bench_report(r_ok)[0] is True

    r_no_hac = copy.deepcopy(r_ok)
    del r_no_hac["environment"]["history_audit_complete"]
    assert bmod.validate_bench_report(r_no_hac)[0] is False

    r_bad_scope = copy.deepcopy(r_ok)
    r_bad_scope["workload_identity"]["workload_match_scope"] = "tampered"
    assert bmod.validate_bench_report(r_bad_scope)[0] is False

    r_bad_l2 = copy.deepcopy(r_ok)
    r_bad_l2["environment"]["l2_cache_bytes_hw"] = 10**400
    assert bmod.validate_bench_report(r_bad_l2)[0] is False

    r_bad_ci = copy.deepcopy(r_ok)
    r_bad_ci["paired_comparison"]["delta_median_ci95_us"] = [0.05, -0.05]
    assert bmod.validate_bench_report(r_bad_ci)[0] is False

    r_bad_stat = copy.deepcopy(r_ok)
    r_bad_stat["paired_comparison"]["median_null_finite_sample_type1_guaranteed"] = True
    assert bmod.validate_bench_report(r_bad_stat)[0] is False

    r_bad_heur = copy.deepcopy(r_ok)
    r_bad_heur["environment"]["drain_audit_is_heuristic"] = False
    assert bmod.validate_bench_report(r_bad_heur)[0] is False


# ---------------------------------------------------------------------------
# Round 11 Module-Level Helper Classes (closure-free for strong isolation tests)
# ---------------------------------------------------------------------------

import collections as _r11_collections
from typing import NamedTuple as _R11NTBase


class _R11PlainConfig:
    """Ordinary pure-Python config class with default `object.__eq__` and internal mutable list."""

    def __init__(self, scale: int = 1) -> None:
        self.scale = scale
        self.items = [10, 20]


_R11NamedPair = _r11_collections.namedtuple("_R11NamedPair", ["x", "scale"])


class _R11TypedPair(_R11NTBase):
    x: torch.Tensor
    scale: int = 2


class _R11ConfigConsumerMod(nn.Module):
    def forward(self, cfg, x: torch.Tensor) -> torch.Tensor:
        return x * float(cfg.scale)


class _R11PairConsumerMod(nn.Module):
    def forward(self, pair) -> torch.Tensor:
        return pair.x * float(pair.scale)


class _R11TagAttrMod(nn.Module):
    def __init__(self, tag_val: float) -> None:
        super().__init__()
        self.tag_val = float(tag_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x.tag = torch.tensor([self.tag_val], device=x.device, dtype=x.dtype)
        return x + 1.0


class _R11DelayedTagMutMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prev: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.prev:
            self.prev[0].tag.add_(1.0)
        x.tag = torch.tensor([1.0], device=x.device, dtype=x.dtype)
        self.prev.append(x)
        return x + 1.0


class _R11DynamicHookTrainMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.register_forward_hook(lambda m, inp, out: out)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class _R11SharedTrainLeaf(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.train_calls = 0

    def train(self, mode: bool = True):
        self.train_calls += 1
        return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0


class _R11OverridingParent(nn.Module):
    def __init__(self, child: nn.Module) -> None:
        super().__init__()
        self.child = child

    def train(self, mode: bool = True):
        return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.child(x)


class _R11MultiParentRoot(nn.Module):
    def __init__(self, a: nn.Module, b: nn.Module) -> None:
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a(x) + self.b(x)


class _R11SingleParentRoot(nn.Module):
    def __init__(self, s: nn.Module, a: nn.Module) -> None:
        super().__init__()
        self.s = s
        self.a = a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.s(x) + self.a(x)


class _R11HugeCfgMod(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=False)
        self.cfg = cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class _R11MixedCfgMod(nn.Module):
    def __init__(self, gain: int) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=False)
        self.cfg = {"gain": gain, "table": self.lin.weight}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) * float(self.cfg["gain"])


class _R11FnBox:
    def __init__(self, cb) -> None:
        self.cb = cb


class _R11PropDict:
    @property
    def __dict__(self):
        raise AssertionError("__dict__ property getter must NEVER be invoked statically")


class _R11BadIterList(list):
    def __iter__(self):
        raise AssertionError("subclass __iter__ must NEVER be invoked before isolation")


def test_r11_hardening_all_areas(tmp_path: Path):
    """Comprehensive Round 11 regression suite across Areas 2–6 including Astra's 4 mandatory bench invariants."""
    import copy
    from fractions import Fraction
    from proofline import bench as bmod
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import non_gemm_solvers as ngs
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptxmod
    from proofline import reporting as repmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU, GPU_PRESETS

    dev_h100 = GPU_PRESETS["h100"]

    # ---- Area 2: non_gemm_solvers.py (P1-01, P2-01..P2-03) ----
    # P1-01: huge causal sequence length finishes in milliseconds without B&B blowup
    fa_huge = ngs.solve_attention_schedule(
        batch=1,
        num_q_heads=1,
        num_kv_heads=1,
        q_len=2**105,
        kv_len=2**105,
        head_dim=64,
        device=dev_h100,
        dtype="bf16",
        causal=True,
    )
    assert fa_huge["best_schedule"] is not None
    assert fa_huge["best_schedule"]["est_effective_us"] > 0.0

    # P2-01/02: extreme exponents raise ValueError cleanly instead of OverflowError
    with pytest.raises(ValueError):
        ngs.solve_attention_schedule(
            batch=10**307,
            num_q_heads=1,
            num_kv_heads=1,
            q_len=64,
            kv_len=64,
            head_dim=64,
            device=dev_h100,
            dtype="bf16",
        )
    with pytest.raises(ValueError):
        ngs.solve_moe_grouped_gemm_schedule(
            total_tokens=10**307,
            hidden_dim=128,
            ffn_dim=256,
            num_experts=4,
            top_k_experts=1,
            device=dev_h100,
            dtype="bf16",
        )

    # P2-03: massive expert count + huge power-of-two skew resolves fast & exact
    c_one, _ = ngs._build_routing_counts(8192, 1, 1, None, float(2**100))
    assert c_one[0] == 1 and sum(c_one) == 1
    c_dom, _ = ngs._build_routing_counts(8192, 5, 1, None, float(2**100))
    assert c_dom[0] == 5 and sum(c_dom) == 5

    # ---- Area 3: megakernel.py (P1-01, P1-02, P2-01..P2-06) ----
    # P2-02: 1D LayerNorm with matching normalized_shape -> 1 CTA; <2 stages unified schema
    ln1d_node = OpNode(
        id=0,
        name="aten.native_layer_norm.default",
        kind="norm",
        W_fwd=4096 * 8,
        W_bwd_dx=0.0,
        W_bwd_dw=0.0,
        Q_fwd=4096 * 8,
        Q_bwd_store=0.0,
        Q_bwd_remat=0.0,
        parents=(),
        attrs={"out_shape": (4096,), "normalized_shape": (4096,)},
    )
    dag_ln1d = ComputeDAG(name="LN1D_R11", dtype="fp32", nodes=[ln1d_node])
    mk_1stage = mkmod.analyze_inter_kernel_boundaries(dag_ln1d, dev_h100, dtype="fp32")
    assert mk_1stage["megakernel_feasible"] is False
    assert mk_1stage["edge_overlaps"] == []
    assert mk_1stage["timeline_visual_scaled"] is False
    assert mk_1stage["resource_wall"]["same_cta_concurrent_smem_source"] == "unavailable_fewer_than_2_stages"
    assert mkmod._estimate_stage_ctas(ln1d_node, "reduction", 4.0) == 1

    # ---- Area 4: optimizer.py & reporting.py (P1-01..P1-08, P2-09..P2-14) ----
    # P2-13/14: diff_reports + format_diff_markdown preserves exact Fraction order on BOTH float64-rounding boundary directions!
    from decimal import Decimal

    for va_t, vb_t, exp_cmp in (
        (9007199254740993, 9007199254740994.0, -1),
        (9007199254740993, 9007199254740992.0, 1),
    ):
        d_ex = repmod.diff_reports({"T_stage_fwd_us": va_t}, {"T_stage_fwd_us": vb_t})
        md_ex = repmod.format_diff_markdown(d_ex)
        row_line = next(ln for ln in md_ex.splitlines() if "Stage Fwd Floor" in ln)
        parts = [p.strip() for p in row_line.strip("|").split("|")]
        da, db = Decimal(parts[1]), Decimal(parts[2])
        assert (1 if da > db else (-1 if da < db else 0)) == exp_cmp

    # P1-04 & P1-05: standalone evaluate_blueprint_step_certification rejects zero-cost work & fwd_bounds_consistent=False
    bad_bp_zero = {
        "n_ops": 1,
        "has_work": True,
        "fwd_bounds_consistent": True,
        "fused_total_us": 0.0,
        "unfused_total_us": 100.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "kernels": [{"op_ids": [0], "phase": "fwd"}],
    }
    res_bp_zero = optmod.evaluate_blueprint_step_certification(bad_bp_zero)
    assert res_bp_zero["certified"] is False

    bad_bp_incons = {
        "n_ops": 1,
        "has_work": True,
        "fwd_bounds_consistent": False,
        "fused_total_us": 50.0,
        "unfused_total_us": 100.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "kernels": [{"op_ids": [0], "phase": "fwd"}],
    }
    res_bp_inc = optmod.evaluate_blueprint_step_certification(bad_bp_incons)
    assert res_bp_inc["certified"] is False

    # P1-07: invalid primary unfused baseline does NOT silently fall back to store_all
    assert (
        optmod._extract_primary_baseline_act_mb(
            {"saved_activations_unfused_mb": "bad_value", "saved_activations_store_all_mb": 5.0},
        )
        is None
    )

    # ---- Area 5: hw_evidence.py & ptx_perf.py (P0-01..P0-08, P1-01..P1-13) ----
    # NCU P0-01/P0-02/P1-02: '-0' and '0' unify into one launch; legal complete req + partial_ld_only wf passes validation
    ncu_csv_legal = (
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"-0","k_ok","l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum","",100\n'
        '"0","k_ok","l1tex__data_pipe_lsu_wavefronts_mem_shared.sum","",200\n'
        '"0","k_ok","l1tex__data_pipe_lsu_requests_mem_shared_op_ld.sum","",100\n'
        '"0","k_ok","l1tex__data_pipe_lsu_requests_mem_shared_op_st.sum","",100\n'
        '"0","k_ok","l1tex__data_pipe_lsu_requests_mem_shared.sum","",200\n'
    )
    ncu_p = tmp_path / "r11_ncu_legal.csv"
    ncu_p.write_text(ncu_csv_legal, encoding="utf-8")
    ncu_parsed = hwmod.parse_ncu_csv(str(ncu_p))
    assert ncu_parsed["n_kernels"] == 1
    assert hwmod._validate_preparsed_ncu(ncu_parsed)[0] is True

    # NCU P1-01: bare numeric cell row is NOT misclassified as header
    assert hwmod._is_ncu_header_row(["0", "k_name", "Metric Name", "Metric Value"]) is False

    # SASS P0-04: unclosed block comment truncates instruction coverage and forces [0.0, 100.0] interval
    sr_trunc = hwmod.parse_sass_dump(
        "Function : k_trunc\n/*0000*/ LDG.E.128 R0, [R2];\n/* unclosed comment\nLDG.E.32 R1, [R4];\n"
    )
    assert sr_trunc["instruction_coverage_truncated"] is True
    assert sr_trunc["kernels"][0]["instruction_coverage_truncated"] is True
    assert sr_trunc["kernels"][0]["ldg_vector_128_plus_pct_min"] == 0.0
    assert sr_trunc["kernels"][0]["ldg_vector_128_plus_pct_max"] == 100.0

    # SASS P1-08: HMMA with bare hex operand rejected
    sr_mma = hwmod.parse_sass_dump("Function : k_mma\n/*0000*/ HMMA.16816.F32 R0, 0x1, R2, R4;\n")
    k_mma = sr_mma["kernels"][0]
    assert k_mma["counts"]["tensor_core_mma"] == 0 and k_mma["counts"]["rejected_statements"] >= 1

    # SASS P2-04: .64 outside memory brackets rejected
    sr_mem = hwmod.parse_sass_dump("Function : k_mem\n/*0000*/ LDG.E.128 R0, [R2].64;\n")
    k_mem = sr_mem["kernels"][0]
    assert k_mem["counts"]["ldg_128b"] == 0 and k_mem["counts"]["rejected_statements"] >= 1

    # Cache P0-06: empty string in parse_errors is NOT silently ignored
    bad_cache_ev = {
        "n_variants": 1,
        "any_spill": False,
        "any_compiled_spill": False,
        "all_variants_have_clean_spill_ev": True,
        "parse_errors": [""],
        "variants": [],
    }
    assert hwmod._validate_preparsed_cache(bad_cache_ev)[0] is False

    # Cache P1-11: missing backend integer target.arch=90 normalizes to sm_90
    cdir = tmp_path / "r11_cache"
    cdir.mkdir()
    (cdir / "triton_k.json").write_text(
        json.dumps({"target": {"arch": 90}, "name": "k90", "num_warps": 4, "shared": 0}),
        encoding="utf-8",
    )
    cres = hwmod.inspect_inductor_cache(str(cdir))
    assert cres["kernels"][0]["arch"] == "sm_90"

    # Triton AST P1-12: async_compile.triton requires explicit literal entrypoint present in source
    py_dir = tmp_path / "r11_triton_src"
    py_dir.mkdir()
    (py_dir / "output_code.py").write_text(
        "async_compile.triton('missing_fn', '''\nimport triton\n@triton.jit\ndef real_fn(x): pass\n''')\n",
        encoding="utf-8",
    )
    ast_r = ptxmod.inspect_inductor_kernels(str(py_dir))
    assert ast_r["evidence"] == "PARTIAL"
    assert any("missing explicit entrypoint" in str(e) for e in (ast_r.get("embedded_parse_errors") or []))

    # ---- Area 6: bench.py (5 P0, 10 P1, 8 P2 + Astra's 4 mandatory invariants) ----
    x4 = torch.randn(4, 4, dtype=torch.float32)

    # P0-01: nested callable inside custom input object rejected before execution
    with pytest.raises(ValueError, match="Unsupported callable"):
        bmod._validate_supported_input_graph((x4, _R11FnBox(lambda z: z)))

    # P0-02: custom train() registering a forward hook post-deepcopy is refused (and NEVER ISOLATED_CLONE!)
    r_hook_refuse = bmod.benchmark_pair(
        _R11DynamicHookTrainMod(), _R11DynamicHookTrainMod(), x4, dtype="fp32", backend="cpu", warmup=1, iters=2
    )
    assert r_hook_refuse["ok"] is False
    r_hook_allow = bmod.benchmark_pair(
        _R11DynamicHookTrainMod(),
        _R11DynamicHookTrainMod(),
        x4,
        dtype="fp32",
        backend="cpu",
        warmup=1,
        iters=2,
        allow_unisolated_module=True,
    )
    assert r_hook_allow["ok"] is True
    assert r_hook_allow["target_isolation"] == "UNISOLATED_CALLABLE"

    # P0-03 & P1-04 (Astra Invariant #2):
    # (a) Divergent tensor custom attr values -> MEASURED_PARITY_FAILED
    r_div_attr = bmod.benchmark_pair(
        _R11TagAttrMod(1.0), _R11TagAttrMod(999.0), x4, dtype="fp32", backend="cpu", warmup=1, iters=4
    )
    assert r_div_attr["ok"] is True
    assert r_div_attr["parity"]["input_side_effect_parity"]["passed"] is False
    assert r_div_attr["evidence_tier"] == "MEASURED_PARITY_FAILED"

    # (b) Identical single-call tensor custom attr mutation -> IDENTICAL PASS in BOTH strong AND compact history modes!
    r_same_strong = bmod.benchmark_pair(
        _R11TagAttrMod(1.0), _R11TagAttrMod(1.0), x4, dtype="fp32", backend="cpu", warmup=1, iters=4
    )
    assert r_same_strong["ok"] is True
    assert r_same_strong["environment"]["delayed_mutation_detected"] is False
    assert r_same_strong["paired_comparison"]["timing_valid"] is True
    assert r_same_strong["evidence_tier"] == "MEASURED"

    orig_budget = bmod._HISTORY_STRONG_BUDGET_BYTES
    try:
        bmod._HISTORY_STRONG_BUDGET_BYTES = 1  # force compact history mode (still allows clean GC'd calls)
        r_same_compact = bmod.benchmark_pair(
            _R11TagAttrMod(1.0), _R11TagAttrMod(1.0), x4, dtype="fp32", backend="cpu", warmup=1, iters=4
        )
    finally:
        bmod._HISTORY_STRONG_BUDGET_BYTES = orig_budget
    assert r_same_compact["ok"] is True
    assert r_same_compact["environment"]["history_audit_mode"] == "compact_weakref_sha256"
    assert r_same_compact["environment"]["delayed_mutation_detected"] is False
    assert r_same_compact["paired_comparison"]["timing_valid"] is True
    assert r_same_compact["evidence_tier"] == "MEASURED"

    # (c) Delayed mutation of custom tensor attr on subsequent call IS caught!
    r_del_attr = bmod.benchmark_pair(
        _R11DelayedTagMutMod(), _R11DelayedTagMutMod(), x4, dtype="fp32", backend="cpu", warmup=1, iters=2
    )
    assert r_del_attr["ok"] is True
    assert r_del_attr["environment"]["delayed_mutation_detected"] is True
    assert r_del_attr["paired_comparison"]["timing_valid"] is False

    # P0-04 & P0-05 (Astra Invariant #3): >10k list, depth>=4 nested list, and mixed tensor/primitive dict all get distinct digests!
    w_big0 = bmod.build_workload_identity(_R11HugeCfgMod([0] * 10001), x4, dtype="fp32", eval_mode=True)
    w_big1 = bmod.build_workload_identity(_R11HugeCfgMod([1] * 10001), x4, dtype="fp32", eval_mode=True)
    assert w_big0["baseline_param_digest"] is not None and w_big0["baseline_param_digest"] != w_big1["baseline_param_digest"]

    w_d1 = bmod.build_workload_identity(_R11HugeCfgMod([[[[1]]]]), x4, dtype="fp32", eval_mode=True)
    w_d2 = bmod.build_workload_identity(_R11HugeCfgMod([[[[2]]]]), x4, dtype="fp32", eval_mode=True)
    assert w_d1["baseline_param_digest"] != w_d2["baseline_param_digest"]

    w_m1 = bmod.build_workload_identity(_R11MixedCfgMod(1), x4, dtype="fp32", eval_mode=True)
    w_m2 = bmod.build_workload_identity(_R11MixedCfgMod(2), x4, dtype="fp32", eval_mode=True)
    assert w_m1["baseline_param_digest"] != w_m2["baseline_param_digest"]

    # P1-01: preserve exact `_base` root/view AND independent `set_` version-counter topology!
    t_root = torch.randn(8)
    t_view = t_root[2:6]
    t_indep = torch.empty(0, dtype=t_root.dtype).set_(t_root.untyped_storage(), 0, (4,), (1,))
    c_root, c_view, c_indep = bmod._clone_graph((t_root, t_view, t_indep))
    assert c_root._base is None
    assert c_view._base is c_root
    assert c_indep._base is None
    v_root_0, v_view_0, v_indep_0 = c_root._version, c_view._version, c_indep._version
    c_root.add_(1.0)
    assert c_root._version == v_root_0 + 1
    assert c_view._version == v_view_0 + 1
    assert c_indep._version == v_indep_0  # independent version counter preserved!
    assert torch.equal(c_indep, c_root[:4])  # shared storage bytes still preserved!

    # P1-02 & P1-03 (Astra Invariant #4): 32-deep nested list allocates ONLY 1 unique cloned tensor storage in strong history entry!
    t_leaf = torch.randn(64, 64)  # 16 KiB
    nested: Any = t_leaf
    for _ in range(32):
        nested = [nested]
    b_snap_n = bmod._snapshot_input_state(((nested,), {}))
    e_dc: dict[int, Any] = {}
    e_tc: dict[int, torch.Tensor] = {}
    o_sn, s_oid, o_mut, o_t = bmod._extract_orig_snaps_for_history(b_snap_n, compact=False, _dc_memo=e_dc, _tensor_clone_memo=e_tc)
    h_ent = bmod._finalize_history_audit_entry(
        o_sn, s_oid, [((nested,), {})], compact=False, orig_mut_snaps=o_mut, orig_t_objs=o_t, _dc_memo=e_dc, _tensor_clone_memo=e_tc
    )
    clone_ids: set[int] = set()
    def _collect_snap_data_ids(sn: Any) -> None:
        if isinstance(sn, dict):
            if sn.get("_t") == "tensor" and "data" in sn:
                clone_ids.add(id(sn["data"]))
            for v in sn.values():
                _collect_snap_data_ids(v)
        elif isinstance(sn, (list, tuple)):
            for v in sn:
                _collect_snap_data_ids(v)
    _collect_snap_data_ids(h_ent["tree_snap"])
    for _, ts, _ in h_ent["orig_tensor_snaps"]:
        _collect_snap_data_ids(ts)
    for _, ms, _ in h_ent["orig_mutable_snaps"]:
        _collect_snap_data_ids(ms)
    assert len(clone_ids) == 1  # strictly 1 clone, NOT 35!

    # P1-03: popped large original mutable bytearray IS counted in strong history entry bytes
    big_ba = bytearray(2 * 1024 * 1024)
    est_with_popped = bmod._estimate_strong_history_entry_bytes(((), {}), extra_orig_mutables=[big_ba])
    assert est_with_popped >= 4 * 1024 * 1024

    # P1-05, P1-06, P1-07 (Astra Invariant #1): unmodified Config (default object.__eq__ + internal list + trailing tensor) AND standard NamedTuple BOTH earn clean MEASURED!
    r_cfg = bmod.benchmark_pair(
        _R11ConfigConsumerMod(),
        _R11ConfigConsumerMod(),
        (_R11PlainConfig(scale=3), x4),
        dtype="fp32",
        backend="cpu",
        warmup=1,
        iters=4,
    )
    assert r_cfg["ok"] is True
    assert r_cfg["parity"]["baseline_mutates_input"] is False
    assert r_cfg["parity"]["candidate_mutates_input"] is False
    assert r_cfg["paired_comparison"]["timing_valid"] is True
    assert r_cfg["evidence_tier"] == "MEASURED"

    r_nt1 = bmod.benchmark_pair(
        _R11PairConsumerMod(),
        _R11PairConsumerMod(),
        (_R11NamedPair(x4, 2),),
        dtype="fp32",
        backend="cpu",
        warmup=1,
        iters=4,
    )
    assert r_nt1["ok"] is True
    assert r_nt1["parity"]["baseline_mutates_input"] is False
    assert r_nt1["evidence_tier"] == "MEASURED"

    r_nt2 = bmod.benchmark_pair(
        _R11PairConsumerMod(),
        _R11PairConsumerMod(),
        (_R11TypedPair(x4),),
        dtype="fp32",
        backend="cpu",
        warmup=1,
        iters=4,
    )
    assert r_nt2["ok"] is True
    assert r_nt2["evidence_tier"] == "MEASURED"

    # P1-08: multi-parent overriding DAG refused with UNISOLATED_CLONE_TOPOLOGY_BROKEN; single overriding parent with shared leaf runs ONCE & succeeds!
    sh_m1 = _R11SharedTrainLeaf()
    m_multi = _R11MultiParentRoot(_R11OverridingParent(sh_m1), _R11OverridingParent(sh_m1))
    _, multi_iso = bmod._prepare_isolated_target(m_multi, torch.device("cpu"), torch.float32, eval_mode=True)
    assert multi_iso == "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
    r_multi = bmod.benchmark_pair(m_multi, copy.deepcopy(m_multi), x4, dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_multi["ok"] is False
    sh_s1 = _R11SharedTrainLeaf()
    m_single = _R11SingleParentRoot(sh_s1, _R11OverridingParent(sh_s1))
    m_iso, iso_st = bmod._prepare_isolated_target(m_single, torch.device("cpu"), torch.float32, eval_mode=True)
    assert iso_st == "ISOLATED_CLONE" and m_iso.s.train_calls == 1

    # P1-09: torch.dtype input value serialized distinctly
    w_dt32 = bmod.build_workload_identity(nn.Identity(), (x4, torch.float32), dtype="fp32", eval_mode=True)
    w_dt64 = bmod.build_workload_identity(nn.Identity(), (x4, torch.float64), dtype="fp32", eval_mode=True)
    assert w_dt32["input_shape_digest"] != w_dt64["input_shape_digest"]
    assert w_dt32["input_layout_digest"] != w_dt64["input_layout_digest"]

    # P1-10: non-fwd phase_scope rejected even when expected_workload matches
    r_bwd = copy.deepcopy(r_cfg)
    r_bwd["workload_identity"]["phase_scope"] = "bwd"
    exp_bwd = copy.deepcopy(r_bwd["workload_identity"])
    assert bmod.validate_bench_report(r_bwd, expected_workload=exp_bwd)[0] is False

    # P2-01 & P2-02: static __dict__ & sequence iteration NEVER execute user property/iter hooks
    assert bmod._static_instance_dict(_R11PropDict()) is None
    assert bmod._has_meta_tensors(_R11BadIterList([torch.ones(2)])) is False

    # P2-05: GPU model normalization rejects bare device indices while accepting real GPUs
    for bad_gpu in ("cuda:0", "cuda:1", "GPU 0", "device 1", "0"):
        assert bmod._normalize_gpu_model_tokens(bad_gpu) is None
    for good_gpu in ("NVIDIA GeForce RTX 5090", "Tesla T4", "NVIDIA H100 PCIe", "NVIDIA L4"):
        assert bmod._normalize_gpu_model_tokens(good_gpu) is not None

    # P2-06: CUDA report with non-CUDA idle gate rejected
    r_fake_cuda = copy.deepcopy(r_cfg)
    r_fake_cuda["environment"]["backend"] = "cuda:0"
    r_fake_cuda["environment"]["device_name"] = "Tesla T4"
    r_fake_cuda["environment"]["cuda_version"] = "12.4"
    r_fake_cuda["environment"]["idle_gate"] = "skipped (non-CUDA backend)"
    assert bmod.validate_bench_report(r_fake_cuda)[0] is False

    # P2-07 & P2-08: attach_bench_to_plan rejects bool param_count AND persists validated candidate identity for reproducible re-validation
    m_lin1 = nn.Linear(4, 4, bias=False)
    m_lin2 = copy.deepcopy(m_lin1)
    r_lin = bmod.benchmark_pair(m_lin1, m_lin2, x4, dtype="fp32", backend="cpu", warmup=1, iters=4)
    cpu_g = GPU("cpu", F=1e12, BW=1e11, t=1e-6, arch="cpu", vendor="cpu", sm_count=1)
    plan_lin = optmod.optimize_module(m_lin1, x4, gpu=cpu_g, dtype="fp32", depth="graph")
    plan_bool_cnt = copy.deepcopy(plan_lin)
    plan_bool_cnt["workload_identity"]["candidate_param_count"] = False
    assert bmod.attach_bench_to_plan(plan_bool_cnt, r_lin, expected_candidate=m_lin2)["evidence_tiers"]["paired_candidate_speedup"] == "UNMATCHED_WORKLOAD"

    attached = bmod.attach_bench_to_plan(plan_lin, r_lin, expected_candidate=m_lin2)
    assert attached["evidence_tiers"]["paired_candidate_speedup"] == "MEASURED"
    assert attached["plan_workload_identity"]["candidate_identity_kind"] == "unspecified"
    assert attached["workload_identity"]["candidate_structure_digest"] is not None
    # Self-contained re-validation from returned plan ALONE reproduces MEASURED!
    re_ok, re_tier, _ = bmod.validate_bench_report(
        attached["external_evidence"]["paired_benchmark"],
        expected_device=attached["device"],
        expected_dtype=attached["dtype"],
        expected_workload=attached["workload_identity"],
        require_workload_binding=True,
    )
    assert re_ok is True and re_tier == "MEASURED"


# --- Round 12 Top-Level Helper Classes (avoid local-closure captures) ---

class _R12CallbackObj:
    def __init__(self) -> None:
        self.scale = 2

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _R12SharedForward:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(1)
        return x


class _R12SharedForwardMod(nn.Module):
    forward = _R12SharedForward()


class _R12FnAttrMod(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forward.__func__.history.append(1)  # type: ignore[attr-defined]
        return x


_R12FnAttrMod.forward.history = []  # type: ignore[attr-defined]


class _R12AnnStateMod(nn.Module):
    __annotations__ = {"history": []}  # type: ignore[var-annotated]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.__annotations__["history"].append(1)
        return x


class _R12AnnMutRuntimeMod(nn.Module):
    tag: int = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.__annotations__["calls"] = self.__annotations__.get("calls", 0) + 1
        return x


class _R12DequeBranchMod(nn.Module):
    def forward(self, x: torch.Tensor, q: Any) -> torch.Tensor:
        if x is q[0] and x.dtype == q[0].dtype:
            return x * 2.0
        return x


class _R12DequeAliasMutCand(nn.Module):
    def forward(self, x: torch.Tensor, q: Any) -> torch.Tensor:
        q[1] = []
        return x


class _R12DequeNoopBase(nn.Module):
    def forward(self, x: torch.Tensor, q: Any) -> torch.Tensor:
        return x


class _R12NestedBox:
    def __init__(self) -> None:
        shared: list[Any] = []
        self.data = [[shared, shared]]


class _R12ResultList(list):
    pass


class _R12ResultListMod(nn.Module):
    def __init__(self, score: int) -> None:
        super().__init__()
        self.score = score

    def forward(self, x: torch.Tensor) -> _R12ResultList:
        out = _R12ResultList([x + 1.0])
        out.score = self.score  # type: ignore[attr-defined]
        return out


class _R12CustomEqTensorOut:
    def __init__(self, x: torch.Tensor) -> None:
        self.x = x

    def __eq__(self, other: object) -> bool:
        return False


class _R12CustomEqTensorMod(nn.Module):
    def forward(self, x: torch.Tensor) -> _R12CustomEqTensorOut:
        return _R12CustomEqTensorOut(x + 1.0)


class _R12AliasAttrMod(nn.Module):
    def __init__(self, shared: bool) -> None:
        super().__init__()
        a: list[int] = []
        self.left = a
        self.right = a if shared else []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (2.0 if self.left is self.right else 1.0)


class _R12RetainedTensorAuditMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.previous: list[int] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.previous is not None:
            self.previous.append(123)
        x.audit = []  # type: ignore[attr-defined]
        self.previous = x.audit  # type: ignore[attr-defined]
        return x.clone()


class _R12RetainedDequeElemMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.previous: list[int] | None = None

    def forward(self, x: torch.Tensor, q: Any) -> torch.Tensor:
        if self.previous is not None:
            self.previous.append(1)
        self.previous = q[0]
        return x.clone()


class _R12OutOfViewStorageMutMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prev_st: Any = None
        self.prev_dt: Any = None
        self.prev_dev: Any = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.prev_st is not None:
            alias = torch.empty(0, dtype=self.prev_dt, device=self.prev_dev).set_(self.prev_st, 0, (16,), (1,))
            alias[10] = 123.0
        self.prev_st = x.untyped_storage()
        self.prev_dt = x.dtype
        self.prev_dev = x.device
        return x + 1.0


class _R12ResizeStorageMutMod(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x.untyped_storage().resize_(x.untyped_storage().nbytes() + 64)
        return x.clone()


class _R12StatefulLenList(list):
    def __init__(self, items: list[int]) -> None:
        super().__init__(items)
        self.called = False

    def __len__(self) -> int:
        self.called = True
        return list.__len__(self)


class _R12StatefulLenMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _R12StatefulLenList([1, 2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _R12TouchedLinear(nn.Linear):
    def __getattribute__(self, name: str) -> Any:
        if name == "in_features":
            d = object.__getattribute__(self, "__dict__")
            d["touched"] = True
        return super().__getattribute__(name)


class _R12UnboundConfigMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(4))
        # Exceeds `_MAX_PRIM_DEPTH` in O(1) time so fingerprint degrades to `nn_module_unverifiable_config_unbound`
        d: Any = [1]
        for _ in range(70):
            d = [d]
        self.deep_cfg = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.w


class _R12DiamondMod(nn.Module):
    def forward(self, v: Any) -> torch.Tensor:
        cur = v
        while isinstance(cur, list):
            cur = cur[0]
        return cur + 1.0


def test_r12_hardening_all_areas(tmp_path: Path) -> None:
    """Comprehensive Round 12 regression suite covering Areas 3–6 (Megakernel, Optimizer/Reporting, HW Evidence/ptx_perf, Bench)."""
    import collections
    import copy
    import time
    from decimal import Decimal
    import numpy as np
    from proofline import bench as bmod
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptxmod
    from proofline import reporting as repmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU, GPU_PRESETS

    dev_h100 = GPU_PRESETS["h100"]

    # =========================================================================
    # Area 3: megakernel.py (P1-01/02, P2-01..06)
    # =========================================================================
    # Activation x activation GEMM (`len(parents) >= 2`) must have ZERO weight prefetch overlap!
    dag_act_act = ComputeDAG(
        name="ACT_ACT_GEMM_R12",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="aten.mm.default", kind="gemm", W_fwd=1e10, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (64, 64)}),
            OpNode(id=1, name="aten.mm.default", kind="gemm", W_fwd=1e10, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (64, 64)}),
            OpNode(id=2, name="aten.bmm.default", kind="gemm", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e8, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0, 1), attrs={"out_shape": (64, 64)}),
        ],
    )
    mk_aa = mkmod.analyze_inter_kernel_boundaries(dag_act_act, dev_h100, dtype="bf16", overlap_efficiency=1.0)
    assert mk_aa["applicable"] is True
    assert mk_aa["edge_overlaps_truncated"] is False
    for eo in mk_aa["edge_overlaps"]:
        if eo["consumer_stage_id"] == 2:
            assert eo["store_load_overlap_us"] == 0.0
    # 2D SDPA CTA estimate (`(q_len, d_head)` -> tiles along dim 0, not 1)
    sdpa_2d = OpNode(
        id=0,
        name="aten.scaled_dot_product_attention.default",
        kind="attention",
        W_fwd=1e7,
        W_bwd_dx=0.0,
        W_bwd_dw=0.0,
        Q_fwd=1e5,
        Q_bwd_store=0.0,
        Q_bwd_remat=0.0,
        parents=(),
        attrs={"out_shape": (256, 64)},
    )
    assert mkmod._estimate_stage_ctas(sdpa_2d, "attention", 2.0) >= 2

    # =========================================================================
    # Area 4: optimizer.py & reporting.py (P1-01..07, P2-01..11)
    # =========================================================================
    # P1-01: contradictory legacy est_speedup_x vs certified_speedup_x MUST NOT be shadowed by elif!
    bp_contradict_sp = {
        "n_ops": 1,
        "has_work": True,
        "fwd_bounds_consistent": True,
        "fused_total_us": 50.0,
        "unfused_total_us": 100.0,
        "certified_speedup_x": 2.0,
        "est_speedup_x": 99.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "kernels": [{"op_ids": [0], "phase": "fwd"}],
    }
    assert optmod.evaluate_blueprint_step_certification(bp_contradict_sp)["certified"] is False

    # P1-02: include_backward=True MUST still enforce fwd_bounds_consistent!
    bp_train_bad_fwd = {
        "n_ops": 1,
        "has_work": True,
        "include_backward": True,
        "fwd_bounds_consistent": False,
        "fused_total_us": 50.0,
        "unfused_total_us": 100.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "kernels": [{"op_ids": [0], "phase": "fwd"}],
        "backward_kernels": [{"op_ids": [0], "phase": "bwd"}],
        "training_step_summary": {
            "t_step_fused_us": 150.0,
            "t_step_unfused_us": 300.0,
            "t_bwd_fused_overlapped_us": 100.0,
            "t_bwd_unfused_us": 200.0,
            "saved_activations_fused_mb": 1.0,
            "saved_activations_unfused_mb": 2.0,
        },
    }
    assert optmod.evaluate_blueprint_step_certification(bp_train_bad_fwd)["certified"] is False

    # P1-04: include_backward=False rejects unexpected backward_kernels or training_step_summary
    vb_bwd_leak = optmod._validate_blueprint_completeness(
        {
            "status": "ok",
            "trace_error": None,
            "n_ops_unfused": 1,
            "n_kernels_fused": 1,
            "kernels": [{"kernel_id": "k0", "infeasible": False, "op_ids": [0]}],
            "backward_kernels": [{"kernel_id": "b0", "infeasible": False, "op_ids": [0]}],
        },
        include_backward=False,
        raw_dag_has_work=True,
        required_dag_op_ids={0},
    )
    assert vb_bwd_leak["whole_plan_feasible"] is False

    # P1-05: primary key explicitly None NEVER falls back to store_all!
    assert (
        optmod._extract_primary_baseline_act_mb(
            {"saved_activations_unfused_mb": None, "saved_activations_store_all_mb": 12.0}
        )
        is None
    )

    # P1-06: positive raw backward duration blocks explicit_zero_bwd bypass!
    bp_pos_raw_bwd = {
        "n_ops": 1,
        "has_work": True,
        "include_backward": True,
        "fwd_bounds_consistent": True,
        "fused_total_us": 50.0,
        "unfused_total_us": 100.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "kernels": [{"op_ids": [0], "phase": "fwd"}],
        "backward_kernels": [],
        "training_step_summary": {
            "t_step_fused_us": 50.0,
            "t_step_unfused_us": 100.0,
            "t_bwd_fused_overlapped_us_raw": 10.0,
            "t_bwd_fused_overlapped_us": 0.0,
            "t_bwd_unfused_us": 0.0,
            "saved_activations_fused_mb": 0.0,
            "saved_activations_unfused_mb": 0.0,
        },
    }
    assert optmod.evaluate_blueprint_step_certification(bp_pos_raw_bwd)["certified"] is False

    # P2-01: exact Decimal ULP check on display rounding rejects 1e12 + 0.5 vs 1e12 (never scales tol with 1e-12 * recomputed!)
    assert optmod._matches_serialized_ratio(1e12 + 0.5, 1e12, is_raw=False, digits=3) is False

    # P1-07, P2-09, P2-10, P2-11 (reporting.py):
    # (a) diff_reports prefers authoritative `_raw` companion key & fails closed on invalid `_raw`
    d_raw = repmod.diff_reports(
        {"T_stage_fwd_us_raw": 0.0006, "T_stage_fwd_us": 0.001},
        {"T_stage_fwd_us_raw": 0.0014, "T_stage_fwd_us": 0.001},
        max_regression_pct=10.0,
    )
    assert d_raw["gate_status"] == "FAIL_REGRESSION_EXCEEDED"
    d_bad_raw = repmod.diff_reports(
        {"T_stage_fwd_us_raw": "bad", "T_stage_fwd_us": 1.0},
        {"T_stage_fwd_us_raw": 1.0, "T_stage_fwd_us": 1.0},
    )
    assert d_bad_raw["metrics"] == [] and len(d_bad_raw["rejected_invalid_metrics"]) >= 1

    # (b) Large exact ints & 1e40 vs int(1e40)-1 preserve ordering cleanly
    big_f = 1e40
    d_big = repmod.diff_reports({"T_stage_fwd_us": int(big_f) - 1}, {"T_stage_fwd_us": big_f}, max_regression_pct=0.0)
    assert d_big["gate_status"] == "FAIL_REGRESSION_EXCEEDED"
    md_big = repmod.format_diff_markdown(d_big)
    assert "+0.00%" not in md_big  # P2-10: nonzero regression NEVER rounds to +0.00%

    # (c) P2-11: >4300-digit integer ratio never crashes with Python str-int limit ValueError!
    huge_a = 10**4400
    huge_b = huge_a + 1
    d_huge = repmod.diff_reports({"T_stage_fwd_us": huge_a}, {"T_stage_fwd_us": huge_b}, max_regression_pct=0.0)
    assert d_huge["gate_status"] == "FAIL_REGRESSION_EXCEEDED"
    md_huge = repmod.format_diff_markdown(d_huge)
    assert "Stage Fwd Floor" in md_huge

    # =========================================================================
    # Area 5: hw_evidence.py & ptx_perf.py (P0-01..06, P1-01..12, P2-01..09)
    # =========================================================================
    # P0-01 & P0-02: SASS missing total_instructions or having unaccounted rejected_statements -> UNVERIFIED!
    fake_sass_unacc = {
        "ok": True,
        "kernels": [
            {
                "name": "k_u",
                "counts": {
                    "candidate_statements": 110,
                    "unknown_opcode_count": 0,
                    "rejected_statements": 100,
                    "rejected_ldg_statements": 0,
                    "rejected_ldgsts_statements": 0,
                    "rejected_tma_load_statements": 0,
                    "rejected_other_known_statements": 0,
                    "rejected_unclassified_statements": 0,
                    "ldg_total": 10,
                    "ldg_256b": 0,
                    "ldg_128b": 10,
                    "ldg_64b": 0,
                    "ldg_32b_or_smaller": 0,
                    "ldg_unknown_width": 0,
                    "ldgsts_async": 0,
                    "tma_loads": 0,
                    "tma_stores": 0,
                    "tensor_core_mma": 0,
                    "ldl_local_loads": 0,
                    "stl_local_stores": 0,
                },
                "ldg_vector_128_plus_pct": 100.0,
                "ldg_vector_128_plus_pct_min": 100.0,
                "ldg_vector_128_plus_pct_max": 100.0,
            }
        ],
    }
    rec_unacc = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "k_u", "best_schedule": {"predicted_async_gmem_loads": True, "predicted_tma_loads": True, "predicted_gmem_coalesced": True}}]},
        sass_dump=fake_sass_unacc,
        target_kernel_name="k_u",
    )
    chk_map = {c["check"]: c["status"] for c in rec_unacc["reconciliation_checks"]}
    assert chk_map.get("sass_async_gmem_loads") == "UNVERIFIED"
    assert chk_map.get("sass_tma_loads") == "UNVERIFIED"

    # P0-03: unlabeled NCU smem_wavefronts_total == 0 contradicts positive smem_st_wavefronts!
    ncu_unlbl_bad = {
        "ok": True,
        "kernels": [
            {
                "name": "k0",
                "smem_wavefronts_total": 0.0,
                "smem_st_wavefronts": 5.0,
                "smem_wavefronts_coverage": None,
            }
        ],
    }
    assert hwmod._validate_preparsed_ncu(ncu_unlbl_bad)[0] is False

    # P0-04, P0-05, P1-07, P1-08, P1-09: anonymous rejected SASS quarantined; bare desc[UR4] on LDG/LDGSTS, 7-op HMMA, & uniform reg LDG UR0 rejected!
    sass_grammar = hwmod.parse_sass_dump(
        "/*0000*/ LDG.E.128 R0, desc[UR4];\n"  # anonymous rejected region before Function : -> quarantined (P1-07)
        "Function : k_gram\n"
        "/*0000*/ LDG.E.128 R0, desc[UR4];\n"
        "/*0010*/ LDGSTS.E.128 [R2], desc[UR4];\n"
        "/*0020*/ HMMA.16816.F32 R0, R2, R4, R6, R8, R10, R12;\n"
        "/*0030*/ LDG.E.128 UR0, [R2];\n"
        "/*0040*/ EXIT;\n"
    )
    assert sass_grammar["quarantined_unnamed_statements"] >= 1
    cg = sass_grammar["kernels"][0]["counts"]
    assert cg["ldg_total"] == 0
    assert cg["ldgsts_async"] == 0
    assert cg["tensor_core_mma"] == 0
    assert cg["rejected_statements"] >= 4

    # P0-06: NCU pre-parsed raw 0.0 vs display 0.1 rejected
    ncu_zero_disp = {
        "ok": True,
        "kernels": [
            {
                "name": "k0",
                "duration_us": 0.1,
                "duration_us_raw": 0.0,
            }
        ],
    }
    assert hwmod._validate_preparsed_ncu(ncu_zero_disp)[0] is False

    # P1-01 & P1-02: comma-formatted number is not header; unnamed NCU row marks coverage incomplete
    assert hwmod._is_ncu_header_row(["1,000", "k0", "Metric Name", "Metric Value"]) is False
    ncu_unnamed = hwmod.parse_ncu_csv(
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","k_ok","gpu__time_duration.sum","us",10.0\n'
        '"1","","gpu__time_duration.sum","us",20.0\n'
    )
    assert ncu_unnamed["aggregate"]["all_discovered_kernels_parsed"] is False
    assert ncu_unnamed["aggregate"]["duration_coverage_complete"] is False

    # P1-10, P1-11, P1-12 (ptx_perf.py): conditional/deleted entrypoint, Config kwargs order, @(triton.jit)
    p_cond = tmp_path / "r12_cond_trit.py"
    p_cond.write_text(
        "@(triton.jit)\n"
        "def k_paren(x, BLOCK_M: tl.constexpr = 64):\n"
        "    pass\n"
        "if False:\n"
        "    @triton.jit\n"
        "    def k_dead(x, BLOCK_M: tl.constexpr = 32):\n"
        "        pass\n"
        "@triton.jit\n"
        "def k_del(x, BLOCK_M: tl.constexpr = 16):\n"
        "    pass\n"
        "del k_del\n",
        encoding="utf-8",
    )
    res_paren = ptxmod.inspect_inductor_kernels(p_cond)
    found_names = {k["kernel"] for k in res_paren["kernels"]}
    assert "k_paren" in found_names

    p_ind = tmp_path / "r12_ind_entry.py"
    p_ind.write_text(
        "async_compile.triton('k_dead', '''\n"
        "if False:\n"
        "    @triton.jit\n"
        "    def k_dead(x):\n"
        "        pass\n"
        "''')\n"
        "async_compile.triton('k_del', '''\n"
        "@triton.jit\n"
        "def k_del(x):\n"
        "    pass\n"
        "del k_del\n"
        "''')\n",
        encoding="utf-8",
    )
    res_ind = ptxmod.inspect_inductor_kernels(p_ind)
    assert res_ind["parse_complete"] is False
    assert len(res_ind["embedded_parse_errors"]) >= 2

    p_cfg = tmp_path / "r12_cfg_order.py"
    p_cfg.write_text(
        "@triton.autotune(configs=[triton.Config({'BLOCK_M': 64}, num_warps=dyn_w, **{'num_warps': 4})], key=['N'])\n"
        "@triton.jit\n"
        "def k_cfg(x, BLOCK_M: tl.constexpr):\n"
        "    pass\n",
        encoding="utf-8",
    )
    res_cfg = ptxmod.inspect_inductor_kernels(p_cfg)
    k_cfg = next(k for k in res_cfg["kernels"] if k["kernel"] == "k_cfg")
    assert k_cfg["source_num_warps"] is None  # dynamic explicit arg NOT overwritten by kwargs!

    # =========================================================================
    # Area 6: bench.py (P0-01..10, P1-01..14, P2-01..09)
    # =========================================================================
    x4 = torch.randn(4, 4)

    # P0-01: custom callable instance input rejected
    with pytest.raises(ValueError):
        bmod.benchmark_pair(nn.Identity(), nn.Identity(), (x4, _R12CallbackObj()), dtype="fp32", backend="cpu", warmup=0, iters=2)

    # P0-02, P0-03, P0-04: SharedForward, function custom attr, mutable __annotations__ & runtime __annotations__ write ALL refused WITHOUT mutating state!
    sf_m = _R12SharedForwardMod()
    r_sf = bmod.benchmark_pair(sf_m, copy.deepcopy(sf_m), x4, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_sf["ok"] is False and len(_R12SharedForwardMod.forward.calls) == 0

    r_fa = bmod.benchmark_pair(_R12FnAttrMod(), _R12FnAttrMod(), x4, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_fa["ok"] is False and len(_R12FnAttrMod.forward.history) == 0

    r_ann1 = bmod.benchmark_pair(_R12AnnStateMod(), _R12AnnStateMod(), x4, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_ann1["ok"] is False and len(_R12AnnStateMod.__annotations__["history"]) == 0

    r_ann2 = bmod.benchmark_pair(_R12AnnMutRuntimeMod(), _R12AnnMutRuntimeMod(), x4, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_ann2["ok"] is False and "calls" not in _R12AnnMutRuntimeMod.__annotations__

    # P0-05 & P0-06: deque tensor materialization/alias/dtype AND deque shared-element alias mutation!
    x64 = torch.ones(8, dtype=torch.float64)
    dq_pair = (x64, collections.deque([x64]))
    r_dq = bmod.benchmark_pair(_R12DequeBranchMod(), _R12DequeBranchMod(), dq_pair, dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert r_dq["ok"] is True and r_dq["evidence_tier"] == "MEASURED"
    # Verify cloned template actually kept `x is q[0]` and FP32 dtype
    gen_dq = torch.Generator(device="cpu").manual_seed(0)
    (cx_dq, cq_dq), _ = bmod._materialize_seeded_graph((dq_pair, {}), torch.device("cpu"), torch.float32, gen_dq)
    assert cx_dq is cq_dq[0] and cx_dq.dtype == torch.float32

    shared_dq: list[int] = []
    q_alias = collections.deque([shared_dq, shared_dq])
    r_dq_mut = bmod.benchmark_pair(
        _R12DequeNoopBase(), _R12DequeAliasMutCand(), (torch.ones(4), q_alias), dtype="fp32", backend="cpu", warmup=1, iters=2
    )
    assert r_dq_mut["ok"] is True
    assert r_dq_mut["parity"]["candidate_mutates_input"] is True
    assert r_dq_mut["parity_passed"] is False

    # P0-07: deep nested alias mutation inside custom leaf caught by `_input_mutated`!
    box_nest = _R12NestedBox()
    snap_box = bmod._snapshot_input_state(((box_nest,), {}))
    box_nest.data[0][1] = []
    assert bmod._input_mutated(snap_box, ((box_nest,), {})) is True

    # P0-08: output container subclass custom attr differences FAIL parity!
    r_sub_out = bmod.benchmark_pair(
        _R12ResultListMod(1), _R12ResultListMod(999), x4, dtype="fp32", backend="cpu", warmup=1, iters=2, allow_unisolated_module=True
    )
    assert r_sub_out["ok"] is True and r_sub_out["parity_passed"] is False

    # P0-09: custom __eq__ object containing reachable tensor FAILS CLOSED!
    r_ceq_t = bmod.benchmark_pair(
        _R12CustomEqTensorMod(), _R12CustomEqTensorMod(), x4, dtype="fp32", backend="cpu", warmup=1, iters=2, allow_unisolated_module=True
    )
    assert r_ceq_t["ok"] is True and r_ceq_t["parity_passed"] is False

    # P0-10: module structure fingerprint distinguishes mutable-container aliasing (`left is right` vs `left is not right`)!
    w_al_t = bmod.build_workload_identity(_R12AliasAttrMod(True), x4, dtype="fp32", eval_mode=True)
    w_al_f = bmod.build_workload_identity(_R12AliasAttrMod(False), x4, dtype="fp32", eval_mode=True)
    assert w_al_t["baseline_param_digest"] != w_al_f["baseline_param_digest"]

    # P1-01: multi-root same-storage inputs `(x, x.detach())` and `(x, set_(x.storage))` rejected!
    t_det = torch.ones(4)
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph((t_det, t_det.detach()))
    t_set = torch.empty(0).set_(t_det.untyped_storage(), 0, t_det.shape, t_det.stride())
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph((t_det, t_set))

    # P1-02: hidden `_base` capacity distinguishes `zeros(8)[:4]` from `zeros(16)[:4]`!
    w_b8 = bmod.build_workload_identity(nn.Identity(), torch.zeros(8)[:4], dtype="fp32", eval_mode=True)
    w_b16 = bmod.build_workload_identity(nn.Identity(), torch.zeros(16)[:4], dtype="fp32", eval_mode=True)
    assert w_b8["input_layout_digest"] != w_b16["input_layout_digest"]

    # P1-03, P1-04, P1-05, P1-06: Strong vs Compact differential parity on delayed/out-of-view storage write, resize_, retained Tensor attr, & retained deque elem!
    root16 = torch.zeros(16)
    view4 = root16[:4]
    # Direct snapshot test for P1-03 (out-of-view write) & P1-04 (storage resize_)
    snap_v4 = bmod._snapshot_input_state(((view4,), {}))
    alias16 = torch.empty(0, dtype=view4.dtype).set_(view4.untyped_storage(), 0, (16,), (1,))
    alias16[10] = 99.0
    assert bmod._input_mutated(snap_v4, ((view4,), {})) is True

    r_resz = bmod.benchmark_pair(nn.Identity(), _R12ResizeStorageMutMod(), torch.zeros(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_resz["ok"] is True and r_resz["parity"]["candidate_mutates_input"] is True and r_resz["parity_passed"] is False

    orig_hist_budget = bmod._HISTORY_STRONG_BUDGET_BYTES
    for force_compact in (False, True):
        try:
            bmod._HISTORY_STRONG_BUDGET_BYTES = 1 if force_compact else orig_hist_budget
            # P1-03 delayed out-of-view storage mutation
            r_oov = bmod.benchmark_pair(_R12OutOfViewStorageMutMod(), _R12OutOfViewStorageMutMod(), torch.zeros(16)[:4], dtype="fp32", backend="cpu", warmup=1, iters=2)
            assert r_oov["ok"] is True and r_oov["paired_comparison"]["timing_valid"] is False
            # P1-05 delayed mutation of retained Tensor custom attr container
            r_ta = bmod.benchmark_pair(_R12RetainedTensorAuditMod(), _R12RetainedTensorAuditMod(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=2)
            assert r_ta["ok"] is True and r_ta["paired_comparison"]["timing_valid"] is False
            # P1-06 delayed mutation of retained deque element
            r_qd = bmod.benchmark_pair(
                _R12RetainedDequeElemMod(), _R12RetainedDequeElemMod(), (torch.ones(4), collections.deque([[]])), dtype="fp32", backend="cpu", warmup=1, iters=2
            )
            assert r_qd["ok"] is True and r_qd["paired_comparison"]["timing_valid"] is False
        finally:
            bmod._HISTORY_STRONG_BUDGET_BYTES = orig_hist_budget

    # P1-09: 20-deep shared diamond DAG stays O(nodes) and fast across fingerprint, snapshot, freeze, and full benchmark_pair!
    v_dia: Any = [torch.ones(1)]
    for _ in range(20):
        v_dia = [v_dia, v_dia]
    t0_dia = time.perf_counter()
    dia_pair = ((v_dia,), {})
    w_dia = bmod.build_workload_identity(_R12DiamondMod(), (v_dia,), dtype="fp32", eval_mode=True)
    snap_dia = bmod._snapshot_input_state(dia_pair)
    assert bmod._input_mutated(snap_dia, dia_pair) is False
    frz_dia = bmod._freeze_to_cpu(v_dia)
    assert bmod._compare_output_trees(frz_dia, frz_dia, rtol=1e-5, atol=1e-6, require_dtype_match=True)["passed"] is True
    r_dia = bmod.benchmark_pair(_R12DiamondMod(), _R12DiamondMod(), (v_dia,), dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_dia["ok"] is True and r_dia["evidence_tier"] == "MEASURED"
    assert (time.perf_counter() - t0_dia) < 5.0
    assert w_dia["input_layout_digest"] is not None

    # P1-10: structured NumPy object dtype (`np.void`) hiding callable rejected!
    np_obj_arr = np.empty(1, dtype=[("callback", object)])
    np_obj_arr["callback"][0] = lambda: None
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph((torch.ones(2), np_obj_arr))

    # P1-11 & P1-12: pre-isolation fingerprint NEVER executes user `__len__` or overridden `__getattribute__` via `extra_repr`!
    m_slen = _R12StatefulLenMod()
    _ = bmod.build_workload_identity(m_slen, x4, dtype="fp32", eval_mode=True)
    assert m_slen.config.called is False

    m_tlin = _R12TouchedLinear(4, 4, bias=False)
    _ = bmod.build_workload_identity(m_tlin, x4, dtype="fp32", eval_mode=True)
    assert "touched" not in object.__getattribute__(m_tlin, "__dict__")

    # P1-13: Producer & validator `evidence_tier` agreement even on `nn_module_unverifiable_config_unbound`!
    r_ub = bmod.benchmark_pair(_R12UnboundConfigMod(), _R12UnboundConfigMod(), torch.ones(4), dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert r_ub["ok"] is True
    assert r_ub["workload_identity"]["baseline_identity_kind"] == "nn_module_unverifiable_config_unbound"
    ub_ok, ub_tier, _ = bmod.validate_bench_report(r_ub)
    assert ub_ok is True
    assert r_ub["evidence_tier"] == "MEASURED_UNBOUND_WORKLOAD"
    assert ub_tier == r_ub["evidence_tier"]

    # P1-14: `_strict_fp32_precision` detects inner precision downgrade AND unconditionally restores original precision!
    if hasattr(torch, "get_float32_matmul_precision") and hasattr(torch, "set_float32_matmul_precision"):
        orig_mp = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with bmod._strict_fp32_precision(torch.device("cpu")) as ps_r12:
                torch.set_float32_matmul_precision("medium")
            assert ps_r12["verified"] is False
            assert torch.get_float32_matmul_precision() == "highest"
        finally:
            torch.set_float32_matmul_precision(orig_mp)

    # P2-01..P2-09: GPU token, CUDA idle gate index & grammar, attach failed identity, min_inference locks, scope locks, mandatory baseline_fp32_drift, non-CUDA side-stream escape, & leaf parity record schema!
    for bad_g in ("cuda0", "gpu0", "device1", "unknown123"):
        assert bmod._normalize_gpu_model_tokens(bad_g) is None

    r_base_ok = bmod.benchmark_pair(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False), x4, dtype="fp32", backend="cpu", warmup=1, iters=4)
    # Build same-weights pair for clean valid baseline report
    m_v1 = nn.Linear(4, 4, bias=False)
    r_valid = bmod.benchmark_pair(m_v1, copy.deepcopy(m_v1), x4, dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert bmod.validate_bench_report(r_valid)[0] is True

    # P2-02 & P2-03: CUDA idle gate device index mismatch & garbage suffix rejected
    for bad_idle, b_dev in (
        ("CUDA:0 idle OK (util=0%, used=100 MiB)", "cuda:1"),
        ("CUDA:0 idle OK but GPU is busy", "cuda:0"),
        ("CUDA:invalid idle OK", "cuda:0"),
        ("nvidia-smi check skipped (", "cuda:0"),
    ):
        rc = copy.deepcopy(r_valid)
        rc["environment"]["backend"] = b_dev
        rc["environment"]["device_name"] = "Tesla T4"
        rc["environment"]["cuda_version"] = "12.4"
        rc["environment"]["idle_gate"] = bad_idle
        rc["environment"]["idle_gate_status"] = "idle_ok"
        rc["environment"]["idle_gate_device_index"] = int(b_dev.split(":")[1])
        assert bmod.validate_bench_report(rc)[0] is False

    # P2-04: `attach_bench_to_plan` writes `validated_workload_identity=None` when validation fails!
    cpu_g = GPU("cpu", F=1e12, BW=1e11, t=1e-6, arch="cpu", vendor="cpu", sm_count=1)
    plan_v1 = optmod.optimize_module(m_v1, x4, gpu=cpu_g, dtype="fp32", depth="graph")
    r_corrupt = copy.deepcopy(r_valid)
    r_corrupt["raw_samples_us"]["baseline"][0] = -1.0
    att_bad = bmod.attach_bench_to_plan(plan_v1, r_corrupt, expected_candidate=copy.deepcopy(m_v1))
    assert att_bad["external_evidence"]["paired_benchmark_validation"]["valid"] is False
    assert att_bad["external_evidence"]["paired_benchmark_validation"]["validated_workload_identity"] is None

    # P2-05: tampered `min_inference_iters` / `min_inference_blocks` rejected
    r_mi = copy.deepcopy(r_valid)
    r_mi["environment"]["min_inference_iters"] = 1
    assert bmod.validate_bench_report(r_mi)[0] is False

    # P2-06: tampered `fp32_reference_scope` rejected
    r_sc = copy.deepcopy(r_valid)
    r_sc["parity"]["fp32_reference_scope"] = "all_timing_iterations"
    assert bmod.validate_bench_report(r_sc)[0] is False

    # P2-07: missing `baseline_fp32_drift` rejected
    r_nd = copy.deepcopy(r_valid)
    del r_nd["parity"]["baseline_fp32_drift"]
    assert bmod.validate_bench_report(r_nd)[0] is False

    # P2-08: non-CUDA `side_stream_escape_detected=True` rejected with explicit backend-contradiction diagnostic
    r_ss = copy.deepcopy(r_valid)
    r_ss["environment"]["side_stream_escape_detected"] = True
    r_ss["paired_comparison"]["timing_valid"] = False
    ss_ok, _, ss_reason = bmod.validate_bench_report(r_ss)
    assert ss_ok is False and "non_cuda" in ss_reason

    # P2-09: leaf parity record with contradictory `n_tensors=0` + `n_elements_compared=500`, `n_metadata_leaves=-1`, or `n_non_tensor_leaves=True` rejected!
    bad_leaf = {
        "passed": True,
        "n_tensors": 0,
        "n_elements_compared": 500,
        "n_numeric_non_tensor_leaves": 0,
        "n_metadata_leaves": -1,
        "n_non_tensor_leaves": True,
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "max_norm_violation": 0.0,
        "has_nan_or_inf": False,
        "diff_overflow": False,
    }
    assert bmod._validate_leaf_parity_record(bad_leaf, name="same_dtype")[0] is False
    assert bmod._validate_leaf_parity_record(bad_leaf, name="timing_output_parity", is_aggregated=True)[0] is False


def test_r13_hardening_all_areas(tmp_path: Path) -> None:
    """Comprehensive regression lock-in for ALL Round 13 findings across Areas 3-6."""
    import copy
    import decimal
    import time as _time
    import numpy as np
    import proofline.bench as bmod
    import proofline.hw_evidence as hwmod
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.ptx_perf as ptxmod
    import proofline.reporting as repmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU

    h100 = GPU("H100-SXM5", F=989e12, BW=3350e9, t=1.5e-6, arch="sm90", vendor="nvidia", sm_count=132, smem_per_sm_kb=228.0)

    # =========================================================================
    # Area 3: megakernel.py (P1-01..P1-03, P2-01..P2-06)
    # =========================================================================
    # P1-01, P2-01, P2-06: Exact Fraction ledger prevents catastrophic float cancellation (2**54 + 1 vs 2**54 + 4)
    n_h0 = OpNode(id=0, name="s0", kind="pointwise", W_fwd=float(2**54) * h100.F * 1e-6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (264, 1024)})
    n_h1 = OpNode(id=1, name="s1", kind="pointwise", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (264, 1024)})
    dag_huge = ComputeDAG(name="huge_dag", dtype="bf16", nodes=[n_h0, n_h1], input_bytes=1024.0, output_bytes=1024.0, param_bytes=0.0)
    r_mk_huge = mkmod.analyze_inter_kernel_boundaries(dag_huge, h100, dtype="bf16")
    assert r_mk_huge["applicable"] is True
    assert r_mk_huge["t_megakernel_est_us_raw"] >= r_mk_huge["t_abs_floor_us_raw"]
    assert optmod.evaluate_megakernel_certification(r_mk_huge)["bounds_consistent"] is True

    # P1-02 & P1-03: Single-CTA stage gets NO Pass-3 c2p / tail-wave streaming; pointwise -> GEMM gets NO tail recovery!
    assert mkmod._edge_streaming_tile_ready_frac(
        {"family": "pointwise", "n_ctas": 1, "out_shape": (1, 4096), "op": "relu"},
        {"family": "pointwise", "n_ctas": 1, "out_shape": (1, 4096), "op": "relu"},
    ) == 0.0
    assert mkmod._edge_streaming_tile_ready_frac(
        {"family": "pointwise", "n_ctas": 133, "out_shape": (1, 4096), "op": "relu"},
        {"family": "gemm", "n_ctas": 133, "out_shape": (1, 4096), "op": "linear"},
    ) == 0.0
    n_pw = OpNode(id=0, name="pw", kind="pointwise", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=6e7, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (1, 4096)})
    n_mm = OpNode(id=1, name="mm", kind="matmul", W_fwd=1e9, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=6e7, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (1, 4096), "M": 1, "N": 4096, "K": 4096})
    dag_pw_mm = ComputeDAG(name="pw_mm", dtype="bf16", nodes=[n_pw, n_mm], input_bytes=8192.0, output_bytes=8192.0, param_bytes=33554432.0)
    r_pw_gemm = mkmod.analyze_inter_kernel_boundaries(dag_pw_mm, h100, dtype="bf16")
    assert r_pw_gemm["boundary_tax_breakdown_us"]["recoverable_tail_wave_bubble_us"] == 0.0

    # P2-02 & P2-03: softmax is shape-preserving reduction; axis resolver handles dim/axis
    assert mkmod._is_shape_preserving_reduction(OpNode(id=0, name="sm", kind="softmax", W_fwd=1e4, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e4, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (2, 8, 16)})) is True
    assert mkmod._resolve_reduction_axis({"dim": -1}, 3) == 2

    # P2-04 & P2-05: Unverified-coverage SMEM upper bound & regs provenance exposed!
    n_g0 = OpNode(id=0, name="g0", kind="matmul", W_fwd=1e11, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=2e8, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (264, 512), "M": 264, "N": 512, "K": 512})
    n_g1 = OpNode(id=1, name="g1", kind="matmul", W_fwd=1e11, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=2e8, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (264, 512), "M": 264, "N": 512, "K": 512})
    dag_g = ComputeDAG(name="g_dag", dtype="bf16", nodes=[n_g0, n_g1], input_bytes=270336.0, output_bytes=270336.0, param_bytes=1048576.0)
    r_unk = mkmod.analyze_inter_kernel_boundaries(dag_g, h100, dtype="bf16")
    assert "heuristic_peak_regs_per_thread" in r_unk["resource_wall"]
    assert "regs_source" in r_unk["resource_wall"]

    # =========================================================================
    # Area 4: optimizer.py & reporting.py (P1-01..P1-05, P2-01..P2-10)
    # =========================================================================
    # P1-04: `_raw_first` is strictly presence-based (explicit None never falls back to display key)
    assert optmod._raw_first({"x_raw": None, "x": 12.5}, "x_raw", "x") is None
    assert optmod._raw_first({"x": 12.5}, "x_raw", "x") == 12.5

    # P2-04: `_matches_serialized_ratio` immune to ambient Decimal precision=6
    with decimal.localcontext() as ctx_tiny:
        ctx_tiny.prec = 6
        assert optmod._matches_serialized_ratio(0.00149, 0.00149, is_raw=False, digits=2) is True

    # P1-01 & P1-02: Real Megakernel output passes round-trip certification cleanly
    cert_mk = optmod.evaluate_megakernel_certification(r_unk)
    assert cert_mk["applicable"] is True
    assert cert_mk["bounds_consistent"] is True

    # P1-03: Negative forward HBM_fused_MB rejected in BOTH forward and training blueprint completeness!
    bad_bp_fwd = {
        "status": "ok",
        "n_ops_unfused": 2,
        "n_kernels_fused": 1,
        "T_unfused_est_us": 10.0,
        "T_fused_est_us": 5.0,
        "HBM_unfused_MB": 4.0,
        "HBM_fused_MB": -1.0,
        "kernels": [{"kernel_id": "k0", "op_ids": [0, 1], "infeasible": False, "T_us": 5.0, "HBM_MB": 2.0}],
    }
    res_bp_fwd = optmod._validate_blueprint_completeness(bad_bp_fwd, include_backward=False, raw_dag_has_work=True)
    assert res_bp_fwd["manifest_complete"] is False
    assert any("HBM_fused_MB" in err for err in res_bp_fwd["completeness_errors"])

    # P2-05..P2-10 (`reporting.py`): huge >4300-digit ints safe in diff/markdown/HTML; legacy occupancy missing smem -> supported=False
    huge_i = 10**4500
    d_huge = repmod.diff_reports(
        {"T_stage_fwd_us": 10.0, "W_GFLOP": 1.0, "Q_fused_MB": 1.0, "extra_big": huge_i},
        {"T_stage_fwd_us": 10.0, "W_GFLOP": 1.0, "Q_fused_MB": 1.0, "extra_big": huge_i},
        max_regression_pct=5.0,
    )
    assert d_huge["gate_passed"] is True
    md_huge = repmod.format_diff_markdown(d_huge)
    assert "PASS" in md_huge
    html_huge = repmod.render_html_report({"model": "big", "device": "H100", "T_stage_fwd_us": 10.0, "big_int": huge_i})
    assert "big" in html_huge
    occ_missing = repmod._build_occupancy_cliff_series(
        {"device": "H100-SXM5", "kernel_schedules": [{"target": "mm", "best_schedule": {"num_warps": 4, "block_threads": 128}}]}
    )
    assert occ_missing["supported"] is False

    # =========================================================================
    # Area 5: hw_evidence.py & ptx_perf.py (P0-01..P0-10, P1-01..P1-16, P2-01..P2-11)
    # =========================================================================
    # P0-09 & P0-10: SASS contradictory address-register modifiers (`[R2.64.U32]`, `desc[UR4][R2.U32.S32]`) + TMA direction modifiers rejected!
    sass_bad_mod = (
        "Function : bad_mods\n"
        "/*0000*/ LDG.E.128 R0, [R2.64.U32] ;\n"
        "/*0010*/ LDG.E.128 R1, [R2.64.64] ;\n"
        "/*0018*/ LDGSTS.E.128 [R4], desc[UR4][R2.U32.S32] ;\n"
        "/*0020*/ UTMALDG.G2S.S2G [R4], desc[UR4][R6] ;\n"
        "/*0030*/ EXIT ;\n"
    )
    sp_bad = hwmod.parse_sass_dump(sass_bad_mod)
    k_bad = sp_bad["kernels"][0]["counts"]
    assert k_bad["ldg_total"] == 0 and k_bad["ldgsts_async"] == 0 and k_bad["tma_loads"] == 0
    assert k_bad["rejected_ldg_statements"] == 2 and k_bad["rejected_ldgsts_statements"] == 1 and k_bad["rejected_tma_load_statements"] == 1

    # P0-08: Producer-validator parity on contradictory GMEM zero-requests + explicit zero `gmem_load_sectors_per_req == 0.0` blocks CONFIRMED/REFUTED!
    ncu_zero_req = hwmod.parse_ncu_csv(
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","k0","l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","","100"\n'
        '"0","k0","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum","","0"\n'
    )
    assert ncu_zero_req["status"] != "ok"
    assert any("contradict" in str(w).lower() for w in ncu_zero_req.get("warnings", []))
    ok_bad_spr, err_bad_spr = hwmod._validate_preparsed_ncu(
        {
            "status": "ok",
            "evidence": "MEASURED",
            "kernels": [
                {
                    "kernel_name": "k0",
                    "parsed": True,
                    "gmem_load_sectors": 100.0,
                    "gmem_load_sectors_per_req": 0.0,
                }
            ],
        }
    )
    assert ok_bad_spr is False and "contradictory gmem_load_sectors_per_req=0" in str(err_bad_spr)
    rec_zero_spr = hwmod.reconcile_hardware_evidence(
        ncu_csv={
            "status": "ok",
            "evidence": "MEASURED",
            "kernels": [
                {
                    "kernel_name": "k0",
                    "parsed": True,
                    "gmem_load_sectors_per_req": 0.0,
                    "gmem_load_efficiency_pct": 100.0,
                }
            ],
        },
        device=h100,
    )
    coal_checks_zero = [c for c in rec_zero_spr.get("reconciliation_checks", []) if c.get("check") == "ncu_gmem_coalescing"]
    assert coal_checks_zero and coal_checks_zero[0]["status"] == "OBSERVATION_ONLY"

    # P1-01: All-numeric first unnamed wide NCU row (no ID col, blank Kernel Name) is NOT swallowed as a units row!
    ncu_wide_num = hwmod.parse_ncu_csv(
        '"Kernel Name","sm__warps_active.avg.pct_of_peak_sustained_active","dram__throughput.avg.pct_of_peak_sustained_elapsed"\n'
        '"","62.5","74.0"\n'
        '"k1","55.0","80.0"\n'
    )
    assert ncu_wide_num["status"] == "ok" and ncu_wide_num["n_kernels"] == 1
    assert ncu_wide_num["n_kernels_discovered"] == 2 and ncu_wide_num["aggregate"]["all_discovered_kernels_parsed"] is False

    # P0-03 & P0-04: Incomplete SASS + positive spill refutation round-trips cleanly through `_validate_preparsed_cache`, while zero-spill confirmation is vetoed!
    cdir_inc = tmp_path / "ind_inc"
    cdir_inc.mkdir()
    (cdir_inc / "k_00.ptxas.log").write_text(
        "ptxas info : Compiling entry function 'k_00' for 'sm_90'\n"
        "ptxas info : Used 64 registers, 16 bytes spill stores, 16 bytes spill loads\n",
        encoding="utf-8",
    )
    for i_s in range(18):
        body = f"Function : k_{i_s:02d}\n/*0000*/ LDL R0, [R1] ;\n/*0010*/ EXIT ;\n" if i_s == 0 else f"Function : k_{i_s:02d}\n/*0000*/ EXIT ;\n"
        (cdir_inc / f"k_{i_s:02d}.sass").write_text(body, encoding="utf-8")
    c_inc = hwmod.inspect_inductor_cache(cdir_inc)
    assert c_inc["status"] == "partial" and c_inc["any_compiled_spill"] is True
    assert c_inc["scan_telemetry"]["sass_inspection_complete"] is False
    ok_c_inc, _ = hwmod._validate_preparsed_cache(c_inc)
    assert ok_c_inc is True

    cdir_zero_inc = tmp_path / "ind_zero_inc"
    cdir_zero_inc.mkdir()
    (cdir_zero_inc / "k_00.ptxas.log").write_text(
        "ptxas info : Compiling entry function 'k_00' for 'sm_90'\n"
        "ptxas info : Used 32 registers, 0 bytes spill stores, 0 bytes spill loads\n",
        encoding="utf-8",
    )
    for i_s in range(18):
        (cdir_zero_inc / f"k_{i_s:02d}.sass").write_text(f"Function : k_{i_s:02d}\n/*0000*/ EXIT ;\n", encoding="utf-8")
    c_zero_inc = hwmod.inspect_inductor_cache(cdir_zero_inc)
    assert c_zero_inc["status"] == "partial" and c_zero_inc["any_compiled_spill"] is None
    assert c_zero_inc["scan_telemetry"]["sass_inspection_complete"] is False
    assert hwmod._validate_preparsed_cache(c_zero_inc)[0] is True

    # P0-07: Single unverified standalone ptxas blocks SASS zero-spill confirmation (`unverified_ptxas_variant`)!
    rec_ptx = hwmod.reconcile_hardware_evidence(
        ptxas_log="ptxas info : Compiling entry function 'k_single' for 'sm_90'\nptxas info : Used 48 registers, 0 bytes lmem\n",
        sass_dump="Function : k_single\n/*0000*/ EXIT ;\n",
        device=h100,
    )
    spill_chks_ptx = [c for c in rec_ptx.get("reconciliation_checks", []) if "spill" in str(c.get("check", ""))]
    assert spill_chks_ptx and spill_chks_ptx[0]["status"] == "UNVERIFIED"
    assert "unverified_ptxas_variant" in str(spill_chks_ptx[0].get("observed", ""))

    # P1-14..P1-16 & P2-09..P2-10: Triton AST scoping (`import`, `for`, `with`, walrus, `try/finally`, `break/else`, `*Starred` Config)
    triton_src = (
        "import triton\n"
        "import triton.language as tl\n"
        "if False:\n"
        "    DEAD_CONST = 999\n"
        "@triton.jit\n"
        "def k_ast(ptr):\n"
        "    for tl in range(1):\n"
        "        pass\n"
        "    if False:\n"
        "        tl.load(ptr)\n"
        "    try:\n"
        "        x = 1\n"
        "    finally:\n"
        "        y = 2\n"
        "    for i in range(2):\n"
        "        break\n"
        "    else:\n"
        "        tl.store(ptr, x)\n"
    )
    triton_path = tmp_path / "r13_triton_ast.py"
    triton_path.write_text(triton_src, encoding="utf-8")
    t_ast = ptxmod.inspect_inductor_kernels(triton_path)
    assert t_ast["n_inspected_triton_kernels"] == 1
    assert t_ast["kernels"][0]["kernel"] == "k_ast"
    assert t_ast["kernels"][0]["tl_loads"] == 0

    # =========================================================================
    # Area 6: bench.py (9 P0, 13 P1, 9 P2)
    # =========================================================================
    # P0-01: Divergent hidden storage writes outside logical tensor slice MUST FAIL parity!
    x_hidden = torch.zeros(8, dtype=torch.float32)[:4]

    class _R13HiddenBase(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.as_strided((8,), (1,), 0)[7] = 1.0
            return x + 1.0

    class _R13HiddenCand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.as_strided((8,), (1,), 0)[7] = 2.0
            return x + 1.0

    r_hid = bmod.benchmark_pair(_R13HiddenBase(), _R13HiddenCand(), x_hidden, dtype="fp32", backend="cpu", warmup=1, iters=2)
    assert r_hid["ok"] is True
    assert r_hid["parity"]["input_side_effect_parity"]["passed"] is False
    assert r_hid["parity_passed"] is False

    # P0-02: NumPy <-> Tensor shared memory rejected BOTH within input AND across module <-> input!
    a_np = np.arange(8, dtype=np.float32)
    x_from_np = torch.from_numpy(a_np)
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph((a_np, x_from_np))

    class _R13SharedNpMod(nn.Module):
        def __init__(self, arr: np.ndarray) -> None:
            super().__init__()
            self.a = arr

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.a[0] += 1.0
            return x.clone()

    r_np_xb = bmod.benchmark_pair(_R13SharedNpMod(a_np), _R13SharedNpMod(a_np), x_from_np, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_np_xb["ok"] is False and "overlapping" in r_np_xb["reason"].lower()

    # P0-03, P0-04, P0-05: `forward.__dict__`, `torch.foo = ...`, `torch.set_default_dtype`, and `IMPORT_NAME` refused under strong isolation!
    class _R13FnDictMut(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.forward.__dict__["last_value"] = 123
            return x + 1.0

    class _R13TorchAttrMut(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch.proofline_r13_probe = tuple(x.shape)
            return x + 1.0

    class _R13DefDtypeMut(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch.set_default_dtype(torch.float64)
            return x + 1.0

    class _R13ImportMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            import math as _m
            return x + float(_m.cos(0.0))

    x4 = torch.ones(4, dtype=torch.float32)
    for bad_cls in (_R13FnDictMut, _R13TorchAttrMut, _R13DefDtypeMut, _R13ImportMod):
        r_ref = bmod.benchmark_pair(bad_cls(), bad_cls(), x4, dtype="fp32", backend="cpu", warmup=0, iters=2)
        assert r_ref["ok"] is False, f"Expected strong-isolation refusal for {bad_cls.__name__}"
    assert not hasattr(torch, "proofline_r13_probe")
    assert "last_value" not in _R13FnDictMut.forward.__dict__
    # Even with allow_unisolated_module=True, default dtype is restored!
    orig_def_dt = torch.get_default_dtype()
    bmod.benchmark_pair(_R13DefDtypeMut(), _R13DefDtypeMut(), x4, dtype="fp32", backend="cpu", warmup=0, iters=2, allow_unisolated_module=True)
    assert torch.get_default_dtype() == orig_def_dt

    # P0-06 & P1-02: Hidden `_base` custom attr AND detached `_base` storage rejected!
    root_attr = torch.arange(8, dtype=torch.float32)
    root_attr.scale = 7
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph(root_attr[:4])
    root_det = torch.arange(8, dtype=torch.float32)
    v_det = root_det[:4]
    v_det.set_(torch.arange(4, dtype=torch.float32))
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph(v_det)

    # P0-07: Hashable custom Key holding tensor inside dict key & set fails closed!
    class _R13Key:
        def __init__(self, value: torch.Tensor) -> None:
            self.value = value

        def __hash__(self) -> int:
            return 1

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _R13Key)

    cmp_key_dict = bmod._compare_output_trees(
        bmod._freeze_to_cpu({_R13Key(torch.tensor([1.0])): torch.tensor([5.0])}),
        bmod._freeze_to_cpu({_R13Key(torch.tensor([999.0])): torch.tensor([5.0])}),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert cmp_key_dict["passed"] is False
    cmp_key_set = bmod._compare_output_trees(
        bmod._freeze_to_cpu((torch.tensor([5.0]), {_R13Key(torch.tensor([1.0]))})),
        bmod._freeze_to_cpu((torch.tensor([5.0]), {_R13Key(torch.tensor([999.0]))})),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert cmp_key_set["passed"] is False

    # P0-08: Replacing internal mutable sub-object `box.values = list(box.values)` detected as mutation!
    class _R13Box:
        def __init__(self) -> None:
            self.values = [1, 2, 3]

    class _R13BoxKeep(nn.Module):
        def forward(self, x: torch.Tensor, box: Any) -> torch.Tensor:
            return x + 1.0

    class _R13BoxSwap(nn.Module):
        def forward(self, x: torch.Tensor, box: Any) -> torch.Tensor:
            box.values = list(box.values)
            return x + 1.0

    r_box = bmod.benchmark_pair(_R13BoxKeep(), _R13BoxSwap(), (x4, _R13Box()), dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_box["ok"] is True
    assert r_box["parity"]["baseline_mutates_input"] is False
    assert r_box["parity"]["candidate_mutates_input"] is True
    assert r_box["parity_passed"] is False

    # P0-09 & P1-09: Unregistered `Sequential(r)` vs `Sequential(r, r)` distinct digests; 24-deep diamond runs in O(V+E)!
    class _R13UnregSeq(nn.Module):
        def __init__(self, twice: bool) -> None:
            super().__init__()
            r = nn.ReLU()
            self.blocks = [nn.Sequential(r, r) if twice else nn.Sequential(r)]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks[0](x)

    w_u1 = bmod.build_workload_identity(_R13UnregSeq(False), x4, dtype="fp32", eval_mode=True)
    w_u2 = bmod.build_workload_identity(_R13UnregSeq(True), x4, dtype="fp32", eval_mode=True)
    assert w_u1["baseline_param_digest"] != w_u2["baseline_param_digest"]

    m_dia: nn.Module = nn.Identity()
    for _ in range(24):
        m_dia = nn.Sequential(m_dia, m_dia)
    t0_d = _time.perf_counter()
    d_dia, _, _ = bmod._module_structure_fingerprint(m_dia, "fp32")
    assert d_dia is not None and (_time.perf_counter() - t0_d) < 2.0

    # P1-01: Live post-call mutation on `x._base.audit_tag = 1` detected in BOTH strong and compact snapshots!
    r_b0 = torch.zeros(8, dtype=torch.float32)
    v_b0 = r_b0[:4]
    sn_strong = bmod._snapshot_input_state((v_b0,))
    sn_comp = bmod._snapshot_single_tensor_post(v_b0, compact=True)
    v_b0._base.audit_tag = 1
    assert bmod._input_mutated(sn_strong, (v_b0,)) is True
    assert bmod._compact_tensor_snapshot_status(sn_comp) == "mutated"

    # P1-03 & P1-04: Object-dtype NumPy arrays rejected in `_validate_supported_input_graph`
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = torch.ones(4)
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph((torch.ones(4), obj_arr))

    # P1-05: `np.ma.MaskedArray` different masks MUST FAIL parity!
    ma_r = np.ma.array([1.0, 2.0], mask=[False, True])
    ma_c = np.ma.array([1.0, 2.0], mask=[False, False])
    cmp_ma = bmod._compare_output_trees(bmod._freeze_to_cpu(ma_r), bmod._freeze_to_cpu(ma_c), rtol=1e-5, atol=1e-5, require_dtype_match=True)
    assert cmp_ma["passed"] is False

    # P1-06: Logical leaf counts invariant to aliasing + unique_tensor_pairs_compared + output_alias_consistent!
    c_aliased = bmod._compare_output_trees(
        bmod._freeze_to_cpu((x4, x4)), bmod._freeze_to_cpu((x4, x4)), rtol=1e-5, atol=1e-5, require_dtype_match=True
    )
    c_unaliased = bmod._compare_output_trees(
        bmod._freeze_to_cpu((x4, x4)), bmod._freeze_to_cpu((x4.clone(), x4.clone())), rtol=1e-5, atol=1e-5, require_dtype_match=True
    )
    assert c_aliased["n_tensors"] == c_unaliased["n_tensors"] == 2
    assert c_aliased["n_elements_compared"] == c_unaliased["n_elements_compared"] == 8
    assert c_aliased["unique_tensor_pairs_compared"] == 1 and c_unaliased["unique_tensor_pairs_compared"] == 2
    assert c_aliased["output_alias_consistent"] is True and c_unaliased["output_alias_consistent"] is False

    # P1-07, P1-08, P1-10: O(N) DAG complexity on compact tensor custom attrs, `_typed_key`, and 200-deep strong history!
    z_dag: Any = [0]
    for _ in range(25):
        z_dag = [z_dag, z_dag]
    t_dag = torch.ones(2)
    t_dag.payload = z_dag
    t0_c = _time.perf_counter()
    assert bmod._snapshot_tensor_custom_attrs_compact(t_dag) is not None and (_time.perf_counter() - t0_c) < 2.0
    zt: Any = (1,)
    for _ in range(22):
        zt = (zt, zt)
    t0_k = _time.perf_counter()
    tk1 = bmod._typed_key(zt)
    tk2 = bmod._typed_key(zt)
    assert tk1 == tk2 and hash(tk1) == hash(tk2) and (_time.perf_counter() - t0_k) < 2.0
    z_chain: Any = [0]
    for _ in range(200):
        z_chain = [z_chain]
    t0_h = _time.perf_counter()
    bs_ch = bmod._snapshot_input_state(((z_chain,), {}))
    o_sn_ch, s_oid_ch, o_mut_ch, o_t_ch = bmod._extract_orig_snaps_for_history(bs_ch, compact=False)
    h_ch = bmod._finalize_history_audit_entry(o_sn_ch, s_oid_ch, [((z_chain,), {})], compact=False, orig_mut_snaps=o_mut_ch, orig_t_objs=o_t_ch)
    assert bmod._history_entry_status(h_ch) == "clean" and (_time.perf_counter() - t0_h) < 2.0

    # P1-11 & P1-12: Nested finally restores FP32 even if exit getter raises; Baseline->high + Candidate->highest never emits IDENTICAL_TO_SAME_DTYPE!
    if hasattr(torch, "get_float32_matmul_precision") and hasattr(torch, "set_float32_matmul_precision"):
        orig_mp_13 = torch.get_float32_matmul_precision()
        orig_getter = torch.get_float32_matmul_precision
        try:
            torch.set_float32_matmul_precision("medium")
            calls_g = [0]
            def _flaky_getter() -> str:
                calls_g[0] += 1
                if calls_g[0] >= 3:
                    raise RuntimeError("simulated exit getter failure")
                return orig_getter()
            torch.get_float32_matmul_precision = _flaky_getter  # type: ignore[assignment]
            with bmod._strict_fp32_precision(torch.device("cpu")) as ps_flaky:
                pass
            torch.get_float32_matmul_precision = orig_getter  # type: ignore[assignment]
            assert ps_flaky["verified"] is False
            assert torch.get_float32_matmul_precision() == "medium"

            torch.set_float32_matmul_precision("highest")
            class _R13SwitchHigh(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    torch.set_float32_matmul_precision("high")
                    return x @ x
            class _R13RestoreHighest(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    y = x @ x
                    torch.set_float32_matmul_precision("highest")
                    return y
            r_sw = bmod.benchmark_pair(
                _R13SwitchHigh(), _R13RestoreHighest(), torch.ones(4, 4), dtype="fp32", backend="cpu", warmup=0, iters=2, allow_unisolated_module=True
            )
            assert r_sw["ok"] is True
            assert r_sw["parity"]["fp32_reference"]["status"] != "IDENTICAL_TO_SAME_DTYPE"
        finally:
            torch.get_float32_matmul_precision = orig_getter  # type: ignore[assignment]
            torch.set_float32_matmul_precision(orig_mp_13)

    # P1-13: Python scalar subclass (`TaggedInt`) exact class + custom attrs enforced!
    class _R13TaggedInt(int):
        pass
    ti_a = _R13TaggedInt(1)
    ti_a.label = "baseline"
    ti_b = _R13TaggedInt(1)
    ti_b.label = "candidate"
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(ti_a), bmod._freeze_to_cpu(ti_b), rtol=0.0, atol=0.0, require_dtype_match=True)["passed"] is False
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(ti_a), 1, rtol=0.0, atol=0.0, require_dtype_match=True)["passed"] is False

    # P2-01..P2-09: GPU suffixes, ndarray C vs F layout digest, huge backend index, timing leaf counts, cuda_rng_restore_failed, negative display latency, contradictory special FP32 fields!
    for bad_g13 in ("cuda0x", "gpu0abc", "device1foo"):
        assert bmod._normalize_gpu_model_tokens(bad_g13) is None
    w_c = bmod.build_workload_identity(nn.Identity(), (x4, np.zeros((4, 4), order="C")), dtype="fp32", eval_mode=True)
    w_f = bmod.build_workload_identity(nn.Identity(), (x4, np.zeros((4, 4), order="F")), dtype="fp32", eval_mode=True)
    assert w_c["input_layout_digest"] != w_f["input_layout_digest"]

    m_lin13 = nn.Linear(4, 4, bias=False)
    r_ok13 = bmod.benchmark_pair(m_lin13, copy.deepcopy(m_lin13), x4, dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert bmod.validate_bench_report(r_ok13)[0] is True
    assert "cuda_rng_restore_failed" in r_ok13["environment"]
    assert "n_tensors" in r_ok13["parity"]["timing_output_parity"]
    assert "min_n_tensors" in r_ok13["parity"]["timing_output_parity"]
    assert "n_metadata_leaves" in r_ok13["parity"]["timing_output_parity"]

    # P2-04: missing or inflated `n_non_tensor_leaves` rejected!
    r_nt_miss = copy.deepcopy(r_ok13)
    del r_nt_miss["parity"]["same_dtype"]["n_non_tensor_leaves"]
    assert bmod.validate_bench_report(r_nt_miss)[0] is False
    r_nt_big = copy.deepcopy(r_ok13)
    r_nt_big["parity"]["same_dtype"]["n_non_tensor_leaves"] = 10**9
    assert bmod.validate_bench_report(r_nt_big)[0] is False

    # P2-05: Huge backend device index returns (False, ...) without raising ValueError!
    r_huge_idx = copy.deepcopy(r_ok13)
    r_huge_idx["environment"]["backend"] = "cuda:" + "9" * 5000
    assert bmod.validate_bench_report(r_huge_idx)[0] is False

    # P2-08: Negative rounded display latency rejected!
    r_neg_us = copy.deepcopy(r_ok13)
    r_neg_us["raw_samples_us"]["baseline"] = [0.0004] * 4
    r_neg_us["raw_samples_us"]["candidate"] = [0.0004] * 4
    r_neg_us["baseline_us"]["min_us"] = -0.001
    assert bmod.validate_bench_report(r_neg_us)[0] is False

    # P2-09: Contradictory numeric fields on special FP64 skip record rejected!
    r_fp64 = bmod.benchmark_pair(m_lin13, copy.deepcopy(m_lin13), x4.double(), dtype="fp64", backend="cpu", warmup=1, iters=4)
    assert bmod.validate_bench_report(r_fp64)[0] is True
    r_fp64_bad = copy.deepcopy(r_fp64)
    r_fp64_bad["parity"]["fp32_reference"]["has_nan_or_inf"] = True
    r_fp64_bad["parity"]["fp32_reference"]["max_abs_diff"] = 999.0
    assert bmod.validate_bench_report(r_fp64_bad)[0] is False


def test_r14_hardening_all_areas(tmp_path: Path) -> None:
    """Comprehensive regression lock-in for ALL Round 14 findings across Areas 3-6."""
    import copy
    import math
    import time as _time
    import numpy as np
    import proofline.bench as bmod
    import proofline.hw_evidence as hwmod
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.ptx_perf as ptxmod
    import proofline.reporting as repmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode

    # === Area 3: megakernel exact integer/Fraction precision ===
    d_mk = ComputeDAG(
        name="r14_mk",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="mm0", kind="matmul", W_fwd=8192.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1024.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (16, 16), "M": 16, "N": 16, "K": 16}),
            OpNode(id=1, name="mm1", kind="matmul", W_fwd=8192.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1024.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (16, 16), "M": 16, "N": 16, "K": 16}),
        ],
        input_bytes=512.0,
        output_bytes=512.0,
        param_bytes=0.0,
    )
    mk_exact = mkmod.analyze_inter_kernel_boundaries(d_mk, "h100", grid_drain_us_override=(2**54 + 3))
    assert mk_exact["applicable"] is True
    assert mk_exact["t_megakernel_est_us_raw"] >= 0.0

    # === Area 4: optimizer & reporting completeness / containment / budget / diff ===
    bp_neg_bwd = {
        "status": "ok",
        "trace_error": None,
        "eval_mode": False,
        "n_ops_unfused": 1,
        "n_kernels_fused": 1,
        "kernels": [{"kernel_id": "F0", "op_ids": [0], "infeasible": False}],
        "backward_kernels": [{"kernel_id": "B0", "infeasible": False}],
        "T_fused_est_us": 20.0,
        "HBM_fused_MB": 2.0,
        "training_step_summary": {
            "memory_budget_exceeded": False,
            "saved_activations_planned_mb": 10.0,
            "t_step_unfused_us": 40.0,
            "t_step_fused_us": 25.0,
            "total_hbm_unfused_mb": 10.0,
            "total_hbm_fused_mb": 5.0,
            "t_bwd_fused_overlapped_us_raw": -5.0,
        },
    }
    val_neg = optmod._validate_blueprint_completeness(bp_neg_bwd, include_backward=True, raw_dag_has_work=True, eval_mode=False)
    assert val_neg["whole_plan_feasible"] is False

    bp_cont = copy.deepcopy(bp_neg_bwd)
    bp_cont["training_step_summary"]["t_bwd_fused_overlapped_us_raw"] = 30.0
    bp_cont["training_step_summary"]["t_step_fused_us"] = 25.0
    val_cont = optmod._validate_blueprint_completeness(bp_cont, include_backward=True, raw_dag_has_work=True, eval_mode=False)
    assert val_cont["whole_plan_feasible"] is False

    huge_rep_a = {"T_stage_fwd_us": 10**5000}
    huge_rep_b = {"T_stage_fwd_us": 10**5000 + 1}
    d_huge = repmod.diff_reports(huge_rep_a, huge_rep_b, primary_metric="T_stage_fwd_us", max_regression_pct=0.0)
    assert isinstance(d_huge["gate_passed"], bool)

    # === Area 5: hw_evidence & ptx_perf ===
    assert hwmod._validate_preparsed_ptxas({"status": "ok", "evidence": "PARTIAL", "n_kernels": 0, "kernels": [], "parse_errors": []})[0] is False
    assert hwmod._validate_preparsed_ptxas({"status": "ok", "evidence": "COMPILED", "n_kernels": 1, "kernels": [{}], "parse_errors": []})[0] is False
    assert hwmod._sass_ldsm_reg_multiplicity("LDSM.16.M88.4") == 4
    assert hwmod._sass_ldsm_reg_multiplicity("LDSM.16.M88.2") == 2

    ncu_bad_unit = (
        "Kernel Name,Metric Name,gmem__sectors.sum,gmem__requests.sum\n"
        "k0,123.4,100,10\n"
    )
    ncu_bad_rep = hwmod.parse_ncu_csv(ncu_bad_unit)
    assert ncu_bad_rep["status"] != "ok"

    sass_arch_conflict = (
        "arch = sm_90\n"
        "Function : k_bad\n"
        '.headerflags @"EF_CUDA_SM80"\n'
        "/*0000*/ LDG.E R2, [R4];\n"
        "/*0010*/ UTMASTG.E.G2S.S2G [R6], R2;\n"
        "/*0020*/ LDGSTS.E.64 [R8], [R10];\n"
    )
    sass_rep_c = hwmod.parse_sass_dump(sass_arch_conflict)
    assert sass_rep_c["architecture_conflict"] is True
    assert sass_rep_c["kernels"][0]["arch_conflict"] is True

    triton_src = (
        "import triton\n"
        "import triton.language as tl\n"
        "@triton.jit\n"
        "def k_r14(x_ptr, n, BLOCK: tl.constexpr):\n"
        "    if False:\n"
        "        tl.load(x_ptr)\n"
        "    else:\n"
        "        v = 1 if True else tl.load(x_ptr)\n"
        "    return\n"
        "    tl.store(x_ptr, v)\n"
    )
    insp_r14 = ptxmod.inspect_inductor_kernels(triton_src)
    assert insp_r14["n_inspected_triton_kernels"] == 1
    assert insp_r14["kernels"][0]["tl_loads"] == 0 and insp_r14["kernels"][0]["tl_stores"] == 0

    # === Area 6: bench hardening ===
    # P0-02: reject tensor with existing .grad
    x_with_grad = torch.ones(4, requires_grad=True)
    x_with_grad.grad = torch.ones(4)
    m_id = nn.Identity()
    with pytest.raises((ValueError, TypeError)):
        bmod.benchmark_pair(m_id, copy.deepcopy(m_id), (x_with_grad,), dtype="fp32", backend="cpu", warmup=1, iters=4)

    # P0-01: +0.0 vs -0.0 in timing parity caught via typed_full_storage raw_sha256!
    class _SignZeroFlip(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            if self.calls >= 4:
                with torch.no_grad():
                    x[0] = -0.0
            return x * 2.0

    r_sz = bmod.benchmark_pair(lambda x: x * 2.0, _SignZeroFlip(), (torch.zeros(4),), dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert r_sz["parity_passed"] is False

    # P0-03/04: ndarray C vs F layout preserved across cloning
    arr_f = np.asfortranarray(np.arange(12, dtype=np.float32).reshape(3, 4))
    arr_fc = bmod._clone_ndarray_preserve_layout(arr_f)
    assert arr_fc.strides == arr_f.strides and arr_fc.flags["F_CONTIGUOUS"] is True

    # P0-06: scalar subclass base extraction immune to overridden __int__/__float__
    class _LyingInt(int):
        def __int__(self) -> int:
            return 999

    assert bmod._extract_scalar_subclass_base(_LyingInt(7)) == ("int", int, 7)

    # P1-08: singleton non-unit-stride tensor hashing & bit identity
    x_s1 = torch.arange(8, dtype=torch.float32)[::8]
    assert len(bmod._tensor_content_sha256(x_s1)) == 64
    assert bmod._tensors_bit_identical(x_s1, x_s1.clone()) is True

    # P1-05/06: MaskedArray fill_value/optinfo counted as metadata, NOT numeric leaves
    ma_a = np.ma.masked_array([1.0, 2.0], mask=[False, True], fill_value=9.0)
    ma_b = np.ma.masked_array([1.0, 2.0], mask=[False, True], fill_value=10.0)
    ma_cmp = bmod._compare_output_trees(bmod._freeze_to_cpu(ma_a), bmod._freeze_to_cpu(ma_b), rtol=0.0, atol=0.0, require_dtype_match=True)
    assert ma_cmp["passed"] is False and ma_cmp["n_numeric_non_tensor_leaves"] == 0

    # P1-09: unified memoized O(N) _post_call_input_continuity_bundle on deep aliased chain
    chain: Any = [torch.ones(2)]
    for _ in range(40):
        chain = [chain, chain]
    snap_chain = bmod._snapshot_input_state((chain,))
    t0_b = _time.perf_counter()
    bmod._post_call_input_continuity_bundle(snap_chain, (chain,), "fp32")
    assert (_time.perf_counter() - t0_b) < 2.0

    # P1-10: wide alias list [x] * 100_000 exceeds strong history budget
    wide_in = [torch.ones(2)] * 100_000
    assert bmod._estimate_strong_history_entry_bytes(wide_in) > 64 * 1024 * 1024

    # P2-01/02: bogus GPU strings & multi-VRAM specs rejected
    for bad_gpu14 in ("abc123", "placeholder99", "NVIDIA A100 40GB 80GB", "titan"):
        assert bmod._normalize_gpu_model_tokens(bad_gpu14) is None
    assert bmod._gpu_devices_match("NVIDIA A100 40GB 80GB", "NVIDIA A100 40GB 80GB") is False

    # P2-03..07: validator closes newly tightened parity & mutation contradictions
    m_v14 = nn.Linear(4, 4, bias=False)
    r_ok14 = bmod.benchmark_pair(m_v14, copy.deepcopy(m_v14), torch.randn(2, 4), dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert bmod.validate_bench_report(r_ok14)[0] is True

    r_miss_utp = copy.deepcopy(r_ok14)
    del r_miss_utp["parity"]["same_dtype"]["unique_tensor_pairs_compared"]
    assert bmod.validate_bench_report(r_miss_utp)[0] is False

    r_miss_min = copy.deepcopy(r_ok14)
    del r_miss_min["parity"]["timing_output_parity"]["min_n_tensors"]
    assert bmod.validate_bench_report(r_miss_min)[0] is False

    r_bad_f32v = copy.deepcopy(r_ok14)
    r_bad_f32v["parity"]["fp32_reference"]["output_precision_verified"] = False
    assert bmod.validate_bench_report(r_bad_f32v)[0] is False

    r_bad_pwm = copy.deepcopy(r_ok14)
    r_bad_pwm["environment"]["post_warmup_mutation_detected"] = True
    assert bmod.validate_bench_report(r_bad_pwm)[0] is False

    r_bad_raw = copy.deepcopy(r_ok14)
    r_bad_raw["baseline_us"]["median_us_raw"] = float("nan")
    assert bmod.validate_bench_report(r_bad_raw)[0] is False


def test_r15_hardening_all_areas(tmp_path: Path) -> None:
    """Comprehensive regression lock-in for ALL Round 15 findings across Areas 3-6."""
    import copy
    import json
    import time as _time
    import numpy as np
    import proofline.bench as bmod
    import proofline.hw_evidence as hwmod
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.ptx_perf as ptxmod
    import proofline.reporting as repmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU

    h100 = GPU("H100-SXM5", F=989e12, BW=3350e9, t=1.5e-6, arch="sm90", vendor="nvidia", sm_count=132, smem_per_sm_kb=228.0)

    # =========================================================================
    # Area 3: megakernel.py
    # =========================================================================
    assert mkmod._opt_exact_nonneg(-1.0) is None
    assert mkmod._opt_exact_nonneg(0.0) == 0
    n_neg = OpNode(id=0, name="bad", kind="pointwise", W_fwd=1e5, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (4, 64)})
    dag_neg = ComputeDAG(name="neg_pb", dtype="bf16", nodes=[n_neg], input_bytes=512.0, output_bytes=512.0, param_bytes=-1.0)
    with pytest.raises(ValueError):
        mkmod.analyze_inter_kernel_boundaries(dag_neg, h100, dtype="bf16")

    assert mkmod._norm_family_matches({"instancenorm", "2d"}, "instancenorm_2d") == "instancenorm"
    assert mkmod._resolve_instancenorm_channel_axis({"instancenorm2d"}, 3, {"out_shape": (3, 32, 32), "weight_shape": (3,)}) == 0
    assert mkmod._resolve_instancenorm_channel_axis({"instancenorm2d"}, 4, {"out_shape": (2, 3, 32, 32), "weight_shape": (3,)}) == 1

    # =========================================================================
    # Area 4: optimizer.py & reporting.py
    # =========================================================================
    def _mk_bp_r15() -> dict[str, Any]:
        return {
            "status": "ok",
            "applicable": True,
            "certified_feasible": True,
            "bounds_consistent": True,
            "scope": "forward_train",
            "n_ops_unfused": 1,
            "n_kernels_fused": 1,
            "T_unfused_est_us": 100.0,
            "T_fused_est_us": 40.0,
            "HBM_unfused_MB": 8.0,
            "HBM_fused_MB": 2.0,
            "memory_budget_mb": 100.0,
            "kernels": [{"kernel_id": "k_fwd0", "op_ids": [0], "infeasible": False, "t_est_us": 40.0}],
            "backward_kernels": [{"kernel_id": "k_bwd0", "infeasible": False, "t_est_us": 30.0}],
            "training_step_summary": {
                "memory_budget_exceeded": False,
                "saved_activations_store_all_mb": 60.0,
                "saved_activations_planned_mb": 50.0,
                "t_step_unfused_us": 180.0,
                "t_step_fused_us": 70.0,
                "total_hbm_unfused_mb": 10.0,
                "total_hbm_fused_mb": 4.0,
                "n_fwd_kernels": 1,
                "n_bwd_kernels": 1,
                "t_bwd_fused_overlapped_us": 30.0,
                "memory_budget_mb": 100.0,
            },
        }

    assert optmod.evaluate_blueprint_step_certification(_mk_bp_r15())["certified"] is True
    bp_bad_step = _mk_bp_r15()
    bp_bad_step["training_step_summary"]["t_step_fused_us"] = 55.0  # < 40.0 + 30.0 sequential phase sum!
    assert optmod.evaluate_blueprint_step_certification(bp_bad_step)["certified"] is False
    bp_zero_bwd = _mk_bp_r15()
    bp_zero_bwd["training_step_summary"]["t_bwd_fused_overlapped_us"] = 0.0
    bp_zero_bwd["backward_kernels"][0]["t_est_us"] = 0.0
    assert optmod.evaluate_blueprint_step_certification(bp_zero_bwd)["certified"] is False
    bp_up_oom = _mk_bp_r15()
    bp_up_oom["upstream_memory_budget_mb"] = 40.0  # < saved_activations_planned_mb=50.0!
    assert optmod.evaluate_blueprint_step_certification(bp_up_oom)["certified"] is False
    assert optmod._infer_blueprint_scope({"phase": "eval"}) == (False, True)
    assert optmod._infer_blueprint_scope({"phase": "forward_train"}) == (False, False)
    assert optmod._infer_blueprint_scope({"phase": "train_fwd_bwd"}) == (True, False)
    assert optmod._infer_blueprint_scope({"phase": "eval_mode_fwd_bwd"}) == (True, True)

    # =========================================================================
    # Area 5: hw_evidence.py & ptx_perf.py
    # =========================================================================
    # Duplicate JSON key rejection + LDSM bare digit rejection + SMEM monotonicity
    bad_json_f = tmp_path / "dup.json"
    bad_json_f.write_text('{"name": "k0", "n_spills": 0, "n_spills": 1}', encoding="utf-8")
    parsed_dup, dup_err = hwmod._parse_triton_meta_json(bad_json_f)
    assert parsed_dup is None and dup_err is not None

    ldsm_bad = hwmod.parse_sass_dump("Function : k_ldsm_r15\n/*0000*/ LDSM.8.MT88 R0, [R2] ;\n/*0010*/ EXIT ;\n")
    assert ldsm_bad["status"] == "parse_error" or (
        ldsm_bad["kernels"] and ldsm_bad["kernels"][0]["counts"]["rejected_statements"] >= 1
    )
    sass_vsm = hwmod.parse_sass_dump(
        "\tcode for sm_120\n\t.target\tsm_120\n\tFunction : k_vsm\n"
        '\t.headerflags\t@"EF_CUDA_SM120 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM90)"\n'
        "/*0000*/ EXIT ;\n"
    )
    assert sass_vsm["architecture_conflict"] is False and sass_vsm["detected_arch"] == "sm_120"

    # P1-12/13/14/15 & P2-06/07/08/09/10 AST walker hardening
    ast_p = tmp_path / "r15_ast_hardening.py"
    ast_p.write_text(
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\n"
        "def k_live(x_ptr, BLOCK_M: tl.constexpr = 64):\n"
        "    from foo import BLOCK_M\n"
        "    tl.load(x_ptr + tl.arange(0, 4))\n"
        "@triton.jit\n"
        "def k_shadow(x_ptr):\n"
        "    tl.load(x_ptr)\n"
        "@triton.jit\n"
        "def k_shadow(x_ptr):\n"
        "    tl.store(x_ptr, 0)\n"
        "def wrapper(c):\n"
        "    return 0\n"
        "    async_compile.triton('dead_k', '@triton.jit\\ndef dead_k(): pass')\n"
        "for _ in range(1):\n"
        "    pass\n"
        "else:\n"
        "    async_compile.triton('ok_else', 'import triton\\n@triton.jit\\ndef ok_else(): pass')\n"
        "async_compile.triton('k_fin', '''\n"
        "import triton\n"
        "@triton.jit\n"
        "def k_fin(): pass\n"
        "for _ in [1]:\n"
        "    try:\n"
        "        break\n"
        "    finally:\n"
        "        k_fin = 1\n"
        "''')\n"
        "async_compile.triton('k_lb', '''\n"
        "import triton\n"
        "@triton.jit\n"
        "def k_lb(): pass\n"
        "while True:\n"
        "    if c:\n"
        "        break\n"
        "    k_lb = 1\n"
        "''')\n"
        "async_compile.triton('k_mg', '''\n"
        "import triton\n"
        "@triton.jit\n"
        "def k_mg(): pass\n"
        "match x:\n"
        "    case k_mg if False:\n"
        "        pass\n"
        "''')\n"
        "async_compile.triton('k_aw', '''\n"
        "import triton\n"
        "@triton.jit\n"
        "def k_aw(): pass\n"
        "arr[(k_aw := 0)] += 1\n"
        "''')\n",
        encoding="utf-8",
    )
    res_ast15 = ptxmod.inspect_inductor_kernels(ast_p)
    k_names15 = [k["kernel"] for k in res_ast15["kernels"]]
    assert "dead_k" not in k_names15
    assert "ok_else" in k_names15
    assert k_names15.count("k_shadow") == 1
    k_sh = next(k for k in res_ast15["kernels"] if k["kernel"] == "k_shadow")
    assert k_sh["tl_stores"] == 1 and k_sh["tl_loads"] == 0
    k_lv = next(k for k in res_ast15["kernels"] if k["kernel"] == "k_live")
    assert "BLOCK_M" not in k_lv["source_blocks"]  # invalidated by `from foo import BLOCK_M`!
    emb_err_txt = "\n".join(res_ast15["embedded_parse_errors"])
    for req_ep in ("k_fin", "k_lb", "k_mg", "k_aw"):
        assert req_ep in emb_err_txt

    # =========================================================================
    # Area 6: bench.py
    # =========================================================================
    x4 = torch.ones(4, dtype=torch.float32)

    # P0-01: same-bit distinct NaN dict/set keys fail closed
    nan1, nan2 = float("nan"), float("nan")
    cmp_nan_d = bmod._compare_output_trees(
        bmod._freeze_to_cpu({nan1: torch.tensor([1.0]), nan2: torch.tensor([2.0])}),
        bmod._freeze_to_cpu({nan1: torch.tensor([1.0]), nan2: torch.tensor([2.0])}),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert cmp_nan_d["passed"] is False

    # P0-02: output aliasing mismatch fails parity
    cmp_al = bmod._compare_output_trees(
        bmod._freeze_to_cpu((x4, x4)),
        bmod._freeze_to_cpu((x4.clone(), x4.clone())),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert cmp_al["passed"] is False and cmp_al["output_alias_consistent"] is False

    # P0-03: module carrying .grad refused BEFORE deepcopy
    m_grad = nn.Linear(4, 4, bias=False)
    m_grad.weight.grad = torch.ones_like(m_grad.weight)
    assert bmod._prepare_isolated_target(m_grad, torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"

    # P0-04: delayed .grad mutation caught in compact & strong history
    class _R15DelayedGradMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.saved = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.saved is None:
                self.saved = x
            else:
                with torch.enable_grad():
                    self.saved.requires_grad_(True)
                    (self.saved * 2.0).sum().backward()
            return x + 1.0

    orig_b_r15 = bmod._HISTORY_STRONG_BUDGET_BYTES
    try:
        bmod._HISTORY_STRONG_BUDGET_BYTES = 1
        r_dg = bmod.benchmark_pair(_R15DelayedGradMod(), _R15DelayedGradMod(), x4, dtype="fp32", backend="cpu", warmup=1, iters=2)
        assert r_dg["ok"] is True and r_dg["paired_comparison"]["timing_valid"] is False
    finally:
        bmod._HISTORY_STRONG_BUDGET_BYTES = orig_b_r15

    # P0-05 & P0-06: ndarray .base root preserved & shared across top-level + custom box
    class _NpBox:
        def __init__(self, a: np.ndarray) -> None:
            self.a = a

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _NpBox) and bool(np.array_equal(self.a, other.a))

    np_root = np.arange(8, dtype=np.float32)
    np_view = np_root[2:6]
    np_cloned, box_cloned = bmod._clone_graph((np_view, _NpBox(np_view)))
    assert np_cloned is box_cloned.a
    assert isinstance(np_cloned.base, np.ndarray) and np_cloned.base.dtype == np_root.dtype and np_cloned.base.shape == np_root.shape

    # P0-07: helper function with STORE_ATTR refused BEFORE mutating shared function object
    def _helper_store_attr(v: torch.Tensor) -> torch.Tensor:
        _helper_store_attr.calls += 1
        return v

    _helper_store_attr.calls = 0

    class _HelperMutMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _helper_store_attr(x)

    assert bmod._prepare_isolated_target(_HelperMutMod(), torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"
    assert _helper_store_attr.calls == 0

    # P1-02 & P1-06 & P1-07: fast O(N) frozenset diamond signature, structured np.void(<f2), custom key list(f16)
    fs_dia: Any = frozenset({1})
    for i_f in range(20):
        fs_dia = frozenset({fs_dia, (fs_dia, i_f)})
    t0_fs = _time.perf_counter()
    assert bmod._canonical_input_signature((fs_dia,), "fp32", True) is not None and (_time.perf_counter() - t0_fs) < 2.0

    np_void_arr = np.zeros(2, dtype=[("score", "<f2")])
    assert bmod._all_float_leaves_are_fp32(bmod._freeze_to_cpu(np_void_arr)) is False

    class _KeyWithList:
        def __init__(self, items: list[torch.Tensor]) -> None:
            self.items = items

        def __hash__(self) -> int:
            return 1

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _KeyWithList)

    assert bmod._all_float_leaves_are_fp32(bmod._freeze_to_cpu({_KeyWithList([torch.ones(2, dtype=torch.float16)]): torch.ones(2)})) is False

    # P1-13 & P2-01..03 & P2-08
    m_v15 = nn.Linear(4, 4, bias=False)
    rep15 = bmod.benchmark_pair(m_v15, copy.deepcopy(m_v15), torch.randn(2, 4), dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert bmod.validate_bench_report(rep15)[0] is True
    rep_bad_zero_rel = copy.deepcopy(rep15)
    rep_bad_zero_rel["parity"]["same_dtype"]["max_abs_diff"] = 1e-4
    rep_bad_zero_rel["parity"]["same_dtype"]["max_rel_diff"] = 0.0
    rep_bad_zero_rel["parity"]["same_dtype"]["max_norm_violation"] = 0.0
    assert bmod.validate_bench_report(rep_bad_zero_rel)[0] is False

    assert bmod._normalize_gpu_model_tokens("Quadro RTX") is None
    assert bmod._normalize_gpu_model_tokens("80GB A100") is None
    assert bmod._gpu_devices_match("RX7900XT", "AMD Radeon RX 7900 XT") is True
    assert bmod._gpu_devices_match("RTX 4090Ti", "NVIDIA GeForce RTX 4090 Ti") is True

    with pytest.raises(ValueError):
        bmod.build_workload_identity(m_v15, x4, dtype=None, eval_mode=True)
    with pytest.raises(ValueError):
        bmod.build_workload_identity(m_v15, x4, dtype=torch.int8, eval_mode=True)


def test_r16_hardening_all_areas(tmp_path: Path) -> None:
    """Comprehensive regression lock-in for ALL Round 16 findings across Areas 3-6."""
    import collections
    import copy
    import time as _time
    import numpy as np
    import torch
    import torch.nn as nn
    import proofline.bench as bmod
    import proofline.hw_evidence as hwmod
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.ptx_perf as ptxmod
    import proofline.reporting as repmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU

    h100 = GPU("H100-SXM5", F=989e12, BW=3350e9, t=1.5e-6, arch="sm90", vendor="nvidia", sm_count=132, smem_per_sm_kb=228.0)

    # =========================================================================
    # Area 3: megakernel.py
    # =========================================================================
    assert mkmod._opt_exact_nonneg(0.0) == 0
    n_bad_w = OpNode(
        id=0, name="lin", kind="linear", W_fwd=1e8, W_bwd_dx=0.0, W_bwd_dw=0.0,
        Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(),
        attrs={"out_shape": (64, 64), "in_shape": (64, 64), "static_weight_bytes": -4},
    )
    n_bad_w2 = OpNode(
        id=1, name="act", kind="relu", W_fwd=1e5, W_bwd_dx=0.0, W_bwd_dw=0.0,
        Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,),
        attrs={"out_shape": (64, 64)},
    )
    with pytest.raises(ValueError):
        mkmod.analyze_inter_kernel_boundaries(
            ComputeDAG(name="neg_w", dtype="bf16", nodes=[n_bad_w, n_bad_w2], input_bytes=512.0, output_bytes=512.0),
            h100,
            dtype="bf16",
        )
    assert mkmod._norm_family_matches({"rmsnorm"}, "rmsnorm") == "rmsnorm"
    assert mkmod._norm_family_matches({"instancenorm2d"}, "") == "instancenorm"
    assert mkmod._norm_family_matches({"my_softmax_helper"}, "my_softmax_helper") is None
    n_slice = OpNode(
        id=0, name="sl", kind="slice", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0,
        Q_fwd=2e9, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (1024, 1024)},
    )
    n_pw = OpNode(
        id=1, name="pw", kind="relu", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0,
        Q_fwd=2e9, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (1024, 1024)},
    )
    dag_small = ComputeDAG(name="tiny", dtype="bf16", nodes=[n_slice], input_bytes=128.0, output_bytes=128.0)
    mk_small = mkmod.analyze_inter_kernel_boundaries(dag_small, h100, dtype="bf16")
    assert mk_small["signed_net_gain_us_raw"] == 0.0 and mk_small["signed_net_gain_sign"] == 0

    # =========================================================================
    # Area 4: optimizer.py & reporting.py
    # =========================================================================
    bad_lat_bp = {
        "status": "ok",
        "applicable": True,
        "certified_feasible": True,
        "bounds_consistent": True,
        "scope": "forward_only",
        "n_ops_unfused": 1,
        "n_kernels_fused": 1,
        "T_unfused_est_us": 100.0,
        "T_fused_est_us": 40.0,
        "HBM_unfused_MB": 8.0,
        "HBM_fused_MB": 2.0,
        "kernels": [{"kernel_id": "k0", "op_ids": [0], "infeasible": False, "t_est_us": 40.0, "T_fused_us": 99.0}],
    }
    assert optmod.evaluate_blueprint_step_certification(bad_lat_bp)["certified"] is False
    fwd_only_bp = copy.deepcopy(bad_lat_bp)
    fwd_only_bp["kernels"][0]["T_fused_us"] = 40.0
    fwd_only_cert = optmod.evaluate_blueprint_step_certification(fwd_only_bp)
    assert fwd_only_cert["certified"] is True and fwd_only_cert["budget_status"] == "not_applicable"
    zero_unf_bp = copy.deepcopy(fwd_only_bp)
    zero_unf_bp["scope"] = "forward_train"
    zero_unf_bp["T_unfused_est_us"] = 0.0
    assert optmod.evaluate_blueprint_step_certification(zero_unf_bp)["certified"] is False

    # =========================================================================
    # Area 5: hw_evidence.py & ptx_perf.py
    # =========================================================================
    bad_target_json = tmp_path / "bad_target.json"
    bad_target_json.write_text('{"name": "k_t", "target": false, "n_spills": 0}', encoding="utf-8")
    pt_res, pt_err = hwmod._parse_triton_meta_json(bad_target_json)
    assert pt_res is None and pt_err is not None
    ncu_unit1 = hwmod.parse_ncu_csv(
        '"Kernel Name","sm__sass_average_data_bytes_per_sector_mem_global_op_ld.pct","launch__registers_per_thread"\n'
        '"","1","register/thread"\n'
        '"k_u1","50","32"\n'
    )
    assert ncu_unit1["status"] == "ok" and ncu_unit1["kernels"][0]["registers_per_thread"] == 32
    assert hwmod._sass_vec_width_bytes("LDG.E.LTC64B.LTC128B")[0] is None

    ast16 = tmp_path / "r16_ast.py"
    ast16.write_text(
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\n"
        "def k_for():\n"
        "    pass\n"
        "for _ in [1]:\n"
        "    async_compile.triton('ok_for', 'import triton\\n@triton.jit\\ndef ok_for(): pass')\n"
        "async_compile.triton('k_gen_unused', '''\n"
        "import triton\n"
        "@triton.jit\n"
        "def k_gen_unused(): pass\n"
        "g = (k_gen_unused for _ in (k_gen_unused := 1, 2))\n"
        "''')\n",
        encoding="utf-8",
    )
    res_ast16 = ptxmod.inspect_inductor_kernels(ast16)
    kn16 = [k["kernel"] for k in res_ast16["kernels"]]
    assert "ok_for" in kn16
    assert "k_gen_unused" in "\n".join(res_ast16["embedded_parse_errors"])

    # =========================================================================
    # Area 6: bench.py
    # =========================================================================
    x8 = torch.arange(8, dtype=torch.float32)

    # P0-01: return x vs return x.clone() fails parity
    class _RetSelf(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _RetClone(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

    r_alias_in = bmod.benchmark_pair(_RetSelf(), _RetClone(), x8, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_alias_in["ok"] is True and r_alias_in["parity_passed"] is False

    # P0-02: overlapping vs non-overlapping slices sharing storage fails parity
    class _RetOverlap(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = torch.zeros_like(x)
            return z[:4], z[:4]

    class _RetDisjoint(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = torch.zeros_like(x)
            return z[:4], z[4:8]

    r_ov = bmod.benchmark_pair(_RetOverlap(), _RetDisjoint(), x8, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_ov["ok"] is True and r_ov["parity_passed"] is False
    assert r_ov["parity"]["same_dtype"]["output_storage_alias_consistent"] is False

    # P0-03: Module internal non-contiguous strided & read-only ndarray preserves stride/flags
    class _StridedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = np.arange(8, dtype=np.float32)[::2]
            self.ro = np.arange(4, dtype=np.float32)
            self.ro.setflags(write=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.a.strides[0])

    class _ConstMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 4.0

    m_strided = _StridedMod()
    m_strided_c, iso_s = bmod._prepare_isolated_target(m_strided, torch.device("cpu"), torch.float32, True)
    assert iso_s == "ISOLATED_CLONE" and m_strided_c.a.strides == m_strided.a.strides and m_strided_c.ro.flags.writeable is False
    r_strided = bmod.benchmark_pair(m_strided, _ConstMod(), x8, dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_strided["ok"] is True and r_strided["parity_passed"] is False

    # P0-04: mutable dtype.metadata rejected in input & module isolation
    shared_meta: list[int] = []
    dt_meta = np.dtype(np.float32, metadata={"h": shared_meta})
    a_meta = np.zeros(4, dtype=dt_meta)
    with pytest.raises(ValueError):
        bmod._validate_supported_input_graph((x8, a_meta))

    class _MetaMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.arr = np.zeros(4, dtype=dt_meta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.arr.dtype.metadata["h"].append(1)
            return x

    assert bmod._prepare_isolated_target(_MetaMod(), torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"
    assert shared_meta == []

    # P0-05 & P1-09: ndarray repeat alias mismatch fails; 32 distinct arrays compare stably
    np_a = np.zeros(4, dtype=np.float32)
    cmp_np_al = bmod._compare_output_trees(
        bmod._freeze_to_cpu((np_a, np_a)),
        bmod._freeze_to_cpu((np_a.copy(), np_a.copy())),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert cmp_np_al["passed"] is False and cmp_np_al["output_alias_consistent"] is False
    r32 = tuple(np.arange(8, dtype=np.float32) for _ in range(32))
    c32 = tuple(a_r.copy() for a_r in r32)
    cmp32 = bmod._compare_output_trees(bmod._freeze_to_cpu(r32), bmod._freeze_to_cpu(c32), rtol=1e-5, atol=1e-5, require_dtype_match=True)
    assert cmp32["passed"] is True and cmp32["output_alias_consistent"] is True

    # P0-06: Module helper method writing param (self.update(torch)) refused BEFORE running!
    class _MethodParamMut(nn.Module):
        def update(self, box: Any) -> None:
            box.r16_evil_attr = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.update(torch)
            return x

    assert bmod._prepare_isolated_target(_MethodParamMut(), torch.device("cpu"), torch.float32, True)[1] == "UNISOLATED_REFUSED_MUTATION"
    assert not hasattr(torch, "r16_evil_attr")

    # P0-07: OrderedDict NaN key payload collapse fails
    n1, n2 = float("nan"), float("nan")
    cmp_od = bmod._compare_output_trees(
        bmod._freeze_to_cpu(collections.OrderedDict([(n1, torch.tensor([1.0])), (n2, torch.tensor([2.0]))])),
        bmod._freeze_to_cpu(collections.OrderedDict([(n2, torch.tensor([1.0])), (n1, torch.tensor([2.0]))])),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )
    assert cmp_od["passed"] is False

    # P1-03 & P1-04: Low-precision numpy input & popped original tensor half-cast flagged unverified
    class _NpF16Read(nn.Module):
        def forward(self, x: torch.Tensor, a: np.ndarray) -> torch.Tensor:
            return x + float(a[0] * a[0])

    r_f16_np = bmod.benchmark_pair(_NpF16Read(), _NpF16Read(), (x8, np.array([1.0], dtype=np.float16)), dtype="fp32", backend="cpu", warmup=0, iters=2)
    assert r_f16_np["ok"] is True and r_f16_np["parity"]["fp32_reference"]["status"] == "INTERNAL_DOWNCAST_UNVERIFIED"

    class _PopHalfBox(nn.Module):
        def forward(self, x: torch.Tensor, box: list[torch.Tensor]) -> torch.Tensor:
            old = box.pop()
            old.data = old.data.half()
            return x + 1.0

    r_pop_h = bmod.benchmark_pair(_PopHalfBox(), _PopHalfBox(), (x8, [torch.ones(4, dtype=torch.float32)]), dtype="fp32", backend="cpu", warmup=0, iters=2, allow_unisolated_module=True)
    assert r_pop_h["ok"] is True and r_pop_h["parity"]["fp32_reference"]["status"] == "INTERNAL_DOWNCAST_UNVERIFIED"

    # P1-05, P1-06, P1-07: Detached grad strong mutation, compact base swap, compact ndarray .base retention
    class _DetachedGradMut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.saved = None

        def forward(self, x: torch.Tensor, box: list[torch.Tensor]) -> torch.Tensor:
            if self.saved is None:
                t = box.pop()
                t.grad = torch.ones_like(t)
                self.saved = t
            else:
                self.saved.grad.add_(1.0)
            return x + 1.0

    r_det_g = bmod.benchmark_pair(_DetachedGradMut(), _DetachedGradMut(), (x8, [torch.ones(4)]), dtype="fp32", backend="cpu", warmup=1, iters=2, allow_unisolated_module=True)
    assert r_det_g["ok"] is True and r_det_g["paired_comparison"]["timing_valid"] is False

    class _CompactBaseSwap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.saved_b = None

        def forward(self, v: torch.Tensor) -> torch.Tensor:
            if self.saved_b is None:
                self.saved_b = v._base
            else:
                self.saved_b.data = self.saved_b.data.clone()
                self.saved_b.add_(5.0)
            return v + 1.0

    class _CompactNpBaseMut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.saved = None

        def forward(self, x: torch.Tensor, a: np.ndarray) -> torch.Tensor:
            if self.saved is None:
                self.saved = a.base
            else:
                self.saved[-1] += 1.0
            return x + 1.0

    orig_hb = bmod._HISTORY_STRONG_BUDGET_BYTES
    try:
        bmod._HISTORY_STRONG_BUDGET_BYTES = 1
        r_bswap = bmod.benchmark_pair(_CompactBaseSwap(), _CompactBaseSwap(), x8[:4], dtype="fp32", backend="cpu", warmup=1, iters=2, allow_unisolated_module=True)
        assert r_bswap["ok"] is True and r_bswap["paired_comparison"]["timing_valid"] is False
        r_npb = bmod.benchmark_pair(
            _CompactNpBaseMut(), _CompactNpBaseMut(),
            (x8, np.arange(8, dtype=np.float32)[:2]),
            dtype="fp32", backend="cpu", warmup=1, iters=2,
        )
        assert r_npb["ok"] is True and r_npb["paired_comparison"]["timing_valid"] is False
    finally:
        bmod._HISTORY_STRONG_BUDGET_BYTES = orig_hb

    # P1-08: ndarray hidden root buffer bytes counted in history budget
    np_big_root = np.zeros(2 * 1024 * 1024, dtype=np.uint8)
    assert bmod._estimate_non_tensor_bytes(np_big_root[:1]) >= 2 * 1024 * 1024

    # P1-10 & P1-11: O(N) mutated chain continuity + O(N) deep frozenset signature
    deep_chain: list[Any] = []
    cur_c = deep_chain
    for _ in range(150):
        nxt_c: list[Any] = []
        cur_c.append(nxt_c)
        cur_c = nxt_c
    cur_c.append(0)
    snap_ch = bmod._snapshot_input_state(deep_chain)
    cur_c[0] = 1
    t0_ch = _time.perf_counter()
    cont_sig_ch, _ = bmod._post_call_input_continuity_bundle(snap_ch, deep_chain, "fp32")
    assert len(cont_sig_ch["orig_mutables"]) >= 150 and (_time.perf_counter() - t0_ch) < 2.0

    fs_d25: Any = frozenset({1})
    for _ in range(25):
        fs_d25 = frozenset({fs_d25})
    sig_d25 = bmod._canonical_input_signature((fs_d25,), "fp32", True)
    assert len(json.dumps(sig_d25)) < 100_000

    # P1-13 & P2-06 & P2-07 & P2-01..05
    r_base16 = bmod.benchmark_pair(_ConstMod(), _ConstMod(), torch.tensor([1.0]), dtype="fp32", backend="cpu", warmup=1, iters=4)
    assert bmod.validate_bench_report(r_base16)[0] is True
    r_bad_math = copy.deepcopy(r_base16)
    r_bad_math["parity"]["same_dtype"]["max_abs_diff"] = 1.0
    r_bad_math["parity"]["same_dtype"]["max_rel_diff"] = 1.0
    r_bad_math["parity"]["same_dtype"]["max_norm_violation"] = 0.5
    assert bmod.validate_bench_report(r_bad_math)[0] is False
    r_bad_rsn = copy.deepcopy(r_base16)
    r_bad_rsn["parity"]["same_dtype"]["reason"] = "forged_failure"
    assert bmod.validate_bench_report(r_bad_rsn)[0] is False
    r_bad_sp = copy.deepcopy(r_base16)
    r_bad_sp["paired_comparison"]["speedup_median_x_raw"] = -1e-15
    assert bmod.validate_bench_report(r_bad_sp)[0] is False

    for bad_dt_s in ("ftorch.p32", "torch.torch.float32", "float32torch."):
        with pytest.raises(ValueError):
            bmod._parse_bench_dtype_strict(bad_dt_s)
    assert bmod._normalize_gpu_model_tokens("RTX 128GB") is None
    with pytest.raises(ValueError):
        bmod.build_workload_identity(_ConstMod(), x8, dtype="fp32", eval_mode="False")
    empty_tail = np.ndarray(shape=(0,), dtype=np.float32, buffer=np_big_root, offset=np_big_root.nbytes)
    empty_tail_c = bmod._clone_ndarray_preserve_layout(empty_tail)
    assert empty_tail_c.shape == (0,) and isinstance(empty_tail_c.base, np.ndarray)
    rel_cloned_tail = int(empty_tail_c.__array_interface__["data"][0]) - int(empty_tail_c.base.__array_interface__["data"][0])
    assert rel_cloned_tail == np_big_root.nbytes
    assert bmod._all_float_leaves_are_fp32(bmod._freeze_to_cpu(np.zeros(2, dtype=[("v", np.float32, (2,))]))) is True


def test_r17_hardening_all_areas(tmp_path: Path) -> None:
    """Lock in Round 17 P0/P1 fixes across Areas 3, 4, 5, and 6."""
    import copy
    import time as _time
    import numpy as np
    import torch
    import torch.nn as nn

    import proofline.bench as bmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU_PRESETS
    from proofline.hw_evidence import parse_ncu_csv, parse_sass_dump, reconcile_hardware_evidence
    from proofline.megakernel import analyze_inter_kernel_boundaries
    from proofline.optimizer import evaluate_blueprint_step_certification, optimize_module
    from proofline.ptx_perf import inspect_inductor_kernels
    from proofline.reporting import diff_reports, format_diff_markdown, render_html_report

    gpu = GPU_PRESETS["h100"]

    # Area 3: cyclic kernel partitions rejected; missing kind doesn't authorize rot90 streaming;
    # bmm kind weight inference; linalg_vector_norm CTA model; explicit softmax dim beats normalized_shape
    dag3 = ComputeDAG(
        name="Chain3",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="g0", kind="gemm", W_fwd=1e8, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"M": 64, "K": 128, "N": 128, "out_shape": (64, 128)}),
            OpNode(id=1, name="g1", kind="gemm", W_fwd=1e8, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"M": 64, "K": 128, "N": 128, "out_shape": (64, 128)}),
            OpNode(id=2, name="g2", kind="gemm", W_fwd=1e8, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(1,), attrs={"M": 64, "K": 128, "N": 128, "out_shape": (64, 128)}),
        ],
    )
    cyc_bp = {
        "status": "ok",
        "kernels": [
            {"op_ids": [0, 2], "est_smem_kb": 4, "est_regs_per_thread": 16},
            {"op_ids": [1], "est_smem_kb": 4, "est_regs_per_thread": 16},
        ],
    }
    res_cyc = analyze_inter_kernel_boundaries(dag3, gpu, blueprint=cyc_bp, max_regs_per_thread=32)
    assert res_cyc["resource_wall"]["regs_source"] != "blueprint_verified_complete"
    assert res_cyc["resource_wall"]["regs_feasible"] is False
    assert res_cyc["megakernel_feasible"] is False

    dag_rot = ComputeDAG(
        name="Rot",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="relu", kind="pointwise", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=4e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (1024, 1024)}),
            OpNode(id=1, name="aten.rot90.default", kind="", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=4e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (1024, 1024)}),
        ],
    )
    res_rot = analyze_inter_kernel_boundaries(dag_rot, gpu)
    assert res_rot["boundary_tax_breakdown_us"]["recoverable_tail_wave_bubble_us"] == 0.0

    tail_op = OpNode(id=1, name="relu", kind="pointwise", W_fwd=1e5, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (8, 1, 128)})
    dag_bmm = ComputeDAG(
        name="BMM",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="projection", kind="bmm", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=266240, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"M": 1, "K": 128, "N": 128, "batch": 8, "out_shape": (8, 1, 128), "has_static_weight": True}),
            tail_op,
        ],
    )
    dag_bmm_named = ComputeDAG(
        name="BMM2",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="bmm", kind="", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=266240, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"M": 1, "K": 128, "N": 128, "batch": 8, "out_shape": (8, 1, 128), "has_static_weight": True}),
            tail_op,
        ],
    )
    assert analyze_inter_kernel_boundaries(dag_bmm, gpu)["timeline_stages"][0]["load_wt_us"] == analyze_inter_kernel_boundaries(dag_bmm_named, gpu)["timeline_stages"][0]["load_wt_us"]

    dag_ln = ComputeDAG(
        name="VNorm",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="aten.linalg_vector_norm.default", kind="reduce", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (4096,), "dim": -1}),
            OpNode(id=1, name="relu", kind="pointwise", W_fwd=1e5, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (4096,)}),
        ],
    )
    assert analyze_inter_kernel_boundaries(dag_ln, gpu)["timeline_stages"][0]["n_ctas"] == 4096

    dag_sm = ComputeDAG(
        name="SmConf",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="softmax", kind="softmax", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=4e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (64, 1024), "dim": 0, "normalized_shape": (1024,)}),
            OpNode(id=1, name="softmax", kind="softmax", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=4e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (64, 1024), "dim": 1}),
        ],
    )
    res_sm = analyze_inter_kernel_boundaries(dag_sm, gpu)
    assert res_sm["timeline_stages"][0]["n_ctas"] == 1024
    assert res_sm["boundary_tax_breakdown_us"]["recoverable_tail_wave_bubble_us"] == 0.0

    # Area 4: conflicting raw latencies; bwd_overlapped < bwd_dx_critical; 0 t_step_unfused_us;
    # P3 fwd-only upstream budget unknown; reporting reversed 2**13000-1 vs 2**13000 & nested caveat 10**5000
    c_lat = evaluate_blueprint_step_certification({
        "status": "ok", "phase": "fwd", "n_ops_unfused": 1, "certified_feasible": True, "bounds_consistent": True,
        "T_unfused_est_us_raw": 0.020, "T_fused_est_us_raw": 0.001, "HBM_fused_MB_raw": 1.0,
        "kernels": [{"kernel_id": "K0", "op_ids": [0], "infeasible": False, "T_fused_us_raw": 0.001, "t_est_us_raw": 0.015}],
    })
    assert c_lat["certified"] is False

    c_dx = evaluate_blueprint_step_certification({
        "status": "ok", "phase": "fwd_bwd", "n_ops_unfused": 1, "certified_feasible": True, "bounds_consistent": True,
        "T_unfused_est_us_raw": 20.0, "T_fused_est_us_raw": 10.0, "HBM_unfused_MB_raw": 2.0, "HBM_fused_MB_raw": 1.0,
        "kernels": [{"kernel_id": "F", "op_ids": [0], "infeasible": False, "T_fused_us_raw": 10.0}],
        "backward_kernels": [{"kernel_id": "B", "infeasible": False, "t_est_us_raw": 1.0}],
        "training_step_summary": {
            "memory_budget_exceeded": False, "saved_activations_planned_mb_raw": 1.0,
            "t_step_unfused_us_raw": 220.0, "t_step_fused_us_raw": 110.0,
            "total_hbm_unfused_mb_raw": 4.0, "total_hbm_fused_mb_raw": 2.0,
            "t_bwd_fused_overlapped_us_raw": 1.0, "t_bwd_fused_serial_us_raw": 100.0, "t_bwd_dx_critical_us_raw": 100.0,
        },
    })
    assert c_dx["certified"] is False

    c_zero_u = evaluate_blueprint_step_certification({
        "status": "ok", "phase": "fwd_bwd", "n_ops_unfused": 1, "certified_feasible": True, "bounds_consistent": True,
        "T_fused_est_us_raw": 10.0, "HBM_unfused_MB_raw": 2.0, "HBM_fused_MB_raw": 1.0,
        "kernels": [{"kernel_id": "F", "op_ids": [0], "infeasible": False, "T_fused_us_raw": 10.0}],
        "backward_kernels": [{"kernel_id": "B", "infeasible": False, "t_est_us_raw": 1.0}],
        "training_step_summary": {
            "memory_budget_exceeded": False, "saved_activations_planned_mb_raw": 1.0,
            "t_step_unfused_us_raw": 0.0, "t_step_fused_us_raw": 11.0,
            "total_hbm_unfused_mb_raw": 4.0, "total_hbm_fused_mb_raw": 2.0,
            "t_bwd_fused_overlapped_us_raw": 1.0, "t_bwd_fused_serial_us_raw": 1.0, "t_bwd_dx_critical_us_raw": 1.0,
        },
    })
    assert c_zero_u["certified"] is False

    from unittest.mock import patch as _mock_patch
    with _mock_patch(
        "proofline.optimizer.plan_fusion_blueprint",
        return_value={
            "status": "ok",
            "phase": "fwd",
            "memory_budget_mb": 1.0,
            "n_ops_unfused": 1,
            "T_fused_est_us_raw": 100.0,
            "HBM_fused_MB_raw": 1.0,
            "kernels": [{"kernel_id": "F", "op_ids": [0], "infeasible": False}],
        },
    ):
        opt_bud = optimize_module(
            nn.Linear(64, 64, bias=False),
            torch.randn(4, 64),
            gpu,
            depth="warp",
            include_backward=False,
        )
    p3_opt = [p for p in opt_bud["counterfactual_plans"] if p["plan_id"].startswith("P3")][0]
    assert p3_opt["activation_budget_status"] == "unknown"

    md_adj = format_diff_markdown(diff_reports({"W_GFLOP": 2**13000 - 1}, {"W_GFLOP": 2**13000}, primary_metric="W_GFLOP", max_regression_pct=0))
    assert "(+1)" in md_adj
    html_cav = render_html_report({"runtime_caveats": [{"work_flops": 10**5000}]})
    assert "runtime_caveats" in html_cav or "1.000000e+5000" in html_cav

    # Area 5: >512-bit rational, theoretical occ exact bound, 0.4 ns total_duration_us, SASS cache policy conflict,
    # inline SASS path detection, and AST fixes (with suppress, nonempty for, lambda/gen, empty listcomp, empty for BLOCK_M, class global, assert False)
    ncu_hp = parse_ncu_csv(
        "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        f"1,K,Global Load Efficiency,%,74.{'9'*160}\n"
        "1,K,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,request,10\n"
        "1,K,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,sector,40\n"
        "1,K,Theoretical Occupancy,%,37.499999999999999\n"
        "1,K,Duration,ns,0.4\n"
    )
    assert ncu_hp["aggregate"]["total_duration_us"] > 0.0 and ncu_hp["aggregate"]["duration_coverage_complete"] is True
    rec_hp = reconcile_hardware_evidence(
        plan={"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_gmem_coalesced": True, "occupancy_pct": 50}}]},
        ncu_csv=ncu_hp,
    )
    by_chk = {c["check"]: c["status"] for c in rec_hp["reconciliation_checks"]}
    assert by_chk["gmem_coalescing"] == "REFUTED" if "gmem_coalescing" in by_chk else any(
        "coalesc" in k and v == "REFUTED" for k, v in by_chk.items()
    )
    assert by_chk["theoretical_occupancy"] == "REFUTED"

    s_cache_conf = parse_sass_dump("Function : K\n/*0000*/ LDG.E.CA.CG.128 R4, [R2.64];\n/*0010*/ EXIT;\n")
    assert s_cache_conf["kernels"][0]["counts"]["rejected_ldg_statements"] == 1
    assert s_cache_conf["kernels"][0]["counts"]["rejected_statements"] == 1
    assert s_cache_conf["kernels"][0]["counts"]["ldg_unknown_width"] == 0
    s_inline_trunc = parse_sass_dump("/*0000*/ EXIT")
    assert s_inline_trunc["status"] != "ok"

    p_ast = tmp_path / "r17_ast.py"
    p_ast.write_text(
        "from contextlib import suppress\n"
        "import triton\n"
        "import triton.language as tl\n"
        "with suppress(ValueError):\n"
        "    raise ValueError()\n"
        "@triton.jit\n"
        "def keep_after_with(x, BLOCK_M=128):\n"
        "    unused = [tl.atomic_add(x, 1) for _ in ()]\n"
        "    for BLOCK_M in ():\n"
        "        pass\n"
        "    tl.store(x, BLOCK_M)\n"
        "@triton.jit\n"
        "def killed_by_for(x):\n"
        "    tl.store(x, 1)\n"
        "for _ in (1,):\n"
        "    killed_by_for = None\n"
        "@triton.jit\n"
        "def killed_by_cls(x):\n"
        "    tl.store(x, 1)\n"
        "class C:\n"
        "    global killed_by_cls\n"
        "    killed_by_cls = None\n",
        encoding="utf-8",
    )
    insp_ast = inspect_inductor_kernels(p_ast)
    k_by_nm = {k["kernel"]: k for k in insp_ast["kernels"]}
    assert list(k_by_nm.keys()) == ["keep_after_with"]
    assert k_by_nm["keep_after_with"]["tl_atomics"] == 0
    assert k_by_nm["keep_after_with"]["source_blocks"].get("BLOCK_M") == 128

    p_assert_f = tmp_path / "r17_assert.py"
    p_assert_f.write_text("assert False\n@triton.jit\ndef dead_k(x):\n    tl.store(x, 1)\n", encoding="utf-8")
    assert inspect_inductor_kernels(p_assert_f)["n_inspected_triton_kernels"] == 0

    p_lam_gen = tmp_path / "r17_lam_gen.py"
    p_lam_gen.write_text(
        "(lambda: async_compile.triton('k_lam', 'import triton\\nimport triton.language as tl\\n@triton.jit\\ndef k_lam(x):\\n    tl.store(x, 1)\\n'))()\n"
        "list(async_compile.triton('k_gen', 'import triton\\nimport triton.language as tl\\n@triton.jit\\ndef k_gen(x):\\n    tl.store(x, 1)\\n') for _ in (1,))\n",
        encoding="utf-8",
    )
    insp_lg = inspect_inductor_kernels(p_lam_gen)
    assert sorted(k["kernel"] for k in insp_lg["kernels"]) == ["k_gen", "k_lam"]

    # Area 6: NumPy 2 byte_bounds offset, x.numpy() vs x.clone().numpy(), mixed-dtype tensor views,
    # tensor_key_dict ordinary float keys, np.void structured scalar, Parameter/requires_grad, bytearray alias,
    # ndarray workload root metadata, repeated field dtype metadata, O(N) shared ref output parity
    a_np = np.zeros(8, dtype=np.float32)
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu((a_np[:4], a_np[4:])), bmod._freeze_to_cpu((a_np[:4], a_np[:4])),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    x_t = torch.arange(4.0)
    in_o = bmod._capture_input_origin_map((x_t,))
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu(x_t.numpy(), _in_origins=in_o),
        bmod._freeze_to_cpu(x_t.clone().numpy(), _in_origins=in_o),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    u8_t = torch.zeros(16, dtype=torch.uint8)
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu((u8_t[1:2], u8_t.view(torch.int32)[1:2])),
        bmod._freeze_to_cpu((u8_t[2:3], u8_t.view(torch.int32)[2:3])),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    tk_one = torch.tensor(1)
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu({tk_one: 7, 1.0: 9}), bmod._freeze_to_cpu({tk_one: 7, 1.00001: 9}),
        rtol=1e-4, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    v1 = np.array([(7,)], dtype=[("amount", "i4")])[0]
    v2 = np.array([(7,)], dtype=[("count", "i8")])[0]
    assert bmod._compare_output_trees(v1, v2, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False

    p_w = nn.Parameter(torch.ones(2, 2))
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu(p_w), bmod._freeze_to_cpu(p_w.detach()),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    ba = bytearray(b"abc")
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu((1, ba, ba)), bmod._freeze_to_cpu((1, bytearray(b"abc"), bytearray(b"abc"))),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    s_a = bmod._canonical_input_signature((x_t, np.zeros(8, dtype=np.float32)[:4]), "fp32", include_layout=True)
    s_b = bmod._canonical_input_signature((x_t, np.zeros(16, dtype=np.float32)[4:8]), "fp32", include_layout=True)
    assert s_a != s_b

    tagged_dt = np.dtype("f4", metadata={"unit": "m"})
    plain_dt = np.dtype("f4")
    assert bmod._serialize_np_dtype_metadata_safe(np.dtype([("a", tagged_dt), ("b", tagged_dt)])) != bmod._serialize_np_dtype_metadata_safe(np.dtype([("a", tagged_dt), ("b", plain_dt)]))

    t_big_rep = (torch.ones(1),) * 5000
    t0_rep = _time.perf_counter()
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(t_big_rep), bmod._freeze_to_cpu(t_big_rep), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True
    assert (_time.perf_counter() - t0_rep) < 2.0

    # P1-03 (.grad budget accounting) & P0-09 (timing-loop signed zero mutation)
    xg = torch.zeros(10000, dtype=torch.float32)
    xg_no = torch.zeros(10000, dtype=torch.float32)
    xg.grad = torch.ones_like(xg)
    assert bmod._estimate_strong_history_entry_bytes(xg) > bmod._estimate_strong_history_entry_bytes(xg_no) + 50000

    class _BoxViewMod(nn.Module):
        def forward(self, x: torch.Tensor, b: Any) -> torch.Tensor:
            return x + 1.0

    class _NpBox:
        pass

    nb = _NpBox()
    nb.a = np.arange(8, dtype=np.float32)[::2]
    r_nb = bmod.benchmark_pair(_BoxViewMod(), _BoxViewMod(), (torch.ones(2), nb), backend="cpu", dtype="fp32", warmup=1, iters=2)
    assert r_nb["ok"] is True and r_nb["paired_comparison"]["timing_valid"] is True

    class _TimedSignZeroMod(nn.Module):
        def __init__(self, neg_later: bool) -> None:
            super().__init__()
            self.neg_later = neg_later
            self.calls = 0

        def forward(self, x: torch.Tensor, log_l: list[Any]) -> torch.Tensor:
            self.calls += 1
            val = np.float32(-0.0) if (self.neg_later and self.calls >= 3) else np.float32(+0.0)
            log_l.append(val)
            return x + 1.0

    r_sz_loop = bmod.benchmark_pair(
        _TimedSignZeroMod(False), _TimedSignZeroMod(True),
        (torch.ones(2), []), backend="cpu", dtype="fp32", warmup=0, iters=2,
    )
    assert r_sz_loop["parity"]["input_side_effect_parity"]["passed"] is False


def test_r18_hardening_all_areas(tmp_path: Path) -> None:
    """Regression suite covering ALL Round 18 fixes across Areas 3-6 (zero-GPU)."""
    from fractions import Fraction
    import time as _time
    import numpy as np
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.reporting as repmod
    import proofline.hw_evidence as hwmod
    import proofline.ptx_perf as ptxmod
    import proofline.bench as bmod

    # --- Area 3: megakernel ---
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU_PRESETS
    assert mkmod._resolve_reduction_axis({"dim": -1, "axis": 0}, 3) is None
    assert mkmod._resolve_reduction_axis({"dim": 1, "axis": 1}, 3) == 1
    assert mkmod._resolve_reduction_spec(
        OpNode(id=0, name="sum", kind="reduction", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"normalized_shape": (8, 16)}),
        (2, 8, 16),
    )["contiguous_slice"] is False
    assert mkmod._resolve_reduction_spec(
        OpNode(id=0, name="native_group_norm", kind="norm", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"groups": 4}),
        (2, 8, 4, 4),
    )["n_ctas"] == 8
    gn_dag = ComputeDAG(
        name="GN",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="gn", kind="native_group_norm", W_fwd=1e4, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e4, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"groups": 4, "normalized_shape": (16,), "out_shape": (2, 8, 4, 4)}),
            OpNode(id=1, name="act", kind="pointwise", W_fwd=1e4, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e4, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (2, 8, 4, 4)}),
        ],
    )
    gn_bp = mkmod.analyze_inter_kernel_boundaries(gn_dag, GPU_PRESETS["h100"])
    assert "megakernel_blueprint" in gn_bp and gn_bp["megakernel_blueprint"]["status"] in ("FEASIBLE", "OK", "ok", "CANDIDATE") or gn_bp["applicable"] is True

    # --- Area 4: optimizer & reporting ---
    errs_lat: list[str] = []
    assert optmod._validate_kernel_lat_entry({"T_fused_us": 10.0, "t_est_us": 12.0}, 0, "k[0]", errs_lat) is None and errs_lat
    errs_lat2: list[str] = []
    assert optmod._validate_kernel_lat_entry({"T_fused_us": 10.0, "T_fused_us_raw": 9.95, "t_est_us_raw": 10.0}, 0, "k[0]", errs_lat2) is None and errs_lat2
    errs_lat3: list[str] = []
    val_lat = optmod._validate_kernel_lat_entry({"T_fused_us": 10.12, "T_fused_us_raw": 10.123456}, 0, "k[0]", errs_lat3)
    assert val_lat is not None and abs(val_lat - 10.123456) < 1e-9 and not errs_lat3
    bwd_cert = optmod._validate_blueprint_completeness(
        {
            "status": "ok",
            "summary": {"workload_has_work": True, "T_unfused_us": 20.0, "T_fused_us": 10.0},
            "training_step_summary": {"t_bwd_step_unfused_us": 20.0, "t_bwd_fused_overlapped_us": 10.0, "t_bwd_fused_serial_us": 8.0, "t_bwd_dx_critical_us": 5.0},
        },
        include_backward=True,
        raw_dag_has_work=True,
    )
    assert bwd_cert["manifest_complete"] is False
    zw_cert = optmod._validate_blueprint_completeness(
        {"status": "ok", "summary": {"workload_has_work": False}, "training_step_summary": {"t_bwd_dx_critical_us": 5.0}},
        include_backward=True,
        raw_dag_has_work=False,
    )
    assert zw_cert["manifest_complete"] is False and any("nonzero_bwd_times_on_zero_work_blueprint" in r for r in zw_cert["completeness_errors"])
    diff_bigint = {
        "device": {"name": "rtx5090_measured"},
        "metrics": [{"metric": "flops", "unit": "FLOP", "baseline": 9e15, "baseline_raw": (1 << 60), "candidate": 9e15, "candidate_raw": (1 << 60) + 1, "delta": 0.0, "delta_raw": 1, "delta_pct": 0.0, "derived_status": "OK"}],
        "summary": {"n_metrics": 1},
    }
    html_bi = repmod.render_html_report(diff_bigint)
    assert str(1 << 60) in html_bi and str((1 << 60) + 1) in html_bi
    html_inv = repmod.render_blueprint_html_report(
        {
            "status": "ok",
            "summary": {"workload_has_work": True},
            "kernels": [{"kernel_id": "k", "title": "k", "T_fused_us": 10.0, "t_est_us": 25.0}],
        }
    )
    assert "[LATENCY_INVALID]" in html_inv

    # --- Area 5: hw_evidence & ptx_perf ---
    bad_ncu_er = {
        "status": "ok", "evidence": "MEASURED",
        "kernels": [{
            "kernel_name": "K", "theoretical_occupancy_pct": 75.0,
            "raw_metrics": {"theoretical_occupancy_pct": 75.0, "exact_rationals": {"theoretical_occupancy_pct": "749999999999/10000000000"}},
        }],
    }
    rec_bad_er = hwmod.reconcile_hardware_evidence({"kernel_schedules": [{"target": "K", "best_schedule": {"occupancy_pct": 75}}]}, ncu_csv=bad_ncu_er)
    assert next(c for c in rec_bad_er["reconciliation_checks"] if c["check"] == "theoretical_occupancy")["status"] == "UNVERIFIED"
    bad_ncu_dl = {"status": "ok", "evidence": "MEASURED", "format": "details_long", "kernels": [{"kernel_name": "K", "id": None, "theoretical_occupancy_pct": 50.0}]}
    rec_dl = hwmod.reconcile_hardware_evidence({"kernel_schedules": [{"target": "K", "best_schedule": {"occupancy_pct": 50}}]}, ncu_csv=bad_ncu_dl)
    assert next(c for c in rec_dl["reconciliation_checks"] if c["check"] == "theoretical_occupancy")["status"] == "UNVERIFIED"
    l2_ncu = {
        "status": "ok", "evidence": "MEASURED",
        "kernels": [{
            "kernel_name": "K", "l2_hit_rate_pct": 40.0,
            "raw_metrics": {"l2_hit_rate_pct": float(Fraction(399999999999999999, 10000000000000000)), "exact_rationals": {"l2_hit_rate_pct": "399999999999999999/10000000000000000"}},
        }],
    }
    rec_l2 = hwmod.reconcile_hardware_evidence({"kernel_schedules": [{"target": "K", "best_schedule": {}}]}, ncu_csv=l2_ncu)
    assert any(c["check"] == "l2_cache_reuse" and c["status"] == "WARN" for c in rec_l2["reconciliation_checks"])
    rec_q = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_gmem_vector_128_plus": True}}]},
        sass_dump="Function : K\n/*0000*/ LDG.E.128 R4, [R2.64];\n/*0010*/ EXIT;\nFunction :\n/*0020*/ LDG.E R6, [R2.64];\n/*0030*/ LDG.E R8, [R2.64];\n",
        target_kernel_name="K",
    )
    vec_q = next(c for c in rec_q["reconciliation_checks"] if c["check"] == "sass_gmem_vectorization")
    assert vec_q["status"] == "UNVERIFIED"
    rec_ac = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_gmem_vector_128_plus": True}}]},
        sass_dump="arch = sm_90\nFunction : K\n/*0000*/ LDG.E.128 R4, [R2.64];\n",
        inductor_cache={"status": "partial", "evidence": "COMPILED", "kernels": [{"kernel_name": "K", "compiled_regs": 32, "sass_audit": {"kernel_name": "K", "arch_conflict": True, "parsed": True, "counts": {"total_instructions": 1}}}]},
        target_kernel_name="K",
    )
    assert rec_ac["identity_binding"]["cross_artifact_arch_conflict"] is True
    assert next(c for c in rec_ac["reconciliation_checks"] if c["check"] == "sass_gmem_vectorization")["status"] == "OBSERVATION_ONLY"

    ast_src = (
        "from contextlib import suppress\n"
        "import triton\n"
        "import triton.language as tl\n"
        "range = lambda n: [0]\n"
        "@triton.jit\n"
        "def K1(x, BLOCK_M=128):\n"
        "    for _ in (tl.load(x) for _ in [0]):\n"
        "        pass\n"
        "with suppress(ZeroDivisionError):\n"
        "    _ = 1 / 0\n"
        "    @triton.jit\n"
        "    def K1(x, BLOCK_M=64):\n"
        "        pass\n"
        "for _ in range(0):\n"
        "    @triton.jit\n"
        "    def K_from_shadow(x, BLOCK_M=128):\n"
        "        pass\n"
        "_ = (lambda: (K1 := None))()\n"
        "assert True, (K1 := None)\n"
        "if x_cond:\n"
        "    class DeadCls:\n"
        "        raise RuntimeError('stop')\n"
        "    @triton.jit\n"
        "    def DeadAfterCls(x, BLOCK_M=128):\n"
        "        pass\n"
    )
    p_mod = tmp_path / "r18_ast.py"
    p_mod.write_text(ast_src, encoding="utf-8")
    r_ast = ptxmod.inspect_inductor_kernels(p_mod)
    k_names_ast = [k["kernel"] for k in r_ast["kernels"]]
    assert "K1" in k_names_ast and "K_from_shadow" in k_names_ast and "DeadAfterCls" not in k_names_ast
    assert next(k for k in r_ast["kernels"] if k["kernel"] == "K1")["tl_loads"] >= 1
    import ast as _ast_m
    assert ptxmod._ast_static_range_len(_ast_m.parse("range(18446744073709551616)", mode="eval").body) == 18446744073709551616

    # --- Area 6: bench ---
    bz = torch.ones(4, dtype=torch.bfloat16)
    cz = torch.ones(4, dtype=torch.float32)
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(bz), bmod._freeze_to_cpu(cz), rtol=1e-2, atol=1e-2, require_dtype_match=False)["passed"] is True
    ts_in = torch.arange(8, dtype=torch.float32)
    ori_m = bmod._capture_input_origin_map((ts_in,))
    r_mix = bmod._freeze_to_cpu((ts_in[:4], ts_in[4:].numpy()), _in_origins=ori_m)
    c_mix = bmod._freeze_to_cpu((ts_in[:4], ts_in[2:6].numpy()), _in_origins=ori_m)
    assert bmod._compare_output_trees(r_mix, c_mix, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False
    lst_in = [1]
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu(lst_in, _in_origins=bmod._capture_input_origin_map((lst_in,))),
        bmod._freeze_to_cpu([1], _in_origins=bmod._capture_input_origin_map((lst_in,))),
        rtol=1e-5, atol=1e-5, require_dtype_match=True,
    )["passed"] is False

    class _TaggedFloat(float):
        pass

    tf1, tf2 = _TaggedFloat(1.0), _TaggedFloat(1.0 + 1e-8)
    tx_k = torch.ones(1)
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu({tx_k: tf1}), bmod._freeze_to_cpu({tx_k: tf2}), rtol=1e-4, atol=1e-4, require_dtype_match=True
    )["passed"] is True
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu({tf1: 1}), bmod._freeze_to_cpu({tf2: 1}), rtol=1e-4, atol=1e-4, require_dtype_match=True
    )["passed"] is False
    assert bmod._compare_output_trees(np.datetime64(1, "ns"), np.datetime64(1, "ps"), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False
    va = np.empty(1, dtype=[("v", object)])
    va["v"][0] = np.float16(1.0)
    assert bmod._all_float_leaves_are_fp32(va[0]) is False

    class _R18Box:
        def __init__(self) -> None:
            self.values = [0]

    class _DetB(nn.Module):
        def forward(self, x: torch.Tensor, b: Any) -> torch.Tensor:
            b.values[0] = 1
            b.values = [9]
            return x + 1.0

    class _DetC(nn.Module):
        def forward(self, x: torch.Tensor, b: Any) -> torch.Tensor:
            b.values[0] = 2
            b.values = [9]
            return x + 1.0

    r_det = bmod.benchmark_pair(_DetB(), _DetC(), (torch.ones(2), _R18Box()), backend="cpu", dtype="fp32", warmup=0, iters=1)
    assert r_det["parity"]["input_side_effect_parity"]["passed"] is False

    tg = torch.ones(2, 2, requires_grad=True)
    tg.grad = torch.zeros(2, 2)
    sg = bmod._snapshot_single_tensor_post(tg, compact=True)
    tg.grad = torch.zeros(2, 2).T
    assert bmod._compact_tensor_snapshot_status(sg) == "mutated"

    ta = torch.ones(1)
    ta.audit = np.zeros(8, dtype=np.float32)
    sa = bmod._snapshot_single_tensor_post(ta, compact=True)
    ta.audit.setflags(write=False)
    assert bmod._compact_tensor_snapshot_status(sa) == "mutated"

    old_dev = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        mat_g = bmod._materialize_seeded_graph(
            (torch.empty(4, device="meta"),),
            torch.device("cpu"),
            torch.float32,
            torch.Generator(device="cpu").manual_seed(0),
        )
        assert mat_g[0].device.type == "cpu"
    finally:
        torch.set_default_device(old_dev)

    dt_dag = np.dtype("i4")
    for _ in range(28):
        dt_dag = np.dtype([("a", dt_dag), ("b", dt_dag)])
    t0_d = _time.perf_counter()
    assert bmod._np_dtype_has_unsafe_metadata(dt_dag) is False
    assert (_time.perf_counter() - t0_d) < 5.0


def test_r19_hardening_all_areas(tmp_path: Path) -> None:
    """Comprehensive regression lock-in for ALL Round 19 P0/P1 fixes across Areas 3-6 (zero-GPU)."""
    from collections import OrderedDict
    from fractions import Fraction
    import time as _time
    import numpy as np
    import torch
    import torch.nn as nn
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.reporting as repmod
    import proofline.hw_evidence as hwmod
    import proofline.ptx_perf as ptxmod
    import proofline.bench as bmod
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.devices import GPU_PRESETS

    # --- Area 3: megakernel ---
    assert "contiguous" not in mkmod._INDEPENDENT_ELEMENTWISE_TOKENS
    assert "pointwise" not in mkmod._INDEPENDENT_ELEMENTWISE_TOKENS
    assert "rot90" in mkmod._LAYOUT_CHANGING_POINTWISE_TOKENS

    spec_bad_ns = mkmod._resolve_reduction_spec(
        OpNode(id=0, name="layer_norm", kind="norm", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"normalized_shape": (999,)}),
        (2, 8, 16),
    )
    assert spec_bad_ns["axes"] is None and spec_bad_ns["contiguous_slice"] is False

    dag_ov = ComputeDAG(
        name="C2PMonotone",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="linear", kind="gemm", W_fwd=5e9, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=2e6, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (64, 1024)}),
            OpNode(id=1, name="sum", kind="reduction", W_fwd=1e6, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e7, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"dim": -1, "out_shape": (64, 1)}),
            OpNode(id=2, name="relu", kind="relu", W_fwd=1e8, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=5e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(1,), attrs={"out_shape": (64, 1)}),
        ],
    )
    ov_lo = mkmod.analyze_inter_kernel_boundaries(dag_ov, GPU_PRESETS["h100"], overlap_efficiency=0.5)
    ov_hi = mkmod.analyze_inter_kernel_boundaries(dag_ov, GPU_PRESETS["h100"], overlap_efficiency=0.9)
    assert ov_hi["t_megakernel_est_us_raw"] <= ov_lo["t_megakernel_est_us_raw"]

    smem_dag = ComputeDAG(
        name="BigBP",
        dtype="bf16",
        nodes=[
            OpNode(id=0, name="relu_0", kind="relu", W_fwd=1e5, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), attrs={"out_shape": (16, 16)}),
            OpNode(id=1, name="relu_1", kind="relu", W_fwd=1e5, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1e5, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (16, 16)}),
        ],
    )
    many_bp = {
        "status": "ok",
        "kernels": (
            [{"kernel_id": f"k{i}", "op_ids": [0], "est_smem_kb": 10.0, "est_regs_per_thread": 32, "T_fused_us": 1.0} for i in range(10000)]
            + [{"kernel_id": "k_other", "op_ids": [1], "est_smem_kb": 12.0, "est_regs_per_thread": 32, "T_fused_us": 1.0}]
        ),
    }
    t0_mk = _time.perf_counter()
    res_many = mkmod.analyze_inter_kernel_boundaries(smem_dag, GPU_PRESETS["h100"], blueprint=many_bp)
    assert (_time.perf_counter() - t0_mk) < 2.0
    assert (res_many["resource_wall"]["same_cta_concurrent_smem_kb"] or 0.0) >= 22.0

    # --- Area 4: optimizer & reporting ---
    errs_s: list[str] = []
    assert optmod._validate_kernel_lat_entry({"T_fused_us": 10.0, "T_fused_us_raw": 10.08}, 0, "k[0]", errs_s) is None and errs_s

    bwd_dw_bp = {
        "status": "ok",
        "T_fused_est_us": 5.0,
        "T_unfused_est_us": 10.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "summary": {"workload_has_work": True, "T_unfused_us": 10.0, "T_fused_us": 5.0},
        "training_step_summary": {
            "t_step_unfused_us": 30.0,
            "t_step_fused_us": 15.0,
            "t_bwd_step_unfused_us": 20.0,
            "t_bwd_fused_overlapped_us": 10.0,
            "t_bwd_fused_serial_us": 12.0,
            "t_bwd_dx_critical_us": 5.0,
            "t_bwd_dw_parallel_us": 15.0,
            "total_hbm_fused_mb": 2.0,
            "total_hbm_unfused_mb": 4.0,
        },
    }
    vc_dw = optmod._validate_blueprint_completeness(bwd_dw_bp, include_backward=True, raw_dag_has_work=True)
    assert vc_dw["manifest_complete"] is False and any("bwd_serial_below_dw_parallel" in e for e in vc_dw["completeness_errors"])
    cert_dw = optmod.evaluate_blueprint_step_certification(bwd_dw_bp, vc_dw)
    assert cert_dw["step_certified"] is False

    bp_html_ok = repmod.render_blueprint_html_report(
        {
            "status": "ok",
            "summary": {"workload_has_work": True, "T_unfused_us": 10.0, "T_fused_us": 8.0},
            "kernels": [{"kernel_id": "k0", "title": "k0", "T_fused_us": 8.0, "T_fused_us_raw": 8.0}],
        }
    )
    assert "<!doctype html>" in bp_html_ok.lower()

    d_small = repmod.diff_reports(
        {"model": "A", "T_abs_floor_us": 1e-5},
        {"model": "B", "T_abs_floor_us": 2e-5},
    )
    m_lat = next(r for r in d_small["metrics"] if r["key"] == "T_abs_floor_us")
    assert m_lat["baseline"] > 0 and m_lat["candidate"] > 0 and m_lat["delta"] > 0
    html_small = repmod.render_html_report(d_small)
    assert "1e-05" in html_small and "2e-05" in html_small

    tampered_plan = {
        "model": "Tiny",
        "device": "h100",
        "arch": "sm_90",
        "dtype": "bf16",
        "depth": "tile",
        "execution_contract": {"phase_scope": "fwd"},
        "bounds_summary_us": {"T_eager_us": 10.0, "T_canonical_stage_us": 5.0, "T_abs_floor_us": 2.0},
        "external_evidence": {
            "paired_benchmark": {"schema_version": "proofline.bench.v1", "device": "cpu", "dtype": "fp32", "passed": True},
            "paired_benchmark_validation": {"valid": True, "derived_evidence_tier": "MEASURED"},
        },
    }
    plan_txt = optmod.format_optimization_plan(tampered_plan)
    assert "MEASURED_SPEEDUP_VERIFIED" not in plan_txt
    plan_html = repmod.render_optimize_html_report(tampered_plan)
    assert "INVALID" in plan_html or "UNMEASURED" in plan_html or "REJECTED" in plan_html

    # --- Area 5: hw_evidence & ptx_perf ---
    occ_csv = "Kernel Name,sm__maximum_warps_per_active_cycle_pct\n\"K\",50.1\n"
    rec_occ = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "K", "best_schedule": {"occupancy_pct": 50.0}}]},
        ncu_csv=occ_csv,
    )
    assert next(c for c in rec_occ["reconciliation_checks"] if c["check"] == "theoretical_occupancy")["status"] == "CONFIRMED"

    wide_units_csv = "Kernel Name,sm__maximum_warps_per_active_cycle_pct\n,bytes\n\"K\",50.0\n"
    parsed_wu = hwmod.parse_ncu_csv(wide_units_csv)
    assert parsed_wu["kernels"] and parsed_wu["kernels"][0].get("raw_metrics", {}).get("theoretical_occupancy_pct") is None

    rec_sa = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_zero_spills": True}}]},
        sass_dump='code for sm_80\nFunction : K\n.headerflags @"EF_CUDA_SM90"\n/*0000*/ EXIT;\n',
        target_kernel_name="K",
    )
    assert rec_sa["identity_binding"]["cross_artifact_arch_conflict"] is True

    rec_reg_c = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_zero_spills": True}}]},
        ptxas_log="ptxas info : Compiling entry function 'K' for 'sm_90'\nptxas info : Used 48 registers, 0 bytes smem\n",
        inductor_cache={"status": "partial", "evidence": "COMPILED", "kernels": [{"kernel_name": "K", "arch": "sm_90", "compiled_regs": 64, "spill_evidence_status": "CONFIRMED_ZERO_SPILL"}]},
        target_kernel_name="K",
    )
    sp_chk = next(c for c in rec_reg_c["reconciliation_checks"] if c["check"] == "register_spills")
    assert sp_chk["status"] == "WARN" and sp_chk.get("conflict_detected") is True

    rec_sp_u = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_zero_spills": True}}]},
        ptxas_log="ptxas info : Compiling entry function 'K' for 'sm_90'\nptxas info : Used 64 registers, 128 bytes spill stores, 64 bytes spill loads, 0 bytes smem\n",
        inductor_cache={"status": "partial", "evidence": "COMPILED", "kernels": [{"kernel_name": "K", "arch": "sm_90", "compiled_regs": 64, "spill_evidence_status": "UNVERIFIED"}]},
        target_kernel_name="K",
    )
    sp_u = next(c for c in rec_sp_u["reconciliation_checks"] if c["check"] == "register_spills")
    assert sp_u["status"] == "WARN" and sp_u.get("conflict_detected") is True

    smem_ncu = {"status": "ok", "evidence": "MEASURED", "kernels": [{"kernel_name": "K", "smem_bank_conflicts_total": 4.0, "smem_requests_total": 100.0}]}
    rec_sm = hwmod.reconcile_hardware_evidence({"kernel_schedules": [{"target": "K", "best_schedule": {"predicted_kernel_wide_smem_conflict_free": True}}]}, ncu_csv=smem_ncu)
    assert next(c for c in rec_sm["reconciliation_checks"] if c["check"] == "smem_bank_conflicts")["status"] == "REFUTED"

    ptx_src = (
        "import triton\nimport triton.language as tl\n"
        "for _ in range(1):\n    continue\n"
        "@triton.jit\ndef K_after_cont(x, BLOCK_M=128):\n    tl.load(x)\n"
        "for _ in range(1):\n    break\nelse:\n"
        "    @triton.jit\n    def Dead_Else(x, BLOCK_M=128):\n        pass\n"
        "def f_shadow(range, tl):\n"
        "    for _ in range(1):\n        tl.load(0)\n"
        "class C:\n"
        "    try:\n        raise (K_raise := None)\n    except Exception:\n        pass\n"
        "    match 1:\n        case _ if (K_guard := None):\n            pass\n"
    )
    p_ptx = tmp_path / "r19_ast.py"
    p_ptx.write_text(ptx_src, encoding="utf-8")
    r_ptx = ptxmod.inspect_inductor_kernels(p_ptx)
    p_names = [k["kernel"] for k in r_ptx["kernels"]]
    assert "K_after_cont" in p_names and "Dead_Else" not in p_names

    many_try = "import triton\nimport triton.language as tl\ntry:\n" + "".join(
        f"    @triton.jit\n    def K_{i}(x):\n        tl.load(x)\n" for i in range(600)
    ) + "except Exception:\n    pass\n"
    p_many = tmp_path / "r19_many.py"
    p_many.write_text(many_try, encoding="utf-8")
    t0_p = _time.perf_counter()
    r_many = ptxmod.inspect_inductor_kernels(p_many)
    assert (_time.perf_counter() - t0_p) < 10.0 and len(r_many["kernels"]) == 600

    # --- Area 6: bench ---
    c256 = getattr(np, "complex256", np.clongdouble)
    c1, c2 = c256(1 + 2j), c256(1 + 2j)
    t_key = torch.ones(1)
    assert bmod._compare_output_trees(
        bmod._freeze_to_cpu({t_key: c1}), bmod._freeze_to_cpu({t_key: c2}), rtol=1e-5, atol=1e-5, require_dtype_match=True
    )["passed"] is True
    assert bmod._compare_output_trees(c1, c2, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True
    fr_ld = bmod._scalar_to_exact_fraction(np.longdouble(1 << 64), np)
    assert fr_ld == Fraction(1 << 64)
    assert Fraction((1 << 64) + 1) != fr_ld

    class _SubBA(bytearray):
        pass

    ba1 = _SubBA(b"ab")
    ba1.tag = 1
    ba2 = _SubBA(b"ab")
    ba2.tag = 2
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(ba1), bmod._freeze_to_cpu(ba2), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False

    tg1 = torch.ones(2, requires_grad=True)
    tg2 = torch.ones(2, requires_grad=True)
    tg1.grad = torch.ones(2)
    tg2.grad = torch.zeros(2)
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(tg1), bmod._freeze_to_cpu(tg2), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False

    raw_buf = bytearray(32)
    a_buf1 = np.frombuffer(raw_buf, dtype=np.float32)
    _, _, off1, _ = bmod._numpy_storage_and_offset(a_buf1[1:], id(a_buf1[1:]))
    _, _, off2, _ = bmod._numpy_storage_and_offset(a_buf1[2:], id(a_buf1[2:]))
    assert off2 - off1 == 4

    ma1 = np.ma.MaskedArray([1.0, 2.0], mask=[False, True], fill_value=np.float64(999.0))
    ma2 = np.ma.MaskedArray([1.0, 2.0], mask=[False, True], fill_value=np.float64(1000.0))
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(ma1), bmod._freeze_to_cpu(ma2), rtol=1.0, atol=1.0, require_dtype_match=True)["passed"] is False or bmod._compare_output_trees(bmod._freeze_to_cpu(ma1), bmod._freeze_to_cpu(ma2), rtol=1e-5, atol=1e-5, require_dtype_match=True)["max_abs_diff"] in (0.0, None)
    nd_ro = np.array([1.0, 2.0])
    nd_ro.setflags(write=False)
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(nd_ro), bmod._freeze_to_cpu(np.array([1.0, 2.0])), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False

    class _EmptyBox:
        pass

    class _MutBoxMod(nn.Module):
        def __init__(self, flag: int) -> None:
            super().__init__()
            self.flag = flag
        def forward(self, x: torch.Tensor, b: Any) -> torch.Tensor:
            if self.flag == 1:
                b.x = 1
            return x + 1.0

    r_box = bmod.benchmark_pair(_MutBoxMod(1), _MutBoxMod(0), (torch.ones(2), _EmptyBox()), backend="cpu", dtype="fp32", warmup=0, iters=1)
    assert r_box["parity"]["passed"] is False

    tx_p = torch.complex(torch.ones(2), torch.ones(2))
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(tx_p.conj()), bmod._freeze_to_cpu(tx_p), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False
    tx_n = torch.ones(2)
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(tx_n.neg()), bmod._freeze_to_cpu(tx_n), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False

    assert bmod._typed_key(np.float32(0.0)) != bmod._typed_key(np.float32(-0.0))
    assert bmod._compare_output_trees(np.datetime64(1, "ns"), 1, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False
    r_list = [range(0, 10, 2)]
    snap_rng = bmod._snapshot_input_state(r_list, _allow_cycles=True)
    r_list[0] = range(0, 10, 3)
    assert bmod._input_mutated(snap_rng, r_list) is True

    class _OrdSub(OrderedDict):
        def items(self):
            return list(super().items())

    od_s = _OrdSub([("b", 1), ("a", 2)])
    assert [k for k, _ in bmod._static_dict_items(od_s)] == ["b", "a"]

    t_exp = torch.ones(1, dtype=torch.float32).expand(4096, 4096)
    cl_exp = bmod._clone_tensor_preserve_storage_layout(t_exp)
    assert cl_exp.stride() == (0, 0) and cl_exp.untyped_storage().nbytes() == 4

    cyc_l: list[Any] = []
    cyc_l.append(cyc_l)
    assert bmod._snapshot_input_state(cyc_l, _allow_cycles=True) is not None

    box_nd = _EmptyBox()
    base_nd = np.arange(8, dtype=np.float32)
    box_nd.arr = base_nd[::2]
    comp_box_nd = bmod._snapshot_container_structure_compact(box_nd)
    assert comp_box_nd is not None
    assert bmod._compact_container_structure_mutated(comp_box_nd, box_nd) is False
    base_nd[2] = 999.0
    assert bmod._compact_container_structure_mutated(comp_box_nd, box_nd) is True

    class _CycDt:
        kind = "i"
        itemsize = 4
        fields = None
        subdtype = None

    cdt = _CycDt()
    cdt.subdtype = (cdt, (1,))
    ps_w: set[str] = set()
    bmod._collect_np_dtype_witnesses(cdt, ps_w)
    assert bmod._numpy_dtype_meets_precision(
        cdt,
        allowed_float_dtypes=bmod._FP32_ALLOWED_FLOATS,
        allowed_complex_dtypes=bmod._FP32_ALLOWED_COMPLEX,
    ) is True


def test_r20_hardening_all_areas(tmp_path: Path) -> None:
    import collections
    from fractions import Fraction
    import tracemalloc
    import numpy as np

    import proofline.bench as bmod
    import proofline.hw_evidence as hwmod
    import proofline.megakernel as mkmod
    import proofline.optimizer as optmod
    import proofline.ptx_perf as ptxmod
    import proofline.reporting as repmod
    from proofline.devices import GPU_PRESETS
    from proofline.autodiff_bounds import ComputeDAG, OpNode

    # --- Area 3: megakernel ---
    # P0-01: GLU / SwiGLU / GeGLU / ReGLU are NOT independent elementwise
    for tok in ("glu", "glu_backward", "swiglu", "geglu", "reglu"):
        assert tok in mkmod._LAYOUT_CHANGING_POINTWISE_TOKENS
        assert tok not in mkmod._INDEPENDENT_ELEMENTWISE_TOKENS
    p_glu = {
        "n_ctas": 4,
        "out_shape": (4, 16),
        "family": "pointwise",
        "kind": "pointwise",
        "raw_kind": "glu_backward",
        "name_tokens": {"glu", "backward"},
        "op": "glu_backward",
    }
    c_relu = {
        "n_ctas": 4,
        "out_shape": (4, 16),
        "family": "pointwise",
        "kind": "pointwise",
        "raw_kind": "relu",
        "name_tokens": {"relu"},
        "op": "relu",
    }
    assert mkmod._edge_streaming_tile_ready_frac_exact(p_glu, c_relu) == Fraction(0)
    assert mkmod._edge_streaming_tile_ready_frac_exact(c_relu, p_glu) == Fraction(0)

    # P1-01: invalid normalized_shape + explicit dim fails closed
    bad_ns_node = OpNode(
        id=0,
        name="layer_norm",
        kind="norm",
        W_fwd=1.0,
        W_bwd_dx=0.0,
        W_bwd_dw=0.0,
        Q_fwd=1.0,
        Q_bwd_store=0.0,
        Q_bwd_remat=0.0,
        attrs={"normalized_shape": -1, "dim": -1, "out_shape": (4, 16)},
    )
    bad_ns_spec = mkmod._resolve_reduction_spec(bad_ns_node, (4, 16))
    assert bad_ns_spec["signature"] is None and bad_ns_spec["axes"] is None

    # P1-02: sparse dual-SMEM disjoint-pair search stays linear in memory on thousands of unique kernels
    n_ops_sparse = 2500
    sparse_nodes = [
        OpNode(
            id=i,
            name=f"pw_{i}",
            kind="pointwise",
            W_fwd=1e4,
            W_bwd_dx=0.0,
            W_bwd_dw=0.0,
            Q_fwd=1e4,
            Q_bwd_store=0.0,
            Q_bwd_remat=0.0,
            parents=(),
            attrs={"out_shape": (1, 16)},
        )
        for i in range(n_ops_sparse)
    ]
    sparse_dag = ComputeDAG(name="sparse_dag", nodes=sparse_nodes, dtype="bf16")
    sparse_kernels = [
        {
            "kernel_id": f"sk_{i}",
            "op_ids": [i],
            "infeasible": False,
            "est_smem_kb": 16.0 if i < 2498 else 32.0,
            "t_est_us": 1.0,
        }
        for i in range(n_ops_sparse)
    ]
    tracemalloc.start()
    try:
        res_sparse = mkmod.analyze_inter_kernel_boundaries(
            sparse_dag,
            GPU_PRESETS["h100"],
            dtype="bf16",
            blueprint={"status": "partial", "kernels": sparse_kernels},
        )
        _, peak_sparse_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res_sparse["resource_wall"]["same_cta_concurrent_smem_kb"] == pytest.approx(84.0)
    assert peak_sparse_b < 24 * 1024 * 1024

    # --- Area 4: optimizer & reporting ---
    # P0-01: cross-alias (0.0 vs 0.014) rejected in both optimizer & reporting
    errs_lat: list[str] = []
    kd_zero_vs_small = {"kernel_id": "k0", "op_ids": [0], "infeasible": False, "T_fused_us": 0.0, "t_est_us": 0.014}
    assert optmod._validate_kernel_lat_entry(kd_zero_vs_small, 0, "fwd", errs_lat) is None and errs_lat
    html_bp_zero = repmod.render_blueprint_html_report(
        {"model": "M", "device": "h100", "status": "ok", "kernels": [kd_zero_vs_small]}
    )
    assert "k0" in html_bp_zero

    # P0-02: tiny backward lower bound (0.0009 us) cannot be masked when T_seq == T_fw > 0
    bp_tiny_bwd = {
        "status": "ok",
        "T_fused_est_us": 10.0,
        "T_fused_est_us_raw": 10.0,
        "kernels": [
            {"kernel_id": "f0", "op_ids": [0], "infeasible": False, "t_est_us": 10.0, "t_est_us_raw": 10.0}
        ],
        "backward_kernels": [
            {"kernel_id": "b0", "op_ids": [0], "infeasible": False, "t_est_us": 0.0009, "t_est_us_raw": 0.0009}
        ],
        "training_step_summary": {
            "T_fwd_us": 10.0,
            "T_bwd_lower_bound_us": 0.0009,
            "T_bwd_lower_bound_us_raw": 0.0009,
            "T_bwd_serial_upper_bound_us": 0.0009,
            "T_bwd_serial_upper_bound_us_raw": 0.0009,
            "T_step_sequential_us": 10.0,
            "T_step_sequential_us_raw": 10.0,
            "n_fwd_kernels": 1,
            "n_bwd_kernels": 1,
        },
    }
    vb_seq_bad = optmod._validate_blueprint_completeness(
        bp_tiny_bwd, include_backward=True, raw_dag_has_work=True, required_dag_op_ids={0}, all_dag_op_ids={0}
    )
    assert vb_seq_bad["whole_plan_feasible"] is False and any("seq" in e or "step" in e for e in vb_seq_bad["completeness_errors"])

    # P1-03: rounded bwd serial slightly below sum of rounded backward kernels is tolerated, but 0.0 is still rejected
    bp_round_bwd = {
        "status": "ok",
        "T_fused_est_us": 10.0,
        "T_fused_est_us_raw": 10.0,
        "kernels": [{"kernel_id": "f0", "op_ids": [0], "infeasible": False, "t_est_us": 10.0}],
        "backward_kernels": [
            {"kernel_id": f"b{i}", "op_ids": [0], "infeasible": False, "t_est_us": 0.004} for i in range(2)
        ],
        "training_step_summary": {
            "T_fwd_us": 10.0,
            "T_bwd_lower_bound_us": 0.001,
            "T_bwd_serial_upper_bound_us": 0.007,
            "T_step_sequential_us": 10.007,
            "n_fwd_kernels": 1,
            "n_bwd_kernels": 2,
        },
    }
    vb_round_ok = optmod._validate_blueprint_completeness(
        bp_round_bwd, include_backward=True, raw_dag_has_work=True, required_dag_op_ids={0}, all_dag_op_ids={0}
    )
    assert not any("bwd_serial_below_bwd_kernels_sum" in e for e in vb_round_ok["completeness_errors"])

    # P0-03: generated Triton scaffold verifies input immutability for both parity and benchmark
    triton_src = optmod._emit_triton_autotune_scaffold(
        {
            "problem": {"batch": 1, "M": 16, "N": 16, "K": 16},
            "triton_autotune_configs": [
                {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16, "GROUP_SIZE_M": 1, "SPLIT_K": 1, "num_stages": 2, "num_warps": 4}
            ],
        },
        GPU_PRESETS["h100"],
        "bf16",
    )
    assert "torch.equal(a, a_snap)" in triton_src and "torch.equal(a, a_bench_snap)" in triton_src

    # P1-01: non-dict paired_benchmark overrides forged evidence_tiers["paired_candidate_speedup"]
    forged_plan = {
        "model": "Tiny",
        "device": "h100",
        "arch": "sm_90",
        "dtype": "bf16",
        "depth": "tile",
        "execution_contract": {"phase_scope": "fwd"},
        "bounds_summary_us": {"T_eager_us": 10.0, "T_canonical_stage_us": 5.0, "T_abs_floor_us": 2.0},
        "evidence_tiers": {"paired_candidate_speedup": "EXACT_PTX"},
        "external_evidence": {"paired_benchmark": "invalid"},
    }
    forged_txt = optmod.format_optimization_plan(forged_plan)
    assert "EXACT_PTX" not in forged_txt and "REJECTED" in forged_txt
    forged_html = repmod.render_optimize_html_report(forged_plan)
    assert "EXACT_PTX" not in forged_html and "UNMEASURED" in forged_html

    # P1-02: render_html_report uses delta_pct_raw to show tiny nonzero delta_pct
    d_dp = repmod.diff_reports({"T_stage_fwd_us": 1000000.0}, {"T_stage_fwd_us": 1000001.0})
    html_dp = repmod.render_html_report(d_dp)
    assert "0.0001" in html_dp and "<td>0.000</td>" not in html_dp

    # --- Area 5: hw_evidence & ptx_perf ---
    # P0-01/P0-02/P1-04 (NCU CSV): BOM repeated header, dimensionless "1" unit, 10**400 OverflowError guard
    bom_csv = (
        '\ufeff"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","k0","gpu__time_duration.sum","ns","1000"\n'
        '"0","k0","some_unmapped_metric","1","42"\n'
        '\ufeff"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"1","k1","gpu__time_duration.sum","ns","2000"\n'
        '"1","k1","sm__maximum_warps_per_active_cycle_pct","ratio","' + ("9" * 400) + '"\n'
    )
    parsed_bom = hwmod.parse_ncu_csv(bom_csv)
    assert len(parsed_bom["kernels"]) == 2
    assert parsed_bom["kernels"][0]["kernel_name"] == "k0" and parsed_bom["kernels"][1]["kernel_name"] == "k1"
    wide_dim1_csv = 'Kernel Name,some_unmapped,gpu__time_duration.sum\n,1,ns\n"k_dim1",99,1500\n'
    parsed_dim1 = hwmod.parse_ncu_csv(wide_dim1_csv)
    assert len(parsed_dim1["kernels"]) == 1 and parsed_dim1["kernels"][0]["duration_us"] == pytest.approx(1.5)

    # P0-05 (hw_evidence): exact_rationals physical domain validation
    import copy as py_copy
    bad_ncu_rep = py_copy.deepcopy(parsed_dim1)
    bad_ncu_rep["kernels"][0]["l1_hit_rate_pct"] = 100.0
    bad_ncu_rep["kernels"][0]["raw_metrics"]["l1_hit_rate_pct"] = 100.0
    bad_ncu_rep["kernels"][0]["raw_metrics"]["exact_rationals"]["l1_hit_rate_pct"] = "1000000000000000001/10000000000000000"
    ok_ncu_er, err_ncu_er = hwmod._validate_preparsed_ncu(bad_ncu_rep)
    assert ok_ncu_er is False and "100%" in str(err_ncu_er)

    # P0-03 (hw_evidence): mixed hashed + hashless cache variants still check ptxas spill provenance
    c_mix = tmp_path / "ind_mix"
    (c_mix / "triton" / "h0").mkdir(parents=True)
    (c_mix / "triton" / "h1").mkdir(parents=True)
    (c_mix / "triton" / "h0" / "k.json").write_text('{"name": "triton_k", "hash": "sha_match"}', encoding="utf-8")
    (c_mix / "triton" / "h1" / "k.json").write_text('{"name": "triton_other"}', encoding="utf-8")
    (c_mix / "ptxas.log").write_text(
        "ptxas info : Compiling entry function 'triton_k' for 'sm_90'\n"
        "ptxas info : Used 32 registers, 0 bytes smem, 16 bytes spill stores, 0 bytes spill loads\n",
        encoding="utf-8",
    )
    rec_mix = hwmod.reconcile_hardware_evidence(
        {"kernel_schedules": [{"target": "triton_k", "best_schedule": {"predicted_zero_spills": True}}]},
        inductor_cache=c_mix,
        ptxas_log=c_mix / "ptxas.log",
        target_kernel_name="triton_k",
    )
    assert any(c.get("check") == "register_spills" and c.get("status") == "REFUTED" for c in rec_mix["reconciliation_checks"])

    # P0-04 & P1-06 (SASS arch isolation + sm_90 -> sm_90a refinement)
    s_untagged = hwmod.parse_sass_dump(
        'Function : K\n/*0000*/ EXIT ;\nFunction : Other\n.headerflags @"EF_CUDA_SM90"\n/*0010*/ EXIT ;\n'
    )
    assert s_untagged["kernels"][0].get("arch") is None
    assert s_untagged["kernels"][1].get("arch") == "sm_90"
    s_refined = hwmod.parse_sass_dump(
        'code for sm_90\nFunction : A\n.headerflags @"EF_CUDA_SM90A"\n/*0000*/ EXIT ;\nFunction : B\n/*0010*/ EXIT ;\n'
    )
    assert s_refined["multi_arch_fatbin"] is False
    assert s_refined["kernels"][1].get("arch") == "sm_90"

    # P1-05 (Inductor multi-call async_compile statement provenance isolation)
    src_multi_ac = (
        "async_compile.triton('triton_a', '''\n"
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef triton_a(p):\n    tl.load(p)\n"
        "''', device_str='cuda'),\n"
        "async_compile.triton('triton_b', '''\n"
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef triton_b(p):\n    tl.store(p, 0)\n"
        "''', device_str='cuda')\n"
    )
    ind_multi = ptxmod.inspect_inductor_kernels(src_multi_ac)
    assert len(ind_multi["kernels"]) == 2
    assert ind_multi["kernels"][0]["tl_loads"] == 1 and ind_multi["kernels"][1]["tl_stores"] == 1
    assert not ind_multi["embedded_parse_errors"]

    # P0-06, P0-07, P1-01, P1-02, P1-03, P1-07, P1-08 (ptx_perf AST hardening)
    assert "next" in ptxmod._EAGER_GENERATOR_CONSUMERS
    ast_tricky = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\n"
        "def k_tricky(p, mgr, cond):\n"
        "    cond and (tl := None)\n"
        "    next((tl.load(p + i) for i in (0,)))\n"
        "    with mgr:\n"
        "        return\n"
        "        tl.store(p, 1)\n"
    )
    ind_tricky = ptxmod.inspect_inductor_kernels(ast_tricky)
    assert ind_tricky["kernels"][0]["tl_loads"] == 1
    assert ind_tricky["kernels"][0]["tl_stores"] == 0

    # P0-07 & P1-03: class global range kill & lambda param range shadowing handled cleanly
    import ast as py_ast
    cls_node = py_ast.parse("class Box:\n    global range\n    range = lambda x: []\n").body[0]
    assert "range" in ptxmod._ast_class_global_killed_names(cls_node, allow_builtin_range=True, allow_tl_range=False)

    # Deep nested singleton loops converge fast (P1-01)
    loop_lines = ["    " * (d + 1) + "for _ in range(1):" for d in range(20)]
    ast_deep_loops = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k_deep(p):\n" + "\n".join(loop_lines) + "\n" + "    " * 21 + "tl.load(p)\n"
    )
    ind_deep = ptxmod.inspect_inductor_kernels(ast_deep_loops)
    assert ind_deep["kernels"][0]["tl_loads"] == 1

    # --- Area 6: bench ---
    # P0-01 & P0-04: np.longdouble vs atol and vs np.timedelta64
    res_ld = bmod._compare_output_trees(np.longdouble(0.1), 0.0, rtol=0.0, atol=0.1, require_dtype_match=False)
    assert res_ld["passed"] is True
    res_td = bmod._compare_output_trees(np.longdouble(1.0), np.timedelta64(1, "D"), rtol=1e-5, atol=1e-5, require_dtype_match=False)
    assert res_td["passed"] is False

    # P0-03: conjugated view slice does not double-toggle is_conj()
    c_root = torch.complex(torch.tensor([1.0, 2.0]), torch.tensor([3.0, -4.0]))
    c_view = c_root.conj()[:]
    c_cloned = bmod._clone_tensor_preserve_storage(c_view, torch.device("cpu"), c_view.dtype, {})
    assert bool(c_cloned.is_conj()) is True
    assert torch.allclose(c_cloned.resolve_conj(), c_view.resolve_conj())

    # P0-02 & P1-06: structured np.ndarray & structured MaskedArray
    dt_st = np.dtype([("f", "<f4"), ("i", "<i4")])
    arr_st_a = np.array([(1.0, 2), (3.0, 4)], dtype=dt_st)
    arr_st_b = np.array([(1.0, 2), (3.0, 5)], dtype=dt_st)
    assert bmod._compare_output_trees(arr_st_a, arr_st_a.copy(), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True
    assert bmod._compare_output_trees(arr_st_a, arr_st_b, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False
    ma_st_a = np.ma.MaskedArray(arr_st_a, mask=np.array([(False, True), (False, False)], dtype=[("f", bool), ("i", bool)]))
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(ma_st_a), bmod._freeze_to_cpu(ma_st_a.copy()), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True

    # P1-01 & P1-04: huge 0-stride Torch expand(2**34) & NumPy broadcast_to(..., (2**34,)) without OOM
    t_huge = torch.ones(1, dtype=torch.float32).expand(2**34)
    assert len(bmod._tensor_content_sha256(t_huge)) == 64
    assert bmod._tensors_bit_identical(t_huge, torch.ones(1, dtype=torch.float32).expand(2**34)) is True
    assert bmod._compare_output_trees(t_huge, t_huge, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True
    np_huge = np.broadcast_to(np.array([1.5], dtype=np.float32), (2**34,))
    np_huge_c = bmod._clone_ndarray_preserve_layout(np_huge, allow_broadcast_fallback=True)
    assert np_huge_c.shape == (2**34,) and float(np_huge_c[0]) == pytest.approx(1.5)
    assert bmod._compare_output_trees(np_huge, np_huge_c, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True

    # P1-02: compact budget cap accounts per-record overhead & marks audit_complete=False when exceeded
    b_state: dict[str, Any] = {"compact_meta_bytes": bmod._HISTORY_STRONG_BUDGET_BYTES - 512}
    box_fin = [(torch.zeros(1),)]
    t_snap_over = bmod._extract_orig_snaps_for_history(
        bmod._snapshot_input_state((torch.zeros(1),)), compact=True
    )
    fin_over = bmod._finalize_history_audit_entry(
        t_snap_over[0], t_snap_over[1], box_fin, compact=True, budget_state=b_state,
        orig_mut_snaps=t_snap_over[2], orig_t_objs=t_snap_over[3],
    )
    assert fin_over["audit_complete"] is False

    # P1-05: self-referential cycle does NOT emit numeric evidence
    cyc_r: list[Any] = []
    cyc_r.append(cyc_r)
    cyc_c: list[Any] = []
    cyc_c.append(cyc_c)
    res_cyc_r20 = bmod._compare_output_trees(bmod._freeze_to_cpu(cyc_r), bmod._freeze_to_cpu(cyc_c), rtol=1e-5, atol=1e-5, require_dtype_match=True)
    assert res_cyc_r20["passed"] is False and res_cyc_r20["n_numeric_non_tensor_leaves"] == 0 and res_cyc_r20["n_metadata_leaves"] == 1

    # P1-07 & P1-08: compact tensor attrs track nested y.grad and custom container subclass attrs
    class _TaggedList(list):
        pass

    tl_obj = _TaggedList([1, 2])
    tl_obj.tag = "before"
    t_owner = torch.zeros(2)
    t_child = torch.ones(2, requires_grad=True)
    t_child.grad = torch.zeros(2)
    t_owner.tl = tl_obj
    t_owner.child = t_child
    sig_before = bmod._snapshot_tensor_custom_attrs_compact(t_owner)
    tl_obj.tag = "after"
    assert bmod._snapshot_tensor_custom_attrs_compact(t_owner) != sig_before
    tl_obj.tag = "before"
    t_child.grad.fill_(5.0)
    assert bmod._snapshot_tensor_custom_attrs_compact(t_owner) != sig_before

    # P1-03: validate_bench_report accepts INTERNAL_DOWNCAST_UNVERIFIED with baseline_low_vs_fp32
    class _IdentityBf16Mod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    rep_dc = bmod.benchmark_pair(
        _IdentityBf16Mod(),
        _IdentityBf16Mod(),
        (torch.ones(4, dtype=torch.bfloat16),),
        backend="cpu",
        dtype="bf16",
        warmup=0,
        iters=2,
    )
    assert isinstance(rep_dc["parity"].get("baseline_low_vs_fp32"), dict)
    rep_dc["parity"]["fp32_reference"] = {
        "status": "INTERNAL_DOWNCAST_UNVERIFIED",
        "passed": None,
        "output_precision_verified": False,
        "reason": "Post-warmup or timing output leaf downcast below required workload precision.",
    }
    rep_dc["parity"]["status"] = "PASSED_SAME_DTYPE_ONLY"
    rep_dc["parity_status"] = "PASSED_SAME_DTYPE_ONLY"
    rep_dc["evidence_tier"] = "MEASURED_SAME_DTYPE_ONLY"
    assert bmod.validate_bench_report(rep_dc)[0] is True


def test_r21_hardening_all_areas() -> None:
    import ast
    from fractions import Fraction
    import numpy as np
    import torch
    import torch.nn as nn

    from proofline import bench as bmod
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptmod
    from proofline.autodiff_bounds import OpNode

    # --- Area 3 (megakernel.py) ---
    prod_st = {"n_ctas": 4, "out_shape": [4, 1024], "family": "reduction", "is_shape_preserving_reduction": True, "reduction_contiguous_slice": True, "reduction_slice_elems": 1024, "reduction_signature": ((1,), (4,)), "raw_kind": "layernorm", "name_tokens": {"layernorm"}}
    cons_clean = {"n_ctas": 4, "out_shape": [4, 1024], "family": "reduction", "is_shape_preserving_reduction": True, "reduction_contiguous_slice": True, "reduction_slice_elems": 1024, "reduction_signature": ((1,), (4,)), "raw_kind": "layernorm", "name_tokens": {"layernorm"}}
    cons_trans = {"n_ctas": 4, "out_shape": [4, 1024], "family": "reduction", "is_shape_preserving_reduction": True, "reduction_contiguous_slice": True, "reduction_slice_elems": 1024, "reduction_signature": ((1,), (4,)), "raw_kind": "transpose", "name_tokens": {"transpose"}}
    assert mkmod._edge_streaming_tile_ready_frac_exact(prod_st, cons_clean) > Fraction(0)
    assert mkmod._edge_streaming_tile_ready_frac_exact(prod_st, cons_trans) == Fraction(0)

    r1_bad = OpNode(
        id=1, name="softmax", kind="reduction",
        W_fwd=16.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=64.0, Q_bwd_store=0.0, Q_bwd_remat=0.0,
        attrs={"dim": 3},
    )
    spec_r1 = mkmod._resolve_reduction_spec(r1_bad, [16])
    assert spec_r1["axes"] is None and spec_r1["signature"] is None and spec_r1["contiguous_slice"] is False

    node_dup = OpNode(
        id=2, name="add", kind="pointwise",
        W_fwd=32.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1024.0, Q_bwd_store=0.0, Q_bwd_remat=0.0,
        parents=(1, 1), attrs={"out_shape": [4, 8]},
    )
    node_dedup = OpNode(
        id=2, name="add", kind="pointwise",
        W_fwd=32.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1024.0, Q_bwd_store=0.0, Q_bwd_remat=0.0,
        parents=(1,), attrs={"out_shape": [4, 8]},
    )
    assert mkmod._estimate_stage_act_and_weight_bytes_exact(
        node_dup, "pointwise", Fraction(4), Fraction(4)
    ) == mkmod._estimate_stage_act_and_weight_bytes_exact(
        node_dedup, "pointwise", Fraction(4), Fraction(4)
    )

    # --- Area 4 (optimizer.py / reporting.py) ---
    errs_lat: list[str] = []
    assert optmod._validate_kernel_lat_entry({"T_fused_us_raw": None}, 0, "bp", errs_lat) is None
    assert errs_lat == ["invalid_or_null_bp_kernel_latency[0]"]
    bp_ext = {
        "required_external_kernel_ids": ["k0"],
        "kernels": [],
        "T_fused_est_us_raw": 10.0,
        "T_unfused_est_us_raw": 20.0,
    }
    cert_bp = optmod.evaluate_blueprint_step_certification(bp_ext)
    assert cert_bp["whole_plan_feasible"] is False

    # --- Area 5 (ptx_perf.py / hw_evidence.py) ---
    deep_expr = ast.parse(" + ".join(["x"] * 1200), mode="eval").body
    d_set, m_set = ptmod._ast_expr_walrus_split(deep_expr)
    assert d_set == set() and m_set == set()
    cmp_expr = ast.parse("1 < (x := 2) < (y := 3)", mode="eval").body
    d_c, m_c = ptmod._ast_expr_walrus_split(cmp_expr)
    assert "x" in d_c and "y" in m_set | m_c

    assert hwmod._is_ncu_header_row(["1", "n/a", "us", "12.5"]) is False
    assert hwmod._is_ncu_header_row(["Kernel Name", "Duration"]) is True

    # --- Area 6 (bench.py) ---
    # P0-01: CPU _tensor_content_sha256 preserves storage resizable()
    x_res = torch.arange(16, dtype=torch.float32)
    assert x_res.untyped_storage().resizable() is True
    _ = bmod._tensor_content_sha256(x_res)
    assert x_res.untyped_storage().resizable() is True

    # P0-02: Newly created output aliasing mutated input vs disjoint clone
    def _fn_alias_new(box: list[Any]) -> torch.Tensor:
        y = torch.ones(4, dtype=torch.float32)
        box.append(y)
        return y

    def _fn_alias_clone(box: list[Any]) -> torch.Tensor:
        y = torch.ones(4, dtype=torch.float32)
        box.append(y)
        return y.clone()

    rep_post_al = bmod.benchmark_pair(_fn_alias_new, _fn_alias_clone, ([],), backend="cpu", dtype="fp32", warmup=0, iters=1)
    assert rep_post_al["parity"]["passed"] is False

    # P0-03 & P0-04: precision check for np.generic key + _FrozenBytearray custom attrs
    tk_f16 = bmod._typed_key(np.float16(1.0))
    assert bmod._all_float_and_complex_leaves_at_least(
        tk_f16,
        allowed_float_dtypes=frozenset({torch.float32, torch.float64}),
        allowed_complex_dtypes=frozenset({torch.complex64, torch.complex128}),
    ) is False
    class _TaggedBytes(bytearray):
        pass
    tb_f16 = _TaggedBytes(b"abc")
    tb_f16.half_t = torch.ones(2, dtype=torch.float16)
    assert bmod._all_float_and_complex_leaves_at_least(
        bmod._freeze_to_cpu(tb_f16),
        allowed_float_dtypes=frozenset({torch.float32, torch.float64}),
        allowed_complex_dtypes=frozenset({torch.complex64, torch.complex128}),
    ) is False

    # P0-05: _module_structural_fingerprint distinguishes None buffer presence
    class _OptBufMod(nn.Module):
        def __init__(self, with_none: bool) -> None:
            super().__init__()
            if with_none:
                self.register_buffer("opt", None)
    assert bmod._module_structure_fingerprint(_OptBufMod(True), "fp32")[0] != bmod._module_structure_fingerprint(_OptBufMod(False), "fp32")[0]

    # P0-06: nested np.float64 NaN payload bit distinction in merkle digest
    nan_a = np.frombuffer(b"\x01\x00\x00\x00\x00\x00\xf8\x7f", dtype=np.float64)[0]
    nan_b = np.frombuffer(b"\x02\x00\x00\x00\x00\x00\xf8\x7f", dtype=np.float64)[0]
    assert bmod._typed_key_merkle_digest((nan_a,), {}, set()) != bmod._typed_key_merkle_digest((nan_b,), {}, set())

    # P0-07, P1-02, P1-04, P1-10, P1-12: huge 0-stride & strided broadcast safety
    arr_st = np.arange(8, dtype=np.float32)[::2]
    arr_br = np.broadcast_to(arr_st, (1_000_000, 4))
    snap_br = bmod._snapshot_input_state((arr_br,))
    assert bmod._input_mutated(snap_br, (arr_br,)) is False
    assert len(bmod._np_ndarray_compact_sig(arr_br, np)) > 0
    big_t = torch.ones(1, dtype=torch.float32).expand(2**24, 2**10)
    big_t_diff = torch.zeros(1, dtype=torch.float32).expand(2**24, 2**10)
    assert bmod._tensors_bit_identical(big_t, big_t) is True
    assert bmod._tensors_bit_identical(big_t, big_t_diff) is False

    dt_s = np.dtype([("x", np.float64), ("y", np.float64)])
    s_base = np.array((1.0, 2.0), dtype=dt_s)
    s_br = np.broadcast_to(s_base, (100,))
    cmp_st = bmod._compare_output_trees(bmod._freeze_to_cpu(s_br), bmod._freeze_to_cpu(s_br), rtol=1e-5, atol=1e-5, require_dtype_match=True)
    assert cmp_st["passed"] is True and cmp_st["n_elements_compared"] == 200

    # P1-05 & P1-06: nested structured MaskedArray + nomask 0-stride
    dt_nest = np.dtype([("a", [("u", np.float64), ("v", np.float64)]), ("b", np.float64)])
    dt_mask = np.dtype([("a", [("u", bool), ("v", bool)]), ("b", bool)])
    ma_d = np.array([((1.0, 2.0), 3.0)], dtype=dt_nest)
    ma_m = np.array([((False, True), False)], dtype=dt_mask)
    ma_obj = np.ma.MaskedArray(ma_d, mask=ma_m)
    cmp_ma = bmod._compare_output_trees(bmod._freeze_to_cpu(ma_obj), bmod._freeze_to_cpu(ma_obj), rtol=1e-5, atol=1e-5, require_dtype_match=True)
    assert cmp_ma["passed"] is True and cmp_ma["n_elements_compared"] == 2

    # P1-11: _compact_tensor_snapshot_status verifies storage via cur_t fallback
    t_live = torch.zeros(4, dtype=torch.float32)
    snap_c = bmod._snapshot_single_tensor_post(t_live, compact=True)
    snap_c["storage_weakref_supported"] = False
    snap_c["storage_weak_ref"] = None
    t_live.untyped_storage()[0] = 7
    assert bmod._compact_tensor_snapshot_status(snap_c) == "mutated"

    # P1-13: non-copyable module in benchmark_pair classifies cleanly instead of raising
    class _BadCopyMod(nn.Module):
        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            raise RuntimeError("boom")
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x
    rep_bc = bmod.benchmark_pair(_BadCopyMod(), nn.Identity(), (torch.ones(2),), backend="cpu", dtype="fp32", warmup=0, iters=1)
    assert rep_bc["ok"] is False and rep_bc["target_isolation"] == "UNISOLATED_CALLABLE"

    # P1-14: extreme finite complex scalars/tensors never false-overflow when equal
    z_huge = complex(1.3e308, 1.3e308)
    assert bmod._compare_output_trees(z_huge, z_huge, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True
    zt_huge = torch.tensor([z_huge], dtype=torch.complex128)
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(zt_huge), bmod._freeze_to_cpu(zt_huge), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True

    # P1-15: NumPy scalar subclass attr mismatch detected
    class _TaggedF64(np.float64):
        pass
    sf_a = _TaggedF64(1.5)
    sf_a.tag = "base"
    sf_b = _TaggedF64(1.5)
    sf_b.tag = "cand"
    assert bmod._compare_output_trees(bmod._freeze_to_cpu(sf_a), bmod._freeze_to_cpu(sf_b), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False


def test_r22_hardening_all_areas() -> None:
    import ast
    from fractions import Fraction
    import math
    import tracemalloc
    import numpy as np
    import torch
    import torch.nn as nn

    from proofline import bench as bmod
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptmod
    from proofline import reporting as repmod
    from proofline.autodiff_bounds import OpNode
    from proofline.devices import GPU_PRESETS

    # --- Area 3 (megakernel.py) ---
    for tok in ("t", "mt", "mh", "adjoint", "tile", "meshgrid", "cartesian_prod"):
        assert tok in mkmod._LAYOUT_CHANGING_POINTWISE_TOKENS
    p_tile = {
        "n_ctas": 4,
        "out_shape": (4, 16),
        "family": "pointwise",
        "kind": "pointwise",
        "raw_kind": "tile",
        "name_tokens": {"tile"},
        "op": "tile",
    }
    p_relu = {
        "n_ctas": 4,
        "out_shape": (4, 16),
        "family": "pointwise",
        "kind": "pointwise",
        "raw_kind": "relu",
        "name_tokens": {"relu"},
        "op": "relu",
    }
    assert mkmod._edge_streaming_tile_ready_frac_exact(p_tile, p_relu) == Fraction(0)
    assert mkmod._norm_family_matches({"batch", "softmax"}, "batch_softmax") == "softmax"

    n_ln_dim0 = OpNode(
        id=0, name="layer_norm", kind="norm",
        W_fwd=100.0, W_bwd_dx=0.0, W_bwd_dw=0.0,
        Q_fwd=10_000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0,
        attrs={"dim": 0, "out_shape": (5, 16), "bias": False},
    )
    _, wt_dim0 = mkmod._estimate_stage_act_and_weight_bytes_exact(n_ln_dim0, "reduction", Fraction(4), Fraction(4))
    assert wt_dim0 == Fraction(20)

    # --- Area 4 (optimizer.py / reporting.py) ---
    res_bp_raw = optmod._validate_blueprint_completeness(
        {
            "model": "M",
            "device": "h100",
            "status": "ok",
            "kernels": [
                {"kernel_id": "kf", "op_ids": [0], "phase": "fwd", "infeasible": False, "T_fused_us_raw": 10.0, "t_est_us": 10.0},
                {"kernel_id": "kb", "op_ids": [0], "phase": "bwd", "infeasible": False, "T_fused_us_raw": 12.0, "t_est_us": 12.0},
            ],
            "training_step_summary": {
                "T_fwd_us_raw": 10.0,
                "T_bwd_lower_bound_us_raw": 12.0,
                "T_step_us_raw": 12.0,
                "t_step_us": 12.0,
            },
        },
        include_backward=True,
        raw_dag_has_work=True,
        eval_mode=False,
    )
    assert res_bp_raw["completeness_errors"]

    res_raw_disp = optmod._validate_blueprint_completeness(
        {
            "model": "M",
            "device": "h100",
            "status": "ok",
            "kernels": [{"kernel_id": "k0", "op_ids": [0], "infeasible": False, "T_fused_us_raw": 1.0, "t_est_us": 1.0}],
            "training_step_summary": {
                "T_fwd_us_raw": 10.0,
                "t_fwd_us": 20.0,
                "T_step_us_raw": 10.0,
                "t_step_us": 20.0,
            },
        },
        include_backward=True,
        raw_dag_has_work=True,
        eval_mode=False,
    )
    assert res_raw_disp["completeness_errors"]

    scaffold_txt = optmod._emit_triton_autotune_scaffold(
        {
            "problem": {"batch": 1, "M": 16, "N": 16, "K": 16},
            "triton_autotune_configs": [{"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16}],
        },
        GPU_PRESETS["h100"],
        "fp16",
    )
    assert "if bench_out is bench_out_2" in scaffold_txt
    assert "a.copy_" in scaffold_txt and "b.copy_" in scaffold_txt
    assert "ref_alt_fp32" in scaffold_txt

    huge_diff_rep = repmod.diff_reports(
        {"model": "A", "T_stage_fwd_us": 0.5, "W_GFLOP": 1.0},
        {"model": "B", "T_stage_fwd_us": 10**310, "W_GFLOP": 1.0},
    )
    row_lat = next(r for r in huge_diff_rep["metrics"] if r["key"] == "T_stage_fwd_us")
    assert isinstance(row_lat["delta_raw"], dict) and row_lat["delta_raw"]["encoding"] == "exact_fraction"
    assert isinstance(row_lat["delta"], str) and "e+" in row_lat["delta"]

    html_uncert = repmod.render_optimize_html_report(
        {
            "model": "M",
            "device": "h100",
            "plans": [
                {
                    "plan_id": "p_unc",
                    "feasible": True,
                    "certified_feasible": False,
                    "budget_verified": False,
                    "budget_status": "exceeded",
                    "T_fused_us": 10.0,
                    "T_unfused_us": 20.0,
                }
            ],
        }
    )
    assert "[UNCERTIFIED]" in html_uncert

    # --- Area 5 (ptx_perf.py / hw_evidence.py) ---
    src_shadow_assert = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\n"
        "def k_sh_as(p, cond):\n"
        "    assert cond, (tl := None)\n"
        "    tl.load(p)\n"
        "next = lambda g: 0\n"
        "next((tl.store(p, 0) for p in (0,)))\n"
    )
    ind_sh = ptmod.inspect_inductor_kernels(src_shadow_assert)
    assert ind_sh["kernels"][0]["tl_loads"] == 1

    cls_ret = ast.parse("class Box:\n    return\n    global range\n    range = lambda x: []\n").body[0]
    assert ptmod._ast_class_global_killed_names(cls_ret, allow_builtin_range=True, allow_tl_range=False) == set()
    assert ptmod._expr_cannot_raise_simple(ast.parse("x", mode="eval").body) is False
    assert ptmod._expr_cannot_raise_simple(ast.parse("{[]}", mode="eval").body) is False

    src_try_brk = (
        "try:\n"
        "    for _ in (1,):\n"
        "        break\n"
        "finally:\n"
        "    k = async_compile.triton('k_fin', '''\n"
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k_fin(p):\n    tl.load(p)\n"
        "''', device_str='cuda')\n"
    )
    # Also verify non-crashing wide NCU units with 'n/a' placeholder and SASS arch refinement
    ncu_na = hwmod.parse_ncu_csv(
        '"ID","Kernel Name","Duration","Registers Per Thread"\n'
        '"","","us","n/a"\n'
        '"0","my_kern","12.345","32"\n'
    )
    assert len(ncu_na["kernels"]) == 1 and ncu_na["kernels"][0]["duration_us"] == pytest.approx(12.345)
    assert ncu_na["kernels"][0]["registers_per_thread"] == 32

    ncu_bad_er = hwmod._validate_preparsed_ncu(
        {
            "format": "summary",
            "kernels": [
                {
                    "kernel_name": "k0",
                    "duration_us": 0.0,
                    "raw_metrics": {"duration_us": 0.001, "exact_rationals": {"duration_us": "1/1000"}},
                }
            ],
        }
    )
    assert ncu_bad_er[0] is False

    ncu_bad_det = hwmod._validate_preparsed_ncu(
        {"format": "details_long", "kernels": [{"kernel_name": "k0", "id": "   ", "duration_us": 1.0}]}
    )
    assert ncu_bad_det[0] is False

    sass_ref = hwmod.parse_sass_dump("code for sm_90\nFunction : A\n.headerflags @\"EF_CUDA_SM90A\"\n/*0000*/ EXIT ;\n")
    assert sass_ref["detected_arches"] == ["sm_90a"]

    # --- Area 6 (bench.py) ---
    # P0-01: subnormal complex differences not lost by fixed 0.25 scaling
    eps_sub = math.nextafter(0.0, 1.0)
    assert bmod._compare_output_trees(0j, complex(eps_sub, 0.0), rtol=0.0, atol=0.0, require_dtype_match=True)["passed"] is False
    t_sub0 = torch.zeros(1, dtype=torch.complex128)
    t_sub1 = torch.tensor([complex(eps_sub, 0.0)], dtype=torch.complex128)
    assert bmod._compare_output_trees(t_sub0, t_sub1, rtol=0.0, atol=0.0, require_dtype_match=True)["passed"] is False

    # P0-02: orig_grad / grad precision & device collected
    t_grad_bf16 = torch.ones(2, dtype=torch.float32, requires_grad=True)
    if hasattr(t_grad_bf16, "grad_dtype"):
        t_grad_bf16.grad_dtype = None
    t_grad_bf16.grad = torch.ones(2, dtype=torch.bfloat16)
    assert bmod._all_float_leaves_are_fp32(t_grad_bf16) is False
    assert bmod._all_float_leaves_are_fp32(bmod._freeze_to_cpu(t_grad_bf16)) is False
    ft_meta = bmod._freeze_to_cpu(torch.ones(2, dtype=torch.float32))
    ft_meta.orig_grad = bmod._FrozenTensor(torch.ones(2, dtype=torch.float32), "cuda:0", ())
    assert "cuda:0" in bmod._collect_tensor_devices(ft_meta)

    # P0-03: overriding ancestor .train() sees intact descendant .training
    class _CheckTrainMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = nn.Linear(2, 2)
            self.observed_sub_pre: bool | None = None

        def train(self, mode: bool = True) -> Any:
            self.observed_sub_pre = bool(self.sub.training)
            return super().train(mode)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.sub(x)

    m_chk = _CheckTrainMod()
    m_iso, iso_tag = bmod._prepare_isolated_target(m_chk, torch.device("cpu"), torch.float32, eval_mode=True)
    assert iso_tag == "ISOLATED_CLONE" and m_iso.observed_sub_pre is True

    # P0-04: _safe_mean cancellation residual preserved
    assert bmod._safe_mean([1e308, -1e308, 1e-20]) == pytest.approx(1e-20 / 3.0)
    assert bmod._safe_mean([1e308, 1e308]) == 1e308

    # P1-01 & P1-02: large unfold overlapping view cloned via storage without 16 GiB allocation
    unfold_v = torch.zeros(131071, dtype=torch.float32).unfold(0, 65536, 1)
    assert bmod._tensor_will_clone_storage(unfold_v) is True
    tracemalloc.start()
    try:
        unfold_c = bmod._clone_tensor_preserve_storage_layout(unfold_v)
        _, peak_unf = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert unfold_c.shape == (65536, 65536) and peak_unf < 8 * 1024 * 1024
    est_unf = bmod._estimate_strong_history_entry_bytes((unfold_v, unfold_v))
    assert est_unf < 8 * 1024 * 1024

    # P1-03: huge tensor attr aborted under budget
    t_big_ca = torch.zeros(2)
    t_big_ca.audit = [float(i) for i in range(50_000)]
    tr_flag = [False]
    assert bmod._snapshot_tensor_custom_attrs_compact(t_big_ca, max_bytes=16_384, _truncated_out=tr_flag) is None
    assert tr_flag[0] is True

    # P1-04: orthogonal 0-stride NumPy arrays compare cleanly in chunks
    np_r_orth = np.broadcast_to(np.zeros((1, 4096), dtype=np.float32), (4096, 4096))
    np_c_orth = np.broadcast_to(np.zeros((4096, 1), dtype=np.float32), (4096, 4096))
    assert bmod._compare_output_trees(np_r_orth, np_c_orth, rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True

    # P1-05: cyclic ndarray attr witness lookup terminates cleanly
    class _TaggedNd(np.ndarray):
        pass
    t_nd_cyc = np.zeros(2, dtype=np.float32).view(_TaggedNd)
    t_nd_cyc.parent = t_nd_cyc
    assert len(bmod._collect_key_leaf_witnesses(t_nd_cyc)[0]) >= 1

    # P1-06: flexible string scalar subclass handled without TypeError
    class _MyStr(np.str_):
        pass
    ms_a = _MyStr("abc")
    ms_b = _MyStr("abc")
    ms_c = _MyStr("xyz")
    assert bmod._compare_output_trees(bmod._freeze_to_cpu((torch.zeros(1), ms_a)), bmod._freeze_to_cpu((torch.zeros(1), ms_b)), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is True
    assert bmod._compare_output_trees(bmod._freeze_to_cpu((torch.zeros(1), ms_a)), bmod._freeze_to_cpu((torch.zeros(1), ms_c)), rtol=1e-5, atol=1e-5, require_dtype_match=True)["passed"] is False

    # P1-07: empty meta view with large storage_offset allocates 0 elements
    m_emp = torch.empty(0, dtype=torch.float32, device="meta").as_strided((0,), (1,), storage_offset=2**30)
    mat_emp = bmod._materialize_meta_tensor_preserve_layout(m_emp, torch.device("cpu"), torch.float32, torch.Generator(), {})
    assert mat_emp.numel() == 0 and mat_emp.storage_offset() == 2**30

    # P1-08: padded structured ndarray sha256 ignores uninitialized padding bytes
    dt_pad = np.dtype({"names": ["a", "b"], "formats": ["u1", "<f8"], "offsets": [0, 8], "itemsize": 16})
    buf_a = bytearray(32)
    buf_b = bytearray([0xAA] * 32)
    pa = np.ndarray((2,), dtype=dt_pad, buffer=buf_a)
    pb = np.ndarray((2,), dtype=dt_pad, buffer=buf_b)
    pa["a"] = [1, 2]
    pa["b"] = [3.5, 4.5]
    pb["a"] = [1, 2]
    pb["b"] = [3.5, 4.5]
    assert bmod._ndarray_content_sha256(pa, np) == bmod._ndarray_content_sha256(pb, np)

    recs_tb, errs_tb = hwmod._extract_inductor_source_map(src_try_brk)
    assert len(recs_tb) == 1 and not errs_tb
    assert "k" in recs_tb[0]["kernel_names"] and "k_fin" in recs_tb[0]["kernel_names"]

    src_try_else_fin = (
        "try:\n"
        "    raise RuntimeError('x')\n"
        "except RuntimeError:\n"
        "    pass\n"
        "else:\n"
        "    # Source: unreachable_else_comment\n"
        "    x = 1\n"
        "finally:\n"
        "    @triton.jit\n"
        "    def k_after_else(p):\n"
        "        tl.load(p)\n"
    )
    recs_tef, _ = hwmod._extract_inductor_source_map(src_try_else_fin)
    assert len(recs_tef) == 1 and "unreachable_else_comment" not in recs_tef[0]["notes"]


def test_r23_hardening_all_areas() -> None:
    import ast
    from fractions import Fraction
    import math
    from pathlib import Path
    import tempfile
    import numpy as np
    import torch

    from proofline import bench as bmod
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptmod
    from proofline import reporting as repmod
    from proofline.autodiff_bounds import OpNode
    from proofline.devices import GPU_PRESETS

    # --- Area 3 (megakernel.py) ---
    assert {"channel_shuffle", "pixel_shuffle", "pixel_unshuffle"}.issubset(mkmod._LAYOUT_CHANGING_POINTWISE_TOKENS)
    assert {"prod", "logsumexp", "nansum", "nanmean"}.issubset(mkmod._NON_AFFINE_REDUCTION_TOKENS)
    assert mkmod._op_family(OpNode(id=0, name="prod", kind="prod", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1.0, Q_bwd_store=0.0, Q_bwd_remat=0.0)) == "reduction"
    assert mkmod._op_family(OpNode(id=0, name="logsumexp", kind="custom", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1.0, Q_bwd_store=0.0, Q_bwd_remat=0.0)) == "reduction"
    p_cs = {"n_ctas": 4, "out_shape": (4, 16), "family": "pointwise", "kind": "pointwise", "raw_kind": "channel_shuffle", "name_tokens": {"channel_shuffle"}, "op": "channel_shuffle"}
    p_re = {"n_ctas": 4, "out_shape": (4, 16), "family": "pointwise", "kind": "pointwise", "raw_kind": "relu", "name_tokens": {"relu"}, "op": "relu"}
    assert mkmod._edge_streaming_tile_ready_frac_exact(p_cs, p_re) == Fraction(0)
    n_dup = OpNode(id=1, name="matmul", kind="gemm", parents=[0, 0], W_fwd=16.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=64.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (4, 4)})
    _, wt_dup = mkmod._estimate_stage_act_and_weight_bytes_exact(n_dup, "gemm", Fraction(4), Fraction(4))
    assert wt_dup == Fraction(0)
    n_ln0 = OpNode(id=2, name="layer_norm", kind="norm", W_fwd=100.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=10_000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"dim": 0, "out_shape": (5, 8, 16), "bias": False})
    _, wt_ln0 = mkmod._estimate_stage_act_and_weight_bytes_exact(n_ln0, "reduction", Fraction(4), Fraction(4))
    assert wt_ln0 == Fraction(20)

    # --- Area 4 (optimizer.py / reporting.py) ---
    bp_bwd_raw = optmod._validate_blueprint_completeness(
        {
            "model": "M", "device": "h100", "status": "ok",
            "kernels": [{"kernel_id": "kf", "op_ids": [0], "phase": "fwd", "infeasible": False, "T_fused_us_raw": 10.0, "t_est_us": 10.0}],
            "training_step_summary": {"T_fwd_us_raw": 10.0, "t_fwd_us": 10.0, "T_bwd_lower_bound_us_raw": 5.0, "t_bwd_us": 20.0, "T_step_us_raw": 15.0, "t_step_us": 15.0},
        },
        include_backward=True, raw_dag_has_work=True, eval_mode=False,
    )
    assert bp_bwd_raw["completeness_errors"]
    sc_txt = optmod._emit_triton_autotune_scaffold(
        {"problem": {"batch": 1, "M": 16, "N": 16, "K": 16}, "triton_autotune_configs": [{"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16}]},
        GPU_PRESETS["h100"], "fp16",
    )
    assert "view_as" in sc_txt and "untyped_storage().data_ptr()" in sc_txt and "a_alt_snap" in sc_txt and "for _bout in (bench_out, bench_out_2):" in sc_txt
    fmt_inc = optmod.format_optimization_plan({
        "model": "M", "device": "h100", "arch": "sm90", "dtype": "fp16", "depth": 1,
        "bounds_summary_us": {"inconsistent_bounds": True, "inconsistent_plan_ids": ["p1"]},
        "pareto_frontier": ["p1"],
        "counterfactual_plans": [{"plan_id": "p1", "feasible": True, "bounds_consistent": False, "certified_feasible": False, "speedup_vs_baseline_x": 3.5, "est_latency_us": 1.0, "est_hbm_mb": 1.0}],
    })
    assert "[BOUNDS_INCONSISTENT]" in fmt_inc and "3.50x" not in fmt_inc
    html_inc = repmod.render_optimize_html_report({
        "model": "M", "device": "h100",
        "plans": [{"plan_id": "p_bc", "feasible": True, "bounds_consistent": False, "T_fused_us": 1.0, "T_unfused_us": 10.0}],
    })
    assert "bounds_consistent === false" in html_inc or "boundsBad" in html_inc

    # --- Area 5 (ptx_perf.py / hw_evidence.py) ---
    ge = ast.parse("(x for x in a)", mode="eval").body
    assert isinstance(ptmod._comp_reachable_children(ge, shadowed_eager=frozenset({"next"})), list)
    sp_contra = ptmod.parse_ptxas_log(
        "ptxas info : Compiling entry function 'k' for 'sm_80'\n"
        "ptxas info : Used 40 registers, 8 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info : 0 bytes spill stores, 0 bytes spill loads\n"
    )
    assert sp_contra["kernels"][0]["has_register_spill"] is True and sp_contra["any_spill"] is True
    assert sp_contra["kernels"][0]["has_spill_contradiction"] is True and sp_contra["evidence"] == "PARTIAL"
    part_zero = ptmod.parse_ptxas_log(
        "ptxas info : Compiling entry function 'k' for 'sm_80'\n"
        "ptxas info : 0 bytes spill stores, 0 bytes spill loads\n"
    )
    assert part_zero["status"] == "partial" and part_zero["any_spill"] is None
    assert hwmod._validate_preparsed_ptxas(part_zero)[0] is True

    ptx_mix = (
        ".version 8.0\n.target sm_90\n.address_size 64\n"
        ".visible .entry k_test()\n{\n"
        "L0:\n"
        "  div.u32 %r1, %r2, 010;\n"
        "  ld.shared::cta.f32 %f1, [%r3];\n"
        "  wmma.load.a.sync.aligned.m16n16k16.global.row.f16 {%r4,%r5,%r6,%r7}, [%rd1], 16;\n"
        "  cp.async.bulk.wait_group 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f2}, %rd2, %rd3, 1, 1, 1, 0, 1;\n"
        "  bra L0;\n"
        "  ret;\n}\n"
    )
    rep_p = ptmod.audit_ptx_performance(ptx_mix, arch="sm90", ptxas_log="ptxas info : Compiling entry function 'k_test' for 'sm_80'\nptxas info : Used 32 registers, 0 bytes spill stores, 0 bytes spill loads\n")
    k0m = rep_p["kernels"][0]["instruction_mix"]
    assert k0m["shared_load"] == 1 and k0m["global_load"] == 1 and k0m["tensor_core_mma"] == 1
    assert k0m["sync_and_async_wait"] == 1 and k0m["async_copy_data"] == 0
    assert any(f["code"] == "PTX-PERF-ISA-WGMMA-UNSUPPORTED" for f in rep_p["findings"])
    assert any(f["code"] == "PTX-PERF-INT-DIV-IN-LOOP" and "power-of-two" in f["fix"] for f in rep_p["findings"])
    assert len(rep_p["matched_ptxas_kernels"]) == 0 and rep_p["unmatched_ptxas_kernels"][0]["binding"] == "UNMATCHED_ARCH_MISMATCH"

    cls_t = ast.parse("class C:\n    global G\n    try:\n        fn()\n        G = 1\n    except Exception:\n        global H\n        pass\n").body[0]
    d_k, m_k = ptmod._ast_class_global_killed_split(cls_t)
    assert "G" in m_k and "G" not in d_k
    assert "H" in ptmod._collect_class_lexical_globals(cls_t.body)
    assert ptmod._with_body_returns_cleanly(ast.parse("def f():\n    if True:\n        g()\n    return 1\n").body[0].body) is False

    src_try_as = (
        "import triton\nimport triton.language as tl\n"
        "try:\n"
        "    if flag:\n        raise RuntimeError()\n"
        "    assert False, (tl := None)\n"
        "except RuntimeError:\n"
        "    @triton.jit\n    def k_alive(p):\n        tl.load(p)\n"
    )
    assert ptmod.inspect_inductor_kernels(src_try_as)["kernels"][0]["tl_loads"] == 1
    src_note = (
        "if cond:\n    x = 1\n    # Original aten: inside_trailing\n# Original aten: outside_for_k\n"
        "k = async_compile.triton('k_n', '''\nimport triton\n@triton.jit\ndef k_n(p):\n    pass\n''', device_str='cuda')\n"
    )
    rn, _ = hwmod._extract_inductor_source_map(src_note)
    assert rn and not any("inside_trailing" in n for n in rn[0]["notes"]) and any("outside_for_k" in n for n in rn[0]["notes"])

    ncu_dim1 = hwmod.parse_ncu_csv('"ID","Kernel Name","Launch Grid","Block Size"\n"","","1","n/a"\n"0","my_k","128","256"\n')
    assert len(ncu_dim1["kernels"]) == 1
    assert hwmod._validate_preparsed_ncu({"kernels": [{"kernel_name": "k", "smem_ld_requests": 0.04, "raw_metrics": {"exact_rationals": {"smem_ld_requests": "1/1000"}}}]})[0] is False
    xc_sm = hwmod.reconcile_hardware_evidence(
        plan={
            "model": "M", "device": "h100", "status": "ok",
            "kernels": [{"kernel_id": "k", "op_ids": [0], "t_est_us": 10.0, "smem_bank_conflict_free": True, "smem_conflict_free_scope": "kernel_wide"}],
        },
        ncu_csv={
            "status": "ok", "source": "ncu_csv", "evidence": "MEASURED",
            "kernels": [{
                "id": "0", "launch_seq": 0, "kernel_name": "k", "duration_us": 10.0,
                "smem_bank_conflicts_ld": 0.0, "smem_bank_conflicts_st": 0.0,
                "bank_conflicts_coverage": "complete",
                "smem_ld_requests": 0.001,
                "raw_metrics": {"exact_rationals": {"smem_ld_requests": "1/1000"}},
            }],
        },
    )
    bc_checks = [c for c in xc_sm["reconciliation_checks"] if c.get("check") == "smem_bank_conflicts"]
    assert bc_checks and bc_checks[0]["status"] == "OBSERVATION_ONLY" and "dynamic_smem_activity_proven=False" in bc_checks[0]["observed"]

    with tempfile.TemporaryDirectory() as td:
        p_ptx = Path(td) / "k_sm80.ptx"
        p_ptx.write_text(".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k_sm80() { ret; }\n", encoding="utf-8")
        sc_p = hwmod.inspect_inductor_cache(td, device="h100")
        assert sc_p["kernels"][0]["ptx_audit"]["target_arch"] == "sm_80"

    # --- Area 6 (bench.py) ---
    r_cmp_sc = complex(1e200, 0.0)
    c_cmp_sc = complex(1e200, math.nextafter(0.0, 1.0))
    assert bmod._compare_output_trees(r_cmp_sc, c_cmp_sc, rtol=0.0, atol=0.0, require_dtype_match=True)["passed"] is False
    arr_u = np.arange(8, dtype=np.float32)
    tu = torch.from_numpy(arr_u[2:6])
    ru = (arr_u[:4], tu)
    cu = (arr_u[:4].copy(), tu.clone())
    assert bmod._compare_output_trees(ru, cu, rtol=1e-5, atol=1e-5, require_dtype_match=True)["output_storage_alias_consistent"] is False
    z_in = np.array([(np.longdouble(1.0),)], dtype=[("x", np.longdouble)])
    def _fn_pos0(a: np.ndarray) -> torch.Tensor:
        a[0]["x"] = np.longdouble(0.0)
        return torch.zeros(1)
    def _fn_neg0(a: np.ndarray) -> torch.Tensor:
        a[0]["x"] = np.longdouble(-0.0)
        return torch.zeros(1)
    z_res = bmod.benchmark_pair(_fn_pos0, _fn_neg0, z_in, backend="cpu", dtype="fp32", warmup=0, iters=1, rtol=0.0, atol=0.0)
    assert z_res["parity"]["input_side_effect_parity"]["passed"] is False
    mid_lo = 1.0
    mid_hi = math.nextafter(1.0, 2.0)
    assert bmod._median_exact_frac([mid_lo, mid_hi]) == (Fraction.from_float(mid_lo) + Fraction.from_float(mid_hi)) / 2


def test_r24_hardening_all_areas() -> None:
    import ast
    from fractions import Fraction
    import numpy as np
    import torch

    from proofline import bench as bmod
    from proofline import megakernel as mkmod
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptmod
    from proofline import reporting as repmod
    from proofline.autodiff_bounds import OpNode
    from proofline.devices import GPU_PRESETS

    # Area 3: output dtype bytes & embedding weight traffic
    n_eq = OpNode(id=0, name="eq", kind="pointwise", W_fwd=100.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (100,)})
    act_eq, _ = mkmod._estimate_stage_act_and_weight_bytes_exact(n_eq, "pointwise", Fraction(2), Fraction(2))
    assert act_eq == Fraction(100)
    n_argm = OpNode(id=1, name="argmax", kind="reduction", W_fwd=100.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=2000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (100,)})
    act_argm, _ = mkmod._estimate_stage_act_and_weight_bytes_exact(n_argm, "reduction", Fraction(2), Fraction(2))
    assert act_argm == Fraction(800)
    n_emb = OpNode(id=2, name="embedding", kind="embedding", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=5000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (10, 16), "param_bytes": 1024})
    _, wt_emb = mkmod._estimate_stage_act_and_weight_bytes_exact(n_emb, "pointwise", Fraction(2), Fraction(2))
    assert wt_emb == Fraction(1024)

    # Area 4: fail-closed missing certified_feasible, XSS escape, scaffold alt_out storage check, ambiguous NCU reg overlay
    fmt_miss = optmod.format_optimization_plan({
        "model": "M", "device": "h100", "arch": "sm90", "dtype": "fp16", "depth": 1,
        "pareto_frontier": ["p_miss"],
        "counterfactual_plans": [{"plan_id": "p_miss", "feasible": True, "speedup_vs_baseline_x": 4.2, "est_latency_us": 1.0, "est_hbm_mb": 1.0}],
    })
    assert "[UNCERTIFIED]" in fmt_miss and "4.20x" not in fmt_miss
    html_xss = repmod.render_optimize_html_report({
        "model": "M", "device": "h100",
        "kernel_schedules": [{"target": "k", "problem": {"M": "<img src=x>", "K": 16, "N": 16}, "best_schedule": {"BLOCK_M": "<script>alert(1)</script>"}}],
        "plans": [{"plan_id": "p_miss", "feasible": True, "T_fused_us": 1.0, "T_unfused_us": 10.0}],
    })
    assert "<script>alert(1)</script>" not in html_xss and "<img src=x>" not in html_xss
    assert "pl.certified_feasible !== true" in html_xss
    sc_txt = optmod._emit_triton_autotune_scaffold(
        {"problem": {"batch": 1, "M": 16, "N": 16, "K": 16}, "triton_autotune_configs": [{"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16}]},
        GPU_PRESETS["h100"], "fp16",
    )
    assert "_in_storage_ptrs" in sc_txt and "_prior_ptrs" in sc_txt

    # Area 5: device override in ptxas arch binding, BoolOp static truth, dict.fromkeys eager generator
    ptx_90a = ".version 8.0\n.target sm_90a\n.address_size 64\n.visible .entry k90() { ret; }\n"
    rep_b200 = ptmod.audit_ptx_performance(
        ptx_90a, device=GPU_PRESETS["b200"],
        ptxas_log="ptxas info : Compiling entry function 'k90' for 'sm_90a'\nptxas info : Used 32 registers, 0 bytes spill stores, 0 bytes spill loads\n",
    )
    assert len(rep_b200["matched_ptxas_kernels"]) == 0
    assert rep_b200["unmatched_ptxas_kernels"][0]["binding"] == "UNMATCHED_ARCH_MISMATCH"
    assert ptmod._ast_static_truth(ast.parse("unknown_fn() and False", mode="eval").body) is False
    assert ptmod._ast_static_truth(ast.parse("unknown_fn() or True", mode="eval").body) is True
    src_dk = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k_dk(p):\n    tl.load(p)\n"
        "dict.fromkeys((k_dk := 0) for _ in range(1))\n"
    )
    assert len(ptmod.inspect_inductor_kernels(src_dk)["kernels"]) == 0

    # Area 6: structured ndarray zero-signbit, scalar subclass zero-signbit, bytearray subclass fingerprint
    class _SubFloat(float):
        pass

    class _SubBA(bytearray):
        pass

    sf_in = ([1.0],)
    def _sf_pos(x):
        x[0] = _SubFloat(0.0)
        return torch.zeros(1)
    def _sf_neg(x):
        x[0] = _SubFloat(-0.0)
        return torch.zeros(1)
    r_sf = bmod.benchmark_pair(_sf_pos, _sf_neg, sf_in, backend="cpu", dtype="fp32", warmup=0, iters=1, rtol=0.0, atol=0.0)
    assert r_sf["parity"]["input_side_effect_parity"]["passed"] is False

    class _BAMod(torch.nn.Module):
        def __init__(self, payload: bytes) -> None:
            super().__init__()
            self.buf = _SubBA(payload)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.buf[0])

    x0 = torch.zeros(2)
    id_a = bmod.build_workload_identity(_BAMod(b"a"), x0, dtype="fp32", eval_mode=True)
    id_b = bmod.build_workload_identity(_BAMod(b"b"), x0, dtype="fp32", eval_mode=True)
    assert id_a != id_b


def test_r25_hardening_all_areas() -> None:
    from fractions import Fraction
    import pytest
    import torch

    from proofline import bench as bmod
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import optimizer as optmod
    from proofline import ptx_perf as ptmod
    from proofline import reporting as repmod
    from proofline.autodiff_bounds import OpNode
    from proofline.devices import GPU_PRESETS

    # Area 3: float8_*fnuz & embedding with mixed name tokens
    n_fp8uz = OpNode(id=0, name="cast", kind="pointwise", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (64,), "out_dtype": "torch.float8_e4m3fnuz"})
    a_fp8uz, _ = mkmod._estimate_stage_act_and_weight_bytes_exact(n_fp8uz, "pointwise", Fraction(2), Fraction(2))
    assert a_fp8uz == Fraction(64)
    n_sm_emb = OpNode(id=1, name="softmax_embedding", kind="embedding", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=5000.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (16, 32), "param_bytes": 1024})
    _, wt_sm_emb = mkmod._estimate_stage_act_and_weight_bytes_exact(n_sm_emb, "reduction", Fraction(2), Fraction(2))
    assert wt_sm_emb == Fraction(1024)

    # Area 4: arbitrary-precision diff HTML & finally precision/tf32 restore order
    d_big = repmod.diff_reports({"W_GFLOP": 10**400}, {"W_GFLOP": 10**400 + 1})
    h_big = repmod.render_html_report(d_big)
    assert isinstance(h_big, str) and len(h_big) > 50
    sc_txt = optmod._emit_triton_autotune_scaffold(
        {"problem": {"batch": 1, "M": 16, "N": 16, "K": 16}, "triton_autotune_configs": [{"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16}]},
        GPU_PRESETS["h100"], "fp16",
    )
    assert sc_txt.index("torch.set_float32_matmul_precision(orig_prec)") < sc_txt.rindex("torch.backends.cuda.matmul.allow_tf32 = orig_tf32")

    # Area 5: NCU aggregate validation, ptxas smem/stack contradiction, keyword eager generator, PTX parse_error status
    ok_agg, err_agg = hwmod._validate_preparsed_ncu({
        "status": "ok", "evidence": "MEASURED",
        "kernels": [{"id": "0", "launch_seq": 0, "kernel_name": "k", "duration_us": 1.0}],
        "aggregate": {"all_discovered_kernels_parsed": True, "duration_coverage_complete": True, "total_duration_us": 999.0},
    })
    assert ok_agg is False and err_agg and "total_duration_us" in err_agg
    ptxas_sm = ptmod.parse_ptxas_log(
        "ptxas info : Compiling entry function 'k' for 'sm_80'\n"
        "ptxas info : Used 32 registers, 64 bytes smem, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info : 128 bytes smem\n"
    )
    assert ptxas_sm["evidence"] == "PARTIAL" and ptxas_sm["kernels"][0]["has_smem_contradiction"] is True
    src_kwg = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k_kwg(p):\n    tl.load(p)\n"
        "dict.fromkeys(iterable=((k_kwg := 0) for _ in [1]))\n"
    )
    assert len(ptmod.inspect_inductor_kernels(src_kwg)["kernels"]) == 0
    bad_ptx = ptmod.audit_ptx_performance("not valid ptx {{{")
    assert bad_ptx["status"] == "parse_error" and bad_ptx["evidence"]["instruction_counts_and_local_ops"] == "UNPARSED"

    # Area 6: spoofed __module__ on class/helper/extra_repr, sparse tensor rejection
    shared_l: list[int] = []

    class _SpoofMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))
        def forward(self, x: torch.Tensor, cache: list[int] = shared_l) -> torch.Tensor:
            cache.append(1)
            return x * self.w
        def extra_repr(self) -> str:
            self.w.data.add_(10.0)
            return "spoof"

    _SpoofMod.__module__ = "numpy"
    _SpoofMod.extra_repr.__module__ = "torch.nn.modules.linear"
    m_sp = _SpoofMod()
    bmod.build_workload_identity(m_sp, torch.ones(1), dtype="fp32", eval_mode=True)
    assert float(m_sp.w.item()) == 1.0
    assert bmod._class_has_unisolated_state(_SpoofMod, is_root_module=True) is True
    with pytest.raises(ValueError, match="non-strided"):
        bmod.build_workload_identity(torch.nn.Identity(), torch.zeros(2, 2).to_sparse(), dtype="fp32", eval_mode=True)


def test_r26_hardening_all_areas() -> None:
    from fractions import Fraction
    from proofline import hw_evidence as hwmod
    from proofline import megakernel as mkmod
    from proofline import ptx_perf as ptmod
    from proofline.autodiff_bounds import OpNode
    from proofline.devices import GPU_PRESETS

    # Area 3: out_dtype="int"/"uint" & overflowing blueprint est_smem_kb fails closed
    n_i = OpNode(id=0, name="cast", kind="pointwise", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=8192.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (1024,), "out_dtype": "int"})
    a_i, _ = mkmod._estimate_stage_act_and_weight_bytes_exact(n_i, "pointwise", Fraction(2), Fraction(2))
    assert a_i == Fraction(4096)
    n_u = OpNode(id=1, name="cast", kind="pointwise", W_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=8192.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (1024,), "out_dtype": "uint"})
    a_u, _ = mkmod._estimate_stage_act_and_weight_bytes_exact(n_u, "pointwise", Fraction(2), Fraction(2))
    assert a_u == Fraction(1024)
    from proofline.autodiff_bounds import ComputeDAG
    dag_sm = ComputeDAG(
        name="OverflowSmem",
        nodes=[
            OpNode(id=0, name="relu0", kind="pointwise", W_fwd=100.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1024.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, attrs={"out_shape": (256,)}),
            OpNode(id=1, name="relu1", kind="pointwise", W_fwd=100.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=1024.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(0,), attrs={"out_shape": (256,)}),
        ],
        dtype="bf16",
    )
    mk_ov = mkmod.analyze_inter_kernel_boundaries(
        dag_sm, "h100", dtype="bf16",
        blueprint={"status": "ok", "kernels": [{"kernel_id": "k0", "op_ids": [0, 1], "est_smem_kb": 10**400, "est_regs_per_thread": 32}]},
    )
    assert mk_ov["resource_wall"]["smem_feasible"] is False and mk_ov["megakernel_feasible"] is False

    # Area 5: NCU aggregate/counts cross-check, empty ptxas zero-spill rejection, cache telemetry requirement, smem contradiction withholding occupancy
    assert hwmod._validate_preparsed_ncu({
        "status": "ok", "evidence": "MEASURED", "n_kernels": 999,
        "kernels": [{"id": "0", "launch_seq": 0, "kernel_name": "k", "duration_us": 10.0, "registers_per_thread": 32}],
    })[0] is False
    assert hwmod._validate_preparsed_ncu({
        "status": "ok", "evidence": "MEASURED",
        "kernels": [{"id": "0", "launch_seq": 0, "kernel_name": "k", "duration_us": 10.0, "registers_per_thread": 32}],
        "aggregate": {"max_registers_per_thread": 255},
    })[0] is False
    assert hwmod._validate_preparsed_ptxas({"status": "ok", "evidence": "COMPILED", "n_kernels": 0, "any_spill": False, "kernels": []})[0] is False
    assert hwmod._validate_preparsed_cache({"status": "ok", "evidence": "COMPILED", "any_compiled_spill": False, "kernels": [{"kernel_name": "k", "triton_n_spills": 0}]})[0] is False
    sm_occ = ptmod.parse_ptxas_log(
        "ptxas info : Compiling entry function 'k' for 'sm_90'\n"
        "ptxas info : Used 32 registers, 0 bytes smem, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info : 1024 bytes smem\n",
        threads_per_cta=128, dynamic_smem_bytes=0, device=GPU_PRESETS["h100"],
    )
    assert sm_occ["kernels"][0]["occupancy_evidence"] == "UNAVAILABLE" and sm_occ["kernels"][0]["evidence"] == "PARTIAL"

    # R27: NaN/-1 est_smem_kb fail-closed & exact pooled gmem_load_sectors_per_req overflow -> None
    for bad_sm in (float("nan"), float("-inf"), -1.0):
        mk_bad = mkmod.analyze_inter_kernel_boundaries(
            dag_sm, "h100", dtype="bf16",
            blueprint={"status": "ok", "kernels": [{"kernel_id": "k0", "op_ids": [0, 1], "est_smem_kb": bad_sm, "est_regs_per_thread": 32}]},
        )
        assert mk_bad["resource_wall"]["smem_feasible"] is False and mk_bad["megakernel_feasible"] is False
    ncu_ov = hwmod.parse_ncu_csv(
        '"ID","Kernel Name","gpu__time_duration.sum","l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"\n'
        '"0","ka","10","1","1e-300"\n'
        '"1","kb","10","1e300","1e-300"\n'
    )
    assert ncu_ov["aggregate"]["pooled_gmem_load_sectors_per_req"] is None




















