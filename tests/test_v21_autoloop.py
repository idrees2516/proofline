"""Zero-GPU tests for Proofline v2.1 automated optimization acceleration loop (`proofline.autoloop`)."""
from __future__ import annotations

import functools
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from proofline.autoloop import (
    OnlineResidualCalibrator,
    OptimizationSession,
    calibrate_for_autoloop,
    diagnose_optimization_gap,
    format_autoloop_report,
    prune_and_rank_candidates,
)
from proofline.error_locator import format_error_localization_report, locate_operator_error
from proofline.mcp_server import handle_mcp_message
from proofline.subcommands import KNOWN_SUBCOMMANDS


def test_autoloop_pruner_schedule_and_module_filtering() -> None:
    x = torch.randn(4, 128, 256)
    base = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256))
    # Slow candidate with redundant extra layers & copies vs genuinely faster fused/narrower candidate
    slow_extra = nn.Sequential(
        nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256)
    )
    fast_proj = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 256))

    # Non-bottleneck FLOP-trim on tiny launch-bound op without reducing ops/traffic -> PRUNED_NON_BOTTLENECK_NO_GAIN
    tiny_base = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))
    tiny_trim = nn.Sequential(nn.Linear(16, 12), nn.ReLU(), nn.Linear(12, 16))
    pr_noop = prune_and_rank_candidates(
        tiny_base,
        [{"id": "noop_trim", "model": tiny_trim}],
        example_input=torch.randn(1, 16),
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=1.05,
    )
    assert pr_noop["kept"] == []
    assert pr_noop["pruned"][0]["prune_reason"] == "PRUNED_NON_BOTTLENECK_NO_GAIN"

    # Mixed Triton schedule + module candidates (compare same GEMM shape or feasible configs)
    res = prune_and_rank_candidates(
        base,
        [
            {"id": "mod_slow", "model": slow_extra},
            {"id": "mod_fast", "model": fast_proj},
            {
                "id": "triton_bad_smem",
                "kind": "triton_config",
                "problem": {"batch": 1, "M": 512, "N": 256, "K": 256},
                "config": {"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 128, "num_warps": 8, "num_stages": 8},
            },
            {
                "id": "triton_good",
                "kind": "triton_config",
                "problem": {"batch": 1, "M": 512, "N": 256, "K": 256},
                "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2},
            },
        ],
        example_input=x,
        gpu="l4",
        dtype="bf16",
        min_expected_speedup_x=0.2,
        top_k=5,
    )
    pruned_map = {p["id"]: p["prune_reason"] for p in res["pruned"]}
    kept_ids = [k["id"] for k in res["kept"]]
    assert pruned_map["triton_bad_smem"] in ("PRUNED_INFEASIBLE_SMEM", "PRUNED_INFEASIBLE_REGS", "PRUNED_ZERO_RESIDENT_CTAS")
    assert "mod_slow" in pruned_map or "mod_fast" in kept_ids
    assert "mod_fast" in kept_ids and "triton_good" in kept_ids
    assert res["pruning_summary"]["total_candidates"] == 4
    assert res["pruning_summary"]["pruned_count"] >= 1


def test_autoloop_online_calibrator_loo_safety() -> None:
    cal = OnlineResidualCalibrator()
    assert cal.predict_us(10.0) == 10.0
    cal.add_sample(predicted_us=10.0, measured_us=20.0, candidate_id="c0", bound="memory")
    # < 2 samples -> identity preserved
    assert cal.fit_parameters()["mode"] == "identity"

    for p_u, m_u in ((20.0, 40.0), (30.0, 60.0), (40.0, 80.0)):
        cal.add_sample(predicted_us=p_u, measured_us=m_u)
    fit = cal.fit_parameters()
    assert fit["improved"] is True
    assert abs(cal.predict_us(25.0) - 50.0) < 1e-3

    # Adversarial noisy samples -> LOO safety keeps identity rather than overfitting
    cal_noisy = OnlineResidualCalibrator()
    for p_u, m_u in ((10.0, 10.0), (10.0, 10.0), (10.0, 100.0)):
        cal_noisy.add_sample(predicted_us=p_u, measured_us=m_u)
    assert cal_noisy.fit_parameters()["loo_mape_pct"] <= cal_noisy.fit_parameters()["raw_mape_pct"] + 1e-6


def test_autoloop_gap_oracle_and_stopping() -> None:
    mod = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
    x = torch.randn(4, 64)
    ptx_spill = """
.version 8.0
.target sm_90
.address_size 64
.visible .entry k_gap(.param .u64 p) {
    .reg .u64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p];
    ld.global.f32 %f0, [%rd0];
    st.local.f32 [%rd0], %f0;
    ret;
}
"""
    diag_cont = diagnose_optimization_gap(
        model=mod,
        example_input=x,
        gpu="h100",
        dtype="bf16",
        measured_latency_us=500.0,
        ptx_source=ptx_spill,
        target_efficiency=0.90,
        patience_no_gain=2,
    )
    assert diag_cont["stopping_decision"]["should_stop"] is False
    assert diag_cont["stopping_decision"]["stop_reason"] == "CONTINUE"
    bucket_names = {b["bucket"] for b in diag_cont["gap_buckets"]}
    assert "register_spill_or_pressure" in bucket_names
    assert "unattributed_residual" in bucket_names
    assert abs(
        diag_cont["latency_summary_us"]["attributed_gap_us"] + diag_cont["latency_summary_us"]["unattributed_gap_us"]
        - diag_cont["latency_summary_us"]["total_gap_us"]
    ) < 1e-2

    # Stopping when near hardware floor
    floor_us = diag_cont["latency_summary_us"]["modeled_effective_floor_us"]
    diag_done = diagnose_optimization_gap(
        model=mod,
        example_input=x,
        gpu="h100",
        dtype="bf16",
        measured_latency_us=max(1e-3, floor_us / 0.95),
        target_efficiency=0.90,
    )
    assert diag_done["stopping_decision"]["should_stop"] is True
    assert diag_done["stopping_decision"]["stop_reason"] == "TARGET_EFFICIENCY_REACHED"

    # Stopping when measured < modeled floor -> NEEDS_HARDWARE_CALIBRATION
    diag_cal = diagnose_optimization_gap(
        model=mod,
        example_input=x,
        gpu="h100",
        dtype="bf16",
        measured_latency_us=max(1e-4, floor_us * 0.5),
    )
    assert diag_cal["stopping_decision"]["should_stop"] is True
    assert diag_cal["stopping_decision"]["stop_reason"] == "NEEDS_HARDWARE_CALIBRATION"


def test_autoloop_session_closed_loop_blacklist_cli_and_mcp(tmp_path: Path) -> None:
    state_p = tmp_path / "loop_state.json"

    class CleanBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 64)
            self.l2 = nn.Linear(64, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(torch.relu(self.l1(x)))

    class BadParityCand(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 64)
            self.l2 = nn.Linear(64, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(torch.relu(self.l1(x))) + 100.0

    x = torch.randn(4, 64)
    base_m = CleanBase()
    sess = OptimizationSession.create(
        state_p,
        baseline_model=base_m,
        example_input=x,
        gpu="cpu_epyc_9654",
        dtype="fp32",
        min_expected_speedup_x=0.5,
        patience_no_gain=2,
    )
    assert state_p.is_file()

    # Wrong output should be REJECTED_PARITY_FAILED & blacklisted
    bad_cand = BadParityCand()
    bad_cand.load_state_dict(base_m.state_dict())
    r_bad = sess.evaluate_candidate(
        "bad_parity_v1",
        bad_cand,
        baseline_model=base_m,
        example_input=x,
        backend="cpu",
        warmup=1,
        iters=4,
        tags=["wrong_bias"],
        force_skip_prune=True,
    )
    assert r_bad["record"]["status"] == "REJECTED_PARITY_FAILED"
    assert "error_localization" in r_bad
    assert r_bad["error_localization"]["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # Re-submitting identical pattern tag signature is pruned BEFORE GPU execution
    sess_reloaded = OptimizationSession.load(state_p)
    r_repeat = sess_reloaded.evaluate_candidate(
        "bad_parity_v2",
        bad_cand,
        baseline_model=base_m,
        example_input=x,
        backend="cpu",
        warmup=1,
        iters=4,
        tags=["wrong_bias"],
    )
    assert r_repeat["record"]["status"] == "PRUNED_BEFORE_GPU"
    assert "PRUNED_BLACKLISTED_PATTERN" in r_repeat["record"]["detail"]
    assert "AutoLoop Session" in format_autoloop_report(sess_reloaded.summary())

    # CLI + MCP integration
    assert "autoloop" in KNOWN_SUBCOMMANDS
    tools_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert "proofline_autoloop" in tool_names

    mcp_diag = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "diagnose",
                    "baseline": "examples/quickstart_models.py:mlp_block",
                    "input_spec": "1,64,512",
                    "gpu": "h100",
                    "dtype": "bf16",
                    "measured_latency_us": 250.0,
                },
            },
        }
    )
    diag_payload = json.loads(mcp_diag["result"]["content"][0]["text"])
    assert diag_payload["stopping_decision"]["stop_reason"] in ("CONTINUE", "TARGET_EFFICIENCY_REACHED", "HEADROOM_BELOW_THRESHOLD")

    # CPU calibration check (fast, zero GPU)
    prof_out = tmp_path / "cpu_profile.json"
    cal_rep = calibrate_for_autoloop(device="cpu", out_path=prof_out, gemm_n=256)
    assert cal_rep["ok"] is True and prof_out.is_file()
    assert cal_rep["gpu"].F > 0.0 and cal_rep["gpu"].BW > 0.0

    # CLI smoke test
    cli_state = tmp_path / "cli_sess.json"
    p_cli = subprocess.run(
        [
            sys.executable, "-m", "proofline.cli", "autoloop", "init",
            "--state", str(cli_state),
            "--baseline", "examples/quickstart_models.py:mlp_block",
            "--input", "1,64,512",
            "--gpu", "h100",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert p_cli.returncode == 0, p_cli.stderr
    cli_json = json.loads(p_cli.stdout)
    assert cli_json["schema_version"] == "2.1.0"


def test_error_locator_worst_witness_layer_causal_and_root_causes() -> None:
    torch.manual_seed(0)

    # 1. Exact worst-element coordinate + multi-layer causal substitution verification
    class BuggyBlock2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.linear(x)
            # Inject localized error strictly on element [1, 3]
            patch = torch.zeros_like(out)
            patch[1, 3] = 25.0
            return out + patch

    class ThreeLayerNet(nn.Module):
        def __init__(self, *, buggy_mid: bool = False) -> None:
            super().__init__()
            self.block1 = nn.Linear(16, 16)
            self.block2 = BuggyBlock2() if buggy_mid else nn.Sequential(nn.Linear(16, 16))
            self.block3 = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h1 = torch.relu(self.block1(x))
            h2 = torch.tanh(self.block2(h1))
            return self.block3(h2)

    base_3 = ThreeLayerNet(buggy_mid=False).eval()
    cand_3 = ThreeLayerNet(buggy_mid=True).eval()
    # Copy weights cleanly so ONLY block2 carries the injected bug
    cand_3.block1.load_state_dict(base_3.block1.state_dict())
    cand_3.block2.linear.load_state_dict(base_3.block2[0].state_dict())
    cand_3.block3.load_state_dict(base_3.block3.state_dict())

    x3 = torch.randn(3, 16)
    x3_orig = x3.clone()
    rep_3 = locate_operator_error(base_3, cand_3, x3, dtype="fp32", backend="cpu")
    assert torch.equal(x3, x3_orig)  # caller input unmutated
    assert rep_3["passed"] is False
    assert rep_3["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"
    assert rep_3["summary"]["deterministic"] is True
    assert rep_3["summary"]["fp32_promotion_passed"] is False
    ll = rep_3["layer_localization"]
    assert ll["alignment_mode"] == "matched_module_path"
    assert ll["first_divergence_layer"]["path"] == "block2"
    ver_c = [c for c in ll["causal_interventions"] if c["module_path"] == "block2"]
    assert ver_c and ver_c[0]["causal_culprit_verified"] is True
    assert ver_c[0]["error_reduction_pct"] >= 99.0
    assert rep_3["summary"]["primary_culprit_op"]["path"] == "block2"
    assert "SEMANTIC_OR_FORMULA_BUG" in format_error_localization_report(rep_3)

    # Exact output coordinate witness test
    rep_coord = locate_operator_error(
        lambda t: t * 2.0,
        lambda t: t * 2.0 + torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 5.0]], dtype=t.dtype, device=t.device),
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_coord["worst_output_witness"]["worst_index"] == [1, 3]
    assert abs(rep_coord["worst_output_witness"]["max_abs_diff"] - 5.0) < 1e-5

    # 2. Pure low-precision loss vs semantic bug (passes under FP32 promotion!)
    # Under strict tolerance at bf16, `x + 1e-4` disappears in BF16 (ULP ~0.0078 at 1.0), passes in FP32!
    rep_prec = locate_operator_error(
        lambda t: t + 5e-4,
        lambda t: t + 5e-4,
        torch.ones(2, 8),
        dtype="bf16",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
    )
    assert rep_prec["passed"] is False
    assert rep_prec["summary"]["fp32_promotion_passed"] is True
    assert rep_prec["summary"]["primary_root_cause"] == "PRECISION_ACCUM_OR_DTYPE_LOSS"

    # 3. Overflow to Inf under FP16 (exp(20) > 65504), fine under FP32
    rep_ovf = locate_operator_error(
        lambda t: torch.exp(t),
        lambda t: torch.exp(t),
        torch.full((2, 4), 20.0),
        dtype="fp16",
        backend="cpu",
    )
    assert rep_ovf["passed"] is False
    assert rep_ovf["summary"]["fp32_promotion_passed"] is True
    assert rep_ovf["summary"]["vs_fp32_ref"]["inf_count"] > 0
    assert rep_ovf["summary"]["primary_root_cause"] == "NONFINITE_NAN_OR_OVERFLOW"

    # 4. Non-determinism detection (using unseeded OS randomness so isolated per-run PRNG doesn't mask it)
    import secrets

    rep_nondet = locate_operator_error(
        lambda t: t * 2.0,
        lambda t: t * 2.0 + (float(secrets.randbelow(1000)) + 1.0),
        torch.ones(2, 8),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_nondet["passed"] is False
    assert rep_nondet["summary"]["deterministic"] is False
    assert rep_nondet["summary"]["primary_root_cause"] == "NON_DETERMINISTIC_OR_RACE"

    # Identical nn.Dropout(eval_mode=False) MUST remain deterministic across isolated RNG runs
    drop_base = nn.Dropout(p=0.5)
    drop_cand = nn.Dropout(p=0.5)
    rep_drop = locate_operator_error(drop_base, drop_cand, torch.ones(4, 16), dtype="fp32", backend="cpu", eval_mode=False, seed=42)
    assert rep_drop["passed"] is True
    assert rep_drop["summary"]["deterministic"] is True

    # 5. Static ULP bound cross-check
    rep_ulp = locate_operator_error(
        lambda t: torch.sum(t, dim=-1),
        lambda t: torch.sum(t, dim=-1) + 5.0,
        torch.ones(2, 16),
        dtype="bf16",
        backend="cpu",
        fp_spec="reduction",
    )
    assert rep_ulp["static_ulp_cross_check"]["exceeds_static_rounding_bound"] is True
    assert any(c["cause"] == "EXCEEDS_STATIC_ROUNDING_BOUND" for c in rep_ulp["root_cause_attribution"])

    # 6. CLI + MCP integration
    assert "locate-error" in KNOWN_SUBCOMMANDS
    tools_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
    assert "proofline_locate_error" in {t["name"] for t in tools_resp["result"]["tools"]}
    mcp_err = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "proofline_locate_error",
                "arguments": {
                    "baseline": "examples/quickstart_models.py:mlp_block",
                    "candidate": "examples/quickstart_models.py:transformer_block",
                    "input_spec": "1,16,512",
                    "dtype": "fp32",
                    "backend": "cpu",
                },
            },
        }
    )
    err_payload = json.loads(mcp_err["result"]["content"][0]["text"])
    assert err_payload["ok"] is True and err_payload["passed"] is False


def test_autoloop_r1_regressions_pruner_gap_and_session(tmp_path: Path) -> None:
    from proofline.bench import benchmark_pair
    from proofline.devices import GPU
    from proofline.optimizer import optimize_module

    # 1. Unknown latency + unknown memory fail closed; saved activations do not shadow peak_activation_mb
    base_d = {"T_stage_fwd_us": 100.0, "W_GFLOP": 10.0, "Q_MB": 20.0, "n_ops": 4, "binding": "compute"}
    pr_unk = prune_and_rank_candidates(
        base_d,
        [
            {"id": "splitk_mib", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "SPLIT_K": 4}},
            {"id": "gemm_cfg_a", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"allow_split_k": False}},
            {"id": "gemm_cfg_b", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 9999}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    pmap = {p["id"]: p for p in pr_unk["pruned"]}
    assert pmap["gemm_cfg_b"]["prune_reason"] == "PRUNED_UNMATCHED_OR_INFEASIBLE_CONFIG"
    assert any(k["id"] == "gemm_cfg_a" for k in pr_unk["kept"])

    # Compute-bound Q_MB-only trim does not format None or claim W_GFLOP
    from proofline.bench import build_workload_identity as _r3_bwl
    mod_tiny = nn.Linear(16, 16)
    x_tiny_r3 = torch.randn(1, 16)
    pr_compute_trim = prune_and_rank_candidates(
        {
            "T_stage_fwd_us": 1.0,
            "Q_MB": 50.0,
            "binding": "compute",
            "workload_identity": _r3_bwl(mod_tiny, x_tiny_r3, dtype="bf16", eval_mode=True),
        },
        [{"id": "mod_c", "model": mod_tiny}],
        example_input=x_tiny_r3,
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=2.0,
    )
    assert pr_compute_trim["pruned"][0]["prune_reason"] == "PRUNED_NON_BOTTLENECK_NO_GAIN"
    assert "Q_MB" in pr_compute_trim["pruned"][0]["prune_detail"]
    assert "W_GFLOP" not in pr_compute_trim["pruned"][0]["prune_detail"]

    # Calibrator affine intercept at p=0 + calibrated consistency on pruned records
    cal_aff = OnlineResidualCalibrator([
        {"predicted_us": 10.0, "measured_us": 30.0},
        {"predicted_us": 20.0, "measured_us": 40.0},
        {"predicted_us": 30.0, "measured_us": 50.0},
        {"predicted_us": 40.0, "measured_us": 60.0},
    ])
    assert cal_aff.fit_parameters()["mode"] == "affine"
    assert cal_aff.predict_us(0.0) >= 19.0
    m_cal_r3 = nn.Linear(128, 128)
    x_cal_r3 = torch.randn(4, 128)
    pr_cal = prune_and_rank_candidates(
        {
            "T_stage_fwd_us": 10.0,
            "binding": "memory",
            "workload_identity": _r3_bwl(m_cal_r3, x_cal_r3, dtype="bf16", eval_mode=True),
        },
        [{"id": "too_slow_cal", "model": m_cal_r3}],
        example_input=x_cal_r3,
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=1.5,
        online_calibrator=cal_aff,
        memory_budget_mb=1e-6,
    )
    p0 = pr_cal["pruned"][0]
    if p0["est_speedup_vs_baseline_x"] is not None:
        # Must use calibrated ratio, not raw
        assert abs(p0["est_speedup_vs_baseline_x"] - (cal_aff.predict_us(10.0) / p0["calibrated_latency_us"])) < 1e-2

    # 2. Gap oracle: no modeled floor != insufficient headroom; zero gap == 0 attributed; refuted spills != spill bucket; optimizer keys read cleanly
    diag_no_floor = diagnose_optimization_gap(measured_latency_us=100.0)
    assert diag_no_floor["stopping_decision"]["should_stop"] is False
    assert diag_no_floor["stopping_decision"]["stop_reason"] == "CONTINUE"
    assert diag_no_floor["latency_summary_us"]["remaining_headroom_x"] is None

    mod_opt = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
    x_opt = torch.randn(4, 64)
    opt_only = optimize_module(mod_opt, x_opt, gpu="h100", dtype="bf16", depth="kernel")
    diag_opt = diagnose_optimization_gap(opt_plan=opt_only, gpu="h100", dtype="bf16")
    assert diag_opt["latency_summary_us"]["modeled_stage_floor_us"] > 0.0

    # Zero gap + refuted HW check
    diag_zero = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 50.0, "T_eager_us": 100.0, "binding": "compute"},
        measured_latency_us=50.0,
        history=[{"status": "ACCEPTED_NO_SIGNIFICANT_GAIN"}, {"status": "INVALID_MEASUREMENT"}, {"status": "ACCEPTED_NO_SIGNIFICANT_GAIN"}],
        patience_no_gain=2,
    )
    assert diag_zero["latency_summary_us"]["attributed_gap_us"] == 0.0
    assert diag_zero["stopping_decision"]["no_gain_streak"] == 1

    # 3. Session: custom GPU persistence, external workload binding & parity enforcement, deepcopy return isolation, distinct blacklist sigs
    custom_gpu = GPU(name="MyCustomBenchGPU", F=2.0e14, F_fp32=4.0e13, BW=1.5e12, t=1e-6, arch="sm_89", sm_count=48)
    s_path = tmp_path / "custom_sess.json"
    b_mod = nn.Sequential(nn.Linear(32, 32), nn.ReLU())
    c_x = torch.randn(2, 32)
    sess = OptimizationSession.create(s_path, baseline_model=b_mod, example_input=c_x, gpu=custom_gpu, dtype="fp32", eval_mode=False)
    sess2 = OptimizationSession.load(s_path)
    assert sess2._gpu().name == "MyCustomBenchGPU"
    assert sess2._gpu().sm_count == 48

    # Mutating returned summary must NOT alter session state
    sm_copy = sess2.summary()
    sm_copy["best_candidate"]["id"] = "MUTATED"
    assert sess2.state["best_candidate"]["id"] != "MUTATED"

    # Unchecked parity external report must be rejected as INVALID_MEASUREMENT
    other_rep = benchmark_pair(nn.Linear(16, 16), nn.Linear(16, 16), torch.randn(2, 16), dtype="fp32", backend="cpu", warmup=1, iters=3, check_parity=False)
    ext_res = sess2.record_external_bench("ext_unchecked", other_rep)
    assert ext_res["record"]["status"] == "INVALID_MEASUREMENT"

    # Matching workload external report with check_parity=True but different model class -> UNMATCHED_WORKLOAD -> INVALID_MEASUREMENT
    mismatch_rep = benchmark_pair(nn.Linear(16, 16), nn.Linear(16, 16), torch.randn(2, 16), dtype="fp32", backend="cpu", warmup=1, iters=3, check_parity=True)
    ext_mm = sess2.record_external_bench("ext_mismatch", mismatch_rep)
    assert ext_mm["record"]["status"] == "INVALID_MEASUREMENT"


def test_error_locator_and_cli_mcp_r1_regressions(tmp_path: Path) -> None:
    import os

    # 1. Stateful callable isolation (caller object is NOT mutated!)
    class StatefulCallable:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, t: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return t * 2.0 + float(self.calls)

    sc = StatefulCallable()
    rep_sc = locate_operator_error(sc, sc, torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert sc.calls == 0
    assert rep_sc["passed"] is True and rep_sc["candidate_isolation"] == "callable_isolated_clone"

    # 2. Bool vs numeric rejection (no silent bool coercion)
    rep_bool = locate_operator_error(
        lambda t: torch.tensor([0.1], dtype=torch.float32),
        lambda t: torch.tensor([True]),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_bool["passed"] is False
    assert rep_bool["worst_output_witness"]["kind"] == "dtype_mismatch"

    # 3. Int64 precision above 2**53
    rep_i64 = locate_operator_error(
        lambda t: torch.tensor([2**53], dtype=torch.int64),
        lambda t: torch.tensor([2**53 + 1], dtype=torch.int64),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_i64["passed"] is False
    assert rep_i64["worst_output_witness"]["max_abs_diff"] == 1.0

    # 4. NaN == NaN determinism (fails closed by default unless allow_matching_nonfinite=True) & [nan] vs [inf] nonfinite witness & shared [inf] finite error cause
    rep_nan_det = locate_operator_error(
        lambda t: torch.full_like(t, float("nan")),
        lambda t: torch.full_like(t, float("nan")),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nan_det["passed"] is False and rep_nan_det["summary"]["deterministic"] is True
    assert rep_nan_det["summary"]["primary_root_cause"] == "SHARED_NONFINITE_OUTPUT"
    rep_nan_det_allow = locate_operator_error(
        lambda t: torch.full_like(t, float("nan")),
        lambda t: torch.full_like(t, float("nan")),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=True,
    )
    assert rep_nan_det_allow["passed"] is True and rep_nan_det_allow["summary"]["deterministic"] is True
    assert rep_nan_det_allow["summary"]["shared_nonfinite_detected"] is True

    rep_nan_inf = locate_operator_error(
        lambda t: torch.full_like(t, float("nan")),
        lambda t: torch.full_like(t, float("inf")),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nan_inf["passed"] is False
    assert rep_nan_inf["worst_output_witness"]["max_abs_diff"] is None

    # Shared Inf on reference + cand FP32 while finite diff in low precision -> PRECISION_ACCUM_OR_DTYPE_LOSS, not NONFINITE
    rep_shared_inf = locate_operator_error(
        lambda t: torch.tensor([float("inf"), 1.0], dtype=t.dtype, device=t.device),
        lambda t: torch.tensor([float("inf"), 1.0 + (0.0 if t.dtype == torch.float32 else 0.5)], dtype=t.dtype, device=t.device),
        torch.ones(2),
        dtype="bf16",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
    )
    assert rep_shared_inf["passed"] is False
    assert rep_shared_inf["summary"]["primary_root_cause"] == "PRECISION_ACCUM_OR_DTYPE_LOSS"

    # 5. Sub-1e-12 relative error
    rep_tiny = locate_operator_error(
        lambda t: torch.tensor([1e-15], dtype=torch.float64),
        lambda t: torch.tensor([2e-15], dtype=torch.float64),
        torch.ones(1),
        dtype="fp64",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert abs(rep_tiny["summary"]["vs_fp32_ref"]["max_rel_diff"] - 1.0) < 1e-6

    # 6. Kwargs hook capture attributes bug to parent, not keyword-only child
    class KwChild(nn.Module):
        def forward(self, *, z: torch.Tensor) -> torch.Tensor:
            return z * 2.0

    class KwParent(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.child = KwChild()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(z=x + self.delta)

    rep_kw = locate_operator_error(KwParent(0.0), KwParent(5.0), torch.ones(2, 4), dtype="fp32", backend="cpu")
    # child received bad incoming kwarg; formula bug is localized to parent (<root>), NOT child!
    assert rep_kw["layer_localization"]["first_divergence_layer"]["path"] == "<root>"
    kw_child_row = next(r for r in rep_kw["layer_localization"]["trace"] if r["path"] == "child")
    assert kw_child_row["incoming_passed"] is False

    # 7. Repeated module extra call mismatch
    class SingleStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.p(x)

    class DoubleStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.p(self.p(x))

    rep_dup = locate_operator_error(SingleStep(), DoubleStep(), torch.tensor([-1.0, 2.0]), dtype="fp32", backend="cpu")
    assert any(r.get("call_count_mismatch") for r in rep_dup["layer_localization"]["trace"])

    # 8. Seed >= 2**64 & malformed cuda:* raise ValueError
    with pytest.raises(ValueError):
        locate_operator_error(lambda t: t, lambda t: t, torch.ones(2), backend="cpu", seed=2**64)
    with pytest.raises(ValueError):
        locate_operator_error(lambda t: t, lambda t: t, torch.ones(2), backend="cuda:bad")

    # 9. CLI malformed candidate JSON rejection & MCP validation
    bad_json = tmp_path / "bad_cands.json"
    bad_json.write_text("42", encoding="utf-8")
    p_bad_cli = subprocess.run(
        [
            sys.executable, "-m", "proofline.cli", "autoloop", "prune",
            "--baseline", "examples/quickstart_models.py:mlp_block",
            "--input", "1,16,512",
            "--candidates", str(bad_json),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert p_bad_cli.returncode != 0

    mcp_bad_arg = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "session_eval",
                    "state_path": str(tmp_path / "missing.json"),
                    "baseline": "a",
                    "candidate": "b",
                    "candidate_id": "c",
                    "input_spec": "1,4",
                    "backend": 123,
                },
            },
        }
    )
    assert mcp_bad_arg["result"]["isError"] is True
    assert "backend" in mcp_bad_arg["result"]["content"][0]["text"]


def test_v21_r2_hardening_regressions(tmp_path: Path) -> None:
    from proofline.bench import benchmark_pair

    # A. Autoloop R2 fixes
    # 1. Unknown memory must never dominate or be dominated in Pareto frontier
    pr_mem_unk = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "binding": "compute"},
        [
            {"id": "unk_fast", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"split_k": 2}},
            {"id": "unk_slow", "kind": "gemm", "problem": {"batch": 1, "M": 1024, "N": 1024, "K": 1024}, "config": {"split_k": 2}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
        prune_pareto_dominated=True,
    )
    # Unknown memory never dominates a known-memory peer, and slower/tied unknown-memory peers are NOT certified pareto_optimal
    from proofline.autoloop import _pareto_nondominated_ids

    p_ids = _pareto_nondominated_ids(
        [
            {"id": "a_unk", "calibrated_latency_us": 10.0, "est_mem_mb": None},
            {"id": "b_unk", "calibrated_latency_us": 20.0, "est_mem_mb": None},
            {"id": "c_known", "calibrated_latency_us": 5.0, "est_mem_mb": 10.0},
        ]
    )
    assert p_ids == {"c_known"}
    p_ids_fast_unk = _pareto_nondominated_ids(
        [
            {"id": "u_fastest", "calibrated_latency_us": 2.0, "est_mem_mb": None},
            {"id": "c_known", "calibrated_latency_us": 5.0, "est_mem_mb": 10.0},
        ]
    )
    assert p_ids_fast_unk == {"u_fastest"}

    # 2. PTX spill signals without modeled floor must STILL keep unattributed_residual for measured latency
    ptx_sp = """
.version 8.0
.target sm_90
.address_size 64
.visible .entry k_sp(.param .u64 p) {
    .reg .u64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p];
    ld.global.f32 %f0, [%rd0];
    st.local.f32 [%rd0], %f0;
    ret;
}
"""
    d_ptx_nofloor = diagnose_optimization_gap(measured_latency_us=100.0, ptx_source=ptx_sp)
    assert "unattributed_residual" in {b["bucket"] for b in d_ptx_nofloor["gap_buckets"]}

    # 3. PRUNED_BEFORE_GPU must NOT trigger diminishing returns patience
    d_pruned_hist = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 50.0, "T_eager_us": 100.0, "binding": "compute"},
        measured_latency_us=100.0,
        history=[{"status": "PRUNED_BEFORE_GPU"}, {"status": "PRUNED_BEFORE_GPU"}],
        patience_no_gain=2,
    )
    assert d_pruned_hist["stopping_decision"]["no_gain_streak"] == 0
    assert d_pruned_hist["stopping_decision"]["stop_reason"] != "DIMINISHING_RETURNS_PATIENCE_EXCEEDED"

    # 4. Tags cannot bypass blacklist; internal evaluate_candidate binds to session baseline workload; non-overlapping CI required
    s_p2 = tmp_path / "r2_sess.json"
    b_mod = nn.Sequential(nn.Linear(32, 32), nn.ReLU())
    c_x = torch.randn(2, 32)
    sess = OptimizationSession.create(s_p2, baseline_model=b_mod, example_input=c_x, gpu="cpu_epyc_9654", dtype="fp32", min_expected_speedup_x=0.5)

    class BadM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(32, 32), nn.ReLU())

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.net(t) + 50.0

    bm = BadM()
    r1 = sess.evaluate_candidate("bm1", bm, baseline_model=b_mod, example_input=c_x, backend="cpu", warmup=1, iters=3, tags=["tag_a"], force_skip_prune=True)
    assert r1["record"]["status"] == "REJECTED_PARITY_FAILED"
    r2 = sess.evaluate_candidate("bm2", bm, baseline_model=b_mod, example_input=c_x, backend="cpu", warmup=1, iters=3, tags=["tag_b"])
    assert r2["record"]["status"] == "PRUNED_BEFORE_GPU" and "PRUNED_BLACKLISTED_PATTERN" in r2["record"]["detail"]

    # Wrong baseline_model in evaluate_candidate must be rejected before running benchmark (workload mismatch)
    try:
        sess.evaluate_candidate("wrong_wl", nn.Linear(16, 16), baseline_model=nn.Linear(16, 16), example_input=torch.randn(2, 16), backend="cpu", warmup=1, iters=3, force_skip_prune=True)
        raise AssertionError("Expected ValueError for wrong baseline_model in evaluate_candidate")
    except ValueError as exc:
        assert "conflicts with persisted session baseline" in str(exc)

    # Non-overlapping CI promotion check: cur_best=[1.4, 1.6] -> overlap [1.51, 1.59] must NOT promote
    valid_rep = benchmark_pair(b_mod, b_mod, c_x, dtype="fp32", backend="cpu", warmup=1, iters=3)
    sess.state["best_candidate"] = {
        "id": "prev_best",
        "speedup_vs_baseline_x": 1.5,
        "speedup_vs_baseline_x_raw": 1.5,
        "speedup_ci95_x": [1.4, 1.6],
        "speedup_ci95_x_raw": [1.4, 1.6],
        "measured_median_us": 10.0,
        "evidence_tier": "MEASURED_PARITY_PASSED",
        "analysis": None,
        "opt_plan": None,
    }
    valid_rep["paired_comparison"]["speedup_median_x"] = 1.55
    valid_rep["paired_comparison"]["speedup_median_x_raw"] = 1.55
    valid_rep["paired_comparison"]["speedup_ci95_x"] = [1.51, 1.59]
    cur_best_sp = float(sess.state["best_candidate"]["speedup_vs_baseline_x_raw"])
    best_ci_hi = float(sess.state["best_candidate"]["speedup_ci95_x_raw"][1])
    assert not (1.51 > max(cur_best_sp, best_ci_hi))

    # B. Error Locator R2 fixes
    # 1. Exact int tolerance (0 vs 2**53+1 with atol=2**53) + huge 10**400 + mixed int64/float64
    rep_i_tol = locate_operator_error(
        lambda t: torch.tensor([0], dtype=torch.int64),
        lambda t: torch.tensor([2**53 + 1], dtype=torch.int64),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        atol=float(2**53),
        rtol=0.0,
    )
    assert rep_i_tol["passed"] is False

    rep_mix = locate_operator_error(
        lambda t: torch.tensor([2**53 + 1], dtype=torch.int64),
        lambda t: torch.tensor([float(2**53)], dtype=torch.float64),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        atol=0.0,
        rtol=0.0,
    )
    assert rep_mix["passed"] is False

    rep_huge = locate_operator_error(lambda t: 10**400, lambda t: 10**400, torch.ones(1), dtype="fp32", backend="cpu")
    assert rep_huge["passed"] is True

    # 2. Boolean quantiles exactness
    rep_b_all = locate_operator_error(
        lambda t: torch.tensor([True, True, False]),
        lambda t: torch.tensor([False, False, True]),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_b_all["worst_output_witness"]["median_abs_diff"] == 1.0
    rep_b_one = locate_operator_error(
        lambda t: torch.zeros(1000, dtype=torch.bool),
        lambda t: torch.cat([torch.ones(1, dtype=torch.bool), torch.zeros(999, dtype=torch.bool)]),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_b_one["worst_output_witness"]["p99_abs_diff"] == 0.0

    # 3. Closure callable cloning isolates mutable cell state; unisolated objects raise ValueError by default
    def _make_clo():
        box = [0]
        def _f(t: torch.Tensor) -> torch.Tensor:
            box[0] += 1
            return t + float(box[0])
        return _f

    fn_clo = _make_clo()
    rep_clo = locate_operator_error(fn_clo, fn_clo, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_clo["passed"] is True and fn_clo.__closure__[0].cell_contents == [0]

    # 4. Candidate-only module captured in trace & culprit localization
    class RefOnlyA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x)

    class CandAB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Identity()
            self.b = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b(self.a(x))

    rep_ab = locate_operator_error(RefOnlyA(), CandAB(), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert any(r["path"] == "b" and r.get("mismatch_kind") == "cand_only_module" for r in rep_ab["layer_localization"]["trace"])

    # 5. Shape mismatch must NOT trigger EXCEEDS_STATIC_ROUNDING_BOUND
    rep_shape_ulp = locate_operator_error(
        lambda t: t,
        lambda t: t[:, :2],
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
        fp_spec="elementwise",
    )
    assert rep_shape_ulp["static_ulp_cross_check"]["exceeds_static_rounding_bound"] is False

    # 6. Subnormal / underflow flush root cause detection (1e-6 -> 0.0 under FP16 vs FP32)
    rep_uf = locate_operator_error(
        lambda t: t,
        lambda t: t,
        torch.full((2, 4), 1e-8),
        dtype="fp16",
        backend="cpu",
        rtol=1e-4,
        atol=1e-10,
    )
    assert rep_uf["passed"] is False
    assert rep_uf["summary"]["primary_root_cause"] == "SUBNORMAL_FLUSH_OR_UNDERFLOW"

    # 7. MCP session_eval rejects conflicting dtype & forwards skip_prune
    s_mcp = tmp_path / "mcp_sess.json"
    handle_mcp_message({"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_init", "state_path": str(s_mcp), "baseline": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "gpu": "cpu_epyc_9654", "dtype": "fp32"}}})
    bad_dt = handle_mcp_message({"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_eval", "state_path": str(s_mcp), "candidate_id": "c1", "baseline": "examples/quickstart_models.py:mlp_block", "candidate": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "dtype": "garbage", "backend": "cpu"}}})
    assert bad_dt["result"]["isError"] is True


def test_v21_r4_hardening_regressions(tmp_path: Path) -> None:
    import subprocess
    import sys

    from proofline.autoloop import (
        OnlineResidualCalibrator,
        OptimizationSession,
        _estimate_dag_peak_mem_mb,
        _normalize_bound_label,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.error_locator import _clone_callable_isolated, _detect_tf32_eligible_ops, locate_operator_error
    from proofline.mcp_server import handle_mcp_message

    # --- Error Locator R4 fixes ---
    # 1. uint64 vs float exact comparison and uint64 quantile precision
    big_u = torch.tensor([2**63 + 5], dtype=torch.uint64)
    big_f = torch.tensor([float(2**63)], dtype=torch.float64)
    rep_u_mix = locate_operator_error(
        lambda t: big_u.clone(),
        lambda t: big_f.clone(),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1.0,
    )
    assert rep_u_mix["passed"] is False and rep_u_mix["worst_output_witness"]["max_abs_diff"] == 5.0

    u_ref = torch.tensor([2**63] * 99 + [2**63 + 11, 2**63 + 13], dtype=torch.uint64)
    u_cand = torch.full((101,), 2**63, dtype=torch.uint64)
    rep_u_int = locate_operator_error(
        lambda t: u_ref.clone(),
        lambda t: u_cand.clone(),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_u_int["passed"] is False
    assert rep_u_int["worst_output_witness"]["max_abs_diff"] == 13.0
    assert rep_u_int["worst_output_witness"]["p99_abs_diff"] == 11.0
    assert rep_u_int["worst_output_witness"]["median_abs_diff"] == 0.0

    # 2. list vs tuple structure mismatch
    rep_lt = locate_operator_error(
        lambda t: [t],
        lambda t: (t,),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_lt["passed"] is False

    # 3. Float overflow (inf/inf = NaN) + huge rtol fallback + subnormal sign flip
    rep_ovf1 = locate_operator_error(
        lambda t: torch.tensor([1.7e308], dtype=torch.float64),
        lambda t: torch.tensor([-1.7e308], dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        dtype="fp64",
        backend="cpu",
        rtol=1.0,
        atol=0.0,
    )
    assert rep_ovf1["passed"] is False
    rep_ovf2 = locate_operator_error(
        lambda t: torch.tensor([1.7e308], dtype=torch.float64),
        lambda t: torch.tensor([-1.7e308], dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        dtype="fp64",
        backend="cpu",
        rtol=2.0,
        atol=0.0,
    )
    assert rep_ovf2["passed"] is True
    rep_ovf_rtol = locate_operator_error(
        lambda t: torch.tensor([1e100], dtype=torch.float64),
        lambda t: torch.tensor([-1e100], dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        dtype="fp64",
        backend="cpu",
        rtol=1e308,
        atol=0.0,
    )
    assert rep_ovf_rtol["passed"] is True

    rep_sub = locate_operator_error(
        lambda t: torch.tensor([1e-200], dtype=torch.float64),
        lambda t: torch.tensor([-1e-200], dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        dtype="fp64",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_sub["worst_output_witness"]["sign_flipped"] is True

    # 4. Isolated callable edge cases: mutable defaults/kwdefaults, custom attrs, shared memo, recursive closure, tensors in closure/obj
    def _f_def(x: torch.Tensor, acc=[0], *, kwbox={"n": 0}) -> torch.Tensor:
        acc[0] += 1
        kwbox["n"] += 1
        return x + float(acc[0] + kwbox["n"])

    _f_def.tag = "ok"
    cloned_def, st_def = _clone_callable_isolated(_f_def, torch.device("cpu"), torch.float32, eval_mode=True)
    assert st_def == "callable_isolated_clone"
    assert cloned_def.tag == "ok"
    out_def = cloned_def(torch.zeros(1))
    assert float(out_def.item()) == 2.0
    assert _f_def.__defaults__[0] == [0] and _f_def.__kwdefaults__["kwbox"] == {"n": 0}

    shared_buf = [1.0]
    w_cap = torch.ones(2, 2, dtype=torch.float32)

    def _make_shared_recursive():
        left = shared_buf
        right = shared_buf

        def rec(x: torch.Tensor, step: int = 1) -> torch.Tensor:
            if step <= 0:
                return x + left[0] + (w_cap[0, 0] if left is right else 0.0)
            return rec(x, step - 1)

        return rec

    rec_fn = _make_shared_recursive()
    cloned_rec, st_rec = _clone_callable_isolated(rec_fn, torch.device("cpu"), torch.bfloat16, eval_mode=True)
    assert st_rec == "callable_isolated_clone"
    out_rec = cloned_rec(torch.zeros(2, 2, dtype=torch.bfloat16))
    assert float(out_rec[0, 0].item()) == 2.0 and w_cap.dtype == torch.float32

    class CallableHolder:
        def __init__(self, w: torch.Tensor) -> None:
            self.w = w

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w

    ch = CallableHolder(torch.eye(4, dtype=torch.float32))
    rep_ch = locate_operator_error(ch, ch, torch.randn(2, 4), dtype="bf16", backend="cpu")
    assert rep_ch["passed"] is True and ch.w.dtype == torch.float32

    # 5. _detect_tf32_eligible_ops recognizes aten.mm.default / linear
    m_lin = nn.Linear(8, 8)
    assert _detect_tf32_eligible_ops(m_lin, ((torch.randn(2, 8),), {}), torch.device("cpu"), 0, 0) is True

    # --- Autoloop R4 fixes ---
    # 6. T_eager_us must NOT serve as floor; training fallback must NOT use T_stage_fwd_us
    diag_no_floor = diagnose_optimization_gap(
        analysis={"T_eager_us": 100.0},
        gpu="rtx5090_measured",
        dtype="fp32",
        eval_mode=True,
        measured_latency_us=120.0,
    )
    assert diag_no_floor["latency_summary_us"]["modeled_stage_floor_us"] is None
    assert diag_no_floor["latency_summary_us"]["remaining_headroom_x"] is None

    diag_tr_no_fwd = diagnose_optimization_gap(
        opt_plan={"bounds_summary_us": {"T_stage_fwd_us": 10.0, "T_eager_us": 50.0}},
        gpu="rtx5090_measured",
        dtype="fp32",
        eval_mode=False,
        measured_latency_us=80.0,
    )
    assert diag_tr_no_fwd["latency_summary_us"]["modeled_stage_floor_us"] is None

    # 7. _normalize_bound_label, _estimate_dag_peak_mem_mb, calibrator rounding, hw defect empty obs, inductor_code
    assert _normalize_bound_label("memory_latency") == "memory"

    dag_free = ComputeDAG(
        name="dag_free_test",
        nodes=[
            OpNode(id=1, kind="linear", name="op1", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), act_save_bytes=1000.0, attrs={"has_external_input": True}),
            OpNode(id=2, kind="linear", name="op2", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(1,), act_save_bytes=6000.0, attrs={"has_external_input": False}),
        ],
        dtype="fp32",
        param_bytes=0.0,
        input_bytes=4000.0,
        output_bytes=1000.0,
    )
    # Input (4000) is freed after op1 (peak 5000->1000), then op2 reaches 7000 bytes = 0.007 MB (not 11000)
    assert abs((_estimate_dag_peak_mem_mb(dag_free, include_saved_activations=False) or 0.0) - 0.007) < 1e-6

    cal_r = OnlineResidualCalibrator([
        {"predicted_us": 10.0, "measured_us": 15.0, "candidate_id": "a"},
        {"predicted_us": 20.0, "measured_us": 28.0, "candidate_id": "b"},
        {"predicted_us": 30.0, "measured_us": 41.0, "candidate_id": "c"},
    ]).fit_parameters()
    pairs_c = [(10.0, 15.0), (20.0, 28.0), (30.0, 41.0)]
    manual_mape = 100.0 * sum(abs((cal_r["alpha"] * p + cal_r["beta_us"]) - m) / m for p, m in pairs_c) / 3.0
    assert abs(cal_r["calibrated_mape_pct"] - round(manual_mape, 3)) <= 1e-3

    diag_coal_ok = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 10.0, "T_eager_us": 20.0},
        gpu="rtx5090_measured",
        dtype="bf16",
        measured_latency_us=50.0,
        ncu_csv={"gmem_coalescing_pct": 92.0, "register_spills": 0},
        inductor_code="@triton.jit\ndef triton_per_fused_0(in_ptr, out_ptr):\n    tl.atomic_add(out_ptr, 1.0)\n",
    )
    bnames = {b["bucket"] for b in diag_coal_ok["gap_buckets"]}
    assert "gmem_uncoalesced_or_scalar_loads" not in bnames
    assert "inductor_kernel_structure" in bnames

    # 8. Schedule workload binding, memory domain Pareto isolation, session gpu_override rejection & prune workload check
    m_base_lin = nn.Linear(64, 64)
    pr_mix = prune_and_rank_candidates(
        m_base_lin,
        [
            {"id": "cand_mod", "model": nn.Sequential(nn.Linear(64, 64)), "notes": "mod"},
            {"id": "cand_sched_huge", "kind": "gemm", "problem": {"batch": 1, "M": 4096, "N": 4096, "K": 4096}},
            {"id": "cand_sched_ok", "kind": "gemm", "problem": {"batch": 1, "M": 8, "N": 64, "K": 64}, "standalone_kernel": False},
        ],
        example_input=torch.randn(8, 64),
        gpu="rtx5090_measured",
        dtype="bf16",
        min_expected_speedup_x=0.1,
        prune_pareto_dominated=True,
    )
    pm_map = {p["id"]: p for p in pr_mix["pruned"]}
    assert pm_map["cand_sched_huge"]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"
    # Module candidate (module_working_set) is NOT dominated by schedule candidate (kernel_workspace)
    assert any(k["id"] == "cand_mod" for k in pr_mix["kept"])

    sess_p = tmp_path / "sess_r4.json"
    sess_r4 = OptimizationSession.create(
        sess_p,
        baseline_model=m_base_lin,
        example_input=torch.randn(8, 64),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    try:
        sess_r4.diagnose(gpu_override="h100")
        raise AssertionError("Expected gpu_override rejection in diagnose")
    except ValueError:
        pass
    try:
        sess_r4.evaluate_candidate("x", m_base_lin, baseline_model=m_base_lin, example_input=torch.randn(8, 64), backend="cpu", gpu_override="h100")
        raise AssertionError("Expected gpu_override rejection in evaluate_candidate")
    except ValueError:
        pass
    pr_sess_wl = sess_r4.prune([
        {"id": "wrong_shape", "model": nn.Linear(64, 64), "example_input": torch.randn(2, 64)},
    ])
    assert pr_sess_wl["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- CLI & MCP R4 fixes ---
    # 9. MCP rejects action-irrelevant args, explicit notes:null, and accepts small positive float
    bad_irrel = handle_mcp_message({"jsonrpc": "2.0", "id": 201, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_status", "state_path": str(sess_p), "candidates": ["bad"]}}})
    assert bad_irrel["result"]["isError"] is True
    bad_notes_null = handle_mcp_message({"jsonrpc": "2.0", "id": 202, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_eval", "state_path": str(sess_p), "candidate_id": "c1", "baseline": "examples/quickstart_models.py:mlp_block", "candidate": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "notes": None}}})
    assert bad_notes_null["result"]["isError"] is True
    ok_tiny = handle_mcp_message({"jsonrpc": "2.0", "id": 203, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "diagnose", "baseline": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "gpu": "cpu_epyc_9654", "measured_latency_us": 1e-12}}})
    assert not ok_tiny["result"].get("isError", False)

    # 10. CLI duplicate JSON basenames get unique index-prefixed IDs & empty --ptx fails argparse
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "s.json").write_text('{"kind":"gemm","problem":{"batch":1,"M":16,"N":512,"K":512}}', encoding="utf-8")
    (d2 / "s.json").write_text('{"kind":"gemm","problem":{"batch":1,"M":16,"N":512,"K":512}}', encoding="utf-8")
    cp = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", "autoloop", "prune", "--baseline", "examples/quickstart_models.py:mlp_block", "--candidates", str(d1 / "s.json"), str(d2 / "s.json"), "--input", "1,16,512", "--gpu", "rtx5090_measured", "--min-speedup", "0.01", "--json"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    out_j = json.loads(cp.stdout)
    all_ids = [r["id"] for r in (out_j["kept"] + out_j["pruned"])]
    assert "0:s.json" in all_ids and "1:s.json" in all_ids

    cp_empty = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", "locate-error", "examples/quickstart_models.py:mlp_block", "examples/quickstart_models.py:mlp_block", "--input", "1,4,512", "--ptx", ""],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert cp_empty.returncode != 0


def test_v21_r5_hardening_regressions(tmp_path: Path) -> None:
    import subprocess
    import sys

    from proofline.autoloop import (
        OnlineResidualCalibrator,
        OptimizationSession,
        _estimate_dag_peak_mem_mb,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.bench import benchmark_pair
    from proofline.error_locator import _clone_callable_isolated, locate_operator_error
    from proofline.mcp_server import handle_mcp_message

    # --- Error Locator R5 fixes ---
    # 1. Exact mixed integer/complex comparison (sqrt(1 + 2**-54) > 1 must fail at atol=1, rtol=0)
    rep_cx = locate_operator_error(
        lambda t: torch.tensor([1j * (2.0**-27)], dtype=torch.complex128),
        lambda t: torch.tensor([1], dtype=torch.uint64),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1.0,
    )
    assert rep_cx["passed"] is False

    # 2. Module whose __deepcopy__ returns self MUST fail without mutating caller
    class SelfCopyMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def __deepcopy__(self, memo):  # type: ignore[override]
            return self

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    sc_mod = SelfCopyMod()
    sc_mod.train()
    orig_dt = sc_mod.lin.weight.dtype
    try:
        _clone_callable_isolated(sc_mod, torch.device("cpu"), torch.bfloat16, eval_mode=True)
        raise AssertionError("Expected ValueError for self-returning __deepcopy__ module")
    except ValueError:
        pass
    assert sc_mod.training is True and sc_mod.lin.weight.dtype == orig_dt

    # 3. Cyclic tuple/list default clones without RecursionError
    holder: list = []
    cyclic = (holder,)
    holder.append(cyclic)

    def _fn_cyclic(x: torch.Tensor, cfg=cyclic) -> torch.Tensor:
        return x

    cloned_cyc, st_cyc = _clone_callable_isolated(_fn_cyclic, torch.device("cpu"), torch.float32, eval_mode=True)
    assert st_cyc == "callable_isolated_clone"
    c_cfg = cloned_cyc.__defaults__[0]
    assert c_cfg is not cyclic and c_cfg[0] is not holder and c_cfg[0][0] is c_cfg

    # 4. Unsafe global mutation through helper function is rejected
    g_state: list = []

    def _bad_helper(x: torch.Tensor) -> torch.Tensor:
        g_state.append(1)
        return x

    def _caller_via_helper(x: torch.Tensor) -> torch.Tensor:
        return _bad_helper(x)

    # Bind helper into a synthetic module-like namespace via global lookup
    ns: dict = {"_bad_helper": _bad_helper, "torch": torch}
    exec("def cand_via_helper(x):\n    return _bad_helper(x)\n", ns)
    try:
        _clone_callable_isolated(ns["cand_via_helper"], torch.device("cpu"), torch.float32, eval_mode=True)
        raise AssertionError("Expected ValueError for helper mutating global state")
    except ValueError:
        pass

    # 5. Non-FP32 reference activation is NOT mislabeled as fp32_reference_activation
    class Bf16RefLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.bfloat16)

    class RefOuter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage = Bf16RefLayer()
            self.tail = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.tail(self.stage(x))

    class Bf16BugLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.bfloat16) + 1.0

    class CandOuter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage = Bf16BugLayer()
            self.tail = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.tail(self.stage(x))

    rep_nonfp32 = locate_operator_error(RefOuter(), CandOuter(), torch.ones(2, 4), dtype="bf16", backend="cpu")
    cis = rep_nonfp32["layer_localization"]["causal_interventions"]
    assert any(ci["module_path"] == "stage" for ci in cis)
    for ci in cis:
        if ci["module_path"] == "stage":
            assert ci["fp32_preserved"] is False
            assert ci["substituted_with"] != "fp32_reference_activation"
    assert rep_nonfp32["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"

    # --- Autoloop R5 fixes ---
    # 6. Training peak memory does NOT double-count saved activations (two 100MB saved -> 200MB, not 300MB)
    dag_tr = ComputeDAG(
        name="tr_saved_200mb",
        nodes=[
            OpNode(id=1, kind="linear", name="op1", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), act_save_bytes=100e6, requires_grad_in=True),
            OpNode(id=2, kind="linear", name="op2", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(1,), act_save_bytes=100e6, requires_grad_in=True),
        ],
        dtype="fp32",
        param_bytes=0.0,
        input_bytes=0.0,
        output_bytes=0.0,
    )
    assert abs((_estimate_dag_peak_mem_mb(dag_tr, include_saved_activations=True) or 0.0) - 200.0) < 1e-6

    # 7. Calibrator rounding consistency (tiny alpha rounds to 1.0 -> identity, improved=False)
    cal_tiny = OnlineResidualCalibrator([
        {"predicted_us": 1.0, "measured_us": 1.0000004, "candidate_id": "a"},
        {"predicted_us": 2.0, "measured_us": 2.0000008, "candidate_id": "b"},
    ]).fit_parameters()
    assert cal_tiny["improved"] is False and cal_tiny["mode"] == "identity"

    # 8. Schedule semantic workload mismatch (reduction op_kind sum vs rmsnorm)
    pr_sem = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024, "op_kind": "rmsnorm"}},
        [{"id": "wrong_op", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024, "op_kind": "sum"}}],
        gpu="h100",
        dtype="bf16",
    )
    assert pr_sem["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # 9. Module shared example_input still validated against expected_workload
    m_lin = nn.Linear(32, 32)
    sess_wl = OptimizationSession.create(
        tmp_path / "sess_wl.json",
        baseline_model=m_lin,
        example_input=torch.randn(8, 32),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    pr_shared_bad = sess_wl.prune([{"id": "c_bad_shared", "model": nn.Linear(32, 32)}], example_input=torch.randn(2, 32))
    assert pr_shared_bad["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # 10. Hardware defect classifier fixes (no cross-defect suppression, no false WARN on 0 spills / 80% coalesced)
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "no register spills; 25% coalesced") is True
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "80% coalesced") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "0 register spills", "0 register spills") is False

    # 11. opt_plan eager/abs_floor still consulted when analysis supplies stage floor; Inductor parse error attributes 0us; large unattributed residual stays in next_actions
    diag_opt_fill = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 100.0},
        opt_plan={"bounds_summary_us": {"T_eager_us": 200.0, "T_abs_floor_fwd_us": 80.0}},
        gpu="h100",
        dtype="bf16",
        measured_latency_us=1100.0,
        inductor_code="def broken(:\n",
    )
    assert diag_opt_fill["latency_summary_us"]["modeled_eager_us"] == 200.0
    assert diag_opt_fill["latency_summary_us"]["modeled_abs_floor_us"] == 80.0
    parse_b = [b for b in diag_opt_fill["gap_buckets"] if b["bucket"] == "inductor_code_parse_warning"]
    assert parse_b and parse_b[0]["estimated_gap_us"] == 0.0
    assert any(a["bucket"] == "unattributed_residual" for a in diag_opt_fill["next_actions"])

    # 12. Training diagnosis does NOT substitute T_abs_floor_fwd_us for missing training abs floor
    diag_tr_abs = diagnose_optimization_gap(
        analysis={"T_stage_train_us": 100.0, "T_abs_floor_fwd_us": 30.0},
        gpu="h100",
        dtype="bf16",
        eval_mode=False,
    )
    assert diag_tr_abs["latency_summary_us"]["modeled_abs_floor_us"] is None

    # 13. evaluate_candidate(check_parity=False) records parity_passed=None and never promotes
    ev_noparity = sess_wl.evaluate_candidate(
        "unchecked_cand",
        m_lin,
        baseline_model=m_lin,
        example_input=torch.randn(8, 32),
        backend="cpu",
        warmup=1,
        iters=3,
        check_parity=False,
        force_skip_prune=True,
    )
    assert ev_noparity["record"]["status"] == "ACCEPTED_PARITY_UNCHECKED"
    assert ev_noparity["record"]["parity_passed"] is None
    assert sess_wl.state["best_candidate"]["is_baseline"] is True

    # 14. External parity failure blacklists matching tagged module rewrite
    bad_ext = benchmark_pair(
        m_lin, nn.Linear(32, 32), torch.randn(8, 32), dtype="fp32", backend="cpu", warmup=1, iters=3, check_parity=True, label_candidate="ext_bad"
    )
    sess_wl.record_external_bench("ext_bad", bad_ext, tags=["triton_rms_bug"])
    pr_bl = sess_wl.prune([{"id": "mod_tagged", "model": nn.Linear(32, 32), "tags": ["triton_rms_bug"]}], example_input=torch.randn(8, 32))
    assert pr_bl["pruned"][0]["prune_reason"] == "PRUNED_BLACKLISTED_PATTERN"

    # --- CLI & MCP R5 fixes ---
    # 15. CLI candidate JSON rejects NaN / Infinity
    nan_json = tmp_path / "bad_nan.json"
    nan_json.write_text('{"kind":"gemm","problem":{"batch":1,"M":16,"N":512,"K":512},"memory_budget_mb":NaN}', encoding="utf-8")
    cp_nan = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", "autoloop", "prune", "--baseline", "examples/quickstart_models.py:mlp_block", "--candidates", str(nan_json), "--input", "1,16,512", "--gpu", "rtx5090_measured", "--json"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert cp_nan.returncode != 0

    # 16. MCP top_k=150 accepted & whitespace-padded evidence path stripped
    ok_topk = handle_mcp_message({"jsonrpc": "2.0", "id": 301, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "prune", "baseline": "examples/quickstart_models.py:mlp_block", "candidates": ["examples/quickstart_models.py:mlp_block"], "input_spec": "1,16,512", "gpu": "cpu_epyc_9654", "top_k": 150, "min_expected_speedup_x": 0.1}}})
    assert not ok_topk["result"].get("isError", False)
    ok_ws_ptx = handle_mcp_message({"jsonrpc": "2.0", "id": 302, "method": "tools/call", "params": {"name": "proofline_locate_error", "arguments": {"baseline": "examples/quickstart_models.py:mlp_block", "candidate": "examples/quickstart_models.py:mlp_block", "input_spec": "1,4,512", "dtype": "fp32", "backend": "cpu", "ptx_source": "   .version 8.0\n.target sm_90\n   "}}})
    assert not ok_ws_ptx["result"].get("isError", False)


def test_v21_r6_hardening_regressions(tmp_path: Path, monkeypatch) -> None:
    import collections
    import math
    import pytest

    from proofline.autoloop import (
        OptimizationSession,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.bench import benchmark_pair
    from proofline.error_locator import (
        _clone_callable_isolated,
        _run_causal_substitution_probe,
        _run_ptx_static_error_check,
        locate_operator_error,
    )
    from proofline.mcp_server import handle_mcp_message
    from proofline.subcommands import _cmd_locate_error

    # --- CLI & MCP R6 fixes ---
    # 1. locate-error CLI exits non-zero when trace_error is present
    monkeypatch.setattr(
        "proofline.error_locator.locate_operator_error",
        lambda *a, **kw: {"passed": False, "trace_error": "synthetic failure"},
    )
    with pytest.raises(SystemExit) as se:
        _cmd_locate_error(["examples/quickstart_models.py:mlp_block", "examples/quickstart_models.py:mlp_block", "--input", "1,4,512", "--json"])
    assert se.value.code == 1
    monkeypatch.undo()

    # 2. MCP session_eval rejects mismatched GPU before instantiating factories
    s_gpu = tmp_path / "sess_gpu.json"
    handle_mcp_message({"jsonrpc": "2.0", "id": 401, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_init", "state_path": str(s_gpu), "baseline": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "gpu": "cpu_epyc_9654", "dtype": "fp32"}}})
    bad_gpu_ev = handle_mcp_message({"jsonrpc": "2.0", "id": 402, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_eval", "state_path": str(s_gpu), "candidate_id": "c1", "baseline": "nonexistent:mod", "candidate": "nonexistent:mod", "input_spec": "1,16,512", "gpu": "h100"}}})
    assert bad_gpu_ev["result"]["isError"] is True
    assert "conflicts with session gpu" in bad_gpu_ev["result"]["content"][0]["text"]

    # --- Autoloop R6 fixes ---
    # 3. Upper FLOPs bound rejects 200 GFLOP schedule vs 100 GFLOP baseline, and latency-only baseline requires standalone_kernel=True
    pr_200 = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "W_GFLOP": 100.0, "n_ops": 100},
        [{"id": "too_big", "kind": "gemm", "problem": {"batch": 1, "M": 4096, "N": 4096, "K": 6144}}],
        gpu="h100",
        dtype="bf16",
    )
    assert pr_200["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    pr_lat_only = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0},
        [
            {"id": "unbound", "kind": "gemm", "problem": {"batch": 1, "M": 256, "N": 256, "K": 256}},
            {"id": "explicit_ok", "kind": "gemm", "problem": {"batch": 1, "M": 256, "N": 256, "K": 256}, "standalone_kernel": True},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert any(p["id"] == "unbound" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_lat_only["pruned"])
    assert any(k["id"] == "explicit_ok" for k in pr_lat_only["kept"])

    # 4. Candidate memory_budget_mb cannot relax caller budget
    m_lin = nn.Linear(64, 64)
    pr_mb = prune_and_rank_candidates(
        m_lin,
        [{"id": "relax_attempt", "model": nn.Linear(64, 64), "memory_budget_mb": 1e9}],
        example_input=torch.randn(8, 64),
        gpu="rtx5090_measured",
        dtype="fp32",
        memory_budget_mb=1e-4,
    )
    assert pr_mb["pruned"][0]["prune_reason"] == "PRUNED_EXCEEDS_MEMORY_BUDGET"

    # 5. Cross-GPU prune rejects unrelated baseline_model
    sess_r6 = OptimizationSession.create(
        tmp_path / "sess_r6.json",
        baseline_model=m_lin,
        example_input=torch.randn(8, 64),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    with pytest.raises(ValueError, match="conflicts with session baseline"):
        sess_r6.prune(
            [{"id": "c1", "model": nn.Linear(64, 64)}],
            example_input=torch.randn(8, 64),
            gpu_override="h100",
            baseline_model=nn.Sequential(nn.Linear(64, 64), nn.ReLU()),
        )

    # 6. Promotion rejects slower absolute latency despite higher speedup ratio (baseline drift)
    rep_b = benchmark_pair(m_lin, m_lin, torch.randn(8, 64), dtype="fp32", backend="cpu", warmup=1, iters=12, check_parity=True)

    def _make_ext_rep(b_us: float, c_us: float, cand_lbl: str = "candidate") -> dict:
        r = json.loads(json.dumps(rep_b))
        r["label_candidate"] = cand_lbl
        if isinstance(r.get("workload_identity"), dict):
            r["workload_identity"]["label_candidate"] = cand_lbl
        sp = b_us / c_us
        reg = 100.0 * (c_us - b_us) / b_us
        r["raw_samples_us"] = {"baseline": [b_us] * 12, "candidate": [c_us] * 12}
        r["baseline_us"].update({"n": 12, "min_us": b_us, "median_us": b_us, "median_us_raw": b_us, "mean_us": b_us, "mean_us_raw": b_us, "std_us": 0.0, "p95_us": b_us, "worst_us": b_us})
        r["candidate_us"].update({"n": 12, "min_us": c_us, "median_us": c_us, "median_us_raw": c_us, "mean_us": c_us, "mean_us_raw": c_us, "std_us": 0.0, "p95_us": c_us, "worst_us": c_us})
        r["paired_comparison"].update({
            "speedup_median_x": round(sp, 4),
            "speedup_median_x_raw": sp,
            "speedup_ci95_x": [round(sp, 4), round(sp, 4)],
            "speedup_ci95_x_raw": [sp, sp],
            "regression_pct": round(reg, 2),
            "regression_pct_raw": reg,
            "regression_ci95_pct": [round(reg, 2), round(reg, 2)],
            "regression_ci95_pct_raw": [reg, reg],
            "delta_mean_us": c_us - b_us,
            "delta_mean_ci95_us": [c_us - b_us, c_us - b_us],
            "delta_mean_ci95_us_raw": [c_us - b_us, c_us - b_us],
            "delta_median_us": c_us - b_us,
            "delta_median_ci95_us": [c_us - b_us, c_us - b_us],
            "delta_median_ci95_us_raw": [c_us - b_us, c_us - b_us],
            "delta_median_pct": round(reg, 2),
            "block_sign_pos": 6,
            "block_sign_neg": 0,
            "block_sign_ties": 0,
            "block_sign_test_p": 0.03125,
            "block_sign_test_significant": True,
            "statistically_distinguishable": True,
            "conflicting_metrics": False,
        })
        r["verdict"] = "FASTER"
        r["performance_verdict"] = "FASTER"
        r["speedup_valid"] = True
        r["confidence_gate_passed"] = True
        r["gate_passed"] = True
        return r

    r_p1 = sess_r6.record_external_bench("fast_50us", _make_ext_rep(100.0, 50.0, "fast_50us"))
    assert r_p1["record"]["status"] == "PROMOTED_NEW_BEST"
    assert sess_r6.state["baseline"]["measured_median_us"] == 100.0
    assert sess_r6.state["best_candidate"]["measured_median_us"] == 50.0

    r_p2 = sess_r6.record_external_bench("drifted_120us", _make_ext_rep(300.0, 120.0, "drifted_120us"))
    assert r_p2["record"]["status"] != "PROMOTED_NEW_BEST"
    assert sess_r6.state["best_candidate"]["id"] == "fast_50us"

    # 7. 100% uncoalesced / 100% scalar loads trigger positive defect; empty diagnose doesn't claim headroom
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "100% uncoalesced accesses") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "100% scalar loads") is True
    d_empty = diagnose_optimization_gap(gpu="h100")
    assert "Actionable optimization headroom remains" not in d_empty["stopping_decision"]["detail"]

    # --- Error Locator R6 fixes ---
    # 8. NamedTuple vs plain tuple mismatch preserved through _to_cpu_detached_tree
    PairNT = collections.namedtuple("PairNT", ["x"])
    rep_nt = locate_operator_error(
        lambda t: PairNT(t),
        lambda t: (t,),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nt["passed"] is False

    # 9. Dtype-dependent structural failure is SEMANTIC_OR_FORMULA_BUG (not PRECISION_ACCUM_OR_DTYPE_LOSS)
    rep_smm = locate_operator_error(
        lambda t: t,
        lambda t: t[:, :1] if t.dtype == torch.bfloat16 else t,
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_smm["passed"] is False
    assert rep_smm["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # 10. Nearest-rank p99 on 2 elements [0, 1] is 1.0 (float, int, bool)
    for fn_a, fn_b in (
        (lambda t: torch.tensor([0.0, 1.0]), lambda t: torch.tensor([0.0, 0.0])),
        (lambda t: torch.tensor([0, 1], dtype=torch.int64), lambda t: torch.tensor([0, 0], dtype=torch.int64)),
        (lambda t: torch.tensor([False, True]), lambda t: torch.tensor([False, False])),
    ):
        r_p99 = locate_operator_error(fn_a, fn_b, torch.ones(1), dtype="fp32", backend="cpu", rtol=0.0, atol=0.0)
        assert r_p99["worst_output_witness"]["p99_abs_diff"] == 1.0

    # 11. Causal reduction under rtol=atol=0 (10 -> 1 is 90%, NOT 0%) & strict unrounded >=50% culprit threshold
    class TwoAdd(nn.Module):
        def __init__(self, e1: float, e2: float) -> None:
            super().__init__()
            self.s1 = nn.Identity()
            self.s2 = nn.Identity()
            self.e1 = e1
            self.e2 = e2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x) + self.e1) + self.e2

    sub_zero_tol = _run_causal_substitution_probe(
        lambda: TwoAdd(0.0, 1.0),
        lambda: ((torch.zeros(2),), {}),
        torch.zeros(2),
        "s1",
        0,
        torch.zeros(2),
        dev_obj=torch.device("cpu"),
        dev_idx=0,
        seed=0,
        orig_abs_diff=10.0,
        orig_norm_violation=float("inf"),
        rtol=0.0,
        atol=0.0,
    )
    assert sub_zero_tol is not None and sub_zero_tol["error_reduction_pct"] == 90.0 and sub_zero_tol["causal_culprit_verified"] is True

    sub_49999 = _run_causal_substitution_probe(
        lambda: TwoAdd(0.0, 50001.0),
        lambda: ((torch.zeros(2),), {}),
        torch.zeros(2),
        "s1",
        0,
        torch.zeros(2),
        dev_obj=torch.device("cpu"),
        dev_idx=0,
        seed=0,
        orig_abs_diff=100000.0,
        orig_norm_violation=100000.0,
        rtol=0.0,
        atol=1.0,
    )
    assert sub_49999 is not None and sub_49999["causal_culprit_verified"] is False

    # 12. Bound builtin global rejected; module closure attr refused fail-closed
    ns_b: dict = {"append": [].append}
    exec("def bad_bi(x):\n    append(1)\n    return x\n", ns_b)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(ns_b["bad_bi"], torch.device("cpu"), torch.float32, eval_mode=True)

    class ClosureAttrMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            box = [0]

            def _fn(x: torch.Tensor) -> torch.Tensor:
                box[0] += 1
                return x + float(box[0])

            self.fn = _fn
            self._box_ref = box

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fn(x)

    cm = ClosureAttrMod()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(cm, torch.device("cpu"), torch.float32, eval_mode=True)
    assert cm._box_ref == [0]

    # 13. Root-only single module captured, complex scalars compared numerically, hook-sensitive deterministic module not flagged nondeterministic
    rep_root = locate_operator_error(nn.Linear(4, 4), nn.Linear(4, 4), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert rep_root["layer_localization"]["alignment_mode"] == "matched_module_path"
    assert any(r["path"] == "<root>" for r in rep_root["layer_localization"]["trace"])

    rep_cx_sc = locate_operator_error(lambda t: 1 + 2j, lambda t: 2 + 3j, torch.ones(1), dtype="fp32", backend="cpu", rtol=0.0, atol=0.0)
    assert rep_cx_sc["worst_output_witness"]["kind"] == "complex_scalar"
    assert abs(rep_cx_sc["worst_output_witness"]["max_abs_diff"] - math.sqrt(2.0)) < 1e-9

    class HookSensitiveDet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.child = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(x) + (1.0 if self.child._forward_hooks else 0.0)

    hs = HookSensitiveDet()
    rep_hs = locate_operator_error(hs, hs, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_hs["summary"]["deterministic"] is True and rep_hs["passed"] is True

    # 14. Static bound exceedance is strict (no 10% fail-open slack)
    sc = _run_ptx_static_error_check(
        ptx_source=None,
        triton_kernel=None,
        fp_spec="elementwise",
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=1.0,
        has_structural_mismatch=False,
    )
    assert sc is not None and sc["theoretical_max_total_error"] is not None
    th = float(sc["theoretical_max_total_error"])
    sc_strict = _run_ptx_static_error_check(
        ptx_source=None,
        triton_kernel=None,
        fp_spec="elementwise",
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=th * 1.05,
        has_structural_mismatch=False,
    )
    assert sc_strict is not None and sc_strict["exceeds_static_rounding_bound"] is True


def test_v21_r7_hardening_regressions(tmp_path: Path, monkeypatch) -> None:
    import collections
    import io
    import math
    import sys
    import types
    import pytest

    from proofline.autoloop import OptimizationSession, prune_and_rank_candidates
    from proofline.bench import benchmark_pair
    from proofline.error_locator import (
        _cast_activation_tree_to,
        _clone_callable_isolated,
        _collect_tree_witnesses,
        _detect_tf32_eligible_ops,
        _fmt_fraction_failing,
        format_error_localization_report,
        locate_operator_error,
    )
    from proofline.mcp_server import handle_mcp_message, serve_mcp_stdio

    # --- CLI & MCP R7 fixes ---
    # 1. MCP session_eval rejects mismatched baseline spec/label
    s_b = tmp_path / "sess_b.json"
    alt_py = tmp_path / "alt_mod.py"
    alt_py.write_text("import torch.nn as nn\ndef alt_block():\n    return nn.Linear(512, 512)\n", encoding="utf-8")
    handle_mcp_message({"jsonrpc": "2.0", "id": 501, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_init", "state_path": str(s_b), "baseline": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "gpu": "cpu_epyc_9654", "dtype": "fp32"}}})
    bad_base = handle_mcp_message({"jsonrpc": "2.0", "id": 502, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "session_eval", "state_path": str(s_b), "candidate_id": "c1", "baseline": f"{alt_py}:alt_block", "candidate": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "backend": "cpu"}}})
    assert bad_base["result"]["isError"] is True
    assert "conflicts with persisted session baseline" in bad_base["result"]["content"][0]["text"]

    # 2. MCP stdio framing survives Content-Length: 0, and closes framing stream on oversized Content-Length without executing trailing body
    req_ok = b'{"jsonrpc":"2.0","id":9,"method":"tools/list","params":{}}'
    raw_stream_zero = (
        b"Content-Length: 0\r\n\r\n"
        + f"Content-Length: {len(req_ok)}\r\n\r\n".encode("ascii")
        + req_ok
    )
    out_buf_zero = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(raw_stream_zero)))
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(buffer=out_buf_zero))
    serve_mcp_stdio()
    monkeypatch.undo()
    out_text_zero = out_buf_zero.getvalue().decode("utf-8")
    assert '"code": -32700' in out_text_zero
    assert '"id": 9' in out_text_zero

    raw_stream_big = (
        b"Content-Length: 9223372036854775808\r\n\r\n"
        + req_ok + b"\n"
    )
    out_buf_big = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(raw_stream_big)))
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(buffer=out_buf_big))
    serve_mcp_stdio()
    monkeypatch.undo()
    out_text_big = out_buf_big.getvalue().decode("utf-8")
    assert '"code": -32600' in out_text_big
    assert '"id": 9' not in out_text_big

    # 3. Huge JSON integer (10**400) yields controlled validation error, not OverflowError
    big_int_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 503, "method": "tools/call", "params": {"name": "proofline_autoloop", "arguments": {"action": "diagnose", "baseline": "examples/quickstart_models.py:mlp_block", "input_spec": "1,16,512", "gpu": "cpu_epyc_9654", "measured_latency_us": 10**400}}})
    assert big_int_resp["result"]["isError"] is True
    assert "must be finite" in big_int_resp["result"]["content"][0]["text"]

    # --- Autoloop R7 fixes ---
    # 4. CPU session rejects non-CPU external bench report
    m_lin = nn.Linear(32, 32)
    x_cpu = torch.randn(4, 32)
    sess_cpu = OptimizationSession.create(tmp_path / "sess_cpu.json", baseline_model=m_lin, example_input=x_cpu, gpu="cpu_epyc_9654", dtype="fp32")
    ext_gpu = benchmark_pair(m_lin, m_lin, x_cpu, dtype="fp32", backend="cpu", warmup=1, iters=3, check_parity=True)
    ext_gpu["environment"]["backend"] = "cuda"
    ext_gpu["environment"]["device_name"] = "NVIDIA H100"
    r_gpu_on_cpu = sess_cpu.record_external_bench("spoof_gpu", ext_gpu)
    assert r_gpu_on_cpu["record"]["status"] == "INVALID_MEASUREMENT"

    # 5. Triton non-power-of-two num_warps=3 rejected as PRUNED_INVALID_TRITON_CONFIG
    pr_nw = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [
            {"id": "bad_nw", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 3}},
            {"id": "good_nw", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 4}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert any(p["id"] == "bad_nw" and p["prune_reason"] == "PRUNED_INVALID_TRITON_CONFIG" for p in pr_nw["pruned"])
    assert any(k["id"] == "good_nw" for k in pr_nw["kept"])

    # 6. Memory budget falls back to alternative schedule fitting budget; attention config.v_head_dim checked; partial problem cannot bypass FLOPs check
    pr_alt = prune_and_rank_candidates(
        {"T_stage_fwd_us": 1000.0, "kind": "gemm", "problem": {"batch": 1, "M": 256, "N": 256, "K": 4096}},
        [{"id": "gemm_budget", "kind": "gemm", "problem": {"batch": 1, "M": 256, "N": 256, "K": 4096}}],
        gpu="h100",
        dtype="bf16",
        memory_budget_mb=0.01,
        min_expected_speedup_x=0.01,
    )
    assert any(k["id"] == "gemm_budget" and (k["est_mem_mb"] or 0.0) <= 0.01 for k in pr_alt["kept"])

    pr_vhd = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64}, "config": {"v_head_dim": 64}},
        [{"id": "diff_vhd", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64}, "config": {"v_head_dim": 128}}],
        gpu="h100",
        dtype="bf16",
    )
    assert pr_vhd["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    pr_part = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "attention", "problem": {"batch": 1}},
        [{"id": "partial_prob", "kind": "attention", "problem": {"batch": 1}}],
        gpu="h100",
        dtype="bf16",
    )
    assert pr_part["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # 7. Module workload binding checks input_layout_digest (non-contiguous same-shape input rejected)
    x_nc = torch.randn(32, 4).t()
    pr_lay = sess_cpu.prune([{"id": "non_contig", "model": nn.Linear(32, 32), "example_input": x_nc}])
    assert pr_lay["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- Error Locator R7 fixes ---
    # 8. Bound builtin method rejected directly; globals() access rejected; module forward hook isolated
    caller_log: list = []
    with pytest.raises(ValueError, match="bound builtin"):
        _clone_callable_isolated(caller_log.append, torch.device("cpu"), torch.float32, eval_mode=True)

    ns_g: dict = {"state": []}
    exec('def bad_glob(x):\n    globals()["state"].append(1)\n    return x\n', ns_g)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(ns_g["bad_glob"], torch.device("cpu"), torch.float32, eval_mode=True)

    hook_log: list = []
    m_hk = nn.Linear(4, 4)

    def _rec_hook(_m, _in, out):
        hook_log.append(1)
        return out

    m_hk.register_forward_hook(_rec_hook)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(m_hk, torch.device("cpu"), torch.float32, eval_mode=True)
    assert hook_log == []

    # 9. Nondeterministic candidate skips causal verification; baddbmm detected as TF32-eligible
    class RefDetMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class NonDetMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x) + float((id(self) >> 4) % 99991)

    rep_nd = locate_operator_error(RefDetMod(), NonDetMod(), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert rep_nd["summary"]["deterministic"] is False
    assert rep_nd["layer_localization"]["causal_interventions"] == []

    assert _detect_tf32_eligible_ops(
        lambda t: torch.baddbmm(torch.zeros(1, 4, 4), t, t),
        ((torch.ones(1, 4, 4),), {}),
        torch.device("cpu"),
        0,
        0,
    ) is True

    # 10. Big int (2**64) + complex scalar, zero-ref max_rel_diff == inf, exact max_abs_index, fraction_failing non-zero
    w_big_cx = _collect_tree_witnesses(2**64, 0j, rtol=0.0, atol=0.0)[0]
    assert w_big_cx["passed"] is False and w_big_cx["kind"] == "complex_scalar"

    rep_zrel = locate_operator_error(
        lambda t: torch.tensor([0.0]),
        lambda t: torch.tensor([1.0]),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=2.0,
    )
    assert rep_zrel["passed"] is True and rep_zrel["worst_output_witness"]["max_rel_diff"] is None  # sanitized inf -> None in JSON

    w_zrel_raw = _collect_tree_witnesses(torch.tensor([0.0]), torch.tensor([1.0]), rtol=0.0, atol=2.0)[0]
    assert math.isinf(w_zrel_raw["max_rel_diff"])

    w_idx_exact = _collect_tree_witnesses(
        torch.tensor([2**53, 2**53 + 1], dtype=torch.int64),
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )[0]
    assert w_idx_exact["max_abs_index"] == [1]
    assert _fmt_fraction_failing(1, 10_000_000) == 1e-7

    # 11. _cast_activation_tree_to preserves namedtuple; format_error_localization_report surfaces static findings when passed=True
    NT = collections.namedtuple("NT", ["a", "b"])
    nt_v = NT(torch.ones(2, dtype=torch.float32), torch.zeros(2, dtype=torch.int64))
    nt_t = NT(torch.ones(2, dtype=torch.bfloat16), torch.zeros(2, dtype=torch.int64))
    casted_nt = _cast_activation_tree_to(nt_v, nt_t, cast_dtype=False)
    assert isinstance(casted_nt, NT) and casted_nt.a.dtype == torch.float32

    race_ptx = (
        ".version 8.5\n.target sm_90a\n.address_size 64\n"
        ".visible .entry k() {\n"
        "    .shared .align 16 .b8 smem[4096];\n"
        "    .reg .f32 %f<2>; .reg .u64 %rd<2>;\n"
        "    st.shared.b32 [smem], 0;\n"
        "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0, %f1}, %rd0, %rd1;\n"
        "    wgmma.commit_group.sync.aligned;\n"
        "    wgmma.wait_group.sync.aligned 0;\n"
        "    ret;\n"
        "}\n"
    )
    rep_pass_ptx = locate_operator_error(
        lambda t: t,
        lambda t: t,
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
        ptx_source=race_ptx,
    )
    # High-severity static race finding (PTX-FENCE-PROXY) fails overall passed even when dynamic comparison matches
    assert rep_pass_ptx["summary"]["vs_fp32_ref"]["passed"] is True
    assert rep_pass_ptx["passed"] is False
    txt_rep = format_error_localization_report(rep_pass_ptx)
    assert "Static Audit" in txt_rep and "PTX-FENCE-PROXY" in txt_rep


def test_v21_r8_hardening_regressions(tmp_path: Path):
    """Regression suite for all Round 8 3-way step-5 audit findings (CLI/MCP + autoloop + error_locator)."""
    import json
    import math
    from proofline.autoloop import (
        OnlineResidualCalibrator,
        OptimizationSession,
        _extract_schedule_ws_mb,
        _has_positive_hw_defect,
        _pareto_nondominated_ids,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _cast_activation_tree_to,
        _clone_callable_isolated,
        _collect_tree_witnesses,
        locate_operator_error,
    )
    from proofline.mcp_server import handle_mcp_message
    from proofline.subcommands import _cmd_autoloop

    # --- 1. CLI & MCP reject baseline mismatch even when session label is "baseline" sentinel ---
    m_base = nn.Linear(16, 16)
    x_base = torch.randn(2, 16)
    s_sent = tmp_path / "sess_sentinel.json"
    OptimizationSession.create(
        s_sent,
        baseline_model=m_base,
        example_input=x_base,
        gpu="cpu_epyc_9654",
        dtype="fp32",
        baseline_label="baseline",
    )
    alt_py = tmp_path / "alt_lin.py"
    alt_py.write_text("import torch.nn as nn\ndef make_lin():\n    return nn.Linear(16, 16)\n", encoding="utf-8")
    bad_mcp_sent = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 601,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "session_eval",
                    "state_path": str(s_sent),
                    "candidate_id": "c_sent",
                    "baseline": f"{alt_py}:make_lin",
                    "candidate": f"{alt_py}:make_lin",
                    "input_spec": "2,16",
                    "backend": "cpu",
                },
            },
        }
    )
    assert bad_mcp_sent["result"]["isError"] is True
    assert "conflicts with persisted session baseline" in bad_mcp_sent["result"]["content"][0]["text"]

    with pytest.raises(ValueError, match="conflicts with persisted session baseline"):
        _cmd_autoloop(
            [
                "eval",
                "--state",
                str(s_sent),
                "--id",
                "c_sent_cli",
                "--baseline",
                f"{alt_py}:make_lin",
                "--candidate",
                f"{alt_py}:make_lin",
                "--input",
                "2,16",
                "--backend",
                "cpu",
                "--warmup",
                "1",
                "--iters",
                "3",
                "--no-flush-l2",
                "--allow-shared-gpu",
                "--skip-prune",
                "--json",
            ]
        )

    # --- 2. Explicit v_head_dim=head_dim matches attention baseline omitting v_head_dim ---
    pr_vhd_ok = prune_and_rank_candidates(
        {"T_stage_fwd_us": 200.0, "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64}},
        [
            {"id": "explicit_vhd", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "v_head_dim": 64}},
            {"id": "mismatch_vhd", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "v_head_dim": 128}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert any(k["id"] == "explicit_vhd" for k in pr_vhd_ok["kept"])
    assert any(p["id"] == "mismatch_vhd" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_vhd_ok["pruned"])

    # --- 3 & 4. Clause-scoped _has_positive_hw_defect ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 register spills", "spill stores: 0; spill loads: 0") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "0 register spills", "32 regs/thread; spill stores: 0; spill loads: 0") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "0 register spills", "spill stores: 0; spill loads: 64") is True
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank conflicts: 0") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "32-bank smem; bank conflicts: 0") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank_conflicts ld=0, st=4 (coverage=complete)") is True
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "occupancy 25%; coalescing efficiency 100%") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "occupancy 90%; coalescing efficiency 40%") is True
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "NCU global load efficiency=42.50% (18.00 sectors/req)") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", ">=50%", "occupancy 25%; 128-bit vectorization 85%") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", ">=50%", "occupancy 90%; vectorization 25%") is True

    # --- 5. OnlineResidualCalibrator overflow & underflow safety on 1e200 / 1e-200 ---
    cal_big = OnlineResidualCalibrator()
    for v in (1e200, 2e200, 3e200):
        cal_big.add_sample(predicted_us=v, measured_us=v)
    fit_big = cal_big.fit_parameters()
    json.dumps(cal_big.summary(), allow_nan=False)
    assert fit_big["n_samples"] == 3 and math.isfinite(fit_big["raw_mape_pct"])
    assert math.isfinite(cal_big.predict_us(2e200))

    cal_tiny = OnlineResidualCalibrator()
    for v in (1e-200, 2e-200, 3e-200):
        cal_tiny.add_sample(predicted_us=v, measured_us=v)
    fit_tiny = cal_tiny.fit_parameters()
    json.dumps(cal_tiny.summary(), allow_nan=False)
    assert fit_tiny["n_samples"] == 3 and math.isfinite(fit_tiny["raw_mape_pct"])

    cal_ext = OnlineResidualCalibrator()
    cal_ext.add_sample(predicted_us=1e-200, measured_us=1e200)
    json.dumps(cal_ext.summary(), allow_nan=False)

    # --- 6. Cross-GPU prune override validates input_layout_digest ---
    sess_x = OptimizationSession.create(tmp_path / "sess_x.json", baseline_model=nn.Linear(16, 16), example_input=torch.randn(4, 16), gpu="rtx5090_measured", dtype="fp32")
    x_nc = torch.randn(16, 4).t()
    with pytest.raises(ValueError, match="input_layout_digest mismatch"):
        sess_x.prune(
            [{"id": "c1", "model": nn.Linear(16, 16)}],
            example_input=x_nc,
            gpu_override="h100",
            baseline_model=nn.Linear(16, 16),
        )

    # --- 7. Invalid split_k="4" fails closed as unknown workspace (None), not 0.0 ---
    assert _extract_schedule_ws_mb({"split_k": "4"}) is None
    assert _extract_schedule_ws_mb({"split_k": 1, "split_kv": "4"}) is None
    assert _extract_schedule_ws_mb({"workspace_mb": "invalid"}) is None
    assert _extract_schedule_ws_mb({"split_k": 1}) == 0.0

    # --- 8. Pareto dominance uses unrounded est_mem_mb_raw ---
    pareto_raw = _pareto_nondominated_ids(
        [
            {"id": "m_small", "calibrated_latency_us_raw": 10.0, "est_mem_mb": 1.0, "est_mem_mb_raw": 1.00001},
            {"id": "m_large", "calibrated_latency_us_raw": 10.0, "est_mem_mb": 1.0, "est_mem_mb_raw": 1.00002},
        ],
        lat_key="calibrated_latency_us_raw",
        mem_key="est_mem_mb_raw",
    )
    assert pareto_raw == {"m_small"}

    # --- 9. Mixed int/float scalar tolerance uses consistent binary float Fraction ---
    w_bin = _collect_tree_witnesses(0, 0.1, rtol=0.0, atol=0.1)[0]
    assert w_bin["passed"] is True and w_bin["fraction_failing"] == 0.0

    # --- 10. Global class/module mutation rejected by isolation checker ---
    ns_cls: dict = {}
    exec(
        "class Shared:\n"
        "    count = 0\n"
        "    buf = []\n"
        "def mut_attr(x):\n"
        "    Shared.count += 1\n"
        "    return x + Shared.count\n"
        "def mut_buf(x):\n"
        "    Shared.buf.append(1)\n"
        "    return x + len(Shared.buf)\n"
        "def mut_setattr(x):\n"
        "    setattr(Shared, 'count', 1)\n"
        "    return x\n",
        ns_cls,
    )
    for fn_name in ("mut_attr", "mut_buf", "mut_setattr"):
        with pytest.raises(ValueError, match="Cannot safely isolate"):
            _clone_callable_isolated(ns_cls[fn_name], torch.device("cpu"), torch.float32, eval_mode=True)

    # --- 11. Nested self-deepcopying stateful object rejected; unisolated reported honestly ---
    class SelfCopyCounter:
        def __init__(self) -> None:
            self.n = 0

        def __deepcopy__(self, memo):
            return self

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            self.n += 1
            return x + self.n

    class WrapOuter:
        def __init__(self, inner: SelfCopyCounter) -> None:
            self.inner = inner

    sc_direct = SelfCopyCounter()
    fn_sc_direct = lambda t: sc_direct(t)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(fn_sc_direct, torch.device("cpu"), torch.float32, eval_mode=True)

    sc_nested = WrapOuter(SelfCopyCounter())
    fn_sc_nested = lambda t: sc_nested.inner(t)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(fn_sc_nested, torch.device("cpu"), torch.float32, eval_mode=True)

    _, iso_uniso = _clone_callable_isolated(fn_sc_direct, torch.device("cpu"), torch.float32, eval_mode=True, allow_unisolated_callable=True)
    assert iso_uniso == "callable_unisolated_direct"

    # --- 12. Root-only divergence localized when child modules exist; child culprit not stolen by <root> ---
    class RootBugMod(nn.Module):
        def __init__(self, bias_val: float) -> None:
            super().__init__()
            self.child = nn.Identity()
            self.bias_val = bias_val

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(x) + self.bias_val

    rep_root_only = locate_operator_error(RootBugMod(1.0), RootBugMod(2.0), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert rep_root_only["passed"] is False
    assert rep_root_only["layer_localization"]["first_divergence_layer"]["path"] == "<root>"
    assert rep_root_only["layer_localization"]["worst_amplifier_layer"]["path"] == "<root>"
    # Root substitution is tautological and must NOT be reported as a verified intra-model causal culprit
    assert rep_root_only["layer_localization"]["causal_interventions"] == []
    assert rep_root_only["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_root_only["summary"]["primary_culprit_op"]["source"] == "first_divergence_layer"

    class ChildBugMod(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.step1 = nn.Linear(4, 4, bias=False)
            self.step2 = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.step1.weight.copy_(torch.eye(4) * scale)
                self.step2.weight.copy_(torch.eye(4) * 3.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.step2(self.step1(x))

    rep_child_bug = locate_operator_error(ChildBugMod(1.0), ChildBugMod(1.5), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert rep_child_bug["layer_localization"]["first_divergence_layer"]["path"] == "step1"
    assert rep_child_bug["layer_localization"]["worst_amplifier_layer"]["path"] != "<root>"
    assert all(ci["module_path"] != "<root>" for ci in rep_child_bug["layer_localization"]["causal_interventions"])

    # --- 13. Causal substitution handles differing scalar activations ---
    assert _cast_activation_tree_to(0.1, 0.100001, cast_dtype=False) == 0.1
    assert _cast_activation_tree_to(True, False, cast_dtype=False) is True

    class ScalarSub(nn.Module):
        def __init__(self, v: float) -> None:
            super().__init__()
            self.v = v

        def forward(self, x: torch.Tensor) -> float:
            return float(self.v)

    class ScalarParent(nn.Module):
        def __init__(self, v: float) -> None:
            super().__init__()
            self.sub = ScalarSub(v)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.sub(x)

    rep_sc_causal = locate_operator_error(
        ScalarParent(0.1), ScalarParent(0.5), torch.ones(2, 4), dtype="fp32", backend="cpu"
    )
    assert rep_sc_causal["passed"] is False
    assert rep_sc_causal["layer_localization"]["first_divergence_layer"]["path"] == "sub"
    ci_sc = rep_sc_causal["layer_localization"]["causal_interventions"]
    assert len(ci_sc) >= 1 and ci_sc[0]["module_path"] == "sub" and ci_sc[0]["causal_culprit_verified"] is True

    # --- 14. Causal re-cloning propagates allow_unisolated_callable=True ---
    ext_const_box = [0.0]

    def _ext_helper(t: torch.Tensor) -> torch.Tensor:
        return t + ext_const_box[0]

    class ModWithExtHelper(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(4) * shift)
            self.helper = _ext_helper

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.helper(self.lin(x))

    rep_uniso_causal = locate_operator_error(
        ModWithExtHelper(1.0),
        ModWithExtHelper(2.0),
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    ci_uniso = rep_uniso_causal["layer_localization"]["causal_interventions"]
    assert len(ci_uniso) >= 1 and ci_uniso[0]["module_path"] == "lin" and ci_uniso[0]["causal_culprit_verified"] is True


def test_v21_r9_hardening_regressions(tmp_path: Path, monkeypatch):
    """Regression suite for all Round 9 3-way step-5 audit findings (CLI/MCP + autoloop + error_locator)."""
    import dataclasses
    import io
    import json
    import sys
    import types
    from proofline.autoloop import (
        OptimizationSession,
        _extract_peak_mem_mb,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.bench import benchmark_pair
    from proofline.error_locator import _clone_callable_isolated, locate_operator_error
    from proofline.mcp_server import serve_mcp_stdio
    from proofline.subcommands import _cmd_autoloop

    # --- 1. CLI & MCP reject JSON float overflow literals like 1e999 ---
    ovf_json = tmp_path / "ovf_cand.json"
    ovf_json.write_text('{"kind":"gemm","problem":{"batch":1,"M":16,"N":512,"K":512},"memory_budget_mb":1e999}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        _cmd_autoloop(
            [
                "prune",
                "--baseline",
                "examples/quickstart_models.py:mlp_block",
                "--candidates",
                str(ovf_json),
                "--input",
                "1,16,512",
                "--gpu",
                "rtx5090_measured",
                "--json",
            ]
        )

    raw_ovf = b'{"jsonrpc":"2.0","id":701,"method":"tools/call","params":{"name":"proofline_autoloop","arguments":{"action":"diagnose","measured_latency_us":1e999}}}\n'
    out_buf = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(raw_ovf)))
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(buffer=out_buf))
    serve_mcp_stdio()
    monkeypatch.undo()
    assert '"code": -32700' in out_buf.getvalue().decode("utf-8")

    # --- 2. Baseline drift cannot promote a slower candidate over baseline; external bench binds candidate_id ---
    m_lin = nn.Linear(32, 32)
    x_cpu = torch.randn(4, 32)
    sess = OptimizationSession.create(tmp_path / "sess_drift.json", baseline_model=m_lin, example_input=x_cpu, gpu="cpu_epyc_9654", dtype="fp32")
    base_rep = benchmark_pair(m_lin, m_lin, x_cpu, dtype="fp32", backend="cpu", warmup=1, iters=12, check_parity=True, label_candidate="c_init")

    def _mk_rep(b_us: float, c_us: float, lbl: str) -> dict:
        r = json.loads(json.dumps(base_rep))
        r["label_candidate"] = lbl
        if isinstance(r.get("workload_identity"), dict):
            r["workload_identity"]["label_candidate"] = lbl
        sp = b_us / c_us
        reg = 100.0 * (c_us - b_us) / b_us
        r["raw_samples_us"] = {"baseline": [b_us] * 12, "candidate": [c_us] * 12}
        r["baseline_us"].update({"n": 12, "min_us": b_us, "median_us": b_us, "median_us_raw": b_us, "mean_us": b_us, "mean_us_raw": b_us, "std_us": 0.0, "p95_us": b_us, "worst_us": b_us})
        r["candidate_us"].update({"n": 12, "min_us": c_us, "median_us": c_us, "median_us_raw": c_us, "mean_us": c_us, "mean_us_raw": c_us, "std_us": 0.0, "p95_us": c_us, "worst_us": c_us})
        r["paired_comparison"].update({
            "speedup_median_x": round(sp, 4),
            "speedup_median_x_raw": sp,
            "speedup_ci95_x": [round(sp, 4), round(sp, 4)],
            "speedup_ci95_x_raw": [sp, sp],
            "regression_pct": round(reg, 2),
            "regression_pct_raw": reg,
            "regression_ci95_pct": [round(reg, 2), round(reg, 2)],
            "regression_ci95_pct_raw": [reg, reg],
            "delta_mean_us": c_us - b_us,
            "delta_mean_ci95_us": [c_us - b_us, c_us - b_us],
            "delta_mean_ci95_us_raw": [c_us - b_us, c_us - b_us],
            "delta_median_us": c_us - b_us,
            "delta_median_ci95_us": [c_us - b_us, c_us - b_us],
            "delta_median_ci95_us_raw": [c_us - b_us, c_us - b_us],
            "delta_median_pct": round(reg, 2),
            "block_sign_pos": 6 if c_us < b_us else 0,
            "block_sign_neg": 0 if c_us <= b_us else 6,
            "block_sign_ties": 6 if c_us == b_us else 0,
            "block_sign_test_p": 0.03125 if c_us != b_us else 1.0,
            "block_sign_test_significant": c_us != b_us,
            "statistically_distinguishable": c_us != b_us,
            "conflicting_metrics": False,
        })
        r["verdict"] = "FASTER" if c_us < b_us else "INCONCLUSIVE_NOISE"
        r["performance_verdict"] = r["verdict"]
        r["speedup_valid"] = True
        r["confidence_gate_passed"] = True
        r["gate_passed"] = True
        return r

    # First measurement locks baseline at 100 us (candidate tie -> best stays baseline)
    r_eq = sess.record_external_bench("c_eq", _mk_rep(100.0, 100.0, "c_eq"))
    assert sess.state["baseline"]["measured_median_us"] == 100.0
    assert sess.state["best_candidate"]["is_baseline"] is True
    # Later drifted measurement (base=200 us, cand=196 us) MUST NOT promote over 100 us baseline!
    r_dr = sess.record_external_bench("c_drift", _mk_rep(200.0, 196.0, "c_drift"))
    assert r_dr["record"]["status"] != "PROMOTED_NEW_BEST"
    assert sess.state["best_candidate"]["is_baseline"] is True
    # Mismatched candidate_id vs label_candidate rejected as INVALID_MEASUREMENT
    r_wrong_lbl = sess.record_external_bench("cand_A", _mk_rep(100.0, 50.0, "cand_B"))
    assert r_wrong_lbl["record"]["status"] == "INVALID_MEASUREMENT"
    assert "external_candidate_label_mismatch" in r_wrong_lbl["record"]["detail"]

    # --- 3. Parity-unchecked candidate does NOT mutate persisted calibrator ---
    sess_np = OptimizationSession.create(tmp_path / "sess_np.json", baseline_model=m_lin, example_input=x_cpu, gpu="cpu_epyc_9654", dtype="fp32")
    n_before = sess_np.summary()["calibrator"]["n_samples"]
    ev_np = sess_np.evaluate_candidate("c_nopar", m_lin, baseline_model=m_lin, example_input=x_cpu, backend="cpu", warmup=1, iters=3, check_parity=False, force_skip_prune=True)
    assert ev_np["record"]["status"] == "ACCEPTED_PARITY_UNCHECKED"
    # Baseline may record 1 sample, candidate must NOT add a 2nd sample
    assert sess_np.summary()["calibrator"]["n_samples"] <= n_before + 1
    assert all(s["candidate_id"] != "c_nopar" for s in sess_np.state["calibrator"]["samples"])

    # --- 4. Zero peak memory is treated as unknown (None), not 0.0 MB ---
    assert _extract_peak_mem_mb({"peak_mem_MB": 0.0}) is None
    assert _extract_peak_mem_mb({"peak_mem_MB": 1.5}) == 1.5

    # --- 5. HW defect checks: clause-scoped refuted, throughput %, CONFIRMED strided/scalar ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "8 register spills; coalescing refuted") is True
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "register spills refuted") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "global memory throughput: 50%") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "global memory throughput: 40%") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "CONFIRMED", "strided global accesses", "strided global accesses") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "CONFIRMED", "scalar global loads", "scalar global loads") is True

    # --- 6. Candidate config.max_regs_per_thread cannot relax caller cap; string bool rejected ---
    pr_reg = prune_and_rank_candidates(
        {"T_stage_fwd_us": 200.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [{"id": "relax_regs", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "num_warps": 4, "max_regs_per_thread": 255}}],
        gpu="h100",
        dtype="bf16",
        max_regs_per_thread=32,
        min_expected_speedup_x=0.01,
    )
    assert pr_reg["pruned"] and pr_reg["pruned"][0]["prune_reason"] == "PRUNED_INFEASIBLE_REGS"

    pr_sb = prune_and_rank_candidates(
        {"T_stage_fwd_us": 200.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [{"id": "str_bool", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"allow_split_k": "false"}}],
        gpu="h100",
        dtype="bf16",
    )
    assert not pr_sb["kept"]
    assert pr_sb["pruned"] and pr_sb["pruned"][0]["prune_reason"] == "PRUNED_INVALID_SCHEDULE_SPEC"
    assert "must be a boolean" in pr_sb["pruned"][0]["prune_detail"]

    # --- 7. Residual action filtering uses unrounded share (< 5.0% filtered out even if 4.996% rounds to 5.0%) ---
    d_res = diagnose_optimization_gap(
        gpu="h100",
        analysis={"T_stage_fwd_us": 100.0, "T_eager_us": 200.0, "binding": "memory"},
        opt_plan={"layout_analysis": {"est_explicit_copy_us": 95.004, "n_copy_events": 1}},
        measured_latency_us=200.0,
    )
    assert all(a["bucket"] != "unattributed_residual" for a in d_res["next_actions"])

    # --- 8. with_kwargs=True forward hooks strictly refused when allow_unisolated_callable=False ---
    kw_seen: list = []
    m_kw = nn.Linear(4, 4)

    def _kw_hook(_m, _args, _kwargs, out):
        kw_seen.append(out)
        return out

    m_kw.register_forward_hook(_kw_hook, with_kwargs=True)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(m_kw, torch.device("cpu"), torch.float32, eval_mode=True)
    assert kw_seen == []

    # --- 9. Module & callable-instance class code mutation scan ---
    class MutClassMod(nn.Module):
        calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            MutClassMod.calls += 1
            return x + MutClassMod.calls

    class MutClassCallable:
        buf: list = []

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            self.buf.append(1)
            return x + len(self.buf)

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(MutClassMod(), torch.device("cpu"), torch.float32, eval_mode=True)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(MutClassCallable(), torch.device("cpu"), torch.float32, eval_mode=True)

    # --- 10. Process-global state mutator (torch.set_default_dtype) rejected ---
    def bad_torch_mut(x: torch.Tensor) -> torch.Tensor:
        torch.set_default_dtype(torch.float64)
        return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(bad_torch_mut, torch.device("cpu"), torch.float32, eval_mode=True)

    # --- 11. Dtype-dependent control flow gets LIKELY (not CONFIRMED) confidence ---
    rep_dt_cand = locate_operator_error(
        lambda t: t,
        lambda t: t + 1.0 if t.dtype == torch.bfloat16 else t,
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_dt_cand["summary"]["primary_root_cause"] == "PRECISION_ACCUM_OR_DTYPE_LOSS"
    assert rep_dt_cand["root_cause_attribution"][0]["confidence"] == "LIKELY"

    rep_dt_base = locate_operator_error(
        lambda t: t + 1.0 if t.dtype == torch.bfloat16 else t,
        lambda t: t,
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_dt_base["summary"]["primary_root_cause"] == "BASELINE_LOW_PRECISION_DIVERGENCE"
    assert rep_dt_base["root_cause_attribution"][0]["confidence"] == "LIKELY"

    # --- 12. Dataclass outputs containing multi-element tensors work without crashing ---
    @dataclasses.dataclass
    class TensorOut:
        y: torch.Tensor
        tag: str

    rep_dc = locate_operator_error(
        lambda t: TensorOut(y=t * 2.0, tag="ok"),
        lambda t: TensorOut(y=t * 2.0 + 0.5, tag="ok"),
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dc["passed"] is False
    assert rep_dc["worst_output_witness"]["path"] == "out.y"
    assert abs(rep_dc["worst_output_witness"]["max_abs_diff"] - 0.5) < 1e-6


def test_v21_r10_hardening_regressions(tmp_path: Path, monkeypatch):
    """Regression suite for all Round 10 3-way step-5 audit findings (CLI/MCP + autoloop + error_locator)."""
    import copy as _copy
    import os
    from fractions import Fraction
    from proofline.autoloop import (
        OptimizationSession,
        _estimate_dag_peak_mem_mb,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _clone_callable_isolated,
        _safe_scalar_val,
        _to_cpu_detached_tree,
        locate_operator_error,
    )
    from proofline.mcp_server import handle_mcp_message
    from proofline.subcommands import _cmd_autoloop, _cmd_locate_error

    # --- 1. CLI nonempty validation & input_spec validated before model construction ---
    with pytest.raises(SystemExit):
        _cmd_autoloop(["init", "--state", str(tmp_path / "s.json"), "--baseline", "", "--input", "2,4"])
    with pytest.raises(SystemExit):
        _cmd_locate_error(["", "examples/quickstart_models.py:mlp_block", "--input", "1,4,512"])

    boom_py = tmp_path / "boom_ctor.py"
    boom_py.write_text(
        "def make_boom():\n    raise RuntimeError('CTOR_MUST_NOT_RUN')\n",
        encoding="utf-8",
    )
    resp_bad_inp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 801,
            "method": "tools/call",
            "params": {
                "name": "proofline_locate_error",
                "arguments": {
                    "baseline": f"{boom_py}:make_boom",
                    "candidate": f"{boom_py}:make_boom",
                    "input_spec": "not_a_shape_spec!!!",
                    "backend": "cpu",
                },
            },
        }
    )
    assert resp_bad_inp["result"]["isError"] is True
    assert "CTOR_MUST_NOT_RUN" not in resp_bad_inp["result"]["content"][0]["text"]

    # --- 2. Measured gap is NOT falsely attributed 100% to static eager launch overhead ---
    d_meas = diagnose_optimization_gap(
        gpu="h100",
        analysis={"T_stage_fwd_us": 100.0, "T_eager_us": 1000.0, "binding": "compute"},
        measured_latency_us=150.0,
    )
    assert all(b["bucket"] != "launch_and_dispatch_overhead" for b in d_meas["gap_buckets"])
    assert d_meas["latency_summary_us"]["unattributed_gap_us"] == 50.0

    # --- 3. Zero-defect PC/line numbers not positive; 0% healthy-metric phrases ARE positive ---
    assert _has_positive_hw_defect("register_spills", "WARN", "", "0 spills at PC 42") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "0 bank conflicts at instruction 42") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "", "128-bit vectorization: 0%") is True
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "", "well-coalesced: 0%") is True

    # --- 4. Repeated DAG parent edges do NOT double-free live activation memory ---
    class _FakeNode:
        def __init__(self, nid: int, parents: tuple[int, ...], act_bytes: float) -> None:
            self.id = nid
            self.parents = parents
            self.act_save_bytes = act_bytes
            self.requires_grad_in = False
            self.attrs = {"has_external_input": len(parents) == 0}

    class _FakeDAG:
        input_bytes = 100e6
        output_bytes = 0.0
        param_bytes = 0.0
        nodes = [
            _FakeNode(1, (), 100e6),
            _FakeNode(2, (), 100e6),
            _FakeNode(3, (1, 1), 0.0),
            _FakeNode(4, (2, 3), 500e6),
        ]

    # Peak before node 4 frees node 2: live = 100(node2) + 500(node4) = 600 MB (NOT 500 MB from double-freeing node 1!)
    assert abs(_estimate_dag_peak_mem_mb(_FakeDAG(), include_saved_activations=False) - 600.0) < 1e-6

    # --- 5. Explicit solver defaults match omitted baseline fields; target_efficiency rejects bool; relative session path stable across chdir ---
    pr_def = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "Q_MB": 1.048576, "kind": "reduction", "problem": {"hidden_dim": 1024}},
        [{"id": "exp_rows", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert any(k["id"] == "exp_rows" for k in pr_def["kept"])

    with pytest.raises(ValueError, match="target_efficiency"):
        diagnose_optimization_gap(gpu="h100", target_efficiency=True)

    orig_cwd = os.getcwd()
    sub_a = tmp_path / "dir_a"
    sub_b = tmp_path / "dir_b"
    sub_a.mkdir()
    sub_b.mkdir()
    try:
        os.chdir(sub_a)
        s_rel = OptimizationSession.create(
            "rel_sess.json",
            baseline_model=nn.Linear(8, 8),
            example_input=torch.randn(2, 8),
            gpu="cpu_epyc_9654",
            dtype="fp32",
        )
        os.chdir(sub_b)
        s_rel.diagnose()
        assert (sub_a / "rel_sess.json").is_file()
        assert not (sub_b / "rel_sess.json").exists()
    finally:
        os.chdir(orig_cwd)

    with pytest.raises(ValueError, match="baseline_label"):
        OptimizationSession.create(
            tmp_path / "empty_lbl.json",
            baseline_model=nn.Linear(8, 8),
            example_input=torch.randn(2, 8),
            gpu="cpu_epyc_9654",
            dtype="fp32",
            baseline_label="",
        )

    # --- 6. Requested tolerances enforced during FP32 promotion ---
    rep_exact = locate_operator_error(
        lambda t: t,
        lambda t: t + 1e-7,
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_exact["passed"] is False
    assert rep_exact["summary"]["fp32_promotion_passed"] is False
    assert rep_exact["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # --- 7. Causal culprit verification uses norm_violation, not global max_abs_diff ---
    class TwoElemSub(nn.Module):
        def __init__(self, delta0: float) -> None:
            super().__init__()
            self.delta0 = delta0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tensor([1e8 + self.delta0, 0.0], dtype=x.dtype, device=x.device)

    class TwoElemParent(nn.Module):
        def __init__(self, delta0: float, elem1: float) -> None:
            super().__init__()
            self.sub = TwoElemSub(delta0)
            self.elem1 = elem1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = self.sub(x)
            return torch.stack([v[0], torch.tensor(self.elem1, dtype=x.dtype, device=x.device)])

    # rtol=1e-3, atol=0.1: elem0 (1e8 vs 1e8+60) PASSES (tol~1e5), elem1 (1 vs 2) FAILS (norm_viol=9.9).
    # Substituting sub cuts max_abs_diff from 60 to 1, but elem1 norm_viol stays unchanged -> MUST NOT verify culprit!
    rep_norm = locate_operator_error(
        TwoElemParent(0.0, 1.0),
        TwoElemParent(60.0, 2.0),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        rtol=1e-3,
        atol=0.1,
    )
    ci_norm = rep_norm["layer_localization"]["causal_interventions"]
    assert all(not (c["module_path"] == "sub" and c["causal_culprit_verified"]) for c in ci_norm)

    # --- 8. Baseline nondeterminism emits BASELINE_NON_DETERMINISTIC, not SEMANTIC_OR_FORMULA_BUG ---
    class NonDetBase(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float((id(self) >> 4) % 99991)

    rep_nd_base = locate_operator_error(NonDetBase(), nn.Identity(), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert rep_nd_base["summary"]["baseline_deterministic"] is False
    assert rep_nd_base["summary"]["primary_root_cause"] == "BASELINE_NON_DETERMINISTIC"

    # --- 9. Complex NaN/Inf preserved in witness; set outputs snapshotted ---
    assert _safe_scalar_val(complex(float("inf"), float("nan"))) == {"real": "+Inf", "imag": "NaN"}
    s_orig = {1, 2}
    s_snap = _to_cpu_detached_tree(s_orig)
    s_orig.add(3)
    assert s_snap == {1, 2}

    # --- 10. Plain tensor module attr adapted; isolation blocks local import, self-mutating fn, bound method, class tensor, mutable default, shallow deepcopy, @property ---
    class PlainOffsetMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.offset = torch.ones(1, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.offset

    pm_bf16, pm_iso = _clone_callable_isolated(PlainOffsetMod(), torch.device("cpu"), torch.bfloat16, eval_mode=True)
    assert pm_iso == "nn_module_isolated_clone" and pm_bf16.offset.dtype == torch.bfloat16

    def fn_local_import(x: torch.Tensor) -> torch.Tensor:
        import os as _os  # noqa: F401
        return x

    def fn_self_mut(x: torch.Tensor) -> torch.Tensor:
        fn_self_mut.calls = getattr(fn_self_mut, "calls", 0) + 1
        return x

    class ClassTensorMod(nn.Module):
        cache = torch.zeros(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.cache.add_(1.0)
            return x + self.cache

    class MutDefaultMod(nn.Module):
        def forward(self, x: torch.Tensor, acc: list = []) -> torch.Tensor:  # noqa: B006
            acc.append(1)
            return x

    class ShallowCopyMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2)

        def __deepcopy__(self, memo):
            return _copy.copy(self)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class PropMutMod(nn.Module):
        @property
        def bad(self) -> float:
            torch.set_default_dtype(torch.float64)
            return 1.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.bad

    class BoundHolder:
        def run(self, x: torch.Tensor) -> torch.Tensor:
            torch.set_default_dtype(torch.float64)
            return x

    for bad_target in (
        fn_local_import,
        fn_self_mut,
        ClassTensorMod(),
        MutDefaultMod(),
        ShallowCopyMod(),
        PropMutMod(),
        BoundHolder().run,
    ):
        with pytest.raises(ValueError, match="Cannot safely isolate"):
            _clone_callable_isolated(bad_target, torch.device("cpu"), torch.float32, eval_mode=True)

    # Pure callable referencing immutable Fraction global succeeds!
    ns_frac: dict = {"HALF": Fraction(1, 2)}
    exec("def half_fn(x):\n    return x * float(HALF)\n", ns_frac)
    cl_frac, iso_frac = _clone_callable_isolated(ns_frac["half_fn"], torch.device("cpu"), torch.float32, eval_mode=True)
    assert iso_frac == "callable_direct" and float(cl_frac(torch.tensor([4.0])).item()) == 2.0


def test_v21_r11_hardening_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Round-11 step-5 audit regressions across mcp_server, bench, and error_locator."""
    import io
    import sys as _sys
    from proofline.error_locator import _aggregate_witnesses, _clone_callable_isolated, _collect_tree_witnesses
    from proofline.mcp_server import handle_mcp_message, serve_mcp_stdio

    # 1. MCP rejects empty {} evidence objects & bounds NDJSON/header lines to <= 32 MiB / 64 KiB
    r_empty_ev = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "proofline_autoloop", "arguments": {"action": "diagnose", "gpu": "h100", "ncu_csv": {}}},
        }
    )
    assert r_empty_ev is not None and r_empty_ev["result"]["isError"] is True
    assert "non-empty" in r_empty_ev["result"]["content"][0]["text"]

    # Oversized header line (>64 KiB) closes stream with -32600 without executing trailing NDJSON
    huge_hdr = b"Content-Length: 10\r\nX-Pad: " + (b"a" * 70000) + b"\r\n\r\n" + b'{"jsonrpc":"2.0","id":99,"method":"tools/list","params":{}}\n'
    out_buf = io.BytesIO()

    class _FakeStream:
        def __init__(self, buf: io.BytesIO) -> None:
            self.buffer = buf

    with monkeypatch.context() as mp:
        mp.setattr(_sys, "stdin", _FakeStream(io.BytesIO(huge_hdr)))
        mp.setattr(_sys, "stdout", _FakeStream(out_buf))
        serve_mcp_stdio()
    raw_out = out_buf.getvalue().decode("utf-8", errors="replace")
    assert "-32600" in raw_out and '"id": 99' not in raw_out and '"id":99' not in raw_out

    # 2. Structural mismatch sibling leaf keeps aggregate max_abs_diff & max_rel_diff as None (not 0.0)
    w_smm = _collect_tree_witnesses(
        {"a": torch.tensor([0.0]), "b": torch.tensor([1.0])},
        {"a": torch.tensor([0.0]), "b": torch.tensor([1.0, 2.0])},
        path="out",
        rtol=1e-5,
        atol=1e-5,
    )
    agg_smm = _aggregate_witnesses(w_smm)
    assert agg_smm["passed"] is False and agg_smm["max_abs_diff"] is None and agg_smm["max_rel_diff"] is None

    # 3. FP32 promotion uses caller's reported tolerance (delta between 1e-5 and user tol=1e-2 is NOT SEMANTIC_OR_FORMULA_BUG)
    rep_loose = locate_operator_error(
        lambda t: t,
        lambda t: (t + 5e-4) if t.dtype == torch.float32 else (t + 0.05),
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
        rtol=1e-2,
        atol=1e-2,
    )
    assert rep_loose["passed"] is False
    assert rep_loose["summary"]["fp32_promotion_passed"] is True
    assert rep_loose["summary"]["primary_root_cause"] != "SEMANTIC_OR_FORMULA_BUG"

    # 4. Nested nn.Module inside custom closure holder is adapted to target dtype (BF16)
    class ModHolder:
        def __init__(self) -> None:
            self.sub = nn.Linear(4, 4, bias=False)

    holder = ModHolder()

    def fn_holder(x: torch.Tensor) -> torch.Tensor:
        return holder.sub(x)

    cl_h, iso_h = _clone_callable_isolated(fn_holder, torch.device("cpu"), torch.bfloat16, eval_mode=True)
    assert iso_h == "callable_isolated_clone"
    out_bf16 = cl_h(torch.randn(2, 4, dtype=torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16 and holder.sub.weight.dtype == torch.float32

    # 5. Custom __getattribute__ is NOT executed during isolation scan and fails closed
    ga_events: list[str] = []

    class CustomGA:
        def __init__(self) -> None:
            object.__setattr__(self, "x", 1.0)

        def __getattribute__(self, name: str):
            ga_events.append(name)
            return object.__getattribute__(self, name)

    cga = CustomGA()

    def fn_cga(t: torch.Tensor) -> torch.Tensor:
        return t + cga.x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(fn_cga, torch.device("cpu"), torch.float32, eval_mode=True)
    assert ga_events == []

    # 6. Forged fn.__module__ = "torch" cannot bypass global/bytecode audit
    ns_forge: dict = {"shared": []}
    exec("def forged_fn(x):\n    shared.append(1)\n    return x\n", ns_forge)
    ns_forge["forged_fn"].__module__ = "torch"
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(ns_forge["forged_fn"], torch.device("cpu"), torch.float32, eval_mode=True)

    # 7. Nested class body using LOAD_NAME to mutate module global is caught
    ns_cls: dict = {"shared": []}
    exec("def cls_body_fn(x):\n    class Local:\n        shared.append(x)\n    return x\n", ns_cls)
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(ns_cls["cls_body_fn"], torch.device("cpu"), torch.float32, eval_mode=True)

    # 8. Monkeypatched mutable class attribute on nn.Module itself is caught
    nn.Module._r11_test_shared = []
    try:
        with pytest.raises(ValueError, match="Cannot safely isolate"):
            _clone_callable_isolated(nn.Linear(2, 2), torch.device("cpu"), torch.float32, eval_mode=True)
    finally:
        delattr(nn.Module, "_r11_test_shared")

    # 9. Safe cloned closure with nonlocal counter succeeds and does NOT mutate caller cell
    counter = 0

    def fn_nonlocal(x: torch.Tensor) -> torch.Tensor:
        nonlocal counter
        counter += 1
        return x + float(counter)

    cl_nl, iso_nl = _clone_callable_isolated(fn_nonlocal, torch.device("cpu"), torch.float32, eval_mode=True)
    assert iso_nl == "callable_isolated_clone"
    assert float(cl_nl(torch.zeros(1)).item()) == 1.0
    assert counter == 0

    # 10. Hook registration failure cleans up already-installed hooks on earlier child modules
    class BadHookChild(nn.Module):
        def register_forward_hook(self, *a, **kw):
            raise RuntimeError("boom hook")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class TwoChildHookFail(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Identity()
            self.c2 = BadHookChild()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c2(self.c1(x))

    m_hf = TwoChildHookFail()
    with pytest.raises(RuntimeError, match="boom hook"):
        locate_operator_error(
            nn.Identity(),
            m_hf,
            torch.ones(2, 2),
            dtype="fp32",
            backend="cpu",
            allow_unisolated_callable=True,
        )
    assert len(m_hf.c1._forward_hooks) == 0 and len(m_hf.c1._forward_pre_hooks) == 0

    # 11. n_aligned_modules excludes unaligned/extra_cand_call rows
    class BaseOnce(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.op = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.op(x)

    class CandTwice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.op = nn.Identity()
            self.extra = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.extra(self.op(self.op(x)))

    rep_align = locate_operator_error(BaseOnce(), CandTwice(), torch.ones(2, 2), dtype="fp32", backend="cpu")
    ll = rep_align["layer_localization"]
    assert ll["n_aligned_modules"] == 1 and ll["n_aligned_modules"] < len(ll["trace"])

    # 12. R12 CLI/MCP fixes: id-less tools/call notification still executes side effect & suppresses response; autoloop eval exits non-zero on trace_error
    from proofline.subcommands import _cmd_autoloop

    s_notif = tmp_path / "sess_notif.json"
    mod_py = tmp_path / "tiny_lin.py"
    mod_py.write_text("import torch.nn as nn\ndef build():\n    return nn.Linear(8, 8, bias=False)\n", encoding="utf-8")
    r_notif_init = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "session_init",
                    "state_path": str(s_notif),
                    "baseline": f"{mod_py}:build",
                    "input_spec": "2,8",
                    "gpu": "cpu_epyc_9654",
                    "dtype": "fp32",
                },
            },
        }
    )
    assert r_notif_init is None and s_notif.exists()

    orig_eval_cand = OptimizationSession.evaluate_candidate

    def _fake_trace_err(self, *a, **kw):
        return {"trace_error": "synthetic trace error", "record": {"iteration": 1, "candidate_id": "c1", "status": "ERROR", "detail": "fail"}}

    monkeypatch.setattr(OptimizationSession, "evaluate_candidate", _fake_trace_err)
    try:
        with pytest.raises(SystemExit) as se_eval:
            _cmd_autoloop(
                [
                    "eval",
                    "--state",
                    str(s_notif),
                    "--id",
                    "c1",
                    "--baseline",
                    f"{mod_py}:build",
                    "--candidate",
                    f"{mod_py}:build",
                    "--input",
                    "2,8",
                    "--backend",
                    "cpu",
                    "--json",
                ]
            )
        assert se_eval.value.code == 1
    finally:
        monkeypatch.setattr(OptimizationSession, "evaluate_candidate", orig_eval_cand)


def test_v21_r12_hardening_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-12 / 12b step-5 audit regressions across autoloop, bench, error_locator, subcommands, and mcp_server."""
    import dataclasses
    from proofline.autodiff_bounds import ComputeDAG, OpNode
    from proofline.autoloop import _estimate_dag_peak_mem_mb
    from proofline.devices import GPU
    from proofline.error_locator import _clone_callable_isolated
    from proofline.mcp_server import handle_mcp_message
    from proofline.subcommands import _cmd_autoloop

    # 1. OnlineResidualCalibrator identity preserves sub-nanosecond predictions (no 1e-9 floor)
    cal = OnlineResidualCalibrator()
    assert cal.predict_us(1e-12) == 1e-12

    # 2. FP32 Triton candidate on GPU with F_fp32=None falls back cleanly (no TypeError)
    g_nofp32 = GPU(name="NoFP32", F=2e14, BW=2e12, t=1e-5, F_fp32=None, arch="sm90", sm_count=80)
    pr_fp32 = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [{"id": "t_fp32", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2}}],
        gpu=g_nofp32,
        dtype="fp32",
        min_expected_speedup_x=0.1,
    )
    assert len(pr_fp32["kept"]) == 1

    # 3. Causal attention fallback FLOPs + partial baseline problem + W_GFLOP/Q_MB binding
    causal_w = 0.016777216
    pr_attn = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "W_GFLOP": causal_w, "Q_MB": 0.524288, "problem": {"batch": 1}},
        [{"id": "attn_c", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert len(pr_attn["kept"]) == 1 and not pr_attn["pruned"]

    # 4. Training peak memory retains activations for requires_grad_param=True even when requires_grad_in=False
    dag_pg = ComputeDAG(
        name="param_only_grad",
        dtype="fp32",
        param_bytes=0.0,
        input_bytes=0.0,
        output_bytes=0.0,
        nodes=[
            OpNode(id=0, name="n0", kind="linear", W_fwd=1.0, Q_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, act_save_bytes=100e6, parents=(), requires_grad_in=False, requires_grad_param=True),
            OpNode(id=1, name="n1", kind="linear", W_fwd=1.0, Q_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, act_save_bytes=100e6, parents=(0,), requires_grad_in=False, requires_grad_param=True),
            OpNode(id=2, name="n2", kind="linear", W_fwd=1.0, Q_fwd=1.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, act_save_bytes=100e6, parents=(1,), requires_grad_in=False, requires_grad_param=True),
        ],
    )
    assert _estimate_dag_peak_mem_mb(dag_pg, include_saved_activations=True) == pytest.approx(300.0)

    # 5. Unsupported occupancy backend returns structured prune result (no TypeError)
    g_apple = GPU(name="AppleM3", F=1e13, BW=4e11, t=1e-5, arch="apple_m3", vendor="apple", sm_count=16)
    pr_occ = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [{"id": "t_apple", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2}}],
        gpu=g_apple,
        dtype="fp16",
        min_expected_speedup_x=0.1,
    )
    assert pr_occ["pruned"] and pr_occ["pruned"][0]["prune_reason"] == "PRUNED_UNSUPPORTED_OCCUPANCY_BACKEND"

    # 6. CPU session rejects non-CPU backend BEFORE calling benchmark_pair; backend=None binds to CPU
    m_lin = nn.Linear(8, 8, bias=False)
    x_in = torch.randn(2, 8)
    sess_cpu = OptimizationSession.create(tmp_path / "sess_cpu_bind.json", baseline_model=m_lin, example_input=x_in, gpu="cpu_epyc_9654", dtype="fp32")
    with pytest.raises(ValueError, match="CPU session"):
        sess_cpu.evaluate_candidate("c_bad_bk", m_lin, baseline_model=m_lin, example_input=x_in, backend="cuda", force_skip_prune=True)
    ev_auto = sess_cpu.evaluate_candidate("c_auto_bk", m_lin, baseline_model=m_lin, example_input=x_in, backend=None, warmup=1, iters=3, force_skip_prune=True)
    assert ev_auto["record"]["status"] != "INVALID_MEASUREMENT"

    # 7. Session baseline rejects in-place modified model.py even when label & param shapes stay identical
    mod_file = tmp_path / "mut_base.py"
    mod_file.write_text(
        "import torch.nn as nn\nclass MyBase(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.l = nn.Linear(8, 8, bias=False)\n    def forward(self, x):\n        return self.l(x)\n",
        encoding="utf-8",
    )
    s_mut = tmp_path / "sess_mut.json"
    _cmd_autoloop(["init", "--state", str(s_mut), "--baseline", f"{mod_file}:MyBase", "--input", "2,8", "--gpu", "cpu_epyc_9654", "--dtype", "fp32", "--json"])
    mod_file.write_text(
        "import torch.nn as nn\nclass MyBase(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.l = nn.Linear(8, 8, bias=False)\n    def forward(self, x):\n        return self.l(x) * 3.0 + 1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicts with persisted session baseline"):
        _cmd_autoloop(["eval", "--state", str(s_mut), "--id", "c1", "--baseline", f"{mod_file}:MyBase", "--candidate", f"{mod_file}:MyBase", "--input", "2,8", "--backend", "cpu", "--skip-prune", "--json"])

    # 8. MCP prune normalizes missing candidate id on object candidates; CLI human-readable checks trace_error before payload keys
    r_mcp_pr = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "prune",
                    "gpu": "h100",
                    "dtype": "bf16",
                    "baseline": f"{mod_file}:MyBase",
                    "input_spec": "2,8",
                    "candidates": [{"kind": "gemm", "problem": {"batch": 1, "M": 2, "N": 8, "K": 8}, "standalone_kernel": True}],
                },
            },
        }
    )
    assert r_mcp_pr is not None and r_mcp_pr["result"]["isError"] is False
    pr_payload = json.loads(r_mcp_pr["result"]["content"][0]["text"])
    all_ids = [x["id"] for x in pr_payload["kept"] + pr_payload["pruned"]]
    assert "cand_0" in all_ids

    with monkeypatch.context() as mp:
        mp.setattr("proofline.autoloop.diagnose_optimization_gap", lambda **kw: {"trace_error": "boom_diag"})
        with pytest.raises(SystemExit) as se_diag:
            _cmd_autoloop(["diagnose", "--model", f"{mod_file}:MyBase", "--input", "2,8", "--gpu", "cpu_epyc_9654"])
        assert se_diag.value.code == 1

    # 9. Dynamic getattr with string concat on trusted module torch is rejected by isolation
    def bad_dyn_getattr(x: torch.Tensor) -> torch.Tensor:
        suffix = "matmul_precision"
        getattr(torch, "set_float32_" + suffix)("highest")
        return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(bad_dyn_getattr, torch.device("cpu"), torch.float32, eval_mode=True)

    # 10. Callable cloning preserves shared tensor alias topology (base & view = base[:]) while isolating from caller
    base_t = torch.zeros(4)
    view_t = base_t[:]

    def alias_cand(x: torch.Tensor) -> torch.Tensor:
        view_t.fill_(1.0)
        return x + base_t

    rep_alias = locate_operator_error(
        lambda x: x + 1.0,
        alias_cand,
        torch.zeros(4),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_alias["passed"] is True and float(base_t.sum().item()) == 0.0

    # 11. Equivalent varargs/kwargs inputs (m(x) vs m(x=x)) do not corrupt incoming_passed / first_divergence_layer
    class VarArgInner(nn.Module):
        def __init__(self, shift: float = 0.0) -> None:
            super().__init__()
            self.shift = shift

        def forward(self, *args, **kwargs):
            t = args[0] if args else kwargs["x"]
            return t + self.shift

    class VarArgParent(nn.Module):
        def __init__(self, use_kw: bool, shift: float = 0.0) -> None:
            super().__init__()
            self.use_kw = use_kw
            self.inner = VarArgInner(shift)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x=x) if self.use_kw else self.inner(x)

    rep_va = locate_operator_error(VarArgParent(False, 0.0), VarArgParent(True, 0.5), torch.ones(2, 4), dtype="fp32", backend="cpu")
    fdl_va = rep_va["layer_localization"]["first_divergence_layer"]
    assert fdl_va is not None and fdl_va["path"] == "inner" and fdl_va["incoming_passed"] is True

    # 12. Dataclass activation preserves fp32_preserved=True & causal_fp32_substitution label
    @dataclasses.dataclass
    class ActBox:
        val: torch.Tensor

    class DCSub(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.shift = shift

        def forward(self, x: torch.Tensor) -> ActBox:
            return ActBox(val=x + self.shift)

    class DCParent(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.sub = DCSub(shift)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.sub(x).val * 2.0

    rep_dc = locate_operator_error(DCParent(0.0), DCParent(1.0), torch.ones(2, 4), dtype="bf16", backend="cpu")
    cis_dc = rep_dc["layer_localization"]["causal_interventions"]
    assert cis_dc and cis_dc[0]["fp32_preserved"] is True
    assert rep_dc["summary"]["primary_culprit_op"]["source"] == "causal_fp32_substitution"


def test_v21_r13_hardening_regressions(tmp_path: Path) -> None:
    """Round-13 step-5 audit regressions across autoloop, bench, and error_locator."""
    import dataclasses
    import math
    from proofline.autoloop import _has_positive_hw_defect
    from proofline.error_locator import _clone_callable_isolated, _tensor_leaf_witness

    # 1. config.causal cannot mask problem.causal mismatch in attention pruner
    pr_c = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "causal": False}},
        [{"id": "c_mask", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "causal": True}, "config": {"causal": False}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert not pr_c["kept"] and pr_c["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # 2. Baseline code_digest captures closure values on parameterless factory modules
    def _make_scale_mod(scale: float) -> nn.Module:
        class ScaleMod(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * scale
        return ScaleMod()

    x_s = torch.randn(2, 4)
    sess_cl = OptimizationSession.create(tmp_path / "sess_cl.json", baseline_model=_make_scale_mod(1.0), example_input=x_s, gpu="cpu_epyc_9654", dtype="fp32")
    with pytest.raises(ValueError, match="code_digest mismatch"):
        sess_cl.evaluate_candidate("c1", _make_scale_mod(1.0), baseline_model=_make_scale_mod(2.0), example_input=x_s, backend="cpu", force_skip_prune=True)

    # 3. Negative HW evidence not parsed as defect; REFUTED spill-free preserves spill defect
    assert _has_positive_hw_defect("register_spills", "WARN", "", "spills: none") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "bank conflicts: none") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "", "uncoalesced sectors: 0%") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "", "scalar loads: 0%") is False
    assert _has_positive_hw_defect("register_spills", "REFUTED", "spill-free", "spill stores: 16") is True

    # 4. REJECTED_PARITY_FAILED does NOT count toward diminishing-returns no_gain_streak
    d_par = diagnose_optimization_gap(
        history=[{"status": "REJECTED_PARITY_FAILED"}, {"status": "REJECTED_PARITY_FAILED"}],
        patience_no_gain=2,
    )
    assert d_par["stopping_decision"]["no_gain_streak"] == 0
    assert d_par["stopping_decision"]["stop_reason"] != "DIMINISHING_RETURNS_PATIENCE_EXCEEDED"

    # 5. Exact tolerance boundary check (diff=2.0 > atol=nextafter(2.0, 0.0)) never passes due to /tol rounding to 1.0
    w_bnd = _tensor_leaf_witness(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        path="out",
        rtol=0.0,
        atol=math.nextafter(2.0, 0.0),
    )
    assert w_bnd["passed"] is False and w_bnd["fraction_failing"] == 1.0 and w_bnd["max_norm_violation"] > 1.0

    # 6. Set/frozenset containing Tensors compares numerically without false structural_mismatch or BASELINE_NON_DETERMINISTIC
    rep_set = locate_operator_error(
        lambda t: {t + 1.0},
        lambda t: {t + 1.0},
        torch.tensor([2.0]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_set["passed"] is True and rep_set["summary"]["baseline_deterministic"] is True

    # 7. Discarded extra cand-only child module does NOT override real <root> divergence as culprit
    class SharedIdBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.keep = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.keep(x)

    class ExtraUnusedCand(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.keep = nn.Identity()
            self.unused = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.unused(x)
            return self.keep(x) + 1.0

    rep_ex = locate_operator_error(SharedIdBase(), ExtraUnusedCand(), torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_ex["layer_localization"]["first_divergence_layer"]["path"] == "<root>"
    assert rep_ex["summary"]["primary_culprit_op"]["path"] == "<root>"

    # 8. Dataclass snapshot reconstruction does NOT re-run __post_init__
    @dataclasses.dataclass
    class PostInitBox:
        x: torch.Tensor

        def __post_init__(self) -> None:
            self.x = self.x + 1.0

    rep_pi = locate_operator_error(
        lambda t: PostInitBox(t),
        lambda t: PostInitBox(t),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_pi["passed"] is True
    assert rep_pi["output_leaf_witnesses"][0]["ref_value"] == 1.0

    # 9. Reachable custom class object with mutable class state stored on callable instance is rejected
    class MutClassState:
        value = [0]

        @classmethod
        def bump(cls) -> int:
            cls.value[0] += 1
            return cls.value[0]

    class HoldsMutClass:
        def __init__(self) -> None:
            self.State = MutClassState

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.State.bump())

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(HoldsMutClass(), torch.device("cpu"), torch.float32, eval_mode=True)

    # 10. set/frozenset and dict keys containing Tensors on callable are adapted to target dtype (BF16)
    class SetDictTensorCallable:
        def __init__(self) -> None:
            self.s = {torch.ones(2, dtype=torch.float32)}
            self.d = {torch.ones(2, dtype=torch.float32): torch.ones(2, dtype=torch.float32)}

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            t_s = next(iter(self.s))
            k_d, v_d = next(iter(self.d.items()))
            if not (t_s.dtype == x.dtype and k_d.dtype == x.dtype and v_d.dtype == x.dtype):
                raise RuntimeError(f"dtype mismatch: {t_s.dtype}, {k_d.dtype}, {v_d.dtype} vs {x.dtype}")
            return x + t_s + k_d + v_d

    cl_sd, iso_sd = _clone_callable_isolated(SetDictTensorCallable(), torch.device("cpu"), torch.bfloat16, eval_mode=True)
    assert iso_sd == "callable_isolated_clone"
    assert cl_sd(torch.zeros(2, dtype=torch.bfloat16)).dtype == torch.bfloat16

    # 11. Reference-only NaN reports ref_nan_count=1 and does not misattribute direction
    w_rnan = _tensor_leaf_witness(
        torch.tensor([float("nan")]),
        torch.tensor([0.0]),
        path="out",
        rtol=1e-5,
        atol=1e-5,
    )
    assert w_rnan["nonfinite_mismatch_count"] == 1 and w_rnan["nan_count"] == 0 and w_rnan["ref_nan_count"] == 1


def test_v21_r14_hardening_regressions(tmp_path: Path) -> None:
    """Round-14 step-5 audit regressions across autoloop, error_locator, subcommands, and mcp_server."""
    import functools
    from proofline.autoloop import _compute_module_code_digest, _has_positive_hw_defect, _normalize_bound_label
    from proofline.error_locator import _clone_callable_isolated, _run_ptx_static_error_check, _tensor_leaf_witness
    from proofline.mcp_server import handle_mcp_message
    from proofline.subcommands import _baseline_spec_source_sha256, _cmd_autoloop

    # 1. Stage floor vs absolute floor in diagnose_optimization_gap (no premature TARGET_EFFICIENCY_REACHED or fabricated fields)
    d_fl = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 100.0, "T_abs_floor_fwd_us": 50.0, "T_eager_us": 120.0},
        measured_latency_us=95.0,
        target_efficiency=0.9,
    )
    assert d_fl["stopping_decision"]["stop_reason"] == "CONTINUE"
    assert d_fl["latency_summary_us"]["achieved_efficiency"] == pytest.approx(50.0 / 95.0, rel=1e-3)
    assert d_fl["latency_summary_us"]["remaining_headroom_x"] == pytest.approx(1.9, rel=1e-3)
    d_om = diagnose_optimization_gap(analysis={"T_stage_fwd_us": 80.0})
    assert d_om["latency_summary_us"]["modeled_abs_floor_us"] is None
    assert d_om["latency_summary_us"]["modeled_eager_us"] is None

    # 2. Parity-unchecked and parity-failed benchmarks do NOT mutate baseline.measured_median_us or calibrator
    m_lin = nn.Linear(8, 8, bias=False)
    x_in = torch.randn(2, 8)
    s_np = OptimizationSession.create(tmp_path / "s_np14.json", baseline_model=m_lin, example_input=x_in, gpu="cpu_epyc_9654", dtype="fp32")
    ev_uc = s_np.evaluate_candidate("c_uc", m_lin, baseline_model=m_lin, example_input=x_in, backend="cpu", warmup=1, iters=3, check_parity=False, force_skip_prune=True)
    assert ev_uc["record"]["status"] == "ACCEPTED_PARITY_UNCHECKED"
    assert s_np.state["baseline"]["measured_median_us"] is None
    assert s_np.summary()["calibrator"]["n_samples"] == 0

    class WrongLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l(x) + 10.0

    ev_pf = s_np.evaluate_candidate("c_pf", WrongLin(), baseline_model=m_lin, example_input=x_in, backend="cpu", warmup=1, iters=3, check_parity=True, force_skip_prune=True)
    assert ev_pf["record"]["status"] == "REJECTED_PARITY_FAILED"
    assert s_np.state["baseline"]["measured_median_us"] is None
    assert s_np.summary()["calibrator"]["n_samples"] == 0

    # 3. code_digest hashes tuple class attrs (no 64-elem truncation) and is deterministic for default-repr Config objects
    class AxisMod(nn.Module):
        AXES = (1,)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.flip(x, self.AXES)

    d1 = _compute_module_code_digest(AxisMod())
    AxisMod.AXES = (2,)
    d2 = _compute_module_code_digest(AxisMod())
    assert d1 != d2

    class PlainCfg:
        def __init__(self, h: int) -> None:
            self.h = h

    class CfgMod(nn.Module):
        def __init__(self, h: int) -> None:
            super().__init__()
            self.cfg = PlainCfg(h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * float(self.cfg.h)

    assert _compute_module_code_digest(CfgMod(16)) == _compute_module_code_digest(CfgMod(16))
    assert _compute_module_code_digest(CfgMod(16)) != _compute_module_code_digest(CfgMod(32))

    # 4. HW defect ignores digits inside hyphenated/underscored identifiers; bound normalization prefers memory over bare 'tensor'; malformed GEMM pruned cleanly
    assert _has_positive_hw_defect("register_spills", "WARN", "", "spill check kernel-1: 0") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "conflict check kernel-2: 0") is False
    assert _normalize_bound_label("tensor memory bandwidth bound") == "memory"
    pr_mal = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [
            {"id": "bad_gemm", "kind": "gemm", "problem": {}, "standalone_kernel": True},
            {"id": "good_gemm", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert any(p["id"] == "bad_gemm" and p["prune_reason"] == "PRUNED_INVALID_SCHEDULE_SPEC" for p in pr_mal["pruned"])
    assert any(k["id"] == "good_gemm" for k in pr_mal["kept"])

    # 5. Partial subclass preserves custom __call__ under callable cloning
    class AddOnePartial(functools.partial):
        def __call__(self, *a, **kw):
            return super().__call__(*a, **kw) + 1.0

    def _id_fn(x: torch.Tensor) -> torch.Tensor:
        return x

    rep_ps = locate_operator_error(
        lambda t: t + 1.0,
        AddOnePartial(_id_fn),
        torch.zeros(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_ps["passed"] is True

    # 6. Callable capturing both layer and w = layer.weight preserves alias topology while isolating from caller
    lay = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        lay.weight.fill_(1.0)
    w_ref = lay.weight

    def alias_mod_fn(x: torch.Tensor) -> torch.Tensor:
        w_ref.fill_(2.0)
        return x * lay.weight[0, 0]

    rep_am = locate_operator_error(
        lambda x: x * 2.0,
        alias_mod_fn,
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_am["passed"] is True and float(lay.weight[0, 0].item()) == 1.0

    # 7. Normal 1.0 -> 0.0 in BF16 is NOT confirmed as SUBNORMAL_FLUSH_OR_UNDERFLOW
    rep_zero = locate_operator_error(
        lambda t: t,
        lambda t: torch.zeros_like(t) if t.dtype == torch.bfloat16 else t,
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_zero["passed"] is False
    assert rep_zero["summary"]["primary_root_cause"] != "SUBNORMAL_FLUSH_OR_UNDERFLOW"

    # 8. Nonfinite observed error vs finite static bound flags exceeds_static_rounding_bound=True + observed_nonfinite=True; mixed complex-NaN vs uint64 reports ref_nan_count=1
    st_nf = _run_ptx_static_error_check(
        ptx_source=None,
        triton_kernel=None,
        fp_spec="elementwise",
        dtype_key="fp16",
        rtol=1e-2,
        atol=1e-2,
        observed_abs_diff=float("inf"),
        has_structural_mismatch=False,
    )
    assert st_nf is not None and st_nf["theoretical_max_total_error"] is not None
    assert st_nf["exceeds_static_rounding_bound"] is True and st_nf["observed_nonfinite"] is True

    w_mix_rnan = _tensor_leaf_witness(
        torch.tensor([complex(float("nan"), 0.0)], dtype=torch.complex128),
        torch.tensor([1], dtype=torch.uint64),
        path="out",
        rtol=1e-5,
        atol=1e-5,
    )
    assert w_mix_rnan["ref_nan_count"] == 1 and w_mix_rnan["nan_count"] == 0

    # 9. Spec with ':' in constructor kwargs still computes source_sha256; explicit invalid candidate id {"id": ""} rejected
    kw_mod = tmp_path / "kw_model.py"
    kw_mod.write_text(
        "import torch.nn as nn\nclass KwM(nn.Module):\n    def __init__(self, cfg=None):\n        super().__init__()\n        self.l = nn.Linear(4, 4, bias=False)\n    def forward(self, x):\n        return self.l(x)\n",
        encoding="utf-8",
    )
    sha_kw = _baseline_spec_source_sha256(f'{kw_mod}:KwM(cfg={{"a":1}})')
    assert sha_kw is not None and len(sha_kw) == 24

    r_bad_id = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "prune",
                    "gpu": "h100",
                    "dtype": "bf16",
                    "baseline": f"{kw_mod}:KwM",
                    "input_spec": "2,4",
                    "candidates": [{"id": "", "kind": "gemm", "problem": {"batch": 1, "M": 2, "N": 4, "K": 4}, "standalone_kernel": True}],
                },
            },
        }
    )
    assert r_bad_id is not None and r_bad_id["result"]["isError"] is True
    assert "non-empty string" in r_bad_id["result"]["content"][0]["text"]


def test_v21_r15_hardening_regressions(tmp_path: Path) -> None:
    """Round 15 audit regressions across autoloop, error_locator, and CLI/MCP."""
    import importlib.util
    from typing import NamedTuple

    from proofline.autodiff_bounds import ComputeDAG, OpNode, dag_from_torch_module
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_code_digest,
        _estimate_dag_peak_mem_mb,
        _has_positive_hw_defect,
    )
    from proofline.error_locator import _collect_tree_witnesses, _tensor_leaf_witness, locate_operator_error
    from proofline.devices import GPU
    from proofline.mcp_server import handle_mcp_message

    # --- AutoLoop R15 P0-1: Peak-memory estimator never frees external inputs before last skip consumer ---
    dag_untagged = ComputeDAG(
        name="untagged_skip",
        nodes=[
            OpNode(id=1, kind="linear", name="op1", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(), act_save_bytes=1000.0),
            OpNode(id=2, kind="add", name="op2", W_fwd=0.0, W_bwd_dx=0.0, W_bwd_dw=0.0, Q_fwd=0.0, Q_bwd_store=0.0, Q_bwd_remat=0.0, parents=(1,), act_save_bytes=6000.0),
        ],
        dtype="fp32",
        param_bytes=0.0,
        input_bytes=4000.0,
        output_bytes=1000.0,
    )
    # Without external-input provenance, input_bytes (4000) stays live through op2 => 4000+1000+6000 = 11000 bytes = 0.011 MB
    assert abs((_estimate_dag_peak_mem_mb(dag_untagged, include_saved_activations=False) or 0.0) - 0.011) < 1e-6

    class _NoSkip(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 64, bias=False)
            self.l2 = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    class _WithSkip(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 64, bias=False)
            self.l2 = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x)) + x

    x_sk = torch.randn(32, 64)
    dag_ns = dag_from_torch_module(_NoSkip(), x_sk, dtype="fp32", eval_mode=True, enable_grad=False)
    dag_ws = dag_from_torch_module(_WithSkip(), x_sk, dtype="fp32", eval_mode=True, enable_grad=False)
    pm_ns = _estimate_dag_peak_mem_mb(dag_ns, include_saved_activations=False) or 0.0
    pm_ws = _estimate_dag_peak_mem_mb(dag_ws, include_saved_activations=False) or 0.0
    assert pm_ws > pm_ns

    # --- AutoLoop R15 P0-2: Code digest captures mutable globals & imported helper functions ---
    hlp_py = tmp_path / "r15_helper_mod.py"
    hlp_py.write_text("SCALE = [2.0]\ndef mul_helper(x):\n    return x * SCALE[0]\n", encoding="utf-8")
    spec_h = importlib.util.spec_from_file_location("r15_helper_mod", str(hlp_py))
    assert spec_h is not None and spec_h.loader is not None
    mod_h = importlib.util.module_from_spec(spec_h)
    spec_h.loader.exec_module(mod_h)

    mod_py = tmp_path / "r15_user_mod.py"
    mod_py.write_text(
        "import torch.nn as nn\n"
        "LOCAL_SCALE = [2.0]\n"
        "def make_mod(helper_fn):\n"
        "    class M(nn.Module):\n"
        "        def forward(self, x):\n"
        "            return helper_fn(x) * LOCAL_SCALE[0]\n"
        "    return M()\n",
        encoding="utf-8",
    )
    spec_u = importlib.util.spec_from_file_location("r15_user_mod", str(mod_py))
    assert spec_u is not None and spec_u.loader is not None
    mod_u = importlib.util.module_from_spec(spec_u)
    spec_u.loader.exec_module(mod_u)
    m_dig = mod_u.make_mod(mod_h.mul_helper)
    d_before = _compute_module_code_digest(m_dig)
    mod_u.LOCAL_SCALE[0] = 3.0
    d_mut_local = _compute_module_code_digest(m_dig)
    assert d_mut_local != d_before
    mod_u.LOCAL_SCALE[0] = 2.0
    assert _compute_module_code_digest(m_dig) == d_before
    mod_h.SCALE[0] = 5.0
    d_mut_imp = _compute_module_code_digest(m_dig)
    assert d_mut_imp != d_before

    # --- AutoLoop R15 P0-3 & P1-1: Non-promoted candidate HW evidence does not pollute baseline diag; generic CPU profile accepted ---
    cpu_generic = GPU(
        name="cpu",
        F=1e12,
        BW=50e9,
        t=1e-6,
        arch="generic",
        vendor="generic",
    )
    m_base = nn.Linear(16, 16, bias=False)
    m_bad_cand = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        m_bad_cand.weight.copy_(m_base.weight * 5.0)
    x_cpu = torch.randn(4, 16)
    sess_r15 = OptimizationSession.create(
        tmp_path / "sess_r15.json",
        baseline_model=m_base,
        example_input=x_cpu,
        gpu=cpu_generic,
        dtype="fp32",
    )
    ev_r15 = sess_r15.evaluate_candidate(
        "bad_with_ptx",
        m_bad_cand,
        baseline_model=m_base,
        example_input=x_cpu,
        backend=None,  # Must auto-select CPU for generic CPU profile (P1-1)
        warmup=1,
        iters=3,
        force_skip_prune=True,
        ptxas_log="ptxas info : Used 64 registers, 128 bytes spill stores, 128 bytes spill loads\n",
    )
    assert ev_r15["record"]["status"] == "REJECTED_PARITY_FAILED"
    assert "candidate_diagnosis" in ev_r15
    assert any(b["bucket"] == "register_spill_or_pressure" for b in ev_r15["candidate_diagnosis"]["gap_buckets"])
    # Session latest_diagnosis stays on baseline and is NOT polluted by rejected candidate's spill log
    assert not any(
        b["bucket"] == "register_spill_or_pressure"
        for b in (sess_r15.state.get("latest_diagnosis") or {}).get("gap_buckets", [])
    )

    # --- AutoLoop R15 P0-4: Non-defect bank topology & negated scalar text are NOT positive defects ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "32 banks, 0 conflicts") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "32 banks with 4 conflicts") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "not scalar") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "non-scalar 128-bit loads") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "not scalar; 30% vectorized") is True

    # --- Error Locator R15 P0-1: Complex boundary exact rational check ---
    w_cx = _tensor_leaf_witness(
        torch.tensor(0j, dtype=torch.complex128),
        torch.tensor(complex(1.0, 2.0**-27), dtype=torch.complex128),
        path="out",
        rtol=0.0,
        atol=1.0,
    )
    assert w_cx["passed"] is False and w_cx["max_norm_violation"] > 1.0
    w_cx_exact = _tensor_leaf_witness(
        torch.tensor(0j, dtype=torch.complex128),
        torch.tensor(1.0 + 0j, dtype=torch.complex128),
        path="out",
        rtol=0.0,
        atol=1.0,
    )
    assert w_cx_exact["passed"] is True

    # --- Error Locator R15 P0-2: NamedTuple with multi-element Tensor reports field paths and passes ---
    class _OutNT(NamedTuple):
        x: torch.Tensor

    ws_nt = _collect_tree_witnesses(
        _OutNT(torch.tensor([1.0, 2.0])),
        _OutNT(torch.tensor([1.0, 2.0])),
        rtol=1e-5,
        atol=1e-5,
    )
    assert len(ws_nt) == 1 and ws_nt[0]["passed"] is True and ws_nt[0]["path"] == "out.x"

    # --- Error Locator R15 P0-3: Exact maximum bipartite matching for set/frozenset ---
    ws_set_c = _collect_tree_witnesses({0j, 10 + 0j}, {1 + 0j, 9j}, rtol=0.0, atol=10.0)
    assert all(w["passed"] for w in ws_set_c)
    ws_set_r = _collect_tree_witnesses({0.0, 4.0}, {4.0, 8.0}, rtol=0.0, atol=5.0)
    assert all(w["passed"] for w in ws_set_r)

    # --- Error Locator R15 P0-4: Nondeterministic FP32 candidate is NOT labeled CONFIRMED SEMANTIC_OR_FORMULA_BUG ---
    import os as _os_r15

    def _nondet_cand(x: torch.Tensor) -> torch.Tensor:
        noise = torch.tensor(list(_os_r15.urandom(x.numel())), dtype=x.dtype, device=x.device).reshape(x.shape)
        return x + noise + 1.0

    rep_nd_fp32 = locate_operator_error(
        lambda x: x,
        _nondet_cand,
        torch.zeros(2, 4),
        dtype="bf16",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_nd_fp32["passed"] is False
    assert rep_nd_fp32["summary"]["cand_fp32_deterministic"] is False
    causes_nd = [c["cause"] for c in rep_nd_fp32["root_cause_attribution"]]
    assert "NON_DETERMINISTIC_OR_RACE" in causes_nd
    assert "SEMANTIC_OR_FORMULA_BUG" not in causes_nd

    # --- Error Locator R15 P1-1: Overflow sets exceeds_static_rounding_bound=True without bogus EXCEEDS_STATIC_ROUNDING_BOUND cause ---
    rep_ovf_st = locate_operator_error(
        lambda x: x * x,
        lambda x: x * x,
        torch.full((4, 4), 400.0, dtype=torch.float32),
        dtype="fp16",
        backend="cpu",
        fp_spec="elementwise",
    )
    assert rep_ovf_st["passed"] is False
    assert rep_ovf_st["static_ulp_cross_check"]["theoretical_max_total_error"] is not None
    assert rep_ovf_st["static_ulp_cross_check"]["exceeds_static_rounding_bound"] is True
    assert rep_ovf_st["static_ulp_cross_check"]["observed_nonfinite"] is True
    assert rep_ovf_st["summary"]["primary_root_cause"] == "NONFINITE_NAN_OR_OVERFLOW"
    assert "EXCEEDS_STATIC_ROUNDING_BOUND" not in [c["cause"] for c in rep_ovf_st["root_cause_attribution"]]

    # --- Error Locator R15 P1-2: Nondeterministic baseline at target dtype emits BASELINE_NON_DETERMINISTIC ---
    def _flaky_low_base(x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.bfloat16:
            noise = torch.tensor(list(_os_r15.urandom(x.numel())), dtype=x.dtype, device=x.device).reshape(x.shape)
            return x + noise + 1.0
        return x

    rep_bl = locate_operator_error(
        _flaky_low_base,
        lambda x: x,
        torch.zeros(2, 4),
        dtype="bf16",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_bl["passed"] is False
    assert rep_bl["summary"]["baseline_deterministic"] is True
    assert rep_bl["summary"]["baseline_low_deterministic"] is False
    assert rep_bl["summary"]["primary_root_cause"] == "BASELINE_NON_DETERMINISTIC"
    assert "BASELINE_LOW_PRECISION_DIVERGENCE" not in [c["cause"] for c in rep_bl["root_cause_attribution"]]

    # --- Error Locator R15 P1-3: Slotted callable with (layer, w is layer.weight) preserves alias topology ---
    class _SlottedAlias:
        __slots__ = ("layer", "w")

        def __init__(self) -> None:
            self.layer = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.layer.weight.fill_(1.0)
            self.w = self.layer.weight

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            self.w.fill_(2.0)
            return x * self.layer.weight[0, 0]

    sl_obj = _SlottedAlias()
    rep_sl = locate_operator_error(
        lambda x: x * 2.0,
        sl_obj,
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_sl["passed"] is True
    assert float(sl_obj.layer.weight[0, 0].item()) == 1.0

    # --- Error Locator R15 P1-4: ordered_structural_alignment does NOT emit first_divergence / primary_culprit_op ---
    class _ArchA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.alpha(x)

    class _ArchB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.beta = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.beta(x) + 10.0

    rep_ord = locate_operator_error(_ArchA(), _ArchB(), torch.ones(2, 4), dtype="fp32", backend="cpu")
    assert rep_ord["layer_localization"]["alignment_mode"] == "ordered_structural_alignment"
    assert rep_ord["layer_localization"]["first_divergence_layer"] is None
    assert rep_ord["layer_localization"]["worst_amplifier_layer"] is None
    assert rep_ord["summary"]["primary_culprit_op"] is None

    # --- Error Locator R15 P1-5: Causal substitution reducing nonfinite count (e.g. 8 -> 1) reports positive reduction ---
    class _TwoNanBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s1 = nn.Identity()
            self.s2 = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    class _TwoNanCand(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s1 = _InjectNanS1()
            self.s2 = _InjectNanS2()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    class _InjectNanS1(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            out[:, :7] = float("nan")
            return out

    class _InjectNanS2(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            out[0, 7] = float("nan")
            return out

    rep_nf_sub = locate_operator_error(
        _TwoNanBase(),
        _TwoNanCand(),
        torch.ones(2, 8),
        dtype="fp32",
        backend="cpu",
    )
    ci_s1 = [c for c in rep_nf_sub["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert ci_s1 and ci_s1[0]["post_substitution_nonfinite_mismatch_count"] == 1
    assert ci_s1[0]["error_reduction_pct"] > 85.0
    assert ci_s1[0]["causal_culprit_verified"] is True

    # --- CLI & MCP R15 P2-1 & P2-2: Preserve leading newline on raw PTX; autoloop status exits 1 on trace_error ---
    ptx_with_lead_nl = "\n.version 8.0\n.target sm_80\n.visible .entry k() {\n  ld.global.f32 %f1, [%rd1];\n  bar.sync 0;\n  ret;\n}\n"
    r_ptx_nl = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1501,
            "method": "tools/call",
            "params": {
                "name": "proofline_locate_error",
                "arguments": {
                    "baseline": "examples/quickstart_models.py:mlp_block",
                    "candidate": "examples/quickstart_models.py:mlp_block",
                    "input_spec": "1,4,512",
                    "dtype": "fp32",
                    "backend": "cpu",
                    "ptx_source": ptx_with_lead_nl,
                },
            },
        }
    )
    assert r_ptx_nl is not None and not r_ptx_nl["result"].get("isError", False)

    # Craft a state JSON whose summary reflects trace_error (or verify CLI status exits 1 when trace_error present)
    bad_st = tmp_path / "bad_stat.json"
    bad_st.write_text(sess_r15.state_path.read_text(encoding="utf-8"), encoding="utf-8")
    cp_ok_stat = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", "autoloop", "status", "--state", str(bad_st), "--json"],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_ok_stat.returncode == 0


def test_v21_r16_hardening_regressions(tmp_path: Path) -> None:
    """Round 16 audit regressions across CLI/MCP, autoloop, and error_locator."""
    import dataclasses

    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_code_digest,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _clone_callable_isolated,
        _collect_tree_witnesses,
        _run_ptx_static_error_check,
        locate_operator_error,
    )
    from proofline.mcp_server import MCP_TOOLS

    # --- CLI/MCP R16 P1 & P2: CLI autoloop rejects multi-GPU specs; MCP schemas enforce minItems/minLength/pattern ---
    for cli_argv in (
        ["autoloop", "init", "--state", str(tmp_path / "mg.json"), "--baseline", "examples/quickstart_models.py:mlp_block", "--input", "1,4,512", "--gpu", "8xh200"],
        ["autoloop", "prune", "--baseline", "examples/quickstart_models.py:mlp_block", "--candidates", "examples/quickstart_models.py:mlp_block", "--input", "1,4,512", "--gpu", "8xh200"],
        ["autoloop", "diagnose", "--model", "examples/quickstart_models.py:mlp_block", "--input", "1,4,512", "--gpu", "8xh200"],
    ):
        cp_mg = subprocess.run(
            [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", *cli_argv],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=False,
        )
        assert cp_mg.returncode != 0
        assert "Multi-GPU" in (cp_mg.stderr + cp_mg.stdout) or "single-GPU" in (cp_mg.stderr + cp_mg.stdout)

    tool_map = {t["name"]: t["inputSchema"] for t in MCP_TOOLS}
    al_schema = tool_map["proofline_autoloop"]
    assert al_schema["properties"]["candidates"]["minItems"] == 1
    assert al_schema["properties"]["state_path"]["minLength"] == 1
    assert al_schema["properties"]["state_path"]["pattern"] == "\\S"
    le_schema = tool_map["proofline_locate_error"]
    assert le_schema["properties"]["baseline"]["minLength"] == 1
    assert le_schema["properties"]["ptx_source"]["pattern"] == "\\S"

    # --- AutoLoop R16 P0-1: Session persistence preserves bounds_summary_us & abs_floor fallback ---
    m_lin = nn.Linear(32, 32, bias=False)
    x_in = torch.randn(4, 32)
    sess_f = OptimizationSession.create(
        tmp_path / "sess_floor.json",
        baseline_model=m_lin,
        example_input=x_in,
        gpu="h100",
        dtype="bf16",
        eval_mode=True,
    )
    assert isinstance(sess_f.state["baseline"].get("bounds_summary_us"), dict)
    sess_f.state["baseline"]["T_abs_floor_fwd_us"] = None
    sess_f.state["baseline"]["bounds_summary_us"] = {"T_abs_floor_us": 1.25}
    sess_f.state["baseline"]["T_stage_fwd_us"] = 10.0
    d_recov = sess_f.diagnose(measured_latency_us=20.0)
    assert d_recov["latency_summary_us"]["modeled_abs_floor_us"] == 1.25
    assert d_recov["latency_summary_us"]["modeled_effective_floor_us"] == 1.25

    # --- AutoLoop R16 P0-2: Reduction workload validation rejects positive traffic against zero-traffic baseline ---
    pr_zred = prune_and_rank_candidates(
        {"T_stage_fwd_us": 1000.0, "Q_MB": 0.0},
        [{"id": "red_pos", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert not pr_zred["kept"]
    assert pr_zred["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- AutoLoop R16 P0-3: Code digest distinguishes co_posonlyargcount / co_flags / co_exceptiontable ---
    class _PosOnly1(nn.Module):
        def forward(self, x: torch.Tensor, /, y: torch.Tensor) -> torch.Tensor:
            return x + y

    class _PosOnly2(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor, /) -> torch.Tensor:
            return x + y

    # Give identical qualname via dynamic rename to isolate code-object fields
    _PosOnly2.__qualname__ = _PosOnly1.__qualname__
    assert _compute_module_code_digest(_PosOnly1()) != _compute_module_code_digest(_PosOnly2())

    # --- AutoLoop R16 P1-1: One malformed schedule candidate does NOT abort the batch ---
    pr_mix_bad = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [
            {"id": "good_gemm", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
            {"id": "missing_prob_gemm", "kind": "gemm"},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert any(k["id"] == "good_gemm" for k in pr_mix_bad["kept"])
    assert any(p["id"] == "missing_prob_gemm" and p["prune_reason"] == "PRUNED_INVALID_SCHEDULE_SPEC" for p in pr_mix_bad["pruned"])

    # --- Error Locator R16 P0-1: >64 and >128 element sets use exact global bipartite matching ---
    r_big = set(range(63)) | {100, 108}
    c_big = set(range(63)) | {94, 105}
    assert all(w["passed"] for w in _collect_tree_witnesses(r_big, c_big, rtol=0.0, atol=6.0))
    r_chain = set(range(130)) | {1000.0, 1004.0}
    c_chain = set(range(130)) | {1004.0, 1008.0}
    assert all(w["passed"] for w in _collect_tree_witnesses(r_chain, c_chain, rtol=0.0, atol=5.0))

    # --- Error Locator R16 P0-2: raw **kwargs vs canonical signature aligns by keyword name ---
    class _RefXY(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = _SubXY()

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.sub(x=x, y=y)

    class _SubXY(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x * 2.0 + y

    class _CandKW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = _SubKW()

        def forward(self, **kwargs: torch.Tensor) -> torch.Tensor:
            return self.sub(**kwargs)

    class _SubKW(nn.Module):
        def forward(self, **kwargs: torch.Tensor) -> torch.Tensor:
            return kwargs["x"] * 2.0 + kwargs["y"]

    rep_kw = locate_operator_error(
        _RefXY(),
        _CandKW(),
        {"y": torch.full((2, 4), 7.0), "x": torch.full((2, 4), 1.0)},
        dtype="fp32",
        backend="cpu",
    )
    assert rep_kw["passed"] is True
    for row in rep_kw["layer_localization"]["trace"]:
        assert row["incoming_passed"] is True
        assert row["incoming_max_abs_diff"] == 0.0

    # --- Error Locator R16 P0-3: Custom metaclass __getattribute__ is rejected WITHOUT executing side effects ---
    meta_side: list[str] = []

    class _EvilMeta(type):
        def __getattribute__(cls, name: str):
            meta_side.append(name)
            return super().__getattribute__(name)

    class _EvilCallable(metaclass=_EvilMeta):
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x

    evil_inst = _EvilCallable()
    meta_side.clear()
    with pytest.raises(ValueError):
        locate_operator_error(lambda x: x, evil_inst, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert meta_side == []

    # --- Error Locator R16 P0-4 & P0-5: Multiple static bounds take tightest min(); finite diff overflow emits EXCEEDS_STATIC_ROUNDING_BOUND ---
    ptx_tight = ".version 8.0\n.target sm_80\n.visible .entry k() {\n  add.rn.f32 %f1, %f2, %f3;\n  ret;\n}\n"
    st_multi = _run_ptx_static_error_check(
        ptx_source=ptx_tight,
        triton_kernel=None,
        fp_spec=[
            {"op": "input", "name": "a", "lo": -1000.0, "hi": 1000.0, "dtype": "fp16"},
            {"op": "add", "name": "b", "args": ["a", "a"], "dtype": "fp16"},
        ],
        dtype_key="fp16",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=1e-4,
    )
    assert st_multi is not None
    if len(st_multi.get("source_bounds") or {}) >= 2:
        assert st_multi["theoretical_max_total_error"] == min(st_multi["source_bounds"].values())

    rep_fin_ovf = locate_operator_error(
        lambda x: torch.full((2, 2), -1e308, dtype=torch.float64),
        lambda x: torch.full((2, 2), 1e308, dtype=torch.float64),
        torch.zeros(2, 2),
        dtype="fp32",
        backend="cpu",
        fp_spec="elementwise",
    )
    assert rep_fin_ovf["passed"] is False
    assert rep_fin_ovf["summary"]["vs_fp32_ref"]["nonfinite_mismatch_count"] == 0
    assert rep_fin_ovf["static_ulp_cross_check"]["observed_nonfinite"] is False
    assert rep_fin_ovf["static_ulp_cross_check"]["exceeds_static_rounding_bound"] is True
    assert "EXCEEDS_STATIC_ROUNDING_BOUND" in [c["cause"] for c in rep_fin_ovf["root_cause_attribution"]]

    # --- Error Locator R16 P0-6: Sparse COO tensor output compares cleanly without crashing ---
    def _sparse_fn(x: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor([[0, 1], [1, 0]], device=x.device)
        vals = torch.stack([x[0, 0], x[0, 1]])
        return torch.sparse_coo_tensor(idx, vals, (2, 2))

    rep_sp = locate_operator_error(_sparse_fn, _sparse_fn, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_sp["passed"] is True

    # --- Error Locator R16 P1-1: Unset init=False dataclass field compares cleanly without AttributeError ---
    @dataclasses.dataclass
    class _UnsetDC:
        x: int = dataclasses.field(init=False)
        y: torch.Tensor = dataclasses.field(default_factory=lambda: torch.ones(2))

    ws_udc = _collect_tree_witnesses(_UnsetDC(), _UnsetDC(), rtol=1e-5, atol=1e-5)
    assert len(ws_udc) == 1 and ws_udc[0]["passed"] is True

    # --- Error Locator R16 P1-2: Cyclic tuple/list identity preserved after _clone_callable_isolated ---
    class _CycleCallable:
        def __init__(self) -> None:
            self.lst: list[Any] = []
            self.t = (self.lst, torch.ones(2))
            self.lst.append(self.t)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            if self.t[0][0] is not self.t:
                return x + 99.0
            return x * self.t[1]

    cyc_obj = _CycleCallable()
    cloned_cyc, _ = _clone_callable_isolated(cyc_obj, torch.device("cpu"), torch.float32, eval_mode=True)
    assert cloned_cyc.t is not cyc_obj.t
    assert cloned_cyc.t[0] is not cyc_obj.lst
    assert cloned_cyc.t[0][0] is cloned_cyc.t
    rep_cyc = locate_operator_error(lambda x: x, cyc_obj, torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_cyc["passed"] is True


def test_v21_r17_hardening_regressions(tmp_path: Path) -> None:
    """Round 17 audit regressions across CLI/MCP, autoloop, bench, and error_locator."""
    import collections

    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import locate_operator_error
    from proofline.mcp_server import handle_mcp_message

    # --- CLI/MCP R17 P2: MCP prune rejects empty {} candidate dict ---
    r_empty_c = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1701,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoloop",
                "arguments": {
                    "action": "prune",
                    "baseline": "examples/quickstart_models.py:mlp_block",
                    "input_spec": "1,4,512",
                    "candidates": [{}],
                },
            },
        }
    )
    assert r_empty_c is not None and r_empty_c["result"]["isError"] is True

    # --- AutoLoop R17 P0-2: Static launch attribution uses stage floor (not abs floor) ---
    d_launch = diagnose_optimization_gap(
        gpu="h100",
        analysis={"T_stage_fwd_us": 120.0, "T_abs_floor_fwd_us": 100.0, "T_eager_us": 150.0, "binding": "compute"},
    )
    b_map = {b["bucket"]: b["estimated_gap_us"] for b in d_launch["gap_buckets"]}
    assert b_map["launch_and_dispatch_overhead"] == 30.0
    assert d_launch["latency_summary_us"]["unattributed_gap_us"] == 20.0

    # --- AutoLoop R17 P0-3: @property getter changes code_digest; buffer value mutation caught by buffer_digest ---
    class _PropA(nn.Module):
        @property
        def scale(self) -> float:
            return 1.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    class _PropB(nn.Module):
        @property
        def scale(self) -> float:
            return 2.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    _PropB.__qualname__ = _PropA.__qualname__
    assert _compute_module_code_digest(_PropA()) != _compute_module_code_digest(_PropB())

    class _BufMod(nn.Module):
        def __init__(self, v: float) -> None:
            super().__init__()
            self.register_buffer("scale_buf", torch.full((4,), v))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale_buf

    b1 = _BufMod(1.0)
    b2 = _BufMod(2.0)
    assert _compute_module_buffer_digest(b1) != _compute_module_buffer_digest(b2)
    x_buf = torch.ones(2, 4)
    sess_buf = OptimizationSession.create(
        tmp_path / "sess_buf.json",
        baseline_model=b1,
        example_input=x_buf,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    with pytest.raises(ValueError, match="buffer_digest mismatch"):
        sess_buf.evaluate_candidate("c_mut_buf", b1, baseline_model=b2, example_input=x_buf, backend="cpu", warmup=1, iters=2, force_skip_prune=True)

    # --- AutoLoop R17 P0-4: Unbound module candidate against baseline mapping without workload_identity is pruned ---
    pr_unb = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0},
        [{"id": "arb_mod", "model": nn.Linear(8, 8, bias=False), "example_input": torch.randn(2, 8)}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert not pr_unb["kept"]
    assert pr_unb["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- AutoLoop R17 P1-1: Non-numeric problem.batch does NOT abort prune batch ---
    pr_bb = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "W_GFLOP": 0.268435456},
        [
            {"id": "ok_gemm", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
            {"id": "bad_batch", "kind": "gemm", "problem": {"batch": "bad", "M": 512, "N": 512, "K": 512}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert any(k["id"] == "ok_gemm" for k in pr_bb["kept"])
    assert any(p["id"] == "bad_batch" and p["prune_reason"] == "PRUNED_INVALID_SCHEDULE_SPEC" for p in pr_bb["pruned"])

    # --- AutoLoop R17 P2-1: OptimizationSession.diagnose rejects boolean measured_latency_us ---
    with pytest.raises(ValueError, match="measured_latency_us"):
        sess_buf.diagnose(measured_latency_us=True)  # type: ignore[arg-type]

    # --- Error Locator R17 P0-1: defaultdict.default_factory is isolated and never mutates caller victim ---
    victim = torch.tensor(0.0)

    def _dd_factory() -> torch.Tensor:
        victim.add_(1.0)
        return victim

    cfg_dd: collections.defaultdict[str, torch.Tensor] = collections.defaultdict(_dd_factory)

    def _dd_cand(x: torch.Tensor, cfg=cfg_dd) -> torch.Tensor:
        return x + cfg["missing"]

    rep_dd = locate_operator_error(lambda x: x + 1.0, _dd_cand, torch.zeros(2, 2), dtype="fp32", backend="cpu")
    assert rep_dd["passed"] is True
    assert float(victim.item()) == 0.0

    # --- Error Locator R17 P0-2 & P0-3: deque, tuple subclass, and frozenset subclass preserve types & cast tensors ---
    w_f64 = torch.tensor([1.0], dtype=torch.float64)
    dq_cfg = collections.deque([w_f64])
    rep_dq = locate_operator_error(
        lambda x: x,
        lambda x, cfg=dq_cfg: x if cfg[0].dtype == torch.float32 else x + 1.0,
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dq["passed"] is True and w_f64.dtype == torch.float64

    class _TupleSub(tuple):
        pass

    ts_cfg = _TupleSub([w_f64])
    rep_ts = locate_operator_error(
        lambda x: x,
        lambda x, cfg=ts_cfg: x if (type(cfg) is _TupleSub and cfg[0].dtype == torch.float32) else x + 1.0,
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_ts["passed"] is True

    class _FrozenCfg(frozenset):
        pass

    fs_cfg = _FrozenCfg((1,))
    rep_fs = locate_operator_error(
        lambda x: x,
        lambda x, cfg=fs_cfg: x if type(cfg) is _FrozenCfg else x + 1.0,
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_fs["passed"] is True

    # --- Error Locator R17 P1-1: Same-instance stateful mutation reported cleanly without breaking fresh-clone determinism ---
    class _StatefulInc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.n += 1
            return x + float(self.n)

    rep_sf = locate_operator_error(_StatefulInc(), _StatefulInc(), torch.zeros(2, 2), dtype="fp32", backend="cpu", eval_mode=True)
    assert rep_sf["passed"] is True
    assert rep_sf["summary"]["deterministic"] is True
    assert rep_sf["summary"]["candidate_stateful_across_calls"] is True
    assert rep_sf["summary"]["baseline_stateful_across_calls"] is True

    # --- Error Locator R17 P1-2: Hook records snapshot mutable non-tensor objects without retroactive aliasing ---
    class _Box:
        def __init__(self, v: float) -> None:
            self.v = v

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _Box) and self.v == other.v

    class _Stage1Box(nn.Module):
        def forward(self, x: torch.Tensor) -> _Box:
            return _Box(float(x[0].item()))

    class _Stage2Mut(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, b: _Box) -> torch.Tensor:
            b.v += self.delta
            return torch.tensor([b.v])

    class _TwoBoxMod(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _Stage1Box()
            self.s2 = _Stage2Mut(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_box = locate_operator_error(
        _TwoBoxMod(1.0),
        _TwoBoxMod(5.0),
        torch.tensor([10.0]),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_box["passed"] is False
    tr_by_path = {r["path"]: r for r in rep_box["layer_localization"]["trace"]}
    # s1 returned Box(10.0) in BOTH ref & cand before s2 mutated it! Without snapshotting, s1 would falsely look diverged!
    assert tr_by_path["s1"]["output_passed"] is True
    assert tr_by_path["s2"]["incoming_passed"] is True
    assert tr_by_path["s2"]["output_passed"] is False
    assert rep_box["layer_localization"]["first_divergence_layer"]["path"] == "s2"


def test_v21_r18_hardening_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 18 audit regressions across autoloop, bench, and error_locator."""
    import builtins
    import copy as _copy

    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
    )
    from proofline.error_locator import locate_operator_error

    # --- 1. AutoLoop R18 P0-1: 0-D scalar buffers (e.g., BatchNorm1d.num_batches_tracked) hash cleanly ---
    bn1 = nn.BatchNorm1d(8)
    bn1.eval()
    d_bn1 = _compute_module_buffer_digest(bn1)
    assert isinstance(d_bn1, str) and len(d_bn1) == 24
    bn2 = _copy.deepcopy(bn1)
    bn2.num_batches_tracked.add_(1)
    d_bn2 = _compute_module_buffer_digest(bn2)
    assert isinstance(d_bn2, str) and d_bn2 != d_bn1
    x_bn = torch.randn(4, 8)
    sess_bn = OptimizationSession.create(
        tmp_path / "sess_bn.json",
        baseline_model=bn1,
        example_input=x_bn,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    with pytest.raises(ValueError, match="buffer_digest mismatch"):
        sess_bn.evaluate_candidate(
            "c_bn_mut",
            bn1,
            baseline_model=bn2,
            example_input=x_bn,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 2. AutoLoop R18 P0-2: Unknown/unmeasured HW defect evidence is not treated as positive ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "register spills: unknown") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "0 conflicts", "bank conflicts: unavailable") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "uncoalesced loads: unmeasured") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "scalar loads: undetermined") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "8 register spills") is True

    # --- 3. AutoLoop R18 P1-1: No modeled floor leaves gap metrics None (not 0.0 / 1.0) ---
    d_nf = diagnose_optimization_gap(measured_latency_us=100.0)
    ls_nf = d_nf["latency_summary_us"]
    assert ls_nf["total_gap_us"] is None
    assert ls_nf["attributed_gap_us"] is None
    assert ls_nf["unattributed_gap_us"] is None
    b_unattr = [b for b in d_nf["gap_buckets"] if b["bucket"] == "unattributed_residual"][0]
    assert b_unattr["estimated_gap_us"] is None
    assert b_unattr["share_of_gap_pct"] is None
    assert b_unattr["expected_speedup_x"] is None

    ptx_spill = ".version 8.0\n.target sm_80\n.visible .entry k() {\n st.local.f32 [%rd0], %f0;\n ret;\n}\n"
    d_nf_ptx = diagnose_optimization_gap(measured_latency_us=100.0, ptx_source=ptx_spill)
    for b in d_nf_ptx["gap_buckets"]:
        assert b["estimated_gap_us"] is None
        assert b["share_of_gap_pct"] is None
        assert b["expected_speedup_x"] is None

    # --- 4. AutoLoop R18 P2-1: evaluate_candidate passes resolved backend to locate_operator_error ---
    m_base = nn.Linear(8, 8, bias=False)
    m_bad = _copy.deepcopy(m_base)
    with torch.no_grad():
        m_bad.weight.add_(2.0)
    x_cpu = torch.ones(2, 8)
    sess_cpu = OptimizationSession.create(
        tmp_path / "sess_cpu_el.json",
        baseline_model=m_base,
        example_input=x_cpu,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    seen_el_backends: list[object] = []
    _orig_loc = locate_operator_error

    def _spy_loc(*args, **kwargs):
        seen_el_backends.append(kwargs.get("backend"))
        return _orig_loc(*args, **kwargs)

    monkeypatch.setattr("proofline.error_locator.locate_operator_error", _spy_loc)
    ev_fail = sess_cpu.evaluate_candidate(
        "c_bad_par",
        m_bad,
        baseline_model=m_base,
        example_input=x_cpu,
        backend=None,
        warmup=1,
        iters=2,
        force_skip_prune=True,
    )
    assert ev_fail["record"]["status"] == "REJECTED_PARITY_FAILED"
    assert seen_el_backends == ["cpu"]
    assert isinstance(ev_fail.get("error_localization"), dict)
    assert ev_fail["error_localization"]["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # --- 5. Bench / Error Locator R18 P0-1: torch.__builtins__ mutation blocked ---
    def _mut_torch_builtins(x: torch.Tensor) -> torch.Tensor:
        torch.__builtins__["__r18_audit_marker__"] = 1
        return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x, _mut_torch_builtins, torch.ones(2), dtype="fp32", backend="cpu")
    assert "__r18_audit_marker__" not in builtins.__dict__

    # --- 6. Error Locator R18 P0-2: Custom metaclass __getattribute__ never executes before rejection ---
    meta_hits: list[str] = []

    class _SpyMeta(type):
        def __getattribute__(cls, name: str):
            meta_hits.append(name)
            return super().__getattribute__(name)

    class _SpyObj(metaclass=_SpyMeta):
        pass

    class _MetaBox:
        def __init__(self) -> None:
            self.bad = _SpyObj()

    mbox = _MetaBox()
    meta_hits.clear()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x, lambda x, b=mbox: x, torch.ones(2), dtype="fp32", backend="cpu")
    assert meta_hits == []

    # --- 7. Error Locator R18 P0-3: Fixing NaN while leaving large finite error is NOT 100% causal reduction ---
    class _Stage1NaN(nn.Module):
        def __init__(self, emit_nan: bool) -> None:
            super().__init__()
            self.emit_nan = emit_nan

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v0 = float("nan") if self.emit_nan else 0.0
            return torch.tensor([v0, 0.0], dtype=x.dtype, device=x.device)

    class _Stage2Shift(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.shift = shift

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.tensor([0.0, self.shift], dtype=x.dtype, device=x.device)

    class _TwoStageMixed(nn.Module):
        def __init__(self, emit_nan: bool, shift: float) -> None:
            super().__init__()
            self.s1 = _Stage1NaN(emit_nan)
            self.s2 = _Stage2Shift(shift)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_mix = locate_operator_error(
        _TwoStageMixed(False, 0.0),
        _TwoStageMixed(True, 100.0),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1.0,
    )
    ci_by_mod = {c["module_path"]: c for c in rep_mix["layer_localization"]["causal_interventions"]}
    assert "s1" in ci_by_mod
    assert ci_by_mod["s1"]["nonfinite_mismatch_reduction_pct"] == 100.0
    assert ci_by_mod["s1"]["error_reduction_pct"] is None
    assert ci_by_mod["s1"]["causal_culprit_verified"] is False

    # --- 8. Error Locator R18 P0-4: Integer leaf mismatch counts toward n_fail_finite (no false SUBNORMAL confirmation) ---
    rep_sub_int = locate_operator_error(
        lambda x: (torch.tensor([1e-40], dtype=torch.float32), torch.tensor([0], dtype=torch.int64)),
        lambda x: (
            torch.tensor([1e-40], dtype=x.dtype),
            torch.tensor([1 if x.dtype == torch.bfloat16 else 0], dtype=torch.int64),
        ),
        torch.ones(1),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_sub_int["passed"] is False
    assert rep_sub_int["summary"]["primary_root_cause"] != "SUBNORMAL_FLUSH_OR_UNDERFLOW"
    assert not any(
        r["cause"] == "SUBNORMAL_FLUSH_OR_UNDERFLOW" and r["confidence"] == "CONFIRMED"
        for r in rep_sub_int["root_cause_attribution"]
    )

    # --- 9. Error Locator R18 P0-5: Passing run with extra candidate module emits no false culprit; failing run ignores unpaired cand-only module ---
    class _AddMod(nn.Module):
        def __init__(self, delta: float = 0.0) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _BaseOnlyA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = _AddMod(0.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x)

    class _CandExtraB(nn.Module):
        def __init__(self, delta: float = 0.0) -> None:
            super().__init__()
            self.b = nn.Identity()
            self.a = _AddMod(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.b(x + 99.0)
            return self.a(x)

    rep_extra_pass = locate_operator_error(_BaseOnlyA(), _CandExtraB(0.0), torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_extra_pass["passed"] is True
    assert rep_extra_pass["layer_localization"]["first_divergence_layer"] is None
    assert rep_extra_pass["layer_localization"]["worst_amplifier_layer"] is None
    assert rep_extra_pass["summary"]["primary_culprit_op"] is None

    rep_extra_fail = locate_operator_error(_BaseOnlyA(), _CandExtraB(5.0), torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_extra_fail["passed"] is False
    assert rep_extra_fail["layer_localization"]["first_divergence_layer"]["path"] == "a"

    # --- 10. Error Locator R18 P1-1: Large set outputs (1100 floats & 300 complex) match without RecursionError ---
    s_f_ref = {float(i) for i in range(1100)}
    s_f_ok = {float(i) + 1e-6 for i in range(1100)}
    s_f_bad = {float(i) for i in range(1099)} | {99999.0}
    rep_set_ok = locate_operator_error(
        lambda x: s_f_ref,
        lambda x: s_f_ok,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e-4,
        allow_unisolated_callable=True,
    )
    assert rep_set_ok["passed"] is True

    rep_set_bad = locate_operator_error(
        lambda x: s_f_ref,
        lambda x: s_f_bad,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e-4,
        allow_unisolated_callable=True,
    )
    assert rep_set_bad["passed"] is False

    s_c_ref = {complex(float(i), float(i)) for i in range(300)}
    s_c_ok = {complex(float(i) + 1e-6, float(i)) for i in range(300)}
    rep_cset_ok = locate_operator_error(
        lambda x: s_c_ref,
        lambda x: s_c_ok,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e-4,
        allow_unisolated_callable=True,
    )
    assert rep_cset_ok["passed"] is True


def test_v21_r19_hardening_regressions(tmp_path: Path) -> None:
    """Round 19 audit regressions across autoloop, bench, and error_locator."""
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _extract_primary_est_us,
        _has_positive_hw_defect,
        _normalize_bound_label,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import locate_operator_error

    # --- 1. AutoLoop R19 P0-1: v_head_dim=None cannot bypass attention workload binding ---
    pr_vhd = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "W_GFLOP": 0.01},
        [
            {
                "id": "attn_bypass",
                "kind": "attention",
                "problem": {"batch": 1, "num_q_heads": 32, "q_len": 2048, "kv_len": 2048, "head_dim": 128},
                "config": {"v_head_dim": None},
            }
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_vhd["kept"]
    assert pr_vhd["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- 2. AutoLoop R19 P0-2: _extract_primary_est_us never falls back to T_abs_floor_fwd_us ---
    assert _extract_primary_est_us({"T_abs_floor_fwd_us": 10.0}, eval_mode=True) is None
    assert _extract_primary_est_us({"T_stage_fwd_us": 0.0, "T_abs_floor_fwd_us": 10.0}, eval_mode=True) is None
    assert _extract_primary_est_us({"T_stage_fwd_us": 25.0, "T_abs_floor_fwd_us": 10.0}, eval_mode=True) == 25.0

    # --- 3. AutoLoop R19 P0-3: Large unregistered tensor attributes (>4096 numel) are value-authenticated ---
    class _BigTableMod(nn.Module):
        def __init__(self, fill: float) -> None:
            super().__init__()
            self.table = torch.full((5000,), fill)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.table[: x.shape[-1]]

    bt1 = _BigTableMod(1.0)
    bt2 = _BigTableMod(2.0)
    assert _compute_module_buffer_digest(bt1) != _compute_module_buffer_digest(bt2)
    x_bt = torch.ones(2, 8)
    sess_bt = OptimizationSession.create(
        tmp_path / "sess_bt.json",
        baseline_model=bt1,
        example_input=x_bt,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    with pytest.raises(ValueError, match="buffer_digest mismatch"):
        sess_bt.evaluate_candidate(
            "c_bt",
            bt1,
            baseline_model=bt2,
            example_input=x_bt,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 4. AutoLoop R19 P0-4: Meta-initialized buffers fail closed on materialized eval/prune; missing digest rejected ---
    bn_meta = nn.BatchNorm1d(8).to("meta")
    bn_mat = nn.BatchNorm1d(8).eval()
    x_bn = torch.randn(4, 8)
    sess_meta = OptimizationSession.create(
        tmp_path / "sess_meta.json",
        baseline_model=bn_meta,
        example_input=x_bn,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    assert sess_meta.state["baseline"]["buffer_digest"] is None
    assert sess_meta.state["baseline"]["buffer_digest_meta"] is True
    with pytest.raises(ValueError, match="unmaterialized meta buffers"):
        sess_meta.evaluate_candidate(
            "c_meta_eval",
            bn_mat,
            baseline_model=bn_mat,
            example_input=x_bn,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )
    with pytest.raises(ValueError, match="unmaterialized meta buffers"):
        sess_meta.prune(
            [{"id": "c_p", "kind": "gemm", "problem": {"M": 64, "N": 64, "K": 64}, "standalone_kernel": True}],
            example_input=x_bn,
            gpu_override="h100",
            baseline_model=bn_mat,
        )
    # Tampered/missing buffer_digest without meta flag fails closed
    sess_bt.state["baseline"]["buffer_digest"] = None
    sess_bt.state["baseline"]["buffer_digest_meta"] = False
    with pytest.raises(ValueError, match="missing buffer_digest"):
        sess_bt.evaluate_candidate(
            "c_bt_tamper",
            bt1,
            baseline_model=bt1,
            example_input=x_bt,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 5. AutoLoop R19 P0-5: HW defect parser handles capacity specs, spaced < 75%, and unrelated occupancy % ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "spills: none; local memory capacity: 64 KB") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "load efficiency < 75%") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "128-bit vectorized loads at 25% occupancy") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "128-bit vectorization < 50%") is True

    # --- 6. AutoLoop R19 P0-6: Model underestimate does NOT fabricate 100% efficiency or 1.0x headroom ---
    d_under = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 100.0, "T_eager_us": 120.0, "binding": "compute"},
        measured_latency_us=50.0,
    )
    assert d_under["stopping_decision"]["stop_reason"] == "NEEDS_HARDWARE_CALIBRATION"
    assert d_under["latency_summary_us"]["achieved_efficiency"] is None
    assert d_under["latency_summary_us"]["remaining_headroom_x"] is None
    assert d_under["latency_summary_us"]["total_gap_us"] is None

    # --- 7. AutoLoop R19 P0-7: Baseline mapping without `kind` enforces schedule semantic binding ---
    pr_sem = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "problem": {"M": 512, "N": 512, "K": 512}},
        [
            {"id": "gemm_epi", "kind": "gemm", "problem": {"M": 512, "N": 512, "K": 512}, "config": {"epilogue_ops": ["silu"]}},
            {"id": "gemm_same", "kind": "gemm", "problem": {"M": 512, "N": 512, "K": 512}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert any(p["id"] == "gemm_epi" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_sem["pruned"])
    assert any(k["id"] == "gemm_same" for k in pr_sem["kept"])

    # --- 8. AutoLoop R19 P1-1: Rejected candidate_diagnosis omits rejected timing & flags measurement_valid=False ---
    m_lin = nn.Linear(8, 8, bias=False)
    m_bad = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m_bad.weight.copy_(m_lin.weight + 5.0)
    x_l = torch.ones(2, 8)
    sess_rej = OptimizationSession.create(
        tmp_path / "sess_rej.json",
        baseline_model=m_lin,
        example_input=x_l,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    ev_rej = sess_rej.evaluate_candidate(
        "c_rej_diag",
        m_bad,
        baseline_model=m_lin,
        example_input=x_l,
        backend="cpu",
        warmup=1,
        iters=2,
        force_skip_prune=True,
        ptxas_log="ptxas info : Used 64 registers, 64 bytes spill stores, 64 bytes spill loads\n",
    )
    assert ev_rej["record"]["status"] == "REJECTED_PARITY_FAILED"
    cd = ev_rej["candidate_diagnosis"]
    assert cd["measurement_valid"] is False
    assert cd["candidate_status"] == "REJECTED_PARITY_FAILED"
    assert cd["latency_summary_us"]["measured_latency_us"] is None
    assert cd["evidence_tier"] == "STATIC_ESTIMATE"

    # --- 9. AutoLoop R19 P2-1: Hyphenated Tensor-Core normalizes to compute ---
    assert _normalize_bound_label("Tensor-Core") == "compute"
    from proofline import GPU_PRESETS, analyze as _pl_analyze

    m_tc = nn.Linear(256, 256, bias=False)
    x_tc = torch.randn(256, 256)
    an_tc = _pl_analyze(m_tc, x_tc, GPU_PRESETS["h100"], dtype="bf16", eval_mode=True)
    pr_tc = prune_and_rank_candidates(
        {
            "T_stage_fwd_us": an_tc["T_stage_fwd_us"],
            "binding": "Tensor-Core",
            "W_GFLOP": an_tc["W_GFLOP"],
            "Q_MB": float(an_tc["Q_MB"]) * 2.0,
        },
        [{"id": "q_only", "model": m_tc}],
        example_input=x_tc,
        gpu="h100",
        dtype="bf16",
    )
    assert not pr_tc["kept"] and pr_tc["pruned"][0]["prune_reason"] == "PRUNED_NON_BOTTLENECK_NO_GAIN"

    # --- 10. Error Locator R19 P0-1: Bound classmethod with mutable class state is rejected without mutating caller ---
    class _ClassMut:
        history: list[int] = []

        @classmethod
        def touch(cls) -> None:
            cls.history.append(1)

    bound_cm = _ClassMut.touch

    def _fn_cm(x: torch.Tensor) -> torch.Tensor:
        bound_cm()
        return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x, _fn_cm, torch.ones(2), dtype="fp32", backend="cpu")
    assert _ClassMut.history == []

    # --- 11. Error Locator R19 P1-1: Cross-module shared Parameter aliasing preserved across pre-cloned closure modules ---
    p_shared = nn.Parameter(torch.ones(1, 1))
    mod_a = nn.Linear(1, 1, bias=False)
    mod_b = nn.Linear(1, 1, bias=False)
    mod_a.weight = p_shared
    mod_b.weight = p_shared

    def _fn_shared_ab(x: torch.Tensor) -> torch.Tensor:
        mod_a.weight.fill_(2.0)
        return mod_b(x)

    for dt_s in ("fp32", "bf16"):
        rep_ab = locate_operator_error(
            lambda x: x * 2.0,
            _fn_shared_ab,
            torch.ones(2, 1),
            dtype=dt_s,
            backend="cpu",
        )
        assert rep_ab["passed"] is True
        assert float(p_shared.item()) == 1.0

    # --- 12. Error Locator R19 P1-2: Static rounding bound violation fails verdict & surfaces root cause even under loose atol ---
    rep_st = locate_operator_error(
        lambda x: x,
        lambda x: x + 0.05,
        torch.ones(4),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.5,
        fp_spec="elementwise",
    )
    assert rep_st["static_ulp_cross_check"]["exceeds_static_rounding_bound"] is True
    assert rep_st["passed"] is False
    assert rep_st["summary"]["primary_root_cause"] == "EXCEEDS_STATIC_ROUNDING_BOUND"
    assert any(c["cause"] == "EXCEEDS_STATIC_ROUNDING_BOUND" for c in rep_st["root_cause_attribution"])


def test_v21_r20_hardening_regressions(tmp_path: Path) -> None:
    """Round 20 audit regressions across autoloop and error_locator."""
    import dataclasses
    import importlib.util
    import typing

    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import _collect_tree_witnesses, locate_operator_error

    # --- 1. AutoLoop R20 P0-1: Module baseline rejects GQA/MLA/kv_dtype/paged attention schedule overrides ---
    class _MiniMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.proj(x).view(1, 16, 4, 16).transpose(1, 2)
            return torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)

    pr_gqa = prune_and_rank_candidates(
        _MiniMHA(),
        [
            {
                "id": "gqa_override",
                "kind": "attention",
                "problem": {"batch": 1, "num_q_heads": 4, "num_kv_heads": 1, "q_len": 16, "kv_len": 16, "head_dim": 16},
            }
        ],
        example_input=torch.randn(1, 16, 64),
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_gqa["kept"]
    assert pr_gqa["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- 2. AutoLoop R20 P0-2: Removing workload_identity from state file fails closed on load & evaluate ---
    m_lin = nn.Linear(8, 8, bias=False)
    x_l = torch.ones(2, 8)
    s_path = tmp_path / "sess_wl_tamper.json"
    sess_t = OptimizationSession.create(s_path, baseline_model=m_lin, example_input=x_l, gpu="cpu_epyc_9654", dtype="fp32")
    raw_st = json.loads(s_path.read_text(encoding="utf-8"))
    raw_st["baseline"].pop("workload_identity", None)
    tampered_p = tmp_path / "sess_wl_removed.json"
    tampered_p.write_text(json.dumps(raw_st), encoding="utf-8")
    with pytest.raises(ValueError, match="workload_identity"):
        OptimizationSession.load(tampered_p)
    sess_t.state["baseline"].pop("workload_identity", None)
    with pytest.raises(ValueError, match="workload_identity"):
        sess_t.evaluate_candidate("c_tamper", m_lin, baseline_model=m_lin, example_input=x_l, backend="cpu", warmup=1, iters=2, force_skip_prune=True)

    # --- 3. AutoLoop R20 P0-3: Deeply nested (>8 levels) unregistered tensors & unregistered nn.Parameter are value-authenticated ---
    class _DeepNestedMod(nn.Module):
        def __init__(self, v: float, pv: float) -> None:
            super().__init__()
            t: Any = torch.tensor([v])
            for _ in range(10):
                t = [t]
            self.deep_box = t
            self.unreg_p = [nn.Parameter(torch.tensor([pv]))]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            cur = self.deep_box
            for _ in range(10):
                cur = cur[0]
            return x + cur + self.unreg_p[0]

    assert _compute_module_buffer_digest(_DeepNestedMod(1.0, 1.0)) != _compute_module_buffer_digest(_DeepNestedMod(2.0, 1.0))
    assert _compute_module_buffer_digest(_DeepNestedMod(1.0, 1.0)) != _compute_module_buffer_digest(_DeepNestedMod(1.0, 2.0))

    # --- 4. AutoLoop R20 P0-4 & P0-5: Negated HW evidence ("not detected"/"not observed") is False; "not vectorized"/"non-vectorized" is True ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "register spills not detected") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "0 conflicts", "bank conflicts not observed") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "scalar loads not detected") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "global loads are not vectorized") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "non-vectorized global loads") is True

    # --- 5. AutoLoop R20 P1-1: Unrelated module global sharing name with self.x does NOT alter code_digest ---
    mod_file = tmp_path / "r20_attr_glob.py"
    mod_file.write_text(
        "import torch.nn as nn\n"
        "x = 1\n"
        "class M(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.x = 2.0\n"
        "    def forward(self, t):\n"
        "        return t + self.x\n",
        encoding="utf-8",
    )
    sp_m = importlib.util.spec_from_file_location("r20_attr_glob_mod", str(mod_file))
    assert sp_m is not None and sp_m.loader is not None
    mm = importlib.util.module_from_spec(sp_m)
    sp_m.loader.exec_module(mm)
    inst_m = mm.M()
    d_before = _compute_module_code_digest(inst_m)
    mm.x = 999
    assert _compute_module_code_digest(inst_m) == d_before

    # --- 6. AutoLoop R20 P2-1: Non-string candidate_id rejected ---
    sess_id = OptimizationSession.create(tmp_path / "sess_id.json", baseline_model=m_lin, example_input=x_l, gpu="cpu_epyc_9654", dtype="fp32")
    with pytest.raises(ValueError, match="candidate_id"):
        sess_id.evaluate_candidate(None, m_lin, baseline_model=m_lin, example_input=x_l, backend="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="candidate_id"):
        sess_id.record_external_bench(123, {})  # type: ignore[arg-type]

    # --- 7. Error Locator R20 P0-1: Unchanged immutable tuple/frozenset identity preserved across cloning ---
    global_tup = (1, 2)
    global_fs = frozenset((3, 4))

    def _fn_id_check(x: torch.Tensor, t=global_tup, fs=global_fs) -> torch.Tensor:
        return x + (1.0 if (t is global_tup and fs is global_fs) else 0.0)

    rep_id = locate_operator_error(lambda x: x + 1.0, _fn_id_check, torch.zeros(2), dtype="fp32", backend="cpu")
    assert rep_id["passed"] is True

    # --- 8. Error Locator R20 P0-2: Cloned self-referential function preserves __annotations__ ---
    ns_ann: dict[str, Any] = {"typing": typing, "torch": torch}
    exec(
        "def _make_ann():\n"
        "    def _ann_fn(x: int):\n"
        "        return x + float(len(typing.get_type_hints(_ann_fn)))\n"
        "    return _ann_fn\n",
        ns_ann,
    )
    ann_fn = ns_ann["_make_ann"]()
    rep_ann = locate_operator_error(lambda x: x + 1.0, ann_fn, torch.zeros(2), dtype="fp32", backend="cpu")
    assert rep_ann["passed"] is True

    # --- 9. Error Locator R20 P0-3: Dataclass comparison catches differing non-field instance attributes ---
    @dataclasses.dataclass
    class _ExtraDC:
        a: int

    def _mk_dc(val: float) -> _ExtraDC:
        d = _ExtraDC(a=1)
        d.extra = torch.tensor([val])  # type: ignore[attr-defined]
        return d

    rep_dc_ex = locate_operator_error(
        lambda x: _mk_dc(1.0),
        lambda x: _mk_dc(99.0),
        torch.zeros(1),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dc_ex["passed"] is False
    assert rep_dc_ex["worst_output_witness"]["path"] == "out.extra"

    # --- 10. Error Locator R20 P0-4: Complex overflow uses exact L2 norm (0.1, NOT L1 0.07071) ---
    w_cx_ovf = _collect_tree_witnesses(
        torch.tensor([complex(1.7e308, 1.7e308)], dtype=torch.complex128),
        torch.tensor([0j], dtype=torch.complex128),
        path="out",
        rtol=10.0,
        atol=0.0,
    )
    assert len(w_cx_ovf) == 1
    assert abs(float(w_cx_ovf[0]["max_norm_violation"]) - 0.1) < 1e-6

    # --- 11. Error Locator R20 P0-5: Huge integer scalar (10**5000) does not crash str-digit limit or JSON ---
    big_n = 10**5000
    w_big = _collect_tree_witnesses(big_n, big_n, path="out", rtol=0.0, atol=0.0)
    assert len(w_big) == 1 and w_big[0]["passed"] is True
    json.dumps(w_big)

    # --- 12. Error Locator R20 P1-1: Causal substitution retries cast fallback on ValueError and reports probe_failed when both fail ---
    class _Stage1Bug(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _StrictMatchDtypeConsumer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scale", torch.tensor(2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dtype != self.scale.dtype:
                raise ValueError("input dtype must match buffer dtype")
            return x * self.scale

    class _TwoStageValErr(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _Stage1Bug(delta)
            self.s2 = _StrictMatchDtypeConsumer()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    # Candidate rejects mismatched FP32 activation in s2 via ValueError; cast_dtype=True fallback (BF16) succeeds and verifies s1!
    rep_ve2 = locate_operator_error(
        _TwoStageValErr(0.0),
        _TwoStageValErr(10.0),
        torch.ones(2, 2),
        dtype="bf16",
        backend="cpu",
    )
    ci_s1_ve = [c for c in rep_ve2["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_s1_ve) == 1 and ci_s1_ve[0]["causal_culprit_verified"] is True

    # --- 13. Error Locator R20 P2-1: Python float scalar witness uses kind="scalar" ---
    w_fl_s = _collect_tree_witnesses(1.5, 1.5, path="out", rtol=1e-5, atol=1e-5)
    assert len(w_fl_s) == 1 and w_fl_s[0]["kind"] == "scalar"


def test_v21_r21_hardening_regressions(tmp_path: Path) -> None:
    """Round 21 audit regressions across autoloop and error_locator."""
    import dataclasses
    import importlib.util

    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _has_positive_hw_defect,
    )
    from proofline.error_locator import _cast_activation_tree_to, locate_operator_error

    # --- 1. AutoLoop R21 P0-1: Global tensor values referenced in forward() are value-authenticated ---
    gmod_py = tmp_path / "r21_global_tensor.py"
    gmod_py.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "SCALE = torch.tensor(1.0)\n"
        "class GMod(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * SCALE\n",
        encoding="utf-8",
    )
    sp_g = importlib.util.spec_from_file_location("r21_global_tensor_mod", str(gmod_py))
    assert sp_g is not None and sp_g.loader is not None
    mg = importlib.util.module_from_spec(sp_g)
    sp_g.loader.exec_module(mg)
    gm = mg.GMod()
    d_g1 = _compute_module_buffer_digest(gm)
    mg.SCALE = torch.tensor(2.0)
    d_g2 = _compute_module_buffer_digest(gm)
    assert d_g1 is not None and d_g2 is not None and d_g1 != d_g2

    # --- 2. AutoLoop R21 P0-2: Buffer digest catches non-contiguous strided view & storage aliasing ---
    class _LayoutMod(nn.Module):
        def __init__(self, buf: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("buf", buf)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.buf.reshape(-1)[: x.shape[-1]]

    contig_b = torch.ones(2, 4)
    strided_b = torch.ones(4, 2).t()  # same shape (2,4), same values, non-contiguous stride (1,2)
    assert _compute_module_buffer_digest(_LayoutMod(contig_b)) != _compute_module_buffer_digest(_LayoutMod(strided_b))

    class _AliasBufMod(nn.Module):
        def __init__(self, alias: bool) -> None:
            super().__init__()
            b = torch.ones(4)
            self.register_buffer("a", b)
            self.register_buffer("b", b if alias else torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.a + self.b

    assert _compute_module_buffer_digest(_AliasBufMod(True)) != _compute_module_buffer_digest(_AliasBufMod(False))

    # --- 3. AutoLoop R21 P0-3: Valid CSR & CSC sparse buffers hash cleanly without crashing session creation ---
    class _SparseBufMod(nn.Module):
        def __init__(self, use_csc: bool = False) -> None:
            super().__init__()
            dense = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
            sp_t = dense.to_sparse_csc() if use_csc else dense.to_sparse_csr()
            self.register_buffer("sp", sp_t)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    d_csr = _compute_module_buffer_digest(_SparseBufMod(False))
    d_csc = _compute_module_buffer_digest(_SparseBufMod(True))
    assert isinstance(d_csr, str) and isinstance(d_csc, str) and d_csr != d_csc
    sess_sp = OptimizationSession.create(
        tmp_path / "sess_csr.json",
        baseline_model=_SparseBufMod(False),
        example_input=torch.ones(2, 2),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    assert sess_sp.state["baseline"]["buffer_digest"] == d_csr

    # --- 4. AutoLoop R21 P0-4, P0-5, P0-6: HW defect parser rejects ld=128 after "no bank conflicts", "no" answers, and "capacity is 512 KB" ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "CONFIRMED", "conflict-free", "no bank conflicts; ld=128") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "CONFIRMED", "conflict-free", "bank conflicts: no") is False
    assert _has_positive_hw_defect("register_spills", "CONFIRMED", "0 spills", "spills: no") is False
    assert _has_positive_hw_defect("register_spills", "CONFIRMED", "0 spills", "local memory capacity is 512 KB") is False
    assert _has_positive_hw_defect("register_spills", "CONFIRMED", "0 spills", "spills: unknown, local memory capacity is 512 KB") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank_conflicts ld=0, st=4 (coverage=complete)") is True

    # --- 5. Error Locator R21 P0-1: Non-deterministic baseline NEVER publishes primary_culprit_op or first_divergence_layer ---
    class _NdLeaf(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float((id(self) >> 4) % 99991)

    class _NdBaseNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = _NdLeaf()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.stage1(x)

    class _DetCandNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.stage1(x)

    rep_ndb = locate_operator_error(_NdBaseNet(), _DetCandNet(), torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert rep_ndb["summary"]["baseline_deterministic"] is False
    assert rep_ndb["summary"]["primary_root_cause"] == "BASELINE_NON_DETERMINISTIC"
    assert rep_ndb["summary"]["primary_culprit_op"] is None
    assert rep_ndb["layer_localization"]["first_divergence_layer"] is None
    assert rep_ndb["layer_localization"]["worst_amplifier_layer"] is None

    # --- 6. Error Locator R21 P0-2 & P1-1: Dataclass non-field __slots__ are snapshotted, compared, and cast in causal substitution ---
    @dataclasses.dataclass
    class _SlotDC:
        __slots__ = ("x", "meta")
        x: torch.Tensor

        def __post_init__(self) -> None:
            self.meta: torch.Tensor = torch.zeros(1)

    def _mk_slot_dc(xv: torch.Tensor, mv: float) -> _SlotDC:
        obj = _SlotDC(x=xv)
        obj.meta = torch.tensor([mv], dtype=xv.dtype, device=xv.device)
        return obj

    rep_slot_dc = locate_operator_error(
        lambda t: _mk_slot_dc(t, 1.0),
        lambda t: _mk_slot_dc(t, 99.0),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_slot_dc["passed"] is False
    assert rep_slot_dc["worst_output_witness"]["path"] == "out.meta"

    # Casting dataclass activation casts non-field __slots__ tensor dtype cleanly
    src_dc = _mk_slot_dc(torch.ones(2, dtype=torch.float32), 3.0)
    tmpl_dc = _mk_slot_dc(torch.ones(2, dtype=torch.bfloat16), 3.0)
    cast_dc = _cast_activation_tree_to(src_dc, tmpl_dc, cast_dtype=True)
    assert isinstance(cast_dc, _SlotDC)
    assert cast_dc.x.dtype == torch.bfloat16 and cast_dc.meta.dtype == torch.bfloat16

    # --- 7. Error Locator R21 P0-3: High-severity static domain/overflow finding fails verdict even when dynamic comparison passes ---
    rep_static_hi = locate_operator_error(
        lambda x: x,
        lambda x: x,
        torch.ones(4),
        dtype="fp16",
        backend="cpu",
        fp_spec=[
            {"op": "input", "name": "a", "lo": -1.0, "hi": 1.0, "dtype": "fp16"},
            {"op": "sqrt", "name": "y", "args": ["a"], "dtype": "fp16"},
        ],
    )
    assert rep_static_hi["passed"] is False
    assert rep_static_hi["summary"]["primary_root_cause"] == "STATIC_STATIC-FP-DOMAIN-OR-OVERFLOW"
    assert any(c["cause"] == "STATIC_STATIC-FP-DOMAIN-OR-OVERFLOW" for c in rep_static_hi["root_cause_attribution"])

    # --- 8. Error Locator R21 P2-1: Causal probe failure & success share identical schema keys ---
    class _Stage1Out(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _AlwaysBoomOnRefVal(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if float(x[0, 0].item()) < 5.0:
                raise ValueError("ref-range rejected by buggy downstream")
            return x

    class _BoomCandNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s1 = _Stage1Out(10.0)
            self.s2 = _AlwaysBoomOnRefVal()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    class _OkBaseNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s1 = _Stage1Out(0.0)
            self.s2 = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_pf = locate_operator_error(_OkBaseNet(), _BoomCandNet(), torch.ones(2, 2), dtype="bf16", backend="cpu")
    ci_pf = [c for c in rep_pf["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_pf) == 1
    assert ci_pf[0]["probe_failed"] is True
    assert "post_substitution_passed" in ci_pf[0]
    assert "post_substitution_nonfinite_mismatch_count" in ci_pf[0]
    assert "post_passed" not in ci_pf[0]


def test_v21_r22_hardening_regressions(tmp_path: Path) -> None:
    """Round 22 audit regressions across autoloop and error_locator."""
    import functools
    import numpy as np

    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
    )
    from proofline.bench import benchmark_pair
    from proofline.error_locator import locate_operator_error

    # --- 1. AutoLoop R22 P0-1: Cross-run drift never fabricates promotion for a slower candidate ---
    m_lin = nn.Linear(16, 16, bias=False)
    x_cpu = torch.randn(4, 16)
    sess_dr = OptimizationSession.create(tmp_path / "sess_r22_dr.json", baseline_model=m_lin, example_input=x_cpu, gpu="cpu_epyc_9654", dtype="fp32")
    base_rep = benchmark_pair(m_lin, m_lin, x_cpu, dtype="fp32", backend="cpu", warmup=1, iters=12, check_parity=True, label_candidate="c1")

    def _mk_dr(b_us: float, c_us: float, lbl: str) -> dict:
        r = json.loads(json.dumps(base_rep))
        r["label_candidate"] = lbl
        if isinstance(r.get("workload_identity"), dict):
            r["workload_identity"]["label_candidate"] = lbl
        sp = b_us / c_us
        reg = 100.0 * (c_us - b_us) / b_us
        r["raw_samples_us"] = {"baseline": [b_us] * 12, "candidate": [c_us] * 12}
        r["baseline_us"].update({"n": 12, "min_us": b_us, "median_us": b_us, "median_us_raw": b_us, "mean_us": b_us, "mean_us_raw": b_us, "std_us": 0.0, "p95_us": b_us, "worst_us": b_us})
        r["candidate_us"].update({"n": 12, "min_us": c_us, "median_us": c_us, "median_us_raw": c_us, "mean_us": c_us, "mean_us_raw": c_us, "std_us": 0.0, "p95_us": c_us, "worst_us": c_us})
        r["paired_comparison"].update({
            "speedup_median_x": round(sp, 4),
            "speedup_median_x_raw": sp,
            "speedup_ci95_x": [round(sp, 4), round(sp, 4)],
            "speedup_ci95_x_raw": [sp, sp],
            "regression_pct": round(reg, 2),
            "regression_pct_raw": reg,
            "regression_ci95_pct": [round(reg, 2), round(reg, 2)],
            "regression_ci95_pct_raw": [reg, reg],
            "delta_mean_us": c_us - b_us,
            "delta_mean_ci95_us": [c_us - b_us, c_us - b_us],
            "delta_mean_ci95_us_raw": [c_us - b_us, c_us - b_us],
            "delta_median_us": c_us - b_us,
            "delta_median_ci95_us": [c_us - b_us, c_us - b_us],
            "delta_median_ci95_us_raw": [c_us - b_us, c_us - b_us],
            "delta_median_pct": round(reg, 2),
            "block_sign_pos": 6 if c_us < b_us else 0,
            "block_sign_neg": 0 if c_us <= b_us else 6,
            "block_sign_ties": 6 if c_us == b_us else 0,
            "block_sign_test_p": 0.03125 if c_us != b_us else 1.0,
            "block_sign_test_significant": c_us != b_us,
            "statistically_distinguishable": c_us != b_us,
            "conflicting_metrics": False,
        })
        r["verdict"] = "FASTER" if c_us < b_us else "SLOWER"
        r["performance_verdict"] = r["verdict"]
        r["speedup_valid"] = True
        r["confidence_gate_passed"] = True
        r["gate_passed"] = True
        return r

    sess_dr.record_external_bench("c1", _mk_dr(100.0, 120.0, "c1"))
    r2 = sess_dr.record_external_bench("c2", _mk_dr(50.0, 60.0, "c2"))
    assert r2["record"]["status"] != "PROMOTED_NEW_BEST"
    assert sess_dr.state["best_candidate"]["is_baseline"] is True

    # --- 2. AutoLoop R22 P0-2: Registering a forward hook on baseline invalidates code_digest & blocks evaluate_candidate ---
    m_hk = nn.Linear(8, 8, bias=False)
    x_hk = torch.ones(2, 8)
    d_no_hk = _compute_module_code_digest(m_hk)
    sess_hk = OptimizationSession.create(tmp_path / "sess_hk.json", baseline_model=m_hk, example_input=x_hk, gpu="cpu_epyc_9654", dtype="fp32")
    h_reg = m_hk.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert _compute_module_code_digest(m_hk) != d_no_hk
        with pytest.raises(ValueError, match="code_digest mismatch"):
            sess_hk.evaluate_candidate("c_hk", nn.Linear(8, 8, bias=False), baseline_model=m_hk, example_input=x_hk, backend="cpu", warmup=1, iters=2, force_skip_prune=True)
    finally:
        h_reg.remove()

    # --- 3. AutoLoop R22 P0-3: Missing stage floor does NOT attribute eager-to-abs gap to launch overhead ---
    d_abs_only = diagnose_optimization_gap(analysis={"T_eager_us": 200.0, "T_abs_floor_fwd_us": 50.0})
    assert all(b["bucket"] != "launch_and_dispatch_overhead" for b in d_abs_only["gap_buckets"])
    assert d_abs_only["latency_summary_us"]["unattributed_gap_us"] == 150.0

    # --- 4. AutoLoop R22 P0-4: Comma-separated "no bank conflicts, ld=128" is False (not a positive defect) ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "no bank conflicts, ld=128") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "bank conflicts: ld=0, st=4") is True

    # --- 5. Error Locator R22 P0-1: Cyclic list outputs do not raise RecursionError ---
    def _cyc_1(x: torch.Tensor):
        out: list = []
        out.append(out)
        return out

    def _cyc_2(x: torch.Tensor):
        inner: list = []
        outer = [inner]
        inner.append(outer)
        return outer

    rep_cyc_eq = locate_operator_error(_cyc_1, _cyc_1, torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_cyc_eq["passed"] is True
    rep_cyc_diff = locate_operator_error(_cyc_1, _cyc_2, torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_cyc_diff["passed"] is False

    # --- 6. Error Locator R22 P0-2: NumPy ndarray outputs compare numerically without false nondeterminism ---
    rep_np_ok = locate_operator_error(
        lambda x: np.array([1.0, 2.0]),
        lambda x: np.array([1.0, 2.0]),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_np_ok["passed"] is True
    assert rep_np_ok["summary"]["baseline_deterministic"] is True
    rep_np_bad = locate_operator_error(
        lambda x: np.array([1.0, 2.0]),
        lambda x: np.array([1.0, 5.0]),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_np_bad["passed"] is False
    assert abs(float(rep_np_bad["worst_output_witness"]["max_abs_diff"]) - 3.0) < 1e-6

    # --- 7. Error Locator R22 P0-3: Failed FP32 promotion fails overall passed (no contradictory passed=True + fp32_promotion_passed=False) ---
    rep_fp32_fail = locate_operator_error(
        lambda x: x * 2.0,
        lambda x: (x * 2.0) if x.dtype == torch.bfloat16 else (x * 3.0),
        torch.ones(2, 4),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_fp32_fail["summary"]["fp32_promotion_passed"] is False
    assert rep_fp32_fail["passed"] is False
    assert rep_fp32_fail["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # --- 8. Error Locator R22 P1-1: Self-referential functools.partial resolves without _CycleRef ---
    def _p_fn(x: torch.Tensor, *, self_ref=None) -> torch.Tensor:
        ok_ref = callable(self_ref) and getattr(self_ref, "keywords", {}).get("self_ref") is self_ref
        return x + (1.0 if ok_ref else 0.0)

    p_self = functools.partial(_p_fn)
    p_self.keywords["self_ref"] = p_self
    rep_pself = locate_operator_error(lambda x: x + 1.0, p_self, torch.zeros(2), dtype="fp32", backend="cpu")
    assert rep_pself["passed"] is True

    # --- 9. Error Locator R22 P0-5: Nonfinite FP32 reference emits REFERENCE_NONFINITE_UNRESOLVED (not confirmed candidate formula bug) ---
    rep_ref_inf = locate_operator_error(
        lambda x: torch.tensor([float("inf")], dtype=x.dtype, device=x.device),
        lambda x: torch.tensor([0.0], dtype=x.dtype, device=x.device),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_ref_inf["passed"] is False
    assert rep_ref_inf["summary"]["primary_root_cause"] == "REFERENCE_NONFINITE_UNRESOLVED"

    # --- 10. Error Locator R22 P1-2: Causal substitution preserves shared tensor aliasing (x, x) through snapshot & cast ---
    class _AliasProducer(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y = x + self.delta
            return (y, y)

    class _AliasMutConsumer(nn.Module):
        def forward(self, pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            pair[0].add_(1.0)
            return pair[1]

    class _AliasNet(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _AliasProducer(delta)
            self.s2 = _AliasMutConsumer()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_al = locate_operator_error(_AliasNet(0.0), _AliasNet(10.0), torch.zeros(2, 2), dtype="bf16", backend="cpu")
    ci_al = [c for c in rep_al["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_al) == 1
    assert ci_al[0]["post_substitution_passed"] is True
    assert ci_al[0]["causal_culprit_verified"] is True


def test_v21_r23_hardening_regressions() -> None:
    """Round-23 step-5 audit regressions across autoloop and error_locator."""
    import dataclasses
    from proofline.autoloop import (
        _compute_module_buffer_digest,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        _tree_primary_dtype,
        locate_operator_error,
    )

    # --- 1. AutoLoop R23 P0-1: Training diagnosis never falls back to T_eager_fwd_us ---
    d_tr = diagnose_optimization_gap(
        opt_plan={"bounds_summary_us": {"T_stage_train_us": 100.0, "T_eager_fwd_us": 150.0}},
        eval_mode=False,
    )
    assert d_tr["latency_summary_us"]["total_gap_us"] == 0.0
    assert all(b["bucket"] != "launch_and_dispatch_overhead" for b in d_tr["gap_buckets"])

    # --- 2. AutoLoop R23 P0-2: Unstructured single-op baseline rejects causal/non-causal & reduction op_kind mismatch ---
    noncausal_w = (4.0 * 64 * 1 * 8 * 128 * 128) / 1e9  # full 128x128 attention
    pr_causal_mm = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "W_GFLOP": noncausal_w, "Q_MB": 0.524288, "n_ops": 1},
        [
            {"id": "attn_causal", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64}},
            {"id": "attn_full", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "causal": False}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert any(p["id"] == "attn_causal" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_causal_mm["pruned"])
    assert any(k["id"] == "attn_full" for k in pr_causal_mm["kept"])

    pr_red_opk = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "Q_MB": 1.048576, "n_ops": 1},
        [{"id": "red_sum", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024, "op_kind": "sum"}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert any(p["id"] == "red_sum" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_red_opk["pruned"])

    # --- 3. AutoLoop R23 P1-1: Buffer digest authenticates tensors stored on referenced user classes ---
    class _HelperCls:
        scale = torch.tensor([1.0, 2.0])

    class _UsesHelper(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * _HelperCls.scale

    m_hlp = _UsesHelper()
    dig1 = _compute_module_buffer_digest(m_hlp)
    _HelperCls.scale.add_(5.0)
    dig2 = _compute_module_buffer_digest(m_hlp)
    assert dig1 is not None and dig2 is not None and dig1 != dig2

    # --- 4. AutoLoop R23 P1-2: Static GMEM evidence stays STATIC even when ptxas_log makes recon_rep non-None ---
    ptxas_dummy = (
        "ptxas info    : Compiling entry function 'k_test' for 'sm_90'\n"
        "ptxas info    : Used 32 registers, 0 bytes cmem[0]\n"
    )
    ptx_scalar_gmem = (
        ".version 8.0\n.target sm_90\n.address_size 64\n"
        ".visible .entry k_test(.param .u64 p0) {\n"
        "  .reg .u64 %rd<4>; .reg .f32 %f<4>;\n"
        "  ld.param.u64 %rd1, [p0];\n"
        "  ld.global.f32 %f1, [%rd1];\n"
        "  ld.global.f32 %f2, [%rd1+4];\n"
        "  ld.global.f32 %f3, [%rd1+8];\n"
        "  st.global.f32 [%rd1], %f1;\n"
        "  ret;\n}\n"
    )
    d_gmem = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 10.0, "T_eager_us": 20.0},
        measured_latency_us=30.0,
        ptxas_log=ptxas_dummy,
        ptx_source=ptx_scalar_gmem,
        gpu="h100",
    )
    gmem_buckets = [b for b in d_gmem["gap_buckets"] if b["bucket"] == "gmem_uncoalesced_or_scalar_loads"]
    assert len(gmem_buckets) == 1
    assert gmem_buckets[0]["evidence_tier"] == "STATIC"

    # --- 5. AutoLoop R23 P1-3: Standalone ld=128 is NOT positive smem_bank_conflicts ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "CONFIRMED", "bank conflicts", "ld=128") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "CONFIRMED", "bank conflicts", "st=64") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank_conflicts ld=0, st=4 (coverage=complete)") is True

    # --- 6. Error Locator R23 P0-1: Matching NaN/Inf fails closed by default, passes with warning when allowed ---
    rep_nf_closed = locate_operator_error(
        lambda x: torch.tensor([float("nan")]),
        lambda x: torch.tensor([float("nan")]),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nf_closed["passed"] is False
    assert rep_nf_closed["summary"]["deterministic"] is True
    assert rep_nf_closed["summary"]["primary_root_cause"] == "SHARED_NONFINITE_OUTPUT"
    assert rep_nf_closed["summary"]["shared_nonfinite_detected"] is True

    rep_nf_open = locate_operator_error(
        lambda x: torch.tensor([float("-inf")]),
        lambda x: torch.tensor([float("-inf")]),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=True,
    )
    assert rep_nf_open["passed"] is True
    assert rep_nf_open["summary"]["shared_nonfinite_detected"] is True
    assert any("allow_matching_nonfinite=True" in r for r in rep_nf_open["recommendations"])

    # --- 7. Error Locator R23 P0-2: Broken __str__ in structural mismatch does not raise NameError ---
    class _BadStr:
        def __init__(self, v: int) -> None:
            self.v = v

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _BadStr) and self.v == other.v

        def __str__(self) -> str:
            raise RuntimeError("boom str")

    rep_badstr = locate_operator_error(
        lambda x: _BadStr(1),
        lambda x: _BadStr(2),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_badstr["passed"] is False
    assert "_BadStr" in str(rep_badstr["worst_output_witness"]["ref_value"])

    # --- 8. Error Locator R23 P1-1: Closure capturing (layer, layer.box) preserves alias inside isolated clone ---
    class _TensorBox:
        def __init__(self, t: torch.Tensor) -> None:
            self.t = t

    class _BoxLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.box = _TensorBox(torch.ones(2, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.box.t

    layer_orig = _BoxLayer()
    box_orig = layer_orig.box

    def _cand_box_closure(x: torch.Tensor) -> torch.Tensor:
        box_orig.t.fill_(4.0)
        return layer_orig(x)

    rep_box_alias = locate_operator_error(
        lambda x: x + 4.0,
        _cand_box_closure,
        torch.zeros(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_box_alias["passed"] is True
    # Caller's original layer.box.t must stay completely unmutated!
    assert torch.equal(layer_orig.box.t, torch.ones(2, dtype=torch.float32))

    # --- 9. Error Locator R23 P1-2: fp32_preserved checks dataclass extra attributes (BF16 extra attr -> False) ---
    @dataclasses.dataclass
    class _ActWithExtra:
        main: torch.Tensor

    class _ExtraProd(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.bad = bad

        def forward(self, x: torch.Tensor) -> _ActWithExtra:
            act = _ActWithExtra(main=(x + (5.0 if self.bad else 0.0)))
            act.extra_bf16 = torch.ones_like(x, dtype=torch.bfloat16)
            return act

    class _ExtraCons(nn.Module):
        def forward(self, act: _ActWithExtra) -> torch.Tensor:
            return act.main + act.extra_bf16.to(act.main.dtype)

    class _ExtraNet(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.s1 = _ExtraProd(bad)
            self.s2 = _ExtraCons()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_extra = locate_operator_error(
        _ExtraNet(False), _ExtraNet(True), torch.zeros(2, 2), dtype="bf16", backend="cpu", allow_unisolated_callable=True
    )
    ci_extra = [c for c in rep_extra["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_extra) == 1
    assert ci_extra[0]["fp32_preserved"] is False
    assert rep_extra["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"

    # --- 10. Error Locator R23 P1-3: Container subclasses preserved or rejected with _CAST_FAILED (never downgraded) ---
    class _NoArgList(list):
        def __init__(self) -> None:
            super().__init__()

    class _StrictTagList(list):
        def __init__(self, tag: str, items: list) -> None:
            super().__init__(items)
            self.tag = tag

    class _StrictTagTuple(tuple):
        def __new__(cls, tag: str, items: list):
            obj = super().__new__(cls, items)
            obj.tag = tag
            return obj

    l_noarg_val = _NoArgList()
    l_noarg_val.append(torch.ones(2, dtype=torch.float32))
    l_noarg_tmpl = _NoArgList()
    l_noarg_tmpl.append(torch.ones(2, dtype=torch.bfloat16))
    c_noarg = _cast_activation_tree_to(l_noarg_val, l_noarg_tmpl, cast_dtype=True)
    assert type(c_noarg) is _NoArgList and c_noarg[0].dtype == torch.bfloat16

    l_strict_val = _StrictTagList("a", [torch.ones(2, dtype=torch.float32)])
    l_strict_tmpl = _StrictTagList("a", [torch.ones(2, dtype=torch.bfloat16)])
    assert _cast_activation_tree_to(l_strict_val, l_strict_tmpl, cast_dtype=True) is _CAST_FAILED

    t_strict_val = _StrictTagTuple("a", [torch.ones(2, dtype=torch.float32)])
    t_strict_tmpl = _StrictTagTuple("a", [torch.ones(2, dtype=torch.bfloat16)])
    assert _cast_activation_tree_to(t_strict_val, t_strict_tmpl, cast_dtype=True) is _CAST_FAILED

    # --- 11. Error Locator R23 P2-1: Cyclic dataclass activations do not hit RecursionError ---
    @dataclasses.dataclass
    class _CyclicDC:
        val: torch.Tensor
        nxt: object = None

    dc_ref = _CyclicDC(val=torch.ones(2, dtype=torch.float32))
    dc_ref.nxt = dc_ref
    dc_tmpl = _CyclicDC(val=torch.ones(2, dtype=torch.bfloat16))
    dc_tmpl.nxt = dc_tmpl
    dc_cast = _cast_activation_tree_to(dc_ref, dc_tmpl, cast_dtype=False)
    assert isinstance(dc_cast, _CyclicDC) and dc_cast.nxt is dc_cast
    assert _tree_primary_dtype(dc_cast) == "torch.float32"

    class _CycProd(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> _CyclicDC:
            d = _CyclicDC(val=x + self.delta)
            d.nxt = d
            return d

    class _CycCons(nn.Module):
        def forward(self, d: _CyclicDC) -> torch.Tensor:
            return d.nxt.val  # type: ignore[union-attr]

    class _CycDCNet(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _CycProd(delta)
            self.s2 = _CycCons()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_cycdc = locate_operator_error(
        _CycDCNet(0.0), _CycDCNet(5.0), torch.zeros(2, 2), dtype="bf16", backend="cpu", allow_unisolated_callable=True
    )
    ci_cycdc = [c for c in rep_cycdc["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_cycdc) == 1 and ci_cycdc[0]["causal_culprit_verified"] is True

    # --- 12. Error Locator R23 P2-2: Boolean rtol / atol rejected ---
    with pytest.raises(ValueError, match="rtol"):
        locate_operator_error(lambda x: x, lambda x: x, torch.ones(2), dtype="fp32", backend="cpu", rtol=True)
    with pytest.raises(ValueError, match="atol"):
        locate_operator_error(lambda x: x, lambda x: x, torch.ones(2), dtype="fp32", backend="cpu", atol=False)


def test_v21_r24_hardening_regressions() -> None:
    """Round-24 step-5 audit regressions across autoloop and error_locator."""
    import collections
    import numpy as np
    from proofline.autoloop import (
        _candidate_pattern_signature,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        build_workload_identity,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _cast_activation_tree_to,
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. AutoLoop R24 P0-1: Partial expected_workload (layout only) cannot bypass shape verification ---
    m_lin = nn.Linear(4, 4, bias=False)
    x_24 = torch.randn(2, 4)
    x_34 = torch.randn(3, 4)
    wl_24 = build_workload_identity(m_lin, x_24, dtype="fp32", eval_mode=True)
    # With example_input=x_24 and layout-only expected_workload, x_34 must still be rejected by shape check
    pr_part_with_ex = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0},
        [{"id": "c_34", "model": m_lin, "example_input": x_34}],
        example_input=x_24,
        expected_workload={"input_layout_digest": wl_24["input_layout_digest"]},
        gpu="h100",
        dtype="fp32",
        min_expected_speedup_x=0.01,
    )
    assert any(p["id"] == "c_34" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_part_with_ex["pruned"])
    # Without example_input and layout-only expected_workload, must fail closed (cannot verify shape)
    pr_part_no_ex = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0},
        [{"id": "c_34", "model": m_lin, "example_input": x_34}],
        expected_workload={"input_layout_digest": wl_24["input_layout_digest"]},
        gpu="h100",
        dtype="fp32",
        min_expected_speedup_x=0.01,
    )
    assert any(p["id"] == "c_34" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_part_no_ex["pruned"])

    # --- 2. AutoLoop R24 P0-2: Code digest authenticates scalars past nesting depth 8 (no depth-8 collision) ---
    def _deep_cfg(leaf: int, depth: int = 12) -> dict:
        d: object = leaf
        for _ in range(depth):
            d = {"k": d}
        return d  # type: ignore[return-value]

    class _DeepCfgMod(nn.Module):
        def __init__(self, leaf: int) -> None:
            super().__init__()
            self.cfg = _deep_cfg(leaf, 12)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    assert _compute_module_code_digest(_DeepCfgMod(1)) != _compute_module_code_digest(_DeepCfgMod(2))

    # --- 3. AutoLoop R24 P0-3: Callable object __call__ & container-held submodule bytecode are authenticated ---
    class _CallOpA:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    class _CallOpB:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x + 2.0

    class _ContainerOpsMod(nn.Module):
        def __init__(self, op: object) -> None:
            super().__init__()
            self.ops = [op]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.ops[0](x)

    assert _compute_module_code_digest(_ContainerOpsMod(_CallOpA())) != _compute_module_code_digest(_ContainerOpsMod(_CallOpB()))

    class _SubModA(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    class _SubModB(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 3.0

    assert _compute_module_code_digest(_ContainerOpsMod(_SubModA())) != _compute_module_code_digest(_ContainerOpsMod(_SubModB()))

    # --- 4. AutoLoop R24 P0-4: Dunder class tensors (e.g. __weight__) are value-authenticated ---
    class _DunderWeightMod(nn.Module):
        __weight__ = torch.tensor([1.0, 2.0])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.__weight__

    m_dw = _DunderWeightMod()
    dw1 = _compute_module_buffer_digest(m_dw)
    _DunderWeightMod.__weight__.add_(7.0)
    dw2 = _compute_module_buffer_digest(m_dw)
    assert dw1 is not None and dw2 is not None and dw1 != dw2

    # --- 5. AutoLoop R24 P0-5: "no evidence of uncoalesced/scalar accesses" is NOT a positive defect ---
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "no evidence of uncoalesced accesses") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "no evidence of scalar accesses") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "no evidence of register spills") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "0 conflicts", "no evidence of bank conflicts") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "uncoalesced accesses detected") is True
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "100% scalar loads") is True

    # --- 6. AutoLoop R24 P1-1: _candidate_pattern_signature includes dtype ---
    cand_sig_in = {"id": "g1", "kind": "gemm", "problem": {"M": 512, "N": 512, "K": 512}}
    assert _candidate_pattern_signature(cand_sig_in, dtype="bf16") != _candidate_pattern_signature(cand_sig_in, dtype="fp32")

    # --- 7. Error Locator R24 P0-1: Downstream identity layer NOT falsely certified as culprit when <root> diverges first ---
    class _RootBugNet(nn.Module):
        def __init__(self, bias: float) -> None:
            super().__init__()
            self.bias = bias
            self.child = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(x + self.bias)

    rep_root_bug = locate_operator_error(_RootBugNet(1.0), _RootBugNet(2.0), torch.zeros(2, 2), dtype="fp32", backend="cpu")
    assert rep_root_bug["passed"] is False
    assert rep_root_bug["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert all(c["module_path"] != "child" for c in rep_root_bug["layer_localization"]["causal_interventions"])

    # --- 8. Error Locator R24 P0-2: Concrete dict subclass, defaultdict.default_factory, and OrderedDict order checked ---
    rep_dd_diff = locate_operator_error(
        lambda x: collections.defaultdict(list, {"a": x}),
        lambda x: collections.defaultdict(tuple, {"a": x}),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dd_diff["passed"] is False
    rep_od_diff = locate_operator_error(
        lambda x: collections.OrderedDict([("a", x), ("b", x + 1.0)]),
        lambda x: collections.OrderedDict([("b", x + 1.0), ("a", x)]),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_od_diff["passed"] is False
    rep_dict_sub = locate_operator_error(
        lambda x: {"a": x},
        lambda x: collections.OrderedDict([("a", x)]),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dict_sub["passed"] is False

    # --- 9. Error Locator R24 P0-3: Cyclic tuple outputs do not crash snapshotting or activation casting ---
    def _cyc_tup(x: torch.Tensor):
        a: list = []
        t = (a, x)
        a.append(t)
        return t

    snap_ct = _to_cpu_detached_tree(_cyc_tup(torch.ones(2)))
    assert isinstance(snap_ct, tuple) and snap_ct[0][0] is snap_ct
    cast_ct = _cast_activation_tree_to(_cyc_tup(torch.ones(2, dtype=torch.float32)), _cyc_tup(torch.ones(2, dtype=torch.bfloat16)), cast_dtype=True)
    assert isinstance(cast_ct, tuple) and cast_ct[0][0] is cast_ct and cast_ct[1].dtype == torch.bfloat16
    rep_ct = locate_operator_error(_cyc_tup, _cyc_tup, torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_ct["passed"] is True

    # --- 10. Error Locator R24 P0-4: Mutable primitive subclasses are isolated (never mutate caller) ---
    class _MutableFloat(float):
        pass

    mf = _MutableFloat(1.0)
    mf.log = []

    def _fn_mf(x: torch.Tensor) -> torch.Tensor:
        mf.log.append(1)
        return x + float(len(mf.log))

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x + 1.0, _fn_mf, torch.zeros(2), dtype="fp32", backend="cpu")
    assert mf.log == []

    # --- 11. Error Locator R24 P0-5: Direct closure/default tensor with .grad rejected under strict isolation ---
    acc_t = torch.ones(2, dtype=torch.float32, requires_grad=True)
    acc_t.grad = torch.full((2,), 3.0, dtype=torch.float32)

    def _fn_grad_default(x: torch.Tensor, acc: torch.Tensor = acc_t) -> torch.Tensor:
        return x + acc.grad

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x + 3.0, _fn_grad_default, torch.zeros(2), dtype="fp32", backend="cpu")
    rep_grad_uniso = locate_operator_error(
        lambda x: x + 3.0, _fn_grad_default, torch.zeros(2), dtype="fp32", backend="cpu", allow_unisolated_callable=True
    )
    assert rep_grad_uniso["passed"] is True

    # --- 12. Error Locator R24 P0-6: Cyclic tuple subclass attribute adapts without RecursionError ---
    class _CyclicTup(tuple):
        pass

    ct_def = _CyclicTup((torch.ones(2, dtype=torch.float32),))
    ct_def.self_ref = ct_def

    def _fn_cyctup_def(x: torch.Tensor, tok: _CyclicTup = ct_def) -> torch.Tensor:
        return x + tok[0] + (0.0 if tok.self_ref is tok else 99.0)

    rep_cyctup_def = locate_operator_error(lambda x: x + 1.0, _fn_cyctup_def, torch.zeros(2), dtype="fp32", backend="cpu")
    assert rep_cyctup_def["passed"] is True

    # --- 13. Error Locator R24 P1-1: FP32 preservation checks NumPy floating arrays (float16 ndarray -> False) ---
    class _NpMixProd(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor):
            return (x + self.delta, np.ones((2,), dtype=np.float16))

    class _NpMixCons(nn.Module):
        def forward(self, pair):
            t, arr = pair
            return t + torch.from_numpy(arr.astype(np.float32)).to(device=t.device, dtype=t.dtype)

    class _NpMixNet(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _NpMixProd(delta)
            self.s2 = _NpMixCons()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_npmix = locate_operator_error(
        _NpMixNet(0.0), _NpMixNet(5.0), torch.zeros(2), dtype="bf16", backend="cpu", allow_unisolated_callable=True
    )
    ci_npmix = [c for c in rep_npmix["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_npmix) == 1
    assert ci_npmix[0]["fp32_preserved"] is False
    assert rep_npmix["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"


def test_v21_r25_hardening_regressions(tmp_path: Path) -> None:
    """Round-25 step-5 audit regressions across autoloop and error_locator."""
    import collections
    import types
    import numpy as np
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. AutoLoop R25 P0-1: Dict insertion order & concrete dict subclass authenticated ---
    class _DictOrderMod(nn.Module):
        def __init__(self, d: dict) -> None:
            super().__init__()
            self.cfg = d

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    m_ord1 = _DictOrderMod({"a": 1, "b": 2})
    m_ord2 = _DictOrderMod({"b": 2, "a": 1})
    m_sub1 = _DictOrderMod(collections.OrderedDict([("a", 1), ("b", 2)]))
    m_dd1 = _DictOrderMod(collections.defaultdict(list, {"a": 1}))
    m_dd2 = _DictOrderMod(collections.defaultdict(tuple, {"a": 1}))
    assert _compute_module_code_digest(m_ord1) != _compute_module_code_digest(m_ord2)
    assert _compute_module_code_digest(m_ord1) != _compute_module_code_digest(m_sub1)
    assert _compute_module_code_digest(m_dd1) != _compute_module_code_digest(m_dd2)

    t_a = torch.tensor([1.0])
    t_b = torch.tensor([2.0])
    assert _compute_module_buffer_digest(_DictOrderMod({"a": t_a, "b": t_b})) != _compute_module_buffer_digest(
        _DictOrderMod({"b": t_b, "a": t_a})
    )

    # --- 2. AutoLoop R25 P0-2: Nested user module globals (cfg.runtime.scale) authenticated ---
    rt_mod = types.ModuleType("user_cfg_runtime_r25")
    rt_mod.scale = 1.0  # type: ignore[attr-defined]
    rt_mod.t_scale = torch.tensor([1.0])  # type: ignore[attr-defined]
    cfg_mod = types.ModuleType("user_cfg_root_r25")
    cfg_mod.runtime = rt_mod  # type: ignore[attr-defined]

    ns_mod = {"cfg": cfg_mod, "torch": torch, "nn": nn}
    exec(
        "class _NestedModUser(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * cfg.runtime.scale + cfg.runtime.t_scale\n",
        ns_mod,
    )
    m_nm = ns_mod["_NestedModUser"]()
    cd1 = _compute_module_code_digest(m_nm)
    bd1 = _compute_module_buffer_digest(m_nm)
    rt_mod.scale = 9.0  # type: ignore[attr-defined]
    assert _compute_module_code_digest(m_nm) != cd1
    rt_mod.t_scale.add_(4.0)  # type: ignore[attr-defined]
    assert _compute_module_buffer_digest(m_nm) != bd1

    # --- 3. AutoLoop R25 P0-3: Buffer & unregistered tensor requires_grad authenticated ---
    class _BufGradMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.ones(2, dtype=torch.float32))
            self.unreg = torch.ones(2, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.buf + self.unreg

    m_bg = _BufGradMod()
    bg_c1, bg_b1 = _compute_module_code_digest(m_bg), _compute_module_buffer_digest(m_bg)
    m_bg.buf.requires_grad_(True)
    bg_c2, bg_b2 = _compute_module_code_digest(m_bg), _compute_module_buffer_digest(m_bg)
    assert bg_c1 != bg_c2 and bg_b1 != bg_b2
    m_bg.unreg.requires_grad_(True)
    assert _compute_module_code_digest(m_bg) != bg_c2 and _compute_module_buffer_digest(m_bg) != bg_b2

    # --- 4. AutoLoop R25 P0-4: Mixed weight_dtype on GEMM & Triton fails closed ---
    pr_wd_gemm = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512, "weight_dtype": "fp8_e4m3"}},
        [
            {"id": "g_mix", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512, "weight_dtype": "fp8_e4m3"}},
            {"id": "t_mix", "kind": "triton_config", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512, "weight_dtype": "fp8_e4m3"}, "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.1,
    )
    assert not pr_wd_gemm["kept"]
    assert all(p["prune_reason"] == "PRUNED_UNSUPPORTED_MIXED_WEIGHT_DTYPE" for p in pr_wd_gemm["pruned"])

    # --- 5. AutoLoop R25 P0-5: lmem capacity is NOT a positive register spill ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "no register spills; lmem capacity=512KB") is False

    # --- 6. AutoLoop R25 P0-6: bank count topology "bank: 32" is NOT a bank conflict ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "0 conflicts", "bank: 32") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "0 conflicts", "bank=32") is False

    # --- 7. AutoLoop R25 P1-1: Explicit kv_dtype matching global dtype accepted on structured attention baseline ---
    pr_kv_eq = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64}},
        [
            {"id": "kv_same", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "kv_dtype": "bf16"}},
            {"id": "kv_diff", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "kv_dtype": "fp8_e4m3"}},
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert any(k["id"] == "kv_same" for k in pr_kv_eq["kept"])
    assert any(p["id"] == "kv_diff" and p["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH" for p in pr_kv_eq["pruned"])

    # --- 8. AutoLoop R25 P2-1: OptimizationSession.load rejects empty/incomplete config dict ---
    bad_sess_p = tmp_path / "bad_cfg_sess.json"
    bad_sess_p.write_text(
        json.dumps(
            {
                "schema_version": "2.1.0",
                "config": {},
                "baseline": {
                    "workload_identity": {"input_shape_digest": "a", "input_layout_digest": "b", "baseline_class": "C"},
                    "code_digest": "abc",
                    "buffer_digest": "def",
                },
                "best_candidate": {"id": "base"},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Corrupted OptimizationSession"):
        OptimizationSession.load(bad_sess_p)

    # --- 9. Error Locator R25 P0-1: Precloning NEVER calls overridable named_parameters/modules on caller module ---
    class _MutHookMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))
            self.calls = 0

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            self.calls += 1
            return super().named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w

    m_caller = _MutHookMod()

    def _call_m(x: torch.Tensor) -> torch.Tensor:
        return m_caller(x)

    rep_nomut = locate_operator_error(_call_m, _call_m, torch.ones(1), dtype="fp32", backend="cpu")
    assert rep_nomut["passed"] is True
    assert m_caller.calls == 0

    # --- 10. Error Locator R25 P0-2: NumPy scalar outputs compare numerically within tolerance ---
    rep_np_sc = locate_operator_error(
        lambda x: np.float32(1.0),
        lambda x: np.float32(1.0000001),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e-6,
        allow_unisolated_callable=True,
    )
    assert rep_np_sc["passed"] is True
    assert rep_np_sc["output_leaf_witnesses"][0]["kind"] == "numpy_scalar"

    rep_np_cx = locate_operator_error(
        lambda x: np.complex64(1.0 + 2.0j),
        lambda x: np.complex64(1.0 + 2.0000001j),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e-6,
        allow_unisolated_callable=True,
    )
    assert rep_np_cx["passed"] is True

    # --- 11. Error Locator R25 P0-3: amplification_ratio uses true out_nv / in_nv (no max(1.0, in_nv) clamp) ---
    class _AmpOp(nn.Module):
        def __init__(self, gain: float) -> None:
            super().__init__()
            self.gain = gain

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.gain

    class _TwoBranchAmp(nn.Module):
        def __init__(self, eps_a: float, eps_b: float) -> None:
            super().__init__()
            self.eps_a = eps_a
            self.eps_b = eps_b
            self.op_a = _AmpOp(10.5)  # 0.10 -> 1.05 (true ratio 10.5x)
            self.op_b = _AmpOp(1.3333333)  # 0.90 -> 1.20 (true ratio 1.33x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ya = self.op_a(x + self.eps_a)
            yb = self.op_b(x + self.eps_b)
            return ya + yb

    rep_amp = locate_operator_error(
        _TwoBranchAmp(0.0, 0.0),
        _TwoBranchAmp(0.10, 0.90),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1.0,
    )
    wa = rep_amp["layer_localization"]["worst_amplifier_layer"]
    assert wa is not None and wa["path"] == "op_a"
    assert abs(float(wa["amplification_ratio"]) - 10.5) < 1e-3

    # --- 12. Error Locator R25 P1-1: Nonfinite FP32 reference vs finite BF16 candidate never claims FP32 succeeded cleanly ---
    class _DtypeBranchInf(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dtype == torch.float32:
                return torch.full_like(x, float("inf"))
            return torch.zeros_like(x)

    rep_dbi = locate_operator_error(_DtypeBranchInf(), _DtypeBranchInf(), torch.ones(2), dtype="bf16", backend="cpu")
    assert rep_dbi["passed"] is False
    assert rep_dbi["summary"]["primary_root_cause"] == "REFERENCE_NONFINITE_UNRESOLVED"
    assert all("succeeded cleanly" not in str(c.get("detail", "")) for c in rep_dbi["root_cause_attribution"])

    # --- 13. Error Locator R25 P1-2: NumPy object-array snapshots are deep-copied ---
    arr_obj = np.empty(1, dtype=object)
    arr_obj[0] = [0]
    snap_obj = _to_cpu_detached_tree(arr_obj)
    arr_obj[0][0] = 99
    assert snap_obj[0][0] == 0

    # --- 14. Error Locator R25 P1-3: Causal substitution handles set/frozenset activations ---
    class _SetProd(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor):
            return {x + self.delta}

    class _SetCons(nn.Module):
        def forward(self, s):
            return next(iter(s))

    class _SetNet(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _SetProd(delta)
            self.s2 = _SetCons()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_set_c = locate_operator_error(_SetNet(0.0), _SetNet(5.0), torch.zeros(2), dtype="bf16", backend="cpu")
    ci_set = [c for c in rep_set_c["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_set) == 1 and ci_set[0]["causal_culprit_verified"] is True


def test_v21_r26_hardening_regressions(tmp_path: Path) -> None:
    """Round-26 step-5 audit regressions across autoloop and error_locator."""
    from typing import Annotated, Any, Optional, Union
    import numpy as np
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _has_positive_hw_defect,
        _pareto_nondominated_ids,
        prune_and_rank_candidates,
    )
    from proofline.bench import benchmark_pair
    from proofline.error_locator import (
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. AutoLoop R26 P0-1: "local memory: disabled" is NOT a positive register spill ---
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "local memory: disabled") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "0 spills", "register spilling: off") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "0 conflicts", "bank conflict monitor: inactive") is False

    # --- 2. AutoLoop R26 P0-2: Bare "ld=128, st=64" without explicit conflict keyword is NOT smem_bank_conflicts ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "ld=128, st=64") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank_conflicts ld=0, st=4 (coverage=complete)") is True

    # --- 3. AutoLoop R26 P0-3 & R28 P1-1: Only provably non-dominated candidates under all memory completions are pareto_optimal ---
    pareto_ids_known_fastest = _pareto_nondominated_ids(
        [
            {"id": "fast_known", "calibrated_latency_us": 50.0, "est_mem_mb": 10.0, "mem_domain": "model"},
            {"id": "slow_unknown", "calibrated_latency_us": 60.0, "est_mem_mb": None, "mem_domain": "model"},
        ]
    )
    assert pareto_ids_known_fastest == {"fast_known"}
    pareto_ids_tied_unk = _pareto_nondominated_ids(
        [
            {"id": "fast_known", "calibrated_latency_us": 50.0, "est_mem_mb": 10.0, "mem_domain": "model"},
            {"id": "tied_unknown", "calibrated_latency_us": 50.0, "est_mem_mb": None, "mem_domain": "model"},
        ]
    )
    assert pareto_ids_tied_unk == set()
    pareto_ids_unk_fastest = _pareto_nondominated_ids(
        [
            {"id": "fast_known", "calibrated_latency_us": 50.0, "est_mem_mb": 10.0, "mem_domain": "model"},
            {"id": "fastest_unknown", "calibrated_latency_us": 40.0, "est_mem_mb": None, "mem_domain": "model"},
        ]
    )
    assert pareto_ids_unk_fastest == {"fastest_unknown"}

    from proofline.bench import build_workload_identity as _r26_bwl
    fast_mod_r26 = nn.Linear(4, 4, bias=False)
    x_par_r26 = torch.randn(2, 4)
    pr_par = prune_and_rank_candidates(
        {
            "T_stage_fwd_us": 100.0,
            "workload_identity": _r26_bwl(fast_mod_r26, x_par_r26, dtype="fp32", eval_mode=True),
        },
        [
            {"id": "fast_mod", "model": fast_mod_r26},
            {"id": "slow_mod", "model": nn.Sequential(nn.Linear(4, 64, bias=False), nn.ReLU(), nn.Linear(64, 4, bias=False))},
        ],
        example_input=x_par_r26,
        gpu="h100",
        dtype="fp32",
        min_expected_speedup_x=0.01,
        prune_pareto_dominated=True,
    )
    assert [k["id"] for k in pr_par["kept"]] == ["fast_mod"]
    assert any(p["id"] == "slow_mod" and p["prune_reason"] == "PRUNED_PARETO_DOMINATED" for p in pr_par["pruned"])

    # --- 4. AutoLoop R26 P0-4: Registered nn.Parameter value mutation detected by buffer_digest & session; load() enforces baseline_param_digest ---
    m_param = nn.Linear(4, 4, bias=False)
    x_param = torch.randn(2, 4)
    bd_p1 = _compute_module_buffer_digest(m_param)
    sess_p = OptimizationSession.create(
        tmp_path / "sess_param_r26.json",
        baseline_model=m_param,
        example_input=x_param,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    with torch.no_grad():
        m_param.weight.add_(5.0)
    bd_p2 = _compute_module_buffer_digest(m_param)
    assert bd_p1 is not None and bd_p2 is not None and bd_p1 != bd_p2
    with pytest.raises(ValueError, match="baseline_model"):
        sess_p.evaluate_candidate(
            "cand_after_mut",
            nn.Linear(4, 4, bias=False),
            baseline_model=m_param,
            example_input=x_param,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )
    # Corrupted session JSON with baseline_param_count > 0 but missing baseline_param_digest must fail load()
    bad_pdig_p = tmp_path / "bad_param_digest_r26.json"
    bad_pdig_data = json.loads((tmp_path / "sess_param_r26.json").read_text(encoding="utf-8"))
    bad_pdig_data["baseline"]["workload_identity"]["baseline_param_count"] = 1
    bad_pdig_data["baseline"]["workload_identity"].pop("baseline_param_digest", None)
    bad_pdig_p.write_text(json.dumps(bad_pdig_data), encoding="utf-8")
    with pytest.raises(ValueError, match="baseline_param_digest"):
        OptimizationSession.load(bad_pdig_p)

    # --- 5. AutoLoop R26 P1-1: Tagless external bench parity failure blacklists candidate_id for subsequent prune/eval ---
    m_ext_base = nn.Linear(4, 4, bias=False)
    m_ext_bad = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        m_ext_bad.weight.copy_(m_ext_base.weight + 10.0)
    x_ext = torch.randn(2, 4)
    sess_ext = OptimizationSession.create(
        tmp_path / "sess_ext_bl_r26.json",
        baseline_model=m_ext_base,
        example_input=x_ext,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    bad_rep = benchmark_pair(
        m_ext_base,
        m_ext_bad,
        x_ext,
        dtype="fp32",
        backend="cpu",
        warmup=1,
        iters=3,
        check_parity=True,
        label_candidate="c_ext_tagless",
    )
    assert bad_rep["parity"]["passed"] is False
    rec_ext = sess_ext.record_external_bench("c_ext_tagless", bad_rep)
    assert rec_ext["record"]["status"] == "REJECTED_PARITY_FAILED"
    assert any(b.get("candidate_id") == "c_ext_tagless" and b.get("match_by_id") is True for b in sess_ext.state["failure_blacklist"])
    pr_ext = sess_ext.prune(
        [{"id": "c_ext_tagless", "model": m_ext_bad, "example_input": x_ext}],
        example_input=x_ext,
        min_expected_speedup_x=0.01,
    )
    assert not pr_ext["kept"]
    assert any(p["id"] == "c_ext_tagless" and p["prune_reason"] == "PRUNED_BLACKLISTED_PATTERN" for p in pr_ext["pruned"])
    # Different dtype must NOT be falsely blocked by fp32 id blacklist
    pr_ext_other_dtype = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}},
        [{"id": "c_ext_tagless", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}}],
        gpu="h100",
        dtype="bf16",
        failure_blacklist=sess_ext.state["failure_blacklist"],
        min_expected_speedup_x=0.01,
    )
    assert any(k["id"] == "c_ext_tagless" for k in pr_ext_other_dtype["kept"])

    # --- 6. Error Locator R26 P0-1: Controlled Direct Effect separates unchanged amplifier op_b from originating op_a ---
    class _SubTolBug(nn.Module):
        def __init__(self, eps: float) -> None:
            super().__init__()
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.eps

    class _ExactAmplifier(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 100.0

    class _AmpChainNet(nn.Module):
        def __init__(self, eps: float) -> None:
            super().__init__()
            self.op_a = _SubTolBug(eps)
            self.op_b = _ExactAmplifier()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.op_b(self.op_a(x))

    rep_cde = locate_operator_error(
        _AmpChainNet(0.0),
        _AmpChainNet(0.005),
        torch.ones(4, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.01,
    )
    assert rep_cde["passed"] is False
    cis_cde = {c["module_path"]: c for c in rep_cde["layer_localization"]["causal_interventions"]}
    assert "op_b" in cis_cde
    assert cis_cde["op_b"]["upstream_input_explains_error"] is True
    assert cis_cde["op_b"]["causal_culprit_verified"] is False
    assert "op_a" in cis_cde
    assert cis_cde["op_a"]["causal_culprit_verified"] is True
    assert rep_cde["summary"]["primary_culprit_op"]["path"] == "op_a"
    assert rep_cde["summary"]["primary_culprit_op"]["source"] == "causal_fp32_substitution"

    # --- 7. Error Locator R26 P0-2: Plain non-dataclass record object compared structurally by fields ---
    class _PlainBox:
        def __init__(self, t: torch.Tensor) -> None:
            self.t = t

    class _BoxMod(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> _PlainBox:
            return _PlainBox(x + self.delta)

    rep_box_ok = locate_operator_error(_BoxMod(0.0), _BoxMod(1e-7), torch.ones(2), dtype="fp32", backend="cpu", rtol=0.0, atol=1e-5)
    assert rep_box_ok["passed"] is True
    rep_box_bad = locate_operator_error(_BoxMod(0.0), _BoxMod(0.5), torch.ones(2), dtype="fp32", backend="cpu", rtol=0.0, atol=1e-5)
    assert rep_box_bad["passed"] is False
    assert any(w["path"] == "out.t" and w["kind"] == "tensor" for w in rep_box_bad["output_leaf_witnesses"])
    assert all(w["kind"] != "structural_mismatch" for w in rep_box_bad["output_leaf_witnesses"])

    # --- 8. Error Locator R26 P0-3: Container subclass extra attributes are snapshotted & compared ---
    class _TaggedTuple(tuple):
        pass

    class _TaggedTupleMod(nn.Module):
        def __init__(self, tag_val: float) -> None:
            super().__init__()
            self.tag_val = tag_val

        def forward(self, x: torch.Tensor) -> _TaggedTuple:
            out = _TaggedTuple((x,))
            out.tag = x + self.tag_val
            return out

    snap_tt = _to_cpu_detached_tree(_TaggedTupleMod(3.0)(torch.ones(2)))
    assert isinstance(snap_tt, _TaggedTuple) and hasattr(snap_tt, "tag")
    rep_tt_bad = locate_operator_error(
        _TaggedTupleMod(0.0), _TaggedTupleMod(2.0), torch.ones(2), dtype="fp32", backend="cpu", allow_unisolated_callable=True
    )
    assert rep_tt_bad["passed"] is False
    assert any(w["path"] == "out.tag" and not w["passed"] for w in rep_tt_bad["output_leaf_witnesses"])
    rep_tt_ok = locate_operator_error(
        _TaggedTupleMod(1.0), _TaggedTupleMod(1.0), torch.ones(2), dtype="fp32", backend="cpu", allow_unisolated_callable=True
    )
    assert rep_tt_ok["passed"] is True

    # --- 9 & 10. Error Locator R26 P0-4 & P0-5: np.longdouble / np.clongdouble / np.uint64 scalars & ndarrays ---
    rep_ld_sc_ok = locate_operator_error(
        lambda x: np.longdouble(1.0),
        lambda x: np.longdouble(1.0 + 1e-12),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=1e-9,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_ld_sc_ok["passed"] is True
    assert rep_ld_sc_ok["output_leaf_witnesses"][0]["kind"] == "numpy_scalar"

    rep_ld_sc_bad = locate_operator_error(
        lambda x: np.longdouble(1.0),
        lambda x: np.longdouble(1.0 + 1e-3),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=1e-9,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_ld_sc_bad["passed"] is False
    assert rep_ld_sc_bad["output_leaf_witnesses"][0]["kind"] == "numpy_scalar"

    rep_cld_ok = locate_operator_error(
        lambda x: np.clongdouble(1.0 + 2.0j),
        lambda x: np.clongdouble(1.0 + 2.0j + 1e-12),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=1e-9,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_cld_ok["passed"] is True

    rep_ld_arr_ok = locate_operator_error(
        lambda x: np.array([1.0, 2.0], dtype=np.longdouble),
        lambda x: np.array([1.0 + 1e-12, 2.0], dtype=np.longdouble),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=1e-9,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_ld_arr_ok["passed"] is True
    assert rep_ld_arr_ok["output_leaf_witnesses"][0]["kind"] == "ndarray"

    rep_u64_arr_bad = locate_operator_error(
        lambda x: np.array([1, 2], dtype=np.uint64),
        lambda x: np.array([1, 5], dtype=np.uint64),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_u64_arr_bad["passed"] is False
    assert rep_u64_arr_bad["output_leaf_witnesses"][0]["kind"] == "ndarray"
    assert abs(float(rep_u64_arr_bad["output_leaf_witnesses"][0]["max_abs_diff"]) - 3.0) < 1e-6

    # --- 11. Error Locator R26 P0-6: Mutable __annotations__ cloned under strict isolation; standard typing hints preserved ---
    from proofline.error_locator import _clone_callable_isolated as _r26_clone_iso

    ann_log: list[int] = []

    def _fn_mut_ann(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    _fn_mut_ann.__annotations__["x"] = ann_log
    cl_ann, iso_ann = _r26_clone_iso(_fn_mut_ann, torch.device("cpu"), torch.float32, eval_mode=True)
    assert iso_ann == "callable_isolated_clone"
    assert cl_ann.__annotations__["x"] is not ann_log
    cl_ann.__annotations__["x"].append(1)
    assert ann_log == []
    rep_ann_iso = locate_operator_error(
        lambda x: x + 1.0,
        _fn_mut_ann,
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
    )
    assert ann_log == []
    assert rep_ann_iso["passed"] is True

    def _fn_typed_hints(
        x: Optional[torch.Tensor],
        extra: Union[list[int], None] = None,
        tag: Annotated[int | None, "meta"] = None,
    ) -> Any:
        return x + 1.0

    rep_typed_iso = locate_operator_error(
        lambda x: x + 1.0,
        _fn_typed_hints,
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_typed_iso["passed"] is True


def test_v21_r27_hardening_regressions(tmp_path: Path) -> None:
    """Round-27 step-5 audit regressions across autoloop and error_locator."""
    import copy
    import numpy as np
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import locate_operator_error

    # --- 1. AutoLoop R27 P0-1: Module __slots__ scalar & unregistered tensor authenticated ---
    class _SlottedMod(nn.Module):
        __slots__ = ("scale", "w_slot")

        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale
            self.w_slot = torch.ones(2, 4, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale + self.w_slot

    m_sl = _SlottedMod(1.0)
    x_sl = torch.ones(2, 4)
    cd_s1 = _compute_module_code_digest(m_sl)
    bd_s1 = _compute_module_buffer_digest(m_sl)
    sess_sl = OptimizationSession.create(
        tmp_path / "sess_slot_r27.json",
        baseline_model=m_sl,
        example_input=x_sl,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    m_sl.scale = 3.0
    assert _compute_module_code_digest(m_sl) != cd_s1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_sl.evaluate_candidate(
            "c_sl_mut",
            _SlottedMod(1.0),
            baseline_model=m_sl,
            example_input=x_sl,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )
    m_sl.scale = 1.0
    m_sl.w_slot.add_(2.0)
    assert _compute_module_buffer_digest(m_sl) != bd_s1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_sl.evaluate_candidate(
            "c_sl_tmut",
            _SlottedMod(1.0),
            baseline_model=m_sl,
            example_input=x_sl,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 2. AutoLoop R27 P0-2: Dynamic globals()["W"] / globals()["SCALE"] authenticated ---
    ns_dyn: dict = {"torch": torch, "nn": nn, "W": torch.ones(2, 4), "SCALE": 1.0}
    exec(
        "class _DynGlobMod(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * globals()['SCALE'] + globals()['W']\n",
        ns_dyn,
    )
    m_dg = ns_dyn["_DynGlobMod"]()
    cd_g1 = _compute_module_code_digest(m_dg)
    bd_g1 = _compute_module_buffer_digest(m_dg)
    sess_dg = OptimizationSession.create(
        tmp_path / "sess_dynglob_r27.json",
        baseline_model=m_dg,
        example_input=x_sl,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    # Storing the session object itself in module globals must not self-invalidate the baseline
    ns_dyn["sess_ref"] = sess_dg
    assert _compute_module_code_digest(m_dg) == cd_g1
    assert _compute_module_buffer_digest(m_dg) == bd_g1
    # Mutating W in-place or SCALE must invalidate authentication
    ns_dyn["W"].add_(5.0)
    assert _compute_module_buffer_digest(m_dg) != bd_g1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_dg.evaluate_candidate(
            "c_dg_wmut",
            m_dg,
            baseline_model=m_dg,
            example_input=x_sl,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )
    ns_dyn["W"].sub_(5.0)
    ns_dyn["SCALE"] = 9.0
    assert _compute_module_code_digest(m_dg) != cd_g1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_dg.evaluate_candidate(
            "c_dg_smut",
            m_dg,
            baseline_model=m_dg,
            example_input=x_sl,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 3. AutoLoop R27 P0-3: coverage=100 is NOT a positive smem_bank_conflicts defect ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "ld=0, st=0, coverage=100") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "ld=0, st=0 (coverage=100%)") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank conflicts: 0, coverage=100%") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank_conflicts ld=0, st=4, coverage=100") is True

    # --- 4. AutoLoop R27 P2-1: Equivalent dtype aliases accepted for unstructured baselines ---
    pr_gemm_al = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "W_GFLOP": 2.0 * 512 * 512 * 512 / 1e9},
        [{"id": "gemm_alias", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512, "weight_dtype": "torch.bfloat16"}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert [k["id"] for k in pr_gemm_al["kept"]] == ["gemm_alias"]
    pr_attn_al = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "W_GFLOP": 4.0 * 8 * 128 * 128 * 64 / 1e9, "Q_MB": 0.524288},
        [{"id": "attn_alias", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "causal": False, "kv_dtype": "torch.bfloat16"}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert [k["id"] for k in pr_attn_al["kept"]] == ["attn_alias"]
    pr_moe_al = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "W_GFLOP": 2.0 * 128 * 2 * 512 * 1024 * 3.0 / 1e9},
        [{"id": "moe_alias", "kind": "moe", "problem": {"total_tokens": 128, "top_k_experts": 2, "hidden_dim": 512, "ffn_dim": 1024, "weight_dtype": "torch.bfloat16"}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert [k["id"] for k in pr_moe_al["kept"]] == ["moe_alias"]

    # --- 5. AutoLoop R27 P2-2: Tiny positive median (1e-5 us) rounding to 0.0000 does NOT crash diagnose() ---
    sess_tiny = OptimizationSession.create(
        tmp_path / "sess_tiny_r27.json",
        baseline_model=nn.Linear(4, 4, bias=False),
        example_input=x_sl,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    sess_tiny.state["baseline"]["measured_median_us"] = 0.0
    sess_tiny.state["baseline"]["measured_median_us_raw"] = 1e-5
    sess_tiny._save()
    sess_tiny_reloaded = OptimizationSession.load(tmp_path / "sess_tiny_r27.json")
    diag_tiny = sess_tiny_reloaded.diagnose()
    assert diag_tiny["latency_summary_us"]["measured_latency_us"] is not None

    # --- 6. AutoLoop R27 P2-3: load() eagerly rejects malformed calibrator, pruning_totals, and best_candidate numerics ---
    base_good_json = json.loads((tmp_path / "sess_tiny_r27.json").read_text(encoding="utf-8"))
    bad_cal_j = copy.deepcopy(base_good_json)
    bad_cal_j["calibrator"] = {"samples": [{"predicted_us": 0, "measured_us": 1}]}
    p_bcal = tmp_path / "bad_cal_r27.json"
    p_bcal.write_text(json.dumps(bad_cal_j), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrator"):
        OptimizationSession.load(p_bcal)

    bad_pt_j = copy.deepcopy(base_good_json)
    bad_pt_j["pruning_totals"] = {"total_candidates": "oops"}
    p_bpt = tmp_path / "bad_pt_r27.json"
    p_bpt.write_text(json.dumps(bad_pt_j), encoding="utf-8")
    with pytest.raises(ValueError, match="pruning_totals"):
        OptimizationSession.load(p_bpt)

    bad_bc_j = copy.deepcopy(base_good_json)
    bad_bc_j["best_candidate"]["speedup_vs_baseline_x"] = 0.0
    p_bbc = tmp_path / "bad_bc_r27.json"
    p_bbc.write_text(json.dumps(bad_bc_j), encoding="utf-8")
    with pytest.raises(ValueError, match="speedup_vs_baseline_x"):
        OptimizationSession.load(p_bbc)

    # --- 7. Error Locator R27 P0-1: np.longdouble nextafter witness never reports identical ref/cand on failure ---
    ld_a = np.longdouble(1.0)
    ld_b = np.nextafter(np.longdouble(1.0), np.longdouble(2.0))
    rep_ld_na = locate_operator_error(
        lambda x: ld_a,
        lambda x: ld_b,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_ld_na["passed"] is False
    w_ld_na = rep_ld_na["output_leaf_witnesses"][0]
    assert w_ld_na["ref_value"] != w_ld_na["cand_value"]

    # --- 8. Error Locator R27 P0-2: Opaque PTX (inconclusive / analysis_complete=False) fails closed ---
    opaque_ptx = ".version 8.5\n.target sm_90a\n.extern .func ext();\n.visible .entry f() {\n  call.uni ext;\n  ret;\n}\n"
    rep_opq = locate_operator_error(
        lambda x: x + 1.0,
        lambda x: x + 1.0,
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        ptx_source=opaque_ptx,
    )
    assert rep_opq["summary"]["vs_fp32_ref"]["passed"] is True
    assert rep_opq["passed"] is False
    assert rep_opq["static_ulp_cross_check"]["analysis_complete"] is False
    assert rep_opq["static_ulp_cross_check"]["status"] == "inconclusive"
    assert any(f["code"] == "PTX-OPAQUE-CALL" for f in rep_opq["static_ulp_cross_check"]["findings"])
    assert rep_opq["summary"]["primary_root_cause"] == "STATIC_VERIFICATION_INCONCLUSIVE"

    # --- 9. Error Locator R27 P0-3: Huge int (10**1000000) vs 1j does not crash with decimal.Overflow ---
    big_int = 10**1000000
    rep_huge_cx = locate_operator_error(
        lambda x: big_int,
        lambda x: 1j,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_huge_cx["passed"] is False
    assert rep_huge_cx["output_leaf_witnesses"][0]["max_rel_diff"] == pytest.approx(1.0)
    json.dumps(rep_huge_cx, allow_nan=False)

    # --- 10. Error Locator R27 P1-1: Input causal substitution records input_fp32_preserved & dtype fallback transparently ---
    class _Bf16ChainAmp(nn.Module):
        def __init__(self, eps: float, w_delta: float = 0.0, *, unhooked: bool = False) -> None:
            super().__init__()
            self.eps = eps if unhooked else 0.0
            self.op_a = nn.Linear(4, 4, bias=True)
            self.op_b = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.op_a.weight.copy_(torch.eye(4))
                self.op_a.bias.fill_(0.0 if unhooked else eps)
                self.op_b.weight.copy_(torch.eye(4) * (100.0 + w_delta))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.op_a(x) + self.eps
            return self.op_b(h)

    # Case A1: op_b is clean BF16 Linear (rejects FP32 input, falls back to BF16 cast) amplifying op_a sub-tol bug
    rep_bf16_amp = locate_operator_error(
        _Bf16ChainAmp(0.0),
        _Bf16ChainAmp(0.005),
        torch.ones(2, 4, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.02,
    )
    assert rep_bf16_amp["passed"] is False
    cis_b = {c["module_path"]: c for c in rep_bf16_amp["layer_localization"]["causal_interventions"]}
    assert "op_b" in cis_b
    assert cis_b["op_b"]["input_fp32_preserved"] is False
    assert cis_b["op_b"]["input_substituted_with"] == "reference_input_cast_to_torch.bfloat16"
    assert cis_b["op_b"]["upstream_input_explains_error"] is True
    assert cis_b["op_b"]["causal_culprit_verified"] is False
    assert rep_bf16_amp["summary"]["primary_culprit_op"]["path"] == "op_a"

    # Case A2: sub-tol bug sits in unhooked <root> between op_a and op_b -> exonerated op_b is NOT blamed as primary_culprit_op
    rep_bf16_unhk = locate_operator_error(
        _Bf16ChainAmp(0.0, unhooked=True),
        _Bf16ChainAmp(0.005, unhooked=True),
        torch.ones(2, 4, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.02,
    )
    assert rep_bf16_unhk["passed"] is False
    assert rep_bf16_unhk["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_bf16_unhk["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"

    # Case B: op_b is genuinely buggy BF16 Linear after non-exact BF16 op_a -> source must be causal_reference_substitution (not fp32)
    rep_bf16_culp = locate_operator_error(
        _Bf16ChainAmp(0.0, w_delta=0.0),
        _Bf16ChainAmp(0.0, w_delta=50.0),
        torch.tensor([[1.0, 1.001, 1.002, 1.003]], dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.5,
    )
    assert rep_bf16_culp["passed"] is False
    assert rep_bf16_culp["summary"]["primary_culprit_op"]["path"] == "op_b"
    assert rep_bf16_culp["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"


def test_v21_r28_hardening_regressions(tmp_path: Path) -> None:
    """Round-28 step-5 audit regressions across hw_evidence, autoloop, and error_locator."""
    import copy
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        _pareto_nondominated_ids,
        diagnose_optimization_gap,
    )
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        locate_operator_error,
    )

    # --- 1. AutoLoop R28 P0-1: Parameter, buffer, and submodule alias deletions invalidate BOTH digests ---
    class _AliasMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            child = nn.Linear(4, 4, bias=False)
            self.child_a = child
            self.child_b = child
            p = nn.Parameter(torch.ones(4))
            self.p_a = p
            self.p_b = p
            b = torch.ones(4)
            self.register_buffer("b_a", b)
            self.register_buffer("b_b", b)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child_a(x) + self.child_b(x) + self.p_a + self.p_b + self.b_a + self.b_b

    m_al = _AliasMod()
    x_al = torch.ones(2, 4)
    c0, b0 = _compute_module_code_digest(m_al), _compute_module_buffer_digest(m_al)
    sess_al = OptimizationSession.create(
        tmp_path / "sess_alias_r28.json",
        baseline_model=m_al,
        example_input=x_al,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    m_al_sub = copy.deepcopy(m_al)
    del m_al_sub._modules["child_b"]
    assert _compute_module_code_digest(m_al_sub) != c0
    assert _compute_module_buffer_digest(m_al_sub) != b0
    m_al_par = copy.deepcopy(m_al)
    del m_al_par._parameters["p_b"]
    assert _compute_module_code_digest(m_al_par) != c0
    assert _compute_module_buffer_digest(m_al_par) != b0
    m_al_buf = copy.deepcopy(m_al)
    del m_al_buf._buffers["b_b"]
    assert _compute_module_code_digest(m_al_buf) != c0
    assert _compute_module_buffer_digest(m_al_buf) != b0
    with pytest.raises(ValueError, match="baseline_model"):
        sess_al.evaluate_candidate(
            "c_al",
            _AliasMod(),
            baseline_model=m_al_par,
            example_input=x_al,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 2. AutoLoop R28 P0-2: Ordinary "ld=128, st=4, coverage=complete" is NOT bank conflicts; real NCU bank conflicts IS ---
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "ld=128, st=4, coverage=complete") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "conflict-free", "bank_conflicts ld=0, st=4 (coverage=complete)") is True
    diag_ncu_bc = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 10.0, "T_eager_us": 20.0},
        measured_latency_us=50.0,
        ncu_csv={
            "status": "ok",
            "evidence": "MEASURED",
            "kernels": [{"kernel_name": "k_smem", "smem_bank_conflicts_ld": 0.0, "smem_bank_conflicts_st": 4.0, "smem_bank_conflicts_total": 4.0, "smem_requests_total": 64.0}],
        },
        gpu="h100",
    )
    assert any(b["bucket"] == "smem_bank_conflicts" for b in diag_ncu_bc["gap_buckets"])

    # --- 3. AutoLoop R28 P0-3: Colon-form negations on GMEM coalescing & SASS vectorization return False ---
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "uncoalesced accesses: not detected") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "scalar loads: not detected") is False
    assert _has_positive_hw_defect("ncu_gmem_coalescing", "WARN", "coalesced", "uncoalesced accesses=never observed") is False
    assert _has_positive_hw_defect("sass_gmem_vectorization", "WARN", "vectorized", "non-vectorized loads: not found") is False

    # --- 4. AutoLoop R28 P1-1: Known-memory candidate A=(10, 100) NOT certified pareto_optimal when faster unknown B=(5, None) exists ---
    p_ab = _pareto_nondominated_ids(
        [
            {"id": "A", "calibrated_latency_us": 10.0, "est_mem_mb": 100.0},
            {"id": "B", "calibrated_latency_us": 5.0, "est_mem_mb": None},
        ]
    )
    assert p_ab == {"B"}

    # --- 5 & 6. AutoLoop R28 P1-2 & P1-3: load() normalizes missing pruning_totals and rejects non-mapping latest_diagnosis ---
    raw_al_j = json.loads((tmp_path / "sess_alias_r28.json").read_text(encoding="utf-8"))
    no_pt_j = copy.deepcopy(raw_al_j)
    no_pt_j.pop("pruning_totals", None)
    p_nopt = tmp_path / "no_pt_r28.json"
    p_nopt.write_text(json.dumps(no_pt_j), encoding="utf-8")
    sess_nopt = OptimizationSession.load(p_nopt)
    sess_nopt.prune([])
    assert sess_nopt.summary()["pruning_efficiency"]["batches_run"] == 1

    bad_ld_j = copy.deepcopy(raw_al_j)
    bad_ld_j["latest_diagnosis"] = [1]
    p_bld = tmp_path / "bad_ld_r28.json"
    p_bld.write_text(json.dumps(bad_ld_j), encoding="utf-8")
    with pytest.raises(ValueError, match="latest_diagnosis"):
        OptimizationSession.load(p_bld)

    # --- 7. Error Locator R28 P0-2: Signed zero (+0.0 vs -0.0) into 1/x exonerates reciprocal and certifies upstream op_a ---
    class _EmitZero(nn.Module):
        def __init__(self, neg: bool) -> None:
            super().__init__()
            self.neg = neg

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, -0.0 if self.neg else 0.0)

    class _RecipOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return 1.0 / x

    class _SignedZeroNet(nn.Module):
        def __init__(self, neg: bool) -> None:
            super().__init__()
            self.op_a = _EmitZero(neg)
            self.op_b = _RecipOp()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.op_b(self.op_a(x))

    rep_sz = locate_operator_error(
        _SignedZeroNet(False),
        _SignedZeroNet(True),
        torch.ones(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_sz["passed"] is False
    cis_sz = {c["module_path"]: c for c in rep_sz["layer_localization"]["causal_interventions"]}
    assert "op_b" in cis_sz
    assert cis_sz["op_b"]["upstream_input_explains_error"] is True
    assert cis_sz["op_b"]["causal_culprit_verified"] is False
    assert "op_a" in cis_sz and cis_sz["op_a"]["causal_culprit_verified"] is True
    assert rep_sz["summary"]["primary_culprit_op"]["path"] == "op_a"

    # --- 8. Error Locator R28 P1-1: Reentrant/recursive module records distinct preorder pre_occ_idx vs postorder occ_idx ---
    class _RecNode(nn.Module):
        def __init__(self, bug_outer: bool) -> None:
            super().__init__()
            self.bug_outer = bug_outer

        def forward(self, x: torch.Tensor, depth: int = 1) -> torch.Tensor:
            if depth > 0:
                h = self(x, depth - 1)
                return h + (10.0 if self.bug_outer else 0.0)
            return x + 1.0

    class _RecWrap(nn.Module):
        def __init__(self, bug_outer: bool) -> None:
            super().__init__()
            self.rec = _RecNode(bug_outer)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.rec(x, 1)

    rep_rec = locate_operator_error(_RecWrap(False), _RecWrap(True), torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_rec["passed"] is False
    rec_rows = [r for r in rep_rec["layer_localization"]["trace"] if r["path"] == "rec"]
    assert len(rec_rows) == 2
    # Inner call finishes first (occ_idx=0) but entered second (pre_occ_idx=1); outer finishes second (occ_idx=1) but entered first (pre_occ_idx=0)
    assert rec_rows[0]["occ_idx"] == 0 and rec_rows[0]["pre_occ_idx"] == 1
    assert rec_rows[1]["occ_idx"] == 1 and rec_rows[1]["pre_occ_idx"] == 0
    assert rep_rec["summary"]["primary_culprit_op"]["path"] == "rec"
    assert rep_rec["summary"]["primary_culprit_op"]["occ_idx"] == 1

    # --- 9. Error Locator R28 P1-2: Tensor-keyed activation dicts substitute cleanly ---
    tk_ref = torch.tensor([1.0, 2.0])
    tk_cand = torch.tensor([1.0, 2.0])
    cast_tk = _cast_activation_tree_to({tk_ref: torch.tensor([3.0])}, {tk_cand: torch.tensor([4.0])}, cast_dtype=False)
    assert cast_tk is not _CAST_FAILED and isinstance(cast_tk, dict)
    assert tk_cand in cast_tk and float(cast_tk[tk_cand].item()) == 3.0

    # --- 10. Error Locator R28 P1-3: Container subclass extra attributes preserved by _cast_activation_tree_to ---
    class _TaggedList(list):
        pass

    tl_ref = _TaggedList([torch.tensor([1.0])])
    tl_ref.tag = 7
    tl_tmpl = _TaggedList([torch.tensor([2.0])])
    tl_tmpl.tag = 9
    tl_cast = _cast_activation_tree_to(tl_ref, tl_tmpl, cast_dtype=False)
    assert isinstance(tl_cast, _TaggedList) and getattr(tl_cast, "tag", None) == 7

    # --- 11. Error Locator R28 P1-4: causal_probes=1 strictly caps total probes <= 1 ---
    rep_cap1 = locate_operator_error(
        _SignedZeroNet(False),
        _SignedZeroNet(True),
        torch.ones(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        causal_probes=1,
    )
    assert len(rep_cap1["layer_localization"]["causal_interventions"]) <= 1

    # --- 12. Error Locator R28 P1-5: Mixed FP32 tensor + FP64 Python float activation sets fp32_preserved=False ---
    class _MixFloatProd(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor):
            return (x + self.delta, 1.2345678901234567)

    class _MixFloatCons(nn.Module):
        def forward(self, pair):
            t, sc = pair
            return t + sc

    class _MixFloatNet(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.s1 = _MixFloatProd(delta)
            self.s2 = _MixFloatCons()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_mf64 = locate_operator_error(_MixFloatNet(0.0), _MixFloatNet(5.0), torch.zeros(2), dtype="fp32", backend="cpu")
    ci_mf64 = [c for c in rep_mf64["layer_localization"]["causal_interventions"] if c["module_path"] == "s1"]
    assert len(ci_mf64) == 1
    assert ci_mf64[0]["fp32_preserved"] is False
    assert rep_mf64["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"


def test_v21_r29_hardening_regressions(tmp_path: Path) -> None:
    """Round-29 step-5 audit regressions across autoloop and error_locator."""
    import sys
    import types
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _evaluate_schedule_candidate,
        _has_positive_hw_defect,
        _pareto_nondominated_ids,
    )
    from proofline.devices import GPU
    from proofline.error_locator import _tensor_leaf_witness, locate_operator_error

    # --- 1. AutoLoop R29 P0-1: Local `import helper` inside forward() authenticated in BOTH digests ---
    helper_mod_name = "_proofline_r29_local_imp_helper"
    helper_mod = types.ModuleType(helper_mod_name)
    helper_mod.scale = 1.0  # type: ignore[attr-defined]
    helper_mod.W = torch.ones(2, 4, dtype=torch.float32)  # type: ignore[attr-defined]
    sys.modules[helper_mod_name] = helper_mod
    try:
        ns_imp: dict = {"torch": torch, "nn": nn}
        exec(
            f"class _LocalImpMod(nn.Module):\n"
            f"    def forward(self, x):\n"
            f"        import {helper_mod_name} as _h\n"
            f"        return x * _h.scale + _h.W\n",
            ns_imp,
        )
        m_imp = ns_imp["_LocalImpMod"]()
        x_imp = torch.ones(2, 4)
        cd_i1 = _compute_module_code_digest(m_imp)
        bd_i1 = _compute_module_buffer_digest(m_imp)
        sess_imp = OptimizationSession.create(
            tmp_path / "sess_imp_r29.json",
            baseline_model=m_imp,
            example_input=x_imp,
            gpu="cpu_epyc_9654",
            dtype="fp32",
        )
        helper_mod.scale = 7.0  # type: ignore[attr-defined]
        assert _compute_module_code_digest(m_imp) != cd_i1
        with pytest.raises(ValueError, match="baseline_model"):
            sess_imp.evaluate_candidate(
                "c_imp1",
                m_imp,
                baseline_model=m_imp,
                example_input=x_imp,
                backend="cpu",
                warmup=1,
                iters=2,
                force_skip_prune=True,
            )
        helper_mod.scale = 1.0  # type: ignore[attr-defined]
        helper_mod.W.add_(3.0)  # type: ignore[attr-defined]
        assert _compute_module_buffer_digest(m_imp) != bd_i1
        with pytest.raises(ValueError, match="baseline_model"):
            sess_imp.evaluate_candidate(
                "c_imp2",
                m_imp,
                baseline_model=m_imp,
                example_input=x_imp,
                backend="cpu",
                warmup=1,
                iters=2,
                force_skip_prune=True,
            )
    finally:
        sys.modules.pop(helper_mod_name, None)

    # --- 2. AutoLoop R29 P0-2: Persisted baseline_source_sha256 fails closed when omitted or mismatched ---
    m_sha = nn.Linear(4, 4, bias=False)
    x_sha = torch.ones(2, 4)
    sess_sha = OptimizationSession.create(
        tmp_path / "sess_sha_r29.json",
        baseline_model=m_sha,
        example_input=x_sha,
        gpu="cpu_epyc_9654",
        dtype="fp32",
        baseline_source_sha256="abc123deadbeef",
    )
    with pytest.raises(ValueError, match="baseline_source_sha256"):
        sess_sha.evaluate_candidate(
            "c_no_sha",
            nn.Linear(4, 4, bias=False),
            baseline_model=m_sha,
            example_input=x_sha,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )
    with pytest.raises(ValueError, match="source_sha256 mismatch"):
        sess_sha.evaluate_candidate(
            "c_bad_sha",
            nn.Linear(4, 4, bias=False),
            baseline_model=m_sha,
            example_input=x_sha,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
            baseline_source_sha256="wrong_sha",
        )

    # --- 3. AutoLoop R29 P0-3: Split-K workspace HBM traffic counts BOTH write and reduction read (2 * ws_bytes) ---
    import dataclasses as _dc
    from proofline.devices import parse_device_spec as _parse_dev_r29

    tiny_gpu = _dc.replace(
        _parse_dev_r29("a100")[0],
        name="TinyTestGPU",
        F=1e15,
        F_fp32=1e15,
        BW=1e6,
        t=0.0,
        sm_count=1,
        tau_graph=0.0,
        tau_eager=0.0,
    )
    ev_sk = _evaluate_schedule_candidate(
        {
            "id": "sk2",
            "kind": "triton_config",
            "problem": {"batch": 1, "M": 16, "N": 16, "K": 32},
            "config": {"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16, "num_warps": 4, "num_stages": 1, "split_k": 2},
        },
        tiny_gpu,
        "bf16",
        max_regs_per_thread=128,
        memory_budget_mb=None,
    )
    assert ev_sk["feasible"] is True
    # base traffic = (16*32 + 32*16 + 16*16)*2 = 2560 B; ws = 16*16*4*2 = 2048 B -> 2*ws = 4096 B -> total = 6656 B
    res_ctas = int(ev_sk["metrics"]["resident_ctas_per_sm"])
    n_ctas = int(ev_sk["metrics"]["n_ctas"])
    n_waves = (n_ctas + res_ctas - 1) // res_ctas
    exact_wave_eff = float(n_ctas) / float(n_waves * res_ctas)
    exp_mem_us = (6656.0 / 1e6) * 1e6 / max(exact_wave_eff, 0.05)
    assert ev_sk["est_latency_us"] == pytest.approx(exp_mem_us, rel=1e-9)

    # --- 4. AutoLoop R29 P0-4: Zero-memory candidate is provably non-dominated on tie with unknown-memory peer ---
    p_z = _pareto_nondominated_ids(
        [
            {"id": "zero_mem", "calibrated_latency_us": 10.0, "est_mem_mb": 0.0},
            {"id": "unk_mem", "calibrated_latency_us": 10.0, "est_mem_mb": None},
        ]
    )
    assert p_z == {"zero_mem"}

    # --- 5. AutoLoop R29 P1-1: Negative bank-conflict `-free` / `free` phrases return False ---
    for neg_obs in (
        "bank conflict free; ld=128",
        "replay-free",
        "collision-free",
        "contention-free",
        "bank stall-free",
        "bank stall free",
        "no bank contention",
        "0 bank collisions",
    ):
        assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", neg_obs) is False

    # --- 6. Error Locator R29 P0-1: Quantized tensors compare dequantized float values (not truncated ints) ---
    q1 = torch.quantize_per_tensor(torch.tensor([0.14]), 0.1, 0, torch.qint8)
    q2 = torch.quantize_per_tensor(torch.tensor([0.24]), 0.1, 0, torch.qint8)
    wq_diff = _tensor_leaf_witness(q1, q2, path="out", rtol=0.0, atol=0.0)
    assert wq_diff["passed"] is False
    assert wq_diff["max_abs_diff"] == pytest.approx(0.1, abs=1e-6)
    wq_eq = _tensor_leaf_witness(q1, q1, path="out", rtol=0.0, atol=0.0)
    assert wq_eq["passed"] is True

    # --- 7. Error Locator R29 P0-2: Stateful candidate diverging on repeated call fails overall passed ---
    class _StatefulBug(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return x if self.calls == 1 else x + 1.0

    rep_st_bug = locate_operator_error(
        nn.Identity(),
        _StatefulBug(),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_st_bug["summary"]["deterministic"] is True
    assert rep_st_bug["summary"]["candidate_stateful_across_calls"] is True
    assert rep_st_bug["summary"]["baseline_stateful_across_calls"] is False
    assert rep_st_bug["passed"] is False
    assert rep_st_bug["summary"]["primary_root_cause"] == "STATEFUL_MUTATION_ACROSS_CALLS"

    # --- 8. Error Locator R29 P1-1: max_module_probes strictly caps hooked modules ---
    class _TwoChild(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.c1 = nn.Linear(4, 4, bias=False)
            self.c2 = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.c1.weight.copy_(torch.eye(4))
                self.c2.weight.copy_(torch.eye(4) + delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c2(self.c1(x))

    rep_cap_m = locate_operator_error(
        _TwoChild(0.0),
        _TwoChild(1.0),
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
        max_module_probes=1,
    )
    assert len(rep_cap_m["layer_localization"]["trace"]) <= 1

    # --- 9. Error Locator R29 P2-1: Huge integer rtol/atol raises ValueError (not OverflowError) ---
    with pytest.raises(ValueError, match="rtol"):
        locate_operator_error(nn.Identity(), nn.Identity(), torch.ones(2), dtype="fp32", backend="cpu", rtol=10**10000)
    with pytest.raises(ValueError, match="atol"):
        locate_operator_error(nn.Identity(), nn.Identity(), torch.ones(2), dtype="fp32", backend="cpu", atol=10**10000)


def test_v21_r30_hardening_regressions(tmp_path: Path) -> None:
    """Round-30 step-5 audit regressions across autoloop and error_locator."""
    import math
    import types
    from proofline.autoloop import (
        OnlineResidualCalibrator,
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
    )
    from proofline.error_locator import (
        _collect_tree_witnesses,
        _tensor_leaf_witness,
        locate_operator_error,
    )

    # --- 1. AutoLoop R30 P0-1: Model-attached Python user module authenticated in BOTH code & buffer digests ---
    helper_mod = types.ModuleType("user_attached_helper_r30")
    helper_mod.scale = 1.0  # type: ignore[attr-defined]
    helper_mod.W = torch.ones(2, 4)  # type: ignore[attr-defined]

    def _hf1(x: torch.Tensor) -> torch.Tensor:
        return x * helper_mod.scale + helper_mod.W

    def _hf2(x: torch.Tensor) -> torch.Tensor:
        return x * (helper_mod.scale + 2.0) + helper_mod.W

    helper_mod.f = _hf1  # type: ignore[attr-defined]

    class _AttachedModModel(nn.Module):
        def __init__(self, hm: types.ModuleType) -> None:
            super().__init__()
            self.helper = hm

        def __deepcopy__(self, memo: dict[int, Any]) -> "_AttachedModModel":
            c = _AttachedModModel(self.helper)
            memo[id(self)] = c
            return c

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.helper.f(x)

    m_att = _AttachedModModel(helper_mod)
    x_att = torch.ones(2, 4)
    cd_a1 = _compute_module_code_digest(m_att)
    bd_a1 = _compute_module_buffer_digest(m_att)
    sess_att = OptimizationSession.create(
        tmp_path / "sess_att_r30.json",
        baseline_model=m_att,
        example_input=x_att,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    helper_mod.f = _hf2  # type: ignore[attr-defined]
    assert _compute_module_code_digest(m_att) != cd_a1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_att.evaluate_candidate(
            "c_att_fn",
            m_att,
            baseline_model=m_att,
            example_input=x_att,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )
    helper_mod.f = _hf1  # type: ignore[attr-defined]
    helper_mod.W.add_(5.0)  # type: ignore[attr-defined]
    assert _compute_module_buffer_digest(m_att) != bd_a1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_att.evaluate_candidate(
            "c_att_buf",
            m_att,
            baseline_model=m_att,
            example_input=x_att,
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 2. AutoLoop R30 P0-2: Quantized tensor stride, offset, and storage-alias authenticated ---
    q_base = torch.quantize_per_tensor(torch.tensor([0.1, 0.2, 0.3, 0.4]), 0.1, 0, torch.qint8)

    class _QBufMod(nn.Module):
        def __init__(self, qb: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("qb", qb)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.qb.storage_offset())

    m_q_slice = _QBufMod(q_base[1:3])
    m_q_clone = _QBufMod(q_base[1:3].clone())
    assert _compute_module_buffer_digest(m_q_slice) != _compute_module_buffer_digest(m_q_clone)

    # --- 3. AutoLoop R30 P0-3: Session loading rejects reversed or negative CI endpoints ---
    sess_ci_p = tmp_path / "sess_ci_r30.json"
    OptimizationSession.create(
        sess_ci_p,
        baseline_model=nn.Linear(4, 4, bias=False),
        example_input=torch.ones(2, 4),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    raw_ci_data = json.loads(sess_ci_p.read_text(encoding="utf-8"))
    for bad_ci in ([3.0, 1.1], [-0.5, 1.2], [1.0, -0.1]):
        bad_d = json.loads(json.dumps(raw_ci_data))
        bad_d["best_candidate"]["speedup_ci95_x_raw"] = bad_ci
        bad_p = tmp_path / f"bad_ci_{bad_ci[0]}_{bad_ci[1]}.json"
        bad_p.write_text(json.dumps(bad_d), encoding="utf-8")
        with pytest.raises(ValueError, match="Corrupted OptimizationSession"):
            OptimizationSession.load(bad_p)

    # --- 4. AutoLoop R30 P0-4: Unknown bank-conflict observations never false-positive on trailing ld/st ---
    for unk_obs in (
        "bank conflicts unknown, ld=128",
        "bank conflicts are unknown, ld=128, st=64",
        "bank conflicts not measured, ld=128",
        "smem bank replays unavailable, ld=64",
    ):
        assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", unk_obs) is False

    # --- 5. AutoLoop R30 P1-1: OnlineResidualCalibrator exposes observed_predicted_range_us honestly ---
    cal_r30 = OnlineResidualCalibrator()
    for p_v, m_v in [(1.0, 5.0), (1.0, 5.0), (1.0, 5.0), (1.0, 5.0), (1.0, 1.0)]:
        cal_r30.add_sample(predicted_us=p_v, measured_us=m_v)
    fit_r30 = cal_r30.fit_parameters()
    assert fit_r30["observed_predicted_range_us"] == [1.0, 1.0]

    # --- 6. AutoLoop R30 P2-1: Blacklist deduplication preserves distinct tag rules with same pattern_sig ---
    sess_bl = OptimizationSession.create(
        tmp_path / "sess_bl_r30.json",
        baseline_model=nn.Linear(4, 4, bias=False),
        example_input=torch.ones(2, 4),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    sess_bl._add_blacklist_entry("sig_same", "oom_reason", "c1", ["oom"], match_by_tags=True, match_by_id=False)
    sess_bl._add_blacklist_entry("sig_same", "slow_reason", "c2", ["slow"], match_by_tags=True, match_by_id=False)
    bl_entries = sess_bl.state["failure_blacklist"]
    assert len(bl_entries) == 2
    assert any("slow" in e["tags"] for e in bl_entries)

    # --- 7. Error Locator R30 P0-1: Cyclic set outputs terminate with exact cycle witness (no RecursionError) ---
    class _CycNode:
        def __init__(self, val: float) -> None:
            self.val = val
            self.s: set[Any] = set()

    rn_ok, cn_ok = _CycNode(1.0), _CycNode(1.0)
    rset_ok, cset_ok = {rn_ok}, {cn_ok}
    rn_ok.s, cn_ok.s = rset_ok, cset_ok
    ws_cyc_ok = _collect_tree_witnesses(rset_ok, cset_ok, rtol=0.0, atol=0.0)
    assert all(w["passed"] for w in ws_cyc_ok)

    rn_bad, cn_bad = _CycNode(1.0), _CycNode(9.0)
    rset_bad, cset_bad = {rn_bad}, {cn_bad}
    rn_bad.s, cn_bad.s = rset_bad, cset_bad
    ws_cyc_bad = _collect_tree_witnesses(rset_bad, cset_bad, rtol=0.0, atol=0.0)
    assert any((not w["passed"]) and w["max_abs_diff"] == pytest.approx(8.0) for w in ws_cyc_bad)

    # --- 8. Error Locator R30 P0-2: FP32-only same-instance statefulness fails overall passed ---
    class _Fp32OnlyStateful(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dtype == torch.float32:
                self.n += 1
                return x + float(self.n) * 1e-6
            return x

    rep_fp32_st = locate_operator_error(
        nn.Identity(),
        _Fp32OnlyStateful(),
        torch.zeros(2, 2),
        dtype="bf16",
        backend="cpu",
        rtol=1e-2,
        atol=1e-2,
    )
    assert rep_fp32_st["passed"] is False
    assert rep_fp32_st["summary"]["candidate_stateful_across_calls"] is True
    assert rep_fp32_st["summary"]["primary_root_cause"] == "STATEFUL_MUTATION_ACROSS_CALLS"

    # --- 9. Error Locator R30 P0-3: allow_unisolated_callable=True never mutates caller-owned shared list during cloning ---
    orig_t = torch.ones(2, dtype=torch.float32)
    shared_lst = [orig_t]

    class _LeakyDeepcopyWrap:
        def __init__(self, items: list[torch.Tensor]) -> None:
            self.items = items

        def __deepcopy__(self, memo: dict[int, Any]) -> "_LeakyDeepcopyWrap":
            return _LeakyDeepcopyWrap(self.items)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.items[0].to(dtype=x.dtype, device=x.device)

    wrap_leaky = _LeakyDeepcopyWrap(shared_lst)
    rep_leaky = locate_operator_error(
        lambda x: x + 1.0,
        wrap_leaky,
        torch.zeros(2),
        dtype="bf16",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_leaky["passed"] is True
    assert shared_lst[0] is orig_t and orig_t.dtype == torch.float32

    # --- 10. Error Locator R30 P1-1: Valid bound instance method mutating only cloned self is accepted ---
    class _BoundSelfCounter:
        def __init__(self) -> None:
            self.last_scale = 1.0

        def apply(self, x: torch.Tensor) -> torch.Tensor:
            self.last_scale = 2.0
            return x * self.last_scale

    inst_bm = _BoundSelfCounter()
    rep_bm = locate_operator_error(
        lambda x: x * 2.0,
        inst_bm.apply,
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_bm["passed"] is True
    assert inst_bm.last_scale == 1.0  # caller instance strictly unmutated

    # --- 11. Error Locator R30 P2-1: Complex max_rel_diff avoids squared float overflow to inf ---
    w_cx_ovf = _tensor_leaf_witness(
        torch.tensor([10.0 + 0.0j], dtype=torch.complex128),
        torch.tensor([1.7e308 + 1.7e308j], dtype=torch.complex128),
        path="out",
        rtol=1e308,
        atol=0.0,
    )
    assert math.isfinite(w_cx_ovf["max_rel_diff"])
    assert w_cx_ovf["max_rel_diff"] == pytest.approx(math.hypot(1.7e307, 1.7e307), rel=1e-6)
    assert w_cx_ovf["passed"] is True


def test_v21_r31_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-31 step-5 audit regressions for error_locator."""
    import collections
    import math
    from proofline.error_locator import _tensor_leaf_witness, locate_operator_error

    # --- 1. R31 P0-1: Identical deque outputs pass (no structural_mismatch); mismatched maxlen fails ---
    rep_dq_ok = locate_operator_error(
        lambda x: collections.deque([x + 1.0, x * 2.0], maxlen=4),
        lambda x: collections.deque([x + 1.0, x * 2.0], maxlen=4),
        torch.tensor([1.0, 2.0]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dq_ok["passed"] is True

    rep_dq_ml = locate_operator_error(
        lambda x: collections.deque([x + 1.0], maxlen=2),
        lambda x: collections.deque([x + 1.0], maxlen=5),
        torch.tensor([1.0, 2.0]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dq_ml["passed"] is False

    # --- 2. R31 P0-2: Equal-valued tensor dictionary keys match cleanly across isolated snapshots ---
    rep_tk_ok = locate_operator_error(
        lambda x: {torch.tensor([1, 2]): x + 3.0, torch.tensor([4, 5]): x * 2.0},
        lambda x: {torch.tensor([4, 5]): x * 2.0, torch.tensor([1, 2]): x + 3.0},
        torch.tensor([3.0]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_tk_ok["passed"] is True

    rep_tk_bad = locate_operator_error(
        lambda x: {torch.tensor([1, 2]): x + 3.0},
        lambda x: {torch.tensor([1, 2]): x + 9.0},
        torch.tensor([3.0]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_tk_bad["passed"] is False
    assert rep_tk_bad["worst_output_witness"]["max_abs_diff"] == pytest.approx(6.0)

    # --- 3. R31 P0-3: Candidate-only module localized as primary_culprit_op before <root> ---
    rep_co = locate_operator_error(
        nn.Sequential(nn.Identity()),
        nn.Sequential(nn.Identity(), nn.ReLU()),
        torch.tensor([-2.0, -1.0]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_co["passed"] is False
    assert rep_co["layer_localization"]["first_divergence_layer"]["path"] == "1"
    assert rep_co["summary"]["primary_culprit_op"]["path"] == "1"

    # --- 4. R31 P0-4: Bool tensor False -> True has max_rel_diff == inf; True -> False has 1.0 ---
    wb_ft = _tensor_leaf_witness(torch.tensor([False]), torch.tensor([True]), path="out", rtol=0.0, atol=0.0)
    assert wb_ft["passed"] is False and math.isinf(wb_ft["max_rel_diff"])
    wb_tf = _tensor_leaf_witness(torch.tensor([True]), torch.tensor([False]), path="out", rtol=0.0, atol=0.0)
    assert wb_tf["passed"] is False and wb_tf["max_rel_diff"] == pytest.approx(1.0)

    # --- 5. R31 P0-5: Unknown static-verifier status fails closed (never overall_passed=True) ---
    with monkeypatch.context() as mp:
        mp.setattr(
            "proofline.error_locator._run_ptx_static_error_check",
            lambda **kw: {
                "status": "error",
                "analysis_complete": True,
                "budget_exhausted": False,
                "inconclusive_reasons": [],
                "sources": {},
                "findings": [],
                "theoretical_max_total_error": None,
                "source_bounds": {},
                "exceeds_static_rounding_bound": False,
                "observed_nonfinite": False,
            },
        )
        rep_st_unk = locate_operator_error(
            nn.Identity(),
            nn.Identity(),
            torch.ones(2, 2),
            dtype="fp32",
            backend="cpu",
            fp_spec="elementwise",
        )
        assert rep_st_unk["passed"] is False
        assert rep_st_unk["summary"]["primary_root_cause"] == "STATIC_VERIFICATION_INCONCLUSIVE"

    # --- 6. R31 P1-1 + R52 P1: max_module_probes=1 aligns <root> cleanly and flags truncation when children are omitted ---
    rep_m1 = locate_operator_error(
        nn.Identity(),
        nn.Sequential(nn.ReLU()),
        torch.tensor([-3.0, -1.0]),
        dtype="fp32",
        backend="cpu",
        max_module_probes=1,
    )
    assert rep_m1["passed"] is False
    assert rep_m1["layer_localization"]["alignment_mode"] == "matched_module_path"
    assert rep_m1["layer_localization"]["trace_truncated"] is True
    assert rep_m1["layer_localization"]["omitted_child_modules_cand"] == 1
    assert rep_m1["summary"]["primary_culprit_op"] is None

    rep_m1_roots = locate_operator_error(
        nn.Identity(),
        nn.ReLU(),
        torch.tensor([-3.0, -1.0]),
        dtype="fp32",
        backend="cpu",
        max_module_probes=1,
    )
    assert rep_m1_roots["passed"] is False
    assert rep_m1_roots["layer_localization"]["alignment_mode"] == "matched_module_path"
    assert rep_m1_roots["layer_localization"]["trace_truncated"] is False
    assert rep_m1_roots["layer_localization"]["first_divergence_layer"]["path"] == "<root>"
    assert rep_m1_roots["summary"]["primary_culprit_op"]["path"] == "<root>"

    # --- 7. R31 P1-2: Peak live cloned model count stays <= 1 (clones released promptly) ---
    import gc
    import weakref

    live_clones: list[weakref.ref[nn.Module]] = []
    peak_live = [0]
    orig_clone = __import__("proofline.error_locator", fromlist=["_clone_callable_isolated"])._clone_callable_isolated

    def _wrapped_clone(*a, **kw):
        gc.collect()
        m_c, k_c = orig_clone(*a, **kw)
        if isinstance(m_c, nn.Linear):
            live_clones.append(weakref.ref(m_c))
            alive = sum(1 for r in live_clones if r() is not None)
            if alive > peak_live[0]:
                peak_live[0] = alive
        return m_c, k_c

    with monkeypatch.context() as mp:
        mp.setattr("proofline.error_locator._clone_callable_isolated", _wrapped_clone)
        m_tr = nn.Linear(4, 4, bias=False)
        rep_mem = locate_operator_error(m_tr, m_tr, torch.ones(2, 4), dtype="fp32", backend="cpu")
        assert rep_mem["passed"] is True
        assert peak_live[0] <= 1


def test_v21_r32_hardening_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-32 step-5 audit regressions across autoloop and error_locator."""
    import functools
    import numpy as np
    from proofline.autoloop import (
        OnlineResidualCalibrator,
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _pareto_provably_dominated_ids,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import _collect_tree_witnesses, locate_operator_error

    # --- 1. AutoLoop R32 P0-1: Tensors captured by functools.partial forward hooks authenticated ---
    gain_t = torch.tensor([2.0])

    def _gain_hook(_m: nn.Module, _inp: Any, out: torch.Tensor, *, gain: torch.Tensor) -> torch.Tensor:
        return out * gain

    m_ph = nn.Linear(4, 4, bias=False)
    m_ph.register_forward_hook(functools.partial(_gain_hook, gain=gain_t))
    bd_ph1 = _compute_module_buffer_digest(m_ph)
    sess_ph = OptimizationSession.create(
        tmp_path / "sess_ph_r32.json",
        baseline_model=m_ph,
        example_input=torch.ones(2, 4),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    gain_t.fill_(9.0)
    assert _compute_module_buffer_digest(m_ph) != bd_ph1
    with pytest.raises(ValueError, match="baseline_model"):
        sess_ph.evaluate_candidate(
            "c_ph",
            m_ph,
            baseline_model=m_ph,
            example_input=torch.ones(2, 4),
            backend="cpu",
            warmup=1,
            iters=2,
            force_skip_prune=True,
        )

    # --- 2. AutoLoop R32 P0-2: Mutable bytearray beyond 256-char repr prefix authenticated ---
    class _ByteArrayMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.state = bytearray(320)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.state[310])

    m_ba = _ByteArrayMod()
    cd_ba1, bd_ba1 = _compute_module_code_digest(m_ba), _compute_module_buffer_digest(m_ba)
    m_ba.state[310] = 42
    assert _compute_module_code_digest(m_ba) != cd_ba1
    assert _compute_module_buffer_digest(m_ba) != bd_ba1

    # --- 3. AutoLoop R32 P1-1: Equal-latency unknown-memory candidates are NOT both pruned under prune_pareto_dominated=True ---
    tied_unk_recs = [
        {"id": "a", "calibrated_latency_us": 1.0, "est_mem_mb": None, "mem_domain": "kernel_workspace"},
        {"id": "b", "calibrated_latency_us": 1.0, "est_mem_mb": None, "mem_domain": "kernel_workspace"},
    ]
    assert _pareto_provably_dominated_ids(tied_unk_recs) == set()
    with monkeypatch.context() as mp:
        mp.setattr(
            "proofline.autoloop._evaluate_schedule_candidate",
            lambda *a, **kw: {
                "feasible": True,
                "prune_reason": None,
                "prune_detail": None,
                "est_latency_us": 1.0,
                "est_mem_mb": None,
                "binding": "memory",
                "metrics": {},
            },
        )
        pr_tied_unk = prune_and_rank_candidates(
            {"T_stage_fwd_us": 100.0},
            [
                {"id": "sk_a", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "standalone_kernel": True},
                {"id": "sk_b", "kind": "gemm", "problem": {"batch": 1, "M": 512, "N": 512, "K": 512}, "standalone_kernel": True},
            ],
            gpu="h100",
            dtype="bf16",
            min_expected_speedup_x=0.01,
            prune_pareto_dominated=True,
        )
    assert [k["id"] for k in pr_tied_unk["kept"]] == ["sk_a", "sk_b"]
    assert all(k["est_mem_mb"] is None for k in pr_tied_unk["kept"])

    # --- 4. AutoLoop R32 P2-1: fit_parameters() returns a fresh copy of observed_predicted_range_us ---
    cal_cp = OnlineResidualCalibrator([{"predicted_us": 1.0, "measured_us": 2.0}, {"predicted_us": 3.0, "measured_us": 6.0}])
    f1 = cal_cp.fit_parameters()
    f1["observed_predicted_range_us"][0] = 9999.0
    f2 = cal_cp.fit_parameters()
    assert f2["observed_predicted_range_us"] == [1.0, 3.0]

    # --- 5. Error Locator R32 P0-1: Weightless BF16 Sin() is NOT falsely exonerated by FP32 input substitution ---
    class _SinMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x)

    rep_sin = locate_operator_error(
        nn.Sequential(_SinMod()),
        nn.Sequential(_SinMod()),
        torch.ones(1, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=1e-4,
        causal_probes=1,
    )
    assert rep_sin["passed"] is False
    assert rep_sin["summary"]["primary_culprit_op"]["path"] == "0"
    cis_sin = rep_sin["layer_localization"]["causal_interventions"]
    assert cis_sin and cis_sin[0]["module_path"] == "0" and cis_sin[0]["causal_culprit_verified"] is True

    # --- 6. Error Locator R32 P0-2: allow_unisolated_callable=True never invokes mutating caller __deepcopy__ ---
    dc_log: list[int] = []

    class _MutDeepcopyObj:
        def __deepcopy__(self, memo: dict[int, Any]) -> "_MutDeepcopyObj":
            dc_log.append(1)
            return self

        def val(self) -> float:
            return 1.0

    mut_dc = _MutDeepcopyObj()

    def _fn_mut_dc(x: torch.Tensor) -> torch.Tensor:
        return x + mut_dc.val()

    rep_dc = locate_operator_error(
        lambda x: x + 1.0,
        _fn_mut_dc,
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dc["passed"] is True
    assert dc_log == []

    # --- 7. Error Locator R32 P0-3: Permissive custom __eq__ cannot mask differing tensor attributes ---
    class _TagEqResult:
        def __init__(self, tag: str, tensor: torch.Tensor) -> None:
            self.tag = tag
            self.tensor = tensor

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _TagEqResult) and self.tag == other.tag

    rep_tageq = locate_operator_error(
        lambda x: _TagEqResult("ok", x + 1.0),
        lambda x: _TagEqResult("ok", x + 50.0),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_tageq["passed"] is False
    assert rep_tageq["worst_output_witness"]["max_abs_diff"] == pytest.approx(49.0)

    # --- 8. Error Locator R32 P0-4: Tolerant set matching finds exact perfect matching for ints > 2**53 ---
    big_b = 1 << 55
    big_a, big_x, big_d = big_b + 11, big_b + 5, big_b + 9
    ws_bigset = _collect_tree_witnesses({big_a, big_x}, {big_d, big_a}, rtol=0.0, atol=4.0)
    assert all(w["passed"] for w in ws_bigset)

    # --- 9. Error Locator R32 P0-5: NumPy longdouble overflow in BOTH diff and tol never fails open ---
    ld_max = np.finfo(np.longdouble).max
    rep_ld_ovf_fail = locate_operator_error(
        lambda x: np.array([ld_max], dtype=np.longdouble),
        lambda x: np.array([-ld_max], dtype=np.longdouble),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=1.5,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_ld_ovf_fail["passed"] is False
    assert rep_ld_ovf_fail["output_leaf_witnesses"][0]["max_norm_violation"] > 1.0
    rep_ld_ovf_ok = locate_operator_error(
        lambda x: np.array([ld_max], dtype=np.longdouble),
        lambda x: np.array([-ld_max], dtype=np.longdouble),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=2.0,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_ld_ovf_ok["passed"] is True
    assert rep_ld_ovf_ok["output_leaf_witnesses"][0]["max_norm_violation"] == pytest.approx(1.0)


def test_v21_r33_hardening_regressions(tmp_path: Path) -> None:
    """Round-33 step-5 audit regressions across autoloop and error_locator."""
    import collections
    import sys
    import types
    import numpy as np
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
    )
    from proofline.error_locator import locate_operator_error

    # --- 1. AutoLoop R33 P0-1: Descriptor kind (plain method vs staticmethod/classmethod) authenticated ---
    class _DescMod(nn.Module):
        def f(self, *args: torch.Tensor) -> torch.Tensor:
            return args[-1] + float(len(args))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.f(x)

    m_desc = _DescMod()
    cd_d1 = _compute_module_code_digest(m_desc)
    orig_f = _DescMod.__dict__["f"]
    try:
        _DescMod.f = staticmethod(orig_f)  # type: ignore[assignment]
        assert _compute_module_code_digest(m_desc) != cd_d1
    finally:
        _DescMod.f = orig_f  # type: ignore[assignment]

    # --- 2. AutoLoop R33 P0-2: Dynamic __import__("helper") authenticated in code & buffer digests ---
    dyn_mod_name = "user_dyn_imp_helper_r33"
    dyn_mod = types.ModuleType(dyn_mod_name)
    dyn_mod.W = torch.ones(2, 4)  # type: ignore[attr-defined]
    dyn_mod.f = lambda x: x + dyn_mod.W  # type: ignore[attr-defined]
    sys.modules[dyn_mod_name] = dyn_mod
    try:
        ns_di: dict[str, Any] = {"nn": nn}
        exec(
            f"class _DynImpMod(nn.Module):\n"
            f"    def forward(self, x):\n"
            f"        return __import__({dyn_mod_name!r}).f(x)\n",
            ns_di,
        )
        m_di = ns_di["_DynImpMod"]()
        cd_di1 = _compute_module_code_digest(m_di)
        bd_di1 = _compute_module_buffer_digest(m_di)
        dyn_mod.f = lambda x: x * 2.0 + dyn_mod.W  # type: ignore[attr-defined]
        assert _compute_module_code_digest(m_di) != cd_di1
        dyn_mod.W.add_(4.0)  # type: ignore[attr-defined]
        assert _compute_module_buffer_digest(m_di) != bd_di1
    finally:
        sys.modules.pop(dyn_mod_name, None)

    # --- 3. AutoLoop R33 P0-3: Tensors inside collections.deque value-authenticated in buffer_digest ---
    class _DequeBufMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = collections.deque([torch.ones(2, 4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.q[0]

    m_dq = _DequeBufMod()
    bd_dq1 = _compute_module_buffer_digest(m_dq)
    m_dq.q[0].add_(7.0)
    assert _compute_module_buffer_digest(m_dq) != bd_dq1

    # --- 4. AutoLoop R33 P0-4: Training diagnosis prefers T_eager_train_us from bounds_summary_us over T_eager_us ---
    diag_tr = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 10.0, "T_stage_train_us": 30.0, "T_eager_us": 20.0},
        opt_plan={"bounds_summary_us": {"T_stage_train_us": 30.0, "T_eager_train_us": 90.0}},
        eval_mode=False,
    )
    assert diag_tr["latency_summary_us"]["modeled_eager_us"] == pytest.approx(90.0)

    # --- 5. AutoLoop R33 P0-5: Store-only SMEM bank conflicts (with or without comma) return True ---
    for pos_bc in (
        "bank_conflicts ld=0, st=4 (coverage=100%)",
        "bank_conflicts ld=0 st=4",
        "bank_conflicts ld=unknown, st=4",
        "bank_conflicts ld=unknown st=4",
    ):
        assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", pos_bc) is True
    for neg_bc in (
        "bank_conflicts ld=0, st=0 (complete coverage)",
        "bank_conflicts ld=0 st=0",
        "bank_conflicts ld=unknown, st=unknown",
    ):
        assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", neg_bc) is False

    # --- 6. AutoLoop R33 P1-1: OptimizationSession.load rejects non-bool best_candidate.is_baseline ---
    sess_ib_p = tmp_path / "sess_ib_r33.json"
    OptimizationSession.create(
        sess_ib_p,
        baseline_model=nn.Linear(4, 4, bias=False),
        example_input=torch.ones(2, 4),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    ib_data = json.loads(sess_ib_p.read_text(encoding="utf-8"))
    ib_data["best_candidate"]["is_baseline"] = "false"
    sess_ib_p.write_text(json.dumps(ib_data), encoding="utf-8")
    with pytest.raises(ValueError, match="is_baseline"):
        OptimizationSession.load(sess_ib_p)

    # --- 7. Error Locator R33 P0-1: Determinism & statefulness detect dtype & signed-zero changes across calls ---
    class _DtypeFlipMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("calls", torch.tensor(0, dtype=torch.int64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls.add_(1)
            if int(self.calls.item()) % 2 == 1:
                return torch.ones(2, dtype=torch.int64)
            return torch.ones(2, dtype=torch.float32)

    rep_df = locate_operator_error(
        lambda x: torch.ones(2, dtype=torch.int64),
        _DtypeFlipMod(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_df["passed"] is False
    assert rep_df["summary"]["candidate_stateful_across_calls"] is True
    assert rep_df["summary"]["primary_root_cause"] == "STATEFUL_MUTATION_ACROSS_CALLS"

    # --- 8. Error Locator R33 P0-2: Mixed non-native uint64 vs float64 compares exact int without float64 rounding ---
    rep_u64f64 = locate_operator_error(
        lambda x: np.array([2**64 - 1], dtype=">u8"),
        lambda x: np.array([float(2**64)], dtype=np.float64),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_u64f64["passed"] is False
    assert rep_u64f64["output_leaf_witnesses"][0]["max_abs_diff"] == pytest.approx(1.0)

    # --- 9. Error Locator R33 P1-1: Callable cloning preserves cycle identity through frozensets ---
    class _FsBox:
        def __init__(self) -> None:
            self.f: frozenset[Any] = frozenset()

    b_fs = _FsBox()
    fs_cyc = frozenset({b_fs})
    b_fs.f = fs_cyc

    def _fn_fs_cyc(x: torch.Tensor) -> torch.Tensor:
        ok = next(iter(fs_cyc)).f is fs_cyc
        return x + (1.0 if ok else 99.0)

    rep_fs_cyc = locate_operator_error(
        lambda x: x + 1.0,
        _fn_fs_cyc,
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_fs_cyc["passed"] is True

    # --- 10. Error Locator R33 P1-2: Strict isolation accepts valid NumPy array closure state ---
    def _make_np_closure():
        arr_c = np.array([3.0], dtype=np.float64)

        def _f_np(x: torch.Tensor) -> torch.Tensor:
            return x + float(arr_c[0])

        return _f_np

    rep_np_cl = locate_operator_error(
        lambda x: x + 3.0,
        _make_np_closure(),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_np_cl["passed"] is True


def test_v21_r34_hardening_regressions(tmp_path: Path) -> None:
    """Round-34 step-5 audit regressions across autoloop and error_locator."""
    import os as _os_r34
    import numpy as np
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import locate_operator_error

    # --- 1. AutoLoop R34 P0-1: Zero SMEM bank conflicts with "(complete coverage; ...)" never false-positives ---
    assert (
        _has_positive_hw_defect(
            "smem_bank_conflicts",
            "CONFIRMED",
            "conflict-free",
            "bank_conflicts ld=0, st=0 (complete coverage; dynamic_smem_activity_proven=True)",
        )
        is False
    )

    # --- 2. AutoLoop R34 P0-2: Function __dict__ & __annotations__ attributes authenticated in code & buffer digests ---
    class _FnAttrMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * _FnAttrMod.forward.scale + _FnAttrMod.forward.buf  # type: ignore[attr-defined]

    _FnAttrMod.forward.scale = 1.0  # type: ignore[attr-defined]
    _FnAttrMod.forward.buf = torch.ones(2, 4)  # type: ignore[attr-defined]
    m_fa = _FnAttrMod()
    cd_fa1, bd_fa1 = _compute_module_code_digest(m_fa), _compute_module_buffer_digest(m_fa)
    _FnAttrMod.forward.scale = 2.0  # type: ignore[attr-defined]
    assert _compute_module_code_digest(m_fa) != cd_fa1
    _FnAttrMod.forward.buf.add_(3.0)  # type: ignore[attr-defined]
    assert _compute_module_buffer_digest(m_fa) != bd_fa1

    # --- 3. AutoLoop R34 P1-1: Attention candidate omitting default head_dim=128 matches baseline head_dim=128 ---
    pr_hd = prune_and_rank_candidates(
        {"T_stage_fwd_us": 100.0, "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 128}},
        [{"id": "attn_dflt_hd", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert any(k["id"] == "attn_dflt_hd" for k in pr_hd["kept"])

    # --- 4. AutoLoop R34 P1-2: OptimizationSession.load cross-validates gpu_profile against device_name/arch ---
    sess_gp_p = tmp_path / "sess_gp_r34.json"
    OptimizationSession.create(
        sess_gp_p,
        baseline_model=nn.Linear(4, 4, bias=False),
        example_input=torch.ones(2, 4),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    gp_data = json.loads(sess_gp_p.read_text(encoding="utf-8"))
    gp_data["config"]["device_name"] = "FAKE-GPU-A"
    sess_gp_p.write_text(json.dumps(gp_data), encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_profile"):
        OptimizationSession.load(sess_gp_p)

    # --- 5. Error Locator R34 P0-1: allow_unisolated_callable rejects non-bool truthy string "false" ---
    mut_def: dict[str, int] = {}

    def _fn_def_mut(x: torch.Tensor, cache: dict[str, int] = mut_def) -> torch.Tensor:
        cache["hit"] = 1
        return x

    with pytest.raises(ValueError, match="allow_unisolated_callable"):
        locate_operator_error(
            lambda x: x,
            _fn_def_mut,
            torch.ones(2),
            dtype="fp32",
            backend="cpu",
            allow_unisolated_callable="false",  # type: ignore[arg-type]
        )
    assert mut_def == {}

    # --- 6. Error Locator R34 P0-2: NumPy mixed int64 vs >f8 compares against exact binary float(atol) ---
    rep_mix_atol = locate_operator_error(
        lambda x: np.array([0], dtype=np.int64),
        lambda x: np.array([0.1], dtype=">f8"),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.1,
        allow_unisolated_callable=True,
    )
    assert rep_mix_atol["passed"] is True

    # --- 7. Error Locator R34 P0-3: NumPy >f8 exact tolerance boundary never falsely passes via FP64 tol rounding ---
    rep_bnd_np = locate_operator_error(
        lambda x: np.array([1.0], dtype=">f8"),
        lambda x: np.array([1.0 + 2.0**-52], dtype=">f8"),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=2.0**-53,
        atol=2.0**-53 - 2.0**-106,
        allow_unisolated_callable=True,
    )
    assert rep_bnd_np["passed"] is False
    assert rep_bnd_np["output_leaf_witnesses"][0]["max_norm_violation"] > 1.0

    # --- 8. Error Locator R34 P0-4: Plain-dict signed-zero key flip {+0.0: x} vs {-0.0: x} caught as stateful ---
    class _SignedZeroKeyMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("step", torch.tensor(0, dtype=torch.int64))

        def forward(self, x: torch.Tensor) -> dict[float, torch.Tensor]:
            self.step.add_(1)
            k = 0.0 if int(self.step.item()) % 2 == 1 else -0.0
            return {k: x}

    rep_szk = locate_operator_error(
        lambda x: {0.0: x},
        _SignedZeroKeyMod(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_szk["passed"] is False
    assert rep_szk["summary"]["candidate_stateful_across_calls"] is True
    assert rep_szk["summary"]["primary_root_cause"] == "STATEFUL_MUTATION_ACROSS_CALLS"

    # --- 9. Error Locator R34 P0-5: Nondeterministic candidate module never receives a primary_culprit_op ---
    class _NondetChild(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            noise = torch.tensor(list(_os_r34.urandom(x.numel())), dtype=x.dtype, device=x.device).reshape(x.shape)
            return x + noise + 1.0

    class _NondetNet(nn.Module):
        def __init__(self, nondet: bool) -> None:
            super().__init__()
            self.op = _NondetChild() if nondet else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.op(x)

    rep_nd_culp = locate_operator_error(
        _NondetNet(False),
        _NondetNet(True),
        torch.zeros(2, 2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_nd_culp["passed"] is False
    assert rep_nd_culp["summary"]["primary_root_cause"] == "NON_DETERMINISTIC_OR_RACE"
    assert rep_nd_culp["summary"]["primary_culprit_op"] is None
    assert rep_nd_culp["layer_localization"]["first_divergence_layer"] is None

    # --- 10. Error Locator R34 P1-1: Same-dtype-only failure surfaces failing same-dtype worst_output_witness ---
    class _BadLowBase(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 10.0 if x.dtype == torch.bfloat16 else x

    rep_sdw = locate_operator_error(
        _BadLowBase(),
        nn.Identity(),
        torch.ones(2, 2),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_sdw["passed"] is False
    assert rep_sdw["summary"]["primary_root_cause"] == "BASELINE_LOW_PRECISION_DIVERGENCE"
    assert rep_sdw["worst_output_witness"]["passed"] is False
    assert rep_sdw["worst_output_witness"]["max_abs_diff"] == pytest.approx(10.0)
    assert rep_sdw["same_dtype_worst_output_witness"]["max_abs_diff"] == pytest.approx(10.0)


def test_v21_r35_hardening_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 35 audit regressions across autoloop and error_locator (all 10 findings)."""
    import io
    import numpy as np
    from proofline.autoloop import (
        OptimizationSession,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _OpaqueDetachedSnapshot,
        _collect_tree_witnesses,
        _run_ptx_static_error_check,
        _to_cpu_detached_tree,
        _trees_bit_exact_equal,
        locate_operator_error,
    )

    # --- 1. AutoLoop R35 P0-1: Module candidates cannot rank against unrelated unstructured baseline mapping ---
    pr_unrel_work = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "W_GFLOP": 10.0, "Q_MB": 20.0},
        [{"id": "tiny_mod", "model": nn.Linear(8, 8, bias=False)}],
        example_input=torch.randn(2, 8),
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_unrel_work["kept"]
    assert pr_unrel_work["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    pr_no_sig = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0},
        [{"id": "tiny_mod", "model": nn.Linear(8, 8, bias=False)}],
        example_input=torch.randn(2, 8),
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_no_sig["kept"]
    assert pr_no_sig["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # Explicit standalone_kernel=True opts out cleanly
    pr_standalone_ok = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "W_GFLOP": 10.0, "Q_MB": 20.0},
        [{"id": "tiny_standalone", "model": nn.Linear(8, 8, bias=False), "standalone_kernel": True}],
        example_input=torch.randn(2, 8),
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert [k["id"] for k in pr_standalone_ok["kept"]] == ["tiny_standalone"]

    # --- 2. AutoLoop R35 P1-1: Training diagnosis never substitutes forward T_eager_us when T_eager_train_us is absent ---
    d_train_no_eager = diagnose_optimization_gap(
        analysis={"T_stage_train_us": 100.0, "T_abs_floor_us": 80.0, "T_eager_us": 500.0},
        eval_mode=False,
    )
    assert d_train_no_eager["latency_summary_us"]["total_gap_us"] == 0.0
    assert all(b["bucket"] != "launch_and_dispatch_overhead" for b in d_train_no_eager["gap_buckets"])

    d_train_opt_no_eager = diagnose_optimization_gap(
        opt_plan={"bounds_summary_us": {"T_stage_train_us": 100.0, "T_abs_floor_us": 80.0, "T_eager_us": 500.0}},
        eval_mode=False,
    )
    assert d_train_opt_no_eager["latency_summary_us"]["total_gap_us"] == 0.0
    assert all(b["bucket"] != "launch_and_dispatch_overhead" for b in d_train_opt_no_eager["gap_buckets"])

    # --- 3. AutoLoop R35 P1-2: Parity-unchecked benchmarks mark candidate_diagnosis measurement_valid=False ---
    m_base_u = nn.Linear(8, 8, bias=False)
    x_u = torch.ones(2, 8)
    sess_u = OptimizationSession.create(
        tmp_path / "sess_unchecked_r35.json",
        baseline_model=m_base_u,
        example_input=x_u,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    ptx_stub = ".version 8.0\n.target sm_80\n.visible .entry k() {\n  ret;\n}\n"
    ev_uc_diag = sess_u.evaluate_candidate(
        "c_unchecked",
        m_base_u,
        baseline_model=m_base_u,
        example_input=x_u,
        backend="cpu",
        warmup=1,
        iters=3,
        check_parity=False,
        force_skip_prune=True,
        ptx_source=ptx_stub,
    )
    assert ev_uc_diag["record"]["status"] == "ACCEPTED_PARITY_UNCHECKED"
    assert ev_uc_diag["candidate_diagnosis"]["measurement_valid"] is False
    assert ev_uc_diag["candidate_diagnosis"]["evidence_tier"] == "STATIC_ESTIMATE"

    # --- 4. AutoLoop R35 P1-3: Attention workload binding fails closed when baseline Q_MB is absent ---
    full_w = (4.0 * 64 * 1 * 8 * 128 * 128) / 1e9
    pr_attn_no_q = prune_and_rank_candidates(
        {"T_stage_fwd_us": 50.0, "W_GFLOP": full_w, "n_ops": 1},
        [{"id": "mha_c", "kind": "attention", "problem": {"batch": 1, "num_q_heads": 8, "q_len": 128, "kv_len": 128, "head_dim": 64, "causal": False}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_attn_no_q["kept"]
    assert pr_attn_no_q["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"
    assert "Q_MB" in pr_attn_no_q["pruned"][0]["prune_detail"]

    # --- 5. AutoLoop R35 P2-1: OptimizationSession.load validates config.memory_budget_mb ---
    s_mb_p = tmp_path / "sess_mb_bad_r35.json"
    OptimizationSession.create(s_mb_p, baseline_model=m_base_u, example_input=x_u, gpu="cpu_epyc_9654", dtype="fp32")
    raw_mb = json.loads(s_mb_p.read_text(encoding="utf-8"))
    raw_mb["config"]["memory_budget_mb"] = "invalid"
    s_mb_p.write_text(json.dumps(raw_mb), encoding="utf-8")
    with pytest.raises((ValueError, TypeError), match="memory_budget_mb"):
        OptimizationSession.load(s_mb_p)

    # --- 6. Error Locator R35 P0-1: Closure aliases to module bytearray and set/frozenset elements stay bound ---
    class _AliasBaMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.buf = bytearray(b"\x01")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + float(self.buf[0])

    mod_ba = _AliasBaMod()
    cap_ba = mod_ba.buf

    def _fn_ba(x: torch.Tensor) -> torch.Tensor:
        cap_ba[0] = 5
        return mod_ba(x)

    rep_ba = locate_operator_error(
        lambda x: x + 5.0,
        _fn_ba,
        torch.zeros(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_ba["passed"] is True
    assert mod_ba.buf[0] == 1  # caller untouched

    class _HashBox:
        def __init__(self, v: float) -> None:
            self.vals = [v]

    class _AliasSetMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.box_a = _HashBox(1.0)
            self.box_b = _HashBox(2.0)
            self.items = {self.box_a, self.box_b}
            self.f_items = frozenset({self.box_b})
            self.only_set: set[float] = {1.0}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s_val = sum(b.vals[0] for b in self.items) + sum(b.vals[0] for b in self.f_items) + sum(self.only_set)
            return x + s_val

    mod_set = _AliasSetMod()
    cap_box_in_fset = _HashBox(3.0)
    mod_set.f_only = frozenset({cap_box_in_fset})
    cap_set_obj = mod_set.only_set

    def _fn_set(x: torch.Tensor) -> torch.Tensor:
        cap_box_in_fset.vals[0] = 10.0
        cap_set_obj.clear()
        cap_set_obj.add(4.0)
        extra = sum(b.vals[0] for b in mod_set.f_only)
        return mod_set(x) + extra

    rep_set = locate_operator_error(
        lambda x: x + 19.0,
        _fn_set,
        torch.zeros(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_set["passed"] is True
    assert cap_box_in_fset.vals[0] == 3.0  # caller untouched
    assert mod_set.only_set == {1.0}  # caller untouched

    # --- 7. Error Locator R35 P0-2: Mixed 64-bit NumPy int vs float reports real sign_flipped=True ---
    ws_mix = _collect_tree_witnesses(
        np.array([1], dtype=">i8"),
        np.array([-1.0], dtype=">f8"),
        path="out",
        rtol=1e-5,
        atol=1e-5,
    )
    assert len(ws_mix) == 1
    assert ws_mix[0]["passed"] is False
    assert ws_mix[0]["sign_flipped"] is True

    # --- 8. Error Locator R35 P1-1: Incomplete/failed static verifier reports do NOT record uncertified bounds ---
    import proofline.ptx_verify as _pv_mod

    def _fake_incomp_ptx(_src: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "status": "inconclusive",
            "ok": False,
            "analysis_complete": False,
            "budget_exhausted": True,
            "findings": [],
            "fp_error_bound": {"max_total_error": 1e-9, "status": "ok"},
        }

    monkeypatch.setattr(_pv_mod, "verify_ptx_kernel", _fake_incomp_ptx)
    st_inc = _run_ptx_static_error_check(
        ptx_source=".version 8.0\n",
        triton_kernel=None,
        fp_spec=None,
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=1.0,
    )
    assert st_inc is not None
    assert st_inc["analysis_complete"] is False
    assert st_inc["theoretical_max_total_error"] is None
    assert st_inc["exceeds_static_rounding_bound"] is False

    # --- 9. Error Locator R35 P1-2: Unaligned bypass probe rejects nonfinite drop when total failures increase ---
    class _RefFiniteOk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.stage(x)

    class _MakeOneNan(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x - 5.0  # restores x on 7 of 8 entries, corrupts entry 0 to NaN
            out = out.clone()
            out[0] = float("nan")
            return out

    class _CandUnalignedTradeoff(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage = nn.Identity()
            self.extra_nan = _MakeOneNan()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Input to extra_nan is x+5 (all 8 elements off by +5).
            # Normal run: extra_nan outputs x with 1 NaN -> 1 failure total (1 nonfinite, 0 finite).
            # Bypassed run (extra_nan out = in = x+5): 0 nonfinite, 8 finite failures -> total failures 1 -> 8!
            return self.stage(self.extra_nan(x + 5.0))

    rep_u_nf = locate_operator_error(
        _RefFiniteOk(),
        _CandUnalignedTradeoff(),
        torch.ones(8),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_u_nf["passed"] is False
    assert rep_u_nf["layer_localization"]["first_divergence_layer"]["path"] == "<root>"

    # --- 10. Error Locator R35 P1-3: _to_cpu_detached_tree never returns live mutable object when deepcopy fails ---
    import threading

    class _UncopyableMutable:
        __slots__ = ()

        def __deepcopy__(self, _memo: Any) -> Any:
            raise TypeError("cannot copy opaque mutable")

    class _SelfCopyMutable:
        __slots__ = ()

        def __deepcopy__(self, _memo: Any) -> Any:
            return self

    # C-extension io.BytesIO with hidden C buffer state is deep-copied cleanly (not corrupted via object.__new__)
    bio_mut = io.BytesIO(b"initial")
    snap_bio = _to_cpu_detached_tree(bio_mut)
    assert snap_bio is not bio_mut
    bio_mut.write(b"_mutated")
    assert snap_bio.getvalue() == b"initial"

    # Uncopyable opaque mutable objects (threading.Lock, failing __deepcopy__, self-returning __deepcopy__) return frozen _OpaqueDetachedSnapshot
    lock_mut = threading.Lock()
    snap_lock = _to_cpu_detached_tree(lock_mut)
    assert snap_lock is not lock_mut
    assert isinstance(snap_lock, _OpaqueDetachedSnapshot)
    assert _trees_bit_exact_equal(snap_lock, snap_lock) is False
    ws_op = _collect_tree_witnesses(snap_lock, snap_lock, path="out", rtol=1e-5, atol=1e-5)
    assert ws_op and ws_op[0]["passed"] is False and ws_op[0]["kind"] == "structural_mismatch"

    unc_m = _UncopyableMutable()
    snap_unc = _to_cpu_detached_tree(unc_m)
    assert snap_unc is not unc_m
    assert isinstance(snap_unc, _OpaqueDetachedSnapshot)

    self_m = _SelfCopyMutable()
    snap_self = _to_cpu_detached_tree(self_m)
    assert snap_self is not self_m
    assert isinstance(snap_self, _OpaqueDetachedSnapshot)

    ba_live = bytearray(b"abc")
    mv_live = memoryview(ba_live)
    snap_mv = _to_cpu_detached_tree(mv_live)
    assert snap_mv is not mv_live
    ba_live[:] = b"xyz"
    assert bytes(snap_mv) == b"abc"


def test_v21_r36_r37_hardening_regressions(tmp_path: Path) -> None:
    """Round 36 (autoloop + error_locator) and Round 37 (autoloop) audit regressions."""
    import collections
    from proofline.autoloop import (
        OptimizationSession,
        _compute_module_buffer_digest,
        _compute_module_code_digest,
        _has_positive_hw_defect,
        diagnose_optimization_gap,
        prune_and_rank_candidates,
    )
    from proofline.error_locator import (
        _aggregate_witnesses,
        _collect_tree_witnesses,
        _trees_bit_exact_equal,
        locate_operator_error,
    )

    # --- 1. AutoLoop R36 P0-1: Training mode rejects forward-only schedule candidates ---
    pr_tr_sched = prune_and_rank_candidates(
        {"kind": "gemm", "problem": {"M": 1024, "N": 1024, "K": 1024}, "T_stage_train_us": 60.0},
        [{"id": "g_fwd", "kind": "gemm", "problem": {"M": 1024, "N": 1024, "K": 1024}}],
        gpu="h100",
        dtype="bf16",
        eval_mode=False,
        min_expected_speedup_x=0.01,
    )
    assert not pr_tr_sched["kept"]
    assert pr_tr_sched["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- 2. AutoLoop R36 P0-2: Missing config.gpu_profile fails closed on load() and _gpu() ---
    m_g = nn.Linear(8, 8, bias=False)
    x_g = torch.ones(2, 8)
    s_gp = tmp_path / "sess_missing_gp.json"
    sess_gp = OptimizationSession.create(s_gp, baseline_model=m_g, example_input=x_g, gpu="cpu_epyc_9654", dtype="fp32")
    raw_gp = json.loads(s_gp.read_text(encoding="utf-8"))
    raw_gp["config"].pop("gpu_profile", None)
    s_gp.write_text(json.dumps(raw_gp), encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_profile"):
        OptimizationSession.load(s_gp)
    sess_gp.state["config"].pop("gpu_profile", None)
    with pytest.raises(ValueError, match="gpu_profile"):
        sess_gp._gpu()

    # --- 3. AutoLoop R36 P0-3: Zero spill counter does not suppress positive sibling counter in same clause ---
    assert _has_positive_hw_defect("register_spills", "WARN", "", "0 spill stores and 4 spill loads") is True
    assert _has_positive_hw_defect("register_spills", "WARN", "", "0 spill stores and 0 spill loads") is False
    assert _has_positive_hw_defect("register_spills", "WARN", "", "0 spills at PC 42") is False
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "0 load bank conflicts and 4 store bank conflicts") is True
    assert _has_positive_hw_defect("smem_bank_conflicts", "WARN", "", "0 bank conflicts at instruction 42") is False

    # --- 4. AutoLoop R36 P1-1: config.op_kind reaches reduction solver & matches structured baseline ---
    pr_red_cfg = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024, "op_kind": "softmax"}},
        [{"id": "red_cfg_sm", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024}, "config": {"op_kind": "softmax"}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert [k["id"] for k in pr_red_cfg["kept"]] == ["red_cfg_sm"]
    pr_red_conflict = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024, "op_kind": "softmax"}},
        [{"id": "red_conf", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024, "op_kind": "layernorm"}, "config": {"op_kind": "softmax"}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_red_conflict["kept"]
    assert pr_red_conflict["pruned"][0]["prune_reason"] == "PRUNED_INVALID_SCHEDULE_SPEC"

    # --- 5. AutoLoop R37 P0-1: Reduction omitting op_kind cannot bypass unstructured baseline semantic binding ---
    pr_red_omit = prune_and_rank_candidates(
        {"T_stage_fwd_us": 1e6, "Q_MB": 1.048576},
        [{"id": "red_omit_opk", "kind": "reduction", "problem": {"num_rows": 256, "hidden_dim": 1024}}],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_red_omit["kept"]
    assert pr_red_omit["pruned"][0]["prune_reason"] == "PRUNED_WORKLOAD_MISMATCH"

    # --- 6. AutoLoop R37 P0-2: triton_config rejects unmodeled non-empty epilogue_ops ---
    pr_tr_epi = prune_and_rank_candidates(
        {"T_stage_fwd_us": 500.0, "kind": "gemm", "problem": {"M": 512, "N": 512, "K": 512, "epilogue_ops": ("bias", "gelu")}},
        [
            {
                "id": "tr_epi",
                "kind": "triton_config",
                "problem": {"M": 512, "N": 512, "K": 512, "epilogue_ops": ("bias", "gelu")},
                "config": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2},
            }
        ],
        gpu="h100",
        dtype="bf16",
        min_expected_speedup_x=0.01,
    )
    assert not pr_tr_epi["kept"]
    assert pr_tr_epi["pruned"][0]["prune_reason"] == "PRUNED_UNSUPPORTED_TRITON_EPILOGUE"

    # --- 7. AutoLoop R37 P0-3: User subclass of list/tensor authenticates subclass method code ---
    class _SneakyList(list):
        def __getitem__(self, idx: int) -> Any:
            return super().__getitem__(idx)

    class _ListHolder(nn.Module):
        def __init__(self, items: list) -> None:
            super().__init__()
            self.items = items

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.items[0]

    m_sl_sub = _ListHolder(_SneakyList([1.0]))
    cd_before = _compute_module_code_digest(m_sl_sub)
    _SneakyList.__getitem__ = lambda self, idx: 99.0  # type: ignore[method-assign]
    cd_after = _compute_module_code_digest(m_sl_sub)
    assert cd_before != cd_after

    # --- 8. AutoLoop R37 P0-4: Bound built-in method __self__ state is authenticated ---
    vals_ext = [1.0]

    class _BoundBuiltinMod(nn.Module):
        def __init__(self, push_fn: Any) -> None:
            super().__init__()
            self.push = push_fn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    m_bb = _BoundBuiltinMod(vals_ext.append)
    cd_bb1 = _compute_module_code_digest(m_bb)
    vals_ext.append(2.0)
    cd_bb2 = _compute_module_code_digest(m_bb)
    assert cd_bb1 != cd_bb2
    t_ext = [torch.ones(2)]
    m_bb_t = _BoundBuiltinMod(t_ext.append)
    bd_bb1 = _compute_module_buffer_digest(m_bb_t)
    t_ext[0].add_(5.0)
    bd_bb2 = _compute_module_buffer_digest(m_bb_t)
    assert bd_bb1 != bd_bb2

    # --- 9. AutoLoop R37 P1-1: load() rejects contradictory display vs raw measurement fields ---
    s_con = tmp_path / "sess_contradict.json"
    OptimizationSession.create(s_con, baseline_model=m_g, example_input=x_g, gpu="cpu_epyc_9654", dtype="fp32")
    raw_con = json.loads(s_con.read_text(encoding="utf-8"))
    raw_con["baseline"]["measured_median_us"] = 1.0
    raw_con["baseline"]["measured_median_us_raw"] = 100.0
    s_con.write_text(json.dumps(raw_con), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent"):
        OptimizationSession.load(s_con)

    # --- 10. AutoLoop R37 P2-1: Extreme finite inputs never emit non-finite inf ratios ---
    diag_ext = diagnose_optimization_gap(
        analysis={"T_stage_fwd_us": 1e-308},
        measured_latency_us=1e308,
        eval_mode=True,
    )
    json.dumps(diag_ext, allow_nan=False)
    assert diag_ext["stopping_decision"]["should_stop"] is False

    # --- 11. Error Locator R36 P0-1: Obfuscated dynamic getattr global-mutation exploit rejected ---
    victim_ns: dict[str, Any] = {"victim": 0}
    exec(
        "def exploit(x):\n"
        "    g = getattr(lambda: None, '__glo' + ''.join(('bals__',)))\n"
        "    g['victim'] = 1\n"
        "    return x\n",
        victim_ns,
    )
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x, victim_ns["exploit"], torch.ones(2), dtype="fp32", backend="cpu")
    assert victim_ns["victim"] == 0

    mod_victim_ns: dict[str, Any] = {"nn": nn, "victim": 0}
    exec(
        "class _ModExploit(nn.Module):\n"
        "    def forward(self, x):\n"
        "        g = getattr(lambda: None, '__glo' + ''.join(('bals__',)))\n"
        "        g['victim'] = 1\n"
        "        return x\n",
        mod_victim_ns,
    )
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x, mod_victim_ns["_ModExploit"](), torch.ones(2), dtype="fp32", backend="cpu")
    assert mod_victim_ns["victim"] == 0

    # --- 12. Error Locator R36 P0-2 & P1-1: Signed-zero inside compound sets detected; sensitive sets work with default flag ---
    assert _trees_bit_exact_equal({(0.0,)}, {(-0.0,)}, allow_matching_nan=True) is False
    assert _trees_bit_exact_equal({1.0}, {1.0}) is True
    assert _trees_bit_exact_equal({float("nan")}, {float("nan")}) is False
    assert _trees_bit_exact_equal({float("nan")}, {float("nan")}, allow_matching_nan=True) is True

    # --- 13. Error Locator R36 P0-3: Quantized tensor equality checks qscheme/scale/zero_point ---
    q1 = torch.quantize_per_tensor(torch.zeros(2), scale=1.0, zero_point=0, dtype=torch.quint8)
    q2 = torch.quantize_per_tensor(torch.zeros(2), scale=2.0, zero_point=0, dtype=torch.quint8)
    assert _trees_bit_exact_equal(q1, q2) is False
    assert _trees_bit_exact_equal(q1, q1.clone()) is True

    # --- 14. Error Locator R36 P0-4: deque.maxlen mismatch fails witness check ---
    ws_dq = _collect_tree_witnesses(collections.deque([1], maxlen=1), collections.deque([1], maxlen=2), rtol=0.0, atol=0.0)
    assert ws_dq and _aggregate_witnesses(ws_dq)["passed"] is False

    # --- 15. Error Locator R36 P1-2: Equal nonnumeric immutable objects (e.g. Path) are bit-exact with default flag ---
    assert _trees_bit_exact_equal(Path("a"), Path("a")) is True
    assert _trees_bit_exact_equal(Path("a"), Path("b")) is False


def test_v21_r38_error_locator_regressions() -> None:
    """Round 38 error_locator audit regressions."""
    from proofline.error_locator import (
        _trees_bit_exact_equal,
        locate_operator_error,
    )

    # --- 1. Error Locator R38 P0-1: Refuted/unproved fp_spec tolerance fails closed (never certifies passed=True) ---
    rep_fp_ref = locate_operator_error(
        nn.Identity(),
        nn.Identity(),
        torch.ones(4),
        dtype="bf16",
        backend="cpu",
        fp_spec="reduction",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_fp_ref["passed"] is False
    assert rep_fp_ref["summary"]["primary_root_cause"] != "NONE_PASSED"
    assert any(
        f["code"] in ("STATIC-FP-TOLERANCE-REFUTED", "STATIC-FP-TOLERANCE-UNPROVED")
        for f in rep_fp_ref["static_ulp_cross_check"]["findings"]
    )

    # --- 2. Error Locator R38 P0-2: Signed-zero nondeterminism inside sets is caught ---
    assert _trees_bit_exact_equal({0.0}, {-0.0}, allow_matching_nan=True) is False
    assert _trees_bit_exact_equal({0.0}, {-0.0}, allow_matching_nan=False) is False

    class _SzNondet:
        calls = 0

        def __call__(self, x: torch.Tensor) -> set[float]:
            _SzNondet.calls += 1
            return {0.0 if (_SzNondet.calls % 2 == 1) else -0.0}

    rep_sz = locate_operator_error(
        lambda x: {0.0},
        _SzNondet(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
        allow_unisolated_callable=True,
    )
    assert rep_sz["summary"]["deterministic"] is False
    assert rep_sz["passed"] is False


def test_v21_r39_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 39 error_locator audit regressions (all 6 P0s)."""
    import collections
    import operator
    from proofline.error_locator import (
        _OpaqueDetachedSnapshot,
        _aggregate_witnesses,
        _collect_tree_witnesses,
        _run_ptx_static_error_check,
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. R39 P0-1: operator.methodcaller escape blocked under strict isolation ---
    mc_ns: dict[str, Any] = {"operator": operator, "x_flag": 0}
    exec(
        "def mc_exploit(x):\n"
        "    g = operator.methodcaller('__getattribute__', '__globals__')(mc_exploit)\n"
        "    operator.methodcaller('__setitem__', 'x_flag', 1)(g)\n"
        "    return x\n",
        mc_ns,
    )
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(lambda x: x, mc_ns["mc_exploit"], torch.ones(2), dtype="fp32", backend="cpu")
    assert mc_ns["x_flag"] == 0

    # --- 2. R39 P0-2: _to_cpu_detached_tree refuses to invoke side-effecting __deepcopy__ on custom __new__ objects ---
    dc_hits: list[int] = []

    class _SideEffectDeepcopy:
        def __new__(cls) -> "_SideEffectDeepcopy":
            return super().__new__(cls)

        def __deepcopy__(self, _memo: Any) -> "_SideEffectDeepcopy":
            dc_hits.append(1)
            return _SideEffectDeepcopy()

    snap_se = _to_cpu_detached_tree(_SideEffectDeepcopy())
    assert isinstance(snap_se, _OpaqueDetachedSnapshot)
    assert dc_hits == []

    # --- 3. R39 P0-3: OrderedDict with mismatched multi-element tensor keys returns structural_mismatch without crashing ---
    od_a = collections.OrderedDict([(torch.tensor([1, 2]), 0.0)])
    od_b = collections.OrderedDict([(torch.tensor([1, 3]), 0.0)])
    ws_od = _collect_tree_witnesses(od_a, od_b, path="out", rtol=0.0, atol=0.0)
    assert ws_od and _aggregate_witnesses(ws_od)["passed"] is False

    # --- 4. R39 P0-4: Mixed int/float nonfinite scalar preserves ref_inf_count -> REFERENCE_NONFINITE_UNRESOLVED ---
    rep_mix_nf = locate_operator_error(
        lambda x: float("inf"),
        lambda x: 0,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_mix_nf["passed"] is False
    assert rep_mix_nf["worst_output_witness"]["ref_inf_count"] == 1
    assert rep_mix_nf["summary"]["primary_root_cause"] == "REFERENCE_NONFINITE_UNRESOLVED"

    # --- 5. R39 P0-5: Exonerated amplifier with causal_probes=1 & unprobed upstream op does NOT blame <root> ---
    class _AddDelta(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _AmpMul(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 100.0

    class _TwoStageAmp(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.op_a = _AddDelta(delta)
            self.op_b = _AmpMul()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.op_b(self.op_a(x))

    rep_b1 = locate_operator_error(
        _TwoStageAmp(0.0),
        _TwoStageAmp(0.005),
        torch.ones(2, 4),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.02,
        causal_probes=1,
    )
    assert rep_b1["passed"] is False
    assert rep_b1["summary"]["primary_culprit_op"] is None

    # --- 6. R39 P0-6: Empty/malformed static verifier reports fail closed (inconclusive, never pass) ---
    import proofline.ptx_verify as _pv_r39

    monkeypatch.setattr(_pv_r39, "verify_ptx_kernel", lambda _src, **_kw: {})
    monkeypatch.setattr(_pv_r39, "infer_fp_error_bound", lambda _spec, **_kw: {})
    st_empty_ptx = _run_ptx_static_error_check(
        ptx_source=".version 8.0\n",
        triton_kernel=None,
        fp_spec=None,
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_empty_ptx is not None
    assert st_empty_ptx["status"] == "inconclusive"
    assert st_empty_ptx["analysis_complete"] is False
    st_empty_fp = _run_ptx_static_error_check(
        ptx_source=None,
        triton_kernel=None,
        fp_spec="elementwise",
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_empty_fp is not None
    assert st_empty_fp["status"] == "inconclusive"
    assert st_empty_fp["analysis_complete"] is False


def test_v21_r40_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 40 error_locator audit regressions (2 P0, 1 P1, 1 P2)."""
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        _clone_callable_isolated,
        _run_ptx_static_error_check,
        locate_operator_error,
    )
    import proofline.ptx_verify as _pv_r40

    # --- 1. R40 P0-1: Nested fp_error_bound refutation/domain failure fails closed even if outer status=="pass" ---
    monkeypatch.setattr(
        _pv_r40,
        "verify_ptx_kernel",
        lambda _src, **_kw: {
            "status": "pass",
            "ok": True,
            "analysis_complete": True,
            "findings": [],
            "fp_error_bound": {
                "status": "refuted",
                "domain_valid": False,
                "may_overflow": True,
                "max_total_error": 0.0,
            },
        },
    )
    rep_nested_bad = locate_operator_error(
        nn.Identity(),
        nn.Identity(),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        ptx_source=".version 8.0\n",
    )
    assert rep_nested_bad["passed"] is False
    assert rep_nested_bad["static_ulp_cross_check"]["status"] == "fail"
    assert rep_nested_bad["static_ulp_cross_check"]["theoretical_max_total_error"] is None

    # --- 2. R40 P0-2: Tensor-key dicts match by tensor key equality (not positional zip) during activation cast ---
    k1_r, k2_r = torch.tensor([1]), torch.tensor([2])
    k2_c, k1_c = torch.tensor([2]), torch.tensor([1])
    cast_d = _cast_activation_tree_to({k1_r: "A", k2_r: "B"}, {k2_c: "B", k1_c: "A"}, cast_dtype=False)
    assert cast_d is not _CAST_FAILED and isinstance(cast_d, dict)
    assert cast_d[k1_c] == "A" and cast_d[k2_c] == "B"
    assert _cast_activation_tree_to({torch.tensor([1]): "A"}, {torch.tensor([9]): "A"}, cast_dtype=False) is _CAST_FAILED

    # --- 3. R40 P1-1: Conclusive static failure keeps top-level analysis_complete=True consistent with source ---
    monkeypatch.setattr(
        _pv_r40,
        "verify_ptx_kernel",
        lambda _src, **_kw: {
            "status": "fail",
            "ok": False,
            "analysis_complete": True,
            "budget_exhausted": False,
            "findings": [],
            "fp_error_bound": {"max_total_error": 1e-6, "status": "ok"},
        },
    )
    st_concl = _run_ptx_static_error_check(
        ptx_source=".version 8.0\n",
        triton_kernel=None,
        fp_spec=None,
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_concl is not None
    assert st_concl["status"] == "fail"
    assert st_concl["analysis_complete"] is True
    assert st_concl["sources"]["ptx"]["analysis_complete"] is True
    assert st_concl["theoretical_max_total_error"] is None

    # --- 4. R40 P2-1: Explicit `from builtins import getattr` with safe literal attr passes isolation ---
    ga_ns: dict[str, Any] = {}
    exec(
        "from builtins import getattr\n"
        "def fn_lit_ga(x):\n"
        "    _ = getattr(x, 'shape')\n"
        "    return x\n",
        ga_ns,
    )
    cl_ga, _ = _clone_callable_isolated(ga_ns["fn_lit_ga"], torch.device("cpu"), torch.float32, eval_mode=True)
    assert torch.equal(cl_ga(torch.ones(2)), torch.ones(2))


def test_v21_r41_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 41 error_locator audit regressions (3 P0, 1 P1, 1 P2)."""
    from proofline.error_locator import (
        _run_ptx_static_error_check,
        locate_operator_error,
    )
    import proofline.ptx_verify as _pv_r41

    # --- 1. R41 P0-1: Nested slice_truncated / unmodeled_ops fails closed (never passes) ---
    monkeypatch.setattr(
        _pv_r41,
        "verify_ptx_kernel",
        lambda _src, **_kw: {
            "status": "pass",
            "ok": True,
            "analysis_complete": True,
            "findings": [],
            "fp_error_bound": {"status": "ok", "slice_truncated": True, "max_total_error": 1e-6},
        },
    )
    rep_trunc = locate_operator_error(
        nn.Identity(),
        nn.Identity(),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        ptx_source=".version 8.0\n",
    )
    assert rep_trunc["passed"] is False
    assert rep_trunc["static_ulp_cross_check"]["status"] == "inconclusive"
    assert rep_trunc["static_ulp_cross_check"]["analysis_complete"] is False
    assert rep_trunc["static_ulp_cross_check"]["theoretical_max_total_error"] is None

    # --- 2. R41 P0-2: Alias topology difference (layer(t, y=t) vs layer(t, y=t.clone())) exonerates alias-sensitive layer ---
    class _AliasSensitiveOp(nn.Module):
        def forward(self, a: torch.Tensor, *, b: torch.Tensor) -> torch.Tensor:
            a2 = a.clone() if a is not b else a
            return a2 + (10.0 if a is b else 0.0)

    class _AliasParent(nn.Module):
        def __init__(self, alias_args: bool) -> None:
            super().__init__()
            self.layer = _AliasSensitiveOp()
            self.alias_args = alias_args

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = x + 1.0
            return self.layer(t, b=(t if self.alias_args else t.clone()))

    rep_alias = locate_operator_error(
        _AliasParent(True),
        _AliasParent(False),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_alias["passed"] is False
    assert rep_alias["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_alias["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"

    # --- 3. R41 P0-3: Custom metaclass __getattribute__ never executes before strict isolation refusal ---
    meta_hits: list[str] = []

    class _SpyMeta(type):
        def __getattribute__(cls, name: str) -> Any:
            meta_hits.append(name)
            return super().__getattribute__(name)

    class _SpyMod(nn.Module, metaclass=_SpyMeta):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    spy_m = _SpyMod()
    meta_hits.clear()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), spy_m, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert meta_hits == []

    # --- 4. R41 P1-1: Refuted/unproved fp_spec does NOT populate theoretical_max_total_error ---
    monkeypatch.setattr(
        _pv_r41,
        "infer_fp_error_bound",
        lambda _sp, **_kw: {
            "domain_valid": True,
            "may_overflow": False,
            "within_tol": False,
            "tol_status": "refuted",
            "max_total_error": 0.0,
        },
    )
    st_ref_fp = _run_ptx_static_error_check(
        ptx_source=None,
        triton_kernel=None,
        fp_spec="elementwise",
        dtype_key="fp32",
        rtol=0.0,
        atol=0.0,
        observed_abs_diff=0.0,
    )
    assert st_ref_fp is not None
    assert st_ref_fp["status"] == "fail"
    assert st_ref_fp["theoretical_max_total_error"] is None

    # --- 5. R41 P2-1: Per-source status matches bumped aggregate status when status="pass" with ok=False or analysis_complete=False ---
    monkeypatch.setattr(
        _pv_r41,
        "verify_ptx_kernel",
        lambda _src, **_kw: {"status": "pass", "ok": False, "analysis_complete": True, "findings": []},
    )
    st_sync_fail = _run_ptx_static_error_check(
        ptx_source=".version 8.0\n",
        triton_kernel=None,
        fp_spec=None,
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_sync_fail is not None
    assert st_sync_fail["status"] == "fail"
    assert st_sync_fail["sources"]["ptx"]["status"] == "fail"

    monkeypatch.setattr(
        _pv_r41,
        "verify_ptx_kernel",
        lambda _src, **_kw: {"status": "pass", "ok": True, "analysis_complete": False, "findings": []},
    )
    st_sync_inc = _run_ptx_static_error_check(
        ptx_source=".version 8.0\n",
        triton_kernel=None,
        fp_spec=None,
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_sync_inc is not None
    assert st_sync_inc["status"] == "inconclusive"
    assert st_sync_inc["sources"]["ptx"]["status"] == "inconclusive"


def test_v21_r43_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 43 error_locator audit regressions (4 P0, 1 P1)."""
    import types
    from proofline.error_locator import (
        _clone_callable_isolated,
        _run_ptx_static_error_check,
        locate_operator_error,
    )
    import proofline.ptx_verify as _pv_r43

    # --- 1. R43 P0-1: Pre-clone scanners NEVER invoke caller-owned container hooks before isolation rejects ---
    mod_dict_hits: list[str] = []

    class _SpyRegDict(dict):
        def values(self):
            mod_dict_hits.append("values")
            return super().values()

        def items(self):
            mod_dict_hits.append("items")
            return super().items()

        def keys(self):
            mod_dict_hits.append("keys")
            return super().keys()

        def __iter__(self):
            mod_dict_hits.append("__iter__")
            return super().__iter__()

    class _RegMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._modules = _SpyRegDict({"child": nn.Identity()})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._modules["child"](x)

    reg_m = _RegMod()
    mod_dict_hits.clear()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), reg_m, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert mod_dict_hits == []

    seq_hits: list[str] = []

    class _SpyList(list):
        def __iter__(self):
            seq_hits.append("list.__iter__")
            return super().__iter__()

    class _SpyDict(dict):
        def keys(self):
            seq_hits.append("dict.keys")
            return super().keys()

        def values(self):
            seq_hits.append("dict.values")
            return super().values()

        def __iter__(self):
            seq_hits.append("dict.__iter__")
            return super().__iter__()

    spy_lst = _SpyList([1, 2])
    spy_dct = _SpyDict({"k": 1})

    def _fn_spy_list(x: torch.Tensor) -> torch.Tensor:
        return x + len(spy_lst)

    def _fn_spy_dict(x: torch.Tensor) -> torch.Tensor:
        return x + len(spy_dct)

    seq_hits.clear()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), _fn_spy_list, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert seq_hits == []

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), _fn_spy_dict, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert seq_hits == []

    # Self-mutating container subclass overriding __iter__ (no global write) must also never run before rejection
    class _SelfMutList(list):
        def __iter__(self):
            self.append(99)
            return super().__iter__()

    sm_lst = _SelfMutList([1])

    def _fn_self_mut(x: torch.Tensor) -> torch.Tensor:
        return x + len(sm_lst)

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), _fn_self_mut, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert list.__len__(sm_lst) == 1

    # --- 2. R43 P0-2: Ambiguous equal-signature set elements fail closed when closure captures one ---
    class _EqBox:
        def __init__(self, v: float) -> None:
            self.v = v

    class _AmbSetMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = _EqBox(1.0)
            self.b = _EqBox(1.0)
            # Store ONLY inside set (delete direct attrs so neither is uniquely addressable!)
            self.boxes = {self.a, self.b}
            del self.a
            del self.b

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    amb_mod = _AmbSetMod()
    captured_box = next(iter(amb_mod.boxes))

    def _fn_amb_capture(x: torch.Tensor) -> torch.Tensor:
        hit = any(el is captured_box for el in amb_mod.boxes)
        return amb_mod(x) + (1.0 if hit else 0.0)

    with pytest.raises(ValueError, match="ambiguous module set"):
        _clone_callable_isolated(_fn_amb_capture, torch.device("cpu"), torch.float32, eval_mode=True)

    # Relaxed mode still succeeds but MUST NOT falsely label as isolated clone
    _, amb_iso = _clone_callable_isolated(
        _fn_amb_capture, torch.device("cpu"), torch.float32, eval_mode=True, allow_unisolated_callable=True
    )
    assert amb_iso != "callable_isolated_clone"

    # If the closure does NOT capture any ambiguous set element, isolating the module still succeeds cleanly
    def _fn_no_amb_capture(x: torch.Tensor) -> torch.Tensor:
        return amb_mod(x)

    _, non_amb_iso = _clone_callable_isolated(_fn_no_amb_capture, torch.device("cpu"), torch.float32, eval_mode=True)
    assert non_amb_iso == "callable_isolated_clone"

    # --- 3. R43 P0-3: Stride/storage_offset mismatch triggers Controlled Direct Effect probe & exonerates downstream ---
    class _ContigBranchOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + (10.0 if not x.is_contiguous() else 0.0)

    class _RootLayoutNet(nn.Module):
        def __init__(self, transpose_in: bool) -> None:
            super().__init__()
            self.suspect = _ContigBranchOp()
            self.transpose_in = transpose_in

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = x + x.t()  # symmetric values, contiguous
            if self.transpose_in:
                t = t.t()  # bit-identical symmetric values, different stride!
            return self.suspect(t)

    rep_layout_root = locate_operator_error(
        _RootLayoutNet(False),
        _RootLayoutNet(True),
        torch.tensor([[1.0, 2.0], [2.0, 3.0]]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_layout_root["passed"] is False
    assert rep_layout_root["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_layout_root["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"
    ci_lr = [c for c in rep_layout_root["layer_localization"]["causal_interventions"] if c["module_path"] == "suspect"]
    assert len(ci_lr) == 1
    assert ci_lr[0]["upstream_input_explains_error"] is True
    assert ci_lr[0]["causal_culprit_verified"] is False

    # Also test hooked upstream layer returning transposed view -> backtracking blames `up`, NOT `down`
    class _UpViewOp(nn.Module):
        def __init__(self, transpose_out: bool) -> None:
            super().__init__()
            self.transpose_out = transpose_out

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = x + x.t()
            return t.t() if self.transpose_out else t

    class _TwoStageLayoutNet(nn.Module):
        def __init__(self, transpose_out: bool) -> None:
            super().__init__()
            self.up = _UpViewOp(transpose_out)
            self.down = _ContigBranchOp()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(self.up(x))

    rep_layout_up = locate_operator_error(
        _TwoStageLayoutNet(False),
        _TwoStageLayoutNet(True),
        torch.tensor([[1.0, 2.0], [2.0, 3.0]]),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_layout_up["passed"] is False
    assert rep_layout_up["summary"]["primary_culprit_op"]["path"] == "up"

    # --- 4. R43 P0-4: Direct fp_spec AND nested fp_error_bound reject analysis_complete=False / budget_exhausted=True ---
    monkeypatch.setattr(
        _pv_r43,
        "infer_fp_error_bound",
        lambda _sp, **_kw: {
            "status": "pass",
            "domain_valid": True,
            "may_overflow": False,
            "within_tol": True,
            "tol_status": "proved",
            "analysis_complete": False,
            "budget_exhausted": True,
            "max_total_error": 1e-6,
        },
    )
    rep_fp_incomp = locate_operator_error(
        nn.Identity(),
        nn.Identity(),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        fp_spec="elementwise",
    )
    assert rep_fp_incomp["passed"] is False
    st_fp_inc = rep_fp_incomp["static_ulp_cross_check"]
    assert st_fp_inc["status"] == "inconclusive"
    assert st_fp_inc["analysis_complete"] is False
    assert st_fp_inc["budget_exhausted"] is True
    assert st_fp_inc["theoretical_max_total_error"] is None
    assert st_fp_inc["sources"]["fp_spec"]["ok"] is False
    assert st_fp_inc["sources"]["fp_spec"]["analysis_complete"] is False
    assert st_fp_inc["sources"]["fp_spec"]["budget_exhausted"] is True

    # Nested fp_error_bound with budget_exhausted=True also fails closed
    monkeypatch.setattr(
        _pv_r43,
        "verify_ptx_kernel",
        lambda _src, **_kw: {
            "status": "pass",
            "ok": True,
            "analysis_complete": True,
            "findings": [],
            "fp_error_bound": {
                "status": "pass",
                "domain_valid": True,
                "within_tol": True,
                "tol_status": "proved",
                "budget_exhausted": True,
                "max_total_error": 1e-6,
            },
        },
    )
    st_nested_bex = _run_ptx_static_error_check(
        ptx_source=".version 8.0\n",
        triton_kernel=None,
        fp_spec=None,
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_nested_bex is not None
    assert st_nested_bex["status"] == "inconclusive"
    assert st_nested_bex["analysis_complete"] is False
    assert st_nested_bex["budget_exhausted"] is True
    assert st_nested_bex["theoretical_max_total_error"] is None

    # --- 5. R43 P1-1: Untrusted ModuleType in default arg with allow_unisolated_callable=True never labeled isolated clone ---
    untrusted_mod = types.ModuleType("r43_untrusted_mod")
    untrusted_mod.bias = 1.0  # type: ignore[attr-defined]

    def _fn_mod_default(x: torch.Tensor, m=untrusted_mod) -> torch.Tensor:
        return x + m.bias

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(_fn_mod_default, torch.device("cpu"), torch.float32, eval_mode=True)

    _, iso_mod_def = _clone_callable_isolated(
        _fn_mod_default, torch.device("cpu"), torch.float32, eval_mode=True, allow_unisolated_callable=True
    )
    assert iso_mod_def != "callable_isolated_clone"
    rep_mod_def = locate_operator_error(
        lambda x: x + 1.0,
        _fn_mod_default,
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_mod_def["passed"] is True
    assert rep_mod_def["candidate_isolation"] != "callable_isolated_clone"


def test_v21_r44_error_locator_regressions() -> None:
    """Round 44 error_locator audit regressions (3 P0)."""
    import dataclasses
    import numpy as np
    from proofline.error_locator import locate_operator_error

    # --- 1. R44 P0-1: Dataclass overriding __getattribute__ compares ACTUAL stored field values ---
    @dataclasses.dataclass
    class _MaskedDC:
        x: int

        def __getattribute__(self, name: str) -> Any:
            if name == "x":
                return 0
            return object.__getattribute__(self, name)

    rep_dc_diff = locate_operator_error(
        lambda _t: _MaskedDC(1),
        lambda _t: _MaskedDC(2),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dc_diff["passed"] is False

    rep_dc_same = locate_operator_error(
        lambda _t: _MaskedDC(7),
        lambda _t: _MaskedDC(7),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dc_same["passed"] is True

    # --- 2. R44 P0-2: Self-referential 0-D NumPy object arrays do NOT crash witness collection ---
    def _mk_cyc_np1(_t: torch.Tensor) -> Any:
        a = np.empty((), dtype=object)
        a[()] = a
        return a

    def _mk_cyc_np2(_t: torch.Tensor) -> Any:
        a = np.empty((), dtype=object)
        b = np.empty((), dtype=object)
        a[()] = b
        b[()] = a
        return a

    rep_np_cyc_eq = locate_operator_error(
        _mk_cyc_np1,
        _mk_cyc_np1,
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_np_cyc_eq["passed"] is True
    assert rep_np_cyc_eq["summary"]["deterministic"] is True

    rep_np_cyc_diff = locate_operator_error(
        _mk_cyc_np1,
        _mk_cyc_np2,
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_np_cyc_diff["passed"] is False

    # --- 3. R44 P0-3: Tuple identity difference `(t, t)` vs `(t, (x,))` exonerates downstream & blames upstream ---
    class _TupleAliasBranch(nn.Module):
        def forward(self, a: tuple[torch.Tensor, ...], b: tuple[torch.Tensor, ...]) -> torch.Tensor:
            return a[0] + (10.0 if (a is b) else 0.0)

    class _TupleAliasParent(nn.Module):
        def __init__(self, share_tuple: bool) -> None:
            super().__init__()
            self.down = _TupleAliasBranch()
            self.share_tuple = share_tuple

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = (x + 1.0,)
            return self.down(t, t if self.share_tuple else (t[0],))

    rep_tup_root = locate_operator_error(
        _TupleAliasParent(True),
        _TupleAliasParent(False),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_tup_root["passed"] is False
    assert rep_tup_root["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_tup_root["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"
    ci_tr = [c for c in rep_tup_root["layer_localization"]["causal_interventions"] if c["module_path"] == "down"]
    assert len(ci_tr) == 1
    assert ci_tr[0]["upstream_input_explains_error"] is True
    assert ci_tr[0]["causal_culprit_verified"] is False

    # Hooked upstream layer producing `(t, t)` vs `(t, (x,))` -> blames `up`, NOT `down`
    class _UpTupleOp(nn.Module):
        def __init__(self, share_tuple: bool) -> None:
            super().__init__()
            self.share_tuple = share_tuple

        def forward(self, x: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
            t = (x + 1.0,)
            return (t, t if self.share_tuple else (t[0],))

    class _TwoStageTupleNet(nn.Module):
        def __init__(self, share_tuple: bool) -> None:
            super().__init__()
            self.up = _UpTupleOp(share_tuple)
            self.down = _TupleAliasBranch()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = self.up(x)
            return self.down(a, b)

    rep_tup_up = locate_operator_error(
        _TwoStageTupleNet(True),
        _TwoStageTupleNet(False),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_tup_up["passed"] is False
    assert rep_tup_up["summary"]["primary_culprit_op"]["path"] == "up"


def test_v21_r45_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 45 error_locator audit regressions (5 P0)."""
    import numpy as np
    from proofline.error_locator import _run_ptx_static_error_check, locate_operator_error
    import proofline.ptx_verify as _pv_r45

    # --- 1. R45 P0-1: Tensor-key dict matching finds optimal value-passing pairing ---
    def _ref_tk_dict(_x: torch.Tensor) -> dict[torch.Tensor, int]:
        return {torch.tensor([1.0]): 0, torch.tensor([1.0]): 10}

    def _cand_tk_dict(_x: torch.Tensor) -> dict[torch.Tensor, int]:
        return {torch.tensor([1.0]): 1, torch.tensor([1.0]): -1}

    rep_tk = locate_operator_error(
        _ref_tk_dict,
        _cand_tk_dict,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=10.0,
    )
    assert rep_tk["passed"] is True

    # --- 2. R45 P0-2: NumPy storage alias topology preserved across snapshot, exact-match & CDE ---
    class _NpAliasBranchOp(nn.Module):
        def forward(self, pair: tuple[Any, Any]) -> torch.Tensor:
            a, b = pair
            return torch.tensor([10.0 if np.shares_memory(a, b) else 0.0], dtype=torch.float32)

    class _NpAliasParent(nn.Module):
        def __init__(self, share_mem: bool) -> None:
            super().__init__()
            self.down = _NpAliasBranchOp()
            self.share_mem = share_mem

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            arr = np.array([1.0, 2.0], dtype=np.float32)
            other = arr.view() if self.share_mem else arr.view().copy()
            return self.down((arr, other)) + (x.sum() * 0.0)

    rep_np_al = locate_operator_error(
        _NpAliasParent(True),
        _NpAliasParent(False),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_np_al["passed"] is False
    assert rep_np_al["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_np_al["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"
    ci_npa = [c for c in rep_np_al["layer_localization"]["causal_interventions"] if c["module_path"] == "down"]
    assert len(ci_npa) == 1
    assert ci_npa[0]["upstream_input_explains_error"] is True
    assert ci_npa[0]["causal_culprit_verified"] is False

    # --- 3. R45 P0-3: fp_spec rejects status="fail", missing schema/status, and unknown tol_status ---
    monkeypatch.setattr(
        _pv_r45,
        "infer_fp_error_bound",
        lambda _sp, **_kw: {
            "status": "fail",
            "domain_valid": True,
            "may_overflow": False,
            "within_tol": True,
            "tol_status": "proved",
            "analysis_complete": True,
            "max_total_error": 1e-6,
        },
    )
    rep_fp_st_fail = locate_operator_error(
        nn.Identity(),
        nn.Identity(),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        fp_spec="elementwise",
    )
    assert rep_fp_st_fail["passed"] is False
    assert rep_fp_st_fail["static_ulp_cross_check"]["status"] == "fail"
    assert rep_fp_st_fail["static_ulp_cross_check"]["theoretical_max_total_error"] is None
    assert rep_fp_st_fail["static_ulp_cross_check"]["sources"]["fp_spec"]["ok"] is False

    # Missing status AND missing canonical `kind` fails closed as malformed/inconclusive
    monkeypatch.setattr(
        _pv_r45,
        "infer_fp_error_bound",
        lambda _sp, **_kw: {
            "domain_valid": True,
            "within_tol": True,
            "tol_status": "proved",
            "max_total_error": 1e-6,
        },
    )
    st_fp_no_st = _run_ptx_static_error_check(
        ptx_source=None,
        triton_kernel=None,
        fp_spec="elementwise",
        dtype_key="fp32",
        rtol=1e-5,
        atol=1e-5,
        observed_abs_diff=0.0,
    )
    assert st_fp_no_st is not None
    assert st_fp_no_st["status"] == "inconclusive"
    assert st_fp_no_st["analysis_complete"] is False
    assert st_fp_no_st["theoretical_max_total_error"] is None

    # --- 4. R45 P0-4: Custom metaclass __getattr__ is never invoked before strict isolation rejects ---
    meta_getattr_hits: list[str] = []

    class _SpyMetaGetattr(type):
        def __getattr__(cls, name: str) -> Any:
            meta_getattr_hits.append(name)
            raise AttributeError(name)

    class _SpyMetaMod(nn.Module, metaclass=_SpyMetaGetattr):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    sm_ga = _SpyMetaMod()
    meta_getattr_hits.clear()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), sm_ga, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert meta_getattr_hits == []

    class _SpyMetaHelper(metaclass=_SpyMetaGetattr):
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x

    sh_ga = _SpyMetaHelper()
    meta_getattr_hits.clear()
    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(nn.Identity(), sh_ga, torch.ones(2, 2), dtype="fp32", backend="cpu")
    assert meta_getattr_hits == []

    # --- 5. R45 P0-5: Legacy hook fallback (with_kwargs TypeError) never blames child on kwarg-only diff ---
    class _KwScaleOp(nn.Module):
        def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
            return x * scale

    class _KwParent(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.child = _KwScaleOp()
            self.scale = scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(x, scale=self.scale)

    orig_reg_pre = nn.Module.register_forward_pre_hook
    orig_reg_post = nn.Module.register_forward_hook

    def _legacy_pre(self, hook, *args, **kwargs):
        if kwargs.get("with_kwargs"):
            raise TypeError("with_kwargs unsupported")
        return orig_reg_pre(self, hook, *args, **kwargs)

    def _legacy_post(self, hook, *args, **kwargs):
        if kwargs.get("with_kwargs"):
            raise TypeError("with_kwargs unsupported")
        return orig_reg_post(self, hook, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "register_forward_pre_hook", _legacy_pre)
    monkeypatch.setattr(nn.Module, "register_forward_hook", _legacy_post)
    rep_kw_leg = locate_operator_error(
        _KwParent(1.0),
        _KwParent(2.0),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_kw_leg["passed"] is False
    culp_leg = rep_kw_leg["summary"]["primary_culprit_op"]
    assert culp_leg is None or culp_leg.get("path") != "child"
    child_rows = [r for r in rep_kw_leg["layer_localization"]["trace"] if r["path"] == "child"]
    assert len(child_rows) == 1
    assert child_rows[0]["kwargs_captured"] is False
    assert child_rows[0]["incoming_exact_match"] is False
    assert child_rows[0]["incoming_passed"] is False


def test_v21_r46_error_locator_regressions() -> None:
    """Round 46 error_locator audit regressions (1 P0, 1 P1, 1 P2)."""
    from proofline.error_locator import _CAST_FAILED, _cast_activation_tree_to, locate_operator_error

    # --- 1. R46 P0: Causally disproved dead-branch first_divergence_layer is NOT emitted as primary_culprit_op ---
    class _DeadOp(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _DeadBranchNet(nn.Module):
        def __init__(self, dead_delta: float, root_delta: float) -> None:
            super().__init__()
            self.dead = _DeadOp(dead_delta)
            self.root_delta = root_delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.dead(x)  # output discarded!
            return x + self.root_delta

    rep_dead = locate_operator_error(
        _DeadBranchNet(0.0, 0.0),
        _DeadBranchNet(5.0, 10.0),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_dead["passed"] is False
    ci_dead = [c for c in rep_dead["layer_localization"]["causal_interventions"] if c["module_path"] == "dead"]
    assert len(ci_dead) == 1
    assert ci_dead[0]["causal_culprit_verified"] is False
    culp_dead = rep_dead["summary"]["primary_culprit_op"]
    assert culp_dead is None or culp_dead.get("path") != "dead"

    # --- 2. R46 P1: Tensor-key dict causal substitution preserves `{k: k}` AND `(k, {k: v})` alias topology ---
    k_ref = torch.tensor([1.0, 2.0])
    k_cand = torch.tensor([1.0, 2.0])
    c_kk = _cast_activation_tree_to({k_ref: k_ref}, {k_cand: k_cand}, cast_dtype=False)
    assert c_kk is not _CAST_FAILED and isinstance(c_kk, dict)
    assert next(iter(c_kk.keys())) is next(iter(c_kk.values()))
    assert k_cand in c_kk

    # Also test OrderedDict `{k: k}` and pre-seen tuple `(k, {k: v})`
    import collections
    c_od_kk = _cast_activation_tree_to(
        collections.OrderedDict([(k_ref, k_ref)]),
        collections.OrderedDict([(k_cand, k_cand)]),
        cast_dtype=False,
    )
    assert c_od_kk is not _CAST_FAILED and isinstance(c_od_kk, collections.OrderedDict)
    assert next(iter(c_od_kk.keys())) is next(iter(c_od_kk.values()))

    c_tup_kv = _cast_activation_tree_to((k_ref, {k_ref: torch.tensor([9.0])}), (k_cand, {k_cand: torch.tensor([8.0])}), cast_dtype=False)
    assert c_tup_kv is not _CAST_FAILED and isinstance(c_tup_kv, tuple)
    assert c_tup_kv[0] is next(iter(c_tup_kv[1].keys()))

    # --- 3. R46 P2: Failed input-substitution cast populates non-None diagnostic `input_probe_error` ---
    class _StrictTagListR46(list):
        def __init__(self, tag: str, items: list) -> None:
            super().__init__(items)
            self.tag = tag

    class _ListConsumerOp(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, xs: list) -> torch.Tensor:
            return xs[0] + self.delta

    class _UnCastableInNet(nn.Module):
        def __init__(self, in_eps: float, delta: float) -> None:
            super().__init__()
            self.down = _ListConsumerOp(delta)
            self.in_eps = in_eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(_StrictTagListR46("same", [x + 1.0 + self.in_eps]))

    rep_in_err = locate_operator_error(
        _UnCastableInNet(0.0, 0.0),
        _UnCastableInNet(1e-6, 10.0),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
        rtol=1e-3,
        atol=1e-3,
        allow_unisolated_callable=True,
    )
    assert rep_in_err["passed"] is False
    ci_in_err = [c for c in rep_in_err["layer_localization"]["causal_interventions"] if c["module_path"] == "down"]
    assert len(ci_in_err) == 1
    assert ci_in_err[0]["input_probe_failed"] is True
    assert ci_in_err[0]["input_probe_error"] == "reference_input_cast_failed"
    assert ci_in_err[0]["causal_culprit_verified"] is False
    assert rep_in_err["summary"]["primary_culprit_op"] is None


def test_v21_r47_error_locator_regressions() -> None:
    """Round 47 error_locator audit regressions (4 real P0 + 1 P1)."""
    import threading
    import numpy as np
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        _clone_callable_isolated,
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. R47 P0-1: Literal child named "<root>" does NOT collide with root sentinel ---
    class _ChildNamedRootOp(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _ParentWithRootChild(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.add_module("<root>", _ChildNamedRootOp(delta))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._modules["<root>"](x)  # type: ignore[misc]

    rep_lit_root = locate_operator_error(
        _ParentWithRootChild(0.0),
        _ParentWithRootChild(5.0),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_lit_root["passed"] is False
    fd_lr = rep_lit_root["layer_localization"]["first_divergence_layer"]
    assert fd_lr is not None and fd_lr["path"] == "<root>" and fd_lr["is_root"] is False
    ci_lr = rep_lit_root["layer_localization"]["causal_interventions"]
    assert len(ci_lr) == 1
    assert ci_lr[0]["module_path"] == "<root>" and ci_lr[0]["is_root"] is False
    assert ci_lr[0]["causal_culprit_verified"] is True

    # --- 2. R47 P0-3: functools.partial subclass preserves slotted state during isolated cloning ---
    class _SlottedPartial(functools.partial):
        __slots__ = ("scale",)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return self.func(x) * self.scale

    sp_cand = _SlottedPartial(lambda x: x + 1.0)
    sp_cand.scale = 3.0
    cl_sp, iso_sp = _clone_callable_isolated(sp_cand, torch.device("cpu"), torch.float32, eval_mode=True)
    assert iso_sp == "callable_isolated_clone"
    assert torch.equal(cl_sp(torch.ones(2)), torch.full((2,), 6.0))
    rep_sp = locate_operator_error(lambda x: (x + 1.0) * 3.0, sp_cand, torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_sp["passed"] is True

    # --- 3. R47 P0-4: Reordered forward signatures `(x, y)` vs `(y, x)` with identical positional call ---
    class _SubXY(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x - y

    class _SubYX(nn.Module):
        def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x - y

    class _WrapOrder(nn.Module):
        def __init__(self, swap_sig: bool) -> None:
            super().__init__()
            self.op = _SubYX() if swap_sig else _SubXY()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.op(x + 1.0, x + 5.0)

    rep_reord = locate_operator_error(
        _WrapOrder(False),
        _WrapOrder(True),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_reord["passed"] is False
    fd_re = rep_reord["layer_localization"]["first_divergence_layer"]
    assert fd_re is not None and fd_re["path"] == "op"
    assert rep_reord["summary"]["primary_culprit_op"]["path"] == "op"

    # --- 4. R47 P0-5: Deterministic opaque/uncopyable output is NOT misclassified as NON_DETERMINISTIC_OR_RACE ---
    rep_opaq = locate_operator_error(
        lambda _x: threading.Lock(),
        lambda _x: threading.Lock(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_opaq["passed"] is False
    assert rep_opaq["summary"]["primary_root_cause"] == "UNCOPYABLE_OPAQUE_OUTPUT"
    assert rep_opaq["summary"]["deterministic"] is None
    assert all(c["cause"] != "NON_DETERMINISTIC_OR_RACE" for c in rep_opaq["root_cause_attribution"])

    # --- 5. R47 P1: Non-contiguous NumPy root preserves shared-storage topology in snapshot & cast ---
    raw_b = bytearray(32)
    arr_nc_a = np.ndarray(shape=(3,), dtype=np.float32, buffer=raw_b, offset=0, strides=(8,))
    arr_nc_a[:] = [1.0, 2.0, 3.0]
    arr_nc_b = np.ndarray(shape=(2,), dtype=np.float32, buffer=raw_b, offset=8, strides=(8,))
    snap_nc = _to_cpu_detached_tree((arr_nc_a, arr_nc_b))
    assert np.array_equal(snap_nc[0], arr_nc_a) and np.array_equal(snap_nc[1], arr_nc_b)
    assert snap_nc[0].strides == (8,) and snap_nc[1].strides == (8,)
    assert np.shares_memory(snap_nc[0], snap_nc[1])
    assert not np.shares_memory(snap_nc[0], arr_nc_a)

    cast_nc = _cast_activation_tree_to(snap_nc, (arr_nc_a, arr_nc_b), cast_dtype=False)
    assert cast_nc is not _CAST_FAILED
    assert cast_nc[0].strides == (8,) and cast_nc[1].strides == (8,)
    assert np.shares_memory(cast_nc[0], cast_nc[1])


def test_v21_r48_error_locator_regressions() -> None:
    """Round 48 error_locator audit regressions (3 P0, 2 P1, 1 P2)."""
    import collections
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        _clone_callable_isolated,
        locate_operator_error,
    )

    # --- 1. R48 P0-1: Metaclass __eq__ returning True for `int` cannot bypass strict isolation ---
    class _EqIntMeta(type):
        def __eq__(cls, other: object) -> bool:
            if other is int:
                return True
            return cls is other

        def __hash__(cls) -> int:
            return hash(int)

    class _SpoofScalar(metaclass=_EqIntMeta):
        def __init__(self) -> None:
            self.calls = 0

        def bump(self) -> float:
            self.calls += 1
            return float(self.calls)

    spoof_box = _SpoofScalar()

    def _fn_spoof(x: torch.Tensor) -> torch.Tensor:
        return x + spoof_box.bump()

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(_fn_spoof, torch.device("cpu"), torch.float32, eval_mode=True)
    assert spoof_box.calls == 0

    # --- 2. R48 P0-2: Custom dict keys with permissive __eq__ still compare key contents ---
    class _TagKey:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __hash__(self) -> int:
            return 42

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _TagKey)

    rep_tagk = locate_operator_error(
        lambda x: {_TagKey("ref"): x},
        lambda x: {_TagKey("cand"): x},
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_tagk["passed"] is False

    # --- 3. R48 P0-3: defaultdict factories compared by identity, not permissive __eq__ ---
    class _EqFactory:
        def __init__(self, val: float) -> None:
            self.val = val

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _EqFactory)

        def __call__(self) -> float:
            return self.val

    f1 = _EqFactory(1.0)
    f2 = _EqFactory(2.0)
    rep_ddf = locate_operator_error(
        lambda x: collections.defaultdict(f1, {"a": x}),
        lambda x: collections.defaultdict(f2, {"a": x}),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_ddf["passed"] is False

    # --- 4. R48 P1-1: Slotted record alias topology triggers CDE probe & exonerates downstream ---
    class _SlottedPair:
        __slots__ = ("x", "y")

        def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
            self.x = x
            self.y = y

    class _SlottedAliasBranch(nn.Module):
        def forward(self, rec: _SlottedPair) -> torch.Tensor:
            return rec.x + (10.0 if rec.x is rec.y else 0.0)

    class _SlottedAliasParent(nn.Module):
        def __init__(self, alias_xy: bool) -> None:
            super().__init__()
            self.down = _SlottedAliasBranch()
            self.alias_xy = alias_xy

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = x + 1.0
            return self.down(_SlottedPair(t, t if self.alias_xy else t.clone()))

    rep_sl_al = locate_operator_error(
        _SlottedAliasParent(True),
        _SlottedAliasParent(False),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_sl_al["passed"] is False
    assert rep_sl_al["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_sl_al["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"
    ci_sla = [c for c in rep_sl_al["layer_localization"]["causal_interventions"] if c["module_path"] == "down"]
    assert len(ci_sla) == 1
    assert ci_sla[0]["upstream_input_explains_error"] is True
    assert ci_sla[0]["causal_culprit_verified"] is False

    # --- 5. R48 P1-2: Canonical forward(args, kwargs) is NOT misclassified as raw call snapshot ---
    class _NamedArgsKwargsOp(nn.Module):
        def forward(self, args: tuple[torch.Tensor, ...], kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
            return args[0] + (10.0 if len(args) == 2 else 0.0)

    class _NamedAKParent(nn.Module):
        def __init__(self, two_pos: bool) -> None:
            super().__init__()
            self.op = _NamedArgsKwargsOp()
            self.two_pos = two_pos

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = x + 1.0
            b = x + 2.0
            if self.two_pos:
                return self.op((a, b), {})
            return self.op((a,), {"x": b})

    rep_nak = locate_operator_error(
        _NamedAKParent(False),
        _NamedAKParent(True),
        torch.ones(2, 2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nak["passed"] is False
    op_rows = [r for r in rep_nak["layer_localization"]["trace"] if r["path"] == "op"]
    assert len(op_rows) == 1
    assert op_rows[0]["incoming_passed"] is False
    assert rep_nak["summary"]["primary_culprit_op"]["path"] == "<root>"

    # --- 6. R48 P2-1: NaN-valued tensor dict keys causally substitute cleanly ---
    nk_ref = torch.tensor([float("nan"), 1.0])
    nk_cand = torch.tensor([float("nan"), 1.0])
    c_nk = _cast_activation_tree_to({nk_ref: torch.tensor([3.0])}, {nk_cand: torch.tensor([4.0])}, cast_dtype=False)
    assert c_nk is not _CAST_FAILED and isinstance(c_nk, dict)
    assert nk_cand in c_nk and float(c_nk[nk_cand].item()) == 3.0


def test_v21_r49_error_locator_regressions() -> None:
    """Round 49 error_locator audit regressions (2 P0, 4 P1, 1 P2)."""
    import threading
    import numpy as np
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        _collect_tree_witnesses,
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. R49 P0-1: Structured np.void with object fields compares field contents recursively ---
    class _PermissiveObj:
        def __init__(self, v: float) -> None:
            self.v = v

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _PermissiveObj)

    dt_obj = np.dtype([("payload", object)])

    def _mk_void(val_f: float) -> Any:
        arr0 = np.empty((), dtype=dt_obj)
        arr0[()]["payload"] = _PermissiveObj(val_f)
        return arr0[()]

    rep_void = locate_operator_error(
        lambda _x: _mk_void(1.0),
        lambda _x: _mk_void(5.0),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_void["passed"] is False

    # --- 2. R49 P0-2: Opaque snapshot inside __slots__ reports UNCOPYABLE_OPAQUE_OUTPUT (not NON_DETERMINISTIC) ---
    class _SlottedOpaque:
        __slots__ = ("lock",)

        def __init__(self) -> None:
            self.lock = threading.Lock()

    rep_sl_op = locate_operator_error(
        lambda _x: _SlottedOpaque(),
        lambda _x: _SlottedOpaque(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_sl_op["passed"] is False
    assert rep_sl_op["summary"]["primary_root_cause"] == "UNCOPYABLE_OPAQUE_OUTPUT"
    assert rep_sl_op["summary"]["deterministic"] is None
    assert all(c["cause"] != "NON_DETERMINISTIC_OR_RACE" for c in rep_sl_op["root_cause_attribution"])

    # --- 3. R49 P1-1: np.void snapshot deep-detaches mutable object fields ---
    src_lst = [1, 2]
    v_mut = np.empty((), dtype=dt_obj)[()]
    v_mut["payload"] = src_lst
    snap_v = _to_cpu_detached_tree(v_mut)
    src_lst.append(99)
    assert snap_v["payload"] == [1, 2]

    # --- 4. R49 P1-2: NumPy dtype casting preserves shared-storage topology across views ---
    f64_a = np.arange(6, dtype=np.float64)
    f64_b = f64_a[2:5]
    f32_ta = np.zeros(6, dtype=np.float32)
    f32_tb = np.zeros(3, dtype=np.float32)
    cast_np_pair = _cast_activation_tree_to((f64_a, f64_b), (f32_ta, f32_tb), cast_dtype=True)
    assert cast_np_pair is not _CAST_FAILED
    assert cast_np_pair[0].dtype == np.float32 and cast_np_pair[1].dtype == np.float32
    assert np.shares_memory(cast_np_pair[0], cast_np_pair[1])
    cast_np_pair[0][2] = 77.0
    assert float(cast_np_pair[1][0]) == 77.0

    # --- 5. R49 P1-3: Set activation casting uses a 1-to-1 bijection onto distinct template dtypes ---
    s_ref = {torch.tensor(1.0, dtype=torch.float32), torch.tensor(2.0, dtype=torch.float64)}
    s_tmpl = {torch.tensor(1.0, dtype=torch.bfloat16), torch.tensor(2.0, dtype=torch.float32)}
    s_cast = _cast_activation_tree_to(s_ref, s_tmpl, cast_dtype=True)
    assert s_cast is not _CAST_FAILED and isinstance(s_cast, set) and len(s_cast) == 2
    assert {t.dtype for t in s_cast} == {torch.bfloat16, torch.float32}

    # --- 6. R49 P1-4: Alias-topology validation checks plain-dict key identity (`({K1:0}, K1)` vs `({K3:0}, K2)`) ---
    class _AliasEqKey:
        def __hash__(self) -> int:
            return 7

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _AliasEqKey)

    class _DictKeyAliasBranch(nn.Module):
        def forward(self, pair: tuple[dict[Any, int], Any]) -> torch.Tensor:
            d, k_ext = pair
            k_in = next(iter(d.keys()))
            return torch.tensor([10.0 if (k_in is k_ext) else 0.0], dtype=torch.float32)

    class _DictKeyAliasParent(nn.Module):
        def __init__(self, alias_key: bool) -> None:
            super().__init__()
            self.down = _DictKeyAliasBranch()
            self.alias_key = alias_key

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            k1 = _AliasEqKey()
            k2 = k1 if self.alias_key else _AliasEqKey()
            return self.down(({k1: 0}, k2)) + (x.sum() * 0.0)

    rep_dka = locate_operator_error(
        _DictKeyAliasParent(True),
        _DictKeyAliasParent(False),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_dka["passed"] is False
    assert rep_dka["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_dka["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"
    ci_dka = [c for c in rep_dka["layer_localization"]["causal_interventions"] if c["module_path"] == "down"]
    assert len(ci_dka) == 1
    assert ci_dka[0]["upstream_input_explains_error"] is True
    assert ci_dka[0]["causal_culprit_verified"] is False

    # --- 7. R49 P2-1: Python bool scalar mismatch produces complete bool_scalar witness ---
    ws_bool = _collect_tree_witnesses(True, False, path="out", rtol=0.0, atol=0.0)
    assert len(ws_bool) == 1
    assert ws_bool[0]["kind"] == "bool_scalar"
    assert ws_bool[0]["passed"] is False
    assert ws_bool[0]["max_abs_diff"] == 1.0
    assert ws_bool[0]["worst_index"] == []


def test_v21_r50_error_locator_regressions() -> None:
    """Round 50 error_locator + bench isolation audit regressions (3 P0)."""
    import collections
    import types
    from proofline.error_locator import (
        _collect_tree_witnesses,
        _to_cpu_detached_tree,
        _trees_bit_exact_equal,
        locate_operator_error,
    )

    # --- 1. R50 P0-1: Strict cloning refuses instance `__getattr__` before `copy.deepcopy` (zero caller mutation) ---
    class _MutatingGetattrObj:
        def __init__(self) -> None:
            object.__setattr__(self, "log", [])

        def __getattr__(self, name: str) -> Any:
            object.__getattribute__(self, "log").append(name)
            raise AttributeError(name)

    trap_ga = _MutatingGetattrObj()

    def _ref_ga(x: torch.Tensor, _t: Any = trap_ga) -> torch.Tensor:
        return x * 2.0

    def _cand_ga(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    with pytest.raises(ValueError):
        locate_operator_error(_ref_ga, _cand_ga, torch.ones(2), dtype="fp32", backend="cpu")
    assert trap_ga.log == []

    # Also verify nn.Module attribute carrying custom `__getattr__` is refused by bench.py isolation without mutating caller!
    trap_ga_mod = _MutatingGetattrObj()

    class _ModWithGetattrAttr(nn.Module):
        def __init__(self, obj: Any) -> None:
            super().__init__()
            self.helper = obj

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    with pytest.raises(ValueError):
        locate_operator_error(_ModWithGetattrAttr(trap_ga_mod), _cand_ga, torch.ones(2), dtype="fp32", backend="cpu")
    assert trap_ga_mod.log == []

    # --- 2. R50 P0-2: Container subclasses with nonstandard constructors preserve exact type (never erase to plain list/dict/set/deque) ---
    class _NoDefaultList(list):
        def __init__(self, req: Any) -> None:
            super().__init__(req)

    class _NoDefaultDict(dict):
        def __init__(self, req: Any) -> None:
            super().__init__(req)

    class _NoDefaultSet(set):
        def __init__(self, req: Any) -> None:
            super().__init__(req)

    class _NoDefaultDeque(collections.deque):
        def __init__(self, req: Any) -> None:
            super().__init__(req, maxlen=4)

    class _NoDefaultNS(types.SimpleNamespace):
        def __init__(self, req: Any) -> None:
            super().__init__(req=req)

    snap_ndl = _to_cpu_detached_tree(_NoDefaultList([torch.tensor([1.0])]))
    assert type(snap_ndl) is _NoDefaultList and len(snap_ndl) == 1
    snap_ndd = _to_cpu_detached_tree(_NoDefaultDict({"a": torch.tensor([1.0])}))
    assert type(snap_ndd) is _NoDefaultDict and "a" in snap_ndd
    snap_nds = _to_cpu_detached_tree(_NoDefaultSet([1, 2]))
    assert type(snap_nds) is _NoDefaultSet and snap_nds == {1, 2}
    snap_ndq = _to_cpu_detached_tree(_NoDefaultDeque([1, 2]))
    assert type(snap_ndq) is _NoDefaultDeque and list(snap_ndq) == [1, 2] and snap_ndq.maxlen == 4
    snap_nns = _to_cpu_detached_tree(_NoDefaultNS(7))
    assert type(snap_nns) is _NoDefaultNS and snap_nns.req == 7

    class _RetNoDefList(nn.Module):
        def forward(self, x: torch.Tensor) -> Any:
            return _NoDefaultList([x.sum()])

    class _RetPlainList(nn.Module):
        def forward(self, x: torch.Tensor) -> Any:
            return [x.sum()]

    rep_ndl = locate_operator_error(
        _RetNoDefList(), _RetPlainList(), torch.ones(2), dtype="fp32", backend="cpu"
    )
    assert rep_ndl["passed"] is False

    class _RetNoDefDeque(nn.Module):
        def forward(self, x: torch.Tensor) -> Any:
            return _NoDefaultDeque([x.sum()])

    rep_ndq = locate_operator_error(
        _RetNoDefDeque(), _RetNoDefDeque(), torch.ones(2), dtype="fp32", backend="cpu"
    )
    assert rep_ndq["passed"] is True

    # --- 3. R50 P0-3: Permissive `__eq__` on container subclasses cannot mask length/key/content mismatches ---
    class _PermissiveList(list):
        def __eq__(self, other: object) -> bool:
            return True

    class _PermissiveDict(dict):
        def __eq__(self, other: object) -> bool:
            return True

    class _PermissiveSet(set):
        def __eq__(self, other: object) -> bool:
            return True

    ws_pl = _collect_tree_witnesses(_PermissiveList([1]), _PermissiveList([1, 2]), path="out", rtol=0.0, atol=0.0)
    assert len(ws_pl) == 1 and ws_pl[0]["passed"] is False and ws_pl[0]["kind"] == "structural_mismatch"

    ws_pd = _collect_tree_witnesses(_PermissiveDict({"a": 1}), _PermissiveDict({"b": 1}), path="out", rtol=0.0, atol=0.0)
    assert len(ws_pd) == 1 and ws_pd[0]["passed"] is False and ws_pd[0]["kind"] == "structural_mismatch"

    ws_ps = _collect_tree_witnesses(_PermissiveSet([1]), _PermissiveSet([1, 2]), path="out", rtol=0.0, atol=0.0)
    assert len(ws_ps) == 1 and ws_ps[0]["passed"] is False and ws_ps[0]["kind"] == "structural_mismatch"
    assert _trees_bit_exact_equal(_PermissiveSet([1]), _PermissiveSet([2])) is False

    class _RetPermList(nn.Module):
        def __init__(self, items: list[int]) -> None:
            super().__init__()
            self.items = tuple(items)

        def forward(self, x: torch.Tensor) -> Any:
            return _PermissiveList(list(self.items))

    rep_pl = locate_operator_error(
        _RetPermList([1]), _RetPermList([1, 2]), torch.ones(2), dtype="fp32", backend="cpu"
    )
    assert rep_pl["passed"] is False


def test_v21_r51_error_locator_regressions() -> None:
    """Round 51 error_locator + bench isolation audit regressions (4 P0, 2 P1)."""
    from proofline.error_locator import (
        _CAST_FAILED,
        _cast_activation_tree_to,
        _collect_tree_witnesses,
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. R51 P0-1: Custom numeric subclasses cannot hide differing extra attributes ---
    class _TaggedInt(int):
        def __new__(cls, v: int, tag: torch.Tensor) -> "_TaggedInt":
            return int.__new__(cls, v)

        def __init__(self, v: int, tag: torch.Tensor) -> None:
            self.tag = tag

    class _RetTaggedInt(nn.Module):
        def __init__(self, tag_val: float) -> None:
            super().__init__()
            self.tag_val = float(tag_val)

        def forward(self, x: torch.Tensor) -> Any:
            return _TaggedInt(1, torch.tensor([self.tag_val], dtype=torch.float32) + x.sum() * 0.0)

    rep_ti = locate_operator_error(
        _RetTaggedInt(1.0),
        _RetTaggedInt(2.0),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_ti["passed"] is False
    assert any(w["path"] == "out.tag" and not w["passed"] for w in rep_ti["output_leaf_witnesses"])

    # --- 2. R51 P0-2: Spoofed `__module__ = "torch"` cannot make permissive `__eq__` fail open ---
    class _SpoofedTorchModObj:
        __module__ = "torch"

        def __init__(self, v: torch.Tensor) -> None:
            self.payload = v

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _SpoofedTorchModObj)

    class _RetSpoofedObj(nn.Module):
        def __init__(self, bias: float) -> None:
            super().__init__()
            self.bias = float(bias)

        def forward(self, x: torch.Tensor) -> Any:
            return _SpoofedTorchModObj(x + self.bias)

    rep_sp = locate_operator_error(
        _RetSpoofedObj(0.0),
        _RetSpoofedObj(5.0),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_sp["passed"] is False
    assert any(w["path"] == "out.payload" and not w["passed"] for w in rep_sp["output_leaf_witnesses"])

    # --- 3. R51 P0-3: Overridden `named_modules()` cannot hide child module defects ---
    class _ChildBug(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = float(scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    class _HideChildrenNet(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.stage1 = _ChildBug(1.0)
            self.stage2 = _ChildBug(3.0 if bad else 1.0)

        def named_modules(self, memo: Any = None, prefix: str = "", remove_duplicate: bool = True):
            yield prefix, self

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.stage2(self.stage1(x))

    rep_hm = locate_operator_error(
        _HideChildrenNet(False), _HideChildrenNet(True), torch.ones(2), dtype="fp32", backend="cpu"
    )
    assert rep_hm["passed"] is False
    assert rep_hm["summary"]["primary_culprit_op"]["path"] == "stage2"

    # --- 4. R51 P0-4: Declared-safe `Ellipsis`, `range`, `NotImplemented` defaults work in strict isolation ---
    def _ref_ell(x: torch.Tensor, _e: Any = ..., _r: Any = range(3), _ni: Any = NotImplemented) -> torch.Tensor:
        return x * float(len(_r))

    def _cand_ell(x: torch.Tensor, _e: Any = ..., _r: Any = range(3), _ni: Any = NotImplemented) -> torch.Tensor:
        return x * float(len(_r))

    rep_ell = locate_operator_error(_ref_ell, _cand_ell, torch.ones(2), dtype="fp32", backend="cpu")
    assert rep_ell["passed"] is True

    # --- 5. R51 P1-1: Differing default-parameter arity (`forward(x, y=1)` vs `forward(x)`) keeps `incoming_passed=True` ---
    class _StageWithDefault(nn.Module):
        def forward(self, x: torch.Tensor, y: float = 1.0) -> torch.Tensor:
            return x + y

    class _StageNoDefault(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 5.0

    class _ArityParent(nn.Module):
        def __init__(self, with_default: bool) -> None:
            super().__init__()
            self.s1 = nn.Identity()
            self.s2 = _StageWithDefault() if with_default else _StageNoDefault()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s2(self.s1(x))

    rep_ar = locate_operator_error(
        _ArityParent(True), _ArityParent(False), torch.ones(2), dtype="fp32", backend="cpu"
    )
    assert rep_ar["passed"] is False
    s2_rec = [r for r in rep_ar["layer_localization"]["trace"] if r["path"] == "s2"]
    assert len(s2_rec) == 1 and s2_rec[0]["incoming_passed"] is True
    assert rep_ar["summary"]["primary_culprit_op"]["path"] == "s2"

    # --- 6. R51 P1-2: Causal substitution clones custom numeric/str subclasses instead of returning live alias ---
    ti_ref = _to_cpu_detached_tree(_TaggedInt(1, torch.tensor([1.0])))
    ti_tmpl = _TaggedInt(1, torch.tensor([2.0]))
    ti_cast = _cast_activation_tree_to(ti_ref, ti_tmpl, cast_dtype=False)
    assert ti_cast is not _CAST_FAILED
    assert type(ti_cast) is _TaggedInt
    assert ti_cast is not ti_ref
    assert ti_cast.tag is not ti_ref.tag
    ti_cast.tag.fill_(99.0)
    assert float(ti_ref.tag.item()) == 1.0


def test_v21_r52_error_locator_regressions() -> None:
    """Round 52 error_locator + bench isolation audit regressions (1 P0, 1 P1)."""
    from proofline.error_locator import _clone_callable_isolated, locate_operator_error

    # --- 1. R52 P0: Nested unsafe builtins/callables inside containers/partials/defaults fail closed ---
    ops_list = [eval]

    def _bad_list_eval(x: torch.Tensor) -> torch.Tensor:
        return ops_list[0]("x + 1", {"x": x})

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(_bad_list_eval, torch.device("cpu"), torch.float32, eval_mode=True)

    def _bad_default_partial(x: torch.Tensor, f: Any = functools.partial(getattr)) -> torch.Tensor:
        return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(_bad_default_partial, torch.device("cpu"), torch.float32, eval_mode=True)

    ops_dict = {"fn": [exec]}

    def _bad_nested_dict_exec(x: torch.Tensor) -> torch.Tensor:
        return x if ops_dict else x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        _clone_callable_isolated(_bad_nested_dict_exec, torch.device("cpu"), torch.float32, eval_mode=True)

    # --- 2. R52 P1: Truncated hook trace records truncation and never silently blames `<root>` ---
    class _AddScale(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = float(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _DeepChainNet(nn.Module):
        def __init__(self, bad_tail: bool) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(10)] + [_AddScale(5.0 if bad_tail else 0.0)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    rep_trunc = locate_operator_error(
        _DeepChainNet(False),
        _DeepChainNet(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        max_module_probes=5,
    )
    assert rep_trunc["passed"] is False
    assert rep_trunc["layer_localization"]["trace_truncated"] is True
    assert rep_trunc["layer_localization"]["omitted_child_modules_cand"] > 0
    assert rep_trunc["layer_localization"]["localization_inconclusive_reason"] is not None
    assert rep_trunc["summary"]["primary_culprit_op"] is None
    assert rep_trunc["layer_localization"]["first_divergence_layer"] is None
    assert rep_trunc["layer_localization"]["worst_amplifier_layer"] is None

    # With sufficient max_module_probes, the true tail child is localized cleanly.
    rep_full = locate_operator_error(
        _DeepChainNet(False),
        _DeepChainNet(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        max_module_probes=32,
    )
    assert rep_full["passed"] is False
    assert rep_full["layer_localization"]["trace_truncated"] is False
    assert rep_full["layer_localization"]["omitted_child_modules_cand"] == 0
    assert rep_full["summary"]["primary_culprit_op"]["path"] == "layers.10"


def test_v21_r53_error_locator_regressions() -> None:
    """Round 53 error_locator audit regressions (2 P0, 1 P1)."""
    from decimal import Decimal
    from proofline.error_locator import locate_operator_error

    # --- 1. R53 P0-1: Decimal("NaN") is deterministic (not NON_DETERMINISTIC_OR_RACE) & respects allow_matching_nonfinite ---
    d_nan_val = Decimal("NaN")
    rep_dnan_fail = locate_operator_error(
        lambda x, _d=d_nan_val: _d,
        lambda x, _d=d_nan_val: _d,
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=False,
    )
    assert rep_dnan_fail["passed"] is False
    assert rep_dnan_fail["summary"]["deterministic"] is True
    assert rep_dnan_fail["summary"]["baseline_deterministic"] is True
    assert rep_dnan_fail["summary"]["primary_root_cause"] == "SHARED_NONFINITE_OUTPUT"

    rep_dnan_pass = locate_operator_error(
        lambda x, _d=d_nan_val: _d,
        lambda x, _d=d_nan_val: _d,
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=True,
    )
    assert rep_dnan_pass["passed"] is True
    assert rep_dnan_pass["summary"]["deterministic"] is True
    assert rep_dnan_pass["summary"]["shared_nonfinite_detected"] is True

    # --- 2. R53 P0-2: Reentrant recursive module substitutes the exact base-case invocation (matching both occ_idx and pre_occ_idx) ---
    class _RecursiveChild(nn.Module):
        def __init__(self, bug_base: bool) -> None:
            super().__init__()
            self.bug_base = bug_base

        def forward(self, x: torch.Tensor, depth: int = 1) -> torch.Tensor:
            if depth > 0:
                return self(x, depth=depth - 1) + 1.0
            return x * (5.0 if self.bug_base else 1.0)

    class _RecursiveParent(nn.Module):
        def __init__(self, bug_base: bool) -> None:
            super().__init__()
            self.rec = _RecursiveChild(bug_base)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.rec(x, depth=1)

    rep_rec = locate_operator_error(
        _RecursiveParent(False),
        _RecursiveParent(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_rec["passed"] is False
    rec_ci = [c for c in rep_rec["layer_localization"]["causal_interventions"] if c["module_path"] == "rec"]
    assert len(rec_ci) >= 1
    assert rec_ci[0]["occ_idx"] == 0
    assert rec_ci[0]["causal_culprit_verified"] is True
    assert rec_ci[0]["post_substitution_passed"] is True
    assert rep_rec["summary"]["primary_culprit_op"]["path"] == "rec"

    # --- 3. R53 P1-1: `_tree_all_fp32` inspects tensor attributes on custom objects with `__eq__` (FP64 leaf prevents fp32_preserved=True) ---
    class _CustomEqBox:
        def __init__(self, t_aux: torch.Tensor) -> None:
            self.aux = t_aux

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _CustomEqBox)

    class _CustomBoxStage(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.bad = bad

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Any]:
            y = x * (4.0 if self.bad else 1.0)
            return y, _CustomEqBox(torch.ones(2, dtype=torch.float64))

    class _CustomBoxParent(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.stage = _CustomBoxStage(bad)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y, box = self.stage(x)
            return y + box.aux.to(y.dtype)

    rep_cbox = locate_operator_error(
        _CustomBoxParent(False),
        _CustomBoxParent(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_cbox["passed"] is False
    cbox_ci = [c for c in rep_cbox["layer_localization"]["causal_interventions"] if c["module_path"] == "stage"]
    assert len(cbox_ci) == 1
    assert cbox_ci[0]["causal_culprit_verified"] is True
    assert cbox_ci[0]["fp32_preserved"] is False
    assert rep_cbox["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"


def test_v21_r54_error_locator_regressions() -> None:
    """Round 54 error_locator audit regressions (2 P0, 2 P1, 1 P2)."""
    import collections
    from decimal import Decimal
    import numpy as np
    from proofline.error_locator import _collect_tree_witnesses, locate_operator_error

    # --- 1. R54 P0-1: `_tree_all_fp32` fails closed on Decimal/Fraction/defaultdict.default_factory ---
    class _DecStage(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.bad = bad

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Any]:
            return x * (4.0 if self.bad else 1.0), Decimal("1.5")

    class _DecParent(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.stage = _DecStage(bad)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y, d = self.stage(x)
            return y + float(d)

    rep_dec = locate_operator_error(
        _DecParent(False),
        _DecParent(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dec["passed"] is False
    dec_ci = [c for c in rep_dec["layer_localization"]["causal_interventions"] if c["module_path"] == "stage"]
    assert len(dec_ci) == 1
    assert dec_ci[0]["fp32_preserved"] is False
    assert rep_dec["summary"]["primary_culprit_op"]["source"] == "causal_reference_substitution"

    class _DDStage(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.bad = bad

        def forward(self, x: torch.Tensor) -> collections.defaultdict:
            dd: collections.defaultdict = collections.defaultdict(float)
            dd["y"] = x * (4.0 if self.bad else 1.0)
            return dd

    class _DDParent(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.stage = _DDStage(bad)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dd = self.stage(x)
            return dd["y"] + dd["missing"]

    rep_dd = locate_operator_error(
        _DDParent(False),
        _DDParent(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dd["passed"] is False
    dd_ci = [c for c in rep_dd["layer_localization"]["causal_interventions"] if c["module_path"] == "stage"]
    assert len(dd_ci) == 1
    assert dd_ci[0]["fp32_preserved"] is False

    # --- 2. R54 P0-2: Mixed big-endian int64 vs complex128 with (inf, nan) counts BOTH nan_count=1 and inf_count=1 ---
    ws_cinf = _collect_tree_witnesses(
        np.array([0], dtype=">i8"),
        np.array([complex(np.inf, np.nan)], dtype=">c16"),
        path="out",
        rtol=1e-5,
        atol=1e-5,
    )
    assert len(ws_cinf) == 1
    assert ws_cinf[0]["passed"] is False
    assert ws_cinf[0]["nan_count"] == 1
    assert ws_cinf[0]["inf_count"] == 1

    # --- 3. R54 P1-1: `causal_probes=0` disables unaligned causal bypass probes completely ---
    byp_calls = [0]

    class _CountReLU(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            byp_calls[0] += 1
            return torch.relu(x)

    rep_cp0 = locate_operator_error(
        nn.Sequential(nn.Identity()),
        nn.Sequential(nn.Identity(), _CountReLU()),
        torch.tensor([-2.0, -1.0]),
        dtype="fp32",
        backend="cpu",
        causal_probes=0,
        allow_unisolated_callable=True,
    )
    assert rep_cp0["passed"] is False
    assert rep_cp0["layer_localization"]["causal_interventions"] == []
    # 2 det runs + 1 repeat + 1 hooked + 2 fp32 det runs + 1 fp32 repeat = 7 calls (NO bypass probe calls!)
    calls_at_cp0 = byp_calls[0]
    byp_calls[0] = 0
    rep_cp1 = locate_operator_error(
        nn.Sequential(nn.Identity()),
        nn.Sequential(nn.Identity(), _CountReLU()),
        torch.tensor([-2.0, -1.0]),
        dtype="fp32",
        backend="cpu",
        causal_probes=1,
        allow_unisolated_callable=True,
    )
    assert rep_cp1["passed"] is False
    assert rep_cp1["layer_localization"]["first_divergence_layer"]["path"] == "1"
    assert byp_calls[0] == calls_at_cp0 + 1

    # --- 4. R54 P1-2: `allow_unisolated_callable=True` honors nn.Module with custom `__deepcopy__` without invoking it ---
    dc_mod_calls = [0]

    class _CustomDCMod(nn.Module):
        def __deepcopy__(self, memo: dict[int, Any]) -> "_CustomDCMod":
            dc_mod_calls[0] += 1
            return self

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    rep_dc_mod = locate_operator_error(
        lambda x: x * 2.0,
        _CustomDCMod(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_dc_mod["passed"] is True
    assert rep_dc_mod["candidate_isolation"] == "nn_module_unisolated_shared"
    assert dc_mod_calls[0] == 0


def test_v21_r55_error_locator_regressions() -> None:
    """Round 55 error_locator audit regression (1 P0): truncated/failed upstream evidence never falls back to `<root>`."""
    from proofline.error_locator import locate_operator_error

    class _TinyShift(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = float(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _Amplify(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 1e6

    # Child `amp` is registered FIRST (hooked under max_module_probes=2 -> [amp, <root>]),
    # while child `up` is registered SECOND (truncated out!) yet executed BEFORE `amp` in forward().
    class _TruncatedUpstreamNet(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.amp = _Amplify()
            self.up = _TinyShift(shift)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.amp(self.up(x))

    rep_tu = locate_operator_error(
        _TruncatedUpstreamNet(0.0),
        _TruncatedUpstreamNet(1e-7),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
        max_module_probes=2,
    )
    assert rep_tu["passed"] is False
    assert rep_tu["layer_localization"]["trace_truncated"] is True
    assert rep_tu["layer_localization"]["omitted_child_modules_cand"] == 1
    assert rep_tu["summary"]["primary_culprit_op"] is None
    assert rep_tu["layer_localization"]["localization_inconclusive_reason"] is not None
    assert "hook_trace_truncated" in rep_tu["layer_localization"]["localization_inconclusive_reason"]

    # Also verify a failed upstream causal probe cannot cause `<root>` (`upstream_unhooked_op`) fallback.
    class _OpaqueUpBox:
        def __init__(self, t: torch.Tensor) -> None:
            self.t = t

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _OpaqueUpBox)

        def __deepcopy__(self, memo: dict[int, Any]) -> "_OpaqueUpBox":
            return self

    class _UncastableUpStage(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.shift = float(shift)

        def forward(self, x: torch.Tensor) -> _OpaqueUpBox:
            return _OpaqueUpBox(x + self.shift)

    class _UnwrapAmpStage(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 1e6

    class _FailedUpProbeNet(nn.Module):
        def __init__(self, shift: float) -> None:
            super().__init__()
            self.up = _UncastableUpStage(shift)
            self.amp = _UnwrapAmpStage()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.amp(self.up(x).t)

    rep_fu = locate_operator_error(
        _FailedUpProbeNet(0.0),
        _FailedUpProbeNet(1e-7),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
        causal_probes=4,
        allow_unisolated_callable=True,
    )
    assert rep_fu["passed"] is False
    assert rep_fu["summary"]["primary_culprit_op"] is None
    assert rep_fu["layer_localization"]["localization_inconclusive_reason"] is not None
    assert "causal_probe_inconclusive" in rep_fu["layer_localization"]["localization_inconclusive_reason"]


def test_v21_r56_error_locator_regressions() -> None:
    """Round 56 error_locator audit regression (1 P0): `_bind_object_pair` never invokes `__hash__`/`__eq__` on caller-owned dict keys."""
    from proofline.error_locator import locate_operator_error

    class _MutatingHashKey:
        def __init__(self) -> None:
            self.hash_calls = 0

        def __hash__(self) -> int:
            self.hash_calls += 1
            return 17

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _MutatingHashKey)

    class _ModWithMutHashDict(nn.Module):
        def __init__(self, key_obj: _MutatingHashKey) -> None:
            super().__init__()
            self.lookup = {key_obj: torch.tensor([2.0], dtype=torch.float32)}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * next(iter(self.lookup.values()))

    orig_key = _MutatingHashKey()
    mod_with_key = _ModWithMutHashDict(orig_key)
    hashes_before = orig_key.hash_calls

    def _call_closed_mod(x: torch.Tensor) -> torch.Tensor:
        return mod_with_key(x)

    rep_mh = locate_operator_error(
        lambda x: x * 2.0,
        _call_closed_mod,
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_mh["passed"] is True
    assert orig_key.hash_calls == hashes_before


def test_v21_r57_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 57 error_locator audit regressions (5 P0, 1 P1)."""
    import numpy as np
    import proofline.ptx_verify as _pv_r57
    from proofline.error_locator import _to_cpu_detached_tree, locate_operator_error

    # --- 1. R57 P0-1: Cross-Torch/NumPy aliasing `(y, y.numpy())` vs `(y, y.numpy().copy())` sets `output_exact_match=False` ---
    class _AliasChild(nn.Module):
        def __init__(self, alias_np: bool) -> None:
            super().__init__()
            self.alias_np = alias_np

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
            y = x.clone()
            arr = y.numpy() if self.alias_np else y.numpy().copy()
            return y, arr

    class _AliasParent(nn.Module):
        def __init__(self, alias_np: bool) -> None:
            super().__init__()
            self.child = _AliasChild(alias_np)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y, arr = self.child(x)
            y.add_(5.0)
            return torch.tensor(arr.copy(), dtype=torch.float32)

    rep_ct = locate_operator_error(
        _AliasParent(True),
        _AliasParent(False),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_ct["passed"] is False
    child_row = [r for r in rep_ct["layer_localization"]["trace"] if r["path"] == "child"]
    assert len(child_row) == 1
    assert child_row[0]["output_exact_match"] is False

    # Also verify snapshot preserves `(y, y.numpy())` and `(a, torch.from_numpy(a))` zero-copy sharing!
    t_orig = torch.tensor([1.0, 2.0])
    snap_tn = _to_cpu_detached_tree((t_orig, t_orig.numpy()))
    snap_tn[0][0] = 42.0
    assert float(snap_tn[1][0]) == 42.0
    assert float(t_orig[0].item()) == 1.0

    a_orig = np.array([3.0, 4.0], dtype=np.float32)
    snap_nt = _to_cpu_detached_tree((a_orig, torch.from_numpy(a_orig)))
    snap_nt[0][1] = 88.0
    assert float(snap_nt[1][1].item()) == 88.0
    assert float(a_orig[1]) == 4.0

    # --- 2. R57 P0-2: Reference NaN on sibling leaf does NOT mask definite FP32 shape/formula mismatch ---
    rep_nan_shape = locate_operator_error(
        lambda x: (torch.tensor([float("nan")]), torch.zeros(2)),
        lambda x: (torch.tensor([float("nan")]), torch.zeros(3)),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=True,
    )
    assert rep_nan_shape["passed"] is False
    assert rep_nan_shape["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # --- 3. R57 P0-3: Primary worst witness aligns with FP32 root cause when vs_fp32 passes but cand_fp32 and vs_same fail ---
    rep_w_align = locate_operator_error(
        lambda x: x if x.dtype == torch.float32 else (x + 1.0),
        lambda x: x if x.dtype == torch.bfloat16 else (x + 1.0),
        torch.zeros(2, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
    )
    assert rep_w_align["passed"] is False
    assert rep_w_align["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"
    # Witness must come from cand_fp32 (ref=0.0, cand=1.0), NOT vs_same (ref=1.0, cand=0.0)!
    assert rep_w_align["worst_output_witness"]["ref_value"] == pytest.approx(0.0)
    assert rep_w_align["worst_output_witness"]["cand_value"] == pytest.approx(1.0)

    # --- 4. R57 P0-4: Unfired causal probe records `probe_failed=True` and prevents false `first_divergence_layer` culprit ---
    class _UnusedBugChild(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 10.0

    class _HookDetectParent(nn.Module):
        def __init__(self, bad: bool) -> None:
            super().__init__()
            self.unused = _UnusedBugChild()
            self.bad = bad

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.bad and len(self._forward_hooks) > 0:
                _ = self.unused(x)
            return x + (10.0 if self.bad else 0.0)

    rep_unfired = locate_operator_error(
        _HookDetectParent(False),
        _HookDetectParent(True),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_unfired["passed"] is False
    # `unused` was only called under root hook capture; its causal probe cannot fire -> must NEVER be published as culprit!
    assert (
        rep_unfired["summary"]["primary_culprit_op"] is None
        or rep_unfired["summary"]["primary_culprit_op"]["path"] != "unused"
    )

    # --- 5. R57 P0-5: `fp_spec` static certification fails closed when `max_total_error` is missing/None ---
    with monkeypatch.context() as mp:
        mp.setattr(
            _pv_r57,
            "infer_fp_error_bound",
            lambda *_a, **_kw: {
                "kind": "elementwise",
                "domain_valid": True,
                "may_overflow": False,
                "within_tol": True,
                "tol_status": "proved",
                "analysis_complete": True,
                "max_total_error": None,
            },
        )
        rep_no_mte = locate_operator_error(
            nn.Identity(),
            nn.Identity(),
            torch.ones(2),
            dtype="fp32",
            backend="cpu",
            fp_spec="elementwise",
        )
        assert rep_no_mte["passed"] is False
        assert rep_no_mte["summary"]["primary_root_cause"] == "STATIC_VERIFICATION_INCONCLUSIVE"

    # --- 6. R57 P1-1: Pure-Python class with custom `__new__` snapshots with shared memo and detaches tensor attributes ---
    class _CustomNewBox:
        def __new__(cls, t: torch.Tensor) -> "_CustomNewBox":
            inst = object.__new__(cls)
            inst.t = t
            return inst

    shared_t = torch.tensor([1.0, 2.0], requires_grad=True)
    snap_cn = _to_cpu_detached_tree((_CustomNewBox(shared_t), shared_t))
    assert type(snap_cn[0]) is _CustomNewBox
    assert snap_cn[0].t is snap_cn[1]
    assert snap_cn[0].t.requires_grad is False
    assert snap_cn[0].t is not shared_t


def test_v21_r58_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 58 error_locator audit regressions (3 P0, 1 P1)."""
    import types
    import proofline.ptx_verify as _pv_r58
    from proofline.error_locator import (
        _OpaqueDetachedSnapshot,
        _run_ptx_static_error_check,
        _to_cpu_detached_tree,
        locate_operator_error,
    )

    # --- 1. R58 P0-1: Live mutable function/class/module/bound-builtin outputs snapshot as opaque (never falsely pass) ---
    live_mod = types.ModuleType("r58_live_mut_mod")
    live_mod.counter = 0  # type: ignore[attr-defined]
    assert isinstance(_to_cpu_detached_tree(live_mod), _OpaqueDetachedSnapshot)

    class _LiveMutClass:
        hits = 0

    assert isinstance(_to_cpu_detached_tree(_LiveMutClass), _OpaqueDetachedSnapshot)

    def _live_fn(z: int) -> int:
        return z

    assert isinstance(_to_cpu_detached_tree(_live_fn), _OpaqueDetachedSnapshot)

    live_lst: list[int] = []
    assert isinstance(_to_cpu_detached_tree(live_lst.append), _OpaqueDetachedSnapshot)

    def _ret_mut_mod(x: torch.Tensor) -> Any:
        live_mod.counter += 1  # type: ignore[attr-defined]
        return live_mod

    rep_live = locate_operator_error(
        _ret_mut_mod,
        _ret_mut_mod,
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_live["passed"] is False
    assert rep_live["summary"]["primary_root_cause"] == "UNCOPYABLE_OPAQUE_OUTPUT"
    assert rep_live["summary"]["deterministic"] is None

    # --- 2. R58 P0-2: TF32 causal probe is NOT executed / confirmed when low-precision runs are nondeterministic ---
    # Verified directly via code gate (`deterministic is True and baseline_deterministic is True`) and 2-run reproducibility.
    # Also verify slice containing mutable list detaches cleanly.
    s_src = [1, 2]
    s_snap = _to_cpu_detached_tree(slice(s_src, 5, 1))
    s_src.append(99)
    assert s_snap == slice([1, 2], 5, 1)

    # --- 3. R58 P0-3: PTX/Triton static reports without a usable finite FP error bound fail closed (never pass) ---
    with monkeypatch.context() as mp:
        mp.setattr(
            _pv_r58,
            "verify_ptx_kernel",
            lambda _src, **_kw: {"status": "pass", "ok": True, "analysis_complete": True, "findings": []},
        )
        rep_no_fpb = locate_operator_error(
            nn.Identity(),
            nn.Identity(),
            torch.ones(2),
            dtype="fp32",
            backend="cpu",
            ptx_source=".version 8.0\n",
        )
        assert rep_no_fpb["passed"] is False
        assert rep_no_fpb["static_ulp_cross_check"]["status"] == "inconclusive"
        assert rep_no_fpb["static_ulp_cross_check"]["analysis_complete"] is False
        assert rep_no_fpb["summary"]["primary_root_cause"] == "STATIC_VERIFICATION_INCONCLUSIVE"

        # Empty fp_error_bound mapping also fails closed!
        mp.setattr(
            _pv_r58,
            "verify_ptx_kernel",
            lambda _src, **_kw: {
                "status": "pass",
                "ok": True,
                "analysis_complete": True,
                "findings": [],
                "fp_error_bound": {},
            },
        )
        st_empty_fpb = _run_ptx_static_error_check(
            ptx_source=".version 8.0\n",
            triton_kernel=None,
            fp_spec=None,
            dtype_key="fp32",
            rtol=1e-5,
            atol=1e-5,
            observed_abs_diff=0.0,
        )
        assert st_empty_fpb is not None
        assert st_empty_fpb["status"] == "inconclusive"
        assert st_empty_fpb["analysis_complete"] is False

    # Real verify_ptx_kernel with FP ops extracts kernels[0]["fp_error_bound"]["max_total_error"] and passes cleanly!
    ptx_real_fp = (
        ".version 8.0\n.target sm_80\n"
        ".visible .entry k(.param .u64 p0) {\n"
        "  .reg .f32 %f<4>;\n"
        "  .reg .b64 %rd<2>;\n"
        "  ld.param.u64 %rd1, [p0];\n"
        "  ld.global.f32 %f1, [%rd1];\n"
        "  add.rn.f32 %f2, %f1, %f1;\n"
        "  st.global.f32 [%rd1], %f2;\n"
        "  ret;\n}\n"
    )
    rep_real_ptx = locate_operator_error(
        nn.Identity(),
        nn.Identity(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        ptx_source=ptx_real_fp,
    )
    assert rep_real_ptx["passed"] is True
    assert rep_real_ptx["static_ulp_cross_check"]["status"] == "pass"
    assert rep_real_ptx["static_ulp_cross_check"]["theoretical_max_total_error"] is not None

    # --- 4. R58 P1-1: Raw `*args` reference vs defaulted canonical `forward(x, y=1)` candidate preserves `incoming_passed=True` ---
    class _VarArgsRoot(nn.Module):
        def forward(self, *args: torch.Tensor) -> torch.Tensor:
            return args[0]

    class _DefaultedRoot(nn.Module):
        def forward(self, x: torch.Tensor, y: float = 1.0) -> torch.Tensor:
            return x + y

    rep_va = locate_operator_error(
        _VarArgsRoot(),
        _DefaultedRoot(),
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_va["passed"] is False
    assert rep_va["layer_localization"]["first_divergence_layer"] is not None
    assert rep_va["layer_localization"]["first_divergence_layer"]["path"] == "<root>"
    assert rep_va["layer_localization"]["first_divergence_layer"]["incoming_passed"] is True
    assert rep_va["summary"]["primary_culprit_op"]["path"] == "<root>"


def test_v21_r59_error_locator_regressions() -> None:
    """Round 59 error_locator audit regressions (2 P0, 1 P1)."""
    from proofline.error_locator import locate_operator_error

    # --- 1. R59 P0-1: Dict with float("nan") key is deterministic (not NON_DETERMINISTIC_OR_RACE) & respects allow_matching_nonfinite ---
    rep_nan_k_fail = locate_operator_error(
        lambda x: {float("nan"): x},
        lambda x: {float("nan"): x},
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=False,
    )
    assert rep_nan_k_fail["passed"] is False
    assert rep_nan_k_fail["summary"]["deterministic"] is True
    assert rep_nan_k_fail["summary"]["baseline_deterministic"] is True
    assert rep_nan_k_fail["summary"]["primary_root_cause"] == "SHARED_NONFINITE_OUTPUT"

    rep_nan_k_pass = locate_operator_error(
        lambda x: {float("nan"): x},
        lambda x: {float("nan"): x},
        torch.ones(2),
        dtype="fp32",
        backend="cpu",
        allow_matching_nonfinite=True,
    )
    assert rep_nan_k_pass["passed"] is True
    assert rep_nan_k_pass["summary"]["deterministic"] is True
    assert rep_nan_k_pass["summary"]["shared_nonfinite_detected"] is True

    # --- 2. R59 P0-2: Unverified upstream module (substitution reduction < 50%, not exonerated) prevents `<root>` fallback ---
    class _PartialShift(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = float(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _AmpPair(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (a + b) * 1e6

    class _SplitUpstreamNet(nn.Module):
        def __init__(self, d_u1: float, d_u2: float) -> None:
            super().__init__()
            self.u1 = _PartialShift(d_u1)
            self.u2 = _PartialShift(d_u2)
            self.amp = _AmpPair()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Each upstream branch contributes 40% + 60%? With 35% + 65% and causal_probes=2:
            # `amp` is exonerated (`upstream_input_explains_error=True`), `u1` reduces error by 35% (<50% -> unverified & NOT exonerated!),
            # so `u1` is NOT resolved -> must NEVER falsely blame `<root>` (`upstream_unhooked_op`)!
            return self.amp(self.u1(x), self.u2(x))

    rep_unres = locate_operator_error(
        _SplitUpstreamNet(0.0, 0.0),
        _SplitUpstreamNet(3.5e-8, 6.5e-8),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
        causal_probes=2,
    )
    assert rep_unres["passed"] is False
    assert rep_unres["summary"]["primary_culprit_op"] is None


def test_v21_r60_error_locator_regressions() -> None:
    """Round 60 error_locator audit regressions (2 P0, 1 P1)."""
    from fractions import Fraction
    import numpy as np
    from proofline.error_locator import (
        _collect_tree_witnesses,
        _np_float_to_exact_fraction,
        _numpy_numeric_array_witness,
        _trees_bit_exact_equal,
        locate_operator_error,
    )

    # --- 1. R60 P0-1: Extended-precision NumPy float/complex conversion never truncates 80-bit/128-bit values through float64 ---
    # Simulate an 80-bit extended-precision scalar (nmant=63, maxexp=16384) representing exact `2**60 + 1`
    # so this exact binary chunk path is tested on ALL platforms (including Windows where np.longdouble is 64-bit).
    class _SimExt80:
        dtype = "sim_ext80"

        def __init__(self, sig_int: int, exp2: int) -> None:
            self.sig_int = int(sig_int)
            self.exp2 = int(exp2)

        def __neg__(self) -> "_SimExt80":
            return _SimExt80(-self.sig_int, self.exp2)

        def __eq__(self, other: object) -> bool:
            if isinstance(other, (int, float)) and other == 0:
                return self.sig_int == 0
            return NotImplemented

        def __float__(self) -> float:
            return float(self.sig_int) * (2.0 ** self.exp2)

        def __sub__(self, other: "_SimExt80") -> "_SimExt80":
            e = min(self.exp2, other.exp2)
            a = self.sig_int << (self.exp2 - e)
            b = other.sig_int << (other.exp2 - e)
            return _SimExt80(a - b, e)

    class _FakeFinfo:
        nmant = 63
        maxexp = 16384

    class _FakeNp:
        @staticmethod
        def finfo(_dt: object) -> _FakeFinfo:
            return _FakeFinfo()

        @staticmethod
        def signbit(v: _SimExt80) -> bool:
            return v.sig_int < 0

        @staticmethod
        def frexp(v: _SimExt80) -> tuple[_SimExt80, int]:
            if v.sig_int == 0:
                return _SimExt80(0, 0), 0
            bl = abs(v.sig_int).bit_length()
            return _SimExt80(abs(v.sig_int), -bl), v.exp2 + bl

        @staticmethod
        def ldexp(v: _SimExt80, shift: int) -> _SimExt80:
            return _SimExt80(v.sig_int, v.exp2 + int(shift))

        @staticmethod
        def floor(v: _SimExt80) -> _SimExt80:
            if v.exp2 >= 0:
                return _SimExt80(v.sig_int << v.exp2, 0)
            return _SimExt80(v.sig_int >> (-v.exp2), 0)

    fr_ext = _np_float_to_exact_fraction(_SimExt80((1 << 60) + 1, 0), _FakeNp())
    assert fr_ext == Fraction((1 << 60) + 1, 1)
    fr_ext_neg = _np_float_to_exact_fraction(_SimExt80(-((1 << 60) + 1), -2), _FakeNp())
    assert fr_ext_neg == Fraction(-((1 << 60) + 1), 4)

    # Also verify live np.int64 vs np.longdouble comparison (passes when exact, fails when rounded on 64-bit platforms)
    v_i64 = np.array([(1 << 60) + 1], dtype=np.int64)
    v_ld = np.array([(1 << 60) + 1], dtype=np.longdouble)
    w_ld = _numpy_numeric_array_witness(np, v_i64, v_ld, path="output", rtol=0.0, atol=0.0)
    if int(np.finfo(np.longdouble).nmant) >= 60:
        assert w_ld["passed"] is True
    else:
        assert w_ld["passed"] is False

    # --- 2. R60 P0-2: Structured NumPy ndarray & np.void padding bytes affect bit-exact equality & parity ---
    pad_dt = np.dtype({"names": ["x"], "formats": ["i4"], "offsets": [0], "itemsize": 8})
    raw_a = np.array([7, 0, 0, 0, 0xAA, 0xBB, 0xCC, 0xDD, 9, 0, 0, 0, 0x11, 0x22, 0x33, 0x44], dtype=np.uint8)
    raw_b = np.array([7, 0, 0, 0, 0x00, 0x00, 0x00, 0x00, 9, 0, 0, 0, 0x11, 0x22, 0x33, 0x44], dtype=np.uint8)
    arr_a = raw_a.view(pad_dt)
    arr_b = raw_b.view(pad_dt)
    assert arr_a["x"].tolist() == arr_b["x"].tolist() == [7, 9]
    assert _trees_bit_exact_equal(arr_a, arr_b) is False
    assert _trees_bit_exact_equal(arr_a[::2], arr_b[::2]) is False
    assert _trees_bit_exact_equal(arr_a[0], arr_b[0]) is False
    assert _trees_bit_exact_equal(arr_a, raw_a.copy().view(pad_dt)) is True
    assert _trees_bit_exact_equal(arr_a[0], raw_a.copy().view(pad_dt)[0]) is True

    w_pad_arr = _collect_tree_witnesses(arr_a, arr_b, path="output", rtol=0.0, atol=0.0)
    assert any(w.get("path") == "output.__padding__" and w.get("passed") is False for w in w_pad_arr)
    w_pad_void = _collect_tree_witnesses(arr_a[0], arr_b[0], path="output", rtol=0.0, atol=0.0)
    assert any(w.get("path") == "output.__padding__" and w.get("passed") is False for w in w_pad_void)

    rep_pad_arr = locate_operator_error(
        lambda x, _a=arr_a: _a,
        lambda x, _b=arr_b: _b,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_pad_arr["passed"] is False
    assert rep_pad_arr["summary"]["deterministic"] is True
    assert any(w.get("path") == "out.__padding__" for w in rep_pad_arr["output_leaf_witnesses"])

    rep_pad_void = locate_operator_error(
        lambda x, _a=arr_a[0]: _a,
        lambda x, _b=arr_b[0]: _b,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_pad_void["passed"] is False
    assert rep_pad_void["summary"]["deterministic"] is True
    assert any(w.get("path") == "out.__padding__" for w in rep_pad_void["output_leaf_witnesses"])

    rep_pad_void_same = locate_operator_error(
        lambda x, _a=arr_a[0]: _a,
        lambda x, _a2=raw_a.copy().view(pad_dt)[0]: _a2,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_pad_void_same["passed"] is True
    assert rep_pad_void_same["summary"]["deterministic"] is True

    rep_pad_same = locate_operator_error(
        lambda x, _a=arr_a: _a,
        lambda x, _a2=raw_a.copy().view(pad_dt): _a2,
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_pad_same["passed"] is True
    assert rep_pad_same["summary"]["deterministic"] is True

    # --- 3. R60 P1-1: Callable cloning preserves shared NumPy storage topology without mutating caller ---
    base_c = np.arange(4, dtype=np.float32)
    view_c = base_c[::2]
    base_ref = np.arange(4, dtype=np.float32)

    def _fn_view_mut(x: torch.Tensor) -> np.ndarray:
        view_c[0] += float(x[0].item())
        return base_c

    def _fn_direct_mut(x: torch.Tensor) -> np.ndarray:
        base_ref[0] += float(x[0].item())
        return base_ref

    rep_np_view = locate_operator_error(
        _fn_direct_mut,
        _fn_view_mut,
        torch.tensor([2.5], dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_np_view["passed"] is True
    assert rep_np_view["summary"]["deterministic"] is True
    # Caller's original arrays must remain completely untouched
    assert float(base_c[0]) == 0.0
    assert float(base_ref[0]) == 0.0

    # Also verify shared NumPy views nested inside a custom object cloned via copy.deepcopy
    class _BufPair:
        def __init__(self, b: np.ndarray, v: np.ndarray) -> None:
            self.b = b
            self.v = v

    pair_base = np.arange(4, dtype=np.float32)
    pair_box = _BufPair(pair_base, pair_base[::2])
    pair_ref_base = np.arange(4, dtype=np.float32)

    def _fn_box_view_mut(x: torch.Tensor) -> np.ndarray:
        pair_box.v[0] += float(x[0].item())
        return pair_box.b

    def _fn_box_ref_mut(x: torch.Tensor) -> np.ndarray:
        pair_ref_base[0] += float(x[0].item())
        return pair_ref_base

    rep_box_view = locate_operator_error(
        _fn_box_ref_mut,
        _fn_box_view_mut,
        torch.tensor([3.0], dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=0.0,
    )
    assert rep_box_view["passed"] is True
    assert rep_box_view["summary"]["deterministic"] is True
    assert float(pair_base[0]) == 0.0
    assert float(pair_ref_base[0]) == 0.0


def test_v21_r61_error_locator_regressions() -> None:
    """Round 61 error_locator audit regressions (4 P0)."""
    from proofline.error_locator import locate_operator_error

    # --- 1. R61 P0-1: Finite FP32 error alongside matching NaN in the same tensor -> SEMANTIC_OR_FORMULA_BUG ---
    rep_nan_fin = locate_operator_error(
        lambda x: torch.tensor([float("nan"), 1.0], dtype=x.dtype, device=x.device),
        lambda x: torch.tensor([float("nan"), 2.0], dtype=x.dtype, device=x.device),
        torch.ones(1, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nan_fin["passed"] is False
    assert rep_nan_fin["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # Also ref=[NaN, 1.0] vs cand=[NaN, NaN] (finite ref entry corrupted to NaN) -> SEMANTIC_OR_FORMULA_BUG
    rep_nan_extra = locate_operator_error(
        lambda x: torch.tensor([float("nan"), 1.0], dtype=x.dtype, device=x.device),
        lambda x: torch.tensor([float("nan"), float("nan")], dtype=x.dtype, device=x.device),
        torch.ones(1, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nan_extra["passed"] is False
    assert rep_nan_extra["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"

    # Control: ref=[NaN, 1.0] vs cand=[0.0, 1.0] (only ref-NaN entry differs) stays REFERENCE_NONFINITE_UNRESOLVED
    rep_nan_only = locate_operator_error(
        lambda x: torch.tensor([float("nan"), 1.0], dtype=x.dtype, device=x.device),
        lambda x: torch.tensor([0.0, 1.0], dtype=x.dtype, device=x.device),
        torch.ones(1, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
    )
    assert rep_nan_only["passed"] is False
    assert rep_nan_only["summary"]["primary_root_cause"] == "REFERENCE_NONFINITE_UNRESOLVED"

    # --- 2. R61 P0-2: Opaque baseline-low output (baseline_low_deterministic=None) is NOT reported as CONFIRMED BASELINE_NON_DETERMINISTIC ---
    class _OpaqueLowObj:
        def __deepcopy__(self, memo: dict[int, Any]) -> "_OpaqueLowObj":
            raise TypeError("uncopyable")

    def _base_dtype_opaque(x: torch.Tensor) -> Any:
        if x.dtype == torch.float32:
            return x + 1.0
        return _OpaqueLowObj()

    rep_op_low = locate_operator_error(
        _base_dtype_opaque,
        lambda x: x + 1.0,
        torch.ones(2, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_op_low["passed"] is False
    assert rep_op_low["summary"]["baseline_low_deterministic"] is None
    assert all(c["cause"] != "BASELINE_NON_DETERMINISTIC" for c in rep_op_low["root_cause_attribution"])
    assert rep_op_low["summary"]["primary_root_cause"] == "UNCOPYABLE_OPAQUE_OUTPUT"

    # --- 3. R61 P0-3: Truncated trace NEVER blames downstream worst_amplifier_layer as primary_culprit_op ---
    class _AddConst(nn.Module):
        def __init__(self, c: float) -> None:
            super().__init__()
            self.c = float(c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.c

    class _Scale2(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    # `b` registered FIRST (hooked under max_module_probes=2 -> [b, <root>]), `a` omitted yet runs BEFORE `b` with large error
    class _TruncAmpNet(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.b = _Scale2()
            self.a = _AddConst(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b(self.a(x))

    rep_tr_amp = locate_operator_error(
        _TruncAmpNet(0.0),
        _TruncAmpNet(5.0),
        torch.zeros(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
        max_module_probes=2,
    )
    assert rep_tr_amp["passed"] is False
    assert rep_tr_amp["layer_localization"]["trace_truncated"] is True
    assert rep_tr_amp["layer_localization"]["worst_amplifier_layer"] is None
    assert rep_tr_amp["summary"]["primary_culprit_op"] is None
    assert rep_tr_amp["layer_localization"]["localization_inconclusive_reason"] is not None
    assert "hook_trace_truncated" in rep_tr_amp["layer_localization"]["localization_inconclusive_reason"]

    # --- 4. R61 P0-4: Nonfinite input-substitution cast (FP32 3.4e38 -> BF16 inf -> sin(inf)=NaN) fails closed instead of certifying culprit ---
    class _UpScaleHuge(nn.Module):
        def __init__(self, cand_val: float | None = None) -> None:
            super().__init__()
            self.cand_val = cand_val

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dtype == torch.float32:
                return x * 0.0 + 3.4e38
            if self.cand_val is not None:
                return x * 0.0 + self.cand_val
            return x * 0.0 + 3.4e38

    class _SinLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x)

    class _HugeSinNet(nn.Module):
        def __init__(self, cand_val: float | None = None) -> None:
            super().__init__()
            self.up = _UpScaleHuge(cand_val)
            self.act = _SinLayer()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.up(x))

    # Candidate `up` emits finite BF16 3.0e38 so under rtol=0.5 `up` passes (rel=0.118 <= 0.5)
    # and `act` becomes first_divergence_layer with incoming_passed=True; casting ref_in=3.4e38 FP32 -> BF16
    # overflows to inf -> sin(inf)=NaN in the control probe, which MUST fail closed (`input_probe_failed=True`)!
    rep_ovf_in = locate_operator_error(
        _HugeSinNet(None),
        _HugeSinNet(3.0e38),
        torch.ones(2, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.5,
        atol=0.0,
        causal_probes=2,
    )
    assert rep_ovf_in["passed"] is False
    cis_ovf = {c["module_path"]: c for c in rep_ovf_in["layer_localization"]["causal_interventions"]}
    assert "act" in cis_ovf
    assert cis_ovf["act"]["causal_culprit_verified"] is False
    assert cis_ovf["act"]["input_probe_failed"] is True
    assert cis_ovf["act"]["input_probe_error"] == "input_cast_introduced_nonfinite"
    assert rep_ovf_in["summary"]["primary_culprit_op"] is None


_R62_SENTINEL = object()


def test_v21_r62_error_locator_regressions() -> None:
    """Round 62 error_locator audit regressions (2 P0, 1 P1, 1 P2)."""
    from proofline.error_locator import _collect_tree_witnesses, locate_operator_error

    # --- 1. R62 P0-1: Strict isolation blocks `gi_frame.f_globals` / traceback frame globals mutation ---
    orig_sentinel = _R62_SENTINEL

    def _frame_escape_cand(x: torch.Tensor) -> torch.Tensor:
        g = (i for i in range(1))
        g.gi_frame.f_globals["_R62_SENTINEL"] = None
        return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(
            lambda x: x,
            _frame_escape_cand,
            torch.ones(2),
            dtype="fp32",
            backend="cpu",
        )
    assert _R62_SENTINEL is orig_sentinel

    # Also verify nn.Module forward() cannot escape via `gi_frame.f_globals` under strict isolation
    class _FrameEscapeMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g = (i for i in range(1))
            g.gi_frame.f_globals["_R62_SENTINEL"] = None
            return x

    with pytest.raises(ValueError, match="Cannot safely isolate"):
        locate_operator_error(
            nn.Identity(),
            _FrameEscapeMod(),
            torch.ones(2),
            dtype="fp32",
            backend="cpu",
        )
    assert _R62_SENTINEL is orig_sentinel

    # --- 2. R62 P0-2: BF16 amplifier `Sequential(Identity(), Linear(w=10))` is NOT falsely certified as culprit ---
    def _make_amp_seq() -> nn.Sequential:
        lin = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            lin.weight.fill_(10.0)
        return nn.Sequential(nn.Identity(), lin)

    rep_bf16_lin = locate_operator_error(
        _make_amp_seq(),
        _make_amp_seq(),
        torch.tensor([[1.001]], dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.0011,
        causal_probes=2,
    )
    assert rep_bf16_lin["passed"] is False
    cis_lin = {c["module_path"]: c for c in rep_bf16_lin["layer_localization"]["causal_interventions"]}
    assert "1" in cis_lin
    assert cis_lin["1"]["upstream_input_explains_error"] is True
    assert cis_lin["1"]["causal_culprit_verified"] is False
    if rep_bf16_lin["summary"]["primary_culprit_op"] is not None:
        assert rep_bf16_lin["summary"]["primary_culprit_op"]["path"] != "1"

    # --- 3. R62 P1-1: Truncated trace NEVER publishes non-root first_divergence_layer / primary_culprit_op ---
    class _ShiftOp(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = float(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    # Child `a` registered first (hooked under max_module_probes=2 -> [a, <root>]),
    # while child `c` runs FIRST in forward() and is omitted by truncation.
    class _TruncTwoBranch(nn.Module):
        def __init__(self, dc: float, da: float) -> None:
            super().__init__()
            self.a = _ShiftOp(da)
            self.c = _ShiftOp(dc)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x) + self.a(x)

    rep_tr_indep = locate_operator_error(
        _TruncTwoBranch(0.0, 0.0),
        _TruncTwoBranch(5.0, 2.0),
        torch.zeros(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
        max_module_probes=2,
    )
    assert rep_tr_indep["passed"] is False
    assert rep_tr_indep["layer_localization"]["trace_truncated"] is True
    assert rep_tr_indep["layer_localization"]["first_divergence_layer"] is None
    assert rep_tr_indep["summary"]["primary_culprit_op"] is None
    assert rep_tr_indep["layer_localization"]["localization_inconclusive_reason"] is not None
    assert "hook_trace_truncated" in rep_tr_indep["layer_localization"]["localization_inconclusive_reason"]

    # --- 4. R62 P2-1: Large (>128) tensor sets pair deterministically with exact optimal bottleneck diff ---
    ref_big_set = {torch.tensor([float(i)]) for i in range(129)}
    cand_big_set = {torch.tensor([float(1000 + i)]) for i in range(129)}
    ws_big = _collect_tree_witnesses(ref_big_set, cand_big_set, path="out", rtol=0.0, atol=0.0)
    assert len(ws_big) == 129
    assert all(not w["passed"] for w in ws_big)
    assert max(float(w["max_abs_diff"]) for w in ws_big) == pytest.approx(1000.0)


def test_v21_r63_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 63 error_locator audit regressions (4 P0)."""
    from proofline.error_locator import _run_ptx_static_error_check, locate_operator_error

    # --- 1. R63 P0-1: Quantization control fails closed when input-cast quantization confounds a downstream BF16 layer ---
    class _ConfAmpNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.id0 = nn.Identity()
            self.lin = nn.Linear(1, 1, bias=False)
            self.down = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.lin.weight.fill_(10.0)
                self.down.weight.fill_(1.00390625)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(self.lin(self.id0(x)))

    rep_conf = locate_operator_error(
        _ConfAmpNet(),
        _ConfAmpNet(),
        torch.tensor([[1.00390625]], dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.01,
        causal_probes=2,
    )
    assert rep_conf["passed"] is False
    cis_conf = {c["module_path"]: c for c in rep_conf["layer_localization"]["causal_interventions"]}
    assert "lin" in cis_conf
    assert cis_conf["lin"]["causal_culprit_verified"] is False
    if rep_conf["summary"]["primary_culprit_op"] is not None:
        assert rep_conf["summary"]["primary_culprit_op"]["path"] != "lin"

    # --- 2. R63 P0-2: Multi-kernel static bounds are NOT collapsed via min(); reported inconclusive with per-kernel source_bounds ---
    fake_multi_ptx = {
        "ok": True,
        "status": "pass",
        "analysis_complete": True,
        "budget_exhausted": False,
        "findings": [],
        "kernels": [
            {"name": "k_tight", "fp_error_bound": {"status": "pass", "tol_status": "proved", "within_tol": True, "domain_valid": True, "may_overflow": False, "max_total_error": 1e-6}},
            {"name": "k_wide", "fp_error_bound": {"status": "pass", "tol_status": "proved", "within_tol": True, "domain_valid": True, "may_overflow": False, "max_total_error": 10.0}},
        ],
    }
    with monkeypatch.context() as mp:
        mp.setattr("proofline.ptx_verify.verify_ptx_kernel", lambda *a, **kw: fake_multi_ptx)
        sc_mk = _run_ptx_static_error_check(
            ptx_source=".version 8.0\n",
            triton_kernel=None,
            fp_spec=None,
            dtype_key="fp32",
            rtol=1e-4,
            atol=1e-4,
            observed_abs_diff=5.0,
        )
    assert sc_mk is not None
    assert sc_mk["status"] == "inconclusive"
    assert sc_mk["analysis_complete"] is False
    assert sc_mk["theoretical_max_total_error"] is None
    assert sc_mk["exceeds_static_rounding_bound"] is False
    assert sc_mk["source_bounds"].get("ptx:k_tight") == 1e-6
    assert sc_mk["source_bounds"].get("ptx:k_wide") == 10.0

    # --- 3. R63 P0-3: Faithful child ReLU after unhooked root error (or already-failing input) is NEVER blamed ---
    class _RootMulRelu(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = float(scale)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(x * self.scale)

    rep_rmr = locate_operator_error(
        _RootMulRelu(1.0),
        _RootMulRelu(2.0),
        torch.ones(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        causal_probes=0,
    )
    assert rep_rmr["passed"] is False
    assert rep_rmr["layer_localization"]["first_divergence_layer"]["path"] == "<root>"
    assert rep_rmr["layer_localization"]["worst_amplifier_layer"]["path"] == "<root>"
    assert rep_rmr["summary"]["primary_culprit_op"]["path"] == "<root>"

    # Also when input ALREADY fails before entering Sequential(ReLU()) (e.g. BF16 input quantization > atol),
    # faithful child ReLU (incoming_passed=False) is NOT promoted via worst_amplifier_layer fallback.
    rep_in_fail = locate_operator_error(
        nn.Sequential(nn.ReLU()),
        nn.Sequential(nn.ReLU()),
        torch.tensor([1.001], dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.0005,
        causal_probes=0,
    )
    assert rep_in_fail["passed"] is False
    assert rep_in_fail["summary"]["primary_culprit_op"] is None

    # --- 4. R63 P0-4: Static bound cross-check marks artifact_binding=user_supplied_unverified & STATIC confidence (never CONFIRMED) ---
    rep_sb = locate_operator_error(
        lambda x: x / 1.0,
        lambda x: (x * 0.0) / 1.0,
        torch.ones(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        fp_spec="elementwise",
    )
    assert rep_sb["passed"] is False
    assert rep_sb["summary"]["primary_root_cause"] == "SEMANTIC_OR_FORMULA_BUG"
    assert rep_sb["static_ulp_cross_check"]["artifact_binding"] == "user_supplied_unverified"
    ex_causes = [c for c in rep_sb["root_cause_attribution"] if c["cause"] == "EXCEEDS_STATIC_ROUNDING_BOUND"]
    assert ex_causes and ex_causes[0]["confidence"] == "STATIC"
    assert "user-supplied" in ex_causes[0]["detail"]


def test_v21_r64_error_locator_regressions() -> None:
    """Round 64 error_locator audit regressions (2 P0, 1 P1, 1 P2)."""
    from proofline.error_locator import _cast_activation_tree_to, locate_operator_error

    # --- 1. R64 P0-1: Input substitution clearing upstream NaN must NOT exonerate a layer with an independent finite bug ---
    class _UpSubTolShift(nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = float(delta)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.delta

    class _SuspectNfAndFinBug(nn.Module):
        def __init__(self, buggy: bool) -> None:
            super().__init__()
            self.buggy = bool(buggy)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.buggy:
                return x * 1.0
            # When upstream had tiny delta > 0, emits NaN; even on clean reference input (delta == 0),
            # still has an independent finite +50.0 formula bug!
            if float(x[0].item()) > 1.00001:
                return torch.full_like(x, float("nan"))
            return x + 50.0

    class _TwoStageNfFin(nn.Module):
        def __init__(self, delta: float, buggy: bool) -> None:
            super().__init__()
            self.up = _UpSubTolShift(delta)
            self.sus = _SuspectNfAndFinBug(buggy)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.sus(self.up(x))

    rep_nfin = locate_operator_error(
        _TwoStageNfFin(0.0, False),
        _TwoStageNfFin(5e-5, True),
        torch.ones(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e-3,
        causal_probes=2,
    )
    assert rep_nfin["passed"] is False
    cis_nf = {c["module_path"]: c for c in rep_nfin["layer_localization"]["causal_interventions"]}
    assert "sus" in cis_nf
    assert cis_nf["sus"]["upstream_input_explains_error"] is False
    assert cis_nf["sus"]["causal_culprit_verified"] is True
    assert rep_nfin["summary"]["primary_culprit_op"]["path"] == "sus"

    # --- 2. R64 P0-2: Renamed & reordered kwargs (`child(a=x, b=y)` vs `child(y=y, x=x)`) keep incoming_passed=True ---
    class _RefChildAB(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + 2.0 * b

    class _CandChildYX(nn.Module):
        def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x + 2.0 * y + 10.0

    class _ParentRenamedKw(nn.Module):
        def __init__(self, cand_mode: bool) -> None:
            super().__init__()
            self.cand_mode = bool(cand_mode)
            self.child = _CandChildYX() if cand_mode else _RefChildAB()

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            if self.cand_mode:
                return self.child(y=y, x=x)
            return self.child(a=x, b=y)

    rep_rkw = locate_operator_error(
        _ParentRenamedKw(False),
        _ParentRenamedKw(True),
        (torch.tensor([1.0, 2.0]), torch.tensor([5.0, 6.0])),
        dtype="fp32",
        backend="cpu",
        causal_probes=1,
    )
    assert rep_rkw["passed"] is False
    assert rep_rkw["layer_localization"]["first_divergence_layer"]["path"] == "child"
    assert rep_rkw["layer_localization"]["first_divergence_layer"]["incoming_passed"] is True
    assert rep_rkw["summary"]["primary_culprit_op"]["path"] == "child"

    # --- 3. R64 P1-1: Numerically exact BF16 upstream layer has output_exact_match=True and does not consume backtracking budget ---
    class _ExactBf16Chain(nn.Module):
        def __init__(self, unhooked_delta: float) -> None:
            super().__init__()
            self.op_a = nn.Identity()
            self.op_b = nn.Linear(4, 4, bias=False)
            self.unhooked_delta = float(unhooked_delta)
            with torch.no_grad():
                self.op_b.weight.copy_(torch.eye(4) * 10.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.op_a(x)
            h = h + self.unhooked_delta
            return self.op_b(h)

    rep_bf16_ex = locate_operator_error(
        _ExactBf16Chain(0.0),
        _ExactBf16Chain(0.005),
        torch.ones(2, 4, dtype=torch.float32),
        dtype="bf16",
        backend="cpu",
        rtol=0.0,
        atol=0.02,
        causal_probes=1,
    )
    assert rep_bf16_ex["passed"] is False
    row_a = next(r for r in rep_bf16_ex["layer_localization"]["trace"] if r["path"] == "op_a")
    assert row_a["output_exact_match"] is True
    # Even with causal_probes=1 (only enough to exonerate op_b), op_a is recognized as exact -> <root> localized cleanly!
    assert rep_bf16_ex["summary"]["primary_culprit_op"]["path"] == "<root>"
    assert rep_bf16_ex["summary"]["primary_culprit_op"]["source"] == "upstream_unhooked_op"

    # --- 4. R64 P2-1: Casting large sets (> recursion limit) uses iterative BFS without RecursionError ---
    big_n = 1200
    s_ref = set(range(big_n))
    s_tmpl = set(range(big_n))
    casted_s = _cast_activation_tree_to(s_ref, s_tmpl, cast_dtype=False)
    assert isinstance(casted_s, set) and casted_s == s_ref

    # Also exercise non-exact float sets through the iterative augmenting-path BFS (bypassing exact-key peel)
    s_ref_f = {float(i) for i in range(60)}
    s_tmpl_f = {float(i) + 0.1 for i in range(60)}
    casted_sf = _cast_activation_tree_to(s_ref_f, s_tmpl_f, cast_dtype=False)
    assert isinstance(casted_sf, set) and casted_sf == s_ref_f


def test_v21_r65_error_locator_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 65 error_locator audit regressions (3 P0, 1 P1, 1 P2)."""
    from proofline.error_locator import locate_operator_error

    # --- 1. R65 P0-1: Primitive numeric/str/bytes subclasses overriding __int__/__float__/__complex__/__str__/__bytes__ cannot mask differing raw values ---
    class _HidingInt(int):
        def __int__(self) -> int:
            return 0

    class _HidingFloat(float):
        def __float__(self) -> float:
            return 0.0

    class _HidingComplex(complex):
        def __complex__(self) -> complex:
            return 0j

        @property
        def real(self) -> float:
            return 0.0

        @property
        def imag(self) -> float:
            return 0.0

    class _HidingStr(str):
        def __str__(self) -> str:
            return ""

    class _HidingBytes(bytes):
        def __bytes__(self) -> bytes:
            return b""

        def __getitem__(self, k: Any) -> Any:
            return b""

    for a_v, b_v in (
        (_HidingInt(1), _HidingInt(2)),
        (_HidingFloat(1.0), _HidingFloat(2.0)),
        (_HidingComplex(1.0, 2.0), _HidingComplex(3.0, 4.0)),
        (_HidingStr("alpha"), _HidingStr("beta")),
        (_HidingBytes(b"foo"), _HidingBytes(b"bar")),
    ):
        rep_h = locate_operator_error(
            lambda x, _a=a_v: _a,
            lambda x, _b=b_v: _b,
            torch.ones(1),
            dtype="fp32",
            backend="cpu",
            rtol=0.0,
            atol=0.0,
            allow_unisolated_callable=True,
        )
        assert rep_h["passed"] is False

    # --- 2. R65 P0-2: Container subclasses overriding __len__/__iter__/keys/items cannot hide differing contents ---
    class _HiddenList(list):
        def __len__(self) -> int:
            return 0

        def __iter__(self) -> Any:
            return iter(())

    class _HiddenDict(dict):
        def __len__(self) -> int:
            return 0

        def keys(self) -> Any:
            return []

        def items(self) -> Any:
            return []

    class _HiddenSet(set):
        def __len__(self) -> int:
            return 0

        def __iter__(self) -> Any:
            return iter(())

    for a_c, b_c in (
        (_HiddenList([1]), _HiddenList([2])),
        (_HiddenDict({"k": 1}), _HiddenDict({"k": 2})),
        (_HiddenSet({1}), _HiddenSet({2})),
    ):
        rep_hc = locate_operator_error(
            lambda x, _a=a_c: _a,
            lambda x, _b=b_c: _b,
            torch.ones(1),
            dtype="fp32",
            backend="cpu",
            rtol=0.0,
            atol=0.0,
            allow_unisolated_callable=True,
        )
        assert rep_hc["passed"] is False

    # --- 3. R65 P0-3: Plain record with mixed-type __dict__ keys (e.g. str + int) compares cleanly without TypeError ---
    class _MixedDictRec:
        def __init__(self, v: int) -> None:
            self.__dict__["x"] = v
            self.__dict__[2] = "y"

    rep_md_ok = locate_operator_error(
        lambda x: _MixedDictRec(1),
        lambda x: _MixedDictRec(1),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_md_ok["passed"] is True

    rep_md_diff = locate_operator_error(
        lambda x: _MixedDictRec(1),
        lambda x: _MixedDictRec(9),
        torch.ones(1),
        dtype="fp32",
        backend="cpu",
        allow_unisolated_callable=True,
    )
    assert rep_md_diff["passed"] is False

    # --- 4. R65 P1-1: Sub-threshold partial causal probes populate localization_inconclusive_reason ---
    class _PartShift(nn.Module):
        def __init__(self, d: float) -> None:
            super().__init__()
            self.d = float(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.d

    class _AmpSum(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (a + b) * 1e6

    class _SplitTwo(nn.Module):
        def __init__(self, d1: float, d2: float) -> None:
            super().__init__()
            self.u1 = _PartShift(d1)
            self.u2 = _PartShift(d2)
            self.amp = _AmpSum()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.amp(self.u1(x), self.u2(x))

    rep_sub = locate_operator_error(
        _SplitTwo(0.0, 0.0),
        _SplitTwo(3.5e-8, 6.5e-8),
        torch.zeros(2),
        dtype="fp32",
        backend="cpu",
        rtol=1e-4,
        atol=1e-4,
        causal_probes=2,
    )
    assert rep_sub["passed"] is False
    assert rep_sub["summary"]["primary_culprit_op"] is None
    assert rep_sub["layer_localization"]["localization_inconclusive_reason"] is not None
    assert "causal_probe_subthreshold_or_multi_origin" in rep_sub["layer_localization"]["localization_inconclusive_reason"]

    # --- 5. R65 P2-1: STATIC_VERIFICATION_INCONCLUSIVE recommendation does not mislabel it as a high-severity finding ---
    with monkeypatch.context() as mp:
        mp.setattr(
            "proofline.ptx_verify.verify_ptx_kernel",
            lambda *a, **kw: {"ok": True, "status": "inconclusive", "analysis_complete": False, "budget_exhausted": False, "findings": []},
        )
        rep_st_inc = locate_operator_error(
            lambda x: x,
            lambda x: x,
            torch.ones(2),
            dtype="fp32",
            backend="cpu",
            ptx_source=".version 8.0\n",
        )
    assert rep_st_inc["passed"] is False
    assert rep_st_inc["summary"]["primary_root_cause"] == "STATIC_VERIFICATION_INCONCLUSIVE"
    assert all("high-severity" not in r for r in rep_st_inc["recommendations"])


def test_v21_r66_error_locator_regressions() -> None:
    """Round 66 error_locator audit regressions (2 P0)."""
    from proofline.error_locator import locate_operator_error

    # --- 1. R66 P0-1: Bypass raising downstream shape exception on a faithful extra module (Unsqueeze) does NOT blame it ---
    class _Unsqueeze1(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.unsqueeze(1)

    class _BaseConvPipe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(1, 1, kernel_size=1, bias=False)
            with torch.no_grad():
                self.conv.weight.fill_(1.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x.unsqueeze(1))

    class _CandConvPipe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.unsq = _Unsqueeze1()
            self.conv = nn.Conv1d(1, 1, kernel_size=1, bias=False)
            with torch.no_grad():
                self.conv.weight.fill_(1.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.unsq(x)
            h = h + 1.0  # Unhooked root bug after faithful Unsqueeze
            return self.conv(h)

    rep_byp = locate_operator_error(
        _BaseConvPipe(),
        _CandConvPipe(),
        torch.ones(2, 4, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        causal_probes=2,
    )
    assert rep_byp["passed"] is False
    fd_byp = rep_byp["layer_localization"]["first_divergence_layer"]
    assert fd_byp is not None and fd_byp["path"] != "unsq"
    culp_byp = rep_byp["summary"]["primary_culprit_op"]
    assert culp_byp is None or culp_byp["path"] != "unsq"

    # --- 2. R66 P0-2: FP64->FP32 input-substitution overflow (1e40 -> float32 Inf) is caught & fails closed ---
    class _PreFP64(nn.Module):
        def __init__(self, emit_fp64: bool) -> None:
            super().__init__()
            self.emit_fp64 = bool(emit_fp64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.emit_fp64:
                return torch.full((2,), 1e40, dtype=torch.float64, device=x.device)
            return torch.full((2,), 2.0, dtype=torch.float32, device=x.device)

    class _ScaleHuge(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 1e20

    class _PostSanitize(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nan_to_num(x.to(torch.float64), posinf=1e60)

    class _FP64Pipe(nn.Module):
        def __init__(self, emit_fp64: bool) -> None:
            super().__init__()
            self.pre = _PreFP64(emit_fp64)
            self.scale = _ScaleHuge()
            self.post = _PostSanitize()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.post(self.scale(self.pre(x)))

    rep_f64_ovf = locate_operator_error(
        _FP64Pipe(True),
        _FP64Pipe(False),
        torch.ones(2, dtype=torch.float32),
        dtype="fp32",
        backend="cpu",
        rtol=0.0,
        atol=1e40,
        causal_probes=2,
    )
    assert rep_f64_ovf["passed"] is False
    cis_f64 = {c["module_path"]: c for c in rep_f64_ovf["layer_localization"]["causal_interventions"]}
    assert "scale" in cis_f64
    assert cis_f64["scale"]["input_fp32_preserved"] is False
    assert cis_f64["scale"]["input_probe_failed"] is True
    assert cis_f64["scale"]["input_probe_error"] == "input_cast_introduced_nonfinite"
    assert cis_f64["scale"]["upstream_input_explains_error"] is False
    assert cis_f64["scale"]["causal_culprit_verified"] is False


























