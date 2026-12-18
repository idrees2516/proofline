"""Comprehensive tests for Proofline v1.9.0 Joint Forward+Backward Fusion Blueprint & Checkmate Rematerialization."""

from __future__ import annotations

import json
import os
import re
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


def _strict_json_loads(raw: str) -> object:
    return json.loads(raw, parse_constant=_reject_nonfinite)


def _read_pyproject_version() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', txt)
    assert m is not None, "Could not parse [project].version from pyproject.toml"
    return m.group(1)


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    raise RuntimeError("Simulated CUDA flash_attn_qkvpacked_func requires GPU")


class _TrainableMLP(nn.Module):
    def __init__(self, d: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, d * 4, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d * 4, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _ManualCausalAttention(nn.Module):
    def __init__(self, d: int = 512, heads: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).view(b, n, self.heads, self.dh).transpose(1, 2)
        k = self.k(x).view(b, n, self.heads, self.dh).transpose(1, 2)
        v = self.v(x).view(b, n, self.heads, self.dh).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) * (self.dh ** -0.5)
        mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), 1)
        s = s.masked_fill(mask, float("-inf"))
        p = s.softmax(-1)
        out = (p @ v).transpose(1, 2).reshape(b, n, c)
        return self.o(out)


class _PrefillGQAAttention(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        try:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        except TypeError:
            k_e = k.repeat_interleave(4, dim=1)
            v_e = v.repeat_interleave(4, dim=1)
            return F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)


class _NSIStyleMultiBranchBlock(nn.Module):
    def __init__(self, c: int = 64) -> None:
        super().__init__()
        self.bin = nn.Conv2d(c, c, 1, bias=False)
        self.dw7 = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.static_kernel = nn.Parameter(torch.randn(1, c, 32, 32))
        self.w_post = nn.Conv2d(c, c, 1, bias=False)
        self.dw_out = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.cout = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.bin(x)
        h = F.gelu(self.dw7(feat))
        st = h
        for _ in range(4):
            st = st + F.silu(self.dw3(st) + feat * 0.25)
        coarse = F.avg_pool2d(st, 4)
        k_fft = torch.fft.rfft2(self.static_kernel.float())
        c_fft = torch.fft.irfft2(torch.fft.rfft2(coarse.float()) * k_fft, s=coarse.shape[-2:]).to(x.dtype)
        diff_proj = self.w_post(c_fft)
        up = F.interpolate(diff_proj, size=st.shape[-2:], mode="bilinear", align_corners=False)
        merged = self.dw_out(F.silu(up + st))
        return self.cout(merged)


def test_version_validation_backcompat_and_mlp_joint_backward() -> None:
    import proofline
    from proofline.fusion_blueprint import plan_fusion_blueprint
    from proofline.mcp_server import handle_mcp_message

    pkg_ver = _read_pyproject_version()
    assert pkg_ver == "2.0.0"
    assert tuple(int(x) for x in pkg_ver.split(".")[:2]) >= (1, 9)
    assert proofline.__version__ == pkg_ver
    r_init = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert r_init["result"]["serverInfo"]["version"] == pkg_ver

    for bad_pol in ("invalid", "", "STORE_ALL", None):
        with pytest.raises(ValueError):
            plan_fusion_blueprint(_TrainableMLP(64), (1, 16, 64), "rtx5090_measured", recompute_policy=bad_pol)  # type: ignore[arg-type]
    for bad_mem in (0, 0.0, -5.0, True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            plan_fusion_blueprint(_TrainableMLP(64), (1, 16, 64), "rtx5090_measured", memory_budget_mb=bad_mem)  # type: ignore[arg-type]

    bp_legacy = plan_fusion_blueprint(_TrainableMLP(256), (2, 128, 256), "rtx5090_measured", dtype="bf16", eval_mode=False)
    assert bp_legacy["backward_kernels"] == []
    assert bp_legacy["bwd_cut_edges"] == []
    assert bp_legacy["saved_activations"] == []
    assert bp_legacy["training_step_summary"] is None

    bp = plan_fusion_blueprint(
        _TrainableMLP(256),
        (2, 128, 256),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert bp["status"] == "ok"
    assert bp["phase"] == "train_fwd_bwd"
    ts = bp["training_step_summary"]
    assert isinstance(ts, dict)
    assert ts["all_kernels_acyclic"] is True
    assert ts["n_bwd_dx_kernels"] >= 2
    assert ts["n_bwd_dw_kernels"] >= 2
    assert ts["t_bwd_fused_overlapped_us"] <= ts["t_bwd_fused_serial_us"]
    assert ts["t_step_fused_us"] > ts["t_fwd_fused_us"]

    dx_kernels = [bk for bk in bp["backward_kernels"] if bk["bwd_role"] == "dx"]
    dw_kernels = [bk for bk in bp["backward_kernels"] if bk["bwd_role"] == "dw"]
    assert dx_kernels and dw_kernels
    assert all(bk["critical_path"] is True for bk in dx_kernels)
    assert all(bk["critical_path"] is False and bk["overlappable_with"] is not None for bk in dw_kernels)
    assert len(bp["saved_activations"]) >= 1
    assert _strict_json_loads(json.dumps(bp, allow_nan=False)) == bp

    frozen_mlp = _TrainableMLP(256)
    for p in frozen_mlp.parameters():
        p.requires_grad_(False)
    bp_frz = plan_fusion_blueprint(
        frozen_mlp,
        (2, 128, 256),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    ts_frz = bp_frz["training_step_summary"]
    assert ts_frz["all_kernels_acyclic"] is True
    assert ts_frz["n_bwd_dw_kernels"] == 0
    assert [bk for bk in bp_frz["backward_kernels"] if bk["bwd_role"] == "dw"] == []
    assert not any(sa["producer_kernel"] == "INPUT" for sa in bp_frz["saved_activations"])

    class _PartialBoom(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = x.relu()
            raise RuntimeError("bwd-trace-boom")

    bp_err = plan_fusion_blueprint(
        _PartialBoom(), (1, 8), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True
    )
    assert bp_err["status"] == "trace_error"
    assert bp_err["kernels"] == []
    assert bp_err["backward_kernels"] == []
    assert bp_err["bwd_cut_edges"] == []
    assert bp_err["saved_activations"] == []
    assert bp_err["training_step_summary"] is None
    assert _strict_json_loads(json.dumps(bp_err, allow_nan=False)) == bp_err


def test_flash_attention_gqa_masked_lse_and_bwd_smem_guard() -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint

    bp_man = plan_fusion_blueprint(
        _ManualCausalAttention(512, 8),
        (1, 512, 512),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert bp_man["status"] == "ok"
    assert bp_man["training_step_summary"]["all_kernels_acyclic"] is True

    prep = next(bk for bk in bp_man["backward_kernels"] if bk["backend"] == "triton_attn_bwd_preprocess")
    fab = next(bk for bk in bp_man["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    dq_red = next(bk for bk in bp_man["backward_kernels"] if bk["backend"] == "triton_dq_reduce")
    assert prep["bwd_role"] == "attn_preprocess"
    assert fab["bwd_role"] == "attn_bwd"
    assert dq_red["bwd_role"] == "grad_accum"
    assert fab["tile_config"]["is_causal"] is True
    assert fab["tile_config"]["uses_global_atomic_add"] is False
    assert fab["tile_config"]["dq_accum_mode"] == "deterministic_dq_buffer"
    assert fab["fp_error_bound"]["status"] == "unavailable"
    assert prep["fp_error_bound"]["status"] == "unavailable"
    assert any(e["src_kernel"] == prep["kernel_id"] and e["dst_kernel"] == fab["kernel_id"] for e in bp_man["bwd_cut_edges"])
    assert any(e["src_kernel"] == fab["kernel_id"] and e["dst_kernel"] == dq_red["kernel_id"] for e in bp_man["bwd_cut_edges"])

    lse_saves = [sa for sa in bp_man["saved_activations"] if sa["decision"] == "lse_compact"]
    assert len(lse_saves) == 1
    assert lse_saves[0]["shape"] == [1, 8, 512]
    assert lse_saves[0]["hbm_saved_vs_store_all_bytes"] > 0
    assert not any(sa["shape"] == [1, 8, 512, 512] for sa in bp_man["saved_activations"])

    k1_dx = next(bk for bk in bp_man["backward_kernels"] if bk["fwd_kernel_id"] == "K1" and bk["bwd_role"] == "dx")
    assert k1_dx["tile_config"]["horizontal_fused_dx"] == 3

    # Native GQA (Hq=32, Hkv=8 -> G=4)
    bp_gqa = plan_fusion_blueprint(
        _PrefillGQAAttention(),
        (torch.empty(1, 32, 256, 64), torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    fab_gqa = next(bk for bk in bp_gqa["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_gqa["tile_config"]["gqa_group"] == 4
    assert fab_gqa["tile_config"]["gqa_dk_dv_head_group_reduce"] is True

    # Absorbed repeat_interleave GQA retains true [B, Hq, N, D] output O (not clone shape)
    class _RepeatGQA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(
                q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
            )

    bp_rg = plan_fusion_blueprint(
        _RepeatGQA(),
        (torch.empty(1, 4, 64, 32), torch.empty(1, 2, 64, 32), torch.empty(1, 2, 64, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    o_saves = [sa for sa in bp_rg["saved_activations"] if "FlashAttention output O" in sa["reason"]]
    assert o_saves and o_saves[0]["shape"] == [1, 4, 64, 32]

    # Unequal Hk != Hv GQA (Hq=4, Hk=1, Hv=2 -> gqa_group_k=4, gqa_group_v=2)
    class _UnequalGQA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    bp_ug = plan_fusion_blueprint(
        _UnequalGQA(),
        (torch.empty(1, 4, 64, 32), torch.empty(1, 1, 64, 32), torch.empty(1, 2, 64, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    fab_ug = next(bk for bk in bp_ug["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_ug["tile_config"]["gqa_group_k"] == 4
    assert fab_ug["tile_config"]["gqa_group_v"] == 2
    assert fab_ug["tile_config"]["gqa_dk_head_group_reduce"] is True
    assert fab_ug["tile_config"]["gqa_dv_head_group_reduce"] is True

    # Arbitrary attn_mask: trainable float emits dMask; bool omits dMask; both flag LSE domain hazard
    class _MaskedSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    bp_msk_bool = plan_fusion_blueprint(
        _MaskedSDPA(),
        (
            torch.empty(1, 4, 128, 64),
            torch.empty(1, 4, 128, 64),
            torch.empty(1, 4, 128, 64),
            torch.empty(1, 1, 128, 128, dtype=torch.bool),
        ),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    fab_msk_b = next(bk for bk in bp_msk_bool["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_msk_b["tile_config"]["has_attn_mask"] is True
    assert fab_msk_b["tile_config"]["has_mask_grad"] is False
    assert not any("dMask" in o for o in fab_msk_b["outputs"])
    assert fab_msk_b["fp_error_bound"]["domain_valid"] is False
    assert fab_msk_b["fp_error_bound"]["status"] == "unavailable"

    bp_msk_flt = plan_fusion_blueprint(
        _MaskedSDPA(),
        (
            torch.empty(1, 4, 64, 32),
            torch.empty(1, 4, 64, 32),
            torch.empty(1, 4, 64, 32),
            torch.empty(1, 1, 64, 64, dtype=torch.bfloat16, requires_grad=True),
        ),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    fab_msk_f = next(bk for bk in bp_msk_flt["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_msk_f["tile_config"]["has_mask_grad"] is True
    assert any("dMask" in o for o in fab_msk_f["outputs"])

    # qkvpacked single packed dQKV output, SDPA dropout_p > 0 Philox RNG, and scale <= 0
    class _QKVPackedMod(nn.Module):
        def forward(self, qkv: torch.Tensor) -> torch.Tensor:
            return flash_attn_qkvpacked_func(qkv, causal=True)

    bp_qp = plan_fusion_blueprint(
        _QKVPackedMod(), (2, 16, 3, 4, 32), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True
    )
    fab_qp = next(bk for bk in bp_qp["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_qp["outputs"] == ["dQKV [2,16,3,4,32]"]

    class _DropSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.25)

    bp_dsdpa = plan_fusion_blueprint(
        _DropSDPA(),
        (torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    fab_ds = next(bk for bk in bp_dsdpa["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert any("PhiloxRNG" in inp_s for inp_s in fab_ds["inputs"])

    class _SignedScaleSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, scale=-1.0)

    bp_neg_sc = plan_fusion_blueprint(
        _SignedScaleSDPA(),
        (torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert bp_neg_sc["status"] == "ok"

    # Independent backward SMEM guard + FP32 SMEM + unclamped >255 register guard
    class _PlainSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    bp_inf = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 2, 128, 160), torch.empty(1, 2, 128, 160), torch.empty(1, 2, 128, 160)),
        "m4_max",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert bp_inf["kernels"][0]["infeasible"] is False
    fab_inf = next(bk for bk in bp_inf["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_inf["infeasible"] is True and fab_inf["est_occupancy_pct"] == 0.0
    assert fab_inf["est_smem_kb"] > fab_inf["smem_limit_kb"]
    assert bp_inf["status"] == "infeasible"
    assert bp_inf["training_step_summary"]["est_step_speedup_x"] == 0.0

    from proofline.devices import GPU

    tiny_fp32_gpu = GPU("Tiny85", F=1e12, BW=1e12, t=1e-6, sm_count=8, smem_per_sm_kb=8.5)
    bp_fp32_sm = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 32, 16), torch.empty(1, 1, 32, 16), torch.empty(1, 1, 32, 16)),
        tiny_fp32_gpu,
        dtype="fp32",
        eval_mode=False,
        include_backward=True,
    )
    fab_fp32 = next(bk for bk in bp_fp32_sm["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_fp32["est_smem_kb"] > 8.5 and fab_fp32["infeasible"] is True

    bp_reg_inf = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 32, 2048), torch.empty(1, 1, 32, 2048), torch.empty(1, 1, 32, 2048)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    fab_reg = next(bk for bk in bp_reg_inf["backward_kernels"] if bk["backend"] == "triton_flash_attn_bwd")
    assert fab_reg["est_regs_per_thread"] > 255 and fab_reg["infeasible"] is True


def test_nsi_remat_policies_2stage_dw_fft_upsample_and_eval_cache_guard() -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint

    nsi = _NSIStyleMultiBranchBlock(64)
    shape = (2, 64, 128, 128)

    bp_store = plan_fusion_blueprint(
        nsi, shape, "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True, recompute_policy="store_all"
    )
    bp_remat = plan_fusion_blueprint(
        nsi, shape, "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True, recompute_policy="recompute_cheap"
    )
    bp_budget = plan_fusion_blueprint(
        nsi,
        shape,
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
        recompute_policy="auto",
        memory_budget_mb=6.0,
    )
    bp_tiny = plan_fusion_blueprint(
        nsi,
        shape,
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
        recompute_policy="auto",
        memory_budget_mb=0.05,
    )

    ts_store = bp_store["training_step_summary"]
    ts_remat = bp_remat["training_step_summary"]
    ts_budget = bp_budget["training_step_summary"]
    ts_tiny = bp_tiny["training_step_summary"]

    assert ts_store["all_kernels_acyclic"] is True
    assert ts_store["recompute_extra_gflop"] == 0.0
    assert not any(sa["decision"] == "recompute_in_bwd" for sa in bp_store["saved_activations"])

    assert ts_remat["saved_activations_planned_mb"] <= ts_store["saved_activations_planned_mb"]
    assert ts_remat["saved_activations_planned_mb"] < ts_store["saved_activations_store_all_mb"]
    assert ts_remat["recompute_extra_gflop"] > 0.0
    assert any(sa["decision"] == "recompute_in_bwd" for sa in bp_remat["saved_activations"])

    assert ts_budget["saved_activations_planned_mb"] <= 6.0
    assert ts_budget["memory_budget_exceeded"] is False
    assert ts_tiny["memory_budget_exceeded"] is True
    assert any("exceeds memory_budget_mb" in w for w in bp_tiny["warnings"])

    halo_dx = [bk for bk in bp_remat["backward_kernels"] if bk["backend"] == "triton_sram_2d_tile_bwd_dx"]
    spatial_dw = [bk for bk in bp_remat["backward_kernels"] if bk["backend"] == "triton_spatial_dw_reduce"]
    assert len(halo_dx) >= 2 and len(spatial_dw) >= 2
    assert all(bk["tile_config"]["uses_global_atomic_add"] is False for bk in halo_dx)
    assert all(
        bk["tile_config"]["uses_global_atomic_add"] is False
        and bk["tile_config"]["reduction_strategy"] == "2_stage_deterministic_tree"
        for bk in spatial_dw
    )

    assert any(bk["backend"] == "cuFFT_irfft2" for bk in bp_remat["backward_kernels"])
    assert any("BilinearUp" in " ".join(bk["op_names"]) for bk in bp_remat["backward_kernels"])
    fanin_edges = [e for e in bp_remat["bwd_cut_edges"] if e.get("grad_accum_fused")]
    assert len(fanin_edges) >= 1
    assert all(e["saved_hbm_passes"] >= 2 and e["saved_hbm_MB"] > 0.0 for e in fanin_edges)

    bp_eval_bwd = plan_fusion_blueprint(
        nsi, shape, "rtx5090_measured", dtype="bf16", eval_mode=True, include_backward=True
    )
    assert bp_eval_bwd["phase"] == "eval_mode_fwd_bwd"
    assert bp_eval_bwd["eval_cached_subgraphs"] == []

    class _FrozenBNTrainConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen_filter = nn.Parameter(torch.randn(1, 16, 16, 16), requires_grad=False)
            self.conv = nn.Conv2d(16, 16, 1, bias=False)
            self.bn = nn.BatchNorm2d(16)
            for p in self.bn.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            filt = torch.fft.rfft2(self.frozen_filter.float()).real.to(x.dtype)
            return self.bn(self.conv(x)) + filt[:, :, :1, :1]

    bp_fbn = plan_fusion_blueprint(
        _FrozenBNTrainConv(), (1, 16, 32, 32), "rtx5090_measured", dtype="bf16", eval_mode=True, include_backward=True
    )
    assert bp_fbn["eval_cached_subgraphs"]
    hoisted_ops = {op for ec in bp_fbn["eval_cached_subgraphs"] for op in ec["op_names"]}
    assert "convolution" not in hoisted_ops
    assert bp_fbn["training_step_summary"]["n_bwd_dw_kernels"] == 1


def test_round1_autodiff_remat_gemm_halo_and_roofline_regressions() -> None:
    from proofline.devices import GPU
    from proofline.fusion_blueprint import _verify_joint_graph_acyclic, plan_fusion_blueprint

    # 1. sin(x+3) retains replay anchor `x` for B_K1_dx
    class _SinAdd(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x + 3.0)

    bp_sin = plan_fusion_blueprint(
        _SinAdd(), (4, 4), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True, recompute_policy="recompute_cheap"
    )
    assert any(sa["tensor_id"] == "x" and sa["decision"] == "save_to_hbm" for sa in bp_sin["saved_activations"])
    assert any("x (" in inp for inp in bp_sin["backward_kernels"][0]["inputs"])

    # 2. Multi-consumer remat binds replay + anchor to EVERY consumer
    class _MultiConsumer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(16, 16, bias=False)
            self.b = nn.Linear(16, 16, bias=False)
            self.c = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.sin(self.a(x))
            return self.b(y) + self.c(y.square())

    bp_mc = plan_fusion_blueprint(
        _MultiConsumer(), (4, 16), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True, recompute_policy="recompute_cheap"
    )
    recomp_consumers = [bk for bk in bp_mc["backward_kernels"] if "t1(recompute)" in bk["on_the_fly_recompute"]]
    assert len(recomp_consumers) >= 2
    assert all(any("t0 (" in i for i in bk["inputs"]) for bk in recomp_consumers)

    # 3. detach / no_grad liveness + eval_mode=True grad branch decoupling
    class _DetachChain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(8, 8, bias=False)
            self.b = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b(self.a(x).detach())

    bp_det = plan_fusion_blueprint(_DetachChain(), (2, 8), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    assert [bk["fwd_kernel_id"] for bk in bp_det["backward_kernels"]] == ["K2"]

    class _ReluDetach(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.relu().detach()

    assert plan_fusion_blueprint(_ReluDetach(), (2, 8), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)["backward_kernels"] == []

    class _NoGradMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return x.sigmoid()

    assert plan_fusion_blueprint(_NoGradMod(), (2, 8), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)["backward_kernels"] == []

    class _EvalGradBranch(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sin() if torch.is_grad_enabled() else x * 3.0

    bp_eg = plan_fusion_blueprint(_EvalGradBranch(), (2, 8), "rtx5090_measured", dtype="bf16", eval_mode=True, include_backward=True)
    assert "sin" in [op for k in bp_eg["kernels"] for op in k["op_names"]]

    # 4. Operand save rules: 2/x, index_select, x**p, Dropout mask, BatchNorm non-replay
    class _DivMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return 2.0 / x

    bp_div = plan_fusion_blueprint(_DivMod(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    assert any(sa["tensor_id"] == "x" and sa["decision"] == "save_to_hbm" for sa in bp_div["saved_activations"])

    class _IdxSelect(nn.Module):
        def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            return x.index_select(0, idx)

    bp_idx = plan_fusion_blueprint(
        _IdxSelect(), (torch.empty(8, 4), torch.empty(3, dtype=torch.long)), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True
    )
    assert bp_idx["backward_kernels"][0]["outputs"] == ["d_x"]
    assert any(sa["tensor_id"] == "x1" for sa in bp_idx["saved_activations"])

    class _PowParam(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.tensor(2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x ** self.p

    bp_pow = plan_fusion_blueprint(_PowParam(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    assert any(sa["tensor_id"] == "x" and sa["decision"] == "save_to_hbm" for sa in bp_pow["saved_activations"])
    dw_pow = next(bk for bk in bp_pow["backward_kernels"] if bk["bwd_role"] == "dw")
    assert any("x (" in inp for inp in dw_pow["inputs"])

    class _DropNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.drop(x)

    bp_drp = plan_fusion_blueprint(
        _DropNet(), (2, 8), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True, recompute_policy="recompute_cheap"
    )
    assert any(
        sa["tensor_id"] != "x" and sa["decision"] == "save_to_hbm" and "non-deterministic" in sa["reason"].lower()
        for sa in bp_drp["saved_activations"]
    )

    class _BNNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.bn(x))

    bp_bn = plan_fusion_blueprint(
        _BNNet(), (4, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True, recompute_policy="recompute_cheap"
    )
    assert any("bn_stats" in sa["tensor_id"] and sa["decision"] == "save_to_hbm" for sa in bp_bn["saved_activations"])
    assert not any(sa["tensor_id"] == "t2" and sa["decision"] == "recompute_in_bwd" for sa in bp_bn["saved_activations"])
    bn_dw = next(bk for bk in bp_bn["backward_kernels"] if bk["bwd_role"] == "dw")
    assert "running" not in " ".join(bn_dw["outputs"]).lower()

    # 5. ActxAct A@B & addmm, bias-only Linear, shared weights, rolled-loop dW cotangent
    class _ActMatMul(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a @ b

    bp_mm = plan_fusion_blueprint(
        _ActMatMul(), (torch.empty(4, 4), torch.empty(4, 4)), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True
    )
    assert bp_mm["backward_kernels"][0]["outputs"] == ["d_x", "d_x1"]
    assert bp_mm["backward_kernels"][0]["hbm_bytes_fused"] >= 320.0

    class _AddmmAct(nn.Module):
        def forward(self, bias: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.addmm(bias, a, b)

    bp_am = plan_fusion_blueprint(
        _AddmmAct(), (torch.empty(4, 4), torch.empty(4, 4), torch.empty(4, 4)), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True
    )
    assert bp_am["backward_kernels"][0]["outputs"] == ["d_x", "d_x1", "d_x2"]

    class _BiasOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(4, 3, bias=True)
            self.l.weight.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l(x)

    bp_bo = plan_fusion_blueprint(_BiasOnly(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    bo_dw = next(bk for bk in bp_bo["backward_kernels"] if bk["bwd_role"] == "dw")
    assert bo_dw["op_names"] == ["bias_grad_sum"]
    assert bo_dw["outputs"] == ["dBias [3] (12 B)"]

    class _SharedW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l(self.l(x))

    bp_sw = plan_fusion_blueprint(_SharedW(), (2, 8), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    assert any(bk["backend"] == "triton_grad_accum" and bk["bwd_role"] == "grad_accum" for bk in bp_sw["backward_kernels"])

    class _RolledDW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for _ in range(3):
                h = F.relu(self.dw(h))
            return h

    bp_rdw = plan_fusion_blueprint(_RolledDW(), (1, 8, 32, 32), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    assert any(e["tensor_id"] == "d_steps_K1" and e["dst_kernel"] == "B_K1_dw_reduce" for e in bp_rdw["bwd_cut_edges"])

    # 6. 1D rfft, strided DWConv transposed halo, LayerNorm((8,8)), Upsample nearest, Q_hk_bwd
    class _RFFT1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(1, 17, dtype=torch.complex64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.fft.irfft(torch.fft.rfft(x.float(), dim=-1) * self.w, n=x.shape[-1], dim=-1)

    bp_r1 = plan_fusion_blueprint(_RFFT1D(), (2, 32), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    assert any(bk["backend"] == "cuFFT_irfft1" for bk in bp_r1["backward_kernels"])

    class _StridedDW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(8, 8, 3, stride=2, padding=1, groups=8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dw(x)

    bp_sdw = plan_fusion_blueprint(_StridedDW(), (1, 8, 64, 64), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    sdw_dx = next(bk for bk in bp_sdw["backward_kernels"] if bk["bwd_role"] == "dx")
    assert sdw_dx["tile_config"]["IN_TILE_H"] == 17 and sdw_dx["tile_config"]["IN_TILE_W"] == 17
    assert any(inp.startswith("W (") for inp in sdw_dx["inputs"])

    class _LN2D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm((8, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.ln(x)

    bp_ln = plan_fusion_blueprint(_LN2D(), (2, 4, 8, 8), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    ln_dw = next(bk for bk in bp_ln["backward_kernels"] if bk["bwd_role"] == "dw")
    assert ln_dw["tile_config"]["reduction_len"] == 8

    class _NearestUp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, scale_factor=2.0, mode="nearest")

    bp_up = plan_fusion_blueprint(_NearestUp(), (1, 8, 16, 16), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    assert bp_up["backward_kernels"][0]["op_names"] == ["NearestUpBwd"]

    small_sram_gpu = GPU("Small64K", F=1e14, BW=1e12, t=1e-6, sm_count=128, smem_per_sm_kb=64.0)
    bp_hk = plan_fusion_blueprint(nn.Linear(4096, 4096, bias=False), (4096, 4096), small_sram_gpu, dtype="bf16", eval_mode=False, include_backward=True)
    assert bp_hk["training_step_summary"]["bwd_hbm_fused_mb"] > 1000.0

    # 7. Shared-HW overlapped floor, DAG precedence, and ghost-node acyclicity rejection
    toy_gpu = GPU("Toy1GF", F=1e9, BW=1e12, t=1e-9, tau_graph=1e-9, sm_count=1, smem_per_sm_kb=64.0)
    bp_toy = plan_fusion_blueprint(nn.Linear(16, 16, bias=False), (16, 16), toy_gpu, dtype="fp32", eval_mode=False, include_backward=True)
    assert bp_toy["training_step_summary"]["t_bwd_fused_overlapped_us"] >= 32.7

    class _PrecNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.l(x.detach()))

    bp_prec = plan_fusion_blueprint(_PrecNet(), (8, 64), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    ts_prec = bp_prec["training_step_summary"]
    assert ts_prec["t_bwd_fused_overlapped_us"] == ts_prec["t_bwd_fused_serial_us"]

    assert _verify_joint_graph_acyclic([{"kernel_id": "K1"}], [{"kernel_id": "B_K1_dx"}], [], [], [{"src_kernel": "ghost", "dst_kernel": "K1"}]) is False


def test_joint_mermaid_d2k_prompt_advisor_and_lean4_compile(tmp_path: Path) -> None:
    from proofline.advisor import advise_torch_graph
    from proofline.devices import GPU_PRESETS
    from proofline.fusion_blueprint import plan_fusion_blueprint
    from proofline.lean_utils import find_lean_bin
    from proofline.ptx_verify import emit_tensorlean_spec
    from proofline.reporting import render_html_report

    bp_fa = plan_fusion_blueprint(
        _ManualCausalAttention(512, 8),
        (1, 256, 512),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
        emit_tensorlean=True,
    )
    mmd = bp_fa["mermaid"]
    assert "flowchart LR" in mmd
    assert "subgraph Forward" in mmd
    assert "subgraph Backward" in mmd
    assert "-.->" in mmd and "-->" in mmd

    d2k = bp_fa["d2k_agent_prompt"]
    assert "torch.autograd.Function" in d2k
    assert "ctx.save_for_backward" in d2k
    assert "gradcheck" in d2k
    assert "verify-ptx" in d2k

    tl_fa = bp_fa["tensorlean_spec"]
    assert isinstance(tl_fa, str)
    assert "def forwardSpecs : List Spec.KernelSpec" in tl_fa
    assert "def backwardSpecs : List Spec.KernelSpec" in tl_fa
    assert "def allSpecs : List Spec.KernelSpec" in tl_fa

    # Empty Identity D2K & Lean joint spec
    bp_id = plan_fusion_blueprint(
        nn.Identity(), (2, 8), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True, emit_tensorlean=True
    )
    assert "K1..K0" not in bp_id["d2k_agent_prompt"]
    assert "gradcheck" in bp_id["d2k_agent_prompt"]
    assert "def forwardSpecs : List Spec.KernelSpec := []" in bp_id["tensorlean_spec"]
    assert "def backwardSpecs : List Spec.KernelSpec := []" in bp_id["tensorlean_spec"]

    bp_nsi = plan_fusion_blueprint(
        _NSIStyleMultiBranchBlock(64),
        (2, 64, 128, 128),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
        emit_tensorlean=True,
    )
    tl_nsi = bp_nsi["tensorlean_spec"]
    assert "def backwardSpecs : List Spec.KernelSpec" in tl_nsi

    hostile_bwd_bp = {
        "model": "Hostile -/ Joint",
        "dtype": "bf16",
        "device": "rtx5090_measured",
        "kernels": [{"kernel_id": "K1", "backend": "cublas", "title": "fwd -/ 1", "inputs": ["x"], "outputs": ["y"]}],
        "backward_kernels": [
            {"kernel_id": "B_K1_dx", "backend": "cublas", "title": "bwd -/ dx", "inputs": ["dy"], "outputs": ["dx"]},
            {"kernel_id": "end", "backend": "cublas", "title": "kw", "inputs": ["x"], "outputs": ["dw"]},
            {"kernel_id": "a\rb", "backend": "cublas", "title": "cr1", "inputs": ["x"], "outputs": ["dw"]},
            {"kernel_id": "ab", "backend": "cublas", "title": "cr2", "inputs": ["x"], "outputs": ["dw"]},
        ],
    }
    tl_hostile = emit_tensorlean_spec(hostile_bwd_bp, module_name="end")

    lean_bin = find_lean_bin()
    if lean_bin:
        for idx_l, src_l in enumerate((tl_fa, tl_nsi, tl_hostile, bp_id["tensorlean_spec"])):
            lf = tmp_path / f"JointSpec_{idx_l}.lean"
            lf.write_text(src_l, encoding="utf-8")
            proc = subprocess.run(
                [lean_bin, "-DwarningAsError=true", str(lf)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, proc.stderr

    # advise_torch_graph(..., include_backward=False vs True + error/infeasible/native-SDPA)
    adv_fwd = advise_torch_graph(_ManualCausalAttention(512, 8), (1, 256, 512), dtype="bf16", include_backward=False)
    assert "backward_summary" not in adv_fwd

    adv_bwd = advise_torch_graph(_NSIStyleMultiBranchBlock(64), (2, 64, 128, 128), dtype="bf16", include_backward=True)
    assert adv_bwd["include_backward"] is True
    cats = {p["category"] for p in adv_bwd["prescriptions"]}
    assert {
        "backward_activation_rematerialization",
        "backward_dw_parallel_overlap",
        "backward_spatial_dw_two_stage_reduce",
    } <= cats

    class _ManualPlainAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return ((q @ k.transpose(-2, -1)) * (64 ** -0.5)).softmax(-1) @ v

    adv_fa_bwd = advise_torch_graph(
        _ManualPlainAttn(),
        (torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64)),
        dtype="bf16",
        include_backward=True,
    )
    assert "backward_flash_attention_lse" in {p["category"] for p in adv_fa_bwd["prescriptions"]}

    class _PlainSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    adv_nat = advise_torch_graph(
        _PlainSDPA(), (torch.empty(1, 4, 128, 64), torch.empty(1, 4, 128, 64), torch.empty(1, 4, 128, 64)), dtype="bf16", include_backward=True
    )
    assert "backward_flash_attention_lse" not in {p["category"] for p in adv_nat["prescriptions"]}

    adv_inf = advise_torch_graph(
        _PlainSDPA(),
        (torch.empty(1, 2, 128, 160), torch.empty(1, 2, 128, 160), torch.empty(1, 2, 128, 160)),
        gpu=GPU_PRESETS["m4_max"],
        dtype="bf16",
        include_backward=True,
    )
    assert "backward_kernel_infeasible" in {p["category"] for p in adv_inf["prescriptions"]}

    class _BoomAdv(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("adv-boom")

    with pytest.raises(ValueError, match="adv-boom"):
        advise_torch_graph(_BoomAdv(), (2, 8), include_backward=True)

    # Strict HTML serializer normalizes non-finite scalars
    html_rep = render_html_report(
        {"model": "M", "W_GFLOP": 1.0, "Q_fused_MB": 1.0, "T_stage_fwd_us": 1.0},
        peak_tflops=float("nan"),
        bw_gbs=float("inf"),
    )
    assert "NaN" not in html_rep and "Infinity" not in html_rep


def test_cli_and_live_mcp_backward_blueprint(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]

    qs_mlp = f"{ROOT / 'examples' / 'quickstart_models.py'}:mlp_block"
    qs_tx = f"{ROOT / 'examples' / 'quickstart_models.py'}:transformer_block"

    probe_py = tmp_path / "bwd_banner_probe.py"
    probe_py.write_text(
        "import torch, torch.nn as nn\n"
        "class BannerMLP(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        print('BWD-BANNER-STDOUT-GUARD')\n"
        "        self.l1 = nn.Linear(64, 128, bias=False)\n"
        "        self.l2 = nn.Linear(128, 64, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.l2(torch.relu(self.l1(x)))\n",
        encoding="utf-8",
    )

    p_ver = subprocess.run(py + ["--version"], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    assert _read_pyproject_version() in p_ver.stdout

    p_bp = subprocess.run(
        py + [
            "blueprint",
            f"{probe_py}:BannerMLP",
            "--input", "2,64,64",
            "--train",
            "--backward",
            "--recompute", "auto",
            "--mem-budget-mb", "1.0",
            "--emit-tensorlean",
            "--json",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "BWD-BANNER-STDOUT-GUARD" not in p_bp.stdout
    assert "BWD-BANNER-STDOUT-GUARD" in p_bp.stderr
    bp_json = _strict_json_loads(p_bp.stdout)
    assert bp_json["training_step_summary"]["all_kernels_acyclic"] is True
    assert len(bp_json["backward_kernels"]) >= 2
    assert "def backwardSpecs : List Spec.KernelSpec" in bp_json["tensorlean_spec"]

    p_plan = subprocess.run(
        py + [
            "plan",
            f"{probe_py}:BannerMLP",
            "--mode", "fuse",
            "--input", "2,64,64",
            "--train",
            "--backward",
            "--recompute", "auto",
            "--mem-budget-mb", "1.0",
            "--emit-tensorlean",
            "--json",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert _strict_json_loads(p_plan.stdout) == bp_json

    p_hr = subprocess.run(
        py + ["blueprint", qs_tx, "--input", "1,128,512", "--train", "--backward"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[Backward Blueprint]" in p_hr.stdout
    assert "[Saved Activations]" in p_hr.stdout
    assert "[Joint Step Summary]" in p_hr.stdout
    assert "serial(dX+dW)" in p_hr.stdout and "overlapped(dX||dW)" in p_hr.stdout
    assert "subgraph Backward" in p_hr.stdout

    p_chk = subprocess.run(
        py + ["check", qs_tx, "--input", "1,128,512", "--advise", "--backward", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    chk_json = _strict_json_loads(p_chk.stdout)
    assert "backward_summary" in chk_json
    assert any(pr["category"].startswith("backward_") for pr in chk_json["prescriptions"])

    # Legacy `--advise --phase train` preserves forward-only default unless `--backward` is passed
    p_leg = subprocess.run(
        py + ["--model", qs_mlp, "--input", "1,64,512", "--phase", "train", "--advise", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    leg_json = _strict_json_loads(p_leg.stdout)
    leg_adv = next(iter(leg_json["advise"].values()))
    assert "backward_summary" not in leg_adv

    # Bad / incompatible CLI args exit cleanly with rc=2 (empty stdout, error: on stderr, no Traceback)
    for bad_args in (
        ["blueprint", qs_mlp, "--input", "1,128,512", "--recompute", "bogus"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--recompute", "store_all"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--mem-budget-mb", "1.0"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--backward", "--mem-budget-mb", "0"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--backward", "--mem-budget-mb", "-2.5"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--backward", "--mem-budget-mb=nan"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--backward", "--mem-budget-mb=inf"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--mermaid", "--emit-tensorlean"],
        ["blueprint", qs_mlp, "--input", "1,128,512", "--mermaid", "--json"],
        ["blueprint", "torch.nn:Linear", "--input", "1,4", "--backward"],
        ["blueprint", "torch.nn:Linear(4,4)", "--input", "1,3", "--backward", "--json"],
        ["plan", qs_mlp, "--mode", "fuse", "--input", "1,128,512", "--recompute", "bogus"],
        ["plan", qs_mlp, "--mode", "fuse", "--input", "1,128,512", "--recompute", "store_all"],
        ["plan", qs_mlp, "--mode", "fuse", "--input", "1,128,512", "--backward", "--mem-budget-mb", "-1"],
        ["plan", qs_mlp, "--mode", "fuse", "--input", "1,128,512", "--backward", "--mem-budget-mb=-inf"],
        ["plan", "llama3-8b", "--mode", "lora", "--backward", "--json"],
        ["plan", "llama3-8b", "--mode", "lora", "--mem-budget-mb=nan"],
        ["check", "llama3-8b", "--advise", "--backward", "--json"],
        ["check", "absent.GGUF", "--advise", "--backward"],
        ["check", qs_mlp, "--input", "1,128,512", "--backward"],
        ["--llm", "llama3-8b", "--advise", "--backward"],
    ):
        p_bad = subprocess.run(py + bad_args, cwd=str(ROOT), env=env, capture_output=True, text=True)
        assert p_bad.returncode == 2, f"Expected rc=2 for {bad_args}, got {p_bad.returncode}, stderr={p_bad.stderr}"
        assert p_bad.stdout.strip() == ""
        assert "Traceback" not in p_bad.stderr
        assert "error:" in p_bad.stderr

    pkg_ver = _read_pyproject_version()
    mcp_reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {
                    "target": f"{probe_py}:BannerMLP",
                    "input_spec": "2,64,64",
                    "eval_mode": False,
                    "include_backward": True,
                    "recompute_policy": "auto",
                    "memory_budget_mb": 1.0,
                    "emit_tensorlean": True,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "proofline_advise",
                "arguments": {"target": qs_tx, "input_spec": "1,128,512", "include_backward": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "include_backward": "false"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "include_backward": None},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "recompute_policy": "unknown"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "memory_budget_mb": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "memory_budget_mb": 0},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "memory_budget_mb": None},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "proofline_advise",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "include_backward": "true"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "proofline_advise",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "unknown_extra": 1},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "proofline_advise",
                "arguments": {"target": "missing.gguf", "include_backward": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "proofline_advise",
                "arguments": {"target": qs_mlp},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "proofline_advise",
                "arguments": {"target": "Audit.GGUF", "input_spec": None},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "recompute_policy": "store_all"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_mlp, "input_spec": "1,64,512", "memory_budget_mb": 10.0},
            },
        },
    ]
    p_mcp = subprocess.run(
        py + ["mcp"],
        input="\n".join(json.dumps(m, allow_nan=False) for m in mcp_reqs) + "\n",
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "BWD-BANNER-STDOUT-GUARD" not in p_mcp.stdout
    assert "BWD-BANNER-STDOUT-GUARD" in p_mcp.stderr
    resps = {r["id"]: r for r in (_strict_json_loads(ln) for ln in p_mcp.stdout.splitlines() if ln.strip())}
    assert resps[1]["result"]["serverInfo"]["version"] == pkg_ver

    tools = {t["name"]: t for t in resps[2]["result"]["tools"]}
    assert len(tools) == 14
    bp_props = tools["proofline_blueprint"]["inputSchema"]["properties"]
    assert bp_props["recompute_policy"]["enum"] == ["auto", "store_all", "recompute_cheap"]
    assert bp_props["memory_budget_mb"]["exclusiveMinimum"] == 0.0
    assert "include_backward" in bp_props
    assert tools["proofline_advise"]["inputSchema"]["additionalProperties"] is False
    assert "include_backward" in tools["proofline_advise"]["inputSchema"]["properties"]

    assert resps[3]["result"]["isError"] is False
    r3 = _strict_json_loads(resps[3]["result"]["content"][0]["text"])
    assert r3["training_step_summary"]["all_kernels_acyclic"] is True
    assert len(r3["backward_kernels"]) >= 2

    assert resps[4]["result"]["isError"] is False
    r4 = _strict_json_loads(resps[4]["result"]["content"][0]["text"])
    assert r4["include_backward"] is True
    assert "backward_summary" in r4

    for bad_id in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17):
        assert resps[bad_id]["result"]["isError"] is True
        assert "ValueError" in resps[bad_id]["result"]["content"][0]["text"]


def test_round2_math_and_cli_mcp_regressions(tmp_path: Path) -> None:
    from proofline.advisor import advise_torch_graph
    from proofline.calibrate import load_profile, save_profile
    from proofline.cli import _instantiate_model
    from proofline.devices import GPU
    from proofline.ecosystem import format_profile_submission
    from proofline.fusion_blueprint import _verify_joint_graph_acyclic, plan_fusion_blueprint
    from proofline.ptx_verify import emit_tensorlean_spec

    # 1. Explicit B_replay_* kernels for cuBLAS under tight budget & multi-consumer remat closure
    class _ThreeLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(64, 64, bias=False)
            self.b = nn.Linear(64, 64, bias=False)
            self.c = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.sin(self.a(x))
            return self.b(y) + self.c(y.square())

    bp_3l_tight = plan_fusion_blueprint(
        _ThreeLin(), (16, 64), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True, recompute_policy="auto", memory_budget_mb=1e-12
    )
    replay_k = [bk for bk in bp_3l_tight["backward_kernels"] if bk["bwd_role"] == "remat"]
    assert any(bk["kernel_id"] == "B_replay_t0" and bk["backend"] == "cublas" and any("W_K1" in i for i in bk["inputs"]) for bk in replay_k)
    assert bp_3l_tight["training_step_summary"]["all_kernels_acyclic"] is True
    assert "B_replay_t0 -> B_replay_t1 (t0)" in bp_3l_tight["d2k_agent_prompt"]
    assert "B_replay_t1 -> B_K3_dw (t1)" in bp_3l_tight["d2k_agent_prompt"]

    # 2. Mixed detach (t.sin(), t.detach() @ x.T) emits 0 ghost cotangent edges
    class _MixedDetach(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t = self.l(x)
            return t.sin(), t.detach() @ x.T

    bp_md = plan_fusion_blueprint(_MixedDetach(), (32, 32), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    b_k3 = next(bk for bk in bp_md["backward_kernels"] if bk["kernel_id"] == "B_K3_dx")
    assert b_k3["outputs"] == ["d_x1"]
    assert not any(e["src_kernel"] == "B_K3_dx" for e in bp_md["bwd_cut_edges"])
    assert all(e["fan_in_count"] == 1 for e in bp_md["bwd_cut_edges"])

    # 3. Fused dual frozen-W bias-only Linear emits separate dBias_0 and dBias_1 outputs
    class _DualBiasLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(4, 3, bias=True)
            self.b = nn.Linear(4, 3, bias=True)
            self.a.weight.requires_grad_(False)
            self.b.weight.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x) + self.b(x)

    bp_db = plan_fusion_blueprint(_DualBiasLin(), (2, 4), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    db_dw = next(bk for bk in bp_db["backward_kernels"] if bk["bwd_role"] == "dw")
    assert db_dw["op_names"] == ["bias_grad_sum"]
    assert db_dw["outputs"] == ["dBias_0 [3] (6 B)", "dBias_1 [3] (6 B)"]

    # 4. Eval-mode BatchNorm binds running_var / running_mean; where+index_select binds buffers; p**x binds p & x
    class _EvalBN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(4, affine=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.bn(x))

    bp_ebn = plan_fusion_blueprint(_EvalBN(), (4, 4), "rtx5090_measured", dtype="fp32", eval_mode=True, include_backward=True)
    assert any(any("bn_running_var" in inp for inp in bk["inputs"]) for bk in bp_ebn["backward_kernels"])

    class _BaseParamExp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.tensor(2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.p ** x

    bp_px = plan_fusion_blueprint(_BaseParamExp(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    assert any(sa["tensor_id"] == "x" and sa["decision"] == "save_to_hbm" for sa in bp_px["saved_activations"])

    class _SigmoidSq(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(x).square()

    bp_sig = plan_fusion_blueprint(_SigmoidSq(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True, recompute_policy="store_all")
    assert not any(sa["tensor_id"] == "x" for sa in bp_sig["saved_activations"])

    # 5. Attention: Q/K/V transforms stay saved; broadcast float mask emits triton_mask_grad_reduce; forward FA raw_regs > 255 infeasible
    class _TransformSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q.sin(), k.cos(), v.tanh())

    bp_tsdpa = plan_fusion_blueprint(
        _TransformSDPA(),
        (torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
        recompute_policy="recompute_cheap",
    )
    assert all(sa["decision"] != "recompute_in_bwd" for sa in bp_tsdpa["saved_activations"] if sa["tensor_id"] in ("t0", "t1", "t2"))

    class _BcastMaskSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)

    m_bc = torch.empty(1, 1, 1, 64, dtype=torch.bfloat16, requires_grad=True)
    bp_bc = plan_fusion_blueprint(
        _BcastMaskSDPA(),
        (torch.empty(2, 4, 64, 32), torch.empty(2, 4, 64, 32), torch.empty(2, 4, 64, 32), m_bc),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert any(bk["backend"] == "triton_mask_grad_reduce" for bk in bp_bc["backward_kernels"])

    class _PlainSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    bp_fwd_reg = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 32, 1024), torch.empty(1, 1, 32, 1024), torch.empty(1, 1, 32, 1024)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert bp_fwd_reg["status"] == "infeasible"
    assert bp_fwd_reg["kernels"][0]["infeasible"] is True
    assert bp_fwd_reg["kernels"][0]["est_regs_per_thread"] > 255
    assert bp_fwd_reg["est_speedup_x"] == 0.0
    assert bp_fwd_reg["training_step_summary"]["est_step_speedup_x"] == 0.0

    # 6. Conv3d dW exact D_out reduction_len, rolled DWConv->ReLU gated cotangent, and strict graph validation
    class _Conv3dMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv3d(2, 3, 3, padding=1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x)

    bp_c3 = plan_fusion_blueprint(_Conv3dMod(), (1, 2, 5, 5, 5), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    c3_dw = next(bk for bk in bp_c3["backward_kernels"] if bk["bwd_role"] == "dw")
    assert c3_dw["fp_error_bound"]["reduction_len"] == 125
    assert c3_dw["fp_error_bound"]["hi"] == 4500.0

    class _RolledDW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for _ in range(3):
                h = F.relu(self.dw(h))
            return h

    bp_rdw = plan_fusion_blueprint(_RolledDW(), (1, 8, 32, 32), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    rdw_dw = next(bk for bk in bp_rdw["backward_kernels"] if bk["bwd_role"] == "dw")
    assert rdw_dw["tile_config"]["rolled_cotangent_steps"] == 3
    assert rdw_dw["tile_config"]["rolled_cotangent_gated"] is True

    assert _verify_joint_graph_acyclic([{"kernel_id": "INPUT"}], [], [], [], []) is False
    assert _verify_joint_graph_acyclic([{"kernel_id": "K1", "outputs": ["t0"]}], [], [], [], [{"src_kernel": "K1", "dst_kernel": "K1", "tensor_id": "never_written"}]) is False

    # 7. Advisor UnusedLin dw_work_share == 0.0; trace_error Lean forwardSpecs/backwardSpecs
    class _UnusedLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.l(x)
            return x

    adv_ul = advise_torch_graph(_UnusedLin(), (4, 64), dtype="bf16", include_backward=True)
    assert adv_ul["backward_summary"]["n_bwd_kernels"] == 0
    assert adv_ul["backward_summary"]["dw_work_share"] == 0.0

    tl_err = emit_tensorlean_spec({"status": "trace_error", "model": "Boom", "dtype": "bf16", "device": "rtx5090_measured", "kernels": [], "backward_kernels": [], "training_step_summary": None})
    assert "def forwardSpecs" in tl_err and "def backwardSpecs" in tl_err

    # 8. CPU factory fallback & strict profile save/load/submit rejection on non-finite F
    fb_py = tmp_path / "cpu_fallback_probe.py"
    fb_py.write_text(
        "import torch, torch.nn as nn\n"
        "def make_cpu_only():\n"
        "    if torch.empty(()).is_meta:\n"
        "        raise ValueError('CPU initialization required')\n"
        "    return nn.Identity()\n",
        encoding="utf-8",
    )
    _lbl, mod_fb = _instantiate_model(f"{fb_py}:make_cpu_only", meta_init=True)
    assert isinstance(mod_fb, nn.Identity)

    bad_inf_gpu = GPU("BadInf", F=float("inf"), BW=1e12, t=1e-6)
    bad_out = tmp_path / "bad_profile.json"
    with pytest.raises(ValueError):
        save_profile(bad_inf_gpu, 0.0, str(bad_out))
    assert not bad_out.exists()

    nan_prof = tmp_path / "nan_profile.json"
    nan_prof.write_text('{"device_name": "X", "F": NaN, "BW": 1e12, "tau_eager": 1e-6}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(str(nan_prof))
    with pytest.raises(ValueError):
        format_profile_submission(str(nan_prof))


def test_round3_math_and_cli_mcp_regressions(tmp_path: Path) -> None:
    import copy
    from proofline.advisor import advise_torch_graph
    from proofline.calibrate import load_profile, save_profile
    from proofline.devices import GPU
    from proofline.ecosystem import format_profile_submission
    from proofline.fusion_blueprint import _verify_joint_graph_acyclic, plan_fusion_blueprint
    from proofline.lean_utils import find_lean_bin
    from proofline.mcp_server import handle_mcp_message

    # 1. Single-step DWConv + ReLU: B_K1_dx & B_K1_dw_reduce serialized via gated d_t0 edge
    class _SingleDWReLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.dw(x))

    bp_sdw = plan_fusion_blueprint(_SingleDWReLU(), (1, 4, 64, 64), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    bk_dx = next(bk for bk in bp_sdw["backward_kernels"] if bk["kernel_id"] == "B_K1_dx")
    bk_dw = next(bk for bk in bp_sdw["backward_kernels"] if bk["kernel_id"] == "B_K1_dw_reduce")
    assert bk_dx["overlappable_with"] is None
    assert bk_dx["tile_config"]["rolled_cotangent_steps"] == 1
    assert bk_dx["tile_config"]["rolled_cotangent_gated"] is True
    assert bk_dx["tile_config"]["gated_dw_cotangent_ids"] == ["d_t0"]
    assert bk_dw["overlappable_with"] is None
    assert bk_dw["inputs"] == ["d_t0 [1,4,32,32] (8.2 KB)", "x (32.8 KB)"]
    assert any(
        e["src_kernel"] == "B_K1_dx" and e["dst_kernel"] == "B_K1_dw_reduce" and e["tensor_id"] == "d_t0" and e["bytes"] == 8192
        for e in bp_sdw["bwd_cut_edges"]
    )

    # 2. 3-Linear tight-budget remat: standalone triton_remat replay kernels & exact read-once bytes (512 B)
    class _ThreeLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(8, 8, bias=False)
            self.l2 = nn.Linear(8, 8, bias=False)
            self.l3 = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l3(self.l2(self.l1(x).relu()).relu())

    bp_3l = plan_fusion_blueprint(
        _ThreeLin(),
        (4, 8),
        "rtx5090_measured",
        dtype="fp32",
        eval_mode=False,
        include_backward=True,
        recompute_policy="recompute_cheap",
    )
    bwd_by_id = {bk["kernel_id"]: bk for bk in bp_3l["backward_kernels"]}
    assert bwd_by_id["B_replay_t1"]["backend"] == "triton_remat" and bwd_by_id["B_replay_t1"]["bwd_role"] == "remat"
    assert bwd_by_id["B_replay_t3"]["backend"] == "triton_remat" and bwd_by_id["B_replay_t3"]["bwd_role"] == "remat"
    assert bwd_by_id["B_K5_dw"]["inputs"] == ["d_t4", "t3 (128 B)"]
    assert bwd_by_id["B_K5_dw"]["hbm_bytes_fused"] == 512.0
    assert "on the fly" not in bp_3l["d2k_agent_prompt"]
    assert "B_replay_t1" in bp_3l["d2k_agent_prompt"]

    # 3. Scalar pow (reduction_len=8) & 2D FFT irfft2 adjoint (reduction_len=2)
    class _PowMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.tensor(2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x ** self.p

    bp_pow = plan_fusion_blueprint(_PowMod(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    pow_dw = next(bk for bk in bp_pow["backward_kernels"] if bk["bwd_role"] == "dw")
    assert pow_dw["tile_config"]["reduction_len"] == 8
    assert pow_dw["fp_error_bound"]["reduction_len"] == 8

    class _FFT2Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3, 3, dtype=torch.complex64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.fft.irfft2(torch.fft.rfft2(x.float()) * self.w, s=x.shape[-2:])

    bp_fft2 = plan_fusion_blueprint(_FFT2Mod(), (2, 3, 5), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True)
    fft2_dw = next(bk for bk in bp_fft2["backward_kernels"] if bk["bwd_role"] == "dw")
    assert fft2_dw["tile_config"]["reduction_len"] == 2
    assert fft2_dw["fp_error_bound"]["reduction_len"] == 2

    # 4. Packed QKV split consumer edge bytes (dq_reduce=65536 + bwd=131072 == 196608)
    class _SinQKVPacked(nn.Module):
        def forward(self, qkv: torch.Tensor) -> torch.Tensor:
            return flash_attn_qkvpacked_func(qkv.sin(), causal=True)

    bp_qkv = plan_fusion_blueprint(_SinQKVPacked(), (1, 512, 3, 2, 32), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    dx_edges = [e for e in bp_qkv["bwd_cut_edges"] if e["dst_kernel"] == "B_K1_dx" and e["tensor_id"] == "d_t0"]
    assert {(e["src_kernel"], e["bytes"]) for e in dx_edges} == {("B_K2_dq_reduce", 65536), ("B_K2_bwd", 131072)}
    assert sum(e["bytes"] for e in dx_edges) == 196608

    # 5. Strict FA backward cotangent ID validation in _verify_joint_graph_acyclic
    class _TransformSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q.sin(), k.cos(), v.tanh())

    bp_tsdpa = plan_fusion_blueprint(
        _TransformSDPA(),
        (torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32), torch.empty(1, 2, 32, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    assert _verify_joint_graph_acyclic(
        bp_tsdpa["kernels"], bp_tsdpa["backward_kernels"], bp_tsdpa["cut_edges"], bp_tsdpa["saved_activations"], bp_tsdpa["bwd_cut_edges"]
    ) is True
    bad_edges = copy.deepcopy(bp_tsdpa["bwd_cut_edges"])
    for e in bad_edges:
        if e["src_kernel"] == "B_K2_bwd":
            e["tensor_id"] = "d_never_written"
            break
    assert _verify_joint_graph_acyclic(
        bp_tsdpa["kernels"], bp_tsdpa["backward_kernels"], bp_tsdpa["cut_edges"], bp_tsdpa["saved_activations"], bad_edges
    ) is False

    # 6. Advisor consistent joint waterfall denominator
    adv_nsi = advise_torch_graph(_NSIStyleMultiBranchBlock(64), (2, 64, 128, 128), dtype="bf16", include_backward=True)
    denom = adv_nsi["backward_summary"]["waterfall_headroom_denom_us"]
    assert denom > 0.0
    for pr in adv_nsi["prescriptions"]:
        expected_pct = round(min(100.0, 100.0 * pr["saved_us"] / denom), 1)
        assert abs(pr["share_of_headroom_pct"] - expected_pct) <= 0.11

    # 7. Tuple input_requires_grad & trace_error Lean forwardSpecs/backwardSpecs compilation
    class _CondGrad(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x.sin() if x.requires_grad else y.cos()

    bp_cg = plan_fusion_blueprint(
        _CondGrad(),
        ((2, 4), (2, 4)),
        "rtx5090_measured",
        dtype="fp32",
        eval_mode=False,
        include_backward=True,
        input_requires_grad=(True, False),
    )
    assert [op for k in bp_cg["kernels"] for op in k["op_names"]] == ["sin"]
    assert [bk["outputs"] for bk in bp_cg["backward_kernels"]] == [["d_x"]]

    bp_cg2 = plan_fusion_blueprint(
        _CondGrad(),
        ((2, 4), (2, 4)),
        "rtx5090_measured",
        dtype="fp32",
        eval_mode=False,
        include_backward=True,
        input_requires_grad=(False, True),
    )
    assert [op for k in bp_cg2["kernels"] for op in k["op_names"]] == ["cos"]
    assert [bk["outputs"] for bk in bp_cg2["backward_kernels"]] == [["d_x"]]

    with pytest.raises(ValueError):
        plan_fusion_blueprint(_CondGrad(), ((2, 4), (2, 4)), "rtx5090_measured", dtype="fp32", include_backward=True, input_requires_grad=(1, True))

    class _BoomM(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

    bp_boom = plan_fusion_blueprint(
        _BoomM(), (2, 4), "rtx5090_measured", dtype="fp32", eval_mode=False, include_backward=True, emit_tensorlean=True
    )
    assert bp_boom["status"] == "trace_error"
    assert isinstance(bp_boom["tensorlean_spec"], str) and bp_boom["tensorlean_spec"]
    assert "def forwardSpecs" in bp_boom["tensorlean_spec"]
    assert "def backwardSpecs" in bp_boom["tensorlean_spec"]
    lean_bin = find_lean_bin()
    if lean_bin:
        boom_lean = tmp_path / "BoomTraceError.lean"
        boom_lean.write_text(bp_boom["tensorlean_spec"], encoding="utf-8")
        proc_lean = subprocess.run([lean_bin, "-DwarningAsError=true", str(boom_lean)], capture_output=True, text=True, timeout=60)
        assert proc_lean.returncode == 0, proc_lean.stderr

    # 8. Legacy GPU(F, BW, t) save/load, explicit timing null rejection, MCP recompute_policy conditioning, CLI preset dir shadow
    ok_p = tmp_path / "ok_legacy.json"
    save_profile(GPU("legacy", 1e12, 1e11, 1e-6), 0.0, str(ok_p))
    gpu_loaded, _, _ = load_profile(str(ok_p))
    assert gpu_loaded.t == 1e-6

    for bad_idx, bad_payload in enumerate(
        (
            {"device_name": "X", "F": 1e12, "BW": 1e11, "t": None, "tau_eager": 1e-6},
            {"device_name": "X", "F": 1e12, "BW": 1e11, "t": 1e-6, "tau_eager": None},
            {"device_name": "X", "F": 1e12, "BW": 1e11, "t": 1e-6, "tau_graph": None},
        )
    ):
        null_p = tmp_path / f"null_prof_{bad_idx}.json"
        null_p.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_profile(str(null_p))
        with pytest.raises(ValueError):
            format_profile_submission(str(null_p))

    mcp_omit = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": "torch.nn:Linear(8, 8)", "input_spec": "2,8"},
            },
        }
    )
    assert mcp_omit is not None and not mcp_omit["result"].get("isError", False)

    mcp_bad = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": "torch.nn:Linear(8, 8)", "input_spec": "2,8", "recompute_policy": "auto"},
            },
        }
    )
    assert mcp_bad is not None and mcp_bad["result"].get("isError") is True
    assert "recompute_policy" in mcp_bad["result"]["content"][0]["text"]

    (tmp_path / "LLAMA3-8B").mkdir()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p_preset_dir = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", "check", "LLAMA3-8B", "--advise", "--backward"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_preset_dir.returncode == 2
    assert p_preset_dir.stdout.strip() == ""
    assert "error:" in p_preset_dir.stderr

    # 9. Round-4 FA reducer cotangent ownership, blank tensor_id rejection, and detached-x DWConv+ReLU gate bytes
    class _RawQTransformKVSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k.cos(), v.tanh())

    bp_qraw = plan_fusion_blueprint(
        _RawQTransformKVSDPA(),
        (torch.empty(1, 2, 512, 32), torch.empty(1, 2, 512, 32), torch.empty(1, 2, 512, 32)),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
    )
    dq_red_raw = next(bk for bk in bp_qraw["backward_kernels"] if bk["kernel_id"] == "B_K2_dq_reduce")
    assert dq_red_raw["tile_config"]["emitted_cotangent_tids"] == []
    assert _verify_joint_graph_acyclic(
        bp_qraw["kernels"], bp_qraw["backward_kernels"], bp_qraw["cut_edges"], bp_qraw["saved_activations"], bp_qraw["bwd_cut_edges"]
    ) is True
    mut_qraw_edges = copy.deepcopy(bp_qraw["bwd_cut_edges"])
    assert any(e["tensor_id"] == "d_t1" for e in mut_qraw_edges)
    for e in mut_qraw_edges:
        if e["tensor_id"] == "d_t1":
            e["src_kernel"] = "B_K2_dq_reduce"
    assert _verify_joint_graph_acyclic(
        bp_qraw["kernels"], bp_qraw["backward_kernels"], bp_qraw["cut_edges"], bp_qraw["saved_activations"], mut_qraw_edges
    ) is False
    bwd_popped = copy.deepcopy(bp_qraw["backward_kernels"])
    for bk in bwd_popped:
        if bk["kernel_id"] == "B_K2_dq_reduce":
            bk["tile_config"].pop("emitted_cotangent_tids", None)
    assert _verify_joint_graph_acyclic(
        bp_qraw["kernels"], bwd_popped, bp_qraw["cut_edges"], bp_qraw["saved_activations"], mut_qraw_edges
    ) is False

    for bad_tid in (None, "", "   "):
        bad_fwd_edges = copy.deepcopy(bp_tsdpa["cut_edges"])
        bad_fwd_edges[0]["tensor_id"] = bad_tid
        assert _verify_joint_graph_acyclic(
            bp_tsdpa["kernels"], bp_tsdpa["backward_kernels"], bad_fwd_edges, bp_tsdpa["saved_activations"], bp_tsdpa["bwd_cut_edges"]
        ) is False
        bad_bwd_edges = copy.deepcopy(bp_tsdpa["bwd_cut_edges"])
        bad_bwd_edges[0]["tensor_id"] = bad_tid
        assert _verify_joint_graph_acyclic(
            bp_tsdpa["kernels"], bp_tsdpa["backward_kernels"], bp_tsdpa["cut_edges"], bp_tsdpa["saved_activations"], bad_bwd_edges
        ) is False
        input_sa_idxs = [i for i, sa in enumerate(bp_tsdpa["saved_activations"]) if sa.get("producer_kernel") == "INPUT"]
        assert input_sa_idxs
        for sa_idx in input_sa_idxs:
            bad_saved = copy.deepcopy(bp_tsdpa["saved_activations"])
            bad_saved[sa_idx]["tensor_id"] = bad_tid
            assert _verify_joint_graph_acyclic(
                bp_tsdpa["kernels"], bp_tsdpa["backward_kernels"], bp_tsdpa["cut_edges"], bad_saved, bp_tsdpa["bwd_cut_edges"]
            ) is False
        bad_remat_sa = copy.deepcopy(bp_tsdpa["saved_activations"])
        bad_remat_sa[0]["decision"] = "recompute_in_bwd"
        bad_remat_sa[0]["tensor_id"] = bad_tid
        assert _verify_joint_graph_acyclic(
            bp_tsdpa["kernels"], bp_tsdpa["backward_kernels"], bp_tsdpa["cut_edges"], bad_remat_sa, bp_tsdpa["bwd_cut_edges"]
        ) is False

    class _DetDWReLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.dw(x.detach()))

    bp_det_dw = plan_fusion_blueprint(_DetDWReLU(), (1, 4, 64, 64), "rtx5090_measured", dtype="bf16", eval_mode=False, include_backward=True)
    bk_det_dx = next(bk for bk in bp_det_dw["backward_kernels"] if bk["kernel_id"] == "B_K1_dx")
    assert not any("W (" in inp for inp in bk_det_dx["inputs"])
    assert bk_det_dx["hbm_bytes_fused"] == 24576.0
    assert "followed by serialized `dW` handoff kernels." in bp_det_dw["d2k_agent_prompt"]
    assert "overlapped with parallel-stream" not in bp_det_dw["d2k_agent_prompt"]

