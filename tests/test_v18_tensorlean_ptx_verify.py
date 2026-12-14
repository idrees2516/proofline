"""Comprehensive tests for Proofline v1.8.0 TensorLean-inspired PTX/Triton verification, Z3 witnesses, FP bounds, semiring invariants, CLI, and MCP."""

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


def _wrap_ptx(
    body: str,
    *,
    version: str = "8.5",
    target: str = "sm_90a",
    shared: str = "",
    regs: str = "",
    reqntid: str | None = None,
) -> str:
    nt_dir = f".reqntid {reqntid}\n" if reqntid else ""
    return (
        f".version {version}\n"
        f".target {target}\n"
        ".address_size 64\n"
        ".visible .entry test_kern(\n"
        "    .param .u64 p_in,\n"
        "    .param .u64 p_out,\n"
        "    .param .s32 p_n,\n"
        "    .param .s32 p_stride,\n"
        "    .param .u64 tma_desc\n"
        ")\n"
        f"{nt_dir}{{\n"
        f"{shared}\n"
        "    .reg .pred %p<16>;\n"
        "    .reg .b32 %r<32>;\n"
        "    .reg .b64 %rd<16>;\n"
        "    .reg .f32 %f<16>;\n"
        f"{regs}\n"
        f"{body}\n"
        "    ret;\n"
        "}\n"
    )


def test_version_and_public_exports() -> None:
    import proofline

    pkg_ver = _read_pyproject_version()
    assert tuple(int(x) for x in pkg_ver.split(".")[:2]) >= (1, 8)
    assert proofline.__version__ == pkg_ver
    expected = (
        "parse_ptx_kernels",
        "verify_ptx_kernel",
        "verify_triton_kernel",
        "infer_fp_error_bound",
        "emit_tensorlean_spec",
        "run_tensorlean_bridge",
    )
    for sym in expected:
        assert sym in proofline.__all__
        assert hasattr(proofline, sym)


def test_all_11_ptx_hb_sync_race_deadlock_classes_and_positive_controls() -> None:
    from proofline.ptx_verify import parse_ptx_kernels, verify_ptx_kernel

    shared_mbar = ".shared .align 8 .b64 mbar;\n.shared .align 16 .b8 smem[4096];\n"

    # 1. PTX-MBAR-INIT: unguarded init & re-init without inval vs clean leader-guarded init
    bug_mbar = _wrap_ptx(
        "    mbarrier.init.shared.b64 [mbar], 128;\n"
        "    mbarrier.init.shared.b64 [mbar], 128;",
        shared=shared_mbar,
    )
    r_mbar = verify_ptx_kernel(bug_mbar, use_z3=False)
    assert r_mbar["status"] == "fail"
    assert any(f["code"] == "PTX-MBAR-INIT" and f["severity"] == "high" for f in r_mbar["findings"])

    clean_mbar = _wrap_ptx(
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 128;\n"
        "    bar.sync 0;",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    r_clean_mbar = verify_ptx_kernel(clean_mbar, use_z3=False)
    assert r_clean_mbar["status"] == "pass" and r_clean_mbar["summary"]["n_high"] == 0

    # Omitting .reqntid exposes 1D launch assumption as PTX-MBAR-LAUNCH-ASSUMPTION (inconclusive, n_high=0)
    assume_mbar = _wrap_ptx(
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 128;\n"
        "    bar.sync 0;",
        shared=shared_mbar,
    )
    r_assume = verify_ptx_kernel(assume_mbar, use_z3=False)
    assert r_assume["status"] == "inconclusive" and r_assume["summary"]["n_high"] == 0
    assert any(f["code"] == "PTX-MBAR-LAUNCH-ASSUMPTION" for f in r_assume["findings"])

    # 2. PTX-FENCE-PROXY: st.shared -> wgmma without fence.proxy.async vs clean fenced
    bug_fence = _wrap_ptx(
        "    st.shared.b32 [smem], 0;\n"
        "    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd0, %rd1, 1, 1, 1, 0, 0;\n"
        "    wgmma.commit_group.sync.aligned;\n"
        "    wgmma.wait_group.sync.aligned 0;",
        shared=shared_mbar,
    )
    assert any(f["code"] == "PTX-FENCE-PROXY" for f in verify_ptx_kernel(bug_fence, use_z3=False)["findings"])

    clean_fence = _wrap_ptx(
        "    st.shared.b32 [smem], 0;\n"
        "    fence.proxy.async.shared::cta;\n"
        "    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd0, %rd1, 1, 1, 1, 0, 0;\n"
        "    wgmma.commit_group.sync.aligned;\n"
        "    wgmma.wait_group.sync.aligned 0;",
        shared=shared_mbar,
    )
    r_clean_fence = verify_ptx_kernel(clean_fence, use_z3=False)
    assert r_clean_fence["status"] == "pass" and r_clean_fence["summary"]["n_high"] == 0

    # 3. PTX-TCGEN05-WAIT: tcgen05.ld / tcgen05.st without wait::ld / wait::st vs clean (.version 8.7 sm_100a)
    bug_tc_ld = _wrap_ptx(
        "    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r0}, [%r1];\n"
        "    bar.sync 0;",
        version="8.7",
        target="sm_100a",
    )
    assert any(f["code"] == "PTX-TCGEN05-WAIT" for f in verify_ptx_kernel(bug_tc_ld, use_z3=False)["findings"])

    bug_tc_st = _wrap_ptx(
        "    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r1], {%r0};\n"
        "    bar.sync 0;",
        version="8.7",
        target="sm_100a",
    )
    assert any(f["code"] == "PTX-TCGEN05-WAIT" for f in verify_ptx_kernel(bug_tc_st, use_z3=False)["findings"])

    clean_tc = _wrap_ptx(
        "    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r0}, [%r1];\n"
        "    tcgen05.wait::ld.sync.aligned;\n"
        "    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r1], {%r0};\n"
        "    tcgen05.wait::st.sync.aligned;\n"
        "    bar.sync 0;",
        version="8.7",
        target="sm_100a",
    )
    assert verify_ptx_kernel(clean_tc, use_z3=False)["summary"]["n_high"] == 0

    # 4. PTX-WGMMA-WAIT: consuming %f0 before commit_group + wait_group vs clean (.m64n8k16 4-reg + scale imms)
    bug_wgmma = _wrap_ptx(
        "    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd0, %rd1, 1, 1, 1, 0, 0;\n"
        "    add.f32 %f4, %f0, %f1;"
    )
    assert any(f["code"] == "PTX-WGMMA-WAIT" for f in verify_ptx_kernel(bug_wgmma, use_z3=False)["findings"])

    clean_wgmma = _wrap_ptx(
        "    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd0, %rd1, 1, 1, 1, 0, 0;\n"
        "    wgmma.commit_group.sync.aligned;\n"
        "    wgmma.wait_group.sync.aligned 0;\n"
        "    add.f32 %f4, %f0, %f1;"
    )
    assert verify_ptx_kernel(clean_wgmma, use_z3=False)["summary"]["n_high"] == 0

    # 5. PTX-CLUSTER-NESTED: double barrier.cluster.arrive before wait vs clean
    bug_cluster = _wrap_ptx(
        "    barrier.cluster.arrive.aligned;\n"
        "    barrier.cluster.arrive.aligned;\n"
        "    barrier.cluster.wait.aligned;"
    )
    assert any(f["code"] == "PTX-CLUSTER-NESTED" for f in verify_ptx_kernel(bug_cluster, use_z3=False)["findings"])

    clean_cluster = _wrap_ptx(
        "    barrier.cluster.arrive.aligned;\n"
        "    barrier.cluster.wait.aligned;\n"
        "    barrier.cluster.arrive.aligned;\n"
        "    barrier.cluster.wait.aligned;"
    )
    assert verify_ptx_kernel(clean_cluster, use_z3=False)["summary"]["n_high"] == 0

    # 6. PTX-BAR-DIVERGENT: divergent tid < 16 bar.sync & unbalanced warp-spec bar.sync vs clean
    bug_bar_div = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.lt.u32 %p0, %r0, 16;\n"
        "    @%p0 bar.sync 0;"
    )
    assert any(f["code"] == "PTX-BAR-DIVERGENT" for f in verify_ptx_kernel(bug_bar_div, use_z3=False)["findings"])

    bug_bar_unbal = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.lt.u32 %p0, %r0, 32;\n"
        "    @%p0 bra L_W0;\n"
        "    bar.sync 0;\n"
        "    bra L_END;\n"
        "L_W0:\n"
        "    add.u32 %r1, %r0, 1;\n"
        "L_END:"
    )
    assert any(f["code"] == "PTX-BAR-DIVERGENT" for f in verify_ptx_kernel(bug_bar_unbal, use_z3=False)["findings"])

    clean_bar = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.lt.u32 %p0, %r0, 32;\n"
        "    @%p0 bra L_W0;\n"
        "    bar.sync 0;\n"
        "    bra L_END;\n"
        "L_W0:\n"
        "    bar.sync 0;\n"
        "L_END:"
    )
    assert verify_ptx_kernel(clean_bar, use_z3=False)["summary"]["n_high"] == 0

    # 7. PTX-STBULK-SYNC: st.bulk -> ld.shared without barrier/fence vs clean (.version 8.7 sm_100a)
    bug_stbulk = _wrap_ptx(
        "    st.bulk.weak.shared::cta [smem], 128, 0;\n"
        "    ld.shared.b32 %r1, [smem];",
        version="8.7",
        target="sm_100a",
        shared=shared_mbar,
    )
    assert any(f["code"] == "PTX-STBULK-SYNC" for f in verify_ptx_kernel(bug_stbulk, use_z3=False)["findings"])

    clean_stbulk = _wrap_ptx(
        "    mov.u32 %r2, smem;\n"
        "    st.bulk.weak.shared::cta [%r2], 128, 0;\n"
        "    bar.sync 0;\n"
        "    ld.shared.b32 %r1, [smem];",
        version="8.7",
        target="sm_100a",
        shared=shared_mbar,
    )
    r_clean_sb = verify_ptx_kernel(clean_stbulk, use_z3=False)
    assert r_clean_sb["status"] == "pass" and r_clean_sb["summary"]["n_high"] == 0

    # 8. PTX-SMEM-RACE + Fig. 15 exemptions (same_value_store & commutative_atomic_reduction)
    bug_race = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    st.shared.b32 [smem], %r0;\n"
        "    ld.shared.b32 %r1, [smem];",
        shared=shared_mbar,
    )
    assert any(f["code"] == "PTX-SMEM-RACE" for f in verify_ptx_kernel(bug_race, use_z3=False)["findings"])

    exempt_same_val = _wrap_ptx(
        "    st.shared.b32 [smem], 0;\n"
        "    bar.sync 0;",
        shared=shared_mbar,
    )
    r_same = verify_ptx_kernel(exempt_same_val, use_z3=False)
    assert r_same["summary"]["n_high"] == 0
    assert any(e["pattern"] == "same_value_store" for e in r_same["kernels"][0]["exempted_unordered_patterns"])

    exempt_atom = _wrap_ptx(
        "    mov.u32 %r1, %tid.x;\n"
        "    atom.shared.add.u32 %r2, [smem], %r1;\n"
        "    atom.shared.add.u32 %r3, [smem], %r1;\n"
        "    bar.sync 0;",
        shared=shared_mbar,
    )
    r_atom = verify_ptx_kernel(exempt_atom, use_z3=False)
    assert r_atom["summary"]["n_high"] == 0
    assert any(e["pattern"] == "commutative_atomic_reduction" for e in r_atom["kernels"][0]["exempted_unordered_patterns"])

    # 9. PTX-WARP-ELECT-SYNC (FA3 Bug 3 Fig. 21) vs clean with bar.warp.sync
    bug_elect = _wrap_ptx(
        "    mov.u32 %r0, 0;\n"
        "    ld.param.u64 %rd8, [tma_desc];\n"
        "L_LOOP:\n"
        "    elect.sync %r1|%p0, 0xffffffff;\n"
        "L_WAIT:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_WAIT;\n"
        "    @%p0 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 4096;\n"
        "    @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem], [%rd8, {%r0, %r0}], [mbar];\n"
        "    add.s64 %rd0, %rd0, 1;\n"
        "    setp.lt.s64 %p2, %rd0, 4;\n"
        "    @%p2 bra L_LOOP;",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    assert any(f["code"] == "PTX-WARP-ELECT-SYNC" for f in verify_ptx_kernel(bug_elect, use_z3=False)["findings"])

    clean_elect = _wrap_ptx(
        "    mov.u32 %r0, 0;\n"
        "    ld.param.u64 %rd8, [tma_desc];\n"
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    mov.u32 %r4, 1;\n"
        "L_LOOP:\n"
        "    elect.sync %r1|%p0, 0xffffffff;\n"
        "L_WAIT:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], %r4;\n"
        "    @!%p1 bra L_WAIT;\n"
        "    bar.warp.sync 0xffffffff;\n"
        "    @%p0 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 4096;\n"
        "    @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem], [%rd8, {%r0, %r0}], [mbar];\n"
        "    add.s64 %rd0, %rd0, 1;\n"
        "    setp.lt.s64 %p2, %rd0, 4;\n"
        "    @%p2 bra L_LOOP;",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    r_clean_el = verify_ptx_kernel(clean_elect, use_z3=False)
    assert r_clean_el["summary"]["n_high"] == 0
    assert r_clean_el["status"] == "inconclusive"
    assert not any(f["code"] == "PTX-WARP-ELECT-SYNC" for f in r_clean_el["findings"])
    assert any(f["code"] == "PTX-TX-UNPROVED" for f in r_clean_el["findings"])

    # 10. PTX-DANGLING-TX (expect_tx without TMA load, expect_tx byte mismatch, and try_wait without producer)
    bug_dangling = _wrap_ptx(
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    elect.sync %r0|%p0, 0xffffffff;\n"
        "    @%p0 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 4096;",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(bug_dangling, use_z3=False)["findings"])

    bug_tx_mismatch = _wrap_ptx(
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    @%p3 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 32;\n"
        "    @%p3 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 16, [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(bug_tx_mismatch, use_z3=False)["findings"])

    clean_tx_1d = _wrap_ptx(
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    @%p3 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 4096;\n"
        "    @%p3 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 4096, [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    assert verify_ptx_kernel(clean_tx_1d, use_z3=False)["status"] == "pass"

    clean_tx = _wrap_ptx(
        "    ld.param.u64 %rd8, [tma_desc];\n"
        "    mov.u32 %r3, %tid.x;\n"
        "    setp.eq.u32 %p3, %r3, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    elect.sync %r0|%p0, 0xffffffff;\n"
        "    @%p0 mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 4096;\n"
        "    @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [smem], [%rd8, {%r0, %r0}], [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    r_clean_tx = verify_ptx_kernel(clean_tx, use_z3=False)
    assert r_clean_tx["status"] == "inconclusive" and r_clean_tx["summary"]["n_high"] == 0
    assert not any(f["code"] == "PTX-DANGLING-TX" for f in r_clean_tx["findings"])
    assert any(f["code"] == "PTX-TX-UNPROVED" for f in r_clean_tx["findings"])

    # 11. PTX-NODE-RANK-CYCLE (Bellman-Ford Fig. 10 cyclic wait vs init_parity=1 acyclic producer-consumer)
    shared_two_mb = ".shared .align 8 .b64 mbar_empty;\n.shared .align 8 .b64 mbar_full;\n"
    bug_cycle = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.lt.u32 %p0, %r0, 32;\n"
        "    @%p0 bra L_PROD;\n"
        "L_CONS_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar_full], 0;\n"
        "    @!%p1 bra L_CONS_W;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar_empty];\n"
        "    bra L_DONE;\n"
        "L_PROD:\n"
        "L_PROD_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p2, [mbar_empty], 0;\n"
        "    @!%p2 bra L_PROD_W;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar_full];\n"
        "L_DONE:",
        shared=shared_two_mb,
    )
    r_cyc = verify_ptx_kernel(bug_cycle, use_z3=False)
    assert any(f["code"] == "PTX-NODE-RANK-CYCLE" for f in r_cyc["findings"])
    assert r_cyc["kernels"][0]["hb_graph"]["acyclic"] is False
    assert r_cyc["kernels"][0]["hb_graph"]["node_ranks"] is None

    clean_acyclic = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p5, %r0, 0;\n"
        "    @%p5 mbarrier.init.shared.b64 [mbar_empty], 32;\n"
        "    @%p5 mbarrier.init.shared.b64 [mbar_full], 32;\n"
        "    bar.sync 0;\n"
        "    mov.u32 %r5, 1;\n"
        "    mov.u32 %r6, 0;\n"
        "    setp.lt.u32 %p0, %r0, 32;\n"
        "    @%p0 bra L_PROD;\n"
        "L_CONS_LOOP:\n"
        "L_CONS_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar_full], %r6;\n"
        "    @!%p1 bra L_CONS_W;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar_empty];\n"
        "    add.s64 %rd0, %rd0, 1;\n"
        "    setp.lt.s64 %p3, %rd0, 4;\n"
        "    @%p3 bra L_CONS_LOOP;\n"
        "    bra L_DONE;\n"
        "L_PROD:\n"
        "L_PROD_LOOP:\n"
        "L_PROD_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p2, [mbar_empty], %r5;\n"
        "    @!%p2 bra L_PROD_W;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar_full];\n"
        "    add.s64 %rd1, %rd1, 1;\n"
        "    setp.lt.s64 %p4, %rd1, 4;\n"
        "    @%p4 bra L_PROD_LOOP;\n"
        "L_DONE:",
        shared=shared_two_mb,
        reqntid="128, 1, 1",
    )
    r_acyc = verify_ptx_kernel(clean_acyclic, use_z3=False)
    assert r_acyc["status"] == "pass" and r_acyc["findings"] == []
    assert r_acyc["kernels"][0]["hb_graph"]["acyclic"] is True
    assert isinstance(r_acyc["kernels"][0]["hb_graph"]["node_ranks"], dict)

    # Round-3 PTX checks: .file "a;b.cu" inline header, ABBA barrier deadlock, 2-phase barrier passes
    ptx_quoted_file_inline = (
        '.version 8.5\n.target sm_90a\n.file 1 "a;b.cu" .visible .entry bad() '
        "{ .reg .b32 %r0; mov.u32 %r0, %tid.x; st.shared.b32 [0], %r0; ret; }\n"
    )
    assert verify_ptx_kernel(ptx_quoted_file_inline, use_z3=False)["summary"]["n_kernels"] == 1

    ptx_abba = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.lt.u32 %p0, %r0, 32;\n"
        "    @%p0 bra L_A;\n"
        "    bar.sync 1;\n"
        "    bar.sync 0;\n"
        "    bra L_E;\n"
        "L_A:\n"
        "    bar.sync 0;\n"
        "    bar.sync 1;\n"
        "L_E:"
    )
    assert any(f["code"] == "PTX-BAR-DIVERGENT" for f in verify_ptx_kernel(ptx_abba, use_z3=False)["findings"])

    ptx_two_phase = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 128;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar];\n"
        "W0:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra W0;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar];\n"
        "W1:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p2, [mbar], 1;\n"
        "    @!%p2 bra W1;",
        shared=shared_mbar,
        reqntid="128, 1, 1",
    )
    assert verify_ptx_kernel(ptx_two_phase, use_z3=False)["status"] == "pass"

    # Round-4 PTX checks: unfed/partial mbarrier waits, TX issuer multiplicity, distinct singletons, warp sync, modular shl, dead guard
    p_unfed_before_arrive = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;\n"
        "    bar.sync 0;\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];",
        version="8.6",
        shared=shared_mbar,
        reqntid="32, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(p_unfed_before_arrive, use_z3=False)["findings"])

    p_unfed_phase1 = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];\n"
        "    bar.sync 0;\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 1;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="32, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(p_unfed_phase1, use_z3=False)["findings"])

    p_partial_init2 = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 2;\n"
        "    bar.sync 0;\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="32, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(p_partial_init2, use_z3=False)["findings"])

    p_init3_four_arr = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 3;\n"
        "    bar.sync 0;\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];\n"
        "    @%p0 mbarrier.arrive.shared.b64 _, [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 1;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="32, 1, 1",
    )
    assert not any(f["code"] == "PTX-NODE-RANK-CYCLE" for f in verify_ptx_kernel(p_init3_four_arr, use_z3=False)["findings"])

    p_tx_mult_bad = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 64;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 16;\n"
        "    @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 16, [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="64, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(p_tx_mult_bad, use_z3=False)["findings"])

    p_tx_mult_ok = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 64;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 16;\n"
        "    @%p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 1024, [mbar];\n"
        "L_W:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra L_W;",
        version="8.6",
        shared=shared_mbar,
        reqntid="64, 1, 1",
    )
    assert verify_ptx_kernel(p_tx_mult_ok, use_z3=False)["status"] == "pass"

    p_distinct_singletons = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p0, %r0, 0;\n"
        "    @!%p0 bra L_END;\n"
        "    st.volatile.shared.b32 [smem], %r0;\n"
        "L_END:\n"
        "    elect.sync %r1|%p1, 0xfffffffe;\n"
        "    @%p1 ld.volatile.shared.b32 %r2, [smem];",
        shared=".shared .align 128 .b8 smem[4096];",
        reqntid="32, 1, 1",
    )
    assert any(f["code"] == "PTX-SMEM-RACE" for f in verify_ptx_kernel(p_distinct_singletons, use_z3=False)["findings"])

    p_warp_sync_ok = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    mul.lo.u32 %r1, %r0, 4;\n"
        "    st.volatile.shared.b32 [smem + %r1], %r0;\n"
        "    bar.warp.sync 0xffffffff;\n"
        "    ld.volatile.shared.b32 %r2, [smem];",
        shared=".shared .align 128 .b8 smem[4096];",
        reqntid="32, 1, 1",
    )
    assert verify_ptx_kernel(p_warp_sync_ok, use_z3=False)["status"] == "pass"

    p_shl_wrap = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    shl.b32 %r1, %r0, 31;\n"
        "    shl.b32 %r1, %r1, 1;\n"
        "    st.volatile.shared.b32 [smem + %r1], %r0;",
        shared=".shared .align 128 .b8 smem[4096];",
        reqntid="64, 1, 1",
    )
    assert any(f["code"] == "PTX-SMEM-RACE" for f in verify_ptx_kernel(p_shl_wrap, use_z3=False)["findings"])

    p_dead_init = _wrap_ptx(
        "    setp.ne.u32 %p0, 0, 0;\n"
        "    @%p0 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    mov.u32 %r0, 1;",
        shared=shared_mbar,
        reqntid="32, 1, 1",
    )
    assert verify_ptx_kernel(p_dead_init, use_z3=False)["findings"] == []

    # Round-5 PTX checks: same-epoch phase advance after bar.sync 0 deadlocks wait(0), & 2-phase arrive->wait(0)->arrive->wait(1) passes acyclic
    p_same_epoch_deadlock = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p3, %r0, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar];\n"
        "W0:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p0, [mbar], 0;\n"
        "    @!%p0 bra W0;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar];\n"
        "W1:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 0;\n"
        "    @!%p1 bra W1;",
        version="8.6",
        shared=shared_mbar,
        reqntid="1, 1, 1",
    )
    assert any(f["code"] == "PTX-DANGLING-TX" for f in verify_ptx_kernel(p_same_epoch_deadlock, use_z3=False)["findings"])

    p_two_phase_no_barsync = _wrap_ptx(
        "    mov.u32 %r0, %tid.x;\n"
        "    setp.eq.u32 %p3, %r0, 0;\n"
        "    @%p3 mbarrier.init.shared.b64 [mbar], 1;\n"
        "    bar.sync 0;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar];\n"
        "W0:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p0, [mbar], 0;\n"
        "    @!%p0 bra W0;\n"
        "    mbarrier.arrive.shared.b64 _, [mbar];\n"
        "W1:\n"
        "    mbarrier.try_wait.parity.shared.b64 %p1, [mbar], 1;\n"
        "    @!%p1 bra W1;",
        version="8.6",
        shared=shared_mbar,
        reqntid="1, 1, 1",
    )
    r_tp_nobar = verify_ptx_kernel(p_two_phase_no_barsync, use_z3=False)
    assert r_tp_nobar["status"] == "pass" and r_tp_nobar["findings"] == [] and r_tp_nobar["kernels"][0]["hb_graph"]["acyclic"] is True

    # Empty / unparseable / truncated .entry PTX -> parse_error
    parsed_empty = parse_ptx_kernels("// comment only\n.version 8.5\n")
    assert parsed_empty["n_kernels"] == 0
    r_empty = verify_ptx_kernel("// empty", use_z3=False)
    assert r_empty["status"] == "parse_error" and r_empty["ok"] is False
    assert r_empty["findings"][0]["code"] == "PTX-PARSE-NO-ENTRY"

    r_trunc = verify_ptx_kernel(".entry good() { ret; }\n.entry cut() {", use_z3=False)
    assert r_trunc["status"] == "parse_error" and r_trunc["ok"] is False
    assert r_trunc["summary"]["n_kernels"] == 1

    # Distinct constant WAW (1 vs 2) must flag PTX-SMEM-RACE
    waw_distinct = _wrap_ptx(
        "    st.shared.b32 [smem], 1;\n"
        "    st.shared.b32 [smem], 2;\n"
        "    bar.sync 0;",
        shared=shared_mbar,
    )
    assert any(f["code"] == "PTX-SMEM-RACE" for f in verify_ptx_kernel(waw_distinct, use_z3=False)["findings"])

    # Quoted semicolon in .file directive & single-line header must still parse following/inline .entry
    ptx_quoted_file = (
        '.version 8.5\n.target sm_90a\n.file 1 "a;b.cu"\n'
        ".visible .entry bad() { .reg .b32 %r0; mov.u32 %r0, %tid.x; st.shared.b32 [0], %r0; ret; }\n"
    )
    assert verify_ptx_kernel(ptx_quoted_file, use_z3=False)["summary"]["n_kernels"] == 1
    assert verify_ptx_kernel(".version 8.5 .target sm_90a .entry f() { ret; }", use_z3=False)["status"] == "pass"


def test_z3_symbolic_counterexamples_ptx_and_triton_plus_fallback() -> None:
    from proofline.ecosystem import lint_triton_kernel
    from proofline.ptx_verify import verify_ptx_kernel, verify_triton_kernel

    # 1. Z3-INT32-OFFSET (PTX) + clean int64 control
    ptx_i32 = _wrap_ptx(
        "    ld.param.u64 %rd0, [p_in];\n"
        "    ld.param.s32 %r0, [p_n];\n"
        "    ld.param.s32 %r1, [p_stride];\n"
        "    mul.lo.s32 %r2, %r0, %r1;\n"
        "    cvt.s64.s32 %rd1, %r2;\n"
        "    add.u64 %rd2, %rd0, %rd1;\n"
        "    ld.global.f32 %f0, [%rd2];"
    )
    r_z3_i32 = verify_ptx_kernel(ptx_i32, max_dim=131072, use_z3=True)
    f_i32 = next(f for f in r_z3_i32["findings"] if f["code"] == "Z3-INT32-OFFSET")
    ce_i32 = f_i32["counterexample"]
    assert ce_i32["solver"] == "z3"
    assert ce_i32["exact_offset_i64"] != ce_i32["wrapped_offset_i32"]
    assert r_z3_i32["summary"]["has_z3_counterexample"] is True

    # Deterministic static_fallback when use_z3=False
    r_fb_i32 = verify_ptx_kernel(ptx_i32, max_dim=131072, use_z3=False)
    assert r_fb_i32["solver_backend"] == "static_fallback"
    f_fb = next(f for f in r_fb_i32["findings"] if f["code"] == "Z3-INT32-OFFSET")
    assert f_fb["counterexample"]["solver"] == "static_fallback"

    clean_i64 = _wrap_ptx(
        "    ld.param.u64 %rd0, [p_in];\n"
        "    mul.wide.s32 %rd1, %r0, %r1;\n"
        "    add.u64 %rd2, %rd0, %rd1;\n"
        "    ld.global.f32 %f0, [%rd2];"
    )
    assert verify_ptx_kernel(clean_i64, max_dim=131072, use_z3=True)["summary"]["n_high"] == 0

    # 2. Z3-LOOP-NONTERM (PTX s32 tile loop wraparound + modular orbit reachability) + clean s64 controls
    from proofline.ptx_verify import _z3_check_loop_nonterm_s32
    assert _z3_check_loop_nonterm_s32(2**30 + 1, 2**30 + 2, use_z3=True)[0] is None
    assert _z3_check_loop_nonterm_s32(128, 2**31 - 1, use_z3=True)[0] is not None

    ptx_loop_bug = _wrap_ptx(
        "    mov.u32 %r0, 0;\n"
        "    ld.param.s32 %r1, [p_n];\n"
        "L_TILE:\n"
        "    add.s32 %r0, %r0, 128;\n"
        "    setp.lt.s32 %p0, %r0, %r1;\n"
        "    @%p0 bra L_TILE;"
    )
    r_lp = verify_ptx_kernel(ptx_loop_bug, max_dim=131072, use_z3=True)
    f_lp = next(f for f in r_lp["findings"] if f["code"] == "Z3-LOOP-NONTERM")
    ce_lp = f_lp["counterexample"]
    assert ce_lp["solver"] == "z3"
    assert ce_lp["i"] < ce_lp["N"] and ce_lp["next_i_s32"] <= ce_lp["i"]

    clean_loop_s64 = _wrap_ptx(
        "    mov.u64 %rd0, 0;\n"
        "    cvt.s64.s32 %rd1, %r1;\n"
        "L_TILE:\n"
        "    add.s64 %rd0, %rd0, 128;\n"
        "    setp.lt.s64 %p0, %rd0, %rd1;\n"
        "    @%p0 bra L_TILE;"
    )
    assert verify_ptx_kernel(clean_loop_s64, use_z3=True)["summary"]["n_high"] == 0

    # 3. Z3-TMA-UNALIGNED-OVERWRITE (PTX 2D TMA store with %ctaid.y) + clean 3D TMA control
    ptx_tma2d = _wrap_ptx(
        "    mov.u32 %r0, %ctaid.x;\n"
        "    mov.u32 %r1, %ctaid.y;\n"
        "    mul.lo.s32 %r2, %r0, 128;\n"
        "    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [tma_desc, {%r2, %r1}], [smem];\n"
        "    cp.async.bulk.commit_group;\n"
        "    cp.async.bulk.wait_group 0;",
        shared=".shared .align 128 .b8 smem[4096];",
    )
    r_tma = verify_ptx_kernel(ptx_tma2d, max_dim=131072, use_z3=True)
    f_tma = next(f for f in r_tma["findings"] if f["code"] == "Z3-TMA-UNALIGNED-OVERWRITE")
    ce_tma = f_tma["counterexample"]
    assert ce_tma["solver"] == "z3"
    assert ce_tma["M"] % ce_tma["BLOCK_M"] != 0
    assert ce_tma["n_overlap_rows"] >= 1

    clean_tma3d = _wrap_ptx(
        "    mov.u32 %r0, %ctaid.x;\n"
        "    mov.u32 %r1, %ctaid.y;\n"
        "    cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [tma_desc, {%r0, %r1, 0}], [smem];\n"
        "    cp.async.bulk.commit_group;\n"
        "    cp.async.bulk.wait_group 0;",
        shared=".shared .align 128 .b8 smem[4096];",
    )
    assert verify_ptx_kernel(clean_tma3d, use_z3=True)["summary"]["n_high"] == 0

    # 4. Triton @triton.jit symbolic checks + clean kernel + attached .asm["ptx"] + lint_triton_kernel integration
    def buggy_triton_kernel(x_ptr, y_ptr, N, stride, BLOCK_M: "tl.constexpr" = 128):
        pid = tl.program_id(0)
        off = pid * stride + tl.arange(0, BLOCK_M)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        for k in range(0, N, BLOCK_M):
            x = tl.load(x_ptr + off + k)
            m_new = tl.maximum(m_i, tl.max(x, axis=0))
            alpha = tl.exp(m_i - m_new)
            m_i = m_new
        tl.store(y_ptr + off, alpha)

    r_tr_bug = verify_triton_kernel(buggy_triton_kernel, grid=(256,), dtype="bf16", max_dim=131072, use_z3=True)
    tr_codes = {f["code"] for f in r_tr_bug["findings"]}
    assert {"Z3-INT32-OFFSET", "Z3-LOOP-NONTERM", "TRITON-NAN-NEGINF", "TRITON-UNALIGNED-STORE"} <= tr_codes
    assert r_tr_bug["status"] == "fail" and r_tr_bug["ok"] is False

    # lint_triton_kernel forwards symbolic_findings
    lint_rep = lint_triton_kernel(buggy_triton_kernel, grid=(256,), verify_symbolic=True)
    assert "symbolic_findings" in lint_rep and len(lint_rep["symbolic_findings"]) >= 4

    def clean_triton_kernel(x_ptr, y_ptr, N, stride, BLOCK_M: "tl.constexpr" = 128):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * stride + tl.arange(0, BLOCK_M)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        for tile in range(0, tl.cdiv(N, BLOCK_M)):
            k = tile * BLOCK_M
            mask = (offs + k) < N
            x = tl.load(x_ptr + offs + k, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m_i, tl.max(x, axis=0))
            alpha = tl.where(m_new == -float("inf"), 0.0, tl.exp(m_i - m_new))
            m_i = m_new
        tl.store(y_ptr + offs, m_i, mask=offs < N)

    r_tr_clean = verify_triton_kernel(clean_triton_kernel, grid=(256,), dtype="bf16", max_dim=131072, use_z3=True)
    assert r_tr_clean["summary"]["n_high"] == 0

    # Compiled PTX attached as `.asm["ptx"]` is also audited
    class _FakeCompiledTriton:
        __name__ = "compiled_triton_with_ptx"
        _src = "def compiled_triton_with_ptx(x_ptr, y_ptr, BLOCK_M=128):\n    pid = tl.program_id(0).to(tl.int64)\n    tl.store(y_ptr + pid, pid, mask=pid < 128)\n"
        asm = {"ptx": bug_tma_only_wgmma if False else ptx_i32}

    r_asm = verify_triton_kernel(_FakeCompiledTriton(), grid=(256,), use_z3=True)
    assert r_asm["ptx_audit"] is not None
    assert any(f["code"] == "Z3-INT32-OFFSET" for f in r_asm["findings"])

    # Round-2 Triton AST checks: (p+32768)*65536 at grid=(1,) overflows; p*0 at grid=(65536,) clean; m=True clean; a*a*a / x**8 not falsely proved
    def offset_at_grid1(x_ptr, y_ptr):
        p = tl.program_id(0)
        idx = (p + 32768) * 65536
        tl.store(y_ptr + idx, tl.load(x_ptr + idx, mask=idx >= 0), mask=idx >= 0)
    assert any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(offset_at_grid1, grid=(1,), use_z3=True)["findings"])

    def zero_stride_k(x_ptr, y_ptr):
        p = tl.program_id(0)
        idx = p * 0
        tl.store(y_ptr + idx, tl.load(x_ptr + idx, mask=True), mask=True)
    assert not any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(zero_stride_k, grid=(65536,), use_z3=True)["findings"])
    assert not any(f["code"] == "TRITON-UNALIGNED-STORE" for f in verify_triton_kernel(zero_stride_k, grid=(65536,), use_z3=True)["findings"])

    def cube_k(a_ptr, dst_ptr):
        a = tl.load(a_ptr, mask=True)
        tl.store(dst_ptr, a * a * a, mask=True)
    r_cube = verify_triton_kernel(cube_k, grid=(1,), dtype="fp32", spec_tol={"mode": "allclose", "rtol": 7e-8, "atol": 1e-12})
    assert r_cube["fp_error_bound"]["within_tol"] is False

    def oct_pow_k(x_ptr, y_ptr):
        x = tl.load(x_ptr, mask=True)
        tl.store(y_ptr, x * x * x * x * x * x * x * x, mask=True)
    r_oct = verify_triton_kernel(oct_pow_k, grid=(1,), dtype="fp32")
    assert r_oct["fp_error_bound"]["hi"] is None or r_oct["fp_error_bound"]["hi"] > 1e6

    # Round-3 Z3 signed-mul / non-positive pid / nan-guard / single-elem arange / wrapped-_src regressions
    ptx_neg_mul = _wrap_ptx(
        "    ld.param.u64 %rd0, [p0];\n"
        "    mov.s32 %r0, -65536;\n"
        "    mul.lo.s32 %r1, %r0, 65536;\n"
        "    cvt.s64.s32 %rd1, %r1;\n"
        "    add.s64 %rd2, %rd0, %rd1;\n"
        "    st.global.f32 [%rd2], %f0;"
    )
    assert any(f["code"] == "Z3-INT32-OFFSET" for f in verify_ptx_kernel(ptx_neg_mul, use_z3=True)["findings"])

    def tr_sub_ov(x_ptr):
        p = tl.program_id(0)
        off = (32768 - p) * 65536
        tl.store(x_ptr + off, 0.0, mask=True)
    assert any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(tr_sub_ov, grid=(1,))["findings"])

    def tr_neg_pid(x_ptr):
        p = tl.program_id(0)
        off = p * (-1)
        tl.store(x_ptr + off, 0.0, mask=True)
    assert not any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(tr_neg_pid, grid=(65536,))["findings"])

    def tr_ne_ninf(x_ptr):
        t = tl.load(x_ptr, mask=True)
        safe = tl.where(t != float("-inf"), t - float("-inf"), 0.0)
        tl.store(x_ptr, safe, mask=True)
    assert verify_triton_kernel(tr_ne_ninf, grid=(1,))["findings"] == []

    def tr_arange_one(x_ptr):
        idx = tl.arange(0, 1)
        tl.store(x_ptr + idx, 0.0, mask=True)
    assert verify_triton_kernel(tr_arange_one, grid=(1,))["findings"] == []

    class _FakeWrapped:
        def __init__(self, fn):
            self.fn = fn
            self._src = "def spoof(x_ptr): pass"

    def _real_wrapped_bad(x_ptr):
        pid = tl.program_id(0)
        off = pid * 65536
        tl.store(x_ptr + off, 0.0, mask=True)

    assert any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(_FakeWrapped(_real_wrapped_bad), grid=(65536,), dtype="fp32")["findings"])

    # Round-4 Z3 repeated-PID affine & same-name wrapper provenance checks
    def tr_pid_add(x_ptr):
        p = tl.program_id(0)
        tl.store(x_ptr + (p + p) * 65536, 0.0, mask=True)
    assert any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(tr_pid_add, grid=(16385,))["findings"])

    def tr_pid_sub_zero(x_ptr):
        p = tl.program_id(0)
        tl.store(x_ptr + (p - p) * 65536, 0.0, mask=True)
    assert verify_triton_kernel(tr_pid_sub_zero, grid=(65536,))["findings"] == []

    class _FakeNamedWrapper:
        def __init__(self, fn):
            self.fn = fn
            self._src = "def _real_wrapped_bad(x_ptr): pass"

    assert any(f["code"] == "Z3-INT32-OFFSET" for f in verify_triton_kernel(_FakeNamedWrapper(_real_wrapped_bad), grid=(65536,))["findings"])


def test_fp_roundoff_bounds_nan_ftz_and_semiring_invariants() -> None:
    from proofline.ptx_verify import infer_fp_error_bound, verify_ptx_kernel, verify_triton_kernel

    # 1. RoPE Fig. 16 op-list DAG vs named pattern
    rope_ops = [
        {"op": "input", "name": "rK_l", "lo": -6.0, "hi": 6.0, "dtype": "fp32"},
        {"op": "input", "name": "rK_r", "lo": -6.0, "hi": 6.0, "dtype": "fp32"},
        {"op": "input", "name": "cos", "lo": -1.0, "hi": 1.0, "dtype": "fp32"},
        {"op": "input", "name": "sin", "lo": -1.0, "hi": 1.0, "dtype": "fp32"},
        {"op": "mul", "name": "tx", "args": ["rK_l", "cos"], "dtype": "fp32"},
        {"op": "mul", "name": "ty", "args": ["rK_r", "sin"], "dtype": "fp32"},
        {"op": "sub", "name": "tz", "args": ["tx", "ty"], "dtype": "fp32"},
        {"op": "cvt", "name": "out", "args": ["tz"], "dtype": "bf16"},
    ]
    b_ops = infer_fp_error_bound(rope_ops, dtype="bf16", accum_dtype="fp32")
    b_named = infer_fp_error_bound("rope", dtype="bf16", accum_dtype="fp32", input_bound=6.0)
    assert abs(b_ops["atol"] - b_named["atol"]) < 1e-12
    assert abs(b_ops["rtol"] - b_named["rtol"]) < 1e-12
    assert b_named["lo"] == -12.0 and b_named["hi"] == 12.0

    # 2. GEMM + FlashAttention ex2.approx (2 ulp) + empirical permutation-invariant atomic reduction
    b_gemm_1 = infer_fp_error_bound("gemm", dtype="bf16", accum_dtype="fp32", reduction_len=128, atomic_writers=1)
    b_gemm_8 = infer_fp_error_bound("gemm", dtype="bf16", accum_dtype="fp32", reduction_len=128, atomic_writers=8)
    assert b_gemm_8["max_total_error"] > b_gemm_1["max_total_error"]
    assert b_gemm_8["permutation_invariant"] is True

    # Cross-check inferred bound against multiple pure-Python reduction summation orders (incl. cancellation)
    b_red_8 = infer_fp_error_bound("reduction", dtype="fp32", accum_dtype="fp32", reduction_len=8, input_bound=6.0, atomic_writers=8)
    partials = [6.0, -5.999999, 3.125, -3.124999, 1.5, -1.5, 0.25, -0.25]
    exact_sum = sum(partials)
    import struct
    def _f32(x: float) -> float:
        return struct.unpack("!f", struct.pack("!f", x))[0]
    orders = [partials, list(reversed(partials)), partials[::2] + partials[1::2]]
    for order in orders:
        acc_f32 = 0.0
        for val in order:
            acc_f32 = _f32(acc_f32 + _f32(val))
        assert abs(acc_f32 - exact_sum) <= b_red_8["max_total_error"]

    b_fa_exact = infer_fp_error_bound("flash_attention", dtype="bf16", approx_exp=False, reduction_len=128)
    b_fa_approx = infer_fp_error_bound("flash_attention", dtype="bf16", approx_exp=True, reduction_len=128)
    assert b_fa_approx["rtol"] >= b_fa_exact["rtol"]
    assert any(s["step"] == "ex2_approx" for s in b_fa_approx["trace"])

    # 3. Table 3 spec_tol modes, singular div/rsqrt domains, & FP16 overflow
    b_eq_pass = infer_fp_error_bound([{"op": "input", "name": "x", "lo": -1.0, "hi": 1.0, "dtype": "fp32"}], dtype="fp32", spec_tol={"mode": "equal"})
    b_eq_exact_add = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 1.0, "hi": 1.0, "dtype": "fp32"},
            {"op": "input", "name": "b", "lo": 1.0, "hi": 1.0, "dtype": "fp32"},
            {"op": "add", "name": "c", "args": ["a", "b"], "dtype": "fp32"},
        ],
        dtype="fp32",
        spec_tol={"mode": "equal"},
    )
    b_eq_fail = infer_fp_error_bound("gemm", dtype="bf16", spec_tol={"mode": "equal"})
    assert b_eq_pass["within_tol"] is True
    assert b_eq_exact_add["within_tol"] is True
    assert b_eq_fail["within_tol"] is False

    b_div_zero = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 1.0, "hi": 1.0, "dtype": "fp32"},
            {"op": "input", "name": "b", "lo": 0.0, "hi": 0.0, "dtype": "fp32"},
            {"op": "div", "name": "c", "args": ["a", "b"], "dtype": "fp32"},
        ],
        spec_tol={},
    )
    assert b_div_zero["domain_valid"] is False and b_div_zero["within_tol"] is False

    b_rsqrt_neg = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": -4.0, "hi": -1.0, "dtype": "fp32"},
            {"op": "rsqrt_approx", "name": "c", "args": ["a"], "dtype": "fp32"},
        ],
        spec_tol={},
    )
    assert b_rsqrt_neg["domain_valid"] is False and b_rsqrt_neg["within_tol"] is False

    b_fp16_ovf = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 65504.0, "hi": 65504.0, "dtype": "fp16"},
            {"op": "input", "name": "b", "lo": 65504.0, "hi": 65504.0, "dtype": "fp16"},
            {"op": "add", "name": "c", "args": ["a", "b"], "dtype": "fp16"},
        ],
        dtype="fp16",
        spec_tol={"mode": "allclose", "rtol": 1e-2, "atol": 1e-2},
    )
    assert b_fp16_ovf["may_overflow"] is True and b_fp16_ovf["within_tol"] is False

    ptx_div_zero = _wrap_ptx("    div.rn.f32 %f2, 0f3f800000, 0f00000000;")
    assert verify_ptx_kernel(ptx_div_zero, use_z3=False)["status"] == "fail"

    # Round-2 FP soundness regressions: narrowing cvt overflow, 2-store masking, unmodeled tanh, fp64 exactness, tiny rcp, atomic margin, scaled margin
    ptx_narrow_cvt = _wrap_ptx("    cvt.rn.f32.f64 %f0, 0d47F0000001000000;")
    r_ncvt = verify_ptx_kernel(ptx_narrow_cvt, spec_tol={"mode": "equal"}, use_z3=False)
    assert r_ncvt["status"] == "fail" and r_ncvt["kernels"][0]["fp_error_bound"]["may_overflow"] is True

    ptx_two_store = _wrap_ptx(
        "    div.rn.f32 %f0, 0f3f800000, 0f00000000;\n"
        "    mov.f32 %f1, %f0;\n"
        "    st.global.f32 [%rd0], %f1;\n"
        "    add.rn.f32 %f2, 0f3f800000, 0f3f800000;\n"
        "    st.global.f32 [%rd1], %f2;"
    )
    assert verify_ptx_kernel(ptx_two_store, spec_tol={"mode": "equal"}, use_z3=False)["status"] == "fail"

    ptx_tanh = _wrap_ptx("    tanh.approx.f32 %f0, %f1;\n    st.global.f32 [%rd0], %f0;")
    r_tanh = verify_ptx_kernel(ptx_tanh, spec_tol={"mode": "equal"}, use_z3=False)
    assert r_tanh["status"] == "fail" and r_tanh["kernels"][0]["fp_error_bound"]["tol_status"] == "unproved"

    assert infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 1.0, "hi": 1.0, "dtype": "fp64"},
            {"op": "input", "name": "b", "lo": 2.0**-53, "hi": 2.0**-53, "dtype": "fp64"},
            {"op": "add", "name": "c", "args": ["a", "b"], "dtype": "fp64"},
        ],
        dtype="fp64",
        spec_tol={"mode": "equal"},
    )["within_tol"] is False
    assert infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 1.0, "hi": 1.0, "dtype": "fp64"},
            {"op": "input", "name": "b", "lo": 3.0, "hi": 3.0, "dtype": "fp64"},
            {"op": "div", "name": "c", "args": ["a", "b"], "dtype": "fp64"},
        ],
        dtype="fp64",
        spec_tol={"mode": "equal"},
    )["within_tol"] is False
    assert infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 1.0 + 2.0**-11, "hi": 1.0 + 2.0**-11, "dtype": "fp32"},
            {"op": "input", "name": "b", "lo": 0.0, "hi": 0.0, "dtype": "fp32"},
            {"op": "max", "name": "c", "args": ["a", "b"], "dtype": "fp16"},
        ],
        dtype="fp16",
        spec_tol={"mode": "equal"},
    )["within_tol"] is False
    assert infer_fp_error_bound(
        [{"op": "input", "name": "a", "lo": 1e-200, "hi": 1e-200, "dtype": "fp64"}, {"op": "rcp", "name": "c", "args": ["a"], "dtype": "fp64"}],
        dtype="fp64",
    )["domain_valid"] is True

    b_atom3 = infer_fp_error_bound(
        [{"op": "input", "name": "e", "lo": 1.0 + 2.0**-23, "hi": 1.0 + 2.0**-23, "dtype": "fp32"}],
        dtype="fp32",
        accum_dtype="fp32",
        atomic_writers=3,
    )
    assert b_atom3["max_total_error"] >= abs(3.000000476837158 - 3.0 * (1.0 + 2.0**-23))

    b_sc_edge = infer_fp_error_bound(
        [{"op": "input", "name": "a", "lo": 1.0, "hi": 1.0, "atol": 1.0 + 2.0**-52, "dtype": "fp64"}],
        dtype="fp64",
        spec_tol={"mode": "scaled", "tol": 3.0 * 2.0**-54, "floor": 1.0, "scale": 1.0},
    )
    assert b_sc_edge["within_tol"] is False

    b_ac_pass = infer_fp_error_bound("rope", dtype="bf16", spec_tol={"mode": "allclose", "rtol": 1e-2, "atol": 1e-1})
    b_ac_fail = infer_fp_error_bound("rope", dtype="bf16", spec_tol={"mode": "allclose", "rtol": 1e-6, "atol": 1e-6})
    assert b_ac_pass["within_tol"] is True and b_ac_fail["within_tol"] is False

    b_sc_pass = infer_fp_error_bound("gemm", dtype="bf16", spec_tol={"mode": "scaled", "tol": 1e-1, "floor": 2.0})
    b_sc_fail = infer_fp_error_bound("gemm", dtype="bf16", spec_tol={"mode": "scaled", "tol": 1e-5, "floor": 1e-6})
    assert b_sc_pass["within_tol"] is True and b_sc_fail["within_tol"] is False

    # 4. PTX-NAN-NEGINF (-inf - (-inf) = NaN) + guarded control, and separate PTX-FTZ-SUBNORMAL checks
    ptx_nan = _wrap_ptx(
        "    max.f32 %f1, %f0, %f2;\n"
        "    sub.f32 %f3, %f2, %f1;\n"
        "    ex2.approx.f32 %f4, %f3;"
    )
    assert any(f["code"] == "PTX-NAN-NEGINF" for f in verify_ptx_kernel(ptx_nan, use_z3=False)["findings"])

    ptx_nan_guarded = _wrap_ptx(
        "    max.f32 %f1, %f0, %f2;\n"
        "    setp.eq.f32 %p0, %f1, 0fff800000;\n"
        "    sub.f32 %f3, %f2, %f1;\n"
        "    selp.f32 %f5, 0f00000000, %f3, %p0;\n"
        "    ex2.approx.f32 %f4, %f5;"
    )
    assert not any(f["code"] == "PTX-NAN-NEGINF" for f in verify_ptx_kernel(ptx_nan_guarded, use_z3=False)["findings"])

    ptx_ftz_mul = _wrap_ptx("    mul.ftz.f32 %f0, 0f00800000, 0f3f000000;")
    ptx_ftz_rcp = _wrap_ptx("    ex2.approx.ftz.f32 %f1, %f0;\n    rcp.approx.ftz.f32 %f2, %f1;")
    ptx_ftz_clean = _wrap_ptx("    mul.ftz.f32 %f0, 0f3f800000, 0f3f800000;")
    assert any(f["code"] == "PTX-FTZ-SUBNORMAL" for f in verify_ptx_kernel(ptx_ftz_mul, use_z3=False)["findings"])
    ftz_rcp_findings = [f for f in verify_ptx_kernel(ptx_ftz_rcp, use_z3=False)["findings"] if f["code"] == "PTX-FTZ-SUBNORMAL"]
    assert ftz_rcp_findings and ftz_rcp_findings[0]["instr_idx"] == 1
    assert not any(f["code"] == "PTX-FTZ-SUBNORMAL" for f in verify_ptx_kernel(ptx_ftz_clean, use_z3=False)["findings"])

    # Round-3 FP regressions: PTX multi-def join, Triton reassignment, narrowing cast, fp64 subnormal mul
    ptx_multi_join = _wrap_ptx(
        "    @%p0 bra L_ELSE;\n"
        "    ld.shared.f32 %f0, [smem];\n"
        "    bra L_JOIN;\n"
        "L_ELSE:\n"
        "    mov.f32 %f0, 0f00000000;\n"
        "L_JOIN:\n"
        "    st.shared.f32 [smem + 64], %f0;",
        shared=".shared .align 128 .b8 smem[4096];",
    )
    mj_codes = {f["code"] for f in verify_ptx_kernel(ptx_multi_join, use_z3=False)["findings"]}
    assert {"PTX-SMEM-RACE", "PTX-FP-JOIN-UNPROVED"} <= mj_codes

    def tr_reassign(x_ptr, y_ptr):
        x = tl.load(x_ptr, mask=True)
        acc = x * x
        acc = acc * acc
        acc = acc * acc
        acc = acc * acc
        tl.store(y_ptr, acc, mask=True)
    assert verify_triton_kernel(tr_reassign, grid=(1,), dtype="fp32")["fp_error_bound"]["max_total_error"] > 1e6

    def tr_narrow_cast(x_ptr, y_ptr):
        x = tl.load(x_ptr, mask=True)
        y = x.to(tl.float16).to(tl.float32)
        tl.store(y_ptr, y, mask=True)
    assert verify_triton_kernel(tr_narrow_cast, grid=(1,), dtype="fp32")["fp_error_bound"]["rtol"] >= 2.0**-11

    b_fp64_sub = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 2.0**-1074, "hi": 2.0**-1074, "dtype": "fp64"},
            {"op": "input", "name": "b", "lo": 0.5, "hi": 0.5, "dtype": "fp64"},
            {"op": "mul", "name": "c", "args": ["a", "b"], "dtype": "fp64"},
        ],
        dtype="fp64",
        accum_dtype="fp64",
        spec_tol={"mode": "equal"},
    )
    assert b_fp64_sub["within_tol"] is False and b_fp64_sub["max_total_error"] >= 5e-324

    # Round-4 FP/Triton regressions: PTX .b32 join, keyword tl.store, post-reduction op, pointer-elem cast, other=inf, RTZ cast, scalar const, exact FMA, [2^53,2^53+1], FP16 RN cutoff
    ptx_b32_join = _wrap_ptx(
        "    @%p0 bra L_E;\n"
        "    div.rn.f32 %f0, 0f3f800000, 0f00000000;\n"
        "    mov.b32 %r0, %f0;\n"
        "    bra L_J;\n"
        "L_E:\n"
        "    mov.b32 %r0, 0;\n"
        "L_J:\n"
        "    st.global.b32 [%rd0], %r0;"
    )
    r_b32 = verify_ptx_kernel(ptx_b32_join, spec_tol={"mode": "equal"}, use_z3=False)
    assert r_b32["status"] == "fail" and r_b32["kernels"][0]["fp_error_bound"]["tol_status"] == "unproved"

    def tr_kw_store(dst, x_ptr):
        x = tl.load(x_ptr, mask=True)
        tl.store(dst, 0.0, mask=True)
        tl.store(pointer=dst + 1, value=x.to(tl.float16), mask=True)
    assert verify_triton_kernel(tr_kw_store, grid=(1,), dtype="fp32", spec_tol={"mode": "equal"})["fp_error_bound"]["within_tol"] is False

    def tr_post_red(x_ptr, y_ptr):
        x = tl.arange(0, 1).to(tl.float32)
        a = tl.sum(x, 0)
        tl.store(y_ptr, a * 10000003.0, mask=True)
    assert verify_triton_kernel(tr_post_red, grid=(1,), dtype="fp32", spec_tol={"mode": "allclose", "rtol": 0.0, "atol": 0.01})["fp_error_bound"]["within_tol"] is False

    def tr_ptr_cast(dst, x_ptr):
        tl.store(dst.to(tl.pointer_type(tl.float32)), 1.0000000596046448, mask=True)
    assert verify_triton_kernel(tr_ptr_cast, grid=(1,), dtype="fp64", spec_tol={"mode": "equal"})["fp_error_bound"]["within_tol"] is False

    def tr_load_other(dst, src):
        v = tl.load(src, mask=False, other=float("inf"))
        tl.store(dst, v, mask=True)
    assert verify_triton_kernel(tr_load_other, grid=(1,), dtype="fp32", spec_tol={"mode": "equal"})["fp_error_bound"]["domain_valid"] is False

    def tr_rtz_cast(dst, src):
        x = tl.load(src, mask=True)
        tl.store(dst, x.to(tl.float16, fp_downcast_rounding="rtz"), mask=True)
    assert verify_triton_kernel(tr_rtz_cast, grid=(1,), dtype="fp32", input_bound=2.0, spec_tol={"mode": "allclose", "rtol": 2.0**-25, "atol": 2.0**-11})["fp_error_bound"]["within_tol"] is False

    def tr_named_scalar(dst, src):
        c = 1.0
        x = tl.load(src, mask=True)
        tl.store(dst, x + c, mask=True)
    assert verify_triton_kernel(tr_named_scalar, grid=(1,), dtype="fp32", spec_tol={"mode": "allclose", "rtol": 0.0, "atol": 1e-12})["fp_error_bound"]["within_tol"] is False

    b_fma_exact = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 1.0 + 2.0**-27, "hi": 1.0 + 2.0**-27, "dtype": "fp64"},
            {"op": "input", "name": "b", "lo": 1.0 - 2.0**-27, "hi": 1.0 - 2.0**-27, "dtype": "fp64"},
            {"op": "input", "name": "c", "lo": -1.0, "hi": -1.0, "dtype": "fp64"},
            {"op": "input", "name": "d", "lo": 2.0**-107, "hi": 2.0**-107, "dtype": "fp64"},
            {"op": "fma", "name": "f", "args": ["a", "b", "c"], "dtype": "fp64"},
            {"op": "sub", "name": "out", "args": ["f", "d"], "dtype": "fp64"},
        ],
        dtype="fp64",
        spec_tol={"mode": "allclose", "rtol": 0.0, "atol": 2.0**-108},
    )
    assert b_fma_exact["within_tol"] is False

    b_2p53 = infer_fp_error_bound(
        [
            {"op": "input", "name": "x", "lo": 2**53, "hi": 2**53 + 1, "dtype": "fp64"},
            {"op": "max", "name": "m", "args": ["x", "x"], "dtype": "fp64"},
        ],
        dtype="fp64",
        spec_tol={"mode": "equal"},
    )
    assert b_2p53["tol_status"] == "unproved"

    b_fp16_rn = infer_fp_error_bound(
        [
            {"op": "input", "name": "a", "lo": 65504.0, "hi": 65504.0, "dtype": "fp16"},
            {"op": "input", "name": "b", "lo": 1.0, "hi": 1.0, "dtype": "fp16"},
            {"op": "add", "name": "c", "args": ["a", "b"], "dtype": "fp16"},
        ],
        dtype="fp16",
        spec_tol={"mode": "allclose", "rtol": 0.0, "atol": 1.0},
    )
    assert b_fp16_rn["domain_valid"] is True and b_fp16_rn["within_tol"] is True

    def tr_fp16_rtz_65505(dst, src):
        x = tl.load(src, mask=False, other=65505.0)
        tl.store(dst, x.to(tl.float16, fp_downcast_rounding="rtz"), mask=True)
    r_rtz_65505 = verify_triton_kernel(tr_fp16_rtz_65505, grid=(1,), dtype="fp32", spec_tol={"mode": "allclose", "rtol": 0.0, "atol": 2.0})
    assert r_rtz_65505["status"] == "pass" and r_rtz_65505["fp_error_bound"]["within_tol"] is True

    # 5. Semiring tile-loop invariants: constant [smem] stays stages=1; address-indexed [smem + %r2] gives stages=4
    ptx_semiring_const = _wrap_ptx(
        "    mov.u64 %rd0, 0;\n"
        "L_RING:\n"
        "    and.b32 %r2, %r0, 3;\n"
        "    st.shared.b32 [smem], %r2;\n"
        "    bar.sync 0;\n"
        "    add.s64 %rd0, %rd0, 64;\n"
        "    setp.lt.s64 %p0, %rd0, 1024;\n"
        "    @%p0 bra L_RING;",
        shared=".shared .align 16 .b8 smem[4096];",
    )
    r_semi_const = verify_ptx_kernel(ptx_semiring_const, use_z3=False)
    semirings_const = {rec["semiring"]: rec for rec in r_semi_const["kernels"][0]["loop_invariants"][0]["recurrences"]}
    assert semirings_const["(overwrite, _)"]["stages"] == 1
    assert semirings_const["(overwrite, _)"]["address_indexed"] is False

    ptx_semiring = _wrap_ptx(
        "    mov.u64 %rd0, 0;\n"
        "L_RING:\n"
        "    and.b32 %r2, %r0, 3;\n"
        "    st.shared.b32 [smem + %r2], %r2;\n"
        "    bar.sync 0;\n"
        "    max.f32 %f1, %f1, %f0;\n"
        "    sub.f32 %f2, %f0, %f1;\n"
        "    ex2.approx.f32 %f3, %f2;\n"
        "    fma.rn.f32 %f4, %f3, %f5, %f4;\n"
        "    add.s64 %rd0, %rd0, 64;\n"
        "    setp.lt.s64 %p0, %rd0, 1024;\n"
        "    @%p0 bra L_RING;",
        shared=".shared .align 16 .b8 smem[4096];",
    )
    r_semi = verify_ptx_kernel(ptx_semiring, use_z3=False)
    invs = r_semi["kernels"][0]["loop_invariants"]
    assert len(invs) == 1
    assert invs[0]["int32_wrap_risk"] is False
    assert "ceil" in invs[0]["ranking_function"]
    semirings = {rec["semiring"]: rec for rec in invs[0]["recurrences"]}
    assert "(+, *)" in semirings
    assert "(max, +)" in semirings
    assert "(+, *) [online_softmax_rescale]" in semirings
    assert "(overwrite, _)" in semirings
    assert semirings["(overwrite, _)"]["stages"] == 4
    assert semirings["(overwrite, _)"]["address_indexed"] is True


def test_emit_tensorlean_spec_and_bridge(tmp_path: Path) -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint
    from proofline.lean_utils import find_lean_bin
    from proofline.ptx_verify import emit_tensorlean_spec, run_tensorlean_bridge

    class _TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 128, bias=False)
            self.act = nn.GELU()
            self.l2 = nn.Linear(128, 64, bias=False)

        def forward(self, x):
            return self.l2(self.act(self.l1(x)))

    bp = plan_fusion_blueprint(_TinyMLP(), (1, 16, 64), "rtx5090_measured", dtype="bf16", emit_tensorlean=True)
    # Real K dimensions extracted (64 and 128, not hardcoded 128)
    gemm_red_lens = [k["fp_error_bound"]["reduction_len"] for k in bp["kernels"] if k["backend"] == "cublas"]
    assert gemm_red_lens == [64, 128]

    # Real reduction axis (dim=0 on (256, 4) -> 256) and non-linear torch.exp bounds
    class _SumDim0(nn.Module):
        def forward(self, x):
            return x.sum(dim=0)
    bp_s0 = plan_fusion_blueprint(_SumDim0(), (256, 4), "rtx5090_measured", dtype="bf16")
    assert bp_s0["kernels"][0]["fp_error_bound"]["reduction_len"] == 256

    class _ExpMod(nn.Module):
        def forward(self, x):
            return x.exp()
    bp_exp = plan_fusion_blueprint(_ExpMod(), (1, 16, 64), "rtx5090_measured", dtype="bf16")
    assert bp_exp["kernels"][0]["fp_error_bound"]["hi"] > 100.0

    class _AlphaMod(nn.Module):
        def forward(self, x):
            return torch.add(x, x, alpha=1000.0)
    bp_alpha = plan_fusion_blueprint(_AlphaMod(), (1, 16, 64), "rtx5090_measured", dtype="bf16")
    assert bp_alpha["kernels"][0]["fp_error_bound"]["hi"] >= 6000.0

    class _FloorDivMod(nn.Module):
        def forward(self, x):
            return torch.div(x, 2.0, rounding_mode="floor")
    bp_floor = plan_fusion_blueprint(_FloorDivMod(), (1, 16, 64), "rtx5090_measured", dtype="bf16")
    assert bp_floor["kernels"][0]["fp_error_bound"]["status"] == "unavailable"

    # Round-4 Blueprint & TensorLean emitter regressions: alpha scalar overflow, addmm non-unit scaling, causal empty-split LSE, sigma_range red_len preservation
    class _AlphaOvfMod(nn.Module):
        def forward(self, x):
            return torch.add(x, 1e39, alpha=1e-38)
    bp_aovf = plan_fusion_blueprint(_AlphaOvfMod(), (1, 8, 8), "rtx5090_measured", dtype="fp32")
    assert bp_aovf["kernels"][0]["fp_error_bound"]["may_overflow"] is True
    assert bp_aovf["kernels"][0]["fp_error_bound"]["domain_valid"] is False

    class _AddmmMod(nn.Module):
        def forward(self, b, m1, m2):
            return torch.addmm(b, m1, m2, alpha=1000.0, beta=1000.0)
    bp_addmm = plan_fusion_blueprint(_AddmmMod(), ((8, 8), (8, 8), (8, 8)), "rtx5090_measured", dtype="fp32")
    assert bp_addmm["kernels"][0]["fp_error_bound"]["status"] == "unavailable"

    class _CausalSDPA(nn.Module):
        def forward(self, q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)
    bp_causal = plan_fusion_blueprint(_CausalSDPA(), ((1, 1, 1, 128), (1, 1, 4096, 128), (1, 1, 4096, 128)), "rtx5090_measured", dtype="bf16")
    assert bp_causal["kernels"][0]["fp_error_bound"]["outputs"]["LSE"]["domain_valid"] is False
    assert bp_causal["kernels"][1]["fp_error_bound"]["status"] == "unavailable"

    assert "red_len=1]" in emit_tensorlean_spec(bp_exp, sigma_range=60.0)
    spec = bp["tensorlean_spec"]
    assert isinstance(spec, str)
    assert "structure KernelSpec where" in spec
    assert "TolSpec.allclose" in spec
    assert "def allSpecs : List Spec.KernelSpec" in spec

    spec_eq = emit_tensorlean_spec(bp, tol_mode="equal")
    spec_sc = emit_tensorlean_spec(bp, tol_mode="scaled", rtol=1e-3, atol=1e-5)
    assert "Spec.TolSpec.equal" in spec_eq
    assert "Spec.TolSpec.scaled" in spec_sc

    # Hostile Lean names, `-/` in title, keyword module_name (`end`, `initialize`), duplicate `a_2, a, a`
    hostile_bp = {
        "model": "Hostile -/ Model",
        "dtype": "bf16",
        "device": "rtx5090_measured",
        "kernels": [
            {"kernel_id": "a_2", "backend": "triton_fused", "title": "t -/ 1", "inputs": [" "], "outputs": ["y"]},
            {"kernel_id": "a", "backend": "triton_fused", "title": "t2", "inputs": ["x"], "outputs": ["y"]},
            {"kernel_id": "a", "backend": "triton_fused", "title": "t3", "inputs": ["x"], "outputs": ["y"]},
        ],
    }
    hostile_spec = emit_tensorlean_spec(hostile_bp, module_name="end")
    init_spec = emit_tensorlean_spec(hostile_bp, module_name="initialize")

    lean_bin = find_lean_bin()
    if lean_bin:
        for idx_l, src_l in enumerate((spec, hostile_spec, init_spec)):
            lean_file = tmp_path / f"KernelSpecCheck_{idx_l}.lean"
            lean_file.write_text(src_l, encoding="utf-8")
            proc = subprocess.run(
                [lean_bin, "-DwarningAsError=true", str(lean_file)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, proc.stderr

    # Absent repo
    r_abs = run_tensorlean_bridge(tmp_path / "missing_tensorlean_repo")
    assert r_abs["status"] == "absent" and r_abs["ok"] is False and r_abs["repo_exists"] is False

    # Clean mock repo (with .lake >500 files pruned cleanly)
    clean_repo = tmp_path / "clean_tl"
    clean_repo.mkdir()
    (clean_repo / "lean-toolchain").write_text("leanprover/lean4:v4.34.1\n", encoding="utf-8")
    (clean_repo / "Spec.lean").write_text("theorem ok : 1 + 1 = 2 := rfl\n", encoding="utf-8")
    lake_dir = clean_repo / ".lake" / "packages"
    lake_dir.mkdir(parents=True)
    for idx_f in range(5):
        (lake_dir / f"Dep{idx_f}.lean").write_text("axiom dep_ax : True\n", encoding="utf-8")
    r_clean = run_tensorlean_bridge(clean_repo, build=False)
    assert r_clean["status"] == "inspected" and r_clean["ok"] is True
    assert r_clean["hygiene"]["n_lean_files"] == 1
    assert r_clean["hygiene"]["hygiene_ok"] is True and r_clean["hygiene"]["axiom_count"] == 0

    # Axiom-only (incl. noncomputable axiom) repo must fail hygiene AND block build=True execution
    ax_repo = tmp_path / "axiom_only_tl"
    ax_repo.mkdir()
    (ax_repo / "Ax.lean").write_text("noncomputable axiom bad_ax : False\n", encoding="utf-8")
    marker = ax_repo / "SHOULD_NOT_RUN.txt"
    (ax_repo / "verify.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n", encoding="utf-8")
    r_ax = run_tensorlean_bridge(ax_repo, build=True)
    assert r_ax["status"] == "hygiene_failed" and r_ax["ok"] is False
    assert r_ax["hygiene"]["hygiene_ok"] is False and r_ax["hygiene"]["axiom_count"] == 1
    assert not marker.exists()

    # Dirty mock repo with sorry + axiom
    dirty_repo = tmp_path / "dirty_tl"
    dirty_repo.mkdir()
    (dirty_repo / "Bad.lean").write_text("axiom bad_ax : False\ntheorem nope : False := by sorry\n", encoding="utf-8")
    r_dirty = run_tensorlean_bridge(dirty_repo, build=False)
    assert r_dirty["status"] == "hygiene_failed" and r_dirty["ok"] is False
    assert r_dirty["hygiene"]["hygiene_ok"] is False
    assert r_dirty["hygiene"]["sorry_files"] == ["Bad.lean"]
    assert r_dirty["hygiene"]["axiom_count"] == 1


def test_cli_verify_ptx_blueprint_tensorlean_and_live_mcp(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]

    # 1. `proofline --help` lists `verify-ptx`
    p_help = subprocess.run(py + ["--help"], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    assert "verify-ptx" in p_help.stdout

    # 2. PTX file CLI (`--json --strict`): buggy fails rc=1, clean passes rc=0
    bug_ptx = tmp_path / "bug.ptx"
    bug_ptx.write_text(
        _wrap_ptx(
            "    st.shared.b32 [smem], 0;\n"
            "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0, %f1}, %rd0, %rd1;\n"
            "    wgmma.commit_group.sync.aligned;\n"
            "    wgmma.wait_group.sync.aligned 0;",
            shared=".shared .align 16 .b8 smem[4096];",
        ),
        encoding="utf-8",
    )
    clean_ptx = tmp_path / "clean.ptx"
    clean_ptx.write_text(
        _wrap_ptx(
            "    st.shared.b32 [smem], 0;\n"
            "    fence.proxy.async.shared::cta;\n"
            "    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0, %f1}, %rd0, %rd1;\n"
            "    wgmma.commit_group.sync.aligned;\n"
            "    wgmma.wait_group.sync.aligned 0;",
            shared=".shared .align 16 .b8 smem[4096];",
        ),
        encoding="utf-8",
    )

    p_bug = subprocess.run(
        py + ["verify-ptx", str(bug_ptx), "--arch", "sm_90a", "--json", "--strict"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_bug.returncode == 1
    bug_rep = _strict_json_loads(p_bug.stdout)
    assert bug_rep["status"] == "fail"
    assert any(f["code"] == "PTX-FENCE-PROXY" for f in bug_rep["findings"])

    p_clean = subprocess.run(
        py + ["verify-ptx", str(clean_ptx), "--json", "--strict"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_clean.returncode == 0
    clean_rep = _strict_json_loads(p_clean.stdout)
    assert clean_rep["status"] == "pass"

    # 3. Triton `.py:kernel` CLI with `print()` banner isolation + `--tol-mode equal`
    tr_mod = tmp_path / "triton_probe.py"
    tr_mod.write_text(
        "print('TRITON-MODULE-BANNER')\n"
        "def clean_k(x_ptr, y_ptr, N, BLOCK_M=128):\n"
        "    pid = tl.program_id(0).to(tl.int64)\n"
        "    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=offs < N), mask=offs < N)\n",
        encoding="utf-8",
    )
    p_tr = subprocess.run(
        py + ["verify-ptx", f"{tr_mod}:clean_k", "--arch", "sm_90a", "--input-bound", "9.0", "--tol-mode", "equal", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TRITON-MODULE-BANNER" not in p_tr.stdout
    assert "TRITON-MODULE-BANNER" in p_tr.stderr
    tr_rep = _strict_json_loads(p_tr.stdout)
    assert tr_rep["kernel"] == "clean_k"
    assert tr_rep["fp_error_bound"]["input_bound"] == 9.0
    assert tr_rep["fp_error_bound"]["spec_tol"]["mode"] == "equal"

    # Unparseable/non-Triton target and opaque PTX call (`analysis_complete=False`) fail under --strict
    p_non_tr = subprocess.run(
        py + ["verify-ptx", "builtins:len", "--strict", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_non_tr.returncode == 1
    assert _strict_json_loads(p_non_tr.stdout)["status"] == "parse_error"

    opaque_ptx = tmp_path / "opaque.ptx"
    opaque_ptx.write_text(".version 8.5\n.target sm_90a\n.extern .func ext();\n.visible .entry f() { call.uni ext; ret; }\n", encoding="utf-8")
    p_opaque = subprocess.run(
        py + ["verify-ptx", str(opaque_ptx), "--strict", "--no-z3", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_opaque.returncode == 1
    assert _strict_json_loads(p_opaque.stdout)["analysis_complete"] is False

    # Attached `.asm["ptx"]` with opaque call fails under --strict even when Triton Python AST is clean
    att_mod = tmp_path / "attached_opaque.py"
    att_mod.write_text(
        "class _Att:\n"
        "    asm = {'ptx': '.version 8.5\\n.target sm_90a\\n.extern .func ext();\\n.visible .entry f() { call.uni ext; ret; }\\n'}\n"
        "    def __call__(self, x_ptr):\n"
        "        tl.store(x_ptr, 0.0, mask=True)\n"
        "att_k = _Att()\n",
        encoding="utf-8",
    )
    p_att = subprocess.run(
        py + ["verify-ptx", f"{att_mod}:att_k", "--strict", "--no-z3", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_att.returncode == 1
    assert _strict_json_loads(p_att.stdout)["ptx_audit"]["analysis_complete"] is False

    # Semicolon inside existing `.ptx` filename & pasted raw PTX text via CLI `verify-ptx`
    semi_ptx = tmp_path / "safe;copy.ptx"
    semi_ptx.write_text(clean_ptx.read_text(encoding="utf-8"), encoding="utf-8")
    p_semi = subprocess.run(
        py + ["verify-ptx", str(semi_ptx), "--strict", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_semi.returncode == 0
    assert _strict_json_loads(p_semi.stdout)["status"] == "pass"

    raw_inline_ptx = ".version 8.5 .target sm_90a .entry inline_cli() { ret; } // pasted from inline.ptx"
    p_raw_cli = subprocess.run(
        py + ["verify-ptx", raw_inline_ptx, "--strict", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_raw_cli.returncode == 0
    assert _strict_json_loads(p_raw_cli.stdout)["status"] == "pass"

    p_cmt_cli = subprocess.run(
        py + ["verify-ptx", "/* lead comment */ .version 8.5 .target sm_90a .entry lead_cmt() { ret; }", "--strict", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_cmt_cli.returncode == 0
    assert _strict_json_loads(p_cmt_cli.stdout)["status"] == "pass"

    # Windows bracket dir `[work]`, uppercase `.PY`, quoted `:` kwarg call, single-letter module `x:fn`, & SystemExit -> rc=2
    from proofline.cli import _split_spec_and_call, load_target
    assert _split_spec_and_call("x:fn")[:2] == ("x", "fn")
    assert _split_spec_and_call('x:C(s="foo.py:bar")')[:2] == ("x", "C")
    assert _split_spec_and_call("D:rel.PY:fn")[:2] == ("D:rel.PY", "fn")
    assert _split_spec_and_call(r'C:\tmp\[work]\MOD.PY:Class(s=") :")')[:2] == (r"C:\tmp\[work]\MOD.PY", "Class")

    bracket_dir = tmp_path / "[work]"
    bracket_dir.mkdir()
    upper_py = bracket_dir / "MOD.PY"
    upper_py.write_text(
        "class Holder:\n"
        "    def __init__(self, s=''):\n"
        "        self.s = s\n"
        "def clean_upper(x_ptr, y_ptr, N, BLOCK_M=128):\n"
        "    pid = tl.program_id(0).to(tl.int64)\n"
        "    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=offs < N), mask=offs < N)\n",
        encoding="utf-8",
    )
    assert load_target(f'{upper_py}:Holder(s=") :")')().s == ") :"

    p_upper = subprocess.run(
        py + ["verify-ptx", f"{upper_py}:clean_upper", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert _strict_json_loads(p_upper.stdout)["kernel"] == "clean_upper"

    p_quoted = subprocess.run(
        py + ["check", f'{upper_py}:Holder(s=") :")', "--input", "1,4"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert "invalid model call expression" not in p_quoted.stderr

    exit_py = tmp_path / "exit_on_import.py"
    exit_py.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")

    # 4. Bad CLI inputs exit cleanly with rc=2 (empty stdout, error: on stderr, no Traceback)
    for bad_args in (
        ["verify-ptx", str(clean_ptx), "--max-dim", "0"],
        ["verify-ptx", str(tmp_path / "nonexistent.ptx")],
        ["verify-ptx", str(clean_ptx), "--arch", "invalid_arch_xyz"],
        ["verify-ptx", str(clean_ptx), "--dtype", "bogus_dtype"],
        ["verify-ptx", f"{tr_mod}:clean_k", "--arch", "nonexistent_gpu_xyz"],
        ["verify-ptx", f"{exit_py}:fn", "--json"],
        ["verify-ptx", str(clean_ptx), "--rtol", "-0.1"],
        ["verify-ptx", str(clean_ptx), "--input-bound", "0"],
    ):
        p_bad = subprocess.run(py + bad_args, cwd=str(ROOT), env=env, capture_output=True, text=True)
        assert p_bad.returncode == 2
        assert p_bad.stdout.strip() == ""
        assert "Traceback" not in p_bad.stderr
        assert "error:" in p_bad.stderr

    # 5. `blueprint --emit-tensorlean` and `plan --mode fuse --emit-tensorlean` structural parity
    qs_target = f"{ROOT / 'examples' / 'quickstart_models.py'}:mlp_block"
    p_bp_tl = subprocess.run(
        py + ["blueprint", qs_target, "--input", "1,128,512", "--train", "--max-regs", "64", "--emit-tensorlean", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    bp_tl = _strict_json_loads(p_bp_tl.stdout)
    assert "structure KernelSpec where" in bp_tl["tensorlean_spec"]

    p_fuse_tl = subprocess.run(
        py + ["plan", qs_target, "--mode", "fuse", "--input", "1,128,512", "--train", "--max-regs", "64", "--emit-tensorlean", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    fuse_tl = _strict_json_loads(p_fuse_tl.stdout)
    assert fuse_tl == bp_tl

    # 6. Live `proofline mcp` stdio session for `proofline_verify_ptx` and `proofline_blueprint`
    mcp_reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"ptx_source": str(bug_ptx), "arch": "sm_90a", "use_z3": False},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"target": f"{tr_mod}:clean_k", "tol_mode": "equal", "input_bound": 9.0},
            },
        },
        # Hostile/invalid args -> isError: True
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "proofline_verify_ptx", "arguments": {"ptx_source": str(clean_ptx), "use_z3": "false"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "proofline_verify_ptx", "arguments": {"ptx_source": str(clean_ptx), "max_dim": 1.5}},
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "proofline_verify_ptx", "arguments": {"ptx_source": str(clean_ptx), "bogus": 1}},
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "proofline_verify_ptx", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"ptx_source": str(clean_ptx), "target": f"{tr_mod}:clean_k"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_target, "input_spec": "1,128,512", "emit_tensorlean": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"ptx_source": str(clean_ptx), "arch": None},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"ptx_source": str(clean_ptx), "dtype": "nonsense_dt"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"ptx_source": ".version 8.5 .target sm_90a .entry singleline() { " + ("nop; " * 1000) + "ret; } // pasted from foo.ptx"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "proofline_verify_ptx",
                "arguments": {"ptx_source": str(semi_ptx)},
            },
        },
    ]
    raw_extra = [
        '{"jsonrpc": "2.0", "id": 14, "method": "ping", "params": {"x": NaN}}',
        '{"jsonrpc": "2.0", "id": "\\ud800", "method": "ping"}',
    ]
    ndjson = "\n".join([json.dumps(m) for m in mcp_reqs] + raw_extra) + "\n"
    p_mcp = subprocess.run(
        py + ["mcp"],
        input=ndjson,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in p_mcp.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(mcp_reqs) + len(raw_extra)
    resps = {r["id"]: r for r in (_strict_json_loads(ln) for ln in lines) if r.get("id") is not None}

    assert resps[1]["result"]["serverInfo"]["version"] == _read_pyproject_version()
    tools = {t["name"]: t for t in resps[2]["result"]["tools"]}
    assert len(tools) == 12
    assert "proofline_verify_ptx" in tools
    assert tools["proofline_verify_ptx"]["inputSchema"]["additionalProperties"] is False
    assert "oneOf" in tools["proofline_verify_ptx"]["inputSchema"]
    assert tools["proofline_verify_ptx"]["inputSchema"]["properties"]["max_dim"]["minimum"] == 1
    assert "emit_tensorlean" in tools["proofline_blueprint"]["inputSchema"]["properties"]

    # ID 3: structured fail report (isError False because tool ran cleanly and returned audit)
    assert resps[3]["result"]["isError"] is False
    r3_body = _strict_json_loads(resps[3]["result"]["content"][0]["text"])
    assert r3_body["status"] == "fail"
    assert any(f["code"] == "PTX-FENCE-PROXY" for f in r3_body["findings"])

    # ID 4: Triton target with stdout print() isolated to stderr & input_bound forwarded
    assert resps[4]["result"]["isError"] is False
    r4_body = _strict_json_loads(resps[4]["result"]["content"][0]["text"])
    assert r4_body["kernel"] == "clean_k"
    assert r4_body["fp_error_bound"]["input_bound"] == 9.0
    assert "TRITON-MODULE-BANNER" in p_mcp.stderr

    # IDs 5..9, 11, 12: hostile/null/bogus args rejected cleanly
    for bad_id in (5, 6, 7, 8, 9, 11, 12):
        assert resps[bad_id]["result"]["isError"] is True
        assert "ValueError" in resps[bad_id]["result"]["content"][0]["text"]

    # ID 10: blueprint with emit_tensorlean=True
    assert resps[10]["result"]["isError"] is False
    r10_body = _strict_json_loads(resps[10]["result"]["content"][0]["text"])
    assert "structure KernelSpec where" in r10_body["tensorlean_spec"]

    # ID 13 & 15: >4KB raw PTX string & semicolon filename `safe;copy.ptx` succeed
    assert resps[13]["result"]["isError"] is False
    assert _strict_json_loads(resps[13]["result"]["content"][0]["text"])["status"] == "pass"
    assert resps[15]["result"]["isError"] is False
    assert _strict_json_loads(resps[15]["result"]["content"][0]["text"])["status"] == "pass"

    # ID 14 & lone surrogate id: non-finite JSON & lone surrogate handled without crashing stdio loop
    parsed_lines = [_strict_json_loads(ln) for ln in lines]
    assert any(r.get("error", {}).get("code") == -32700 for r in parsed_lines)
    assert any(r.get("error", {}).get("code") == -32600 for r in parsed_lines)
