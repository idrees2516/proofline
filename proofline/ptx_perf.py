"""
ptx_perf -- Zero-GPU Static PTX, ptxas-log, and TorchInductor Performance Feature Auditor.

Provides static instruction-category counts, per-basic-block virtual-register RAW dependency
analysis, matched `ptxas --verbose` compiler metadata parsing, and TorchInductor generated-source
inspection without requiring a GPU.

Strict semantic & scientific boundaries:
  - PTX is virtual assembly prior to `ptxas` SASS lowering and register allocation. PTX-only
    analyses are tagged `STATIC` / `DERIVED` (on virtual IR) and never claim SASS register counts,
    measured cycle stalls, or unconditional correctness of reassociation/vectorization/wait changes.
  - Optimization suggestions that depend on unproven program semantics (e.g., relaxing `wait_group`,
    splitting a floating-point recurrence such as Horner's rule, replacing signed integer `div`/`rem`
    with shifts/masks, or widening masked/unaligned loads) are NEVER emitted as unconditional fixes.
  - Missing or unmatched compiler logs return `UNAVAILABLE` / `UNPARSED` / `PARTIAL` with nullable
    metrics (`None`), never zero-filled `COMPILED` claims.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from .arch_specs import compute_sm_occupancy, get_arch_capability
from .devices import GPU, GPU_PRESETS
from .ptx_verify import parse_ptx_kernels

_REG_TOK_RE = re.compile(r"%[a-zA-Z_][a-zA-Z0-9_]*")
_WAIT_GROUP_RE = re.compile(r"wait_group\s+(\d+)")
_INT_LIT_RE = re.compile(r"^-?(?:0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)$")


def _parse_ptx_int_literal(raw_tok: str) -> int | None:
    """Parse PTX decimal, hex (`0x`), binary (`0b`), or octal (`0...`) integer literals safely."""
    s = raw_tok.strip()
    if not s:
        return None
    neg = s.startswith("-")
    body = s[1:] if neg else s
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", body):
        v = int(body, 16)
    elif re.fullmatch(r"0[bB][01]+", body):
        v = int(body, 2)
    elif re.fullmatch(r"0[0-7]+", body):
        v = int(body, 8)
    elif re.fullmatch(r"0|[1-9][0-9]*", body):
        v = int(body, 10)
    else:
        return None
    return -v if neg else v


def _canon_ptx_arch(arch_str: str | None) -> str | None:
    if not arch_str or not str(arch_str).strip():
        return None
    raw = str(arch_str).strip().lower()
    m = re.fullmatch(r"sm_?(\d+[a-z]?)", raw)
    if m:
        return f"sm_{m.group(1)}"
    return raw
_PTXAS_KERNEL_RE = re.compile(r"Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")
_PTXAS_SPILL_ST_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_SPILL_LD_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")

_NO_DST_PREFIXES = (
    "st.", "stmatrix", "red.", "bra", "brx", "ret", "exit", "bar.", "barrier.",
    "mbarrier.", "fence.", "membar.", "cp.async.", "prefetch", "trap", "brkpt",
    "wgmma.commit_group", "wgmma.wait_group", "wgmma.fence", "tcgen05.commit",
    "tcgen05.wait", "tcgen05.fence",
)


def _resolve_device_for_arch(arch_str: str | None) -> tuple[GPU | None, bool, bool]:
    """Resolve a GPU preset matching `arch_str` (preserving `sm_90a` vs `sm_90` suffix).

    Returns `(device_or_none, arch_known, has_arch_specific_a_suffix)`.
    """
    if not arch_str or not str(arch_str).strip():
        return None, False, False
    raw = str(arch_str).strip().lower()
    # Direct preset match first
    for k, g in GPU_PRESETS.items():
        if k.lower() == raw:
            return g, True, raw.endswith("a")
    norm = raw.replace("_", "")
    has_a = norm.endswith("a") and norm[:-1] in ("sm90", "sm100", "sm103", "sm120")
    base = norm[:-1] if has_a else norm
    # Prefer canonical preset per NVIDIA/AMD arch
    preferred = {
        "sm75": "t4",
        "sm80": "a100",
        "sm86": "a10g",
        "sm89": "l40s",
        "sm90": "h100",
        "sm100": "b200",
        "sm103": "b300",
        "sm120": "rtx5090_measured",
        "cdna3": "mi300x",
        "cdna4": "mi355x",
    }
    if base in preferred and preferred[base] in GPU_PRESETS:
        return GPU_PRESETS[preferred[base]], True, has_a
    for g in GPU_PRESETS.values():
        if g.arch.lower() == base:
            return g, True, has_a
    return None, False, has_a


_PTXAS_FN_PROP_RE = re.compile(r"Function properties for\s+([^\s:]+)")


def parse_ptxas_log(
    log_text_or_path: str | Path,
    *,
    threads_per_cta: int | None = None,
    dynamic_smem_bytes: int | None = None,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Parse `ptxas --verbose` output into strictly nullable COMPILED/PARTIAL/UNPARSED/UNAVAILABLE records.

    Never fills missing metrics with `0` or `False`, and never upgrades occupancy to `COMPILED`
    (occupancy requires launch parameters `threads_per_cta` and `dynamic_smem_bytes` -> `DERIVED`
    when both are explicitly supplied, or `ESTIMATED` / `UNAVAILABLE` otherwise).
    """
    if isinstance(log_text_or_path, Path) or (
        isinstance(log_text_or_path, str) and "\n" not in log_text_or_path and os.path.exists(log_text_or_path)
    ):
        text = Path(log_text_or_path).read_text(encoding="utf-8", errors="replace")
    else:
        text = str(log_text_or_path)

    if not text.strip():
        return {
            "status": "unavailable",
            "evidence": "UNAVAILABLE",
            "n_kernels": 0,
            "any_spill": None,
            "kernels": [],
        }

    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_helper_fn_props = False

    def _finalize(entry: dict[str, Any]) -> None:
        regs = entry["registers"]
        smem_b = entry["smem_bytes"]
        spill_st = entry["spill_store_bytes"]
        spill_ld = entry["spill_load_bytes"]
        if entry.get("spill_store_seen_pos"):
            spill_st = max(spill_st or 0, 1) if (spill_st is None or spill_st == 0) else spill_st
        if entry.get("spill_load_seen_pos"):
            spill_ld = max(spill_ld or 0, 1) if (spill_ld is None or spill_ld == 0) else spill_ld
        # Both spill stores AND spill loads must be present to prove 0-spill (Fixes R2 P1 #5!)
        both_spill_known = spill_st is not None and spill_ld is not None
        any_positive_spill = (spill_st is not None and spill_st > 0) or (spill_ld is not None and spill_ld > 0)
        has_contradiction = bool(
            entry.get("has_spill_contradiction")
            or entry.get("has_reg_contradiction")
            or entry.get("has_smem_contradiction")
            or entry.get("has_stack_contradiction")
        )
        if any_positive_spill:
            entry["has_register_spill"] = True
        elif has_contradiction:
            entry["has_register_spill"] = None
        elif both_spill_known:
            entry["has_register_spill"] = False
        else:
            entry["has_register_spill"] = None
        entry["spill_reported"] = both_spill_known or any_positive_spill

        # Resolve device strictly from log's own target_arch if present, else caller device
        log_dev, log_arch_known, _ = _resolve_device_for_arch(entry.get("target_arch"))
        occ_dev = log_dev if log_arch_known else device

        missing_occ_params: list[str] = []
        if threads_per_cta is None:
            missing_occ_params.append("threads_per_cta")
        if dynamic_smem_bytes is None:
            missing_occ_params.append("dynamic_smem_bytes")
        if smem_b is None:
            missing_occ_params.append("compiled_static_smem_bytes")
        if occ_dev is None:
            missing_occ_params.append("target_device")
        if regs is None:
            missing_occ_params.append("compiled_registers")

        if regs is not None and regs > 0 and occ_dev is not None and threads_per_cta is not None and not entry.get("has_reg_contradiction") and not entry.get("has_smem_contradiction"):
            tot_smem_b = float((smem_b or 0) + (dynamic_smem_bytes or 0))
            occ = compute_sm_occupancy(int(regs), int(threads_per_cta), tot_smem_b, occ_dev)
            entry["occupancy_pct"] = occ["occupancy_pct"]
            entry["resident_ctas_per_sm"] = occ["resident_ctas_per_sm"]
            entry["occupancy_limiter"] = occ["limiting_resource"]
            entry["next_reg_cliff_down"] = occ["next_reg_cliff_down"]
            entry["occupancy_evidence"] = "DERIVED" if (dynamic_smem_bytes is not None and smem_b is not None) else "ESTIMATED"
            entry["occupancy_missing_params"] = missing_occ_params
        else:
            entry["occupancy_pct"] = None
            entry["resident_ctas_per_sm"] = None
            entry["occupancy_limiter"] = None
            entry["next_reg_cliff_down"] = None
            entry["occupancy_evidence"] = "UNAVAILABLE"
            entry["occupancy_missing_params"] = missing_occ_params

        if regs is not None and both_spill_known and not has_contradiction:
            entry["parse_completeness"] = "complete"
            entry["evidence"] = "COMPILED"
        elif regs is not None or entry["spill_reported"] or smem_b is not None or has_contradiction:
            entry["parse_completeness"] = "partial"
            entry["evidence"] = "PARTIAL"
        else:
            entry["parse_completeness"] = "header_only"
            entry["evidence"] = "PARTIAL"
        entry.pop("spill_store_seen_pos", None)
        entry.pop("spill_load_seen_pos", None)
        kernels.append(entry)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        mk = _PTXAS_KERNEL_RE.search(line)
        if mk:
            if cur is not None:
                _finalize(cur)
            in_helper_fn_props = False
            cur = {
                "kernel": mk.group(1),
                "target_arch": mk.group(2),
                "registers": None,
                "smem_bytes": None,
                "stack_bytes": None,
                "spill_store_bytes": None,
                "spill_load_bytes": None,
                "spill_store_seen_pos": False,
                "spill_load_seen_pos": False,
                "has_spill_contradiction": False,
                "has_reg_contradiction": False,
                "has_smem_contradiction": False,
                "has_stack_contradiction": False,
            }
            continue
        # Track `Function properties for <name>` so helper-function spills NEVER overwrite entry kernel! (Fixes R2 P1 #4!)
        mfp = _PTXAS_FN_PROP_RE.search(line)
        if mfp and cur is not None:
            fn_nm = mfp.group(1).strip("'\"")
            in_helper_fn_props = bool(cur["kernel"] is not None and fn_nm != cur["kernel"])
            continue
        if cur is None and (("Used " in line and "registers" in line) or "spill stores" in line):
            in_helper_fn_props = False
            cur = {
                "kernel": None,
                "target_arch": None,
                "registers": None,
                "smem_bytes": None,
                "stack_bytes": None,
                "spill_store_bytes": None,
                "spill_load_bytes": None,
                "spill_store_seen_pos": False,
                "spill_load_seen_pos": False,
                "has_spill_contradiction": False,
                "has_reg_contradiction": False,
                "has_smem_contradiction": False,
                "has_stack_contradiction": False,
            }
        if cur is None:
            continue
        # Fail closed: inside any helper `Function properties for <other>` block, NEVER parse
        # registers, smem, stack, or spill lines into the enclosing entry kernel! (Fixes R4 P1 #3!)
        if in_helper_fn_props:
            continue
        mr = _PTXAS_REGS_RE.search(line)
        if mr:
            rv_reg = int(mr.group(1))
            if cur["registers"] is not None and cur["registers"] != rv_reg:
                cur["has_reg_contradiction"] = True
            else:
                cur["registers"] = rv_reg
        ms = _PTXAS_SMEM_RE.search(line)
        if ms:
            sv_sm = int(ms.group(1))
            if cur["smem_bytes"] is not None and cur["smem_bytes"] != sv_sm:
                cur["has_smem_contradiction"] = True
                cur["smem_bytes"] = max(cur["smem_bytes"], sv_sm)
            else:
                cur["smem_bytes"] = sv_sm
        mst = _PTXAS_STACK_RE.search(line)
        if mst:
            sv_stk = int(mst.group(1))
            if cur["stack_bytes"] is not None and cur["stack_bytes"] != sv_stk:
                cur["has_stack_contradiction"] = True
                cur["stack_bytes"] = max(cur["stack_bytes"], sv_stk)
            else:
                cur["stack_bytes"] = sv_stk
        msp_s = _PTXAS_SPILL_ST_RE.search(line)
        if msp_s:
            sv_st = int(msp_s.group(1))
            if sv_st > 0:
                cur["spill_store_seen_pos"] = True
            if cur["spill_store_bytes"] is None:
                cur["spill_store_bytes"] = sv_st
            elif sv_st != cur["spill_store_bytes"]:
                cur["has_spill_contradiction"] = True
                cur["spill_store_bytes"] = max(cur["spill_store_bytes"], sv_st)
        msp_l = _PTXAS_SPILL_LD_RE.search(line)
        if msp_l:
            sv_ld = int(msp_l.group(1))
            if sv_ld > 0:
                cur["spill_load_seen_pos"] = True
            if cur["spill_load_bytes"] is None:
                cur["spill_load_bytes"] = sv_ld
            elif sv_ld != cur["spill_load_bytes"]:
                cur["has_spill_contradiction"] = True
                cur["spill_load_bytes"] = max(cur["spill_load_bytes"], sv_ld)

    if cur is not None:
        _finalize(cur)

    if not kernels:
        return {
            "status": "unparsed",
            "evidence": "UNPARSED",
            "n_kernels": 0,
            "any_spill": None,
            "kernels": [],
        }

    parse_errors_top: list[str] = []
    for ke in kernels:
        if ke.get("has_spill_contradiction"):
            parse_errors_top.append(f"contradictory spill line values inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
        if ke.get("has_reg_contradiction"):
            parse_errors_top.append(f"contradictory register counts inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
        if ke.get("has_smem_contradiction"):
            parse_errors_top.append(f"contradictory smem bytes inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
        if ke.get("has_stack_contradiction"):
            parse_errors_top.append(f"contradictory stack frame bytes inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
    all_complete = all(k["evidence"] == "COMPILED" for k in kernels) and not parse_errors_top
    any_complete = any(k["evidence"] == "COMPILED" for k in kernels)
    top_ev = "COMPILED" if all_complete else ("PARTIAL" if any_complete or kernels else "UNPARSED")
    # Never emit any_spill=False on partial/contradictory logs (consistent with _validate_preparsed_ptxas!)
    if any(k["has_register_spill"] is True for k in kernels):
        any_spill: bool | None = True
    elif all_complete and all(k["has_register_spill"] is False for k in kernels):
        any_spill = False
    else:
        any_spill = None

    rep_out: dict[str, Any] = {
        "status": "ok" if all_complete else "partial",
        "evidence": top_ev,
        "threads_per_cta": threads_per_cta,
        "dynamic_smem_bytes": dynamic_smem_bytes,
        "n_kernels": len(kernels),
        "any_spill": any_spill,
        "kernels": kernels,
    }
    if parse_errors_top:
        rep_out["parse_errors"] = parse_errors_top
    return rep_out


def _mem_transfer_info(opcode: str) -> tuple[int | None, int]:
    """Return `(total_bits_or_None, vector_lanes)` from a PTX load/store opcode."""
    toks = opcode.lower().split(".")
    vec = 1
    if "v4" in toks:
        vec = 4
    elif "v2" in toks:
        vec = 2
    elem: int | None = None
    for tok in reversed(toks):
        m = re.fullmatch(r"[busf](8|16|32|64|128)", tok)
        if m:
            elem = int(m.group(1))
            break
        if tok == "bf16":
            elem = 16
            break
    if elem is None:
        return None, vec
    return vec * elem, vec


def _extract_regs(operand: str) -> list[str]:
    return _REG_TOK_RE.findall(operand)


def _is_global_mem_op(opcode: str, kind: str) -> bool:
    """Match `ld.global...`, `wmma.load...global`, etc. cleanly while stripping `::` space modifiers."""
    toks = [t.split("::", 1)[0] for t in opcode.lower().split(".")]
    if toks and toks[0] == kind and "global" in toks[1:]:
        return True
    if kind == "ld" and opcode.lower().startswith("wmma.load.") and "global" in toks[2:]:
        return True
    if kind == "st" and opcode.lower().startswith("wmma.store.") and "global" in toks[2:]:
        return True
    return False


def _is_local_mem_op(opcode: str) -> bool:
    toks = [t.split("::", 1)[0] for t in opcode.lower().split(".")]
    return bool(toks and toks[0] in ("ld", "st") and "local" in toks[1:])


def _is_shared_mem_op(opcode: str) -> tuple[bool, bool]:
    """Return `(is_shared_load, is_shared_store)` handling `::cta`/`::cluster` and `wmma.{load,store}.shared`."""
    low = opcode.lower()
    toks = [t.split("::", 1)[0] for t in low.split(".")]
    if not toks:
        return False, False
    if toks[0] == "ldmatrix" or (toks[0] == "ld" and "shared" in toks[1:]) or (low.startswith("wmma.load.") and "shared" in toks[2:]):
        return True, False
    if toks[0] == "stmatrix" or (toks[0] == "st" and "shared" in toks[1:]) or (low.startswith("wmma.store.") and "shared" in toks[2:]):
        return False, True
    return False, False


def _analyze_basic_block_deps(insts: list[dict[str, Any]]) -> dict[str, Any]:
    """Build an intra-basic-block RAW dependency DAG on PTX virtual registers.

    Strictly operates within a single basic block (never concatenating unrelated loops or mutually
    exclusive branches). Clears accumulation chains on every unconditional non-accumulation write,
    tracks predicate source dependencies, distinguishes serial RAW chains from potential additive
    reduction chains (rejecting Horner recurrences where accumulator is in a multiplier slot),
    and separates unique near-consumed loads from total near-consumer RAW edges.
    """
    last_writer: dict[str, int] = {}
    depths: list[int] = []
    # Map reg -> (serial_fp_chain_len, reassociable_add_chain_len)
    fp_chain: dict[str, int] = {}
    reassoc_chain: dict[str, int] = {}
    # Track transitive dependence set per reg within the block to detect indirect self-dependence
    dep_regs: dict[str, set[str]] = {}

    max_serial_fp = 0
    max_serial_fp_reg: str | None = None
    max_reassoc = 0
    max_reassoc_reg: str | None = None

    ldg_writer_idx: dict[str, set[int]] = {}
    near_load_indices: set[int] = set()
    near_load_edges = 0
    min_ldg_distance: int | None = None

    for idx, ins in enumerate(insts):
        op = str(ins.get("opcode", "")).lower()
        ops = [str(o) for o in (ins.get("operands") or ())]
        pred = ins.get("pred") or ins.get("predicate")
        is_predicated = bool(pred)

        is_no_dst = any(op == p or op.startswith(p) for p in _NO_DST_PREFIXES)
        if not ops:
            dst_regs: list[str] = []
            src_regs: list[str] = []
        elif is_no_dst:
            dst_regs = []
            src_regs = [r for o in ops for r in _extract_regs(o)]
        elif op.startswith("wgmma.mma_async"):
            # Accumulator operand 0 is read-modify-write for wgmma.mma_async (mma.sync has distinct dst & src[3])
            dst_regs = _extract_regs(ops[0])
            src_regs = list(dst_regs) + [r for o in ops[1:] for r in _extract_regs(o)]
        else:
            dst_regs = _extract_regs(ops[0])
            src_regs = [r for o in ops[1:] for r in _extract_regs(o)]

        if is_predicated and isinstance(pred, str):
            src_regs.extend(_extract_regs(pred))

        # Near-distance load-to-use accounting (unique load count vs edge count)
        for sr in src_regs:
            for w_idx in ldg_writer_idx.get(sr, ()):
                dist = idx - w_idx
                if 0 < dist <= 2:
                    near_load_indices.add(w_idx)
                    near_load_edges += 1
                    min_ldg_distance = dist if min_ldg_distance is None else min(min_ldg_distance, dist)

        parent_d = 0
        for sr in src_regs:
            if sr in last_writer:
                parent_d = max(parent_d, depths[last_writer[sr]])
        d = parent_d + 1 if (dst_regs or src_regs) else 0
        depths.append(d)

        # Compute transitive reg dependencies for this write
        cur_deps: set[str] = set(src_regs)
        for sr in src_regs:
            cur_deps.update(dep_regs.get(sr, ()))

        toks = op.split(".")
        is_fp_fma = toks[0] in ("fma", "mad") and any(t in ("f32", "f16", "bf16", "f64") for t in toks[1:])
        is_fp_add = toks[0] == "add" and any(t in ("f32", "f16", "bf16", "f64") for t in toks[1:])

        if (is_fp_fma or is_fp_add) and len(dst_regs) == 1 and not is_predicated:
            dr0 = dst_regs[0]
            # Serial RAW FP dependency chain across ALL source operands before self-dst overwrite
            prev_s = max((fp_chain.get(sr, 0) for sr in src_regs), default=0)
            s_len = prev_s + 1
            fp_chain[dr0] = s_len
            if s_len > max_serial_fp:
                max_serial_fp = s_len
                max_serial_fp_reg = dr0

            # Strict additive-reduction check:
            # - For FMA(d, a, b, c): `d` must appear ONLY in additive slot `c` (`ops[3]`), NOT in `a`/`b` (`ops[1]`,`ops[2]`),
            #   AND neither `a` nor `b` may transitively depend on `d`! (Explicitly rejects Horner `fma d, d, x, c`!)
            # - For ADD(d, a, b): `d` in one operand, other operand independent of `d`.
            is_strict_add_red = False
            if is_fp_fma and len(ops) >= 4:
                a_regs = _extract_regs(ops[1])
                b_regs = _extract_regs(ops[2])
                c_regs = _extract_regs(ops[3])
                mul_deps = set(a_regs) | set(b_regs)
                for mr in list(mul_deps):
                    mul_deps.update(dep_regs.get(mr, ()))
                if dr0 in c_regs and dr0 not in mul_deps:
                    is_strict_add_red = True
            elif is_fp_add and len(ops) >= 3:
                a_regs = _extract_regs(ops[1])
                b_regs = _extract_regs(ops[2])
                if (dr0 in a_regs and dr0 not in b_regs and all(dr0 not in dep_regs.get(r, ()) for r in b_regs)) or (
                    dr0 in b_regs and dr0 not in a_regs and all(dr0 not in dep_regs.get(r, ()) for r in a_regs)
                ):
                    is_strict_add_red = True

            if is_strict_add_red:
                r_len = reassoc_chain.get(dr0, 0) + 1
                reassoc_chain[dr0] = r_len
                if r_len > max_reassoc:
                    max_reassoc = r_len
                    max_reassoc_reg = dr0
            else:
                reassoc_chain.pop(dr0, None)
        else:
            # Any unconditional non-FP-accum write clears prior accumulation chains on dst_regs! (Fixes P1-08)
            if not is_predicated:
                for dr in dst_regs:
                    fp_chain.pop(dr, None)
                    reassoc_chain.pop(dr, None)

        is_ldg = _is_global_mem_op(op, "ld")
        for dr in dst_regs:
            # Always update `last_writer` even for predicated writes so downstream RAW deps are preserved (Fixes R2 P1 #2!)
            last_writer[dr] = idx
            if not is_predicated:
                dep_regs[dr] = cur_deps
                if is_ldg:
                    ldg_writer_idx[dr] = {idx}
                else:
                    ldg_writer_idx.pop(dr, None)
            else:
                dep_regs[dr] = dep_regs.get(dr, set()) | cur_deps
                if is_ldg:
                    ldg_writer_idx.setdefault(dr, set()).add(idx)

    n_ops = len(insts)
    crit_depth = max(depths) if depths else 0
    return {
        "n_ops": n_ops,
        "raw_critical_chain_len": crit_depth,
        "structural_parallelism_ratio": round(float(n_ops) / float(max(1, crit_depth)), 2),
        "max_serial_fp_chain": max_serial_fp,
        "serial_fp_reg": max_serial_fp_reg,
        "max_reassociable_add_chain": max_reassoc,
        "reassociable_add_reg": max_reassoc_reg,
        "near_consumed_load_count": len(near_load_indices),
        "near_load_use_edges": near_load_edges,
        "min_ldg_use_distance": min_ldg_distance,
        "_near_load_global_ids": {
            ("idx", int(insts[li]["idx"])) if isinstance(insts[li], dict) and "idx" in insts[li] else ("obj", id(insts[li]))
            for li in near_load_indices
        },
    }


def _split_straight_line_basic_blocks(insts: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split an instruction sequence into genuine straight-line basic blocks on labels and branch/ret/exit ops (incl. `ret.uni`)."""
    blocks: list[list[dict[str, Any]]] = []
    cur_blk: list[dict[str, Any]] = []
    for ins in insts:
        if (ins.get("labels") or ()) and cur_blk:
            blocks.append(cur_blk)
            cur_blk = []
        cur_blk.append(ins)
        op = str(ins.get("opcode", "")).lower()
        if op in ("bra", "brx", "ret", "exit", "trap") or op.startswith(("bra.", "brx.", "ret.", "exit.", "trap.")):
            blocks.append(cur_blk)
            cur_blk = []
    if cur_blk:
        blocks.append(cur_blk)
    return blocks


def audit_ptx_performance(
    ptx_source: str | Path,
    *,
    arch: str | None = None,
    device: GPU | None = None,
    ptxas_log: str | Path | None = None,
    threads_per_cta: int | None = None,
    dynamic_smem_bytes: int | None = None,
) -> dict[str, Any]:
    """Statically audit PTX instruction counts, per-block virtual-reg RAW chains, ISA match, and optional ptxas log."""
    parsed = parse_ptx_kernels(ptx_source)
    mod_target: str | None = parsed.get("target")

    # Separate module target resolution from explicit deployment target override (preserve mod `.target` `'a'` suffix unless explicit arch overrides)
    explicit_target = arch if arch is not None else (device.arch if device is not None else None)
    mod_dev, mod_known, _ = _resolve_device_for_arch(mod_target)
    if arch is not None:
        resolved_target_str: str | None = arch
    elif device is not None:
        resolved_target_str = mod_target if (mod_known and mod_dev is not None and mod_dev.arch == device.arch) else device.arch
    else:
        resolved_target_str = mod_target
    cap_dev, arch_known, target_has_a_suffix = _resolve_device_for_arch(resolved_target_str)
    if cap_dev is None and device is not None:
        cap_dev = device
        arch_known = True
    cap = get_arch_capability(cap_dev) if cap_dev is not None else None

    kernel_reports: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []

    for entry in parsed.get("kernels") or []:
        kname = str(entry.get("name", "<entry>"))
        insts: list[dict[str, Any]] = list(entry.get("instructions") or [])
        cfg = entry.get("cfg") or {}
        loops = cfg.get("loops") or []
        blocks_raw = cfg.get("blocks") or []
        blocks_by_id: dict[int, dict[str, Any]] = (
            {int(b["id"]): b for b in blocks_raw if isinstance(b, dict) and "id" in b}
            if isinstance(blocks_raw, list)
            else {int(k): v for k, v in blocks_raw.items()}
        )

        # Collect deduplicated per-loop basic-block sets (Fixes R2 P1 #1 & #3: split straight-line blocks & dedup nested loops!)
        loop_inst_indices: set[int] = set()
        loop_header_labels: set[str] = set()
        candidate_blocks: list[list[dict[str, Any]]] = []
        seen_block_sigs: set[tuple[int, int]] = set()

        def _add_candidate_block(b_insns: list[dict[str, Any]]) -> None:
            if not b_insns:
                return
            first_id = int(b_insns[0]["idx"]) if isinstance(b_insns[0], dict) and "idx" in b_insns[0] else id(b_insns[0])
            sig = (first_id, len(b_insns))
            if sig not in seen_block_sigs:
                seen_block_sigs.add(sig)
                candidate_blocks.append(b_insns)

        for lp in loops:
            hdr = lp.get("header")
            if hdr is not None and int(hdr) in blocks_by_id:
                h_insns = blocks_by_id[int(hdr)].get("insns") or []
                if h_insns:
                    loop_header_labels.update(str(lbl) for lbl in (h_insns[0].get("labels") or ()))
            for b_id in lp.get("blocks") or lp.get("body_blocks") or lp.get("nodes") or ():
                blk = blocks_by_id.get(int(b_id))
                if blk and blk.get("insns"):
                    b_insns = list(blk["insns"])
                    _add_candidate_block(b_insns)
                    for bins in b_insns:
                        if isinstance(bins, dict) and "idx" in bins:
                            loop_inst_indices.add(int(bins["idx"]))

        # Fallback back-edge detection split cleanly into straight-line basic blocks!
        if not loop_inst_indices and insts:
            label_pos: dict[str, int] = {}
            for ii, ins in enumerate(insts):
                for lbl in ins.get("labels") or ():
                    label_pos[str(lbl)] = ii
            for ii, ins in enumerate(insts):
                op = str(ins.get("opcode", "")).lower()
                if op == "bra" or op.startswith("bra."):
                    for o in ins.get("operands") or ():
                        tgt = str(o).strip().rstrip(";")
                        if tgt in label_pos and label_pos[tgt] < ii:
                            loop_header_labels.add(tgt)
                            for sub_blk in _split_straight_line_basic_blocks(insts[label_pos[tgt] : ii + 1]):
                                _add_candidate_block(sub_blk)
                            for jj in range(label_pos[tgt], ii + 1):
                                loop_inst_indices.add(jj)

        if not candidate_blocks:
            if blocks_by_id:
                for b in blocks_by_id.values():
                    if b.get("insns"):
                        _add_candidate_block(list(b["insns"]))
            elif insts:
                for sub_blk in _split_straight_line_basic_blocks(insts):
                    _add_candidate_block(sub_blk)

        mix = {
            "tensor_core_mma": 0,
            "fp32_alu": 0,
            "fp64_alu": 0,
            "sfu": 0,
            "int_alu": 0,
            "int_div_rem_in_loop_unsigned": 0,
            "int_div_rem_in_loop_signed": 0,
            "global_load": 0,
            "global_store": 0,
            "global_vec128": 0,
            "global_vec64": 0,
            "global_scalar64": 0,
            "global_vec32": 0,
            "global_scalar_le32": 0,
            "global_unknown_width": 0,
            "shared_load": 0,
            "shared_store": 0,
            "explicit_local_memory_ops": 0,
            "explicit_local_memory_in_loop": 0,
            "async_copy_data": 0,
            "sync_and_async_wait": 0,
            "pred_non_backedge_branch_in_loop": 0,
        }
        findings: list[dict[str, Any]] = []
        wait_group_zero_in_loop = 0
        has_wgmma_op = False
        has_tcgen05_op = False
        cache_hinted_loads = 0
        unsigned_pow2_div_in_loop = 0

        for ii, ins in enumerate(insts):
            op = str(ins.get("opcode", "")).lower()
            toks = op.split(".")
            ops = [str(o) for o in (ins.get("operands") or ())]
            in_loop = ii in loop_inst_indices
            pred = ins.get("pred") or ins.get("predicate")

            # Strict opcode classification (distinguishes wmma.mma vs wmma.load/store and cp.async.bulk sync ops)
            if op.startswith("wgmma.mma_async") or op.startswith("mma.") or op.startswith("wmma.mma") or op.startswith("tcgen05.mma"):
                mix["tensor_core_mma"] += 1
                if op.startswith("wgmma."):
                    has_wgmma_op = True
                if op.startswith("tcgen05."):
                    has_tcgen05_op = True
            elif (
                op.startswith("bar.") or op.startswith("barrier.") or op.startswith("mbarrier.")
                or op.startswith("fence.") or op.startswith("membar.")
                or op.startswith("wgmma.commit_group") or op.startswith("wgmma.wait_group") or op.startswith("wgmma.fence")
                or op.startswith(("cp.async.commit_group", "cp.async.wait_group", "cp.async.wait_all"))
                or op.startswith(("cp.async.bulk.commit_group", "cp.async.bulk.wait_group", "cp.async.bulk.wait_all", "cp.async.mbarrier.arrive"))
            ):
                mix["sync_and_async_wait"] += 1
                if in_loop and op.startswith(("cp.async.wait_group", "cp.async.bulk.wait_group")):
                    raw_txt = f"{op} {' '.join(ops)}"
                    mw = _WAIT_GROUP_RE.search(raw_txt)
                    if mw and int(mw.group(1)) == 0:
                        wait_group_zero_in_loop += 1
            elif op.startswith("cp.async"):
                mix["async_copy_data"] += 1
            elif _is_local_mem_op(op):
                mix["explicit_local_memory_ops"] += 1
                if in_loop:
                    mix["explicit_local_memory_in_loop"] += 1
            elif _is_global_mem_op(op, "ld") or _is_global_mem_op(op, "st"):
                is_ld = _is_global_mem_op(op, "ld")
                if is_ld:
                    mix["global_load"] += 1
                    if any(h in toks for h in ("ca", "cg", "cs", "nc")) or "l2::" in op:
                        cache_hinted_loads += 1
                else:
                    mix["global_store"] += 1
                bits, vlanes = _mem_transfer_info(op)
                if bits is None:
                    mix["global_unknown_width"] += 1
                elif bits >= 128:
                    mix["global_vec128"] += 1
                elif bits == 64:
                    if vlanes > 1:
                        mix["global_vec64"] += 1
                    else:
                        mix["global_scalar64"] += 1
                elif bits == 32 and vlanes > 1:
                    mix["global_vec32"] += 1
                else:
                    mix["global_scalar_le32"] += 1
            elif any(_is_shared_mem_op(op)):
                sh_ld, sh_st = _is_shared_mem_op(op)
                if sh_ld:
                    mix["shared_load"] += 1
                if sh_st:
                    mix["shared_store"] += 1
            elif toks[0] in ("ex2", "lg2", "rcp", "rsqrt", "sqrt", "sin", "cos", "tanh"):
                mix["sfu"] += 1
            elif toks[0] in ("div", "rem"):
                if any(t in ("f32", "f64", "f16") for t in toks[1:]):
                    mix["sfu"] += 1
                else:
                    mix["int_alu"] += 1
                    if in_loop:
                        is_unsigned = any(t.startswith("u") for t in toks[1:])
                        is_signed = any(t.startswith("s") for t in toks[1:])
                        if is_unsigned:
                            mix["int_div_rem_in_loop_unsigned"] += 1
                            if len(ops) >= 3:
                                div_val = _parse_ptx_int_literal(ops[2])
                                if div_val is not None and div_val > 0 and (div_val & (div_val - 1)) == 0:
                                    unsigned_pow2_div_in_loop += 1
                        elif is_signed:
                            mix["int_div_rem_in_loop_signed"] += 1
            elif toks[0] in ("fma", "mad", "mul", "add", "sub"):
                if "f64" in toks[1:]:
                    mix["fp64_alu"] += 1
                elif any(t in ("f32", "f16", "bf16") for t in toks[1:]):
                    mix["fp32_alu"] += 1
                else:
                    mix["int_alu"] += 1
            elif toks[0] in ("shl", "shr", "and", "or", "xor"):
                mix["int_alu"] += 1

            # Flag only non-back-edge conditional branches inside loops
            if in_loop and pred and (op == "bra" or op.startswith("bra.")):
                tgt = ops[0].strip().rstrip(";") if ops else ""
                if tgt not in loop_header_labels:
                    mix["pred_non_backedge_branch_in_loop"] += 1

        # Per-basic-block RAW dependency analysis with independent per-metric maxima & unique load union (Fixes R2 P1 #3!)
        block_deps = [_analyze_basic_block_deps(blk) for blk in candidate_blocks if blk]
        if block_deps:
            best_fp = max(block_deps, key=lambda d: d["max_serial_fp_chain"])
            best_reassoc = max(block_deps, key=lambda d: d["max_reassociable_add_chain"])
            best_crit = max(block_deps, key=lambda d: d["raw_critical_chain_len"])
            min_dists = [d["min_ldg_use_distance"] for d in block_deps if d["min_ldg_use_distance"] is not None]
            uniq_near_loads: set[Any] = set()
            for d in block_deps:
                uniq_near_loads.update(d.get("_near_load_global_ids") or ())
            tot_near_edges = sum(d["near_load_use_edges"] for d in block_deps)
            dep_summary = {
                "n_ops": sum(d["n_ops"] for d in block_deps),
                "blocks_analyzed": len(block_deps),
                "raw_critical_chain_len": best_crit["raw_critical_chain_len"],
                "structural_parallelism_ratio": best_crit["structural_parallelism_ratio"],
                "max_serial_fp_chain": best_fp["max_serial_fp_chain"],
                "serial_fp_reg": best_fp["serial_fp_reg"],
                "max_reassociable_add_chain": best_reassoc["max_reassociable_add_chain"],
                "reassociable_add_reg": best_reassoc["reassociable_add_reg"],
                "reassociable_add_block_parallelism": best_reassoc["structural_parallelism_ratio"],
                "near_consumed_load_count": len(uniq_near_loads),
                "near_load_use_edges": tot_near_edges,
                "min_ldg_use_distance": min(min_dists) if min_dists else None,
            }
        else:
            dep_summary = {
                "n_ops": 0, "blocks_analyzed": 0, "raw_critical_chain_len": 0, "structural_parallelism_ratio": 1.0,
                "max_serial_fp_chain": 0, "serial_fp_reg": None,
                "max_reassociable_add_chain": 0, "reassociable_add_reg": None,
                "reassociable_add_block_parallelism": 1.0,
                "near_consumed_load_count": 0, "near_load_use_edges": 0, "min_ldg_use_distance": None,
            }

        # Emit semantically safe, non-overclaiming static observations
        if mix["explicit_local_memory_ops"] > 0:
            in_lp_n = mix["explicit_local_memory_in_loop"]
            findings.append(
                {
                    "code": "PTX-PERF-LOCAL-MEM",
                    "severity": "high" if in_lp_n > 0 else "medium",
                    "kernel": kname,
                    "message": (
                        f"Detected {mix['explicit_local_memory_ops']} explicit PTX local-memory op(s) "
                        f"({in_lp_n} inside loop). Note: PTX local ops indicate thread-private local storage "
                        "(or pre-ptxas spills); verify actual compiler spills with `ptxas --verbose`."
                    ),
                    "fix": "Inspect whether local arrays can stay in registers/SMEM, and verify `spill stores/loads == 0` in `ptxas --verbose`.",
                    "evidence": "STATIC",
                }
            )
        if cap is not None:
            if has_wgmma_op and (not cap.has_wgmma or (cap.arch == "sm90" and not target_has_a_suffix)):
                findings.append(
                    {
                        "code": "PTX-PERF-ISA-WGMMA-UNSUPPORTED",
                        "severity": "high",
                        "kernel": kname,
                        "message": f"Kernel uses Hopper `wgmma` instructions, which require `sm_90a` and are unsupported on target `{resolved_target_str or cap.arch}`.",
                        "fix": f"Lower MMA to `{cap.mma_atom('bf16')[0]}` on `{cap.arch}` or compile for `sm_90a` on H100/H200.",
                        "evidence": "STATIC",
                    }
                )
            if has_tcgen05_op and not cap.has_tcgen05:
                findings.append(
                    {
                        "code": "PTX-PERF-ISA-TCGEN05-UNSUPPORTED",
                        "severity": "high",
                        "kernel": kname,
                        "message": f"Kernel uses datacenter Blackwell `tcgen05` instructions, unsupported on `{cap.arch}`.",
                        "fix": f"Use `{cap.mma_atom('bf16')[0]}` + TMA (`cp.async.bulk`) on `{cap.arch}`.",
                        "evidence": "STATIC",
                    }
                )

        # Global memory width observation (NO unconditional float4/max_contiguous claim — Fixes P0-04!)
        tot_gmem = mix["global_load"] + mix["global_store"]
        if tot_gmem >= 2 and mix["global_vec128"] == 0 and mix["global_vec64"] == 0 and mix["global_vec32"] == 0 and mix["global_scalar_le32"] >= tot_gmem:
            findings.append(
                {
                    "code": "PTX-PERF-SCALAR-GMEM",
                    "severity": "low",
                    "kernel": kname,
                    "message": (
                        f"All {tot_gmem} global memory ops are <=32-bit scalar (`0` vectorized ops). "
                        "Note: 32 contiguous FP32 lanes already coalesce to 128B transactions; widening to 128-bit "
                        "vector loads is only beneficial and legal when 16B alignment, contiguity, and safe tail bounds hold."
                    ),
                    "fix": "Only consider 128-bit vector loads after verifying 16B base/stride alignment, contiguous elements, and safe tail handling (never drop boundary masks).",
                    "evidence": "STATIC",
                }
            )

        # Serial FP RAW chain vs strict additive reduction candidate (Fixes P0-02!)
        if dep_summary["max_reassociable_add_chain"] >= 4:
            findings.append(
                {
                    "code": "PTX-PERF-REDUCTION-CHAIN-CANDIDATE",
                    "severity": "low",
                    "kernel": kname,
                    "message": (
                        f"Observed a {dep_summary['max_reassociable_add_chain']}-deep single-accumulator additive FP chain "
                        f"on `{dep_summary['reassociable_add_reg']}` inside a single basic block (structural parallelism={dep_summary['reassociable_add_block_parallelism']})."
                    ),
                    "fix": (
                        "Potential multi-accumulator unrolling candidate ONLY if operands are independent across iterations, "
                        "floating-point reassociation is permitted, and numerical parity is re-verified."
                    ),
                    "evidence": "DERIVED",
                }
            )
        elif dep_summary["max_serial_fp_chain"] >= 4:
            findings.append(
                {
                    "code": "PTX-PERF-SERIAL-FP-RAW-CHAIN",
                    "severity": "low",
                    "kernel": kname,
                    "message": (
                        f"Observed a {dep_summary['max_serial_fp_chain']}-deep serial FP RAW dependency chain on "
                        f"`{dep_summary['serial_fp_reg']}` (may be a non-reassociable recurrence such as Horner evaluation; "
                        "do NOT split into independent accumulators without proving algebraic equivalence)."
                    ),
                    "fix": "Diagnostic only: check whether independent parallel work (e.g. multiple outputs/rows) can be interleaved without altering recurrence semantics.",
                    "evidence": "DERIVED",
                }
            )

        # Near load-to-use observation (distinct load count vs edge count, no global cp.async suppression — Fixes P1-10!)
        tot_near_loads = int(dep_summary["near_consumed_load_count"])
        tot_near_edges = int(dep_summary["near_load_use_edges"])
        if tot_near_loads >= 2:
            findings.append(
                {
                    "code": "PTX-PERF-NEAR-LDG-USE",
                    "severity": "low",
                    "kernel": kname,
                    "message": (
                        f"Found {tot_near_loads} unique `ld.global` op(s) ({tot_near_edges} RAW edge(s)) consumed within "
                        "<=2 virtual PTX instructions. Note: `ptxas` may reschedule instructions in SASS."
                    ),
                    "fix": "Inspect SASS/NCU long-scoreboard stalls; if confirmed memory-latency bound, consider multi-stage software pipelining or higher occupancy.",
                    "evidence": "DERIVED",
                }
            )

        # wait_group 0 observation (NO blind relaxation to wait_group 1/2 — Fixes P0-01!)
        if wait_group_zero_in_loop > 0:
            findings.append(
                {
                    "code": "PTX-PERF-WAIT-GROUP-ZERO",
                    "severity": "low",
                    "kernel": kname,
                    "message": (
                        f"Observed {wait_group_zero_in_loop} `cp.async.wait_group 0` instruction(s) inside a loop "
                        "(waits for all committed async groups before proceeding)."
                    ),
                    "fix": (
                        "Do NOT blindly relax `wait_group 0` on single-buffered or immediate-consume loops (causes data races). "
                        "Only overlap stages after introducing >=2 distinct SMEM buffers and proving complete(P_i) < read(C_i) < overwrite(P_{i+S})."
                    ),
                    "evidence": "STATIC",
                }
            )

        # Integer div/rem in loop (strictly separates unsigned power-of-two vs signed — Fixes P0-03!)
        tot_int_div = mix["int_div_rem_in_loop_unsigned"] + mix["int_div_rem_in_loop_signed"]
        if tot_int_div > 0:
            if mix["int_div_rem_in_loop_signed"] > 0:
                div_fix = (
                    "Contains SIGNED integer `div`/`rem` — do NOT blindly replace with arithmetic shifts/bitmasks "
                    "(not equivalent for negative dividends, e.g. `-3 / 2 == -1 != -2`, `-3 % 2 == -1 != 1`). "
                    "First check SASS to see if `ptxas` already strength-reduced constant divisors; only optimize with proven non-negative bounds or truncation-toward-zero bias."
                )
            elif unsigned_pow2_div_in_loop > 0:
                div_fix = (
                    f"Contains {unsigned_pow2_div_in_loop} unsigned power-of-two constant `div`/`rem` op(s) where "
                    "`shr`/`and` is algebraically exact (check if `ptxas` already lowered it in SASS)."
                )
            else:
                div_fix = "Check SASS to verify whether `ptxas` already strength-reduced constant unsigned divisors; hoist invariant reciprocals when dynamic."
            findings.append(
                {
                    "code": "PTX-PERF-INT-DIV-IN-LOOP",
                    "severity": "low",
                    "kernel": kname,
                    "message": (
                        f"Observed {tot_int_div} integer `div`/`rem` op(s) in loop "
                        f"(unsigned={mix['int_div_rem_in_loop_unsigned']}, signed={mix['int_div_rem_in_loop_signed']})."
                    ),
                    "fix": div_fix,
                    "evidence": "STATIC",
                }
            )

        # Synchronous global->shared staging check requires BOTH global_load AND shared_store!
        if cap is not None and cap.has_cp_async and mix["global_load"] >= 4 and mix["shared_store"] >= 2 and mix["async_copy_data"] == 0:
            findings.append(
                {
                    "code": "PTX-PERF-SYNC-GMEM-TO-SMEM",
                    "severity": "low",
                    "kernel": kname,
                    "message": f"Observed {mix['global_load']} `ld.global` + {mix['shared_store']} `st.shared` with 0 `cp.async`/TMA copy ops on `{cap.arch}`.",
                    "fix": "If staging contiguous tiles from global memory to shared memory, evaluate `cp.async` / TMA multi-stage buffering (with explicit barrier/overwrite ordering).",
                    "evidence": "STATIC",
                }
            )

        all_findings.extend(findings)
        kernel_reports.append(
            {
                "kernel": kname,
                "n_instructions": len(insts),
                "has_loop": bool(loop_inst_indices),
                "loop_instructions": len(loop_inst_indices),
                "instruction_mix": mix,
                "cache_hinted_loads": cache_hinted_loads,
                "dependency_analysis": dep_summary,
                "findings": findings,
            }
        )

    # Strict kernel-identity binding for optional ptxas_log (Fixes P1-01 & P1-02!)
    ptxas_rep = (
        parse_ptxas_log(
            ptxas_log,
            threads_per_cta=threads_per_cta,
            dynamic_smem_bytes=dynamic_smem_bytes,
            device=cap_dev,
        )
        if ptxas_log is not None
        else None
    )
    ptx_entry_names = {kr["kernel"] for kr in kernel_reports}
    matched_ptxas: list[dict[str, Any]] = []
    unmatched_ptxas: list[dict[str, Any]] = []
    eff_target_canon = _canon_ptx_arch(resolved_target_str)
    eff_base_canon = _canon_ptx_arch(cap.arch) if cap is not None else None
    if ptxas_rep is not None:
        for pk in ptxas_rep["kernels"]:
            pk_name = pk.get("kernel")
            pk_arch_c = _canon_ptx_arch(pk.get("target_arch"))
            arch_compat = True
            if pk_arch_c is not None:
                if eff_target_canon is not None:
                    arch_compat = pk_arch_c == eff_target_canon
                elif eff_base_canon is not None:
                    arch_compat = pk_arch_c.rstrip("a") == eff_base_canon.rstrip("a")
            if pk_name is not None and pk_name in ptx_entry_names and arch_compat:
                matched_ptxas.append({**pk, "binding": "MATCHED_BY_NAME"})
                if pk.get("has_register_spill") is True:
                    all_findings.append(
                        {
                            "code": "PTXAS-COMPILED-SPILL",
                            "severity": "high",
                            "kernel": pk_name,
                            "message": (
                                f"Matched `ptxas` spill on `{pk_name}`: {pk['spill_store_bytes']} B spill stores / "
                                f"{pk['spill_load_bytes']} B spill loads ({pk['registers']} regs)."
                            ),
                            "fix": (
                                f"Reduce live registers below {pk['next_reg_cliff_down']} regs/thread or lower tile/stages."
                                if pk.get("next_reg_cliff_down")
                                else "Reduce live registers or lower tile/stages and re-check `ptxas --verbose`."
                            ),
                            "evidence": "COMPILED",
                        }
                    )
            elif pk_name is not None and pk_name in ptx_entry_names and not arch_compat:
                unmatched_ptxas.append({**pk, "binding": "UNMATCHED_ARCH_MISMATCH"})
            else:
                unmatched_ptxas.append({**pk, "binding": "UNMATCHED"})

    if ptxas_rep is None:
        ptxas_ev = "UNAVAILABLE"
    elif not matched_ptxas:
        ptxas_ev = "UNMATCHED" if ptxas_rep["n_kernels"] > 0 else ptxas_rep["evidence"]
    elif all(m["evidence"] == "COMPILED" for m in matched_ptxas):
        ptxas_ev = "COMPILED"
    else:
        ptxas_ev = "PARTIAL"

    # Aggregate theoretical occupancy evidence across ALL matched kernels (never blindly take [0]! Fixes R2 P1 #6!)
    if not matched_ptxas:
        occ_ev_agg = "UNAVAILABLE"
    else:
        ev_set = {str(m.get("occupancy_evidence", "UNAVAILABLE")) for m in matched_ptxas}
        if ev_set == {"DERIVED"}:
            occ_ev_agg = "DERIVED"
        elif "DERIVED" in ev_set or "ESTIMATED" in ev_set:
            occ_ev_agg = "ESTIMATED"
        else:
            occ_ev_agg = "UNAVAILABLE"

    ptx_parse_status = str(parsed.get("status") or "ok")
    ptx_parse_errors = list(parsed.get("parse_errors") or [])
    if ptx_parse_status == "parse_error" or ptx_parse_errors:
        instr_ev = "PARTIAL" if kernel_reports else "UNPARSED"
    else:
        instr_ev = "STATIC"

    out_audit: dict[str, Any] = {
        "status": "parse_error" if (ptx_parse_status == "parse_error" or (ptx_parse_errors and not kernel_reports)) else ("partial" if ptx_parse_errors else "ok"),
        "target_arch": cap.arch if cap is not None else "UNKNOWN",
        "target_arch_known": bool(arch_known),
        "module_ptx_target": mod_target,
        "requested_target": explicit_target,
        "n_kernels": len(kernel_reports),
        "n_findings": len(all_findings),
        "high_severity_count": sum(1 for f in all_findings if f["severity"] == "high"),
        "kernels": kernel_reports,
        "ptxas_compiled": ptxas_rep,
        "matched_ptxas_kernels": matched_ptxas,
        "unmatched_ptxas_kernels": unmatched_ptxas,
        "findings": all_findings,
        "evidence": {
            "instruction_counts_and_local_ops": instr_ev,
            "per_block_virtual_reg_raw_chains": "DERIVED" if kernel_reports else "UNAVAILABLE",
            "ptxas_registers_and_spills": ptxas_ev,
            "theoretical_occupancy": occ_ev_agg,
            "caveat": (
                "PTX is virtual assembly prior to ptxas SASS lowering and register allocation; "
                "provide a matched `ptxas --verbose` log (plus launch threads_per_cta and dynamic_smem_bytes) "
                "for compiled register/spill evidence."
            ),
        },
    }
    if ptx_parse_errors:
        out_audit["parse_errors"] = ptx_parse_errors
    return out_audit


_BLOCK_PARAM_NAMES = frozenset({"XBLOCK", "RBLOCK", "YBLOCK", "BLOCK_M", "BLOCK_N", "BLOCK_K"})
_LANE_INDEX_NAMES = frozenset({"xindex", "rindex", "xoffset", "roffset", "lane", "offs", "tid"})


def _ast_dotted_name(expr: ast.AST | None) -> str:
    parts: list[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return ""
    return ".".join(reversed(parts))


_ALLOWED_TRITON_KERNEL_DECORATORS = frozenset(
    {
        "jit",
        "autotune",
        "heuristics",
        "triton.jit",
        "triton.autotune",
        "triton.heuristics",
        "tl.jit",
        "tl.autotune",
        "tl.heuristics",
        "triton.runtime.jit.jit",
        "triton.runtime.autotuner.autotune",
        "triton.runtime.autotuner.heuristics",
    }
)
_ALLOWED_TRITON_HEURISTICS_PREFIXES = (
    "triton_heuristics.",
    "inductor_heuristics.",
    "torch._inductor.runtime.triton_heuristics.",
    "torch._inductor.triton_heuristics.",
)
_ALLOWED_TRITON_HEURISTICS_FUNCS = frozenset(
    {
        "pointwise",
        "reduction",
        "persistent_reduction",
        "cooperative_reduction",
        "template",
        "foreach",
        "grid",
        "user_autotune",
        "autotune",
        "heuristics",
        "split_scan",
    }
)


def _is_allowed_triton_decorator_name(dotted: str) -> bool:
    if not dotted:
        return False
    if dotted in _ALLOWED_TRITON_KERNEL_DECORATORS:
        return True
    for pref in _ALLOWED_TRITON_HEURISTICS_PREFIXES:
        if dotted.startswith(pref):
            suffix = dotted[len(pref) :]
            if suffix in _ALLOWED_TRITON_HEURISTICS_FUNCS:
                return True
    return False


def _is_triton_kernel_decorator(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return _is_allowed_triton_decorator_name(_ast_dotted_name(target))


def _const_pos_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool) and node.value > 0:
        return int(node.value)
    return None


_ALLOWED_TRITON_CONFIG_CTORS = frozenset(
    {
        "Config",
        "triton.Config",
        "triton.runtime.Config",
        "triton.runtime.autotuner.Config",
        "triton.autotuner.Config",
    }
)


def _extract_dict_meta_checked(node: ast.Dict) -> tuple[dict[str, int], bool]:
    """Extract statically certain positive-int config metadata in evaluation order; later `**unpack`/dynamic keys invalidate earlier values (kills R10 P1-16!)."""
    out: dict[str, int] = {}
    has_dynamic = False
    for k_node, v_node in zip(node.keys, node.values):
        if k_node is None or not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            # `**unpack` or dynamic key expression (e.g. `key_name: 256`) can overwrite ANY previously set constant key!
            out.clear()
            has_dynamic = True
            continue
        k_str = k_node.value
        if k_str in ("num_warps", "num_stages") or k_str in _BLOCK_PARAM_NAMES:
            iv = _const_pos_int(v_node)
            if iv is not None:
                out[k_str] = iv
            else:
                out.pop(k_str, None)
                has_dynamic = True
    return out, has_dynamic


def _extract_dict_meta(node: ast.Dict) -> dict[str, int]:
    out, _ = _extract_dict_meta_checked(node)
    return out


def _is_triton_config_decorator(dec_name: str) -> bool:
    """Allowlist genuine Triton / TorchInductor launch-config decorators with exact namespace & method checks."""
    return _is_allowed_triton_decorator_name(dec_name)


def _extract_decorator_configs(decorators: list[ast.AST]) -> list[dict[str, Any]]:
    """Extract per-configuration launch tuples (`num_warps`, `num_stages`, block sizes) via AST without collapsing autotune lists."""
    configs: list[dict[str, Any]] = []

    def _parse_config_call(call: ast.Call) -> dict[str, Any]:
        cfg: dict[str, Any] = {"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": False}
        # Only recognize allowlisted Triton Config constructors — arbitrary helpers like `make_config(...)` stay dynamic!
        ctor_name = _ast_dotted_name(call.func)
        if ctor_name not in _ALLOWED_TRITON_CONFIG_CTORS:
            cfg["unparsed_or_dynamic"] = True
            return cfg
        # Triton Config signature: Config(kwargs, num_warps=4, num_stages=2, num_ctas=1, ...)
        # Track explicit positional/keyword presence separately from static value so `kwargs` NEVER overwrites a dynamic explicit arg (order-invariant; kills R12 P1-11!)
        explicit_warps_arg = False
        explicit_stages_arg = False
        kwargs_warps: int | None = None
        kwargs_stages: int | None = None
        has_star_kw_cfg = False
        # Stop positional parameter slot assignment upon encountering `*starred` arg (shifts all subsequent positional slots; kills R13 P2-09!)
        for arg_i, arg_node in enumerate(call.args):
            if isinstance(arg_node, ast.Starred):
                cfg["unparsed_or_dynamic"] = True
                break
            if arg_i == 0:
                if isinstance(arg_node, ast.Dict):
                    meta, d_dyn = _extract_dict_meta_checked(arg_node)
                    for bk, bv in meta.items():
                        if bk in _BLOCK_PARAM_NAMES:
                            cfg["blocks"][bk] = bv
                        elif bk == "num_warps":
                            kwargs_warps = bv
                        elif bk == "num_stages":
                            kwargs_stages = bv
                    if d_dyn:
                        cfg["unparsed_or_dynamic"] = True
                else:
                    cfg["unparsed_or_dynamic"] = True
            elif arg_i == 1:
                explicit_warps_arg = True
                iv_w = _const_pos_int(arg_node)
                if iv_w is not None:
                    cfg["num_warps"] = iv_w
                else:
                    cfg["num_warps"] = None
                    cfg["unparsed_or_dynamic"] = True
            elif arg_i == 2:
                explicit_stages_arg = True
                iv_s = _const_pos_int(arg_node)
                if iv_s is not None:
                    cfg["num_stages"] = iv_s
                else:
                    cfg["num_stages"] = None
                    cfg["unparsed_or_dynamic"] = True
        for kw in call.keywords:
            if kw.arg is None:
                has_star_kw_cfg = True
                cfg["num_warps"] = None
                cfg["num_stages"] = None
                cfg["blocks"].clear()
                cfg["unparsed_or_dynamic"] = True
                continue
            if kw.arg == "kwargs":
                if isinstance(kw.value, ast.Dict):
                    meta, d_dyn = _extract_dict_meta_checked(kw.value)
                    for bk, bv in meta.items():
                        if bk in _BLOCK_PARAM_NAMES:
                            cfg["blocks"][bk] = bv
                        elif bk == "num_warps":
                            kwargs_warps = bv
                        elif bk == "num_stages":
                            kwargs_stages = bv
                    if d_dyn:
                        cfg["unparsed_or_dynamic"] = True
                else:
                    cfg["unparsed_or_dynamic"] = True
            elif kw.arg in ("num_warps", "num_stages"):
                if kw.arg == "num_warps":
                    explicit_warps_arg = True
                else:
                    explicit_stages_arg = True
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    cfg[kw.arg] = iv
                else:
                    cfg[kw.arg] = None
                    cfg["unparsed_or_dynamic"] = True
            elif kw.arg in _BLOCK_PARAM_NAMES:
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    cfg["blocks"][kw.arg] = iv
                else:
                    cfg["blocks"].pop(kw.arg, None)
                    cfg["unparsed_or_dynamic"] = True
        if not has_star_kw_cfg:
            if not explicit_warps_arg and kwargs_warps is not None:
                cfg["num_warps"] = kwargs_warps
            if not explicit_stages_arg and kwargs_stages is not None:
                cfg["num_stages"] = kwargs_stages
        if cfg["num_warps"] is None and cfg["num_stages"] is None and not cfg["blocks"]:
            cfg["unparsed_or_dynamic"] = True
        return cfg

    for dec in decorators:
        if not isinstance(dec, ast.Call):
            continue
        dec_name = _ast_dotted_name(dec.func)
        if not _is_triton_config_decorator(dec_name):
            # Ignore arbitrary third-party decorators like `@other_library.configure(num_warps=32)` (kills R6 P1-15!)
            continue
        found_list = False
        # Inspect explicit `configs=[...]` (e.g. `@triton.autotune(configs=[triton.Config(...), ...])`)
        seq_nodes: list[ast.AST] = []
        dynamic_configs_expr = False
        is_autotune_dec = dec_name in ("autotune", "triton.autotune", "tl.autotune", "triton.runtime.autotuner.autotune")
        if is_autotune_dec and dec.args:
            if isinstance(dec.args[0], (ast.List, ast.Tuple)):
                seq_nodes.append(dec.args[0])
            else:
                dynamic_configs_expr = True
        has_star_kwargs = False
        for kw in dec.keywords:
            if kw.arg is None:
                has_star_kwargs = True
            elif kw.arg == "configs":
                if isinstance(kw.value, (ast.List, ast.Tuple)):
                    seq_nodes.append(kw.value)
                else:
                    dynamic_configs_expr = True
        if has_star_kwargs and (is_autotune_dec or bool(seq_nodes)):
            dynamic_configs_expr = True
        for seq in seq_nodes:
            elts = getattr(seq, "elts", ())
            if len(elts) == 0:
                configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True, "empty_configs": True})
                found_list = True
            for elt in elts:
                if isinstance(elt, ast.Call):
                    configs.append(_parse_config_call(elt))
                    found_list = True
                elif isinstance(elt, ast.Dict):
                    meta, has_dyn = _extract_dict_meta_checked(elt)
                    configs.append(
                        {
                            "blocks": {k: v for k, v in meta.items() if k in _BLOCK_PARAM_NAMES},
                            "num_warps": meta.get("num_warps"),
                            "num_stages": meta.get("num_stages"),
                            "unparsed_or_dynamic": bool(has_dyn or not meta),
                        }
                    )
                    found_list = True
                else:
                    configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
                    found_list = True
        if dynamic_configs_expr:
            configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
            found_list = True

        # Always inspect explicit direct kwargs (`num_warps`, `num_stages`, `triton_meta`, block params);
        # direct kwargs take precedence over `triton_meta` regardless of keyword order, clearing stale `triton_meta` candidates on dynamic override (kills R12 P2-08!)
        single: dict[str, Any] = {"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": False}
        direct_warps_set = False
        direct_stages_set = False
        direct_blocks_set: set[str] = set()
        tm_meta_warps: int | None = None
        tm_meta_stages: int | None = None
        tm_meta_blocks: dict[str, int] = {}
        for kw in dec.keywords:
            if kw.arg == "configs":
                continue
            if kw.arg is None:
                # `**dynamic_kwargs` can overwrite any static launch config! (kills R6 P2-10!)
                single["unparsed_or_dynamic"] = True
            elif kw.arg in ("num_warps", "num_stages"):
                if kw.arg == "num_warps":
                    direct_warps_set = True
                else:
                    direct_stages_set = True
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    single[kw.arg] = iv
                else:
                    single[kw.arg] = None
                    single["unparsed_or_dynamic"] = True
            elif kw.arg == "triton_meta":
                if not isinstance(kw.value, ast.Dict):
                    single["unparsed_or_dynamic"] = True
                else:
                    meta, meta_dyn = _extract_dict_meta_checked(kw.value)
                    if meta_dyn:
                        single["unparsed_or_dynamic"] = True
                    if meta.get("num_warps") is not None:
                        tm_meta_warps = meta["num_warps"]
                    if meta.get("num_stages") is not None:
                        tm_meta_stages = meta["num_stages"]
                    for bk, bv in meta.items():
                        if bk in _BLOCK_PARAM_NAMES:
                            tm_meta_blocks[bk] = bv
                    # Evaluate nested `triton_meta["configs"]` in exact Python dict key-override order (last key wins; `**unpack`/dynamic key clears earlier configs! Kills R11 P1-13!)
                    tm_configs: list[dict[str, Any]] = []
                    tm_configs_dynamic = False
                    for mk, mv in zip(kw.value.keys, kw.value.values):
                        if mk is None or not (isinstance(mk, ast.Constant) and isinstance(mk.value, str)):
                            tm_configs.clear()
                            tm_configs_dynamic = True
                            continue
                        if mk.value == "configs":
                            tm_configs = []
                            tm_configs_dynamic = False
                            if isinstance(mv, (ast.List, ast.Tuple)):
                                if len(mv.elts) == 0:
                                    tm_configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True, "empty_configs": True})
                                for elt in mv.elts:
                                    if isinstance(elt, ast.Call):
                                        tm_configs.append(_parse_config_call(elt))
                                    elif isinstance(elt, ast.Dict):
                                        m2, m2_dyn = _extract_dict_meta_checked(elt)
                                        tm_configs.append(
                                            {
                                                "blocks": {k: v for k, v in m2.items() if k in _BLOCK_PARAM_NAMES},
                                                "num_warps": m2.get("num_warps"),
                                                "num_stages": m2.get("num_stages"),
                                                "unparsed_or_dynamic": bool(m2_dyn or not m2),
                                            }
                                        )
                                    else:
                                        tm_configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
                            else:
                                tm_configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
                    configs.extend(tm_configs)
                    if tm_configs_dynamic:
                        configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
            elif kw.arg in _BLOCK_PARAM_NAMES:
                direct_blocks_set.add(kw.arg)
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    single["blocks"][kw.arg] = iv
                else:
                    single["blocks"].pop(kw.arg, None)
                    single["unparsed_or_dynamic"] = True
        if not direct_warps_set and tm_meta_warps is not None:
            single["num_warps"] = tm_meta_warps
        if not direct_stages_set and tm_meta_stages is not None:
            single["num_stages"] = tm_meta_stages
        for bk, bv in tm_meta_blocks.items():
            if bk not in direct_blocks_set:
                single["blocks"][bk] = bv
        # Preserve `single["unparsed_or_dynamic"]` even when static `configs=[...]` is also present (kills R9 P1-17!)
        if single["num_warps"] is not None or single["num_stages"] is not None or single["blocks"] or single["unparsed_or_dynamic"]:
            configs.append(single)
    return configs


def _ast_static_truth(expr: ast.AST | None) -> bool | None:
    """Evaluate statically constant boolean truthiness (shared across ptx_perf & hw_evidence; kills R13 P2-10/11 & R14 P2-07!)."""
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        iv = _ast_static_truth(expr.operand)
        return (not iv) if iv is not None else None
    if isinstance(expr, ast.IfExp):
        tv = _ast_static_truth(expr.test)
        if tv is True:
            return _ast_static_truth(expr.body)
        if tv is False:
            return _ast_static_truth(expr.orelse)
        return None
    if isinstance(expr, ast.BoolOp):
        vals = [_ast_static_truth(v) for v in expr.values]
        if isinstance(expr.op, ast.And):
            if any(v is False for v in vals):
                return False
            if all(v is True for v in vals):
                return True
            return None
        if isinstance(expr.op, ast.Or):
            if any(v is True for v in vals):
                return True
            if all(v is False for v in vals):
                return False
            return None
    return None


def _ast_iter_is_definitely_empty(
    expr: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> bool:
    """Return True iff iterable expression is a statically empty literal Tuple/List/Set/Dict/str/bytes or 0-len range (kills R16 P2-05 & R18 P1-08!)."""
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return len(expr.elts) == 0
    if isinstance(expr, ast.Dict):
        return len(expr.keys) == 0
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return len(expr.value) == 0
    rlen = _ast_static_range_len(expr, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
    return rlen == 0 if rlen is not None else False


def _ast_static_const_int(expr: ast.AST | None) -> int | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return int(expr.value)
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, (ast.UAdd, ast.USub))
        and isinstance(expr.operand, ast.Constant)
        and isinstance(expr.operand.value, int)
        and not isinstance(expr.operand.value, bool)
    ):
        v = int(expr.operand.value)
        return -v if isinstance(expr.op, ast.USub) else v
    return None


def _ast_static_range_len(
    expr: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> int | None:
    if not isinstance(expr, ast.Call) or expr.keywords:
        return None
    fn_nm = _ast_dotted_name(expr.func)
    if fn_nm == "range":
        if not allow_builtin_range:
            return None
    elif fn_nm in ("tl.range", "triton.language.range", "tl.static_range", "triton.language.static_range"):
        if not allow_tl_range:
            return None
    else:
        return None
    if not (1 <= len(expr.args) <= 3):
        return None
    c_args: list[int] = []
    for a in expr.args:
        iv = _ast_static_const_int(a)
        if iv is None:
            return None
        c_args.append(iv)
    start, stop, step = (
        (0, c_args[0], 1)
        if len(c_args) == 1
        else (c_args[0], c_args[1], 1 if len(c_args) == 2 else c_args[2])
    )
    if step == 0:
        return None
    if (step > 0 and stop <= start) or (step < 0 and stop >= start):
        return 0
    return (abs(stop - start) + abs(step) - 1) // abs(step)


def _ast_iter_is_definitely_nonempty(
    expr: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> bool:
    """Return True iff iterable expression statically yields at least 1 element without dynamic calls (kills R17 P1-05 & R18 P1-08!)."""
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return len(expr.elts) > 0 and not any(isinstance(el, ast.Starred) for el in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(k is not None for k in expr.keys)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return len(expr.value) > 0
    rlen = _ast_static_range_len(expr, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
    return (rlen is not None and rlen > 0)


def _ast_scope_range_flags(
    stmts: list[ast.stmt],
    extra_bound_names: set[str] | None = None,
    *,
    _srf_memo: dict[tuple[int, frozenset[str] | None], tuple[bool, bool]] | None = None,
    _cgk_memo: dict[tuple[int, bool, bool], tuple[set[str], set[str]]] | None = None,
) -> tuple[bool, bool]:
    """Return `(allow_builtin_range, allow_tl_range)` checking lexical bindings/shadowing without descending into nested def/class/lambda bodies."""
    srf_m = _srf_memo if _srf_memo is not None else {}
    cgk_m = _cgk_memo if _cgk_memo is not None else {}
    eb_key = frozenset(extra_bound_names) if extra_bound_names else None
    mkey = (id(stmts), eb_key)
    cached_srf = srf_m.get(mkey)
    if cached_srf is not None:
        return cached_srf
    range_shadowed = bool(extra_bound_names and "range" in extra_bound_names)
    tl_range_shadowed = bool(extra_bound_names and ("tl" in extra_bound_names or "triton" in extra_bound_names))
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if cur.name == "range":
                range_shadowed = True
            elif cur.name in ("tl", "triton"):
                tl_range_shadowed = True
            if isinstance(cur, ast.ClassDef):
                cgk_def, cgk_may = _ast_class_global_killed_split(cur, _srf_memo=srf_m, _cgk_memo=cgk_m)
                cgk = cgk_def | cgk_may
                if "range" in cgk:
                    range_shadowed = True
                if "tl" in cgk or "triton" in cgk:
                    tl_range_shadowed = True
                for b_n in list(cur.decorator_list) + list(cur.bases) + list(cur.keywords):
                    stack.append(b_n)
            else:
                for d_n in list(cur.decorator_list) + list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                    stack.append(d_n)
                if cur.returns is not None:
                    stack.append(cur.returns)
            continue
        if isinstance(cur, ast.Lambda):
            for d_n in list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                stack.append(d_n)
            continue
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            imp_names, is_star = _ast_import_bound_names(cur)
            if is_star or "range" in imp_names:
                range_shadowed = True
            if isinstance(cur, ast.Import):
                for al in cur.names:
                    b_id = al.asname if al.asname else (al.name.split(".", 1)[0] if al.name else "")
                    if b_id == "triton" and not (al.name == "triton" or al.name.startswith("triton.")):
                        tl_range_shadowed = True
                    elif b_id == "tl" and al.name != "triton.language":
                        tl_range_shadowed = True
            else:
                if is_star:
                    if cur.module not in ("triton", "triton.language"):
                        tl_range_shadowed = True
                else:
                    for al in cur.names:
                        b_id = al.asname or al.name
                        if b_id == "triton" and cur.module != "triton":
                            tl_range_shadowed = True
                        elif b_id == "tl" and not (cur.module == "triton" and al.name == "language"):
                            tl_range_shadowed = True
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            if cur.id == "range":
                range_shadowed = True
            elif cur.id in ("tl", "triton"):
                tl_range_shadowed = True
        elif isinstance(cur, ast.Attribute) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            dn = _ast_dotted_name(cur)
            if dn in ("tl.range", "triton.language.range", "tl.static_range", "triton.language.static_range"):
                tl_range_shadowed = True
        elif isinstance(cur, ast.ExceptHandler):
            if cur.name == "range":
                range_shadowed = True
            elif cur.name in ("tl", "triton"):
                tl_range_shadowed = True
        elif hasattr(ast, "MatchAs") and isinstance(cur, (ast.MatchAs, ast.MatchStar)):
            nm_m = getattr(cur, "name", None)
            if nm_m == "range":
                range_shadowed = True
            elif nm_m in ("tl", "triton"):
                tl_range_shadowed = True
        elif hasattr(ast, "MatchMapping") and isinstance(cur, ast.MatchMapping):
            rest_m = getattr(cur, "rest", None)
            if rest_m == "range":
                range_shadowed = True
            elif rest_m in ("tl", "triton"):
                tl_range_shadowed = True
        elif isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("tl", "triton"):
                    tl_range_shadowed = True
        stack.extend(ast.iter_child_nodes(cur))
    res_srf = ((not range_shadowed), (not tl_range_shadowed))
    srf_m[mkey] = res_srf
    return res_srf


def _ast_scope_shadowed_eager(
    stmts: list[ast.stmt],
    extra_bound_names: set[str] | None = None,
) -> frozenset[str]:
    """Collect any eager-generator-consumer built-in names shadowed in the given lexical scope."""
    shadowed: set[str] = {nm for nm in (extra_bound_names or ()) if nm in _EAGER_GENERATOR_CONSUMERS}
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if cur.name in _EAGER_GENERATOR_CONSUMERS:
                shadowed.add(cur.name)
            if isinstance(cur, ast.ClassDef):
                for b_n in list(cur.decorator_list) + list(cur.bases) + list(cur.keywords):
                    stack.append(b_n)
            else:
                for d_n in list(cur.decorator_list) + list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                    stack.append(d_n)
                if cur.returns is not None:
                    stack.append(cur.returns)
            continue
        if isinstance(cur, ast.Lambda):
            for d_n in list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                stack.append(d_n)
            continue
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            imp_names, is_star = _ast_import_bound_names(cur)
            if is_star:
                shadowed.update(_EAGER_GENERATOR_CONSUMERS)
                break
            shadowed.update(nm for nm in imp_names if nm in _EAGER_GENERATOR_CONSUMERS)
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)) and cur.id in _EAGER_GENERATOR_CONSUMERS:
            shadowed.add(cur.id)
        elif isinstance(cur, ast.ExceptHandler) and cur.name in _EAGER_GENERATOR_CONSUMERS:
            shadowed.add(cur.name)
        elif hasattr(ast, "MatchAs") and isinstance(cur, (ast.MatchAs, ast.MatchStar)):
            nm_m = getattr(cur, "name", None)
            if nm_m in _EAGER_GENERATOR_CONSUMERS:
                shadowed.add(nm_m)
        elif hasattr(ast, "MatchMapping") and isinstance(cur, ast.MatchMapping):
            rest_m = getattr(cur, "rest", None)
            if rest_m in _EAGER_GENERATOR_CONSUMERS:
                shadowed.add(rest_m)
        stack.extend(ast.iter_child_nodes(cur))
    return frozenset(shadowed)


def _collect_class_lexical_globals(stmts: list[ast.stmt]) -> set[str]:
    """Lexically collect all `global` names in a ClassDef block regardless of static reachability (kills R22 P1-03!)."""
    globs: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Global):
            globs.update(cur.names)
        else:
            for ch in ast.iter_child_nodes(cur):
                stack.append(ch)
    return globs


def _ast_class_global_killed_split(
    class_node: ast.ClassDef,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    _srf_memo: dict[tuple[int, frozenset[str] | None], tuple[bool, bool]] | None = None,
    _cgk_memo: dict[tuple[int, bool, bool], tuple[set[str], set[str]]] | None = None,
) -> tuple[set[str], set[str]]:
    """Collect `(definitely_killed, maybe_killed)` module globals written under `global` inside an immediately executed ClassDef body."""
    srf_m = _srf_memo if _srf_memo is not None else {}
    cgk_m = _cgk_memo if _cgk_memo is not None else {}
    mkey = (id(class_node), bool(allow_builtin_range), bool(allow_tl_range))
    cached_ck = cgk_m.get(mkey)
    if cached_ck is not None:
        return set(cached_ck[0]), set(cached_ck[1])

    declared_globals: set[str] = _collect_class_lexical_globals(class_node.body)
    def_written: set[str] = set()
    may_written: set[str] = set()
    nested_def: set[str] = set()
    nested_may: set[str] = set()
    cls_rng_s, cls_tl_s = _ast_scope_range_flags(class_node.body, _srf_memo=srf_m, _cgk_memo=cgk_m)
    eff_rng = bool(allow_builtin_range and cls_rng_s)
    eff_tl = bool(allow_tl_range and cls_tl_s)
    cls_shadowed_eager = _ast_scope_shadowed_eager(class_node.body)

    def _rec_expr(e_n: ast.AST | None, is_def: bool, *, expand_gen: bool = False) -> None:
        if e_n is None:
            return
        dw, mw = _ast_expr_walrus_split(
            e_n,
            allow_builtin_range=eff_rng,
            allow_tl_range=eff_tl,
            expand_top_genexp=expand_gen,
            shadowed_eager=cls_shadowed_eager,
        )
        if is_def:
            def_written.update(dw)
            may_written.update(mw)
        else:
            may_written.update(dw | mw)

    def _mark_names(nms: set[str], is_def: bool) -> None:
        if is_def:
            def_written.update(nms)
        else:
            may_written.update(nms)

    def _walk_class_stmts(stmts: list[ast.stmt], is_def: bool) -> bool:
        for st in stmts:
            if isinstance(st, ast.Global):
                declared_globals.update(st.names)
            elif isinstance(st, (ast.Break, ast.Continue, ast.Return)):
                if isinstance(st, ast.Return):
                    _rec_expr(st.value, is_def)
                return False
            elif isinstance(st, ast.Expr):
                _rec_expr(st.value, is_def)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _mark_names({st.name}, is_def)
                for dec in st.decorator_list:
                    _rec_expr(dec, is_def)
                _rec_expr(st.args, is_def)
                _rec_expr(st.returns, is_def)
            elif isinstance(st, ast.ClassDef):
                _mark_names({st.name}, is_def)
                for dec in st.decorator_list:
                    _rec_expr(dec, is_def)
                for b in st.bases:
                    _rec_expr(b, is_def)
                for kw in st.keywords:
                    _rec_expr(kw, is_def)
                nd_k, nm_k = _ast_class_global_killed_split(
                    st, allow_builtin_range=eff_rng, allow_tl_range=eff_tl, _srf_memo=srf_m, _cgk_memo=cgk_m
                )
                if is_def:
                    nested_def.update(nd_k)
                    nested_may.update(nm_k)
                else:
                    nested_may.update(nd_k | nm_k)
            elif isinstance(st, ast.Assign):
                _rec_expr(st.value, is_def)
                for tgt in st.targets:
                    _rec_expr(tgt, is_def)
                    _mark_names(_ast_assigned_name_ids(tgt), is_def)
            elif isinstance(st, ast.AnnAssign):
                _rec_expr(st.annotation, is_def)
                if st.value is not None:
                    _rec_expr(st.target, is_def)
                    _rec_expr(st.value, is_def)
                    _mark_names(_ast_assigned_name_ids(st.target), is_def)
            elif isinstance(st, ast.AugAssign):
                _rec_expr(st.value, is_def)
                _mark_names(_ast_assigned_name_ids(st.target), is_def)
            elif isinstance(st, ast.Delete):
                for dt in st.targets:
                    _mark_names(_ast_assigned_name_ids(dt), is_def)
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                imp_names, is_star = _ast_import_bound_names(st)
                _mark_names(declared_globals if is_star else imp_names, is_def)
            elif isinstance(st, ast.Raise):
                _rec_expr(st.exc, is_def)
                _rec_expr(st.cause, is_def)
                return False
            elif isinstance(st, ast.Assert):
                _rec_expr(st.test, is_def)
                tv_a = _ast_static_truth(st.test)
                if st.msg is not None and tv_a is not True:
                    _rec_expr(st.msg, False)
                if tv_a is False:
                    return False
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _rec_expr(st.iter, is_def, expand_gen=True)
                if not _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=eff_rng, allow_tl_range=eff_tl):
                    iter_ne = _ast_iter_is_definitely_nonempty(st.iter, allow_builtin_range=eff_rng, allow_tl_range=eff_tl)
                    in_def = bool(is_def and iter_ne)
                    _mark_names(_ast_assigned_name_ids(st.target), in_def)
                    _walk_class_stmts(st.body, in_def)
                if st.orelse and not _walk_class_stmts(st.orelse, False):
                    if _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=eff_rng, allow_tl_range=eff_tl):
                        return False
            elif isinstance(st, ast.If):
                _rec_expr(st.test, is_def)
                tv = _ast_static_truth(st.test)
                if tv is True:
                    if not _walk_class_stmts(st.body, is_def):
                        return False
                elif tv is False:
                    if not _walk_class_stmts(st.orelse, is_def):
                        return False
                else:
                    ft_b = _walk_class_stmts(st.body, False)
                    ft_e = _walk_class_stmts(st.orelse, False) if st.orelse else True
                    if not ft_b and not ft_e:
                        return False
            elif isinstance(st, ast.While):
                _rec_expr(st.test, is_def)
                tv = _ast_static_truth(st.test)
                if tv is not False:
                    _walk_class_stmts(st.body, bool(is_def and tv is True))
                if tv is not True and st.orelse:
                    ft_we = _walk_class_stmts(st.orelse, False)
                    if tv is False and not ft_we:
                        return False
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _rec_expr(item.context_expr, is_def)
                    if item.optional_vars is not None:
                        _mark_names(_ast_assigned_name_ids(item.optional_vars), is_def)
                ft_wc = _walk_class_stmts(st.body, is_def)
                if not ft_wc and _with_body_returns_cleanly(st.body):
                    return False
            elif isinstance(st, ((ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,))):
                def _stmt_cannot_raise_cls(sub_s: ast.stmt) -> bool:
                    if isinstance(sub_s, (ast.Global, ast.Pass)):
                        return True
                    if isinstance(sub_s, ast.Expr):
                        return _expr_cannot_raise_simple(sub_s.value)
                    if isinstance(sub_s, ast.Assign):
                        return all(isinstance(t, ast.Name) for t in sub_s.targets) and _expr_cannot_raise_simple(sub_s.value)
                    return False

                first_raises = bool(st.body and isinstance(st.body[0], ast.Raise))
                has_try_redirect = bool(st.handlers or st.finalbody)
                try_cur_def = is_def
                ft_tc = True
                for b_st in st.body:
                    if has_try_redirect and not _stmt_cannot_raise_cls(b_st):
                        try_cur_def = False
                    if not _walk_class_stmts([b_st], try_cur_def):
                        ft_tc = False
                        break
                ft_hs = False
                for h_idx, h in enumerate(st.handlers):
                    h_type_def = bool(is_def and first_raises and h_idx == 0)
                    _rec_expr(getattr(h, "type", None), h_type_def)
                    if isinstance(h.name, str):
                        _mark_names({h.name}, False)
                    if _walk_class_stmts(h.body, False):
                        ft_hs = True
                ft_el = _walk_class_stmts(st.orelse, False) if (st.orelse and ft_tc) else ft_tc
                ft_fn = _walk_class_stmts(st.finalbody, is_def) if st.finalbody else True
                if not ft_fn or (not ft_el and not ft_hs):
                    return False
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                _rec_expr(st.subject, is_def)
                for mc in st.cases:
                    _mark_names(_ast_match_pattern_names(mc.pattern), False)
                    _rec_expr(getattr(mc, "guard", None), False)
                    _walk_class_stmts(mc.body, False)

        return True

    _walk_class_stmts(class_node.body, True)
    def_out = (declared_globals & def_written) | nested_def
    may_out = ((declared_globals & may_written) | nested_may) - def_out
    cgk_m[mkey] = (set(def_out), set(may_out))
    return def_out, may_out


def _ast_class_global_killed_names(
    class_node: ast.ClassDef,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> set[str]:
    """Return module-global names definitely written under explicit `global` declarations inside an immediately executed ClassDef body."""
    return _ast_class_global_killed_split(
        class_node, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range
    )[0]


_EAGER_GENERATOR_CONSUMERS = frozenset(
    {"list", "tuple", "set", "frozenset", "dict", "sum", "any", "all", "min", "max", "sorted", "next"}
)


def _ast_const_cmp_pair_truth(left_n: ast.AST, op: ast.cmpop, right_n: ast.AST) -> bool | None:
    if not (isinstance(left_n, ast.Constant) and isinstance(right_n, ast.Constant)):
        return None
    lv, rv = left_n.value, right_n.value
    try:
        if isinstance(op, ast.Eq):
            return bool(lv == rv)
        if isinstance(op, ast.NotEq):
            return bool(lv != rv)
        if isinstance(op, ast.Is):
            return bool(lv is rv)
        if isinstance(op, ast.IsNot):
            return bool(lv is not rv)
        if isinstance(lv, (int, float, bool)) and isinstance(rv, (int, float, bool)):
            if isinstance(op, ast.Lt):
                return bool(lv < rv)
            if isinstance(op, ast.LtE):
                return bool(lv <= rv)
            if isinstance(op, ast.Gt):
                return bool(lv > rv)
            if isinstance(op, ast.GtE):
                return bool(lv >= rv)
        elif isinstance(lv, str) and isinstance(rv, str):
            if isinstance(op, ast.Lt):
                return bool(lv < rv)
            if isinstance(op, ast.LtE):
                return bool(lv <= rv)
            if isinstance(op, ast.Gt):
                return bool(lv > rv)
            if isinstance(op, ast.GtE):
                return bool(lv >= rv)
    except Exception:
        return None
    return None


def _comp_reachable_children(
    comp_node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    children: list[ast.AST] = []
    for comp in comp_node.generators:
        if isinstance(comp.iter, ast.GeneratorExp):
            children.extend(
                _comp_reachable_children(
                    comp.iter,
                    allow_builtin_range=allow_builtin_range,
                    allow_tl_range=allow_tl_range,
                    shadowed_eager=shadowed_eager,
                )
            )
        else:
            children.append(comp.iter)
        if _ast_iter_is_definitely_empty(comp.iter, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range):
            return children
        children.append(comp.target)
        for if_e in comp.ifs:
            children.append(if_e)
            if _ast_static_truth(if_e) is False:
                return children
    if isinstance(comp_node, ast.DictComp):
        children.extend([comp_node.key, comp_node.value])
    else:
        children.append(comp_node.elt)
    return children


def _iter_reachable_children(
    cur: ast.AST,
    *,
    enter_called_lambdas: bool = True,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Return statically reachable child AST nodes in evaluation order (handles If/While/IfExp/BoolOp/Compare, Comp empty iters, direct-called Lambda, & eager GeneratorExp)."""
    if isinstance(cur, ast.If):
        tv = _ast_static_truth(cur.test)
        if tv is True:
            return [cur.test] + list(cur.body)
        if tv is False:
            return [cur.test] + list(cur.orelse)
    elif isinstance(cur, ast.While):
        tv = _ast_static_truth(cur.test)
        if tv is False:
            return [cur.test] + list(cur.orelse)
    elif isinstance(cur, ast.IfExp):
        tv = _ast_static_truth(cur.test)
        if tv is True:
            return [cur.test, cur.body]
        if tv is False:
            return [cur.test, cur.orelse]
    elif isinstance(cur, ast.BoolOp):
        vals: list[ast.AST] = []
        stop_v = False if isinstance(cur.op, ast.And) else True
        for v in cur.values:
            vals.append(v)
            if _ast_static_truth(v) is stop_v:
                break
        return vals
    elif isinstance(cur, ast.Compare):
        ch_cmp: list[ast.AST] = [cur.left]
        prev_n = cur.left
        for op_c, cmp_e in zip(cur.ops, cur.comparators):
            ch_cmp.append(cmp_e)
            if _ast_const_cmp_pair_truth(prev_n, op_c, cmp_e) is False:
                break
            prev_n = cmp_e
        return ch_cmp
    elif isinstance(cur, ast.Call):
        ch_call: list[ast.AST] = []
        is_eager_gen = (
            (isinstance(cur.func, ast.Name) and cur.func.id in _EAGER_GENERATOR_CONSUMERS and cur.func.id not in shadowed_eager)
            or (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "join"
                and isinstance(cur.func.value, ast.Constant)
                and isinstance(cur.func.value.value, str)
            )
            or (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "fromkeys"
                and isinstance(cur.func.value, ast.Name)
                and cur.func.value.id == "dict"
                and "dict" not in shadowed_eager
            )
            or (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "from_iterable"
                and (
                    (isinstance(cur.func.value, ast.Name) and cur.func.value.id == "chain" and "chain" not in shadowed_eager)
                    or (
                        isinstance(cur.func.value, ast.Attribute)
                        and cur.func.value.attr == "chain"
                        and isinstance(cur.func.value.value, ast.Name)
                        and cur.func.value.value.id == "itertools"
                        and "itertools" not in shadowed_eager
                    )
                )
            )
        )
        if isinstance(cur.func, ast.Lambda):
            ch_call.extend(cur.func.args.defaults)
            ch_call.extend(kw for kw in cur.func.args.kw_defaults if kw is not None)
            ch_call.extend(cur.args)
            ch_call.extend(cur.keywords)
            if enter_called_lambdas:
                ch_call.append(cur.func.body)
            return ch_call
        ch_call.append(cur.func)
        for a in cur.args:
            if is_eager_gen and isinstance(a, ast.GeneratorExp):
                ch_call.extend(
                    _comp_reachable_children(
                        a,
                        allow_builtin_range=allow_builtin_range,
                        allow_tl_range=allow_tl_range,
                        shadowed_eager=shadowed_eager,
                    )
                )
            else:
                ch_call.append(a)
        for kw in cur.keywords:
            if is_eager_gen and isinstance(kw.value, ast.GeneratorExp):
                ch_call.extend(
                    _comp_reachable_children(
                        kw.value,
                        allow_builtin_range=allow_builtin_range,
                        allow_tl_range=allow_tl_range,
                        shadowed_eager=shadowed_eager,
                    )
                )
            else:
                ch_call.append(kw)
        return ch_call
    elif isinstance(cur, ast.Starred) and isinstance(cur.value, ast.GeneratorExp):
        return _comp_reachable_children(
            cur.value,
            allow_builtin_range=allow_builtin_range,
            allow_tl_range=allow_tl_range,
            shadowed_eager=shadowed_eager,
        )
    elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return _comp_reachable_children(
            cur,
            allow_builtin_range=allow_builtin_range,
            allow_tl_range=allow_tl_range,
            shadowed_eager=shadowed_eager,
        )
    elif isinstance(cur, ast.Lambda):
        return list(cur.args.defaults) + [kw for kw in cur.args.kw_defaults if kw is not None]
    elif isinstance(cur, ast.GeneratorExp):
        return [cur.generators[0].iter] if cur.generators else []
    elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    return list(ast.iter_child_nodes(cur))


def _iter_reachable_expr_nodes(
    node: ast.AST | None,
    *,
    enter_called_lambdas: bool = True,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Collect reachable expression nodes within current scope (skips def/class & lazy lambda body while inspecting lambda defaults)."""
    if node is None:
        return []
    out: list[ast.AST] = []
    stack: list[tuple[ast.AST, frozenset[str]]] = [(node, shadowed_eager)]
    while stack:
        cur, c_se = stack.pop()
        if isinstance(cur, ast.Lambda):
            for d_n in reversed(list(cur.args.defaults) + [kw for kw in cur.args.kw_defaults if kw is not None]):
                stack.append((d_n, c_se))
            continue
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(cur)
        if enter_called_lambdas and isinstance(cur, ast.Call) and isinstance(cur.func, ast.Lambda):
            lam_p = {
                a.arg
                for a in (
                    list(cur.func.args.posonlyargs)
                    + list(cur.func.args.args)
                    + list(cur.func.args.kwonlyargs)
                    + ([cur.func.args.vararg] if cur.func.args.vararg else [])
                    + ([cur.func.args.kwarg] if cur.func.args.kwarg else [])
                )
            }
            lam_se = c_se | frozenset(p for p in lam_p if p in _EAGER_GENERATOR_CONSUMERS)
            for d_n in reversed(list(cur.func.args.defaults) + [kw for kw in cur.func.args.kw_defaults if kw is not None]):
                stack.append((d_n, c_se))
            for arg_c in reversed(list(cur.args)):
                stack.append((arg_c, c_se))
            for kw_c in reversed(list(cur.keywords)):
                stack.append((kw_c, c_se))
            stack.append((cur.func.body, lam_se))
            continue
        children = _iter_reachable_children(
            cur,
            enter_called_lambdas=enter_called_lambdas,
            allow_builtin_range=allow_builtin_range,
            allow_tl_range=allow_tl_range,
            shadowed_eager=c_se,
        )
        for ch in reversed(children):
            stack.append((ch, c_se))
    return out


def _ast_assigned_name_ids(target_n: ast.AST | None) -> set[str]:
    if target_n is None:
        return set()
    if isinstance(target_n, ast.Name):
        return {target_n.id}
    if isinstance(target_n, (ast.Tuple, ast.List)):
        out_ids: set[str] = set()
        for el in target_n.elts:
            out_ids |= _ast_assigned_name_ids(el)
        return out_ids
    if isinstance(target_n, ast.Starred):
        return _ast_assigned_name_ids(target_n.value)
    return set()


def _ast_import_bound_names(stmt: ast.Import | ast.ImportFrom) -> tuple[set[str], bool]:
    """Return `(bound_names, is_wildcard_import)` for Import / ImportFrom statements (kills R13 P1-14!)."""
    names: set[str] = set()
    if isinstance(stmt, ast.Import):
        for al in stmt.names:
            if al.asname:
                names.add(al.asname)
            elif al.name:
                names.add(al.name.split(".", 1)[0])
        return names, False
    for al in stmt.names:
        if al.name == "*":
            return names, True
        names.add(al.asname or al.name)
    return names, False


def _ast_expr_walrus_split(
    node: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    expand_top_genexp: bool = False,
    shadowed_eager: frozenset[str] = frozenset(),
) -> tuple[set[str], set[str]]:
    """Return `(definitely_executed_walrus_names, possibly_executed_walrus_names)` isolating short-circuit/conditional targets (kills R20 P1-08!)."""
    if node is None:
        return set(), set()
    def_out: set[str] = set()
    may_out: set[str] = set()
    stack: list[tuple[ast.AST | None, bool, bool, bool, bool, frozenset[str]]] = [
        (node, True, allow_builtin_range, allow_tl_range, expand_top_genexp, shadowed_eager)
    ]
    while stack:
        cur, c_def, c_rng, c_tl, exp_gen, c_se = stack.pop()
        if cur is None:
            continue
        if isinstance(cur, ast.NamedExpr):
            tgts = _ast_assigned_name_ids(cur.target)
            if c_def:
                def_out.update(tgts)
            else:
                may_out.update(tgts)
            stack.append((cur.value, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, ast.BoolOp):
            stop_v = False if isinstance(cur.op, ast.And) else True
            still_def = c_def
            items_b: list[tuple[ast.AST, bool, bool, bool, bool, frozenset[str]]] = []
            for v in cur.values:
                items_b.append((v, still_def, c_rng, c_tl, False, c_se))
                tv_v = _ast_static_truth(v)
                if tv_v is stop_v:
                    break
                if tv_v is None:
                    still_def = False
            stack.extend(reversed(items_b))
        elif isinstance(cur, ast.Compare):
            items_cmp: list[tuple[ast.AST, bool, bool, bool, bool, frozenset[str]]] = [(cur.left, c_def, c_rng, c_tl, False, c_se)]
            still_def_c = c_def
            prev_cn = cur.left
            for op_c, cmp_e in zip(cur.ops, cur.comparators):
                items_cmp.append((cmp_e, still_def_c, c_rng, c_tl, False, c_se))
                t_pair = _ast_const_cmp_pair_truth(prev_cn, op_c, cmp_e)
                if t_pair is False:
                    break
                if t_pair is None:
                    still_def_c = False
                prev_cn = cmp_e
            stack.extend(reversed(items_cmp))
        elif isinstance(cur, ast.IfExp):
            stack.append((cur.test, c_def, c_rng, c_tl, False, c_se))
            tv_i = _ast_static_truth(cur.test)
            if tv_i is True:
                stack.append((cur.body, c_def, c_rng, c_tl, False, c_se))
            elif tv_i is False:
                stack.append((cur.orelse, c_def, c_rng, c_tl, False, c_se))
            else:
                stack.append((cur.orelse, False, c_rng, c_tl, False, c_se))
                stack.append((cur.body, False, c_rng, c_tl, False, c_se))
        elif isinstance(cur, ast.Call):
            is_eager_gen = (
                (isinstance(cur.func, ast.Name) and cur.func.id in _EAGER_GENERATOR_CONSUMERS and cur.func.id not in c_se)
                or (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr == "join"
                    and isinstance(cur.func.value, ast.Constant)
                    and isinstance(cur.func.value.value, str)
                )
                or (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr == "fromkeys"
                    and isinstance(cur.func.value, ast.Name)
                    and cur.func.value.id == "dict"
                    and "dict" not in c_se
                )
                or (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr == "from_iterable"
                    and (
                        (isinstance(cur.func.value, ast.Name) and cur.func.value.id == "chain" and "chain" not in c_se)
                        or (
                            isinstance(cur.func.value, ast.Attribute)
                            and cur.func.value.attr == "chain"
                            and isinstance(cur.func.value.value, ast.Name)
                            and cur.func.value.value.id == "itertools"
                            and "itertools" not in c_se
                        )
                    )
                )
            )
            if isinstance(cur.func, ast.Lambda):
                for kw in reversed(list(cur.keywords)):
                    stack.append((kw, c_def, c_rng, c_tl, False, c_se))
                for a in reversed(list(cur.args)):
                    stack.append((a, c_def, c_rng, c_tl, False, c_se))
                for kw_d in reversed(list(cur.func.args.kw_defaults)):
                    if kw_d is not None:
                        stack.append((kw_d, c_def, c_rng, c_tl, False, c_se))
                for d_n in reversed(list(cur.func.args.defaults)):
                    stack.append((d_n, c_def, c_rng, c_tl, False, c_se))
            else:
                for kw in reversed(list(cur.keywords)):
                    if is_eager_gen and isinstance(kw.value, ast.GeneratorExp):
                        stack.append((kw.value, c_def, c_rng, c_tl, True, c_se))
                    else:
                        stack.append((kw, c_def, c_rng, c_tl, False, c_se))
                for a in reversed(list(cur.args)):
                    if is_eager_gen and isinstance(a, ast.GeneratorExp):
                        stack.append((a, c_def, c_rng, c_tl, True, c_se))
                    else:
                        stack.append((a, c_def, c_rng, c_tl, False, c_se))
                stack.append((cur.func, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, ast.Starred) and isinstance(cur.value, ast.GeneratorExp):
            stack.append((cur.value, c_def, c_rng, c_tl, True, c_se))
        elif isinstance(cur, ast.GeneratorExp) and not exp_gen:
            if cur.generators:
                stack.append((cur.generators[0].iter, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_items: list[tuple[ast.AST, bool, bool, bool, bool, frozenset[str]]] = []
            stopped_empty = False
            for idx_g, comp in enumerate(cur.generators):
                is_sub_gen = isinstance(comp.iter, ast.GeneratorExp)
                comp_items.append((comp.iter, c_def and (idx_g == 0), c_rng, c_tl, is_sub_gen, c_se))
                if _ast_iter_is_definitely_empty(comp.iter, allow_builtin_range=c_rng, allow_tl_range=c_tl):
                    stopped_empty = True
                    break
                comp_items.append((comp.target, False, c_rng, c_tl, False, c_se))
                for if_e in comp.ifs:
                    comp_items.append((if_e, False, c_rng, c_tl, False, c_se))
                    if _ast_static_truth(if_e) is False:
                        stopped_empty = True
                        break
                if stopped_empty:
                    break
            if not stopped_empty:
                g0 = cur.generators[0] if len(cur.generators) == 1 else None
                elt_def = bool(
                    c_def
                    and g0 is not None
                    and not g0.ifs
                    and _ast_iter_is_definitely_nonempty(g0.iter, allow_builtin_range=c_rng, allow_tl_range=c_tl)
                )
                if isinstance(cur, ast.DictComp):
                    comp_items.append((cur.key, elt_def, c_rng, c_tl, False, c_se))
                    comp_items.append((cur.value, elt_def, c_rng, c_tl, False, c_se))
                else:
                    comp_items.append((cur.elt, elt_def, c_rng, c_tl, False, c_se))
            stack.extend(reversed(comp_items))
        elif isinstance(cur, ast.Lambda):
            for kw_d in reversed(list(cur.args.kw_defaults)):
                if kw_d is not None:
                    stack.append((kw_d, c_def, c_rng, c_tl, False, c_se))
            for d_n in reversed(list(cur.args.defaults)):
                stack.append((d_n, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        else:
            for ch in reversed(list(ast.iter_child_nodes(cur))):
                stack.append((ch, c_def, c_rng, c_tl, False, c_se))

    may_out -= def_out
    return def_out, may_out


def _ast_expr_walrus_names(
    node: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    expand_top_genexp: bool = False,
    shadowed_eager: frozenset[str] = frozenset(),
) -> set[str]:
    """Collect all `NamedExpr` (`:=`) targets reachable in the enclosing scope (stops at nested def/class/lambda & dead short-circuits; kills R13 P1-14, R14 P2-07 & R18 P1-03!)."""
    def_w, may_w = _ast_expr_walrus_split(
        node,
        allow_builtin_range=allow_builtin_range,
        allow_tl_range=allow_tl_range,
        expand_top_genexp=expand_top_genexp,
        shadowed_eager=shadowed_eager,
    )
    return def_w | may_w


def _ast_match_pattern_names(pattern: ast.AST | None) -> set[str]:
    if pattern is None:
        return set()
    out: set[str] = set()
    for n in ast.walk(pattern):
        if hasattr(ast, "MatchAs") and isinstance(n, ast.MatchAs) and isinstance(n.name, str):
            out.add(n.name)
        elif hasattr(ast, "MatchStar") and isinstance(n, ast.MatchStar) and isinstance(n.name, str):
            out.add(n.name)
        elif hasattr(ast, "MatchMapping") and isinstance(n, ast.MatchMapping) and isinstance(n.rest, str):
            out.add(n.rest)
    return out


def _ast_match_pattern_is_irrefutable(pattern: ast.AST | None) -> bool:
    """Return True iff match `pattern` is irrefutable without a guard (recursive MatchAs or MatchOr containing one; kills R16 P2-01!)."""
    if pattern is None:
        return False
    if hasattr(ast, "MatchAs") and isinstance(pattern, ast.MatchAs):
        return True if pattern.pattern is None else _ast_match_pattern_is_irrefutable(pattern.pattern)
    if hasattr(ast, "MatchOr") and isinstance(pattern, ast.MatchOr):
        return any(_ast_match_pattern_is_irrefutable(p) for p in pattern.patterns)
    return False


def _expr_cannot_raise_simple(expr: ast.AST | None) -> bool:
    """Return True only when `expr` is strictly side-effect/exception-free (constants & nested tuples/lists/constant-keyed dicts/sets; kills R21 P1-02 & R22 P1-01!)."""
    if expr is None:
        return True
    stack_e: list[ast.AST] = [expr]
    while stack_e:
        cur = stack_e.pop()
        if isinstance(cur, ast.Constant):
            continue
        if isinstance(cur, (ast.Tuple, ast.List)):
            stack_e.extend(cur.elts)
            continue
        if isinstance(cur, ast.Set):
            for el in cur.elts:
                if not isinstance(el, ast.Constant):
                    return False
                try:
                    hash(el.value)
                except Exception:
                    return False
            continue
        if isinstance(cur, ast.Dict):
            for dk, dv in zip(cur.keys, cur.values):
                if not isinstance(dk, ast.Constant):
                    return False
                try:
                    hash(dk.value)
                except Exception:
                    return False
                stack_e.append(dv)
            continue
        return False
    return True


def _with_body_returns_cleanly(b_stmts: list[ast.stmt]) -> bool:
    for bs in b_stmts:
        if isinstance(bs, ast.Return):
            return _expr_cannot_raise_simple(bs.value)
        if isinstance(bs, ast.If):
            if not _expr_cannot_raise_simple(bs.test):
                return False
            tv_i = _ast_static_truth(bs.test)
            if tv_i is True:
                return _with_body_returns_cleanly(bs.body)
            if tv_i is False:
                return _with_body_returns_cleanly(bs.orelse)
            if _with_body_returns_cleanly(bs.body) and _with_body_returns_cleanly(bs.orelse):
                return True
        break
    return False


def _ast_stmts_exit_info(
    stmts: list[ast.stmt],
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    treat_with_suppress: bool = True,
) -> tuple[bool, bool, bool]:
    """Return `(may_break_enclosing_loop, may_continue_enclosing_loop, may_fallthrough)` cleanly isolating inner-loop breaks/continues (kills R19 P1-01/P1-08!)."""
    _try_t: tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
    may_brk = False
    may_cont = False
    for st in stmts:
        if isinstance(st, ast.Break):
            return True, may_cont, False
        if isinstance(st, ast.Continue):
            return may_brk, True, False
        if isinstance(st, (ast.Return, ast.Raise)):
            return may_brk, may_cont, False
        if isinstance(st, ast.Assert):
            if _ast_static_truth(st.test) is False:
                return may_brk, may_cont, False
            continue
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, (ast.For, ast.AsyncFor)):
            # `break`/`continue` in inner body target inner loop; `break`/`continue` in inner `orelse` target ENCLOSING loop!
            if _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range):
                if st.orelse:
                    ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                    if ob:
                        may_brk = True
                    if oc:
                        may_cont = True
                    if not oft:
                        return may_brk, may_cont, False
                continue
            ib, ic, ift = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
            body_advances = ift or ic
            if _ast_iter_is_definitely_nonempty(st.iter, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range) and not body_advances:
                if not ib:
                    return may_brk, may_cont, False
                continue
            if st.orelse:
                ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                if ob:
                    may_brk = True
                if oc:
                    may_cont = True
                if not ib and not oft:
                    return may_brk, may_cont, False
            continue
        if isinstance(st, ast.While):
            tv_w = _ast_static_truth(st.test)
            if tv_w is False:
                if st.orelse:
                    ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                    if ob:
                        may_brk = True
                    if oc:
                        may_cont = True
                    if not oft:
                        return may_brk, may_cont, False
                continue
            may_inner_brk = _ast_body_may_break(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
            if st.orelse and tv_w is not True:
                ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                if ob:
                    may_brk = True
                if oc:
                    may_cont = True
                if not may_inner_brk and not oft:
                    return may_brk, may_cont, False
            if tv_w is True and not may_inner_brk:
                return may_brk, may_cont, False
            continue
        if isinstance(st, ast.If):
            tv = _ast_static_truth(st.test)
            if tv is True:
                sb, sc, sft = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                if sb:
                    may_brk = True
                if sc:
                    may_cont = True
                if not sft:
                    return may_brk, may_cont, False
            elif tv is False:
                if st.orelse:
                    sb, sc, sft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                    if sb:
                        may_brk = True
                    if sc:
                        may_cont = True
                    if not sft:
                        return may_brk, may_cont, False
            else:
                b1, c1, ft1 = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                b2, c2, ft2 = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress) if st.orelse else (False, False, True)
                if b1 or b2:
                    may_brk = True
                if c1 or c2:
                    may_cont = True
                if not (ft1 or ft2):
                    return may_brk, may_cont, False
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            sb, sc, _sft = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
            if sb:
                may_brk = True
            if sc:
                may_cont = True
            if not _sft and ((not treat_with_suppress) or _with_body_returns_cleanly(st.body)):
                return may_brk, may_cont, False
        elif isinstance(st, _try_t):
            pre_brk = may_brk
            pre_cont = may_cont
            try_brk = False
            try_cont = False
            tb, tc, tft = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
            if tb:
                try_brk = True
            if tc:
                try_cont = True
            any_h_ft = False
            for h in st.handlers:
                hb, hc, hft = _ast_stmts_exit_info(h.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                if hb:
                    try_brk = True
                if hc:
                    try_cont = True
                if hft:
                    any_h_ft = True
            if st.orelse and tft:
                ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                if ob:
                    try_brk = True
                if oc:
                    try_cont = True
            else:
                oft = tft
            ft_try = oft or any_h_ft
            if st.finalbody:
                fb, fc, fft = _ast_stmts_exit_info(st.finalbody, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                if not fft:
                    return bool(pre_brk or fb), bool(pre_cont or fc), False
                may_brk = bool(pre_brk or try_brk or fb)
                may_cont = bool(pre_cont or try_cont or fc)
            else:
                may_brk = bool(pre_brk or try_brk)
                may_cont = bool(pre_cont or try_cont)
            if not ft_try:
                return may_brk, may_cont, False
        elif hasattr(ast, "Match") and isinstance(st, ast.Match):
            any_ft = False
            has_irref = False
            for mc in st.cases:
                guard_node = getattr(mc, "guard", None)
                gtv = _ast_static_truth(guard_node)
                if gtv is not False:
                    cb, cc, cft = _ast_stmts_exit_info(mc.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                    if cb:
                        may_brk = True
                    if cc:
                        may_cont = True
                    if cft:
                        any_ft = True
                if _ast_match_pattern_is_irrefutable(mc.pattern) and (guard_node is None or gtv is True):
                    has_irref = True
                    break
            if st.cases and has_irref and not any_ft:
                return may_brk, may_cont, False
    return may_brk, may_cont, True


def _ast_stmts_may_break_and_fallthrough(
    stmts: list[ast.stmt],
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> tuple[bool, bool]:
    """Return `(may_break_enclosing_loop, may_fallthrough)` isolating try-local breaks when finally terminates (kills R13, R14 & R16 P1-13, P2-05!)."""
    mb, _mc, ft = _ast_stmts_exit_info(stmts, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
    return mb, ft


def _ast_body_may_break(
    stmts: list[ast.stmt],
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> bool:
    """Return True iff `stmts` contains a statically reachable `break` targeting this enclosing loop (kills R13 P1-16 & R14 P2-08!)."""
    return _ast_stmts_may_break_and_fallthrough(stmts, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)[0]


def _iter_reachable_ast_nodes(
    root_node: ast.AST,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Traverse AST nodes skipping statically unreachable `If`/`While`/`IfExp` and short-circuited `BoolOp`/`Compare` branches."""
    out: list[ast.AST] = []
    stack: list[tuple[ast.AST, bool, bool, frozenset[str]]] = [(root_node, allow_builtin_range, allow_tl_range, shadowed_eager)]
    while stack:
        cur, c_rng, c_tl, c_se = stack.pop()
        out.append(cur)
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Lambda):
            lam_p = {
                a.arg
                for a in (
                    list(cur.func.args.posonlyargs)
                    + list(cur.func.args.args)
                    + list(cur.func.args.kwonlyargs)
                    + ([cur.func.args.vararg] if cur.func.args.vararg else [])
                    + ([cur.func.args.kwarg] if cur.func.args.kwarg else [])
                )
            }
            lam_rng = bool(c_rng and ("range" not in lam_p))
            lam_tl = bool(c_tl and ("tl" not in lam_p) and ("triton" not in lam_p))
            lam_se = c_se | frozenset(p for p in lam_p if p in _EAGER_GENERATOR_CONSUMERS)
            stack.append((cur.func.body, lam_rng, lam_tl, lam_se))
            for kw_c in reversed(list(cur.keywords)):
                stack.append((kw_c, c_rng, c_tl, c_se))
            for arg_c in reversed(list(cur.args)):
                stack.append((arg_c, c_rng, c_tl, c_se))
            for d_n in reversed(list(cur.func.args.defaults) + [kw for kw in cur.func.args.kw_defaults if kw is not None]):
                stack.append((d_n, c_rng, c_tl, c_se))
            continue
        for ch in reversed(_iter_reachable_children(cur, allow_builtin_range=c_rng, allow_tl_range=c_tl, shadowed_eager=c_se)):
            stack.append((ch, c_rng, c_tl, c_se))
    return out


def _iter_kernel_body_nodes(
    func_node: ast.FunctionDef,
    *,
    allow_builtin_range_in_mod: bool = True,
    allow_tl_range_in_mod: bool = True,
    shadowed_eager_in_mod: frozenset[str] = frozenset(),
) -> list[tuple[ast.AST, bool]]:
    """Walk reachable statements/expressions inside `func_node.body`, respecting termination, short-circuits, & nested scopes."""
    nodes: list[tuple[ast.AST, bool]] = []
    _try_t: tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
    fn_param_names = {
        a.arg
        for a in (
            list(func_node.args.posonlyargs)
            + list(func_node.args.args)
            + list(func_node.args.kwonlyargs)
            + ([func_node.args.vararg] if func_node.args.vararg else [])
            + ([func_node.args.kwarg] if func_node.args.kwarg else [])
        )
    }
    fn_allow_range, fn_allow_tl = _ast_scope_range_flags(func_node.body, extra_bound_names=fn_param_names)
    allow_rng = bool(allow_builtin_range_in_mod and fn_allow_range)
    allow_tl_rng = bool(allow_tl_range_in_mod and fn_allow_tl)
    shadowed_eager = shadowed_eager_in_mod | _ast_scope_shadowed_eager(func_node.body, extra_bound_names=fn_param_names)

    def _walk_expr(expr: ast.AST | None, in_cf: bool) -> None:
        if expr is None:
            return
        stack: list[tuple[ast.AST, bool, bool, frozenset[str]]] = [(expr, allow_rng, allow_tl_rng, shadowed_eager)]
        while stack:
            cur, c_rng, c_tl, c_se = stack.pop()
            if isinstance(cur, ast.Lambda):
                for d_n in reversed(list(cur.args.defaults) + [kw for kw in cur.args.kw_defaults if kw is not None]):
                    stack.append((d_n, c_rng, c_tl, c_se))
                continue
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nodes.append((cur, in_cf))
            if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Lambda):
                lam_p = {
                    a.arg
                    for a in (
                        list(cur.func.args.posonlyargs)
                        + list(cur.func.args.args)
                        + list(cur.func.args.kwonlyargs)
                        + ([cur.func.args.vararg] if cur.func.args.vararg else [])
                        + ([cur.func.args.kwarg] if cur.func.args.kwarg else [])
                    )
                }
                lam_rng = bool(c_rng and ("range" not in lam_p))
                lam_tl = bool(c_tl and ("tl" not in lam_p) and ("triton" not in lam_p))
                lam_se = c_se | frozenset(p for p in lam_p if p in _EAGER_GENERATOR_CONSUMERS)
                stack.append((cur.func.body, lam_rng, lam_tl, lam_se))
                for kw_c in reversed(list(cur.keywords)):
                    stack.append((kw_c, c_rng, c_tl, c_se))
                for arg_c in reversed(list(cur.args)):
                    stack.append((arg_c, c_rng, c_tl, c_se))
                for d_n in reversed(list(cur.func.args.defaults) + [kw for kw in cur.func.args.kw_defaults if kw is not None]):
                    stack.append((d_n, c_rng, c_tl, c_se))
                continue
            for ch in reversed(_iter_reachable_children(cur, allow_builtin_range=c_rng, allow_tl_range=c_tl, shadowed_eager=c_se)):
                stack.append((ch, c_rng, c_tl, c_se))

    def _walk_stmts(stmts: list[ast.stmt], in_cf: bool) -> bool:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Record binding node so nested `def/class BLOCK_M` invalidates static block defaults, without walking body! (Kills R15 P2-10!)
                nodes.append((st, in_cf))
                for dec in getattr(st, "decorator_list", ()):
                    _walk_expr(dec, in_cf)
                if isinstance(st, ast.ClassDef):
                    for base_e in st.bases:
                        _walk_expr(base_e, in_cf)
                    for kw_e in st.keywords:
                        _walk_expr(kw_e, in_cf)
                else:
                    _walk_expr(st.args, in_cf)
                    if st.returns is not None:
                        _walk_expr(st.returns, in_cf)
                continue
            if isinstance(st, (ast.For, ast.AsyncFor)) and _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng):
                _walk_expr(st.iter, in_cf)
                if st.orelse and not _walk_stmts(st.orelse, in_cf):
                    return False
                continue
            nodes.append((st, in_cf))
            if isinstance(st, (ast.Break, ast.Continue)):
                return False
            if isinstance(st, ast.Return):
                _walk_expr(st.value, in_cf)
                return False
            if isinstance(st, ast.Raise):
                _walk_expr(st.exc, in_cf)
                _walk_expr(st.cause, in_cf)
                return False
            if isinstance(st, ast.Assert):
                _walk_expr(st.test, in_cf)
                tv_a = _ast_static_truth(st.test)
                if tv_a is not True:
                    _walk_expr(st.msg, in_cf)
                if tv_a is False:
                    return False
                continue
            if isinstance(st, ast.If):
                _walk_expr(st.test, in_cf)
                tv = _ast_static_truth(st.test)
                if tv is True:
                    if not _walk_stmts(st.body, in_cf):
                        return False
                elif tv is False:
                    if st.orelse and not _walk_stmts(st.orelse, in_cf):
                        return False
                else:
                    ft_b = _walk_stmts(st.body, True)
                    ft_e = _walk_stmts(st.orelse, True) if st.orelse else True
                    if not (ft_b or ft_e):
                        return False
            elif isinstance(st, ast.While):
                _walk_expr(st.test, in_cf)
                tv = _ast_static_truth(st.test)
                if tv is False:
                    if st.orelse and not _walk_stmts(st.orelse, in_cf):
                        return False
                else:
                    _walk_stmts(st.body, True)
                    may_brk = _ast_body_may_break(st.body, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng)
                    ft_e = True
                    if st.orelse and tv is not True:
                        ft_e = _walk_stmts(st.orelse, True)
                    if (tv is True or not ft_e) and not may_brk:
                        return False
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                if isinstance(st.iter, ast.GeneratorExp):
                    nodes.append((st.iter, in_cf))
                    for ch_g in _comp_reachable_children(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng, shadowed_eager=shadowed_eager):
                        _walk_expr(ch_g, in_cf)
                else:
                    _walk_expr(st.iter, in_cf)
                if _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng):
                    if st.orelse and not _walk_stmts(st.orelse, in_cf):
                        return False
                    continue
                _walk_expr(st.target, True)
                ft_b = _walk_stmts(st.body, True)
                may_brk, may_cont_b, _ = _ast_stmts_exit_info(
                    st.body, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng, treat_with_suppress=False
                )
                body_advances = ft_b or may_cont_b
                if _ast_iter_is_definitely_nonempty(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng) and not body_advances:
                    if not may_brk:
                        return False
                    continue
                if st.orelse:
                    ft_e = _walk_stmts(st.orelse, True)
                    if not may_brk and not ft_e:
                        return False
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _walk_expr(item.context_expr, True)
                    _walk_expr(item.optional_vars, True)
                ft_w_b = _walk_stmts(st.body, True)
                if (not ft_w_b) and _with_body_returns_cleanly(st.body):
                    return False
            elif isinstance(st, _try_t):
                ft_try = _walk_stmts(st.body, True)
                any_h_ft = False
                for h in st.handlers:
                    nodes.append((h, True))
                    _walk_expr(getattr(h, "type", None), True)
                    if _walk_stmts(h.body, True):
                        any_h_ft = True
                if st.orelse and ft_try:
                    ft_try = _walk_stmts(st.orelse, True)
                ft_all = ft_try or any_h_ft
                if st.finalbody:
                    if not _walk_stmts(st.finalbody, True):
                        return False
                if not ft_all:
                    return False
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                _walk_expr(st.subject, in_cf)
                any_c_ft = False
                has_irref = False
                for mc in st.cases:
                    _walk_expr(mc.pattern, True)
                    guard_node = getattr(mc, "guard", None)
                    _walk_expr(guard_node, True)
                    gtv = _ast_static_truth(guard_node)
                    if gtv is not False:
                        if _walk_stmts(mc.body, True):
                            any_c_ft = True
                    if _ast_match_pattern_is_irrefutable(mc.pattern) and (guard_node is None or gtv is True):
                        has_irref = True
                        break
                if st.cases and has_irref and not any_c_ft:
                    return False
            else:
                for ch in ast.iter_child_nodes(st):
                    _walk_expr(ch, in_cf)
        return True

    _walk_stmts(func_node.body, False)
    return nodes


def inspect_inductor_kernels(
    source_or_path: str | Path,
    *,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Statically inspect `@triton.jit` definitions in TorchInductor `output_code.py` source.

    Strictly validates Triton decorators or explicit `async_compile.triton` entrypoints via Python AST,
    counts Triton ops via AST traversal (ignoring comments/docstrings and nested defs), preserves
    multiple autotune configs without overwriting, surfaces nested embedded `SyntaxError`s, and tags
    evidence honestly as `STATIC` / `PARTIAL` / `UNPARSED` / `UNAVAILABLE`.
    """
    files_found: list[str] = []
    is_path = isinstance(source_or_path, Path)
    if not is_path and isinstance(source_or_path, str) and "\n" not in source_or_path and "\r" not in source_or_path and "\x00" not in source_or_path:
        try:
            is_path = os.path.exists(source_or_path)
        except OSError:
            is_path = False
    if is_path:
        p = Path(source_or_path)
        if p.is_dir():
            cands = sorted(p.rglob("output_code.py"))
            if not cands:
                raise FileNotFoundError(f"no output_code.py found under {p}")
            files_found = [str(c) for c in cands]
            p = cands[0]
        else:
            files_found = [str(p)]
        text = p.read_text(encoding="utf-8", errors="replace")
        src_label = str(p)
    else:
        text = str(source_or_path)
        src_label = "<inline>"

    dev = device or GPU_PRESETS["rtx5090_measured"]
    kernels: list[dict[str, Any]] = []

    extracted: list[tuple[str, str, ast.FunctionDef, str, str]] = []
    allow_mod_range_by_id: dict[int, tuple[bool, bool]] = {}
    shadowed_eager_mod_by_id: dict[int, frozenset[str]] = {}
    seen_defs: set[tuple[str, str, str, str]] = set()
    parse_error: str | None = None
    embedded_parse_errors: list[str] = []

    def _collect_from_source(
        src_text: str,
        *,
        origin: str = "top_level",
        explicit_entrypoints: frozenset[str] = frozenset(),
    ) -> tuple[set[str], set[str]]:
        sub_tree = ast.parse(src_text)
        lines_sub = src_text.splitlines(keepends=True)
        allow_rng_mod, allow_tl_rng_mod = _ast_scope_range_flags(sub_tree.body)
        shadowed_eager_mod = _ast_scope_shadowed_eager(sub_tree.body)

        _try_types: tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
        local_extracted: list[tuple[str, str, ast.FunctionDef, str, str]] = []
        node_idx_by_id: dict[int, int] = {}

        def _copy_live(ld: dict[str, set[int]] | None) -> dict[str, set[int]] | None:
            if ld is None:
                return None
            return {k: set(v) for k, v in ld.items() if v}

        def _merge_live(dicts: list[dict[str, set[int]]]) -> dict[str, set[int]]:
            out_ld: dict[str, set[int]] = {}
            for d in dicts:
                for k, idxs in d.items():
                    if idxs:
                        out_ld.setdefault(k, set()).update(idxs)
            return out_ld

        def _merge_into_live(dst: dict[str, set[int]], src: dict[str, set[int]]) -> None:
            for k, idxs in src.items():
                if idxs:
                    dst.setdefault(k, set()).update(idxs)

        def _exc_acc_new(b_defs: set[str], l_defs: dict[str, set[int]] | None) -> list[Any]:
            return [set(b_defs), _copy_live(l_defs) if l_defs is not None else None]

        def _exc_acc_fold(dst: list[Any] | None, src: list[Any] | None) -> None:
            if dst is not None and src is not None:
                dst[0].intersection_update(src[0])
                if dst[1] is not None and src[1] is not None:
                    _merge_into_live(dst[1], src[1])

        def _exc_acc_sync(acc: list[Any] | None, b_defs: set[str], l_defs: dict[str, set[int]] | None) -> None:
            if acc is not None:
                acc[0].intersection_update(b_defs)
                if acc[1] is not None and l_defs is not None:
                    _merge_into_live(acc[1], l_defs)

        def _kill_bound_and_live(
            b_defs: set[str],
            l_defs: dict[str, set[int]] | None,
            names: Any,
            exc_acc: list[Any] | None = None,
        ) -> None:
            if not names:
                return
            if isinstance(names, tuple):
                def_n, may_n = names
                if def_n:
                    b_defs.difference_update(def_n)
                    if l_defs is not None:
                        for _nm in def_n:
                            l_defs.pop(_nm, None)
                    if exc_acc is not None:
                        exc_acc[0].difference_update(def_n)
                if may_n:
                    b_defs.difference_update(may_n)
                    if exc_acc is not None:
                        exc_acc[0].difference_update(may_n)
                return
            b_defs.difference_update(names)
            if l_defs is not None:
                for _nm in names:
                    l_defs.pop(_nm, None)
            if exc_acc is not None:
                exc_acc[0].difference_update(names)

        def _visit_stmts(
            stmts: list[ast.stmt],
            cur_origin: str,
            bound_defs: set[str],
            maybe_defs: set[str],
            *,
            is_module_top: bool = True,
            collect_findings: bool = True,
            live_defs: dict[str, set[int]] | None = None,
            exc_acc: list[Any] | None = None,
            break_snaps: list[set[str]] | None = None,
            cont_snaps: list[set[str]] | None = None,
            break_lives: list[dict[str, set[int]]] | None = None,
            cont_lives: list[dict[str, set[int]]] | None = None,
            scope_allow_rng: bool = allow_rng_mod,
            scope_allow_tl_rng: bool = allow_tl_rng_mod,
            scope_shadowed_eager: frozenset[str] = shadowed_eager_mod,
        ) -> bool:
            def _walrus(n: ast.AST | None, *, expand_gen: bool = False) -> tuple[set[str], set[str]]:
                return _ast_expr_walrus_split(
                    n,
                    allow_builtin_range=scope_allow_rng,
                    allow_tl_range=scope_allow_tl_rng,
                    expand_top_genexp=expand_gen,
                    shadowed_eager=scope_shadowed_eager,
                )

            def _scan(n: ast.AST) -> None:
                _scan_calls_in_node(n, cur_origin, allow_rng=scope_allow_rng, allow_tl_rng=scope_allow_tl_rng, shadowed_eager=scope_shadowed_eager)

            def _nested_fn_flags(fn_st: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool, frozenset[str]]:
                p_nms = {
                    a.arg
                    for a in (
                        list(fn_st.args.posonlyargs)
                        + list(fn_st.args.args)
                        + list(fn_st.args.kwonlyargs)
                        + ([fn_st.args.vararg] if fn_st.args.vararg else [])
                        + ([fn_st.args.kwarg] if fn_st.args.kwarg else [])
                    )
                }
                fr, ftl = _ast_scope_range_flags(fn_st.body, extra_bound_names=p_nms)
                fse = scope_shadowed_eager | _ast_scope_shadowed_eager(fn_st.body, extra_bound_names=p_nms)
                return bool(scope_allow_rng and fr), bool(scope_allow_tl_rng and ftl), fse

            for stmt in stmts:
                if isinstance(stmt, ast.Break):
                    if is_module_top and break_snaps is not None:
                        break_snaps.append(set(bound_defs))
                    if is_module_top and break_lives is not None and live_defs is not None:
                        break_lives.append(_copy_live(live_defs) or {})
                    return False
                if isinstance(stmt, ast.Continue):
                    if is_module_top and cont_snaps is not None:
                        cont_snaps.append(set(bound_defs))
                    if is_module_top and cont_lives is not None and live_defs is not None:
                        cont_lives.append(_copy_live(live_defs) or {})
                    return False
                if isinstance(stmt, (ast.Return, ast.Raise)):
                    if isinstance(stmt, ast.Return):
                        if stmt.value is not None:
                            if is_module_top:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                            if collect_findings:
                                _scan(stmt.value)
                    else:
                        if stmt.exc is not None:
                            if is_module_top:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.exc), exc_acc)
                            if collect_findings:
                                _scan(stmt.exc)
                        if stmt.cause is not None:
                            if is_module_top:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.cause), exc_acc)
                            if collect_findings:
                                _scan(stmt.cause)
                    return False
                if isinstance(stmt, ast.Assert):
                    tv_a = _ast_static_truth(stmt.test)
                    if is_module_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.test), exc_acc)
                        if stmt.msg is not None and tv_a is not True:
                            w_msg_def, w_msg_may = _walrus(stmt.msg)
                            w_msg_all = w_msg_def | w_msg_may
                            maybe_defs.update(w_msg_all)
                            if exc_acc is not None and w_msg_all:
                                exc_acc[0].difference_update(w_msg_all)
                    if collect_findings:
                        _scan(stmt.test)
                        if stmt.msg is not None and tv_a is not True:
                            _scan(stmt.msg)
                    if tv_a is False:
                        return False
                    continue
                if isinstance(stmt, ast.FunctionDef) and is_module_top:
                    for dec in stmt.decorator_list:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(dec), exc_acc)
                        if collect_findings:
                            _scan(dec)
                    _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.args), exc_acc)
                    if collect_findings:
                        _scan(stmt.args)
                    if stmt.returns is not None:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.returns), exc_acc)
                        if collect_findings:
                            _scan(stmt.returns)
                    has_triton_dec = any(_is_triton_kernel_decorator(d) for d in stmt.decorator_list)
                    is_explicit_ep = stmt.name in explicit_entrypoints
                    if has_triton_dec or is_explicit_ep:
                        bound_defs.add(stmt.name)
                        maybe_defs.add(stmt.name)
                        stmt_id = id(stmt)
                        if stmt_id not in node_idx_by_id:
                            dec_parts: list[str] = []
                            for dec in stmt.decorator_list:
                                seg = ast.get_source_segment(src_text, dec)
                                if seg:
                                    dec_parts.append(seg)
                            dec_slice = "\n".join(dec_parts)
                            def_ln = max(1, int(stmt.lineno))
                            def_col = int(getattr(stmt, "col_offset", 0))
                            end_ln = int(stmt.end_lineno or def_ln)
                            body = "".join(lines_sub[def_ln - 1 : end_ln])
                            def_origin = f"{cur_origin}:{stmt.name}@L{def_ln}C{def_col}"
                            node_idx_by_id[stmt_id] = len(local_extracted)
                            local_extracted.append((stmt.name, def_origin, stmt, dec_slice, body))
                        if live_defs is not None:
                            idx_cur = node_idx_by_id[stmt_id]
                            live_defs[stmt.name] = {idx_cur}
                            if exc_acc is not None and exc_acc[1] is not None:
                                exc_acc[1].setdefault(stmt.name, set()).add(idx_cur)
                    else:
                        # Non-Triton def shadows any prior Triton kernel definition of the same name (kills R15 P2-06!).
                        _kill_bound_and_live(bound_defs, live_defs, {stmt.name}, exc_acc)
                    if collect_findings and stmt.body:
                        sub_rng, sub_tl, sub_se = _nested_fn_flags(stmt)
                        _visit_stmts(stmt.body, cur_origin, set(), maybe_defs, is_module_top=False, collect_findings=True, scope_allow_rng=sub_rng, scope_allow_tl_rng=sub_tl, scope_shadowed_eager=sub_se)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if is_module_top:
                        for dec in stmt.decorator_list:
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(dec), exc_acc)
                        if isinstance(stmt, ast.ClassDef):
                            for base_e in stmt.bases:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(base_e), exc_acc)
                            for kw_e in stmt.keywords:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(kw_e), exc_acc)
                        else:
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.args), exc_acc)
                            if stmt.returns is not None:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.returns), exc_acc)
                        _kill_bound_and_live(bound_defs, live_defs, {stmt.name}, exc_acc)
                        if isinstance(stmt, ast.ClassDef):
                            _kill_bound_and_live(
                                bound_defs,
                                live_defs,
                                _ast_class_global_killed_split(stmt, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng),
                                exc_acc,
                            )
                    if collect_findings:
                        for dec in stmt.decorator_list:
                            _scan(dec)
                        if isinstance(stmt, ast.ClassDef):
                            for base_e in stmt.bases:
                                _scan(base_e)
                            for kw_e in stmt.keywords:
                                _scan(kw_e)
                        else:
                            _scan(stmt.args)
                            if stmt.returns is not None:
                                _scan(stmt.returns)
                    if stmt.body and (collect_findings or isinstance(stmt, ast.ClassDef)):
                        if isinstance(stmt, ast.ClassDef):
                            cr, ctl = _ast_scope_range_flags(stmt.body)
                            sub_rng, sub_tl = bool(scope_allow_rng and cr), bool(scope_allow_tl_rng and ctl)
                            sub_se = scope_shadowed_eager | _ast_scope_shadowed_eager(stmt.body)
                        else:
                            sub_rng, sub_tl, sub_se = _nested_fn_flags(stmt)
                        ft_cls = _visit_stmts(stmt.body, cur_origin, set(), maybe_defs, is_module_top=False, collect_findings=collect_findings, scope_allow_rng=sub_rng, scope_allow_tl_rng=sub_tl, scope_shadowed_eager=sub_se)
                        if isinstance(stmt, ast.ClassDef) and not ft_cls:
                            return False
                elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    if is_module_top:
                        imp_names, is_star = _ast_import_bound_names(stmt)
                        if is_star:
                            bound_defs.clear()
                            if exc_acc is not None:
                                exc_acc[0].clear()
                            if live_defs is not None:
                                live_defs.clear()
                        else:
                            _kill_bound_and_live(bound_defs, live_defs, imp_names, exc_acc)
                elif isinstance(stmt, ast.Delete):
                    if is_module_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt), exc_acc)
                        for dt in stmt.targets:
                            _kill_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(dt), exc_acc)
                    if collect_findings:
                        _scan(stmt)
                elif isinstance(stmt, ast.Assign):
                    if is_module_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                        for tgt in stmt.targets:
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(tgt), exc_acc)
                            _kill_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(tgt), exc_acc)
                    if collect_findings:
                        _scan(stmt)
                elif isinstance(stmt, ast.AnnAssign):
                    if is_module_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.annotation), exc_acc)
                        if stmt.value is not None:
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.target), exc_acc)
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                            _kill_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(stmt.target), exc_acc)
                        elif isinstance(stmt.target, ast.Attribute):
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.target.value), exc_acc)
                        elif isinstance(stmt.target, ast.Subscript):
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.target.value), exc_acc)
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.target.slice), exc_acc)
                    if collect_findings:
                        _scan(stmt)
                elif isinstance(stmt, ast.AugAssign):
                    if is_module_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.target), exc_acc)
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                        _kill_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(stmt.target), exc_acc)
                    if collect_findings:
                        _scan(stmt)
                elif isinstance(stmt, ast.If):
                    keep_top = bool(is_module_top)
                    if keep_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.test), exc_acc)
                    if collect_findings:
                        _scan(stmt.test)
                    tv = _ast_static_truth(stmt.test)
                    if tv is True:
                        if not _visit_stmts(stmt.body, cur_origin, bound_defs, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager):
                            return False
                    elif tv is False:
                        if stmt.orelse and not _visit_stmts(stmt.orelse, cur_origin, bound_defs, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager):
                            return False
                    else:
                        bt = set(bound_defs)
                        be = set(bound_defs)
                        lt = _copy_live(live_defs)
                        le = _copy_live(live_defs)
                        ft_t = _visit_stmts(stmt.body, cur_origin, bt, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=lt, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                        ft_e = _visit_stmts(stmt.orelse, cur_origin, be, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=le, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager) if stmt.orelse else True
                        ft_exits = ([bt] if ft_t else []) + ([be] if ft_e else [])
                        if not ft_exits:
                            return False
                        if keep_top:
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*ft_exits))
                            if live_defs is not None:
                                merged_l = _merge_live(([lt] if (ft_t and lt is not None) else []) + ([le] if (ft_e and le is not None) else []))
                                live_defs.clear()
                                live_defs.update(merged_l)
                elif isinstance(stmt, ast.While):
                    keep_top = bool(is_module_top)
                    test_walrus = _walrus(stmt.test)
                    if keep_top:
                        _kill_bound_and_live(bound_defs, live_defs, test_walrus, exc_acc)
                    if collect_findings:
                        _scan(stmt.test)
                    tv = _ast_static_truth(stmt.test)
                    if tv is False:
                        if stmt.orelse and not _visit_stmts(stmt.orelse, cur_origin, bound_defs, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager):
                            return False
                    else:
                        if keep_top:
                            entry_b = set(bound_defs)
                            entry_l = _copy_live(live_defs) if live_defs is not None else None
                            hdr_b = set(entry_b)
                            hdr_l = _copy_live(entry_l)
                            pass_idx = 0
                            while True:
                                bl = set(hdr_b)
                                ll = _copy_live(hdr_l)
                                l_brks: list[set[str]] = []
                                l_conts: list[set[str]] = []
                                l_brk_ls: list[dict[str, set[int]]] = []
                                l_cont_ls: list[dict[str, set[int]]] = []
                                pass_exc_acc = exc_acc if pass_idx == 0 else None
                                ft_l = _visit_stmts(
                                    stmt.body,
                                    cur_origin,
                                    bl,
                                    maybe_defs,
                                    is_module_top=True,
                                    collect_findings=bool(collect_findings and pass_idx == 0),
                                    live_defs=ll,
                                    exc_acc=pass_exc_acc,
                                    break_snaps=l_brks,
                                    cont_snaps=l_conts,
                                    break_lives=l_brk_ls,
                                    cont_lives=l_cont_ls,
                                    scope_allow_rng=scope_allow_rng,
                                    scope_allow_tl_rng=scope_allow_tl_rng,
                                    scope_shadowed_eager=scope_shadowed_eager,
                                )
                                back_b_pool = ([bl] if ft_l else []) + l_conts
                                next_hdr_b = set(hdr_b)
                                if back_b_pool:
                                    next_hdr_b = hdr_b & set.intersection(*([entry_b] + back_b_pool))
                                next_hdr_b.difference_update(test_walrus[0] | test_walrus[1])
                                next_hdr_l = _copy_live(hdr_l)
                                if next_hdr_l is not None:
                                    back_l_pool = ([ll] if (ft_l and ll is not None) else []) + l_cont_ls
                                    if back_l_pool:
                                        next_hdr_l = _merge_live(([entry_l] if entry_l is not None else []) + [next_hdr_l] + back_l_pool)
                                        for _wn in test_walrus[0]:
                                            next_hdr_l.pop(_wn, None)
                                if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                                    break
                                hdr_b = next_hdr_b
                                hdr_l = next_hdr_l
                                pass_idx += 1
                            if pass_idx > 0:
                                _exc_acc_sync(exc_acc, hdr_b, hdr_l)
                            normal_state = set(hdr_b)
                            exit_states: list[set[str]] = list(l_brks)
                            exit_lives: list[dict[str, set[int]]] = list(l_brk_ls)
                            if stmt.orelse and tv is not True:
                                be = set(normal_state)
                                le = _copy_live(hdr_l)
                                ft_e = _visit_stmts(stmt.orelse, cur_origin, be, maybe_defs, is_module_top=True, collect_findings=collect_findings, live_defs=le, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                                if ft_e:
                                    exit_states.append(be)
                                    if le is not None:
                                        exit_lives.append(le)
                            elif tv is not True:
                                exit_states.append(normal_state)
                                if hdr_l is not None:
                                    exit_lives.append(hdr_l)
                            if not exit_states:
                                return False
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*exit_states))
                            if live_defs is not None:
                                merged_w = _merge_live(exit_lives)
                                live_defs.clear()
                                live_defs.update(merged_w)
                        else:
                            _visit_stmts(stmt.body, cur_origin, set(), maybe_defs, is_module_top=False, collect_findings=collect_findings, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                            ft_e = True
                            if stmt.orelse and tv is not True:
                                ft_e = _visit_stmts(stmt.orelse, cur_origin, set(), maybe_defs, is_module_top=False, collect_findings=collect_findings, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                            if (tv is True or not ft_e) and not _ast_body_may_break(stmt.body, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng):
                                return False
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    keep_top = bool(is_module_top)
                    if keep_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.iter, expand_gen=True), exc_acc)
                    if collect_findings:
                        if isinstance(stmt.iter, ast.GeneratorExp):
                            for ch_g in _comp_reachable_children(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng, shadowed_eager=scope_shadowed_eager):
                                _scan(ch_g)
                        else:
                            _scan(stmt.iter)
                    if _ast_iter_is_definitely_empty(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng):
                        if stmt.orelse and not _visit_stmts(stmt.orelse, cur_origin, bound_defs, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager):
                            return False
                        continue
                    if collect_findings:
                        _scan(stmt.target)
                    tgt_w_def, tgt_w_may = _walrus(stmt.target)
                    tgt_kill = (_ast_assigned_name_ids(stmt.target) | tgt_w_def, tgt_w_may)
                    tgt_kill_all = tgt_kill[0] | tgt_kill[1]
                    if keep_top:
                        entry_b = set(bound_defs)
                        entry_l = _copy_live(live_defs) if live_defs is not None else None
                        iter_nonempty = _ast_iter_is_definitely_nonempty(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng)
                        if iter_nonempty:
                            b0 = set(entry_b)
                            l0 = _copy_live(entry_l)
                            _kill_bound_and_live(b0, l0, tgt_kill, exc_acc)
                            b0_start = set(b0)
                            l0_start = _copy_live(l0)
                            l_brks: list[set[str]] = []
                            l_conts: list[set[str]] = []
                            l_brk_ls: list[dict[str, set[int]]] = []
                            l_cont_ls: list[dict[str, set[int]]] = []
                            ft0 = _visit_stmts(
                                stmt.body,
                                cur_origin,
                                b0,
                                maybe_defs,
                                is_module_top=True,
                                collect_findings=collect_findings,
                                live_defs=l0,
                                exc_acc=exc_acc,
                                break_snaps=l_brks,
                                cont_snaps=l_conts,
                                break_lives=l_brk_ls,
                                cont_lives=l_cont_ls,
                                scope_allow_rng=scope_allow_rng,
                                scope_allow_tl_rng=scope_allow_tl_rng,
                                scope_shadowed_eager=scope_shadowed_eager,
                            )
                            b_step_pool = ([b0] if ft0 else []) + l_conts
                            l_step_pool = ([l0] if (ft0 and l0 is not None) else []) + l_cont_ls
                            normal_reached = bool(b_step_pool)
                            if b_step_pool:
                                seed_b = set.intersection(*b_step_pool)
                                seed_l = _merge_live(l_step_pool) if entry_l is not None else None
                                hdr_b = set(seed_b)
                                hdr_l = _copy_live(seed_l)
                                while True:
                                    b_loop = set(hdr_b)
                                    l_loop = _copy_live(hdr_l)
                                    _kill_bound_and_live(b_loop, l_loop, tgt_kill)
                                    if b_loop == b0_start and l_loop == l0_start:
                                        break
                                    pass_brks: list[set[str]] = []
                                    pass_conts: list[set[str]] = []
                                    pass_brk_ls: list[dict[str, set[int]]] = []
                                    pass_cont_ls: list[dict[str, set[int]]] = []
                                    ft_l = _visit_stmts(
                                        stmt.body,
                                        cur_origin,
                                        b_loop,
                                        maybe_defs,
                                        is_module_top=True,
                                        collect_findings=False,
                                        live_defs=l_loop,
                                        exc_acc=None,
                                        break_snaps=pass_brks,
                                        cont_snaps=pass_conts,
                                        break_lives=pass_brk_ls,
                                        cont_lives=pass_cont_ls,
                                        scope_allow_rng=scope_allow_rng,
                                        scope_allow_tl_rng=scope_allow_tl_rng,
                                        scope_shadowed_eager=scope_shadowed_eager,
                                    )
                                    l_brks.extend(pass_brks)
                                    l_brk_ls.extend(pass_brk_ls)
                                    back_b_pool = ([b_loop] if ft_l else []) + pass_conts
                                    next_hdr_b = hdr_b & set.intersection(*([seed_b] + back_b_pool)) if back_b_pool else set(hdr_b)
                                    next_hdr_l = _copy_live(hdr_l)
                                    if next_hdr_l is not None:
                                        back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + pass_cont_ls
                                        if back_l_pool:
                                            next_hdr_l = _merge_live(([seed_l] if seed_l is not None else []) + [next_hdr_l] + back_l_pool)
                                    if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                                        break
                                    hdr_b = next_hdr_b
                                    hdr_l = next_hdr_l
                            else:
                                hdr_b = set()
                                hdr_l = {} if entry_l is not None else None
                            normal_state = set(hdr_b)
                            exit_states = list(l_brks)
                            exit_lives = list(l_brk_ls)
                            if normal_reached:
                                if stmt.orelse:
                                    be = set(normal_state)
                                    le = _copy_live(hdr_l)
                                    ft_e = _visit_stmts(stmt.orelse, cur_origin, be, maybe_defs, is_module_top=True, collect_findings=collect_findings, live_defs=le, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                                    if ft_e:
                                        exit_states.append(be)
                                        if le is not None:
                                            exit_lives.append(le)
                                else:
                                    exit_states.append(normal_state)
                                    if hdr_l is not None:
                                        exit_lives.append(hdr_l)
                        else:
                            hdr_b = set(entry_b)
                            hdr_l = _copy_live(entry_l)
                            pass_idx = 0
                            while True:
                                b_loop = set(hdr_b)
                                l_loop = _copy_live(hdr_l)
                                pass_exc_acc = exc_acc if pass_idx == 0 else None
                                _kill_bound_and_live(b_loop, l_loop, tgt_kill, pass_exc_acc)
                                l_brks = []
                                l_conts = []
                                l_brk_ls = []
                                l_cont_ls = []
                                ft_l = _visit_stmts(
                                    stmt.body,
                                    cur_origin,
                                    b_loop,
                                    maybe_defs,
                                    is_module_top=True,
                                    collect_findings=bool(collect_findings and pass_idx == 0),
                                    live_defs=l_loop,
                                    exc_acc=pass_exc_acc,
                                    break_snaps=l_brks,
                                    cont_snaps=l_conts,
                                    break_lives=l_brk_ls,
                                    cont_lives=l_cont_ls,
                                    scope_allow_rng=scope_allow_rng,
                                    scope_allow_tl_rng=scope_allow_tl_rng,
                                    scope_shadowed_eager=scope_shadowed_eager,
                                )
                                back_b_pool = ([b_loop] if ft_l else []) + l_conts
                                next_hdr_b = set(hdr_b)
                                if back_b_pool:
                                    next_hdr_b = hdr_b & set.intersection(*([entry_b] + back_b_pool))
                                next_hdr_l = _copy_live(hdr_l)
                                if next_hdr_l is not None:
                                    back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + l_cont_ls
                                    if back_l_pool:
                                        next_hdr_l = _merge_live(([entry_l] if entry_l is not None else []) + [next_hdr_l] + back_l_pool)
                                if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                                    break
                                hdr_b = next_hdr_b
                                hdr_l = next_hdr_l
                                pass_idx += 1
                            if pass_idx > 0:
                                _exc_acc_sync(exc_acc, set(hdr_b) - tgt_kill_all, hdr_l)
                            normal_state = set(hdr_b)
                            exit_states = list(l_brks)
                            exit_lives = list(l_brk_ls)
                            if stmt.orelse:
                                be = set(normal_state)
                                le = _copy_live(hdr_l)
                                ft_e = _visit_stmts(stmt.orelse, cur_origin, be, maybe_defs, is_module_top=True, collect_findings=collect_findings, live_defs=le, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                                if ft_e:
                                    exit_states.append(be)
                                    if le is not None:
                                        exit_lives.append(le)
                            else:
                                exit_states.append(normal_state)
                                if hdr_l is not None:
                                    exit_lives.append(hdr_l)
                        if not exit_states:
                            return False
                        bound_defs.clear()
                        bound_defs.update(set.intersection(*exit_states))
                        if live_defs is not None:
                            merged_f = _merge_live(exit_lives)
                            live_defs.clear()
                            live_defs.update(merged_f)
                    else:
                        ft_b = _visit_stmts(stmt.body, cur_origin, set(), maybe_defs, is_module_top=False, collect_findings=collect_findings, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                        may_brk_f, may_cont_f, _ = _ast_stmts_exit_info(stmt.body, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng)
                        body_adv_f = ft_b or may_cont_f
                        if _ast_iter_is_definitely_nonempty(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng) and not body_adv_f:
                            if not may_brk_f:
                                return False
                            continue
                        if stmt.orelse:
                            ft_e = _visit_stmts(stmt.orelse, cur_origin, set(), maybe_defs, is_module_top=False, collect_findings=collect_findings, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                            if not ft_e and not may_brk_f:
                                return False
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    keep_top = bool(is_module_top)
                    for item in stmt.items:
                        if keep_top:
                            _kill_bound_and_live(bound_defs, live_defs, _walrus(item.context_expr), exc_acc)
                        if collect_findings:
                            _scan(item.context_expr)
                        if item.optional_vars is not None:
                            if collect_findings:
                                _scan(item.optional_vars)
                            if keep_top:
                                _kill_bound_and_live(bound_defs, live_defs, _walrus(item.optional_vars), exc_acc)
                                _kill_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(item.optional_vars), exc_acc)
                    if stmt.body:
                        w_acc = _exc_acc_new(bound_defs, live_defs) if keep_top else None
                        ft_w = _visit_stmts(stmt.body, cur_origin, bound_defs, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=live_defs, exc_acc=w_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                        if keep_top and w_acc is not None:
                            _exc_acc_fold(exc_acc, w_acc)
                            # Always merge exception-suppression paths even when `with` body also falls through cleanly (kills R18 P1-04!).
                            b_cands = ([set(bound_defs)] if ft_w else []) + [w_acc[0]]
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*b_cands))
                            if live_defs is not None and w_acc[1] is not None:
                                l_cands = ([_copy_live(live_defs) or {}] if ft_w else []) + [w_acc[1]]
                                merged_wl = _merge_live(l_cands)
                                live_defs.clear()
                                live_defs.update(merged_wl)
                        elif (not keep_top) and (not ft_w) and _with_body_returns_cleanly(stmt.body):
                            return False
                elif isinstance(stmt, _try_types):
                    keep_top = bool(is_module_top)
                    has_fin = bool(stmt.finalbody)
                    inner_brks = [] if (keep_top and has_fin and break_snaps is not None) else (break_snaps if keep_top else None)
                    inner_conts = [] if (keep_top and has_fin and cont_snaps is not None) else (cont_snaps if keep_top else None)
                    inner_brk_ls = [] if (keep_top and has_fin and break_lives is not None) else (break_lives if keep_top else None)
                    inner_cont_ls = [] if (keep_top and has_fin and cont_lives is not None) else (cont_lives if keep_top else None)
                    b_try = set(bound_defs)
                    l_try = _copy_live(live_defs)
                    local_acc = _exc_acc_new(bound_defs, live_defs) if keep_top else None
                    ft_try = _visit_stmts(stmt.body, cur_origin, b_try, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=l_try, exc_acc=local_acc, break_snaps=inner_brks, cont_snaps=inner_conts, break_lives=inner_brk_ls, cont_lives=inner_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager) if stmt.body else True
                    if keep_top and ft_try and local_acc is not None:
                        _exc_acc_sync(local_acc, b_try, l_try)
                    if keep_top and not has_fin:
                        _exc_acc_fold(exc_acc, local_acc)
                    exc_entry = set(local_acc[0]) if (keep_top and local_acc is not None) else set()
                    exc_live_entry = _copy_live(local_acc[1]) if (keep_top and local_acc is not None) else None
                    h_acc = local_acc if (keep_top and has_fin) else (exc_acc if keep_top else None)
                    if stmt.handlers:
                        h_exits: list[set[str]] = []
                        h_exit_ls: list[dict[str, set[int]]] = []
                        any_h_ft = False
                        h_type_b = set(exc_entry)
                        h_type_l = _copy_live(exc_live_entry)
                        for h in stmt.handlers:
                            if getattr(h, "type", None) is not None:
                                if keep_top:
                                    _kill_bound_and_live(h_type_b, h_type_l, _walrus(h.type), h_acc)
                                if collect_findings:
                                    _scan(h.type)
                            bh = set(h_type_b)
                            lh = _copy_live(h_type_l)
                            h_nm = getattr(h, "name", None)
                            if keep_top and isinstance(h_nm, str):
                                _kill_bound_and_live(bh, lh, {h_nm}, h_acc)
                            h_brks: list[set[str]] | None = [] if (keep_top and inner_brks is not None) else None
                            h_conts: list[set[str]] | None = [] if (keep_top and inner_conts is not None) else None
                            h_brk_ls: list[dict[str, set[int]]] | None = [] if (keep_top and inner_brk_ls is not None) else None
                            h_cont_ls: list[dict[str, set[int]]] | None = [] if (keep_top and inner_cont_ls is not None) else None
                            ft_h = _visit_stmts(h.body, cur_origin, bh, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=lh, exc_acc=h_acc, break_snaps=h_brks, cont_snaps=h_conts, break_lives=h_brk_ls, cont_lives=h_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                            if keep_top and isinstance(h_nm, str):
                                _kill_bound_and_live(bh, lh, {h_nm}, h_acc)
                                if h_brks is not None:
                                    for hb in h_brks:
                                        hb.discard(h_nm)
                                if h_conts is not None:
                                    for hc in h_conts:
                                        hc.discard(h_nm)
                                if h_brk_ls is not None:
                                    for hbl in h_brk_ls:
                                        hbl.pop(h_nm, None)
                                if h_cont_ls is not None:
                                    for hcl in h_cont_ls:
                                        hcl.pop(h_nm, None)
                            if inner_brks is not None and h_brks is not None:
                                inner_brks.extend(h_brks)
                            if inner_conts is not None and h_conts is not None:
                                inner_conts.extend(h_conts)
                            if inner_brk_ls is not None and h_brk_ls is not None:
                                inner_brk_ls.extend(h_brk_ls)
                            if inner_cont_ls is not None and h_cont_ls is not None:
                                inner_cont_ls.extend(h_cont_ls)
                            if ft_h:
                                any_h_ft = True
                                if keep_top:
                                    h_exits.append(bh)
                                    if lh is not None:
                                        h_exit_ls.append(lh)
                        ft_else = False
                        if stmt.orelse and ft_try:
                            ft_else = _visit_stmts(stmt.orelse, cur_origin, b_try, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=l_try, exc_acc=h_acc, break_snaps=inner_brks, cont_snaps=inner_conts, break_lives=inner_brk_ls, cont_lives=inner_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                        elif not stmt.orelse:
                            ft_else = ft_try
                        if keep_top and ft_else:
                            h_exits.append(b_try)
                            if l_try is not None:
                                h_exit_ls.append(l_try)
                        ft_overall = bool(ft_else or any_h_ft)
                        if keep_top and h_exits:
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*h_exits))
                            if live_defs is not None:
                                merged_h = _merge_live(h_exit_ls)
                                live_defs.clear()
                                live_defs.update(merged_h)
                    else:
                        ft_else = False
                        if stmt.orelse and ft_try:
                            ft_else = _visit_stmts(stmt.orelse, cur_origin, b_try, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=l_try, exc_acc=h_acc, break_snaps=inner_brks, cont_snaps=inner_conts, break_lives=inner_brk_ls, cont_lives=inner_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                        elif not stmt.orelse:
                            ft_else = ft_try
                        ft_overall = ft_else
                        if keep_top and ft_overall:
                            bound_defs.clear()
                            bound_defs.update(b_try)
                            if live_defs is not None and l_try is not None:
                                live_defs.clear()
                                live_defs.update(l_try)
                    if stmt.finalbody:
                        if keep_top:
                            def _run_finally_on_pending(pending_b: list[set[str]] | None, out_b: list[set[str]] | None, out_l: list[dict[str, set[int]]] | None, pending_l: list[dict[str, set[int]]] | None = None, out_acc: list[Any] | None = None) -> None:
                                if not pending_b and not pending_l:
                                    return
                                n_items = max(len(pending_b or ()), len(pending_l or ()))
                                seen_p: set[frozenset[str]] = set()
                                for idx_p in range(n_items):
                                    sb = set(pending_b[idx_p]) if (pending_b is not None and idx_p < len(pending_b)) else set()
                                    sl = _copy_live(pending_l[idx_p]) if (pending_l is not None and idx_p < len(pending_l)) else (_copy_live(exc_live_entry) if live_defs is not None else None)
                                    sig_p = frozenset(sb)
                                    if sig_p in seen_p and sl is None:
                                        continue
                                    seen_p.add(sig_p)
                                    fb_out: list[set[str]] | None = [] if break_snaps is not None else None
                                    fc_out: list[set[str]] | None = [] if cont_snaps is not None else None
                                    fbl_out: list[dict[str, set[int]]] | None = [] if break_lives is not None else None
                                    fcl_out: list[dict[str, set[int]]] | None = [] if cont_lives is not None else None
                                    f_acc = _exc_acc_new(sb, sl) if out_acc is not None else None
                                    ft_p = _visit_stmts(stmt.finalbody, cur_origin, sb, maybe_defs, is_module_top=True, collect_findings=False, live_defs=sl, exc_acc=f_acc, break_snaps=fb_out, cont_snaps=fc_out, break_lives=fbl_out, cont_lives=fcl_out, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                                    if break_snaps is not None and fb_out:
                                        break_snaps.extend(fb_out)
                                    if cont_snaps is not None and fc_out:
                                        cont_snaps.extend(fc_out)
                                    if break_lives is not None and fbl_out:
                                        break_lives.extend(fbl_out)
                                    if cont_lives is not None and fcl_out:
                                        cont_lives.extend(fcl_out)
                                    if out_acc is not None:
                                        _exc_acc_fold(out_acc, f_acc)
                                    if ft_p:
                                        if out_b is not None:
                                            out_b.append(sb)
                                        if out_l is not None and sl is not None:
                                            out_l.append(sl)
                                        if out_acc is not None:
                                            _exc_acc_sync(out_acc, sb, sl)

                            _run_finally_on_pending(inner_brks, break_snaps, break_lives, inner_brk_ls, out_acc=None)
                            _run_finally_on_pending(inner_conts, cont_snaps, cont_lives, inner_cont_ls, out_acc=None)
                            fin_in = set(bound_defs) if (keep_top and ft_overall) else set(exc_entry)
                            fin_live = _copy_live(live_defs) if (keep_top and ft_overall and live_defs is not None) else _copy_live(exc_live_entry)
                            if exc_acc is not None and local_acc is not None and (local_acc[0] != fin_in or local_acc[1] != fin_live):
                                _run_finally_on_pending([local_acc[0]], None, None, [local_acc[1]] if local_acc[1] is not None else None, out_acc=exc_acc)
                        else:
                            fin_in = set(bound_defs) if (keep_top and ft_overall) else set(exc_entry)
                            fin_live = _copy_live(live_defs) if (keep_top and ft_overall and live_defs is not None) else _copy_live(exc_live_entry)
                        ft_fin = _visit_stmts(stmt.finalbody, cur_origin, fin_in, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=fin_live, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                        if keep_top and ft_fin and exc_acc is not None:
                            _exc_acc_sync(exc_acc, fin_in, fin_live)
                        if not ft_fin or not ft_overall:
                            return False
                        if keep_top:
                            bound_defs.clear()
                            bound_defs.update(fin_in)
                            if live_defs is not None and fin_live is not None:
                                live_defs.clear()
                                live_defs.update(fin_live)
                    elif not ft_overall:
                        return False
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    keep_top = bool(is_module_top)
                    if keep_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt.subject), exc_acc)
                    if collect_findings:
                        _scan(stmt.subject)
                    cur_b = set(bound_defs)
                    cur_l = _copy_live(live_defs)
                    c_bs: list[set[str]] = []
                    c_ls: list[dict[str, set[int]]] = []
                    any_c_ft = False
                    has_irref = False
                    for mc in stmt.cases:
                        pat_names = _ast_match_pattern_names(mc.pattern) if keep_top else set()
                        guard_node = getattr(mc, "guard", None)
                        guard_walrus = _walrus(guard_node) if (keep_top and guard_node is not None) else (set(), set())
                        if guard_node is not None and collect_findings:
                            _scan(guard_node)
                        bc = set(cur_b)
                        lc = _copy_live(cur_l)
                        if keep_top:
                            _kill_bound_and_live(bc, lc, pat_names, exc_acc)
                            _kill_bound_and_live(bc, lc, guard_walrus, exc_acc)
                        gtv = _ast_static_truth(guard_node)
                        if gtv is not False:
                            ft_c = _visit_stmts(mc.body, cur_origin, bc, maybe_defs, is_module_top=keep_top, collect_findings=collect_findings, live_defs=lc, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager)
                            if ft_c:
                                any_c_ft = True
                                if keep_top:
                                    c_bs.append(bc)
                                    if lc is not None:
                                        c_ls.append(lc)
                        is_irref_mc = _ast_match_pattern_is_irrefutable(mc.pattern)
                        if keep_top and guard_node is not None:
                            if is_irref_mc:
                                _kill_bound_and_live(cur_b, cur_l, pat_names, exc_acc)
                                _kill_bound_and_live(cur_b, cur_l, guard_walrus, exc_acc)
                            else:
                                # Refutable pattern-miss retains `cur_l`; only pattern-match + guard-miss adds bindings to `b_miss_g`/`l_miss_g` (kills R16 P2-02!).
                                b_miss_g = set(cur_b)
                                l_miss_g = _copy_live(cur_l)
                                _kill_bound_and_live(b_miss_g, l_miss_g, pat_names, exc_acc)
                                _kill_bound_and_live(b_miss_g, l_miss_g, guard_walrus, exc_acc)
                                cur_b &= b_miss_g
                                if cur_l is not None and l_miss_g is not None:
                                    cur_l = _merge_live([cur_l, l_miss_g])
                        if is_irref_mc and (guard_node is None or gtv is True):
                            has_irref = True
                            break
                    if stmt.cases and has_irref and not any_c_ft:
                        return False
                    if keep_top:
                        if not has_irref:
                            c_bs.append(cur_b)
                            if cur_l is not None:
                                c_ls.append(cur_l)
                        if c_bs:
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*c_bs))
                        if live_defs is not None and c_ls:
                            merged_m = _merge_live(c_ls)
                            live_defs.clear()
                            live_defs.update(merged_m)
                else:
                    if is_module_top:
                        _kill_bound_and_live(bound_defs, live_defs, _walrus(stmt), exc_acc)
                    if collect_findings:
                        _scan(stmt)
            return True

        def _scan_calls_in_node(
            root_node: ast.AST,
            cur_origin: str,
            *,
            allow_rng: bool = allow_rng_mod,
            allow_tl_rng: bool = allow_tl_rng_mod,
            shadowed_eager: frozenset[str] = shadowed_eager_mod,
        ) -> None:
            for node in _iter_reachable_ast_nodes(root_node, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng, shadowed_eager=shadowed_eager):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "triton"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "async_compile"
                ):
                    ep_names: set[str] = set()
                    has_name_arg = bool(node.args) or any(kw.arg in ("kernel_name", "name") for kw in node.keywords)
                    has_star_kw = any(kw.arg is None for kw in node.keywords)
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value.strip():
                        ep_names.add(node.args[0].value.strip())
                    else:
                        for kw in node.keywords:
                            if kw.arg in ("kernel_name", "name") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and kw.value.value.strip():
                                ep_names.add(kw.value.value.strip())
                                break
                    src_arg = None
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        src_arg = node.args[1].value
                    else:
                        for kw in node.keywords:
                            if kw.arg == "source_code" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                src_arg = kw.value.value
                                break
                    call_ln = int(getattr(node, "lineno", 0))
                    call_col = int(getattr(node, "col_offset", 0))
                    ep_tag = sorted(ep_names)[0] if ep_names else "unnamed"
                    child_origin = f"{cur_origin}->async_compile.triton:{ep_tag}@L{call_ln}C{call_col}"
                    if (has_name_arg or has_star_kw) and not ep_names:
                        # Dynamic/non-literal kernel entrypoint name makes static entrypoint identification incomplete (kills R10 P1-15!)
                        embedded_parse_errors.append(
                            f"dynamic or non-literal entrypoint name in {child_origin}; entrypoint inspection incomplete"
                        )
                    if src_arg is not None:
                        try:
                            def_in_child, maybe_in_child = _collect_from_source(
                                src_arg,
                                origin=child_origin,
                                explicit_entrypoints=frozenset(ep_names),
                            )
                            # Verify every explicitly named literal entrypoint is DEFINITELY bound in embedded source (kills R11 P1-12 & R12 P1-10!)
                            for req_ep in sorted(ep_names):
                                if req_ep not in def_in_child:
                                    qual = "conditionally/ambiguously bound or unbound" if req_ep in maybe_in_child else "missing"
                                    embedded_parse_errors.append(
                                        f"{qual} explicit entrypoint {req_ep!r} in embedded source at {child_origin}; entrypoint inspection incomplete"
                                    )
                        except (SyntaxError, UnicodeEncodeError, ValueError) as exc:
                            emb_msg = f"{exc.msg} (line {exc.lineno})" if isinstance(exc, SyntaxError) else f"{type(exc).__name__}: {exc}"
                            embedded_parse_errors.append(
                                f"embedded parse error in {child_origin}: {emb_msg}"
                            )
                    else:
                        # Non-literal/dynamic source passed to async_compile.triton(...) makes static inspection incomplete (kills R9 P1-05 & R10 P2-11!)
                        embedded_parse_errors.append(
                            f"dynamic or non-literal embedded source in {child_origin}; source inspection incomplete"
                        )

        definitely_bound_defs: set[str] = set()
        maybe_bound_defs: set[str] = set()
        live_defs_top: dict[str, set[int]] = {}
        ft_mod = _visit_stmts(sub_tree.body, origin, definitely_bound_defs, maybe_bound_defs, is_module_top=True, collect_findings=True, live_defs=live_defs_top)
        if not ft_mod:
            definitely_bound_defs.clear()
        live_indices = set().union(*live_defs_top.values()) if (ft_mod and live_defs_top) else set()
        for idx_ext, ext_rec in enumerate(local_extracted):
            if idx_ext not in live_indices:
                continue
            _k_nm, _k_orig, _k_fn, _k_dec, _k_body = ext_rec
            key_def = (_k_nm, _k_orig, _k_dec, _k_body)
            if key_def not in seen_defs:
                seen_defs.add(key_def)
                allow_mod_range_by_id[id(_k_fn)] = (allow_rng_mod, allow_tl_rng_mod)
                shadowed_eager_mod_by_id[id(_k_fn)] = shadowed_eager_mod
                extracted.append(ext_rec)
        return definitely_bound_defs, maybe_bound_defs

    try:
        _collect_from_source(text)
    except SyntaxError as exc:
        parse_error = f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for kname, origin_label, func_node, _dec_slice, _body in extracted:
        # 1. Extract decorator / autotune configurations cleanly via AST (zero overwrite or silent drop across configs!)
        dec_configs = _extract_decorator_configs(func_node.decorator_list)
        any_unparsed_cfg = any(bool(c.get("unparsed_or_dynamic")) for c in dec_configs)
        warps_cands = sorted({int(c["num_warps"]) for c in dec_configs if c.get("num_warps") is not None})
        stages_cands = sorted({int(c["num_stages"]) for c in dec_configs if c.get("num_stages") is not None})
        all_cfgs_have_warps = bool(dec_configs) and all(c.get("num_warps") is not None for c in dec_configs)
        all_cfgs_have_stages = bool(dec_configs) and all(c.get("num_stages") is not None for c in dec_configs)
        config_ambiguous = bool(len(dec_configs) > 1 or len(warps_cands) > 1 or len(stages_cands) > 1 or any_unparsed_cfg)
        scalar_warps = warps_cands[0] if (len(warps_cands) == 1 and all_cfgs_have_warps and not any_unparsed_cfg) else None
        scalar_stages = stages_cands[0] if (len(stages_cands) == 1 and all_cfgs_have_stages and not any_unparsed_cfg) else None

        # 2. Extract block sizes from function signature defaults, body constant assigns, and unambiguous single config
        blocks: dict[str, int] = {}
        block_candidates: dict[str, set[int]] = {}
        static_block_defaults: set[str] = set()
        for cfg in dec_configs:
            for bk, bv in (cfg.get("blocks") or {}).items():
                block_candidates.setdefault(bk, set()).add(int(bv))
        # Positional + kwonly parameter defaults
        pos_args = list(func_node.args.posonlyargs) + list(func_node.args.args)
        defaults = list(func_node.args.defaults)
        if defaults:
            for arg_n, def_v in zip(pos_args[-len(defaults) :], defaults):
                if arg_n.arg in _BLOCK_PARAM_NAMES:
                    iv = _const_pos_int(def_v)
                    if iv is not None:
                        block_candidates.setdefault(arg_n.arg, set()).add(iv)
                        static_block_defaults.add(arg_n.arg)
        for arg_n, def_v in zip(func_node.args.kwonlyargs, func_node.args.kw_defaults):
            if arg_n.arg in _BLOCK_PARAM_NAMES and def_v is not None:
                iv = _const_pos_int(def_v)
                if iv is not None:
                    block_candidates.setdefault(arg_n.arg, set()).add(iv)
                    static_block_defaults.add(arg_n.arg)

        _mod_allow_rng, _mod_allow_tl_rng = allow_mod_range_by_id.get(id(func_node), (True, True))
        _mod_shadowed_eager = shadowed_eager_mod_by_id.get(id(func_node), frozenset())
        _fn_p_names = {
            a.arg
            for a in (
                list(func_node.args.posonlyargs)
                + list(func_node.args.args)
                + list(func_node.args.kwonlyargs)
                + ([func_node.args.vararg] if func_node.args.vararg else [])
                + ([func_node.args.kwarg] if func_node.args.kwarg else [])
            )
        }
        _fn_rng_ok, _fn_tl_ok = _ast_scope_range_flags(func_node.body, extra_bound_names=_fn_p_names)
        k_allow_rng = bool(_mod_allow_rng and _fn_rng_ok)
        k_allow_tl = bool(_mod_allow_tl_rng and _fn_tl_ok)
        k_shadowed_eager = _mod_shadowed_eager | _ast_scope_shadowed_eager(func_node.body, extra_bound_names=_fn_p_names)
        body_nodes = _iter_kernel_body_nodes(
            func_node,
            allow_builtin_range_in_mod=_mod_allow_rng,
            allow_tl_range_in_mod=_mod_allow_tl_rng,
            shadowed_eager_in_mod=_mod_shadowed_eager,
        )
        dynamic_block_vars: set[str] = set()
        n_loads = 0
        n_stores = 0
        n_atomics = 0
        has_tl_dot = False
        has_rloop = False
        has_strided_lane_idx = False

        def _assigned_target_names(node_t: ast.AST | None) -> set[str]:
            if node_t is None:
                return set()
            if isinstance(node_t, ast.Name):
                return {node_t.id}
            if isinstance(node_t, (ast.Tuple, ast.List)):
                out_n: set[str] = set()
                for el in node_t.elts:
                    out_n |= _assigned_target_names(el)
                return out_n
            if isinstance(node_t, ast.Starred):
                return _assigned_target_names(node_t.value)
            return set()

        for bn, in_cf in body_nodes:
            if isinstance(bn, ast.Assign):
                iv = _const_pos_int(bn.value)
                for tgt in bn.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in _BLOCK_PARAM_NAMES:
                        if iv is not None:
                            block_candidates.setdefault(tgt.id, set()).add(iv)
                            # Conditional assignment preserves candidate but cannot claim deterministic scalar block size (kills R8 P2-12!)
                            if in_cf:
                                dynamic_block_vars.add(tgt.id)
                            else:
                                static_block_defaults.add(tgt.id)
                        else:
                            dynamic_block_vars.add(tgt.id)
                    else:
                        for nm_b in _assigned_target_names(tgt) & _BLOCK_PARAM_NAMES:
                            dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.AnnAssign):
                if isinstance(bn.target, ast.Name) and bn.target.id in _BLOCK_PARAM_NAMES:
                    iv = _const_pos_int(bn.value)
                    if iv is not None:
                        block_candidates.setdefault(bn.target.id, set()).add(iv)
                        if in_cf:
                            dynamic_block_vars.add(bn.target.id)
                        else:
                            static_block_defaults.add(bn.target.id)
                    elif bn.value is not None:
                        dynamic_block_vars.add(bn.target.id)
                else:
                    for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.AugAssign):
                for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.NamedExpr):
                for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(nm_b)
            elif isinstance(bn, (ast.With, ast.AsyncWith)):
                for w_item in bn.items:
                    for nm_b in _assigned_target_names(w_item.optional_vars) & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.Delete):
                for d_tgt in bn.targets:
                    for nm_b in _assigned_target_names(d_tgt) & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.ExceptHandler):
                if isinstance(bn.name, str) and bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
            elif hasattr(ast, "MatchAs") and isinstance(bn, ast.MatchAs):
                if isinstance(bn.name, str) and bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
            elif hasattr(ast, "MatchStar") and isinstance(bn, ast.MatchStar):
                if isinstance(bn.name, str) and bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
            elif hasattr(ast, "MatchMapping") and isinstance(bn, ast.MatchMapping):
                if isinstance(bn.rest, str) and bn.rest in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.rest)
            elif isinstance(bn, ast.Call):
                cname = _ast_dotted_name(bn.func)
                if cname in ("tl.load", "triton.language.load"):
                    n_loads += 1
                elif cname in ("tl.store", "triton.language.store"):
                    n_stores += 1
                elif cname.startswith("tl.atomic_") or cname.startswith("triton.language.atomic_"):
                    n_atomics += 1
                elif cname in ("tl.dot", "triton.language.dot"):
                    has_tl_dot = True
            elif isinstance(bn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
                    static_block_defaults.discard(bn.name)
            elif isinstance(bn, (ast.Import, ast.ImportFrom)):
                imp_names, is_star = _ast_import_bound_names(bn)
                if is_star:
                    dynamic_block_vars.update(_BLOCK_PARAM_NAMES)
                    static_block_defaults.clear()
                else:
                    for nm_b in imp_names & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
                        static_block_defaults.discard(nm_b)
            elif isinstance(bn, (ast.For, ast.AsyncFor)):
                for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(nm_b)
                # Only count actual loop-bound target variables (NOT subscript indices like `for arr[roffset] in range(8)`; kills R12 P2-07!)
                tgt_names = _assigned_target_names(bn.target)
                iter_names = {n.id for n in _iter_reachable_expr_nodes(bn.iter, allow_builtin_range=k_allow_rng, allow_tl_range=k_allow_tl, shadowed_eager=k_shadowed_eager) if isinstance(n, ast.Name)}
                # Direct iterator call ONLY (includes `tl.static_range`; respects scope range/tl shadowing! Kills R20 P1-07!)
                direct_iter_name = _ast_dotted_name(bn.iter.func) if isinstance(bn.iter, ast.Call) else ""
                has_range_call = (
                    (direct_iter_name == "range" and k_allow_rng)
                    or (
                        direct_iter_name in ("tl.range", "triton.language.range", "tl.static_range", "triton.language.static_range")
                        and k_allow_tl
                    )
                )
                if has_range_call and ("roffset" in tgt_names or "r_offset" in tgt_names or "rnumel" in iter_names):
                    has_rloop = True
            elif isinstance(bn, ast.BinOp) and isinstance(bn.op, ast.Mult):
                left, right = bn.left, bn.right
                for a_op, b_op in ((left, right), (right, left)):
                    if isinstance(a_op, ast.Name) and a_op.id in _LANE_INDEX_NAMES:
                        # Recognize signed integer constants including `-1` / `+1` as unit stride (kills R9 P2-14!)
                        signed_iv: int | None = None
                        if isinstance(b_op, ast.Constant) and isinstance(b_op.value, int) and not isinstance(b_op.value, bool):
                            signed_iv = int(b_op.value)
                        elif (
                            isinstance(b_op, ast.UnaryOp)
                            and isinstance(b_op.op, (ast.UAdd, ast.USub))
                            and isinstance(b_op.operand, ast.Constant)
                            and isinstance(b_op.operand.value, int)
                            and not isinstance(b_op.operand.value, bool)
                        ):
                            signed_iv = -int(b_op.operand.value) if isinstance(b_op.op, ast.USub) else int(b_op.operand.value)
                        if signed_iv is not None:
                            if abs(signed_iv) >= 2:
                                has_strided_lane_idx = True
                        else:
                            has_strided_lane_idx = True

        for bk, vals in sorted(block_candidates.items()):
            if len(vals) == 1 and not any_unparsed_cfg and bk not in dynamic_block_vars:
                if len(dec_configs) <= 1 or (bk in static_block_defaults) or all(bk in (c.get("blocks") or {}) for c in dec_configs):
                    blocks[bk] = next(iter(vals))

        # Classify kernel kind using validated Triton heuristics decorators as well as symbol naming & tl.dot (kills R8 P2-13!)
        dec_heur_kinds: set[str] = set()
        for dec in func_node.decorator_list:
            dec_t = dec.func if isinstance(dec, ast.Call) else dec
            d_full = _ast_dotted_name(dec_t)
            if _is_allowed_triton_decorator_name(d_full):
                for pref in _ALLOWED_TRITON_HEURISTICS_PREFIXES:
                    if d_full.startswith(pref):
                        dec_heur_kinds.add(d_full[len(pref) :])
        dec_is_persistent_red = "persistent_reduction" in dec_heur_kinds
        dec_is_red = bool(dec_heur_kinds & {"reduction", "cooperative_reduction"})
        dec_is_template = "template" in dec_heur_kinds

        # Bare `@triton_heuristics.reduction` without explicit persistent decorator/name does NOT prove persistent reduction (kills R9 P2-15!)
        is_persistent_red = bool(dec_is_persistent_red or "_per_fused_" in kname)
        kind = "pointwise"
        if dec_is_persistent_red or "_per_fused_" in kname:
            kind = "persistent_reduction"
        elif dec_is_red or "_red_fused_" in kname:
            kind = "looped_reduction" if has_rloop else "reduction"
        elif dec_is_template or "_tem_" in kname or has_tl_dot:
            kind = "template_matmul"

        issues: list[str] = []
        if kind == "looped_reduction" and blocks.get("RBLOCK", 0) and blocks["RBLOCK"] < 256:
            issues.append(f"Looped reduction with RBLOCK={blocks['RBLOCK']}; inspect whether a persistent reduction fits registers/SMEM.")
        if n_atomics > 0:
            issues.append(f"Contains {n_atomics} global atomic op(s); inspect whether deterministic 2-stage reduction is preferable.")
        if has_strided_lane_idx:
            issues.append("Heuristic: lane/index variable multiplied by non-unit stride; check warp sector coalescing.")

        kernels.append(
            {
                "kernel": kname,
                "origin": origin_label,
                "kind": kind,
                "persistent_reduction": is_persistent_red,
                "source_blocks": blocks,
                "source_block_candidates": {k: sorted(v) for k, v in sorted(block_candidates.items())},
                "source_num_warps": scalar_warps,
                "source_num_stages": scalar_stages,
                "source_num_warps_candidates": warps_cands,
                "source_num_stages_candidates": stages_cands,
                "source_autotune_configs": dec_configs,
                "config_ambiguous": config_ambiguous,
                "config_evidence": "STATIC_SOURCE_HINT",
                "tl_loads": n_loads,
                "tl_stores": n_stores,
                "tl_atomics": n_atomics,
                "has_tl_dot": has_tl_dot,
                "reduction_loop_heuristic": has_rloop,
                "heuristic_strided_lane_index": has_strided_lane_idx,
                "issues": issues,
            }
        )

    file_parse_complete = bool(parse_error is None and not embedded_parse_errors)
    dir_inspection_complete = bool(not files_found or len(files_found) <= 1)
    parse_complete = bool(file_parse_complete and dir_inspection_complete)
    if parse_error is not None:
        ev = "UNPARSED"
    elif embedded_parse_errors:
        ev = "PARTIAL" if kernels else "UNPARSED"
    elif not dir_inspection_complete:
        ev = "PARTIAL" if kernels else "UNAVAILABLE"
    elif kernels:
        ev = "STATIC"
    else:
        ev = "UNAVAILABLE"

    return {
        "source": src_label,
        "device": dev.name,
        "n_files_found": len(files_found) if files_found else 1,
        "files_inspected": 1 if (files_found or text.strip()) else 0,
        "n_inspected_triton_kernels": len(kernels),
        "kernels": kernels,
        "parse_error": parse_error,
        "embedded_parse_errors": embedded_parse_errors,
        "file_parse_complete": file_parse_complete,
        "directory_inspection_complete": dir_inspection_complete,
        "parse_complete": parse_complete,
        "evidence": ev,
    }
