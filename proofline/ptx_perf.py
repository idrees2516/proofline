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
_INT_LIT_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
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
        # Both spill stores AND spill loads must be present to prove 0-spill (Fixes R2 P1 #5!)
        both_spill_known = spill_st is not None and spill_ld is not None
        any_positive_spill = (spill_st is not None and spill_st > 0) or (spill_ld is not None and spill_ld > 0)
        if any_positive_spill:
            entry["has_register_spill"] = True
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

        if regs is not None and regs > 0 and occ_dev is not None and threads_per_cta is not None:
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

        if regs is not None and both_spill_known:
            entry["parse_completeness"] = "complete"
            entry["evidence"] = "COMPILED"
        elif regs is not None or entry["spill_reported"] or smem_b is not None:
            entry["parse_completeness"] = "partial"
            entry["evidence"] = "PARTIAL"
        else:
            entry["parse_completeness"] = "header_only"
            entry["evidence"] = "PARTIAL"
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
            }
        if cur is None:
            continue
        # Fail closed: inside any helper `Function properties for <other>` block, NEVER parse
        # registers, smem, stack, or spill lines into the enclosing entry kernel! (Fixes R4 P1 #3!)
        if in_helper_fn_props:
            continue
        mr = _PTXAS_REGS_RE.search(line)
        if mr:
            cur["registers"] = int(mr.group(1))
        ms = _PTXAS_SMEM_RE.search(line)
        if ms:
            cur["smem_bytes"] = int(ms.group(1))
        mst = _PTXAS_STACK_RE.search(line)
        if mst:
            cur["stack_bytes"] = int(mst.group(1))
        msp_s = _PTXAS_SPILL_ST_RE.search(line)
        if msp_s:
            cur["spill_store_bytes"] = int(msp_s.group(1))
        msp_l = _PTXAS_SPILL_LD_RE.search(line)
        if msp_l:
            cur["spill_load_bytes"] = int(msp_l.group(1))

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

    # Propagate None (unknown) whenever no kernel proves True and at least one kernel is None! (Fixes R2 P1 #5!)
    if any(k["has_register_spill"] is True for k in kernels):
        any_spill: bool | None = True
    elif all(k["has_register_spill"] is False for k in kernels):
        any_spill = False
    else:
        any_spill = None
    all_complete = all(k["evidence"] == "COMPILED" for k in kernels)
    any_complete = any(k["evidence"] == "COMPILED" for k in kernels)
    top_ev = "COMPILED" if all_complete else ("PARTIAL" if any_complete or kernels else "UNPARSED")

    return {
        "status": "ok" if any_complete else "partial",
        "evidence": top_ev,
        "threads_per_cta": threads_per_cta,
        "dynamic_smem_bytes": dynamic_smem_bytes,
        "n_kernels": len(kernels),
        "any_spill": any_spill,
        "kernels": kernels,
    }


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
    """Match `ld.global...`, `ld.volatile.global...`, `ld.ca.global...` cleanly."""
    toks = opcode.lower().split(".")
    return bool(toks and toks[0] == kind and "global" in toks[1:])


def _is_local_mem_op(opcode: str) -> bool:
    toks = opcode.lower().split(".")
    return bool(toks and toks[0] in ("ld", "st") and "local" in toks[1:])


def _is_shared_mem_op(opcode: str) -> tuple[bool, bool]:
    """Return `(is_shared_load, is_shared_store)`."""
    toks = opcode.lower().split(".")
    if not toks:
        return False, False
    if toks[0] == "ldmatrix" or (toks[0] == "ld" and "shared" in toks[1:]):
        return True, False
    if toks[0] == "stmatrix" or (toks[0] == "st" and "shared" in toks[1:]):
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

    ldg_writer_idx: dict[str, int] = {}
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
        elif op.startswith("wgmma.mma_async") or op.startswith("mma."):
            # Accumulator operand 0 is read-modify-write
            dst_regs = _extract_regs(ops[0])
            src_regs = list(dst_regs) + [r for o in ops[1:] for r in _extract_regs(o)]
        else:
            dst_regs = _extract_regs(ops[0])
            src_regs = [r for o in ops[1:] for r in _extract_regs(o)]

        if is_predicated and isinstance(pred, str):
            src_regs.extend(_extract_regs(pred))

        # Near-distance load-to-use accounting (unique load count vs edge count)
        for sr in src_regs:
            if sr in ldg_writer_idx:
                dist = idx - ldg_writer_idx[sr]
                if dist <= 2:
                    near_load_indices.add(ldg_writer_idx[sr])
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
            # Serial RAW FP dependency chain (includes Horner recurrences!)
            if dr0 in src_regs:
                s_len = fp_chain.get(dr0, 0) + 1
            else:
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
                    ldg_writer_idx[dr] = idx
                elif dr in ldg_writer_idx:
                    del ldg_writer_idx[dr]
            else:
                dep_regs[dr] = dep_regs.get(dr, set()) | cur_deps
                if is_ldg:
                    ldg_writer_idx[dr] = idx
                elif dr in ldg_writer_idx:
                    del ldg_writer_idx[dr]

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

    # Separate module target resolution from explicit deployment target override (Fixes P1-03)
    explicit_target = arch if arch is not None else (device.arch if device is not None else None)
    resolved_target_str = explicit_target or mod_target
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

            # Strict opcode classification (Fixes P2 misclassification bugs!)
            if op.startswith("wgmma.mma_async") or op.startswith("mma.") or op.startswith("wmma.") or op.startswith("tcgen05.mma"):
                mix["tensor_core_mma"] += 1
                if op.startswith("wgmma."):
                    has_wgmma_op = True
                if op.startswith("tcgen05."):
                    has_tcgen05_op = True
            elif (
                op.startswith("bar.") or op.startswith("barrier.") or op.startswith("mbarrier.")
                or op.startswith("fence.") or op.startswith("membar.")
                or op.startswith("wgmma.commit_group") or op.startswith("wgmma.wait_group") or op.startswith("wgmma.fence")
                or op.startswith("cp.async.commit_group") or op.startswith("cp.async.wait_group") or op.startswith("cp.async.wait_all")
            ):
                mix["sync_and_async_wait"] += 1
                if in_loop and op.startswith("cp.async.wait_group"):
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
                            if len(ops) >= 3 and _INT_LIT_RE.match(ops[2].strip()):
                                div_val = int(ops[2].strip(), 0)
                                if div_val > 0 and (div_val & (div_val - 1)) == 0:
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
                "near_consumed_load_count": len(uniq_near_loads),
                "near_load_use_edges": tot_near_edges,
                "min_ldg_use_distance": min(min_dists) if min_dists else None,
            }
        else:
            dep_summary = {
                "n_ops": 0, "blocks_analyzed": 0, "raw_critical_chain_len": 0, "structural_parallelism_ratio": 1.0,
                "max_serial_fp_chain": 0, "serial_fp_reg": None,
                "max_reassociable_add_chain": 0, "reassociable_add_reg": None,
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
            if has_wgmma_op and (not cap.has_wgmma or (cap.arch == "sm90" and explicit_target and not target_has_a_suffix and resolved_target_str and "sm_90" in resolved_target_str.lower() and not resolved_target_str.lower().endswith("a"))):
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
                        f"on `{dep_summary['reassociable_add_reg']}` inside a single basic block (structural parallelism={dep_summary['structural_parallelism_ratio']})."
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
    if ptxas_rep is not None:
        for pk in ptxas_rep["kernels"]:
            pk_name = pk.get("kernel")
            if pk_name is not None and pk_name in ptx_entry_names:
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

    return {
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
            "instruction_counts_and_local_ops": "STATIC",
            "per_block_virtual_reg_raw_chains": "DERIVED",
            "ptxas_registers_and_spills": ptxas_ev,
            "theoretical_occupancy": occ_ev_agg,
            "caveat": (
                "PTX is virtual assembly prior to ptxas SASS lowering and register allocation; "
                "provide a matched `ptxas --verbose` log (plus launch threads_per_cta and dynamic_smem_bytes) "
                "for compiled register/spill evidence."
            ),
        },
    }


_TRITON_DEF_RE = re.compile(r"def\s+(triton_[a-zA-Z0-9_]+)\s*\(([^)]*)\)")
_META_BLOCK_RE = re.compile(r"\b(XBLOCK|RBLOCK|YBLOCK|BLOCK_M|BLOCK_N|BLOCK_K)\s*[:=]\s*(?:tl\.constexpr\s*=\s*)?(\d+)")
_WARPS_STAGES_RE = re.compile(r"""['"]?\b(num_warps|num_stages)\b['"]?\s*[:=]\s*(\d+)""")
_STRIDED_LANE_RE = re.compile(r"\b(?:xindex|rindex|xoffset|roffset|lane|offs|tid)\s*\*\s*(?:[2-9]|\d{2,}|[a-zA-Z_]\w*)")


def inspect_inductor_kernels(
    source_or_path: str | Path,
    *,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Statically inspect `@triton.jit` definitions in TorchInductor `output_code.py` source.

    Strictly isolates decorator/config slices to each kernel (preventing cross-kernel bleed),
    distinguishes source-level constexpr/autotune hints from compiled specializations, and tags
    evidence honestly as `STATIC` (or `UNAVAILABLE` if no Triton kernels are present).
    """
    files_found: list[str] = []
    if isinstance(source_or_path, Path) or (isinstance(source_or_path, str) and os.path.exists(source_or_path)):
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

    # Extract `(kname, dec_slice, body)` strictly via Python AST — fail closed on SyntaxError (never regex-scan
    # broken Python where strings/comments could contain fake `def triton_...` lines! Fixes R5 P1!)
    extracted: list[tuple[str, str, str]] = []
    parse_error: str | None = None
    try:
        tree = ast.parse(text)
        lines_src = text.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("triton_"):
                dec_parts: list[str] = []
                for dec in node.decorator_list:
                    seg = ast.get_source_segment(text, dec)
                    if seg:
                        dec_parts.append(seg)
                dec_slice = "\n".join(dec_parts)
                # Body spans strictly from `def ...` line through `node.end_lineno`
                def_ln = max(1, int(node.lineno))
                end_ln = int(node.end_lineno or def_ln)
                body = "".join(lines_src[def_ln - 1 : end_ln])
                extracted.append((node.name, dec_slice, body))
    except SyntaxError as exc:
        parse_error = f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for kname, dec_slice, body in extracted:

        blocks = {bm.group(1): int(bm.group(2)) for bm in _META_BLOCK_RE.finditer(body)}
        launch_meta = {wm.group(1): int(wm.group(2)) for wm in _WARPS_STAGES_RE.finditer(dec_slice)}
        n_loads = body.count("tl.load(")
        n_stores = body.count("tl.store(")
        n_atomics = body.count("tl.atomic_")
        has_rloop = "for roffset in" in body or "range(0, rnumel" in body
        is_persistent_red = "_per_fused_" in kname or (not has_rloop and "_red_fused_" in kname)
        has_strided_lane_idx = bool(_STRIDED_LANE_RE.search(body))

        kind = "pointwise"
        if "_per_fused_" in kname:
            kind = "persistent_reduction"
        elif "_red_fused_" in kname:
            kind = "looped_reduction" if has_rloop else "reduction"
        elif "_tem_" in kname or "tl.dot(" in body:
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
                "kind": kind,
                "persistent_reduction": is_persistent_red,
                "source_blocks": blocks,
                "source_num_warps": launch_meta.get("num_warps"),
                "source_num_stages": launch_meta.get("num_stages"),
                "config_evidence": "STATIC_SOURCE_HINT",
                "tl_loads": n_loads,
                "tl_stores": n_stores,
                "tl_atomics": n_atomics,
                "heuristic_strided_lane_index": has_strided_lane_idx,
                "issues": issues,
            }
        )

    return {
        "source": src_label,
        "device": dev.name,
        "n_files_found": len(files_found) if files_found else 1,
        "files_inspected": 1 if (files_found or text.strip()) else 0,
        "n_inspected_triton_kernels": len(kernels),
        "kernels": kernels,
        "parse_error": parse_error,
        "evidence": "UNPARSED" if parse_error is not None else ("STATIC" if kernels else "UNAVAILABLE"),
    }
