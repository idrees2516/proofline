"""General-purpose automated optimization acceleration loop (Proofline v2.1.0).

Provides four composable, physics-grounded primitives for human engineers,
search algorithms, and coding agents:

1. `prune_and_rank_candidates`: Millisecond zero-GPU feasibility pruner and
   Pareto ranker across PyTorch module/graph rewrites and low-level kernel
   schedule candidates (SMEM, register budget, memory budget, non-bottleneck
   no-op elimination, failure-pattern blacklist, Pareto dominance).
2. `diagnose_optimization_gap`: Mechanical attribution of
   `T_measured - T_roofline_floor` (or static eager-to-floor gap) into ranked
   residual buckets with an explicit `unattributed_residual` bucket and a
   principled stopping oracle (`TARGET_EFFICIENCY_REACHED`,
   `DIMINISHING_RETURNS_PATIENCE_EXCEEDED`, `HEADROOM_BELOW_THRESHOLD`,
   `NEEDS_HARDWARE_CALIBRATION`).
3. `OnlineResidualCalibrator` & `calibrate_for_autoloop`: Online affine/median
   residual calibration from verified paired measurements (with automatic
   leave-one-out fallback so calibration is only activated when it strictly
   improves both in-sample and LOO MAPE on the observed calibration samples)
   plus one-command hardware profile calibration via `measure_machine`.
4. `OptimizationSession`: Crash-safe, JSON-persisted stateful optimization
   session chaining `prune -> compile/hardware audit -> isolated paired bench
   -> calibration update -> gap diagnosis -> stopping decision`.
"""

from __future__ import annotations

import array
import collections
import copy
import dataclasses
import dis
import functools
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from .arch_specs import compute_sm_occupancy, get_arch_capability
from .autodiff_bounds import ComputeDAG, dag_from_torch_module
from .bench import (
    _gpu_devices_match,
    _module_structure_fingerprint,
    benchmark_pair,
    build_workload_identity,
    validate_bench_report,
)
from .calibrate import load_profile
from .devices import GPU, _dtype_key, dtype_bytes, parse_device_spec
from .hw_evidence import reconcile_hardware_evidence
from .meter import _parse_dtype, analyze
from .non_gemm_solvers import (
    _exact_causal_active_pairs,
    solve_attention_schedule,
    solve_fused_reduction_schedule,
    solve_moe_grouped_gemm_schedule,
)
from .optimizer import optimize_module
from .ptx_perf import audit_ptx_performance, inspect_inductor_kernels, parse_ptxas_log
from .schedule_solver import solve_gemm_schedule

_SESSION_SCHEMA_VERSION = "2.1.0"
_VALID_SCHEDULE_CANDIDATE_KINDS = frozenset({"gemm", "attention", "reduction", "moe", "triton_config"})
_VALID_STOP_REASONS = frozenset(
    {
        "CONTINUE",
        "TARGET_EFFICIENCY_REACHED",
        "DIMINISHING_RETURNS_PATIENCE_EXCEEDED",
        "HEADROOM_BELOW_THRESHOLD",
        "NEEDS_HARDWARE_CALIBRATION",
    }
)


def _finite_pos(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    return fv


def _finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
    return fv


def _opt_finite_nonneg(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


def _strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {val!r}")
    return val


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(dict(payload)), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_gpu_device(gpu: GPU | str | Path) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if isinstance(gpu, Path):
        loaded, _a0, _costs = load_profile(str(gpu))
        return loaded
    if isinstance(gpu, str):
        s = gpu.strip()
        if not s:
            raise ValueError("gpu specification must be a non-empty string, Path, or GPU instance")
        if s.lower().endswith(".json") and Path(s).is_file():
            loaded, _a0, _costs = load_profile(s)
            return loaded
        dev, n_gpu = parse_device_spec(s)
        if n_gpu != 1:
            raise ValueError(f"autoloop targets a single device (got {n_gpu}x in {gpu!r})")
        return dev
    raise TypeError(f"gpu must be GPU, preset name, or profile JSON path, got {type(gpu).__name__}")


def _extract_primary_est_us(analysis: Mapping[str, Any], *, eval_mode: bool = True) -> float | None:
    keys = ("T_stage_fwd_us",) if eval_mode else ("T_stage_train_us",)
    for k in keys:
        v = _opt_finite_nonneg(analysis.get(k))
        if v is not None and v > 0.0:
            return v
    return None


def _hash_code_object(h: Any, co: types.CodeType, seen_codes: set[int]) -> None:
    cid = id(co)
    if cid in seen_codes:
        return
    seen_codes.add(cid)
    h.update(co.co_code)
    h.update(b"\x00")
    h.update(getattr(co, "co_exceptiontable", b""))
    h.update(b"\x00")
    h.update(
        repr(
            (
                co.co_names,
                co.co_varnames,
                co.co_freevars,
                co.co_cellvars,
                co.co_argcount,
                co.co_posonlyargcount,
                co.co_kwonlyargcount,
                co.co_flags,
            )
        ).encode("utf-8", errors="replace")
    )
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            _hash_code_object(h, c, seen_codes)
        elif isinstance(c, frozenset):
            h.update(f"FS:{sorted((repr(el) for el in c))!r}".encode("utf-8", errors="replace"))
        elif isinstance(c, (int, float, complex, str, bytes, bool, type(None), tuple)):
            h.update(repr(c).encode("utf-8", errors="replace"))
        h.update(b"\x01")


_CODE_DIGEST_SKIP_TOP_MODULES = (
    frozenset(getattr(sys, "stdlib_module_names", frozenset()))
    | frozenset({"builtins", "torch", "numpy", "scipy", "triton", "einops", "pytest", "pluggy", "_pytest"})
)


def _is_framework_module_name(mod_name: str | None) -> bool:
    s = str(mod_name or "").strip()
    if not s:
        return False
    return s.split(".", 1)[0] in _CODE_DIGEST_SKIP_TOP_MODULES


_DYN_GLOB_FUNCS = frozenset({"globals", "eval", "exec", "vars", "__import__"})
_DYN_GLOB_ATTRS = frozenset({"globals", "eval", "exec", "vars", "__globals__", "modules", "__import__", "import_module"})
_DYN_MOD_ATTR_FUNCS = frozenset({"getattr", "vars"})
_GLOBS_META_SKIP_KEYS = frozenset(
    {
        "__builtins__",
        "__loader__",
        "__spec__",
        "__cached__",
        "__file__",
        "__package__",
        "__doc__",
        "__annotations__",
        "__name__",
    }
)


def _collect_code_global_and_attr_names(co: types.CodeType) -> tuple[set[str], set[str]]:
    global_names: set[str] = set()
    attr_names: set[str] = set()
    stack: list[types.CodeType] = [co]
    seen_co: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_co:
            continue
        seen_co.add(cid)
        for ins in dis.get_instructions(cur):
            arg = ins.argval
            if not isinstance(arg, str):
                continue
            if ins.opname in ("LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL", "LOAD_NAME", "STORE_NAME", "DELETE_NAME"):
                global_names.add(arg)
            elif ins.opname in ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR", "IMPORT_FROM"):
                attr_names.add(arg)
        for c in cur.co_consts:
            if isinstance(c, types.CodeType):
                stack.append(c)
    return global_names, attr_names


def _collect_code_import_names(co: types.CodeType) -> set[str]:
    imp_names: set[str] = set()
    stack: list[types.CodeType] = [co]
    seen_co: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_co:
            continue
        seen_co.add(cid)
        for ins in dis.get_instructions(cur):
            if ins.opname == "IMPORT_NAME" and isinstance(ins.argval, str) and ins.argval:
                imp_names.add(ins.argval)
        for c in cur.co_consts:
            if isinstance(c, types.CodeType):
                stack.append(c)
    return imp_names


def _collect_code_str_consts(co: types.CodeType) -> set[str]:
    out_s: set[str] = set()
    stack: list[types.CodeType] = [co]
    seen_co: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_co:
            continue
        seen_co.add(cid)
        for c in cur.co_consts:
            if isinstance(c, str) and c:
                out_s.add(c)
            elif isinstance(c, types.CodeType):
                stack.append(c)
    return out_s


_CLASS_META_SKIP_KEYS = frozenset(
    {
        "__module__",
        "__doc__",
        "__firstlineno__",
        "__qualname__",
        "__annotations__",
        "__dict__",
        "__weakref__",
        "__slots__",
        "__slotnames__",
        "__static_attributes__",
        "__orig_bases__",
        "__parameters__",
        "__type_params__",
    }
)


def _hash_graph_iterative(
    h: Any,
    root_kind: str,
    root_val: Any,
    seen_codes: set[int],
    *,
    cls_ref_ids: dict[int, int] | None = None,
    fn_ref_ids: dict[int, int] | None = None,
    val_ref_ids: dict[int, int] | None = None,
    mod_queue: list[tuple[str, nn.Module]] | None = None,
    mod_idx_map: dict[int, int] | None = None,
    keepalive_refs: list[Any] | None = None,
) -> None:
    """Iterative cycle-safe, depth-unbounded structural/bytecode hasher for baseline authentication."""
    c_refs = cls_ref_ids if cls_ref_ids is not None else {}
    f_refs = fn_ref_ids if fn_ref_ids is not None else {}
    v_refs = val_ref_ids if val_ref_ids is not None else {}
    ka = keepalive_refs if keepalive_refs is not None else []
    stack: list[tuple[str, Any]] = [(root_kind, root_val)]
    while stack:
        kind, obj = stack.pop()
        if kind == "BYTES":
            h.update(obj)
            continue
        if kind == "CLS":
            cls_obj = obj
            mod_n = str(getattr(cls_obj, "__module__", "") or "")
            h.update(f"T:{mod_n}.{cls_obj.__qualname__}:".encode("utf-8", errors="replace"))
            if _is_framework_module_name(mod_n) or cls_obj is object or cls_obj is nn.Module:
                h.update(b"\x02")
                continue
            cid = id(cls_obj)
            if cid in c_refs:
                h.update(f"CLSREF:{c_refs[cid]}\x02".encode("utf-8"))
                continue
            c_refs[cid] = len(c_refs)
            ka.append(cls_obj)
            ops: list[tuple[str, Any]] = []
            try:
                mro_tuple = type.__getattribute__(cls_obj, "__mro__")
            except Exception:
                mro_tuple = ()
            for base in mro_tuple:
                if base is object or base is nn.Module:
                    continue
                b_mod = str(getattr(base, "__module__", "") or "")
                if _is_framework_module_name(b_mod):
                    continue
                try:
                    b_dict = object.__getattribute__(base, "__dict__")
                except Exception:
                    continue
                if not isinstance(b_dict, Mapping):
                    continue
                ops.append(("BYTES", f"CB:{base.__qualname__}:".encode("utf-8", errors="replace")))
                for k in sorted(b_dict.keys()):
                    if k in _CLASS_META_SKIP_KEYS:
                        continue
                    v = b_dict[k]
                    if isinstance(v, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                        continue
                    desc_k = "CM" if isinstance(v, classmethod) else ("SM" if isinstance(v, staticmethod) else "FN")
                    raw = v.__func__ if isinstance(v, (classmethod, staticmethod)) else v
                    if isinstance(raw, types.FunctionType):
                        ops.append(("BYTES", f"CF:{desc_k}:{k}:".encode("utf-8", errors="replace")))
                        ops.append(("FN", raw))
                    else:
                        ops.append(("BYTES", f"CA:{desc_k}:{k}:".encode("utf-8", errors="replace")))
                        ops.append(("VAL", v))
            ops.append(("BYTES", b"\x02"))
            for op in reversed(ops):
                stack.append(op)
            continue
        if kind == "FN":
            fn = obj
            fn_mod = str(getattr(fn, "__module__", "") or "")
            if _is_framework_module_name(fn_mod):
                h.update(f"EXTFN:{fn_mod}.{fn.__qualname__}\x02".encode("utf-8", errors="replace"))
                continue
            fid = id(fn)
            if fid in f_refs:
                h.update(f"FNREF:{f_refs[fid]}\x02".encode("utf-8"))
                continue
            f_refs[fid] = len(f_refs)
            ka.append(fn)
            h.update(f"FN:{fn.__qualname__}:".encode("utf-8", errors="replace"))
            _hash_code_object(h, fn.__code__, seen_codes)
            ops = []
            if fn.__closure__:
                for cname, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                    ops.append(("BYTES", f"CL:{cname}:".encode("utf-8", errors="replace")))
                    try:
                        cv = cell.cell_contents
                    except ValueError:
                        ops.append(("BYTES", b"UNBOUND\x02"))
                    else:
                        ops.append(("VAL", cv))
            if fn.__defaults__ is not None:
                ops.append(("BYTES", b"DEF:"))
                ops.append(("VAL", fn.__defaults__))
            if fn.__kwdefaults__ is not None:
                ops.append(("BYTES", b"KWDEF:"))
                ops.append(("VAL", fn.__kwdefaults__))
            fn_d = getattr(fn, "__dict__", None)
            if isinstance(fn_d, dict) and fn_d:
                for fk in sorted(fn_d.keys()):
                    ops.append(("BYTES", f"FD:{fk}:".encode("utf-8", errors="replace")))
                    ops.append(("VAL", fn_d[fk]))
            fn_ann = getattr(fn, "__annotations__", None)
            if isinstance(fn_ann, dict) and fn_ann:
                for ak in sorted(fn_ann.keys(), key=lambda x: str(x)):
                    ops.append(("BYTES", f"FA:{ak!r}:".encode("utf-8", errors="replace")))
                    ops.append(("VAL", fn_ann[ak]))
            globs = getattr(fn, "__globals__", None)
            if isinstance(globs, dict):
                g_names_set, attr_names_set = _collect_code_global_and_attr_names(fn.__code__)
                imp_names_set = _collect_code_import_names(fn.__code__)
                has_dyn_glob = bool((g_names_set & _DYN_GLOB_FUNCS) or (attr_names_set & _DYN_GLOB_ATTRS))
                has_dyn_mod_attr = bool((g_names_set & _DYN_MOD_ATTR_FUNCS) or ("__dict__" in attr_names_set))
                target_gnames = (
                    sorted(k for k in globs.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS)
                    if has_dyn_glob
                    else sorted(g_names_set)
                )
                extra_sys_mods: list[tuple[str, types.ModuleType]] = []
                if (
                    "modules" in attr_names_set
                    or "__import__" in g_names_set
                    or "import_module" in g_names_set
                    or "import_module" in attr_names_set
                ):
                    for sc in sorted(_collect_code_str_consts(fn.__code__)):
                        for sc_cand in (sc, sc.split(".", 1)[0]) if "." in sc else (sc,):
                            sm = sys.modules.get(sc_cand)
                            if isinstance(sm, types.ModuleType) and not _is_framework_module_name(sc_cand):
                                extra_sys_mods.append((f"sys.modules[{sc_cand!r}]", sm))
                fn_pkg = str(globs.get("__package__") or "").strip()
                seen_imp_mods: set[int] = set()
                for imp_n in sorted(imp_names_set):
                    cand_mod_names = [imp_n]
                    if "." in imp_n:
                        cand_mod_names.append(imp_n.split(".", 1)[0])
                    if fn_pkg:
                        cand_mod_names.append(f"{fn_pkg}.{imp_n}")
                    for cmn in cand_mod_names:
                        sm_imp = sys.modules.get(cmn)
                        if isinstance(sm_imp, types.ModuleType) and not _is_framework_module_name(cmn) and id(sm_imp) not in seen_imp_mods:
                            seen_imp_mods.add(id(sm_imp))
                            extra_sys_mods.append((f"import[{cmn}]", sm_imp))
                for gname in target_gnames:
                    if gname not in globs:
                        continue
                    gv = globs[gname]
                    if has_dyn_glob and (
                        isinstance(gv, OptimizationSession)
                        or (isinstance(gv, types.ModuleType) and _is_framework_module_name(str(getattr(gv, "__name__", "") or "")))
                        or (isinstance(gv, (types.FunctionType, type)) and _is_framework_module_name(str(getattr(gv, "__module__", "") or "")))
                    ):
                        continue
                    if isinstance(gv, types.ModuleType):
                        mod_work: list[tuple[str, types.ModuleType]] = [(gname, gv)]
                        seen_mod_chain: set[int] = set()
                        while mod_work:
                            m_path, cur_m = mod_work.pop(0)
                            g_mname = str(getattr(cur_m, "__name__", "") or "")
                            ops.append(("BYTES", f"GM:{m_path}:{g_mname}\x02".encode("utf-8", errors="replace")))
                            mid_c = id(cur_m)
                            if mid_c in seen_mod_chain or _is_framework_module_name(g_mname):
                                continue
                            seen_mod_chain.add(mid_c)
                            ka.append(cur_m)
                            md = getattr(cur_m, "__dict__", None)
                            if isinstance(md, dict):
                                iter_anames = (
                                    sorted(k for k in md.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS)
                                    if (has_dyn_glob or has_dyn_mod_attr)
                                    else sorted(attr_names_set)
                                )
                                for aname in iter_anames:
                                    if aname in md and aname not in _CLASS_META_SKIP_KEYS:
                                        av_m = md[aname]
                                        if isinstance(av_m, OptimizationSession):
                                            continue
                                        if isinstance(av_m, types.ModuleType):
                                            mod_work.append((f"{m_path}.{aname}", av_m))
                                        else:
                                            ops.append(("BYTES", f"GMA:{m_path}.{aname}:".encode("utf-8", errors="replace")))
                                            ops.append(("VAL", av_m))
                    else:
                        ops.append(("BYTES", f"G:{gname}:".encode("utf-8", errors="replace")))
                        ops.append(("VAL", gv))
                for sm_path, sm_obj in extra_sys_mods:
                    sm_work: list[tuple[str, types.ModuleType]] = [(sm_path, sm_obj)]
                    seen_sm_c: set[int] = set()
                    while sm_work:
                        cur_smp, cur_smo = sm_work.pop(0)
                        cur_smn = str(getattr(cur_smo, "__name__", "") or "")
                        if id(cur_smo) in seen_sm_c or _is_framework_module_name(cur_smn):
                            continue
                        seen_sm_c.add(id(cur_smo))
                        sm_dict = getattr(cur_smo, "__dict__", None)
                        if isinstance(sm_dict, dict):
                            ka.append(cur_smo)
                            for sm_k in sorted(k for k in sm_dict.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS):
                                sm_v = sm_dict[sm_k]
                                if isinstance(sm_v, OptimizationSession):
                                    continue
                                if isinstance(sm_v, types.ModuleType):
                                    if not _is_framework_module_name(str(getattr(sm_v, "__name__", "") or "")):
                                        sm_work.append((f"{cur_smp}.{sm_k}", sm_v))
                                    continue
                                ops.append(("BYTES", f"GSM:{cur_smp}.{sm_k}:".encode("utf-8", errors="replace")))
                                ops.append(("VAL", sm_v))
            ops.append(("BYTES", b"\x02"))
            for op in reversed(ops):
                stack.append(op)
            continue
        # kind == "VAL"
        val = obj
        if type(val) in (int, float, complex, str, bytes, bool, type(None)):
            h.update(f"S:{type(val).__name__}:{val!r}\x02".encode("utf-8", errors="replace"))
            continue
        if isinstance(val, type):
            stack.append(("CLS", val))
            continue
        if isinstance(val, types.ModuleType):
            mname_v = str(getattr(val, "__name__", "") or "")
            if _is_framework_module_name(mname_v):
                h.update(f"MOD:{mname_v}\x02".encode("utf-8", errors="replace"))
                continue
            vid_m = id(val)
            if vid_m in v_refs:
                h.update(f"REF:{v_refs[vid_m]}\x02".encode("utf-8"))
                continue
            v_refs[vid_m] = len(v_refs)
            ka.append(val)
            h.update(f"UMOD:{mname_v}:".encode("utf-8", errors="replace"))
            try:
                md_v = object.__getattribute__(val, "__dict__")
            except Exception:
                md_v = None
            if isinstance(md_v, Mapping):
                m_ops: list[tuple[str, Any]] = []
                for mk_v in sorted(
                    k
                    for k in md_v.keys()
                    if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS
                ):
                    mv_v = md_v[mk_v]
                    if isinstance(mv_v, OptimizationSession):
                        continue
                    m_ops.append(("BYTES", f"MA:{mk_v}:".encode("utf-8", errors="replace")))
                    m_ops.append(("VAL", mv_v))
                m_ops.append(("BYTES", b"\x02"))
                for op in reversed(m_ops):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        if isinstance(val, types.FunctionType):
            stack.append(("FN", val))
            continue
        if isinstance(val, nn.Module):
            mid_v = id(val)
            if mod_idx_map is not None and mod_queue is not None:
                if mid_v not in mod_idx_map:
                    mod_idx_map[mid_v] = len(mod_queue)
                    mod_queue.append((f"<unreg_{len(mod_queue)}>", val))
                h.update(f"MODREF:{type(val).__qualname__}:{mod_idx_map[mid_v]}\x02".encode("utf-8", errors="replace"))
            else:
                h.update(f"MODREF:{type(val).__qualname__}\x02".encode("utf-8", errors="replace"))
            continue
        vid = id(val)
        if vid in v_refs:
            h.update(f"REF:{v_refs[vid]}\x02".encode("utf-8"))
            continue
        v_refs[vid] = len(v_refs)
        ka.append(val)
        if isinstance(val, types.MethodType):
            h.update(b"METH:")
            stack.append(("VAL", val.__self__))
            stack.append(("FN", val.__func__))
            continue
        if isinstance(val, functools.partial):
            h.update(b"PARTIAL:")
            stack.append(("VAL", val.keywords))
            stack.append(("VAL", val.args))
            stack.append(("VAL", val.func))
            continue
        if isinstance(val, property):
            h.update(b"PROP:")
            stack.append(("VAL", val.fdel))
            stack.append(("VAL", val.fset))
            stack.append(("VAL", val.fget))
            continue
        if isinstance(val, functools.cached_property):
            h.update(b"CPROP:")
            stack.append(("VAL", val.func))
            continue
        def _append_subclass_ops(ops_list: list[tuple[str, Any]], obj_s: Any) -> None:
            cls_s = type(obj_s)
            if not _is_framework_module_name(str(getattr(cls_s, "__module__", "") or "")):
                ops_list.append(("BYTES", b"SC:"))
                ops_list.append(("CLS", cls_s))
            try:
                sub_d = object.__getattribute__(obj_s, "__dict__")
            except AttributeError:
                sub_d = None
            if isinstance(sub_d, dict) and sub_d:
                for dok in sorted(sub_d.keys()):
                    ops_list.append(("BYTES", f"SD:{dok}:".encode("utf-8", errors="replace")))
                    ops_list.append(("VAL", sub_d[dok]))
            try:
                mro_s = type.__getattribute__(cls_s, "__mro__")
            except Exception:
                mro_s = ()
            for mro_c in mro_s:
                if _is_framework_module_name(str(getattr(mro_c, "__module__", "") or "")):
                    continue
                try:
                    mro_cd = object.__getattribute__(mro_c, "__dict__")
                except Exception:
                    continue
                slots_s = mro_cd.get("__slots__", ())
                if isinstance(slots_s, str):
                    slots_s = (slots_s,)
                for sname in slots_s:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_cd.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            sv = desc.__get__(obj_s, cls_s)
                        except AttributeError:
                            continue
                        ops_list.append(("BYTES", f"SS:{sname}:".encode("utf-8", errors="replace")))
                        ops_list.append(("VAL", sv))

        if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodWrapperType)):
            b_self_c = getattr(val, "__self__", None)
            b_name_c = str(getattr(val, "__name__", "") or "")
            h.update(f"BM:{type(val).__name__}:{b_name_c}:".encode("utf-8", errors="replace"))
            if b_self_c is None:
                h.update(b"NONE\x02")
            elif isinstance(b_self_c, types.ModuleType):
                h.update(f"MOD:{b_self_c.__name__}\x02".encode("utf-8", errors="replace"))
                if not _is_framework_module_name(str(b_self_c.__name__ or "")):
                    stack.append(("VAL", b_self_c))
            else:
                h.update(b"SELF:")
                stack.append(("BYTES", b"\x02"))
                stack.append(("VAL", b_self_c))
            continue
        if torch.is_tensor(val):
            cls_t = type(val)
            h.update(
                f"TEN:{cls_t.__module__}.{cls_t.__qualname__}:{tuple(val.shape)}:{val.dtype}:rg={int(bool(val.requires_grad))}".encode(
                    "utf-8", errors="replace"
                )
            )
            if cls_t not in (torch.Tensor, nn.Parameter):
                ops_t: list[tuple[str, Any]] = []
                _append_subclass_ops(ops_t, val)
                ops_t.append(("BYTES", b"\x02"))
                for op in reversed(ops_t):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        if isinstance(val, bytearray):
            h.update(f"BA:{type(val).__module__}.{type(val).__qualname__}:{len(val)}:".encode("utf-8", errors="replace"))
            h.update(bytes(val))
            if type(val) is not bytearray:
                ops_ba: list[tuple[str, Any]] = []
                _append_subclass_ops(ops_ba, val)
                ops_ba.append(("BYTES", b"\x02"))
                for op in reversed(ops_ba):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        if isinstance(val, memoryview):
            h.update(f"MV:{val.format}:{val.shape}:{val.strides}:".encode("utf-8", errors="replace"))
            try:
                h.update(val.tobytes())
            except Exception:
                h.update(b"<released>")
            h.update(b"\x02")
            continue
        if isinstance(val, array.array):
            h.update(f"ARR:{type(val).__module__}.{type(val).__qualname__}:{val.typecode}:{len(val)}:".encode("utf-8", errors="replace"))
            h.update(val.tobytes())
            if type(val) is not array.array:
                ops_ar: list[tuple[str, Any]] = []
                _append_subclass_ops(ops_ar, val)
                ops_ar.append(("BYTES", b"\x02"))
                for op in reversed(ops_ar):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        np_mod_c = sys.modules.get("numpy")
        if np_mod_c is not None and isinstance(val, np_mod_c.ndarray):
            h.update(
                f"NPA:{type(val).__module__}.{type(val).__qualname__}:{val.shape}:{val.dtype}:{val.strides}:".encode(
                    "utf-8", errors="replace"
                )
            )
            ops_np: list[tuple[str, Any]] = []
            if type(val) is not np_mod_c.ndarray:
                _append_subclass_ops(ops_np, val)
            if val.dtype.hasobject:
                for el_np in list(val.flat):
                    ops_np.append(("VAL", el_np))
            else:
                h.update(np_mod_c.ascontiguousarray(val).tobytes())
            ops_np.append(("BYTES", b"\x02"))
            for op in reversed(ops_np):
                stack.append(op)
            continue
        if isinstance(val, (tuple, list, collections.deque)):
            cls_sq = type(val)
            ml_tag = f":ml={val.maxlen}" if isinstance(val, collections.deque) else ""
            raw_seq_elems = (
                list(tuple.__iter__(val))
                if isinstance(val, tuple)
                else (list(list.__iter__(val)) if isinstance(val, list) else list(collections.deque.__iter__(val)))
            )
            h.update(f"SEQ:{cls_sq.__module__}.{cls_sq.__qualname__}:{len(raw_seq_elems)}{ml_tag}:".encode("utf-8", errors="replace"))
            ops_sq: list[tuple[str, Any]] = []
            if cls_sq not in (tuple, list, collections.deque):
                _append_subclass_ops(ops_sq, val)
            for el_sq in raw_seq_elems:
                ops_sq.append(("VAL", el_sq))
            ops_sq.append(("BYTES", b"\x02"))
            for op in reversed(ops_sq):
                stack.append(op)
            continue
        if isinstance(val, dict):
            cls_d = type(val)
            h.update(f"MAP:{cls_d.__module__}.{cls_d.__qualname__}:{len(val)}:".encode("utf-8", errors="replace"))
            ops_d: list[tuple[str, Any]] = []
            if cls_d is not dict:
                _append_subclass_ops(ops_d, val)
            if isinstance(val, collections.defaultdict):
                ops_d.append(("BYTES", b"DDF:"))
                ops_d.append(("VAL", val.default_factory))
            # Preserve exact dict insertion order (Python 3.7+ dicts & OrderedDicts are order-sensitive)
            for dk, dv in list(dict.items(val)):
                ops_d.append(("VAL", dk))
                ops_d.append(("VAL", dv))
            ops_d.append(("BYTES", b"\x02"))
            for op in reversed(ops_d):
                stack.append(op)
            continue
        if isinstance(val, (set, frozenset)):
            cls_st = type(val)
            raw_set_elems = list(set.__iter__(val)) if isinstance(val, set) else list(frozenset.__iter__(val))
            h.update(f"SET:{cls_st.__module__}.{cls_st.__qualname__}:{len(raw_set_elems)}:".encode("utf-8", errors="replace"))
            ops_st: list[tuple[str, Any]] = []
            if cls_st not in (set, frozenset):
                _append_subclass_ops(ops_st, val)
            for el in sorted(raw_set_elems, key=lambda x: repr(x)):
                ops_st.append(("VAL", el))
            ops_st.append(("BYTES", b"\x02"))
            for op in reversed(ops_st):
                stack.append(op)
            continue
        cls_v = type(val)
        h.update(f"OBJ:{cls_v.__module__}.{cls_v.__qualname__}:".encode("utf-8", errors="replace"))
        ops = []
        if isinstance(val, (int, float, complex, str, bytes, bool)):
            ops.append(("BYTES", f"PV:{val!r}\x02".encode("utf-8", errors="replace")))
        if cls_v is not object and not _is_framework_module_name(str(getattr(cls_v, "__module__", "") or "")):
            ops.append(("BYTES", b"OC:"))
            ops.append(("CLS", cls_v))
        has_struct = False
        try:
            obj_d = object.__getattribute__(val, "__dict__")
        except AttributeError:
            obj_d = None
        if isinstance(obj_d, dict) and obj_d:
            has_struct = True
            for ok in sorted(obj_d.keys()):
                ops.append(("BYTES", f"OD:{ok}:".encode("utf-8", errors="replace")))
                ops.append(("VAL", obj_d[ok]))
        try:
            mro_v = type.__getattribute__(cls_v, "__mro__")
        except Exception:
            mro_v = ()
        for mro_c in mro_v:
            try:
                mro_cd = object.__getattribute__(mro_c, "__dict__")
            except Exception:
                continue
            slots = mro_cd.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__"):
                    continue
                desc = mro_cd.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(val, cls_v)
                    except AttributeError:
                        continue
                    has_struct = True
                    ops.append(("BYTES", f"OS:{sname}:".encode("utf-8", errors="replace")))
                    ops.append(("VAL", sv))
        if not has_struct and cls_v.__repr__ is not object.__repr__:
            clean_r = re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(val)[:256])
            ops.append(("BYTES", f"OR:{clean_r}\x02".encode("utf-8", errors="replace")))
        ops.append(("BYTES", b"\x02"))
        for op in reversed(ops):
            stack.append(op)


def _hash_user_class_recursive(
    h: Any,
    cls_obj: type,
    seen_vals: set[int],
    seen_codes: set[int],
    depth: int = 0,
) -> None:
    _hash_graph_iterative(h, "CLS", cls_obj, seen_codes)


def _hash_function_recursive(
    h: Any,
    fn: types.FunctionType,
    seen_vals: set[int],
    seen_codes: set[int],
    depth: int = 0,
) -> None:
    _hash_graph_iterative(h, "FN", fn, seen_codes)


def _hash_value_recursive(h: Any, val: Any, seen_vals: set[int], seen_codes: set[int], depth: int = 0) -> None:
    _hash_graph_iterative(h, "VAL", val, seen_codes)


_NN_INTERNAL_DICT_KEYS = frozenset(
    {
        "training",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_modules",
    }
)


_NN_HOOK_DICT_KEYS = (
    "_forward_pre_hooks",
    "_forward_hooks",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks_always_called",
)


def _compute_module_code_digest(model: nn.Module) -> str:
    """Meta-safe structural + bytecode + closure + hooks + instance-config digest for authenticating a session baseline."""
    h = hashlib.sha256()
    seen_codes: set[int] = set()
    cls_ref_ids: dict[int, int] = {}
    fn_ref_ids: dict[int, int] = {}
    val_ref_ids: dict[int, int] = {}
    keepalive_refs: list[Any] = []
    mod_queue: list[tuple[str, nn.Module]] = [("", model)]
    mod_idx_map: dict[int, int] = {id(model): 0}
    param_alias_ids: dict[int, int] = {}
    buf_alias_ids: dict[int, int] = {}

    mq_idx = 0
    while mq_idx < len(mod_queue):
        name, mod = mod_queue[mq_idx]
        mq_idx += 1
        cls = type(mod)
        h.update(f"M:{name}:{cls.__qualname__}\n".encode("utf-8"))
        try:
            raw_mod_dict = object.__getattribute__(mod, "__dict__")
        except AttributeError:
            raw_mod_dict = None
        # Parameter, buffer, and submodule dictionaries authenticated WITHOUT deduplication so alias deletion/rewiring is always detected.
        raw_params = raw_mod_dict.get("_parameters") if isinstance(raw_mod_dict, dict) else None
        param_items = list(raw_params.items()) if isinstance(raw_params, dict) else list(mod.named_parameters(recurse=False, remove_duplicate=False))
        for pname, param in param_items:
            if param is None:
                h.update(f"P:{pname}:None\n".encode("utf-8"))
            else:
                pid = id(param)
                if pid not in param_alias_ids:
                    param_alias_ids[pid] = len(param_alias_ids)
                h.update(
                    f"P:{pname}:aid={param_alias_ids[pid]}:{tuple(param.shape)}:{param.dtype}:rg={int(bool(param.requires_grad))}\n".encode("utf-8")
                )
        raw_bufs = raw_mod_dict.get("_buffers") if isinstance(raw_mod_dict, dict) else None
        buf_items = list(raw_bufs.items()) if isinstance(raw_bufs, dict) else list(mod.named_buffers(recurse=False, remove_duplicate=False))
        for bname, buf in buf_items:
            if buf is None:
                h.update(f"B:{bname}:None\n".encode("utf-8"))
            else:
                bid = id(buf)
                if bid not in buf_alias_ids:
                    buf_alias_ids[bid] = len(buf_alias_ids)
                h.update(
                    f"B:{bname}:aid={buf_alias_ids[bid]}:{tuple(buf.shape)}:{buf.dtype}:rg={int(bool(buf.requires_grad))}\n".encode("utf-8")
                )
        raw_subs = raw_mod_dict.get("_modules") if isinstance(raw_mod_dict, dict) else None
        if isinstance(raw_subs, dict):
            for sub_k, sub_m in raw_subs.items():
                if sub_m is None:
                    h.update(f"SUB:{sub_k}:None\n".encode("utf-8", errors="replace"))
                elif isinstance(sub_m, nn.Module):
                    smid = id(sub_m)
                    if smid not in mod_idx_map:
                        mod_idx_map[smid] = len(mod_queue)
                        sub_path = f"{name}.{sub_k}" if name else str(sub_k)
                        mod_queue.append((sub_path, sub_m))
                    h.update(f"SUB:{sub_k}:M{mod_idx_map[smid]}\n".encode("utf-8", errors="replace"))
                else:
                    h.update(f"SUBV:{sub_k}:".encode("utf-8", errors="replace"))
                    _hash_graph_iterative(
                        h,
                        "VAL",
                        sub_m,
                        seen_codes,
                        cls_ref_ids=cls_ref_ids,
                        fn_ref_ids=fn_ref_ids,
                        val_ref_ids=val_ref_ids,
                        mod_queue=mod_queue,
                        mod_idx_map=mod_idx_map,
                        keepalive_refs=keepalive_refs,
                    )
        mod_dict = getattr(mod, "__dict__", None)
        if isinstance(mod_dict, dict):
            # Authenticate runtime forward/backward hooks (order + callable digests, ignoring ephemeral handle IDs)
            for hk_name in _NN_HOOK_DICT_KEYS:
                hk_reg = mod_dict.get(hk_name)
                if isinstance(hk_reg, dict) and hk_reg:
                    h.update(f"HK:{hk_name}:{len(hk_reg)}:".encode("utf-8"))
                    for hk_v in hk_reg.values():
                        _hash_graph_iterative(
                            h,
                            "VAL",
                            hk_v,
                            seen_codes,
                            cls_ref_ids=cls_ref_ids,
                            fn_ref_ids=fn_ref_ids,
                            val_ref_ids=val_ref_ids,
                            mod_queue=mod_queue,
                            mod_idx_map=mod_idx_map,
                            keepalive_refs=keepalive_refs,
                        )
            for ak in sorted(mod_dict.keys()):
                if ak in _NN_INTERNAL_DICT_KEYS:
                    continue
                av = mod_dict[ak]
                h.update(f"IA:{ak}:".encode("utf-8", errors="replace"))
                _hash_graph_iterative(
                    h,
                    "VAL",
                    av,
                    seen_codes,
                    cls_ref_ids=cls_ref_ids,
                    fn_ref_ids=fn_ref_ids,
                    val_ref_ids=val_ref_ids,
                    mod_queue=mod_queue,
                    mod_idx_map=mod_idx_map,
                    keepalive_refs=keepalive_refs,
                )
        for base_s in cls.__mro__:
            if base_s is object or base_s is nn.Module:
                continue
            if str(getattr(base_s, "__module__", "") or "").startswith("torch.nn."):
                continue
            slots_m = base_s.__dict__.get("__slots__", ())
            if isinstance(slots_m, str):
                slots_m = (slots_m,)
            for sname_m in sorted(slots_m):
                if sname_m in ("__dict__", "__weakref__"):
                    continue
                desc_m = base_s.__dict__.get(sname_m)
                if isinstance(desc_m, types.MemberDescriptorType):
                    try:
                        sv_m = desc_m.__get__(mod, cls)
                    except AttributeError:
                        h.update(f"IS:{base_s.__qualname__}.{sname_m}:UNSET\x02".encode("utf-8", errors="replace"))
                        continue
                    h.update(f"IS:{base_s.__qualname__}.{sname_m}:".encode("utf-8", errors="replace"))
                    _hash_graph_iterative(
                        h,
                        "VAL",
                        sv_m,
                        seen_codes,
                        cls_ref_ids=cls_ref_ids,
                        fn_ref_ids=fn_ref_ids,
                        val_ref_ids=val_ref_ids,
                        mod_queue=mod_queue,
                        mod_idx_map=mod_idx_map,
                        keepalive_refs=keepalive_refs,
                    )
        for base in cls.__mro__:
            if base is object or base is nn.Module:
                continue
            mod_name = str(getattr(base, "__module__", "") or "")
            if mod_name.startswith("torch.nn."):
                continue
            h.update(f"C:{base.__qualname__}\n".encode("utf-8"))
            for k in sorted(base.__dict__.keys()):
                if k in _CLASS_META_SKIP_KEYS:
                    continue
                v = base.__dict__[k]
                if isinstance(v, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                    continue
                desc_k2 = "CM" if isinstance(v, classmethod) else ("SM" if isinstance(v, staticmethod) else "FN")
                raw = v.__func__ if isinstance(v, (classmethod, staticmethod)) else v
                if isinstance(raw, types.FunctionType):
                    h.update(f"F:{desc_k2}:{k}:".encode("utf-8"))
                    _hash_graph_iterative(
                        h,
                        "FN",
                        raw,
                        seen_codes,
                        cls_ref_ids=cls_ref_ids,
                        fn_ref_ids=fn_ref_ids,
                        val_ref_ids=val_ref_ids,
                        mod_queue=mod_queue,
                        mod_idx_map=mod_idx_map,
                        keepalive_refs=keepalive_refs,
                    )
                else:
                    h.update(f"A:{k}:".encode("utf-8", errors="replace"))
                    _hash_graph_iterative(
                        h,
                        "VAL",
                        v,
                        seen_codes,
                        cls_ref_ids=cls_ref_ids,
                        fn_ref_ids=fn_ref_ids,
                        val_ref_ids=val_ref_ids,
                        mod_queue=mod_queue,
                        mod_idx_map=mod_idx_map,
                        keepalive_refs=keepalive_refs,
                    )
    return h.hexdigest()[:24]


def _hash_dense_tensor_bytes(h: Any, dt: torch.Tensor) -> None:
    dt_c = dt.detach().cpu().contiguous()
    if dt_c.numel() > 0:
        h.update(hashlib.sha256(dt_c.reshape(-1).view(torch.uint8).numpy().tobytes()).digest())


def _hash_materialized_tensor_bytes(
    h: Any,
    t: torch.Tensor,
    label: str,
    storage_ids: dict[tuple[int, int, str], int] | None = None,
) -> bool:
    """Hash exact tensor contents, layout, strides, offset, device, and storage aliasing; returns False iff on meta device."""
    if t.device.type == "meta":
        return False
    layout = t.layout
    dev_s = str(t.device)
    h.update(f"{tuple(t.shape)}:{t.dtype}:{layout}:{dev_s}:rg={int(bool(t.requires_grad))}:".encode("utf-8"))
    try:
        if layout == torch.strided:
            h.update(f"st={tuple(t.stride())}:off={int(t.storage_offset())}:c={int(t.is_contiguous())}:".encode("utf-8"))
            if storage_ids is not None:
                try:
                    us = t.untyped_storage()
                    if us.nbytes() > 0:
                        skey = (int(us.data_ptr()), int(us.nbytes()), dev_s)
                        sord = storage_ids.setdefault(skey, len(storage_ids))
                        h.update(f"S{sord}:".encode("utf-8"))
                except Exception:
                    pass
        raw_t = t.detach().cpu()
        if layout == torch.sparse_coo or raw_t.is_sparse:
            co = raw_t.coalesce()
            h.update(b"SP_COO:")
            _hash_dense_tensor_bytes(h, co.indices())
            _hash_dense_tensor_bytes(h, co.values())
        elif layout in (
            getattr(torch, "sparse_csr", None),
            getattr(torch, "sparse_bsr", None),
        ):
            h.update(b"SP_CSR:")
            _hash_dense_tensor_bytes(h, raw_t.crow_indices())
            _hash_dense_tensor_bytes(h, raw_t.col_indices())
            _hash_dense_tensor_bytes(h, raw_t.values())
        elif layout in (
            getattr(torch, "sparse_csc", None),
            getattr(torch, "sparse_bsc", None),
        ):
            h.update(b"SP_CSC:")
            _hash_dense_tensor_bytes(h, raw_t.ccol_indices())
            _hash_dense_tensor_bytes(h, raw_t.row_indices())
            _hash_dense_tensor_bytes(h, raw_t.values())
        elif raw_t.is_quantized:
            h.update(b"QT:")
            _hash_dense_tensor_bytes(h, raw_t.int_repr())
            try:
                h.update(f"qs={raw_t.q_scale()!r}:qz={raw_t.q_zero_point()!r}".encode("utf-8"))
            except Exception:
                h.update(
                    f"qpc={raw_t.q_per_channel_scales().tolist()!r}:{raw_t.q_per_channel_zero_points().tolist()!r}:ax={int(raw_t.q_per_channel_axis())}".encode("utf-8")
                )
        else:
            _hash_dense_tensor_bytes(h, raw_t)
    except Exception as exc:
        raise ValueError(f"Cannot authenticate materialized tensor {label!r}: {type(exc).__name__}: {exc}") from exc
    return True


def _compute_module_buffer_digest(model: nn.Module) -> str | None:
    """Exact value+layout+aliasing digest of ALL materialized registered buffers and reachable unregistered tensors/Parameters/function-global tensors.

    Returns None ONLY when at least one buffer or reachable tensor/Parameter is on the `meta` device.
    Raises ValueError if a materialized tensor cannot be serialized for authentication.
    """
    h = hashlib.sha256()
    any_buf = False
    seen_containers: set[int] = set()
    seen_fns: set[int] = set()
    storage_ids: dict[tuple[int, int, str], int] = {}
    mod_idx_map_b: dict[int, int] = {id(model): 0}
    mod_queue: list[tuple[str, nn.Module]] = [("", model)]

    def _walk_unreg_tensors(root_prefix: str, root_val: Any) -> bool:
        nonlocal any_buf
        stack: list[tuple[str, Any]] = [(root_prefix, root_val)]
        while stack:
            prefix, val = stack.pop()
            if val is None or isinstance(val, (bool, int, float, complex, str, bytes)):
                continue
            def _push_sub_meta_b(pfx_s: str, obj_s: Any) -> None:
                cls_sb = type(obj_s)
                if not _is_framework_module_name(str(getattr(cls_sb, "__module__", "") or "")):
                    stack.append((f"{pfx_s}.__class__", cls_sb))
                try:
                    sd_b = object.__getattribute__(obj_s, "__dict__")
                except AttributeError:
                    sd_b = None
                if isinstance(sd_b, dict) and sd_b:
                    for dok_b in sorted(sd_b.keys()):
                        stack.append((f"{pfx_s}.{dok_b}", sd_b[dok_b]))
                try:
                    mro_sb = type.__getattribute__(cls_sb, "__mro__")
                except Exception:
                    mro_sb = ()
                for mro_cb in mro_sb:
                    if _is_framework_module_name(str(getattr(mro_cb, "__module__", "") or "")):
                        continue
                    try:
                        mro_cdb = object.__getattribute__(mro_cb, "__dict__")
                    except Exception:
                        continue
                    slots_sb = mro_cdb.get("__slots__", ())
                    if isinstance(slots_sb, str):
                        slots_sb = (slots_sb,)
                    for sn_b in slots_sb:
                        if sn_b in ("__dict__", "__weakref__"):
                            continue
                        desc_b = mro_cdb.get(sn_b)
                        if isinstance(desc_b, types.MemberDescriptorType):
                            try:
                                sv_b = desc_b.__get__(obj_s, cls_sb)
                            except AttributeError:
                                continue
                            stack.append((f"{pfx_s}.__slot__.{sn_b}", sv_b))

            if isinstance(val, bytearray):
                any_buf = True
                h.update(f"BA:{prefix}:{len(val)}:".encode("utf-8", errors="replace"))
                h.update(bytes(val))
                h.update(b"\n")
                if type(val) is not bytearray and id(val) not in seen_containers:
                    seen_containers.add(id(val))
                    _push_sub_meta_b(prefix, val)
                continue
            if isinstance(val, memoryview):
                any_buf = True
                h.update(f"MV:{prefix}:{val.format}:{val.shape}:{val.strides}:".encode("utf-8", errors="replace"))
                try:
                    h.update(val.tobytes())
                except Exception:
                    h.update(b"<released>")
                h.update(b"\n")
                continue
            if isinstance(val, array.array):
                any_buf = True
                h.update(f"ARR:{prefix}:{val.typecode}:{len(val)}:".encode("utf-8", errors="replace"))
                h.update(val.tobytes())
                h.update(b"\n")
                if type(val) is not array.array and id(val) not in seen_containers:
                    seen_containers.add(id(val))
                    _push_sub_meta_b(prefix, val)
                continue
            np_mod_b = sys.modules.get("numpy")
            if np_mod_b is not None and isinstance(val, np_mod_b.ndarray):
                any_buf = True
                h.update(f"NPA:{prefix}:{val.shape}:{val.dtype}:{val.strides}:".encode("utf-8", errors="replace"))
                if val.dtype.hasobject:
                    vid_np = id(val)
                    if vid_np not in seen_containers:
                        seen_containers.add(vid_np)
                        if type(val) is not np_mod_b.ndarray:
                            _push_sub_meta_b(prefix, val)
                        for idx_np, el_np in reversed(list(enumerate(val.flat))):
                            stack.append((f"{prefix}[{idx_np}]", el_np))
                else:
                    h.update(np_mod_b.ascontiguousarray(val).tobytes())
                    if type(val) is not np_mod_b.ndarray and id(val) not in seen_containers:
                        seen_containers.add(id(val))
                        _push_sub_meta_b(prefix, val)
                h.update(b"\n")
                continue
            if isinstance(val, nn.Module):
                mid_u = id(val)
                if mid_u not in mod_idx_map_b:
                    mod_idx_map_b[mid_u] = len(mod_queue)
                    mod_queue.append((prefix, val))
                continue
            if torch.is_tensor(val):
                any_buf = True
                tag = "UP" if isinstance(val, nn.Parameter) else "UT"
                h.update(f"{tag}:{prefix}:".encode("utf-8", errors="replace"))
                if not _hash_materialized_tensor_bytes(h, val, prefix, storage_ids=storage_ids):
                    return False
                h.update(b"\n")
                if type(val) not in (torch.Tensor, nn.Parameter) and id(val) not in seen_containers:
                    seen_containers.add(id(val))
                    _push_sub_meta_b(prefix, val)
                continue
            if isinstance(val, (classmethod, staticmethod)):
                dtag_b = "CM" if isinstance(val, classmethod) else "SM"
                stack.append((f"{prefix}.{dtag_b}", val.__func__))
                continue
            if isinstance(val, property):
                for pk, pf in (("fdel", val.fdel), ("fset", val.fset), ("fget", val.fget)):
                    if pf is not None:
                        stack.append((f"{prefix}.{pk}", pf))
                continue
            if isinstance(val, functools.cached_property):
                stack.append((f"{prefix}.func", val.func))
                continue
            if isinstance(val, functools.partial):
                vid_p = id(val)
                if vid_p in seen_containers:
                    continue
                seen_containers.add(vid_p)
                if type(val) is not functools.partial:
                    try:
                        p_dict_b = object.__getattribute__(val, "__dict__")
                    except AttributeError:
                        p_dict_b = None
                    if isinstance(p_dict_b, dict) and p_dict_b:
                        for pk_b in sorted(p_dict_b.keys(), reverse=True):
                            stack.append((f"{prefix}.{pk_b}", p_dict_b[pk_b]))
                if val.keywords:
                    stack.append((f"{prefix}.keywords", val.keywords))
                if val.args:
                    stack.append((f"{prefix}.args", val.args))
                stack.append((f"{prefix}.func", val.func))
                continue
            if isinstance(val, types.MethodType):
                stack.append((f"{prefix}.__func__", val.__func__))
                b_s = getattr(val, "__self__", None)
                if b_s is not None and not isinstance(b_s, types.ModuleType):
                    stack.append((f"{prefix}.__self__", b_s))
                continue
            if isinstance(val, types.FunctionType):
                fn_mod = str(getattr(val, "__module__", "") or "")
                if _is_framework_module_name(fn_mod):
                    continue
                fid = id(val)
                if fid in seen_fns:
                    continue
                seen_fns.add(fid)
                globs = getattr(val, "__globals__", None)
                if isinstance(globs, dict):
                    g_names_set, attr_names_set = _collect_code_global_and_attr_names(val.__code__)
                    imp_names_set_b = _collect_code_import_names(val.__code__)
                    has_dyn_glob = bool((g_names_set & _DYN_GLOB_FUNCS) or (attr_names_set & _DYN_GLOB_ATTRS))
                    has_dyn_mod_attr = bool((g_names_set & _DYN_MOD_ATTR_FUNCS) or ("__dict__" in attr_names_set))
                    extra_sys_b: list[tuple[str, types.ModuleType]] = []
                    if (
                        "modules" in attr_names_set
                        or "__import__" in g_names_set
                        or "import_module" in g_names_set
                        or "import_module" in attr_names_set
                    ):
                        for sc in sorted(_collect_code_str_consts(val.__code__)):
                            for sc_cand in (sc, sc.split(".", 1)[0]) if "." in sc else (sc,):
                                sm_b = sys.modules.get(sc_cand)
                                if isinstance(sm_b, types.ModuleType) and not _is_framework_module_name(sc_cand):
                                    extra_sys_b.append((sc_cand, sm_b))
                    fn_pkg_b = str(globs.get("__package__") or "").strip()
                    seen_imp_b: set[int] = set()
                    for imp_nb in sorted(imp_names_set_b):
                        cands_b = [imp_nb]
                        if "." in imp_nb:
                            cands_b.append(imp_nb.split(".", 1)[0])
                        if fn_pkg_b:
                            cands_b.append(f"{fn_pkg_b}.{imp_nb}")
                        for cmnb in cands_b:
                            sm_ib = sys.modules.get(cmnb)
                            if isinstance(sm_ib, types.ModuleType) and not _is_framework_module_name(cmnb) and id(sm_ib) not in seen_imp_b:
                                seen_imp_b.add(id(sm_ib))
                                extra_sys_b.append((cmnb, sm_ib))
                    if extra_sys_b:
                        sm_leaves_b: list[tuple[str, Any]] = []
                        seen_sm_walk_b: set[int] = set()
                        sm_work_b = list(extra_sys_b)
                        while sm_work_b:
                            smp_b, cur_smb = sm_work_b.pop(0)
                            cur_smnb = str(getattr(cur_smb, "__name__", "") or "")
                            if id(cur_smb) in seen_sm_walk_b or _is_framework_module_name(cur_smnb):
                                continue
                            seen_sm_walk_b.add(id(cur_smb))
                            sm_bd = getattr(cur_smb, "__dict__", None)
                            if isinstance(sm_bd, dict):
                                for sm_k in sorted(k for k in sm_bd.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS):
                                    sm_v = sm_bd[sm_k]
                                    if isinstance(sm_v, OptimizationSession):
                                        continue
                                    if isinstance(sm_v, types.ModuleType):
                                        if not _is_framework_module_name(str(getattr(sm_v, "__name__", "") or "")):
                                            sm_work_b.append((f"{smp_b}.{sm_k}", sm_v))
                                        continue
                                    sm_leaves_b.append((f"{prefix}.GSM({smp_b}.{sm_k})", sm_v))
                        for lf_b in reversed(sm_leaves_b):
                            stack.append(lf_b)
                    target_gnames_b = (
                        sorted((k for k in globs.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS), reverse=True)
                        if has_dyn_glob
                        else sorted(g_names_set, reverse=True)
                    )
                    for gname in target_gnames_b:
                        if gname not in globs:
                            continue
                        gv = globs[gname]
                        if has_dyn_glob and (
                            isinstance(gv, OptimizationSession)
                            or (isinstance(gv, types.ModuleType) and _is_framework_module_name(str(getattr(gv, "__name__", "") or "")))
                            or (isinstance(gv, (types.FunctionType, type)) and _is_framework_module_name(str(getattr(gv, "__module__", "") or "")))
                        ):
                            continue
                        if isinstance(gv, types.ModuleType):
                            mod_work_b: list[tuple[str, types.ModuleType]] = [(gname, gv)]
                            seen_mod_b: set[int] = set()
                            mod_leaves_b: list[tuple[str, Any]] = []
                            while mod_work_b:
                                mp_b, cur_mb = mod_work_b.pop(0)
                                g_mname = str(getattr(cur_mb, "__name__", "") or "")
                                mid_mb = id(cur_mb)
                                if mid_mb in seen_mod_b or _is_framework_module_name(g_mname):
                                    continue
                                seen_mod_b.add(mid_mb)
                                md = getattr(cur_mb, "__dict__", None)
                                if isinstance(md, dict):
                                    iter_anames_b = (
                                        sorted(k for k in md.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS)
                                        if (has_dyn_glob or has_dyn_mod_attr)
                                        else sorted(attr_names_set)
                                    )
                                    for aname in iter_anames_b:
                                        if aname in md and aname not in _CLASS_META_SKIP_KEYS:
                                            av_mb = md[aname]
                                            if isinstance(av_mb, OptimizationSession):
                                                continue
                                            if isinstance(av_mb, types.ModuleType):
                                                mod_work_b.append((f"{mp_b}.{aname}", av_mb))
                                            else:
                                                mod_leaves_b.append((f"{prefix}.GMA({mp_b}.{aname})", av_mb))
                            for leaf_b in reversed(mod_leaves_b):
                                stack.append(leaf_b)
                        else:
                            stack.append((f"{prefix}.G({gname})", gv))
                if val.__kwdefaults__ is not None:
                    stack.append((f"{prefix}.__kwdefaults__", val.__kwdefaults__))
                if val.__defaults__ is not None:
                    stack.append((f"{prefix}.__defaults__", val.__defaults__))
                fn_db = getattr(val, "__dict__", None)
                if isinstance(fn_db, dict) and fn_db:
                    stack.append((f"{prefix}.__dict__", fn_db))
                fn_annb = getattr(val, "__annotations__", None)
                if isinstance(fn_annb, dict) and fn_annb:
                    stack.append((f"{prefix}.__annotations__", fn_annb))
                if val.__closure__:
                    for cname, cell in reversed(list(zip(val.__code__.co_freevars, val.__closure__))):
                        try:
                            cv = cell.cell_contents
                        except ValueError:
                            continue
                        stack.append((f"{prefix}.CL({cname})", cv))
                continue
            if isinstance(val, types.ModuleType):
                mname_b = str(getattr(val, "__name__", "") or "")
                if _is_framework_module_name(mname_b):
                    continue
                vid_mb = id(val)
                if vid_mb in seen_containers:
                    continue
                seen_containers.add(vid_mb)
                try:
                    md_b = object.__getattribute__(val, "__dict__")
                except Exception:
                    md_b = None
                if isinstance(md_b, Mapping):
                    mod_children_b: list[tuple[str, Any]] = []
                    for mk_b in sorted(
                        k
                        for k in md_b.keys()
                        if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS
                    ):
                        mv_b = md_b[mk_b]
                        if isinstance(mv_b, OptimizationSession):
                            continue
                        mod_children_b.append((f"{prefix}.MOD({mname_b}.{mk_b})", mv_b))
                    for ch_mb in reversed(mod_children_b):
                        stack.append(ch_mb)
                continue
            if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodWrapperType)):
                b_self_b = getattr(val, "__self__", None)
                if b_self_b is not None and not isinstance(b_self_b, types.ModuleType):
                    stack.append((f"{prefix}.__self__", b_self_b))
                continue
            if isinstance(val, type):
                if (
                    val is object
                    or val is nn.Module
                    or _is_framework_module_name(str(getattr(val, "__module__", "") or ""))
                ):
                    continue
                vid = id(val)
                if vid in seen_containers:
                    continue
                seen_containers.add(vid)
                skip_cls_k = {
                    "__module__",
                    "__doc__",
                    "__firstlineno__",
                    "__qualname__",
                    "__annotations__",
                    "__dict__",
                    "__weakref__",
                    "__slots__",
                    "__slotnames__",
                    "__static_attributes__",
                    "__orig_bases__",
                    "__parameters__",
                    "__type_params__",
                }
                cls_children: list[tuple[str, Any]] = []
                try:
                    mro_tuple = type.__getattribute__(val, "__mro__")
                except Exception:
                    mro_tuple = ()
                for base in mro_tuple:
                    if base is object or base is nn.Module:
                        continue
                    b_mod = str(getattr(base, "__module__", "") or "")
                    if _is_framework_module_name(b_mod):
                        continue
                    try:
                        b_dict = object.__getattribute__(base, "__dict__")
                    except Exception:
                        continue
                    if not isinstance(b_dict, Mapping):
                        continue
                    for ck in sorted(b_dict.keys()):
                        if ck in skip_cls_k:
                            continue
                        cv = b_dict[ck]
                        if isinstance(cv, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                            continue
                        dtag_cb = "CM" if isinstance(cv, classmethod) else ("SM" if isinstance(cv, staticmethod) else "FN")
                        if isinstance(cv, (classmethod, staticmethod)):
                            cv = cv.__func__
                        cls_children.append((f"{prefix}.CLS({base.__qualname__}.{dtag_cb}:{ck})", cv))
                for ch in reversed(cls_children):
                    stack.append(ch)
                continue
            vid = id(val)
            if vid in seen_containers:
                continue
            seen_containers.add(vid)
            if isinstance(val, (tuple, list, collections.deque)):
                if type(val) not in (tuple, list, collections.deque):
                    _push_sub_meta_b(prefix, val)
                raw_elems_b = (
                    list(tuple.__iter__(val))
                    if isinstance(val, tuple)
                    else (list(list.__iter__(val)) if isinstance(val, list) else list(collections.deque.__iter__(val)))
                )
                for idx_i in range(len(raw_elems_b) - 1, -1, -1):
                    stack.append((f"{prefix}[{idx_i}]", raw_elems_b[idx_i]))
                continue
            if isinstance(val, dict):
                cls_db = type(val)
                if cls_db is not dict:
                    _push_sub_meta_b(prefix, val)
                if isinstance(val, collections.defaultdict) and val.default_factory is not None:
                    stack.append((f"{prefix}.default_factory", val.default_factory))
                items_ordered_b = list(dict.items(val))
                for idx_d in range(len(items_ordered_b) - 1, -1, -1):
                    dk, dv = items_ordered_b[idx_d]
                    stack.append((f"{prefix}[#{idx_d}:{dk!r}]", dv))
                    stack.append((f"{prefix}.k(#{idx_d}:{dk!r})", dk))
                continue
            if isinstance(val, (set, frozenset)):
                if type(val) not in (set, frozenset):
                    _push_sub_meta_b(prefix, val)
                raw_set_b = list(set.__iter__(val)) if isinstance(val, set) else list(frozenset.__iter__(val))
                els_sorted = sorted(raw_set_b, key=lambda x: repr(x))
                for idx_i in range(len(els_sorted) - 1, -1, -1):
                    stack.append((f"{prefix}{{{idx_i}}}", els_sorted[idx_i]))
                continue
            try:
                obj_d = object.__getattribute__(val, "__dict__")
            except AttributeError:
                obj_d = None
            children: list[tuple[str, Any]] = []
            cls_v = type(val)
            if cls_v is not object and not _is_framework_module_name(str(getattr(cls_v, "__module__", "") or "")):
                children.append((f"{prefix}.__class__", cls_v))
            if isinstance(obj_d, dict):
                for ok in sorted(obj_d.keys()):
                    children.append((f"{prefix}.{ok}", obj_d[ok]))
            for mro_c in cls_v.__mro__:
                slots = mro_c.__dict__.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_c.__dict__.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            sv = desc.__get__(val, cls_v)
                        except AttributeError:
                            continue
                        children.append((f"{prefix}.{sname}", sv))
            for ch in reversed(children):
                stack.append(ch)
        return True

    mq_idx = 0
    while mq_idx < len(mod_queue):
        name, mod = mod_queue[mq_idx]
        mq_idx += 1
        try:
            raw_md_b = object.__getattribute__(mod, "__dict__")
        except AttributeError:
            raw_md_b = None
        raw_params_b = raw_md_b.get("_parameters") if isinstance(raw_md_b, dict) else None
        param_items_b = list(raw_params_b.items()) if isinstance(raw_params_b, dict) else list(mod.named_parameters(recurse=False, remove_duplicate=False))
        for pname, param in param_items_b:
            any_buf = True
            if param is None:
                h.update(f"P:{name}.{pname}:None\n".encode("utf-8"))
                continue
            h.update(f"P:{name}.{pname}:".encode("utf-8"))
            if not _hash_materialized_tensor_bytes(h, param, f"{name}.{pname}", storage_ids=storage_ids):
                return None
            h.update(b"\n")
        raw_bufs_b = raw_md_b.get("_buffers") if isinstance(raw_md_b, dict) else None
        buf_items_b = list(raw_bufs_b.items()) if isinstance(raw_bufs_b, dict) else list(mod.named_buffers(recurse=False, remove_duplicate=False))
        for bname, buf in buf_items_b:
            any_buf = True
            if buf is None:
                h.update(f"B:{name}.{bname}:None\n".encode("utf-8"))
                continue
            h.update(f"B:{name}.{bname}:".encode("utf-8"))
            if not _hash_materialized_tensor_bytes(h, buf, f"{name}.{bname}", storage_ids=storage_ids):
                return None
            h.update(b"\n")
        raw_subs_b = raw_md_b.get("_modules") if isinstance(raw_md_b, dict) else None
        if isinstance(raw_subs_b, dict):
            for sub_kb, sub_mb in raw_subs_b.items():
                if sub_mb is None:
                    h.update(f"SUB:{name}.{sub_kb}:None\n".encode("utf-8", errors="replace"))
                elif isinstance(sub_mb, nn.Module):
                    smid_b = id(sub_mb)
                    if smid_b not in mod_idx_map_b:
                        mod_idx_map_b[smid_b] = len(mod_queue)
                        sub_path_b = f"{name}.{sub_kb}" if name else str(sub_kb)
                        mod_queue.append((sub_path_b, sub_mb))
                    h.update(f"SUB:{name}.{sub_kb}:M{mod_idx_map_b[smid_b]}\n".encode("utf-8", errors="replace"))
                else:
                    if not _walk_unreg_tensors(f"{name}._modules[{sub_kb!r}]", sub_mb):
                        return None
        mod_dict = raw_md_b if isinstance(raw_md_b, dict) else getattr(mod, "__dict__", None)
        if isinstance(mod_dict, dict):
            for hk_name in _NN_HOOK_DICT_KEYS:
                hk_reg = mod_dict.get(hk_name)
                if isinstance(hk_reg, dict) and hk_reg:
                    for hk_idx, hk_v in enumerate(hk_reg.values()):
                        if not _walk_unreg_tensors(f"{name}.{hk_name}[{hk_idx}]", hk_v):
                            return None
            for ak in sorted(mod_dict.keys()):
                if ak in _NN_INTERNAL_DICT_KEYS:
                    continue
                if not _walk_unreg_tensors(f"{name}.{ak}", mod_dict[ak]):
                    return None
        for base_sb in type(mod).__mro__:
            if base_sb is object or base_sb is nn.Module:
                continue
            if str(getattr(base_sb, "__module__", "") or "").startswith("torch.nn."):
                continue
            slots_mb = base_sb.__dict__.get("__slots__", ())
            if isinstance(slots_mb, str):
                slots_mb = (slots_mb,)
            for sname_mb in sorted(slots_mb):
                if sname_mb in ("__dict__", "__weakref__"):
                    continue
                desc_mb = base_sb.__dict__.get(sname_mb)
                if isinstance(desc_mb, types.MemberDescriptorType):
                    try:
                        sv_mb = desc_mb.__get__(mod, type(mod))
                    except AttributeError:
                        continue
                    if not _walk_unreg_tensors(f"{name}.SLOT({base_sb.__qualname__}.{sname_mb})", sv_mb):
                        return None
        for base in type(mod).__mro__:
            if base is object or base is nn.Module:
                continue
            if str(getattr(base, "__module__", "") or "").startswith("torch.nn."):
                continue
            for ck in sorted(base.__dict__.keys()):
                if ck in _CLASS_META_SKIP_KEYS:
                    continue
                cv_b = base.__dict__[ck]
                if isinstance(cv_b, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                    continue
                if not _walk_unreg_tensors(f"{name}.{base.__qualname__}.{ck}", cv_b):
                    return None
    if not any_buf:
        h.update(b"NO_BUFFERS\n")
    return h.hexdigest()[:24]


def _estimate_dag_peak_mem_mb(dag: ComputeDAG, *, include_saved_activations: bool = False) -> float | None:
    """Compute conservative topological peak working-set memory (params + inputs + live/saved activations) in MB."""
    if not dag.nodes and dag.param_bytes <= 0.0 and dag.input_bytes <= 0.0:
        return None
    last_consumer: dict[int, int] = {}
    has_ext_meta = any(
        isinstance(getattr(n, "attrs", None), Mapping)
        and (
            "external_inputs" in n.attrs
            or "has_external_input" in n.attrs
            or "consumes_external_input" in n.attrs
        )
        for n in dag.nodes
    )
    model_input_returned = any(
        isinstance(mo, Mapping) and bool(mo.get("is_model_input"))
        for mo in (
            (dag.notes.get("model_outputs") if isinstance(getattr(dag, "notes", None), Mapping) else None) or ()
        )
    )
    last_input_consumer = -1
    for pos, node in enumerate(dag.nodes):
        for pid in node.parents:
            last_consumer[int(pid)] = pos
        if has_ext_meta and not model_input_returned:
            attrs_n = getattr(node, "attrs", None)
            if isinstance(attrs_n, Mapping):
                ext_list = attrs_n.get("external_inputs")
                if isinstance(ext_list, (list, tuple)):
                    uses_model_in = any(
                        isinstance(ei, Mapping) and bool(ei.get("is_model_input", True)) for ei in ext_list
                    )
                elif "consumes_external_input" in attrs_n:
                    uses_model_in = bool(attrs_n.get("consumes_external_input"))
                else:
                    uses_model_in = bool(attrs_n.get("has_external_input", False))
                if uses_model_in:
                    last_input_consumer = pos
    node_bytes: dict[int, float] = {int(n.id): max(0.0, float(n.act_save_bytes)) for n in dag.nodes}
    saved_ids: set[int] = set()
    live_act = float(dag.input_bytes)
    peak_live_act = live_act + float(dag.output_bytes)
    for pos, node in enumerate(dag.nodes):
        nid = int(node.id)
        nb = node_bytes.get(nid, 0.0)
        live_act += nb
        if include_saved_activations and (node.requires_grad_in or node.requires_grad_param):
            saved_ids.add(nid)
        peak_live_act = max(peak_live_act, live_act)
        for pid in set(node.parents):
            p_int = int(pid)
            if last_consumer.get(p_int, -1) <= pos and p_int in node_bytes and p_int not in saved_ids:
                live_act = max(0.0, live_act - node_bytes[p_int])
        if (not include_saved_activations) and last_input_consumer >= 0 and pos == last_input_consumer:
            live_act = max(0.0, live_act - float(dag.input_bytes))
    total_peak = float(dag.param_bytes) + peak_live_act
    return max(0.0, total_peak / 1e6)


def _estimate_module_peak_mem_mb(
    model: nn.Module,
    example_input: Any,
    gpu_obj: GPU,
    *,
    dtype: str,
    eval_mode: bool,
) -> float | None:
    try:
        dag = dag_from_torch_module(
            model,
            example_input,
            dtype=dtype,
            gpu=gpu_obj,
            input_requires_grad=False,
            eval_mode=eval_mode,
            enable_grad=not eval_mode,
        )
        est_mb = _estimate_dag_peak_mem_mb(dag, include_saved_activations=not eval_mode)
        return est_mb if (est_mb is not None and est_mb > 0.0) else None
    except Exception:
        return None


def _extract_peak_mem_mb(analysis: Mapping[str, Any], opt_plan: Mapping[str, Any] | None = None) -> float | None:
    for k in ("peak_mem_MB", "peak_live_mem_mb", "peak_mem_mb"):
        v = _opt_finite_nonneg(analysis.get(k))
        if v is not None and v > 0.0:
            return v
    if isinstance(opt_plan, Mapping):
        for bp_key in ("blueprint_summary", "fusion_blueprint"):
            bp = opt_plan.get(bp_key)
            if not isinstance(bp, Mapping):
                continue
            for k in ("peak_mem_mb", "peak_live_mem_mb"):
                v = _opt_finite_nonneg(bp.get(k))
                if v is not None and v > 0.0:
                    return v
            ts = bp.get("training_step_summary")
            if isinstance(ts, Mapping):
                for k in ("peak_mem_mb", "peak_live_mem_mb"):
                    sv = _opt_finite_nonneg(ts.get(k))
                    if sv is not None and sv > 0.0:
                        return sv
    return None


def _serialize_gpu_profile(gpu_obj: GPU) -> dict[str, Any]:
    return _sanitize_json(dataclasses.asdict(gpu_obj))


def _gpu_from_serialized_dict(raw: Mapping[str, Any]) -> GPU | None:
    try:
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        kwargs = {k: v for k, v in raw.items() if k in valid_fields}
        if not kwargs.get("name"):
            return None
        return GPU(**kwargs)
    except Exception:
        return None


def _normalize_bound_label(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return "unknown"
    s_norm = re.sub(r"[-_]+", " ", s)
    if "mem" in s_norm or "hbm" in s_norm or "bw" in s_norm or "band" in s_norm or "l2" in s_norm:
        return "memory"
    if "compute" in s_norm or "flop" in s_norm or "tensor core" in s_norm or s_norm == "tensor":
        return "compute"
    if "sfu" in s_norm:
        return "sfu"
    if "launch" in s_norm or "serial" in s_norm or "eager" in s_norm or "latency" in s_norm:
        return "launch"
    return s


def _candidate_pattern_signature(cand: Mapping[str, Any], *, dtype: str = "bf16") -> str:
    kind = str(cand.get("kind") or ("module" if "model" in cand else "unknown")).strip().lower()
    cfg = cand.get("config")
    cfg_norm = json.dumps(_sanitize_json(cfg), sort_keys=True) if isinstance(cfg, Mapping) else ""
    prob = cand.get("problem")
    prob_norm = json.dumps(_sanitize_json(prob), sort_keys=True) if isinstance(prob, Mapping) else ""
    mod_sig = ""
    mod = cand.get("model")
    if isinstance(mod, nn.Module):
        try:
            dig, pcnt, ikind = _module_structure_fingerprint(mod, str(dtype))
            mod_sig = f"{type(mod).__qualname__}:{ikind}:{pcnt}:{dig or ''}"
        except Exception:
            mod_sig = f"{type(mod).__qualname__}:{id(mod)}"
    fallback_tags: list[str] = []
    fallback_id = ""
    if not (mod_sig or prob_norm or cfg_norm):
        fallback_tags = sorted(str(t).strip().lower() for t in (cand.get("tags") or ()) if str(t).strip())
        if not fallback_tags:
            fallback_id = str(cand.get("id") or "")
    payload = json.dumps(
        {
            "kind": kind,
            "dtype": str(dtype).strip().lower(),
            "config": cfg_norm,
            "problem": prob_norm,
            "model_sig": mod_sig,
            "fallback_tags": fallback_tags,
            "fallback_id": fallback_id,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Online Residual Calibrator + One-Command Machine Calibration
# ---------------------------------------------------------------------------


class OnlineResidualCalibrator:
    """Online residual calibrator mapping zero-GPU predicted latency to measured latency.

    Strict anti-self-deception guarantees (on observed calibration samples):
    - Accepts ONLY verified finite positive `(predicted_us, measured_us)` samples.
    - Leaves predictions untouched (`alpha=1.0, beta_us=0.0`) with `< 2` samples.
    - Evaluates leave-one-out (LOO) MAPE for both affine `(alpha, beta)` and
      median-ratio `(alpha, 0)` fits; automatically falls back to median-ratio
      or identity unless BOTH aggregate in-sample and LOO MAPE on the observed
      samples strictly improve over raw predictions.
    - Note: LOO gating bounds observed-sample aggregate MAPE only; like any
      global linear/scale fit, `predict_us` extrapolates outside
      `observed_predicted_range_us` and cannot guarantee per-point accuracy on
      out-of-distribution workloads.
    """

    def __init__(self, samples: Sequence[Mapping[str, Any]] | None = None) -> None:
        self._samples: list[dict[str, Any]] = []
        self._cached_fit: dict[str, Any] | None = None
        if samples:
            for s in samples:
                if isinstance(s, Mapping):
                    self._append_sample_raw(
                        predicted_us=s.get("predicted_us"),
                        measured_us=s.get("measured_us"),
                        candidate_id=str(s.get("candidate_id") or ""),
                        bound=str(s.get("bound") or "unknown"),
                    )

    def _append_sample_raw(
        self,
        *,
        predicted_us: Any,
        measured_us: Any,
        candidate_id: str = "",
        bound: str = "unknown",
    ) -> None:
        p = _finite_pos(predicted_us, "predicted_us")
        m = _finite_pos(measured_us, "measured_us")
        raw_ratio = m / p
        rec = {
            "candidate_id": str(candidate_id),
            "predicted_us": p,
            "measured_us": m,
            "ratio": raw_ratio if math.isfinite(raw_ratio) else None,
            "bound": _normalize_bound_label(bound),
        }
        self._samples.append(rec)
        self._cached_fit = None

    def add_sample(
        self,
        *,
        predicted_us: Any,
        measured_us: Any,
        candidate_id: str = "",
        bound: str = "unknown",
    ) -> dict[str, Any]:
        self._append_sample_raw(
            predicted_us=predicted_us,
            measured_us=measured_us,
            candidate_id=candidate_id,
            bound=bound,
        )
        return self.summary()

    @property
    def n_samples(self) -> int:
        return len(self._samples)

    @staticmethod
    def _fit_median_scale(pairs: Sequence[tuple[float, float]]) -> tuple[float, float]:
        ratios = [m / p for p, m in pairs if p > 0.0 and m > 0.0]
        if not ratios:
            return 1.0, 0.0
        alpha = float(statistics.median(ratios))
        alpha = min(max(alpha, 0.1), 20.0)
        return alpha, 0.0

    @staticmethod
    def _fit_affine_nonneg(pairs: Sequence[tuple[float, float]]) -> tuple[float, float]:
        n = len(pairs)
        if n < 2:
            return OnlineResidualCalibrator._fit_median_scale(pairs)
        scale_x = max(p for p, _ in pairs)
        scale_y = max(m for _, m in pairs)
        if not (math.isfinite(scale_x) and math.isfinite(scale_y)) or scale_x <= 0.0 or scale_y <= 0.0:
            return OnlineResidualCalibrator._fit_median_scale(pairs)
        xs = [p / scale_x for p, _ in pairs]
        ys = [m / scale_y for _, m in pairs]
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 1e-18 * max(1.0, mx * mx):
            return OnlineResidualCalibrator._fit_median_scale(pairs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        alpha_s = sxy / sxx
        alpha = alpha_s * (scale_y / scale_x)
        beta = (my - alpha_s * mx) * scale_y
        if not (math.isfinite(alpha) and math.isfinite(beta)) or alpha <= 0.05 or alpha > 20.0 or beta < 0.0:
            return OnlineResidualCalibrator._fit_median_scale(pairs)
        return float(alpha), float(beta)

    @staticmethod
    def _rel_err_safe(p: float, m: float, alpha: float, beta: float, *, clamp_floor: bool = False) -> float:
        if not (math.isfinite(p) and math.isfinite(m)) or m <= 0.0:
            return 0.0
        # Compute relative ratio without overflowing alpha * p on huge finite inputs (e.g. 1e200..1e308)
        ratio = alpha * (p / m) + (beta / m)
        if clamp_floor and ratio < 0.0:
            ratio = 0.0
        err = abs(ratio - 1.0)
        return err if math.isfinite(err) else 1e300

    @staticmethod
    def _mape_pct(pairs: Sequence[tuple[float, float]], alpha: float, beta: float) -> float:
        if not pairs:
            return 0.0
        errs = [OnlineResidualCalibrator._rel_err_safe(p, m, alpha, beta, clamp_floor=False) for p, m in pairs if m > 0.0]
        if not errs:
            return 0.0
        avg = sum(errs) / len(errs)
        pct = 100.0 * avg
        return pct if math.isfinite(pct) else 1e300

    @classmethod
    def _loo_mape_pct(
        cls,
        pairs: Sequence[tuple[float, float]],
        fitter: Callable[[Sequence[tuple[float, float]]], tuple[float, float]],
    ) -> float:
        n = len(pairs)
        if n < 2:
            return cls._mape_pct(pairs, 1.0, 0.0)
        errs: list[float] = []
        for i in range(n):
            train = [pairs[j] for j in range(n) if j != i]
            a_i, b_i = fitter(train)
            r_a_i = round(a_i, 6)
            r_b_i = round(b_i, 6)
            p_i, m_i = pairs[i]
            errs.append(cls._rel_err_safe(p_i, m_i, r_a_i, r_b_i, clamp_floor=True))
        avg = sum(errs) / len(errs)
        pct = 100.0 * avg
        return pct if math.isfinite(pct) else 1e300

    @staticmethod
    def _clone_fit_dict(d: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(d)
        rng = out.get("observed_predicted_range_us")
        if isinstance(rng, list):
            out["observed_predicted_range_us"] = list(rng)
        return out

    def fit_parameters(self) -> dict[str, Any]:
        if self._cached_fit is not None:
            return self._clone_fit_dict(self._cached_fit)
        pairs = [(s["predicted_us"], s["measured_us"]) for s in self._samples]
        n = len(pairs)
        raw_mape = self._mape_pct(pairs, 1.0, 0.0)
        obs_pred_range = [round(min(p for p, _ in pairs), 6), round(max(p for p, _ in pairs), 6)] if pairs else None
        if n < 2:
            res = {
                "status": "uncalibrated",
                "mode": "identity",
                "n_samples": n,
                "alpha": 1.0,
                "beta_us": 0.0,
                "raw_mape_pct": round(raw_mape, 3),
                "calibrated_mape_pct": round(raw_mape, 3),
                "loo_mape_pct": round(raw_mape, 3),
                "observed_predicted_range_us": obs_pred_range,
                "improved": False,
            }
            self._cached_fit = res
            return self._clone_fit_dict(res)
        a_med, b_med = self._fit_median_scale(pairs)
        loo_med = self._loo_mape_pct(pairs, self._fit_median_scale)
        best_mode = "identity"
        best_alpha, best_beta = 1.0, 0.0
        best_loo = raw_mape
        if loo_med + 1e-6 < best_loo:
            best_mode = "median_scale"
            best_alpha, best_beta = a_med, b_med
            best_loo = loo_med
        if n >= 3:
            a_aff, b_aff = self._fit_affine_nonneg(pairs)
            loo_aff = self._loo_mape_pct(pairs, self._fit_affine_nonneg)
            if loo_aff + 1e-6 < best_loo:
                best_mode = "affine"
                best_alpha, best_beta = a_aff, b_aff
                best_loo = loo_aff
        r_alpha = round(best_alpha, 6)
        r_beta = round(best_beta, 6)
        cal_mape = self._mape_pct(pairs, r_alpha, r_beta)
        if best_mode != "identity" and ((r_alpha == 1.0 and r_beta == 0.0) or not (cal_mape + 1e-9 < raw_mape)):
            best_mode = "identity"
            r_alpha, r_beta = 1.0, 0.0
            cal_mape = raw_mape
            best_loo = raw_mape
        res = {
            "status": "calibrated" if best_mode != "identity" else "identity_kept",
            "mode": best_mode,
            "n_samples": n,
            "alpha": r_alpha,
            "beta_us": r_beta,
            "raw_mape_pct": round(raw_mape, 3),
            "calibrated_mape_pct": round(cal_mape, 3),
            "loo_mape_pct": round(best_loo, 3),
            "observed_predicted_range_us": obs_pred_range,
            "improved": bool(best_mode != "identity"),
        }
        self._cached_fit = res
        return self._clone_fit_dict(res)

    def predict_us(self, raw_predicted_us: float) -> float:
        p = _finite_nonneg(raw_predicted_us, "raw_predicted_us")
        fit = self.fit_parameters()
        if fit["mode"] == "identity":
            return p
        if p == 0.0 and fit["mode"] != "affine":
            return 0.0
        out = float(fit["alpha"]) * p + float(fit["beta_us"])
        if not math.isfinite(out):
            out = 1e308
        return max(0.0, out)

    def summary(self) -> dict[str, Any]:
        fit = self.fit_parameters()
        fit["samples"] = [dict(s) for s in self._samples]
        return fit

    def to_dict(self) -> dict[str, Any]:
        return self.summary()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "OnlineResidualCalibrator":
        if not isinstance(data, Mapping):
            return cls()
        raw_samples = data.get("samples")
        return cls(raw_samples if isinstance(raw_samples, list) else None)


def calibrate_for_autoloop(
    *,
    device: str | None = None,
    out_path: str | Path | None = None,
    gemm_n: int | None = None,
) -> dict[str, Any]:
    """Run hardware microbenchmark calibration via `measure_machine.measure` and return a ready GPU profile."""
    from .measure_machine import measure as _measure_hw

    raw_prof = _measure_hw(dev=device, n=gemm_n)
    for req_k in ("F", "BW", "t", "tau_eager", "tau_graph"):
        _finite_pos(raw_prof.get(req_k), f"measured.{req_k}")
    saved_path: str | None = None
    if out_path is not None:
        p = Path(out_path)
        _atomic_write_json(p, raw_prof)
        saved_path = str(p)
        gpu_obj, a0, _costs = load_profile(str(p))
    else:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as tf:
            tmp_p = Path(tf.name)
        try:
            _atomic_write_json(tmp_p, raw_prof)
            gpu_obj, a0, _costs = load_profile(str(tmp_p))
        finally:
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return {
        "ok": True,
        "profile_path": saved_path,
        "gpu": gpu_obj,
        "a0": a0,
        "measured_profile": _sanitize_json(raw_prof),
    }


# ---------------------------------------------------------------------------
# 2. Zero-GPU Fast Candidate Pruner & Pareto Ranker
# ---------------------------------------------------------------------------


_MIB_TO_MB = (1024.0 ** 2) / 1e6
_SOLVER_CONTROL_CFG_KEYS = frozenset(
    {
        "max_regs_per_thread",
        "allow_split_k",
        "allow_stream_k",
        "allow_warp_spec",
        "epilogue_ops",
        "mla_kv_lora_rank",
        "mla_rope_dim",
        "paged_kv_block_size",
        "kv_dtype",
        "v_head_dim",
        "skew_factor",
        "gated_mlp",
        "routing_counts",
        "weight_dtype",
        "op_kind",
    }
)
_CFG_SELECTOR_ALIASES = {
    "BLOCK_SIZE_M": ("BLOCK_SIZE_M", "BLOCK_M"),
    "BLOCK_M": ("BLOCK_M", "BLOCK_SIZE_M"),
    "BLOCK_SIZE_N": ("BLOCK_SIZE_N", "BLOCK_N"),
    "BLOCK_N": ("BLOCK_N", "BLOCK_SIZE_N"),
    "BLOCK_SIZE_K": ("BLOCK_SIZE_K", "BLOCK_K"),
    "BLOCK_K": ("BLOCK_K", "BLOCK_SIZE_K"),
    "SPLIT_K": ("SPLIT_K", "split_k"),
    "split_k": ("split_k", "SPLIT_K"),
}


def _schedule_matches_selector(sched: Mapping[str, Any], selectors: Mapping[str, Any]) -> bool:
    tc = sched.get("triton_config") if isinstance(sched.get("triton_config"), Mapping) else {}
    for sk, sval in selectors.items():
        aliases = _CFG_SELECTOR_ALIASES.get(sk, (sk,))
        found = False
        matched = False
        for ak in aliases:
            if ak in sched:
                found = True
                matched = sched[ak] == sval or str(sched[ak]).strip().lower() == str(sval).strip().lower()
                break
            if ak in tc:
                found = True
                matched = tc[ak] == sval or str(tc[ak]).strip().lower() == str(sval).strip().lower()
                break
        if not found or not matched:
            return False
    return True


def _extract_schedule_ws_mb(best: Mapping[str, Any]) -> float | None:
    for mib_key in ("stream_k_workspace_mib", "split_k_workspace_mib", "split_kv_workspace_mib"):
        if best.get(mib_key) is not None:
            v_mib = _opt_finite_nonneg(best.get(mib_key))
            if v_mib is None:
                return None
            return v_mib * _MIB_TO_MB
    if best.get("workspace_mb") is not None:
        v_mb = _opt_finite_nonneg(best.get("workspace_mb"))
        if v_mb is None:
            return None
        return v_mb
    for sk_k in ("split_k", "split_kv", "split_row"):
        if best.get(sk_k) is not None:
            sk_num = _opt_finite_nonneg(best.get(sk_k))
            if sk_num is None or sk_num > 1.0:
                return None
    skind = str(best.get("schedule_kind") or "").lower()
    if any(tok in skind for tok in ("split_k", "split_kv", "stream_k", "stream-k")):
        return None
    return 0.0


def _evaluate_schedule_candidate(
    cand: Mapping[str, Any],
    gpu: GPU,
    dtype: str,
    *,
    max_regs_per_thread: int,
    memory_budget_mb: float | None,
) -> dict[str, Any]:
    kind = str(cand.get("kind") or "").strip().lower()
    if kind not in _VALID_SCHEDULE_CANDIDATE_KINDS:
        raise ValueError(f"Unsupported schedule candidate kind={kind!r}; expected one of {sorted(_VALID_SCHEDULE_CANDIDATE_KINDS)}")
    prob = cand.get("problem")
    if not isinstance(prob, Mapping):
        raise ValueError(f"Schedule candidate {cand.get('id')!r} requires a 'problem' dict")
    cfg = cand.get("config") if isinstance(cand.get("config"), Mapping) else {}
    cap = get_arch_capability(gpu)
    b_elem = float(dtype_bytes(dtype))
    cand_max_regs = _strict_int(cfg.get("max_regs_per_thread", max_regs_per_thread), "max_regs_per_thread", min_val=1, max_val=255)
    hw_reg_cap = int(cap.max_regs_per_thread_hw)
    eff_reg_cap = min(cand_max_regs, max_regs_per_thread, hw_reg_cap)
    smem_limit_bytes = int(round(float(cap.max_smem_per_cta_kb) * 1024.0))

    if kind in ("triton_config", "gemm"):
        raw_wd_eval = cfg.get("weight_dtype") if cfg.get("weight_dtype") is not None else prob.get("weight_dtype")
        if raw_wd_eval is not None:
            wd_norm = _dtype_key(raw_wd_eval)
            act_norm = _dtype_key(dtype)
            if wd_norm != act_norm:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNSUPPORTED_MIXED_WEIGHT_DTYPE",
                    "prune_detail": (
                        f"{kind} schedule solver does not model mixed weight_dtype={wd_norm!r} != "
                        f"activation dtype={act_norm!r}; supply homogeneous dtype or evaluate empirically."
                    ),
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "unsupported_mixed_dtype",
                }

    if kind == "triton_config":
        raw_epi_tr = cfg.get("epilogue_ops") if cfg.get("epilogue_ops") is not None else prob.get("epilogue_ops")
        if raw_epi_tr:
            epi_norm = (raw_epi_tr,) if isinstance(raw_epi_tr, str) else tuple(raw_epi_tr)
            if epi_norm:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNSUPPORTED_TRITON_EPILOGUE",
                    "prune_detail": (
                        f"triton_config analytical evaluator does not model epilogue_ops={epi_norm!r}; "
                        "use kind='gemm' schedule solver or evaluate a module candidate."
                    ),
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "unsupported_triton_epilogue",
                }
        bm = _strict_int(cfg.get("BLOCK_M", cfg.get("BLOCK_SIZE_M", 128)), "BLOCK_M", min_val=16)
        bn = _strict_int(cfg.get("BLOCK_N", cfg.get("BLOCK_SIZE_N", 128)), "BLOCK_N", min_val=16)
        bk = _strict_int(cfg.get("BLOCK_K", cfg.get("BLOCK_SIZE_K", 32)), "BLOCK_K", min_val=16)
        nw = _strict_int(cfg.get("num_warps", 4), "num_warps", min_val=1, max_val=32)
        ns = _strict_int(cfg.get("num_stages", 2), "num_stages", min_val=1, max_val=16)
        m_v = _strict_int(prob.get("M", 1024), "problem.M", min_val=1)
        n_v = _strict_int(prob.get("N", 1024), "problem.N", min_val=1)
        k_v = _strict_int(prob.get("K", 1024), "problem.K", min_val=1)
        batch_v = _strict_int(prob.get("batch", 1), "problem.batch", min_val=1)
        split_k = _strict_int(cfg.get("SPLIT_K", cfg.get("split_k", 1)), "split_k", min_val=1, max_val=64)

        if (nw & (nw - 1)) != 0:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_INVALID_TRITON_CONFIG",
                "prune_detail": f"Triton requires a power-of-two num_warps, got num_warps={nw}",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "triton_config",
            }
        for _tn, _tv in (("BLOCK_M", bm), ("BLOCK_N", bn), ("BLOCK_K", bk)):
            if (_tv & (_tv - 1)) != 0:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_INVALID_TRITON_CONFIG",
                    "prune_detail": f"Triton requires power-of-two tile dimensions, got {_tn}={_tv}",
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "triton_config",
                }

        threads = nw * 32
        staged_smem_bytes = int(math.ceil(ns * (bm * bk + bk * bn) * b_elem))
        # FP32 accumulator registers per thread + pipeline overhead
        est_regs = int(math.ceil((bm * bn) / float(threads))) + 24 + 8 * min(ns, 4)
        ws_mb = (float(batch_v) * m_v * n_v * 4.0 * split_k) / 1e6 if split_k > 1 else 0.0
        if staged_smem_bytes > smem_limit_bytes:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_INFEASIBLE_SMEM",
                "prune_detail": f"staged_smem={staged_smem_bytes / 1024.0:.1f} KiB > limit={cap.max_smem_per_cta_kb:.1f} KiB",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "smem_limit",
            }
        if est_regs > eff_reg_cap:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_INFEASIBLE_REGS",
                "prune_detail": f"est_regs={est_regs} > reg_cap={eff_reg_cap}",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "register_limit",
            }
        occ = compute_sm_occupancy(est_regs, threads, float(staged_smem_bytes), gpu)
        res_ctas_raw = occ.get("resident_ctas_per_sm")
        if res_ctas_raw is None:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_UNSUPPORTED_OCCUPANCY_BACKEND",
                "prune_detail": f"Occupancy model unsupported for device/arch ({gpu.name}/{gpu.arch})",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "occupancy_unsupported",
            }
        res_ctas = int(res_ctas_raw)
        if res_ctas < 1:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_ZERO_RESIDENT_CTAS",
                "prune_detail": f"0 resident CTAs/SM (regs={est_regs}, smem={staged_smem_bytes / 1024.0:.1f} KiB, threads={threads})",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "occupancy_zero",
            }
        if memory_budget_mb is not None and ws_mb > memory_budget_mb:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_EXCEEDS_MEMORY_BUDGET",
                "prune_detail": f"split_k workspace={ws_mb:.2f} MB > budget={memory_budget_mb:.2f} MB",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "memory_budget",
            }
        # Wave-quantized effective latency estimate (compute vs HBM with tail-wave factor)
        n_ctas = batch_v * math.ceil(m_v / bm) * math.ceil(n_v / bn) * split_k
        sm_count = max(1, int(gpu.sm_count or 1))
        cap_wave = max(1, sm_count * res_ctas)
        n_waves = math.ceil(n_ctas / cap_wave)
        wave_eff = float(n_ctas) / float(n_waves * cap_wave)
        total_flops = 2.0 * float(batch_v) * m_v * n_v * k_v
        # Split-K workspace partials are written by split-K CTAs AND read back by the reduction stage (>= 2x workspace traffic).
        total_bytes = float(batch_v) * (m_v * k_v + k_v * n_v + m_v * n_v) * b_elem + 2.0 * ws_mb * 1e6
        is_fp32_tr = str(dtype).lower() in ("fp32", "float32")
        peak_f = float(gpu.F_fp32) if (is_fp32_tr and gpu.F_fp32 is not None) else (float(gpu.F) / 2.0 if is_fp32_tr else float(gpu.F))
        t_comp_us = (total_flops / max(peak_f, 1.0)) * 1e6
        t_mem_us = (total_bytes / max(float(gpu.BW), 1.0)) * 1e6
        base_us = max(t_comp_us, t_mem_us)
        eff_us = (base_us / max(wave_eff, 0.05)) + float(gpu.tau_graph) * 1e6
        binding = "compute" if t_comp_us >= t_mem_us else "memory"
        return {
            "feasible": True,
            "prune_reason": None,
            "prune_detail": None,
            "est_latency_us": eff_us,
            "est_mem_mb": ws_mb,
            "binding": binding,
            "metrics": {
                "staged_smem_kb": round(staged_smem_bytes / 1024.0, 2),
                "est_regs_per_thread": est_regs,
                "occupancy_pct": round(float(occ["occupancy_pct"]), 2),
                "resident_ctas_per_sm": int(occ["resident_ctas_per_sm"]),
                "wave_efficiency": round(wave_eff, 4),
                "n_ctas": n_ctas,
            },
        }

    selectors = {str(k): v for k, v in cfg.items() if str(k) not in _SOLVER_CONTROL_CFG_KEYS}
    solver_top_k = 10000 if (selectors or memory_budget_mb is not None) else 1

    if kind == "gemm":
        for req_dim in ("M", "N", "K"):
            if req_dim not in prob:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_INVALID_SCHEDULE_SPEC",
                    "prune_detail": f"GEMM schedule missing required problem.{req_dim}",
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "invalid_spec",
                }
        rep = solve_gemm_schedule(
            _strict_int(prob["M"], "problem.M", min_val=1),
            _strict_int(prob["N"], "problem.N", min_val=1),
            _strict_int(prob["K"], "problem.K", min_val=1),
            batch=_strict_int(prob.get("batch", 1), "problem.batch", min_val=1),
            dtype=dtype,
            device=gpu,
            epilogue_ops=cfg.get("epilogue_ops", prob.get("epilogue_ops", ())),
            top_k=solver_top_k,
            allow_split_k=_strict_bool(cfg.get("allow_split_k", True), "config.allow_split_k"),
            allow_stream_k=_strict_bool(cfg.get("allow_stream_k", True), "config.allow_stream_k"),
            allow_warp_spec=_strict_bool(cfg.get("allow_warp_spec", True), "config.allow_warp_spec"),
            max_regs_per_thread=eff_reg_cap,
        )
    elif kind == "attention":
        raw_vhd_e = cfg.get("v_head_dim")
        if raw_vhd_e is None:
            raw_vhd_e = prob.get("v_head_dim")
        raw_kvd_e = cfg.get("kv_dtype")
        if raw_kvd_e is None:
            raw_kvd_e = prob.get("kv_dtype")
        raw_mla_r_e = cfg.get("mla_kv_lora_rank")
        if raw_mla_r_e is None:
            raw_mla_r_e = prob.get("mla_kv_lora_rank")
        raw_mla_rope_e = cfg.get("mla_rope_dim")
        if raw_mla_rope_e is None:
            raw_mla_rope_e = prob.get("mla_rope_dim", 64)
        raw_paged_e = cfg.get("paged_kv_block_size")
        if raw_paged_e is None:
            raw_paged_e = prob.get("paged_kv_block_size")
        rep = solve_attention_schedule(
            batch=_strict_int(prob.get("batch", 1), "problem.batch", min_val=1),
            num_q_heads=_strict_int(prob.get("num_q_heads", 32), "problem.num_q_heads", min_val=1),
            num_kv_heads=prob.get("num_kv_heads"),
            q_len=_strict_int(prob.get("q_len", 128), "problem.q_len", min_val=1),
            kv_len=_strict_int(prob.get("kv_len", 128), "problem.kv_len", min_val=1),
            head_dim=_strict_int(prob.get("head_dim", 128), "problem.head_dim", min_val=1),
            v_head_dim=raw_vhd_e,
            causal=_strict_bool(prob.get("causal", True), "problem.causal"),
            dtype=dtype,
            kv_dtype=raw_kvd_e,
            device=gpu,
            mla_kv_lora_rank=raw_mla_r_e,
            mla_rope_dim=_strict_int(raw_mla_rope_e, "mla_rope_dim", min_val=1),
            paged_kv_block_size=raw_paged_e,
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    elif kind == "reduction":
        raw_opk_c = cfg.get("op_kind")
        raw_opk_p = prob.get("op_kind")
        if (
            raw_opk_c is not None
            and raw_opk_p is not None
            and str(raw_opk_c).strip().lower() != str(raw_opk_p).strip().lower()
        ):
            raise ValueError(
                f"Conflicting reduction op_kind: problem.op_kind={raw_opk_p!r} != config.op_kind={raw_opk_c!r}"
            )
        eff_opk = raw_opk_c if raw_opk_c is not None else (raw_opk_p if raw_opk_p is not None else "rmsnorm")
        rep = solve_fused_reduction_schedule(
            num_rows=_strict_int(prob.get("num_rows", 256), "problem.num_rows", min_val=1),
            hidden_dim=_strict_int(prob.get("hidden_dim", 1024), "problem.hidden_dim", min_val=1),
            op_kind=str(eff_opk),
            dtype=dtype,
            device=gpu,
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    else:  # moe
        rep = solve_moe_grouped_gemm_schedule(
            num_experts=_strict_int(prob.get("num_experts", 8), "problem.num_experts", min_val=1),
            total_tokens=_strict_int(prob.get("total_tokens", 128), "problem.total_tokens", min_val=1),
            top_k_experts=_strict_int(prob.get("top_k_experts", 2), "problem.top_k_experts", min_val=1),
            hidden_dim=_strict_int(prob.get("hidden_dim", 1024), "problem.hidden_dim", min_val=1),
            ffn_dim=_strict_int(prob.get("ffn_dim", 2048), "problem.ffn_dim", min_val=1),
            routing_counts=cfg.get("routing_counts", prob.get("routing_counts")),
            skew_factor=float(cfg.get("skew_factor", prob.get("skew_factor", 1.0))),
            gated_mlp=_strict_bool(cfg.get("gated_mlp", prob.get("gated_mlp", True)), "gated_mlp"),
            dtype=dtype,
            weight_dtype=cfg.get("weight_dtype", prob.get("weight_dtype")),
            device=gpu,
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )

    pool: list[Mapping[str, Any]] = []
    seen_pool_keys: set[str] = set()
    for s_list in (
        [rep.get("best_schedule")] if isinstance(rep.get("best_schedule"), Mapping) else [],
        rep.get("top_candidates") or [],
        rep.get("alternatives") or [],
    ):
        if isinstance(s_list, list):
            for s_item in s_list:
                if isinstance(s_item, Mapping):
                    s_key = json.dumps(_sanitize_json(dict(s_item)), sort_keys=True)
                    if s_key not in seen_pool_keys:
                        seen_pool_keys.add(s_key)
                        pool.append(s_item)

    if selectors:
        matched_pool = [cand_s for cand_s in pool if _schedule_matches_selector(cand_s, selectors)]
        if not matched_pool:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_UNMATCHED_OR_INFEASIBLE_CONFIG",
                "prune_detail": f"No feasible {kind} schedule matches config={selectors} under reg_cap={eff_reg_cap}",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "infeasible",
            }
    else:
        matched_pool = pool
        if not matched_pool:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_NO_FEASIBLE_SCHEDULE",
                "prune_detail": f"0 feasible schedules for {kind} under reg_cap={eff_reg_cap}",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "infeasible",
            }

    best: Mapping[str, Any] | None = None
    if memory_budget_mb is not None:
        first_over_budget: tuple[Mapping[str, Any], float, float] | None = None
        first_unknown_mem: tuple[Mapping[str, Any], float] | None = None
        for cand_s in matched_pool:
            cand_est = _opt_finite_nonneg(cand_s.get("est_effective_us"))
            if cand_est is None or cand_est <= 0.0:
                continue
            cand_ws = _extract_schedule_ws_mb(cand_s)
            if cand_ws is not None and cand_ws <= memory_budget_mb:
                best = cand_s
                break
            if cand_ws is not None and first_over_budget is None:
                first_over_budget = (cand_s, cand_est, cand_ws)
            elif cand_ws is None and first_unknown_mem is None:
                first_unknown_mem = (cand_s, cand_est)
        if best is None:
            if first_over_budget is not None and first_unknown_mem is not None:
                _, ov_est, ov_ws = first_over_budget
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNKNOWN_MEMORY",
                    "prune_detail": (
                        f"Some matching schedules exceeded budget ({ov_ws:.2f} MB > {memory_budget_mb:.2f} MB) "
                        f"and others had unknown workspace footprint; cannot verify memory_budget_mb={memory_budget_mb:.2f} MB"
                    ),
                    "est_latency_us": ov_est,
                    "est_mem_mb": None,
                    "binding": "memory_budget",
                }
            if first_over_budget is not None:
                _, ov_est, ov_ws = first_over_budget
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_EXCEEDS_MEMORY_BUDGET",
                    "prune_detail": f"workspace={ov_ws:.2f} MB > budget={memory_budget_mb:.2f} MB across all matching schedules",
                    "est_latency_us": ov_est,
                    "est_mem_mb": ov_ws,
                    "binding": "memory_budget",
                }
            if first_unknown_mem is not None:
                _, uk_est = first_unknown_mem
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNKNOWN_MEMORY",
                    "prune_detail": f"Schedule workspace footprint is unknown; cannot verify memory_budget_mb={memory_budget_mb:.2f} MB",
                    "est_latency_us": uk_est,
                    "est_mem_mb": None,
                    "binding": "memory_budget",
                }
            best = matched_pool[0]
    else:
        best = matched_pool[0]

    est_us = _opt_finite_nonneg(best.get("est_effective_us"))
    ws_mb = _extract_schedule_ws_mb(best)
    if est_us is None or est_us <= 0.0:
        return {
            "feasible": False,
            "prune_reason": "PRUNED_NONFINITE_ESTIMATE",
            "prune_detail": "Solver returned missing or non-positive est_effective_us",
            "est_latency_us": None,
            "est_mem_mb": ws_mb,
            "binding": "unknown",
        }
    return {
        "feasible": True,
        "prune_reason": None,
        "prune_detail": None,
        "est_latency_us": est_us,
        "est_mem_mb": ws_mb,
        "binding": _normalize_bound_label(best.get("binding")),
        "metrics": {
            "schedule_kind": best.get("schedule_kind"),
            "occupancy_pct": best.get("occupancy_pct"),
            "staged_smem_kb": best.get("staged_smem_kb"),
            "est_regs_per_thread": best.get("est_regs_per_thread"),
        },
    }


def _pareto_nondominated_ids(
    items: Sequence[Mapping[str, Any]],
    *,
    lat_key: str = "calibrated_latency_us",
    mem_key: str = "est_mem_mb",
) -> set[str]:
    """Compute strict 2D Pareto frontier minimizing `(latency_us, mem_mb)` within compatible memory domains."""
    valid: list[tuple[str, float, float | None, str]] = []
    for it in items:
        lat = _opt_finite_nonneg(it.get(lat_key))
        mem = _opt_finite_nonneg(it.get(mem_key))
        dom = str(it.get("mem_domain") or "default")
        if lat is not None and lat > 0.0:
            valid.append((str(it["id"]), lat, mem, dom))
    frontier: set[str] = set()
    for cid, lat_a, mem_a, dom_a in valid:
        dominated = False
        if mem_a is not None:
            for oid, lat_b, mem_b, dom_b in valid:
                if oid == cid or dom_b != dom_a:
                    continue
                if mem_b is None:
                    # Unknown-memory peer with lat_b < lat_a (or lat_b == lat_a when mem_a > 0) could have strictly
                    # lower memory under non-negative memory completion. When mem_a == 0 and lat_b == lat_a, no
                    # non-negative mem_b can satisfy mem_b < mem_a, so A remains provably non-dominated.
                    if lat_b < lat_a or (lat_b == lat_a and mem_a > 0.0):
                        dominated = True
                        break
                elif (lat_b <= lat_a and mem_b <= mem_a) and (lat_b < lat_a or mem_b < mem_a):
                    dominated = True
                    break
        else:
            # With unknown memory, Pareto optimality in (latency, memory) is only provable if strictly
            # faster than every peer in the same memory domain; slower/tied peers cannot be certified.
            for oid, lat_b, _mem_b, dom_b in valid:
                if oid == cid or dom_b != dom_a:
                    continue
                if lat_b <= lat_a:
                    dominated = True
                    break
        if not dominated:
            frontier.add(cid)
    return frontier


def _pareto_provably_dominated_ids(
    items: Sequence[Mapping[str, Any]],
    *,
    lat_key: str = "calibrated_latency_us",
    mem_key: str = "est_mem_mb",
) -> set[str]:
    """Return candidate IDs that are strictly Pareto-dominated under EVERY non-negative memory completion.

    Unlike `_pareto_nondominated_ids` (which certifies provable optimality), this returns ONLY
    candidates guaranteed to be strictly dominated regardless of unknown `est_mem_mb=None` values,
    so pruning never eliminates an entire tied/unknown-memory candidate pool.
    """
    valid: list[tuple[str, float, float | None, str]] = []
    for it in items:
        lat = _opt_finite_nonneg(it.get(lat_key))
        mem = _opt_finite_nonneg(it.get(mem_key))
        dom = str(it.get("mem_domain") or "default")
        if lat is not None and lat > 0.0:
            valid.append((str(it["id"]), lat, mem, dom))
    dominated_ids: set[str] = set()
    for cid, lat_a, mem_a, dom_a in valid:
        for oid, lat_b, mem_b, dom_b in valid:
            if oid == cid or dom_b != dom_a:
                continue
            if mem_a is not None and mem_b is not None:
                if (lat_b <= lat_a and mem_b <= mem_a) and (lat_b < lat_a or mem_b < mem_a):
                    dominated_ids.add(cid)
                    break
            elif mem_a is None and mem_b is not None and mem_b == 0.0 and lat_b < lat_a:
                # Since mem_a >= 0 under every physical completion, (lat_b < lat_a, mem_b == 0) strictly dominates A.
                dominated_ids.add(cid)
                break
    return dominated_ids


def _schedule_workload_signature_check(
    baseline: nn.Module | Mapping[str, Any],
    raw_cand: Mapping[str, Any],
    *,
    base_w_gflop: float | None,
    base_q_mb: float | None,
    base_ops: float | None,
    dtype: str,
) -> str | None:
    """Verify a schedule candidate binds to the baseline problem/workload unless `standalone_kernel=True`."""
    if raw_cand.get("standalone_kernel") is True:
        return None
    kind = str(raw_cand.get("kind") or "").strip().lower()
    prob = raw_cand.get("problem")
    if not isinstance(prob, Mapping):
        return None
    def _wl_family(k_s: str) -> str:
        return "gemm" if k_s in ("gemm", "triton_config") else k_s

    base_has_op_kind = False
    if isinstance(baseline, Mapping) and isinstance(baseline.get("problem"), Mapping):
        b_kind = str(baseline.get("kind") or "").strip().lower()
        if b_kind and kind and _wl_family(b_kind) != _wl_family(kind):
            return f"Schedule kind={kind!r} differs from baseline kind={b_kind!r}"
        b_prob = baseline["problem"]
        b_cfg = baseline.get("config") if isinstance(baseline.get("config"), Mapping) else {}
        c_cfg = raw_cand.get("config") if isinstance(raw_cand.get("config"), Mapping) else {}
        eff_kind = _wl_family(kind or b_kind)
        req_dims_by_family: dict[str, tuple[str, ...]] = {
            "gemm": ("M", "N", "K"),
            "attention": ("num_q_heads", "q_len", "kv_len", "head_dim"),
            "reduction": ("num_rows", "hidden_dim"),
            "moe": ("num_experts", "total_tokens", "top_k_experts", "hidden_dim", "ffn_dim"),
        }
        req_dims = req_dims_by_family.get(eff_kind, ())
        b_has_all_req = bool(req_dims and all(b_prob.get(dk) is not None for dk in req_dims))
        apply_b_dflts = bool(b_kind and (b_has_all_req or base_w_gflop is None))
        apply_b_sem_dflts = bool(apply_b_dflts or b_has_all_req)
        if eff_kind == "reduction" and (
            b_prob.get("op_kind") is not None or b_cfg.get("op_kind") is not None or apply_b_sem_dflts
        ):
            base_has_op_kind = True
        shape_keys = (
            "batch", "M", "N", "K", "num_q_heads", "num_kv_heads", "q_len", "kv_len",
            "head_dim", "num_rows", "hidden_dim", "num_experts",
            "total_tokens", "top_k_experts", "ffn_dim",
        )
        family_shape_defaults: dict[str, dict[str, Any]] = {
            "triton_config": {"batch": 1, "M": 1024, "N": 1024, "K": 1024},
            "gemm": {"batch": 1},
            "attention": {"batch": 1, "num_q_heads": 32, "q_len": 128, "kv_len": 128, "head_dim": 128},
            "reduction": {"num_rows": 256, "hidden_dim": 1024},
            "moe": {"num_experts": 8, "total_tokens": 128, "top_k_experts": 2, "hidden_dim": 1024, "ffn_dim": 2048},
        }
        b_fam_dflts = family_shape_defaults.get(b_kind or eff_kind, {}) if apply_b_sem_dflts else {}
        c_fam_dflts = family_shape_defaults.get(kind or eff_kind, family_shape_defaults.get(eff_kind, {}))
        for sk in shape_keys:
            b_val = b_prob.get(sk)
            if b_val is None and sk in b_fam_dflts:
                b_val = b_fam_dflts[sk]
            if b_val is None and sk == "num_kv_heads" and eff_kind == "attention" and apply_b_sem_dflts:
                b_val = b_prob.get("num_q_heads", b_fam_dflts.get("num_q_heads"))
            c_val = prob.get(sk)
            if c_val is None and sk in c_fam_dflts:
                c_val = c_fam_dflts[sk]
            if c_val is None and sk == "num_kv_heads" and eff_kind == "attention":
                c_val = prob.get("num_q_heads", c_fam_dflts.get("num_q_heads"))
            if b_val is not None and b_val != c_val:
                return f"Schedule problem.{sk}={c_val!r} differs from baseline problem.{sk}={b_val!r}"
            if apply_b_sem_dflts and c_val is not None and b_val != c_val:
                return f"Schedule problem.{sk}={c_val!r} differs from baseline problem.{sk}={b_val!r}"
        norm_dt_dflt = _dtype_key(dtype)
        b_eff_hd = b_prob.get("head_dim")
        if b_eff_hd is None and apply_b_sem_dflts:
            b_eff_hd = b_fam_dflts.get("head_dim")
        c_eff_hd = prob.get("head_dim")
        if c_eff_hd is None:
            c_eff_hd = c_fam_dflts.get("head_dim")
        semantic_defaults: dict[str, Any] = {
            "op_kind": "rmsnorm" if eff_kind == "reduction" else None,
            "causal": True if eff_kind == "attention" else None,
            "v_head_dim": b_eff_hd if eff_kind == "attention" else None,
            "kv_dtype": norm_dt_dflt if eff_kind == "attention" else None,
            "weight_dtype": norm_dt_dflt if eff_kind in ("gemm", "moe") else None,
            "gated_mlp": True if eff_kind == "moe" else None,
            "routing_counts": None,
            "skew_factor": 1.0 if eff_kind == "moe" else None,
            "epilogue_ops": () if eff_kind == "gemm" else None,
            "mla_kv_lora_rank": None,
            "mla_rope_dim": 64 if eff_kind == "attention" else None,
            "paged_kv_block_size": None,
        }
        for sem_k, dflt in semantic_defaults.items():
            b_dflt = c_eff_hd if (sem_k == "v_head_dim" and eff_kind == "attention" and dflt is None) else dflt
            c_dflt = c_eff_hd if (sem_k == "v_head_dim" and eff_kind == "attention") else dflt
            if sem_k == "causal":
                b_sem = b_prob.get(sem_k)
                c_sem = prob.get(sem_k)
            else:
                if (
                    sem_k == "op_kind"
                    and c_cfg.get("op_kind") is not None
                    and prob.get("op_kind") is not None
                    and str(c_cfg.get("op_kind")).strip().lower() != str(prob.get("op_kind")).strip().lower()
                ):
                    raise ValueError(
                        f"Conflicting reduction op_kind: problem.op_kind={prob.get('op_kind')!r} != config.op_kind={c_cfg.get('op_kind')!r}"
                    )
                if (
                    sem_k == "op_kind"
                    and b_cfg.get("op_kind") is not None
                    and b_prob.get("op_kind") is not None
                    and str(b_cfg.get("op_kind")).strip().lower() != str(b_prob.get("op_kind")).strip().lower()
                ):
                    raise ValueError(
                        f"Conflicting baseline reduction op_kind: problem.op_kind={b_prob.get('op_kind')!r} != config.op_kind={b_cfg.get('op_kind')!r}"
                    )
                b_sem = b_cfg.get(sem_k)
                if b_sem is None:
                    b_sem = b_prob.get(sem_k)
                c_sem = c_cfg.get(sem_k)
                if c_sem is None:
                    c_sem = prob.get(sem_k)
            if b_sem is None and apply_b_sem_dflts:
                b_sem = b_dflt
            if c_sem is None:
                c_sem = c_dflt
            if sem_k == "epilogue_ops":
                b_sem = tuple(b_sem) if b_sem is not None else None
                c_sem = tuple(c_sem) if c_sem is not None else None
            elif sem_k == "routing_counts":
                b_sem = list(b_sem) if b_sem is not None else None
                c_sem = list(c_sem) if c_sem is not None else None
            elif sem_k == "op_kind":
                b_sem = str(b_sem).strip().lower() if b_sem is not None else None
                c_sem = str(c_sem).strip().lower() if c_sem is not None else None
            elif sem_k in ("kv_dtype", "weight_dtype"):
                b_sem = _dtype_key(b_sem) if b_sem is not None else None
                c_sem = _dtype_key(c_sem) if c_sem is not None else None
            if b_sem is not None and b_sem != c_sem:
                return f"Schedule workload semantic field {sem_k}={c_sem!r} differs from baseline {sem_k}={b_sem!r}"
            if apply_b_sem_dflts and c_sem is not None and b_sem != c_sem:
                return f"Schedule workload semantic field {sem_k}={c_sem!r} differs from baseline {sem_k}={b_sem!r}"
        if req_dims and all(
            b_prob.get(dk) is not None and (prob.get(dk) is not None or dk in c_fam_dflts)
            for dk in req_dims
        ):
            return None

    cand_w: float | None = None
    cand_q: float | None = None
    b_elem = float(dtype_bytes(dtype))
    raw_batch = prob.get("batch", 1)
    if raw_batch is None:
        batch_v = 1.0
    else:
        batch_opt = _opt_finite_nonneg(raw_batch)
        if batch_opt is None or batch_opt <= 0.0:
            raise ValueError(f"Schedule problem.batch must be a positive finite number, got {raw_batch!r}")
        batch_v = float(batch_opt)
    if kind in ("gemm", "triton_config"):
        cfg = raw_cand.get("config") if isinstance(raw_cand.get("config"), Mapping) else {}
        raw_epi = cfg.get("epilogue_ops") if cfg.get("epilogue_ops") is not None else prob.get("epilogue_ops")
        if raw_epi:
            return f"Schedule specifies epilogue_ops={raw_epi!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_wd = cfg.get("weight_dtype") if cfg.get("weight_dtype") is not None else prob.get("weight_dtype")
        if raw_wd is not None and _dtype_key(str(raw_wd)) != _dtype_key(str(dtype)):
            return f"Schedule specifies weight_dtype={raw_wd!r} != {dtype!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        m_v = _opt_finite_nonneg(prob.get("M", 1024 if kind == "triton_config" else None))
        n_v = _opt_finite_nonneg(prob.get("N", 1024 if kind == "triton_config" else None))
        k_v = _opt_finite_nonneg(prob.get("K", 1024 if kind == "triton_config" else None))
        if m_v and n_v and k_v:
            cand_w = 2.0 * batch_v * m_v * n_v * k_v / 1e9
    elif kind == "attention":
        qh = _opt_finite_nonneg(prob.get("num_q_heads", 32))
        ql = _opt_finite_nonneg(prob.get("q_len", 128))
        kvl = _opt_finite_nonneg(prob.get("kv_len", 128))
        hd = _opt_finite_nonneg(prob.get("head_dim", 128))
        cfg = raw_cand.get("config") if isinstance(raw_cand.get("config"), Mapping) else {}
        raw_kvh = prob.get("num_kv_heads")
        if raw_kvh is not None:
            kvh_v = _opt_finite_nonneg(raw_kvh)
            if kvh_v is None or kvh_v <= 0.0:
                raise ValueError(f"Attention num_kv_heads must be a positive finite number, got {raw_kvh!r}")
            if qh is not None and kvh_v != qh:
                return f"Attention schedule specifies GQA/MQA num_kv_heads={raw_kvh!r} != num_q_heads={qh!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_mla = cfg.get("mla_kv_lora_rank") if cfg.get("mla_kv_lora_rank") is not None else prob.get("mla_kv_lora_rank")
        if raw_mla is not None:
            return f"Attention schedule specifies mla_kv_lora_rank={raw_mla!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_kvd = cfg.get("kv_dtype") if cfg.get("kv_dtype") is not None else prob.get("kv_dtype")
        if raw_kvd is not None and _dtype_key(str(raw_kvd)) != _dtype_key(str(dtype)):
            return f"Attention schedule specifies kv_dtype={raw_kvd!r} != {dtype!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_pg = cfg.get("paged_kv_block_size") if cfg.get("paged_kv_block_size") is not None else prob.get("paged_kv_block_size")
        if raw_pg is not None:
            return f"Attention schedule specifies paged_kv_block_size={raw_pg!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_vhd = cfg.get("v_head_dim")
        if raw_vhd is None:
            raw_vhd = prob.get("v_head_dim")
        if raw_vhd is not None:
            vhd = _opt_finite_nonneg(raw_vhd)
            if vhd is None or vhd <= 0.0:
                raise ValueError(f"Attention v_head_dim must be a positive finite number, got {raw_vhd!r}")
            if hd is not None and vhd != hd:
                return f"Attention schedule specifies asymmetric v_head_dim={raw_vhd!r} != head_dim={hd!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        else:
            vhd = hd
        causal_raw = prob.get("causal", True)
        causal_b = bool(causal_raw) if isinstance(causal_raw, bool) else True
        if qh and ql and kvl and hd and vhd:
            active_pairs, _ = _exact_causal_active_pairs(max(1, int(round(ql))), max(1, int(round(kvl))), causal_b)
            # QK^T: [Nq, Dqk]@[Dqk, Nkv] => 2*hd per active (i,j) pair; P@V: scalar P_ij * V_j[Dv] => 2*vhd per active pair (standard 4*B*H*N^2*D for full attn)
            cand_w = (2.0 * hd + 2.0 * vhd) * batch_v * qh * float(active_pairs) / 1e9
            cand_q = b_elem * batch_v * qh * (2.0 * ql * hd + 2.0 * kvl * hd) / 1e6
    elif kind == "moe":
        tt = _opt_finite_nonneg(prob.get("total_tokens", 128))
        tk = _opt_finite_nonneg(prob.get("top_k_experts", 2))
        hdim = _opt_finite_nonneg(prob.get("hidden_dim", 1024))
        fdim = _opt_finite_nonneg(prob.get("ffn_dim", 2048))
        cfg = raw_cand.get("config") if isinstance(raw_cand.get("config"), Mapping) else {}
        raw_wd = cfg.get("weight_dtype") if cfg.get("weight_dtype") is not None else prob.get("weight_dtype")
        if raw_wd is not None and _dtype_key(str(raw_wd)) != _dtype_key(str(dtype)):
            return f"MoE schedule specifies weight_dtype={raw_wd!r} != {dtype!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_rc = cfg.get("routing_counts") if cfg.get("routing_counts") is not None else prob.get("routing_counts")
        if raw_rc is not None:
            return "MoE schedule specifies custom routing_counts without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_sk = cfg.get("skew_factor") if cfg.get("skew_factor") is not None else prob.get("skew_factor")
        if raw_sk is not None:
            sk_v = _opt_finite_nonneg(raw_sk)
            if sk_v is not None and abs(sk_v - 1.0) > 1e-9:
                return f"MoE schedule specifies skew_factor={raw_sk!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_gated = cfg.get("gated_mlp")
        if raw_gated is None:
            raw_gated = prob.get("gated_mlp")
        gated = True if raw_gated is None else bool(raw_gated)
        if tt and tk and hdim and fdim:
            cand_w = 2.0 * tt * tk * hdim * fdim * (3.0 if gated else 2.0) / 1e9
    elif kind == "reduction":
        cfg = raw_cand.get("config") if isinstance(raw_cand.get("config"), Mapping) else {}
        if (
            cfg.get("op_kind") is not None
            and prob.get("op_kind") is not None
            and str(cfg.get("op_kind")).strip().lower() != str(prob.get("op_kind")).strip().lower()
        ):
            raise ValueError(
                f"Conflicting reduction op_kind: problem.op_kind={prob.get('op_kind')!r} != config.op_kind={cfg.get('op_kind')!r}"
            )
        raw_opk = cfg.get("op_kind") if cfg.get("op_kind") is not None else prob.get("op_kind")
        if not base_has_op_kind:
            eff_opk_lbl = raw_opk if raw_opk is not None else "rmsnorm (default)"
            return (
                f"Reduction schedule binds op_kind={eff_opk_lbl!r} without a structured baseline problem.op_kind; "
                "supply baseline problem dict with op_kind or set standalone_kernel=True"
            )
        nr = _opt_finite_nonneg(prob.get("num_rows", 256))
        hdim = _opt_finite_nonneg(prob.get("hidden_dim", 1024))
        if nr and hdim:
            cand_q = 2.0 * b_elem * nr * hdim / 1e6

    per_op_scale = max(1.0, float(base_ops)) if (base_ops is not None and base_ops > 0.0) else 1.0
    # For single-op or op-count-unspecified unstructured baselines (n_ops <= 1), enforce a tight
    # lower bound (0.80) so half-FLOP semantic mismatches (e.g. causal=True vs non-causal attention)
    # cannot pass; multi-op baselines (n_ops > 1) keep the per-op scaled floor for single-kernel candidates.
    min_ratio = 0.80 if (base_ops is None or base_ops <= 1.0) else (0.05 / per_op_scale)
    max_ratio = 1.25
    if cand_w is not None:
        if base_w_gflop is None:
            return "Baseline mapping lacks problem/W_GFLOP workload signature to bind compute schedule; supply baseline problem/W_GFLOP or set standalone_kernel=True"
        if base_w_gflop > 0.0:
            ratio = cand_w / base_w_gflop
            if ratio < min_ratio or ratio > max_ratio:
                return f"Schedule FLOPs ({cand_w:.4g} GFLOP) deviate from baseline ({base_w_gflop:.4g} GFLOP across {int(per_op_scale)} ops); set standalone_kernel=True to bypass"
        elif cand_w > 1e-3:
            return f"Compute schedule ({cand_w:.4g} GFLOP) does not match zero-FLOP baseline"
    if kind == "attention" and cand_q is not None:
        if base_q_mb is None:
            return "Baseline mapping lacks problem/Q_MB workload signature to bind attention schedule; supply baseline problem/Q_MB or set standalone_kernel=True"
        if base_q_mb > 0.0:
            if cand_q > base_q_mb * max_ratio:
                return f"Attention minimum HBM traffic ({cand_q:.4g} MB) exceeds baseline ({base_q_mb:.4g} MB); set standalone_kernel=True to bypass"
        elif cand_q > 0.0:
            return f"Attention schedule ({cand_q:.4g} MB) does not match zero-traffic baseline"
    if kind == "reduction" and cand_q is not None:
        if base_q_mb is None:
            return "Baseline mapping lacks problem/Q_MB workload signature to bind reduction schedule; supply baseline problem/Q_MB or set standalone_kernel=True"
        if base_q_mb > 0.0:
            ratio_q = cand_q / base_q_mb
            if ratio_q < min_ratio or ratio_q > max_ratio:
                return f"Reduction traffic ({cand_q:.4g} MB) deviates from baseline ({base_q_mb:.4g} MB); set standalone_kernel=True to bypass"
        elif cand_q > 0.0:
            return f"Reduction schedule ({cand_q:.4g} MB) does not match zero-traffic baseline"
    return None


def prune_and_rank_candidates(
    baseline: nn.Module | Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    example_input: Any = None,
    gpu: GPU | str | Path = "rtx5090_measured",
    dtype: str = "bf16",
    eval_mode: bool = True,
    top_k: int = 5,
    min_expected_speedup_x: float = 1.0,
    memory_budget_mb: float | None = None,
    max_regs_per_thread: int = 128,
    reject_non_bottleneck_only: bool = True,
    prune_pareto_dominated: bool = False,
    online_calibrator: OnlineResidualCalibrator | None = None,
    failure_blacklist: Sequence[Mapping[str, Any]] | None = None,
    expected_workload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-GPU millisecond pruner & ranker for module rewrites and kernel schedule candidates."""
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be a sequence of candidate dicts")
    top_k = _strict_int(top_k, "top_k", min_val=1, max_val=200)
    max_regs_per_thread = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
    min_sp = _finite_pos(min_expected_speedup_x, "min_expected_speedup_x")
    if memory_budget_mb is not None:
        memory_budget_mb = _finite_pos(memory_budget_mb, "memory_budget_mb")
    _parse_dtype(dtype)
    gpu_obj = _resolve_gpu_device(gpu)

    # 1. Baseline zero-GPU analysis
    if isinstance(baseline, Mapping):
        base_est_us = _opt_finite_nonneg(baseline.get("est_latency_us"))
        if base_est_us is not None and base_est_us <= 0.0:
            base_est_us = None
        if base_est_us is None:
            base_est_us = _extract_primary_est_us(baseline, eval_mode=eval_mode)
        if base_est_us is None or base_est_us <= 0.0:
            raise ValueError("baseline mapping must include a positive modeled latency estimate (e.g. T_stage_fwd_us or T_stage_train_us)")
        base_w = _opt_finite_nonneg(baseline.get("W_GFLOP"))
        base_q = _opt_finite_nonneg(baseline.get("Q_MB"))
        base_ops = _opt_finite_nonneg(baseline.get("n_ops"))
        base_bound = _normalize_bound_label(baseline.get("binding") or baseline.get("bound"))
        base_mem = _extract_peak_mem_mb(baseline)
    elif isinstance(baseline, nn.Module):
        if example_input is None:
            raise ValueError("example_input is required when baseline is an nn.Module")
        base_an = analyze(baseline, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
        base_est_us = _extract_primary_est_us(base_an, eval_mode=eval_mode)
        if base_est_us is None or base_est_us <= 0.0:
            raise ValueError("baseline module analysis did not produce a positive latency estimate")
        base_w = _opt_finite_nonneg(base_an.get("W_GFLOP"))
        base_q = _opt_finite_nonneg(base_an.get("Q_MB"))
        base_ops = _opt_finite_nonneg(base_an.get("n_ops"))
        base_bound = _normalize_bound_label(base_an.get("binding") or base_an.get("bound"))
        base_mem = _extract_peak_mem_mb(base_an)
        if base_mem is None:
            base_mem = _estimate_module_peak_mem_mb(baseline, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
    else:
        raise TypeError(f"baseline must be nn.Module or analysis dict, got {type(baseline).__name__}")

    base_cal_us = (
        online_calibrator.predict_us(base_est_us)
        if (online_calibrator and base_est_us is not None and base_est_us > 0.0)
        else base_est_us
    )
    bl_sigs: dict[str, str] = {}
    bl_tag_rules: list[tuple[frozenset[str], str, str | None]] = []
    bl_id_rules: list[tuple[str, str, str | None]] = []
    norm_prune_dt = _dtype_key(dtype)
    for b_entry in (failure_blacklist or ()):
        if not isinstance(b_entry, Mapping):
            continue
        reason_s = str(b_entry.get("reason") or "prior_failure")
        entry_dt_raw = b_entry.get("dtype")
        entry_dt = _dtype_key(entry_dt_raw) if (isinstance(entry_dt_raw, str) and entry_dt_raw.strip()) else None
        if b_entry.get("pattern_sig"):
            bl_sigs[str(b_entry["pattern_sig"])] = reason_s
        if b_entry.get("match_by_id") is True and isinstance(b_entry.get("candidate_id"), str) and b_entry["candidate_id"].strip():
            bl_id_rules.append((b_entry["candidate_id"].strip(), reason_s, entry_dt))
        if b_entry.get("match_by_tags") is True:
            b_tags = frozenset(str(t).strip().lower() for t in (b_entry.get("tags") or ()) if str(t).strip())
            if b_tags:
                bl_tag_rules.append((b_tags, reason_s, entry_dt))

    seen_ids: set[str] = set()
    feasible_records: list[dict[str, Any]] = []
    pruned_records: list[dict[str, Any]] = []

    for idx, raw_cand in enumerate(candidates):
        if not isinstance(raw_cand, Mapping):
            raise ValueError(f"candidates[{idx}] must be a mapping, got {type(raw_cand).__name__}")
        if "id" in raw_cand:
            raw_id_v = raw_cand["id"]
            if not isinstance(raw_id_v, str) or not raw_id_v.strip():
                raise ValueError(f"candidates[{idx}].id must be a non-empty string, got {raw_id_v!r}")
            cid = raw_id_v.strip()
        else:
            cid = f"cand_{idx}"
        if cid in seen_ids:
            raise ValueError(f"Duplicate or empty candidate id: {cid!r}")
        seen_ids.add(cid)
        pat_sig = _candidate_pattern_signature(raw_cand, dtype=dtype)
        tags = [str(t) for t in (raw_cand.get("tags") or ()) if str(t).strip()]
        norm_tags = {t.strip().lower() for t in tags if t.strip()}
        notes = str(raw_cand.get("notes") or "")

        bl_reason: str | None = bl_sigs.get(pat_sig)
        if bl_reason is None:
            for b_cid, r_s, b_dt in bl_id_rules:
                if b_cid == cid and (b_dt is None or b_dt == norm_prune_dt):
                    bl_reason = f"{r_s} (candidate_id={b_cid})"
                    break
        if bl_reason is None and norm_tags:
            for b_tags, r_s, b_dt in bl_tag_rules:
                if b_tags.issubset(norm_tags) and (b_dt is None or b_dt == norm_prune_dt):
                    bl_reason = f"{r_s} (tag={','.join(sorted(b_tags))})"
                    break
        if bl_reason is not None:
            pruned_records.append(
                {
                    "id": cid,
                    "pattern_sig": pat_sig,
                    "tags": tags,
                    "notes": notes,
                    "feasible": False,
                    "prune_reason": "PRUNED_BLACKLISTED_PATTERN",
                    "prune_detail": f"Matches blacklisted failure pattern ({bl_reason})",
                    "est_latency_us": None,
                    "calibrated_latency_us": None,
                    "est_speedup_vs_baseline_x": None,
                    "est_mem_mb": None,
                }
            )
            continue

        raw_cand_mem = raw_cand.get("memory_budget_mb")
        if raw_cand_mem is not None:
            raw_cand_mem = _finite_pos(raw_cand_mem, f"candidates[{cid}].memory_budget_mb")
            cand_mem_budget = min(memory_budget_mb, raw_cand_mem) if memory_budget_mb is not None else raw_cand_mem
        else:
            cand_mem_budget = memory_budget_mb

        eff_expected_workload = expected_workload
        if eff_expected_workload is None and isinstance(baseline, Mapping) and isinstance(baseline.get("workload_identity"), Mapping):
            eff_expected_workload = baseline["workload_identity"]
        expected_shape_digest = (
            str(eff_expected_workload["input_shape_digest"])
            if isinstance(eff_expected_workload, Mapping) and eff_expected_workload.get("input_shape_digest")
            else None
        )
        expected_layout_digest = (
            str(eff_expected_workload["input_layout_digest"])
            if isinstance(eff_expected_workload, Mapping) and eff_expected_workload.get("input_layout_digest")
            else None
        )

        if "model" in raw_cand and raw_cand["model"] is not None:
            mod = raw_cand["model"]
            if not isinstance(mod, nn.Module):
                raise TypeError(f"candidates[{cid}].model must be an nn.Module, got {type(mod).__name__}")
            has_cand_inp = "example_input" in raw_cand and raw_cand["example_input"] is not None
            c_inp = raw_cand["example_input"] if has_cand_inp else example_input
            if c_inp is None:
                raise ValueError(f"example_input is required to evaluate module candidate {cid!r}")
            is_standalone_mod = raw_cand.get("standalone_kernel") is True
            is_unbound_mapping_baseline = (
                isinstance(baseline, Mapping)
                and expected_shape_digest is None
                and not is_standalone_mod
            )
            if (
                expected_shape_digest is not None
                or expected_layout_digest is not None
                or (has_cand_inp and not is_standalone_mod)
            ):
                wl_mismatch_detail: str | None = None
                try:
                    wl_cand = build_workload_identity(mod, c_inp, dtype=dtype, eval_mode=eval_mode)
                    cand_digest = wl_cand["input_shape_digest"]
                    cand_layout = wl_cand.get("input_layout_digest")
                    wl_base = (
                        build_workload_identity(mod, example_input, dtype=dtype, eval_mode=eval_mode)
                        if example_input is not None
                        else None
                    )
                    req_shape = (
                        expected_shape_digest
                        if expected_shape_digest is not None
                        else (wl_base["input_shape_digest"] if wl_base is not None else None)
                    )
                    req_layout = (
                        expected_layout_digest
                        if expected_layout_digest is not None
                        else (wl_base.get("input_layout_digest") if wl_base is not None else None)
                    )
                    if req_shape is None:
                        wl_mismatch_detail = (
                            "Baseline mapping lacks workload_identity input_shape_digest and top-level example_input; "
                            "cannot verify module candidate workload binding"
                        )
                    elif cand_digest != req_shape:
                        wl_mismatch_detail = "Candidate example_input shape signature differs from session/baseline workload identity"
                    elif req_layout is not None and cand_layout != req_layout:
                        wl_mismatch_detail = "Candidate example_input stride/layout signature differs from session/baseline workload identity"
                except Exception as exc:
                    wl_mismatch_detail = f"Workload identity verification failed: {type(exc).__name__}: {exc}"
                if wl_mismatch_detail is not None:
                    pruned_records.append(
                        {
                            "id": cid,
                            "pattern_sig": pat_sig,
                            "tags": tags,
                            "notes": notes,
                            "feasible": False,
                            "prune_reason": "PRUNED_WORKLOAD_MISMATCH",
                            "prune_detail": wl_mismatch_detail,
                            "est_latency_us": None,
                            "calibrated_latency_us": None,
                            "est_speedup_vs_baseline_x": None,
                            "est_mem_mb": None,
                        }
                    )
                    continue
            if is_unbound_mapping_baseline and (base_w is None or base_w == 0.0) and base_q is None:
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_WORKLOAD_MISMATCH",
                        "prune_detail": (
                            "Baseline mapping lacks workload_identity (input_shape_digest) and positive W_GFLOP or Q_MB "
                            "workload metrics; supply baseline workload_identity/W_GFLOP/Q_MB or set standalone_kernel=True"
                        ),
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": None,
                    }
                )
                continue
            try:
                c_an = analyze(mod, c_inp, gpu_obj, dtype=dtype, eval_mode=eval_mode)
            except Exception as exc:
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_TRACE_ERROR",
                        "prune_detail": f"{type(exc).__name__}: {exc}",
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": None,
                    }
                )
                continue
            est_us = _extract_primary_est_us(c_an, eval_mode=eval_mode)
            est_mem = _extract_peak_mem_mb(c_an)
            if est_mem is None:
                est_mem = _estimate_module_peak_mem_mb(mod, c_inp, gpu_obj, dtype=dtype, eval_mode=eval_mode)
            c_bound = _normalize_bound_label(c_an.get("binding") or c_an.get("bound"))
            c_w = _opt_finite_nonneg(c_an.get("W_GFLOP"))
            c_q = _opt_finite_nonneg(c_an.get("Q_MB"))
            c_ops = _opt_finite_nonneg(c_an.get("n_ops"))
            if is_unbound_mapping_baseline:
                mod_wl_err: str | None = None
                if base_w is not None:
                    if c_w is None:
                        mod_wl_err = (
                            "Module candidate analysis did not produce W_GFLOP to bind against baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                    elif base_w > 0.0:
                        ratio_mw = c_w / base_w
                        if ratio_mw < 0.80 or ratio_mw > 1.25:
                            mod_wl_err = (
                                f"Module candidate FLOPs ({c_w:.4g} GFLOP) deviate from unstructured baseline mapping "
                                f"({base_w:.4g} GFLOP); supply baseline workload_identity or set standalone_kernel=True"
                            )
                    elif c_w > 1e-3:
                        mod_wl_err = (
                            f"Module candidate ({c_w:.4g} GFLOP) does not match zero-FLOP baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                if mod_wl_err is None and base_q is not None:
                    if c_q is None:
                        mod_wl_err = (
                            "Module candidate analysis did not produce Q_MB to bind against baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                    elif base_q > 0.0:
                        if c_q > base_q * 1.25:
                            mod_wl_err = (
                                f"Module candidate HBM traffic ({c_q:.4g} MB) exceeds unstructured baseline mapping "
                                f"({base_q:.4g} MB); supply baseline workload_identity or set standalone_kernel=True"
                            )
                        elif (base_w is None or base_w == 0.0) and c_q < base_q * 0.25:
                            mod_wl_err = (
                                f"Module candidate HBM traffic ({c_q:.4g} MB) deviates from unstructured baseline mapping "
                                f"({base_q:.4g} MB); supply baseline workload_identity or set standalone_kernel=True"
                            )
                    elif c_q > 0.0:
                        mod_wl_err = (
                            f"Module candidate ({c_q:.4g} MB) does not match zero-traffic baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                if mod_wl_err is not None:
                    pruned_records.append(
                        {
                            "id": cid,
                            "pattern_sig": pat_sig,
                            "tags": tags,
                            "notes": notes,
                            "feasible": False,
                            "prune_reason": "PRUNED_WORKLOAD_MISMATCH",
                            "prune_detail": mod_wl_err,
                            "est_latency_us": None,
                            "calibrated_latency_us": None,
                            "est_speedup_vs_baseline_x": None,
                            "est_mem_mb": round(est_mem, 4) if est_mem is not None else None,
                            "binding": c_bound,
                        }
                    )
                    continue
            if est_us is None or est_us <= 0.0:
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_UNKNOWN_LATENCY",
                        "prune_detail": "Zero-GPU analysis did not produce a finite positive latency estimate",
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": round(est_mem, 4) if est_mem is not None else None,
                        "binding": c_bound,
                    }
                )
                continue
            cal_us = online_calibrator.predict_us(est_us) if online_calibrator else est_us
            sp_x_raw = (base_cal_us / cal_us) if (base_cal_us is not None and base_cal_us > 0.0 and cal_us > 0.0) else None
            sp_x = sp_x_raw if (sp_x_raw is not None and math.isfinite(sp_x_raw)) else None
            if cand_mem_budget is not None and est_mem is None:
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_UNKNOWN_MEMORY",
                        "prune_detail": f"Unknown candidate memory footprint cannot verify budget={cand_mem_budget:.2f} MB",
                        "est_latency_us": round(est_us, 4),
                        "calibrated_latency_us": round(cal_us, 4),
                        "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                        "est_mem_mb": None,
                        "binding": c_bound,
                    }
                )
                continue
            if cand_mem_budget is not None and est_mem is not None and est_mem > cand_mem_budget:
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_EXCEEDS_MEMORY_BUDGET",
                        "prune_detail": f"est_mem={est_mem:.2f} MB > budget={cand_mem_budget:.2f} MB",
                        "est_latency_us": round(est_us, 4),
                        "calibrated_latency_us": round(cal_us, 4),
                        "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                        "est_mem_mb": round(est_mem, 4),
                        "binding": c_bound,
                    }
                )
                continue

            # Non-bottleneck no-op filter: e.g., baseline is launch/memory-bound, candidate only trimmed non-bottleneck resources without meaningful latency gain
            is_non_bottleneck_noop = False
            trimmed_parts: list[str] = []
            if reject_non_bottleneck_only and sp_x is not None and sp_x < max(1.01, min_sp):
                w_reduced = bool(base_w is not None and c_w is not None and c_w < base_w * 0.98)
                q_reduced = bool(base_q is not None and c_q is not None and c_q < base_q * 0.98)
                if base_bound == "launch" and (base_ops is None or c_ops is None or c_ops >= base_ops) and (w_reduced or q_reduced):
                    is_non_bottleneck_noop = True
                elif (
                    base_bound == "memory"
                    and w_reduced
                    and (base_q is None or c_q is None or c_q >= base_q * 0.99)
                    and (base_ops is None or c_ops is None or c_ops >= base_ops)
                ):
                    is_non_bottleneck_noop = True
                elif (
                    base_bound == "compute"
                    and q_reduced
                    and (base_w is None or c_w is None or c_w >= base_w * 0.99)
                ):
                    is_non_bottleneck_noop = True
                if is_non_bottleneck_noop:
                    if w_reduced and base_w is not None and c_w is not None:
                        trimmed_parts.append(f"W_GFLOP ({base_w:.4g}->{c_w:.4g})")
                    if q_reduced and base_q is not None and c_q is not None:
                        trimmed_parts.append(f"Q_MB ({base_q:.4g}->{c_q:.4g})")

            if is_non_bottleneck_noop:
                trimmed_desc = " and ".join(trimmed_parts) if trimmed_parts else "non-bottleneck work"
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": True,
                        "prune_reason": "PRUNED_NON_BOTTLENECK_NO_GAIN",
                        "prune_detail": (
                            f"Baseline is {base_bound}-bound; candidate reduced {trimmed_desc} "
                            f"without alleviating the active bottleneck (est speedup {sp_x:.3f}x)"
                        ),
                        "est_latency_us": round(est_us, 4),
                        "calibrated_latency_us": round(cal_us, 4),
                        "est_speedup_vs_baseline_x": round(sp_x, 4),
                        "est_mem_mb": round(est_mem, 4) if est_mem is not None else None,
                        "binding": c_bound,
                    }
                )
                continue

            if sp_x is not None and sp_x < min_sp:
                pruned_records.append(
                    {
                        "id": cid,
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": True,
                        "prune_reason": "PRUNED_BELOW_MIN_SPEEDUP",
                        "prune_detail": f"est speedup {sp_x:.3f}x < min_expected_speedup_x={min_sp:.3f}x",
                        "est_latency_us": round(est_us, 4),
                        "calibrated_latency_us": round(cal_us, 4),
                        "est_speedup_vs_baseline_x": round(sp_x, 4),
                        "est_mem_mb": round(est_mem, 4) if est_mem is not None else None,
                        "binding": c_bound,
                    }
                )
                continue

            feasible_records.append(
                {
                    "id": cid,
                    "kind": "module",
                    "pattern_sig": pat_sig,
                    "tags": tags,
                    "notes": notes,
                    "feasible": True,
                    "est_latency_us": round(est_us, 4),
                    "est_latency_us_raw": est_us,
                    "calibrated_latency_us": round(cal_us, 4),
                    "calibrated_latency_us_raw": cal_us,
                    "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                    "est_mem_mb": round(est_mem, 4) if est_mem is not None else None,
                    "est_mem_mb_raw": est_mem,
                    "mem_domain": "module_working_set",
                    "binding": c_bound,
                    "metrics": {
                        "W_GFLOP": c_w,
                        "Q_MB": c_q,
                        "n_ops": c_ops,
                        "T_eager_us": _opt_finite_nonneg(c_an.get("T_eager_us")),
                        "T_abs_floor_fwd_us": _opt_finite_nonneg(c_an.get("T_abs_floor_fwd_us")),
                    },
                }
            )
        else:
            # Low-level schedule / Triton config candidate
            if not eval_mode:
                pruned_records.append(
                    {
                        "id": cid,
                        "kind": str(raw_cand.get("kind") or "schedule"),
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_WORKLOAD_MISMATCH",
                        "prune_detail": (
                            "Forward-only schedule solvers (triton_config/gemm/attention/reduction/moe) do not model "
                            "backward training latency and cannot be ranked against a training baseline (eval_mode=False); "
                            "use eval_mode=True or a module candidate."
                        ),
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": None,
                        "binding": "training_schedule_unsupported",
                    }
                )
                continue
            try:
                sched_wl_err = _schedule_workload_signature_check(
                    baseline,
                    raw_cand,
                    base_w_gflop=base_w,
                    base_q_mb=base_q,
                    base_ops=base_ops,
                    dtype=dtype,
                )
            except (ValueError, TypeError) as exc:
                pruned_records.append(
                    {
                        "id": cid,
                        "kind": str(raw_cand.get("kind") or "schedule"),
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_INVALID_SCHEDULE_SPEC",
                        "prune_detail": str(exc),
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": None,
                        "binding": "invalid_schedule",
                    }
                )
                continue
            if sched_wl_err is not None:
                pruned_records.append(
                    {
                        "id": cid,
                        "kind": str(raw_cand.get("kind") or "schedule"),
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_WORKLOAD_MISMATCH",
                        "prune_detail": sched_wl_err,
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": None,
                        "binding": "workload_mismatch",
                    }
                )
                continue
            try:
                s_eval = _evaluate_schedule_candidate(
                    raw_cand,
                    gpu_obj,
                    dtype,
                    max_regs_per_thread=max_regs_per_thread,
                    memory_budget_mb=cand_mem_budget,
                )
            except (ValueError, TypeError) as exc:
                pruned_records.append(
                    {
                        "id": cid,
                        "kind": str(raw_cand.get("kind") or "schedule"),
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": "PRUNED_INVALID_SCHEDULE_SPEC",
                        "prune_detail": str(exc),
                        "est_latency_us": None,
                        "calibrated_latency_us": None,
                        "est_speedup_vs_baseline_x": None,
                        "est_mem_mb": None,
                        "binding": "invalid_schedule",
                    }
                )
                continue
            if not s_eval["feasible"]:
                s_raw_est = _opt_finite_nonneg(s_eval.get("est_latency_us"))
                s_cal = online_calibrator.predict_us(s_raw_est) if (online_calibrator and s_raw_est is not None and s_raw_est > 0.0) else s_raw_est
                s_sp_raw = (base_cal_us / s_cal) if (base_cal_us is not None and base_cal_us > 0.0 and s_cal is not None and s_cal > 0.0) else None
                s_sp = s_sp_raw if (s_sp_raw is not None and math.isfinite(s_sp_raw)) else None
                pruned_records.append(
                    {
                        "id": cid,
                        "kind": str(raw_cand.get("kind") or "schedule"),
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": False,
                        "prune_reason": s_eval["prune_reason"],
                        "prune_detail": s_eval["prune_detail"],
                        "est_latency_us": round(s_raw_est, 4) if s_raw_est is not None else None,
                        "calibrated_latency_us": round(s_cal, 4) if s_cal is not None else None,
                        "est_speedup_vs_baseline_x": round(s_sp, 4) if s_sp is not None else None,
                        "est_mem_mb": round(float(s_eval["est_mem_mb"]), 4) if s_eval.get("est_mem_mb") is not None else None,
                        "binding": s_eval["binding"],
                    }
                )
                continue
            est_us = float(s_eval["est_latency_us"])
            cal_us = online_calibrator.predict_us(est_us) if online_calibrator else est_us
            sp_x_raw = (base_cal_us / cal_us) if (base_cal_us is not None and base_cal_us > 0.0 and cal_us > 0.0) else None
            sp_x = sp_x_raw if (sp_x_raw is not None and math.isfinite(sp_x_raw)) else None
            s_mem = _opt_finite_nonneg(s_eval.get("est_mem_mb"))
            if sp_x is not None and sp_x < min_sp:
                pruned_records.append(
                    {
                        "id": cid,
                        "kind": str(raw_cand.get("kind") or "schedule"),
                        "pattern_sig": pat_sig,
                        "tags": tags,
                        "notes": notes,
                        "feasible": True,
                        "prune_reason": "PRUNED_BELOW_MIN_SPEEDUP",
                        "prune_detail": f"est speedup {sp_x:.3f}x < min_expected_speedup_x={min_sp:.3f}x",
                        "est_latency_us": round(est_us, 4),
                        "calibrated_latency_us": round(cal_us, 4),
                        "est_speedup_vs_baseline_x": round(sp_x, 4),
                        "est_mem_mb": round(s_mem, 4) if s_mem is not None else None,
                        "binding": s_eval["binding"],
                    }
                )
                continue
            feasible_records.append(
                {
                    "id": cid,
                    "kind": str(raw_cand.get("kind") or "schedule"),
                    "pattern_sig": pat_sig,
                    "tags": tags,
                    "notes": notes,
                    "feasible": True,
                    "est_latency_us": round(est_us, 4),
                    "est_latency_us_raw": est_us,
                    "calibrated_latency_us": round(cal_us, 4),
                    "calibrated_latency_us_raw": cal_us,
                    "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                    "est_mem_mb": round(s_mem, 4) if s_mem is not None else None,
                    "est_mem_mb_raw": s_mem,
                    "mem_domain": "kernel_workspace",
                    "binding": s_eval["binding"],
                    "metrics": s_eval.get("metrics", {}),
                }
            )

    pareto_ids = _pareto_nondominated_ids(feasible_records, lat_key="calibrated_latency_us_raw", mem_key="est_mem_mb_raw")
    provably_dom_ids = _pareto_provably_dominated_ids(
        feasible_records, lat_key="calibrated_latency_us_raw", mem_key="est_mem_mb_raw"
    )
    for rec in feasible_records:
        rec["pareto_optimal"] = rec["id"] in pareto_ids

    if prune_pareto_dominated:
        survivors: list[dict[str, Any]] = []
        for rec in feasible_records:
            if rec["id"] not in provably_dom_ids:
                survivors.append(rec)
            else:
                if rec.get("est_mem_mb_raw") is None:
                    p_detail = (
                        "Strictly dominated: another feasible candidate has 0 MB memory and strictly lower calibrated_latency_us"
                    )
                else:
                    p_detail = "Strictly dominated in (calibrated_latency_us, est_mem_mb) by another feasible candidate"
                pruned_records.append(
                    {
                        **rec,
                        "prune_reason": "PRUNED_PARETO_DOMINATED",
                        "prune_detail": p_detail,
                    }
                )
        feasible_records = survivors

    # Sort primarily by calibrated latency (ascending), tie-break by Pareto optimality, then memory, then ID
    feasible_records.sort(
        key=lambda r: (
            float(r["calibrated_latency_us_raw"]),
            0 if r["pareto_optimal"] else 1,
            float(r["est_mem_mb_raw"]) if r.get("est_mem_mb_raw") is not None else float("inf"),
            r["id"],
        )
    )

    kept = feasible_records[:top_k]
    for rank_i, rec in enumerate(kept, start=1):
        rec["rank"] = rank_i
    for overflow in feasible_records[top_k:]:
        pruned_records.append(
            {
                **overflow,
                "prune_reason": "PRUNED_BELOW_TOP_K",
                "prune_detail": f"Ranked outside top_k={top_k}",
            }
        )

    total_n = len(candidates)
    pruned_n = len(pruned_records)
    saved_pct = (100.0 * pruned_n / total_n) if total_n > 0 else 0.0

    return {
        "device": gpu_obj.name,
        "arch": gpu_obj.arch,
        "dtype": dtype,
        "eval_mode": eval_mode,
        "direction": "lower_is_better",
        "baseline": {
            "est_latency_us": round(base_est_us, 4) if base_est_us is not None else None,
            "calibrated_latency_us": round(base_cal_us, 4) if base_cal_us is not None else None,
            "bound": base_bound,
            "est_mem_mb": round(base_mem, 4) if base_mem is not None else None,
        },
        "calibration_applied": bool(online_calibrator is not None and online_calibrator.fit_parameters()["improved"]),
        "kept": kept,
        "pruned": pruned_records,
        "pareto_frontier": sorted(pareto_ids),
        "pruning_summary": {
            "total_candidates": total_n,
            "kept_count": len(kept),
            "pruned_count": pruned_n,
            "gpu_trials_saved_pct": round(saved_pct, 2),
        },
    }


# ---------------------------------------------------------------------------
# 3. General-Purpose Gap Attribution & Stopping Oracle
# ---------------------------------------------------------------------------


def _split_hw_clauses(text: str) -> list[str]:
    """Split observed HW evidence string on ';', '\\n', or top-level ',' outside (...) / [...]."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ";\n" or (ch == "," and depth == 0):
            s = "".join(buf).strip()
            if s:
                out.append(s)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def _has_positive_hw_defect(cname: str, cst: str, pred: str, obs: str) -> bool:
    obs_l = obs.lower()
    pred_l = pred.lower()
    clauses = _split_hw_clauses(obs_l)
    _unk_toks = r"no|none|n/?a|false|absent|clean|ok|disabled|off|inactive|suppressed|bypassed|skipped|unknown|unavailable|unmeasured|unverified|missing|null|undetermined|pending|tbd|not\s+(?:available|measured|applicable|known|enabled)"
    _unrel_pct_re = re.compile(
        r"\b\d+(?:\.\d+)?\s*%\s*(?:occupancy|sm\s+util\w*|util\w*|active\s+warps?|warp\s+occ\w*|reg\w*\s+usage|smem\s+usage|shared\s+mem\w*\s+usage|compute\s+throughput|memory\s+throughput|throughput|peak|bandwidth|bw|cache\s+hit|l[12]\s+hit)\b"
        r"|\b(?:occupancy|sm\s+util\w*|util\w*|active\s+warps?|warp\s+occ\w*|reg\w*\s+usage|smem\s+usage|compute\s+throughput|memory\s+throughput|throughput|bandwidth|cache\s+hit|l[12]\s+hit)\s*(?:[:=]|at|of)?\s*\d+(?:\.\d+)?\s*%"
    )
    _neg_lead_qual = (
        r"(?:not|non|no|without|absence\s+of|lack\s+of|free\s+of|"
        r"unknown|unavailable|unmeasured|unverified|missing|undetermined)"
        r"(?:\s+(?:any|observed|detected|measured|reported|found|significant|measurable))?"
        r"(?:\s+(?:evidence|signs?|indication|trace|instances?|occurrences?|cases?)\s+of)?"
        r"(?:\s+(?:any|observed|detected|measured|reported|found))?"
    )
    _neg_lead = (
        r"(?:not|non|no|zero|without|absence\s+of|lack\s+of|free\s+of|"
        r"unknown|unavailable|unmeasured|unverified|missing|undetermined|0+(?:\.0+)?\s*%?)"
        r"(?:\s+(?:any|observed|detected|measured|reported|found|significant|measurable))?"
        r"(?:\s+(?:evidence|signs?|indication|trace|instances?|occurrences?|cases?)\s+of)?"
        r"(?:\s+(?:any|observed|detected|measured|reported|found))?"
    )
    if cname == "register_spills":
        rel_clauses = []
        for cl in clauses:
            if not any(k in cl for k in ("spill", "local", "lmem", "stl", "ldl")):
                continue
            # Exclude hardware local-memory capacity/limit specs unless explicit spill/store/load activity is also present
            if (
                re.search(
                    r"\b(?:local(?:\s+mem(?:ory)?)?|lmem)\s+(?:capacity|limit|budget|available|max)\b|\b(?:max|total|available)\s+(?:local\s+mem(?:ory)?|lmem)\b",
                    cl,
                ) is not None
                and re.search(r"\bspill|\bstl\b|\bldl\b|\bst\.local\b|\bld\.local\b|\b(?:local|lmem)\s+(?:stores?|loads?|usage|used|traffic)\b", cl) is None
            ):
                continue
            rel_clauses.append(cl)
        if not rel_clauses:
            return False
        has_pos = False
        _zero_spill_re = re.compile(
            r"\b(?:0+(?:\.0+)?|zero)\s*(?:bytes?\s+|b\s+)?(?:register\s+)?spills?(?:\s+(?:stores?|loads?|bytes?))?\b"
            r"|\b(?:0+(?:\.0+)?|zero)\s+(?:bytes?\s+|b\s+)?(?:local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)(?:\s+(?:stores?|loads?|bytes?))?\b"
            r"|\b(?:spill(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)\s*[:=]\s*(?:0+(?:\.0+)?|zero)(?:\s*(?:bytes?|b))?\b"
        )
        _pos_spill_re = re.compile(
            r"(?<![a-z0-9_.-])(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)\s*(?:bytes?\s+|b\s+)?(?:register\s+)?"
            r"(?:spills?(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?(?:\s+(?:stores?|loads?|bytes?))?|lmem(?:\s+(?:stores?|loads?|bytes?))?|stl|ldl)\b"
            r"|\b(?:spill(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?(?:\s+(?:stores?|loads?|bytes?))?|lmem(?:\s+(?:stores?|loads?|bytes?))?|stl|ldl)"
            r"\s*[:=]\s*(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)(?![a-z0-9_.-])"
        )
        for cl in rel_clauses:
            if re.search(
                rf"\b{_neg_lead_qual}\s+(?:register\s+)?(?:spills?|local)|\bspill-free\b|\brefuted\b"
                r"|\b(?:not|never)\s+(?:detected|observed|present|found|seen|reported)\b"
                rf"|\b(?:spill(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)\s*[:=]\s*(?:{_unk_toks})\b"
                rf"|\b(?:register\s+)?(?:spills?|local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)\s+(?:(?:is|are|was|were)\s+)?(?:{_unk_toks})\b",
                cl,
            ) is not None:
                continue
            if _zero_spill_re.search(cl) is not None:
                cl_rem = _zero_spill_re.sub(" ", cl)
                if _pos_spill_re.search(cl_rem) is not None:
                    has_pos = True
                    break
                continue
            cl_num = re.sub(
                r"\b(?:max\s+|total\s+|available\s+)?(?:(?:local\s+)?(?:mem(?:ory)?\s+)?|lmem\s+)(?:capacity|limit|budget|available)(?:\s*(?:[:=]|is|of|at|equals?))?\s*\d+(?:\.\d+)?\s*(?:[kmgt]?i?b|bytes?)?\b"
                r"|\b\d+(?:\.\d+)?\s*(?:[kmgt]?i?b|bytes?)\s+(?:of\s+)?(?:max\s+|total\s+|available\s+)?(?:local\s+mem(?:ory)?|lmem)\s*(?:capacity|limit|budget|available)?\b",
                "",
                cl,
            )
            nums = [float(m.group(1)) for m in re.finditer(r"(?<![a-z0-9_.-])(\d+(?:\.\d+)?)(?![a-z0-9_.-])(?!\s*-?bit\b)", cl_num)]
            if nums:
                if any(v > 0.0 for v in nums):
                    has_pos = True
                    break
            elif re.search(rf"\b(?:{_unk_toks})\b|\?", cl_num) is None:
                has_pos = True
                break
        if not has_pos:
            return False
        if cst in ("WARN", "CONFIRMED"):
            return True
        if cst == "REFUTED":
            return any(tok in pred_l for tok in ("0 register", "0 spill", "0 local", "zero", "no spill", "no register spill", "spill-free", "without spill"))
        return False
    if cname == "smem_bank_conflicts":
        explicit_kws = (
            "conflict",
            "replay",
            "contention",
            "collision",
            "bank_conflict",
            "bank stall",
        )
        # Split by ';' / '\n' statements first; require explicit bank-conflict/replay keywords so
        # ordinary shared-memory load/store telemetry ("ld=128, st=4, coverage=complete") is never mistaken for conflicts.
        stmts = [s.strip() for s in re.split(r"[;\n]+", obs_l) if s.strip()]
        explicit_stmts: list[str] = []
        for st in stmts:
            st_no_topo = re.sub(
                r"\b\d+\s*-?\s*banks?\b(?!\s*(?:conflicts?|replays?|contention|collisions?|stalls?))",
                "",
                st,
            )
            if any(k in st_no_topo for k in explicit_kws):
                explicit_stmts.append(st_no_topo)
        if not explicit_stmts:
            return False
        _bc_noun = r"(?:smem\s+)?(?:bank(?:[\s_-]+)?)?(?:conflicts?|replays?|contention|collisions?|stalls?)"
        _bc_qual_neg_re = re.compile(
            rf"\b{_neg_lead_qual}\s+{_bc_noun}\b|\bno\s+bank\b|\b{_bc_noun}[\s-]+free\b|\brefuted\b"
            r"|\b(?:not|never)\s+(?:detected|observed|present|found|seen|reported|measured|collected|available|recorded|supported|applicable)\b"
            rf"|\b{_bc_noun}\s*[:=]\s*(?:{_unk_toks})\b"
            rf"|\b{_bc_noun}\s+(?:(?:is|are|was|were)\s+)?(?:{_unk_toks})\b"
        )
        _bc_zero_re = re.compile(
            rf"\b(?:0+(?:\.0+)?|zero)\s*(?:(?:load|store|ld|st)\s+)?{_bc_noun}\b"
            rf"|\b(?:(?:load|store|ld|st)\s+)?{_bc_noun}\s*[:=]\s*(?:0+(?:\.0+)?|zero)\b"
        )
        _bc_pos_re = re.compile(
            rf"(?<![a-z0-9_.-])(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)\s*(?:(?:load|store|ld|st)\s+)?{_bc_noun}\b"
            rf"|\b(?:(?:load|store|ld|st)\s+)?{_bc_noun}\s*[:=]\s*(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)(?![a-z0-9_.-])"
            r"|\b(?:ld|st)\s*[:=]\s*(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)(?![a-z0-9_.-])"
        )
        _bc_explicit_neg_re = re.compile(f"{_bc_qual_neg_re.pattern}|{_bc_zero_re.pattern}")
        has_pos = False
        rel_clauses = []
        for st in explicit_stmts:
            sub_cls = _split_hw_clauses(st)
            if not sub_cls:
                sub_cls = [st]
            stmt_explicitly_negated = any(
                any(k in sc for k in explicit_kws) and _bc_explicit_neg_re.search(sc) is not None
                for sc in sub_cls
            )
            for sc in sub_cls:
                if stmt_explicitly_negated and not any(k in sc for k in explicit_kws):
                    # Ignore trailing load/store/coverage metadata (e.g. "no bank conflicts, ld=128, coverage=100")
                    continue
                rel_clauses.append(sc)
        for cl in rel_clauses:
            cl_clean = re.sub(r"\b(?:coverage|static_sass_smem_ops)\s*[:=]\s*[a-z0-9_.+-]+%?", "", cl).strip()
            had_ldst_unk = re.search(rf"\b(?:ld|st)\s*[:=]\s*(?:{_unk_toks})\b", cl_clean) is not None
            cl_clean = re.sub(rf"\b(?:ld|st)\s*[:=]\s*(?:{_unk_toks})\b", "", cl_clean).strip()
            if not cl_clean or _bc_qual_neg_re.search(cl_clean) is not None:
                continue
            if _bc_zero_re.search(cl_clean) is not None:
                cl_rem = _bc_zero_re.sub(" ", cl_clean)
                if _bc_pos_re.search(cl_rem) is not None:
                    has_pos = True
                    break
                continue
            nums = [
                float(m.group(1))
                for m in re.finditer(
                    r"(?<![a-z0-9_.-])(\d+(?:\.\d+)?)(?![a-z0-9_.-])(?!\s*-?(?:bit|way)\b)(?!\s*-?banks?\b(?!\s*(?:conflicts?|replays?|contention|collisions?|stalls?)))",
                    cl_clean,
                )
            ]
            if nums:
                if any(v > 0.0 for v in nums):
                    has_pos = True
                    break
            elif (
                (not had_ldst_unk)
                and any(k in cl_clean for k in explicit_kws)
                and re.search(rf"\b(?:{_unk_toks})\b|\?", cl_clean) is None
            ):
                has_pos = True
                break
        if not has_pos:
            return False
        if cst in ("WARN", "CONFIRMED"):
            return True
        if cst == "REFUTED":
            return "conflict-free" in pred_l or "0 " in pred_l or "zero" in pred_l
        return False
    if cname == "ncu_gmem_coalescing":
        coal_pct_kws = (
            "coalesc",
            "uncoalesc",
            "load efficiency",
            "store efficiency",
            "gmem_load_efficiency",
            "sector",
            "bytes_per_sector",
            "bytes per sector",
        )
        coal_defect_kws = ("uncoalesc", "not coalesc", "<75%", "strided", "inefficien")
        bare_pct_re = re.compile(r"^\s*[<>~=]*\s*\d+(?:\.\d+)?\s*%\s*$")
        has_pos_uncoalesced_obs = False
        for cl in clauses:
            if re.search(r"\brefuted\b", cl) is not None:
                continue
            cl_pos = re.sub(
                rf"\b{_neg_lead}\s*-?\s*(?:uncoalesc\w*|strided|inefficien\w*)\b",
                "",
                cl,
            )
            cl_pos = re.sub(
                rf"\b(?:not\s+coalesc\w*|uncoalesc\w*|strided|inefficien\w*)(?:\s+[a-z0-9_-]+){{0,3}}\s*[:=]?\s*(?:0+(?:\.0+)?\s*%|0+(?:\.0+)?\b|(?:{_unk_toks})\b|\?)",
                "",
                cl_pos,
            )
            cl_pos = re.sub(
                r"\b(?:not\s+coalesc\w*|uncoalesc\w*|strided|inefficien\w*)(?:\s+[a-z0-9_-]+){0,4}(?:\s*[:=]\s*|\s+)(?:not|never)\s+(?:detected|observed|present|found|seen|reported|applicable|enabled)\b",
                "",
                cl_pos,
            )
            is_coal_metric_cl = any(k in cl for k in coal_pct_kws) or (bare_pct_re.match(cl) is not None)
            cl_pct = _unrel_pct_re.sub("", cl_pos)
            pct_vals = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", cl_pct)] if is_coal_metric_cl else []
            has_lt75 = re.search(r"<\s*75(?:\.0+)?\s*%", cl_pct) is not None
            has_ge75 = re.search(r">=\s*75(?:\.0+)?\s*%", cl) is not None
            if any(tok in cl for tok in ("well-coalesc", "well coalesc")) and not has_lt75 and not (pct_vals and any(pv < 75.0 for pv in pct_vals)):
                continue
            has_defect_phrase = any(tok in cl_pos for tok in coal_defect_kws) or has_lt75
            if (not has_defect_phrase) and has_ge75:
                continue
            sec_m = re.search(r"(\d+(?:\.\d+)?)\s*sectors/req", cl)
            high_sec = (sec_m is not None and float(sec_m.group(1)) > 32.0) and (not pct_vals)
            if has_defect_phrase or high_sec or (pct_vals and any(pv < 75.0 for pv in pct_vals)):
                has_pos_uncoalesced_obs = True
                break
        if not has_pos_uncoalesced_obs:
            return False
        if cst == "WARN":
            return True
        if cst == "CONFIRMED":
            return any(tok in pred_l for tok in ("uncoalesc", "not coalesc", "<75%", "strided", "inefficien", ">32 sector")) or (re.search(r"<\s*75(?:\.0+)?\s*%", pred_l) is not None)
        if cst == "REFUTED":
            return (
                ("coalesc" in pred_l or ">=75%" in pred_l or re.search(r">=\s*75(?:\.0+)?\s*%", pred_l) is not None)
                and not any(tok in pred_l for tok in ("uncoalesc", "not coalesc", "<75%", "strided", "inefficien"))
                and re.search(r"<\s*75(?:\.0+)?\s*%", pred_l) is None
            )
        return False
    if cname == "sass_gmem_vectorization":
        vec_pct_kws = ("vector", "unvector", "128", "sub-128", "scalar", "ldg", "stg", "ld.global", "st.global")
        vec_defect_kws = ("<50%", "sub-128", "scalar", "unvectoriz", "not vectoriz", "non-vectoriz", "non vectoriz")
        bare_pct_re = re.compile(r"^\s*[<>~=]*\s*\d+(?:\.\d+)?\s*%\s*$")
        has_pos_scalar_obs = False
        for cl in clauses:
            if re.search(r"\brefuted\b", cl) is not None:
                continue
            cl_pos = re.sub(
                rf"\b{_neg_lead}\s*-?\s*(?:scalar|sub-128|unvectoriz\w*)\b",
                "",
                cl,
            )
            cl_pos = re.sub(
                rf"\b(?:scalar|sub-128|unvectoriz\w*|non[- ]?vectoriz\w*|not\s+vectoriz\w*)(?:\s+[a-z0-9_-]+){{0,3}}\s*[:=]?\s*(?:0+(?:\.0+)?\s*%|0+(?:\.0+)?\b|(?:{_unk_toks})\b|\?)",
                "",
                cl_pos,
            )
            cl_pos = re.sub(
                r"\b(?:scalar|sub-128|unvectoriz\w*|non[- ]?vectoriz\w*|not\s+vectoriz\w*)(?:\s+[a-z0-9_-]+){0,4}(?:\s*[:=]\s*|\s+)(?:not|never)\s+(?:detected|observed|present|found|seen|reported|applicable|enabled)\b",
                "",
                cl_pos,
            )
            is_vec_metric_cl = any(k in cl for k in vec_pct_kws) or (bare_pct_re.match(cl) is not None)
            cl_pct = _unrel_pct_re.sub("", cl_pos)
            pct_vals = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", cl_pct)] if is_vec_metric_cl else []
            has_lt50 = re.search(r"<\s*50(?:\.0+)?\s*%", cl_pct) is not None
            has_ge50 = re.search(r">=\s*50(?:\.0+)?\s*%", cl) is not None
            has_neg_vec = re.search(r"\b(?:not|non[- ]?)\s*(?:well\s+|128-bit\s+)?vectoriz\w*", cl_pos) is not None
            has_defect_phrase = any(tok in cl_pos for tok in vec_defect_kws) or has_lt50 or has_neg_vec
            if (
                not has_defect_phrase
                and any(re.search(pat, cl) is not None for pat in (r"well\s+vectoriz", r"128-bit\s+vectoriz"))
                and not (pct_vals and any(pv < 50.0 for pv in pct_vals))
            ):
                continue
            if (not has_defect_phrase) and has_ge50:
                continue
            if has_defect_phrase or (pct_vals and any(pv < 50.0 for pv in pct_vals)):
                has_pos_scalar_obs = True
                break
        if not has_pos_scalar_obs:
            return False
        if cst == "WARN":
            return True
        if cst == "CONFIRMED":
            return any(tok in pred_l for tok in ("<50%", "sub-128", "scalar", "unvectoriz", "not vectoriz", "non-vectoriz", "non vectoriz")) or (re.search(r"<\s*50(?:\.0+)?\s*%", pred_l) is not None)
        if cst == "REFUTED":
            return (
                (">=50%" in pred_l or "vectoriz" in pred_l or "128-bit" in pred_l or re.search(r">=\s*50(?:\.0+)?\s*%", pred_l) is not None)
                and not any(tok in pred_l for tok in ("<50%", "sub-128", "scalar", "unvectoriz", "not vectoriz", "non-vectoriz", "non vectoriz"))
                and re.search(r"<\s*50(?:\.0+)?\s*%", pred_l) is None
            )
        return False
    return False


def diagnose_optimization_gap(
    *,
    model: nn.Module | None = None,
    example_input: Any = None,
    gpu: GPU | str | Path = "rtx5090_measured",
    dtype: str = "bf16",
    eval_mode: bool = True,
    opt_plan: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
    measured_latency_us: float | None = None,
    ptx_source: str | Path | None = None,
    ptxas_log: str | Path | None = None,
    ncu_csv: str | Path | Mapping[str, Any] | None = None,
    sass_dump: str | Path | Mapping[str, Any] | None = None,
    inductor_cache: str | Path | Mapping[str, Any] | None = None,
    inductor_code: str | Path | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    target_efficiency: float = 0.90,
    patience_no_gain: int = 2,
    min_remaining_headroom_x: float = 1.05,
) -> dict[str, Any]:
    """Decompose `T_measured - T_roofline_floor` (or static eager gap) into ranked actions + stopping decision."""
    if isinstance(target_efficiency, bool) or not isinstance(target_efficiency, (int, float)):
        raise ValueError(f"target_efficiency must be a finite number in (0, 1], got {target_efficiency!r}")
    target_efficiency_f = float(target_efficiency)
    if not (math.isfinite(target_efficiency_f) and 0.0 < target_efficiency_f <= 1.0):
        raise ValueError(f"target_efficiency must be in (0, 1], got {target_efficiency!r}")
    target_efficiency = target_efficiency_f
    patience_no_gain = _strict_int(patience_no_gain, "patience_no_gain", min_val=1, max_val=100)
    min_headroom = _finite_pos(min_remaining_headroom_x, "min_remaining_headroom_x")
    if measured_latency_us is not None:
        measured_latency_us = _finite_pos(measured_latency_us, "measured_latency_us")

    gpu_obj = _resolve_gpu_device(gpu)
    _parse_dtype(dtype)

    if analysis is None and model is not None:
        if example_input is None:
            raise ValueError("example_input is required when model is provided")
        analysis = analyze(model, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
    if opt_plan is None and model is not None:
        if example_input is None:
            raise ValueError("example_input is required when model is provided")
        opt_plan = optimize_module(
            model,
            example_input,
            gpu=gpu_obj,
            dtype=dtype,
            depth="kernel",
            eval_mode=eval_mode,
            include_backward=not eval_mode,
        )

    t_stage_opt: float | None = None
    t_eager_opt: float | None = None
    t_abs_opt: float | None = None
    bound_lbl = "unknown"
    if isinstance(analysis, Mapping):
        stage_keys = ("T_stage_fwd_us",) if eval_mode else ("T_stage_train_us",)
        for sk in stage_keys:
            sv = _opt_finite_nonneg(analysis.get(sk))
            if sv is not None and sv > 0.0:
                t_stage_opt = sv
                break
        t_eager_opt = (
            _opt_finite_nonneg(analysis.get("T_eager_us"))
            if eval_mode
            else _opt_finite_nonneg(analysis.get("T_eager_train_us"))
        )
        if eval_mode:
            t_abs_opt = _opt_finite_nonneg(analysis.get("T_abs_floor_fwd_us"))
        else:
            t_abs_opt = _opt_finite_nonneg(analysis.get("T_abs_floor_us"))
        bound_lbl = _normalize_bound_label(analysis.get("binding") or analysis.get("bound"))
    if isinstance(opt_plan, Mapping):
        bsum = opt_plan.get("bounds_summary_us")
        if isinstance(bsum, Mapping):
            if t_stage_opt is None or t_stage_opt <= 0.0:
                floor_keys = (
                    ("T_stage_fwd_us", "stage_fused_floor_us")
                    if eval_mode
                    else ("T_stage_train_us",)
                )
                for fk in floor_keys:
                    fv = _opt_finite_nonneg(bsum.get(fk))
                    if fv is not None and fv > 0.0:
                        t_stage_opt = fv
                        break
            if t_eager_opt is None or t_eager_opt <= 0.0:
                eager_keys = (
                    ("T_eager_us", "T_eager_fwd_us", "eager_baseline_us")
                    if eval_mode
                    else ("T_eager_train_us",)
                )
                for ek in eager_keys:
                    ev = _opt_finite_nonneg(bsum.get(ek))
                    if ev is not None and ev > 0.0:
                        t_eager_opt = ev
                        break
            if t_abs_opt is None or t_abs_opt <= 0.0:
                if eval_mode:
                    t_abs_opt = (
                        _opt_finite_nonneg(bsum.get("T_abs_floor_fwd_us"))
                        or _opt_finite_nonneg(bsum.get("T_abs_floor_us"))
                        or _opt_finite_nonneg(bsum.get("abs_floor_us"))
                    )
                else:
                    t_abs_opt = _opt_finite_nonneg(bsum.get("T_abs_floor_us"))

    # Use absolute roofline floor when present (strictly <= stage floor) so gap/efficiency/stopping reflect true hardware headroom.
    if t_abs_opt is not None and t_abs_opt > 0.0 and t_stage_opt is not None and t_stage_opt > 0.0:
        t_floor_us = min(t_stage_opt, t_abs_opt)
    elif t_abs_opt is not None and t_abs_opt > 0.0:
        t_floor_us = t_abs_opt
    elif t_stage_opt is not None and t_stage_opt > 0.0:
        t_floor_us = t_stage_opt
    else:
        t_floor_us = 0.0
    t_eager_us = t_eager_opt if (t_eager_opt is not None and t_eager_opt > 0.0) else t_floor_us
    t_abs_floor_us = t_abs_opt if (t_abs_opt is not None and t_abs_opt > 0.0) else 0.0

    has_modeled_floor = bool(t_floor_us > 0.0)
    has_measured = measured_latency_us is not None
    ref_us = float(measured_latency_us) if has_measured else max(t_eager_us, t_floor_us)
    evidence_tier = "MEASURED_VS_FLOOR" if has_measured else "STATIC_ESTIMATE"

    model_underestimate = bool(has_measured and has_modeled_floor and measured_latency_us < t_floor_us * 0.98)
    floor_trustworthy = bool(has_modeled_floor and not model_underestimate)
    total_gap_us = max(0.0, ref_us - t_floor_us) if floor_trustworthy else 0.0
    achieved_eff = (
        min(1.0, t_floor_us / ref_us)
        if (floor_trustworthy and ref_us > 0.0)
        else None
    )
    if floor_trustworthy and ref_us > t_floor_us:
        _raw_hr = ref_us / t_floor_us
        rem_headroom_x: float | None = _raw_hr if math.isfinite(_raw_hr) else None
    else:
        rem_headroom_x = 1.0 if floor_trustworthy else None

    # Collect hardware evidence if supplied
    recon_rep: dict[str, Any] | None = None
    if any(x is not None for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log)):
        recon_rep = reconcile_hardware_evidence(
            dict(opt_plan) if isinstance(opt_plan, Mapping) else None,
            ncu_csv=ncu_csv,
            sass_dump=sass_dump,
            inductor_cache=inductor_cache,
            ptxas_log=ptxas_log,
            device=gpu_obj,
        )
    ptx_rep = audit_ptx_performance(ptx_source, device=gpu_obj, ptxas_log=ptxas_log) if ptx_source is not None else None
    ind_rep = inspect_inductor_kernels(inductor_code) if inductor_code is not None else None

    buckets: list[dict[str, Any]] = []
    attributed_us = 0.0

    def _add_bucket(
        bucket: str,
        est_us: float,
        tier: str,
        action_type: str,
        guidance: str,
        *,
        target: str = "model",
        signals: list[str] | None = None,
    ) -> None:
        nonlocal attributed_us
        capped = max(0.0, min(est_us, max(0.0, total_gap_us - attributed_us))) if (floor_trustworthy and total_gap_us > 0.0) else 0.0
        if capped <= 0.0 and not signals:
            return
        attributed_us += capped
        exp_sp_raw = (ref_us / max(1e-9, ref_us - capped)) if (floor_trustworthy and ref_us > 0.0 and capped > 0.0) else (1.0 if floor_trustworthy else None)
        exp_sp = exp_sp_raw if (exp_sp_raw is not None and math.isfinite(exp_sp_raw)) else None
        raw_share = (100.0 * (capped / total_gap_us)) if (floor_trustworthy and total_gap_us > 0.0) else 0.0
        if not math.isfinite(raw_share):
            raw_share = 0.0
        buckets.append(
            {
                "bucket": bucket,
                "estimated_gap_us": round(capped, 4) if floor_trustworthy else None,
                "share_of_gap_pct": round(raw_share, 2) if floor_trustworthy else None,
                "_share_of_gap_pct_raw": raw_share,
                "expected_speedup_x": round(exp_sp, 4) if exp_sp is not None else None,
                "evidence_tier": tier,
                "action_type": action_type,
                "target": target,
                "guidance": guidance,
                "signals": list(signals or []),
            }
        )

    # Bucket 1 & 2: Structural copies & unfused intermediate HBM savings (evaluated before dispatch overhead so static gaps are not pre-empted by launch overhead)
    if isinstance(opt_plan, Mapping):
        lay = opt_plan.get("layout_analysis")
        if isinstance(lay, Mapping):
            copy_us = _opt_finite_nonneg(lay.get("est_explicit_copy_us")) or 0.0
            n_copies = int(lay.get("n_copy_events") or 0)
            n_align = int(lay.get("n_alignment_issues") or 0)
            n_coal = int(lay.get("n_coalescing_hotspots") or 0)
            if copy_us > 0.0 or n_copies > 0 or n_align > 0 or n_coal > 0:
                sigs = []
                if n_copies > 0:
                    sigs.append(f"copy_events={n_copies} (est {copy_us:.2f} us)")
                if n_align > 0:
                    sigs.append(f"alignment_issues={n_align}")
                if n_coal > 0:
                    sigs.append(f"coalescing_hotspots={n_coal}")
                _add_bucket(
                    "implicit_copy_and_layout",
                    copy_us,
                    "STATIC_BOUND",
                    "eliminate_copies_and_align_layout",
                    "Remove redundant `.contiguous()`/transpose materializations and pad/align innermost strides to 16B.",
                    signals=sigs,
                )

        # Unfused intermediate HBM traffic / fusion blueprint savings
        plans_list = opt_plan.get("counterfactual_plans")
        if isinstance(plans_list, list):
            p0_lat = None
            best_fused_lat = None
            best_fused_id = None
            for pl in plans_list:
                if not isinstance(pl, Mapping):
                    continue
                pid = str(pl.get("plan_id") or "")
                lat_p = _opt_finite_nonneg(pl.get("est_latency_us_raw", pl.get("est_latency_us")))
                if lat_p is None:
                    continue
                if pid.startswith("P0"):
                    p0_lat = lat_p
                elif pl.get("feasible") is True and pl.get("certified_feasible") is True and pl.get("bounds_consistent") is not False:
                    if best_fused_lat is None or lat_p < best_fused_lat:
                        best_fused_lat = lat_p
                        best_fused_id = pid
            if p0_lat is not None and best_fused_lat is not None and p0_lat > best_fused_lat:
                _add_bucket(
                    "unfused_intermediate_hbm",
                    p0_lat - best_fused_lat,
                    "STATIC_BOUND",
                    "fuse_memory_bound_stages",
                    f"Apply fusion plan {best_fused_id} to eliminate intermediate HBM round-trips.",
                    target=str(best_fused_id),
                    signals=[f"{best_fused_id}: {p0_lat:.2f} us -> {best_fused_lat:.2f} us"],
                )

        # Tail-wave / low occupancy from solved kernel schedules
        k_scheds = opt_plan.get("kernel_schedules")
        if isinstance(k_scheds, list):
            low_occ_sigs: list[str] = []
            for ks in k_scheds:
                if not isinstance(ks, Mapping):
                    continue
                bs = ks.get("best_schedule")
                if isinstance(bs, Mapping):
                    occ_p = _opt_finite_nonneg(bs.get("occupancy_pct"))
                    if occ_p is not None and occ_p < 35.0:
                        low_occ_sigs.append(f"{ks.get('target')}: occupancy={occ_p:.1f}%")
            if low_occ_sigs:
                _add_bucket(
                    "tail_wave_or_low_occupancy",
                    0.0,
                    "DERIVED",
                    "retune_tile_splitk_or_warps",
                    "Reduce register/SMEM footprint or enable Split-K/Stream-K to raise active CTAs/SM.",
                    signals=low_occ_sigs[:5],
                )

    # Bucket 3: Launch & eager dispatch overhead (ONLY when an explicit stage floor exists — never absorb unknown stage-to-absolute-roofline gap into launch overhead!)
    has_stage_floor = bool(t_stage_opt is not None and t_stage_opt > 0.0)
    launch_gap_us = max(0.0, t_eager_us - float(t_stage_opt)) if (has_stage_floor and floor_trustworthy and not has_measured) else 0.0
    if launch_gap_us > 0.0 and total_gap_us > 0.0:
        _add_bucket(
            "launch_and_dispatch_overhead",
            launch_gap_us,
            "STATIC_BOUND",
            "capture_cuda_graph_or_fuse_small_ops",
            "Capture static subgraphs with CUDA Graphs or fuse sequential small ops via torch.compile / Triton.",
            signals=[f"T_eager_us={t_eager_us:.2f} vs T_stage_floor_us={float(t_stage_opt):.2f}"],
        )

    # Buckets 5-7: Hardware-evidenced defects (spills, bank conflicts, uncoalesced GMEM)
    spill_sigs: list[str] = []
    bc_sigs: list[str] = []
    gmem_sigs: list[str] = []
    has_ncu_gmem_sig = False
    has_sass_gmem_sig = False
    if isinstance(recon_rep, Mapping):
        for chk in (recon_rep.get("reconciliation_checks") or []):
            if not isinstance(chk, Mapping):
                continue
            cname = str(chk.get("check") or "")
            cst = str(chk.get("status") or "")
            pred = str(chk.get("predicted") or "")
            obs = str(chk.get("observed") or "")
            if not _has_positive_hw_defect(cname, cst, pred, obs):
                continue
            if cname == "register_spills":
                spill_sigs.append(f"reconcile[{cst}]: {obs}")
            elif cname == "smem_bank_conflicts":
                bc_sigs.append(f"reconcile[{cst}]: {obs}")
            elif cname == "ncu_gmem_coalescing":
                has_ncu_gmem_sig = True
                gmem_sigs.append(f"reconcile[{cst}]: {obs}")
            elif cname == "sass_gmem_vectorization":
                has_sass_gmem_sig = True
                gmem_sigs.append(f"reconcile[{cst}]: {obs}")
    if isinstance(ptx_rep, Mapping):
        for fd in (ptx_rep.get("findings") or []):
            if not isinstance(fd, Mapping):
                continue
            code = str(fd.get("code") or "")
            if "SPILL" in code or "LOCAL-MEM" in code:
                spill_sigs.append(f"{code}: {fd.get('fix') or fd.get('detail')}")
            elif "SCALAR-GMEM" in code:
                gmem_sigs.append(f"{code}: {fd.get('fix') or fd.get('detail')}")
    inductor_defect_sigs: list[str] = []
    inductor_parse_sigs: list[str] = []
    if isinstance(ind_rep, Mapping):
        if ind_rep.get("parse_error"):
            inductor_parse_sigs.append(f"parse_error: {ind_rep.get('parse_error')}")
        for emb_err in (ind_rep.get("embedded_parse_errors") or ())[:3]:
            inductor_parse_sigs.append(f"embedded_parse_error: {emb_err}")
        for k_it in (ind_rep.get("kernels") or ()):
            if not isinstance(k_it, Mapping):
                continue
            kn = str(k_it.get("kernel") or "kernel")
            if k_it.get("heuristic_strided_lane_index"):
                gmem_sigs.append(f"inductor[{kn}]: heuristic strided lane index; check warp sector coalescing.")
            for iss in (k_it.get("issues") or ()):
                iss_s = str(iss)
                if "coalesc" in iss_s.lower() or "strided" in iss_s.lower():
                    msg = f"inductor[{kn}]: {iss_s}"
                    if msg not in gmem_sigs:
                        gmem_sigs.append(msg)
                else:
                    inductor_defect_sigs.append(f"inductor[{kn}]: {iss_s}")
    if inductor_defect_sigs:
        _add_bucket(
            "inductor_kernel_structure",
            max(0.0, total_gap_us - attributed_us) * 0.20 if (has_measured and total_gap_us > 0.0) else 0.0,
            "STATIC",
            "refine_inductor_triton_kernel",
            "Inspect generated TorchInductor Triton kernels for non-persistent reductions or global atomics.",
            signals=inductor_defect_sigs[:5],
        )
    if inductor_parse_sigs:
        _add_bucket(
            "inductor_code_parse_warning",
            0.0,
            "UNPARSED",
            "provide_valid_inductor_output_code",
            "Inductor source failed to parse cleanly; supply valid `output_code.py` source before relying on static Triton diagnostics.",
            signals=inductor_parse_sigs[:5],
        )

    if spill_sigs:
        _add_bucket(
            "register_spill_or_pressure",
            max(0.0, total_gap_us - attributed_us) * 0.35 if (has_measured and total_gap_us > 0.0) else 0.0,
            "COMPILED",
            "reduce_tile_or_stages_to_eliminate_spill",
            "Shrink accumulator tile size, lower `num_stages`, or cap `max_regs` to eliminate local-memory register spills.",
            signals=spill_sigs[:5],
        )
    if bc_sigs:
        _add_bucket(
            "smem_bank_conflicts",
            max(0.0, total_gap_us - attributed_us) * 0.25 if (has_measured and total_gap_us > 0.0) else 0.0,
            "MEASURED",
            "apply_xor_smem_swizzle",
            "Use XOR swizzling or +8B/+16B row padding on shared-memory tiles to eliminate bank conflicts.",
            signals=bc_sigs[:5],
        )
    if gmem_sigs:
        gmem_tier = "MEASURED" if has_ncu_gmem_sig else ("COMPILED" if has_sass_gmem_sig else "STATIC")
        _add_bucket(
            "gmem_uncoalesced_or_scalar_loads",
            max(0.0, total_gap_us - attributed_us) * 0.25 if (has_measured and total_gap_us > 0.0) else 0.0,
            gmem_tier,
            "vectorize_gmem_loads_128bit",
            "Ensure contiguous warp-level memory access and 128-bit vectorized loads (`float4` / `tl.load` contiguous).",
            signals=gmem_sigs[:5],
        )

    # Bucket 8: Explicit unattributed residual (NEVER silently inflate attribution to 100% or report 0.0 gap when no floor exists)
    unattributed_us = max(0.0, total_gap_us - attributed_us) if floor_trustworthy else 0.0
    if (floor_trustworthy and unattributed_us > 1e-6) or (has_measured and not has_modeled_floor):
        unattr_raw_share = (100.0 * (unattributed_us / total_gap_us)) if (floor_trustworthy and total_gap_us > 0.0) else 0.0
        if not math.isfinite(unattr_raw_share):
            unattr_raw_share = 0.0
        unattr_sp_raw = (
            (ref_us / max(1e-9, ref_us - unattributed_us))
            if (floor_trustworthy and ref_us > 0.0 and unattributed_us > 0.0)
            else (1.0 if floor_trustworthy else None)
        )
        unattr_sp = unattr_sp_raw if (unattr_sp_raw is not None and math.isfinite(unattr_sp_raw)) else None
        buckets.append(
            {
                "bucket": "unattributed_residual",
                "estimated_gap_us": round(unattributed_us, 4) if floor_trustworthy else None,
                "share_of_gap_pct": round(unattr_raw_share, 2) if floor_trustworthy else None,
                "_share_of_gap_pct_raw": unattr_raw_share,
                "expected_speedup_x": round(unattr_sp, 4) if unattr_sp is not None else None,
                "evidence_tier": "UNATTRIBUTED",
                "action_type": "supply_model_floor_or_profiler_evidence" if not has_modeled_floor else "collect_ncu_ptx_or_chrome_trace",
                "target": "profiler_evidence",
                "guidance": (
                    "Supply baseline model/analysis or collect NCU CSV, ptxas log, or PyTorch Chrome trace to attribute measured latency."
                    if not has_modeled_floor
                    else "Collect NCU CSV, ptxas log, or PyTorch Chrome trace to attribute remaining latency gap."
                ),
                "signals": [
                    f"no modeled floor for measured={measured_latency_us:.2f} us"
                    if not has_modeled_floor
                    else f"unattributed={unattributed_us:.2f} us of total_gap={total_gap_us:.2f} us"
                ],
            }
        )

    buckets.sort(key=lambda b: (b["bucket"] == "unattributed_residual", -float(b["estimated_gap_us"] or 0.0), b["bucket"]))

    # Stopping Oracle
    no_gain_streak = 0
    if history:
        for h in reversed(list(history)):
            if not isinstance(h, Mapping):
                break
            st = str(h.get("status") or "")
            if st == "ACCEPTED_NO_SIGNIFICANT_GAIN":
                no_gain_streak += 1
            else:
                break

    should_stop = False
    stop_reason = "CONTINUE"
    stop_detail = "Actionable optimization headroom remains."
    if model_underestimate:
        should_stop = True
        stop_reason = "NEEDS_HARDWARE_CALIBRATION"
        stop_detail = (
            f"Measured latency ({measured_latency_us:.2f} us) is below modeled floor ({t_floor_us:.2f} us); "
            "run `calibrate_for_autoloop` or supply a calibrated machine profile before trusting floor headroom."
        )
    elif has_measured and has_modeled_floor and achieved_eff is not None and achieved_eff >= float(target_efficiency):
        should_stop = True
        stop_reason = "TARGET_EFFICIENCY_REACHED"
        stop_detail = f"Achieved {achieved_eff * 100.0:.1f}% of modeled hardware floor (target >= {target_efficiency * 100.0:.1f}%)."
    elif has_measured and has_modeled_floor and rem_headroom_x is not None and rem_headroom_x < min_headroom:
        should_stop = True
        stop_reason = "HEADROOM_BELOW_THRESHOLD"
        stop_detail = f"Remaining theoretical headroom ({rem_headroom_x:.3f}x) is below min_remaining_headroom_x={min_headroom:.3f}x."
    elif no_gain_streak >= patience_no_gain:
        should_stop = True
        stop_reason = "DIMINISHING_RETURNS_PATIENCE_EXCEEDED"
        stop_detail = f"{no_gain_streak} consecutive iterations without statistically distinguishable speedup (patience={patience_no_gain})."
    elif not has_modeled_floor:
        stop_detail = "No modeled roofline floor was provided; supply model/analysis before evaluating headroom stopping."
    elif (not has_measured) and total_gap_us <= 0.0:
        stop_detail = "No measured latency supplied and static eager gap is zero; measure on target hardware to evaluate residual headroom."

    has_positive_attributed_other = any(
        b["bucket"] != "unattributed_residual" and float(b["estimated_gap_us"] or 0.0) > 0.0 for b in buckets
    )
    filtered_action_buckets = [
        b
        for b in buckets
        if b["bucket"] != "unattributed_residual"
        or (not has_positive_attributed_other)
        or float(b.get("_share_of_gap_pct_raw") or 0.0) >= 5.0
    ]
    next_actions = [
        {
            "priority": i + 1,
            "action_type": b["action_type"],
            "bucket": b["bucket"],
            "target": b["target"],
            "expected_gap_us": b["estimated_gap_us"],
            "expected_speedup_x": b["expected_speedup_x"],
            "evidence_tier": b["evidence_tier"],
            "guidance": b["guidance"],
        }
        for i, b in enumerate(filtered_action_buckets)
    ]
    clean_buckets = [{k: v for k, v in b.items() if k != "_share_of_gap_pct_raw"} for b in buckets]

    return {
        "device": gpu_obj.name,
        "arch": gpu_obj.arch,
        "dtype": dtype,
        "eval_mode": eval_mode,
        "evidence_tier": evidence_tier,
        "baseline_bound": bound_lbl,
        "latency_summary_us": {
            "modeled_stage_floor_us": round(t_stage_opt, 4) if (t_stage_opt is not None and t_stage_opt > 0.0) else None,
            "modeled_abs_floor_us": round(t_abs_floor_us, 4) if t_abs_floor_us > 0.0 else None,
            "modeled_effective_floor_us": round(t_floor_us, 4) if has_modeled_floor else None,
            "modeled_eager_us": round(t_eager_opt, 4) if (t_eager_opt is not None and t_eager_opt > 0.0) else None,
            "measured_latency_us": round(float(measured_latency_us), 4) if has_measured else None,
            "reference_latency_us": round(ref_us, 4) if ref_us > 0.0 else None,
            "total_gap_us": round(total_gap_us, 4) if floor_trustworthy else None,
            "attributed_gap_us": round(attributed_us, 4) if floor_trustworthy else None,
            "unattributed_gap_us": round(unattributed_us, 4) if floor_trustworthy else None,
            "achieved_efficiency": round(achieved_eff, 4) if achieved_eff is not None else None,
            "remaining_headroom_x": round(rem_headroom_x, 4) if rem_headroom_x is not None else None,
        },
        "gap_buckets": clean_buckets,
        "next_actions": next_actions,
        "stopping_decision": {
            "should_stop": should_stop,
            "stop_reason": stop_reason,
            "detail": stop_detail,
            "no_gain_streak": no_gain_streak,
            "patience_no_gain": patience_no_gain,
            "target_efficiency": float(target_efficiency),
            "min_remaining_headroom_x": min_headroom,
        },
    }


# ---------------------------------------------------------------------------
# 4. Stateful Automated Optimization Session (`OptimizationSession`)
# ---------------------------------------------------------------------------


class OptimizationSession:
    """Crash-safe JSON-backed optimization session for human/agent/search closed loops."""

    def __init__(self, state_path: str | Path, state: dict[str, Any]) -> None:
        self.state_path = Path(state_path).resolve()
        self.state = state

    def _save(self) -> None:
        self.state["updated_at_epoch_s"] = round(time.time(), 3)
        _atomic_write_json(self.state_path, self.state)

    @classmethod
    def create(
        cls,
        state_path: str | Path,
        *,
        baseline_model: nn.Module,
        example_input: Any,
        gpu: GPU | str | Path = "rtx5090_measured",
        dtype: str = "bf16",
        eval_mode: bool = True,
        memory_budget_mb: float | None = None,
        max_regs_per_thread: int = 128,
        target_efficiency: float = 0.90,
        patience_no_gain: int = 2,
        min_expected_speedup_x: float = 1.02,
        min_remaining_headroom_x: float = 1.05,
        baseline_label: str = "baseline",
        baseline_source_sha256: str | None = None,
    ) -> "OptimizationSession":
        if not isinstance(baseline_model, nn.Module):
            raise TypeError(f"baseline_model must be an nn.Module, got {type(baseline_model).__name__}")
        baseline_label_s = str(baseline_label).strip() if isinstance(baseline_label, str) else ""
        if not baseline_label_s:
            raise ValueError(f"baseline_label must be a non-empty string, got {baseline_label!r}")
        baseline_label = baseline_label_s
        if isinstance(target_efficiency, bool) or not isinstance(target_efficiency, (int, float)) or not (math.isfinite(float(target_efficiency)) and 0.0 < float(target_efficiency) <= 1.0):
            raise ValueError(f"target_efficiency must be in (0, 1], got {target_efficiency!r}")
        target_efficiency = float(target_efficiency)
        _parse_dtype(dtype)
        gpu_obj = _resolve_gpu_device(gpu)
        max_regs_per_thread = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
        patience_no_gain = _strict_int(patience_no_gain, "patience_no_gain", min_val=1, max_val=100)
        min_sp = _finite_pos(min_expected_speedup_x, "min_expected_speedup_x")
        min_hr = _finite_pos(min_remaining_headroom_x, "min_remaining_headroom_x")
        if memory_budget_mb is not None:
            memory_budget_mb = _finite_pos(memory_budget_mb, "memory_budget_mb")

        base_an = analyze(baseline_model, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
        base_plan = optimize_module(
            baseline_model,
            example_input,
            gpu=gpu_obj,
            dtype=dtype,
            depth="kernel",
            eval_mode=eval_mode,
            include_backward=not eval_mode,
            memory_budget_mb=memory_budget_mb if not eval_mode else None,
            max_regs_per_thread=max_regs_per_thread,
        )
        wl_id = build_workload_identity(
            baseline_model,
            example_input,
            dtype=dtype,
            eval_mode=eval_mode,
            phase_scope="fwd",
        )
        wl_binding = {
            k: wl_id[k]
            for k in (
                "schema",
                "workload_match_scope",
                "weights_value_bound",
                "dtype_canonical",
                "torch_dtype",
                "input_shape_digest",
                "input_layout_digest",
                "eval_mode",
                "phase_scope",
                "baseline_class",
                "baseline_identity_kind",
                "baseline_param_digest",
                "baseline_param_count",
            )
            if k in wl_id
        }
        init_diag = diagnose_optimization_gap(
            gpu=gpu_obj,
            dtype=dtype,
            eval_mode=eval_mode,
            opt_plan=base_plan,
            analysis=base_an,
            target_efficiency=target_efficiency,
            patience_no_gain=patience_no_gain,
            min_remaining_headroom_x=min_hr,
        )

        gpu_spec_str = str(gpu) if isinstance(gpu, (str, Path)) else gpu_obj.name
        base_est_us = _extract_primary_est_us(base_an, eval_mode=eval_mode)
        base_kernel_scheds = [
            {"target": ks.get("target"), "best_schedule": ks.get("best_schedule")}
            for ks in (base_plan.get("kernel_schedules") or [])
            if isinstance(ks, Mapping)
        ]
        base_mem_mb = _extract_peak_mem_mb(base_an, base_plan)
        mod_peak_mb = _estimate_module_peak_mem_mb(baseline_model, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
        if mod_peak_mb is not None:
            base_mem_mb = max(base_mem_mb, mod_peak_mb) if base_mem_mb is not None else mod_peak_mb
        base_bsum = (
            dict(base_plan.get("bounds_summary_us"))
            if isinstance(base_plan, Mapping) and isinstance(base_plan.get("bounds_summary_us"), Mapping)
            else {}
        )
        state: dict[str, Any] = {
            "schema_version": _SESSION_SCHEMA_VERSION,
            "created_at_epoch_s": round(time.time(), 3),
            "updated_at_epoch_s": round(time.time(), 3),
            "config": {
                "gpu_spec": gpu_spec_str,
                "gpu_profile": _serialize_gpu_profile(gpu_obj),
                "device_name": gpu_obj.name,
                "arch": gpu_obj.arch,
                "dtype": dtype,
                "eval_mode": bool(eval_mode),
                "memory_budget_mb": memory_budget_mb,
                "max_regs_per_thread": max_regs_per_thread,
                "target_efficiency": float(target_efficiency),
                "patience_no_gain": patience_no_gain,
                "min_expected_speedup_x": min_sp,
                "min_remaining_headroom_x": min_hr,
            },
            "baseline": {
                "label": str(baseline_label),
                "est_latency_us": base_est_us,
                "T_stage_fwd_us": _opt_finite_nonneg(base_an.get("T_stage_fwd_us")),
                "T_stage_train_us": _opt_finite_nonneg(base_an.get("T_stage_train_us")),
                "T_eager_us": _opt_finite_nonneg(base_an.get("T_eager_us")),
                "T_eager_train_us": (
                    _opt_finite_nonneg(base_an.get("T_eager_train_us"))
                    or _opt_finite_nonneg(base_bsum.get("T_eager_train_us"))
                ),
                "T_abs_floor_fwd_us": (
                    _opt_finite_nonneg(base_an.get("T_abs_floor_fwd_us"))
                    or _opt_finite_nonneg(base_bsum.get("T_abs_floor_fwd_us"))
                    or (_opt_finite_nonneg(base_bsum.get("T_abs_floor_us")) if eval_mode else None)
                    or (_opt_finite_nonneg(base_bsum.get("abs_floor_us")) if eval_mode else None)
                ),
                "T_abs_floor_us": (
                    _opt_finite_nonneg(base_an.get("T_abs_floor_us"))
                    or _opt_finite_nonneg(base_bsum.get("T_abs_floor_us"))
                ),
                "W_GFLOP": _opt_finite_nonneg(base_an.get("W_GFLOP")),
                "Q_MB": _opt_finite_nonneg(base_an.get("Q_MB")),
                "n_ops": _opt_finite_nonneg(base_an.get("n_ops")),
                "bound": _normalize_bound_label(base_an.get("binding") or base_an.get("bound")),
                "est_mem_mb": base_mem_mb,
                "peak_mem_MB": base_mem_mb,
                "measured_median_us": None,
                "bounds_summary_us": _sanitize_json(base_bsum),
                "layout_analysis": _sanitize_json(base_plan.get("layout_analysis") or {}),
                "counterfactual_plans": _sanitize_json(base_plan.get("counterfactual_plans") or []),
                "kernel_schedules": _sanitize_json(base_kernel_scheds),
                "workload_identity": _sanitize_json(wl_binding),
                "code_digest": _compute_module_code_digest(baseline_model),
                "buffer_digest": (base_buf_dig := _compute_module_buffer_digest(baseline_model)),
                "buffer_digest_meta": bool(base_buf_dig is None),
                "source_sha256": str(baseline_source_sha256) if baseline_source_sha256 else None,
            },
            "best_candidate": {
                "id": str(baseline_label),
                "is_baseline": True,
                "speedup_vs_baseline_x": 1.0,
                "speedup_vs_baseline_x_raw": 1.0,
                "speedup_ci95_x": [1.0, 1.0],
                "speedup_ci95_x_raw": [1.0, 1.0],
                "measured_median_us": None,
                "evidence_tier": "BASELINE",
                "analysis": None,
                "opt_plan": None,
            },
            "calibrator": OnlineResidualCalibrator().to_dict(),
            "failure_blacklist": [],
            "pruning_totals": {
                "batches_run": 0,
                "total_candidates_seen": 0,
                "total_pruned": 0,
                "total_kept": 0,
            },
            "history": [],
            "latest_diagnosis": _sanitize_json(init_diag),
        }
        sess = cls(state_path, state)
        sess._save()
        return sess

    @classmethod
    def load(cls, state_path: str | Path) -> "OptimizationSession":
        p = Path(state_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"OptimizationSession state file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != _SESSION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported or corrupted OptimizationSession file: {p}")
        cfg = data.get("config")
        base = data.get("baseline")
        best = data.get("best_candidate")
        if not (isinstance(cfg, dict) and isinstance(base, dict) and isinstance(best, dict)):
            raise ValueError(f"Corrupted OptimizationSession file (missing config/baseline/best_candidate): {p}")
        if "is_baseline" in best and not isinstance(best.get("is_baseline"), bool):
            raise ValueError(f"Corrupted OptimizationSession file (invalid best_candidate.is_baseline): {p}")
        if not isinstance(best.get("id"), str) or not str(best.get("id")).strip():
            raise ValueError(f"Corrupted OptimizationSession file (missing best_candidate.id): {p}")
        for req_s in ("gpu_spec", "device_name", "arch", "dtype"):
            if not isinstance(cfg.get(req_s), str) or not str(cfg.get(req_s)).strip():
                raise ValueError(f"Corrupted OptimizationSession file (missing config.{req_s}): {p}")
        gpu_prof_raw = cfg.get("gpu_profile")
        if not isinstance(gpu_prof_raw, dict):
            raise ValueError(f"Corrupted OptimizationSession file (missing or invalid config.gpu_profile): {p}")
        rebuilt_prof = _gpu_from_serialized_dict(gpu_prof_raw)
        if rebuilt_prof is None:
            raise ValueError(f"Corrupted OptimizationSession file (unparseable config.gpu_profile): {p}")
        if rebuilt_prof.name != cfg["device_name"] or rebuilt_prof.arch != cfg["arch"]:
            raise ValueError(
                f"Corrupted OptimizationSession file (config.gpu_profile {rebuilt_prof.name}/{rebuilt_prof.arch} "
                f"mismatches config.device_name/arch {cfg['device_name']}/{cfg['arch']}): {p}"
            )
        _parse_dtype(cfg["dtype"])
        if not isinstance(cfg.get("eval_mode"), bool):
            raise ValueError(f"Corrupted OptimizationSession file (invalid config.eval_mode): {p}")
        _strict_int(cfg.get("max_regs_per_thread"), "config.max_regs_per_thread", min_val=1, max_val=255)
        _strict_int(cfg.get("patience_no_gain"), "config.patience_no_gain", min_val=1, max_val=100)
        te_v = _finite_pos(cfg.get("target_efficiency"), "config.target_efficiency")
        if te_v > 1.0:
            raise ValueError(f"Corrupted OptimizationSession file (config.target_efficiency > 1.0): {p}")
        _finite_pos(cfg.get("min_expected_speedup_x"), "config.min_expected_speedup_x")
        _finite_pos(cfg.get("min_remaining_headroom_x"), "config.min_remaining_headroom_x")
        if cfg.get("memory_budget_mb") is not None:
            _finite_pos(cfg.get("memory_budget_mb"), "config.memory_budget_mb")
        if not isinstance(data.get("history"), list) or any(not isinstance(h_it, dict) for h_it in data["history"]):
            raise ValueError(f"Corrupted OptimizationSession file (invalid history): {p}")
        if "failure_blacklist" not in data or data["failure_blacklist"] is None:
            data["failure_blacklist"] = []
        if not isinstance(data["failure_blacklist"], list) or any(not isinstance(b_it, dict) for b_it in data["failure_blacklist"]):
            raise ValueError(f"Corrupted OptimizationSession file (invalid failure_blacklist): {p}")
        if "pruning_totals" not in data or data["pruning_totals"] is None:
            data["pruning_totals"] = {"batches_run": 0, "total_candidates_seen": 0, "total_pruned": 0, "total_kept": 0}
        pt_raw = data["pruning_totals"]
        if not isinstance(pt_raw, dict):
            raise ValueError(f"Corrupted OptimizationSession file (invalid pruning_totals): {p}")
        for pt_k, pt_v in pt_raw.items():
            if isinstance(pt_v, bool) or not isinstance(pt_v, int) or pt_v < 0:
                raise ValueError(f"Corrupted OptimizationSession file (invalid pruning_totals.{pt_k}): {p}")
        for req_pt_k in ("batches_run", "total_candidates_seen", "total_pruned", "total_kept"):
            pt_raw.setdefault(req_pt_k, 0)
        ld_raw = data.get("latest_diagnosis")
        if ld_raw is not None:
            if not isinstance(ld_raw, dict):
                raise ValueError(f"Corrupted OptimizationSession file (invalid latest_diagnosis): {p}")
            ld_na = ld_raw.get("next_actions")
            if ld_na is not None and not isinstance(ld_na, list):
                raise ValueError(f"Corrupted OptimizationSession file (invalid latest_diagnosis.next_actions): {p}")
            ld_sd = ld_raw.get("stopping_decision")
            if ld_sd is not None and not isinstance(ld_sd, dict):
                raise ValueError(f"Corrupted OptimizationSession file (invalid latest_diagnosis.stopping_decision): {p}")
        cal_raw = data.get("calibrator")
        if cal_raw is not None:
            if not isinstance(cal_raw, dict):
                raise ValueError(f"Corrupted OptimizationSession file (invalid calibrator): {p}")
            cal_samples = cal_raw.get("samples")
            if cal_samples is not None and (not isinstance(cal_samples, list) or any(not isinstance(s, dict) for s in cal_samples)):
                raise ValueError(f"Corrupted OptimizationSession file (invalid calibrator.samples): {p}")
            try:
                OnlineResidualCalibrator.from_dict(cal_raw).fit_parameters()
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Corrupted OptimizationSession file (invalid calibrator): {p}: {exc}") from exc
        for b_num_k in ("measured_median_us_raw", "est_latency_us", "est_latency_us_raw"):
            bv_n = base.get(b_num_k)
            if bv_n is not None:
                _finite_pos(bv_n, f"baseline.{b_num_k}")
        if base.get("measured_median_us") is not None:
            if base.get("measured_median_us_raw") is not None:
                _finite_nonneg(base.get("measured_median_us"), "baseline.measured_median_us")
            else:
                _finite_pos(base.get("measured_median_us"), "baseline.measured_median_us")
        for bc_num_k in (
            "speedup_vs_baseline_x",
            "speedup_vs_baseline_x_raw",
            "measured_median_us_raw",
            "est_latency_us",
            "est_latency_us_raw",
        ):
            bcv = best.get(bc_num_k)
            if bcv is not None:
                _finite_pos(bcv, f"best_candidate.{bc_num_k}")
        if best.get("measured_median_us") is not None:
            if best.get("measured_median_us_raw") is not None:
                _finite_nonneg(best.get("measured_median_us"), "best_candidate.measured_median_us")
            else:
                _finite_pos(best.get("measured_median_us"), "best_candidate.measured_median_us")
        for ci_k in ("speedup_ci95_x", "speedup_ci95_x_raw"):
            ci_v = best.get(ci_k)
            if ci_v is not None:
                c0 = _opt_finite_nonneg(ci_v[0]) if isinstance(ci_v, list) and len(ci_v) == 2 else None
                c1 = _opt_finite_nonneg(ci_v[1]) if isinstance(ci_v, list) and len(ci_v) == 2 else None
                if c0 is None or c1 is None or c0 > c1:
                    raise ValueError(f"Corrupted OptimizationSession file (invalid best_candidate.{ci_k}): {p}")
        def _check_disp_raw_pair(mapping_obj: Mapping[str, Any], key_base: str, label_prefix: str) -> None:
            dv = mapping_obj.get(key_base)
            rv = mapping_obj.get(f"{key_base}_raw")
            if dv is not None and rv is not None:
                df = float(dv)
                rf = float(rv)
                if abs(df - round(rf, 4)) > max(1e-4, abs(rf) * 1e-6):
                    raise ValueError(
                        f"Corrupted OptimizationSession file (inconsistent {label_prefix}.{key_base}={df} vs "
                        f"{label_prefix}.{key_base}_raw={rf}): {p}"
                    )

        _check_disp_raw_pair(base, "measured_median_us", "baseline")
        _check_disp_raw_pair(base, "est_latency_us", "baseline")
        _check_disp_raw_pair(best, "measured_median_us", "best_candidate")
        _check_disp_raw_pair(best, "est_latency_us", "best_candidate")
        _check_disp_raw_pair(best, "speedup_vs_baseline_x", "best_candidate")
        ci_disp = best.get("speedup_ci95_x")
        ci_raw = best.get("speedup_ci95_x_raw")
        if isinstance(ci_disp, list) and isinstance(ci_raw, list) and len(ci_disp) == 2 and len(ci_raw) == 2:
            for ci_i in (0, 1):
                cdf = float(ci_disp[ci_i])
                crf = float(ci_raw[ci_i])
                if abs(cdf - round(crf, 4)) > max(1e-4, abs(crf) * 1e-6):
                    raise ValueError(
                        f"Corrupted OptimizationSession file (inconsistent best_candidate.speedup_ci95_x[{ci_i}]={cdf} "
                        f"vs speedup_ci95_x_raw[{ci_i}]={crf}): {p}"
                    )
        wl = base.get("workload_identity")
        if not isinstance(wl, dict) or any(
            not isinstance(wl.get(k), str) or not str(wl.get(k)).strip()
            for k in ("input_shape_digest", "input_layout_digest", "baseline_class")
        ):
            raise ValueError(f"Corrupted OptimizationSession file (missing baseline workload_identity): {p}")
        b_pcnt = wl.get("baseline_param_count")
        if b_pcnt is not None and (isinstance(b_pcnt, bool) or not isinstance(b_pcnt, int) or b_pcnt < 0):
            raise ValueError(f"Corrupted OptimizationSession file (invalid baseline_param_count): {p}")
        if b_pcnt is not None and b_pcnt > 0:
            b_pdig = wl.get("baseline_param_digest")
            if not isinstance(b_pdig, str) or not b_pdig.strip():
                raise ValueError(f"Corrupted OptimizationSession file (missing baseline_param_digest): {p}")
        cd = base.get("code_digest")
        if not isinstance(cd, str) or not cd.strip():
            raise ValueError(f"Corrupted OptimizationSession file (missing baseline code_digest): {p}")
        bd = base.get("buffer_digest")
        if not ((isinstance(bd, str) and bool(bd.strip())) or (bd is None and base.get("buffer_digest_meta") is True)):
            raise ValueError(f"Corrupted OptimizationSession file (missing baseline buffer_digest): {p}")
        return cls(p, data)

    def _gpu(self, gpu_override: GPU | str | Path | None = None) -> GPU:
        if gpu_override is not None:
            return _resolve_gpu_device(gpu_override)
        cfg = self.state.get("config") or {}
        prof = cfg.get("gpu_profile")
        if not isinstance(prof, Mapping):
            raise ValueError("Corrupted OptimizationSession state: missing persisted config.gpu_profile")
        rebuilt = _gpu_from_serialized_dict(prof)
        if rebuilt is None:
            raise ValueError("Corrupted OptimizationSession state: unparseable persisted config.gpu_profile")
        return rebuilt

    def _calibrator(self) -> OnlineResidualCalibrator:
        return OnlineResidualCalibrator.from_dict(self.state.get("calibrator"))

    def diagnose(
        self,
        *,
        measured_latency_us: float | None = None,
        ptx_source: str | Path | None = None,
        ptxas_log: str | Path | None = None,
        ncu_csv: str | Path | Mapping[str, Any] | None = None,
        sass_dump: str | Path | Mapping[str, Any] | None = None,
        inductor_cache: str | Path | Mapping[str, Any] | None = None,
        inductor_code: str | Path | None = None,
        gpu_override: GPU | str | Path | None = None,
    ) -> dict[str, Any]:
        base_gpu = self._gpu(None)
        eff_gpu = self._gpu(gpu_override)
        if gpu_override is not None and eff_gpu != base_gpu:
            raise ValueError(
                f"gpu_override ({eff_gpu.name}) differs from persisted session GPU ({base_gpu.name}); "
                "diagnose uses session baseline/history telemetry, so create a separate OptimizationSession for a different GPU"
            )
        cfg = self.state["config"]
        base = self.state["baseline"]
        best = self.state["best_candidate"]
        is_promoted_best = not bool(
            best.get("is_baseline")
            if "is_baseline" in best
            else (best.get("evidence_tier") == "BASELINE" or best.get("id") == base.get("label"))
        )
        using_promoted_cand = False
        best_meas_raw = best.get("measured_median_us_raw") if best.get("measured_median_us_raw") is not None else best.get("measured_median_us")
        base_meas_raw = base.get("measured_median_us_raw") if base.get("measured_median_us_raw") is not None else base.get("measured_median_us")
        if measured_latency_us is not None:
            eff_meas = _finite_pos(measured_latency_us, "measured_latency_us")
            using_promoted_cand = bool(best_meas_raw is not None and is_promoted_best)
        elif best_meas_raw is not None:
            eff_meas = best_meas_raw
            using_promoted_cand = bool(is_promoted_best)
        else:
            eff_meas = base_meas_raw

        if using_promoted_cand:
            active_an = best.get("analysis") if isinstance(best.get("analysis"), Mapping) else None
            cand_opt = best.get("opt_plan") if isinstance(best.get("opt_plan"), Mapping) else None
            opt_stub = (
                dict(cand_opt)
                if cand_opt is not None
                else {"layout_analysis": {}, "counterfactual_plans": [], "kernel_schedules": []}
            )
        else:
            active_an = base
            opt_stub = {
                "bounds_summary_us": base.get("bounds_summary_us") or {},
                "layout_analysis": base.get("layout_analysis") or {},
                "counterfactual_plans": base.get("counterfactual_plans") or [],
                "kernel_schedules": base.get("kernel_schedules") or [],
            }
        diag = diagnose_optimization_gap(
            gpu=self._gpu(gpu_override),
            dtype=str(cfg["dtype"]),
            eval_mode=bool(cfg["eval_mode"]),
            opt_plan=opt_stub,
            analysis=active_an,
            measured_latency_us=float(eff_meas) if eff_meas is not None else None,
            ptx_source=ptx_source,
            ptxas_log=ptxas_log,
            ncu_csv=ncu_csv,
            sass_dump=sass_dump,
            inductor_cache=inductor_cache,
            inductor_code=inductor_code,
            history=self.state.get("history") or [],
            target_efficiency=float(cfg["target_efficiency"]),
            patience_no_gain=int(cfg["patience_no_gain"]),
            min_remaining_headroom_x=float(cfg["min_remaining_headroom_x"]),
        )
        self.state["latest_diagnosis"] = _sanitize_json(diag)
        self._save()
        return copy.deepcopy(diag)

    def prune(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        example_input: Any = None,
        top_k: int = 5,
        min_expected_speedup_x: float | None = None,
        prune_pareto_dominated: bool = False,
        gpu_override: GPU | str | Path | None = None,
        baseline_model: nn.Module | None = None,
    ) -> dict[str, Any]:
        cfg = self.state["config"]
        base_gpu = self._gpu(None)
        eff_gpu = self._gpu(gpu_override)
        base_target: nn.Module | Mapping[str, Any] = self.state["baseline"]
        if gpu_override is not None and eff_gpu != base_gpu:
            if baseline_model is None or example_input is None:
                raise ValueError(
                    "gpu_override differs from persisted session GPU; pass baseline_model and example_input "
                    "so the baseline and candidates are evaluated on the same device"
                )
            base_wl = self.state["baseline"].get("workload_identity")
            if not isinstance(base_wl, Mapping) or any(
                not isinstance(base_wl.get(k), str) or not str(base_wl.get(k)).strip()
                for k in ("input_shape_digest", "input_layout_digest", "baseline_class")
            ):
                raise ValueError(
                    "Persisted session baseline is missing workload_identity authentication for gpu_override prune"
                )
            sup_wl = build_workload_identity(
                baseline_model, example_input, dtype=str(cfg["dtype"]), eval_mode=bool(cfg["eval_mode"])
            )
            for wl_k in ("input_shape_digest", "input_layout_digest", "baseline_class", "baseline_param_count", "baseline_param_digest"):
                if sup_wl.get(wl_k) != base_wl.get(wl_k):
                    raise ValueError(
                        f"Supplied baseline_model/example_input for gpu_override prune conflicts with session baseline ({wl_k} mismatch)"
                    )
            base_cd = self.state["baseline"].get("code_digest")
            if not isinstance(base_cd, str) or not base_cd.strip():
                raise ValueError(
                    "Persisted session baseline is missing code_digest authentication for gpu_override prune"
                )
            if _compute_module_code_digest(baseline_model) != base_cd:
                raise ValueError(
                    "Supplied baseline_model for gpu_override prune conflicts with persisted session baseline (code_digest mismatch)"
                )
            base_bd = self.state["baseline"].get("buffer_digest")
            base_bd_meta = bool(self.state["baseline"].get("buffer_digest_meta", False))
            sup_bd = _compute_module_buffer_digest(baseline_model)
            if base_bd is not None:
                if sup_bd is None or sup_bd != base_bd:
                    raise ValueError(
                        "Supplied baseline_model for gpu_override prune conflicts with persisted session baseline (buffer_digest mismatch)"
                    )
            else:
                if not base_bd_meta:
                    raise ValueError(
                        "Persisted session baseline is missing buffer_digest authentication for gpu_override prune"
                    )
                if sup_bd is not None:
                    raise ValueError(
                        "Session baseline was initialized with unmaterialized meta buffers/tensors; cannot authenticate materialized baseline_model in gpu_override prune"
                    )
            base_target = baseline_model
        use_calibrator = self._calibrator() if (gpu_override is None or eff_gpu == base_gpu) else None
        res = prune_and_rank_candidates(
            base_target,
            candidates,
            example_input=example_input,
            gpu=eff_gpu,
            dtype=str(cfg["dtype"]),
            eval_mode=bool(cfg["eval_mode"]),
            top_k=top_k,
            min_expected_speedup_x=(
                float(min_expected_speedup_x)
                if min_expected_speedup_x is not None
                else float(cfg["min_expected_speedup_x"])
            ),
            memory_budget_mb=cfg.get("memory_budget_mb"),
            max_regs_per_thread=int(cfg["max_regs_per_thread"]),
            prune_pareto_dominated=prune_pareto_dominated,
            online_calibrator=use_calibrator,
            failure_blacklist=self.state.get("failure_blacklist") or [],
            expected_workload=self.state["baseline"].get("workload_identity"),
        )
        pt = self.state["pruning_totals"]
        pt["batches_run"] = int(pt.get("batches_run", 0)) + 1
        pt["total_candidates_seen"] = int(pt.get("total_candidates_seen", 0)) + int(res["pruning_summary"]["total_candidates"])
        pt["total_pruned"] = int(pt.get("total_pruned", 0)) + int(res["pruning_summary"]["pruned_count"])
        pt["total_kept"] = int(pt.get("total_kept", 0)) + int(res["pruning_summary"]["kept_count"])
        self._save()
        return res

    def _add_blacklist_entry(
        self,
        pattern_sig: str,
        reason: str,
        candidate_id: str,
        tags: Sequence[str],
        *,
        match_by_tags: bool = False,
        match_by_id: bool = False,
        dtype: str | None = None,
    ) -> None:
        bl = self.state.setdefault("failure_blacklist", [])
        norm_tags = sorted({str(t).strip().lower() for t in tags if str(t).strip()})
        norm_dt = _dtype_key(dtype) if (isinstance(dtype, str) and dtype.strip()) else None
        eff_match_tags = bool(match_by_tags and bool(norm_tags))
        eff_match_id = bool(match_by_id and bool(str(candidate_id).strip()))
        if any(
            isinstance(x, dict)
            and x.get("pattern_sig") == pattern_sig
            and x.get("dtype") == norm_dt
            and bool(x.get("match_by_id", False)) == eff_match_id
            and (not eff_match_id or str(x.get("candidate_id") or "") == str(candidate_id))
            and bool(x.get("match_by_tags", False)) == eff_match_tags
            and (
                not eff_match_tags
                or sorted({str(t).strip().lower() for t in (x.get("tags") or []) if str(t).strip()}) == norm_tags
            )
            for x in bl
        ):
            return
        bl.append(
            {
                "pattern_sig": pattern_sig,
                "reason": reason,
                "candidate_id": candidate_id,
                "dtype": norm_dt,
                "tags": list(tags),
                "match_by_tags": eff_match_tags,
                "match_by_id": eff_match_id,
            }
        )

    def _record_verified_bench(
        self,
        *,
        candidate_id: str,
        bench_rep: Mapping[str, Any],
        cand_est_us: float | None,
        cand_bound: str,
        pattern_sig: str,
        tags: Sequence[str],
        notes: str,
        require_workload_binding: bool = False,
        expected_device_override: GPU | str | Path | None = None,
        diag_evidence: Mapping[str, Any] | None = None,
        cand_analysis: Mapping[str, Any] | None = None,
        cand_opt_plan: Mapping[str, Any] | None = None,
        hw_evidence_summary: Mapping[str, Any] | None = None,
        error_localization_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self.state["config"]
        base_wl = self.state["baseline"].get("workload_identity")
        base_gpu = self._gpu(None)
        gpu_target = self._gpu(expected_device_override)
        if expected_device_override is not None and gpu_target != base_gpu:
            raise ValueError(
                f"expected_device_override ({gpu_target.name}) differs from persisted session GPU ({base_gpu.name}); "
                "create a separate OptimizationSession for a different target GPU"
            )
        dev_name_cfg = str(gpu_target.name or "")
        wl_valid = bool(
            isinstance(base_wl, Mapping)
            and all(
                isinstance(base_wl.get(k), str) and bool(str(base_wl.get(k)).strip())
                for k in ("input_shape_digest", "input_layout_digest", "baseline_class")
            )
        )
        is_cpu_session = self._is_cpu_profile(gpu_target, cfg)
        exp_dev = None if is_cpu_session else dev_name_cfg
        if not wl_valid:
            val_ok, val_tier, val_reason = False, "UNMEASURED", "missing_session_workload_identity"
        else:
            val_ok, val_tier, val_reason = validate_bench_report(
                bench_rep,
                expected_device=exp_dev,
                expected_dtype=str(cfg.get("dtype") or ""),
                expected_workload=dict(base_wl),
                require_workload_binding=True,
            )
        if val_ok and require_workload_binding:
            rep_cand_lbl = str(bench_rep.get("label_candidate") or "").strip()
            if not rep_cand_lbl or rep_cand_lbl != candidate_id:
                val_ok = False
                val_tier = "UNMEASURED"
                val_reason = f"external_candidate_label_mismatch:{rep_cand_lbl!r}!={candidate_id!r}"
            else:
                sess_base_lbl = str(self.state["baseline"].get("label") or "").strip()
                rep_base_lbl = str(bench_rep.get("label_baseline") or "").strip()
                if (not sess_base_lbl) or (not rep_base_lbl) or (rep_base_lbl != sess_base_lbl):
                    val_ok = False
                    val_tier = "UNMEASURED"
                    val_reason = f"external_baseline_label_mismatch:{rep_base_lbl!r}!={sess_base_lbl!r}"
        if val_ok and is_cpu_session:
            rep_env = bench_rep.get("environment") if isinstance(bench_rep.get("environment"), Mapping) else {}
            rep_bk = str(rep_env.get("backend") or "").strip().lower()
            rep_dev = str(rep_env.get("device_name") or "").strip().lower()
            if rep_bk != "cpu":
                val_ok = False
                val_tier = "UNMEASURED"
                val_reason = f"cpu_session_rejects_non_cpu_backend:{rep_bk or 'unknown'}"
            elif rep_dev and rep_dev != "cpu" and dev_name_cfg.lower() not in rep_dev and rep_dev not in dev_name_cfg.lower():
                val_ok = False
                val_tier = "UNMEASURED"
                val_reason = f"cpu_session_device_mismatch:{rep_dev}!={dev_name_cfg}"
        pc = bench_rep.get("paired_comparison") if isinstance(bench_rep.get("paired_comparison"), Mapping) else {}
        parity = bench_rep.get("parity") if isinstance(bench_rep.get("parity"), Mapping) else {}
        base_stats = (
            bench_rep.get("baseline_us")
            if isinstance(bench_rep.get("baseline_us"), Mapping)
            else (bench_rep.get("baseline") if isinstance(bench_rep.get("baseline"), Mapping) else {})
        )
        cand_stats = (
            bench_rep.get("candidate_us")
            if isinstance(bench_rep.get("candidate_us"), Mapping)
            else (bench_rep.get("candidate") if isinstance(bench_rep.get("candidate"), Mapping) else {})
        )

        base_med_us = _opt_finite_nonneg(base_stats.get("median_us_raw", base_stats.get("median_us")))
        cand_med_us = _opt_finite_nonneg(cand_stats.get("median_us_raw", cand_stats.get("median_us")))
        sp_med = _opt_finite_nonneg(pc.get("speedup_median_x_raw", pc.get("speedup_median_x")))
        sp_ci = list(pc["speedup_ci95_x"]) if isinstance(pc.get("speedup_ci95_x"), list) else None
        timing_valid = bool(pc.get("timing_valid") is True)
        stat_dist = bool(pc.get("statistically_distinguishable") is True)
        parity_checked = bool(parity.get("checked") is True)
        parity_passed: bool | None = bool(parity.get("passed") is True) if parity_checked else None

        cal = self._calibrator()
        if (
            bench_rep.get("ok") is True
            and base_med_us is not None
            and self.state["baseline"].get("measured_median_us") is None
            and timing_valid
            and val_ok
            and parity_checked
            and parity_passed is True
        ):
            self.state["baseline"]["measured_median_us"] = round(base_med_us, 4)
            self.state["baseline"]["measured_median_us_raw"] = float(base_med_us)
            base_est_us = _opt_finite_nonneg(self.state["baseline"].get("est_latency_us"))
            if base_est_us is not None and base_est_us > 0.0 and base_med_us > 0.0:
                cal.add_sample(
                    predicted_us=base_est_us,
                    measured_us=base_med_us,
                    candidate_id=str(self.state["baseline"]["label"]),
                    bound=str(self.state["baseline"].get("bound") or "unknown"),
                )

        base_ref_med_us = _opt_finite_nonneg(
            self.state["baseline"].get("measured_median_us_raw", self.state["baseline"].get("measured_median_us"))
        )
        # Conservative downward-only cap (<= 1.0): eff_sp_med == min(paired_speedup, base_ref / cand_med), NEVER inflating paired speedup
        drift_scale = (
            min(1.0, base_ref_med_us / base_med_us)
            if (base_ref_med_us is not None and base_med_us is not None and base_med_us > 0.0)
            else 1.0
        )
        eff_sp_med = (sp_med * drift_scale) if sp_med is not None else None
        eff_sp_ci = (
            [round(float(sp_ci[0]) * drift_scale, 4), round(float(sp_ci[1]) * drift_scale, 4)]
            if (sp_ci and len(sp_ci) == 2 and isinstance(sp_ci[0], (int, float)) and isinstance(sp_ci[1], (int, float)))
            else sp_ci
        )
        eff_sp_ci_raw = (
            [float(sp_ci[0]) * drift_scale, float(sp_ci[1]) * drift_scale]
            if (sp_ci and len(sp_ci) == 2 and isinstance(sp_ci[0], (int, float)) and isinstance(sp_ci[1], (int, float)))
            else None
        )

        if not bench_rep.get("ok") or not val_ok or not timing_valid:
            status = "INVALID_MEASUREMENT"
            detail = f"Benchmark invalid or unverified (ok={bench_rep.get('ok')}, valid={val_ok}, reason={val_reason}, timing_valid={timing_valid})"
        elif require_workload_binding and not parity_checked:
            status = "INVALID_MEASUREMENT"
            detail = "External benchmark ingestion requires parity.checked=True"
        elif parity_checked and not parity_passed:
            status = "REJECTED_PARITY_FAILED"
            detail = f"Candidate failed numerical/side-effect parity ({parity.get('reason') or val_tier})"
            if pattern_sig:
                norm_tags_bl = [str(t).strip() for t in tags if str(t).strip()]
                self._add_blacklist_entry(
                    pattern_sig,
                    "parity_failed",
                    candidate_id,
                    tags,
                    match_by_tags=bool(require_workload_binding and bool(norm_tags_bl)),
                    match_by_id=bool(require_workload_binding and not norm_tags_bl),
                    dtype=str(cfg.get("dtype") or ""),
                )
        elif not parity_checked:
            status = "ACCEPTED_PARITY_UNCHECKED"
            detail = (
                f"Measured {eff_sp_med:.3f}x vs baseline (95% CI={eff_sp_ci}) with parity check skipped; "
                "candidate is NOT eligible for best-candidate promotion or calibrator updates without parity verification"
                if eff_sp_med is not None
                else "Timing recorded with parity check skipped; not eligible for promotion or calibrator updates"
            )
        else:
            if cand_est_us is not None and cand_est_us > 0.0 and cand_med_us is not None and cand_med_us > 0.0:
                cal.add_sample(
                    predicted_us=cand_est_us,
                    measured_us=cand_med_us,
                    candidate_id=candidate_id,
                    bound=cand_bound,
                )
            best_rec = self.state["best_candidate"]
            cur_best_sp = float(best_rec.get("speedup_vs_baseline_x_raw", best_rec.get("speedup_vs_baseline_x")) or 1.0)
            best_ci = best_rec.get("speedup_ci95_x_raw", best_rec.get("speedup_ci95_x"))
            best_ci_hi = (
                float(best_ci[1])
                if (isinstance(best_ci, list) and len(best_ci) == 2 and isinstance(best_ci[1], (int, float)))
                else cur_best_sp
            )
            ci_lo = float(eff_sp_ci_raw[0]) if eff_sp_ci_raw is not None else None
            best_med_us = _opt_finite_nonneg(best_rec.get("measured_median_us_raw", best_rec.get("measured_median_us")))
            is_already_promoted = not bool(best_rec.get("is_baseline", best_rec.get("evidence_tier") == "BASELINE"))
            ref_best_med_us = best_med_us if is_already_promoted else base_ref_med_us
            norm_cand_med_us = (
                cand_med_us * (base_ref_med_us / base_med_us)
                if (cand_med_us is not None and base_ref_med_us is not None and base_med_us is not None and base_med_us > 0.0)
                else cand_med_us
            )
            beats_abs_lat = bool(
                cand_med_us is None
                or ref_best_med_us is None
                or (cand_med_us < ref_best_med_us and (norm_cand_med_us is None or norm_cand_med_us < ref_best_med_us))
            )
            if cur_best_sp > 1.0 or is_already_promoted:
                beats_cur_best_stat = bool(ci_lo is not None and ci_lo > max(cur_best_sp, best_ci_hi))
            else:
                beats_cur_best_stat = bool((stat_dist and drift_scale >= 1.0 - 1e-12) or (ci_lo is not None and ci_lo > 1.0))
            is_real_win = bool(eff_sp_med is not None and eff_sp_med > cur_best_sp and beats_cur_best_stat and beats_abs_lat)
            if is_real_win and eff_sp_med is not None:
                status = "PROMOTED_NEW_BEST"
                detail = f"New best candidate: {eff_sp_med:.3f}x vs baseline (95% CI={eff_sp_ci}, tier={val_tier})"
                saved_an: dict[str, Any] | None = None
                opt_bsum = (
                    cand_opt_plan.get("bounds_summary_us")
                    if isinstance(cand_opt_plan, Mapping) and isinstance(cand_opt_plan.get("bounds_summary_us"), Mapping)
                    else {}
                )
                if isinstance(cand_analysis, Mapping):
                    saved_an = {
                        "T_stage_fwd_us": _opt_finite_nonneg(cand_analysis.get("T_stage_fwd_us")),
                        "T_stage_train_us": _opt_finite_nonneg(cand_analysis.get("T_stage_train_us")),
                        "T_eager_us": _opt_finite_nonneg(cand_analysis.get("T_eager_us")),
                        "T_eager_train_us": (
                            _opt_finite_nonneg(cand_analysis.get("T_eager_train_us"))
                            or _opt_finite_nonneg(opt_bsum.get("T_eager_train_us"))
                        ),
                        "T_abs_floor_fwd_us": (
                            _opt_finite_nonneg(cand_analysis.get("T_abs_floor_fwd_us"))
                            or _opt_finite_nonneg(opt_bsum.get("T_abs_floor_fwd_us"))
                            or (_opt_finite_nonneg(opt_bsum.get("T_abs_floor_us")) if bool(cfg["eval_mode"]) else None)
                            or (_opt_finite_nonneg(opt_bsum.get("abs_floor_us")) if bool(cfg["eval_mode"]) else None)
                        ),
                        "T_abs_floor_us": (
                            _opt_finite_nonneg(cand_analysis.get("T_abs_floor_us"))
                            or _opt_finite_nonneg(opt_bsum.get("T_abs_floor_us"))
                        ),
                        "bound": _normalize_bound_label(cand_analysis.get("binding") or cand_analysis.get("bound")),
                    }
                elif cand_est_us is not None and cand_est_us > 0.0:
                    saved_an = {
                        ("T_stage_fwd_us" if bool(cfg["eval_mode"]) else "T_stage_train_us"): cand_est_us,
                        "T_abs_floor_fwd_us": (
                            _opt_finite_nonneg(opt_bsum.get("T_abs_floor_fwd_us"))
                            or (_opt_finite_nonneg(opt_bsum.get("T_abs_floor_us")) if bool(cfg["eval_mode"]) else None)
                            or (_opt_finite_nonneg(opt_bsum.get("abs_floor_us")) if bool(cfg["eval_mode"]) else None)
                        ),
                        "T_abs_floor_us": _opt_finite_nonneg(opt_bsum.get("T_abs_floor_us")),
                        "bound": cand_bound,
                    }
                saved_opt: dict[str, Any] | None = None
                if isinstance(cand_opt_plan, Mapping):
                    saved_opt = _sanitize_json(
                        {
                            "bounds_summary_us": dict(opt_bsum),
                            "layout_analysis": cand_opt_plan.get("layout_analysis") or {},
                            "counterfactual_plans": cand_opt_plan.get("counterfactual_plans") or [],
                            "kernel_schedules": [
                                {"target": ks.get("target"), "best_schedule": ks.get("best_schedule")}
                                for ks in (cand_opt_plan.get("kernel_schedules") or [])
                                if isinstance(ks, Mapping)
                            ],
                        }
                    )
                self.state["best_candidate"] = {
                    "id": candidate_id,
                    "is_baseline": False,
                    "speedup_vs_baseline_x": round(eff_sp_med, 4),
                    "speedup_vs_baseline_x_raw": float(eff_sp_med),
                    "speedup_ci95_x": list(eff_sp_ci) if eff_sp_ci is not None else None,
                    "speedup_ci95_x_raw": list(eff_sp_ci_raw) if eff_sp_ci_raw is not None else None,
                    "measured_median_us": round(cand_med_us, 4) if cand_med_us is not None else None,
                    "measured_median_us_raw": float(cand_med_us) if cand_med_us is not None else None,
                    "evidence_tier": val_tier,
                    "analysis": _sanitize_json(saved_an) if saved_an is not None else None,
                    "opt_plan": saved_opt,
                }
            else:
                status = "ACCEPTED_NO_SIGNIFICANT_GAIN"
                detail = (
                    f"Measured {eff_sp_med:.3f}x vs session baseline (95% CI={eff_sp_ci}, distinguishable={stat_dist}) "
                    f"did not significantly beat current best {cur_best_sp:.3f}x (CI95={best_ci})"
                    if eff_sp_med is not None
                    else "No measurable speedup over current best"
                )

        self.state["calibrator"] = cal.to_dict()
        rec = {
            "iteration": len(self.state["history"]) + 1,
            "candidate_id": candidate_id,
            "status": status,
            "detail": detail,
            "pattern_sig": pattern_sig,
            "tags": list(tags),
            "notes": notes,
            "est_latency_us": round(cand_est_us, 4) if cand_est_us is not None else None,
            "measured_median_us": round(cand_med_us, 4) if cand_med_us is not None else None,
            "speedup_vs_baseline_x": round(eff_sp_med, 4) if eff_sp_med is not None else None,
            "speedup_ci95_x": list(eff_sp_ci) if eff_sp_ci is not None else None,
            "statistically_distinguishable": stat_dist,
            "parity_passed": parity_passed,
            "timing_valid": timing_valid,
            "evidence_tier": val_tier,
            "hardware_evidence": _sanitize_json(dict(hw_evidence_summary)) if hw_evidence_summary else None,
            "error_localization": _sanitize_json(dict(error_localization_summary)) if error_localization_summary else None,
        }
        self.state["history"].append(rec)
        ev_kw = dict(diag_evidence) if isinstance(diag_evidence, Mapping) else {}
        has_diag_ev = any(v is not None for v in ev_kw.values())
        cand_diag: dict[str, Any] | None = None
        if status == "PROMOTED_NEW_BEST":
            diag = self.diagnose(gpu_override=expected_device_override, **ev_kw)
        else:
            diag = self.diagnose(gpu_override=expected_device_override)
            if has_diag_ev:
                cand_an_for_diag: Mapping[str, Any] | None = cand_analysis if isinstance(cand_analysis, Mapping) else None
                if cand_an_for_diag is None and cand_est_us is not None and cand_est_us > 0.0:
                    cand_an_for_diag = {
                        ("T_stage_fwd_us" if bool(cfg["eval_mode"]) else "T_stage_train_us"): cand_est_us,
                        "bound": cand_bound,
                    }
                meas_trusted_for_diag = bool(
                    timing_valid
                    and parity_checked
                    and parity_passed
                    and cand_med_us is not None
                    and cand_med_us > 0.0
                    and status not in ("REJECTED_PARITY_FAILED", "INVALID_MEASUREMENT", "ACCEPTED_PARITY_UNCHECKED")
                )
                cand_diag = diagnose_optimization_gap(
                    gpu=self._gpu(expected_device_override),
                    dtype=str(cfg["dtype"]),
                    eval_mode=bool(cfg["eval_mode"]),
                    opt_plan=cand_opt_plan if isinstance(cand_opt_plan, Mapping) else None,
                    analysis=cand_an_for_diag,
                    measured_latency_us=(float(cand_med_us) if meas_trusted_for_diag else None),
                    history=self.state.get("history") or [],
                    target_efficiency=float(cfg["target_efficiency"]),
                    patience_no_gain=int(cfg["patience_no_gain"]),
                    min_remaining_headroom_x=float(cfg["min_remaining_headroom_x"]),
                    **ev_kw,
                )
                cand_diag["candidate_status"] = status
                cand_diag["measurement_valid"] = meas_trusted_for_diag
        out_res = {
            "record": copy.deepcopy(rec),
            "best_candidate": copy.deepcopy(self.state["best_candidate"]),
            "calibrator": copy.deepcopy(cal.fit_parameters()),
            "stopping_decision": copy.deepcopy(diag["stopping_decision"]),
            "next_actions": copy.deepcopy(diag["next_actions"][:3]),
        }
        if cand_diag is not None:
            out_res["candidate_diagnosis"] = _sanitize_json(cand_diag)
        if error_localization_summary:
            out_res["error_localization"] = _sanitize_json(dict(error_localization_summary))
        return out_res

    @staticmethod
    def _is_cpu_profile(gpu_obj: GPU, cfg: Mapping[str, Any] | None = None) -> bool:
        vendor_l = str(gpu_obj.vendor or "").strip().lower()
        arch_l = str(gpu_obj.arch or "").strip().lower()
        name_l = str(gpu_obj.name or "").strip().lower()
        cfg_dev_l = str((cfg or {}).get("device_name") or "").strip().lower()
        return bool(
            vendor_l == "cpu"
            or "cpu" in arch_l
            or "cpu" in name_l
            or "cpu" in cfg_dev_l
            or (arch_l == "generic" and vendor_l in ("", "generic", "cpu"))
        )

    def evaluate_candidate(
        self,
        candidate_id: str,
        candidate_model: nn.Module,
        *,
        baseline_model: nn.Module,
        example_input: Any,
        backend: str | None = None,
        warmup: int = 4,
        iters: int = 12,
        flush_l2: bool = True,
        allow_shared_gpu: bool = False,
        allow_unisolated_module: bool = False,
        check_parity: bool = True,
        rtol: float | None = None,
        atol: float | None = None,
        seed: int = 0,
        ptx_source: str | Path | None = None,
        ptxas_log: str | Path | None = None,
        ncu_csv: str | Path | Mapping[str, Any] | None = None,
        sass_dump: str | Path | Mapping[str, Any] | None = None,
        inductor_cache: str | Path | Mapping[str, Any] | None = None,
        notes: str = "",
        tags: Sequence[str] = (),
        force_skip_prune: bool = False,
        gpu_override: GPU | str | Path | None = None,
        baseline_source_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Full closed-loop step: zero-GPU prune -> optional HW audit -> isolated paired bench -> update state."""
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        cid = candidate_id.strip()
        base_gpu = self._gpu(None)
        if gpu_override is not None and self._gpu(gpu_override) != base_gpu:
            raise ValueError(
                f"gpu_override ({self._gpu(gpu_override).name}) differs from persisted session GPU ({base_gpu.name}); "
                "create a separate OptimizationSession for a different target GPU"
            )
        cfg = self.state["config"]
        base_wl = self.state["baseline"].get("workload_identity")
        if not isinstance(base_wl, Mapping) or any(
            not isinstance(base_wl.get(k), str) or not str(base_wl.get(k)).strip()
            for k in ("input_shape_digest", "input_layout_digest", "baseline_class")
        ):
            raise ValueError("Persisted session baseline is missing workload_identity authentication")
        sup_wl = build_workload_identity(
            baseline_model, example_input, dtype=str(cfg["dtype"]), eval_mode=bool(cfg["eval_mode"])
        )
        for wl_k in ("input_shape_digest", "input_layout_digest", "baseline_class", "baseline_param_count", "baseline_param_digest"):
            if sup_wl.get(wl_k) != base_wl.get(wl_k):
                raise ValueError(
                    f"Supplied baseline_model/example_input conflicts with persisted session baseline ({wl_k} mismatch)"
                )
        base_cd = self.state["baseline"].get("code_digest")
        if not isinstance(base_cd, str) or not base_cd.strip():
            raise ValueError("Persisted session baseline is missing code_digest authentication")
        if _compute_module_code_digest(baseline_model) != base_cd:
            raise ValueError(
                "Supplied baseline_model conflicts with persisted session baseline (code_digest mismatch)"
            )
        base_bd = self.state["baseline"].get("buffer_digest")
        base_bd_meta = bool(self.state["baseline"].get("buffer_digest_meta", False))
        sup_bd = _compute_module_buffer_digest(baseline_model)
        if base_bd is not None:
            if sup_bd is None or sup_bd != base_bd:
                raise ValueError(
                    "Supplied baseline_model conflicts with persisted session baseline (buffer_digest mismatch)"
                )
        else:
            if not base_bd_meta:
                raise ValueError(
                    "Persisted session baseline is missing buffer_digest authentication"
                )
            raise ValueError(
                "Session baseline was initialized with unmaterialized meta buffers/tensors; recreate the session with a materialized baseline_model before running evaluate_candidate"
            )
        base_src_sha = self.state["baseline"].get("source_sha256")
        if isinstance(base_src_sha, str) and base_src_sha.strip():
            if not (isinstance(baseline_source_sha256, str) and baseline_source_sha256.strip()):
                raise ValueError(
                    "Session baseline requires baseline_source_sha256 authentication, but none was supplied"
                )
            if str(baseline_source_sha256).strip() != base_src_sha.strip():
                raise ValueError(
                    "Supplied baseline source file conflicts with persisted session baseline (source_sha256 mismatch)"
                )
        is_cpu_sess = self._is_cpu_profile(base_gpu, cfg)
        eff_backend = backend
        if is_cpu_sess:
            if eff_backend is None:
                eff_backend = "cpu"
            elif str(eff_backend).strip().lower() != "cpu":
                raise ValueError(
                    f"CPU session ({base_gpu.name}) cannot execute benchmark on non-CPU backend={eff_backend!r}"
                )
        else:
            if eff_backend is not None and str(eff_backend).strip().lower() == "cpu":
                raise ValueError(
                    f"GPU session ({base_gpu.name}) cannot execute benchmark on CPU backend={eff_backend!r}"
                )
            if eff_backend is None:
                if torch.cuda.is_available():
                    eff_backend = "cuda"
                elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                    eff_backend = "mps"
                else:
                    raise ValueError(
                        f"GPU session ({base_gpu.name}) requires a matching GPU backend, but no CUDA/MPS accelerator is available"
                    )
            if str(eff_backend).strip().lower().startswith("cuda"):
                if not torch.cuda.is_available():
                    raise ValueError(
                        f"GPU session ({base_gpu.name}) requested backend={eff_backend!r}, but CUDA is unavailable"
                    )
                bk_s = str(eff_backend).strip().lower()
                dev_i = int(bk_s.split(":", 1)[1]) if ":" in bk_s else torch.cuda.current_device()
                act_dev_name = torch.cuda.get_device_name(dev_i)
                if not _gpu_devices_match(base_gpu.name, act_dev_name):
                    raise ValueError(
                        f"Active CUDA device {act_dev_name!r} does not match persisted session GPU {base_gpu.name!r}"
                    )
        cand_spec = {"id": cid, "model": candidate_model, "tags": list(tags), "notes": notes}
        pat_sig = _candidate_pattern_signature(cand_spec, dtype=str(cfg["dtype"]))

        # Step 1: Zero-GPU pre-flight prune
        cand_est_us: float | None = None
        cand_bound = "unknown"
        if not force_skip_prune:
            pr = self.prune(
                [cand_spec],
                example_input=example_input,
                top_k=1,
                min_expected_speedup_x=float(cfg["min_expected_speedup_x"]),
                gpu_override=gpu_override,
                baseline_model=baseline_model,
            )
            if not pr["kept"]:
                pruned_info = pr["pruned"][0]
                rec = {
                    "iteration": len(self.state["history"]) + 1,
                    "candidate_id": cid,
                    "status": "PRUNED_BEFORE_GPU",
                    "detail": f"{pruned_info.get('prune_reason')}: {pruned_info.get('prune_detail')}",
                    "pattern_sig": pat_sig,
                    "tags": list(tags),
                    "notes": notes,
                    "est_latency_us": pruned_info.get("est_latency_us"),
                    "measured_median_us": None,
                    "speedup_vs_baseline_x": None,
                    "speedup_ci95_x": None,
                    "statistically_distinguishable": False,
                    "parity_passed": None,
                    "timing_valid": False,
                    "evidence_tier": "STATIC_PRUNED",
                    "hardware_evidence": None,
                }
                self.state["history"].append(rec)
                diag = self.diagnose(gpu_override=gpu_override)
                return {
                    "record": copy.deepcopy(rec),
                    "pruned": copy.deepcopy(pruned_info),
                    "best_candidate": copy.deepcopy(self.state["best_candidate"]),
                    "calibrator": copy.deepcopy(self._calibrator().fit_parameters()),
                    "stopping_decision": copy.deepcopy(diag["stopping_decision"]),
                    "next_actions": copy.deepcopy(diag["next_actions"][:3]),
                }
            kept_info = pr["kept"][0]
            cand_est_us = _opt_finite_nonneg(kept_info.get("est_latency_us_raw", kept_info.get("est_latency_us")))
            cand_bound = str(kept_info.get("binding") or "unknown")
        else:
            try:
                c_an_tmp = analyze(
                    candidate_model,
                    example_input,
                    self._gpu(gpu_override),
                    dtype=str(cfg["dtype"]),
                    eval_mode=bool(cfg["eval_mode"]),
                )
                cand_est_us = _extract_primary_est_us(c_an_tmp, eval_mode=bool(cfg["eval_mode"]))
                cand_bound = _normalize_bound_label(c_an_tmp.get("binding") or c_an_tmp.get("bound"))
            except Exception:
                cand_est_us = None

        cand_an_full: dict[str, Any] | None = None
        cand_opt_full: dict[str, Any] | None = None
        try:
            gpu_eff = self._gpu(gpu_override)
            cand_an_full = analyze(
                candidate_model,
                example_input,
                gpu_eff,
                dtype=str(cfg["dtype"]),
                eval_mode=bool(cfg["eval_mode"]),
            )
            cand_opt_full = optimize_module(
                candidate_model,
                example_input,
                gpu=gpu_eff,
                dtype=str(cfg["dtype"]),
                depth="kernel",
                eval_mode=bool(cfg["eval_mode"]),
                include_backward=not bool(cfg["eval_mode"]),
                memory_budget_mb=cfg.get("memory_budget_mb") if not bool(cfg["eval_mode"]) else None,
                max_regs_per_thread=int(cfg["max_regs_per_thread"]),
            )
        except Exception:
            pass

        # Step 2: Optional PTX/ptxas/NCU/SASS/cache audit
        hw_sum: dict[str, Any] | None = None
        if any(x is not None for x in (ptx_source, ptxas_log, ncu_csv, sass_dump, inductor_cache)):
            hw_sum = {}
            if ptx_source is not None:
                pa = audit_ptx_performance(ptx_source, device=self._gpu(gpu_override), ptxas_log=ptxas_log)
                hw_sum["ptx_high_severity_findings"] = int(pa.get("high_severity_count") or 0)
                hw_sum["ptx_status"] = pa.get("status")
            if any(x is not None for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log)):
                rc = reconcile_hardware_evidence(
                    dict(cand_opt_full) if isinstance(cand_opt_full, Mapping) else None,
                    ncu_csv=ncu_csv,
                    sass_dump=sass_dump,
                    inductor_cache=inductor_cache,
                    ptxas_log=ptxas_log,
                    device=self._gpu(gpu_override),
                )
                hw_sum["reconcile_summary"] = rc.get("summary")

        # Step 3: Isolated anti-cheat paired benchmark
        bench_rep = benchmark_pair(
            baseline_model,
            candidate_model,
            example_input,
            dtype=str(cfg["dtype"]),
            backend=eff_backend,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
            allow_shared_gpu=allow_shared_gpu,
            allow_unisolated_module=allow_unisolated_module,
            check_parity=check_parity,
            rtol=rtol,
            atol=atol,
            seed=seed,
            eval_mode=bool(cfg["eval_mode"]),
            label_baseline=str(self.state["baseline"]["label"]),
            label_candidate=cid,
        )
        # Step 4: Automatic error localization when parity gate fails
        err_loc_sum: dict[str, Any] | None = None
        par_rep = bench_rep.get("parity") if isinstance(bench_rep.get("parity"), Mapping) else {}
        if bench_rep.get("ok") and par_rep.get("checked") is True and par_rep.get("passed") is False:
            try:
                from .error_locator import locate_operator_error

                el = locate_operator_error(
                    baseline_model,
                    candidate_model,
                    example_input,
                    dtype=str(cfg["dtype"]),
                    backend=eff_backend,
                    rtol=rtol,
                    atol=atol,
                    eval_mode=bool(cfg["eval_mode"]),
                    seed=seed,
                    ptx_source=ptx_source,
                )
                err_loc_sum = {
                    "summary": el.get("summary"),
                    "worst_output_witness": el.get("worst_output_witness"),
                    "first_divergence_layer": (el.get("layer_localization") or {}).get("first_divergence_layer"),
                    "causal_interventions": (el.get("layer_localization") or {}).get("causal_interventions"),
                    "root_cause_attribution": el.get("root_cause_attribution"),
                    "recommendations": el.get("recommendations"),
                }
            except Exception:
                err_loc_sum = None

        return self._record_verified_bench(
            candidate_id=cid,
            bench_rep=bench_rep,
            cand_est_us=cand_est_us,
            cand_bound=cand_bound,
            pattern_sig=pat_sig,
            tags=tags,
            notes=notes,
            require_workload_binding=False,
            expected_device_override=gpu_override,
            diag_evidence={
                "ptx_source": ptx_source,
                "ptxas_log": ptxas_log,
                "ncu_csv": ncu_csv,
                "sass_dump": sass_dump,
                "inductor_cache": inductor_cache,
            },
            cand_analysis=cand_an_full,
            cand_opt_plan=cand_opt_full,
            hw_evidence_summary=hw_sum,
            error_localization_summary=err_loc_sum,
        )

    def record_external_bench(
        self,
        candidate_id: str,
        bench_report: Mapping[str, Any],
        *,
        est_latency_us: float | None = None,
        bound: str = "unknown",
        tags: Sequence[str] = (),
        notes: str = "",
    ) -> dict[str, Any]:
        """Ingest an externally run `benchmark_pair` JSON report (validated via `validate_bench_report`)."""
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        cid = candidate_id.strip()
        if not isinstance(bench_report, Mapping):
            raise TypeError("bench_report must be a mapping")
        cfg = self.state["config"]
        pat_sig = _candidate_pattern_signature({"id": cid, "kind": "external", "tags": list(tags)}, dtype=str(cfg["dtype"]))
        return self._record_verified_bench(
            candidate_id=cid,
            bench_rep=bench_report,
            cand_est_us=_opt_finite_nonneg(est_latency_us),
            cand_bound=_normalize_bound_label(bound),
            pattern_sig=pat_sig,
            tags=tags,
            notes=notes,
            require_workload_binding=True,
        )

    def summary(self) -> dict[str, Any]:
        pt = self.state.get("pruning_totals") or {}
        seen_n = int(pt.get("total_candidates_seen", 0))
        pruned_n = int(pt.get("total_pruned", 0))
        cal = self._calibrator().fit_parameters()
        diag = self.state.get("latest_diagnosis") or {}
        return copy.deepcopy(
            {
                "schema_version": self.state["schema_version"],
                "state_path": str(self.state_path),
                "device": self.state["config"]["device_name"],
                "arch": self.state["config"]["arch"],
                "dtype": self.state["config"]["dtype"],
                "eval_mode": self.state["config"]["eval_mode"],
                "iterations": len(self.state.get("history") or []),
                "baseline_est_us": self.state["baseline"].get("est_latency_us"),
                "baseline_measured_us": self.state["baseline"].get("measured_median_us"),
                "best_candidate": self.state["best_candidate"],
                "pruning_efficiency": {
                    "batches_run": int(pt.get("batches_run", 0)),
                    "total_candidates_seen": seen_n,
                    "total_pruned": pruned_n,
                    "gpu_trials_saved_pct": round(100.0 * pruned_n / seen_n, 2) if seen_n > 0 else 0.0,
                },
                "calibrator": cal,
                "blacklisted_patterns": len(self.state.get("failure_blacklist") or []),
                "stopping_decision": diag.get("stopping_decision"),
                "next_actions": (diag.get("next_actions") or [])[:5],
            }
        )


def format_autoloop_report(summary: Mapping[str, Any]) -> str:
    """Render a concise human-readable report for `OptimizationSession.summary()`."""
    best = summary.get("best_candidate") if isinstance(summary.get("best_candidate"), Mapping) else {}
    pe = summary.get("pruning_efficiency") if isinstance(summary.get("pruning_efficiency"), Mapping) else {}
    cal = summary.get("calibrator") if isinstance(summary.get("calibrator"), Mapping) else {}
    stop = summary.get("stopping_decision") if isinstance(summary.get("stopping_decision"), Mapping) else {}
    lines = [
        f"Proofline AutoLoop Session | {summary.get('device')} ({summary.get('arch')}) | dtype={summary.get('dtype')} | iters={summary.get('iterations', 0)}",
        f"  Baseline : est={summary.get('baseline_est_us')} us | measured={summary.get('baseline_measured_us')} us",
        f"  Best     : {best.get('id')} | speedup={best.get('speedup_vs_baseline_x')}x (CI95={best.get('speedup_ci95_x')}) | tier={best.get('evidence_tier')}",
        f"  Pruning  : pruned={pe.get('total_pruned', 0)}/{pe.get('total_candidates_seen', 0)} ({pe.get('gpu_trials_saved_pct', 0.0)}% GPU trials saved) | blacklist={summary.get('blacklisted_patterns', 0)}",
        f"  Calib    : mode={cal.get('mode')} (n={cal.get('n_samples', 0)}) | alpha={cal.get('alpha')} beta={cal.get('beta_us')} us | LOO_MAPE={cal.get('loo_mape_pct')}%",
        f"  Decision : stop={stop.get('should_stop')} ({stop.get('stop_reason')}) — {stop.get('detail')}",
    ]
    acts = summary.get("next_actions") if isinstance(summary.get("next_actions"), list) else []
    if acts:
        lines.append("  Next Actions:")
        for a in acts[:3]:
            if isinstance(a, Mapping):
                lines.append(
                    f"    #{a.get('priority')} [{a.get('evidence_tier')}] {a.get('action_type')} "
                    f"(gap~{a.get('expected_gap_us')} us, est {a.get('expected_speedup_x')}x): {a.get('guidance')}"
                )
    return "\n".join(lines)
