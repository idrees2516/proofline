"""Operator numerical error localization & root-cause attribution (Proofline v2.1).

Answers four concrete questions when a kernel, rewrite, or mixed-precision model
exhibits numerical discrepancy against a reference:

1. **Where in the output?** Exact worst-element witness (output path, tensor
   coordinate `worst_index`, `ref_value`, `cand_value`, `abs_diff`, `rel_diff`,
   `norm_violation`, NaN/Inf/sign-flip breakdown, p99/median distribution).
2. **Which operator / layer caused it?** Aligned `nn.Module` forward-hook trace
   identifying the **First Divergence Layer** and **Worst Error Amplifier**, plus
   **causal counterfactual substitution** (restoring *only* a suspect layer to
   its FP32 reference activation and measuring % drop in end-to-end error).
3. **Why did it happen (controlled ablation buckets)?**
   - `NON_DETERMINISTIC_OR_RACE`: two identical invocations disagree.
   - `SEMANTIC_OR_FORMULA_BUG`: error persists even when candidate runs under
     strict IEEE FP32 (`allow_tf32=False`, `highest`).
   - `PRECISION_ACCUM_OR_DTYPE_LOSS` / `NONFINITE_NAN_OR_OVERFLOW` /
     `SUBNORMAL_FLUSH_OR_UNDERFLOW`: error disappears (or drops >=10x) under FP32.
   - `TF32_MANTISSA_TRUNCATION`: error appears under TF32 matmul/conv and clears
     with IEEE FP32.
4. **Static ULP cross-check (optional PTX / Triton / op DAG)**: compares observed
   error against `ptx_verify`'s theoretical `(lo, hi, atol, rtol)` bound and
   surfaces any Z3 integer-overflow / race / domain / `-inf - (-inf)` NaN bugs.
"""

from __future__ import annotations

from fractions import Fraction
from decimal import Decimal, localcontext
import array
import collections
import contextlib
import copy
import dataclasses
import dis
import enum
import functools
import io
import operator
import sys
import heapq
import inspect
import math
import types
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from .bench import (
    _cast_module_preserve_complex,
    _class_has_unisolated_state,
    _clone_tensor_preserve_storage,
    _collect_all_reachable_tensors,
    _contains_tensor,
    _default_tolerances,
    _has_any_unisolated_reachable_class_state,
    _has_custom_copy_protocol,
    _has_overlapping_distinct_storages,
    _inspect_fn_unisolated_and_writes,
    _is_strictly_immutable,
    _isolated_rng_context,
    _materialize_seeded_graph,
    _parse_bench_dtype_strict,
    _prepare_isolated_target,
    _static_cls_attr,
    _static_dict_items,
    _static_len,
    _static_seq_iter,
    _storage_identity_key,
    _strict_fp32_precision,
    _validate_supported_input_graph,
)
from .meter import materialize_meta_inputs


def _finite_float_or_none(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _safe_float_inf(v: int | float | Fraction) -> float:
    try:
        return float(v)
    except OverflowError:
        return float("inf") if v > 0 else float("-inf")


def _safe_sqrt_pos_fraction(q: Fraction) -> float:
    """Compute `sqrt(q)` for a nonnegative `Fraction` without intermediate `float(q)` overflow/underflow."""
    if q <= 0:
        return 0.0
    k2 = (q.numerator.bit_length() - q.denominator.bit_length()) // 2
    if k2 > 0:
        scaled = q / (1 << (2 * k2))
    elif k2 < 0:
        scaled = q * (1 << (-2 * k2))
    else:
        scaled = q
    s = math.sqrt(float(scaled))
    try:
        out = math.ldexp(s, k2)
        return out if math.isfinite(out) else float("inf")
    except OverflowError:
        return float("inf")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int) and not isinstance(obj, bool) and obj.bit_length() > 14000:
        return _safe_scalar_val(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _sync_device(dev_obj: torch.device) -> None:
    if dev_obj.type == "cuda":
        torch.cuda.synchronize(dev_obj)
    elif dev_obj.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _raw_int(v: int) -> int:
    return v if type(v) is int else int.__int__(v)


def _raw_float(v: float) -> float:
    return v if type(v) is float else float.__float__(v)


def _raw_complex(v: complex) -> complex:
    return v if type(v) is complex else complex(complex.real.__get__(v, complex), complex.imag.__get__(v, complex))


def _raw_str(v: str) -> str:
    return v if type(v) is str else str.__str__(v)


def _raw_bytes(v: bytes) -> bytes:
    return v if type(v) is bytes else bytes.__getitem__(v, slice(None))


def _raw_bytearray_copy(v: bytearray) -> bytearray:
    return bytearray(v) if type(v) is bytearray else bytearray.__getitem__(v, slice(None))


_UNSAFE_DYNAMIC_ESCAPE_NAMES = frozenset(
    {
        "setattr",
        "delattr",
        "attrgetter",
        "methodcaller",
        "setitem",
        "delitem",
        "__getattribute__",
        "__getattr__",
        "__setattr__",
        "__delattr__",
        "__setitem__",
        "__delitem__",
        "__globals__",
        "__builtins__",
        "builtins",
        "__subclasses__",
        "__closure__",
        "__code__",
        "__loader__",
        "__spec__",
        "__traceback__",
        "__context__",
        "__cause__",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "f_trace",
        "tb_frame",
        "tb_next",
        "cell_contents",
        "_getframe",
        "_current_frames",
        "exc_info",
        "get_referrers",
        "get_referents",
        "get_objects",
        "globals",
        "vars",
        "locals",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "__import__",
    }
)
_UNSAFE_DYNAMIC_ESCAPE_OBJS: tuple[Any, ...] = (
    getattr,
    setattr,
    delattr,
    vars,
    globals,
    locals,
    eval,
    exec,
    compile,
    open,
    input,
    breakpoint,
    __import__,
    object.__getattribute__,
    operator.attrgetter,
    operator.methodcaller,
    operator.setitem,
    operator.delitem,
)


def _code_has_unsafe_dynamic_attr_escape(
    root_fn: types.FunctionType,
    _seen_fns: set[int] | None = None,
    _seen_codes: set[int] | None = None,
) -> bool:
    """Reject dynamic/obfuscated `getattr`/`__getattribute__`/`attrgetter`/`methodcaller`/`eval`/`exec` escapes (including nested inside containers/partials/objects) while permitting static literal non-dunder `getattr(var, 'attr'[, simple_default])`."""
    seen_fns = _seen_fns if _seen_fns is not None else set()
    seen_codes = _seen_codes if _seen_codes is not None else set()
    fid = id(root_fn)
    if fid in seen_fns:
        return False
    seen_fns.add(fid)

    def _is_unsafe_escape_obj(val: Any) -> bool:
        for bad_o in _UNSAFE_DYNAMIC_ESCAPE_OBJS:
            if val is bad_o:
                return True
        tv = type(val)
        if _is_obj_in(tv, (operator.methodcaller, operator.attrgetter)):
            return True
        if _is_obj_in(tv, (types.BuiltinFunctionType, types.BuiltinMethodType, types.FunctionType, types.MethodDescriptorType, type)):
            try:
                vname = object.__getattribute__(val, "__name__")
            except Exception:
                vname = None
            if vname in (
                "getattr",
                "setattr",
                "delattr",
                "attrgetter",
                "methodcaller",
                "setitem",
                "delitem",
                "__getattribute__",
                "eval",
                "exec",
                "compile",
                "open",
                "input",
                "breakpoint",
                "__import__",
                "globals",
                "locals",
                "vars",
            ):
                return True
        return False

    seen_escape_objs: set[int] = set()

    def _tree_has_unsafe_escape(root_obj: Any) -> bool:
        np_m_e = sys.modules.get("numpy")
        q_e: list[Any] = [root_obj]
        while q_e:
            cur = q_e.pop()
            t_cur = type(cur)
            if cur is None or _is_obj_in(t_cur, (bool, int, float, complex, str, bytes, range, type(Ellipsis), type(NotImplemented))):
                continue
            if _is_unsafe_escape_obj(cur):
                return True
            cur_mro = _safe_mro(cur)
            if any(_is_obj_in(b, (types.BuiltinFunctionType, types.BuiltinMethodType)) for b in cur_mro):
                if not _is_strictly_immutable(cur):
                    return True
                continue
            cid = id(cur)
            if cid in seen_escape_objs:
                continue
            seen_escape_objs.add(cid)
            if t_cur is types.FunctionType:
                if _code_has_unsafe_dynamic_attr_escape(cur, seen_fns, seen_codes):
                    return True
                continue
            if any(b is types.MethodType for b in cur_mro):
                try:
                    q_e.append(object.__getattribute__(cur, "__func__"))
                    q_e.append(object.__getattribute__(cur, "__self__"))
                except Exception:
                    return True
                continue
            if any(b is functools.partial for b in cur_mro):
                try:
                    q_e.append(functools.partial.func.__get__(cur))
                    q_e.append(functools.partial.args.__get__(cur))
                    q_e.append(functools.partial.keywords.__get__(cur))
                except Exception:
                    return True
            elif any(_is_obj_in(b, (tuple, list, set, frozenset, collections.deque)) for b in cur_mro):
                q_e.extend(_static_seq_iter(cur))
                if _is_obj_in(t_cur, (tuple, list, set, frozenset, collections.deque)):
                    continue
            elif any(b is dict for b in cur_mro):
                for dk, dv in _static_dict_items(cur):
                    q_e.append(dk)
                    q_e.append(dv)
                if t_cur is dict:
                    continue
            elif any(_is_obj_in(b, (torch.Tensor, types.ModuleType, type)) for b in cur_mro):
                continue
            elif np_m_e is not None and any(b is np_m_e.ndarray for b in cur_mro):
                if cur.dtype.hasobject:
                    q_e.extend(cur.flat)
                continue
            elif np_m_e is not None and any(b is np_m_e.void for b in cur_mro):
                if cur.dtype.names:
                    for fn_e in cur.dtype.names:
                        q_e.append(cur[fn_e])
                continue
            elif np_m_e is not None and any(b is np_m_e.generic for b in cur_mro):
                continue
            else:
                dc_fields_e = _static_cls_attr(t_cur, "__dataclass_fields__", None)
                if type(dc_fields_e) is dict:
                    _m_e = object()
                    for fn_e in dc_fields_e.keys():
                        fv_e = _safe_dc_field(cur, fn_e, _m_e)
                        if fv_e is not _m_e:
                            q_e.append(fv_e)
            try:
                cd_e = object.__getattribute__(cur, "__dict__")
            except AttributeError:
                cd_e = None
            if type(cd_e) is dict:
                for dk, dv in _static_dict_items(cd_e):
                    q_e.append(dk)
                    q_e.append(dv)
            for cls_mro_e in cur_mro:
                mro_de = _safe_cls_dict(cls_mro_e)
                slots_e = mro_de.get("__slots__", ())
                if type(slots_e) is str:
                    slots_e = (slots_e,)
                for sname_e in slots_e:
                    if sname_e in ("__dict__", "__weakref__"):
                        continue
                    desc_e = mro_de.get(sname_e)
                    if type(desc_e) is types.MemberDescriptorType:
                        try:
                            q_e.append(desc_e.__get__(cur, t_cur))
                        except AttributeError:
                            pass
        return False

    for cell in root_fn.__closure__ or ():
        try:
            cv = cell.cell_contents
        except ValueError:
            continue
        if _tree_has_unsafe_escape(cv):
            return True
    for dv in _static_seq_iter(root_fn.__defaults__ or ()):
        if _tree_has_unsafe_escape(dv):
            return True
    for _, dv in _static_dict_items(root_fn.__kwdefaults__):
        if _tree_has_unsafe_escape(dv):
            return True

    fn_globs = root_fn.__globals__ if type(root_fn.__globals__) is dict else {}

    def _scan_code(co: types.CodeType) -> bool:
        cid = id(co)
        if cid in seen_codes:
            return False
        seen_codes.add(cid)
        instrs = list(dis.get_instructions(co))
        n_ins = len(instrs)
        for idx_i, ins in enumerate(instrs):
            opn = ins.opname
            arg = ins.argval
            if opn in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF") and type(arg) is str:
                if arg in _UNSAFE_DYNAMIC_ESCAPE_NAMES:
                    return True
                if opn in ("LOAD_GLOBAL", "LOAD_NAME") and arg in fn_globs:
                    gval = fn_globs[arg]
                    if gval is getattr and arg == "getattr":
                        # Explicit `from builtins import getattr` is validated below by the direct-literal check.
                        pass
                    elif _tree_has_unsafe_escape(gval):
                        return True
                if arg == "getattr":
                    # Allow ONLY direct 2-arg or 3-arg `getattr(<simple var>, "<safe non-dunder const str>"[, <simple default>])`.
                    if idx_i + 3 >= n_ins:
                        return True
                    ins_recv = instrs[idx_i + 1]
                    ins_attr = instrs[idx_i + 2]
                    if ins_recv.opname not in ("LOAD_FAST", "LOAD_DEREF", "LOAD_GLOBAL", "LOAD_NAME"):
                        return True
                    if ins_attr.opname != "LOAD_CONST" or not isinstance(ins_attr.argval, str):
                        return True
                    attr_lit = ins_attr.argval
                    if (not attr_lit) or attr_lit.startswith("__") or attr_lit in _UNSAFE_DYNAMIC_ESCAPE_NAMES:
                        return True
                    j = idx_i + 3
                    argc_expected = 2
                    if j < n_ins and instrs[j].opname in (
                        "LOAD_CONST",
                        "LOAD_FAST",
                        "LOAD_DEREF",
                        "BUILD_MAP",
                        "BUILD_LIST",
                        "BUILD_TUPLE",
                    ):
                        if instrs[j].opname.startswith("BUILD_") and instrs[j].arg != 0:
                            return True
                        j += 1
                        argc_expected = 3
                    if j < n_ins and instrs[j].opname == "PRECALL":
                        j += 1
                    if j >= n_ins or instrs[j].opname not in ("CALL", "CALL_FUNCTION") or instrs[j].arg != argc_expected:
                        return True
        for cc in co.co_consts:
            if isinstance(cc, types.CodeType) and _scan_code(cc):
                return True
        return False

    return _scan_code(root_fn.__code__)


def _fn_bytecode_unisolated(fn: types.FunctionType, owner_cls: type | None = None) -> bool:
    """Delegate function bytecode/globals/imports/attr-writes safety inspection to bench.py's audited engine."""
    dummy_cells = tuple(types.CellType(None) for _ in (fn.__closure__ or ())) or None
    shell = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, None, dummy_cells)
    shell.__module__ = fn.__module__
    uniso, _ = _inspect_fn_unisolated_and_writes(
        shell, owner_cls, allow_input_param_writes=False, allow_freevar_cell_writes=True
    )
    if uniso:
        return True
    return _code_has_unsafe_dynamic_attr_escape(fn)


def _safe_mro(obj: Any) -> tuple[type, ...]:
    """Return `type(obj).__mro__` without invoking custom metaclass or instance `__getattribute__`."""
    t_obj = type(obj)
    try:
        return tuple(type.__getattribute__(t_obj, "__mro__"))
    except Exception:
        return ()


def _safe_cls_dict(cls_obj: type) -> dict[str, Any]:
    try:
        d = object.__getattribute__(cls_obj, "__dict__")
        return d if isinstance(d, Mapping) else {}
    except Exception:
        return {}


def _safe_type_name(obj_or_cls: Any) -> str:
    t_obj = type(obj_or_cls)
    c = obj_or_cls if issubclass(t_obj, type) else t_obj
    try:
        return str(type.__getattribute__(c, "__qualname__"))
    except Exception:
        return "<unknown>"


_PRIMITIVE_IMM_TYPES: tuple[type, ...] = (int, float, complex, str, bytes, bool, type(None))


def _type_is_any(obj: Any, allowed: tuple[type, ...]) -> bool:
    """Identity-only type check (`is`, NEVER `==`/`in`) so custom metaclass `__eq__` cannot spoof built-in types."""
    t = type(obj)
    return any(t is a for a in allowed)


def _is_obj_in(val: Any, items: tuple[Any, ...]) -> bool:
    """Identity-only membership check (`is`, NEVER `==`/`in`) for classes, methods, or descriptors."""
    return any(val is it for it in items)


def _safe_dc_field(obj: Any, name: str, default: Any) -> Any:
    """Read a stored dataclass field via `object.__getattribute__` without invoking overridden `__getattribute__`."""
    try:
        return object.__getattribute__(obj, name)
    except AttributeError:
        return default


def _obj_or_meta_has_custom_getattribute(obj: Any) -> bool:
    """Static check for custom instance OR custom metaclass `__getattribute__` without invoking any user hook."""
    cls = type(obj)
    meta = type(cls)

    def _cls_mro_direct(c_obj: type) -> tuple[type, ...]:
        try:
            return tuple(type.__getattribute__(c_obj, "__mro__"))
        except Exception:
            return ()

    if meta is not type:
        if type(meta) is not type:
            return True
        meta_mro = _cls_mro_direct(meta)
        for mm in meta_mro:
            md = _safe_cls_dict(mm)
            if "__getattr__" in md:
                return True
        for mm in meta_mro:
            md = _safe_cls_dict(mm)
            if "__getattribute__" in md:
                if not _is_obj_in(md["__getattribute__"], (type.__getattribute__, object.__getattribute__)):
                    return True
                break
    for mb in _cls_mro_direct(cls):
        mb_meta = type(mb)
        if mb_meta is not type:
            if type(mb_meta) is not type:
                return True
            mb_meta_mro = _cls_mro_direct(mb_meta)
            for mm in mb_meta_mro:
                md = _safe_cls_dict(mm)
                if "__getattr__" in md:
                    return True
            for mm in mb_meta_mro:
                md = _safe_cls_dict(mm)
                if "__getattribute__" in md:
                    if not _is_obj_in(md["__getattribute__"], (type.__getattribute__, object.__getattribute__)):
                        return True
                    break
        bd = _safe_cls_dict(mb)
        if "__getattribute__" in bd:
            return not _is_obj_in(bd["__getattribute__"], (object.__getattribute__, type.__getattribute__))
    return False


def _module_tree_has_custom_metaclass_getattribute(root_mod: nn.Module) -> bool:
    seen_m: set[int] = set()
    stack_m: list[Any] = [root_mod]
    while stack_m:
        cur = stack_m.pop()
        cid = id(cur)
        if cid in seen_m:
            continue
        seen_m.add(cid)
        if _obj_or_meta_has_custom_getattribute(cur):
            return True
        try:
            d = object.__getattribute__(cur, "__dict__")
        except Exception:
            d = None
        if isinstance(d, dict):
            sub_reg = dict.get(d, "_modules")
            if isinstance(sub_reg, dict):
                for _, sm in _static_dict_items(sub_reg):
                    if sm is not None:
                        stack_m.append(sm)
    return False


def _clone_callable_isolated(
    fn: nn.Module | Callable[..., Any],
    dev: torch.device,
    target_dt: torch.dtype,
    *,
    eval_mode: bool,
    allow_unisolated_callable: bool = False,
) -> tuple[nn.Module | Callable[..., Any], str]:
    # Delegate nn.Module isolation to bench.py's audited _prepare_isolated_target (handles class state,
    # hooks, properties, overridden train/_apply, plain tensor attrs, alias topology, and disjointness).
    if _is_obj_in(nn.Module, _safe_mro(fn)):
        if _module_tree_has_custom_metaclass_getattribute(fn):
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate module {_safe_type_name(fn)!r}: "
                    "custom __getattribute__ or custom metaclass __getattribute__"
                )
            return fn, "nn_module_unisolated_shared"
        prep_mod, prep_iso = _prepare_isolated_target(
            fn, dev, target_dt, eval_mode, allow_unisolated_module=allow_unisolated_callable
        )
        if prep_mod is None:
            if not allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate module {_safe_type_name(fn)!r}: {prep_iso}")
            return fn, "nn_module_unisolated_shared"
        return prep_mod, ("nn_module_isolated_clone" if prep_iso == "ISOLATED_CLONE" else "nn_module_unisolated_shared")

    class _CycleRef:
        __slots__ = ("target_id",)

        def __init__(self, target_id: int) -> None:
            self.target_id = target_id

    memo: dict[int, Any] = {}
    tensor_cache: dict[int, torch.Tensor] = {}
    storage_memo: dict[tuple[Any, ...], Any] = {}
    storage_dtypes_seen: dict[tuple[Any, ...], set[torch.dtype]] = {}
    base_clone_memo: dict[int, torch.Tensor] = {}
    obj_nd_roots: dict[int, int] = {}
    adapt_memo: dict[int, Any] = {}
    adapt_seen: set[int] = set()
    prepared_module_ids: set[int] = set()
    ambiguous_set_orig_ids: set[int] = set()
    keepalive: list[Any] = []
    shared_unisolated = [False]

    def _is_safe_immutable_identity(obj: Any) -> bool:
        return bool(_is_strictly_immutable(obj))

    def _is_safe_type_hint_annotation(obj: Any, _seen: set[int] | None = None) -> bool:
        if _type_is_any(obj, _PRIMITIVE_IMM_TYPES):
            return True
        seen = _seen if _seen is not None else set()
        oid = id(obj)
        if oid in seen:
            return True
        seen.add(oid)
        if isinstance(obj, type):
            return not _class_has_unisolated_state(obj)
        union_t = getattr(types, "UnionType", ())
        if isinstance(obj, types.GenericAlias) or (union_t and isinstance(obj, union_t)):
            orig = getattr(obj, "__origin__", None)
            if orig is not None and not _is_safe_type_hint_annotation(orig, seen):
                return False
            return all(_is_safe_type_hint_annotation(a, seen) for a in getattr(obj, "__args__", ()))
        if str(getattr(type(obj), "__module__", "") or "") == "typing":
            orig = getattr(obj, "__origin__", None)
            if orig is not None and not _is_safe_type_hint_annotation(orig, seen):
                return False
            meta = getattr(obj, "__metadata__", None)
            if meta is not None and not all(_is_safe_type_hint_annotation(m, seen) for m in meta):
                return False
            args_t = getattr(obj, "__args__", ())
            if isinstance(args_t, tuple):
                return all(_is_safe_type_hint_annotation(a, seen) for a in args_t)
            return True
        if obj is Ellipsis:
            return True
        return False

    def _has_custom_getattribute(obj: Any) -> bool:
        cls = type(obj)
        meta = type(cls)
        if meta is not type:
            if type(meta) is not type:
                return True
            try:
                meta_mro = type.__getattribute__(meta, "__mro__")
            except Exception:
                return True
            meta_ga = None
            for mb in meta_mro:
                try:
                    mb_dict = object.__getattribute__(mb, "__dict__")
                except Exception:
                    return True
                if "__getattr__" in mb_dict:
                    return True
            for mb in meta_mro:
                try:
                    mb_dict = object.__getattribute__(mb, "__dict__")
                except Exception:
                    return True
                if "__getattribute__" in mb_dict:
                    meta_ga = mb_dict["__getattribute__"]
                    break
            if not _is_obj_in(meta_ga, (type.__getattribute__, object.__getattribute__)):
                return True
        try:
            cls_mro = type.__getattribute__(cls, "__mro__")
        except Exception:
            return True
        ga = None
        for b in cls_mro:
            b_meta = type(b)
            if b_meta is not type:
                if type(b_meta) is not type:
                    return True
                try:
                    bm_mro = type.__getattribute__(b_meta, "__mro__")
                except Exception:
                    return True
                for bm in bm_mro:
                    try:
                        bm_dict = object.__getattribute__(bm, "__dict__")
                    except Exception:
                        return True
                    if "__getattr__" in bm_dict:
                        return True
                for bm in bm_mro:
                    try:
                        bm_dict = object.__getattribute__(bm, "__dict__")
                    except Exception:
                        return True
                    if "__getattribute__" in bm_dict:
                        if not _is_obj_in(bm_dict["__getattribute__"], (type.__getattribute__, object.__getattribute__)):
                            return True
                        break
            try:
                b_dict = object.__getattribute__(b, "__dict__")
            except Exception:
                return True
            if "__getattr__" in b_dict:
                if not (b is nn.Module and b_dict["__getattr__"] is nn.Module.__getattr__):
                    return True
            if ga is None and "__getattribute__" in b_dict:
                ga = b_dict["__getattribute__"]
        if ga is object.__getattribute__:
            return False
        if isinstance(ga, types.WrapperDescriptorType):
            owner_t = getattr(ga, "__objclass__", None)
            try:
                owner_mod = str(type.__getattribute__(owner_t, "__module__") or "") if isinstance(owner_t, type) else ""
            except Exception:
                owner_mod = ""
            if (
                _is_obj_in(owner_t, (object, dict, list, tuple, set, frozenset, str, bytes, int, float, complex, bool, type(None), slice, range, Fraction, Decimal, functools.partial, types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.ModuleType, type))
                or (isinstance(owner_t, type) and issubclass(owner_t, torch.Tensor))
                or owner_mod in ("builtins", "collections", "_collections", "decimal", "fractions", "functools", "numpy", "torch", "torch.nn", "torch.nn.modules.module", "torch.nn.parameter", "re", "weakref")
                or owner_mod.startswith("numpy.")
            ):
                return False
        return True

    def _collect_stateful_ids(root: Any) -> tuple[set[int], bool]:
        out_ids: set[int] = set()
        seen: set[int] = set()
        has_custom_ga = False
        q: list[Any] = [root]
        while q:
            cur = q.pop()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            if _has_custom_getattribute(cur):
                has_custom_ga = True
                out_ids.add(cid)
                try:
                    cur_dict = object.__getattribute__(cur, "__dict__")
                except AttributeError:
                    cur_dict = None
                if isinstance(cur_dict, dict):
                    q.extend(v_d for _, v_d in _static_dict_items(cur_dict))
                for cls_mro in _safe_mro(cur):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                q.append(desc.__get__(cur, type(cur)))
                            except AttributeError:
                                pass
                continue
            if (
                isinstance(cur, (types.ModuleType, type, types.FunctionType))
                or _type_is_any(cur, _PRIMITIVE_IMM_TYPES)
                or torch.is_tensor(cur)
                or _is_safe_immutable_identity(cur)
            ):
                continue
            if isinstance(cur, types.BuiltinFunctionType):
                b_s = getattr(cur, "__self__", None)
                if b_s is None or isinstance(b_s, (types.ModuleType, type)):
                    continue
            if isinstance(cur, (tuple, frozenset)):
                if not _type_is_any(cur, (tuple, frozenset)):
                    out_ids.add(cid)
                q.extend(_static_seq_iter(cur))
                if _type_is_any(cur, (tuple, frozenset)):
                    continue
            elif isinstance(cur, (list, set, collections.deque)):
                out_ids.add(cid)
                q.extend(_static_seq_iter(cur))
                if _type_is_any(cur, (list, set, collections.deque)):
                    continue
            elif isinstance(cur, dict):
                out_ids.add(cid)
                if isinstance(cur, collections.defaultdict):
                    try:
                        df_cur = object.__getattribute__(cur, "default_factory")
                    except Exception:
                        df_cur = None
                    if df_cur is not None:
                        q.append(df_cur)
                for dk_c, dv_c in _static_dict_items(cur):
                    q.append(dk_c)
                    q.append(dv_c)
                if _type_is_any(cur, (dict, collections.defaultdict, collections.OrderedDict)):
                    continue
            else:
                out_ids.add(cid)
            try:
                cur_dict = object.__getattribute__(cur, "__dict__")
            except AttributeError:
                cur_dict = None
            if isinstance(cur_dict, dict):
                q.extend(v_d for _, v_d in _static_dict_items(cur_dict))
            for cls_mro in _safe_mro(cur):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            q.append(desc.__get__(cur, type(cur)))
                        except AttributeError:
                            pass
        return out_ids, has_custom_ga

    active_immutable: set[int] = set()
    deferred_patches: list[Callable[[], None]] = []

    _NN_SKIP_ATTRS = frozenset(
        {
            "_parameters",
            "_buffers",
            "_modules",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_forward_hooks",
            "_forward_pre_hooks",
            "_forward_hooks_with_kwargs",
            "_forward_hooks_always_called",
            "_state_dict_hooks",
            "_state_dict_pre_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
            "_non_persistent_buffers_set",
        }
    )

    def _register_prepared_module_tensors(orig_mod: nn.Module, prep_mod: nn.Module) -> None:
        """Map original module parameters/buffers/attributes (including nested module-owned objects) to their isolated clones so closure-captured aliases stay intact."""
        def _bind_tensor_pair(orig_t: torch.Tensor, cloned_t: torch.Tensor) -> None:
            if not (torch.is_tensor(orig_t) and torch.is_tensor(cloned_t)):
                return
            oid_t = id(orig_t)
            cid_t = id(cloned_t)
            keepalive.append(orig_t)
            keepalive.append(cloned_t)
            tensor_cache[oid_t] = cloned_t
            tensor_cache[cid_t] = cloned_t
            memo[oid_t] = cloned_t
            memo[cid_t] = cloned_t
            if orig_t._base is None:
                base_clone_memo[oid_t] = cloned_t
                base_clone_memo[cid_t] = cloned_t
            try:
                st_k = _storage_identity_key(orig_t) or ("fallback", oid_t, str(orig_t.device))
                dt_use = target_dt if orig_t.is_floating_point() else orig_t.dtype
                c_st = cloned_t.untyped_storage()
                if dt_use == orig_t.dtype:
                    skey = ("raw", st_k, str(dev))
                    if skey not in storage_memo:
                        storage_memo[skey] = torch.empty(0, dtype=torch.uint8, device=cloned_t.device).set_(
                            c_st, 0, (c_st.nbytes(),), (1,)
                        )
                else:
                    ckey = ("cast", st_k, orig_t.dtype, dt_use, str(dev))
                    if ckey not in storage_memo:
                        eb = max(1, cloned_t.element_size())
                        storage_memo[ckey] = torch.empty(0, dtype=dt_use, device=cloned_t.device).set_(
                            c_st, 0, (c_st.nbytes() // eb,), (1,)
                        )
            except Exception:
                pass

        seen_obj_pairs: set[tuple[int, int]] = set()
        seen_mod_pairs: set[tuple[int, int]] = set()
        deferred_set_pairs: list[tuple[Any, Any]] = []

        def _safe_elem_sig(el: Any, depth: int = 0, seen_s: set[int] | None = None) -> Any:
            if depth >= 4:
                return ("<depth>", _safe_type_name(el))
            if el is None or _type_is_any(el, (bool, int, str, bytes)):
                return (type(el).__qualname__, el)
            if type(el) is float:
                return ("float", "nan") if math.isnan(el) else ("float", el, math.copysign(1.0, el))
            if type(el) is complex:
                re_k = "nan" if math.isnan(el.real) else (el.real, math.copysign(1.0, el.real))
                im_k = "nan" if math.isnan(el.imag) else (el.imag, math.copysign(1.0, el.imag))
                return ("complex", re_k, im_k)
            if type(el) is bytearray:
                return ("bytearray", bytes(el[:64]), len(el))
            if torch.is_tensor(el):
                return (
                    "tensor",
                    tuple(el.shape),
                    bool(el.is_floating_point()),
                    str(el.dtype) if not el.is_floating_point() else "fp",
                    str(el.layout),
                )
            if _has_custom_getattribute(el):
                return ("<custom_ga>", _safe_type_name(el))
            ss = seen_s if seen_s is not None else set()
            eid = id(el)
            if eid in ss:
                return ("<cycle>", _safe_type_name(el))
            ss = ss | {eid}
            if isinstance(el, (tuple, list, collections.deque)):
                seq_items = list(_static_seq_iter(el))[:16]
                return (type(el).__qualname__, _static_len(el), tuple(_safe_elem_sig(x, depth + 1, ss) for x in seq_items))
            if isinstance(el, dict):
                dict_items = list(_static_dict_items(el))[:16]
                items_s = sorted(
                    ((_safe_elem_sig(k, depth + 1, ss), _safe_elem_sig(v, depth + 1, ss)) for k, v in dict_items),
                    key=lambda kv: repr(kv[0]),
                )
                return (type(el).__qualname__, _static_len(el), tuple(items_s))
            if isinstance(el, (set, frozenset)):
                return (type(el).__qualname__, _static_len(el))
            parts_s: list[tuple[str, Any]] = []
            try:
                ed = object.__getattribute__(el, "__dict__")
            except AttributeError:
                ed = None
            if isinstance(ed, dict):
                for ek, ev in sorted(
                    _static_dict_items(ed),
                    key=lambda kv: kv[0] if type(kv[0]) is str else f"<key:{_safe_type_name(kv[0])}>",
                ):
                    ek_s = ek if type(ek) is str else f"<key:{_safe_type_name(ek)}>"
                    parts_s.append((ek_s, _safe_elem_sig(ev, depth + 1, ss)))
            for cls_mro in _safe_mro(el):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            sv = desc.__get__(el, type(el))
                        except AttributeError:
                            continue
                        parts_s.append((str(sname), _safe_elem_sig(sv, depth + 1, ss)))
            return (_safe_type_name(el), tuple(parts_s))

        def _bind_object_pair(o_obj: Any, p_obj: Any) -> None:
            if o_obj is None or p_obj is None:
                return
            if torch.is_tensor(o_obj) and torch.is_tensor(p_obj):
                _bind_tensor_pair(o_obj, p_obj)
                return
            if o_obj is p_obj or type(o_obj) is not type(p_obj):
                return
            if issubclass(type(o_obj), nn.Module):
                _bind_module_tree(o_obj, p_obj)
                return
            if (
                isinstance(
                    o_obj,
                    (
                        bool,
                        int,
                        float,
                        complex,
                        str,
                        bytes,
                        types.ModuleType,
                        type,
                        types.FunctionType,
                        types.BuiltinFunctionType,
                        types.BuiltinMethodType,
                    ),
                )
                or _is_safe_immutable_identity(o_obj)
                or _has_custom_getattribute(o_obj)
                or _has_custom_getattribute(p_obj)
            ):
                return
            pk = (id(o_obj), id(p_obj))
            if pk in seen_obj_pairs:
                return
            seen_obj_pairs.add(pk)
            keepalive.append(o_obj)
            keepalive.append(p_obj)
            if id(o_obj) not in memo:
                memo[id(o_obj)] = p_obj
            if type(o_obj) is bytearray:
                return
            np_mod_bp = sys.modules.get("numpy")
            if np_mod_bp is not None and isinstance(o_obj, np_mod_bp.ndarray):
                if type(o_obj) is np_mod_bp.ndarray and (not o_obj.dtype.hasobject):
                    try:
                        root_bp = _numpy_root_base(o_obj, np_mod_bp)
                        p_root_bp = _numpy_root_base(p_obj, np_mod_bp)
                        if root_bp is o_obj and p_root_bp is p_obj:
                            r_lo_bp, r_hi_bp = _np_byte_bounds(np_mod_bp, o_obj)
                            nb_bp = max(0, r_hi_bp - r_lo_bp)
                            if (
                                (o_obj.flags.c_contiguous or o_obj.flags.f_contiguous)
                                and (p_obj.flags.c_contiguous or p_obj.flags.f_contiguous)
                                and int(o_obj.nbytes) == nb_bp
                                and int(p_obj.nbytes) == nb_bp
                            ):
                                bkey_bp = ("np_root", id(o_obj), r_lo_bp, r_hi_bp)
                                if bkey_bp not in storage_memo:
                                    p_u8_bp = (
                                        p_obj.reshape(-1).view(np_mod_bp.uint8)
                                        if p_obj.flags.c_contiguous
                                        else p_obj.T.reshape(-1).view(np_mod_bp.uint8)
                                    )
                                    storage_memo[bkey_bp] = p_u8_bp
                    except Exception:
                        pass
                return
            if isinstance(o_obj, (list, tuple, collections.deque)):
                if _static_len(o_obj) == _static_len(p_obj):
                    for oc, pc in zip(_static_seq_iter(o_obj), _static_seq_iter(p_obj)):
                        _bind_object_pair(oc, pc)
                if _type_is_any(o_obj, (list, tuple, collections.deque)):
                    return
            if isinstance(o_obj, dict):
                if _static_len(o_obj) == _static_len(p_obj):
                    for (ok_d, ov_d), (pk_d, pv_d) in zip(_static_dict_items(o_obj), _static_dict_items(p_obj)):
                        # Never invoke caller-owned key `__hash__`/`__eq__` via `dict.__contains__(p_obj, ok_d)`;
                        # only hash-lookup strictly immutable keys and bind non-immutable keys positionally in deepcopy order.
                        if _is_strictly_immutable(ok_d) and dict.__contains__(p_obj, ok_d):
                            p_val_hit = dict.__getitem__(p_obj, ok_d)
                            if p_val_hit is pv_d:
                                _bind_object_pair(ok_d, pk_d)
                                _bind_object_pair(ov_d, pv_d)
                            else:
                                _bind_object_pair(ov_d, p_val_hit)
                        else:
                            _bind_object_pair(ok_d, pk_d)
                            _bind_object_pair(ov_d, pv_d)
                if type(o_obj) is dict:
                    return
            if isinstance(o_obj, (set, frozenset)):
                deferred_set_pairs.append((o_obj, p_obj))
                if _type_is_any(o_obj, (set, frozenset)):
                    return
            try:
                od = object.__getattribute__(o_obj, "__dict__")
                pd = object.__getattribute__(p_obj, "__dict__")
            except AttributeError:
                od, pd = None, None
            if isinstance(od, dict) and isinstance(pd, dict):
                if _static_len(od) == _static_len(pd):
                    for (ak, av), (pk_a, pv_a) in zip(_static_dict_items(od), _static_dict_items(pd)):
                        if _is_strictly_immutable(ak) and dict.__contains__(pd, ak):
                            _bind_object_pair(av, dict.__getitem__(pd, ak))
                        elif not _is_strictly_immutable(ak):
                            _bind_object_pair(ak, pk_a)
                            _bind_object_pair(av, pv_a)
                else:
                    for ak, av in _static_dict_items(od):
                        if _is_strictly_immutable(ak) and dict.__contains__(pd, ak):
                            _bind_object_pair(av, dict.__getitem__(pd, ak))
            for cls_mro in _safe_mro(o_obj):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            ov = desc.__get__(o_obj, type(o_obj))
                            pv = desc.__get__(p_obj, type(p_obj))
                        except AttributeError:
                            continue
                        _bind_object_pair(ov, pv)

        def _bind_module_tree(o_root: nn.Module, p_root: nn.Module) -> None:
            # Walk module registries statically via object.__getattribute__(..., "__dict__") so overridable
            # methods (modules()/named_parameters()/named_buffers()) are NEVER invoked on caller-owned modules.
            m_stack: list[tuple[nn.Module, nn.Module]] = [(o_root, p_root)]
            while m_stack:
                om, pm = m_stack.pop()
                mpk = (id(om), id(pm))
                if mpk in seen_mod_pairs:
                    continue
                seen_mod_pairs.add(mpk)
                keepalive.append(om)
                keepalive.append(pm)
                memo[id(om)] = pm
                prepared_module_ids.add(id(pm))
                try:
                    om_d = object.__getattribute__(om, "__dict__")
                    pm_d = object.__getattribute__(pm, "__dict__")
                except AttributeError:
                    om_d, pm_d = None, None
                if isinstance(om_d, dict) and isinstance(pm_d, dict):
                    op_reg = dict.get(om_d, "_parameters")
                    pp_reg = dict.get(pm_d, "_parameters")
                    if isinstance(op_reg, dict) and isinstance(pp_reg, dict):
                        for pk, op in _static_dict_items(op_reg):
                            if _is_strictly_immutable(pk) and dict.__contains__(pp_reg, pk):
                                pp_v = dict.__getitem__(pp_reg, pk)
                                if op is not None and pp_v is not None:
                                    _bind_tensor_pair(op, pp_v)
                    ob_reg = dict.get(om_d, "_buffers")
                    pb_reg = dict.get(pm_d, "_buffers")
                    if isinstance(ob_reg, dict) and isinstance(pb_reg, dict):
                        for bk, ob in _static_dict_items(ob_reg):
                            if _is_strictly_immutable(bk) and dict.__contains__(pb_reg, bk):
                                pb_v = dict.__getitem__(pb_reg, bk)
                                if ob is not None and pb_v is not None:
                                    _bind_tensor_pair(ob, pb_v)
                    os_reg = dict.get(om_d, "_modules")
                    ps_reg = dict.get(pm_d, "_modules")
                    if isinstance(os_reg, dict) and isinstance(ps_reg, dict):
                        for mk, osub in _static_dict_items(os_reg):
                            if _is_strictly_immutable(mk) and dict.__contains__(ps_reg, mk):
                                psub = dict.__getitem__(ps_reg, mk)
                                if issubclass(type(osub), nn.Module) and issubclass(type(psub), nn.Module):
                                    m_stack.append((osub, psub))
                    if _static_len(om_d) == _static_len(pm_d):
                        for (ak, av), (pk_m, pv_m) in zip(_static_dict_items(om_d), _static_dict_items(pm_d)):
                            if _is_strictly_immutable(ak):
                                if ak in _NN_SKIP_ATTRS or not dict.__contains__(pm_d, ak):
                                    continue
                                _bind_object_pair(av, dict.__getitem__(pm_d, ak))
                            else:
                                _bind_object_pair(ak, pk_m)
                                _bind_object_pair(av, pv_m)
                    else:
                        for ak, av in _static_dict_items(om_d):
                            if (not _is_strictly_immutable(ak)) or ak in _NN_SKIP_ATTRS or not dict.__contains__(pm_d, ak):
                                continue
                            _bind_object_pair(av, dict.__getitem__(pm_d, ak))
                for cls_mro in _safe_mro(om):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__") or sname in _NN_SKIP_ATTRS:
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                ov = desc.__get__(om, type(om))
                                pv = desc.__get__(pm, type(pm))
                            except AttributeError:
                                continue
                            _bind_object_pair(ov, pv)

        def _mark_ambiguous_subgraph(root_amb: Any) -> None:
            amb_seen: set[int] = set()
            amb_q: list[Any] = [root_amb]
            while amb_q:
                cur_a = amb_q.pop()
                aid = id(cur_a)
                if aid in amb_seen or aid in memo:
                    continue
                if _is_strictly_immutable(cur_a):
                    continue
                amb_seen.add(aid)
                ambiguous_set_orig_ids.add(aid)
                if torch.is_tensor(cur_a) or isinstance(cur_a, (types.ModuleType, type, types.BuiltinFunctionType)):
                    continue
                if isinstance(cur_a, (tuple, list, set, frozenset, collections.deque)):
                    amb_q.extend(_static_seq_iter(cur_a))
                    if _type_is_any(cur_a, (tuple, list, set, frozenset, collections.deque)):
                        continue
                elif isinstance(cur_a, dict):
                    for ak_a, av_a in _static_dict_items(cur_a):
                        amb_q.append(ak_a)
                        amb_q.append(av_a)
                    if _type_is_any(cur_a, (dict, collections.defaultdict, collections.OrderedDict)):
                        continue
                try:
                    ad_a = object.__getattribute__(cur_a, "__dict__")
                except AttributeError:
                    ad_a = None
                if isinstance(ad_a, dict):
                    amb_q.extend(v_a for _, v_a in _static_dict_items(ad_a))
                for cls_mro in _safe_mro(cur_a):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                amb_q.append(desc.__get__(cur_a, type(cur_a)))
                            except AttributeError:
                                pass

        _bind_module_tree(orig_mod, prep_mod)
        pending_sets: list[tuple[Any, Any]] = list(deferred_set_pairs)
        deferred_set_pairs.clear()
        while pending_sets:
            progressed = False
            next_pending: list[tuple[Any, Any]] = []
            while pending_sets:
                o_set, p_set = pending_sets.pop(0)
                o_elems = list(_static_seq_iter(o_set))
                p_elems = list(_static_seq_iter(p_set))
                used_p_ids = {id(memo[id(oe)]) for oe in o_elems if id(oe) in memo}
                rem_o = [oe for oe in o_elems if id(oe) not in memo and not _is_strictly_immutable(oe)]
                rem_p = [pe for pe in p_elems if id(pe) not in used_p_ids and not _is_strictly_immutable(pe)]
                if not rem_o:
                    continue
                if not rem_p:
                    next_pending.append((o_set, p_set))
                    continue
                buckets_o: dict[tuple[type, Any], list[Any]] = collections.defaultdict(list)
                buckets_p: dict[tuple[type, Any], list[Any]] = collections.defaultdict(list)
                for oe in rem_o:
                    buckets_o[(type(oe), _safe_elem_sig(oe))].append(oe)
                for pe in rem_p:
                    buckets_p[(type(pe), _safe_elem_sig(pe))].append(pe)
                bound_any = False
                unmatched_o: list[Any] = []
                unmatched_p: list[Any] = []
                for bk, bo in buckets_o.items():
                    bp = buckets_p.get(bk)
                    # Only bind provably unique 1-to-1 buckets; multi-element equal-signature buckets are ambiguous.
                    if bp is not None and len(bo) == 1 and len(bp) == 1:
                        _bind_object_pair(bo[0], bp[0])
                        bound_any = True
                    else:
                        unmatched_o.extend(bo)
                for bk, bp in buckets_p.items():
                    bo = buckets_o.get(bk)
                    if bo is None or not (len(bo) == 1 and len(bp) == 1):
                        unmatched_p.extend(bp)
                if unmatched_o and unmatched_p:
                    by_type_o: dict[type, list[Any]] = collections.defaultdict(list)
                    by_type_p: dict[type, list[Any]] = collections.defaultdict(list)
                    for oe in unmatched_o:
                        by_type_o[type(oe)].append(oe)
                    for pe in unmatched_p:
                        by_type_p[type(pe)].append(pe)
                    for tk, bo in by_type_o.items():
                        bp = by_type_p.get(tk)
                        if bp is not None and len(bo) == 1 and len(bp) == 1:
                            _bind_object_pair(bo[0], bp[0])
                            bound_any = True
                if deferred_set_pairs:
                    pending_sets.extend(deferred_set_pairs)
                    deferred_set_pairs.clear()
                    bound_any = True
                if bound_any:
                    progressed = True
                    if any(id(oe) not in memo and not _is_strictly_immutable(oe) for oe in o_elems):
                        next_pending.append((o_set, p_set))
                else:
                    next_pending.append((o_set, p_set))
            if not progressed:
                for o_set, _p_set in next_pending:
                    for oe in _static_seq_iter(o_set):
                        if id(oe) not in memo and not _is_strictly_immutable(oe):
                            _mark_ambiguous_subgraph(oe)
                break
            pending_sets = next_pending

    def _preclone_reachable_modules(root: Any) -> None:
        """Pre-clone ALL reachable nn.Modules together so cross-module shared Parameters/tensors & closure `(layer, layer.weight)` stay aliased."""
        seen_scan: set[int] = set()
        found_mods: list[nn.Module] = []
        found_mod_ids: set[int] = set()
        q: list[Any] = [root]
        while q:
            cur = q.pop()
            cid = id(cur)
            if cid in seen_scan:
                continue
            seen_scan.add(cid)
            if _has_custom_getattribute(cur):
                continue
            if isinstance(cur, types.ModuleType) or issubclass(type(cur), type):
                continue
            if issubclass(type(cur), nn.Module):
                if cid not in memo and cid not in found_mod_ids:
                    found_mod_ids.add(cid)
                    found_mods.append(cur)
                continue
            if isinstance(cur, types.FunctionType):
                for cell in cur.__closure__ or ():
                    try:
                        q.append(cell.cell_contents)
                    except ValueError:
                        pass
                if cur.__defaults__:
                    q.extend(_static_seq_iter(cur.__defaults__))
                if cur.__kwdefaults__:
                    q.extend(v_k for _, v_k in _static_dict_items(cur.__kwdefaults__))
                fn_d = getattr(cur, "__dict__", None)
                if isinstance(fn_d, dict) and fn_d:
                    q.extend(v_f for _, v_f in _static_dict_items(fn_d))
                continue
            if isinstance(cur, types.MethodType):
                q.append(cur.__func__)
                b_s = getattr(cur, "__self__", None)
                if b_s is not None and not issubclass(type(b_s), type):
                    q.append(b_s)
                continue
            if isinstance(cur, functools.partial):
                q.append(cur.func)
                q.extend(_static_seq_iter(cur.args))
                if cur.keywords:
                    q.extend(v_kw for _, v_kw in _static_dict_items(cur.keywords))
                try:
                    p_d = object.__getattribute__(cur, "__dict__")
                except AttributeError:
                    p_d = None
                if isinstance(p_d, dict) and p_d:
                    q.extend(v_p for _, v_p in _static_dict_items(p_d))
                for cls_mro in _safe_mro(cur):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                q.append(desc.__get__(cur, type(cur)))
                            except AttributeError:
                                pass
                continue
            if isinstance(cur, (tuple, list, set, frozenset, collections.deque)):
                q.extend(_static_seq_iter(cur))
                if _type_is_any(cur, (tuple, list, set, frozenset, collections.deque)):
                    continue
            elif isinstance(cur, dict):
                if isinstance(cur, collections.defaultdict):
                    try:
                        df_p = object.__getattribute__(cur, "default_factory")
                    except Exception:
                        df_p = None
                    if df_p is not None:
                        q.append(df_p)
                for dk_p, dv_p in _static_dict_items(cur):
                    q.append(dk_p)
                    q.append(dv_p)
                if _type_is_any(cur, (dict, collections.defaultdict, collections.OrderedDict)):
                    continue
            try:
                cd = object.__getattribute__(cur, "__dict__")
            except AttributeError:
                cd = None
            if isinstance(cd, dict):
                q.extend(v_cd for _, v_cd in _static_dict_items(cd))
            for cls_mro in _safe_mro(cur):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            q.append(desc.__get__(cur, type(cur)))
                        except AttributeError:
                            pass
        if not found_mods:
            return
        strict_desc: set[int] = set()
        for fm in found_mods:
            fmid = id(fm)
            m_stack = [fm]
            m_seen = {fmid}
            while m_stack:
                mc = m_stack.pop()
                try:
                    mc_d = object.__getattribute__(mc, "__dict__")
                except AttributeError:
                    mc_d = None
                sub_reg = dict.get(mc_d, "_modules") if isinstance(mc_d, dict) else None
                if isinstance(sub_reg, dict):
                    for _, sm in _static_dict_items(sub_reg):
                        if isinstance(sm, nn.Module):
                            smid = id(sm)
                            if smid != fmid:
                                strict_desc.add(smid)
                            if smid not in m_seen:
                                m_seen.add(smid)
                                m_stack.append(sm)
        root_mods = [fm for fm in found_mods if id(fm) not in strict_desc]
        if not root_mods:
            root_mods = [found_mods[0]]
        if len(root_mods) == 1:
            rm = root_mods[0]
            prep_m, prep_iso = _prepare_isolated_target(
                rm, dev, target_dt, eval_mode, allow_unisolated_module=allow_unisolated_callable
            )
            if prep_m is None:
                raise ValueError(f"Cannot safely isolate nested module {_safe_type_name(rm)!r}: {prep_iso}")
            if prep_iso != "ISOLATED_CLONE":
                shared_unisolated[0] = True
            _register_prepared_module_tensors(rm, prep_m)
        else:
            bundle = nn.ModuleList(root_mods)
            prep_bundle, prep_iso = _prepare_isolated_target(
                bundle, dev, target_dt, eval_mode, allow_unisolated_module=allow_unisolated_callable
            )
            if prep_bundle is None:
                names = [_safe_type_name(rm) for rm in root_mods]
                raise ValueError(f"Cannot safely isolate nested modules {names!r}: {prep_iso}")
            if prep_iso != "ISOLATED_CLONE":
                shared_unisolated[0] = True
            for orig_m, prep_m in zip(root_mods, prep_bundle):
                _register_prepared_module_tensors(orig_m, prep_m)

    def _adapt_tensor(t: torch.Tensor) -> torch.Tensor:
        tid = id(t)
        if tid in tensor_cache:
            return tensor_cache[tid]
        if _has_custom_copy_protocol(t):
            raise ValueError(
                f"Cannot safely isolate tensor of type {_safe_type_name(t)!r}: "
                "custom tensor subclass, custom tensor attributes/slots, or non-None .grad"
            )
        keepalive.append(t)
        was_req = bool(t.requires_grad)
        dt_use = target_dt if t.is_floating_point() else t.dtype
        st_k_at: tuple[Any, ...] | None = None
        st_ptr_at = 0
        st_nb_at = 0
        cpu_same_dt = (
            dev.type == "cpu"
            and dt_use == t.dtype
            and t.device.type == "cpu"
            and t.layout == torch.strided
            and not t.is_quantized
        )
        if cpu_same_dt:
            try:
                st_k_at = _storage_identity_key(t)
                raw_st_at = t.untyped_storage()
                st_ptr_at = int(raw_st_at.data_ptr())
                st_nb_at = int(raw_st_at.nbytes())
                if st_k_at is not None and st_nb_at > 0 and st_ptr_at != 0:
                    c_span_at = storage_memo.get(("cpu_span", st_ptr_at, st_nb_at))
                    if c_span_at is not None:
                        storage_memo.setdefault(("raw", st_k_at, "cpu"), c_span_at)
            except Exception:
                st_k_at = None
        out = _clone_tensor_preserve_storage(
            t,
            dev,
            dt_use,
            storage_memo,
            storage_dtypes_seen=storage_dtypes_seen,
            base_clone_memo=base_clone_memo,
        )
        if cpu_same_dt and st_k_at is not None and st_nb_at > 0 and st_ptr_at != 0:
            c_raw_at = storage_memo.get(("raw", st_k_at, "cpu"))
            if c_raw_at is not None:
                storage_memo.setdefault(("cpu_span", st_ptr_at, st_nb_at), c_raw_at)
        if (not eval_mode) and was_req and out.is_floating_point():
            out.requires_grad_(True)
        tensor_cache[tid] = out
        tensor_cache[id(out)] = out
        memo[tid] = out
        memo[id(out)] = out
        return out

    def _adapt_ndarray(arr: Any) -> Any:
        np_mod_an = sys.modules.get("numpy")
        aid = id(arr)
        if aid in memo:
            return memo[aid]
        keepalive.append(arr)
        has_unsafe_nd = _has_custom_copy_protocol(arr) or _has_any_unisolated_reachable_class_state(arr)
        is_exact_nd = np_mod_an is not None and type(arr) is np_mod_an.ndarray
        if has_unsafe_nd or not is_exact_nd:
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate NumPy array of type {_safe_type_name(arr)!r}: "
                    "custom ndarray subclass, unsafe dtype metadata, or custom copy protocol"
                )
            shared_unisolated[0] = True
            if has_unsafe_nd or not is_exact_nd:
                memo[aid] = arr
                return arr
        assert np_mod_an is not None
        if arr.dtype.hasobject:
            root_o = _numpy_root_base(arr, np_mod_an)
            rid_o = id(root_o)
            if rid_o in obj_nd_roots and obj_nd_roots[rid_o] != aid:
                if not allow_unisolated_callable:
                    raise ValueError(
                        "Cannot safely isolate aliased object-dtype NumPy views while preserving shared storage"
                    )
                shared_unisolated[0] = True
            else:
                obj_nd_roots.setdefault(rid_o, aid)
            out_o = np_mod_an.empty(arr.shape, dtype=arr.dtype)
            memo[aid] = out_o
            memo[id(out_o)] = out_o
            keepalive.append(out_o)
            for ix_o in np_mod_an.ndindex(arr.shape):
                cv_o = _clone_val(arr[ix_o])
                out_o[ix_o] = cv_o
                if isinstance(cv_o, _CycleRef):
                    deferred_patches.append(
                        lambda tgt=out_o, pos=ix_o, tid=cv_o.target_id: tgt.__setitem__(pos, memo[tid])
                    )
            if not arr.flags.writeable:
                out_o.flags.writeable = False
            return out_o
        out_nd = _clone_ndarray_preserve_storage(
            arr,
            np_mod_an,
            storage_memo,
            keepalive=keepalive,
            fail_on_unpreservable=not allow_unisolated_callable,
        )
        if out_nd is _CAST_FAILED:
            if not allow_unisolated_callable:
                raise ValueError(
                    "Cannot safely isolate NumPy array view while preserving shared storage topology"
                )
            shared_unisolated[0] = True
            out_nd = arr.copy()
            if not arr.flags.writeable:
                out_nd.flags.writeable = False
        memo[aid] = out_nd
        memo[id(out_nd)] = out_nd
        keepalive.append(out_nd)
        return out_nd

    def _adapt_np_void(nv: Any) -> Any:
        np_mod_nv = sys.modules.get("numpy")
        nid = id(nv)
        if nid in memo:
            return memo[nid]
        keepalive.append(nv)
        has_unsafe_nv = _has_custom_copy_protocol(nv) or _has_any_unisolated_reachable_class_state(nv)
        if has_unsafe_nv or np_mod_nv is None or type(nv) is not np_mod_nv.void:
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate NumPy void scalar of type {_safe_type_name(nv)!r}: "
                    "custom void subclass, unsafe dtype metadata, or custom copy protocol"
                )
            shared_unisolated[0] = True
            memo[nid] = nv
            return nv
        if nv.dtype.names and nv.dtype.hasobject:
            arr0_nv = np_mod_nv.empty((), dtype=nv.dtype)
            out_nv = arr0_nv[()]
            memo[nid] = out_nv
            memo[id(out_nv)] = out_nv
            keepalive.append(out_nv)
            for fn_nv in nv.dtype.names:
                cv_nv = _clone_val(nv[fn_nv])
                if isinstance(cv_nv, _CycleRef):
                    deferred_patches.append(
                        lambda tgt=out_nv, fk=fn_nv, tid=cv_nv.target_id: tgt.__setitem__(fk, memo[tid])
                    )
                else:
                    out_nv[fn_nv] = cv_nv
            return out_nv
        if int(nv.dtype.itemsize) > 0:
            out_nv = np_mod_nv.frombuffer(bytes(nv), dtype=np_mod_nv.uint8).copy().view(nv.dtype)[0]
        else:
            out_nv = nv.copy()
        memo[nid] = out_nv
        memo[id(out_nv)] = out_nv
        keepalive.append(out_nv)
        return out_nv

    def _preclone_reachable_ndarrays_and_tensors(root_obj: Any) -> None:
        """Pre-clone reachable NumPy ndarrays and plain torch.Tensors into `memo` before `copy.deepcopy(v, memo)` so shared-storage views inside custom objects/container subclasses stay aliased."""
        np_mod_pr = sys.modules.get("numpy")
        seen_pr: set[int] = set()
        stack_pr: list[Any] = [root_obj]
        while stack_pr:
            cur_p = stack_pr.pop()
            cid_p = id(cur_p)
            if cid_p in seen_pr or cid_p in memo:
                continue
            seen_pr.add(cid_p)
            if _has_custom_getattribute(cur_p):
                continue
            if _type_is_any(cur_p, _PRIMITIVE_IMM_TYPES) or isinstance(
                cur_p, (types.ModuleType, type, types.BuiltinFunctionType, nn.Module)
            ):
                continue
            if torch.is_tensor(cur_p):
                if (type(cur_p) is torch.Tensor or type(cur_p) is nn.Parameter) and not _has_custom_copy_protocol(cur_p):
                    _adapt_tensor(cur_p)
                continue
            if np_mod_pr is not None and isinstance(cur_p, np_mod_pr.ndarray):
                _adapt_ndarray(cur_p)
                continue
            if np_mod_pr is not None and isinstance(cur_p, np_mod_pr.void):
                _adapt_np_void(cur_p)
                continue
            if isinstance(cur_p, (list, tuple, set, frozenset, collections.deque)):
                stack_pr.extend(_static_seq_iter(cur_p))
                if _type_is_any(cur_p, (list, tuple, set, frozenset, collections.deque)):
                    continue
            elif isinstance(cur_p, dict):
                if isinstance(cur_p, collections.defaultdict) and cur_p.default_factory is not None:
                    stack_pr.append(cur_p.default_factory)
                for dk_pr, dv_pr in _static_dict_items(cur_p):
                    stack_pr.append(dk_pr)
                    stack_pr.append(dv_pr)
                if _type_is_any(cur_p, (dict, collections.defaultdict, collections.OrderedDict)):
                    continue
            elif isinstance(cur_p, types.FunctionType):
                for cell_pr in cur_p.__closure__ or ():
                    try:
                        stack_pr.append(cell_pr.cell_contents)
                    except ValueError:
                        pass
                if cur_p.__defaults__:
                    stack_pr.extend(_static_seq_iter(cur_p.__defaults__))
                if cur_p.__kwdefaults__:
                    stack_pr.extend(v_kw for _, v_kw in _static_dict_items(cur_p.__kwdefaults__))
                continue
            elif isinstance(cur_p, types.MethodType):
                stack_pr.append(cur_p.__func__)
                bs_pr = getattr(cur_p, "__self__", None)
                if bs_pr is not None and not issubclass(type(bs_pr), type):
                    stack_pr.append(bs_pr)
                continue
            elif isinstance(cur_p, functools.partial):
                stack_pr.append(cur_p.func)
                stack_pr.extend(_static_seq_iter(cur_p.args))
                if cur_p.keywords:
                    stack_pr.extend(v_kp for _, v_kp in _static_dict_items(cur_p.keywords))
            try:
                d_pr = object.__getattribute__(cur_p, "__dict__")
            except AttributeError:
                d_pr = None
            if isinstance(d_pr, dict):
                stack_pr.extend(v_dp for _, v_dp in _static_dict_items(d_pr))
            for cls_mro in _safe_mro(cur_p):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            stack_pr.append(desc.__get__(cur_p, type(cur_p)))
                        except AttributeError:
                            pass

    adapt_active_imm: set[int] = set()
    adapt_deferred: list[Callable[[], None]] = []
    caller_shared_ids: set[int] = set()
    audited_fn_ctx: set[tuple[int, int | None]] = set()

    def _adapt_cloned_in_place(obj: Any, *, _is_root: bool = False) -> Any:
        def _finish(res: Any) -> Any:
            if _is_root and adapt_deferred:
                pending = list(adapt_deferred)
                adapt_deferred.clear()
                for patch_fn in pending:
                    patch_fn()
            return res

        if (
            _type_is_any(obj, _PRIMITIVE_IMM_TYPES)
            or isinstance(obj, _CycleRef)
        ):
            return _finish(obj)
        if isinstance(obj, types.ModuleType):
            if not _is_strictly_immutable(obj):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate untrusted module reference {obj!r}")
                shared_unisolated[0] = True
            return _finish(obj)
        if isinstance(obj, type):
            if _class_has_unisolated_state(obj):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate class reference {_safe_type_name(obj)!r} with unisolated class/method state")
                shared_unisolated[0] = True
            return _finish(obj)
        oid = id(obj)
        if oid in caller_shared_ids:
            return _finish(obj)
        if isinstance(obj, types.BuiltinFunctionType):
            return _finish(_clone_val(obj))
        if torch.is_tensor(obj):
            return _finish(_adapt_tensor(obj))
        if oid in adapt_memo:
            return _finish(adapt_memo[oid])
        if oid in adapt_active_imm:
            return _CycleRef(oid)
        if isinstance(obj, tuple):
            if oid in memo and memo[oid] is not obj:
                return _finish(memo[oid])
            adapt_active_imm.add(oid)
            try:
                new_elems = [_adapt_cloned_in_place(x) for x in obj]
            finally:
                adapt_active_imm.discard(oid)
            if all(ne is oe for ne, oe in zip(new_elems, obj)):
                res_t: Any = obj
            elif type(obj) is tuple:
                res_t = tuple(new_elems)
            elif hasattr(obj, "_fields"):
                res_t = type(obj)(*new_elems)
            else:
                try:
                    res_t = type(obj)(new_elems)
                except Exception:
                    res_t = tuple.__new__(type(obj), new_elems)
            adapt_memo[oid] = res_t
            adapt_seen.add(oid)
            keepalive.append(obj)
            keepalive.append(res_t)
            if type(obj) is not tuple:
                try:
                    t_dict = object.__getattribute__(obj, "__dict__")
                except AttributeError:
                    t_dict = None
                if isinstance(t_dict, dict) and t_dict:
                    res_td = object.__getattribute__(res_t, "__dict__")
                    for tk, tv in list(t_dict.items()):
                        nv = _adapt_cloned_in_place(tv)
                        res_td[tk] = nv
                        if isinstance(nv, _CycleRef):
                            adapt_deferred.append(
                                lambda tgt=res_td, key=tk, tid=nv.target_id: tgt.__setitem__(key, adapt_memo[tid])
                            )
                for cls_mro in _safe_mro(obj):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                sval = desc.__get__(obj, type(obj))
                            except AttributeError:
                                continue
                            try:
                                nv = _adapt_cloned_in_place(sval)
                                desc.__set__(res_t, nv)
                                if isinstance(nv, _CycleRef):
                                    adapt_deferred.append(
                                        lambda tgt=res_t, d=desc, tid=nv.target_id: d.__set__(tgt, adapt_memo[tid])
                                    )
                            except Exception:
                                pass
            return _finish(res_t)
        if oid in adapt_seen:
            return _finish(obj)
        adapt_seen.add(oid)
        keepalive.append(obj)
        if isinstance(obj, nn.Module):
            if oid in prepared_module_ids:
                return _finish(obj)
            prep_m, prep_iso = _prepare_isolated_target(
                obj, dev, target_dt, eval_mode, allow_unisolated_module=allow_unisolated_callable
            )
            if prep_m is None:
                raise ValueError(f"Cannot safely isolate nested module {_safe_type_name(obj)!r}: {prep_iso}")
            if prep_iso != "ISOLATED_CLONE":
                shared_unisolated[0] = True
            _register_prepared_module_tensors(obj, prep_m)
            adapt_memo[oid] = prep_m
            return _finish(prep_m)
        if isinstance(obj, list):
            for i in range(len(obj)):
                nv = _adapt_cloned_in_place(obj[i])
                obj[i] = nv
                if isinstance(nv, _CycleRef):
                    adapt_deferred.append(lambda tgt=obj, idx=i, tid=nv.target_id: tgt.__setitem__(idx, adapt_memo[tid]))
            return _finish(obj)
        if isinstance(obj, collections.deque):
            dq_elems = [_adapt_cloned_in_place(x) for x in obj]
            obj.clear()
            for idx_dq, ne in enumerate(dq_elems):
                obj.append(ne)
                if isinstance(ne, _CycleRef):
                    adapt_deferred.append(lambda tgt=obj, idx=idx_dq, tid=ne.target_id: tgt.__setitem__(idx, adapt_memo[tid]))
            return _finish(obj)
        if isinstance(obj, set):
            new_elems = [_adapt_cloned_in_place(x) for x in obj]
            obj.clear()
            for ne in new_elems:
                if isinstance(ne, _CycleRef):
                    adapt_deferred.append(lambda tgt=obj, tid=ne.target_id: tgt.add(adapt_memo[tid]))
                else:
                    obj.add(ne)
            return _finish(obj)
        if isinstance(obj, frozenset):
            adapt_active_imm.add(oid)
            try:
                new_fs = [_adapt_cloned_in_place(x) for x in obj]
            finally:
                adapt_active_imm.discard(oid)
            if all(ne is oe for ne, oe in zip(new_fs, obj)):
                res_fs: Any = obj
            elif type(obj) is frozenset:
                res_fs = frozenset(new_fs)
            else:
                try:
                    res_fs = type(obj)(new_fs)
                except Exception:
                    res_fs = frozenset.__new__(type(obj), new_fs)
            adapt_memo[oid] = res_fs
            adapt_seen.add(oid)
            keepalive.append(obj)
            keepalive.append(res_fs)
            if type(obj) is not frozenset:
                try:
                    fs_dict = object.__getattribute__(obj, "__dict__")
                except AttributeError:
                    fs_dict = None
                if isinstance(fs_dict, dict) and fs_dict:
                    res_fsd = object.__getattribute__(res_fs, "__dict__")
                    for fk, fv in list(fs_dict.items()):
                        nv = _adapt_cloned_in_place(fv)
                        res_fsd[fk] = nv
                        if isinstance(nv, _CycleRef):
                            adapt_deferred.append(
                                lambda tgt=res_fsd, key=fk, tid=nv.target_id: tgt.__setitem__(key, adapt_memo[tid])
                            )
                for cls_mro in _safe_mro(obj):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                sval = desc.__get__(obj, type(obj))
                            except AttributeError:
                                continue
                            try:
                                nv = _adapt_cloned_in_place(sval)
                                desc.__set__(res_fs, nv)
                                if isinstance(nv, _CycleRef):
                                    adapt_deferred.append(
                                        lambda tgt=res_fs, d=desc, tid=nv.target_id: d.__set__(tgt, adapt_memo[tid])
                                    )
                            except Exception:
                                pass
            return _finish(res_fs)
        if isinstance(obj, dict):
            if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
                ndf = _adapt_cloned_in_place(obj.default_factory)
                obj.default_factory = ndf
                if isinstance(ndf, _CycleRef):
                    adapt_deferred.append(
                        lambda tgt=obj, tid=ndf.target_id: setattr(tgt, "default_factory", adapt_memo[tid])
                    )
            new_items = [(_adapt_cloned_in_place(k), _adapt_cloned_in_place(v)) for k, v in list(obj.items())]
            obj.clear()
            for nk, nv in new_items:
                if isinstance(nk, _CycleRef) or isinstance(nv, _CycleRef):
                    adapt_deferred.append(
                        lambda tgt=obj, kk=nk, vv=nv: tgt.__setitem__(
                            adapt_memo[kk.target_id] if isinstance(kk, _CycleRef) else kk,
                            adapt_memo[vv.target_id] if isinstance(vv, _CycleRef) else vv,
                        )
                    )
                else:
                    obj[nk] = nv
            return _finish(obj)
        if isinstance(obj, functools.partial):
            adapt_active_imm.add(oid)
            try:
                nfunc = _adapt_cloned_in_place(obj.func)
                nargs = tuple(_adapt_cloned_in_place(a) for a in obj.args)
                nkw = {k: _adapt_cloned_in_place(v) for k, v in obj.keywords.items()} if obj.keywords else {}
            finally:
                adapt_active_imm.discard(oid)
            np_obj = functools.partial.__new__(type(obj), nfunc, *nargs, **nkw)
            adapt_memo[oid] = np_obj
            try:
                p_dict = object.__getattribute__(obj, "__dict__")
            except AttributeError:
                p_dict = None
            if isinstance(p_dict, dict) and p_dict:
                ad_pd = _adapt_cloned_in_place(dict(p_dict))
                np_obj.__dict__.update(ad_pd)
                for pk, pv in list(ad_pd.items()):
                    if isinstance(pv, _CycleRef):
                        adapt_deferred.append(
                            lambda tgt=np_obj.__dict__, key=pk, tid=pv.target_id: tgt.__setitem__(key, adapt_memo[tid])
                        )
            if type(obj) is not functools.partial:
                seen_pa_slots: set[int] = set()
                for cls_mro in _safe_mro(obj):
                    if cls_mro in (object, functools.partial):
                        continue
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_pa_slots:
                            seen_pa_slots.add(id(desc))
                            try:
                                sval = desc.__get__(obj, type(obj))
                            except AttributeError:
                                continue
                            nv = _adapt_cloned_in_place(sval)
                            try:
                                desc.__set__(np_obj, nv)
                                if isinstance(nv, _CycleRef):
                                    adapt_deferred.append(
                                        lambda tgt=np_obj, d=desc, tid=nv.target_id: d.__set__(tgt, adapt_memo[tid])
                                    )
                            except Exception:
                                pass
            return _finish(np_obj)
        if isinstance(obj, types.FunctionType):
            return _finish(_clone_val(obj))
        try:
            obj_dict = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            obj_dict = None
        if isinstance(obj_dict, dict):
            for k in list(obj_dict.keys()):
                nv = _adapt_cloned_in_place(obj_dict[k])
                obj_dict[k] = nv
                if isinstance(nv, _CycleRef):
                    adapt_deferred.append(lambda tgt=obj_dict, key=k, tid=nv.target_id: tgt.__setitem__(key, adapt_memo[tid]))
        for cls_mro in _safe_mro(obj):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__"):
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sval = desc.__get__(obj, type(obj))
                    except AttributeError:
                        continue
                    try:
                        nv = _adapt_cloned_in_place(sval)
                        desc.__set__(obj, nv)
                        if isinstance(nv, _CycleRef):
                            adapt_deferred.append(
                                lambda tgt=obj, d=desc, tid=nv.target_id: d.__set__(tgt, adapt_memo[tid])
                            )
                    except Exception:
                        pass
        return _finish(obj)

    def _clone_val(v: Any) -> Any:
        if _has_custom_getattribute(v):
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "custom __getattribute__ may mutate state during inspection/cloning"
                )
            shared_unisolated[0] = True
        if _type_is_any(v, _PRIMITIVE_IMM_TYPES):
            return v
        if isinstance(v, types.ModuleType):
            if not _is_strictly_immutable(v):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate untrusted module reference {v!r}")
                shared_unisolated[0] = True
            return v
        if isinstance(v, type):
            if _class_has_unisolated_state(v):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate class reference {_safe_type_name(v)!r} with unisolated class/method state")
                shared_unisolated[0] = True
            return v
        if any(v is bad_o for bad_o in _UNSAFE_DYNAMIC_ESCAPE_OBJS) or isinstance(v, (operator.attrgetter, operator.methodcaller)):
            if not allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate unsafe dynamic escape callable {v!r}")
            shared_unisolated[0] = True
            return v
        if isinstance(v, types.BuiltinFunctionType):
            b_self = getattr(v, "__self__", None)
            if b_self is None or isinstance(b_self, (types.ModuleType, type)):
                if not _is_strictly_immutable(v):
                    if not allow_unisolated_callable:
                        raise ValueError(f"Cannot safely isolate builtin {v!r}")
                    shared_unisolated[0] = True
                return v
            if not allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate bound builtin method {v!r} on stateful {type(b_self).__name__}")
            shared_unisolated[0] = True
            return v
        vid = id(v)
        if vid not in memo and vid in ambiguous_set_orig_ids:
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate callable: captured object of type {_safe_type_name(v)!r} "
                    "belongs to an ambiguous module set with multiple indistinguishable elements"
                )
            shared_unisolated[0] = True
        if isinstance(v, types.FunctionType):
            return _clone_function_obj(v, owner_cls=None)
        if vid in memo:
            return memo[vid]
        if vid in active_immutable:
            return _CycleRef(vid)
        keepalive.append(v)
        if torch.is_tensor(v):
            return _adapt_tensor(v)
        np_mod_cv = sys.modules.get("numpy")
        if np_mod_cv is not None and isinstance(v, np_mod_cv.ndarray):
            return _adapt_ndarray(v)
        if np_mod_cv is not None and isinstance(v, np_mod_cv.void):
            return _adapt_np_void(v)
        if isinstance(v, nn.Module):
            prep_m, prep_iso = _prepare_isolated_target(
                v, dev, target_dt, eval_mode, allow_unisolated_module=allow_unisolated_callable
            )
            if prep_m is None:
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate nested module {_safe_type_name(v)!r}: {prep_iso}")
                shared_unisolated[0] = True
                memo[vid] = v
                return v
            if prep_iso != "ISOLATED_CLONE":
                shared_unisolated[0] = True
            _register_prepared_module_tensors(v, prep_m)
            return prep_m
        if isinstance(v, types.MethodType):
            if _has_any_unisolated_reachable_class_state(v):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate bound method {v!r}: unisolated class/method state")
                shared_unisolated[0] = True
            b_self = getattr(v, "__self__", None)
            raw_func = v.__func__
            if b_self is None or issubclass(type(b_self), type):
                c_func = _clone_function_obj(raw_func, owner_cls=None) if isinstance(raw_func, types.FunctionType) else raw_func
                out_m = v if c_func is raw_func else types.MethodType(c_func, b_self)
                memo[vid] = out_m
                return out_m
            active_immutable.add(vid)
            try:
                c_self = _clone_val(b_self)
            finally:
                active_immutable.discard(vid)
            # Only grant owner_cls `self.*` write allowance when `b_self` was genuinely isolated (never a module/shared ref).
            m_owner_cls = None if (isinstance(b_self, types.ModuleType) or c_self is b_self) else type(b_self)
            c_func = _clone_function_obj(raw_func, owner_cls=m_owner_cls) if isinstance(raw_func, types.FunctionType) else raw_func
            out_m = types.MethodType(c_func, c_self)
            memo[vid] = out_m
            return out_m
        if type(v) is list:
            out_l: list[Any] = []
            memo[vid] = out_l
            for idx_el, x in enumerate(v):
                cv = _clone_val(x)
                out_l.append(cv)
                if isinstance(cv, _CycleRef):
                    deferred_patches.append(lambda lst=out_l, pos=idx_el, tid=cv.target_id: lst.__setitem__(pos, memo[tid]))
            return out_l
        if type(v) is tuple:
            active_immutable.add(vid)
            try:
                elems = [_clone_val(x) for x in v]
            finally:
                active_immutable.discard(vid)
            if vid in memo:
                existing_t = adapt_memo.get(id(memo[vid]), memo[vid])
                memo[vid] = existing_t
                return existing_t
            out_t = v if all(c is o for c, o in zip(elems, v)) else tuple(elems)
            memo[vid] = out_t
            return out_t
        if type(v) is dict:
            out_d: dict[Any, Any] = {}
            memo[vid] = out_d
            for dk, dv in v.items():
                ck = _clone_val(dk)
                cv = _clone_val(dv)
                out_d[ck] = cv
                if isinstance(cv, _CycleRef):
                    deferred_patches.append(lambda dct=out_d, key=ck, tid=cv.target_id: dct.__setitem__(key, memo[tid]))
            return out_d
        if type(v) is collections.defaultdict:
            c_df = _clone_val(v.default_factory) if v.default_factory is not None else None
            out_dd: collections.defaultdict[Any, Any] = collections.defaultdict(c_df)
            memo[vid] = out_dd
            if isinstance(c_df, _CycleRef):
                deferred_patches.append(lambda tgt=out_dd, tid=c_df.target_id: setattr(tgt, "default_factory", memo[tid]))
            for dk, dv in v.items():
                ck = _clone_val(dk)
                cv = _clone_val(dv)
                out_dd[ck] = cv
                if isinstance(cv, _CycleRef):
                    deferred_patches.append(lambda dct=out_dd, key=ck, tid=cv.target_id: dct.__setitem__(key, memo[tid]))
            return out_dd
        if type(v) is collections.deque:
            out_dq: collections.deque[Any] = collections.deque(maxlen=v.maxlen)
            memo[vid] = out_dq
            for i_dq, sx in enumerate(v):
                cx = _clone_val(sx)
                out_dq.append(cx)
                if isinstance(cx, _CycleRef):
                    deferred_patches.append(lambda dq=out_dq, idx=i_dq, tid=cx.target_id: dq.__setitem__(idx, memo[tid]))
            return out_dq
        if type(v) is set:
            out_s: set[Any] = set()
            memo[vid] = out_s
            for sx in v:
                out_s.add(_clone_val(sx))
            return out_s
        if type(v) is frozenset:
            active_immutable.add(vid)
            try:
                orig_fs_elems = list(v)
                elems_fs = [_clone_val(sx) for sx in orig_fs_elems]
            finally:
                active_immutable.discard(vid)
            if vid in memo:
                existing_fs = adapt_memo.get(id(memo[vid]), memo[vid])
                memo[vid] = existing_fs
                return existing_fs
            out_fs = v if all(c is o for c, o in zip(elems_fs, orig_fs_elems)) else frozenset(elems_fs)
            memo[vid] = out_fs
            return out_fs
        if type(v) is slice:
            cs, ce, ct = _clone_val(v.start), _clone_val(v.stop), _clone_val(v.step)
            out_sl = v if (cs is v.start and ce is v.stop and ct is v.step) else slice(cs, ce, ct)
            memo[vid] = out_sl
            return out_sl
        if isinstance(v, functools.partial):
            if type(v) is not functools.partial:
                if _class_has_unisolated_state(type(v)):
                    if not allow_unisolated_callable:
                        raise ValueError(
                            f"Cannot safely isolate partial subclass {_safe_type_name(v)!r}: "
                            "unisolated class/method state"
                        )
                    shared_unisolated[0] = True
            # Pre-allocate shell & memoize BEFORE cloning args/keywords so direct self-cycles (`p.keywords['self'] = p`) resolve without _CycleRef!
            out_p = functools.partial.__new__(type(v), v.func)
            memo[vid] = out_p
            p_func = _clone_val(v.func)
            p_args_list = [_clone_val(a) for a in v.args]
            p_kw: dict[str, Any] = {}
            if v.keywords:
                for k_p, val_p in v.keywords.items():
                    cv_p = _clone_val(val_p)
                    p_kw[k_p] = cv_p
                    if isinstance(cv_p, _CycleRef):
                        deferred_patches.append(lambda kw_d=p_kw, key_k=k_p, tid=cv_p.target_id: kw_d.__setitem__(key_k, memo[tid]))
            try:
                p_dict_orig = object.__getattribute__(v, "__dict__")
            except AttributeError:
                p_dict_orig = None
            p_dict_cloned = _clone_val(p_dict_orig) if (isinstance(p_dict_orig, dict) and p_dict_orig) else None
            has_imm_cyc = isinstance(p_func, _CycleRef) or any(isinstance(a, _CycleRef) for a in p_args_list)
            if has_imm_cyc:
                def _patch_partial_state(
                    tgt: functools.partial = out_p,
                    fn_r: Any = p_func,
                    args_r: list[Any] = p_args_list,
                    kw_r: dict[str, Any] = p_kw,
                    d_r: Any = p_dict_cloned,
                ) -> None:
                    rf = memo[fn_r.target_id] if isinstance(fn_r, _CycleRef) else fn_r
                    ra = tuple(memo[a.target_id] if isinstance(a, _CycleRef) else a for a in args_r)
                    rd = memo[d_r.target_id] if isinstance(d_r, _CycleRef) else d_r
                    tgt.__setstate__((rf, ra, kw_r, rd))

                deferred_patches.append(_patch_partial_state)
            else:
                out_p.__setstate__((p_func, tuple(p_args_list), p_kw, p_dict_cloned))
            if type(v) is not functools.partial:
                seen_p_slots: set[int] = set()
                for cls_mro in _safe_mro(v):
                    if cls_mro in (object, functools.partial):
                        continue
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_p_slots:
                            seen_p_slots.add(id(desc))
                            try:
                                sval = desc.__get__(v, type(v))
                            except AttributeError:
                                continue
                            c_sval = _clone_val(sval)
                            if isinstance(c_sval, _CycleRef):
                                deferred_patches.append(
                                    lambda tgt=out_p, d_s=desc, tid=c_sval.target_id: d_s.__set__(tgt, memo[tid])
                                )
                            else:
                                desc.__set__(out_p, c_sval)
            return out_p
        def _has_custom_container_iter_hooks(obj_c: Any) -> bool:
            seen_c: set[int] = set()
            stack_c: list[Any] = [obj_c]
            while stack_c:
                cur_c = stack_c.pop()
                cid_c = id(cur_c)
                if cid_c in seen_c:
                    continue
                seen_c.add(cid_c)
                cls_c = type(cur_c)
                if (
                    _is_obj_in(cls_c, (int, float, complex, str, bytes, bool, type(None), types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType))
                    or torch.is_tensor(cur_c)
                ):
                    continue
                if isinstance(cur_c, (list, tuple, dict, set, frozenset, collections.deque)):
                    if not _is_obj_in(cls_c, (list, tuple, dict, set, frozenset, collections.deque, collections.defaultdict, collections.OrderedDict)):
                        c_mod = str(getattr(cls_c, "__module__", "") or "")
                        if c_mod not in ("builtins", "collections", "_collections"):
                            for base_c in _safe_mro(cur_c):
                                if _is_obj_in(base_c, (object, list, tuple, dict, set, frozenset, collections.deque, collections.defaultdict, collections.OrderedDict)):
                                    break
                                bd_c = _safe_cls_dict(base_c)
                                if any(hk in bd_c for hk in ("__iter__", "items", "keys", "values", "__getitem__", "__len__")):
                                    return True
                    if isinstance(cur_c, dict):
                        for dk_c, dv_c in _static_dict_items(cur_c):
                            stack_c.append(dk_c)
                            stack_c.append(dv_c)
                    else:
                        stack_c.extend(_static_seq_iter(cur_c))
                    if _is_obj_in(cls_c, (list, tuple, dict, set, frozenset, collections.deque, collections.defaultdict, collections.OrderedDict)):
                        continue
                try:
                    d_c = object.__getattribute__(cur_c, "__dict__")
                except AttributeError:
                    d_c = None
                if isinstance(d_c, dict):
                    stack_c.extend(v_c for _, v_c in _static_dict_items(d_c))
                for base_c in _safe_mro(cur_c):
                    md_c = _safe_cls_dict(base_c)
                    sl_c = md_c.get("__slots__", ())
                    if isinstance(sl_c, str):
                        sl_c = (sl_c,)
                    for sn_c in sl_c:
                        if sn_c in ("__dict__", "__weakref__"):
                            continue
                        desc_c = md_c.get(sn_c)
                        if isinstance(desc_c, types.MemberDescriptorType):
                            try:
                                stack_c.append(desc_c.__get__(cur_c, cls_c))
                            except AttributeError:
                                pass
            return False

        orig_stateful_ids, has_custom_ga = _collect_stateful_ids(v)
        if has_custom_ga:
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "custom __getattribute__ may mutate state during inspection/cloning"
                )
            shared_unisolated[0] = True
            memo[vid] = v
            return v
        if ambiguous_set_orig_ids and (
            (orig_stateful_ids & ambiguous_set_orig_ids)
            or any(id(t) in ambiguous_set_orig_ids and id(t) not in memo for t in _collect_all_reachable_tensors(v))
        ):
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "references an ambiguous module set element"
                )
            shared_unisolated[0] = True
        has_custom_cp = _has_custom_copy_protocol(v) or _has_custom_container_iter_hooks(v)
        if has_custom_cp or _has_any_unisolated_reachable_class_state(v):
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "custom copy protocol or unisolated class/method state"
                )
            shared_unisolated[0] = True
        if has_custom_cp:
            # Even with allow_unisolated_callable=True, never invoke caller-defined __deepcopy__/__copy__/__reduce__ hooks during cloning.
            memo[vid] = v
            return v
        _preclone_reachable_ndarrays_and_tensors(v)
        cloned_obj = copy.deepcopy(v, memo)
        if cloned_obj is v:
            if not _is_safe_immutable_identity(v):
                if not allow_unisolated_callable:
                    raise ValueError(
                        f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                        "deepcopy returned shared identity"
                    )
                shared_unisolated[0] = True
            memo[vid] = v
            return v
        if orig_stateful_ids:
            caller_shared_ids.update(orig_stateful_ids)
            cloned_stateful_ids, _ = _collect_stateful_ids(cloned_obj)
            if orig_stateful_ids & cloned_stateful_ids:
                if not allow_unisolated_callable:
                    raise ValueError(
                        f"Cannot safely isolate nested stateful object inside {_safe_type_name(v)!r}: "
                        "deepcopy retained shared identity"
                    )
                shared_unisolated[0] = True
        adapted_obj = _adapt_cloned_in_place(cloned_obj, _is_root=True)
        memo[vid] = adapted_obj
        return adapted_obj

    def _clone_function_obj(v: types.FunctionType, *, owner_cls: type | None = None) -> types.FunctionType:
        vid_f = id(v)
        ctx_key = (vid_f, id(owner_cls) if owner_cls is not None else None)
        if ctx_key not in audited_fn_ctx:
            audited_fn_ctx.add(ctx_key)
            if _fn_bytecode_unisolated(v, owner_cls=owner_cls):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate callable {v!r}: unsafe global/import/attribute mutation")
                shared_unisolated[0] = True
        if vid_f in memo:
            return memo[vid_f]
        keepalive.append(v)
        v_ann_chk = getattr(v, "__annotations__", None)
        has_mutable_ann = bool(
            isinstance(v_ann_chk, dict)
            and any(type(ak) is not str or not _is_safe_type_hint_annotation(av) for ak, av in v_ann_chk.items())
        )
        has_state = bool(
            v is not fn
            or v.__closure__
            or v.__defaults__ is not None
            or v.__kwdefaults__ is not None
            or getattr(v, "__dict__", None)
            or has_mutable_ann
        )
        if not has_state:
            memo[vid_f] = v
            return v
        old_cells = v.__closure__ or ()
        new_cells_list: list[types.CellType] = []
        for old_c in old_cells:
            cid = id(old_c)
            if cid in memo:
                new_cells_list.append(memo[cid])
            else:
                nc = types.CellType()
                memo[cid] = nc
                keepalive.append(old_c)
                new_cells_list.append(nc)
        new_cells = tuple(new_cells_list) if old_cells else None
        cloned_fn = types.FunctionType(
            v.__code__,
            v.__globals__,
            v.__name__,
            None,
            new_cells,
        )
        cloned_fn.__qualname__ = v.__qualname__
        cloned_fn.__doc__ = v.__doc__
        cloned_fn.__module__ = v.__module__
        memo[vid_f] = cloned_fn
        v_ann = getattr(v, "__annotations__", None)
        if isinstance(v_ann, dict) and v_ann:
            c_ann: dict[Any, Any] = {}
            for ak, av in v_ann.items():
                ck = ak if type(ak) is str else _clone_val(ak)
                cv_a = av if _is_safe_type_hint_annotation(av) else _clone_val(av)
                c_ann[ck] = cv_a
                if isinstance(cv_a, _CycleRef):
                    deferred_patches.append(
                        lambda d_a=c_ann, k_a=ck, tid=cv_a.target_id: d_a.__setitem__(k_a, memo[tid])
                    )
            cloned_fn.__annotations__ = c_ann
        for old_c, new_c in zip(old_cells, new_cells_list):
            try:
                c_content = old_c.cell_contents
            except ValueError:
                continue
            cv = _clone_val(c_content)
            if isinstance(cv, _CycleRef):
                deferred_patches.append(lambda cell=new_c, tid=cv.target_id: setattr(cell, "cell_contents", memo[tid]))
            else:
                new_c.cell_contents = cv
        if v.__defaults__ is not None:
            defs_val = _clone_val(v.__defaults__)
            if isinstance(defs_val, _CycleRef):
                deferred_patches.append(lambda f=cloned_fn, tid=defs_val.target_id: setattr(f, "__defaults__", memo[tid]))
            else:
                cloned_fn.__defaults__ = defs_val
        if v.__kwdefaults__ is not None:
            kwd_val = _clone_val(v.__kwdefaults__)
            if isinstance(kwd_val, _CycleRef):
                deferred_patches.append(lambda f=cloned_fn, tid=kwd_val.target_id: setattr(f, "__kwdefaults__", memo[tid]))
            else:
                cloned_fn.__kwdefaults__ = kwd_val
        if getattr(v, "__dict__", None):
            d_val = _clone_val(v.__dict__)
            cloned_fn.__dict__.update(d_val)
        return cloned_fn

    def _finalize_cloning() -> None:
        for patch_fn in deferred_patches:
            patch_fn()

    if callable(fn):
        if isinstance(fn, types.FunctionType):
            if _fn_bytecode_unisolated(fn):
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate callable {fn!r}: unsafe global/import/attribute mutation")
                return fn, "callable_unisolated_direct"
            try:
                _preclone_reachable_modules(fn)
                cloned = _clone_val(fn)
                _finalize_cloning()
            except Exception as exc:
                if not allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate callable {fn!r}: {exc}") from exc
                return fn, "callable_unisolated_direct"
            if cloned is not fn:
                return cloned, ("callable_unisolated_direct" if shared_unisolated[0] else "callable_isolated_clone")
            return fn, ("callable_unisolated_direct" if shared_unisolated[0] else "callable_direct")
        try:
            _preclone_reachable_modules(fn)
            cloned = _clone_val(fn)
            _finalize_cloning()
        except Exception as exc:
            if not allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate callable {fn!r}: {exc}") from exc
            return fn, "callable_unisolated_direct"
        if cloned is not fn:
            return cloned, ("callable_unisolated_direct" if shared_unisolated[0] else "callable_isolated_clone")
        if isinstance(fn, types.BuiltinFunctionType):
            b_self = getattr(fn, "__self__", None)
            if b_self is None or isinstance(b_self, (types.ModuleType, type)):
                return fn, ("callable_unisolated_direct" if shared_unisolated[0] else "callable_direct")
            if not allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate bound builtin method {fn!r} on stateful {type(b_self).__name__}")
            return fn, "callable_unisolated_direct"
        if not allow_unisolated_callable:
            raise ValueError(f"Callable {fn!r} returned shared identity after deepcopy; cannot guarantee state isolation")
        return fn, "callable_direct_shared"
    raise TypeError(f"Expected nn.Module or callable, got {type(fn).__name__}")


def _p99_index0(numel: int) -> int:
    """Nearest-rank 99th-percentile 0-based index for a sorted sequence of length `numel`."""
    if numel <= 1:
        return 0
    return min(numel - 1, max(0, math.ceil(0.99 * numel) - 1))


def _fmt_fraction_failing(n_fail: int, numel: int) -> float:
    """Format failing element fraction without ever rounding a positive failure rate down to 0.0."""
    if n_fail <= 0 or numel <= 0:
        return 0.0
    frac = n_fail / float(numel)
    r = round(frac, 6)
    return r if r > 0.0 else frac


class _TreeCycleRef:
    __slots__ = ("key",)

    def __init__(self, key: Any) -> None:
        self.key = key


@dataclasses.dataclass(frozen=True)
class _OpaqueDetachedSnapshot:
    """Immutable fail-closed placeholder when a mutable object cannot be deep-copied cleanly."""

    type_name: str
    copy_error: str
    frozen_attrs: tuple[tuple[str, Any], ...] = ()


def _np_byte_bounds(np_mod: Any, arr: Any) -> tuple[int, int]:
    """Return `(lo, hi)` byte bounds for a NumPy array across NumPy 1.x and 2.x."""
    au = getattr(getattr(np_mod, "lib", None), "array_utils", None)
    fn = getattr(au, "byte_bounds", None) or getattr(np_mod, "byte_bounds", None)
    if fn is not None:
        lo_b, hi_b = fn(arr)
        return int(lo_b), int(hi_b)
    ptr = int(arr.__array_interface__["data"][0])
    if arr.size == 0:
        return ptr, ptr
    lo = ptr
    hi = ptr
    for dim, st in zip(arr.shape, arr.strides):
        span = (int(dim) - 1) * int(st)
        if span < 0:
            lo += span
        else:
            hi += span
    return lo, hi + int(arr.itemsize)


def _numpy_root_base(arr: Any, np_mod: Any) -> Any:
    """Walk `.base` chain to the outermost owning `np.ndarray`."""
    cur = arr
    seen_b: set[int] = set()
    while isinstance(getattr(cur, "base", None), np_mod.ndarray):
        nxt = cur.base
        nid = id(nxt)
        if nid in seen_b:
            break
        seen_b.add(nid)
        cur = nxt
    return cur


def _numpy_storage_key_and_offset(arr: Any, np_mod: Any) -> tuple[tuple[Any, ...] | None, int]:
    """Return `(storage_identity_key, byte_offset_from_root)` for a non-object NumPy array."""
    try:
        root = _numpy_root_base(arr, np_mod)
        a_ptr = int(arr.__array_interface__["data"][0])
        r_base = getattr(root, "base", None)
        if torch.is_tensor(r_base):
            st_k = _storage_identity_key(r_base)
            st_ptr = int(r_base.untyped_storage().data_ptr())
            if st_k is not None:
                return st_k, (a_ptr - st_ptr if arr.size > 0 else 0)
        if r_base is not None:
            try:
                mv = memoryview(r_base).cast("B")
                base_u8 = np_mod.frombuffer(mv, dtype=np_mod.uint8)
                base_ptr = int(base_u8.__array_interface__["data"][0])
                base_n = int(base_u8.nbytes)
                a_lo, a_hi = _np_byte_bounds(np_mod, arr)
                off_b = a_ptr - base_ptr
                if (base_n == 0 and arr.size == 0) or (
                    base_n > 0 and a_lo >= base_ptr and a_hi <= base_ptr + base_n and 0 <= off_b <= base_n
                ):
                    return ("np_buf", id(r_base), base_ptr, base_n), (off_b if arr.size > 0 else 0)
            except Exception:
                pass
        r_lo, r_hi = _np_byte_bounds(np_mod, root)
        off = (a_ptr - r_lo) if (r_hi > r_lo and arr.size > 0) else 0
        return ("np_st", id(root), r_lo, r_hi), off
    except Exception:
        return None, 0


def _clone_ndarray_preserve_storage(
    arr: Any,
    np_mod: Any,
    storage_memo: dict[tuple[Any, ...], Any],
    keepalive: list[Any] | None = None,
    *,
    fail_on_unpreservable: bool = False,
) -> Any:
    """Clone a non-object NumPy array while preserving shared buffer views (including non-contiguous/buffer-backed roots), strides, offsets, and writeable flags."""
    try:
        root = _numpy_root_base(arr, np_mod)
        if keepalive is not None:
            keepalive.append(root)
        a_ptr = int(arr.__array_interface__["data"][0])
        a_lo, a_hi = _np_byte_bounds(np_mod, arr)
        r_base = getattr(root, "base", None)
        if torch.is_tensor(r_base):
            tb = r_base
            if keepalive is not None:
                keepalive.append(tb)
            st = tb.untyped_storage()
            st_k = _storage_identity_key(tb)
            st_ptr = int(st.data_ptr())
            st_nbytes = int(st.nbytes())
            off = a_ptr - st_ptr
            if (
                st_k is not None
                and (
                    (st_nbytes == 0 and arr.size == 0)
                    or (st_nbytes > 0 and a_lo >= st_ptr and a_hi <= st_ptr + st_nbytes and 0 <= off <= st_nbytes)
                )
            ):
                skey_t = ("raw", st_k, "cpu")
                c_u8_t = storage_memo.get(skey_t)
                if c_u8_t is None and tb.device.type == "cpu" and st_nbytes > 0 and st_ptr != 0:
                    c_u8_t = storage_memo.get(("cpu_span", st_ptr, st_nbytes))
                    if c_u8_t is not None:
                        storage_memo[skey_t] = c_u8_t
                if c_u8_t is None:
                    if st_nbytes == 0:
                        c_u8_t = torch.empty((0,), dtype=torch.uint8)
                    else:
                        c_u8_t = (
                            torch.empty(0, dtype=torch.uint8, device=tb.device)
                            .set_(st, 0, (st_nbytes,), (1,))
                            .detach()
                            .cpu()
                            .clone()
                        )
                    storage_memo[skey_t] = c_u8_t
                    if tb.device.type == "cpu" and st_nbytes > 0 and st_ptr != 0:
                        storage_memo.setdefault(("cpu_span", st_ptr, st_nbytes), c_u8_t)
                buf_u8 = c_u8_t.numpy()
                out_tv = np_mod.ndarray(
                    shape=arr.shape,
                    dtype=arr.dtype,
                    buffer=buf_u8,
                    offset=max(0, off),
                    strides=arr.strides,
                )
                if not arr.flags.writeable:
                    out_tv.flags.writeable = False
                return out_tv
        elif r_base is not None:
            if keepalive is not None:
                keepalive.append(r_base)
            try:
                mv = memoryview(r_base).cast("B")
                base_u8 = np_mod.frombuffer(mv, dtype=np_mod.uint8)
                base_ptr = int(base_u8.__array_interface__["data"][0])
                base_n = int(base_u8.nbytes)
                off_b = a_ptr - base_ptr
                if (base_n == 0 and arr.size == 0) or (
                    base_n > 0 and a_lo >= base_ptr and a_hi <= base_ptr + base_n and 0 <= off_b <= base_n
                ):
                    bkey_b = ("np_buf", id(r_base), base_ptr, base_n)
                    buf_u8 = storage_memo.get(bkey_b)
                    if buf_u8 is None:
                        buf_u8 = base_u8.copy()
                        storage_memo[bkey_b] = buf_u8
                    out_bv = np_mod.ndarray(
                        shape=arr.shape,
                        dtype=arr.dtype,
                        buffer=buf_u8,
                        offset=max(0, off_b),
                        strides=arr.strides,
                    )
                    if not arr.flags.writeable:
                        out_bv.flags.writeable = False
                    return out_bv
            except Exception:
                pass
        r_lo, r_hi = _np_byte_bounds(np_mod, root)
        nbytes_r = max(0, r_hi - r_lo)
        off = a_ptr - r_lo
        can_view = (
            (nbytes_r == 0 and arr.size == 0)
            or (
                nbytes_r > 0
                and a_lo >= r_lo
                and a_hi <= r_hi
                and 0 <= off <= nbytes_r
            )
        )
        if not can_view:
            if fail_on_unpreservable:
                return _CAST_FAILED
            out_cp = arr.copy()
            if not arr.flags.writeable:
                out_cp.flags.writeable = False
            return out_cp
        bkey = ("np_root", id(root), r_lo, r_hi)
        span_key_r = ("cpu_span", r_lo, nbytes_r) if (nbytes_r > 0 and r_lo != 0) else None
        buf_u8 = storage_memo.get(bkey)
        if buf_u8 is None and span_key_r is not None:
            c_u8_span = storage_memo.get(span_key_r)
            if c_u8_span is not None:
                buf_u8 = c_u8_span.numpy()
                storage_memo[bkey] = buf_u8
        if buf_u8 is None:
            if nbytes_r == 0:
                buf_u8 = np_mod.empty((0,), dtype=np_mod.uint8)
            else:
                c_u8_r = torch.empty((nbytes_r,), dtype=torch.uint8)
                buf_u8 = c_u8_r.numpy()
                if (root.flags.c_contiguous or root.flags.f_contiguous) and int(root.nbytes) == nbytes_r:
                    src_u8 = root.reshape(-1).view(np_mod.uint8) if root.flags.c_contiguous else root.T.reshape(-1).view(np_mod.uint8)
                    buf_u8[:] = src_u8
                else:
                    buf_u8.fill(0)
                    r_ptr = int(root.__array_interface__["data"][0])
                    dst_root = np_mod.ndarray(
                        shape=root.shape,
                        dtype=root.dtype,
                        buffer=buf_u8,
                        offset=max(0, r_ptr - r_lo),
                        strides=root.strides,
                    )
                    try:
                        if root.dtype.names and (not root.dtype.hasobject) and int(root.dtype.itemsize) > 0:
                            v_dt_r = np_mod.dtype(f"V{int(root.dtype.itemsize)}")
                            np_mod.copyto(dst_root.view(v_dt_r), np_mod.ndarray.view(root, np_mod.ndarray).view(v_dt_r))
                        else:
                            np_mod.copyto(dst_root, root)
                    except Exception:
                        for ix_r in np_mod.ndindex(root.shape):
                            dst_root[ix_r] = root[ix_r]
                if span_key_r is not None:
                    storage_memo[span_key_r] = c_u8_r
            storage_memo[bkey] = buf_u8
        out_v = np_mod.ndarray(
            shape=arr.shape,
            dtype=arr.dtype,
            buffer=buf_u8,
            offset=max(0, off),
            strides=arr.strides,
        )
        if not arr.flags.writeable:
            out_v.flags.writeable = False
        return out_v
    except Exception:
        if fail_on_unpreservable:
            return _CAST_FAILED
        return arr.copy()


def _to_cpu_detached_tree(
    val: Any,
    _memo: dict[int, Any] | None = None,
    _st_state: tuple[dict[tuple[Any, ...], Any], dict[int, torch.Tensor], list[Any]] | None = None,
    _active_imm: set[int] | None = None,
    _deferred: list[Callable[[], None]] | None = None,
) -> Any:
    is_root = _memo is None
    if _type_is_any(val, _PRIMITIVE_IMM_TYPES) or isinstance(val, range):
        return val
    if isinstance(val, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        if _is_strictly_immutable(val):
            return val
        return _OpaqueDetachedSnapshot(
            type_name=_safe_type_name(val),
            copy_error="uncopyable_live_runtime_object",
        )
    memo = _memo if _memo is not None else {}
    st_state = _st_state if _st_state is not None else ({}, {}, [])
    active_imm = _active_imm if _active_imm is not None else set()
    deferred = _deferred if _deferred is not None else []

    def _finish_snap(res: Any) -> Any:
        if is_root and deferred:
            pending = list(deferred)
            deferred.clear()
            for fn_p in pending:
                fn_p()
        return res

    storage_memo, base_clone_memo, keepalive = st_state
    vid = id(val)
    if vid in memo:
        return _finish_snap(memo[vid])
    if vid in active_imm:
        return _TreeCycleRef(vid)
    keepalive.append(val)
    if isinstance(val, slice):
        active_imm.add(vid)
        try:
            s_start = _to_cpu_detached_tree(val.start, memo, st_state, active_imm, deferred)
            s_stop = _to_cpu_detached_tree(val.stop, memo, st_state, active_imm, deferred)
            s_step = _to_cpu_detached_tree(val.step, memo, st_state, active_imm, deferred)
        finally:
            active_imm.discard(vid)
        sl_snap = slice(s_start, s_stop, s_step)
        memo[vid] = sl_snap
        return _finish_snap(sl_snap)
    if torch.is_tensor(val):
        t = val.detach()
        keepalive.append(t)
        if t.layout == torch.strided and not t.is_quantized:
            try:
                st_k_t = _storage_identity_key(t)
                raw_st_t = t.untyped_storage()
                st_ptr_t = int(raw_st_t.data_ptr())
                st_nb_t = int(raw_st_t.nbytes())
                if t.device.type == "cpu" and st_k_t is not None and st_nb_t > 0 and st_ptr_t != 0:
                    c_span_t = storage_memo.get(("cpu_span", st_ptr_t, st_nb_t))
                    if c_span_t is not None:
                        storage_memo.setdefault(("raw", st_k_t, "cpu"), c_span_t)
                out_t = _clone_tensor_preserve_storage(
                    t,
                    torch.device("cpu"),
                    t.dtype,
                    storage_memo,
                    base_clone_memo=base_clone_memo,
                ).detach()
                if t.device.type == "cpu" and st_k_t is not None and st_nb_t > 0 and st_ptr_t != 0:
                    c_raw_t = storage_memo.get(("raw", st_k_t, "cpu"))
                    if c_raw_t is not None:
                        storage_memo.setdefault(("cpu_span", st_ptr_t, st_nb_t), c_raw_t)
            except Exception:
                out_t = t.cpu() if t.device.type != "cpu" else t.clone()
        else:
            out_t = t.cpu() if t.device.type != "cpu" else t.clone()
        memo[vid] = out_t
        return _finish_snap(out_t)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(val, np_mod.ndarray):
        if val.dtype.hasobject:
            out_arr = np_mod.empty(val.shape, dtype=val.dtype)
            memo[vid] = out_arr
            for idx_n in np_mod.ndindex(val.shape):
                ce = _to_cpu_detached_tree(val[idx_n], memo, st_state, active_imm, deferred)
                out_arr[idx_n] = ce
                if isinstance(ce, _TreeCycleRef):
                    deferred.append(lambda tgt=out_arr, ix=idx_n, rk=ce.key: tgt.__setitem__(ix, memo[rk]))
            return _finish_snap(out_arr)
        out_arr = _clone_ndarray_preserve_storage(val, np_mod, storage_memo, keepalive=keepalive)
        memo[vid] = out_arr
        return _finish_snap(out_arr)
    if np_mod is not None and isinstance(val, np_mod.generic):
        if isinstance(val, np_mod.void):
            if val.dtype.names and val.dtype.hasobject:
                arr0_v = np_mod.empty((), dtype=val.dtype)
                out_nv = arr0_v[()]
                memo[vid] = out_nv
                for fname_v in val.dtype.names:
                    cfv = _to_cpu_detached_tree(val[fname_v], memo, st_state, active_imm, deferred)
                    if isinstance(cfv, _TreeCycleRef):
                        deferred.append(lambda tgt=out_nv, fn_k=fname_v, rk=cfv.key: tgt.__setitem__(fn_k, memo[rk]))
                    else:
                        out_nv[fname_v] = cfv
                return _finish_snap(out_nv)
            if int(val.dtype.itemsize) > 0:
                out_nv = np_mod.frombuffer(bytes(val), dtype=np_mod.uint8).copy().view(val.dtype)[0]
            else:
                out_nv = val.copy()
            memo[vid] = out_nv
            return _finish_snap(out_nv)
        return _finish_snap(val)
    if type(val) is tuple:
        active_imm.add(vid)
        try:
            res_t = tuple(_to_cpu_detached_tree(x, memo, st_state, active_imm, deferred) for x in val)
        finally:
            active_imm.discard(vid)
        memo[vid] = res_t
        return _finish_snap(res_t)
    def _copy_extra_attrs(src: Any, dst: Any, skip_names: frozenset[str] = frozenset()) -> None:
        if type(dst) is not type(src):
            return
        try:
            src_d = object.__getattribute__(src, "__dict__")
        except AttributeError:
            src_d = None
        if isinstance(src_d, dict) and src_d:
            try:
                dst_d = object.__getattribute__(dst, "__dict__")
            except AttributeError:
                dst_d = None
            if isinstance(dst_d, dict):
                for ek, ev in src_d.items():
                    if ek in skip_names:
                        continue
                    cev = _to_cpu_detached_tree(ev, memo, st_state, active_imm, deferred)
                    dst_d[ek] = cev
                    if isinstance(cev, _TreeCycleRef):
                        deferred.append(lambda tgt=dst_d, key=ek, rk=cev.key: tgt.__setitem__(key, memo[rk]))
        for cls_mro in _safe_mro(src):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in skip_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(src, type(src))
                    except AttributeError:
                        continue
                    csv = _to_cpu_detached_tree(sv, memo, st_state, active_imm, deferred)
                    try:
                        desc.__set__(dst, csv)
                        if isinstance(csv, _TreeCycleRef):
                            deferred.append(lambda tgt=dst, d=desc, rk=csv.key: d.__set__(tgt, memo[rk]))
                    except Exception:
                        pass

    if isinstance(val, tuple):
        active_imm.add(vid)
        try:
            t_parts = [_to_cpu_detached_tree(x, memo, st_state, active_imm, deferred) for x in tuple.__iter__(val)]
        finally:
            active_imm.discard(vid)
        if type(val) is tuple:
            res_ts: Any = tuple(t_parts)
            memo[vid] = res_ts
            return _finish_snap(res_ts)
        res_ts = None
        snap_err_t = ""
        try:
            res_ts = tuple.__new__(type(val), t_parts)
        except Exception as exc:
            snap_err_t = f"{type(exc).__name__}: {exc}"
            res_ts = None
        if res_ts is None or type(res_ts) is not type(val):
            try:
                res_ts = type(val)(*t_parts) if hasattr(val, "_fields") else type(val)(t_parts)
            except Exception as exc:
                snap_err_t = f"{type(exc).__name__}: {exc}"
                res_ts = None
        if res_ts is None or type(res_ts) is not type(val):
            op_t = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_t or "tuple_subclass_snapshot_failed",
            )
            memo[vid] = op_t
            return _finish_snap(op_t)
        memo[vid] = res_ts
        _copy_extra_attrs(val, res_ts)
        return _finish_snap(res_ts)
    if type(val) is list:
        out_l: list[Any] = []
        memo[vid] = out_l
        for idx_i, x in enumerate(val):
            cx = _to_cpu_detached_tree(x, memo, st_state, active_imm, deferred)
            out_l.append(cx)
            if isinstance(cx, _TreeCycleRef):
                deferred.append(lambda tgt=out_l, pos=idx_i, k=cx.key: tgt.__setitem__(pos, memo[k]))
        return _finish_snap(out_l)
    if isinstance(val, list):
        out_ls: Any = None
        snap_err_l = ""
        try:
            out_ls = list.__new__(type(val))
        except Exception as exc:
            snap_err_l = f"{type(exc).__name__}: {exc}"
            out_ls = None
        if out_ls is None or type(out_ls) is not type(val):
            try:
                out_ls = type(val)()
            except Exception as exc:
                snap_err_l = f"{type(exc).__name__}: {exc}"
                out_ls = None
        if out_ls is None or type(out_ls) is not type(val):
            op_l = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_l or "list_subclass_snapshot_failed",
            )
            memo[vid] = op_l
            return _finish_snap(op_l)
        memo[vid] = out_ls
        sub_def_l: list[Callable[[], None]] = []
        try:
            for idx_i, x in enumerate(list.__iter__(val)):
                cx = _to_cpu_detached_tree(x, memo, st_state, active_imm, deferred)
                list.append(out_ls, cx)
                if isinstance(cx, _TreeCycleRef):
                    sub_def_l.append(lambda tgt=out_ls, pos=idx_i, k=cx.key: list.__setitem__(tgt, pos, memo[k]))
            _copy_extra_attrs(val, out_ls)
            deferred.extend(sub_def_l)
            return _finish_snap(out_ls)
        except Exception as exc:
            op_l = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            memo[vid] = op_l
            return _finish_snap(op_l)
    if isinstance(val, collections.deque):
        out_dq: Any = None
        snap_err_dq = ""
        if type(val) is collections.deque:
            out_dq = collections.deque(maxlen=val.maxlen)
        else:
            try:
                out_dq = collections.deque.__new__(type(val))
                collections.deque.__init__(out_dq, (), val.maxlen)
            except Exception as exc:
                snap_err_dq = f"{type(exc).__name__}: {exc}"
                out_dq = None
            if out_dq is None or type(out_dq) is not type(val):
                try:
                    out_dq = type(val)(maxlen=val.maxlen)
                except Exception as exc:
                    snap_err_dq = f"{type(exc).__name__}: {exc}"
                    out_dq = None
        if out_dq is None or type(out_dq) is not type(val):
            op_dq = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_dq or "deque_subclass_snapshot_failed",
            )
            memo[vid] = op_dq
            return _finish_snap(op_dq)
        memo[vid] = out_dq
        sub_def_dq: list[Callable[[], None]] = []
        try:
            for idx_i, x in enumerate(collections.deque.__iter__(val)):
                cx = _to_cpu_detached_tree(x, memo, st_state, active_imm, deferred)
                collections.deque.append(out_dq, cx)
                if isinstance(cx, _TreeCycleRef):
                    sub_def_dq.append(lambda tgt=out_dq, pos=idx_i, k=cx.key: collections.deque.__setitem__(tgt, pos, memo[k]))
            if type(val) is not collections.deque:
                _copy_extra_attrs(val, out_dq)
            deferred.extend(sub_def_dq)
            return _finish_snap(out_dq)
        except Exception as exc:
            op_dq = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            memo[vid] = op_dq
            return _finish_snap(op_dq)
    if type(val) is dict:
        out_d: dict[Any, Any] = {}
        memo[vid] = out_d
        for k, v in val.items():
            ck = _to_cpu_detached_tree(k, memo, st_state, active_imm, deferred)
            cv = _to_cpu_detached_tree(v, memo, st_state, active_imm, deferred)
            if isinstance(ck, _TreeCycleRef):
                deferred.append(
                    lambda tgt=out_d, kr=ck, vr=cv: tgt.__setitem__(
                        memo[kr.key], memo[vr.key] if isinstance(vr, _TreeCycleRef) else vr
                    )
                )
            else:
                out_d[ck] = cv
                if isinstance(cv, _TreeCycleRef):
                    deferred.append(lambda tgt=out_d, key=ck, rk=cv.key: tgt.__setitem__(key, memo[rk]))
        return _finish_snap(out_d)
    if isinstance(val, dict):
        out_ds: Any = None
        snap_err_d = ""
        is_od_snap = isinstance(val, collections.OrderedDict)
        is_dd_snap = isinstance(val, collections.defaultdict)
        if is_dd_snap:
            try:
                out_ds = collections.defaultdict.__new__(type(val))
                collections.defaultdict.__init__(out_ds, val.default_factory)
            except Exception as exc:
                snap_err_d = f"{type(exc).__name__}: {exc}"
                out_ds = None
            if out_ds is None or type(out_ds) is not type(val):
                try:
                    out_ds = type(val)(val.default_factory)
                except Exception as exc:
                    snap_err_d = f"{type(exc).__name__}: {exc}"
                    out_ds = None
        elif is_od_snap:
            try:
                out_ds = collections.OrderedDict.__new__(type(val))
            except Exception as exc:
                snap_err_d = f"{type(exc).__name__}: {exc}"
                out_ds = None
            if out_ds is None or type(out_ds) is not type(val):
                try:
                    out_ds = type(val)()
                except Exception as exc:
                    snap_err_d = f"{type(exc).__name__}: {exc}"
                    out_ds = None
        else:
            try:
                out_ds = dict.__new__(type(val))
            except Exception as exc:
                snap_err_d = f"{type(exc).__name__}: {exc}"
                out_ds = None
            if out_ds is None or type(out_ds) is not type(val):
                try:
                    out_ds = type(val)()
                except Exception as exc:
                    snap_err_d = f"{type(exc).__name__}: {exc}"
                    out_ds = None
        if out_ds is None or type(out_ds) is not type(val):
            op_d = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_d or "dict_subclass_snapshot_failed",
            )
            memo[vid] = op_d
            return _finish_snap(op_d)
        memo[vid] = out_ds
        sub_def_d: list[Callable[[], None]] = []
        setitem_d = collections.OrderedDict.__setitem__ if is_od_snap else dict.__setitem__
        items_d = collections.OrderedDict.items(val) if is_od_snap else dict.items(val)
        try:
            for k, v in items_d:
                ck = _to_cpu_detached_tree(k, memo, st_state, active_imm, deferred)
                cv = _to_cpu_detached_tree(v, memo, st_state, active_imm, deferred)
                if isinstance(ck, _TreeCycleRef):
                    sub_def_d.append(
                        lambda tgt=out_ds, kr=ck, vr=cv, si=setitem_d: si(
                            tgt, memo[kr.key], memo[vr.key] if isinstance(vr, _TreeCycleRef) else vr
                        )
                    )
                else:
                    setitem_d(out_ds, ck, cv)
                    if isinstance(cv, _TreeCycleRef):
                        sub_def_d.append(lambda tgt=out_ds, key=ck, rk=cv.key, si=setitem_d: si(tgt, key, memo[rk]))
            _copy_extra_attrs(val, out_ds)
            deferred.extend(sub_def_d)
            return _finish_snap(out_ds)
        except Exception as exc:
            op_d = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            memo[vid] = op_d
            return _finish_snap(op_d)
    if isinstance(val, set):
        out_s: Any = None
        snap_err_s = ""
        if type(val) is set:
            out_s = set()
        else:
            try:
                out_s = set.__new__(type(val))
            except Exception as exc:
                snap_err_s = f"{type(exc).__name__}: {exc}"
                out_s = None
            if out_s is None or type(out_s) is not type(val):
                try:
                    out_s = type(val)()
                except Exception as exc:
                    snap_err_s = f"{type(exc).__name__}: {exc}"
                    out_s = None
        if out_s is None or type(out_s) is not type(val):
            op_s = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_s or "set_subclass_snapshot_failed",
            )
            memo[vid] = op_s
            return _finish_snap(op_s)
        memo[vid] = out_s
        sub_def_s: list[Callable[[], None]] = []
        try:
            for x in set.__iter__(val):
                cx = _to_cpu_detached_tree(x, memo, st_state, active_imm, deferred)
                if isinstance(cx, _TreeCycleRef):
                    sub_def_s.append(lambda tgt=out_s, rk=cx.key: set.add(tgt, memo[rk]))
                else:
                    set.add(out_s, cx)
            if type(val) is not set:
                _copy_extra_attrs(val, out_s)
            deferred.extend(sub_def_s)
            return _finish_snap(out_s)
        except Exception as exc:
            op_s = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            memo[vid] = op_s
            return _finish_snap(op_s)
    if isinstance(val, frozenset):
        active_imm.add(vid)
        try:
            items_fs = [_to_cpu_detached_tree(x, memo, st_state, active_imm, deferred) for x in frozenset.__iter__(val)]
        finally:
            active_imm.discard(vid)
        if type(val) is frozenset:
            res_fs: Any = frozenset(items_fs)
        else:
            res_fs = None
            snap_err_fs = ""
            try:
                res_fs = frozenset.__new__(type(val), items_fs)
            except Exception as exc:
                snap_err_fs = f"{type(exc).__name__}: {exc}"
                res_fs = None
            if res_fs is None or type(res_fs) is not type(val):
                try:
                    res_fs = type(val)(items_fs)
                except Exception as exc:
                    snap_err_fs = f"{type(exc).__name__}: {exc}"
                    res_fs = None
            if res_fs is None or type(res_fs) is not type(val):
                op_fs = _OpaqueDetachedSnapshot(
                    type_name=_safe_type_name(val),
                    copy_error=snap_err_fs or "frozenset_subclass_snapshot_failed",
                )
                memo[vid] = op_fs
                return _finish_snap(op_fs)
        memo[vid] = res_fs
        if type(val) is not frozenset:
            _copy_extra_attrs(val, res_fs)
        return _finish_snap(res_fs)
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        inst = object.__new__(type(val))
        memo[vid] = inst
        dc_field_names: set[str] = set()
        for f in dataclasses.fields(type(val)):
            dc_field_names.add(f.name)
            try:
                fv = object.__getattribute__(val, f.name)
            except AttributeError:
                continue
            cfv = _to_cpu_detached_tree(fv, memo, st_state, active_imm, deferred)
            object.__setattr__(inst, f.name, cfv)
            if isinstance(cfv, _TreeCycleRef):
                deferred.append(lambda tgt=inst, attr=f.name, rk=cfv.key: object.__setattr__(tgt, attr, memo[rk]))
        try:
            extra_d = object.__getattribute__(val, "__dict__")
        except AttributeError:
            extra_d = None
        if isinstance(extra_d, dict):
            for ek, ev in extra_d.items():
                if ek not in dc_field_names:
                    cev = _to_cpu_detached_tree(ev, memo, st_state, active_imm, deferred)
                    object.__setattr__(inst, ek, cev)
                    if isinstance(cev, _TreeCycleRef):
                        deferred.append(lambda tgt=inst, attr=ek, rk=cev.key: object.__setattr__(tgt, attr, memo[rk]))
        for cls_mro in _safe_mro(val):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in dc_field_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(val, type(val))
                    except AttributeError:
                        continue
                    csv = _to_cpu_detached_tree(sv, memo, st_state, active_imm, deferred)
                    desc.__set__(inst, csv)
                    if isinstance(csv, _TreeCycleRef):
                        deferred.append(lambda tgt=inst, d=desc, rk=csv.key: d.__set__(tgt, memo[rk]))
        return _finish_snap(inst)
    if isinstance(val, bytearray):
        if type(val) is bytearray:
            out_ba: Any = bytearray(val)
        else:
            out_ba = None
            snap_err_ba = ""
            try:
                out_ba = bytearray.__new__(type(val))
                bytearray.__init__(out_ba, _raw_bytearray_copy(val))
            except Exception as exc:
                snap_err_ba = f"{type(exc).__name__}: {exc}"
                out_ba = None
            if out_ba is None or type(out_ba) is not type(val):
                try:
                    out_ba = type(val)(_raw_bytearray_copy(val))
                except Exception as exc:
                    snap_err_ba = f"{type(exc).__name__}: {exc}"
                    out_ba = None
            if out_ba is None or type(out_ba) is not type(val):
                op_ba = _OpaqueDetachedSnapshot(
                    type_name=_safe_type_name(val),
                    copy_error=snap_err_ba or "bytearray_subclass_snapshot_failed",
                )
                memo[vid] = op_ba
                return _finish_snap(op_ba)
        memo[vid] = out_ba
        if type(val) is not bytearray:
            _copy_extra_attrs(val, out_ba)
        return _finish_snap(out_ba)
    if isinstance(val, memoryview):
        try:
            mv_raw = memoryview(val.tobytes())
            if val.format != "B" or val.ndim != 1:
                try:
                    mv_raw = mv_raw.cast(val.format, val.shape)
                except Exception:
                    pass
            memo[vid] = mv_raw
            return _finish_snap(mv_raw)
        except Exception as exc:
            op_mv = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            memo[vid] = op_mv
            return _finish_snap(op_mv)
    if isinstance(val, types.SimpleNamespace):
        if type(val) is types.SimpleNamespace:
            ns_snap: Any = types.SimpleNamespace()
        else:
            ns_snap = None
            snap_err_ns = ""
            try:
                ns_snap = types.SimpleNamespace.__new__(type(val))
            except Exception as exc:
                snap_err_ns = f"{type(exc).__name__}: {exc}"
                ns_snap = None
            if ns_snap is None or type(ns_snap) is not type(val):
                op_ns = _OpaqueDetachedSnapshot(
                    type_name=_safe_type_name(val),
                    copy_error=snap_err_ns or "simplenamespace_subclass_snapshot_failed",
                )
                memo[vid] = op_ns
                return _finish_snap(op_ns)
        memo[vid] = ns_snap
        _copy_extra_attrs(val, ns_snap)
        return _finish_snap(ns_snap)
    if (
        isinstance(val, (int, float, complex, str, bytes))
        and not isinstance(val, enum.Enum)
        and not _type_is_any(val, (bool, int, float, complex, str, bytes))
    ):
        sub_prim: Any = None
        snap_err_p = ""
        try:
            if isinstance(val, int):
                sub_prim = int.__new__(type(val), _raw_int(val))
            elif isinstance(val, float):
                sub_prim = float.__new__(type(val), _raw_float(val))
            elif isinstance(val, complex):
                sub_prim = complex.__new__(type(val), _raw_complex(val))
            elif isinstance(val, str):
                sub_prim = str.__new__(type(val), _raw_str(val))
            elif isinstance(val, bytes):
                sub_prim = bytes.__new__(type(val), _raw_bytes(val))
        except Exception as exc:
            snap_err_p = f"{type(exc).__name__}: {exc}"
            sub_prim = None
        if sub_prim is None or type(sub_prim) is not type(val):
            op_p = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_p or "primitive_subclass_snapshot_failed",
            )
            memo[vid] = op_p
            return _finish_snap(op_p)
        memo[vid] = sub_prim
        _copy_extra_attrs(val, sub_prim)
        return _finish_snap(sub_prim)
    # Snapshot arbitrary pure-Python mutable objects (e.g. Box/custom records) so downstream in-place mutations never alias prior hook snapshots;
    # avoid object.__new__ on C-extension types (e.g. io.BytesIO) whose native state lives outside __dict__/__slots__.
    def _new_is_pure_py_or_obj(cls_mro_x: type) -> bool:
        m_new = _safe_cls_dict(cls_mro_x).get("__new__", object.__new__)
        return bool(
            m_new is object.__new__
            or isinstance(m_new, types.FunctionType)
            or (isinstance(m_new, staticmethod) and isinstance(getattr(m_new, "__func__", None), types.FunctionType))
        )

    _is_pure_py_type = all(
        cls_mro is object
        or (
            bool(getattr(cls_mro, "__flags__", 0) & (1 << 9))
            and _new_is_pure_py_or_obj(cls_mro)
            and not any(
                isinstance(dv, types.GetSetDescriptorType) and dk not in ("__dict__", "__weakref__")
                for dk, dv in _safe_cls_dict(cls_mro).items()
            )
        )
        for cls_mro in _safe_mro(val)
    )
    try:
        obj_d = object.__getattribute__(val, "__dict__")
    except AttributeError:
        obj_d = None
    slot_vals: list[tuple[types.MemberDescriptorType, Any]] = []
    for cls_mro in _safe_mro(val):
        mro_d = _safe_cls_dict(cls_mro)
        slots = mro_d.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for sname in slots:
            if sname in ("__dict__", "__weakref__"):
                continue
            desc = mro_d.get(sname)
            if isinstance(desc, types.MemberDescriptorType):
                try:
                    slot_vals.append((desc, desc.__get__(val, type(val))))
                except AttributeError:
                    pass
    if _is_pure_py_type and (not _has_custom_copy_protocol(val)) and (isinstance(obj_d, dict) or slot_vals):
        try:
            snap = object.__new__(type(val))
            memo[vid] = snap
            if isinstance(obj_d, dict):
                snap_d = object.__getattribute__(snap, "__dict__")
                for ok, ov in obj_d.items():
                    cov = _to_cpu_detached_tree(ov, memo, st_state, active_imm, deferred)
                    snap_d[ok] = cov
                    if isinstance(cov, _TreeCycleRef):
                        deferred.append(lambda tgt=snap_d, key=ok, rk=cov.key: tgt.__setitem__(key, memo[rk]))
            for desc, sv in slot_vals:
                csv = _to_cpu_detached_tree(sv, memo, st_state, active_imm, deferred)
                desc.__set__(snap, csv)
                if isinstance(csv, _TreeCycleRef):
                    deferred.append(lambda tgt=snap, d=desc, rk=csv.key: d.__set__(tgt, memo[rk]))
            return _finish_snap(snap)
        except Exception:
            memo.pop(vid, None)
    if type(val) is io.BytesIO:
        bio_snap = io.BytesIO(val.getvalue())
        bio_snap.seek(val.tell())
        memo[vid] = bio_snap
        return _finish_snap(bio_snap)
    if type(val) is io.StringIO:
        sio_snap = io.StringIO(val.getvalue())
        sio_snap.seek(val.tell())
        memo[vid] = sio_snap
        return _finish_snap(sio_snap)
    if type(val) is array.array:
        arr_snap = array.array(val.typecode, val)
        memo[vid] = arr_snap
        return _finish_snap(arr_snap)
    if _is_strictly_immutable(val):
        memo[vid] = val
        return _finish_snap(val)
    try:
        if _has_custom_copy_protocol(val):
            raise TypeError(f"refusing to invoke custom copy protocol on {_safe_type_name(val)} during isolated snapshot")
        if _contains_tensor(val):
            raise TypeError(f"refusing to deepcopy tensor-bearing non-pure-Python object {_safe_type_name(val)} without CPU detachment")
        copied = copy.deepcopy(val)
        if copied is val:
            raise TypeError(f"deepcopy returned live shared identity for {_safe_type_name(val)}")
        memo[vid] = copied
        return _finish_snap(copied)
    except Exception as exc:
        snap_attrs_list: list[tuple[str, Any]] = []
        active_imm.add(vid)
        try:
            if isinstance(obj_d, dict):
                for ok, ov in sorted(obj_d.items(), key=lambda kv: str(kv[0])):
                    try:
                        snap_attrs_list.append((str(ok), _to_cpu_detached_tree(ov, memo, st_state, active_imm, deferred)))
                    except Exception:
                        snap_attrs_list.append((str(ok), f"<unclonable:{_safe_type_name(ov)}>"))
            for desc, sv in slot_vals:
                sname_s = getattr(desc, "__name__", str(desc))
                try:
                    snap_attrs_list.append((str(sname_s), _to_cpu_detached_tree(sv, memo, st_state, active_imm, deferred)))
                except Exception:
                    snap_attrs_list.append((str(sname_s), f"<unclonable:{_safe_type_name(sv)}>"))
        finally:
            active_imm.discard(vid)
        opaque_snap = _OpaqueDetachedSnapshot(
            type_name=_safe_type_name(val),
            copy_error=f"{type(exc).__name__}: {exc}",
            frozen_attrs=tuple(snap_attrs_list),
        )
        memo[vid] = opaque_snap
        return _finish_snap(opaque_snap)


def _safe_scalar_val(v: Any) -> Any:
    if isinstance(v, complex):
        return {"real": _safe_scalar_val(float(v.real)), "imag": _safe_scalar_val(float(v.imag))}
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "+Inf" if v > 0 else "-Inf"
        return float(v)
    if isinstance(v, bool) or isinstance(v, str) or v is None:
        return v
    if isinstance(v, int):
        if abs(v) <= 2**53:
            return int(v)
        try:
            return str(v)
        except ValueError:
            bl = v.bit_length()
            sign = "-" if v < 0 else ""
            top = abs(v) >> max(0, bl - 64)
            return f"{sign}0x{top:x}...({bl} bits)"
    try:
        return str(v)
    except Exception:
        return f"<{_safe_type_name(v)}>"


def _tensor_leaf_witness(
    ref_t: torch.Tensor,
    cand_t: torch.Tensor,
    *,
    path: str,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    if tuple(ref_t.shape) != tuple(cand_t.shape):
        return {
            "path": path,
            "kind": "shape_mismatch",
            "shape_ref": list(ref_t.shape),
            "shape_cand": list(cand_t.shape),
            "passed": False,
            "max_abs_diff": None,
            "worst_abs_diff": None,
            "max_rel_diff": None,
            "max_norm_violation": float("inf"),
            "worst_index": None,
            "max_abs_index": None,
            "ref_value": None,
            "cand_value": None,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "fraction_failing": 1.0,
        }

    numel = int(ref_t.numel())
    r_cpu = ref_t.detach().cpu()
    c_cpu = cand_t.detach().cpu()
    if r_cpu.layout != torch.strided:
        r_cpu = r_cpu.to_dense()
    if c_cpu.layout != torch.strided:
        c_cpu = c_cpu.to_dense()
    if (r_cpu.dtype == torch.bool) != (c_cpu.dtype == torch.bool):
        w_idx = ([0] * r_cpu.ndim if r_cpu.ndim > 0 else []) if numel > 0 else None
        r_v0 = _safe_scalar_val(r_cpu.reshape(-1)[0].item()) if numel > 0 else None
        c_v0 = _safe_scalar_val(c_cpu.reshape(-1)[0].item()) if numel > 0 else None
        return {
            "path": path,
            "kind": "dtype_mismatch",
            "shape": list(r_cpu.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": numel,
            "passed": False,
            "max_abs_diff": None,
            "worst_abs_diff": None,
            "max_rel_diff": None,
            "max_norm_violation": float("inf"),
            "worst_index": w_idx,
            "max_abs_index": None,
            "ref_value": r_v0,
            "cand_value": c_v0,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "underflow_flush_count": 0,
            "fraction_failing": 1.0,
            "sign_flipped": False,
        }

    if numel == 0:
        return {
            "path": path,
            "kind": "tensor",
            "shape": list(ref_t.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": 0,
            "passed": True,
            "max_abs_diff": 0.0,
            "worst_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_norm_violation": 0.0,
            "median_abs_diff": 0.0,
            "p99_abs_diff": 0.0,
            "worst_index": None,
            "max_abs_index": None,
            "ref_value": None,
            "cand_value": None,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "underflow_flush_count": 0,
            "fraction_failing": 0.0,
            "sign_flipped": False,
        }

    if r_cpu.dtype == torch.bool and c_cpu.dtype == torch.bool:
        diff_mask = r_cpu != c_cpu
        n_fail = int(diff_mask.sum().item())
        w_idx: list[int] | None = None
        r_v: Any = None
        c_v: Any = None
        has_zero_ref_mismatch = False
        if n_fail > 0:
            zero_ref_mm = (~r_cpu) & c_cpu
            has_zero_ref_mismatch = bool(zero_ref_mm.any().item())
            pick_mask = zero_ref_mm if has_zero_ref_mismatch else diff_mask
            flat_i = int(pick_mask.reshape(-1).nonzero(as_tuple=False)[0].item())
            coord = [int(i) for i in _unravel_flat_index(flat_i, tuple(r_cpu.shape))]
            w_idx = coord
            r_v = bool(r_cpu.reshape(-1)[flat_i].item())
            c_v = bool(c_cpu.reshape(-1)[flat_i].item())
        nv = float("inf") if n_fail > 0 else 0.0
        max_rel_b = (float("inf") if has_zero_ref_mismatch else 1.0) if n_fail > 0 else 0.0
        n_zeros = numel - n_fail
        med_abs_b = 1.0 if (numel // 2) >= n_zeros and n_fail > 0 else 0.0
        p99_abs_b = 1.0 if _p99_index0(numel) >= n_zeros and n_fail > 0 else 0.0
        return {
            "path": path,
            "kind": "bool_tensor",
            "shape": list(r_cpu.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": numel,
            "passed": n_fail == 0,
            "max_abs_diff": 1.0 if n_fail > 0 else 0.0,
            "worst_abs_diff": 1.0 if n_fail > 0 else 0.0,
            "max_rel_diff": max_rel_b,
            "max_norm_violation": nv,
            "median_abs_diff": med_abs_b,
            "p99_abs_diff": p99_abs_b,
            "worst_index": w_idx,
            "max_abs_index": w_idx,
            "ref_value": r_v,
            "cand_value": c_v,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": int(n_fail),
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail, numel),
            "sign_flipped": False,
        }

    if getattr(r_cpu, "is_quantized", False):
        r_cpu = r_cpu.dequantize().to(torch.float64)
    if getattr(c_cpu, "is_quantized", False):
        c_cpu = c_cpu.dequantize().to(torch.float64)

    r_is_int = (not r_cpu.is_floating_point()) and (not r_cpu.is_complex())
    c_is_int = (not c_cpu.is_floating_point()) and (not c_cpu.is_complex())

    # Exact integer OR large-integer mixed int/float tensor comparison without float64 precision truncation
    if r_is_int and c_is_int:
        r_flat = r_cpu.reshape(-1)
        c_flat = c_cpu.reshape(-1)
        if (r_cpu.dtype == torch.uint64 or c_cpu.dtype == torch.uint64) and (r_cpu.dtype != c_cpu.dtype):
            u_t = r_flat if r_cpu.dtype == torch.uint64 else c_flat
            s_t = c_flat if r_cpu.dtype == torch.uint64 else r_flat
            neq_mask = (s_t < 0) | (u_t != s_t.clamp(min=0).to(torch.uint64))
        else:
            neq_mask = r_flat != c_flat
        neq_idxs = neq_mask.nonzero(as_tuple=False).reshape(-1)
        n_neq = int(neq_idxs.numel())
        if n_neq == 0:
            return {
                "path": path,
                "kind": "int_tensor",
                "shape": list(r_cpu.shape),
                "dtype_ref": str(ref_t.dtype),
                "dtype_cand": str(cand_t.dtype),
                "numel": numel,
                "passed": True,
                "max_abs_diff": 0.0,
                "worst_abs_diff": 0.0,
                "max_rel_diff": 0.0,
                "max_norm_violation": 0.0,
                "median_abs_diff": 0.0,
                "p99_abs_diff": 0.0,
                "worst_index": [0] * r_cpu.ndim if r_cpu.ndim > 0 else [],
                "max_abs_index": [0] * r_cpu.ndim if r_cpu.ndim > 0 else [],
                "ref_value": int(r_flat[0].item()),
                "cand_value": int(c_flat[0].item()),
                "nan_count": 0,
                "inf_count": 0,
                "nonfinite_mismatch_count": 0,
                "underflow_flush_count": 0,
                "fraction_failing": 0.0,
                "sign_flipped": False,
            }
        atol_frac = Fraction(float(atol))
        rtol_frac = Fraction(float(rtol))
        n_fail = 0
        max_abs_int = 0
        max_rel_val = 0.0
        max_norm_frac: Fraction | None = Fraction(0)
        worst_norm_flat = int(neq_idxs[0].item())
        worst_abs_flat = worst_norm_flat
        worst_abs_int_at_norm = 0
        all_diffs_exact: list[int] | None = None
        safe_int64 = (
            r_cpu.dtype != torch.uint64
            and c_cpu.dtype != torch.uint64
            and (r_cpu.dtype != torch.int64 or (int(r_flat.min().item()) >= -(2**52) and int(r_flat.max().item()) <= (2**52)))
            and (c_cpu.dtype != torch.int64 or (int(c_flat.min().item()) >= -(2**52) and int(c_flat.max().item()) <= (2**52)))
        )
        scan_idxs = neq_idxs.tolist()
        for fi in scan_idxs:
            rv = int(r_flat[fi].item())
            cv = int(c_flat[fi].item())
            ad_int = abs(cv - rv)
            tol_frac = atol_frac + rtol_frac * Fraction(abs(rv))
            passes_elem = Fraction(ad_int) <= tol_frac
            if not passes_elem:
                n_fail += 1
            if ad_int > max_abs_int:
                max_abs_int = ad_int
                worst_abs_flat = fi
            if rv != 0:
                rel_v = _safe_float_inf(Fraction(ad_int, abs(rv)))
                if rel_v > max_rel_val:
                    max_rel_val = rel_v
            elif ad_int > 0:
                max_rel_val = float("inf")
            if not passes_elem and tol_frac <= 0:
                if max_norm_frac is not None:
                    max_norm_frac = None
                    worst_norm_flat = fi
                    worst_abs_int_at_norm = ad_int
            elif max_norm_frac is not None and tol_frac > 0:
                nv_frac = Fraction(ad_int) / tol_frac
                if nv_frac > max_norm_frac:
                    max_norm_frac = nv_frac
                    worst_norm_flat = fi
                    worst_abs_int_at_norm = ad_int
        if worst_norm_flat == int(neq_idxs[0].item()) and worst_abs_int_at_norm == 0:
            worst_abs_int_at_norm = abs(int(c_flat[worst_norm_flat].item()) - int(r_flat[worst_norm_flat].item()))

        if safe_int64:
            all_abs_t = torch.abs(r_flat.to(torch.int64) - c_flat.to(torch.int64)).to(torch.float64)
            med_abs_i = float(torch.kthvalue(all_abs_t, numel // 2 + 1).values.item())
            p99_abs_i = float(torch.kthvalue(all_abs_t, _p99_index0(numel) + 1).values.item())
        else:
            all_diffs_exact = sorted(abs(int(c_flat[fi].item()) - int(r_flat[fi].item())) for fi in scan_idxs)
            zeros_n = numel - n_neq
            def _exact_int_q(q_rank: int) -> float:
                if q_rank < zeros_n:
                    return 0.0
                return _safe_float_inf(all_diffs_exact[q_rank - zeros_n])
            med_abs_i = _exact_int_q(numel // 2)
            p99_abs_i = _exact_int_q(_p99_index0(numel))

        if max_norm_frac is None:
            max_norm_val = float("inf")
        else:
            max_norm_val = _safe_float_inf(max_norm_frac)
            if n_fail > 0 and max_norm_val <= 1.0:
                max_norm_val = math.nextafter(1.0, float("inf"))
        coord_norm = [int(i) for i in _unravel_flat_index(worst_norm_flat, tuple(r_cpu.shape))]
        coord_abs = [int(i) for i in _unravel_flat_index(worst_abs_flat, tuple(r_cpu.shape))]
        r_s = int(r_flat[worst_norm_flat].item())
        c_s = int(c_flat[worst_norm_flat].item())
        return {
            "path": path,
            "kind": "int_tensor",
            "shape": list(r_cpu.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": numel,
            "passed": n_fail == 0,
            "max_abs_diff": _safe_float_inf(max_abs_int),
            "worst_abs_diff": _safe_float_inf(worst_abs_int_at_norm),
            "max_rel_diff": max_rel_val,
            "max_norm_violation": max_norm_val,
            "median_abs_diff": med_abs_i,
            "p99_abs_diff": p99_abs_i,
            "worst_index": coord_norm,
            "max_abs_index": coord_abs,
            "ref_value": r_s,
            "cand_value": c_s,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": int(n_fail),
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail, numel),
            "sign_flipped": bool((r_s > 0 and c_s < 0) or (r_s < 0 and c_s > 0)),
        }

    # Mixed (integer vs floating-point/complex) comparison with >52-bit or uint64 integers: use exact Fraction elementwise
    if r_is_int != c_is_int:
        int_t = r_cpu if r_is_int else c_cpu
        flt_t = c_cpu if r_is_int else r_cpu
        needs_exact_mix = bool(
            int_t.dtype == torch.uint64
            or (int_t.dtype == torch.int64 and (int(int_t.min().item()) < -(2**52) or int(int_t.max().item()) > (2**52)))
        )
        if needs_exact_mix:
            r_flat = r_cpu.reshape(-1)
            c_flat = c_cpu.reshape(-1)
            atol_frac = Fraction(float(atol))
            rtol_frac = Fraction(float(rtol))
            n_fail = 0
            n_bad_nf = 0
            if c_cpu.is_complex():
                nan_c = int((torch.isnan(c_flat.real) | torch.isnan(c_flat.imag)).sum().item())
                inf_c = int((torch.isinf(c_flat.real) | torch.isinf(c_flat.imag)).sum().item())
            elif not c_is_int:
                nan_c = int(torch.isnan(c_flat).sum().item())
                inf_c = int(torch.isinf(c_flat).sum().item())
            else:
                nan_c, inf_c = 0, 0
            if r_cpu.is_complex():
                ref_nan_c = int((torch.isnan(r_flat.real) | torch.isnan(r_flat.imag)).sum().item())
                ref_inf_c = int((torch.isinf(r_flat.real) | torch.isinf(r_flat.imag)).sum().item())
            elif not r_is_int:
                ref_nan_c = int(torch.isnan(r_flat).sum().item())
                ref_inf_c = int(torch.isinf(r_flat).sum().item())
            else:
                ref_nan_c, ref_inf_c = 0, 0
            max_abs_f = 0.0
            max_abs_sq: Fraction | None = Fraction(0)
            max_rel_f = 0.0
            max_norm_frac: Fraction | None = Fraction(0)
            worst_flat = 0
            worst_abs_flat = 0
            worst_abs_at = 0.0
            all_ad_f: list[float] = []
            for fi in range(numel):
                rv_raw = r_flat[fi].item()
                cv_raw = c_flat[fi].item()
                rv_re = float(rv_raw.real) if isinstance(rv_raw, complex) else (int(rv_raw) if r_is_int else float(rv_raw))
                rv_im = float(rv_raw.imag) if isinstance(rv_raw, complex) else 0.0
                cv_re = float(cv_raw.real) if isinstance(cv_raw, complex) else (int(cv_raw) if c_is_int else float(cv_raw))
                cv_im = float(cv_raw.imag) if isinstance(cv_raw, complex) else 0.0
                if not (math.isfinite(rv_re) and math.isfinite(rv_im) and math.isfinite(cv_re) and math.isfinite(cv_im)):
                    n_bad_nf += 1
                    n_fail += 1
                    max_abs_f = float("inf")
                    max_abs_sq = None
                    max_rel_f = float("inf")
                    max_norm_frac = None
                    if n_bad_nf == 1:
                        worst_flat = fi
                        worst_abs_flat = fi
                        worst_abs_at = float("inf")
                    all_ad_f.append(float("inf"))
                    continue
                ad_sq = Fraction(0)
                r_sq = Fraction(0)
                if rv_im == 0.0 and cv_im == 0.0:
                    rf_fr = Fraction(rv_re)
                    cf_fr = Fraction(cv_re)
                    ad_fr = abs(cf_fr - rf_fr)
                    ad_sq = ad_fr * ad_fr
                    r_abs_fr = abs(rf_fr)
                    r_sq = r_abs_fr * r_abs_fr
                    tol_fr = atol_frac + rtol_frac * r_abs_fr
                    ok_el = ad_fr <= tol_fr
                    ad_fl = _safe_float_inf(ad_fr)
                else:
                    dr = Fraction(cv_re) - Fraction(rv_re)
                    di = Fraction(cv_im) - Fraction(rv_im)
                    ad_sq = dr * dr + di * di
                    rv_re_fr = Fraction(rv_re)
                    rv_im_fr = Fraction(rv_im)
                    r_sq = rv_re_fr * rv_re_fr + rv_im_fr * rv_im_fr
                    # Exact rational test for sqrt(ad_sq) <= atol_frac + rtol_frac * sqrt(r_sq)
                    a2 = atol_frac * atol_frac
                    rt2_r = (rtol_frac * rtol_frac) * r_sq
                    if atol_frac == 0:
                        ok_el = ad_sq <= rt2_r
                    elif rtol_frac == 0:
                        ok_el = ad_sq <= a2
                    else:
                        d_expr = ad_sq - a2 - rt2_r
                        if d_expr <= 0:
                            ok_el = True
                        else:
                            ok_el = (d_expr * d_expr) <= (Fraction(4) * a2 * rt2_r)
                    with localcontext() as dctx:
                        dctx.prec = 80
                        ad_dec = (Decimal(ad_sq.numerator) / Decimal(ad_sq.denominator)).sqrt() if ad_sq > 0 else Decimal(0)
                        rm_dec = (Decimal(r_sq.numerator) / Decimal(r_sq.denominator)).sqrt() if r_sq > 0 else Decimal(0)
                        tol_dec = Decimal(atol_frac.numerator) / Decimal(atol_frac.denominator) + (
                            (Decimal(rtol_frac.numerator) / Decimal(rtol_frac.denominator)) * rm_dec
                        )
                        ad_fl = float(ad_dec)
                        if not math.isfinite(ad_fl):
                            ad_fl = float("inf")
                        ad_fr = Fraction(ad_dec) if ad_dec.is_finite() else None  # type: ignore[assignment]
                        r_abs_fr = Fraction(rm_dec) if rm_dec.is_finite() else Fraction(0)
                        tol_fr = Fraction(tol_dec) if tol_dec.is_finite() else Fraction(0)
                        # Ensure exact monotonicity when ok_el is False vs Decimal conversion
                        if not ok_el and tol_dec > 0 and ad_dec > 0:
                            nv_dec = ad_dec / tol_dec
                            nv_fr_exact = Fraction(nv_dec) if nv_dec.is_finite() else None
                            if nv_fr_exact is not None and nv_fr_exact <= 1:
                                nv_fr_exact = Fraction(math.nextafter(1.0, float("inf")))
                            ad_fr = (nv_fr_exact * tol_fr) if (nv_fr_exact is not None and tol_fr > 0) else ad_fr  # type: ignore[assignment]
                all_ad_f.append(ad_fl)
                if not ok_el:
                    n_fail += 1
                if max_abs_sq is not None and ad_sq > max_abs_sq:
                    max_abs_sq = ad_sq
                    max_abs_f = ad_fl
                    worst_abs_flat = fi
                if r_abs_fr > 0:
                    rl_v = _safe_float_inf(ad_fr / r_abs_fr) if ad_fr is not None else float("inf")
                    if rl_v > max_rel_f:
                        max_rel_f = rl_v
                elif r_sq > 0 and ad_sq > 0:
                    with localcontext() as dctx:
                        dctx.prec = 80
                        ad_dec_r = (Decimal(ad_sq.numerator) / Decimal(ad_sq.denominator)).sqrt()
                        rm_dec_r = (Decimal(r_sq.numerator) / Decimal(r_sq.denominator)).sqrt()
                        rl_v = float(ad_dec_r / rm_dec_r)
                        if rl_v > max_rel_f:
                            max_rel_f = rl_v
                elif r_sq == 0 and ad_sq > 0:
                    max_rel_f = float("inf")
                if not ok_el and tol_fr <= 0:
                    if max_norm_frac is not None:
                        max_norm_frac = None
                        worst_flat = fi
                        worst_abs_at = ad_fl
                elif max_norm_frac is not None and tol_fr > 0 and ad_fr is not None:
                    nv_fr = ad_fr / tol_fr
                    if not ok_el and nv_fr <= 1:
                        nv_fr = Fraction(math.nextafter(1.0, float("inf")))
                    if nv_fr > max_norm_frac:
                        max_norm_frac = nv_fr
                        worst_flat = fi
                        worst_abs_at = ad_fl
            max_nv_out = float("inf") if max_norm_frac is None else _safe_float_inf(max_norm_frac)
            if n_fail > 0 and max_nv_out <= 1.0:
                max_nv_out = math.nextafter(1.0, float("inf"))
            all_ad_f.sort()
            r_w = r_flat[worst_flat].item()
            c_w = c_flat[worst_flat].item()
            sf_mix = bool(
                (not isinstance(r_w, complex))
                and (not isinstance(c_w, complex))
                and math.isfinite(float(r_w))
                and math.isfinite(float(c_w))
                and ((r_w > 0 and c_w < 0) or (r_w < 0 and c_w > 0))
            )
            return {
                "path": path,
                "kind": "tensor",
                "shape": list(r_cpu.shape),
                "dtype_ref": str(ref_t.dtype),
                "dtype_cand": str(cand_t.dtype),
                "numel": numel,
                "passed": n_fail == 0,
                "max_abs_diff": max_abs_f,
                "worst_abs_diff": worst_abs_at,
                "max_rel_diff": max_rel_f,
                "max_norm_violation": max_nv_out,
                "median_abs_diff": all_ad_f[numel // 2],
                "p99_abs_diff": all_ad_f[_p99_index0(numel)],
                "worst_index": [int(i) for i in _unravel_flat_index(worst_flat, tuple(r_cpu.shape))],
                "max_abs_index": [int(i) for i in _unravel_flat_index(worst_abs_flat, tuple(r_cpu.shape))],
                "ref_value": _safe_scalar_val(r_w),
                "cand_value": _safe_scalar_val(c_w),
                "nan_count": nan_c,
                "inf_count": inf_c,
                "ref_nan_count": ref_nan_c,
                "ref_inf_count": ref_inf_c,
                "nonfinite_mismatch_count": n_bad_nf,
                "n_fail_finite": max(0, n_fail - n_bad_nf),
                "underflow_flush_count": 0,
                "fraction_failing": _fmt_fraction_failing(n_fail, numel),
                "sign_flipped": sf_mix,
            }

    is_cmp = bool(r_cpu.is_complex() or c_cpu.is_complex())
    if is_cmp:
        r_val = r_cpu.to(torch.complex128)
        c_val = c_cpu.to(torch.complex128)
        nan_c = int((torch.isnan(c_val.real) | torch.isnan(c_val.imag)).sum().item())
        inf_c = int((torch.isinf(c_val.real) | torch.isinf(c_val.imag)).sum().item())
        ref_nan_c = int((torch.isnan(r_val.real) | torch.isnan(r_val.imag)).sum().item())
        ref_inf_c = int((torch.isinf(r_val.real) | torch.isinf(r_val.imag)).sum().item())
        r_fin_t = torch.isfinite(r_val.real) & torch.isfinite(r_val.imag)
        c_fin_t = torch.isfinite(c_val.real) & torch.isfinite(c_val.imag)
        fin_both = r_fin_t & c_fin_t
        same_re = (r_val.real == c_val.real) | (torch.isnan(r_val.real) & torch.isnan(c_val.real))
        same_im = (r_val.imag == c_val.imag) | (torch.isnan(r_val.imag) & torch.isnan(c_val.imag))
        same_nf = (~fin_both) & same_re & same_im
        bad_nf = (~fin_both) & (~same_nf)
        diff_abs = torch.abs(c_val - r_val)
        r_mag = torch.abs(r_val)
    else:
        r_val = r_cpu.to(torch.float64)
        c_val = c_cpu.to(torch.float64)
        nan_c = int(torch.isnan(c_val).sum().item())
        inf_c = int(torch.isinf(c_val).sum().item())
        ref_nan_c = int(torch.isnan(r_val).sum().item())
        ref_inf_c = int(torch.isinf(r_val).sum().item())
        r_fin_t = torch.isfinite(r_val)
        c_fin_t = torch.isfinite(c_val)
        fin_both = r_fin_t & c_fin_t
        same_nf = (~fin_both) & ((r_val == c_val) | (torch.isnan(r_val) & torch.isnan(c_val)))
        bad_nf = (~fin_both) & (~same_nf)
        diff_abs = torch.abs(c_val - r_val)
        r_mag = torch.abs(r_val)
    ref_fin_cand_nf_t = int((r_fin_t & (~c_fin_t)).sum().item())

    tol_t = float(atol) + float(rtol) * r_mag
    safe_diff = torch.where(fin_both, diff_abs, torch.zeros_like(diff_abs))
    safe_r_mag = torch.where(fin_both, r_mag, torch.zeros_like(r_mag))
    denom_rel = torch.where(safe_r_mag > 0.0, safe_r_mag, torch.ones_like(safe_r_mag))
    rel_t = torch.where(
        fin_both & (safe_diff > 0.0),
        torch.where(safe_r_mag > 0.0, safe_diff / denom_rel, torch.full_like(safe_diff, float("inf"))),
        torch.zeros_like(safe_diff),
    )
    norm_t = torch.where(
        fin_both & (safe_diff > 0.0),
        torch.where(tol_t > 0.0, safe_diff / tol_t, torch.full_like(safe_diff, float("inf"))),
        torch.zeros_like(safe_diff),
    )

    over_mask = fin_both & (~torch.isfinite(diff_abs) | ~torch.isfinite(tol_t) | ~torch.isfinite(r_mag))
    if bool(over_mask.any().item()):
        scale_val = 0.25
        r_sc = r_val * scale_val
        c_sc = c_val * scale_val
        sd_sc = torch.abs(c_sc - r_sc)
        sm_sc = torch.abs(r_sc)
        st_sc = (float(atol) * scale_val) + float(rtol) * sm_sc
        ok_sc = over_mask & torch.isfinite(sd_sc) & torch.isfinite(sm_sc) & torch.isfinite(st_sc)
        sc_denom = torch.where(sm_sc > 0.0, sm_sc, torch.ones_like(sm_sc))
        rel_sc = torch.where(
            sd_sc > 0.0,
            torch.where(sm_sc > 0.0, sd_sc / sc_denom, torch.full_like(sd_sc, float("inf"))),
            torch.zeros_like(sd_sc),
        )
        norm_sc = torch.where(
            sd_sc > 0.0,
            torch.where(st_sc > 0.0, sd_sc / st_sc, torch.full_like(sd_sc, float("inf"))),
            torch.zeros_like(sd_sc),
        )
        rel_t = torch.where(ok_sc, rel_sc, rel_t)
        norm_t = torch.where(ok_sc, norm_sc, norm_t)
        still_over = over_mask & (~ok_sc)
        if bool(still_over.any().item()):
            atol_fr = Fraction(float(atol))
            rtol_fr = Fraction(float(rtol))
            r_fl_o = r_val.reshape(-1)
            c_fl_o = c_val.reshape(-1)
            rel_fl_o = rel_t.reshape(-1)
            norm_fl_o = norm_t.reshape(-1)
            for oi in still_over.reshape(-1).nonzero(as_tuple=False).reshape(-1).tolist():
                rv_o = r_fl_o[oi].item()
                cv_o = c_fl_o[oi].item()
                if is_cmp:
                    dr_fr = Fraction(float(cv_o.real)) - Fraction(float(rv_o.real))
                    di_fr = Fraction(float(cv_o.imag)) - Fraction(float(rv_o.imag))
                    rv_re_fr = Fraction(float(rv_o.real))
                    rv_im_fr = Fraction(float(rv_o.imag))
                    ad_sq = dr_fr * dr_fr + di_fr * di_fr
                    rm_sq = rv_re_fr * rv_re_fr + rv_im_fr * rv_im_fr
                    if rm_sq > 0:
                        rel_fl_o[oi] = _safe_sqrt_pos_fraction(ad_sq / rm_sq) if ad_sq > 0 else 0.0
                    if ad_sq == 0:
                        norm_fl_o[oi] = 0.0
                    elif atol_fr <= 0 and (rtol_fr <= 0 or rm_sq == 0):
                        norm_fl_o[oi] = float("inf")
                    elif atol_fr == 0:
                        norm_fl_o[oi] = _safe_sqrt_pos_fraction((ad_sq / rm_sq) / (rtol_fr * rtol_fr))
                    else:
                        # Exact power-of-2 L2 scaling avoids float64 overflow/underflow without falling back to L1 norm
                        max_mag = max(
                            abs(float(rv_o.real)),
                            abs(float(rv_o.imag)),
                            abs(float(cv_o.real)),
                            abs(float(cv_o.imag)),
                            float(atol),
                        )
                        _, exp_s = math.frexp(max_mag) if max_mag > 0.0 else (0.0, 0)
                        pow2 = Fraction(1, 1 << exp_s) if exp_s >= 0 else Fraction(1 << (-exp_s))
                        ad_s = _safe_sqrt_pos_fraction(ad_sq * pow2 * pow2)
                        rm_s = _safe_sqrt_pos_fraction(rm_sq * pow2 * pow2)
                        tol_s = _safe_float_inf(atol_fr * pow2) + (float(rtol) * rm_s)
                        if tol_s <= 0.0:
                            norm_fl_o[oi] = float("inf")
                        elif math.isinf(tol_s):
                            norm_fl_o[oi] = 0.0
                        else:
                            norm_fl_o[oi] = ad_s / tol_s
                else:
                    ad_fr = abs(Fraction(float(cv_o)) - Fraction(float(rv_o)))
                    rm_fr = abs(Fraction(float(rv_o)))
                    rel_fl_o[oi] = _safe_float_inf(ad_fr / rm_fr) if (ad_fr > 0 and rm_fr > 0) else 0.0
                    tol_fr = atol_fr + rtol_fr * rm_fr
                    if ad_fr == 0:
                        norm_fl_o[oi] = 0.0
                    elif tol_fr <= 0:
                        norm_fl_o[oi] = float("inf")
                    else:
                        norm_fl_o[oi] = _safe_float_inf(ad_fr / tol_fr)

    # Exact finite tolerance failure mask avoiding float64/complex128 boundary rounding bias
    def _complex_exact_exceeds_tol(r_z: complex, c_z: complex, a_fr: Fraction, r_fr: Fraction) -> bool:
        dr_f = Fraction(float(c_z.real)) - Fraction(float(r_z.real))
        di_f = Fraction(float(c_z.imag)) - Fraction(float(r_z.imag))
        ad_sq = dr_f * dr_f + di_f * di_f
        if ad_sq == 0:
            return False
        rr_f = Fraction(float(r_z.real))
        ri_f = Fraction(float(r_z.imag))
        rm_sq = rr_f * rr_f + ri_f * ri_f
        a_sq = a_fr * a_fr
        r_sq = r_fr * r_fr
        lhs = ad_sq - a_sq - r_sq * rm_sq
        if lhs <= 0:
            return False
        return bool((lhs * lhs) > (4 * a_sq * r_sq * rm_sq))

    fin_fail_mask = (fin_both & (~over_mask) & (safe_diff > tol_t)) | (over_mask & (norm_t > 1.0))
    if is_cmp:
        near_bnd_c = (
            fin_both
            & (~over_mask)
            & ((c_val.real != r_val.real) | (c_val.imag != r_val.imag))
            & (safe_diff >= tol_t * (1.0 - 1e-13))
            & (safe_diff <= tol_t * (1.0 + 1e-13))
        )
        exact_check_c = near_bnd_c | over_mask
        if bool(exact_check_c.any().item()):
            atol_fr_b = Fraction(float(atol))
            rtol_fr_b = Fraction(float(rtol))
            r_fl_b = r_val.reshape(-1)
            c_fl_b = c_val.reshape(-1)
            ff_fl_b = fin_fail_mask.reshape(-1)
            for bi in exact_check_c.reshape(-1).nonzero(as_tuple=False).reshape(-1).tolist():
                ff_fl_b[bi] = _complex_exact_exceeds_tol(r_fl_b[bi].item(), c_fl_b[bi].item(), atol_fr_b, rtol_fr_b)
    else:
        near_bnd = (
            fin_both
            & (~over_mask)
            & (c_val != r_val)
            & (safe_diff >= tol_t * (1.0 - 1e-13))
            & (safe_diff <= tol_t * (1.0 + 1e-13))
        )
        exact_check_r = near_bnd | over_mask
        if bool(exact_check_r.any().item()):
            atol_fr_b = Fraction(float(atol))
            rtol_fr_b = Fraction(float(rtol))
            r_fl_b = r_val.reshape(-1)
            c_fl_b = c_val.reshape(-1)
            ff_fl_b = fin_fail_mask.reshape(-1)
            for bi in exact_check_r.reshape(-1).nonzero(as_tuple=False).reshape(-1).tolist():
                ad_fb = abs(Fraction(float(c_fl_b[bi].item())) - Fraction(float(r_fl_b[bi].item())))
                tol_fb = atol_fr_b + rtol_fr_b * abs(Fraction(float(r_fl_b[bi].item())))
                ff_fl_b[bi] = bool(ad_fb > tol_fb)
    if bool((fin_fail_mask & (norm_t <= 1.0)).any().item()):
        norm_t = torch.where(fin_fail_mask & (norm_t <= 1.0), torch.full_like(norm_t, math.nextafter(1.0, float("inf"))), norm_t)

    n_bad_nf = int(bad_nf.sum().item())
    n_fail_fin = int(fin_fail_mask.sum().item())
    n_fail = n_bad_nf + n_fail_fin
    passed = n_fail == 0

    flat_diff = safe_diff.reshape(-1)
    max_abs = float("inf") if n_bad_nf > 0 else float(flat_diff.max().item())
    max_rel = float("inf") if n_bad_nf > 0 else float(rel_t.reshape(-1).max().item())
    max_norm = float("inf") if n_bad_nf > 0 else float(norm_t.reshape(-1).max().item())

    flat_abs_idx = int(bad_nf.reshape(-1).nonzero(as_tuple=False)[0].item()) if n_bad_nf > 0 else int(torch.argmax(flat_diff).item())
    if n_bad_nf > 0:
        flat_i = flat_abs_idx
    else:
        flat_norm = norm_t.reshape(-1)
        flat_i = int(torch.argmax(flat_norm if float(flat_norm.max().item()) > 0.0 else flat_diff).item())

    coord = [int(i) for i in _unravel_flat_index(flat_i, tuple(r_cpu.shape))]
    coord_max_abs = [int(i) for i in _unravel_flat_index(flat_abs_idx, tuple(r_cpu.shape))]
    r_scalar = r_val.reshape(-1)[flat_i].item()
    c_scalar = c_val.reshape(-1)[flat_i].item()
    worst_abs_at_coord = float("inf") if n_bad_nf > 0 else float(flat_diff[flat_i].item())
    sign_flip = bool(
        (not is_cmp)
        and math.isfinite(r_scalar)
        and math.isfinite(c_scalar)
        and ((r_scalar > 0.0 and c_scalar < 0.0) or (r_scalar < 0.0 and c_scalar > 0.0))
    )

    min_normal_cand = float(torch.finfo(cand_t.dtype).tiny) if cand_t.is_floating_point() else 0.0
    underflow_c = (
        int((fin_both & (r_mag > 0.0) & (r_mag < min_normal_cand) & (torch.abs(c_val) == 0.0) & fin_fail_mask).sum().item())
        if min_normal_cand > 0.0
        else 0
    )

    # Exact O(N) deterministic quantiles via kthvalue without strided sampling bias
    eff_diff = torch.where(bad_nf, torch.full_like(diff_abs, float("inf")), safe_diff).reshape(-1)
    med_abs = float(torch.kthvalue(eff_diff, numel // 2 + 1).values.item())
    p99_abs = float(torch.kthvalue(eff_diff, _p99_index0(numel) + 1).values.item())

    return {
        "path": path,
        "kind": "tensor",
        "shape": list(r_cpu.shape),
        "dtype_ref": str(ref_t.dtype),
        "dtype_cand": str(cand_t.dtype),
        "numel": numel,
        "passed": passed,
        "max_abs_diff": max_abs,
        "worst_abs_diff": worst_abs_at_coord,
        "max_rel_diff": max_rel,
        "max_norm_violation": max_norm,
        "median_abs_diff": med_abs,
        "p99_abs_diff": p99_abs,
        "worst_index": coord,
        "max_abs_index": coord_max_abs,
        "ref_value": _safe_scalar_val(r_scalar),
        "cand_value": _safe_scalar_val(c_scalar),
        "nan_count": nan_c,
        "inf_count": inf_c,
        "ref_nan_count": ref_nan_c,
        "ref_inf_count": ref_inf_c,
        "nonfinite_mismatch_count": n_bad_nf,
        "ref_finite_cand_nonfinite_count": ref_fin_cand_nf_t,
        "n_fail_finite": n_fail_fin,
        "underflow_flush_count": underflow_c,
        "fraction_failing": _fmt_fraction_failing(n_fail, numel),
        "sign_flipped": sign_flip,
    }


def _unravel_flat_index(flat_idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    coords: list[int] = []
    rem = int(flat_idx)
    for dim in reversed(shape):
        if dim <= 0:
            coords.append(0)
        else:
            coords.append(rem % dim)
            rem //= dim
    return tuple(reversed(coords))


def _numpy_numeric_array_witness(
    np_mod: Any,
    ref_arr: Any,
    cand_arr: Any,
    *,
    path: str,
    rtol: float,
    atol: float,
    kind: str = "ndarray",
) -> dict[str, Any]:
    """Full-precision native NumPy numerical comparison for dtypes unsupported by torch.from_numpy (e.g. longdouble, clongdouble, uint64)."""
    shape = tuple(ref_arr.shape)
    numel = int(ref_arr.size)
    if numel == 0:
        return {
            "path": path,
            "kind": kind,
            "shape": list(shape),
            "dtype_ref": str(ref_arr.dtype),
            "dtype_cand": str(cand_arr.dtype),
            "numel": 0,
            "passed": True,
            "max_abs_diff": 0.0,
            "worst_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_norm_violation": 0.0,
            "median_abs_diff": 0.0,
            "p99_abs_diff": 0.0,
            "worst_index": None,
            "max_abs_index": None,
            "ref_value": None,
            "cand_value": None,
            "nan_count": 0,
            "inf_count": 0,
            "ref_nan_count": 0,
            "ref_inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": 0,
            "underflow_flush_count": 0,
            "fraction_failing": 0.0,
            "sign_flipped": False,
        }
    r_flat = ref_arr.reshape(-1)
    c_flat = cand_arr.reshape(-1)
    is_int_only = ref_arr.dtype.kind in ("b", "i", "u") and cand_arr.dtype.kind in ("b", "i", "u")
    if is_int_only:
        atol_fr = Fraction(float(atol))
        rtol_fr = Fraction(float(rtol))
        n_fail = 0
        worst_idx_flat = 0
        max_abs_idx_flat = 0
        worst_nv = -1.0
        max_abs_f = 0.0
        max_rel_f = 0.0
        abs_list: list[float] = []
        for i in range(numel):
            rv = int(r_flat[i])
            cv = int(c_flat[i])
            ad_fr = abs(Fraction(cv) - Fraction(rv))
            tol_fr = atol_fr + rtol_fr * abs(Fraction(rv))
            ok_i = ad_fr <= tol_fr
            ad_f = _safe_float_inf(ad_fr)
            abs_list.append(ad_f)
            rel_f = _safe_float_inf(ad_fr / abs(Fraction(rv))) if rv != 0 else (0.0 if ad_fr == 0 else float("inf"))
            if ok_i:
                nv_f = 0.0 if tol_fr <= 0 else _safe_float_inf(ad_fr / tol_fr)
            else:
                n_fail += 1
                nv_f = float("inf") if tol_fr <= 0 else max(_safe_float_inf(ad_fr / tol_fr), math.nextafter(1.0, float("inf")))
            if ad_f > max_abs_f:
                max_abs_f = ad_f
                max_abs_idx_flat = i
            if rel_f > max_rel_f:
                max_rel_f = rel_f
            if nv_f > worst_nv:
                worst_nv = nv_f
                worst_idx_flat = i
        if worst_nv <= 0.0 and max_abs_f > 0.0:
            worst_idx_flat = max_abs_idx_flat
        rv_wi = int(r_flat[worst_idx_flat])
        cv_wi = int(c_flat[worst_idx_flat])
        sign_flip = bool((rv_wi > 0 and cv_wi < 0) or (rv_wi < 0 and cv_wi > 0))
        abs_sorted = sorted(abs_list)
        w_coord = [] if kind == "numpy_scalar" else list(np_mod.unravel_index(worst_idx_flat, shape))
        m_coord = [] if kind == "numpy_scalar" else list(np_mod.unravel_index(max_abs_idx_flat, shape))
        return {
            "path": path,
            "kind": kind,
            "shape": list(shape),
            "dtype_ref": str(ref_arr.dtype),
            "dtype_cand": str(cand_arr.dtype),
            "numel": numel,
            "passed": n_fail == 0,
            "max_abs_diff": max_abs_f,
            "worst_abs_diff": abs_list[worst_idx_flat],
            "max_rel_diff": max_rel_f,
            "max_norm_violation": max(0.0, worst_nv),
            "median_abs_diff": abs_sorted[numel // 2],
            "p99_abs_diff": abs_sorted[_p99_index0(numel)],
            "worst_index": [int(x) for x in w_coord],
            "max_abs_index": [int(x) for x in m_coord],
            "ref_value": _safe_scalar_val(rv_wi),
            "cand_value": _safe_scalar_val(cv_wi),
            "nan_count": 0,
            "inf_count": 0,
            "ref_nan_count": 0,
            "ref_inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": n_fail,
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail, numel),
            "sign_flipped": sign_flip,
        }
    if (
        (r_flat.dtype.kind in ("i", "u") and r_flat.dtype.itemsize >= 8 and c_flat.dtype.kind in ("f", "c"))
        or (c_flat.dtype.kind in ("i", "u") and c_flat.dtype.itemsize >= 8 and r_flat.dtype.kind in ("f", "c"))
    ):
        # Exact mixed 64-bit integer vs float/complex comparison via infinite-precision Fractions (zero float64/Decimal rounding).
        is_cx_m = r_flat.dtype.kind == "c" or c_flat.dtype.kind == "c"

        def _is_extended_float_dtype(dt_x: Any) -> bool:
            try:
                fi_x = np_mod.finfo(dt_x)
                return bool(int(fi_x.nmant) > 52 or int(fi_x.maxexp) > 1024)
            except Exception:
                return int(getattr(dt_x, "itemsize", 8)) > 8

        atol_fm = Fraction(float(atol))
        rtol_fm = Fraction(float(rtol))

        def _elem_to_frac_pair(el: Any, knd: str) -> tuple[Fraction | None, Fraction | None, bool, bool]:
            if knd in ("i", "u"):
                return Fraction(int(el)), Fraction(0), False, False
            if knd == "c":
                re_v, im_v = el.real, el.imag
                has_nan = bool(np_mod.isnan(re_v) or np_mod.isnan(im_v))
                has_inf = bool(np_mod.isinf(re_v) or np_mod.isinf(im_v))
                if has_nan or has_inf:
                    return None, None, has_nan, has_inf
                rd = _np_float_to_exact_fraction(re_v, np_mod)
                id_ = _np_float_to_exact_fraction(im_v, np_mod)
                return rd, id_, False, False
            has_nan = bool(np_mod.isnan(el))
            has_inf = bool((not has_nan) and np_mod.isinf(el))
            if has_nan or has_inf:
                return None, None, has_nan, has_inf
            fd = _np_float_to_exact_fraction(el, np_mod)
            return fd, Fraction(0), False, False

        nan_c_m = inf_c_m = ref_nan_m = ref_inf_m = nf_mm_m = ref_fin_cand_nf_m = n_fail_fin_m = 0
        max_abs_m = worst_abs_m = max_rel_m = worst_nv_m = 0.0
        worst_i_m = max_abs_i_m = 0
        abs_vals_m: list[float] = []
        for idx_m in range(numel):
            re_r, im_r, r_nan, r_inf = _elem_to_frac_pair(r_flat[idx_m], r_flat.dtype.kind)
            re_c, im_c, c_nan, c_inf = _elem_to_frac_pair(c_flat[idx_m], c_flat.dtype.kind)
            if r_nan:
                ref_nan_m += 1
            if r_inf:
                ref_inf_m += 1
            if c_nan:
                nan_c_m += 1
            if c_inf:
                inf_c_m += 1
            if re_r is None or re_c is None:
                if re_r is not None and re_c is None:
                    ref_fin_cand_nf_m += 1
                nf_mm_m += 1
                abs_vals_m.append(float("inf"))
                if nf_mm_m == 1:
                    worst_i_m = idx_m
                    max_abs_i_m = idx_m
                worst_nv_m = float("inf")
                worst_abs_m = float("inf")
                max_abs_m = float("inf")
                max_rel_m = float("inf")
                continue
            assert im_r is not None and im_c is not None
            if is_cx_m:
                failed_m, ad_fm, rel_fm, nv_fm = _exact_fraction_tol_check_complex(
                    re_r, im_r, re_c, im_c, atol_fm, rtol_fm
                )
            else:
                failed_m, ad_fm, rel_fm, nv_fm = _exact_fraction_tol_check_real(re_r, re_c, atol_fm, rtol_fm)
            abs_vals_m.append(ad_fm)
            if rel_fm > max_rel_m:
                max_rel_m = rel_fm
            if nf_mm_m == 0 and ad_fm > max_abs_m:
                max_abs_m = ad_fm
                max_abs_i_m = idx_m
            if failed_m:
                n_fail_fin_m += 1
            if nf_mm_m == 0 and (nv_fm > worst_nv_m or (nv_fm == worst_nv_m and ad_fm > worst_abs_m)):
                worst_nv_m = nv_fm
                worst_abs_m = ad_fm
                worst_i_m = idx_m
        abs_vals_m.sort()
        n_fail_tot_m = nf_mm_m + n_fail_fin_m
        w_coord_m = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(worst_i_m, shape)]
        m_coord_m = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(max_abs_i_m, shape)]
        rv_m_el = r_flat[worst_i_m]
        cv_m_el = c_flat[worst_i_m]
        sign_flip_m = False
        if not is_cx_m:
            re_rw_m, _im_rw_m, _r_nan_w, _r_inf_w = _elem_to_frac_pair(rv_m_el, r_flat.dtype.kind)
            re_cw_m, _im_cw_m, _c_nan_w, _c_inf_w = _elem_to_frac_pair(cv_m_el, c_flat.dtype.kind)
            if re_rw_m is not None and re_cw_m is not None:
                sign_flip_m = bool((re_rw_m > 0 and re_cw_m < 0) or (re_rw_m < 0 and re_cw_m > 0))
        r_ext_m = r_flat.dtype.kind in ("i", "u") or _is_extended_float_dtype(r_flat.dtype)
        c_ext_m = c_flat.dtype.kind in ("i", "u") or _is_extended_float_dtype(c_flat.dtype)
        return {
            "path": path,
            "kind": kind,
            "shape": list(shape),
            "dtype_ref": str(ref_arr.dtype),
            "dtype_cand": str(cand_arr.dtype),
            "numel": numel,
            "passed": n_fail_tot_m == 0,
            "max_abs_diff": max_abs_m,
            "worst_abs_diff": worst_abs_m,
            "max_rel_diff": max_rel_m,
            "max_norm_violation": worst_nv_m,
            "median_abs_diff": abs_vals_m[numel // 2],
            "p99_abs_diff": abs_vals_m[_p99_index0(numel)],
            "worst_index": w_coord_m,
            "max_abs_index": m_coord_m,
            "ref_value": str(rv_m_el) if r_ext_m else _safe_scalar_val(rv_m_el.item()),
            "cand_value": str(cv_m_el) if c_ext_m else _safe_scalar_val(cv_m_el.item()),
            "nan_count": nan_c_m,
            "inf_count": inf_c_m,
            "ref_nan_count": ref_nan_m,
            "ref_inf_count": ref_inf_m,
            "nonfinite_mismatch_count": nf_mm_m,
            "ref_finite_cand_nonfinite_count": ref_fin_cand_nf_m,
            "n_fail_finite": n_fail_fin_m,
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail_tot_m, numel),
            "sign_flipped": sign_flip_m,
        }
    common_dt = np_mod.result_type(r_flat.dtype, c_flat.dtype)
    if common_dt.kind not in ("f", "c"):
        common_dt = np_mod.float64
    rv_a = r_flat.astype(common_dt, copy=False)
    cv_a = c_flat.astype(common_dt, copy=False)
    is_cx = common_dt.kind == "c"
    if is_cx:
        r_fin = np_mod.isfinite(rv_a.real) & np_mod.isfinite(rv_a.imag)
        c_fin = np_mod.isfinite(cv_a.real) & np_mod.isfinite(cv_a.imag)
        nan_c = int(np_mod.sum(np_mod.isnan(cv_a.real) | np_mod.isnan(cv_a.imag)))
        inf_c = int(np_mod.sum(np_mod.isinf(cv_a.real) | np_mod.isinf(cv_a.imag)))
        ref_nan_c = int(np_mod.sum(np_mod.isnan(rv_a.real) | np_mod.isnan(rv_a.imag)))
        ref_inf_c = int(np_mod.sum(np_mod.isinf(rv_a.real) | np_mod.isinf(rv_a.imag)))
        same_re = (rv_a.real == cv_a.real) | (np_mod.isnan(rv_a.real) & np_mod.isnan(cv_a.real))
        same_im = (rv_a.imag == cv_a.imag) | (np_mod.isnan(rv_a.imag) & np_mod.isnan(cv_a.imag))
        fin_both = r_fin & c_fin
        same_nf = (~fin_both) & same_re & same_im
    else:
        r_fin = np_mod.isfinite(rv_a)
        c_fin = np_mod.isfinite(cv_a)
        nan_c = int(np_mod.sum(np_mod.isnan(cv_a)))
        inf_c = int(np_mod.sum(np_mod.isinf(cv_a)))
        ref_nan_c = int(np_mod.sum(np_mod.isnan(rv_a)))
        ref_inf_c = int(np_mod.sum(np_mod.isinf(rv_a)))
        fin_both = r_fin & c_fin
        same_nf = (~fin_both) & ((rv_a == cv_a) | (np_mod.isnan(rv_a) & np_mod.isnan(cv_a)))
    bad_nf = (~fin_both) & (~same_nf)
    nf_mm = int(np_mod.sum(bad_nf))
    ref_fin_cand_nf = int(np_mod.sum(r_fin & (~c_fin)))
    with np_mod.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r_mag = np_mod.abs(rv_a)
        ad_all = np_mod.where(fin_both, np_mod.abs(cv_a - rv_a), 0.0)
        tol_all = float(atol) + float(rtol) * np_mod.where(fin_both, r_mag, 0.0)
        fail_fin = fin_both & (ad_all > tol_all)
        n_fail_fin = int(np_mod.sum(fail_fin))
        if cand_arr.dtype.kind == "f":
            min_norm_c = np_mod.finfo(cand_arr.dtype).tiny
            uf_c = int(np_mod.sum(fail_fin & (r_mag > 0) & (r_mag < min_norm_c) & (np_mod.abs(cv_a) == 0)))
        else:
            uf_c = 0
        n_fail_tot = nf_mm + n_fail_fin
        nv_fin = np_mod.where(
            fin_both,
            np_mod.where(
                tol_all > 0,
                ad_all / tol_all,
                np_mod.where(ad_all > 0, np_mod.inf, 0.0),
            ),
            0.0,
        )
        rel_fin = np_mod.where(
            fin_both,
            np_mod.where(r_mag > 0, ad_all / r_mag, np_mod.where(ad_all > 0, np_mod.inf, 0.0)),
            0.0,
        )
        over_np = fin_both & (~np_mod.isfinite(ad_all) | ~np_mod.isfinite(tol_all) | ~np_mod.isfinite(r_mag))
        eps_np = float(np_mod.finfo(ad_all.dtype).eps) if ad_all.dtype.kind == "f" else float(np_mod.finfo(np_mod.float64).eps)
        near_bnd_np = fin_both & (~over_np) & (
            ((ad_all > 0) & (np_mod.abs(ad_all - tol_all) <= (64.0 * eps_np) * np_mod.maximum(ad_all, tol_all)))
            | ((ad_all == 0) & (rv_a != cv_a))
        )
        still_over_np = np_mod.zeros(rv_a.shape, dtype=bool)
        if bool(np_mod.any(over_np)):
            sc_dt = rv_a.real.dtype if is_cx else rv_a.dtype
            sc_val = sc_dt.type(0.25)
            r_sc = rv_a * sc_val
            c_sc = cv_a * sc_val
            ad_sc = np_mod.where(fin_both, np_mod.abs(c_sc - r_sc), 0.0)
            rm_sc = np_mod.where(fin_both, np_mod.abs(r_sc), 0.0)
            tol_sc = (float(atol) * 0.25) + float(rtol) * rm_sc
            ok_sc = over_np & np_mod.isfinite(ad_sc) & np_mod.isfinite(rm_sc) & np_mod.isfinite(tol_sc)
            near_sc = ok_sc & (ad_sc > 0) & (np_mod.abs(ad_sc - tol_sc) <= (64.0 * eps_np) * np_mod.maximum(ad_sc, tol_sc))
            ok_sc_clean = ok_sc & (~near_sc)
            fail_sc = ad_sc > tol_sc
            nv_sc = np_mod.where(tol_sc > 0, ad_sc / tol_sc, np_mod.where(ad_sc > 0, np_mod.inf, 0.0))
            rel_sc = np_mod.where(rm_sc > 0, ad_sc / rm_sc, np_mod.where(ad_sc > 0, np_mod.inf, 0.0))
            fail_fin = np_mod.where(ok_sc_clean, fail_sc, fail_fin)
            nv_fin = np_mod.where(ok_sc_clean, nv_sc, nv_fin)
            rel_fin = np_mod.where(ok_sc_clean, rel_sc, rel_fin)
            still_over_np = over_np & (~ok_sc_clean)
        need_exact_np = still_over_np | near_bnd_np
        if bool(np_mod.any(need_exact_np)):
            atol_fn = Fraction(float(atol))
            rtol_fn = Fraction(float(rtol))
            for oi_np in np_mod.flatnonzero(need_exact_np).tolist():
                rv_o_np = rv_a[oi_np]
                cv_o_np = cv_a[oi_np]
                if is_cx:
                    r_re_f = _np_float_to_exact_fraction(rv_o_np.real, np_mod)
                    r_im_f = _np_float_to_exact_fraction(rv_o_np.imag, np_mod)
                    c_re_f = _np_float_to_exact_fraction(cv_o_np.real, np_mod)
                    c_im_f = _np_float_to_exact_fraction(cv_o_np.imag, np_mod)
                    failed_ex, _ad_ex, rel_ex, nv_ex = _exact_fraction_tol_check_complex(
                        r_re_f, r_im_f, c_re_f, c_im_f, atol_fn, rtol_fn
                    )
                else:
                    r_f = _np_float_to_exact_fraction(rv_o_np, np_mod)
                    c_f = _np_float_to_exact_fraction(cv_o_np, np_mod)
                    failed_ex, _ad_ex, rel_ex, nv_ex = _exact_fraction_tol_check_real(r_f, c_f, atol_fn, rtol_fn)
                fail_fin[oi_np] = failed_ex
                nv_fin[oi_np] = nv_ex
                rel_fin[oi_np] = rel_ex
        if bool(np_mod.any(over_np)) or bool(np_mod.any(need_exact_np)):
            n_fail_fin = int(np_mod.sum(fail_fin))
            if cand_arr.dtype.kind == "f":
                min_norm_c = np_mod.finfo(cand_arr.dtype).tiny
                uf_c = int(np_mod.sum(fail_fin & (r_mag > 0) & (r_mag < min_norm_c) & (np_mod.abs(cv_a) == 0)))
            n_fail_tot = nf_mm + n_fail_fin
    nv_all = np_mod.where(bad_nf, np_mod.inf, nv_fin)
    if nf_mm > 0:
        max_abs_idx_flat = int(np_mod.flatnonzero(bad_nf)[0])
        worst_idx_flat = max_abs_idx_flat
        worst_nv_f = float("inf")
        worst_abs_f = float("inf")
        max_abs_f = float("inf")
        max_rel_f = float("inf")
    else:
        max_abs_idx_flat = int(np_mod.argmax(ad_all))
        worst_idx_flat = int(np_mod.argmax(nv_all if float(np_mod.max(nv_all)) > 0.0 else ad_all))
        worst_nv_f = float(nv_all[worst_idx_flat])
        if n_fail_fin > 0 and worst_nv_f <= 1.0:
            worst_nv_f = math.nextafter(1.0, float("inf"))
        worst_abs_f = float(ad_all[worst_idx_flat])
        max_abs_f = float(ad_all[max_abs_idx_flat])
        max_rel_f = float(np_mod.max(rel_fin))
    eff_diff = np_mod.where(bad_nf, np_mod.inf, ad_all)
    eff_sorted = np_mod.sort(eff_diff)
    med_f = float(eff_sorted[numel // 2])
    p99_f = float(eff_sorted[_p99_index0(numel)])
    rv_el = rv_a[worst_idx_flat]
    cv_el = cv_a[worst_idx_flat]

    def _np_loses_f64_precision(el: Any) -> bool:
        if is_cx:
            re_e, im_e = el.real, el.imag
            re_f, im_f = float(re_e), float(im_e)
            return bool(
                (bool(np_mod.isfinite(re_e)) and (not math.isfinite(re_f) or type(re_e)(re_f) != re_e))
                or (bool(np_mod.isfinite(im_e)) and (not math.isfinite(im_f) or type(im_e)(im_f) != im_e))
            )
        ef = float(el)
        return bool(np_mod.isfinite(el)) and (not math.isfinite(ef) or type(el)(ef) != el)

    use_exact_str = _np_loses_f64_precision(rv_el) or _np_loses_f64_precision(cv_el)
    if is_cx:
        rv_val_out: Any = str(rv_el) if use_exact_str else _safe_scalar_val(complex(float(rv_el.real), float(rv_el.imag)))
        cv_val_out: Any = str(cv_el) if use_exact_str else _safe_scalar_val(complex(float(cv_el.real), float(cv_el.imag)))
        sign_flip = False
    else:
        rv_val_out = str(rv_el) if use_exact_str else _safe_scalar_val(float(rv_el))
        cv_val_out = str(cv_el) if use_exact_str else _safe_scalar_val(float(cv_el))
        sign_flip = bool(
            bool(np_mod.isfinite(rv_el))
            and bool(np_mod.isfinite(cv_el))
            and ((rv_el > 0 and cv_el < 0) or (rv_el < 0 and cv_el > 0))
        )
    w_coord = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(worst_idx_flat, shape)]
    m_coord = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(max_abs_idx_flat, shape)]
    return {
        "path": path,
        "kind": kind,
        "shape": list(shape),
        "dtype_ref": str(ref_arr.dtype),
        "dtype_cand": str(cand_arr.dtype),
        "numel": numel,
        "passed": n_fail_tot == 0,
        "max_abs_diff": max_abs_f,
        "worst_abs_diff": worst_abs_f,
        "max_rel_diff": max_rel_f,
        "max_norm_violation": worst_nv_f,
        "median_abs_diff": med_f,
        "p99_abs_diff": p99_f,
        "worst_index": w_coord,
        "max_abs_index": m_coord,
        "ref_value": rv_val_out,
        "cand_value": cv_val_out,
        "nan_count": nan_c,
        "inf_count": inf_c,
        "ref_nan_count": ref_nan_c,
        "ref_inf_count": ref_inf_c,
        "nonfinite_mismatch_count": nf_mm,
        "ref_finite_cand_nonfinite_count": ref_fin_cand_nf,
        "n_fail_finite": n_fail_fin,
        "underflow_flush_count": uf_c,
        "fraction_failing": _fmt_fraction_failing(n_fail_tot, numel),
        "sign_flipped": sign_flip,
    }


def _is_genuine_trusted_class(cls_t: type) -> bool:
    """Verify `cls_t` is genuinely bound inside its claimed stdlib/torch/numpy module (defeats `__module__ = 'torch'` spoofing)."""
    try:
        mod_name = type.__getattribute__(cls_t, "__module__")
        qual_name = type.__getattribute__(cls_t, "__qualname__")
    except Exception:
        return False
    if not isinstance(mod_name, str) or not isinstance(qual_name, str) or "<locals>" in qual_name:
        return False
    mod_top = mod_name.split(".", 1)[0]
    if mod_top not in (
        "builtins",
        "torch",
        "numpy",
        "datetime",
        "uuid",
        "decimal",
        "fractions",
        "pathlib",
        "enum",
        "re",
        "ipaddress",
        "collections",
        "zoneinfo",
    ):
        return False
    mod_obj = sys.modules.get(mod_name)
    if not isinstance(mod_obj, types.ModuleType):
        return False
    cur: Any = mod_obj
    for part in qual_name.split("."):
        try:
            cur_d = object.__getattribute__(cur, "__dict__")
            if not isinstance(cur_d, (dict, types.MappingProxyType)) or part not in cur_d:
                return False
            cur = cur_d[part]
        except Exception:
            return False
    return cur is cls_t


def _is_custom_attr_obj(obj: Any) -> bool:
    """True for custom user instances (even with custom `__eq__` or spoofed `__module__`) carrying `__dict__` or slotted attributes."""
    t_o = type(obj)
    np_m = sys.modules.get("numpy")
    if (
        _type_is_any(obj, (int, float, complex, bool, str, bytes, type(None), tuple, list, dict, set, frozenset, collections.deque, Fraction, Decimal))
        or isinstance(
            obj,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                types.ModuleType,
                type,
                enum.Enum,
            ),
        )
        or torch.is_tensor(obj)
        or (np_m is not None and isinstance(obj, (np_m.ndarray, np_m.generic)))
        or dataclasses.is_dataclass(obj)
    ):
        return False
    if _is_genuine_trusted_class(t_o):
        return False
    try:
        od = object.__getattribute__(obj, "__dict__")
        if isinstance(od, dict):
            return True
    except AttributeError:
        pass
    for cls_mro in _safe_mro(obj):
        mro_d = _safe_cls_dict(cls_mro)
        if "__slots__" in mro_d:
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, (str, tuple, list)):
                return True
    return False


def _is_plain_record_obj(obj: Any) -> bool:
    t_o = type(obj)
    np_m = sys.modules.get("numpy")
    if (
        _type_is_any(obj, (int, float, complex, bool, str, bytes, type(None), tuple, list, dict, set, frozenset))
        or isinstance(
            obj,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                types.ModuleType,
                type,
            ),
        )
        or torch.is_tensor(obj)
        or (np_m is not None and isinstance(obj, (np_m.ndarray, np_m.generic)))
        or dataclasses.is_dataclass(obj)
    ):
        return False
    if _static_cls_attr(t_o, "__eq__", None) is not object.__eq__:
        return False
    try:
        od = object.__getattribute__(obj, "__dict__")
        if isinstance(od, dict):
            return True
    except AttributeError:
        pass
    for cls_mro in _safe_mro(obj):
        mro_d = _safe_cls_dict(cls_mro)
        slots = mro_d.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for sname in slots:
            if sname not in ("__dict__", "__weakref__") and isinstance(mro_d.get(sname), types.MemberDescriptorType):
                return True
    return False


def _np_float_to_exact_fraction(v_f: Any, np_mod: Any) -> Fraction:
    """Convert a finite NumPy floating scalar to an exact `Fraction` without truncating extended-precision dtypes (`longdouble` / 80-bit / 128-bit) through IEEE float64 or finite-precision Decimal rounding."""
    dt_f = getattr(v_f, "dtype", None)
    try:
        fi = np_mod.finfo(dt_f)
        if int(fi.nmant) <= 52 and int(fi.maxexp) <= 1024:
            return Fraction(float(v_f))
        neg = bool(np_mod.signbit(v_f))
        av = -v_f if neg else v_f
        m, e = np_mod.frexp(av)
        if m == 0:
            return Fraction(0)
        rem = m
        max_bits = max(int(fi.nmant) + 1, 256)
        sig = 0
        extracted = 0
        while extracted < max_bits and rem != 0:
            step = min(32, max_bits - extracted)
            scaled = np_mod.ldexp(rem, step)
            chunk_f = np_mod.floor(scaled)
            chunk_i = int(float(chunk_f))
            sig = (sig << step) | chunk_i
            rem = scaled - chunk_f
            extracted += step
        exp2 = int(e) - extracted
        if sig != 0:
            tz = (sig & -sig).bit_length() - 1
            if tz > 0:
                sig >>= tz
                exp2 += tz
        if neg:
            sig = -sig
        if exp2 >= 0:
            return Fraction(sig << exp2, 1)
        return Fraction(sig, 1 << (-exp2))
    except Exception:
        return Fraction(str(v_f))


def _exact_fraction_tol_check_real(
    r_f: Fraction,
    c_f: Fraction,
    atol_f: Fraction,
    rtol_f: Fraction,
) -> tuple[bool, float, float, float]:
    """Exact real tolerance decision `|c - r| > atol + rtol * |r|` with overflow-safe float metrics."""
    ad_q = abs(c_f - r_f)
    rm_q = abs(r_f)
    tol_q = atol_f + rtol_f * rm_q
    failed = bool(ad_q > tol_q)
    ad_flt = _safe_float_inf(ad_q)
    if ad_q == 0:
        return False, 0.0, 0.0, 0.0
    rel_flt = float("inf") if rm_q <= 0 else _safe_float_inf(ad_q / rm_q)
    if tol_q <= 0:
        nv_flt = float("inf")
    else:
        nv_flt = _safe_float_inf(ad_q / tol_q)
        if failed and nv_flt <= 1.0:
            nv_flt = math.nextafter(1.0, float("inf"))
        elif (not failed) and nv_flt > 1.0:
            nv_flt = 1.0
    return failed, ad_flt, rel_flt, nv_flt


def _exact_fraction_tol_check_complex(
    r_re: Fraction,
    r_im: Fraction,
    c_re: Fraction,
    c_im: Fraction,
    atol_f: Fraction,
    rtol_f: Fraction,
) -> tuple[bool, float, float, float]:
    """Exact complex tolerance decision `sqrt(dr^2+di^2) > atol + rtol * sqrt(re^2+im^2)` via exact two-squaring polynomial identity."""
    dr = c_re - r_re
    di = c_im - r_im
    a_sq = dr * dr + di * di
    r_sq = r_re * r_re + r_im * r_im
    if a_sq == 0:
        return False, 0.0, 0.0, 0.0
    lhs = a_sq - (atol_f * atol_f) - (rtol_f * rtol_f * r_sq)
    failed = bool(lhs > 0 and (lhs * lhs > 4 * (atol_f * atol_f) * (rtol_f * rtol_f) * r_sq))
    ad_flt = _safe_sqrt_pos_fraction(a_sq)
    rel_flt = float("inf") if r_sq <= 0 else _safe_sqrt_pos_fraction(a_sq / r_sq)
    if atol_f <= 0 and (rtol_f <= 0 or r_sq <= 0):
        nv_flt = float("inf")
    elif atol_f == 0:
        nv_flt = _safe_sqrt_pos_fraction((a_sq / r_sq) / (rtol_f * rtol_f))
    elif rtol_f == 0 or r_sq <= 0:
        nv_flt = _safe_sqrt_pos_fraction(a_sq / (atol_f * atol_f))
    else:
        exps = [
            (a_sq.numerator.bit_length() - a_sq.denominator.bit_length()) // 2,
            (r_sq.numerator.bit_length() - r_sq.denominator.bit_length()) // 2,
            atol_f.numerator.bit_length() - atol_f.denominator.bit_length(),
        ]
        exp_s = max(exps)
        pow2 = Fraction(1, 1 << exp_s) if exp_s >= 0 else Fraction(1 << (-exp_s), 1)
        ad_s = _safe_sqrt_pos_fraction(a_sq * pow2 * pow2)
        rm_s = _safe_sqrt_pos_fraction(r_sq * pow2 * pow2)
        tol_s = _safe_float_inf(atol_f * pow2) + (_safe_float_inf(rtol_f) * rm_s)
        if tol_s <= 0.0:
            nv_flt = float("inf")
        elif math.isinf(tol_s):
            nv_flt = 0.0
        else:
            nv_flt = ad_s / tol_s
            if not math.isfinite(nv_flt):
                nv_flt = float("inf")
    if failed and nv_flt <= 1.0:
        nv_flt = math.nextafter(1.0, float("inf"))
    elif (not failed) and nv_flt > 1.0:
        nv_flt = 1.0
    return failed, ad_flt, rel_flt, nv_flt


def _structured_direct_padding_indices(dt: Any) -> tuple[int, ...]:
    """Return sorted byte offsets in `[0, dt.itemsize)` not covered by any direct named field of a non-object structured NumPy dtype."""
    if dt is None or (not getattr(dt, "names", None)) or bool(getattr(dt, "hasobject", False)):
        return ()
    isz = int(getattr(dt, "itemsize", 0) or 0)
    if isz <= 0:
        return ()
    fields_m = getattr(dt, "fields", None)
    if fields_m is None:
        return ()
    covered = bytearray(isz)
    for fn_m in dt.names:
        f_info = fields_m[fn_m]
        f_dt, f_off = f_info[0], int(f_info[1])
        end = min(isz, f_off + int(f_dt.itemsize))
        for p in range(max(0, f_off), end):
            covered[p] = 1
    return tuple(i for i, c in enumerate(covered) if c == 0)


def _structured_padding_equal(a: Any, b: Any, pad_idxs: tuple[int, ...], np_mod: Any) -> bool:
    """Compare raw padding bytes of two same-dtype non-object structured NumPy arrays or `np.void` scalars without losing padding through fieldwise copy."""
    if not pad_idxs:
        return True
    if isinstance(a, np_mod.ndarray):
        if int(a.size) == 0:
            return True
        isz = int(a.dtype.itemsize)
        v_dt = np_mod.dtype(f"V{isz}")
        ra = np_mod.ascontiguousarray(np_mod.ndarray.view(a, np_mod.ndarray).view(v_dt)).view(np_mod.uint8).reshape(-1, isz)[:, pad_idxs]
        rb = np_mod.ascontiguousarray(np_mod.ndarray.view(b, np_mod.ndarray).view(v_dt)).view(np_mod.uint8).reshape(-1, isz)[:, pad_idxs]
        return bool(np_mod.array_equal(ra, rb))
    ba = bytes(a)
    bb = bytes(b)
    if len(ba) != len(bb):
        return False
    return all(ba[i] == bb[i] for i in pad_idxs)


def _trees_bit_exact_equal(
    a: Any,
    b: Any,
    _seen: set[tuple[int, int]] | None = None,
    *,
    ignore_float_dtype: bool = False,
    allow_matching_nan: bool = False,
) -> bool:
    """Bit-exact recursive equality across tensors, NumPy arrays, scalars, and Python containers."""
    if isinstance(a, _OpaqueDetachedSnapshot) or isinstance(b, _OpaqueDetachedSnapshot):
        return False
    seen = _seen if _seen is not None else set()
    np_m = sys.modules.get("numpy")
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape or a.layout != b.layout:
            return False
        if a.layout != torch.strided:
            a = a.to_dense()
            b = b.to_dense()
        if getattr(a, "is_quantized", False) or getattr(b, "is_quantized", False):
            if a.dtype != b.dtype or bool(getattr(a, "is_quantized", False)) != bool(getattr(b, "is_quantized", False)):
                return False
            qa_s = a.qscheme()
            qb_s = b.qscheme()
            if qa_s != qb_s:
                return False
            if qa_s in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                sa_f = float(a.q_scale())
                sb_f = float(b.q_scale())
                if (
                    math.isnan(sa_f)
                    or math.isnan(sb_f)
                    or sa_f != sb_f
                    or math.copysign(1.0, sa_f) != math.copysign(1.0, sb_f)
                    or int(a.q_zero_point()) != int(b.q_zero_point())
                ):
                    return False
            elif qa_s in (
                torch.per_channel_affine,
                torch.per_channel_symmetric,
                torch.per_channel_affine_float_qparams,
            ):
                if int(a.q_per_channel_axis()) != int(b.q_per_channel_axis()):
                    return False
                sa_t = a.q_per_channel_scales()
                sb_t = b.q_per_channel_scales()
                zpa_t = a.q_per_channel_zero_points()
                zpb_t = b.q_per_channel_zero_points()
                if not (
                    sa_t.shape == sb_t.shape
                    and sa_t.dtype == sb_t.dtype
                    and torch.equal(sa_t, sb_t)
                    and torch.equal(torch.signbit(sa_t), torch.signbit(sb_t))
                    and zpa_t.shape == zpb_t.shape
                    and zpa_t.dtype == zpb_t.dtype
                    and torch.equal(zpa_t, zpb_t)
                    and (not zpa_t.is_floating_point() or torch.equal(torch.signbit(zpa_t), torch.signbit(zpb_t)))
                ):
                    return False
            else:
                return False
            da = a.dequantize()
            db = b.dequantize()
            return bool(
                torch.equal(a.int_repr(), b.int_repr())
                and torch.equal(da, db)
                and torch.equal(torch.signbit(da), torch.signbit(db))
            )
        if a.is_floating_point() and b.is_floating_point():
            if (not ignore_float_dtype) and a.dtype != b.dtype:
                return False
            a_cmp = a.to(torch.float64) if (a.dtype != b.dtype or a.element_size() == 1) else a
            b_cmp = b.to(torch.float64) if (a.dtype != b.dtype or b.element_size() == 1) else b
            if allow_matching_nan:
                a_nan = torch.isnan(a_cmp)
                b_nan = torch.isnan(b_cmp)
                if not torch.equal(a_nan, b_nan):
                    return False
                fin_m = ~a_nan
                return bool(
                    torch.equal(a_cmp[fin_m], b_cmp[fin_m])
                    and torch.equal(torch.signbit(a_cmp[fin_m]), torch.signbit(b_cmp[fin_m]))
                )
            return bool(torch.equal(a_cmp, b_cmp) and torch.equal(torch.signbit(a_cmp), torch.signbit(b_cmp)))
        if a.is_complex() and b.is_complex():
            if (not ignore_float_dtype) and a.dtype != b.dtype:
                return False
            a_cmp = a.to(torch.complex128) if a.dtype != b.dtype else a
            b_cmp = b.to(torch.complex128) if a.dtype != b.dtype else b
            if allow_matching_nan:
                for ap, bp in ((a_cmp.real, b_cmp.real), (a_cmp.imag, b_cmp.imag)):
                    an = torch.isnan(ap)
                    bn = torch.isnan(bp)
                    if not torch.equal(an, bn):
                        return False
                    fm = ~an
                    if not (torch.equal(ap[fm], bp[fm]) and torch.equal(torch.signbit(ap[fm]), torch.signbit(bp[fm]))):
                        return False
                return True
            return bool(
                torch.equal(a_cmp.real, b_cmp.real)
                and torch.equal(torch.signbit(a_cmp.real), torch.signbit(b_cmp.real))
                and torch.equal(a_cmp.imag, b_cmp.imag)
                and torch.equal(torch.signbit(a_cmp.imag), torch.signbit(b_cmp.imag))
            )
        if a.dtype != b.dtype:
            return False
        return bool(torch.equal(a, b))
    if type(a) is not type(b):
        return False
    if a is b and not (
        isinstance(a, (float, complex))
        or (np_m is not None and isinstance(a, (np_m.ndarray, np_m.generic)))
    ):
        return True
    if type(a) is float:
        if math.isnan(a) and math.isnan(b):
            return bool(allow_matching_nan)
        return bool((allow_matching_nan or math.isfinite(a)) and a == b and math.copysign(1.0, a) == math.copysign(1.0, b))
    if type(a) is complex:
        for ap_f, bp_f in ((a.real, b.real), (a.imag, b.imag)):
            if math.isnan(ap_f) and math.isnan(bp_f):
                if not allow_matching_nan:
                    return False
                continue
            if not ((allow_matching_nan or math.isfinite(ap_f)) and ap_f == bp_f and math.copysign(1.0, ap_f) == math.copysign(1.0, bp_f)):
                return False
        return True
    if _type_is_any(a, (bool, int, str, bytes, type(None))):
        return bool(a == b)
    if isinstance(a, bytearray):
        return bool(bytearray.__eq__(a, b) and (type(a) is bytearray or _extra_bit_eq(a, b)))
    if np_m is not None and isinstance(a, np_m.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.hasobject:
            pk = (id(a), id(b))
            if pk in seen:
                return True
            seen.add(pk)
            return all(
                _trees_bit_exact_equal(
                    x, y, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                for x, y in zip(a.flat, b.flat)
            )
        if a.dtype.names:
            pad_nd = _structured_direct_padding_indices(a.dtype)
            if pad_nd and not _structured_padding_equal(a, b, pad_nd, np_m):
                return False
            return all(
                _trees_bit_exact_equal(
                    a[fn], b[fn], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                for fn in a.dtype.names
            )
        if np_m.issubdtype(a.dtype, np_m.floating):
            if allow_matching_nan:
                an = np_m.isnan(a)
                bn = np_m.isnan(b)
                if not bool(np_m.array_equal(an, bn)):
                    return False
                fm = ~an
                return bool(np_m.array_equal(a[fm], b[fm]) and np_m.array_equal(np_m.signbit(a[fm]), np_m.signbit(b[fm])))
            return bool(
                np_m.all(np_m.isfinite(a))
                and np_m.array_equal(a, b)
                and np_m.array_equal(np_m.signbit(a), np_m.signbit(b))
            )
        if np_m.issubdtype(a.dtype, np_m.complexfloating):
            if allow_matching_nan:
                for ap, bp in ((a.real, b.real), (a.imag, b.imag)):
                    an = np_m.isnan(ap)
                    bn = np_m.isnan(bp)
                    if not bool(np_m.array_equal(an, bn)):
                        return False
                    fm = ~an
                    if not (bool(np_m.array_equal(ap[fm], bp[fm])) and bool(np_m.array_equal(np_m.signbit(ap[fm]), np_m.signbit(bp[fm])))):
                        return False
                return True
            return bool(
                np_m.all(np_m.isfinite(a.real) & np_m.isfinite(a.imag))
                and np_m.array_equal(a.real, b.real)
                and np_m.array_equal(np_m.signbit(a.real), np_m.signbit(b.real))
                and np_m.array_equal(a.imag, b.imag)
                and np_m.array_equal(np_m.signbit(a.imag), np_m.signbit(b.imag))
            )
        return bool(np_m.array_equal(a, b))
    if np_m is not None and isinstance(a, np_m.generic):
        if a.dtype != b.dtype:
            return False
        if isinstance(a, np_m.void):
            if a.dtype.names:
                pk_v = (id(a), id(b))
                if pk_v in seen:
                    return True
                seen.add(pk_v)
                pad_vd = _structured_direct_padding_indices(a.dtype)
                if pad_vd and not _structured_padding_equal(a, b, pad_vd, np_m):
                    return False
                return all(
                    _trees_bit_exact_equal(
                        a[fn], b[fn], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    )
                    for fn in a.dtype.names
                )
            return bytes(a) == bytes(b)
        if np_m.issubdtype(a.dtype, np_m.floating):
            if bool(np_m.isnan(a)) and bool(np_m.isnan(b)):
                return bool(allow_matching_nan)
            return bool((allow_matching_nan or bool(np_m.isfinite(a))) and a == b and bool(np_m.signbit(a)) == bool(np_m.signbit(b)))
        if np_m.issubdtype(a.dtype, np_m.complexfloating):
            for ap, bp in ((a.real, b.real), (a.imag, b.imag)):
                if bool(np_m.isnan(ap)) and bool(np_m.isnan(bp)):
                    if not allow_matching_nan:
                        return False
                    continue
                if not ((allow_matching_nan or bool(np_m.isfinite(ap))) and ap == bp and bool(np_m.signbit(ap)) == bool(np_m.signbit(bp))):
                    return False
            return True
        return bool(a == b)
    pk = (id(a), id(b))
    if pk in seen:
        return True
    seen.add(pk)

    def _extra_bit_eq(x_o: Any, y_o: Any, skip_n: set[str] | None = None) -> bool:
        try:
            xd = object.__getattribute__(x_o, "__dict__")
        except AttributeError:
            xd = None
        try:
            yd = object.__getattribute__(y_o, "__dict__")
        except AttributeError:
            yd = None
        xk = {k for k in (xd or ()) if not (skip_n and k in skip_n)}
        yk = {k for k in (yd or ()) if not (skip_n and k in skip_n)}
        if xk != yk:
            return False
        for k in xk:
            if not _trees_bit_exact_equal(
                xd[k], yd[k], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
            ):
                return False
        for cm in _safe_mro(x_o):
            md = _safe_cls_dict(cm)
            sl = md.get("__slots__", ())
            if isinstance(sl, str):
                sl = (sl,)
            for sn in sl:
                if sn in ("__dict__", "__weakref__") or (skip_n and sn in skip_n):
                    continue
                ds = md.get(sn)
                if not isinstance(ds, types.MemberDescriptorType):
                    continue
                try:
                    xv = ds.__get__(x_o, type(x_o))
                    hx = True
                except AttributeError:
                    xv, hx = None, False
                try:
                    yv = ds.__get__(y_o, type(y_o))
                    hy = True
                except AttributeError:
                    yv, hy = None, False
                if hx != hy or (
                    hx
                    and not _trees_bit_exact_equal(
                        xv, yv, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    )
                ):
                    return False
        return True

    if isinstance(a, (tuple, list, collections.deque)):
        if _static_len(a) != _static_len(b):
            return False
        if isinstance(a, collections.deque) and a.maxlen != b.maxlen:
            return False
        if not all(
            _trees_bit_exact_equal(x, y, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan)
            for x, y in zip(_static_seq_iter(a), _static_seq_iter(b))
        ):
            return False
        return True if _type_is_any(a, (tuple, list, collections.deque)) else _extra_bit_eq(a, b)
    if isinstance(a, dict):
        if _static_len(a) != _static_len(b):
            return False
        if isinstance(a, collections.defaultdict) and a.default_factory is not b.default_factory:
            return False
        a_items_be = _static_dict_items(a)
        b_items_be = _static_dict_items(b)
        if isinstance(a, collections.OrderedDict):
            if not all(
                _trees_bit_exact_equal(ka, kb, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan)
                and _trees_bit_exact_equal(va, vb, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan)
                for (ka, va), (kb, vb) in zip(a_items_be, b_items_be)
            ):
                return False
            return True if type(a) is collections.OrderedDict else _extra_bit_eq(a, b)
        try:
            a_keys_be = [ka for ka, _ in a_items_be]
            b_keys_be = [kb for kb, _ in b_items_be]
            same_ks = set(a_keys_be) == set(b_keys_be)
        except Exception:
            same_ks = False
        if same_ks:
            b_kmap = {kb: (kb, vb) for kb, vb in b_items_be}
            if not all(
                _trees_bit_exact_equal(
                    ka, b_kmap[ka][0], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                and _trees_bit_exact_equal(
                    va, b_kmap[ka][1], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                for ka, va in a_items_be
            ):
                return False
        else:
            used_b = [False] * len(b_items_be)
            for ka, va in a_items_be:
                matched_kv = False
                for bi, (kb, vb) in enumerate(b_items_be):
                    if not used_b[bi] and _trees_bit_exact_equal(
                        ka, kb, set(seen), ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    ) and _trees_bit_exact_equal(
                        va, vb, set(seen), ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    ):
                        used_b[bi] = True
                        matched_kv = True
                        break
                if not matched_kv:
                    return False
        return True if type(a) is dict else _extra_bit_eq(a, b)
    if isinstance(a, (set, frozenset)):
        if _static_len(a) != _static_len(b):
            return False
        a_elems_be = list(_static_seq_iter(a))
        b_elems_be = list(_static_seq_iter(b))
        a_types = {type(e) for e in a_elems_be}
        b_types = {type(e) for e in b_elems_be}
        if _type_is_any(a, (set, frozenset)) and len(a_types) <= 1 and a_types == b_types and a_types.issubset({str, bytes, int, bool, type(None)}):
            if a != b:
                return False
        else:
            used_sb = [False] * len(b_elems_be)
            for ea in a_elems_be:
                matched_e = False
                for sbi, eb in enumerate(b_elems_be):
                    if not used_sb[sbi] and _trees_bit_exact_equal(
                        ea, eb, set(seen), ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    ):
                        used_sb[sbi] = True
                        matched_e = True
                        break
                if not matched_e:
                    return False
        return True if _type_is_any(a, (set, frozenset)) else _extra_bit_eq(a, b)
    if isinstance(a, int) and not isinstance(a, bool):
        return bool(int.__eq__(a, b) and (isinstance(a, enum.Enum) or _extra_bit_eq(a, b)))
    if isinstance(a, float):
        fa_s, fb_s = _raw_float(a), _raw_float(b)
        if math.isnan(fa_s) and math.isnan(fb_s):
            val_ok_f = bool(allow_matching_nan)
        else:
            val_ok_f = bool((allow_matching_nan or math.isfinite(fa_s)) and fa_s == fb_s and math.copysign(1.0, fa_s) == math.copysign(1.0, fb_s))
        return bool(val_ok_f and _extra_bit_eq(a, b))
    if isinstance(a, complex):
        ca_s, cb_s = _raw_complex(a), _raw_complex(b)
        for ap_f, bp_f in ((ca_s.real, cb_s.real), (ca_s.imag, cb_s.imag)):
            if math.isnan(ap_f) and math.isnan(bp_f):
                if not allow_matching_nan:
                    return False
                continue
            if not ((allow_matching_nan or math.isfinite(ap_f)) and ap_f == bp_f and math.copysign(1.0, ap_f) == math.copysign(1.0, bp_f)):
                return False
        return _extra_bit_eq(a, b)
    if isinstance(a, str):
        return bool(str.__eq__(a, b) and (isinstance(a, enum.Enum) or _extra_bit_eq(a, b)))
    if isinstance(a, bytes):
        return bool(bytes.__eq__(a, b) and _extra_bit_eq(a, b))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        fnames: set[str] = set()
        _m = object()
        for f in dataclasses.fields(type(a)):
            fnames.add(f.name)
            va = _safe_dc_field(a, f.name, _m)
            vb = _safe_dc_field(b, f.name, _m)
            if (va is _m) != (vb is _m):
                return False
            if va is not _m and not _trees_bit_exact_equal(
                va, vb, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
            ):
                return False
        return _extra_bit_eq(a, b, fnames)
    if _is_plain_record_obj(a):
        return _extra_bit_eq(a, b)
    if _is_custom_attr_obj(a):
        try:
            eq_c = a == b
            eq_ok = bool(eq_c.numel() == 1 and eq_c.item()) if torch.is_tensor(eq_c) else bool(eq_c)
        except Exception:
            eq_ok = False
        return bool(eq_ok and _extra_bit_eq(a, b))
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        if a.is_nan() or b.is_nan():
            val_dec_ok = bool(
                allow_matching_nan
                and a.is_nan()
                and b.is_nan()
                and a.is_snan() == b.is_snan()
                and a.is_signed() == b.is_signed()
            )
        else:
            val_dec_ok = bool(a == b and a.is_signed() == b.is_signed())
        return bool(val_dec_ok and (type(a) is Decimal or _extra_bit_eq(a, b)))
    try:
        eq_o = a == b
        return bool(eq_o.numel() == 1 and eq_o.item()) if torch.is_tensor(eq_o) else bool(eq_o)
    except Exception:
        return False


def _collect_tree_witnesses(
    ref_out: Any,
    cand_out: Any,
    *,
    path: str = "out",
    rtol: float,
    atol: float,
    _cyc_state: tuple[dict[int, str], dict[int, str], set[tuple[int, int]]] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cyc_state = _cyc_state if _cyc_state is not None else ({}, {}, set())
    active_ref, active_cand, visited_pairs = cyc_state
    if isinstance(ref_out, _OpaqueDetachedSnapshot) or isinstance(cand_out, _OpaqueDetachedSnapshot):
        out.append(
            {
                "path": path,
                "kind": "structural_mismatch",
                "passed": False,
                "max_abs_diff": None,
                "worst_abs_diff": None,
                "max_rel_diff": None,
                "max_norm_violation": float("inf"),
                "worst_index": None,
                "max_abs_index": None,
                "ref_value": (
                    f"<uncopyable:{ref_out.type_name}:{ref_out.copy_error}>"
                    if isinstance(ref_out, _OpaqueDetachedSnapshot)
                    else _safe_scalar_val(ref_out)
                ),
                "cand_value": (
                    f"<uncopyable:{cand_out.type_name}:{cand_out.copy_error}>"
                    if isinstance(cand_out, _OpaqueDetachedSnapshot)
                    else _safe_scalar_val(cand_out)
                ),
                "nan_count": 0,
                "inf_count": 0,
                "nonfinite_mismatch_count": 0,
                "fraction_failing": 1.0,
            }
        )
        return out
    if torch.is_tensor(ref_out) and torch.is_tensor(cand_out):
        out.append(_tensor_leaf_witness(ref_out, cand_out, path=path, rtol=rtol, atol=atol))
        return out
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(ref_out, np_mod.ndarray) and isinstance(cand_out, np_mod.ndarray):
        if tuple(ref_out.shape) != tuple(cand_out.shape):
            out.append(
                {
                    "path": path,
                    "kind": "shape_mismatch",
                    "shape_ref": list(ref_out.shape),
                    "shape_cand": list(cand_out.shape),
                    "passed": False,
                    "max_abs_diff": None,
                    "worst_abs_diff": None,
                    "max_rel_diff": None,
                    "max_norm_violation": float("inf"),
                    "worst_index": None,
                    "max_abs_index": None,
                    "ref_value": str(ref_out.shape),
                    "cand_value": str(cand_out.shape),
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "fraction_failing": 1.0,
                }
            )
            return out
        if ref_out.dtype.kind in ("b", "i", "u", "f", "c") and cand_out.dtype.kind in ("b", "i", "u", "f", "c"):
            try:
                rt_np = torch.from_numpy(np_mod.ascontiguousarray(ref_out))
                ct_np = torch.from_numpy(np_mod.ascontiguousarray(cand_out))
                w_np = _tensor_leaf_witness(rt_np, ct_np, path=path, rtol=rtol, atol=atol)
                if w_np.get("kind") in ("tensor", "bool_tensor", "int_tensor"):
                    w_np["kind"] = "ndarray"
                out.append(w_np)
                return out
            except Exception:
                if (ref_out.dtype.kind == "b") == (cand_out.dtype.kind == "b") and ref_out.dtype.kind != "b":
                    out.append(
                        _numpy_numeric_array_witness(
                            np_mod, ref_out, cand_out, path=path, rtol=rtol, atol=atol, kind="ndarray"
                        )
                    )
                    return out
        if ref_out.dtype.kind == "O" and cand_out.dtype.kind == "O":
            rid_o = id(ref_out)
            cid_o = id(cand_out)
            r_cyc_o = active_ref.get(rid_o)
            c_cyc_o = active_cand.get(cid_o)
            if r_cyc_o is not None or c_cyc_o is not None:
                if (
                    r_cyc_o == c_cyc_o
                    and type(ref_out) is type(cand_out)
                    and ref_out.shape == cand_out.shape
                    and ref_out.dtype == cand_out.dtype
                ):
                    return out
                out.append(
                    {
                        "path": path,
                        "kind": "structural_mismatch",
                        "passed": False,
                        "max_abs_diff": None,
                        "worst_abs_diff": None,
                        "max_rel_diff": None,
                        "max_norm_violation": float("inf"),
                        "worst_index": None,
                        "max_abs_index": None,
                        "ref_value": f"<cycle->{r_cyc_o}>" if r_cyc_o is not None else "<non-cycle>",
                        "cand_value": f"<cycle->{c_cyc_o}>" if c_cyc_o is not None else "<non-cycle>",
                        "nan_count": 0,
                        "inf_count": 0,
                        "nonfinite_mismatch_count": 0,
                        "fraction_failing": 1.0,
                    }
                )
                return out
            if (rid_o, cid_o) in visited_pairs:
                return out
            visited_pairs.add((rid_o, cid_o))
            active_ref[rid_o] = path
            active_cand[cid_o] = path
            try:
                for idx_n in np_mod.ndindex(ref_out.shape):
                    out.extend(
                        _collect_tree_witnesses(
                            ref_out[idx_n],
                            cand_out[idx_n],
                            path=f"{path}[{','.join(str(i) for i in idx_n)}]",
                            rtol=rtol,
                            atol=atol,
                            _cyc_state=cyc_state,
                        )
                    )
            finally:
                active_ref.pop(rid_o, None)
                active_cand.pop(cid_o, None)
            return out
        if ref_out.dtype.names and ref_out.dtype == cand_out.dtype:
            rid_sv = id(ref_out)
            cid_sv = id(cand_out)
            r_cyc_sv = active_ref.get(rid_sv)
            c_cyc_sv = active_cand.get(cid_sv)
            if r_cyc_sv is not None or c_cyc_sv is not None:
                if r_cyc_sv == c_cyc_sv and type(ref_out) is type(cand_out) and ref_out.shape == cand_out.shape and ref_out.dtype == cand_out.dtype:
                    return out
                out.append(
                    {
                        "path": path,
                        "kind": "structural_mismatch",
                        "passed": False,
                        "max_abs_diff": None,
                        "worst_abs_diff": None,
                        "max_rel_diff": None,
                        "max_norm_violation": float("inf"),
                        "worst_index": None,
                        "max_abs_index": None,
                        "ref_value": f"<cycle->{r_cyc_sv}>" if r_cyc_sv is not None else "<non-cycle>",
                        "cand_value": f"<cycle->{c_cyc_sv}>" if c_cyc_sv is not None else "<non-cycle>",
                        "nan_count": 0,
                        "inf_count": 0,
                        "nonfinite_mismatch_count": 0,
                        "fraction_failing": 1.0,
                    }
                )
                return out
            if (rid_sv, cid_sv) in visited_pairs:
                return out
            visited_pairs.add((rid_sv, cid_sv))
            active_ref[rid_sv] = path
            active_cand[cid_sv] = path
            try:
                for fn_s in ref_out.dtype.names:
                    out.extend(
                        _collect_tree_witnesses(
                            ref_out[fn_s],
                            cand_out[fn_s],
                            path=f"{path}.{fn_s}",
                            rtol=rtol,
                            atol=atol,
                            _cyc_state=cyc_state,
                        )
                    )
                pad_s = _structured_direct_padding_indices(ref_out.dtype)
                if pad_s and not _structured_padding_equal(ref_out, cand_out, pad_s, np_mod):
                    out.append(
                        {
                            "path": f"{path}.__padding__",
                            "kind": "structural_mismatch",
                            "passed": False,
                            "max_abs_diff": None,
                            "worst_abs_diff": None,
                            "max_rel_diff": None,
                            "max_norm_violation": float("inf"),
                            "worst_index": None,
                            "max_abs_index": None,
                            "ref_value": f"structured_padding(dtype={ref_out.dtype}, offsets={list(pad_s)})",
                            "cand_value": "padding_bytes_differ",
                            "nan_count": 0,
                            "inf_count": 0,
                            "nonfinite_mismatch_count": 0,
                            "fraction_failing": 1.0,
                        }
                    )
            finally:
                active_ref.pop(rid_sv, None)
                active_cand.pop(cid_sv, None)
            return out
        eq_arr = bool(ref_out.dtype == cand_out.dtype and np_mod.array_equal(ref_out, cand_out))
        if not eq_arr:
            out.append(
                {
                    "path": path,
                    "kind": "structural_mismatch",
                    "passed": False,
                    "max_abs_diff": None,
                    "worst_abs_diff": None,
                    "max_rel_diff": None,
                    "max_norm_violation": float("inf"),
                    "worst_index": None,
                    "max_abs_index": None,
                    "ref_value": f"ndarray(shape={ref_out.shape}, dtype={ref_out.dtype})",
                    "cand_value": f"ndarray(shape={cand_out.shape}, dtype={cand_out.dtype})",
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "fraction_failing": 1.0,
                }
            )
        return out
    if np_mod is not None and isinstance(ref_out, np_mod.generic) and isinstance(cand_out, np_mod.generic):
        if isinstance(ref_out, np_mod.void) and isinstance(cand_out, np_mod.void):
            if ref_out.dtype == cand_out.dtype and ref_out.dtype.names:
                rid_vd = id(ref_out)
                cid_vd = id(cand_out)
                r_cyc_vd = active_ref.get(rid_vd)
                c_cyc_vd = active_cand.get(cid_vd)
                if r_cyc_vd is not None or c_cyc_vd is not None:
                    if r_cyc_vd == c_cyc_vd and ref_out.dtype == cand_out.dtype:
                        return out
                    out.append(
                        {
                            "path": path,
                            "kind": "structural_mismatch",
                            "passed": False,
                            "max_abs_diff": None,
                            "worst_abs_diff": None,
                            "max_rel_diff": None,
                            "max_norm_violation": float("inf"),
                            "worst_index": None,
                            "max_abs_index": None,
                            "ref_value": f"<cycle->{r_cyc_vd}>" if r_cyc_vd is not None else "<non-cycle>",
                            "cand_value": f"<cycle->{c_cyc_vd}>" if c_cyc_vd is not None else "<non-cycle>",
                            "nan_count": 0,
                            "inf_count": 0,
                            "nonfinite_mismatch_count": 0,
                            "fraction_failing": 1.0,
                        }
                    )
                    return out
                if (rid_vd, cid_vd) in visited_pairs:
                    return out
                visited_pairs.add((rid_vd, cid_vd))
                active_ref[rid_vd] = path
                active_cand[cid_vd] = path
                try:
                    for fn_vd in ref_out.dtype.names:
                        out.extend(
                            _collect_tree_witnesses(
                                ref_out[fn_vd],
                                cand_out[fn_vd],
                                path=f"{path}.{fn_vd}",
                                rtol=rtol,
                                atol=atol,
                                _cyc_state=cyc_state,
                            )
                        )
                    pad_vd_w = _structured_direct_padding_indices(ref_out.dtype)
                    if pad_vd_w and not _structured_padding_equal(ref_out, cand_out, pad_vd_w, np_mod):
                        out.append(
                            {
                                "path": f"{path}.__padding__",
                                "kind": "structural_mismatch",
                                "passed": False,
                                "max_abs_diff": None,
                                "worst_abs_diff": None,
                                "max_rel_diff": None,
                                "max_norm_violation": float("inf"),
                                "worst_index": None,
                                "max_abs_index": None,
                                "ref_value": f"structured_padding(dtype={ref_out.dtype}, offsets={list(pad_vd_w)})",
                                "cand_value": "padding_bytes_differ",
                                "nan_count": 0,
                                "inf_count": 0,
                                "nonfinite_mismatch_count": 0,
                                "fraction_failing": 1.0,
                            }
                        )
                finally:
                    active_ref.pop(rid_vd, None)
                    active_cand.pop(cid_vd, None)
                return out
            if ref_out.dtype != cand_out.dtype or bytes(ref_out) != bytes(cand_out):
                out.append(
                    {
                        "path": path,
                        "kind": "structural_mismatch",
                        "passed": False,
                        "max_abs_diff": None,
                        "worst_abs_diff": None,
                        "max_rel_diff": None,
                        "max_norm_violation": float("inf"),
                        "worst_index": None,
                        "max_abs_index": None,
                        "ref_value": f"void(dtype={ref_out.dtype})",
                        "cand_value": f"void(dtype={cand_out.dtype})",
                        "nan_count": 0,
                        "inf_count": 0,
                        "nonfinite_mismatch_count": 0,
                        "fraction_failing": 1.0,
                    }
                )
            return out
        rk_np = ref_out.dtype.kind
        ck_np = cand_out.dtype.kind
        if rk_np == "b" and ck_np == "b":
            rb_v, cb_v = bool(ref_out), bool(cand_out)
            if rb_v != cb_v:
                out.append(
                    {
                        "path": path,
                        "kind": "bool_scalar",
                        "passed": False,
                        "max_abs_diff": 1.0,
                        "worst_abs_diff": 1.0,
                        "max_rel_diff": float("inf") if not rb_v else 1.0,
                        "max_norm_violation": float("inf"),
                        "median_abs_diff": 1.0,
                        "p99_abs_diff": 1.0,
                        "worst_index": [],
                        "max_abs_index": [],
                        "ref_value": rb_v,
                        "cand_value": cb_v,
                        "nan_count": 0,
                        "inf_count": 0,
                        "nonfinite_mismatch_count": 0,
                        "underflow_flush_count": 0,
                        "fraction_failing": 1.0,
                        "sign_flipped": False,
                    }
                )
            return out
        if rk_np in ("i", "u", "f", "c") and ck_np in ("i", "u", "f", "c"):
            try:
                rt_ns = torch.from_numpy(np_mod.ascontiguousarray(np_mod.asarray(ref_out)))
                ct_ns = torch.from_numpy(np_mod.ascontiguousarray(np_mod.asarray(cand_out)))
                w_ns = _tensor_leaf_witness(rt_ns, ct_ns, path=path, rtol=rtol, atol=atol)
                if w_ns.get("kind") in ("tensor", "bool_tensor", "int_tensor"):
                    w_ns["kind"] = "numpy_scalar"
                w_ns["worst_index"] = []
                w_ns["max_abs_index"] = []
                out.append(w_ns)
                return out
            except Exception:
                out.append(
                    _numpy_numeric_array_witness(
                        np_mod,
                        np_mod.asarray(ref_out),
                        np_mod.asarray(cand_out),
                        path=path,
                        rtol=rtol,
                        atol=atol,
                        kind="numpy_scalar",
                    )
                )
                return out
    def _collect_extra_attr_witnesses(
        r_obj: Any,
        c_obj: Any,
        *,
        skip_names: frozenset[str] = frozenset(),
    ) -> None:
        ref_extra: dict[str, Any] = {}
        cand_extra: dict[str, Any] = {}
        try:
            r_dict = object.__getattribute__(r_obj, "__dict__")
            if isinstance(r_dict, dict):
                for ek, ev in r_dict.items():
                    if ek not in skip_names:
                        ref_extra[ek] = ev
        except AttributeError:
            pass
        try:
            c_dict = object.__getattribute__(c_obj, "__dict__")
            if isinstance(c_dict, dict):
                for ek, ev in c_dict.items():
                    if ek not in skip_names:
                        cand_extra[ek] = ev
        except AttributeError:
            pass
        for cls_mro in _safe_mro(r_obj):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in skip_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        ref_extra[sname] = desc.__get__(r_obj, type(r_obj))
                    except AttributeError:
                        pass
                    try:
                        cand_extra[sname] = desc.__get__(c_obj, type(c_obj))
                    except AttributeError:
                        pass
        def _safe_extra_key_sort(k_ex: Any) -> tuple[str, str]:
            try:
                return (_safe_type_name(k_ex), str(k_ex))
            except Exception:
                return (_safe_type_name(k_ex), f"<{id(k_ex)}>")

        for ek in sorted(set(ref_extra.keys()) | set(cand_extra.keys()), key=_safe_extra_key_sort):
            in_r = ek in ref_extra
            in_c = ek in cand_extra
            if in_r != in_c:
                out.append(
                    {
                        "path": f"{path}.{ek}",
                        "kind": "structural_mismatch",
                        "passed": False,
                        "max_abs_diff": None,
                        "worst_abs_diff": None,
                        "max_rel_diff": None,
                        "max_norm_violation": float("inf"),
                        "worst_index": None,
                        "max_abs_index": None,
                        "ref_value": "<unset>" if not in_r else _safe_scalar_val(ref_extra[ek]),
                        "cand_value": "<unset>" if not in_c else _safe_scalar_val(cand_extra[ek]),
                        "nan_count": 0,
                        "inf_count": 0,
                        "nonfinite_mismatch_count": 0,
                        "fraction_failing": 1.0,
                    }
                )
            else:
                out.extend(_collect_tree_witnesses(ref_extra[ek], cand_extra[ek], path=f"{path}.{ek}", rtol=rtol, atol=atol, _cyc_state=cyc_state))

    is_plain_rec_pair = type(ref_out) is type(cand_out) and _is_plain_record_obj(ref_out)
    is_custom_attr_pair = (not is_plain_rec_pair) and type(ref_out) is type(cand_out) and _is_custom_attr_obj(ref_out)
    is_num_sub_pair = (
        type(ref_out) is type(cand_out)
        and isinstance(ref_out, (int, float, complex))
        and not isinstance(ref_out, (bool, enum.Enum))
        and not _type_is_any(ref_out, (int, float, complex))
    )
    is_compound = (
        isinstance(ref_out, (tuple, list, collections.deque, dict, set, frozenset))
        or (dataclasses.is_dataclass(ref_out) and not isinstance(ref_out, type))
        or (np_mod is not None and isinstance(ref_out, np_mod.ndarray) and ref_out.dtype.hasobject)
        or isinstance(cand_out, (tuple, list, collections.deque, dict, set, frozenset))
        or (dataclasses.is_dataclass(cand_out) and not isinstance(cand_out, type))
        or (np_mod is not None and isinstance(cand_out, np_mod.ndarray) and cand_out.dtype.hasobject)
        or is_plain_rec_pair
        or is_custom_attr_pair
        or is_num_sub_pair
    )
    if is_compound:
        rid_c = id(ref_out)
        cid_c = id(cand_out)
        r_cyc = active_ref.get(rid_c)
        c_cyc = active_cand.get(cid_c)
        if r_cyc is not None or c_cyc is not None:
            if r_cyc == c_cyc and type(ref_out) is type(cand_out):
                return out
            out.append(
                {
                    "path": path,
                    "kind": "structural_mismatch",
                    "passed": False,
                    "max_abs_diff": None,
                    "worst_abs_diff": None,
                    "max_rel_diff": None,
                    "max_norm_violation": float("inf"),
                    "worst_index": None,
                    "max_abs_index": None,
                    "ref_value": f"<cycle->{r_cyc}>" if r_cyc is not None else "<non-cycle>",
                    "cand_value": f"<cycle->{c_cyc}>" if c_cyc is not None else "<non-cycle>",
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "fraction_failing": 1.0,
                }
            )
            return out
        if (rid_c, cid_c) in visited_pairs:
            return out
        visited_pairs.add((rid_c, cid_c))
    if (
        type(ref_out) is type(cand_out)
        and isinstance(ref_out, tuple)
        and isinstance(getattr(ref_out, "_fields", None), tuple)
        and _static_len(ref_out) == _static_len(cand_out)
        and len(ref_out._fields) == _static_len(ref_out)
    ):
        active_ref[id(ref_out)] = path
        active_cand[id(cand_out)] = path
        try:
            for fname, ra, ca in zip(ref_out._fields, _static_seq_iter(ref_out), _static_seq_iter(cand_out)):
                out.extend(_collect_tree_witnesses(ra, ca, path=f"{path}.{fname}", rtol=rtol, atol=atol, _cyc_state=cyc_state))
            _collect_extra_attr_witnesses(ref_out, cand_out, skip_names=frozenset(ref_out._fields))
        finally:
            active_ref.pop(id(ref_out), None)
            active_cand.pop(id(cand_out), None)
        return out
    if (
        type(ref_out) is type(cand_out)
        and isinstance(ref_out, (tuple, list, collections.deque))
        and _static_len(ref_out) == _static_len(cand_out)
        and (not isinstance(ref_out, collections.deque) or ref_out.maxlen == cand_out.maxlen)
    ):
        active_ref[id(ref_out)] = path
        active_cand[id(cand_out)] = path
        try:
            for i, (ra, ca) in enumerate(zip(_static_seq_iter(ref_out), _static_seq_iter(cand_out))):
                out.extend(_collect_tree_witnesses(ra, ca, path=f"{path}[{i}]", rtol=rtol, atol=atol, _cyc_state=cyc_state))
            if not _type_is_any(ref_out, (tuple, list, collections.deque)):
                _collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            active_ref.pop(id(ref_out), None)
            active_cand.pop(id(cand_out), None)
        return out
    if (
        type(ref_out) is type(cand_out)
        and isinstance(ref_out, dict)
        and _static_len(ref_out) == _static_len(cand_out)
        and (
            not isinstance(ref_out, collections.defaultdict)
            or ref_out.default_factory is cand_out.default_factory
        )
    ):
        r_dict_items = _static_dict_items(ref_out)
        c_dict_items = _static_dict_items(cand_out)
        r_dict_keys = [rk for rk, _ in r_dict_items]
        c_dict_keys = [ck for ck, _ in c_dict_items]
        _same_dict_keys = False
        _c_kmap: dict[Any, tuple[Any, Any]] = {}
        try:
            _same_dict_keys = set(r_dict_keys) == set(c_dict_keys)
            if _same_dict_keys:
                _c_kmap = {ck: (ck, cv) for ck, cv in c_dict_items}
                _same_dict_keys = all(type(rk) is type(_c_kmap[rk][0]) for rk in r_dict_keys)
        except Exception:
            _same_dict_keys = False
        _ord_ok = (not isinstance(ref_out, collections.OrderedDict)) or (
            _same_dict_keys and r_dict_keys == c_dict_keys
        )
        if _same_dict_keys and _ord_ok:
            active_ref[id(ref_out)] = path
            active_cand[id(cand_out)] = path
            try:
                def _safe_key_sort(x: Any) -> str:
                    try:
                        return str(x)
                    except Exception:
                        return f"<{_safe_type_name(x)}:{id(x)}>"

                for k, rv_d in sorted(r_dict_items, key=lambda kv_s: _safe_key_sort(kv_s[0])):
                    ck_m, cv_d = _c_kmap[k]
                    if not _type_is_any(k, (str, bytes, int, bool, type(None))):
                        out.extend(
                            _collect_tree_witnesses(
                                k, ck_m, path=f"{path}.key[{_safe_key_sort(k)}]", rtol=0.0, atol=0.0, _cyc_state=cyc_state
                            )
                        )
                    out.extend(
                        _collect_tree_witnesses(
                            rv_d, cv_d, path=f"{path}[{_safe_key_sort(k)!r}]", rtol=rtol, atol=atol, _cyc_state=cyc_state
                        )
                    )
                if type(ref_out) is not dict:
                    _collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                active_ref.pop(id(ref_out), None)
                active_cand.pop(id(cand_out), None)
            return out
        # Handle dicts with non-reflexive / identity-hashed keys (tensor-bearing keys or NaN scalar/tuple keys
        # such as `float("nan")`, `complex(nan, 0)`, `Decimal("NaN")`, `np.nan`).
        def _key_needs_structural_match(k_obj: Any, _seen_k: set[int] | None = None) -> bool:
            if _contains_tensor(k_obj):
                return True
            if isinstance(k_obj, float):
                return math.isnan(k_obj)
            if isinstance(k_obj, complex):
                return math.isnan(k_obj.real) or math.isnan(k_obj.imag)
            if isinstance(k_obj, Decimal):
                return bool(k_obj.is_nan())
            if np_mod is not None and isinstance(k_obj, np_mod.generic):
                if isinstance(k_obj, np_mod.void) and k_obj.dtype.names:
                    return any(_key_needs_structural_match(k_obj[fn_k], _seen_k) for fn_k in k_obj.dtype.names)
                if np_mod.issubdtype(k_obj.dtype, np_mod.floating):
                    return bool(np_mod.isnan(k_obj))
                if np_mod.issubdtype(k_obj.dtype, np_mod.complexfloating):
                    return bool(np_mod.isnan(k_obj.real) or np_mod.isnan(k_obj.imag))
                return False
            if isinstance(k_obj, (tuple, frozenset)):
                sk = _seen_k if _seen_k is not None else set()
                kid = id(k_obj)
                if kid in sk:
                    return False
                sk = sk | {kid}
                return any(_key_needs_structural_match(e_k, sk) for e_k in k_obj)
            try:
                return bool(k_obj != k_obj)
            except Exception:
                return True

        if any(_key_needs_structural_match(k) for k in r_dict_keys) and any(_key_needs_structural_match(k) for k in c_dict_keys):
            active_ref[id(ref_out)] = path
            active_cand[id(cand_out)] = path
            try:
                matched_kv_pairs: list[tuple[str, Any, Any]] | None = None
                matched_key_pairs: list[tuple[str, Any, Any]] = []
                if isinstance(ref_out, collections.OrderedDict):
                    cand_od_ok = True
                    od_pairs: list[tuple[str, Any, Any]] = []
                    od_key_pairs: list[tuple[str, Any, Any]] = []
                    for idx_od, ((rk, rv), (ck, cv)) in enumerate(zip(r_dict_items, c_dict_items)):
                        probe_cyc = (dict(active_ref), dict(active_cand), set(visited_pairs))
                        kws = _collect_tree_witnesses(
                            rk, ck, path=f"{path}.key[{idx_od}]", rtol=0.0, atol=0.0, _cyc_state=probe_cyc
                        )
                        if not _aggregate_witnesses(kws)["passed"]:
                            cand_od_ok = False
                            break
                        if not _type_is_any(rk, (str, bytes, int, bool, type(None))):
                            od_key_pairs.append((f"{path}.key[{idx_od}]", rk, ck))
                        od_pairs.append((f"{path}[{idx_od}]", rv, cv))
                    if cand_od_ok:
                        matched_kv_pairs = od_pairs
                        matched_key_pairs = od_key_pairs
                else:
                    exact_pairs: list[tuple[str, Any, Any]] = []
                    exact_key_pairs: list[tuple[str, Any, Any]] = []
                    rem_r_kv: list[tuple[Any, Any]] = []
                    used_exact_ck: set[Any] = set()
                    _c_non_t_kmap = {ck: (ck, cv) for ck, cv in c_dict_items if not _key_needs_structural_match(ck)}
                    for rk, rv in r_dict_items:
                        if (not _key_needs_structural_match(rk)) and rk in _c_non_t_kmap and type(rk) is type(_c_non_t_kmap[rk][0]):
                            ck_e, cv_e = _c_non_t_kmap[rk]
                            key_ok = _type_is_any(rk, (str, bytes, int, bool, type(None))) or bool(
                                _aggregate_witnesses(
                                    _collect_tree_witnesses(
                                        rk,
                                        ck_e,
                                        path=f"{path}.key[{rk!r}]",
                                        rtol=0.0,
                                        atol=0.0,
                                        _cyc_state=(dict(active_ref), dict(active_cand), set(visited_pairs)),
                                    )
                                )["passed"]
                            )
                            if key_ok:
                                if not _type_is_any(rk, (str, bytes, int, bool, type(None))):
                                    exact_key_pairs.append((f"{path}.key[{rk!r}]", rk, ck_e))
                                exact_pairs.append((f"{path}[{rk!r}]", rv, cv_e))
                                used_exact_ck.add(rk)
                                continue
                        rem_r_kv.append((rk, rv))
                    rem_c_kv = [(ck, cv) for ck, cv in c_dict_items if (_key_needs_structural_match(ck) or ck not in used_exact_ck)]
                    if len(rem_r_kv) == len(rem_c_kv):
                        m_tk = len(rem_r_kv)
                        adj_pass: list[list[int]] = [[] for _ in range(m_tk)]
                        adj_all: list[list[int]] = [[] for _ in range(m_tk)]
                        for ri_k, (rk, rv) in enumerate(rem_r_kv):
                            pref_ci: list[tuple[int, int]] = []
                            for ci_k, (ck, cv) in enumerate(rem_c_kv):
                                probe_cyc = (dict(active_ref), dict(active_cand), set(visited_pairs))
                                kws = _collect_tree_witnesses(
                                    rk, ck, path=f"{path}.key[{ri_k}]", rtol=0.0, atol=0.0, _cyc_state=probe_cyc
                                )
                                if _aggregate_witnesses(kws)["passed"]:
                                    v_probe_cyc = (dict(active_ref), dict(active_cand), set(visited_pairs))
                                    vws = _collect_tree_witnesses(
                                        rv, cv, path=f"{path}[tensor_key#{ri_k}]", rtol=rtol, atol=atol, _cyc_state=v_probe_cyc
                                    )
                                    v_ok = bool(_aggregate_witnesses(vws)["passed"])
                                    if v_ok:
                                        adj_pass[ri_k].append(ci_k)
                                    pref_ci.append((0 if v_ok else 1, ci_k))
                            pref_ci.sort()
                            adj_all[ri_k] = [ci_k for _, ci_k in pref_ci]

                        def _run_hk_augment(
                            adj_g: list[list[int]],
                            match_l: list[int],
                            match_r: list[int],
                        ) -> None:
                            dist_tk = [0] * m_tk
                            inf_tk = m_tk + 1
                            while True:
                                q_tk: collections.deque[int] = collections.deque()
                                aug_tk = False
                                for u_tk in range(m_tk):
                                    if match_l[u_tk] == -1:
                                        dist_tk[u_tk] = 0
                                        q_tk.append(u_tk)
                                    else:
                                        dist_tk[u_tk] = inf_tk
                                while q_tk:
                                    u_tk = q_tk.popleft()
                                    for v_tk in adj_g[u_tk]:
                                        u2_tk = match_r[v_tk]
                                        if u2_tk == -1:
                                            aug_tk = True
                                        elif dist_tk[u2_tk] == inf_tk:
                                            dist_tk[u2_tk] = dist_tk[u_tk] + 1
                                            q_tk.append(u2_tk)
                                if not aug_tk:
                                    break
                                it_tk = [0] * m_tk
                                for su_tk in range(m_tk):
                                    if match_l[su_tk] != -1:
                                        continue
                                    pu_tk = [su_tk]
                                    pv_tk: list[int] = []
                                    while pu_tk:
                                        u_tk = pu_tk[-1]
                                        adj_u = adj_g[u_tk]
                                        p_tk = it_tk[u_tk]
                                        adv = False
                                        while p_tk < len(adj_u):
                                            v_tk = adj_u[p_tk]
                                            p_tk += 1
                                            u2_tk = match_r[v_tk]
                                            if u2_tk == -1:
                                                it_tk[u_tk] = p_tk
                                                pv_tk.append(v_tk)
                                                for a_u, a_v in zip(pu_tk, pv_tk):
                                                    match_l[a_u] = a_v
                                                    match_r[a_v] = a_u
                                                pu_tk.clear()
                                                pv_tk.clear()
                                                adv = True
                                                break
                                            if dist_tk[u2_tk] == dist_tk[u_tk] + 1:
                                                it_tk[u_tk] = p_tk
                                                pv_tk.append(v_tk)
                                                pu_tk.append(u2_tk)
                                                adv = True
                                                break
                                        if not adv:
                                            it_tk[u_tk] = p_tk
                                            dist_tk[u_tk] = inf_tk
                                            pu_tk.pop()
                                            if pv_tk:
                                                pv_tk.pop()

                        # Two-phase Hopcroft-Karp: maximize value-passing pairs first, then complete with any key-equal pairs.
                        match_rk = [-1] * m_tk
                        match_ck = [-1] * m_tk
                        _run_hk_augment(adj_pass, match_rk, match_ck)
                        if any(mc == -1 for mc in match_rk):
                            _run_hk_augment(adj_all, match_rk, match_ck)
                        if all(mc != -1 for mc in match_rk):
                            matched_kv_pairs = list(exact_pairs)
                            matched_key_pairs = list(exact_key_pairs)
                            for ri_k in range(m_tk):
                                rk_m, rv = rem_r_kv[ri_k]
                                ck_m, cv = rem_c_kv[match_rk[ri_k]]
                                if not _type_is_any(rk_m, (str, bytes, int, bool, type(None))):
                                    matched_key_pairs.append((f"{path}.key[{ri_k}]", rk_m, ck_m))
                                matched_kv_pairs.append((f"{path}[key#{ri_k}]", rv, cv))
                if matched_kv_pairs is not None:
                    for k_sub_p, rk_m, ck_m in matched_key_pairs:
                        out.extend(_collect_tree_witnesses(rk_m, ck_m, path=k_sub_p, rtol=0.0, atol=0.0, _cyc_state=cyc_state))
                    for sub_p, rv, cv in matched_kv_pairs:
                        out.extend(_collect_tree_witnesses(rv, cv, path=sub_p, rtol=rtol, atol=atol, _cyc_state=cyc_state))
                    if type(ref_out) is not dict:
                        _collect_extra_attr_witnesses(ref_out, cand_out)
                    return out
            finally:
                active_ref.pop(id(ref_out), None)
                active_cand.pop(id(cand_out), None)
    if type(ref_out) is type(cand_out) and isinstance(ref_out, (set, frozenset)) and _static_len(ref_out) == _static_len(cand_out):
        n_set = _static_len(ref_out)
        if n_set == 0:
            if not _type_is_any(ref_out, (set, frozenset)):
                active_ref[id(ref_out)] = path
                active_cand[id(cand_out)] = path
                try:
                    _collect_extra_attr_witnesses(ref_out, cand_out)
                finally:
                    active_ref.pop(id(ref_out), None)
                    active_cand.pop(id(cand_out), None)
            return out
        ref_elems = list(_static_seq_iter(ref_out))
        cand_elems = list(_static_seq_iter(cand_out))

        def _fast_scalar_cannot_pass(a: Any, b: Any) -> bool:
            if isinstance(a, bool) or isinstance(b, bool):
                return False
            if not (isinstance(a, (int, float, complex)) and isinstance(b, (int, float, complex))):
                return False
            try:
                za = _raw_complex(a) if isinstance(a, complex) else complex(_raw_int(a) if isinstance(a, int) else _raw_float(a))
                zb = _raw_complex(b) if isinstance(b, complex) else complex(_raw_int(b) if isinstance(b, int) else _raw_float(b))
                if not (math.isfinite(za.real) and math.isfinite(za.imag) and math.isfinite(zb.real) and math.isfinite(zb.imag)):
                    return False
                ma = abs(za)
                mb = abs(zb)
                if ma > 1e150 or mb > 1e150:
                    return False
                bound = (float(atol) + float(rtol) * ma) * 1.001 + 1e-12
                return bool(abs(zb - za) > bound)
            except Exception:
                return False

        def _is_finite_real_scalar(x: Any) -> bool:
            # IEEE float64 represents integers losslessly only up to 2**53; larger ints must use exact Hopcroft-Karp.
            if type(x) is int:
                return abs(x) <= (1 << 53)
            if type(x) is float:
                return bool(math.isfinite(x) and abs(x) < 1e150)
            return False

        def _match_bipartite_exact(r_list: list[Any], c_list: list[Any]) -> list[dict[str, Any]]:
            m_n = len(r_list)
            if m_n == 0:
                return []
            # Exact O(n log n) EDF interval matching (O(n) memory, zero recursion) for 1D exact-float64 real scalar sets
            if (
                float(rtol) < 1e100
                and float(atol) < 1e150
                and all(_is_finite_real_scalar(x) for x in r_list)
                and all(_is_finite_real_scalar(x) for x in c_list)
            ):
                intervals: list[tuple[float, float, int]] = []
                for ri, rv in enumerate(r_list):
                    rv_f = float(rv)
                    tol_pad = (float(atol) + float(rtol) * abs(rv_f)) * (1.0 + 1e-12) + 1e-14
                    intervals.append((rv_f - tol_pad, rv_f + tol_pad, ri))
                intervals.sort(key=lambda it: (it[0], it[1], it[2]))
                c_sorted = sorted((float(cv), ci) for ci, cv in enumerate(c_list))
                match_r_real = [-1] * m_n
                used_c_real = [False] * m_n
                matched_ws_real: dict[int, list[dict[str, Any]]] = {}
                heap_active: list[tuple[float, int]] = []
                ptr_iv = 0
                for c_val, ci in c_sorted:
                    while ptr_iv < m_n and intervals[ptr_iv][0] <= c_val:
                        heapq.heappush(heap_active, (intervals[ptr_iv][1], intervals[ptr_iv][2]))
                        ptr_iv += 1
                    deferred_repush: list[tuple[float, int]] = []
                    while heap_active:
                        hi_v, ri = heapq.heappop(heap_active)
                        if hi_v < c_val:
                            continue
                        ws_try = _collect_tree_witnesses(
                            r_list[ri],
                            c_list[ci],
                            path=f"{path}{{{ri}}}",
                            rtol=rtol,
                            atol=atol,
                            _cyc_state=(dict(active_ref), dict(active_cand), set(visited_pairs)),
                        )
                        if _aggregate_witnesses(ws_try)["passed"]:
                            match_r_real[ri] = ci
                            used_c_real[ci] = True
                            matched_ws_real[ri] = ws_try
                            break
                        if c_val < float(r_list[ri]):
                            deferred_repush.append((hi_v, ri))
                    for item_dp in deferred_repush:
                        heapq.heappush(heap_active, item_dp)
                rem_r_real = sorted((float(r_list[ri]), ri) for ri in range(m_n) if match_r_real[ri] == -1)
                rem_c_real = sorted((float(c_list[ci]), ci) for ci in range(m_n) if not used_c_real[ci])
                for (_, ri), (_, ci) in zip(rem_r_real, rem_c_real):
                    match_r_real[ri] = ci
                    matched_ws_real[ri] = _collect_tree_witnesses(
                        r_list[ri], c_list[ci], path=f"{path}{{{ri}}}", rtol=rtol, atol=atol, _cyc_state=cyc_state
                    )
                res_real: list[dict[str, Any]] = []
                for ri in range(m_n):
                    res_real.extend(matched_ws_real[ri])
                return res_real

            # General iterative Hopcroft-Karp (ZERO recursion, O(n) witness memory — no O(n^2) witness cache!)
            adj_pass: list[list[int]] = [[] for _ in range(m_n)]
            for ri, re_el in enumerate(r_list):
                pass_cands: list[tuple[float, float, int]] = []
                for ci, ce_el in enumerate(c_list):
                    if _fast_scalar_cannot_pass(re_el, ce_el):
                        continue
                    ws_p = _collect_tree_witnesses(
                        re_el,
                        ce_el,
                        path=f"{path}{{{ri}}}",
                        rtol=rtol,
                        atol=atol,
                        _cyc_state=(dict(active_ref), dict(active_cand), set(visited_pairs)),
                    )
                    agg_p = _aggregate_witnesses(ws_p)
                    if agg_p["passed"]:
                        nv = agg_p["max_norm_violation"]
                        ad = agg_p["max_abs_diff"]
                        nv_f = float("inf") if nv == float("inf") else float(nv or 0.0)
                        ad_f = float("inf") if ad is None or ad == float("inf") else float(ad)
                        pass_cands.append((nv_f, ad_f, ci))
                pass_cands.sort()
                adj_pass[ri] = [ci for _, _, ci in pass_cands]

            match_r = [-1] * m_n
            match_c = [-1] * m_n
            dist = [0] * m_n
            inf_d = m_n + 1
            while True:
                q_bfs: collections.deque[int] = collections.deque()
                found_aug = False
                for u in range(m_n):
                    if match_r[u] == -1:
                        dist[u] = 0
                        q_bfs.append(u)
                    else:
                        dist[u] = inf_d
                while q_bfs:
                    u = q_bfs.popleft()
                    du = dist[u]
                    for v in adj_pass[u]:
                        u2 = match_c[v]
                        if u2 == -1:
                            found_aug = True
                        elif dist[u2] == inf_d:
                            dist[u2] = du + 1
                            q_bfs.append(u2)
                if not found_aug:
                    break
                it_idx = [0] * m_n
                for start_u in range(m_n):
                    if match_r[start_u] != -1:
                        continue
                    path_u: list[int] = [start_u]
                    path_v: list[int] = []
                    while path_u:
                        u = path_u[-1]
                        adj_u = adj_pass[u]
                        ptr = it_idx[u]
                        advanced = False
                        while ptr < len(adj_u):
                            v = adj_u[ptr]
                            ptr += 1
                            u2 = match_c[v]
                            if u2 == -1:
                                it_idx[u] = ptr
                                path_v.append(v)
                                for pu, pv in zip(path_u, path_v):
                                    match_r[pu] = pv
                                    match_c[pv] = pu
                                path_u.clear()
                                path_v.clear()
                                advanced = True
                                break
                            if dist[u2] == dist[u] + 1:
                                it_idx[u] = ptr
                                path_v.append(v)
                                path_u.append(u2)
                                advanced = True
                                break
                        if not advanced:
                            it_idx[u] = ptr
                            dist[u] = inf_d
                            path_u.pop()
                            if path_v:
                                path_v.pop()

            rem_r = [ri for ri in range(m_n) if match_r[ri] == -1]
            rem_c = [ci for ci in range(m_n) if match_c[ci] == -1]
            if rem_r:
                if len(rem_r) <= 128:
                    rem_edges: list[tuple[tuple[int, float, float], int, int]] = []
                    for ri in rem_r:
                        for ci in rem_c:
                            ws_rem = _collect_tree_witnesses(
                                r_list[ri],
                                c_list[ci],
                                path=f"{path}{{{ri}}}",
                                rtol=rtol,
                                atol=atol,
                                _cyc_state=(dict(active_ref), dict(active_cand), set(visited_pairs)),
                            )
                            agg_rem = _aggregate_witnesses(ws_rem)
                            nv = agg_rem["max_norm_violation"]
                            ad = agg_rem["max_abs_diff"]
                            ck = (
                                0 if agg_rem["passed"] else 1,
                                float("inf") if nv == float("inf") else float(nv or 0.0),
                                float("inf") if ad is None or ad == float("inf") else float(ad),
                            )
                            rem_edges.append((ck, ri, ci))
                    rem_edges.sort()
                    rem_r_done: set[int] = set()
                    rem_c_done: set[int] = set()
                    for _ck, ri, ci in rem_edges:
                        if ri not in rem_r_done and ci not in rem_c_done:
                            match_r[ri] = ci
                            rem_r_done.add(ri)
                            rem_c_done.add(ci)
                            if len(rem_r_done) == len(rem_r):
                                break
                else:
                    def _large_set_elem_sort_key(el_s: Any) -> tuple[Any, ...]:
                        if torch.is_tensor(el_s):
                            try:
                                t_s = el_s.detach().cpu()
                                shp = tuple(int(d) for d in t_s.shape)
                                if t_s.numel() == 0:
                                    return (0, shp, str(t_s.dtype), 0, 0, 0.0, 0.0, 0.0)
                                if t_s.is_complex():
                                    re_s = t_s.real.to(torch.float64)
                                    im_s = t_s.imag.to(torch.float64)
                                    fin_s = torch.isfinite(re_s) & torch.isfinite(im_s)
                                    nan_s = int((torch.isnan(re_s) | torch.isnan(im_s)).sum().item())
                                    inf_s = int((torch.isinf(re_s) | torch.isinf(im_s)).sum().item())
                                    if bool(fin_s.any().item()):
                                        rf = re_s[fin_s]
                                        imf = im_s[fin_s]
                                        return (0, shp, str(t_s.dtype), nan_s, inf_s, float(rf.mean().item()), float(imf.mean().item()), float(rf.max().item()))
                                    return (0, shp, str(t_s.dtype), nan_s, inf_s, 0.0, 0.0, 0.0)
                                f_s = t_s.to(torch.float64)
                                fin_s = torch.isfinite(f_s)
                                nan_s = int(torch.isnan(f_s).sum().item())
                                inf_s = int(torch.isinf(f_s).sum().item())
                                if bool(fin_s.any().item()):
                                    fv = f_s[fin_s]
                                    return (0, shp, str(t_s.dtype), nan_s, inf_s, float(fv.mean().item()), float(fv.min().item()), float(fv.max().item()))
                                return (0, shp, str(t_s.dtype), nan_s, inf_s, 0.0, 0.0, 0.0)
                            except Exception:
                                return (0, (), str(type(el_s)), 0, 0, 0.0, 0.0, 0.0)
                        if isinstance(el_s, (int, float)) and not isinstance(el_s, bool):
                            fv_p = float(el_s)
                            return (1, 1 if math.isnan(fv_p) else 0, 0.0 if math.isnan(fv_p) else fv_p)
                        return (2, _safe_type_name(el_s))

                    rem_r_ord = sorted(rem_r, key=lambda idx_r: _large_set_elem_sort_key(r_list[idx_r]))
                    rem_c_ord = sorted(rem_c, key=lambda idx_c: _large_set_elem_sort_key(c_list[idx_c]))
                    for ri, ci in zip(rem_r_ord, rem_c_ord):
                        match_r[ri] = ci

            res_ws: list[dict[str, Any]] = []
            for ri in range(m_n):
                res_ws.extend(
                    _collect_tree_witnesses(
                        r_list[ri], c_list[match_r[ri]], path=f"{path}{{{ri}}}", rtol=rtol, atol=atol, _cyc_state=cyc_state
                    )
                )
            return res_ws

        active_ref[id(ref_out)] = path
        active_cand[id(cand_out)] = path
        try:
            if float(rtol) == 0.0 and float(atol) == 0.0:
                # With exact zero tolerance, equal elements can be peeled safely before bipartite matching
                unmatched_ref: list[Any] = []
                cand_used = [False] * len(cand_elems)
                for re_el in ref_elems:
                    matched_idx = None
                    if not torch.is_tensor(re_el):
                        for ci, ce_el in enumerate(cand_elems):
                            if not cand_used[ci] and not torch.is_tensor(ce_el):
                                try:
                                    if _trees_bit_exact_equal(re_el, ce_el, allow_matching_nan=False):
                                        matched_idx = ci
                                        break
                                except Exception:
                                    pass
                    if matched_idx is not None:
                        cand_used[matched_idx] = True
                        out.extend(
                            _collect_tree_witnesses(
                                re_el,
                                cand_elems[matched_idx],
                                path=f"{path}{{matched}}",
                                rtol=rtol,
                                atol=atol,
                                _cyc_state=cyc_state,
                            )
                        )
                    else:
                        unmatched_ref.append(re_el)
                rem_cand = [ce for ci, ce in enumerate(cand_elems) if not cand_used[ci]]
                out.extend(_match_bipartite_exact(unmatched_ref, rem_cand))
            else:
                out.extend(_match_bipartite_exact(ref_elems, cand_elems))
            if not _type_is_any(ref_out, (set, frozenset)):
                _collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            active_ref.pop(id(ref_out), None)
            active_cand.pop(id(cand_out), None)
        return out
    if (
        type(ref_out) is type(cand_out)
        and dataclasses.is_dataclass(ref_out)
        and not isinstance(ref_out, type)
    ):
        active_ref[id(ref_out)] = path
        active_cand[id(cand_out)] = path
        try:
            _dc_missing = object()
            dc_field_names: set[str] = set()
            for f in dataclasses.fields(type(ref_out)):
                dc_field_names.add(f.name)
                rv_f = _safe_dc_field(ref_out, f.name, _dc_missing)
                cv_f = _safe_dc_field(cand_out, f.name, _dc_missing)
                if rv_f is _dc_missing and cv_f is _dc_missing:
                    continue
                if rv_f is _dc_missing or cv_f is _dc_missing:
                    out.append(
                        {
                            "path": f"{path}.{f.name}",
                            "kind": "structural_mismatch",
                            "passed": False,
                            "max_abs_diff": None,
                            "worst_abs_diff": None,
                            "max_rel_diff": None,
                            "max_norm_violation": float("inf"),
                            "worst_index": None,
                            "max_abs_index": None,
                            "ref_value": "<unset>" if rv_f is _dc_missing else _safe_scalar_val(rv_f),
                            "cand_value": "<unset>" if cv_f is _dc_missing else _safe_scalar_val(cv_f),
                            "nan_count": 0,
                            "inf_count": 0,
                            "nonfinite_mismatch_count": 0,
                            "fraction_failing": 1.0,
                        }
                    )
                    continue
                out.extend(_collect_tree_witnesses(rv_f, cv_f, path=f"{path}.{f.name}", rtol=rtol, atol=atol, _cyc_state=cyc_state))
            # Also compare non-field instance attributes (__dict__ and extra __slots__) copied by _to_cpu_detached_tree
            _collect_extra_attr_witnesses(ref_out, cand_out, skip_names=frozenset(dc_field_names))
        finally:
            active_ref.pop(id(ref_out), None)
            active_cand.pop(id(cand_out), None)
        return out
    if is_plain_rec_pair:
        active_ref[id(ref_out)] = path
        active_cand[id(cand_out)] = path
        try:
            _collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            active_ref.pop(id(ref_out), None)
            active_cand.pop(id(cand_out), None)
        return out
    if type(ref_out) is bool and type(cand_out) is bool:
        rb_v, cb_v = bool(ref_out), bool(cand_out)
        if rb_v == cb_v:
            out.append(
                {
                    "path": path,
                    "kind": "bool_scalar",
                    "passed": True,
                    "max_abs_diff": 0.0,
                    "worst_abs_diff": 0.0,
                    "max_rel_diff": 0.0,
                    "max_norm_violation": 0.0,
                    "median_abs_diff": 0.0,
                    "p99_abs_diff": 0.0,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": rb_v,
                    "cand_value": cb_v,
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0,
                    "sign_flipped": False,
                }
            )
        else:
            out.append(
                {
                    "path": path,
                    "kind": "bool_scalar",
                    "passed": False,
                    "max_abs_diff": 1.0,
                    "worst_abs_diff": 1.0,
                    "max_rel_diff": float("inf") if not rb_v else 1.0,
                    "max_norm_violation": float("inf"),
                    "median_abs_diff": 1.0,
                    "p99_abs_diff": 1.0,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": rb_v,
                    "cand_value": cb_v,
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 1.0,
                    "sign_flipped": False,
                }
            )
        return out
    def _maybe_collect_numeric_subclass_attrs() -> None:
        if is_num_sub_pair:
            active_ref[id(ref_out)] = path
            active_cand[id(cand_out)] = path
            try:
                _collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                active_ref.pop(id(ref_out), None)
                active_cand.pop(id(cand_out), None)

    _num_types_compat = (
        type(ref_out) is type(cand_out)
        or (
            _type_is_any(ref_out, (int, float, complex))
            and _type_is_any(cand_out, (int, float, complex))
        )
    )
    if (
        _num_types_compat
        and isinstance(ref_out, int)
        and isinstance(cand_out, int)
        and not isinstance(ref_out, bool)
        and not isinstance(cand_out, bool)
    ):
        ri_v = _raw_int(ref_out)
        ci_v = _raw_int(cand_out)
        if ri_v == ci_v:
            out.append(
                {
                    "path": path,
                    "kind": "int_scalar",
                    "passed": True,
                    "max_abs_diff": 0.0,
                    "worst_abs_diff": 0.0,
                    "max_rel_diff": 0.0,
                    "max_norm_violation": 0.0,
                    "median_abs_diff": 0.0,
                    "p99_abs_diff": 0.0,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ri_v) if abs(ri_v) > 2**53 else ri_v,
                    "cand_value": _safe_scalar_val(ci_v) if abs(ci_v) > 2**53 else ci_v,
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0,
                    "sign_flipped": False,
                }
            )
            _maybe_collect_numeric_subclass_attrs()
            return out
        ad_int = abs(ci_v - ri_v)
        tol_frac = Fraction(float(atol)) + Fraction(float(rtol)) * Fraction(abs(ri_v))
        passes_s = Fraction(ad_int) <= tol_frac
        ad_f = _safe_float_inf(ad_int)
        if passes_s:
            nv = 0.0 if tol_frac <= 0 else _safe_float_inf(Fraction(ad_int) / tol_frac)
        elif tol_frac <= 0:
            nv = float("inf")
        else:
            nv = max(_safe_float_inf(Fraction(ad_int) / tol_frac), math.nextafter(1.0, float("inf")))
        rel_v = _safe_float_inf(Fraction(ad_int, abs(ri_v))) if ri_v != 0 else float("inf")
        out.append(
            {
                "path": path,
                "kind": "int_scalar",
                "passed": passes_s,
                "max_abs_diff": ad_f,
                "worst_abs_diff": ad_f,
                "max_rel_diff": rel_v,
                "max_norm_violation": nv,
                "median_abs_diff": ad_f,
                "p99_abs_diff": ad_f,
                "worst_index": [],
                "max_abs_index": [],
                "ref_value": _safe_scalar_val(ri_v) if abs(ri_v) > 2**53 else ri_v,
                "cand_value": _safe_scalar_val(ci_v) if abs(ci_v) > 2**53 else ci_v,
                "nan_count": 0,
                "inf_count": 0,
                "nonfinite_mismatch_count": 0,
                "underflow_flush_count": 0,
                "fraction_failing": 1.0 if not passes_s else 0.0,
                "sign_flipped": bool((ri_v > 0 and ci_v < 0) or (ri_v < 0 and ci_v > 0)),
            }
        )
        _maybe_collect_numeric_subclass_attrs()
        return out
    if (
        _num_types_compat
        and isinstance(ref_out, (int, float))
        and isinstance(cand_out, (int, float))
        and not isinstance(ref_out, bool)
        and not isinstance(cand_out, bool)
    ):
        if isinstance(ref_out, int) or isinstance(cand_out, int):
            if isinstance(ref_out, float) and not math.isfinite(_raw_float(ref_out)):
                nf_bad = True
            elif isinstance(cand_out, float) and not math.isfinite(_raw_float(cand_out)):
                nf_bad = True
            else:
                nf_bad = False
            if nf_bad:
                ref_nan = 1 if (isinstance(ref_out, float) and math.isnan(_raw_float(ref_out))) else 0
                ref_inf = 1 if (isinstance(ref_out, float) and math.isinf(_raw_float(ref_out))) else 0
                cand_nan = 1 if (isinstance(cand_out, float) and math.isnan(_raw_float(cand_out))) else 0
                cand_inf = 1 if (isinstance(cand_out, float) and math.isinf(_raw_float(cand_out))) else 0
                out.append(
                    {
                        "path": path,
                        "kind": "scalar",
                        "passed": False,
                        "max_abs_diff": float("inf"),
                        "worst_abs_diff": float("inf"),
                        "max_rel_diff": float("inf"),
                        "max_norm_violation": float("inf"),
                        "median_abs_diff": float("inf"),
                        "p99_abs_diff": float("inf"),
                        "worst_index": [],
                        "max_abs_index": [],
                        "ref_value": _safe_scalar_val(_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out)),
                        "cand_value": _safe_scalar_val(_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out)),
                        "nan_count": cand_nan,
                        "inf_count": cand_inf,
                        "ref_nan_count": ref_nan,
                        "ref_inf_count": ref_inf,
                        "nonfinite_mismatch_count": 1,
                        "underflow_flush_count": 0,
                        "fraction_failing": 1.0,
                        "sign_flipped": False,
                    }
                )
                _maybe_collect_numeric_subclass_attrs()
                return out
            rf = Fraction(_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out))
            cf = Fraction(_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out))
            ad_fr = abs(cf - rf)
            tol_fr = Fraction(float(atol)) + Fraction(float(rtol)) * abs(rf)
            passes_m = ad_fr <= tol_fr
            ad_f = _safe_float_inf(ad_fr)
            if passes_m:
                nv = 0.0 if tol_fr <= 0 else _safe_float_inf(ad_fr / tol_fr)
            elif tol_fr <= 0:
                nv = float("inf")
            else:
                nv = max(_safe_float_inf(ad_fr / tol_fr), math.nextafter(1.0, float("inf")))
            rel_m = _safe_float_inf(ad_fr / abs(rf)) if rf != 0 else (0.0 if ad_fr == 0 else float("inf"))
            out.append(
                {
                    "path": path,
                    "kind": "scalar",
                    "passed": passes_m,
                    "max_abs_diff": ad_f,
                    "worst_abs_diff": ad_f,
                    "max_rel_diff": rel_m,
                    "max_norm_violation": nv,
                    "median_abs_diff": ad_f,
                    "p99_abs_diff": ad_f,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 1.0 if not passes_m else 0.0,
                    "sign_flipped": bool((rf > 0 and cf < 0) or (rf < 0 and cf > 0)),
                }
            )
            _maybe_collect_numeric_subclass_attrs()
            return out
        rt = torch.tensor(_raw_float(ref_out), dtype=torch.float64)
        ct = torch.tensor(_raw_float(cand_out), dtype=torch.float64)
        w_fl = _tensor_leaf_witness(rt, ct, path=path, rtol=rtol, atol=atol)
        w_fl["kind"] = "scalar"
        out.append(w_fl)
        _maybe_collect_numeric_subclass_attrs()
        return out
    if (
        _num_types_compat
        and isinstance(ref_out, (int, float, complex))
        and isinstance(cand_out, (int, float, complex))
        and not isinstance(ref_out, bool)
        and not isinstance(cand_out, bool)
        and (isinstance(ref_out, complex) or isinstance(cand_out, complex))
    ):
        r_big_int = isinstance(ref_out, int) and abs(_raw_int(ref_out)) > 2**52
        c_big_int = isinstance(cand_out, int) and abs(_raw_int(cand_out)) > 2**52
        if r_big_int or c_big_int:
            r_cx_r = _raw_complex(ref_out) if isinstance(ref_out, complex) else None
            c_cx_c = _raw_complex(cand_out) if isinstance(cand_out, complex) else None
            rv_re: int | float = r_cx_r.real if r_cx_r is not None else (_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out))
            rv_im = r_cx_r.imag if r_cx_r is not None else 0.0
            cv_re: int | float = c_cx_c.real if c_cx_c is not None else (_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out))
            cv_im = c_cx_c.imag if c_cx_c is not None else 0.0
            r_fin = (isinstance(rv_re, int) or math.isfinite(rv_re)) and math.isfinite(rv_im)
            c_fin = (isinstance(cv_re, int) or math.isfinite(cv_re)) and math.isfinite(cv_im)
            cand_nan = int((isinstance(cv_re, float) and math.isnan(cv_re)) or math.isnan(cv_im))
            cand_inf = int((isinstance(cv_re, float) and math.isinf(cv_re)) or math.isinf(cv_im))
            ref_nan = int((isinstance(rv_re, float) and math.isnan(rv_re)) or math.isnan(rv_im))
            ref_inf = int((isinstance(rv_re, float) and math.isinf(rv_re)) or math.isinf(rv_im))
            if not (r_fin and c_fin):
                same_re = (rv_re == cv_re) or (isinstance(rv_re, float) and isinstance(cv_re, float) and math.isnan(rv_re) and math.isnan(cv_re))
                same_im = (rv_im == cv_im) or (math.isnan(rv_im) and math.isnan(cv_im))
                ok_nf = bool(same_re and same_im)
                out.append(
                    {
                        "path": path,
                        "kind": "complex_scalar",
                        "passed": ok_nf,
                        "max_abs_diff": 0.0 if ok_nf else float("inf"),
                        "worst_abs_diff": 0.0 if ok_nf else float("inf"),
                        "max_rel_diff": 0.0 if ok_nf else float("inf"),
                        "max_norm_violation": 0.0 if ok_nf else float("inf"),
                        "median_abs_diff": 0.0 if ok_nf else float("inf"),
                        "p99_abs_diff": 0.0 if ok_nf else float("inf"),
                        "worst_index": [],
                        "max_abs_index": [],
                        "ref_value": _safe_scalar_val(ref_out),
                        "cand_value": _safe_scalar_val(cand_out),
                        "nan_count": cand_nan,
                        "inf_count": cand_inf,
                        "ref_nan_count": ref_nan,
                        "ref_inf_count": ref_inf,
                        "nonfinite_mismatch_count": 0 if ok_nf else 1,
                        "underflow_flush_count": 0,
                        "fraction_failing": 0.0 if ok_nf else 1.0,
                        "sign_flipped": False,
                    }
                )
                _maybe_collect_numeric_subclass_attrs()
                return out
            atol_fr = Fraction(float(atol))
            rtol_fr = Fraction(float(rtol))
            dr = Fraction(cv_re) - Fraction(rv_re)
            di = Fraction(cv_im) - Fraction(rv_im)
            ad_sq = dr * dr + di * di
            rv_re_fr = Fraction(rv_re)
            rv_im_fr = Fraction(rv_im)
            r_sq = rv_re_fr * rv_re_fr + rv_im_fr * rv_im_fr
            a2 = atol_fr * atol_fr
            rt2_r = (rtol_fr * rtol_fr) * r_sq
            if atol_fr == 0:
                ok_el = ad_sq <= rt2_r
            elif rtol_fr == 0:
                ok_el = ad_sq <= a2
            else:
                d_expr = ad_sq - a2 - rt2_r
                ok_el = True if d_expr <= 0 else ((d_expr * d_expr) <= (Fraction(4) * a2 * rt2_r))
            def _scaled_sqrt_pair(fr_sq: Fraction) -> tuple[float, int]:
                if fr_sq <= 0:
                    return 0.0, 0
                num_s = fr_sq.numerator
                den_s = fr_sq.denominator
                sn = max(0, num_s.bit_length() - 128)
                sd = max(0, den_s.bit_length() - 128)
                q = (num_s >> sn) / (den_s >> sd)
                m, e = math.frexp(q)
                tot_e = e + sn - sd
                if tot_e & 1:
                    m *= 2.0
                    tot_e -= 1
                sm, se = math.frexp(math.sqrt(m))
                return sm, (tot_e // 2) + se

            def _ldexp_safe_inf(m: float, e: int) -> float:
                if m == 0.0:
                    return 0.0
                if e > 1024:
                    return float("inf")
                if e < -1075:
                    return 0.0
                try:
                    v = math.ldexp(m, e)
                    return v if math.isfinite(v) else float("inf")
                except OverflowError:
                    return float("inf")

            def _add_scaled(p1: tuple[float, int], p2: tuple[float, int]) -> tuple[float, int]:
                m1, e1 = p1
                m2, e2 = p2
                if m1 == 0.0:
                    return p2
                if m2 == 0.0:
                    return p1
                if e1 < e2:
                    m1, e1, m2, e2 = m2, e2, m1, e1
                de = e1 - e2
                if de > 64:
                    return m1, e1
                sm, se = math.frexp(m1 + math.ldexp(m2, -de))
                return sm, e1 + se

            ad_m, ad_e = _scaled_sqrt_pair(ad_sq)
            rm_m, rm_e = _scaled_sqrt_pair(r_sq)
            ad_f = _ldexp_safe_inf(ad_m, ad_e)
            if r_sq == 0:
                rel_f = 0.0 if ad_sq == 0 else float("inf")
            else:
                rel_f = _ldexp_safe_inf(ad_m / rm_m, ad_e - rm_e)
            at_pair = math.frexp(float(atol)) if float(atol) > 0.0 else (0.0, 0)
            if float(rtol) > 0.0 and rm_m > 0.0:
                rt_m, rt_e = math.frexp(float(rtol))
                pm, pe = math.frexp(rt_m * rm_m)
                rt_rm_pair = (pm, rt_e + rm_e + pe)
            else:
                rt_rm_pair = (0.0, 0)
            tol_m, tol_e = _add_scaled(at_pair, rt_rm_pair)
            if ok_el:
                nv_f = 0.0 if tol_m <= 0.0 else _ldexp_safe_inf(ad_m / tol_m, ad_e - tol_e)
            elif tol_m <= 0.0:
                nv_f = float("inf")
            else:
                nv_f = _ldexp_safe_inf(ad_m / tol_m, ad_e - tol_e)
                if nv_f <= 1.0:
                    nv_f = math.nextafter(1.0, float("inf"))
            out.append(
                {
                    "path": path,
                    "kind": "complex_scalar",
                    "passed": ok_el,
                    "max_abs_diff": ad_f,
                    "worst_abs_diff": ad_f,
                    "max_rel_diff": rel_f,
                    "max_norm_violation": nv_f,
                    "median_abs_diff": ad_f,
                    "p99_abs_diff": ad_f,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0 if ok_el else 1.0,
                    "sign_flipped": False,
                }
            )
            _maybe_collect_numeric_subclass_attrs()
            return out
        rt_cx_v = _raw_complex(ref_out) if isinstance(ref_out, complex) else complex(_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out))
        ct_cx_v = _raw_complex(cand_out) if isinstance(cand_out, complex) else complex(_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out))
        rt_cx = torch.tensor(rt_cx_v, dtype=torch.complex128)
        ct_cx = torch.tensor(ct_cx_v, dtype=torch.complex128)
        w_cx = _tensor_leaf_witness(rt_cx, ct_cx, path=path, rtol=rtol, atol=atol)
        w_cx["kind"] = "complex_scalar"
        w_cx["worst_index"] = []
        w_cx["max_abs_index"] = []
        out.append(w_cx)
        _maybe_collect_numeric_subclass_attrs()
        return out
    if type(ref_out) is type(cand_out) and isinstance(ref_out, Decimal):
        r_nan_d = 1 if ref_out.is_nan() else 0
        c_nan_d = 1 if cand_out.is_nan() else 0
        r_inf_d = 1 if ref_out.is_infinite() else 0
        c_inf_d = 1 if cand_out.is_infinite() else 0
        if r_nan_d or c_nan_d or r_inf_d or c_inf_d:
            both_nan_d = bool(
                r_nan_d
                and c_nan_d
                and ref_out.is_snan() == cand_out.is_snan()
                and ref_out.is_signed() == cand_out.is_signed()
            )
            both_inf_d = bool(r_inf_d and c_inf_d and ref_out.is_signed() == cand_out.is_signed())
            nf_ok_d = bool(both_nan_d or both_inf_d)
            out.append(
                {
                    "path": path,
                    "kind": "decimal_scalar",
                    "passed": nf_ok_d,
                    "max_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "worst_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "max_rel_diff": 0.0 if nf_ok_d else float("inf"),
                    "max_norm_violation": 0.0 if nf_ok_d else float("inf"),
                    "median_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "p99_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": c_nan_d,
                    "inf_count": c_inf_d,
                    "ref_nan_count": r_nan_d,
                    "ref_inf_count": r_inf_d,
                    "nonfinite_mismatch_count": 0 if nf_ok_d else 1,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0 if nf_ok_d else 1.0,
                    "sign_flipped": False,
                }
            )
        else:
            rf_d = Fraction(ref_out)
            cf_d = Fraction(cand_out)
            ad_d = abs(cf_d - rf_d)
            tol_d = Fraction(float(atol)) + Fraction(float(rtol)) * abs(rf_d)
            pass_d = ad_d <= tol_d
            ad_df = _safe_float_inf(ad_d)
            if pass_d:
                nv_d = 0.0 if tol_d <= 0 else _safe_float_inf(ad_d / tol_d)
            elif tol_d <= 0:
                nv_d = float("inf")
            else:
                nv_d = max(_safe_float_inf(ad_d / tol_d), math.nextafter(1.0, float("inf")))
            rel_d = _safe_float_inf(ad_d / abs(rf_d)) if rf_d != 0 else (0.0 if ad_d == 0 else float("inf"))
            out.append(
                {
                    "path": path,
                    "kind": "decimal_scalar",
                    "passed": pass_d,
                    "max_abs_diff": ad_df,
                    "worst_abs_diff": ad_df,
                    "max_rel_diff": rel_d,
                    "max_norm_violation": nv_d,
                    "median_abs_diff": ad_df,
                    "p99_abs_diff": ad_df,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": 0,
                    "inf_count": 0,
                    "ref_nan_count": 0,
                    "ref_inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0 if pass_d else 1.0,
                    "sign_flipped": bool((rf_d > 0 and cf_d < 0) or (rf_d < 0 and cf_d > 0)),
                }
            )
        if type(ref_out) is not Decimal:
            active_ref[id(ref_out)] = path
            active_cand[id(cand_out)] = path
            try:
                _collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                active_ref.pop(id(ref_out), None)
                active_cand.pop(id(cand_out), None)
        return out
    if type(ref_out) is not type(cand_out):
        same_obj = False
    elif isinstance(ref_out, (tuple, list, collections.deque, dict, set, frozenset)):
        # Any structurally matching container pair (same type, length, keys/elements, maxlen, default_factory)
        # has already been handled and returned above; reaching this fallback means a structural mismatch
        # (never let a permissive container subclass `__eq__` mask differing lengths/keys/elements).
        same_obj = False
    elif isinstance(ref_out, bytearray):
        same_obj = bool(bytearray.__eq__(ref_out, cand_out))
    elif isinstance(ref_out, bytes):
        same_obj = bool(bytes.__eq__(ref_out, cand_out))
    elif isinstance(ref_out, str):
        same_obj = bool(str.__eq__(ref_out, cand_out))
    else:
        try:
            eq_res = ref_out == cand_out
            same_obj = bool(eq_res.numel() == 1 and eq_res.item()) if torch.is_tensor(eq_res) else bool(eq_res)
        except Exception:
            same_obj = False
    if not same_obj:
        out.append(
            {
                "path": path,
                "kind": "structural_mismatch",
                "passed": False,
                "max_abs_diff": None,
                "worst_abs_diff": None,
                "max_rel_diff": None,
                "max_norm_violation": float("inf"),
                "worst_index": None,
                "max_abs_index": None,
                "ref_value": _safe_scalar_val(ref_out),
                "cand_value": _safe_scalar_val(cand_out),
                "nan_count": 0,
                "inf_count": 0,
                "nonfinite_mismatch_count": 0,
                "fraction_failing": 1.0,
            }
        )
    elif is_custom_attr_pair or (
        isinstance(ref_out, (bytearray, bytes, str)) and not _type_is_any(ref_out, (bytearray, bytes, str))
    ):
        # Never let a permissive custom `__eq__` (e.g. comparing only a tag) mask differing tensor/numeric fields.
        active_ref[id(ref_out)] = path
        active_cand[id(cand_out)] = path
        try:
            _collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            active_ref.pop(id(ref_out), None)
            active_cand.pop(id(cand_out), None)
    return out


def _aggregate_witnesses(witnesses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not witnesses:
        return {
            "passed": True,
            "max_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_norm_violation": 0.0,
            "nan_count": 0,
            "inf_count": 0,
            "ref_nan_count": 0,
            "ref_inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": 0,
            "underflow_flush_count": 0,
            "worst_witness": None,
        }
    passed = all(bool(w.get("passed")) for w in witnesses)
    nan_sum = sum(int(w.get("nan_count") or 0) for w in witnesses)
    inf_sum = sum(int(w.get("inf_count") or 0) for w in witnesses)
    ref_nan_sum = sum(int(w.get("ref_nan_count") or 0) for w in witnesses)
    ref_inf_sum = sum(int(w.get("ref_inf_count") or 0) for w in witnesses)
    nf_mismatch_sum = sum(int(w.get("nonfinite_mismatch_count") or 0) for w in witnesses)
    n_fail_fin_sum = 0
    for w in witnesses:
        if "n_fail_finite" in w and w["n_fail_finite"] is not None:
            n_fail_fin_sum += int(w["n_fail_finite"])
        elif (not bool(w.get("passed"))) and int(w.get("nonfinite_mismatch_count") or 0) == 0:
            n_fail_fin_sum += max(
                1,
                int(round(float(w.get("fraction_failing") or 1.0) * float(w.get("numel") or 1))),
            )
    uf_sum = sum(int(w.get("underflow_flush_count") or 0) for w in witnesses)

    def _score_w(w: Mapping[str, Any]) -> tuple[int, float, float]:
        nv = w.get("max_norm_violation")
        ad = w.get("max_abs_diff")
        nf_fail = 1 if (nv == float("inf") or not w.get("passed")) else 0
        return (
            nf_fail,
            float("inf") if nv == float("inf") else float(nv or 0.0),
            float("inf") if ad is None or ad == float("inf") else float(ad),
        )

    worst = max(witnesses, key=_score_w)
    has_unquantified_abs_fail = any((not w.get("passed")) and w.get("max_abs_diff") is None for w in witnesses)
    if has_unquantified_abs_fail:
        max_abs: float | None = None
    elif any(w.get("max_abs_diff") == float("inf") for w in witnesses):
        max_abs = float("inf")
    else:
        fin_abs = [float(w["max_abs_diff"]) for w in witnesses if w.get("max_abs_diff") is not None]
        if fin_abs:
            max_abs = max(fin_abs)
        else:
            max_abs = None if not passed else 0.0

    has_unquantified_rel_fail = any((not w.get("passed")) and w.get("max_rel_diff") is None for w in witnesses)
    if has_unquantified_rel_fail:
        max_rel: float | None = None
    elif any(w.get("max_rel_diff") == float("inf") for w in witnesses):
        max_rel = float("inf")
    else:
        fin_rel = [float(w["max_rel_diff"]) for w in witnesses if w.get("max_rel_diff") is not None]
        if fin_rel:
            max_rel = max(fin_rel)
        else:
            max_rel = None if not passed else 0.0

    if any(w.get("max_norm_violation") == float("inf") for w in witnesses):
        max_norm = float("inf")
    else:
        max_norm = max((float(w.get("max_norm_violation") or 0.0) for w in witnesses), default=0.0)
    return {
        "passed": passed,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "max_norm_violation": max_norm,
        "nan_count": nan_sum,
        "inf_count": inf_sum,
        "ref_nan_count": ref_nan_sum,
        "ref_inf_count": ref_inf_sum,
        "nonfinite_mismatch_count": nf_mismatch_sum,
        "n_fail_finite": n_fail_fin_sum,
        "underflow_flush_count": uf_sum,
        "worst_witness": dict(worst),
    }


def _call_model_with_example(mod_or_fn: Any, inp_pair: tuple[tuple[Any, ...] | Sequence[Any], dict[str, Any]]) -> Any:
    pos, kw = inp_pair
    return mod_or_fn(*pos, **kw)


_CAST_FAILED = object()


def _cast_activation_tree_to(
    val: Any,
    tmpl: Any,
    *,
    cast_dtype: bool = True,
    _memo: dict[Any, Any] | None = None,
    _st_state: tuple[dict[tuple[Any, ...], Any], dict[int, torch.Tensor], list[Any]] | None = None,
    _active_imm: set[Any] | None = None,
    _deferred: list[Callable[[], None]] | None = None,
) -> Any:
    """Move reference activation tree to candidate device, preserving tensor alias/storage topology and non-tensor leaves cleanly."""
    is_root = _memo is None
    memo = _memo if _memo is not None else {}
    st_state = _st_state if _st_state is not None else ({}, {}, [])
    active_imm = _active_imm if _active_imm is not None else set()
    deferred = _deferred if _deferred is not None else []
    storage_memo, base_clone_memo, keepalive = st_state

    def _finish_cast(res: Any) -> Any:
        if is_root:
            if res is _CAST_FAILED:
                deferred.clear()
                return _CAST_FAILED
            if deferred:
                pending = list(deferred)
                deferred.clear()
                for fn_p in pending:
                    fn_p()
        return res

    if torch.is_tensor(val) and torch.is_tensor(tmpl):
        dt_use = tmpl.dtype if cast_dtype else val.dtype
        tkey = ("T", id(val), str(tmpl.device), str(dt_use))
        if tkey in memo:
            return _finish_cast(memo[tkey])
        keepalive.append(val)
        t_det = val.detach()
        keepalive.append(t_det)
        if t_det.layout == torch.strided and not t_det.is_quantized:
            try:
                st_k_c = _storage_identity_key(t_det)
                raw_st_c = t_det.untyped_storage()
                st_ptr_c = int(raw_st_c.data_ptr())
                st_nb_c = int(raw_st_c.nbytes())
                if t_det.device.type == "cpu" and tmpl.device.type == "cpu" and dt_use == t_det.dtype and st_k_c is not None and st_nb_c > 0 and st_ptr_c != 0:
                    c_span_c = storage_memo.get(("cpu_span", st_ptr_c, st_nb_c))
                    if c_span_c is not None:
                        storage_memo.setdefault(("raw", st_k_c, "cpu"), c_span_c)
                out_t = _clone_tensor_preserve_storage(
                    t_det,
                    tmpl.device,
                    dt_use,
                    storage_memo,
                    base_clone_memo=base_clone_memo,
                ).detach()
                if t_det.device.type == "cpu" and tmpl.device.type == "cpu" and dt_use == t_det.dtype and st_k_c is not None and st_nb_c > 0 and st_ptr_c != 0:
                    c_raw_c = storage_memo.get(("raw", st_k_c, "cpu"))
                    if c_raw_c is not None:
                        storage_memo.setdefault(("cpu_span", st_ptr_c, st_nb_c), c_raw_c)
            except Exception:
                out_t = t_det.to(device=tmpl.device, dtype=dt_use)
        else:
            out_t = t_det.to(device=tmpl.device, dtype=dt_use)
        memo[tkey] = out_t
        return _finish_cast(out_t)
    np_mod = sys.modules.get("numpy")

    def _tmpl_cast_sig(node: Any, _seen_s: set[int] | None = None) -> Any:
        """Structural target-(device, dtype) signature of `tmpl` (independent of `id(tmpl)`) so reference aliasing is preserved across distinct template objects."""
        if torch.is_tensor(node):
            return ("T", str(node.device), str(node.dtype) if cast_dtype else "*")
        if node is None or _type_is_any(node, (bool, int, float, complex, str, bytes)):
            return type(node).__qualname__ if cast_dtype else "*"
        if np_mod is not None and isinstance(node, np_mod.generic):
            return ("NPG", str(node.dtype) if cast_dtype else "*")
        if np_mod is not None and isinstance(node, np_mod.ndarray) and not node.dtype.hasobject:
            return ("NP", str(node.dtype) if cast_dtype else "*")
        ss = _seen_s if _seen_s is not None else set()
        nid = id(node)
        if nid in ss:
            return "<cycle>"
        ss = ss | {nid}
        if np_mod is not None and isinstance(node, np_mod.ndarray) and node.dtype.hasobject:
            return ("NPO", node.shape, tuple(_tmpl_cast_sig(e, ss) for e in node.flat))
        if isinstance(node, (tuple, list, collections.deque)):
            return (type(node).__qualname__, tuple(_tmpl_cast_sig(e, ss) for e in _static_seq_iter(node)))
        if isinstance(node, (set, frozenset)):
            return (type(node).__qualname__, tuple(sorted(str(_tmpl_cast_sig(e, ss)) for e in _static_seq_iter(node))))
        if isinstance(node, dict):
            return (
                type(node).__qualname__,
                tuple(
                    sorted(
                        (
                            (
                                f"T:{k.device}:{k.dtype}:{tuple(k.shape)}"
                                if torch.is_tensor(k)
                                else (
                                    f"{type(k).__qualname__}:{k!r}"
                                    if _type_is_any(k, (str, bytes, int, float, complex, bool, type(None)))
                                    else repr(_tmpl_cast_sig(k, ss))
                                ),
                                _tmpl_cast_sig(v, ss),
                            )
                            for k, v in _static_dict_items(node)
                        ),
                        key=lambda kv: kv[0],
                    )
                ),
            )
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            _m_s = object()
            return (
                type(node).__qualname__,
                tuple((f.name, _tmpl_cast_sig(_safe_dc_field(node, f.name, _m_s), ss)) for f in dataclasses.fields(type(node))),
            )
        if _is_plain_record_obj(node) or _is_custom_attr_obj(node):
            try:
                nd = object.__getattribute__(node, "__dict__")
            except AttributeError:
                nd = None
            d_sig = (
                tuple((str(k), _tmpl_cast_sig(v, ss)) for k, v in sorted(_static_dict_items(nd), key=lambda kv: str(kv[0])))
                if isinstance(nd, dict)
                else ()
            )
            sl_items: list[tuple[str, Any]] = []
            seen_sl_s: set[int] = set()
            for cls_mro_s in _safe_mro(node):
                mro_ds = _safe_cls_dict(cls_mro_s)
                slots_s = mro_ds.get("__slots__", ())
                if isinstance(slots_s, str):
                    slots_s = (slots_s,)
                for sname_s in slots_s:
                    if sname_s in ("__dict__", "__weakref__"):
                        continue
                    desc_s = mro_ds.get(sname_s)
                    if isinstance(desc_s, types.MemberDescriptorType) and id(desc_s) not in seen_sl_s:
                        seen_sl_s.add(id(desc_s))
                        try:
                            sv_s = desc_s.__get__(node, type(node))
                            sl_items.append((str(sname_s), _tmpl_cast_sig(sv_s, ss)))
                        except AttributeError:
                            sl_items.append((str(sname_s), "<unset>"))
            return (type(node).__qualname__, d_sig, tuple(sl_items))
        return type(node).__qualname__

    if np_mod is not None and isinstance(val, np_mod.ndarray) and isinstance(tmpl, np_mod.ndarray):
        if val.dtype.hasobject or tmpl.dtype.hasobject:
            if not (val.dtype.hasobject and tmpl.dtype.hasobject and val.shape == tmpl.shape):
                return _finish_cast(_CAST_FAILED)
            okey = ("NPO", id(val), _tmpl_cast_sig(tmpl))
            if okey in memo:
                return _finish_cast(memo[okey])
            keepalive.append(val)
            out_oarr = np_mod.empty(val.shape, dtype=val.dtype)
            memo[okey] = out_oarr
            for idx_n in np_mod.ndindex(val.shape):
                ce = _cast_activation_tree_to(
                    val[idx_n],
                    tmpl[idx_n],
                    cast_dtype=cast_dtype,
                    _memo=memo,
                    _st_state=st_state,
                    _active_imm=active_imm,
                    _deferred=deferred,
                )
                if ce is _CAST_FAILED:
                    memo.pop(okey, None)
                    return _finish_cast(_CAST_FAILED)
                out_oarr[idx_n] = ce
                if isinstance(ce, _TreeCycleRef):
                    deferred.append(lambda tgt=out_oarr, ix=idx_n, rk=ce.key: tgt.__setitem__(ix, memo[rk]))
            return _finish_cast(out_oarr)
        akey = ("NP", id(val), str(tmpl.dtype) if cast_dtype else str(val.dtype))
        if akey in memo:
            return _finish_cast(memo[akey])
        keepalive.append(val)
        if (not cast_dtype) or val.dtype == tmpl.dtype:
            out_arr = _clone_ndarray_preserve_storage(
                val, np_mod, storage_memo, keepalive=keepalive, fail_on_unpreservable=True
            )
            if out_arr is _CAST_FAILED:
                return _finish_cast(_CAST_FAILED)
        else:
            # Preserve shared-storage topology across overlapping NumPy views during dtype casting.
            try:
                root_np = _numpy_root_base(val, np_mod)
                keepalive.append(root_np)
                st_np_k, off_b = _numpy_storage_key_and_offset(val, np_mod)
                elem_in = int(val.itemsize)
                elem_out = int(tmpl.dtype.itemsize)
                can_cast_st = (
                    st_np_k is not None
                    and elem_in > 0
                    and elem_out > 0
                    and root_np.dtype == val.dtype
                    and (off_b % elem_in == 0)
                    and all(int(s) % elem_in == 0 for s in val.strides)
                )
                if not can_cast_st:
                    return _finish_cast(_CAST_FAILED)
                ckey_np = ("np_cast", st_np_k, str(val.dtype), str(tmpl.dtype))
                cast_base = storage_memo.get(ckey_np)
                if cast_base is None:
                    cloned_root = _clone_ndarray_preserve_storage(
                        root_np, np_mod, storage_memo, keepalive=keepalive, fail_on_unpreservable=True
                    )
                    if cloned_root is _CAST_FAILED:
                        return _finish_cast(_CAST_FAILED)
                    raw_u8 = _numpy_root_base(cloned_root, np_mod)
                    if raw_u8.dtype != np_mod.uint8 or (int(raw_u8.nbytes) % elem_in != 0):
                        return _finish_cast(_CAST_FAILED)
                    n_st_el = int(raw_u8.nbytes) // elem_in
                    if n_st_el == 0:
                        cast_base = np_mod.empty((0,), dtype=tmpl.dtype)
                    else:
                        cast_base = raw_u8.view(val.dtype).astype(tmpl.dtype, copy=True)
                    storage_memo[ckey_np] = cast_base
                off_el = off_b // elem_in
                strides_out = tuple((int(s) // elem_in) * elem_out for s in val.strides)
                out_arr = np_mod.ndarray(
                    shape=val.shape,
                    dtype=tmpl.dtype,
                    buffer=cast_base,
                    offset=max(0, off_el * elem_out),
                    strides=strides_out,
                )
                if not val.flags.writeable:
                    out_arr.flags.writeable = False
            except Exception:
                return _finish_cast(_CAST_FAILED)
        memo[akey] = out_arr
        return _finish_cast(out_arr)
    if np_mod is not None and isinstance(val, np_mod.generic) and isinstance(tmpl, np_mod.generic):
        if isinstance(val, np_mod.void) and isinstance(tmpl, np_mod.void):
            if val.dtype != tmpl.dtype:
                return _finish_cast(_CAST_FAILED)
            if val.dtype.names and val.dtype.hasobject:
                vkey_np = ("NPV", id(val), _tmpl_cast_sig(tmpl))
                if vkey_np in memo:
                    return _finish_cast(memo[vkey_np])
                keepalive.append(val)
                arr0_c = np_mod.empty((), dtype=val.dtype)
                out_nv_c = arr0_c[()]
                memo[vkey_np] = out_nv_c
                for fn_c in val.dtype.names:
                    cf_c = _cast_activation_tree_to(
                        val[fn_c],
                        tmpl[fn_c],
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if cf_c is _CAST_FAILED:
                        memo.pop(vkey_np, None)
                        return _finish_cast(_CAST_FAILED)
                    if isinstance(cf_c, _TreeCycleRef):
                        deferred.append(lambda tgt=out_nv_c, fk=fn_c, rk=cf_c.key: tgt.__setitem__(fk, memo[rk]))
                    else:
                        out_nv_c[fn_c] = cf_c
                return _finish_cast(out_nv_c)
            if int(val.dtype.itemsize) > 0:
                return _finish_cast(np_mod.frombuffer(bytes(val), dtype=np_mod.uint8).copy().view(val.dtype)[0])
            return _finish_cast(val.copy())
        if (val.dtype.kind == "b") != (tmpl.dtype.kind == "b"):
            return _finish_cast(_CAST_FAILED)
        if not cast_dtype:
            return _finish_cast(val)
        try:
            return _finish_cast(tmpl.dtype.type(val))
        except Exception:
            return _finish_cast(_CAST_FAILED)
    def _cast_extra_attrs(
        src_o: Any,
        tmpl_o: Any,
        dst_o: Any,
        skip_names: set[str] | None = None,
        tmpl_dev: torch.device | None = None,
    ) -> bool:
        try:
            src_d = object.__getattribute__(src_o, "__dict__")
        except AttributeError:
            src_d = None
        try:
            tmpl_d = object.__getattribute__(tmpl_o, "__dict__")
        except AttributeError:
            tmpl_d = None
        if isinstance(src_d, dict) and src_d:
            for ek, ev in src_d.items():
                if skip_names and ek in skip_names:
                    continue
                if isinstance(tmpl_d, dict) and ek in tmpl_d:
                    cev = _cast_activation_tree_to(
                        ev,
                        tmpl_d[ek],
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if cev is _CAST_FAILED:
                        return False
                elif torch.is_tensor(ev) and tmpl_dev is not None:
                    cev = ev.to(device=tmpl_dev)
                else:
                    cev = _cast_activation_tree_to(
                        ev,
                        ev,
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if cev is _CAST_FAILED:
                        cev = ev
                try:
                    object.__setattr__(dst_o, ek, cev)
                except Exception:
                    return False
                if isinstance(cev, _TreeCycleRef):
                    deferred.append(lambda tgt=dst_o, k_a=ek, rk=cev.key: object.__setattr__(tgt, k_a, memo[rk]))
        for cls_mro in _safe_mro(src_o):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or (skip_names and sname in skip_names):
                    continue
                desc = mro_d.get(sname)
                if not isinstance(desc, types.MemberDescriptorType):
                    continue
                try:
                    sv = desc.__get__(src_o, type(src_o))
                except AttributeError:
                    continue
                try:
                    ts = desc.__get__(tmpl_o, type(tmpl_o))
                    has_ts = True
                except AttributeError:
                    ts = None
                    has_ts = False
                if has_ts:
                    csv = _cast_activation_tree_to(
                        sv,
                        ts,
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if csv is _CAST_FAILED:
                        return False
                elif torch.is_tensor(sv) and tmpl_dev is not None:
                    csv = sv.to(device=tmpl_dev)
                else:
                    csv = _cast_activation_tree_to(
                        sv,
                        sv,
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if csv is _CAST_FAILED:
                        csv = sv
                try:
                    desc.__set__(dst_o, csv)
                except Exception:
                    return False
                if isinstance(csv, _TreeCycleRef):
                    deferred.append(lambda tgt=dst_o, d=desc, rk=csv.key: d.__set__(tgt, memo[rk]))
        return True

    if type(val) is type(tmpl) and isinstance(val, tuple) and len(val) == len(tmpl):
        tpkey = ("TP", id(val), _tmpl_cast_sig(tmpl))
        if tpkey in memo:
            return _finish_cast(memo[tpkey])
        if tpkey in active_imm:
            return _TreeCycleRef(tpkey)
        keepalive.append(val)
        active_imm.add(tpkey)
        try:
            parts = [
                _cast_activation_tree_to(
                    a, b, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                )
                for a, b in zip(val, tmpl)
            ]
        finally:
            active_imm.discard(tpkey)
        if any(p is _CAST_FAILED or isinstance(p, _TreeCycleRef) for p in parts):
            return _finish_cast(_CAST_FAILED)
        if type(val) is tuple:
            res_tp: Any = tuple(parts)
            memo[tpkey] = res_tp
            return _finish_cast(res_tp)
        tp_dev = next((p.device for p in parts if torch.is_tensor(p)), None)
        if hasattr(val, "_fields"):
            try:
                res_nt = type(val)(*parts)
                if type(res_nt) is not type(val):
                    return _finish_cast(_CAST_FAILED)
                memo[tpkey] = res_nt
                if not _cast_extra_attrs(val, tmpl, res_nt, tmpl_dev=tp_dev):
                    memo.pop(tpkey, None)
                    return _finish_cast(_CAST_FAILED)
                return _finish_cast(res_nt)
            except Exception:
                memo.pop(tpkey, None)
                return _finish_cast(_CAST_FAILED)
        try:
            res_ts = type(val)(parts)
            if type(res_ts) is not type(val):
                return _finish_cast(_CAST_FAILED)
            memo[tpkey] = res_ts
            if not _cast_extra_attrs(val, tmpl, res_ts, tmpl_dev=tp_dev):
                memo.pop(tpkey, None)
                return _finish_cast(_CAST_FAILED)
            return _finish_cast(res_ts)
        except Exception:
            memo.pop(tpkey, None)
            return _finish_cast(_CAST_FAILED)
    if (
        type(val) is type(tmpl)
        and isinstance(val, collections.deque)
        and len(val) == len(tmpl)
        and val.maxlen == tmpl.maxlen
    ):
        dqkey = ("DQ", id(val), _tmpl_cast_sig(tmpl))
        if dqkey in memo:
            return _finish_cast(memo[dqkey])
        keepalive.append(val)
        try:
            out_dq_c: Any = collections.deque(maxlen=val.maxlen) if type(val) is collections.deque else type(val)(maxlen=val.maxlen)
        except Exception:
            return _finish_cast(_CAST_FAILED)
        if type(out_dq_c) is not type(val):
            return _finish_cast(_CAST_FAILED)
        memo[dqkey] = out_dq_c
        dq_dev: torch.device | None = None
        for idx_i, (a, b) in enumerate(zip(val, tmpl)):
            cp = _cast_activation_tree_to(
                a, b, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
            )
            if cp is _CAST_FAILED:
                memo.pop(dqkey, None)
                return _finish_cast(_CAST_FAILED)
            out_dq_c.append(cp)
            if isinstance(cp, _TreeCycleRef):
                deferred.append(lambda tgt=out_dq_c, pos=idx_i, rk=cp.key: tgt.__setitem__(pos, memo[rk]))
            elif dq_dev is None and torch.is_tensor(cp):
                dq_dev = cp.device
        if type(val) is not collections.deque and not _cast_extra_attrs(val, tmpl, out_dq_c, tmpl_dev=dq_dev):
            memo.pop(dqkey, None)
            return _finish_cast(_CAST_FAILED)
        return _finish_cast(out_dq_c)
    if type(val) is type(tmpl) and isinstance(val, list) and len(val) == len(tmpl):
        lkey = ("L", id(val), _tmpl_cast_sig(tmpl))
        if lkey in memo:
            return _finish_cast(memo[lkey])
        keepalive.append(val)
        if type(val) is list:
            out_l_c: list[Any] = []
            memo[lkey] = out_l_c
            for idx_i, (a, b) in enumerate(zip(val, tmpl)):
                cp = _cast_activation_tree_to(
                    a, b, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                )
                if cp is _CAST_FAILED:
                    memo.pop(lkey, None)
                    return _finish_cast(_CAST_FAILED)
                out_l_c.append(cp)
                if isinstance(cp, _TreeCycleRef):
                    deferred.append(lambda tgt=out_l_c, pos=idx_i, rk=cp.key: tgt.__setitem__(pos, memo[rk]))
            return _finish_cast(out_l_c)
        try:
            out_ls_c = type(val)()
        except Exception:
            out_ls_c = None
        if out_ls_c is not None and type(out_ls_c) is type(val):
            memo[lkey] = out_ls_c
            try:
                ls_dev: torch.device | None = None
                for idx_i, (a, b) in enumerate(zip(val, tmpl)):
                    cp = _cast_activation_tree_to(
                        a, b, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                    )
                    if cp is _CAST_FAILED:
                        memo.pop(lkey, None)
                        return _finish_cast(_CAST_FAILED)
                    out_ls_c.append(cp)
                    if isinstance(cp, _TreeCycleRef):
                        deferred.append(lambda tgt=out_ls_c, pos=idx_i, rk=cp.key: tgt.__setitem__(pos, memo[rk]))
                    elif ls_dev is None and torch.is_tensor(cp):
                        ls_dev = cp.device
                if not _cast_extra_attrs(val, tmpl, out_ls_c, tmpl_dev=ls_dev):
                    memo.pop(lkey, None)
                    return _finish_cast(_CAST_FAILED)
                return _finish_cast(out_ls_c)
            except Exception:
                memo.pop(lkey, None)
                return _finish_cast(_CAST_FAILED)
        _sentinel_l = object()
        memo[lkey] = _sentinel_l
        tmp_l: list[Any] = []
        for a, b in zip(val, tmpl):
            cp = _cast_activation_tree_to(
                a, b, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
            )
            if cp is _CAST_FAILED or cp is _sentinel_l or isinstance(cp, _TreeCycleRef):
                memo.pop(lkey, None)
                return _finish_cast(_CAST_FAILED)
            tmp_l.append(cp)
        try:
            res_ls = type(val)(tmp_l)
        except Exception:
            memo.pop(lkey, None)
            return _finish_cast(_CAST_FAILED)
        if type(res_ls) is not type(val):
            memo.pop(lkey, None)
            return _finish_cast(_CAST_FAILED)
        memo[lkey] = res_ls
        ls_dev2 = next((e.device for e in tmp_l if torch.is_tensor(e)), None)
        if not _cast_extra_attrs(val, tmpl, res_ls, tmpl_dev=ls_dev2):
            memo.pop(lkey, None)
            return _finish_cast(_CAST_FAILED)
        return _finish_cast(res_ls)
    if type(val) is type(tmpl) and isinstance(val, dict) and len(val) == len(tmpl):
        has_tensor_key_d = any(torch.is_tensor(k) for k in val.keys()) or any(torch.is_tensor(k) for k in tmpl.keys())
        same_keys_d = (not has_tensor_key_d) and (set(val.keys()) == set(tmpl.keys()))
        dict_pairs: list[tuple[Any, Any, Any]] | None = None
        if same_keys_d:
            tmpl_kmap_d = {tk: tk for tk in tmpl.keys()}
            dict_pairs = []
            for k in val:
                tk_match = tmpl_kmap_d[k]
                if _type_is_any(k, (str, bytes, int, bool, type(None))) and type(k) is type(tk_match):
                    ck_d = k
                elif (
                    k is tk_match
                    and _static_cls_attr(type(k), "__eq__", None) is object.__eq__
                    and not _is_plain_record_obj(k)
                    and not _is_custom_attr_obj(k)
                ):
                    ck_d = k
                else:
                    ck_d = _cast_activation_tree_to(
                        k,
                        tk_match,
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if ck_d is _CAST_FAILED or isinstance(ck_d, _TreeCycleRef):
                        dict_pairs = None
                        break
                dict_pairs.append((ck_d, val[k], tmpl[k]))
        elif has_tensor_key_d:
            # Collect storage keys of all tensors reachable from dict values so we preserve
            # storage/identity aliasing (e.g. `{k: k}` or `{base: base[:1]}`) while still keeping
            # candidate keys for unaliased external lookups (`{self.k: y}`).
            def _tensor_storage_ids_in_vals(vals_iter: Any) -> tuple[set[int], set[tuple[Any, ...]]]:
                t_ids_v: set[int] = set()
                st_ids_v: set[tuple[Any, ...]] = set()
                seen_v: set[int] = set()
                q_v: list[Any] = list(vals_iter)
                while q_v:
                    cur_v = q_v.pop()
                    cid_v = id(cur_v)
                    if cid_v in seen_v:
                        continue
                    seen_v.add(cid_v)
                    if torch.is_tensor(cur_v):
                        t_ids_v.add(cid_v)
                        sk_v = _storage_identity_key(cur_v)
                        if sk_v is not None:
                            st_ids_v.add(sk_v)
                        continue
                    if isinstance(cur_v, (tuple, list, set, frozenset, collections.deque)):
                        q_v.extend(_static_seq_iter(cur_v))
                    elif isinstance(cur_v, dict):
                        for dk_v, dv_v in _static_dict_items(cur_v):
                            q_v.append(dk_v)
                            q_v.append(dv_v)
                    elif dataclasses.is_dataclass(cur_v) and not isinstance(cur_v, type):
                        _mv = object()
                        for f_v in dataclasses.fields(type(cur_v)):
                            fv_v = _safe_dc_field(cur_v, f_v.name, _mv)
                            if fv_v is not _mv:
                                q_v.append(fv_v)
                return t_ids_v, st_ids_v

            val_t_ids, val_st_ids = _tensor_storage_ids_in_vals(val.values())

            def _choose_tensor_dict_key(kr_k: torch.Tensor, kt_k: torch.Tensor, ck_k: torch.Tensor) -> torch.Tensor:
                dt_k = kt_k.dtype if cast_dtype else kr_k.dtype
                tkey_k = ("T", id(kr_k), str(kt_k.device), str(dt_k))
                if tkey_k in memo:
                    return memo[tkey_k]
                kr_sk = _storage_identity_key(kr_k)
                shares_storage_with_distinct_val = bool(
                    kr_sk is not None and kr_sk in val_st_ids and id(kr_k) not in val_t_ids
                )
                layout_matches = (
                    kr_k.layout == kt_k.layout
                    and (
                        kr_k.layout != torch.strided
                        or (
                            tuple(ck_k.stride()) == tuple(kt_k.stride())
                            and int(ck_k.storage_offset()) == int(kt_k.storage_offset())
                            and bool(ck_k.is_conj()) == bool(kt_k.is_conj())
                            and bool(ck_k.is_neg()) == bool(kt_k.is_neg())
                        )
                    )
                )
                if layout_matches and not shares_storage_with_distinct_val:
                    # Keep candidate key identity for external lookups (`d[self.k]`) AND bind `memo[tkey_k] = kt_k`
                    # so self-aliased dicts (`{k: k}`) and later references (`({k: v}, k)`) preserve exact `key is val` aliasing!
                    memo[tkey_k] = kt_k
                    return kt_k
                memo[tkey_k] = ck_k
                return ck_k

            def _tensor_keys_bit_equal(a_k: torch.Tensor, b_k: torch.Tensor) -> bool:
                if a_k.shape != b_k.shape or a_k.dtype != b_k.dtype or a_k.device != b_k.device or a_k.layout != b_k.layout:
                    return False
                if a_k.layout != torch.strided:
                    a_k = a_k.to_dense()
                    b_k = b_k.to_dense()
                if a_k.is_floating_point():
                    na = torch.isnan(a_k)
                    nb = torch.isnan(b_k)
                    if not torch.equal(na, nb):
                        return False
                    fin = ~na
                    return bool(
                        torch.equal(a_k[fin], b_k[fin])
                        and torch.equal(torch.signbit(a_k[fin]), torch.signbit(b_k[fin]))
                    )
                if a_k.is_complex():
                    for pa, pb in ((a_k.real, b_k.real), (a_k.imag, b_k.imag)):
                        na = torch.isnan(pa)
                        nb = torch.isnan(pb)
                        if not torch.equal(na, nb):
                            return False
                        fin = ~na
                        if not (
                            torch.equal(pa[fin], pb[fin])
                            and torch.equal(torch.signbit(pa[fin]), torch.signbit(pb[fin]))
                        ):
                            return False
                    return True
                return bool(torch.equal(a_k, b_k))

            dict_pairs = []
            if isinstance(val, collections.OrderedDict):
                for (kr, vr), (kt, vt) in zip(val.items(), tmpl.items()):
                    if torch.is_tensor(kr) and torch.is_tensor(kt):
                        dt_k = kt.dtype if cast_dtype else kr.dtype
                        tkey_k = ("T", id(kr), str(kt.device), str(dt_k))
                        was_in_memo = tkey_k in memo
                        ck = _cast_activation_tree_to(
                            kr, kt, cast_dtype=cast_dtype, _memo=dict(memo), _st_state=st_state, _active_imm=set(active_imm), _deferred=list(deferred)
                        )
                        if (
                            ck is _CAST_FAILED
                            or isinstance(ck, _TreeCycleRef)
                            or not torch.is_tensor(ck)
                            or not _tensor_keys_bit_equal(ck, kt)
                        ):
                            dict_pairs = None
                            break
                        chosen_k = memo[tkey_k] if was_in_memo else _choose_tensor_dict_key(kr, kt, ck)
                        dict_pairs.append((chosen_k, vr, vt))
                    elif not torch.is_tensor(kr) and not torch.is_tensor(kt) and _trees_bit_exact_equal(kr, kt, allow_matching_nan=True):
                        dict_pairs.append((kt, vr, vt))
                    else:
                        dict_pairs = None
                        break
            else:
                tmpl_items_u = list(tmpl.items())
                used_tmpl_u = [False] * len(tmpl_items_u)
                for kr, vr in val.items():
                    matched_pair_u: tuple[Any, Any, Any] | None = None
                    for ti_u, (kt, vt) in enumerate(tmpl_items_u):
                        if used_tmpl_u[ti_u]:
                            continue
                        if torch.is_tensor(kr) and torch.is_tensor(kt):
                            dt_k = kt.dtype if cast_dtype else kr.dtype
                            tkey_k = ("T", id(kr), str(kt.device), str(dt_k))
                            was_in_memo = tkey_k in memo
                            ck = _cast_activation_tree_to(
                                kr, kt, cast_dtype=cast_dtype, _memo=dict(memo), _st_state=st_state, _active_imm=set(active_imm), _deferred=list(deferred)
                            )
                            if (
                                ck is not _CAST_FAILED
                                and not isinstance(ck, _TreeCycleRef)
                                and torch.is_tensor(ck)
                                and _tensor_keys_bit_equal(ck, kt)
                            ):
                                used_tmpl_u[ti_u] = True
                                chosen_k = memo[tkey_k] if was_in_memo else _choose_tensor_dict_key(kr, kt, ck)
                                matched_pair_u = (chosen_k, vr, vt)
                                break
                        elif (not torch.is_tensor(kr)) and (not torch.is_tensor(kt)):
                            if _trees_bit_exact_equal(kr, kt, allow_matching_nan=True):
                                used_tmpl_u[ti_u] = True
                                matched_pair_u = (kt, vr, vt)
                                break
                    if matched_pair_u is None:
                        dict_pairs = None
                        break
                    dict_pairs.append(matched_pair_u)
        if dict_pairs is not None:
            dkey = ("D", id(val), _tmpl_cast_sig(tmpl))
            if dkey in memo:
                return _finish_cast(memo[dkey])
            keepalive.append(val)
            if type(val) is dict:
                out_d: dict[Any, Any] = {}
                memo[dkey] = out_d
                try:
                    for k_out, vr_i, vt_i in dict_pairs:
                        v = _cast_activation_tree_to(
                            vr_i, vt_i, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                        )
                        if v is _CAST_FAILED:
                            memo.pop(dkey, None)
                            return _finish_cast(_CAST_FAILED)
                        out_d[k_out] = v
                        if isinstance(v, _TreeCycleRef):
                            deferred.append(lambda tgt=out_d, key=k_out, rk=v.key: tgt.__setitem__(key, memo[rk]))
                    if len(out_d) != len(dict_pairs):
                        memo.pop(dkey, None)
                        return _finish_cast(_CAST_FAILED)
                    return _finish_cast(out_d)
                except Exception:
                    memo.pop(dkey, None)
                    return _finish_cast(_CAST_FAILED)
            out_ds: Any = None
            if type(val) is collections.defaultdict:
                if val.default_factory is not tmpl.default_factory:
                    return _finish_cast(_CAST_FAILED)
                try:
                    out_ds = collections.defaultdict(val.default_factory)
                except Exception:
                    out_ds = None
            else:
                try:
                    out_ds = type(val)()
                except Exception:
                    out_ds = None
            if out_ds is not None and type(out_ds) is type(val):
                memo[dkey] = out_ds
                try:
                    ds_dev: torch.device | None = None
                    for k_out, vr_i, vt_i in dict_pairs:
                        v = _cast_activation_tree_to(
                            vr_i, vt_i, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                        )
                        if v is _CAST_FAILED:
                            memo.pop(dkey, None)
                            return _finish_cast(_CAST_FAILED)
                        out_ds[k_out] = v
                        if isinstance(v, _TreeCycleRef):
                            deferred.append(lambda tgt=out_ds, key=k_out, rk=v.key: tgt.__setitem__(key, memo[rk]))
                        elif ds_dev is None and torch.is_tensor(v):
                            ds_dev = v.device
                    if len(out_ds) != len(dict_pairs):
                        memo.pop(dkey, None)
                        return _finish_cast(_CAST_FAILED)
                    if not _cast_extra_attrs(val, tmpl, out_ds, tmpl_dev=ds_dev):
                        memo.pop(dkey, None)
                        return _finish_cast(_CAST_FAILED)
                    return _finish_cast(out_ds)
                except Exception:
                    memo.pop(dkey, None)
                    return _finish_cast(_CAST_FAILED)
            _sentinel_d = object()
            memo[dkey] = _sentinel_d
            tmp_d: dict[Any, Any] = {}
            try:
                for k_out, vr_i, vt_i in dict_pairs:
                    v = _cast_activation_tree_to(
                        vr_i, vt_i, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                    )
                    if v is _CAST_FAILED or v is _sentinel_d or isinstance(v, _TreeCycleRef):
                        memo.pop(dkey, None)
                        return _finish_cast(_CAST_FAILED)
                    tmp_d[k_out] = v
                if len(tmp_d) != len(dict_pairs):
                    memo.pop(dkey, None)
                    return _finish_cast(_CAST_FAILED)
            except Exception:
                memo.pop(dkey, None)
                return _finish_cast(_CAST_FAILED)
            try:
                res_ds = type(val)(tmp_d)
            except Exception:
                memo.pop(dkey, None)
                return _finish_cast(_CAST_FAILED)
            if type(res_ds) is not type(val):
                memo.pop(dkey, None)
                return _finish_cast(_CAST_FAILED)
            memo[dkey] = res_ds
            ds_dev2 = next((v.device for v in tmp_d.values() if torch.is_tensor(v)), None)
            if not _cast_extra_attrs(val, tmpl, res_ds, tmpl_dev=ds_dev2):
                memo.pop(dkey, None)
                return _finish_cast(_CAST_FAILED)
            return _finish_cast(res_ds)
    if (
        type(val) is type(tmpl)
        and dataclasses.is_dataclass(val)
        and not isinstance(val, type)
    ):
        dckey = ("DC", id(val), _tmpl_cast_sig(tmpl))
        if dckey in memo:
            return _finish_cast(memo[dckey])
        keepalive.append(val)
        try:
            inst = object.__new__(type(val))
        except Exception:
            return _finish_cast(_CAST_FAILED)
        memo[dckey] = inst
        _dc_m = object()
        dc_field_names: set[str] = set()
        tmpl_dev: torch.device | None = None
        try:
            for f in dataclasses.fields(type(val)):
                dc_field_names.add(f.name)
                v_f = _safe_dc_field(val, f.name, _dc_m)
                t_f = _safe_dc_field(tmpl, f.name, _dc_m)
                if v_f is _dc_m and t_f is _dc_m:
                    continue
                if v_f is _dc_m or t_f is _dc_m:
                    memo.pop(dckey, None)
                    return _finish_cast(_CAST_FAILED)
                cv = _cast_activation_tree_to(
                    v_f, t_f, cast_dtype=cast_dtype, _memo=memo, _st_state=st_state, _active_imm=active_imm, _deferred=deferred
                )
                if cv is _CAST_FAILED:
                    memo.pop(dckey, None)
                    return _finish_cast(_CAST_FAILED)
                object.__setattr__(inst, f.name, cv)
                if isinstance(cv, _TreeCycleRef):
                    deferred.append(lambda tgt=inst, attr=f.name, rk=cv.key: object.__setattr__(tgt, attr, memo[rk]))
                elif tmpl_dev is None and torch.is_tensor(cv):
                    tmpl_dev = cv.device
            if not _cast_extra_attrs(val, tmpl, inst, skip_names=dc_field_names, tmpl_dev=tmpl_dev):
                memo.pop(dckey, None)
                return _finish_cast(_CAST_FAILED)
            return _finish_cast(inst)
        except Exception:
            memo.pop(dckey, None)
            return _finish_cast(_CAST_FAILED)
    if (
        type(val) is type(tmpl)
        and isinstance(val, (int, float, complex, str, bytes))
        and not isinstance(val, (bool, enum.Enum))
        and not _type_is_any(val, (int, float, complex, str, bytes))
    ):
        if isinstance(val, str) and str.__ne__(val, tmpl):
            return _finish_cast(_CAST_FAILED)
        if isinstance(val, bytes) and bytes.__ne__(val, tmpl):
            return _finish_cast(_CAST_FAILED)
        nskey = ("NSUB", id(val), _tmpl_cast_sig(tmpl))
        if nskey in memo:
            return _finish_cast(memo[nskey])
        keepalive.append(val)
        try:
            if isinstance(val, int):
                inst_n: Any = int.__new__(type(val), _raw_int(val))
            elif isinstance(val, float):
                inst_n = float.__new__(type(val), _raw_float(val))
            elif isinstance(val, complex):
                inst_n = complex.__new__(type(val), _raw_complex(val))
            elif isinstance(val, str):
                inst_n = str.__new__(type(val), _raw_str(val))
            else:
                inst_n = bytes.__new__(type(val), _raw_bytes(val))
        except Exception:
            return _finish_cast(_CAST_FAILED)
        if type(inst_n) is not type(val):
            return _finish_cast(_CAST_FAILED)
        memo[nskey] = inst_n
        if not _cast_extra_attrs(val, tmpl, inst_n):
            memo.pop(nskey, None)
            return _finish_cast(_CAST_FAILED)
        return _finish_cast(inst_n)
    if type(val) is type(tmpl) and (
        _is_plain_record_obj(val) or (_is_custom_attr_obj(val) and not _has_custom_copy_protocol(val))
    ):
        prkey = ("PR", id(val), _tmpl_cast_sig(tmpl))
        if prkey in memo:
            return _finish_cast(memo[prkey])
        keepalive.append(val)
        try:
            pr_inst = object.__new__(type(val))
        except Exception:
            return _finish_cast(_CAST_FAILED)
        memo[prkey] = pr_inst
        if not _cast_extra_attrs(val, tmpl, pr_inst):
            memo.pop(prkey, None)
            return _finish_cast(_CAST_FAILED)
        return _finish_cast(pr_inst)
    if type(val) is type(tmpl) and isinstance(val, (set, frozenset)):
        skey = ("SET", id(val), _tmpl_cast_sig(tmpl))
        if skey in memo:
            return _finish_cast(memo[skey])
        if isinstance(val, frozenset) and skey in active_imm:
            return _TreeCycleRef(skey)
        keepalive.append(val)
        val_elems = list(val)
        tmpl_elems = list(tmpl)
        if len(val_elems) != len(tmpl_elems):
            return _finish_cast(_CAST_FAILED)
        tmpl_tensors = [e for e in tmpl_elems if torch.is_tensor(e)]
        set_dev = tmpl_tensors[0].device if tmpl_tensors else None
        n_set_c = len(val_elems)

        def _set_elem_compat(a_el: Any, b_el: Any) -> tuple[bool, int, float]:
            if torch.is_tensor(a_el) and torch.is_tensor(b_el):
                if (
                    tuple(a_el.shape) != tuple(b_el.shape)
                    or a_el.is_floating_point() != b_el.is_floating_point()
                    or a_el.is_complex() != b_el.is_complex()
                    or (a_el.dtype == torch.bool) != (b_el.dtype == torch.bool)
                ):
                    return False, 9, float("inf")
                tier = 0 if a_el.dtype == b_el.dtype else 1
                try:
                    if a_el.numel() == 0:
                        diff_v = 0.0
                    else:
                        da_c = a_el.detach().to(device="cpu", dtype=torch.float64 if a_el.is_floating_point() else a_el.dtype)
                        db_c = b_el.detach().to(device="cpu", dtype=torch.float64 if b_el.is_floating_point() else b_el.dtype)
                        if da_c.is_floating_point():
                            diff_v = float((da_c - db_c).abs().max().item())
                        elif da_c.dtype == torch.bool:
                            diff_v = float((da_c != db_c).sum().item())
                        else:
                            diff_v = float((da_c.to(torch.float64) - db_c.to(torch.float64)).abs().max().item())
                        if not math.isfinite(diff_v):
                            diff_v = float("inf")
                except Exception:
                    diff_v = float("inf")
                return True, tier, diff_v
            if type(a_el) is type(b_el):
                if isinstance(a_el, (tuple, list, set, frozenset, dict, collections.deque)) and len(a_el) != len(b_el):
                    return False, 9, float("inf")
                exact_el = _trees_bit_exact_equal(a_el, b_el, ignore_float_dtype=True, allow_matching_nan=True)
                return True, (0 if exact_el else 1), (0.0 if exact_el else 1.0)
            return False, 9, float("inf")

        def _exact_scalar_set_key(el_k: Any) -> tuple[Any, ...] | None:
            t_k = type(el_k)
            if t_k in (int, bool, str, bytes, type(None)):
                return (t_k, el_k)
            if t_k is float and not math.isnan(el_k):
                return (float, el_k, math.copysign(1.0, el_k))
            return None

        match_val_to_tmpl = [-1] * n_set_c
        match_tmpl_to_val = [-1] * n_set_c
        tmpl_exact_idx: dict[tuple[Any, ...], int] = {}
        for ti_s, b_el in enumerate(tmpl_elems):
            ek_b = _exact_scalar_set_key(b_el)
            if ek_b is not None and ek_b not in tmpl_exact_idx:
                tmpl_exact_idx[ek_b] = ti_s
        for ri_s, a_el in enumerate(val_elems):
            ek_a = _exact_scalar_set_key(a_el)
            if ek_a is not None:
                ti_hit = tmpl_exact_idx.get(ek_a)
                if ti_hit is not None and match_tmpl_to_val[ti_hit] == -1:
                    match_val_to_tmpl[ri_s] = ti_hit
                    match_tmpl_to_val[ti_hit] = ri_s

        rem_val_idxs = [ri_s for ri_s in range(n_set_c) if match_val_to_tmpl[ri_s] == -1]
        rem_tmpl_idxs = [ti_s for ti_s in range(n_set_c) if match_tmpl_to_val[ti_s] == -1]
        if rem_val_idxs:
            m_rem = len(rem_val_idxs)
            strict_adj: list[list[int]] = [[] for _ in range(m_rem)]
            all_adj: list[list[int]] = [[] for _ in range(m_rem)]
            for lu, ri_s in enumerate(rem_val_idxs):
                a_el = val_elems[ri_s]
                scored_s: list[tuple[int, float, int]] = []
                for lv, ti_s in enumerate(rem_tmpl_idxs):
                    ok_c, tier_c, dv_c = _set_elem_compat(a_el, tmpl_elems[ti_s])
                    if ok_c:
                        scored_s.append((tier_c, dv_c, lv))
                scored_s.sort()
                strict_adj[lu] = [lv for tier_c, _, lv in scored_s if tier_c == 0]
                all_adj[lu] = [lv for _, _, lv in scored_s]

            rem_u_to_v = [-1] * m_rem
            rem_v_to_u = [-1] * m_rem

            def _aug_set(adj_g: list[list[int]]) -> None:
                for u_s in range(m_rem):
                    if rem_u_to_v[u_s] != -1:
                        continue
                    parent_u: dict[int, tuple[int, int]] = {}
                    q_bfs: collections.deque[int] = collections.deque([u_s])
                    visited_u_bfs: set[int] = {u_s}
                    found_u = -1
                    found_v = -1
                    while q_bfs and found_v == -1:
                        cur_u = q_bfs.popleft()
                        for v_s in adj_g[cur_u]:
                            nxt_u = rem_v_to_u[v_s]
                            if nxt_u == -1:
                                found_u = cur_u
                                found_v = v_s
                                break
                            if nxt_u not in visited_u_bfs:
                                visited_u_bfs.add(nxt_u)
                                parent_u[nxt_u] = (cur_u, v_s)
                                q_bfs.append(nxt_u)
                    if found_v != -1:
                        cu, cv = found_u, found_v
                        while True:
                            rem_u_to_v[cu] = cv
                            rem_v_to_u[cv] = cu
                            if cu == u_s:
                                break
                            cu, cv = parent_u[cu]

            _aug_set(strict_adj)
            if any(m == -1 for m in rem_u_to_v):
                _aug_set(all_adj)
            if any(m == -1 for m in rem_u_to_v):
                return _finish_cast(_CAST_FAILED)
            for lu, ri_s in enumerate(rem_val_idxs):
                ti_s = rem_tmpl_idxs[rem_u_to_v[lu]]
                match_val_to_tmpl[ri_s] = ti_s
                match_tmpl_to_val[ti_s] = ri_s
        if any(m == -1 for m in match_val_to_tmpl):
            return _finish_cast(_CAST_FAILED)
        matched_set_pairs = [(val_elems[ri_s], tmpl_elems[match_val_to_tmpl[ri_s]]) for ri_s in range(n_set_c)]

        if isinstance(val, frozenset):
            active_imm.add(skey)
            try:
                f_parts: list[Any] = []
                for a_el, t_el in matched_set_pairs:
                    ce = _cast_activation_tree_to(
                        a_el,
                        t_el,
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if ce is _CAST_FAILED or isinstance(ce, _TreeCycleRef):
                        return _finish_cast(_CAST_FAILED)
                    f_parts.append(ce)
            finally:
                active_imm.discard(skey)
            try:
                res_fs_c: Any = frozenset(f_parts) if type(val) is frozenset else type(val)(f_parts)
            except Exception:
                return _finish_cast(_CAST_FAILED)
            if type(res_fs_c) is not type(val) or len(res_fs_c) != len(val):
                return _finish_cast(_CAST_FAILED)
            memo[skey] = res_fs_c
            if type(val) is not frozenset and not _cast_extra_attrs(val, tmpl, res_fs_c, tmpl_dev=set_dev):
                memo.pop(skey, None)
                return _finish_cast(_CAST_FAILED)
            return _finish_cast(res_fs_c)
        try:
            out_s_c: Any = set() if type(val) is set else type(val)()
        except Exception:
            out_s_c = None
        if out_s_c is not None and type(out_s_c) is type(val):
            memo[skey] = out_s_c
            has_def_s = False
            try:
                for a_el, t_el in matched_set_pairs:
                    ce = _cast_activation_tree_to(
                        a_el,
                        t_el,
                        cast_dtype=cast_dtype,
                        _memo=memo,
                        _st_state=st_state,
                        _active_imm=active_imm,
                        _deferred=deferred,
                    )
                    if ce is _CAST_FAILED:
                        memo.pop(skey, None)
                        return _finish_cast(_CAST_FAILED)
                    if isinstance(ce, _TreeCycleRef):
                        has_def_s = True
                        deferred.append(lambda tgt=out_s_c, rk=ce.key: tgt.add(memo[rk]))
                    else:
                        out_s_c.add(ce)
                if (not has_def_s) and len(out_s_c) != len(val):
                    memo.pop(skey, None)
                    return _finish_cast(_CAST_FAILED)
                if type(val) is not set and not _cast_extra_attrs(val, tmpl, out_s_c, tmpl_dev=set_dev):
                    memo.pop(skey, None)
                    return _finish_cast(_CAST_FAILED)
                return _finish_cast(out_s_c)
            except Exception:
                memo.pop(skey, None)
                return _finish_cast(_CAST_FAILED)
        return _finish_cast(_CAST_FAILED)
    if val is None and tmpl is None:
        return None
    if type(val) is bool and type(tmpl) is bool:
        return val
    if (
        _type_is_any(val, (int, float, complex))
        and _type_is_any(tmpl, (int, float, complex))
    ):
        if type(val) is type(tmpl):
            return val
        if type(val) is complex and type(tmpl) is not complex:
            return _CAST_FAILED
        if not cast_dtype:
            return val
        if type(tmpl) is complex:
            return complex(val)
        if type(tmpl) is float:
            return float(val)
        if type(tmpl) is int:
            if type(val) is float and math.isfinite(val) and val.is_integer():
                return int(val)
            return _CAST_FAILED
    if type(val) is Decimal and type(tmpl) is Decimal:
        if val.is_nan() and tmpl.is_nan() and val.is_signed() == tmpl.is_signed():
            return val
        if (not val.is_nan()) and (not tmpl.is_nan()) and val == tmpl and val.is_signed() == tmpl.is_signed():
            return val
        return _CAST_FAILED
    if type(val) is type(tmpl) and _type_is_any(val, (str, bytes, Fraction, range, type(Ellipsis), type(NotImplemented))) and val == tmpl:
        return val
    if type(val) is type(tmpl) and isinstance(val, Path) and _is_genuine_trusted_class(type(val)) and val == tmpl:
        return val
    if type(val) is type(tmpl) and isinstance(val, enum.Enum) and val is tmpl:
        return val
    return _CAST_FAILED


def _tree_primary_dtype(tmpl: Any, _seen: set[int] | None = None) -> str | None:
    if torch.is_tensor(tmpl):
        return str(tmpl.dtype)
    np_mod = sys.modules.get("numpy")
    seen = _seen if _seen is not None else set()
    if np_mod is not None and isinstance(tmpl, np_mod.ndarray):
        if tmpl.dtype.names:
            tid = id(tmpl)
            if tid in seen:
                return None
            seen.add(tid)
            for fn_p in tmpl.dtype.names:
                d = _tree_primary_dtype(tmpl[fn_p], seen)
                if d is not None:
                    return d
            return f"numpy.{tmpl.dtype}"
        if tmpl.dtype.hasobject:
            tid = id(tmpl)
            if tid in seen:
                return None
            seen.add(tid)
            for x in tmpl.flat:
                d = _tree_primary_dtype(x, seen)
                if d is not None:
                    return d
            return "numpy.object"
        return f"numpy.{tmpl.dtype}"
    if np_mod is not None and isinstance(tmpl, np_mod.generic):
        if isinstance(tmpl, np_mod.void) and tmpl.dtype.names:
            tid = id(tmpl)
            if tid in seen:
                return None
            seen.add(tid)
            for fn_p in tmpl.dtype.names:
                d = _tree_primary_dtype(tmpl[fn_p], seen)
                if d is not None:
                    return d
        return f"numpy.{tmpl.dtype}"
    if isinstance(tmpl, (tuple, list, set, frozenset, collections.deque)):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        for x in tmpl:
            d = _tree_primary_dtype(x, seen)
            if d is not None:
                return d
    if isinstance(tmpl, dict):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        for x in tmpl.values():
            d = _tree_primary_dtype(x, seen)
            if d is not None:
                return d
    if dataclasses.is_dataclass(tmpl) and not isinstance(tmpl, type):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        _dc_m = object()
        dc_field_names: set[str] = set()
        for f in dataclasses.fields(type(tmpl)):
            dc_field_names.add(f.name)
            fv = _safe_dc_field(tmpl, f.name, _dc_m)
            if fv is _dc_m:
                continue
            d = _tree_primary_dtype(fv, seen)
            if d is not None:
                return d
        try:
            extra_d = object.__getattribute__(tmpl, "__dict__")
        except AttributeError:
            extra_d = None
        if isinstance(extra_d, dict):
            for ek, ev in extra_d.items():
                if ek in dc_field_names:
                    continue
                d = _tree_primary_dtype(ev, seen)
                if d is not None:
                    return d
        for cls_mro in _safe_mro(tmpl):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in dc_field_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(tmpl, type(tmpl))
                    except AttributeError:
                        continue
                    d = _tree_primary_dtype(sv, seen)
                    if d is not None:
                        return d
    if _is_plain_record_obj(tmpl) or _is_custom_attr_obj(tmpl):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        try:
            extra_d2 = object.__getattribute__(tmpl, "__dict__")
        except AttributeError:
            extra_d2 = None
        if isinstance(extra_d2, dict):
            for _ek, ev in extra_d2.items():
                d = _tree_primary_dtype(ev, seen)
                if d is not None:
                    return d
        for cls_mro in _safe_mro(tmpl):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__"):
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(tmpl, type(tmpl))
                    except AttributeError:
                        continue
                    d = _tree_primary_dtype(sv, seen)
                    if d is not None:
                        return d
    return None


def _canonicalize_module_inputs(m: nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> tuple[Any, bool]:
    try:
        sig = inspect.signature(m.forward)
        var_pos_names = {p.name for p in sig.parameters.values() if p.kind == inspect.Parameter.VAR_POSITIONAL}
        var_kw_names = {p.name for p in sig.parameters.values() if p.kind == inspect.Parameter.VAR_KEYWORD}
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if all(not bound.arguments.get(vn) for vn in var_pos_names) and all(
            not bound.arguments.get(vk) for vk in var_kw_names
        ):
            cleaned = {
                k: v for k, v in bound.arguments.items() if k not in var_pos_names and k not in var_kw_names
            }
            return _to_cpu_detached_tree(cleaned), False
    except Exception:
        pass
    return _to_cpu_detached_tree({"args": args, "kwargs": dict(kwargs)}), True


def _iter_named_modules_static(root: nn.Module) -> list[tuple[str, nn.Module]]:
    """Traverse module hierarchy statically via raw `__dict__['_modules']` (immune to overridden `named_modules()`)."""
    out: list[tuple[str, nn.Module]] = []
    seen_mods: set[int] = set()

    def _walk(cur: nn.Module, prefix: str) -> None:
        cid = id(cur)
        if cid in seen_mods:
            return
        seen_mods.add(cid)
        out.append((prefix, cur))
        try:
            cd = object.__getattribute__(cur, "__dict__")
            sub_map = cd.get("_modules") if isinstance(cd, dict) else None
        except Exception:
            sub_map = None
        if isinstance(sub_map, dict):
            for name, sub in _static_dict_items(sub_map):
                if isinstance(sub, nn.Module):
                    sub_prefix = f"{prefix}.{name}" if prefix else str(name)
                    _walk(sub, sub_prefix)

    _walk(root, "")
    return out


def _run_hooked_capture(
    mod: nn.Module,
    inp: Any,
    *,
    dev_obj: torch.device,
    max_modules: int,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    handles: list[Any] = []
    idx_box = [0]
    pending_in: dict[tuple[int, bool, str], list[Any]] = {}
    pre_occ_counts: dict[tuple[bool, str], int] = {}

    named_mods = _iter_named_modules_static(mod)
    child_mods = [(nm, sub) for nm, sub in named_mods if nm]
    root_mods = [(nm, sub) for nm, sub in named_mods if not nm]
    if max_modules <= 0:
        ordered_mods: list[tuple[str, nn.Module]] = []
    elif len(child_mods) + len(root_mods) <= max_modules:
        ordered_mods = child_mods + root_mods
    elif max_modules == 1:
        ordered_mods = root_mods[:1] if root_mods else child_mods[:1]
    else:
        root_take = root_mods[:1]
        ordered_mods = child_mods[: max_modules - len(root_take)] + root_take
    hooked_child_count = sum(1 for nm, _ in ordered_mods if nm)
    capture_meta: dict[str, Any] = {
        "total_modules": len(child_mods) + len(root_mods),
        "total_child_modules": len(child_mods),
        "hooked_modules": len(ordered_mods),
        "hooked_child_modules": hooked_child_count,
        "omitted_child_modules": max(0, len(child_mods) - hooked_child_count),
        "truncated": bool((len(child_mods) + len(root_mods)) > len(ordered_mods)),
    }
    try:
        for name, sub in ordered_mods:
            is_root_m = (name == "")
            m_label = "<root>" if is_root_m else name

            def _make_hooks(m_name: str, m_cls: str, m_is_root: bool):
                occ_key = (m_is_root, m_name)

                def _pre_kw(m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    p_occ = pre_occ_counts.get(occ_key, 0)
                    pre_occ_counts[occ_key] = p_occ + 1
                    in_s, in_raw = _canonicalize_module_inputs(m, args, kwargs)
                    pending_in.setdefault((id(m), m_is_root, m_name), []).append(
                        (
                            p_occ,
                            in_s,
                            in_raw,
                            _to_cpu_detached_tree((args, dict(kwargs))),
                            True,
                        )
                    )

                def _pre_legacy(m: nn.Module, args: tuple[Any, ...]) -> None:
                    p_occ = pre_occ_counts.get(occ_key, 0)
                    pre_occ_counts[occ_key] = p_occ + 1
                    in_s, in_raw = _canonicalize_module_inputs(m, args, {})
                    pending_in.setdefault((id(m), m_is_root, m_name), []).append(
                        (
                            p_occ,
                            in_s,
                            in_raw,
                            _to_cpu_detached_tree((args, {})),
                            False,
                        )
                    )

                def _post_kw(m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
                    q = pending_in.get((id(m), m_is_root, m_name))
                    if q:
                        p_occ, in_snap, in_is_raw, raw_in_snap, kw_cap = q.pop()
                    else:
                        p_occ = -1
                        in_snap, in_is_raw = _canonicalize_module_inputs(m, args, kwargs)
                        raw_in_snap = _to_cpu_detached_tree((args, dict(kwargs)))
                        kw_cap = True
                    records.append(
                        {
                            "order": idx_box[0],
                            "pre_occ_idx": p_occ,
                            "path": m_name,
                            "is_root": m_is_root,
                            "module_type": m_cls,
                            "kwargs_captured": bool(kw_cap),
                            "in_is_raw": bool(in_is_raw),
                            "in_cpu": in_snap,
                            "raw_in_cpu": raw_in_snap,
                            "out_cpu": _to_cpu_detached_tree(output),
                        }
                    )
                    idx_box[0] += 1

                def _post_legacy(m: nn.Module, args: tuple[Any, ...], output: Any) -> None:
                    q = pending_in.get((id(m), m_is_root, m_name))
                    if q:
                        p_occ, in_snap, in_is_raw, raw_in_snap, kw_cap = q.pop()
                    else:
                        p_occ = -1
                        in_snap, in_is_raw = _canonicalize_module_inputs(m, args, {})
                        raw_in_snap = (_to_cpu_detached_tree(args), {})
                        kw_cap = False
                    records.append(
                        {
                            "order": idx_box[0],
                            "pre_occ_idx": p_occ,
                            "path": m_name,
                            "is_root": m_is_root,
                            "module_type": m_cls,
                            "kwargs_captured": False,
                            "in_is_raw": bool(in_is_raw),
                            "in_cpu": in_snap,
                            "raw_in_cpu": raw_in_snap,
                            "out_cpu": _to_cpu_detached_tree(output),
                        }
                    )
                    idx_box[0] += 1

                return _pre_kw, _pre_legacy, _post_kw, _post_legacy

            pre_kw, pre_leg, post_kw, post_leg = _make_hooks(m_label, type(sub).__name__, is_root_m)
            try:
                h_pre = sub.register_forward_pre_hook(pre_kw, with_kwargs=True)
                try:
                    h_post = sub.register_forward_hook(post_kw, with_kwargs=True)
                except TypeError:
                    h_pre.remove()
                    raise
                handles.append(h_pre)
                handles.append(h_post)
            except TypeError:
                handles.append(sub.register_forward_pre_hook(pre_leg))
                handles.append(sub.register_forward_hook(post_leg))

        with torch.no_grad():
            out = _call_model_with_example(mod, inp)
        _sync_device(dev_obj)
        return _to_cpu_detached_tree(out), records, capture_meta
    finally:
        for h in handles:
            h.remove()


def _compare_layer_traces(
    ref_recs: Sequence[Mapping[str, Any]],
    cand_recs: Sequence[Mapping[str, Any]],
    *,
    rtol: float,
    atol: float,
) -> tuple[list[dict[str, Any]], str]:
    def _rec_is_root(rec: Mapping[str, Any]) -> bool:
        if "is_root" in rec:
            return bool(rec["is_root"])
        return str(rec["path"]) == "<root>"

    ref_by_path: dict[tuple[bool, str], list[Mapping[str, Any]]] = {}
    cand_by_path: dict[tuple[bool, str], list[Mapping[str, Any]]] = {}
    for r in ref_recs:
        ref_by_path.setdefault((_rec_is_root(r), str(r["path"])), []).append(r)
    for c in cand_recs:
        cand_by_path.setdefault((_rec_is_root(c), str(c["path"])), []).append(c)

    non_root_ref = {pk for pk in ref_by_path if not pk[0]}
    non_root_cand = {pk for pk in cand_by_path if not pk[0]}
    shared_non_root = [
        pk
        for c in cand_recs
        for pk in [(_rec_is_root(c), str(c["path"]))]
        if (not pk[0]) and pk in ref_by_path
    ]
    both_root_only = (
        (not non_root_ref)
        and (not non_root_cand)
        and ((True, "<root>") in ref_by_path)
        and ((True, "<root>") in cand_by_path)
    )
    seen_pairs: dict[tuple[bool, str], int] = {}
    pairs: list[tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, str, int, str, float]] = []

    if shared_non_root or both_root_only:
        mode = "matched_module_path"
        for c in cand_recs:
            pk = (_rec_is_root(c), str(c["path"]))
            p = pk[1]
            occ = seen_pairs.get(pk, 0)
            seen_pairs[pk] = occ + 1
            if pk not in ref_by_path:
                n_cand_p = len(cand_by_path[pk])
                label = p if n_cand_p == 1 else f"{p}#{occ}"
                pairs.append((None, c, label, occ, "cand_only_module", float(c["order"])))
                continue
            n_ref_p = len(ref_by_path[pk])
            n_cand_p = len(cand_by_path[pk])
            label = p if (n_ref_p == 1 and n_cand_p == 1) else f"{p}#{occ}"
            if occ < n_ref_p:
                pairs.append((ref_by_path[pk][occ], c, label, occ, "paired", float(c["order"])))
            else:
                pairs.append((None, c, label, occ, "extra_cand_call", float(c["order"])))
        for pk, r_list in ref_by_path.items():
            p = pk[1]
            if pk not in cand_by_path:
                for occ, r_item in enumerate(r_list):
                    label = p if len(r_list) == 1 else f"{p}#{occ}"
                    pairs.append((r_item, None, label, occ, "ref_only_module", float(r_item["order"]) + 0.5))
                continue
            n_seen = seen_pairs.get(pk, 0)
            if n_seen < len(r_list):
                for occ in range(n_seen, len(r_list)):
                    label = f"{p}#{occ}"
                    pairs.append((r_list[occ], None, label, occ, "missing_cand_call", float(r_list[occ]["order"]) + 0.5))
        pairs.sort(key=lambda item: item[5])
    elif (
        len(ref_recs) == len(cand_recs)
        and len(ref_recs) > 0
        and all(_rec_is_root(r) == _rec_is_root(c) for r, c in zip(ref_recs, cand_recs))
    ):
        mode = "ordered_structural_alignment"
        for idx_o, (r, c) in enumerate(zip(ref_recs, cand_recs)):
            label = f"{c['path']}~{r['path']}" if c["path"] != r["path"] else str(c["path"])
            pairs.append((r, c, label, 0, "paired", float(c["order"])))
    else:
        return [], "unaligned_refactored_architecture"

    rows: list[dict[str, Any]] = []
    for r_rec, c_rec, label, occ_idx, pair_kind, _sort_ord in pairs:
        if pair_kind != "paired" or r_rec is None or c_rec is None:
            src_rec = c_rec if c_rec is not None else r_rec
            assert src_rec is not None
            rows.append(
                {
                    "order": int(src_rec["order"]),
                    "occ_idx": occ_idx,
                    "path": str(src_rec["path"]),
                    "is_root": _rec_is_root(src_rec),
                    "label": label,
                    "call_count_mismatch": True,
                    "mismatch_kind": pair_kind,
                    "module_type_ref": str(r_rec["module_type"]) if r_rec is not None else None,
                    "module_type_cand": str(c_rec["module_type"]) if c_rec is not None else None,
                    "incoming_passed": True,
                    "incoming_max_abs_diff": 0.0,
                    "incoming_norm_violation": 0.0,
                    "output_passed": False,
                    "output_max_abs_diff": None,
                    "output_max_rel_diff": None,
                    "output_norm_violation": float("inf"),
                    "delta_norm_violation": None,
                    "amplification_ratio": None,
                    "nan_count": 0,
                    "inf_count": 0,
                    "worst_index": None,
                    "ref_value": None,
                    "cand_value": None,
                    "_ref_out_cpu": r_rec["out_cpu"] if r_rec is not None else _NO_REF_ACT,
                }
            )
            continue

        r_in_cmp = r_rec["in_cpu"]
        c_in_cmp = c_rec["in_cpu"]

        def _is_raw_ak_dict(d: Any) -> bool:
            return (
                isinstance(d, dict)
                and set(d.keys()) == {"args", "kwargs"}
                and isinstance(d["args"], tuple)
                and isinstance(d["kwargs"], dict)
            )

        def _align_raw_with_canon(raw_ak: dict[str, Any], canon_d: dict[str, Any]) -> tuple[Any, Any]:
            pos_args = tuple(raw_ak["args"])
            kw_d = dict(raw_ak["kwargs"])
            if len(pos_args) + len(kw_d) != len(canon_d):
                return raw_ak, canon_d
            shared_keys = [k for k in canon_d.keys() if k in kw_d]
            unmatched_canon_keys = [k for k in canon_d.keys() if k not in kw_d]
            unmatched_kw_keys = [k for k in kw_d.keys() if k not in canon_d]
            if shared_keys and not unmatched_kw_keys and len(pos_args) == len(unmatched_canon_keys):
                raw_aligned: dict[str, Any] = {}
                for k, pv in zip(unmatched_canon_keys, pos_args):
                    raw_aligned[k] = pv
                for k in shared_keys:
                    raw_aligned[k] = kw_d[k]
                return raw_aligned, canon_d
            if shared_keys:
                raw_ordered = [kw_d[k] for k in shared_keys] + list(pos_args) + [kw_d[k] for k in unmatched_kw_keys]
                canon_ordered = [canon_d[k] for k in shared_keys] + [canon_d[k] for k in unmatched_canon_keys]
                return raw_ordered, canon_ordered
            return list(pos_args) + list(kw_d.values()), list(canon_d.values())

        def _raw_call_shapes_match(r_rp: Any, c_rp: Any) -> bool:
            return bool(
                isinstance(r_rp, tuple)
                and len(r_rp) == 2
                and isinstance(c_rp, tuple)
                and len(c_rp) == 2
                and isinstance(r_rp[0], tuple)
                and isinstance(c_rp[0], tuple)
                and isinstance(r_rp[1], dict)
                and isinstance(c_rp[1], dict)
                and len(r_rp[0]) == len(c_rp[0])
                and set(r_rp[1].keys()) == set(c_rp[1].keys())
            )

        def _align_renamed_param_lists(r_rem_l: list[Any], c_rem_l: list[Any]) -> tuple[list[Any], list[Any]]:
            m_p = len(r_rem_l)
            if m_p != len(c_rem_l) or m_p <= 1 or m_p > 32:
                return r_rem_l, c_rem_l
            pos_agg = _aggregate_witnesses(_collect_tree_witnesses(r_rem_l, c_rem_l, path="in", rtol=rtol, atol=atol))
            if pos_agg["passed"]:
                return r_rem_l, c_rem_l
            adj_p: list[list[int]] = [[] for _ in range(m_p)]
            for i_p in range(m_p):
                cand_edges: list[tuple[int, float, int]] = []
                for j_p in range(m_p):
                    agg_ij = _aggregate_witnesses(
                        _collect_tree_witnesses(r_rem_l[i_p], c_rem_l[j_p], path="in", rtol=rtol, atol=atol)
                    )
                    if agg_ij["passed"]:
                        ex_ij = 0 if _trees_bit_exact_equal(r_rem_l[i_p], c_rem_l[j_p], ignore_float_dtype=True) else 1
                        nv_ij = float(agg_ij["max_norm_violation"]) if agg_ij["max_norm_violation"] is not None else 0.0
                        cand_edges.append((ex_ij, nv_ij, j_p))
                cand_edges.sort()
                adj_p[i_p] = [j_p for _, _, j_p in cand_edges]
                if not adj_p[i_p]:
                    return r_rem_l, c_rem_l
            m_u2v = [-1] * m_p
            m_v2u = [-1] * m_p
            for u0 in range(m_p):
                par_p: dict[int, tuple[int, int]] = {}
                q_p: collections.deque[int] = collections.deque([u0])
                vis_p: set[int] = {u0}
                fu = -1
                fv = -1
                while q_p and fv == -1:
                    cu_p = q_p.popleft()
                    for v_p in adj_p[cu_p]:
                        nu_p = m_v2u[v_p]
                        if nu_p == -1:
                            fu, fv = cu_p, v_p
                            break
                        if nu_p not in vis_p:
                            vis_p.add(nu_p)
                            par_p[nu_p] = (cu_p, v_p)
                            q_p.append(nu_p)
                if fv == -1:
                    return r_rem_l, c_rem_l
                cu_p, cv_p = fu, fv
                while True:
                    m_u2v[cu_p] = cv_p
                    m_v2u[cv_p] = cu_p
                    if cu_p == u0:
                        break
                    cu_p, cv_p = par_p[cu_p]
            return r_rem_l, [c_rem_l[m_u2v[i_p]] for i_p in range(m_p)]

        r_raw_pair_in = r_rec.get("raw_in_cpu")
        c_raw_pair_in = c_rec.get("raw_in_cpu")
        r_is_raw = bool(r_rec.get("in_is_raw", False)) and _is_raw_ak_dict(r_in_cmp)
        c_is_raw = bool(c_rec.get("in_is_raw", False)) and _is_raw_ak_dict(c_in_cmp)
        renamed_in_aligned = False
        if r_is_raw and c_is_raw:
            if len(r_in_cmp["args"]) != len(c_in_cmp["args"]) or set(r_in_cmp["kwargs"].keys()) != set(c_in_cmp["kwargs"].keys()):
                r_kw = r_in_cmp["kwargs"]
                c_kw = c_in_cmp["kwargs"]
                shared_k = sorted(set(r_kw.keys()) & set(c_kw.keys()), key=str)
                r_rem = list(r_in_cmp["args"]) + [r_kw[k] for k in r_kw if k not in shared_k]
                c_rem = list(c_in_cmp["args"]) + [c_kw[k] for k in c_kw if k not in shared_k]
                if len(r_rem) == len(c_rem):
                    r_rem, c_rem = _align_renamed_param_lists(r_rem, c_rem)
                    r_in_cmp = [r_kw[k] for k in shared_k] + r_rem
                    c_in_cmp = [c_kw[k] for k in shared_k] + c_rem
                    renamed_in_aligned = True
        elif r_is_raw and isinstance(c_in_cmp, dict):
            if len(r_in_cmp["args"]) + len(r_in_cmp["kwargs"]) != len(c_in_cmp) and _raw_call_shapes_match(r_raw_pair_in, c_raw_pair_in):
                r_in_cmp = r_raw_pair_in
                c_in_cmp = c_raw_pair_in
            else:
                r_in_cmp, c_in_cmp = _align_raw_with_canon(r_in_cmp, c_in_cmp)
        elif isinstance(r_in_cmp, dict) and c_is_raw:
            if len(c_in_cmp["args"]) + len(c_in_cmp["kwargs"]) != len(r_in_cmp) and _raw_call_shapes_match(r_raw_pair_in, c_raw_pair_in):
                r_in_cmp = r_raw_pair_in
                c_in_cmp = c_raw_pair_in
            else:
                c_in_cmp, r_in_cmp = _align_raw_with_canon(c_in_cmp, r_in_cmp)
        elif (
            isinstance(r_in_cmp, dict)
            and isinstance(c_in_cmp, dict)
            and (not r_is_raw)
            and (not c_is_raw)
            and list(r_in_cmp.keys()) != list(c_in_cmp.keys())
        ):
            # When canonical signatures differ in arity (e.g. extra default parameter `forward(x, y=1)` vs `forward(x)`),
            # parameter naming, or parameter order, prefer comparing raw call `(args, kwargs)` whenever call shapes match
            # so identical upstream calls never trigger a false incoming-activation mismatch.
            if _raw_call_shapes_match(r_raw_pair_in, c_raw_pair_in):
                r_in_cmp = r_raw_pair_in
                c_in_cmp = c_raw_pair_in
            elif len(r_in_cmp) == len(c_in_cmp) and set(r_in_cmp.keys()) != set(c_in_cmp.keys()):
                shared_k = [k for k in r_in_cmp.keys() if k in c_in_cmp]
                r_rem_d = [v for k, v in r_in_cmp.items() if k not in shared_k]
                c_rem_d = [v for k, v in c_in_cmp.items() if k not in shared_k]
                r_rem_d, c_rem_d = _align_renamed_param_lists(r_rem_d, c_rem_d)
                r_in_cmp = [r_in_cmp[k] for k in shared_k] + r_rem_d
                c_in_cmp = [c_in_cmp[k] for k in shared_k] + c_rem_d
                renamed_in_aligned = True
        in_agg = _aggregate_witnesses(_collect_tree_witnesses(r_in_cmp, c_in_cmp, path="in", rtol=rtol, atol=atol))
        out_agg = _aggregate_witnesses(_collect_tree_witnesses(r_rec["out_cpu"], c_rec["out_cpu"], path="out", rtol=rtol, atol=atol))
        in_inf = in_agg["max_norm_violation"] == float("inf")
        out_inf = out_agg["max_norm_violation"] == float("inf")
        if in_inf:
            delta_nv: float | None = None
            amp_ratio: float | None = None
        elif out_inf:
            delta_nv = float("inf")
            amp_ratio = float("inf")
        else:
            in_nv = float(in_agg["max_norm_violation"])
            out_nv = float(out_agg["max_norm_violation"])
            delta_nv = out_nv - in_nv
            if in_nv > 0.0:
                amp_ratio = out_nv / in_nv
                if not math.isfinite(amp_ratio):
                    amp_ratio = float("inf")
            elif out_nv > 0.0:
                amp_ratio = float("inf")
            else:
                amp_ratio = 1.0
        w_out = out_agg.get("worst_witness") or {}

        def _same_alias_topology(tree_a: Any, tree_b: Any) -> bool:
            """Verify identical object/storage sharing bijection across two bit-exact input trees (catches `layer(t, t)` vs `layer(t, t.clone())` and `layer(t, y=t)` vs `layer(t, y=t.clone())`)."""
            id_a_to_b: dict[int, int] = {}
            id_b_to_a: dict[int, int] = {}
            st_a_to_b: dict[Any, Any] = {}
            st_b_to_a: dict[Any, Any] = {}
            visited_at: set[tuple[int, int]] = set()

            def _bind_id(ida: int, idb: int) -> bool:
                prev_b = id_a_to_b.get(ida)
                if prev_b is not None and prev_b != idb:
                    return False
                prev_a = id_b_to_a.get(idb)
                if prev_a is not None and prev_a != ida:
                    return False
                id_a_to_b[ida] = idb
                id_b_to_a[idb] = ida
                return True

            def _walk_at(a: Any, b: Any) -> bool:
                if torch.is_tensor(a) and torch.is_tensor(b):
                    if not _bind_id(id(a), id(b)):
                        return False
                    if a.layout != b.layout:
                        return False
                    if a.layout == torch.strided:
                        if (
                            tuple(a.stride()) != tuple(b.stride())
                            or int(a.storage_offset()) != int(b.storage_offset())
                            or bool(a.is_conj()) != bool(b.is_conj())
                            or bool(a.is_neg()) != bool(b.is_neg())
                        ):
                            return False
                        if not getattr(a, "is_quantized", False) and not getattr(b, "is_quantized", False):
                            sa = _storage_identity_key(a)
                            sb = _storage_identity_key(b)
                            if sa is not None and sb is not None:
                                pb = st_a_to_b.get(sa)
                                if pb is not None and pb != sb:
                                    return False
                                pa = st_b_to_a.get(sb)
                                if pa is not None and pa != sa:
                                    return False
                                st_a_to_b[sa] = sb
                                st_b_to_a[sb] = sa
                    return True
                if type(a) is not type(b):
                    return False
                if a is None or _type_is_any(a, (bool, int, float, complex, str, bytes)):
                    return True
                np_m_at = sys.modules.get("numpy")
                if np_m_at is not None and isinstance(a, np_m_at.ndarray):
                    if not _bind_id(id(a), id(b)):
                        return False
                    if (
                        a.shape != b.shape
                        or a.dtype != b.dtype
                        or a.strides != b.strides
                        or bool(a.flags.writeable) != bool(b.flags.writeable)
                    ):
                        return False
                    if not a.dtype.hasobject:
                        nsa, off_a = _numpy_storage_key_and_offset(a, np_m_at)
                        nsb, off_b = _numpy_storage_key_and_offset(b, np_m_at)
                        if off_a != off_b:
                            return False
                        if nsa is not None and nsb is not None:
                            pb = st_a_to_b.get(nsa)
                            if pb is not None and pb != nsb:
                                return False
                            pa = st_b_to_a.get(nsb)
                            if pa is not None and pa != nsa:
                                return False
                            st_a_to_b[nsa] = nsb
                            st_b_to_a[nsb] = nsa
                    pk_np = (id(a), id(b))
                    if pk_np in visited_at:
                        return True
                    visited_at.add(pk_np)
                    if a.dtype.hasobject:
                        return all(_walk_at(x, y) for x, y in zip(a.flat, b.flat))
                    return True
                if np_m_at is not None and isinstance(a, np_m_at.void):
                    if not _bind_id(id(a), id(b)):
                        return False
                    if a.dtype != b.dtype:
                        return False
                    pk_vd = (id(a), id(b))
                    if pk_vd in visited_at:
                        return True
                    visited_at.add(pk_vd)
                    if a.dtype.names:
                        return all(_walk_at(a[fn], b[fn]) for fn in a.dtype.names)
                    return True
                if isinstance(a, (tuple, list, dict, set, frozenset, collections.deque, bytearray)):
                    if not _bind_id(id(a), id(b)):
                        return False
                pk = (id(a), id(b))
                if pk in visited_at:
                    return True
                visited_at.add(pk)
                def _walk_extra_at(oa: Any, ob: Any, skip_names: frozenset[str] = frozenset()) -> bool:
                    try:
                        da = object.__getattribute__(oa, "__dict__")
                        db = object.__getattribute__(ob, "__dict__")
                    except AttributeError:
                        da, db = None, None
                    if isinstance(da, dict) and isinstance(db, dict):
                        ea_k = {k for k in da if k not in skip_names}
                        eb_k = {k for k in db if k not in skip_names}
                        if ea_k != eb_k:
                            return False
                        if not all(_walk_at(da[k], db[k]) for k in ea_k):
                            return False
                    _m_sl = object()
                    seen_sl_descs: set[int] = set()
                    for cls_mro in _safe_mro(oa):
                        mro_d = _safe_cls_dict(cls_mro)
                        slots = mro_d.get("__slots__", ())
                        if isinstance(slots, str):
                            slots = (slots,)
                        for sname in slots:
                            if sname in ("__dict__", "__weakref__") or sname in skip_names:
                                continue
                            desc = mro_d.get(sname)
                            if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_sl_descs:
                                seen_sl_descs.add(id(desc))
                                try:
                                    sa_v = desc.__get__(oa, type(oa))
                                except AttributeError:
                                    sa_v = _m_sl
                                try:
                                    sb_v = desc.__get__(ob, type(ob))
                                except AttributeError:
                                    sb_v = _m_sl
                                if (sa_v is _m_sl) != (sb_v is _m_sl):
                                    return False
                                if sa_v is not _m_sl and not _walk_at(sa_v, sb_v):
                                    return False
                    return True

                if isinstance(a, (tuple, list, collections.deque)):
                    if len(a) != len(b) or not all(_walk_at(x, y) for x, y in zip(a, b)):
                        return False
                    return True if _type_is_any(a, (tuple, list, collections.deque)) else _walk_extra_at(a, b)
                if isinstance(a, (set, frozenset)):
                    if len(a) != len(b):
                        return False
                    b_el_list = list(b)
                    used_s = [False] * len(b_el_list)
                    for ea in a:
                        hit_s = False
                        for si, eb in enumerate(b_el_list):
                            if not used_s[si] and _trees_bit_exact_equal(ea, eb, ignore_float_dtype=True):
                                snap_ab = dict(id_a_to_b)
                                snap_ba = dict(id_b_to_a)
                                snap_sab = dict(st_a_to_b)
                                snap_sba = dict(st_b_to_a)
                                snap_vis = set(visited_at)
                                if _walk_at(ea, eb):
                                    used_s[si] = True
                                    hit_s = True
                                    break
                                id_a_to_b.clear()
                                id_a_to_b.update(snap_ab)
                                id_b_to_a.clear()
                                id_b_to_a.update(snap_ba)
                                st_a_to_b.clear()
                                st_a_to_b.update(snap_sab)
                                st_b_to_a.clear()
                                st_b_to_a.update(snap_sba)
                                visited_at.clear()
                                visited_at.update(snap_vis)
                        if not hit_s:
                            return False
                    return True if _type_is_any(a, (set, frozenset)) else _walk_extra_at(a, b)
                if isinstance(a, dict):
                    if len(a) != len(b):
                        return False
                    extra_ok_d = True if type(a) is dict else _walk_extra_at(a, b)
                    if not extra_ok_d:
                        return False
                    if isinstance(a, collections.OrderedDict):
                        return all(_walk_at(ka, kb) and _walk_at(va, vb) for (ka, va), (kb, vb) in zip(a.items(), b.items()))
                    try:
                        if set(a.keys()) == set(b.keys()):
                            b_kmap_at = {kb: kb for kb in b.keys()}
                            return all(_walk_at(k, b_kmap_at[k]) and _walk_at(a[k], b[k]) for k in a)
                    except Exception:
                        pass
                    b_items_at = list(b.items())
                    used_at = [False] * len(b_items_at)
                    for ka, va in a.items():
                        hit_at = False
                        for bi_at, (kb, vb) in enumerate(b_items_at):
                            if not used_at[bi_at] and _trees_bit_exact_equal(ka, kb, ignore_float_dtype=True):
                                snap_ab = dict(id_a_to_b)
                                snap_ba = dict(id_b_to_a)
                                snap_sab = dict(st_a_to_b)
                                snap_sba = dict(st_b_to_a)
                                snap_vis = set(visited_at)
                                if _walk_at(ka, kb) and _walk_at(va, vb):
                                    used_at[bi_at] = True
                                    hit_at = True
                                    break
                                id_a_to_b.clear()
                                id_a_to_b.update(snap_ab)
                                id_b_to_a.clear()
                                id_b_to_a.update(snap_ba)
                                st_a_to_b.clear()
                                st_a_to_b.update(snap_sab)
                                st_b_to_a.clear()
                                st_b_to_a.update(snap_sba)
                                visited_at.clear()
                                visited_at.update(snap_vis)
                        if not hit_at:
                            return False
                    return True
                if dataclasses.is_dataclass(a) and not isinstance(a, type):
                    if not _bind_id(id(a), id(b)):
                        return False
                    _m_at = object()
                    dc_fnames_at: set[str] = set()
                    for f_at in dataclasses.fields(type(a)):
                        dc_fnames_at.add(f_at.name)
                        fa_v = _safe_dc_field(a, f_at.name, _m_at)
                        fb_v = _safe_dc_field(b, f_at.name, _m_at)
                        if (fa_v is _m_at) != (fb_v is _m_at):
                            return False
                        if fa_v is not _m_at and not _walk_at(fa_v, fb_v):
                            return False
                    return _walk_extra_at(a, b, frozenset(dc_fnames_at))
                if _is_plain_record_obj(a) or _is_custom_attr_obj(a):
                    if not _bind_id(id(a), id(b)):
                        return False
                    return _walk_extra_at(a, b)
                return True

            return _walk_at(tree_a, tree_b)

        kwargs_cap = bool(r_rec.get("kwargs_captured", True) and c_rec.get("kwargs_captured", True))
        if not kwargs_cap:
            delta_nv = None
            amp_ratio = None
        in_exact_cmp_a = r_in_cmp if renamed_in_aligned else r_rec["raw_in_cpu"]
        in_exact_cmp_b = c_in_cmp if renamed_in_aligned else c_rec["raw_in_cpu"]
        in_exact_match = bool(
            kwargs_cap
            and in_agg["passed"]
            and in_agg["max_norm_violation"] == 0.0
            and in_agg["max_abs_diff"] == 0.0
            and int(in_agg["nonfinite_mismatch_count"]) == 0
            and _trees_bit_exact_equal(in_exact_cmp_a, in_exact_cmp_b, ignore_float_dtype=True)
            and _same_alias_topology(in_exact_cmp_a, in_exact_cmp_b)
        )
        out_exact_match = bool(
            out_agg["passed"]
            and out_agg["max_norm_violation"] == 0.0
            and out_agg["max_abs_diff"] == 0.0
            and int(out_agg["nonfinite_mismatch_count"]) == 0
            and _trees_bit_exact_equal(r_rec["out_cpu"], c_rec["out_cpu"], ignore_float_dtype=True)
            and _same_alias_topology(r_rec["out_cpu"], c_rec["out_cpu"])
        )
        rows.append(
            {
                "order": int(c_rec["order"]),
                "occ_idx": occ_idx,
                "pre_occ_idx": int(c_rec.get("pre_occ_idx", occ_idx)),
                "ref_pre_occ_idx": int(r_rec.get("pre_occ_idx", occ_idx)),
                "path": str(c_rec["path"]),
                "is_root": _rec_is_root(c_rec),
                "label": label,
                "call_count_mismatch": False,
                "module_type_ref": str(r_rec["module_type"]),
                "module_type_cand": str(c_rec["module_type"]),
                "kwargs_captured": kwargs_cap,
                "incoming_passed": bool(kwargs_cap and in_agg["passed"]),
                "incoming_exact_match": in_exact_match,
                "output_exact_match": out_exact_match,
                "incoming_max_abs_diff": in_agg["max_abs_diff"],
                "incoming_norm_violation": in_agg["max_norm_violation"],
                "output_passed": bool(out_agg["passed"]),
                "output_max_abs_diff": out_agg["max_abs_diff"],
                "output_max_rel_diff": out_agg["max_rel_diff"],
                "output_norm_violation": out_agg["max_norm_violation"],
                "delta_norm_violation": delta_nv,
                "amplification_ratio": amp_ratio,
                "nan_count": int(out_agg["nan_count"]),
                "inf_count": int(out_agg["inf_count"]),
                "worst_index": w_out.get("worst_index"),
                "ref_value": w_out.get("ref_value"),
                "cand_value": w_out.get("cand_value"),
                "_ref_out_cpu": r_rec["out_cpu"],
                "_ref_raw_in_cpu": r_rec.get("raw_in_cpu", _NO_REF_ACT),
            }
        )
    return rows, mode


_NO_REF_ACT = object()


def _run_causal_substitution_probe(
    make_fresh_cand: Callable[[], nn.Module],
    make_fresh_inp: Callable[[], Any],
    ref_out_cpu: Any,
    target_path: str,
    target_occ_idx: int,
    ref_activation_cpu: Any,
    *,
    dev_obj: torch.device,
    dev_idx: int,
    seed: int,
    orig_abs_diff: float | None,
    orig_norm_violation: float,
    orig_nonfinite_mismatch_count: int = 0,
    orig_n_fail_finite: int = 0,
    rtol: float,
    atol: float,
    ref_raw_in_cpu: Any = _NO_REF_ACT,
    incoming_exact_match: bool = True,
    target_pre_occ_idx: int | None = None,
    target_is_root: bool = False,
    make_fresh_ref: Callable[[], nn.Module] | None = None,
    make_fresh_ref_inp: Callable[[], Any] | None = None,
    ref_pre_occ_idx: int | None = None,
) -> dict[str, Any] | None:
    if ref_activation_cpu is _NO_REF_ACT:
        return None
    eff_pre_occ = target_occ_idx if (target_pre_occ_idx is None or int(target_pre_occ_idx) < 0) else int(target_pre_occ_idx)
    eff_ref_pre_occ = eff_pre_occ if (ref_pre_occ_idx is None or int(ref_pre_occ_idx) < 0) else int(ref_pre_occ_idx)

    def _tree_all_fp32(val: Any) -> bool:
        seen_flt = [False]
        seen_ids: set[int] = set()
        np_mod = sys.modules.get("numpy")

        def _walk_extra(obj_x: Any, skip_names: set[str] | None = None) -> bool:
            try:
                extra_d = object.__getattribute__(obj_x, "__dict__")
            except AttributeError:
                extra_d = None
            if isinstance(extra_d, dict):
                for ek, ev in extra_d.items():
                    if skip_names and ek in skip_names:
                        continue
                    if not _walk(ev):
                        return False
            for cls_mro in _safe_mro(obj_x):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__") or (skip_names and sname in skip_names):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            sv = desc.__get__(obj_x, type(obj_x))
                        except AttributeError:
                            continue
                        if not _walk(sv):
                            return False
            return True

        def _walk(x: Any) -> bool:
            if torch.is_tensor(x):
                if getattr(x, "is_quantized", False):
                    seen_flt[0] = True
                    return False
                if x.is_floating_point():
                    seen_flt[0] = True
                    return x.dtype == torch.float32
                if x.is_complex():
                    seen_flt[0] = True
                    return x.dtype == torch.complex64
                return True
            if isinstance(x, (float, complex)):
                # Python float/complex leaves are IEEE FP64, not FP32.
                return False
            if np_mod is not None and isinstance(x, np_mod.ndarray):
                if x.dtype.names:
                    xid = id(x)
                    if xid in seen_ids:
                        return True
                    seen_ids.add(xid)
                    return all(_walk(x[fn_f]) for fn_f in x.dtype.names)
                if np_mod.issubdtype(x.dtype, np_mod.floating):
                    seen_flt[0] = True
                    return bool(x.dtype == np_mod.float32)
                if np_mod.issubdtype(x.dtype, np_mod.complexfloating):
                    seen_flt[0] = True
                    return bool(x.dtype == np_mod.complex64)
                if x.dtype.hasobject:
                    xid = id(x)
                    if xid in seen_ids:
                        return True
                    seen_ids.add(xid)
                    return all(_walk(e) for e in x.flat)
                return bool(x.dtype.kind in ("i", "u", "b", "S", "U"))
            if np_mod is not None and isinstance(x, np_mod.generic):
                if isinstance(x, np_mod.void) and x.dtype.names:
                    xid = id(x)
                    if xid in seen_ids:
                        return True
                    seen_ids.add(xid)
                    return all(_walk(x[fn_f]) for fn_f in x.dtype.names)
                if np_mod.issubdtype(x.dtype, np_mod.floating):
                    seen_flt[0] = True
                    return bool(x.dtype == np_mod.float32)
                if np_mod.issubdtype(x.dtype, np_mod.complexfloating):
                    seen_flt[0] = True
                    return bool(x.dtype == np_mod.complex64)
                return bool(x.dtype.kind in ("i", "u", "b", "S", "U"))
            if isinstance(x, (tuple, list, set, frozenset, collections.deque)):
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                if not all(_walk(e) for e in x):
                    return False
                if not _type_is_any(x, (tuple, list, set, frozenset, collections.deque)):
                    return _walk_extra(x)
                return True
            if isinstance(x, dict):
                if isinstance(x, collections.defaultdict) and x.default_factory is not None:
                    return False
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                if not all(_walk(k) and _walk(v) for k, v in x.items()):
                    return False
                if type(x) is not dict:
                    return _walk_extra(x)
                return True
            if dataclasses.is_dataclass(x) and not isinstance(x, type):
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                _dc_m = object()
                dc_field_names: set[str] = set()
                for f in dataclasses.fields(type(x)):
                    dc_field_names.add(f.name)
                    fv = _safe_dc_field(x, f.name, _dc_m)
                    if fv is not _dc_m and not _walk(fv):
                        return False
                return _walk_extra(x, dc_field_names)
            if _is_plain_record_obj(x) or _is_custom_attr_obj(x):
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                return _walk_extra(x)
            if x is None or _type_is_any(x, (bool, int, str, bytes, bytearray, range, type(Ellipsis), type(NotImplemented))):
                return True
            if isinstance(x, enum.Enum) and not isinstance(x, (float, complex)):
                return True
            if isinstance(x, Path) and _is_genuine_trusted_class(type(x)):
                return True
            return False

        ok_w = _walk(val)
        return bool(seen_flt[0] and ok_w)

    def _attempt(cast_dtype: bool) -> tuple[Any, bool, bool, str | None, bool]:
        cand_mod = make_fresh_cand()
        cand_inp = make_fresh_inp()
        target_mod = None
        for nm, sub in _iter_named_modules_static(cand_mod):
            if (nm == "") if target_is_root else (nm != "" and nm == target_path):
                target_mod = sub
                break
        if target_mod is None:
            return None, False, False, None, False
        call_box = [0]
        pre_box = [0]
        entry_stack: list[int] = []
        fired = [False]
        cast_failed_box = [False]
        cast_label: list[str | None] = [None]
        all_fp32_box = [False]

        def _pre_track(_m: nn.Module, _args: tuple[Any, ...]) -> None:
            entry_stack.append(pre_box[0])
            pre_box[0] += 1

        def _sub_hook(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            cur_occ = call_box[0]
            call_box[0] += 1
            cur_pre = entry_stack.pop() if entry_stack else -1
            if cur_occ != target_occ_idx or fired[0]:
                return output
            if target_pre_occ_idx is not None and int(target_pre_occ_idx) >= 0 and cur_pre >= 0 and cur_pre != eff_pre_occ:
                return output
            sub_act = _cast_activation_tree_to(ref_activation_cpu, output, cast_dtype=cast_dtype)
            if sub_act is _CAST_FAILED:
                cast_failed_box[0] = True
                return output
            fired[0] = True
            cast_label[0] = _tree_primary_dtype(sub_act)
            all_fp32_box[0] = _tree_all_fp32(sub_act)
            return sub_act

        h_pre = target_mod.register_forward_pre_hook(_pre_track)
        try:
            h = target_mod.register_forward_hook(_sub_hook)
        except Exception:
            h_pre.remove()
            raise
        try:
            with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                with torch.no_grad():
                    sub_out = _call_model_with_example(cand_mod, cand_inp)
                _sync_device(dev_obj)
            return sub_out, fired[0], cast_failed_box[0], cast_label[0], all_fp32_box[0]
        finally:
            h.remove()
            h_pre.remove()

    used_cast_fallback = False
    is_fp32_sub = False
    cast_lbl: str | None = None
    cast_failed = False
    try:
        sub_out, fired, cast_failed, cast_lbl, is_fp32_sub = _attempt(cast_dtype=False)
        if (not fired) and cast_failed:
            used_cast_fallback = True
            sub_out, fired, cast_failed, cast_lbl, is_fp32_sub = _attempt(cast_dtype=True)
    except Exception as exc_fp32:
        used_cast_fallback = True
        try:
            sub_out, fired, cast_failed, cast_lbl, is_fp32_sub = _attempt(cast_dtype=True)
        except Exception as exc_cast:
            return {
                "module_path": target_path,
                "occ_idx": target_occ_idx,
                "is_root": bool(target_is_root),
                "substituted_with": "fp32_reference_activation",
                "fp32_preserved": False,
                "post_substitution_passed": False,
                "post_substitution_max_abs_diff": None,
                "post_substitution_norm_violation": None,
                "post_substitution_nonfinite_mismatch_count": None,
                "nonfinite_mismatch_reduction_pct": None,
                "error_reduction_pct": None,
                "causal_culprit_verified": False,
                "probe_failed": True,
                "probe_error": f"fp32_attempt={type(exc_fp32).__name__}: {exc_fp32}; cast_fallback={type(exc_cast).__name__}: {exc_cast}",
            }
    fp32_preserved = bool((not used_cast_fallback) and is_fp32_sub)

    if not fired:
        return {
            "module_path": target_path,
            "occ_idx": target_occ_idx,
            "is_root": bool(target_is_root),
            "substituted_with": "fp32_reference_activation",
            "fp32_preserved": False,
            "post_substitution_passed": False,
            "post_substitution_max_abs_diff": None,
            "post_substitution_norm_violation": None,
            "post_substitution_nonfinite_mismatch_count": None,
            "nonfinite_mismatch_reduction_pct": None,
            "error_reduction_pct": None,
            "causal_culprit_verified": False,
            "probe_failed": True,
            "probe_error": (
                "activation_cast_failed: incompatible activation structure or unsupported container type"
                if cast_failed
                else f"output_hook_not_triggered:path={target_path},occ={target_occ_idx}"
            ),
        }

    sub_cpu = _to_cpu_detached_tree(sub_out)
    sub_list = _collect_tree_witnesses(ref_out_cpu, sub_cpu, path="out", rtol=rtol, atol=atol)
    sub_agg = _aggregate_witnesses(sub_list)
    new_abs_opt = sub_agg.get("max_abs_diff")
    new_abs: float | None = float(new_abs_opt) if new_abs_opt is not None else None
    post_norm = sub_agg["max_norm_violation"]
    sub_has_struct = any(w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch") for w in sub_list)
    post_nf_mm = int(sub_agg["nonfinite_mismatch_count"])
    orig_nf_mm = int(orig_nonfinite_mismatch_count)
    post_fin_fail = int(sub_agg.get("n_fail_finite") or 0)
    orig_fin_fail = int(orig_n_fail_finite)
    nf_red_pct: float | None = (
        round(max(0.0, min(100.0, 100.0 * (1.0 - (float(post_nf_mm) / float(orig_nf_mm))))), 2)
        if orig_nf_mm > 0
        else None
    )

    if (not sub_agg["passed"]) and sub_has_struct:
        red_pct: float | None = 0.0
        culprit_ver = False
    elif (not sub_agg["passed"]) and post_nf_mm > 0:
        orig_tot_fail = orig_nf_mm + orig_fin_fail
        post_tot_fail = post_nf_mm + post_fin_fail
        if orig_nf_mm > 0 and post_nf_mm < orig_nf_mm and orig_tot_fail > 0 and post_tot_fail < orig_tot_fail:
            raw_nf_red = max(0.0, min(100.0, 100.0 * (1.0 - (float(post_tot_fail) / float(orig_tot_fail)))))
            red_pct = round(raw_nf_red, 2)
            culprit_ver = bool(raw_nf_red >= 50.0)
        else:
            red_pct = 0.0
            culprit_ver = False
    elif (not sub_agg["passed"]) and (new_abs is None or not math.isfinite(new_abs)):
        red_pct = 0.0
        culprit_ver = False
    elif math.isfinite(orig_norm_violation) and orig_norm_violation > 0.0 and math.isfinite(post_norm):
        raw_red_pct = max(0.0, min(100.0, 100.0 * (1.0 - (post_norm / orig_norm_violation))))
        red_pct = round(raw_red_pct, 2)
        culprit_ver = bool(sub_agg["passed"] or raw_red_pct >= 50.0)
    elif not math.isfinite(orig_norm_violation):
        if sub_agg["passed"]:
            red_pct = 100.0
            culprit_ver = True
        elif math.isfinite(post_norm) and post_norm <= 1.0:
            red_pct = 100.0
            culprit_ver = True
        elif orig_nf_mm > 0 and post_nf_mm == 0 and math.isfinite(post_norm):
            # Nonfinite mismatches were eliminated, but finite error still exceeds tolerance: do NOT claim 100% reduction or verify culprit
            red_pct = None
            culprit_ver = False
        elif (
            rtol == 0.0
            and atol == 0.0
            and orig_abs_diff is not None
            and math.isfinite(orig_abs_diff)
            and orig_abs_diff > 0.0
            and new_abs is not None
            and math.isfinite(new_abs)
        ):
            raw_red_pct = max(0.0, min(100.0, 100.0 * (1.0 - (new_abs / orig_abs_diff))))
            red_pct = round(raw_red_pct, 2)
            culprit_ver = bool(raw_red_pct >= 50.0)
        else:
            red_pct = 0.0
            culprit_ver = False
    else:
        red_pct = 0.0
        culprit_ver = bool(sub_agg["passed"])

    # Controlled Direct Effect check: when incoming activations were NOT bit-exact (`not incoming_exact_match`),
    # verify via `do(in_L = ref_in_L)` that layer L itself caused the error rather than merely amplifying
    # a sub-tolerance upstream discrepancy.
    upstream_explains_error = False
    post_in_sub_passed: bool | None = None
    in_sub_with: str | None = None
    in_fp32_preserved: bool | None = None
    in_probe_failed = False
    in_probe_err: str | None = None
    if culprit_ver and (not incoming_exact_match):
        if ref_raw_in_cpu is _NO_REF_ACT or not (isinstance(ref_raw_in_cpu, tuple) and len(ref_raw_in_cpu) == 2):
            in_probe_failed = True
            in_probe_err = "missing_reference_input_snapshot"
            in_fp32_preserved = False
            culprit_ver = False
        else:
            ref_in_args_cpu, ref_in_kw_cpu = ref_raw_in_cpu
            in_cast_lbl_box: list[str | None] = [None]
            in_injected_fp32_box: list[bool] = [False]
            in_cast_corrupt_box: list[str | None] = [None]
            in_cast_underflow_box: list[bool] = [False]
            in_cast_cpu_box: list[Any] = [None]
            in_cast_exact_box: list[bool] = [True]

            def _attempt_in_sub(cast_in_dt: bool) -> tuple[Any, bool]:
                cm = make_fresh_cand()
                ci = make_fresh_inp()
                tm = None
                for nm, sub in _iter_named_modules_static(cm):
                    if (nm == "") if target_is_root else (nm != "" and nm == target_path):
                        tm = sub
                        break
                if tm is None:
                    nonlocal in_probe_err
                    in_probe_err = f"target_module_not_found:{target_path}"
                    return None, False
                cb = [0]
                in_fired = [False]

                def _pre_sub_kw(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                    nonlocal in_probe_err
                    cur_o = cb[0]
                    cb[0] += 1
                    if cur_o != eff_pre_occ or in_fired[0]:
                        return None
                    if in_cast_lbl_box[0] is None:
                        in_cast_lbl_box[0] = _tree_primary_dtype(args) or _tree_primary_dtype(kwargs)
                    s_pair = _cast_activation_tree_to(
                        (ref_in_args_cpu, ref_in_kw_cpu),
                        (args, dict(kwargs)),
                        cast_dtype=cast_in_dt,
                    )
                    if s_pair is _CAST_FAILED or not (isinstance(s_pair, tuple) and len(s_pair) == 2):
                        in_probe_err = "reference_input_cast_failed"
                        return None
                    sa, sk = s_pair
                    in_all_fp32 = _tree_all_fp32((sa, sk))
                    try:
                        cast_cpu_pair = _to_cpu_detached_tree((sa, sk))
                        in_cast_cpu_box[0] = cast_cpu_pair
                        in_cast_exact_box[0] = bool(
                            _trees_bit_exact_equal(
                                (ref_in_args_cpu, ref_in_kw_cpu),
                                cast_cpu_pair,
                                ignore_float_dtype=True,
                                allow_matching_nan=True,
                            )
                        )
                        cast_in_agg = _aggregate_witnesses(
                            _collect_tree_witnesses(
                                (ref_in_args_cpu, ref_in_kw_cpu),
                                cast_cpu_pair,
                                path="in",
                                rtol=0.0,
                                atol=0.0,
                            )
                        )
                        if int(cast_in_agg.get("nonfinite_mismatch_count") or 0) > 0:
                            in_cast_corrupt_box[0] = "input_cast_introduced_nonfinite"
                        if int(cast_in_agg.get("underflow_flush_count") or 0) > 0:
                            in_cast_underflow_box[0] = True
                    except Exception:
                        in_cast_exact_box[0] = False
                        in_cast_corrupt_box[0] = "input_cast_verification_failed"
                    in_injected_fp32_box[0] = bool(
                        in_all_fp32
                        and in_cast_exact_box[0]
                        and in_cast_corrupt_box[0] is None
                        and (not in_cast_underflow_box[0])
                    )
                    in_fired[0] = True
                    return sa, sk

                try:
                    hh = tm.register_forward_pre_hook(_pre_sub_kw, with_kwargs=True)
                except TypeError:
                    # Legacy pre-hooks cannot observe or replace keyword arguments; fail closed instead of leaving kwargs unneutralized.
                    in_probe_err = "kwargs_pre_hook_unavailable"
                    return None, False
                try:
                    with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                        with torch.no_grad():
                            out_in = _call_model_with_example(cm, ci)
                        _sync_device(dev_obj)
                    return out_in, in_fired[0]
                finally:
                    hh.remove()

            in_out_res: Any = None
            in_ok_fired = False
            # Always preserve the suspect layer's runtime input dtype (`cast_in_dt=True`) so a weightless
            # low-precision op (e.g. BF16 Sin) is never silently promoted to FP32 and falsely exonerated.
            try:
                in_out_res, in_ok_fired = _attempt_in_sub(cast_in_dt=True)
            except Exception as exc_in_cast:
                in_probe_err = f"{type(exc_in_cast).__name__}: {exc_in_cast}"
                in_ok_fired = False
            in_fp32_preserved = bool(in_ok_fired and in_injected_fp32_box[0])
            if in_ok_fired:
                in_probe_err = None
                if in_fp32_preserved:
                    in_sub_with = "fp32_reference_input"
                else:
                    in_sub_with = f"reference_input_cast_to_{in_cast_lbl_box[0] or cast_lbl or 'cand_dtype'}"
            if not in_ok_fired:
                # Could not neutralize upstream inputs to isolate direct effect -> fail closed
                in_probe_failed = True
                if in_probe_err is None:
                    in_probe_err = f"input_pre_hook_not_triggered:occ={eff_pre_occ}"
                culprit_ver = False
            elif in_cast_corrupt_box[0] is not None:
                # Casting reference input to candidate runtime dtype overflowed / introduced nonfinite values -> fail closed
                in_probe_failed = True
                in_probe_err = in_cast_corrupt_box[0]
                culprit_ver = False
            else:
                in_sub_cpu = _to_cpu_detached_tree(in_out_res)
                in_sub_ws = _collect_tree_witnesses(ref_out_cpu, in_sub_cpu, path="out", rtol=rtol, atol=atol)
                in_sub_agg = _aggregate_witnesses(in_sub_ws)
                post_in_sub_passed = bool(in_sub_agg["passed"])
                in_sub_norm = float(in_sub_agg["max_norm_violation"])
                in_sub_nf_mm = int(in_sub_agg.get("nonfinite_mismatch_count") or 0)
                in_sub_has_struct = any(
                    w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch") for w in in_sub_ws
                )
                if post_in_sub_passed or (math.isfinite(in_sub_norm) and in_sub_norm <= 1.0):
                    upstream_explains_error = True
                    culprit_ver = False
                elif not math.isfinite(in_sub_norm):
                    if (
                        (orig_nonfinite_mismatch_count == 0 and math.isfinite(orig_norm_violation))
                        or (in_sub_has_struct and orig_nonfinite_mismatch_count > 0)
                        or in_sub_nf_mm > orig_nonfinite_mismatch_count
                        or in_cast_underflow_box[0]
                    ):
                        in_probe_failed = True
                        in_probe_err = "input_substitution_produced_nonfinite_or_structural_error"
                        culprit_ver = False
                    elif orig_nonfinite_mismatch_count > 0 and in_sub_nf_mm < orig_nonfinite_mismatch_count:
                        up_nf_red = 100.0 * (1.0 - (in_sub_nf_mm / orig_nonfinite_mismatch_count))
                        rem_nf_red = 100.0 * (1.0 - (post_nf_mm / in_sub_nf_mm)) if in_sub_nf_mm > 0 else 0.0
                        if up_nf_red >= 50.0 and rem_nf_red < 50.0:
                            upstream_explains_error = True
                            culprit_ver = False
                elif orig_nonfinite_mismatch_count > 0 and in_sub_nf_mm == 0:
                    direct_rem_red_nf = (
                        100.0 * (1.0 - (post_norm / in_sub_norm))
                        if (math.isfinite(post_norm) and math.isfinite(in_sub_norm) and in_sub_norm > 0.0)
                        else 0.0
                    )
                    if direct_rem_red_nf < 50.0:
                        upstream_explains_error = True
                        culprit_ver = False
                elif (
                    math.isfinite(orig_norm_violation)
                    and orig_norm_violation > 0.0
                    and math.isfinite(in_sub_norm)
                    and math.isfinite(post_norm)
                ):
                    up_red = 100.0 * (1.0 - (in_sub_norm / orig_norm_violation))
                    direct_rem_red = 100.0 * (1.0 - (post_norm / in_sub_norm)) if in_sub_norm > 0.0 else 0.0
                    if up_red >= 50.0 and direct_rem_red < 50.0:
                        upstream_explains_error = True
                        culprit_ver = False
                # Counterfactual quantization control: when casting ref_in to the candidate's low-precision
                # runtime dtype altered finite values (`in_cast_exact_box[0] is False`), evaluate the strict
                # FP32 reference model with the EXACT SAME quantized input value (`fp32(cast(ref_in))`) so a
                # pure amplifier (e.g. BF16 Linear(w=10) amplifying 1.001->1.0 input rounding) is exonerated
                # rather than falsely certified as a causal culprit.
                if culprit_ver and (not in_fp32_preserved) and (not in_cast_exact_box[0]):
                    if make_fresh_ref is None or make_fresh_ref_inp is None or in_cast_cpu_box[0] is None:
                        in_probe_failed = True
                        in_probe_err = "input_cast_precision_loss_unverified"
                        culprit_ver = False
                    else:
                        ref_q_fired = [False]
                        ref_q_out: Any = None
                        ref_q_err: str | None = None
                        try:
                            rm_q = make_fresh_ref()
                            ri_q = make_fresh_ref_inp()
                            tm_rq = None
                            for nm_rq, sub_rq in _iter_named_modules_static(rm_q):
                                if (nm_rq == "") if target_is_root else (nm_rq != "" and nm_rq == target_path):
                                    tm_rq = sub_rq
                                    break
                            if tm_rq is None:
                                ref_q_err = f"ref_quant_target_not_found:{target_path}"
                            else:
                                cb_rq = [0]

                                def _pre_sub_ref_q(_m: nn.Module, r_args: tuple[Any, ...], r_kw: dict[str, Any]) -> Any:
                                    nonlocal ref_q_err
                                    cur_rq = cb_rq[0]
                                    cb_rq[0] += 1
                                    if cur_rq != eff_ref_pre_occ or ref_q_fired[0]:
                                        return None
                                    s_rq = _cast_activation_tree_to(
                                        in_cast_cpu_box[0],
                                        (r_args, dict(r_kw)),
                                        cast_dtype=True,
                                    )
                                    if s_rq is _CAST_FAILED or not (isinstance(s_rq, tuple) and len(s_rq) == 2):
                                        ref_q_err = "ref_quant_input_cast_failed"
                                        return None
                                    ref_q_fired[0] = True
                                    return s_rq[0], s_rq[1]

                                hh_rq = tm_rq.register_forward_pre_hook(_pre_sub_ref_q, with_kwargs=True)
                                try:
                                    with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                                        with _strict_fp32_precision(dev_obj):
                                            with torch.no_grad():
                                                ref_q_out = _call_model_with_example(rm_q, ri_q)
                                            _sync_device(dev_obj)
                                finally:
                                    hh_rq.remove()
                        except Exception as exc_rq:
                            ref_q_err = f"{type(exc_rq).__name__}: {exc_rq}"
                            ref_q_fired[0] = False
                        if not ref_q_fired[0]:
                            in_probe_failed = True
                            in_probe_err = ref_q_err or "ref_quant_input_control_not_triggered"
                            culprit_ver = False
                        else:
                            ref_q_cpu = _to_cpu_detached_tree(ref_q_out)
                            direct_agg = _aggregate_witnesses(
                                _collect_tree_witnesses(ref_q_cpu, in_sub_cpu, path="out", rtol=rtol, atol=atol)
                            )
                            quant_agg = _aggregate_witnesses(
                                _collect_tree_witnesses(ref_out_cpu, ref_q_cpu, path="out", rtol=rtol, atol=atol)
                            )
                            dir_norm = float(direct_agg["max_norm_violation"])
                            q_norm = float(quant_agg["max_norm_violation"])
                            if bool(direct_agg["passed"]) or (math.isfinite(dir_norm) and dir_norm <= 1.0):
                                upstream_explains_error = True
                                culprit_ver = False
                            elif not bool(quant_agg["passed"]):
                                if math.isfinite(in_sub_norm) and in_sub_norm > 0.0 and math.isfinite(dir_norm) and dir_norm <= 0.5 * in_sub_norm:
                                    upstream_explains_error = True
                                    culprit_ver = False
                                elif (
                                    math.isfinite(in_sub_norm)
                                    and in_sub_norm > 0.0
                                    and math.isfinite(q_norm)
                                    and math.isfinite(dir_norm)
                                    and dir_norm > 2.0 * q_norm
                                    and q_norm < 0.25 * in_sub_norm
                                ):
                                    pass
                                else:
                                    in_probe_failed = True
                                    in_probe_err = (
                                        "input_cast_quantization_nonfinite_in_reference"
                                        if (not math.isfinite(q_norm))
                                        else "input_cast_quantization_confounded"
                                    )
                                    culprit_ver = False

    if fp32_preserved:
        sub_with = "fp32_reference_activation"
    elif used_cast_fallback:
        sub_with = f"reference_activation_cast_to_{cast_lbl or 'cand_dtype'}"
    else:
        sub_with = f"reference_activation_{cast_lbl or _tree_primary_dtype(ref_activation_cpu) or 'preserved'}"
    return {
        "module_path": target_path,
        "is_root": bool(target_is_root),
        "occ_idx": target_occ_idx,
        "substituted_with": sub_with,
        "fp32_preserved": fp32_preserved,
        "post_substitution_passed": bool(sub_agg["passed"]),
        "post_substitution_max_abs_diff": new_abs,
        "post_substitution_norm_violation": post_norm,
        "post_substitution_nonfinite_mismatch_count": post_nf_mm,
        "nonfinite_mismatch_reduction_pct": nf_red_pct,
        "error_reduction_pct": red_pct,
        "upstream_input_explains_error": upstream_explains_error,
        "post_input_substitution_passed": post_in_sub_passed,
        "input_substituted_with": in_sub_with,
        "input_fp32_preserved": in_fp32_preserved,
        "input_probe_failed": in_probe_failed,
        "input_probe_error": in_probe_err,
        "causal_culprit_verified": culprit_ver,
        "probe_failed": False,
        "probe_error": None,
    }


def _run_ptx_static_error_check(
    *,
    ptx_source: str | Path | None,
    triton_kernel: Any | None,
    fp_spec: str | list[dict[str, Any]] | None,
    dtype_key: str,
    rtol: float,
    atol: float,
    observed_abs_diff: float | None,
    has_structural_mismatch: bool = False,
    has_nonfinite_mismatch: bool | None = None,
) -> dict[str, Any] | None:
    if ptx_source is None and triton_kernel is None and fp_spec is None:
        return None
    from .ptx_verify import infer_fp_error_bound, verify_ptx_kernel, verify_triton_kernel

    tol_d: dict[str, Any] = (
        {"mode": "equal"}
        if (float(atol) == 0.0 and float(rtol) == 0.0)
        else {"mode": "allclose", "atol": float(atol), "rtol": float(rtol)}
    )
    source_bounds: dict[str, float] = {}
    sources_meta: dict[str, dict[str, Any]] = {}
    inconclusive_reasons: list[str] = []
    out: dict[str, Any] = {
        "status": "pass",
        "analysis_complete": True,
        "budget_exhausted": False,
        "inconclusive_reasons": inconclusive_reasons,
        "sources": sources_meta,
        "findings": [],
        "theoretical_max_total_error": None,
        "source_bounds": source_bounds,
        "artifact_binding": "user_supplied_unverified",
        "exceeds_static_rounding_bound": False,
        "observed_nonfinite": False,
    }

    _status_rank = {"pass": 0, "warn": 1, "inconclusive": 2, "parse_error": 3, "fail": 4}

    def _bump_status(new_st: str) -> None:
        ns = str(new_st or "pass").strip().lower()
        if _status_rank.get(ns, 2) > _status_rank.get(str(out["status"]), 0):
            out["status"] = ns

    def _record_bound(src_name: str, mt: float | None) -> None:
        if mt is None:
            return
        source_bounds[src_name] = mt
        cur = out["theoretical_max_total_error"]
        out["theoretical_max_total_error"] = mt if cur is None else min(cur, mt)

    def _collect_bound_findings(src_name: str, rep: Mapping[str, Any]) -> None:
        if not isinstance(rep, Mapping):
            out["analysis_complete"] = False
            _bump_status("inconclusive")
            inconclusive_reasons.append(f"{src_name}: static verification returned non-mapping report")
            sources_meta[src_name] = {
                "status": "inconclusive",
                "ok": False,
                "analysis_complete": False,
                "budget_exhausted": False,
            }
            return
        st = str(rep.get("status") or "").strip().lower()
        ok_v = rep.get("ok")
        comp = rep.get("analysis_complete")
        b_ex = bool(rep.get("budget_exhausted"))
        ptx_sub = rep.get("ptx_audit")
        if isinstance(ptx_sub, Mapping):
            if ptx_sub.get("analysis_complete") is False:
                comp = False
            if ptx_sub.get("budget_exhausted"):
                b_ex = True
            sub_st = str(ptx_sub.get("status") or "").strip().lower()
            if sub_st and sub_st not in ("pass", "warn") and _status_rank.get(sub_st, 2) > _status_rank.get(st or "pass", 0):
                st = sub_st
        missing_req_fields = (not st) or (not isinstance(ok_v, bool))
        is_incomp = bool(
            missing_req_fields
            or comp is False
            or b_ex
            or (st not in ("pass", "warn", "fail"))
        )
        can_certify_bound = bool((not is_incomp) and (ok_v is True) and st in ("pass", "warn"))
        eff_src_st = st if st else "inconclusive"
        if missing_req_fields:
            eff_src_st = "inconclusive"
        elif comp is False or b_ex or st in ("inconclusive", "parse_error"):
            if eff_src_st in ("pass", "warn", ""):
                eff_src_st = "inconclusive"
        elif ok_v is False and eff_src_st in ("pass", "warn", ""):
            eff_src_st = "fail"
        sources_meta[src_name] = {
            "status": eff_src_st,
            "ok": bool(ok_v) if isinstance(ok_v, bool) else False,
            "analysis_complete": (
                False
                if (missing_req_fields or comp is False or b_ex or eff_src_st in ("inconclusive", "parse_error"))
                else (bool(comp) if comp is not None else True)
            ),
            "budget_exhausted": b_ex,
        }
        _bump_status(eff_src_st)
        if missing_req_fields:
            out["analysis_complete"] = False
            inconclusive_reasons.append(
                f"{src_name}: malformed or empty static verification report (status={st!r}, ok={ok_v!r})"
            )
        elif comp is False or b_ex or st in ("inconclusive", "parse_error"):
            out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or b_ex)
            inconclusive_reasons.append(
                f"{src_name}: status={eff_src_st}, analysis_complete={comp}, budget_exhausted={b_ex}"
            )
        for f in (rep.get("findings") or []):
            if not isinstance(f, Mapping):
                continue
            code = str(f.get("code") or "")
            sev = str(f.get("severity") or "")
            if (
                sev == "high"
                or is_incomp
                or ok_v is False
                or any(tag in code for tag in ("FP-", "NAN", "INT32", "TMA", "UNALIGNED", "LOOP", "RACE", "BARRIER", "OPAQUE", "INCOMPLETE", "PARSE"))
            ):
                out["findings"].append(
                    {
                        "code": code,
                        "category": f.get("category"),
                        "severity": sev,
                        "line": f.get("line"),
                        "message": f.get("message"),
                        "counterexample": f.get("counterexample"),
                    }
                )
        kernel_entries: list[tuple[str, Mapping[str, Any]]] = []
        seen_fp_ids: set[int] = set()
        for idx_k, k_rep in enumerate(rep.get("kernels") or []):
            if isinstance(k_rep, Mapping) and isinstance(k_rep.get("fp_error_bound"), Mapping):
                fb_k = k_rep["fp_error_bound"]
                seen_fp_ids.add(id(fb_k))
                k_name = str(k_rep.get("name") or k_rep.get("kernel_name") or f"kernel_{idx_k}")
                kernel_entries.append((k_name, fb_k))
        if isinstance(ptx_sub, Mapping):
            for idx_k, k_rep in enumerate(ptx_sub.get("kernels") or []):
                if isinstance(k_rep, Mapping) and isinstance(k_rep.get("fp_error_bound"), Mapping):
                    fb_k = k_rep["fp_error_bound"]
                    if id(fb_k) not in seen_fp_ids:
                        seen_fp_ids.add(id(fb_k))
                        k_name = str(k_rep.get("name") or k_rep.get("kernel_name") or f"kernel_{idx_k}")
                        kernel_entries.append((k_name, fb_k))
        fp_b_top = rep.get("fp_error_bound")
        if isinstance(fp_b_top, Mapping) and id(fp_b_top) not in seen_fp_ids and not kernel_entries:
            kernel_entries.append((src_name, fp_b_top))
        is_multi_kernel = len(kernel_entries) > 1
        src_bound_certified = False
        src_bound_issue = False
        certified_kernel_bounds: list[tuple[str, float]] = []
        for k_label, fp_b in kernel_entries:
            fp_b_st = str(fp_b.get("status") or "").strip().lower()
            fp_b_tol_st = str(fp_b.get("tol_status") or "").strip().lower()
            fp_b_within = fp_b.get("within_tol")
            fp_b_dom_bad = (fp_b.get("domain_valid") is False) or bool(fp_b.get("may_overflow"))
            fp_b_refuted = fp_b_st in ("refuted", "fail", "error", "parse_error") or fp_b_tol_st in ("refuted", "fail")
            fp_b_unproved = (
                fp_b_within is False
                or fp_b_tol_st == "unproved"
                or fp_b_st in ("inconclusive", "incomplete")
            )
            fp_b_comp = fp_b.get("analysis_complete")
            fp_b_bex = bool(fp_b.get("budget_exhausted"))
            fp_b_incomplete = bool(
                fp_b.get("slice_truncated")
                or fp_b.get("unmodeled_ops")
                or (fp_b_comp is False)
                or fp_b_bex
                or fp_b_st == "unavailable"
            )
            if fp_b_dom_bad:
                src_bound_issue = True
                _bump_status("fail")
                sources_meta[src_name]["ok"] = False
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "fail"
                out["findings"].append(
                    {
                        "code": "STATIC-FP-DOMAIN-OR-OVERFLOW",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "line": None,
                        "message": str(fp_b.get("domain_issue") or f"{src_name}: Static FP range/domain or overflow violation"),
                        "counterexample": None,
                    }
                )
            elif fp_b_refuted:
                src_bound_issue = True
                _bump_status("fail")
                sources_meta[src_name]["ok"] = False
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "fail"
                out["findings"].append(
                    {
                        "code": "STATIC-FP-TOLERANCE-REFUTED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "line": None,
                        "message": (
                            f"{src_name}: Nested static FP error bound refuted "
                            f"(status={fp_b_st or fp_b_tol_st}, max_total_error={fp_b.get('max_total_error')})"
                        ),
                        "counterexample": None,
                    }
                )
            elif fp_b_unproved:
                src_bound_issue = True
                _bump_status("inconclusive")
                out["analysis_complete"] = False
                sources_meta[src_name]["ok"] = False
                sources_meta[src_name]["analysis_complete"] = False
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "inconclusive"
                inconclusive_reasons.append(
                    f"{src_name}: nested fp_error_bound not proved (status={fp_b_st!r}, tol_status={fp_b_tol_st!r}, within_tol={fp_b_within!r})"
                )
                out["findings"].append(
                    {
                        "code": "STATIC-FP-TOLERANCE-UNPROVED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "line": None,
                        "message": (
                            f"{src_name}: Nested static FP error bound not proved within tolerance "
                            f"(status={fp_b_st or fp_b_tol_st or 'unproved'}, max_total_error={fp_b.get('max_total_error')})"
                        ),
                        "counterexample": None,
                    }
                )
            elif fp_b_incomplete:
                src_bound_issue = True
                _bump_status("inconclusive")
                out["analysis_complete"] = False
                out["budget_exhausted"] = bool(out["budget_exhausted"] or fp_b_bex)
                sources_meta[src_name]["ok"] = False
                sources_meta[src_name]["analysis_complete"] = False
                sources_meta[src_name]["budget_exhausted"] = bool(sources_meta[src_name]["budget_exhausted"] or fp_b_bex)
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "inconclusive"
                inconclusive_reasons.append(
                    f"{src_name}: nested fp_error_bound incomplete "
                    f"(status={fp_b_st!r}, slice_truncated={bool(fp_b.get('slice_truncated'))}, "
                    f"unmodeled_ops={bool(fp_b.get('unmodeled_ops'))}, analysis_complete={fp_b_comp!r}, budget_exhausted={fp_b_bex})"
                )
            elif can_certify_bound:
                fp_b_mte = _finite_float_or_none(fp_b.get("max_total_error"))
                if fp_b_mte is not None and fp_b_mte >= 0.0:
                    certified_kernel_bounds.append((k_label, fp_b_mte))
                    src_bound_certified = True
                else:
                    src_bound_issue = True
                    _bump_status("inconclusive")
                    out["analysis_complete"] = False
                    sources_meta[src_name]["ok"] = False
                    sources_meta[src_name]["analysis_complete"] = False
                    if sources_meta[src_name]["status"] in ("pass", "warn"):
                        sources_meta[src_name]["status"] = "inconclusive"
                    inconclusive_reasons.append(
                        f"{src_name}: nested fp_error_bound missing usable finite max_total_error (got {fp_b.get('max_total_error')!r})"
                    )
        if is_multi_kernel:
            # Never collapse independent bounds from multiple distinct kernels with min() or overwrite source_bounds[src_name].
            for idx_cb, (k_lbl, k_mt) in enumerate(certified_kernel_bounds):
                sb_key = f"{src_name}:{k_lbl}"
                if sb_key in source_bounds:
                    sb_key = f"{sb_key}#{idx_cb}"
                source_bounds[sb_key] = k_mt
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            sources_meta[src_name]["ok"] = False
            sources_meta[src_name]["analysis_complete"] = False
            if sources_meta[src_name]["status"] in ("pass", "warn"):
                sources_meta[src_name]["status"] = "inconclusive"
            inconclusive_reasons.append(
                f"{src_name}: multiple kernels ({len(kernel_entries)}) have independent FP error bounds; "
                "refusing to collapse multi-kernel bounds into a single scalar bound without kernel-to-output binding"
            )
        elif certified_kernel_bounds and (not src_bound_issue):
            _record_bound(src_name, certified_kernel_bounds[0][1])
        if can_certify_bound and (not src_bound_certified) and (not src_bound_issue):
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            sources_meta[src_name]["ok"] = False
            sources_meta[src_name]["analysis_complete"] = False
            if sources_meta[src_name]["status"] in ("pass", "warn"):
                sources_meta[src_name]["status"] = "inconclusive"
            inconclusive_reasons.append(
                f"{src_name}: static verification produced no certified finite FP error bound"
            )

    if fp_spec is not None:
        # `ptx_verify.infer_fp_error_bound()` omits `"status"` and certifies via
        # `kind`, `domain_valid`, `may_overflow`, `within_tol`, and `tol_status`.
        # When `"status"` or `"ok"` IS present on the report, validate it strictly.
        fb = infer_fp_error_bound(fp_spec, dtype=dtype_key, spec_tol=tol_d)
        fb_is_map = isinstance(fb, Mapping)
        fb_has_status = bool(fb_is_map and ("status" in fb))
        fb_st = str(fb.get("status") or "").strip().lower() if fb_is_map else ""
        fb_ok_present = bool(fb_is_map and ("ok" in fb))
        fb_ok_val = fb.get("ok") if fb_ok_present else None
        fb_tol_st = str(fb.get("tol_status") or "").strip().lower() if fb_is_map else ""
        fb_within = fb.get("within_tol") if fb_is_map else None
        fb_comp = fb.get("analysis_complete") if fb_is_map else None
        fb_bex = bool(fb.get("budget_exhausted")) if fb_is_map else False
        fb_dom_bad = bool(fb_is_map and ((fb.get("domain_valid") is False) or bool(fb.get("may_overflow"))))
        fb_st_failed = bool(fb_st in ("fail", "refuted") or (fb_ok_present and fb_ok_val is False))
        fb_tol_refuted = bool(fb_tol_st in ("refuted", "fail") or fb_st_failed)
        fb_st_incomp = bool(fb_has_status and fb_st not in ("pass", "ok", "warn", "fail", "refuted"))
        fb_incomplete = bool(
            fb_is_map
            and (
                bool(fb.get("slice_truncated"))
                or bool(fb.get("unmodeled_ops"))
                or (fb_comp is False)
                or fb_bex
                or fb_st_incomp
                or fb_st in ("unavailable", "inconclusive", "incomplete", "error", "parse_error")
            )
        )
        fb_has_kind = bool(fb_is_map and isinstance(fb.get("kind"), str) and bool(str(fb.get("kind")).strip()))
        fb_mte = _finite_float_or_none(fb.get("max_total_error")) if fb_is_map else None
        fb_missing_bound = bool(
            fb_is_map
            and (not fb_dom_bad)
            and (not fb_tol_refuted)
            and (not fb_incomplete)
            and (fb_mte is None or fb_mte < 0.0)
        )
        fb_malformed = bool(
            (not fb_is_map)
            or fb_missing_bound
            or (
                (not fb_dom_bad)
                and (not fb_tol_refuted)
                and (not fb_incomplete)
                and (
                    "domain_valid" not in fb
                    or not isinstance(fb.get("domain_valid"), bool)
                    or not isinstance(fb_within, bool)
                    or not fb_tol_st
                    or (fb_ok_present and not isinstance(fb_ok_val, bool))
                    or ((not fb_has_status) and (not fb_has_kind or "may_overflow" not in fb or not isinstance(fb.get("may_overflow"), bool)))
                )
            )
        )
        fb_tol_bad = bool((fb_within is not True) or (fb_tol_st != "proved"))
        if fb_is_map and (not fb_dom_bad) and (not fb_tol_refuted) and (not fb_malformed) and (not fb_incomplete) and (not fb_tol_bad):
            _record_bound("fp_spec", fb_mte)
        if fb_dom_bad:
            _bump_status("fail")
            if fb_incomplete:
                out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or fb_bex)
            out["findings"].append(
                {
                    "code": "STATIC-FP-DOMAIN-OR-OVERFLOW",
                    "category": "fp_tolerance",
                    "severity": "high",
                    "line": None,
                    "message": str(fb.get("domain_issue") or "Static FP range/domain violation"),
                    "counterexample": None,
                }
            )
        elif fb_tol_refuted:
            _bump_status("fail")
            if fb_incomplete:
                out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or fb_bex)
            out["findings"].append(
                {
                    "code": "STATIC-FP-STATUS-FAIL" if (fb_st_failed and fb_tol_st not in ("refuted", "fail")) else "STATIC-FP-TOLERANCE-REFUTED",
                    "category": "fp_tolerance",
                    "severity": "high",
                    "line": None,
                    "message": (
                        f"Static FP error bound ({fb.get('max_total_error')}) failed verification "
                        f"(status={fb_st or 'fail'}, ok={fb_ok_val!r}, tol_status={fb_tol_st or 'refuted'}, tol_margin={fb.get('tol_margin')})"
                    ),
                    "counterexample": None,
                }
            )
        elif fb_incomplete:
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or fb_bex)
            inconclusive_reasons.append(
                f"fp_spec: static FP error bound incomplete "
                f"(status={fb_st!r}, slice_truncated={bool(fb.get('slice_truncated'))}, "
                f"unmodeled_ops={bool(fb.get('unmodeled_ops'))}, analysis_complete={fb_comp!r}, budget_exhausted={fb_bex})"
            )
        elif fb_malformed:
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            inconclusive_reasons.append(
                f"fp_spec: empty or incomplete static FP error bound report (status={fb_st!r}, tol_status={fb_tol_st!r}, within_tol={fb_within!r})"
            )
        elif fb_tol_bad:
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            inconclusive_reasons.append(
                f"fp_spec: static tolerance certificate not proved (tol_status={fb_tol_st or 'unproved'}, within_tol={fb_within})"
            )
            out["findings"].append(
                {
                    "code": "STATIC-FP-TOLERANCE-UNPROVED",
                    "category": "fp_tolerance",
                    "severity": "high",
                    "line": None,
                    "message": (
                        f"Static FP error bound ({fb.get('max_total_error')}) does not satisfy requested tolerance "
                        f"rtol={rtol}, atol={atol} (tol_status={fb_tol_st or 'unproved'}, tol_margin={fb.get('tol_margin')})"
                    ),
                    "counterexample": None,
                }
            )
        sources_meta["fp_spec"] = {
            "status": (
                "fail"
                if (fb_dom_bad or fb_tol_refuted)
                else ("inconclusive" if (fb_incomplete or fb_malformed or fb_tol_bad) else "pass")
            ),
            "ok": bool((not fb_dom_bad) and (not fb_tol_refuted) and (not fb_incomplete) and (not fb_malformed) and (not fb_tol_bad)),
            "analysis_complete": bool(
                (not fb_incomplete)
                and (not fb_malformed)
                and (fb_dom_bad or fb_tol_refuted or not fb_tol_bad)
            ),
            "budget_exhausted": fb_bex,
            "within_tol": fb_within,
            "tol_status": fb_tol_st or None,
        }
        out["fp_trace"] = (fb.get("trace") or [])[:16] if fb_is_map else []

    if ptx_source is not None:
        vp = verify_ptx_kernel(ptx_source, spec_tol=tol_d)
        _collect_bound_findings("ptx", vp)

    if triton_kernel is not None:
        vt = verify_triton_kernel(triton_kernel, dtype=dtype_key, spec_tol=tol_d)
        _collect_bound_findings("triton", vt)

    th_err = out["theoretical_max_total_error"]
    if th_err is not None and not has_structural_mismatch and observed_abs_diff is not None:
        if not math.isfinite(observed_abs_diff):
            out["observed_nonfinite"] = (
                bool(has_nonfinite_mismatch)
                if has_nonfinite_mismatch is not None
                else True
            )
            out["exceeds_static_rounding_bound"] = True
        elif observed_abs_diff > th_err:
            out["exceeds_static_rounding_bound"] = True
    return out


def _detect_tf32_eligible_ops(
    mod_or_fn: Any,
    inp_pair: Any,
    dev_obj: torch.device,
    dev_idx: int,
    seed: int,
) -> bool:
    """Return True iff executing `mod_or_fn` dispatches at least one TF32-eligible matmul/conv op."""
    from torch.utils._python_dispatch import TorchDispatchMode

    tf32_ops = frozenset({"mm", "addmm", "bmm", "addbmm", "baddbmm", "matmul", "_convolution", "convolution", "linear"})
    found = [False]

    class _OpSniff(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types_arg: Any, args: Any = (), kwargs: Any = None) -> Any:
            raw_fn = str(getattr(func, "__name__", func)).lower()
            if "::" in raw_fn:
                raw_fn = raw_fn.split("::", 1)[1]
            elif raw_fn.startswith("aten."):
                raw_fn = raw_fn[5:]
            fn_name = raw_fn.split(".")[0]
            pkt_name = str(getattr(getattr(func, "overloadpacket", None), "_qualified_op_name", "") or "").lower()
            if "::" in pkt_name:
                pkt_name = pkt_name.split("::", 1)[1]
            if fn_name in tf32_ops or pkt_name in tf32_ops:
                found[0] = True
            return func(*args, **(kwargs or {}))

    try:
        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
            with _OpSniff():
                with torch.no_grad():
                    _call_model_with_example(mod_or_fn, inp_pair)
            _sync_device(dev_obj)
    except Exception:
        return False
    return found[0]


def _probe_tf32_causal_execution(
    make_fresh_probe: Callable[[], tuple[Any, Any]],
    ref_fp32_out_cpu: Any,
    *,
    dev_obj: torch.device,
    dev_idx: int,
    seed: int,
    rtol: float,
    atol: float,
) -> tuple[bool, bool | None, str | None]:
    """Causally intervene ONLY on TF32-eligible ATen ops (forcing IEEE FP32) while ambient Python TF32 flags stay enabled; executes two fresh isolated intervened runs sequentially so peak device memory stays at <= 1 model clone + 1 input graph."""
    from torch.utils._python_dispatch import TorchDispatchMode

    tf32_ops = frozenset({"mm", "addmm", "bmm", "addbmm", "baddbmm", "matmul", "_convolution", "convolution", "linear"})
    found = [False]

    class _StrictTF32OpOverride(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types_arg: Any, args: Any = (), kwargs: Any = None) -> Any:
            raw_fn = str(getattr(func, "__name__", func)).lower()
            if "::" in raw_fn:
                raw_fn = raw_fn.split("::", 1)[1]
            elif raw_fn.startswith("aten."):
                raw_fn = raw_fn[5:]
            fn_name = raw_fn.split(".")[0]
            pkt_name = str(getattr(getattr(func, "overloadpacket", None), "_qualified_op_name", "") or "").lower()
            if "::" in pkt_name:
                pkt_name = pkt_name.split("::", 1)[1]
            if fn_name not in tf32_ops and pkt_name not in tf32_ops:
                return func(*args, **(kwargs or {}))
            found[0] = True
            saved_mm = bool(torch.backends.cuda.matmul.allow_tf32)
            saved_cudnn = bool(torch.backends.cudnn.allow_tf32)
            saved_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision("highest")
                return func(*args, **(kwargs or {}))
            finally:
                if saved_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision(saved_prec)
                torch.backends.cuda.matmul.allow_tf32 = saved_mm
                torch.backends.cudnn.allow_tf32 = saved_cudnn

    def _run_once() -> tuple[bool, Any]:
        found[0] = False
        mod_p, inp_p = make_fresh_probe()
        try:
            with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                with _StrictTF32OpOverride():
                    with torch.no_grad():
                        out_p = _call_model_with_example(mod_p, inp_p)
                _sync_device(dev_obj)
            out_cpu = _to_cpu_detached_tree(out_p)
            del out_p
            return found[0], out_cpu
        finally:
            del inp_p, mod_p

    try:
        found_1, intervened_cpu = _run_once()
        intervened_agg = _aggregate_witnesses(
            _collect_tree_witnesses(ref_fp32_out_cpu, intervened_cpu, path="out", rtol=rtol, atol=atol)
        )
        passed_both = bool(found_1 and intervened_agg["passed"])
        if passed_both:
            found_2, intervened_cpu_2 = _run_once()
            intervened_agg_2 = _aggregate_witnesses(
                _collect_tree_witnesses(ref_fp32_out_cpu, intervened_cpu_2, path="out", rtol=rtol, atol=atol)
            )
            det_match_iv = bool(
                _aggregate_witnesses(_collect_tree_witnesses(intervened_cpu, intervened_cpu_2, path="out", rtol=0.0, atol=0.0))["passed"]
                and _trees_bit_exact_equal(intervened_cpu, intervened_cpu_2, allow_matching_nan=True)
            )
            passed_both = bool(found_2 and intervened_agg_2["passed"] and det_match_iv)
            found_1 = bool(found_1 and found_2)
        return found_1, passed_both, None
    except Exception as exc:
        return found[0], None, f"{type(exc).__name__}: {exc}"


def locate_operator_error(
    baseline: nn.Module | Callable[..., Any],
    candidate: nn.Module | Callable[..., Any],
    example_input: Any,
    *,
    dtype: Any = "bf16",
    backend: str | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    eval_mode: bool = True,
    seed: int = 0,
    max_module_probes: int = 64,
    causal_probes: int = 4,
    ptx_source: str | Path | None = None,
    triton_kernel: Any | None = None,
    fp_spec: str | list[dict[str, Any]] | None = None,
    allow_unisolated_callable: bool = False,
    allow_matching_nonfinite: bool = False,
) -> dict[str, Any]:
    """Localize where and why a candidate operator/module diverges numerically from `baseline`.

    Under default strict isolation (`allow_unisolated_callable=False`), caller
    modules and `example_input` are strictly unmutated (deep-cloned before
    execution); even with `allow_unisolated_callable=True`, cloning never
    mutates caller-owned containers in place.
    By default (`allow_matching_nonfinite=False`), matching NaN/Inf outputs fail closed
    (`SHARED_NONFINITE_OUTPUT`) consistent with Proofline's parity checks while still
    preserving NaN==NaN determinism; pass `allow_matching_nonfinite=True` for intentional
    masked `-inf`/NaN outputs.
    """
    def _safe_arg_repr(v: Any) -> str:
        if isinstance(v, int) and not isinstance(v, bool) and abs(v).bit_length() > 1000:
            sign = "-" if v < 0 else ""
            return f"<{sign}int bit_length={abs(v).bit_length()}>"
        return repr(v)

    if isinstance(max_module_probes, bool) or not isinstance(max_module_probes, int) or max_module_probes < 1 or max_module_probes > 512:
        raise ValueError(f"max_module_probes must be an integer in [1, 512], got {_safe_arg_repr(max_module_probes)}")
    if isinstance(causal_probes, bool) or not isinstance(causal_probes, int) or causal_probes < 0 or causal_probes > 20:
        raise ValueError(f"causal_probes must be an integer in [0, 20], got {_safe_arg_repr(causal_probes)}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= (2**64):
        raise ValueError(f"seed must be an integer in [0, 2**64 - 1], got {_safe_arg_repr(seed)}")
    if not isinstance(allow_matching_nonfinite, bool):
        raise ValueError(f"allow_matching_nonfinite must be a bool, got {allow_matching_nonfinite!r}")
    if not isinstance(allow_unisolated_callable, bool):
        raise ValueError(f"allow_unisolated_callable must be a bool, got {allow_unisolated_callable!r}")
    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")

    tdt, dk = _parse_bench_dtype_strict(dtype)
    def_rtol, def_atol = _default_tolerances(tdt)
    if rtol is not None and (isinstance(rtol, bool) or not isinstance(rtol, (int, float))):
        raise ValueError(f"rtol must be finite >= 0, got {_safe_arg_repr(rtol)}")
    if atol is not None and (isinstance(atol, bool) or not isinstance(atol, (int, float))):
        raise ValueError(f"atol must be finite >= 0, got {_safe_arg_repr(atol)}")
    try:
        eff_rtol = float(rtol) if rtol is not None else def_rtol
    except OverflowError as exc:
        raise ValueError(f"rtol must be finite >= 0, got {_safe_arg_repr(rtol)}") from exc
    try:
        eff_atol = float(atol) if atol is not None else def_atol
    except OverflowError as exc:
        raise ValueError(f"atol must be finite >= 0, got {_safe_arg_repr(atol)}") from exc
    if not math.isfinite(eff_rtol) or eff_rtol < 0.0:
        raise ValueError(f"rtol must be finite >= 0, got {_safe_arg_repr(rtol)}")
    if not math.isfinite(eff_atol) or eff_atol < 0.0:
        raise ValueError(f"atol must be finite >= 0, got {_safe_arg_repr(atol)}")

    if backend is None:
        dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        b_s = str(backend).strip().lower()
        if b_s in ("cpu", "cuda", "mps"):
            dev_obj = torch.device("cuda:0" if b_s == "cuda" else b_s)
        elif b_s.startswith("cuda:"):
            idx_s = b_s.split(":", 1)[1]
            if not idx_s.isdigit():
                raise ValueError(f"Unsupported backend={backend!r}")
            dev_obj = torch.device(f"cuda:{int(idx_s)}")
        else:
            raise ValueError(f"Unsupported backend={backend!r}")

    _validate_supported_input_graph(example_input)
    if isinstance(example_input, tuple) and _contains_tensor(example_input):
        raw_in_pair: tuple[Any, Any] = (example_input, {})
    elif isinstance(example_input, dict) and _contains_tensor(example_input):
        raw_in_pair = ((), example_input)
    elif torch.is_tensor(example_input):
        raw_in_pair = ((example_input,), {})
    else:
        pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
        raw_in_pair = (pos_meta, kw_meta)
    ref_in_tensors = _collect_all_reachable_tensors(raw_in_pair)
    if _has_overlapping_distinct_storages(ref_in_tensors):
        raise ValueError("Overlapping distinct tensor storages in example_input are not supported.")

    cand_fp32_rtol = eff_rtol
    cand_fp32_atol = eff_atol

    dev_idx = int(dev_obj.index or 0) if dev_obj.type == "cuda" else 0
    # Execute each isolated clone in a tight scope and immediately release device clones/inputs
    # after copying outputs to CPU so peak device memory stays at <= 1 model clone + 1 input graph.
    def _run_isolated_det_and_repeat(
        target_obj: nn.Module | Callable[..., Any],
        run_dt: torch.dtype,
        *,
        strict_fp32: bool,
    ) -> tuple[Any, dict[str, Any], bool | None, bool, Any, str, bool, bool]:
        mod2, _ = _clone_callable_isolated(
            target_obj, dev_obj, run_dt, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
        )
        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
            inp2 = _materialize_seeded_graph(raw_in_pair, dev_obj, run_dt, torch.Generator(device="cpu").manual_seed(seed))
            with (_strict_fp32_precision(dev_obj) if strict_fp32 else contextlib.nullcontext()):
                with torch.no_grad():
                    out2_cpu = _to_cpu_detached_tree(_call_model_with_example(mod2, inp2))
                _sync_device(dev_obj)
            del inp2
        del mod2

        mod1, iso_kind = _clone_callable_isolated(
            target_obj, dev_obj, run_dt, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
        )
        is_mod = isinstance(mod1, nn.Module)
        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
            inp1 = _materialize_seeded_graph(raw_in_pair, dev_obj, run_dt, torch.Generator(device="cpu").manual_seed(seed))
            with (_strict_fp32_precision(dev_obj) if strict_fp32 else contextlib.nullcontext()):
                with torch.no_grad():
                    out1_cpu = _to_cpu_detached_tree(_call_model_with_example(mod1, inp1))
                _sync_device(dev_obj)
            del inp1

        def _tree_contains_opaque_snapshot(val_o: Any) -> bool:
            seen_o: set[int] = set()
            q_o: list[Any] = [val_o]
            np_o = sys.modules.get("numpy")
            while q_o:
                cur_o = q_o.pop()
                if isinstance(cur_o, _OpaqueDetachedSnapshot):
                    return True
                oid_o = id(cur_o)
                if oid_o in seen_o:
                    continue
                if (
                    cur_o is None
                    or _type_is_any(cur_o, (bool, int, float, complex, str, bytes))
                    or torch.is_tensor(cur_o)
                    or isinstance(cur_o, (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType))
                ):
                    continue
                seen_o.add(oid_o)
                if np_o is not None and isinstance(cur_o, np_o.ndarray):
                    if cur_o.dtype.hasobject:
                        q_o.extend(cur_o.flat)
                    continue
                if np_o is not None and isinstance(cur_o, np_o.void):
                    if cur_o.dtype.names and cur_o.dtype.hasobject:
                        for fn_o in cur_o.dtype.names:
                            q_o.append(cur_o[fn_o])
                    continue
                if isinstance(cur_o, (tuple, list, set, frozenset, collections.deque)):
                    q_o.extend(_static_seq_iter(cur_o))
                    if _type_is_any(cur_o, (tuple, list, set, frozenset, collections.deque)):
                        continue
                elif isinstance(cur_o, dict):
                    for dk_o, dv_o in _static_dict_items(cur_o):
                        q_o.append(dk_o)
                        q_o.append(dv_o)
                    if _type_is_any(cur_o, (dict, collections.defaultdict, collections.OrderedDict)):
                        continue
                if dataclasses.is_dataclass(cur_o) and not isinstance(cur_o, type):
                    _m_o = object()
                    for f_o in dataclasses.fields(type(cur_o)):
                        fv_o = _safe_dc_field(cur_o, f_o.name, _m_o)
                        if fv_o is not _m_o:
                            q_o.append(fv_o)
                try:
                    od_o = object.__getattribute__(cur_o, "__dict__")
                except AttributeError:
                    od_o = None
                if isinstance(od_o, dict):
                    q_o.extend(v_o for _, v_o in _static_dict_items(od_o))
                for cls_mro in _safe_mro(cur_o):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                q_o.append(desc.__get__(cur_o, type(cur_o)))
                            except AttributeError:
                                pass
            return False

        det_ws_local = _collect_tree_witnesses(out1_cpu, out2_cpu, path="out", rtol=0.0, atol=0.0)
        det_agg_local = _aggregate_witnesses(det_ws_local)
        has_opaque_local = _tree_contains_opaque_snapshot(out1_cpu) or _tree_contains_opaque_snapshot(out2_cpu)
        if has_opaque_local:
            non_opaque_failed = any(
                (not bool(w.get("passed")))
                and not str(w.get("ref_value") or "").startswith("<uncopyable:")
                and not str(w.get("cand_value") or "").startswith("<uncopyable:")
                for w in det_ws_local
            )
            is_det: bool | None = False if non_opaque_failed else None
        else:
            is_det = bool(det_agg_local["passed"] and _trees_bit_exact_equal(out1_cpu, out2_cpu, allow_matching_nan=True))
        is_stateful = False
        out_rep_cpu: Any = None
        if is_det is True:
            with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                inp_rep = _materialize_seeded_graph(raw_in_pair, dev_obj, run_dt, torch.Generator(device="cpu").manual_seed(seed))
                with (_strict_fp32_precision(dev_obj) if strict_fp32 else contextlib.nullcontext()):
                    with torch.no_grad():
                        out_rep_cpu = _to_cpu_detached_tree(_call_model_with_example(mod1, inp_rep))
                    _sync_device(dev_obj)
                del inp_rep
            same_agg_local = _aggregate_witnesses(
                _collect_tree_witnesses(out1_cpu, out_rep_cpu, path="out", rtol=0.0, atol=0.0)
            )
            if _tree_contains_opaque_snapshot(out_rep_cpu):
                has_opaque_local = True
                is_stateful = False
            else:
                is_stateful = not bool(
                    same_agg_local["passed"] and _trees_bit_exact_equal(out1_cpu, out_rep_cpu, allow_matching_nan=True)
                )
        del mod1
        return out1_cpu, det_agg_local, is_det, is_stateful, out_rep_cpu, iso_kind, is_mod, has_opaque_local

    (
        ref_out_fp32_cpu,
        ref_det_agg,
        baseline_deterministic,
        baseline_fp32_stateful,
        ref_out_fp32_rep_cpu,
        _ref_iso_kind,
        ref_is_module,
        base_fp32_has_opaque,
    ) = _run_isolated_det_and_repeat(baseline, torch.float32, strict_fp32=True)

    _empty_capture_meta: dict[str, Any] = {
        "total_modules": 0,
        "total_child_modules": 0,
        "hooked_modules": 0,
        "hooked_child_modules": 0,
        "omitted_child_modules": 0,
        "truncated": False,
    }
    if ref_is_module:
        ref_mod_hooked, _ = _clone_callable_isolated(
            baseline, dev_obj, torch.float32, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
        )
        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
            inp_ref_hook = _materialize_seeded_graph(raw_in_pair, dev_obj, torch.float32, torch.Generator(device="cpu").manual_seed(seed))
            with _strict_fp32_precision(dev_obj):
                _, ref_layer_recs, ref_capture_meta = _run_hooked_capture(
                    ref_mod_hooked, inp_ref_hook, dev_obj=dev_obj, max_modules=max_module_probes
                )
            del inp_ref_hook
        del ref_mod_hooked
    else:
        ref_layer_recs = []
        ref_capture_meta = dict(_empty_capture_meta)

    (
        base_low_cpu,
        base_low_det_agg,
        baseline_low_deterministic,
        baseline_low_stateful,
        base_low_rep_cpu,
        _base_low_iso_kind,
        _base_low_is_mod,
        base_low_has_opaque,
    ) = _run_isolated_det_and_repeat(baseline, tdt, strict_fp32=False)
    baseline_stateful_across_calls = bool(baseline_fp32_stateful or baseline_low_stateful)

    # Compare two identical UNHOOKED runs for determinism & ground-truth outputs (never mix hooked vs unhooked).
    (
        cand_out_low_cpu,
        det_agg,
        deterministic,
        cand_low_stateful,
        cand_out_low_rep_cpu,
        cand_iso_kind,
        cand_is_module,
        cand_low_has_opaque,
    ) = _run_isolated_det_and_repeat(candidate, tdt, strict_fp32=False)

    if cand_is_module:
        cand_mod_hooked, _ = _clone_callable_isolated(
            candidate, dev_obj, tdt, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
        )
        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
            inp_cand_hook = _materialize_seeded_graph(raw_in_pair, dev_obj, tdt, torch.Generator(device="cpu").manual_seed(seed))
            _, cand_layer_recs, cand_capture_meta = _run_hooked_capture(
                cand_mod_hooked, inp_cand_hook, dev_obj=dev_obj, max_modules=max_module_probes
            )
            del inp_cand_hook
        del cand_mod_hooked
    else:
        cand_layer_recs = []
        cand_capture_meta = dict(_empty_capture_meta)
    trace_truncated = bool(ref_capture_meta["truncated"] or cand_capture_meta["truncated"])

    # Global output comparisons: (a) cand vs strict FP32 ref, (b) cand vs same-dtype base
    vs_fp32_list = _collect_tree_witnesses(ref_out_fp32_cpu, cand_out_low_cpu, path="out", rtol=eff_rtol, atol=eff_atol)
    vs_fp32_agg = _aggregate_witnesses(vs_fp32_list)

    vs_same_list = _collect_tree_witnesses(base_low_cpu, cand_out_low_cpu, path="out", rtol=eff_rtol, atol=eff_atol)
    vs_same_agg = _aggregate_witnesses(vs_same_list)

    # Candidate promoted to strict IEEE FP32 (2 isolated runs to verify determinism before confirming formula bugs)
    (
        cand_fp32_cpu,
        cand_fp32_det_agg,
        cand_fp32_deterministic,
        cand_fp32_stateful,
        cand_fp32_rep_cpu,
        _cand_fp32_iso_kind,
        _cand_fp32_is_mod,
        cand_fp32_has_opaque,
    ) = _run_isolated_det_and_repeat(candidate, torch.float32, strict_fp32=True)
    has_opaque_output = bool(
        base_fp32_has_opaque or base_low_has_opaque or cand_low_has_opaque or cand_fp32_has_opaque
    )
    cand_stateful_across_calls = bool(cand_low_stateful or cand_fp32_stateful)
    cand_fp32_list = _collect_tree_witnesses(ref_out_fp32_cpu, cand_fp32_cpu, path="out", rtol=cand_fp32_rtol, atol=cand_fp32_atol)
    cand_fp32_agg = _aggregate_witnesses(cand_fp32_list)
    vs_fp32_rep_agg = (
        _aggregate_witnesses(
            _collect_tree_witnesses(ref_out_fp32_rep_cpu, cand_out_low_rep_cpu, path="out", rtol=eff_rtol, atol=eff_atol)
        )
        if (baseline_deterministic is True and deterministic is True)
        else None
    )
    vs_same_rep_agg = (
        _aggregate_witnesses(
            _collect_tree_witnesses(base_low_rep_cpu, cand_out_low_rep_cpu, path="out", rtol=eff_rtol, atol=eff_atol)
        )
        if (baseline_low_deterministic is True and deterministic is True)
        else None
    )
    cand_fp32_rep_agg = (
        _aggregate_witnesses(
            _collect_tree_witnesses(ref_out_fp32_rep_cpu, cand_fp32_rep_cpu, path="out", rtol=cand_fp32_rtol, atol=cand_fp32_atol)
        )
        if (baseline_deterministic and cand_fp32_deterministic)
        else None
    )
    vs_fp32_rep_passed = bool(vs_fp32_rep_agg["passed"]) if vs_fp32_rep_agg is not None else True
    vs_same_rep_passed = bool(vs_same_rep_agg["passed"]) if vs_same_rep_agg is not None else True
    cand_fp32_rep_passed = bool(cand_fp32_rep_agg["passed"]) if cand_fp32_rep_agg is not None else True
    statefulness_mismatch = bool(cand_stateful_across_calls != baseline_stateful_across_calls)
    any_stateful_across_calls = bool(cand_stateful_across_calls or baseline_stateful_across_calls)
    rep_degraded = bool(
        (vs_fp32_agg["passed"] and not vs_fp32_rep_passed)
        or (vs_same_agg["passed"] and not vs_same_rep_passed)
        or (cand_fp32_agg["passed"] and not cand_fp32_rep_passed)
    )
    # Stateless models reproduce Call 1 verbatim on Call 2, so Call-2 failures there are Call-1 bugs, not stateful drift.
    repeated_call_consistent = bool(
        not statefulness_mismatch and not (any_stateful_across_calls and rep_degraded)
    )

    # Layer-by-layer error localization + causal counterfactual substitution (when modules align)
    layer_rows: list[dict[str, Any]] = []
    alignment_mode = "non_module_callable"
    first_divergence_layer: dict[str, Any] | None = None
    worst_amplifier_layer: dict[str, Any] | None = None
    causal_interventions: list[dict[str, Any]] = []

    def _row_amp_sort_key(r: Mapping[str, Any]) -> tuple[int, float, float, int]:
        ar = r.get("amplification_ratio")
        dn = r.get("delta_norm_violation")
        dn_f = float("inf") if dn == float("inf") else (float(dn) if dn is not None else -1.0)
        if ar is None:
            return (0, -1.0, dn_f, -int(r["order"]))
        if ar == float("inf"):
            return (2, float("inf"), dn_f, -int(r["order"]))
        return (1, float(ar), dn_f, -int(r["order"]))

    if ref_layer_recs and cand_layer_recs and cand_is_module:
        layer_rows, alignment_mode = _compare_layer_traces(ref_layer_recs, cand_layer_recs, rtol=eff_rtol, atol=eff_atol)
        if alignment_mode == "matched_module_path" and not vs_fp32_agg["passed"] and baseline_deterministic and deterministic and not trace_truncated:
            paired_rows = [r for r in layer_rows if not r.get("call_count_mismatch")]
            non_root_rows = [r for r in paired_rows if not bool(r.get("is_root", False))]
            unaligned_non_root_rows = [r for r in layer_rows if r.get("call_count_mismatch") and not bool(r.get("is_root", False))]
            root_rows = [r for r in paired_rows if bool(r.get("is_root", False))]
            _INTERNAL_ROW_KEYS = ("_ref_out_cpu", "_ref_raw_in_cpu", "ref_pre_occ_idx")
            # Priority: (1) paired non-root originating divergence, (2) unaligned structural
            # non-root divergence (cand_only_module / ref_only_module / extra/missing call), (3) <root>.
            for row in non_root_rows:
                if row["incoming_passed"] and (not row["output_passed"]):
                    first_divergence_layer = {k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS}
                    break
            causal_probes_used = 0
            if first_divergence_layer is None and unaligned_non_root_rows and causal_probes > 0:
                orig_abs_u = vs_fp32_agg["max_abs_diff"]
                orig_nv_u = float(vs_fp32_agg["max_norm_violation"])
                orig_nf_u = int(vs_fp32_agg["nonfinite_mismatch_count"])
                orig_fin_fail_u = int(vs_fp32_agg.get("n_fail_finite") or 0)

                def _unaligned_row_is_causal_or_active(u_row: Mapping[str, Any]) -> bool:
                    mk_u = str(u_row.get("mismatch_kind") or "")
                    target_path_u = str(u_row["path"])
                    target_occ_u = int(u_row.get("occ_idx", 0))
                    is_cand_side = mk_u in ("cand_only_module", "extra_cand_call")
                    is_ref_side = mk_u in ("ref_only_module", "missing_cand_call")
                    if not (is_cand_side or is_ref_side):
                        return False
                    probe_src = candidate if is_cand_side else baseline
                    probe_dt = tdt if is_cand_side else torch.float32
                    probe_strict = not is_cand_side
                    if not (deterministic and baseline_deterministic):
                        return False
                    try:
                        p_mod, _ = _clone_callable_isolated(
                            probe_src, dev_obj, probe_dt, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
                        )
                    except Exception:
                        return False
                    if not isinstance(p_mod, nn.Module):
                        del p_mod
                        return False
                    tgt_sub = next(
                        (sub for nm, sub in _iter_named_modules_static(p_mod) if nm == target_path_u),
                        None,
                    )
                    if tgt_sub is None:
                        del p_mod
                        return False
                    seen_u = [0]
                    bypassed_u = [False]
                    can_bypass_u = [False]

                    def _byp_kw(_m: nn.Module, a_h: tuple[Any, ...], kw_h: dict[str, Any], out_h: Any) -> Any:
                        cur = seen_u[0]
                        seen_u[0] = cur + 1
                        if cur != target_occ_u:
                            return out_h
                        if len(a_h) == 1 and not kw_h:
                            can_bypass_u[0] = True
                            bypassed_u[0] = True
                            return a_h[0]
                        if len(a_h) == 0 and len(kw_h) == 1:
                            can_bypass_u[0] = True
                            bypassed_u[0] = True
                            return next(iter(kw_h.values()))
                        return out_h

                    def _byp_leg(_m: nn.Module, a_h: tuple[Any, ...], out_h: Any) -> Any:
                        cur = seen_u[0]
                        seen_u[0] = cur + 1
                        if cur != target_occ_u:
                            return out_h
                        if len(a_h) == 1:
                            can_bypass_u[0] = True
                            bypassed_u[0] = True
                            return a_h[0]
                        return out_h

                    try:
                        h_u = tgt_sub.register_forward_hook(_byp_kw, with_kwargs=True)
                    except TypeError:
                        h_u = tgt_sub.register_forward_hook(_byp_leg)
                    try:
                        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                            p_inp = _materialize_seeded_graph(
                                raw_in_pair, dev_obj, probe_dt, torch.Generator(device="cpu").manual_seed(seed)
                            )
                            try:
                                with (_strict_fp32_precision(dev_obj) if probe_strict else contextlib.nullcontext()):
                                    with torch.no_grad():
                                        byp_out_cpu = _to_cpu_detached_tree(_call_model_with_example(p_mod, p_inp))
                                    _sync_device(dev_obj)
                            finally:
                                del p_inp
                    except Exception:
                        # A downstream shape/runtime exception on bypass only proves dataflow/shape dependence,
                        # NEVER that this unaligned module caused the numerical error -> fail closed.
                        return False
                    finally:
                        h_u.remove()
                        del p_mod
                    if not (bypassed_u[0] and can_bypass_u[0]):
                        return False
                    cmp_a = ref_out_fp32_cpu if is_cand_side else byp_out_cpu
                    cmp_b = byp_out_cpu if is_cand_side else cand_out_low_cpu
                    byp_witnesses = _collect_tree_witnesses(cmp_a, cmp_b, path="out", rtol=eff_rtol, atol=eff_atol)
                    byp_agg = _aggregate_witnesses(byp_witnesses)
                    byp_has_struct = any(
                        w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch")
                        for w in byp_witnesses
                    )
                    if (not byp_agg["passed"]) and byp_has_struct:
                        return False
                    if bool(byp_agg["passed"]):
                        return True
                    byp_nf = int(byp_agg["nonfinite_mismatch_count"])
                    byp_fin_fail = int(byp_agg.get("n_fail_finite") or 0)
                    orig_tot_fail_u = orig_nf_u + orig_fin_fail_u
                    byp_tot_fail = byp_nf + byp_fin_fail
                    if (
                        orig_nf_u > 0
                        and byp_nf < orig_nf_u
                        and orig_tot_fail_u > 0
                        and byp_tot_fail < orig_tot_fail_u
                        and (1.0 - (float(byp_tot_fail) / float(orig_tot_fail_u))) >= 0.5
                    ):
                        return True
                    if byp_nf > 0:
                        return False
                    byp_abs = byp_agg["max_abs_diff"]
                    if (
                        orig_abs_u is not None
                        and math.isfinite(orig_abs_u)
                        and orig_abs_u > 0.0
                        and byp_abs is not None
                        and math.isfinite(byp_abs)
                        and ((orig_abs_u - byp_abs) / orig_abs_u) >= 0.5
                    ):
                        return True
                    byp_nv = float(byp_agg["max_norm_violation"])
                    if math.isfinite(orig_nv_u) and orig_nv_u > 0.0 and math.isfinite(byp_nv) and ((orig_nv_u - byp_nv) / orig_nv_u) >= 0.5:
                        return True
                    return False

                for row in unaligned_non_root_rows:
                    if causal_probes_used >= causal_probes:
                        break
                    if row["incoming_passed"] and (not row["output_passed"]):
                        causal_probes_used += 1
                        if _unaligned_row_is_causal_or_active(row):
                            first_divergence_layer = {k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS}
                            break
            if first_divergence_layer is None and (not trace_truncated):
                for row in root_rows:
                    if row["incoming_passed"] and (not row["output_passed"]):
                        first_divergence_layer = {k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS}
                        break
            failing_rows = [r for r in paired_rows if (not r["output_passed"]) and bool(r.get("kwargs_captured", True))]
            non_root_failing_paired = [
                r for r in failing_rows
                if (not bool(r.get("is_root", False))) and r.get("delta_norm_violation") is not None
            ]
            non_root_strictly_amp = [
                r for r in non_root_failing_paired
                if (float(r.get("delta_norm_violation") or 0.0) > 0.0)
                or (r.get("amplification_ratio") is not None and float(r["amplification_ratio"]) > 1.0)
            ]
            root_failing_paired = [
                r for r in failing_rows
                if bool(r.get("is_root", False)) and r.get("delta_norm_violation") is not None
            ]
            non_root_failing = [r for r in failing_rows if not bool(r.get("is_root", False))]
            if trace_truncated:
                amp_pool: list[dict[str, Any]] = []
            else:
                amp_pool = (
                    non_root_strictly_amp
                    or root_failing_paired
                    or non_root_failing_paired
                    or non_root_failing
                    or failing_rows
                )
            if amp_pool:
                worst_r = max(amp_pool, key=_row_amp_sort_key)
                worst_amplifier_layer = {k: v for k, v in worst_r.items() if k not in _INTERNAL_ROW_KEYS}

            rem_probes_main = max(0, int(causal_probes) - causal_probes_used)
            if deterministic and baseline_deterministic and rem_probes_main > 0:
                suspects: list[Mapping[str, Any]] = []
                seen_occ: set[tuple[bool, str, int]] = set()
                # Causal output substitution (`do(out_L = ref_out_L)`) only isolates layer L as
                # a culprit when L's incoming activations already matched reference (`incoming_passed=True`);
                # substituting a downstream layer whose inputs already diverged erases upstream error too.
                if first_divergence_layer is not None and not bool(first_divergence_layer.get("is_root", False)):
                    fd_key = (False, str(first_divergence_layer["path"]), int(first_divergence_layer.get("occ_idx", 0)))
                    match_fd = next(
                        (
                            r
                            for r in paired_rows
                            if (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0))) == fd_key
                        ),
                        None,
                    )
                    if match_fd is not None and match_fd.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT:
                        suspects.append(match_fd)
                        seen_occ.add(fd_key)
                non_root_originating = [r for r in non_root_failing if bool(r.get("incoming_passed"))]
                for r in sorted(non_root_originating, key=_row_amp_sort_key, reverse=True):
                    if len(suspects) >= rem_probes_main:
                        break
                    r_key = (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0)))
                    if r_key not in seen_occ and r.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT:
                        suspects.append(r)
                        seen_occ.add(r_key)
                for susp in suspects[:rem_probes_main]:
                    causal_probes_used += 1
                    sub_res = _run_causal_substitution_probe(
                        lambda: _clone_callable_isolated(
                            candidate, dev_obj, tdt, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
                        )[0],
                        lambda: _materialize_seeded_graph(raw_in_pair, dev_obj, tdt, torch.Generator(device="cpu").manual_seed(seed)),
                        ref_out_fp32_cpu,
                        str(susp["path"]),
                        int(susp.get("occ_idx", 0)),
                        susp["_ref_out_cpu"],
                        dev_obj=dev_obj,
                        dev_idx=dev_idx,
                        seed=seed,
                        orig_abs_diff=vs_fp32_agg["max_abs_diff"],
                        orig_norm_violation=float(vs_fp32_agg["max_norm_violation"]),
                        orig_nonfinite_mismatch_count=int(vs_fp32_agg["nonfinite_mismatch_count"]),
                        orig_n_fail_finite=int(vs_fp32_agg.get("n_fail_finite") or 0),
                        rtol=eff_rtol,
                        atol=eff_atol,
                        ref_raw_in_cpu=susp.get("_ref_raw_in_cpu", _NO_REF_ACT),
                        incoming_exact_match=bool(susp.get("incoming_exact_match", False)),
                        target_pre_occ_idx=int(susp.get("pre_occ_idx", susp.get("occ_idx", 0))),
                        target_is_root=bool(susp.get("is_root", False)),
                        make_fresh_ref=(
                            (
                                lambda: _clone_callable_isolated(
                                    baseline, dev_obj, torch.float32, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
                                )[0]
                            )
                            if ref_is_module
                            else None
                        ),
                        make_fresh_ref_inp=(
                            (
                                lambda: _materialize_seeded_graph(
                                    raw_in_pair, dev_obj, torch.float32, torch.Generator(device="cpu").manual_seed(seed)
                                )
                            )
                            if ref_is_module
                            else None
                        ),
                        ref_pre_occ_idx=int(susp.get("ref_pre_occ_idx", susp.get("pre_occ_idx", susp.get("occ_idx", 0)))),
                    )
                    if sub_res is not None:
                        causal_interventions.append(sub_res)
                # If a first-divergence suspect turned out to be an amplifier of a sub-tolerance or signed-zero
                # upstream discrepancy, backtrack within the remaining causal_probes budget to locate the true origin.
                rem_causal_budget = max(0, int(causal_probes) - causal_probes_used)
                if (
                    rem_causal_budget > 0
                    and any(c.get("upstream_input_explains_error") for c in causal_interventions)
                    and not any(c.get("causal_culprit_verified") for c in causal_interventions)
                ):
                    amp_paths = {
                        (bool(c.get("is_root", False)), str(c["module_path"]), int(c.get("occ_idx", 0)))
                        for c in causal_interventions
                        if c.get("upstream_input_explains_error")
                    }
                    max_amp_order = max(
                        (
                            int(r["order"])
                            for r in paired_rows
                            if (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0))) in amp_paths
                        ),
                        default=10**9,
                    )
                    upstream_cands = [
                        r
                        for r in non_root_rows
                        if int(r["order"]) < max_amp_order
                        and bool(r.get("incoming_passed"))
                        and (
                            (r.get("output_norm_violation") or 0.0) > 0.0
                            or (r.get("output_max_abs_diff") or 0.0) > 0.0
                            or not bool(r.get("output_exact_match", True))
                        )
                        and (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0))) not in seen_occ
                        and r.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT
                    ]
                    upstream_cands.sort(key=lambda r: (0 if r.get("incoming_exact_match") else 1, int(r["order"])))
                    for up_r in upstream_cands[:rem_causal_budget]:
                        sub_up = _run_causal_substitution_probe(
                            lambda: _clone_callable_isolated(
                                candidate, dev_obj, tdt, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
                            )[0],
                            lambda: _materialize_seeded_graph(raw_in_pair, dev_obj, tdt, torch.Generator(device="cpu").manual_seed(seed)),
                            ref_out_fp32_cpu,
                            str(up_r["path"]),
                            int(up_r.get("occ_idx", 0)),
                            up_r["_ref_out_cpu"],
                            dev_obj=dev_obj,
                            dev_idx=dev_idx,
                            seed=seed,
                            orig_abs_diff=vs_fp32_agg["max_abs_diff"],
                            orig_norm_violation=float(vs_fp32_agg["max_norm_violation"]),
                            orig_nonfinite_mismatch_count=int(vs_fp32_agg["nonfinite_mismatch_count"]),
                            orig_n_fail_finite=int(vs_fp32_agg.get("n_fail_finite") or 0),
                            rtol=eff_rtol,
                            atol=eff_atol,
                            ref_raw_in_cpu=up_r.get("_ref_raw_in_cpu", _NO_REF_ACT),
                            incoming_exact_match=bool(up_r.get("incoming_exact_match", False)),
                            target_pre_occ_idx=int(up_r.get("pre_occ_idx", up_r.get("occ_idx", 0))),
                            target_is_root=bool(up_r.get("is_root", False)),
                            make_fresh_ref=(
                                (
                                    lambda: _clone_callable_isolated(
                                        baseline, dev_obj, torch.float32, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
                                    )[0]
                                )
                                if ref_is_module
                                else None
                            ),
                            make_fresh_ref_inp=(
                                (
                                    lambda: _materialize_seeded_graph(
                                        raw_in_pair, dev_obj, torch.float32, torch.Generator(device="cpu").manual_seed(seed)
                                    )
                                )
                                if ref_is_module
                                else None
                            ),
                            ref_pre_occ_idx=int(up_r.get("ref_pre_occ_idx", up_r.get("pre_occ_idx", up_r.get("occ_idx", 0)))),
                        )
                        if sub_up is not None:
                            causal_interventions.append(sub_up)
                            if sub_up.get("causal_culprit_verified"):
                                break

    # Controlled TF32 probe on CUDA: causally force TF32-eligible ops to strict IEEE FP32 while ambient TF32 flags stay on
    tf32_caused: bool | None = None
    tf32_probe_error: str | None = None
    ambient_tf32_enabled = False
    if (
        dev_obj.type == "cuda"
        and tdt == torch.float32
        and not vs_fp32_agg["passed"]
        and cand_fp32_agg["passed"]
        and deterministic is True
        and baseline_deterministic is True
        and cand_fp32_deterministic is True
    ):
        ambient_tf32_enabled = bool(
            getattr(torch.backends.cuda.matmul, "allow_tf32", False)
            or getattr(torch.backends.cudnn, "allow_tf32", False)
            or (hasattr(torch, "get_float32_matmul_precision") and torch.get_float32_matmul_precision() != "highest")
        )
        if ambient_tf32_enabled:
            def _make_one_tf32_probe() -> tuple[Any, Any]:
                m_tf, _ = _clone_callable_isolated(
                    candidate, dev_obj, torch.float32, eval_mode=eval_mode, allow_unisolated_callable=allow_unisolated_callable
                )
                with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                    i_tf = _materialize_seeded_graph(
                        raw_in_pair, dev_obj, torch.float32, torch.Generator(device="cpu").manual_seed(seed)
                    )
                return m_tf, i_tf

            _has_tf32_ops, tf32_exec_caused, tf32_probe_error = _probe_tf32_causal_execution(
                _make_one_tf32_probe,
                ref_out_fp32_cpu,
                dev_obj=dev_obj,
                dev_idx=dev_idx,
                seed=seed,
                rtol=eff_rtol,
                atol=eff_atol,
            )
            tf32_caused = tf32_exec_caused
        else:
            tf32_caused = False

    has_struct_mm = any(
        w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch") for w in vs_fp32_list
    )
    obs_diff_for_static: float | None = (
        None
        if (has_struct_mm or vs_fp32_agg["max_abs_diff"] is None)
        else float(vs_fp32_agg["max_abs_diff"])
    )
    static_check = _run_ptx_static_error_check(
        ptx_source=ptx_source,
        triton_kernel=triton_kernel,
        fp_spec=fp_spec,
        dtype_key=dk,
        rtol=eff_rtol,
        atol=eff_atol,
        observed_abs_diff=obs_diff_for_static,
        has_structural_mismatch=has_struct_mm,
        has_nonfinite_mismatch=(int(vs_fp32_agg["nonfinite_mismatch_count"]) > 0),
    )

    # Root-cause attribution
    static_bound_exceeded = bool(
        static_check is not None
        and static_check.get("exceeds_static_rounding_bound")
        and not static_check.get("observed_nonfinite")
    )
    static_high_findings = (
        [
            sf
            for sf in (static_check.get("findings") or [])
            if isinstance(sf, Mapping) and str(sf.get("severity") or "").strip().lower() == "high"
        ]
        if static_check is not None
        else []
    )
    has_static_high_finding = bool(static_high_findings)
    has_static_incomplete = bool(
        static_check is not None
        and (
            static_check.get("analysis_complete") is False
            or static_check.get("budget_exhausted") is True
            or str(static_check.get("status") or "pass").strip().lower() not in ("pass", "warn")
        )
    )
    shared_nonfinite_count = (
        int(vs_fp32_agg.get("nan_count") or 0)
        + int(vs_fp32_agg.get("inf_count") or 0)
        + int(vs_fp32_agg.get("ref_nan_count") or 0)
        + int(vs_fp32_agg.get("ref_inf_count") or 0)
        + int(vs_same_agg.get("nan_count") or 0)
        + int(vs_same_agg.get("inf_count") or 0)
        + int(vs_same_agg.get("ref_nan_count") or 0)
        + int(vs_same_agg.get("ref_inf_count") or 0)
        + int(cand_fp32_agg.get("nan_count") or 0)
        + int(cand_fp32_agg.get("inf_count") or 0)
        + int(cand_fp32_agg.get("ref_nan_count") or 0)
        + int(cand_fp32_agg.get("ref_inf_count") or 0)
    )
    if any_stateful_across_calls:
        for _rep_agg in (vs_fp32_rep_agg, vs_same_rep_agg, cand_fp32_rep_agg):
            if _rep_agg is not None:
                shared_nonfinite_count += (
                    int(_rep_agg.get("nan_count") or 0)
                    + int(_rep_agg.get("inf_count") or 0)
                    + int(_rep_agg.get("ref_nan_count") or 0)
                    + int(_rep_agg.get("ref_inf_count") or 0)
                )
    has_shared_nonfinite = bool(shared_nonfinite_count > 0)
    overall_passed = bool(
        vs_fp32_agg["passed"]
        and vs_same_agg["passed"]
        and cand_fp32_agg["passed"]
        and (deterministic is True)
        and (cand_fp32_deterministic is True)
        and (baseline_deterministic is True)
        and (baseline_low_deterministic is True)
        and not has_opaque_output
        and repeated_call_consistent
        and not static_bound_exceeded
        and not has_static_high_finding
        and not has_static_incomplete
        and (allow_matching_nonfinite or not has_shared_nonfinite)
    )
    causes: list[dict[str, Any]] = []
    if not overall_passed:
        if baseline_deterministic is False:
            rdet_abs = ref_det_agg["max_abs_diff"]
            rdet_desc = f"{rdet_abs:.4g}" if rdet_abs is not None else "shape/nonfinite_mismatch"
            causes.append(
                {
                    "cause": "BASELINE_NON_DETERMINISTIC",
                    "confidence": "CONFIRMED",
                    "detail": (
                        f"Two identical strict-FP32 baseline runs on fresh isolated instances disagreed (max_abs_diff={rdet_desc}); "
                        "cannot attribute discrepancy to a candidate formula bug while the reference baseline is non-deterministic."
                    ),
                }
            )
        if deterministic is False:
            det_abs = det_agg["max_abs_diff"]
            det_desc = f"{det_abs:.4g}" if det_abs is not None else "shape/nonfinite_mismatch"
            causes.append(
                {
                    "cause": "NON_DETERMINISTIC_OR_RACE",
                    "confidence": "CONFIRMED",
                    "detail": (
                        f"Two identical candidate runs on fresh isolated instances disagreed (max_abs_diff={det_desc}); "
                        "indicates race condition, atomic non-determinism, uninitialized memory, or unisolated shared-state mutation."
                    ),
                }
            )
        elif cand_fp32_deterministic is False:
            fdet_abs = cand_fp32_det_agg["max_abs_diff"]
            fdet_desc = f"{fdet_abs:.4g}" if fdet_abs is not None else "shape/nonfinite_mismatch"
            causes.append(
                {
                    "cause": "NON_DETERMINISTIC_OR_RACE",
                    "confidence": "CONFIRMED",
                    "detail": (
                        f"Two identical strict-FP32 candidate runs disagreed (max_abs_diff={fdet_desc}); "
                        "cannot confirm a deterministic formula bug while the strict-FP32 candidate path is non-deterministic."
                    ),
                }
            )
        if has_opaque_output:
            causes.append(
                {
                    "cause": "UNCOPYABLE_OPAQUE_OUTPUT",
                    "confidence": "CONFIRMED",
                    "detail": (
                        "Model output contains an uncopyable/opaque object whose snapshot fell back to "
                        "`_OpaqueDetachedSnapshot`; failing closed because determinism and numerical parity cannot be verified."
                    ),
                }
            )
        if not repeated_call_consistent:
            causes.append(
                {
                    "cause": "STATEFUL_MUTATION_ACROSS_CALLS",
                    "confidence": "CONFIRMED",
                    "detail": (
                        f"Repeated invocation on the same instance diverged across calls "
                        f"(candidate_stateful={cand_stateful_across_calls}, baseline_stateful={baseline_stateful_across_calls}, "
                        f"vs_fp32_rep_passed={vs_fp32_rep_passed}, vs_same_rep_passed={vs_same_rep_passed}, cand_fp32_rep_passed={cand_fp32_rep_passed})."
                    ),
                }
            )
        if baseline_deterministic is not True or has_opaque_output:
            pass
        elif cand_fp32_deterministic is not True:
            pass
        elif not cand_fp32_agg["passed"]:
            c32_ref_nf = int(cand_fp32_agg.get("ref_nan_count") or 0) + int(cand_fp32_agg.get("ref_inf_count") or 0)
            c32_has_definite_bug = any(
                (not bool(w.get("passed")))
                and (
                    w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch")
                    or (int(w.get("ref_nan_count") or 0) + int(w.get("ref_inf_count") or 0)) == 0
                    or int(w.get("n_fail_finite") or 0) > 0
                    or int(w.get("ref_finite_cand_nonfinite_count") or 0) > 0
                )
                for w in cand_fp32_list
            )
            if c32_ref_nf > 0 and not c32_has_definite_bug:
                causes.append(
                    {
                        "cause": "REFERENCE_NONFINITE_UNRESOLVED",
                        "confidence": "INCONCLUSIVE",
                        "detail": (
                            f"Strict IEEE FP32 reference itself produced {c32_ref_nf} nonfinite value(s) "
                            f"(ref_nan={cand_fp32_agg.get('ref_nan_count', 0)}, ref_inf={cand_fp32_agg.get('ref_inf_count', 0)}; "
                            f"cand_nan={cand_fp32_agg.get('nan_count', 0)}, cand_inf={cand_fp32_agg.get('inf_count', 0)}); "
                            "cannot confirm a candidate formula bug when the strict FP32 reference output is nonfinite."
                        ),
                    }
                )
            else:
                c32_abs = cand_fp32_agg["max_abs_diff"]
                c32_str = f"{c32_abs:.4g}" if c32_abs is not None else "nonfinite_or_shape_mismatch"
                causes.append(
                    {
                        "cause": "SEMANTIC_OR_FORMULA_BUG",
                        "confidence": "CONFIRMED",
                        "detail": (
                            f"Candidate STILL diverges under strict IEEE FP32 (allow_tf32=False, highest) "
                            f"with max_abs_diff={c32_str}, norm_violation={cand_fp32_agg['max_norm_violation']:.4g}; "
                            "cannot be blamed on BF16/FP16/TF32 rounding."
                        ),
                    }
                )
        elif not vs_fp32_agg["passed"]:
            if has_struct_mm:
                causes.append(
                    {
                        "cause": "SEMANTIC_OR_FORMULA_BUG",
                        "confidence": "CONFIRMED",
                        "detail": (
                            f"Candidate produced a structural/shape/dtype mismatch in {dk} despite passing in strict FP32; "
                            "indicates dtype-dependent control flow or structural defect rather than rounding loss."
                        ),
                    }
                )
            elif tf32_caused is True:
                causes.append(
                    {
                        "cause": "TF32_MANTISSA_TRUNCATION",
                        "confidence": "CONFIRMED",
                        "detail": "Error clears when TF32-eligible matmul/conv ops are forced to strict IEEE FP32; caused by TF32 10-bit mantissa truncation.",
                    }
                )
            elif tf32_probe_error is not None:
                causes.append(
                    {
                        "cause": "TF32_OR_PRECISION_UNVERIFIED",
                        "confidence": "INCONCLUSIVE",
                        "detail": (
                            f"Candidate failed under ambient CUDA FP32/TF32 and passed under strict FP32, "
                            f"but TF32 dispatch intervention probe failed ({tf32_probe_error}); cannot confirm or rule out TF32."
                        ),
                    }
                )
            elif int(vs_fp32_agg["nonfinite_mismatch_count"]) > 0:
                cand_nf_tot = int(vs_fp32_agg["nan_count"]) + int(vs_fp32_agg["inf_count"])
                ref_nf_tot = int(vs_fp32_agg.get("ref_nan_count") or 0) + int(vs_fp32_agg.get("ref_inf_count") or 0)
                c32_any_nf = (
                    int(cand_fp32_agg.get("ref_nan_count") or 0)
                    + int(cand_fp32_agg.get("ref_inf_count") or 0)
                    + int(cand_fp32_agg.get("nan_count") or 0)
                    + int(cand_fp32_agg.get("inf_count") or 0)
                )
                if cand_nf_tot == 0 and ref_nf_tot > 0:
                    causes.append(
                        {
                            "cause": "REFERENCE_NONFINITE_UNRESOLVED",
                            "confidence": "INCONCLUSIVE",
                            "detail": (
                                f"Strict IEEE FP32 reference produced {vs_fp32_agg['nonfinite_mismatch_count']} nonfinite value(s) "
                                f"(ref_nan={vs_fp32_agg.get('ref_nan_count', 0)}, ref_inf={vs_fp32_agg.get('ref_inf_count', 0)}) "
                                f"while candidate remained finite in {dk}; strict FP32 outputs themselves contained nonfinite values."
                            ),
                        }
                    )
                else:
                    if c32_any_nf > 0:
                        fp32_clause = (
                            "whereas strict IEEE FP32 matched elementwise "
                            "(note: strict FP32 outputs also contained matching nonfinite values)."
                        )
                    else:
                        fp32_clause = (
                            "whereas strict IEEE FP32 succeeded cleanly "
                            "(exponent range overflow or singular domain under quantization)."
                        )
                    nf_detail = (
                        f"Candidate produced {vs_fp32_agg['nonfinite_mismatch_count']} nonfinite mismatch(es) "
                        f"(nan={vs_fp32_agg['nan_count']}, inf={vs_fp32_agg['inf_count']}, "
                        f"ref_nan={vs_fp32_agg.get('ref_nan_count', 0)}, ref_inf={vs_fp32_agg.get('ref_inf_count', 0)}) in {dk}, "
                        f"{fp32_clause}"
                    )
                    causes.append(
                        {
                            "cause": "NONFINITE_NAN_OR_OVERFLOW",
                            "confidence": "CONFIRMED",
                            "detail": nf_detail,
                        }
                    )
            elif (
                int(vs_fp32_agg.get("underflow_flush_count") or 0) > 0
                and int(vs_fp32_agg.get("n_fail_finite") or 0) > 0
                and int(vs_fp32_agg.get("underflow_flush_count") or 0) == int(vs_fp32_agg.get("n_fail_finite") or 0)
            ):
                causes.append(
                    {
                        "cause": "SUBNORMAL_FLUSH_OR_UNDERFLOW",
                        "confidence": "CONFIRMED",
                        "detail": (
                            f"Candidate flushed {vs_fp32_agg['underflow_flush_count']} non-zero reference value(s) "
                            f"to exact zero in {dk} while strict IEEE FP32 preserved them."
                        ),
                    }
                )
            else:
                v32_abs = vs_fp32_agg["max_abs_diff"]
                v32_str = f"{v32_abs:.4g}" if v32_abs is not None else "mismatch"
                c32_any_nf = (
                    int(cand_fp32_agg.get("ref_nan_count") or 0)
                    + int(cand_fp32_agg.get("ref_inf_count") or 0)
                    + int(cand_fp32_agg.get("nan_count") or 0)
                    + int(cand_fp32_agg.get("inf_count") or 0)
                )
                fp32_lead = (
                    f"Strict IEEE FP32 promotion matched elementwise (note: strict FP32 outputs also contained matching nonfinite values; max_abs_diff={cand_fp32_agg['max_abs_diff']:.4g})"
                    if c32_any_nf > 0
                    else f"Strict IEEE FP32 promotion passes cleanly (max_abs_diff={cand_fp32_agg['max_abs_diff']:.4g})"
                )
                causes.append(
                    {
                        "cause": "PRECISION_ACCUM_OR_DTYPE_LOSS",
                        "confidence": "LIKELY",
                        "detail": (
                            f"{fp32_lead}, "
                            f"indicating the {dk} discrepancy ({v32_str}) is dtype/precision-dependent "
                            "(typically low-precision rounding/accumulation loss; dtype-specific branching or dispatch "
                            "cannot be ruled out from FP32 promotion alone)."
                        ),
                    }
                )
        elif (not vs_same_agg["passed"]) or (baseline_low_deterministic is False):
            if baseline_low_deterministic is False:
                bld_abs = base_low_det_agg["max_abs_diff"]
                bld_desc = f"{bld_abs:.4g}" if bld_abs is not None else "shape/nonfinite_mismatch"
                causes.append(
                    {
                        "cause": "BASELINE_NON_DETERMINISTIC",
                        "confidence": "CONFIRMED",
                        "detail": (
                            f"Two identical baseline runs at target dtype {dk} disagreed (max_abs_diff={bld_desc}); "
                            f"cannot attribute target-dtype divergence to deterministic baseline {dk} rounding."
                        ),
                    }
                )
            else:
                vs_abs = vs_same_agg["max_abs_diff"]
                vs_str = f"{vs_abs:.4g}" if vs_abs is not None else "mismatch"
                causes.append(
                    {
                        "cause": "BASELINE_LOW_PRECISION_DIVERGENCE",
                        "confidence": "LIKELY",
                        "detail": (
                            f"Candidate passes vs strict IEEE FP32 reference, but differs from baseline at target dtype {dk} "
                            f"(max_abs_diff={vs_str}); baseline behavior is dtype-dependent under {dk} "
                            "(typically baseline low-precision rounding/accumulation, or dtype-specific baseline behavior)."
                        ),
                    }
                )
        elif (not allow_matching_nonfinite) and has_shared_nonfinite:
            causes.append(
                {
                    "cause": "SHARED_NONFINITE_OUTPUT",
                    "confidence": "CONFIRMED",
                    "detail": (
                        f"Baseline and candidate outputs match elementwise, but contain nonfinite NaN/Inf values "
                        f"(vs_fp32: nan={vs_fp32_agg['nan_count']}, inf={vs_fp32_agg['inf_count']}, "
                        f"ref_nan={vs_fp32_agg.get('ref_nan_count', 0)}, ref_inf={vs_fp32_agg.get('ref_inf_count', 0)}); "
                        "failing closed consistent with Proofline parity checks "
                        "(pass allow_matching_nonfinite=True to accept matching NaN/Inf masks)."
                    ),
                }
            )
        if static_check is not None:
            if static_check["exceeds_static_rounding_bound"] and not static_check.get("observed_nonfinite"):
                ex_cause = {
                    "cause": "EXCEEDS_STATIC_ROUNDING_BOUND",
                    "confidence": "STATIC",
                    "detail": (
                        f"Observed error ({vs_fp32_agg['max_abs_diff']}) exceeds the static ULP rounding bound "
                        f"({static_check['theoretical_max_total_error']:.4g}) of the user-supplied static artifact "
                        "(binding unverified; assumes the supplied artifact models the executed candidate); "
                        "inspect indexing, masks, synchronization, or artifact-to-model correspondence."
                    ),
                }
                if causes and causes[0]["cause"] == "PRECISION_ACCUM_OR_DTYPE_LOSS":
                    causes.insert(0, ex_cause)
                else:
                    causes.append(ex_cause)
            if has_static_incomplete and not has_static_high_finding:
                st_st = str(static_check.get("status") or "inconclusive").strip().lower()
                st_reasons = "; ".join(str(x) for x in (static_check.get("inconclusive_reasons") or []))
                causes.append(
                    {
                        "cause": "STATIC_VERIFICATION_FAILED" if st_st in ("fail", "parse_error") else "STATIC_VERIFICATION_INCONCLUSIVE",
                        "confidence": "CONFIRMED",
                        "detail": (
                            f"Static kernel verification did not certify clean ({st_reasons or st_st}); "
                            "refusing to fail open to passed=True."
                        ),
                    }
                )
            all_sf = list(static_check.get("findings") or [])
            all_sf.sort(key=lambda sf: 0 if str(sf.get("severity") or "").strip().lower() == "high" else 1)
            for sf in all_sf[:5]:
                causes.append(
                    {
                        "cause": f"STATIC_{sf['code']}",
                        "confidence": "STATIC",
                        "detail": f"Line {sf.get('line')}: {sf.get('message')}",
                    }
                )

    primary_root_cause = "NONE_PASSED" if overall_passed else (causes[0]["cause"] if causes else "UNKNOWN")
    verified_culprits = [c for c in causal_interventions if c.get("causal_culprit_verified")]
    exonerated_keys = {
        (bool(c.get("is_root", False)), str(c["module_path"]), int(c.get("occ_idx", 0)))
        for c in causal_interventions
        if c.get("upstream_input_explains_error") is True
    }
    unverified_probed_keys = {
        (bool(c.get("is_root", False)), str(c["module_path"]), int(c.get("occ_idx", 0)))
        for c in causal_interventions
        if not c.get("causal_culprit_verified")
    }
    primary_culprit_op = None
    if verified_culprits:
        best_c = max(verified_culprits, key=lambda c: float(c.get("error_reduction_pct") or 0.0))
        primary_culprit_op = {
            "path": best_c["module_path"],
            "occ_idx": best_c.get("occ_idx", 0),
            "source": (
                "causal_fp32_substitution"
                if (best_c.get("fp32_preserved") is True and best_c.get("input_fp32_preserved") is not False)
                else "causal_reference_substitution"
            ),
            "error_reduction_pct": best_c["error_reduction_pct"],
        }
    elif first_divergence_layer is not None:
        fd_k = (bool(first_divergence_layer.get("is_root", False)), str(first_divergence_layer["path"]), int(first_divergence_layer.get("occ_idx", 0)))
        if fd_k not in unverified_probed_keys and not trace_truncated:
            primary_culprit_op = {
                "path": first_divergence_layer["path"],
                "occ_idx": first_divergence_layer.get("occ_idx", 0),
                "source": "first_divergence_layer",
                "module_type": first_divergence_layer["module_type_cand"] or first_divergence_layer["module_type_ref"],
                "output_max_abs_diff": first_divergence_layer["output_max_abs_diff"],
            }
        elif fd_k in exonerated_keys:
            # Treat an upstream hooked module with non-zero output divergence as resolved non-culprit
            # only when a clean causal probe explicitly proved `upstream_input_explains_error is True` OR
            # causally proved replacing its output produced <= 0% error reduction (never when substitution
            # gave a partial reduction < 50% or failed).
            resolved_non_culprit_keys = {
                (bool(c.get("is_root", False)), str(c["module_path"]), int(c.get("occ_idx", 0)))
                for c in causal_interventions
                if (not c.get("causal_culprit_verified"))
                and (not c.get("probe_failed"))
                and (not c.get("input_probe_failed"))
                and (
                    c.get("upstream_input_explains_error") is True
                    or (
                        c.get("post_substitution_passed") is False
                        and c.get("error_reduction_pct") is not None
                        and float(c["error_reduction_pct"]) <= 0.0
                        and (
                            c.get("nonfinite_mismatch_reduction_pct") is None
                            or float(c["nonfinite_mismatch_reduction_pct"]) <= 0.0
                        )
                    )
                )
            }
            fd_order = int(first_divergence_layer.get("order", 0))
            has_unresolved_upstream_hooked = any(
                (not bool(r.get("is_root", False)))
                and int(r.get("order", 10**9)) < fd_order
                and (False, str(r.get("path")), int(r.get("occ_idx", 0))) not in resolved_non_culprit_keys
                and (
                    bool(r.get("call_count_mismatch"))
                    or (r.get("output_norm_violation") or 0.0) > 0.0
                    or (r.get("output_max_abs_diff") or 0.0) > 0.0
                    or not bool(r.get("output_exact_match", True))
                )
                for r in layer_rows
            )
            root_row = next((r for r in layer_rows if bool(r.get("is_root", False))), None)
            if (not trace_truncated) and root_row is not None and not has_unresolved_upstream_hooked:
                primary_culprit_op = {
                    "path": "<root>",
                    "occ_idx": int(root_row.get("occ_idx", 0)),
                    "source": "upstream_unhooked_op",
                    "module_type": root_row.get("module_type_cand"),
                    "output_max_abs_diff": root_row.get("output_max_abs_diff"),
                }
    elif worst_amplifier_layer is not None:
        wa_k = (bool(worst_amplifier_layer.get("is_root", False)), str(worst_amplifier_layer["path"]), int(worst_amplifier_layer.get("occ_idx", 0)))
        wa_originated = bool(worst_amplifier_layer.get("incoming_passed", False))
        if wa_k not in unverified_probed_keys and (not trace_truncated) and wa_originated:
            primary_culprit_op = {
                "path": worst_amplifier_layer["path"],
                "occ_idx": worst_amplifier_layer.get("occ_idx", 0),
                "source": "worst_amplifier_layer",
                "module_type": worst_amplifier_layer["module_type_cand"],
                "output_max_abs_diff": worst_amplifier_layer["output_max_abs_diff"],
            }

    clean_layer_rows = [{k: v for k, v in r.items() if k not in ("_ref_out_cpu", "_ref_raw_in_cpu", "ref_pre_occ_idx")} for r in layer_rows]

    recommendations: list[str] = []
    if not overall_passed:
        if primary_culprit_op is not None:
            recommendations.append(
                f"Inspect culprit operator `{primary_culprit_op['path']}` ({primary_culprit_op['source']})."
            )
        if primary_root_cause == "SEMANTIC_OR_FORMULA_BUG":
            recommendations.append("Fix mathematical formula, broadcast/stride, reduction axis, or mask before tuning precision.")
        elif primary_root_cause == "PRECISION_ACCUM_OR_DTYPE_LOSS":
            recommendations.append(
                f"Check whether `{primary_culprit_op['path'] if primary_culprit_op else 'sensitive reductions/norms'}` "
                f"loses precision under {dk} (try FP32 accumulator/weights) or uses dtype-specific dispatch."
            )
        elif primary_root_cause == "NONFINITE_NAN_OR_OVERFLOW":
            recommendations.append(
                f"Keep `{primary_culprit_op['path'] if primary_culprit_op else 'sensitive reductions/norms'}` accumulator or weights in FP32."
            )
        elif primary_root_cause == "NON_DETERMINISTIC_OR_RACE":
            recommendations.append("Audit shared memory barriers, atomic reductions, or uninitialized output buffers.")
        elif primary_root_cause == "TF32_MANTISSA_TRUNCATION":
            recommendations.append("Disable TF32 (`allow_tf32=False` / `highest`) on sensitive matmul/conv layers.")
        elif primary_root_cause == "BASELINE_LOW_PRECISION_DIVERGENCE":
            recommendations.append(f"Baseline diverges under {dk} while candidate already matches strict FP32 reference.")
        elif primary_root_cause == "REFERENCE_NONFINITE_UNRESOLVED":
            recommendations.append("Inspect input domain or baseline numerical stability; strict IEEE FP32 reference produced NaN/Inf.")
        elif primary_root_cause == "SHARED_NONFINITE_OUTPUT":
            recommendations.append(
                "Inspect input domain and intermediate numerical stability (both baseline and candidate emitted NaN/Inf; "
                "pass allow_matching_nonfinite=True only for intentional masked -inf/NaN outputs)."
            )
        elif primary_root_cause == "EXCEEDS_STATIC_ROUNDING_BOUND":
            recommendations.append(
                "Observed error exceeds the static ULP rounding bound of the supplied artifact (assuming artifact matches executed candidate); "
                "inspect indexing, masks, reduction order, synchronization, or artifact binding."
            )
        elif primary_root_cause == "STATIC_VERIFICATION_INCONCLUSIVE":
            recommendations.append(
                "Static kernel verification was inconclusive or incomplete; provide a complete single-kernel static artifact or resolve the reported static inconclusive reasons before trusting kernel correctness."
            )
        elif primary_root_cause == "STATIC_VERIFICATION_FAILED":
            recommendations.append(
                "Static kernel verification failed; inspect static_ulp_cross_check findings and parse/verification errors before trusting kernel correctness."
            )
        elif primary_root_cause.startswith("STATIC_"):
            recommendations.append(f"Resolve high-severity static verification finding `{primary_root_cause}` before trusting kernel correctness.")
    elif has_shared_nonfinite:
        recommendations.append(
            "Outputs matched with allow_matching_nonfinite=True despite containing NaN/Inf values; verify nonfinite entries are intentional masks."
        )

    localization_inconclusive_reason: str | None = None
    if primary_culprit_op is None and not overall_passed:
        if trace_truncated:
            omitted_n = max(int(ref_capture_meta["omitted_child_modules"]), int(cand_capture_meta["omitted_child_modules"]))
            localization_inconclusive_reason = (
                f"hook_trace_truncated: omitted {omitted_n} child module(s) under max_module_probes={max_module_probes}; "
                "increase max_module_probes to localize diverging child module"
            )
            recommendations.append(
                f"Layer hook trace was truncated (omitted {omitted_n} child module(s) under max_module_probes={max_module_probes}); "
                "rerun with a larger max_module_probes to localize the diverging child operator."
            )
        elif any(c.get("probe_failed") or c.get("input_probe_failed") for c in causal_interventions):
            localization_inconclusive_reason = (
                "causal_probe_inconclusive: one or more causal substitution/input probes failed; "
                "refusing to publish an unverified primary culprit"
            )
        elif causal_interventions and not verified_culprits:
            localization_inconclusive_reason = (
                "causal_probe_subthreshold_or_multi_origin: probed suspect layer(s) did not individually "
                "reach the 50% causal verification threshold (or were exonerated without a verified single origin); "
                "inspect causal_interventions and increase causal_probes to localize distributed/multi-op errors"
            )

    if not vs_fp32_agg["passed"]:
        primary_worst_witness = vs_fp32_agg.get("worst_witness")
        primary_leaf_witnesses = vs_fp32_list
    elif (not cand_fp32_agg["passed"]) and primary_root_cause in ("SEMANTIC_OR_FORMULA_BUG", "REFERENCE_NONFINITE_UNRESOLVED"):
        primary_worst_witness = cand_fp32_agg.get("worst_witness")
        primary_leaf_witnesses = cand_fp32_list
    elif not vs_same_agg["passed"]:
        primary_worst_witness = vs_same_agg.get("worst_witness")
        primary_leaf_witnesses = vs_same_list
    elif not cand_fp32_agg["passed"]:
        primary_worst_witness = cand_fp32_agg.get("worst_witness")
        primary_leaf_witnesses = cand_fp32_list
    else:
        primary_worst_witness = vs_fp32_agg.get("worst_witness")
        primary_leaf_witnesses = vs_fp32_list

    return _sanitize_json(
        {
            "ok": True,
            "passed": overall_passed,
            "dtype": dk,
            "backend": str(dev_obj),
            "candidate_isolation": cand_iso_kind,
            "tolerances": {"rtol": eff_rtol, "atol": eff_atol},
            "summary": {
                "primary_root_cause": primary_root_cause,
                "primary_culprit_op": primary_culprit_op,
                "deterministic": deterministic,
                "cand_fp32_deterministic": cand_fp32_deterministic,
                "baseline_deterministic": baseline_deterministic,
                "baseline_low_deterministic": baseline_low_deterministic,
                "candidate_stateful_across_calls": cand_stateful_across_calls,
                "baseline_stateful_across_calls": baseline_stateful_across_calls,
                "allow_matching_nonfinite": allow_matching_nonfinite,
                "shared_nonfinite_detected": has_shared_nonfinite,
                "fp32_promotion_passed": bool(cand_fp32_agg["passed"]),
                "fp32_promotion_max_abs_diff": cand_fp32_agg["max_abs_diff"],
                "fp32_promotion_tolerances": {"rtol": cand_fp32_rtol, "atol": cand_fp32_atol},
                "vs_fp32_ref": {
                    "passed": bool(vs_fp32_agg["passed"]),
                    "max_abs_diff": vs_fp32_agg["max_abs_diff"],
                    "max_rel_diff": vs_fp32_agg["max_rel_diff"],
                    "max_norm_violation": vs_fp32_agg["max_norm_violation"],
                    "nan_count": vs_fp32_agg["nan_count"],
                    "inf_count": vs_fp32_agg["inf_count"],
                    "nonfinite_mismatch_count": vs_fp32_agg["nonfinite_mismatch_count"],
                },
                "vs_same_dtype": {
                    "passed": bool(vs_same_agg["passed"]),
                    "max_abs_diff": vs_same_agg["max_abs_diff"],
                    "max_rel_diff": vs_same_agg["max_rel_diff"],
                    "max_norm_violation": vs_same_agg["max_norm_violation"],
                },
            },
            "worst_output_witness": primary_worst_witness,
            "output_leaf_witnesses": primary_leaf_witnesses,
            "same_dtype_worst_output_witness": vs_same_agg.get("worst_witness"),
            "same_dtype_output_leaf_witnesses": vs_same_list,
            "layer_localization": {
                "alignment_mode": alignment_mode,
                "trace_truncated": trace_truncated,
                "max_module_probes": max_module_probes,
                "omitted_child_modules_ref": int(ref_capture_meta["omitted_child_modules"]),
                "omitted_child_modules_cand": int(cand_capture_meta["omitted_child_modules"]),
                "total_child_modules_ref": int(ref_capture_meta["total_child_modules"]),
                "total_child_modules_cand": int(cand_capture_meta["total_child_modules"]),
                "localization_inconclusive_reason": localization_inconclusive_reason,
                "n_aligned_modules": (
                    len({(bool(r.get("is_root", False)), str(r["path"])) for r in clean_layer_rows if (not r.get("call_count_mismatch")) and not bool(r.get("is_root", False))})
                    or len({(bool(r.get("is_root", False)), str(r["path"])) for r in clean_layer_rows if not r.get("call_count_mismatch")})
                ),
                "first_divergence_layer": first_divergence_layer,
                "worst_amplifier_layer": worst_amplifier_layer,
                "causal_interventions": causal_interventions,
                "trace": clean_layer_rows,
            },
            "root_cause_attribution": causes,
            "static_ulp_cross_check": static_check,
            "recommendations": recommendations,
        }
    )


def format_error_localization_report(rep: Mapping[str, Any]) -> str:
    """Render a human-readable operator numerical error localization report."""
    sm = rep.get("summary") if isinstance(rep.get("summary"), Mapping) else {}
    v32 = sm.get("vs_fp32_ref") if isinstance(sm.get("vs_fp32_ref"), Mapping) else {}
    ww = rep.get("worst_output_witness") if isinstance(rep.get("worst_output_witness"), Mapping) else {}
    ll = rep.get("layer_localization") if isinstance(rep.get("layer_localization"), Mapping) else {}
    culprit = sm.get("primary_culprit_op") if isinstance(sm.get("primary_culprit_op"), Mapping) else {}
    lines = [
        f"Proofline Operator Error Locator | dtype={rep.get('dtype')} | backend={rep.get('backend')} | passed={rep.get('passed')}",
        f"  Root Cause   : {sm.get('primary_root_cause')} | deterministic={sm.get('deterministic')} | fp32_promotion_passed={sm.get('fp32_promotion_passed')} (fp32 max_abs={sm.get('fp32_promotion_max_abs_diff')})",
        f"  Global Diff  : max_abs={v32.get('max_abs_diff')} | max_rel={v32.get('max_rel_diff')} | norm_viol={v32.get('max_norm_violation')} | nan={v32.get('nan_count')} inf={v32.get('inf_count')}",
    ]
    if ww:
        w_abs = ww.get("worst_abs_diff", ww.get("max_abs_diff"))
        lines.append(
            f"  Worst Output : {ww.get('path')} idx={ww.get('worst_index')} | ref={ww.get('ref_value')} vs cand={ww.get('cand_value')} (abs={w_abs})"
        )
    if culprit:
        extra = f", error_reduction={culprit['error_reduction_pct']}%" if "error_reduction_pct" in culprit else ""
        lines.append(f"  Culprit Op   : {culprit.get('path')} ({culprit.get('source')}{extra})")
    elif ll.get("alignment_mode"):
        lines.append(f"  Layer Trace  : alignment={ll.get('alignment_mode')} (modules={ll.get('n_aligned_modules', 0)})")
    for c in (rep.get("root_cause_attribution") or [])[:4]:
        if isinstance(c, Mapping):
            lines.append(f"  - [{c.get('confidence')}] {c.get('cause')}: {c.get('detail')}")
    sc = rep.get("static_ulp_cross_check")
    if isinstance(sc, Mapping):
        sc_findings = [f for f in (sc.get("findings") or []) if isinstance(f, Mapping)]
        if sc_findings or sc.get("exceeds_static_rounding_bound"):
            lines.append(
                f"  Static Audit : bound={sc.get('theoretical_max_total_error')} | "
                f"exceeds_bound={sc.get('exceeds_static_rounding_bound')} | findings={len(sc_findings)}"
            )
            for sf in sc_findings[:4]:
                lines.append(f"  - [STATIC:{sf.get('severity', 'warn')}] {sf.get('code')}: {sf.get('message')}")
    for r in (rep.get("recommendations") or [])[:3]:
        lines.append(f"  Action       : {r}")
    return "\n".join(lines)
