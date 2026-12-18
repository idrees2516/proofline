"""
bench -- Optional Idle-GPU Paired Benchmark, Cache Perturbation, 95% CI, and Parity Gate.

Closes the `UNMEASURED -> MEASURED` loop while preserving Proofline's zero-GPU core and strict
scientific invariants:

  - Strict pre-flight input & type validation (no bools as ints, no `"False"` bypassing idle gate,
    no `NaN`/`Inf`/negative tolerances, recursive `meta`-tensor detection).
  - Unified object-graph cloning preserving shared containers and overlapping tensor storage views,
    complex weight preservation (`complex64`/`complex128`), ambient autocast & TF32 isolation for
    strict FP32 reference checks, always-on input mutation detection (values + signed-zero + stride/
    offset/version), and post-warmup parity checks on actual timing clones.
  - Full multi-GPU device-context and RNG isolation (CPU + all initialized CUDA devices + Python +
    NumPy, seeding only the target device generator).
  - CUDA side-stream escape detection via post-event device synchronization so unawaited side-stream
    work can neither escape timing nor contaminate subsequent baseline runs.
  - Exact TreeSpec freeze (preserving NamedTuple/OrderedDict/subclass & dict key types) and strict
    non-tensor numeric comparison (int vs float exactness, complex finiteness, metadata separation).
  - Single mathematically consistent primary estimand: median speedup `S = median(B) / median(C)`
    with order-balanced AB/BA paired block bootstrap 95% CI on unrounded floats, separated point vs
    confidence gates, workload-identity fingerprinting, exact GPU model matching, and fail-closed
    `validate_bench_report` / `attach_bench_to_plan`.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import copy
import dataclasses
import dis
import enum
import functools
import hashlib
import operator
import json
import math
import random
import re
import struct
import sys
import time
import types
import weakref
from decimal import Decimal
from fractions import Fraction
from typing import Any, Callable

import torch
import torch.nn as nn

from .devices import _dtype_key
from .meter import _parse_dtype, materialize_meta_inputs
from .recurrent_and_gap import _check_cuda_idle_gate

MIN_INFERENCE_BLOCKS = 6
MIN_INFERENCE_ITERS = MIN_INFERENCE_BLOCKS * 2  # >= 6 balanced AB/BA blocks (exact two-sided sign test can achieve p = 2*(1/2)^6 = 0.03125 <= 0.05)
_BENCH_SCHEMA_VERSION = "proofline.bench.v2"
_OFFICIAL_BOOTSTRAP_RESAMPLES = 2000
_OFFICIAL_BOOTSTRAP_SEED = 0

_VALID_EVIDENCE_TIERS = frozenset(
    {
        "MEASURED",
        "MEASURED_BASELINE_FP32_DRIFT",
        "MEASURED_BASELINE_ONLY_BOUND",
        "MEASURED_SAME_DTYPE_ONLY",
        "MEASURED_UNBOUND_WORKLOAD",
        "MEASURED_UNISOLATED_CALLABLE",
        "MEASURED_UNVERIFIED_PARITY",
        "MEASURED_PARITY_FAILED",
        "MEASURED_INVALID_TIMING",
        "UNMATCHED_WORKLOAD",
        "UNMEASURED",
        "UNAVAILABLE",
    }
)

_VALID_FP32_STATUSES = frozenset(
    {
        "PASSED",
        "FAILED",
        "IDENTICAL_TO_SAME_DTYPE",
        "SKIPPED_HIGHER_PRECISION_FP64",
        "UNSUPPORTED",
        "INTERNAL_DOWNCAST_UNVERIFIED",
        "ERROR",
        "NOT_RUN",
    }
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _require_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float64: {val!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _require_nonneg_finite(val: Any, name: str) -> float:
    f = _require_finite(val, name)
    if f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _default_tolerances(tdt: torch.dtype) -> tuple[float, float]:
    if tdt == torch.float64:
        return 1e-6, 1e-7
    if tdt == torch.float32:
        return 1e-4, 1e-5
    if tdt == torch.bfloat16:
        return 2e-2, 2e-2
    if tdt == torch.float16:
        return 1e-2, 1e-2
    return 2e-2, 2e-2


class _FrozenBytearray:
    """CPU-frozen snapshot of a `bytearray` or `bytearray` subclass preserving class, custom attrs, custom `__eq__`, and per-call input object alias identity (kills R18 P0-03 & R19 P0-02!)."""

    __slots__ = ("data", "cls", "custom_attrs", "has_custom_eq", "val_copy", "unverified_custom_eq", "orig_input_obj_id", "post_input_alias")

    def __init__(
        self,
        data: bytearray,
        orig_input_obj_id: Any = None,
        *,
        cls: type = bytearray,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        has_custom_eq: bool = False,
        val_copy: Any = None,
        unverified_custom_eq: bool = False,
        post_input_alias: Any = None,
    ) -> None:
        self.data = bytearray(data)
        self.cls = cls
        self.custom_attrs = custom_attrs
        self.has_custom_eq = has_custom_eq
        self.val_copy = val_copy
        self.unverified_custom_eq = unverified_custom_eq
        self.orig_input_obj_id = orig_input_obj_id
        self.post_input_alias = post_input_alias


def _tensor_will_clone_storage(t: torch.Tensor) -> bool:
    if t.layout != torch.strided or t.device.type == "meta":
        return False
    sh = tuple(t.shape)
    st = tuple(t.stride())
    if t.numel() > 1 and any(s == 0 for d, s in zip(sh, st) if d > 1):
        return True
    if t.numel() > 262_144:
        try:
            nb = int(t.untyped_storage().nbytes())
        except Exception:
            return False
        log_b = int(t.numel()) * max(1, int(t.element_size()))
        if nb > 0 and nb * 2 <= log_b:
            return True
    return False


def _clone_tensor_preserve_storage_layout(
    t: torch.Tensor,
    *,
    _cpu_storage_memo: dict[tuple[Any, ...], Any] | None = None,
) -> torch.Tensor:
    """Clone tensor onto CPU preserving exact 0-stride & compact overlapping storage layouts without materializing huge virtual views (kills R19 P1-03 & R22 P1-01/P1-02!)."""
    if t.layout != torch.strided:
        raise ValueError(f"Unsupported non-strided tensor layout {t.layout} in benchmark output/input.")
    sh = tuple(t.shape)
    st = tuple(t.stride())
    use_st_clone = False
    try:
        use_st_clone = _tensor_will_clone_storage(t)
        if use_st_clone:
            raw_st = t.untyped_storage()
            nb = int(raw_st.nbytes())
            st_cpu = None
            memo_k = (_storage_key_from_raw(raw_st, str(t.device)), nb) if _cpu_storage_memo is not None else None
            if _cpu_storage_memo is not None and memo_k in _cpu_storage_memo:
                st_cpu = _cpu_storage_memo[memo_k]
            if st_cpu is None:
                st_u8 = torch.empty(0, dtype=torch.uint8, device=t.device).set_(raw_st, 0, (nb,), (1,))
                st_cpu = st_u8.detach().clone().cpu().untyped_storage()
                if _cpu_storage_memo is not None and memo_k is not None:
                    _cpu_storage_memo[memo_k] = st_cpu
            out = torch.empty(0, dtype=t.dtype, device="cpu").set_(st_cpu, int(t.storage_offset()), sh, st)
            if t.is_conj():
                out = out.conj()
            if t.is_neg():
                out = torch._neg_view(out) if hasattr(torch, "_neg_view") else out.neg()
            return out
    except Exception:
        if use_st_clone and t.numel() > 16_777_216:
            raise
    return t.detach().clone().cpu()


def _contains_tensor(
    obj: Any,
    _seen: set[int] | None = None,
    _memo: dict[int, bool] | None = None,
) -> bool:
    if _memo is None and _seen is None:
        _memo = {}
    def _walk_ct(cur: Any, active: set[int]) -> tuple[bool, bool]:
        if torch.is_tensor(cur) or isinstance(cur, _FrozenTensor):
            return True, False
        if _is_exact_immutable_scalar(cur) or isinstance(cur, (type, types.ModuleType, _FrozenBytearray, _FrozenNdarray, _FrozenCycle)):
            return False, False
        oid = id(cur)
        if _memo is not None and oid in _memo:
            return _memo[oid], False
        if oid in active:
            return False, True
        active.add(oid)
        hit_cyc = False
        try:
            def _sub_ct(vals: Any) -> bool | None:
                nonlocal hit_cyc
                for el in vals:
                    has_t, cyc = _walk_ct(el, active)
                    if cyc:
                        hit_cyc = True
                    if has_t:
                        return True
                return None

            res_b = False
            if isinstance(cur, (_FrozenCustomObj, _FrozenScalarSubclass)):
                res_b = bool(_sub_ct(av for _, av in cur.attrs))
            elif isinstance(cur, _FrozenNdarraySubclass):
                res_b = bool(_sub_ct(av for _, av in cur.custom_attrs))
            elif isinstance(cur, _FrozenContainer):
                if _sub_ct(av for _, av in cur.custom_attrs):
                    res_b = True
                elif cur.kind in ("dict", "ordered_dict", "tensor_key_dict"):
                    for k_c, v_c in cur.items:
                        if _sub_ct((k_c, v_c)):
                            res_b = True
                            break
                else:
                    res_b = bool(_sub_ct(cur.items))
            elif isinstance(cur, (tuple, list, set, frozenset, collections.deque)):
                if _sub_ct(_static_seq_iter(cur)):
                    res_b = True
                elif type(cur) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                    res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
            elif isinstance(cur, dict):
                for k_d, v_d in _static_dict_items(cur):
                    if _sub_ct((k_d, v_d)):
                        res_b = True
                        break
                if (not res_b) and type(cur) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                    res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
            else:
                np_mod = sys.modules.get("numpy")
                if np_mod is not None and isinstance(cur, (np_mod.ndarray, np_mod.generic)):
                    if isinstance(cur, np_mod.ndarray) and type(cur) is np_mod.ndarray and not cur.dtype.hasobject:
                        res_b = False
                    elif cur.dtype.hasobject:
                        res_b = bool(_sub_ct(_iter_numpy_object_elements(cur)))
                    elif _object_has_custom_instance_attrs_or_slots(cur):
                        res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
                elif _object_has_custom_instance_attrs_or_slots(cur):
                    res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
            if _memo is not None and (res_b or not hit_cyc):
                _memo[oid] = res_b
            return res_b, hit_cyc
        finally:
            active.discard(oid)

    return _walk_ct(obj, set(_seen) if _seen is not None else set())[0]


def _meta_storage_identity_key(t: torch.Tensor) -> tuple[Any, ...] | None:
    """Return a unique storage identity key for meta tensors so shared meta views stay aliased (kills R8 P1-08!)."""
    if t.device.type != "meta":
        return None
    try:
        raw_st = t.untyped_storage()
        cdata = getattr(raw_st, "_cdata", None)
        if cdata is not None:
            return ("meta_cdata", int(cdata))
        return ("meta_id", id(raw_st))
    except Exception:
        return None


def _storage_key_from_raw(raw_st: Any, dev_s: str) -> tuple[Any, ...]:
    """Build a unique underlying-storage identity key from C++ storage `_cdata` (never merges distinct storages sharing a base address; kills R7 P2-01 & R9 P0-01!)."""
    cdata = getattr(raw_st, "_cdata", None)
    if cdata is not None:
        return ("cdata", int(cdata), dev_s)
    return ("id", id(raw_st), dev_s)


def _storage_identity_key(t: torch.Tensor) -> tuple[Any, ...] | None:
    """Return a unique underlying-storage identity key based on C++ storage identity (kills R7 P2-01 & R9 P0-01!)."""
    if t.device.type == "meta":
        return None
    try:
        raw_st = t.untyped_storage()
        return _storage_key_from_raw(raw_st, str(t.device))
    except Exception:
        return None


def _storage_byte_interval(t: torch.Tensor) -> tuple[str, int, int, tuple[Any, ...]] | None:
    """Return `(device_str, ptr_start, ptr_end, st_key)` for a materialized non-empty storage (kills R8 P1-09!)."""
    if t.device.type == "meta":
        return None
    try:
        raw_st = t.untyped_storage()
        nbytes = int(raw_st.nbytes())
        ptr = int(raw_st.data_ptr())
        if nbytes <= 0 or ptr == 0:
            return None
        st_k = _storage_identity_key(t)
        if st_k is None:
            return None
        return (str(t.device), ptr, ptr + nbytes, st_k)
    except Exception:
        return None


def _numpy_byte_intervals(arr: Any) -> list[tuple[str, int, int, tuple[Any, ...]]]:
    """Return physical CPU byte intervals for a numeric `np.ndarray` and its root `.base` ndarray (if any; kills R13 P0-02!)."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None or not isinstance(arr, np_mod.ndarray):
        return []
    if arr.dtype.hasobject:
        return []
    key = ("np", id(arr))
    out: list[tuple[str, int, int, tuple[Any, ...]]] = []

    def _span_of(a: Any) -> tuple[int, int] | None:
        if a.size <= 0 or a.itemsize <= 0 or a.dtype.hasobject:
            return None
        try:
            data_info = a.__array_interface__.get("data")
            if not isinstance(data_info, tuple) or not data_info or not data_info[0]:
                return None
            base_ptr = int(data_info[0])
            lo_off = 0
            hi_off = 0
            for dim_n, st_b in zip(a.shape, a.strides):
                if dim_n > 1:
                    span = (int(dim_n) - 1) * int(st_b)
                    if span < 0:
                        lo_off += span
                    else:
                        hi_off += span
            start = base_ptr + lo_off
            end = base_ptr + hi_off + int(a.itemsize)
            if start <= 0 or end <= start:
                return None
            return (start, end)
        except Exception:
            return None

    sp = _span_of(arr)
    if sp is not None:
        out.append(("cpu", sp[0], sp[1], key))
    # Walk `.base` chain so a slice view `a[:4]` whose `.base` covers `a[4:]` still detects physical overlap with `torch.from_numpy(a[4:])` or `a[4:]`!
    cur = getattr(arr, "base", None)
    seen_b: set[int] = {id(arr)}
    while cur is not None and id(cur) not in seen_b:
        seen_b.add(id(cur))
        if isinstance(cur, np_mod.ndarray):
            bsp = _span_of(cur)
            if bsp is not None:
                out.append(("cpu", bsp[0], bsp[1], key))
            cur = getattr(cur, "base", None)
        elif torch.is_tensor(cur):
            iv_t = _storage_byte_interval(cur)
            if iv_t is not None:
                out.append((iv_t[0], iv_t[1], iv_t[2], key))
            break
        else:
            break
    return out


def _has_overlapping_distinct_storages(
    tensors_a: list[torch.Tensor],
    tensors_b: list[torch.Tensor] | None = None,
    *,
    ndarrays_a: list[Any] | None = None,
    ndarrays_b: list[Any] | None = None,
) -> bool:
    """Detect byte-range overlap between distinct tensor storages AND/OR numeric NumPy buffers (within `a` or across `a` x `b`; kills R8 P1-09 & R13 P0-02!)."""
    if tensors_b is None and ndarrays_b is None:
        by_dev: dict[str, dict[tuple[Any, ...], tuple[int, int]]] = {}
        for t in tensors_a:
            iv = _storage_byte_interval(t)
            if iv is None:
                continue
            dev_s, start, end, st_k = iv
            dmap = by_dev.setdefault(dev_s, {})
            prev = dmap.get(st_k)
            if prev is None:
                dmap[st_k] = (start, end)
            else:
                dmap[st_k] = (min(prev[0], start), max(prev[1], end))
        for arr in (ndarrays_a or ()):
            for dev_s, start, end, np_k in _numpy_byte_intervals(arr):
                dmap = by_dev.setdefault(dev_s, {})
                prev = dmap.get(np_k)
                if prev is None:
                    dmap[np_k] = (start, end)
                else:
                    dmap[np_k] = (min(prev[0], start), max(prev[1], end))
        for dmap in by_dev.values():
            intervals = sorted(dmap.values(), key=lambda x: (x[0], x[1]))
            for idx in range(1, len(intervals)):
                if intervals[idx][0] < intervals[idx - 1][1]:
                    return True
        return False

    by_dev_a: dict[str, list[tuple[int, int]]] = {}
    for t in tensors_a:
        iv = _storage_byte_interval(t)
        if iv is not None:
            by_dev_a.setdefault(iv[0], []).append((iv[1], iv[2]))
    for arr in (ndarrays_a or ()):
        for dev_s, start, end, _ in _numpy_byte_intervals(arr):
            by_dev_a.setdefault(dev_s, []).append((start, end))
    if not by_dev_a:
        return False
    for t in (tensors_b or ()):
        iv = _storage_byte_interval(t)
        if iv is None:
            continue
        a_ivs = by_dev_a.get(iv[0])
        if not a_ivs:
            continue
        s_b, e_b = iv[1], iv[2]
        for s_a, e_a in a_ivs:
            if s_a < e_b and s_b < e_a:
                return True
    for arr in (ndarrays_b or ()):
        for dev_s, s_b, e_b, _ in _numpy_byte_intervals(arr):
            a_ivs = by_dev_a.get(dev_s)
            if not a_ivs:
                continue
            for s_a, e_a in a_ivs:
                if s_a < e_b and s_b < e_a:
                    return True
    return False


_INTERNAL_MEMBER_DESCRIPTOR_CLASSES = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.CodeType,
    types.FrameType,
    types.TracebackType,
    functools.partial,
    collections.defaultdict,
)


def _static_instance_dict(obj: Any) -> dict[str, Any] | None:
    """Read an object's `__dict__` statically via C descriptor without triggering user `__getattribute__` or user `__dict__` properties (kills R10 P1-08 & R11 P2-01!)."""
    for cls in type(obj).__mro__:
        cls_d = type.__getattribute__(cls, "__dict__")
        if "__dict__" in cls_d:
            desc = cls_d["__dict__"]
            if isinstance(desc, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                try:
                    d = desc.__get__(obj, type(obj))
                    return d if isinstance(d, dict) else None
                except Exception:
                    return None
            # User-defined descriptor (e.g., @property) overriding `__dict__`: never execute getter.
            return None
    return None


def _iter_instance_attr_items(obj: Any, *, skip_nn_internal: bool = False):
    """Yield `(attr_key, val)` from `__dict__` AND ALL `MemberDescriptorType` slots across MRO (including mangled private & shadowed inherited slots; kills R7 P0-04 & R10 P1-08!) without invoking user methods."""
    d = _static_instance_dict(obj)
    if isinstance(d, dict):
        for k, v in _static_dict_items(d):
            if skip_nn_internal and k in _NN_INTERNAL_DICT_KEYS:
                continue
            yield k, v
    seen_descs: set[int] = set()
    seen_slot_names: set[str] = set()
    for cls in type(obj).__mro__:
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in cls.__dict__.items():
            if not isinstance(desc, types.MemberDescriptorType):
                continue
            did = id(desc)
            if did in seen_descs:
                continue
            seen_descs.add(did)
            if attr_name in ("__dict__", "__weakref__"):
                continue
            if skip_nn_internal and attr_name in _NN_INTERNAL_DICT_KEYS:
                continue
            try:
                val = desc.__get__(obj, type(obj))
            except AttributeError:
                continue
            key_out = attr_name if attr_name not in seen_slot_names else f"{cls.__module__}.{cls.__qualname__}.{attr_name}"
            seen_slot_names.add(attr_name)
            yield key_out, val


def _static_dict_items(reg: Any):
    """Iterate a dict/OrderedDict/OrderedDict-subclass registry statically without invoking user-overridden `.items()` methods (kills R9 P1-07/P1-08 & R19 P1-12!)."""
    if type(reg) is dict:
        return dict.items(reg)
    if isinstance(reg, collections.OrderedDict):
        return collections.OrderedDict.items(reg)
    if isinstance(reg, dict):
        return dict.items(reg)
    return ()


def _static_seq_iter(obj: Any):
    """Iterate built-in sequence/set containers via C base-type iterators without invoking overridden subclass `__iter__` (kills R11 P2-02!)."""
    cls = type(obj)
    if cls is tuple:
        return tuple.__iter__(obj)
    if cls is list:
        return list.__iter__(obj)
    if cls is set:
        return set.__iter__(obj)
    if cls is frozenset:
        return frozenset.__iter__(obj)
    if cls is collections.deque:
        return collections.deque.__iter__(obj)
    if isinstance(obj, tuple):
        return tuple.__iter__(obj)
    if isinstance(obj, list):
        return list.__iter__(obj)
    if isinstance(obj, set):
        return set.__iter__(obj)
    if isinstance(obj, frozenset):
        return frozenset.__iter__(obj)
    if isinstance(obj, collections.deque):
        return collections.deque.__iter__(obj)
    return ()


def _static_len(obj: Any) -> int:
    """Return built-in container length via C base-type `__len__` without invoking overridden subclass `__len__` (kills R12 P1-11!)."""
    cls = type(obj)
    if cls is tuple:
        return tuple.__len__(obj)
    if cls is list:
        return list.__len__(obj)
    if cls is dict:
        return dict.__len__(obj)
    if cls is set:
        return set.__len__(obj)
    if cls is frozenset:
        return frozenset.__len__(obj)
    if cls is collections.deque:
        return collections.deque.__len__(obj)
    if cls is bytearray:
        return bytearray.__len__(obj)
    if cls is bytes:
        return bytes.__len__(obj)
    if cls is str:
        return str.__len__(obj)
    if isinstance(obj, tuple):
        return tuple.__len__(obj)
    if isinstance(obj, list):
        return list.__len__(obj)
    if isinstance(obj, dict):
        return dict.__len__(obj)
    if isinstance(obj, set):
        return set.__len__(obj)
    if isinstance(obj, frozenset):
        return frozenset.__len__(obj)
    if isinstance(obj, collections.deque):
        return collections.deque.__len__(obj)
    if isinstance(obj, bytearray):
        return bytearray.__len__(obj)
    if isinstance(obj, bytes):
        return bytes.__len__(obj)
    if isinstance(obj, str):
        return str.__len__(obj)
    return 0


def _static_deque_maxlen(obj: collections.deque) -> int | None:
    """Read `deque.maxlen` via C descriptor without invoking user `__getattribute__` or subclass property (kills R12 P1-11!)."""
    return collections.deque.maxlen.__get__(obj, collections.deque)


def _static_namedtuple_fields(cls: type) -> tuple[str, ...] | None:
    """Read `_fields` statically from class MRO `__dict__` without invoking descriptors or `__getattr__` (kills R12 P1-11!)."""
    for base in cls.__mro__:
        cdict = type.__getattribute__(base, "__dict__")
        if "_fields" in cdict:
            fval = cdict["_fields"]
            if type(fval) is tuple and all(type(x) is str for x in fval):
                return fval
            return None
    return None


def _iter_numpy_object_elements(val: Any):
    """Yield Python objects embedded inside NumPy object arrays OR structured `np.void` scalars with `dtype.hasobject` (kills R12 P1-10!)."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None:
        return
    if isinstance(val, np_mod.ndarray):
        if not val.dtype.hasobject:
            return
        if val.dtype.names:
            for item in val.flat:
                yield from _iter_numpy_object_elements(item)
        else:
            for item in val.flat:
                yield item
        return
    if isinstance(val, np_mod.void) and val.dtype.hasobject:
        if val.dtype.names:
            for fname in val.dtype.names:
                fval = val[fname]
                if isinstance(fval, (np_mod.ndarray, np_mod.void)) and fval.dtype.hasobject:
                    yield from _iter_numpy_object_elements(fval)
                else:
                    yield fval
        else:
            yield val.item()


def _static_module_registry(mod: nn.Module, attr: str) -> Any:
    d = _static_instance_dict(mod)
    return dict.get(d, attr) if isinstance(d, dict) else None


def _static_named_modules(
    mod: nn.Module,
    *,
    remove_duplicate: bool = True,
    prefix: str = "",
    _memo: set[int] | None = None,
):
    """Traverse registered submodules directly via `__dict__['_modules']` without calling overridable `named_modules()`/`modules()` (kills R9 P1-07!)."""
    memo = _memo if _memo is not None else set()
    mid = id(mod)
    if mid in memo:
        return
    memo.add(mid)
    try:
        yield prefix, mod
        mods_reg = _static_module_registry(mod, "_modules")
        for name, subm in _static_dict_items(mods_reg):
            if subm is None or not isinstance(subm, nn.Module):
                continue
            sub_prefix = f"{prefix}.{name}" if prefix else str(name)
            yield from _static_named_modules(subm, remove_duplicate=remove_duplicate, prefix=sub_prefix, _memo=memo)
    finally:
        if not remove_duplicate:
            memo.discard(mid)


def _static_named_parameters(mod: nn.Module, *, remove_duplicate: bool = True):
    """Traverse registered parameters statically via `__dict__` without invoking overridable `parameters()`/`named_parameters()` (kills R9 P1-07!)."""
    seen: set[int] = set()
    for m_prefix, subm in _static_named_modules(mod, remove_duplicate=remove_duplicate):
        params_reg = _static_module_registry(subm, "_parameters")
        for name, p in _static_dict_items(params_reg):
            if p is None or not torch.is_tensor(p):
                continue
            pid = id(p)
            if remove_duplicate:
                if pid in seen:
                    continue
                seen.add(pid)
            yield (f"{m_prefix}.{name}" if m_prefix else str(name)), p


def _static_named_buffers(mod: nn.Module, *, remove_duplicate: bool = True):
    """Traverse registered buffers statically via `__dict__` without invoking overridable `buffers()`/`named_buffers()` (kills R9 P1-07!)."""
    seen: set[int] = set()
    for m_prefix, subm in _static_named_modules(mod, remove_duplicate=remove_duplicate):
        bufs_reg = _static_module_registry(subm, "_buffers")
        for name, b in _static_dict_items(bufs_reg):
            if b is None or not torch.is_tensor(b):
                continue
            bid = id(b)
            if remove_duplicate:
                if bid in seen:
                    continue
                seen.add(bid)
            yield (f"{m_prefix}.{name}" if m_prefix else str(name)), b


def _has_meta_tensors(obj: Any, _seen: set[int] | None = None) -> bool:
    """Recursively inspect modules (statically via `__dict__` + `__slots__`), containers, defaultdict factories, bound methods, defaults, partials, attributes, and closures for `meta` tensors."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if torch.is_tensor(obj):
        return obj.device.type == "meta"
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return False
    if isinstance(obj, nn.Module):
        for _, p in _static_named_parameters(obj, remove_duplicate=True):
            if p.device.type == "meta":
                return True
        for _, b in _static_named_buffers(obj, remove_duplicate=True):
            if b.device.type == "meta":
                return True
        for _, sub in _static_named_modules(obj, remove_duplicate=True):
            for _, v in _iter_instance_attr_items(sub, skip_nn_internal=False):
                if _has_meta_tensors(v, seen):
                    return True
        return False
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if any(_has_meta_tensors(v, seen) for v in _static_seq_iter(obj)):
            return True
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_meta_tensors(v, seen):
                    return True
        return False
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            if _has_meta_tensors(obj.default_factory, seen):
                return True
        if any(_has_meta_tensors(k, seen) or _has_meta_tensors(v, seen) for k, v in _static_dict_items(obj)):
            return True
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_meta_tensors(v, seen):
                    return True
        return False
    if isinstance(obj, functools.partial):
        if _has_meta_tensors(obj.func, seen) or _has_meta_tensors(obj.args, seen) or _has_meta_tensors(obj.keywords, seen):
            return True
        for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
            if _has_meta_tensors(v, seen):
                return True
        return False
    if isinstance(obj, (types.MethodType, types.BuiltinMethodType, types.BuiltinFunctionType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            if _has_meta_tensors(b_self, seen):
                return True
        if isinstance(obj, types.MethodType) and _has_meta_tensors(obj.__func__, seen):
            return True
        return False
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    if _has_meta_tensors(cell.cell_contents, seen):
                        return True
                except ValueError:
                    pass
        if obj.__defaults__ and _has_meta_tensors(obj.__defaults__, seen):
            return True
        if obj.__kwdefaults__ and _has_meta_tensors(obj.__kwdefaults__, seen):
            return True
        for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
            if _has_meta_tensors(v, seen):
                return True
        return False
    if not isinstance(obj, (type, types.ModuleType)):
        for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
            if _has_meta_tensors(v, seen):
                return True
    return False


# ---------------------------------------------------------------------------
# Workload Identity Fingerprinting & Normalized GPU Model Matching
# ---------------------------------------------------------------------------

# Strip ONLY vendor/annotation noise — NEVER strip hardware variant tokens like PCIe/SXM4/SXM5/NVL/Laptop!
_GPU_NOISE_TOKENS = frozenset(
    {
        "nvidia",
        "geforce",
        "tesla",
        "amd",
        "instinct",
        "radeon",
        "intel",
        "gpu",
        "measured",
        "theoretical",
        "spec",
        "preset",
        "data",
        "center",
    }
)
_GPU_ANNOTATION_PARENS_RE = re.compile(r"\(\s*(?:measured|theoretical|spec|preset|calibrated|estimated)\s*\)")
_GPU_SERIES_SPLIT_RE = re.compile(r"^(rtx|gtx|rx)(\d+)([a-z]*)$")
_KNOWN_STANDALONE_GPU_MODEL_RE = re.compile(
    r"^(?:gh200|gb[23]00|h(?:20|100|200|800)|b(?:100|200|300)|a(?:2|10g?|16|30|40|100|800)|"
    r"l(?:2|4|20|40s?)|t4g?|v100s?|p(?:4|6|40|100)|k(?:20x?|40|80)|m(?:6|10|40|60)|"
    r"mi(?:50|60|100|210|250x?|300[ax]?|325x|350x)|gv100|gp100|w[5679]\d{3}x?)$"
)
_GPU_SERIES_NUM_MODEL_RE = re.compile(r"^(?:a\d{4}|[ab]\d{3}|[1-9]\d{2,3}[a-z]{0,2})$")
_GPU_TITAN_SUBMODEL_TOKENS = frozenset({"v", "x", "xp", "rtx", "z", "black"})
_GPU_QUADRO_SUBMODEL_RE = re.compile(r"^(?:rtx\d{4}|[gkmp]\d{3,4}|gv100|gp100)$")
_GPU_NUM_MODEL_SPLIT_RE = re.compile(r"^(\d{3,4})(ti|xt|xtx|super|pro|m|s)$")
_GPU_VRAM_TOKEN_RE = re.compile(r"^\d+g$")


_GPU_NON_MODEL_TOKENS = frozenset(
    {
        "cuda",
        "unknown",
        "generic",
        "device",
        "accelerator",
        "pcie",
        "sxm",
        "sxm2",
        "sxm4",
        "sxm5",
        "sxm6",
        "nvl",
        "hgx",
        "dgx",
        "laptop",
        "desktop",
        "mobile",
        "max",
        "q",
        "maxq",
        "ti",
        "super",
        "pro",
        "ultra",
        "ada",
        "hopper",
        "blackwell",
        "ampere",
        "turing",
        "volta",
        "pascal",
        "workstation",
        "server",
        "edition",
    }
)


def _normalize_gpu_model_tokens(raw_name: Any) -> tuple[str, ...] | None:
    """Normalize hardware device names into exact model + hardware-variant tokens (preserving PCIe/SXM/NVL/Laptop and rejecting bare non-model labels; kills R10 P2-03!)."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    s = raw_name.strip().lower()
    if s in ("cpu:0", "cpu"):
        return ("cpu",)
    if s in ("mps:0", "mps"):
        return ("mps",)
    # Strip ONLY known measurement-annotation parentheticals; keep hardware variants like `(Laptop GPU)`!
    s = _GPU_ANNOTATION_PARENS_RE.sub(" ", s)
    # Remove punctuation separators including colons and parens around retained variant words (kills R11 P2-05!)
    s = re.sub(r"[/_\-,():]+", " ", s)
    raw_toks = [t for t in s.split() if t]
    out: list[str] = []
    for tok in raw_toks:
        if tok in _GPU_NOISE_TOKENS:
            continue
        # Normalize memory suffix e.g. 80gb -> 80g
        m_mem = re.match(r"^(\d+)g[bi]?b?$", tok)
        if m_mem:
            out.append(f"{m_mem.group(1)}g")
            continue
        m_ser = _GPU_SERIES_SPLIT_RE.match(tok)
        if m_ser and m_ser.group(1) in ("rtx", "gtx", "rx"):
            out.append(m_ser.group(1))
            out.append(m_ser.group(2))
            if m_ser.group(3):
                out.append(m_ser.group(3))
            continue
        m_num_suf = _GPU_NUM_MODEL_SPLIT_RE.match(tok)
        if m_num_suf:
            out.append(m_num_suf.group(1))
            out.append(m_num_suf.group(2))
            continue
        out.append(tok)
    if not out:
        return None
    # Reject leading VRAM size tokens (e.g. `80GB A100`) and >1 VRAM size tokens (kills R14 P2-02 & R15 P2-03!)
    if len(out) >= 2 and _GPU_VRAM_TOKEN_RE.match(out[0]):
        return None
    if sum(1 for t in out if _GPU_VRAM_TOKEN_RE.match(t)) > 1:
        return None
    # Require a concrete recognized GPU model identifier (kills R10-R13 & R14 P2-01 against arbitrary `abc123`/`placeholder99`)!
    _non_model_concat_re = re.compile(r"^(?:cuda|gpu|device|dev|unknown|generic|accelerator|card|slot|index|id)\d+[a-z0-9_-]*$")
    has_standalone_model = any(
        (not _GPU_VRAM_TOKEN_RE.match(t))
        and (t not in _GPU_NON_MODEL_TOKENS)
        and (not _non_model_concat_re.match(t))
        and bool(_KNOWN_STANDALONE_GPU_MODEL_RE.match(t))
        for t in out
    )
    has_series_model = (
        (
            any(t in ("rtx", "gtx", "rx", "arc") for t in out)
            and any(_GPU_SERIES_NUM_MODEL_RE.match(t) and (not _GPU_VRAM_TOKEN_RE.match(t)) for t in out)
        )
        or (
            "vega" in out
            and any(t in ("56", "64", "ii", "vii", "fe") for t in out)
        )
        or (
            "titan" in out
            and any(t in _GPU_TITAN_SUBMODEL_TOKENS for t in out)
        )
        or (
            "quadro" in out
            and any(_GPU_QUADRO_SUBMODEL_RE.match(t) for t in out)
        )
    )
    if not (has_standalone_model or has_series_model):
        return None
    return tuple(out)


def _strip_single_trailing_vram(toks: tuple[str, ...]) -> tuple[str, ...]:
    """Strip AT MOST ONE trailing VRAM token (e.g. `80g`) while preserving model tokens and rejecting leading/multiple VRAM tokens."""
    if len(toks) >= 2 and _GPU_VRAM_TOKEN_RE.match(toks[-1]):
        return toks[:-1]
    return toks


def _gpu_devices_match(expected_device: str, actual_device: str) -> bool:
    """Strict normalized GPU model + variant equality (rejects PCIe vs SXM5, NVL vs PCIe, Laptop vs Desktop, bare '80GB', multi-VRAM specs)."""
    ta = _normalize_gpu_model_tokens(expected_device)
    tb = _normalize_gpu_model_tokens(actual_device)
    if ta is None or tb is None:
        return False
    if sum(1 for t in ta if _GPU_VRAM_TOKEN_RE.match(t)) > 1 or sum(1 for t in tb if _GPU_VRAM_TOKEN_RE.match(t)) > 1:
        return False
    if ta == tb:
        return True
    # Allow at most ONE optional trailing VRAM-size token ONLY when all preceding model + variant tokens match identically
    sa_base = _strip_single_trailing_vram(ta)
    sb_base = _strip_single_trailing_vram(tb)
    if sa_base and sa_base == sb_base and (len(sa_base) < len(ta)) != (len(sb_base) < len(tb)):
        return True
    return False


def _factory_signature(factory: Any) -> Any:
    if factory is None:
        return None
    if isinstance(factory, type):
        return ["type", factory.__module__, factory.__qualname__]
    if isinstance(factory, (types.FunctionType, types.BuiltinFunctionType, types.BuiltinMethodType)):
        base_fn_sig: list[Any] = [
            "fn",
            getattr(factory, "__module__", None),
            getattr(factory, "__qualname__", getattr(factory, "__name__", repr(factory))),
        ]
        if isinstance(factory, types.FunctionType):
            fn_attrs = []
            for ak, av in sorted(_iter_instance_attr_items(factory, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                if _is_exact_immutable_scalar(av):
                    fn_attrs.append([str(ak), type(av).__name__, repr(av)])
                else:
                    fn_attrs.append([str(ak), type(av).__qualname__])
            if fn_attrs:
                base_fn_sig.append(fn_attrs)
        return base_fn_sig
    attrs_sig = []
    for ak, av in sorted(_iter_instance_attr_items(factory, skip_nn_internal=False), key=lambda kv: str(kv[0])):
        if _is_exact_immutable_scalar(av):
            attrs_sig.append([str(ak), type(av).__name__, repr(av)])
        else:
            attrs_sig.append([str(ak), type(av).__qualname__])
    return ["obj", type(factory).__module__, type(factory).__qualname__, attrs_sig]


def _canonical_elem_sort_key(
    v: Any,
    dtype_canon: str,
    include_layout: bool,
    active: set[int],
    sort_memo: dict[int, str],
) -> str:
    """Strictly O(nodes) memoized canonical sort key for unordered set/frozenset elements (kills R15 P1-02!)."""
    if _is_exact_immutable_scalar(v):
        if type(v) is float:
            return f"f:{struct.pack('!d', v).hex()}"
        if type(v) is complex:
            return f"c:{struct.pack('!dd', v.real, v.imag).hex()}"
        return f"s:{type(v).__name__}:{v!r}"
    if torch.is_tensor(v):
        dt_n = dtype_canon if v.is_floating_point() else str(v.dtype)
        return f"t:{tuple(v.shape)}:{dt_n}:{int(v.is_conj())}:{int(v.is_neg())}:{bool(v.requires_grad)}"
    oid = id(v)
    if oid in active:
        return f"cyc:{type(v).__qualname__}"
    if oid in sort_memo:
        return sort_memo[oid]
    active.add(oid)
    try:
        h = hashlib.sha256()
        h.update(f"{type(v).__module__}.{type(v).__qualname__}".encode("utf-8"))
        if isinstance(v, (set, frozenset)):
            h.update(b"\x01set\x00")
            for ch in sorted(_canonical_elem_sort_key(el, dtype_canon, include_layout, active, sort_memo) for el in _static_seq_iter(v)):
                h.update(ch.encode("utf-8"))
                h.update(b"\x1f")
        elif isinstance(v, (tuple, list, collections.deque)):
            h.update(b"\x01seq\x00")
            for el in _static_seq_iter(v):
                h.update(_canonical_elem_sort_key(el, dtype_canon, include_layout, active, sort_memo).encode("utf-8"))
                h.update(b"\x1f")
        elif isinstance(v, dict):
            h.update(b"\x01dict\x00")
            for dk_i, dv_i in _static_dict_items(v):
                h.update(_canonical_elem_sort_key(dk_i, dtype_canon, include_layout, active, sort_memo).encode("utf-8"))
                h.update(b"=")
                h.update(_canonical_elem_sort_key(dv_i, dtype_canon, include_layout, active, sort_memo).encode("utf-8"))
                h.update(b"\x1f")
        else:
            np_mod = sys.modules.get("numpy")
            if np_mod is not None and isinstance(v, np_mod.ndarray):
                h.update(f"nd:{list(v.shape)}:{v.dtype}".encode("utf-8"))
                if not v.dtype.hasobject:
                    h.update(hashlib.sha256(np_mod.ascontiguousarray(v).tobytes()).hexdigest().encode("utf-8"))
                else:
                    h.update(repr(v).encode("utf-8", errors="surrogatepass"))
            elif np_mod is not None and isinstance(v, np_mod.generic):
                h.update(f"ng:{type(v).__qualname__}:{v.dtype}:{v!r}".encode("utf-8", errors="surrogatepass"))
            elif _object_has_custom_instance_attrs_or_slots(v):
                for ak, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_canonical_elem_sort_key(av, dtype_canon, include_layout, active, sort_memo).encode("utf-8"))
                    h.update(b"\x1e")
            else:
                h.update(repr(v).encode("utf-8", errors="surrogatepass"))
        dig = h.hexdigest()
    finally:
        active.discard(oid)
    sort_memo[oid] = dig
    return dig


def _canonical_input_signature(
    obj: Any,
    dtype_canon: str,
    include_layout: bool,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _active: set[int] | None = None,
    _seen_base: dict[int, int] | None = None,
    _shape_hash_memo: dict[int, str] | None = None,
    _sort_memo: dict[int, str] | None = None,
) -> Any:
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    active = _active if _active is not None else set()
    seen_base = _seen_base if _seen_base is not None else {}
    shape_hash_memo = _shape_hash_memo if _shape_hash_memo is not None else {}
    sort_memo = _sort_memo if _sort_memo is not None else {}

    def _alias_id(x: Any) -> int:
        oid_x = id(x)
        if oid_x not in seen_obj:
            seen_obj[oid_x] = len(seen_obj)
        return seen_obj[oid_x]

    if torch.is_tensor(obj):
        dt_norm = dtype_canon if obj.is_floating_point() else str(obj.dtype)
        sig: dict[str, Any] = {
            "t": "tensor",
            "shape": list(obj.shape),
            "dtype": dt_norm,
            "is_parameter": bool(type(obj) is nn.Parameter),
            "requires_grad": bool(obj.requires_grad),
        }
        if include_layout:
            if obj.layout != torch.strided:
                raise ValueError(f"Unsupported non-strided tensor layout {obj.layout} in workload identity.")
            sig["stride"] = list(obj.stride())
            sig["offset"] = int(obj.storage_offset())
            sig["is_conj"] = bool(obj.is_conj())
            sig["is_neg"] = bool(obj.is_neg())
            sig["is_view"] = bool(obj._base is not None)
            base_root = obj._base if obj._base is not None else obj
            bid = id(base_root)
            if bid not in seen_base:
                seen_base[bid] = len(seen_base)
            sig["base_group_id"] = seen_base[bid]
            # Bind hidden `_base` root metadata & dtype-normalized storage element capacity so `zeros(8)[:4]` != `zeros(16)[:4]` while FP32/BF16 inputs for same `dtype_canon` match! (Kills R12 P1-02!)
            try:
                eb_o = max(1, int(obj.element_size()))
                nb_o = int(obj.untyped_storage().nbytes())
                sig["storage_cap"] = (nb_o // eb_o) if obj.is_floating_point() else [nb_o // eb_o, nb_o % eb_o]
            except Exception:
                sig["storage_cap"] = None
            if obj._base is not None:
                ob = obj._base
                sig["base_shape"] = list(ob.shape)
                sig["base_stride"] = list(ob.stride())
                sig["base_offset"] = int(ob.storage_offset())
                sig["base_dtype"] = dtype_canon if ob.is_floating_point() else str(ob.dtype)
                sig["base_is_parameter"] = bool(type(ob) is nn.Parameter)
                sig["base_requires_grad"] = bool(ob.requires_grad)
                sig["base_is_conj"] = bool(ob.is_conj())
                sig["base_is_neg"] = bool(ob.is_neg())
                try:
                    eb_ob = max(1, int(ob.element_size()))
                    nb_ob = int(ob.untyped_storage().nbytes())
                    sig["base_storage_cap"] = (nb_ob // eb_ob) if ob.is_floating_point() else [nb_ob // eb_ob, nb_ob % eb_ob]
                except Exception:
                    sig["base_storage_cap"] = None
            sig["obj_alias_id"] = _alias_id(obj)
            st_k = _storage_identity_key(obj) if obj.device.type != "meta" else _meta_storage_identity_key(obj)
            if st_k is not None:
                if st_k not in seen_st:
                    seen_st[st_k] = len(seen_st)
                sig["storage_alias_id"] = seen_st[st_k]
            else:
                sig["storage_alias_id"] = sig["obj_alias_id"]
        return sig
    if isinstance(obj, (tuple, list, dict, set, frozenset, collections.deque)):
        oid = id(obj)
        if oid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        # O(nodes) DAG memoization preventing 2^20 blowup on diamond graphs (kills R12 P1-09!)
        if include_layout and oid in seen_obj:
            return {"t": "alias_ref", "obj_alias_id": seen_obj[oid]}
        if (not include_layout) and oid in shape_hash_memo:
            return {"t": "shape_node_sha256", "h": shape_hash_memo[oid]}
        active.add(oid)
        try:
            if isinstance(obj, tuple):
                nt_fields = _static_namedtuple_fields(type(obj))
                out_t: dict[str, Any] = {
                    "t": "namedtuple" if nt_fields is not None else "tuple",
                    "cls": type(obj).__qualname__,
                    "fields": list(nt_fields) if nt_fields is not None else [],
                }
                if include_layout:
                    out_t["obj_alias_id"] = _alias_id(obj)
                out_t["items"] = [
                    _canonical_input_signature(v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo)
                    for v in _static_seq_iter(obj)
                ]
                res_c: Any = out_t
            elif isinstance(obj, list):
                out_l: dict[str, Any] = {"t": "list", "cls": type(obj).__qualname__}
                if include_layout:
                    out_l["obj_alias_id"] = _alias_id(obj)
                out_l["items"] = [
                    _canonical_input_signature(v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo)
                    for v in _static_seq_iter(obj)
                ]
                res_c = out_l
            elif isinstance(obj, collections.deque):
                out_dq: dict[str, Any] = {
                    "t": "deque",
                    "cls": type(obj).__qualname__,
                    "maxlen": _static_deque_maxlen(obj),
                }
                if include_layout:
                    out_dq["obj_alias_id"] = _alias_id(obj)
                out_dq["items"] = [
                    _canonical_input_signature(v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo)
                    for v in _static_seq_iter(obj)
                ]
                res_c = out_dq
            elif isinstance(obj, (set, frozenset)):
                out_s: dict[str, Any] = {"t": type(obj).__name__, "cls": type(obj).__qualname__}
                if include_layout:
                    out_s["obj_alias_id"] = _alias_id(obj)
                # Canonical pre-sort using O(N) memoized alias-free digest BEFORE assigning global alias IDs (kills R13 P2-02 & R15 P1-02!)
                elems_s = list(_static_seq_iter(obj))
                elems_s.sort(
                    key=lambda v: _canonical_elem_sort_key(v, dtype_canon, include_layout, set(active), sort_memo)
                )
                out_s["items"] = [
                    _canonical_input_signature(v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo, sort_memo)
                    for v in elems_s
                ]
                res_c = out_s
            else:
                # Preserve dict insertion order, defaultdict factory (kills R7 P2-03!), and full tensor key signatures (kills R7 P1-09!)
                out_d: dict[str, Any] = {
                    "t": "dict",
                    "cls": type(obj).__qualname__,
                }
                if isinstance(obj, collections.defaultdict):
                    out_d["default_factory"] = _factory_signature(obj.default_factory)
                if include_layout:
                    out_d["obj_alias_id"] = _alias_id(obj)
                out_d["items"] = [
                    [
                        _canonical_input_signature(k, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo),
                        _canonical_input_signature(v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo),
                    ]
                    for k, v in _static_dict_items(obj)
                ]
                res_c = out_d
            if not include_layout:
                h_sh = hashlib.sha256(json.dumps(res_c, sort_keys=True).encode("utf-8")).hexdigest()[:32]
                shape_hash_memo[oid] = h_sh
                return {"t": "shape_node_sha256", "h": h_sh}
            return res_c
        finally:
            active.discard(oid)
    if type(obj) in (bool, int, str) or obj is None:
        return {"t": type(obj).__name__, "v": obj}
    if type(obj) is bytes:
        return {"t": "bytes", "v": obj.hex()}
    if type(obj) is bytearray:
        out_ba: dict[str, Any] = {"t": "bytearray", "len": _static_len(obj), "sha256": hashlib.sha256(bytes(obj)).hexdigest()}
        if include_layout:
            out_ba["obj_alias_id"] = _alias_id(obj)
        return out_ba
    if type(obj) is float:
        return {"t": "float", "v": repr(obj)}
    if type(obj) is complex:
        return {"t": "complex", "v": [repr(obj.real), repr(obj.imag)]}
    if type(obj) in (torch.dtype, torch.device, torch.layout, torch.memory_format):
        # Serialize exact value of PyTorch immutable scalars so (x, torch.float32) != (x, torch.float64) (kills R11 P1-09!)
        return {"t": f"torch_{type(obj).__name__}", "v": str(obj)}
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.ndarray):
        out_np: dict[str, Any] = {"t": "ndarray", "shape": list(obj.shape), "dtype": str(obj.dtype)}
        if not obj.dtype.hasobject:
            out_np["sha256"] = _ndarray_content_sha256(obj, np_mod)
        else:
            out_np["repr"] = repr(obj)
        np_meta_sig = _serialize_np_dtype_metadata_safe(obj.dtype)
        if np_meta_sig is not None:
            out_np["dtype_meta"] = np_meta_sig
        if include_layout:
            out_np["strides"] = list(obj.strides)
            out_np["writeable"] = bool(obj.flags.writeable)
            out_np["aligned"] = bool(obj.flags.aligned)
            out_np["c_contiguous"] = bool(obj.flags.c_contiguous)
            out_np["f_contiguous"] = bool(obj.flags.f_contiguous)
            out_np["is_view"] = bool(obj.base is not None)
            if obj.base is not None:
                root_np_sig = obj.base
                seen_nb_sig: set[int] = {id(obj), id(root_np_sig)}
                while getattr(root_np_sig, "base", None) is not None:
                    nxt_sig = root_np_sig.base
                    if id(nxt_sig) in seen_nb_sig:
                        break
                    seen_nb_sig.add(id(nxt_sig))
                    root_np_sig = nxt_sig
                if isinstance(root_np_sig, np_mod.ndarray):
                    _, _, rel_off_sig, _ = _numpy_storage_and_offset(obj, id(obj))
                    out_np["root_shape"] = [int(d) for d in root_np_sig.shape]
                    out_np["root_nbytes"] = int(root_np_sig.nbytes)
                    out_np["root_dtype"] = str(root_np_sig.dtype)
                    out_np["root_rel_byte_offset"] = int(rel_off_sig)
            out_np["obj_alias_id"] = _alias_id(obj)
        return out_np
    if np_mod is not None and isinstance(obj, np_mod.generic):
        out_ng: dict[str, Any] = {"t": "np_generic", "cls": type(obj).__qualname__, "dtype": str(obj.dtype), "v": repr(obj)}
        np_meta_g = _serialize_np_dtype_metadata_safe(obj.dtype)
        if np_meta_g is not None:
            out_ng["dtype_meta"] = np_meta_g
        return out_ng
    # Non-container custom input leaf: include module, qualname, and recursive instance attrs/slots (kills R10 P1-11 & R12 P1-09!)
    oid = id(obj)
    if oid in active:
        return {"t": "custom_leaf_cycle", "module": type(obj).__module__, "cls": type(obj).__qualname__, "obj_alias_id": _alias_id(obj)}
    if include_layout and oid in seen_obj:
        return {"t": "alias_ref", "obj_alias_id": seen_obj[oid]}
    if (not include_layout) and oid in shape_hash_memo:
        return {"t": "shape_node_sha256", "h": shape_hash_memo[oid]}
    active.add(oid)
    try:
        my_aid = _alias_id(obj) if include_layout else None
        attrs_list = [
            [str(ak), _canonical_input_signature(av, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo)]
            for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]
    finally:
        active.discard(oid)
    out_custom: dict[str, Any] = {
        "t": "custom_leaf",
        "module": type(obj).__module__,
        "cls": type(obj).__qualname__,
        "attrs": attrs_list,
    }
    if include_layout:
        out_custom["obj_alias_id"] = my_aid
        return out_custom
    h_cu = hashlib.sha256(json.dumps(out_custom, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    shape_hash_memo[oid] = h_cu
    return {"t": "shape_node_sha256", "h": h_cu}


def _to_json_lists(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_to_json_lists(x) for x in v]
    if isinstance(v, list):
        return [_to_json_lists(x) for x in v]
    return v


def _module_structure_fingerprint(mod: Any, dk: str) -> tuple[str | None, int | None, str]:
    """Build ordered, duplicate-, object/storage-alias-, non-registered-tensor-, and primitive-config-aware digest for `nn.Module` (kills R8 P0-07!).

    Verifies module hierarchy, registration order, shared submodule/parameter/buffer/non-registered-tensor
    object & storage aliasing, primitive scalar attributes, and shapes/dtypes. Cannot prove arbitrary custom
    Python `forward()` semantic equivalence.
    """
    if not isinstance(mod, nn.Module):
        return None, None, "callable_unbound"

    # O(V + E) deterministic unique-module DAG discovery covering root `mod` AND all reachable unregistered submodules (kills R13 P0-09 & P1-09!).
    seen_mods: dict[int, int] = {}
    ordered_unique_mods: list[nn.Module] = []

    def _reg_mod_id(m_obj: nn.Module) -> int:
        mid_o = id(m_obj)
        if mid_o not in seen_mods:
            seen_mods[mid_o] = len(seen_mods)
            ordered_unique_mods.append(m_obj)
        return seen_mods[mid_o]

    for _, subm in _static_named_modules(mod, remove_duplicate=True):
        _reg_mod_id(subm)
    n_reg_mods = len(ordered_unique_mods)
    for subm in _collect_all_reachable_modules(mod):
        _reg_mod_id(subm)

    # Streaming primitive & mixed-config serializer with GLOBAL object alias tracking + static C-descriptor access (kills R11 P0-04/05, R12 P0-10/P1-11/P1-12 & R13 P2-02!).
    _MAX_PRIM_NODES = 2_000_000
    _MAX_PRIM_DEPTH = 64
    prim_budget = [_MAX_PRIM_NODES]
    prim_degraded = [False]
    seen_obj_alias: dict[int, int] = {}
    prim_sort_memo: dict[int, str] = {}

    def _safe_primitive_sort_key(val_s: Any, act_s: set[int]) -> str:
        if _is_exact_immutable_scalar(val_s):
            return f"p:{type(val_s).__name__}:{val_s!r}"
        if torch.is_tensor(val_s):
            dt_n = dk if val_s.is_floating_point() else str(val_s.dtype)
            return f"t:{tuple(val_s.shape)}:{dt_n}"
        oid_s = id(val_s)
        if oid_s in act_s:
            return f"c:{type(val_s).__qualname__}"
        if oid_s in prim_sort_memo:
            return prim_sort_memo[oid_s]
        act_s.add(oid_s)
        try:
            h_s = hashlib.sha256()
            h_s.update(type(val_s).__qualname__.encode("utf-8"))
            if isinstance(val_s, (set, frozenset)):
                for ch_s in sorted(_safe_primitive_sort_key(el_s, act_s) for el_s in _static_seq_iter(val_s)):
                    h_s.update(ch_s.encode("utf-8"))
                    h_s.update(b"\x1f")
            elif isinstance(val_s, (tuple, list, collections.deque)):
                for el_s in _static_seq_iter(val_s):
                    h_s.update(_safe_primitive_sort_key(el_s, act_s).encode("utf-8"))
                    h_s.update(b"\x1f")
            elif isinstance(val_s, dict):
                for dk_s, dv_s in _static_dict_items(val_s):
                    h_s.update(_safe_primitive_sort_key(dk_s, act_s).encode("utf-8"))
                    h_s.update(b"=")
                    h_s.update(_safe_primitive_sort_key(dv_s, act_s).encode("utf-8"))
                    h_s.update(b"\x1f")
            else:
                h_s.update(repr(val_s).encode("utf-8", errors="surrogatepass"))
            dig_s = h_s.hexdigest()
        finally:
            act_s.discard(oid_s)
        prim_sort_memo[oid_s] = dig_s
        return dig_s

    def _safe_primitive_repr(
        av: Any,
        depth: int = 0,
        active: set[int] | None = None,
        alias_map: dict[int, int] | None = None,
    ) -> Any:
        amap = alias_map if alias_map is not None else seen_obj_alias
        if prim_budget[0] <= 0 or depth > _MAX_PRIM_DEPTH:
            prim_degraded[0] = True
            return ["truncated_budget", type(av).__qualname__]
        prim_budget[0] -= 1
        t_av = type(av)
        if t_av in (type(None), bool, int, float, complex, str, bytes):
            return ["prim", t_av.__name__, repr(av)]
        if t_av is range:
            return ["range", int(av.start), int(av.stop), int(av.step)]
        if t_av in (torch.dtype, torch.device, torch.layout, torch.memory_format):
            return ["torch_scalar", t_av.__name__, str(av)]
        if torch.is_tensor(av):
            dt_n = dk if av.is_floating_point() else str(av.dtype)
            return ["tensor_ref", list(av.shape), dt_n, list(av.stride()), int(av.storage_offset()), bool(av.is_conj()), bool(av.is_neg())]
        if isinstance(av, nn.Module):
            return ["module_ref", _reg_mod_id(av), t_av.__module__, t_av.__qualname__]
        np_mod = sys.modules.get("numpy")
        if np_mod is not None:
            if isinstance(av, np_mod.generic):
                if av.dtype.hasobject:
                    prim_degraded[0] = True
                    return ["np_object_generic_unverifiable", t_av.__qualname__, str(av.dtype)]
                return ["np_scalar", t_av.__qualname__, str(av.dtype), repr(av)]
            if isinstance(av, np_mod.ndarray):
                aid_np = id(av)
                if aid_np in amap:
                    return ["alias_ref", amap[aid_np]]
                amap[aid_np] = len(amap)
                if not av.dtype.hasobject and av.nbytes <= 64 * 1024 * 1024:
                    return [
                        "ndarray",
                        amap[aid_np],
                        list(av.shape),
                        str(av.dtype),
                        list(av.strides),
                        bool(av.flags.writeable),
                        bool(av.flags.aligned),
                        bool(av.flags.c_contiguous),
                        bool(av.flags.f_contiguous),
                        hashlib.sha256(np_mod.ascontiguousarray(av).tobytes()).hexdigest()[:32],
                    ]
                prim_degraded[0] = True
                return ["ndarray_unverifiable", amap[aid_np], list(av.shape), str(av.dtype)]
        if isinstance(av, (types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.BuiltinMethodType, functools.partial, types.ModuleType, type)):
            return ["non_prim", t_av.__module__, t_av.__qualname__, getattr(av, "__name__", None)]
        act = active if active is not None else set()
        aid = id(av)
        if aid in act:
            return ["cycle_ref", amap.get(aid, -1), t_av.__module__, t_av.__qualname__]
        if aid in amap:
            return ["alias_ref", amap[aid]]
        my_alias_i = len(amap)
        amap[aid] = my_alias_i
        if isinstance(av, bytearray):
            ba_bytes = memoryview(av).tobytes()
            ba_digest = hashlib.sha256(ba_bytes).hexdigest()[:32]
            if t_av is bytearray:
                return ["bytearray", my_alias_i, len(ba_bytes), ba_digest]
            act.add(aid)
            try:
                sub_a = [
                    [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                    for k_s, v_s in sorted(_iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                ]
                return ["bytearray_sub", my_alias_i, t_av.__module__, t_av.__qualname__, len(ba_bytes), ba_digest, sub_a]
            finally:
                act.discard(aid)
        act.add(aid)
        try:
            if isinstance(av, (tuple, list, collections.deque)):
                tag = f"{t_av.__module__}.{t_av.__qualname__}" if t_av not in (tuple, list, collections.deque) else t_av.__name__
                nt_flds = _static_namedtuple_fields(t_av) if isinstance(av, tuple) else None
                extra: list[Any] = [_static_deque_maxlen(av)] if isinstance(av, collections.deque) else (list(nt_flds) if nt_flds is not None else [])
                n_av = _static_len(av)
                if n_av <= 64:
                    items_p = [_safe_primitive_repr(it, depth + 1, act, amap) for it in _static_seq_iter(av)]
                    out_seq: list[Any] = [tag, my_alias_i, n_av, *extra, items_p]
                else:
                    h = hashlib.sha256()
                    for it in _static_seq_iter(av):
                        rep_it = _safe_primitive_repr(it, depth + 1, act, amap)
                        if prim_degraded[0]:
                            return ["truncated_seq", my_alias_i, tag, n_av, *extra]
                        h.update(json.dumps(rep_it, sort_keys=True).encode("utf-8"))
                        h.update(b"\x00")
                    out_seq = [tag, my_alias_i, n_av, *extra, "sha256:" + h.hexdigest()[:32]]
                if t_av not in _EXACT_STD_SEQ_CONTAINERS:
                    sub_a = [
                        [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                        for k_s, v_s in sorted(_iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    ]
                    if sub_a:
                        out_seq.append(["attrs", sub_a])
                return out_seq
            if isinstance(av, (set, frozenset)):
                tag = f"{t_av.__module__}.{t_av.__qualname__}" if t_av not in (set, frozenset) else t_av.__name__
                n_av = _static_len(av)
                # Canonical pre-sort with O(N) memoized alias-free digest BEFORE mutating global `amap` (kills R13 P2-02 & R15 P1-02!)
                elems_av = list(_static_seq_iter(av))
                if len(elems_av) > 1:
                    elems_av.sort(key=lambda it: _safe_primitive_sort_key(it, set(act)))
                    if prim_degraded[0]:
                        return ["truncated_set", my_alias_i, tag, n_av]
                rep_items: list[Any] = []
                for it in elems_av:
                    rep_it = _safe_primitive_repr(it, depth + 1, act, amap)
                    if prim_degraded[0]:
                        return ["truncated_set", my_alias_i, tag, n_av]
                    rep_items.append(rep_it)
                if n_av <= 64:
                    out_set: list[Any] = [tag, my_alias_i, n_av, rep_items]
                else:
                    h = hashlib.sha256()
                    for it in elems_av:
                        h.update(_safe_primitive_sort_key(it, set(act)).encode("utf-8"))
                        h.update(b"\x00")
                    out_set = [tag, my_alias_i, n_av, "sha256:" + h.hexdigest()[:32]]
                if t_av not in _EXACT_STD_SEQ_CONTAINERS:
                    sub_a = [
                        [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                        for k_s, v_s in sorted(_iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    ]
                    if sub_a:
                        out_set.append(["attrs", sub_a])
                return out_set
            if isinstance(av, dict):
                tag = f"{t_av.__module__}.{t_av.__qualname__}" if t_av not in (dict, collections.OrderedDict, collections.defaultdict) else t_av.__name__
                extra_d: list[Any] = [_factory_signature(av.default_factory)] if isinstance(av, collections.defaultdict) else []
                items_raw = list(_static_dict_items(av))
                n_av = len(items_raw)
                if n_av <= 64:
                    pairs_p = [
                        [_safe_primitive_repr(dk_i, depth + 1, act, amap), _safe_primitive_repr(dv_i, depth + 1, act, amap)]
                        for dk_i, dv_i in items_raw
                    ]
                    out_dict: list[Any] = [tag, my_alias_i, n_av, *extra_d, pairs_p]
                else:
                    h = hashlib.sha256()
                    for dk_i, dv_i in items_raw:
                        rep_k = _safe_primitive_repr(dk_i, depth + 1, act, amap)
                        rep_v = _safe_primitive_repr(dv_i, depth + 1, act, amap)
                        if prim_degraded[0]:
                            return ["truncated_dict", my_alias_i, tag, n_av, *extra_d]
                        h.update(json.dumps([rep_k, rep_v], sort_keys=True).encode("utf-8"))
                        h.update(b"\x00")
                    out_dict = [tag, my_alias_i, n_av, *extra_d, "sha256:" + h.hexdigest()[:32]]
                if t_av not in _EXACT_STD_DICT_CONTAINERS:
                    sub_a = [
                        [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                        for k_s, v_s in sorted(_iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    ]
                    if sub_a:
                        out_dict.append(["attrs", sub_a])
                return out_dict
            # Custom helper object: serialize its class + global alias ID + recursively inspect instance attributes/slots!
            c_attrs = [
                [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                for k_s, v_s in sorted(_iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            ]
            return ["custom_obj", my_alias_i, t_av.__module__, t_av.__qualname__, c_attrs]
        finally:
            act.discard(aid)

    def _safe_torch_extra_repr(subm: nn.Module) -> str:
        # Only invoke genuine `torch.nn.*` `extra_repr` bound to a real trusted `torch.nn.*` module globals dict (blocks spoofed `__module__`!)
        cls_s = type(subm)
        if cls_s.__getattribute__ is not object.__getattribute__ or cls_s.__getattr__ is not nn.Module.__getattr__:
            return ""
        erepr_fn = getattr(cls_s, "extra_repr", None)
        if isinstance(erepr_fn, types.FunctionType):
            emod = str(getattr(erepr_fn, "__module__", "") or "")
            emod_obj = sys.modules.get(emod) if emod.startswith("torch.nn.") else None
            if emod_obj is not None and _is_trusted_module_obj(emod_obj) and getattr(erepr_fn, "__globals__", None) is vars(emod_obj):
                try:
                    return str(erepr_fn(subm))
                except Exception:
                    return ""
        return ""

    # Emit O(V + E) unique-module DAG rows with FULL ordered child `_modules` edges for BOTH registered AND unregistered submodules! (Kills R13 P0-09 & P1-09!)
    dag_mod_rows = []
    mod_idx = 0
    while mod_idx < len(ordered_unique_mods):
        subm = ordered_unique_mods[mod_idx]
        mid_i = seen_mods[id(subm)]
        child_edges = [
            [str(cname), (_reg_mod_id(cmod) if isinstance(cmod, nn.Module) else None)]
            for cname, cmod in _static_dict_items(_static_module_registry(subm, "_modules"))
            if isinstance(cmod, nn.Module) or cmod is None
        ]
        erepr = _safe_torch_extra_repr(subm)
        prim_attrs = [
            [str(ak), _safe_primitive_repr(av)]
            for ak, av in sorted(_iter_instance_attr_items(subm, skip_nn_internal=True), key=lambda kv: str(kv[0]))
        ]
        dag_mod_rows.append(
            [mid_i, bool(mod_idx < n_reg_mods), type(subm).__module__, type(subm).__qualname__, erepr, child_edges, prim_attrs]
        )
        mod_idx += 1

    p_count = sum(int(p.numel()) for _, p in _static_named_parameters(mod, remove_duplicate=True))
    if prim_degraded[0]:
        return None, p_count, "nn_module_unverifiable_config_unbound"
    p_top, b_top, extra_top = _collect_module_alias_topology(mod, norm_float_dtype=dk)

    mod_payload = {
        "cls": type(mod).__qualname__,
        "module": type(mod).__module__,
        "dag_mods_ordered": dag_mod_rows,
        "params_ordered": _to_json_lists(p_top),
        "buffers_ordered": _to_json_lists(b_top),
        "extra_tensors_ordered": _to_json_lists(extra_top),
    }
    digest = hashlib.sha256(json.dumps(mod_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return digest, p_count, "nn_module_ordered_tree_with_storage_aliases_and_primitive_attrs"


def _parse_bench_dtype_strict(dtype: Any) -> tuple[torch.dtype, str]:
    """Canonical strict parser for benchmark float dtypes; rejects None and non-float dtypes cleanly (kills R15 P2-08!)."""
    if dtype is None:
        raise ValueError("Unsupported benchmark dtype=None; specify one of fp32, bf16, fp16, fp64.")
    _MAP: dict[Any, tuple[torch.dtype, str]] = {
        torch.float32: (torch.float32, "fp32"),
        torch.bfloat16: (torch.bfloat16, "bf16"),
        torch.float16: (torch.float16, "fp16"),
        torch.float64: (torch.float64, "fp64"),
    }
    if isinstance(dtype, torch.dtype):
        if dtype not in _MAP:
            raise ValueError(f"Unsupported torch.dtype={dtype!r} for benchmark; expected float32/bfloat16/float16/float64.")
        return _MAP[dtype]
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"Unsupported benchmark dtype={dtype!r}; expected fp32/bf16/fp16/fp64.")
    s = dtype.strip().lower().removeprefix("torch.")
    _STR_MAP: dict[str, tuple[torch.dtype, str]] = {
        "fp32": (torch.float32, "fp32"),
        "float32": (torch.float32, "fp32"),
        "float": (torch.float32, "fp32"),
        "bf16": (torch.bfloat16, "bf16"),
        "bfloat16": (torch.bfloat16, "bf16"),
        "fp16": (torch.float16, "fp16"),
        "float16": (torch.float16, "fp16"),
        "half": (torch.float16, "fp16"),
        "fp64": (torch.float64, "fp64"),
        "float64": (torch.float64, "fp64"),
        "double": (torch.float64, "fp64"),
    }
    if s not in _STR_MAP:
        raise ValueError(f"Unsupported benchmark dtype={dtype!r}; expected fp32/bf16/fp16/fp64.")
    return _STR_MAP[s]


def build_workload_identity(
    baseline: Any,
    example_input: Any,
    *,
    dtype: Any,
    eval_mode: bool,
    phase_scope: str = "fwd",
    candidate: Any | None = None,
    label_baseline: str | None = None,
    label_candidate: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic workload descriptor & SHA-256 fingerprints shared by `optimize_module` and `benchmark_pair`."""
    _validate_supported_input_graph(example_input)
    eval_mode_b = _require_bool(eval_mode, "eval_mode")
    tdt, dk = _parse_bench_dtype_strict(dtype)

    # Canonicalize layout against the unified `(pos, kw)` input representation so shape tuples `(4, 32)` match
    # contiguous tensors `torch.randn(4, 32)` while transposed/non-contiguous `x.T` (including meta tensors! kills R8 P1-08!)
    # retain their exact layout, shared storage aliases, and conj/neg flags!
    if isinstance(example_input, tuple) and _contains_tensor(example_input):
        shape_target: Any = (example_input, {})
        layout_target: Any = (example_input, {})
    elif isinstance(example_input, dict) and _contains_tensor(example_input):
        shape_target = ((), example_input)
        layout_target = ((), example_input)
    elif torch.is_tensor(example_input):
        shape_target = ((example_input,), {})
        layout_target = ((example_input,), {})
    else:
        pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
        shape_target = (pos_meta, kw_meta)
        layout_target = (pos_meta, kw_meta)

    shape_sig = _canonical_input_signature(shape_target, dk, include_layout=False)
    layout_sig = _canonical_input_signature(layout_target, dk, include_layout=True)
    input_shape_digest = hashlib.sha256(json.dumps(shape_sig, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    input_layout_digest = hashlib.sha256(json.dumps(layout_sig, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    param_digest, param_count, base_id_kind = _module_structure_fingerprint(baseline, dk)
    if candidate is not None:
        cand_digest, cand_pcount, cand_id_kind = _module_structure_fingerprint(candidate, dk)
    else:
        cand_digest, cand_pcount, cand_id_kind = None, None, "unspecified"

    return {
        "schema": "proofline.workload.v2",
        "workload_match_scope": "structural_primitive_attrs_and_input_schema_only",
        "baseline_class": type(baseline).__qualname__,
        "baseline_identity_kind": base_id_kind,
        "candidate_class": type(candidate).__qualname__ if candidate is not None else None,
        "candidate_identity_kind": cand_id_kind,
        "candidate_structure_digest": cand_digest,
        "candidate_param_count": cand_pcount,
        "weights_value_bound": False,
        "label_baseline": label_baseline,
        "label_candidate": label_candidate,
        "baseline_param_count": param_count,
        "baseline_param_digest": param_digest,
        "input_shape_digest": input_shape_digest,
        "input_layout_digest": input_layout_digest,
        "dtype_canonical": dk,
        "torch_dtype": str(tdt),
        "eval_mode": eval_mode_b,
        "phase_scope": str(phase_scope),
    }


# ---------------------------------------------------------------------------
# Unified Alias- & Overlapping-Storage-Preserving Input Cloning & Freezing
# ---------------------------------------------------------------------------

def _reapply_lazy_view_flags(v: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Preserve PyTorch lazy conjugate, lazy negative view bits, `requires_grad`, and exact `nn.Parameter` class on reconstructed storage views (kills R9 P1-01!)."""
    req_g = bool(src.requires_grad)
    is_param = type(src) is nn.Parameter
    out = v
    if (not is_param) and req_g and (not out.requires_grad) and (out.is_floating_point() or out.is_complex()):
        out.requires_grad_(True)
    if bool(out.is_conj()) != bool(src.is_conj()):
        out = out.conj()
    if bool(out.is_neg()) != bool(src.is_neg()):
        if hasattr(torch, "_neg_view"):
            out = torch._neg_view(out)
        else:
            out = out.neg()
    if is_param:
        return nn.Parameter(out, requires_grad=req_g)
    return out


def _derive_view_from_base(
    base_c: torch.Tensor,
    dt_use: torch.dtype,
    sizes: tuple[int, ...],
    strides: tuple[int, ...],
    offset: int,
) -> torch.Tensor:
    """Construct a storage view directly from cloned root `base_c` preserving `_base` and shared `_version` (kills R11 P1-01!)."""
    with torch.no_grad():
        if base_c.dtype == dt_use:
            return base_c.as_strided(sizes, strides, offset)
        n_st_b = int(base_c.untyped_storage().nbytes())
        eb_b = max(1, int(base_c.element_size()))
        eb_t = max(1, int(torch.empty(0, dtype=dt_use).element_size()))
        base_1d = base_c.as_strided((n_st_b // eb_b,), (1,), 0)
        if base_c.is_complex() and not dt_use.is_complex and dt_use.is_floating_point and eb_b == 2 * eb_t:
            return torch.view_as_real(base_1d).reshape(-1).as_strided(sizes, strides, offset)
        if (not base_c.is_complex()) and base_c.is_floating_point() and dt_use.is_complex and eb_t == 2 * eb_b:
            n_pairs = (n_st_b // eb_b) // 2
            return torch.view_as_complex(base_1d[: n_pairs * 2].reshape(n_pairs, 2)).as_strided(sizes, strides, offset)
        u8_v = base_1d.view(torch.uint8)
        typed_v = u8_v[: (n_st_b // eb_t) * eb_t].view(dt_use)
        return typed_v.as_strided(sizes, strides, offset)


def _clone_tensor_preserve_storage(
    t: torch.Tensor,
    dev: torch.device,
    dt_use: torch.dtype,
    storage_memo: dict[tuple[Any, ...], Any],
    storage_dtypes_seen: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    storage_view_counts: dict[tuple[Any, ...], int] | None = None,
    base_clone_memo: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Clone a materialized tensor preserving overlapping views, exact `_base` root/view & `_version` topology, conj/neg bits, distinct 0-byte storages, and rejecting lossy mixed-dtype casts (kills R10 P1-01 & R11 P1-01!)."""
    if base_clone_memo is not None and t._base is None and id(t) in base_clone_memo:
        return base_clone_memo[id(t)]
    raw_st = t.untyped_storage()
    st_k = _storage_identity_key(t) or ("fallback", id(t), str(t.device))
    if storage_dtypes_seen is not None:
        sd_set = storage_dtypes_seen.setdefault(st_k, set())
        sd_set.add(t.dtype)
        if t._base is not None:
            sd_set.add(t._base.dtype)
        if len(sd_set) > 1 and dt_use != t.dtype:
            raise ValueError(
                f"Input contains mixed-dtype reinterpretation views ({sorted(str(d) for d in sd_set)}) "
                f"sharing one underlying storage; casting to {dt_use} cannot preserve both value conversion and byte aliasing."
            )

    def _get_cloned_storage_carrier(src_t: torch.Tensor, tgt_dt: torch.dtype) -> torch.Tensor:
        r_st = src_t.untyped_storage()
        if tgt_dt == src_t.dtype:
            skey = ("raw", st_k, str(dev))
            c_u8 = storage_memo.get(skey)
            if c_u8 is None:
                raw_u8 = torch.empty(0, dtype=torch.uint8, device=src_t.device).set_(r_st, 0, (r_st.nbytes(),), (1,))
                c_u8 = raw_u8.detach().to(device=dev).clone()
                storage_memo[skey] = c_u8
            return c_u8
        ckey = ("cast", st_k, src_t.dtype, tgt_dt, str(dev))
        c_base = storage_memo.get(ckey)
        if c_base is None:
            elem_b = max(1, src_t.element_size())
            n_st_elems = r_st.nbytes() // elem_b
            base_1d = torch.empty(0, dtype=src_t.dtype, device=src_t.device).set_(r_st, 0, (n_st_elems,), (1,))
            c_base = base_1d.detach().to(device=dev, dtype=tgt_dt).clone()
            storage_memo[ckey] = c_base
        return c_base

    if t._base is not None:
        orig_base = t._base
        b_id = id(orig_base)
        base_c = base_clone_memo.get(b_id) if base_clone_memo is not None else None
        if base_c is None:
            base_dt = dt_use if (orig_base.dtype == t.dtype) else orig_base.dtype
            carrier_b = _get_cloned_storage_carrier(orig_base, base_dt)
            b_raw = torch.empty(0, dtype=base_dt, device=dev).set_(
                carrier_b.untyped_storage(), orig_base.storage_offset(), orig_base.size(), orig_base.stride()
            )
            base_c = _reapply_lazy_view_flags(b_raw, orig_base)
            if base_clone_memo is not None:
                base_clone_memo[b_id] = base_c
        v = _derive_view_from_base(base_c, dt_use, tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))
        return _reapply_lazy_view_flags(v, t)

    carrier = _get_cloned_storage_carrier(t, dt_use)
    v = torch.empty(0, dtype=dt_use, device=dev).set_(
        carrier.untyped_storage(), t.storage_offset(), t.size(), t.stride()
    )
    out = _reapply_lazy_view_flags(v, t)
    if base_clone_memo is not None:
        base_clone_memo[id(t)] = out
    return out


def _class_has_writable_slots(cls: type) -> bool:
    for base in cls.__mro__:
        if base is object or base in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in base.__dict__.items():
            if isinstance(desc, types.MemberDescriptorType) and attr_name not in ("__dict__", "__weakref__"):
                return True
    return False


def _object_has_custom_instance_attrs_or_slots(obj: Any) -> bool:
    d = _static_instance_dict(obj)
    if isinstance(d, dict) and len(d) > 0:
        return True
    for cls in type(obj).__mro__:
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in cls.__dict__.items():
            if isinstance(desc, types.MemberDescriptorType) and attr_name not in ("__dict__", "__weakref__"):
                try:
                    desc.__get__(obj, type(obj))
                    return True
                except AttributeError:
                    pass
    return False


def _is_clean_namedtuple_class(cls: type) -> bool:
    """Verify `cls` is a slot-free standard `collections.namedtuple` / `typing.NamedTuple` WITHOUT custom `__new__` or copy hooks (kills R9 P1-03 & R12 P1-11!)."""
    nt_fields = _static_namedtuple_fields(cls)
    if not (issubclass(cls, tuple) and nt_fields is not None):
        return False
    if _class_has_writable_slots(cls) or _class_has_custom_copy_hooks(cls, is_nn_module=False):
        return False
    new_fn = getattr(cls, "__new__", None)
    if new_fn is tuple.__new__:
        return True
    if not isinstance(new_fn, types.FunctionType):
        return False
    new_mod = str(getattr(new_fn, "__module__", "") or "")
    new_code = getattr(new_fn, "__code__", None)
    if (
        new_mod.startswith("namedtuple_")
        and getattr(new_code, "co_filename", None) == "<string>"
        and new_fn.__closure__ is None
    ):
        return True
    return False


def _has_inspectable_python_state(obj: Any) -> bool:
    """Return True iff `obj` is a pure-Python instance whose entire state resides in `__dict__`/`__slots__` (no opaque C extension base; kills R11 P1-06!)."""
    for base in type(obj).__mro__:
        if base is object:
            continue
        if not bool(base.__flags__ & (1 << 9)):  # Py_TPFLAGS_HEAPTYPE
            return False
    return True


def _verify_input_clone_disjoint(orig: Any, clone: Any) -> bool:
    """Verify cloned input graph shares ZERO mutable object IDs or tensor storages with `orig` (kills R11 P0-01!)."""
    orig_mut_ids: set[int] = set()
    orig_st_keys: set[tuple[Any, ...]] = set()
    _collect_orig_mutable_ids(orig, orig_mut_ids, orig_st_keys)
    clone_mut_ids: set[int] = set()
    clone_st_keys: set[tuple[Any, ...]] = set()
    _collect_orig_mutable_ids(clone, clone_mut_ids, clone_st_keys)
    return orig_mut_ids.isdisjoint(clone_mut_ids) and orig_st_keys.isdisjoint(clone_st_keys)


def _validate_supported_input_graph(
    val: Any,
    _active: set[int] | None = None,
    _tensors_out: list[torch.Tensor] | None = None,
    _done: set[int] | None = None,
    _ndarrays_out: list[Any] | None = None,
) -> None:
    """Unified O(nodes) pre-flight input graph validator (deeply rejects cycles, unsupported container subclasses, nested callables/types/modules/generators/nn.Module inside custom leaves, custom instance attrs on tensors/hidden `_base`/containers, detached `_base` views, object-dtype NumPy arrays, tensor subclasses, opaque identity-eq leaves, overlapping distinct tensor/NumPy buffers, multi-root shared storages, and custom copy hooks BEFORE fingerprint/execution; kills R8-R13!)."""
    is_top = _active is None
    active = _active if _active is not None else set()
    tensors = _tensors_out if _tensors_out is not None else []
    done = _done if _done is not None else set()
    ndarrays = _ndarrays_out if _ndarrays_out is not None else []

    if torch.is_tensor(val):
        vid_t = id(val)
        if vid_t in done:
            return
        if type(val) not in (torch.Tensor, nn.Parameter):
            raise ValueError(
                f"Custom Tensor/Parameter subclass {type(val).__qualname__!r} is not supported in example_input."
            )
        if val.layout != torch.strided:
            raise ValueError(
                f"Unsupported non-strided tensor layout {val.layout} in example_input."
            )
        if val.grad is not None:
            raise ValueError(
                f"example_input {type(val).__qualname__} carries a non-None .grad tensor, "
                "which isolated cloning and torch.no_grad execution cannot preserve."
            )
        if _instance_has_custom_copy_hooks(val):
            raise ValueError("example_input tensor carries an instance-level copy/pickle hook.")
        if _object_has_custom_instance_attrs_or_slots(val):
            raise ValueError(
                f"example_input {type(val).__qualname__} carries custom Python instance attributes or slots, "
                "which cannot be preserved across isolated cloning."
            )
        if val._base is not None:
            base_t = val._base
            val_st_k = _storage_identity_key(val) if val.device.type != "meta" else _meta_storage_identity_key(val)
            base_st_k = _storage_identity_key(base_t) if base_t.device.type != "meta" else _meta_storage_identity_key(base_t)
            if val_st_k is None or base_st_k is None or val_st_k != base_st_k:
                raise ValueError(
                    "example_input tensor view has storage detached from its _base tensor (e.g. via set_()); "
                    "isolated cloning cannot preserve detached _base topology."
                )
            # Recursively validate hidden `_base` root (exact type, copy hooks, custom Python attrs/slots; kills R13 P0-06!).
            if id(base_t) not in active:
                active.add(vid_t)
                try:
                    _validate_supported_input_graph(base_t, active, tensors, done, ndarrays)
                finally:
                    active.discard(vid_t)
        tensors.append(val)
        done.add(vid_t)
        return

    if _is_exact_immutable_scalar(val):
        return

    if isinstance(val, (tuple, list, dict)):
        vid = id(val)
        if vid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if vid in done:
            return
        cls = type(val)
        if cls not in (tuple, list, dict, collections.OrderedDict, collections.defaultdict):
            is_clean_nt = (
                isinstance(val, tuple)
                and _is_clean_namedtuple_class(cls)
                and _static_instance_dict(val) is None
                and not _instance_has_custom_copy_hooks(val)
                and not _class_has_unisolated_state(cls)
            )
            if not is_clean_nt:
                raise ValueError(
                    f"Unsupported input container subclass {cls.__qualname__!r}: use plain tuple, list, dict, "
                    "OrderedDict, defaultdict, or standard slot-free NamedTuple without custom __new__."
                )
        else:
            if _object_has_custom_instance_attrs_or_slots(val):
                raise ValueError(
                    f"example_input container {cls.__qualname__!r} carries custom Python instance attributes or slots, "
                    "which cannot be preserved across isolated cloning."
                )
            if cls is collections.defaultdict:
                df = val.default_factory
                if df is not None and not _is_strictly_immutable(df):
                    raise ValueError(
                        "benchmark_pair cannot safely isolate input collections.defaultdict with a stateful or non-immutable default_factory."
                    )
        active.add(vid)
        try:
            if isinstance(val, dict):
                for k, v in _static_dict_items(val):
                    _validate_supported_input_graph(k, active, tensors, done, ndarrays)
                    _validate_supported_input_graph(v, active, tensors, done, ndarrays)
            else:
                for v in _static_seq_iter(val):
                    _validate_supported_input_graph(v, active, tensors, done, ndarrays)
        finally:
            active.discard(vid)
        done.add(vid)
    elif isinstance(val, (set, frozenset, collections.deque)):
        vid = id(val)
        if vid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if vid in done:
            return
        cls = type(val)
        if cls not in (set, frozenset, collections.deque):
            raise ValueError(
                f"Unsupported input container subclass {cls.__qualname__!r}: use plain set, frozenset, or deque."
            )
        if _object_has_custom_instance_attrs_or_slots(val):
            raise ValueError(
                f"example_input container {cls.__qualname__!r} carries custom Python instance attributes or slots."
            )
        active.add(vid)
        try:
            elems_seq = list(_static_seq_iter(val))
            if cls in (set, frozenset) and any(_contains_tensor(v) for v in elems_seq):
                raise ValueError(
                    f"Input {cls.__name__} containing Tensor(s) is not supported (unordered tensor collections cannot preserve deterministic alias/comparison semantics); use tuple, list, or deque."
                )
            for v in elems_seq:
                _validate_supported_input_graph(v, active, tensors, done, ndarrays)
        finally:
            active.discard(vid)
        done.add(vid)
    else:
        # Reject ALL callables (including custom callable instances with `__call__`!), types, modules, generators, coroutines, frames, code objects, memoryviews, and nn.Module ANYWHERE in example_input (kills R10 P0-02, R11 P0-01 & R12 P0-01!)
        if callable(val) or isinstance(
            val,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                functools.partial,
                types.ModuleType,
                type,
                types.GeneratorType,
                types.CoroutineType,
                types.AsyncGeneratorType,
                types.CodeType,
                types.FrameType,
                types.TracebackType,
                memoryview,
                nn.Module,
            ),
        ):
            raise ValueError(
                f"Unsupported callable, type, module, or non-isolatable leaf {type(val).__qualname__!r} in example_input "
                "(deepcopy cannot isolate callable/type/module/runtime-object state)."
            )
        if type(val) is bytearray:
            pass
        else:
            np_mod = sys.modules.get("numpy")
            if np_mod is not None and isinstance(val, (np_mod.ndarray, np_mod.generic)):
                if (isinstance(val, np_mod.ndarray) and type(val) is not np_mod.ndarray) or _has_custom_copy_protocol(val) or _object_has_custom_instance_attrs_or_slots(val):
                    raise ValueError(f"Unsupported NumPy input subclass/hook on {type(val).__qualname__!r}.")
                if _np_dtype_has_unsafe_metadata(val.dtype):
                    raise ValueError(f"Unsupported NumPy dtype metadata with mutable state on {type(val).__qualname__!r}.")
                if val.dtype.hasobject:
                    # Reject object-dtype NumPy arrays/scalars (deepcopy bypasses tensor dtype/device materialization AND breaks internal alias mutation auditing; kills R13 P1-03 & P1-04!).
                    raise ValueError(
                        f"Unsupported object-dtype NumPy {type(val).__qualname__!r} in example_input "
                        "(object arrays cannot guarantee unified tensor materialization or internal alias mutation auditing); "
                        "use standard Python containers (tuple/list/dict) or numeric NumPy arrays."
                    )
                if isinstance(val, np_mod.ndarray):
                    _clone_ndarray_preserve_layout(val)
                    ndarrays.append(val)
            else:
                vid = id(val)
                if vid in active:
                    raise ValueError("Cyclic custom input objects are not supported in benchmark_pair.")
                if vid in done:
                    return
                if _has_custom_copy_protocol(val):
                    raise ValueError(f"Unsupported input leaf {type(val).__qualname__!r} with custom copy/pickle protocol.")
                # Audit reachable class-level mutable state on custom input leaves with the same rigor as nn.Module (kills R10 P0-01!)
                if _has_any_unisolated_reachable_class_state(val):
                    raise ValueError(
                        f"Unsupported input leaf {type(val).__qualname__!r} with mutable or unisolated class-level state."
                    )
                if _collect_all_reachable_tensors(val):
                    raise ValueError(
                        f"Unsupported non-container object {type(val).__qualname__!r} holding tensors in example_input; "
                        "pass tensors via tuple, list, dict, deque, or NamedTuple."
                    )
                if type(val).__eq__ is object.__eq__ and not _has_inspectable_python_state(val):
                    raise ValueError(
                        f"Unsupported opaque custom input leaf {type(val).__qualname__!r} with identity-only __eq__."
                    )
                # Deeply validate ALL instance attributes & slots of custom input objects so nested functions/types/modules/cycles cannot slip past! (Kills R11 P0-01!)
                active.add(vid)
                try:
                    for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                        _validate_supported_input_graph(av, active, tensors, done, ndarrays)
                finally:
                    active.discard(vid)
                done.add(vid)

    if is_top and (tensors or ndarrays):
        if _has_overlapping_distinct_storages(tensors, ndarrays_a=ndarrays):
            raise ValueError(
                "example_input contains distinct storages or NumPy arrays with overlapping physical memory ranges "
                "(e.g., overlapping NumPy slices or torch.from_numpy(a) paired with a); isolated cloning cannot preserve overlapping external buffers."
            )
        # Reject multiple distinct root tensors sharing one underlying storage (e.g. `(x, x.detach())` vs `(x, set_(x.storage))`),
        # because PyTorch does not expose C++ VariableVersion identity without mutating inputs (kills R12 P1-01!).
        roots_by_st: dict[tuple[Any, ...], set[int]] = {}
        for t_chk in tensors:
            st_k_chk = _storage_identity_key(t_chk) if t_chk.device.type != "meta" else _meta_storage_identity_key(t_chk)
            if st_k_chk is None:
                continue
            b_root = t_chk._base if t_chk._base is not None else t_chk
            roots_by_st.setdefault(st_k_chk, set()).add(id(b_root))
        if any(len(rids) > 1 for rids in roots_by_st.values()):
            raise ValueError(
                "example_input contains multiple distinct root tensors (e.g. x and x.detach() or independent set_() roots) "
                "sharing one underlying storage; isolated cloning cannot provably distinguish shared vs independent C++ version counters without mutating inputs."
            )


def _check_no_cycles_and_collect_storage_dtypes(
    val: Any,
    _active: set[int] | None = None,
    _storage_dtypes: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    _done: set[int] | None = None,
) -> dict[tuple[Any, ...], set[torch.dtype]]:
    active = _active if _active is not None else set()
    st_dtypes = _storage_dtypes if _storage_dtypes is not None else {}
    done = _done if _done is not None else set()
    if torch.is_tensor(val):
        st_k = _storage_identity_key(val) if val.device.type != "meta" else _meta_storage_identity_key(val)
        if st_k is not None:
            sd = st_dtypes.setdefault(st_k, set())
            sd.add(val.dtype)
            if val._base is not None:
                sd.add(val._base.dtype)
        return st_dtypes
    if isinstance(val, (tuple, list, dict, collections.deque, set, frozenset)):
        vid = id(val)
        if vid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if vid in done:
            return st_dtypes
        active.add(vid)
        try:
            if isinstance(val, dict):
                if isinstance(val, collections.defaultdict) and val.default_factory is not None:
                    _check_no_cycles_and_collect_storage_dtypes(val.default_factory, active, st_dtypes, done)
                for k, v in _static_dict_items(val):
                    _check_no_cycles_and_collect_storage_dtypes(k, active, st_dtypes, done)
                    _check_no_cycles_and_collect_storage_dtypes(v, active, st_dtypes, done)
            else:
                for v in _static_seq_iter(val):
                    _check_no_cycles_and_collect_storage_dtypes(v, active, st_dtypes, done)
        finally:
            active.discard(vid)
        done.add(vid)
    return st_dtypes


def _collect_storage_view_counts(val: Any) -> dict[tuple[Any, ...], int]:
    """Count distinct tensor objects referencing each underlying storage key so sibling views preserve shared `_version`/`_base` (kills R10 P1-01!)."""
    counts: dict[tuple[Any, ...], int] = {}
    seen_tids: set[int] = set()
    for t in _collect_all_reachable_tensors(val):
        tid = id(t)
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        st_k = _storage_identity_key(t) if t.device.type != "meta" else _meta_storage_identity_key(t)
        if st_k is not None:
            counts[st_k] = counts.get(st_k, 0) + 1
    return counts


def _new_empty_like_container(val: Any) -> Any:
    """Construct an isolated empty copy of a supported input container; NEVER falls back to shallow `copy.copy(val); clear()` (kills R8 P0-06!)."""
    cls = type(val)
    if cls is collections.defaultdict:
        df = val.default_factory
        if df is not None and not _is_strictly_immutable(df):
            raise ValueError(
                "benchmark_pair cannot safely isolate input collections.defaultdict with a stateful or non-immutable default_factory."
            )
        return collections.defaultdict(df)
    if cls is list:
        return []
    if cls is collections.deque:
        return collections.deque(maxlen=_static_deque_maxlen(val))
    if cls is dict:
        return {}
    if cls is collections.OrderedDict:
        return collections.OrderedDict()
    raise ValueError(
        f"Cannot safely construct isolated copy of unsupported input container subclass {cls.__qualname__!r}."
    )


def _materialize_meta_tensor_preserve_layout(
    val: torch.Tensor,
    dev: torch.device,
    tdt: torch.dtype,
    gen: torch.Generator,
    st_memo: dict[tuple[Any, ...], Any],
    storage_dtypes_seen: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    storage_view_counts: dict[tuple[Any, ...], int] | None = None,
    base_clone_memo: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Materialize a meta tensor preserving stride, storage_offset, shared meta storage aliasing, exact `_base` & `_version` topology, and conj/neg flags (kills R8 P1-08, R10 P1-01 & R11 P1-01!)."""
    if base_clone_memo is not None and val._base is None and id(val) in base_clone_memo:
        return base_clone_memo[id(val)]
    if val.is_complex():
        dt_use = torch.complex128 if tdt == torch.float64 else torch.complex64
    elif val.is_floating_point():
        dt_use = tdt
    else:
        dt_use = val.dtype

    meta_st_k = _meta_storage_identity_key(val) or ("meta_fallback", id(val))
    sd_set = storage_dtypes_seen.get(meta_st_k, set()) if storage_dtypes_seen is not None else set()
    if len(sd_set) > 1 and dt_use != val.dtype:
        raise ValueError(
            f"Meta input contains mixed-dtype views ({sorted(str(d) for d in sd_set)}) sharing one meta storage; "
            f"casting to {dt_use} cannot preserve byte aliasing."
        )

    strides = tuple(int(s) for s in val.stride())
    sizes = tuple(int(s) for s in val.size())
    offset = int(val.storage_offset())
    if offset < 0 or any(s < 0 for s in strides):
        raise ValueError(f"Unsupported negative offset/stride on meta input: offset={offset}, stride={strides}.")

    elem_b = max(1, int(val.element_size()))
    try:
        st_nbytes = int(val.untyped_storage().nbytes())
    except Exception:
        st_nbytes = 0
    if val.numel() == 0:
        min_elems = 0
    else:
        max_idx = offset + sum((sz - 1) * st for sz, st in zip(sizes, strides))
        min_elems = max_idx + 1
    n_st_elems = max(st_nbytes // elem_b, min_elems)
    n_st_bytes = max(st_nbytes, min_elems * elem_b)

    if len(sd_set) > 1 and dt_use == val.dtype:
        # Mixed-dtype meta storage with no cast: share ONE raw byte base tensor across all dtype views (kills R9 P1-06 & R10 P2-01!).
        # Fill 16-bit half-words in [0x3800, 0x3F00): EVERY 16-bit (fp16/bf16), 32-bit (fp32), AND 64-bit (fp64)
        # reinterpretation has a finite non-zero normal exponent (provably never NaN or Inf!).
        mkey: tuple[Any, ...] = ("meta_raw", meta_st_k, str(dev))
        base_u8 = st_memo.get(mkey)
        if base_u8 is None or int(base_u8.numel()) < n_st_bytes:
            if n_st_bytes == 0:
                base_u8 = torch.empty(0, device=dev, dtype=torch.uint8)
            else:
                n_h16 = (n_st_bytes + 1) // 2
                h16_cpu = torch.randint(0x3800, 0x3F00, (n_h16,), dtype=torch.int16, device="cpu", generator=gen)
                u8_cpu = h16_cpu.view(torch.uint8)[:n_st_bytes].clone()
                base_u8 = u8_cpu.to(device=dev)
            st_memo[mkey] = base_u8
        carrier_st = base_u8.untyped_storage()
    else:
        mkey = ("meta_base", meta_st_k, val.dtype, dt_use, str(dev))
        base_t = st_memo.get(mkey)
        if base_t is None or int(base_t.numel()) < n_st_elems:
            if n_st_elems == 0:
                base_t = torch.empty(0, device=dev, dtype=dt_use)
            elif val.is_complex():
                r_cpu = torch.randn((n_st_elems,), dtype=torch.float32, device="cpu", generator=gen)
                i_cpu = torch.randn((n_st_elems,), dtype=torch.float32, device="cpu", generator=gen)
                base_t = torch.complex(r_cpu, i_cpu).to(device=dev, dtype=dt_use)
            elif val.is_floating_point():
                t_cpu = torch.randn((n_st_elems,), dtype=torch.float32, device="cpu", generator=gen)
                base_t = t_cpu.to(device=dev, dtype=dt_use)
            elif val.dtype == torch.bool:
                t_cpu = torch.randint(0, 2, (n_st_elems,), dtype=torch.int64, device="cpu", generator=gen).to(torch.bool)
                base_t = t_cpu.to(device=dev)
            elif val.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                t_cpu = torch.randint(0, 8, (n_st_elems,), dtype=torch.int64, device="cpu", generator=gen).to(val.dtype)
                base_t = t_cpu.to(device=dev)
            else:
                base_t = torch.zeros((n_st_elems,), device=dev, dtype=val.dtype)
            st_memo[mkey] = base_t
        carrier_st = base_t.untyped_storage()

    if val._base is not None:
        orig_base = val._base
        b_id = id(orig_base)
        base_c = base_clone_memo.get(b_id) if base_clone_memo is not None else None
        if base_c is None:
            base_c = _materialize_meta_tensor_preserve_layout(
                orig_base, dev, tdt, gen, st_memo, storage_dtypes_seen, storage_view_counts, base_clone_memo
            )
            if base_clone_memo is not None:
                base_clone_memo[b_id] = base_c
        v = _derive_view_from_base(base_c, dt_use, sizes, strides, offset)
        out = _reapply_lazy_view_flags(v, val)
    else:
        v = torch.empty(0, dtype=dt_use, device=dev).set_(carrier_st, offset, sizes, strides)
        out = _reapply_lazy_view_flags(v, val)
        if base_clone_memo is not None:
            base_clone_memo[id(val)] = out

    if (
        tuple(out.shape) != sizes
        or tuple(out.stride()) != strides
        or int(out.storage_offset()) != offset
        or bool(out.is_conj()) != bool(val.is_conj())
        or bool(out.is_neg()) != bool(val.is_neg())
        or bool(out.requires_grad) != bool(val.requires_grad)
        or (type(out) is nn.Parameter) != (type(val) is nn.Parameter)
        or (out._base is not None) != (val._base is not None)
    ):
        raise ValueError("Failed to preserve meta tensor layout/offset/flags/_base during seeded materialization.")
    return out


def _materialize_seeded_graph(
    val: Any,
    dev: torch.device,
    tdt: torch.dtype,
    gen: torch.Generator,
    _obj_memo: dict[int, Any] | None = None,
    _storage_memo: dict[tuple[Any, ...], Any] | None = None,
    _storage_dtypes: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _storage_counts: dict[tuple[Any, ...], int] | None = None,
    _base_memo: dict[int, torch.Tensor] | None = None,
    _ct_memo: dict[int, bool] | None = None,
) -> Any:
    """Materialize a unified `(pos, kw)` object graph preserving container subclasses, aliases, cross-leaf shared objects, meta layouts, exact `_base`/`_version` topology, and disjointness from `val` (kills R9 P1-03/05, R10 P1-01 & R11 P0-01/P1-01!)."""
    is_top = _obj_memo is None
    ct_memo = _ct_memo if _ct_memo is not None else {}
    if _storage_dtypes is None:
        _storage_dtypes = _check_no_cycles_and_collect_storage_dtypes(val)
    if _storage_counts is None:
        _storage_counts = _collect_storage_view_counts(val)
    obj_memo = _obj_memo if _obj_memo is not None else {}
    st_memo = _storage_memo if _storage_memo is not None else {}
    dc_memo = _dc_memo if _dc_memo is not None else {}
    base_memo = _base_memo if _base_memo is not None else {}
    if _is_top_root := (_obj_memo is None):
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo: dict[int, Any] = {}
            ro_roots: list[Any] = []
            for _nd in _collect_all_reachable_ndarrays(val):
                _nid = id(_nd)
                if type(_nd) is np_mod_pre.ndarray and (not _nd.dtype.hasobject) and _nid not in dc_memo:
                    _nd_c = _clone_ndarray_preserve_layout(_nd, _base_memo=nd_base_memo, _ro_roots_out=ro_roots)
                    obj_memo[_nid] = _nd_c
                    dc_memo[_nid] = _nd_c
            for _rr in ro_roots:
                if _rr.flags.writeable:
                    _rr.setflags(write=False)
    vid = id(val)
    if vid in obj_memo:
        return obj_memo[vid]

    if torch.is_tensor(val):
        if val.device.type == "meta":
            out = _materialize_meta_tensor_preserve_layout(val, dev, tdt, gen, st_memo, _storage_dtypes, _storage_counts, base_memo)
        else:
            if val.is_complex():
                dt_use = torch.complex128 if tdt == torch.float64 else torch.complex64
            elif val.is_floating_point():
                dt_use = tdt
            else:
                dt_use = val.dtype
            out = _clone_tensor_preserve_storage(val, dev, dt_use, st_memo, _storage_dtypes, _storage_counts, base_memo)
        obj_memo[vid] = out
        dc_memo[vid] = out
        return out

    if isinstance(val, tuple):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        items = [_materialize_seeded_graph(v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo) for v in _static_seq_iter(val)]
        nt_f = _static_namedtuple_fields(type(val))
        out = tuple.__new__(type(val), items) if nt_f is not None else type(val)(items)
        obj_memo[vid] = out
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out
        if is_top and not _verify_input_clone_disjoint(val, out):
            raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
        return out
    if isinstance(val, list):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out_l = _new_empty_like_container(val)
        obj_memo[vid] = out_l
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_l
        for v in _static_seq_iter(val):
            out_l.append(_materialize_seeded_graph(v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo))
        if is_top and not _verify_input_clone_disjoint(val, out_l):
            raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
        return out_l
    if isinstance(val, collections.deque):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out_dq = _new_empty_like_container(val)
        obj_memo[vid] = out_dq
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_dq
        for v in _static_seq_iter(val):
            out_dq.append(_materialize_seeded_graph(v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo))
        if is_top and not _verify_input_clone_disjoint(val, out_dq):
            raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
        return out_dq
    if isinstance(val, (set, frozenset)):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        s_elems = [_materialize_seeded_graph(v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo) for v in _static_seq_iter(val)]
        out_s = type(val)(s_elems)
        obj_memo[vid] = out_s
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_s
        if is_top and not _verify_input_clone_disjoint(val, out_s):
            raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
        return out_s
    if isinstance(val, dict):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out_d = _new_empty_like_container(val)
        obj_memo[vid] = out_d
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_d
        for k, v in _static_dict_items(val):
            ck = k if type(k) in (str, int, float, bool, bytes, complex, type(None)) else _materialize_seeded_graph(k, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
            out_d[ck] = _materialize_seeded_graph(v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
        if is_top and not _verify_input_clone_disjoint(val, out_d):
            raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
        return out_d
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and type(val) is np_mod.ndarray:
        if vid in dc_memo:
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out = _clone_ndarray_preserve_layout(val)
        obj_memo[vid] = out
        dc_memo[vid] = out
        if is_top and not _verify_input_clone_disjoint(val, out):
            raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
        return out
    out = copy.deepcopy(val, dc_memo)
    obj_memo[vid] = out
    if is_top and not _verify_input_clone_disjoint(val, out):
        raise ValueError("Isolated input materialization failed to separate mutable objects from original example_input.")
    return out


def _clone_graph(
    obj: Any,
    _obj_memo: dict[int, Any] | None = None,
    _storage_memo: dict[tuple[Any, ...], Any] | None = None,
    _storage_dtypes: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _storage_counts: dict[tuple[Any, ...], int] | None = None,
    _base_memo: dict[int, torch.Tensor] | None = None,
    _ct_memo: dict[int, bool] | None = None,
) -> Any:
    """Clone unified `(pos, kw)` preserving container subclasses, aliases, cross-leaf shared objects, exact `_base`/`_version` topology, and disjointness from `obj` (kills R9 P1-03/05, R10 P1-01, R11 P0-01/P1-01 & R12 P0-05!)."""
    is_top = _obj_memo is None
    ct_memo = _ct_memo if _ct_memo is not None else {}
    if _storage_dtypes is None:
        _storage_dtypes = _check_no_cycles_and_collect_storage_dtypes(obj)
    if _storage_counts is None:
        _storage_counts = _collect_storage_view_counts(obj)
    obj_memo = _obj_memo if _obj_memo is not None else {}
    st_memo = _storage_memo if _storage_memo is not None else {}
    dc_memo = _dc_memo if _dc_memo is not None else {}
    base_memo = _base_memo if _base_memo is not None else {}
    if is_top:
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo: dict[int, Any] = {}
            ro_roots: list[Any] = []
            for _nd in _collect_all_reachable_ndarrays(obj):
                _nid = id(_nd)
                if type(_nd) is np_mod_pre.ndarray and (not _nd.dtype.hasobject) and _nid not in dc_memo:
                    _nd_c = _clone_ndarray_preserve_layout(_nd, _base_memo=nd_base_memo, _ro_roots_out=ro_roots)
                    obj_memo[_nid] = _nd_c
                    dc_memo[_nid] = _nd_c
            for _rr in ro_roots:
                if _rr.flags.writeable:
                    _rr.setflags(write=False)
    oid = id(obj)
    if oid in obj_memo:
        return obj_memo[oid]

    if torch.is_tensor(obj):
        out = _clone_tensor_preserve_storage(obj, obj.device, obj.dtype, st_memo, _storage_dtypes, _storage_counts, base_memo)
        obj_memo[oid] = out
        dc_memo[oid] = out
        return out
    if isinstance(obj, tuple):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        items = [_clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo) for v in _static_seq_iter(obj)]
        nt_f = _static_namedtuple_fields(type(obj))
        out = tuple.__new__(type(obj), items) if nt_f is not None else type(obj)(items)
        obj_memo[oid] = out
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out
        if is_top and not _verify_input_clone_disjoint(obj, out):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out
    if isinstance(obj, list):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out_l = _new_empty_like_container(obj)
        obj_memo[oid] = out_l
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_l
        for v in _static_seq_iter(obj):
            out_l.append(_clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo))
        if is_top and not _verify_input_clone_disjoint(obj, out_l):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_l
    if isinstance(obj, collections.deque):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out_dq = _new_empty_like_container(obj)
        obj_memo[oid] = out_dq
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_dq
        for v in _static_seq_iter(obj):
            out_dq.append(_clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo))
        if is_top and not _verify_input_clone_disjoint(obj, out_dq):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_dq
    if isinstance(obj, (set, frozenset)):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        s_elems = [_clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo) for v in _static_seq_iter(obj)]
        out_s = type(obj)(s_elems)
        obj_memo[oid] = out_s
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_s
        if is_top and not _verify_input_clone_disjoint(obj, out_s):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_s
    if isinstance(obj, dict):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out_d = _new_empty_like_container(obj)
        obj_memo[oid] = out_d
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_d
        for k, v in _static_dict_items(obj):
            ck = k if type(k) in (str, int, float, bool, bytes, complex, type(None)) else _clone_graph(k, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
            out_d[ck] = _clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
        if is_top and not _verify_input_clone_disjoint(obj, out_d):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_d
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and type(obj) is np_mod.ndarray:
        if oid in dc_memo:
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out = _clone_ndarray_preserve_layout(obj)
        obj_memo[oid] = out
        dc_memo[oid] = out
        if is_top and not _verify_input_clone_disjoint(obj, out):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out
    out = copy.deepcopy(obj, dc_memo)
    obj_memo[oid] = out
    if is_top and not _verify_input_clone_disjoint(obj, out):
        raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
    return out


def _safe_tensor_version(t: torch.Tensor) -> int | None:
    try:
        return int(t._version)
    except RuntimeError:
        return None


def _collect_other_internal_aliases(
    obj: Any,
    seen_obj: dict[int, int],
    *,
    _active: set[int] | None = None,
    _expanded: set[int] | None = None,
    collect_refs: list[Any] | None = None,
) -> list[tuple[Any, ...]]:
    """Capture full recursive internal object alias topology AND real object IDs inside non-container custom input leaves in O(nodes) (kills R9 P1-05, R12 P0-07 & R13 P0-08!)."""
    expanded = _expanded if _expanded is not None else set()
    rows: list[tuple[Any, ...]] = []
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return rows

    def _visit_child(prefix: tuple[Any, ...], val: Any) -> None:
        if _is_exact_immutable_scalar(val) or isinstance(val, (type, types.ModuleType)):
            return
        vid = id(val)
        if vid not in seen_obj:
            seen_obj[vid] = len(seen_obj)
        rows.append((*prefix, type(val).__qualname__, seen_obj[vid], vid))
        if collect_refs is not None:
            collect_refs.append(val)
        if vid in expanded:
            return
        expanded.add(vid)
        _expand_node(prefix, val)

    def _expand_node(prefix: tuple[Any, ...], cur: Any) -> None:
        if torch.is_tensor(cur):
            if _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _visit_child((*prefix, "t_attr", str(ak)), av)
            return
        if isinstance(cur, (list, tuple, collections.deque)):
            for idx, it in enumerate(_static_seq_iter(cur)):
                _visit_child((*prefix, "seq", idx), it)
            if type(cur) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _visit_child((*prefix, "c_attr", str(ak)), av)
            return
        if isinstance(cur, (set, frozenset)):
            for idx, it in enumerate(_static_seq_iter(cur)):
                _visit_child((*prefix, "set", idx), it)
            if type(cur) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _visit_child((*prefix, "c_attr", str(ak)), av)
            return
        if isinstance(cur, dict):
            for idx, (dk_i, dv_i) in enumerate(_static_dict_items(cur)):
                if not _is_exact_immutable_scalar(dk_i):
                    _visit_child((*prefix, "dk", idx), dk_i)
                dk_tag = (type(dk_i).__qualname__, repr(dk_i)) if _is_exact_immutable_scalar(dk_i) else ("obj", idx)
                _visit_child((*prefix, "dv", idx, dk_tag), dv_i)
            if type(cur) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _visit_child((*prefix, "c_attr", str(ak)), av)
            return
        for ak, av in sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])):
            _visit_child((*prefix, "attr", str(ak)), av)

    oid = id(obj)
    if oid in expanded:
        return rows
    expanded.add(oid)
    _expand_node((), obj)
    return rows


def _other_internal_aliases_match(
    before_rows: list[tuple[Any, ...]],
    after_obj: Any,
    seen_b_aid: dict[int, int],
    seen_obj: dict[int, int],
    *,
    check_real_identity: bool = True,
) -> bool:
    """Verify internal object alias topology AND (when `check_real_identity=True`) real sub-object identity inside a custom leaf (kills R11 P1-05 & R13 P0-08!)."""
    after_rows = _collect_other_internal_aliases(after_obj, seen_obj)
    if len(before_rows) != len(after_rows):
        return False
    for b_row, a_row in zip(before_rows, after_rows):
        if len(b_row) != len(a_row) or len(b_row) < 2 or b_row[:-2] != a_row[:-2]:
            return False
        b_sub_aid, b_real_id = b_row[-2], b_row[-1]
        a_sub_aid, a_real_id = a_row[-2], a_row[-1]
        if check_real_identity and b_real_id != a_real_id:
            return False
        if b_sub_aid not in seen_b_aid:
            seen_b_aid[b_sub_aid] = len(seen_b_aid)
        if seen_b_aid[b_sub_aid] != a_sub_aid:
            return False
    return True


class _CompactAttrBudgetExceeded(Exception):
    pass


def _snapshot_tensor_custom_attrs_compact(
    t: torch.Tensor,
    *,
    max_bytes: int | None = None,
    _budget_acc: list[int] | None = None,
    _seen_cost: set[int] | None = None,
    _truncated_out: list[bool] | None = None,
) -> list[tuple[str, Any]] | None:
    """Capture a lightweight O(nodes) DAG-memoized, clone-free, weakref-safe post-call signature of custom Python attrs/slots on `t` (kills R11 P1-04, R13 P1-07 & R22 P1-03!)."""
    if not _object_has_custom_instance_attrs_or_slots(t):
        return None
    active: set[int] = {id(t)}
    done_memo: set[int] = set()
    b_acc = _budget_acc if _budget_acc is not None else [0]
    s_cost = _seen_cost if _seen_cost is not None else set()

    def _charge(n_b: int) -> None:
        if max_bytes is not None:
            cur = b_acc[0] + n_b
            b_acc[0] = cur
            if cur > max_bytes:
                raise _CompactAttrBudgetExceeded()

    def _sig(v: Any) -> Any:
        if torch.is_tensor(v):
            vid = id(v)
            if vid in active:
                _charge(64)
                return ("tensor_cycle", vid)
            if vid in done_memo:
                _charge(64)
                return ("tensor_dag_ref", vid)
            if vid not in s_cost:
                s_cost.add(vid)
                _charge(1024)
            else:
                _charge(64)
            st_k = _storage_identity_key(v) or ("fallback", vid, str(v.device))
            raw_st = v.untyped_storage()
            sub_a = None
            grad_sig = None
            active.add(vid)
            try:
                if v.grad is not None:
                    grad_sig = _sig(v.grad)
                if _object_has_custom_instance_attrs_or_slots(v):
                    sub_a = [
                        (str(k_s), _sig(v_s))
                        for k_s, v_s in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    ]
            finally:
                active.discard(vid)
            done_memo.add(vid)
            return (
                "tensor",
                vid,
                st_k,
                v.dtype,
                tuple(v.shape),
                tuple(v.stride()),
                int(v.storage_offset()),
                bool(v.is_conj()),
                bool(v.is_neg()),
                bool(type(v) is nn.Parameter),
                bool(v.requires_grad),
                bool(v._base is not None),
                _safe_tensor_version(v),
                _tensor_content_sha256(v),
                int(raw_st.nbytes()),
                _storage_raw_sha256(raw_st),
                grad_sig,
                sub_a,
            )
        if _is_exact_immutable_scalar(v):
            if type(v) is float:
                _charge(128)
                return ("float", struct.pack("!d", v))
            if type(v) is complex:
                _charge(128)
                return ("complex", struct.pack("!d", v.real), struct.pack("!d", v.imag))
            _charge(128 + (len(v) if isinstance(v, (bytes, str)) else 0))
            return ("scalar", type(v), v)
        vid = id(v)
        if vid in active:
            _charge(64)
            return ("cycle", type(v), vid)
        if vid in done_memo:
            _charge(64)
            return ("dag_ref", type(v), vid)
        if vid not in s_cost:
            s_cost.add(vid)
            _charge(256)
        else:
            _charge(64)
        def _container_cattrs_sig(obj_c: Any) -> Any:
            if type(obj_c) in (tuple, list, collections.deque, set, frozenset, dict, bytearray):
                return None
            if not _object_has_custom_instance_attrs_or_slots(obj_c):
                return None
            return tuple(
                (str(k_s), _sig(v_s))
                for k_s, v_s in sorted(_iter_instance_attr_items(obj_c, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            )

        active.add(vid)
        try:
            if isinstance(v, (tuple, list, collections.deque)):
                res_s: Any = (
                    "seq",
                    type(v),
                    getattr(v, "_fields", None),
                    getattr(v, "maxlen", None) if isinstance(v, collections.deque) else None,
                    vid,
                    tuple(_sig(x) for x in _static_seq_iter(v)),
                    _container_cattrs_sig(v),
                )
            elif isinstance(v, (set, frozenset)):
                res_s = (
                    "set",
                    type(v),
                    vid,
                    tuple(sorted(repr(_sig(x)) for x in _static_seq_iter(v))),
                    _container_cattrs_sig(v),
                )
            elif isinstance(v, dict):
                res_s = (
                    "dict",
                    type(v),
                    v.default_factory if isinstance(v, collections.defaultdict) else None,
                    vid,
                    tuple((_sig(k), _sig(val_d)) for k, val_d in _static_dict_items(v)),
                    _container_cattrs_sig(v),
                )
            elif isinstance(v, bytearray):
                res_s = ("bytearray", type(v), vid, len(v), hashlib.sha256(bytes(v)).hexdigest(), _container_cattrs_sig(v))
            else:
                np_mod = sys.modules.get("numpy")
                if np_mod is not None and isinstance(v, np_mod.ndarray):
                    res_s = ("ndarray", vid, _np_ndarray_compact_sig(v, np_mod))
                else:
                    sub_items = tuple(
                        (str(k_s), _sig(v_s))
                        for k_s, v_s in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    )
                    res_s = ("obj", type(v), vid, sub_items)
        finally:
            active.discard(vid)
        done_memo.add(vid)
        return res_s

    try:
        return [
            (str(ak), _sig(av))
            for ak, av in sorted(_iter_instance_attr_items(t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]
    except _CompactAttrBudgetExceeded:
        if _truncated_out is not None:
            _truncated_out[0] = True
        return None


def _clone_ndarray_preserve_layout(
    arr: Any,
    *,
    allow_broadcast_fallback: bool = False,
    _base_memo: dict[int, Any] | None = None,
    _ro_roots_out: list[Any] | None = None,
) -> Any:
    """Clone an exact NumPy `ndarray` preserving strides, writeable/aligned/contiguous flags, and root `.base` chain (kills R14 P0-03/P0-04 & R15 P0-05!)."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None or type(arr) is not np_mod.ndarray:
        raise ValueError("Expected exact numpy.ndarray for layout-preserving clone.")
    if arr.dtype.hasobject:
        raise ValueError("Unsupported object-dtype NumPy ndarray for layout-preserving clone.")
    if (not allow_broadcast_fallback) and _np_dtype_has_unsafe_metadata(arr.dtype):
        raise ValueError("Unsupported NumPy ndarray dtype metadata with mutable state.")
    item_sz = max(1, int(arr.dtype.itemsize))
    strides_t = tuple(int(s) for s in arr.strides)
    shape_t = tuple(int(d) for d in arr.shape)
    has_zero_stride_alias = bool(arr.size > 1 and any(s == 0 for d, s in zip(shape_t, strides_t) if d > 1))
    if has_zero_stride_alias:
        if allow_broadcast_fallback:
            try:
                if item_sz > 0:
                    idx_sl = tuple(slice(0, 1) if (d > 1 and s == 0) else slice(None) for d, s in zip(shape_t, strides_t))
                    core_src = arr[idx_sl]
                    non_b = [(d, s) for d, s in zip(shape_t, strides_t) if d > 1 and s != 0]
                    non_ov = True
                    prev_sp = item_sz
                    for d_nb, s_nb in sorted(non_b, key=lambda pair: abs(pair[1])):
                        if abs(s_nb) < prev_sp:
                            non_ov = False
                            break
                        prev_sp = d_nb * abs(s_nb)
                    min_b = sum((d - 1) * s for d, s in non_b if s < 0)
                    max_b = sum((d - 1) * s for d, s in non_b if s > 0)
                    span_b = (max_b - min_b) + item_sz
                    if non_ov and span_b <= 64 * 1024 * 1024:
                        raw_buf = np_mod.zeros(span_b, dtype=np_mod.uint8)
                        rel_off = -min_b
                        core_st = tuple(0 if (d > 1 and s == 0) else s for d, s in zip(shape_t, strides_t))
                        dst_core = np_mod.ndarray(shape=core_src.shape, dtype=arr.dtype, buffer=raw_buf, offset=rel_off, strides=core_st)
                        if core_src.size > 0:
                            np_mod.copyto(dst_core, core_src)
                        out_b = np_mod.ndarray(shape=shape_t, dtype=arr.dtype, buffer=raw_buf, offset=rel_off, strides=strides_t)
                        if not arr.flags.writeable:
                            out_b.setflags(write=False)
                        return out_b
                    core = np_mod.array(core_src, copy=True, order="C")
                    b_strides = tuple(0 if (d > 1 and s == 0) else cs for d, s, cs in zip(shape_t, strides_t, core.strides))
                    out_b = np_mod.ndarray(shape=shape_t, dtype=arr.dtype, buffer=core, offset=0, strides=b_strides)
                    if not arr.flags.writeable:
                        out_b.setflags(write=False)
                    return out_b
            except Exception:
                pass
            if arr.size > 16_777_216:
                raise ValueError("Unsupported huge 0-stride NumPy ndarray fallback clone.")
            return copy.deepcopy(arr)
        raise ValueError("Unsupported NumPy ndarray with 0-stride self-aliasing dimensions in example_input.")
    deferred_root_ro: Any = None
    if arr.base is None:
        if arr.flags.c_contiguous:
            out = np_mod.array(arr, copy=True, order="C")
        elif arr.flags.f_contiguous:
            out = np_mod.array(arr, copy=True, order="F")
        else:
            if allow_broadcast_fallback:
                return copy.deepcopy(arr)
            raise ValueError("Unsupported non-contiguous standalone NumPy ndarray without view base.")
    else:
        root = arr.base
        seen_bases: set[int] = set()
        while getattr(root, "base", None) is not None:
            rid_b = id(root)
            if rid_b in seen_bases:
                break
            seen_bases.add(rid_b)
            root = root.base
        if (
            type(root) is not np_mod.ndarray
            or root.dtype.hasobject
            or not (root.flags.c_contiguous or root.flags.f_contiguous)
            or int(root.nbytes) > 256 * 1024 * 1024
        ):
            if allow_broadcast_fallback:
                return copy.deepcopy(arr)
            raise ValueError("Unsupported NumPy ndarray view base (non-ndarray, object-dtype, non-contiguous, or exceeds 256 MiB).")
        arr_ptr = int(arr.__array_interface__["data"][0])
        root_ptr = int(root.__array_interface__["data"][0])
        rel_byte_off = arr_ptr - root_ptr
        if arr.size == 0:
            if not (0 <= rel_byte_off <= int(root.nbytes)):
                if allow_broadcast_fallback:
                    return copy.deepcopy(arr)
                raise ValueError("NumPy empty view points outside its root base buffer.")
            use_off = rel_byte_off
        else:
            min_rel = sum((d - 1) * st for d, st in zip(shape_t, strides_t) if d > 1 and st < 0)
            max_rel = sum((d - 1) * st for d, st in zip(shape_t, strides_t) if d > 1 and st > 0)
            if (rel_byte_off + min_rel) < 0 or (rel_byte_off + max_rel + item_sz) > int(root.nbytes):
                if allow_broadcast_fallback:
                    return copy.deepcopy(arr)
                raise ValueError("NumPy view stride span falls outside its root base buffer.")
            use_off = rel_byte_off
        root_id = id(root)
        root_clone = _base_memo.get(root_id) if _base_memo is not None else None
        if root_clone is None:
            r_order = "C" if root.flags.c_contiguous else "F"
            root_clone = np_mod.array(root, copy=True, order=r_order)
            if _base_memo is not None:
                _base_memo[root_id] = root_clone
            if not root.flags.writeable:
                if _ro_roots_out is not None:
                    _ro_roots_out.append(root_clone)
                else:
                    deferred_root_ro = root_clone
        out = np_mod.ndarray(
            shape=shape_t,
            dtype=arr.dtype,
            buffer=root_clone,
            offset=use_off,
            strides=strides_t,
        )
    if not arr.flags.writeable:
        out.setflags(write=False)
    if deferred_root_ro is not None and deferred_root_ro.flags.writeable:
        deferred_root_ro.setflags(write=False)
    base_mismatch = bool(out.base is not None) != bool(arr.base is not None)
    if (not base_mismatch) and isinstance(arr.base, np_mod.ndarray):
        base_mismatch = not (
            isinstance(out.base, np_mod.ndarray)
            and out.base.dtype == arr.base.dtype
            and tuple(out.base.shape) == tuple(arr.base.shape)
            and int(out.base.size) == int(arr.base.size)
            and tuple(int(s) for s in out.base.strides) == tuple(int(s) for s in arr.base.strides)
        )
    mismatch = (
        tuple(out.shape) != shape_t
        or out.dtype != arr.dtype
        or tuple(int(s) for s in out.strides) != strides_t
        or bool(out.flags.writeable) != bool(arr.flags.writeable)
        or bool(out.flags.aligned) != bool(arr.flags.aligned)
        or bool(out.flags.c_contiguous) != bool(arr.flags.c_contiguous)
        or bool(out.flags.f_contiguous) != bool(arr.flags.f_contiguous)
        or base_mismatch
    )
    if mismatch:
        if allow_broadcast_fallback:
            return copy.deepcopy(arr)
        raise ValueError(
            "Failed to preserve NumPy ndarray layout/flags/view topology across isolated clone "
            f"(strides={strides_t}, writeable={arr.flags.writeable}, aligned={arr.flags.aligned}, is_view={arr.base is not None})."
        )
    return out


def _ndarray_content_sha256(arr: Any, np_mod: Any) -> str:
    """Compute SHA-256 of ndarray raw logical bytes without materializing huge 0-stride broadcasts (kills R21 P1-04/P1-10!)."""
    if arr.dtype.hasobject:
        return repr(arr)
    if arr.size == 0:
        return hashlib.sha256().hexdigest()
    h = hashlib.sha256()
    if getattr(arr.dtype, "names", None):
        dt_fields = arr.dtype.fields or {}
        st_sig = tuple(
            (fn_s, int(dt_fields[fn_s][1]), str(dt_fields[fn_s][0].str))
            for fn_s in arr.dtype.names
            if fn_s in dt_fields
        )
        h.update(f"npstruct:{tuple(int(d) for d in arr.shape)}:{int(arr.dtype.itemsize)}:{st_sig!r}:".encode("utf-8"))
        for fn_s in arr.dtype.names:
            h.update(fn_s.encode("utf-8") + b"\x00" + _ndarray_content_sha256(arr[fn_s], np_mod).encode("ascii") + b"\x00")
        return h.hexdigest()
    sub = arr
    if sub.size > 1 and any(d > 1 and s == 0 for d, s in zip(sub.shape, sub.strides)):
        h.update(f"npzstride:{tuple(int(d) for d in sub.shape)}:{tuple(int(s) for s in sub.strides)}:".encode("ascii"))
        idx_sl = tuple(slice(0, 1) if (d > 1 and s == 0) else slice(None) for d, s in zip(sub.shape, sub.strides))
        sub = sub[idx_sl]
    _CHUNK_ELEMS = 1_048_576

    def _feed_np(cur: Any) -> None:
        if cur.size > 2 * _CHUNK_ELEMS:
            for ax, d_sz in enumerate(cur.shape):
                if d_sz > 1:
                    sub_stride = max(1, cur.size // d_sz)
                    step = max(1, _CHUNK_ELEMS // sub_stride)
                    if step < d_sz:
                        base_sl = [slice(None)] * cur.ndim
                        for off in range(0, d_sz, step):
                            base_sl[ax] = slice(off, min(d_sz, off + step))
                            _feed_np(cur[tuple(base_sl)])
                        return
        h.update(memoryview(np_mod.ascontiguousarray(cur).view(np_mod.uint8).reshape(-1)))

    _feed_np(sub)
    return h.hexdigest()


def _np_ndarray_compact_sig(arr: Any, np_mod: Any) -> tuple[Any, ...]:
    """Compact signature covering ndarray layout, writeable/aligned/contiguous flags, visible payload, and root `.base` bytes/storage (kills R18 P1-02 & R21 P1-04!)."""
    vis_digest = _ndarray_content_sha256(arr, np_mod)
    root_np = arr
    seen_nb: set[int] = {id(arr)}
    while getattr(root_np, "base", None) is not None:
        nxt_b = root_np.base
        if id(nxt_b) in seen_nb:
            break
        seen_nb.add(id(nxt_b))
        root_np = nxt_b
    root_sig: Any = None
    if root_np is not arr:
        if torch.is_tensor(root_np):
            try:
                raw_rs = root_np.untyped_storage()
                root_sig = ("tensor_root", int(raw_rs.nbytes()), _storage_raw_sha256(raw_rs), bool(root_np.requires_grad))
            except Exception:
                root_sig = ("tensor_root_id", id(root_np))
        elif isinstance(root_np, np_mod.ndarray):
            r_dig = _ndarray_content_sha256(root_np, np_mod)
            root_sig = (
                "np_root",
                tuple(root_np.shape),
                str(root_np.dtype),
                tuple(int(s) for s in root_np.strides),
                bool(root_np.flags.writeable),
                bool(root_np.flags.aligned),
                r_dig,
            )
        elif isinstance(root_np, (bytes, bytearray, memoryview)):
            try:
                root_sig = ("buf_root", hashlib.sha256(bytes(root_np)).hexdigest())
            except Exception:
                root_sig = ("buf_root_id", id(root_np))
    return (
        type(arr),
        tuple(arr.shape),
        str(arr.dtype),
        arr.dtype.byteorder,
        _serialize_np_dtype_metadata_safe(arr.dtype),
        tuple(int(s) for s in arr.strides),
        bool(arr.flags.writeable),
        bool(arr.flags.aligned),
        bool(arr.flags.c_contiguous),
        bool(arr.flags.f_contiguous),
        bool(arr.base is not None),
        vis_digest,
        root_sig,
    )


def _grad_compact_sig(g: torch.Tensor | None) -> tuple[Any, ...] | None:
    """Identity, layout, storage, flags, version, and content signature for `.grad` compact audit (kills R18 P1-01!)."""
    if g is None:
        return None
    return (
        id(g),
        _storage_identity_key(g) or ("fallback", id(g), str(g.device)),
        g.dtype,
        tuple(g.shape),
        tuple(g.stride()),
        int(g.storage_offset()),
        bool(g.is_conj()),
        bool(g.is_neg()),
        bool(g.requires_grad),
        _tensor_content_sha256(g),
        _safe_tensor_version(g),
    )


def _snapshot_hidden_base_meta(
    t: torch.Tensor,
    *,
    compact: bool,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _attr_budget_max: int | None = None,
    _attr_budget_acc: list[int] | None = None,
    _attr_seen_cost: set[int] | None = None,
) -> dict[str, Any] | None:
    """Capture live metadata, storage identity/hash, & custom Python attrs of a tensor's hidden `_base` root (kills R13 P1-01 & R14 P0-02/P1-01!)."""
    ob = t._base
    if ob is None:
        return None
    ob_raw_st = ob.untyped_storage()
    ob_st_k = _storage_identity_key(ob) or ("fallback", id(ob), str(ob.device))
    st_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    ob_st_pair = st_memo.get(ob_st_k)
    if ob_st_pair is None:
        ob_st_pair = (int(ob_raw_st.nbytes()), _storage_raw_sha256(ob_raw_st))
        st_memo[ob_st_k] = ob_st_pair
    meta: dict[str, Any] = {
        "real_obj_id": id(ob),
        "real_storage_key": ob_st_k,
        "storage_nbytes": ob_st_pair[0],
        "storage_sha256": ob_st_pair[1],
        "dtype": ob.dtype,
        "shape": tuple(ob.shape),
        "stride": tuple(ob.stride()),
        "offset": int(ob.storage_offset()),
        "is_conj": bool(ob.is_conj()),
        "is_neg": bool(ob.is_neg()),
        "is_parameter": bool(type(ob) is nn.Parameter),
        "requires_grad": bool(ob.requires_grad),
        "has_grad": bool(ob.grad is not None),
        "grad_sha256": _tensor_content_sha256(ob.grad) if ob.grad is not None else None,
        "grad_compact_sig": _grad_compact_sig(ob.grad),
        "version": _safe_tensor_version(ob),
        "custom_attrs_compact": None,
    }
    _bm_tr = [False]
    meta["custom_attrs_compact"] = _snapshot_tensor_custom_attrs_compact(
        ob,
        max_bytes=_attr_budget_max,
        _budget_acc=_attr_budget_acc,
        _seen_cost=_attr_seen_cost,
        _truncated_out=_bm_tr,
    )
    if _bm_tr[0]:
        meta["_custom_attrs_truncated"] = True
    if not compact:
        meta["_obj_ref"] = ob
        meta["_storage_ref"] = ob_raw_st
    else:
        meta["weak_ref"] = weakref.ref(ob)
    return meta


def _hidden_base_tensor_mutated(
    b_base_meta: dict[str, Any],
    ob: torch.Tensor,
    *,
    check_real_identity: bool,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    """Verify a live hidden `_base` tensor against its captured metadata, storage identity/SHA-256, & custom attrs (shared across live views and pinned bases; kills R16 P1-06!)."""
    if check_real_identity and id(ob) != b_base_meta["real_obj_id"]:
        return True
    ob_st_k = _storage_identity_key(ob) or ("fallback", id(ob), str(ob.device))
    if check_real_identity and "real_storage_key" in b_base_meta and ob_st_k != b_base_meta["real_storage_key"]:
        return True
    if "storage_nbytes" in b_base_meta or "storage_sha256" in b_base_meta:
        hm = _checked_st_hashes if _checked_st_hashes is not None else {}
        ob_pair = hm.get(ob_st_k)
        if ob_pair is None:
            ob_raw_st = ob.untyped_storage()
            ob_pair = (int(ob_raw_st.nbytes()), _storage_raw_sha256(ob_raw_st))
            hm[ob_st_k] = ob_pair
        if "storage_nbytes" in b_base_meta and ob_pair[0] != b_base_meta["storage_nbytes"]:
            return True
        if "storage_sha256" in b_base_meta and ob_pair[1] != b_base_meta["storage_sha256"]:
            return True
    if (
        ob.dtype != b_base_meta["dtype"]
        or tuple(ob.shape) != b_base_meta["shape"]
        or tuple(ob.stride()) != b_base_meta["stride"]
        or int(ob.storage_offset()) != b_base_meta["offset"]
        or bool(ob.is_conj()) != b_base_meta["is_conj"]
        or bool(ob.is_neg()) != b_base_meta["is_neg"]
        or bool(type(ob) is nn.Parameter) != b_base_meta["is_parameter"]
        or bool(ob.requires_grad) != b_base_meta["requires_grad"]
        or bool(ob.grad is not None) != b_base_meta.get("has_grad", False)
        or (ob.grad is not None and _grad_compact_sig(ob.grad) != b_base_meta.get("grad_compact_sig"))
        or (check_real_identity and _safe_tensor_version(ob) != b_base_meta["version"])
    ):
        return True
    if b_base_meta.get("_custom_attrs_truncated"):
        return False
    _ca_tr_b = [False]
    cur_ca = _snapshot_tensor_custom_attrs_compact(ob, max_bytes=max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024), _truncated_out=_ca_tr_b)
    if _ca_tr_b[0]:
        return True
    b_ca = b_base_meta.get("custom_attrs_compact")
    if not check_real_identity:
        return (cur_ca is None) != (b_ca is None)
    return cur_ca != b_ca


def _hidden_base_mutated(
    b_base_meta: dict[str, Any] | None,
    after_t: torch.Tensor,
    *,
    check_real_identity: bool,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    """Compare live hidden `_base` metadata, storage identity/SHA-256, & custom Python attrs against snapshot (kills R13 P1-01 & R14 P1-01!)."""
    ob = after_t._base
    if b_base_meta is None:
        return ob is not None
    if ob is None:
        return True
    return _hidden_base_tensor_mutated(
        b_base_meta,
        ob,
        check_real_identity=check_real_identity,
        _checked_st_hashes=_checked_st_hashes,
    )


def _snapshot_input_state(
    obj: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _active: set[int] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: dict[int, torch.Tensor] | None = None,
    _seen_base: dict[int, int] | None = None,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _snap_done: set[int] | None = None,
    _allow_cycles: bool = False,
) -> Any:
    """Capture exact tensor bits + full storage capacity/SHA-256 (memoized per storage/object to stay O(nodes) on deep DAGs! Kills R10 P1-04, R11 P1-02 & R12 P0-06/P1-03/P1-04/P1-07/P1-09!), layout, `_base` group, requires_grad, Parameter class, custom attrs, version, dict keys, deque/set/container structure, object/storage/subobject alias classes, AND live object/storage refs."""
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    active = _active if _active is not None else set()
    dc_memo = _dc_memo if _dc_memo is not None else {}
    t_clone_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
    seen_base = _seen_base if _seen_base is not None else {}
    st_hash_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    snap_done = _snap_done if _snap_done is not None else set()
    if _seen_obj is None:
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo_s: dict[int, Any] = {}
            ro_roots_s: list[Any] = []
            for _nd_s in _collect_all_reachable_ndarrays(obj):
                _nid_s = id(_nd_s)
                if type(_nd_s) is np_mod_pre.ndarray and (not _nd_s.dtype.hasobject) and _nid_s not in dc_memo:
                    dc_memo[_nid_s] = _clone_ndarray_preserve_layout(
                        _nd_s,
                        allow_broadcast_fallback=True,
                        _base_memo=nd_base_memo_s,
                        _ro_roots_out=ro_roots_s,
                    )
            for _rr_s in ro_roots_s:
                if _rr_s.flags.writeable:
                    _rr_s.setflags(write=False)
    oid = id(obj)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    alias_id = seen_obj[oid]

    if torch.is_tensor(obj):
        if oid in active:
            return {"_t": "tensor_cycle", "alias_id": alias_id, "real_obj_id": oid}
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        tc = t_clone_memo.get(oid)
        if tc is None:
            tc = _clone_tensor_preserve_storage_layout(obj, _cpu_storage_memo=t_clone_memo.setdefault("_cpu_st_memo", {}))
            t_clone_memo[oid] = tc
        dc_memo[oid] = tc
        raw_st = obj.untyped_storage()
        st_k = _storage_identity_key(obj) or ("fallback", oid, str(obj.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        st_pair = st_hash_memo.get(st_k)
        if st_pair is None:
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            st_hash_memo[st_k] = st_pair
        base_root = obj._base if obj._base is not None else obj
        bid = id(base_root)
        if bid not in seen_base:
            seen_base[bid] = len(seen_base)
        custom_attrs_snap: list[tuple[str, Any]] | None = None
        if _object_has_custom_instance_attrs_or_slots(obj):
            active.add(oid)
            try:
                custom_attrs_snap = [
                    (
                        str(ak),
                        _snapshot_input_state(av, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles),
                    )
                    for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                ]
            finally:
                active.discard(oid)
        snap_done.add(oid)
        return {
            "_t": "tensor",
            "alias_id": alias_id,
            "real_obj_id": oid,
            "_obj_ref": obj,
            "storage_alias_id": seen_st[st_k],
            "real_storage_key": st_k,
            # Hold storage & object references until snapshot disposal to prevent allocator/object-id ABA reuse!
            "_storage_ref": raw_st,
            "storage_nbytes": st_pair[0],
            "storage_sha256": st_pair[1],
            "dtype": obj.dtype,
            "shape": tuple(obj.shape),
            "stride": tuple(obj.stride()),
            "offset": int(obj.storage_offset()),
            "is_conj": bool(obj.is_conj()),
            "is_neg": bool(obj.is_neg()),
            "is_view": bool(obj._base is not None),
            "base_group_id": seen_base[bid],
            "base_meta": _snapshot_hidden_base_meta(obj, compact=False, _storage_hash_memo=st_hash_memo),
            "is_parameter": bool(type(obj) is nn.Parameter),
            "requires_grad": bool(obj.requires_grad),
            "has_grad": bool(obj.grad is not None),
            "grad_snap": (
                _snapshot_input_state(obj.grad, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles)
                if obj.grad is not None
                else None
            ),
            "version": _safe_tensor_version(obj),
            "custom_attrs": custom_attrs_snap,
            "data": tc,
        }
    if isinstance(obj, (tuple, list, collections.deque, set, frozenset, dict)):
        if oid in active:
            if _allow_cycles:
                return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        active.add(oid)
        try:
            def _sub_cattrs() -> list[tuple[str, Any]] | None:
                is_exact = (type(obj) in _EXACT_STD_DICT_CONTAINERS) if isinstance(obj, dict) else (type(obj) in _EXACT_STD_SEQ_CONTAINERS)
                if is_exact or not _object_has_custom_instance_attrs_or_slots(obj):
                    return None
                return [
                    (
                        str(ak),
                        _snapshot_input_state(av, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles),
                    )
                    for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                ]

            if isinstance(obj, tuple):
                out_s: dict[str, Any] = {
                    "_t": "tuple",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "fields": _static_namedtuple_fields(type(obj)),
                    "items": tuple(
                        _snapshot_input_state(v, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles)
                        for v in _static_seq_iter(obj)
                    ),
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            if isinstance(obj, list):
                out_s = {
                    "_t": "list",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "items": [
                        _snapshot_input_state(v, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles)
                        for v in _static_seq_iter(obj)
                    ],
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            if isinstance(obj, collections.deque):
                out_s = {
                    "_t": "deque",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "maxlen": _static_deque_maxlen(obj),
                    "items": [
                        _snapshot_input_state(v, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles)
                        for v in _static_seq_iter(obj)
                    ],
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            if isinstance(obj, (set, frozenset)):
                elems = list(_static_seq_iter(obj))
                out_s = {
                    "_t": "set" if isinstance(obj, set) else "frozenset",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "items": [
                        _snapshot_input_state(v, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles)
                        for v in elems
                    ],
                    "typed_keys": [_typed_key(v) for v in elems],
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            out_s = {
                "_t": "dict",
                "alias_id": alias_id,
                "real_obj_id": oid,
                "_obj_ref": obj,
                "cls": type(obj),
                "default_factory": obj.default_factory if isinstance(obj, collections.defaultdict) else None,
                "items": [
                    (
                        _snapshot_input_state(k, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles),
                        _snapshot_input_state(v, seen_obj, seen_st, active, dc_memo, t_clone_memo, seen_base, st_hash_memo, snap_done, _allow_cycles=_allow_cycles),
                    )
                    for k, v in _static_dict_items(obj)
                ],
            }
            ca = _sub_cattrs()
            if ca is not None:
                out_s["custom_attrs"] = ca
            snap_done.add(oid)
            return out_s
        finally:
            active.discard(oid)
    if not _is_exact_immutable_scalar(obj):
        if _allow_cycles and oid in active:
            return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        snap_done.add(oid)
    sub_refs_o: list[Any] = []
    sub_aliases_o = _collect_other_internal_aliases(obj, seen_obj, collect_refs=sub_refs_o)
    np_snap = sys.modules.get("numpy")
    val_snap = (
        (
            dc_memo[oid]
            if oid in dc_memo
            else _clone_ndarray_preserve_layout(obj, allow_broadcast_fallback=True)
        )
        if (np_snap is not None and type(obj) is np_snap.ndarray)
        else copy.deepcopy(obj, dc_memo)
    )
    sub_mut_snaps: list[dict[str, Any]] = []
    seen_sub_m: set[int] = {oid}
    for s_row, s_ref in zip(sub_aliases_o, sub_refs_o):
        sr_id = id(s_ref)
        if sr_id in seen_sub_m or torch.is_tensor(s_ref) or _is_strictly_immutable(s_ref) or s_ref is None or isinstance(s_ref, (type, types.ModuleType)):
            continue
        seen_sub_m.add(sr_id)
        if sr_id in dc_memo:
            sr_val_snap = dc_memo[sr_id]
        elif np_snap is not None and type(s_ref) is np_snap.ndarray:
            sr_val_snap = _clone_ndarray_preserve_layout(s_ref, allow_broadcast_fallback=True)
        else:
            try:
                sr_val_snap = copy.deepcopy(s_ref, dc_memo)
            except Exception:
                sr_val_snap = s_ref
        sub_mut_entry: dict[str, Any] = {
            "_t": "other",
            "alias_id": s_row[-2],
            "real_obj_id": sr_id,
            "_obj_ref": s_ref,
            "cls": type(s_ref),
            "val": sr_val_snap,
        }
        if np_snap is not None and type(s_ref) is np_snap.ndarray:
            sub_mut_entry["np_sig"] = _np_ndarray_compact_sig(s_ref, np_snap)
        sub_mut_snaps.append(sub_mut_entry)
    out_other_s: dict[str, Any] = {
        "_t": "other",
        "alias_id": alias_id,
        "real_obj_id": oid,
        "_obj_ref": obj,
        "cls": type(obj),
        "val": val_snap,
        "sub_aliases": sub_aliases_o,
        "_sub_refs": sub_refs_o,
        "sub_mut_snaps": sub_mut_snaps,
    }
    if np_snap is not None and type(obj) is np_snap.ndarray:
        out_other_s["np_sig"] = _np_ndarray_compact_sig(obj, np_snap)
    return out_other_s


def _tensors_bit_identical(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-level tensor equality preserving exact NaN payloads AND +0.0 vs -0.0 without OOMing on CUDA 0-stride views."""
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.numel() == 0:
        return True
    ac_in, bc_in = a, b
    if ac_in.numel() > 1 and ac_in.layout == torch.strided and bc_in.layout == torch.strided:
        ash, ast_t = ac_in.shape, ac_in.stride()
        bsh, bst_t = bc_in.shape, bc_in.stride()
        for ax in range(len(ash)):
            if ash[ax] > 1 and ast_t[ax] == 0 and bst_t[ax] == 0:
                ac_in = ac_in.narrow(ax, 0, 1)
                bc_in = bc_in.narrow(ax, 0, 1)
    _CHUNK_ELEMS = 1_048_576
    if ac_in.numel() > 2 * _CHUNK_ELEMS:
        for ax, d_sz in enumerate(ac_in.shape):
            if d_sz > 1:
                sub_stride_elems = max(1, ac_in.numel() // d_sz)
                step = max(1, _CHUNK_ELEMS // sub_stride_elems)
                if step < d_sz:
                    for off in range(0, d_sz, step):
                        ln = min(step, d_sz - off)
                        if not _tensors_bit_identical(ac_in.narrow(ax, off, ln), bc_in.narrow(ax, off, ln)):
                            return False
                    return True
    ac_cpu = ac_in.detach().cpu() if ac_in.device.type != "cpu" else ac_in.detach()
    bc_cpu = bc_in.detach().cpu() if bc_in.device.type != "cpu" else bc_in.detach()
    if ac_cpu.dtype == torch.bool:
        return bool(torch.equal(ac_cpu, bc_cpu))
    # Materialize contiguous logical elements (resolving any lazy conj/neg views) and compare raw bytes (supports 0-D & strided-singleton `(1,)` tensors!)
    ac = ac_cpu.resolve_conj().resolve_neg().contiguous()
    bc = bc_cpu.resolve_conj().resolve_neg().contiguous()
    try:
        af = ac.reshape(-1)
        bf = bc.reshape(-1)
        if af.numel() > 0 and af.stride(0) != 1:
            af = af.clone(memory_format=torch.contiguous_format)
        if bf.numel() > 0 and bf.stride(0) != 1:
            bf = bf.clone(memory_format=torch.contiguous_format)
        return bool(torch.equal(af.view(torch.uint8), bf.view(torch.uint8)))
    except Exception:
        if not bool(torch.equal(ac, bc)):
            return False
        if ac.is_floating_point():
            return bool(torch.equal(torch.signbit(ac), torch.signbit(bc)))
        return True


def _float_bit_eq(a: float, b: float) -> bool:
    """Bit-exact IEEE-754 float comparison distinguishing +0.0 vs -0.0 and preserving NaN payloads (kills R8 P2-07!)."""
    if math.isnan(a) and math.isnan(b):
        return struct.pack("!d", a) == struct.pack("!d", b)
    if a == 0.0 and b == 0.0:
        return math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def _safe_eq(a: Any, b: Any) -> bool:
    try:
        if type(a) is float and type(b) is float:
            return _float_bit_eq(a, b)
        if type(a) is complex and type(b) is complex:
            return _float_bit_eq(a.real, b.real) and _float_bit_eq(a.imag, b.imag)
        np_mod = sys.modules.get("numpy")
        if np_mod is not None:
            if isinstance(a, np_mod.ndarray) and isinstance(b, np_mod.ndarray):
                if a.shape != b.shape or a.dtype != b.dtype:
                    return False
                if (
                    tuple(int(s) for s in a.strides) != tuple(int(s) for s in b.strides)
                    or bool(a.flags.writeable) != bool(b.flags.writeable)
                    or bool(a.flags.aligned) != bool(b.flags.aligned)
                    or bool(a.flags.c_contiguous) != bool(b.flags.c_contiguous)
                    or bool(a.flags.f_contiguous) != bool(b.flags.f_contiguous)
                    or bool(a.base is not None) != bool(b.base is not None)
                ):
                    return False
                has_z_np = any(d > 1 and sa == 0 and sb == 0 for d, sa, sb in zip(a.shape, a.strides, b.strides))
                if a.base is not None:
                    a_synth = isinstance(a.base, np_mod.ndarray) and a.base.dtype == np_mod.uint8 and a.base.ndim == 1 and a.dtype != np_mod.uint8
                    b_synth = isinstance(b.base, np_mod.ndarray) and b.base.dtype == np_mod.uint8 and b.base.ndim == 1 and b.dtype != np_mod.uint8
                    if not (has_z_np and (a_synth or b_synth)):
                        if type(a.base) is not type(b.base):
                            return False
                        if isinstance(a.base, np_mod.ndarray) and not _safe_eq(a.base, b.base):
                            return False
                if a.size == 0:
                    return True
                if not a.dtype.hasobject:
                    return _ndarray_content_sha256(a, np_mod) == _ndarray_content_sha256(b, np_mod)
            if isinstance(a, np_mod.generic) and isinstance(b, np_mod.generic):
                if type(a) is not type(b) or a.dtype != b.dtype:
                    return False
                if not a.dtype.hasobject:
                    return bool(a.tobytes() == b.tobytes())
        # Reject NumPy broadcasting across different shapes (e.g. (2,) vs (1, 2))!
        if hasattr(a, "shape") or hasattr(b, "shape"):
            if getattr(a, "shape", None) != getattr(b, "shape", None):
                return False
        if hasattr(a, "dtype") or hasattr(b, "dtype"):
            if getattr(a, "dtype", None) != getattr(b, "dtype", None):
                return False
        res = a == b
        if isinstance(res, bool):
            return res
        if hasattr(res, "all"):
            return bool(res.all())
        return bool(res)
    except Exception:
        return False


def _other_attrs_equal(a: Any, b: Any, _seen: set[tuple[int, int]] | None = None) -> bool:
    """Recursively verify value + instance attribute & slot equality on custom non-container leaves (supports structural comparison for default `object.__eq__` classes while still enforcing custom `__eq__` + attrs! Kills R10 P0-01 & R11 P1-06!)."""
    if type(a) is not type(b):
        return False
    if _is_exact_immutable_scalar(a):
        return _safe_eq(a, b)
    if torch.is_tensor(a):
        if (
            a.dtype != b.dtype
            or tuple(a.shape) != tuple(b.shape)
            or tuple(a.stride()) != tuple(b.stride())
            or int(a.storage_offset()) != int(b.storage_offset())
            or bool(a.is_conj()) != bool(b.is_conj())
            or bool(a.is_neg()) != bool(b.is_neg())
            or bool(a.requires_grad) != bool(b.requires_grad)
            or not _tensors_bit_identical(a.detach(), b.detach())
        ):
            return False
    seen = _seen if _seen is not None else set()
    pair = (id(a), id(b))
    if pair in seen:
        return True
    seen.add(pair)
    if isinstance(a, (list, tuple, collections.deque)):
        if isinstance(a, collections.deque) and a.maxlen != b.maxlen:
            return False
        if len(a) != len(b):
            return False
        if not all(_other_attrs_equal(x, y, seen) for x, y in zip(a, b)):
            return False
    elif isinstance(a, (set, frozenset)):
        if len(a) != len(b):
            return False
        # Typed-key set comparison so {True} != {1} and {1} != {1.0}
        try:
            if {_typed_key(x) for x in a} != {_typed_key(y) for y in b}:
                return False
        except Exception:
            if not _safe_eq(a, b):
                return False
    elif isinstance(a, dict):
        if len(a) != len(b):
            return False
        for (ka, va), (kb, vb) in zip(a.items(), b.items()):
            if not (_other_attrs_equal(ka, kb, seen) and _other_attrs_equal(va, vb, seen)):
                return False
    elif isinstance(a, (bytearray, bytes, memoryview)):
        if bytes(a) != bytes(b):
            return False
    elif not torch.is_tensor(a):
        np_mod_o = sys.modules.get("numpy")
        if np_mod_o is not None and isinstance(a, np_mod_o.ndarray):
            if (
                a.dtype != b.dtype
                or tuple(a.shape) != tuple(b.shape)
                or tuple(int(s) for s in a.strides) != tuple(int(s) for s in b.strides)
                or bool(a.flags.writeable) != bool(b.flags.writeable)
                or bool(a.flags.aligned) != bool(b.flags.aligned)
            ):
                return False
            if not _safe_eq(a, b):
                return False
        elif type(a).__eq__ is object.__eq__:
            if not _has_inspectable_python_state(a):
                return False
        else:
            if not _safe_eq(a, b):
                return False
    ia = sorted(_iter_instance_attr_items(a, skip_nn_internal=False), key=lambda kv: str(kv[0]))
    ib = sorted(_iter_instance_attr_items(b, skip_nn_internal=False), key=lambda kv: str(kv[0]))
    if len(ia) != len(ib):
        return False
    for (ka, va), (kb, vb) in zip(ia, ib):
        if ka != kb or not _other_attrs_equal(va, vb, seen):
            return False
    return True


def _tensor_custom_attrs_mutated_strong(
    b_attrs: list[tuple[str, Any]] | None,
    after_t: Any,
    *,
    check_real_identity: bool,
    seen_obj: dict[int, int] | None = None,
    seen_st: dict[tuple[Any, ...], int] | None = None,
    seen_b_aid: dict[int, int] | None = None,
    seen_b_st_aid: dict[int, int] | None = None,
    seen_base: dict[int, int] | None = None,
    seen_b_base: dict[int, int] | None = None,
    checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    subtree_result_memo: dict[tuple[int, int], bool] | None = None,
) -> bool:
    """Compare live custom Python attrs/slots on `after_t` relative to `b_attrs` captured at snapshot time (kills R11 P1-04!)."""
    has_cur = _object_has_custom_instance_attrs_or_slots(after_t)
    if b_attrs is None:
        return has_cur
    if not has_cur:
        return True
    cur_items = sorted(_iter_instance_attr_items(after_t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
    if len(cur_items) != len(b_attrs):
        return True
    for (bk, b_av_snap), (ck, cur_av) in zip(b_attrs, cur_items):
        if str(ck) != bk:
            return True
        if _input_mutated(
            b_av_snap,
            cur_av,
            seen_obj,
            seen_st,
            check_real_identity=check_real_identity,
            _is_root=False,
            _seen_b_aid=seen_b_aid,
            _seen_b_st_aid=seen_b_st_aid,
            _seen_base=seen_base,
            _seen_b_base=seen_b_base,
            _checked_st_hashes=checked_st_hashes,
            _subtree_result_memo=subtree_result_memo,
        ):
            return True
    return False


def _tensor_snapshot_mutated(
    b_snap_t: dict[str, Any],
    after_t: Any,
    *,
    check_real_identity: bool = True,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    """Compare a single live tensor against its own snapshot WITHOUT graph-global alias_id ordering (verifies full storage capacity/SHA-256 + custom Python attrs! Kills R8 P0-01, R10 P0-05, R11 P1-04 & R12 P1-03/P1-04!)."""
    if not torch.is_tensor(after_t):
        return True
    oid = id(after_t)
    if check_real_identity and oid != b_snap_t["real_obj_id"]:
        return True
    st_k = _storage_identity_key(after_t) or ("fallback", oid, str(after_t.device))
    if check_real_identity and st_k != b_snap_t["real_storage_key"]:
        return True
    if (
        after_t.dtype != b_snap_t["dtype"]
        or tuple(after_t.shape) != b_snap_t["shape"]
        or tuple(after_t.stride()) != b_snap_t["stride"]
        or int(after_t.storage_offset()) != b_snap_t["offset"]
        or bool(after_t.is_conj()) != b_snap_t["is_conj"]
        or bool(after_t.is_neg()) != b_snap_t["is_neg"]
        or bool(after_t._base is not None) != b_snap_t.get("is_view", False)
        or bool(type(after_t) is nn.Parameter) != b_snap_t.get("is_parameter", False)
        or bool(after_t.requires_grad) != b_snap_t.get("requires_grad", False)
        or bool(after_t.grad is not None) != b_snap_t.get("has_grad", False)
        or (check_real_identity and _safe_tensor_version(after_t) != b_snap_t["version"])
    ):
        return True
    if after_t.grad is not None:
        if b_snap_t.get("grad_snap") is not None:
            if _input_mutated(
                b_snap_t["grad_snap"],
                after_t.grad,
                check_real_identity=check_real_identity,
                _is_root=False,
                _checked_st_hashes=_checked_st_hashes,
            ):
                return True
        elif b_snap_t.get("grad_sha256") is not None:
            if _tensor_content_sha256(after_t.grad) != b_snap_t["grad_sha256"]:
                return True
    if "storage_nbytes" in b_snap_t or "storage_sha256" in b_snap_t:
        st_cache = _checked_st_hashes if _checked_st_hashes is not None else {}
        st_pair = st_cache.get(st_k)
        if st_pair is None:
            raw_st = after_t.untyped_storage()
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            st_cache[st_k] = st_pair
        if "storage_nbytes" in b_snap_t and st_pair[0] != b_snap_t["storage_nbytes"]:
            return True
        if "storage_sha256" in b_snap_t and st_pair[1] != b_snap_t["storage_sha256"]:
            return True
    if _hidden_base_mutated(
        b_snap_t.get("base_meta"),
        after_t,
        check_real_identity=check_real_identity,
        _checked_st_hashes=_checked_st_hashes,
    ):
        return True
    if _tensor_custom_attrs_mutated_strong(
        b_snap_t.get("custom_attrs"),
        after_t,
        check_real_identity=check_real_identity,
        checked_st_hashes=_checked_st_hashes,
    ):
        return True
    return not _tensors_bit_identical(b_snap_t["data"], after_t.detach())


def _hash_u8_chunks(u8: torch.Tensor) -> str:
    h = hashlib.sha256()
    chunk = 4 * 1024 * 1024
    n_b = int(u8.numel())
    on_cpu = u8.device.type == "cpu"
    for off in range(0, n_b, chunk):
        # Copy each <=4 MiB chunk before `.numpy()` so CPU UntypedStorage.resizable() is NEVER cleared by NumPy buffer sharing!
        sl = u8[off : off + chunk].clone() if on_cpu else u8[off : off + chunk].cpu()
        try:
            chunk_b = sl.numpy().tobytes()
        except Exception:
            chunk_b = bytes(sl.tolist())
        h.update(chunk_b)
    return h.hexdigest()


def _tensor_content_sha256(t: torch.Tensor) -> str:
    """Compute a 32-byte SHA-256 digest of logical raw tensor bits (distinguishes +0.0/-0.0, NaN payloads, non-unit-stride singletons, & large 0-stride views; kills R14 P1-08 & R20 P1-01!)."""
    if t.numel() == 0:
        return hashlib.sha256().hexdigest()
    h = hashlib.sha256()
    t_sub = t
    if t_sub.numel() > 1 and t_sub.layout == torch.strided:
        sh_t, st_t = t_sub.shape, t_sub.stride()
        if any(s == 0 for d, s in zip(sh_t, st_t) if d > 1):
            h.update(f"zstride:{tuple(sh_t)}:{tuple(st_t)}:".encode("ascii"))
            for ax, (d, s) in enumerate(zip(sh_t, st_t)):
                if d > 1 and s == 0:
                    t_sub = t_sub.narrow(ax, 0, 1)

    _CHUNK_ELEMS = 1_048_576

    def _feed(cur_t: torch.Tensor) -> None:
        if cur_t.numel() > 2 * _CHUNK_ELEMS:
            for ax, d_sz in enumerate(cur_t.shape):
                if d_sz > 1:
                    sub_stride_elems = max(1, cur_t.numel() // d_sz)
                    step = max(1, _CHUNK_ELEMS // sub_stride_elems)
                    if step < d_sz:
                        for off in range(0, d_sz, step):
                            ln = min(step, d_sz - off)
                            _feed(cur_t.narrow(ax, off, ln))
                        return
        tc = cur_t.detach().resolve_conj().resolve_neg().contiguous()
        if tc.dtype == torch.bool:
            u8 = tc.to(torch.uint8).reshape(-1)
        else:
            tc_flat = tc.reshape(-1)
            if tc_flat.stride(0) != 1:
                tc_flat = tc_flat.clone(memory_format=torch.contiguous_format)
            u8 = tc_flat.view(torch.uint8)
        if u8.device.type == "cpu":
            # Clone 1D uint8 chunk before `.numpy()` so CPU UntypedStorage.resizable() is NEVER cleared by NumPy buffer sharing!
            u8_cpu = u8.clone(memory_format=torch.contiguous_format)
        else:
            u8_cpu = u8.cpu()
        n = int(u8_cpu.numel())
        if n > 0:
            if u8_cpu.stride(0) != 1:
                u8_cpu = u8_cpu.clone(memory_format=torch.contiguous_format)
            try:
                h.update(memoryview(u8_cpu.numpy()))
            except Exception:
                h.update(bytes(u8_cpu.tolist()))

    _feed(t_sub)
    return h.hexdigest()


def _storage_raw_sha256(raw_st: Any) -> str:
    """Compute a 32-byte SHA-256 digest of raw UntypedStorage bytes without mutating storage resizability (kills R9 P0-02 & R12 P1-03/P1-04!)."""
    n_b = int(raw_st.nbytes())
    if n_b <= 0:
        return hashlib.sha256().hexdigest()
    u8 = torch.empty(0, dtype=torch.uint8, device=raw_st.device).set_(raw_st, 0, (n_b,), (1,)).detach()
    return _hash_u8_chunks(u8)


def _snapshot_single_tensor_post(
    t: torch.Tensor,
    *,
    compact: bool,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: dict[int, torch.Tensor] | None = None,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _seen_base: dict[int, int] | None = None,
    _snap_done: set[int] | None = None,
    _attr_budget_max: int | None = None,
    _attr_budget_acc: list[int] | None = None,
    _attr_seen_cost: set[int] | None = None,
) -> dict[str, Any]:
    oid = id(t)
    raw_st = t.untyped_storage()
    dev_s = str(t.device)
    st_k = _storage_key_from_raw(raw_st, dev_s)
    st_hash_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    st_pair = st_hash_memo.get(st_k)
    if st_pair is None:
        st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
        st_hash_memo[st_k] = st_pair
    rec: dict[str, Any] = {
        "_t": "tensor",
        "compact": compact,
        "real_obj_id": oid,
        "real_storage_key": st_k,
        "storage_nbytes": st_pair[0],
        "storage_sha256": st_pair[1],
        "device": dev_s,
        "dtype": t.dtype,
        "shape": tuple(t.shape),
        "stride": tuple(t.stride()),
        "offset": int(t.storage_offset()),
        "is_conj": bool(t.is_conj()),
        "is_neg": bool(t.is_neg()),
        "is_view": bool(t._base is not None),
        "base_meta": _snapshot_hidden_base_meta(
            t,
            compact=compact,
            _storage_hash_memo=st_hash_memo,
            _attr_budget_max=_attr_budget_max,
            _attr_budget_acc=_attr_budget_acc,
            _attr_seen_cost=_attr_seen_cost,
        ),
        "is_parameter": bool(type(t) is nn.Parameter),
        "requires_grad": bool(t.requires_grad),
        "has_grad": bool(t.grad is not None),
        "grad_sha256": _tensor_content_sha256(t.grad) if t.grad is not None else None,
        "grad_compact_sig": _grad_compact_sig(t.grad),
        "version": _safe_tensor_version(t),
    }
    if compact:
        rec["sha256"] = _tensor_content_sha256(t)
        _ca_tr = [False]
        rec["custom_attrs_compact"] = _snapshot_tensor_custom_attrs_compact(
            t,
            max_bytes=_attr_budget_max,
            _budget_acc=_attr_budget_acc,
            _seen_cost=_attr_seen_cost,
            _truncated_out=_ca_tr,
        )
        if _ca_tr[0]:
            rec["_custom_attrs_truncated"] = True
        rec["weak_ref"] = weakref.ref(t)
        try:
            rec["storage_weak_ref"] = weakref.ref(raw_st)
            rec["storage_weakref_supported"] = True
        except TypeError:
            rec["storage_weak_ref"] = None
            rec["storage_weakref_supported"] = False
    else:
        rec["_obj_ref"] = t
        rec["_storage_ref"] = raw_st
        t_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
        dc_m = _dc_memo if _dc_memo is not None else {}
        tc = t_memo.get(oid)
        if tc is None:
            tc = _clone_tensor_preserve_storage_layout(t, _cpu_storage_memo=t_memo.setdefault("_cpu_st_memo", {}))
            t_memo[oid] = tc
        dc_m[oid] = tc
        rec["data"] = tc
        seen_o_p = _seen_obj if _seen_obj is not None else {}
        seen_st_p = _seen_st if _seen_st is not None else {}
        seen_b_p = _seen_base if _seen_base is not None else {}
        snap_d_p = _snap_done if _snap_done is not None else set()
        if t.grad is not None:
            rec["grad_snap"] = _snapshot_input_state(
                t.grad,
                _seen_obj=seen_o_p,
                _seen_st=seen_st_p,
                _active={oid},
                _dc_memo=dc_m,
                _tensor_clone_memo=t_memo,
                _seen_base=seen_b_p,
                _storage_hash_memo=st_hash_memo,
                _snap_done=snap_d_p,
            )
        else:
            rec["grad_snap"] = None
        if _object_has_custom_instance_attrs_or_slots(t):
            rec["custom_attrs"] = [
                (
                    str(ak),
                    _snapshot_input_state(
                        av,
                        _seen_obj=seen_o_p,
                        _seen_st=seen_st_p,
                        _active={oid},
                        _dc_memo=dc_m,
                        _tensor_clone_memo=t_memo,
                        _seen_base=seen_b_p,
                        _storage_hash_memo=st_hash_memo,
                        _snap_done=snap_d_p,
                    ),
                )
                for ak, av in sorted(_iter_instance_attr_items(t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            ]
        else:
            rec["custom_attrs"] = None
    return rec


def _compact_cattrs_changed(t_obj: torch.Tensor, snap_d: dict[str, Any]) -> bool:
    if snap_d.get("_custom_attrs_truncated"):
        return False
    _tr_c = [False]
    cur_ca = _snapshot_tensor_custom_attrs_compact(
        t_obj,
        max_bytes=max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024),
        _truncated_out=_tr_c,
    )
    return bool(_tr_c[0] or cur_ca != snap_d.get("custom_attrs_compact"))


def _compact_tensor_snapshot_status(c_snap: dict[str, Any]) -> str:
    """Tri-state compact tensor/storage audit (`'mutated'` / `'clean'` / `'unverified'`) tracking Tensor, relative post-call custom Python attrs, AND pinned/weakref UntypedStorage lifetime (kills R9 P0-02, R10 P0-05/P1-02, R11 P1-04 & R15 P1-11!)."""
    wref = c_snap.get("weak_ref")
    pinned_t = c_snap.get("_pinned_tensor")
    cur_t = pinned_t if pinned_t is not None else (wref() if callable(wref) else None)
    st_wref = c_snap.get("storage_weak_ref")
    st_supported = bool(c_snap.get("storage_weakref_supported", False))
    pinned_st = c_snap.get("_pinned_storage")
    cur_st = pinned_st if pinned_st is not None else (st_wref() if (st_supported and callable(st_wref)) else None)

    if cur_t is not None:
        oid = id(cur_t)
        if oid != c_snap["real_obj_id"]:
            return "mutated"
        st_k = _storage_identity_key(cur_t) or ("fallback", oid, str(cur_t.device))
        if st_k != c_snap["real_storage_key"]:
            return "mutated"
        if (
            cur_t.dtype != c_snap["dtype"]
            or tuple(cur_t.shape) != c_snap["shape"]
            or tuple(cur_t.stride()) != c_snap["stride"]
            or int(cur_t.storage_offset()) != c_snap["offset"]
            or bool(cur_t.is_conj()) != c_snap["is_conj"]
            or bool(cur_t.is_neg()) != c_snap["is_neg"]
            or bool(cur_t._base is not None) != c_snap.get("is_view", False)
            or _hidden_base_mutated(c_snap.get("base_meta"), cur_t, check_real_identity=True)
            or bool(type(cur_t) is nn.Parameter) != c_snap.get("is_parameter", False)
            or bool(cur_t.requires_grad) != c_snap.get("requires_grad", False)
            or bool(cur_t.grad is not None) != c_snap.get("has_grad", False)
            or (cur_t.grad is not None and _grad_compact_sig(cur_t.grad) != c_snap.get("grad_compact_sig"))
            or _compact_cattrs_changed(cur_t, c_snap)
            or _safe_tensor_version(cur_t) != c_snap["version"]
        ):
            return "mutated"
        if _tensor_content_sha256(cur_t) != c_snap["sha256"]:
            return "mutated"
        cur_st_chk = cur_st if cur_st is not None else cur_t.untyped_storage()
        if (
            int(cur_st_chk.nbytes()) != c_snap["storage_nbytes"]
            or _storage_key_from_raw(cur_st_chk, c_snap["device"]) != c_snap["real_storage_key"]
            or _storage_raw_sha256(cur_st_chk) != c_snap["storage_sha256"]
        ):
            return "mutated"
        bm_chk = c_snap.get("base_meta")
        if c_snap.get("_custom_attrs_truncated") or (isinstance(bm_chk, dict) and bm_chk.get("_custom_attrs_truncated")):
            return "unverified"
        return "clean"

    bm_s = c_snap.get("base_meta")
    bm_pin = (bm_s or {}).get("_pinned_base")
    if bm_pin is not None and isinstance(bm_s, dict):
        if _hidden_base_tensor_mutated(bm_s, bm_pin, check_real_identity=True):
            return "mutated"

    # Original Tensor wrapper was GC'd: MUST verify underlying C++ StorageImpl lifetime (pinned if externally retained after call)!
    if pinned_st is None and not st_supported:
        return "unverified"
    if cur_st is not None:
        # Either still held by model OR pinned by compact audit because model retained it right after call!
        if (
            int(cur_st.nbytes()) != c_snap["storage_nbytes"]
            or _storage_key_from_raw(cur_st, c_snap["device"]) != c_snap["real_storage_key"]
            or _storage_raw_sha256(cur_st) != c_snap["storage_sha256"]
        ):
            return "mutated"
        return "clean"
    # BOTH the original Tensor AND its underlying StorageImpl were deallocated immediately after call -> unreachable!
    return "clean"


def _snapshot_container_structure_compact(
    obj: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _active: set[int] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _snap_done: set[int] | None = None,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _np_base_memo: dict[int, Any] | None = None,
    _ro_roots_out: list[Any] | None = None,
    _attr_budget_max: int | None = None,
    _attr_budget_acc: list[int] | None = None,
    _attr_seen_cost: set[int] | None = None,
    _truncated_out: list[bool] | None = None,
) -> Any:
    """Capture lightweight O(nodes) container structure & identity metadata WITHOUT cloning tensor buffers or allocating dicts per immutable scalar (kills R18 P1-01/P1-02/P1-03/P1-04!)."""
    if _is_exact_immutable_scalar(obj):
        return ("_imm", obj)
    is_top = _seen_obj is None
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    active = _active if _active is not None else set()
    dc_memo = _dc_memo if _dc_memo is not None else {}
    snap_done = _snap_done if _snap_done is not None else set()
    st_hash_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    np_base_memo = _np_base_memo if _np_base_memo is not None else {}
    ro_roots = _ro_roots_out if _ro_roots_out is not None else []
    attr_b_max = _attr_budget_max if _attr_budget_max is not None else (max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024) if is_top else None)
    attr_b_acc = _attr_budget_acc if _attr_budget_acc is not None else [0]
    attr_s_cost = _attr_seen_cost if _attr_seen_cost is not None else set()
    attr_trunc = _truncated_out if _truncated_out is not None else [False]
    oid = id(obj)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    alias_id = seen_obj[oid]

    if torch.is_tensor(obj):
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        st_k = _storage_identity_key(obj) or ("fallback", oid, str(obj.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        st_pair = st_hash_memo.get(st_k)
        if st_pair is None:
            raw_st = obj.untyped_storage()
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            st_hash_memo[st_k] = st_pair
        _ca_rc_tr = [False]
        _ca_rc_val = _snapshot_tensor_custom_attrs_compact(
            obj,
            max_bytes=attr_b_max,
            _budget_acc=attr_b_acc,
            _seen_cost=attr_s_cost,
            _truncated_out=_ca_rc_tr,
        )
        if _ca_rc_tr[0]:
            attr_trunc[0] = True
        bm_rc = _snapshot_hidden_base_meta(
            obj,
            compact=True,
            _storage_hash_memo=st_hash_memo,
            _attr_budget_max=attr_b_max,
            _attr_budget_acc=attr_b_acc,
            _attr_seen_cost=attr_s_cost,
        )
        if isinstance(bm_rc, dict) and bm_rc.get("_custom_attrs_truncated"):
            attr_trunc[0] = True
        snap_done.add(oid)
        t_ref_out = {
            "_t": "tensor_ref",
            "alias_id": alias_id,
            "real_obj_id": oid,
            "storage_alias_id": seen_st[st_k],
            "real_storage_key": st_k,
            "storage_nbytes": st_pair[0],
            "storage_sha256": st_pair[1],
            "dtype": obj.dtype,
            "shape": tuple(obj.shape),
            "stride": tuple(obj.stride()),
            "offset": int(obj.storage_offset()),
            "is_conj": bool(obj.is_conj()),
            "is_neg": bool(obj.is_neg()),
            "is_view": bool(obj._base is not None),
            "base_meta": bm_rc,
            "is_parameter": bool(type(obj) is nn.Parameter),
            "requires_grad": bool(obj.requires_grad),
            "has_grad": bool(obj.grad is not None),
            "grad_compact_sig": _grad_compact_sig(obj.grad),
            "custom_attrs_compact": _ca_rc_val,
            "version": _safe_tensor_version(obj),
        }
        if _ca_rc_tr[0]:
            t_ref_out["_custom_attrs_truncated"] = True
        return t_ref_out
    if isinstance(obj, (tuple, list, collections.deque, set, frozenset, dict)):
        if oid in active:
            return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        active.add(oid)
        try:
            def _rec_c(v_sub: Any) -> Any:
                return _snapshot_container_structure_compact(
                    v_sub, seen_obj, seen_st, active, dc_memo, snap_done, st_hash_memo, np_base_memo, ro_roots,
                    attr_b_max, attr_b_acc, attr_s_cost, attr_trunc,
                )

            def _sub_cattrs_c() -> list[tuple[str, Any]] | None:
                is_exact = (type(obj) in _EXACT_STD_DICT_CONTAINERS) if isinstance(obj, dict) else (type(obj) in _EXACT_STD_SEQ_CONTAINERS)
                if is_exact or not _object_has_custom_instance_attrs_or_slots(obj):
                    return None
                return [
                    (str(ak), _rec_c(av))
                    for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                ]

            if isinstance(obj, tuple):
                out_c: dict[str, Any] = {
                    "_t": "tuple",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "fields": _static_namedtuple_fields(type(obj)),
                    "items": tuple(_rec_c(v) for v in _static_seq_iter(obj)),
                }
            elif isinstance(obj, list):
                out_c = {"_t": "list", "alias_id": alias_id, "real_obj_id": oid, "cls": type(obj), "items": [_rec_c(v) for v in _static_seq_iter(obj)]}
            elif isinstance(obj, collections.deque):
                out_c = {"_t": "deque", "alias_id": alias_id, "real_obj_id": oid, "cls": type(obj), "maxlen": _static_deque_maxlen(obj), "items": [_rec_c(v) for v in _static_seq_iter(obj)]}
            elif isinstance(obj, (set, frozenset)):
                out_c = {"_t": "set" if isinstance(obj, set) else "frozenset", "alias_id": alias_id, "real_obj_id": oid, "cls": type(obj), "items": [_rec_c(v) for v in _static_seq_iter(obj)]}
            else:
                out_c = {
                    "_t": "dict",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "default_factory": obj.default_factory if isinstance(obj, collections.defaultdict) else None,
                    "items": [(_rec_c(k), _rec_c(v)) for k, v in _static_dict_items(obj)],
                }
            ca = _sub_cattrs_c()
            if ca is not None:
                out_c["custom_attrs"] = ca
            snap_done.add(oid)
            return out_c
        finally:
            active.discard(oid)
            if is_top and _ro_roots_out is None:
                for _rr in ro_roots:
                    if _rr.flags.writeable:
                        _rr.setflags(write=False)
    if oid in active:
        return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
    if oid in snap_done:
        return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
    if _has_inspectable_python_state(obj) and (_contains_tensor(obj) or bool(_collect_all_reachable_ndarrays(obj))):
        active.add(oid)
        try:
            c_items = [
                (str(ak), _snapshot_container_structure_compact(
                    av, seen_obj, seen_st, active, dc_memo, snap_done, st_hash_memo, np_base_memo, ro_roots,
                    attr_b_max, attr_b_acc, attr_s_cost, attr_trunc,
                ))
                for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            ]
        finally:
            active.discard(oid)
        snap_done.add(oid)
        return {"_t": "custom_obj_compact", "alias_id": alias_id, "real_obj_id": oid, "cls": type(obj), "attrs": c_items}
    snap_done.add(oid)
    np_snap_c = sys.modules.get("numpy")
    is_plain_np = bool(np_snap_c is not None and type(obj) is np_snap_c.ndarray)
    val_snap_c = (
        _clone_ndarray_preserve_layout(obj, allow_broadcast_fallback=True, _base_memo=np_base_memo, _ro_roots_out=ro_roots)
        if (is_plain_np and not obj.dtype.hasobject)
        else copy.deepcopy(obj, dc_memo)
    )
    if is_top and _ro_roots_out is None:
        for _rr in ro_roots:
            if _rr.flags.writeable:
                _rr.setflags(write=False)
    out_other: dict[str, Any] = {
        "_t": "other",
        "alias_id": alias_id,
        "real_obj_id": oid,
        "cls": type(obj),
        "val": val_snap_c,
        "sub_aliases": _collect_other_internal_aliases(obj, seen_obj),
    }
    if is_plain_np:
        out_other["np_sig"] = _np_ndarray_compact_sig(obj, np_snap_c)
    return out_other


def _compact_container_structure_mutated(
    snap: Any,
    cur: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _seen_b_aid: dict[int, int] | None = None,
    _seen_b_st_aid: dict[int, int] | None = None,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    if isinstance(snap, tuple) and snap and snap[0] == "_imm":
        sv = snap[1]
        return (type(cur) is not type(sv)) or (not _other_attrs_equal(sv, cur))
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    seen_b_aid = _seen_b_aid if _seen_b_aid is not None else {}
    seen_b_st_aid = _seen_b_st_aid if _seen_b_st_aid is not None else {}
    checked_st_hashes = _checked_st_hashes if _checked_st_hashes is not None else {}
    oid = id(cur)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    b_aid = snap["alias_id"]
    if b_aid not in seen_b_aid:
        seen_b_aid[b_aid] = len(seen_b_aid)
    if seen_obj[oid] != seen_b_aid[b_aid] or oid != snap["real_obj_id"]:
        return True
    kind = snap["_t"]
    if kind in ("cycle", "alias_ref"):
        return False

    def _check_sub_cattrs_c() -> bool:
        b_ca = snap.get("custom_attrs")
        is_exact = (type(cur) in _EXACT_STD_DICT_CONTAINERS) if isinstance(cur, dict) else (type(cur) in _EXACT_STD_SEQ_CONTAINERS)
        has_cur_ca = (not is_exact) and _object_has_custom_instance_attrs_or_slots(cur)
        if b_ca is None:
            return has_cur_ca
        if not has_cur_ca:
            return True
        cur_items_ca = sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        if len(cur_items_ca) != len(b_ca):
            return True
        for (bk, b_av), (ck, c_av) in zip(b_ca, cur_items_ca):
            if str(ck) != bk:
                return True
            if _compact_container_structure_mutated(b_av, c_av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes):
                return True
        return False

    if kind == "tensor_ref":
        if not torch.is_tensor(cur):
            return True
        st_k = _storage_identity_key(cur) or ("fallback", oid, str(cur.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        b_st_aid = snap["storage_alias_id"]
        if b_st_aid not in seen_b_st_aid:
            seen_b_st_aid[b_st_aid] = len(seen_b_st_aid)
        if seen_st[st_k] != seen_b_st_aid[b_st_aid] or st_k != snap["real_storage_key"]:
            return True
        if "storage_nbytes" in snap or "storage_sha256" in snap:
            st_pair = checked_st_hashes.get(st_k)
            if st_pair is None:
                raw_st = cur.untyped_storage()
                st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
                checked_st_hashes[st_k] = st_pair
            if "storage_nbytes" in snap and st_pair[0] != snap["storage_nbytes"]:
                return True
            if "storage_sha256" in snap and st_pair[1] != snap["storage_sha256"]:
                return True
        return (
            cur.dtype != snap["dtype"]
            or tuple(cur.shape) != snap["shape"]
            or tuple(cur.stride()) != snap["stride"]
            or int(cur.storage_offset()) != snap["offset"]
            or bool(cur.is_conj()) != snap["is_conj"]
            or bool(cur.is_neg()) != snap["is_neg"]
            or bool(cur._base is not None) != snap.get("is_view", False)
            or _hidden_base_mutated(snap.get("base_meta"), cur, check_real_identity=True)
            or bool(type(cur) is nn.Parameter) != snap["is_parameter"]
            or bool(cur.requires_grad) != snap["requires_grad"]
            or bool(cur.grad is not None) != snap.get("has_grad", False)
            or (cur.grad is not None and _grad_compact_sig(cur.grad) != snap.get("grad_compact_sig"))
            or _compact_cattrs_changed(cur, snap)
            or _safe_tensor_version(cur) != snap["version"]
        )
    if kind == "tuple":
        if type(cur) is not snap["cls"] or _static_namedtuple_fields(type(cur)) != snap["fields"] or _static_len(cur) != len(snap["items"]):
            return True
        if any(
            _compact_container_structure_mutated(bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes)
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "list":
        if type(cur) is not snap["cls"] or _static_len(cur) != len(snap["items"]):
            return True
        if any(
            _compact_container_structure_mutated(bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes)
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "deque":
        if type(cur) is not snap["cls"] or _static_deque_maxlen(cur) != snap.get("maxlen") or _static_len(cur) != len(snap["items"]):
            return True
        if any(
            _compact_container_structure_mutated(bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes)
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind in ("set", "frozenset"):
        if type(cur) is not snap["cls"] or _static_len(cur) != len(snap["items"]):
            return True
        if any(
            _compact_container_structure_mutated(bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes)
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "dict":
        if type(cur) is not snap["cls"] or _static_len(cur) != len(snap["items"]):
            return True
        if isinstance(cur, collections.defaultdict) and cur.default_factory != snap.get("default_factory"):
            return True
        cur_items = list(_static_dict_items(cur))
        if any(
            _compact_container_structure_mutated(bks, ak, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes)
            or _compact_container_structure_mutated(bvs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes)
            for (bks, bvs), (ak, av) in zip(snap["items"], cur_items)
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "custom_obj_compact":
        if type(cur) is not snap["cls"]:
            return True
        cur_attrs = sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        b_attrs = snap.get("attrs", [])
        if len(cur_attrs) != len(b_attrs):
            return True
        for (bk, b_av), (ck, c_av) in zip(b_attrs, cur_attrs):
            if str(ck) != bk:
                return True
            if _compact_container_structure_mutated(b_av, c_av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes):
                return True
        return False
    if type(cur) is not snap["cls"]:
        return True
    if "np_sig" in snap:
        np_chk_c = sys.modules.get("numpy")
        if np_chk_c is None or _np_ndarray_compact_sig(cur, np_chk_c) != snap["np_sig"]:
            return True
    elif not _other_attrs_equal(snap["val"], cur):
        return True
    return not _other_internal_aliases_match(snap.get("sub_aliases", []), cur, seen_b_aid, seen_obj, check_real_identity=True)


def _estimate_non_tensor_bytes(
    obj: Any,
    _seen: set[int] | None = None,
    _edge_stats: dict[str, int] | None = None,
) -> int:
    """Estimate unique non-tensor payload/container byte footprint plus unique container edge slots (kills R10 P1-06 & R14 P1-10!)."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if torch.is_tensor(obj) or obj is None or isinstance(obj, (type, types.ModuleType)):
        return 0
    if isinstance(obj, (bytearray, bytes)):
        return len(obj)
    if isinstance(obj, memoryview):
        try:
            return int(obj.nbytes)
        except Exception:
            return 0
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.ndarray):
        root_np = obj
        seen_nb_e: set[int] = {oid}
        while getattr(root_np, "base", None) is not None:
            nxt_e = root_np.base
            if id(nxt_e) in seen_nb_e:
                break
            seen_nb_e.add(id(nxt_e))
            root_np = nxt_e
        total_np = 0
        try:
            total_np += int(sys.getsizeof(obj))
        except Exception:
            pass
        if isinstance(root_np, np_mod.ndarray):
            rid_np = id(root_np)
            if (rid_np == oid) or (rid_np not in seen):
                seen.add(rid_np)
                try:
                    total_np += int(root_np.nbytes)
                except Exception:
                    pass
        return total_np
    if hasattr(obj, "buffer_info") and hasattr(obj, "itemsize"):
        try:
            return len(obj) * int(obj.itemsize)
        except Exception:
            pass
    if _is_exact_immutable_scalar(obj):
        try:
            return int(sys.getsizeof(obj))
        except Exception:
            return 0
    total = 0
    try:
        total += int(sys.getsizeof(obj))
    except Exception:
        pass
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        items = list(_static_seq_iter(obj))
        if _edge_stats is not None:
            _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(items)
        for it in items:
            total += _estimate_non_tensor_bytes(it, seen, _edge_stats)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            cattrs = list(_iter_instance_attr_items(obj, skip_nn_internal=False))
            if _edge_stats is not None:
                _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(cattrs)
            for _, av in cattrs:
                total += _estimate_non_tensor_bytes(av, seen, _edge_stats)
        return total
    if isinstance(obj, dict):
        ditems = list(_static_dict_items(obj))
        if _edge_stats is not None:
            _edge_stats["edges"] = _edge_stats.get("edges", 0) + 2 * len(ditems)
        for k, v in ditems:
            total += _estimate_non_tensor_bytes(k, seen, _edge_stats)
            total += _estimate_non_tensor_bytes(v, seen, _edge_stats)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            cattrs = list(_iter_instance_attr_items(obj, skip_nn_internal=False))
            if _edge_stats is not None:
                _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(cattrs)
            for _, av in cattrs:
                total += _estimate_non_tensor_bytes(av, seen, _edge_stats)
        return total
    cattrs = list(_iter_instance_attr_items(obj, skip_nn_internal=False))
    if _edge_stats is not None:
        _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(cattrs)
    for _, av in cattrs:
        total += _estimate_non_tensor_bytes(av, seen, _edge_stats)
    return total


def _estimate_compact_snap_payload_bytes(
    snap: Any,
    seen_non_t: set[int],
    st_bytes: dict[tuple[Any, ...], int] | None = None,
) -> int:
    """Estimate memory occupied by deepcopy non-tensor payloads, compact imm tuples, custom_attrs_compact, AND fallback tensor storage inside a compact snapshot (kills R11 P2-03, R12 P1-08 & R19 P1-01/P1-02!)."""
    if isinstance(snap, tuple):
        oid_t = id(snap)
        if oid_t in seen_non_t:
            return 0
        seen_non_t.add(oid_t)
        total_t = 0
        try:
            total_t += int(sys.getsizeof(snap))
        except Exception:
            total_t += 64
        if len(snap) == 2 and snap[0] == "_imm":
            return total_t + _estimate_non_tensor_bytes(snap[1], seen_non_t)
        return total_t + sum(_estimate_compact_snap_payload_bytes(el, seen_non_t, st_bytes) for el in snap)
    if not isinstance(snap, dict):
        return _estimate_non_tensor_bytes(snap, seen_non_t)
    oid_s = id(snap)
    if oid_s in seen_non_t:
        return 0
    seen_non_t.add(oid_s)
    total = 0
    try:
        total += int(sys.getsizeof(snap))
    except Exception:
        total += 64
    kind = snap.get("_t")
    if kind == "tensor_ref":
        ca_c = snap.get("custom_attrs_compact")
        if ca_c is not None:
            total += _estimate_non_tensor_bytes(ca_c, seen_non_t)
        bm_c = snap.get("base_meta")
        if isinstance(bm_c, dict) and bm_c.get("custom_attrs_compact") is not None:
            total += _estimate_non_tensor_bytes(bm_c["custom_attrs_compact"], seen_non_t)
        return total
    if kind == "other":
        val = snap.get("val")
        total += _estimate_non_tensor_bytes(val, seen_non_t)
        if st_bytes is not None:
            for t in _collect_all_reachable_tensors(val):
                st_k = _storage_identity_key(t)
                if st_k is not None and st_k not in st_bytes:
                    try:
                        st_bytes[st_k] = int(t.untyped_storage().nbytes())
                    except Exception:
                        st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
    elif kind in ("tuple", "list", "deque", "set", "frozenset"):
        its = snap.get("items", ())
        try:
            total += int(sys.getsizeof(its))
        except Exception:
            pass
        for it in its:
            total += _estimate_compact_snap_payload_bytes(it, seen_non_t, st_bytes)
    elif kind == "dict":
        its = snap.get("items", ())
        try:
            total += int(sys.getsizeof(its))
        except Exception:
            pass
        for ks, vs in its:
            total += _estimate_compact_snap_payload_bytes(ks, seen_non_t, st_bytes)
            total += _estimate_compact_snap_payload_bytes(vs, seen_non_t, st_bytes)
    elif kind == "custom_obj_compact":
        ats = snap.get("attrs", ())
        try:
            total += int(sys.getsizeof(ats))
        except Exception:
            pass
        for _, vs in ats:
            total += _estimate_compact_snap_payload_bytes(vs, seen_non_t, st_bytes)
    for _, cas in snap.get("custom_attrs") or ():
        total += _estimate_compact_snap_payload_bytes(cas, seen_non_t, st_bytes)
    return total


def _budget_pinned_tensor_delta(
    pt: Any,
    st_bytes: dict[tuple[Any, ...], int],
    seen_non_t: set[int],
    pinned_t_seen: set[int],
) -> tuple[dict[tuple[Any, ...], int], set[int], int, set[int]]:
    new_st: dict[tuple[Any, ...], int] = {}
    new_non_t: set[int] = set()
    new_pt_ids: set[int] = set()
    added_non_t = 0
    q = [pt]
    while q:
        cur = q.pop()
        cid = id(cur)
        if cid in pinned_t_seen or cid in new_pt_ids:
            continue
        new_pt_ids.add(cid)
        stk_p = _storage_identity_key(cur)
        if stk_p is not None and stk_p not in st_bytes and stk_p not in new_st:
            try:
                new_st[stk_p] = int(cur.untyped_storage().nbytes())
            except Exception:
                pass
        if cur.grad is not None:
            q.append(cur.grad)
        if _object_has_custom_instance_attrs_or_slots(cur):
            for _, av_p in _iter_instance_attr_items(cur, skip_nn_internal=False):
                for sub_pt in _collect_all_reachable_tensors(av_p):
                    q.append(sub_pt)
                local_seen = set(seen_non_t) | new_non_t
                prev_cnt = len(local_seen)
                added_non_t += _estimate_non_tensor_bytes(av_p, local_seen)
                if len(local_seen) > prev_cnt:
                    new_non_t.update(local_seen - seen_non_t)
    return new_st, new_non_t, added_non_t, new_pt_ids


def _budget_retained_delta(
    robj: Any,
    c_snap: Any,
    st_bytes: dict[tuple[Any, ...], int],
    seen_non_t: set[int],
) -> tuple[dict[tuple[Any, ...], int], set[int], int]:
    local_st = dict(st_bytes)
    local_seen = set(seen_non_t)
    added_non_t = 0
    for t in _collect_all_reachable_tensors(robj):
        st_k = _storage_identity_key(t)
        if st_k is not None and st_k not in local_st:
            try:
                local_st[st_k] = int(t.untyped_storage().nbytes())
            except Exception:
                local_st[st_k] = int(t.numel()) * max(1, int(t.element_size()))
    added_non_t += _estimate_non_tensor_bytes(robj, local_seen)
    added_non_t += _estimate_compact_snap_payload_bytes(c_snap, local_seen, local_st)
    new_st = {k: v for k, v in local_st.items() if k not in st_bytes}
    new_non_t = local_seen - seen_non_t
    return new_st, new_non_t, added_non_t


def _compute_history_budget_bytes(budget_state: dict[str, Any] | None) -> int:
    """Compute exact deduplicated total history bytes in O(1) when incremental tracking is active (kills R11 P2-03/P2-04, R12 P1-08 & R21 P1-09!)."""
    if budget_state is None:
        return 0
    if budget_state.get("inc_initialized"):
        return (
            int(budget_state.get("strong_bytes", 0))
            + int(budget_state.get("compact_meta_bytes", 0))
            + int(budget_state.get("inc_st_sum", 0))
            + int(budget_state.get("inc_non_t_sum", 0))
        )
    st_bytes: dict[tuple[Any, ...], int] = {}
    seen_non_t: set[int] = set()
    non_t_total = 0
    for robj in budget_state.get("retained_refs", ()):
        for t in _collect_all_reachable_tensors(robj):
            st_k = _storage_identity_key(t)
            if st_k is not None and st_k not in st_bytes:
                try:
                    st_bytes[st_k] = int(t.untyped_storage().nbytes())
                except Exception:
                    st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
        non_t_total += _estimate_non_tensor_bytes(robj, seen_non_t)
    for c_snap in budget_state.get("retained_snaps", ()):
        non_t_total += _estimate_compact_snap_payload_bytes(c_snap, seen_non_t, st_bytes)
    for stk, raw_st in budget_state.get("pinned_storages", {}).items():
        if stk not in st_bytes:
            try:
                st_bytes[stk] = int(raw_st.nbytes())
            except Exception:
                pass
    pinned_t_queue = list(budget_state.get("pinned_tensors", {}).values())
    pinned_t_seen: set[int] = set()
    while pinned_t_queue:
        pt = pinned_t_queue.pop()
        ptid = id(pt)
        if ptid in pinned_t_seen:
            continue
        pinned_t_seen.add(ptid)
        stk_p = _storage_identity_key(pt)
        if stk_p is not None and stk_p not in st_bytes:
            try:
                st_bytes[stk_p] = int(pt.untyped_storage().nbytes())
            except Exception:
                pass
        if pt.grad is not None:
            pinned_t_queue.append(pt.grad)
        if _object_has_custom_instance_attrs_or_slots(pt):
            for _, av_p in _iter_instance_attr_items(pt, skip_nn_internal=False):
                for sub_pt in _collect_all_reachable_tensors(av_p):
                    pinned_t_queue.append(sub_pt)
                non_t_total += _estimate_non_tensor_bytes(av_p, seen_non_t)
    return int(budget_state.get("strong_bytes", 0)) + int(budget_state.get("compact_meta_bytes", 0)) + sum(st_bytes.values()) + non_t_total


def _estimate_strong_history_entry_bytes(
    obj: Any,
    extra_orig_tensors: list[torch.Tensor] | None = None,
    extra_orig_mutables: list[Any] | None = None,
) -> int:
    """Estimate actual strong-snapshot memory footprint with unified entry memo: unique storages + 1x deduplicated tensor clones + 2x deduplicated non-tensor payloads (including popped original tensors AND popped original mutables; kills R9 P2-02, R10 P1-05/06 & R11 P1-02/P1-03!)."""
    combined = (obj, tuple(extra_orig_mutables or ()))
    tensors = list(_collect_all_reachable_tensors(combined))
    if extra_orig_tensors:
        tensors.extend(extra_orig_tensors)
    # Also include any tensors attached via post-call custom attributes on tensors
    t_queue = list(tensors)
    t_attr_seen: set[int] = set()
    while t_queue:
        tq = t_queue.pop()
        tqid = id(tq)
        if tqid in t_attr_seen:
            continue
        t_attr_seen.add(tqid)
        if tq.grad is not None:
            tensors.append(tq.grad)
            t_queue.append(tq.grad)
        if _object_has_custom_instance_attrs_or_slots(tq):
            for _, av in _iter_instance_attr_items(tq, skip_nn_internal=False):
                sub_ts = _collect_all_reachable_tensors(av)
                tensors.extend(sub_ts)
                t_queue.extend(sub_ts)
    st_bytes: dict[tuple[Any, ...], int] = {}
    st_clone_bytes: dict[tuple[Any, ...], int] = {}
    t_seen: set[int] = set()
    clone_bytes = 0
    for t in tensors:
        tid = id(t)
        st_k = _storage_identity_key(t)
        if st_k is not None and st_k not in st_bytes:
            try:
                st_bytes[st_k] = int(t.untyped_storage().nbytes())
            except Exception:
                st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
        if tid not in t_seen:
            t_seen.add(tid)
            if _tensor_will_clone_storage(t):
                if st_k is not None and st_k not in st_clone_bytes:
                    st_clone_bytes[st_k] = st_bytes.get(st_k, int(t.numel()) * max(1, int(t.element_size())))
                elif st_k is None:
                    clone_bytes += int(t.numel()) * max(1, int(t.element_size()))
            else:
                clone_bytes += int(t.numel()) * max(1, int(t.element_size()))
    seen_nt: set[int] = set()
    edge_stats: dict[str, int] = {"edges": 0}
    non_t_bytes = _estimate_non_tensor_bytes(combined, seen_nt, edge_stats)
    np_mod_est = sys.modules.get("numpy")
    if np_mod_est is not None and np_mod_est.ndarray is not None:
        # Also account for layout-preserving root buffer copies for any reachable NumPy ndarray view in strong history!
        for _nd_s in _collect_all_reachable_ndarrays(combined):
            if getattr(_nd_s, "base", None) is not None and type(_nd_s) is np_mod_est.ndarray:
                non_t_bytes += _estimate_non_tensor_bytes(_nd_s, seen_nt, edge_stats)
    for t in tensors:
        if _object_has_custom_instance_attrs_or_slots(t):
            for _, av in _iter_instance_attr_items(t, skip_nn_internal=False):
                edge_stats["edges"] += 1
                non_t_bytes += _estimate_non_tensor_bytes(av, seen_nt, edge_stats)
    # Account for linear O(N) snapshot dict metadata (~384 B/node) AND O(E) alias-ref slot edges (~768 B/edge; kills R13 P1-10 & R14 P1-10!)
    snap_struct_overhead = 384 * (len(seen_nt) + len(t_seen)) + 768 * edge_stats["edges"]
    return sum(st_bytes.values()) + sum(st_clone_bytes.values()) + clone_bytes + 2 * non_t_bytes + snap_struct_overhead


def _subtree_has_mutable_non_tensor(obj: Any, _seen: set[int] | None = None) -> bool:
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if torch.is_tensor(obj):
        if _object_has_custom_instance_attrs_or_slots(obj):
            return any(
                _subtree_has_mutable_non_tensor(av, seen)
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            )
        return False
    if _is_strictly_immutable(obj):
        return False
    if isinstance(obj, (list, dict, collections.deque, set)):
        return True
    if isinstance(obj, (tuple, frozenset)):
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            if any(
                _subtree_has_mutable_non_tensor(av, seen)
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return True
        return any(_subtree_has_mutable_non_tensor(v, seen) for v in _static_seq_iter(obj))
    return True


def _detect_externally_retained_mutable_roots(root_pair: tuple[Any, ...]) -> tuple[bool, list[Any]]:
    """Detect whether ANY mutable container or custom object inside `root_pair` (including inside `deque`, container-subclass attrs, AND `Tensor` custom Python attrs! Kills R9 P0-03 & R12 P1-05/P1-06!) has live external references beyond `root_pair`.

    Caller MUST have dropped `before_snap` and separate `(p, k)` locals so `root_pair` is the sole local reference.
    Returns `(can_verify_refcounts, retained_objects)`.
    """
    if not hasattr(sys, "getrefcount"):
        return False, []
    rc: dict[int, int] = {}
    objs: dict[int, Any] = {}
    visited: set[int] = set()
    # Iterative traversal (no recursive nested closure) so `objs` never forms a GC reference cycle holding `root_pair` alive!
    stack: list[tuple[Any, bool]] = [(root_pair, True)]
    np_mod_rc = sys.modules.get("numpy")
    while stack:
        x, is_root = stack.pop()
        xid = id(x)
        if not is_root:
            rc[xid] = rc.get(xid, 0) + 1
            objs[xid] = x
        if xid in visited:
            continue
        visited.add(xid)
        if _is_exact_immutable_scalar(x) or isinstance(x, (type, types.ModuleType)):
            continue
        if torch.is_tensor(x):
            if _object_has_custom_instance_attrs_or_slots(x):
                for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
                    stack.append((av, False))
            continue
        if np_mod_rc is not None and isinstance(x, np_mod_rc.ndarray):
            nb_base = getattr(x, "base", None)
            if nb_base is not None:
                stack.append((nb_base, False))
            if x.dtype.hasobject:
                for el_o in _iter_numpy_object_elements(x):
                    stack.append((el_o, False))
            continue
        if isinstance(x, (tuple, list, collections.deque, set, frozenset)):
            for it in _static_seq_iter(x):
                stack.append((it, False))
            if type(x) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(x):
                for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
                    stack.append((av, False))
            continue
        if isinstance(x, dict):
            for k, v in _static_dict_items(x):
                stack.append((k, False))
                stack.append((v, False))
            if type(x) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(x):
                for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
                    stack.append((av, False))
            continue
        for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
            stack.append((av, False))
    x = it = k = v = av = nb_base = el_o = None
    del stack, visited

    retained: list[Any] = []
    for oid in list(objs):
        if torch.is_tensor(objs[oid]) or _is_strictly_immutable(objs[oid]):
            continue
        if type(objs[oid]) is tuple and len(objs[oid]) == 0:
            continue
        if not _subtree_has_mutable_non_tensor(objs[oid]):
            continue
        actual = sys.getrefcount(objs[oid])
        expected = rc[oid] + 2
        if actual > expected:
            retained.append(objs[oid])
    objs.clear()
    return True, retained


_HISTORY_STRONG_BUDGET_BYTES = 64 * 1024 * 1024  # 64 MiB actual estimated history footprint cap before compact weakref+SHA-256 mode


def _extract_orig_snaps_for_history(
    before_snap: dict[str, Any],
    *,
    compact: bool,
    budget_state: dict[str, Any] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: dict[int, torch.Tensor] | None = None,
) -> tuple[list[tuple[int, dict[str, Any], Any]], set[int], list[tuple[int, dict[str, Any] | None, Any]], list[torch.Tensor]]:
    """Extract post-call history audit entries for ALL original tensors AND original mutable containers/leaves sharing ONE entry-wide clone/deepcopy/storage-hash/subgraph memo (kills R10 P1-03/05, R11 P1-02, R12 P1-05 & R21 P1-07/P1-08!)."""
    _, _, orig_tensors, orig_mutables = _collect_before_identity_maps(before_snap)
    dc_memo = _dc_memo if _dc_memo is not None else {}
    t_clone_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
    st_hash_memo: dict[tuple[Any, ...], tuple[int, str]] = {}
    seen_obj_post: dict[int, int] = {}
    seen_st_post: dict[tuple[Any, ...], int] = {}
    seen_base_post: dict[int, int] = {}
    snap_done_post: set[int] = set()
    orig_snaps: list[tuple[int, dict[str, Any], Any]] = []
    seen_orig_ids: set[int] = set()
    orig_t_objs: list[torch.Tensor] = []
    eff_compact_budget = max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024)
    cur_b_proj = _compute_history_budget_bytes(budget_state) if (compact and budget_state is not None) else 0
    rem_attr_b = max(0, eff_compact_budget - cur_b_proj) if (compact and budget_state is not None) else None
    attr_b_acc = [0]
    attr_seen_c: set[int] = set()
    for aid in sorted(orig_tensors.keys()):
        _, orig_t = orig_tensors[aid]
        seen_orig_ids.add(id(orig_t))
        orig_t_objs.append(orig_t)
        if compact and budget_state is not None:
            min_rec_b = 1024 + (512 if orig_t._base is not None else 0) + (256 if orig_t.grad is not None else 0)
            if cur_b_proj + min_rec_b > eff_compact_budget:
                budget_state["orig_snaps_truncated"] = True
                break
            cur_b_proj += min_rec_b
            rem_attr_b = max(0, eff_compact_budget - cur_b_proj)
        ts = _snapshot_single_tensor_post(
            orig_t,
            compact=compact,
            _dc_memo=None if compact else dc_memo,
            _tensor_clone_memo=None if compact else t_clone_memo,
            _storage_hash_memo=st_hash_memo,
            _seen_obj=None if compact else seen_obj_post,
            _seen_st=None if compact else seen_st_post,
            _seen_base=None if compact else seen_base_post,
            _snap_done=None if compact else snap_done_post,
            _attr_budget_max=rem_attr_b,
            _attr_budget_acc=attr_b_acc,
            _attr_seen_cost=attr_seen_c,
        )
        if compact and budget_state is not None and (
            ts.get("_custom_attrs_truncated") or (isinstance(ts.get("base_meta"), dict) and ts["base_meta"].get("_custom_attrs_truncated"))
        ):
            budget_state["compact_attr_truncated"] = True
        orig_snaps.append((aid, ts, None if compact else orig_t))
    orig_mut_snaps: list[tuple[int, dict[str, Any] | None, Any]] = []
    for aid in sorted(orig_mutables.keys()):
        _, orig_m = orig_mutables[aid]
        # Defer strong snapshot of original mutables into ONE unified O(N) `_snapshot_input_state` call in `_finalize_history_audit_entry` (eliminates O(N^2) nested-chain blowup; kills R13 P1-10!).
        orig_mut_snaps.append((aid, None, orig_m))
    return orig_snaps, seen_orig_ids, orig_mut_snaps, orig_t_objs


def _estimate_live_storage_bytes(obj: Any) -> int:
    """Estimate live unique storage + non-tensor payload bytes currently held by `obj` (kills R10 P1-06!)."""
    st_bytes: dict[tuple[Any, ...], int] = {}
    for t in _collect_all_reachable_tensors(obj):
        st_k = _storage_identity_key(t)
        if st_k is not None and st_k not in st_bytes:
            try:
                st_bytes[st_k] = int(t.untyped_storage().nbytes())
            except Exception:
                st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
    return sum(st_bytes.values()) + _estimate_non_tensor_bytes(obj)


def _finalize_history_audit_entry(
    orig_snaps: list[tuple[int, dict[str, Any], Any]],
    seen_orig_ids: set[int],
    after_box: list[Any],
    *,
    compact: bool,
    budget_state: dict[str, Any] | None = None,
    orig_mut_snaps: list[tuple[int, dict[str, Any] | None, Any]] | None = None,
    orig_t_objs: list[torch.Tensor] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Finalize post-call historical audit state AFTER caller dropped `before_snap` & `(p, k)` locals; pins externally retained storages & popped containers/tensor-attr containers in compact mode with exact deduplicated budget accounting (kills R10 P1-02/03/05/06, R11 P1-02/03/P2-03 & R12 P1-05/P1-06!)."""
    after_pair = after_box.pop()
    st_hash_memo: dict[tuple[Any, ...], tuple[int, str]] = {}
    if compact:
        if budget_state is not None and not budget_state.get("inc_initialized"):
            budget_state["inc_initialized"] = True
            budget_state.setdefault("inc_st_bytes", {})
            budget_state.setdefault("inc_st_sum", 0)
            budget_state.setdefault("inc_seen_non_t", set())
            budget_state.setdefault("inc_non_t_sum", 0)
            budget_state.setdefault("inc_pinned_t_seen", set())
        audit_complete = not (
            bool(budget_state and budget_state.pop("orig_snaps_truncated", False))
            or bool(budget_state and budget_state.pop("compact_attr_truncated", False))
        )
        extra_compact: list[dict[str, Any]] = []
        # Collect tensors reachable from `after_pair` AND from any post-call tensor custom attributes (budget-bounded per record!)
        t_scan_q = list(_collect_all_reachable_tensors(after_pair))
        if orig_t_objs:
            t_scan_q.extend(orig_t_objs)
        t_scan_seen: set[int] = set()
        proj_extra_b = _compute_history_budget_bytes(budget_state) + sum(
            1024 + (512 if isinstance(t_s.get("base_meta"), dict) else 0) + (256 if t_s.get("grad_compact_sig") is not None else 0)
            for _, t_s, _ in orig_snaps
        )
        extra_attr_b_acc = [0]
        extra_attr_seen_c: set[int] = set()
        while t_scan_q:
            t_after = t_scan_q.pop()
            tid_a = id(t_after)
            if tid_a in t_scan_seen:
                continue
            t_scan_seen.add(tid_a)
            if tid_a not in seen_orig_ids:
                eff_ex_budget = max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024)
                if budget_state is not None:
                    min_ex_b = 1024 + (512 if t_after._base is not None else 0) + (256 if t_after.grad is not None else 0)
                    if proj_extra_b + min_ex_b > eff_ex_budget:
                        audit_complete = False
                        break
                    proj_extra_b += min_ex_b
                seen_orig_ids.add(tid_a)
                rem_ex_b = max(0, eff_ex_budget - proj_extra_b) if budget_state is not None else None
                extra_compact.append(
                    _snapshot_single_tensor_post(
                        t_after,
                        compact=True,
                        _storage_hash_memo=st_hash_memo,
                        _attr_budget_max=rem_ex_b,
                        _attr_budget_acc=extra_attr_b_acc,
                        _attr_seen_cost=extra_attr_seen_c,
                    )
                )
            if _object_has_custom_instance_attrs_or_slots(t_after):
                for _, av in _iter_instance_attr_items(t_after, skip_nn_internal=False):
                    t_scan_q.extend(_collect_all_reachable_tensors(av))
        t_after = av = None  # drop loop-var tensor refs BEFORE refcount & weakref liveness checks!
        t_scan_q.clear()
        del t_scan_q, t_scan_seen
        retained_containers: list[tuple[dict[str, Any], Any]] = []
        retained_obj_ids: set[int] = set()

        def _current_budget_bytes() -> int:
            return _compute_history_budget_bytes(budget_state)

        def _strong_pinned_budget_bytes() -> int:
            if budget_state is None:
                return 0
            return int(budget_state.get("inc_st_sum", 0)) + int(budget_state.get("inc_non_t_sum", 0))

        seen_ca_b: set[int] = set()
        kept_orig_snaps: list[tuple[int, dict[str, Any], Any]] = []
        kept_extra_compact: list[dict[str, Any]] = []
        for is_orig, item in [(True, x) for x in orig_snaps] + [(False, x) for x in extra_compact]:
            ts_m = item[1] if is_orig else item
            ca_m = ts_m.get("custom_attrs_compact")
            bm_m = ts_m.get("base_meta")
            bm_ca_m = bm_m.get("custom_attrs_compact") if isinstance(bm_m, dict) else None
            if ts_m.get("_custom_attrs_truncated") or (isinstance(bm_m, dict) and bm_m.get("_custom_attrs_truncated")):
                audit_complete = False
            rec_base_b = 1024 + (512 if isinstance(bm_m, dict) else 0) + (256 if ts_m.get("grad_compact_sig") is not None else 0)
            eff_meta_budget = max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024)
            if budget_state is not None:
                if _current_budget_bytes() + rec_base_b > eff_meta_budget:
                    audit_complete = False
                    continue
                budget_state["compact_meta_bytes"] = int(budget_state.get("compact_meta_bytes", 0)) + rec_base_b
            ts_meta_b = _estimate_non_tensor_bytes(ca_m, seen_ca_b) + _estimate_non_tensor_bytes(bm_ca_m, seen_ca_b)
            if ts_meta_b > 0 and budget_state is not None:
                if _current_budget_bytes() + ts_meta_b > eff_meta_budget:
                    audit_complete = False
                    if ca_m is not None:
                        ts_m["custom_attrs_compact"] = None
                        ts_m["_custom_attrs_truncated"] = True
                    if isinstance(bm_m, dict) and bm_ca_m is not None:
                        bm_m["custom_attrs_compact"] = None
                        bm_m["_custom_attrs_truncated"] = True
                else:
                    budget_state["compact_meta_bytes"] = int(budget_state.get("compact_meta_bytes", 0)) + ts_meta_b
            if is_orig:
                kept_orig_snaps.append(item)
            else:
                kept_extra_compact.append(item)

        # Combine `after_pair`, ALL original mutable containers, AND ALL original tensors (for popped tensor custom-attr containers!) into ONE unified root
        # BEFORE refcount auditing so intra-root references never trigger false external-retention hits! (Kills R10 P1-03 & R12 P1-05!)
        orig_mut_list: list[Any] = [om for _, _, om in (orig_mut_snaps or ())]
        orig_t_local: list[torch.Tensor] = list(orig_t_objs or ())
        if orig_mut_snaps is not None:
            orig_mut_snaps.clear()
        if orig_t_objs is not None:
            orig_t_objs.clear()
        audit_root: tuple[Any, ...] = (after_pair, tuple(orig_mut_list), tuple(orig_t_local))
        del after_pair, orig_mut_list, orig_t_local
        if _subtree_has_mutable_non_tensor(audit_root):
            can_rc, retained_objs = _detect_externally_retained_mutable_roots(audit_root)
            if not can_rc:
                audit_complete = False
            else:
                ret_np_base_memo: dict[int, Any] = {}
                ret_ro_roots: list[Any] = []
                for robj in retained_objs:
                    if id(robj) in retained_obj_ids:
                        continue
                    # Fast pre-check including compact imm tuple & edge allocations BEFORE allocating compact snapshots (kills R18 P1-03/P1-04 & R19 P1-01!).
                    edge_st: dict[str, int] = {}
                    pre_non_t = _estimate_non_tensor_bytes(robj, _edge_stats=edge_st)
                    pre_edges_b = int(edge_st.get("edges", 0)) * 120
                    eff_ret_budget = max(_HISTORY_STRONG_BUDGET_BYTES, 64 * 1024)
                    if _current_budget_bytes() + pre_non_t + pre_edges_b > eff_ret_budget:
                        audit_complete = False
                        break
                    ret_ca_tr = [False]
                    c_snap = _snapshot_container_structure_compact(
                        robj,
                        _storage_hash_memo=st_hash_memo,
                        _np_base_memo=ret_np_base_memo,
                        _ro_roots_out=ret_ro_roots,
                        _attr_budget_max=max(0, eff_ret_budget - _current_budget_bytes()),
                        _truncated_out=ret_ca_tr,
                    )
                    if ret_ca_tr[0]:
                        audit_complete = False
                    if budget_state is not None:
                        inc_st = budget_state["inc_st_bytes"]
                        inc_nt = budget_state["inc_seen_non_t"]
                        d_st, d_nt_ids, d_nt_sum = _budget_retained_delta(robj, c_snap, inc_st, inc_nt)
                        d_bytes = sum(d_st.values()) + d_nt_sum
                        if _current_budget_bytes() + d_bytes > eff_ret_budget:
                            audit_complete = False
                            break
                        budget_state.setdefault("retained_refs", []).append(robj)
                        budget_state.setdefault("retained_snaps", []).append(c_snap)
                        inc_st.update(d_st)
                        budget_state["inc_st_sum"] += sum(d_st.values())
                        inc_nt.update(d_nt_ids)
                        budget_state["inc_non_t_sum"] += d_nt_sum
                    retained_obj_ids.add(id(robj))
                    retained_containers.append((c_snap, robj))
                for _rr in ret_ro_roots:
                    if _rr.flags.writeable:
                        _rr.setflags(write=False)
                robj = c_snap = None
                del retained_objs
        # Drop `audit_root` completely BEFORE checking live UntypedStorage weakrefs so clean calls release immediately!
        del audit_root

        # Pin any externally retained Tensor/base wrappers AND UntypedStorage STILL ALIVE right after dropping `audit_root` (catches delayed metadata/grad/release mutation! Kills R10 P1-02, R11 P2-03 & R15 P1-11!)
        pinned_map = budget_state.setdefault("pinned_storages", {}) if budget_state is not None else {}
        pinned_t_map = budget_state.setdefault("pinned_tensors", {}) if budget_state is not None else {}
        for ts in [t_s for _, t_s, _ in kept_orig_snaps] + kept_extra_compact:
            tw_r = ts.get("weak_ref")
            live_tw = tw_r() if callable(tw_r) else None
            if live_tw is not None:
                tid_w = id(live_tw)
                if tid_w in pinned_t_map:
                    ts["_pinned_tensor"] = pinned_t_map[tid_w]
                elif budget_state is not None:
                    inc_st = budget_state["inc_st_bytes"]
                    inc_nt = budget_state["inc_seen_non_t"]
                    inc_pt = budget_state["inc_pinned_t_seen"]
                    d_st, d_nt_ids, d_nt_sum, d_pt_ids = _budget_pinned_tensor_delta(live_tw, inc_st, inc_nt, inc_pt)
                    d_bytes = sum(d_st.values()) + d_nt_sum
                    if _strong_pinned_budget_bytes() + d_bytes > _HISTORY_STRONG_BUDGET_BYTES:
                        audit_complete = False
                    else:
                        pinned_t_map[tid_w] = live_tw
                        inc_st.update(d_st)
                        budget_state["inc_st_sum"] += sum(d_st.values())
                        inc_nt.update(d_nt_ids)
                        budget_state["inc_non_t_sum"] += d_nt_sum
                        inc_pt.update(d_pt_ids)
                        ts["_pinned_tensor"] = live_tw
                else:
                    pinned_t_map[tid_w] = live_tw
                    ts["_pinned_tensor"] = live_tw
                del live_tw
            bm_s = ts.get("base_meta")
            if isinstance(bm_s, dict) and callable(bm_s.get("weak_ref")):
                live_bm = bm_s["weak_ref"]()
                if live_bm is not None:
                    bid_w = id(live_bm)
                    if bid_w in pinned_t_map:
                        bm_s["_pinned_base"] = pinned_t_map[bid_w]
                    elif budget_state is not None:
                        inc_st = budget_state["inc_st_bytes"]
                        inc_nt = budget_state["inc_seen_non_t"]
                        inc_pt = budget_state["inc_pinned_t_seen"]
                        d_st, d_nt_ids, d_nt_sum, d_pt_ids = _budget_pinned_tensor_delta(live_bm, inc_st, inc_nt, inc_pt)
                        d_bytes = sum(d_st.values()) + d_nt_sum
                        if _strong_pinned_budget_bytes() + d_bytes > _HISTORY_STRONG_BUDGET_BYTES:
                            audit_complete = False
                        else:
                            pinned_t_map[bid_w] = live_bm
                            inc_st.update(d_st)
                            budget_state["inc_st_sum"] += sum(d_st.values())
                            inc_nt.update(d_nt_ids)
                            budget_state["inc_non_t_sum"] += d_nt_sum
                            inc_pt.update(d_pt_ids)
                            bm_s["_pinned_base"] = live_bm
                    else:
                        pinned_t_map[bid_w] = live_bm
                        bm_s["_pinned_base"] = live_bm
                    del live_bm
            if not ts.get("storage_weakref_supported", False):
                audit_complete = False
                continue
            st_wref = ts.get("storage_weak_ref")
            live_st = st_wref() if callable(st_wref) else None
            if live_st is not None:
                stk = ts["real_storage_key"]
                if stk in pinned_map:
                    ts["_pinned_storage"] = pinned_map[stk]
                elif budget_state is not None:
                    inc_st = budget_state["inc_st_bytes"]
                    add_st_b = 0 if stk in inc_st else int(live_st.nbytes())
                    if _strong_pinned_budget_bytes() + add_st_b > _HISTORY_STRONG_BUDGET_BYTES:
                        audit_complete = False
                    else:
                        pinned_map[stk] = live_st
                        if stk not in inc_st:
                            inc_st[stk] = add_st_b
                            budget_state["inc_st_sum"] += add_st_b
                        ts["_pinned_storage"] = live_st
                else:
                    pinned_map[stk] = live_st
                    ts["_pinned_storage"] = live_st
                del live_st

        return {
            "compact": True,
            "audit_complete": audit_complete,
            "orig_tensor_snaps": kept_orig_snaps,
            "extra_tensor_snaps": kept_extra_compact,
            "retained_containers": retained_containers,
        }

    orig_m_objs = [om for _, _, om in (orig_mut_snaps or ())]
    if budget_state is not None:
        budget_state["strong_bytes"] = int(budget_state.get("strong_bytes", 0)) + _estimate_strong_history_entry_bytes(
            after_pair, extra_orig_tensors=orig_t_objs, extra_orig_mutables=orig_m_objs
        )
    dc_memo = _dc_memo if _dc_memo is not None else {}
    t_clone_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
    # Snapshot `after_pair` AND all original mutable objects (including popped containers/chains!) in ONE unified O(N) DAG pass so deep chains never suffer O(N^2) structural duplication (kills R13 P1-10!).
    combined_strong_obj = (after_pair, tuple(orig_m_objs)) if orig_m_objs else after_pair
    return {
        "compact": False,
        "audit_complete": True,
        "tree_snap": _snapshot_input_state(
            combined_strong_obj,
            _dc_memo=dc_memo,
            _tensor_clone_memo=t_clone_memo,
            _storage_hash_memo=st_hash_memo,
            _allow_cycles=True,
        ),
        "tree_obj": combined_strong_obj,
        "orig_tensor_snaps": orig_snaps,
        "orig_mutable_snaps": list(orig_mut_snaps or []),
    }


def _history_entry_status(entry: dict[str, Any]) -> str:
    """Tri-state historical audit status: `'mutated'`, `'unverified'`, or `'clean'` (never treats unverified compact lifecycle as clean; kills R9 P0-02/P0-03 & R10 P1-02/P1-03!)."""
    if entry.get("compact"):
        saw_unverified = not bool(entry.get("audit_complete", True))
        for _, ts, _ in entry["orig_tensor_snaps"]:
            st = _compact_tensor_snapshot_status(ts)
            if st == "mutated":
                return "mutated"
            if st == "unverified":
                saw_unverified = True
        for ts in entry["extra_tensor_snaps"]:
            st = _compact_tensor_snapshot_status(ts)
            if st == "mutated":
                return "mutated"
            if st == "unverified":
                saw_unverified = True
        for c_snap, c_obj in entry.get("retained_containers", []):
            if _compact_container_structure_mutated(c_snap, c_obj):
                return "mutated"
        return "unverified" if saw_unverified else "clean"
    if _input_mutated(entry["tree_snap"], entry["tree_obj"]):
        return "mutated"
    for _, ts, orig_t in entry["orig_tensor_snaps"]:
        if _tensor_snapshot_mutated(ts, orig_t, check_real_identity=True):
            return "mutated"
    for _, ms, orig_m in entry.get("orig_mutable_snaps", []):
        if ms is not None and _input_mutated(ms, orig_m, check_real_identity=True, _is_root=False):
            return "mutated"
    return "clean"


def _history_entry_mutated(entry: dict[str, Any]) -> bool:
    return _history_entry_status(entry) == "mutated"


def _input_mutated(
    before_snap: Any,
    after_obj: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    *,
    check_real_identity: bool = True,
    _is_root: bool = True,
    _seen_b_aid: dict[int, int] | None = None,
    _seen_b_st_aid: dict[int, int] | None = None,
    _seen_base: dict[int, int] | None = None,
    _seen_b_base: dict[int, int] | None = None,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _verified_clean_subtrees: set[tuple[int, int]] | None = None,
    _subtree_result_memo: dict[tuple[int, int], bool] | None = None,
) -> bool:
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    seen_b_aid = _seen_b_aid if _seen_b_aid is not None else {}
    seen_b_st_aid = _seen_b_st_aid if _seen_b_st_aid is not None else {}
    seen_base = _seen_base if _seen_base is not None else {}
    seen_b_base = _seen_b_base if _seen_b_base is not None else {}
    checked_st_hashes = _checked_st_hashes if _checked_st_hashes is not None else {}
    verified_clean = _verified_clean_subtrees
    sub_memo = _subtree_result_memo if _subtree_result_memo is not None else ({} if (check_real_identity and _is_root) else None)
    if check_real_identity and verified_clean is not None:
        if (id(before_snap), id(after_obj)) in verified_clean:
            return False
    oid = id(after_obj)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    b_aid = before_snap["alias_id"]
    if b_aid not in seen_b_aid:
        seen_b_aid[b_aid] = len(seen_b_aid)
    if seen_obj[oid] != seen_b_aid[b_aid]:
        return True
    kind = before_snap["_t"]
    if kind in ("tensor_cycle", "cycle", "alias_ref"):
        return check_real_identity and oid != before_snap["real_obj_id"]
    # Exempt only a synthetic top-level `(pos, kw)` wrapper tuple from `real_obj_id`; check real object & storage IDs on ALL arguments/contents!
    if check_real_identity and not (_is_root and kind == "tuple") and oid != before_snap["real_obj_id"]:
        return True

    memo_k: tuple[int, int] | None = None
    if check_real_identity and sub_memo is not None and not (_is_root and kind == "tuple"):
        memo_k = (id(before_snap), oid)
        if memo_k in sub_memo:
            return sub_memo[memo_k]

    def _ret_memo(res_m: bool) -> bool:
        if memo_k is not None and sub_memo is not None:
            sub_memo[memo_k] = res_m
        if (not res_m) and check_real_identity and verified_clean is not None and not (_is_root and kind == "tuple"):
            verified_clean.add((id(before_snap), oid))
        return res_m

    def _check_sub_cattrs() -> bool:
        b_ca = before_snap.get("custom_attrs")
        is_exact = (type(after_obj) in _EXACT_STD_DICT_CONTAINERS) if isinstance(after_obj, dict) else (type(after_obj) in _EXACT_STD_SEQ_CONTAINERS)
        if b_ca is None and is_exact:
            return False
        return _tensor_custom_attrs_mutated_strong(
            b_ca,
            after_obj,
            check_real_identity=check_real_identity,
            seen_obj=seen_obj,
            seen_st=seen_st,
            seen_b_aid=seen_b_aid,
            seen_b_st_aid=seen_b_st_aid,
            seen_base=seen_base,
            seen_b_base=seen_b_base,
            checked_st_hashes=checked_st_hashes,
            subtree_result_memo=sub_memo,
        )

    if kind == "tensor":
        if not torch.is_tensor(after_obj):
            return _ret_memo(True)
        st_k = _storage_identity_key(after_obj) or ("fallback", oid, str(after_obj.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        b_st_aid = before_snap["storage_alias_id"]
        if b_st_aid not in seen_b_st_aid:
            seen_b_st_aid[b_st_aid] = len(seen_b_st_aid)
        if seen_st[st_k] != seen_b_st_aid[b_st_aid]:
            return _ret_memo(True)
        if check_real_identity and st_k != before_snap["real_storage_key"]:
            return _ret_memo(True)
        if "base_group_id" in before_snap:
            base_root = after_obj._base if after_obj._base is not None else after_obj
            bid = id(base_root)
            if bid not in seen_base:
                seen_base[bid] = len(seen_base)
            b_bg = before_snap["base_group_id"]
            if b_bg not in seen_b_base:
                seen_b_base[b_bg] = len(seen_b_base)
            if seen_base[bid] != seen_b_base[b_bg]:
                return _ret_memo(True)
        if (
            after_obj.dtype != before_snap["dtype"]
            or tuple(after_obj.shape) != before_snap["shape"]
            or tuple(after_obj.stride()) != before_snap["stride"]
            or int(after_obj.storage_offset()) != before_snap["offset"]
            or bool(after_obj.is_conj()) != before_snap["is_conj"]
            or bool(after_obj.is_neg()) != before_snap["is_neg"]
            or bool(after_obj._base is not None) != before_snap.get("is_view", False)
            or bool(type(after_obj) is nn.Parameter) != before_snap.get("is_parameter", False)
            or bool(after_obj.requires_grad) != before_snap.get("requires_grad", False)
            or bool(after_obj.grad is not None) != before_snap.get("has_grad", False)
            or (
                after_obj.grad is not None
                and (
                    (
                        before_snap.get("grad_snap") is not None
                        and _input_mutated(
                            before_snap["grad_snap"],
                            after_obj.grad,
                            check_real_identity=check_real_identity,
                            _is_root=False,
                            _checked_st_hashes=checked_st_hashes,
                            _verified_clean_subtrees=verified_clean,
                            _subtree_result_memo=sub_memo,
                        )
                    )
                    or (
                        before_snap.get("grad_snap") is None
                        and before_snap.get("grad_sha256") is not None
                        and _tensor_content_sha256(after_obj.grad) != before_snap["grad_sha256"]
                    )
                )
            )
            or (check_real_identity and _safe_tensor_version(after_obj) != before_snap["version"])
        ):
            return _ret_memo(True)
        if "storage_nbytes" in before_snap or "storage_sha256" in before_snap:
            st_pair = checked_st_hashes.get(st_k)
            if st_pair is None:
                raw_st = after_obj.untyped_storage()
                st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
                checked_st_hashes[st_k] = st_pair
            if "storage_nbytes" in before_snap and st_pair[0] != before_snap["storage_nbytes"]:
                return _ret_memo(True)
            if "storage_sha256" in before_snap and st_pair[1] != before_snap["storage_sha256"]:
                return _ret_memo(True)
        if _hidden_base_mutated(
            before_snap.get("base_meta"),
            after_obj,
            check_real_identity=check_real_identity,
            _checked_st_hashes=checked_st_hashes,
        ):
            return _ret_memo(True)
        if _tensor_custom_attrs_mutated_strong(
            before_snap.get("custom_attrs"),
            after_obj,
            check_real_identity=check_real_identity,
            seen_obj=seen_obj,
            seen_st=seen_st,
            seen_b_aid=seen_b_aid,
            seen_b_st_aid=seen_b_st_aid,
            seen_base=seen_base,
            seen_b_base=seen_b_base,
            checked_st_hashes=checked_st_hashes,
            subtree_result_memo=sub_memo,
        ):
            return _ret_memo(True)
        return _ret_memo(not _tensors_bit_identical(before_snap["data"], after_obj.detach()))
    if kind == "tuple":
        if type(after_obj) is not before_snap["cls"] or _static_namedtuple_fields(type(after_obj)) != before_snap["fields"]:
            return _ret_memo(True)
        if _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        if any(
            _input_mutated(
                bs,
                av,
                seen_obj,
                seen_st,
                check_real_identity=check_real_identity,
                _is_root=False,
                _seen_b_aid=seen_b_aid,
                _seen_b_st_aid=seen_b_st_aid,
                _seen_base=seen_base,
                _seen_b_base=seen_b_base,
                _checked_st_hashes=checked_st_hashes,
                _verified_clean_subtrees=verified_clean,
                _subtree_result_memo=sub_memo,
            )
            for bs, av in zip(before_snap["items"], _static_seq_iter(after_obj))
        ):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind == "list":
        if type(after_obj) is not before_snap["cls"] or _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        if any(
            _input_mutated(
                bs,
                av,
                seen_obj,
                seen_st,
                check_real_identity=check_real_identity,
                _is_root=False,
                _seen_b_aid=seen_b_aid,
                _seen_b_st_aid=seen_b_st_aid,
                _seen_base=seen_base,
                _seen_b_base=seen_b_base,
                _checked_st_hashes=checked_st_hashes,
                _verified_clean_subtrees=verified_clean,
                _subtree_result_memo=sub_memo,
            )
            for bs, av in zip(before_snap["items"], _static_seq_iter(after_obj))
        ):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind == "deque":
        if (
            type(after_obj) is not before_snap["cls"]
            or _static_deque_maxlen(after_obj) != before_snap.get("maxlen")
            or _static_len(after_obj) != len(before_snap["items"])
        ):
            return _ret_memo(True)
        if any(
            _input_mutated(
                bs,
                av,
                seen_obj,
                seen_st,
                check_real_identity=check_real_identity,
                _is_root=False,
                _seen_b_aid=seen_b_aid,
                _seen_b_st_aid=seen_b_st_aid,
                _seen_base=seen_base,
                _seen_b_base=seen_b_base,
                _checked_st_hashes=checked_st_hashes,
                _verified_clean_subtrees=verified_clean,
                _subtree_result_memo=sub_memo,
            )
            for bs, av in zip(before_snap["items"], _static_seq_iter(after_obj))
        ):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind in ("set", "frozenset"):
        if type(after_obj) is not before_snap["cls"] or _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        after_elems = list(_static_seq_iter(after_obj))
        if check_real_identity:
            if any(
                _input_mutated(
                    bs,
                    av,
                    seen_obj,
                    seen_st,
                    check_real_identity=True,
                    _is_root=False,
                    _seen_b_aid=seen_b_aid,
                    _seen_b_st_aid=seen_b_st_aid,
                    _seen_base=seen_base,
                    _seen_b_base=seen_b_base,
                    _checked_st_hashes=checked_st_hashes,
                    _verified_clean_subtrees=verified_clean,
                    _subtree_result_memo=sub_memo,
                )
                for bs, av in zip(before_snap["items"], after_elems)
            ):
                return _ret_memo(True)
        else:
            b_tks = before_snap.get("typed_keys")
            try:
                if b_tks is None or set(b_tks) != {_typed_key(av) for av in after_elems}:
                    return _ret_memo(True)
            except Exception:
                if any(
                    _input_mutated(
                        bs,
                        av,
                        seen_obj,
                        seen_st,
                        check_real_identity=False,
                        _is_root=False,
                        _seen_b_aid=seen_b_aid,
                        _seen_b_st_aid=seen_b_st_aid,
                        _seen_base=seen_base,
                        _seen_b_base=seen_b_base,
                        _checked_st_hashes=checked_st_hashes,
                        _verified_clean_subtrees=verified_clean,
                        _subtree_result_memo=sub_memo,
                    )
                    for bs, av in zip(before_snap["items"], after_elems)
                ):
                    return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind == "dict":
        if type(after_obj) is not before_snap["cls"] or _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        if isinstance(after_obj, collections.defaultdict) and after_obj.default_factory != before_snap.get("default_factory"):
            return _ret_memo(True)
        after_items = list(_static_dict_items(after_obj))
        if any(
            _input_mutated(
                bks,
                ak,
                seen_obj,
                seen_st,
                check_real_identity=check_real_identity,
                _is_root=False,
                _seen_b_aid=seen_b_aid,
                _seen_b_st_aid=seen_b_st_aid,
                _seen_base=seen_base,
                _seen_b_base=seen_b_base,
                _checked_st_hashes=checked_st_hashes,
                _verified_clean_subtrees=verified_clean,
                _subtree_result_memo=sub_memo,
            )
            or _input_mutated(
                bvs,
                av,
                seen_obj,
                seen_st,
                check_real_identity=check_real_identity,
                _is_root=False,
                _seen_b_aid=seen_b_aid,
                _seen_b_st_aid=seen_b_st_aid,
                _seen_base=seen_base,
                _seen_b_base=seen_b_base,
                _checked_st_hashes=checked_st_hashes,
                _verified_clean_subtrees=verified_clean,
                _subtree_result_memo=sub_memo,
            )
            for (bks, bvs), (ak, av) in zip(before_snap["items"], after_items)
        ):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if type(after_obj) is not before_snap["cls"]:
        return _ret_memo(True)
    if "np_sig" in before_snap:
        np_chk_m = sys.modules.get("numpy")
        if np_chk_m is None or _np_ndarray_compact_sig(after_obj, np_chk_m) != before_snap["np_sig"]:
            return _ret_memo(True)
    elif not _other_attrs_equal(before_snap["val"], after_obj):
        return _ret_memo(True)
    if "sub_aliases" in before_snap and not _other_internal_aliases_match(
        before_snap["sub_aliases"], after_obj, seen_b_aid, seen_obj, check_real_identity=check_real_identity
    ):
        return _ret_memo(True)
    return _ret_memo(False)


def _collect_before_identity_maps(
    before_snap: dict[str, Any],
    *,
    _is_root: bool = True,
    _obj_map: dict[int, int] | None = None,
    _st_map: dict[tuple[Any, ...], int] | None = None,
    _orig_tensors: dict[int, tuple[dict[str, Any], torch.Tensor]] | None = None,
    _orig_mutables: dict[int, tuple[dict[str, Any], Any]] | None = None,
) -> tuple[
    dict[int, int],
    dict[tuple[Any, ...], int],
    dict[int, tuple[dict[str, Any], torch.Tensor]],
    dict[int, tuple[dict[str, Any], Any]],
]:
    """Extract before-call object/storage identity tables plus ALL live original tensor AND mutable container/leaf refs from a snapshot (supports deque/set/alias_ref & tensor/container custom_attrs! Kills R10 P1-03 & R12 P0-06/P1-05/P1-09!)."""
    obj_map = _obj_map if _obj_map is not None else {}
    st_map = _st_map if _st_map is not None else {}
    orig_tensors = _orig_tensors if _orig_tensors is not None else {}
    orig_mutables = _orig_mutables if _orig_mutables is not None else {}
    kind = before_snap["_t"]
    if kind in ("alias_ref", "tensor_cycle"):
        return obj_map, st_map, orig_tensors, orig_mutables
    if not (_is_root and kind == "tuple"):
        obj_map.setdefault(before_snap["real_obj_id"], before_snap["alias_id"])
    if kind == "tensor":
        st_map.setdefault(before_snap["real_storage_key"], before_snap["storage_alias_id"])
        orig_tensors.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
    elif kind in ("tuple", "frozenset"):
        if before_snap.get("custom_attrs"):
            orig_mutables.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for it in before_snap["items"]:
            _collect_before_identity_maps(
                it, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
    elif kind in ("list", "deque", "set"):
        orig_mutables.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for it in before_snap["items"]:
            _collect_before_identity_maps(
                it, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
    elif kind == "dict":
        orig_mutables.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for ks, vs in before_snap["items"]:
            _collect_before_identity_maps(
                ks, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
            _collect_before_identity_maps(
                vs, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s, _is_root=False, _obj_map=obj_map, _st_map=st_map, _orig_tensors=orig_tensors, _orig_mutables=orig_mutables
            )
    elif kind == "other":
        ref_o = before_snap.get("_obj_ref")
        if ref_o is not None and not _is_strictly_immutable(ref_o):
            orig_mutables.setdefault(before_snap["alias_id"], (before_snap, ref_o))
        for sub_snap in before_snap.get("sub_mut_snaps") or ():
            s_ref = sub_snap.get("_obj_ref")
            if s_ref is not None:
                orig_mutables.setdefault(sub_snap["alias_id"], (sub_snap, s_ref))
        for sa_row in before_snap.get("sub_aliases") or ():
            if len(sa_row) >= 2:
                obj_map.setdefault(sa_row[-1], sa_row[-2])
    return obj_map, st_map, orig_tensors, orig_mutables


def _post_call_input_continuity_bundle(
    before_snap: dict[str, Any],
    after_obj: Any,
    dtype_canon: str,
) -> tuple[dict[str, Any], Any]:
    """Build O(nodes) canonical before->after identity continuity signature AND frozen post-call tree + full post-call mutated storage views (including hidden storage slices, hidden `_base` live metadata, deque/set/frozenset, ALL caller-held original tensors AND popped mutable containers/leaves + tensor/container custom attrs! Kills R7-R12 & R13 P0-01/P0-08/P1-01!)."""
    before_obj_map, before_st_map, orig_tensors, orig_mutables = _collect_before_identity_maps(before_snap)
    before_st_info: dict[tuple[Any, ...], tuple[int, str]] = {}
    before_st_recs: dict[int, dict[str, Any]] = {}
    for b_snap_t, _ in orig_tensors.values():
        rk = b_snap_t.get("real_storage_key")
        if rk is not None and "storage_nbytes" in b_snap_t and "storage_sha256" in b_snap_t:
            before_st_info.setdefault(rk, (int(b_snap_t["storage_nbytes"]), str(b_snap_t["storage_sha256"])))
        if rk is not None and rk in before_st_map and b_snap_t.get("_storage_ref") is not None:
            sid_b = before_st_map[rk]
            srec_b = before_st_recs.get(sid_b)
            if srec_b is None:
                srec_b = {
                    "raw_st": b_snap_t["_storage_ref"],
                    "st_k": rk,
                    "dtypes": set(),
                    "elem_sizes": {},
                }
                before_st_recs[sid_b] = srec_b
            dt_b = b_snap_t.get("dtype")
            if isinstance(dt_b, torch.dtype):
                srec_b["dtypes"].add(dt_b)
                srec_b["elem_sizes"][dt_b] = max(1, int(torch.empty(0, dtype=dt_b).element_size()))
    new_obj_ids: dict[int, int] = {}
    new_st_ids: dict[tuple[Any, ...], int] = {}
    seen_storages: dict[tuple[Any, ...], dict[str, Any]] = {}
    active: set[int] = set()
    walked: set[int] = set()

    def _obj_origin(x: Any, is_root: bool) -> list[Any]:
        if is_root and isinstance(x, tuple):
            return ["root", 0]
        oid = id(x)
        if oid in before_obj_map:
            return ["retained", before_obj_map[oid]]
        if oid not in new_obj_ids:
            new_obj_ids[oid] = len(new_obj_ids)
        return ["new", new_obj_ids[oid]]

    def _st_origin(t: torch.Tensor) -> list[Any]:
        st_k = _storage_identity_key(t)
        if st_k is None:
            return ["meta", id(t)]
        if st_k in before_st_map:
            so = ["retained", before_st_map[st_k]]
        else:
            if st_k not in new_st_ids:
                new_st_ids[st_k] = len(new_st_ids)
            so = ["new", new_st_ids[st_k]]
        so_key = tuple(so)
        srec = seen_storages.get(so_key)
        if srec is None:
            srec = {
                "raw_st": t.untyped_storage(),
                "st_k": st_k,
                "dtypes": set(),
                "elem_sizes": {},
            }
            seen_storages[so_key] = srec
        srec["dtypes"].add(t.dtype)
        srec["elem_sizes"][t.dtype] = max(1, int(t.element_size()))
        return so

    def _tensor_custom_attrs_sig(t: torch.Tensor) -> list[list[Any]]:
        if not _object_has_custom_instance_attrs_or_slots(t):
            return []
        return [
            [str(ak), _walk(av, False)]
            for ak, av in sorted(_iter_instance_attr_items(t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]

    def _hidden_base_cont_sig(t: torch.Tensor) -> dict[str, Any] | None:
        ob = t._base
        if ob is None:
            return None
        return {
            "shape": list(ob.shape),
            "dtype": dtype_canon if ob.is_floating_point() else str(ob.dtype),
            "stride": list(ob.stride()),
            "offset": int(ob.storage_offset()),
            "is_conj": bool(ob.is_conj()),
            "is_neg": bool(ob.is_neg()),
            "is_parameter": bool(type(ob) is nn.Parameter),
            "requires_grad": bool(ob.requires_grad),
            "has_grad": bool(ob.grad is not None),
            "grad": _walk(ob.grad, False) if ob.grad is not None else None,
            "storage_origin": _st_origin(ob),
            "custom_attrs": _tensor_custom_attrs_sig(ob),
        }

    def _container_custom_attrs_sig(c: Any) -> list[list[Any]]:
        is_exact = (type(c) in _EXACT_STD_DICT_CONTAINERS) if isinstance(c, dict) else (type(c) in _EXACT_STD_SEQ_CONTAINERS)
        if is_exact or not _object_has_custom_instance_attrs_or_slots(c):
            return []
        return [
            [str(ak), _walk(av, False)]
            for ak, av in sorted(_iter_instance_attr_items(c, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]

    def _walk(x: Any, is_root: bool) -> Any:
        if torch.is_tensor(x):
            oid = id(x)
            if oid in active:
                return {"t": "cycle_tensor", "obj_origin": _obj_origin(x, False)}
            if oid in walked:
                return {"t": "alias_ref", "obj_origin": _obj_origin(x, False)}
            active.add(oid)
            try:
                dt_norm = dtype_canon if x.is_floating_point() else str(x.dtype)
                eb_x = max(1, int(x.element_size()))
                nb_x = int(x.untyped_storage().nbytes())
                res_t = {
                    "t": "tensor",
                    "shape": list(x.shape),
                    "dtype": dt_norm,
                    "stride": list(x.stride()),
                    "offset": int(x.storage_offset()),
                    "storage_cap": (nb_x // eb_x) if x.is_floating_point() else [nb_x // eb_x, nb_x % eb_x],
                    "is_conj": bool(x.is_conj()),
                    "is_neg": bool(x.is_neg()),
                    "is_parameter": bool(type(x) is nn.Parameter),
                    "requires_grad": bool(x.requires_grad),
                    "has_grad": bool(x.grad is not None),
                    "grad": _walk(x.grad, False) if x.grad is not None else None,
                    "base_meta": _hidden_base_cont_sig(x),
                    "custom_attrs": _tensor_custom_attrs_sig(x),
                    "obj_origin": _obj_origin(x, False),
                    "storage_origin": _st_origin(x),
                }
            finally:
                active.discard(oid)
            walked.add(oid)
            return res_t
        if isinstance(x, (tuple, list, collections.deque, set, frozenset, dict)):
            oid = id(x)
            if oid in active:
                return {"t": "cycle", "obj_origin": _obj_origin(x, is_root)}
            if not is_root and oid in walked:
                return {"t": "alias_ref", "obj_origin": _obj_origin(x, False)}
            active.add(oid)
            try:
                if isinstance(x, tuple):
                    nt_f = _static_namedtuple_fields(type(x))
                    out_c: dict[str, Any] = {
                        "t": "namedtuple" if nt_f is not None else "tuple",
                        "cls": type(x).__qualname__,
                        "fields": list(nt_f) if nt_f is not None else [],
                        "obj_origin": _obj_origin(x, is_root),
                        "items": [_walk(v, False) for v in _static_seq_iter(x)],
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    if not is_root:
                        walked.add(oid)
                    return out_c
                if isinstance(x, list):
                    out_c = {
                        "t": "list",
                        "cls": type(x).__qualname__,
                        "obj_origin": _obj_origin(x, False),
                        "items": [_walk(v, False) for v in _static_seq_iter(x)],
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    walked.add(oid)
                    return out_c
                if isinstance(x, collections.deque):
                    out_c = {
                        "t": "deque",
                        "cls": type(x).__qualname__,
                        "maxlen": _static_deque_maxlen(x),
                        "obj_origin": _obj_origin(x, False),
                        "items": [_walk(v, False) for v in _static_seq_iter(x)],
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    walked.add(oid)
                    return out_c
                if isinstance(x, (set, frozenset)):
                    s_items = [_walk(v, False) for v in _static_seq_iter(x)]
                    s_items.sort(key=lambda it_s: json.dumps(it_s, sort_keys=True))
                    out_c = {
                        "t": "set" if isinstance(x, set) else "frozenset",
                        "cls": type(x).__qualname__,
                        "obj_origin": _obj_origin(x, False),
                        "items": s_items,
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    walked.add(oid)
                    return out_c
                out_d: dict[str, Any] = {
                    "t": "dict",
                    "cls": type(x).__qualname__,
                    "obj_origin": _obj_origin(x, False),
                }
                if isinstance(x, collections.defaultdict):
                    out_d["default_factory"] = _factory_signature(x.default_factory)
                out_d["items"] = [[_walk(k, False), _walk(v, False)] for k, v in _static_dict_items(x)]
                ca = _container_custom_attrs_sig(x)
                if ca:
                    out_d["custom_attrs"] = ca
                walked.add(oid)
                return out_d
            finally:
                active.discard(oid)
        if type(x) in (bool, int, str) or x is None:
            return {"t": type(x).__name__, "v": x}
        if type(x) is bytes:
            return {"t": "bytes", "v": x.hex()}
        if type(x) is bytearray:
            return {"t": "bytearray", "sha256": hashlib.sha256(bytes(x)).hexdigest(), "obj_origin": _obj_origin(x, False)}
        if type(x) is float:
            return {"t": "float", "v": repr(x)}
        if type(x) is complex:
            return {"t": "complex", "v": [repr(x.real), repr(x.imag)]}
        if type(x) in (torch.dtype, torch.device, torch.layout, torch.memory_format):
            return {"t": f"torch_{type(x).__name__}", "v": str(x)}
        np_mod_w = sys.modules.get("numpy")
        if np_mod_w is not None and type(x) is np_mod_w.ndarray:
            nd_base = None
            if x.base is not None and type(x.base) is np_mod_w.ndarray:
                oid_nd = id(x)
                active.add(oid_nd)
                try:
                    nd_base = _walk(x.base, False)
                finally:
                    active.discard(oid_nd)
            return {
                "t": "ndarray",
                "shape": list(x.shape),
                "dtype": str(x.dtype),
                "strides": [int(s) for s in x.strides],
                "writeable": bool(x.flags.writeable),
                "aligned": bool(x.flags.aligned),
                "c_contiguous": bool(x.flags.c_contiguous),
                "f_contiguous": bool(x.flags.f_contiguous),
                "is_view": bool(x.base is not None),
                "raw_sha256": (
                    None
                    if x.dtype.hasobject
                    else ("" if x.size == 0 else _ndarray_content_sha256(x, np_mod_w))
                ),
                "base_meta": nd_base,
                "obj_origin": _obj_origin(x, False),
            }
        if np_mod_w is not None and isinstance(x, np_mod_w.void) and getattr(x.dtype, "names", None):
            return {
                "t": "np_void",
                "dtype": str(x.dtype),
                "fields": [[str(fn_v), _walk(x[fn_v], False)] for fn_v in x.dtype.names],
                "attrs": [
                    [str(ak), _walk(av, False)]
                    for ak, av in sorted(_iter_instance_attr_items(x, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                ],
                "obj_origin": _obj_origin(x, False),
            }
        oid = id(x)
        if oid in active:
            return {"t": "cycle_other", "cls": type(x).__qualname__, "obj_origin": _obj_origin(x, False)}
        if oid in walked:
            return {"t": "alias_ref", "obj_origin": _obj_origin(x, False)}
        active.add(oid)
        try:
            attrs_w = [
                [str(ak), _walk(av, False)]
                for ak, av in sorted(_iter_instance_attr_items(x, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            ]
        finally:
            active.discard(oid)
        walked.add(oid)
        return {"t": type(x).__qualname__, "attrs": attrs_w, "obj_origin": _obj_origin(x, False)}

    post_tree_sig = _walk(after_obj, True)
    # Capture post-call state AND frozen values of EVERY caller-held original input tensor with unified DAG memo (O(N), kills R14 P1-09!)
    freeze_active: dict[int, int] = {}
    freeze_memo: dict[int, Any] = {}
    freeze_st_ids: dict[tuple[Any, ...], int] = {}
    freeze_base_ids: dict[int, int] = {}
    orig_tensor_sigs: list[dict[str, Any]] = []
    orig_tensor_frozen: list[Any] = []
    checked_st_hashes_cont: dict[tuple[Any, ...], tuple[int, str]] = {}
    for aid in sorted(orig_tensors.keys()):
        b_snap_t, orig_t = orig_tensors[aid]
        eb_ot = max(1, int(orig_t.element_size()))
        nb_ot = int(orig_t.untyped_storage().nbytes())
        orig_tensor_sigs.append(
            {
                "before_alias_id": aid,
                "shape": list(orig_t.shape),
                "dtype": dtype_canon if orig_t.is_floating_point() else str(orig_t.dtype),
                "stride": list(orig_t.stride()),
                "offset": int(orig_t.storage_offset()),
                "storage_cap": (nb_ot // eb_ot) if orig_t.is_floating_point() else [nb_ot // eb_ot, nb_ot % eb_ot],
                "is_conj": bool(orig_t.is_conj()),
                "is_neg": bool(orig_t.is_neg()),
                "is_parameter": bool(type(orig_t) is nn.Parameter),
                "requires_grad": bool(orig_t.requires_grad),
                "has_grad": bool(orig_t.grad is not None),
                "grad": _walk(orig_t.grad, False) if orig_t.grad is not None else None,
                "base_meta": _hidden_base_cont_sig(orig_t),
                "custom_attrs": _tensor_custom_attrs_sig(orig_t),
                "storage_origin": _st_origin(orig_t),
                "mutated_vs_before": _tensor_snapshot_mutated(
                    b_snap_t, orig_t, check_real_identity=True, _checked_st_hashes=checked_st_hashes_cont
                ),
            }
        )
        orig_tensor_frozen.append(_freeze_to_cpu(orig_t, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids))
        if orig_t.grad is not None:
            orig_tensor_frozen.append(_freeze_to_cpu(orig_t.grad, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids))
        if orig_t._base is not None and orig_t._base.grad is not None:
            orig_tensor_frozen.append(_freeze_to_cpu(orig_t._base.grad, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids))

    # Also capture post-call state AND frozen values of EVERY caller-held original mutable container/leaf (catches popped-then-mutated containers in O(N)! Kills R10 P1-03 & R15 P1-01!)
    orig_mutable_sigs: list[dict[str, Any]] = []
    orig_mutable_frozen: list[Any] = []
    mut_verified_clean: set[tuple[int, int]] = set()
    mut_subtree_memo: dict[tuple[int, int], bool] = {}
    _full_post_clean = not _input_mutated(
        before_snap,
        after_obj,
        check_real_identity=True,
        _checked_st_hashes=checked_st_hashes_cont,
        _verified_clean_subtrees=mut_verified_clean,
        _subtree_result_memo=mut_subtree_memo,
    )
    if _full_post_clean:
        for _chk_bs, _chk_m in orig_mutables.values():
            mut_verified_clean.add((id(_chk_bs), id(_chk_m)))
    for aid in sorted(orig_mutables.keys()):
        b_snap_m, orig_m = orig_mutables[aid]
        is_m_mut = False if (id(b_snap_m), id(orig_m)) in mut_verified_clean else _input_mutated(
            b_snap_m,
            orig_m,
            check_real_identity=True,
            _is_root=False,
            _checked_st_hashes=checked_st_hashes_cont,
            _verified_clean_subtrees=mut_verified_clean,
            _subtree_result_memo=mut_subtree_memo,
        )
        if not is_m_mut:
            mut_verified_clean.add((id(b_snap_m), id(orig_m)))
        orig_mutable_sigs.append(
            {
                "before_alias_id": aid,
                "post_state": _walk(orig_m, False),
                "mutated_vs_before": is_m_mut,
            }
        )
        orig_mutable_frozen.append(_freeze_to_cpu(orig_m, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids))

    # Capture FULL post-call storage content per unique `storage_origin` (INCLUDING original storages detached from tensors post-call! Kills R13 P0-01 & R14 P0-01/P0-05!).
    all_storage_recs: dict[tuple[Any, ...], tuple[dict[str, Any], bool]] = {}
    for so_key in sorted(seen_storages.keys()):
        if so_key[0] == "meta":
            continue
        all_storage_recs[so_key] = (seen_storages[so_key], False)
    for b_sid, b_srec in before_st_recs.items():
        d_key = ("retained", b_sid)
        if d_key not in all_storage_recs:
            all_storage_recs[d_key] = (b_srec, True)

    storage_sigs: list[dict[str, Any]] = []
    storage_frozen: list[Any] = []
    keep_full_v: list[torch.Tensor] = []
    for so_key in sorted(all_storage_recs.keys()):
        srec, is_detached = all_storage_recs[so_key]
        raw_st = srec["raw_st"]
        st_k = srec["st_k"]
        st_pair = checked_st_hashes_cont.get(st_k)
        if st_pair is None:
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            checked_st_hashes_cont[st_k] = st_pair
        nb_s, sha_s = st_pair
        b_st_pair = before_st_info.get(st_k) if so_key[0] == "retained" else None
        st_mutated = (so_key[0] == "new") or (b_st_pair is None) or (nb_s != b_st_pair[0]) or (sha_s != b_st_pair[1])
        dtypes_s = sorted(srec["dtypes"], key=lambda dt: str(dt))
        if len(dtypes_s) == 1:
            dt_s = dtypes_s[0]
            eb_s = srec["elem_sizes"][dt_s]
            if nb_s % eb_s == 0:
                n_el_s = nb_s // eb_s
                storage_sigs.append(
                    {
                        "storage_origin": list(so_key),
                        "attachment": "detached" if is_detached else "attached",
                        "storage_mutated": bool(st_mutated),
                        "mode": "typed_full_storage",
                        "n_elem": int(n_el_s),
                        "dtype": dtype_canon if dt_s.is_floating_point else str(dt_s),
                        "raw_sha256": sha_s,
                    }
                )
                if st_mutated:
                    full_v = torch.empty(0, dtype=dt_s, device=raw_st.device).set_(raw_st, 0, (n_el_s,), (1,)).detach()
                    keep_full_v.append(full_v)
                    storage_frozen.append(_freeze_to_cpu(full_v, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids))
                continue
        if not st_mutated:
            storage_sigs.append(
                {
                    "storage_origin": list(so_key),
                    "attachment": "detached" if is_detached else "attached",
                    "storage_mutated": False,
                    "mode": "unmutated_raw",
                }
            )
        else:
            storage_sigs.append(
                {
                    "storage_origin": list(so_key),
                    "attachment": "detached" if is_detached else "attached",
                    "storage_mutated": True,
                    "mode": "raw_bytes",
                    "nbytes": int(nb_s),
                    "raw_sha256": sha_s,
                }
            )

    continuity_sig = {
        "post_tree": post_tree_sig,
        "orig_tensors": orig_tensor_sigs,
        "orig_mutables": orig_mutable_sigs,
        "storages": storage_sigs,
    }
    nd_base_frozen: list[Any] = []
    nd_base_seen_ids: set[int] = set()
    for x_nd in _collect_all_reachable_ndarrays((after_obj, [ot for _, ot in orig_tensors.values()], [om for _, om in orig_mutables.values()])):
        b_cur = getattr(x_nd, "base", None)
        b_cyc: set[int] = {id(x_nd)}
        while b_cur is not None and id(b_cur) not in b_cyc:
            b_cyc.add(id(b_cur))
            if type(b_cur) is np_mod_cont.ndarray if (np_mod_cont := sys.modules.get("numpy")) is not None else False:
                if id(b_cur) not in nd_base_seen_ids:
                    nd_base_seen_ids.add(id(b_cur))
                    nd_base_frozen.append(_freeze_to_cpu(b_cur, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids))
            b_cur = getattr(b_cur, "base", None)

    frozen_bundle = (
        _freeze_to_cpu(after_obj, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids),
        tuple(orig_tensor_frozen),
        tuple(orig_mutable_frozen),
        tuple(storage_frozen),
        tuple(nd_base_frozen),
    )
    freeze_memo.clear()
    freeze_active.clear()
    freeze_st_ids.clear()
    freeze_base_ids.clear()
    keep_full_v.clear()
    # Break nested-closure reference cycles holding live `UntypedStorage` / `Tensor` / mutable refs so compact refcount/weakref auditing frees immediately without waiting for cyclic GC!
    seen_storages.clear()
    orig_tensors.clear()
    orig_mutables.clear()
    before_obj_map.clear()
    before_st_map.clear()
    return continuity_sig, frozen_bundle


class _FrozenTensor:
    """CPU-frozen snapshot of a tensor retaining original device, storage/base alias IDs, layout, requires_grad, Parameter type, custom attrs, and per-call input origin IDs."""

    __slots__ = (
        "tensor",
        "orig_device",
        "custom_attrs",
        "orig_storage_alias_id",
        "orig_base_group_id",
        "orig_stride",
        "orig_offset",
        "orig_element_size",
        "orig_is_view",
        "orig_is_conj",
        "orig_is_neg",
        "orig_is_parameter",
        "orig_requires_grad",
        "orig_grad",
        "orig_input_obj_id",
        "orig_input_st_id",
        "orig_input_base_id",
        "orig_input_st_anchor_offset",
        "post_input_alias",
    )

    def __init__(
        self,
        tensor: torch.Tensor,
        orig_device: str,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        *,
        orig_storage_alias_id: Any = None,
        orig_base_group_id: Any = None,
        orig_stride: tuple[int, ...] | None = None,
        orig_offset: int | None = None,
        orig_element_size: int = 1,
        orig_is_view: bool = False,
        orig_is_conj: bool = False,
        orig_is_neg: bool = False,
        orig_is_parameter: bool = False,
        orig_requires_grad: bool = False,
        orig_grad: Any = None,
        orig_input_obj_id: Any = None,
        orig_input_st_id: Any = None,
        orig_input_base_id: Any = None,
        orig_input_st_anchor_offset: int | None = None,
        post_input_alias: Any = None,
    ) -> None:
        self.tensor = tensor
        self.orig_device = orig_device
        self.custom_attrs = custom_attrs
        self.orig_storage_alias_id = orig_storage_alias_id
        self.orig_base_group_id = orig_base_group_id
        self.orig_stride = orig_stride if orig_stride is not None else tuple(tensor.stride())
        self.orig_offset = orig_offset if orig_offset is not None else int(tensor.storage_offset())
        self.orig_element_size = max(1, int(orig_element_size))
        self.orig_is_view = orig_is_view
        self.orig_is_conj = orig_is_conj
        self.orig_is_neg = orig_is_neg
        self.orig_is_parameter = orig_is_parameter
        self.orig_requires_grad = orig_requires_grad
        self.orig_grad = orig_grad
        self.orig_input_obj_id = orig_input_obj_id
        self.orig_input_st_id = orig_input_st_id
        self.orig_input_base_id = orig_input_base_id
        self.orig_input_st_anchor_offset = orig_input_st_anchor_offset
        self.post_input_alias = post_input_alias


class _FrozenCustomObj:
    """CPU-frozen structural snapshot of a custom Python object preserving class, recursive frozen attrs/slots, and fail-closed custom-__eq__ verification (kills R11 P0-03/P1-06 & R12 P0-09!)."""

    __slots__ = ("cls", "has_custom_eq", "attrs", "val_copy", "unverified_custom_eq", "orig_input_obj_id", "post_input_alias")

    def __init__(
        self,
        cls: type,
        has_custom_eq: bool,
        attrs: tuple[tuple[str, Any], ...],
        val_copy: Any = None,
        unverified_custom_eq: bool = False,
        orig_input_obj_id: Any = None,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.has_custom_eq = has_custom_eq
        self.attrs = attrs
        self.val_copy = val_copy
        self.unverified_custom_eq = unverified_custom_eq
        self.orig_input_obj_id = orig_input_obj_id
        self.post_input_alias = post_input_alias


class _FrozenCycle:
    """CPU-frozen marker for a structural cycle in `_freeze_to_cpu` so cycle edges never count as tuple/int numeric leaves (kills R20 P1-05!)."""

    __slots__ = ("kind", "depth_idx")

    def __init__(self, kind: str, depth_idx: int) -> None:
        self.kind = kind
        self.depth_idx = depth_idx


class _FrozenContainer:
    """Preserves exact container class, NamedTuple fields, OrderedDict order, defaultdict factory, dict key types, input alias origin, AND non-exact subclass custom Python attrs on CPU freeze (kills R12 P0-08 & R18 P0-03!)."""

    __slots__ = ("cls", "kind", "fields", "items", "default_factory", "custom_attrs", "orig_input_obj_id", "post_input_alias")

    def __init__(
        self,
        cls: type,
        kind: str,
        items: Any,
        fields: tuple[str, ...] | None = None,
        default_factory: Any = None,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        orig_input_obj_id: Any = None,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.kind = kind
        self.items = items
        self.fields = fields
        self.default_factory = default_factory
        self.custom_attrs = custom_attrs
        self.orig_input_obj_id = orig_input_obj_id
        self.post_input_alias = post_input_alias


class _FrozenScalarSubclass:
    """CPU-frozen snapshot of a Python/NumPy scalar subclass (e.g. `TaggedInt(int)`, `TaggedFloat(np.float64)`) preserving exact class, underlying primitive value, custom `__eq__`, and recursive instance attrs/slots (kills R13 P1-13 & R21 P1-15!)."""

    __slots__ = ("cls", "base_kind", "base_val", "attrs", "has_custom_eq", "val_copy", "unverified_custom_eq", "post_input_alias")

    def __init__(
        self,
        cls: type,
        base_kind: str,
        base_val: Any,
        attrs: tuple[tuple[str, Any], ...],
        has_custom_eq: bool = False,
        val_copy: Any = None,
        unverified_custom_eq: bool = False,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.base_kind = base_kind
        self.base_val = base_val
        self.attrs = attrs
        self.has_custom_eq = has_custom_eq
        self.val_copy = val_copy
        self.unverified_custom_eq = unverified_custom_eq
        self.post_input_alias = post_input_alias


_MASKED_ARRAY_INTERNAL_ATTRS = frozenset(
    {
        "_data",
        "_mask",
        "_fill_value",
        "_sharedmask",
        "_hardmask",
        "_baseclass",
        "_optinfo",
        "_isfield",
        "_basedict",
    }
)


class _FrozenNdarraySubclass:
    """CPU-frozen snapshot of a NumPy `ndarray` subclass (including `np.ma.MaskedArray`) preserving exact class, mask/fill_value/hardmask semantics, custom `__eq__` guard, and frozen custom attrs (kills R13 P1-05!)."""

    __slots__ = (
        "cls",
        "is_masked",
        "data",
        "mask",
        "fill_value",
        "hardmask",
        "optinfo",
        "custom_attrs",
        "unverified_custom_eq",
        "orig_input_obj_id",
        "frozen_nd",
        "post_input_alias",
    )

    def __init__(
        self,
        cls: type,
        is_masked: bool,
        data: Any,
        mask: Any = None,
        fill_value: Any = None,
        hardmask: bool = False,
        optinfo: Any = None,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        unverified_custom_eq: bool = False,
        orig_input_obj_id: Any = None,
        frozen_nd: Any = None,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.is_masked = is_masked
        self.data = data
        self.mask = mask
        self.fill_value = fill_value
        self.hardmask = hardmask
        self.optinfo = optinfo
        self.custom_attrs = custom_attrs
        self.unverified_custom_eq = unverified_custom_eq
        self.orig_input_obj_id = orig_input_obj_id
        self.frozen_nd = frozen_nd
        self.post_input_alias = post_input_alias


class _FrozenNdarray:
    """CPU-frozen snapshot of an exact `numpy.ndarray` preserving layout, orig object/storage/base alias IDs, relative byte/element offsets, and per-call input origins."""

    __slots__ = (
        "array",
        "orig_storage_alias_id",
        "orig_base_group_id",
        "orig_strides",
        "orig_itemsize",
        "orig_rel_byte_offset",
        "orig_is_view",
        "orig_writeable",
        "orig_aligned",
        "orig_input_obj_id",
        "orig_input_st_id",
        "orig_input_base_id",
        "orig_input_st_anchor_offset",
        "post_input_alias",
    )

    def __init__(
        self,
        array: Any,
        *,
        orig_storage_alias_id: int,
        orig_base_group_id: int,
        orig_strides: tuple[int, ...],
        orig_itemsize: int,
        orig_rel_byte_offset: int,
        orig_is_view: bool,
        orig_writeable: bool,
        orig_aligned: bool,
        orig_input_obj_id: int | None = None,
        orig_input_st_id: int | None = None,
        orig_input_base_id: int | None = None,
        orig_input_st_anchor_offset: int | None = None,
        post_input_alias: Any = None,
    ) -> None:
        self.array = array
        self.orig_storage_alias_id = orig_storage_alias_id
        self.orig_base_group_id = orig_base_group_id
        self.orig_strides = orig_strides
        self.orig_itemsize = orig_itemsize
        self.orig_rel_byte_offset = orig_rel_byte_offset
        self.orig_is_view = orig_is_view
        self.orig_writeable = orig_writeable
        self.orig_aligned = orig_aligned
        self.orig_input_obj_id = orig_input_obj_id
        self.orig_input_st_id = orig_input_st_id
        self.orig_input_base_id = orig_input_base_id
        self.orig_input_st_anchor_offset = orig_input_st_anchor_offset
        self.post_input_alias = post_input_alias


def _extract_scalar_subclass_base(obj: Any) -> tuple[str, type, Any]:
    """Extract raw builtin C-slot payload from a Python scalar subclass bypassing overridden `__int__`/`__float__`/`__complex__`/`__str__`/`__bytes__` (kills R14 P0-06!)."""
    if isinstance(obj, int):
        return "int", int, int.__int__(obj)
    if isinstance(obj, float):
        return "float", float, float.__float__(obj)
    if isinstance(obj, complex):
        return "complex", complex, complex.__complex__(obj)
    if isinstance(obj, str):
        return "str", str, str.__str__(obj)
    return "bytes", bytes, bytes.__bytes__(obj)


def _typed_key_merkle_digest(k: Any, memo: dict[int, str], active: set[int]) -> str:
    """Compute an O(nodes) collision-resistant SHA-256 structural digest for hashable key DAGs preserving exact types & scalar-subclass attrs (kills R13 P1-08!)."""
    cls = type(k)
    if cls is type(None):
        return "none"
    if cls is bool:
        return f"bool:{int(k)}"
    if cls is int:
        return f"int:{k}"
    if cls is str:
        return "str:" + hashlib.sha256(k.encode("utf-8", errors="surrogatepass")).hexdigest()
    if cls is bytes:
        return "bytes:" + hashlib.sha256(k).hexdigest()
    if cls is float:
        return "float:" + struct.pack("!d", k).hex()
    if cls is complex:
        return "complex:" + struct.pack("!dd", k.real, k.imag).hex()
    if cls in (torch.dtype, torch.device, torch.layout, torch.memory_format):
        return f"torch:{cls.__name__}:{k}"
    oid = id(k)
    if oid in memo:
        return memo[oid]
    if oid in active:
        return f"cycle:{cls.__module__}.{cls.__qualname__}"
    active.add(oid)
    try:
        h = hashlib.sha256()
        h.update(f"{cls.__module__}.{cls.__qualname__}".encode("utf-8"))
        if isinstance(k, tuple):
            flds = _static_namedtuple_fields(cls)
            h.update(b"\x01tuple\x00")
            h.update(repr(flds).encode("utf-8"))
            for x in _static_seq_iter(k):
                h.update(b"\x1f")
                h.update(_typed_key_merkle_digest(x, memo, active).encode("utf-8"))
            if cls is not tuple and _object_has_custom_instance_attrs_or_slots(k):
                h.update(b"\x02attrs")
                for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        elif isinstance(k, frozenset):
            h.update(b"\x01frozenset\x00")
            child_hs = sorted(_typed_key_merkle_digest(x, memo, active) for x in _static_seq_iter(k))
            for ch in child_hs:
                h.update(b"\x1f")
                h.update(ch.encode("utf-8"))
            if cls is not frozenset and _object_has_custom_instance_attrs_or_slots(k):
                h.update(b"\x02attrs")
                for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        elif isinstance(k, (int, float, complex, str, bytes)):
            # Non-exact scalar subclass: hash base C-slot payload (bypassing overridden `__int__` etc.) AND all custom instance attrs!
            _, _, base_v = _extract_scalar_subclass_base(k)
            h.update(b"\x01scalar_sub\x00")
            h.update(_typed_key_merkle_digest(base_v, memo, active).encode("utf-8"))
            for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                h.update(b"\x1e")
                h.update(str(ak).encode("utf-8"))
                h.update(b"=")
                h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        elif (np_mod_md := sys.modules.get("numpy")) is not None and isinstance(k, np_mod_md.generic):
            h.update(b"\x01np_scalar\x00")
            h.update(str(k.dtype).encode("utf-8"))
            if k.dtype.hasobject:
                for el_np in _iter_numpy_object_elements(k):
                    h.update(b"\x1f")
                    h.update(_typed_key_merkle_digest(el_np, memo, active).encode("utf-8"))
            else:
                h.update(b"\x1f")
                h.update(k.tobytes())
            if _object_has_custom_instance_attrs_or_slots(k):
                h.update(b"\x02attrs")
                for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        else:
            h.update(b"\x01other\x00")
            h.update(repr(k).encode("utf-8", errors="surrogatepass"))
            if _object_has_custom_instance_attrs_or_slots(k):
                for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        dig = h.hexdigest()
    finally:
        active.discard(oid)
    memo[oid] = dig
    return dig


def _collect_np_dtype_witnesses(
    np_dt: Any,
    ps_out: set[tuple[Any, ...]],
    _seen: set[int] | None = None,
    _safe_memo: set[int] | None = None,
) -> None:
    """Recursively collect scalar NumPy dtype precision witnesses including structured fields and subdtypes with cycle/DAG guards (kills R15 P1-06 & R19 P1-05!)."""
    dt_id = id(np_dt)
    safe_memo = _safe_memo if _safe_memo is not None else set()
    seen = _seen if _seen is not None else set()
    if dt_id in safe_memo or dt_id in seen:
        return
    seen.add(dt_id)
    try:
        subdt = getattr(np_dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            _collect_np_dtype_witnesses(base_sub, ps_out, seen, safe_memo)
        fields = getattr(np_dt, "fields", None)
        if fields:
            for _fn, finfo in fields.items():
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                _collect_np_dtype_witnesses(fdt, ps_out, seen, safe_memo)
            safe_memo.add(dt_id)
            return
        ps_out.add(("np", str(np_dt), str(getattr(np_dt, "kind", "")), int(getattr(np_dt, "itemsize", 0) or 0)))
        safe_memo.add(dt_id)
    finally:
        seen.discard(dt_id)


def _collect_key_leaf_witnesses(
    k: Any,
    memo: dict[int, tuple[tuple[tuple[Any, ...], ...], tuple[str, ...]]] | None = None,
    active: set[int] | None = None,
) -> tuple[tuple[tuple[Any, ...], ...], tuple[str, ...]]:
    """Collect O(nodes) canonical precision and device witnesses across hashable key DAGs including nested containers & structured NumPy dtypes (kills R14 P1-07 & R15 P1-06/P1-07!)."""
    m = memo if memo is not None else {}
    act = active if active is not None else set()
    if _is_exact_immutable_scalar(k):
        return (), ()
    oid = id(k)
    if oid in m:
        return m[oid]
    if oid in act:
        return (), ()
    act.add(oid)
    np_mod = sys.modules.get("numpy")
    ps_out: set[tuple[Any, ...]] = set()
    ds_out: set[str] = set()
    try:
        if torch.is_tensor(k):
            ps_out.add(("torch", str(k.dtype)))
            ds_out.add(str(k.device))
            if k.grad is not None:
                cg_p, cg_d = _collect_key_leaf_witnesses(k.grad, m, act)
                ps_out.update(cg_p)
                ds_out.update(cg_d)
            if _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp, cd = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp)
                    ds_out.update(cd)
        elif np_mod is not None and isinstance(k, (np_mod.ndarray, np_mod.generic)):
            _collect_np_dtype_witnesses(k.dtype, ps_out)
            if k.dtype.hasobject:
                for el_np in _iter_numpy_object_elements(k):
                    cp_n, cd_n = _collect_key_leaf_witnesses(el_np, m, act)
                    ps_out.update(cp_n)
                    ds_out.update(cd_n)
            if _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp_a, cd_a = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp_a)
                    ds_out.update(cd_a)
        elif isinstance(k, (tuple, list, collections.deque, set, frozenset)):
            for x in _static_seq_iter(k):
                cp, cd = _collect_key_leaf_witnesses(x, m, act)
                ps_out.update(cp)
                ds_out.update(cd)
            is_exact_seq = type(k) in _EXACT_STD_SEQ_CONTAINERS
            if (not is_exact_seq) and _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp, cd = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp)
                    ds_out.update(cd)
        elif isinstance(k, dict):
            for dk_i, dv_i in _static_dict_items(k):
                cp_k, cd_k = _collect_key_leaf_witnesses(dk_i, m, act)
                cp_v, cd_v = _collect_key_leaf_witnesses(dv_i, m, act)
                ps_out.update(cp_k)
                ps_out.update(cp_v)
                ds_out.update(cd_k)
                ds_out.update(cd_v)
            if (type(k) not in _EXACT_STD_DICT_CONTAINERS) and _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp, cd = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp)
                    ds_out.update(cd)
        elif _object_has_custom_instance_attrs_or_slots(k):
            for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                cp, cd = _collect_key_leaf_witnesses(av, m, act)
                ps_out.update(cp)
                ds_out.update(cd)
    finally:
        act.discard(oid)
    res_w = (tuple(sorted(ps_out)), tuple(sorted(ds_out)))
    m[oid] = res_w
    return res_w


def _typed_key(k: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively tag hashable key components with exact types & precision/device witnesses in O(nodes) (kills R9 P1-12, R13 P1-08/P1-13 & R14 P1-07!)."""
    cls = type(k)
    if cls in (type(None), bool, int, str, bytes):
        return (cls, k)
    if cls is float:
        return (float, struct.pack("!d", k))
    if cls is complex:
        return (complex, struct.pack("!dd", k.real, k.imag))
    if cls in (torch.dtype, torch.device, torch.layout, torch.memory_format):
        return (cls, str(k))
    np_mod_tk = sys.modules.get("numpy")
    if np_mod_tk is not None and isinstance(k, np_mod_tk.generic):
        if k.dtype.hasobject:
            p_w_np, d_w_np = _collect_key_leaf_witnesses(k)
            return ("_tk_np_scalar", cls, str(k.dtype), _typed_key_merkle_digest(k, {}, set()), (), p_w_np, d_w_np)
        ca_np = ()
        if _object_has_custom_instance_attrs_or_slots(k):
            memo_d_np: dict[int, str] = {}
            ca_np = tuple(
                (str(ak), _typed_key_merkle_digest(av, memo_d_np, set()))
                for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            )
        p_w_np, d_w_np = _collect_key_leaf_witnesses(k)
        return ("_tk_np_scalar", cls, str(k.dtype), k.tobytes(), ca_np, p_w_np, d_w_np)
    if isinstance(k, (tuple, frozenset)):
        # O(nodes) Merkle digest + precision/device witness preservation!
        memo_d: dict[int, str] = {}
        dig = _typed_key_merkle_digest(k, memo_d, set())
        p_w, d_w = _collect_key_leaf_witnesses(k)
        return ("_tk_merkle", cls, _static_namedtuple_fields(cls) if isinstance(k, tuple) else None, dig, p_w, d_w)
    if isinstance(k, (int, float, complex, str, bytes)):
        memo_d = {}
        dig = _typed_key_merkle_digest(k, memo_d, set())
        p_w, d_w = _collect_key_leaf_witnesses(k)
        return ("_tk_scalar_sub", cls, dig, p_w, d_w)
    if _object_has_custom_instance_attrs_or_slots(k):
        memo_d = {}
        attrs_dig = tuple(
            (str(ak), _typed_key_merkle_digest(av, memo_d, set()))
            for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        )
        p_w, d_w = _collect_key_leaf_witnesses(k)
        return ("_tk_obj", cls, copy.deepcopy(k), attrs_dig, p_w, d_w)
    return (cls, copy.deepcopy(k))


def _typed_key_sort_key(tk: Any) -> str:
    return repr(tk)


def _numpy_storage_and_offset(arr: Any, oid: int) -> tuple[tuple[Any, ...], tuple[Any, ...], int, int]:
    """Return `(st_key, base_key, rel_byte_offset, itemsize)` for an exact `np.ndarray`."""
    np_mod = sys.modules.get("numpy")
    root_np = arr
    seen_nb: set[int] = {oid}
    while getattr(root_np, "base", None) is not None:
        nxt_b = root_np.base
        if id(nxt_b) in seen_nb:
            break
        seen_nb.add(id(nxt_b))
        root_np = nxt_b
    item_sz = max(1, int(arr.dtype.itemsize))
    arr_ptr = int(arr.__array_interface__["data"][0])
    if torch.is_tensor(root_np):
        st_k: tuple[Any, ...] = (
            _storage_identity_key(root_np) if root_np.device.type != "meta" else _meta_storage_identity_key(root_np)
        ) or ("torch_fallback", id(root_np))
        b_root = root_np._base if root_np._base is not None else root_np
        base_k: tuple[Any, ...] = ("tensor_base", id(b_root))
        try:
            root_ptr = int(root_np.untyped_storage().data_ptr())
            rel_off = arr_ptr - root_ptr if root_ptr else 0
        except Exception:
            rel_off = 0
        return st_k, base_k, rel_off, item_sz
    if np_mod is not None and isinstance(root_np, np_mod.ndarray):
        st_k = ("np_root", id(root_np))
        base_k = ("np_root", id(root_np))
        try:
            _bb_fn = getattr(np_mod, "byte_bounds", None)
            if _bb_fn is None:
                _bb_fn = getattr(getattr(getattr(np_mod, "lib", None), "array_utils", None), "byte_bounds", None)
            if _bb_fn is not None:
                root_lo = int(_bb_fn(root_np)[0]) if root_np.size > 0 else int(root_np.__array_interface__["data"][0])
            else:
                root_lo = int(root_np.__array_interface__["data"][0])
                if root_np.size > 0 and any(s < 0 for s in root_np.strides):
                    root_lo += sum((d - 1) * st for d, st in zip(root_np.shape, root_np.strides) if d > 1 and st < 0)
            rel_off = arr_ptr - root_lo
        except Exception:
            rel_off = 0
        return st_k, base_k, rel_off, item_sz
    st_k = ("np_buf", id(root_np))
    base_k = ("np_buf", id(root_np))
    rel_off = 0
    if np_mod is not None:
        try:
            root_ptr = int(np_mod.frombuffer(root_np, dtype=np_mod.uint8).__array_interface__["data"][0])
            if root_ptr:
                rel_off = arr_ptr - root_ptr
        except Exception:
            rel_off = 0
    return st_k, base_k, rel_off, item_sz


def _capture_input_origin_map(in_pair: Any) -> dict[str, Any]:
    """Capture canonical per-call object, storage, base, and byte-anchor origins BEFORE invocation (kills R16 P0-01 & R17 P0-02/P0-03!)."""
    t_obj: dict[int, int] = {}
    t_st: dict[tuple[Any, ...], tuple[int, int]] = {}
    t_base: dict[int, int] = {}
    n_obj: dict[int, int] = {}
    n_st: dict[tuple[Any, ...], tuple[int, int]] = {}
    n_base: dict[tuple[Any, ...], int] = {}
    mut_obj: dict[int, int] = {}
    seen: set[int] = set()
    np_mod = sys.modules.get("numpy")

    def _walk_in(v: Any, is_root: bool = False) -> None:
        if _is_exact_immutable_scalar(v) or isinstance(v, (type, types.ModuleType)):
            return
        oid = id(v)
        if oid in seen:
            return
        seen.add(oid)
        if torch.is_tensor(v):
            t_obj[oid] = len(t_obj)
            st_k = (_storage_identity_key(v) if v.device.type != "meta" else _meta_storage_identity_key(v)) or ("fallback", oid, str(v.device))
            if st_k not in t_st:
                t_st[st_k] = (len(t_st), int(v.storage_offset()) * max(1, int(v.element_size())))
            br = v._base if v._base is not None else v
            bid = id(br)
            if bid not in t_base:
                t_base[bid] = len(t_base)
            if _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_in(av)
            if v.grad is not None:
                _walk_in(v.grad)
            return
        if np_mod is not None and isinstance(v, np_mod.ndarray):
            if type(v) is np_mod.ndarray:
                n_obj[oid] = len(n_obj)
                st_k_n, base_k_n, rel_off_n, _ = _numpy_storage_and_offset(v, oid)
                if isinstance(base_k_n, tuple) and len(base_k_n) == 2 and base_k_n[0] == "tensor_base":
                    if st_k_n not in t_st:
                        t_st[st_k_n] = (len(t_st), rel_off_n)
                    if base_k_n[1] not in t_base:
                        t_base[base_k_n[1]] = len(t_base)
                else:
                    if st_k_n not in n_st:
                        n_st[st_k_n] = (len(n_st), rel_off_n)
                    if base_k_n not in n_base:
                        n_base[base_k_n] = len(n_base)
            else:
                mut_obj[oid] = len(mut_obj)
                st_k_n, base_k_n, rel_off_n, _ = _numpy_storage_and_offset(v, oid)
                if isinstance(base_k_n, tuple) and len(base_k_n) == 2 and base_k_n[0] == "tensor_base":
                    if st_k_n not in t_st:
                        t_st[st_k_n] = (len(t_st), rel_off_n)
                    if base_k_n[1] not in t_base:
                        t_base[base_k_n[1]] = len(t_base)
                else:
                    if st_k_n not in n_st:
                        n_st[st_k_n] = (len(n_st), rel_off_n)
                    if base_k_n not in n_base:
                        n_base[base_k_n] = len(n_base)
                if _object_has_custom_instance_attrs_or_slots(v):
                    for ak, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                        if str(ak) not in _MASKED_ARRAY_INTERNAL_ATTRS:
                            _walk_in(av)
            return
        if isinstance(v, bytearray):
            mut_obj[oid] = len(mut_obj)
            return
        if isinstance(v, (tuple, list, collections.deque)):
            if (not is_root) and (isinstance(v, (list, collections.deque)) or (type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v))):
                mut_obj[oid] = len(mut_obj)
            for it in _static_seq_iter(v):
                _walk_in(it)
            if type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_in(av)
            return
        if isinstance(v, (set, frozenset)):
            if isinstance(v, set) or (type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v)):
                mut_obj[oid] = len(mut_obj)
            elems = list(_static_seq_iter(v))
            if not any(_contains_tensor(el) for el in elems):
                elems.sort(key=lambda x: _canonical_set_member_sort_key(x))
                for el in elems:
                    _walk_in(el)
            if type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_in(av)
            return
        if isinstance(v, dict):
            mut_obj[oid] = len(mut_obj)
            for dk_i, dv_i in _static_dict_items(v):
                _walk_in(dk_i)
                _walk_in(dv_i)
            if type(v) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_in(av)
            return
        if _has_inspectable_python_state(v):
            mut_obj[oid] = len(mut_obj)
            for _, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _walk_in(av)

    _walk_in(in_pair, is_root=True)
    return {
        "tensor_obj": t_obj,
        "tensor_st": t_st,
        "tensor_base": t_base,
        "np_obj": n_obj,
        "np_st": n_st,
        "np_base": n_base,
        "mut_obj": mut_obj,
    }


def _is_exact_np_scalar(obj: Any, np_mod: Any) -> bool:
    cls = type(obj)
    if _object_has_custom_instance_attrs_or_slots(obj):
        return False
    return bool(getattr(cls, "__module__", "") == "numpy" or cls in set(getattr(np_mod, "sctypeDict", {}).values()))


def _unify_phys_recs(phys_recs: list[tuple[Any, str, int, int]]) -> None:
    if len(phys_recs) < 2:
        return
    by_dev_p: dict[str, list[tuple[int, int, Any]]] = {}
    for _nd_p, _dev_p, _s_p, _e_p in phys_recs:
        by_dev_p.setdefault(_dev_p, []).append((_s_p, _e_p, _nd_p))
    phys_cid = 0
    for _dev_list in by_dev_p.values():
        _dev_list.sort(key=lambda it: (it[0], it[1]))
        comp: list[Any] = []
        comp_end = -1
        for _s_p, _e_p, _nd_p in _dev_list:
            if not comp or _s_p < comp_end:
                comp.append(_nd_p)
                if _e_p > comp_end:
                    comp_end = _e_p
            else:
                if len({(type(x).__name__, x.orig_storage_alias_id) for x in comp}) >= 2:
                    c_st_k = ("phys", phys_cid)
                    c_bg_k = ("phys_bg", phys_cid)
                    phys_cid += 1
                    for _cx in comp:
                        _cx.orig_storage_alias_id = c_st_k
                        _cx.orig_base_group_id = c_bg_k
                comp = [_nd_p]
                comp_end = _e_p
        if len({(type(x).__name__, x.orig_storage_alias_id) for x in comp}) >= 2:
            c_st_k = ("phys", phys_cid)
            c_bg_k = ("phys_bg", phys_cid)
            phys_cid += 1
            for _cx in comp:
                _cx.orig_storage_alias_id = c_st_k
                _cx.orig_base_group_id = c_bg_k


def _freeze_to_cpu(
    obj: Any,
    _active: dict[int, int] | None = None,
    _memo: dict[int, Any] | None = None,
    _st_ids: dict[tuple[Any, ...], int] | None = None,
    _base_ids: dict[Any, int] | None = None,
    _in_origins: dict[str, Any] | None = None,
    _np_base_memo: dict[int, Any] | None = None,
    _post_in_origins: dict[str, Any] | None = None,
) -> Any:
    """Immediately snapshot output/input-side-effect tree onto CPU in O(nodes) preserving per-leaf devices, storage/base alias IDs, pre/post input origins, ndarray/container/scalar subclasses, and recursive key types."""
    if isinstance(obj, (_FrozenTensor, _FrozenCustomObj, _FrozenContainer, _FrozenScalarSubclass, _FrozenNdarraySubclass, _FrozenNdarray, _FrozenBytearray)):
        return obj
    if _is_exact_immutable_scalar(obj):
        return obj
    is_root_call = _active is None and _memo is None and _st_ids is None and _base_ids is None
    active = _active if _active is not None else {}
    memo = _memo if _memo is not None else {}
    st_ids = _st_ids if _st_ids is not None else {}
    base_ids = _base_ids if _base_ids is not None else {}
    np_base_memo = _np_base_memo if _np_base_memo is not None else {}
    phys_recs: list[tuple[Any, str, int, int]] = memo.setdefault("_phys_recs", [])
    if is_root_call:
        root_res = _freeze_to_cpu(obj, active, memo, st_ids, base_ids, _in_origins, np_base_memo, _post_in_origins)
        _unify_phys_recs(phys_recs)
        return root_res
    mut_map = (_in_origins.get("mut_obj") if _in_origins else None) or {}
    post_mut_map = (_post_in_origins.get("mut_obj") if _post_in_origins else None) or {}
    oid = id(obj)
    in_mut_oid = ("m", mut_map[oid]) if oid in mut_map else None
    post_mut_alias = (("m", post_mut_map[oid]), None, None, None) if oid in post_mut_map else None
    if oid in memo:
        return memo[oid]

    def _rec(sub: Any) -> Any:
        return _freeze_to_cpu(sub, active, memo, st_ids, base_ids, _in_origins, np_base_memo, _post_in_origins)

    def _freeze_sub_cattrs(container: Any, is_dict: bool) -> tuple[tuple[str, Any], ...]:
        is_exact = (type(container) in _EXACT_STD_DICT_CONTAINERS) if is_dict else (type(container) in _EXACT_STD_SEQ_CONTAINERS)
        if is_exact or not _object_has_custom_instance_attrs_or_slots(container):
            return ()
        return tuple(
            (str(ak), _rec(av))
            for ak, av in sorted(_iter_instance_attr_items(container, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        )

    if torch.is_tensor(obj):
        if oid in active:
            return _FrozenCycle("tensor", active[oid])
        c_attrs: tuple[tuple[str, Any], ...] = ()
        grad_f: Any = None
        if _object_has_custom_instance_attrs_or_slots(obj) or obj.grad is not None:
            active[oid] = len(active)
            try:
                if _object_has_custom_instance_attrs_or_slots(obj):
                    c_attrs = tuple(
                        (str(ak), _rec(av))
                        for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    )
                if obj.grad is not None:
                    grad_f = _rec(obj.grad)
            finally:
                active.pop(oid, None)
        st_k_o = (_storage_identity_key(obj) if obj.device.type != "meta" else _meta_storage_identity_key(obj)) or ("fallback", oid, str(obj.device))
        if st_k_o not in st_ids:
            st_ids[st_k_o] = len(st_ids)
        base_root_o = obj._base if obj._base is not None else obj
        bid_o = id(base_root_o)
        b_key_o: Any = ("tensor_base", bid_o)
        if b_key_o not in base_ids:
            base_ids[b_key_o] = len(base_ids)
        in_st_entry = _in_origins["tensor_st"].get(st_k_o) if _in_origins else None
        in_t_obj = _in_origins["tensor_obj"].get(oid) if _in_origins else None
        in_t_base = _in_origins["tensor_base"].get(bid_o) if _in_origins else None
        post_t_alias: Any = None
        if _post_in_origins:
            p_st_e = _post_in_origins["tensor_st"].get(st_k_o)
            p_t_o = _post_in_origins["tensor_obj"].get(oid)
            p_t_b = _post_in_origins["tensor_base"].get(bid_o)
            if p_t_o is not None or p_st_e is not None or p_t_b is not None:
                post_t_alias = (
                    ("t", p_t_o) if p_t_o is not None else None,
                    ("t", p_st_e[0]) if p_st_e is not None else None,
                    ("t", p_t_b) if p_t_b is not None else None,
                    p_st_e[1] if p_st_e is not None else None,
                )
        res_t = _FrozenTensor(
            _clone_tensor_preserve_storage_layout(obj, _cpu_storage_memo=memo.setdefault("_cpu_st_memo", {})),
            str(obj.device),
            c_attrs,
            orig_storage_alias_id=st_ids[st_k_o],
            orig_base_group_id=base_ids[b_key_o],
            orig_stride=tuple(obj.stride()),
            orig_offset=int(obj.storage_offset()),
            orig_element_size=max(1, int(obj.element_size())),
            orig_is_view=bool(obj._base is not None),
            orig_is_conj=bool(obj.is_conj()),
            orig_is_neg=bool(obj.is_neg()),
            orig_is_parameter=bool(type(obj) is nn.Parameter),
            orig_requires_grad=bool(obj.requires_grad),
            orig_grad=grad_f,
            orig_input_obj_id=("t", in_t_obj) if in_t_obj is not None else None,
            orig_input_st_id=("t", in_st_entry[0]) if in_st_entry is not None else None,
            orig_input_base_id=("t", in_t_base) if in_t_base is not None else None,
            orig_input_st_anchor_offset=in_st_entry[1] if in_st_entry is not None else None,
            post_input_alias=post_t_alias,
        )
        iv_ft = _storage_byte_interval(obj)
        if iv_ft is not None:
            phys_recs.append((res_t, iv_ft[0], iv_ft[1], iv_ft[2]))
        memo[oid] = res_t
        return res_t
    if isinstance(obj, tuple):
        if oid in active:
            return _FrozenCycle("tuple", active[oid])
        active[oid] = len(active)
        try:
            flds = _static_namedtuple_fields(type(obj))
            c_attrs = _freeze_sub_cattrs(obj, False)
            res_c = _FrozenContainer(
                type(obj),
                "namedtuple" if flds is not None else "tuple",
                tuple(_rec(v) for v in _static_seq_iter(obj)),
                flds,
                custom_attrs=c_attrs,
                orig_input_obj_id=in_mut_oid,
                post_input_alias=post_mut_alias,
            )
        finally:
            active.pop(oid, None)
        memo[oid] = res_c
        return res_c
    if isinstance(obj, list):
        if oid in active:
            return _FrozenCycle("list", active[oid])
        active[oid] = len(active)
        try:
            c_attrs = _freeze_sub_cattrs(obj, False)
            res_c = _FrozenContainer(
                type(obj),
                "list",
                [_rec(v) for v in _static_seq_iter(obj)],
                custom_attrs=c_attrs,
                orig_input_obj_id=in_mut_oid,
                post_input_alias=post_mut_alias,
            )
        finally:
            active.pop(oid, None)
        memo[oid] = res_c
        return res_c
    if isinstance(obj, collections.deque):
        if oid in active:
            return _FrozenCycle("deque", active[oid])
        active[oid] = len(active)
        try:
            c_attrs = _freeze_sub_cattrs(obj, False)
            res_c = _FrozenContainer(
                type(obj),
                "deque",
                [_rec(v) for v in _static_seq_iter(obj)],
                fields=(_static_deque_maxlen(obj),),
                custom_attrs=c_attrs,
                orig_input_obj_id=in_mut_oid,
                post_input_alias=post_mut_alias,
            )
        finally:
            active.pop(oid, None)
        memo[oid] = res_c
        return res_c
    if isinstance(obj, (set, frozenset)):
        if oid in active:
            return _FrozenCycle("set", active[oid])
        active[oid] = len(active)
        try:
            k_base = "set" if isinstance(obj, set) else "frozenset"
            c_attrs = _freeze_sub_cattrs(obj, False)
            elems = list(_static_seq_iter(obj))
            if any(_contains_tensor(v) for v in elems):
                res_c = _FrozenContainer(type(obj), f"tensor_{k_base}", [_rec(v) for v in elems], custom_attrs=c_attrs, orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
            else:
                res_c = _FrozenContainer(type(obj), k_base, [_typed_key(v) for v in elems], custom_attrs=c_attrs, orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
        finally:
            active.pop(oid, None)
        memo[oid] = res_c
        return res_c
    if isinstance(obj, dict):
        if oid in active:
            return _FrozenCycle("dict", active[oid])
        active[oid] = len(active)
        try:
            c_attrs = _freeze_sub_cattrs(obj, True)
            d_items = list(_static_dict_items(obj))
            has_tensor_key = any(_contains_tensor(k) for k, _ in d_items)
            if has_tensor_key:
                tk_flags = tuple(bool(_contains_tensor(k)) for k, _ in d_items)
                res_c = _FrozenContainer(
                    type(obj),
                    "tensor_key_dict",
                    [
                        (_rec(k) if is_tk else _typed_key(k), _rec(v))
                        for is_tk, (k, v) in zip(tk_flags, d_items)
                    ],
                    fields=tk_flags,
                    default_factory=obj.default_factory if isinstance(obj, collections.defaultdict) else None,
                    custom_attrs=c_attrs,
                    orig_input_obj_id=in_mut_oid,
                    post_input_alias=post_mut_alias,
                )
            else:
                res_c = _FrozenContainer(
                    type(obj),
                    "ordered_dict" if isinstance(obj, collections.OrderedDict) else "dict",
                    [(_typed_key(k), _rec(v)) for k, v in d_items],
                    default_factory=obj.default_factory if isinstance(obj, collections.defaultdict) else None,
                    custom_attrs=c_attrs,
                    orig_input_obj_id=in_mut_oid,
                    post_input_alias=post_mut_alias,
                )
        finally:
            active.pop(oid, None)
        memo[oid] = res_c
        return res_c
    if isinstance(obj, bytearray):
        if type(obj) is bytearray:
            res_ba = _FrozenBytearray(obj, orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
        else:
            if oid in active:
                return _FrozenCycle(type(obj).__qualname__, active[oid])
            extra_ba: tuple[tuple[str, Any], ...] = ()
            active[oid] = len(active)
            try:
                if _object_has_custom_instance_attrs_or_slots(obj):
                    extra_ba = tuple(
                        (str(ak), _rec(av))
                        for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    )
            finally:
                active.pop(oid, None)
            has_ceq_ba = type(obj).__eq__ is not bytearray.__eq__
            has_t_ba = bool(_collect_all_reachable_tensors(obj))
            if has_ceq_ba and (not has_t_ba):
                try:
                    vc_ba = copy.deepcopy(obj)
                except Exception:
                    vc_ba = None
                res_ba = _FrozenBytearray(
                    obj,
                    orig_input_obj_id=in_mut_oid,
                    cls=type(obj),
                    custom_attrs=extra_ba,
                    has_custom_eq=True,
                    val_copy=vc_ba,
                    unverified_custom_eq=(vc_ba is None),
                    post_input_alias=post_mut_alias,
                )
            else:
                res_ba = _FrozenBytearray(
                    obj,
                    orig_input_obj_id=in_mut_oid,
                    cls=type(obj),
                    custom_attrs=extra_ba,
                    has_custom_eq=has_ceq_ba,
                    val_copy=None,
                    unverified_custom_eq=has_ceq_ba,
                    post_input_alias=post_mut_alias,
                )
        memo[oid] = res_ba
        return res_ba
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, (np_mod.ndarray, np_mod.generic)):
        if isinstance(obj, np_mod.ndarray) and type(obj) is not np_mod.ndarray:
            if oid in active:
                return _FrozenCycle(type(obj).__qualname__, active[oid])
            active[oid] = len(active)
            try:
                base_arr_view = np_mod.ndarray.view(obj, np_mod.ndarray)
                st_k_np, base_k_np, rel_off_np, item_sz_np = _numpy_storage_and_offset(obj, oid)
                if st_k_np not in st_ids:
                    st_ids[st_k_np] = len(st_ids)
                if base_k_np not in base_ids:
                    base_ids[base_k_np] = len(base_ids)
                is_t_backed = isinstance(base_k_np, tuple) and len(base_k_np) == 2 and base_k_np[0] == "tensor_base"
                if _in_origins:
                    if is_t_backed:
                        in_np_st = _in_origins["tensor_st"].get(st_k_np)
                        in_np_base = _in_origins["tensor_base"].get(base_k_np[1])
                        in_st_id = ("t", in_np_st[0]) if in_np_st is not None else None
                        in_base_id = ("t", in_np_base) if in_np_base is not None else None
                    else:
                        in_np_st = _in_origins["np_st"].get(st_k_np)
                        in_np_base = _in_origins["np_base"].get(base_k_np)
                        in_st_id = ("n", in_np_st[0]) if in_np_st is not None else None
                        in_base_id = ("n", in_np_base) if in_np_base is not None else None
                else:
                    in_np_st = None
                    in_st_id = None
                    in_base_id = None
                post_sub_nd_alias: Any = None
                if _post_in_origins:
                    if is_t_backed:
                        p_np_st = _post_in_origins["tensor_st"].get(st_k_np)
                        p_np_b = _post_in_origins["tensor_base"].get(base_k_np[1])
                        p_st_i = ("t", p_np_st[0]) if p_np_st is not None else None
                        p_b_i = ("t", p_np_b) if p_np_b is not None else None
                    else:
                        p_np_st = _post_in_origins["np_st"].get(st_k_np)
                        p_np_b = _post_in_origins["np_base"].get(base_k_np)
                        p_st_i = ("n", p_np_st[0]) if p_np_st is not None else None
                        p_b_i = ("n", p_np_b) if p_np_b is not None else None
                    if p_st_i is not None or p_b_i is not None:
                        post_sub_nd_alias = (None, p_st_i, p_b_i, p_np_st[1] if p_np_st is not None else None)
                nd_clone = _clone_ndarray_preserve_layout(base_arr_view, allow_broadcast_fallback=True, _base_memo=np_base_memo)
                frozen_sub_nd = _FrozenNdarray(
                    nd_clone,
                    orig_storage_alias_id=st_ids[st_k_np],
                    orig_base_group_id=base_ids[base_k_np],
                    orig_strides=tuple(int(s) for s in obj.strides),
                    orig_itemsize=item_sz_np,
                    orig_rel_byte_offset=rel_off_np,
                    orig_is_view=bool(obj.base is not None),
                    orig_writeable=bool(obj.flags.writeable),
                    orig_aligned=bool(obj.flags.aligned),
                    orig_input_obj_id=None,
                    orig_input_st_id=in_st_id,
                    orig_input_base_id=in_base_id,
                    orig_input_st_anchor_offset=in_np_st[1] if in_np_st is not None else None,
                    post_input_alias=post_sub_nd_alias,
                )
                for _dev_n, _s_n, _e_n, _ in _numpy_byte_intervals(obj):
                    phys_recs.append((frozen_sub_nd, _dev_n, _s_n, _e_n))
                is_ma = isinstance(obj, np_mod.ma.MaskedArray)
                if is_ma:
                    raw_d = np_mod.asarray(obj.data)
                    data_arr = (
                        _clone_ndarray_preserve_layout(raw_d, allow_broadcast_fallback=True, _base_memo=np_base_memo)
                        if (type(raw_d) is np_mod.ndarray and not raw_d.dtype.hasobject)
                        else raw_d.copy()
                    )
                    raw_m_direct = obj.mask
                    if raw_m_direct is np_mod.ma.nomask:
                        mask_arr = np_mod.broadcast_to(np_mod.array(False, dtype=bool), data_arr.shape)
                    elif type(raw_m_direct) is np_mod.ndarray and not raw_m_direct.dtype.hasobject:
                        mask_arr = _clone_ndarray_preserve_layout(raw_m_direct, allow_broadcast_fallback=True, _base_memo=np_base_memo)
                    else:
                        raw_mask = np_mod.ma.getmaskarray(obj)
                        mask_arr = np_mod.array(raw_mask, dtype=raw_mask.dtype if getattr(raw_mask.dtype, "names", None) else bool, copy=True)
                    fv_frozen = _rec(obj.fill_value)
                    hm_b = bool(getattr(obj, "hardmask", False))
                    oi_raw = getattr(obj, "_optinfo", None)
                    oi_frozen = _rec(oi_raw)
                    extra_attrs = tuple(
                        (str(ak), _rec(av))
                        for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                        if str(ak) not in _MASKED_ARRAY_INTERNAL_ATTRS
                    )
                    unv_eq = type(obj).__eq__ is not np_mod.ma.MaskedArray.__eq__
                    res_nps = _FrozenNdarraySubclass(
                        type(obj),
                        True,
                        data_arr,
                        mask=mask_arr,
                        fill_value=fv_frozen,
                        hardmask=hm_b,
                        optinfo=oi_frozen,
                        custom_attrs=extra_attrs,
                        unverified_custom_eq=unv_eq,
                        orig_input_obj_id=in_mut_oid,
                        frozen_nd=frozen_sub_nd,
                        post_input_alias=post_mut_alias,
                    )
                else:
                    extra_attrs = tuple(
                        (str(ak), _rec(av))
                        for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                    )
                    unv_eq = type(obj).__eq__ is not np_mod.ndarray.__eq__
                    res_nps = _FrozenNdarraySubclass(
                        type(obj),
                        False,
                        nd_clone,
                        custom_attrs=extra_attrs,
                        unverified_custom_eq=unv_eq,
                        orig_input_obj_id=in_mut_oid,
                        frozen_nd=frozen_sub_nd,
                        post_input_alias=post_mut_alias,
                    )
            finally:
                active.pop(oid, None)
            memo[oid] = res_nps
            return res_nps
        if type(obj) is np_mod.ndarray:
            st_k_np, base_k_np, rel_off_np, item_sz_np = _numpy_storage_and_offset(obj, oid)
            if st_k_np not in st_ids:
                st_ids[st_k_np] = len(st_ids)
            if base_k_np not in base_ids:
                base_ids[base_k_np] = len(base_ids)
            is_t_backed = isinstance(base_k_np, tuple) and len(base_k_np) == 2 and base_k_np[0] == "tensor_base"
            if _in_origins:
                if is_t_backed:
                    in_np_st = _in_origins["tensor_st"].get(st_k_np)
                    in_np_base = _in_origins["tensor_base"].get(base_k_np[1])
                    in_st_id = ("t", in_np_st[0]) if in_np_st is not None else None
                    in_base_id = ("t", in_np_base) if in_np_base is not None else None
                else:
                    in_np_st = _in_origins["np_st"].get(st_k_np)
                    in_np_base = _in_origins["np_base"].get(base_k_np)
                    in_st_id = ("n", in_np_st[0]) if in_np_st is not None else None
                    in_base_id = ("n", in_np_base) if in_np_base is not None else None
                in_np_obj = _in_origins["np_obj"].get(oid)
                in_obj_id = ("n", in_np_obj) if in_np_obj is not None else None
            else:
                in_np_st = None
                in_st_id = None
                in_base_id = None
                in_obj_id = None
            post_nd_alias: Any = None
            if _post_in_origins:
                if is_t_backed:
                    p_np_st = _post_in_origins["tensor_st"].get(st_k_np)
                    p_np_b = _post_in_origins["tensor_base"].get(base_k_np[1])
                    p_st_i = ("t", p_np_st[0]) if p_np_st is not None else None
                    p_b_i = ("t", p_np_b) if p_np_b is not None else None
                else:
                    p_np_st = _post_in_origins["np_st"].get(st_k_np)
                    p_np_b = _post_in_origins["np_base"].get(base_k_np)
                    p_st_i = ("n", p_np_st[0]) if p_np_st is not None else None
                    p_b_i = ("n", p_np_b) if p_np_b is not None else None
                p_np_o = _post_in_origins["np_obj"].get(oid)
                p_o_i = ("n", p_np_o) if p_np_o is not None else None
                if p_o_i is not None or p_st_i is not None or p_b_i is not None:
                    post_nd_alias = (p_o_i, p_st_i, p_b_i, p_np_st[1] if p_np_st is not None else None)
            arr_copy = _clone_ndarray_preserve_layout(obj, allow_broadcast_fallback=True, _base_memo=np_base_memo)
            res_nd = _FrozenNdarray(
                arr_copy,
                orig_storage_alias_id=st_ids[st_k_np],
                orig_base_group_id=base_ids[base_k_np],
                orig_strides=tuple(int(s) for s in obj.strides),
                orig_itemsize=item_sz_np,
                orig_rel_byte_offset=rel_off_np,
                orig_is_view=bool(obj.base is not None),
                orig_writeable=bool(obj.flags.writeable),
                orig_aligned=bool(obj.flags.aligned),
                orig_input_obj_id=in_obj_id,
                orig_input_st_id=in_st_id,
                orig_input_base_id=in_base_id,
                orig_input_st_anchor_offset=in_np_st[1] if in_np_st is not None else None,
                post_input_alias=post_nd_alias,
            )
            for _dev_n, _s_n, _e_n, _ in _numpy_byte_intervals(obj):
                phys_recs.append((res_nd, _dev_n, _s_n, _e_n))
            memo[oid] = res_nd
            return res_nd
        if not _is_exact_np_scalar(obj, np_mod):
            if oid in active:
                return _FrozenCycle(type(obj).__qualname__, active[oid])
            active[oid] = len(active)
            try:
                attrs_np_sc = tuple(
                    (str(ak), _rec(av))
                    for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                )
            finally:
                active.pop(oid, None)
            b_type_np = getattr(obj.dtype, "type", None) or np_mod.dtype(obj.dtype.str).type
            b_val_np = b_type_np(obj)
            has_ceq_np = type(obj).__eq__ is not b_type_np.__eq__
            has_t_np = bool(_collect_all_reachable_tensors(obj))
            if has_ceq_np and has_t_np:
                res_np = _FrozenScalarSubclass(type(obj), "np_scalar", b_val_np, attrs_np_sc, True, None, unverified_custom_eq=True, post_input_alias=post_mut_alias)
            elif has_ceq_np:
                try:
                    vc_np = copy.deepcopy(obj)
                except Exception:
                    vc_np = None
                res_np = _FrozenScalarSubclass(type(obj), "np_scalar", b_val_np, attrs_np_sc, True, vc_np, unverified_custom_eq=(vc_np is None), post_input_alias=post_mut_alias)
            else:
                res_np = _FrozenScalarSubclass(type(obj), "np_scalar", b_val_np, attrs_np_sc, False, None, unverified_custom_eq=False, post_input_alias=post_mut_alias)
            memo[oid] = res_np
            return res_np
        res_np = copy.deepcopy(obj)
        memo[oid] = res_np
        return res_np
    # Preserve exact class, base value, and recursive custom Python attributes on Python scalar subclasses (e.g. `TaggedInt(int)`; kills R13 P1-13!)
    if isinstance(obj, (int, float, complex, str, bytes)) and type(obj) not in (bool, int, float, complex, str, bytes):
        if oid in active:
            return _FrozenCycle(type(obj).__qualname__, active[oid])
        active[oid] = len(active)
        try:
            attrs_sc = tuple(
                (str(ak), _rec(av))
                for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            )
        finally:
            active.pop(oid, None)
        b_kind, b_type, b_val = _extract_scalar_subclass_base(obj)
        has_ceq_s = type(obj).__eq__ is not b_type.__eq__
        has_t_s = bool(_collect_all_reachable_tensors(obj))
        if has_ceq_s and has_t_s:
            res_sc = _FrozenScalarSubclass(type(obj), b_kind, b_val, attrs_sc, True, None, unverified_custom_eq=True, post_input_alias=post_mut_alias)
        elif has_ceq_s:
            try:
                vc_s = copy.deepcopy(obj)
            except Exception:
                vc_s = None
            res_sc = _FrozenScalarSubclass(type(obj), b_kind, b_val, attrs_sc, True, vc_s, unverified_custom_eq=(vc_s is None), post_input_alias=post_mut_alias)
        else:
            res_sc = _FrozenScalarSubclass(type(obj), b_kind, b_val, attrs_sc, False, None, unverified_custom_eq=False, post_input_alias=post_mut_alias)
        memo[oid] = res_sc
        return res_sc
    if _has_inspectable_python_state(obj):
        has_ceq = type(obj).__eq__ is not object.__eq__
        has_tensors = bool(_collect_all_reachable_tensors(obj))
        if (not has_ceq) or has_tensors or (not _is_trusted_immutable_type(type(obj))):
            if oid in active:
                return _FrozenCycle(type(obj).__qualname__, active[oid])
            active[oid] = len(active)
            try:
                attrs_f = tuple(
                    (str(ak), _rec(av))
                    for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                )
            finally:
                active.pop(oid, None)
            if has_ceq and has_tensors:
                # Fail closed: custom `__eq__` with reachable tensors cannot be safely bypassed or evaluated against tolerance comparison! (Kills R12 P0-09!)
                res_co = _FrozenCustomObj(type(obj), True, attrs_f, None, unverified_custom_eq=True, orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
            elif has_ceq:
                v_copy = None
                try:
                    v_copy = copy.deepcopy(obj)
                except Exception:
                    v_copy = None
                res_co = _FrozenCustomObj(type(obj), True, attrs_f, v_copy, unverified_custom_eq=(v_copy is None), orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
            else:
                res_co = _FrozenCustomObj(type(obj), False, attrs_f, None, unverified_custom_eq=False, orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
            memo[oid] = res_co
            return res_co
    res_other = copy.deepcopy(obj)
    memo[oid] = res_other
    return res_other


def _device_matches_target(leaf_dev: str, target_dev: torch.device) -> bool:
    if target_dev.type == "cpu":
        return leaf_dev in ("cpu", "cpu:0")
    if target_dev.type == "mps":
        return leaf_dev == "mps" or leaf_dev.startswith("mps:")
    return leaf_dev == str(target_dev)


def _numpy_dtype_meets_precision(
    np_dt: Any,
    *,
    allowed_float_dtypes: frozenset[torch.dtype],
    allowed_complex_dtypes: frozenset[torch.dtype],
    _seen: set[int] | None = None,
    _safe_memo: set[int] | None = None,
) -> bool:
    dt_oid = id(np_dt)
    if _safe_memo is not None and dt_oid in _safe_memo:
        return True
    if _seen is not None and dt_oid in _seen:
        return True
    seen = _seen if _seen is not None else set()
    safe_memo = _safe_memo if _safe_memo is not None else set()
    seen.add(dt_oid)
    try:
        subdt = getattr(np_dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            ok_sub = _numpy_dtype_meets_precision(
                base_sub,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
                _safe_memo=safe_memo,
            )
            if ok_sub:
                safe_memo.add(dt_oid)
            return ok_sub
        fields = getattr(np_dt, "fields", None)
        if fields:
            for _fn, finfo in fields.items():
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                if not _numpy_dtype_meets_precision(
                    fdt,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                    _safe_memo=safe_memo,
                ):
                    return False
            safe_memo.add(dt_oid)
            return True
    finally:
        seen.discard(dt_oid)
    kind = getattr(np_dt, "kind", "")
    itemsize = int(getattr(np_dt, "itemsize", 0) or 0)
    if kind == "f":
        if itemsize == 2:
            return torch.float16 in allowed_float_dtypes
        if itemsize == 4:
            return torch.float32 in allowed_float_dtypes
        if itemsize >= 8:
            return torch.float64 in allowed_float_dtypes
        return False
    if kind == "c":
        if itemsize == 8:
            return torch.complex64 in allowed_complex_dtypes
        if itemsize >= 16:
            return torch.complex128 in allowed_complex_dtypes
        return False
    # Check extension float dtypes (e.g. ml_dtypes bfloat16/float8) conservatively by name
    dt_name = str(np_dt).lower()
    if any(tok in dt_name for tok in ("float", "bfloat", "fp8", "fp4")):
        return False
    if "complex" in dt_name:
        return False
    return True


def _all_float_and_complex_leaves_at_least(
    obj: Any,
    *,
    allowed_float_dtypes: frozenset[torch.dtype],
    allowed_complex_dtypes: frozenset[torch.dtype],
    _seen: set[int] | None = None,
) -> bool:
    """Verify every floating-point and complex tensor or NumPy array/scalar leaf meets expected precision bounds (O(nodes) on DAGs + inspects container-subclass custom attrs! Kills R12 P0-08 & P1-09!)."""
    seen = _seen if _seen is not None else set()
    if not _is_exact_immutable_scalar(obj):
        oid = id(obj)
        if oid in seen:
            return True
        seen.add(oid)
    if isinstance(obj, _FrozenCycle):
        return True
    if isinstance(obj, _FrozenTensor):
        if obj.orig_grad is not None:
            if not _all_float_and_complex_leaves_at_least(
                obj.orig_grad, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            ):
                return False
        if obj.custom_attrs:
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for _, av in obj.custom_attrs
            ):
                return False
        obj = obj.tensor
    if isinstance(obj, _FrozenBytearray):
        return all(
            _all_float_and_complex_leaves_at_least(
                av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            for _, av in obj.custom_attrs
        )
    if isinstance(obj, (_FrozenCustomObj, _FrozenScalarSubclass)):
        if isinstance(obj, _FrozenScalarSubclass) and not _all_float_and_complex_leaves_at_least(
            obj.base_val, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
        ):
            return False
        return all(
            _all_float_and_complex_leaves_at_least(
                av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            for _, av in obj.attrs
        )
    if isinstance(obj, tuple) and obj and obj[0] in ("_tk_merkle", "_tk_scalar_sub", "_tk_obj", "_tk_np_scalar") and len(obj) >= 2:
        prec_w = obj[-2]
        if isinstance(prec_w, tuple):
            np_mod_w = sys.modules.get("numpy")
            for p_tag in prec_w:
                if not isinstance(p_tag, tuple) or len(p_tag) < 2:
                    continue
                if p_tag[0] == "torch":
                    dt_name_w = str(p_tag[1]).split(".", 1)[-1]
                    t_dt_w = getattr(torch, dt_name_w, None)
                    if isinstance(t_dt_w, torch.dtype):
                        if t_dt_w.is_floating_point and t_dt_w not in allowed_float_dtypes:
                            return False
                        if t_dt_w.is_complex and t_dt_w not in allowed_complex_dtypes:
                            return False
                elif p_tag[0] == "np":
                    if len(p_tag) >= 4:
                        dt_s_w, kind_w, item_w = str(p_tag[1]), str(p_tag[2]), int(p_tag[3])
                        if np_mod_w is not None:
                            try:
                                np_dt_w = np_mod_w.dtype(dt_s_w)
                                if not _numpy_dtype_meets_precision(
                                    np_dt_w,
                                    allowed_float_dtypes=allowed_float_dtypes,
                                    allowed_complex_dtypes=allowed_complex_dtypes,
                                ):
                                    return False
                                continue
                            except Exception:
                                pass
                        if kind_w == "f":
                            if not ((item_w == 4 and torch.float32 in allowed_float_dtypes) or (item_w >= 8 and torch.float64 in allowed_float_dtypes)):
                                return False
                        elif kind_w == "c":
                            if not ((item_w == 8 and torch.complex64 in allowed_complex_dtypes) or (item_w >= 16 and torch.complex128 in allowed_complex_dtypes)):
                                return False
                        elif any(tok in dt_s_w.lower() for tok in ("float", "bfloat", "fp8", "fp4", "complex")):
                            return False
        return True
    if isinstance(obj, _FrozenNdarray):
        if not _numpy_dtype_meets_precision(
            obj.array.dtype,
            allowed_float_dtypes=allowed_float_dtypes,
            allowed_complex_dtypes=allowed_complex_dtypes,
        ):
            return False
        if obj.array.dtype.hasobject:
            return all(
                _all_float_and_complex_leaves_at_least(
                    el_np, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for el_np in _iter_numpy_object_elements(obj.array)
            )
        return True
    if isinstance(obj, _FrozenNdarraySubclass):
        if not _numpy_dtype_meets_precision(
            obj.data.dtype,
            allowed_float_dtypes=allowed_float_dtypes,
            allowed_complex_dtypes=allowed_complex_dtypes,
        ):
            return False
        if obj.data.dtype.hasobject:
            if not all(
                _all_float_and_complex_leaves_at_least(
                    el_np, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for el_np in _iter_numpy_object_elements(obj.data)
            ):
                return False
        if obj.is_masked:
            if not _all_float_and_complex_leaves_at_least(
                obj.fill_value, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            ):
                return False
            if not _all_float_and_complex_leaves_at_least(
                obj.optinfo, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            ):
                return False
        return all(
            _all_float_and_complex_leaves_at_least(
                av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            for _, av in obj.custom_attrs
        )
    if torch.is_tensor(obj):
        if obj.grad is not None:
            if not _all_float_and_complex_leaves_at_least(
                obj.grad, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            ):
                return False
        if _object_has_custom_instance_attrs_or_slots(obj):
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return False
        if obj.is_floating_point():
            return obj.dtype in allowed_float_dtypes
        if obj.is_complex():
            return obj.dtype in allowed_complex_dtypes
        return True
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if isinstance(obj, (np_mod.ndarray, np_mod.generic)):
            if not _numpy_dtype_meets_precision(
                obj.dtype,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
            ):
                return False
            if obj.dtype.hasobject:
                return all(
                    _all_float_and_complex_leaves_at_least(
                        el_np, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                    )
                    for el_np in _iter_numpy_object_elements(obj)
                )
            return True
    if isinstance(obj, _FrozenContainer):
        if obj.custom_attrs:
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for _, av in obj.custom_attrs
            ):
                return False
        if obj.kind == "tensor_key_dict":
            return all(
                _all_float_and_complex_leaves_at_least(
                    k, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                and _all_float_and_complex_leaves_at_least(
                    v, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for k, v in obj.items
            )
        if obj.kind in ("dict", "ordered_dict"):
            return all(
                _all_float_and_complex_leaves_at_least(
                    tk, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                and _all_float_and_complex_leaves_at_least(
                    v, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for tk, v in obj.items
            )
        return all(
            _all_float_and_complex_leaves_at_least(
                v, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            for v in obj.items
        )
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return False
        return all(
            _all_float_and_complex_leaves_at_least(
                v, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            for v in _static_seq_iter(obj)
        )
    if isinstance(obj, dict):
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
                )
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return False
        return all(
            _all_float_and_complex_leaves_at_least(
                k, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            and _all_float_and_complex_leaves_at_least(
                v, allowed_float_dtypes=allowed_float_dtypes, allowed_complex_dtypes=allowed_complex_dtypes, _seen=seen
            )
            for k, v in _static_dict_items(obj)
        )
    return True


_FP32_ALLOWED_FLOATS = frozenset({torch.float32, torch.float64})
_FP32_ALLOWED_COMPLEX = frozenset({torch.complex64, torch.complex128})


def _all_float_leaves_are_fp32(obj: Any) -> bool:
    """Verify every float leaf is `float32` (or `float64`) and every complex leaf is `complex64`/`complex128`."""
    return _all_float_and_complex_leaves_at_least(
        obj,
        allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
        allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
    )


def _check_live_inputs_precision(
    before_snap: dict[str, Any] | None,
    after_obj: Any,
    *,
    allowed_float_dtypes: frozenset[torch.dtype],
    allowed_complex_dtypes: frozenset[torch.dtype],
) -> bool:
    """Verify precision across current live objects AND popped original tensors/containers, `.grad`, and hidden `_base` roots (kills R16 P1-03/P1-04!)."""
    roots: list[Any] = [after_obj]
    t_extras: list[Any] = []
    if isinstance(before_snap, dict):
        _, _, orig_t_map, orig_m_map = _collect_before_identity_maps(before_snap)
        for _, ot in orig_t_map.values():
            roots.append(ot)
        for _, om in orig_m_map.values():
            roots.append(om)
    for rt in _collect_all_reachable_tensors(roots):
        if rt.grad is not None:
            t_extras.append(rt.grad)
        if rt._base is not None:
            t_extras.append(rt._base)
            if rt._base.grad is not None:
                t_extras.append(rt._base.grad)
    frozen = _freeze_to_cpu((roots, t_extras))
    return _all_float_and_complex_leaves_at_least(
        frozen,
        allowed_float_dtypes=allowed_float_dtypes,
        allowed_complex_dtypes=allowed_complex_dtypes,
    )


def _all_float_leaves_are_fp64(obj: Any) -> bool:
    """Verify every float leaf is `float64` and every complex leaf is `complex128`."""
    return _all_float_and_complex_leaves_at_least(
        obj,
        allowed_float_dtypes=frozenset({torch.float64}),
        allowed_complex_dtypes=frozenset({torch.complex128}),
    )


def _collect_tensor_devices(obj: Any, _out: set[str] | None = None, _seen: set[int] | None = None) -> set[str]:
    out = _out if _out is not None else set()
    seen = _seen if _seen is not None else set()
    if not _is_exact_immutable_scalar(obj):
        oid = id(obj)
        if oid in seen:
            return out
        seen.add(oid)
    if isinstance(obj, _FrozenTensor):
        out.add(obj.orig_device)
        if obj.orig_grad is not None:
            _collect_tensor_devices(obj.orig_grad, out, seen)
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, _FrozenBytearray):
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, (_FrozenCustomObj, _FrozenScalarSubclass)):
        for _, av in obj.attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, tuple) and obj and obj[0] in ("_tk_merkle", "_tk_scalar_sub", "_tk_obj", "_tk_np_scalar") and len(obj) >= 2:
        dev_w = obj[-1]
        if isinstance(dev_w, tuple):
            for d_s in dev_w:
                if isinstance(d_s, str):
                    out.add(d_s)
        return out
    if isinstance(obj, _FrozenNdarray):
        return out
    if isinstance(obj, _FrozenNdarraySubclass):
        if obj.is_masked:
            _collect_tensor_devices(obj.fill_value, out, seen)
            _collect_tensor_devices(obj.optinfo, out, seen)
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if torch.is_tensor(obj):
        out.add(str(obj.device))
        if obj.grad is not None:
            _collect_tensor_devices(obj.grad, out, seen)
        if _object_has_custom_instance_attrs_or_slots(obj):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, _FrozenContainer):
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        if obj.kind == "tensor_key_dict":
            for k, v in obj.items:
                _collect_tensor_devices(k, out, seen)
                _collect_tensor_devices(v, out, seen)
        elif obj.kind in ("dict", "ordered_dict"):
            for tk, v in obj.items:
                _collect_tensor_devices(tk, out, seen)
                _collect_tensor_devices(v, out, seen)
        else:
            for v in obj.items:
                _collect_tensor_devices(v, out, seen)
        return out
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        for v in _static_seq_iter(obj):
            _collect_tensor_devices(v, out, seen)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_tensor_devices(av, out, seen)
    elif isinstance(obj, dict):
        for k, v in _static_dict_items(obj):
            _collect_tensor_devices(k, out, seen)
            _collect_tensor_devices(v, out, seen)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_tensor_devices(av, out, seen)
    elif not isinstance(obj, (type, types.ModuleType)) and _object_has_custom_instance_attrs_or_slots(obj):
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_tensor_devices(av, out, seen)
    return out


def _scalar_to_exact_fraction(v: Any, np_mod: Any) -> Fraction:
    """Convert Python int/float or NumPy int/float (including longdouble) to an exact rational Fraction (kills R19 P0-10!)."""
    if isinstance(v, int) or (np_mod is not None and isinstance(v, np_mod.integer)):
        return Fraction(int(v))
    if isinstance(v, float):
        return Fraction.from_float(v)
    if np_mod is not None and isinstance(v, np_mod.floating):
        if getattr(v, "itemsize", 0) <= 8:
            return Fraction.from_float(float(v))
        if bool(v == 0):
            return Fraction(0)
        dt_v = type(v)
        neg_v = bool(v < 0)
        m_cur, e_cur = np_mod.frexp(abs(v))
        exp_shift = int(e_cur)
        num_acc = 0
        for _ in range(6):
            if bool(m_cur == 0):
                break
            scaled = np_mod.ldexp(m_cur, 24)
            chunk_int = int(np_mod.floor(scaled))
            num_acc = (num_acc << 24) + chunk_int
            exp_shift -= 24
            m_cur = scaled - dt_v(chunk_int)
        if neg_v:
            num_acc = -num_acc
        return Fraction(num_acc << exp_shift, 1) if exp_shift >= 0 else Fraction(num_acc, 1 << (-exp_shift))
    return Fraction.from_float(float(v))


def _compare_output_trees(
    ref_out: Any,
    cand_out: Any,
    *,
    rtol: float,
    atol: float,
    require_dtype_match: bool,
    require_device_match: bool = True,
    expected_device: torch.device | None = None,
) -> dict[str, Any]:
    """Strict TreeSpec, leaf-device, & dtype-aware recursive output comparison (lossless FP64/complex, exact int/bool)."""
    stats = {
        "passed": True,
        "reason": "ok",
        "n_tensors": 0,
        "unique_tensor_pairs_compared": 0,
        "n_elements_compared": 0,
        "n_numeric_non_tensor_leaves": 0,
        "n_metadata_leaves": 0,
        "output_alias_consistent": True,
        "output_storage_alias_consistent": True,
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "max_norm_violation": 0.0,
        "norm_violation_inf": False,
        "has_nan_or_inf": False,
        "diff_overflow": False,
    }

    _np_phys_mod = sys.modules.get("numpy")

    def _build_unfrozen_phys_map(root_o: Any) -> dict[int, tuple[tuple[Any, ...], tuple[Any, ...]]]:
        iv_recs: list[tuple[int, str, Any, str, int, int]] = []
        for _t in _collect_all_reachable_tensors(root_o):
            _iv = _storage_byte_interval(_t)
            if _iv is not None:
                iv_recs.append((id(_t), "t", _iv[3], _iv[0], _iv[1], _iv[2]))
        if _np_phys_mod is not None:
            for _nd in _collect_all_reachable_ndarrays(root_o):
                _stk, _bgk, _, _ = _numpy_storage_and_offset(_nd, id(_nd))
                _nd_sk = _stk if (isinstance(_bgk, tuple) and len(_bgk) == 2 and _bgk[0] == "tensor_base") else ("raw_np", _stk)
                for _dev_n, _s_n, _e_n, _ in _numpy_byte_intervals(_nd):
                    iv_recs.append((id(_nd), "nd", _nd_sk, _dev_n, _s_n, _e_n))
        if len(iv_recs) < 2:
            return {}
        by_dev: dict[str, list[tuple[int, int, int, str, Any]]] = {}
        for _oid, _kind, _sk, _dev, _s, _e in iv_recs:
            by_dev.setdefault(_dev, []).append((_s, _e, _oid, _kind, _sk))
        parent_oid: dict[int, int] = {}

        def _find_oid(x: int) -> int:
            while parent_oid.get(x, x) != x:
                parent_oid[x] = parent_oid.get(parent_oid[x], parent_oid[x])
                x = parent_oid[x]
            return x

        def _union_oid(a: int, b: int) -> None:
            ra, rb = _find_oid(a), _find_oid(b)
            if ra != rb:
                parent_oid[rb] = ra

        kind_sk_by_oid: dict[int, tuple[str, Any]] = {}
        for _dev_list in by_dev.values():
            _dev_list.sort(key=lambda it: (it[0], it[1]))
            comp: list[tuple[int, str, Any]] = []
            comp_end = -1
            for _s, _e, _oid, _kind, _sk in _dev_list:
                kind_sk_by_oid[_oid] = (_kind, _sk)
                if not comp or _s < comp_end:
                    comp.append((_oid, _kind, _sk))
                    if _e > comp_end:
                        comp_end = _e
                else:
                    if len({(_k, _s_k) for _, _k, _s_k in comp}) >= 2:
                        anchor = comp[0][0]
                        for _c_oid, _, _ in comp[1:]:
                            _union_oid(anchor, _c_oid)
                    comp = [(_oid, _kind, _sk)]
                    comp_end = _e
            if len({(_k, _s_k) for _, _k, _s_k in comp}) >= 2:
                anchor = comp[0][0]
                for _c_oid, _, _ in comp[1:]:
                    _union_oid(anchor, _c_oid)
        if not parent_oid:
            return {}
        comps: dict[int, list[int]] = {}
        for _oid in kind_sk_by_oid:
            _r = _find_oid(_oid)
            comps.setdefault(_r, []).append(_oid)
        phys_map: dict[int, tuple[tuple[Any, ...], tuple[Any, ...]]] = {}
        cid = 0
        for _members in comps.values():
            if len({kind_sk_by_oid[m] for m in _members}) >= 2:
                c_st_k = ("unfrozen_phys", cid)
                c_bg_k = ("unfrozen_phys_bg", cid)
                cid += 1
                for _m_oid in _members:
                    phys_map[_m_oid] = (c_st_k, c_bg_k)
        return phys_map

    r_unfrozen_phys = _build_unfrozen_phys_map(ref_out)
    c_unfrozen_phys = _build_unfrozen_phys_map(cand_out)

    def _fail(msg: str) -> None:
        if stats["passed"]:
            stats["reason"] = msg
        stats["passed"] = False

    def _record_norm_v_tensor(err_t: torch.Tensor, ref_abs_t: torch.Tensor) -> None:
        tol_t = atol + rtol * ref_abs_t
        nz = err_t > 0
        if not bool(nz.any()):
            return
        if bool((nz & (tol_t <= 0)).any()):
            stats["norm_violation_inf"] = True
            return
        nv = float((err_t[nz] / tol_t[nz]).max().item())
        if math.isfinite(nv):
            stats["max_norm_violation"] = max(stats["max_norm_violation"], nv)
        else:
            stats["norm_violation_inf"] = True

    def _record_norm_v_scalar(err_v: float, tol_v: float) -> None:
        if err_v <= 0.0:
            return
        if tol_v <= 0.0 or not math.isfinite(tol_v):
            stats["norm_violation_inf"] = True
            return
        nv = err_v / tol_v
        if math.isfinite(nv):
            stats["max_norm_violation"] = max(stats["max_norm_violation"], nv)
        else:
            stats["norm_violation_inf"] = True

    # Memoize frozen-node DAG comparisons with cached logical leaf-count deltas so `(x, x)` vs `(x, x)` and `(x, x)` vs `(x.clone(), x.clone())` ALWAYS report identical logical leaf counts while tracking unique comparisons AND bidirectional output alias consistency (kills R13 P1-06!).
    _FROZEN_NODE_TYPES = (_FrozenContainer, _FrozenCycle, _FrozenTensor, _FrozenCustomObj, _FrozenScalarSubclass, _FrozenNdarraySubclass, _FrozenNdarray, _FrozenBytearray)
    compared_frozen_pairs: dict[tuple[int, int, bool, bool], dict[str, int] | None] = {}
    ref_to_cand_alias: dict[int, int] = {}
    cand_to_ref_alias: dict[int, int] = {}
    ref_to_cand_st_alias: dict[Any, Any] = {}
    cand_to_ref_st_alias: dict[Any, Any] = {}
    ref_to_cand_bg_alias: dict[Any, Any] = {}
    cand_to_ref_bg_alias: dict[Any, Any] = {}
    shared_st_first: dict[Any, tuple[int, int, tuple[int, ...], tuple[int, ...], int, int]] = {}
    shared_st_multi: set[Any] = set()
    shared_st_anchors: dict[Any, tuple[int, int]] = {}
    np_mod_cmp = sys.modules.get("numpy")
    _ephemeral_alias_depth = 0

    def _record_output_alias(r_o: Any, c_o: Any) -> None:
        rid, cid = id(r_o), id(c_o)
        prev_c = ref_to_cand_alias.get(rid)
        if prev_c is None:
            ref_to_cand_alias[rid] = cid
        elif prev_c != cid:
            stats["output_alias_consistent"] = False
        prev_r = cand_to_ref_alias.get(cid)
        if prev_r is None:
            cand_to_ref_alias[cid] = rid
        elif prev_r != rid:
            stats["output_alias_consistent"] = False
        r_in_m = getattr(r_o, "orig_input_obj_id", None)
        c_in_m = getattr(c_o, "orig_input_obj_id", None)
        if r_in_m != c_in_m:
            stats["output_alias_consistent"] = False
        r_post_a = getattr(r_o, "post_input_alias", None)
        c_post_a = getattr(c_o, "post_input_alias", None)
        r_post_obj = r_post_a[0] if isinstance(r_post_a, tuple) else None
        c_post_obj = c_post_a[0] if isinstance(c_post_a, tuple) else None
        if r_post_obj != c_post_obj:
            stats["output_alias_consistent"] = False

    def _record_shared_st_layout(
        r_st: Any,
        r_rel_b: int,
        c_rel_b: int,
        r_str_b: tuple[int, ...],
        c_str_b: tuple[int, ...],
        r_esz: int,
        c_esz: int,
        r_in_st: Any,
        r_in_anc: int | None,
        c_in_anc: int | None,
    ) -> None:
        if r_st not in shared_st_anchors:
            if r_in_st is not None and r_in_anc is not None and c_in_anc is not None:
                shared_st_anchors[r_st] = (r_in_anc, c_in_anc)
            else:
                shared_st_anchors[r_st] = (r_rel_b, c_rel_b)
        r_anc, c_anc = shared_st_anchors[r_st]
        cur_rec = (r_rel_b - r_anc, c_rel_b - c_anc, r_str_b, c_str_b, max(1, r_esz), max(1, c_esz))

        def _layout_matches(rec: tuple[int, int, tuple[int, ...], tuple[int, ...], int, int]) -> bool:
            rr, cc, sr, sc, er, ec = rec
            if require_dtype_match:
                return rr == cc and sr == sc
            return (rr * ec == cc * er) and len(sr) == len(sc) and all(a * ec == b * er for a, b in zip(sr, sc))

        if r_st not in shared_st_first:
            shared_st_first[r_st] = cur_rec
            if r_in_st is not None:
                shared_st_multi.add(r_st)
                if not _layout_matches(cur_rec):
                    stats["output_storage_alias_consistent"] = False
        else:
            if r_st not in shared_st_multi:
                shared_st_multi.add(r_st)
                if not _layout_matches(shared_st_first[r_st]):
                    stats["output_storage_alias_consistent"] = False
            if not _layout_matches(cur_rec):
                stats["output_storage_alias_consistent"] = False

    def _record_tensor_storage_alias(r_o: Any, c_o: Any) -> None:
        r_is_f = isinstance(r_o, _FrozenTensor)
        c_is_f = isinstance(c_o, _FrozenTensor)
        if r_is_f:
            r_st = r_o.orig_storage_alias_id
        elif id(r_o) in r_unfrozen_phys:
            r_st = r_unfrozen_phys[id(r_o)][0]
        else:
            r_st = _storage_identity_key(r_o) or ("obj", id(r_o))
        if c_is_f:
            c_st = c_o.orig_storage_alias_id
        elif id(c_o) in c_unfrozen_phys:
            c_st = c_unfrozen_phys[id(c_o)][0]
        else:
            c_st = _storage_identity_key(c_o) or ("obj", id(c_o))
        prev_cs = ref_to_cand_st_alias.get(r_st)
        if prev_cs is None:
            ref_to_cand_st_alias[r_st] = c_st
        elif prev_cs != c_st:
            stats["output_storage_alias_consistent"] = False
        prev_rs = cand_to_ref_st_alias.get(c_st)
        if prev_rs is None:
            cand_to_ref_st_alias[c_st] = r_st
        elif prev_rs != r_st:
            stats["output_storage_alias_consistent"] = False
        if r_is_f:
            r_bg = r_o.orig_base_group_id
        elif id(r_o) in r_unfrozen_phys:
            r_bg = r_unfrozen_phys[id(r_o)][1]
        else:
            r_bg = ("tensor_base", id(r_o._base if r_o._base is not None else r_o))
        if c_is_f:
            c_bg = c_o.orig_base_group_id
        elif id(c_o) in c_unfrozen_phys:
            c_bg = c_unfrozen_phys[id(c_o)][1]
        else:
            c_bg = ("tensor_base", id(c_o._base if c_o._base is not None else c_o))
        prev_cb = ref_to_cand_bg_alias.get(r_bg)
        if prev_cb is None:
            ref_to_cand_bg_alias[r_bg] = c_bg
        elif prev_cb != c_bg:
            stats["output_storage_alias_consistent"] = False
        prev_rb = cand_to_ref_bg_alias.get(c_bg)
        if prev_rb is None:
            cand_to_ref_bg_alias[c_bg] = r_bg
        elif prev_rb != r_bg:
            stats["output_storage_alias_consistent"] = False
        r_v = r_o.orig_is_view if r_is_f else bool(r_o._base is not None)
        c_v = c_o.orig_is_view if c_is_f else bool(c_o._base is not None)
        if r_v != c_v:
            stats["output_storage_alias_consistent"] = False
        r_in_obj = r_o.orig_input_obj_id if r_is_f else None
        c_in_obj = c_o.orig_input_obj_id if c_is_f else None
        r_in_st = r_o.orig_input_st_id if r_is_f else None
        c_in_st = c_o.orig_input_st_id if c_is_f else None
        r_in_base = r_o.orig_input_base_id if r_is_f else None
        c_in_base = c_o.orig_input_base_id if c_is_f else None
        if r_in_obj != c_in_obj:
            stats["output_alias_consistent"] = False
        if r_in_st != c_in_st or r_in_base != c_in_base:
            stats["output_storage_alias_consistent"] = False
        r_post_pa = r_o.post_input_alias if r_is_f else None
        c_post_pa = c_o.post_input_alias if c_is_f else None
        r_post_obj_t = r_post_pa[0] if isinstance(r_post_pa, tuple) else None
        c_post_obj_t = c_post_pa[0] if isinstance(c_post_pa, tuple) else None
        r_post_st_t = r_post_pa[1] if isinstance(r_post_pa, tuple) else None
        c_post_st_t = c_post_pa[1] if isinstance(c_post_pa, tuple) else None
        r_post_b_t = r_post_pa[2] if isinstance(r_post_pa, tuple) else None
        c_post_b_t = c_post_pa[2] if isinstance(c_post_pa, tuple) else None
        if r_post_obj_t != c_post_obj_t:
            stats["output_alias_consistent"] = False
        if r_post_st_t != c_post_st_t or r_post_b_t != c_post_b_t:
            stats["output_storage_alias_consistent"] = False
        r_esz = r_o.orig_element_size if r_is_f else max(1, int(r_o.element_size()))
        c_esz = c_o.orig_element_size if c_is_f else max(1, int(c_o.element_size()))
        r_off_b = (r_o.orig_offset if r_is_f else int(r_o.storage_offset())) * r_esz
        c_off_b = (c_o.orig_offset if c_is_f else int(c_o.storage_offset())) * c_esz
        r_str_b = tuple(s * r_esz for s in (r_o.orig_stride if r_is_f else tuple(r_o.stride())))
        c_str_b = tuple(s * c_esz for s in (c_o.orig_stride if c_is_f else tuple(c_o.stride())))
        eff_in_st_t = r_in_st if r_in_st is not None else r_post_st_t
        eff_r_anc_t = (r_o.orig_input_st_anchor_offset if r_is_f else None) if r_in_st is not None else (r_post_pa[3] if isinstance(r_post_pa, tuple) else None)
        eff_c_anc_t = (c_o.orig_input_st_anchor_offset if c_is_f else None) if r_in_st is not None else (c_post_pa[3] if isinstance(c_post_pa, tuple) else None)
        _record_shared_st_layout(
            r_st,
            r_off_b,
            c_off_b,
            r_str_b,
            c_str_b,
            r_esz,
            c_esz,
            eff_in_st_t,
            eff_r_anc_t,
            eff_c_anc_t,
        )

    def _record_ndarray_storage_alias(r_o: Any, c_o: Any) -> None:
        r_is_f = isinstance(r_o, _FrozenNdarray)
        c_is_f = isinstance(c_o, _FrozenNdarray)
        if r_is_f:
            r_st: Any = r_o.orig_storage_alias_id
            r_bg: Any = r_o.orig_base_group_id
            r_v = r_o.orig_is_view
            r_in_obj = r_o.orig_input_obj_id
            r_in_st = r_o.orig_input_st_id
            r_in_base = r_o.orig_input_base_id
            r_rel_b = r_o.orig_rel_byte_offset
            r_str_b = r_o.orig_strides
            r_esz_n = r_o.orig_itemsize
            r_in_anc = r_o.orig_input_st_anchor_offset
        else:
            st_kr, bg_kr, rel_r, r_esz_n = _numpy_storage_and_offset(r_o, id(r_o))
            if id(r_o) in r_unfrozen_phys:
                r_st, r_bg = r_unfrozen_phys[id(r_o)]
            else:
                r_st = st_kr if (isinstance(bg_kr, tuple) and len(bg_kr) == 2 and bg_kr[0] == "tensor_base") else ("raw_np", st_kr)
                r_bg = bg_kr if (isinstance(bg_kr, tuple) and len(bg_kr) == 2 and bg_kr[0] == "tensor_base") else ("raw_np_bg", bg_kr)
            r_v = bool(r_o.base is not None)
            r_in_obj = None
            r_in_st = None
            r_in_base = None
            r_rel_b = rel_r
            r_str_b = tuple(int(s) for s in r_o.strides)
            r_in_anc = None
        if c_is_f:
            c_st: Any = c_o.orig_storage_alias_id
            c_bg: Any = c_o.orig_base_group_id
            c_v = c_o.orig_is_view
            c_in_obj = c_o.orig_input_obj_id
            c_in_st = c_o.orig_input_st_id
            c_in_base = c_o.orig_input_base_id
            c_rel_b = c_o.orig_rel_byte_offset
            c_str_b = c_o.orig_strides
            c_esz_n = c_o.orig_itemsize
            c_in_anc = c_o.orig_input_st_anchor_offset
        else:
            st_kc, bg_kc, rel_c, c_esz_n = _numpy_storage_and_offset(c_o, id(c_o))
            if id(c_o) in c_unfrozen_phys:
                c_st, c_bg = c_unfrozen_phys[id(c_o)]
            else:
                c_st = st_kc if (isinstance(bg_kc, tuple) and len(bg_kc) == 2 and bg_kc[0] == "tensor_base") else ("raw_np", st_kc)
                c_bg = bg_kc if (isinstance(bg_kc, tuple) and len(bg_kc) == 2 and bg_kc[0] == "tensor_base") else ("raw_np_bg", bg_kc)
            c_v = bool(c_o.base is not None)
            c_in_obj = None
            c_in_st = None
            c_in_base = None
            c_rel_b = rel_c
            c_str_b = tuple(int(s) for s in c_o.strides)
            c_in_anc = None
        prev_cs = ref_to_cand_st_alias.get(r_st)
        if prev_cs is None:
            ref_to_cand_st_alias[r_st] = c_st
        elif prev_cs != c_st:
            stats["output_storage_alias_consistent"] = False
        prev_rs = cand_to_ref_st_alias.get(c_st)
        if prev_rs is None:
            cand_to_ref_st_alias[c_st] = r_st
        elif prev_rs != r_st:
            stats["output_storage_alias_consistent"] = False
        prev_cb = ref_to_cand_bg_alias.get(r_bg)
        if prev_cb is None:
            ref_to_cand_bg_alias[r_bg] = c_bg
        elif prev_cb != c_bg:
            stats["output_storage_alias_consistent"] = False
        prev_rb = cand_to_ref_bg_alias.get(c_bg)
        if prev_rb is None:
            cand_to_ref_bg_alias[c_bg] = r_bg
        elif prev_rb != r_bg:
            stats["output_storage_alias_consistent"] = False
        if r_v != c_v:
            stats["output_storage_alias_consistent"] = False
        if r_in_obj != c_in_obj:
            stats["output_alias_consistent"] = False
        if r_in_st != c_in_st or r_in_base != c_in_base:
            stats["output_storage_alias_consistent"] = False
        r_post_pna = r_o.post_input_alias if r_is_f else None
        c_post_pna = c_o.post_input_alias if c_is_f else None
        r_post_obj_n = r_post_pna[0] if isinstance(r_post_pna, tuple) else None
        c_post_obj_n = c_post_pna[0] if isinstance(c_post_pna, tuple) else None
        r_post_st_n = r_post_pna[1] if isinstance(r_post_pna, tuple) else None
        c_post_st_n = c_post_pna[1] if isinstance(c_post_pna, tuple) else None
        r_post_b_n = r_post_pna[2] if isinstance(r_post_pna, tuple) else None
        c_post_b_n = c_post_pna[2] if isinstance(c_post_pna, tuple) else None
        if r_post_obj_n != c_post_obj_n:
            stats["output_alias_consistent"] = False
        if r_post_st_n != c_post_st_n or r_post_b_n != c_post_b_n:
            stats["output_storage_alias_consistent"] = False
        eff_in_st_n = r_in_st if r_in_st is not None else r_post_st_n
        eff_r_anc_n = r_in_anc if r_in_st is not None else (r_post_pna[3] if isinstance(r_post_pna, tuple) else None)
        eff_c_anc_n = c_in_anc if r_in_st is not None else (c_post_pna[3] if isinstance(c_post_pna, tuple) else None)
        _record_shared_st_layout(
            r_st,
            r_rel_b,
            c_rel_b,
            r_str_b,
            c_str_b,
            r_esz_n,
            c_esz_n,
            eff_in_st_n,
            eff_r_anc_n,
            eff_c_anc_n,
        )

    def _compare_raw_sub_cattrs(r_obj: Any, c_obj: Any, path: str, is_dict: bool, exact_scalar_keys: bool = False) -> None:
        is_exact = (type(r_obj) in _EXACT_STD_DICT_CONTAINERS) if is_dict else (type(r_obj) in _EXACT_STD_SEQ_CONTAINERS)
        if is_exact:
            return
        r_ca = tuple(
            (str(ak), av) for ak, av in sorted(_iter_instance_attr_items(r_obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ) if _object_has_custom_instance_attrs_or_slots(r_obj) else ()
        c_ca = tuple(
            (str(ak), av) for ak, av in sorted(_iter_instance_attr_items(c_obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ) if _object_has_custom_instance_attrs_or_slots(c_obj) else ()
        if r_ca or c_ca:
            if [k for k, _ in r_ca] != [k for k, _ in c_ca]:
                _fail(f"container custom_attrs keys mismatch at {path}: {[k for k, _ in r_ca]} vs {[k for k, _ in c_ca]}")
                return
            for (ak, rv_a), (_, cv_a) in zip(r_ca, c_ca):
                _walk(rv_a, cv_a, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)

    def _walk(
        r: Any,
        c: Any,
        path: str,
        *,
        skip_device_check: bool = False,
        exact_scalar_keys: bool = False,
        track_aliases: bool = True,
    ) -> None:
        nonlocal _ephemeral_alias_depth
        if not track_aliases:
            _ephemeral_alias_depth += 1
        pair_k: tuple[int, int, bool, bool, bool] | None = None
        try:
            track_now = (_ephemeral_alias_depth == 0)
            if isinstance(r, _FROZEN_NODE_TYPES) and isinstance(c, _FROZEN_NODE_TYPES):
                if track_now:
                    _record_output_alias(r, c)
                    if isinstance(r, _FrozenTensor) and isinstance(c, _FrozenTensor):
                        _record_tensor_storage_alias(r, c)
                    elif isinstance(r, _FrozenNdarray) and isinstance(c, _FrozenNdarray):
                        _record_ndarray_storage_alias(r, c)
                    elif isinstance(r, _FrozenNdarraySubclass) and isinstance(c, _FrozenNdarraySubclass):
                        if isinstance(r.frozen_nd, _FrozenNdarray) and isinstance(c.frozen_nd, _FrozenNdarray):
                            _record_ndarray_storage_alias(r.frozen_nd, c.frozen_nd)
                pair_k = (id(r), id(c), skip_device_check, exact_scalar_keys, track_now)
                if pair_k in compared_frozen_pairs:
                    cached = compared_frozen_pairs[pair_k]
                    if cached is not None:
                        stats["n_tensors"] += cached["n_tensors"]
                        stats["n_elements_compared"] += cached["n_elements_compared"]
                        stats["n_numeric_non_tensor_leaves"] += cached["n_numeric_non_tensor_leaves"]
                        stats["n_metadata_leaves"] += cached["n_metadata_leaves"]
                    return
                compared_frozen_pairs[pair_k] = None
            elif track_now and (
                (torch.is_tensor(r) and torch.is_tensor(c))
                or (isinstance(r, (list, dict, tuple, collections.deque, bytearray)) and isinstance(c, (list, dict, tuple, collections.deque, bytearray)))
                or (np_mod_cmp is not None and type(r) is np_mod_cmp.ndarray and type(c) is np_mod_cmp.ndarray)
            ):
                _record_output_alias(r, c)
                if torch.is_tensor(r) and torch.is_tensor(c):
                    _record_tensor_storage_alias(r, c)
                elif np_mod_cmp is not None and type(r) is np_mod_cmp.ndarray and type(c) is np_mod_cmp.ndarray:
                    _record_ndarray_storage_alias(r, c)

            b_nt = stats["n_tensors"]
            b_nel = stats["n_elements_compared"]
            b_nnum = stats["n_numeric_non_tensor_leaves"]
            b_nmeta = stats["n_metadata_leaves"]
            try:
                _walk_body(r, c, path, skip_device_check=skip_device_check, exact_scalar_keys=exact_scalar_keys)
            finally:
                if pair_k is not None:
                    compared_frozen_pairs[pair_k] = {
                        "n_tensors": stats["n_tensors"] - b_nt,
                        "n_elements_compared": stats["n_elements_compared"] - b_nel,
                        "n_numeric_non_tensor_leaves": stats["n_numeric_non_tensor_leaves"] - b_nnum,
                        "n_metadata_leaves": stats["n_metadata_leaves"] - b_nmeta,
                    }
        finally:
            if not track_aliases:
                _ephemeral_alias_depth -= 1

    def _walk_body(r: Any, c: Any, path: str, *, skip_device_check: bool = False, exact_scalar_keys: bool = False) -> None:
        if isinstance(r, _FrozenCycle) or isinstance(c, _FrozenCycle):
            if not (isinstance(r, _FrozenCycle) and isinstance(c, _FrozenCycle)):
                _fail(f"cycle structure mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if r.kind != c.kind or r.depth_idx != c.depth_idx:
                _fail(f"cycle topology mismatch at {path}: ({r.kind}, {r.depth_idx}) vs ({c.kind}, {c.depth_idx})")
                return
            stats["n_metadata_leaves"] += 1
            return
        if isinstance(r, _FrozenContainer) or isinstance(c, _FrozenContainer):
            if not (isinstance(r, _FrozenContainer) and isinstance(c, _FrozenContainer)):
                _fail(f"container mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if r.cls is not c.cls or r.kind != c.kind or r.fields != c.fields or r.default_factory != c.default_factory:
                _fail(
                    f"container type/fields/factory mismatch at {path}: "
                    f"{r.cls.__qualname__}({r.fields}, factory={r.default_factory!r}) vs "
                    f"{c.cls.__qualname__}({c.fields}, factory={c.default_factory!r})"
                )
                return
            # Recursively compare non-exact container subclass Python attributes (kills R12 P0-08!)
            if r.custom_attrs or c.custom_attrs:
                if [k for k, _ in r.custom_attrs] != [k for k, _ in c.custom_attrs]:
                    _fail(
                        f"container custom_attrs keys mismatch at {path}: "
                        f"{[k for k, _ in r.custom_attrs]} vs {[k for k, _ in c.custom_attrs]}"
                    )
                    return
                for (ak, rv_a), (_, cv_a) in zip(r.custom_attrs, c.custom_attrs):
                    _walk(rv_a, cv_a, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)
            if r.kind in ("tuple", "namedtuple", "list", "deque"):
                if len(r.items) != len(c.items):
                    _fail(f"{r.kind} length mismatch at {path}: {len(r.items)} vs {len(c.items)}")
                    return
                for idx, (rv, cv) in enumerate(zip(r.items, c.items)):
                    label = f".{r.fields[idx]}" if (r.kind == "namedtuple" and r.fields) else f"[{idx}]"
                    _walk(rv, cv, f"{path}{label}", exact_scalar_keys=exact_scalar_keys)
                return
            if r.kind in ("tensor_set", "tensor_frozenset"):
                _fail(f"unordered {r.kind} containing tensors at {path} cannot be deterministically compared for parity")
                return
            if r.kind in ("set", "frozenset"):
                r_set = set(r.items)
                c_set = set(c.items)
                if len(r_set) != len(r.items) or len(c_set) != len(c.items):
                    _fail(f"{r.kind} contains colliding/indistinguishable keys (e.g. multiple NaN elements) at {path}")
                    return
                if len(r.items) != len(c.items) or r_set != c_set:
                    _fail(f"{r.kind} typed-member mismatch at {path}")
                    return
                stats["n_metadata_leaves"] += 1
                return
            if r.kind == "tensor_key_dict":
                if len(r.items) != len(c.items):
                    _fail(f"tensor-key dict length mismatch at {path}: {len(r.items)} vs {len(c.items)}")
                    return
                seen_r_nt_keys: set[Any] = set()
                seen_c_nt_keys: set[Any] = set()
                tk_flags_r = r.fields if isinstance(r.fields, tuple) and len(r.fields) == len(r.items) else tuple(True for _ in r.items)
                for idx, (is_tk_idx, (rk, rv), (ck, cv)) in enumerate(zip(tk_flags_r, r.items, c.items)):
                    if not is_tk_idx:
                        if rk in seen_r_nt_keys or ck in seen_c_nt_keys:
                            _fail(f"tensor-key dict contains colliding ordinary keys at {path}")
                            return
                        seen_r_nt_keys.add(rk)
                        seen_c_nt_keys.add(ck)
                        if rk != ck:
                            _fail(f"tensor-key dict ordinary key mismatch at {path}.key[{idx}]: {rk!r} vs {ck!r}")
                            return
                    else:
                        _walk(rk, ck, f"{path}.key[{idx}]", exact_scalar_keys=True)
                    _walk(rv, cv, f"{path}.val[{idx}]", exact_scalar_keys=exact_scalar_keys)
                return
            # dict / OrderedDict with recursive typed-key identity so {(True,): x} != {(1,): x}! (Kills R9 P1-12!)
            if len(r.items) != len(c.items):
                _fail(f"dict length mismatch at {path}: {len(r.items)} vs {len(c.items)}")
                return
            if r.kind == "ordered_dict":
                r_od_keys = [rk for rk, _ in r.items]
                c_od_keys = [ck for ck, _ in c.items]
                if len(set(r_od_keys)) != len(r_od_keys) or len(set(c_od_keys)) != len(c_od_keys):
                    _fail(f"OrderedDict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}")
                    return
                for (rk, rv), (ck, cv) in zip(r.items, c.items):
                    if rk != ck:
                        _fail(f"OrderedDict key/order mismatch at {path}: {rk!r} vs {ck!r}")
                        return
                    _walk(rv, cv, f"{path}[{rk!r}]", exact_scalar_keys=exact_scalar_keys)
                return
            r_map = dict(r.items)
            c_map = dict(c.items)
            if len(r_map) != len(r.items) or len(c_map) != len(c.items):
                _fail(f"dict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}")
                return
            if set(r_map.keys()) != set(c_map.keys()):
                _fail(f"dict typed-keys mismatch at {path}")
                return
            for tk in sorted(r_map.keys(), key=_typed_key_sort_key):
                _walk(r_map[tk], c_map[tk], f"{path}[{tk!r}]", exact_scalar_keys=exact_scalar_keys)
            return

        if isinstance(r, _FrozenScalarSubclass) or isinstance(c, _FrozenScalarSubclass):
            if not (isinstance(r, _FrozenScalarSubclass) and isinstance(c, _FrozenScalarSubclass)):
                _fail(f"scalar subclass mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if r.cls is not c.cls or r.base_kind != c.base_kind or r.has_custom_eq != c.has_custom_eq:
                _fail(f"scalar subclass type mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
                return
            if r.unverified_custom_eq or c.unverified_custom_eq or (r.has_custom_eq and (r.val_copy is None or c.val_copy is None)):
                _fail(f"scalar subclass {r.cls.__qualname__} defines unverified custom __eq__ at {path}")
                return
            if r.has_custom_eq and not _safe_eq(r.val_copy, c.val_copy):
                _fail(f"scalar subclass __eq__ mismatch at {path}: {r.cls.__qualname__}")
                return
            if [k for k, _ in r.attrs] != [k for k, _ in c.attrs]:
                _fail(f"scalar subclass attr keys mismatch at {path}: {r.cls.__qualname__}")
                return
            _walk(r.base_val, c.base_val, f"{path}.<value>", skip_device_check=True, exact_scalar_keys=exact_scalar_keys)
            for (ak, rv), (_, cv) in zip(r.attrs, c.attrs):
                _walk(rv, cv, f"{path}.{ak}", exact_scalar_keys=exact_scalar_keys)
            return

        if isinstance(r, _FrozenNdarraySubclass) or isinstance(c, _FrozenNdarraySubclass):
            if not (isinstance(r, _FrozenNdarraySubclass) and isinstance(c, _FrozenNdarraySubclass)):
                _fail(f"ndarray subclass mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if r.cls is not c.cls or r.is_masked != c.is_masked:
                _fail(f"ndarray subclass type mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
                return
            if r.unverified_custom_eq or c.unverified_custom_eq:
                _fail(f"ndarray subclass {r.cls.__qualname__} defines custom __eq__ at {path}; cannot verify equality")
                return
            if [k for k, _ in r.custom_attrs] != [k for k, _ in c.custom_attrs]:
                _fail(f"ndarray subclass attr keys mismatch at {path}: {r.cls.__qualname__}")
                return
            for (ak, rv), (_, cv) in zip(r.custom_attrs, c.custom_attrs):
                _walk(rv, cv, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)
            if isinstance(r.frozen_nd, _FrozenNdarray) and isinstance(c.frozen_nd, _FrozenNdarray):
                if r.frozen_nd.orig_writeable != c.frozen_nd.orig_writeable or r.frozen_nd.orig_aligned != c.frozen_nd.orig_aligned:
                    _fail(
                        f"ndarray subclass flags mismatch at {path}: "
                        f"writeable/aligned=({r.frozen_nd.orig_writeable}, {r.frozen_nd.orig_aligned}) vs "
                        f"({c.frozen_nd.orig_writeable}, {c.frozen_nd.orig_aligned})"
                    )
                    return
            if r.is_masked:
                np_mod_m = sys.modules.get("numpy")
                if r.data.shape != c.data.shape:
                    _fail(f"MaskedArray shape mismatch at {path}: {r.data.shape} vs {c.data.shape}")
                    return
                if require_dtype_match and r.data.dtype != c.data.dtype:
                    _fail(f"MaskedArray dtype mismatch at {path}: {r.data.dtype} vs {c.data.dtype}")
                    return
                if r.hardmask != c.hardmask:
                    _fail(f"MaskedArray hardmask mismatch at {path}: {r.hardmask} vs {c.hardmask}")
                    return

                def _np_eq_collapsed(a_n: Any, b_n: Any) -> bool:
                    if np_mod_m is None:
                        return True
                    if a_n.size == 0:
                        return True
                    ac_n, bc_n = a_n, b_n
                    if ac_n.size > 1 and any(d > 1 and sa == 0 and sb == 0 for d, sa, sb in zip(ac_n.shape, ac_n.strides, bc_n.strides)):
                        idx_n = tuple(slice(0, 1) if (d > 1 and sa == 0 and sb == 0) else slice(None) for d, sa, sb in zip(ac_n.shape, ac_n.strides, bc_n.strides))
                        ac_n = ac_n[idx_n]
                        bc_n = bc_n[idx_n]
                    if ac_n.size > 2_097_152:
                        ax_m = max(range(ac_n.ndim), key=lambda k: ac_n.shape[k])
                        d_m = ac_n.shape[ax_m]
                        if d_m > 1:
                            step_m = max(1, 1_048_576 // max(1, ac_n.size // d_m))
                            if step_m < d_m:
                                sl_m = [slice(None)] * ac_n.ndim
                                for off_m in range(0, d_m, step_m):
                                    sl_m[ax_m] = slice(off_m, min(d_m, off_m + step_m))
                                    if not _np_eq_collapsed(ac_n[tuple(sl_m)], bc_n[tuple(sl_m)]):
                                        return False
                                return True
                    return bool(np_mod_m.array_equal(ac_n, bc_n))

                if r.mask.shape != c.mask.shape or r.mask.dtype != c.mask.dtype or not _np_eq_collapsed(r.mask, c.mask):
                    _fail(f"MaskedArray mask mismatch at {path}")
                    return
                # Verify fill_value and _optinfo purely as MaskedArray metadata so fill_value never satisfies numeric output evidence! (Kills R14 P1-05!)
                pre_el_m = stats["n_elements_compared"]
                pre_num_m = stats["n_numeric_non_tensor_leaves"]
                pre_abs_m = stats["max_abs_diff"]
                pre_rel_m = stats["max_rel_diff"]
                pre_nv_m = stats["max_norm_violation"]
                pre_nv_inf_m = stats["norm_violation_inf"]
                _walk(r.fill_value, c.fill_value, f"{path}.fill_value", skip_device_check=True, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
                _walk(r.optinfo, c.optinfo, f"{path}._optinfo", skip_device_check=True, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
                stats["max_abs_diff"] = pre_abs_m
                stats["max_rel_diff"] = pre_rel_m
                stats["max_norm_violation"] = pre_nv_m
                stats["norm_violation_inf"] = pre_nv_inf_m
                if stats["n_elements_compared"] > pre_el_m or stats["n_numeric_non_tensor_leaves"] > pre_num_m:
                    stats["n_elements_compared"] = pre_el_m
                    stats["n_numeric_non_tensor_leaves"] = pre_num_m
                    stats["n_metadata_leaves"] += 1
                r_names_m = getattr(r.data.dtype, "names", None)
                c_names_m = getattr(c.data.dtype, "names", None)
                if bool(r_names_m) != bool(c_names_m) or (r_names_m and r_names_m != c_names_m):
                    _fail(f"MaskedArray structured field names mismatch at {path}: {r_names_m} vs {c_names_m}")
                    return

                def _walk_masked_fields(rd_f: Any, cd_f: Any, rm_f: Any, cm_f: Any, f_path: str) -> None:
                    if rd_f.size == 0:
                        return
                    rd_c, cd_c, rm_c, cm_c = rd_f, cd_f, rm_f, cm_f
                    if rd_c.size > 1 and any(
                        d > 1 and srd == 0 and scd == 0 and srm == 0 and scm == 0
                        for d, srd, scd, srm, scm in zip(rd_c.shape, rd_c.strides, cd_c.strides, rm_c.strides, cm_c.strides)
                    ):
                        idx_f = tuple(
                            slice(0, 1) if (d > 1 and srd == 0 and scd == 0 and srm == 0 and scm == 0) else slice(None)
                            for d, srd, scd, srm, scm in zip(rd_c.shape, rd_c.strides, cd_c.strides, rm_c.strides, cm_c.strides)
                        )
                        rd_c, cd_c, rm_c, cm_c = rd_c[idx_f], cd_c[idx_f], rm_c[idx_f], cm_c[idx_f]
                    scale_f = int(rd_f.size) // max(1, int(rd_c.size))
                    rd_names = getattr(rd_c.dtype, "names", None)
                    cd_names = getattr(cd_c.dtype, "names", None)
                    if bool(rd_names) != bool(cd_names) or (rd_names and rd_names != cd_names):
                        _fail(f"MaskedArray structured sub-field mismatch at {f_path}: {rd_names} vs {cd_names}")
                        return
                    pre_el_f = stats["n_elements_compared"]
                    if rd_names:
                        rm_names = getattr(rm_c.dtype, "names", None)
                        cm_names = getattr(cm_c.dtype, "names", None)
                        for fn_sub in rd_names:
                            rm_sub = rm_c[fn_sub] if (rm_names and fn_sub in rm_names) else rm_c
                            cm_sub = cm_c[fn_sub] if (cm_names and fn_sub in cm_names) else cm_c
                            _walk_masked_fields(rd_c[fn_sub], cd_c[fn_sub], rm_sub, cm_sub, f"{f_path}[{fn_sub!r}]")
                    else:
                        if rd_c.size > 2_097_152:
                            ax_c = max(range(rd_c.ndim), key=lambda k: rd_c.shape[k])
                            d_c = rd_c.shape[ax_c]
                            if d_c > 1:
                                step_c = max(1, 1_048_576 // max(1, rd_c.size // d_c))
                                if step_c < d_c:
                                    sl_c = [slice(None)] * rd_c.ndim
                                    for off_c in range(0, d_c, step_c):
                                        sl_c[ax_c] = slice(off_c, min(d_c, off_c + step_c))
                                        t_sl = tuple(sl_c)
                                        _walk_masked_fields(rd_c[t_sl], cd_c[t_sl], rm_c[t_sl], cm_c[t_sl], f_path)
                                    if scale_f > 1:
                                        stats["n_elements_compared"] = pre_el_f + (stats["n_elements_compared"] - pre_el_f) * scale_f
                                    return
                        valid_r = rd_c[~rm_c]
                        valid_c = cd_c[~cm_c]
                        _walk(valid_r, valid_c, f_path, skip_device_check=True, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
                    if scale_f > 1:
                        stats["n_elements_compared"] = pre_el_f + (stats["n_elements_compared"] - pre_el_f) * scale_f

                _walk_masked_fields(r.data, c.data, r.mask, c.mask, f"{path}.valid_data")
                return
            _walk(r.data, c.data, f"{path}.data", skip_device_check=True, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
            return

        if isinstance(r, _FrozenCustomObj) or isinstance(c, _FrozenCustomObj):
            if not (isinstance(r, _FrozenCustomObj) and isinstance(c, _FrozenCustomObj)):
                _fail(f"custom object mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if r.cls is not c.cls or r.has_custom_eq != c.has_custom_eq:
                _fail(f"custom object class mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
                return
            if r.unverified_custom_eq or c.unverified_custom_eq or (r.has_custom_eq and (r.val_copy is None or c.val_copy is None)):
                _fail(
                    f"custom object {r.cls.__qualname__} defines custom __eq__ with reachable tensors or uncopyable state at {path}; cannot verify equality"
                )
                return
            if r.has_custom_eq:
                if not _safe_eq(r.val_copy, c.val_copy):
                    _fail(f"custom object __eq__ mismatch at {path}: {r.cls.__qualname__}")
                    return
            if [k for k, _ in r.attrs] != [k for k, _ in c.attrs]:
                _fail(f"custom object attr keys mismatch at {path}: {r.cls.__qualname__}")
                return
            stats["n_metadata_leaves"] += 1
            for (ak, rv), (_, cv) in zip(r.attrs, c.attrs):
                _walk(rv, cv, f"{path}.{ak}", exact_scalar_keys=exact_scalar_keys)
            return

        if isinstance(r, _FrozenBytearray) or isinstance(c, _FrozenBytearray):
            if not (isinstance(r, _FrozenBytearray) and isinstance(c, _FrozenBytearray)):
                _fail(f"bytearray mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if r.cls is not c.cls or r.has_custom_eq != c.has_custom_eq:
                _fail(f"bytearray subclass mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
                return
            if r.unverified_custom_eq or c.unverified_custom_eq or (r.has_custom_eq and (r.val_copy is None or c.val_copy is None)):
                _fail(f"bytearray subclass {r.cls.__qualname__} defines unverified custom __eq__ at {path}")
                return
            if r.has_custom_eq and not _safe_eq(r.val_copy, c.val_copy):
                _fail(f"bytearray subclass __eq__ mismatch at {path}: {r.cls.__qualname__}")
                return
            if [k for k, _ in r.custom_attrs] != [k for k, _ in c.custom_attrs]:
                _fail(f"bytearray subclass attr keys mismatch at {path}: {r.cls.__qualname__}")
                return
            for (ak, rv_a), (_, cv_a) in zip(r.custom_attrs, c.custom_attrs):
                _walk(rv_a, cv_a, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)
            if r.data != c.data:
                _fail(f"bytearray value mismatch at {path}")
                return
            stats["n_metadata_leaves"] += 1
            return

        def _compare_tensor_leaf(
            r_t: torch.Tensor,
            c_t: torch.Tensor,
            r_dev: str,
            c_dev: str,
            r_cattrs: tuple[tuple[str, Any], ...],
            c_cattrs: tuple[tuple[str, Any], ...],
            t_path: str,
            *,
            t_skip_device_check: bool,
            t_exact_scalar_keys: bool = False,
        ) -> None:
            stats["n_tensors"] += 1
            stats["unique_tensor_pairs_compared"] += 1
            if not t_skip_device_check:
                if require_device_match and r_dev != c_dev:
                    _fail(f"device mismatch at {t_path}: baseline={r_dev} vs candidate={c_dev}")
                    return
                if expected_device is not None:
                    if not _device_matches_target(r_dev, expected_device) or not _device_matches_target(c_dev, expected_device):
                        _fail(f"output device escaped target {expected_device} at {t_path}: baseline={r_dev}, candidate={c_dev}")
                        return
            if tuple(r_t.shape) != tuple(c_t.shape):
                _fail(f"shape mismatch at {t_path}: baseline={tuple(r_t.shape)} vs candidate={tuple(c_t.shape)}")
                return
            if require_dtype_match and r_t.dtype != c_t.dtype:
                _fail(f"dtype mismatch at {t_path}: baseline={r_t.dtype} vs candidate={c_t.dtype}")
                return
            if (
                (r_t.is_complex() != c_t.is_complex())
                or (r_t.is_floating_point() != c_t.is_floating_point())
                or ((r_t.dtype == torch.bool) != (c_t.dtype == torch.bool))
            ):
                _fail(f"dtype category mismatch at {t_path}: baseline={r_t.dtype} vs candidate={c_t.dtype}")
                return
            if r_cattrs or c_cattrs:
                if [k for k, _ in r_cattrs] != [k for k, _ in c_cattrs]:
                    _fail(f"tensor custom_attrs keys mismatch at {t_path}: {[k for k, _ in r_cattrs]} vs {[k for k, _ in c_cattrs]}")
                    return
                for (ak, rv_a), (_, cv_a) in zip(r_cattrs, c_cattrs):
                    _walk(rv_a, cv_a, f"{t_path}.<attr:{ak}>", exact_scalar_keys=t_exact_scalar_keys)
            if r_t.numel() == 0:
                return
            stats["n_elements_compared"] += int(r_t.numel())
            r_sub, c_sub = r_t, c_t
            if r_sub.numel() > 1 and r_sub.layout == torch.strided and c_sub.layout == torch.strided:
                rsh, rst = r_sub.shape, r_sub.stride()
                csh, cst = c_sub.shape, c_sub.stride()
                if rsh == csh:
                    for ax_z, (d_s, sr_v, sc_v) in enumerate(zip(rsh, rst, cst)):
                        if d_s > 1 and sr_v == 0 and sc_v == 0:
                            r_sub = r_sub.narrow(ax_z, 0, 1)
                            c_sub = c_sub.narrow(ax_z, 0, 1)
            _CHUNK_CMP = 1_048_576

            def _cmp_chunk(rv: torch.Tensor, cv: torch.Tensor) -> bool:
                if rv.numel() > 2 * _CHUNK_CMP:
                    for ax_c, d_sz in enumerate(rv.shape):
                        if d_sz > 1:
                            sub_st = max(1, rv.numel() // d_sz)
                            step_c = max(1, _CHUNK_CMP // sub_st)
                            if step_c < d_sz:
                                for off_c in range(0, d_sz, step_c):
                                    ln_c = min(step_c, d_sz - off_c)
                                    if not _cmp_chunk(rv.narrow(ax_c, off_c, ln_c), cv.narrow(ax_c, off_c, ln_c)):
                                        return False
                                return True
                rc = rv.detach().cpu()
                cc = cv.detach().cpu()

                if rc.dtype == torch.bool or not (rc.is_floating_point() or rc.is_complex()):
                    if not bool(torch.equal(rc, cc)):
                        _fail(f"exact integer/bool mismatch at {t_path} (dtype={rc.dtype})")
                        return False
                    return True

                if rc.is_complex():
                    if not (
                        bool(torch.isfinite(rc.real).all())
                        and bool(torch.isfinite(rc.imag).all())
                        and bool(torch.isfinite(cc.real).all())
                        and bool(torch.isfinite(cc.imag).all())
                    ):
                        stats["has_nan_or_inf"] = True
                        _fail(f"non-finite (NaN/Inf) complex output at {t_path}")
                        return False
                    r64 = rc.to(torch.complex128)
                    c64 = cc.to(torch.complex128)
                    re_big = (r64.real.abs() > 1e150) | (c64.real.abs() > 1e150)
                    im_big = (r64.imag.abs() > 1e150) | (c64.imag.abs() > 1e150)
                    t_q = torch.tensor(0.25, dtype=torch.float64)
                    t_1 = torch.tensor(1.0, dtype=torch.float64)
                    re_sc = torch.where(re_big, t_q, t_1)
                    im_sc = torch.where(im_big, t_q, t_1)
                    dre_sc = (c64.real * re_sc - r64.real * re_sc).abs()
                    dim_sc = (c64.imag * im_sc - r64.imag * im_sc).abs()
                    if not (bool(torch.isfinite(dre_sc).all()) and bool(torch.isfinite(dim_sc).all())):
                        stats["diff_overflow"] = True
                        _fail(f"complex difference overflow at {t_path}")
                        return False
                    dre_full = torch.where(re_big, dre_sc * 4.0, dre_sc)
                    dim_full = torch.where(im_big, dim_sc * 4.0, dim_sc)
                    diff_big = (dre_full > 1e150) | (dim_full > 1e150) | (~torch.isfinite(dre_full)) | (~torch.isfinite(dim_full))
                    dre_norm = torch.where(diff_big, torch.where(re_big, dre_sc, dre_sc * 0.25), dre_full)
                    dim_norm = torch.where(diff_big, torch.where(im_big, dim_sc, dim_sc * 0.25), dim_full)
                    diff_sc_m = torch.hypot(dre_norm, dim_norm)
                    diff_full = torch.where(diff_big, diff_sc_m * 4.0, diff_sc_m)
                    if not (bool(torch.isfinite(diff_sc_m).all()) and bool(torch.isfinite(diff_full).all())):
                        stats["diff_overflow"] = True
                        _fail(f"complex abs difference overflow at {t_path}")
                        return False
                    cur_abs = float(diff_full.max().item())
                    r_big = (r64.real.abs() > 1e150) | (r64.imag.abs() > 1e150)
                    r_sc_t = torch.where(r_big, t_q, t_1)
                    ref_sc = torch.hypot(r64.real * r_sc_t, r64.imag * r_sc_t)
                    if not bool(torch.isfinite(ref_sc).all()):
                        stats["diff_overflow"] = True
                        _fail(f"complex modulus overflow at {t_path}")
                        return False
                    ref_full = torch.where(r_big, ref_sc * 4.0, ref_sc)
                    t_atol = torch.tensor(float(atol), dtype=torch.float64)
                    t_rtol = torch.tensor(float(rtol), dtype=torch.float64)
                    tol_full = t_atol + t_rtol * ref_full
                    use_sc_cmp = (r_big & (rtol > 0.0) & (diff_big | (~torch.isfinite(tol_full))))
                    diff_sc = torch.where(use_sc_cmp, torch.where(diff_big, diff_sc_m, diff_full * 0.25), diff_full)
                    tol_sc = torch.where(use_sc_cmp, t_atol * 0.25 + t_rtol * ref_sc, tol_full)
                    rel_den = torch.where(r_big, torch.maximum(ref_sc, torch.tensor(0.25e-12, dtype=torch.float64)), torch.maximum(ref_sc, torch.tensor(1e-12, dtype=torch.float64)))
                    d_for_rel = torch.where(r_big, torch.where(diff_big, diff_sc_m, diff_full * 0.25), diff_full)
                    cur_rel = float((d_for_rel / rel_den).max().item())
                    if math.isfinite(cur_abs):
                        stats["max_abs_diff"] = max(stats["max_abs_diff"], cur_abs)
                    else:
                        stats["diff_overflow"] = True
                        _fail(f"complex abs difference overflow at {t_path}")
                        return False
                    if math.isfinite(cur_rel):
                        stats["max_rel_diff"] = max(stats["max_rel_diff"], cur_rel)
                    else:
                        stats["diff_overflow"] = True
                        _fail(f"complex relative difference overflow at {t_path}")
                        return False
                    nz_c = diff_sc > 0
                    if bool(nz_c.any()):
                        if bool((nz_c & (tol_sc <= 0)).any()):
                            stats["norm_violation_inf"] = True
                        else:
                            nv_c = float((diff_sc[nz_c] / tol_sc[nz_c]).max().item())
                            if math.isfinite(nv_c):
                                stats["max_norm_violation"] = max(stats["max_norm_violation"], nv_c)
                            else:
                                stats["norm_violation_inf"] = True
                    if not bool((diff_sc <= tol_sc).all()):
                        _fail(f"complex allclose failed at {t_path} (max_abs={cur_abs:.4g}, rtol={rtol}, atol={atol})")
                        return False
                    return True

                if not bool(torch.isfinite(rc).all()) or not bool(torch.isfinite(cc).all()):
                    stats["has_nan_or_inf"] = True
                    _fail(f"non-finite (NaN/Inf) float output at {t_path}")
                    return False
                r64 = rc.to(torch.float64)
                c64 = cc.to(torch.float64)
                diff = (c64 - r64).abs()
                if not bool(torch.isfinite(diff).all()):
                    stats["diff_overflow"] = True
                    _fail(f"float difference overflow (finite extreme values) at {t_path}")
                    return False
                cur_abs = float(diff.max().item())
                cur_rel = float((diff / r64.abs().clamp(min=1e-12)).max().item())
                if math.isfinite(cur_abs):
                    stats["max_abs_diff"] = max(stats["max_abs_diff"], cur_abs)
                else:
                    stats["diff_overflow"] = True
                    _fail(f"float abs difference overflow at {t_path}")
                    return False
                if math.isfinite(cur_rel):
                    stats["max_rel_diff"] = max(stats["max_rel_diff"], cur_rel)
                else:
                    stats["diff_overflow"] = True
                    _fail(f"float relative difference overflow at {t_path}")
                    return False
                _record_norm_v_tensor(diff, r64.abs())
                if not bool(torch.allclose(c64, r64, rtol=rtol, atol=atol)):
                    _fail(f"allclose failed at {t_path} (max_abs={cur_abs:.4g}, rtol={rtol}, atol={atol})")
                    return False
                return True

            return bool(_cmp_chunk(r_sub, c_sub))

        r_is_t = isinstance(r, _FrozenTensor) or torch.is_tensor(r)
        c_is_t = isinstance(c, _FrozenTensor) or torch.is_tensor(c)
        if r_is_t or c_is_t:
            if not (r_is_t and c_is_t):
                _fail(f"type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            r_is_param = r.orig_is_parameter if isinstance(r, _FrozenTensor) else (type(r) is nn.Parameter)
            c_is_param = c.orig_is_parameter if isinstance(c, _FrozenTensor) else (type(c) is nn.Parameter)
            if r_is_param != c_is_param:
                _fail(f"tensor Parameter class mismatch at {path}: {r_is_param} vs {c_is_param}")
                return
            r_req_grad = r.orig_requires_grad if isinstance(r, _FrozenTensor) else bool(r.requires_grad)
            c_req_grad = c.orig_requires_grad if isinstance(c, _FrozenTensor) else bool(c.requires_grad)
            if r_req_grad != c_req_grad:
                _fail(f"tensor requires_grad mismatch at {path}: {r_req_grad} vs {c_req_grad}")
                return
            r_is_conj = r.orig_is_conj if isinstance(r, _FrozenTensor) else bool(r.is_conj())
            c_is_conj = c.orig_is_conj if isinstance(c, _FrozenTensor) else bool(c.is_conj())
            if r_is_conj != c_is_conj:
                _fail(f"tensor is_conj mismatch at {path}: {r_is_conj} vs {c_is_conj}")
                return
            r_is_neg = r.orig_is_neg if isinstance(r, _FrozenTensor) else bool(r.is_neg())
            c_is_neg = c.orig_is_neg if isinstance(c, _FrozenTensor) else bool(c.is_neg())
            if r_is_neg != c_is_neg:
                _fail(f"tensor is_neg mismatch at {path}: {r_is_neg} vs {c_is_neg}")
                return
            r_dev = r.orig_device if isinstance(r, _FrozenTensor) else str(r.device)
            c_dev = c.orig_device if isinstance(c, _FrozenTensor) else str(c.device)
            r_t = r.tensor if isinstance(r, _FrozenTensor) else r
            c_t = c.tensor if isinstance(c, _FrozenTensor) else c
            r_cattrs = (
                r.custom_attrs
                if isinstance(r, _FrozenTensor)
                else (
                    tuple((str(ak), av) for ak, av in sorted(_iter_instance_attr_items(r, skip_nn_internal=False), key=lambda kv: str(kv[0])))
                    if _object_has_custom_instance_attrs_or_slots(r)
                    else ()
                )
            )
            c_cattrs = (
                c.custom_attrs
                if isinstance(c, _FrozenTensor)
                else (
                    tuple((str(ak), av) for ak, av in sorted(_iter_instance_attr_items(c, skip_nn_internal=False), key=lambda kv: str(kv[0])))
                    if _object_has_custom_instance_attrs_or_slots(c)
                    else ()
                )
            )
            _compare_tensor_leaf(
                r_t,
                c_t,
                r_dev,
                c_dev,
                r_cattrs,
                c_cattrs,
                path,
                t_skip_device_check=skip_device_check,
                t_exact_scalar_keys=exact_scalar_keys,
            )
            r_grad = r.orig_grad if isinstance(r, _FrozenTensor) else r.grad
            c_grad = c.orig_grad if isinstance(c, _FrozenTensor) else c.grad
            if (r_grad is None) != (c_grad is None):
                _fail(f"tensor grad presence mismatch at {path}: {r_grad is not None} vs {c_grad is not None}")
                return
            if r_grad is not None:
                _walk(r_grad, c_grad, f"{path}.grad", skip_device_check=skip_device_check, exact_scalar_keys=exact_scalar_keys)
            return

        # Raw non-frozen Python containers (if caller invokes _compare_output_trees directly)
        if isinstance(r, tuple) or isinstance(c, tuple):
            if type(r) is not type(c) or _static_namedtuple_fields(type(r)) != _static_namedtuple_fields(type(c)) or _static_len(r) != _static_len(c):
                _fail(f"tuple mismatch at {path}")
                return
            _compare_raw_sub_cattrs(r, c, path, False, exact_scalar_keys=exact_scalar_keys)
            for idx, (rv, cv) in enumerate(zip(_static_seq_iter(r), _static_seq_iter(c))):
                _walk(rv, cv, f"{path}[{idx}]", exact_scalar_keys=exact_scalar_keys)
            return
        if isinstance(r, list) or isinstance(c, list):
            if type(r) is not type(c) or _static_len(r) != _static_len(c):
                _fail(f"list mismatch at {path}")
                return
            _compare_raw_sub_cattrs(r, c, path, False, exact_scalar_keys=exact_scalar_keys)
            for idx, (rv, cv) in enumerate(zip(_static_seq_iter(r), _static_seq_iter(c))):
                _walk(rv, cv, f"{path}[{idx}]", exact_scalar_keys=exact_scalar_keys)
            return
        if isinstance(r, collections.deque) or isinstance(c, collections.deque):
            if type(r) is not type(c) or _static_deque_maxlen(r) != _static_deque_maxlen(c) or _static_len(r) != _static_len(c):
                _fail(f"deque mismatch at {path}")
                return
            _compare_raw_sub_cattrs(r, c, path, False, exact_scalar_keys=exact_scalar_keys)
            for idx, (rv, cv) in enumerate(zip(_static_seq_iter(r), _static_seq_iter(c))):
                _walk(rv, cv, f"{path}[{idx}]", exact_scalar_keys=exact_scalar_keys)
            return
        if isinstance(r, (set, frozenset)) or isinstance(c, (set, frozenset)):
            if type(r) is not type(c):
                _fail(f"set type mismatch at {path}")
                return
            _compare_raw_sub_cattrs(r, c, path, False, exact_scalar_keys=exact_scalar_keys)
            r_el = list(_static_seq_iter(r))
            c_el = list(_static_seq_iter(c))
            if any(_contains_tensor(v) for v in r_el) or any(_contains_tensor(v) for v in c_el):
                _fail(f"unordered {type(r).__name__} containing tensors at {path} cannot be deterministically compared for parity")
                return
            r_s = {_typed_key(v) for v in r_el}
            c_s = {_typed_key(v) for v in c_el}
            if len(r_s) != len(r_el) or len(c_s) != len(c_el):
                _fail(f"{type(r).__name__} contains colliding/indistinguishable keys (e.g. multiple NaN elements) at {path}")
                return
            if len(r_el) != len(c_el) or r_s != c_s:
                _fail(f"{type(r).__name__} typed-member mismatch at {path}")
                return
            stats["n_metadata_leaves"] += 1
            return
        if isinstance(r, dict) or isinstance(c, dict):
            if type(r) is not type(c):
                _fail(f"dict type mismatch at {path}")
                return
            if isinstance(r, collections.defaultdict) and r.default_factory != c.default_factory:
                _fail(f"defaultdict factory mismatch at {path}: {r.default_factory!r} vs {c.default_factory!r}")
                return
            _compare_raw_sub_cattrs(r, c, path, True, exact_scalar_keys=exact_scalar_keys)
            r_items_raw = list(_static_dict_items(r))
            c_items_raw = list(_static_dict_items(c))
            if any(_contains_tensor(k) for k, _ in r_items_raw) or any(_contains_tensor(k) for k, _ in c_items_raw):
                if len(r_items_raw) != len(c_items_raw):
                    _fail(f"tensor-key dict length mismatch at {path}: {len(r_items_raw)} vs {len(c_items_raw)}")
                    return
                seen_rr_nt: set[Any] = set()
                seen_cc_nt: set[Any] = set()
                for idx, ((rk, rv), (ck, cv)) in enumerate(zip(r_items_raw, c_items_raw)):
                    r_ht = _contains_tensor(rk)
                    c_ht = _contains_tensor(ck)
                    if r_ht != c_ht:
                        _fail(f"tensor-key dict key category mismatch at {path}.key[{idx}]")
                        return
                    if not r_ht:
                        tk_r, tk_c = _typed_key(rk), _typed_key(ck)
                        if tk_r in seen_rr_nt or tk_c in seen_cc_nt:
                            _fail(f"tensor-key dict contains colliding ordinary keys at {path}")
                            return
                        seen_rr_nt.add(tk_r)
                        seen_cc_nt.add(tk_c)
                        if tk_r != tk_c:
                            _fail(f"tensor-key dict ordinary key mismatch at {path}.key[{idx}]: {tk_r!r} vs {tk_c!r}")
                            return
                    else:
                        _walk(rk, ck, f"{path}.key[{idx}]", exact_scalar_keys=True)
                    _walk(rv, cv, f"{path}.val[{idx}]", exact_scalar_keys=exact_scalar_keys)
                return
            if isinstance(r, collections.OrderedDict):
                r_seq = [(_typed_key(k), v) for k, v in r_items_raw]
                c_seq = [(_typed_key(k), v) for k, v in c_items_raw]
                if len(r_seq) != len(c_seq):
                    _fail(f"OrderedDict length mismatch at {path}")
                    return
                r_od_keys_raw = [rk for rk, _ in r_seq]
                c_od_keys_raw = [ck for ck, _ in c_seq]
                if len(set(r_od_keys_raw)) != len(r_od_keys_raw) or len(set(c_od_keys_raw)) != len(c_od_keys_raw):
                    _fail(f"OrderedDict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}")
                    return
                for (rk, rv), (ck, cv) in zip(r_seq, c_seq):
                    if rk != ck:
                        _fail(f"OrderedDict key/order mismatch at {path}: {rk!r} vs {ck!r}")
                        return
                    _walk(rv, cv, f"{path}[{rk!r}]", exact_scalar_keys=exact_scalar_keys)
                return
            r_tk = {_typed_key(k): v for k, v in r_items_raw}
            c_tk = {_typed_key(k): v for k, v in c_items_raw}
            if len(r_tk) != len(r_items_raw) or len(c_tk) != len(c_items_raw):
                _fail(f"dict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}")
                return
            if set(r_tk.keys()) != set(c_tk.keys()):
                _fail(f"dict typed-keys mismatch at {path}")
                return
            for tk in sorted(r_tk.keys(), key=_typed_key_sort_key):
                _walk(r_tk[tk], c_tk[tk], f"{path}[{tk!r}]", exact_scalar_keys=exact_scalar_keys)
            return

        # Explicit NumPy ndarray & scalar handling (preserves extended longdouble/clongdouble precision AND exact ndarray aliases without temp tensor ID reuse!)
        np_mod = sys.modules.get("numpy")
        if isinstance(r, _FrozenNdarray) or isinstance(c, _FrozenNdarray):
            if not (isinstance(r, _FrozenNdarray) and isinstance(c, _FrozenNdarray)):
                _fail(f"ndarray type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            r_arr = r.array
            c_arr = c.array
            r_is_nd = True
        elif np_mod is not None and (isinstance(r, np_mod.ndarray) or isinstance(c, np_mod.ndarray)):
            if not (isinstance(r, np_mod.ndarray) and isinstance(c, np_mod.ndarray)):
                _fail(f"ndarray type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if type(r) is not type(c):
                _fail(f"ndarray subclass mismatch at {path}: {type(r).__qualname__} vs {type(c).__qualname__}")
                return
            if type(r) is not np_mod.ndarray:
                _walk(_freeze_to_cpu(r), _freeze_to_cpu(c), path, skip_device_check=skip_device_check, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
                return
            r_arr = r
            c_arr = c
            r_is_nd = True
        else:
            r_arr = None
            c_arr = None
            r_is_nd = False
        if r_is_nd:
            if r_arr.shape != c_arr.shape:
                _fail(f"ndarray shape mismatch at {path}: {r_arr.shape} vs {c_arr.shape}")
                return
            if require_dtype_match and r_arr.dtype != c_arr.dtype:
                _fail(f"ndarray dtype mismatch at {path}: {r_arr.dtype} vs {c_arr.dtype}")
                return
            r_names_a = getattr(r_arr.dtype, "names", None)
            c_names_a = getattr(c_arr.dtype, "names", None)
            if bool(r_names_a) != bool(c_names_a) or (r_names_a and r_names_a != c_names_a):
                _fail(f"ndarray structured field names mismatch at {path}: {r_names_a} vs {c_names_a}")
                return
            if require_dtype_match and r_names_a and _serialize_np_dtype_metadata_safe(r_arr.dtype) != _serialize_np_dtype_metadata_safe(c_arr.dtype):
                _fail(f"ndarray structured dtype mismatch at {path}: {r_arr.dtype!r} vs {c_arr.dtype!r}")
                return
            if not r_names_a:
                def _np_dt_cat(dt_o: Any) -> str:
                    k_c = getattr(dt_o, "kind", "")
                    if k_c == "b":
                        return "bool"
                    if k_c in ("i", "u"):
                        return "int"
                    if k_c == "f":
                        return "float"
                    if k_c == "c":
                        return "complex"
                    nm_c = str(dt_o).lower()
                    if any(tok in nm_c for tok in ("float", "bfloat", "fp8", "fp4")):
                        return "float"
                    if "complex" in nm_c:
                        return "complex"
                    return f"other:{k_c}:{nm_c}"

                if _np_dt_cat(r_arr.dtype) != _np_dt_cat(c_arr.dtype):
                    _fail(f"ndarray dtype category mismatch at {path}: {r_arr.dtype} vs {c_arr.dtype}")
                    return
            r_wr = r.orig_writeable if isinstance(r, _FrozenNdarray) else bool(r_arr.flags.writeable)
            c_wr = c.orig_writeable if isinstance(c, _FrozenNdarray) else bool(c_arr.flags.writeable)
            r_al = r.orig_aligned if isinstance(r, _FrozenNdarray) else bool(r_arr.flags.aligned)
            c_al = c.orig_aligned if isinstance(c, _FrozenNdarray) else bool(c_arr.flags.aligned)
            if r_wr != c_wr or r_al != c_al:
                _fail(f"ndarray flags mismatch at {path}: writeable/aligned=({r_wr}, {r_al}) vs ({c_wr}, {c_al})")
                return
            r_cmp_arr, c_cmp_arr = r_arr, c_arr
            if r_arr.size > 1 and any(d > 1 and sr == 0 and sc == 0 for d, sr, sc in zip(r_arr.shape, r_arr.strides, c_arr.strides)):
                idx_sl_nd = tuple(slice(0, 1) if (d > 1 and sr == 0 and sc == 0) else slice(None) for d, sr, sc in zip(r_arr.shape, r_arr.strides, c_arr.strides))
                r_cmp_arr = r_arr[idx_sl_nd]
                c_cmp_arr = c_arr[idx_sl_nd]
            if r_names_a:
                if r_arr.size == 0:
                    return
                pre_el_st = stats["n_elements_compared"]
                for fn_a in r_names_a:
                    _walk(r_cmp_arr[fn_a], c_cmp_arr[fn_a], f"{path}[{fn_a!r}]", skip_device_check=True, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
                if r_cmp_arr.size != r_arr.size and r_cmp_arr.size > 0:
                    stats["n_elements_compared"] = pre_el_st + (stats["n_elements_compared"] - pre_el_st) * (int(r_arr.size) // int(r_cmp_arr.size))
                return
            is_ext_f = (r_arr.dtype.kind == "f" and r_arr.dtype.itemsize > 8) or (c_arr.dtype.kind == "f" and c_arr.dtype.itemsize > 8)
            is_ext_c = (r_arr.dtype.kind == "c" and r_arr.dtype.itemsize > 16) or (c_arr.dtype.kind == "c" and c_arr.dtype.itemsize > 16)

            def _iter_ndarray_chunks(ra: Any, ca: Any, max_elems: int = 2_097_152) -> Any:
                if ra.size > max_elems:
                    split_ax = None
                    best_dim = 1
                    for ax_i, d_sz in enumerate(ra.shape):
                        if d_sz > best_dim:
                            best_dim = d_sz
                            split_ax = ax_i
                    if split_ax is not None and best_dim > 1:
                        sub_st = max(1, ra.size // best_dim)
                        step_np = max(1, max_elems // sub_st)
                        if step_np < best_dim:
                            for off_np in range(0, best_dim, step_np):
                                sl_t = tuple(slice(off_np, min(best_dim, off_np + step_np)) if i == split_ax else slice(None) for i in range(ra.ndim))
                                yield from _iter_ndarray_chunks(ra[sl_t], ca[sl_t], max_elems)
                            return
                yield ra, ca

            if is_ext_f or is_ext_c:
                stats["n_tensors"] += 1
                stats["unique_tensor_pairs_compared"] += 1
                if r_arr.size == 0:
                    return
                stats["n_elements_compared"] += int(r_arr.size)
                if np_mod is None:
                    _fail(f"numpy unavailable for extended dtype comparison at {path}")
                    return
                if is_ext_c:
                    half_thr_np = np_mod.finfo(r_cmp_arr.real.dtype).max * np_mod.asarray(0.25, dtype=r_cmp_arr.real.dtype)
                    one_np = np_mod.asarray(1.0, dtype=r_cmp_arr.real.dtype)
                    q_np = np_mod.asarray(0.25, dtype=r_cmp_arr.real.dtype)
                    inv_np = np_mod.asarray(4.0, dtype=r_cmp_arr.real.dtype)
                    for r_ch, c_ch in _iter_ndarray_chunks(r_cmp_arr, c_cmp_arr):
                        if not (bool(np_mod.isfinite(r_ch.real).all()) and bool(np_mod.isfinite(r_ch.imag).all()) and bool(np_mod.isfinite(c_ch.real).all()) and bool(np_mod.isfinite(c_ch.imag).all())):
                            stats["has_nan_or_inf"] = True
                            _fail(f"non-finite extended complex ndarray at {path}")
                            return
                        re_mask = (np_mod.abs(r_ch.real) > half_thr_np) | (np_mod.abs(c_ch.real) > half_thr_np)
                        im_mask = (np_mod.abs(r_ch.imag) > half_thr_np) | (np_mod.abs(c_ch.imag) > half_thr_np)
                        re_sc_np = np_mod.where(re_mask, q_np, one_np)
                        im_sc_np = np_mod.where(im_mask, q_np, one_np)
                        dr_sc = np_mod.abs(c_ch.real * re_sc_np - r_ch.real * re_sc_np)
                        di_sc = np_mod.abs(c_ch.imag * im_sc_np - r_ch.imag * im_sc_np)
                        if not (bool(np_mod.isfinite(dr_sc).all()) and bool(np_mod.isfinite(di_sc).all())):
                            stats["diff_overflow"] = True
                            _fail(f"extended complex ndarray diff overflow at {path}")
                            return
                        dr_full = np_mod.where(re_mask, dr_sc * inv_np, dr_sc)
                        di_full = np_mod.where(im_mask, di_sc * inv_np, di_sc)
                        diff_big_np = (dr_full > half_thr_np) | (di_full > half_thr_np) | (~np_mod.isfinite(dr_full)) | (~np_mod.isfinite(di_full))
                        dr_norm = np_mod.where(diff_big_np, np_mod.where(re_mask, dr_sc, dr_sc * q_np), dr_full)
                        di_norm = np_mod.where(diff_big_np, np_mod.where(im_mask, di_sc, di_sc * q_np), di_full)
                        ad_sc_m = np_mod.hypot(dr_norm, di_norm)
                        ad_ext_full = np_mod.where(diff_big_np, ad_sc_m * inv_np, ad_sc_m)
                        if not (bool(np_mod.isfinite(ad_sc_m).all()) and bool(np_mod.isfinite(ad_ext_full).all())):
                            stats["diff_overflow"] = True
                            _fail(f"extended complex ndarray modulus overflow at {path}")
                            return
                        r_big_np = (np_mod.abs(r_ch.real) > half_thr_np) | (np_mod.abs(r_ch.imag) > half_thr_np)
                        r_sc_arr = np_mod.where(r_big_np, q_np, one_np)
                        ref_abs_sc = np_mod.hypot(r_ch.real * r_sc_arr, r_ch.imag * r_sc_arr)
                        if not bool(np_mod.isfinite(ref_abs_sc).all()):
                            stats["diff_overflow"] = True
                            _fail(f"extended complex ndarray ref modulus overflow at {path}")
                            return
                        ref_full_np = np_mod.where(r_big_np, ref_abs_sc * inv_np, ref_abs_sc)
                        max_ad_full = np_mod.max(ad_ext_full)
                        cur_abs = float(max_ad_full)
                        if cur_abs == 0.0 and bool(max_ad_full > 0):
                            cur_abs = math.nextafter(0.0, 1.0)
                        rel_den_np = np_mod.maximum(ref_abs_sc, np_mod.where(r_big_np, q_np, one_np) * np_mod.asarray(1e-12, dtype=ad_sc_m.dtype))
                        d_rel_np = np_mod.where(r_big_np, np_mod.where(diff_big_np, ad_sc_m, ad_ext_full * q_np), ad_ext_full)
                        cur_rel = float(np_mod.max(d_rel_np / rel_den_np))
                        if math.isfinite(cur_abs):
                            stats["max_abs_diff"] = max(stats["max_abs_diff"], cur_abs)
                        else:
                            stats["diff_overflow"] = True
                            _fail(f"extended complex ndarray abs diff overflow at {path}")
                            return
                        if math.isfinite(cur_rel):
                            stats["max_rel_diff"] = max(stats["max_rel_diff"], cur_rel)
                        else:
                            stats["diff_overflow"] = True
                            _fail(f"extended complex ndarray rel diff overflow at {path}")
                            return
                        tol_full_np = np_mod.asarray(atol, dtype=ad_sc_m.dtype) + np_mod.asarray(rtol, dtype=ad_sc_m.dtype) * ref_full_np
                        use_sc_np = (r_big_np & (rtol > 0.0) & (diff_big_np | (~np_mod.isfinite(tol_full_np))))
                        ad_sc = np_mod.where(use_sc_np, np_mod.where(diff_big_np, ad_sc_m, ad_ext_full * q_np), ad_ext_full)
                        tol_sc = np_mod.where(use_sc_np, np_mod.asarray(atol, dtype=ad_sc_m.dtype) * q_np + np_mod.asarray(rtol, dtype=ad_sc_m.dtype) * ref_abs_sc, tol_full_np)
                        nz_p = ad_sc > 0
                        if bool(nz_p.any()):
                            if bool((nz_p & (tol_sc <= 0)).any()):
                                stats["norm_violation_inf"] = True
                            else:
                                nv_p = float(np_mod.max(ad_sc[nz_p] / tol_sc[nz_p]))
                                if math.isfinite(nv_p):
                                    stats["max_norm_violation"] = max(stats["max_norm_violation"], nv_p)
                                else:
                                    stats["norm_violation_inf"] = True
                        if not bool((ad_sc <= tol_sc).all()):
                            _fail(f"extended complex ndarray mismatch at {path}")
                            return
                    return
                for r_ch, c_ch in _iter_ndarray_chunks(r_cmp_arr, c_cmp_arr):
                    if not (bool(np_mod.isfinite(r_ch).all()) and bool(np_mod.isfinite(c_ch).all())):
                        stats["has_nan_or_inf"] = True
                        _fail(f"non-finite extended float ndarray at {path}")
                        return
                    diff_arr = np_mod.abs(c_ch - r_ch)
                    if not bool(np_mod.isfinite(diff_arr).all()):
                        stats["diff_overflow"] = True
                        _fail(f"extended float ndarray diff overflow at {path}")
                        return
                    max_df_ext = np_mod.max(diff_arr)
                    cur_abs = float(max_df_ext)
                    if cur_abs == 0.0 and bool(max_df_ext > 0):
                        cur_abs = math.nextafter(0.0, 1.0)
                    cur_rel = float(np_mod.max(diff_arr / np_mod.maximum(np_mod.abs(r_ch), 1e-12)))
                    if math.isfinite(cur_abs):
                        stats["max_abs_diff"] = max(stats["max_abs_diff"], cur_abs)
                    else:
                        stats["diff_overflow"] = True
                        _fail(f"extended float ndarray abs diff overflow at {path}")
                        return
                    if math.isfinite(cur_rel):
                        stats["max_rel_diff"] = max(stats["max_rel_diff"], cur_rel)
                    else:
                        stats["diff_overflow"] = True
                        _fail(f"extended float ndarray rel diff overflow at {path}")
                        return
                    tol_arr = np_mod.asarray(atol, dtype=diff_arr.dtype) + np_mod.asarray(rtol, dtype=diff_arr.dtype) * np_mod.abs(r_ch)
                    nz_f = diff_arr > 0
                    if bool(nz_f.any()):
                        if bool((nz_f & (tol_arr <= 0)).any()):
                            stats["norm_violation_inf"] = True
                        else:
                            nv_f = float(np_mod.max(diff_arr[nz_f] / tol_arr[nz_f]))
                            if math.isfinite(nv_f):
                                stats["max_norm_violation"] = max(stats["max_norm_violation"], nv_f)
                            else:
                                stats["norm_violation_inf"] = True
                    if not bool((diff_arr <= tol_arr).all()):
                        _fail(f"extended float ndarray mismatch at {path}")
                        return
                return
            def _to_native_torch_chunk(arr_c: Any) -> torch.Tensor:
                dt_c = arr_c.dtype
                if getattr(dt_c, "byteorder", "=") not in ("=", "|") and not getattr(dt_c, "isnative", True):
                    arr_native = arr_c.astype(dt_c.newbyteorder("="), copy=True)
                else:
                    arr_native = arr_c.copy()
                return torch.from_numpy(arr_native)

            try:
                pre_n_t_nd = stats["n_tensors"]
                pre_u_t_nd = stats["unique_tensor_pairs_compared"]
                pre_el_nd = stats["n_elements_compared"]
                for r_ch, c_ch in _iter_ndarray_chunks(r_cmp_arr, c_cmp_arr):
                    ok_ch = _compare_tensor_leaf(
                        _to_native_torch_chunk(r_ch),
                        _to_native_torch_chunk(c_ch),
                        "cpu",
                        "cpu",
                        (),
                        (),
                        path,
                        t_skip_device_check=True,
                    )
                    stats["n_tensors"] = pre_n_t_nd + 1
                    stats["unique_tensor_pairs_compared"] = pre_u_t_nd + 1
                    if not ok_ch:
                        break
                if r_cmp_arr.size != r_arr.size:
                    stats["n_elements_compared"] = pre_el_nd + int(r_arr.size)
            except Exception as exc:
                _fail(f"unsupported ndarray dtype at {path}: {exc}")
            return
        if np_mod is not None:
            if isinstance(r, np_mod.generic) or isinstance(c, np_mod.generic):
                if (isinstance(r, np_mod.generic) and not _is_exact_np_scalar(r, np_mod)) or (
                    isinstance(c, np_mod.generic) and not _is_exact_np_scalar(c, np_mod)
                ):
                    if type(r) is not type(c):
                        _fail(f"numpy scalar subclass mismatch at {path}: {type(r).__qualname__} vs {type(c).__qualname__}")
                        return
                    _walk(_freeze_to_cpu(r), _freeze_to_cpu(c), path, skip_device_check=skip_device_check, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
                    return
                if require_dtype_match and type(r) is not type(c):
                    _fail(f"numpy scalar dtype mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                    return
                if isinstance(r, np_mod.void) or isinstance(c, np_mod.void):
                    if not (isinstance(r, np_mod.void) and isinstance(c, np_mod.void)):
                        _fail(f"numpy structured/void scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                        return
                    if r.dtype.names != c.dtype.names:
                        _fail(f"numpy structured scalar field names mismatch at {path}: {r.dtype.names} vs {c.dtype.names}")
                        return
                    if require_dtype_match and (
                        r.dtype != c.dtype
                        or _serialize_np_dtype_metadata_safe(r.dtype) != _serialize_np_dtype_metadata_safe(c.dtype)
                    ):
                        _fail(f"numpy structured scalar dtype mismatch at {path}: {r.dtype!r} vs {c.dtype!r}")
                        return
                    if r.dtype.names:
                        for fn_np in r.dtype.names:
                            _walk(r[fn_np], c[fn_np], f"{path}[{fn_np!r}]", skip_device_check=True, exact_scalar_keys=exact_scalar_keys)
                        return
                    rb_void, cb_void = bytes(r), bytes(c)
                    if len(rb_void) != len(cb_void) or rb_void != cb_void:
                        _fail(f"numpy void scalar bytes mismatch at {path}")
                        return
                    stats["n_metadata_leaves"] += 1
                    return
                if isinstance(r, (np_mod.datetime64, np_mod.timedelta64)) or isinstance(c, (np_mod.datetime64, np_mod.timedelta64)):
                    if type(r) is not type(c) or r.dtype != c.dtype:
                        _fail(
                            f"datetime/timedelta unit or type mismatch at {path}: "
                            f"{getattr(r, 'dtype', type(r).__qualname__)!r} vs {getattr(c, 'dtype', type(c).__qualname__)!r}"
                        )
                        return
                    if not bool(_safe_eq(r, c)):
                        _fail(f"datetime/timedelta mismatch at {path}: {r!r} vs {c!r}")
                        return
                    stats["n_metadata_leaves"] += 1
                    return
                # Extended-precision NumPy float/complex scalar comparison WITHOUT float64 truncation (kills R6 P2-06!)
                r_is_ext_f = isinstance(r, np_mod.floating) and getattr(r, "itemsize", 0) > 8
                c_is_ext_f = isinstance(c, np_mod.floating) and getattr(c, "itemsize", 0) > 8
                r_is_ext_c = isinstance(r, np_mod.complexfloating) and getattr(r, "itemsize", 0) > 16
                c_is_ext_c = isinstance(c, np_mod.complexfloating) and getattr(c, "itemsize", 0) > 16
                if r_is_ext_c or c_is_ext_c:
                    if not (isinstance(r, (complex, np_mod.complexfloating)) and isinstance(c, (complex, np_mod.complexfloating))):
                        _fail(f"extended complex scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                        return
                    if not (bool(np_mod.isfinite(r.real)) and bool(np_mod.isfinite(r.imag)) and bool(np_mod.isfinite(c.real)) and bool(np_mod.isfinite(c.imag))):
                        stats["has_nan_or_inf"] = True
                        _fail(f"non-finite extended complex scalar at {path}")
                        return
                    stats["n_numeric_non_tensor_leaves"] += 1
                    dt_r = np_mod.result_type(r.real, c.real, np_mod.longdouble)
                    rr, ri = dt_r.type(r.real), dt_r.type(r.imag)
                    cr, ci = dt_r.type(c.real), dt_r.type(c.imag)
                    half_thr_s = np_mod.finfo(dt_r).max * dt_r.type(0.25)
                    re_over = False
                    if bool(max(abs(cr), abs(rr)) > half_thr_s):
                        dr_q = abs(cr * dt_r.type(0.25) - rr * dt_r.type(0.25))
                        if bool(dr_q > half_thr_s):
                            re_over = True
                            dr_full = dr_q
                        else:
                            dr_full = dr_q * dt_r.type(4.0)
                    else:
                        dr_full = abs(cr - rr)
                        dr_q = dr_full * dt_r.type(0.25)
                    im_over = False
                    if bool(max(abs(ci), abs(ri)) > half_thr_s):
                        di_q = abs(ci * dt_r.type(0.25) - ri * dt_r.type(0.25))
                        if bool(di_q > half_thr_s):
                            im_over = True
                            di_full = di_q
                        else:
                            di_full = di_q * dt_r.type(4.0)
                    else:
                        di_full = abs(ci - ri)
                        di_q = di_full * dt_r.type(0.25)
                    if not (bool(np_mod.isfinite(dr_full)) and bool(np_mod.isfinite(di_full))):
                        stats["diff_overflow"] = True
                        _fail(f"extended complex scalar diff overflow at {path}")
                        return
                    need_diff_sc = re_over or im_over or bool(max(dr_full, di_full) > half_thr_s)
                    q_diff = dt_r.type(0.25) if need_diff_sc else dt_r.type(1.0)
                    ad_sc = np_mod.hypot(dr_q if re_over else dr_full * q_diff, di_q if im_over else di_full * q_diff)
                    need_ref_sc = bool(max(abs(rr), abs(ri)) > half_thr_s)
                    q_ref = dt_r.type(0.25) if need_ref_sc else dt_r.type(1.0)
                    ref_abs_sc = np_mod.hypot(rr * q_ref, ri * q_ref)
                    if not (bool(np_mod.isfinite(ad_sc)) and bool(np_mod.isfinite(ref_abs_sc))):
                        stats["diff_overflow"] = True
                        _fail(f"extended complex scalar modulus overflow at {path}")
                        return
                    ad_ext = ad_sc * (dt_r.type(4.0) if need_diff_sc else dt_r.type(1.0))
                    ad_f = float(ad_ext)
                    if ad_f == 0.0 and bool(ad_sc > 0):
                        ad_f = math.nextafter(0.0, 1.0)
                    if math.isfinite(ad_f):
                        stats["max_abs_diff"] = max(stats["max_abs_diff"], ad_f)
                        if need_diff_sc == need_ref_sc:
                            rel_f = float(ad_sc / max(ref_abs_sc, dt_r.type(1e-12) * q_ref))
                        elif need_diff_sc and not need_ref_sc:
                            rel_f = float((ad_sc * dt_r.type(4.0)) / max(ref_abs_sc, dt_r.type(1e-12)))
                        else:
                            rel_f = float((ad_sc * dt_r.type(0.25)) / max(ref_abs_sc, dt_r.type(1e-12) * dt_r.type(0.25)))
                        if math.isfinite(rel_f):
                            stats["max_rel_diff"] = max(stats["max_rel_diff"], rel_f)
                        else:
                            stats["diff_overflow"] = True
                            _fail(f"extended complex scalar rel diff overflow at {path}")
                    else:
                        stats["diff_overflow"] = True
                        _fail(f"extended complex scalar abs diff overflow at {path}")
                    if exact_scalar_keys:
                        tol_cmp_ad = ad_sc
                        tol_cmp = dt_r.type(0)
                    else:
                        rtol_term_q = dt_r.type(rtol) * ref_abs_sc
                        atol_d = dt_r.type(atol)
                        if need_diff_sc or (need_ref_sc and bool(rtol_term_q * dt_r.type(4.0) > half_thr_s)) or bool(rtol_term_q > half_thr_s) or bool(atol_d > half_thr_s):
                            tol_cmp_ad = ad_sc if need_diff_sc else ad_sc * dt_r.type(0.25)
                            rtol_at_q = rtol_term_q if need_ref_sc else rtol_term_q * dt_r.type(0.25)
                            tol_cmp = atol_d * dt_r.type(0.25) + rtol_at_q
                        else:
                            tol_cmp_ad = ad_sc
                            rtol_at_1 = rtol_term_q * dt_r.type(4.0) if need_ref_sc else rtol_term_q
                            tol_cmp = atol_d + rtol_at_1
                    if bool(ad_sc > 0):
                        if bool(tol_cmp <= 0) or not bool(np_mod.isfinite(tol_cmp)):
                            stats["norm_violation_inf"] = True
                        else:
                            nv_ext = float(tol_cmp_ad / tol_cmp)
                            if math.isfinite(nv_ext):
                                stats["max_norm_violation"] = max(stats["max_norm_violation"], nv_ext)
                            else:
                                stats["norm_violation_inf"] = True
                    if ((cr != rr) or (ci != ri)) if exact_scalar_keys else bool(tol_cmp_ad > tol_cmp):
                        _fail(f"extended complex scalar mismatch at {path}: {r!r} vs {c!r}")
                    return
                if r_is_ext_f or c_is_ext_f:
                    if isinstance(r, (bool, np_mod.bool_)) or isinstance(c, (bool, np_mod.bool_)) or not (isinstance(r, (int, float, np_mod.integer, np_mod.floating)) and isinstance(c, (int, float, np_mod.integer, np_mod.floating))):
                        _fail(f"extended float scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                        return
                    if (
                        (isinstance(r, float) and not math.isfinite(r))
                        or (isinstance(r, np_mod.floating) and not bool(np_mod.isfinite(r)))
                        or (isinstance(c, float) and not math.isfinite(c))
                        or (isinstance(c, np_mod.floating) and not bool(np_mod.isfinite(c)))
                    ):
                        stats["has_nan_or_inf"] = True
                        _fail(f"non-finite extended float scalar at {path}")
                        return
                    stats["n_numeric_non_tensor_leaves"] += 1
                    fr_r = _scalar_to_exact_fraction(r, np_mod)
                    fr_c = _scalar_to_exact_fraction(c, np_mod)
                    diff_fr = abs(fr_c - fr_r)
                    tol_fr = Fraction(0) if exact_scalar_keys else (Fraction.from_float(float(atol)) + Fraction.from_float(float(rtol)) * abs(fr_r))
                    try:
                        ad_f = float(diff_fr)
                        if ad_f == 0.0 and diff_fr > 0:
                            ad_f = math.nextafter(0.0, 1.0)
                        if math.isfinite(ad_f):
                            stats["max_abs_diff"] = max(stats["max_abs_diff"], ad_f)
                            denom_fr = abs(fr_r) if abs(fr_r) > Fraction(1, 10**12) else Fraction(1, 10**12)
                            rel_f = float(diff_fr / denom_fr)
                            if math.isfinite(rel_f):
                                stats["max_rel_diff"] = max(stats["max_rel_diff"], rel_f)
                            else:
                                stats["diff_overflow"] = True
                                _fail(f"extended float scalar rel diff overflow at {path}")
                        else:
                            stats["diff_overflow"] = True
                            _fail(f"extended float scalar abs diff overflow at {path}")
                    except OverflowError:
                        stats["diff_overflow"] = True
                        _fail(f"extended float scalar diff overflow at {path}")
                    if diff_fr > 0:
                        if tol_fr <= 0:
                            stats["norm_violation_inf"] = True
                        else:
                            try:
                                nv_f_ext = float(diff_fr / tol_fr)
                                if math.isfinite(nv_f_ext):
                                    stats["max_norm_violation"] = max(stats["max_norm_violation"], nv_f_ext)
                                else:
                                    stats["norm_violation_inf"] = True
                            except OverflowError:
                                stats["norm_violation_inf"] = True
                    if diff_fr > tol_fr:
                        _fail(f"extended float scalar mismatch at {path}: {r!r} vs {c!r}")
                    return

                def _np_to_py_scalar(sv: Any) -> Any:
                    if not isinstance(sv, np_mod.generic):
                        return sv
                    pv = sv.item()
                    if isinstance(pv, np_mod.generic):
                        if isinstance(pv, np_mod.bool_):
                            return bool(pv)
                        if isinstance(pv, np_mod.complexfloating):
                            return complex(float(pv.real), float(pv.imag))
                        if isinstance(pv, np_mod.floating):
                            return float(pv)
                        if isinstance(pv, np_mod.integer):
                            return int(pv)
                        return str(pv)
                    return pv

                _walk(_np_to_py_scalar(r), _np_to_py_scalar(c), path, skip_device_check=True, exact_scalar_keys=exact_scalar_keys)
                return

        # Strict non-tensor leaf classification (freeze raw Python scalar subclasses like `TaggedInt(int)` first so exact class + attrs are enforced; kills R13 P1-13!)
        if (
            isinstance(r, (int, float, complex, str, bytes))
            and type(r) not in (bool, int, float, complex, str, bytes)
        ) or (
            isinstance(c, (int, float, complex, str, bytes))
            and type(c) not in (bool, int, float, complex, str, bytes)
        ):
            if type(r) is not type(c):
                _fail(f"scalar subclass mismatch at {path}: {type(r).__qualname__} vs {type(c).__qualname__}")
                return
            _walk(_freeze_to_cpu(r), _freeze_to_cpu(c), path, skip_device_check=skip_device_check, exact_scalar_keys=exact_scalar_keys, track_aliases=False)
            return
        if r is None or c is None:
            if not (r is None and c is None):
                _fail(f"None mismatch at {path}: {r!r} vs {c!r}")
            else:
                stats["n_metadata_leaves"] += 1
            return
        if isinstance(r, bool) or isinstance(c, bool):
            if not (isinstance(r, bool) and isinstance(c, bool)) or r is not c:
                _fail(f"bool mismatch at {path}: {r!r} vs {c!r}")
            else:
                stats["n_numeric_non_tensor_leaves"] += 1
            return
        if isinstance(r, complex) or isinstance(c, complex):
            if not (isinstance(r, complex) and isinstance(c, complex)):
                _fail(f"complex scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if not (math.isfinite(r.real) and math.isfinite(r.imag) and math.isfinite(c.real) and math.isfinite(c.imag)):
                stats["has_nan_or_inf"] = True
                _fail(f"non-finite complex scalar at {path}: {r!r} vs {c!r}")
                return
            stats["n_numeric_non_tensor_leaves"] += 1
            half_max_c = sys.float_info.max * 0.25
            re_over_c = False
            if max(abs(r.real), abs(c.real)) > half_max_c:
                dr_q_c = abs(c.real * 0.25 - r.real * 0.25)
                if dr_q_c > half_max_c:
                    re_over_c = True
                    dr_full_c = dr_q_c
                else:
                    dr_full_c = dr_q_c * 4.0
            else:
                dr_full_c = abs(c.real - r.real)
                dr_q_c = dr_full_c * 0.25
            im_over_c = False
            if max(abs(r.imag), abs(c.imag)) > half_max_c:
                di_q_c = abs(c.imag * 0.25 - r.imag * 0.25)
                if di_q_c > half_max_c:
                    im_over_c = True
                    di_full_c = di_q_c
                else:
                    di_full_c = di_q_c * 4.0
            else:
                di_full_c = abs(c.imag - r.imag)
                di_q_c = di_full_c * 0.25
            if not (math.isfinite(dr_full_c) and math.isfinite(di_full_c)):
                stats["diff_overflow"] = True
                _fail(f"complex scalar diff overflow at {path}")
                return
            need_diff_sc_c = re_over_c or im_over_c or (max(dr_full_c, di_full_c) > half_max_c)
            q_diff_c = 0.25 if need_diff_sc_c else 1.0
            ad_sc = math.hypot(dr_q_c if re_over_c else dr_full_c * q_diff_c, di_q_c if im_over_c else di_full_c * q_diff_c)
            need_ref_sc_c = max(abs(r.real), abs(r.imag)) > half_max_c
            q_ref_c = 0.25 if need_ref_sc_c else 1.0
            ref_abs_sc = math.hypot(r.real * q_ref_c, r.imag * q_ref_c)
            if not (math.isfinite(ad_sc) and math.isfinite(ref_abs_sc)):
                stats["diff_overflow"] = True
                _fail(f"complex scalar modulus overflow at {path}")
                return
            if ad_sc == 0.0:
                ad = 0.0
            elif (not need_diff_sc_c) or ad_sc <= half_max_c:
                ad = (4.0 if need_diff_sc_c else 1.0) * ad_sc
            else:
                stats["diff_overflow"] = True
                _fail(f"complex scalar abs overflow at {path}")
                return
            stats["max_abs_diff"] = max(stats["max_abs_diff"], ad)
            if need_diff_sc_c == need_ref_sc_c:
                rel_c = ad_sc / max(ref_abs_sc, 1e-12 * q_ref_c)
            elif need_diff_sc_c and not need_ref_sc_c:
                rel_c = (ad_sc * 4.0) / max(ref_abs_sc, 1e-12)
            else:
                rel_c = (ad_sc * 0.25) / max(ref_abs_sc, 1e-12 * 0.25)
            if math.isfinite(rel_c):
                stats["max_rel_diff"] = max(stats["max_rel_diff"], rel_c)
            else:
                stats["diff_overflow"] = True
                _fail(f"complex scalar relative diff overflow at {path}")
            # Unified complex modulus tolerance `|c - r| <= atol + rtol * |r|` without attenuating tiny components
            if exact_scalar_keys:
                tol_cmp_ad_c = ad_sc
                tol_sc_c = 0.0
            else:
                rtol_term_c = rtol * ref_abs_sc
                if need_diff_sc_c or (need_ref_sc_c and rtol_term_c * 4.0 > half_max_c) or rtol_term_c > half_max_c or atol > half_max_c:
                    tol_cmp_ad_c = ad_sc if need_diff_sc_c else ad_sc * 0.25
                    rtol_at_q_c = rtol_term_c if need_ref_sc_c else rtol_term_c * 0.25
                    tol_sc_c = (atol * 0.25) + rtol_at_q_c
                else:
                    tol_cmp_ad_c = ad_sc
                    rtol_at_1_c = (rtol_term_c * 4.0) if need_ref_sc_c else rtol_term_c
                    tol_sc_c = atol + rtol_at_1_c
            _record_norm_v_scalar(tol_cmp_ad_c, tol_sc_c)
            if (r != c) if exact_scalar_keys else (tol_cmp_ad_c > tol_sc_c):
                _fail(f"complex scalar mismatch at {path}: {r!r} vs {c!r}")
            return
        if isinstance(r, int) and isinstance(c, int):
            stats["n_numeric_non_tensor_leaves"] += 1
            if r != c:
                _fail(f"int mismatch at {path}: {r} vs {c}")
            return
        if isinstance(r, (int, float)) and isinstance(c, (int, float)):
            if require_dtype_match and type(r) is not type(c):
                _fail(f"scalar numeric type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
                return
            if (isinstance(r, float) and not math.isfinite(r)) or (isinstance(c, float) and not math.isfinite(c)):
                stats["has_nan_or_inf"] = True
                _fail(f"non-finite scalar at {path}: {r!r} vs {c!r}")
                return
            stats["n_numeric_non_tensor_leaves"] += 1
            # Exact rational Fraction arithmetic: 100% immune to float53 precision loss AND ambient Decimal context!
            fr = Fraction(r) if isinstance(r, int) else Fraction.from_float(r)
            fc = Fraction(c) if isinstance(c, int) else Fraction.from_float(c)
            ad_frac = abs(fc - fr)
            tol_frac = Fraction(0) if exact_scalar_keys else (Fraction.from_float(atol) + Fraction.from_float(rtol) * abs(fr))
            try:
                ad_f = float(ad_frac)
                if ad_f == 0.0 and ad_frac > 0:
                    ad_f = math.nextafter(0.0, 1.0)
                if math.isfinite(ad_f):
                    stats["max_abs_diff"] = max(stats["max_abs_diff"], ad_f)
                    denom = float(abs(fr)) if abs(fr) > Fraction(1, 10**12) else 1e-12
                    if math.isfinite(denom) and denom > 0:
                        rel_f = ad_f / denom
                        if math.isfinite(rel_f):
                            stats["max_rel_diff"] = max(stats["max_rel_diff"], rel_f)
                        else:
                            stats["diff_overflow"] = True
                            _fail(f"scalar relative diff overflow at {path}")
                    else:
                        stats["diff_overflow"] = True
                        _fail(f"scalar relative denom overflow at {path}")
                else:
                    stats["diff_overflow"] = True
                    _fail(f"scalar abs diff overflow at {path}")
            except OverflowError:
                stats["diff_overflow"] = True
                _fail(f"scalar diff overflow at {path}")
            if ad_frac > 0:
                if tol_frac <= 0:
                    stats["norm_violation_inf"] = True
                else:
                    try:
                        nv_fr = float(ad_frac / tol_frac)
                        if math.isfinite(nv_fr):
                            stats["max_norm_violation"] = max(stats["max_norm_violation"], nv_fr)
                        else:
                            stats["norm_violation_inf"] = True
                    except OverflowError:
                        stats["norm_violation_inf"] = True
            if ad_frac > tol_frac:
                _fail(f"scalar numeric mismatch at {path}: {r!r} vs {c!r}")
            return
        # Pure metadata leaves (strings, inspectable custom objects, etc.) are checked for equality/attrs but NEVER count as numeric evidence!
        if type(r) is type(c):
            if type(r).__eq__ is not object.__eq__ and (_contains_tensor(r) or _contains_tensor(c)):
                _fail(f"custom object {type(r).__qualname__} defines custom __eq__ with reachable tensors at {path}; cannot verify equality")
                return
            if type(r).__eq__ is object.__eq__ and _has_inspectable_python_state(r):
                ia = sorted(_iter_instance_attr_items(r, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                ib = sorted(_iter_instance_attr_items(c, skip_nn_internal=False), key=lambda kv: str(kv[0]))
                if [k for k, _ in ia] != [k for k, _ in ib]:
                    _fail(f"custom leaf attr keys mismatch at {path}: {type(r).__qualname__}")
                    return
                stats["n_metadata_leaves"] += 1
                for (ak, rv_a), (_, cv_a) in zip(ia, ib):
                    _walk(rv_a, cv_a, f"{path}.{ak}")
                return
            if _safe_eq(r, c) and _other_attrs_equal(r, c):
                stats["n_metadata_leaves"] += 1
                return
        _fail(f"uncomparable or mismatched leaf at {path}: {type(r).__name__}({r!r}) vs {type(c).__name__}({c!r})")

    _walk(ref_out, cand_out, "out")

    if (not stats["output_alias_consistent"]) or (not stats["output_storage_alias_consistent"]):
        _fail(
            "output aliasing mismatch between reference and candidate "
            f"(object_alias_consistent={stats['output_alias_consistent']}, "
            f"storage_alias_consistent={stats['output_storage_alias_consistent']})"
        )
    if stats["passed"] and stats["diff_overflow"]:
        _fail("difference overflow prevents verified numerical parity")
    if stats["passed"] and stats["n_elements_compared"] == 0 and stats["n_numeric_non_tensor_leaves"] == 0:
        stats["passed"] = False
        stats["reason"] = "unverifiable: 0 numerical tensor elements or verifiable numeric scalar leaves compared"

    return {
        "passed": bool(stats["passed"]),
        "reason": stats["reason"],
        "n_tensors": stats["n_tensors"],
        "unique_tensor_pairs_compared": stats["unique_tensor_pairs_compared"],
        "n_elements_compared": stats["n_elements_compared"],
        "n_numeric_non_tensor_leaves": stats["n_numeric_non_tensor_leaves"],
        "n_metadata_leaves": stats["n_metadata_leaves"],
        "n_non_tensor_leaves": stats["n_numeric_non_tensor_leaves"],
        "output_alias_consistent": bool(stats["output_alias_consistent"]),
        "output_storage_alias_consistent": bool(stats["output_storage_alias_consistent"]),
        "max_abs_diff": stats["max_abs_diff"] if not (stats["has_nan_or_inf"] or stats["diff_overflow"]) else None,
        "max_rel_diff": stats["max_rel_diff"] if not (stats["has_nan_or_inf"] or stats["diff_overflow"]) else None,
        "max_norm_violation": (
            stats["max_norm_violation"]
            if not (stats["has_nan_or_inf"] or stats["diff_overflow"] or stats["norm_violation_inf"])
            else None
        ),
        "has_nan_or_inf": stats["has_nan_or_inf"],
        "diff_overflow": stats["diff_overflow"],
    }


# ---------------------------------------------------------------------------
# Isolation Context Managers (Device, Autocast, Strict FP32, Multi-GPU RNG)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _disable_all_autocast():
    with contextlib.ExitStack() as stack:
        for dt_t in ("cpu", "cuda", "mps"):
            try:
                stack.enter_context(torch.autocast(device_type=dt_t, enabled=False))
            except Exception:
                pass
        yield


def _is_reduced_fp32_active(dev_obj: torch.device) -> bool:
    """Detect whether ANY backend reduced-precision FP32 control is active (strictly isolates new `fp32_precision` from legacy `allow_tf32`! Kills R6 P1-11 & R13 P1-11)."""
    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            if torch.get_float32_matmul_precision() != "highest":
                return True
        except Exception:
            return True
    if dev_obj.type == "cuda":
        cm = getattr(torch.backends.cuda, "matmul", None)
        if cm is not None and hasattr(cm, "fp32_precision"):
            try:
                v = str(cm.fp32_precision).lower()
                # Strictly require explicit 'ieee'/'highest'; 'none' defers to backend default (unverified) — NEVER touch legacy allow_tf32!
                if v not in ("ieee", "highest"):
                    return True
            except Exception:
                return True
        elif cm is not None and getattr(cm, "allow_tf32", False) is True:
            return True

        cudnn = getattr(torch.backends, "cudnn", None)
        cudnn_subs = [
            obj
            for obj in (
                cudnn,
                getattr(cudnn, "conv", None),
                getattr(cudnn, "rnn", None),
            )
            if obj is not None and hasattr(obj, "fp32_precision")
        ]
        if cudnn_subs:
            for sub_obj in cudnn_subs:
                try:
                    v = str(sub_obj.fp32_precision).lower()
                    if v not in ("ieee", "highest"):
                        return True
                except Exception:
                    return True
        elif cudnn is not None and getattr(cudnn, "allow_tf32", False) is True:
            return True

    if dev_obj.type == "cpu" and hasattr(torch.backends, "mkldnn"):
        mkldnn = torch.backends.mkldnn
        mk_subs = [
            obj
            for obj in (
                mkldnn,
                getattr(mkldnn, "matmul", None),
                getattr(mkldnn, "conv", None),
                getattr(mkldnn, "rnn", None),
            )
            if obj is not None and hasattr(obj, "fp32_precision")
        ]
        if mk_subs:
            for sub_obj in mk_subs:
                try:
                    v = str(sub_obj.fp32_precision).lower()
                    if v not in ("ieee", "highest"):
                        return True
                except Exception:
                    return True
        elif getattr(mkldnn, "allow_tf32", False) is True:
            return True
    return False


@contextlib.contextmanager
def _strict_fp32_precision(dev_obj: torch.device):
    """Snapshot ALL precision controls BEFORE mutating any, disable reduced-precision FP32, and verify non-silent restore.

    Uses PyTorch's new per-op `fp32_precision` API exclusively whenever available (avoiding PyTorch 2.9+ mixed
    legacy/new API RuntimeErrors and non-XPU `mkldnn.allow_tf32 == None` restore crashes), falling back to legacy
    boolean `allow_tf32` only on older PyTorch builds lacking `fp32_precision`.
    """
    precision_state: dict[str, Any] = {"verified": True, "restore_errors": []}
    targets: list[tuple[Any, str, Any]] = []
    if dev_obj.type == "cuda":
        cm = getattr(torch.backends.cuda, "matmul", None)
        if cm is not None:
            if hasattr(cm, "fp32_precision"):
                targets.append((cm, "fp32_precision", "ieee"))
            elif hasattr(cm, "allow_tf32"):
                targets.append((cm, "allow_tf32", False))
        cudnn = getattr(torch.backends, "cudnn", None)
        if cudnn is not None:
            cudnn_new = [
                obj
                for obj in (
                    cudnn,
                    getattr(cudnn, "conv", None),
                    getattr(cudnn, "rnn", None),
                )
                if obj is not None and hasattr(obj, "fp32_precision")
            ]
            if cudnn_new:
                for obj in cudnn_new:
                    targets.append((obj, "fp32_precision", "ieee"))
            elif hasattr(cudnn, "allow_tf32"):
                targets.append((cudnn, "allow_tf32", False))
    elif dev_obj.type == "cpu" and hasattr(torch.backends, "mkldnn"):
        mkldnn = torch.backends.mkldnn
        mk_new = [
            obj
            for obj in (
                mkldnn,
                getattr(mkldnn, "matmul", None),
                getattr(mkldnn, "conv", None),
                getattr(mkldnn, "rnn", None),
            )
            if obj is not None and hasattr(obj, "fp32_precision")
        ]
        if mk_new:
            for obj in mk_new:
                targets.append((obj, "fp32_precision", "ieee"))
        elif hasattr(mkldnn, "allow_tf32"):
            targets.append((mkldnn, "allow_tf32", False))

    # Step 1: Capture ALL original values in a read-only pass BEFORE mutating ANY aliased attribute (kills P1-13!)
    orig_snapshot: list[tuple[Any, str, Any, Any]] = []
    for obj, attr, new_val in targets:
        if obj is None or not hasattr(obj, attr):
            continue
        try:
            old_val = getattr(obj, attr)
            if attr == "allow_tf32" and not isinstance(old_val, bool):
                # Non-bool sentinel (e.g., mkldnn.allow_tf32 is None on non-XPU builds): not active, cannot restore None.
                continue
            orig_snapshot.append((obj, attr, old_val, new_val))
        except Exception:
            precision_state["verified"] = False

    prev_prec = None
    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            prev_prec = torch.get_float32_matmul_precision()
        except Exception:
            precision_state["verified"] = False
    mutated_attrs: set[tuple[int, str]] = set()
    mutated_prec = False
    try:
        if prev_prec is not None and prev_prec != "highest" and hasattr(torch, "set_float32_matmul_precision"):
            try:
                torch.set_float32_matmul_precision("highest")
                mutated_prec = True
            except Exception:
                precision_state["verified"] = False
        for obj, attr, old_val, new_val in orig_snapshot:
            if old_val != new_val:
                try:
                    setattr(obj, attr, new_val)
                    mutated_attrs.add((id(obj), attr))
                except Exception:
                    precision_state["verified"] = False
        try:
            if _is_reduced_fp32_active(dev_obj):
                precision_state["verified"] = False
        except Exception:
            precision_state["verified"] = False
        with _disable_all_autocast():
            yield precision_state
    finally:
        cur_prec = None
        try:
            # Post-call verification BEFORE restoring: detect if benchmarked code weakened strict FP32 controls inside the context! (Kills R12 P1-14!)
            try:
                if _is_reduced_fp32_active(dev_obj):
                    precision_state["verified"] = False
            except Exception:
                precision_state["verified"] = False
            if prev_prec is not None and hasattr(torch, "get_float32_matmul_precision"):
                try:
                    cur_prec = torch.get_float32_matmul_precision()
                    if cur_prec != "highest":
                        precision_state["verified"] = False
                except Exception:
                    precision_state["verified"] = False
            for obj, attr, old_val, new_val in orig_snapshot:
                try:
                    if getattr(obj, attr) != new_val:
                        precision_state["verified"] = False
                except Exception:
                    precision_state["verified"] = False
        finally:
            # Nested finally guarantees unconditional restore EVEN IF post-call verification or getters raise! (Kills R13 P1-11!)
            if prev_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
                if mutated_prec or cur_prec != prev_prec:
                    try:
                        torch.set_float32_matmul_precision(prev_prec)
                    except Exception as exc:
                        precision_state["restore_errors"].append(f"restore float32_matmul_precision failed: {exc!r}")
            for obj, attr, old_val, _ in orig_snapshot:
                needs_restore = (id(obj), attr) in mutated_attrs
                if not needs_restore:
                    try:
                        needs_restore = getattr(obj, attr) != old_val
                    except Exception:
                        needs_restore = True
                if needs_restore:
                    try:
                        setattr(obj, attr, old_val)
                    except Exception as exc:
                        precision_state["restore_errors"].append(f"restore {attr} failed: {exc!r}")


@contextlib.contextmanager
def _isolated_rng_context(
    dev_obj: torch.device,
    dev_idx: int,
    seed: int | None = None,
    tracker: dict[str, Any] | None = None,
):
    """Save/restore CPU, ALL CUDA devices (including lazy `_queued_calls` + `_lazy_seed_tracker`), MPS, Python, & NumPy RNG."""
    py_state = random.getstate()
    cpu_state = torch.default_generator.get_state()
    cuda_avail = bool(torch.cuda.is_available())
    cuda_inited = bool(cuda_avail and torch.cuda.is_initialized())
    cuda_states = [g.get_state() for g in torch.cuda.default_generators] if cuda_inited else []
    cuda_queued_snap = (
        list(getattr(torch.cuda, "_queued_calls", []))
        if (cuda_avail and not cuda_inited and hasattr(torch.cuda, "_queued_calls"))
        else None
    )
    lazy_tracker = getattr(torch.cuda, "_lazy_seed_tracker", None) if (cuda_avail and not cuda_inited) else None
    lazy_tracker_snap: tuple[Any, Any, list[Any]] | None = None
    if lazy_tracker is not None and hasattr(lazy_tracker, "call_order"):
        lazy_tracker_snap = (
            getattr(lazy_tracker, "manual_seed_all_cb", None),
            getattr(lazy_tracker, "manual_seed_cb", None),
            list(getattr(lazy_tracker, "call_order", [])),
        )
    mps_avail = bool(hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    mps_state = None
    if mps_avail:
        if hasattr(torch.mps, "get_rng_state"):
            try:
                mps_state = torch.mps.get_rng_state()
            except Exception:
                mps_state = None
                if tracker is not None:
                    tracker["mps_rng_capture_failed"] = True
        else:
            if tracker is not None:
                tracker["mps_rng_capture_failed"] = True
    np_mod = sys.modules.get("numpy")
    np_state = np_mod.random.get_state() if (np_mod is not None and hasattr(np_mod, "random")) else None
    try:
        if seed is not None:
            random.seed(seed)
            torch.default_generator.manual_seed(seed)
            if dev_obj.type == "cuda":
                if torch.cuda.is_initialized() and 0 <= dev_idx < len(torch.cuda.default_generators):
                    torch.cuda.default_generators[dev_idx].manual_seed(seed)
                elif cuda_avail:
                    torch.cuda.manual_seed_all(seed)
            elif dev_obj.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                torch.mps.manual_seed(seed)
            if np_mod is not None and hasattr(np_mod, "random"):
                np_mod.random.seed(seed % (2**32))
        yield
    finally:
        try:
            random.setstate(py_state)
        except Exception:
            if tracker is not None:
                tracker["rng_restore_failed"] = True
        try:
            torch.default_generator.set_state(cpu_state)
        except Exception:
            if tracker is not None:
                tracker["rng_restore_failed"] = True
        if cuda_inited:
            for g, st in zip(torch.cuda.default_generators, cuda_states):
                try:
                    g.set_state(st)
                except Exception:
                    if tracker is not None:
                        tracker["cuda_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
        elif not torch.cuda.is_initialized():
            if cuda_queued_snap is not None:
                try:
                    torch.cuda._queued_calls[:] = cuda_queued_snap
                except Exception:
                    if tracker is not None:
                        tracker["cuda_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
            if lazy_tracker is not None and lazy_tracker_snap is not None:
                try:
                    lazy_tracker.manual_seed_all_cb = lazy_tracker_snap[0]
                    lazy_tracker.manual_seed_cb = lazy_tracker_snap[1]
                    lazy_tracker.call_order = list(lazy_tracker_snap[2])
                except Exception:
                    if tracker is not None:
                        tracker["cuda_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
        else:
            # Crossed lazy CUDA initialization boundary inside context (`not cuda_inited -> is_initialized()`): flag explicitly!
            if tracker is not None:
                tracker["cuda_lazy_init_crossed"] = True
        if mps_avail:
            if mps_state is not None:
                if hasattr(torch, "mps") and hasattr(torch.mps, "set_rng_state"):
                    try:
                        torch.mps.set_rng_state(mps_state)
                    except Exception:
                        if tracker is not None:
                            tracker["mps_rng_restore_failed"] = True
                            tracker["rng_restore_failed"] = True
                else:
                    if tracker is not None:
                        tracker["mps_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
            else:
                if tracker is not None:
                    tracker["mps_rng_capture_failed"] = True
        if np_state is not None and np_mod is not None:
            try:
                np_mod.random.set_state(np_state)
            except Exception:
                if tracker is not None:
                    tracker["rng_restore_failed"] = True


@contextlib.contextmanager
def _saved_torch_global_defaults():
    """Save and restore process-global PyTorch default dtype/device without triggering lazy CUDA init (kills R13 P0-04!)."""
    old_dtype = torch.get_default_dtype()
    has_def_dev = hasattr(torch, "get_default_device") and hasattr(torch, "set_default_device")
    old_dev = torch.get_default_device() if has_def_dev else None
    try:
        yield
    finally:
        if torch.get_default_dtype() != old_dtype:
            torch.set_default_dtype(old_dtype)
        if has_def_dev and old_dev is not None and torch.get_default_device() != old_dev:
            torch.set_default_device(old_dev)


@contextlib.contextmanager
def _device_context(dev_obj: torch.device, dev_idx: int):
    if dev_obj.type == "cuda":
        with torch.cuda.device(dev_idx):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Statistics & Order-Balanced AB/BA Block Bootstrap
# ---------------------------------------------------------------------------

def _quantile(sorted_vals: list[float], q: float) -> float:
    """Exact single-rounding IEEE-754 linear quantile interpolation (fast-path normal midpoint; exact `Fraction` on subnormals/extremes/non-midpoint; kills R10 P2-02!)."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    if q == 0.5:
        lo = (n - 1) >> 1
        hi = n >> 1
        lo_v = sorted_vals[lo]
        hi_v = sorted_vals[hi]
        if lo == hi or lo_v == hi_v:
            return lo_v
        alo = abs(lo_v)
        ahi = abs(hi_v)
        if (alo == 0.0 or 1e-300 < alo < 1e300) and (ahi == 0.0 or 1e-300 < ahi < 1e300):
            # When sum is normal (|lo_v + hi_v| >= 1e-300), single IEEE addition + exact exponent decrement by 1 is exact single-rounding!
            s_v = lo_v + hi_v
            if s_v == 0.0 or abs(s_v) >= 1e-300:
                return s_v * 0.5
        return float((Fraction.from_float(lo_v) + Fraction.from_float(hi_v)) * Fraction(1, 2))
    pos_f = Fraction.from_float(float(q)) * (n - 1)
    lo = int(pos_f // 1)
    hi = min(n - 1, lo + 1)
    lo_v = sorted_vals[lo]
    hi_v = sorted_vals[hi]
    if lo == hi or lo_v == hi_v:
        return lo_v
    frac_f = pos_f - lo
    exact_v = Fraction.from_float(lo_v) + (Fraction.from_float(hi_v) - Fraction.from_float(lo_v)) * frac_f
    return float(exact_v)


def _safe_mean(vals: list[float]) -> float:
    """Exact/overflow-safe sample mean preserving subnormal/cancellation residuals without premature scaling (kills R8 P2-12 & R22 P0-04!)."""
    n = len(vals)
    if n == 0:
        return 0.0
    if any(not math.isfinite(x) for x in vals):
        raise OverflowError("non-finite value in mean")
    try:
        s_direct = math.fsum(vals)
        if math.isfinite(s_direct):
            out = s_direct / float(n)
            if math.isfinite(out):
                return out
    except OverflowError:
        pass
    mean_fr = sum((Fraction.from_float(float(x)) for x in vals), Fraction(0)) / n
    out = float(mean_fr)
    if not math.isfinite(out):
        raise OverflowError("sample mean overflowed float64")
    return out


def _summarize_samples(samples: list[float]) -> dict[str, Any]:
    s = sorted(samples)
    n = len(s)
    mean_v = _safe_mean(s)
    # Overflow-safe scaled standard deviation (kills R6 P1-13 on [1.0, 1e200]!)
    diffs = [abs(x - mean_v) for x in s]
    max_d = max(diffs) if diffs else 0.0
    if not math.isfinite(max_d):
        raise OverflowError("sample deviation overflowed float64")
    if max_d == 0.0 or n <= 1:
        std_v = 0.0
    else:
        scaled_sq = math.fsum((d / max_d) ** 2 for d in diffs)
        std_v = max_d * math.sqrt(scaled_sq / float(n - 1))
        if not math.isfinite(std_v):
            raise OverflowError("sample std overflowed float64")
    med_raw = _quantile(s, 0.5)
    p95_v = _quantile(s, 0.95)
    if not (math.isfinite(med_raw) and math.isfinite(p95_v)):
        raise OverflowError("sample quantile overflowed float64")
    return {
        "n": n,
        "min_us": round(s[0], 3),
        "median_us": round(med_raw, 3),
        "median_us_raw": med_raw,
        "mean_us": round(mean_v, 3),
        "mean_us_raw": mean_v,
        "std_us": round(std_v, 3),
        "p95_us": round(p95_v, 3),
        "worst_us": round(s[-1], 3),
    }


def _exact_two_sided_sign_test_p(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign-test p-value for paired balanced blocks (overflow-safe via exact `Fraction` for arbitrary n)."""
    n_nz = n_pos + n_neg
    if n_nz <= 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n_nz, r) for r in range(k + 1))
    p_frac = Fraction(2 * tail, 1 << n_nz)
    return 1.0 if p_frac >= 1 else float(p_frac)


def _median_exact_frac(sorted_vals: list[float]) -> Fraction:
    """Compute exact rational median preserving exact `(a + b) / 2` midpoints without float ties-to-even loss."""
    n_v = len(sorted_vals)
    if n_v == 0:
        return Fraction(0)
    mid = n_v // 2
    if n_v % 2 == 1:
        return Fraction.from_float(sorted_vals[mid])
    return (Fraction.from_float(sorted_vals[mid - 1]) + Fraction.from_float(sorted_vals[mid])) / 2


def _exact_reg_quantile_from_pairs(pairs: list[tuple[float | Fraction, float | Fraction]], q_frac: Fraction) -> Fraction:
    """Compute exact rational regression percentage `100*(c-b)/b` quantile from `(b_med, c_med)` bootstrap pairs (kills R7 P2-10!)."""
    n = len(pairs)
    if n == 0:
        return Fraction(0)

    def _to_frac(v: float | Fraction) -> Fraction:
        return v if isinstance(v, Fraction) else Fraction.from_float(v)

    def _reg_frac(pair: tuple[float | Fraction, float | Fraction]) -> Fraction:
        fb = _to_frac(pair[0])
        fc = _to_frac(pair[1])
        return Fraction(100) * (fc - fb) / fb

    def _ratio_key(pair: tuple[float | Fraction, float | Fraction]) -> float:
        fb, fc = pair[0], pair[1]
        if isinstance(fb, Fraction) or isinstance(fc, Fraction):
            return float(_to_frac(fc) / _to_frac(fb))
        return fc / fb

    if n == 1:
        return _reg_frac(pairs[0])
    # Sort by float ratio first, then refine any float-equal tie window around [lo, hi] with exact Fractions
    order = sorted(pairs, key=_ratio_key)
    pos = q_frac * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo

    def _exact_at(idx: int) -> Fraction:
        r_key = _ratio_key(order[idx])
        l_w = idx
        while l_w > 0 and _ratio_key(order[l_w - 1]) == r_key:
            l_w -= 1
        r_w = idx
        while r_w + 1 < n and _ratio_key(order[r_w + 1]) == r_key:
            r_w += 1
        if l_w == r_w:
            return _reg_frac(order[idx])
        tied = sorted(_reg_frac(order[j]) for j in range(l_w, r_w + 1))
        return tied[idx - l_w]

    v_lo = _exact_at(lo)
    v_hi = v_lo if hi == lo else _exact_at(hi)
    return v_lo * (Fraction(1) - frac) + v_hi * frac


def _paired_bootstrap_stats_with_exact(
    base_us: list[float],
    cand_us: list[float],
    *,
    n_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    rng_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], Fraction | None, tuple[Fraction, Fraction] | None]:
    """Single consistent estimand (`S = median(B)/median(C)`) with AB/BA block bootstrap, exact sign test, and exact rational regression bounds."""
    n = len(base_us)
    if n == 0 or len(cand_us) != n:
        raise ValueError("Paired sample lists must be non-empty and equal length")
    def _invalid_paired(reason_s: str) -> tuple[dict[str, Any], Fraction | None, tuple[Fraction, Fraction] | None]:
        return (
            {
                "timing_valid": False,
                "reason": reason_s,
                "n_pairs": n,
                "n_balanced_blocks": n // 2,
                "ab_ba_balanced": bool(n >= 2 and (n % 2 == 0)),
                "speedup_median_x": None,
                "speedup_median_x_raw": None,
                "speedup_ci95_x": None,
                "speedup_ci95_x_raw": None,
                "regression_pct": None,
                "regression_pct_raw": None,
                "regression_ci95_pct": None,
                "regression_ci95_pct_raw": None,
                "delta_mean_us": None,
                "delta_mean_ci95_us": None,
                "delta_mean_ci95_us_raw": None,
                "delta_median_us": None,
                "delta_median_ci95_us": None,
                "delta_median_ci95_us_raw": None,
                "block_sign_pos": 0,
                "block_sign_neg": 0,
                "block_sign_ties": 0,
                "block_sign_test_p": None,
                "block_sign_test_significant": False,
                "statistically_distinguishable": False,
                "conflicting_metrics": False,
                "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
                "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
                "median_null_finite_sample_type1_guaranteed": False,
                "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
                "bootstrap_seed": rng_seed,
                "bootstrap_resamples": 0,
            },
            None,
            None,
        )

    if any((not math.isfinite(x) or x <= 0.0) for x in base_us) or any((not math.isfinite(x) or x <= 0.0) for x in cand_us):
        return _invalid_paired("non_positive_or_non_finite_latency_sample")

    try:
        deltas = [c - b for b, c in zip(base_us, cand_us)]
        if any(not math.isfinite(d) for d in deltas):
            return _invalid_paired("non_finite_paired_delta")
        s_base = sorted(base_us)
        s_cand = sorted(cand_us)
        base_med = _quantile(s_base, 0.5)
        cand_med = _quantile(s_cand, 0.5)
        if not (math.isfinite(base_med) and math.isfinite(cand_med) and base_med > 0.0 and cand_med > 0.0):
            return _invalid_paired("non_positive_or_non_finite_median")
        obs_speedup = base_med / cand_med
        if not (math.isfinite(obs_speedup) and obs_speedup > 0.0):
            return _invalid_paired("speedup_overflow_or_underflow")
        f_bm = _median_exact_frac(s_base)
        f_cm = _median_exact_frac(s_cand)
        obs_reg_frac = Fraction(100) * (f_cm - f_bm) / f_bm
        obs_reg_pct = float(obs_reg_frac)
        obs_d_mean = _safe_mean(deltas)
        obs_d_med = _quantile(sorted(deltas), 0.5)
        if not (math.isfinite(obs_reg_pct) and math.isfinite(obs_d_mean) and math.isfinite(obs_d_med)):
            return _invalid_paired("derived_paired_stat_overflow")
    except ArithmeticError:
        return _invalid_paired("arithmetic_error_in_paired_stats")
    n_blocks = n // 2

    ab_ba_balanced = bool(n >= 2 and (n % 2 == 0))
    if not ab_ba_balanced or n < MIN_INFERENCE_ITERS or n_blocks < MIN_INFERENCE_BLOCKS:
        return (
            {
                "timing_valid": True,
                "n_pairs": n,
                "n_balanced_blocks": n_blocks,
                "ab_ba_balanced": ab_ba_balanced,
                "speedup_median_x": round(obs_speedup, 4),
                "speedup_median_x_raw": obs_speedup,
                "speedup_ci95_x": None,
                "speedup_ci95_x_raw": None,
                "regression_pct": round(obs_reg_pct, 2),
                "regression_pct_raw": obs_reg_pct,
                "regression_ci95_pct": None,
                "regression_ci95_pct_raw": None,
                "delta_mean_us": round(obs_d_mean, 3),
                "delta_mean_ci95_us": None,
                "delta_mean_ci95_us_raw": None,
                "delta_median_us": round(obs_d_med, 3),
                "delta_median_ci95_us": None,
                "delta_median_ci95_us_raw": None,
                "block_sign_pos": 0,
                "block_sign_neg": 0,
                "block_sign_ties": 0,
                "block_sign_test_p": None,
                "block_sign_test_significant": False,
                "statistically_distinguishable": False,
                "conflicting_metrics": False,
                "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
                "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
                "median_null_finite_sample_type1_guaranteed": False,
                "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
                "bootstrap_caveat": (
                    f"Formal order-balanced AB/BA inference requires an even number of paired iterations >= {MIN_INFERENCE_ITERS} "
                    f"(>= {MIN_INFERENCE_BLOCKS} balanced blocks); CI and sign test withheld."
                ),
                "bootstrap_seed": rng_seed,
                "bootstrap_resamples": 0,
            },
            obs_reg_frac,
            None,
        )

    blocks: list[tuple[int, int]] = [(bi, bi + 1) for bi in range(0, n, 2)]
    nb = len(blocks)

    # Exact two-sided paired sign test across order-balanced AB/BA blocks (exact Fraction sums avoid 1e308+1e308 overflow ties! Kills R8 P2-12)
    sign_pos = 0
    sign_neg = 0
    sign_ties = 0
    for i0, i1 in blocks:
        b_blk_f = Fraction.from_float(base_us[i0]) + Fraction.from_float(base_us[i1])
        c_blk_f = Fraction.from_float(cand_us[i0]) + Fraction.from_float(cand_us[i1])
        if b_blk_f > c_blk_f:
            sign_pos += 1
        elif b_blk_f < c_blk_f:
            sign_neg += 1
        else:
            sign_ties += 1
    sign_p = _exact_two_sided_sign_test_p(sign_pos, sign_neg)
    sign_sig = bool(sign_p <= 0.05)

    rng = random.Random(rng_seed)
    boot_sp: list[float] = []
    boot_reg_pairs: list[tuple[Fraction, Fraction]] = []
    boot_dm: list[float] = []
    boot_dmed: list[float] = []
    try:
        for _ in range(n_resamples):
            sb: list[float] = []
            sc: list[float] = []
            for _b in range(nb):
                i0, i1 = blocks[rng.randrange(nb)]
                sb.append(base_us[i0])
                sc.append(cand_us[i0])
                sb.append(base_us[i1])
                sc.append(cand_us[i1])
            m_len = len(sb)
            sd = [sc[j] - sb[j] for j in range(m_len)]
            s_sb = sorted(sb)
            s_sc = sorted(sc)
            bm_b = _quantile(s_sb, 0.5)
            cm_b = _quantile(s_sc, 0.5)
            sp_b = bm_b / cm_b
            dm_b = _safe_mean(sd)
            dmed_b = _quantile(sorted(sd), 0.5)
            if not (math.isfinite(bm_b) and bm_b > 0.0 and math.isfinite(cm_b) and cm_b > 0.0 and math.isfinite(sp_b) and sp_b > 0.0 and math.isfinite(dm_b) and math.isfinite(dmed_b)):
                return _invalid_paired("bootstrap_resample_overflow_or_underflow")
            boot_sp.append(sp_b)
            boot_reg_pairs.append((_median_exact_frac(s_sb), _median_exact_frac(s_sc)))
            boot_dm.append(dm_b)
            boot_dmed.append(dmed_b)

        boot_sp.sort()
        boot_dm.sort()
        boot_dmed.sort()
        sp_lo, sp_hi = _quantile(boot_sp, 0.025), _quantile(boot_sp, 0.975)
        dm_lo, dm_hi = _quantile(boot_dm, 0.025), _quantile(boot_dm, 0.975)
        dmed_lo, dmed_hi = _quantile(boot_dmed, 0.025), _quantile(boot_dmed, 0.975)
        if not (math.isfinite(sp_lo) and math.isfinite(sp_hi) and sp_lo > 0.0 and sp_hi > 0.0):
            return _invalid_paired("bootstrap_speedup_ci_overflow_or_underflow")
        reg_lo_frac = _exact_reg_quantile_from_pairs(boot_reg_pairs, Fraction(25, 1000))
        reg_hi_frac = _exact_reg_quantile_from_pairs(boot_reg_pairs, Fraction(975, 1000))
        reg_lo = float(reg_lo_frac)
        reg_hi = float(reg_hi_frac)
        if not all(math.isfinite(x) for x in (dm_lo, dm_hi, dmed_lo, dmed_hi, reg_lo, reg_hi)):
            return _invalid_paired("bootstrap_ci_overflow")
    except ArithmeticError:
        return _invalid_paired("arithmetic_error_in_bootstrap")

    med_faster = sp_lo > 1.0
    med_slower = sp_hi < 1.0
    mean_faster = dm_hi < 0.0
    mean_slower = dm_lo > 0.0
    sign_faster = bool(sign_sig and sign_pos > sign_neg)
    sign_slower = bool(sign_sig and sign_neg > sign_pos)
    conflicting = bool(
        (med_faster and (mean_slower or sign_slower))
        or (med_slower and (mean_faster or sign_faster))
    )
    sufficient_n = bool(n >= MIN_INFERENCE_ITERS and nb >= MIN_INFERENCE_BLOCKS and ab_ba_balanced)
    distinguishable = bool(
        sufficient_n
        and not conflicting
        and ((med_faster and sign_faster) or (med_slower and sign_slower))
    )

    return (
        {
            "timing_valid": True,
            "n_pairs": n,
            "n_balanced_blocks": n_blocks,
            "ab_ba_balanced": True,
            "speedup_median_x": round(obs_speedup, 4),
            "speedup_median_x_raw": obs_speedup,
            "speedup_ci95_x": [round(sp_lo, 4), round(sp_hi, 4)],
            "speedup_ci95_x_raw": [sp_lo, sp_hi],
            "regression_pct": round(obs_reg_pct, 2),
            "regression_pct_raw": obs_reg_pct,
            "regression_ci95_pct": [round(reg_lo, 2), round(reg_hi, 2)],
            "regression_ci95_pct_raw": [reg_lo, reg_hi],
            "delta_mean_us": round(obs_d_mean, 3),
            "delta_mean_ci95_us": [round(dm_lo, 3), round(dm_hi, 3)],
            "delta_mean_ci95_us_raw": [dm_lo, dm_hi],
            "delta_median_us": round(obs_d_med, 3),
            "delta_median_ci95_us": [round(dmed_lo, 3), round(dmed_hi, 3)],
            "delta_median_ci95_us_raw": [dmed_lo, dmed_hi],
            "block_sign_pos": sign_pos,
            "block_sign_neg": sign_neg,
            "block_sign_ties": sign_ties,
            "block_sign_test_p": sign_p,
            "block_sign_test_significant": sign_sig,
            "statistically_distinguishable": distinguishable,
            "conflicting_metrics": conflicting,
            "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
            "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
            "median_null_finite_sample_type1_guaranteed": False,
            "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
            "bootstrap_caveat": (
                f"Percentile AB/BA 2-pair block bootstrap 95% CI targets the median speedup ratio S = median(B)/median(C) "
                f"asymptotically (no universal finite-sample Type-I error bound for arbitrary asymmetric equal-median "
                f"distributions). The companion exact two-sided balanced-block sign test (p <= 0.05, >= {MIN_INFERENCE_BLOCKS} "
                f"blocks) tests per-block treatment dominance P(B_block > C_block) = P(C_block > B_block) and achieves exact "
                f"Type-I error <= 5% ONLY under independent per-block treatment-exchangeability (not general equal-median "
                f"nulls, shared global sign dependence, or thermal/clock drift)."
            ),
            "bootstrap_seed": rng_seed,
            "bootstrap_resamples": n_resamples,
        },
        obs_reg_frac,
        (reg_lo_frac, reg_hi_frac),
    )


def _paired_bootstrap_stats(
    base_us: list[float],
    cand_us: list[float],
    *,
    n_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    rng_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Single consistent estimand (`S = median(B)/median(C)`) with AB/BA block bootstrap + exact paired block sign test."""
    return _paired_bootstrap_stats_with_exact(base_us, cand_us, n_resamples=n_resamples, rng_seed=rng_seed)[0]


def _evaluate_bench_decision(
    *,
    check_parity: bool,
    parity_ok: bool,
    parity_status: str,
    timing_valid: bool,
    iters: int,
    ab_ba_balanced: bool,
    n_balanced_blocks: int,
    target_isolation: str,
    max_regression_pct: float | None,
    regression_pct_raw: float | None,
    speedup_ci95_x_raw: list[float] | None,
    regression_ci95_pct_raw: list[float] | None,
    conflicting_metrics: bool,
    sign_test_p: float | None,
    sign_pos: int,
    sign_neg: int,
    regression_pct_frac: Fraction | None = None,
    regression_ci95_frac: tuple[Fraction, Fraction] | None = None,
    workload_bound: bool = True,
) -> dict[str, Any]:
    """Single pure decision function shared by `benchmark_pair` and `validate_bench_report` (exact rational regression boundary)."""
    sufficient_inference = bool(
        iters >= MIN_INFERENCE_ITERS and ab_ba_balanced and n_balanced_blocks >= MIN_INFERENCE_BLOCKS
    )

    reg_gate_3state = "NOT_SET"
    point_reg_ok = True
    confidence_reg_ok = True
    if max_regression_pct is not None:
        if not timing_valid or regression_pct_raw is None:
            reg_gate_3state = "INVALID_TIMING"
            point_reg_ok = False
            confidence_reg_ok = False
        else:
            f_max_reg = Fraction.from_float(float(max_regression_pct))
            f_pt_reg = regression_pct_frac if regression_pct_frac is not None else Fraction.from_float(float(regression_pct_raw))
            point_reg_ok = f_pt_reg <= f_max_reg
            if regression_ci95_pct_raw is not None and sufficient_inference:
                if regression_ci95_frac is not None:
                    f_r_lo, f_r_hi = regression_ci95_frac
                else:
                    f_r_lo = Fraction.from_float(float(regression_ci95_pct_raw[0]))
                    f_r_hi = Fraction.from_float(float(regression_ci95_pct_raw[1]))
                if f_r_hi <= f_max_reg:
                    reg_gate_3state = "PASS"
                    confidence_reg_ok = True
                elif f_r_lo > f_max_reg:
                    reg_gate_3state = "FAIL"
                    confidence_reg_ok = False
                else:
                    reg_gate_3state = "INCONCLUSIVE"
                    confidence_reg_ok = False
            else:
                reg_gate_3state = "PASS_POINT_ONLY" if point_reg_ok else "FAIL_POINT_ONLY"
                confidence_reg_ok = False

    sign_sig = bool(sign_test_p is not None and sign_test_p <= 0.05)
    sign_faster = bool(sign_sig and sign_pos > sign_neg)
    sign_slower = bool(sign_sig and sign_neg > sign_pos)
    distinguishable = False

    if not timing_valid:
        perf_verdict = "INVALID_TIMING"
    elif iters < MIN_INFERENCE_ITERS:
        perf_verdict = "INSUFFICIENT_SAMPLES"
    elif not ab_ba_balanced:
        perf_verdict = "UNBALANCED_ODD_ITERS"
    elif conflicting_metrics:
        perf_verdict = "CONFLICTING_METRICS"
    else:
        assert speedup_ci95_x_raw is not None
        sp_lo_raw, sp_hi_raw = float(speedup_ci95_x_raw[0]), float(speedup_ci95_x_raw[1])
        if sp_lo_raw > 1.0 and sign_faster:
            perf_verdict = "FASTER"
            distinguishable = True
        elif sp_hi_raw < 1.0 and sign_slower:
            perf_verdict = "SLOWER"
            distinguishable = True
        else:
            perf_verdict = "INCONCLUSIVE_NOISE"

    if check_parity and not parity_ok:
        top_verdict = "PARITY_FAILED"
        evidence_tier = "MEASURED_PARITY_FAILED"
    elif not timing_valid:
        top_verdict = "INVALID_TIMING"
        evidence_tier = "MEASURED_INVALID_TIMING"
    elif not check_parity:
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        evidence_tier = "MEASURED_UNVERIFIED_PARITY"
    elif target_isolation != "ISOLATED_CLONE":
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        evidence_tier = "MEASURED_UNISOLATED_CALLABLE"
    elif not workload_bound:
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        evidence_tier = "MEASURED_UNBOUND_WORKLOAD"
    else:
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        if parity_status == "PASSED_SAME_DTYPE_ONLY":
            evidence_tier = "MEASURED_SAME_DTYPE_ONLY"
        elif parity_status == "PASSED_BASELINE_FP32_DRIFT":
            evidence_tier = "MEASURED_BASELINE_FP32_DRIFT"
        else:
            evidence_tier = "MEASURED"

    speedup_valid = bool(
        check_parity
        and parity_ok
        and timing_valid
        and sufficient_inference
        and target_isolation == "ISOLATED_CLONE"
        and not conflicting_metrics
    )
    point_gate_passed = bool(check_parity and parity_ok and timing_valid and point_reg_ok)
    confidence_gate_passed = bool(
        speedup_valid and (max_regression_pct is None or reg_gate_3state == "PASS")
    )
    gate_passed = bool(
        speedup_valid
        and point_reg_ok
        and (max_regression_pct is None or confidence_reg_ok)
    )

    return {
        "regression_gate_status": reg_gate_3state,
        "point_estimate_regression_ok": point_reg_ok,
        "confidence_regression_ok": confidence_reg_ok,
        "performance_verdict": perf_verdict,
        "verdict": top_verdict,
        "evidence_tier": evidence_tier,
        "speedup_valid": speedup_valid,
        "point_gate_passed": point_gate_passed,
        "confidence_gate_passed": confidence_gate_passed,
        "gate_passed": gate_passed,
        "statistically_distinguishable": distinguishable,
    }


def _is_fp32_unsupported_error(exc: Exception) -> bool:
    """Narrowly recognize genuine FP32-kernel-missing errors; NEVER swallow OOM, TypeError, or indexing bugs."""
    if hasattr(torch, "OutOfMemoryError") and isinstance(exc, torch.OutOfMemoryError):
        return False
    msg = str(exc).lower()
    if any(tok in msg for tok in ("out of memory", "oom", "cuda error", "device-side assert", "long", "int64", "int32")):
        return False
    if isinstance(exc, (NotImplementedError, RuntimeError)):
        return any(
            tok in msg
            for tok in (
                "not implemented for 'float'",
                "not implemented for float32",
                "only supports fp16",
                "only supports bf16",
                "only supports half",
                "only supports bfloat16",
                "fp32 is not supported",
                "float32 is not supported",
            )
        )
    return False


_EXACT_STD_SEQ_CONTAINERS = (tuple, list, set, frozenset, collections.deque)
_EXACT_STD_DICT_CONTAINERS = (dict, collections.OrderedDict, collections.defaultdict)
_EXACT_SAFE_COPY_TYPES = _EXACT_STD_SEQ_CONTAINERS + _EXACT_STD_DICT_CONTAINERS

_COPY_PROTOCOL_HOOKS = (
    "__deepcopy__",
    "__getstate__",
    "__setstate__",
    "__reduce__",
    "__reduce_ex__",
    "__getnewargs__",
    "__getnewargs_ex__",
)

_BUILTIN_SAFE_COPY_HOOK_IMPLS: dict[str, tuple[Any, ...]] = {
    h: tuple(
        fn
        for fn in {
            getattr(base_cls, h, None)
            for base_cls in (object, *_EXACT_SAFE_COPY_TYPES)
        }
        if fn is not None
    )
    for h in _COPY_PROTOCOL_HOOKS
}


def _canonical_set_member_sort_key(x: Any, *, norm_float_dtype: str | None = None) -> tuple[Any, ...]:
    """Deterministic structural sort key for non-tensor members of unordered sets/frozensets (kills R9 P2-03!)."""
    if _is_exact_immutable_scalar(x):
        return (0, type(x).__module__, type(x).__qualname__, repr(x), (), ())
    t_sigs = tuple(
        sorted(
            (
                tuple(t.shape),
                tuple(t.stride()),
                int(t.storage_offset()),
                bool(t.is_conj()),
                bool(t.is_neg()),
                (norm_float_dtype if t.is_floating_point() else str(t.dtype)) if norm_float_dtype is not None else str(t.dtype),
            )
            for t in _collect_all_reachable_tensors(x)
        )
    )
    attr_sigs = tuple(
        sorted(
            (str(ak), type(av).__qualname__, repr(av) if _is_exact_immutable_scalar(av) else "")
            for ak, av in _iter_instance_attr_items(x, skip_nn_internal=isinstance(x, nn.Module))
        )
    )
    return (1, type(x).__module__, type(x).__qualname__, "", t_sigs, attr_sigs)


def _collect_all_reachable_modules(
    obj: Any,
    _seen: set[int] | None = None,
    _out: list[nn.Module] | None = None,
    _out_ids: set[int] | None = None,
) -> list[nn.Module]:
    """Collect ALL `nn.Module` instances reachable from `obj` statically without invoking overridable `.modules()` (kills R8 P0-07, R9 P1-07 & P2-03!)."""
    seen = _seen if _seen is not None else set()
    out = _out if _out is not None else []
    out_ids = _out_ids if _out_ids is not None else set()
    oid = id(obj)
    if oid in seen:
        return out
    seen.add(oid)
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)) or torch.is_tensor(obj):
        return out
    if isinstance(obj, nn.Module):
        if oid not in out_ids:
            out_ids.add(oid)
            out.append(obj)
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            sid = id(subm)
            if sid not in out_ids:
                out_ids.add(sid)
                out.append(subm)
            for _, av in sorted(_iter_instance_attr_items(subm, skip_nn_internal=True), key=lambda kv: str(kv[0])):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, (tuple, list, collections.deque)):
        for it in _static_seq_iter(obj):
            _collect_all_reachable_modules(it, seen, out, out_ids)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, (set, frozenset)):
        for it in sorted(_static_seq_iter(obj), key=_canonical_set_member_sort_key):
            _collect_all_reachable_modules(it, seen, out, out_ids)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _collect_all_reachable_modules(obj.default_factory, seen, out, out_ids)
        for k, v in _static_dict_items(obj):
            _collect_all_reachable_modules(k, seen, out, out_ids)
            _collect_all_reachable_modules(v, seen, out, out_ids)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, functools.partial):
        _collect_all_reachable_modules(obj.func, seen, out, out_ids)
        _collect_all_reachable_modules(obj.args, seen, out, out_ids)
        _collect_all_reachable_modules(obj.keywords, seen, out, out_ids)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            _collect_all_reachable_modules(b_self, seen, out, out_ids)
        if isinstance(obj, types.MethodType):
            _collect_all_reachable_modules(obj.__func__, seen, out, out_ids)
        return out
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    _collect_all_reachable_modules(cell.cell_contents, seen, out, out_ids)
                except ValueError:
                    pass
        if obj.__defaults__:
            _collect_all_reachable_modules(obj.__defaults__, seen, out, out_ids)
        if obj.__kwdefaults__:
            _collect_all_reachable_modules(obj.__kwdefaults__, seen, out, out_ids)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        _collect_all_reachable_modules(av, seen, out, out_ids)
    return out


def _collect_all_reachable_tensors(obj: Any, _seen: set[int] | None = None, _out: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
    """Collect ALL tensors reachable from `obj` (registered + non-registered, slots, containers, defaultdict factories, frozensets, partials, bound methods, closures/defaults)."""
    seen = _seen if _seen is not None else set()
    out = _out if _out is not None else []
    oid = id(obj)
    if oid in seen:
        return out
    seen.add(oid)
    if torch.is_tensor(obj):
        out.append(obj)
        return out
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return out
    if isinstance(obj, nn.Module):
        for _, p in _static_named_parameters(obj, remove_duplicate=True):
            _collect_all_reachable_tensors(p, seen, out)
        for _, b in _static_named_buffers(obj, remove_duplicate=True):
            _collect_all_reachable_tensors(b, seen, out)
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        for it in _static_seq_iter(obj):
            _collect_all_reachable_tensors(it, seen, out)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _collect_all_reachable_tensors(obj.default_factory, seen, out)
        for k, v in _static_dict_items(obj):
            _collect_all_reachable_tensors(k, seen, out)
            _collect_all_reachable_tensors(v, seen, out)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, functools.partial):
        _collect_all_reachable_tensors(obj.func, seen, out)
        _collect_all_reachable_tensors(obj.args, seen, out)
        _collect_all_reachable_tensors(obj.keywords, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            _collect_all_reachable_tensors(b_self, seen, out)
        if isinstance(obj, types.MethodType):
            _collect_all_reachable_tensors(obj.__func__, seen, out)
        return out
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    _collect_all_reachable_tensors(cell.cell_contents, seen, out)
                except ValueError:
                    pass
        if obj.__defaults__:
            _collect_all_reachable_tensors(obj.__defaults__, seen, out)
        if obj.__kwdefaults__:
            _collect_all_reachable_tensors(obj.__kwdefaults__, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_tensors(av, seen, out)
        return out
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, (np_mod.ndarray, np_mod.void)) and obj.dtype.hasobject:
        for elem in _iter_numpy_object_elements(obj):
            _collect_all_reachable_tensors(elem, seen, out)
        return out
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        _collect_all_reachable_tensors(av, seen, out)
    return out


def _collect_all_reachable_ndarrays(obj: Any, _seen: set[int] | None = None, _out: list[Any] | None = None) -> list[Any]:
    """Collect ALL numeric `np.ndarray` objects reachable from `obj` (for physical byte-range overlap auditing; kills R13 P0-02!)."""
    np_mod = sys.modules.get("numpy")
    out = _out if _out is not None else []
    if np_mod is None:
        return out
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return out
    seen.add(oid)
    if isinstance(obj, np_mod.ndarray):
        if obj.dtype.hasobject:
            for elem in _iter_numpy_object_elements(obj):
                _collect_all_reachable_ndarrays(elem, seen, out)
        else:
            out.append(obj)
        return out
    if torch.is_tensor(obj) or _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return out
    if isinstance(obj, nn.Module):
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        for it in _static_seq_iter(obj):
            _collect_all_reachable_ndarrays(it, seen, out)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _collect_all_reachable_ndarrays(obj.default_factory, seen, out)
        for k, v in _static_dict_items(obj):
            _collect_all_reachable_ndarrays(k, seen, out)
            _collect_all_reachable_ndarrays(v, seen, out)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, functools.partial):
        _collect_all_reachable_ndarrays(obj.func, seen, out)
        _collect_all_reachable_ndarrays(obj.args, seen, out)
        _collect_all_reachable_ndarrays(obj.keywords, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            _collect_all_reachable_ndarrays(b_self, seen, out)
        if isinstance(obj, types.MethodType):
            _collect_all_reachable_ndarrays(obj.__func__, seen, out)
        return out
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    _collect_all_reachable_ndarrays(cell.cell_contents, seen, out)
                except ValueError:
                    pass
        if obj.__defaults__:
            _collect_all_reachable_ndarrays(obj.__defaults__, seen, out)
        if obj.__kwdefaults__:
            _collect_all_reachable_ndarrays(obj.__kwdefaults__, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_ndarrays(av, seen, out)
        return out
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        _collect_all_reachable_ndarrays(av, seen, out)
    return out


def _collect_module_alias_topology(
    mod: nn.Module,
    *,
    norm_float_dtype: str | None = None,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Record full `(obj_alias_id, storage_alias_id, shape, stride, offset, is_conj, is_neg[, dtype])` topology across ALL registered parameters, buffers, AND reachable non-registered tensors with order-independent set/frozenset handling (kills R6 P0-02, R7 P0-01, R8 P0-07 & P2-05!)."""
    seen_obj: dict[int, int] = {}
    seen_st: dict[tuple[Any, ...], int] = {}
    seen_base: dict[int, int] = {}
    seen_np_obj: dict[int, int] = {}
    seen_np_root: dict[tuple[Any, ...], int] = {}
    np_mod_t = sys.modules.get("numpy")

    def _nd_desc(arr: Any) -> tuple[Any, ...]:
        nid = id(arr)
        if nid not in seen_np_obj:
            seen_np_obj[nid] = len(seen_np_obj)
        st_k_n, base_k_n, rel_off_n, _ = _numpy_storage_and_offset(arr, nid)
        if base_k_n not in seen_np_root:
            seen_np_root[base_k_n] = len(seen_np_root)
        if np_mod_t is not None and (not arr.dtype.hasobject):
            try:
                nd_sha = _ndarray_content_sha256(arr, np_mod_t)[:16]
            except Exception:
                nd_sha = repr(arr)
        else:
            nd_sha = "object_or_no_np"
        return (
            seen_np_obj[nid],
            seen_np_root[base_k_n],
            tuple(int(d) for d in arr.shape),
            tuple(int(s) for s in arr.strides),
            int(rel_off_n),
            bool(arr.flags.writeable),
            bool(arr.flags.aligned),
            bool(arr.flags.c_contiguous),
            bool(arr.flags.f_contiguous),
            bool(arr.base is not None),
            str(arr.dtype),
            _serialize_np_dtype_metadata_safe(arr.dtype),
            nd_sha,
        )

    def _desc(t: torch.Tensor) -> tuple[Any, ...]:
        oid = id(t)
        if oid not in seen_obj:
            seen_obj[oid] = len(seen_obj)
        st_k = _storage_identity_key(t) if t.device.type != "meta" else _meta_storage_identity_key(t)
        if st_k is not None:
            if st_k not in seen_st:
                seen_st[st_k] = len(seen_st)
            st_i = seen_st[st_k]
        else:
            st_i = seen_obj[oid]
        base_root = t._base if t._base is not None else t
        bid = id(base_root)
        if bid not in seen_base:
            seen_base[bid] = len(seen_base)
        try:
            eb_t = max(1, int(t.element_size()))
            raw_nb = int(t.untyped_storage().nbytes())
            st_cap: Any = (raw_nb // eb_t) if t.is_floating_point() else (raw_nb // eb_t, raw_nb % eb_t)
        except Exception:
            st_cap = None
        if t._base is not None:
            ob = t._base
            try:
                eb_ob = max(1, int(ob.element_size()))
                ob_raw_nb = int(ob.untyped_storage().nbytes())
                ob_cap: Any = (ob_raw_nb // eb_ob) if ob.is_floating_point() else (ob_raw_nb // eb_ob, ob_raw_nb % eb_ob)
            except Exception:
                ob_cap = None
            if norm_float_dtype is not None:
                ob_dt = norm_float_dtype if ob.is_floating_point() else str(ob.dtype)
            else:
                ob_dt = "__float__" if ob.is_floating_point() else str(ob.dtype)
            ob_is_strided = ob.layout == torch.strided
            base_meta: tuple[Any, ...] = (
                tuple(ob.shape),
                tuple(ob.stride()) if ob_is_strided else (str(ob.layout),),
                int(ob.storage_offset()) if ob_is_strided else None,
                ob_dt,
                ob_cap,
                bool(type(ob) is nn.Parameter),
                bool(ob.requires_grad),
                bool(ob.is_conj()),
                bool(ob.is_neg()),
            )
        else:
            base_meta = ()
        t_is_strided = t.layout == torch.strided
        base_d: tuple[Any, ...] = (
            seen_obj[oid],
            st_i,
            bool(t._base is not None),
            seen_base[bid],
            tuple(t.shape),
            tuple(t.stride()) if t_is_strided else (str(t.layout),),
            int(t.storage_offset()) if t_is_strided else None,
            bool(type(t) is nn.Parameter),
            bool(t.requires_grad),
            bool(t.is_conj()),
            bool(t.is_neg()),
            st_cap,
            base_meta,
        )
        if norm_float_dtype is not None:
            dt_n = norm_float_dtype if t.is_floating_point() else str(t.dtype)
            return (*base_d, dt_n)
        return base_d

    # Strictly O(V + E) unique-module DAG traversal recording ALL registered child edges, params, and buffers (kills R13 P0-09 & P1-09!).
    seen_mod_alias: dict[int, int] = {}

    def _mod_aid(m_obj: nn.Module) -> int:
        mid_m = id(m_obj)
        if mid_m not in seen_mod_alias:
            seen_mod_alias[mid_m] = len(seen_mod_alias)
        return seen_mod_alias[mid_m]

    reg_mods_unique: list[nn.Module] = []
    reg_mod_ids: set[int] = set()
    for _, subm in _static_named_modules(mod, remove_duplicate=True):
        mid = id(subm)
        reg_mod_ids.add(mid)
        _mod_aid(subm)
        reg_mods_unique.append(subm)

    p_top: list[tuple[Any, ...]] = []
    b_top: list[tuple[Any, ...]] = []
    extra_top: list[tuple[Any, ...]] = []
    for subm in reg_mods_unique:
        m_aid = _mod_aid(subm)
        child_edges = tuple(
            (str(cname), (_mod_aid(cmod) if isinstance(cmod, nn.Module) else None))
            for cname, cmod in _static_dict_items(_static_module_registry(subm, "_modules"))
            if isinstance(cmod, nn.Module) or cmod is None
        )
        extra_top.append((("reg_mod_edges", m_aid), type(subm).__module__, type(subm).__qualname__, child_edges))
        for pnm, p in _static_dict_items(_static_module_registry(subm, "_parameters")):
            if p is not None and torch.is_tensor(p):
                p_top.append(((m_aid, str(pnm)), *_desc(p)))
            elif p is None:
                p_top.append(((m_aid, str(pnm)), None))
        for bnm, b in _static_dict_items(_static_module_registry(subm, "_buffers")):
            if b is not None and torch.is_tensor(b):
                b_top.append(((m_aid, str(bnm)), *_desc(b)))
            elif b is None:
                b_top.append(((m_aid, str(bnm)), None))

    walk_seen: set[int] = set()
    deferred_sets: list[tuple[Any, tuple[Any, ...]]] = []

    def _walk_extra(val: Any, path: tuple[Any, ...]) -> None:
        if torch.is_tensor(val):
            extra_top.append((path, *_desc(val)))
            return
        if _is_exact_immutable_scalar(val) or isinstance(val, (type, types.ModuleType)):
            return
        if np_mod_t is not None and isinstance(val, np_mod_t.ndarray):
            extra_top.append(((*path, "np_arr"), type(val).__module__, type(val).__qualname__, _nd_desc(val)))
            if val.dtype.hasobject:
                for idx_e, el_o in enumerate(_iter_numpy_object_elements(val)):
                    _walk_extra(el_o, (*path, "np_obj", idx_e))
            return
        vid = id(val)
        # Always record EVERY submodule reference edge + alias ID BEFORE deduplicating recursion (kills R9 P0-07 & R13 P0-09/P1-09!).
        if isinstance(val, nn.Module):
            v_aid = _mod_aid(val)
            extra_top.append(((*path, "mod_ref"), v_aid, type(val).__module__, type(val).__qualname__))
            if vid in walk_seen or vid in reg_mod_ids:
                return
            for _, ssub in _static_named_modules(val, remove_duplicate=True):
                sid = id(ssub)
                s_aid = _mod_aid(ssub)
                if sid in walk_seen or sid in reg_mod_ids:
                    continue
                walk_seen.add(sid)
                s_child_edges = tuple(
                    (str(cname), (_mod_aid(cmod) if isinstance(cmod, nn.Module) else None))
                    for cname, cmod in _static_dict_items(_static_module_registry(ssub, "_modules"))
                    if isinstance(cmod, nn.Module) or cmod is None
                )
                extra_top.append(((*path, "unreg_mod_edges", s_aid), type(ssub).__module__, type(ssub).__qualname__, s_child_edges))
                for pnm, p in _static_dict_items(_static_module_registry(ssub, "_parameters")):
                    if p is not None and torch.is_tensor(p):
                        extra_top.append(((*path, "unreg_param", s_aid, str(pnm)), *_desc(p)))
                    elif p is None:
                        extra_top.append(((*path, "unreg_param", s_aid, str(pnm)), None))
                for bnm, b in _static_dict_items(_static_module_registry(ssub, "_buffers")):
                    if b is not None and torch.is_tensor(b):
                        extra_top.append(((*path, "unreg_buf", s_aid, str(bnm)), *_desc(b)))
                    elif b is None:
                        extra_top.append(((*path, "unreg_buf", s_aid, str(bnm)), None))
                for ak, av in sorted(_iter_instance_attr_items(ssub, skip_nn_internal=True), key=lambda kv: str(kv[0])):
                    _walk_extra(av, (*path, "unreg_mod", s_aid, str(ak)))
            return
        if vid in walk_seen:
            return
        walk_seen.add(vid)
        if isinstance(val, (tuple, list, collections.deque)):
            for idx, it in enumerate(_static_seq_iter(val)):
                _walk_extra(it, (*path, idx))
            if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
                for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, (set, frozenset)):
            deferred_sets.append((val, path))
            if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
                for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, dict):
            if isinstance(val, collections.defaultdict) and val.default_factory is not None:
                _walk_extra(val.default_factory, (*path, "default_factory"))
            for idx, (dk_i, dv_i) in enumerate(_static_dict_items(val)):
                _walk_extra(dk_i, (*path, "k", idx))
                _walk_extra(dv_i, (*path, "v", idx))
            if type(val) not in _EXACT_STD_DICT_CONTAINERS:
                for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                    _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, functools.partial):
            _walk_extra(val.func, (*path, "partial_func"))
            _walk_extra(val.args, (*path, "partial_args"))
            _walk_extra(val.keywords, (*path, "partial_kw"))
            for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
            b_self = getattr(val, "__self__", None)
            if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
                _walk_extra(b_self, (*path, "bound_self"))
            if isinstance(val, types.MethodType):
                _walk_extra(val.__func__, (*path, "method_func"))
            return
        if isinstance(val, types.FunctionType):
            if val.__closure__:
                for idx, cell in enumerate(val.__closure__):
                    try:
                        _walk_extra(cell.cell_contents, (*path, "closure", idx))
                    except ValueError:
                        pass
            if val.__defaults__:
                _walk_extra(val.__defaults__, (*path, "defaults"))
            if val.__kwdefaults__:
                _walk_extra(val.__kwdefaults__, (*path, "kwdefaults"))
            for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _walk_extra(av, (*path, "attr", str(ak)))
            return
        for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
            _walk_extra(av, (*path, "attr", str(ak)))

    for subm in reg_mods_unique:
        m_aid = _mod_aid(subm)
        for ak, av in sorted(_iter_instance_attr_items(subm, skip_nn_internal=True), key=lambda kv: str(kv[0])):
            _walk_extra(av, (f"m#{m_aid}", str(ak)))

    # Process deferred unordered set/frozenset containers AFTER all deterministic paths so external aliases & cross-set memberships sort canonically (kills R8 P2-05!)
    if deferred_sets:
        obj_set_mem: dict[int, list[int]] = {}
        st_set_mem: dict[tuple[Any, ...], list[int]] = {}
        for s_idx, (s_val, _) in enumerate(deferred_sets):
            for it in _static_seq_iter(s_val):
                if torch.is_tensor(it):
                    obj_set_mem.setdefault(id(it), []).append(s_idx)
                    stk_m = _storage_identity_key(it) if it.device.type != "meta" else _meta_storage_identity_key(it)
                    if stk_m is not None:
                        st_set_mem.setdefault(stk_m, []).append(s_idx)
        for s_idx, (s_val, path) in enumerate(deferred_sets):
            t_items = [it for it in _static_seq_iter(s_val) if torch.is_tensor(it)]

            def _set_t_sort_key(t: torch.Tensor) -> tuple[Any, ...]:
                tid = id(t)
                stk_m = _storage_identity_key(t) if t.device.type != "meta" else _meta_storage_identity_key(t)
                dt_k = (norm_float_dtype if t.is_floating_point() else str(t.dtype)) if norm_float_dtype is not None else str(t.dtype)
                return (
                    0 if tid in seen_obj else 1,
                    seen_obj.get(tid, -1),
                    0 if (stk_m is not None and stk_m in seen_st) else 1,
                    seen_st.get(stk_m, -1) if stk_m is not None else -1,
                    tuple(obj_set_mem.get(tid, ())),
                    tuple(st_set_mem.get(stk_m, ())) if stk_m is not None else (),
                    tuple(t.shape),
                    tuple(t.stride()),
                    int(t.storage_offset()),
                    bool(t.is_conj()),
                    bool(t.is_neg()),
                    dt_k,
                )

            t_items.sort(key=_set_t_sort_key)
            for idx_t, t_it in enumerate(t_items):
                extra_top.append(((*path, "set_t", idx_t), *_desc(t_it)))
            non_t_items = [it for it in _static_seq_iter(s_val) if not torch.is_tensor(it)]
            non_t_items.sort(key=lambda x: _canonical_set_member_sort_key(x, norm_float_dtype=norm_float_dtype))
            for idx_nt, it in enumerate(non_t_items):
                _walk_extra(it, (*path, "set_item", idx_nt))

    return p_top, b_top, extra_top


def _has_dangling_tensor_alias(
    val: Any,
    replaced_ids: set[int],
    replaced_st_keys: set[tuple[Any, ...]],
    _seen: set[int] | None = None,
) -> bool:
    """Detect non-registered attributes holding dangling references or storage views to replaced tensors (kills R6 P1-06 & R7 P0-01!)."""
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return False
    seen.add(oid)
    if torch.is_tensor(val):
        if oid in replaced_ids:
            return True
        st_k = _storage_identity_key(val)
        if st_k is not None and st_k in replaced_st_keys:
            return True
        return False
    if _is_exact_immutable_scalar(val) or isinstance(val, (type, types.ModuleType, nn.Module)):
        return False
    if isinstance(val, (tuple, list, set, frozenset, collections.deque)):
        if any(_has_dangling_tensor_alias(v, replaced_ids, replaced_st_keys, seen) for v in _static_seq_iter(val)):
            return True
        if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
                    return True
        return False
    if isinstance(val, dict):
        if isinstance(val, collections.defaultdict) and val.default_factory is not None:
            if _has_dangling_tensor_alias(val.default_factory, replaced_ids, replaced_st_keys, seen):
                return True
        if any(
            _has_dangling_tensor_alias(k, replaced_ids, replaced_st_keys, seen)
            or _has_dangling_tensor_alias(v, replaced_ids, replaced_st_keys, seen)
            for k, v in _static_dict_items(val)
        ):
            return True
        if type(val) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
                    return True
        return False
    if isinstance(val, functools.partial):
        if (
            _has_dangling_tensor_alias(val.func, replaced_ids, replaced_st_keys, seen)
            or _has_dangling_tensor_alias(val.args, replaced_ids, replaced_st_keys, seen)
            or _has_dangling_tensor_alias(val.keywords, replaced_ids, replaced_st_keys, seen)
        ):
            return True
        for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
            if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
                return True
        return False
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(val, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            if _has_dangling_tensor_alias(b_self, replaced_ids, replaced_st_keys, seen):
                return True
        if isinstance(val, types.MethodType) and _has_dangling_tensor_alias(val.__func__, replaced_ids, replaced_st_keys, seen):
            return True
        return False
    if isinstance(val, types.FunctionType):
        if val.__closure__:
            for cell in val.__closure__:
                try:
                    if _has_dangling_tensor_alias(cell.cell_contents, replaced_ids, replaced_st_keys, seen):
                        return True
                except ValueError:
                    pass
        if val.__defaults__ and _has_dangling_tensor_alias(val.__defaults__, replaced_ids, replaced_st_keys, seen):
            return True
        if val.__kwdefaults__ and _has_dangling_tensor_alias(val.__kwdefaults__, replaced_ids, replaced_st_keys, seen):
            return True
    for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
        if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
            return True
    return False


def _tensor_or_base_has_grad(t: torch.Tensor) -> bool:
    """Return True if `t` or any hidden `_base` tensor carries a non-None `.grad`."""
    cur: Any = t
    seen_ids: set[int] = set()
    while cur is not None and torch.is_tensor(cur):
        cid = id(cur)
        if cid in seen_ids:
            break
        seen_ids.add(cid)
        if cur.grad is not None:
            return True
        cur = cur._base
    return False


def _cast_module_preserve_complex(mod: nn.Module, dev: torch.device, target_dt: torch.dtype) -> tuple[nn.Module, bool]:
    """Move module to `dev` preserving shared parameter/buffer/non-registered-attr object & storage aliases, casting direct tensor attrs, and rejecting any uncastable or dangling reachable tensor (kills P1-08, R6 P1-06, R7 P0-01 & P1-07!)."""
    c_dt = torch.complex128 if target_dt == torch.float64 else torch.complex64
    pre_topology = _collect_module_alias_topology(mod)

    # Collect storage dtype & view-count maps across ALL reachable tensors so multi-dtype & sibling views preserve shared `_version`/`_base` (kills R10 P1-01!)
    all_reachable = _collect_all_reachable_tensors(mod)
    if any(_tensor_or_base_has_grad(t_r) for t_r in all_reachable):
        return mod, False
    st_dtypes = _check_no_cycles_and_collect_storage_dtypes(all_reachable)
    st_counts = _collect_storage_view_counts(all_reachable)
    replaced_ids: set[int] = set()
    replaced_st_keys: set[tuple[Any, ...]] = set()

    def _mark_replaced(t_old: torch.Tensor) -> None:
        replaced_ids.add(id(t_old))
        st_k = _storage_identity_key(t_old)
        if st_k is not None:
            replaced_st_keys.add(st_k)

    param_memo: dict[int, nn.Parameter] = {}
    buf_memo: dict[int, torch.Tensor] = {}
    extra_memo: dict[int, torch.Tensor] = {}
    st_memo: dict[tuple[Any, ...], Any] = {}
    base_clone_memo: dict[int, torch.Tensor] = {}

    def _target_dt_for(t: torch.Tensor) -> torch.dtype:
        if t.is_complex():
            return c_dt
        if t.is_floating_point():
            return target_dt
        return t.dtype

    all_mods_for_cast = _collect_all_reachable_modules(mod)
    seen_mods: set[int] = set()
    for subm in all_mods_for_cast:
        if id(subm) in seen_mods:
            continue
        seen_mods.add(id(subm))
        p_reg = _static_module_registry(subm, "_parameters")
        for k, p in list(_static_dict_items(p_reg)):
            if p is None:
                continue
            _mark_replaced(p)
            pid = id(p)
            if pid in param_memo:
                p_reg[k] = param_memo[pid]
                continue
            new_p = _clone_tensor_preserve_storage(p, dev, _target_dt_for(p), st_memo, st_dtypes, st_counts, base_clone_memo)
            if type(new_p) is not nn.Parameter:
                new_p = nn.Parameter(new_p, requires_grad=p.requires_grad)
            param_memo[pid] = new_p
            p_reg[k] = new_p
        b_reg = _static_module_registry(subm, "_buffers")
        for k, b in list(_static_dict_items(b_reg)):
            if b is None:
                continue
            _mark_replaced(b)
            bid = id(b)
            if bid in buf_memo:
                b_reg[k] = buf_memo[bid]
                continue
            t_cast = _clone_tensor_preserve_storage(b, dev, _target_dt_for(b), st_memo, st_dtypes, st_counts, base_clone_memo)
            buf_memo[bid] = t_cast
            b_reg[k] = t_cast

    # Also cast direct non-registered tensor attributes in `__dict__` and writable `MemberDescriptorType` slots (kills R7 P1-07, R8 P1-05 & R10 P1-08!)
    seen_mods_extra: set[int] = set()
    for subm in all_mods_for_cast:
        if id(subm) in seen_mods_extra:
            continue
        seen_mods_extra.add(id(subm))
        d = _static_instance_dict(subm)
        if isinstance(d, dict):
            for k, av in list(_static_dict_items(d)):
                if k in _NN_INTERNAL_DICT_KEYS or not torch.is_tensor(av):
                    continue
                aid = id(av)
                if aid in param_memo:
                    d[k] = param_memo[aid]
                elif aid in buf_memo:
                    d[k] = buf_memo[aid]
                elif aid in extra_memo:
                    d[k] = extra_memo[aid]
                else:
                    _mark_replaced(av)
                    t_cast = _clone_tensor_preserve_storage(av, dev, _target_dt_for(av), st_memo, st_dtypes, st_counts, base_clone_memo)
                    extra_memo[aid] = t_cast
                    d[k] = t_cast
        seen_slot_descs: set[int] = set()
        for cls in type(subm).__mro__:
            if cls is object:
                continue
            for attr_name, desc in cls.__dict__.items():
                if not isinstance(desc, types.MemberDescriptorType) or id(desc) in seen_slot_descs:
                    continue
                seen_slot_descs.add(id(desc))
                if attr_name in ("__dict__", "__weakref__") or attr_name in _NN_INTERNAL_DICT_KEYS:
                    continue
                try:
                    av = desc.__get__(subm, type(subm))
                except AttributeError:
                    continue
                if not torch.is_tensor(av):
                    continue
                aid = id(av)
                if aid in param_memo:
                    new_t: torch.Tensor = param_memo[aid]
                elif aid in buf_memo:
                    new_t = buf_memo[aid]
                elif aid in extra_memo:
                    new_t = extra_memo[aid]
                else:
                    _mark_replaced(av)
                    new_t = _clone_tensor_preserve_storage(av, dev, _target_dt_for(av), st_memo, st_dtypes, st_counts, base_clone_memo)
                    extra_memo[aid] = new_t
                try:
                    desc.__set__(subm, new_t)
                except Exception:
                    return mod, False

    post_topology = _collect_module_alias_topology(mod)
    if pre_topology != post_topology:
        return mod, False
    # Reject dangling non-registered attribute aliases (e.g., `self.cache = [self.weight]`) left pointing at pre-cast tensors!
    for subm in all_mods_for_cast:
        for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
            if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys):
                return mod, False
    # Verify EVERY reachable tensor (registered + arbitrarily nested non-registered) matches target device & precision! (Kills R7 P1-07!)
    for t_post in _collect_all_reachable_tensors(mod):
        if not _device_matches_target(str(t_post.device), dev):
            return mod, False
        if t_post.is_floating_point() and t_post.dtype != target_dt:
            return mod, False
        if t_post.is_complex() and t_post.dtype != c_dt:
            return mod, False
    return mod, True


_EXACT_IMMUTABLE_SCALAR_TYPES = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        range,
        type(Ellipsis),
        type(NotImplemented),
        Fraction,
        Decimal,
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
    }
)


def _is_exact_immutable_scalar(val: Any) -> bool:
    """Exact-class scalar allowlist rejecting primitive subclasses like `StatefulInt(int)` (kills R8 P1-01!) via identity-only `is` checks."""
    t = type(val)
    return any(t is allowed for allowed in _EXACT_IMMUTABLE_SCALAR_TYPES)


_SAFE_COPY_PROTOCOL_MODULES = (
    "builtins",
    "math",
    "cmath",
    "operator",
    "itertools",
    "numbers",
    "collections",
    "torch",
    "numpy",
    "fractions",
    "decimal",
    "enum",
    "pathlib",
    "re",
    "dataclasses",
    "typing",
)


def _is_safe_std_module(mod_name: str) -> bool:
    """Exact or dot-separated submodule match (prevents `'re'` from matching `'research'`/`'registry'`; kills R7 P1-03!)."""
    return any(mod_name == m or mod_name.startswith(m + ".") for m in _SAFE_COPY_PROTOCOL_MODULES)


def _is_trusted_module_obj(val: Any) -> bool:
    """Only genuine live stdlib/torch/numpy module objects are treated as trusted readonly namespaces (kills R8 P0-04!)."""
    if type(val) is not types.ModuleType:
        return False
    mname = str(getattr(val, "__name__", "") or "")
    if not _is_safe_std_module(mname):
        return False
    return sys.modules.get(mname) is val


def _is_trusted_immutable_type(val: Any) -> bool:
    """Only genuine trusted builtin/stdlib/torch/numpy types are immutable; rejects user classes like `Shared` (kills R8 P0-03!)."""
    if type(val) is not type:
        return False
    mname = str(getattr(val, "__module__", "") or "")
    if not _is_safe_std_module(mname):
        return False
    if mname == "builtins":
        return getattr(builtins, val.__name__, None) is val
    mod_obj = sys.modules.get(mname)
    if mod_obj is None:
        return False
    cur: Any = mod_obj
    for part in str(getattr(val, "__qualname__", "") or "").split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return False
    return cur is val


_HOOK_DICT_ATTRS = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
)

_GLOBAL_NN_HOOK_REGISTRIES = (
    "_global_forward_hooks",
    "_global_forward_pre_hooks",
    "_global_backward_hooks",
    "_global_backward_pre_hooks",
    "_global_state_dict_pre_hooks",
    "_global_state_dict_post_hooks",
)


def _has_global_nn_module_hooks() -> bool:
    """Detect active PyTorch global `nn.Module` hooks that execute even on isolated clones (kills R8 P0-08!)."""
    mod_mod = getattr(nn.modules, "module", None)
    if mod_mod is None:
        return False
    for reg_name in _GLOBAL_NN_HOOK_REGISTRIES:
        reg = getattr(mod_mod, reg_name, None)
        if isinstance(reg, dict) and len(reg) > 0:
            return True
    return False


_NN_INTERNAL_DICT_KEYS = frozenset(
    {
        "_modules",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_is_full_backward_hook",
        "training",
        "_version",
    }
)


_UNSAFE_BUILTIN_ESCAPE_OBJS: tuple[Any, ...] = (
    eval,
    exec,
    compile,
    __import__,
    open,
    input,
    breakpoint,
    setattr,
    delattr,
    vars,
    globals,
    locals,
    operator.setitem,
    operator.delitem,
    operator.attrgetter,
    operator.methodcaller,
)
_UNSAFE_BUILTIN_ESCAPE_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "setitem",
        "delitem",
        "attrgetter",
        "methodcaller",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__subclasses__",
    }
)


def _is_safe_unbound_builtin(val: Any) -> bool:
    """Only pure side-effect-free builtins unbound or bound to trusted stdlib/torch modules or trusted immutable types are immutable (kills R6 P0-03, R8 P0-03/04 & R52 P0!)."""
    if not isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return False
    for bad_b in _UNSAFE_BUILTIN_ESCAPE_OBJS:
        if val is bad_b:
            return False
    try:
        b_name = object.__getattribute__(val, "__name__")
    except Exception:
        b_name = None
    if isinstance(b_name, str) and (b_name in _UNSAFE_BUILTIN_ESCAPE_NAMES or b_name in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS):
        return False
    b_self = getattr(val, "__self__", None)
    if b_self is None:
        return True
    if isinstance(b_self, types.ModuleType):
        return _is_trusted_module_obj(b_self)
    if isinstance(b_self, type):
        return _is_trusted_immutable_type(b_self)
    return False


def _attr_has_unisolated_state(
    val: Any,
    orig_mutable_ids: set[int],
    orig_st_keys: set[tuple[Any, ...]] | None = None,
    _seen: set[int] | None = None,
) -> bool:
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return False
    seen.add(oid)
    if _is_exact_immutable_scalar(val):
        return False
    if isinstance(val, types.ModuleType):
        return not _is_trusted_module_obj(val)
    if isinstance(val, type):
        return not _is_trusted_immutable_type(val)
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        if _is_safe_unbound_builtin(val):
            return False
        b_self = getattr(val, "__self__", None)
        if b_self is None:
            return False
        if id(b_self) in orig_mutable_ids or not _is_strictly_immutable(b_self):
            return True
        return _attr_has_unisolated_state(b_self, orig_mutable_ids, orig_st_keys, seen)
    if isinstance(val, types.FunctionType):
        if val.__closure__ is not None:
            return True
        if not str(getattr(val, "__module__", "")).startswith("torch."):
            return True
        return False
    if isinstance(val, (types.MethodType, functools.partial)):
        return True
    np_mod_a = sys.modules.get("numpy")
    if np_mod_a is not None and isinstance(val, (np_mod_a.ndarray, np_mod_a.generic)):
        if _np_dtype_has_unsafe_metadata(val.dtype):
            return True
        if isinstance(val, np_mod_a.ndarray):
            cur_nb = getattr(val, "base", None)
            seen_nb_a: set[int] = {oid}
            while cur_nb is not None and id(cur_nb) not in seen_nb_a:
                if id(cur_nb) in orig_mutable_ids:
                    return True
                seen_nb_a.add(id(cur_nb))
                cur_nb = getattr(cur_nb, "base", None)
    if torch.is_tensor(val):
        if type(val) not in (torch.Tensor, nn.Parameter):
            return True
        if oid in orig_mutable_ids:
            return True
        if orig_st_keys:
            st_k = _storage_identity_key(val)
            if st_k is not None and st_k in orig_st_keys:
                return True
        return False
    if isinstance(val, (tuple, frozenset)):
        if any(_attr_has_unisolated_state(v, orig_mutable_ids, orig_st_keys, seen) for v in _static_seq_iter(val)):
            return True
        if type(val) not in (tuple, frozenset):
            if oid in orig_mutable_ids:
                return True
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
                    return True
        return False
    if oid in orig_mutable_ids:
        return True
    if isinstance(val, (list, set, collections.deque)):
        if any(_attr_has_unisolated_state(v, orig_mutable_ids, orig_st_keys, seen) for v in _static_seq_iter(val)):
            return True
        if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
                    return True
        return False
    if isinstance(val, dict):
        if isinstance(val, collections.defaultdict) and val.default_factory is not None:
            if _attr_has_unisolated_state(val.default_factory, orig_mutable_ids, orig_st_keys, seen):
                return True
        if any(
            _attr_has_unisolated_state(k, orig_mutable_ids, orig_st_keys, seen)
            or _attr_has_unisolated_state(v, orig_mutable_ids, orig_st_keys, seen)
            for k, v in _static_dict_items(val)
        ):
            return True
        if type(val) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
                    return True
        return False
    if isinstance(val, nn.Module):
        if _class_has_unisolated_state(type(val)):
            return True
        for h_attr in _HOOK_DICT_ATTRS:
            h_map = _static_module_registry(val, h_attr)
            if isinstance(h_map, dict) and len(h_map) > 0:
                return True
    else:
        val_cls = type(val)
        if not _is_trusted_immutable_type(val_cls) and val_cls not in _EXACT_SAFE_COPY_TYPES:
            if _class_has_unisolated_state(val_cls):
                return True
    # Recursively audit custom objects (`__dict__` + all `__slots__` including private/shadowed) so wrappers cannot hide shared internals!
    for _, av in _iter_instance_attr_items(val, skip_nn_internal=isinstance(val, nn.Module)):
        if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
            return True
    return False


def _collect_orig_mutable_ids(
    val: Any,
    out: set[int],
    out_st_keys: set[tuple[Any, ...]] | None = None,
    _seen: set[int] | None = None,
) -> None:
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return
    seen.add(oid)
    if _is_exact_immutable_scalar(val):
        return
    if isinstance(val, types.ModuleType):
        if not _is_trusted_module_obj(val):
            out.add(oid)
        return
    if isinstance(val, type):
        if not _is_trusted_immutable_type(val):
            out.add(oid)
        return
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        if _is_safe_unbound_builtin(val):
            return
        out.add(oid)
        b_self = getattr(val, "__self__", None)
        if b_self is not None:
            _collect_orig_mutable_ids(b_self, out, out_st_keys, seen)
        return
    if torch.is_tensor(val):
        out.add(oid)
        if out_st_keys is not None:
            st_k = _storage_identity_key(val)
            if st_k is not None:
                out_st_keys.add(st_k)
        return
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(val, (np_mod.ndarray, np_mod.generic)):
        if _np_dtype_has_unsafe_metadata(val.dtype):
            out.add(oid)
        if isinstance(val, np_mod.ndarray):
            out.add(oid)
            cur_nb = getattr(val, "base", None)
            seen_nb_m: set[int] = {oid}
            while cur_nb is not None and id(cur_nb) not in seen_nb_m:
                seen_nb_m.add(id(cur_nb))
                out.add(id(cur_nb))
                if torch.is_tensor(cur_nb) and out_st_keys is not None:
                    st_kn = _storage_identity_key(cur_nb)
                    if st_kn is not None:
                        out_st_keys.add(st_kn)
                cur_nb = getattr(cur_nb, "base", None)
            if val.dtype.hasobject:
                for elem in _iter_numpy_object_elements(val):
                    _collect_orig_mutable_ids(elem, out, out_st_keys, seen)
            return
        if isinstance(val, np_mod.void) and val.dtype.hasobject:
            out.add(oid)
            for elem in _iter_numpy_object_elements(val):
                _collect_orig_mutable_ids(elem, out, out_st_keys, seen)
            return
        return
    if isinstance(val, (tuple, frozenset)):
        for v in _static_seq_iter(val):
            _collect_orig_mutable_ids(v, out, out_st_keys, seen)
        is_clean_nt_shell = (
            isinstance(val, tuple)
            and _is_clean_namedtuple_class(type(val))
            and _static_instance_dict(val) is None
        )
        if type(val) not in (tuple, frozenset) and not is_clean_nt_shell:
            out.add(oid)
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    out.add(oid)
    if isinstance(val, (list, set, collections.deque)):
        for v in _static_seq_iter(val):
            _collect_orig_mutable_ids(v, out, out_st_keys, seen)
        if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    if isinstance(val, dict):
        if isinstance(val, collections.defaultdict) and val.default_factory is not None:
            _collect_orig_mutable_ids(val.default_factory, out, out_st_keys, seen)
        for k, v in _static_dict_items(val):
            _collect_orig_mutable_ids(k, out, out_st_keys, seen)
            _collect_orig_mutable_ids(v, out, out_st_keys, seen)
        if type(val) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    if isinstance(val, nn.Module):
        for _, subm in _static_named_modules(val, remove_duplicate=True):
            out.add(id(subm))
            for _, p in _static_dict_items(_static_module_registry(subm, "_parameters")):
                if p is not None:
                    _collect_orig_mutable_ids(p, out, out_st_keys, seen)
            for _, b in _static_dict_items(_static_module_registry(subm, "_buffers")):
                if b is not None:
                    _collect_orig_mutable_ids(b, out, out_st_keys, seen)
            for h_attr in _HOOK_DICT_ATTRS:
                h_map = _static_module_registry(subm, h_attr)
                if isinstance(h_map, dict):
                    for hk, hv in _static_dict_items(h_map):
                        _collect_orig_mutable_ids(hk, out, out_st_keys, seen)
                        _collect_orig_mutable_ids(hv, out, out_st_keys, seen)
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    if isinstance(val, functools.partial):
        _collect_orig_mutable_ids(val.func, out, out_st_keys, seen)
        _collect_orig_mutable_ids(val.args, out, out_st_keys, seen)
        _collect_orig_mutable_ids(val.keywords, out, out_st_keys, seen)
    elif isinstance(val, types.MethodType):
        b_self = getattr(val, "__self__", None)
        if b_self is not None:
            _collect_orig_mutable_ids(b_self, out, out_st_keys, seen)
        _collect_orig_mutable_ids(val.__func__, out, out_st_keys, seen)
    elif isinstance(val, types.FunctionType):
        if val.__closure__:
            for cell in val.__closure__:
                try:
                    _collect_orig_mutable_ids(cell.cell_contents, out, out_st_keys, seen)
                except ValueError:
                    pass
        if val.__defaults__:
            _collect_orig_mutable_ids(val.__defaults__, out, out_st_keys, seen)
        if val.__kwdefaults__:
            _collect_orig_mutable_ids(val.__kwdefaults__, out, out_st_keys, seen)
    for _, av in _iter_instance_attr_items(val, skip_nn_internal=isinstance(val, nn.Module)):
        _collect_orig_mutable_ids(av, out, out_st_keys, seen)


_SAFE_ENUM_INTERNAL_ATTRS = frozenset(
    {
        "__module__",
        "__doc__",
        "__qualname__",
        "__firstlineno__",
        "__static_attributes__",
        "__annotations__",
        "__dict__",
        "__weakref__",
        "__new__",
        "__format__",
        "__members__",
        "_generate_next_value_",
        "_new_member_",
        "_use_args_",
        "_member_names_",
        "_member_map_",
        "_value2member_map_",
        "_unhashable_values_",
        "_unhashable_values_map_",
        "_member_type_",
        "_value_repr_",
        "_all_bits_",
        "_flag_mask_",
        "_singles_mask_",
        "_inverted_",
        "_boundary_",
    }
)


def _is_clean_immutable_enum_member(val: Any) -> bool:
    if not (isinstance(val, enum.Enum) and not callable(val)):
        return False
    cls_e = type(val)
    if type(cls_e) is not enum.EnumType:
        return False
    if not _is_exact_immutable_scalar(getattr(val, "_value_", None)):
        return False
    ed = getattr(val, "__dict__", None)
    if not isinstance(ed, dict):
        return False
    if not all(
        (ek == "__objclass__" and ev is cls_e)
        or (type(ek) is str and _is_exact_immutable_scalar(ev))
        for ek, ev in _static_dict_items(ed)
    ):
        return False
    for base in cls_e.__mro__:
        if base in (object, enum.Enum, enum.IntEnum, enum.Flag, enum.IntFlag, int, str) or base.__module__ == "enum":
            continue
        for ck, cv in base.__dict__.items():
            if ck in _SAFE_ENUM_INTERNAL_ATTRS:
                continue
            if isinstance(cv, cls_e):
                if not _is_exact_immutable_scalar(getattr(cv, "_value_", None)):
                    return False
                continue
            if not _is_exact_immutable_scalar(cv):
                return False
    return True


def _is_strictly_immutable(val: Any, _seen: set[int] | None = None) -> bool:
    """Strict transitive immutability check (rejects arbitrary user classes/modules, primitive subclasses, AND tuple/frozenset subclasses; kills R8 P0-03/04, P1-01, P2-04!)."""
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return True
    seen.add(oid)
    if _is_exact_immutable_scalar(val):
        return True
    if _is_clean_immutable_enum_member(val):
        return True
    if isinstance(val, types.ModuleType):
        return _is_trusted_module_obj(val)
    if isinstance(val, type):
        return _is_trusted_immutable_type(val)
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return _is_safe_unbound_builtin(val)
    # Only EXACT tuple/frozenset (subclasses can carry mutable __dict__ or writable __slots__! Kills R8 P2-04)
    if type(val) is tuple or type(val) is frozenset:
        return all(_is_strictly_immutable(v, seen) for v in val)
    return False


def _np_dtype_has_unsafe_metadata(
    dt: Any,
    _seen: set[int] | None = None,
    _safe_memo: set[int] | None = None,
) -> bool:
    """Recursively reject NumPy dtypes carrying mutable `.metadata` in O(unique dtypes) across DAGs (kills R16 P0-04 & R18 P1-08!)."""
    if dt is None:
        return False
    seen = _seen if _seen is not None else set()
    safe_memo = _safe_memo if _safe_memo is not None else set()
    did = id(dt)
    if did in safe_memo or did in seen:
        return False
    seen.add(did)
    try:
        meta = getattr(dt, "metadata", None)
        if meta is not None:
            if not isinstance(meta, (dict, types.MappingProxyType)):
                return True
            for mk, mv in meta.items():
                if not (_is_strictly_immutable(mk) and _is_strictly_immutable(mv)):
                    return True
        subdt = getattr(dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            if _np_dtype_has_unsafe_metadata(base_sub, seen, safe_memo):
                return True
        fields = getattr(dt, "fields", None)
        if fields:
            for _fn, finfo in fields.items():
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                if _np_dtype_has_unsafe_metadata(fdt, seen, safe_memo):
                    return True
        safe_memo.add(did)
        return False
    finally:
        seen.discard(did)


def _serialize_np_dtype_metadata_safe(
    dt: Any,
    _active: set[int] | None = None,
    _memo: dict[int, Any] | None = None,
) -> Any:
    """Return deterministic JSON-serializable metadata summary if a NumPy dtype has immutable metadata."""
    if dt is None:
        return None
    active = _active if _active is not None else set()
    memo = _memo if _memo is not None else {}
    did = id(dt)
    if did in active:
        return None
    if did in memo:
        return memo[did]
    active.add(did)
    try:
        out: dict[str, Any] = {}
        meta = getattr(dt, "metadata", None)
        if meta is not None:
            if not isinstance(meta, (dict, types.MappingProxyType)):
                res_bad = {"__unsafe__": type(meta).__qualname__}
                memo[did] = res_bad
                return res_bad
            m_items = []
            for mk, mv in sorted(meta.items(), key=lambda kv: repr(kv[0])):
                if _is_strictly_immutable(mk) and _is_strictly_immutable(mv):
                    m_items.append([repr(mk), repr(mv)])
                else:
                    m_items.append([repr(mk), f"__mutable__:{type(mv).__qualname__}"])
            if m_items:
                out["meta"] = m_items
        subdt = getattr(dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            sm = _serialize_np_dtype_metadata_safe(base_sub, active, memo)
            if sm is not None:
                out["subdtype"] = sm
        fields = getattr(dt, "fields", None)
        if fields:
            f_out = {}
            for fn, finfo in sorted(fields.items(), key=lambda kv: str(kv[0])):
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                fm = _serialize_np_dtype_metadata_safe(fdt, active, memo)
                if fm is not None:
                    f_out[str(fn)] = fm
            if f_out:
                out["fields"] = f_out
        res = out if out else None
        memo[did] = res
        return res
    finally:
        active.discard(did)


def _safe_type_mro(cls_obj: type) -> tuple[type, ...]:
    """Read `cls_obj.__mro__` directly via `type.__getattribute__` without invoking custom metaclass `__getattribute__`."""
    try:
        return tuple(type.__getattribute__(cls_obj, "__mro__"))
    except Exception:
        return ()


def _safe_type_dict(cls_obj: type) -> Any:
    """Read `cls_obj.__dict__` directly via `type.__getattribute__` without invoking custom metaclass `__getattribute__`."""
    try:
        d = type.__getattribute__(cls_obj, "__dict__")
        return d if isinstance(d, (dict, types.MappingProxyType)) else {}
    except Exception:
        return {}


def _static_cls_attr(cls_obj: type, name: str, default: Any = None) -> Any:
    """Look up `name` statically across `cls_obj.__mro__` without invoking custom metaclass `__getattribute__` or `__getattr__`."""
    for base in _safe_type_mro(cls_obj):
        bd = _safe_type_dict(base)
        if name in bd:
            return bd[name]
    return default


def _has_custom_metaclass_getattribute(cls_obj: type) -> bool:
    """Return True iff `cls_obj` (or any base in its MRO) has a metaclass defining custom `__getattribute__` or `__getattr__`."""
    for base in _safe_type_mro(cls_obj):
        meta = type(base)
        if meta is type:
            continue
        if type(meta) is not type:
            return True
        meta_mro = _safe_type_mro(meta)
        for mb in meta_mro:
            md = _safe_type_dict(mb)
            if "__getattr__" in md:
                return True
        for mb in meta_mro:
            md = _safe_type_dict(mb)
            if "__getattribute__" in md:
                ga_fn = md["__getattribute__"]
                if ga_fn is not type.__getattribute__ and ga_fn is not object.__getattribute__:
                    return True
                break
    return False


def _instance_has_custom_copy_hooks(obj: Any) -> bool:
    """Statically detect instance-level copy/pickle hooks in `__dict__` or slots WITHOUT invoking descriptors or user code (kills R8 P1-02, R10 P1-08 & R11 P2-01!)."""
    d = _static_instance_dict(obj)
    if isinstance(d, dict):
        for k_d, _ in _static_dict_items(d):
            if type(k_d) is str and k_d in _COPY_PROTOCOL_HOOKS:
                return True
    seen_descs: set[int] = set()
    for cls in _safe_type_mro(type(obj)):
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        cls_d = _safe_type_dict(cls)
        for h in _COPY_PROTOCOL_HOOKS:
            desc = cls_d.get(h)
            if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_descs:
                seen_descs.add(id(desc))
                try:
                    desc.__get__(obj, type(obj))
                    return True
                except AttributeError:
                    pass
    return False


def _collect_module_slot_state(mod: nn.Module) -> list[tuple[Any, ...]]:
    """Capture non-internal slot bindings across ALL reachable modules so `nn.Module.__getstate__` slot drops after deepcopy are caught (kills R8 P1-04!)."""

    def _slot_val_sig(v: Any, depth: int = 0) -> Any:
        if torch.is_tensor(v):
            return ("tensor", tuple(v.shape), str(v.dtype))
        if _is_exact_immutable_scalar(v):
            return ("scalar", type(v).__qualname__, repr(v))
        if depth < 2 and isinstance(v, (tuple, list)) and _static_len(v) <= 32:
            return (type(v).__qualname__, tuple(_slot_val_sig(x, depth + 1) for x in _static_seq_iter(v)))
        return ("obj", type(v).__module__, type(v).__qualname__)

    rows: list[tuple[Any, ...]] = []
    for m_idx, subm in enumerate(_collect_all_reachable_modules(mod)):
        seen_descs: set[int] = set()
        mod_slots: list[tuple[Any, ...]] = []
        for cls in _safe_type_mro(type(subm)):
            if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
                continue
            for attr_name, desc in sorted(_safe_type_dict(cls).items(), key=lambda kv: kv[0]):
                if not isinstance(desc, types.MemberDescriptorType) or id(desc) in seen_descs:
                    continue
                seen_descs.add(id(desc))
                if attr_name in ("__dict__", "__weakref__") or attr_name in _NN_INTERNAL_DICT_KEYS:
                    continue
                try:
                    val = desc.__get__(subm, type(subm))
                    mod_slots.append((cls.__qualname__, attr_name, True, _slot_val_sig(val)))
                except AttributeError:
                    mod_slots.append((cls.__qualname__, attr_name, False, None))
        rows.append((m_idx, type(subm).__qualname__, tuple(mod_slots)))
    return rows


def _class_has_shadowed_slots(cls: type) -> bool:
    """Detect shadowed inherited `__slots__` across MRO where Python's default deepcopy (`__getstate__` dict) silently drops parent slot values."""
    seen_slot_names: set[str] = set()
    seen_desc_ids: set[int] = set()
    for base in _safe_type_mro(cls):
        if base is object:
            continue
        for attr_name, desc in _safe_type_dict(base).items():
            if not isinstance(desc, types.MemberDescriptorType):
                continue
            did = id(desc)
            if did in seen_desc_ids or attr_name in ("__dict__", "__weakref__"):
                continue
            seen_desc_ids.add(did)
            if attr_name in seen_slot_names:
                return True
            seen_slot_names.add(attr_name)
    return False


def _class_has_custom_copy_hooks(cls: type, *, is_nn_module: bool = False) -> bool:
    """Check ALL 7 copy/pickle hooks (`__deepcopy__`, `__getstate__`, `__setstate__`, `__reduce__`, `__reduce_ex__`, `__getnewargs__`, `__getnewargs_ex__`) AND shadowed inherited slots on `cls` (kills R7 P0-02, P0-04, P1-02, P1-03!)."""
    if any(cls is safe_t for safe_t in _EXACT_SAFE_COPY_TYPES):
        return False
    if _has_custom_metaclass_getattribute(cls):
        return True
    if _class_has_shadowed_slots(cls):
        return True
    ga_cls = None
    for b_ga in _safe_type_mro(cls):
        bd_ga = _safe_type_dict(b_ga)
        if "__getattr__" in bd_ga:
            if not (b_ga is nn.Module and bd_ga["__getattr__"] is nn.Module.__getattr__):
                return True
        if ga_cls is None and "__getattribute__" in bd_ga:
            ga_cls = bd_ga["__getattribute__"]
    if ga_cls is not None and ga_cls is not object.__getattribute__:
        if isinstance(ga_cls, types.WrapperDescriptorType):
            owner_ga = getattr(ga_cls, "__objclass__", None)
            try:
                owner_ga_mod = str(type.__getattribute__(owner_ga, "__module__") or "") if isinstance(owner_ga, type) else ""
            except Exception:
                owner_ga_mod = ""
            if not (
                _is_safe_std_module(owner_ga_mod)
                or (isinstance(owner_ga, type) and issubclass(owner_ga, torch.Tensor))
                or owner_ga_mod in ("builtins", "collections", "_collections", "decimal", "fractions", "functools", "numpy", "torch", "torch.nn", "torch.nn.modules.module", "torch.nn.parameter", "re", "weakref")
                or owner_ga_mod.startswith("numpy.")
            ):
                return True
        else:
            return True
    try:
        cls_mod = str(type.__getattribute__(cls, "__module__") or "")
    except Exception:
        cls_mod = ""
    is_namedtuple = issubclass(cls, tuple) and _static_cls_attr(cls, "_fields", None) is not None
    for h in _COPY_PROTOCOL_HOOKS:
        fn = _static_cls_attr(cls, h, None)
        if fn is None:
            continue
        if fn in _BUILTIN_SAFE_COPY_HOOK_IMPLS[h]:
            continue
        fn_mod = str(getattr(fn, "__module__", "") or "")
        if is_nn_module:
            if h == "__deepcopy__":
                return True
            if fn is _static_cls_attr(nn.Module, h, None) or fn_mod.startswith("torch.nn."):
                continue
            return True
        if is_namedtuple and h == "__getnewargs__" and fn_mod == "collections":
            continue
        if _is_safe_std_module(cls_mod) and (not fn_mod or _is_safe_std_module(fn_mod)):
            continue
        return True
    return False


def _has_custom_copy_protocol(obj: Any, _seen: set[int] | None = None) -> bool:
    """Pre-deepcopy scan checking exact scalar/tensor/module allowlists, instance hooks, and internal module registries BEFORE recursing (kills R6 P1-01/05, R7 P0-02/03/04, & R8 P1-01/02/03/07!)."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if _is_exact_immutable_scalar(obj):
        return False
    if isinstance(obj, types.ModuleType):
        return type(obj) is not types.ModuleType
    if isinstance(obj, type):
        return type(obj) is not type
    if _instance_has_custom_copy_hooks(obj):
        return True
    if torch.is_tensor(obj):
        # Exact Tensor/Parameter allowlist ONLY, reject custom Python instance attrs/slots AND non-None `.grad` (silently dropped on deepcopy/cast! Kills R8 P1-01, R10 P1-10 & R15 P0-03!)
        if type(obj) is not torch.Tensor and type(obj) is not nn.Parameter:
            return True
        if _object_has_custom_instance_attrs_or_slots(obj):
            return True
        if _tensor_or_base_has_grad(obj):
            return True
        return False
    if isinstance(obj, functools.partial):
        # Explicitly unsupported for isolated cloning (kills R8 P1-07 contract conflict)
        return True
    np_mod_c = sys.modules.get("numpy")
    if np_mod_c is not None and isinstance(obj, (np_mod_c.ndarray, np_mod_c.generic)):
        if _np_dtype_has_unsafe_metadata(obj.dtype):
            return True
        if isinstance(obj, np_mod_c.ndarray) and obj.dtype.hasobject:
            return any(_has_custom_copy_protocol(el, seen) for el in _iter_numpy_object_elements(obj))
        if isinstance(obj, np_mod_c.void) and obj.dtype.names and obj.dtype.hasobject:
            return any(_has_custom_copy_protocol(obj[fn], seen) for fn in obj.dtype.names)
        return False
    if isinstance(obj, types.FunctionType):
        return False
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            return _has_custom_copy_protocol(b_self, seen)
        return False

    cls = type(obj)
    if isinstance(obj, nn.Module):
        if _class_has_custom_copy_hooks(cls, is_nn_module=True):
            return True
        # Audit internal module registries THEMSELVES (reject dict/set subclasses or instance hooks on `_modules`/`_parameters`/`_buffers`/hooks; kills R9 P1-08!).
        for reg_name in ("_modules", "_parameters", "_buffers", *_HOOK_DICT_ATTRS):
            reg = _static_module_registry(obj, reg_name)
            if reg is not None:
                if (type(reg) is not dict and type(reg) is not collections.OrderedDict) or _instance_has_custom_copy_hooks(reg):
                    return True
        np_set = _static_module_registry(obj, "_non_persistent_buffers_set")
        if np_set is not None:
            if type(np_set) is not set or _instance_has_custom_copy_hooks(np_set):
                return True
        for _, subm in _static_dict_items(_static_module_registry(obj, "_modules")):
            if subm is not None and _has_custom_copy_protocol(subm, seen):
                return True
        for _, p in _static_dict_items(_static_module_registry(obj, "_parameters")):
            if p is not None and _has_custom_copy_protocol(p, seen):
                return True
        for _, b in _static_dict_items(_static_module_registry(obj, "_buffers")):
            if b is not None and _has_custom_copy_protocol(b, seen):
                return True
        for h_attr in _HOOK_DICT_ATTRS:
            h_map = _static_module_registry(obj, h_attr)
            if isinstance(h_map, dict):
                for hk, hv in _static_dict_items(h_map):
                    if _has_custom_copy_protocol(hk, seen) or _has_custom_copy_protocol(hv, seen):
                        return True
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=True):
            if _has_custom_copy_protocol(av, seen):
                return True
        return False

    # Check copy protocol on container subclasses & custom objects FIRST — NEVER skip to elements before checking `type(obj)`!
    if not any(cls is safe_t for safe_t in _EXACT_SAFE_COPY_TYPES):
        if _class_has_custom_copy_hooks(cls, is_nn_module=False):
            return True

    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if any(_has_custom_copy_protocol(v, seen) for v in _static_seq_iter(obj)):
            return True
        if not any(cls is seq_t for seq_t in _EXACT_STD_SEQ_CONTAINERS):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_custom_copy_protocol(av, seen):
                    return True
        return False
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            if _has_custom_copy_protocol(obj.default_factory, seen):
                return True
        if any(_has_custom_copy_protocol(k, seen) or _has_custom_copy_protocol(v, seen) for k, v in _static_dict_items(obj)):
            return True
        if not any(cls is dct_t for dct_t in _EXACT_STD_DICT_CONTAINERS):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_custom_copy_protocol(av, seen):
                    return True
        return False
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        if _has_custom_copy_protocol(av, seen):
            return True
    return False


def _collect_live_tensor_identities(obj: Any, _seen: set[int] | None = None) -> tuple[set[int], set[tuple[Any, ...]]]:
    """Collect `(tensor_ids, storage_keys)` reachable from a module, callable (including defaults & bound self), or input graph (kills R6 P1-07 & R7 P0-03/04, P1-04/05!)."""
    t_ids: set[int] = set()
    st_keys: set[tuple[Any, ...]] = set()
    for t in _collect_all_reachable_tensors(obj, _seen):
        t_ids.add(id(t))
        st_k = _storage_identity_key(t)
        if st_k is not None:
            st_keys.add(st_k)
    return t_ids, st_keys


_SAFE_TORCH_CLASS_ATTRS = frozenset(
    {
        "__constants__",
        "__annotations__",
        "_parameters",
        "_buffers",
        "_modules",
        "dump_patches",
        "T_destination",
        "call_super_init",
        "training",
    }
)


_SAFE_NON_CALLABLE_CLASS_DUNDERS = frozenset(
    {
        "__module__",
        "__doc__",
        "__qualname__",
        "__dict__",
        "__weakref__",
        "__annotations__",
        "__slots__",
        "__firstlineno__",
        "__static_attributes__",
        "__match_args__",
        "__orig_bases__",
        "__parameters__",
        "__type_params__",
        "__abstractmethods__",
        "__abc_impl",
        "__slotnames__",
        "__dataclass_fields__",
        "__dataclass_params__",
    }
)
_UNSAFE_SHARED_META_ATTRS = frozenset(
    {
        "__builtins__",
        "__dict__",
        "__annotations__",
        "__slotnames__",
        "__dataclass_fields__",
        "__dataclass_params__",
        "_member_names_",
        "_member_map_",
        "_value2member_map_",
        "_unhashable_values_",
        "_unhashable_values_map_",
        "__func__",
        "__globals__",
        "__closure__",
        "__defaults__",
        "__kwdefaults__",
        "__code__",
        "__getattribute__",
        "__getattr__",
        "__subclasses__",
        "__loader__",
        "__spec__",
        "__all__",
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
    }
)
_UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS = frozenset(
    {
        "set_default_dtype",
        "set_default_device",
        "set_default_tensor_type",
        "set_float32_matmul_precision",
        "set_num_threads",
        "set_num_interop_threads",
        "set_grad_enabled",
        "set_autocast_enabled",
        "set_autocast_gpu_dtype",
        "set_autocast_cpu_dtype",
        "set_autocast_cache_enabled",
        "use_deterministic_algorithms",
        "set_deterministic_debug_mode",
        "methodcaller",
        "attrgetter",
        "setitem",
        "delitem",
        "set_rng_state",
        "manual_seed",
        "manual_seed_all",
        "seed",
        "set_printoptions",
        "seterr",
        "set_flush_denormal",
        "set_anomaly_enabled",
        "set_detect_anomaly",
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
        "set_device",
        "set_stream",
        "set_per_process_memory_fraction",
        "set_sync_debug_mode",
        "set_warn_always",
        "set_vital",
        "set_flags",
        "set_recursionlimit",
        "filterwarnings",
        "simplefilter",
        "resetwarnings",
        "_getframe",
        "_current_frames",
        "exc_info",
        "get_referrers",
        "get_referents",
        "get_objects",
    }
)
_CALL_OPNAMES = frozenset({"CALL", "CALL_KW", "CALL_FUNCTION", "CALL_FUNCTION_KW", "CALL_FUNCTION_EX", "CALL_METHOD"})


def _is_safe_type_annotation(val: Any, _seen: set[int] | None = None) -> bool:
    """Strictly validate that a type annotation / generic metadata entry contains NO mutable containers or mutable user state (kills R12 P0-04!)."""
    if val is None or val is Ellipsis or any(type(val) is t for t in (str, int, float, bool, bytes)) or isinstance(val, type):
        return True
    seen = _seen if _seen is not None else set()
    vid = id(val)
    if vid in seen:
        return True
    seen.add(vid)
    if type(val) is tuple or type(val) is frozenset:
        return all(_is_safe_type_annotation(x, seen) for x in val)
    if isinstance(val, (types.GenericAlias, getattr(types, "UnionType", ()))):
        args = getattr(val, "__args__", ())
        return isinstance(args, tuple) and all(_is_safe_type_annotation(x, seen) for x in args)
    if isinstance(val, types.FunctionType) and str(getattr(val, "__module__", "") or "") in ("typing", "typing_extensions"):
        return not any(
            not (
                _is_strictly_immutable(av)
                or (isinstance(av, types.FunctionType) and str(getattr(av, "__module__", "") or "") in ("typing", "typing_extensions"))
            )
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False)
        )
    t_mod = str(getattr(type(val), "__module__", "") or "")
    if t_mod in ("typing", "collections.abc", "typing_extensions"):
        args = getattr(val, "__args__", None)
        if args is not None and not (isinstance(args, tuple) and all(_is_safe_type_annotation(x, seen) for x in args)):
            return False
        meta = getattr(val, "__metadata__", None)
        if meta is not None and not (isinstance(meta, tuple) and all(_is_strictly_immutable(x) or _is_safe_type_annotation(x, seen) for x in meta)):
            return False
        return True
    return _is_strictly_immutable(val)


def _is_safe_annotations_dict(ann: Any) -> bool:
    if ann is None:
        return True
    if type(ann) is not dict:
        return False
    return all(type(k) is str and _is_safe_type_annotation(v) for k, v in _static_dict_items(ann))


def _is_safe_class_metadata_dunder(attr_name: str, attr_val: Any) -> bool:
    """Validate content of whitelisted class metadata dunders instead of blindly skipping by name (kills R12 P0-04!)."""
    if attr_name in ("__module__", "__qualname__"):
        return type(attr_val) is str
    if attr_name == "__doc__":
        return attr_val is None or type(attr_val) is str
    if attr_name == "__firstlineno__":
        return type(attr_val) is int
    if attr_name in ("__slots__", "__static_attributes__", "__match_args__"):
        if type(attr_val) is str:
            return True
        if type(attr_val) is tuple:
            return all(type(x) is str for x in attr_val)
        return False
    if attr_name == "__abstractmethods__":
        return type(attr_val) is frozenset and all(type(x) is str for x in attr_val)
    if attr_name == "__abc_impl":
        return str(getattr(type(attr_val), "__module__", "") or "") in ("_abc", "abc")
    if attr_name in ("__orig_bases__", "__parameters__", "__type_params__"):
        return type(attr_val) is tuple and all(_is_safe_type_annotation(x) for x in attr_val)
    if attr_name == "__annotations__":
        return _is_safe_annotations_dict(attr_val)
    if attr_name == "__slotnames__":
        return type(attr_val) is list and all(type(x) is str for x in attr_val)
    if attr_name == "__dataclass_params__":
        return type(attr_val).__name__ == "_DataclassParams" and type(attr_val).__module__ == "dataclasses"
    if attr_name == "__dataclass_fields__":
        if type(attr_val) is not dict:
            return False
        for fk, fv in _static_dict_items(attr_val):
            if type(fk) is not str or type(fv) is not dataclasses.Field:
                return False
            if fv.default is not dataclasses.MISSING and not _is_strictly_immutable(fv.default):
                return False
            if fv.default_factory is not dataclasses.MISSING:
                return False
            if not _is_safe_type_annotation(fv.type):
                return False
            meta = getattr(fv, "metadata", None)
            if meta is not None:
                if not isinstance(meta, (dict, types.MappingProxyType)):
                    return False
                if not all(type(mk) is str and _is_strictly_immutable(mv) for mk, mv in meta.items()):
                    return False
        return True
    return False


def _is_genuine_std_function(fn: Any) -> bool:
    raw = fn.__func__ if isinstance(fn, (classmethod, staticmethod)) else fn
    if not isinstance(raw, types.FunctionType):
        return False
    mod_name = str(getattr(raw, "__module__", "") or "")
    mod_obj = sys.modules.get(mod_name) if _is_safe_std_module(mod_name) else None
    return bool(
        mod_obj is not None
        and _is_trusted_module_obj(mod_obj)
        and getattr(raw, "__globals__", None) is vars(mod_obj)
    )


def _is_safe_torch_class_attr(attr_name: str, attr_val: Any) -> bool:
    if attr_name == "__constants__":
        return isinstance(attr_val, (list, tuple)) and all(type(x) is str for x in attr_val)
    if attr_name == "__annotations__":
        return _is_safe_annotations_dict(attr_val)
    if attr_name == "T_destination":
        return type(attr_val).__name__ == "TypeVar" and type(attr_val).__module__ == "typing"
    if attr_name in ("dump_patches", "call_super_init", "training"):
        return type(attr_val) is bool
    if attr_name in ("_parameters", "_buffers", "_modules"):
        return attr_val is None or isinstance(attr_val, (types.GetSetDescriptorType, types.MemberDescriptorType))
    return False


def _inspect_fn_unisolated_and_writes(
    fn: Any,
    owner_cls: type | None,
    _seen: dict[tuple[int, bool, bool], tuple[bool, bool]] | None = None,
    *,
    allow_input_param_writes: bool = False,
    allow_freevar_cell_writes: bool = False,
    _cls_seen: set[int] | None = None,
) -> tuple[bool, bool]:
    """Return `(unisolated, does_attr_write)` auditing function attrs, annotations, closures, defaults, globals, shared metadata escapes, AND non-entrypoint param attr writes (kills R16 P0-06!)."""
    is_classmethod = isinstance(fn, classmethod)
    is_staticmethod = isinstance(fn, staticmethod)
    if isinstance(fn, (classmethod, staticmethod)):
        raw_f = fn.__func__
        for wak, wav in _iter_instance_attr_items(fn, skip_nn_internal=False):
            if wak in ("__func__", "__wrapped__") and wav is raw_f:
                continue
            if wak == "__annotations__" and _is_safe_annotations_dict(wav):
                continue
            if not _is_strictly_immutable(wav):
                return True, True
        fn = raw_f
    if not isinstance(fn, types.FunctionType):
        # Fail closed on non-function callables/descriptors (e.g. `forward = SharedForward()` or `staticmethod(SharedForward())`; kills R12 P0-02!)
        return True, True
    seen = _seen if _seen is not None else {}
    fid_key = (id(fn), bool(allow_input_param_writes), bool(allow_freevar_cell_writes))
    if fid_key in seen:
        return seen[fid_key]
    seen[fid_key] = (False, False)

    # Audit ALL custom attributes attached to the Python function object itself (e.g. `Model.forward.history = []`; kills R12 P0-03!)
    for _, fn_av in _iter_instance_attr_items(fn, skip_nn_internal=False):
        if not _is_strictly_immutable(fn_av):
            seen[fid_key] = (True, True)
            return True, True
    if not _is_safe_annotations_dict(getattr(fn, "__annotations__", None)):
        seen[fid_key] = (True, True)
        return True, True

    has_user_class_closure = False
    if fn.__closure__ is not None:
        freevars = fn.__code__.co_freevars
        for vname, cell in zip(freevars, fn.__closure__):
            try:
                val = cell.cell_contents
            except ValueError:
                seen[fid_key] = (True, True)
                return True, True
            if vname == "__class__" and owner_cls is not None and val is owner_cls:
                continue
            if type(val) is type and not _class_has_unisolated_state(val, _cls_seen=_cls_seen):
                has_user_class_closure = True
                continue
            if not _is_strictly_immutable(val):
                seen[fid_key] = (True, True)
                return True, True
        # Reject `nonlocal` writes (`STORE_DEREF`/`DELETE_DEREF`) targeting external freevars across nested code objects (kills R8 P0-02!)
        ext_freevars_root = set(fn.__code__.co_freevars)
        if ext_freevars_root and not allow_freevar_cell_writes:
            deref_stack: list[tuple[types.CodeType, set[str]]] = [(fn.__code__, ext_freevars_root)]
            while deref_stack:
                co_d, cur_ext = deref_stack.pop()
                for instr in dis.get_instructions(co_d):
                    if instr.opname in ("STORE_DEREF", "DELETE_DEREF"):
                        if not isinstance(instr.argval, str) or instr.argval in cur_ext:
                            seen[fid_key] = (True, True)
                            return True, True
                shadowed = set(co_d.co_cellvars) | set(co_d.co_varnames)
                for c_const in co_d.co_consts:
                    if isinstance(c_const, types.CodeType):
                        child_ext = (cur_ext - shadowed) & set(c_const.co_freevars)
                        if child_ext:
                            deref_stack.append((c_const, child_ext))
    if fn.__defaults__:
        for dv in fn.__defaults__:
            if not _is_strictly_immutable(dv):
                seen[fid_key] = (True, True)
                return True, True
    if fn.__kwdefaults__:
        for dv in fn.__kwdefaults__.values():
            if not _is_strictly_immutable(dv):
                seen[fid_key] = (True, True)
                return True, True

    fn_does_write = False
    if not _is_genuine_std_function(fn):
        fn_globs = getattr(fn, "__globals__", None)
        if isinstance(fn_globs, dict):
            code_stack: list[tuple[types.CodeType, bool]] = [(fn.__code__, is_classmethod)]
            while code_stack:
                co, co_is_cm = code_stack.pop()
                for c_const in co.co_consts:
                    if isinstance(c_const, types.CodeType):
                        code_stack.append((c_const, False))
                instrs = list(dis.get_instructions(co))
                has_attr_write = False
                has_non_param_attr_write = False
                has_other_param_attr_write = False
                written_other_params: set[str] = set()
                has_attr_write_builtin = False
                has_trusted_module_ref = False
                has_class_ref = co_is_cm
                callee_writes_attr = False
                has_user_helper_ref = False
                has_dyn_attr_builtin = False
                total_calls = 0
                safe_class_builtin_calls = 0
                # Compute unreassigned parameter names so `self.y = ...` stays distinct from shared/function attr writes; non-`self` param writes only permitted on root entrypoint!
                n_params_co = int(co.co_argcount) + int(co.co_kwonlyargcount)
                param_names_co = set(co.co_varnames[:n_params_co]) if (co is fn.__code__ and not co_is_cm and not is_staticmethod) else set()
                self_param_name = co.co_varnames[0] if (co is fn.__code__ and not co_is_cm and not is_staticmethod and n_params_co >= 1) else None
                reassigned_fast = {
                    ins.argval
                    for ins in instrs
                    if ins.opname in ("STORE_FAST", "DELETE_FAST") and isinstance(ins.argval, str)
                }
                for ins in instrs:
                    if ins.opname == "STORE_FAST_STORE_FAST" and isinstance(ins.argval, tuple):
                        for vn in ins.argval:
                            if isinstance(vn, str):
                                reassigned_fast.add(vn)
                unreassigned_params = param_names_co - reassigned_fast
                for idx_i, instr in enumerate(instrs):
                    opn = instr.opname
                    arg = instr.argval
                    if opn in ("STORE_GLOBAL", "DELETE_GLOBAL", "IMPORT_NAME"):
                        # Reject global writes AND in-function `import` statements (which introduce live module objects via locals; kills R13 P0-05!).
                        seen[fid_key] = (True, True)
                        return True, True
                    if opn in _CALL_OPNAMES:
                        total_calls += 1
                    if opn in ("STORE_ATTR", "DELETE_ATTR"):
                        has_attr_write = True
                        recv_param_name: str | None = None
                        if idx_i > 0 and unreassigned_params:
                            p_ins = instrs[idx_i - 1]
                            if p_ins.opname in ("LOAD_FAST", "LOAD_FAST_CHECK") and p_ins.argval in unreassigned_params:
                                recv_param_name = p_ins.argval
                            elif (
                                p_ins.opname == "LOAD_FAST_LOAD_FAST"
                                and isinstance(p_ins.argval, tuple)
                                and len(p_ins.argval) == 2
                                and p_ins.argval[1] in unreassigned_params
                            ):
                                recv_param_name = p_ins.argval[1]
                            elif (
                                opn == "STORE_ATTR"
                                and idx_i >= 5
                                and p_ins.opname in ("SWAP", "ROT_TWO")
                                and (p_ins.opname == "ROT_TWO" or p_ins.argval == 2)
                                and instrs[idx_i - 2].opname.startswith(("BINARY_OP", "INPLACE_"))
                            ):
                                for j_aug in range(idx_i - 3, max(-1, idx_i - 16), -1):
                                    ji = instrs[j_aug]
                                    if ji.is_jump_target or ji.opname in ("STORE_ATTR", "DELETE_ATTR", "STORE_SUBSCR", "LOAD_GLOBAL", "IMPORT_NAME") or ji.opname in _CALL_OPNAMES:
                                        break
                                    if ji.opname == "LOAD_ATTR" and ji.argval == arg and j_aug >= 2:
                                        c_ins = instrs[j_aug - 1]
                                        r_ins = instrs[j_aug - 2]
                                        copy_ok = (c_ins.opname == "DUP_TOP") or (c_ins.opname == "COPY" and c_ins.argval == 1)
                                        if copy_ok:
                                            if r_ins.opname in ("LOAD_FAST", "LOAD_FAST_CHECK") and r_ins.argval in unreassigned_params:
                                                recv_param_name = r_ins.argval
                                            elif (
                                                r_ins.opname == "LOAD_FAST_LOAD_FAST"
                                                and isinstance(r_ins.argval, tuple)
                                                and len(r_ins.argval) == 2
                                                and r_ins.argval[1] in unreassigned_params
                                            ):
                                                recv_param_name = r_ins.argval[1]
                                        break
                        if recv_param_name is None:
                            has_non_param_attr_write = True
                        elif self_param_name is not None and recv_param_name == self_param_name:
                            pass
                        else:
                            has_other_param_attr_write = True
                            written_other_params.add(recv_param_name)
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in _UNSAFE_SHARED_META_ATTRS:
                        seen[fid_key] = (True, True)
                        return True, True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS:
                        seen[fid_key] = (True, True)
                        return True, True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in ("getattr", "setattr", "delattr", "attrgetter"):
                        has_dyn_attr_builtin = True
                        if arg in ("setattr", "delattr"):
                            has_attr_write = True
                            has_attr_write_builtin = True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in ("__setattr__", "__delattr__"):
                        has_attr_write = True
                        has_attr_write_builtin = True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in ("__class__", "__bases__", "__mro__", "__subclasses__"):
                        has_class_ref = True
                    elif opn == "LOAD_DEREF" and arg == "__class__":
                        prev_is_super = any(
                            instrs[j].opname == "LOAD_GLOBAL" and instrs[j].argval == "super"
                            for j in range(max(0, idx_i - 2), idx_i)
                        )
                        if not prev_is_super:
                            has_class_ref = True
                    elif opn in ("LOAD_GLOBAL", "LOAD_NAME"):
                        gname = arg
                        if not isinstance(gname, str):
                            continue
                        if gname in ("getattr", "setattr", "delattr", "attrgetter"):
                            has_dyn_attr_builtin = True
                        if gname in ("setattr", "delattr"):
                            has_attr_write = True
                            has_attr_write_builtin = True
                        if gname == "type":
                            has_class_ref = True
                            safe_class_builtin_calls += 1
                        elif gname in ("isinstance", "issubclass", "super"):
                            safe_class_builtin_calls += 1
                        if gname in fn_globs:
                            gval = fn_globs[gname]
                            if isinstance(gval, types.ModuleType) and _is_trusted_module_obj(gval):
                                has_trusted_module_ref = True
                                continue
                            if callable(gval) and getattr(gval, "__name__", None) in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS:
                                seen[fid_key] = (True, True)
                                return True, True
                            if _is_strictly_immutable(gval):
                                continue
                            if isinstance(gval, types.FunctionType):
                                gmod = str(getattr(gval, "__module__", "") or "")
                                gmod_obj = sys.modules.get(gmod) if _is_safe_std_module(gmod) else None
                                is_genuine_std_fn = bool(
                                    gmod_obj is not None
                                    and _is_trusted_module_obj(gmod_obj)
                                    and getattr(gval, "__globals__", None) is vars(gmod_obj)
                                )
                                if is_genuine_std_fn:
                                    if gval.__closure__ is not None:
                                        try:
                                            if any(not _is_strictly_immutable(c.cell_contents) for c in gval.__closure__):
                                                seen[fid_key] = (True, True)
                                                return True, True
                                        except ValueError:
                                            seen[fid_key] = (True, True)
                                            return True, True
                                    continue
                                has_user_helper_ref = True
                                g_uniso, g_writes = _inspect_fn_unisolated_and_writes(gval, None, seen, allow_input_param_writes=False)
                                if g_uniso:
                                    seen[fid_key] = (True, True)
                                    return True, True
                                if g_writes:
                                    callee_writes_attr = True
                                continue
                            seen[fid_key] = (True, True)
                            return True, True
                        elif gname in ("globals", "eval", "exec", "__import__", "vars"):
                            seen[fid_key] = (True, True)
                            return True, True
                if has_dyn_attr_builtin and any(
                    isinstance(cc, str) and (cc in _UNSAFE_SHARED_META_ATTRS or cc in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS)
                    for cc in co.co_consts
                ):
                    seen[fid_key] = (True, True)
                    return True, True
                if has_dyn_attr_builtin:
                    # Reject obfuscated/dynamic getattr/attrgetter (e.g. getattr(fn, '__glo' + 'bals__')) while
                    # permitting static non-dunder literal getattr(<simple var>, 'attr'[, simple_default]).
                    n_ins_b = len(instrs)
                    for idx_g, ins_g in enumerate(instrs):
                        if ins_g.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF") and ins_g.argval in (
                            "attrgetter",
                            "methodcaller",
                            "setitem",
                            "delitem",
                        ):
                            seen[fid_key] = (True, True)
                            return True, True
                        if ins_g.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF") and ins_g.argval == "getattr":
                            if idx_g + 3 >= n_ins_b:
                                seen[fid_key] = (True, True)
                                return True, True
                            ins_r = instrs[idx_g + 1]
                            ins_a = instrs[idx_g + 2]
                            if ins_r.opname not in ("LOAD_FAST", "LOAD_DEREF", "LOAD_GLOBAL", "LOAD_NAME"):
                                seen[fid_key] = (True, True)
                                return True, True
                            if ins_a.opname != "LOAD_CONST" or not isinstance(ins_a.argval, str):
                                seen[fid_key] = (True, True)
                                return True, True
                            a_lit = ins_a.argval
                            if (
                                not a_lit
                                or a_lit.startswith("__")
                                or a_lit in _UNSAFE_SHARED_META_ATTRS
                                or a_lit in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS
                            ):
                                seen[fid_key] = (True, True)
                                return True, True
                            jg = idx_g + 3
                            exp_argc = 2
                            if jg < n_ins_b and instrs[jg].opname in (
                                "LOAD_CONST",
                                "LOAD_FAST",
                                "LOAD_DEREF",
                                "BUILD_MAP",
                                "BUILD_LIST",
                                "BUILD_TUPLE",
                            ):
                                if instrs[jg].opname.startswith("BUILD_") and instrs[jg].arg != 0:
                                    seen[fid_key] = (True, True)
                                    return True, True
                                jg += 1
                                exp_argc = 3
                            if jg < n_ins_b and instrs[jg].opname == "PRECALL":
                                jg += 1
                            if jg >= n_ins_b or instrs[jg].opname not in ("CALL", "CALL_FUNCTION") or instrs[jg].arg != exp_argc:
                                seen[fid_key] = (True, True)
                                return True, True
                if has_attr_write or callee_writes_attr:
                    fn_does_write = True
                if has_other_param_attr_write:
                    other_param_ok = (
                        allow_input_param_writes
                        and (owner_cls is not None)
                        and issubclass(owner_cls, nn.Module)
                        and (not is_classmethod)
                        and (not is_staticmethod)
                        and (co is fn.__code__)
                        and fn.__name__ in ("forward", "__call__")
                        and self_param_name is not None
                        and (not has_dyn_attr_builtin)
                        and (not has_user_helper_ref)
                        and (not has_class_ref)
                        and (not has_user_class_closure)
                    )
                    if other_param_ok and (fn.__defaults__ or fn.__kwdefaults__):
                        pos_names = list(co.co_varnames[: int(co.co_argcount)])
                        if fn.__defaults__:
                            n_def = len(fn.__defaults__)
                            for pn_d, dv_d in zip(pos_names[-n_def:], fn.__defaults__):
                                if pn_d in written_other_params and isinstance(dv_d, (types.ModuleType, type)):
                                    other_param_ok = False
                                    break
                        if other_param_ok and fn.__kwdefaults__:
                            for pn_d, dv_d in fn.__kwdefaults__.items():
                                if pn_d in written_other_params and isinstance(dv_d, (types.ModuleType, type)):
                                    other_param_ok = False
                                    break
                    if other_param_ok:
                        for idx_s, ins_s in enumerate(instrs):
                            if ins_s.opname in ("LOAD_ATTR", "LOAD_METHOD") and ins_s.argval in ("forward", "__call__", fn.__name__):
                                other_param_ok = False
                                break
                            if ins_s.opname in ("LOAD_GLOBAL", "LOAD_DEREF") and ins_s.argval in ("forward", "__call__", fn.__name__):
                                other_param_ok = False
                                break
                            if ins_s.opname in ("LOAD_FAST", "LOAD_FAST_CHECK") and ins_s.argval == self_param_name:
                                nxt_op = instrs[idx_s + 1].opname if (idx_s + 1 < len(instrs)) else ""
                                if nxt_op not in ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR"):
                                    other_param_ok = False
                                    break
                            if ins_s.opname == "LOAD_FAST_LOAD_FAST" and isinstance(ins_s.argval, tuple) and self_param_name in ins_s.argval:
                                other_param_ok = False
                                break
                    if not other_param_ok:
                        seen[fid_key] = (True, True)
                        return True, True
                # Reject standalone helpers (`owner_cls is None`) or nested/method bytecode performing non-`self` / callee attribute writes (catches shared function object mutation! Kills R15 P0-07!)
                if (
                    has_non_param_attr_write
                    or has_attr_write_builtin
                    or callee_writes_attr
                    or (owner_cls is None and has_attr_write)
                    or (has_dyn_attr_builtin and any(isinstance(cc, str) and cc in ("__setattr__", "__delattr__") for cc in co.co_consts))
                ):
                    seen[fid_key] = (True, True)
                    return True, True
                # If a code object references a writable trusted module namespace (e.g. `torch`, `numpy`) AND performs a non-parameter attribute write, `setattr`/`delattr`, dynamic `getattr`/`attrgetter`, or calls a writing helper -> refuse strong isolation! (Kills R13 P0-04 & v2.1 R12b P0-01!)
                if has_trusted_module_ref and (
                    has_non_param_attr_write
                    or has_attr_write_builtin
                    or callee_writes_attr
                    or has_dyn_attr_builtin
                ):
                    seen[fid_key] = (True, True)
                    return True, True
                if has_user_class_closure and has_dyn_attr_builtin:
                    seen[fid_key] = (True, True)
                    return True, True
                # If a code object obtains a class reference AND performs attribute writes, calls a writing/user helper, or escapes the class ref into any non-type/isinstance call -> refuse strong isolation! (Kills R10 P0-04!)
                if has_class_ref and (
                    has_attr_write
                    or callee_writes_attr
                    or has_user_helper_ref
                    or (total_calls > safe_class_builtin_calls)
                ):
                    seen[fid_key] = (True, True)
                    return True, True
    seen[fid_key] = (False, fn_does_write)
    return False, fn_does_write


def _fn_has_mutable_closure_or_defaults(
    fn: Any,
    owner_cls: type | None,
    _seen: set[int] | None = None,
    *,
    allow_input_param_writes: bool = False,
    _cls_seen: set[int] | None = None,
) -> bool:
    uniso, _ = _inspect_fn_unisolated_and_writes(
        fn, owner_cls, allow_input_param_writes=allow_input_param_writes, _cls_seen=_cls_seen
    )
    return uniso


def _build_safe_recursive_repr_codes() -> tuple[types.CodeType, ...]:
    codes: list[types.CodeType] = []
    dc_rr = getattr(dataclasses, "_recursive_repr", None)
    if callable(dc_rr):
        try:
            codes.append(dc_rr(lambda self: "").__code__)
        except Exception:
            pass
    try:
        import reprlib as _reprlib
        rl_rr = getattr(_reprlib, "recursive_repr", None)
        if callable(rl_rr):
            codes.append(rl_rr()(lambda self: "").__code__)
    except Exception:
        pass
    return tuple(codes)


_SAFE_RECURSIVE_REPR_CODES: tuple[types.CodeType, ...] = _build_safe_recursive_repr_codes()


def _is_safe_dataclass_recursive_repr(fn: Any, cls: type, cls_seen: set[int]) -> bool:
    if not (dataclasses.is_dataclass(cls) and isinstance(fn, types.FunctionType)):
        return False
    if fn.__code__ not in _SAFE_RECURSIVE_REPR_CODES:
        return False
    if fn.__defaults__ is not None or fn.__kwdefaults__ is not None:
        return False
    if not (set(fn.__dict__.keys()) <= {"__wrapped__"}):
        return False
    g = fn.__globals__
    dc_mod = sys.modules.get("dataclasses")
    rl_mod = sys.modules.get("reprlib")
    valid_globals = (
        (dc_mod is not None and _is_trusted_module_obj(dc_mod) and g is vars(dc_mod))
        or (rl_mod is not None and _is_trusted_module_obj(rl_mod) and g is vars(rl_mod))
    )
    if not valid_globals:
        return False
    wrapped = getattr(fn, "__wrapped__", None)
    if not isinstance(wrapped, types.FunctionType):
        return False
    for cell in fn.__closure__ or ():
        try:
            cv = cell.cell_contents
        except ValueError:
            return False
        if cv is wrapped:
            continue
        if type(cv) is set and len(cv) == 0:
            continue
        if type(cv) is str:
            continue
        return False
    return not _fn_has_mutable_closure_or_defaults(wrapped, cls, _cls_seen=cls_seen)


def _class_has_unisolated_state(
    mod_cls: type,
    *,
    is_root_module: bool = False,
    _cls_seen: set[int] | None = None,
) -> bool:
    """Check class MRO (for both `nn.Module` AND custom helper classes, including ALL callable dunder methods & class metadata content!) for mutable class-level state, shared callable objects, properties, or method attrs/closures/globals/class writes."""
    cls_seen = _cls_seen if _cls_seen is not None else set()
    mid = id(mod_cls)
    if mid in cls_seen:
        return False
    cls_seen.add(mid)
    if _has_custom_metaclass_getattribute(mod_cls):
        return True
    for cls in _safe_type_mro(mod_cls):
        if cls is object or cls is functools.partial or cls in _EXACT_SAFE_COPY_TYPES:
            continue
        if _has_custom_metaclass_getattribute(cls):
            return True
        cls_mod = str(getattr(cls, "__module__", "") or "")
        cls_mod_obj = sys.modules.get(cls_mod) if _is_safe_std_module(cls_mod) else None
        is_genuine_std_cls = False
        if cls_mod_obj is not None and _is_trusted_module_obj(cls_mod_obj):
            qn = str(getattr(cls, "__qualname__", "") or "")
            if qn and "<locals>" not in qn:
                cur_obj: Any = cls_mod_obj
                for part in qn.split("."):
                    cur_obj = getattr(cur_obj, part, None)
                    if cur_obj is None:
                        break
                is_genuine_std_cls = cur_obj is cls
        is_torch_builtin = bool(is_genuine_std_cls and cls_mod.startswith("torch.nn."))
        is_safe_std = is_genuine_std_cls
        is_clean_nt = _is_clean_namedtuple_class(cls)
        for attr_name, attr_val in cls.__dict__.items():
            if attr_name in ("forward", "__call__"):
                if isinstance(attr_val, (types.FunctionType, classmethod, staticmethod)):
                    raw_fn = attr_val.__func__ if isinstance(attr_val, (classmethod, staticmethod)) else attr_val
                    if not isinstance(raw_fn, types.FunctionType):
                        return True
                    allow_inp_w = bool(is_root_module and getattr(mod_cls, attr_name, None) is attr_val)
                    if not (is_safe_std and _is_genuine_std_function(raw_fn)) and _fn_has_mutable_closure_or_defaults(
                        attr_val, cls, allow_input_param_writes=allow_inp_w, _cls_seen=cls_seen
                    ):
                        return True
                    continue
                if is_safe_std and isinstance(
                    attr_val,
                    (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodDescriptorType, types.ClassMethodDescriptorType, types.WrapperDescriptorType),
                ):
                    continue
                # Reject arbitrary class-level callable objects such as `forward = SharedForward()`! (Kills R12 P0-02!)
                return True
            # Validate content of whitelisted non-callable Python class metadata dunders; NEVER blindly skip by name! (Kills R10 P0-03, R11 P2-01 & R12 P0-04!)
            if attr_name in ("__dict__", "__weakref__"):
                if isinstance(attr_val, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                    continue
                return True
            elif attr_name in _SAFE_NON_CALLABLE_CLASS_DUNDERS:
                if is_safe_std or _is_safe_class_metadata_dunder(attr_name, attr_val):
                    continue
                return True
            if attr_name == "__hash__" and attr_val is None:
                continue
            if is_torch_builtin and attr_name in _SAFE_TORCH_CLASS_ATTRS:
                if _is_safe_torch_class_attr(attr_name, attr_val):
                    continue
                return True
            if is_clean_nt:
                # Whitelist genuine standard namedtuple `_field_defaults` (with strictly immutable defaults) and `_tuplegetter`/`itemgetter` field descriptors! (Kills R11 P1-07!)
                if attr_name == "_field_defaults" and type(attr_val) is dict and all(
                    type(fk) is str and fk in cls._fields and _is_strictly_immutable(fv)
                    for fk, fv in _static_dict_items(attr_val)
                ):
                    continue
                if attr_name in cls._fields:
                    t_av = type(attr_val)
                    if t_av.__name__ == "_tuplegetter" and t_av.__module__ in ("collections", "_collections"):
                        continue
                    if (
                        t_av is property
                        and attr_val.fset is None
                        and attr_val.fdel is None
                        and type(attr_val.fget).__name__ == "itemgetter"
                        and type(attr_val.fget).__module__ in ("operator", "_operator")
                    ):
                        continue
            if isinstance(attr_val, (types.FunctionType, classmethod, staticmethod)):
                raw_fn = attr_val.__func__ if isinstance(attr_val, (classmethod, staticmethod)) else attr_val
                if not isinstance(raw_fn, types.FunctionType):
                    return True
                if attr_name == "__repr__" and _is_safe_dataclass_recursive_repr(attr_val, cls, cls_seen):
                    continue
                if not (is_safe_std and _is_genuine_std_function(raw_fn)) and _fn_has_mutable_closure_or_defaults(
                    attr_val, cls, _cls_seen=cls_seen
                ):
                    return True
                continue
            # Audit `property` getter/setter/deleter explicitly; property subclasses & custom descriptors fail closed below! (Kills R8 P0-05)
            if type(attr_val) is property:
                for pfn in (attr_val.fget, attr_val.fset, attr_val.fdel):
                    if pfn is None:
                        continue
                    if isinstance(pfn, types.FunctionType):
                        if not (is_safe_std and _is_genuine_std_function(pfn)) and _fn_has_mutable_closure_or_defaults(
                            pfn, cls, _cls_seen=cls_seen
                        ):
                            return True
                    elif isinstance(pfn, (types.BuiltinFunctionType, types.BuiltinMethodType)):
                        if not _is_safe_unbound_builtin(pfn):
                            return True
                    elif is_safe_std and isinstance(pfn, (types.WrapperDescriptorType, types.MethodDescriptorType)):
                        continue
                    else:
                        return True
                continue
            if isinstance(attr_val, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                continue
            if is_safe_std and isinstance(attr_val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodDescriptorType, types.ClassMethodDescriptorType)):
                continue
            if not _is_strictly_immutable(attr_val):
                return True
    return False


def _has_any_unisolated_reachable_class_state(
    obj: Any,
    _seen: set[int] | None = None,
    *,
    is_root_module: bool = False,
) -> bool:
    """Pre-deepcopy scan auditing class-level mutable state on ALL reachable custom Python helper instances, NumPy dtype metadata, AND modules."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if _is_exact_immutable_scalar(obj) or torch.is_tensor(obj):
        return False
    if isinstance(obj, types.ModuleType):
        return not _is_trusted_module_obj(obj)
    if isinstance(obj, type):
        if _is_trusted_immutable_type(obj):
            return False
        return _class_has_unisolated_state(obj)
    np_mod_r = sys.modules.get("numpy")
    if np_mod_r is not None and isinstance(obj, (np_mod_r.ndarray, np_mod_r.generic)):
        if _np_dtype_has_unsafe_metadata(obj.dtype):
            return True
        if isinstance(obj, np_mod_r.ndarray) and obj.dtype.hasobject:
            return any(_has_any_unisolated_reachable_class_state(el, seen) for el in _iter_numpy_object_elements(obj))
        return False
    cls = type(obj)
    if isinstance(obj, nn.Module):
        if _class_has_unisolated_state(cls, is_root_module=is_root_module):
            return True
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            if subm is not obj and _has_any_unisolated_reachable_class_state(subm, seen, is_root_module=False):
                return True
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                if _has_any_unisolated_reachable_class_state(av, seen, is_root_module=False):
                    return True
        return False
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if cls not in _EXACT_SAFE_COPY_TYPES and not _is_trusted_immutable_type(cls):
            if _class_has_unisolated_state(cls):
                return True
        if any(_has_any_unisolated_reachable_class_state(v, seen) for v in _static_seq_iter(obj)):
            return True
        if cls not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_any_unisolated_reachable_class_state(av, seen):
                    return True
        return False
    if isinstance(obj, dict):
        if cls not in _EXACT_SAFE_COPY_TYPES and not _is_trusted_immutable_type(cls):
            if _class_has_unisolated_state(cls):
                return True
        if isinstance(obj, collections.defaultdict):
            df_v = getattr(obj, "default_factory", None)
            if df_v is not None and _has_any_unisolated_reachable_class_state(df_v, seen):
                return True
        if any(_has_any_unisolated_reachable_class_state(k, seen) or _has_any_unisolated_reachable_class_state(v, seen) for k, v in _static_dict_items(obj)):
            return True
        if cls not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_any_unisolated_reachable_class_state(av, seen):
                    return True
        return False
    if isinstance(obj, types.FunctionType):
        return _fn_has_mutable_closure_or_defaults(obj, None)
    if isinstance(obj, types.MethodType):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and issubclass(type(b_self), type):
            if not _is_trusted_immutable_type(b_self) and b_self not in _EXACT_SAFE_COPY_TYPES:
                if _class_has_unisolated_state(b_self):
                    return True
            return _fn_has_mutable_closure_or_defaults(classmethod(obj.__func__), b_self)
        if isinstance(b_self, types.ModuleType):
            return True
        if b_self is not None:
            if _has_any_unisolated_reachable_class_state(b_self, seen):
                return True
        owner_t = type(b_self) if b_self is not None else None
        return _fn_has_mutable_closure_or_defaults(obj.__func__, owner_t)
    if isinstance(obj, functools.partial):
        return True
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return False
    if not _is_trusted_immutable_type(cls) and cls not in _EXACT_SAFE_COPY_TYPES:
        if _class_has_unisolated_state(cls):
            return True
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        if _has_any_unisolated_reachable_class_state(av, seen):
            return True
    return False


def _verify_module_clone_disjoint(orig: nn.Module, clone: nn.Module) -> bool:
    """Phase A pre-mutation gate: strictly verify deepcopy produced disjoint submodules (registered + unregistered), reachable tensors, storages, and NumPy ndarrays/roots."""
    if clone is orig:
        return False
    orig_subs = _collect_all_reachable_modules(orig)
    clone_subs = _collect_all_reachable_modules(clone)
    if len(orig_subs) != len(clone_subs):
        return False
    orig_sub_ids = {id(s) for s in orig_subs}
    clone_sub_ids = {id(s) for s in clone_subs}
    if not orig_sub_ids.isdisjoint(clone_sub_ids):
        return False
    orig_t_ids, orig_st_keys = _collect_live_tensor_identities(orig)
    clone_t_ids, clone_st_keys = _collect_live_tensor_identities(clone)
    if not orig_t_ids.isdisjoint(clone_t_ids):
        return False
    if not orig_st_keys.isdisjoint(clone_st_keys):
        return False
    orig_nds = _collect_all_reachable_ndarrays(orig)
    clone_nds = _collect_all_reachable_ndarrays(clone)
    if len(orig_nds) != len(clone_nds):
        return False
    if orig_nds:
        def _np_ids_and_roots(nds: list[Any]) -> set[int]:
            r_ids: set[int] = set()
            for nd_i in nds:
                r_ids.add(id(nd_i))
                cur = getattr(nd_i, "base", None)
                seen_c: set[int] = {id(nd_i)}
                while cur is not None and id(cur) not in seen_c:
                    seen_c.add(id(cur))
                    r_ids.add(id(cur))
                    cur = getattr(cur, "base", None)
            return r_ids
        if not _np_ids_and_roots(orig_nds).isdisjoint(_np_ids_and_roots(clone_nds)):
            return False
        if _has_overlapping_distinct_storages([], [], ndarrays_a=orig_nds, ndarrays_b=clone_nds):
            return False
    return True


def _verify_module_clone_isolation(orig: nn.Module, clone: nn.Module) -> bool:
    """Mechanically verify deepcopy/post-transition module clone is strongly isolated across ALL reachable modules."""
    if _has_global_nn_module_hooks():
        return False
    if not _verify_module_clone_disjoint(orig, clone):
        return False
    orig_subs = _collect_all_reachable_modules(orig)
    clone_subs = _collect_all_reachable_modules(clone)
    for s in orig_subs:
        if _class_has_custom_copy_hooks(type(s), is_nn_module=True):
            return False
        if _class_has_unisolated_state(type(s), is_root_module=(s is orig)):
            return False
    for s in clone_subs:
        if _class_has_custom_copy_hooks(type(s), is_nn_module=True):
            return False
        if _class_has_unisolated_state(type(s), is_root_module=(s is clone)):
            return False
        for h_attr in _HOOK_DICT_ATTRS:
            h_map = _static_module_registry(s, h_attr)
            if isinstance(h_map, dict) and len(h_map) > 0:
                return False
    orig_mut_ids: set[int] = set()
    orig_st_keys: set[tuple[Any, ...]] = set()
    for s in orig_subs:
        for _, v in _iter_instance_attr_items(s, skip_nn_internal=True):
            _collect_orig_mutable_ids(v, orig_mut_ids, orig_st_keys)
    for s in clone_subs:
        for _, v in _iter_instance_attr_items(s, skip_nn_internal=True):
            if _attr_has_unisolated_state(v, orig_mut_ids, orig_st_keys):
                return False
    return True


def _prepare_isolated_target(
    obj: Any,
    dev: torch.device,
    target_dt: torch.dtype,
    eval_mode: bool,
    *,
    allow_unisolated_module: bool = False,
) -> tuple[Any, str]:
    """Return `(prepared_target, isolation_status)`. Refuses BEFORE mutating original `nn.Module` AND re-verifies full isolation AFTER custom `train()` and `_cast_module_preserve_complex` (kills R11 P0-02 & P1-08!)."""
    if any(b is nn.Module for b in _safe_type_mro(type(obj))):
        # Refuse custom metaclass __getattribute__ statically BEFORE any attribute/MRO/copy-protocol traversal!
        if _has_custom_metaclass_getattribute(type(obj)):
            return None, "UNISOLATED_REFUSED_MUTATION"
        # Pre-deepcopy checks: custom copy protocols, global hooks, overlapping external storages, and mutable class/closure state across ALL reachable modules!
        if _has_custom_copy_protocol(obj):
            return None, "UNISOLATED_REFUSED_MUTATION"
        if _has_overlapping_distinct_storages(
            _collect_all_reachable_tensors(obj),
            ndarrays_a=_collect_all_reachable_ndarrays(obj),
        ):
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        orig_all_mods = _collect_all_reachable_modules(obj)
        if not allow_unisolated_module:
            if _has_global_nn_module_hooks():
                return None, "UNISOLATED_REFUSED_MUTATION"
            if any(_class_has_unisolated_state(type(s), is_root_module=(s is obj)) for s in orig_all_mods) or _has_any_unisolated_reachable_class_state(obj, is_root_module=True):
                return None, "UNISOLATED_REFUSED_MUTATION"
            # Refuse strong isolation when a user module stores a live Python module object (e.g. `self.t = torch`) in instance state (writable namespace bypass; kills R13 P0-04!).
            for s in orig_all_mods:
                if not str(getattr(type(s), "__module__", "") or "").startswith("torch.nn."):
                    for _, av_s in _iter_instance_attr_items(s, skip_nn_internal=True):
                        if isinstance(av_s, types.ModuleType):
                            return None, "UNISOLATED_REFUSED_MUTATION"
            for s in orig_all_mods:
                for h_attr in _HOOK_DICT_ATTRS:
                    h_map = _static_module_registry(s, h_attr)
                    if isinstance(h_map, dict) and len(h_map) > 0:
                        return None, "UNISOLATED_REFUSED_MUTATION"
        if any(_tensor_or_base_has_grad(t_r) for t_r in _collect_all_reachable_tensors(obj)):
            return None, "UNISOLATED_REFUSED_MUTATION"
        orig_topology = _collect_module_alias_topology(obj)
        orig_slot_state = _collect_module_slot_state(obj)
        dc_memo_mod: dict[int, Any] = {}
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo_m: dict[int, Any] = {}
            ro_roots_m: list[Any] = []
            try:
                for _nd in _collect_all_reachable_ndarrays(obj):
                    _nid = id(_nd)
                    if _np_dtype_has_unsafe_metadata(_nd.dtype):
                        return None, "UNISOLATED_REFUSED_MUTATION"
                    if type(_nd) is np_mod_pre.ndarray and (not _nd.dtype.hasobject) and _nid not in dc_memo_mod:
                        dc_memo_mod[_nid] = _clone_ndarray_preserve_layout(
                            _nd, _base_memo=nd_base_memo_m, _ro_roots_out=ro_roots_m
                        )
                for _rr in ro_roots_m:
                    if _rr.flags.writeable:
                        _rr.setflags(write=False)
            except ValueError:
                return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        try:
            m = copy.deepcopy(obj, memo=dc_memo_mod)
        except Exception:
            return None, "UNISOLATED_REFUSED_MUTATION"
        if not _verify_module_clone_disjoint(obj, m):
            return None, "UNISOLATED_REFUSED_MUTATION"
        # Verify deepcopy preserved full tensor alias topology AND primitive/non-internal `__slots__` (kills R6 P0-02 & R8 P1-04!)
        if _collect_module_alias_topology(m) != orig_topology or _collect_module_slot_state(m) != orig_slot_state:
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        strong_iso_pre = _verify_module_clone_isolation(obj, m)
        if not strong_iso_pre and not allow_unisolated_module:
            return None, "UNISOLATED_REFUSED_MUTATION"
        # Deduplicated DAG mode switching: set `.training` directly on standard `nn.Module.train` containers and call overridden `.train()` AT MOST ONCE per shared module across ALL overriding parents! (Kills R8 P1-06, R9 P1-09, R10 P1-07 & R11 P1-08!)
        target_train_mode = not eval_mode
        all_m_clone = _collect_all_reachable_modules(m)
        overriding_mods = [sub_m for sub_m in all_m_clone if type(sub_m).train is not nn.Module.train]
        # Order maximal overriding ancestors first so `Root(s=Shared, a=A(Shared))` runs `A.train()` once without false collision,
        # while multi-parent sharing `Root(a=A(Shared), b=B(Shared))` is caught BEFORE invoking `B.train()`, AND overriding ancestors observe intact descendant `.training` flags! (Kills R22 P0-03!)
        strict_overriding_descs: set[int] = set()
        for ov_m in overriding_mods:
            ov_id = id(ov_m)
            for _, d_m in _static_named_modules(ov_m, remove_duplicate=True):
                if id(d_m) != ov_id:
                    strict_overriding_descs.add(id(d_m))
        ordered_overriding = [ov_m for ov_m in overriding_mods if id(ov_m) not in strict_overriding_descs] + [
            ov_m for ov_m in overriding_mods if id(ov_m) in strict_overriding_descs
        ]
        covered_train_ids: set[int] = set()
        for sub_m in ordered_overriding:
            if id(sub_m) in covered_train_ids:
                continue
            # Exact O(V + E) multi-walk check: refuse diamond DAG / cycle reaching ANY overriding descendant OR overlap with already-covered overriding submodule! (Kills R13 P1-09!)
            sub_nodes: dict[int, nn.Module] = {id(d_m): d_m for _, d_m in _static_named_modules(sub_m, remove_duplicate=True)}
            indeg_sub: dict[int, int] = {nid: 0 for nid in sub_nodes}
            adj_sub: dict[int, list[int]] = {}
            for nid, d_m in sub_nodes.items():
                if type(d_m).train is not nn.Module.train and nid in covered_train_ids:
                    return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
                ch_ids: list[int] = []
                for _, c_m in _static_dict_items(_static_module_registry(d_m, "_modules")):
                    if isinstance(c_m, nn.Module):
                        cid = id(c_m)
                        if cid in sub_nodes:
                            ch_ids.append(cid)
                            indeg_sub[cid] += 1
                adj_sub[nid] = ch_ids
            root_sid = id(sub_m)
            multi_stack = [nid for nid, deg in indeg_sub.items() if deg >= 2 or (nid == root_sid and deg >= 1)]
            multi_seen: set[int] = set(multi_stack)
            while multi_stack:
                cur_id = multi_stack.pop()
                if type(sub_nodes[cur_id]).train is not nn.Module.train:
                    return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
                for nxt_id in adj_sub.get(cur_id, ()):
                    if nxt_id not in multi_seen:
                        multi_seen.add(nxt_id)
                        multi_stack.append(nxt_id)
            sub_m.train(target_train_mode)
            for nid in sub_nodes:
                covered_train_ids.add(nid)
        for sub_m in all_m_clone:
            if type(sub_m).train is nn.Module.train and id(sub_m) not in covered_train_ids:
                sub_m.training = target_train_mode
        if any(bool(getattr(sub_m, "training", None)) is not target_train_mode for sub_m in all_m_clone):
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        if _collect_module_alias_topology(m) != orig_topology:
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        m, cast_ok = _cast_module_preserve_complex(m, dev, target_dt)
        if (not cast_ok) or (_collect_module_alias_topology(m) != orig_topology):
            return None, "UNISOLATED_CAST_ALIAS_BROKEN"
        if _has_overlapping_distinct_storages(
            _collect_all_reachable_tensors(m),
            ndarrays_a=_collect_all_reachable_ndarrays(m),
        ):
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        # Re-verify FULL isolation AFTER custom `train()` AND cast so dynamically registered hooks, shared state, or callables NEVER inherit stale `ISOLATED_CLONE`! (Kills R11 P0-02!)
        strong_iso_post = (
            _verify_module_clone_isolation(obj, m)
            and (not _has_custom_copy_protocol(m))
            and (not _has_any_unisolated_reachable_class_state(m, is_root_module=True))
        )
        strong_iso = bool(strong_iso_pre and strong_iso_post)
        if not strong_iso and not allow_unisolated_module:
            return None, "UNISOLATED_REFUSED_MUTATION"
        return m, ("ISOLATED_CLONE" if strong_iso else "UNISOLATED_CALLABLE")
    return obj, "UNISOLATED_CALLABLE"


_VALID_BACKEND_RE = re.compile(r"^(?:cpu(?::0)?|mps(?::0)?|cuda(?::\d+)?)$")
_CUDA_IDLE_OK_RE = re.compile(r"^CUDA:(\d+) idle OK \(util=(\d+)%, used=(\d+) MiB\)$")
_CUDA_IDLE_SKIPPED_RE = re.compile(r"^nvidia-smi check skipped \((.+)\)$")
_REFERENCE_PRECISION_POLICY = "autocast_disabled_tf32_mkldnn_disabled_fp32_highest"
_FP32_REFERENCE_SCOPE = "initial_call_strict_ieee_fp32_output_and_input_side_effect_parity"
_TIMING_PRECISION_SCOPE = "output_leaf_dtype_verified_internal_compute_not_instrumented"
_BOUND_MODULE_IDENTITY_KINDS = frozenset({"nn_module_ordered_tree_with_storage_aliases_and_primitive_attrs"})


def benchmark_pair(
    baseline: nn.Module | Callable[..., Any],
    candidate: nn.Module | Callable[..., Any],
    example_input: Any,
    *,
    dtype: Any = "bf16",
    backend: str | None = None,
    warmup: int = 8,
    iters: int = 30,
    flush_l2: bool = True,
    flush_l2_mb: float | None = None,
    allow_shared_gpu: bool = False,
    allow_unisolated_module: bool = False,
    check_parity: bool = True,
    rtol: float | None = None,
    atol: float | None = None,
    seed: int = 0,
    eval_mode: bool = True,
    max_regression_pct: float | None = None,
    label_baseline: str = "baseline",
    label_candidate: str = "candidate",
) -> dict[str, Any]:
    """Run an interleaved, L2-perturbed paired benchmark with strict parity, isolation, and workload fingerprinting."""
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be an integer >= 0, got {warmup!r}")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError(f"iters must be an integer >= 1, got {iters!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > (2**63 - 1):
        raise ValueError(f"seed must be an integer in [0, 2^63-1], got {seed!r}")
    if not isinstance(label_baseline, str) or not label_baseline.strip():
        raise ValueError(f"label_baseline must be a non-empty string, got {label_baseline!r}")
    if not isinstance(label_candidate, str) or not label_candidate.strip():
        raise ValueError(f"label_candidate must be a non-empty string, got {label_candidate!r}")
    flush_l2_b = _require_bool(flush_l2, "flush_l2")
    allow_shared_b = _require_bool(allow_shared_gpu, "allow_shared_gpu")
    allow_uniso_mod_b = _require_bool(allow_unisolated_module, "allow_unisolated_module")
    check_parity_b = _require_bool(check_parity, "check_parity")
    eval_mode_b = _require_bool(eval_mode, "eval_mode")

    eff_rtol_in = _require_nonneg_finite(rtol, "rtol") if rtol is not None else None
    eff_atol_in = _require_nonneg_finite(atol, "atol") if atol is not None else None
    max_reg_f: float | None = _require_finite(max_regression_pct, "max_regression_pct") if max_regression_pct is not None else None
    if flush_l2_mb is not None:
        fl_mb_f = _require_nonneg_finite(flush_l2_mb, "flush_l2_mb")
        if fl_mb_f <= 0.0:
            raise ValueError(f"flush_l2_mb must be finite and > 0, got {flush_l2_mb!r}")
        # Cap BEFORE byte multiplication so huge finite floats like 1e308 never overflow!
        flush_l2_mb_capped: float | None = min(fl_mb_f, 256.0)
    else:
        flush_l2_mb_capped = None

    if _has_meta_tensors(baseline) or _has_meta_tensors(candidate):
        raise ValueError("benchmark_pair requires materialized weights (not meta tensors).")
    # Validate input graph (cycles, container subclasses, overlapping external buffers) BEFORE workload fingerprinting! (Kills R8 P0-06, P1-09, P2-02)
    _validate_supported_input_graph(example_input)

    if backend is not None:
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError(f"backend must be 'cuda', 'cuda:<idx>', 'cpu', 'mps', or None, got {backend!r}")
        b_norm = backend.strip().lower()
        if not _VALID_BACKEND_RE.match(b_norm):
            raise ValueError(
                f"unsupported or invalid benchmark backend {backend!r} (allowed: cpu, cpu:0, mps, mps:0, cuda, cuda:<idx>)"
            )
        dev_obj = torch.device(b_norm)
    else:
        dev_str = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        dev_obj = torch.device(dev_str)

    if dev_obj.type == "cuda":
        if not torch.cuda.is_available():
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": "CUDA backend requested, but torch.cuda.is_available() is False.",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
        dev_idx = int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        if dev_idx < 0 or dev_idx >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {dev_idx} out of range (device_count={torch.cuda.device_count()})")
        dev_obj = torch.device(f"cuda:{dev_idx}")
    elif dev_obj.type == "mps":
        dev_idx = 0
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": "MPS backend requested, but torch.backends.mps.is_available() is False.",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
    else:
        dev_idx = 0
        dev_obj = torch.device("cpu")

    idle_msg = "skipped (non-CUDA backend)"
    idle_gate_status = "skipped_non_cuda"
    idle_gate_device_index: int | None = None
    if dev_obj.type == "cuda":
        idle_gate_device_index = dev_idx
        if not allow_shared_b:
            ok_idle, idle_msg = _check_cuda_idle_gate(dev_idx)
            if not ok_idle:
                return _sanitize_json(
                    {
                        "ok": False,
                        "reason": idle_msg,
                        "evidence_tier": "UNAVAILABLE",
                        "gate_passed": False,
                    }
                )
            if _CUDA_IDLE_OK_RE.fullmatch(idle_msg):
                idle_gate_status = "idle_ok"
            elif _CUDA_IDLE_SKIPPED_RE.fullmatch(idle_msg):
                idle_gate_status = "nvidia_smi_skipped"
            else:
                idle_gate_status = "unknown"
        else:
            idle_msg = "bypassed (--allow-shared-gpu)"
            idle_gate_status = "bypassed_allow_shared_gpu"

    tdt, dk = _parse_bench_dtype_strict(dtype)
    def_rtol, def_atol = _default_tolerances(tdt)
    eff_rtol = eff_rtol_in if eff_rtol_in is not None else def_rtol
    eff_atol = eff_atol_in if eff_atol_in is not None else def_atol

    workload_identity = build_workload_identity(
        baseline,
        example_input,
        dtype=dtype,
        eval_mode=eval_mode_b,
        phase_scope="fwd",
        candidate=candidate,
        label_baseline=label_baseline,
        label_candidate=label_candidate,
    )

    def _sync() -> None:
        if dev_obj.type == "cuda":
            torch.cuda.synchronize(dev_idx)
        elif dev_obj.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def _sync_other_cuda_devices_drain_us() -> float:
        """Heuristic per-device drain check on any non-target CUDA device (including when running CPU/MPS benchmarks!)."""
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return 0.0
        n_dev = torch.cuda.device_count()
        max_drain = 0.0
        for other_i in range(n_dev):
            if dev_obj.type == "cuda" and other_i == dev_idx:
                continue
            t0_o = time.perf_counter_ns()
            torch.cuda.synchronize(other_i)
            d_us = (time.perf_counter_ns() - t0_o) / 1e3
            if d_us > max_drain:
                max_drain = d_us
        return max_drain

    rng_tracker: dict[str, Any] = {
        "cuda_lazy_init_crossed": False,
        "cuda_rng_restore_failed": False,
        "mps_rng_capture_failed": False,
        "mps_rng_restore_failed": False,
        "rng_restore_failed": False,
    }

    # Keep entire benchmark lifecycle under unified device context + default dtype/device guard + inference_mode(False) + full multi-device RNG isolation!
    with torch.inference_mode(False), _saved_torch_global_defaults(), _device_context(dev_obj, dev_idx), _isolated_rng_context(dev_obj, dev_idx, seed=None, tracker=rng_tracker):
        # Preserve original tensor layouts/views/aliases (including meta tensors! kills R8 P1-08) when example_input contains tensors
        if isinstance(example_input, tuple) and _contains_tensor(example_input):
            raw_in_pair: tuple[Any, Any] = (example_input, {})
        elif isinstance(example_input, dict) and _contains_tensor(example_input):
            raw_in_pair = ((), example_input)
        elif torch.is_tensor(example_input):
            raw_in_pair = ((example_input,), {})
        else:
            pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
            raw_in_pair = (pos_meta, kw_meta)

        # Refuse cross-boundary module <-> example_input tensor, storage, NumPy buffer, overlapping physical memory range, OR shared mutable non-tensor object aliasing BEFORE cloning (kills R6 P1-07, R8 P1-09, R10 P0-06 & R13 P0-02!)
        in_tensors_raw = _collect_all_reachable_tensors(raw_in_pair)
        in_ndarrays_raw = _collect_all_reachable_ndarrays((raw_in_pair, example_input))
        in_t_ids, in_st_ptrs = _collect_live_tensor_identities(raw_in_pair)
        in_mut_ids: set[int] = set()
        _collect_orig_mutable_ids(example_input, in_mut_ids)
        if in_t_ids or in_st_ptrs or in_tensors_raw or in_ndarrays_raw or in_mut_ids:
            for side_lbl, mod_obj in (("baseline", baseline), ("candidate", candidate)):
                m_t_ids, m_st_ptrs = _collect_live_tensor_identities(mod_obj)
                m_tensors_raw = _collect_all_reachable_tensors(mod_obj)
                m_ndarrays_raw = _collect_all_reachable_ndarrays(mod_obj)
                m_mut_ids: set[int] = set()
                _collect_orig_mutable_ids(mod_obj, m_mut_ids)
                if (
                    (not in_t_ids.isdisjoint(m_t_ids))
                    or (not in_st_ptrs.isdisjoint(m_st_ptrs))
                    or (not in_mut_ids.isdisjoint(m_mut_ids))
                    or _has_overlapping_distinct_storages(
                        in_tensors_raw,
                        m_tensors_raw,
                        ndarrays_a=in_ndarrays_raw,
                        ndarrays_b=m_ndarrays_raw,
                    )
                ):
                    return _sanitize_json(
                        {
                            "ok": False,
                            "reason": (
                                f"Refused execution: {side_lbl} shares tensor, storage alias, mutable object, or overlapping memory range with example_input "
                                "(cross-boundary module/input aliasing cannot be preserved under isolated cloning)."
                            ),
                            "target_isolation": "UNISOLATED_CALLABLE",
                            "evidence_tier": "UNAVAILABLE",
                            "gate_passed": False,
                        }
                    )

        gen_in = torch.Generator(device="cpu").manual_seed(seed)
        pos_template, kw_template = _materialize_seeded_graph(raw_in_pair, dev_obj, tdt, gen_in)
        snap_template = _snapshot_input_state((pos_template, kw_template))
        template_strong_call_bytes = _estimate_strong_history_entry_bytes((pos_template, kw_template))
        projected_hist_calls = 2 * (warmup + (1 if check_parity_b else 0) + iters)
        use_compact_history = bool(template_strong_call_bytes * max(1, projected_hist_calls) > _HISTORY_STRONG_BUDGET_BYTES)
        history_budget_state: dict[str, Any] = {
            "strong_bytes": 0,
            "compact_meta_bytes": 0,
            "inc_initialized": True,
            "inc_st_bytes": {},
            "inc_st_sum": 0,
            "inc_seen_non_t": set(),
            "inc_non_t_sum": 0,
            "inc_pinned_t_seen": set(),
            "retained_refs": [],
            "retained_snaps": [],
            "pinned_storages": {},
            "compact_locked": bool(use_compact_history),
        }
        history_used_strong = False
        history_used_compact = False

        # 1. Input Mutation Probe (ALWAYS runs even if check_parity=False!) & Optional Parity Gate
        parity_report: dict[str, Any] = {
            "checked": check_parity_b,
            "status": "SKIPPED",
            "rtol": eff_rtol,
            "atol": eff_atol,
            "passed": None,
            "same_dtype": None,
            "fp32_reference": None,
            "baseline_low_vs_fp32": None,
            "baseline_fp32_drift": False,
            "post_warmup_parity": None,
            "timing_output_parity": None,
            "input_side_effect_parity": None,
            "baseline_mutates_input": False,
            "candidate_mutates_input": False,
            "reference_precision_policy": _REFERENCE_PRECISION_POLICY,
            "fp32_reference_scope": _FP32_REFERENCE_SCOPE,
            "timing_precision_scope": _TIMING_PRECISION_SCOPE,
        }

        _REFUSED_ISO = ("UNISOLATED_REFUSED_MUTATION", "UNISOLATED_CAST_ALIAS_BROKEN", "UNISOLATED_CLONE_TOPOLOGY_BROKEN")
        isolation_tiers: list[str] = []
        base_par, iso_b = _prepare_isolated_target(baseline, dev_obj, tdt, eval_mode_b, allow_unisolated_module=allow_uniso_mod_b)
        cand_par, iso_c = _prepare_isolated_target(candidate, dev_obj, tdt, eval_mode_b, allow_unisolated_module=allow_uniso_mod_b)
        if iso_b in _REFUSED_ISO or iso_c in _REFUSED_ISO:
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": (
                        "Refused execution to prevent mutating original nn.Module or altering module topology: custom copy protocol, "
                        f"shared mutable state, or broken clone/cast alias topology (baseline={iso_b}, candidate={iso_c})."
                    ),
                    "target_isolation": "UNISOLATED_CALLABLE",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
        isolation_tiers.extend([iso_b, iso_c])

        # Snapshot version/bits on the ACTUAL cloned call inputs right BEFORE calling (avoids set_() _version=1 false positives!)
        pos_b_par, kw_b_par = _clone_graph((pos_template, kw_template))
        snap_b_par = _snapshot_input_state((pos_b_par, kw_b_par))
        pos_c_par, kw_c_par = _clone_graph((pos_template, kw_template))
        snap_c_par = _snapshot_input_state((pos_c_par, kw_c_par))
        cross_device_escape_detected = False
        cross_device_audit_complete = True

        # Pre-check initial inputs for IEEE FP32 (catches unpromoted low-precision NumPy inputs unconditionally; kills R16 P1-03!)
        pre_init_f32_ok = bool(
            tdt != torch.float32
            or (
                _check_live_inputs_precision(
                    snap_b_par,
                    (pos_b_par, kw_b_par),
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
                and _check_live_inputs_precision(
                    snap_c_par,
                    (pos_c_par, kw_c_par),
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
            )
        )

        # When workload dtype is FP32 AND ambient precision is already strict IEEE FP32, audit BOTH initial calls under `_strict_fp32_precision` so `IDENTICAL_TO_SAME_DTYPE` is ONLY emitted when both calls provably stayed strict throughout (kills R13 P1-12!).
        initial_fp32_strict_checked = bool(tdt == torch.float32 and not _is_reduced_fp32_active(dev_obj))
        ps_init_b: dict[str, Any] = {"verified": False, "restore_errors": []}
        ps_init_c: dict[str, Any] = {"verified": False, "restore_errors": []}
        in_orig_b = _capture_input_origin_map((pos_b_par, kw_b_par))
        in_orig_c = _capture_input_origin_map((pos_c_par, kw_c_par))
        with torch.no_grad(), _disable_all_autocast():
            with (
                _strict_fp32_precision(dev_obj) if initial_fp32_strict_checked else contextlib.nullcontext(ps_init_b)
            ) as ps_init_b, _isolated_rng_context(dev_obj, dev_idx, seed=seed, tracker=rng_tracker):
                out_base_raw = base_par(*pos_b_par, **kw_b_par)
                _sync()
                out_devs_b = _collect_tensor_devices(out_base_raw)
                if any(not _device_matches_target(d, dev_obj) for d in out_devs_b):
                    cross_device_escape_detected = True
                base_mut_init = _input_mutated(snap_b_par, (pos_b_par, kw_b_par))
                post_in_b = _capture_input_origin_map((pos_b_par, kw_b_par)) if base_mut_init else None
                out_base_frozen = _freeze_to_cpu(out_base_raw, _in_origins=in_orig_b, _post_in_origins=post_in_b)
            with (
                _strict_fp32_precision(dev_obj) if initial_fp32_strict_checked else contextlib.nullcontext(ps_init_c)
            ) as ps_init_c, _isolated_rng_context(dev_obj, dev_idx, seed=seed, tracker=rng_tracker):
                out_cand_raw = cand_par(*pos_c_par, **kw_c_par)
                _sync()
                out_devs_c = _collect_tensor_devices(out_cand_raw)
                if any(not _device_matches_target(d, dev_obj) for d in out_devs_c):
                    cross_device_escape_detected = True
                cand_mut_init = _input_mutated(snap_c_par, (pos_c_par, kw_c_par))
                post_in_c = _capture_input_origin_map((pos_c_par, kw_c_par)) if cand_mut_init else None
                out_cand_frozen = _freeze_to_cpu(out_cand_raw, _in_origins=in_orig_c, _post_in_origins=post_in_c)
        out_raw_f32_extras_ok = bool(
            tdt != torch.float32
            or (
                _check_live_inputs_precision(
                    None,
                    out_base_raw,
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
                and _check_live_inputs_precision(
                    None,
                    out_cand_raw,
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
            )
        )
        initial_fp32_restore_errors = list(ps_init_b.get("restore_errors") or ()) + list(ps_init_c.get("restore_errors") or ())
        initial_fp32_strict_ok = bool(
            initial_fp32_strict_checked
            and ps_init_b.get("verified", False)
            and ps_init_c.get("verified", False)
            and not initial_fp32_restore_errors
        )

        base_mutates = base_mut_init
        cand_mutates = cand_mut_init
        parity_report["baseline_mutates_input"] = base_mutates
        parity_report["candidate_mutates_input"] = cand_mutates

        def _trees_zero_signbits_match(rb: Any, cb: Any, _seen_z: set[tuple[int, int]] | None = None) -> bool:
            seen_z = _seen_z if _seen_z is not None else set()
            if not (_is_exact_immutable_scalar(rb) and _is_exact_immutable_scalar(cb)):
                pk_z = (id(rb), id(cb))
                if pk_z in seen_z:
                    return True
                seen_z.add(pk_z)
            if isinstance(rb, _FrozenTensor) and isinstance(cb, _FrozenTensor):
                if rb.custom_attrs and cb.custom_attrs:
                    for (_, av_r), (_, av_c) in zip(rb.custom_attrs, cb.custom_attrs):
                        if not _trees_zero_signbits_match(av_r, av_c, seen_z):
                            return False
                rb, cb = rb.tensor, cb.tensor
            def _tensor_zero_signbits_match(rt_z: torch.Tensor, ct_z: torch.Tensor) -> bool:
                if rt_z.numel() == 0:
                    return True
                rc_s, cc_s = rt_z, ct_z
                if rc_s.numel() > 1 and rc_s.layout == torch.strided and cc_s.layout == torch.strided:
                    for ax_z in range(len(rc_s.shape)):
                        if rc_s.shape[ax_z] > 1 and rc_s.stride(ax_z) == 0 and cc_s.stride(ax_z) == 0:
                            rc_s = rc_s.narrow(ax_z, 0, 1)
                            cc_s = cc_s.narrow(ax_z, 0, 1)
                _Z_CHUNK = 1_048_576
                if rc_s.numel() > 2 * _Z_CHUNK:
                    for ax_z, d_z in enumerate(rc_s.shape):
                        if d_z > 1:
                            step_z = max(1, _Z_CHUNK // max(1, rc_s.numel() // d_z))
                            if step_z < d_z:
                                for off_z in range(0, d_z, step_z):
                                    if not _tensor_zero_signbits_match(rc_s.narrow(ax_z, off_z, min(step_z, d_z - off_z)), cc_s.narrow(ax_z, off_z, min(step_z, d_z - off_z))):
                                        return False
                                return True
                rc_cpu = rc_s.detach().cpu() if rc_s.device.type != "cpu" else rc_s.detach()
                cc_cpu = cc_s.detach().cpu() if cc_s.device.type != "cpu" else cc_s.detach()
                both_z = (rc_cpu == 0) & (cc_cpu == 0)
                if bool(both_z.any()):
                    return bool(torch.equal(torch.signbit(rc_cpu)[both_z], torch.signbit(cc_cpu)[both_z]))
                return True

            def _ndarray_zero_signbits_match(rn_z: Any, cn_z: Any, np_z_mod: Any) -> bool:
                if rn_z.size == 0:
                    return True
                rn_s, cn_s = rn_z, cn_z
                if rn_s.size > 1 and any(d > 1 and sr == 0 and sc == 0 for d, sr, sc in zip(rn_s.shape, rn_s.strides, cn_s.strides)):
                    idx_z = tuple(slice(0, 1) if (d > 1 and sr == 0 and sc == 0) else slice(None) for d, sr, sc in zip(rn_s.shape, rn_s.strides, cn_s.strides))
                    rn_s, cn_s = rn_s[idx_z], cn_s[idx_z]
                _Z_CHUNK = 1_048_576
                if rn_s.size > 2 * _Z_CHUNK:
                    for ax_z, d_z in enumerate(rn_s.shape):
                        if d_z > 1:
                            step_z = max(1, _Z_CHUNK // max(1, rn_s.size // d_z))
                            if step_z < d_z:
                                sl_z = [slice(None)] * rn_s.ndim
                                for off_z in range(0, d_z, step_z):
                                    sl_z[ax_z] = slice(off_z, min(d_z, off_z + step_z))
                                    t_z = tuple(sl_z)
                                    if not _ndarray_zero_signbits_match(rn_s[t_z], cn_s[t_z], np_z_mod):
                                        return False
                                return True
                bz = (rn_s == 0) & (cn_s == 0)
                if bool(bz.any()):
                    return bool(np_z_mod.array_equal(np_z_mod.signbit(rn_s)[bz], np_z_mod.signbit(cn_s)[bz]))
                return True

            if torch.is_tensor(rb) and torch.is_tensor(cb):
                if rb.shape != cb.shape or rb.numel() == 0:
                    return True
                if rb.is_complex() and cb.is_complex():
                    return _tensor_zero_signbits_match(rb.real, cb.real) and _tensor_zero_signbits_match(rb.imag, cb.imag)
                if rb.is_floating_point() and cb.is_floating_point():
                    return _tensor_zero_signbits_match(rb, cb)
                return True
            if type(rb) is float and type(cb) is float:
                return True if not (rb == 0.0 and cb == 0.0) else (math.copysign(1.0, rb) == math.copysign(1.0, cb))
            if type(rb) is complex and type(cb) is complex:
                ok_re = True if not (rb.real == 0.0 and cb.real == 0.0) else (math.copysign(1.0, rb.real) == math.copysign(1.0, cb.real))
                ok_im = True if not (rb.imag == 0.0 and cb.imag == 0.0) else (math.copysign(1.0, rb.imag) == math.copysign(1.0, cb.imag))
                return ok_re and ok_im
            np_z = sys.modules.get("numpy")
            if np_z is not None:
                if isinstance(rb, np_z.ndarray) and isinstance(cb, np_z.ndarray):
                    if rb.shape != cb.shape or rb.size == 0 or rb.dtype.hasobject or cb.dtype.hasobject:
                        return True
                    if rb.dtype.kind == "V" and cb.dtype.kind == "V":
                        rb_fn = getattr(rb.dtype, "names", None)
                        cb_fn = getattr(cb.dtype, "names", None)
                        if rb_fn and cb_fn == rb_fn:
                            return all(_trees_zero_signbits_match(rb[fn_s], cb[fn_s], seen_z) for fn_s in rb_fn)
                        return True
                    if rb.dtype.kind == "c" and cb.dtype.kind == "c":
                        return _ndarray_zero_signbits_match(rb.real, cb.real, np_z) and _ndarray_zero_signbits_match(rb.imag, cb.imag, np_z)
                    if rb.dtype.kind == "f" and cb.dtype.kind == "f":
                        return _ndarray_zero_signbits_match(rb, cb, np_z)
                    return True
                if isinstance(rb, np_z.generic) and isinstance(cb, np_z.generic):
                    if isinstance(rb, np_z.void) and isinstance(cb, np_z.void):
                        rb_fn = getattr(rb.dtype, "names", None)
                        cb_fn = getattr(cb.dtype, "names", None)
                        if rb_fn and cb_fn == rb_fn:
                            return all(_trees_zero_signbits_match(rb[fn_s], cb[fn_s], seen_z) for fn_s in rb_fn)
                        return True
                    if isinstance(rb, np_z.complexfloating) and isinstance(cb, np_z.complexfloating):
                        r_neg_re = bool(np_z.signbit(rb.real)) if rb.real == 0 else False
                        c_neg_re = bool(np_z.signbit(cb.real)) if cb.real == 0 else False
                        r_neg_im = bool(np_z.signbit(rb.imag)) if rb.imag == 0 else False
                        c_neg_im = bool(np_z.signbit(cb.imag)) if cb.imag == 0 else False
                        ok_z_re = (r_neg_re == c_neg_re) if (rb.real == 0 and cb.real == 0) else True
                        ok_z_im = (r_neg_im == c_neg_im) if (rb.imag == 0 and cb.imag == 0) else True
                        return ok_z_re and ok_z_im
                    if isinstance(rb, np_z.floating) and isinstance(cb, np_z.floating):
                        if rb == 0 and cb == 0:
                            return bool(np_z.signbit(rb) == np_z.signbit(cb))
                    return True
            if isinstance(rb, _FrozenNdarray) and isinstance(cb, _FrozenNdarray):
                if not _trees_zero_signbits_match(rb.array, cb.array, seen_z):
                    return False
                return True
            if isinstance(rb, _FrozenNdarraySubclass) and isinstance(cb, _FrozenNdarraySubclass):
                if not _trees_zero_signbits_match(rb.data, cb.data, seen_z):
                    return False
                if rb.is_masked and cb.is_masked:
                    if not _trees_zero_signbits_match(rb.fill_value, cb.fill_value, seen_z):
                        return False
                    if not _trees_zero_signbits_match(rb.optinfo, cb.optinfo, seen_z):
                        return False
                return all(_trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.custom_attrs, cb.custom_attrs))
            if isinstance(rb, _FrozenScalarSubclass) and isinstance(cb, _FrozenScalarSubclass):
                if not _trees_zero_signbits_match(rb.base_val, cb.base_val, seen_z):
                    return False
                return all(_trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.attrs, cb.attrs))
            if isinstance(rb, _FrozenCustomObj) and isinstance(cb, _FrozenCustomObj):
                return all(_trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.attrs, cb.attrs))
            if isinstance(rb, _FrozenContainer) and isinstance(cb, _FrozenContainer):
                if any(not _trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.custom_attrs, cb.custom_attrs)):
                    return False
                if rb.kind in ("tuple", "namedtuple", "list", "deque") and len(rb.items) == len(cb.items):
                    return all(_trees_zero_signbits_match(x_r, x_c, seen_z) for x_r, x_c in zip(rb.items, cb.items))
                if rb.kind == "tensor_key_dict" and len(rb.items) == len(cb.items):
                    return all(_trees_zero_signbits_match(kr, kc, seen_z) and _trees_zero_signbits_match(vr, vc, seen_z) for (kr, vr), (kc, vc) in zip(rb.items, cb.items))
                if rb.kind in ("dict", "ordered_dict") and len(rb.items) == len(cb.items):
                    if rb.kind == "ordered_dict":
                        return all(_trees_zero_signbits_match(vr, vc, seen_z) for (_, vr), (_, vc) in zip(rb.items, cb.items))
                    rm_z, cm_z = dict(rb.items), dict(cb.items)
                    return all((tk_z in cm_z and _trees_zero_signbits_match(vr, cm_z[tk_z], seen_z)) for tk_z, vr in rm_z.items())
            if isinstance(rb, (tuple, list)) and isinstance(cb, type(rb)) and len(rb) == len(cb):
                return all(_trees_zero_signbits_match(x_r, x_c, seen_z) for x_r, x_c in zip(rb, cb))
            return True

        def _check_input_side_effect_parity(
            b_mut: bool,
            c_mut: bool,
            snap_b: dict[str, Any],
            b_in_pair: tuple[Any, Any],
            snap_c: dict[str, Any],
            c_in_pair: tuple[Any, Any],
            *,
            require_dt_match: bool = True,
        ) -> dict[str, Any]:
            if not b_mut and not c_mut:
                return {
                    "passed": True,
                    "baseline_mutates_input": False,
                    "candidate_mutates_input": False,
                    "reason": "ok_neither_mutated",
                }
            if b_mut != c_mut:
                return {
                    "passed": False,
                    "baseline_mutates_input": b_mut,
                    "candidate_mutates_input": c_mut,
                    "reason": f"asymmetric_input_mutation(baseline={b_mut}, candidate={c_mut})",
                }
            cont_b, frozen_b = _post_call_input_continuity_bundle(snap_b, b_in_pair, dk)
            cont_c, frozen_c = _post_call_input_continuity_bundle(snap_c, c_in_pair, dk)
            if (not require_dt_match) and any(
                s.get("mode") == "raw_bytes"
                for s in (cont_b.get("storages") or []) + (cont_c.get("storages") or [])
            ):
                return {
                    "passed": False,
                    "baseline_mutates_input": True,
                    "candidate_mutates_input": True,
                    "reason": "unverifiable_cross_precision_raw_storage_mutation",
                }

            def _cont_eq_for_cmp(cb: dict[str, Any], cc: dict[str, Any]) -> bool:
                if require_dt_match:
                    return cb == cc
                def _strip_raw_sha_node(node: Any) -> Any:
                    if isinstance(node, list):
                        return [_strip_raw_sha_node(el) for el in node]
                    if isinstance(node, dict):
                        if node.get("t") == "ndarray":
                            return {k_n: (_strip_raw_sha_node(v_n) if k_n == "base_meta" else v_n) for k_n, v_n in node.items() if k_n != "raw_sha256"}
                        return {k_n: _strip_raw_sha_node(v_n) for k_n, v_n in node.items()}
                    return node
                def _strip_typed_sha(sig: dict[str, Any]) -> dict[str, Any]:
                    sts_out = [
                        {k_s: v_s for k_s, v_s in s.items() if k_s != "raw_sha256"}
                        if s.get("mode") == "typed_full_storage"
                        else s
                        for s in (sig.get("storages") or [])
                    ]
                    return {
                        **sig,
                        "post_tree": _strip_raw_sha_node(sig.get("post_tree")),
                        "orig_tensors": _strip_raw_sha_node(sig.get("orig_tensors")),
                        "orig_mutables": _strip_raw_sha_node(sig.get("orig_mutables")),
                        "storages": sts_out,
                    }
                return _strip_typed_sha(cb) == _strip_typed_sha(cc)

            if not _cont_eq_for_cmp(cont_b, cont_c):
                return {
                    "passed": False,
                    "baseline_mutates_input": True,
                    "candidate_mutates_input": True,
                    "reason": "divergent_post_call_input_continuity_or_alias",
                }
            if not _trees_zero_signbits_match(frozen_b, frozen_c):
                return {
                    "passed": False,
                    "baseline_mutates_input": True,
                    "candidate_mutates_input": True,
                    "reason": "divergent_signed_zero_signbit_in_input_mutation",
                }
            cmp_in = _compare_output_trees(
                frozen_b,
                frozen_c,
                rtol=eff_rtol,
                atol=eff_atol,
                require_dtype_match=require_dt_match,
                require_device_match=True,
                expected_device=dev_obj,
            )
            return {
                "passed": bool(cmp_in["passed"]),
                "baseline_mutates_input": True,
                "candidate_mutates_input": True,
                "reason": "ok_equivalent_input_mutation" if cmp_in["passed"] else f"divergent_input_mutation: {cmp_in['reason']}",
            }

        side_eff_rep = _check_input_side_effect_parity(
            base_mutates,
            cand_mutates,
            snap_b_par,
            (pos_b_par, kw_b_par),
            snap_c_par,
            (pos_c_par, kw_c_par),
        )
        parity_report["input_side_effect_parity"] = side_eff_rep
        side_eff_ok = bool(side_eff_rep["passed"])

        def _run_dedicated_fp32_ref(require_dt_match: bool) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
            base_fp32 = pos_fp32 = kw_fp32 = snap_fp32 = out_fp32_raw = out_fp32_frozen = None
            try:
                base_fp32, iso_f32 = _prepare_isolated_target(
                    baseline, dev_obj, torch.float32, eval_mode_b, allow_unisolated_module=allow_uniso_mod_b
                )
                if iso_f32 in _REFUSED_ISO:
                    return (
                        "UNSUPPORTED",
                        {
                            "status": "UNSUPPORTED",
                            "passed": None,
                            "reason": f"Baseline module could not be safely isolated for IEEE FP32 reference ({iso_f32}).",
                        },
                        None,
                    )
                isolation_tiers.append(iso_f32)
                if iso_f32 != "ISOLATED_CLONE" and not isinstance(baseline, nn.Module):
                    return (
                        "UNSUPPORTED",
                        {
                            "status": "UNSUPPORTED",
                            "passed": None,
                            "reason": "Non-Module callable cannot be independently cast to isolated IEEE FP32 reference.",
                        },
                        None,
                    )
                gen_fp32 = torch.Generator(device="cpu").manual_seed(seed)
                pos_fp32, kw_fp32 = _materialize_seeded_graph(raw_in_pair, dev_obj, torch.float32, gen_fp32)
                snap_fp32 = _snapshot_input_state((pos_fp32, kw_fp32))
                pre_fp32_in_ok = _check_live_inputs_precision(
                    snap_fp32,
                    (pos_fp32, kw_fp32),
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
                if not pre_fp32_in_ok:
                    return (
                        "INTERNAL_DOWNCAST_UNVERIFIED",
                        {
                            "status": "INTERNAL_DOWNCAST_UNVERIFIED",
                            "passed": None,
                            "output_precision_verified": False,
                            "reason": "FP32 reference input graph contained lower-precision float/complex leaf (e.g. float16 NumPy input).",
                        },
                        None,
                    )
                prec_state: dict[str, Any] = {}
                prec_unverified = False
                run_exc: Exception | None = None
                in_orig_f32 = _capture_input_origin_map((pos_fp32, kw_fp32))
                # Defer ALL returns until AFTER `_strict_fp32_precision` exits so `restore_errors` ALWAYS has top priority! (Kills R6 P1-10)
                try:
                    with torch.no_grad(), _strict_fp32_precision(dev_obj) as prec_state, _isolated_rng_context(dev_obj, dev_idx, seed=seed, tracker=rng_tracker):
                        if not prec_state.get("verified", False):
                            prec_unverified = True
                        else:
                            out_fp32_raw = base_fp32(*pos_fp32, **kw_fp32)
                            _sync()
                            fp32_mut_init = _input_mutated(snap_fp32, (pos_fp32, kw_fp32))
                            post_in_f32 = _capture_input_origin_map((pos_fp32, kw_fp32)) if fp32_mut_init else None
                            out_fp32_frozen = _freeze_to_cpu(out_fp32_raw, _in_origins=in_orig_f32, _post_in_origins=post_in_f32)
                except Exception as exc:
                    run_exc = exc
                if prec_state.get("restore_errors"):
                    return (
                        "ERROR",
                        {
                            "status": "ERROR",
                            "passed": False,
                            "reason": f"Strict FP32 precision restore failed: {'; '.join(prec_state['restore_errors'][:4])}",
                        },
                        None,
                    )
                if run_exc is not None:
                    if _is_fp32_unsupported_error(run_exc):
                        return "UNSUPPORTED", {"status": "UNSUPPORTED", "passed": None, "reason": repr(run_exc)[:200]}, None
                    return "ERROR", {"status": "ERROR", "passed": False, "reason": repr(run_exc)[:200]}, None
                if prec_unverified or (not prec_state.get("verified", False)):
                    return (
                        "INTERNAL_DOWNCAST_UNVERIFIED",
                        {
                            "status": "INTERNAL_DOWNCAST_UNVERIFIED",
                            "passed": None,
                            "output_precision_verified": False,
                            "reason": "Could not verify strict IEEE FP32 backend controls (TF32/MKLDNN precision lock failed or was weakened during call).",
                        },
                        None,
                    )
                fp32_mut = _input_mutated(snap_fp32, (pos_fp32, kw_fp32))
                post_fp32_in_ok = _check_live_inputs_precision(
                    snap_fp32,
                    (pos_fp32, kw_fp32),
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
                post_fp32_out_extra_ok = _check_live_inputs_precision(
                    None,
                    out_fp32_raw,
                    allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                    allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                )
                if not _all_float_leaves_are_fp32(out_fp32_frozen) or (not post_fp32_in_ok) or (not post_fp32_out_extra_ok):
                    return (
                        "INTERNAL_DOWNCAST_UNVERIFIED",
                        {
                            "status": "INTERNAL_DOWNCAST_UNVERIFIED",
                            "passed": None,
                            "output_precision_verified": False,
                            "reason": "Baseline output or mutated input contained lower-precision float/complex leaf despite strict FP32 input.",
                        },
                        None,
                    )
                fp32_res = _compare_output_trees(
                    out_fp32_frozen,
                    out_cand_frozen,
                    rtol=eff_rtol,
                    atol=eff_atol,
                    require_dtype_match=require_dt_match,
                    require_device_match=True,
                    expected_device=dev_obj,
                )
                base_q = _compare_output_trees(
                    out_fp32_frozen,
                    out_base_frozen,
                    rtol=eff_rtol,
                    atol=eff_atol,
                    require_dtype_match=require_dt_match,
                    require_device_match=True,
                    expected_device=dev_obj,
                )
                # Verify input side-effect continuity & value parity against dedicated FP32 reference for BOTH candidate AND baseline (kills P1-03, R7 P0-05 & R9 P1-10!)
                if fp32_mut != base_mutates:
                    base_q = {
                        **base_q,
                        "passed": False,
                        "reason": f"fp32_baseline_asymmetric_input_mutation(fp32={fp32_mut}, base={base_mutates})",
                    }
                if fp32_mut != cand_mutates or fp32_mut != base_mutates:
                    fp32_res = {
                        **fp32_res,
                        "passed": False,
                        "reason": f"fp32_reference_asymmetric_input_mutation(fp32={fp32_mut}, base={base_mutates}, cand={cand_mutates})",
                    }
                elif fp32_mut:
                    f32_se = _check_input_side_effect_parity(
                        fp32_mut,
                        cand_mutates,
                        snap_fp32,
                        (pos_fp32, kw_fp32),
                        snap_c_par,
                        (pos_c_par, kw_c_par),
                        require_dt_match=require_dt_match,
                    )
                    if not f32_se["passed"]:
                        fp32_res = {
                            **fp32_res,
                            "passed": False,
                            "reason": f"fp32_reference_{f32_se['reason']}",
                        }
                    b_f32_se = _check_input_side_effect_parity(
                        fp32_mut,
                        base_mutates,
                        snap_fp32,
                        (pos_fp32, kw_fp32),
                        snap_b_par,
                        (pos_b_par, kw_b_par),
                        require_dt_match=require_dt_match,
                    )
                    if not b_f32_se["passed"]:
                        base_q = {
                            **base_q,
                            "passed": False,
                            "reason": f"fp32_baseline_{b_f32_se['reason']}",
                        }
                st_f = "PASSED" if fp32_res["passed"] else "FAILED"
                out_rec_f32: dict[str, Any] = {"status": st_f, **fp32_res}
                if st_f == "PASSED":
                    out_rec_f32["output_precision_verified"] = True
                return st_f, out_rec_f32, base_q
            finally:
                del base_fp32, pos_fp32, kw_fp32, snap_fp32, out_fp32_raw, out_fp32_frozen

        fp32_status = "NOT_RUN"
        if check_parity_b:
            same_dt_cmp = _compare_output_trees(
                out_base_frozen,
                out_cand_frozen,
                rtol=eff_rtol,
                atol=eff_atol,
                require_dtype_match=True,
                require_device_match=True,
                expected_device=dev_obj,
            )
            parity_report["same_dtype"] = same_dt_cmp

            if tdt == torch.float64:
                if _all_float_leaves_are_fp64(out_base_frozen) and _all_float_leaves_are_fp64(out_cand_frozen):
                    fp32_status = "SKIPPED_HIGHER_PRECISION_FP64"
                    fp32_cmp: dict[str, Any] = {
                        "status": fp32_status,
                        "passed": same_dt_cmp["passed"],
                        "output_precision_verified": True,
                        "reason": "Workload runs in FP64 and all observed float/complex output leaves are FP64/complex128.",
                    }
                else:
                    fp32_status = "INTERNAL_DOWNCAST_UNVERIFIED"
                    fp32_cmp = {
                        "status": fp32_status,
                        "passed": None,
                        "output_precision_verified": False,
                        "reason": "FP64 workload produced non-FP64 float or non-complex128 output leaf (internal downcast).",
                    }
                base_quant_cmp: dict[str, Any] | None = None
            elif tdt == torch.float32:
                reduced_fp32_active = _is_reduced_fp32_active(dev_obj)
                if initial_fp32_restore_errors:
                    fp32_status = "ERROR"
                    fp32_cmp = {
                        "status": fp32_status,
                        "passed": False,
                        "reason": f"Initial strict FP32 precision restore failed: {'; '.join(initial_fp32_restore_errors[:4])}",
                    }
                    base_quant_cmp = None
                elif initial_fp32_strict_ok and not reduced_fp32_active:
                    in_f32_ok = (
                        pre_init_f32_ok
                        and out_raw_f32_extras_ok
                        and _check_live_inputs_precision(
                            snap_b_par,
                            (pos_b_par, kw_b_par),
                            allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                            allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                        )
                        and _check_live_inputs_precision(
                            snap_c_par,
                            (pos_c_par, kw_c_par),
                            allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                            allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                        )
                    )
                    if _all_float_leaves_are_fp32(out_base_frozen) and _all_float_leaves_are_fp32(out_cand_frozen) and in_f32_ok:
                        fp32_status = "IDENTICAL_TO_SAME_DTYPE"
                        fp32_cmp = {"status": fp32_status, "output_precision_verified": True, **same_dt_cmp}
                    else:
                        fp32_status = "INTERNAL_DOWNCAST_UNVERIFIED"
                        fp32_cmp = {
                            "status": fp32_status,
                            "passed": None,
                            "output_precision_verified": False,
                            "reason": "Output or mutated input contained sub-FP32 float/complex leaf despite FP32 input and disabled autocast.",
                        }
                    base_quant_cmp = None
                else:
                    fp32_status, fp32_cmp, base_quant_cmp = _run_dedicated_fp32_ref(require_dt_match=True)
            else:
                fp32_status, fp32_cmp, base_quant_cmp = _run_dedicated_fp32_ref(require_dt_match=False)

            parity_report["fp32_reference"] = fp32_cmp
            parity_report["baseline_low_vs_fp32"] = base_quant_cmp

        del base_par, cand_par, pos_b_par, kw_b_par, pos_c_par, kw_c_par, snap_b_par, snap_c_par, out_base_raw, out_cand_raw, out_base_frozen, out_cand_frozen

        # 2. Fresh Isolated Clones for Timing
        base_run, iso_bt = _prepare_isolated_target(baseline, dev_obj, tdt, eval_mode_b, allow_unisolated_module=allow_uniso_mod_b)
        cand_run, iso_ct = _prepare_isolated_target(candidate, dev_obj, tdt, eval_mode_b, allow_unisolated_module=allow_uniso_mod_b)
        if iso_bt in _REFUSED_ISO or iso_ct in _REFUSED_ISO:
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": f"Refused timing execution to prevent mutating original nn.Module or altering topology (baseline={iso_bt}, candidate={iso_ct}).",
                    "target_isolation": "UNISOLATED_CALLABLE",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
        isolation_tiers.extend([iso_bt, iso_ct])
        target_isolation = "ISOLATED_CLONE" if all(x == "ISOLATED_CLONE" for x in isolation_tiers) else "UNISOLATED_CALLABLE"
        # Timing buffers will be freshly materialized AFTER warmup & post-warmup parity (kills R6 P0-01!)
        pos_b_time: Any = None
        kw_b_time: Any = None
        snap_b_time: Any = None
        pos_c_time: Any = None
        kw_c_time: Any = None
        snap_c_time: Any = None

        # L2 Perturbation Buffer Setup (VRAM-checked; skip cleanly if mem_get_info fails!)
        l2_buf: torch.Tensor | None = None
        l2_bytes_hw: int | None = None
        l2_flush_bytes = 0
        l2_note = "disabled"
        dev_name = str(dev_obj)
        if dev_obj.type == "cuda":
            props = torch.cuda.get_device_properties(dev_idx)
            dev_name = str(props.name)
            l2_bytes_hw = int(getattr(props, "L2_cache_size", 0) or 0) or None
            if flush_l2_b:
                req_b = (
                    int(flush_l2_mb_capped * 1024 * 1024)
                    if flush_l2_mb_capped is not None
                    else max(32 * 1024 * 1024, 2 * (l2_bytes_hw or 32 * 1024 * 1024))
                )
                req_b = min(req_b, 256 * 1024 * 1024)
                try:
                    free_b, _tot_b = torch.cuda.mem_get_info(dev_idx)
                    safe_cap = max(0, int(free_b * 0.25))
                    alloc_b = min(req_b, safe_cap)
                except Exception as exc:
                    alloc_b = 0
                    l2_note = f"skipped_mem_query_failed({repr(exc)[:80]})"
                n_elems = alloc_b // 4
                if n_elems > 0:
                    try:
                        l2_buf = torch.empty(n_elems, dtype=torch.int32, device=dev_obj)
                        l2_flush_bytes = int(l2_buf.numel() * 4)
                        l2_note = "cache_perturbation_attempted_via_zero_write"
                    except Exception as exc:
                        l2_buf = None
                        l2_flush_bytes = 0
                        l2_note = f"allocation_failed({repr(exc)[:100]})"
                elif l2_note == "disabled":
                    l2_note = "skipped_insufficient_free_vram"

        # Always restore fresh clones when mutation detected OR when parity was skipped (protects against hidden mutation)
        always_restore_b = bool(base_mutates or not check_parity_b)
        always_restore_c = bool(cand_mutates or not check_parity_b)

        def _get_call_inputs(is_cand: bool) -> tuple[Any, Any, bool]:
            if is_cand:
                if always_restore_c:
                    p_f, k_f = _clone_graph((pos_template, kw_template))
                    return p_f, k_f, True
                return pos_c_time, kw_c_time, False
            if always_restore_b:
                p_f, k_f = _clone_graph((pos_template, kw_template))
                return p_f, k_f, True
            return pos_b_time, kw_b_time, False

        side_stream_escape_hits = 0
        side_stream_severe_hits = 0

        def _choose_entry_compact(after_pair: tuple[Any, Any], before_snap: dict[str, Any] | None = None) -> bool:
            nonlocal history_used_strong, history_used_compact
            if use_compact_history or history_budget_state.get("compact_locked", False):
                history_used_compact = True
                return True
            extra_orig_t: list[torch.Tensor] = []
            extra_orig_m: list[Any] = []
            if before_snap is not None:
                _, _, o_t_map, o_m_map = _collect_before_identity_maps(before_snap)
                extra_orig_t = [ot for _, ot in o_t_map.values()]
                extra_orig_m = [om for _, om in o_m_map.values()]
            need_b = _estimate_strong_history_entry_bytes(
                after_pair, extra_orig_tensors=extra_orig_t, extra_orig_mutables=extra_orig_m
            )
            if _compute_history_budget_bytes(history_budget_state) + need_b > _HISTORY_STRONG_BUDGET_BYTES:
                history_budget_state["compact_locked"] = True
                history_used_compact = True
                return True
            history_used_strong = True
            return False

        def _time_once(
            fn: Any, is_cand: bool, iter_seed: int, capture_output: bool = False, check_input_side_effect: bool = False
        ) -> tuple[float, Any, dict[str, Any] | None]:
            nonlocal side_stream_escape_hits, side_stream_severe_hits, cross_device_escape_detected, cross_device_audit_complete
            p_in, k_in, used_fresh = _get_call_inputs(is_cand)
            # Pre-call input snapshot runs STRICTLY OUTSIDE timing events/timers (zero latency bias; kills P0-02!)
            in_snap_before = _snapshot_input_state((p_in, k_in)) if check_input_side_effect else None
            in_orig_t = _capture_input_origin_map((p_in, k_in)) if capture_output else None
            if dev_obj.type == "cuda":
                stream = torch.cuda.current_stream(dev_idx)
                if l2_buf is not None:
                    l2_buf.zero_()
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                with _isolated_rng_context(dev_obj, dev_idx, seed=iter_seed, tracker=rng_tracker):
                    ev_s.record(stream)
                    out_t = fn(*p_in, **k_in)
                    ev_e.record(stream)
                    ev_e.synchronize()
                    # Immediately measure heuristic residual device drain BEFORE elapsed_time/Python overhead!
                    t_drain_0 = time.perf_counter_ns()
                    torch.cuda.synchronize(dev_idx)
                    t_drain_us = (time.perf_counter_ns() - t_drain_0) / 1e3
                    t_ev_us = float(ev_s.elapsed_time(ev_e)) * 1e3
                    try:
                        other_drain_us = _sync_other_cuda_devices_drain_us()
                    except Exception:
                        other_drain_us = 0.0
                        cross_device_audit_complete = False
                    if other_drain_us > 50.0:
                        cross_device_escape_detected = True
                # Always audit CUDA output devices even when check_parity=False (parity with CPU/MPS; kills R7 P2-07!)
                out_d = _collect_tensor_devices(out_t)
                if any(not _device_matches_target(d, dev_obj) for d in out_d):
                    cross_device_escape_detected = True
                mut_now = _input_mutated(in_snap_before, (p_in, k_in)) if (check_input_side_effect and in_snap_before is not None) else False
                post_orig_t = _capture_input_origin_map((p_in, k_in)) if (capture_output and mut_now) else None
                frozen_out = _freeze_to_cpu(out_t, _in_origins=in_orig_t, _post_in_origins=post_orig_t) if capture_output else None
                del out_t
                in_ev: dict[str, Any] | None = None
                if check_input_side_effect and in_snap_before is not None:
                    after_pair = (p_in, k_in)
                    del p_in, k_in
                    cont_sig_now = None
                    frozen_in_now = None
                    if mut_now:
                        cont_sig_now, frozen_in_now = _post_call_input_continuity_bundle(in_snap_before, after_pair, dk)
                    hist_entry = None
                    if used_fresh:
                        c_mode = _choose_entry_compact(after_pair, in_snap_before)
                        e_dc_m: dict[int, Any] | None = None if c_mode else {}
                        e_tc_m: dict[int, torch.Tensor] | None = None if c_mode else {}
                        orig_sn, seen_oids, orig_m_sn, orig_t_list = _extract_orig_snaps_for_history(
                            in_snap_before, compact=c_mode, budget_state=history_budget_state, _dc_memo=e_dc_m, _tensor_clone_memo=e_tc_m
                        )
                        del in_snap_before
                        after_box_t = [after_pair]
                        del after_pair
                        hist_entry = _finalize_history_audit_entry(
                            orig_sn,
                            seen_oids,
                            after_box_t,
                            compact=c_mode,
                            budget_state=history_budget_state,
                            orig_mut_snaps=orig_m_sn,
                            orig_t_objs=orig_t_list,
                            _dc_memo=e_dc_m,
                            _tensor_clone_memo=e_tc_m,
                        )
                        del orig_sn, orig_m_sn, orig_t_list, after_box_t, e_dc_m, e_tc_m
                    else:
                        del in_snap_before, after_pair
                    in_ev = {
                        "mutated": mut_now,
                        "continuity_sig": cont_sig_now,
                        "frozen_in": frozen_in_now,
                        "hist_entry": hist_entry,
                    }
                else:
                    del in_snap_before, p_in, k_in
                if t_drain_us > max(200.0, 0.25 * max(t_ev_us, 1.0)):
                    side_stream_escape_hits += 1
                    if t_drain_us > max(1000.0, 0.50 * max(t_ev_us, 1.0)):
                        side_stream_severe_hits += 1
                    return t_ev_us + t_drain_us, frozen_out, in_ev
                return t_ev_us, frozen_out, in_ev
            _sync()
            cuda_inited_before = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
            cpu_cuda_probes: list[tuple[int, int, int, int]] = []
            if cuda_inited_before and dev_obj.type == "cpu":
                try:
                    for c_i in range(torch.cuda.device_count()):
                        m_stats_c = torch.cuda.memory_stats(c_i)
                        cpu_cuda_probes.append(
                            (
                                c_i,
                                int(m_stats_c.get("allocation.all.allocated", 0)),
                                int(torch.cuda.memory_allocated(c_i)),
                                int(torch.cuda.memory_reserved(c_i)),
                            )
                        )
                except Exception:
                    cross_device_audit_complete = False
                    cpu_cuda_probes.clear()
            with _isolated_rng_context(dev_obj, dev_idx, seed=iter_seed, tracker=rng_tracker):
                t0 = time.perf_counter_ns()
                out_t = fn(*p_in, **k_in)
                _sync()
                dt_us = (time.perf_counter_ns() - t0) / 1e3
            # Detect hidden CUDA work launched during CPU/MPS benchmarks via allocation/output/drain evidence (NO wall-clock event intervals! Kills R16 P1-01/P1-02!).
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                if not cuda_inited_before:
                    cross_device_escape_detected = True
                elif dev_obj.type != "cpu":
                    try:
                        if _sync_other_cuda_devices_drain_us() > 50.0:
                            cross_device_escape_detected = True
                    except Exception:
                        cross_device_audit_complete = False
                else:
                    cuda_work_seen = False
                    try:
                        n_cuda_post = torch.cuda.device_count()
                    except Exception:
                        n_cuda_post = 0
                        cross_device_audit_complete = False
                    if len(cpu_cuda_probes) < n_cuda_post:
                        cross_device_audit_complete = False
                    for c_i, pre_alloc_cnt, pre_alloc_b, pre_res_b in cpu_cuda_probes:
                        try:
                            post_stats_c = torch.cuda.memory_stats(c_i)
                            if (
                                int(post_stats_c.get("allocation.all.allocated", 0)) != pre_alloc_cnt
                                or int(torch.cuda.memory_allocated(c_i)) != pre_alloc_b
                                or int(torch.cuda.memory_reserved(c_i)) != pre_res_b
                            ):
                                cuda_work_seen = True
                        except Exception:
                            cross_device_audit_complete = False
                    try:
                        other_drain_cpu = _sync_other_cuda_devices_drain_us()
                    except Exception:
                        other_drain_cpu = 0.0
                        cross_device_audit_complete = False
                    if cuda_work_seen or other_drain_cpu > 500.0:
                        cross_device_escape_detected = True
            out_d_noncuda = _collect_tensor_devices(out_t)
            if any(not _device_matches_target(d, dev_obj) for d in out_d_noncuda):
                cross_device_escape_detected = True
            mut_now = _input_mutated(in_snap_before, (p_in, k_in)) if (check_input_side_effect and in_snap_before is not None) else False
            post_orig_nc = _capture_input_origin_map((p_in, k_in)) if (capture_output and mut_now) else None
            frozen_out = _freeze_to_cpu(out_t, _in_origins=in_orig_t, _post_in_origins=post_orig_nc) if capture_output else None
            del out_t
            in_ev = None
            if check_input_side_effect and in_snap_before is not None:
                after_pair = (p_in, k_in)
                del p_in, k_in
                cont_sig_now = None
                frozen_in_now = None
                if mut_now:
                    cont_sig_now, frozen_in_now = _post_call_input_continuity_bundle(in_snap_before, after_pair, dk)
                hist_entry = None
                if used_fresh:
                    c_mode = _choose_entry_compact(after_pair, in_snap_before)
                    e_dc_nc: dict[int, Any] | None = None if c_mode else {}
                    e_tc_nc: dict[int, torch.Tensor] | None = None if c_mode else {}
                    orig_sn, seen_oids, orig_m_sn, orig_t_list = _extract_orig_snaps_for_history(
                        in_snap_before, compact=c_mode, budget_state=history_budget_state, _dc_memo=e_dc_nc, _tensor_clone_memo=e_tc_nc
                    )
                    del in_snap_before
                    after_box_nc = [after_pair]
                    del after_pair
                    hist_entry = _finalize_history_audit_entry(
                        orig_sn,
                        seen_oids,
                        after_box_nc,
                        compact=c_mode,
                        budget_state=history_budget_state,
                        orig_mut_snaps=orig_m_sn,
                        orig_t_objs=orig_t_list,
                        _dc_memo=e_dc_nc,
                        _tensor_clone_memo=e_tc_nc,
                    )
                    del orig_sn, orig_m_sn, orig_t_list, after_box_nc, e_dc_nc, e_tc_nc
                else:
                    del in_snap_before, after_pair
                in_ev = {
                    "mutated": mut_now,
                    "continuity_sig": cont_sig_now,
                    "frozen_in": frozen_in_now,
                    "hist_entry": hist_entry,
                }
            else:
                del in_snap_before, p_in, k_in
            return dt_us, frozen_out, in_ev

        # 3. Warmup + Post-Warmup Parity Verification + Interleaved A/B & B/A Paired Timing + FULL Timing-Loop Output & Side-Effect Parity!
        base_samples: list[float] = []
        cand_samples: list[float] = []
        ab_count = 0
        ba_count = 0
        post_warmup_mutation_detected = False
        timing_phase_mutation_detected = False
        delayed_mutation_detected = False

        # Verify outputs & input side effects of ALL timing iterations AFTER timing events complete (zero latency bias, zero blind spot!).
        parity_check_iters: set[int] = set(range(iters)) if check_parity_b else set()
        timing_parity_checks: list[tuple[int, dict[str, Any]]] = []
        repeated_precision_downcast = False

        def _check_output_precision_policy(f_b: Any, f_c: Any) -> bool:
            if tdt == torch.float64:
                return _all_float_leaves_are_fp64(f_b) and _all_float_leaves_are_fp64(f_c)
            # Enforce FP32 output precision floor regardless of IDENTICAL_TO_SAME_DTYPE vs dedicated PASSED (kills P1-01!)
            if tdt == torch.float32:
                return _all_float_leaves_are_fp32(f_b) and _all_float_leaves_are_fp32(f_c)
            return True

        retained_b_history: list[dict[str, Any]] = []
        retained_c_history: list[dict[str, Any]] = []

        with torch.no_grad(), _disable_all_autocast():
            # Warmup uses FRESH isolated inputs per call & checks EVERY warmup call for input side effects (kills R6 P0-01 & R7 P0-05/P1-10!)
            for w_i in range(warmup):
                pb_w, kb_w = _clone_graph((pos_template, kw_template))
                snap_bw = _snapshot_input_state((pb_w, kb_w))
                pc_w, kc_w = _clone_graph((pos_template, kw_template))
                snap_cw = _snapshot_input_state((pc_w, kc_w))
                w_seed = seed + 1000 + w_i
                if w_i % 2 == 0:
                    with _isolated_rng_context(dev_obj, dev_idx, seed=w_seed, tracker=rng_tracker):
                        out_w = base_run(*pb_w, **kb_w)
                        _sync()
                    del out_w
                    with _isolated_rng_context(dev_obj, dev_idx, seed=w_seed, tracker=rng_tracker):
                        out_w = cand_run(*pc_w, **kc_w)
                        _sync()
                    del out_w
                else:
                    with _isolated_rng_context(dev_obj, dev_idx, seed=w_seed, tracker=rng_tracker):
                        out_w = cand_run(*pc_w, **kc_w)
                        _sync()
                    del out_w
                    with _isolated_rng_context(dev_obj, dev_idx, seed=w_seed, tracker=rng_tracker):
                        out_w = base_run(*pb_w, **kb_w)
                        _sync()
                    del out_w
                w_base_mut = _input_mutated(snap_bw, (pb_w, kb_w))
                w_cand_mut = _input_mutated(snap_cw, (pc_w, kc_w))
                if w_base_mut:
                    if not base_mutates:
                        post_warmup_mutation_detected = True
                    base_mutates = True
                    always_restore_b = True
                    parity_report["baseline_mutates_input"] = True
                if w_cand_mut:
                    if not cand_mutates:
                        post_warmup_mutation_detected = True
                    cand_mutates = True
                    always_restore_c = True
                    parity_report["candidate_mutates_input"] = True
                if side_eff_ok and (w_base_mut or w_cand_mut):
                    w_se = _check_input_side_effect_parity(
                        w_base_mut, w_cand_mut, snap_bw, (pb_w, kb_w), snap_cw, (pc_w, kc_w)
                    )
                    if not w_se["passed"]:
                        side_eff_ok = False
                        parity_report["input_side_effect_parity"] = {
                            **w_se,
                            "reason": f"warmup_iter_{w_i}_{w_se['reason']}",
                        }
                    elif (
                        isinstance(parity_report.get("input_side_effect_parity"), dict)
                        and parity_report["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
                    ):
                        parity_report["input_side_effect_parity"]["reason"] = f"ok_equivalent_input_mutation_warmup_iter_{w_i}"
                bw_pair = (pb_w, kb_w)
                cw_pair = (pc_w, kc_w)
                del pb_w, kb_w, pc_w, kc_w
                cb_w = _choose_entry_compact(bw_pair, snap_bw)
                e_dc_bw: dict[int, Any] | None = None if cb_w else {}
                e_tc_bw: dict[int, torch.Tensor] | None = None if cb_w else {}
                ob_w, s_ob_w, omb_w, otb_w = _extract_orig_snaps_for_history(
                    snap_bw, compact=cb_w, budget_state=history_budget_state, _dc_memo=e_dc_bw, _tensor_clone_memo=e_tc_bw
                )
                del snap_bw
                bw_box = [bw_pair]
                del bw_pair
                retained_b_history.append(
                    _finalize_history_audit_entry(
                        ob_w,
                        s_ob_w,
                        bw_box,
                        compact=cb_w,
                        budget_state=history_budget_state,
                        orig_mut_snaps=omb_w,
                        orig_t_objs=otb_w,
                        _dc_memo=e_dc_bw,
                        _tensor_clone_memo=e_tc_bw,
                    )
                )
                del bw_box, ob_w, s_ob_w, omb_w, otb_w, e_dc_bw, e_tc_bw
                cc_w = _choose_entry_compact(cw_pair, snap_cw)
                e_dc_cw: dict[int, Any] | None = None if cc_w else {}
                e_tc_cw: dict[int, torch.Tensor] | None = None if cc_w else {}
                oc_w, s_oc_w, omc_w, otc_w = _extract_orig_snaps_for_history(
                    snap_cw, compact=cc_w, budget_state=history_budget_state, _dc_memo=e_dc_cw, _tensor_clone_memo=e_tc_cw
                )
                del snap_cw
                cw_box = [cw_pair]
                del cw_pair
                retained_c_history.append(
                    _finalize_history_audit_entry(
                        oc_w,
                        s_oc_w,
                        cw_box,
                        compact=cc_w,
                        budget_state=history_budget_state,
                        orig_mut_snaps=omc_w,
                        orig_t_objs=otc_w,
                        _dc_memo=e_dc_cw,
                        _tensor_clone_memo=e_tc_cw,
                    )
                )
                del cw_box, oc_w, s_oc_w, omc_w, otc_w, e_dc_cw, e_tc_cw
            _sync()

            # Post-warmup parity check directly on `base_run` & `cand_run` (catches call-#1-only cheats, downcasts, & side-effects!)
            post_warmup_ok = True
            if check_parity_b:
                pw_pb, pw_kb = _clone_graph((pos_template, kw_template))
                pw_snap_b = _snapshot_input_state((pw_pb, pw_kb))
                pw_pc, pw_kc = _clone_graph((pos_template, kw_template))
                pw_snap_c = _snapshot_input_state((pw_pc, pw_kc))
                in_orig_bw = _capture_input_origin_map((pw_pb, pw_kb))
                in_orig_cw = _capture_input_origin_map((pw_pc, pw_kc))
                with _isolated_rng_context(dev_obj, dev_idx, seed=seed, tracker=rng_tracker):
                    out_bw = base_run(*pw_pb, **pw_kb)
                    _sync()
                    if any(not _device_matches_target(d, dev_obj) for d in _collect_tensor_devices(out_bw)):
                        cross_device_escape_detected = True
                    pw_base_mut = _input_mutated(pw_snap_b, (pw_pb, pw_kb))
                    post_in_bw = _capture_input_origin_map((pw_pb, pw_kb)) if pw_base_mut else None
                    f_bw = _freeze_to_cpu(out_bw, _in_origins=in_orig_bw, _post_in_origins=post_in_bw)
                with _isolated_rng_context(dev_obj, dev_idx, seed=seed, tracker=rng_tracker):
                    out_cw = cand_run(*pw_pc, **pw_kc)
                    _sync()
                    if any(not _device_matches_target(d, dev_obj) for d in _collect_tensor_devices(out_cw)):
                        cross_device_escape_detected = True
                    pw_cand_mut = _input_mutated(pw_snap_c, (pw_pc, pw_kc))
                    post_in_cw = _capture_input_origin_map((pw_pc, pw_kc)) if pw_cand_mut else None
                    f_cw = _freeze_to_cpu(out_cw, _in_origins=in_orig_cw, _post_in_origins=post_in_cw)
                pw_cmp = _compare_output_trees(
                    f_bw,
                    f_cw,
                    rtol=eff_rtol,
                    atol=eff_atol,
                    require_dtype_match=True,
                    require_device_match=True,
                    expected_device=dev_obj,
                )
                if not _check_output_precision_policy(f_bw, f_cw):
                    repeated_precision_downcast = True
                parity_report["post_warmup_parity"] = pw_cmp
                post_warmup_ok = bool(pw_cmp["passed"])
                if pw_base_mut:
                    if not base_mutates:
                        post_warmup_mutation_detected = True
                    base_mutates = True
                    always_restore_b = True
                    parity_report["baseline_mutates_input"] = True
                if pw_cand_mut:
                    if not cand_mutates:
                        post_warmup_mutation_detected = True
                    cand_mutates = True
                    always_restore_c = True
                    parity_report["candidate_mutates_input"] = True
                if side_eff_ok and (pw_base_mut or pw_cand_mut):
                    pw_se = _check_input_side_effect_parity(
                        pw_base_mut, pw_cand_mut, pw_snap_b, (pw_pb, pw_kb), pw_snap_c, (pw_pc, pw_kc)
                    )
                    if not pw_se["passed"]:
                        side_eff_ok = False
                        parity_report["input_side_effect_parity"] = pw_se
                    elif (
                        isinstance(parity_report.get("input_side_effect_parity"), dict)
                        and parity_report["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
                    ):
                        parity_report["input_side_effect_parity"]["reason"] = "ok_equivalent_input_mutation_post_warmup"
                del out_bw, out_cw, f_bw, f_cw
                pw_b_pair = (pw_pb, pw_kb)
                pw_c_pair = (pw_pc, pw_kc)
                del pw_pb, pw_kb, pw_pc, pw_kc
                cb_pw = _choose_entry_compact(pw_b_pair, pw_snap_b)
                e_dc_pwb: dict[int, Any] | None = None if cb_pw else {}
                e_tc_pwb: dict[int, torch.Tensor] | None = None if cb_pw else {}
                ob_pw, s_ob_pw, omb_pw, otb_pw = _extract_orig_snaps_for_history(
                    pw_snap_b, compact=cb_pw, budget_state=history_budget_state, _dc_memo=e_dc_pwb, _tensor_clone_memo=e_tc_pwb
                )
                del pw_snap_b
                pwb_box = [pw_b_pair]
                del pw_b_pair
                retained_b_history.append(
                    _finalize_history_audit_entry(
                        ob_pw,
                        s_ob_pw,
                        pwb_box,
                        compact=cb_pw,
                        budget_state=history_budget_state,
                        orig_mut_snaps=omb_pw,
                        orig_t_objs=otb_pw,
                        _dc_memo=e_dc_pwb,
                        _tensor_clone_memo=e_tc_pwb,
                    )
                )
                del pwb_box, ob_pw, s_ob_pw, omb_pw, otb_pw, e_dc_pwb, e_tc_pwb
                cc_pw = _choose_entry_compact(pw_c_pair, pw_snap_c)
                e_dc_pwc: dict[int, Any] | None = None if cc_pw else {}
                e_tc_pwc: dict[int, torch.Tensor] | None = None if cc_pw else {}
                oc_pw, s_oc_pw, omc_pw, otc_pw = _extract_orig_snaps_for_history(
                    pw_snap_c, compact=cc_pw, budget_state=history_budget_state, _dc_memo=e_dc_pwc, _tensor_clone_memo=e_tc_pwc
                )
                del pw_snap_c
                pwc_box = [pw_c_pair]
                del pw_c_pair
                retained_c_history.append(
                    _finalize_history_audit_entry(
                        oc_pw,
                        s_oc_pw,
                        pwc_box,
                        compact=cc_pw,
                        budget_state=history_budget_state,
                        orig_mut_snaps=omc_pw,
                        orig_t_objs=otc_pw,
                        _dc_memo=e_dc_pwc,
                        _tensor_clone_memo=e_tc_pwc,
                    )
                )
                del pwc_box, oc_pw, s_oc_pw, omc_pw, otc_pw, e_dc_pwc, e_tc_pwc

            # Audit warmup/post-warmup historical inputs BEFORE timing starts so delayed warmup mutations or unverified retained containers switch to fresh clones immediately!
            pre_b_statuses = [_history_entry_status(he) for he in retained_b_history]
            pre_c_statuses = [_history_entry_status(he) for he in retained_c_history]
            if any(st == "mutated" for st in pre_b_statuses):
                if not base_mutates:
                    post_warmup_mutation_detected = True
                base_mutates = True
                always_restore_b = True
                delayed_mutation_detected = True
                parity_report["baseline_mutates_input"] = True
            elif any(st == "unverified" for st in pre_b_statuses):
                always_restore_b = True
            if any(st == "mutated" for st in pre_c_statuses):
                if not cand_mutates:
                    post_warmup_mutation_detected = True
                cand_mutates = True
                always_restore_c = True
                delayed_mutation_detected = True
                parity_report["candidate_mutates_input"] = True
            elif any(st == "unverified" for st in pre_c_statuses):
                always_restore_c = True

            # Construct FRESH timing buffers AFTER warmup & post-warmup parity, and verify template fidelity (kills R6 P0-01!)
            pos_b_time, kw_b_time = _clone_graph((pos_template, kw_template))
            pos_c_time, kw_c_time = _clone_graph((pos_template, kw_template))
            if _input_mutated(snap_template, (pos_b_time, kw_b_time), check_real_identity=False) or _input_mutated(
                snap_template, (pos_c_time, kw_c_time), check_real_identity=False
            ):
                timing_phase_mutation_detected = True
            snap_b_time = _snapshot_input_state((pos_b_time, kw_b_time))
            snap_c_time = _snapshot_input_state((pos_c_time, kw_c_time))

            known_base_mut_before_timing = bool(base_mutates)
            known_cand_mut_before_timing = bool(cand_mutates)

            for i in range(iters):
                iter_seed = seed + 10000 + i
                cap_i = i in parity_check_iters
                # Per-call input mutation detection ALWAYS runs even when `check_parity=False`! (Kills R6 P1-09)
                if i % 2 == 0:
                    tb, fb_i, in_b_i = _time_once(base_run, False, iter_seed, capture_output=cap_i, check_input_side_effect=True)
                    tc, fc_i, in_c_i = _time_once(cand_run, True, iter_seed, capture_output=cap_i, check_input_side_effect=True)
                    ab_count += 1
                else:
                    tc, fc_i, in_c_i = _time_once(cand_run, True, iter_seed, capture_output=cap_i, check_input_side_effect=True)
                    tb, fb_i, in_b_i = _time_once(base_run, False, iter_seed, capture_output=cap_i, check_input_side_effect=True)
                    ba_count += 1
                base_samples.append(tb)
                cand_samples.append(tc)
                if in_b_i is not None and in_c_i is not None:
                    if in_b_i.get("hist_entry") is not None:
                        retained_b_history.append(in_b_i["hist_entry"])
                    if in_c_i.get("hist_entry") is not None:
                        retained_c_history.append(in_c_i["hist_entry"])
                    b_mut_i = bool(in_b_i["mutated"])
                    c_mut_i = bool(in_c_i["mutated"])
                    if b_mut_i and not known_base_mut_before_timing:
                        timing_phase_mutation_detected = True
                        always_restore_b = True
                    if c_mut_i and not known_cand_mut_before_timing:
                        timing_phase_mutation_detected = True
                        always_restore_c = True
                    if b_mut_i:
                        parity_report["baseline_mutates_input"] = True
                    if c_mut_i:
                        parity_report["candidate_mutates_input"] = True
                    if side_eff_ok and (b_mut_i or c_mut_i):
                        if b_mut_i != c_mut_i:
                            side_eff_ok = False
                            parity_report["input_side_effect_parity"] = {
                                "passed": False,
                                "baseline_mutates_input": bool(parity_report["baseline_mutates_input"]),
                                "candidate_mutates_input": bool(parity_report["candidate_mutates_input"]),
                                "reason": f"timing_iter_{i}_asymmetric_input_mutation(baseline={b_mut_i}, candidate={c_mut_i})",
                            }
                        elif in_b_i["continuity_sig"] != in_c_i["continuity_sig"]:
                            side_eff_ok = False
                            parity_report["input_side_effect_parity"] = {
                                "passed": False,
                                "baseline_mutates_input": bool(parity_report["baseline_mutates_input"]),
                                "candidate_mutates_input": bool(parity_report["candidate_mutates_input"]),
                                "reason": f"timing_iter_{i}_divergent_post_call_input_continuity_or_alias",
                            }
                        elif not _trees_zero_signbits_match(in_b_i["frozen_in"], in_c_i["frozen_in"]):
                            side_eff_ok = False
                            parity_report["input_side_effect_parity"] = {
                                "passed": False,
                                "baseline_mutates_input": bool(parity_report["baseline_mutates_input"]),
                                "candidate_mutates_input": bool(parity_report["candidate_mutates_input"]),
                                "reason": f"timing_iter_{i}_divergent_signed_zero_signbit_in_input_mutation",
                            }
                        else:
                            in_cmp_i = _compare_output_trees(
                                in_b_i["frozen_in"],
                                in_c_i["frozen_in"],
                                rtol=eff_rtol,
                                atol=eff_atol,
                                require_dtype_match=True,
                                require_device_match=True,
                                expected_device=dev_obj,
                            )
                            if not in_cmp_i["passed"]:
                                side_eff_ok = False
                                parity_report["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": bool(parity_report["baseline_mutates_input"]),
                                    "candidate_mutates_input": bool(parity_report["candidate_mutates_input"]),
                                    "reason": f"timing_iter_{i}_divergent_input_mutation: {in_cmp_i['reason']}",
                                }
                            elif (
                                isinstance(parity_report.get("input_side_effect_parity"), dict)
                                and parity_report["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
                            ):
                                parity_report["input_side_effect_parity"]["reason"] = f"ok_equivalent_input_mutation_timing_iter_{i}"
                if cap_i:
                    cmp_i = _compare_output_trees(
                        fb_i,
                        fc_i,
                        rtol=eff_rtol,
                        atol=eff_atol,
                        require_dtype_match=True,
                        require_device_match=True,
                        expected_device=dev_obj,
                    )
                    if not _check_output_precision_policy(fb_i, fc_i):
                        repeated_precision_downcast = True
                    timing_parity_checks.append((i, cmp_i))
                del fb_i, fc_i, in_b_i, in_c_i

            # Unconditional final historical-buffer audit covering BOTH fixed timing buffers AND ALL fresh per-call inputs + detached/popped original tensors & containers in O(N)! (Kills R6 P0-01, R7 P1-10, R8 P1-10/P2-11, R10 P1-03/P2-10 & R15 P1-01!)
            _, _, orig_t_b_time, orig_m_b_time = _collect_before_identity_maps(snap_b_time)
            _, _, orig_t_c_time, orig_m_c_time = _collect_before_identity_maps(snap_c_time)
            _final_st_hashes_b: dict[tuple[Any, ...], tuple[int, str]] = {}
            _final_clean_b: set[tuple[int, int]] = set()
            _b_time_clean = not _input_mutated(
                snap_b_time, (pos_b_time, kw_b_time), _checked_st_hashes=_final_st_hashes_b, _verified_clean_subtrees=_final_clean_b
            )
            if _b_time_clean:
                for _bs_m, _om_m in orig_m_b_time.values():
                    _final_clean_b.add((id(_bs_m), id(_om_m)))
            if (
                (not _b_time_clean)
                or any(_tensor_snapshot_mutated(bs, ot, check_real_identity=True, _checked_st_hashes=_final_st_hashes_b) for bs, ot in orig_t_b_time.values())
                or any(
                    (id(bs), id(om)) not in _final_clean_b
                    and _input_mutated(bs, om, check_real_identity=True, _is_root=False, _checked_st_hashes=_final_st_hashes_b, _verified_clean_subtrees=_final_clean_b)
                    for bs, om in orig_m_b_time.values()
                )
            ):
                timing_phase_mutation_detected = True
                parity_report["baseline_mutates_input"] = True
            _final_st_hashes_c: dict[tuple[Any, ...], tuple[int, str]] = {}
            _final_clean_c: set[tuple[int, int]] = set()
            _c_time_clean = not _input_mutated(
                snap_c_time, (pos_c_time, kw_c_time), _checked_st_hashes=_final_st_hashes_c, _verified_clean_subtrees=_final_clean_c
            )
            if _c_time_clean:
                for _bs_m, _om_m in orig_m_c_time.values():
                    _final_clean_c.add((id(_bs_m), id(_om_m)))
            if (
                (not _c_time_clean)
                or any(_tensor_snapshot_mutated(bs, ot, check_real_identity=True, _checked_st_hashes=_final_st_hashes_c) for bs, ot in orig_t_c_time.values())
                or any(
                    (id(bs), id(om)) not in _final_clean_c
                    and _input_mutated(bs, om, check_real_identity=True, _is_root=False, _checked_st_hashes=_final_st_hashes_c, _verified_clean_subtrees=_final_clean_c)
                    for bs, om in orig_m_c_time.values()
                )
            ):
                timing_phase_mutation_detected = True
                parity_report["candidate_mutates_input"] = True
            hist_b_statuses = [_history_entry_status(he) for he in retained_b_history]
            hist_c_statuses = [_history_entry_status(he) for he in retained_c_history]
            hist_b_mut = any(st == "mutated" for st in hist_b_statuses)
            hist_c_mut = any(st == "mutated" for st in hist_c_statuses)
            history_audit_complete = not (
                any(st == "unverified" for st in hist_b_statuses)
                or any(st == "unverified" for st in hist_c_statuses)
            )
            if hist_b_mut or hist_c_mut:
                delayed_mutation_detected = True
                if hist_b_mut:
                    parity_report["baseline_mutates_input"] = True
                if hist_c_mut:
                    parity_report["candidate_mutates_input"] = True
                if hist_b_mut != hist_c_mut:
                    side_eff_ok = False
                    parity_report["input_side_effect_parity"] = {
                        "passed": False,
                        "baseline_mutates_input": bool(parity_report["baseline_mutates_input"]),
                        "candidate_mutates_input": bool(parity_report["candidate_mutates_input"]),
                        "reason": f"historical_input_mutated_by_subsequent_call(baseline={hist_b_mut}, candidate={hist_c_mut})",
                    }
                elif side_eff_ok:
                    if len(retained_b_history) != len(retained_c_history):
                        side_eff_ok = False
                        parity_report["input_side_effect_parity"] = {
                            "passed": False,
                            "baseline_mutates_input": True,
                            "candidate_mutates_input": True,
                            "reason": "historical_input_count_mismatch",
                        }
                    else:
                        for h_idx, (he_b, he_c) in enumerate(zip(retained_b_history, retained_c_history)):
                            hb_m = _history_entry_mutated(he_b)
                            hc_m = _history_entry_mutated(he_c)
                            if hb_m or hc_m:
                                if hb_m != hc_m:
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        "passed": False,
                                        "baseline_mutates_input": True,
                                        "candidate_mutates_input": True,
                                        "reason": f"historical_input_{h_idx}_asymmetric_delayed_mutation(baseline={hb_m}, candidate={hc_m})",
                                    }
                                    break
                                if he_b.get("compact") or he_c.get("compact"):
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        "passed": False,
                                        "baseline_mutates_input": True,
                                        "candidate_mutates_input": True,
                                        "reason": f"historical_input_{h_idx}_delayed_mutation_under_compact_audit",
                                    }
                                    break
                                h_se = _check_input_side_effect_parity(
                                    hb_m, hc_m, he_b["tree_snap"], he_b["tree_obj"], he_c["tree_snap"], he_c["tree_obj"]
                                )
                                if not h_se["passed"]:
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        **h_se,
                                        "reason": f"historical_input_{h_idx}_{h_se['reason']}",
                                    }
                                    break
                                # Also compare ALL detached/original tensors from that call (kills R8 P1-10!)
                                orig_b_list = he_b["orig_tensor_snaps"]
                                orig_c_list = he_c["orig_tensor_snaps"]
                                if len(orig_b_list) != len(orig_c_list):
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        "passed": False,
                                        "baseline_mutates_input": True,
                                        "candidate_mutates_input": True,
                                        "reason": f"historical_input_{h_idx}_detached_tensor_count_mismatch",
                                    }
                                    break
                                det_div = False
                                mut_b_ots: list[Any] = []
                                mut_c_ots: list[Any] = []
                                for (aid_b, ts_b, ot_b), (aid_c, ts_c, ot_c) in zip(orig_b_list, orig_c_list):
                                    mb_o = _tensor_snapshot_mutated(ts_b, ot_b, check_real_identity=True)
                                    mc_o = _tensor_snapshot_mutated(ts_c, ot_c, check_real_identity=True)
                                    if aid_b != aid_c or mb_o != mc_o:
                                        det_div = True
                                        break
                                    if mb_o:
                                        mut_b_ots.append(ot_b)
                                        mut_c_ots.append(ot_c)
                                if (not det_div) and mut_b_ots:
                                    cmp_det = _compare_output_trees(
                                        _freeze_to_cpu(tuple(mut_b_ots)),
                                        _freeze_to_cpu(tuple(mut_c_ots)),
                                        rtol=eff_rtol,
                                        atol=eff_atol,
                                        require_dtype_match=True,
                                        require_device_match=True,
                                        expected_device=dev_obj,
                                    )
                                    if not cmp_det["passed"]:
                                        det_div = True
                                if det_div:
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        "passed": False,
                                        "baseline_mutates_input": True,
                                        "candidate_mutates_input": True,
                                        "reason": f"historical_input_{h_idx}_divergent_detached_tensor_mutation",
                                    }
                                    break
                                # Also compare ALL popped/original mutable containers & leaves from that call (kills R10 P1-03!)
                                orig_mb_list = he_b.get("orig_mutable_snaps", [])
                                orig_mc_list = he_c.get("orig_mutable_snaps", [])
                                if len(orig_mb_list) != len(orig_mc_list):
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        "passed": False,
                                        "baseline_mutates_input": True,
                                        "candidate_mutates_input": True,
                                        "reason": f"historical_input_{h_idx}_detached_mutable_count_mismatch",
                                    }
                                    break
                                mut_div = False
                                for (aid_mb, ms_b, om_b), (aid_mc, ms_c, om_c) in zip(orig_mb_list, orig_mc_list):
                                    if aid_mb != aid_mc:
                                        mut_div = True
                                        break
                                    if ms_b is None and ms_c is None:
                                        continue
                                    m_b_chg = bool(ms_b is not None and _input_mutated(ms_b, om_b, check_real_identity=True, _is_root=False))
                                    m_c_chg = bool(ms_c is not None and _input_mutated(ms_c, om_c, check_real_identity=True, _is_root=False))
                                    if m_b_chg != m_c_chg:
                                        mut_div = True
                                        break
                                    if m_b_chg:
                                        cmp_m = _compare_output_trees(
                                            _freeze_to_cpu(om_b),
                                            _freeze_to_cpu(om_c),
                                            rtol=eff_rtol,
                                            atol=eff_atol,
                                            require_dtype_match=True,
                                            require_device_match=True,
                                            expected_device=dev_obj,
                                        )
                                        if not cmp_m["passed"]:
                                            mut_div = True
                                            break
                                if mut_div:
                                    side_eff_ok = False
                                    parity_report["input_side_effect_parity"] = {
                                        "passed": False,
                                        "baseline_mutates_input": True,
                                        "candidate_mutates_input": True,
                                        "reason": f"historical_input_{h_idx}_divergent_detached_mutable_mutation",
                                    }
                                    break
            retained_b_history.clear()
            retained_c_history.clear()
            history_budget_state["retained_refs"].clear()
            history_budget_state["retained_snaps"].clear()
            history_budget_state["pinned_storages"].clear()
            del snap_b_time, snap_c_time, snap_template, retained_b_history, retained_c_history, orig_t_b_time, orig_t_c_time, orig_m_b_time, orig_m_c_time

    # Keep `delayed_mutation_detected` (historical input mutated later) distinct from `timing_phase_mutation_detected` (current timing input mutated; kills R10 P2-10!)
    # Sync side-effect parity flags if delayed/post-warmup mutation flipped one side's mutates_input flag
    if parity_report["baseline_mutates_input"] != parity_report["candidate_mutates_input"]:
        side_eff_ok = False
        parity_report["input_side_effect_parity"] = {
            "passed": False,
            "baseline_mutates_input": bool(parity_report["baseline_mutates_input"]),
            "candidate_mutates_input": bool(parity_report["candidate_mutates_input"]),
            "reason": (
                f"asymmetric_input_mutation(baseline={parity_report['baseline_mutates_input']}, "
                f"candidate={parity_report['candidate_mutates_input']})"
            ),
        }
    elif isinstance(parity_report.get("input_side_effect_parity"), dict):
        parity_report["input_side_effect_parity"]["baseline_mutates_input"] = bool(parity_report["baseline_mutates_input"])
        parity_report["input_side_effect_parity"]["candidate_mutates_input"] = bool(parity_report["candidate_mutates_input"])
        if (
            parity_report["baseline_mutates_input"]
            and parity_report["candidate_mutates_input"]
            and parity_report["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
        ):
            parity_report["input_side_effect_parity"]["reason"] = "ok_matching_input_mutation_detected_later"

    if check_parity_b and repeated_precision_downcast and fp32_status in ("SKIPPED_HIGHER_PRECISION_FP64", "IDENTICAL_TO_SAME_DTYPE", "PASSED"):
        fp32_status = "INTERNAL_DOWNCAST_UNVERIFIED"
        parity_report["fp32_reference"] = {
            "status": fp32_status,
            "passed": None,
            "output_precision_verified": False,
            "reason": "Post-warmup or timing output leaf downcast below required workload precision.",
        }
        if not isinstance(parity_report.get("baseline_low_vs_fp32"), dict):
            parity_report["baseline_low_vs_fp32"] = None

    # Aggregate actual timing-loop output parity evidence
    timing_parity_ok = True
    if check_parity_b:
        if not timing_parity_checks:
            timing_parity_ok = False
            parity_report["timing_output_parity"] = {
                "passed": False,
                "reason": "no_timing_outputs_verified",
                "n_iters_checked": 0,
                "n_iters_total": iters,
                "checked_indices": [],
                "coverage": "none",
                "n_tensors": 0,
                "min_n_tensors": 0,
                "max_n_tensors": 0,
                "n_elements_compared": 0,
                "n_numeric_non_tensor_leaves": 0,
                "n_non_tensor_leaves": 0,
                "n_metadata_leaves": 0,
                "min_n_metadata_leaves": 0,
                "max_n_metadata_leaves": 0,
                "output_alias_consistent": False,
                "output_storage_alias_consistent": False,
                "first_alias_mismatch_iter": None,
                "first_storage_alias_mismatch_iter": None,
                "max_abs_diff": None,
                "max_rel_diff": None,
                "max_norm_violation": None,
                "has_nan_or_inf": False,
                "diff_overflow": False,
            }
        else:
            first_fail = next(((idx_f, r_f) for idx_f, r_f in timing_parity_checks if not r_f["passed"]), None)
            first_alias_mm = next((idx_a for idx_a, r_a in timing_parity_checks if not r_a.get("output_alias_consistent", True)), None)
            first_st_alias_mm = next((idx_a for idx_a, r_a in timing_parity_checks if not r_a.get("output_storage_alias_consistent", True)), None)
            timing_parity_ok = (first_fail is None) and (first_alias_mm is None) and (first_st_alias_mm is None)
            any_nan = any(r["has_nan_or_inf"] for _, r in timing_parity_checks)
            any_ovf = any(r["diff_overflow"] for _, r in timing_parity_checks)
            any_nv_none = any(r.get("max_norm_violation") is None for _, r in timing_parity_checks)
            max_abs_vals = [r["max_abs_diff"] for _, r in timing_parity_checks if r.get("max_abs_diff") is not None]
            max_rel_vals = [r["max_rel_diff"] for _, r in timing_parity_checks if r.get("max_rel_diff") is not None]
            max_nv_vals = [r["max_norm_violation"] for _, r in timing_parity_checks if r.get("max_norm_violation") is not None]
            min_ev_rec = min((r for _, r in timing_parity_checks), key=lambda r: r["n_elements_compared"] + r["n_numeric_non_tensor_leaves"])
            parity_report["timing_output_parity"] = {
                "passed": timing_parity_ok,
                "reason": (
                    "ok"
                    if timing_parity_ok
                    else (
                        f"iter_{first_fail[0]}: {first_fail[1]['reason']}"
                        if first_fail is not None
                        else "inconsistent_output_aliasing"
                    )
                ),
                "n_iters_checked": len(timing_parity_checks),
                "n_iters_total": iters,
                "checked_indices": [idx_c for idx_c, _ in timing_parity_checks],
                "coverage": "full" if len(timing_parity_checks) == iters else "sampled",
                "n_tensors": min_ev_rec["n_tensors"],
                "min_n_tensors": min(r["n_tensors"] for _, r in timing_parity_checks),
                "max_n_tensors": max(r["n_tensors"] for _, r in timing_parity_checks),
                "n_elements_compared": min_ev_rec["n_elements_compared"],
                "n_numeric_non_tensor_leaves": min_ev_rec["n_numeric_non_tensor_leaves"],
                "n_non_tensor_leaves": min_ev_rec["n_numeric_non_tensor_leaves"],
                "n_metadata_leaves": min_ev_rec["n_metadata_leaves"],
                "min_n_metadata_leaves": min(r["n_metadata_leaves"] for _, r in timing_parity_checks),
                "max_n_metadata_leaves": max(r["n_metadata_leaves"] for _, r in timing_parity_checks),
                "output_alias_consistent": bool(first_alias_mm is None),
                "first_alias_mismatch_iter": first_alias_mm,
                "output_storage_alias_consistent": bool(first_st_alias_mm is None),
                "first_storage_alias_mismatch_iter": first_st_alias_mm,
                "max_abs_diff": max(max_abs_vals) if (max_abs_vals and not (any_nan or any_ovf)) else None,
                "max_rel_diff": max(max_rel_vals) if (max_rel_vals and not (any_nan or any_ovf)) else None,
                "max_norm_violation": max(max_nv_vals) if (max_nv_vals and not (any_nan or any_ovf or any_nv_none)) else None,
                "has_nan_or_inf": any_nan,
                "diff_overflow": any_ovf,
            }

    # Finalize parity status (explicitly surface baseline_low_vs_fp32 drift — NEVER clean PASSED/MEASURED! Kills R7 P1-08)
    base_low_f32_rec = parity_report.get("baseline_low_vs_fp32")
    base_low_f32_failed = bool(
        isinstance(base_low_f32_rec, dict) and base_low_f32_rec.get("passed") is False
    )
    parity_report["baseline_fp32_drift"] = base_low_f32_failed
    if check_parity_b:
        same_ok = bool((parity_report["same_dtype"] or {}).get("passed"))
        if not same_ok or not post_warmup_ok or not timing_parity_ok or not side_eff_ok or fp32_status in ("FAILED", "ERROR"):
            parity_report["passed"] = False
            parity_report["status"] = "FAILED"
        elif fp32_status in ("UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED"):
            parity_report["passed"] = True
            parity_report["status"] = "PASSED_SAME_DTYPE_ONLY"
        elif base_low_f32_failed:
            parity_report["passed"] = True
            parity_report["status"] = "PASSED_BASELINE_FP32_DRIFT"
        else:
            parity_report["passed"] = True
            parity_report["status"] = "PASSED"

    summary_overflow = False
    try:
        base_stats = _summarize_samples(base_samples)
        cand_stats = _summarize_samples(cand_samples)
    except ArithmeticError:
        summary_overflow = True
        base_stats = {"n": len(base_samples), "min_us": None, "median_us": None, "median_us_raw": None, "mean_us": None, "mean_us_raw": None, "std_us": None, "p95_us": None, "worst_us": None}
        cand_stats = {"n": len(cand_samples), "min_us": None, "median_us": None, "median_us_raw": None, "mean_us": None, "mean_us_raw": None, "std_us": None, "p95_us": None, "worst_us": None}
    paired, obs_reg_frac, reg_ci_frac = _paired_bootstrap_stats_with_exact(
        base_samples,
        cand_samples,
        n_resamples=_OFFICIAL_BOOTSTRAP_RESAMPLES,
        rng_seed=_OFFICIAL_BOOTSTRAP_SEED,
    )
    if summary_overflow:
        paired["timing_valid"] = False
        paired["reason"] = "sample_summary_arithmetic_overflow"

    side_stream_escaped = (side_stream_escape_hits >= 2 or side_stream_severe_hits >= 1) if allow_shared_gpu else (side_stream_escape_hits >= 1)
    rng_isolation_intact = not (
        rng_tracker.get("cuda_lazy_init_crossed")
        or rng_tracker.get("cuda_rng_restore_failed")
        or rng_tracker.get("mps_rng_capture_failed")
        or rng_tracker.get("mps_rng_restore_failed")
        or rng_tracker.get("rng_restore_failed")
    )
    if cross_device_escape_detected:
        paired["timing_valid"] = False
        paired["reason"] = "cross_device_async_work_or_output_escaped_target_device"
    elif not cross_device_audit_complete:
        paired["timing_valid"] = False
        paired["reason"] = "cross_device_audit_probe_failed_or_incomplete"
    elif side_stream_escaped:
        paired["timing_valid"] = False
        paired["reason"] = "side_stream_work_escaped_timed_stream"
    elif delayed_mutation_detected:
        paired["timing_valid"] = False
        paired["reason"] = "delayed_historical_input_mutation_detected"
    elif timing_phase_mutation_detected:
        paired["timing_valid"] = False
        paired["reason"] = "current_input_mutation_detected_during_timing"
    elif not history_audit_complete:
        paired["timing_valid"] = False
        paired["reason"] = "compact_history_audit_unverified_storage_or_container_lifecycle"
    elif not rng_isolation_intact:
        paired["timing_valid"] = False
        paired["reason"] = "rng_isolation_boundary_crossed_or_restore_failed"

    # 4. Orthogonal Decisions via shared pure `_evaluate_bench_decision` on exact rational regression & unrounded CI (incl. producer workload binding! Kills R12 P1-13!)
    timing_valid = bool(paired["timing_valid"])
    parity_status = parity_report["status"]
    parity_ok = (not check_parity_b) or (parity_report["passed"] is True)
    ab_ba_balanced = bool(paired.get("ab_ba_balanced", False))
    producer_workload_bound = bool(
        workload_identity.get("baseline_identity_kind") in _BOUND_MODULE_IDENTITY_KINDS
        and workload_identity.get("baseline_param_digest") is not None
        and workload_identity.get("candidate_identity_kind") in _BOUND_MODULE_IDENTITY_KINDS
        and workload_identity.get("candidate_structure_digest") is not None
    )

    dec = _evaluate_bench_decision(
        check_parity=check_parity_b,
        parity_ok=parity_ok,
        parity_status=parity_status,
        timing_valid=timing_valid,
        iters=iters,
        ab_ba_balanced=ab_ba_balanced,
        n_balanced_blocks=int(paired.get("n_balanced_blocks", iters // 2)),
        target_isolation=target_isolation,
        max_regression_pct=max_reg_f,
        regression_pct_raw=paired.get("regression_pct_raw"),
        speedup_ci95_x_raw=paired.get("speedup_ci95_x_raw"),
        regression_ci95_pct_raw=paired.get("regression_ci95_pct_raw"),
        conflicting_metrics=bool(paired.get("conflicting_metrics", False)),
        sign_test_p=paired.get("block_sign_test_p"),
        sign_pos=int(paired.get("block_sign_pos", 0)),
        sign_neg=int(paired.get("block_sign_neg", 0)),
        regression_pct_frac=obs_reg_frac,
        regression_ci95_frac=reg_ci_frac,
        workload_bound=producer_workload_bound,
    )
    paired["statistically_distinguishable"] = dec["statistically_distinguishable"]
    reg_gate_3state = dec["regression_gate_status"]
    point_reg_ok = dec["point_estimate_regression_ok"]
    confidence_reg_ok = dec["confidence_regression_ok"]
    perf_verdict = dec["performance_verdict"]
    top_verdict = dec["verdict"]
    evidence_tier = dec["evidence_tier"]
    speedup_valid = dec["speedup_valid"]
    point_gate_passed = dec["point_gate_passed"]
    confidence_gate_passed = dec["confidence_gate_passed"]
    gate_passed = dec["gate_passed"]

    return _sanitize_json(
        {
            "ok": True,
            "schema_version": _BENCH_SCHEMA_VERSION,
            "label_baseline": label_baseline,
            "label_candidate": label_candidate,
            "workload_identity": workload_identity,
            "target_isolation": target_isolation,
            "verdict": top_verdict,
            "performance_verdict": perf_verdict,
            "parity_status": parity_status,
            "regression_gate_status": reg_gate_3state,
            "point_gate_passed": point_gate_passed,
            "confidence_gate_passed": confidence_gate_passed,
            "gate_passed": gate_passed,
            "parity_passed": parity_report["passed"],
            "speedup_valid": speedup_valid,
            "evidence_tier": evidence_tier,
            "environment": {
                "backend": str(dev_obj),
                "device_name": dev_name,
                "torch_version": torch.__version__,
                "cuda_version": getattr(torch.version, "cuda", None),
                "dtype": str(dtype),
                "dtype_canonical": dk,
                "torch_dtype": str(tdt),
                "eval_mode": eval_mode_b,
                "allow_shared_gpu": allow_shared_b,
                "idle_gate": idle_msg,
                "idle_gate_status": idle_gate_status,
                "idle_gate_device_index": idle_gate_device_index,
                "timing_boundary_contract": "single_device_current_stream_with_heuristic_post_event_drain_audit",
                "drain_audit_is_heuristic": True,
                "rng_isolation_intact": rng_isolation_intact,
                "cuda_lazy_init_crossed": bool(rng_tracker.get("cuda_lazy_init_crossed", False)),
                "cuda_rng_restore_failed": bool(rng_tracker.get("cuda_rng_restore_failed", False)),
                "mps_rng_capture_failed": bool(rng_tracker.get("mps_rng_capture_failed", False)),
                "mps_rng_restore_failed": bool(rng_tracker.get("mps_rng_restore_failed", False)),
                "rng_restore_failed": bool(rng_tracker.get("rng_restore_failed", False)),
                "l2_cache_bytes_hw": l2_bytes_hw,
                "l2_flush_enabled": bool(l2_flush_bytes > 0),
                "cache_perturbation_status": l2_note,
                "l2_flush_bytes": l2_flush_bytes,
                "l2_coverage_ratio_vs_hw": round(l2_flush_bytes / float(l2_bytes_hw), 2) if (l2_bytes_hw and l2_flush_bytes > 0) else None,
                "side_stream_escape_detected": side_stream_escaped,
                "cross_device_escape_detected": cross_device_escape_detected,
                "cross_device_audit_complete": cross_device_audit_complete,
                "post_warmup_mutation_detected": post_warmup_mutation_detected,
                "timing_phase_mutation_detected": timing_phase_mutation_detected,
                "delayed_mutation_detected": delayed_mutation_detected,
                "history_audit_complete": history_audit_complete,
                "history_audit_mode": (
                    "hybrid_strong_then_compact"
                    if (history_used_strong and history_used_compact)
                    else ("compact_weakref_sha256" if (history_used_compact or use_compact_history) else "full_strong_snapshot")
                ),
                "interleaved_ab_ba": True,
                "ab_ba_balanced": ab_ba_balanced,
                "ab_pairs": ab_count,
                "ba_pairs": ba_count,
                "warmup": warmup,
                "iters": iters,
                "min_inference_iters": MIN_INFERENCE_ITERS,
                "min_inference_blocks": MIN_INFERENCE_BLOCKS,
                "seed": seed,
            },
            "parity": parity_report,
            "raw_samples_us": {
                "baseline": list(base_samples),
                "candidate": list(cand_samples),
            },
            "baseline_us": base_stats,
            "candidate_us": cand_stats,
            "paired_comparison": {
                **paired,
                "primary_estimand": "median_speedup_ratio(median_base/median_cand)",
                "delta_median_pct": paired.get("regression_pct"),
                "max_regression_pct": max_reg_f,
                "point_estimate_regression_ok": point_reg_ok,
                "confidence_regression_ok": confidence_reg_ok,
                "direction": "lower_is_better",
            },
        }
    )


def _finite_num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _finite_nonneg_num(v: Any) -> float | None:
    f = _finite_num(v)
    return f if (f is not None and f >= 0.0) else None


def _safe_parse_bounded_int(s: str, *, max_digits: int = 10) -> int | None:
    """Parse a non-negative ASCII decimal integer with bounded digit count so huge digit strings never raise `ValueError` (kills R13 P2-05!)."""
    if not isinstance(s, str) or not s or len(s) > max_digits or not s.isascii() or not s.isdigit():
        return None
    return int(s)


def _finite_pos_num(v: Any) -> float | None:
    f = _finite_num(v)
    return f if (f is not None and f > 0.0) else None


def _validate_leaf_parity_record(
    rec: Any,
    *,
    name: str,
    rtol: float | None = None,
    atol: float | None = None,
    is_aggregated: bool = False,
) -> tuple[bool, bool, str]:
    """Validate a single-call or aggregated leaf comparison dict (including tensor/metadata leaf counts, non-negative finite diff bounds & tolerance consistency; kills R6 P2-05, R7 P1-12 & R12 P2-09!)."""
    if not isinstance(rec, dict):
        return False, False, f"missing_{name}_record"
    passed = rec.get("passed")
    has_nan = rec.get("has_nan_or_inf")
    diff_ovf = rec.get("diff_overflow")
    n_el = rec.get("n_elements_compared")
    n_num = rec.get("n_numeric_non_tensor_leaves")
    if not isinstance(passed, bool):
        return False, False, f"invalid_{name}_passed_flag"
    if not isinstance(has_nan, bool) or not isinstance(diff_ovf, bool):
        return False, False, f"missing_{name}_nan_or_overflow_flags"
    if isinstance(n_el, bool) or not isinstance(n_el, int) or n_el < 0:
        return False, False, f"invalid_{name}_n_elements_compared"
    if isinstance(n_num, bool) or not isinstance(n_num, int) or n_num < 0:
        return False, False, f"invalid_{name}_n_numeric_non_tensor_leaves"
    # Distinguish single-call vs aggregated schema and enforce non-negative int leaf counts, exact `n_non_tensor_leaves == n_numeric_non_tensor_leaves`, & element/tensor consistency (kills R12 P2-09 & R13 P2-04/P2-06!)
    if not is_aggregated:
        n_tens = rec.get("n_tensors")
        n_meta = rec.get("n_metadata_leaves")
        if isinstance(n_tens, bool) or not isinstance(n_tens, int) or n_tens < 0:
            return False, False, f"invalid_{name}_n_tensors"
        if isinstance(n_meta, bool) or not isinstance(n_meta, int) or n_meta < 0:
            return False, False, f"invalid_{name}_n_metadata_leaves"
        if n_tens == 0 and n_el > 0:
            return False, False, f"contradictory_{name}_elements_compared_with_zero_tensors"
        if "n_non_tensor_leaves" not in rec:
            return False, False, f"missing_{name}_n_non_tensor_leaves"
        n_nt = rec["n_non_tensor_leaves"]
        if isinstance(n_nt, bool) or not isinstance(n_nt, int) or n_nt != n_num:
            return False, False, f"invalid_or_mismatched_{name}_n_non_tensor_leaves"
        if "unique_tensor_pairs_compared" not in rec:
            return False, False, f"missing_{name}_unique_tensor_pairs_compared"
        utp = rec["unique_tensor_pairs_compared"]
        if isinstance(utp, bool) or not isinstance(utp, int) or utp < 0 or utp > n_tens or (n_tens > 0 and utp < 1) or (n_tens == 0 and utp != 0):
            return False, False, f"invalid_{name}_unique_tensor_pairs_compared"
        if "output_alias_consistent" not in rec or not isinstance(rec["output_alias_consistent"], bool):
            return False, False, f"missing_or_invalid_{name}_output_alias_consistent"
        if "output_storage_alias_consistent" not in rec or not isinstance(rec["output_storage_alias_consistent"], bool):
            return False, False, f"missing_or_invalid_{name}_output_storage_alias_consistent"
        if passed and ((not rec["output_alias_consistent"]) or (not rec["output_storage_alias_consistent"])):
            return False, False, f"contradictory_{name}_passed_with_inconsistent_output_aliasing"
    else:
        for req_ck in ("n_tensors", "n_metadata_leaves"):
            if req_ck not in rec:
                return False, False, f"missing_{name}_{req_ck}"
            ov = rec[req_ck]
            if isinstance(ov, bool) or not isinstance(ov, int) or ov < 0:
                return False, False, f"invalid_{name}_{req_ck}"
            if req_ck == "n_tensors" and ov == 0 and n_el > 0:
                return False, False, f"contradictory_{name}_elements_compared_with_zero_tensors"
        for b_lo, b_mid, b_hi in (
            ("min_n_tensors", "n_tensors", "max_n_tensors"),
            ("min_n_metadata_leaves", "n_metadata_leaves", "max_n_metadata_leaves"),
        ):
            if b_lo not in rec or b_hi not in rec:
                return False, False, f"missing_{name}_{b_lo}_or_{b_hi}"
            v_lo, v_mid, v_hi = rec[b_lo], rec[b_mid], rec[b_hi]
            if (
                isinstance(v_lo, bool) or not isinstance(v_lo, int) or v_lo < 0
                or isinstance(v_hi, bool) or not isinstance(v_hi, int) or v_hi < 0
                or not (v_lo <= v_mid <= v_hi)
            ):
                return False, False, f"invalid_{name}_{b_lo}_or_{b_hi}"
        if "output_alias_consistent" not in rec or not isinstance(rec["output_alias_consistent"], bool):
            return False, False, f"missing_or_invalid_{name}_output_alias_consistent"
        if "output_storage_alias_consistent" not in rec or not isinstance(rec["output_storage_alias_consistent"], bool):
            return False, False, f"missing_or_invalid_{name}_output_storage_alias_consistent"
        if passed and ((not rec["output_alias_consistent"]) or (not rec["output_storage_alias_consistent"])):
            return False, False, f"contradictory_{name}_passed_with_inconsistent_output_aliasing"
        n_chk_i = rec.get("n_iters_checked")
        for flag_k, iter_k in (
            ("output_alias_consistent", "first_alias_mismatch_iter"),
            ("output_storage_alias_consistent", "first_storage_alias_mismatch_iter"),
        ):
            if iter_k not in rec:
                return False, False, f"missing_{name}_{iter_k}"
            iv_m = rec[iter_k]
            if rec[flag_k] is True or (isinstance(n_chk_i, int) and not isinstance(n_chk_i, bool) and n_chk_i == 0):
                if iv_m is not None:
                    return False, False, f"contradictory_{name}_{iter_k}_non_null"
            else:
                if (
                    isinstance(iv_m, bool)
                    or not isinstance(iv_m, int)
                    or iv_m < 0
                    or (isinstance(n_chk_i, int) and not isinstance(n_chk_i, bool) and iv_m >= n_chk_i)
                ):
                    return False, False, f"invalid_{name}_{iter_k}({iv_m!r})"
        if "n_non_tensor_leaves" not in rec:
            return False, False, f"missing_{name}_n_non_tensor_leaves"
        n_nt = rec["n_non_tensor_leaves"]
        if isinstance(n_nt, bool) or not isinstance(n_nt, int) or n_nt != n_num:
            return False, False, f"invalid_or_mismatched_{name}_n_non_tensor_leaves"
    abs_f: float | None = None
    rel_f: float | None = None
    for dk_m in ("max_abs_diff", "max_rel_diff"):
        dv = rec.get(dk_m)
        if has_nan or diff_ovf:
            if dv is not None:
                return False, False, f"contradictory_{name}_{dk_m}_non_null_on_nan_or_overflow"
        elif passed is True:
            # Passed non-overflow records MUST supply finite non-negative max_abs_diff & max_rel_diff (kills R6 P2-05!)
            fv = _finite_nonneg_num(dv)
            if dv is None or fv is None:
                return False, False, f"missing_or_invalid_{name}_{dk_m}({dv!r})"
            if dk_m == "max_abs_diff":
                abs_f = fv
            else:
                rel_f = fv
        elif dv is not None:
            fv = _finite_nonneg_num(dv)
            if fv is None:
                return False, False, f"invalid_{name}_{dk_m}({dv!r})"
            if dk_m == "max_abs_diff":
                abs_f = fv
            else:
                rel_f = fv

    mnv = rec.get("max_norm_violation")
    if has_nan or diff_ovf:
        if mnv is not None:
            return False, False, f"contradictory_{name}_max_norm_violation_non_null_on_nan_or_overflow"
    elif passed is True:
        mnv_f = _finite_nonneg_num(mnv)
        if mnv is None or mnv_f is None:
            return False, False, f"missing_or_invalid_{name}_max_norm_violation({mnv!r})"
        if mnv_f > 1.0:
            return False, False, f"contradictory_{name}_max_norm_violation_exceeds_one({mnv_f!r})"
        # Mathematical zero-error & tolerance consistency bounds (kills R8 P1-14 & R15 P1-13!)
        if abs_f is not None and abs_f == 0.0:
            if (rel_f is not None and rel_f > 0.0) or mnv_f > 0.0:
                return False, False, f"contradictory_{name}_zero_abs_diff_with_nonzero_rel_or_norm_violation({rel_f!r},{mnv_f!r})"
        if abs_f is not None and abs_f > 0.0:
            if (rel_f is not None and rel_f == 0.0) and mnv_f == 0.0:
                return False, False, f"contradictory_{name}_nonzero_abs_diff_with_zero_rel_and_norm_violation({abs_f!r})"
            if rel_f is not None and rel_f == 0.0 and abs_f >= 1e-15:
                return False, False, f"contradictory_{name}_nonzero_abs_diff_with_zero_rel_diff({abs_f!r})"
            if (
                mnv_f == 0.0
                and rtol is not None
                and atol is not None
                and math.isfinite(atol + rtol * sys.float_info.max)
                and (abs_f / max(atol + rtol * sys.float_info.max, 1e-308)) >= 1e-300
            ):
                return False, False, f"contradictory_{name}_nonzero_abs_diff_with_zero_norm_violation({abs_f!r})"
        if rtol is not None and atol is not None:
            if rtol == 0.0 and atol == 0.0 and ((abs_f is not None and abs_f > 0.0) or (rel_f is not None and rel_f > 0.0)):
                return False, False, f"contradictory_{name}_nonzero_diff_with_zero_tolerance"
            if rtol == 0.0 and abs_f is not None and abs_f > atol:
                return False, False, f"contradictory_{name}_max_abs_diff_exceeds_atol_with_zero_rtol"
            if rtol == 0.0 and atol > 0.0 and abs_f is not None and abs_f > 0.0:
                exp_nv = abs_f / atol
                if abs(mnv_f - exp_nv) > max(1e-9, 1e-6 * exp_nv):
                    return False, False, f"contradictory_{name}_max_norm_violation_vs_atol({mnv_f!r}_vs_{exp_nv!r})"
            if atol == 0.0 and rtol > 0.0 and rel_f is not None and rel_f > 0.0:
                min_nv = rel_f / rtol
                if (not math.isfinite(min_nv)) or (mnv_f + max(1e-12, 1e-6 * min_nv) < min_nv):
                    return False, False, f"contradictory_{name}_max_norm_violation_below_rel_over_rtol({mnv_f!r}_vs_{min_nv!r})"
            elif (atol + rtol * 1e-12) > 0.0 and rel_f is not None and rel_f > 0.0:
                univ_min_nv = (rel_f * 1e-12) / (atol + rtol * 1e-12)
                if math.isfinite(univ_min_nv) and (mnv_f + max(1e-12, 1e-6 * univ_min_nv) < univ_min_nv):
                    return False, False, f"contradictory_{name}_max_norm_violation_below_universal_rel_bound({mnv_f!r}_vs_{univ_min_nv!r})"
            # Universal joint bounds across `(abs_f, rel_f, mnv_f)` + exact single-element normalized error reconstruction (kills R16 P1-13!)
            if abs_f is not None and rel_f is not None and abs_f > 1e-300:
                max_possible_rel = abs_f / 1e-12
                if math.isfinite(max_possible_rel) and rel_f > max_possible_rel * (1.0 + 1e-6) + 1e-15:
                    return False, False, f"contradictory_{name}_max_rel_diff_exceeds_clamp_bound({rel_f!r}_vs_{max_possible_rel!r})"
                if atol > 0.0:
                    univ_max_nv_abs = abs_f / atol
                    if math.isfinite(univ_max_nv_abs) and mnv_f > univ_max_nv_abs * (1.0 + 1e-6) + 1e-12:
                        return False, False, f"contradictory_{name}_max_norm_violation_exceeds_abs_over_atol({mnv_f!r}_vs_{univ_max_nv_abs!r})"
                    if rtol > 0.0 and rel_f > 0.0:
                        univ_max_nv_rel = max(rel_f / rtol, (rel_f * 1e-12) / atol)
                        if math.isfinite(univ_max_nv_rel) and mnv_f > univ_max_nv_rel * (1.0 + 1e-6) + 1e-12:
                            return False, False, f"contradictory_{name}_max_norm_violation_exceeds_joint_rel_bound({mnv_f!r}_vs_{univ_max_nv_rel!r})"
                eff_n_chk = rec.get("n_iters_checked", 1) if is_aggregated else 1
                if (n_el + n_num) == 1 and eff_n_chk == 1:
                    if rel_f == 0.0:
                        if abs_f >= 1e-10:
                            return False, False, f"contradictory_{name}_single_element_nonzero_abs_with_zero_rel({abs_f!r})"
                    else:
                        clamp_threshold_rel = abs_f / 1e-12
                        if rel_f * (1.0 + 1e-5) < clamp_threshold_rel:
                            r_mag_1 = abs_f / rel_f
                            tol_1 = atol + rtol * r_mag_1
                            if not math.isfinite(tol_1) or tol_1 <= 0.0:
                                return False, False, f"contradictory_{name}_single_element_unverifiable_tolerance"
                            exp_nv_1 = abs_f / tol_1
                            if math.isfinite(exp_nv_1) and abs(mnv_f - exp_nv_1) > max(1e-9, 1e-4 * exp_nv_1):
                                return False, False, f"contradictory_{name}_single_element_norm_violation({mnv_f!r}_vs_{exp_nv_1!r})"
                        else:
                            lo_nv_1 = abs_f / (atol + rtol * 1e-12 * (1.0 + 1e-5)) if (atol + rtol * 1e-12) > 0.0 else 0.0
                            if math.isfinite(lo_nv_1) and (mnv_f + max(1e-12, 1e-4 * lo_nv_1) < lo_nv_1):
                                return False, False, f"contradictory_{name}_single_element_clamped_norm_violation_below({mnv_f!r}_vs_{lo_nv_1!r})"
                            if atol > 0.0:
                                hi_nv_1 = abs_f / atol
                                if math.isfinite(hi_nv_1) and mnv_f > hi_nv_1 * (1.0 + 1e-4) + 1e-9:
                                    return False, False, f"contradictory_{name}_single_element_clamped_norm_violation_above({mnv_f!r}_vs_{hi_nv_1!r})"
    elif mnv is not None:
        if _finite_nonneg_num(mnv) is None:
            return False, False, f"invalid_{name}_max_norm_violation({mnv!r})"

    if passed is True:
        reason_r = rec.get("reason")
        if not isinstance(reason_r, str) or reason_r != "ok":
            return False, False, f"contradictory_{name}_passed_reason({reason_r!r})"
        if has_nan or diff_ovf or (n_el + n_num) <= 0:
            return False, False, f"contradictory_{name}_pass_evidence"
    return True, passed, "ok"


def validate_bench_report(
    bench_rep: Any,
    *,
    expected_device: str | None = None,
    expected_dtype: str | None = None,
    expected_workload: dict[str, Any] | None = None,
    require_workload_binding: bool = False,
    expected_bootstrap_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    expected_bootstrap_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> tuple[bool, str, str]:
    """Fail-closed schema, raw-sample recomputation, consistency, hardware, and workload-identity validator for `benchmark_pair` dicts.

    Re-derives summaries, bootstrap CIs (under the fixed expected bootstrap protocol), exact sign test, parity,
    timing validity, formatter-required fields, and evidence tier strictly from underlying raw paired samples and
    verified records; malformed, contradictory, or forged reports ALWAYS return `(False, "UNMEASURED", reason)` —
    NEVER a `MEASURED*` prefix!
    """
    # Lock official validator strictly to the official producer bootstrap protocol `(2000, 0)` (kills R8 P1-13!)
    if (
        isinstance(expected_bootstrap_resamples, bool)
        or not isinstance(expected_bootstrap_resamples, int)
        or expected_bootstrap_resamples != _OFFICIAL_BOOTSTRAP_RESAMPLES
    ):
        raise ValueError(
            f"validate_bench_report locks expected_bootstrap_resamples={_OFFICIAL_BOOTSTRAP_RESAMPLES}, "
            f"got {expected_bootstrap_resamples!r}"
        )
    if (
        isinstance(expected_bootstrap_seed, bool)
        or not isinstance(expected_bootstrap_seed, int)
        or expected_bootstrap_seed != _OFFICIAL_BOOTSTRAP_SEED
    ):
        raise ValueError(
            f"validate_bench_report locks expected_bootstrap_seed={_OFFICIAL_BOOTSTRAP_SEED}, "
            f"got {expected_bootstrap_seed!r}"
        )

    if not isinstance(bench_rep, dict) or bench_rep.get("ok") is not True:
        return False, "UNMEASURED", "missing_or_failed_bench_report"
    if bench_rep.get("schema_version") != _BENCH_SCHEMA_VERSION:
        return False, "UNMEASURED", f"missing_or_unsupported_schema_version({bench_rep.get('schema_version')!r})"
    if not isinstance(bench_rep.get("label_baseline"), str) or not bench_rep["label_baseline"].strip():
        return False, "UNMEASURED", "missing_or_invalid_label_baseline"
    if not isinstance(bench_rep.get("label_candidate"), str) or not bench_rep["label_candidate"].strip():
        return False, "UNMEASURED", "missing_or_invalid_label_candidate"

    env = bench_rep.get("environment")
    bu = bench_rep.get("baseline_us")
    cu = bench_rep.get("candidate_us")
    pc = bench_rep.get("paired_comparison")
    par = bench_rep.get("parity")
    wi = bench_rep.get("workload_identity")
    raw_s = bench_rep.get("raw_samples_us")
    if not all(isinstance(x, dict) for x in (env, bu, cu, pc, par, wi, raw_s)):
        return False, "UNMEASURED", "incomplete_bench_report_schema_or_missing_raw_samples"

    # Validate formatter-required environment metadata (kills R7 P2-09!)
    env_seed = env.get("seed")
    env_l2_bytes = env.get("l2_flush_bytes")
    env_warmup = env.get("warmup")
    if isinstance(env_seed, bool) or not isinstance(env_seed, int) or env_seed < 0 or env_seed > (2**63 - 1):
        return False, "UNMEASURED", "missing_or_invalid_env_seed"
    if isinstance(env_l2_bytes, bool) or not isinstance(env_l2_bytes, int) or env_l2_bytes < 0:
        return False, "UNMEASURED", "missing_or_invalid_env_l2_flush_bytes"
    if isinstance(env_warmup, bool) or not isinstance(env_warmup, int) or env_warmup < 0:
        return False, "UNMEASURED", "missing_or_invalid_env_warmup"
    if not isinstance(env.get("cache_perturbation_status"), str):
        return False, "UNMEASURED", "missing_or_invalid_env_cache_perturbation_status"
    # Validate protocol boundary, version, and idle-gate metadata (kills R10 P2-06!)
    if not isinstance(env.get("torch_version"), str) or not env["torch_version"].strip():
        return False, "UNMEASURED", "missing_or_invalid_env_torch_version"
    env_cuda_ver = env.get("cuda_version")
    if env_cuda_ver is not None and (not isinstance(env_cuda_ver, str) or not env_cuda_ver.strip()):
        return False, "UNMEASURED", "invalid_env_cuda_version"
    env_idle_gate = env.get("idle_gate")
    if not isinstance(env_idle_gate, str) or not env_idle_gate.strip():
        return False, "UNMEASURED", "missing_or_invalid_env_idle_gate"
    if env.get("timing_boundary_contract") != "single_device_current_stream_with_heuristic_post_event_drain_audit":
        return False, "UNMEASURED", f"invalid_env_timing_boundary_contract({env.get('timing_boundary_contract')!r})"
    if env.get("drain_audit_is_heuristic") is not True:
        return False, "UNMEASURED", "invalid_env_drain_audit_is_heuristic"
    if env.get("history_audit_mode") not in ("full_strong_snapshot", "compact_weakref_sha256", "hybrid_strong_then_compact"):
        return False, "UNMEASURED", f"missing_or_invalid_env_history_audit_mode({env.get('history_audit_mode')!r})"
    # Lock producer-declared inference sample thresholds (kills R12 P2-05!)
    env_min_iters = env.get("min_inference_iters")
    env_min_blocks = env.get("min_inference_blocks")
    if isinstance(env_min_iters, bool) or not isinstance(env_min_iters, int) or env_min_iters != MIN_INFERENCE_ITERS:
        return False, "UNMEASURED", f"missing_or_invalid_env_min_inference_iters({env_min_iters!r})"
    if isinstance(env_min_blocks, bool) or not isinstance(env_min_blocks, int) or env_min_blocks != MIN_INFERENCE_BLOCKS:
        return False, "UNMEASURED", f"missing_or_invalid_env_min_inference_blocks({env_min_blocks!r})"

    # Required environment fields, backend/device consistency, & internal consistency with workload_identity
    dev_name = env.get("device_name")
    env_backend = env.get("backend")
    env_dtype = env.get("dtype")
    env_dk = env.get("dtype_canonical")
    env_tdt = env.get("torch_dtype")
    env_eval = env.get("eval_mode")
    if not isinstance(dev_name, str) or not dev_name.strip():
        return False, "UNMEASURED", "missing_device_name"
    if not isinstance(env_backend, str) or not env_backend.strip():
        return False, "UNMEASURED", "missing_backend"
    b_low = env_backend.strip().lower()
    d_low = dev_name.strip().lower()
    if not _VALID_BACKEND_RE.match(b_low):
        return False, "UNMEASURED", f"invalid_backend_syntax({env_backend!r})"
    if b_low in ("cpu", "cpu:0") and d_low not in ("cpu", "cpu:0"):
        return False, "UNMEASURED", f"inconsistent_cpu_backend_vs_device_name({env_backend!r} vs {dev_name!r})"
    env_allow_shared = env.get("allow_shared_gpu")
    if not isinstance(env_allow_shared, bool):
        return False, "UNMEASURED", "missing_or_invalid_env_allow_shared_gpu"
    env_idle_status = env.get("idle_gate_status")
    env_idle_dev_idx = env.get("idle_gate_device_index")
    if b_low.startswith("cuda"):
        expected_cuda_idx = _safe_parse_bounded_int(b_low.split(":", 1)[1]) if ":" in b_low else 0
        if expected_cuda_idx is None:
            return False, "UNMEASURED", f"invalid_cuda_backend_device_index({env_backend!r})"
        norm_cuda_dev = _normalize_gpu_model_tokens(dev_name)
        if norm_cuda_dev is None or norm_cuda_dev in (("cpu",), ("mps",)):
            return False, "UNMEASURED", f"inconsistent_or_non_model_cuda_device_name({env_backend!r} vs {dev_name!r})"
        if not isinstance(env_cuda_ver, str) or not env_cuda_ver.strip():
            return False, "UNMEASURED", "missing_env_cuda_version_for_cuda_backend"
        # Strict CUDA idle gate grammar, device index match, threshold bounds, and structured status lock (kills R11 P2-06, R12 P2-02/P2-03 & R13 P2-05!)
        if env_idle_gate == "skipped (non-CUDA backend)":
            return False, "UNMEASURED", "contradictory_non_cuda_idle_gate_on_cuda_backend"
        if isinstance(env_idle_dev_idx, bool) or not isinstance(env_idle_dev_idx, int) or env_idle_dev_idx != expected_cuda_idx:
            return False, "UNMEASURED", f"missing_or_mismatched_cuda_idle_gate_device_index({env_idle_dev_idx!r}_vs_{expected_cuda_idx})"
        if env_allow_shared:
            if env_idle_gate != "bypassed (--allow-shared-gpu)" or env_idle_status != "bypassed_allow_shared_gpu":
                return False, "UNMEASURED", f"contradictory_cuda_idle_gate_with_allow_shared_gpu({env_idle_gate!r},{env_idle_status!r})"
        else:
            m_idle_ok = _CUDA_IDLE_OK_RE.fullmatch(env_idle_gate)
            m_idle_sk = _CUDA_IDLE_SKIPPED_RE.fullmatch(env_idle_gate)
            if m_idle_ok:
                g_idx = _safe_parse_bounded_int(m_idle_ok.group(1))
                g_util = _safe_parse_bounded_int(m_idle_ok.group(2))
                g_mib = _safe_parse_bounded_int(m_idle_ok.group(3))
                if g_idx is None or g_util is None or g_mib is None:
                    return False, "UNMEASURED", f"invalid_cuda_idle_gate_numeric_overflow({env_idle_gate!r})"
                if g_idx != expected_cuda_idx:
                    return False, "UNMEASURED", f"cuda_idle_gate_device_index_mismatch(CUDA:{g_idx}_vs_{env_backend!r})"
                if g_util > 10 or g_mib > 6500:
                    return False, "UNMEASURED", f"cuda_idle_gate_threshold_exceeded(util={g_util}%,used={g_mib}MiB)"
                if env_idle_status != "idle_ok":
                    return False, "UNMEASURED", f"contradictory_cuda_idle_gate_status({env_idle_status!r}_vs_'idle_ok')"
            elif m_idle_sk and m_idle_sk.group(1).strip() and "\n" not in m_idle_sk.group(1):
                if env_idle_status != "nvidia_smi_skipped":
                    return False, "UNMEASURED", f"contradictory_cuda_idle_gate_status({env_idle_status!r}_vs_'nvidia_smi_skipped')"
            else:
                return False, "UNMEASURED", f"invalid_cuda_idle_gate_without_allow_shared_gpu({env_idle_gate!r})"
    else:
        if env_idle_gate != "skipped (non-CUDA backend)" or env_idle_status != "skipped_non_cuda" or env_idle_dev_idx is not None:
            return False, "UNMEASURED", f"invalid_non_cuda_idle_gate({env_idle_gate!r},{env_idle_status!r},{env_idle_dev_idx!r})"
    if b_low.startswith("mps") and d_low not in ("mps", "mps:0"):
        return False, "UNMEASURED", f"inconsistent_mps_backend_vs_device_name({env_backend!r} vs {dev_name!r})"
    if not isinstance(env_dtype, str) or not env_dtype.strip():
        return False, "UNMEASURED", "missing_dtype"
    if not isinstance(env_eval, bool):
        return False, "UNMEASURED", "missing_eval_mode"
    try:
        parsed_env_tdt, canon_env_dk = _parse_bench_dtype_strict(env_dtype)
    except Exception:
        return False, "UNMEASURED", f"invalid_bench_dtype({env_dtype!r})"
    if not isinstance(env_tdt, str) or env_tdt != str(parsed_env_tdt):
        return False, "UNMEASURED", f"inconsistent_torch_dtype({env_tdt!r} vs {str(parsed_env_tdt)!r})"
    if env_dk != canon_env_dk:
        return False, "UNMEASURED", f"inconsistent_env_dtype_canonical({env_dk!r} vs {canon_env_dk!r})"
    if (
        not isinstance(wi.get("eval_mode"), bool)
        or wi.get("eval_mode") is not env_eval
        or wi.get("dtype_canonical") != canon_env_dk
        or wi.get("torch_dtype") != str(parsed_env_tdt)
    ):
        return False, "UNMEASURED", "inconsistent_environment_vs_workload_identity"

    # Strict boolean type validation on ALL required env/paired/parity/top-level booleans (no int/str truthiness!)
    for bk in (
        "eval_mode",
        "rng_isolation_intact",
        "cuda_lazy_init_crossed",
        "cuda_rng_restore_failed",
        "mps_rng_capture_failed",
        "mps_rng_restore_failed",
        "rng_restore_failed",
        "l2_flush_enabled",
        "side_stream_escape_detected",
        "cross_device_escape_detected",
        "cross_device_audit_complete",
        "post_warmup_mutation_detected",
        "timing_phase_mutation_detected",
        "delayed_mutation_detected",
        "history_audit_complete",
        "interleaved_ab_ba",
        "ab_ba_balanced",
    ):
        if not isinstance(env.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_env_{bk}"
    if env["l2_flush_enabled"] is not bool(env_l2_bytes > 0):
        return False, "UNMEASURED", "contradictory_l2_flush_enabled_vs_bytes"
    # Strict backend x L2 perturbation metadata invariants including `l2_coverage_ratio_vs_hw` (kills R8 P2-10 & R9 P2-04!)
    l2_stat = str(env.get("cache_perturbation_status") or "")
    l2_hw = env.get("l2_cache_bytes_hw")
    l2_cov = env.get("l2_coverage_ratio_vs_hw")
    if env_l2_bytes > 256 * 1024 * 1024 or (env_l2_bytes % 4) != 0:
        return False, "UNMEASURED", f"invalid_env_l2_flush_bytes_bounds_or_alignment({env_l2_bytes})"
    if not b_low.startswith("cuda"):
        if env["l2_flush_enabled"] or env_l2_bytes != 0 or l2_stat != "disabled" or l2_hw is not None or l2_cov is not None:
            return False, "UNMEASURED", "contradictory_non_cuda_l2_perturbation_metadata"
    else:
        if l2_hw is not None and (isinstance(l2_hw, bool) or not isinstance(l2_hw, int) or l2_hw <= 0 or l2_hw > 10**18):
            return False, "UNMEASURED", "invalid_cuda_l2_cache_bytes_hw"
        if env["l2_flush_enabled"]:
            if l2_stat != "cache_perturbation_attempted_via_zero_write":
                return False, "UNMEASURED", f"contradictory_cuda_l2_enabled_status({l2_stat!r})"
            if l2_hw is not None:
                l2_cov_f = _finite_nonneg_num(l2_cov)
                exp_cov = round(env_l2_bytes / float(l2_hw), 2)
                if l2_cov_f is None or abs(l2_cov_f - exp_cov) > 1e-9:
                    return False, "UNMEASURED", f"contradictory_cuda_l2_coverage_ratio({l2_cov!r}_vs_{exp_cov})"
            elif l2_cov is not None:
                return False, "UNMEASURED", "unexpected_cuda_l2_coverage_ratio_without_hw_size"
        else:
            valid_off = (
                l2_stat in ("disabled", "skipped_insufficient_free_vram")
                or l2_stat.startswith("skipped_mem_query_failed(")
                or l2_stat.startswith("allocation_failed(")
            )
            if not valid_off:
                return False, "UNMEASURED", f"contradictory_cuda_l2_disabled_status({l2_stat!r})"
            if l2_cov is not None:
                return False, "UNMEASURED", "contradictory_l2_coverage_ratio_when_flush_disabled"
    if env["interleaved_ab_ba"] is not True:
        return False, "UNMEASURED", "non_interleaved_ab_ba_protocol_not_accepted"
    # Dedicated backend consistency check: non-CUDA backends cannot report CUDA timed-stream escapes (kills R12 P2-08!)
    if (not b_low.startswith("cuda")) and env["side_stream_escape_detected"] is True:
        return False, "UNMEASURED", "contradictory_side_stream_escape_on_non_cuda_backend"

    for bk in (
        "timing_valid",
        "ab_ba_balanced",
        "statistically_distinguishable",
        "conflicting_metrics",
        "point_estimate_regression_ok",
        "confidence_regression_ok",
        "block_sign_test_significant",
    ):
        if not isinstance(pc.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_paired_{bk}"
    for bk in ("checked", "baseline_mutates_input", "candidate_mutates_input"):
        if not isinstance(par.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_parity_{bk}"
    if env["post_warmup_mutation_detected"] is True and not (par["baseline_mutates_input"] is True or par["candidate_mutates_input"] is True):
        return False, "UNMEASURED", "contradictory_post_warmup_mutation_without_mutates_input"
    for bk in ("speedup_valid", "point_gate_passed", "confidence_gate_passed", "gate_passed"):
        if not isinstance(bench_rep.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_top_{bk}"

    par_rtol = _finite_nonneg_num(par.get("rtol"))
    par_atol = _finite_nonneg_num(par.get("atol"))
    if par_rtol is None or par_atol is None:
        return False, "UNMEASURED", "invalid_or_negative_parity_tolerances"

    target_iso = bench_rep.get("target_isolation")
    if target_iso not in ("ISOLATED_CLONE", "UNISOLATED_CALLABLE"):
        return False, "UNMEASURED", f"invalid_target_isolation({target_iso!r})"

    max_reg_raw = pc.get("max_regression_pct")
    if max_reg_raw is not None:
        max_reg_f = _finite_num(max_reg_raw)
        if max_reg_f is None:
            return False, "UNMEASURED", f"invalid_max_regression_pct({max_reg_raw!r})"
    else:
        max_reg_f = None

    # Sample counts, AB/BA counts, & timing-escape flags
    n_b = bu.get("n")
    n_c = cu.get("n")
    n_p = pc.get("n_pairs")
    env_iters = env.get("iters")
    env_ab = env.get("ab_pairs")
    env_ba = env.get("ba_pairs")
    n_blk = pc.get("n_balanced_blocks")
    if (
        isinstance(n_b, bool) or not isinstance(n_b, int) or n_b < 1
        or isinstance(n_c, bool) or not isinstance(n_c, int) or n_c != n_b
        or isinstance(n_p, bool) or not isinstance(n_p, int) or n_p != n_b
        or isinstance(env_iters, bool) or not isinstance(env_iters, int) or env_iters != n_b
        or isinstance(env_ab, bool) or not isinstance(env_ab, int) or env_ab != (n_b + 1) // 2
        or isinstance(env_ba, bool) or not isinstance(env_ba, int) or env_ba != n_b // 2
        or isinstance(n_blk, bool) or not isinstance(n_blk, int) or n_blk != n_b // 2
    ):
        return False, "UNMEASURED", "missing_or_mismatched_sample_or_ab_ba_counts"

    is_bal = bool(n_b >= 2 and (n_b % 2 == 0))
    if env["ab_ba_balanced"] is not is_bal or pc["ab_ba_balanced"] is not is_bal:
        return False, "UNMEASURED", "contradictory_ab_ba_balanced_flag"

    if (
        env["side_stream_escape_detected"]
        or env["cross_device_escape_detected"]
        or env.get("cross_device_audit_complete") is False
        or env["delayed_mutation_detected"]
        or env["timing_phase_mutation_detected"]
        or env.get("history_audit_complete") is False
        or env.get("rng_isolation_intact") is False
        or env.get("cuda_lazy_init_crossed") is True
        or env.get("cuda_rng_restore_failed") is True
        or env.get("mps_rng_capture_failed") is True
        or env.get("mps_rng_restore_failed") is True
        or env.get("rng_restore_failed") is True
    ):
        if pc["timing_valid"] is True:
            return False, "UNMEASURED", "contradictory_timing_valid_with_escape_or_mutation_flag"
        return False, "UNMEASURED", str(pc.get("reason") or "timing_invalid_escape_or_mutation")

    if pc["timing_valid"] is not True:
        return False, "UNMEASURED", str(pc.get("reason") or "timing_not_valid")

    # Recompute ALL summaries, bootstrap CIs, exact sign test, and display fields from `raw_samples_us` (kills P1-11 & P1-12!)
    raw_b_list = raw_s.get("baseline")
    raw_c_list = raw_s.get("candidate")
    if not (isinstance(raw_b_list, list) and isinstance(raw_c_list, list) and len(raw_b_list) == n_b and len(raw_c_list) == n_b):
        return False, "UNMEASURED", "missing_or_mismatched_raw_samples_length"
    raw_b: list[float] = []
    raw_c: list[float] = []
    for x in raw_b_list:
        fx = _finite_pos_num(x)
        if fx is None:
            return False, "UNMEASURED", "non_positive_or_invalid_raw_baseline_sample"
        raw_b.append(fx)
    for x in raw_c_list:
        fx = _finite_pos_num(x)
        if fx is None:
            return False, "UNMEASURED", "non_positive_or_invalid_raw_candidate_sample"
        raw_c.append(fx)

    def _close(a: Any, b: float, atol_c: float, rtol_c: float = 1e-6) -> bool:
        fa = _finite_num(a)
        if fa is None:
            return False
        return abs(fa - b) <= max(atol_c, rtol_c * abs(b))

    try:
        exp_bu = _summarize_samples(raw_b)
        exp_cu = _summarize_samples(raw_c)
    except ArithmeticError:
        return False, "UNMEASURED", "raw_samples_summary_arithmetic_overflow"
    for lbl, got_s, exp_s in (("baseline_us", bu, exp_bu), ("candidate_us", cu, exp_cu)):
        for k_raw in ("median_us_raw", "mean_us_raw"):
            v_raw = got_s.get(k_raw)
            if _finite_pos_num(v_raw) is None or not _close(v_raw, float(exp_s[k_raw]), 1e-9, 1e-7):
                return False, "UNMEASURED", f"{lbl}_{k_raw}_inconsistent_with_raw_samples"
        for k_disp in ("min_us", "median_us", "mean_us", "std_us", "p95_us", "worst_us"):
            dv_disp = _finite_nonneg_num(got_s.get(k_disp))
            if dv_disp is None or not _close(dv_disp, float(exp_s[k_disp]), 1.5e-3, 1e-6):
                return False, "UNMEASURED", f"{lbl}_{k_disp}_inconsistent_with_raw_samples"

    boot_res = pc.get("bootstrap_resamples")
    boot_seed = pc.get("bootstrap_seed")
    if isinstance(boot_res, bool) or not isinstance(boot_res, int):
        return False, "UNMEASURED", "invalid_bootstrap_resamples"
    if isinstance(boot_seed, bool) or not isinstance(boot_seed, int):
        return False, "UNMEASURED", "invalid_bootstrap_seed"
    if pc.get("bootstrap_method") != "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test":
        return False, "UNMEASURED", f"invalid_bootstrap_method({pc.get('bootstrap_method')!r})"
    if pc.get("primary_estimand") != "median_speedup_ratio(median_base/median_cand)":
        return False, "UNMEASURED", f"invalid_primary_estimand({pc.get('primary_estimand')!r})"
    if pc.get("direction") != "lower_is_better":
        return False, "UNMEASURED", f"invalid_direction({pc.get('direction')!r})"
    # Lock statistical assumption & finite-sample Type-I guarantee fields against tampering (kills R10 P2-07!)
    if pc.get("sign_test_estimand") != "per_block_mean_dominance_P(B_block>C_block)":
        return False, "UNMEASURED", f"invalid_sign_test_estimand({pc.get('sign_test_estimand')!r})"
    if pc.get("statistical_null_assumption") != "independent_per_block_treatment_exchangeability":
        return False, "UNMEASURED", f"invalid_statistical_null_assumption({pc.get('statistical_null_assumption')!r})"
    if pc.get("median_null_finite_sample_type1_guaranteed") is not False:
        return False, "UNMEASURED", f"invalid_median_null_finite_sample_type1_guaranteed({pc.get('median_null_finite_sample_type1_guaranteed')!r})"

    # Lock bootstrap protocol to fixed official producer configuration (kills R7 P1-13!)
    suff_inf = bool(n_b >= MIN_INFERENCE_ITERS and is_bal and n_blk >= MIN_INFERENCE_BLOCKS)
    if boot_seed != expected_bootstrap_seed:
        return False, "UNMEASURED", f"unexpected_bootstrap_seed({boot_seed}_vs_{expected_bootstrap_seed})"
    exp_res_req = expected_bootstrap_resamples if suff_inf else 0
    if boot_res != exp_res_req:
        return False, "UNMEASURED", f"unexpected_bootstrap_resamples({boot_res}_vs_{exp_res_req})"

    try:
        exp_pc, exp_reg_frac, exp_reg_ci_frac = _paired_bootstrap_stats_with_exact(
            raw_b,
            raw_c,
            n_resamples=exp_res_req,
            rng_seed=expected_bootstrap_seed,
        )
    except ArithmeticError:
        return False, "UNMEASURED", "raw_samples_paired_bootstrap_arithmetic_error"
    if exp_pc.get("timing_valid") is not True:
        return False, "UNMEASURED", str(exp_pc.get("reason") or "recomputed_paired_stats_invalid")

    # Cross-check ALL point estimates & display fields against recomputed paired stats (require strictly positive raw speedup!)
    sp_raw_v = _finite_pos_num(pc.get("speedup_median_x_raw"))
    if sp_raw_v is None or not _close(sp_raw_v, float(exp_pc["speedup_median_x_raw"]), 1e-12, 1e-12):
        return False, "UNMEASURED", "speedup_median_x_raw_inconsistent_with_raw_samples"
    if not _close(pc.get("speedup_median_x"), float(exp_pc["speedup_median_x"]), 1.5e-4, 1e-6):
        return False, "UNMEASURED", "speedup_median_x_display_inconsistent_with_raw_samples"
    if not _close(pc.get("regression_pct_raw"), float(exp_pc["regression_pct_raw"]), 1e-9, 1e-10):
        return False, "UNMEASURED", "regression_pct_raw_inconsistent_with_raw_samples"
    if not _close(pc.get("regression_pct"), float(exp_pc["regression_pct"]), 1.5e-2, 1e-5):
        return False, "UNMEASURED", "regression_pct_display_inconsistent_with_raw_samples"
    if not _close(pc.get("delta_median_pct"), float(exp_pc["regression_pct"]), 1.5e-2, 1e-5):
        return False, "UNMEASURED", "delta_median_pct_inconsistent_with_regression_pct"
    if not _close(pc.get("delta_mean_us"), float(exp_pc["delta_mean_us"]), 1.5e-3, 1e-5):
        return False, "UNMEASURED", "delta_mean_us_inconsistent_with_raw_samples"
    if not _close(pc.get("delta_median_us"), float(exp_pc["delta_median_us"]), 1.5e-3, 1e-5):
        return False, "UNMEASURED", "delta_median_us_inconsistent_with_raw_samples"

    sp_ci_raw: list[float] | None = None
    reg_ci_raw: list[float] | None = None
    sign_p_val: float | None = None
    s_pos = pc.get("block_sign_pos")
    s_neg = pc.get("block_sign_neg")
    s_tie = pc.get("block_sign_ties")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (s_pos, s_neg, s_tie)):
        return False, "UNMEASURED", "invalid_block_sign_counts"

    if suff_inf:
        # Verify exact block sign counts & exact p-value
        if (s_pos, s_neg, s_tie) != (exp_pc["block_sign_pos"], exp_pc["block_sign_neg"], exp_pc["block_sign_ties"]):
            return False, "UNMEASURED", "block_sign_counts_inconsistent_with_raw_samples"
        exp_sign_p = float(exp_pc["block_sign_test_p"])
        p_raw = _finite_num(pc.get("block_sign_test_p"))
        if p_raw is None or p_raw < 0.0 or p_raw > 1.0 or not _close(p_raw, exp_sign_p, 1e-12, 1e-9):
            return False, "UNMEASURED", "block_sign_test_p_inconsistent_with_raw_samples"
        if pc["block_sign_test_significant"] is not bool(exp_pc["block_sign_test_significant"]):
            return False, "UNMEASURED", "contradictory_block_sign_test_significant"
        sign_p_val = exp_sign_p

        # Verify speedup CI (tight raw tolerance AND feed ONLY recomputed `exp_pc` CI into `_evaluate_bench_decision`! Kills R6 P0-05!)
        ci_raw = pc.get("speedup_ci95_x_raw")
        ci_disp = pc.get("speedup_ci95_x")
        exp_sp_ci_raw = exp_pc["speedup_ci95_x_raw"]
        exp_sp_ci_disp = exp_pc["speedup_ci95_x"]
        if not (isinstance(ci_raw, list) and len(ci_raw) == 2 and isinstance(ci_disp, list) and len(ci_disp) == 2):
            return False, "UNMEASURED", "missing_speedup_ci95"
        ci_lo = _finite_pos_num(ci_raw[0])
        ci_hi = _finite_pos_num(ci_raw[1])
        ci_d_lo = _finite_nonneg_num(ci_disp[0])
        ci_d_hi = _finite_nonneg_num(ci_disp[1])
        if ci_lo is None or ci_hi is None or ci_lo > ci_hi or ci_d_lo is None or ci_d_hi is None or ci_d_lo > ci_d_hi:
            return False, "UNMEASURED", "invalid_speedup_ci95_bounds"
        if not (_close(ci_lo, exp_sp_ci_raw[0], 1e-12, 1e-12) and _close(ci_hi, exp_sp_ci_raw[1], 1e-12, 1e-12)):
            return False, "UNMEASURED", "speedup_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(ci_d_lo, exp_sp_ci_disp[0], 2e-4, 1e-6) and _close(ci_d_hi, exp_sp_ci_disp[1], 2e-4, 1e-6)):
            return False, "UNMEASURED", "speedup_ci95_display_inconsistent_with_raw"
        sp_ci_raw = [float(exp_sp_ci_raw[0]), float(exp_sp_ci_raw[1])]

        # Verify regression CI (raw & display) and feed ONLY recomputed `exp_pc` CI into `_evaluate_bench_decision`!
        rci_raw = pc.get("regression_ci95_pct_raw")
        rci_disp = pc.get("regression_ci95_pct")
        exp_r_raw = exp_pc["regression_ci95_pct_raw"]
        exp_r_disp = exp_pc["regression_ci95_pct"]
        if not (isinstance(rci_raw, list) and len(rci_raw) == 2 and isinstance(rci_disp, list) and len(rci_disp) == 2):
            return False, "UNMEASURED", "missing_regression_ci95"
        rci_lo, rci_hi = _finite_num(rci_raw[0]), _finite_num(rci_raw[1])
        rci_d_lo, rci_d_hi = _finite_num(rci_disp[0]), _finite_num(rci_disp[1])
        if rci_lo is None or rci_hi is None or rci_lo > rci_hi or rci_d_lo is None or rci_d_hi is None or rci_d_lo > rci_d_hi:
            return False, "UNMEASURED", "invalid_regression_ci95_bounds"
        if not (_close(rci_lo, exp_r_raw[0], 1e-9, 1e-10) and _close(rci_hi, exp_r_raw[1], 1e-9, 1e-10)):
            return False, "UNMEASURED", "regression_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(rci_d_lo, exp_r_disp[0], 0.02, 1e-5) and _close(rci_d_hi, exp_r_disp[1], 0.02, 1e-5)):
            return False, "UNMEASURED", "regression_ci95_display_inconsistent_with_raw"
        reg_ci_raw = [float(exp_r_raw[0]), float(exp_r_raw[1])]

        # Verify delta_mean_ci95_us & delta_median_ci95_us (BOTH raw AND display + ordering lo<=hi! Kills R6 P2-01 & R10 P2-08!)
        dm_ci_raw = pc.get("delta_mean_ci95_us_raw")
        dm_ci_disp = pc.get("delta_mean_ci95_us")
        exp_dm_raw = exp_pc["delta_mean_ci95_us_raw"]
        exp_dm_disp = exp_pc["delta_mean_ci95_us"]
        if not (isinstance(dm_ci_raw, list) and len(dm_ci_raw) == 2 and isinstance(dm_ci_disp, list) and len(dm_ci_disp) == 2):
            return False, "UNMEASURED", "missing_delta_mean_ci95"
        dm_lo, dm_hi = _finite_num(dm_ci_raw[0]), _finite_num(dm_ci_raw[1])
        dm_d_lo, dm_d_hi = _finite_num(dm_ci_disp[0]), _finite_num(dm_ci_disp[1])
        if dm_lo is None or dm_hi is None or dm_lo > dm_hi or dm_d_lo is None or dm_d_hi is None or dm_d_lo > dm_d_hi:
            return False, "UNMEASURED", "invalid_delta_mean_ci95_bounds"
        if not (_close(dm_lo, exp_dm_raw[0], 1e-9, 1e-9) and _close(dm_hi, exp_dm_raw[1], 1e-9, 1e-9)):
            return False, "UNMEASURED", "delta_mean_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(dm_d_lo, exp_dm_disp[0], 2e-3, 1e-5) and _close(dm_d_hi, exp_dm_disp[1], 2e-3, 1e-5)):
            return False, "UNMEASURED", "delta_mean_ci95_display_inconsistent_with_raw"

        dmed_ci_raw = pc.get("delta_median_ci95_us_raw")
        dmed_ci_disp = pc.get("delta_median_ci95_us")
        exp_dmed_raw = exp_pc["delta_median_ci95_us_raw"]
        exp_dmed_disp = exp_pc["delta_median_ci95_us"]
        if not (isinstance(dmed_ci_raw, list) and len(dmed_ci_raw) == 2 and isinstance(dmed_ci_disp, list) and len(dmed_ci_disp) == 2):
            return False, "UNMEASURED", "missing_delta_median_ci95"
        dmed_lo, dmed_hi = _finite_num(dmed_ci_raw[0]), _finite_num(dmed_ci_raw[1])
        dmed_d_lo, dmed_d_hi = _finite_num(dmed_ci_disp[0]), _finite_num(dmed_ci_disp[1])
        if dmed_lo is None or dmed_hi is None or dmed_lo > dmed_hi or dmed_d_lo is None or dmed_d_hi is None or dmed_d_lo > dmed_d_hi:
            return False, "UNMEASURED", "invalid_delta_median_ci95_bounds"
        if not (_close(dmed_lo, exp_dmed_raw[0], 1e-9, 1e-9) and _close(dmed_hi, exp_dmed_raw[1], 1e-9, 1e-9)):
            return False, "UNMEASURED", "delta_median_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(dmed_d_lo, exp_dmed_disp[0], 2e-3, 1e-5) and _close(dmed_d_hi, exp_dmed_disp[1], 2e-3, 1e-5)):
            return False, "UNMEASURED", "delta_median_ci95_inconsistent_with_raw_samples"

        if pc["conflicting_metrics"] is not bool(exp_pc["conflicting_metrics"]):
            return False, "UNMEASURED", f"contradictory_conflicting_metrics({pc['conflicting_metrics']!r} vs {exp_pc['conflicting_metrics']!r})"
    else:
        if (
            pc.get("speedup_ci95_x") is not None
            or pc.get("speedup_ci95_x_raw") is not None
            or pc.get("regression_ci95_pct") is not None
            or pc.get("regression_ci95_pct_raw") is not None
            or pc.get("delta_mean_ci95_us") is not None
            or pc.get("delta_mean_ci95_us_raw") is not None
            or pc.get("delta_median_ci95_us") is not None
            or pc.get("delta_median_ci95_us_raw") is not None
            or pc.get("block_sign_test_p") is not None
            or pc["block_sign_test_significant"] is not False
            or pc["conflicting_metrics"] is not False
            or pc["statistically_distinguishable"] is not False
            or (s_pos, s_neg, s_tie) != (0, 0, 0)
        ):
            return False, "UNMEASURED", "ci_or_inference_must_be_withheld_for_insufficient_or_odd_samples"

    reg_raw = float(exp_pc["regression_pct_raw"])

    # Hardware & canonical dtype compatibility
    unbound_workload = False
    baseline_only_bound = False
    if expected_dtype is not None:
        try:
            _, canon_exp_dk = _parse_bench_dtype_strict(expected_dtype)
        except Exception:
            canon_exp_dk = str(expected_dtype).strip().lower()
        if canon_env_dk != canon_exp_dk:
            return False, "UNMATCHED_WORKLOAD", f"bench dtype {canon_env_dk!r} != plan dtype {canon_exp_dk!r}"
    elif require_workload_binding:
        unbound_workload = True

    if expected_device is not None:
        if not _gpu_devices_match(expected_device, dev_name):
            return False, "UNMATCHED_WORKLOAD", f"bench device {dev_name!r} != plan device {expected_device!r}"
    elif require_workload_binding:
        unbound_workload = True

    # Strict Workload Identity Binding + exact 24-hex digests + phase_scope=='fwd' lock + state-machine closure with `target_isolation` (kills P0-04, R8 P1-15/P1-16, R9 P1-13/14 & R11 P0-04/05/P1-10!)
    _hex24_re = re.compile(r"^[0-9a-f]{24}$")
    _bound_mod_kinds = frozenset({"nn_module_ordered_tree_with_storage_aliases_and_primitive_attrs"})
    _unbound_mod_kinds = frozenset({"nn_module_unverifiable_config_unbound"})

    def _is_hex24(v: Any) -> bool:
        return isinstance(v, str) and bool(_hex24_re.fullmatch(v))

    if wi.get("schema") != "proofline.workload.v2":
        return False, "UNMEASURED", f"invalid_workload_identity_schema({wi.get('schema')!r})"
    if wi.get("workload_match_scope") != "structural_primitive_attrs_and_input_schema_only":
        return False, "UNMEASURED", f"invalid_workload_match_scope({wi.get('workload_match_scope')!r})"
    if wi.get("weights_value_bound") is not False:
        return False, "UNMEASURED", f"invalid_workload_weights_value_bound({wi.get('weights_value_bound')!r})"
    if not _is_hex24(wi.get("input_shape_digest")) or not _is_hex24(wi.get("input_layout_digest")):
        return False, "UNMEASURED", "invalid_workload_input_digest_format"
    # bench.v2 only executes forward() under torch.no_grad(); reject any non-'fwd' phase_scope claim! (Kills R11 P1-10!)
    if wi.get("phase_scope") != "fwd":
        return False, "UNMEASURED", f"unsupported_or_invalid_workload_phase_scope({wi.get('phase_scope')!r})"
    if not isinstance(wi.get("baseline_class"), str) or not wi["baseline_class"].strip():
        return False, "UNMEASURED", "invalid_workload_baseline_class"
    if not isinstance(wi.get("candidate_class"), str) or not wi["candidate_class"].strip():
        return False, "UNMEASURED", "invalid_workload_candidate_class"
    if wi.get("label_baseline") != bench_rep["label_baseline"]:
        return False, "UNMEASURED", "contradictory_workload_label_baseline"
    if wi.get("label_candidate") != bench_rep["label_candidate"]:
        return False, "UNMEASURED", "contradictory_workload_label_candidate"

    b_kind = wi.get("baseline_identity_kind")
    b_dig = wi.get("baseline_param_digest")
    b_cnt = wi.get("baseline_param_count")
    if b_kind == "callable_unbound":
        if b_dig is not None or b_cnt is not None:
            return False, "UNMEASURED", "contradictory_baseline_callable_unbound_with_digest_or_count"
    elif isinstance(b_kind, str) and b_kind in _unbound_mod_kinds:
        if b_dig is not None or isinstance(b_cnt, bool) or not isinstance(b_cnt, int) or b_cnt < 0:
            return False, "UNMEASURED", "invalid_baseline_unverifiable_config_unbound"
        unbound_workload = True
    elif isinstance(b_kind, str) and b_kind in _bound_mod_kinds:
        if not _is_hex24(b_dig) or isinstance(b_cnt, bool) or not isinstance(b_cnt, int) or b_cnt < 0:
            return False, "UNMEASURED", "invalid_baseline_bound_digest_or_param_count"
    else:
        return False, "UNMEASURED", f"invalid_baseline_identity_kind({b_kind!r})"

    c_kind = wi.get("candidate_identity_kind")
    c_dig = wi.get("candidate_structure_digest")
    c_cnt = wi.get("candidate_param_count")
    if c_kind == "callable_unbound":
        if c_dig is not None or c_cnt is not None:
            return False, "UNMEASURED", "contradictory_candidate_callable_unbound_with_digest_or_count"
    elif isinstance(c_kind, str) and c_kind in _unbound_mod_kinds:
        if c_dig is not None or isinstance(c_cnt, bool) or not isinstance(c_cnt, int) or c_cnt < 0:
            return False, "UNMEASURED", "invalid_candidate_unverifiable_config_unbound"
        unbound_workload = True
    elif isinstance(c_kind, str) and c_kind in _bound_mod_kinds:
        if not _is_hex24(c_dig) or isinstance(c_cnt, bool) or not isinstance(c_cnt, int) or c_cnt < 0:
            return False, "UNMEASURED", "invalid_candidate_bound_digest_or_param_count"
    else:
        return False, "UNMEASURED", f"invalid_candidate_identity_kind({c_kind!r})"

    # Unconditional producer state-machine invariant: `ISOLATED_CLONE` is impossible for an unbound non-Module callable! (Kills R8 P1-16)
    if target_iso == "ISOLATED_CLONE" and (
        b_kind == "callable_unbound"
        or c_kind == "callable_unbound"
        or (b_dig is None and b_kind not in _unbound_mod_kinds)
        or (c_dig is None and c_kind not in _unbound_mod_kinds)
    ):
        return False, "UNMEASURED", "contradictory_isolated_clone_with_unbound_callable_identity"

    if b_dig is None:
        unbound_workload = True
    if require_workload_binding and c_dig is None:
        unbound_workload = True
    internal_workload_bound = bool(
        b_kind in _bound_mod_kinds
        and b_dig is not None
        and c_kind in _bound_mod_kinds
        and c_dig is not None
    )
    if expected_workload is not None:
        if not isinstance(expected_workload, dict):
            return False, "UNMATCHED_WORKLOAD", "invalid_expected_workload"
        if "schema" in expected_workload and expected_workload.get("schema") != "proofline.workload.v2":
            return False, "UNMATCHED_WORKLOAD", f"invalid_expected_workload_schema({expected_workload.get('schema')!r})"
        if "workload_match_scope" in expected_workload and expected_workload.get("workload_match_scope") != wi.get("workload_match_scope"):
            return False, "UNMATCHED_WORKLOAD", f"expected_workload_match_scope_mismatch({expected_workload.get('workload_match_scope')!r})"
        if "weights_value_bound" in expected_workload and expected_workload.get("weights_value_bound") is not False:
            return False, "UNMATCHED_WORKLOAD", "invalid_expected_workload_weights_value_bound"
        if expected_workload.get("label_baseline") is not None:
            if not isinstance(expected_workload["label_baseline"], str) or wi.get("label_baseline") != expected_workload["label_baseline"]:
                return False, "UNMATCHED_WORKLOAD", f"label_baseline_mismatch({wi.get('label_baseline')!r}_vs_{expected_workload['label_baseline']!r})"
        if expected_workload.get("label_candidate") is not None:
            if not isinstance(expected_workload["label_candidate"], str) or wi.get("label_candidate") != expected_workload["label_candidate"]:
                return False, "UNMATCHED_WORKLOAD", f"label_candidate_mismatch({wi.get('label_candidate')!r}_vs_{expected_workload['label_candidate']!r})"
        exp_dk = expected_workload.get("dtype_canonical")
        if exp_dk is not None:
            if not isinstance(exp_dk, str) or wi.get("dtype_canonical") != exp_dk:
                return False, "UNMATCHED_WORKLOAD", f"expected_workload_dtype_canonical_mismatch({wi.get('dtype_canonical')!r} vs {exp_dk!r})"
        exp_tdt = expected_workload.get("torch_dtype")
        if exp_tdt is not None:
            if not isinstance(exp_tdt, str) or wi.get("torch_dtype") != exp_tdt:
                return False, "UNMATCHED_WORKLOAD", f"expected_workload_torch_dtype_mismatch({wi.get('torch_dtype')!r} vs {exp_tdt!r})"
        exp_shape_dig = expected_workload.get("input_shape_digest")
        if not _is_hex24(exp_shape_dig) or wi.get("input_shape_digest") != exp_shape_dig:
            return False, "UNMATCHED_WORKLOAD", "input_shape_signature_mismatch"
        exp_lay = expected_workload.get("input_layout_digest")
        got_lay = wi.get("input_layout_digest")
        if exp_lay is None:
            if require_workload_binding:
                unbound_workload = True
        elif (not _is_hex24(exp_lay)) or got_lay != exp_lay:
            return False, "UNMATCHED_WORKLOAD", "input_layout_stride_or_alias_mismatch"
        if wi.get("eval_mode") is not expected_workload.get("eval_mode"):
            return False, "UNMATCHED_WORKLOAD", "eval_mode_mismatch"
        if wi.get("phase_scope") != expected_workload.get("phase_scope"):
            return False, "UNMATCHED_WORKLOAD", f"phase_scope_mismatch({wi.get('phase_scope')} vs {expected_workload.get('phase_scope')})"
        exp_base_cls = expected_workload.get("baseline_class")
        if exp_base_cls is not None:
            if not isinstance(exp_base_cls, str) or wi.get("baseline_class") != exp_base_cls:
                return False, "UNMATCHED_WORKLOAD", f"baseline_class_mismatch({wi.get('baseline_class')!r} vs {exp_base_cls!r})"
        exp_pd = expected_workload.get("baseline_param_digest")
        exp_b_cnt = expected_workload.get("baseline_param_count")
        exp_b_kind = expected_workload.get("baseline_identity_kind")
        if exp_b_kind is not None:
            if exp_b_kind == "callable_unbound":
                if exp_pd is not None or exp_b_cnt is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_baseline_callable_unbound"
            elif isinstance(exp_b_kind, str) and exp_b_kind in _unbound_mod_kinds:
                if exp_pd is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_baseline_unverifiable_config_unbound"
                unbound_workload = True
            elif isinstance(exp_b_kind, str) and exp_b_kind in _bound_mod_kinds:
                if not _is_hex24(exp_pd):
                    return False, "UNMATCHED_WORKLOAD", "missing_or_invalid_expected_baseline_bound_digest"
            else:
                return False, "UNMATCHED_WORKLOAD", f"invalid_expected_baseline_identity_kind({exp_b_kind!r})"
            if b_kind != exp_b_kind:
                return False, "UNMATCHED_WORKLOAD", f"baseline_identity_kind_mismatch({b_kind!r} vs {exp_b_kind!r})"
        if exp_b_cnt is not None:
            if isinstance(exp_b_cnt, bool) or not isinstance(exp_b_cnt, int) or exp_b_cnt < 0 or b_cnt != exp_b_cnt:
                return False, "UNMATCHED_WORKLOAD", f"baseline_param_count_mismatch({b_cnt!r} vs {exp_b_cnt!r})"
        got_pd = b_dig
        if exp_pd is None:
            unbound_workload = True
        elif (not _is_hex24(exp_pd)) or got_pd != exp_pd:
            return False, "UNMATCHED_WORKLOAD", "baseline_module_structure_or_parameters_mismatch"
        exp_cand_dig = expected_workload.get("candidate_structure_digest")
        exp_cand_cls = expected_workload.get("candidate_class")
        exp_c_cnt = expected_workload.get("candidate_param_count")
        exp_c_kind = expected_workload.get("candidate_identity_kind")
        if exp_c_kind is not None:
            if exp_c_kind == "unspecified":
                if exp_cand_dig is not None or exp_c_cnt is not None or exp_cand_cls is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_candidate_unspecified"
            elif exp_c_kind == "callable_unbound":
                if exp_cand_dig is not None or exp_c_cnt is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_candidate_callable_unbound"
                if c_kind != "callable_unbound":
                    return False, "UNMATCHED_WORKLOAD", f"candidate_identity_kind_mismatch({c_kind!r} vs {exp_c_kind!r})"
            elif isinstance(exp_c_kind, str) and exp_c_kind in _unbound_mod_kinds:
                if exp_cand_dig is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_candidate_unverifiable_config_unbound"
                if c_kind != exp_c_kind:
                    return False, "UNMATCHED_WORKLOAD", f"candidate_identity_kind_mismatch({c_kind!r} vs {exp_c_kind!r})"
                unbound_workload = True
            elif isinstance(exp_c_kind, str) and exp_c_kind in _bound_mod_kinds:
                if not _is_hex24(exp_cand_dig):
                    return False, "UNMATCHED_WORKLOAD", "missing_or_invalid_expected_candidate_bound_digest"
                if c_kind != exp_c_kind:
                    return False, "UNMATCHED_WORKLOAD", f"candidate_identity_kind_mismatch({c_kind!r} vs {exp_c_kind!r})"
            else:
                return False, "UNMATCHED_WORKLOAD", f"invalid_expected_candidate_identity_kind({exp_c_kind!r})"
        if exp_c_cnt is not None:
            if isinstance(exp_c_cnt, bool) or not isinstance(exp_c_cnt, int) or exp_c_cnt < 0 or c_cnt != exp_c_cnt:
                return False, "UNMATCHED_WORKLOAD", f"candidate_param_count_mismatch({c_cnt!r} vs {exp_c_cnt!r})"
        if exp_cand_dig is not None:
            if (not _is_hex24(exp_cand_dig)) or c_dig != exp_cand_dig:
                return False, "UNMATCHED_WORKLOAD", "candidate_module_structure_mismatch"
        elif require_workload_binding:
            # Expected plan is baseline-only (no planned candidate identity) -> NEVER promote to full candidate-bound MEASURED!
            baseline_only_bound = True
        if exp_cand_cls is not None and (not isinstance(exp_cand_cls, str) or wi.get("candidate_class") != exp_cand_cls):
            return False, "UNMATCHED_WORKLOAD", f"candidate_class_mismatch({wi.get('candidate_class')!r} vs {exp_cand_cls!r})"
    elif require_workload_binding:
        unbound_workload = True

    def _verify_all_decisions(exp_dec: dict[str, Any]) -> tuple[bool, str]:
        checks = (
            ("regression_gate_status", bench_rep.get("regression_gate_status"), exp_dec["regression_gate_status"]),
            ("point_estimate_regression_ok", pc.get("point_estimate_regression_ok"), exp_dec["point_estimate_regression_ok"]),
            ("confidence_regression_ok", pc.get("confidence_regression_ok"), exp_dec["confidence_regression_ok"]),
            ("performance_verdict", bench_rep.get("performance_verdict"), exp_dec["performance_verdict"]),
            ("verdict", bench_rep.get("verdict"), exp_dec["verdict"]),
            ("evidence_tier", bench_rep.get("evidence_tier"), exp_dec["evidence_tier"]),
            ("speedup_valid", bench_rep.get("speedup_valid"), exp_dec["speedup_valid"]),
            ("point_gate_passed", bench_rep.get("point_gate_passed"), exp_dec["point_gate_passed"]),
            ("confidence_gate_passed", bench_rep.get("confidence_gate_passed"), exp_dec["confidence_gate_passed"]),
            ("gate_passed", bench_rep.get("gate_passed"), exp_dec["gate_passed"]),
            ("statistically_distinguishable", pc.get("statistically_distinguishable"), exp_dec["statistically_distinguishable"]),
        )
        for nm, got_v, exp_v in checks:
            if type(got_v) is not type(exp_v) or got_v != exp_v:
                return False, f"contradictory_{nm}({got_v!r} vs {exp_v!r})"
        return True, "ok"

    # Strict parity record re-derivation (fail closed on ANY missing/contradictory leaf or top-level flag!)
    def _validate_side_effect_rec(se_obj: Any) -> tuple[bool, bool, str]:
        if not isinstance(se_obj, dict) or not isinstance(se_obj.get("passed"), bool):
            return False, False, "missing_or_invalid_input_side_effect_parity"
        if (
            se_obj.get("baseline_mutates_input") is not par["baseline_mutates_input"]
            or se_obj.get("candidate_mutates_input") is not par["candidate_mutates_input"]
        ):
            return False, False, "contradictory_input_side_effect_mutation_flags"
        se_reason = se_obj.get("reason")
        if not isinstance(se_reason, str) or not se_reason.strip():
            return False, False, "missing_or_empty_input_side_effect_reason"
        bm_f = bool(par["baseline_mutates_input"])
        cm_f = bool(par["candidate_mutates_input"])
        if bm_f != cm_f and se_obj["passed"] is True:
            return False, False, "contradictory_input_side_effect_pass_on_asymmetric_mutation"
        if (bm_f or cm_f) and se_reason == "ok_neither_mutated":
            return False, False, "contradictory_input_side_effect_ok_neither_mutated_reason"
        if (not bm_f) and (not cm_f) and ((se_obj["passed"] is not True) or se_reason != "ok_neither_mutated"):
            return False, False, f"contradictory_unmutated_input_side_effect_record({se_reason!r})"
        if se_obj["passed"] is True and (
            (not se_reason.startswith("ok"))
            or se_reason.startswith(("asymmetric_", "divergent_"))
        ):
            return False, False, f"contradictory_passed_input_side_effect_reason({se_reason!r})"
        return True, bool(se_obj["passed"]), "ok"

    # Lock producer precision-policy and reference/timing scope declarations (kills R12 P2-06!)
    if par.get("reference_precision_policy") != _REFERENCE_PRECISION_POLICY:
        return False, "UNMEASURED", f"missing_or_invalid_reference_precision_policy({par.get('reference_precision_policy')!r})"
    if par.get("fp32_reference_scope") != _FP32_REFERENCE_SCOPE:
        return False, "UNMEASURED", f"missing_or_invalid_fp32_reference_scope({par.get('fp32_reference_scope')!r})"
    if par.get("timing_precision_scope") != _TIMING_PRECISION_SCOPE:
        return False, "UNMEASURED", f"missing_or_invalid_timing_precision_scope({par.get('timing_precision_scope')!r})"

    checked = par["checked"]
    if not checked:
        if par.get("passed") is not None or par.get("status") != "SKIPPED":
            return False, "UNMEASURED", "contradictory_parity_skipped_subrecord"
        if bench_rep.get("parity_passed") is not None or bench_rep.get("parity_status") != "SKIPPED":
            return False, "UNMEASURED", "contradictory_top_level_parity_when_skipped"
        # Reject contradictory non-null parity sub-records on skipped parity AND validate input_side_effect_parity! (Kills R7 P2-08!)
        for sk_null in ("same_dtype", "fp32_reference", "baseline_low_vs_fp32", "post_warmup_parity", "timing_output_parity"):
            if par.get(sk_null) is not None:
                return False, "UNMEASURED", f"contradictory_non_null_{sk_null}_when_parity_skipped"
        if par.get("baseline_fp32_drift") is not False:
            return False, "UNMEASURED", "missing_or_contradictory_baseline_fp32_drift_when_parity_skipped"
        se_ok_sk, _, se_err_sk = _validate_side_effect_rec(par.get("input_side_effect_parity"))
        if not se_ok_sk:
            return False, "UNMEASURED", se_err_sk
        exp_dec_skip = _evaluate_bench_decision(
            check_parity=False,
            parity_ok=True,
            parity_status="SKIPPED",
            timing_valid=True,
            iters=n_b,
            ab_ba_balanced=is_bal,
            n_balanced_blocks=n_blk,
            target_isolation=target_iso,
            max_regression_pct=max_reg_f,
            regression_pct_raw=reg_raw,
            speedup_ci95_x_raw=sp_ci_raw,
            regression_ci95_pct_raw=reg_ci_raw,
            conflicting_metrics=pc["conflicting_metrics"],
            sign_test_p=sign_p_val,
            sign_pos=s_pos,
            sign_neg=s_neg,
            regression_pct_frac=exp_reg_frac,
            regression_ci95_frac=exp_reg_ci_frac,
            workload_bound=internal_workload_bound,
        )
        dec_ok, dec_err = _verify_all_decisions(exp_dec_skip)
        if not dec_ok:
            return False, "UNMEASURED", dec_err
        return True, "MEASURED_UNVERIFIED_PARITY", "parity_skipped"

    passed_decl = par.get("passed")
    p_stat = par.get("status")
    sd = par.get("same_dtype")
    f32 = par.get("fp32_reference")
    base_low_f32 = par.get("baseline_low_vs_fp32")
    pw = par.get("post_warmup_parity")
    tp = par.get("timing_output_parity")
    se = par.get("input_side_effect_parity")
    if not isinstance(passed_decl, bool) or not isinstance(p_stat, str):
        return False, "UNMEASURED", "incomplete_parity_verdict_fields"
    if not isinstance(bench_rep.get("parity_passed"), bool) or not isinstance(bench_rep.get("parity_status"), str):
        return False, "UNMEASURED", "incomplete_top_level_parity_fields"

    sd_ok_schema, sd_passed, sd_err = _validate_leaf_parity_record(sd, name="same_dtype", rtol=par_rtol, atol=par_atol)
    if not sd_ok_schema:
        return False, "UNMEASURED", sd_err
    pw_ok_schema, pw_passed, pw_err = _validate_leaf_parity_record(pw, name="post_warmup_parity", rtol=par_rtol, atol=par_atol)
    if not pw_ok_schema:
        return False, "UNMEASURED", pw_err
    tp_ok_schema, tp_passed, tp_err = _validate_leaf_parity_record(
        tp, name="timing_output_parity", rtol=par_rtol, atol=par_atol, is_aggregated=True
    )
    if not tp_ok_schema:
        return False, "UNMEASURED", tp_err

    # Strict full timing-loop output parity coverage verification (zero blind spot!)
    tp_n_chk = tp.get("n_iters_checked")
    tp_n_tot = tp.get("n_iters_total")
    tp_idx = tp.get("checked_indices")
    tp_cov = tp.get("coverage")
    if (
        isinstance(tp_n_chk, bool) or not isinstance(tp_n_chk, int)
        or isinstance(tp_n_tot, bool) or not isinstance(tp_n_tot, int)
        or tp_n_tot != n_b
        or tp_n_chk != n_b
        or tp_cov != "full"
        or not isinstance(tp_idx, list)
        or len(tp_idx) != n_b
        or any(isinstance(ix, bool) or not isinstance(ix, int) for ix in tp_idx)
        or tp_idx != list(range(n_b))
    ):
        return False, "UNMEASURED", "incomplete_or_tampered_timing_output_parity_coverage"

    # Strict input side-effect parity validation
    se_ok_s, se_passed, se_err = _validate_side_effect_rec(se)
    if not se_ok_s:
        return False, "UNMEASURED", se_err

    # Strict dtype x status FP32 reference state machine + baseline_low_vs_fp32 validation
    if not isinstance(f32, dict) or str(f32.get("status") or "") not in _VALID_FP32_STATUSES:
        return False, "UNMEASURED", "missing_or_invalid_fp32_reference_record"
    f32_stat = str(f32["status"])
    if parsed_env_tdt == torch.float64:
        allowed_f32_for_dt = frozenset({"SKIPPED_HIGHER_PRECISION_FP64", "INTERNAL_DOWNCAST_UNVERIFIED"})
    elif parsed_env_tdt == torch.float32:
        allowed_f32_for_dt = frozenset({"IDENTICAL_TO_SAME_DTYPE", "PASSED", "FAILED", "UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED", "ERROR"})
    else:
        allowed_f32_for_dt = frozenset({"PASSED", "FAILED", "UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED", "ERROR"})
    if f32_stat not in allowed_f32_for_dt:
        return False, "UNMEASURED", f"illegal_fp32_reference_status({f32_stat!r}_for_{parsed_env_tdt})"

    if f32_stat in ("SKIPPED_HIGHER_PRECISION_FP64", "IDENTICAL_TO_SAME_DTYPE", "UNSUPPORTED", "ERROR") and base_low_f32 is not None:
        return False, "UNMEASURED", f"unexpected_baseline_low_vs_fp32_on_fp32_{f32_stat.lower()}_record"
    if f32_stat in ("PASSED", "FAILED") and base_low_f32 is None:
        return False, "UNMEASURED", f"missing_baseline_low_vs_fp32_for_dedicated_fp32_{f32_stat.lower()}"
    bl_passed: bool | None = None
    if base_low_f32 is not None:
        bl_ok_s, bl_p_val, bl_err = _validate_leaf_parity_record(
            base_low_f32, name="baseline_low_vs_fp32", rtol=par_rtol, atol=par_atol
        )
        if not bl_ok_s:
            return False, "UNMEASURED", bl_err
        bl_passed = bl_p_val
    exp_base_drift = bool(base_low_f32 is not None and bl_passed is False)
    if par.get("baseline_fp32_drift") is not exp_base_drift:
        return False, "UNMEASURED", "missing_or_contradictory_baseline_fp32_drift_flag"

    _fp32_numeric_evidence_keys = frozenset(
        {
            "n_tensors",
            "unique_tensor_pairs_compared",
            "n_elements_compared",
            "n_numeric_non_tensor_leaves",
            "n_metadata_leaves",
            "n_non_tensor_leaves",
            "output_alias_consistent",
            "output_storage_alias_consistent",
            "max_abs_diff",
            "max_rel_diff",
            "max_norm_violation",
            "has_nan_or_inf",
            "diff_overflow",
        }
    )
    if f32_stat == "SKIPPED_HIGHER_PRECISION_FP64":
        if f32.get("output_precision_verified") is not True or not isinstance(f32.get("passed"), bool) or f32["passed"] is not sd_passed:
            return False, "UNMEASURED", "invalid_fp64_skip_for_dtype_or_unverified_precision"
        if any(k in f32 for k in _fp32_numeric_evidence_keys):
            return False, "UNMEASURED", "contradictory_numeric_evidence_on_fp64_skip_record"
    elif f32_stat == "IDENTICAL_TO_SAME_DTYPE":
        if f32.get("output_precision_verified") is not True:
            return False, "UNMEASURED", "missing_or_false_output_precision_verified_on_identical_fp32"
        f32_ok_s, f32_p, f32_err = _validate_leaf_parity_record(f32, name="fp32_reference", rtol=par_rtol, atol=par_atol)
        if not f32_ok_s or f32_p is not sd_passed:
            return False, "UNMEASURED", f32_err if not f32_ok_s else "contradictory_identical_fp32_passed"
        for cmp_k in (
            "reason",
            "n_tensors",
            "unique_tensor_pairs_compared",
            "n_elements_compared",
            "n_numeric_non_tensor_leaves",
            "n_non_tensor_leaves",
            "n_metadata_leaves",
            "output_alias_consistent",
            "output_storage_alias_consistent",
            "max_abs_diff",
            "max_rel_diff",
            "max_norm_violation",
            "has_nan_or_inf",
            "diff_overflow",
        ):
            if f32.get(cmp_k) != sd.get(cmp_k):
                return False, "UNMEASURED", f"identical_fp32_diverges_from_same_dtype({cmp_k})"
    elif f32_stat == "PASSED":
        if f32.get("output_precision_verified") is not True:
            return False, "UNMEASURED", "missing_or_false_output_precision_verified_on_fp32_passed"
        f32_ok_s, f32_p, f32_err = _validate_leaf_parity_record(f32, name="fp32_reference", rtol=par_rtol, atol=par_atol)
        if not f32_ok_s or f32_p is not True:
            return False, "UNMEASURED", f32_err if not f32_ok_s else "contradictory_fp32_passed_false"
    elif f32_stat == "FAILED":
        f32_ok_s, f32_p, f32_err = _validate_leaf_parity_record(f32, name="fp32_reference", rtol=par_rtol, atol=par_atol)
        if not f32_ok_s or f32_p is not False:
            return False, "UNMEASURED", f32_err if not f32_ok_s else "contradictory_fp32_failed_passed_flag"
    elif f32_stat == "ERROR":
        if f32.get("passed") is not False:
            return False, "UNMEASURED", "contradictory_fp32_error_passed_flag"
        if any(k in f32 for k in _fp32_numeric_evidence_keys) or f32.get("output_precision_verified") is True:
            return False, "UNMEASURED", "contradictory_numeric_evidence_on_fp32_error_record"
    elif f32_stat in ("UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED"):
        if f32.get("passed") is not None:
            return False, "UNMEASURED", "contradictory_fp32_unverified_passed_flag"
        if any(k in f32 for k in _fp32_numeric_evidence_keys):
            return False, "UNMEASURED", f"contradictory_numeric_evidence_on_fp32_{f32_stat.lower()}_record"
        if f32_stat == "UNSUPPORTED" and "output_precision_verified" in f32:
            return False, "UNMEASURED", "contradictory_output_precision_verified_on_fp32_unsupported_record"
        if f32_stat == "INTERNAL_DOWNCAST_UNVERIFIED" and "output_precision_verified" in f32 and f32["output_precision_verified"] is not False:
            return False, "UNMEASURED", "contradictory_output_precision_verified_on_fp32_downcast_record"

    # Re-derive exact ground-truth parity status from verified leaf evidence (explicitly surfacing baseline FP32 drift; kills R7 P1-08!)
    if (not sd_passed) or (not pw_passed) or (not tp_passed) or (not se_passed) or f32_stat in ("FAILED", "ERROR"):
        derived_passed = False
        derived_pstat = "FAILED"
    elif f32_stat in ("UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED"):
        derived_passed = True
        derived_pstat = "PASSED_SAME_DTYPE_ONLY"
    elif exp_base_drift:
        derived_passed = True
        derived_pstat = "PASSED_BASELINE_FP32_DRIFT"
    else:
        derived_passed = True
        derived_pstat = "PASSED"

    # Reject internal AND top-level contradictions in forged reports!
    if (
        passed_decl is not derived_passed
        or p_stat != derived_pstat
        or bench_rep["parity_passed"] is not derived_passed
        or bench_rep["parity_status"] != derived_pstat
    ):
        return False, "UNMEASURED", f"contradictory_parity_record(declared={passed_decl}/{p_stat}, derived={derived_passed}/{derived_pstat})"

    exp_dec = _evaluate_bench_decision(
        check_parity=True,
        parity_ok=derived_passed,
        parity_status=derived_pstat,
        timing_valid=True,
        iters=n_b,
        ab_ba_balanced=is_bal,
        n_balanced_blocks=n_blk,
        target_isolation=target_iso,
        max_regression_pct=max_reg_f,
        regression_pct_raw=reg_raw,
        speedup_ci95_x_raw=sp_ci_raw,
        regression_ci95_pct_raw=reg_ci_raw,
        conflicting_metrics=pc["conflicting_metrics"],
        sign_test_p=sign_p_val,
        sign_pos=s_pos,
        sign_neg=s_neg,
        regression_pct_frac=exp_reg_frac,
        regression_ci95_frac=exp_reg_ci_frac,
        workload_bound=internal_workload_bound,
    )
    dec_ok, dec_err = _verify_all_decisions(exp_dec)
    if not dec_ok:
        return False, "UNMEASURED", dec_err

    if not derived_passed:
        return True, "MEASURED_PARITY_FAILED", "parity_failed"
    if target_iso != "ISOLATED_CLONE":
        return True, "MEASURED_UNISOLATED_CALLABLE", "unisolated_callable_target"
    if unbound_workload:
        return True, "MEASURED_UNBOUND_WORKLOAD", "plan_or_callable_missing_verifiable_workload_or_layout_identity"
    if baseline_only_bound:
        return True, "MEASURED_BASELINE_ONLY_BOUND", "baseline_and_input_bound_but_expected_plan_lacks_candidate_identity"
    if derived_pstat == "PASSED_SAME_DTYPE_ONLY":
        return True, "MEASURED_SAME_DTYPE_ONLY", f"fp32_reference_{f32_stat.lower()}"
    if derived_pstat == "PASSED_BASELINE_FP32_DRIFT":
        return True, "MEASURED_BASELINE_FP32_DRIFT", "baseline_low_vs_fp32_failed"
    return True, "MEASURED", "verified_paired_measurement"


def attach_bench_to_plan(
    plan: dict[str, Any],
    bench_rep: dict[str, Any],
    *,
    expected_candidate: Any | None = None,
) -> dict[str, Any]:
    """Attach a validated `benchmark_pair` report to an `optimize_module` plan without allowing fake candidate-bound MEASURED."""
    out = copy.deepcopy(plan)
    ext = dict(out.get("external_evidence") or {})
    ext["paired_benchmark"] = copy.deepcopy(bench_rep)
    out["external_evidence"] = ext

    exp_wl = copy.deepcopy(out.get("workload_identity")) if isinstance(out.get("workload_identity"), dict) else None
    candidate_plan_conflict: str | None = None
    if exp_wl is not None and expected_candidate is not None:
        _, dk_plan = _parse_bench_dtype_strict(out.get("dtype") or exp_wl.get("dtype_canonical") or "fp32")
        c_dig, c_cnt, c_kind = _module_structure_fingerprint(expected_candidate, dk_plan)
        c_cls = type(expected_candidate).__qualname__
        # NEVER overwrite existing plan candidate identity: check digest, class, param_count, AND identity_kind first! (Kills R6 P0-04 & R10 P2-09!)
        existing_dig = exp_wl.get("candidate_structure_digest")
        existing_cls = exp_wl.get("candidate_class")
        existing_cnt = exp_wl.get("candidate_param_count")
        existing_kind = exp_wl.get("candidate_identity_kind")
        if existing_dig is not None and (not isinstance(existing_dig, str) or existing_dig != c_dig):
            candidate_plan_conflict = "expected_candidate_structure_conflicts_with_plan_workload_identity"
        elif existing_cls is not None and (not isinstance(existing_cls, str) or existing_cls != c_cls):
            candidate_plan_conflict = f"expected_candidate_class_conflicts_with_plan({c_cls!r}_vs_{existing_cls!r})"
        elif existing_cnt is not None and (isinstance(existing_cnt, bool) or not isinstance(existing_cnt, int) or existing_cnt != c_cnt):
            candidate_plan_conflict = f"expected_candidate_param_count_conflicts_with_plan({c_cnt!r}_vs_{existing_cnt!r})"
        elif existing_kind is not None and (not isinstance(existing_kind, str) or (existing_kind != "unspecified" and existing_kind != c_kind)):
            candidate_plan_conflict = f"expected_candidate_identity_kind_conflicts_with_plan({c_kind!r}_vs_{existing_kind!r})"
        else:
            if existing_cls is None:
                exp_wl["candidate_class"] = c_cls
            if existing_dig is None:
                exp_wl["candidate_identity_kind"] = c_kind
                exp_wl["candidate_structure_digest"] = c_dig
                exp_wl["candidate_param_count"] = c_cnt

    if candidate_plan_conflict is not None:
        b_ok, derived_tier, reason = False, "UNMATCHED_WORKLOAD", candidate_plan_conflict
    else:
        b_ok, derived_tier, reason = validate_bench_report(
            bench_rep,
            expected_device=out.get("device"),
            expected_dtype=out.get("dtype"),
            expected_workload=exp_wl,
            require_workload_binding=True,
        )
    ev = dict(out.get("evidence_tiers") or {})
    # Never write a MEASURED* tier when validation failed!
    if b_ok and derived_tier in _VALID_EVIDENCE_TIERS:
        ev["paired_candidate_speedup"] = derived_tier
    elif derived_tier == "UNMATCHED_WORKLOAD":
        ev["paired_candidate_speedup"] = "UNMATCHED_WORKLOAD"
    else:
        ev["paired_candidate_speedup"] = "UNMEASURED"
    out["evidence_tiers"] = ev
    # Preserve original baseline-only plan identity AND persist validated candidate-bound identity so re-validation is self-contained & reproducible (kills R11 P2-08!)
    if exp_wl is not None and expected_candidate is not None and candidate_plan_conflict is None and b_ok:
        if "plan_workload_identity" not in out and isinstance(out.get("workload_identity"), dict):
            out["plan_workload_identity"] = copy.deepcopy(out["workload_identity"])
        out["workload_identity"] = copy.deepcopy(exp_wl)
    ext["paired_benchmark_validation"] = {
        "valid": b_ok,
        "derived_evidence_tier": ev["paired_candidate_speedup"],
        "reason": reason,
        "validated_workload_identity": copy.deepcopy(exp_wl) if (b_ok and exp_wl is not None and candidate_plan_conflict is None) else None,
    }
    return _sanitize_json(out)


def format_bench_report(rep: dict[str, Any]) -> str:
    """Format a `benchmark_pair` output directly from raw verified floats where available."""
    if not rep.get("ok"):
        return f"[Bench] ABORTED: {rep.get('reason', 'unknown error')}"
    env = rep["environment"]
    b = rep["baseline_us"]
    c = rep["candidate_us"]
    p = rep["paired_comparison"]
    par = rep["parity"]
    timing_ok = bool(p.get("timing_valid", True))
    if timing_ok:
        sp_val = p.get("speedup_median_x_raw") if p.get("speedup_median_x_raw") is not None else p.get("speedup_median_x")
        sp_s = f"{float(sp_val):.3f}x" if sp_val is not None else "n/a"
        sp_ci = p.get("speedup_ci95_x_raw") or p.get("speedup_ci95_x")
        ci_s = f"[{float(sp_ci[0]):.3f}x, {float(sp_ci[1]):.3f}x]" if sp_ci else "n/a"
        reg_val = p.get("regression_pct_raw") if p.get("regression_pct_raw") is not None else p.get("regression_pct")
        reg_s = f"{float(reg_val):+.2f}%" if reg_val is not None else "n/a"
        perf_line = f"  Primary Speedup (↑): {sp_s} (95% CI {ci_s}) | Median Regression (↓): {reg_s} | speedup_valid={rep.get('speedup_valid')}"
    else:
        t_reason = p.get("reason") or "timing_invalid"
        perf_line = f"  Primary Speedup (↑): N/A (timing_valid=False; reason={t_reason}) | Median Regression (↓): N/A | speedup_valid=False"
    def _fmt_us(v: Any) -> str:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return f"{float(v):.2f} us"
        return "n/a"

    b_med = b.get("median_us_raw") if b.get("median_us_raw") is not None else b.get("median_us")
    b_mean = b.get("mean_us_raw") if b.get("mean_us_raw") is not None else b.get("mean_us")
    c_med = c.get("median_us_raw") if c.get("median_us_raw") is not None else c.get("median_us")
    c_mean = c.get("mean_us_raw") if c.get("mean_us_raw") is not None else c.get("mean_us")
    lines = [
        f"[Bench] {rep['label_baseline']} vs {rep['label_candidate']} on {env['device_name']} ({env['dtype']})",
        f"  Verdict : {rep['verdict']} (perf={rep.get('performance_verdict')}, parity={rep.get('parity_status')}, reg_gate={rep.get('regression_gate_status')}) | Gate={'PASS' if rep['gate_passed'] else 'FAIL'} (point={'PASS' if rep.get('point_gate_passed') else 'FAIL'}, ci={'PASS' if rep.get('confidence_gate_passed') else 'FAIL'}) | Evidence={rep['evidence_tier']}",
        f"  Protocol: n={b['n']} interleaved (AB={env.get('ab_pairs')}, BA={env.get('ba_pairs')}, blocks={p.get('n_balanced_blocks')}) | cache_perturb={env.get('cache_perturbation_status')} ({env['l2_flush_bytes']//(1024*1024)} MiB) | seed={env['seed']}",
        f"  Baseline  (↓): median={_fmt_us(b_med)} | mean={_fmt_us(b_mean)} | p95={_fmt_us(b.get('p95_us'))} | worst={_fmt_us(b.get('worst_us'))}",
        f"  Candidate (↓): median={_fmt_us(c_med)} | mean={_fmt_us(c_mean)} | p95={_fmt_us(c.get('p95_us'))} | worst={_fmt_us(c.get('worst_us'))}",
        perf_line,
    ]
    if par.get("checked"):
        sd = par.get("same_dtype") or {}
        f32 = par.get("fp32_reference") or {}
        drift_note = " | WARNING: baseline_low_vs_fp32 FAILED" if par.get("baseline_fp32_drift") else ""
        lines.append(
            f"  Parity Gate  : status={par.get('status')} (rtol={par['rtol']}, atol={par['atol']}) | "
            f"same_dtype max_abs={sd.get('max_abs_diff')} | fp32_ref={f32.get('status')} max_abs={f32.get('max_abs_diff')}{drift_note}"
        )
    else:
        lines.append("  Parity Gate  : SKIPPED (--no-parity; numerical equivalence not verified; speedup_valid=False)")
    return "\n".join(lines)
