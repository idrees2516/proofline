"""
Analytical registry and meta-trace guards for custom CUDA/Triton extensions and black-box modules.

Allows FakeTensorMode / DAG tracing to seamlessly cross custom C++/CUDA/Triton boundaries
(such as Mamba/VMamba `selective_scan_fn`, `cross_scan_fn`, `cross_merge_fn`, Mamba-2 chunk scan,
and external `flash_attn_func`) without requiring a GPU or falling back to slow/unfused Python loops,
while preserving exact tensor lineage, fused HBM traffic, and stage/DAG dependencies.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import inspect
import numbers
import sys
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn

_ACTIVE_TRACER: contextvars.ContextVar[Any] = contextvars.ContextVar("proofline_active_tracer", default=None)
_TRACER_PAUSED: contextvars.ContextVar[bool] = contextvars.ContextVar("proofline_tracer_paused", default=False)


@dataclass(frozen=True)
class DynamicTracePolicy:
    """Fallback policy when meta tracing encounters data-dependent ops (.item(), nonzero, bool mask)."""

    nonzero_ratio: float = 0.5
    scalar_default: int | float | bool = 1


_DYNAMIC_POLICY: contextvars.ContextVar[DynamicTracePolicy] = contextvars.ContextVar(
    "proofline_dynamic_policy", default=DynamicTracePolicy()
)


@contextlib.contextmanager
def dynamic_trace_context(
    nonzero_ratio: float = 0.5,
    scalar_default: int | float | bool = 1,
) -> Iterator[DynamicTracePolicy]:
    """Configure assumed selectivity ratio for data-dependent ops (`nonzero`, `where`, `.item()`) on meta."""
    pol = DynamicTracePolicy(nonzero_ratio=max(0.0, min(1.0, float(nonzero_ratio))), scalar_default=scalar_default)
    tok = _DYNAMIC_POLICY.set(pol)
    try:
        yield pol
    finally:
        _DYNAMIC_POLICY.reset(tok)


def get_dynamic_trace_policy() -> DynamicTracePolicy:
    return _DYNAMIC_POLICY.get()


@contextlib.contextmanager
def bind_active_tracer(tracer: Any) -> Iterator[Any]:
    tok = _ACTIVE_TRACER.set(tracer)
    ptok = _TRACER_PAUSED.set(False)
    try:
        yield tracer
    finally:
        _TRACER_PAUSED.reset(ptok)
        _ACTIVE_TRACER.reset(tok)


@contextlib.contextmanager
def pause_active_tracer() -> Iterator[None]:
    tok = _TRACER_PAUSED.set(True)
    try:
        yield
    finally:
        _TRACER_PAUSED.reset(tok)


def get_active_tracer() -> Any | None:
    if _TRACER_PAUSED.get():
        return None
    return _ACTIVE_TRACER.get()


def is_tracer_paused() -> bool:
    return bool(_TRACER_PAUSED.get())


@dataclass(frozen=True)
class CustomOpCost:
    """Analytical hardware work and memory traffic for a single fused custom operator."""

    name: str
    kind: str = "custom"
    flops_fwd: float = 0.0
    bytes_read: int | None = None
    bytes_write: int | None = None
    kernels: int = 1
    serial_steps: float = 1.0
    bwd_dx_ratio: float = 2.0
    bwd_dw_ratio: float = 0.5
    sram_hk_bytes_fwd: float | None = None
    unit_flops: dict[str, float] | None = None
    is_builtin_aten: bool = False
    extra_attrs: dict[str, Any] | None = None


_CANONICAL_DECOMPOSE_REFS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "proofline_canonical_decompose_refs", default=False
)


@contextlib.contextmanager
def decompose_custom_refs_context(enabled: bool = True) -> Iterator[None]:
    tok = _CANONICAL_DECOMPOSE_REFS.set(bool(enabled))
    try:
        yield
    finally:
        _CANONICAL_DECOMPOSE_REFS.reset(tok)


def should_decompose_custom_refs() -> bool:
    return bool(_CANONICAL_DECOMPOSE_REFS.get())


@dataclass(frozen=True)
class CustomOpSpec:
    """Specification for intercepting a custom Python/CUDA/Triton callable during meta tracing."""

    name: str
    meta_fn: Callable[..., Any]
    cost_fn: Callable[..., CustomOpCost]
    match_names: tuple[str, ...] = ()
    ref_fn: Callable[..., Any] | None = None


@dataclass(frozen=True)
class CustomModuleSpec:
    """Specification for intercepting an entire opaque nn.Module class during meta tracing."""

    name: str
    meta_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any]
    cost_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], CustomOpCost]
    match_types: tuple[type, ...] = ()
    match_class_names: tuple[str, ...] = ()


_GLOBAL_CUSTOM_OPS: dict[str, CustomOpSpec] = {}
_GLOBAL_CUSTOM_MODULES: dict[str, CustomModuleSpec] = {}


def register_custom_op(
    spec_or_name: CustomOpSpec | str,
    meta_fn: Callable[..., Any] | None = None,
    cost_fn: Callable[..., CustomOpCost] | None = None,
    *,
    match_names: Sequence[str] = (),
    ref_fn: Callable[..., Any] | None = None,
) -> CustomOpSpec:
    """Register a custom operator analytical handler globally."""
    if isinstance(spec_or_name, CustomOpSpec):
        spec = spec_or_name
    else:
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering by name")
        names = tuple(dict.fromkeys([spec_or_name, *match_names]))
        spec = CustomOpSpec(name=spec_or_name, meta_fn=meta_fn, cost_fn=cost_fn, match_names=names, ref_fn=ref_fn)
    if not spec.match_names:
        spec = CustomOpSpec(
            name=spec.name,
            meta_fn=spec.meta_fn,
            cost_fn=spec.cost_fn,
            match_names=(spec.name,),
            ref_fn=spec.ref_fn,
        )
    _GLOBAL_CUSTOM_OPS[spec.name] = spec
    return spec


def unregister_custom_op(name: str) -> None:
    """Remove a previously registered custom operator by name."""
    _GLOBAL_CUSTOM_OPS.pop(name, None)


def list_custom_ops() -> list[str]:
    """Return sorted names of registered custom operator handlers."""
    return sorted(_GLOBAL_CUSTOM_OPS.keys())


def register_custom_module(
    spec_or_cls: CustomModuleSpec | type | str,
    meta_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any] | None = None,
    cost_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], CustomOpCost] | None = None,
) -> CustomModuleSpec:
    """Register an opaque nn.Module analytical handler globally."""
    if isinstance(spec_or_cls, CustomModuleSpec):
        spec = spec_or_cls
    elif isinstance(spec_or_cls, type):
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering a module class")
        spec = CustomModuleSpec(
            name=spec_or_cls.__name__,
            meta_fn=meta_fn,
            cost_fn=cost_fn,
            match_types=(spec_or_cls,),
            match_class_names=(spec_or_cls.__name__,),
        )
    else:
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering a module name")
        spec = CustomModuleSpec(
            name=str(spec_or_cls),
            meta_fn=meta_fn,
            cost_fn=cost_fn,
            match_class_names=(str(spec_or_cls),),
        )
    _GLOBAL_CUSTOM_MODULES[spec.name] = spec
    return spec


def unregister_custom_module(name: str) -> None:
    _GLOBAL_CUSTOM_MODULES.pop(name, None)


def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_tensors(val)


def _tensor_nbytes(t: torch.Tensor) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _dedup_tensor_bytes(tensors: Sequence[torch.Tensor]) -> int:
    seen: dict[int, int] = {}
    for t in tensors:
        try:
            key = int(t._typed_storage()._cdata) if t.device.type != "meta" else id(t)
        except Exception:
            key = id(t)
        nb = _tensor_nbytes(t)
        seen[key] = max(seen.get(key, 0), nb)
    return sum(seen.values())


def _is_int_shape(obj: Any) -> bool:
    return isinstance(obj, (tuple, list)) and len(obj) > 0 and all(
        isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in obj
    )


def _materialize_one_meta(
    item: Any,
    target_dtype: torch.dtype,
    complex_target: torch.dtype,
    *,
    preserve_requires_grad: bool = False,
) -> Any:
    if torch.is_tensor(item):
        if item.is_complex():
            dt = complex_target
        elif item.is_floating_point():
            dt = target_dtype
        else:
            dt = item.dtype
        rg = bool(preserve_requires_grad and item.requires_grad and (dt.is_floating_point or dt.is_complex))
        return torch.empty(item.shape, device="meta", dtype=dt, requires_grad=rg)
    if _is_int_shape(item):
        return torch.empty(*(int(d) for d in item), device="meta", dtype=target_dtype)
    if isinstance(item, tuple):
        return tuple(
            _materialize_one_meta(v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad)
            for v in item
        )
    if isinstance(item, list):
        return [
            _materialize_one_meta(v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad)
            for v in item
        ]
    if isinstance(item, Mapping):
        return {
            k: _materialize_one_meta(v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad)
            for k, v in item.items()
        }
    return item


def materialize_meta_inputs(
    input_spec: Any,
    target_dtype: torch.dtype,
    *,
    preserve_requires_grad: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Convert flexible `input_spec` (shape tuple, Tensor, multi-arg tuple/list, kwargs dict, or (args, kwargs)) onto meta."""
    complex_target = torch.complex128 if target_dtype == torch.float64 else torch.complex64
    if torch.is_tensor(input_spec) or _is_int_shape(input_spec):
        return (
            _materialize_one_meta(
                input_spec, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            ),
        ), {}
    if isinstance(input_spec, Mapping):
        return (), {
            str(k): _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for k, v in input_spec.items()
        }
    if isinstance(input_spec, (tuple, list)):
        if (
            len(input_spec) == 2
            and isinstance(input_spec[0], (tuple, list))
            and not _is_int_shape(input_spec[0])
            and isinstance(input_spec[1], Mapping)
        ):
            pos = tuple(
                _materialize_one_meta(
                    v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
                )
                for v in input_spec[0]
            )
            kw = {
                str(k): _materialize_one_meta(
                    v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
                )
                for k, v in input_spec[1].items()
            }
            return pos, kw
        return tuple(
            _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for v in input_spec
        ), {}
    return (input_spec,), {}


def cast_module_for_meta(
    model: nn.Module,
    target_dtype: torch.dtype,
    *,
    training: bool = False,
) -> nn.Module:
    """Zero-copy deep-copy of a module onto `meta` while preserving weight tying, complex, and integer dtypes.

    Pre-populates `deepcopy`'s memo table with zero-byte `meta` clones of every parameter,
    buffer, and direct tensor attribute BEFORE copying the module tree, so:
    - Real CPU/GPU weights are NEVER duplicated in RAM (0-byte clone even for 70B+ models);
    - Weight tying (`lm_head.weight is embed.weight`) is preserved identically;
    - Real floating-point tensors convert to `target_dtype`, complex stays `complex64`/`complex128`,
      and integer/boolean index tensors stay untouched;
    - Sets module mode via `.train(bool(training))` (`training=False` preserves legacy `.eval()` behavior).
    """
    m_src = getattr(model, "_orig_mod", model)
    want_train = bool(training)
    complex_target = torch.complex128 if target_dtype == torch.float64 else torch.complex64

    def _target_dt(t: torch.Tensor) -> torch.dtype:
        if t.is_complex():
            return complex_target
        if t.is_floating_point():
            return target_dtype
        return t.dtype

    memo: dict[int, Any] = {}

    def _prime_meta(obj: Any) -> None:
        if torch.is_tensor(obj):
            tid = id(obj)
            if tid in memo:
                return
            meta_t = torch.empty(obj.shape, device="meta", dtype=_target_dt(obj))
            # Non-float/complex dtypes (int8/uint8 traces) cannot carry requires_grad;
            # keep Parameter identity (so param-vs-activation accounting still works)
            # while forcing requires_grad=False for non-differentiable dtypes.
            rg_ok = bool(meta_t.is_floating_point() or meta_t.is_complex())
            memo[tid] = (
                nn.Parameter(meta_t, requires_grad=bool(obj.requires_grad and rg_ok))
                if isinstance(obj, nn.Parameter)
                else meta_t
            )
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                if torch.is_tensor(item):
                    _prime_meta(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                if torch.is_tensor(item):
                    _prime_meta(item)

    for mod in m_src.modules():
        for p in mod._parameters.values():
            if p is not None:
                _prime_meta(p)
        for b in mod._buffers.values():
            if b is not None:
                _prime_meta(b)
        for val in mod.__dict__.values():
            if torch.is_tensor(val) or isinstance(val, (tuple, list, dict)):
                _prime_meta(val)

    try:
        m_copy = copy.deepcopy(m_src, memo).train(want_train)
    except Exception:
        try:
            m_copy = copy.deepcopy(model, memo).train(want_train)
        except Exception:
            m_copy = copy.deepcopy(model).train(want_train)

    try:
        for mod in m_copy.modules():
            for k, p in list(mod._parameters.items()):
                if p is None:
                    continue
                dt = _target_dt(p)
                if p.device.type != "meta" or p.dtype != dt:
                    mod._parameters[k] = nn.Parameter(
                        torch.empty(p.shape, device="meta", dtype=dt), requires_grad=p.requires_grad
                    )
            for k, b in list(mod._buffers.items()):
                if b is None:
                    continue
                dt = _target_dt(b)
                if b.device.type != "meta" or b.dtype != dt:
                    mod._buffers[k] = torch.empty(b.shape, device="meta", dtype=dt)
            w_param = mod._parameters.get("weight")
            if w_param is not None and w_param.is_floating_point():
                def _align_in_dtype(m: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
                    w = m._parameters.get("weight")
                    if (
                        w is not None
                        and inputs
                        and torch.is_tensor(inputs[0])
                        and inputs[0].is_floating_point()
                        and inputs[0].dtype != w.dtype
                    ):
                        return (inputs[0].to(w.dtype), *inputs[1:])
                    return None

                mod.register_forward_pre_hook(_align_in_dtype)
        return m_copy
    except Exception:
        try:
            return copy.deepcopy(m_src, memo).train(want_train).to(device="meta", dtype=target_dtype)
        except Exception:
            return copy.deepcopy(model).train(want_train)


@contextlib.contextmanager
def meta_trace_guards(target_dtype: torch.dtype = torch.float32) -> Iterator[None]:
    """Guard common PyTorch device/autocast idioms that otherwise fail on `meta` tensors.

    1. `torch.autocast(x.device.type, ...)` raises `RuntimeError('unsupported scalarType')`
       when `x.device.type == 'meta'` because `torch.get_autocast_dtype('meta')` is undefined.
    2. `with torch.cuda.device(x.device):` raises `ValueError('Expected a cuda device, but got: meta')`
       inside custom Triton/CUDA wrappers (e.g., 2D cross-scan wrappers).
    """
    orig_autocast_cls = torch.amp.autocast_mode.autocast
    orig_autocast_init = orig_autocast_cls.__init__
    orig_cuda_device = torch.cuda.device

    safe_amp_dtype = target_dtype if target_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16

    def _patched_autocast_init(
        self: Any,
        device_type: str,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
        cache_enabled: bool | None = None,
    ) -> None:
        if device_type == "meta" or not isinstance(device_type, str):
            device_type = "cuda"
            if dtype is None:
                dtype = safe_amp_dtype
        orig_autocast_init(self, device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    class _SafeCudaDeviceCtx:
        def __init__(self, device: Any) -> None:
            is_meta = False
            if isinstance(device, torch.device) and device.type == "meta":
                is_meta = True
            elif isinstance(device, str) and device.startswith("meta"):
                is_meta = True
            elif torch.is_tensor(device) and device.device.type == "meta":
                is_meta = True
            self._inner = contextlib.nullcontext() if is_meta else orig_cuda_device(device)

        def __enter__(self) -> Any:
            return self._inner.__enter__()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

    orig_autocast_cls.__init__ = _patched_autocast_init  # type: ignore[method-assign]
    torch.cuda.device = _SafeCudaDeviceCtx  # type: ignore[assignment]
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    sdpa_spec = _GLOBAL_CUSTOM_OPS.get("scaled_dot_product_attention")
    if sdpa_spec is not None:
        torch.nn.functional.scaled_dot_product_attention = _make_op_wrapper(sdpa_spec, orig_sdpa)  # type: ignore[assignment]
    from .auto_custom import triton_meta_guard

    try:
        with triton_meta_guard():
            yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = orig_sdpa  # type: ignore[assignment]
        orig_autocast_cls.__init__ = orig_autocast_init  # type: ignore[method-assign]
        torch.cuda.device = orig_cuda_device  # type: ignore[assignment]


def _make_op_wrapper(spec: CustomOpSpec, orig_callable: Any = None) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            if orig_callable is not None:
                return orig_callable(*args, **kwargs)
            with pause_active_tracer():
                return spec.meta_fn(*args, **kwargs)

        if should_decompose_custom_refs() and spec.ref_fn is not None:
            return spec.ref_fn(*args, **kwargs)

        in_tensors = list(_iter_tensors((args, kwargs)))
        any_meta = any(t.device.type == "meta" for t in in_tensors)
        if not any_meta and in_tensors and orig_callable is not None:
            # Not on meta/FakeTensor; still allow custom recording if tracer active on meta
            pass

        with pause_active_tracer():
            out = spec.meta_fn(*args, **kwargs)
            cost = spec.cost_fn(*args, out=out, **kwargs)

        tracer.record_custom_op(cost, in_tensors, out)
        return out

    _wrapped.__proofline_wrapped__ = True  # type: ignore[attr-defined]
    _wrapped.__name__ = spec.name
    return _wrapped


def _make_module_forward_wrapper(spec: CustomModuleSpec, mod: nn.Module, orig_forward: Callable[..., Any]) -> Callable[..., Any]:
    def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            return orig_forward(*args, **kwargs)
        in_tensors = list(_iter_tensors((args, kwargs)))
        param_tensors = [p for p in mod.parameters() if p is not None]
        with pause_active_tracer():
            out = spec.meta_fn(mod, args, kwargs)
            cost = spec.cost_fn(mod, args, kwargs, out)
        tracer.record_custom_op(cost, [*in_tensors, *param_tensors], out)
        return out

    _wrapped_forward.__proofline_wrapped__ = True  # type: ignore[attr-defined]
    return _wrapped_forward


def _normalize_extra_ops(
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None,
) -> tuple[dict[str, CustomOpSpec], dict[int, CustomOpSpec]]:
    by_name: dict[str, CustomOpSpec] = {}
    by_obj_id: dict[int, CustomOpSpec] = {}
    for spec in _GLOBAL_CUSTOM_OPS.values():
        for nm in spec.match_names or (spec.name,):
            by_name[nm] = spec

    if custom_ops is None:
        return by_name, by_obj_id

    if isinstance(custom_ops, Mapping):
        for key, spec in custom_ops.items():
            if not isinstance(spec, CustomOpSpec):
                raise TypeError(f"Expected CustomOpSpec, got {type(spec)!r}")
            if isinstance(key, str):
                by_name[key] = spec
                for nm in spec.match_names:
                    by_name[nm] = spec
            else:
                by_obj_id[id(key)] = spec
                for nm in spec.match_names:
                    by_name[nm] = spec
    else:
        for spec in custom_ops:
            for nm in spec.match_names or (spec.name,):
                by_name[nm] = spec
    return by_name, by_obj_id


def _normalize_extra_modules(
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None,
) -> list[CustomModuleSpec]:
    specs = list(_GLOBAL_CUSTOM_MODULES.values())
    if custom_modules is None:
        return specs
    if isinstance(custom_modules, Mapping):
        for key, spec in custom_modules.items():
            if isinstance(key, type) and key not in spec.match_types:
                spec = CustomModuleSpec(
                    name=spec.name,
                    meta_fn=spec.meta_fn,
                    cost_fn=spec.cost_fn,
                    match_types=(*spec.match_types, key),
                    match_class_names=(*spec.match_class_names, key.__name__),
                )
            elif isinstance(key, str) and key not in spec.match_class_names:
                spec = CustomModuleSpec(
                    name=spec.name,
                    meta_fn=spec.meta_fn,
                    cost_fn=spec.cost_fn,
                    match_types=spec.match_types,
                    match_class_names=(*spec.match_class_names, key),
                )
            specs.append(spec)
    else:
        specs.extend(custom_modules)
    return specs


def _is_torch_or_stdlib_dict(gdict: dict[str, Any]) -> bool:
    mod_name = str(gdict.get("__name__", ""))
    if not mod_name:
        return False
    return mod_name == "builtins" or mod_name.startswith(("torch.", "torch._", "_")) and mod_name.startswith("torch")


@contextlib.contextmanager
def intercept_custom_ops(
    model: nn.Module | None = None,
    *,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    enabled: bool = True,
) -> Iterator[None]:
    """Temporarily intercept registered custom CUDA/Triton callables and opaque modules.

    Scans the target `model`'s method `__globals__`, instance callable attributes (including
    `functools.partial` bindings), `torch.autograd.Function` subclasses, and relevant
    non-PyTorch loaded modules, restoring all bindings deterministically upon exit.
    """
    if not enabled:
        yield
        return

    by_name, by_obj_id = _normalize_extra_ops(custom_ops)
    mod_specs = _normalize_extra_modules(custom_modules)
    if not by_name and not by_obj_id and not mod_specs:
        yield
        return

    dict_patches: list[tuple[dict[str, Any], str, Any]] = []
    attr_patches: list[tuple[Any, str, Any]] = []
    seen_dicts: set[int] = set()
    seen_cells: set[int] = set()
    candidate_globals: list[dict[str, Any]] = []
    candidate_cells: list[Any] = []

    def _collect_globals(gdict: Any) -> None:
        if isinstance(gdict, dict) and id(gdict) not in seen_dicts and not _is_torch_or_stdlib_dict(gdict):
            seen_dicts.add(id(gdict))
            candidate_globals.append(gdict)

    def _collect_fn(fn: Any) -> None:
        if not inspect.isfunction(fn):
            return
        _collect_globals(fn.__globals__)
        for cell in fn.__closure__ or ():
            if id(cell) not in seen_cells:
                seen_cells.add(id(cell))
                candidate_cells.append(cell)

    if model is not None:
        # 1. Intercept opaque nn.Module classes on the traced model copy
        for submod in model.modules():
            mcls = type(submod)
            matched_mspec: CustomModuleSpec | None = None
            for mspec in mod_specs:
                if (mspec.match_types and isinstance(submod, mspec.match_types)) or (
                    mcls.__name__ in mspec.match_class_names
                ):
                    matched_mspec = mspec
                    break
            if matched_mspec is not None and not getattr(submod.forward, "__proofline_wrapped__", False):
                orig_fwd = submod.forward
                attr_patches.append((submod, "forward", orig_fwd))
                submod.forward = _make_module_forward_wrapper(matched_mspec, submod, orig_fwd)  # type: ignore[method-assign]
                continue

            # Collect globals & closures from all methods defined on the submodule's MRO
            for cls in mcls.__mro__:
                if cls is nn.Module or cls is object:
                    continue
                for val in vars(cls).values():
                    fn = val.__func__ if isinstance(val, (staticmethod, classmethod)) else val
                    _collect_fn(fn)

            # Check callable attributes stored directly on submodule instances (including functools.partial)
            for attr_k, attr_v in list(vars(submod).items()):
                if attr_k.startswith("_") or getattr(attr_v, "__proofline_wrapped__", False):
                    continue
                if isinstance(attr_v, functools.partial):
                    inner = attr_v.func
                    _collect_fn(inner)
                    spec = by_obj_id.get(id(inner)) or by_name.get(getattr(inner, "__name__", ""))
                    if spec is not None:
                        wrapped_inner = _make_op_wrapper(spec, inner)
                        new_partial = functools.partial(wrapped_inner, *attr_v.args, **attr_v.keywords)
                        attr_patches.append((submod, attr_k, attr_v))
                        setattr(submod, attr_k, new_partial)
                elif callable(attr_v) and not isinstance(attr_v, nn.Module):
                    _collect_fn(attr_v)
                    spec = by_obj_id.get(id(attr_v)) or by_name.get(attr_k) or by_name.get(getattr(attr_v, "__name__", ""))
                    if spec is not None:
                        attr_patches.append((submod, attr_k, attr_v))
                        setattr(submod, attr_k, _make_op_wrapper(spec, attr_v))

    # Also scan loaded user/third-party modules that define matching custom op names
    for sys_mod in list(sys.modules.values()):
        mod_dict = getattr(sys_mod, "__dict__", None)
        if not isinstance(mod_dict, dict):
            continue
        mname = str(mod_dict.get("__name__", ""))
        if mname.startswith(("torch", "builtins", "sys", "os", "typing", "proofline")):
            continue
        if any(k in mod_dict for k in by_name) or (by_obj_id and any(id(v) in by_obj_id for v in mod_dict.values())):
            _collect_globals(mod_dict)

    from .auto_custom import make_auto_autograd_wrapper, make_auto_callable_wrapper

    _SKIP_AUTO_FN_MODULES = (
        "torch",
        "builtins",
        "typing",
        "collections",
        "math",
        "functools",
        "itertools",
        "operator",
        "copy",
        "warnings",
        "logging",
        "os",
        "sys",
        "pathlib",
        "dataclasses",
        "enum",
        "abc",
        "re",
        "json",
        "time",
        "contextlib",
        "inspect",
        "proofline",
        "pytest",
        "_pytest",
        "z3",
        "sympy",
        "triton",
    )

    patched_autograd_cls: set[type] = set()
    for gdict in candidate_globals:
        for key, val in list(gdict.items()):
            if getattr(val, "__proofline_wrapped__", False):
                continue
            # Direct function / callable match
            spec = by_obj_id.get(id(val)) or by_name.get(key)
            if spec is None and callable(val) and not isinstance(val, type):
                fn_name = getattr(val, "__name__", "")
                if fn_name:
                    spec = by_name.get(fn_name)
            if spec is not None and not isinstance(val, type):
                dict_patches.append((gdict, key, val))
                gdict[key] = _make_op_wrapper(spec, val)
                continue

            # torch.autograd.Function subclass match (explicit spec OR zero-config auto-synthesis!)
            if isinstance(val, type) and issubclass(val, torch.autograd.Function) and val is not torch.autograd.Function:
                aspec = by_obj_id.get(id(val)) or by_name.get(key) or by_name.get(val.__name__)
                if val not in patched_autograd_cls:
                    if aspec is not None:
                        patched_autograd_cls.add(val)
                        orig_apply = val.apply
                        attr_patches.append((val, "apply", orig_apply))
                        val.apply = _make_op_wrapper(aspec, orig_apply)  # type: ignore[method-assign]
                    elif not str(getattr(val, "__module__", "")).startswith("torch."):
                        patched_autograd_cls.add(val)
                        orig_apply = val.apply
                        attr_patches.append((val, "apply", orig_apply))
                        val.apply = make_auto_autograd_wrapper(val, orig_apply)  # type: ignore[method-assign]
                continue

            # Zero-config leaf Python wrapper around foreign CUDA/C++/pybind11 extension
            if (
                inspect.isfunction(val)
                and not key.startswith("_")
                and not str(getattr(val, "__module__", "")).startswith(_SKIP_AUTO_FN_MODULES)
            ):
                dict_patches.append((gdict, key, val))
                gdict[key] = make_auto_callable_wrapper(val)

    for cell in candidate_cells:
        try:
            cval = cell.cell_contents
        except ValueError:
            continue
        if getattr(cval, "__proofline_wrapped__", False):
            continue
        cspec = by_obj_id.get(id(cval))
        if cspec is None and callable(cval) and not isinstance(cval, type):
            fn_name = getattr(cval, "__name__", "")
            if fn_name:
                cspec = by_name.get(fn_name)
        if cspec is not None and not isinstance(cval, type):
            attr_patches.append((cell, "cell_contents", cval))
            cell.cell_contents = _make_op_wrapper(cspec, cval)
        elif isinstance(cval, type) and issubclass(cval, torch.autograd.Function) and cval is not torch.autograd.Function:
            aspec = by_obj_id.get(id(cval)) or by_name.get(cval.__name__)
            if cval not in patched_autograd_cls:
                if aspec is not None:
                    patched_autograd_cls.add(cval)
                    orig_apply = cval.apply
                    attr_patches.append((cval, "apply", orig_apply))
                    cval.apply = _make_op_wrapper(aspec, orig_apply)  # type: ignore[method-assign]
                elif not str(getattr(cval, "__module__", "")).startswith("torch."):
                    patched_autograd_cls.add(cval)
                    orig_apply = cval.apply
                    attr_patches.append((cval, "apply", orig_apply))
                    cval.apply = make_auto_autograd_wrapper(cval, orig_apply)  # type: ignore[method-assign]
        elif inspect.isfunction(cval) and not str(getattr(cval, "__module__", "")).startswith(_SKIP_AUTO_FN_MODULES):
            attr_patches.append((cell, "cell_contents", cval))
            cell.cell_contents = make_auto_callable_wrapper(cval)

    try:
        yield
    finally:
        for obj, attr_k, old_val in reversed(attr_patches):
            try:
                setattr(obj, attr_k, old_val)
            except Exception:
                pass
        for gdict, key, old_val in reversed(dict_patches):
            gdict[key] = old_val


# ---------------------------------------------------------------------------
# Built-in analytical handlers for widely used custom CUDA / Triton kernels
# ---------------------------------------------------------------------------


def _selective_scan_meta(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    return_last_state = bool(kwargs.get("return_last_state", False))
    oflex = kwargs.get("oflex", None)
    # Disambiguate mamba_ssm signature `(..., D, z, delta_bias, delta_softplus, return_last_state)`
    # vs VMamba csms6s signature `(..., D, delta_bias, delta_softplus, oflex, backend)`
    # vs _SelectiveScanOflex.apply `(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, backnrows, oflex)`
    if oflex is None:
        if len(rest) >= 5 and isinstance(rest[4], bool):
            oflex = rest[4]
        elif len(rest) >= 3 and isinstance(rest[2], bool) and (not torch.is_tensor(rest[0]) or rest[0].dim() == 1):
            # In csms6s: rest = (delta_bias, delta_softplus, oflex, backend)
            oflex = rest[2]
    if not return_last_state and len(rest) >= 4 and isinstance(rest[3], bool):
        if rest[0] is None or (torch.is_tensor(rest[0]) and rest[0].dim() == u.dim()):
            return_last_state = rest[3]

    out_dtype = u.dtype
    if oflex is True and u.dtype in (torch.float16, torch.bfloat16):
        out_dtype = torch.float32

    out = torch.empty(u.shape, device=u.device, dtype=out_dtype)
    if return_last_state:
        d_state = int(A.shape[-1])
        state_dtype = torch.complex64 if A.is_complex() else torch.float32
        last_state = torch.empty((u.shape[0], u.shape[1], d_state), device=u.device, dtype=state_dtype)
        return out, last_state
    return out


def _selective_scan_cost(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    batch = int(u.shape[0])
    d_inner = int(u.shape[1])
    seqlen = int(u.shape[-1])
    d_state = int(A.shape[-1])
    is_cplx = A.is_complex() or B.is_complex() or C.is_complex()

    z = kwargs.get("z", None)
    if z is None and len(rest) >= 1 and torch.is_tensor(rest[0]) and rest[0].dim() == u.dim():
        z = rest[0]
    delta_softplus = bool(kwargs.get("delta_softplus", False))
    if not delta_softplus:
        for r in rest[:3]:
            if isinstance(r, bool):
                delta_softplus = r
                break

    # Standard S6 recurrence: 9 * B * D * L * N real FLOPs (or 2x for complex state)
    factor = 18.0 if is_cplx else 9.0
    flops = factor * batch * d_inner * seqlen * d_state
    if D is not None:
        flops += float(batch * d_inner * seqlen)
    if delta_softplus:
        flops += float(2 * batch * d_inner * seqlen)
    if z is not None:
        flops += float(4 * batch * d_inner * seqlen)

    in_ts = [t for t in _iter_tensors((u, delta, A, B, C, D, rest, kwargs))]
    out_ts = list(_iter_tensors(out))
    q_read = _dedup_tensor_bytes(in_ts)
    q_write = sum(_tensor_nbytes(t) for t in out_ts)

    # Discretization exp(dt * A) uses SFU (~1/9 of work); recurrence uses FP32 ALU
    w_sfu = (1.0 / 9.0) * flops
    w_alu = flops - w_sfu

    return CustomOpCost(
        name="selective_scan_fn",
        kind="ssm_scan",
        flops_fwd=flops,
        bytes_read=q_read,
        bytes_write=q_write,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.5,
        unit_flops={"tensor": 0.0, "alu": w_alu, "sfu": w_sfu},
    )


def _selective_scan_chunk_meta(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    del dt, B, C, chunk_size, rest
    return_final = bool(kwargs.get("return_final_states", False))
    out = torch.empty_like(x)
    if return_final:
        # x: (B, L, H, P) or (B, H, L, P), A: (H,) or (H, N)
        b_sz = int(x.shape[0])
        h_heads = int(A.shape[0])
        p_dim = int(x.shape[-1])
        d_state = int(A.shape[-1]) if A.dim() > 1 else 64
        final_st = torch.empty((b_sz, h_heads, p_dim, d_state), device=x.device, dtype=torch.float32)
        return out, final_st
    return out


def _selective_scan_chunk_cost(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    # Mamba-2 SSD chunk scan: ~6 * B * L * (H*P) * N on Tensor Cores + ~3 * B * L * (H*P) * N state pass
    b_sz = int(x.shape[0])
    seqlen = int(x.shape[1]) if x.dim() == 4 else int(x.shape[-1])
    d_inner = int(x.numel() // max(1, b_sz * seqlen))
    d_state = int(B.shape[-1]) if B.dim() >= 3 else 64
    flops_tc = float(6 * b_sz * seqlen * d_inner * d_state)
    flops_alu = float(3 * b_sz * seqlen * d_inner * d_state)
    flops = flops_tc + flops_alu

    in_ts = list(_iter_tensors((x, dt, A, B, C, rest, kwargs)))
    out_ts = list(_iter_tensors(out))
    return CustomOpCost(
        name="mamba_chunk_scan",
        kind="ssm_scan",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.5,
        unit_flops={"tensor": flops_tc, "alu": 0.9 * flops_alu, "sfu": 0.1 * flops_alu},
    )


def _cross_scan_meta(
    x: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    scans: int = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del scans, rest, kwargs
    if one_by_one:
        if in_channel_first:
            b, k, c, h, w = x.shape
        else:
            b, h, w, k, c = x.shape
    else:
        k = 4
        if in_channel_first:
            b, c, h, w = x.shape
        else:
            b, h, w, c = x.shape
    l_seq = int(h) * int(w)
    shape = (b, k, c, l_seq) if out_channel_first else (b, l_seq, k, c)
    return torch.empty(shape, device=x.device, dtype=x.dtype)


def _cross_scan_cost(
    x: torch.Tensor,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del rest, kwargs
    q_read = _tensor_nbytes(x)
    q_write = _tensor_nbytes(out) if torch.is_tensor(out) else 4 * q_read
    return CustomOpCost(
        name="cross_scan_fn",
        kind="spatial_mem",
        flops_fwd=0.0,
        bytes_read=q_read,
        bytes_write=q_write,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=1.0,
        bwd_dw_ratio=0.0,
    )


def _cross_merge_meta(
    y: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    scans: int = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del scans, rest, kwargs
    if y.dim() == 5:
        if out_channel_first:
            b, k, c, h, w = y.shape
        else:
            b, h, w, k, c = y.shape
        l_seq = int(h) * int(w)
    else:
        if out_channel_first:
            b, k, c, l_seq = y.shape
        else:
            b, l_seq, k, c = y.shape
    if one_by_one:
        shape = (b, k, c, l_seq) if in_channel_first else (b, l_seq, k, c)
    else:
        shape = (b, c, l_seq) if in_channel_first else (b, l_seq, c)
    return torch.empty(shape, device=y.device, dtype=y.dtype)


def _cross_merge_cost(
    y: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del in_channel_first, out_channel_first, rest, kwargs
    out_el = int(out.numel()) if torch.is_tensor(out) else int(y.numel() // 4)
    flops = 0.0 if one_by_one else float(3 * out_el)
    return CustomOpCost(
        name="cross_merge_fn",
        kind="spatial_mem",
        flops_fwd=flops,
        bytes_read=_tensor_nbytes(y),
        bytes_write=_tensor_nbytes(out) if torch.is_tensor(out) else _tensor_nbytes(y) // 4,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=1.0,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )


def _flash_attn_meta(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    del k, rest
    return_softmax = bool(kwargs.get("return_attn_probs", False))
    if q.dim() == 5:
        # qkvpacked: (B, N, 3, H, D)
        out = torch.empty((q.shape[0], q.shape[1], q.shape[3], q.shape[4]), device=q.device, dtype=q.dtype)
    elif v is not None and v.shape[-1] != q.shape[-1]:
        out_shape = (*q.shape[:-1], v.shape[-1])
        out = torch.empty(out_shape, device=q.device, dtype=q.dtype)
    else:
        out = torch.empty_like(q)
    if return_softmax:
        return out, torch.empty((q.shape[0], q.shape[-2], q.shape[1]), device=q.device, dtype=torch.float32), None
    return out


def _causal_valid_pairs(n_q: int, n_kv: int, alignment: str = "top_left") -> int:
    """Exact number of unmasked (i, j) pairs under causal masking.

    - `alignment == "top_left"` (PyTorch SDPA / standard `triu(..., 1)`): `j <= i`
      -> `m*(m+1)//2 + max(0, n_q - n_kv)*n_kv` where `m = min(n_q, n_kv)`.
    - `alignment == "bottom_right"` (FlashAttention 2.1+ `flash_attn_func`): `j <= i + (n_kv - n_q)`
      -> `m*(m+1)//2 + max(0, n_kv - n_q)*n_q` where `m = min(n_q, n_kv)`.
    """
    if n_q <= 0 or n_kv <= 0:
        return 0
    m = min(int(n_q), int(n_kv))
    if alignment == "bottom_right":
        return m * (m + 1) // 2 + max(0, int(n_kv) - int(n_q)) * int(n_q)
    return m * (m + 1) // 2 + max(0, int(n_q) - int(n_kv)) * int(n_kv)


def _sdpa_validate_and_broadcast_shape(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate PyTorch SDPA operand shapes, mask dtype/broadcasting, and GQA divisibility; return `(out_lead, out_shape)`."""
    if query.dim() < 2 or key.dim() < 2 or value.dim() < 2:
        raise RuntimeError(
            f"scaled_dot_product_attention expects >=2D query/key/value tensors, got dims "
            f"Q={query.dim()}, K={key.dim()}, V={value.dim()}"
        )
    if is_causal and attn_mask is not None:
        raise RuntimeError("Explicit attn_mask should not be set when is_causal=True")
    if int(query.shape[-1]) != int(key.shape[-1]):
        raise RuntimeError(
            f"SDPA query/key head dim mismatch: query.shape[-1]={int(query.shape[-1])} != key.shape[-1]={int(key.shape[-1])}"
        )
    if int(key.shape[-2]) != int(value.shape[-2]):
        raise RuntimeError(
            f"SDPA key/value sequence length mismatch: key.shape[-2]={int(key.shape[-2])} != value.shape[-2]={int(value.shape[-2])}"
        )
    if enable_gqa:
        if query.dim() < 3 or key.dim() < 3 or value.dim() < 3:
            raise RuntimeError("SDPA enable_gqa=True requires >=3D query, key, and value tensors")
        h_q = int(query.shape[-3])
        h_k = int(key.shape[-3])
        h_v = int(value.shape[-3])
        if h_k <= 0 or h_v <= 0 or (h_q % h_k != 0) or (h_q % h_v != 0):
            raise RuntimeError(
                f"SDPA GQA head count mismatch: H_q={h_q}, H_k={h_k}, H_v={h_v} (require H_q % H_k == 0 and H_q % H_v == 0)"
            )
        batch_lead = tuple(int(s) for s in torch.broadcast_shapes(query.shape[:-3], key.shape[:-3], value.shape[:-3]))
        out_lead = (*batch_lead, h_q)
    else:
        out_lead = tuple(int(s) for s in torch.broadcast_shapes(query.shape[:-2], key.shape[:-2], value.shape[:-2]))

    n_q = int(query.shape[-2])
    n_kv = int(key.shape[-2])
    d_v = int(value.shape[-1])
    if attn_mask is not None and torch.is_tensor(attn_mask):
        if attn_mask.dtype not in (torch.bool, torch.float32, query.dtype):
            raise RuntimeError(
                f"SDPA attn_mask dtype must be torch.bool, torch.float32, or match query dtype ({query.dtype}), got {attn_mask.dtype}"
            )
        score_shape = (*out_lead, n_q, n_kv)
        if attn_mask.dim() < 1 or attn_mask.dim() > len(score_shape):
            raise RuntimeError(
                f"SDPA attn_mask shape {tuple(attn_mask.shape)} cannot broadcast into score shape {score_shape}"
            )
        bc_mask = tuple(int(s) for s in torch.broadcast_shapes(tuple(int(s) for s in attn_mask.shape), score_shape))
        if bc_mask != score_shape:
            raise RuntimeError(
                f"SDPA attn_mask shape {tuple(attn_mask.shape)} expands score shape {score_shape} to {bc_mask}"
            )
    out_shape = (*out_lead, n_q, d_v)
    return out_lead, out_shape


def _windowed_valid_pairs(
    n_q: int,
    n_kv: int,
    *,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    alignment: str = "bottom_right",
) -> int:
    """Exact O(1) count of unmasked (i, j) pairs under optional causal + sliding-window masking.

    For query row `i in [0, n_q - 1]`, reference diagonal is `diag_i = i + delta` where
    `delta = n_kv - n_q` for `"bottom_right"` (FlashAttention 2.1+) and `0` for `"top_left"`.
    Unmasked keys satisfy `lo_i <= j <= hi_i` with:
      - `lo_i = max(0, diag_i - w_left)` if `w_left >= 0` else `0`
      - `hi_i = min(n_kv - 1, diag_i + eff_right)` if `eff_right >= 0` else `n_kv - 1`
    where `eff_right = 0` when `causal` is True (unless `0 <= w_right < 0`, impossible) else `w_right`.
    """
    nq = int(n_q)
    nkv = int(n_kv)
    if nq <= 0 or nkv <= 0:
        return 0
    w_left = int(window_size[0])
    w_right = int(window_size[1])
    eff_right = 0 if causal else w_right
    if w_left < 0 and eff_right < 0:
        return nq * nkv
    if w_left < 0 and eff_right == 0:
        return _causal_valid_pairs(nq, nkv, alignment=alignment)

    delta = (nkv - nq) if alignment == "bottom_right" else 0
    pts = {0, nq}
    if w_left >= 0:
        pts.add(max(0, min(nq, w_left - delta)))
        pts.add(max(0, min(nq, nkv + w_left - delta)))
    if eff_right >= 0:
        pts.add(max(0, min(nq, -delta - eff_right - 1)))
        pts.add(max(0, min(nq, nkv - delta - eff_right - 1)))
    sorted_pts = sorted(pts)

    def _row_val(i: int) -> int:
        lo_i = max(0, i + delta - w_left) if w_left >= 0 else 0
        hi1_i = min(nkv, i + delta + eff_right + 1) if eff_right >= 0 else nkv
        return hi1_i - lo_i

    total = 0
    for idx in range(len(sorted_pts) - 1):
        a = sorted_pts[idx]
        b = sorted_pts[idx + 1]
        if a >= b:
            continue
        length = b - a
        va = _row_val(a)
        if length == 1:
            if va > 0:
                total += va
            continue
        vb = _row_val(b - 1)
        slope = (vb - va) // (length - 1)
        if slope == 0:
            if va > 0:
                total += length * va
        elif slope > 0:
            # va + slope * k > 0 for k in [0, length - 1]
            if vb <= 0:
                continue
            k0 = 0 if va > 0 else ((-va) // slope) + 1
            if k0 < length:
                cnt = length - k0
                first_v = va + slope * k0
                total += cnt * (first_v + vb) // 2
        else:
            # slope < 0: va + slope * k > 0
            if va <= 0:
                continue
            s_neg = -slope
            k_last = (length - 1) if vb > 0 else ((va - 1) // s_neg)
            if k_last >= 0:
                cnt = k_last + 1
                last_v = va - s_neg * k_last
                total += cnt * (va + last_v) // 2
    return int(total)


def _flash_attn_cost(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    if q.dim() == 5 and not torch.is_tensor(k):
        tail = [arg for arg in (k, v, *rest)]
        k_t: torch.Tensor | None = None
        v_t: torch.Tensor | None = None
    else:
        tail = list(rest)
        k_t = k if torch.is_tensor(k) else None
        v_t = v if torch.is_tensor(v) else None

    dropout_raw = kwargs.get(
        "dropout_p",
        tail[0] if len(tail) >= 1 and isinstance(tail[0], (int, float)) and not isinstance(tail[0], bool) else 0.0,
    )
    dropout_p = float(dropout_raw) if dropout_raw is not None else 0.0
    scale_raw = kwargs.get(
        "softmax_scale",
        tail[1] if len(tail) >= 2 and isinstance(tail[1], (int, float)) and not isinstance(tail[1], bool) else None,
    )
    scale = float(scale_raw) if scale_raw is not None else None
    causal = bool(kwargs.get("causal", tail[2] if len(tail) >= 3 and isinstance(tail[2], bool) else False))
    ws_raw = kwargs.get(
        "window_size",
        tail[3] if len(tail) >= 4 and isinstance(tail[3], (tuple, list)) and len(tail[3]) == 2 else (-1, -1),
    )
    if isinstance(ws_raw, (tuple, list)) and len(ws_raw) == 2:
        w_left, w_right = int(ws_raw[0]), int(ws_raw[1])
    else:
        w_left, w_right = -1, -1
    softcap_raw = kwargs.get(
        "softcap",
        tail[4] if len(tail) >= 5 and isinstance(tail[4], (int, float)) and not isinstance(tail[4], bool) else 0.0,
    )
    softcap = float(softcap_raw) if softcap_raw is not None else 0.0
    has_softcap = bool(softcap > 0.0)
    has_window = bool(w_left >= 0 or (w_right >= 0 and not causal))

    if q.dim() == 5:
        # qkvpacked: (B, N, 3, H, D)
        b_sz, n_q, _, heads, d_head = (int(s) for s in q.shape)
        n_kv = n_q
        h_k = heads
        h_v = heads
        h_kv = heads
        d_v = d_head
        layout = "qkvpacked"
        q_sh = tuple(int(s) for s in q.shape)
        k_sh = (b_sz, n_kv, h_k, d_head)
        v_sh = (b_sz, n_kv, h_v, d_v)
        o_sh = (b_sz, n_q, heads, d_v)
    else:
        # q: (B, N_q, H_q, D)
        b_sz, n_q, heads, d_head = (int(s) for s in q.shape)
        n_kv = int(k_t.shape[1]) if k_t is not None else n_q
        h_k = int(k_t.shape[2]) if (k_t is not None and k_t.dim() >= 3) else heads
        h_v = int(v_t.shape[2]) if (v_t is not None and v_t.dim() >= 3) else h_k
        h_kv = h_k if h_k == h_v else heads
        d_v = int(v_t.shape[-1]) if v_t is not None else d_head
        layout = "bshd"
        q_sh = (b_sz, n_q, heads, d_head)
        k_sh = (b_sz, n_kv, h_k, d_head)
        v_sh = (b_sz, n_kv, h_v, d_v)
        o_sh = (b_sz, n_q, heads, d_v)
    # FlashAttention 2.1+ uses bottom-right causal/window alignment (`j <= i + n_kv - n_q`)
    valid_pairs = _windowed_valid_pairs(
        n_q, n_kv, causal=causal, window_size=(w_left, w_right), alignment="bottom_right"
    )
    flops_tc = 2.0 * float(b_sz * heads * valid_pairs * (d_head + d_v))
    flops_sm = 6.0 * float(b_sz * heads * valid_pairs)
    flops_sc = (4.0 * float(b_sz * heads * valid_pairs)) if has_softcap else 0.0
    flops_drop = (2.0 * float(b_sz * heads * valid_pairs)) if dropout_p > 0.0 else 0.0
    flops = flops_tc + flops_sm + flops_sc + flops_drop
    in_ts = list(_iter_tensors((q, k_t, v_t)))
    out_ts = list(_iter_tensors(out))
    return CustomOpCost(
        name="flash_attn_func",
        kind="sdpa",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts[:1]),
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.0,
        unit_flops={
            "tensor": flops_tc,
            "alu": 0.4 * flops_sm + 0.5 * flops_sc + flops_drop,
            "sfu": 0.6 * flops_sm + 0.5 * flops_sc,
        },
        extra_attrs={
            "batch": b_sz,
            "b_heads": b_sz * heads,
            "kv_heads_total": b_sz * h_kv,
            "k_heads_total": b_sz * h_k,
            "v_heads_total": b_sz * h_v,
            "h_q": heads,
            "h_k": h_k,
            "h_v": h_v,
            "h_kv": h_kv,
            "m": n_q,
            "n": n_kv,
            "n_q": n_q,
            "n_kv": n_kv,
            "d": d_head,
            "d_head": d_head,
            "d_qk": d_head,
            "d_v": d_v,
            "has_attn_mask": False,
            "attn_mask_bytes": 0,
            "attn_mask_is_float": False,
            "attn_mask_is_bool": False,
            "is_causal": causal,
            "causal_alignment": "bottom_right",
            "window_size": (w_left, w_right),
            "has_window_mask": has_window,
            "has_softcap": has_softcap,
            "softcap": softcap if has_softcap else None,
            "valid_pairs": int(valid_pairs),
            "dropout_p": dropout_p,
            "scale": scale,
            "layout": layout,
            "q_shape": q_sh,
            "k_shape": k_sh,
            "v_shape": v_sh,
            "out_shape": o_sh,
        },
    )


def _sdpa_meta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    del dropout_p, scale
    _, out_shape = _sdpa_validate_and_broadcast_shape(
        query, key, value, attn_mask=attn_mask, is_causal=bool(is_causal), enable_gqa=bool(enable_gqa)
    )
    return torch.empty(out_shape, device=query.device, dtype=query.dtype)


def _sdpa_cost(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    *,
    out: Any = None,
) -> CustomOpCost:
    out_lead, out_shape = _sdpa_validate_and_broadcast_shape(
        query, key, value, attn_mask=attn_mask, is_causal=bool(is_causal), enable_gqa=bool(enable_gqa)
    )
    b_heads = 1
    for s in out_lead:
        b_heads *= int(s)
    k_heads_total = 1
    for s in key.shape[:-2]:
        k_heads_total *= int(s)
    v_heads_total = 1
    for s in value.shape[:-2]:
        v_heads_total *= int(s)
    batch_prod = 1
    if len(out_lead) >= 2:
        for s in out_lead[:-1]:
            batch_prod *= int(s)
    h_q = int(out_lead[-1]) if len(out_lead) >= 2 else int(b_heads)
    h_k = int(key.shape[-3]) if key.dim() >= 3 else 1
    h_v = int(value.shape[-3]) if value.dim() >= 3 else 1
    h_kv = h_k if h_k == h_v else h_q
    kv_heads_total = k_heads_total if (h_k == h_v and k_heads_total == v_heads_total) else b_heads
    n_q = int(query.shape[-2])
    d_qk = int(query.shape[-1])
    n_kv = int(key.shape[-2])
    d_v = int(value.shape[-1])
    causal = bool(is_causal)
    mask_is_tensor = torch.is_tensor(attn_mask)
    mask_bytes = int(_tensor_nbytes(attn_mask)) if mask_is_tensor else 0

    valid_pairs = _causal_valid_pairs(n_q, n_kv, alignment="top_left") if causal else max(0, n_q) * max(0, n_kv)
    flops_tc = 2.0 * float(b_heads * valid_pairs * (d_qk + d_v))
    flops_sm = 6.0 * float(b_heads * valid_pairs)
    if attn_mask is not None:
        flops_sm += float(b_heads * valid_pairs)
    flops = flops_tc + flops_sm

    in_ts = [t for t in (query, key, value, attn_mask) if torch.is_tensor(t)]
    out_ts = list(_iter_tensors(out))
    return CustomOpCost(
        name="scaled_dot_product_attention",
        kind="sdpa",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": flops_tc, "alu": 0.4 * flops_sm, "sfu": 0.6 * flops_sm},
        is_builtin_aten=True,
        extra_attrs={
            "batch": batch_prod,
            "b_heads": b_heads,
            "kv_heads_total": kv_heads_total,
            "k_heads_total": k_heads_total,
            "v_heads_total": v_heads_total,
            "h_q": h_q,
            "h_k": h_k,
            "h_v": h_v,
            "h_kv": h_kv,
            "m": n_q,
            "n": n_kv,
            "n_q": n_q,
            "n_kv": n_kv,
            "d": d_qk,
            "d_head": d_qk,
            "d_qk": d_qk,
            "d_v": d_v,
            "has_attn_mask": bool(attn_mask is not None),
            "attn_mask_bytes": mask_bytes,
            "attn_mask_is_float": bool(mask_is_tensor and attn_mask.is_floating_point()),
            "attn_mask_is_bool": bool(mask_is_tensor and attn_mask.dtype == torch.bool),
            "attn_mask_shape": tuple(int(s) for s in attn_mask.shape) if mask_is_tensor else (),
            "is_causal": causal,
            "causal_alignment": "top_left",
            "dropout_p": float(dropout_p),
            "scale": float(scale) if scale is not None else None,
            "enable_gqa": bool(enable_gqa),
            "layout": "bhsd",
            "q_shape": tuple(int(s) for s in query.shape),
            "k_shape": tuple(int(s) for s in key.shape),
            "v_shape": tuple(int(s) for s in value.shape),
            "out_shape": out_shape,
        },
    )


def _dcn_output_hw(
    h_in: int,
    w_in: int,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
) -> tuple[int, int]:
    h_out = (h_in + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) // max(1, stride_h) + 1
    w_out = (w_in + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) // max(1, stride_w) + 1
    return max(1, int(h_out)), max(1, int(w_out))


def _dcnv4_meta(
    input_t: torch.Tensor,
    offset_mask: torch.Tensor,
    kernel_h: int = 3,
    kernel_w: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 1,
    pad_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    group: int = 4,
    group_channels: int | None = None,
    offset_scale: float = 1.0,
    im2col_step: int = 256,
    remove_center: int | bool = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del group, group_channels, offset_scale, im2col_step, remove_center, rest, kwargs
    b_sz = int(input_t.shape[0])
    c_dim = int(input_t.shape[-1])
    if input_t.dim() == 4:
        h_out, w_out = _dcn_output_hw(
            int(input_t.shape[1]),
            int(input_t.shape[2]),
            int(kernel_h),
            int(kernel_w),
            int(stride_h),
            int(stride_w),
            int(pad_h),
            int(pad_w),
            int(dilation_h),
            int(dilation_w),
        )
        return torch.empty((b_sz, h_out, w_out, c_dim), device=input_t.device, dtype=input_t.dtype)
    l_out = int(offset_mask.shape[1]) if offset_mask.dim() == 3 else int(offset_mask.shape[1] * offset_mask.shape[2])
    return torch.empty((b_sz, l_out, c_dim), device=input_t.device, dtype=input_t.dtype)


def _dcnv4_cost(
    input_t: torch.Tensor,
    offset_mask: torch.Tensor,
    kernel_h: int = 3,
    kernel_w: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 1,
    pad_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    group: int = 4,
    group_channels: int | None = None,
    offset_scale: float = 1.0,
    im2col_step: int = 256,
    remove_center: int | bool = 0,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, group_channels, offset_scale, im2col_step, rest, kwargs
    b_sz = int(input_t.shape[0])
    c_dim = int(input_t.shape[-1])
    out_t = out if torch.is_tensor(out) else input_t
    l_out = int(out_t.numel() // max(1, b_sz * c_dim))
    g = max(1, int(group))
    k_pts = max(1, int(kernel_h) * int(kernel_w) - (1 if bool(remove_center) else 0))
    # DCNv4 fused kernel: 4-corner bilinear interp (7 FLOPs/ch) + unbounded scalar modulation MAC (2 FLOPs/ch)
    # + 2D sampling coordinate & bilinear weight arithmetic (10 FLOPs/group/point), all on vector ALU (no softmax).
    flops = float(b_sz * l_out * k_pts * (9 * c_dim + 10 * g))
    q_read = _dedup_tensor_bytes([input_t, offset_mask])
    q_write = _tensor_nbytes(out_t)
    return CustomOpCost(
        name="dcnv4_func",
        kind="deform_conv",
        flops_fwd=flops,
        bytes_read=q_read,
        bytes_write=q_write,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )


def _dcnv3_meta(
    input_t: torch.Tensor,
    offset: torch.Tensor,
    mask: torch.Tensor,
    kernel_h: int = 3,
    kernel_w: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 1,
    pad_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    group: int = 4,
    group_channels: int | None = None,
    offset_scale: float = 1.0,
    im2col_step: int = 64,
    remove_center: int | bool = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del mask
    return _dcnv4_meta(
        input_t,
        offset,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        group,
        group_channels,
        offset_scale,
        im2col_step,
        remove_center,
        *rest,
        **kwargs,
    )


def _dcnv3_cost(
    input_t: torch.Tensor,
    offset: torch.Tensor,
    mask: torch.Tensor,
    kernel_h: int = 3,
    kernel_w: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 1,
    pad_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    group: int = 4,
    group_channels: int | None = None,
    offset_scale: float = 1.0,
    im2col_step: int = 64,
    remove_center: int | bool = 0,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, group_channels, offset_scale, im2col_step, rest, kwargs
    b_sz = int(input_t.shape[0])
    c_dim = int(input_t.shape[-1])
    out_t = out if torch.is_tensor(out) else input_t
    l_out = int(out_t.numel() // max(1, b_sz * c_dim))
    g = max(1, int(group))
    k_pts = max(1, int(kernel_h) * int(kernel_w) - (1 if bool(remove_center) else 0))
    flops_alu = float(b_sz * l_out * k_pts * (9 * c_dim + 10 * g))
    q_read = _dedup_tensor_bytes([input_t, offset, mask])
    q_write = _tensor_nbytes(out_t)
    return CustomOpCost(
        name="dcnv3_func",
        kind="deform_conv",
        flops_fwd=flops_alu,
        bytes_read=q_read,
        bytes_write=q_write,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": 0.0, "alu": flops_alu, "sfu": 0.0},
    )


def _ms_deform_attn_meta(
    value: torch.Tensor,
    value_spatial_shapes: Any,
    value_level_start_index: Any = None,
    sampling_loc_or_packed: torch.Tensor | None = None,
    attn_weight: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del value_spatial_shapes, value_level_start_index, attn_weight, rest, kwargs
    # value: (B, S_in, M_heads, D_head), sampling_loc_or_packed: (B, L_q, M_heads, ...)
    b_sz = int(value.shape[0])
    m_heads = int(value.shape[2])
    d_head = int(value.shape[3])
    l_q = int(sampling_loc_or_packed.shape[1]) if torch.is_tensor(sampling_loc_or_packed) else int(value.shape[1])
    if attn_weight is None and torch.is_tensor(sampling_loc_or_packed) and sampling_loc_or_packed.dim() == 4:
        # FlashDeformAttnFunction returns (B, L_q, M_heads * D_head)
        return torch.empty((b_sz, l_q, m_heads * d_head), device=value.device, dtype=value.dtype)
    return torch.empty((b_sz, l_q, m_heads * d_head), device=value.device, dtype=value.dtype)


def _ms_deform_attn_cost(
    value: torch.Tensor,
    value_spatial_shapes: Any,
    value_level_start_index: Any = None,
    sampling_loc_or_packed: torch.Tensor | None = None,
    attn_weight: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del rest, kwargs
    b_sz, _, m_heads, d_head = (int(s) for s in value.shape)
    c_dim = m_heads * d_head
    l_q = int(sampling_loc_or_packed.shape[1]) if torch.is_tensor(sampling_loc_or_packed) else int(value.shape[1])
    if torch.is_tensor(attn_weight) and attn_weight.dim() >= 5:
        total_pts = int(attn_weight.shape[3]) * int(attn_weight.shape[4])
    elif torch.is_tensor(sampling_loc_or_packed) and sampling_loc_or_packed.dim() == 6:
        total_pts = int(sampling_loc_or_packed.shape[3]) * int(sampling_loc_or_packed.shape[4])
    elif torch.is_tensor(sampling_loc_or_packed) and sampling_loc_or_packed.dim() == 4:
        # FlashDeformAttn packed (B, L_q, M, L * K * 3)
        total_pts = max(1, int(sampling_loc_or_packed.shape[-1]) // 3)
    else:
        total_pts = 16
    flops = float(b_sz * l_q * total_pts * (9 * c_dim + 10 * m_heads))
    in_ts = [t for t in _iter_tensors((value, value_spatial_shapes, value_level_start_index, sampling_loc_or_packed, attn_weight))]
    out_ts = list(_iter_tensors(out))
    return CustomOpCost(
        name="ms_deform_attn_func",
        kind="deform_conv",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )


def _register_builtin_ops() -> None:
    register_custom_op(
        "scaled_dot_product_attention",
        meta_fn=_sdpa_meta,
        cost_fn=_sdpa_cost,
        match_names=("scaled_dot_product_attention",),
    )
    register_custom_op(
        "selective_scan_fn",
        meta_fn=_selective_scan_meta,
        cost_fn=_selective_scan_cost,
        match_names=(
            "selective_scan_fn",
            "selective_scan_ref",
            "selective_scan_bridge",
            "_selective_scan_fn",
            "SelectiveScanCuda",
            "_SelectiveScanOflex",
            "SelectiveScanFn",
        ),
    )
    register_custom_op(
        "mamba_chunk_scan",
        meta_fn=_selective_scan_chunk_meta,
        cost_fn=_selective_scan_chunk_cost,
        match_names=(
            "selective_scan_chunk_fn",
            "mamba_chunk_scan_combined",
        ),
    )
    register_custom_op(
        "cross_scan_fn",
        meta_fn=_cross_scan_meta,
        cost_fn=_cross_scan_cost,
        match_names=("cross_scan_fn", "CrossScanTritonF", "CrossScanF"),
    )
    register_custom_op(
        "cross_merge_fn",
        meta_fn=_cross_merge_meta,
        cost_fn=_cross_merge_cost,
        match_names=("cross_merge_fn", "CrossMergeTritonF", "CrossMergeF"),
    )
    register_custom_op(
        "flash_attn_func",
        meta_fn=_flash_attn_meta,
        cost_fn=_flash_attn_cost,
        match_names=("flash_attn_func", "flash_attn_qkvpacked_func", "FlashAttnFunc", "FlashAttnQKVPackedFunc"),
    )
    register_custom_op(
        "dcnv4_func",
        meta_fn=_dcnv4_meta,
        cost_fn=_dcnv4_cost,
        match_names=("dcnv4_func", "DCNv4Function", "dcnv4_forward", "dcnv4_core_pytorch"),
    )
    register_custom_op(
        "dcnv3_func",
        meta_fn=_dcnv3_meta,
        cost_fn=_dcnv3_cost,
        match_names=("dcnv3_func", "DCNv3Function", "dcnv3_forward", "dcnv3_core_pytorch"),
    )
    register_custom_op(
        "ms_deform_attn_func",
        meta_fn=_ms_deform_attn_meta,
        cost_fn=_ms_deform_attn_cost,
        match_names=(
            "ms_deform_attn_func",
            "MSDeformAttnFunction",
            "FlashDeformAttnFunction",
            "ms_deform_attn_core_pytorch",
            "flash_deform_attn",
        ),
    )


_register_builtin_ops()
