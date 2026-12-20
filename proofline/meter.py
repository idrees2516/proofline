"""
Trace a real nn.Module under FakeTensorMode (zero GPU memory, supports dynamic
control flow and dtype selection) and compute its hardware latency bounds.

    from .devices import GPU_PRESETS
    from .meter import analyze, compare_models, print_compare

    g = GPU_PRESETS["rtx5090_measured"]
    r = analyze(model, (1, 32, 256, 256), g, dtype="bf16")
    r["T_stage_fwd_us"]    stage-fused hardware lower bound (forward)
    r["T_stage_train_us"]  stage-fused hardware lower bound (fwd + bwd)
    r["T_abs_floor_fwd_us"] cross-layer persistent-kernel floor
    r["T_eager_us"]        per-kernel floor under eager PyTorch dispatch
"""

from __future__ import annotations

import copy
import math
import numbers
from typing import Any, Mapping, Sequence

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from .custom_ops import (
    CustomModuleSpec,
    CustomOpCost,
    CustomOpSpec,
    bind_active_tracer,
    cast_module_for_meta,
    get_active_tracer,
    get_dynamic_trace_policy,
    intercept_custom_ops,
    is_tracer_paused,
    materialize_meta_inputs,
    meta_trace_guards,
    pause_active_tracer,
)


def _parse_dtype(dtype: Any) -> torch.dtype:
    """Resolve a trace dtype from torch dtypes or CLI dtype keys.

    Quantized CLI dtypes (fp8/int8/uint8/w4a16/w8a16) are mapped to the closest
    traceable torch dtype; the analysis-side byte/rate routing still consults
    `devices._dtype_key`/`dtype_bytes`/`peak_flops` (fp8|int8 -> 1 B + FP8/INT8
    tensor-core rate, w4a16/w8a16 -> FP16 trace at the BF16-class rate with
    weight-only byte accounting documented per `GPU.peak_flops`).
    """
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None:
        return torch.float32
    s = str(dtype).lower().replace("torch.", "").strip()
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    fp8_e5m2 = getattr(torch, "float8_e5m2", None)
    mapping: dict[str, Any] = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp64": torch.float64,
        "float64": torch.float64,
        "double": torch.float64,
        "int8": torch.int8,
        "qint8": torch.int8,
        "uint8": torch.uint8,
        # Weight-only quant formats trace activations at FP16; the quantized
        # weight-byte/rate semantics live in devices._dtype_key/peak_flops.
        "w4a16": torch.float16,
        "awq": torch.float16,
        "gptq": torch.float16,
        "nf4_w4a16": torch.float16,
        "int4_w4a16": torch.float16,
        "w8a16": torch.float16,
        "int8_w8a16": torch.float16,
        "fp8_w8a16": torch.float16,
    }
    for alias, fp8_dt in (("fp8", fp8_e4m3), ("float8", fp8_e4m3), ("fp8_e4m3", fp8_e4m3),
                            ("fp8_e4m3fn", fp8_e4m3), ("float8_e4m3fn", fp8_e4m3), ("e4m3", fp8_e4m3),
                            ("e5m2", fp8_e5m2), ("fp8_e5m2", fp8_e5m2), ("float8_e5m2", fp8_e5m2)):
        if fp8_dt is not None:
            mapping[alias] = fp8_dt
    if s in mapping:
        dt = mapping[s]
        if dt is None:  # pragma: no cover - torch without float8 support
            raise ValueError(f"dtype {dtype!r} requires torch>=2.1 float8 support")
        return dt
    raise ValueError(f"Unsupported dtype={dtype!r}")


def _short_op_name(func_name: str) -> str:
    if "." in func_name:
        parts = func_name.split(".")
        return parts[1] if len(parts) > 1 else func_name
    return func_name


_VIEW_OPS = {
    "view", "_unsafe_view", "reshape", "_reshape_alias", "permute", "transpose",
    "t", "slice", "select", "narrow", "expand", "squeeze", "unsqueeze",
    "split", "split_with_sizes", "chunk", "unbind", "detach", "alias",
    "as_strided", "unfold", "flatten", "unflatten", "movedim", "swapaxes",
    "contiguous", "lift_fresh", "sym_size",
    "view_as_complex", "view_as_real", "real", "imag", "_conj", "resolve_conj", "resolve_neg",
}

_FFT_OPS = {
    "_fft_r2c", "_fft_c2r", "_fft_c2c",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft",
    "fft_fft2", "fft_ifft2", "fft_rfft2", "fft_irfft2",
    "fft_fftn", "fft_ifftn", "fft_rfftn", "fft_irfftn",
}

_SIMPLE_PW_OPS = {
    "add", "sub", "mul", "div", "rsub", "true_divide", "floor_divide",
    "neg", "abs", "relu", "leaky_relu", "hardtanh", "clamp", "clamp_min",
    "clamp_max", "where", "maximum", "minimum", "eq", "ne", "lt", "le",
    "gt", "ge", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "logical_and", "logical_or", "logical_not", "isnan", "isinf",
    "conj_physical", "sgn",
}

_FMA_PW_OPS = {"lerp", "addcmul", "addcdiv"}

_TRANSCENDENTAL_PW_OPS = {
    "gelu", "silu", "sigmoid", "tanh", "exp", "exp2", "expm1", "log", "log2",
    "log10", "log1p", "rsqrt", "sqrt", "pow", "reciprocal", "softplus",
    "sin", "cos", "tan", "erf", "square", "polar", "angle", "atan2",
}

_MEMORY_ONLY_BARRIER_OPS = {
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad1d", "replication_pad2d", "replication_pad3d",
    "gather", "scatter", "index_select", "index",
}

_SCATTER_ATOMIC_OPS = {
    "index_add", "index_add_", "scatter_add", "scatter_add_",
    "scatter_reduce", "scatter_reduce_", "index_put", "index_put_",
}

_LINALG_DECOMP_OPS = {
    "linalg_qr", "_linalg_svd", "linalg_svd", "linalg_cholesky", "linalg_cholesky_ex",
    "linalg_solve_triangular", "triangular_solve", "linalg_inv", "linalg_inv_ex",
    "linalg_solve", "linalg_solve_ex", "_linalg_solve_ex", "linalg_eigh", "_linalg_eigh",
    "linalg_lu_factor", "linalg_lu_factor_ex", "linalg_lu_solve",
}

_CDIST_OPS = {"_euclidean_dist", "_cdist_forward", "cdist"}

_ZERO_FLOP_PW_OPS = {
    "clone", "_to_copy", "copy_", "fill_", "zero_", "zeros_like", "ones_like",
    "full_like", "empty_like", "to", "type_as", "dropout", "native_dropout",
    "cat", "stack", "flip", "roll", "repeat", "masked_fill", "masked_fill_",
}

_REDUCE_OPS = {
    "sum", "mean", "amax", "amin", "argmax", "argmin", "prod", "cumsum",
    "cumprod", "softmax", "_softmax", "_safe_softmax", "_log_softmax",
    "native_layer_norm", "native_group_norm", "native_batch_norm",
    "rms_norm", "linalg_vector_norm", "var_mean", "std_mean", "norm",
}

_POOL_INTERP_OPS = {
    "upsample_bilinear2d", "upsample_nearest2d", "upsample_bicubic2d",
    "adaptive_avg_pool2d", "adaptive_max_pool2d", "avg_pool2d", "max_pool2d",
    "grid_sampler_2d",
}


def _classify_op(func_name: str) -> str:
    if func_name.startswith("prim."):
        return "prim"
    short = _short_op_name(func_name)
    if short == "_linalg_check_errors":
        return "prim"
    if short in _VIEW_OPS:
        return "view"
    if short == "embedding":
        return "embedding"
    if short in _LINALG_DECOMP_OPS:
        return "linalg_decomp"
    if short in _CDIST_OPS:
        return "cdist"
    if short in _SCATTER_ATOMIC_OPS:
        return "scatter_atomic"
    if short in _FFT_OPS or short.startswith("_fft_"):
        return "fft"
    if short == "deform_conv2d":
        return "deform_conv"
    if "convolution" in short or short.startswith("conv"):
        return "conv"
    if short.startswith("_scaled_dot_product") or "flash_attention" in short or "efficient_attention" in short:
        return "sdpa"
    if short in ("mm", "mv", "bmm", "addmm", "baddbmm", "matmul", "linear", "dot", "_weight_int4pack_mm"):
        return "gemm"
    if short in _POOL_INTERP_OPS or "upsample" in short or "pool" in short:
        return "pool_interp"
    if short in _REDUCE_OPS or "norm" in short or "softmax" in short:
        return "reduce"
    if short in _MEMORY_ONLY_BARRIER_OPS:
        return "spatial_mem"
    if (
        short in _SIMPLE_PW_OPS
        or short in _FMA_PW_OPS
        or short in _TRANSCENDENTAL_PW_OPS
        or short in _ZERO_FLOP_PW_OPS
    ):
        return "pointwise"
    return "other"


def _iter_tensors(obj: Any):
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


def _prod(shape: Any) -> int:
    p = 1
    for v in shape:
        p *= int(v)
    return p


def _complex_pair_mul_factor(a: torch.Tensor, b: torch.Tensor) -> int:
    ca, cb = a.is_complex(), b.is_complex()
    if ca and cb:
        return 4
    if ca or cb:
        return 2
    return 1


def _record_dynamic_op(op_tag: str) -> None:
    tracer = get_active_tracer()
    if tracer is not None:
        dyn = getattr(tracer, "dynamic_ops_used", None)
        if isinstance(dyn, dict):
            dyn[op_tag] = dyn.get(op_tag, 0) + 1


def _dispatch_with_complex_fallback(func: Any, short: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Execute ATen op on FakeTensor/meta with safe promotion for complex/half and data-dependent dynamic ops."""
    if short == "_local_scalar_dense" and args and torch.is_tensor(args[0]) and args[0].device.type == "meta":
        _record_dynamic_op("item_scalar")
        pol = get_dynamic_trace_policy()
        t0 = args[0]
        if t0.dtype == torch.bool:
            return bool(pol.scalar_default)
        if t0.is_floating_point():
            return float(pol.scalar_default)
        return int(pol.scalar_default)

    if short in ("nonzero", "nonzero_numpy") and args and torch.is_tensor(args[0]) and args[0].device.type == "meta":
        _record_dynamic_op(short)
        pol = get_dynamic_trace_policy()
        t0 = args[0]
        n_el = int(t0.numel())
        nnz = max(1, int(round(pol.nonzero_ratio * n_el))) if (n_el > 0 and pol.nonzero_ratio > 0.0) else 0
        with pause_active_tracer():
            if short == "nonzero_numpy":
                return tuple(torch.empty((nnz,), device="meta", dtype=torch.long) for _ in range(max(1, t0.dim())))
            return torch.empty((nnz, max(1, t0.dim())), device="meta", dtype=torch.long)

    if short == "index" and len(args) >= 2 and isinstance(args[1], (list, tuple)):
        idx_list = args[1]
        if any(torch.is_tensor(idx) and idx.dtype == torch.bool and idx.device.type == "meta" for idx in idx_list):
            _record_dynamic_op("bool_mask_index")
            pol = get_dynamic_trace_policy()
            expanded: list[Any] = []
            with pause_active_tracer():
                for idx in idx_list:
                    if torch.is_tensor(idx) and idx.dtype == torch.bool and idx.device.type == "meta":
                        n_el = int(idx.numel())
                        nnz = max(1, int(round(pol.nonzero_ratio * n_el))) if (n_el > 0 and pol.nonzero_ratio > 0.0) else 0
                        expanded.extend(torch.empty((nnz,), device="meta", dtype=torch.long) for _ in range(max(1, idx.dim())))
                    else:
                        expanded.append(idx)
            args = (args[0], expanded, *args[2:])

    if short == "view_as_complex" and args and torch.is_tensor(args[0]):
        t0 = args[0]
        if t0.dtype in (torch.bfloat16, torch.float16):
            t0 = t0.to(torch.float32)
        if t0.stride(-1) != 1:
            t0 = t0.contiguous()
        args = (t0, *args[1:])
    elif short == "view_as_real" and args and torch.is_tensor(args[0]) and args[0].is_conj():
        args = (args[0].resolve_conj(), *args[1:])
    elif short in ("complex", "polar") and len(args) >= 2 and torch.is_tensor(args[0]) and torch.is_tensor(args[1]):
        if args[0].dtype in (torch.bfloat16, torch.float16) or args[1].dtype in (torch.bfloat16, torch.float16):
            args = (args[0].to(torch.float32), args[1].to(torch.float32), *args[2:])
    elif short in _FFT_OPS and args and torch.is_tensor(args[0]):
        t0 = args[0]
        if t0.dtype in (torch.bfloat16, torch.float16):
            args = (t0.to(torch.float32), *args[1:])
        elif t0.dtype == getattr(torch, "complex32", None):
            args = (t0.to(torch.complex64), *args[1:])

    try:
        return func(*args, **kwargs)
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        msg = str(exc)
        if any(tok in msg for tok in ("should be the same", "must have the same dtype", "expected scalar type")):
            # Handle mixed fp32/bf16/fp16 activations after explicit `.float()` subgraphs (e.g. SSM/RoPE blocks)
            flt_ts = [t for t in _iter_tensors((args, kwargs)) if t.is_floating_point()]
            if len(flt_ts) >= 2:
                pref_dt = flt_ts[1].dtype
                cast_args = tuple(a.to(pref_dt) if (torch.is_tensor(a) and a.is_floating_point()) else a for a in args)
                cast_kw = {
                    k: (v.to(pref_dt) if (torch.is_tensor(v) and v.is_floating_point()) else v)
                    for k, v in kwargs.items()
                }
                return func(*cast_args, **cast_kw)
        if not any(
            tok in msg
            for tok in ("scalarType", "Complex", "BFloat16", "Half", "not implemented", "Unsupported dtype")
        ):
            raise

        # Retry 1: promote low-precision real -> float32 and complex32 -> complex64
        def _upcast(x: Any) -> Any:
            if torch.is_tensor(x):
                if x.dtype in (torch.bfloat16, torch.float16):
                    return x.to(torch.float32)
                if x.dtype == getattr(torch, "complex32", None):
                    return x.to(torch.complex64)
            elif isinstance(x, tuple):
                return tuple(_upcast(v) for v in x)
            elif isinstance(x, list):
                return [_upcast(v) for v in x]
            return x

        up_args = tuple(_upcast(a) for a in args)
        up_kwargs = {k: _upcast(v) for k, v in kwargs.items()}
        try:
            return func(*up_args, **up_kwargs)
        except Exception:
            pass

        # Retry 2: infer output meta shape via real-component projection for ops lacking complex meta kernels
        cplx_inputs = [t for t in _iter_tensors((up_args, up_kwargs)) if t.is_complex()]
        if cplx_inputs:
            target_cdtype = cplx_inputs[0].dtype

            def _to_real(x: Any) -> Any:
                if torch.is_tensor(x) and x.is_complex():
                    return x.real
                if isinstance(x, tuple):
                    return tuple(_to_real(v) for v in x)
                if isinstance(x, list):
                    return [_to_real(v) for v in x]
                return x

            real_out = func(*tuple(_to_real(a) for a in up_args), **{k: _to_real(v) for k, v in up_kwargs.items()})
            if short in ("abs", "angle", "isnan", "isinf"):
                return real_out
            if torch.is_tensor(real_out):
                return torch.empty(real_out.shape, device=real_out.device, dtype=target_cdtype)
        raise


def _dispatch_or_auto_synthesize(
    tracer: Any,
    func: Any,
    fname: str,
    short: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, bool]:
    """Dispatch `func` on meta, or auto-synthesize output & fused Roofline cost if `func` is
    an unregistered `TORCH_LIBRARY` / `torch.ops.<ns>.<op>` operator lacking a `Meta` kernel.
    """
    try:
        return _dispatch_with_complex_fallback(func, short, args, kwargs), False
    except (NotImplementedError, RuntimeError) as exc:
        if not fname.startswith(("aten.", "prim.")):
            in_ts = list(_iter_tensors((args, kwargs)))
            if in_ts and any(t.device.type == "meta" for t in in_ts):
                from .auto_custom import synthesize_missing_meta_custom_op

                out, cost = synthesize_missing_meta_custom_op(func, args, kwargs)
                tracer.record_custom_op(cost, in_ts, out)
                auto_rec = getattr(tracer, "auto_inferred_ops", None)
                if isinstance(auto_rec, dict):
                    auto_rec[cost.name] = "torch_ops_schema"
                return out, True
        raise


def _op_flops(func_name: str, kind: str, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> int:
    short = _short_op_name(func_name)
    tensors_in = [x for x in _iter_tensors(args)]
    tensors_out = [x for x in _iter_tensors(out)]
    if not tensors_out:
        return 0
    out_t = tensors_out[0]
    out_el = int(out_t.numel())

    try:
        if kind == "fft" and tensors_in:
            x0 = tensors_in[0]
            dims = kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], (list, tuple)) else None)
            ref_shape = x0.shape if x0.is_complex() and not out_t.is_complex() else out_t.shape
            if not x0.is_complex() and out_t.is_complex():
                ref_shape = x0.shape
            if dims:
                m_len = 1
                for d in dims:
                    idx = int(d) % max(1, len(ref_shape))
                    m_len *= max(1, int(ref_shape[idx]))
            else:
                m_len = max(2, int(ref_shape[-1])) if len(ref_shape) else 2
            log_m = math.log2(max(2, m_len))
            if x0.is_complex() and out_t.is_complex():
                return int(5.0 * out_el * log_m)
            n_real = int(x0.numel()) if not x0.is_complex() else out_el
            return int(2.5 * n_real * log_m)

        if kind == "gemm":
            if short == "mv" and len(tensors_in) >= 2:
                cf = _complex_pair_mul_factor(tensors_in[0], tensors_in[1])
                return int(cf * 2 * tensors_in[0].numel())
            if short in ("mm", "matmul") and len(tensors_in) >= 2:
                a0, a1 = tensors_in[0], tensors_in[1]
                cf = _complex_pair_mul_factor(a0, a1)
                return int(cf * 2 * a0.numel() * a1.shape[-1])
            if short == "bmm" and len(tensors_in) >= 2:
                a0, a1 = tensors_in[0], tensors_in[1]
                cf = _complex_pair_mul_factor(a0, a1)
                return int(cf * 2 * a0.shape[0] * a0.shape[1] * a0.shape[2] * a1.shape[2])
            if short == "addmm" and len(tensors_in) >= 3:
                mat1, mat2 = tensors_in[1], tensors_in[2]
                cf = _complex_pair_mul_factor(mat1, mat2)
                add_f = 2 if out_t.is_complex() else 1
                return int(cf * 2 * mat1.shape[0] * mat1.shape[1] * mat2.shape[1] + add_f * out_el)
            if short == "baddbmm" and len(tensors_in) >= 3:
                b1, b2 = tensors_in[1], tensors_in[2]
                cf = _complex_pair_mul_factor(b1, b2)
                add_f = 2 if out_t.is_complex() else 1
                return int(cf * 2 * b1.shape[0] * b1.shape[1] * b1.shape[2] * b2.shape[2] + add_f * out_el)
            if short == "linear" and len(tensors_in) >= 2:
                x, w = tensors_in[0], tensors_in[1]
                cf = _complex_pair_mul_factor(x, w)
                return int(cf * 2 * (x.numel() // max(1, x.shape[-1])) * x.shape[-1] * w.shape[0])

        if kind == "conv" and len(tensors_in) >= 2:
            w = tensors_in[1]
            ks = _prod(w.shape[2:]) if w.dim() >= 3 else 1
            cf = _complex_pair_mul_factor(tensors_in[0], w)
            is_transposed = bool(kwargs.get("transposed", args[6] if len(args) > 6 and isinstance(args[6], bool) else False))
            if is_transposed:
                # ConvTranspose: weight is (C_in, C_out // groups, *K) and each input element scatters K*C_out/g MACs
                flops = cf * 2 * int(tensors_in[0].numel()) * int(w.shape[1]) * ks
            else:
                # w.shape[1] already equals in_channels // groups in PyTorch aten.convolution
                flops = cf * 2 * out_el * int(w.shape[1]) * ks
            return int(flops)

        if kind == "deform_conv" and len(tensors_in) >= 3:
            # torchvision::deform_conv2d(input, weight, offset, mask, bias, ...)
            inp, w = tensors_in[0], tensors_in[1]
            ks = _prod(w.shape[2:]) if w.dim() >= 3 else 1
            conv_flops = 2 * out_el * int(w.shape[1]) * ks
            b_sz, c_in = int(inp.shape[0]), int(inp.shape[1])
            spatial_out = out_el // max(1, b_sz * int(out_t.shape[1]))
            use_mask = bool(args[13]) if len(args) > 13 and isinstance(args[13], bool) else (len(tensors_in) >= 4)
            interp_flops = (8 if use_mask else 7) * b_sz * c_in * spatial_out * ks
            return int(conv_flops + interp_flops)

        if kind == "sdpa" and len(tensors_in) >= 2:
            q, k = tensors_in[0], tensors_in[1]
            b_heads = _prod(q.shape[:-2]) if q.dim() >= 2 else 1
            n_q = int(q.shape[-2])
            d = int(q.shape[-1])
            n_kv = int(k.shape[-2])
            is_causal = bool(kwargs.get("is_causal", False))
            if not is_causal and len(args) > 5 and isinstance(args[5], bool):
                is_causal = args[5]
            factor = 2 if is_causal else 4
            return int(factor * b_heads * n_q * n_kv * d)

        if kind == "pool_interp" and tensors_in:
            in_el = int(tensors_in[0].numel())
            if "upsample_bilinear" in short or "upsample_bicubic" in short:
                return int(8 * out_el)
            if "upsample_nearest" in short:
                return 0
            return int(in_el)

        if kind == "reduce" and tensors_in:
            in_el = int(tensors_in[0].numel())
            if "softmax" in short:
                return int(5 * in_el)
            if "norm" in short and "linalg_vector_norm" not in short:
                return int(6 * in_el)
            if short in ("var_mean", "std_mean", "linalg_vector_norm"):
                return int(2 * in_el)
            return int(in_el)

        if kind == "linalg_decomp" and tensors_in:
            a0 = tensors_in[0]
            cf = 4 if a0.is_complex() else 1
            b_sz = _prod(a0.shape[:-2]) if a0.dim() > 2 else 1
            m_d = int(a0.shape[-2]) if a0.dim() >= 2 else 1
            n_d = int(a0.shape[-1]) if a0.dim() >= 2 else 1
            p_min, q_max = min(m_d, n_d), max(m_d, n_d)
            if "qr" in short:
                mode = str(kwargs.get("mode", args[1] if len(args) > 1 and isinstance(args[1], str) else "reduced")).lower()
                if m_d >= n_d:
                    w_r = 2.0 * m_d * (n_d**2) - (2.0 / 3.0) * (n_d**3)
                    if mode == "r":
                        w_qr = w_r
                    elif mode == "complete":
                        w_qr = 4.0 * (m_d**2) * n_d - 2.0 * m_d * (n_d**2) + (2.0 / 3.0) * (n_d**3)
                    else:
                        w_qr = 4.0 * m_d * (n_d**2) - (4.0 / 3.0) * (n_d**3)
                else:
                    w_r = 2.0 * (m_d**2) * n_d - (2.0 / 3.0) * (m_d**3)
                    w_qr = w_r if mode == "r" else (2.0 * (m_d**2) * n_d + (2.0 / 3.0) * (m_d**3))
                return int(cf * b_sz * max(1.0, w_qr))
            if "svd" in short:
                full_m = bool(kwargs.get("full_matrices", args[1] if len(args) > 1 and isinstance(args[1], bool) else True))
                comp_uv = bool(kwargs.get("compute_uv", args[2] if len(args) > 2 and isinstance(args[2], bool) else True))
                if not comp_uv:
                    w_svd = 4.0 * q_max * (p_min**2) - (4.0 / 3.0) * (p_min**3) + 6.0 * (p_min**2)
                elif not full_m:
                    w_svd = 6.0 * q_max * (p_min**2) + 10.0 * (p_min**3)
                else:
                    w_svd = 4.0 * (q_max**2) * p_min + 4.0 * q_max * (p_min**2) + 10.0 * (p_min**3)
                return int(cf * b_sz * max(1.0, w_svd))
            if "cholesky" in short:
                return int(cf * b_sz * max(1.0, (1.0 / 3.0) * (n_d**3)))
            if "triangular" in short and len(tensors_in) >= 2:
                b_out = _prod(out_t.shape[:-2]) if out_t.dim() > 2 else b_sz
                if short == "triangular_solve":
                    b_mat, a_mat = tensors_in[0], tensors_in[1]
                    n_tri = int(a_mat.shape[-1]) if a_mat.dim() >= 2 else 1
                    k_rhs = int(b_mat.shape[-1]) if b_mat.dim() >= 2 else 1
                else:
                    a_mat, b_mat = tensors_in[0], tensors_in[1]
                    n_tri = int(a_mat.shape[-1]) if a_mat.dim() >= 2 else 1
                    left = bool(kwargs.get("left", args[3] if len(args) > 3 and isinstance(args[3], bool) else True))
                    if b_mat.dim() < 2 or out_t.dim() < 2:
                        k_rhs = 1
                    else:
                        k_rhs = int(out_t.shape[-1]) if left else int(out_t.shape[-2])
                return int(cf * b_out * max(1, (n_tri**2) * max(1, k_rhs)))
            if "eigh" in short or "inv" in short:
                return int(cf * b_sz * max(1.0, (8.0 / 3.0) * (n_d**3)))
            if "solve" in short and len(tensors_in) >= 2:
                b_out = _prod(out_t.shape[:-2]) if out_t.dim() > 2 else b_sz
                b_mat = tensors_in[1]
                left = bool(kwargs.get("left", args[2] if len(args) > 2 and isinstance(args[2], bool) else True))
                if b_mat.dim() < 2 or out_t.dim() < 2:
                    k_rhs = 1
                else:
                    k_rhs = int(out_t.shape[-1]) if left else int(out_t.shape[-2])
                w_lu = 0.0 if "lu_solve" in short else (2.0 / 3.0) * (n_d**3)
                return int(cf * b_out * max(1.0, w_lu + 2.0 * (n_d**2) * max(1, k_rhs)))
            return int(cf * b_sz * max(1.0, (2.0 / 3.0) * (n_d**3)))

        if kind == "cdist" and len(tensors_in) >= 2:
            x1, x2 = tensors_in[0], tensors_in[1]
            n_pairs = max(1, int(out_t.numel()))
            d_f = int(x1.shape[-1]) if x1.dim() >= 1 else 1
            p_norm = 2.0 if short == "_euclidean_dist" else float(
                kwargs.get("p", args[2] if len(args) > 2 and isinstance(args[2], (int, float)) else 2.0)
            )
            comp_mode = kwargs.get("compute_mode", args[3] if len(args) > 3 else None)
            if short == "_euclidean_dist" or (p_norm == 2.0 and comp_mode in (None, 0, 1)):
                n1 = int(x1.numel()) // max(1, d_f)
                n2 = int(x2.numel()) // max(1, d_f)
                return int(2 * d_f * (n1 + n2) + n_pairs * (2 * d_f + 3))
            if p_norm in (0.0, 1.0) or math.isinf(p_norm):
                return int(n_pairs * 2 * d_f)
            if p_norm == 2.0:
                return int(n_pairs * (3 * d_f + 1))
            return int(n_pairs * (5 * d_f + 2))

        if kind == "scatter_atomic" and tensors_in:
            n_upd, _, is_accum, _ = _scatter_domain_info(short, args, kwargs, tensors_in, out_t)
            return int(n_upd) if is_accum else 0

        if kind == "spatial_mem":
            if short == "scatter_add" and len(tensors_in) >= 3:
                return int(tensors_in[2].numel())
            return 0

        if kind == "pointwise":
            if short in _ZERO_FLOP_PW_OPS:
                return 0
            if short in ("polar", "angle"):
                return int(6 * out_el)
            any_cplx = out_t.is_complex() or any(t.is_complex() for t in tensors_in)
            if any_cplx:
                if short == "abs":
                    return int(4 * out_el)
                if short == "conj_physical":
                    return int(out_el)
                both_cplx = len(tensors_in) >= 2 and tensors_in[0].is_complex() and tensors_in[1].is_complex()
                if short in ("add", "sub", "rsub"):
                    return int((2 if both_cplx else 1) * out_el)
                if short == "mul":
                    return int((6 if both_cplx else 2) * out_el)
                if short in ("div", "true_divide"):
                    return int((11 if both_cplx else 2) * out_el)
                if short in _FMA_PW_OPS:
                    return int(8 * out_el)
                if short in _TRANSCENDENTAL_PW_OPS:
                    return int(8 * out_el)
                return int(2 * out_el)
            if short in _FMA_PW_OPS:
                return int(2 * out_el)
            if short in _TRANSCENDENTAL_PW_OPS:
                return int(4 * out_el)
            return int(out_el)

        # Fallback to PyTorch's built-in `torch.utils.flop_counter.flop_registry` for newer ATen ops
        # (e.g. `_scaled_mm`, `_grouped_mm`, `_scaled_grouped_mm`, `addbmm`, `_efficient_attention_forward`).
        if short not in _ZERO_FLOP_PW_OPS:
            try:
                from torch.utils._pytree import tree_map
                from torch.utils.flop_counter import flop_registry

                pkt = getattr(torch.ops.aten, short, None)
                flop_fn = flop_registry.get(pkt) if pkt is not None else None
                if flop_fn is not None:
                    _to_sh = lambda x: x.shape if torch.is_tensor(x) else x
                    res_f = flop_fn(
                        *tree_map(_to_sh, args),
                        **tree_map(_to_sh, kwargs),
                        out_val=tree_map(_to_sh, out),
                    )
                    if isinstance(res_f, (int, float)) and res_f > 0:
                        return int(res_f)
            except Exception:
                pass
    except Exception:
        return 0
    return 0


def _scatter_domain_info(
    short: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    in_tensors: list[torch.Tensor],
    out_t: torch.Tensor | None = None,
) -> tuple[int, int, bool, tuple[int, int]]:
    """Return `(n_updated_elems, total_unfused_bytes, is_accumulating_rmw, (src_updates, dst_slots))`."""
    if not in_tensors:
        return 0, 0, False, (0, 1)
    dst_t = in_tensors[0]
    elem_b = int(dst_t.element_size())
    dst_el = max(1, int(dst_t.numel()))
    dst_b = _tensor_nbytes(dst_t)
    is_inplace = short.endswith("_")

    if short in ("scatter_add", "scatter_add_", "scatter_reduce", "scatter_reduce_") and len(in_tensors) >= 3:
        dim = int(kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], int) else 0))
        idx_t = in_tensors[1]
        src_t = in_tensors[2]
        n_upd = min(int(idx_t.numel()), int(src_t.numel()))
        upd_b = n_upd * elem_b
        idx_b = _tensor_nbytes(idx_t)
        dst_axis = max(1, int(dst_t.shape[dim])) if dst_t.dim() > 0 and -dst_t.dim() <= dim < dst_t.dim() else 1
        idx_axis = int(idx_t.shape[dim]) if idx_t.dim() > 0 and -idx_t.dim() <= dim < idx_t.dim() else max(1, n_upd)
        total_b = (idx_b + 3 * upd_b) if is_inplace else (idx_b + upd_b + 2 * dst_b)
        return n_upd, total_b, True, (max(0, idx_axis), dst_axis)

    if short in ("index_add", "index_add_") and len(in_tensors) >= 3:
        dim = int(kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], int) else 0))
        idx_t = in_tensors[1]
        src_t = in_tensors[2]
        dst_axis = max(1, int(dst_t.shape[dim])) if dst_t.dim() > 0 and -dst_t.dim() <= dim < dst_t.dim() else 1
        slice_el = dst_el // dst_axis
        k_idx = int(idx_t.numel())
        n_upd = min(int(src_t.numel()), k_idx * slice_el)
        upd_b = n_upd * elem_b
        idx_b = _tensor_nbytes(idx_t)
        total_b = (idx_b + 3 * upd_b) if is_inplace else (idx_b + upd_b + 2 * dst_b)
        return n_upd, total_b, True, (k_idx, dst_axis)

    val_t = in_tensors[-1]
    idx_list = list(_iter_tensors(args[1])) if len(args) > 1 else in_tensors[1:-1]
    accumulate = bool(kwargs.get("accumulate", args[3] if len(args) > 3 and isinstance(args[3], bool) else False))
    idx_b = sum(_tensor_nbytes(t) for t in idx_list)
    if idx_list:
        any_bool = any(t.dtype == torch.bool for t in idx_list)
        if any_bool:
            k_idx = max(1, int(idx_list[0].numel()))
            n_upd = dst_el
            dst_slots = dst_el
        else:
            bcast_shape = torch.broadcast_shapes(*(tuple(int(s) for s in t.shape) for t in idx_list))
            k_idx = _prod(bcast_shape)
            n_indexed_dims = min(dst_t.dim(), len(idx_list))
            indexed_domain = _prod(dst_t.shape[:n_indexed_dims]) if n_indexed_dims > 0 else 1
            trailing_el = dst_el // max(1, indexed_domain)
            n_upd = k_idx * trailing_el
            dst_slots = max(1, indexed_domain)
    else:
        k_idx = 1
        n_upd = dst_el
        dst_slots = 1
    val_read_b = min(_tensor_nbytes(val_t), n_upd * elem_b)
    upd_b = n_upd * elem_b
    if is_inplace:
        total_b = idx_b + val_read_b + (2 * upd_b if accumulate else upd_b)
    else:
        total_b = idx_b + val_read_b + 2 * dst_b
    return n_upd, total_b, accumulate, (k_idx, dst_slots)


def _merge_byte_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = sorted((int(a), int(b)) for a, b in ivs if b > a)
    if not clean:
        return []
    merged = [clean[0]]
    for s, e in clean[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _interval_overlap_bytes(a_ivs: list[tuple[int, int]], b_ivs: list[tuple[int, int]]) -> int:
    if not a_ivs or not b_ivs:
        return 0
    i = j = 0
    tot = 0
    while i < len(a_ivs) and j < len(b_ivs):
        s = max(a_ivs[i][0], b_ivs[j][0])
        e = min(a_ivs[i][1], b_ivs[j][1])
        if e > s:
            tot += e - s
        if a_ivs[i][1] < b_ivs[j][1]:
            i += 1
        else:
            j += 1
    return tot


def CostMeter(*args: Any, **kwargs: Any):
    """Unified FakeTensor/Meta tracer alias backed by `autodiff_bounds._DAGTraceMeter`."""
    from .autodiff_bounds import _DAGTraceMeter

    return _DAGTraceMeter(*args, **kwargs)


def analyze(
    model: torch.nn.Module,
    input_shape: Any,
    gpu: Any,
    warmup: bool = True,
    quiet: bool = True,
    dtype: Any = torch.float32,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    enable_custom_ops: bool = True,
    eval_mode: bool = True,
) -> dict[str, Any]:
    """Trace model once via the unified `ComputeDAG` tracer (zero VRAM, caller unmutated)."""
    del warmup
    from .autodiff_bounds import dag_from_torch_module

    target_dtype = _parse_dtype(dtype)
    dag = dag_from_torch_module(
        model,
        input_shape,
        dtype=target_dtype,
        gpu=gpu,
        input_requires_grad=False,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
        enable_custom_ops=enable_custom_ops,
        eval_mode=eval_mode,
    )
    ss = dag.notes["stage_summary"]
    fwd_error = dag.notes.get("trace_error")
    stages = ss["stages"]
    per = ss["rec"]
    n_ops = int(ss["n_ops"])
    n_kernels = int(ss["n_kernels"])
    n_view_ops = int(ss["n_view_ops"])
    serial_steps_list = ss["stage_serial_steps"] if len(ss["stage_serial_steps"]) == len(stages) else [1.0] * len(stages)
    bwd_ratios_list = ss["stage_bwd_ratios"] if len(ss["stage_bwd_ratios"]) == len(stages) else [2.0] * len(stages)
    n_stages = max(1, len(stages)) if n_kernels > 0 else 0

    W_total = float(sum(w for w, _ in stages))
    Q_fused = float(sum(q for _, q in stages))
    Q_unfused = float(sum(v["bytes"] for v in per.values()))
    Q_min_io = float(ss["Q_min_io_bytes"])

    f_eff = float(gpu.peak_flops(target_dtype)) if hasattr(gpu, "peak_flops") else float(gpu.F)
    bw = float(gpu.BW)
    tau_g = float(getattr(gpu, "tau_graph", None) or 0.93e-6)
    tau_e = float(getattr(gpu, "tau_eager", None) or gpu.t)

    t_stage_fwd = (
        sum(max(w / f_eff, q / bw, s_step * tau_g) for (w, q), s_step in zip(stages, serial_steps_list))
        if stages
        else 0.0
    )
    t_stage_bwd = (
        sum(
            max(b_ratio * w / f_eff, 2.0 * q / bw, s_step * tau_g)
            for (w, q), s_step, b_ratio in zip(stages, serial_steps_list, bwd_ratios_list)
        )
        if stages
        else 0.0
    )
    t_stage_train = t_stage_fwd + t_stage_bwd

    t_abs_compute = W_total / f_eff
    t_abs_mem = Q_min_io / bw
    t_abs_floor_fwd = max(t_abs_compute, t_abs_mem, tau_g if stages else 0.0)

    t_compute = W_total / f_eff
    t_memory = Q_fused / bw
    t_serial = sum(serial_steps_list) * tau_g if stages else 0.0
    t_no_fusion = max(t_compute, Q_unfused / bw, n_kernels * tau_g)
    t_eager = t_stage_fwd + n_kernels * tau_e

    stage_comp_tot = sum(w / f_eff for w, _ in stages)
    stage_mem_tot = sum(q / bw for _, q in stages)
    stage_ser_tot = sum(serial_steps_list) * tau_g if stages else 0.0
    binding = max(
        {"compute": stage_comp_tot, "memory": stage_mem_tot, "serial": stage_ser_tot}.items(),
        key=lambda kv: kv[1],
    )[0]
    ai = W_total / max(Q_fused, 1.0)

    stage_l2_hits = ss["stage_l2_hits"]
    unique_param_bytes = int(ss["unique_param_bytes"])
    max_param_reuse = int(ss["max_param_reuse"])
    repeated_param_bytes = int(sum(stage_l2_hits))
    max_stage_act_bytes = int(ss["max_stage_act_bytes"])

    l2_cap = float(getattr(gpu, "sram_bytes", 0.0) or 0.0)
    l2_bw = float(getattr(gpu, "l2_bw_gbs", 0.0) or 0.0) * 1e9
    l2_recurrent_resident = bool(
        repeated_param_bytes > 0
        and max_param_reuse > 1
        and l2_cap > 0
        and (unique_param_bytes + max_stage_act_bytes) <= 0.85 * l2_cap
    )
    if l2_recurrent_resident and l2_bw > bw and stages:
        t_stage_l2_rec = sum(
            max(w / f_eff, float(max(0, q - hit_b)) / bw + float(hit_b) / l2_bw, s_step * tau_g)
            for (w, q), hit_b, s_step in zip(stages, stage_l2_hits, serial_steps_list)
        )
    else:
        t_stage_l2_rec = t_stage_fwd

    top = sorted(per.items(), key=lambda kv: -kv[1]["count"])[:12]
    caveats: list[str] = []
    if any(_short_op_name(key) == "masked_fill" for key in per):
        caveats.append(
            "Out-of-place masked_fill may copy its input in some eager backends. "
            "The static estimate does not charge a backend-specific copy. "
            "Check device_to_device_copies with proofline gap --from-trace TRACE.json."
        )
    out: dict[str, Any] = {
        "runtime_caveats": caveats,
        "ok": fwd_error is None,
        "error": fwd_error,
        "dtype": str(target_dtype).replace("torch.", ""),
        "n_ops": n_ops,
        "n_kernels": n_kernels,
        "n_view_ops": n_view_ops,
        "n_stages": n_stages,
        "W_GFLOP": W_total / 1e9,
        "Q_MB": Q_fused / 1e6,
        "Q_fused_MB": Q_fused / 1e6,
        "Q_unfused_MB": Q_unfused / 1e6,
        "Q_min_io_MB": Q_min_io / 1e6,
        "arithmetic_intensity": ai,
        "binding": binding,
        "T_compute_us": t_compute * 1e6,
        "T_memory_us": t_memory * 1e6,
        "T_serial_us": t_serial * 1e6,
        "T_stage_fwd_us": t_stage_fwd * 1e6,
        "T_stage_l2_recurrent_us": t_stage_l2_rec * 1e6,
        "max_param_reuse_steps": max_param_reuse,
        "l2_recurrent_resident": l2_recurrent_resident,
        "repeated_param_MB": repeated_param_bytes / 1e6,
        "host_sync_ops": dict(ss["host_sync_ops"]),
        "T_stage_train_us": t_stage_train * 1e6,
        "T_abs_floor_fwd_us": t_abs_floor_fwd * 1e6,
        "T_no_fusion_us": t_no_fusion * 1e6,
        "T_fused_us": t_stage_fwd * 1e6,
        "T_eager_us": t_eager * 1e6,
        "fusion_gain_x": t_eager / max(t_stage_fwd, 1e-18),
        "top_ops": [(_short_op_name(k), v["count"]) for k, v in top],
        "custom_ops_used": dict(dag.notes.get("custom_ops_used", {})),
        "auto_inferred_ops": dict(dag.notes.get("auto_inferred_ops", {})),
        "dynamic_ops_used": dict(dag.notes.get("dynamic_ops_used", {})),
        "rec": per,
        "stages": stages,
    }
    if not quiet:
        print(
            "ok=%s dtype=%s kernels=%d (views=%d) stages=%d W=%.3f GFLOP Q_fused=%.2f MB (unfused=%.2f MB) AI=%.1f FLOP/B"
            % (
                out["ok"],
                out["dtype"],
                n_kernels,
                n_view_ops,
                n_stages,
                out["W_GFLOP"],
                out["Q_fused_MB"],
                out["Q_unfused_MB"],
                ai,
            )
        )
        if fwd_error:
            print("  trace error:", fwd_error)
        for caveat in caveats:
            print("  Note:", caveat)
        print(
            "  T_stage_fwd %.1f us | T_stage_train %.1f us | T_abs_floor %.1f us | T_eager %.1f us | binding=%s"
            % (
                out["T_stage_fwd_us"],
                out["T_stage_train_us"],
                out["T_abs_floor_fwd_us"],
                out["T_eager_us"],
                binding,
            )
        )
    return out


# ---------------------------------------------------------------- ranking
def compare_models(
    models: dict[str, torch.nn.Module] | list[torch.nn.Module] | tuple[torch.nn.Module, ...],
    input_shape: tuple[int, ...],
    gpu: Any,
    names: list[str] | None = None,
    use: str = "stage_fwd",
    dtype: Any = torch.float32,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
) -> list[dict[str, Any]]:
    """Trace multiple models and rank by requested floor key."""
    if isinstance(models, (list, tuple)):
        names = names or [f"m{i}" for i in range(len(models))]
        models = dict(zip(names, models))

    key_map = {
        "eager": "T_eager_us",
        "fused": "T_stage_fwd_us",
        "stage_fwd": "T_stage_fwd_us",
        "stage_train": "T_stage_train_us",
        "abs_floor": "T_abs_floor_fwd_us",
    }
    sort_key = key_map.get(use, "T_stage_fwd_us")
    rows: list[dict[str, Any]] = []
    for name, m in models.items():
        r = analyze(m, input_shape, gpu, quiet=True, dtype=dtype, custom_ops=custom_ops, custom_modules=custom_modules)
        r_row = dict(r)
        r_row["name"] = name
        r_row["sort_val"] = float(r[sort_key])
        rows.append(r_row)

    rows.sort(key=lambda x: (not bool(x.get("ok", True)), x["sort_val"]))
    ok_vals = [r["sort_val"] for r in rows if r.get("ok", True)]
    best = max(ok_vals[0], 1e-12) if ok_vals else (max(rows[0]["sort_val"], 1e-12) if rows else 1.0)
    for r in rows:
        r["vs_best"] = (r["sort_val"] / best) if r.get("ok", True) else None
    return rows


def _format_input_spec(spec: Any) -> str:
    if torch.is_tensor(spec):
        dt = str(spec.dtype).replace("torch.", "")
        return f"{tuple(spec.shape)}:{dt}"
    if isinstance(spec, Mapping):
        return "{" + ", ".join(f"{k}={_format_input_spec(v)}" for k, v in spec.items()) + "}"
    if isinstance(spec, (tuple, list)):
        if spec and all(isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in spec):
            return str(tuple(int(x) for x in spec))
        return "(" + ", ".join(_format_input_spec(v) for v in spec) + ")"
    return str(spec)


def print_compare(
    models: dict[str, torch.nn.Module] | list[torch.nn.Module] | tuple[torch.nn.Module, ...],
    input_shape: Any,
    gpu: Any,
    names: list[str] | None = None,
    use: str = "stage_fwd",
    dtype: Any = torch.float32,
    phase: str = "both",
) -> list[dict[str, Any]]:
    rows = compare_models(models, input_shape, gpu, names=names, use=use, dtype=dtype)
    dt_str = str(_parse_dtype(dtype)).replace("torch.", "")
    col_w = min(36, max(16, max((len(str(r["name"])) for r in rows), default=16)))
    print(gpu)
    print("input %s | dtype=%s | ranked by T_%s (lower = faster floor)" % (_format_input_spec(input_shape), dt_str, use))
    print()
    if phase == "forward":
        hdr = f"%-{col_w}s %10s %10s %7s %7s %8s %9s %7s %8s"
        print(hdr % ("model", "T_fwd(us)", "T_eag(us)", "vsBest", "stages", "W(GF)", "Q_f(MB)", "AI", "binding"))
        print("-" * (col_w + 76))
        for r in rows:
            mark = "" if r["ok"] else " *"
            vs_str = ("%6.2fx" % r["vs_best"]) if r["ok"] else "   ERR "
            print(
                f"%-{col_w}s %10.1f %10.1f %7s %7d %8.3f %9.2f %7.1f %8s%s"
                % (
                    r["name"][:col_w],
                    r["T_stage_fwd_us"],
                    r["T_eager_us"],
                    vs_str,
                    r["n_stages"],
                    r["W_GFLOP"],
                    r["Q_fused_MB"],
                    r["arithmetic_intensity"],
                    r["binding"],
                    mark,
                )
            )
    else:
        hdr = f"%-{col_w}s %10s %10s %10s %7s %7s %8s %9s %8s"
        print(hdr % ("model", "T_fwd(us)", "T_trn(us)", "T_eag(us)", "vsBest", "stages", "W(GF)", "Q_f(MB)", "binding"))
        print("-" * (col_w + 80))
        for r in rows:
            mark = "" if r["ok"] else " *"
            vs_str = ("%6.2fx" % r["vs_best"]) if r["ok"] else "   ERR "
            print(
                f"%-{col_w}s %10.1f %10.1f %10.1f %7s %7d %8.3f %9.2f %8s%s"
                % (
                    r["name"][:col_w],
                    r["T_stage_fwd_us"],
                    r["T_stage_train_us"],
                    r["T_eager_us"],
                    vs_str,
                    r["n_stages"],
                    r["W_GFLOP"],
                    r["Q_fused_MB"],
                    r["binding"],
                    mark,
                )
            )
    failed = [r for r in rows if not r["ok"]]
    if failed:
        print("\n* trace failed on %d model(s):" % len(failed))
        for r in failed:
            print("  - %s: %s" % (r["name"], r.get("error") or "unsupported op during meta/FakeTensor trace"))
    return rows
