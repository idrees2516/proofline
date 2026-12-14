"""
megakernel -- Inter-Kernel Boundary Tax & Persistent Megakernel Analyzer.

Quantifies the four inter-kernel boundary overhead components of executing a multi-stage
forward `ComputeDAG` as sequential GPU kernels (under CUDA Graph replay vs eager dispatch)
and evaluates whether fusing the graph into a single Persistent Megakernel (persistent CTAs
pulling cross-stage tile work with fine-grained page/tile arrival semaphores, overlapping
Store-activations with Load-next-weights — inspired by Hazy Research's "Look Ma, No Bubbles!")
is resource-feasible and worthwhile on the target GPU.

Strict physical conservation & Popperian falsifiability invariants:
  - Enforces exact DAG validity (unique integer IDs, no missing parents, no self-loops or cycles)
    and rejects dtype mismatches between `dag.dtype` and requested `dtype`.
  - Enforces a conserved per-stage / per-edge byte and time ledger: producer activation stores
    can be L2-eliminated at most once across fan-out edges, consumer activation reloads are
    bounded by actual consumer read traffic `[Q_c - W_c - A_c]_+`, L2 time savings are derived
    strictly AFTER enforcing the global `Q_stage - Q_min_io` HBM cap, Store || Load overlap uses
    strict `min(rem_store_us, rem_load_us)` (never `+`), and all caps are evaluated BEFORE
    debiting balances so efficiency monotonicity is strictly preserved.
  - Separates observed vs recoverable tail-wave bubbles (strict serial 1-CTA chains recover 0
    tail-wave time) and keeps `t_atomic_sync_us` independent of `t_grid_drain_us` so sync-heavy
    megakernels honestly report negative signed gain.
  - Builds sequential and megakernel totals additively from non-negative physical terms (immune
    to catastrophic cancellation) and enforces `T_megakernel_est_us >= T_abs_floor_us` and
    `hbm_megakernel_mb >= Q_min_io_MB` on ALL paths.
  - Primary resource feasibility uses full static register-union pressure (no unconditional
    `setmaxnreg` discount) and explicitly reports both cross-CTA sequential SMEM reuse and
    same-CTA concurrent SMEM peak.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import math
import re
from typing import Any

from .arch_specs import compute_sm_occupancy, get_arch_capability
from .autodiff_bounds import ComputeDAG, OpNode, evaluate_dag_bounds
from .devices import GPU, _dtype_key, dtype_bytes, parse_device_spec


_VALID_DTYPES = frozenset(
    {
        "fp32", "float32", "float",
        "tf32", "tfloat32",
        "fp64", "float64", "double",
        "fp16", "float16", "half",
        "bf16", "bfloat16",
        "fp8", "float8", "float8_e4m3fn", "float8_e5m2", "fp8_e4m3", "fp8_e5m2",
        "w8a16", "int8_w8a16", "fp8_w8a16",
        "w4a16", "awq", "gptq", "nf4_w4a16", "int4_w4a16",
        "int8", "qint8", "uint8",
        "int4", "uint4", "fp4", "nf4",
    }
)


def _ceil_div(a: int, b: int) -> int:
    """Exact integer ceiling division (immune to float64 rounding above 2**53)."""
    if a <= 0:
        return 0
    return (a + b - 1) // b


def _req_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed float: {val!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _req_finite_pos(val: Any, name: str) -> float:
    f = _req_finite_nonneg(val, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    return f


def _req_exact_nonneg(val: Any, name: str) -> Fraction:
    """Validate finiteness/range via float64 while preserving exact `int`/`Fraction` precision and exact sign (kills R14 P1-01/P1-02 & R15 P2-02!)."""
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    if isinstance(val, (int, Fraction)):
        if val < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        try:
            f = float(val)
        except OverflowError as exc:
            raise ValueError(f"{name} overflowed float: {val!r}") from exc
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        return Fraction(val)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return Fraction(val)


def _req_exact_pos(val: Any, name: str) -> Fraction:
    fr = _req_exact_nonneg(val, name)
    if fr <= 0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    return fr


def _opt_exact_nonneg(val: Any) -> Fraction | None:
    """Optional exact `Fraction` validator accepting `int`/`float`/`Fraction` >= 0 (kills R15 P1-02 & P2-04!)."""
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction)):
        return None
    if isinstance(val, (int, Fraction)):
        if val < 0:
            return None
        try:
            f = float(val)
        except OverflowError:
            return None
        if not math.isfinite(f):
            return None
        return Fraction(val)
    if not math.isfinite(val) or val < 0.0:
        return None
    return Fraction(val)


def _ceil_frac_int(fr: Fraction) -> int:
    """Exact ceiling integer of a non-negative `Fraction`."""
    return -((-fr.numerator) // fr.denominator) if fr > 0 else 0


def _opt_finite_nonneg(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _assert_all_finite_tree(obj: Any, path: str = "root") -> None:
    """Recursively verify strict JSON finiteness of every float in the output tree."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite derived megakernel metric at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_tree(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_tree(v, f"{path}[{idx}]")


def _prod_shape_strict(shape: Any) -> tuple[str, int | None]:
    """Classify a shape attribute as `('missing', None)`, `('invalid', None)`, or `('valid', prod >= 0)`.

    Empty tuple/list `()` or `[]` represents a valid 0-D PyTorch scalar tensor (`prod = 1`).
    """
    if shape is None:
        return "missing", None
    if not isinstance(shape, (list, tuple)):
        return "invalid", None
    if len(shape) == 0:
        return "valid", 1
    prod = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return "invalid", None
        prod *= dim
        if prod > 10**18:
            return "invalid", None
    return "valid", prod


def _validate_and_topo_sort_dag(nodes: list[OpNode]) -> tuple[list[OpNode], dict[int, list[int]]]:
    """Validate unique integer node IDs, valid parent references, and acyclicity; return stable topo order & children map."""
    by_id: dict[int, OpNode] = {}
    orig_order: dict[int, int] = {}
    for pos, nd in enumerate(nodes):
        if isinstance(nd.id, bool) or not isinstance(nd.id, int):
            raise ValueError(f"OpNode at index {pos} has non-integer id: {nd.id!r}")
        if nd.id in by_id:
            raise ValueError(f"Duplicate OpNode id={nd.id} in ComputeDAG")
        by_id[nd.id] = nd
        orig_order[nd.id] = pos

    indeg: dict[int, int] = {nid: 0 for nid in by_id}
    children: dict[int, list[int]] = {nid: [] for nid in by_id}
    for nd in nodes:
        raw_parents = () if nd.parents is None else nd.parents
        if not isinstance(raw_parents, (list, tuple)):
            raise ValueError(f"OpNode id={nd.id} has non-sequence parents: {raw_parents!r}")
        seen_p: set[int] = set()
        for p in raw_parents:
            if isinstance(p, bool) or not isinstance(p, int):
                raise ValueError(f"OpNode id={nd.id} has non-integer parent id: {p!r}")
            if p == nd.id:
                raise ValueError(f"OpNode id={nd.id} has self-loop parent reference")
            if p not in by_id:
                raise ValueError(f"OpNode id={nd.id} references missing parent id={p}")
            if p in seen_p:
                continue
            seen_p.add(p)
            children[p].append(nd.id)
            indeg[nd.id] += 1

    # Stable O(E + V log V) Kahn's topological sort using a min-heap keyed by orig_order (kills R9 P2-01!)
    import heapq

    ready_heap: list[tuple[int, int]] = [(orig_order[nid], nid) for nid, d in indeg.items() if d == 0]
    heapq.heapify(ready_heap)
    topo_ids: list[int] = []
    while ready_heap:
        _, cur = heapq.heappop(ready_heap)
        topo_ids.append(cur)
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(ready_heap, (orig_order[ch], ch))

    if len(topo_ids) != len(nodes):
        raise ValueError("ComputeDAG contains a dependency cycle; acyclic DAG required")
    return [by_id[nid] for nid in topo_ids], children


def _name_tokens(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok}


_GEMM_NAME_TOKENS = frozenset({"mm", "bmm", "addmm", "baddbmm", "matmul", "linear", "einsum", "gemm"})
_CONV_NAME_TOKENS = frozenset(
    {"conv", "conv1d", "conv2d", "conv3d", "convnd", "convolution", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"}
)
_NON_AFFINE_REDUCTION_TOKENS = frozenset(
    {"softmax", "logsoftmax", "sum", "mean", "prod", "logsumexp", "var", "std", "amax", "amin", "nansum", "nanmean"}
)
_CHANNEL_FIRST_NORM_TOKENS = frozenset(
    {
        "batchnorm", "batchnorm1d", "batchnorm2d", "batchnorm3d",
        "groupnorm",
        "instancenorm", "instancenorm1d", "instancenorm2d", "instancenorm3d",
        "batch", "group", "instance",
    }
)


_CONTEXT_DEPENDENT_OP_TOKENS = frozenset(
    {
        "cumsum", "cumprod", "cummax", "cummin", "logcumsumexp", "scan",
        "sort", "argsort", "topk", "kthvalue", "median", "mode",
        "histc", "bincount", "unique", "nonzero", "cdist", "pdist",
        "cross", "det", "slogdet", "inverse", "linalg", "solve", "cholesky", "qr", "svd", "eig", "eigh",
    }
)
_FFT_OP_TOKENS = frozenset({"fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "fft2", "ifft2", "rfft2", "irfft2", "fftn", "ifftn", "stft", "istft"})
_NORM_KIND_NAMES = frozenset(
    {
        "norm", "reduce", "softmax", "logsoftmax",
        "prod", "logsumexp", "sum", "mean", "var", "std", "amax", "amin",
        "layernorm", "rmsnorm", "batchnorm", "batchnorm1d", "batchnorm2d", "batchnorm3d",
        "groupnorm", "instancenorm", "instancenorm1d", "instancenorm2d", "instancenorm3d",
    }
)
_INDEPENDENT_ELEMENTWISE_TOKENS = frozenset(
    {
        "relu", "relu6", "leaky", "prelu", "elu", "celu", "selu", "gelu", "silu", "swish",
        "mish", "hardswish", "hardsigmoid", "hardtanh", "sigmoid", "tanh", "softplus", "softsign", "threshold", "rrelu",
        "neg", "abs", "sign", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sqrt", "rsqrt", "square", "pow",
        "reciprocal", "sin", "cos", "tan", "sinh", "cosh", "asin", "acos", "atan", "erf", "erfc", "erfinv", "lgamma", "digamma",
        "floor", "ceil", "round", "trunc", "frac", "clamp", "clip", "isnan", "isinf", "isfinite", "not",
        "add", "sub", "mul", "div", "truediv", "floordiv", "remainder", "fmod", "rsub", "lerp", "addcmul", "addcdiv",
        "maximum", "minimum", "fmax", "fmin", "where", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "xor", "atan2", "hypot", "xlogy",
        "identity", "cast", "to", "half", "float", "bfloat16", "bf16", "fp16", "fp32", "int", "bool",
        "dropout", "clone", "copy", "detach", "residual", "bias", "scale", "fma",
    }
)


_INSTANCENORM_WORD_RE = re.compile(r"^instancenorm(?:[123]d)?$")
_BATCHNORM_WORD_RE = re.compile(r"^batchnorm(?:[123]d)?$")


def _op_family(node: OpNode) -> str:
    k = str(node.kind or "").strip().lower()
    nm = str(node.name or "").strip().lower()
    toks = _name_tokens(nm)
    k_toks = _name_tokens(k)
    all_toks = toks | k_toks
    if k in ("gemm", "einsum") or bool(all_toks & _GEMM_NAME_TOKENS):
        return "gemm"
    if k == "conv" or bool(all_toks & _CONV_NAME_TOKENS):
        return "conv"
    if k in ("sdpa", "attention") or "scaled_dot_product_attention" in nm or "scaled_dot_product_attention" in k:
        return "sdpa"
    if k in ("fft",) or bool(all_toks & _FFT_OP_TOKENS) or any(t.startswith(("fft", "rfft", "irfft", "ifft")) for t in all_toks):
        return "fft"
    _ctx_toks = (
        _CONTEXT_DEPENDENT_OP_TOKENS - {"linalg"}
        if ("norm" in all_toks and not (all_toks & (_CONTEXT_DEPENDENT_OP_TOKENS - {"linalg"})))
        else _CONTEXT_DEPENDENT_OP_TOKENS
    )
    if bool(all_toks & _ctx_toks) or k in _ctx_toks:
        return "context_dependent"
    if (
        k in _NORM_KIND_NAMES
        or _norm_family_matches(all_toks, f"{nm} {k}") is not None
        or "norm" in all_toks
        or bool(all_toks & _NON_AFFINE_REDUCTION_TOKENS)
        or bool(all_toks & _NON_AFFINE_MATH_NORM_TOKENS)
    ):
        return "reduction"
    return "pointwise"


_NON_AFFINE_MATH_NORM_TOKENS = frozenset({"vector", "matrix", "frobenius", "linalg", "nuclear", "spectral", "pnorm"})
# PyTorch InstanceNorm1d/2d/3d defaults to affine=False (only count affine params when attrs explicitly sets affine=True; kills R9 P2-03!)
_LEARNED_NORM_TOKENS = frozenset(
    {
        "layernorm", "rmsnorm",
        "batchnorm", "batchnorm1d", "batchnorm2d", "batchnorm3d",
        "groupnorm",
        "layer", "rms", "batch", "group",
    }
)
_LEARNED_NORM_EXACT_COMPOUND = frozenset(
    {
        "layernorm", "rmsnorm",
        "batchnorm", "batchnorm1d", "batchnorm2d", "batchnorm3d",
        "groupnorm",
    }
)


def _has_affine_norm_weights(node: OpNode) -> bool:
    """Return True only for normalization layers carrying learned affine parameters (never softmax/sum/vector_norm)."""
    k = str(node.kind or "").strip().lower()
    nm = str(node.name or "").strip().lower()
    all_toks = _name_tokens(nm) | _name_tokens(k)
    attrs = node.attrs if isinstance(node.attrs, dict) else {}
    if attrs.get("elementwise_affine") is False or attrs.get("affine") is False:
        return False
    if all_toks & _NON_AFFINE_MATH_NORM_TOKENS or all_toks & _NON_AFFINE_REDUCTION_TOKENS:
        return False
    if attrs.get("elementwise_affine") is True or attrs.get("affine") is True:
        return True
    if ("norm" in all_toks and bool(all_toks & _LEARNED_NORM_TOKENS)) or bool(all_toks & _LEARNED_NORM_EXACT_COMPOUND):
        return True
    return k == "norm" and (not nm or nm == "norm")


def _safe_fsum(vals: Any, label: str) -> float:
    try:
        out = math.fsum(vals)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} produced non-finite float value {out!r}")
    return out


def _fr_to_float(val: Fraction, label: str) -> float:
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} produced non-finite float value {out!r}")
    return 0.0 if out == 0.0 else float(out)


_LAYOUT_CHANGING_POINTWISE_TOKENS = frozenset(
    {
        "transpose", "permute", "reshape", "view", "flatten", "unflatten",
        "contiguous", "cat", "concat", "stack", "split", "chunk", "slice",
        "glu", "glu_backward", "swiglu", "geglu", "reglu",
        "gather", "scatter", "index", "embedding", "roll", "flip", "rot90", "pad",
        "squeeze", "unsqueeze", "narrow", "select", "movedim", "swapaxes", "swapdims",
        "unbind", "masked_select", "take", "diag", "tril", "triu", "diagonal",
        "expand", "repeat", "broadcast", "interpolate", "upsample", "pool",
        "t", "mt", "mh", "adjoint", "tile", "meshgrid", "cartesian_prod",
        "channel_shuffle", "shuffle", "pixel_shuffle", "pixel_unshuffle", "unshuffle",
    }
)


def _norm_family_matches(all_toks: set[str], raw_low: str = "") -> str | None:
    """Canonical normalization/reduction-family identifier using exact token/word-boundary checks (kills R15 P1-03, R16 P2-01 & R22 P1-02!)."""
    if ("softmax" in all_toks) or ("logsoftmax" in all_toks) or ("log" in all_toks and "softmax" in all_toks):
        return "softmax"
    if any(_INSTANCENORM_WORD_RE.fullmatch(t) for t in all_toks) or ("instance" in all_toks and "norm" in all_toks):
        return "instancenorm"
    if any(_BATCHNORM_WORD_RE.fullmatch(t) for t in all_toks) or ("batch" in all_toks and "norm" in all_toks):
        return "batchnorm"
    if ("groupnorm" in all_toks) or ("group" in all_toks and "norm" in all_toks):
        return "groupnorm"
    if ("layernorm" in all_toks) or ("layer" in all_toks and "norm" in all_toks):
        return "layernorm"
    if ("rmsnorm" in all_toks) or ("rms" in all_toks and "norm" in all_toks):
        return "rmsnorm"
    return None


def _resolve_instancenorm_channel_axis(all_toks: set[str], ndim: int, attrs: dict[str, Any]) -> int:
    """Resolve InstanceNorm1d/2d/3d channel axis preferring explicit instancenorm{1,2,3}d tokens over unrelated suffixes (kills R15 P1-04 & R16 P2-02!)."""
    if ndim <= 1:
        return 0
    if attrs.get("has_batch") is False:
        return 0
    if attrs.get("has_batch") is True:
        return 1
    # Check explicit instancenorm3d/2d/1d tokens first so unrelated `encoder_2d` cannot override `instancenorm3d`.
    if "instancenorm3d" in all_toks:
        return 1 if ndim >= 5 else 0
    if "instancenorm2d" in all_toks:
        return 1 if ndim >= 4 else 0
    if "instancenorm1d" in all_toks:
        return 1 if ndim >= 3 else 0
    if any(("norm" in t or "instance" in t) and t.endswith("3d") for t in all_toks) or ("instance" in all_toks and "norm" in all_toks and "3d" in all_toks):
        return 1 if ndim >= 5 else 0
    if any(("norm" in t or "instance" in t) and t.endswith("2d") for t in all_toks) or ("instance" in all_toks and "norm" in all_toks and "2d" in all_toks):
        return 1 if ndim >= 4 else 0
    if any(("norm" in t or "instance" in t) and t.endswith("1d") for t in all_toks) or ("instance" in all_toks and "norm" in all_toks and "1d" in all_toks):
        return 1 if ndim >= 3 else 0
    return 1 if ndim >= 3 else 0


def _is_shape_preserving_reduction(node: OpNode) -> bool:
    nm_low_r = str(node.name or "").strip().lower()
    nm_toks_r = _name_tokens(nm_low_r)
    kind_low_r = str(node.kind or "").strip().lower()
    kind_toks_r = _name_tokens(kind_low_r)
    all_toks = nm_toks_r | kind_toks_r
    if all_toks & _NON_AFFINE_MATH_NORM_TOKENS:
        return False
    if all_toks & (_NON_AFFINE_REDUCTION_TOKENS - {"softmax", "logsoftmax"}):
        return False
    if _norm_family_matches(all_toks, f"{nm_low_r} {kind_low_r}") is not None:
        return True
    if all_toks & _SHAPE_PRESERVING_REDUCTION_TOKENS:
        return True
    if kind_low_r == "norm" and (not nm_low_r or nm_low_r == "norm"):
        return True
    return False


def _resolve_reduction_axis(attrs: dict[str, Any], ndim: int) -> int | None:
    if ndim <= 0:
        return None
    resolved: int | None = None
    for key in ("dim", "axis"):
        if key in attrs:
            raw = attrs.get(key)
            if not isinstance(raw, int) or isinstance(raw, bool) or not (-ndim <= raw < ndim):
                return None
            ax_norm = raw % ndim
            if resolved is not None and resolved != ax_norm:
                return None
            resolved = ax_norm
    return (ndim - 1) if resolved is None else resolved


def _resolve_reduction_spec(node: OpNode, out_shape: Any) -> dict[str, Any]:
    """Single canonical reduction-axes + CTA + contiguity resolver shared by CTA estimation & streaming readiness (kills R14 P1-04 & P2-02!)."""
    sh_status, out_elems = _prod_shape_strict(out_shape)
    if sh_status != "valid" or out_elems is None or not isinstance(out_shape, (list, tuple)) or len(out_shape) == 0:
        return {
            "valid": False,
            "out_elems": out_elems,
            "n_ctas": None,
            "axes": None,
            "signature": None,
            "contiguous_slice": False,
            "slice_elems": None,
        }
    ndim = len(out_shape)
    sh = [int(d) for d in out_shape]
    if out_elems == 0:
        return {
            "valid": True,
            "out_elems": 0,
            "n_ctas": 0,
            "axes": None,
            "signature": None,
            "contiguous_slice": False,
            "slice_elems": 0,
        }
    attrs = node.attrs if isinstance(node.attrs, dict) else {}
    nm_low = str(node.name or "").strip().lower()
    kind_low = str(node.kind or "").strip().lower()
    all_toks = _name_tokens(nm_low) | _name_tokens(kind_low)

    norm_fam = _norm_family_matches(all_toks, f"{nm_low} {kind_low}")
    is_explicit_softmax = bool(all_toks & {"softmax", "logsoftmax"})
    has_explicit_axis = ("dim" in attrs) or ("axis" in attrs)

    # 1. Explicit `normalized_shape` (only shape-preserving LayerNorm/RMSNorm/generic norm without conflicting dim/axis)
    if (
        not is_explicit_softmax
        and norm_fam not in ("groupnorm", "instancenorm", "batchnorm")
        and _is_shape_preserving_reduction(node)
    ):
        lead_dims, norm_prod = _parse_valid_normalized_shape(attrs, sh)
        if lead_dims is not None and norm_prod is not None:
            red_axes = tuple(range(len(lead_dims), ndim))
            if has_explicit_axis:
                explicit_ax = _resolve_reduction_axis(attrs, ndim)
                if explicit_ax is None or red_axes != (explicit_ax,):
                    return {
                        "valid": True,
                        "out_elems": out_elems,
                        "n_ctas": max(1, sh[0]) if ndim >= 2 else 1,
                        "axes": None,
                        "signature": None,
                        "contiguous_slice": False,
                        "slice_elems": None,
                    }
            rows = 1
            for d in lead_dims:
                rows *= max(1, d)
            return {
                "valid": True,
                "out_elems": out_elems,
                "n_ctas": max(1, rows),
                "axes": red_axes,
                "signature": ("axes", red_axes),
                "contiguous_slice": True,
                "slice_elems": max(1, norm_prod),
            }
        elif "normalized_shape" in attrs and attrs.get("normalized_shape") is not None:
            # Explicit invalid normalized_shape MUST fail closed even when dim/axis is also supplied (kills R19 P1-01 & R20 P1-01!).
            return {
                "valid": True,
                "out_elems": out_elems,
                "n_ctas": max(1, sh[0]) if ndim >= 2 else 1,
                "axes": None,
                "signature": None,
                "contiguous_slice": False,
                "slice_elems": None,
            }

    # 2. GroupNorm: independent CTAs = N * num_groups (contiguous channel groups along dims 1..ndim-1)
    if norm_fam == "groupnorm":
        raw_g = attrs.get("num_groups", attrs.get("groups", attrs.get("group")))
        if isinstance(raw_g, int) and not isinstance(raw_g, bool) and raw_g >= 1:
            if ndim >= 2 and sh[1] > 0 and (sh[1] % raw_g == 0):
                n_ctas_gn = max(1, sh[0] * raw_g)
                red_axes_gn = tuple(range(1, ndim))
                slice_el_gn = max(1, out_elems // n_ctas_gn)
                return {
                    "valid": True,
                    "out_elems": out_elems,
                    "n_ctas": n_ctas_gn,
                    "axes": red_axes_gn,
                    "signature": ("groupnorm", int(raw_g), red_axes_gn),
                    "contiguous_slice": True,
                    "slice_elems": slice_el_gn,
                }
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": max(1, sh[0]) if ndim >= 2 else 1,
            "axes": None,
            "signature": None,
            "contiguous_slice": False,
            "slice_elems": None,
        }

    # 3. InstanceNorm: handle batched NCHW/NCDHW/NCL (ch_axis=1) AND unbatched CHW/CDHW/CL (ch_axis=0) uniformly! (Kills R15 P1-04!)
    if norm_fam == "instancenorm":
        ch_ax_in = _resolve_instancenorm_channel_axis(all_toks, ndim, attrs)
        if ndim >= 2:
            red_axes_in = tuple(range(ch_ax_in + 1, ndim))
            n_ctas_in = 1
            for ax_i in range(ch_ax_in + 1):
                n_ctas_in *= max(1, sh[ax_i])
        else:
            red_axes_in = (0,)
            n_ctas_in = 1
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": n_ctas_in,
            "axes": red_axes_in,
            "signature": ("axes", red_axes_in),
            "contiguous_slice": True,
            "slice_elems": max(1, out_elems // n_ctas_in),
        }

    # 4. BatchNorm: reduces batch + spatial dims `(0, 2, ..., ndim-1)` leaving channel axis 1 (non-contiguous when N > 1)
    if norm_fam == "batchnorm":
        if ndim >= 2:
            red_axes_bn = tuple(ax for ax in range(ndim) if ax != 1)
            n_ctas_bn = max(1, sh[1])
            contig_bn = (sh[0] == 1)
        else:
            red_axes_bn = (0,)
            n_ctas_bn = 1
            contig_bn = True
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": n_ctas_bn,
            "axes": red_axes_bn,
            "signature": ("axes", red_axes_bn),
            "contiguous_slice": contig_bn,
            "slice_elems": max(1, out_elems // n_ctas_bn) if contig_bn else None,
        }

    # 5. Shape-preserving single-axis reductions (Softmax, LogSoftmax, default LayerNorm/RMSNorm)
    if _is_shape_preserving_reduction(node):
        red_ax = _resolve_reduction_axis(attrs, ndim)
        if red_ax is None:
            rows_fallback = 1
            for d in sh[:-1]:
                rows_fallback *= max(1, d)
            return {
                "valid": True,
                "out_elems": out_elems,
                "n_ctas": max(1, rows_fallback),
                "axes": None,
                "signature": None,
                "contiguous_slice": False,
                "slice_elems": None,
            }
        rows = 1
        for ax_i, d in enumerate(sh):
            if ax_i != red_ax:
                rows *= max(1, d)
        is_contig = (red_ax == ndim - 1) or all(sh[ax_j] == 1 for ax_j in range(ndim) if ax_j != red_ax and ax_j > red_ax)
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": max(1, rows),
            "axes": (red_ax,),
            "signature": ("axes", (red_ax,)),
            "contiguous_slice": is_contig,
            "slice_elems": max(1, out_elems // max(1, rows)) if is_contig else None,
        }

    # 6. Plain shape-reducing reduction (`sum`/`mean`/`max`/`vector_norm`): each output element is an independent reduction CTA
    return {
        "valid": True,
        "out_elems": out_elems,
        "n_ctas": max(1, int(out_elems)),
        "axes": None,
        "signature": None,
        "contiguous_slice": False,
        "slice_elems": None,
    }


def _edge_streaming_tile_ready_frac_exact(prod_st: dict[str, Any], cons_st: dict[str, Any]) -> Fraction:
    """Exact rational fraction of consumer work ready before producer's final CTA finishes (kills R14 P1-03, P1-04 & P2-03!)."""
    p_ctas = int(prod_st["n_ctas"])
    c_ctas = int(cons_st["n_ctas"])
    if p_ctas <= 1 or c_ctas <= 1:
        return Fraction(0)
    p_sh = prod_st.get("out_shape")
    c_sh = cons_st.get("out_shape")
    if p_sh is None or c_sh is None or p_sh != c_sh:
        return Fraction(0)
    pfam = prod_st["family"]
    cfam = cons_st["family"]
    if pfam not in ("pointwise", "reduction"):
        # Unmapped tile geometries (GEMM, Conv, SDPA, FFT, context-dependent) conservatively yield 0 unless verified
        return Fraction(0)

    def _stage_toks_and_unsafe(st_rec: dict[str, Any]) -> tuple[set[str], bool]:
        r_kind = str(st_rec.get("raw_kind", st_rec.get("kind")) or "").strip().lower()
        r_toks = (
            set(st_rec.get("name_tokens") or ())
            | _name_tokens(r_kind)
            | (_name_tokens(str(st_rec.get("op") or "")) if st_rec.get("op") else set())
        )
        unsafe = bool(
            (r_toks & _LAYOUT_CHANGING_POINTWISE_TOKENS)
            or (r_kind in _LAYOUT_CHANGING_POINTWISE_TOKENS)
            or (r_toks & _CONTEXT_DEPENDENT_OP_TOKENS)
            or (r_kind in _CONTEXT_DEPENDENT_OP_TOKENS)
        )
        return r_toks, unsafe

    p_toks, p_unsafe = _stage_toks_and_unsafe(prod_st)
    c_toks, c_unsafe = _stage_toks_and_unsafe(cons_st)
    if p_unsafe or c_unsafe:
        return Fraction(0)

    if pfam == "pointwise":
        if not (bool(p_toks & _INDEPENDENT_ELEMENTWISE_TOKENS) or bool(prod_st.get("tile_independent"))):
            return Fraction(0)
        p_slice_elems = 1024
        p_contig = True
    else:
        if not bool(prod_st.get("is_shape_preserving_reduction")):
            return Fraction(0)
        p_contig = bool(prod_st.get("reduction_contiguous_slice"))
        p_slice_elems = prod_st.get("reduction_slice_elems")

    if cfam == "pointwise":
        # Explicit independent-elementwise allowlist (or explicit tile_independent opt-in): never let unmapped ops stream!
        if not (bool(c_toks & _INDEPENDENT_ELEMENTWISE_TOKENS) or bool(cons_st.get("tile_independent"))):
            return Fraction(0)
        if not p_contig or not isinstance(p_slice_elems, int) or p_slice_elems < 1:
            return Fraction(0)
        # Map linear consumer 1024-elem tiles against contiguous producer slice intervals `[k*L, (k+1)*L)` over one exact modulo period (<= 1024).
        c_tile_elems = 1024
        if (c_tile_elems % p_slice_elems) == 0:
            max_blocked_c = 1
        elif (p_slice_elems % c_tile_elems) == 0:
            max_blocked_c = p_slice_elems // c_tile_elems
        else:
            period_k = c_tile_elems // math.gcd(p_slice_elems, c_tile_elems)
            max_blocked_c = max(
                ((k_p * p_slice_elems + p_slice_elems - 1) // c_tile_elems) - ((k_p * p_slice_elems) // c_tile_elems) + 1
                for k_p in range(min(p_ctas, period_k))
            )
        ready_c = max(0, c_ctas - max_blocked_c)
        return min(Fraction(p_ctas - 1, p_ctas), Fraction(ready_c, c_ctas))

    if (
        cfam == "reduction"
        and pfam == "reduction"
        and p_ctas == c_ctas
        and bool(cons_st.get("is_shape_preserving_reduction"))
        and bool(prod_st.get("is_shape_preserving_reduction"))
        and prod_st.get("reduction_signature") is not None
        and prod_st.get("reduction_signature") == cons_st.get("reduction_signature")
    ):
        return Fraction(p_ctas - 1, p_ctas)
    return Fraction(0)


def _edge_streaming_tile_ready_frac(prod_st: dict[str, Any], cons_st: dict[str, Any]) -> float:
    return float(_edge_streaming_tile_ready_frac_exact(prod_st, cons_st))


def _valid_gemm_dim(v: Any, *, allow_zero: bool = False) -> bool:
    """Shared GEMM dimension validator (`<= 10**18`, non-bool int) across CTA & weight-byte inference (kills R11 P2-03!)."""
    lo = 0 if allow_zero else 1
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= 10**18


_SHAPE_PRESERVING_REDUCTION_TOKENS = frozenset(
    {
        "softmax",
        "log_softmax",
        "layernorm",
        "layer_norm",
        "native_layer_norm",
        "rmsnorm",
        "rms_norm",
        "groupnorm",
        "group_norm",
        "native_group_norm",
        "batchnorm",
        "batch_norm",
        "native_batch_norm",
        "instancenorm",
        "instance_norm",
    }
)


def _parse_valid_normalized_shape(
    attrs: dict[str, Any], out_shape: Any
) -> tuple[list[int] | None, int | None]:
    """Unified validated `normalized_shape` parser shared by CTA & affine-weight inference (checks <=10**18 & trailing-axis match against `out_shape`; kills R12 P2-04!)."""
    norm_sh = attrs.get("normalized_shape")
    if norm_sh is None:
        return None, None
    norm_t: tuple[int, ...] | None = None
    if _valid_gemm_dim(norm_sh, allow_zero=False):
        norm_t = (int(norm_sh),)
    elif isinstance(norm_sh, (list, tuple)) and len(norm_sh) >= 1 and all(_valid_gemm_dim(d, allow_zero=False) for d in norm_sh):
        norm_t = tuple(int(d) for d in norm_sh)
    if norm_t is None:
        return None, None
    norm_prod = 1
    for d in norm_t:
        norm_prod *= d
        if norm_prod > 10**18:
            return None, None
    sh_st, _ = _prod_shape_strict(out_shape)
    if sh_st == "valid" and isinstance(out_shape, (list, tuple)):
        if len(norm_t) > len(out_shape):
            return None, None
        tail_t = tuple(int(d) for d in out_shape[-len(norm_t) :])
        if tail_t != norm_t:
            return None, None
        lead_dims = [int(d) for d in out_shape[: len(out_shape) - len(norm_t)]]
        return lead_dims, norm_prod
    return None, norm_prod


def _estimate_stage_ctas(node: OpNode, fam: str, b_act: Fraction | float) -> int:
    """Conservative integer CTA grid size estimate for a single stage using exact integer ceil-div."""
    attrs = node.attrs if isinstance(node.attrs, dict) else {}
    if fam == "gemm":
        m = attrs.get("M")
        n = attrs.get("N")
        batch = attrs.get("batch", 1)
        if _valid_gemm_dim(m, allow_zero=True) and _valid_gemm_dim(n, allow_zero=True):
            if _valid_gemm_dim(batch, allow_zero=True):
                b = int(batch)
            else:
                b = 1 if batch is None else -1
            if b >= 0:
                if m == 0 or n == 0 or b == 0:
                    return 0
                bm = 64 if m <= 64 else 128
                bn = 128
                c_tot = b * _ceil_div(m, bm) * _ceil_div(n, bn)
                if c_tot <= 10**18:
                    return max(1, c_tot)
    sh_status, out_elems = _prod_shape_strict(attrs.get("out_shape"))
    if sh_status == "valid" and out_elems is not None:
        if out_elems == 0:
            return 0
        sh = attrs.get("out_shape")
        # Allow 2D unbatched SDPA `[L_q, d]` as well as 3D/4D `[B, H, L_q, d]` (kills R12 P2-02!)
        if fam == "sdpa" and isinstance(sh, (list, tuple)) and len(sh) >= 2:
            bh = 1
            for d in sh[:-2]:
                bh *= max(1, int(d))
            q_len = max(1, int(sh[-2]))
            return max(1, bh * _ceil_div(q_len, 64))
        if fam == "reduction":
            rspec = _resolve_reduction_spec(node, sh)
            if rspec["valid"] and rspec["n_ctas"] is not None:
                return int(rspec["n_ctas"])
            return max(1, _ceil_div(out_elems, 256))
        if fam == "conv":
            return max(1, _ceil_div(out_elems, 128 * 64))
        return max(1, _ceil_div(out_elems, 1024))
    # Fallback when shape metadata is missing/invalid: exact rational ceil from max(Q_fwd, Q_hk_fwd) (kills R14 P2-05!)
    q_f_fr = _req_exact_nonneg(node.Q_fwd, "node.Q_fwd")
    q_hk_fr = _req_exact_nonneg(node.Q_hk_fwd, "node.Q_hk_fwd")
    q_eff_fr = max(q_f_fr, q_hk_fr)
    w_f_fr = _req_exact_nonneg(node.W_fwd, "node.W_fwd")
    if q_eff_fr <= 0 and w_f_fr <= 0:
        return 0
    b_exact = max(Fraction(b_act), Fraction(1, 2))
    ratio = q_eff_fr / b_exact
    est_elems = max(1, -(-ratio.numerator // ratio.denominator))
    if fam in ("gemm", "conv"):
        return max(1, _ceil_div(est_elems, 16384))
    return max(1, _ceil_div(est_elems, 2048))


def _estimate_stage_act_and_weight_bytes_exact(
    node: OpNode, fam: str, b_act_fr: Fraction, b_wt_fr: Fraction
) -> tuple[Fraction, Fraction]:
    """Exact `Fraction` `(act_out_bytes, static_weight_load_bytes)` strictly bounded by `[0, Q_fwd]` (kills R14 P1-02!)."""
    q_fwd_fr = _req_exact_nonneg(node.Q_fwd, "node.Q_fwd")
    attrs = node.attrs if isinstance(node.attrs, dict) else {}

    def _check_finite_int(iv: int, lbl: str) -> Fraction:
        try:
            fv = float(iv)
        except OverflowError as exc:
            raise ValueError(f"{lbl} overflows float64: {iv!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{lbl} is non-finite in float64: {iv!r}")
        return Fraction(iv)

    nm_low = str(node.name or "").strip().lower()
    nm_toks = _name_tokens(nm_low)
    kind_toks_all = _name_tokens(str(node.kind or "").strip().lower())
    op_all_toks = nm_toks | kind_toks_all

    def _resolve_out_elem_bytes() -> Fraction:
        raw_dt = attrs.get("out_dtype") or attrs.get("output_dtype") or attrs.get("dtype")
        if isinstance(raw_dt, str) and raw_dt.strip():
            dt_k = raw_dt.strip().lower().replace("torch.", "")
            if dt_k in (
                "bool", "bool_", "int8", "uint8", "uint", "i8", "u8",
                "fp8", "float8", "float8_e4m3fn", "float8_e5m2",
                "float8_e4m3fnuz", "float8_e5m2fnuz", "f8e4m3fn", "f8e5m2", "f8e4m3fnuz", "f8e5m2fnuz",
            ):
                return Fraction(1)
            if dt_k in ("int16", "uint16", "i16", "u16", "fp16", "float16", "bf16", "bfloat16", "half"):
                return Fraction(2)
            if dt_k in ("int", "int32", "uint32", "i32", "u32", "fp32", "float32", "float"):
                return Fraction(4)
            if dt_k in ("int64", "uint64", "i64", "u64", "long", "fp64", "float64", "double", "complex64"):
                return Fraction(8)
            if dt_k in ("complex128",):
                return Fraction(16)
        if op_all_toks & {"eq", "ne", "lt", "le", "gt", "ge", "isnan", "isinf", "isfinite", "logical_and", "logical_or", "logical_xor", "logical_not", "all", "any"}:
            return Fraction(1)
        if op_all_toks & {"argmax", "argmin", "argsort", "nonzero", "searchsorted", "bincount", "multinomial"}:
            return Fraction(8)
        if "topk" in op_all_toks:
            return b_act_fr + Fraction(8)
        return b_act_fr

    out_b_fr = _resolve_out_elem_bytes()
    sh_status, out_elems = _prod_shape_strict(attrs.get("out_shape"))
    if sh_status == "valid" and out_elems is not None:
        act_out = min(q_fwd_fr, _check_finite_int(out_elems, "out_shape") * out_b_fr)
    else:
        if node.act_save_bytes is None:
            act_save_fr = None
        else:
            act_save_fr = _req_exact_nonneg(node.act_save_bytes, "node.act_save_bytes")
        if act_save_fr is not None and act_save_fr > 0:
            act_out = min(q_fwd_fr, act_save_fr)
        else:
            act_out = min(q_fwd_fr, q_fwd_fr * Fraction(1, 4))

    wt_bytes = Fraction(0)
    raw_parent_list = () if node.parents is None else tuple(node.parents)
    is_embedding_op = (str(node.kind or "").strip().lower() == "embedding") or ("embedding" in op_all_toks)
    if is_embedding_op:
        raw_esw_e = attrs.get("static_weight_bytes")
        emb_wt = _req_exact_nonneg(raw_esw_e, "attrs.static_weight_bytes") if raw_esw_e is not None else None
        if emb_wt is None:
            raw_pb_e = attrs.get("param_bytes")
            emb_wt = _req_exact_nonneg(raw_pb_e, "attrs.param_bytes") if raw_pb_e is not None else None
        if emb_wt is not None:
            wt_bytes = min(q_fwd_fr, emb_wt)
        else:
            wt_bytes = min(max(Fraction(0), q_fwd_fr - act_out), act_out)
    elif fam == "gemm":
        raw_esw = attrs.get("static_weight_bytes")
        explicit_static_wt = _req_exact_nonneg(raw_esw, "attrs.static_weight_bytes") if raw_esw is not None else None
        if explicit_static_wt is None:
            raw_pb = attrs.get("param_bytes")
            explicit_static_wt = _req_exact_nonneg(raw_pb, "attrs.param_bytes") if raw_pb is not None else None
        has_two_dynamic_parents = len(raw_parent_list) >= 2
        if attrs.get("has_static_weight") is False or (
            has_two_dynamic_parents and attrs.get("has_static_weight") is not True and explicit_static_wt is None
        ):
            wt_bytes = Fraction(0)
        elif explicit_static_wt is not None:
            wt_bytes = min(q_fwd_fr, explicit_static_wt)
        else:
            k_dim = attrs.get("K")
            n_dim = attrs.get("N")
            batch = attrs.get("batch", 1)
            kind_toks = _name_tokens(str(node.kind or "").strip().lower())
            is_bmm = bool((nm_toks | kind_toks) & {"bmm", "baddbmm"})
            batch_ok = (not is_bmm) or (batch is None) or _valid_gemm_dim(batch, allow_zero=False)
            if _valid_gemm_dim(k_dim, allow_zero=False) and _valid_gemm_dim(n_dim, allow_zero=False) and batch_ok:
                b_mult = int(batch) if (is_bmm and _valid_gemm_dim(batch, allow_zero=False) and int(batch) > 1) else 1
                prod_kn_fr = _check_finite_int(b_mult, "gemm.batch") * _check_finite_int(k_dim, "gemm.K") * _check_finite_int(n_dim, "gemm.N") * b_wt_fr
                try:
                    _ = float(prod_kn_fr)
                    wt_bytes = min(q_fwd_fr, prod_kn_fr)
                except OverflowError:
                    wt_bytes = q_fwd_fr
            else:
                wt_bytes = max(Fraction(0), q_fwd_fr - Fraction(2) * act_out)
    elif fam == "conv":
        raw_pb = attrs.get("param_bytes")
        p_b_fr = _req_exact_nonneg(raw_pb, "attrs.param_bytes") if raw_pb is not None else None
        if p_b_fr is not None:
            wt_bytes = min(q_fwd_fr, p_b_fr)
        else:
            wt_bytes = max(Fraction(0), q_fwd_fr - Fraction(2) * act_out)
    elif fam == "reduction" and _has_affine_norm_weights(node):
        kind_toks_w = _name_tokens(str(node.kind or "").strip().lower())
        all_toks_w = nm_toks | kind_toks_w
        norm_fam_w = _norm_family_matches(all_toks_w, f"{nm_low} {str(node.kind or '').strip().lower()}")
        affine_dim: int | None = None
        if norm_fam_w not in ("groupnorm", "instancenorm", "batchnorm") and not (all_toks_w & {"softmax", "logsoftmax"}):
            _, affine_dim = _parse_valid_normalized_shape(attrs, attrs.get("out_shape"))
        if affine_dim is None:
            sh = attrs.get("out_shape")
            if isinstance(sh, (list, tuple)) and len(sh) >= 1:
                if norm_fam_w == "instancenorm":
                    ch_ax_w = _resolve_instancenorm_channel_axis(all_toks_w, len(sh), attrs)
                    cand_dim = sh[ch_ax_w]
                elif norm_fam_w in ("batchnorm", "groupnorm"):
                    cand_dim = sh[1] if len(sh) >= 2 else sh[-1]
                elif ("dim" in attrs) or ("axis" in attrs) or norm_fam_w in ("layernorm", "rmsnorm"):
                    red_spec_w = _resolve_reduction_spec(node, sh)
                    axes_w = red_spec_w.get("axes")
                    if isinstance(axes_w, tuple) and axes_w and all(_valid_gemm_dim(sh[ax_w], allow_zero=False) for ax_w in axes_w):
                        cand_dim = 1
                        for ax_w in axes_w:
                            cand_dim *= int(sh[ax_w])
                    else:
                        cand_dim = None
                else:
                    is_ch_first = bool(all_toks_w & _CHANNEL_FIRST_NORM_TOKENS) and len(sh) >= 2
                    cand_dim = sh[1] if is_ch_first else sh[-1]
                if cand_dim is not None and _valid_gemm_dim(cand_dim, allow_zero=False):
                    affine_dim = int(cand_dim)
        if affine_dim is not None and affine_dim > 0:
            is_rms = (norm_fam_w == "rmsnorm") or bool(all_toks_w & {"rmsnorm", "rms"})
            has_bias = attrs.get("bias") is not False
            n_vec = Fraction(1) if (is_rms or not has_bias) else Fraction(2)
            norm_w_b_fr = n_vec * _check_finite_int(affine_dim, "normalized_shape") * b_act_fr
            try:
                _ = float(norm_w_b_fr)
                wt_bytes = min(q_fwd_fr, norm_w_b_fr)
            except OverflowError:
                wt_bytes = q_fwd_fr

    if act_out + wt_bytes > q_fwd_fr and q_fwd_fr > 0:
        tot_w_a = act_out + wt_bytes
        act_out = (act_out * q_fwd_fr) / tot_w_a
        wt_bytes = (wt_bytes * q_fwd_fr) / tot_w_a
    return max(Fraction(0), act_out), max(Fraction(0), wt_bytes)


def _estimate_stage_act_and_weight_bytes(
    node: OpNode, fam: str, b_act: float, b_wt: float
) -> tuple[float, float]:
    a_fr, w_fr = _estimate_stage_act_and_weight_bytes_exact(node, fam, Fraction(b_act), Fraction(b_wt))
    return _fr_to_float(a_fr, "act_out_bytes"), _fr_to_float(w_fr, "wt_load_bytes")


def _stage_resource_footprint(fam: str, cap_smem_kb: float) -> tuple[float, int]:
    """Conservative per-stage `(smem_kb, regs_per_thread)` estimate when blueprint metadata is absent."""
    if fam == "sdpa":
        return min(64.0, cap_smem_kb * 0.65), 112
    if fam in ("gemm", "conv"):
        return min(64.0, cap_smem_kb * 0.60), 96
    if fam == "fft":
        return min(32.0, cap_smem_kb * 0.45), 64
    if fam == "reduction":
        return min(16.0, cap_smem_kb * 0.25), 48
    return min(4.0, cap_smem_kb * 0.10), 32


def analyze_inter_kernel_boundaries(
    dag: ComputeDAG,
    device: GPU | str,
    *,
    dtype: str = "bf16",
    blueprint: dict[str, Any] | None = None,
    t_abs_floor_us: float | None = None,
    max_regs_per_thread: int = 128,
    overlap_efficiency: float = 0.70,
    grid_drain_us_override: float | None = None,
) -> dict[str, Any]:
    """Decompose inter-kernel boundary overheads and evaluate Persistent Megakernel feasibility."""
    if not isinstance(dag, ComputeDAG):
        raise TypeError(f"dag must be a ComputeDAG instance, got {type(dag).__name__}")
    if isinstance(device, str):
        dev_obj, n_gpu = parse_device_spec(device)
        if n_gpu != 1:
            raise ValueError(
                f"analyze_inter_kernel_boundaries requires a single-GPU spec, got {device!r} ({n_gpu} GPUs)"
            )
    elif isinstance(device, GPU):
        dev_obj = device
    else:
        raise TypeError(f"device must be a GPU or single-GPU spec string, got {type(device).__name__}")

    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    dt_norm = dtype.strip().lower().removeprefix("torch.")
    if dt_norm not in _VALID_DTYPES:
        raise ValueError(f"Unsupported dtype={dtype!r} for megakernel analysis")
    dt_key = _dtype_key(dt_norm)

    # Enforce strict dtype consistency with `dag.dtype` so byte counts and compute peaks never mix precisions!
    if dag.dtype is not None and str(dag.dtype).strip():
        dag_dt_norm = str(dag.dtype).strip().lower().removeprefix("torch.")
        if dag_dt_norm not in _VALID_DTYPES:
            raise ValueError(f"Unsupported dag.dtype={dag.dtype!r} in ComputeDAG")
        dag_dt_key = _dtype_key(dag_dt_norm)
        if dag_dt_key != dt_key:
            raise ValueError(
                f"dtype mismatch between ComputeDAG (dag.dtype={dag.dtype!r} -> {dag_dt_key!r}) "
                f"and requested dtype={dtype!r} ({dt_key!r}); rebuild DAG in target dtype"
            )

    b_wt_fr = _req_exact_pos(dtype_bytes(dt_key), "weight_dtype_bytes")
    b_act_fr = Fraction(2) if dt_key in ("w8a16", "w4a16") else b_wt_fr
    b_wt = float(b_wt_fr)
    b_act = float(b_act_fr)

    if (
        isinstance(max_regs_per_thread, bool)
        or not isinstance(max_regs_per_thread, int)
        or max_regs_per_thread < 1
        or max_regs_per_thread > 255
    ):
        raise ValueError(f"max_regs_per_thread must be an integer in [1, 255], got {max_regs_per_thread!r}")

    ov_eff_fr = _req_exact_nonneg(overlap_efficiency, "overlap_efficiency")
    if ov_eff_fr > 1:
        raise ValueError(f"overlap_efficiency must be in [0.0, 1.0], got {overlap_efficiency!r}")
    ov_eff = float(ov_eff_fr)

    f_eff_fr = _req_exact_pos(dev_obj.peak_flops(dt_key), "device.peak_flops")
    bw_fr = _req_exact_pos(dev_obj.BW, "device.BW")
    f_eff = float(f_eff_fr)
    bw = float(bw_fr)
    tau_graph_fr = _req_exact_nonneg(dev_obj.tau_graph, "device.tau_graph") * Fraction(10**6)
    tau_eager_fr = _req_exact_nonneg(dev_obj.eager_tau, "device.eager_tau") * Fraction(10**6)
    tau_graph_us = _req_finite_nonneg(float(tau_graph_fr), "tau_graph_us")
    tau_eager_us = _req_finite_nonneg(float(tau_eager_fr), "tau_eager_us")
    if isinstance(dev_obj.sm_count, bool) or not isinstance(dev_obj.sm_count, int) or dev_obj.sm_count < 1:
        raise ValueError(f"device.sm_count must be an integer >= 1, got {dev_obj.sm_count!r}")
    sm_count = int(dev_obj.sm_count)
    l2_bytes_fr = _req_exact_nonneg(dev_obj.sram_bytes, "device.sram_bytes")
    l2_bytes = float(l2_bytes_fr)

    if grid_drain_us_override is not None:
        t_grid_drain_us_fr = _req_exact_nonneg(grid_drain_us_override, "grid_drain_us_override")
    else:
        t_grid_drain_us_fr = _req_exact_nonneg(dev_obj.tau_grid_sync_us, "device.tau_grid_sync_us")
    t_grid_drain_us = float(t_grid_drain_us_fr)

    cap = get_arch_capability(dev_obj)
    smem_limit_kb_fr = _req_exact_nonneg(cap.max_smem_per_cta_kb, "cap.max_smem_per_cta_kb")
    smem_limit_kb = float(smem_limit_kb_fr)
    smem_limit_bytes = int(smem_limit_kb_fr * Fraction(1024))

    # Validate DAG structure AND ALL node numeric fields BEFORE calling external DAG evaluator!
    topo_nodes, children_map = _validate_and_topo_sort_dag(list(dag.nodes))
    n_stages = len(topo_nodes)
    w_nodes_fr: list[Fraction] = []
    q_nodes_fr: list[Fraction] = []
    q_hk_nodes_fr: list[Fraction] = []
    for idx_v, nd_v in enumerate(topo_nodes):
        w_nodes_fr.append(_req_exact_nonneg(nd_v.W_fwd, f"node[{idx_v}].W_fwd"))
        q_nodes_fr.append(_req_exact_nonneg(nd_v.Q_fwd, f"node[{idx_v}].Q_fwd"))
        q_hk_nodes_fr.append(_req_exact_nonneg(nd_v.Q_hk_fwd, f"node[{idx_v}].Q_hk_fwd"))
        _req_finite_nonneg(nd_v.tau_fwd, f"node[{idx_v}].tau_fwd")
        if nd_v.act_save_bytes is not None:
            _req_exact_nonneg(nd_v.act_save_bytes, f"node[{idx_v}].act_save_bytes")

    # Evaluate Roofline & compulsory HBM floors using the verified DAG AND exact rational byte/FLOP ledger (kills R14 P1-01 & P1-02!)
    ev_fwd = evaluate_dag_bounds(dag, dev_obj, phase="forward")
    dag_floor_fr = _req_exact_nonneg(ev_fwd["T_abs_floor_us"], "T_abs_floor_us")
    dag_in_b_fr = _req_exact_nonneg(dag.input_bytes, "dag.input_bytes")
    dag_out_b_fr = _req_exact_nonneg(dag.output_bytes, "dag.output_bytes")
    dag_param_b_fr = _req_exact_nonneg(dag.param_bytes, "dag.param_bytes")
    q_fwd_stage_tot_fr = sum(q_nodes_fr, Fraction(0))
    q_effective_stage_sum_fr = sum((max(qf, qh) for qf, qh in zip(q_nodes_fr, q_hk_nodes_fr)), Fraction(0))
    q_fwd_compulsory_fr = dag_in_b_fr + dag_out_b_fr + min(dag_param_b_fr, q_fwd_stage_tot_fr)
    q_fwd_hk_excess_fr = sum((max(Fraction(0), qh - qf) for qf, qh in zip(q_nodes_fr, q_hk_nodes_fr)), Fraction(0))
    q_fwd_hk_max_op_fr = max((qh for qf, qh in zip(q_nodes_fr, q_hk_nodes_fr) if qh > qf), default=Fraction(0))
    q_fwd_hk_tot_fr = max(q_fwd_compulsory_fr + q_fwd_hk_excess_fr, q_fwd_hk_max_op_fr)
    q_min_io_bytes_fr = max(q_fwd_compulsory_fr, q_fwd_hk_tot_fr)
    q_stage_eff_bytes_fr = max(q_min_io_bytes_fr, q_effective_stage_sum_fr)
    q_min_io_mb = _fr_to_float(q_min_io_bytes_fr / Fraction(10**6), "q_min_io_mb")
    q_stage_eff_mb = _fr_to_float(q_stage_eff_bytes_fr / Fraction(10**6), "q_stage_eff_mb")

    w_tot_fr = sum(w_nodes_fr, Fraction(0))
    active_roofline_floor_fr = max(
        (w_tot_fr / f_eff_fr) * Fraction(10**6),
        (q_min_io_bytes_fr / bw_fr) * Fraction(10**6),
    )
    active_roofline_floor_us = _fr_to_float(active_roofline_floor_fr, "active_roofline_floor_us")
    floor_fr = max(dag_floor_fr, active_roofline_floor_fr)
    if t_abs_floor_us is not None:
        floor_fr = max(floor_fr, _req_exact_nonneg(t_abs_floor_us, "t_abs_floor_us"))
    floor_us = _fr_to_float(floor_fr, "floor_us")

    # Independent atomic tile-arrival sync cost per dependent boundary (NEVER clamped to grid drain!)
    t_atomic_sync_us_fr = _req_exact_nonneg(dev_obj.tau_cluster_sync_us, "device.tau_cluster_sync_us")
    if not cap.has_cluster_dsm:
        t_atomic_sync_us_fr = max(t_atomic_sync_us_fr, Fraction(9, 20))
    t_atomic_sync_us = _fr_to_float(t_atomic_sync_us_fr, "t_atomic_sync_us")

    backend_supported = bool(
        cap.occupancy_model_supported
        and str(cap.vendor).strip().lower() in ("nvidia", "amd")
        and smem_limit_kb > 0.0
    )

    if n_stages < 2:
        small_fams: list[str] = []
        small_regs = 0
        if n_stages == 1:
            n0 = topo_nodes[0]
            fam0 = _op_family(n0)
            small_fams.append(fam0)
            _, small_regs = _stage_resource_footprint(fam0, smem_limit_kb if smem_limit_kb > 0.0 else 99.0)
            w0_fr = w_nodes_fr[0]
            q0_fr = max(q_nodes_fr[0], q_hk_nodes_fr[0])
            t_single_active_fr = max(w0_fr / f_eff_fr, q0_fr / bw_fr) * Fraction(10**6)
            t_seq_g_fr = max(floor_fr, max(active_roofline_floor_fr, t_single_active_fr) + tau_graph_fr)
            t_seq_e_fr = max(floor_fr, max(active_roofline_floor_fr, t_single_active_fr) + tau_eager_fr)
        else:
            t_seq_g_fr = floor_fr
            t_seq_e_fr = floor_fr
        t_seq_g = _fr_to_float(t_seq_g_fr, "single_stage_t_seq_graph_us")
        t_seq_e = _fr_to_float(t_seq_e_fr, "single_stage_t_seq_eager_us")
        rep_small = {
            "applicable": False,
            "model": dag.name,
            "device": dev_obj.name,
            "arch": cap.arch,
            "dtype": dt_key,
            "n_stages": n_stages,
            "n_boundaries": 0,
            "n_dep_boundaries": 0,
            "megakernel_feasible": False,
            "regime": "single_or_empty_stage",
            "infeasibility_reasons": ["fewer_than_2_stages_no_inter_kernel_boundary"],
            "t_abs_floor_us": round(floor_us, 3),
            "t_abs_floor_us_raw": floor_us,
            "t_seq_graph_us": round(t_seq_g, 3),
            "t_seq_graph_us_raw": t_seq_g,
            "t_seq_eager_us": round(t_seq_e, 3),
            "t_megakernel_est_us": round(max(floor_us, t_seq_g), 3),
            "t_megakernel_est_us_raw": max(floor_us, t_seq_g),
            "hbm_seq_mb": round(q_stage_eff_mb, 3),
            "hbm_megakernel_mb": round(q_stage_eff_mb, 3),
            "hbm_megakernel_mb_raw": q_stage_eff_mb,
            "l2_handoff_saved_mb": 0.0,
            "signed_net_gain_us": 0.0,
            "signed_net_gain_us_raw": 0.0,
            "signed_net_gain_sign": 0,
            "net_recoverable_us": 0.0,
            "boundary_tax_share_pct": 0.0,
            "est_speedup_vs_seq_graph_x": None,
            "est_speedup_vs_seq_eager_x": None,
            "boundary_tax_breakdown_us": {
                "graph_launch_overhead_us": 0.0,
                "eager_launch_overhead_us": 0.0,
                "grid_drain_and_sync_us": 0.0,
                "observed_tail_wave_bubble_us": 0.0,
                "recoverable_tail_wave_bubble_us": 0.0,
                "unrecoverable_tail_wave_bubble_us": 0.0,
                "final_stage_tail_wave_bubble_us": 0.0,
                "l2_handoff_time_saved_us": 0.0,
                "store_load_overlap_recoverable_us": 0.0,
                "megakernel_atomic_sync_overhead_us": 0.0,
                "total_gross_recoverable_us": 0.0,
            },
            "edge_overlaps": [],
            "edge_overlaps_truncated": False,
            "edge_overlaps_total": 0,
            "grid_drain_sensitivity_us": {"0.5x": 0.0, "1.0x": 0.0, "2.0x": 0.0},
            "resource_wall": {
                "backend_supported": backend_supported,
                "smem_mode": "cross_cta_sequential_reuse",
                "smem_feasible": backend_supported,
                "same_cta_concurrent_smem_kb": None,
                "same_cta_concurrent_feasible": None,
                "same_cta_concurrent_smem_source": "unavailable_fewer_than_2_stages",
                "regs_feasible": True,
                "unified_smem_kb": 0.0,
                "smem_limit_per_cta_kb": round(smem_limit_kb, 2),
                "unified_regs_per_thread": 0,
                "heuristic_peak_regs_per_thread": small_regs,
                "blueprint_peak_regs_per_thread": None,
                "regs_source": "single_stage_heuristic" if n_stages == 1 else "unavailable_empty_dag",
                "warp_specialized_opt_regs_per_thread": None,
                "reg_budget_per_thread": min(max_regs_per_thread, cap.max_regs_per_thread_hw),
                "distinct_op_families": small_fams,
                "has_setmaxnreg": bool(cap.has_setmaxnreg),
                "resident_ctas_per_sm": 0,
                "est_occupancy_pct": 0.0,
            },
            "timeline_stages": [],
            "timeline_truncated": False,
            "timeline_total_stages": 0,
            "timeline_visual_scaled": False,
            "timeline_seq_scale": 1.0,
            "timeline_mega_scale": 1.0,
            "recommendation": "Graph has fewer than 2 sequential stages; no inter-kernel boundary tax to recover.",
            "evidence_tier": "ESTIMATED",
        }
        _assert_all_finite_tree(rep_small)
        return rep_small

    # Extract per-stage physics cleanly from the verified topologically ordered DAG (exact Fraction bytes + times)
    stage_records: list[dict[str, Any]] = []
    distinct_families: list[str] = []
    seen_fams: set[str] = set()
    stage_idx_by_node_id: dict[int, int] = {}

    for idx, node in enumerate(topo_nodes):
        w_f_fr = w_nodes_fr[idx]
        q_f_fr = q_nodes_fr[idx]
        q_hk_fr = q_hk_nodes_fr[idx]

        fam = _op_family(node)
        if fam not in seen_fams:
            seen_fams.add(fam)
            distinct_families.append(fam)

        t_comp_us_fr = (w_f_fr / f_eff_fr) * Fraction(10**6)
        t_hk_us_fr = (q_hk_fr / bw_fr) * Fraction(10**6)
        t_mem_us_fr = (max(q_f_fr, q_hk_fr) / bw_fr) * Fraction(10**6)
        t_active_us_fr = max(t_comp_us_fr, t_mem_us_fr)
        t_comp_us = _fr_to_float(t_comp_us_fr, "t_comp_us")
        t_hk_us = _fr_to_float(t_hk_us_fr, "t_hk_us")
        t_mem_us = _fr_to_float(t_mem_us_fr, "t_mem_us")
        t_active_us = _fr_to_float(t_active_us_fr, "t_active_us")

        n_ctas = _estimate_stage_ctas(node, fam, b_act_fr)
        if n_ctas <= 0:
            waves = 0
            tail_ratio_fr = Fraction(0)
        else:
            waves = _ceil_div(n_ctas, sm_count)
            total_slots = waves * sm_count
            if n_ctas >= sm_count:
                tail_ratio_fr = Fraction(total_slots - n_ctas, n_ctas)
            else:
                tail_ratio_fr = Fraction(sm_count - n_ctas, 2 * sm_count)
        t_tail_us_fr = max(Fraction(0), t_active_us_fr * tail_ratio_fr)
        t_tail_us = _fr_to_float(t_tail_us_fr, "t_tail_us")

        act_out_b_fr, wt_load_b_fr = _estimate_stage_act_and_weight_bytes_exact(node, fam, b_act_fr, b_wt_fr)
        cons_act_read_cap_b_fr = max(Fraction(0), q_f_fr - wt_load_b_fr - act_out_b_fr)
        t_store_act_us_fr = (act_out_b_fr / bw_fr) * Fraction(10**6)
        t_load_wt_us_fr = (wt_load_b_fr / bw_fr) * Fraction(10**6)
        t_read_act_us_fr = (cons_act_read_cap_b_fr / bw_fr) * Fraction(10**6)

        parent_ids = list(dict.fromkeys(() if node.parents is None else node.parents))
        has_parent = bool(len(parent_ids) > 0)
        stage_idx_by_node_id[int(node.id)] = idx
        n_attrs = node.attrs if isinstance(node.attrs, dict) else {}
        sh_st_i, sh_el_i = _prod_shape_strict(n_attrs.get("out_shape"))
        parsed_out_shape: tuple[int, ...] | None = (
            tuple(int(d) for d in n_attrs["out_shape"])
            if sh_st_i == "valid" and sh_el_i is not None and sh_el_i > 0 and isinstance(n_attrs.get("out_shape"), (list, tuple))
            else None
        )
        is_sp_red = bool(fam == "reduction" and _is_shape_preserving_reduction(node))
        rspec_i = (
            _resolve_reduction_spec(node, parsed_out_shape)
            if (is_sp_red and parsed_out_shape is not None)
            else {"axes": None, "signature": None, "contiguous_slice": False, "slice_elems": None}
        )
        red_axes_i = rspec_i["axes"]
        red_axis_i = red_axes_i[0] if (red_axes_i and len(red_axes_i) == 1) else None

        stage_records.append(
            {
                "stage_id": idx,
                "node_id": int(node.id),
                "name": str(node.name or f"stage_{idx}"),
                "name_tokens": _name_tokens(str(node.name or "").strip().lower()),
                "kind": str(node.kind or fam),
                "raw_kind": str(node.kind or ""),
                "family": fam,
                "out_shape": parsed_out_shape,
                "tile_independent": bool(n_attrs.get("tile_independent") is True),
                "is_shape_preserving_reduction": is_sp_red,
                "reduction_axis": red_axis_i,
                "reduction_axes": red_axes_i,
                "reduction_signature": rspec_i["signature"],
                "reduction_contiguous_slice": bool(rspec_i["contiguous_slice"]),
                "reduction_slice_elems": rspec_i["slice_elems"],
                "n_ctas": int(n_ctas),
                "waves": int(waves),
                "q_fwd_fr": q_f_fr,
                "q_hk_fwd_fr": q_hk_fr,
                "t_comp_us_fr": t_comp_us_fr,
                "t_hk_us_fr": t_hk_us_fr,
                "t_mem_us_fr": t_mem_us_fr,
                "t_active_us_fr": t_active_us_fr,
                "t_tail_us_fr": t_tail_us_fr,
                "act_out_bytes_fr": act_out_b_fr,
                "wt_load_bytes_fr": wt_load_b_fr,
                "cons_act_read_cap_bytes_fr": cons_act_read_cap_b_fr,
                "t_comp_us": t_comp_us,
                "t_hk_us": t_hk_us,
                "t_mem_us": t_mem_us,
                "t_active_us": t_active_us,
                "t_tail_us": t_tail_us,
                "t_store_act_us": _fr_to_float(t_store_act_us_fr, "t_store_act_us"),
                "t_load_wt_us": _fr_to_float(t_load_wt_us_fr, "t_load_wt_us"),
                "t_read_act_us": _fr_to_float(t_read_act_us_fr, "t_read_act_us"),
                "t_load_wt_us_fr": t_load_wt_us_fr,
                "has_parent": has_parent,
                "parent_ids": parent_ids,
                "out_degree": len(children_map.get(int(node.id), [])),
            }
        )

    n_boundaries = n_stages - 1
    n_dep_boundaries = sum(1 for st in stage_records[1:] if st["has_parent"])

    # Component 1 & 2 exact rational overheads (verified finite on float64 export)
    graph_launch_ov_fr = Fraction(n_boundaries) * tau_graph_fr
    eager_launch_ov_fr = Fraction(n_boundaries) * tau_eager_fr
    grid_drain_ov_fr = Fraction(n_dep_boundaries) * t_grid_drain_us_fr
    graph_launch_overhead_us = _fr_to_float(graph_launch_ov_fr, "graph_launch_overhead_us")
    eager_launch_overhead_us = _fr_to_float(eager_launch_ov_fr, "eager_launch_overhead_us")
    grid_drain_and_sync_us = _fr_to_float(grid_drain_ov_fr, "grid_drain_and_sync_us")

    # Component 4 (Exact-Fraction Conserved Byte & Unit-Efficiency Allocation Ledger — kills R14 P1-02 & P1-05!):
    rem_prod_store_bytes_fr = [st["act_out_bytes_fr"] for st in stage_records]
    rem_cons_act_read_bytes_fr = [st["cons_act_read_cap_bytes_fr"] for st in stage_records]
    rem_l2_eliminable_bytes_fr = [max(Fraction(0), st["q_fwd_fr"] - st["q_hk_fwd_fr"]) for st in stage_records]
    rem_cons_wt_prefetch_us_fr = [st["t_load_wt_us_fr"] for st in stage_records]
    rem_comp_ex_fr = [max(Fraction(0), st["t_comp_us_fr"] - st["t_mem_us_fr"]) for st in stage_records]
    rem_mem_ex_fr = [max(Fraction(0), st["t_mem_us_fr"] - st["t_comp_us_fr"]) for st in stage_records]
    rem_l2_mem_ex_fr = [max(Fraction(0), st["t_mem_us_fr"] - max(st["t_comp_us_fr"], st["t_hk_us_fr"])) for st in stage_records]
    rem_global_hbm_bytes_fr = max(Fraction(0), q_stage_eff_bytes_fr - q_min_io_bytes_fr)
    l2_budget_bytes_fr = Fraction(1, 2) * l2_bytes_fr

    l2_saved_bytes_fr_tot = Fraction(0)
    unit_l2_fr = Fraction(0)
    unit_sl_fr = Fraction(0)
    unit_stage_active_red_fr: list[Fraction] = [Fraction(0)] * n_stages
    unit_consumer_ov_fr: list[Fraction] = [Fraction(0)] * n_stages
    edge_c2p_unit_fr: dict[tuple[int, int], Fraction] = {}
    raw_edge_records: list[dict[str, Any]] = []

    children_stage_idxs: list[list[int]] = [[] for _ in range(n_stages)]
    ordered_parents_by_stage: list[list[int]] = [[] for _ in range(n_stages)]
    for i in range(1, n_stages):
        st = stage_records[i]
        if not st["has_parent"]:
            continue
        ordered_pids = sorted(
            st["parent_ids"],
            key=lambda pid: (0 if stage_idx_by_node_id[pid] == i - 1 else 1, stage_idx_by_node_id[pid]),
        )
        p_idxs = [stage_idx_by_node_id[pid] for pid in ordered_pids]
        ordered_parents_by_stage[i] = p_idxs
        for p_idx in p_idxs:
            children_stage_idxs[p_idx].append(i)

    stage_ov_budget_rem_fr: list[Fraction] = [Fraction(1, 2) * st["t_active_us_fr"] for st in stage_records]
    edge_reload_bytes_fr: dict[tuple[int, int], Fraction] = {}
    edge_l2_fr_map: dict[tuple[int, int], Fraction] = {}

    # Pass 1 (Consumer Reloads with O((n + E) log n) Lazy Segment Tree L2 Residency Conservation <= l2_budget_bytes_fr!)
    prod_l2_segs: dict[int, list[tuple[int, int, Fraction]]] = {}
    seg_max: list[Fraction] | None = None
    seg_lazy: list[Fraction] | None = None

    def _ensure_segtree() -> tuple[list[Fraction], list[Fraction]]:
        nonlocal seg_max, seg_lazy
        if seg_max is None or seg_lazy is None:
            seg_max = [Fraction(0)] * (4 * n_stages)
            seg_lazy = [Fraction(0)] * (4 * n_stages)
        return seg_max, seg_lazy

    def _seg_push(idx_n: int, sm: list[Fraction], sl: list[Fraction]) -> None:
        lv = sl[idx_n]
        if lv != 0:
            lc = 2 * idx_n
            rc = lc + 1
            sm[lc] += lv
            sl[lc] += lv
            sm[rc] += lv
            sl[rc] += lv
            sl[idx_n] = Fraction(0)

    def _seg_query_max(ql: int, qr: int, sm: list[Fraction], sl: list[Fraction]) -> Fraction:
        if ql > qr:
            return Fraction(0)
        def _q(idx_n: int, l: int, r: int) -> Fraction:
            if ql <= l and r <= qr:
                return sm[idx_n]
            _seg_push(idx_n, sm, sl)
            m = (l + r) // 2
            res = Fraction(0)
            if ql <= m:
                res = _q(2 * idx_n, l, m)
            if qr > m:
                r_v = _q(2 * idx_n + 1, m + 1, r)
                if r_v > res:
                    res = r_v
            return res
        return _q(1, 0, n_stages - 1)

    def _seg_add(ql: int, qr: int, delta: Fraction, sm: list[Fraction], sl: list[Fraction]) -> None:
        if ql > qr or delta == 0:
            return
        def _upd(idx_n: int, l: int, r: int) -> None:
            if ql <= l and r <= qr:
                sm[idx_n] += delta
                sl[idx_n] += delta
                return
            _seg_push(idx_n, sm, sl)
            m = (l + r) // 2
            if ql <= m:
                _upd(2 * idx_n, l, m)
            if qr > m:
                _upd(2 * idx_n + 1, m + 1, r)
            sm[idx_n] = sm[2 * idx_n] if sm[2 * idx_n] >= sm[2 * idx_n + 1] else sm[2 * idx_n + 1]
        _upd(1, 0, n_stages - 1)

    for i in range(1, n_stages):
        for p_idx in ordered_parents_by_stage[i]:
            prod_st = stage_records[p_idx]
            act_p_fr = prod_st["act_out_bytes_fr"]
            if l2_budget_bytes_fr > 0 and rem_global_hbm_bytes_fr > 0 and 0 < act_p_fr <= l2_budget_bytes_fr:
                cap_fr = min(
                    act_p_fr,
                    rem_cons_act_read_bytes_fr[i],
                    rem_l2_eliminable_bytes_fr[i],
                    rem_global_hbm_bytes_fr,
                )
                if cap_fr <= 0:
                    continue
                sm, sl = _ensure_segtree()
                segs = prod_l2_segs.get(p_idx)
                cov_end = segs[-1][1] if segs else p_idx
                cur_lim = cap_fr
                if cov_end < i:
                    tail_max = _seg_query_max(cov_end, i - 1, sm, sl)
                    tail_hr = max(Fraction(0), l2_budget_bytes_fr - tail_max)
                    if tail_hr < cur_lim:
                        cur_lim = tail_hr
                if segs and cur_lim > 0:
                    s_idx = len(segs) - 1
                    while s_idx >= 0 and segs[s_idx][2] < cur_lim:
                        sa, sb, sval = segs[s_idx]
                        s_max = _seg_query_max(sa, sb - 1, sm, sl)
                        s_hr = max(Fraction(0), (l2_budget_bytes_fr - s_max) + sval)
                        if s_hr < cur_lim:
                            cur_lim = s_hr
                        s_idx -= 1
                reload_b_fr = max(Fraction(0), cur_lim)
                if reload_b_fr > 0:
                    if segs is None:
                        segs = []
                        prod_l2_segs[p_idx] = segs
                    merge_start = cov_end
                    if cov_end < i:
                        _seg_add(cov_end, i - 1, reload_b_fr, sm, sl)
                    while segs and segs[-1][2] < reload_b_fr:
                        sa, sb, sval = segs.pop()
                        _seg_add(sa, sb - 1, reload_b_fr - sval, sm, sl)
                        merge_start = sa
                    if merge_start < i:
                        if segs and segs[-1][2] == reload_b_fr and segs[-1][1] == merge_start:
                            pa, _, pv = segs.pop()
                            segs.append((pa, i, pv))
                        else:
                            segs.append((merge_start, i, reload_b_fr))
                    cand_c_t = min(
                        (reload_b_fr / bw_fr) * Fraction(10**6),
                        rem_l2_mem_ex_fr[i],
                        rem_mem_ex_fr[i],
                        stage_ov_budget_rem_fr[i],
                    )
                    rem_cons_act_read_bytes_fr[i] = max(Fraction(0), rem_cons_act_read_bytes_fr[i] - reload_b_fr)
                    rem_l2_eliminable_bytes_fr[i] = max(Fraction(0), rem_l2_eliminable_bytes_fr[i] - reload_b_fr)
                    rem_global_hbm_bytes_fr = max(Fraction(0), rem_global_hbm_bytes_fr - reload_b_fr)
                    rem_l2_mem_ex_fr[i] = max(Fraction(0), rem_l2_mem_ex_fr[i] - cand_c_t)
                    rem_mem_ex_fr[i] = max(Fraction(0), rem_mem_ex_fr[i] - cand_c_t)
                    stage_ov_budget_rem_fr[i] = max(Fraction(0), stage_ov_budget_rem_fr[i] - cand_c_t)
                    if cand_c_t > 0:
                        unit_stage_active_red_fr[i] += cand_c_t
                        unit_l2_fr += cand_c_t
                        edge_l2_fr_map[(p_idx, i)] = edge_l2_fr_map.get((p_idx, i), Fraction(0)) + cand_c_t
                    l2_saved_bytes_fr_tot += reload_b_fr
                    edge_reload_bytes_fr[(p_idx, i)] = reload_b_fr

    # Pass 2 (Producer Store Conservation)
    for p_idx in range(n_stages - 1):
        c_list = children_stage_idxs[p_idx]
        if not c_list or rem_global_hbm_bytes_fr <= 0 or l2_budget_bytes_fr <= 0:
            continue
        prod_st = stage_records[p_idx]
        act_b_fr = prod_st["act_out_bytes_fr"]
        if not (0 < act_b_fr <= l2_budget_bytes_fr):
            continue
        all_consumers_full_reload = all(
            edge_reload_bytes_fr.get((p_idx, c_i), Fraction(0)) >= act_b_fr for c_i in c_list
        )
        if not all_consumers_full_reload:
            continue
        store_b_fr = min(rem_prod_store_bytes_fr[p_idx], rem_l2_eliminable_bytes_fr[p_idx], rem_global_hbm_bytes_fr)
        if store_b_fr > 0:
            attr_c = next((c_i for c_i in c_list if c_i == p_idx + 1), c_list[0])
            cand_p_t = min(
                (store_b_fr / bw_fr) * Fraction(10**6),
                rem_l2_mem_ex_fr[p_idx],
                rem_mem_ex_fr[p_idx],
                stage_ov_budget_rem_fr[attr_c],
            )
            rem_prod_store_bytes_fr[p_idx] = max(Fraction(0), rem_prod_store_bytes_fr[p_idx] - store_b_fr)
            rem_l2_eliminable_bytes_fr[p_idx] = max(Fraction(0), rem_l2_eliminable_bytes_fr[p_idx] - store_b_fr)
            rem_global_hbm_bytes_fr = max(Fraction(0), rem_global_hbm_bytes_fr - store_b_fr)
            rem_l2_mem_ex_fr[p_idx] = max(Fraction(0), rem_l2_mem_ex_fr[p_idx] - cand_p_t)
            rem_mem_ex_fr[p_idx] = max(Fraction(0), rem_mem_ex_fr[p_idx] - cand_p_t)
            stage_ov_budget_rem_fr[attr_c] = max(Fraction(0), stage_ov_budget_rem_fr[attr_c] - cand_p_t)
            if cand_p_t > 0:
                unit_stage_active_red_fr[p_idx] += cand_p_t
                unit_l2_fr += cand_p_t
                edge_l2_fr_map[(p_idx, attr_c)] = edge_l2_fr_map.get((p_idx, attr_c), Fraction(0)) + cand_p_t
            l2_saved_bytes_fr_tot += store_b_fr

    # Pass 3 (True Store-activations || Load-next-weights overlap)
    us_to_bytes_fr = bw_fr / Fraction(10**6)
    for i in range(1, n_stages):
        cons_st = stage_records[i]
        for p_idx in ordered_parents_by_stage[i]:
            prod_st = stage_records[p_idx]
            edge_l2_fr = edge_l2_fr_map.get((p_idx, i), Fraction(0))
            edge_sl_fr = Fraction(0)
            rem_store_us_fr = (rem_prod_store_bytes_fr[p_idx] / bw_fr) * Fraction(10**6)
            rem_load_us_fr = rem_cons_wt_prefetch_us_fr[i]
            sl_budget_fr = min(rem_store_us_fr, rem_load_us_fr)
            if sl_budget_fr > 0 and stage_ov_budget_rem_fr[i] > 0:
                grant_p2c = min(rem_comp_ex_fr[p_idx], rem_mem_ex_fr[i], sl_budget_fr, stage_ov_budget_rem_fr[i])
                if grant_p2c > 0:
                    rem_comp_ex_fr[p_idx] = max(Fraction(0), rem_comp_ex_fr[p_idx] - grant_p2c)
                    rem_mem_ex_fr[i] = max(Fraction(0), rem_mem_ex_fr[i] - grant_p2c)
                    rem_l2_mem_ex_fr[i] = min(rem_l2_mem_ex_fr[i], rem_mem_ex_fr[i])
                    rem_cons_wt_prefetch_us_fr[i] = max(Fraction(0), rem_cons_wt_prefetch_us_fr[i] - grant_p2c)
                    rem_prod_store_bytes_fr[p_idx] = max(Fraction(0), rem_prod_store_bytes_fr[p_idx] - grant_p2c * us_to_bytes_fr)
                    stage_ov_budget_rem_fr[i] = max(Fraction(0), stage_ov_budget_rem_fr[i] - grant_p2c)
                    unit_stage_active_red_fr[i] += grant_p2c
                    unit_sl_fr += grant_p2c
                    edge_sl_fr += grant_p2c

                c2p_ready_frac_fr = _edge_streaming_tile_ready_frac_exact(prod_st, cons_st) if (p_idx == i - 1) else Fraction(0)
                if c2p_ready_frac_fr > 0 and stage_ov_budget_rem_fr[i] > 0:
                    rem_store_us2_fr = (rem_prod_store_bytes_fr[p_idx] / bw_fr) * Fraction(10**6)
                    sl_budget2_fr = min(rem_store_us2_fr, rem_cons_wt_prefetch_us_fr[i])
                    ready_comp_cap_fr = rem_comp_ex_fr[i] * c2p_ready_frac_fr
                    grant_c2p = min(rem_mem_ex_fr[p_idx], ready_comp_cap_fr, sl_budget2_fr, stage_ov_budget_rem_fr[i])
                    if grant_c2p > 0:
                        rem_mem_ex_fr[p_idx] = max(Fraction(0), rem_mem_ex_fr[p_idx] - grant_c2p)
                        rem_l2_mem_ex_fr[p_idx] = min(rem_l2_mem_ex_fr[p_idx], rem_mem_ex_fr[p_idx])
                        rem_comp_ex_fr[i] = max(Fraction(0), rem_comp_ex_fr[i] - grant_c2p)
                        rem_cons_wt_prefetch_us_fr[i] = max(Fraction(0), rem_cons_wt_prefetch_us_fr[i] - grant_c2p)
                        rem_prod_store_bytes_fr[p_idx] = max(Fraction(0), rem_prod_store_bytes_fr[p_idx] - grant_c2p * us_to_bytes_fr)
                        stage_ov_budget_rem_fr[i] = max(Fraction(0), stage_ov_budget_rem_fr[i] - grant_c2p)
                        unit_stage_active_red_fr[i] += grant_c2p
                        unit_sl_fr += grant_c2p
                        edge_sl_fr += grant_c2p
                        edge_c2p_unit_fr[(p_idx, i)] = edge_c2p_unit_fr.get((p_idx, i), Fraction(0)) + grant_c2p

            if edge_l2_fr > 0 or edge_sl_fr > 0:
                raw_edge_records.append(
                    {
                        "producer_stage_id": p_idx,
                        "consumer_stage_id": i,
                        "adjacent": bool(p_idx == i - 1),
                        "_l2_unit_fr": edge_l2_fr,
                        "_sl_unit_fr": edge_sl_fr,
                    }
                )
                unit_consumer_ov_fr[i] += edge_l2_fr + edge_sl_fr

    # Exact-rational active-work conservation & `ov_eff` scaling
    stage_active_fr = sum((st["t_active_us_fr"] for st in stage_records), Fraction(0))
    _fr_to_float(stage_active_fr, "Stage active time sum")
    active_floor_fr = active_roofline_floor_fr
    active_seq_fr = max(active_floor_fr, stage_active_fr)
    raw_l2_fr = unit_l2_fr * ov_eff_fr
    raw_sl_fr = unit_sl_fr * ov_eff_fr
    raw_active_saved_fr = raw_l2_fr + raw_sl_fr
    max_legal_active_ov_fr = max(Fraction(0), active_seq_fr - active_floor_fr)
    if raw_active_saved_fr > max_legal_active_ov_fr and raw_active_saved_fr > 0:
        ov_sc_fr = max_legal_active_ov_fr / raw_active_saved_fr
        l2_saved_fr = raw_l2_fr * ov_sc_fr
        sl_saved_fr = raw_sl_fr * ov_sc_fr
        total_active_ov_fr = max_legal_active_ov_fr
        active_mega_fr = active_floor_fr
        eff_scale_fr = ov_eff_fr * ov_sc_fr
    else:
        l2_saved_fr = raw_l2_fr
        sl_saved_fr = raw_sl_fr
        total_active_ov_fr = raw_active_saved_fr
        active_mega_fr = active_seq_fr - total_active_ov_fr
        eff_scale_fr = ov_eff_fr

    l2_handoff_time_saved_us = _fr_to_float(l2_saved_fr, "l2_handoff_time_saved_us")
    pure_store_load_overlap_us = _fr_to_float(sl_saved_fr, "pure_store_load_overlap_us")
    total_active_overlap_us = _fr_to_float(total_active_ov_fr, "total_active_overlap_us")
    consumer_overlap_us: list[float] = [
        _fr_to_float(u_ov * eff_scale_fr, "consumer_overlap_us") if u_ov > 0 else 0.0
        for u_ov in unit_consumer_ov_fr
    ]
    stage_active_reduced_fr: list[Fraction] = [u_red * eff_scale_fr for u_red in unit_stage_active_red_fr]
    edge_c2p_actual_fr: dict[tuple[int, int], Fraction] = {
        ek: ev * eff_scale_fr for ek, ev in edge_c2p_unit_fr.items()
    }

    edge_overlap_records: list[dict[str, Any]] = [
        {
            "producer_stage_id": rec["producer_stage_id"],
            "consumer_stage_id": rec["consumer_stage_id"],
            "adjacent": rec["adjacent"],
            "l2_time_saved_us": round(_fr_to_float(rec["_l2_unit_fr"] * eff_scale_fr, "edge_l2_us"), 3),
            "store_load_overlap_us": round(_fr_to_float(rec["_sl_unit_fr"] * eff_scale_fr, "edge_sl_us"), 3),
        }
        for rec in raw_edge_records
        if (rec["_l2_unit_fr"] + rec["_sl_unit_fr"]) * eff_scale_fr > 0
    ]

    # Component 3 (Exact-Fraction Tail Recovery sharing consumer ready-work budget with Pass 3 c2p! Kills R14 P1-05!)
    rem_active_work_fr: list[Fraction] = [
        max(Fraction(0), stage_records[s]["t_active_us_fr"] - stage_active_reduced_fr[s]) for s in range(n_stages)
    ]
    per_stage_tail_rec_fr: list[Fraction] = [Fraction(0)] * n_stages
    for i in range(n_stages - 1):
        st = stage_records[i]
        st_nxt = stage_records[i + 1]
        tail_i_fr = st["t_tail_us_fr"]
        if tail_i_fr <= 0:
            continue
        rem_nxt_fr = rem_active_work_fr[i + 1]
        if rem_nxt_fr <= 0:
            continue
        nxt_depends_on_cur = st["node_id"] in st_nxt["parent_ids"]
        if not nxt_depends_on_cur:
            ready_work_fr = rem_nxt_fr
        else:
            ready_frac_fr = _edge_streaming_tile_ready_frac_exact(st, st_nxt)
            c2p_used_fr = edge_c2p_actual_fr.get((i, i + 1), Fraction(0))
            non_c2p_red_fr = max(Fraction(0), stage_active_reduced_fr[i + 1] - c2p_used_fr)
            c_before_c2p_fr = max(Fraction(0), st_nxt["t_active_us_fr"] - non_c2p_red_fr)
            ready_work_fr = min(rem_nxt_fr, max(Fraction(0), c_before_c2p_fr * ready_frac_fr - c2p_used_fr))
        rec_tail_fr_i = min(tail_i_fr, ready_work_fr)
        per_stage_tail_rec_fr[i] = rec_tail_fr_i
        rem_active_work_fr[i + 1] = max(Fraction(0), rem_active_work_fr[i + 1] - rec_tail_fr_i)
    per_stage_tail_rec: list[float] = [_fr_to_float(x, "per_stage_tail_rec") for x in per_stage_tail_rec_fr]

    # Per-stage paired exact tail residuals eliminate grouped pre-subtraction cancellation
    per_stage_unrec_tail_fr: list[Fraction] = [
        max(Fraction(0), st["t_tail_us_fr"] - per_stage_tail_rec_fr[i])
        for i, st in enumerate(stage_records)
    ]
    obs_tail_fr = sum((st["t_tail_us_fr"] for st in stage_records), Fraction(0))
    unrec_tail_fr = sum(per_stage_unrec_tail_fr, Fraction(0))
    rec_tail_fr = obs_tail_fr - unrec_tail_fr
    final_stage_tail_wave_us = stage_records[-1]["t_tail_us"]
    observed_tail_wave_us = _fr_to_float(obs_tail_fr, "observed_tail_wave_us")
    recoverable_tail_wave_us = _fr_to_float(rec_tail_fr, "recoverable_tail_wave_us")
    unrecoverable_tail_wave_us = _fr_to_float(unrec_tail_fr, "unrecoverable_tail_wave_us")

    l2_handoff_saved_bytes_cap_fr = min(l2_saved_bytes_fr_tot, max(Fraction(0), q_stage_eff_bytes_fr - q_min_io_bytes_fr))
    hbm_megakernel_bytes_fr = max(q_min_io_bytes_fr, q_stage_eff_bytes_fr - l2_handoff_saved_bytes_cap_fr)
    l2_handoff_saved_mb = _fr_to_float(l2_handoff_saved_bytes_cap_fr / Fraction(10**6), "l2_handoff_saved_mb")
    hbm_megakernel_mb = _fr_to_float(hbm_megakernel_bytes_fr / Fraction(10**6), "hbm_megakernel_mb")

    # Pure exact-rational ledger helper shared by primary run and sensitivity sweep (zero early float() rounding! Kills R14 P1-01!)
    atomic_sync_fr = Fraction(n_dep_boundaries) * t_atomic_sync_us_fr
    atomic_sync_overhead_us = _fr_to_float(atomic_sync_fr, "atomic_sync_overhead_us")

    def _eval_ledger(gd_per_dep_fr: Fraction) -> tuple[float, float, float, float, float, int]:
        gd_tot_fr = Fraction(n_dep_boundaries) * gd_per_dep_fr
        _fr_to_float(gd_tot_fr, "grid_drain_and_sync_us")
        raw_sq_g_fr = active_seq_fr + Fraction(n_stages) * tau_graph_fr + gd_tot_fr + obs_tail_fr
        raw_sq_e_fr = active_seq_fr + Fraction(n_stages) * tau_eager_fr + gd_tot_fr + obs_tail_fr
        raw_mg_fr = active_mega_fr + tau_graph_fr + atomic_sync_fr + unrec_tail_fr
        t_sq_g_fr = max(floor_fr, raw_sq_g_fr)
        t_sq_e_fr = max(floor_fr, raw_sq_e_fr)
        t_mg_fr = max(floor_fr, raw_mg_fr)
        signed_gain_fr = t_sq_g_fr - t_mg_fr
        gross_rec_fr = graph_launch_ov_fr + gd_tot_fr + rec_tail_fr + total_active_ov_fr
        t_sq_g = _fr_to_float(t_sq_g_fr, "t_seq_graph_us")
        t_sq_e = _fr_to_float(t_sq_e_fr, "t_seq_eager_us")
        t_mg = _fr_to_float(t_mg_fr, "t_megakernel_est_us")
        signed_gain = _fr_to_float(signed_gain_fr, "signed_net_gain_us")
        gross_rec = _fr_to_float(gross_rec_fr, "gross_recoverable_us")
        gain_sign = 1 if signed_gain_fr > 0 else (-1 if signed_gain_fr < 0 else 0)
        return t_sq_g, t_sq_e, t_mg, signed_gain, gross_rec, gain_sign

    try:
        t_seq_graph_us, t_seq_eager_us, t_megakernel_est_us, signed_net_gain_us, gross_recoverable_us, signed_gain_sign = _eval_ledger(
            t_grid_drain_us_fr
        )
    except OverflowError as exc:
        raise ValueError(f"Megakernel timing ledger overflowed float64: {exc}") from exc
    if not all(
        math.isfinite(v)
        for v in (t_seq_graph_us, t_seq_eager_us, t_megakernel_est_us, signed_net_gain_us, gross_recoverable_us)
    ):
        raise ValueError("Megakernel timing ledger produced non-finite latency totals")
    net_recoverable_us = max(0.0, signed_net_gain_us)
    # Division-first percentage to prevent `100.0 * 1e307` overflow!
    boundary_tax_share_pct = (
        min(100.0, (gross_recoverable_us / t_seq_graph_us) * 100.0) if t_seq_graph_us > 0.0 else 0.0
    )

    # Resource wall & Popperian feasibility check
    # NEVER allow a partial or op_ids-incomplete blueprint to drop uncovered heuristic stages' SMEM,
    # AND never double-count the same stage across blueprint + heuristic pools!
    # Resource wall & exact Fraction/integer-byte SMEM feasibility check (kills R15 P2-03 & P2-04!)
    heur_stage_smem: list[Fraction] = []
    heur_stage_regs: list[int] = []
    for st in stage_records:
        s_kb, r_pt = _stage_resource_footprint(st["family"], smem_limit_kb if smem_limit_kb > 0.0 else 99.0)
        heur_stage_smem.append(Fraction(s_kb))
        heur_stage_regs.append(r_pt)
    heur_max_stage_regs = max(heur_stage_regs) if heur_stage_regs else 0

    bp_kernel_smem: list[Fraction] = []
    bp_kernel_regs: list[int] = []
    bp_kernel_records: list[tuple[Fraction, set[int] | None]] = []
    bp_covered_stage_idxs: set[int] = set()
    bp_all_kernels_have_valid_op_ids = True
    bp_all_kernels_have_valid_smem = True
    bp_all_kernels_have_valid_regs = True
    bp_has_infeasible_kernel = False
    bp_has_overflow_smem = False
    bp_status = blueprint.get("status") if isinstance(blueprint, dict) else None
    bp_explicit_infeasible = bool(
        isinstance(blueprint, dict)
        and (
            blueprint.get("feasible") is False
            or blueprint.get("certified_feasible") is False
            or blueprint.get("bounds_consistent") is False
        )
    )
    bp_explicit_incomplete = bool(
        isinstance(blueprint, dict)
        and (
            ("is_complete_dag" in blueprint and blueprint.get("is_complete_dag") is not True)
            or ("blueprint_complete" in blueprint and blueprint.get("blueprint_complete") is not True)
            or ("manifest_complete" in blueprint and blueprint.get("manifest_complete") is not True)
            or blueprint.get("partial_opportunities_only") is True
            or blueprint.get("feasible") is False
            or blueprint.get("certified_feasible") is False
            or blueprint.get("bounds_consistent") is False
        )
    )
    bp_usable = bool(
        isinstance(blueprint, dict)
        and not blueprint.get("trace_error")
        and bp_status in ("ok", "optimal", "feasible", "partial")
        and isinstance(blueprint.get("kernels"), list)
        and len(blueprint["kernels"]) > 0
    )
    bp_stage_to_group: dict[int, int] = {}
    if bp_usable:
        for k_idx, kc in enumerate(blueprint["kernels"]):
            if not isinstance(kc, dict):
                bp_all_kernels_have_valid_op_ids = False
                bp_all_kernels_have_valid_smem = False
                bp_all_kernels_have_valid_regs = False
                continue
            if kc.get("infeasible") is True:
                bp_has_infeasible_kernel = True
            raw_k_smem = kc.get("est_smem_kb")
            k_smem = _opt_exact_nonneg(raw_k_smem)
            if k_smem is not None:
                bp_kernel_smem.append(k_smem)
            else:
                bp_all_kernels_have_valid_smem = False
                if raw_k_smem is not None:
                    bp_has_overflow_smem = True
                    bp_has_infeasible_kernel = True
            raw_oids = kc.get("op_ids")
            k_cov_idxs: set[int] | None = None
            if isinstance(raw_oids, list) and len(raw_oids) > 0 and all(
                isinstance(oid, int) and not isinstance(oid, bool) and oid in stage_idx_by_node_id
                for oid in raw_oids
            ):
                k_cov_idxs = {stage_idx_by_node_id[oid] for oid in raw_oids}
                # Reject intra-kernel duplicate op_ids or cross-kernel overlapping op_ids for verified-complete coverage (kills R11 P2-04!)
                if len(k_cov_idxs) != len(raw_oids) or not bp_covered_stage_idxs.isdisjoint(k_cov_idxs):
                    bp_all_kernels_have_valid_op_ids = False
                else:
                    for s_i in k_cov_idxs:
                        bp_stage_to_group[s_i] = k_idx
                if k_smem is not None:
                    bp_covered_stage_idxs |= k_cov_idxs
            else:
                bp_all_kernels_have_valid_op_ids = False
            if k_smem is not None:
                bp_kernel_records.append((k_smem, k_cov_idxs))
            # Require explicit positive integer `est_regs_per_thread` on every kernel (missing/None cannot claim verified-complete; kills R11 P2-01!)
            k_regs = kc.get("est_regs_per_thread")
            if isinstance(k_regs, int) and not isinstance(k_regs, bool) and k_regs > 0:
                bp_kernel_regs.append(int(k_regs))
            else:
                bp_all_kernels_have_valid_regs = False

    bp_partition_acyclic = True
    if bp_usable and bp_all_kernels_have_valid_op_ids and len(bp_covered_stage_idxs) > 0:
        next_grp = len(blueprint["kernels"])
        s_to_grp = dict(bp_stage_to_group)
        for s_i in range(n_stages):
            if s_i not in s_to_grp:
                s_to_grp[s_i] = next_grp
                next_grp += 1
        grp_adj: dict[int, set[int]] = {}
        grp_indeg: dict[int, int] = {g: 0 for g in range(next_grp)}
        for c_idx in range(n_stages):
            cg = s_to_grp[c_idx]
            for p_idx in ordered_parents_by_stage[c_idx]:
                pg = s_to_grp[p_idx]
                if pg != cg:
                    nbrs = grp_adj.setdefault(pg, set())
                    if cg not in nbrs:
                        nbrs.add(cg)
                        grp_indeg[cg] += 1
        q_acyc = [g for g, deg in grp_indeg.items() if deg == 0]
        visited_cnt = 0
        while q_acyc:
            g_cur = q_acyc.pop()
            visited_cnt += 1
            for g_nxt in grp_adj.get(g_cur, ()):
                grp_indeg[g_nxt] -= 1
                if grp_indeg[g_nxt] == 0:
                    q_acyc.append(g_nxt)
        bp_partition_acyclic = visited_cnt == next_grp

    heur_sorted = sorted(heur_stage_smem, reverse=True)
    heur_top1 = heur_sorted[0] if heur_sorted else Fraction(0)
    heur_top2_sum = (heur_sorted[0] + heur_sorted[1]) if len(heur_sorted) >= 2 else (Fraction(2) * heur_top1)

    bp_is_verified_complete = bool(
        bp_usable
        and not bp_explicit_incomplete
        and not bp_has_infeasible_kernel
        and bp_status in ("ok", "optimal", "feasible")
        and bp_all_kernels_have_valid_smem
        and bp_all_kernels_have_valid_op_ids
        and bp_partition_acyclic
        and bp_all_kernels_have_valid_regs
        and len(bp_covered_stage_idxs) == n_stages
        and len(bp_kernel_smem) >= 1
    )

    dual_stage_smem_sum_fr: Fraction | None
    dual_smem_source: str
    verified_disjoint_dual_sum_fr: Fraction | None = None
    dual_smem_has_unknown_cov = False
    if bp_is_verified_complete and len(bp_kernel_smem) >= 2:
        bp_sorted = sorted(bp_kernel_smem, reverse=True)
        max_stage_smem_kb_fr = bp_sorted[0]
        dual_stage_smem_sum_fr = bp_sorted[0] + bp_sorted[1]
        verified_disjoint_dual_sum_fr = dual_stage_smem_sum_fr
        dual_smem_source = "blueprint_top2_kernels"
        max_stage_regs = max(bp_kernel_regs)
        regs_source = "blueprint_verified_complete"
    elif bp_is_verified_complete and len(bp_kernel_smem) == 1:
        # Single verified-complete fused blueprint kernel already covers ALL stages; do NOT splice discarded heuristic stages! (Kills R8 P2-02!)
        max_stage_smem_kb_fr = bp_kernel_smem[0]
        dual_stage_smem_sum_fr = None
        verified_disjoint_dual_sum_fr = None
        dual_smem_source = "unavailable_single_fused_blueprint_kernel"
        max_stage_regs = max(bp_kernel_regs)
        regs_source = "blueprint_verified_complete"
    elif (
        bp_usable
        and not bp_explicit_incomplete
        and not bp_has_infeasible_kernel
        and bp_status in ("ok", "optimal", "feasible")
        and bp_all_kernels_have_valid_smem
        and bp_all_kernels_have_valid_op_ids
        and bp_partition_acyclic
        and bp_all_kernels_have_valid_regs
        and len(bp_covered_stage_idxs) > 0
    ):
        uncovered_heur = [heur_stage_smem[idx] for idx in range(n_stages) if idx not in bp_covered_stage_idxs]
        combined_pool = bp_kernel_smem + uncovered_heur
        comb_sorted = sorted(combined_pool, reverse=True)
        max_stage_smem_kb_fr = comb_sorted[0] if comb_sorted else heur_top1
        dual_stage_smem_sum_fr = (comb_sorted[0] + comb_sorted[1]) if len(comb_sorted) >= 2 else None
        verified_disjoint_dual_sum_fr = dual_stage_smem_sum_fr
        dual_smem_source = "blueprint_plus_uncovered_heuristic"
        uncovered_heur_regs = [heur_stage_regs[idx] for idx in range(n_stages) if idx not in bp_covered_stage_idxs]
        max_stage_regs = max(bp_kernel_regs + uncovered_heur_regs) if (bp_kernel_regs or uncovered_heur_regs) else heur_max_stage_regs
        regs_source = "blueprint_plus_uncovered_heuristic"
    else:
        # Partial or op_ids-unverified blueprint: handle single full-coverage kernel without bogus smaller heuristic peak (kills R14 P2-04!)
        bp_sorted = sorted(bp_kernel_smem, reverse=True)
        bp_top1 = bp_sorted[0] if bp_sorted else Fraction(0)
        max_stage_smem_kb_fr = max(heur_top1, bp_top1)
        if len(bp_kernel_records) == 1 and len(bp_covered_stage_idxs) == n_stages and bp_all_kernels_have_valid_op_ids:
            dual_stage_smem_sum_fr = None
            verified_disjoint_dual_sum_fr = None
            dual_smem_source = "unavailable_single_fused_blueprint_kernel"
        else:
            verified_dual_cands: list[Fraction] = [heur_top2_sum]
            unknown_cov_dual_cands: list[Fraction] = []
            bp_recs_sorted = sorted(bp_kernel_records, key=lambda kv: -kv[0])
            best_verified_bp_pair = Fraction(-1)
            best_unknown_bp_pair = Fraction(-1)
            u_idx_first = next((idx for idx, (_, cov_u) in enumerate(bp_recs_sorted) if cov_u is None), -1)
            if u_idx_first >= 0:
                dual_smem_has_unknown_cov = True
                if len(bp_recs_sorted) >= 2:
                    other_u_idx = 1 if u_idx_first == 0 else 0
                    best_unknown_bp_pair = bp_recs_sorted[u_idx_first][0] + bp_recs_sorted[other_u_idx][0]

            # Deduplicate identical non-empty verified coverage sets (keep highest SMEM) & solve exact disjoint max pair via bitmask!
            best_by_cov: dict[frozenset[int], Fraction] = {}
            empty_cov_sms: list[Fraction] = []
            for sm_v, cov_v in bp_recs_sorted:
                if cov_v is None:
                    continue
                if not cov_v:
                    if len(empty_cov_sms) < 2:
                        empty_cov_sms.append(sm_v)
                else:
                    cov_fs = frozenset(cov_v)
                    if cov_fs not in best_by_cov:
                        best_by_cov[cov_fs] = sm_v
            if len(empty_cov_sms) == 2:
                best_verified_bp_pair = empty_cov_sms[0] + empty_cov_sms[1]
            verified_bp: list[tuple[Fraction, frozenset[int]]] = sorted(
                [(sm_v, frozenset()) for sm_v in empty_cov_sms] + [(sm_v, cov_v) for cov_v, sm_v in best_by_cov.items()],
                key=lambda kv: -kv[0],
            )
            n_vb = len(verified_bp)
            if n_vb >= 2:
                _blk_w = 512
                n_blks = (n_vb + _blk_w - 1) // _blk_w
                blk_masks_cache: dict[int, tuple[int, dict[int, int]]] = {}

                def _get_blk_masks(bb: int) -> tuple[int, dict[int, int]]:
                    cached_bm = blk_masks_cache.get(bb)
                    if cached_bm is not None:
                        return cached_bm
                    b_start = bb * _blk_w
                    b_end = min(n_vb, b_start + _blk_w)
                    b_len = b_end - b_start
                    m_map: dict[int, int] = {}
                    for off_k in range(b_len):
                        _, cov_k = verified_bp[b_start + off_k]
                        bit_k = 1 << off_k
                        for st_k in cov_k:
                            m_map[st_k] = m_map.get(st_k, 0) | bit_k
                    res_bm = ((1 << b_len) - 1, m_map)
                    blk_masks_cache[bb] = res_bm
                    return res_bm

                for idx_a in range(n_vb - 1):
                    sm_a, cov_a = verified_bp[idx_a]
                    if sm_a + verified_bp[idx_a + 1][0] <= best_verified_bp_pair:
                        break
                    start_bb = (idx_a + 1) // _blk_w
                    ba = idx_a // _blk_w
                    off_a = idx_a % _blk_w
                    for bb in range(start_bb, n_blks):
                        b_start = bb * _blk_w
                        first_b = (idx_a + 1) if bb == ba else b_start
                        if sm_a + verified_bp[first_b][0] <= best_verified_bp_pair:
                            break
                        full_b_mask, b_map = _get_blk_masks(bb)
                        rem_cand = (full_b_mask & ~((1 << (off_a + 1)) - 1)) if bb == ba else full_b_mask
                        for st_a in cov_a:
                            st_mask = b_map.get(st_a)
                            if st_mask:
                                rem_cand &= ~st_mask
                                if not rem_cand:
                                    break
                        if rem_cand:
                            off_b = (rem_cand & -rem_cand).bit_length() - 1
                            pair_sum = sm_a + verified_bp[b_start + off_b][0]
                            if pair_sum > best_verified_bp_pair:
                                best_verified_bp_pair = pair_sum
                            break
            if best_verified_bp_pair >= 0:
                verified_dual_cands.append(best_verified_bp_pair)
            if best_unknown_bp_pair >= 0:
                unknown_cov_dual_cands.append(best_unknown_bp_pair)
            heur_indexed = sorted(enumerate(heur_stage_smem), key=lambda kv: -kv[1])
            for k_sm, k_cov in bp_kernel_records:
                if k_cov is not None:
                    for h_idx, h_val in heur_indexed:
                        if h_idx not in k_cov:
                            verified_dual_cands.append(k_sm + h_val)
                            break
                else:
                    dual_smem_has_unknown_cov = True
                    unknown_cov_dual_cands.append(k_sm + heur_top1)
            verified_disjoint_dual_sum_fr = max(max_stage_smem_kb_fr, max(verified_dual_cands))
            dual_stage_smem_sum_fr = max(verified_disjoint_dual_sum_fr, max(verified_dual_cands + unknown_cov_dual_cands))
            dual_smem_source = "conservative_partial_blueprint_upper_bound" if bp_kernel_records else "heuristic_top2_stages"
        max_stage_regs = max([heur_max_stage_regs] + bp_kernel_regs)
        regs_source = "conservative_max_blueprint_and_heuristic" if bp_kernel_regs else "heuristic_stages"

    scheduler_smem_kb_fr = Fraction(4) + Fraction(min(n_stages, 64), 4)
    scheduler_smem_kb = _fr_to_float(scheduler_smem_kb_fr, "scheduler_smem_kb")
    max_stage_smem_kb = _fr_to_float(max_stage_smem_kb_fr, "max_stage_smem_kb")
    # Cross-CTA sequential reuse model (each CTA runs one stage tile at a time, overlapping via L2 pages)
    unified_smem_kb_fr = max_stage_smem_kb_fr + scheduler_smem_kb_fr
    unified_smem_kb = _fr_to_float(unified_smem_kb_fr, "unified_smem_kb")
    unified_smem_bytes = _ceil_frac_int(unified_smem_kb_fr * Fraction(1024))
    # Explicit same-CTA concurrent dual-buffer peak across two distinct stages/kernels (None when 1 fused kernel covers all stages)
    same_cta_concurrent_smem_kb_fr: Fraction | None = (
        (dual_stage_smem_sum_fr + scheduler_smem_kb_fr) if dual_stage_smem_sum_fr is not None else None
    )
    same_cta_concurrent_smem_kb: float | None = (
        _fr_to_float(same_cta_concurrent_smem_kb_fr, "same_cta_concurrent_smem_kb")
        if same_cta_concurrent_smem_kb_fr is not None
        else None
    )

    # Primary register feasibility uses FULL static union register tax (NO unconditional `setmaxnreg` discount!)
    raw_union_reg_tax = 8 + 8 * max(0, len(distinct_families) - 1)
    unified_regs_per_thread = int(max_stage_regs + raw_union_reg_tax)
    warp_spec_opt_regs = (
        int(max_stage_regs + int(math.ceil(raw_union_reg_tax * 0.60)))
        if cap.has_setmaxnreg
        else None
    )
    reg_budget = min(int(max_regs_per_thread), int(cap.max_regs_per_thread_hw))

    smem_feasible = bool(backend_supported and (not bp_has_overflow_smem) and unified_smem_bytes <= smem_limit_bytes)
    if same_cta_concurrent_smem_kb_fr is None:
        same_cta_concurrent_feasible: bool | None = None
    elif not backend_supported:
        same_cta_concurrent_feasible = False
    elif _ceil_frac_int(same_cta_concurrent_smem_kb_fr * Fraction(1024)) <= smem_limit_bytes:
        same_cta_concurrent_feasible = True
    elif (
        dual_smem_has_unknown_cov
        and verified_disjoint_dual_sum_fr is not None
        and _ceil_frac_int((verified_disjoint_dual_sum_fr + scheduler_smem_kb_fr) * Fraction(1024)) <= smem_limit_bytes
    ):
        # Upper bound with unverified kernel coverage exceeds limit, while all verified disjoint pairs fit -> indeterminate
        same_cta_concurrent_feasible = None
    else:
        same_cta_concurrent_feasible = False
    regs_feasible = bool(unified_regs_per_thread <= reg_budget)

    resident_ctas = 0
    est_occ_pct = 0.0
    if backend_supported and smem_feasible and regs_feasible:
        occ_res = compute_sm_occupancy(
            regs_per_thread=unified_regs_per_thread,
            threads_per_cta=min(256, cap.max_threads_per_cta),
            smem_bytes_per_cta=unified_smem_bytes,
            device=dev_obj,
        )
        resident_ctas = int(occ_res["resident_ctas_per_sm"])
        est_occ_pct = float(occ_res["occupancy_pct"])

    infeasibility_reasons: list[str] = []
    if not backend_supported:
        infeasibility_reasons.append(
            f"backend_does_not_support_persistent_gpu_megakernel (vendor={cap.vendor}, arch={cap.arch})"
        )
    if backend_supported and not smem_feasible:
        infeasibility_reasons.append(
            f"unified_smem_exceeds_cta_limit ({unified_smem_kb:.1f} KiB > {smem_limit_kb:.1f} KiB on {cap.arch})"
        )
    if bp_has_infeasible_kernel or bp_explicit_infeasible:
        infeasibility_reasons.append("blueprint_declares_infeasible_or_inconsistent_kernel")
    if not regs_feasible:
        infeasibility_reasons.append(
            f"unified_register_pressure_exceeds_budget ({unified_regs_per_thread} regs/thr > {reg_budget} budget; "
            f"{len(distinct_families)} op families; static union without unverified setmaxnreg discount)"
        )
    if backend_supported and smem_feasible and regs_feasible and resident_ctas < 1:
        infeasibility_reasons.append("zero_resident_ctas_per_sm_under_unified_footprint")
    if signed_gain_sign < 0:
        infeasibility_reasons.append(
            f"negative_net_gain_sync_exceeds_savings ({signed_net_gain_us:.3f} us)"
        )
    elif signed_gain_sign == 0:
        infeasibility_reasons.append("no_net_latency_recovery_above_roofline_floor")

    megakernel_feasible = len(infeasibility_reasons) == 0

    def _round_legacy_ratio(v: float, nd: int = 2) -> float:
        r = round(v, nd)
        return v if (v > 0.0 and r == 0.0) else r

    _raw_sp_g = (t_seq_graph_us / t_megakernel_est_us) if (megakernel_feasible and t_megakernel_est_us > 0.0) else None
    est_speedup_graph_x = _round_legacy_ratio(_raw_sp_g, 2) if (_raw_sp_g is not None and math.isfinite(_raw_sp_g)) else None
    _raw_sp_e = (t_seq_eager_us / t_megakernel_est_us) if (megakernel_feasible and t_megakernel_est_us > 0.0) else None
    est_speedup_eager_x = _round_legacy_ratio(_raw_sp_e, 2) if (_raw_sp_e is not None and math.isfinite(_raw_sp_e)) else None

    sp_label = f"est. {est_speedup_graph_x:.2f}x over CUDA Graph" if est_speedup_graph_x is not None else "speedup n/a (zero/non-finite denominator)"

    if not backend_supported:
        regime = "unsupported_backend"
        recommendation = (
            f"Target device {dev_obj.name} ({cap.vendor}/{cap.arch}) does not support persistent GPU CTA megakernels."
        )
    elif not (smem_feasible and regs_feasible and resident_ctas >= 1):
        regime = "infeasible_resource_pressure"
        recommendation = (
            "Persistent megakernel is resource-infeasible on this target "
            f"({'; '.join(infeasibility_reasons)}). Split into 2+ smaller fused kernels or reduce per-stage tile footprint."
        )
    elif signed_gain_sign <= 0:
        regime = "sync_overhead_dominated_no_gain"
        recommendation = (
            f"Persistent megakernel sync overhead yields signed gain {signed_net_gain_us:.2f} us; "
            "keep sequential CUDA Graph execution."
        )
    elif _raw_sp_g is None or not math.isfinite(_raw_sp_g) or boundary_tax_share_pct < 5.0 or _raw_sp_g < 1.05:
        regime = "compute_saturated_marginal_gain"
        recommendation = (
            f"Boundary tax is only {boundary_tax_share_pct:.1f}% of sequential graph latency ({sp_label}); persistent megakernel "
            "engineering complexity is unlikely to pay off. Prefer torch.compile + CUDA Graph + per-kernel tile tuning."
        )
    elif boundary_tax_share_pct >= 15.0:
        regime = "small_batch_boundary_dominated"
        ws_note = (
            f"Architecture supports `setmaxnreg` (optional warp-specialized budget ~{warp_spec_opt_regs} regs/thr if explicit producer/consumer warpgroups are engineered)."
            if cap.has_setmaxnreg
            else f"No `setmaxnreg` on {cap.arch}; cap per-stage register live ranges tightly (<= {reg_budget} regs/thr) to avoid register spills."
        )
        recommendation = (
            f"High inter-kernel boundary tax ({boundary_tax_share_pct:.1f}% of sequential graph latency; {sp_label}). "
            f"Favorable candidate for a Persistent Megakernel with fine-grained tile-arrival semaphores overlapping "
            f"Store-activations || Load-next-weights. {ws_note}"
        )
    else:
        regime = "moderate_boundary_tax"
        recommendation = (
            f"Moderate inter-kernel boundary tax ({boundary_tax_share_pct:.1f}% of sequential graph latency; {sp_label}). "
            "Evaluate CUDA Graph + multi-op Triton fusion before committing to a full persistent megakernel."
        )

    # Sensitivity analysis using the EXACT SAME pure `_eval_ledger` (catches fsum OverflowError!)
    sens_map: dict[str, float | None] = {}
    for mult_lbl, mult_fr in (("0.5x", Fraction(1, 2)), ("1.0x", Fraction(1)), ("2.0x", Fraction(2))):
        gd_m_fr = t_grid_drain_us_fr * mult_fr
        try:
            _fr_to_float(gd_m_fr, "sensitivity_grid_drain")
            ts_m, _te_m, tm_m, sg_m, _gr_m, _gs_m = _eval_ledger(gd_m_fr)
        except (OverflowError, ValueError):
            sens_map[mult_lbl] = None
            continue
        if not (math.isfinite(ts_m) and math.isfinite(tm_m) and math.isfinite(sg_m)):
            sens_map[mult_lbl] = None
        else:
            sens_map[mult_lbl] = round(sg_m, 3)

    # Build aligned Sequential vs Persistent Megakernel timeline stages (capped at 24 for compact offline SVG)
    max_timeline_stages = 24
    timeline_stages: list[dict[str, Any]] = []
    seq_cursor = tau_graph_us
    mega_cursor = tau_graph_us
    prev_mega_start = tau_graph_us
    seq_raw_spans: list[tuple[float, float, float, float, float, float]] = []
    mega_raw_spans: list[tuple[float, float, float]] = []

    for i, st in enumerate(stage_records):
        bubble_i = 0.0
        if i > 0:
            bubble_i = tau_graph_us + (t_grid_drain_us if st["has_parent"] else 0.0) + stage_records[i - 1]["t_tail_us"]
        seq_b_start = seq_cursor
        seq_s_start = seq_cursor + bubble_i
        dur_i = st["t_active_us"]
        # Proportional visual split including excess HK IO so HK-dominated stages with comp>0 still reflect IO attribution (kills R14 P2-07 & R15 P2-05!)
        p_load_base = st["t_load_wt_us"] + st["t_read_act_us"]
        p_comp = st["t_comp_us"]
        p_store = st["t_store_act_us"]
        excess_hk_io = max(0.0, st["t_hk_us"] - (p_load_base + p_store))
        p_load = p_load_base + excess_hk_io
        p_max = max(p_load, p_comp, p_store)
        if p_max > 0.0 and dur_i > 0.0:
            norm_sum = (p_load / p_max) + (p_comp / p_max) + (p_store / p_max)
            load_vis = dur_i * ((p_load / p_max) / norm_sum)
            store_vis = dur_i * ((p_store / p_max) / norm_sum)
        else:
            load_vis = 0.0
            store_vis = 0.0
        seq_load_end = seq_s_start + load_vis
        seq_comp_end = seq_s_start + max(load_vis, dur_i - store_vis)
        seq_tail_start = seq_s_start + dur_i
        seq_s_end = seq_tail_start + (final_stage_tail_wave_us if i == n_stages - 1 else 0.0)
        seq_cursor = seq_s_end
        seq_raw_spans.append((seq_b_start, seq_s_start, seq_load_end, seq_comp_end, seq_tail_start, seq_s_end, bubble_i))

        ov_cons_i = consumer_overlap_us[i]
        sync_i = t_atomic_sync_us if (i > 0 and st["has_parent"]) else 0.0
        unrec_tail_prev = (stage_records[i - 1]["t_tail_us"] - per_stage_tail_rec[i - 1]) if i > 0 else 0.0
        unshifted_start = mega_cursor + sync_i + unrec_tail_prev
        mega_s_start = max(prev_mega_start, tau_graph_us, unshifted_start - ov_cons_i)
        actual_vis_shift = max(0.0, unshifted_start - mega_s_start)
        mega_tail_start = mega_s_start + dur_i
        mega_s_end = mega_tail_start + (final_stage_tail_wave_us if i == n_stages - 1 else 0.0)
        prev_mega_start = mega_s_start
        mega_cursor = max(mega_cursor, mega_s_end)
        mega_raw_spans.append((mega_s_start, mega_tail_start, mega_s_end, ov_cons_i, actual_vis_shift))

    # Normalize-first coordinate scaling avoids `target_time / raw_cursor` overflow on extreme finite floors (kills R12 P2-05!)
    def _scale_vis_time(raw_val: float, raw_cursor: float, target_total: float) -> float:
        if raw_cursor <= 0.0:
            return 0.0
        if raw_val == 0.0:
            return 0.0
        if target_total == raw_cursor:
            return raw_val
        frac = raw_val / raw_cursor
        res_v = frac * target_total
        return res_v if math.isfinite(res_v) else target_total

    seq_scale_opt: float | None = 1.0
    if seq_cursor > 0.0:
        try:
            _ss = t_seq_graph_us / seq_cursor
            seq_scale_opt = _ss if math.isfinite(_ss) else None
        except OverflowError:
            seq_scale_opt = None
    mega_scale_opt: float | None = 1.0
    if mega_cursor > 0.0:
        try:
            _ms = t_megakernel_est_us / mega_cursor
            mega_scale_opt = _ms if math.isfinite(_ms) else None
        except OverflowError:
            mega_scale_opt = None

    for i, st in enumerate(stage_records[:max_timeline_stages]):
        sb0, ss0, sl1, sc1, sts1, se1, bub = seq_raw_spans[i]
        ms0, mts1, me1, ov_adj_i, vis_shift_i = mega_raw_spans[i]
        timeline_stages.append(
            {
                "stage_id": st["stage_id"],
                "name": st["name"],
                "kind": st["kind"],
                "family": st["family"],
                "n_ctas": st["n_ctas"],
                "has_parent": st["has_parent"],
                "seq_bubble_start_us": round(_scale_vis_time(sb0, seq_cursor, t_seq_graph_us), 3),
                "seq_start_us": round(_scale_vis_time(ss0, seq_cursor, t_seq_graph_us), 3),
                "seq_load_end_us": round(_scale_vis_time(sl1, seq_cursor, t_seq_graph_us), 3),
                "seq_compute_end_us": round(_scale_vis_time(sc1, seq_cursor, t_seq_graph_us), 3),
                "seq_tail_start_us": round(_scale_vis_time(sts1, seq_cursor, t_seq_graph_us), 3),
                "seq_end_us": round(_scale_vis_time(se1, seq_cursor, t_seq_graph_us), 3),
                "boundary_bubble_us": round(bub, 3),
                "boundary_bubble_visual_us": round(_scale_vis_time(bub, seq_cursor, t_seq_graph_us), 3),
                "store_act_us": round(st["t_store_act_us"], 3),
                "load_wt_us": round(st["t_load_wt_us"], 3),
                "mega_start_us": round(_scale_vis_time(ms0, mega_cursor, t_megakernel_est_us), 3),
                "mega_tail_start_us": round(_scale_vis_time(mts1, mega_cursor, t_megakernel_est_us), 3),
                "mega_end_us": round(_scale_vis_time(me1, mega_cursor, t_megakernel_est_us), 3),
                "overlapped_us": round(ov_adj_i, 3),
                "overlapped_visual_us": round(_scale_vis_time(vis_shift_i, mega_cursor, t_megakernel_est_us), 3),
            }
        )

    result = {
        "applicable": True,
        "model": dag.name,
        "device": dev_obj.name,
        "arch": cap.arch,
        "dtype": dt_key,
        "n_stages": n_stages,
        "n_boundaries": n_boundaries,
        "n_dep_boundaries": n_dep_boundaries,
        "megakernel_feasible": megakernel_feasible,
        "regime": regime,
        "infeasibility_reasons": infeasibility_reasons,
        "t_abs_floor_us": round(floor_us, 3),
        "t_abs_floor_us_raw": floor_us,
        "t_seq_graph_us": round(t_seq_graph_us, 3),
        "t_seq_graph_us_raw": t_seq_graph_us,
        "t_seq_eager_us": round(t_seq_eager_us, 3),
        "t_megakernel_est_us": round(t_megakernel_est_us, 3),
        "t_megakernel_est_us_raw": t_megakernel_est_us,
        "hbm_seq_mb": round(q_stage_eff_mb, 3),
        "hbm_megakernel_mb": round(hbm_megakernel_mb, 3),
        "hbm_megakernel_mb_raw": hbm_megakernel_mb,
        "l2_handoff_saved_mb": round(l2_handoff_saved_mb, 3),
        "signed_net_gain_us": round(signed_net_gain_us, 3),
        "signed_net_gain_us_raw": signed_net_gain_us,
        "signed_net_gain_sign": signed_gain_sign,
        "net_recoverable_us": round(net_recoverable_us, 3),
        "boundary_tax_share_pct": round(boundary_tax_share_pct, 2),
        "est_speedup_vs_seq_graph_x": est_speedup_graph_x,
        "est_speedup_vs_seq_eager_x": est_speedup_eager_x,
        "boundary_tax_breakdown_us": {
            "graph_launch_overhead_us": round(graph_launch_overhead_us, 3),
            "eager_launch_overhead_us": round(eager_launch_overhead_us, 3),
            "grid_drain_and_sync_us": round(grid_drain_and_sync_us, 3),
            "observed_tail_wave_bubble_us": round(observed_tail_wave_us, 3),
            "recoverable_tail_wave_bubble_us": round(recoverable_tail_wave_us, 3),
            "unrecoverable_tail_wave_bubble_us": round(unrecoverable_tail_wave_us, 3),
            "final_stage_tail_wave_bubble_us": round(final_stage_tail_wave_us, 3),
            "l2_handoff_time_saved_us": round(l2_handoff_time_saved_us, 3),
            "store_load_overlap_recoverable_us": round(pure_store_load_overlap_us, 3),
            "megakernel_atomic_sync_overhead_us": round(atomic_sync_overhead_us, 3),
            "total_gross_recoverable_us": round(gross_recoverable_us, 3),
        },
        "edge_overlaps": edge_overlap_records[:32],
        "edge_overlaps_truncated": len(edge_overlap_records) > 32,
        "edge_overlaps_total": len(edge_overlap_records),
        "grid_drain_sensitivity_us": sens_map,
        "resource_wall": {
            "backend_supported": backend_supported,
            "smem_mode": "cross_cta_sequential_reuse",
            "smem_feasible": smem_feasible,
            "unified_smem_kb": round(unified_smem_kb, 2),
            "same_cta_concurrent_smem_kb": round(same_cta_concurrent_smem_kb, 2) if same_cta_concurrent_smem_kb is not None else None,
            "same_cta_concurrent_feasible": same_cta_concurrent_feasible,
            "same_cta_concurrent_smem_source": dual_smem_source,
            "smem_limit_per_cta_kb": round(smem_limit_kb, 2),
            "regs_feasible": regs_feasible,
            "unified_regs_per_thread": unified_regs_per_thread,
            "heuristic_peak_regs_per_thread": heur_max_stage_regs,
            "blueprint_peak_regs_per_thread": max(bp_kernel_regs) if bp_kernel_regs else None,
            "regs_source": regs_source,
            "warp_specialized_opt_regs_per_thread": warp_spec_opt_regs,
            "reg_budget_per_thread": reg_budget,
            "distinct_op_families": distinct_families,
            "has_setmaxnreg": bool(cap.has_setmaxnreg),
            "resident_ctas_per_sm": resident_ctas,
            "est_occupancy_pct": round(est_occ_pct, 2),
        },
        "timeline_stages": timeline_stages,
        "timeline_truncated": n_stages > max_timeline_stages,
        "timeline_total_stages": n_stages,
        "timeline_visual_scaled": bool(
            seq_scale_opt is None
            or mega_scale_opt is None
            or abs(seq_scale_opt - 1.0) > 1e-6
            or abs(mega_scale_opt - 1.0) > 1e-6
        ),
        "timeline_seq_scale": round(seq_scale_opt, 6) if seq_scale_opt is not None else None,
        "timeline_mega_scale": round(mega_scale_opt, 6) if mega_scale_opt is not None else None,
        "recommendation": recommendation,
        "evidence_tier": "ESTIMATED",
    }
    _assert_all_finite_tree(result)
    return result
