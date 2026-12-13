"""
fusion_blueprint -- Zero-GPU Roofline-guided Kernel Fusion Partitioner & Blueprint Generator.

Synthesizes heuristic multi-kernel GPU execution blueprints from traceable PyTorch `nn.Module`
graphs on zero-VRAM `meta` tensors, combining:
  1. Convex Quotients & Tile-Graph Min-Cut Partitioning (Welder, OSDI 2023): guarantees an
     acyclic contracted kernel DAG and prefers cuts at small intermediate tensors (e.g. coarse
     downsampled tensors that fit within single-tensor L2 capacity estimates).
  2. 2D SRAM Halo-Tiled Stencil & Recurrent Loop Fusion (PolyMage ASPLOS 2015, ConvFusion,
     DeFiNES arXiv:2212.05344): computes DAG longest-path receptive-field halo expansion
     (accounting for stride and dilation) vs. per-SM SMEM opt-in limits and register pressure.
  3. Online-Softmax FlashAttention & FlashDecoding Synthesis (Dao et al., FlashAttention-2/3):
     detects unfused `Q @ K^T -> (scale/mask/bias/softcap) -> Softmax(dim=-1) -> @ V` subgraphs
     and native SDPA ops, solves `(B_r, B_c)` SRAM tiles, Split-KV wave balancing with explicit
     LSE reduction kernels for inference decode (`N_q <= 16`), and GQA head-group K/V reuse.
  4. Inference-Time Local Recomputation (Checkmate, MLSys 2020) & Pure Eval-Invariant Subgraph
     Hoisting (`Cached 2D FFT` / static filter transforms under `eval, no_grad`).
  5. PipeLink-style SM Resource Contracts (arXiv:2610.37200) + Sanitized Mermaid Flowchart +
     D2K-Bench L1/L2/L3 Coding-Agent Prompt Spec (arXiv:2610.03226).

Note: Kernel fusion schedules and register/occupancy estimates are analytical heuristics
distinct from Proofline's Z3/Lean 4 idealized-model lower-bound certificates.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import torch.nn as nn

from .autodiff_bounds import (
    ComputeDAG,
    OpNode,
    _hong_kung_gemm_io,
    _hong_kung_sdpa_io,
    dag_from_torch_module,
)
from .custom_ops import _windowed_valid_pairs
from .devices import GPU, GPU_PRESETS, dtype_bytes, parse_device_spec


_RESAMPLE_UP_NAMES = (
    "upsample_bilinear2d",
    "upsample_nearest2d",
    "upsample_bicubic2d",
    "upsample_linear1d",
    "upsample_trilinear3d",
    "interpolate",
)
_POOL_NAMES = (
    "avg_pool2d",
    "max_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "avg_pool1d",
    "max_pool1d",
)
_FFT_TOKENS = ("fft", "rfft", "irfft", "ifft")
_GLOBAL_BARRIER_TOKENS = ("fft", "rfft", "irfft", "ifft", "adaptive_avg_pool", "adaptive_max_pool")
_NORM_TOKENS = ("layer_norm", "group_norm", "rms_norm", "batch_norm", "instance_norm")
_REDUCE_NAMES = {
    "sum", "mean", "amax", "amin", "prod", "var", "std", "var_mean", "std_mean",
    "norm", "linalg_vector_norm", "argmax", "argmin", "cumsum", "cumprod",
}

# Strict allowlist of pure, deterministic, side-effect-free ops safe for eval-time hoisting
# and on-the-fly recomputation. Never includes RNG / dropout / host-sync / in-place ops.
_PURE_EVAL_HOIST_OPS = {
    # Deterministic constant/grid constructors
    "ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye",
    "ones_like", "zeros_like", "full_like",
    # Pure casts, copies, padding, layout
    "to", "_to_copy", "type_as", "clone", "contiguous",
    "cat", "stack", "flip", "roll", "repeat", "repeat_interleave", "index_select",
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad1d", "replication_pad2d", "replication_pad3d",
    # Pure unary / binary / ternary math
    "abs", "neg", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "sqrt", "rsqrt", "reciprocal", "sin", "cos", "tan", "tanh", "sigmoid",
    "gelu", "silu", "relu", "leaky_relu", "erf", "square", "pow", "softplus",
    "clamp", "clamp_min", "clamp_max", "hardtanh",
    "add", "sub", "mul", "div", "true_divide", "floor_divide", "rsub",
    "lerp", "addcmul", "addcdiv", "maximum", "minimum", "where", "masked_fill",
    "eq", "ne", "lt", "le", "gt", "ge",
    "logical_and", "logical_or", "logical_not",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "conj_physical", "sgn", "polar", "angle", "atan2", "complex",
    # Pure deterministic linear / conv / FFT / reduce / norm
    "mm", "mv", "bmm", "addmm", "baddbmm", "matmul", "linear",
    "convolution", "conv1d", "conv2d", "conv3d",
    "sum", "mean", "amax", "amin", "prod", "softmax", "_softmax", "_safe_softmax", "_log_softmax",
    "native_layer_norm", "rms_norm", "linalg_vector_norm", "norm",
    "_fft_r2c", "_fft_c2r", "_fft_c2c",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft",
    "fft_fft2", "fft_ifft2", "fft_rfft2", "fft_irfft2",
    "fft_fftn", "fft_ifftn", "fft_rfftn", "fft_irfftn",
}
_IMPURE_OPS = {
    "rand", "randn", "rand_like", "randn_like", "randint", "randint_like", "randperm",
    "bernoulli", "normal", "uniform", "exponential", "geometric", "cauchy", "log_normal",
    "multinomial", "poisson", "dropout", "native_dropout", "_fused_dropout",
    "feature_dropout", "alpha_dropout", "_local_scalar_dense", "item",
    "nonzero", "nonzero_numpy", "empty", "empty_like", "empty_strided",
}


def _fmt_shape(shape: Sequence[int] | None) -> str:
    if not shape:
        return "[]"
    return "[" + ",".join(str(int(s)) for s in shape) + "]"


def _fmt_shape_mermaid(shape: Sequence[int] | None) -> str:
    if not shape:
        return "scalar"
    return "x".join(str(int(s)) for s in shape)


def _fmt_mb(nbytes: float) -> str:
    if not math.isfinite(nbytes) or nbytes < 0.0:
        nbytes = 0.0
    if nbytes >= 1e6:
        return f"{nbytes / 1e6:.2f} MB"
    if nbytes >= 1e3:
        return f"{nbytes / 1e3:.1f} KB"
    return f"{nbytes:.0f} B"


def _sanitize_mermaid_label(text: str) -> str:
    """Encode any label safely for Mermaid `["..."]` nodes and `|"..."|` edges while preserving Unicode."""
    s = str(text)
    s = s.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    for arrow in ("-.->", "-->", "==>", "->"):
        s = s.replace(arrow, " to ")
    s = s.replace('"', "'").replace("`", "'")
    s = s.replace("|", "/").replace(";", ",").replace("#", "_")
    for ch in ("[", "]", "(", ")", "{", "}", "<", ">"):
        s = s.replace(ch, " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s or "op"


def _max_warps_per_sm(device: GPU) -> int:
    """Architecture-specific maximum resident warps/wavefronts per SM/CU."""
    arch = str(device.arch).lower()
    if arch in ("sm80", "sm90", "sm100"):
        return 64
    if arch in ("sm75", "cdna3"):
        return 32
    if arch in ("sm86", "sm89", "sm120"):
        return 48
    return 48


def _causal_valid_pairs(n_q: int, n_kv: int, alignment: str = "top_left") -> int:
    """Exact number of unmasked (i, j) pairs under causal masking (`top_left` for PyTorch SDPA, `bottom_right` for FA 2.1+)."""
    if n_q <= 0 or n_kv <= 0:
        return 0
    m = min(int(n_q), int(n_kv))
    if alignment == "bottom_right":
        return m * (m + 1) // 2 + max(0, int(n_kv) - int(n_q)) * int(n_q)
    return m * (m + 1) // 2 + max(0, int(n_q) - int(n_kv)) * int(n_kv)


def _ensure_all_finite(obj: Any) -> Any:
    """Recursively verify/normalize all floats in the blueprint dict are strictly finite."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite numeric value in blueprint output: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {k: _ensure_all_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_all_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_ensure_all_finite(v) for v in obj)
    return obj


def _validate_device_and_params(
    device: GPU,
    dtype: str,
    max_regs_per_thread: Any,
    max_halo_overhead_pct: Any,
    max_halo_radius: Any,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Validate blueprint configuration & hardware metrics; raise ValueError on invalid inputs."""
    if isinstance(max_regs_per_thread, bool) or not isinstance(max_regs_per_thread, int) or max_regs_per_thread <= 0:
        raise ValueError(f"max_regs_per_thread must be a positive integer, got {max_regs_per_thread!r}")
    if (
        isinstance(max_halo_overhead_pct, bool)
        or not isinstance(max_halo_overhead_pct, (int, float))
        or not math.isfinite(float(max_halo_overhead_pct))
        or float(max_halo_overhead_pct) < 0.0
    ):
        raise ValueError(f"max_halo_overhead_pct must be a finite number >= 0, got {max_halo_overhead_pct!r}")
    if max_halo_radius is not None:
        if isinstance(max_halo_radius, bool) or not isinstance(max_halo_radius, int) or max_halo_radius < 0:
            raise ValueError(f"max_halo_radius must be an integer >= 0, got {max_halo_radius!r}")

    b_elem = float(dtype_bytes(dtype))
    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    l2_b = float(device.l2_bytes)
    smem_kb = float(device.smem_per_sm_kb)
    regfile_kb = float(device.regfile_per_sm_kb)
    sm_count = int(device.sm_count)

    for label, val in (
        ("dtype_bytes", b_elem),
        ("peak_flops(dtype)", f_tc),
        ("peak_flops(fp32)", f_alu),
        ("sfu_flops", f_sfu),
        ("BW", bw),
        ("smem_per_sm_kb", smem_kb),
        ("regfile_per_sm_kb", regfile_kb),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid device metric {label}={val!r} on device {device.name!r} (must be finite and > 0)")
    for label, val in (("tau_graph", tau_g), ("eager_tau", tau_e), ("l2_bytes", l2_b)):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid device metric {label}={val!r} on device {device.name!r} (must be finite and >= 0)")
    if sm_count <= 0:
        raise ValueError(f"Invalid device sm_count={sm_count!r} on device {device.name!r} (must be > 0)")

    return b_elem, f_tc, f_alu, f_sfu, bw, tau_g, tau_e, l2_b, smem_kb


@dataclass
class KernelContract:
    """PipeLink-inspired per-kernel SM resource, tile, and dataflow contract."""

    kernel_id: str
    title: str
    backend: str  # "cublas" | "triton_sram_2d_tile" | "flash_attention" | "triton_global_fft" | "triton_global_barrier" | "triton_fused"
    op_ids: list[int]
    op_names: list[str]
    inputs: list[str]
    outputs: list[str]
    on_the_fly_recompute: list[str] = field(default_factory=list)
    tile_config: dict[str, Any] = field(default_factory=dict)
    est_smem_kb: float = 0.0
    smem_limit_kb: float = 128.0
    est_regs_per_thread: int = 32
    est_occupancy_pct: float = 50.0
    register_spill_risk: str = "low"  # "low" | "medium" | "high"
    infeasible: bool = False
    hbm_bytes_unfused: float = 0.0
    hbm_bytes_fused: float = 0.0
    W_GFLOP: float = 0.0
    T_unfused_us: float = 0.0
    T_fused_us: float = 0.0
    notes: list[str] = field(default_factory=list)
    fp_error_bound: dict[str, Any] = field(default_factory=dict)


def _extract_contract_reduction_len(knodes: list[OpNode]) -> int | None:
    """Extract actual reduction length `K` from traced OpNode attributes/shapes (exact axis extents, no placeholder!)."""
    for nd in knodes:
        nm = nd.name.lower()
        attrs = nd.attrs or {}
        in_shapes = attrs.get("in_shapes") or []
        if "conv" in nm:
            if attrs.get("c_in") and attrs.get("kh") and attrs.get("kw"):
                groups = max(1, int(attrs.get("groups", 1) or 1))
                c_in_g = max(1, int(attrs["c_in"]) // groups)
                k_conv = c_in_g * int(attrs["kh"]) * int(attrs["kw"])
                if k_conv > 0:
                    return k_conv
            # Fallback to weight tensor shape `(C_out, C_in/groups, kH, kW)`
            if len(in_shapes) >= 2 and isinstance(in_shapes[1], (list, tuple)) and len(in_shapes[1]) >= 3:
                k_w = 1
                for dim in in_shapes[1][1:]:
                    if isinstance(dim, int) and dim > 0:
                        k_w *= dim
                    else:
                        k_w = 0
                        break
                if k_w > 0:
                    return k_w
        if any(tok in nm for tok in ("addmm", "mm", "bmm", "matmul", "linear")):
            k_attr = attrs.get("k")
            if isinstance(k_attr, int) and k_attr > 0:
                return int(k_attr)
            if "addmm" in nm and len(in_shapes) >= 2 and isinstance(in_shapes[1], (list, tuple)) and in_shapes[1]:
                if isinstance(in_shapes[1][-1], int) and in_shapes[1][-1] > 0:
                    return int(in_shapes[1][-1])
            elif in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                if isinstance(in_shapes[0][-1], int) and in_shapes[0][-1] > 0:
                    return int(in_shapes[0][-1])
        if "softmax" in nm:
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                sm_ax = int(attrs.get("softmax_axis", -1))
                norm_ax = sm_ax if sm_ax >= 0 else len(sh0) + sm_ax
                if 0 <= norm_ax < len(sh0) and isinstance(sh0[norm_ax], int) and sh0[norm_ax] > 0:
                    return int(sh0[norm_ax])
        if "layer_norm" in nm or "rms_norm" in nm:
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                nsh_len = max(1, int(attrs.get("normalized_shape_len", 1)))
                if nsh_len <= len(sh0):
                    prod_k = 1
                    for d in sh0[-nsh_len:]:
                        if isinstance(d, int) and d > 0:
                            prod_k *= int(d)
                        else:
                            prod_k = 0
                            break
                    if prod_k > 0:
                        return prod_k
        if nm in _REDUCE_NAMES or nd.kind == "reduce":
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                r_dims = attrs.get("reduce_dims")
                if r_dims is None or len(r_dims) == 0:
                    axes = list(range(len(sh0)))
                else:
                    axes = sorted({
                        (int(d) if int(d) >= 0 else len(sh0) + int(d))
                        for d in r_dims
                        if isinstance(d, int)
                    })
                    axes = [ax for ax in axes if 0 <= ax < len(sh0)]
                if axes:
                    prod_k = 1
                    for ax in axes:
                        if isinstance(sh0[ax], int) and sh0[ax] > 0:
                            prod_k *= int(sh0[ax])
                        else:
                            prod_k = 0
                            break
                    if prod_k > 0:
                        return prod_k
    return None


def _attach_contract_fp_bound(
    kc: KernelContract,
    dtype: str,
    arch: str,
    *,
    knodes: list[OpNode] | None = None,
) -> None:
    """Attach TensorLean Section 4.4 inductive FP round-off bound summary using real contract dimensions & op semantics."""
    from .ptx_verify import _CANON_DTYPE, _FP_FORMAT_PARAMS, infer_fp_error_bound

    ops_low = [str(o).lower() for o in kc.op_names]
    tc = kc.tile_config or {}
    backend = str(kc.backend).lower()
    title_low = str(kc.title).lower()

    def _unavailable(reason: str) -> None:
        kc.fp_error_bound = {
            "status": "unavailable",
            "reason": reason,
            "dtype": str(dtype),
        }

    dt_key = str(dtype).lower().strip()
    if dt_key not in _CANON_DTYPE:
        _unavailable(f"unrecognized or non-FP dtype {dtype!r}")
        return
    safe_dt = _CANON_DTYPE[dt_key]

    head_dim: int | None = None
    approx_exp = False
    score_scale: float | None = None
    op_dag_override: list[dict[str, Any]] | None = None
    kind_override_label: str | None = None

    if backend == "flash_attention":
        raw_dqk = tc.get("d_qk")
        raw_nkv = tc.get("n_kv")
        if not isinstance(raw_dqk, int) or raw_dqk <= 0 or not isinstance(raw_nkv, int) or raw_nkv <= 0:
            _unavailable("flash_attention contract lacks positive d_qk and n_kv dimensions")
            return
        if tc.get("softcap") is not None or float(tc.get("dropout_p", 0.0) or 0.0) > 0.0 or tc.get("score_ops"):
            _unavailable("flash_attention contract uses softcap/dropout/custom score modifiers not covered by standard SDPA template")
            return
        head_dim = int(raw_dqk)
        full_nkv = int(raw_nkv)
        split_kv = max(1, int(tc.get("split_kv", 1) or 1))
        raw_scale = tc.get("scale")
        if raw_scale is not None:
            score_scale = float(raw_scale)
        approx_exp = str(arch).lower() in ("sm80", "sm86", "sm89", "sm90", "sm100", "sm120")

        if split_kv > 1:
            # FlashDecoding Split-KV kernel writes BOTH `O_part` (fp32) and `LSE` (fp32) over per-split length!
            per_split_nkv = max(1, math.ceil(full_nkv / split_kv))
            has_mask = bool(tc.get("has_attn_mask", False))
            has_causal_empty = False
            if bool(tc.get("is_causal", False)):
                align_c = str(tc.get("causal_alignment", "top_left")).lower()
                nq_c = int(tc.get("n_q", 1) or 1)
                last_split_start = (split_kv - 1) * per_split_nkv
                if align_c == "top_left":
                    has_causal_empty = last_split_start > 0
                else:
                    has_causal_empty = last_split_start > max(0, full_nkv - nq_c)
            has_empty_split = has_mask or has_causal_empty
            o_part_bnd = infer_fp_error_bound(
                "flash_attention",
                dtype=safe_dt,
                accum_dtype="fp32",
                reduction_len=per_split_nkv,
                head_dim=head_dim,
                input_bound=6.0,
                approx_exp=approx_exp,
                atomic_writers=1,
                score_scale=score_scale,
            )
            eff_sc = abs(score_scale) if score_scale is not None else (1.0 / math.sqrt(float(head_dim)))
            s_mag = float(head_dim) * 36.0 * eff_sc
            u_f32 = float(_FP_FORMAT_PARAMS["fp32"]["u"])
            score_trace = next((s for s in o_part_bnd.get("trace", []) if s.get("step") == "score_scale"), None)
            if score_trace and score_trace.get("atol") is not None and score_trace.get("rtol") is not None:
                ds_lse = float(score_trace["atol"]) + float(score_trace["rtol"]) * s_mag
            else:
                ds_lse = (float(head_dim) * u_f32) * s_mag
            # Arbitrary `attn_mask` OR causal masking with empty splits can mask ALL keys in a split (LSE = -inf)! (#73 #5, #83 #9)
            lse_domain_issue: str | None = None
            if has_empty_split:
                lse_lo = None
                lse_hi = None
                lse_atol = None
                lse_rtol = None
                lse_max_err = None
                lse_valid = False
                lse_domain_issue = (
                    "arbitrary attn_mask may mask all keys in a split (empty-split LSE = -inf)"
                    if has_mask
                    else "causal mask leaves one or more KV splits empty for query rows (empty-split LSE = -inf)"
                )
            else:
                # LogSumExp is 1-Lipschitz in L_inf wrt scores, plus FP32 exp/sum/log rounding
                lse_lo = -s_mag
                lse_hi = s_mag + math.log(float(per_split_nkv))
                lse_atol = ds_lse + float(per_split_nkv + (4 if approx_exp else 2)) * u_f32
                lse_rtol = 2.0 * u_f32
                lse_max_err = lse_atol + lse_rtol * max(abs(lse_lo), abs(lse_hi))
                lse_valid = bool(o_part_bnd["domain_valid"] and math.isfinite(lse_hi) and math.isfinite(lse_max_err) and lse_hi <= float(_FP_FORMAT_PARAMS["fp32"]["max_val"]))
            o_lo = o_part_bnd["lo"] if not has_empty_split else None
            o_hi = o_part_bnd["hi"] if not has_empty_split else None
            o_valid = bool(o_part_bnd["domain_valid"] and not has_empty_split)
            agg_lo = min(o_lo, lse_lo) if (o_valid and o_lo is not None and lse_valid and lse_lo is not None) else None
            agg_hi = max(o_hi, lse_hi) if (o_valid and o_hi is not None and lse_valid and lse_hi is not None) else None
            agg_atol = max(float(o_part_bnd["atol"]), lse_atol) if (o_valid and o_part_bnd["atol"] is not None and lse_valid and lse_atol is not None) else None
            agg_rtol = max(float(o_part_bnd["rtol"]), lse_rtol) if (o_valid and o_part_bnd["rtol"] is not None and lse_valid and lse_rtol is not None) else None
            agg_max_err = max(float(o_part_bnd["max_total_error"]), lse_max_err) if (o_valid and o_part_bnd["max_total_error"] is not None and lse_valid and lse_max_err is not None) else None
            kc.fp_error_bound = {
                "status": "available" if (o_valid and lse_valid) else "unavailable",
                "kind": "flash_decoding_split_kv",
                "dtype": safe_dt,
                "output_dtype": "fp32",
                "accum_dtype": "fp32",
                "reduction_len": per_split_nkv,
                "full_n_kv": full_nkv,
                "split_kv": split_kv,
                "head_dim": head_dim,
                "score_scale": eff_sc,
                "has_attn_mask": has_mask,
                "is_causal": bool(tc.get("is_causal", False)),
                "input_bound": 6.0,
                "approx_exp": approx_exp,
                "domain_valid": bool(o_valid and lse_valid),
                "may_overflow": bool(o_part_bnd["may_overflow"] or (not has_empty_split and not lse_valid)),
                "domain_issue": lse_domain_issue or o_part_bnd.get("domain_issue"),
                "lo": agg_lo,
                "hi": agg_hi,
                "atol": agg_atol,
                "rtol": agg_rtol,
                "max_total_error": agg_max_err,
                "permutation_invariant": False,
                "outputs": {
                    "O_part": {
                        "dtype": "fp32",
                        "reduction_len": per_split_nkv,
                        "lo": o_lo,
                        "hi": o_hi,
                        "atol": o_part_bnd["atol"] if o_valid else None,
                        "rtol": o_part_bnd["rtol"] if o_valid else None,
                        "max_total_error": o_part_bnd["max_total_error"] if o_valid else None,
                        "domain_valid": o_valid,
                        "domain_issue": lse_domain_issue if has_empty_split else o_part_bnd.get("domain_issue"),
                    },
                    "LSE": {
                        "dtype": "fp32",
                        "reduction_len": per_split_nkv,
                        "lo": lse_lo if lse_valid else None,
                        "hi": lse_hi if lse_valid else None,
                        "atol": lse_atol if lse_valid else None,
                        "rtol": lse_rtol if lse_valid else None,
                        "max_total_error": lse_max_err if lse_valid else None,
                        "domain_valid": lse_valid,
                        "domain_issue": lse_domain_issue,
                    },
                },
            }
            return

        kind = "flash_attention"
        red_len = full_nkv
    elif "lse reduce" in title_low or "flash_decoding_lse_reduce" in ops_low:
        # FlashDecoding split-KV LSE merge outputs weighted O in [-input_bound, input_bound], NOT a [0, 1] probability!
        raw_skv = tc.get("split_kv")
        if not isinstance(raw_skv, int) or raw_skv <= 0:
            _unavailable("lse_reduce contract lacks positive split_kv count")
            return
        if bool(tc.get("has_attn_mask", False)):
            _unavailable("FlashDecoding LSE merge receives split-KV LSE inputs that may be -inf under arbitrary attn_mask")
            return
        if bool(tc.get("is_causal", False)) and raw_skv > 1:
            nkv_r = int(tc.get("n_kv", raw_skv) or raw_skv)
            per_sp_r = max(1, math.ceil(nkv_r / raw_skv))
            align_r = str(tc.get("causal_alignment", "top_left")).lower()
            nq_r = int(tc.get("n_q", 1) or 1)
            last_sp_r = (raw_skv - 1) * per_sp_r
            causal_empty_r = (last_sp_r > 0) if align_r == "top_left" else (last_sp_r > max(0, nkv_r - nq_r))
            if causal_empty_r:
                _unavailable("FlashDecoding LSE merge receives split-KV LSE inputs that are -inf on causally empty splits")
                return
        kind = "lse_reduce"
        red_len = int(raw_skv)
    elif backend == "triton_global_fft":
        _unavailable("FFT round-off is not modeled by scalar reduction templates")
        return
    elif backend == "cublas":
        # Check `addmm`/`baddbmm`: reject non-unit `alpha`/`beta` scaling, and include the `[-6, 6]` bias addend when unit! (#84 #11)
        has_addmm = False
        if knodes:
            for nd_c in knodes:
                if nd_c.name.lower() in ("addmm", "baddbmm"):
                    has_addmm = True
                    at_c = nd_c.attrs or {}
                    ka_c = at_c.get("kw_alpha")
                    kb_c = at_c.get("kw_beta")
                    if (ka_c is not None and float(ka_c) != 1.0) or (kb_c is not None and float(kb_c) != 1.0):
                        _unavailable(f"{nd_c.name} uses non-unit scaling (alpha={ka_c}, beta={kb_c}) not covered by unscaled GEMM template")
                        return
        kind = "conv2d" if any("conv" in o for o in ops_low) else "gemm"
        raw_k = tc.get("K")
        if not isinstance(raw_k, int) or raw_k <= 0:
            _unavailable(f"{kind} contract lacks exact reduction length K")
            return
        red_len = int(raw_k)
        if has_addmm and kind == "gemm":
            gemm_acc = infer_fp_error_bound(
                "gemm",
                dtype="fp32",
                accum_dtype="fp32",
                reduction_len=red_len,
                input_bound=6.0,
                approx_exp=False,
                atomic_writers=1,
            )
            if not gemm_acc.get("domain_valid") or gemm_acc.get("may_overflow") or gemm_acc.get("lo") is None:
                _unavailable(f"addmm GEMM core invalid/overflow: {gemm_acc.get('domain_issue')}")
                return
            add_ops: list[dict[str, Any]] = [
                {
                    "op": "input",
                    "name": "gemm_acc",
                    "lo": float(gemm_acc["lo"]),
                    "hi": float(gemm_acc["hi"]),
                    "atol": float(gemm_acc["atol"]),
                    "rtol": float(gemm_acc["rtol"]),
                    "dtype": "fp32",
                },
                {"op": "input", "name": "bias", "lo": -6.0, "hi": 6.0, "dtype": safe_dt},
                {"op": "add", "name": "sum_out", "args": ["gemm_acc", "bias"], "dtype": "fp32"},
            ]
            if safe_dt != "fp32":
                add_ops.append({"op": "cvt", "name": "out", "args": ["sum_out"], "dtype": safe_dt})
            bnd_am = infer_fp_error_bound(
                add_ops,
                dtype=safe_dt,
                accum_dtype="fp32",
                reduction_len=red_len,
                input_bound=6.0,
                approx_exp=False,
                atomic_writers=1,
            )
            ok_am = bool(bnd_am["domain_valid"]) and not bool(bnd_am["may_overflow"])
            kc.fp_error_bound = {
                "status": "available" if ok_am else "unavailable",
                "kind": "addmm",
                "dtype": bnd_am["dtype"],
                "accum_dtype": bnd_am["accum_dtype"],
                "reduction_len": red_len,
                "head_dim": None,
                "score_scale": None,
                "input_bound": 6.0,
                "approx_exp": False,
                "domain_valid": bnd_am["domain_valid"],
                "may_overflow": bnd_am["may_overflow"],
                "domain_issue": bnd_am.get("domain_issue"),
                "lo": bnd_am["lo"],
                "hi": bnd_am["hi"],
                "atol": bnd_am["atol"],
                "rtol": bnd_am["rtol"],
                "max_total_error": bnd_am["max_total_error"],
                "permutation_invariant": bnd_am["permutation_invariant"],
            }
            return
    elif backend == "triton_sram_2d_tile":
        has_red_or_norm = any(
            ("norm" in o or "softmax" in o or o in _REDUCE_NAMES) for o in ops_low
        )
        has_conv = any("conv" in o for o in ops_low)
        has_upsample = any(any(tok in o for tok in _RESAMPLE_UP_NAMES) for o in ops_low)
        if has_red_or_norm and (has_upsample or has_conv or len(ops_low) > 1):
            _unavailable(f"mixed spatial-tile + reduction/norm contract {kc.op_names} requires composite per-op FP model")
            return
        if has_conv and len(ops_low) == 1:
            kind = "conv2d"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("conv2d tile contract lacks exact channel*kernel reduction_len")
                return
            red_len = int(raw_r)
        else:
            _unavailable(f"spatial 2D-tile contract {kc.op_names} is not covered by a single-op scalar template")
            return
    else:
        # Never fabricate a 1-FMA [-42, 42] bound for arbitrary nonlinearities, scaled ops (`x*1000`), or multi-op chains!
        if len(ops_low) != 1:
            _unavailable(f"fused multi-op contract {kc.op_names} requires per-op DAG lowering")
            return
        op0 = ops_low[0]
        nd0 = knodes[0] if (knodes and len(knodes) >= 1) else None
        s_args = list(nd0.attrs.get("scalar_args") or ()) if nd0 is not None else []
        num_scalars = [float(a) for a in s_args if isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(float(a))]

        if "layer_norm" in op0 or "rms_norm" in op0:
            kind = "layernorm"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("layernorm contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif "softmax" in op0:
            kind = "online_softmax"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("softmax contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif op0 in ("sum", "mean", "amax", "amin"):
            kind = "reduction"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("reduction contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif op0 == "exp":
            op_dag_override = [
                {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                {"op": "exp", "name": "y", "args": ["x"], "dtype": "fp32"},
                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
            ]
            kind_override_label = "exp"
            kind = "op_dag"
            red_len = 1
        elif op0 in ("mul", "add", "sub", "rsub", "div", "true_divide", "maximum", "minimum"):
            attrs0 = (nd0.attrs or {}) if nd0 is not None else {}
            rm0 = attrs0.get("rounding_mode")
            kw_alpha = attrs0.get("kw_alpha")
            n_t_in = attrs0.get("n_tensor_inputs")
            pos_sval = attrs0.get("pos_scalar_val")
            pos_sidx = attrs0.get("pos_scalar_idx")
            ct_pos = attrs0.get("const_tensor_pos")
            ct_val = attrs0.get("const_tensor_val")

            # Reject integer/floor/trunc div rounding modes and unexpected keyword modifiers! (#72 #5)
            if rm0 is not None:
                _unavailable(f"operator '{op0}' with rounding_mode={rm0!r} is not modeled by IEEE float division")
                return
            if kw_alpha is not None and op0 not in ("add", "sub", "rsub"):
                _unavailable(f"operator '{op0}' with alpha={kw_alpha!r} is not modeled")
                return
            if kw_alpha is not None and (not isinstance(kw_alpha, (int, float)) or not math.isfinite(float(kw_alpha))):
                _unavailable(f"operator '{op0}' has non-finite alpha={kw_alpha!r}")
                return
            if pos_sval is not None and not math.isfinite(float(pos_sval)):
                _unavailable(f"operator '{op0}' has non-finite scalar operand {pos_sval!r}")
                return

            dag_op = "div" if op0 == "true_divide" else ("sub" if op0 == "rsub" else (op0[:3] if op0 in ("maximum", "minimum") else op0))
            if n_t_in == 2:
                # Two-tensor op: model `alpha` explicitly (`x +/- alpha * w`) and constant 0-dim tensors accurately! (#72 #5)
                if ct_pos in (0, 1) and ct_val is not None and math.isfinite(float(ct_val)):
                    c_v = float(ct_val)
                    if ct_pos == 0:
                        if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                            op_dag_override = [
                                {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                                {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                                {"op": dag_op, "name": "y", "args": [c_v, "ax"], "dtype": "fp32"},
                                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                            ]
                        else:
                            op_dag_override = [
                                {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                                {"op": dag_op, "name": "y", "args": [c_v, "x"], "dtype": "fp32"},
                                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                            ]
                    else:
                        c_eff = (c_v * float(kw_alpha)) if (op0 in ("add", "sub") and kw_alpha is not None) else c_v
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": dag_op, "name": "y", "args": ["x", c_eff], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                elif op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                    op_dag_override = [
                        {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "input", "name": "w", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "mul", "name": "w_scaled", "args": ["w", float(kw_alpha)], "dtype": "fp32"},
                        {"op": dag_op, "name": "y", "args": ["x", "w_scaled"], "dtype": "fp32"},
                        {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                    ]
                else:
                    op_dag_override = [
                        {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "input", "name": "w", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": dag_op, "name": "y", "args": ["x", "w"], "dtype": "fp32"},
                        {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                    ]
            elif n_t_in == 1 and pos_sval is not None:
                c_raw = float(pos_sval)
                if op0 == "rsub":
                    # `aten.rsub.Scalar(x, other, alpha=1)` computes `other - alpha * x`
                    if kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                            {"op": "sub", "name": "y", "args": [c_raw, "ax"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "sub", "name": "y", "args": [c_raw, "x"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                elif pos_sidx == 0:
                    if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                            {"op": dag_op, "name": "y", "args": [c_raw, "ax"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": dag_op, "name": "y", "args": [c_raw, "x"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                else:
                    # NEVER pre-multiply `c_raw * kw_alpha` in Python FP64: model ATen cast of `c_raw` to `safe_dt` FIRST! (#84 #10)
                    if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "cvt", "name": "s_cast", "args": [c_raw], "dtype": safe_dt},
                            {"op": "cvt", "name": "a_cast", "args": [float(kw_alpha)], "dtype": "fp32"},
                            {"op": "mul", "name": "s_scaled", "args": ["s_cast", "a_cast"], "dtype": "fp32"},
                            {"op": dag_op, "name": "y", "args": ["x", "s_scaled"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "cvt", "name": "s_cast", "args": [c_raw], "dtype": safe_dt},
                            {"op": dag_op, "name": "y", "args": ["x", "s_cast"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
            elif n_t_in is None and not num_scalars and kw_alpha is None:
                # Fallback only when OpNode lacks tensor-count metadata AND carries no scalar/alpha modifiers
                op_dag_override = [
                    {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                    {"op": "input", "name": "w", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                    {"op": dag_op, "name": "y", "args": ["x", "w"], "dtype": "fp32"},
                    {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                ]
            else:
                _unavailable(f"unresolved operand schema for '{op0}' (n_tensor_inputs={n_t_in!r})")
                return
            kind_override_label = op0
            kind = "op_dag"
            red_len = 1
        else:
            _unavailable(f"operator '{op0}' is not modeled by scalar reduction/arithmetic templates")
            return

    bnd = infer_fp_error_bound(
        op_dag_override if op_dag_override is not None else kind,
        dtype=safe_dt,
        accum_dtype="fp32",
        reduction_len=red_len,
        head_dim=head_dim,
        input_bound=6.0,
        approx_exp=approx_exp,
        atomic_writers=1,
        score_scale=score_scale,
    )
    kc.fp_error_bound = {
        "status": "available" if (bnd["domain_valid"] and not bnd["may_overflow"]) else "unavailable",
        "kind": kind_override_label or bnd["kind"],
        "dtype": bnd["dtype"],
        "accum_dtype": bnd["accum_dtype"],
        "reduction_len": bnd["reduction_len"],
        "head_dim": bnd.get("head_dim"),
        "score_scale": bnd.get("score_scale"),
        "input_bound": bnd["input_bound"],
        "approx_exp": bnd["approx_exp"],
        "domain_valid": bnd["domain_valid"],
        "may_overflow": bnd["may_overflow"],
        "domain_issue": bnd.get("domain_issue"),
        "lo": bnd["lo"],
        "hi": bnd["hi"],
        "atol": bnd["atol"],
        "rtol": bnd["rtol"],
        "max_total_error": bnd["max_total_error"],
        "permutation_invariant": bnd["permutation_invariant"],
    }
    if op_dag_override is not None:
        kc.fp_error_bound["op_dag"] = op_dag_override


# ---------------------------------------------------------------------------
# 1. Purity, Convexity & Quotient-DAG Acyclicity Helpers
# ---------------------------------------------------------------------------


def _is_pure_deterministic_op(n: OpNode) -> bool:
    nm = n.name.lower()
    if nm.endswith("_") or nm in _IMPURE_OPS:
        return False
    if n.attrs.get("is_inplace", False) or n.attrs.get("is_host_sync", False):
        return False
    return nm in _PURE_EVAL_HOIST_OPS


def _detect_eval_invariant_nodes(
    nodes: list[OpNode],
    *,
    exclude_trainable_params: bool = False,
) -> set[int]:
    """Identify pure, deterministic parameter/constant-only subgraphs hoistable once under `eval, no_grad`.

    When `exclude_trainable_params=True` (used for `eval_mode=True, include_backward=True` such as
    frozen-BN finetuning), any node touching a trainable parameter (`requires_grad_param=True`) or
    depending transitively on one is strictly excluded from eval hoisting.
    """
    inv: set[int] = set()
    by_id = {n.id: n for n in nodes}
    const_gen_names = {"ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye"}
    for n in nodes:
        if not _is_pure_deterministic_op(n):
            continue
        if exclude_trainable_params and (n.requires_grad_param or n.attrs.get("has_trainable_param", False)):
            continue
        if n.attrs.get("eval_param_only", False) and not n.attrs.get("has_external_input", False):
            inv.add(n.id)
            continue
        if not n.parents and not n.attrs.get("has_external_input", True) and n.name.lower() in const_gen_names:
            inv.add(n.id)
            continue
        if n.parents and not n.attrs.get("has_external_input", False) and all(p in inv for p in n.parents):
            inv.add(n.id)
    changed = True
    while changed:
        changed = False
        for nid in list(inv):
            nd = by_id[nid]
            if (
                not _is_pure_deterministic_op(nd)
                or (exclude_trainable_params and (nd.requires_grad_param or nd.attrs.get("has_trainable_param", False)))
                or nd.attrs.get("has_external_input", False)
                or any(p not in inv for p in nd.parents)
            ):
                inv.discard(nid)
                changed = True
    return inv


def _build_reachability_bitmasks(active_nodes: list[OpNode]) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Precompute exact ancestor and descendant bitmasks on `active_nodes` for O(|S|) convexity checks."""
    idx_of = {n.id: i for i, n in enumerate(active_nodes)}
    n_act = len(active_nodes)
    radj: list[list[int]] = [[] for _ in range(n_act)]
    adj: list[list[int]] = [[] for _ in range(n_act)]
    for i, nd in enumerate(active_nodes):
        for p in nd.parents:
            pi = idx_of.get(p)
            if pi is not None and pi != i:
                radj[i].append(pi)
                adj[pi].append(i)

    anc = [0] * n_act
    for i in range(n_act):
        m = 0
        for pi in radj[i]:
            m |= anc[pi] | (1 << pi)
        anc[i] = m

    desc = [0] * n_act
    for i in range(n_act - 1, -1, -1):
        m = 0
        for ci in adj[i]:
            m |= desc[ci] | (1 << ci)
        desc[i] = m

    anc_map = {active_nodes[i].id: anc[i] for i in range(n_act)}
    desc_map = {active_nodes[i].id: desc[i] for i in range(n_act)}
    return idx_of, anc_map, desc_map


def _make_convexity_checker(active_nodes: list[OpNode]) -> Callable[[Sequence[int]], bool]:
    idx_of, anc_map, desc_map = _build_reachability_bitmasks(active_nodes)

    def _is_convex(member_ids: Sequence[int]) -> bool:
        s_mask = 0
        d_mask = 0
        a_mask = 0
        for mid in member_ids:
            idx = idx_of.get(mid)
            if idx is None:
                continue
            s_mask |= 1 << idx
            d_mask |= desc_map[mid]
            a_mask |= anc_map[mid]
        return ((d_mask & a_mask) & (~s_mask)) == 0

    return _is_convex


def _quotient_toposort(
    groups: list[tuple[str, list[OpNode], dict[str, Any] | None]],
    active_nodes: list[OpNode],
) -> list[int] | None:
    """Return topological order of group indices (min-node-id tie-broken), or None if the quotient graph has a cycle."""
    n_g = len(groups)
    node_to_g: dict[int, int] = {}
    min_nid: list[int] = []
    for gi, (_gk, gnodes, _gm) in enumerate(groups):
        min_nid.append(min((nd.id for nd in gnodes), default=gi))
        for nd in gnodes:
            node_to_g[nd.id] = gi

    # Include any unplaced active nodes as temporary singletons when checking intermediate partitions
    next_g = n_g
    for nd in active_nodes:
        if nd.id not in node_to_g:
            node_to_g[nd.id] = next_g
            min_nid.append(nd.id)
            next_g += 1

    adj: list[set[int]] = [set() for _ in range(next_g)]
    indeg = [0] * next_g
    for nd in active_nodes:
        dst = node_to_g[nd.id]
        for p in nd.parents:
            src = node_to_g.get(p)
            if src is not None and src != dst and dst not in adj[src]:
                adj[src].add(dst)
                indeg[dst] += 1

    heap: list[tuple[int, int]] = [(min_nid[g], g) for g in range(next_g) if indeg[g] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (min_nid[v], v))

    if len(order) != next_g:
        return None
    return [g for g in order if g < n_g]


# ---------------------------------------------------------------------------
# 2. Manual Attention Detection & FlashAttention / FlashDecoding Solver
# ---------------------------------------------------------------------------


def _detect_manual_attention_groups(
    nodes: list[OpNode],
    b_elem: float,
    output_node_ids: set[int],
    is_convex: Callable[[Sequence[int]], bool],
    by_id_all: dict[int, OpNode],
) -> list[dict[str, Any]]:
    """Detect unfused `(Q @ K^T) -> [scale/mask/bias/softcap] -> Softmax(dim=-1) -> (@ V)` subgraphs safely."""
    by_id = {n.id: n for n in nodes}
    use_cnt: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_cnt:
                use_cnt[p] += 1

    claimed: set[int] = set()
    groups: list[dict[str, Any]] = []
    mid_allowed = {
        "mul", "div", "true_divide", "add", "sub", "masked_fill", "where",
        "tanh", "clamp", "hardtanh", "minimum", "maximum",
    }

    for av in reversed(nodes):
        if av.id in claimed or av.kind != "gemm" or av.name not in ("bmm", "matmul"):
            continue
        if av.requires_grad_param:
            continue
        av_in = av.attrs.get("in_shapes", ())
        if len(av_in) < 2 or len(av_in[0]) < 2 or len(av_in[1]) < 2:
            continue

        # Locate softmax parent strictly as operand 0 (P in P @ V), normalizing along the last dim,
        # without any axis-mutating view (rejects P.T @ V!), and not exported or used outside `av`.
        av_in_parents = av.attrs.get("input_parents")
        av_view_mut = av.attrs.get("operand_view_mutated") or ()
        sm = None
        if isinstance(av_in_parents, (tuple, list)) and len(av_in_parents) >= 2:
            p0 = av_in_parents[0]
            p1 = av_in_parents[1]
            p0_mut = bool(av_view_mut[0]) if len(av_view_mut) > 0 else False
            if p0 is not None and p0 != p1 and (not p0_mut):
                cand = by_id.get(p0)
                if (
                    cand is not None
                    and cand.id not in claimed
                    and "softmax" in cand.name
                    and cand.attrs.get("is_last_dim", False) is True
                    and use_cnt.get(cand.id, 0) == 1
                    and cand.id not in output_node_ids
                ):
                    sm = cand
        else:
            p0_mut = bool(av_view_mut[0]) if len(av_view_mut) > 0 else False
            if not p0_mut:
                for pid in av.parents:
                    cand = by_id.get(pid)
                    if (
                        cand is not None
                        and cand.id not in claimed
                        and "softmax" in cand.name
                        and cand.attrs.get("is_last_dim", False) is True
                        and use_cnt.get(cand.id, 0) == 1
                        and cand.id not in output_node_ids
                    ):
                        sm = cand
                        break

        if sm is None or not sm.parents:
            continue
        sm_view_mut = sm.attrs.get("operand_view_mutated") or ()
        if len(sm_view_mut) > 0 and sm_view_mut[0]:
            continue

        # Walk back through optional scalar scale / causal mask / additive bias / tanh softcap
        mid_nodes: list[OpNode] = []
        has_causal_mask = False
        has_bias = False
        has_attn_mask = False
        attn_mask_bytes = 0.0
        bias_carries_grad = False
        bias_shape_det: tuple[int, ...] = ()
        mask_parent_ids_det: list[int] = []
        has_softcap = False
        cur = by_id.get(sm.parents[0])
        steps = 0
        while cur is not None and cur.id not in claimed and steps < 6:
            steps += 1
            if cur.kind == "gemm" and cur.name in ("bmm", "matmul") and not cur.requires_grad_param:
                break
            if (
                cur.name in mid_allowed
                and use_cnt.get(cur.id, 0) == 1
                and cur.id not in output_node_ids
                and (not cur.requires_grad_param or cur.name in ("add", "sub"))
            ):
                # Reject runtime tensor scaling (`scores * t`) or 2-tensor min/max so dynamic operands are NEVER dropped
                if cur.name in ("mul", "div", "true_divide") and cur.attrs.get("scalar_val") is None:
                    cur = None
                    break
                if cur.name in ("minimum", "maximum") and len(cur.attrs.get("in_shapes", ())) > 1:
                    cur = None
                    break
                if cur.name in ("masked_fill", "where"):
                    if cur.attrs.get("is_verified_causal_mask_op", False):
                        has_causal_mask = True
                    else:
                        has_attn_mask = True
                        # Account for non-causal explicit mask tensor read bytes
                        for ext in cur.attrs.get("external_inputs", ()):
                            attn_mask_bytes += float(ext.get("bytes", 0.0))
                        # Also count any non-score parent tensor (e.g. computed padding or tril mask)
                        cur_in_p_m = cur.attrs.get("input_parents")
                        if cur.name == "masked_fill" and isinstance(cur_in_p_m, (tuple, list)) and cur_in_p_m:
                            score_pid = cur_in_p_m[0]
                        elif cur.name == "where" and isinstance(cur_in_p_m, (tuple, list)) and len(cur_in_p_m) >= 2:
                            w_sc = [by_id[p] for p in cur_in_p_m[1:] if p is not None and p in by_id]
                            score_pid = max(w_sc, key=lambda x: float(x.attrs.get("out_bytes", 0.0))).id if w_sc else None
                        else:
                            sp_cand = max(
                                (by_id[p] for p in cur.parents if p in by_id),
                                key=lambda x: float(x.attrs.get("out_bytes", 0.0)),
                                default=None,
                            )
                            score_pid = sp_cand.id if sp_cand is not None else None
                        for pid in cur.parents:
                            if score_pid is not None and pid == score_pid:
                                continue
                            if pid in by_id_all:
                                attn_mask_bytes += float(by_id_all[pid].attrs.get("out_bytes", 0.0))
                                if pid not in mask_parent_ids_det:
                                    mask_parent_ids_det.append(pid)
                if cur.name in ("add", "sub"):
                    if cur.attrs.get("is_verified_causal_mask_op", False):
                        has_causal_mask = True
                    elif len(cur.attrs.get("in_shapes", ())) >= 2:
                        has_bias = True
                        attn_mask_bytes += float(cur.attrs.get("param_bytes", 0.0))
                        for ext in cur.attrs.get("external_inputs", ()):
                            attn_mask_bytes += float(ext.get("bytes", 0.0))
                        score_parent = max(
                            (by_id[p] for p in cur.parents if p in by_id),
                            key=lambda x: float(x.attrs.get("out_bytes", 0.0)),
                            default=None,
                        )
                        cur_in_p_b = cur.attrs.get("input_parents") or ()
                        cur_cg_b = cur.attrs.get("operand_carries_grad") or ()
                        cur_tp_b = cur.attrs.get("operand_trainable_param") or ()
                        cur_sh_b = cur.attrs.get("in_shapes") or ()
                        for idx_b_op in range(max(len(cur_in_p_b), len(cur_sh_b))):
                            p_b = cur_in_p_b[idx_b_op] if idx_b_op < len(cur_in_p_b) else None
                            if score_parent is not None and p_b == score_parent.id:
                                continue
                            if (idx_b_op < len(cur_cg_b) and cur_cg_b[idx_b_op]) or (
                                idx_b_op < len(cur_tp_b) and cur_tp_b[idx_b_op]
                            ):
                                bias_carries_grad = True
                            if idx_b_op < len(cur_sh_b) and not bias_shape_det:
                                bias_shape_det = tuple(int(s) for s in cur_sh_b[idx_b_op])
                        for pid in cur.parents:
                            if score_parent is not None and pid == score_parent.id:
                                continue
                            if pid in by_id_all:
                                attn_mask_bytes += float(by_id_all[pid].attrs.get("out_bytes", 0.0))
                                if pid not in mask_parent_ids_det:
                                    mask_parent_ids_det.append(pid)
                if cur.name == "tanh":
                    has_softcap = True
                mid_nodes.append(cur)
                cur_in_p = cur.attrs.get("input_parents")
                cur_vm = cur.attrs.get("operand_view_mutated") or ()
                next_cur: OpNode | None = None
                if cur.name == "masked_fill" and isinstance(cur_in_p, (tuple, list)) and cur_in_p and cur_in_p[0] in by_id:
                    next_cur = by_id[cur_in_p[0]]
                elif cur.name == "where" and isinstance(cur_in_p, (tuple, list)) and len(cur_in_p) >= 2:
                    w_cands = [by_id[p] for p in cur_in_p[1:] if p is not None and p in by_id]
                    next_cur = max(w_cands, key=lambda x: float(x.attrs.get("out_bytes", 0.0))) if w_cands else None
                else:
                    cands = [by_id[p] for p in cur.parents if p in by_id]
                    next_cur = max(cands, key=lambda x: float(x.attrs.get("out_bytes", 0.0))) if cands else None
                if next_cur is None:
                    cur = None
                    break
                # Reject if the score tensor underwent a non-identity axis view before `cur`
                if isinstance(cur_in_p, (tuple, list)) and cur_vm:
                    if any(
                        p_id == next_cur.id and idx_p < len(cur_vm) and cur_vm[idx_p]
                        for idx_p, p_id in enumerate(cur_in_p)
                    ):
                        cur = None
                        break
                cur = next_cur
            else:
                cur = None
                break

        if (
            cur is None
            or cur.id in claimed
            or cur.kind != "gemm"
            or cur.name not in ("bmm", "matmul")
            or use_cnt.get(cur.id, 0) != 1
            or cur.id in output_node_ids
        ):
            continue

        qk = cur
        qk_in = qk.attrs.get("in_shapes", ())
        if len(qk_in) < 2 or len(qk_in[0]) < 2 or len(qk_in[1]) < 2:
            continue
        q_sh, kt_sh = qk_in[0], qk_in[1]
        v_sh = av_in[1]
        n_q = int(q_sh[-2])
        d_qk = int(q_sh[-1])
        n_kv = int(kt_sh[-1])
        d_v = int(v_sh[-1])
        if (
            int(kt_sh[-2]) != d_qk
            or int(v_sh[-2]) != n_kv
            or int(av_in[0][-2]) != n_q
            or int(av_in[0][-1]) != n_kv
        ):
            continue

        b_heads = 1
        for dim in q_sh[:-2]:
            b_heads *= int(dim)
        batch_prod = 1
        if len(q_sh) >= 4:
            for dim in q_sh[:-3]:
                batch_prod *= int(dim)
        h_q = int(q_sh[-3]) if len(q_sh) >= 4 else b_heads
        kt_total = 1
        for dim in kt_sh[:-2]:
            kt_total *= int(dim)
        vt_total = 1
        for dim in v_sh[:-2]:
            vt_total *= int(dim)
        h_k = int(kt_sh[-3]) if len(kt_sh) >= 4 else (kt_total if len(kt_sh) >= 3 else 1)
        h_v = int(v_sh[-3]) if len(v_sh) >= 4 else (vt_total if len(v_sh) >= 3 else 1)
        h_kv = h_k if h_k == h_v else h_q
        k_heads_total = kt_total
        v_heads_total = vt_total
        kv_heads_total = kt_total if (h_k == h_v and kt_total == vt_total) else b_heads

        # GQA provenance via verified contiguous block-repeat (require K and V to agree!)
        gqa_parent_ids: list[int] = []
        qk_h_kv = qk.attrs.get("inferred_h_kv")
        av_h_kv = av.attrs.get("inferred_h_kv")
        inferred_h_kv = qk_h_kv if (qk_h_kv is not None and av_h_kv is not None and int(qk_h_kv) == int(av_h_kv)) else None
        raw_gqa_expand_ids = [
            *(qk.attrs.get("gqa_expand_node_ids") or ()),
            *(av.attrs.get("gqa_expand_node_ids") or ()),
        ]
        if inferred_h_kv is not None and 0 < int(inferred_h_kv) < h_q and (h_q % int(inferred_h_kv) == 0):
            for cand_gqa in raw_gqa_expand_ids:
                if (
                    cand_gqa in by_id
                    and cand_gqa not in claimed
                    and cand_gqa not in output_node_ids
                    and use_cnt.get(cand_gqa, 0) == 1
                    and cand_gqa not in gqa_parent_ids
                ):
                    gqa_parent_ids.append(cand_gqa)

        # Optional scalar pre-scale on Q/K (`Q * scale`)
        pre_nodes: list[OpNode] = []
        for pid in qk.parents:
            pc = by_id.get(pid)
            if (
                pc is not None
                and pc.id not in claimed
                and pc.id not in gqa_parent_ids
                and pc.id not in output_node_ids
                and pc.name in ("mul", "div", "true_divide")
                and pc.attrs.get("scalar_val") is not None
                and len(pc.attrs.get("in_shapes", ())) == 1
                and use_cnt.get(pc.id, 0) == 1
                and not pc.requires_grad_param
            ):
                pre_nodes.append(pc)

        base_member_ids = sorted({qk.id, sm.id, av.id, *(m.id for m in mid_nodes), *(p.id for p in pre_nodes)})
        member_ids = sorted({*base_member_ids, *gqa_parent_ids})
        if not is_convex(member_ids):
            # Retry without gqa_parent_ids if absorbing expand broke convexity
            if gqa_parent_ids and is_convex(base_member_ids):
                member_ids = base_member_ids
                gqa_parent_ids = []
            else:
                continue

        k_out_sh = tuple(int(s) for s in (*kt_sh[:-2], n_kv, d_qk))
        v_out_sh = tuple(int(s) for s in v_sh)
        if inferred_h_kv is not None and (gqa_parent_ids or not raw_gqa_expand_ids):
            h_kv = int(inferred_h_kv)
            h_k = h_kv
            h_v = h_kv
            k_heads_total = batch_prod * h_kv if len(q_sh) >= 4 else h_kv
            v_heads_total = k_heads_total
            kv_heads_total = k_heads_total
            if len(k_out_sh) >= 3:
                kl = list(k_out_sh)
                kl[-3] = h_kv
                k_out_sh = tuple(kl)
            if len(v_out_sh) >= 3:
                vl = list(v_out_sh)
                vl[-3] = h_kv
                v_out_sh = tuple(vl)

        # Preserve ordered score pipeline & extract exact scalar scale / softcap
        score_ops: list[str] = []
        saw_scale = False
        saw_tanh = False
        all_pre_tanh_factors: list[float] = []
        mid_pre_tanh_factors: list[float] = []
        softcap_val: float | None = None
        for pnd in sorted(pre_nodes, key=lambda x: x.id):
            sv = pnd.attrs.get("scalar_val")
            if sv is not None:
                if pnd.name == "mul":
                    all_pre_tanh_factors.append(float(sv))
                    saw_scale = True
                    score_ops.append(f"pre_mul({float(sv):g})")
                elif pnd.name in ("div", "true_divide") and float(sv) != 0.0:
                    all_pre_tanh_factors.append(1.0 / float(sv))
                    saw_scale = True
                    score_ops.append(f"pre_div({float(sv):g})")
        for mnd in reversed(mid_nodes):
            sv = mnd.attrs.get("scalar_val")
            if mnd.name == "mul" and sv is not None:
                score_ops.append(f"mul({float(sv):g})")
                if saw_tanh:
                    softcap_val = float(sv)
                else:
                    all_pre_tanh_factors.append(float(sv))
                    mid_pre_tanh_factors.append(float(sv))
                    saw_scale = True
            elif mnd.name in ("div", "true_divide") and sv is not None and float(sv) != 0.0:
                score_ops.append(f"div({float(sv):g})")
                if not saw_tanh:
                    inv_f = 1.0 / float(sv)
                    all_pre_tanh_factors.append(inv_f)
                    mid_pre_tanh_factors.append(inv_f)
                    saw_scale = True
            elif mnd.name == "tanh":
                saw_tanh = True
                score_ops.append("tanh")
            elif mnd.name in ("masked_fill", "where"):
                if mnd.attrs.get("is_verified_causal_mask_op"):
                    score_ops.append("causal_mask")
                else:
                    fv = mnd.attrs.get("mask_fill_val")
                    if fv is None and mnd.attrs.get("scalar_args"):
                        fv = mnd.attrs["scalar_args"][0]
                    if fv is not None:
                        br = mnd.attrs.get("mask_fill_branch")
                        if mnd.name == "where" and br:
                            score_ops.append(f"where({br}_fill={repr(fv)})")
                        else:
                            score_ops.append(f"{mnd.name}(fill={repr(fv)})")
                    else:
                        score_ops.append(mnd.name)
            elif mnd.name in ("add", "sub"):
                if mnd.attrs.get("is_verified_causal_mask_op"):
                    score_ops.append("causal_add_mask")
                elif sv is not None:
                    score_ops.append(f"{mnd.name}({float(sv):g})")
                else:
                    score_ops.append(f"{mnd.name}(bias)")
            else:
                score_ops.append(mnd.name)

        eff_scale: float = 1.0
        if saw_scale:
            rem_factors = list(all_pre_tanh_factors)
            if (
                softcap_val is not None
                and softcap_val != 0.0
                and mid_pre_tanh_factors
                and rem_factors
                and abs(mid_pre_tanh_factors[-1] * softcap_val - 1.0) < 1e-4
            ):
                # Cancel ONLY the softcap `1/C` reciprocal factor while preserving pre-scale factors!
                rem_factors.pop()
            eff_scale = float(math.prod(rem_factors)) if rem_factors else 1.0

        # Check if Q, K, V share input roots (aliased self-attention like bmm(x, x)) and extract per-operand grad flags
        q_root = qk.attrs.get("input_parents", (None, None))
        aliased_qk = bool(
            isinstance(q_root, (tuple, list))
            and len(q_root) >= 2
            and q_root[0] is not None
            and q_root[0] == q_root[1]
        )
        qk_cg_m = qk.attrs.get("operand_carries_grad")
        av_cg_m = av.attrs.get("operand_carries_grad")
        q_cg_man = bool(qk_cg_m[0]) if (isinstance(qk_cg_m, (tuple, list)) and len(qk_cg_m) >= 1) else True
        k_cg_man = bool(qk_cg_m[1]) if (isinstance(qk_cg_m, (tuple, list)) and len(qk_cg_m) >= 2) else True
        v_cg_man = bool(av_cg_m[1]) if (isinstance(av_cg_m, (tuple, list)) and len(av_cg_m) >= 2) else True

        member_id_set = set(member_ids)

        def _trace_outside_parents(start_pid: int | None) -> list[int]:
            out_pids: list[int] = []
            if start_pid is None:
                return out_pids
            q_tr = [int(start_pid)]
            seen_tr: set[int] = set()
            while q_tr:
                cur_p = q_tr.pop()
                if cur_p in seen_tr:
                    continue
                seen_tr.add(cur_p)
                if cur_p not in member_id_set:
                    out_pids.append(cur_p)
                elif cur_p in by_id:
                    for pp in by_id[cur_p].parents:
                        q_tr.append(pp)
            return out_pids

        av_in_p = av.attrs.get("input_parents") or ()
        q_ext_pids = _trace_outside_parents(q_root[0] if isinstance(q_root, (tuple, list)) and len(q_root) >= 1 else None)
        k_ext_pids = _trace_outside_parents(q_root[1] if isinstance(q_root, (tuple, list)) and len(q_root) >= 2 else None)
        v_ext_pids = _trace_outside_parents(av_in_p[1] if len(av_in_p) >= 2 else None)

        claimed.update(member_ids)
        score_bytes = float(b_heads * n_q * n_kv) * b_elem
        eliminated_score_hbm = float(sum(by_id[i].Q_fwd for i in member_ids)) - float(
            (b_heads * n_q * d_qk + k_heads_total * n_kv * d_qk + v_heads_total * n_kv * d_v + b_heads * n_q * d_v) * b_elem
        )
        groups.append(
            {
                "op_ids": member_ids,
                "anchor_id": av.id,
                "batch": batch_prod,
                "b_heads": b_heads,
                "kv_heads_total": kv_heads_total,
                "k_heads_total": k_heads_total,
                "v_heads_total": v_heads_total,
                "h_q": h_q,
                "h_k": h_k,
                "h_v": h_v,
                "h_kv": h_kv,
                "n_q": n_q,
                "n_kv": n_kv,
                "d_qk": d_qk,
                "d_v": d_v,
                "is_causal": has_causal_mask,
                "causal_alignment": "top_left",
                "has_bias": has_bias,
                "has_attn_mask": has_attn_mask,
                "attn_mask_bytes": attn_mask_bytes,
                "attn_mask_is_float": bool(has_bias),
                "attn_mask_is_bool": False,
                "attn_mask_carries_grad": bool(bias_carries_grad),
                "attn_mask_shape": bias_shape_det,
                "q_carries_grad": q_cg_man,
                "k_carries_grad": k_cg_man,
                "v_carries_grad": v_cg_man,
                "q_parent_ids": q_ext_pids,
                "k_parent_ids": k_ext_pids,
                "v_parent_ids": v_ext_pids,
                "mask_parent_ids": [p for p in mask_parent_ids_det if p not in member_id_set],
                "has_softcap": has_softcap,
                "softcap": softcap_val,
                "score_ops": score_ops,
                "dropout_p": 0.0,
                "scale": eff_scale,
                "layout": "bhsd",
                "q_shape": tuple(int(s) for s in q_sh),
                "k_shape": k_out_sh,
                "v_shape": v_out_sh,
                "out_shape": tuple(int(s) for s in (*q_sh[:-2], n_q, d_v)),
                "aliased_qk": aliased_qk,
                "score_matrix_bytes": score_bytes,
                "eliminated_hbm_bytes": max(0.0, eliminated_score_hbm),
                "source": "manual_unfused_attention",
            }
        )
    return list(reversed(groups))


def _solve_flash_attention_contracts(
    attn: dict[str, Any],
    device: GPU,
    b_elem: float,
    dtype: str,
    op_nodes: list[OpNode],
    *,
    eval_mode: bool = True,
    max_regs_per_thread: int = 128,
) -> tuple[list[KernelContract], dict[str, Any] | None]:
    """Solve FlashAttention-2/3 SRAM `(B_r, B_c)`, FlashDecoding `split_kv` (+ explicit LSE Reduce kernel),
    GQA head-group CTA packing, SMEM feasibility, and register occupancy."""
    batch_prod = max(0, int(attn["batch"]))
    b_h = max(0, int(attn["b_heads"]))
    h_q = max(0, int(attn["h_q"]))
    h_kv = max(0, int(attn["h_kv"]))
    h_k = max(0, int(attn.get("h_k", h_kv)))
    h_v = max(0, int(attn.get("h_v", h_kv)))
    kv_heads_total = max(0, int(attn.get("kv_heads_total", batch_prod * h_kv if h_kv > 0 else b_h)))
    k_heads_total = max(0, int(attn.get("k_heads_total", batch_prod * h_k if h_k > 0 else kv_heads_total)))
    v_heads_total = max(0, int(attn.get("v_heads_total", batch_prod * h_v if h_v > 0 else kv_heads_total)))
    n_q = max(0, int(attn["n_q"]))
    n_kv = max(0, int(attn["n_kv"]))
    d_qk = max(0, int(attn["d_qk"]))
    d_v = max(0, int(attn["d_v"]))
    is_causal = bool(attn.get("is_causal", False))
    causal_alignment = str(attn.get("causal_alignment", "top_left"))
    has_bias = bool(attn.get("has_bias", False))
    has_attn_mask = bool(attn.get("has_attn_mask", False))
    attn_mask_bytes = float(attn.get("attn_mask_bytes", 0.0))
    dropout_p = float(attn.get("dropout_p", 0.0))
    scale_val = attn.get("scale", None)
    softcap_val = attn.get("softcap", None)
    score_ops = list(attn.get("score_ops") or ())
    layout = str(attn.get("layout", "bhsd"))
    q_sh = attn.get("q_shape")
    k_sh = attn.get("k_shape")
    v_sh = attn.get("v_shape")
    o_sh = attn.get("out_shape")
    source = str(attn.get("source", "manual_unfused_attention"))
    # Pack symmetric GQA head groups ONLY when K and V share the exact same head count dividing h_q!
    gqa_group = max(1, h_q // h_k) if (h_q > 0 and h_k > 0 and h_k == h_v and h_q % h_k == 0) else 1
    max_warps_sm = float(_max_warps_per_sm(device))

    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    l2_b = float(device.l2_bytes)
    n_sm = max(1, int(device.sm_count))

    q_shape_str = _fmt_shape(q_sh) if q_sh else _fmt_shape((batch_prod, h_q, n_q, d_qk))
    k_shape_str = _fmt_shape(k_sh) if k_sh else _fmt_shape((batch_prod, h_k, n_kv, d_qk))
    v_shape_str = _fmt_shape(v_sh) if v_sh else _fmt_shape((batch_prod, h_v, n_kv, d_v))
    o_shape_str = _fmt_shape(o_sh) if o_sh else _fmt_shape((batch_prod, h_q, n_q, d_v))
    if layout == "qkvpacked":
        attn_inputs = [f"QKV {q_shape_str}"]
    else:
        attn_inputs = [f"Q {q_shape_str}"]
        if d_qk == d_v and k_shape_str == v_shape_str:
            attn_inputs.append(f"K,V {k_shape_str}")
        else:
            attn_inputs.append(f"K {k_shape_str}")
            attn_inputs.append(f"V {v_shape_str}")
    if (has_attn_mask or has_bias) and attn_mask_bytes > 0.0:
        attn_inputs.append(f"attn_mask ({_fmt_mb(attn_mask_bytes)})")

    # Explicit zero-dimension / empty attention guard (d_qk == 0 with n_kv > 0 still runs softmax + P@V!)
    if b_h == 0 or n_q == 0 or n_kv == 0 or d_v == 0:
        o_empty_b = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem
        if o_empty_b > 0.0:
            hbm_empty_unfused = float(sum(nd.Q_fwd for nd in op_nodes)) if op_nodes else o_empty_b
            hbm_empty_fused = (
                float(op_nodes[0].Q_fwd)
                if (source == "native_sdpa" and len(op_nodes) == 1)
                else o_empty_b
            )
            empty_t_u = round(max(hbm_empty_unfused / bw, float(max(1, len(op_nodes))) * tau_g) * 1e6, 3)
            empty_t_f = round(max(hbm_empty_fused / bw, tau_g) * 1e6, 3)
            empty_note = (
                "Empty K/V attention tensor (zero-length inner dimension): zero FLOPs; "
                f"non-empty output O ({_fmt_mb(o_empty_b)}) is still written to HBM."
            )
        else:
            hbm_empty_unfused = 0.0
            hbm_empty_fused = 0.0
            empty_t_u = round(tau_g * 1e6, 3)
            empty_t_f = empty_t_u
            empty_note = "Empty attention tensor (zero-length output dimension): zero compute and zero HBM traffic."
        empty_tile_cfg: dict[str, Any] = {
            "B_r": 0,
            "B_c": 0,
            "d_qk": d_qk,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "split_kv": 1,
            "gqa_group": gqa_group,
            "num_warps": 0,
            "num_stages": 2,
            "ctas": 0,
            "wave_efficiency": 0.0,
        }
        if layout != "bhsd":
            empty_tile_cfg["layout"] = layout
        kc_empty = KernelContract(
            kernel_id="K_attn",
            title="FlashAttention (Empty Tensor No-Op)" if o_empty_b <= 0.0 else "FlashAttention (Empty K/V Output Init)",
            backend="flash_attention",
            op_ids=list(attn["op_ids"]),
            op_names=[nd.name for nd in op_nodes] or ["sdpa"],
            inputs=attn_inputs,
            outputs=[f"O {o_shape_str}"],
            on_the_fly_recompute=[],
            tile_config=empty_tile_cfg,
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=0,
            est_occupancy_pct=0.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=hbm_empty_unfused,
            hbm_bytes_fused=hbm_empty_fused,
            W_GFLOP=0.0,
            T_unfused_us=empty_t_u,
            T_fused_us=empty_t_f,
            notes=[empty_note],
        )
        return [kc_empty], None

    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_target_b = smem_limit_b * 0.85
    # Consistent 2-stage double-buffered async K/V pipeline in both SMEM accounting and tile_config/notes
    num_stages = 2

    def _fa_smem_need(br_v: int, bc_v: int) -> float:
        # SMEM: Q(Br*d_qk) + num_stages*K(Bc*d_qk) + num_stages*V(Bc*d_v) + S_tile(Br*Bc*2B) + row stats m_i,l_i(2*Br*4B)
        return (
            (br_v * d_qk + num_stages * bc_v * d_qk + num_stages * bc_v * d_v) * b_elem
            + (br_v * bc_v) * 2.0
            + (2 * br_v) * 4.0
        )

    def _fa_fwd_raw_regs(br_v: int, threads_v: int) -> int:
        # Live FP32 O accumulator + m_i/l_i row stats + MMA fragments in registers (unclamped!)
        return max(48, int(math.ceil((br_v * d_v * 4.0) / float(max(1, threads_v) * 4.0))) * 4 + 40)

    reg_file_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    best_br, best_bc, best_threads, best_smem_b, best_raw_regs = 16, 16, 256, 0.0, 0
    found_feasible = False
    for cap_b in (smem_target_b, smem_limit_b):
        for br in (128, 64, 32, 16):
            if br > max(16, n_q * gqa_group * 2) and (n_q * gqa_group) <= 32:
                continue
            for bc in (128, 64, 32, 16):
                need = _fa_smem_need(br, bc)
                if need > cap_b:
                    continue
                t_cands = (256,) if br >= 64 else (128, 256)
                for tv in t_cands:
                    r_raw = _fa_fwd_raw_regs(br, tv)
                    if r_raw > 255:
                        continue
                    c_reg = reg_file_words // max(1, r_raw * tv)
                    c_smem = int(smem_limit_b // max(1.0, need))
                    if min(c_reg, c_smem) >= 1:
                        best_br, best_bc, best_threads, best_smem_b, best_raw_regs = br, bc, tv, need, r_raw
                        found_feasible = True
                        break
                if found_feasible:
                    break
            if found_feasible:
                break
        if found_feasible:
            break

    infeasible = not found_feasible
    if not found_feasible:
        best_br, best_bc, best_threads = 16, 16, 256
        best_smem_b = _fa_smem_need(best_br, best_bc)
        best_raw_regs = _fa_fwd_raw_regs(best_br, best_threads)

    # GQA head-group CTA packing: pack `gqa_group` Q-heads sharing 1 KV-head per CTA
    q_rows_per_kv_group = n_q * gqa_group
    q_blocks = max(1, math.ceil(q_rows_per_kv_group / float(best_br)))
    cta_kv_groups = max(1, b_h // max(1, gqa_group))
    base_ctas = cta_kv_groups * q_blocks

    # FlashDecoding Split-KV (inference decode only, when SM grid is under-subscribed)
    split_kv = 1
    is_flash_decoding = False
    if eval_mode and (not infeasible) and n_q <= 16 and base_ctas < int(0.75 * n_sm) and n_kv >= best_bc * 2:
        max_splits = max(1, n_kv // max(32, best_bc))
        want_splits = max(1, math.ceil((1.5 * n_sm) / float(max(1, base_ctas))))
        split_kv = min(max_splits, want_splits, 64)
        is_flash_decoding = split_kv > 1

    base_waves = max(1, math.ceil(base_ctas / float(n_sm)))
    base_wave_eff = float(base_ctas) / float(base_waves * n_sm)
    total_ctas = base_ctas * split_kv
    waves = max(1, math.ceil(total_ctas / float(n_sm)))
    wave_eff = float(total_ctas) / float(waves * n_sm)

    # Register pressure & architecture-aware residency occupancy (NEVER clamp >255 raw regs or 0 resident CTAs!)
    threads_per_cta = best_threads
    est_regs = best_raw_regs
    max_ctas_by_reg = 0 if est_regs > 255 else (reg_file_words // max(1, est_regs * threads_per_cta))
    max_ctas_by_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_by_reg, max_ctas_by_smem)
    if resident_ctas <= 0 or best_smem_b > smem_limit_b or est_regs > 255:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (threads_per_cta // 32)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)

    spill_risk = "high" if (est_regs >= 192 or est_regs > int(max_regs_per_thread)) else ("medium" if est_regs >= 128 else "low")

    # HBM traffic before vs. after online-softmax tiling (exact independent K/V shapes & d_v)
    q_bytes = float(math.prod(int(s) for s in q_sh)) * b_elem if q_sh else float(b_h * n_q * d_qk) * b_elem
    k_bytes = float(math.prod(int(s) for s in k_sh)) * b_elem if k_sh else float(k_heads_total * n_kv * d_qk) * b_elem
    v_bytes = float(math.prod(int(s) for s in v_sh)) * b_elem if v_sh else float(v_heads_total * n_kv * d_v) * b_elem
    o_bytes = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem
    hbm_unfused = float(sum(nd.Q_fwd for nd in op_nodes)) if op_nodes else (q_bytes + k_bytes + v_bytes + o_bytes + attn_mask_bytes)

    if source == "native_sdpa" and not attn.get("absorbed_gqa"):
        # Native SDPA anchor already tracks exact deduplicated/broadcast Q, K, V, mask, and O bytes
        base_io_bytes = float(op_nodes[0].Q_fwd)
        if len(op_nodes) > 1:
            last_ob = float(op_nodes[-1].attrs.get("out_bytes", o_bytes))
            first_ob = float(op_nodes[0].attrs.get("out_bytes", o_bytes))
            base_io_bytes = max(0.0, base_io_bytes - first_ob + last_ob)
            o_bytes = last_ob
    else:
        if layout == "qkvpacked":
            in_qkv_bytes = q_bytes
        elif attn.get("aliased_qk", False):
            in_qkv_bytes = q_bytes + v_bytes
        else:
            in_qkv_bytes = q_bytes + k_bytes + v_bytes
        base_io_bytes = in_qkv_bytes + o_bytes + attn_mask_bytes

    partial_o_bytes = float(split_kv * b_h * n_q * d_v) * 4.0 if is_flash_decoding else 0.0
    lse_bytes = float(split_kv * b_h * n_q) * 4.0 if is_flash_decoding else 0.0
    scratch_bytes = partial_o_bytes + lse_bytes

    if is_flash_decoding:
        # K1 reads Q, K, V, mask and writes O_part + LSE; K2 reads O_part + LSE and writes O
        hbm_k1 = max(0.0, base_io_bytes - o_bytes) + scratch_bytes
        hbm_k2 = scratch_bytes + o_bytes
    else:
        hbm_k1 = base_io_bytes
        hbm_k2 = 0.0

    # Exact causal + sliding-window valid (i, j) pairs using operator alignment (`top_left` for SDPA, `bottom_right` for FA 2.1+)
    ws_fwd_raw = attn.get("window_size")
    window_size_fwd = (
        (int(ws_fwd_raw[0]), int(ws_fwd_raw[1]))
        if isinstance(ws_fwd_raw, (tuple, list)) and len(ws_fwd_raw) == 2
        else (-1, -1)
    )
    has_softcap_fwd = bool(attn.get("has_softcap", False) or softcap_val is not None)
    valid_pairs = _windowed_valid_pairs(
        n_q, n_kv, causal=is_causal, window_size=window_size_fwd, alignment=causal_alignment
    )
    w_tc = 2.0 * float(b_h * valid_pairs * (d_qk + d_v))
    w_sm = 6.0 * float(b_h * valid_pairs) + (float(b_h * valid_pairs) if (has_attn_mask or has_bias) else 0.0)
    if has_softcap_fwd:
        w_sm += 4.0 * float(b_h * valid_pairs)
    if dropout_p > 0.0 and source == "native_sdpa":
        w_sm += 2.0 * float(b_h * valid_pairs)
    w_tot = w_tc + w_sm

    # Apples-to-apples Roofline + SFU + wave_eff + launch overhead model for unfused vs fused
    if source == "native_sdpa":
        t_unfused_us = max(
            (w_tc / f_tc) / max(base_wave_eff, 0.1),
            (w_sm / f_sfu) / max(base_wave_eff, 0.1),
            hbm_unfused / bw,
            float(max(1, len(op_nodes))) * tau_g,
        ) * 1e6
    else:
        t_unfused_us = max(
            w_tc / f_tc,
            w_sm / f_sfu,
            hbm_unfused / bw,
            float(max(1, len(op_nodes))) * tau_g,
        ) * 1e6

    t_k1_us = max(
        (w_tc / f_tc) / max(wave_eff, 0.1),
        (w_sm / f_sfu) / max(wave_eff, 0.1),
        hbm_k1 / bw,
        tau_g,
    ) * 1e6

    fused_modifiers: list[str] = []
    if is_causal:
        fused_modifiers.append("causal_mask")
    if has_bias:
        fused_modifiers.append("attn_bias")
    if has_attn_mask:
        fused_modifiers.append("attn_mask")
    if attn.get("has_softcap"):
        fused_modifiers.append("tanh_softcap")
        if softcap_val is not None:
            fused_modifiers.append(f"softcap={float(softcap_val):g}")
    if dropout_p > 0.0:
        fused_modifiers.append(f"dropout(p={dropout_p:g})")
    if scale_val is not None:
        fused_modifiers.append(f"scale={float(scale_val):g}")
    on_the_fly = ["online_softmax(m_i,l_i)", *fused_modifiers]

    notes: list[str] = []
    if infeasible:
        notes.append(
            f"INFEASIBLE: minimum tile (Br={best_br}, Bc={best_bc}, threads={threads_per_cta}) requires "
            f"{best_smem_b / 1024.0:.1f} KB SMEM (limit {device.smem_per_sm_kb:.1f} KB/SM) and "
            f"{est_regs} regs/thread (HW limit 255, resident_ctas={resident_ctas}, 0.0% occupancy)."
        )
    elif hbm_unfused > hbm_k1 + hbm_k2:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs) "
            f"reduces HBM traffic by {_fmt_mb(hbm_unfused - (hbm_k1 + hbm_k2))}."
        )
    else:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs)."
        )
    if is_flash_decoding:
        notes.append(
            f"FlashDecoding Split-KV={split_kv} expands grid from {base_ctas} to {total_ctas} CTAs across {n_sm} SMs "
            f"(wave fill={wave_eff * 100:.1f}%), writing {_fmt_mb(scratch_bytes)} partial O+LSE for the explicit LSE Reduce kernel."
        )
    if gqa_group >= 2:
        notes.append(
            f"GQA head-group packing (G={gqa_group}: {h_q}Q/{h_kv}KV): pack {gqa_group} Q-heads per CTA "
            f"({base_ctas} base CTAs) to load each K/V tile once from HBM."
        )
    if est_regs > int(max_regs_per_thread):
        notes.append(
            f"Register budget exceeded: est {est_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    if device.arch in ("sm90", "sm100", "sm120", "sm80", "sm86", "sm89", "cdna3", "cdna4"):
        from .arch_specs import recommend_async_pipeline_note

        notes.append(recommend_async_pipeline_note(device, num_stages, op_family="attention"))

    title_mode = "FlashDecoding (Split-KV Online-Softmax)" if is_flash_decoding else "FlashAttention (Online-Softmax SRAM Tile)"
    if fused_modifiers:
        title_mode += " + " + "+".join(fused_modifiers)

    tile_cfg: dict[str, Any] = {
        "B_r": best_br,
        "B_c": best_bc,
        "d_qk": d_qk,
        "d_v": d_v,
        "n_q": n_q,
        "n_kv": n_kv,
        "split_kv": split_kv,
        "gqa_group": gqa_group,
        "num_warps": threads_per_cta // 32,
        "num_stages": num_stages,
        "base_ctas": base_ctas,
        "ctas": total_ctas,
        "wave_efficiency": round(wave_eff, 4),
        "has_attn_mask": bool(has_attn_mask),
        "is_causal": bool(is_causal),
    }
    if layout != "bhsd":
        tile_cfg["layout"] = layout
    if is_causal:
        tile_cfg["causal_alignment"] = causal_alignment
    if window_size_fwd != (-1, -1):
        tile_cfg["window_size"] = list(window_size_fwd)
    tile_cfg["valid_pairs"] = int(valid_pairs)
    if h_k != h_v:
        tile_cfg["h_k"] = h_k
        tile_cfg["h_v"] = h_v
        if h_k > 0 and h_q % h_k == 0:
            tile_cfg["gqa_group_k"] = h_q // h_k
        if h_v > 0 and h_q % h_v == 0:
            tile_cfg["gqa_group_v"] = h_q // h_v
    if dropout_p > 0.0:
        tile_cfg["dropout_p"] = dropout_p
    if scale_val is not None:
        tile_cfg["scale"] = float(scale_val)
    if softcap_val is not None:
        tile_cfg["softcap"] = float(softcap_val)
    if score_ops:
        tile_cfg["score_ops"] = score_ops
    if d_qk == 0:
        notes.append("Zero-width Q/K (d_qk=0): Q@K^T produces zero scores; softmax + P@V aggregation over V still executes.")

    k1_outputs = (
        [
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32 ({_fmt_mb(partial_o_bytes)})",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32 ({_fmt_mb(lse_bytes)})",
        ]
        if is_flash_decoding
        else [f"O {o_shape_str}"]
    )
    kc1 = KernelContract(
        kernel_id="K_attn",
        title=title_mode,
        backend="flash_attention",
        op_ids=list(attn["op_ids"]),
        op_names=[nd.name for nd in op_nodes] or ["sdpa"],
        inputs=attn_inputs,
        outputs=k1_outputs,
        on_the_fly_recompute=on_the_fly,
        tile_config=tile_cfg,
        est_smem_kb=round(best_smem_b / 1024.0, 2),
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=est_regs,
        est_occupancy_pct=round(est_occ, 1),
        register_spill_risk=spill_risk,
        infeasible=infeasible,
        hbm_bytes_unfused=hbm_unfused,
        hbm_bytes_fused=hbm_k1,
        W_GFLOP=round(w_tot / 1e9, 4),
        T_unfused_us=round(t_unfused_us, 3),
        T_fused_us=round(t_k1_us, 3),
        notes=notes,
    )

    if not is_flash_decoding:
        return [kc1], None

    # Explicit 2nd kernel: FlashDecoding LSE Reduce (reads partial O + LSE, writes final O)
    w_red = float(split_kv * b_h * n_q * (3 * d_v + 4))
    t_k2_us = max(w_red / f_alu, hbm_k2 / bw, tau_g) * 1e6
    red_regs = 36
    red_threads = 128
    red_ctas_reg = reg_file_words // max(1, red_regs * red_threads)
    red_occ = min(100.0, 100.0 * float(red_ctas_reg * (red_threads // 32)) / max_warps_sm) if red_ctas_reg > 0 else 0.0
    red_notes = [
        f"Log-sum-exp reduction over split_kv={split_kv} partitions: reads {_fmt_mb(scratch_bytes)} (partial O + LSE) and writes {_fmt_mb(o_bytes)} final O.",
    ]
    if red_regs > int(max_regs_per_thread):
        red_notes.append(
            f"Register budget exceeded: est {red_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    kc2 = KernelContract(
        kernel_id="K_attn_reduce",
        title="FlashDecoding LSE Reduce",
        backend="triton_fused",
        op_ids=[],
        op_names=["flash_decoding_lse_reduce"],
        inputs=[
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32",
        ],
        outputs=[f"O {o_shape_str}"],
        on_the_fly_recompute=["lse_rescale"],
        tile_config={
            "split_kv": split_kv,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "num_warps": red_threads // 32,
            "ctas": max(1, b_h * n_q),
            "has_attn_mask": bool(has_attn_mask),
            "is_causal": bool(is_causal),
            "causal_alignment": causal_alignment,
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=red_regs,
        est_occupancy_pct=round(red_occ, 1),
        register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=0.0,
        hbm_bytes_fused=hbm_k2,
        W_GFLOP=round(w_red / 1e9, 4),
        T_unfused_us=0.0,
        T_fused_us=round(t_k2_us, 3),
        notes=red_notes,
    )
    split_edge_meta = {
        "tensor_id": f"t{attn['anchor_id']}_split_kv",
        "shape": [batch_prod, h_q, split_kv, n_q, d_v],
        "bytes_MB": round(scratch_bytes / 1e6, 4),
        "l2_resident": bool(l2_b > 0.0 and scratch_bytes <= l2_b * 0.5),
        "is_skip_bypass": False,
    }
    return [kc1, kc2], split_edge_meta


# ---------------------------------------------------------------------------
# 3. General Multi-Kernel Partitioner (Min-Cut + 2D Halo SRAM + Register Guard)
# ---------------------------------------------------------------------------


def _conv_effective_radius(n: OpNode) -> tuple[int, int]:
    kh = int(n.attrs.get("kh", 1))
    kw = int(n.attrs.get("kw", 1))
    dh = int(n.attrs.get("dilation_h", 1))
    dw = int(n.attrs.get("dilation_w", 1))
    eff_kh = (kh - 1) * max(1, dh) + 1
    eff_kw = (kw - 1) * max(1, dw) + 1
    return eff_kh // 2, eff_kw // 2


def _node_role(n: OpNode) -> tuple[str, int]:
    """Return `(role, spatial_radius)` for general DAG partitioning."""
    nm = n.name.lower()
    if n.attrs.get("is_host_sync", False) or nm == "_local_scalar_dense":
        return "global_barrier", 0
    if any(tok in nm for tok in _GLOBAL_BARRIER_TOKENS) or n.kind == "linalg_decomp":
        return "global_barrier", 0
    if "batch_norm" in nm or "group_norm" in nm or "instance_norm" in nm:
        return "global_barrier", 0
    if any(tok in nm for tok in _RESAMPLE_UP_NAMES):
        in_sh = n.attrs.get("in_shapes", ())
        out_sh = n.attrs.get("out_shape", ())
        if in_sh and out_sh and len(in_sh[0]) >= 3 and len(out_sh) >= 3:
            in_area = 1
            out_area = 1
            for d in in_sh[0][2:]:
                in_area *= max(1, int(d))
            for d in out_sh[2:]:
                out_area *= max(1, int(d))
            if out_area > in_area:
                return "resample_up", 1
            if out_area < in_area:
                return "downsample_pool", 1
        return "pointwise", 0
    if any(tok in nm for tok in _POOL_NAMES):
        return "downsample_pool", 1
    if n.kind == "sdpa":
        return "sdpa_native", 0
    if n.kind == "conv":
        transposed = bool(n.attrs.get("transposed", False))
        sp_ndim = int(n.attrs.get("spatial_ndim", 2))
        if transposed:
            return "gemm_cublas", 0
        if n.attrs.get("is_pointwise_1x1", False):
            return "gemm_cublas", 0
        if sp_ndim == 2 and (
            n.attrs.get("is_depthwise", False)
            or (int(n.attrs.get("groups", 1)) > 1 and int(n.attrs.get("groups", 1)) == int(n.attrs.get("c_in", 0)))
        ):
            rh, rw = _conv_effective_radius(n)
            return "spatial_stencil", max(rh, rw)
        if sp_ndim != 2 and n.attrs.get("is_depthwise", False):
            # Depthwise Conv1d/Conv3d: do NOT misclassify as dense cuBLAS or 2D NCHW tile
            return "pointwise", 0
        kh = int(n.attrs.get("kh", 3))
        kw = int(n.attrs.get("kw", 3))
        if sp_ndim == 2 and kh == 1 and kw == 1 and int(n.attrs.get("groups", 1)) == 1:
            return "gemm_cublas", 0
        return "gemm_cublas", 0
    if n.kind == "gemm":
        return "gemm_cublas", 0
    if "softmax" in nm:
        sm_ndim = int(n.attrs.get("softmax_ndim", 0))
        sm_axis = int(n.attrs.get("softmax_axis", -1))
        # Spatial softmax over 4D H/W (or non-last axis) requires global spatial reduction
        if sm_ndim == 4 and sm_axis in (2, 3):
            return "global_barrier", 0
        return "global_barrier", 0
    if "layer_norm" in nm or "rms_norm" in nm:
        in_sh = n.attrs.get("in_shapes", ())
        nsh_len = int(n.attrs.get("normalized_shape_len", 1))
        if in_sh and len(in_sh[0]) >= 4 and nsh_len >= 2:
            return "global_barrier", 0
        return "norm", 0
    if nm in _REDUCE_NAMES or n.kind == "reduce":
        in_sh = n.attrs.get("in_shapes", ())
        r_dims = n.attrs.get("reduce_dims")
        r_ndim = int(n.attrs.get("reduce_ndim", len(in_sh[0]) if in_sh else 0))
        if r_dims is None or len(r_dims) == 0 or (r_ndim > 0 and len(r_dims) >= r_ndim):
            return "global_barrier", 0
        if 0 in r_dims:
            return "global_barrier", 0
        if r_ndim >= 3 and any(d >= 2 for d in r_dims):
            return "global_barrier", 0
        # Per-pixel channel reduction (e.g. mean(dim=1) on NCHW or mean(dim=-1) on 2D)
        return "norm", 0
    if n.kind in ("pointwise", "embedding"):
        return "pointwise", 0
    return "pointwise", 0


def _is_fft_op(n: OpNode) -> bool:
    nm = n.name.lower()
    return n.kind == "fft" or any(tok in nm for tok in _FFT_TOKENS)


def _dag_spatial_tile_extent(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    out_h: int,
    out_w: int,
) -> tuple[int, int, int, float, dict[int, int], dict[int, int], dict[int, int], dict[int, int]]:
    """Compute exact required input tile `(req_h, req_w)`, `max_halo_r`, stride-normalized `max_halo_ratio`,
    and per-node `(need_h, need_w, cum_sh, cum_sw)` along the DAG longest path inside `group_nodes`."""
    in_set = {n.id for n in group_nodes}
    ordered = sorted(group_nodes, key=lambda x: x.id)
    oh = max(1, int(out_h))
    ow = max(1, int(out_w))
    need_h: dict[int, int] = {n.id: oh for n in ordered}
    need_w: dict[int, int] = {n.id: ow for n in ordered}
    cum_sh: dict[int, int] = {n.id: 1 for n in ordered}
    cum_sw: dict[int, int] = {n.id: 1 for n in ordered}
    path_r: dict[int, int] = {n.id: 0 for n in ordered}
    max_in_h = oh
    max_in_w = ow
    max_r = 0
    max_halo_ratio = 1.0

    for nd in reversed(ordered):
        nh = need_h[nd.id]
        nw = need_w[nd.id]
        csh = cum_sh[nd.id]
        csw = cum_sw[nd.id]
        pr = path_r[nd.id]
        if roles[nd.id][0] == "spatial_stencil":
            kh = int(nd.attrs.get("kh", 3))
            kw = int(nd.attrs.get("kw", 3))
            sh = max(1, int(nd.attrs.get("stride_h", 1)))
            sw = max(1, int(nd.attrs.get("stride_w", 1)))
            dh = max(1, int(nd.attrs.get("dilation_h", 1)))
            dw = max(1, int(nd.attrs.get("dilation_w", 1)))
            eff_kh = (kh - 1) * dh + 1
            eff_kw = (kw - 1) * dw + 1
            in_h = (nh - 1) * sh + eff_kh
            in_w = (nw - 1) * sw + eff_kw
            in_sh = csh * sh
            in_sw = csw * sw
            cur_r = pr + max(eff_kh // 2, eff_kw // 2)
        else:
            in_h, in_w = nh, nw
            in_sh, in_sw = csh, csw
            cur_r = pr

        max_in_h = max(max_in_h, in_h)
        max_in_w = max(max_in_w, in_w)
        max_r = max(max_r, cur_r)
        base_area = float(max(1, oh * in_sh * ow * in_sw))
        max_halo_ratio = max(max_halo_ratio, float(in_h * in_w) / base_area)
        for pid in nd.parents:
            if pid in in_set:
                if in_h > need_h[pid]:
                    need_h[pid] = in_h
                if in_w > need_w[pid]:
                    need_w[pid] = in_w
                if in_sh > cum_sh[pid]:
                    cum_sh[pid] = in_sh
                if in_sw > cum_sw[pid]:
                    cum_sw[pid] = in_sw
                if cur_r > path_r[pid]:
                    path_r[pid] = cur_r

    return max_in_h, max_in_w, max_r, max_halo_ratio, need_h, need_w, cum_sh, cum_sw


def _solve_2d_sram_tile(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    max_regs_per_thread: int = 128,
) -> dict[str, Any]:
    """Solve `(tile_h, tile_w, tile_c, req_in_h, req_in_w, halo_r, w_fused_eff, est_smem_kb, est_regs, est_occ, spill_risk, infeasible, halo_overhead_pct)`."""
    has_spatial_2d = any(roles[n.id][0] in ("spatial_stencil", "resample_up") for n in group_nodes)
    # Infer output spatial dims (H, W) from sink nodes' 4D NCHW outputs (so strided convs size output tiles accurately!)
    in_set = {n.id for n in group_nodes}
    internal_parents = {pid for n in group_nodes for pid in n.parents if pid in in_set}
    sink_nodes = [n for n in group_nodes if n.id not in internal_parents] or group_nodes

    h_max, w_max, c_max = 0, 0, 0
    has_4d_nchw = False
    for n in sink_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4:
            has_4d_nchw = True
            h_max = max(h_max, int(osh[2]))
            w_max = max(w_max, int(osh[3]))
            c_max = max(c_max, int(osh[1]))
    for n in group_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4:
            has_4d_nchw = True
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                h_max = max(h_max, int(osh[2]))
                w_max = max(w_max, int(osh[3]))
        for ish in n.attrs.get("in_shapes", ()):
            if len(ish) == 4:
                has_4d_nchw = True
                c_max = max(c_max, int(ish[1]))
                if h_max == 0:
                    h_max = max(h_max, int(ish[2]))
                    w_max = max(w_max, int(ish[3]))
    h_max = max(1, h_max)
    w_max = max(1, w_max)
    c_max = max(1, c_max)

    # DAG longest-path halo radius
    _, _, halo_r, _, _, _, _, _ = _dag_spatial_tile_extent(group_nodes, roles, 16, 16)

    from .arch_specs import compute_sm_occupancy
    from .schedule_solver import solve_2d_tile_pareto

    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_cta_limit_b = float(device.max_smem_per_cta_kb) * 1024.0
    # Active ping-pong buffers in SMEM (state + readout + stencil halo scratch)
    n_bufs = 3 if halo_r >= 2 else 2
    best_th, best_tw, best_ct, best_smem_b = 16, 16, 16, 0.0
    best_in_h, best_in_w = 16, 16
    best_halo_ratio = 1.0
    best_need_h: dict[int, int] = {}
    best_need_w: dict[int, int] = {}
    best_cum_sh: dict[int, int] = {}
    best_cum_sw: dict[int, int] = {}
    pareto_alts: list[dict[str, Any]] = []
    pareto_rejected: list[dict[str, Any]] = []
    chosen_threads = 256
    infeasible = False

    # Precompute rolled-loop register estimator before Pareto tile search
    stencil_nodes = [n for n in group_nodes if roles[n.id][0] == "spatial_stencil"]
    stencil_sigs = [
        (
            n.name,
            n.attrs.get("param_root_ids", ()),
            n.attrs.get("c_in"),
            n.attrs.get("c_out"),
            n.attrs.get("kh"),
            n.attrs.get("kw"),
            n.attrs.get("stride"),
            n.attrs.get("dilation"),
        )
        for n in stencil_nodes
    ]
    n_stencils_tot = len(stencil_nodes)
    n_unique_stencils = len(set(stencil_sigs))
    all_weight_shared = bool(
        n_stencils_tot >= 2
        and n_unique_stencils == 1
        and bool(stencil_nodes[0].attrs.get("param_root_ids"))
    )
    single_r = max(1, roles[stencil_nodes[0].id][1]) if stencil_nodes else 1
    is_sequential_chain = bool(all_weight_shared and halo_r >= n_stencils_tot * single_r)
    rolled_steps = n_stencils_tot if is_sequential_chain else 1
    eff_body_ops = (len(group_nodes) // rolled_steps + 2) if rolled_steps >= 2 else len(group_nodes)
    eff_stencils = 1 if rolled_steps >= 2 else n_stencils_tot
    n_norms = sum(1 for n in group_nodes if roles[n.id][0] == "norm")
    eff_norms = min(n_norms, 2) if rolled_steps >= 2 else n_norms

    def _est_raw_regs(hr: int) -> int:
        return min(255, 24 + eff_body_ops * 5 + eff_stencils * 14 + eff_norms * 8 + hr * 5)

    batch_est = 1
    for n in sink_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4 and int(osh[0]) > 0:
            batch_est = max(batch_est, int(osh[0]))

    if has_spatial_2d and has_4d_nchw:
        def _extent_with_work(th_e: int, tw_e: int) -> tuple[Any, ...]:
            req_h, req_w, hr_v, h_ratio, nh_m, nw_m, csh_m, csw_m = _dag_spatial_tile_extent(
                group_nodes, roles, th_e, tw_e
            )
            w_eff = 0.0
            for nd in group_nodes:
                nh_v = nh_m.get(nd.id, th_e)
                nw_v = nw_m.get(nd.id, tw_e)
                csh_v = csh_m.get(nd.id, 1)
                csw_v = csw_m.get(nd.id, 1)
                nd_ratio = max(1.0, float(nh_v * nw_v) / float(max(1, th_e * csh_v * tw_e * csw_v)))
                w_eff += float(nd.W_fwd) * nd_ratio
            return req_h, req_w, hr_v, h_ratio, nh_m, nw_m, csh_m, csw_m, w_eff

        pareto = solve_2d_tile_pareto(
            h_max=h_max,
            w_max=w_max,
            c_max=c_max,
            batch_size=batch_est,
            n_bufs=n_bufs,
            b_elem=b_elem,
            est_regs_fn=_est_raw_regs,
            extent_fn=_extent_with_work,
            device=device,
            max_regs_per_thread=max_regs_per_thread,
        )
        pareto_alts = pareto["alternatives"]
        pareto_rejected = pareto["rejected"]
        if pareto["feasible"] and pareto["best"] is not None:
            b_row = pareto["best"]
            best_th, best_tw, best_ct = int(b_row["tile_h"]), int(b_row["tile_w"]), int(b_row["tile_c"])
            best_in_h, best_in_w = int(b_row["req_in_h"]), int(b_row["req_in_w"])
            best_halo_ratio = float(b_row["halo_ratio"])
            best_need_h, best_need_w = b_row["nh_m"], b_row["nw_m"]
            best_cum_sh, best_cum_sw = b_row["csh_m"], b_row["csw_m"]
            best_smem_b = float(b_row["smem_b"])
            w_fused_eff = float(b_row["w_eff"])
            chosen_threads = int(b_row["threads"])
        else:
            best_th, best_tw, best_ct = min(h_max, 8), min(w_max, 8), min(c_max, 8)
            best_in_h, best_in_w, _, best_halo_ratio, best_need_h, best_need_w, best_cum_sh, best_cum_sw, w_fused_eff = (
                _extent_with_work(best_th, best_tw)
            )
            best_smem_b = float(n_bufs * best_in_h * best_in_w * best_ct) * b_elem
            if best_smem_b > smem_cta_limit_b:
                infeasible = True
        halo_factor = best_halo_ratio
    else:
        best_th, best_tw, best_ct = 1, 1, min(256, max(1, c_max)) if has_4d_nchw else 256
        best_in_h, best_in_w = 1, 1
        best_smem_b = float(best_ct * n_bufs * 4) * b_elem
        if best_smem_b > smem_cta_limit_b:
            infeasible = True
        halo_factor = 1.0
        w_fused_eff = float(sum(nd.W_fwd for nd in group_nodes))

    raw_est_regs = _est_raw_regs(halo_r)
    occ_rep = compute_sm_occupancy(raw_est_regs, chosen_threads, best_smem_b, device)
    est_regs = int(occ_rep["quantized_regs_per_thread"])
    if occ_rep["infeasible"] or best_smem_b > smem_limit_b:
        infeasible = True
        est_occ = 0.0
    else:
        est_occ = float(occ_rep["occupancy_pct"]) if occ_rep["occupancy_pct"] is not None else 50.0

    spill_risk = "high" if (est_regs >= 160 or est_regs > int(max_regs_per_thread)) else ("medium" if est_regs >= 112 else "low")

    return {
        "has_spatial_2d": bool(has_spatial_2d and has_4d_nchw),
        "tile_h": best_th,
        "tile_w": best_tw,
        "tile_c": best_ct,
        "num_warps": chosen_threads // 32,
        "req_in_h": best_in_h,
        "req_in_w": best_in_w,
        "halo_radius": halo_r,
        "rolled_loop_steps": rolled_steps,
        "halo_compute_overhead_pct": round(max(0.0, (halo_factor - 1.0) * 100.0), 1),
        "w_fused_eff": w_fused_eff,
        "est_smem_kb": round(best_smem_b / 1024.0, 2),
        "est_regs_per_thread": est_regs,
        "est_occupancy_pct": round(est_occ, 1),
        "occupancy_limiter": occ_rep["limiting_resource"],
        "next_reg_cliff_down": occ_rep["next_reg_cliff_down"],
        "register_spill_risk": spill_risk,
        "infeasible": infeasible,
        "alternative_tiles": pareto_alts,
        "rejected_tiles": pareto_rejected,
    }


def _find_on_the_fly_recompute(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
) -> list[str]:
    """Identify pure, deterministic lightweight pointwise/norm ops inside a fused kernel worth recomputing vs HBM spill."""
    bw = max(1e9, float(device.BW))
    f_alu = max(1e9, float(device.peak_flops("fp32")))
    out: list[str] = []
    for n in group_nodes:
        if not _is_pure_deterministic_op(n):
            continue
        role, _r = roles[n.id]
        if role not in ("pointwise", "norm"):
            continue
        ob = float(n.attrs.get("out_bytes", 0.0))
        if ob < 64e3:
            continue
        t_remat = float(n.W_fwd) / f_alu
        t_hbm_rw = (2.0 * ob) / bw
        if t_remat < t_hbm_rw * 0.65:
            out.append(f"{n.name}#{n.id}")
    return out[:6]


def _compatible_cublas_siblings(a: OpNode, b: OpNode) -> bool:
    """Return True iff `a` and `b` are compatible horizontal cuBLAS sibling projections on the exact same input view."""
    sig_a = a.attrs.get("input_root_sig")
    sig_b = b.attrs.get("input_root_sig")
    if sig_a is None or sig_b is None or sig_a != sig_b:
        return False
    # Both must be linear or 1x1 conv projections with matching reduction/batch dimensions
    is_lin_a = bool(a.attrs.get("is_linear"))
    is_lin_b = bool(b.attrs.get("is_linear"))
    is_1x1_a = bool(a.attrs.get("is_pointwise_1x1"))
    is_1x1_b = bool(b.attrs.get("is_pointwise_1x1"))
    if is_lin_a and is_lin_b:
        return (
            a.attrs.get("batch") == b.attrs.get("batch")
            and a.attrs.get("m") == b.attrs.get("m")
            and a.attrs.get("k") == b.attrs.get("k")
        )
    if is_1x1_a and is_1x1_b:
        return (
            a.attrs.get("batch") == b.attrs.get("batch")
            and a.attrs.get("c_in") == b.attrs.get("c_in")
            and a.attrs.get("h_out") == b.attrs.get("h_out")
            and a.attrs.get("w_out") == b.attrs.get("w_out")
        )
    return False


# ---------------------------------------------------------------------------
# 4. Joint Forward + Backward Blueprint & Checkmate Rematerialization Engine
# ---------------------------------------------------------------------------

_PURE_LINEAR_DX_OPS = frozenset({
    "fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "rfft2", "irfft2",
    "fftn", "ifftn", "rfftn", "irfftn",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft",
    "fft_fft2", "fft_ifft2", "fft_rfft2", "fft_irfft2",
    "fft_fftn", "fft_ifftn", "fft_rfftn", "fft_irfftn",
    "_fft_r2c", "_fft_c2r", "_fft_c2c",
    "upsample_bilinear2d", "upsample_nearest2d", "upsample_bicubic2d",
    "upsample_linear1d", "upsample_trilinear3d", "interpolate",
    "avg_pool2d", "avg_pool1d", "adaptive_avg_pool2d",
    "add", "sub", "rsub", "neg", "sum", "mean",
    "cat", "stack", "flip", "roll", "repeat", "repeat_interleave",
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad1d", "replication_pad2d", "replication_pad3d",
    "clone", "contiguous", "to", "_to_copy", "type_as",
})

_OUTPUT_SUFFICIENT_OPS = frozenset({
    "sigmoid", "tanh", "relu", "softmax", "_softmax", "_safe_softmax", "_log_softmax",
})


def _op_needs_input_for_dx(nd: OpNode) -> bool:
    """Return True iff computing `dX` for `nd` requires saving/recomputing a forward activation tensor."""
    nm = nd.name.lower()
    if nm in _PURE_LINEAR_DX_OPS or _is_fft_op(nd):
        return False
    if nm in ("native_dropout", "_fused_dropout"):
        return False
    if nm == "native_batch_norm" and not bool(nd.attrs.get("bn_training", True)):
        return False
    if nm == "mul":
        if (
            nd.attrs.get("scalar_val") is not None
            or nd.attrs.get("const_tensor_pos") is not None
            or int(nd.attrs.get("n_tensor_inputs", 1) or 1) <= 1
        ):
            return False
        return True
    if nm in ("div", "true_divide"):
        n_tin = int(nd.attrs.get("n_tensor_inputs", 1) or 1)
        if n_tin <= 1:
            # tensor / scalar (pos_scalar_idx == 1) needs no save; scalar / tensor (pos_scalar_idx == 0) MUST save denominator!
            psi = nd.attrs.get("pos_scalar_idx")
            return psi == 0
        ctp = nd.attrs.get("const_tensor_pos")
        if ctp == 1:
            return False
        return True
    if nd.kind == "conv" or "conv" in nm:
        return False
    if nd.kind == "gemm" or nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        # Param-bearing projections compute `dX = dY @ W` (needs W, not X); activation x activation matmul needs operands!
        if nm == "linear":
            return False
        if nm in ("addmm", "baddbmm", "mm", "bmm", "matmul"):
            act_ops = nd.attrs.get("act_gemm_operands")
            if isinstance(act_ops, (tuple, list)) and len(act_ops) == 2:
                return bool(act_ops[0] and act_ops[1])
        if nd.attrs.get("is_linear", False) or bool(nd.attrs.get("param_root_ids")):
            return False
        return True
    return True


def _op_needs_input_for_dw(nd: OpNode) -> bool:
    """Return True iff computing `dW` for `nd` requires the forward input activation `X`."""
    if not nd.requires_grad_param:
        return False
    nm = nd.name.lower()
    if nm in ("add", "sub", "rsub", "neg") or nm in _PURE_LINEAR_DX_OPS or _is_fft_op(nd):
        return False
    if nd.kind == "gemm" or nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        if "weight_requires_grad" in nd.attrs:
            return bool(nd.attrs["weight_requires_grad"])
        if nd.W_bwd_dw <= 0.0:
            return False
        k_dim = int(nd.attrs.get("k", 1) or 1)
        m_dim = int(nd.attrs.get("m", 1) or 1)
        n_dim = int(nd.attrs.get("n", 1) or 1)
        b_dim = int(nd.attrs.get("batch", 1) or 1)
        if k_dim >= 2 and nd.W_bwd_dw < 1.5 * float(b_dim * m_dim * n_dim * k_dim):
            return False
        return True
    if nd.kind == "conv" or "conv" in nm:
        if "weight_requires_grad" in nd.attrs:
            return bool(nd.attrs["weight_requires_grad"])
        return nd.W_bwd_dw > 0.0
    if any(tok in nm for tok in _NORM_TOKENS):
        return True
    # Any non-linear / multiplicative / power op with a trainable parameter needs primal activation regardless of FLOP counter!
    return True


def _node_primary_out_bytes(nd: OpNode) -> float:
    """Return byte size of the primary output tensor `t{nd.id}` (excluding auxiliary dropout masks / BN save stats)."""
    return float(nd.attrs.get("primary_out_bytes", nd.attrs.get("out_bytes", 0.0)))


def _op_needs_param_for_dw(nd: OpNode) -> bool:
    """Return True iff computing `dW` for `nd` requires reading the parameter primal `W` itself (e.g. `pow(x, p)`)."""
    nm = nd.name.lower()
    if nm == "pow":
        return True
    if nm in ("exp", "exp2", "sin", "cos", "tan", "tanh", "sigmoid", "gelu", "silu", "div", "true_divide"):
        return bool(nd.requires_grad_param)
    return False


def _op_required_operand_indices(
    nd: OpNode,
    *,
    need_dx: bool,
    need_dw: bool,
    output_already_materialized: bool = False,
) -> dict[str, Any]:
    """Return exact operand indices (activations + module buffer primals) and auxiliary mandatory saves for backward."""
    nm = nd.name.lower()
    in_parents = nd.attrs.get("input_parents") or ()
    n_in = len(in_parents)
    op_cg = nd.attrs.get("operand_carries_grad") or ()
    op_is_p = nd.attrs.get("operand_is_param") or ()
    op_is_buf = nd.attrs.get("operand_is_buffer") or ()
    op_is_diff = nd.attrs.get("operand_is_diff_dtype") or ()

    def _cg(i: int) -> bool:
        return bool(op_cg[i]) if i < len(op_cg) else bool(need_dx or need_dw)

    def _is_p(i: int) -> bool:
        return bool(op_is_p[i]) if i < len(op_is_p) else False

    def _is_buf(i: int) -> bool:
        return bool(op_is_buf[i]) if i < len(op_is_buf) else False

    def _is_act(i: int) -> bool:
        return (0 <= i < n_in) and (not _is_p(i)) and (not _is_buf(i))

    def _is_nonparam(i: int) -> bool:
        return (0 <= i < n_in) and (not _is_p(i))

    def _want_grad(i: int) -> bool:
        if not _cg(i):
            return False
        if need_dx and need_dw:
            return True
        if need_dx:
            return (not _is_p(i)) and (not _is_buf(i))
        return _is_p(i)

    save_idxs: set[int] = set()
    buf_idxs: set[int] = set()
    use_out_primal = False
    extra_mandatory: list[tuple[str, Sequence[int], float, str]] = []

    def _mark_primal(i: int) -> None:
        if _is_act(i):
            save_idxs.add(i)
        elif _is_nonparam(i) and _is_buf(i):
            buf_idxs.add(i)

    if not need_dx and not need_dw:
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in ("native_dropout", "_fused_dropout"):
        dp = float(nd.attrs.get("dropout_p", 0.0) or 0.0)
        dtr = bool(nd.attrs.get("dropout_train", True))
        if dp > 0.0 and dtr:
            m_sh = nd.attrs.get("dropout_mask_shape") or nd.attrs.get("out_shape") or ()
            m_b = float(nd.attrs.get("dropout_mask_bytes", 0.0) or 0.0)
            if m_b <= 0.0 and m_sh:
                m_b = float(math.prod(int(s) for s in m_sh))
            extra_mandatory.append(
                (f"t{nd.id}_mask", m_sh, m_b, "mandatory boolean dropout mask for exact backward replay")
            )
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm == "native_batch_norm":
        bn_tr = bool(nd.attrs.get("bn_training", True))
        if bn_tr:
            _mark_primal(0)
            st_sh = nd.attrs.get("bn_stats_shape") or ()
            st_b = float(nd.attrs.get("bn_save_stats_bytes", 0.0) or 0.0)
            if st_b <= 0.0:
                osh_bn = nd.attrs.get("out_shape") or ()
                c_bn = int(osh_bn[1]) if len(osh_bn) >= 2 else 1
                st_sh = (c_bn,)
                st_b = float(2 * c_bn * 4)
            extra_mandatory.append(
                (f"t{nd.id}_bn_stats", st_sh, st_b, "mandatory training BatchNorm saved (mean, invstd) stats")
            )
        elif need_dw and bool(nd.attrs.get("bn_weight_requires_grad", True)):
            _mark_primal(0)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in ("index_select", "gather", "take", "embedding"):
        # Needs integer index operand(s) saved (whether dynamic activation or registered buffer!)
        for i in range(n_in):
            if _is_nonparam(i) and (i < len(op_is_diff) and not op_is_diff[i]):
                _mark_primal(i)
        if not save_idxs and not buf_idxs and n_in >= 2 and _is_nonparam(1):
            _mark_primal(1)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in _PURE_LINEAR_DX_OPS or _is_fft_op(nd):
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm == "where":
        _mark_primal(0)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in ("masked_fill", "masked_fill_"):
        _mark_primal(1)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in ("div", "true_divide"):
        n_tin = int(nd.attrs.get("n_tensor_inputs", n_in) or n_in)
        if n_tin <= 1:
            if nd.attrs.get("pos_scalar_idx") == 0 and _want_grad(0):
                _mark_primal(0)
        else:
            ctp = nd.attrs.get("const_tensor_pos")
            if ctp == 1:
                pass
            elif ctp == 0:
                if _want_grad(1):
                    _mark_primal(1)
            else:
                if _want_grad(0):
                    _mark_primal(1)
                if _want_grad(1):
                    _mark_primal(0)
                    _mark_primal(1)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm == "mul":
        n_tin = int(nd.attrs.get("n_tensor_inputs", n_in) or n_in)
        if n_tin >= 2 and nd.attrs.get("const_tensor_pos") is None:
            if _want_grad(0):
                _mark_primal(1)
            if _want_grad(1):
                _mark_primal(0)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm == "pow":
        n_tin = int(nd.attrs.get("n_tensor_inputs", n_in) or n_in)
        if n_tin <= 1:
            sc_args = nd.attrs.get("scalar_args") or ()
            exp_val = sc_args[0] if sc_args else None
            if exp_val not in (0, 1, 0.0, 1.0) and _want_grad(0):
                _mark_primal(0)
        else:
            if _want_grad(0) or _want_grad(1):
                _mark_primal(0)
                _mark_primal(1)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nd.kind == "gemm" or nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        if nm == "linear":
            if need_dw and _op_needs_input_for_dw(nd):
                _mark_primal(0)
        elif n_in >= 2:
            i0, i1 = n_in - 2, n_in - 1
            if _want_grad(i0):
                _mark_primal(i1)
            if _want_grad(i1):
                _mark_primal(i0)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nd.kind == "conv" or "conv" in nm:
        if need_dw and _op_needs_input_for_dw(nd):
            _mark_primal(0)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in _OUTPUT_SUFFICIENT_OPS and need_dx and not need_dw and output_already_materialized:
        use_out_primal = True
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": use_out_primal,
            "extra_mandatory_saves": extra_mandatory,
        }

    if any(tok in nm for tok in _NORM_TOKENS):
        _mark_primal(0)
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    # Default non-linear op: save all non-param operands (activations in saved_activations, buffers as buffer primals)
    for i in range(n_in):
        _mark_primal(i)
    return {
        "save_operand_indices": save_idxs,
        "buffer_primal_indices": buf_idxs,
        "use_output_primal": False,
        "extra_mandatory_saves": extra_mandatory,
    }


def _op_is_recomputable(nd: OpNode) -> bool:
    """Return True iff `nd` is deterministic and side-effect-free enough to rematerialize in backward."""
    nm = nd.name.lower()
    if nm in _IMPURE_OPS or nd.attrs.get("is_inplace", False) or nd.attrs.get("is_host_sync", False):
        return False
    if nd.kind in ("scatter_atomic", "linalg_decomp"):
        return False
    if "dropout" in nm or "bernoulli" in nm or "rand" in nm:
        return False
    if "batch_norm" in nm and bool(nd.attrs.get("bn_training", True)):
        return False
    if nd.attrs.get("is_custom_op", False) and not bool(nd.attrs.get("recomputable", False)):
        return False
    return True


def _backward_adjoint_op_name(fwd_op: str | OpNode, *, is_dw: bool = False) -> str:
    """Map forward ATen op/node to its accurate reverse-mode adjoint operator name."""
    if isinstance(fwd_op, OpNode):
        nd_obj: OpNode | None = fwd_op
        op_str = fwd_op.name
    else:
        nd_obj = None
        op_str = str(fwd_op)
    nm = op_str.lower()
    if nm in ("fft_rfft2", "rfft2", "_fft_r2c", "fft_rfft", "rfft", "fft_rfftn", "rfftn"):
        ndim = int(nd_obj.attrs.get("fft_ndim", 1 if nm in ("fft_rfft", "rfft") else 2)) if nd_obj is not None else (1 if nm in ("fft_rfft", "rfft") else 2)
        return f"cuFFT_irfft{ndim}"
    if nm in ("fft_irfft2", "irfft2", "_fft_c2r", "fft_irfft", "irfft", "fft_irfftn", "irfftn"):
        ndim = int(nd_obj.attrs.get("fft_ndim", 1 if nm in ("fft_irfft", "irfft") else 2)) if nd_obj is not None else (1 if nm in ("fft_irfft", "irfft") else 2)
        return f"cuFFT_rfft{ndim}"
    if nm in ("_fft_c2c", "fft_fft", "fft_fft2", "fft_ifft", "fft_ifft2"):
        ndim = int(nd_obj.attrs.get("fft_ndim", 2 if "2" in nm else 1)) if nd_obj is not None else (2 if "2" in nm else 1)
        is_fwd_c2c = bool(nd_obj.attrs.get("fft_forward", "ifft" not in nm)) if nd_obj is not None else ("ifft" not in nm)
        return f"cuFFT_ifft{ndim}" if is_fwd_c2c else f"cuFFT_fft{ndim}"
    if "fft" in nm:
        return f"cuFFT_{nm}_bwd"
    if nm == "mul" and nd_obj is not None and bool(nd_obj.attrs.get("is_complex", False)):
        return "conj_mul_dW" if is_dw else "conj_mul_bwd(conj(W))"
    if "upsample" in nm or any(tok in nm for tok in _RESAMPLE_UP_NAMES):
        u_mode = str(nd_obj.attrs.get("upsample_mode", "")) if nd_obj is not None else ""
        if not u_mode:
            if "nearest_exact" in nm:
                u_mode = "nearest-exact"
            elif "nearest" in nm:
                u_mode = "nearest"
            elif "bicubic" in nm:
                u_mode = "bicubic"
            elif "trilinear" in nm:
                u_mode = "trilinear"
            elif "linear" in nm and "bilinear" not in nm:
                u_mode = "linear"
            else:
                u_mode = "bilinear"
        mode_map = {
            "nearest": "NearestUpBwd",
            "nearest-exact": "NearestExactUpBwd",
            "bilinear": "BilinearUpBwd",
            "bicubic": "BicubicUpBwd",
            "linear": "LinearUp1dBwd",
            "trilinear": "TrilinearUp3dBwd",
        }
        return mode_map.get(u_mode, "BilinearUpBwd")
    if "avg_pool" in nm:
        return "avg_pool2d_bwd"
    if "max_pool" in nm:
        return "max_pool2d_bwd"
    if "conv" in nm:
        if nd_obj is not None and not nd_obj.attrs.get("is_depthwise", False):
            return "Conv_dW" if is_dw else "Conv_dX"
        return "DWConv_dW" if is_dw else "DWConv_dX"
    if nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        return f"{op_str}_dW" if is_dw else f"{op_str}_dX"
    return f"{op_str}_dW" if is_dw else f"{op_str}_bwd"


def _dag_spatial_tile_extent_backward(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    dx_tile_h: int,
    dx_tile_w: int,
) -> tuple[int, int, int, float, dict[int, int], dict[int, int]]:
    """Compute exact backward transposed-halo `dY` tile extent required to produce a `(dx_tile_h, dx_tile_w)` `dX` tile.

    For a forward strided stencil `i = s * j - pad + d * r`, `r in [0, k - 1]`, producing `nh` contiguous `dX`
    rows requires `((nh - 1) + (eff_k - 1)) // s + 1` contiguous `dY` rows (clipped to `dY`'s spatial size).
    For a forward upsample with scale `(sh, sw)` and interpolation support radius `supp`, producing `nh` `dX`
    rows gathers from `min(H_out, ceil(nh * sh) + 2 * supp)` `dY` rows.
    """
    in_set = {n.id for n in group_nodes}
    ordered = sorted(group_nodes, key=lambda x: x.id)
    entry_ids = {n.id for n in ordered if not any(p in in_set for p in n.parents)}
    if not entry_ids and ordered:
        entry_ids = {ordered[0].id}
    # Initialize ONLY entry nodes to `(dx_tile_h, dx_tile_w)` so strided contraction is never clobbered by downstream pointwise ops!
    need_h: dict[int, int] = {n.id: (dx_tile_h if n.id in entry_ids else 0) for n in ordered}
    need_w: dict[int, int] = {n.id: (dx_tile_w if n.id in entry_ids else 0) for n in ordered}
    path_r: dict[int, int] = {n.id: 0 for n in ordered}

    max_dy_h = 0
    max_dy_w = 0
    max_r = 0
    max_halo_ratio = 1.0

    for nd in ordered:
        cur_h = need_h[nd.id] if need_h[nd.id] > 0 else dx_tile_h
        cur_w = need_w[nd.id] if need_w[nd.id] > 0 else dx_tile_w
        cur_r = path_r[nd.id]
        r_kind = roles[nd.id][0]
        if r_kind == "spatial_stencil":
            kh = int(nd.attrs.get("kh", 3))
            kw = int(nd.attrs.get("kw", 3))
            sh = max(1, int(nd.attrs.get("stride_h", 1)))
            sw = max(1, int(nd.attrs.get("stride_w", 1)))
            dh = max(1, int(nd.attrs.get("dilation_h", 1)))
            dw = max(1, int(nd.attrs.get("dilation_w", 1)))
            eff_kh = (kh - 1) * dh + 1
            eff_kw = (kw - 1) * dw + 1
            dy_h = ((max(1, cur_h) - 1) + (eff_kh - 1)) // sh + 1
            dy_w = ((max(1, cur_w) - 1) + (eff_kw - 1)) // sw + 1
            h_out_cap = int(nd.attrs.get("h_out", 0) or 0)
            w_out_cap = int(nd.attrs.get("w_out", 0) or 0)
            if h_out_cap > 0:
                dy_h = min(dy_h, h_out_cap)
            if w_out_cap > 0:
                dy_w = min(dy_w, w_out_cap)
            nxt_r = cur_r + max(eff_kh // 2, eff_kw // 2)
            base_dy_area = float(max(1, math.ceil(cur_h / float(sh)) * math.ceil(cur_w / float(sw))))
        elif r_kind == "resample_up":
            in_sp = nd.attrs.get("upsample_in_spatial") or ()
            out_sp = nd.attrs.get("upsample_out_spatial") or ()
            if not in_sp:
                in_shs = nd.attrs.get("in_shapes") or ()
                if in_shs and len(in_shs[0]) >= 3:
                    in_sp = tuple(int(s) for s in in_shs[0][2:])
            if not out_sp:
                osh_u = nd.attrs.get("out_shape") or ()
                if len(osh_u) >= 3:
                    out_sp = tuple(int(s) for s in osh_u[2:])
            u_mode = str(nd.attrs.get("upsample_mode", "bilinear"))
            supp_pad = 0 if "nearest" in u_mode else (2 if "bicubic" in u_mode else 1)
            if len(in_sp) >= 2 and len(out_sp) >= 2 and in_sp[-2] > 0 and in_sp[-1] > 0:
                sh_up = float(out_sp[-2]) / float(in_sp[-2])
                sw_up = float(out_sp[-1]) / float(in_sp[-1])
                dy_h = min(int(out_sp[-2]), int(math.ceil(cur_h * sh_up)) + 2 * supp_pad)
                dy_w = min(int(out_sp[-1]), int(math.ceil(cur_w * sw_up)) + 2 * supp_pad)
                base_dy_area = float(max(1, int(math.ceil(cur_h * sh_up)) * int(math.ceil(cur_w * sw_up))))
            elif len(in_sp) == 1 and len(out_sp) == 1 and in_sp[0] > 0:
                sw_up = float(out_sp[0]) / float(in_sp[0])
                dy_h = cur_h
                dy_w = min(int(out_sp[0]), int(math.ceil(cur_w * sw_up)) + 2 * supp_pad)
                base_dy_area = float(max(1, cur_h * int(math.ceil(cur_w * sw_up))))
            else:
                dy_h, dy_w = cur_h, cur_w
                base_dy_area = float(max(1, cur_h * cur_w))
            nxt_r = cur_r + supp_pad
        else:
            dy_h, dy_w = cur_h, cur_w
            nxt_r = cur_r
            base_dy_area = float(max(1, cur_h * cur_w))

        max_dy_h = max(max_dy_h, dy_h)
        max_dy_w = max(max_dy_w, dy_w)
        max_r = max(max_r, nxt_r)
        max_halo_ratio = max(max_halo_ratio, float(dy_h * dy_w) / max(1.0, base_dy_area))
        need_h[nd.id] = dy_h
        need_w[nd.id] = dy_w
        # Propagate strictly forward to internal children
        for child in ordered:
            if nd.id in child.parents:
                if dy_h > need_h[child.id]:
                    need_h[child.id] = dy_h
                if dy_w > need_w[child.id]:
                    need_w[child.id] = dy_w
                if nxt_r > path_r[child.id]:
                    path_r[child.id] = nxt_r

    sink_ids = {n.id for n in ordered if not any(n.id in c.parents for c in ordered)}
    if sink_ids:
        req_dy_h = max(need_h[sid] for sid in sink_ids)
        req_dy_w = max(need_w[sid] for sid in sink_ids)
    else:
        req_dy_h = max(1, max_dy_h)
        req_dy_w = max(1, max_dy_w)
    return req_dy_h, req_dy_w, max_r, max_halo_ratio, need_h, need_w


def _solve_2d_sram_tile_backward(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    fwd_tile_info: dict[str, Any],
    *,
    max_regs_per_thread: int = 128,
) -> dict[str, Any]:
    """Independent 2D/3D SRAM halo backward solver tiling over the `dX` spatial grid with exact transposed-halo extents."""
    has_resample_in_g = any(roles[n.id][0] == "resample_up" for n in group_nodes)
    has_spatial_2d = bool(fwd_tile_info.get("has_spatial_2d", False) or has_resample_in_g)
    halo_r = int(fwd_tile_info.get("halo_radius", 0))
    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_target_b = smem_limit_b * 0.85

    in_set = {n.id for n in group_nodes}
    entry_nodes = [n for n in group_nodes if not any(p in in_set for p in n.parents)] or group_nodes

    # Tile over the actual dX grid (input spatial shape of entry nodes, supporting 4D and 5D!)
    d_max, h_max, w_max, c_max = 0, 0, 0, 0
    for n in entry_nodes:
        for ish in n.attrs.get("in_shapes", ()):
            if len(ish) == 5:
                d_max = max(d_max, int(ish[2]))
                h_max = max(h_max, int(ish[3]))
                w_max = max(w_max, int(ish[4]))
                c_max = max(c_max, int(ish[1]))
            elif len(ish) == 4:
                h_max = max(h_max, int(ish[2]))
                w_max = max(w_max, int(ish[3]))
                c_max = max(c_max, int(ish[1]))
            elif len(ish) == 3 and has_resample_in_g:
                h_max = max(h_max, 1)
                w_max = max(w_max, int(ish[2]))
                c_max = max(c_max, int(ish[1]))
    for n in group_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 5:
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                d_max = max(d_max, int(osh[2]))
                h_max = max(h_max, int(osh[3]))
                w_max = max(w_max, int(osh[4]))
        elif len(osh) == 4:
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                h_max = max(h_max, int(osh[2]))
                w_max = max(w_max, int(osh[3]))
    h_max = max(1, h_max)
    w_max = max(1, w_max)
    c_max = max(1, c_max)

    # Track 3D depth extent if present (e.g. trilinear3d upsample)
    tile_d = min(d_max, 8) if d_max > 0 else 0
    req_in_d = tile_d
    if d_max > 0:
        for nd in group_nodes:
            if roles[nd.id][0] == "resample_up":
                in_sp = nd.attrs.get("upsample_in_spatial") or ()
                out_sp = nd.attrs.get("upsample_out_spatial") or ()
                if len(in_sp) == 3 and len(out_sp) == 3 and in_sp[0] > 0:
                    sd_up = float(out_sp[0]) / float(in_sp[0])
                    u_m = str(nd.attrs.get("upsample_mode", "trilinear"))
                    supp_d = 0 if "nearest" in u_m else 1
                    req_in_d = min(int(out_sp[0]), int(math.ceil(tile_d * sd_up)) + 2 * supp_d)

    n_bufs_bwd = 5 if halo_r >= 2 else 4
    best_th, best_tw, best_ct, best_smem_b = 16, 16, 16, 0.0
    best_in_h, best_in_w = 16, 16
    best_halo_ratio = 1.0
    best_need_h: dict[int, int] = {}
    best_need_w: dict[int, int] = {}
    infeasible = False

    if has_spatial_2d:
        for cap_b in (smem_target_b, smem_limit_b):
            for th, tw in ((32, 32), (32, 16), (16, 16), (16, 8), (8, 8)):
                th_e = min(h_max, th)
                tw_e = min(w_max, tw)
                req_h, req_w, _, h_ratio, nh_m, nw_m = _dag_spatial_tile_extent_backward(
                    group_nodes, roles, th_e, tw_e
                )
                # SMEM holds both dY input tile (req_h x req_w) and dX/primal staging (th_e x tw_e)
                smem_h = max(req_h, th_e)
                smem_w = max(req_w, tw_e)
                d_mult = max(1, max(req_in_d, tile_d)) if d_max > 0 else 1
                for ct in (64, 32, 16, 8):
                    ct_e = min(c_max, ct)
                    need = float(n_bufs_bwd * d_mult * smem_h * smem_w * ct_e) * b_elem
                    if need <= cap_b:
                        best_th, best_tw, best_ct, best_smem_b = th_e, tw_e, ct_e, need
                        best_in_h, best_in_w = req_h, req_w
                        best_halo_ratio = h_ratio
                        best_need_h, best_need_w = nh_m, nw_m
                        break
                if best_smem_b > 0.0:
                    break
            if best_smem_b > 0.0:
                break
        if best_smem_b == 0.0:
            best_th, best_tw, best_ct = min(h_max, 8), min(w_max, 8), min(c_max, 8)
            best_in_h, best_in_w, _, best_halo_ratio, best_need_h, best_need_w = (
                _dag_spatial_tile_extent_backward(group_nodes, roles, best_th, best_tw)
            )
            smem_h = max(best_in_h, best_th)
            smem_w = max(best_in_w, best_tw)
            d_mult = max(1, max(req_in_d, tile_d)) if d_max > 0 else 1
            best_smem_b = float(n_bufs_bwd * d_mult * smem_h * smem_w * best_ct) * b_elem
            if best_smem_b > smem_limit_b:
                infeasible = True
        w_dx_eff = 0.0
        for nd in group_nodes:
            nh_v = best_need_h.get(nd.id, best_th)
            nw_v = best_need_w.get(nd.id, best_tw)
            if roles[nd.id][0] == "resample_up":
                in_sp = nd.attrs.get("upsample_in_spatial") or ()
                out_sp = nd.attrs.get("upsample_out_spatial") or ()
                if len(in_sp) >= 2 and len(out_sp) >= 2 and in_sp[-2] > 0 and in_sp[-1] > 0:
                    base_a = float(
                        max(1, int(math.ceil(best_th * float(out_sp[-2]) / float(in_sp[-2]))) * int(math.ceil(best_tw * float(out_sp[-1]) / float(in_sp[-1]))))
                    )
                else:
                    base_a = float(max(1, best_th * best_tw))
            else:
                sh_v = max(1, int(nd.attrs.get("stride_h", 1)))
                sw_v = max(1, int(nd.attrs.get("stride_w", 1)))
                base_a = float(max(1, math.ceil(best_th / float(sh_v)) * math.ceil(best_tw / float(sw_v))))
            nd_ratio = max(1.0, float(nh_v * nw_v) / base_a)
            w_dx_eff += float(nd.W_bwd_dx) * nd_ratio
    else:
        best_th, best_tw, best_ct = 1, 1, min(256, max(1, c_max))
        best_in_h, best_in_w = 1, 1
        best_smem_b = float(best_ct * n_bufs_bwd * 4) * b_elem
        if best_smem_b > smem_limit_b:
            infeasible = True
        w_dx_eff = float(sum(nd.W_bwd_dx for nd in group_nodes))

    fwd_regs = int(fwd_tile_info.get("est_regs_per_thread", 32))
    raw_regs_bwd = max(36, int(round(fwd_regs * 1.5)) + 16)
    threads = 256
    max_warps_sm = float(_max_warps_per_sm(device))
    reg_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    max_ctas_reg = 0 if raw_regs_bwd > 255 else (reg_words // max(1, raw_regs_bwd * threads))
    max_ctas_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_reg, max_ctas_smem)
    if resident_ctas <= 0 or best_smem_b > smem_limit_b or raw_regs_bwd > 255:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (threads // 32)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)

    spill_risk = "high" if (raw_regs_bwd >= 160 or raw_regs_bwd > int(max_regs_per_thread)) else ("medium" if raw_regs_bwd >= 112 else "low")
    out_tile: dict[str, Any] = {
        "has_spatial_2d": has_spatial_2d,
        "tile_h": best_th,
        "tile_w": best_tw,
        "tile_c": best_ct,
        "req_in_h": best_in_h,
        "req_in_w": best_in_w,
        "halo_radius": halo_r,
        "rolled_loop_steps": int(fwd_tile_info.get("rolled_loop_steps", 1)),
        "halo_compute_overhead_pct": round(max(0.0, (best_halo_ratio - 1.0) * 100.0), 1),
        "w_bwd_dx_eff": w_dx_eff,
        "est_smem_kb": round(best_smem_b / 1024.0, 2),
        "est_regs_per_thread": raw_regs_bwd,
        "est_occupancy_pct": round(est_occ, 1),
        "register_spill_risk": spill_risk,
        "infeasible": infeasible,
    }
    if d_max > 0:
        out_tile["tile_d"] = tile_d
        out_tile["req_in_d"] = req_in_d
    return out_tile


def _solve_flash_attention_backward_contracts(
    fkc: KernelContract,
    attn: dict[str, Any],
    device: GPU,
    b_elem: float,
    dtype: str,
    knodes: list[OpNode],
    *,
    max_regs_per_thread: int = 128,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, float]], dict[str, str]]:
    """Synthesize FlashAttention backward contracts: explicit `B_K*_prep` (D=rowsum(dO*O)), `B_K*_bwd`,
    and deterministic partial-reduction kernels (`B_K*_dq_reduce`, `B_K*_kv_reduce`, `B_K*_mask_reduce`).

    Returns `(bwd_dicts, internal_edges, raw_work_by_kid, operand_producers)`.
    """
    from .ptx_verify import _CANON_DTYPE

    kid_f = fkc.kernel_id
    prep_id = f"B_{kid_f}_prep"
    bwd_id = f"B_{kid_f}_bwd"
    dq_red_id = f"B_{kid_f}_dq_reduce"
    kv_red_id = f"B_{kid_f}_kv_reduce"
    mask_red_id = f"B_{kid_f}_mask_reduce"

    batch_prod = max(0, int(attn.get("batch", 1)))
    b_h = max(0, int(attn.get("b_heads", 0)))
    h_q = max(0, int(attn.get("h_q", 0)))
    h_kv = max(0, int(attn.get("h_kv", h_q)))
    h_k = max(0, int(attn.get("h_k", h_kv)))
    h_v = max(0, int(attn.get("h_v", h_kv)))
    kv_heads_total = max(0, int(attn.get("kv_heads_total", batch_prod * h_kv if h_kv > 0 else b_h)))
    k_heads_total = max(0, int(attn.get("k_heads_total", kv_heads_total)))
    v_heads_total = max(0, int(attn.get("v_heads_total", kv_heads_total)))
    n_q = max(0, int(attn.get("n_q", 0)))
    n_kv = max(0, int(attn.get("n_kv", 0)))
    d_qk = max(0, int(attn.get("d_qk", 0)))
    d_v = max(0, int(attn.get("d_v", 0)))
    is_causal = bool(attn.get("is_causal", False))
    causal_alignment = str(attn.get("causal_alignment", "top_left"))
    ws_raw = attn.get("window_size")
    window_size = (
        (int(ws_raw[0]), int(ws_raw[1]))
        if isinstance(ws_raw, (tuple, list)) and len(ws_raw) == 2
        else (-1, -1)
    )
    has_bias = bool(attn.get("has_bias", False))
    has_attn_mask = bool(attn.get("has_attn_mask", False))
    attn_mask_bytes = float(attn.get("attn_mask_bytes", 0.0))
    attn_mask_is_float = bool(attn.get("attn_mask_is_float", has_bias))
    attn_mask_is_bool = bool(attn.get("attn_mask_is_bool", False))
    attn_mask_carries_grad = bool(attn.get("attn_mask_carries_grad", False))
    attn_mask_shape = attn.get("attn_mask_shape")
    dropout_p = float(attn.get("dropout_p", 0.0))
    scale_val = attn.get("scale", None)
    softcap_val = attn.get("softcap", None)
    has_softcap = bool(attn.get("has_softcap", False) or softcap_val is not None)
    score_ops = list(attn.get("score_ops") or ())
    layout = str(attn.get("layout", "bhsd"))
    q_sh = attn.get("q_shape")
    k_sh = attn.get("k_shape")
    v_sh = attn.get("v_shape")
    o_sh = attn.get("out_shape")
    source = str(attn.get("source", "manual_unfused_attention"))

    q_needs_grad = bool(attn.get("q_carries_grad", True))
    k_needs_grad = bool(attn.get("k_carries_grad", True))
    v_needs_grad = bool(attn.get("v_carries_grad", True))
    if layout == "qkvpacked":
        k_needs_grad = q_needs_grad
        v_needs_grad = q_needs_grad
    has_trainable_bias = bool(has_bias and attn_mask_carries_grad)
    has_mask_grad = bool(
        (has_attn_mask and attn_mask_is_float and (not attn_mask_is_bool) and attn_mask_carries_grad)
        or has_trainable_bias
    )
    mask_grad_b = attn_mask_bytes if has_mask_grad else 0.0
    mask_lbl_base = "dBias" if has_trainable_bias else "dMask"

    gqa_k = (h_q // h_k) if (h_q > 0 and h_k > 0 and h_q % h_k == 0) else 1
    gqa_v = (h_q // h_v) if (h_q > 0 and h_v > 0 and h_q % h_v == 0) else 1
    gqa_group = gqa_k if h_k == h_v else max(gqa_k, gqa_v)
    unequal_kv_heads = bool(h_k != h_v)

    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    l2_b = float(device.l2_bytes)
    n_sm = max(1, int(device.sm_count))
    max_warps_sm = float(_max_warps_per_sm(device))
    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_target_b = smem_limit_b * 0.85
    reg_file_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    hbm_fast_bytes = max(float(device.sram_bytes), float(device.sm_sram_bytes))

    q_shape_str = _fmt_shape(q_sh) if q_sh else _fmt_shape((batch_prod, h_q, n_q, d_qk))
    k_shape_str = _fmt_shape(k_sh) if k_sh else _fmt_shape((batch_prod, h_k, n_kv, d_qk))
    v_shape_str = _fmt_shape(v_sh) if v_sh else _fmt_shape((batch_prod, h_v, n_kv, d_v))
    o_shape_str = _fmt_shape(o_sh) if o_sh else _fmt_shape((batch_prod, h_q, n_q, d_v))
    lse_shape = [max(1, batch_prod), max(1, h_q), n_q] if (batch_prod * h_q == b_h and b_h > 0) else [b_h, n_q]
    lse_shape_str = _fmt_shape(lse_shape)
    lse_bytes = float(b_h * n_q) * 4.0

    q_bytes = float(math.prod(int(s) for s in q_sh)) * b_elem if q_sh else float(b_h * n_q * d_qk) * b_elem
    k_bytes = float(math.prod(int(s) for s in k_sh)) * b_elem if k_sh else float(k_heads_total * n_kv * d_qk) * b_elem
    v_bytes = float(math.prod(int(s) for s in v_sh)) * b_elem if v_sh else float(v_heads_total * n_kv * d_v) * b_elem
    o_bytes = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem

    # Empty attention zero-dim guard: charge zero-init writes for every nonempty trainable gradient destination (including mask/bias)!
    if b_h == 0 or n_q == 0 or n_kv == 0 or d_v == 0:
        empty_write_b = 0.0
        empty_outs: list[str] = []
        if layout == "qkvpacked":
            if q_needs_grad:
                empty_write_b += q_bytes if q_bytes > 0.0 else 0.0
                empty_outs.append(f"dQKV {q_shape_str}")
        else:
            if q_needs_grad:
                empty_write_b += q_bytes if q_bytes > 0.0 else 0.0
                empty_outs.append(f"dQ {q_shape_str}")
            if k_needs_grad:
                empty_write_b += k_bytes if k_bytes > 0.0 else 0.0
                empty_outs.append(f"dK {k_shape_str}")
            if v_needs_grad:
                empty_write_b += v_bytes if v_bytes > 0.0 else 0.0
                empty_outs.append(f"dV {v_shape_str}")
        if has_mask_grad:
            empty_write_b += mask_grad_b if mask_grad_b > 0.0 else 0.0
            m_sh_e = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
            empty_outs.append(f"{mask_lbl_base} {m_sh_e} ({_fmt_mb(mask_grad_b)})".replace("  ", " "))
        t_empty_us = max(empty_write_b / bw, tau_g) * 1e6
        empty_note = (
            f"Empty attention tensor (zero-length dimension): zero FLOPs; zero-initializes nonempty gradient "
            f"destinations ({_fmt_mb(empty_write_b)} HBM writes)."
            if empty_write_b > 0.0
            else "Empty attention tensor (zero-length dimension): zero backward FLOPs and zero HBM traffic."
        )
        empty_bwd = KernelContract(
            kernel_id=bwd_id,
            title="FlashAttention Backward (Empty Zero-Init)" if empty_write_b > 0.0 else "FlashAttention Backward (Empty Tensor No-Op)",
            backend="triton_flash_attn_bwd",
            op_ids=list(fkc.op_ids),
            op_names=["flash_attention_bwd"],
            inputs=[f"dO {o_shape_str}"],
            outputs=empty_outs,
            tile_config={
                "B_r": 0, "B_c": 0, "d_qk": d_qk, "d_v": d_v, "n_q": n_q, "n_kv": n_kv,
                "gqa_group": gqa_group, "has_mask_grad": has_mask_grad,
                "emitted_cotangent_tids": [],
            },
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=0,
            est_occupancy_pct=0.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=empty_write_b,
            hbm_bytes_fused=empty_write_b,
            W_GFLOP=0.0,
            T_unfused_us=round(t_empty_us, 3),
            T_fused_us=round(t_empty_us, 3),
            notes=[empty_note],
            fp_error_bound={"status": "unavailable", "reason": "empty attention tensor", "dtype": str(dtype)},
        )
        raw_w_empty = {
            bwd_id: {
                "w_tc": 0.0, "w_alu": 0.0, "w_sfu": 0.0,
                "w_tc_unfused": 0.0, "w_alu_unfused": 0.0, "w_sfu_unfused": 0.0,
                "hbm_fused": empty_write_b, "hbm_unfused": empty_write_b,
                "t_fused_us": t_empty_us, "t_unfused_us": t_empty_us,
            }
        }
        empty_prods = {
            "q": bwd_id if q_needs_grad else "",
            "k": bwd_id if k_needs_grad else "",
            "v": bwd_id if v_needs_grad else "",
            "mask": bwd_id if has_mask_grad else "",
            "terminal": bwd_id,
        }
        return [
            {
                **asdict(empty_bwd),
                "pass_type": "backward",
                "bwd_role": "attn_bwd",
                "critical_path": True,
                "overlappable_with": None,
                "fwd_kernel_id": kid_f,
            }
        ], [], raw_w_empty, empty_prods

    score_bytes = float(b_h * n_q * n_kv) * b_elem

    # Independent FlashAttention backward SMEM + unclamped register pressure solver
    # Match P and dS tile storage precision to b_elem (never pretend FP32 uses 2-byte P/dS!)
    num_stages = 2
    p_ds_elem = max(2.0, float(b_elem))

    def _fa_bwd_smem_need(br_v: int, bc_v: int) -> float:
        return (
            (bc_v * d_qk + bc_v * d_v + num_stages * br_v * d_qk + num_stages * br_v * d_v + br_v * d_qk) * b_elem
            + (2 * br_v * bc_v) * p_ds_elem
            + (2 * br_v) * 4.0
        )

    def _fa_bwd_raw_regs(bc_v: int, threads_v: int) -> int:
        # Exact FP32 accumulator registers per thread for resident dK [Bc, d_qk] + dV [Bc, d_v] plus 48 MMA/index regs
        acc_regs = int(math.ceil(float(bc_v * (d_qk + d_v)) / float(max(1, threads_v))))
        return max(64, acc_regs + 48)

    best_br, best_bc, best_threads, best_smem_b, best_raw_regs = 16, 16, 256, 0.0, 0
    found_feasible = False
    for cap_b in (smem_target_b, smem_limit_b):
        for br in (128, 64, 32, 16):
            for bc in (128, 64, 32, 16):
                need = _fa_bwd_smem_need(br, bc)
                if need > cap_b:
                    continue
                t_cands = (256,) if max(br, bc) >= 64 else (128, 256)
                for tv in t_cands:
                    r_raw = _fa_bwd_raw_regs(bc, tv)
                    if r_raw > 255:
                        continue
                    c_reg = reg_file_words // max(1, r_raw * tv)
                    c_smem = int(smem_limit_b // max(1.0, need))
                    if min(c_reg, c_smem) >= 1:
                        best_br, best_bc, best_threads, best_smem_b, best_raw_regs = br, bc, tv, need, r_raw
                        found_feasible = True
                        break
                if found_feasible:
                    break
            if found_feasible:
                break
        if found_feasible:
            break

    infeasible = not found_feasible
    if not found_feasible:
        best_br, best_bc, best_threads = 16, 16, 256
        best_smem_b = _fa_bwd_smem_need(best_br, best_bc)
        best_raw_regs = _fa_bwd_raw_regs(best_bc, best_threads)

    max_ctas_by_reg = 0 if best_raw_regs > 255 else (reg_file_words // max(1, best_raw_regs * best_threads))
    max_ctas_by_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_by_reg, max_ctas_by_smem)
    if resident_ctas <= 0 or best_smem_b > smem_limit_b or best_raw_regs > 255:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (best_threads // 32)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)
    spill_risk = "high" if (best_raw_regs >= 192 or best_raw_regs > int(max_regs_per_thread)) else ("medium" if best_raw_regs >= 128 else "low")

    # 1. Explicit Preprocess Kernel: D = rowsum(dO * O)
    w_prep = 2.0 * float(b_h * n_q * d_v)
    hbm_prep = 2.0 * o_bytes + lse_bytes
    t_prep_us = max(w_prep / f_alu, hbm_prep / bw, tau_g) * 1e6
    prep_regs = 32
    prep_threads = 128
    prep_ctas_reg = reg_file_words // max(1, prep_regs * prep_threads)
    prep_occ = min(100.0, 100.0 * float(prep_ctas_reg * (prep_threads // 32)) / max_warps_sm) if prep_ctas_reg > 0 else 0.0
    dt_key = str(dtype).lower().strip()
    safe_dt = _CANON_DTYPE.get(dt_key, "bf16")

    # Soundness gate: D = rowsum(dO * O) is a bilinear product-then-reduce, not a plain sum of bounded scalars
    prep_fp_bnd: dict[str, Any] = {
        "status": "unavailable",
        "kind": "attn_bwd_preprocess",
        "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
        "accum_dtype": "fp32",
        "reduction_len": int(d_v),
        "input_bound": 6.0,
        "reason": "D = rowsum(dO * O) requires a bilinear product-then-reduce FP error template (plain sum bound is unsound)",
        "permutation_invariant": False,
    }

    prep_kc = KernelContract(
        kernel_id=prep_id,
        title=f"FlashAttention Bwd Preprocess D ({kid_f})",
        backend="triton_attn_bwd_preprocess",
        op_ids=list(fkc.op_ids),
        op_names=["attn_bwd_preprocess_D"],
        inputs=[f"dO {o_shape_str}", f"O {o_shape_str}"],
        outputs=[f"D {lse_shape_str} fp32 ({_fmt_mb(lse_bytes)})"],
        on_the_fly_recompute=[],
        tile_config={
            "B_r": best_br,
            "d_v": d_v,
            "n_q": n_q,
            "num_warps": prep_threads // 32,
            "ctas": max(1, b_h * math.ceil(n_q / float(max(1, best_br)))),
            "reduction_len": max(1, d_v),
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=prep_regs,
        est_occupancy_pct=round(prep_occ, 1),
        register_spill_risk="high" if prep_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=hbm_prep,
        hbm_bytes_fused=hbm_prep,
        W_GFLOP=round(w_prep / 1e9, 4),
        T_unfused_us=round(t_prep_us, 3),
        T_fused_us=round(t_prep_us, 3),
        notes=[f"Computes per-row softmax backward correction D = rowsum(dO * O) in FP32 ({_fmt_mb(lse_bytes)})."],
        fp_error_bound=prep_fp_bnd,
    )

    # 2. Main FlashAttention Backward Kernel (~2.5x matmul FLOPs scaled by exact windowed+causal valid_pairs & operand liveness)
    valid_pairs = _windowed_valid_pairs(
        n_q, n_kv, causal=is_causal, window_size=window_size, alignment=causal_alignment
    )
    # Matmuls: S=QK^T (d_qk), dP=dOV^T (d_v) always; dQ=dSK (d_qk), dK=dS^TQ (d_qk), dV=P^TdO (d_v) iff operand needs grad!
    w_tc_bwd = 2.0 * float(
        b_h * valid_pairs * ((1 + int(q_needs_grad) + int(k_needs_grad)) * d_qk + (1 + int(v_needs_grad)) * d_v)
    )
    w_sm_bwd = 8.0 * float(b_h * valid_pairs)
    w_alu_extra_bwd = 0.0
    if has_attn_mask or has_bias:
        w_alu_extra_bwd += 2.0 * float(b_h * valid_pairs)
    if has_softcap:
        # Softcap VJP: recompute t = tanh(S / c) + dS_raw = dS_cap * (1 - t^2)
        w_sm_bwd += 2.0 * float(b_h * valid_pairs)
        w_alu_extra_bwd += 3.0 * float(b_h * valid_pairs)
    if dropout_p > 0.0:
        # Philox RNG replay + mask apply in backward
        w_alu_extra_bwd += 2.0 * float(b_h * valid_pairs)
    w_bwd_tot = w_tc_bwd + w_sm_bwd + w_alu_extra_bwd

    n_kv_blocks = max(1, math.ceil(n_kv / float(max(1, best_bc))))
    if unequal_kv_heads:
        cta_kv_groups = max(1, b_h)
    else:
        cta_kv_groups = max(1, b_h // max(1, gqa_k))
    bwd_ctas = cta_kv_groups * n_kv_blocks
    waves = max(1, math.ceil(bwd_ctas / float(n_sm)))
    wave_eff = float(bwd_ctas) / float(waves * n_sm)

    # Deterministic partial reductions: never allow cross-CTA atomic races on dQ, unequal-GQA dK/dV, or broadcast dMask!
    needs_dq_reduce = bool(q_needs_grad and n_kv_blocks > 1)
    needs_k_head_reduce = bool(unequal_kv_heads and k_needs_grad and gqa_k > 1)
    needs_v_head_reduce = bool(unequal_kv_heads and v_needs_grad and gqa_v > 1)
    needs_kv_reduce = bool(needs_k_head_reduce or needs_v_head_reduce)

    # Broadcast reduction analysis for dMask / dBias across CTA-partitioned axes
    broadcast_reduce_axes: list[str] = []
    mask_cta_writers = 1
    mask_numel = 0
    if has_mask_grad:
        score_4d = (max(1, batch_prod), max(1, h_q), max(1, n_q), max(1, n_kv))
        if attn_mask_shape and len(attn_mask_shape) > 0:
            m_sh_t = tuple(int(s) for s in attn_mask_shape)
            mask_numel = int(math.prod(m_sh_t))
            padded_m = (1,) * max(0, 4 - len(m_sh_t)) + m_sh_t[-4:]
        else:
            mask_numel = int(max(1, round(attn_mask_bytes / max(b_elem, 1.0))))
            padded_m = score_4d
        ax_names = ("batch", "head", "query", "key")
        for ax_i in range(4):
            if padded_m[ax_i] == 1 and score_4d[ax_i] > 1:
                broadcast_reduce_axes.append(ax_names[ax_i])
        head_ctas_per_b = max(1, cta_kv_groups // max(1, batch_prod))
        b_writers = max(1, batch_prod) if (padded_m[0] == 1 and batch_prod > 1) else 1
        h_writers = head_ctas_per_b if (padded_m[1] == 1 and head_ctas_per_b > 1) else 1
        kv_writers = n_kv_blocks if (padded_m[3] == 1 and n_kv_blocks > 1) else 1
        mask_cta_writers = b_writers * h_writers * kv_writers
    needs_mask_reduce = bool(has_mask_grad and mask_cta_writers > 1 and attn_mask_bytes > 0.0)
    dmask_part_bytes = float(mask_cta_writers * mask_numel) * 4.0 if needs_mask_reduce else 0.0
    mask_write_in_bwd = dmask_part_bytes if needs_mask_reduce else mask_grad_b

    dq_sched_mode = (
        "deterministic_dq_buffer" if needs_dq_reduce else ("single_kv_tile_direct" if q_needs_grad else "skipped_detached_q")
    )
    rng_b = 16.0 if dropout_p > 0.0 else 0.0

    # Partial FP32 buffers written by B_K*_bwd and deterministically merged by explicit reducer kernels
    q_single_bytes = float(b_h * n_q * d_qk) * b_elem
    dq_part_bytes = float(n_kv_blocks) * float(b_h * n_q * d_qk) * 4.0 if needs_dq_reduce else 0.0
    dq_write_in_bwd = dq_part_bytes if needs_dq_reduce else (q_single_bytes if q_needs_grad else 0.0)
    dk_part_bytes = float(b_h * n_kv * d_qk) * 4.0 if needs_k_head_reduce else 0.0
    dv_part_bytes = float(b_h * n_kv * d_v) * 4.0 if needs_v_head_reduce else 0.0
    k_write_in_bwd = dk_part_bytes if needs_k_head_reduce else (k_bytes if k_needs_grad else 0.0)
    v_write_in_bwd = dv_part_bytes if needs_v_head_reduce else (v_bytes if v_needs_grad else 0.0)

    # KV-outer loop rereads active (Q, dO) across (n_kv_blocks - 1) extra KV tiles whenever exceeding fast/L2 reuse capacity!
    active_q_do_bytes = (q_single_bytes + o_bytes) * (float(valid_pairs) / float(max(1, n_q * n_kv)))
    fast_reuse_cap = max(l2_b, hbm_fast_bytes)
    kv_outer_reread_b = float(n_kv_blocks - 1) * max(0.0, active_q_do_bytes - fast_reuse_cap) if n_kv_blocks > 1 else 0.0

    if layout == "qkvpacked":
        # QKV input read once (q_bytes = 3*B*S*H*D*b_elem); writes K,V slices + dQ (or dQ_part)
        kv_write_b = ((2.0 / 3.0) * q_bytes) if (k_needs_grad or v_needs_grad) else 0.0
        compulsory_bwd_hbm = (
            q_bytes + kv_write_b + dq_write_in_bwd + 2.0 * o_bytes + 2.0 * lse_bytes
            + attn_mask_bytes + mask_write_in_bwd + rng_b + kv_outer_reread_b
        )
    else:
        compulsory_bwd_hbm = (
            q_bytes + dq_write_in_bwd
            + k_bytes + k_write_in_bwd
            + v_bytes + v_write_in_bwd
            + 2.0 * o_bytes
            + 2.0 * lse_bytes
            + attn_mask_bytes
            + mask_write_in_bwd
            + rng_b
            + kv_outer_reread_b
        )

    # Enforce Hong-Kung / Dao Thm 2 fast-memory I/O lower bound on backward SDPA
    q_hk_fwd_ref = _hong_kung_sdpa_io(
        b_h, n_q, n_kv, max(1, max(d_qk, d_v)), int(max(1, round(b_elem))),
        q_single_bytes + k_bytes + v_bytes + o_bytes,
        hbm_fast_bytes,
        is_causal=is_causal,
    )
    q_hk_bwd_floor = 2.5 * q_hk_fwd_ref
    hbm_bwd_fused = max(compulsory_bwd_hbm, q_hk_bwd_floor)

    if source == "native_sdpa":
        hbm_bwd_unfused = max(float(sum(nd.Q_bwd_store for nd in knodes)) if knodes else hbm_bwd_fused, hbm_bwd_fused)
    else:
        # Unfused manual attention backward materializes S, P, dP, dS in HBM (~5x N^2 score matrix!)
        hbm_bwd_unfused = max(hbm_bwd_fused, hbm_bwd_fused + 5.0 * score_bytes)

    if source == "native_sdpa":
        # Apples-to-apples wave_eff for already-fused native SDPA baseline
        t_bwd_unfused_us = max(
            (w_tc_bwd / f_tc) / max(wave_eff, 0.1),
            (w_sm_bwd / f_sfu) / max(wave_eff, 0.1),
            (w_alu_extra_bwd / f_alu) / max(wave_eff, 0.1),
            hbm_bwd_unfused / bw,
            float(max(1, len(knodes))) * tau_g,
        ) * 1e6
    else:
        t_bwd_unfused_us = max(
            w_tc_bwd / f_tc,
            w_sm_bwd / f_sfu,
            w_alu_extra_bwd / f_alu,
            hbm_bwd_unfused / bw,
            float(max(1, len(knodes))) * tau_g,
        ) * 1e6
    t_bwd_fused_us = max(
        (w_tc_bwd / f_tc) / max(wave_eff, 0.1),
        (w_sm_bwd / f_sfu) / max(wave_eff, 0.1),
        (w_alu_extra_bwd / f_alu) / max(wave_eff, 0.1),
        hbm_bwd_fused / bw,
        tau_g,
    ) * 1e6

    # Soundness gate: backward FlashAttention adjoints (dQ, dK, dV) lack a verified bilinear/adjoint FP template
    # (never attach forward FlashAttention intervals as backward bounds!)
    bwd_domain_valid = True
    bwd_domain_issue: str | None = None
    if has_attn_mask:
        bwd_domain_valid = False
        bwd_domain_issue = "arbitrary attn_mask may mask all keys in a query row (LSE = -inf; P = exp(S - LSE) risks -inf - (-inf) = NaN unless guarded)"
    elif is_causal and causal_alignment == "bottom_right" and n_q > n_kv:
        bwd_domain_valid = False
        bwd_domain_issue = "bottom_right causal alignment leaves leading query rows empty (LSE = -inf)"

    bwd_fp_bnd: dict[str, Any] = {
        "status": "unavailable",
        "kind": "flash_attention_bwd",
        "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
        "accum_dtype": "fp32",
        "reduction_len": int(n_kv),
        "head_dim": int(d_qk),
        "has_attn_mask": has_attn_mask,
        "is_causal": is_causal,
        "domain_valid": bwd_domain_valid,
        "may_overflow": False,
        "domain_issue": bwd_domain_issue,
        "reason": (
            bwd_domain_issue
            if bwd_domain_issue is not None
            else "FlashAttention backward adjoints (dQ, dK, dV) require dedicated backward bilinear/adjoint FP templates"
        ),
        "dq_scheduling": dq_sched_mode,
        "atomic_writers": 1,
        "permutation_invariant": False,
    }
    if scale_val is not None and math.isfinite(float(scale_val)):
        bwd_fp_bnd["score_scale"] = float(scale_val)
    if needs_dq_reduce:
        bwd_fp_bnd["atomic_add_comparison"] = {
            "dq_scheduling": "fp32_atomic_add",
            "atomic_writers": n_kv_blocks,
            "status": "unavailable",
            "reason": "non-deterministic cross-CTA fp32 atomicAdd alternative (backward FP template unavailable)",
        }

    bwd_mods: list[str] = []
    if is_causal:
        bwd_mods.append("causal_mask")
    if window_size != (-1, -1):
        bwd_mods.append(f"window={window_size[0]}:{window_size[1]}")
    if has_bias:
        bwd_mods.append("attn_bias")
    if has_attn_mask:
        bwd_mods.append("attn_mask")
    if has_softcap and softcap_val is not None:
        bwd_mods.append(f"softcap={float(softcap_val):g}")
    elif has_softcap:
        bwd_mods.append("softcap")
    if dropout_p > 0.0:
        bwd_mods.append(f"dropout={dropout_p:g}")
    if scale_val is not None:
        bwd_mods.append(f"scale={float(scale_val):g}")
    if unequal_kv_heads:
        bwd_mods.append(f"GQA(Gk={gqa_k},Gv={gqa_v})")
    elif gqa_k >= 2:
        bwd_mods.append(f"GQA(G={gqa_k})")

    bwd_title = "FlashAttention Backward (SRAM Recompute S,P)"
    if bwd_mods:
        bwd_title += " + " + "+".join(bwd_mods)

    bwd_notes: list[str] = []
    if infeasible:
        bwd_notes.append(
            f"INFEASIBLE: backward tile (Br={best_br}, Bc={best_bc}, threads={best_threads}) requires "
            f"{best_smem_b / 1024.0:.1f} KB SMEM (limit {device.smem_per_sm_kb:.1f} KB/SM) and "
            f"{best_raw_regs} regs/thread (HW limit 255, resident_ctas={resident_ctas}, 0.0% occupancy)."
        )
    else:
        bwd_notes.append(
            f"SRAM-recomputes S=QK^T and P=exp(S-LSE) from compact fp32 LSE ({_fmt_mb(lse_bytes)}) "
            f"with tile (Br={best_br}, Bc={best_bc}, P/dS={int(p_ds_elem)}B, valid_pairs={valid_pairs})."
        )
    if kv_outer_reread_b > 0.0:
        bwd_notes.append(
            f"KV-outer loop across {n_kv_blocks} KV blocks charges {_fmt_mb(kv_outer_reread_b)} HBM reread of Q and dO exceeding fast/L2 reuse capacity."
        )
    if needs_kv_reduce:
        bwd_notes.append(
            f"Asymmetric GQA (Hq={h_q}, Hk={h_k}, Hv={h_v}) writes per-query-head FP32 partials and reduces them deterministically in {kv_red_id} (zero atomics)."
        )
    elif gqa_k >= 2:
        bwd_notes.append(
            f"GQA dK/dV head-group reduction (G={gqa_k}: {h_q}Q->{h_kv}KV): accumulate dK, dV locally "
            f"in FP32 registers across {gqa_k} query heads per KV CTA before single coalesced write."
        )
    if needs_dq_reduce:
        bwd_notes.append(
            f"Deterministic dQ scheduling ({dq_sched_mode}) writes uniquely indexed FP32 partials ({_fmt_mb(dq_part_bytes)}) "
            f"across {n_kv_blocks} KV blocks and reduces them in explicit kernel {dq_red_id}."
        )
    if needs_mask_reduce:
        bwd_notes.append(
            f"Broadcast {mask_lbl_base} over axes {broadcast_reduce_axes} ({mask_cta_writers} CTA writers) writes FP32 partials "
            f"({_fmt_mb(dmask_part_bytes)}) merged deterministically in {mask_red_id}."
        )
    if has_softcap:
        bwd_notes.append("Includes softcap VJP (tanh replay + 1 - tanh^2 chain-rule scaling) in backward compute.")
    if dropout_p > 0.0:
        bwd_notes.append("Consumes saved 16-byte Philox RNG (seed, offset) state to replay the exact forward dropout mask.")
    if best_raw_regs > int(max_regs_per_thread):
        bwd_notes.append(
            f"Backward register pressure exceeds max_regs_per_thread={max_regs_per_thread} (est {best_raw_regs} regs/thread)."
        )

    if layout == "qkvpacked":
        bwd_inputs = [
            f"dO {o_shape_str}",
            f"QKV {q_shape_str}",
            f"O {o_shape_str}",
            f"LSE {lse_shape_str} fp32",
            f"D {lse_shape_str} fp32",
        ]
    else:
        bwd_inputs = [
            f"dO {o_shape_str}",
            f"Q {q_shape_str}",
            f"K {k_shape_str}",
            f"V {v_shape_str}",
            f"O {o_shape_str}",
            f"LSE {lse_shape_str} fp32",
            f"D {lse_shape_str} fp32",
        ]
    if (has_attn_mask or has_bias) and attn_mask_bytes > 0.0:
        bwd_inputs.append(f"attn_mask ({_fmt_mb(attn_mask_bytes)})")
    if dropout_p > 0.0:
        bwd_inputs.append("PhiloxRNG [2] int64 (16 B)")

    dq_part_shape = [n_kv_blocks, max(1, batch_prod), max(1, h_q), n_q, d_qk]
    dq_part_shape_str = _fmt_shape(dq_part_shape)
    dk_part_shape = [max(1, batch_prod), max(1, h_q), n_kv, d_qk]
    dv_part_shape = [max(1, batch_prod), max(1, h_q), n_kv, d_v]
    dk_part_shape_str = _fmt_shape(dk_part_shape)
    dv_part_shape_str = _fmt_shape(dv_part_shape)
    dqkv_alloc_name = f"dQKV_{kid_f}"

    bwd_outputs: list[str] = []
    if layout == "qkvpacked":
        if q_needs_grad:
            if needs_dq_reduce:
                bwd_outputs.append(f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})")
                bwd_outputs.append(f"dQKV[:,:,1:3,:,:] (KV slice of {dqkv_alloc_name} {q_shape_str})")
            else:
                bwd_outputs.append(f"dQKV {q_shape_str}")
    else:
        if q_needs_grad:
            if needs_dq_reduce:
                bwd_outputs.append(f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})")
            else:
                bwd_outputs.append(f"dQ {q_shape_str}")
        if k_needs_grad:
            if needs_k_head_reduce:
                bwd_outputs.append(f"dK_part {dk_part_shape_str} fp32 ({_fmt_mb(dk_part_bytes)})")
            else:
                bwd_outputs.append(f"dK {k_shape_str}")
        if v_needs_grad:
            if needs_v_head_reduce:
                bwd_outputs.append(f"dV_part {dv_part_shape_str} fp32 ({_fmt_mb(dv_part_bytes)})")
            else:
                bwd_outputs.append(f"dV {v_shape_str}")
    if has_mask_grad:
        m_sh_str = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
        if needs_mask_reduce:
            mp_sh = [mask_cta_writers, *(int(s) for s in (attn_mask_shape or ()))]
            bwd_outputs.append(f"{mask_lbl_base}_part {_fmt_shape(mp_sh)} fp32 ({_fmt_mb(dmask_part_bytes)})")
        else:
            bwd_outputs.append(f"{mask_lbl_base} {m_sh_str} ({_fmt_mb(mask_grad_b)})".replace("  ", " "))

    bwd_tile_cfg: dict[str, Any] = {
        "B_r": best_br,
        "B_c": best_bc,
        "d_qk": d_qk,
        "d_v": d_v,
        "n_q": n_q,
        "n_kv": n_kv,
        "valid_pairs": int(valid_pairs),
        "p_ds_storage_bytes": int(p_ds_elem),
        "gqa_group": gqa_group,
        "gqa_group_k": gqa_k,
        "gqa_group_v": gqa_v,
        "gqa_dk_head_group_reduce": bool(gqa_k >= 2 and k_needs_grad),
        "gqa_dv_head_group_reduce": bool(gqa_v >= 2 and v_needs_grad),
        "gqa_dk_dv_head_group_reduce": bool((gqa_k >= 2 and k_needs_grad) or (gqa_v >= 2 and v_needs_grad)),
        "n_kv_blocks": n_kv_blocks,
        "dq_accum_mode": dq_sched_mode,
        "uses_global_atomic_add": False,
        "num_warps": best_threads // 32,
        "num_stages": num_stages,
        "ctas": bwd_ctas,
        "wave_efficiency": round(wave_eff, 4),
        "has_attn_mask": has_attn_mask,
        "has_mask_grad": has_mask_grad,
        "is_causal": is_causal,
        "emitted_cotangent_tids": [],
    }
    if broadcast_reduce_axes:
        bwd_tile_cfg["broadcast_reduce_axes"] = broadcast_reduce_axes
        bwd_tile_cfg["mask_cta_writers"] = mask_cta_writers
    if layout == "qkvpacked" and needs_dq_reduce:
        bwd_tile_cfg["packed_output_allocation"] = {
            "buffer": dqkv_alloc_name,
            "full_shape": list(q_sh) if q_sh else [],
            "written_slice": "[:, :, 1:3, :, :] (K, V)",
            "disjoint_companion_writer": dq_red_id,
        }
    if layout != "bhsd":
        bwd_tile_cfg["layout"] = layout
    if is_causal:
        bwd_tile_cfg["causal_alignment"] = causal_alignment
    if window_size != (-1, -1):
        bwd_tile_cfg["window_size"] = list(window_size)
    if scale_val is not None:
        bwd_tile_cfg["scale"] = float(scale_val)
    if has_softcap:
        bwd_tile_cfg["has_softcap"] = True
        if softcap_val is not None:
            bwd_tile_cfg["softcap"] = float(softcap_val)
    if dropout_p > 0.0:
        bwd_tile_cfg["dropout_p"] = dropout_p
    if score_ops:
        bwd_tile_cfg["score_ops"] = score_ops

    recomp_list = ["recompute_S=QK^T", "recompute_P=exp(S-LSE)", *bwd_mods]
    if dropout_p > 0.0:
        recomp_list.append("recompute_dropout_mask(PhiloxRNG)")

    bwd_kc = KernelContract(
        kernel_id=bwd_id,
        title=bwd_title,
        backend="triton_flash_attn_bwd",
        op_ids=list(fkc.op_ids),
        op_names=["flash_attention_bwd", *bwd_mods],
        inputs=bwd_inputs,
        outputs=bwd_outputs,
        on_the_fly_recompute=recomp_list,
        tile_config=bwd_tile_cfg,
        est_smem_kb=round(best_smem_b / 1024.0, 2),
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=best_raw_regs,
        est_occupancy_pct=round(est_occ, 1),
        register_spill_risk=spill_risk,
        infeasible=infeasible,
        hbm_bytes_unfused=hbm_bwd_unfused,
        hbm_bytes_fused=hbm_bwd_fused,
        W_GFLOP=round(w_bwd_tot / 1e9, 4),
        T_unfused_us=round(t_bwd_unfused_us, 3),
        T_fused_us=round(t_bwd_fused_us, 3),
        notes=bwd_notes,
        fp_error_bound=bwd_fp_bnd,
    )

    prep_dict = {
        **asdict(prep_kc),
        "pass_type": "backward",
        "bwd_role": "attn_preprocess",
        "critical_path": True,
        "overlappable_with": None,
        "fwd_kernel_id": kid_f,
    }
    bwd_dict = {
        **asdict(bwd_kc),
        "pass_type": "backward",
        "bwd_role": "attn_bwd",
        "critical_path": True,
        "overlappable_with": None,
        "fwd_kernel_id": kid_f,
    }
    prep_to_bwd_edge = {
        "src_kernel": prep_id,
        "dst_kernel": bwd_id,
        "tensor_id": f"D_{kid_f}",
        "fwd_tensor_id": f"{kid_f}_O",
        "shape": lse_shape,
        "bytes": int(round(lse_bytes)),
        "bytes_MB": round(lse_bytes / 1e6, 4),
        "l2_resident": bool(l2_b > 0.0 and lse_bytes <= l2_b * 0.5),
        "is_skip_bypass": False,
        "fan_in_count": 1,
        "grad_accum_fused": False,
        "saved_hbm_passes": 0,
        "saved_hbm_MB": 0.0,
    }
    out_dicts: list[dict[str, Any]] = [prep_dict, bwd_dict]
    out_edges: list[dict[str, Any]] = [prep_to_bwd_edge]
    raw_work: dict[str, dict[str, float]] = {
        prep_id: {
            "w_tc": 0.0, "w_alu": w_prep, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": w_prep, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_prep, "hbm_unfused": hbm_prep,
            "t_fused_us": t_prep_us, "t_unfused_us": t_prep_us,
        },
        bwd_id: {
            "w_tc": w_tc_bwd, "w_alu": w_alu_extra_bwd, "w_sfu": w_sm_bwd,
            "w_tc_unfused": w_tc_bwd, "w_alu_unfused": w_alu_extra_bwd, "w_sfu_unfused": w_sm_bwd,
            "hbm_fused": hbm_bwd_fused, "hbm_unfused": hbm_bwd_unfused,
            "t_fused_us": t_bwd_fused_us, "t_unfused_us": t_bwd_unfused_us,
        },
    }
    operand_producers: dict[str, Any] = {
        "q": bwd_id if q_needs_grad else "",
        "k": bwd_id if k_needs_grad else "",
        "v": bwd_id if v_needs_grad else "",
        "mask": bwd_id if has_mask_grad else "",
        "terminal": bwd_id,
    }

    red_regs = 32
    red_threads = 128
    red_ctas_reg = reg_file_words // max(1, red_regs * red_threads)
    red_occ = min(100.0, 100.0 * float(red_ctas_reg * (red_threads // 32)) / max_warps_sm) if red_ctas_reg > 0 else 0.0

    # 3. Explicit Deterministic dQ Partial Reduction Kernel when q_needs_grad and n_kv_blocks > 1
    if needs_dq_reduce:
        w_dq_red = float(n_kv_blocks - 1) * float(b_h * n_q * d_qk)
        hbm_dq_red = dq_part_bytes + q_single_bytes
        t_dq_red_us = max(w_dq_red / f_alu, hbm_dq_red / bw, tau_g) * 1e6
        dq_out_lbl = (
            f"dQKV[:,:,0,:,:] (Q slice of {dqkv_alloc_name} {q_shape_str})"
            if layout == "qkvpacked"
            else f"dQ {q_shape_str}"
        )
        dq_red_tile: dict[str, Any] = {
            "n_kv_blocks": n_kv_blocks,
            "reduction_len": n_kv_blocks,
            "reduction_strategy": "deterministic_partial_sum",
            "uses_global_atomic_add": False,
            "num_warps": red_threads // 32,
            "ctas": max(1, b_h * math.ceil(n_q / float(max(1, best_br)))),
            "emitted_cotangent_tids": [],
        }
        dq_red_notes = [
            f"Deterministically sums {n_kv_blocks} FP32 dQ partial buffers ({_fmt_mb(dq_part_bytes)}, "
            f"{int(w_dq_red)} adds) and casts to {dtype} final dQ ({_fmt_mb(q_single_bytes)})."
        ]
        if layout == "qkvpacked":
            dq_red_tile["packed_output_allocation"] = {
                "buffer": dqkv_alloc_name,
                "full_shape": list(q_sh) if q_sh else [],
                "written_slice": "[:, :, 0, :, :] (Q)",
                "disjoint_companion_writer": bwd_id,
            }
            dq_red_notes.append(
                f"Writes the disjoint Q slice [:,:,0,:,:] into shared preallocated {dqkv_alloc_name} {q_shape_str} "
                f"(companion kernel {bwd_id} writes disjoint K,V slices [:,:,1:3,:,:])."
            )
            kv_cnt_p = (1 if k_needs_grad else 0) + (1 if v_needs_grad else 0)
            kv_slice_b = float(kv_cnt_p) * q_single_bytes
            q_sl_sh = [int(q_sh[0]), int(q_sh[1]), 1, int(q_sh[3]), int(q_sh[4])] if len(q_sh) == 5 else list(q_sh)
            kv_sl_sh = [int(q_sh[0]), int(q_sh[1]), max(1, kv_cnt_p), int(q_sh[3]), int(q_sh[4])] if len(q_sh) == 5 else list(q_sh)
            operand_producers["_packed_edge_slices"] = {
                dq_red_id: {
                    "bytes": int(round(q_single_bytes)),
                    "shape": q_sl_sh,
                    "slice": "[:, :, 0:1, :, :] (Q)",
                },
                bwd_id: {
                    "bytes": int(round(kv_slice_b)),
                    "shape": kv_sl_sh,
                    "slice": "[:, :, 1:3, :, :] (K, V)",
                },
            }
        dq_red_kc = KernelContract(
            kernel_id=dq_red_id,
            title=f"FlashAttention Deterministic dQ Partial Reduce ({kid_f})",
            backend="triton_dq_reduce",
            op_ids=list(fkc.op_ids),
            op_names=["flash_attention_dq_reduce"],
            inputs=[f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})"],
            outputs=[dq_out_lbl],
            on_the_fly_recompute=[],
            tile_config=dq_red_tile,
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=red_regs,
            est_occupancy_pct=round(red_occ, 1),
            register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=hbm_dq_red if source == "native_sdpa" else 0.0,
            hbm_bytes_fused=hbm_dq_red,
            W_GFLOP=round(w_dq_red / 1e9, 4),
            T_unfused_us=round(t_dq_red_us if source == "native_sdpa" else 0.0, 3),
            T_fused_us=round(t_dq_red_us, 3),
            notes=dq_red_notes,
            fp_error_bound={
                "status": "unavailable",
                "kind": "dq_partial_reduce",
                "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
                "accum_dtype": "fp32",
                "reduction_len": n_kv_blocks,
                "atomic_writers": 1,
                "reason": "downstream merge of uncertified FlashAttention dQ partials",
            },
        )
        dq_red_dict = {
            **asdict(dq_red_kc),
            "pass_type": "backward",
            "bwd_role": "grad_accum",
            "critical_path": True,
            "overlappable_with": None,
            "fwd_kernel_id": kid_f,
        }
        bwd_to_dqred_edge = {
            "src_kernel": bwd_id,
            "dst_kernel": dq_red_id,
            "tensor_id": f"dQ_part_{kid_f}",
            "fwd_tensor_id": f"{kid_f}_Q",
            "shape": dq_part_shape,
            "bytes": int(round(dq_part_bytes)),
            "bytes_MB": round(dq_part_bytes / 1e6, 4),
            "l2_resident": bool(l2_b > 0.0 and dq_part_bytes <= l2_b * 0.5),
            "is_skip_bypass": False,
            "fan_in_count": n_kv_blocks,
            "grad_accum_fused": False,
            "saved_hbm_passes": 0,
            "saved_hbm_MB": 0.0,
        }
        out_dicts.append(dq_red_dict)
        out_edges.append(bwd_to_dqred_edge)
        raw_work[dq_red_id] = {
            "w_tc": 0.0, "w_alu": w_dq_red, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": w_dq_red if source == "native_sdpa" else 0.0, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_dq_red,
            "hbm_unfused": hbm_dq_red if source == "native_sdpa" else 0.0,
            "t_fused_us": t_dq_red_us,
            "t_unfused_us": t_dq_red_us if source == "native_sdpa" else 0.0,
        }
        operand_producers["q"] = dq_red_id
        operand_producers["terminal"] = dq_red_id

    # 4. Explicit Deterministic Unequal-GQA K/V Head-Group Reduction Kernel (`h_k != h_v`)
    if needs_kv_reduce:
        w_kv_red = (
            (float(gqa_k - 1) * float(k_heads_total * n_kv * d_qk) if needs_k_head_reduce else 0.0)
            + (float(gqa_v - 1) * float(v_heads_total * n_kv * d_v) if needs_v_head_reduce else 0.0)
        )
        hbm_kv_red = (
            (dk_part_bytes + k_bytes if needs_k_head_reduce else 0.0)
            + (dv_part_bytes + v_bytes if needs_v_head_reduce else 0.0)
        )
        t_kv_red_us = max(w_kv_red / f_alu, hbm_kv_red / bw, tau_g) * 1e6
        kv_in_lbls: list[str] = []
        kv_out_lbls: list[str] = []
        if needs_k_head_reduce:
            kv_in_lbls.append(f"dK_part {dk_part_shape_str} fp32 ({_fmt_mb(dk_part_bytes)})")
            kv_out_lbls.append(f"dK {k_shape_str}")
        if needs_v_head_reduce:
            kv_in_lbls.append(f"dV_part {dv_part_shape_str} fp32 ({_fmt_mb(dv_part_bytes)})")
            kv_out_lbls.append(f"dV {v_shape_str}")
        kv_red_kc = KernelContract(
            kernel_id=kv_red_id,
            title=f"FlashAttention Asymmetric GQA dK/dV Head-Group Reduce ({kid_f})",
            backend="triton_kv_head_reduce",
            op_ids=list(fkc.op_ids),
            op_names=["flash_attention_kv_head_reduce"],
            inputs=kv_in_lbls,
            outputs=kv_out_lbls,
            on_the_fly_recompute=[],
            tile_config={
                "gqa_group_k": gqa_k,
                "gqa_group_v": gqa_v,
                "reduction_strategy": "deterministic_partial_sum",
                "uses_global_atomic_add": False,
                "num_warps": red_threads // 32,
                "emitted_cotangent_tids": [],
            },
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=red_regs,
            est_occupancy_pct=round(red_occ, 1),
            register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=hbm_kv_red if source == "native_sdpa" else 0.0,
            hbm_bytes_fused=hbm_kv_red,
            W_GFLOP=round(w_kv_red / 1e9, 4),
            T_unfused_us=round(t_kv_red_us if source == "native_sdpa" else 0.0, 3),
            T_fused_us=round(t_kv_red_us, 3),
            notes=[
                f"Deterministically sums asymmetric GQA query-head partials (Gk={gqa_k}, Gv={gqa_v}) "
                f"into final dK/dV ({int(w_kv_red)} adds, zero cross-CTA atomics)."
            ],
            fp_error_bound={
                "status": "unavailable",
                "kind": "kv_head_reduce",
                "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
                "accum_dtype": "fp32",
                "reduction_len": max(gqa_k, gqa_v),
                "atomic_writers": 1,
                "reason": "downstream merge of uncertified asymmetric GQA partials",
            },
        )
        out_dicts.append(
            {
                **asdict(kv_red_kc),
                "pass_type": "backward",
                "bwd_role": "grad_accum",
                "critical_path": True,
                "overlappable_with": None,
                "fwd_kernel_id": kid_f,
            }
        )
        if needs_k_head_reduce:
            out_edges.append(
                {
                    "src_kernel": bwd_id,
                    "dst_kernel": kv_red_id,
                    "tensor_id": f"dK_part_{kid_f}",
                    "fwd_tensor_id": f"{kid_f}_K",
                    "shape": dk_part_shape,
                    "bytes": int(round(dk_part_bytes)),
                    "bytes_MB": round(dk_part_bytes / 1e6, 4),
                    "l2_resident": bool(l2_b > 0.0 and dk_part_bytes <= l2_b * 0.5),
                    "is_skip_bypass": False,
                    "fan_in_count": gqa_k,
                    "grad_accum_fused": False,
                    "saved_hbm_passes": 0,
                    "saved_hbm_MB": 0.0,
                }
            )
            operand_producers["k"] = kv_red_id
        if needs_v_head_reduce:
            out_edges.append(
                {
                    "src_kernel": bwd_id,
                    "dst_kernel": kv_red_id,
                    "tensor_id": f"dV_part_{kid_f}",
                    "fwd_tensor_id": f"{kid_f}_V",
                    "shape": dv_part_shape,
                    "bytes": int(round(dv_part_bytes)),
                    "bytes_MB": round(dv_part_bytes / 1e6, 4),
                    "l2_resident": bool(l2_b > 0.0 and dv_part_bytes <= l2_b * 0.5),
                    "is_skip_bypass": False,
                    "fan_in_count": gqa_v,
                    "grad_accum_fused": False,
                    "saved_hbm_passes": 0,
                    "saved_hbm_MB": 0.0,
                }
            )
            operand_producers["v"] = kv_red_id
        raw_work[kv_red_id] = {
            "w_tc": 0.0, "w_alu": w_kv_red, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": w_kv_red if source == "native_sdpa" else 0.0, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_kv_red,
            "hbm_unfused": hbm_kv_red if source == "native_sdpa" else 0.0,
            "t_fused_us": t_kv_red_us,
            "t_unfused_us": t_kv_red_us if source == "native_sdpa" else 0.0,
        }

    # 5. Explicit Deterministic Broadcast dMask/dBias Partial Reduction Kernel
    if needs_mask_reduce:
        w_m_red = float(mask_cta_writers - 1) * float(mask_numel)
        hbm_m_red = dmask_part_bytes + mask_grad_b
        t_m_red_us = max(w_m_red / f_alu, hbm_m_red / bw, tau_g) * 1e6
        mp_sh_list = [mask_cta_writers, *(int(s) for s in (attn_mask_shape or ()))]
        m_sh_str = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
        mask_red_kc = KernelContract(
            kernel_id=mask_red_id,
            title=f"FlashAttention Broadcast {mask_lbl_base} Reduce ({kid_f})",
            backend="triton_mask_grad_reduce",
            op_ids=list(fkc.op_ids),
            op_names=["flash_attention_mask_grad_reduce"],
            inputs=[f"{mask_lbl_base}_part {_fmt_shape(mp_sh_list)} fp32 ({_fmt_mb(dmask_part_bytes)})"],
            outputs=[f"{mask_lbl_base} {m_sh_str} ({_fmt_mb(mask_grad_b)})".replace("  ", " ")],
            on_the_fly_recompute=[],
            tile_config={
                "broadcast_reduce_axes": broadcast_reduce_axes,
                "n_cta_partials": mask_cta_writers,
                "reduction_len": mask_cta_writers,
                "reduction_strategy": "deterministic_partial_sum",
                "uses_global_atomic_add": False,
                "num_warps": red_threads // 32,
                "emitted_cotangent_tids": [],
            },
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=red_regs,
            est_occupancy_pct=round(red_occ, 1),
            register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=hbm_m_red if source == "native_sdpa" else 0.0,
            hbm_bytes_fused=hbm_m_red,
            W_GFLOP=round(w_m_red / 1e9, 4),
            T_unfused_us=round(t_m_red_us if source == "native_sdpa" else 0.0, 3),
            T_fused_us=round(t_m_red_us, 3),
            notes=[
                f"Deterministically sums {mask_cta_writers} FP32 {mask_lbl_base} partials over broadcast axes "
                f"{broadcast_reduce_axes} ({int(w_m_red)} adds, zero cross-CTA atomics)."
            ],
            fp_error_bound={
                "status": "unavailable",
                "kind": "mask_grad_reduce",
                "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
                "accum_dtype": "fp32",
                "reduction_len": mask_cta_writers,
                "atomic_writers": 1,
                "reason": "downstream merge of uncertified FlashAttention mask/bias partials",
            },
        )
        out_dicts.append(
            {
                **asdict(mask_red_kc),
                "pass_type": "backward",
                "bwd_role": "grad_accum",
                "critical_path": True,
                "overlappable_with": None,
                "fwd_kernel_id": kid_f,
            }
        )
        out_edges.append(
            {
                "src_kernel": bwd_id,
                "dst_kernel": mask_red_id,
                "tensor_id": f"{mask_lbl_base}_part_{kid_f}",
                "fwd_tensor_id": f"{kid_f}_mask",
                "shape": mp_sh_list,
                "bytes": int(round(dmask_part_bytes)),
                "bytes_MB": round(dmask_part_bytes / 1e6, 4),
                "l2_resident": bool(l2_b > 0.0 and dmask_part_bytes <= l2_b * 0.5),
                "is_skip_bypass": False,
                "fan_in_count": mask_cta_writers,
                "grad_accum_fused": False,
                "saved_hbm_passes": 0,
                "saved_hbm_MB": 0.0,
            }
        )
        raw_work[mask_red_id] = {
            "w_tc": 0.0, "w_alu": w_m_red, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": w_m_red if source == "native_sdpa" else 0.0, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_m_red,
            "hbm_unfused": hbm_m_red if source == "native_sdpa" else 0.0,
            "t_fused_us": t_m_red_us,
            "t_unfused_us": t_m_red_us if source == "native_sdpa" else 0.0,
        }
        operand_producers["mask"] = mask_red_id

    return out_dicts, out_edges, raw_work, operand_producers


def _verify_joint_graph_acyclic(
    fwd_kernels: list[dict[str, Any]],
    bwd_kernels: list[dict[str, Any]],
    cut_edges: list[dict[str, Any]],
    saved_activations: list[dict[str, Any]],
    bwd_cut_edges: list[dict[str, Any]],
) -> bool:
    """Validate unique non-reserved kernels, explicit external anchors, tensor producer ownership, direction, and Kahn acyclicity."""
    external_anchors = {"INPUT", "CACHE"}
    fwd_ids: set[str] = set()
    bwd_ids: set[str] = set()
    produced_by: dict[str, set[str]] = {}
    bwd_fa_grad_writers: set[str] = set()
    bwd_fa_reducers: set[str] = set()
    bwd_fwd_kid: dict[str, str] = {}
    fa_explicit_cots: dict[str, set[str]] = {}
    fwd_in_cut_tids: dict[str, set[str]] = {}

    def _extract_declared_tokens(k: dict[str, Any], is_bwd: bool) -> set[str]:
        toks: set[str] = set()
        kid_k = str(k.get("kernel_id", ""))
        fwd_kid_k = str(k.get("fwd_kernel_id", ""))
        bk_k = str(k.get("backend", "")).lower()
        if is_bwd and kid_k and fwd_kid_k:
            bwd_fwd_kid[kid_k] = fwd_kid_k
        if is_bwd and kid_k and bk_k in ("triton_dq_reduce", "triton_kv_head_reduce", "triton_mask_grad_reduce"):
            bwd_fa_reducers.add(kid_k)
        outs = k.get("outputs")
        if isinstance(outs, list):
            for o in outs:
                s = str(o).strip()
                if not s:
                    continue
                head = s.split()[0]
                base = head.split("[", 1)[0]
                toks.add(head)
                toks.add(base)
                if not is_bwd:
                    if base == "LSE" and kid_k:
                        toks.add(f"{kid_k}_LSE")
                    elif base == "PhiloxRNG" and kid_k:
                        toks.add(f"{kid_k}_philox_rng")
                    elif base == "O_part":
                        toks.add("O_part + LSE_part")
                else:
                    if fwd_kid_k and base in ("D", "dQ_part", "dK_part", "dV_part", "dMask_part", "dBias_part"):
                        toks.add(f"{base}_{fwd_kid_k}")
                    if bk_k in ("triton_flash_attn_bwd", "triton_dq_reduce", "triton_kv_head_reduce", "triton_mask_grad_reduce"):
                        if base in ("dQ", "dK", "dV", "dQKV", "dMask", "dBias"):
                            bwd_fa_grad_writers.add(kid_k)
        if is_bwd and kid_k:
            tc_k = k.get("tile_config")
            if isinstance(tc_k, dict) and "emitted_cotangent_tids" in tc_k and isinstance(tc_k["emitted_cotangent_tids"], list):
                fa_explicit_cots[kid_k] = {
                    ct.strip() for ct in tc_k["emitted_cotangent_tids"] if isinstance(ct, str) and ct.strip()
                }
        if not is_bwd and bk_k == "flash_attention":
            for oid in k.get("op_ids") or ():
                toks.add(f"t{oid}")
        return toks

    for k in fwd_kernels:
        if not isinstance(k, dict) or "kernel_id" not in k or not isinstance(k["kernel_id"], str):
            return False
        kid = k["kernel_id"]
        if not kid.strip() or kid in external_anchors or kid in fwd_ids:
            return False
        fwd_ids.add(kid)
        produced_by[kid] = _extract_declared_tokens(k, is_bwd=False)
    for bk in bwd_kernels:
        if not isinstance(bk, dict) or "kernel_id" not in bk or not isinstance(bk["kernel_id"], str):
            return False
        kid = bk["kernel_id"]
        if not kid.strip() or kid in external_anchors or kid in fwd_ids or kid in bwd_ids:
            return False
        bwd_ids.add(kid)
        produced_by[kid] = _extract_declared_tokens(bk, is_bwd=True)

    declared_kernels = fwd_ids | bwd_ids
    valid_sources = declared_kernels | external_anchors

    nodes: set[str] = set(declared_kernels)
    adj: dict[str, set[str]] = {nid: set() for nid in nodes}
    indeg: dict[str, int] = {nid: 0 for nid in nodes}

    def _add_edge(u: str, v: str) -> bool:
        if u not in valid_sources or v not in declared_kernels or u == v:
            return False
        if u not in nodes:
            nodes.add(u)
            adj[u] = set()
            indeg[u] = 0
        if v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1
        return True

    def _tensor_produced_by(src: str, tid: Any, *, is_bwd_edge: bool, require_tid: bool = False) -> bool:
        if require_tid:
            if not isinstance(tid, str) or not tid.strip():
                return False
        elif tid is None:
            return True
        tid_s = tid.strip() if isinstance(tid, str) else str(tid).strip()
        if not tid_s:
            return not require_tid
        if src in external_anchors:
            return True
        ptoks = produced_by.get(src, set())
        if tid_s in ptoks or tid_s.split("[", 1)[0] in ptoks:
            return True
        if is_bwd_edge and src in bwd_fa_grad_writers:
            explicit_cots = fa_explicit_cots.get(src)
            if explicit_cots is not None:
                return tid_s in explicit_cots
            if src in bwd_fa_reducers:
                return False
            fk_src = bwd_fwd_kid.get(src, "")
            valid_in = fwd_in_cut_tids.get(fk_src, set())
            if tid_s.startswith("d_") and tid_s[2:] in valid_in:
                return True
        return False

    for e in cut_edges:
        if not isinstance(e, dict) or not isinstance(e.get("src_kernel"), str) or not isinstance(e.get("dst_kernel"), str):
            return False
        src_k = e["src_kernel"]
        dst_k = e["dst_kernel"]
        if src_k not in (fwd_ids | {"CACHE"}) or dst_k not in fwd_ids:
            return False
        if not _tensor_produced_by(src_k, e.get("tensor_id"), is_bwd_edge=False, require_tid=True):
            return False
        fwd_in_cut_tids.setdefault(dst_k, set()).add(e["tensor_id"].strip())
        if not _add_edge(src_k, dst_k):
            return False

    for sa in saved_activations:
        if not isinstance(sa, dict) or not isinstance(sa.get("producer_kernel"), str):
            return False
        prod = sa["producer_kernel"]
        if prod not in (fwd_ids | external_anchors):
            return False
        sa_tid = sa.get("tensor_id")
        if not isinstance(sa_tid, str) or not sa_tid.strip():
            return False
        if sa.get("decision") != "recompute_in_bwd":
            if not _tensor_produced_by(prod, sa_tid, is_bwd_edge=False, require_tid=True):
                return False
        consumers = sa.get("consumer_bwd_kernels")
        if consumers is not None and not isinstance(consumers, (list, tuple)):
            return False
        for dst in consumers or ():
            if not isinstance(dst, str) or dst not in bwd_ids:
                return False
            if not _add_edge(prod, dst):
                return False

    for be in bwd_cut_edges:
        if not isinstance(be, dict) or not isinstance(be.get("src_kernel"), str) or not isinstance(be.get("dst_kernel"), str):
            return False
        src_b = be["src_kernel"]
        dst_b = be["dst_kernel"]
        if src_b not in bwd_ids or dst_b not in bwd_ids:
            return False
        if not _tensor_produced_by(src_b, be.get("tensor_id"), is_bwd_edge=True, require_tid=True):
            return False
        if not _add_edge(src_b, dst_b):
            return False

    q = [nid for nid, deg in indeg.items() if deg == 0]
    visited = 0
    while q:
        u = q.pop()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == len(nodes)


def _synthesize_backward_blueprint(
    contracts: list[KernelContract],
    fwd_meta_list: list[dict[str, Any]],
    by_id: dict[int, OpNode],
    roles: dict[int, tuple[str, int]],
    eval_inv_ids: set[int],
    node_to_in_kidx: dict[int, int],
    node_to_out_kidx: dict[int, int],
    cut_edges: list[dict[str, Any]],
    device: GPU,
    b_elem: float,
    dtype: str,
    *,
    recompute_policy: str,
    memory_budget_mb: float | None,
    max_regs_per_thread: int,
    tot_hbm_before: float,
    tot_hbm_after: float,
    tot_t_before: float,
    tot_t_after: float,
    output_node_ids: set[int] | None = None,
    diff_output_node_ids: Sequence[int] | None = None,
    input_grad_policy: str = "all_float_inputs",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Synthesize Checkmate saved-activation plan with transitive anchor closure, reverse-topo backward kernels,
    exact shared-HW + DAG precedence timing, shared-weight joins, and strict joint acyclicity check."""
    from .ptx_verify import _CANON_DTYPE, infer_fp_error_bound

    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    l2_b = float(device.l2_bytes)
    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    max_warps_sm = float(_max_warps_per_sm(device))
    reg_file_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    hbm_fast_bytes = max(float(device.sram_bytes), float(device.sm_sram_bytes))
    dt_key = str(dtype).lower().strip()
    safe_dt = _CANON_DTYPE.get(dt_key)
    out_nids_set = set(output_node_ids or ())

    # Step 0: Exact reverse autodiff liveness walk from differentiable returned outputs ONLY
    live_bwd_nodes: set[int] = set()
    if diff_output_node_ids is not None:
        seed_q = [int(nid) for nid in diff_output_node_ids if int(nid) in by_id]
    else:
        seed_q = [
            int(nid) for nid in out_nids_set
            if int(nid) in by_id and (by_id[int(nid)].requires_grad_in or by_id[int(nid)].requires_grad_param)
        ]
    while seed_q:
        cur_nid = seed_q.pop()
        if cur_nid in live_bwd_nodes:
            continue
        cnd = by_id.get(cur_nid)
        if cnd is None:
            continue
        if not (cnd.requires_grad_in or cnd.requires_grad_param):
            continue
        live_bwd_nodes.add(cur_nid)
        in_ps = cnd.attrs.get("input_parents")
        op_cg = cnd.attrs.get("operand_carries_grad")
        if in_ps is not None and op_cg is not None and len(in_ps) == len(op_cg):
            for p_nid, p_cg in zip(in_ps, op_cg):
                if p_nid is not None and p_cg and p_nid in by_id and p_nid not in live_bwd_nodes:
                    seed_q.append(int(p_nid))
        elif cnd.requires_grad_in:
            for p_nid in cnd.parents:
                if p_nid in by_id and p_nid not in live_bwd_nodes:
                    seed_q.append(int(p_nid))

    def _node_live_dx(nd: OpNode) -> bool:
        if nd.id not in live_bwd_nodes:
            return False
        op_cg = nd.attrs.get("operand_carries_grad")
        op_ip = nd.attrs.get("operand_is_param")
        op_ib = nd.attrs.get("operand_is_buffer")
        op_id = nd.attrs.get("operand_is_diff_dtype")
        if op_cg is not None and op_ip is not None and len(op_cg) == len(op_ip):
            for i_o in range(len(op_cg)):
                is_b = bool(op_ib[i_o]) if (op_ib is not None and i_o < len(op_ib)) else False
                is_d = bool(op_id[i_o]) if (op_id is not None and i_o < len(op_id)) else True
                if op_cg[i_o] and (not op_ip[i_o]) and (not is_b) and is_d:
                    return True
            return False
        return bool(nd.requires_grad_in)

    def _node_live_dw(nd: OpNode) -> bool:
        if nd.id not in live_bwd_nodes:
            return False
        op_tp = nd.attrs.get("operand_trainable_param")
        if op_tp is not None:
            return any(bool(v) for v in op_tp)
        return bool(nd.requires_grad_param)

    # Identify all forward cut tensor IDs (already materialized to HBM between forward kernels)
    cut_tensor_pids: set[int] = set()
    for ce in cut_edges:
        t_s = str(ce.get("tensor_id", ""))
        if t_s.startswith("t") and t_s[1:].isdigit():
            cut_tensor_pids.add(int(t_s[1:]))
    externalized_pids: set[int] = cut_tensor_pids | out_nids_set
    diff_out_nids_set: set[int] = (
        {int(nid) for nid in diff_output_node_ids if int(nid) in by_id}
        if diff_output_node_ids is not None
        else set(out_nids_set)
    )

    # Step 1: Decide which backward kernels (dX / prep / dW) exist for each forward kernel K_i
    n_fwd = len(contracts)
    live_knodes_of: dict[int, list[OpNode]] = {}
    dx_kid_of: dict[int, str | None] = {}
    dx_terminal_kid_of: dict[int, str | None] = {}
    fa_operand_prods_of: dict[int, dict[str, Any]] = {}
    prep_kid_of: dict[int, str | None] = {}
    dw_kid_of: dict[int, str | None] = {}
    fwd_needs_dx: dict[int, bool] = {}
    fwd_needs_dw: dict[int, bool] = {}

    for fk_idx, fkc in enumerate(contracts):
        fmeta = fwd_meta_list[fk_idx]
        g_kind = str(fmeta["g_kind"])
        knodes_all: list[OpNode] = fmeta["knodes"]
        live_kn = [nd for nd in knodes_all if nd.id in live_bwd_nodes]
        live_knodes_of[fk_idx] = live_kn
        kid = fkc.kernel_id
        if g_kind == "flash_attention":
            has_grad = bool(live_kn) and any(_node_live_dx(nd) or _node_live_dw(nd) for nd in live_kn)
            attn_m = fmeta.get("meta") or {}
            is_empty = (
                int(attn_m.get("b_heads", 0)) == 0
                or int(attn_m.get("n_q", 0)) == 0
                or int(attn_m.get("n_kv", 0)) == 0
                or int(attn_m.get("d_v", 0)) == 0
            )
            fwd_needs_dx[fk_idx] = has_grad
            fwd_needs_dw[fk_idx] = False
            if has_grad:
                prep_kid_of[fk_idx] = None if is_empty else f"B_{kid}_prep"
                dx_kid_of[fk_idx] = f"B_{kid}_bwd"
                dx_terminal_kid_of[fk_idx] = f"B_{kid}_bwd"
            else:
                prep_kid_of[fk_idx] = None
                dx_kid_of[fk_idx] = None
                dx_terminal_kid_of[fk_idx] = None
            dw_kid_of[fk_idx] = None
            continue

        needs_dx = any(_node_live_dx(nd) for nd in live_kn)
        needs_dw = any(_node_live_dw(nd) for nd in live_kn)
        fwd_needs_dx[fk_idx] = needs_dx
        fwd_needs_dw[fk_idx] = needs_dw
        prep_kid_of[fk_idx] = None
        dx_kid_of[fk_idx] = f"B_{kid}_dx" if needs_dx else None
        dx_terminal_kid_of[fk_idx] = dx_kid_of[fk_idx]
        if needs_dw:
            if g_kind == "triton_sram_2d_tile":
                dw_kid_of[fk_idx] = f"B_{kid}_dw_reduce"
            else:
                dw_kid_of[fk_idx] = f"B_{kid}_dw"
        else:
            dw_kid_of[fk_idx] = None

    # Exact grad-carrying inter-kernel consumer edges `(src_k, dst_k, pid)` (ignores detached consumer edges!)
    grad_cut_edge_keys: set[tuple[int, int, int]] = set()
    for dst_idx in range(n_fwd):
        live_dst_nodes = live_knodes_of[dst_idx]
        if not live_dst_nodes:
            continue
        dst_all_ids = {nd.id for nd in fwd_meta_list[dst_idx]["knodes"]}
        for nd in live_dst_nodes:
            in_ps = nd.attrs.get("input_parents")
            op_cg = nd.attrs.get("operand_carries_grad")
            op_ip = nd.attrs.get("operand_is_param") or ()
            op_ib = nd.attrs.get("operand_is_buffer") or ()
            if in_ps is not None and op_cg is not None and len(in_ps) == len(op_cg):
                for i_o, pid in enumerate(in_ps):
                    if pid is None or pid in dst_all_ids or pid in eval_inv_ids:
                        continue
                    is_p = bool(op_ip[i_o]) if i_o < len(op_ip) else False
                    is_b = bool(op_ib[i_o]) if i_o < len(op_ib) else False
                    if (not is_p) and (not is_b) and op_cg[i_o]:
                        src_k = node_to_out_kidx.get(int(pid))
                        if src_k is not None and src_k != dst_idx and int(pid) in live_bwd_nodes:
                            grad_cut_edge_keys.add((src_k, dst_idx, int(pid)))
            elif _node_live_dx(nd):
                for pid in nd.parents:
                    if pid in dst_all_ids or pid in eval_inv_ids:
                        continue
                    src_k = node_to_out_kidx.get(int(pid))
                    if src_k is not None and src_k != dst_idx and int(pid) in live_bwd_nodes:
                        grad_cut_edge_keys.add((src_k, dst_idx, int(pid)))

    def _live_cotangents_for_kernel(fk_i: int) -> tuple[list[str], float]:
        """Derive backward cotangent inputs strictly from live differentiable forward output slots (never checkpoints!)."""
        k_nodes = live_knodes_of[fk_i]
        c_lbls: list[str] = []
        c_bytes = 0.0
        for nd in k_nodes:
            is_diff_out = nd.id in diff_out_nids_set
            has_grad_cons = any(sk == fk_i and pid == nd.id for (sk, _dk, pid) in grad_cut_edge_keys)
            if is_diff_out or has_grad_cons:
                lbl = f"d_t{nd.id}"
                if lbl not in c_lbls:
                    c_lbls.append(lbl)
                    c_bytes += _node_primary_out_bytes(nd)
        if not c_lbls and k_nodes:
            nd_last = k_nodes[-1]
            c_lbls.append(f"d_t{nd_last.id}")
            c_bytes += _node_primary_out_bytes(nd_last)
        return c_lbls, c_bytes

    # Pre-pass: identify internal/boundary DAG tensors already needed as primals by downstream VJPs
    # so output-sufficient unary ops (`sigmoid(x).square()`) reuse `t0` without redundantly saving `x`!
    retained_by_downstream_pids: set[int] = set()
    for fk_idx_p in range(n_fwd):
        g_k_p = str(fwd_meta_list[fk_idx_p]["g_kind"])
        if g_k_p == "flash_attention":
            continue
        dx_p = dx_kid_of[fk_idx_p]
        dw_p = dw_kid_of[fk_idx_p]
        for nd_p in live_knodes_of[fk_idx_p]:
            n_dx_p = bool(dx_p is not None and _node_live_dx(nd_p))
            n_dw_p = bool(dw_p is not None and _node_live_dw(nd_p))
            if not n_dx_p and not n_dw_p:
                continue
            r_dx_p = _op_required_operand_indices(nd_p, need_dx=n_dx_p, need_dw=False, output_already_materialized=False)
            r_dw_p = _op_required_operand_indices(nd_p, need_dx=False, need_dw=n_dw_p, output_already_materialized=False)
            in_ps_p = nd_p.attrs.get("input_parents") or ()
            for idx_p in set(r_dx_p["save_operand_indices"]) | set(r_dw_p["save_operand_indices"]):
                if idx_p < len(in_ps_p) and in_ps_p[idx_p] is not None:
                    retained_by_downstream_pids.add(int(in_ps_p[idx_p]))

    # Step 2: Collect backward activation dependencies (Checkmate candidate set) + persistent buffer primals
    cand_order: list[str] = []
    cand_map: dict[str, dict[str, Any]] = {}
    ext_key_to_tid: dict[tuple[Any, ...], str] = {}
    bwd_buf_read_bytes: dict[str, float] = {}
    bwd_buf_input_labels: dict[str, list[str]] = {}
    bwd_buf_seen: dict[str, set[tuple[Any, ...]]] = {}

    def _add_bwd_buffer_primal(cid: str, key: tuple[Any, ...], label: str, nbytes: float) -> None:
        if not cid or nbytes < 0.0:
            return
        seen_s = bwd_buf_seen.setdefault(cid, set())
        if key in seen_s:
            return
        seen_s.add(key)
        bwd_buf_read_bytes[cid] = bwd_buf_read_bytes.get(cid, 0.0) + float(nbytes)
        bwd_buf_input_labels.setdefault(cid, []).append(label)

    def _register_buffer_primal_for_node(nd: OpNode, op_idx: int, cons: list[str]) -> None:
        op_rids = nd.attrs.get("operand_root_ids") or ()
        op_bs = nd.attrs.get("operand_bytes") or ()
        in_shs = nd.attrs.get("in_shapes") or ()
        trid = op_rids[op_idx] if op_idx < len(op_rids) else None
        matched_buf: dict[str, Any] | None = None
        for ext in nd.attrs.get("external_inputs") or ():
            if ext.get("is_buffer") and (trid is None or ext.get("root_id") == trid):
                matched_buf = ext
                break
        b_sh = matched_buf.get("shape", ()) if matched_buf is not None else (in_shs[op_idx] if op_idx < len(in_shs) else ())
        b_nb = float(matched_buf.get("bytes", 0.0)) if matched_buf is not None else (float(op_bs[op_idx]) if op_idx < len(op_bs) else 0.0)
        nm_b = nd.name.lower()
        if nm_b == "where" and op_idx == 0:
            b_tag = "buf_cond"
        elif nm_b in ("masked_fill", "masked_fill_") and op_idx == 1:
            b_tag = "buf_mask"
        elif nm_b in ("index_select", "gather", "take", "embedding"):
            b_tag = "buf_idx"
        else:
            b_tag = f"buf_{op_idx}"
        lbl_b = f"{b_tag} {_fmt_shape(b_sh)} ({_fmt_mb(b_nb)})".replace("  ", " ")
        b_key = ("buf", trid if trid is not None else (nd.id, op_idx), tuple(int(s) for s in b_sh))
        for cid in cons:
            _add_bwd_buffer_primal(cid, b_key, lbl_b, b_nb)

    def _get_ext_tid(ext: dict[str, Any]) -> str:
        ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
        if ek not in ext_key_to_tid:
            idx_e = len(ext_key_to_tid)
            ext_key_to_tid[ek] = "x" if idx_e == 0 else f"x{idx_e}"
        return ext_key_to_tid[ek]

    # Pre-register external input IDs in deterministic forward order so `x`, `x1`, ... match K1.inputs!
    for fmeta_pre in fwd_meta_list:
        for nd_pre in fmeta_pre["knodes"]:
            for ext_pre in nd_pre.attrs.get("external_inputs") or ():
                if not ext_pre.get("is_buffer"):
                    _get_ext_tid(ext_pre)

    def _register_cand(
        tensor_id: str,
        producer_kernel: str,
        consumer_bwd_ids: list[str],
        shape: Sequence[int],
        nbytes: float,
        *,
        is_mandatory: bool,
        is_cheap: bool,
        producer_backend: str,
        recompute_w: float,
        recompute_f: float,
        decision_fixed: str | None = None,
        score_matrix_bytes: float = 0.0,
        is_internal: bool = False,
        owner_fk_idx: int | None = None,
        dag_pid: int | None = None,
        custom_reason: str | None = None,
    ) -> None:
        nb_clean = max(0.0, float(nbytes))
        valid_consumers = [c for c in consumer_bwd_ids if c]
        if not valid_consumers:
            return
        if tensor_id in cand_map:
            existing = cand_map[tensor_id]
            for cid in valid_consumers:
                if cid not in existing["consumer_bwd_kernels"]:
                    existing["consumer_bwd_kernels"].append(cid)
            if is_mandatory:
                existing["is_mandatory"] = True
            if existing.get("dag_pid") is None and dag_pid is not None:
                existing["dag_pid"] = dag_pid
            return
        cand_order.append(tensor_id)
        cand_map[tensor_id] = {
            "tensor_id": tensor_id,
            "producer_kernel": producer_kernel,
            "consumer_bwd_kernels": list(dict.fromkeys(valid_consumers)),
            "shape": [int(s) for s in shape],
            "bytes": int(round(nb_clean)),
            "is_mandatory": bool(is_mandatory),
            "is_cheap": bool(is_cheap),
            "producer_backend": producer_backend,
            "recompute_w": max(0.0, float(recompute_w)),
            "recompute_f": max(1.0, float(recompute_f)),
            "decision_fixed": decision_fixed,
            "score_matrix_bytes": max(0.0, float(score_matrix_bytes)),
            "is_internal": bool(is_internal),
            "owner_fk_idx": owner_fk_idx,
            "dag_pid": dag_pid,
            "custom_reason": custom_reason,
        }

    def _producer_recompute_profile(pid: int) -> tuple[str, str, bool, bool, float, float]:
        """Return `(producer_kernel, backend, is_mandatory, is_cheap, recompute_w, recompute_f)` for DAG tensor `pid`."""
        pnd = by_id[pid]
        src_k = node_to_out_kidx.get(pid)
        if src_k is None:
            return "INPUT", "input", True, False, 0.0, f_alu
        pkc = contracts[src_k]
        pmeta = fwd_meta_list[src_k]
        p_kind = str(pmeta["g_kind"])
        p_nodes: list[OpNode] = pmeta["knodes"]
        all_pure = all(_op_is_recomputable(x) for x in p_nodes) and _op_is_recomputable(pnd)
        is_mandatory = not all_pure
        is_cheap = (not is_mandatory) and (p_kind in ("triton_fused", "triton_sram_2d_tile"))
        if p_kind == "cublas":
            rw = float(pnd.W_fwd)
            rf = f_tc
        elif p_kind == "flash_attention":
            rw = float(pkc.W_GFLOP) * 1e9
            rf = f_tc
        else:
            rw = float(sum(x.W_fwd for x in p_nodes if x.id <= pid)) or float(pnd.W_fwd)
            if rw <= 0.0:
                rw = max(1.0, float(pnd.attrs.get("out_bytes", 0.0)) / max(b_elem, 1.0))
            rf = f_alu
        return pkc.kernel_id, p_kind, is_mandatory, is_cheap, rw, rf

    def _register_operand_for_node(
        nd: OpNode,
        op_idx: int,
        cons: list[str],
        in_set: set[int],
        fk_idx: int,
        fkc: KernelContract,
        g_kind: str,
    ) -> None:
        in_ps = nd.attrs.get("input_parents") or ()
        if op_idx >= len(in_ps):
            return
        op_ip = nd.attrs.get("operand_is_param") or ()
        op_ib = nd.attrs.get("operand_is_buffer") or ()
        if (op_idx < len(op_ip) and op_ip[op_idx]) or (op_idx < len(op_ib) and op_ib[op_idx]):
            return
        pid = in_ps[op_idx]
        if pid is not None:
            if pid in eval_inv_ids or pid not in by_id:
                return
            pnd = by_id[pid]
            if pid in in_set:
                is_impure_int = not _op_is_recomputable(pnd)
                is_heavy_int = pnd.kind in ("gemm", "sdpa", "fft") or _is_fft_op(pnd)
                rw_int = float(pnd.W_fwd)
                if rw_int <= 0.0:
                    rw_int = max(1.0, _node_primary_out_bytes(pnd) / max(b_elem, 1.0))
                _register_cand(
                    f"t{pid}",
                    fkc.kernel_id,
                    cons,
                    pnd.attrs.get("out_shape", ()),
                    _node_primary_out_bytes(pnd),
                    is_mandatory=is_impure_int,
                    is_cheap=(not is_impure_int) and (not is_heavy_int),
                    producer_backend=g_kind,
                    recompute_w=rw_int,
                    recompute_f=f_tc if pnd.kind == "gemm" else f_alu,
                    is_internal=(pid not in externalized_pids),
                    owner_fk_idx=fk_idx,
                    dag_pid=pid,
                )
            else:
                pk, pbk, pmand, pcheap, rw, rf = _producer_recompute_profile(pid)
                _register_cand(
                    f"t{pid}",
                    pk,
                    cons,
                    pnd.attrs.get("out_shape", ()),
                    _node_primary_out_bytes(pnd),
                    is_mandatory=pmand,
                    is_cheap=pcheap,
                    producer_backend=pbk,
                    recompute_w=rw,
                    recompute_f=rf,
                    is_internal=False,
                    owner_fk_idx=node_to_out_kidx.get(pid),
                    dag_pid=pid,
                )
        else:
            # Match external input by root_id
            op_rids = nd.attrs.get("operand_root_ids") or ()
            target_rid = op_rids[op_idx] if op_idx < len(op_rids) else None
            matched_ext: dict[str, Any] | None = None
            for ext in nd.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    continue
                if target_rid is not None and ext.get("root_id") == target_rid:
                    matched_ext = ext
                    break
            if matched_ext is None:
                # Fallback to non-buffer external inputs by ordinal
                non_buf_exts = [e for e in (nd.attrs.get("external_inputs") or ()) if not e.get("is_buffer")]
                if non_buf_exts:
                    matched_ext = non_buf_exts[min(op_idx, len(non_buf_exts) - 1)]
            if matched_ext is not None:
                etid = _get_ext_tid(matched_ext)
                _register_cand(
                    etid,
                    "INPUT",
                    cons,
                    matched_ext.get("shape", ()),
                    float(matched_ext.get("bytes", 0.0)),
                    is_mandatory=True,
                    is_cheap=False,
                    producer_backend="input",
                    recompute_w=0.0,
                    recompute_f=f_alu,
                    is_internal=False,
                    owner_fk_idx=None,
                    dag_pid=None,
                )

    # Track forward LSE / PhiloxRNG side-output bytes to add to live forward FlashAttention contracts
    fwd_extra_writes: dict[int, list[tuple[str, float]]] = {}

    for fk_idx, fkc in enumerate(contracts):
        fmeta = fwd_meta_list[fk_idx]
        g_kind = str(fmeta["g_kind"])
        knodes = live_knodes_of[fk_idx]
        if not knodes:
            continue
        all_knodes: list[OpNode] = fmeta["knodes"]
        in_set = {nd.id for nd in all_knodes}
        dx_kid = dx_kid_of[fk_idx]
        prep_kid = prep_kid_of[fk_idx]
        dw_kid = dw_kid_of[fk_idx]
        if dx_kid is None and dw_kid is None:
            continue

        if g_kind == "flash_attention":
            attn_m = fmeta.get("meta") or {}
            b_h_a = int(attn_m.get("b_heads", 0))
            n_q_a = int(attn_m.get("n_q", 0))
            n_kv_a = int(attn_m.get("n_kv", 0))
            d_v_a = int(attn_m.get("d_v", 0))
            if b_h_a <= 0 or n_q_a <= 0 or n_kv_a <= 0 or d_v_a <= 0:
                continue
            b_prod_a = max(1, int(attn_m.get("batch", 1)))
            h_q_a = max(1, int(attn_m.get("h_q", b_h_a)))
            o_sh_a = attn_m.get("out_shape") or (b_prod_a, h_q_a, n_q_a, d_v_a)
            lse_sh = [b_prod_a, h_q_a, n_q_a] if (b_prod_a * h_q_a == b_h_a) else [b_h_a, n_q_a]
            lse_b = float(b_h_a * n_q_a) * 4.0
            score_b = float(b_h_a * n_q_a * n_kv_a) * b_elem
            o_b = float(math.prod(int(s) for s in o_sh_a)) * b_elem
            source_fa = str(attn_m.get("source", "manual_unfused_attention"))
            dropout_p_a = float(attn_m.get("dropout_p", 0.0))

            # Charge forward LSE write once on non-split-KV FlashAttention forward contract!
            if not any("LSE" in str(o_lbl) for o_lbl in fkc.outputs):
                fwd_extra_writes.setdefault(fk_idx, []).append(
                    (f"LSE {_fmt_shape(lse_sh)} fp32 ({_fmt_mb(lse_b)})", lse_b)
                )
            if dropout_p_a > 0.0:
                fwd_extra_writes.setdefault(fk_idx, []).append(("PhiloxRNG [2] int64 (16 B)", 16.0))

            # Compact LSE: for manual unfused attention avoids O(N^2) score matrix; native SDPA already saves LSE
            _register_cand(
                f"{fkc.kernel_id}_LSE",
                fkc.kernel_id,
                [dx_kid],
                lse_sh,
                lse_b,
                is_mandatory=True,
                is_cheap=False,
                producer_backend="flash_attention",
                recompute_w=0.0,
                recompute_f=f_tc,
                decision_fixed="lse_compact",
                score_matrix_bytes=(0.0 if source_fa == "native_sdpa" else score_b),
                owner_fk_idx=fk_idx,
                custom_reason=(
                    f"native SDPA retains compact fp32 LSE ({_fmt_mb(lse_b)}); S,P recomputed inside SRAM"
                    if source_fa == "native_sdpa"
                    else None
                ),
            )
            if dropout_p_a > 0.0:
                _register_cand(
                    f"{fkc.kernel_id}_philox_rng",
                    fkc.kernel_id,
                    [dx_kid],
                    [2],
                    16.0,
                    is_mandatory=True,
                    is_cheap=False,
                    producer_backend="flash_attention",
                    recompute_w=0.0,
                    recompute_f=f_alu,
                    owner_fk_idx=fk_idx,
                    custom_reason="mandatory 16-byte Philox (seed, offset) RNG state for exact SDPA dropout replay",
                )

            # Bind O strictly to attention anchor_id (or a direct non-GQA sink descendant of anchor_id — NEVER absorbed GQA K/V clone!)
            anchor_id = int(attn_m.get("anchor_id", all_knodes[0].id if all_knodes else 0))
            internal_p_fa = {pid for nd in all_knodes for pid in nd.parents if pid in in_set}
            non_gqa_sinks = [
                nd for nd in all_knodes
                if nd.id not in internal_p_fa and not nd.attrs.get("gqa_expand_clone")
            ]
            out_oid = anchor_id
            if non_gqa_sinks:
                # Prefer anchor_id if it is a sink; else a sink whose ancestry includes anchor_id (post-attention copy)
                if any(nd.id == anchor_id for nd in non_gqa_sinks):
                    out_oid = anchor_id
                else:
                    out_oid = non_gqa_sinks[-1].id
            out_nd_o = by_id.get(out_oid)
            if out_nd_o is not None and out_nd_o.attrs.get("out_shape"):
                o_sh_a = out_nd_o.attrs["out_shape"]
                o_b = float(out_nd_o.attrs.get("out_bytes", o_b))
            # Keep O mandatory so budget demotion never silently drops O without emitting full FA forward replay!
            _register_cand(
                f"t{out_oid}",
                fkc.kernel_id,
                [c for c in (prep_kid, dx_kid) if c],
                o_sh_a,
                o_b,
                is_mandatory=True,
                is_cheap=False,
                producer_backend="flash_attention",
                recompute_w=float(fkc.W_GFLOP) * 1e9,
                recompute_f=f_tc,
                owner_fk_idx=fk_idx,
                dag_pid=out_oid,
                custom_reason="mandatory FlashAttention output O required by Preprocess D = rowsum(dO * O)",
            )
            # Saved Q, K, V (and non-causal attn_mask) inputs to FlashAttention:
            # MUST remain mandatory because triton_flash_attn_bwd replays S,P only, not upstream Q/K/V producers!
            seen_fa_pids: set[int] = set()
            seen_fa_exts: set[str] = set()
            for nd in all_knodes:
                for pid in nd.parents:
                    if pid in in_set or pid in seen_fa_pids or pid in eval_inv_ids:
                        continue
                    if pid not in by_id:
                        continue
                    pnd = by_id[pid]
                    if attn_m.get("is_causal") and pnd.attrs.get("is_triangular_mask", False):
                        continue
                    seen_fa_pids.add(pid)
                    pk, pbk, _pmand, _pcheap, rw, rf = _producer_recompute_profile(pid)
                    _register_cand(
                        f"t{pid}",
                        pk,
                        [dx_kid],
                        pnd.attrs.get("out_shape", ()),
                        _node_primary_out_bytes(pnd),
                        is_mandatory=True,
                        is_cheap=False,
                        producer_backend=pbk,
                        recompute_w=rw,
                        recompute_f=rf,
                        owner_fk_idx=node_to_out_kidx.get(pid),
                        dag_pid=pid,
                        custom_reason="mandatory FlashAttention input operand (triton_flash_attn_bwd replays S,P only)",
                    )
                for ext in nd.attrs.get("external_inputs") or ():
                    if ext.get("is_buffer"):
                        continue
                    etid = _get_ext_tid(ext)
                    if etid in seen_fa_exts:
                        continue
                    seen_fa_exts.add(etid)
                    _register_cand(
                        etid,
                        "INPUT",
                        [dx_kid],
                        ext.get("shape", ()),
                        float(ext.get("bytes", 0.0)),
                        is_mandatory=True,
                        is_cheap=False,
                        producer_backend="input",
                        recompute_w=0.0,
                        recompute_f=f_alu,
                        owner_fk_idx=None,
                        dag_pid=None,
                    )
            continue

        # General & cuBLAS operand-exact candidate registration (+ buffer primals & eval BN running stats)
        for nd in knodes:
            need_dx_nd = bool(dx_kid is not None and _node_live_dx(nd))
            need_dw_nd = bool(dw_kid is not None and _node_live_dw(nd))
            if not need_dx_nd and not need_dw_nd:
                continue
            out_mat = bool(nd.id in externalized_pids or nd.id in retained_by_downstream_pids)
            req_dx_info = _op_required_operand_indices(
                nd, need_dx=need_dx_nd, need_dw=False, output_already_materialized=out_mat
            )
            req_dw_info = _op_required_operand_indices(
                nd, need_dx=False, need_dw=need_dw_nd, output_already_materialized=False
            )
            # Combine activation operand indices -> consumers
            op_to_cons: dict[int, list[str]] = {}
            buf_to_cons: dict[int, list[str]] = {}
            if dx_kid is not None:
                for idx_o in req_dx_info["save_operand_indices"]:
                    op_to_cons.setdefault(idx_o, []).append(dx_kid)
                for idx_b in req_dx_info["buffer_primal_indices"]:
                    buf_to_cons.setdefault(idx_b, []).append(dx_kid)
            if dw_kid is not None:
                for idx_o in req_dw_info["save_operand_indices"]:
                    if dw_kid not in op_to_cons.setdefault(idx_o, []):
                        op_to_cons[idx_o].append(dw_kid)
                for idx_b in req_dw_info["buffer_primal_indices"]:
                    if dw_kid not in buf_to_cons.setdefault(idx_b, []):
                        buf_to_cons[idx_b].append(dw_kid)

            for idx_o, c_list in sorted(op_to_cons.items()):
                _register_operand_for_node(nd, idx_o, c_list, in_set, fk_idx, fkc, g_kind)
            for idx_b, c_list in sorted(buf_to_cons.items()):
                _register_buffer_primal_for_node(nd, idx_b, c_list)

            # Eval-mode BatchNorm requires persistent running_var (for dX & dGamma) and running_mean (for dGamma)!
            if nd.name.lower() == "native_batch_norm" and not bool(nd.attrs.get("bn_training", True)):
                rv_b = float(nd.attrs.get("bn_running_var_bytes", 0) or 0)
                rm_b = float(nd.attrs.get("bn_running_mean_bytes", 0) or 0)
                r_sh = nd.attrs.get("bn_running_shape") or ()
                if need_dx_nd and dx_kid is not None and rv_b > 0.0:
                    _add_bwd_buffer_primal(
                        dx_kid,
                        ("bn_rv", nd.id),
                        f"bn_running_var {_fmt_shape(r_sh)} ({_fmt_mb(rv_b)})".replace("  ", " "),
                        rv_b,
                    )
                if need_dw_nd and dw_kid is not None and bool(nd.attrs.get("bn_weight_requires_grad", False)):
                    if rm_b > 0.0:
                        _add_bwd_buffer_primal(
                            dw_kid,
                            ("bn_rm", nd.id),
                            f"bn_running_mean {_fmt_shape(r_sh)} ({_fmt_mb(rm_b)})".replace("  ", " "),
                            rm_b,
                        )
                    if rv_b > 0.0:
                        _add_bwd_buffer_primal(
                            dw_kid,
                            ("bn_rv", nd.id),
                            f"bn_running_var {_fmt_shape(r_sh)} ({_fmt_mb(rv_b)})".replace("  ", " "),
                            rv_b,
                        )

            # Output-sufficient unary op (`sigmoid`, `tanh`, `relu`, `softmax`): reuse output t{nd.id} directly!
            if req_dx_info["use_output_primal"] and dx_kid is not None:
                is_int_primal = nd.id not in externalized_pids
                _register_cand(
                    f"t{nd.id}",
                    fkc.kernel_id,
                    [dx_kid],
                    nd.attrs.get("out_shape", ()),
                    _node_primary_out_bytes(nd),
                    is_mandatory=False,
                    is_cheap=_op_is_recomputable(nd),
                    producer_backend=g_kind,
                    recompute_w=max(1.0, float(nd.W_fwd)),
                    recompute_f=f_alu,
                    is_internal=is_int_primal,
                    owner_fk_idx=fk_idx,
                    dag_pid=nd.id,
                    custom_reason=(
                        f"output-sufficient {nd.name} shares retained output t{nd.id} with downstream VJP"
                        if is_int_primal
                        else f"output-sufficient {nd.name} reuses emitted output t{nd.id} (no extra forward HBM write)"
                    ),
                )

            # Extra mandatory saves (native_dropout boolean mask, training native_batch_norm stats)
            all_extra = list(req_dx_info["extra_mandatory_saves"]) + list(req_dw_info["extra_mandatory_saves"])
            seen_ex_tid: set[str] = set()
            for ex_tid, ex_sh, ex_b, ex_reason in all_extra:
                if ex_tid in seen_ex_tid:
                    continue
                seen_ex_tid.add(ex_tid)
                ex_cons = [c for c in (dx_kid if need_dx_nd else None, dw_kid if need_dw_nd else None) if c]
                _register_cand(
                    ex_tid,
                    fkc.kernel_id,
                    ex_cons,
                    ex_sh,
                    ex_b,
                    is_mandatory=True,
                    is_cheap=False,
                    producer_backend=g_kind,
                    recompute_w=0.0,
                    recompute_f=f_alu,
                    is_internal=True,
                    owner_fk_idx=fk_idx,
                    dag_pid=None,
                    custom_reason=ex_reason,
                )

    # Helper: recursive replay dependency closure terminating at retained anchors (INPUT / CACHE / saved tensors)
    # Tracks exact deduplicated ops, parameter weights, and buffers required to replay `target_pid`!
    def _collect_replay_closure(
        target_pid: int,
        saved_tids: set[str],
        recomputed_tids: set[str],
    ) -> dict[str, Any]:
        visited_ops: set[int] = set()
        anchors: dict[str, dict[str, Any]] = {}
        param_roots: dict[int, float] = {}
        fallback_p = 0.0
        buf_seen_rep: set[tuple[Any, ...]] = set()
        buf_bytes_rep = 0.0
        buf_labels_rep: list[str] = []
        tot_w = 0.0
        tot_w_tc = 0.0
        tot_w_alu = 0.0
        has_heavy = False
        target_kidx = node_to_out_kidx.get(target_pid)
        stack: list[int] = [target_pid]

        def _fail_closure() -> dict[str, Any]:
            return {
                "ok": False, "anchors": [], "ops": [], "w_tot": 0.0, "w_tc": 0.0, "w_alu": 0.0,
                "eff_f": f_alu, "param_roots": {}, "param_bytes": 0.0, "buf_bytes": 0.0,
                "buf_labels": [], "has_heavy_non_triton": False,
            }

        while stack:
            u = stack.pop()
            if u in visited_ops:
                continue
            und = by_id.get(u)
            if und is None:
                return _fail_closure()
            if not _op_is_recomputable(und):
                if u == target_pid:
                    return _fail_closure()
                u_tid = f"t{u}"
                if u_tid not in anchors:
                    pk, pbk, _, _, _, _ = _producer_recompute_profile(u)
                    anchors[u_tid] = {
                        "tensor_id": u_tid,
                        "producer_kernel": pk,
                        "shape": list(und.attrs.get("out_shape", ())),
                        "bytes": int(round(max(0.0, _node_primary_out_bytes(und)))),
                        "is_mandatory": True,
                        "producer_backend": pbk,
                        "is_internal": (u not in externalized_pids),
                        "owner_fk_idx": node_to_out_kidx.get(u),
                        "dag_pid": u,
                    }
                continue

            if u != target_pid:
                if u in eval_inv_ids:
                    continue
                u_tid = f"t{u}"
                if u_tid in saved_tids:
                    if u_tid not in anchors:
                        pk, pbk, pmand, _, _, _ = _producer_recompute_profile(u)
                        anchors[u_tid] = {
                            "tensor_id": u_tid,
                            "producer_kernel": pk,
                            "shape": list(und.attrs.get("out_shape", ())),
                            "bytes": int(round(max(0.0, _node_primary_out_bytes(und)))),
                            "is_mandatory": pmand,
                            "producer_backend": pbk,
                            "is_internal": (u not in externalized_pids),
                            "owner_fk_idx": node_to_out_kidx.get(u),
                            "dag_pid": u,
                        }
                    continue
                u_kidx = node_to_out_kidx.get(u)
                # Stop at a cross-kernel boundary anchor unless that tensor itself is being recomputed!
                if u_kidx is not None and u_kidx != target_kidx and (u_tid not in recomputed_tids):
                    if u_tid not in anchors:
                        pk, pbk, pmand, _, _, _ = _producer_recompute_profile(u)
                        anchors[u_tid] = {
                            "tensor_id": u_tid,
                            "producer_kernel": pk,
                            "shape": list(und.attrs.get("out_shape", ())),
                            "bytes": int(round(max(0.0, _node_primary_out_bytes(und)))),
                            "is_mandatory": pmand,
                            "producer_backend": pbk,
                            "is_internal": False,
                            "owner_fk_idx": u_kidx,
                            "dag_pid": u,
                        }
                    continue

            # Recompute node u
            visited_ops.add(u)
            w_u = float(und.W_fwd)
            if w_u <= 0.0:
                w_u = max(1.0, _node_primary_out_bytes(und) / max(b_elem, 1.0))
            tot_w += w_u
            if und.kind in ("gemm", "sdpa", "fft") or _is_fft_op(und) or (und.kind == "conv" and not und.attrs.get("is_depthwise")):
                has_heavy = True
            if und.kind in ("gemm", "sdpa"):
                tot_w_tc += w_u
            else:
                tot_w_alu += w_u

            # Collect parameters read during replay of u!
            prm_u = und.attrs.get("param_root_bytes")
            if isinstance(prm_u, dict) and prm_u:
                for prid_u, pnb_u in prm_u.items():
                    param_roots[int(prid_u)] = max(param_roots.get(int(prid_u), 0.0), float(pnb_u))
            else:
                fallback_p += float(und.attrs.get("param_bytes", 0.0))

            for ext in und.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    bk_r = (ext.get("root_id"), tuple(int(s) for s in (ext.get("shape") or ())))
                    if bk_r not in buf_seen_rep:
                        buf_seen_rep.add(bk_r)
                        nb_rb = float(ext.get("bytes", 0.0))
                        buf_bytes_rep += nb_rb
                        buf_labels_rep.append(f"buf_replay {_fmt_shape(ext.get('shape'))} ({_fmt_mb(nb_rb)})".replace("  ", " "))
                    continue
                etid = _get_ext_tid(ext)
                if etid not in anchors:
                    anchors[etid] = {
                        "tensor_id": etid,
                        "producer_kernel": "INPUT",
                        "shape": list(ext.get("shape", ())),
                        "bytes": int(round(max(0.0, float(ext.get("bytes", 0.0))))),
                        "is_mandatory": True,
                        "producer_backend": "input",
                        "is_internal": False,
                        "owner_fk_idx": None,
                        "dag_pid": None,
                    }
            for p_nid in und.parents:
                if p_nid in eval_inv_ids or p_nid not in by_id:
                    continue
                stack.append(p_nid)

        eff_f = f_tc if (tot_w_tc > 0.0 and tot_w_tc >= tot_w_alu) else f_alu
        return {
            "ok": True,
            "anchors": list(anchors.values()),
            "ops": sorted(visited_ops),
            "w_tot": tot_w,
            "w_tc": tot_w_tc,
            "w_alu": tot_w_alu,
            "eff_f": eff_f,
            "param_roots": param_roots,
            "param_bytes": sum(param_roots.values()) + fallback_p,
            "buf_bytes": buf_bytes_rep,
            "buf_labels": buf_labels_rep,
            "has_heavy_non_triton": has_heavy,
        }

    # Step 3: Checkmate / Min-Cut decision policy + anchor-aware greedy memory_budget_mb demotion
    planned_entries: list[dict[str, Any]] = []
    entry_by_tid: dict[str, dict[str, Any]] = {}
    orig_direct_consumers: dict[str, set[str]] = {}

    for tid in cand_order:
        c = cand_map[tid]
        orig_direct_consumers[tid] = set(c["consumer_bwd_kernels"])
        nb = float(c["bytes"])
        n_cons = max(1, len(c["consumer_bwd_kernels"]))
        # Already-externalized tensors only pay backward reads when saved; internal intermediates pay fwd write + bwd reads
        save_hbm_passes = (1.0 if c["is_internal"] else 0.0) + float(n_cons)
        hbm_sr_us = (save_hbm_passes * nb / bw) * 1e6 if nb > 0.0 else 0.0
        remat_us = (float(n_cons) * c["recompute_w"] / c["recompute_f"]) * 1e6 if c["recompute_w"] > 0.0 else 0.0

        if c["decision_fixed"] == "lse_compact":
            decision = "lse_compact"
            hbm_saved = int(round(2.0 * max(0.0, c["score_matrix_bytes"] - nb))) if c["score_matrix_bytes"] > nb else 0
            extra_gf = 0.0
            reason = c.get("custom_reason") or (
                f"compact fp32 LSE ({_fmt_mb(nb)}) replaces O(N^2) attention matrix "
                f"({_fmt_mb(c['score_matrix_bytes'])}); S,P recomputed inside SRAM"
            )
        elif c["is_mandatory"]:
            decision = "save_to_hbm"
            hbm_saved = 0
            extra_gf = 0.0
            reason = c.get("custom_reason") or "mandatory save (model input or non-deterministic/impure producer)"
        elif recompute_policy == "store_all":
            decision = "save_to_hbm"
            hbm_saved = 0
            extra_gf = 0.0
            reason = "policy=store_all (retain all backward-needed activations in HBM)"
        elif recompute_policy == "recompute_cheap":
            if c["is_cheap"] and c.get("dag_pid") is not None:
                decision = "recompute_in_bwd"
                hbm_saved = int(round(save_hbm_passes * nb))
                extra_gf = round((float(n_cons) * c["recompute_w"]) / 1e9, 6)
                reason = f"policy=recompute_cheap (remat {remat_us:.2f} us vs HBM {_fmt_mb(nb)} {hbm_sr_us:.2f} us)"
            else:
                decision = "save_to_hbm"
                hbm_saved = 0
                extra_gf = 0.0
                reason = c.get("custom_reason") or f"heavy producer ({c['producer_backend']}): keep saved in HBM under recompute_cheap"
        else:  # "auto"
            if c["recompute_w"] > 0.0 and c.get("dag_pid") is not None and remat_us < hbm_sr_us:
                decision = "recompute_in_bwd"
                hbm_saved = int(round(save_hbm_passes * nb))
                extra_gf = round((float(n_cons) * c["recompute_w"]) / 1e9, 6)
                reason = f"auto remat ({remat_us:.2f} us < HBM {hbm_sr_us:.2f} us)"
            else:
                decision = "save_to_hbm"
                hbm_saved = 0
                extra_gf = 0.0
                reason = c.get("custom_reason") or f"auto save (HBM {hbm_sr_us:.2f} us <= remat {remat_us:.2f} us)"

        ent = {
            "tensor_id": c["tensor_id"],
            "producer_kernel": c["producer_kernel"],
            "consumer_bwd_kernels": list(c["consumer_bwd_kernels"]),
            "shape": list(c["shape"]),
            "bytes": int(c["bytes"]),
            "decision": decision,
            "hbm_saved_vs_store_all_bytes": int(hbm_saved),
            "extra_recompute_gflop": float(extra_gf),
            "reason": reason,
            "_is_mandatory": c["is_mandatory"],
            "_is_internal": c["is_internal"],
            "_recompute_w": float(c["recompute_w"]),
            "_recompute_f": float(c["recompute_f"]),
            "_remat_us": remat_us,
            "_owner_fk_idx": c["owner_fk_idx"],
            "_dag_pid": c.get("dag_pid"),
        }
        planned_entries.append(ent)
        entry_by_tid[ent["tensor_id"]] = ent

    def _materialize_replay_anchors() -> None:
        """Ensure EVERY `recompute_in_bwd` entry has all upstream replay anchors saved & wired."""
        changed = True
        while changed:
            changed = False
            saved_tids = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
            recomp_tids = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}
            for e in list(planned_entries):
                if e["decision"] != "recompute_in_bwd":
                    continue
                dpid = e.get("_dag_pid")
                if dpid is None:
                    e["decision"] = "save_to_hbm"
                    e["hbm_saved_vs_store_all_bytes"] = 0
                    e["extra_recompute_gflop"] = 0.0
                    e["reason"] = "fallback save (no replayable DAG producer)"
                    changed = True
                    continue
                cl = _collect_replay_closure(dpid, saved_tids, recomp_tids)
                if not cl["ok"]:
                    e["decision"] = "save_to_hbm"
                    e["hbm_saved_vs_store_all_bytes"] = 0
                    e["extra_recompute_gflop"] = 0.0
                    e["reason"] = "fallback save (replay path contains non-recomputable op)"
                    changed = True
                    continue
                n_c = max(1, len(e["consumer_bwd_kernels"]))
                e["_recompute_w"] = float(cl["w_tot"])
                e["_recompute_f"] = float(cl["eff_f"])
                e["_remat_us"] = (float(n_c) * float(cl["w_tot"]) / max(cl["eff_f"], 1.0)) * 1e6
                e["extra_recompute_gflop"] = round((float(n_c) * float(cl["w_tot"])) / 1e9, 6)
                for anc in cl["anchors"]:
                    atid = anc["tensor_id"]
                    if atid in entry_by_tid:
                        ae = entry_by_tid[atid]
                        if ae["decision"] == "recompute_in_bwd":
                            ae["decision"] = "save_to_hbm"
                            ae["hbm_saved_vs_store_all_bytes"] = 0
                            ae["extra_recompute_gflop"] = 0.0
                            ae["reason"] = f"retained replay anchor for {e['tensor_id']}"
                            changed = True
                        for cid in e["consumer_bwd_kernels"]:
                            if cid not in ae["consumer_bwd_kernels"]:
                                ae["consumer_bwd_kernels"].append(cid)
                                changed = True
                    else:
                        new_ae = {
                            "tensor_id": atid,
                            "producer_kernel": anc["producer_kernel"],
                            "consumer_bwd_kernels": list(e["consumer_bwd_kernels"]),
                            "shape": list(anc["shape"]),
                            "bytes": int(anc["bytes"]),
                            "decision": "save_to_hbm",
                            "hbm_saved_vs_store_all_bytes": 0,
                            "extra_recompute_gflop": 0.0,
                            "reason": f"retained replay anchor required to recompute {e['tensor_id']}",
                            "_is_mandatory": bool(anc["is_mandatory"]),
                            "_is_internal": bool(anc["is_internal"]),
                            "_recompute_w": 0.0,
                            "_recompute_f": f_alu,
                            "_remat_us": 0.0,
                            "_owner_fk_idx": anc["owner_fk_idx"],
                            "_dag_pid": anc["dag_pid"],
                        }
                        planned_entries.append(new_ae)
                        entry_by_tid[atid] = new_ae
                        saved_tids.add(atid)
                        changed = True

    # Under `auto`, undo any initial remat that would add MORE anchor+param+remat time than saving directly
    if recompute_policy == "auto":
        saved_now = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
        recomp_now = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}
        for e in planned_entries:
            if e["decision"] != "recompute_in_bwd" or e.get("_dag_pid") is None:
                continue
            cl = _collect_replay_closure(e["_dag_pid"], saved_now, recomp_now)
            if not cl["ok"]:
                e["decision"] = "save_to_hbm"
                e["hbm_saved_vs_store_all_bytes"] = 0
                e["extra_recompute_gflop"] = 0.0
                e["reason"] = "auto save (replay path contains non-recomputable op)"
                saved_now.add(e["tensor_id"])
                recomp_now.discard(e["tensor_id"])
                continue
            n_c = max(1, len(e["consumer_bwd_kernels"]))
            anc_hbm_us = ((cl["param_bytes"] + cl["buf_bytes"]) / bw) * 1e6
            for anc in cl["anchors"]:
                if anc["tensor_id"] not in saved_now:
                    anc_passes = (1.0 if anc["is_internal"] else 0.0) + float(n_c)
                    anc_hbm_us += (anc_passes * float(anc["bytes"]) / bw) * 1e6
                else:
                    ae_ex = entry_by_tid.get(anc["tensor_id"])
                    new_readers = sum(1 for cid in e["consumer_bwd_kernels"] if ae_ex is None or cid not in ae_ex["consumer_bwd_kernels"])
                    anc_hbm_us += (float(new_readers) * float(anc["bytes"]) / bw) * 1e6
            rep_us = (float(n_c) * cl["w_tot"] / max(cl["eff_f"], 1.0)) * 1e6
            save_passes = (1.0 if e["_is_internal"] else 0.0) + float(n_c)
            direct_hbm_us = (save_passes * float(e["bytes"]) / bw) * 1e6
            if rep_us + anc_hbm_us >= direct_hbm_us:
                e["decision"] = "save_to_hbm"
                e["hbm_saved_vs_store_all_bytes"] = 0
                e["extra_recompute_gflop"] = 0.0
                e["reason"] = f"auto save (direct HBM {direct_hbm_us:.2f} us <= anchor+remat {rep_us + anc_hbm_us:.2f} us)"
                saved_now.add(e["tensor_id"])
                recomp_now.discard(e["tensor_id"])

    _materialize_replay_anchors()

    planned_bytes = sum(e["bytes"] for e in planned_entries if e["decision"] != "recompute_in_bwd")
    memory_budget_exceeded = False
    if memory_budget_mb is not None:
        budget_bytes = float(memory_budget_mb) * 1e6
        if recompute_policy == "auto" and planned_bytes > budget_bytes:
            # Greedy anchor-aware Checkmate demotion: demote lowest ((remat + param_read) / net_bytes_freed) first
            while planned_bytes > budget_bytes:
                saved_tids_cur = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
                recomp_tids_cur = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}
                best_cand: tuple[float, int, dict[str, Any], dict[str, Any]] | None = None
                for e in planned_entries:
                    if e["decision"] != "save_to_hbm" or e["_is_mandatory"] or e["bytes"] <= 0 or e.get("_dag_pid") is None:
                        continue
                    cl = _collect_replay_closure(
                        e["_dag_pid"], saved_tids_cur - {e["tensor_id"]}, recomp_tids_cur | {e["tensor_id"]}
                    )
                    if not cl["ok"]:
                        continue
                    new_anc_b = sum(anc["bytes"] for anc in cl["anchors"] if anc["tensor_id"] not in saved_tids_cur)
                    net_freed = int(e["bytes"]) - int(new_anc_b)
                    if net_freed <= 0:
                        continue
                    n_c = max(1, len(e["consumer_bwd_kernels"]))
                    rep_us = (float(n_c) * cl["w_tot"] / max(cl["eff_f"], 1.0)) * 1e6 + ((cl["param_bytes"] + cl["buf_bytes"]) / bw) * 1e6
                    score = rep_us / float(net_freed)
                    if best_cand is None or (score, -net_freed) < (best_cand[0], best_cand[1]):
                        best_cand = (score, -net_freed, e, cl)
                if best_cand is None:
                    break
                _, neg_nf, chosen, cl_c = best_cand
                n_c = max(1, len(chosen["consumer_bwd_kernels"]))
                rep_us_c = (float(n_c) * cl_c["w_tot"] / max(cl_c["eff_f"], 1.0)) * 1e6
                chosen["decision"] = "recompute_in_bwd"
                chosen["hbm_saved_vs_store_all_bytes"] = int(round(((1.0 if chosen["_is_internal"] else 0.0) + float(n_c)) * float(chosen["bytes"])))
                chosen["extra_recompute_gflop"] = round((float(n_c) * cl_c["w_tot"]) / 1e9, 6)
                chosen["_recompute_w"] = float(cl_c["w_tot"])
                chosen["_recompute_f"] = float(cl_c["eff_f"])
                chosen["_remat_us"] = rep_us_c
                chosen["reason"] = (
                    f"memory_budget_mb={float(memory_budget_mb):g} MB demotion "
                    f"(remat {rep_us_c:.2f} us to net-free {_fmt_mb(float(-neg_nf))})"
                )
                _materialize_replay_anchors()
                planned_bytes = sum(e["bytes"] for e in planned_entries if e["decision"] != "recompute_in_bwd")
        memory_budget_exceeded = bool(planned_bytes > budget_bytes)

    # Step 3b: Sound backend-aware replay planning!
    # - Triton consumers inline pure Triton replay ops (deduplicating shared ancestors per consumer!).
    # - cuBLAS consumers and heavy/GEMM replay ops emit explicit `B_replay_t{u}` kernels (`bwd_role="remat"`)
    #   binding exact parameter weights, buffers, intermediate HBM traffic, launch overhead, and `bwd_cut_edges`!
    bwd_cid_is_cublas: dict[str, bool] = {}
    bwd_cid_is_critical: dict[str, bool] = {}
    for fk_i_c in range(n_fwd):
        is_cb_k = str(fwd_meta_list[fk_i_c]["g_kind"]) == "cublas"
        if dx_kid_of[fk_i_c]:
            bwd_cid_is_cublas[str(dx_kid_of[fk_i_c])] = is_cb_k
            bwd_cid_is_critical[str(dx_kid_of[fk_i_c])] = True
        if prep_kid_of[fk_i_c]:
            bwd_cid_is_cublas[str(prep_kid_of[fk_i_c])] = False
            bwd_cid_is_critical[str(prep_kid_of[fk_i_c])] = True
        if dw_kid_of[fk_i_c]:
            bwd_cid_is_cublas[str(dw_kid_of[fk_i_c])] = is_cb_k
            bwd_cid_is_critical[str(dw_kid_of[fk_i_c])] = False

    final_saved_tids = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
    final_recomp_tids = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}

    # Reset ALL consumer lists to original direct consumers so transitive demotion anchors never stick to downstream dW!
    for e_rst in planned_entries:
        e_rst["consumer_bwd_kernels"] = sorted(orig_direct_consumers.get(e_rst["tensor_id"], set()))

    bwd_saved_read_bytes: dict[str, float] = {}
    bwd_saved_input_labels: dict[str, list[str]] = {}
    bwd_saved_seen: dict[str, set[str]] = {}
    bwd_recompute_flops: dict[str, float] = {}
    bwd_recompute_labels: dict[str, list[str]] = {}
    bwd_store_all_read_bytes: dict[str, float] = {}

    def _bind_bwd_read(cid: str, tid_r: str, nb_r: float) -> None:
        s_set = bwd_saved_seen.setdefault(cid, set())
        if tid_r in s_set:
            return
        s_set.add(tid_r)
        bwd_saved_read_bytes[cid] = bwd_saved_read_bytes.get(cid, 0.0) + float(nb_r)
        bwd_saved_input_labels.setdefault(cid, []).append(f"{tid_r} ({_fmt_mb(nb_r)})")

    for e in planned_entries:
        for cid in e["consumer_bwd_kernels"]:
            bwd_store_all_read_bytes[cid] = bwd_store_all_read_bytes.get(cid, 0.0) + float(e["bytes"])
            if e["decision"] != "recompute_in_bwd":
                _bind_bwd_read(cid, e["tensor_id"], float(e["bytes"]))

    replay_kernels_map: dict[str, dict[str, Any]] = {}
    replay_raw_work: dict[str, dict[str, float]] = {}
    replay_edges: list[dict[str, Any]] = []
    seen_replay_edges: set[tuple[str, str, str]] = set()
    inline_ops_by_cid: dict[str, set[int]] = {}
    inline_param_roots_by_cid: dict[str, dict[int, float]] = {}

    def _is_heavy_replay_op(und: OpNode) -> bool:
        return bool(
            und.kind in ("gemm", "sdpa", "fft")
            or _is_fft_op(und)
            or (und.kind == "conv" and not und.attrs.get("is_depthwise"))
        )

    def _ensure_replay_kernel(
        out_pid: int,
        stage_ops: list[int],
        *,
        pre_replay_tids: dict[int, str],
        is_crit_consumer: bool,
    ) -> str:
        rkid = f"B_replay_t{out_pid}"
        if rkid in replay_kernels_map:
            if is_crit_consumer:
                replay_kernels_map[rkid]["critical_path"] = True
            return rkid

        out_nd = by_id[out_pid]
        out_nb = max(0.0, _node_primary_out_bytes(out_nd))
        out_sh = list(out_nd.attrs.get("out_shape", ()))
        stage_set = set(stage_ops)
        src_kidx = node_to_out_kidx.get(out_pid)
        src_fkid = contracts[src_kidx].kernel_id if (src_kidx is not None and 0 <= src_kidx < n_fwd) else "K1"
        has_gemm_s = any(by_id[u].kind == "gemm" for u in stage_ops if u in by_id)
        rk_backend = "cublas" if (has_gemm_s and len(stage_ops) == 1) else "triton_remat"

        w_tc_r = 0.0
        w_alu_r = 0.0
        p_roots_r: dict[int, float] = {}
        p_fb_r = 0.0
        in_read_b = 0.0
        in_lbls_r: list[str] = []
        seen_in_r: set[str] = set()
        recomp_tags_r: list[str] = []

        for u in stage_ops:
            und = by_id[u]
            w_u = float(und.W_fwd)
            if w_u <= 0.0:
                w_u = max(1.0, _node_primary_out_bytes(und) / max(b_elem, 1.0))
            if und.kind in ("gemm", "sdpa"):
                w_tc_r += w_u
            else:
                w_alu_r += w_u
            if f"t{u}" in final_recomp_tids:
                recomp_tags_r.append(f"t{u}(recompute)")
            prm_u = und.attrs.get("param_root_bytes")
            if isinstance(prm_u, dict) and prm_u:
                for prid_u, pnb_u in prm_u.items():
                    p_roots_r[int(prid_u)] = max(p_roots_r.get(int(prid_u), 0.0), float(pnb_u))
            else:
                p_fb_r += float(und.attrs.get("param_bytes", 0.0))

            for ext in und.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    nb_b = float(ext.get("bytes", 0.0))
                    b_lbl = f"buf_replay {_fmt_shape(ext.get('shape'))} ({_fmt_mb(nb_b)})".replace("  ", " ")
                    if b_lbl not in seen_in_r:
                        seen_in_r.add(b_lbl)
                        in_read_b += nb_b
                        in_lbls_r.append(b_lbl)
                    continue
                etid = _get_ext_tid(ext)
                if etid not in seen_in_r:
                    seen_in_r.add(etid)
                    nb_e = float(ext.get("bytes", 0.0))
                    in_read_b += nb_e
                    in_lbls_r.append(f"{etid} ({_fmt_mb(nb_e)})")
                    if etid in entry_by_tid and rkid not in entry_by_tid[etid]["consumer_bwd_kernels"]:
                        entry_by_tid[etid]["consumer_bwd_kernels"].append(rkid)

            for p_nid in und.parents:
                if p_nid in stage_set or p_nid in eval_inv_ids or p_nid not in by_id:
                    continue
                ptid = f"t{p_nid}"
                p_nb = max(0.0, _node_primary_out_bytes(by_id[p_nid]))
                if ptid not in seen_in_r:
                    seen_in_r.add(ptid)
                    in_read_b += p_nb
                    in_lbls_r.append(f"{ptid} ({_fmt_mb(p_nb)})")
                if p_nid in pre_replay_tids:
                    src_rk = pre_replay_tids[p_nid]
                    ek_r = (src_rk, rkid, ptid)
                    if ek_r not in seen_replay_edges:
                        seen_replay_edges.add(ek_r)
                        replay_edges.append(
                            {
                                "src_kernel": src_rk,
                                "dst_kernel": rkid,
                                "tensor_id": ptid,
                                "fwd_tensor_id": ptid,
                                "shape": list(by_id[p_nid].attrs.get("out_shape", ())),
                                "bytes": int(round(p_nb)),
                                "bytes_MB": round(p_nb / 1e6, 4),
                                "l2_resident": bool(l2_b > 0.0 and p_nb <= l2_b * 0.5),
                                "is_skip_bypass": False,
                                "fan_in_count": 1,
                                "grad_accum_fused": False,
                                "saved_hbm_passes": 0,
                                "saved_hbm_MB": 0.0,
                            }
                        )
                elif ptid in entry_by_tid and entry_by_tid[ptid]["decision"] != "recompute_in_bwd":
                    if rkid not in entry_by_tid[ptid]["consumer_bwd_kernels"]:
                        entry_by_tid[ptid]["consumer_bwd_kernels"].append(rkid)

        p_read_r = sum(p_roots_r.values()) + p_fb_r
        if p_read_r > 0.0:
            in_read_b += p_read_r
            in_lbls_r.append(f"W_{src_fkid} ({_fmt_mb(p_read_r)})")

        hbm_r = in_read_b + out_nb
        t_r_us = max(w_tc_r / f_tc if w_tc_r > 0.0 else 0.0, w_alu_r / f_alu if w_alu_r > 0.0 else 0.0, hbm_r / bw, tau_g) * 1e6
        rk_regs = 64 if rk_backend == "cublas" else 48
        rk_kc = KernelContract(
            kernel_id=rkid,
            title=f"Remat Replay t{out_pid} ({' + '.join(dict.fromkeys(by_id[u].name for u in stage_ops))})",
            backend=rk_backend,
            op_ids=list(stage_ops),
            op_names=[by_id[u].name for u in stage_ops],
            inputs=in_lbls_r,
            outputs=[f"t{out_pid} {_fmt_shape(out_sh)} ({_fmt_mb(out_nb)})"],
            on_the_fly_recompute=recomp_tags_r,
            tile_config={
                "remat_replay": True,
                "replay_target": f"t{out_pid}",
                "param_read_bytes": int(round(p_read_r)),
                "uses_global_atomic_add": False,
            },
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=rk_regs,
            est_occupancy_pct=50.0 if rk_backend == "cublas" else 75.0,
            register_spill_risk="high" if rk_regs > int(max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=0.0,
            hbm_bytes_fused=hbm_r,
            W_GFLOP=round((w_tc_r + w_alu_r) / 1e9, 4),
            T_unfused_us=0.0,
            T_fused_us=round(t_r_us, 3),
            notes=[
                f"Explicit backward rematerialization replay of t{out_pid} ({_fmt_mb(out_nb)}) "
                f"reading anchors + weights ({_fmt_mb(p_read_r)}) before downstream consumer(s)."
            ],
            fp_error_bound={"status": "unavailable", "kind": "remat_replay", "dtype": str(dtype), "reason": "rematerialization replay step"},
        )
        replay_kernels_map[rkid] = {
            **asdict(rk_kc),
            "pass_type": "backward",
            "bwd_role": "remat",
            "critical_path": bool(is_crit_consumer),
            "overlappable_with": None,
            "fwd_kernel_id": src_fkid,
        }
        replay_raw_work[rkid] = {
            "w_tc": w_tc_r, "w_alu": w_alu_r, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": 0.0, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_r, "hbm_unfused": 0.0,
            "t_fused_us": t_r_us, "t_unfused_us": 0.0,
        }
        return rkid

    # Wire every `recompute_in_bwd` entry to its consumers using inline Triton replay OR explicit `B_replay_*` kernels
    for e in planned_entries:
        if e["decision"] != "recompute_in_bwd":
            continue
        dpid = e.get("_dag_pid")
        if dpid is None:
            continue
        cl = _collect_replay_closure(dpid, final_saved_tids, final_recomp_tids)
        if not cl["ok"]:
            continue
        ops_sorted = list(cl["ops"])
        heavy_ops = [u for u in ops_sorted if u in by_id and _is_heavy_replay_op(by_id[u])]
        triton_ops = [u for u in ops_sorted if u not in heavy_ops]

        for cid in list(e["consumer_bwd_kernels"]):
            cid_cb = bwd_cid_is_cublas.get(cid, False)
            cid_crit = bwd_cid_is_critical.get(cid, True)
            if (not cid_cb) and (not heavy_ops):
                # Pure Triton inlineable replay: deduplicate ops per consumer & wire saved anchors directly to `cid`!
                inline_ops_by_cid.setdefault(cid, set()).update(ops_sorted)
                for prid_i, pnb_i in cl["param_roots"].items():
                    pr_m = inline_param_roots_by_cid.setdefault(cid, {})
                    pr_m[prid_i] = max(pr_m.get(prid_i, 0.0), pnb_i)
                for b_lbl_i in cl["buf_labels"]:
                    _add_bwd_buffer_primal(cid, ("rep_buf", b_lbl_i), b_lbl_i, 0.0)
                if cl["buf_bytes"] > 0.0:
                    bwd_buf_read_bytes[cid] = bwd_buf_read_bytes.get(cid, 0.0) + float(cl["buf_bytes"])
                lbl_rec = f"{e['tensor_id']}(recompute)"
                if lbl_rec not in bwd_recompute_labels.setdefault(cid, []):
                    bwd_recompute_labels[cid].append(lbl_rec)
                for anc in cl["anchors"]:
                    atid = anc["tensor_id"]
                    if atid in entry_by_tid and entry_by_tid[atid]["decision"] != "recompute_in_bwd":
                        if cid not in entry_by_tid[atid]["consumer_bwd_kernels"]:
                            entry_by_tid[atid]["consumer_bwd_kernels"].append(cid)
                        _bind_bwd_read(cid, atid, float(entry_by_tid[atid]["bytes"]))
                continue

            # Explicit replay kernel path (cuBLAS consumer OR heavy GEMM/Conv/FFT op in replay chain)
            pre_rep_map: dict[int, str] = {}
            for hu in heavy_ops:
                rk_h = _ensure_replay_kernel(hu, [hu], pre_replay_tids=pre_rep_map, is_crit_consumer=cid_crit)
                pre_rep_map[hu] = rk_h

            if dpid in pre_rep_map:
                # Target tensor itself was materialized by a heavy replay kernel (e.g. B_replay_t0)
                src_rk = pre_rep_map[dpid]
                ek_c = (src_rk, cid, e["tensor_id"])
                if ek_c not in seen_replay_edges:
                    seen_replay_edges.add(ek_c)
                    replay_edges.append(
                        {
                            "src_kernel": src_rk,
                            "dst_kernel": cid,
                            "tensor_id": e["tensor_id"],
                            "fwd_tensor_id": e["tensor_id"],
                            "shape": list(e["shape"]),
                            "bytes": int(e["bytes"]),
                            "bytes_MB": round(float(e["bytes"]) / 1e6, 4),
                            "l2_resident": bool(l2_b > 0.0 and float(e["bytes"]) <= l2_b * 0.5),
                            "is_skip_bypass": False,
                            "fan_in_count": 1,
                            "grad_accum_fused": False,
                            "saved_hbm_passes": 0,
                            "saved_hbm_MB": 0.0,
                        }
                    )
                _bind_bwd_read(cid, e["tensor_id"], float(e["bytes"]))
            elif cid_cb:
                # cuBLAS consumer needs materialized Triton output `t{dpid}` -> emit `B_replay_t{dpid}`!
                rk_t = _ensure_replay_kernel(dpid, triton_ops or [dpid], pre_replay_tids=pre_rep_map, is_crit_consumer=cid_crit)
                ek_c = (rk_t, cid, e["tensor_id"])
                if ek_c not in seen_replay_edges:
                    seen_replay_edges.add(ek_c)
                    replay_edges.append(
                        {
                            "src_kernel": rk_t,
                            "dst_kernel": cid,
                            "tensor_id": e["tensor_id"],
                            "fwd_tensor_id": e["tensor_id"],
                            "shape": list(e["shape"]),
                            "bytes": int(e["bytes"]),
                            "bytes_MB": round(float(e["bytes"]) / 1e6, 4),
                            "l2_resident": bool(l2_b > 0.0 and float(e["bytes"]) <= l2_b * 0.5),
                            "is_skip_bypass": False,
                            "fan_in_count": 1,
                            "grad_accum_fused": False,
                            "saved_hbm_passes": 0,
                            "saved_hbm_MB": 0.0,
                        }
                    )
                _bind_bwd_read(cid, e["tensor_id"], float(e["bytes"]))
            else:
                # Triton consumer after a heavy replay kernel: read heavy output via `bwd_cut_edges`, inline Triton ops!
                inline_ops_by_cid.setdefault(cid, set()).update(triton_ops)
                lbl_rec = f"{e['tensor_id']}(recompute)"
                if lbl_rec not in bwd_recompute_labels.setdefault(cid, []):
                    bwd_recompute_labels[cid].append(lbl_rec)
                for hu, rk_h in pre_rep_map.items():
                    htid = f"t{hu}"
                    h_nb = max(0.0, _node_primary_out_bytes(by_id[hu]))
                    ek_h = (rk_h, cid, htid)
                    if ek_h not in seen_replay_edges:
                        seen_replay_edges.add(ek_h)
                        replay_edges.append(
                            {
                                "src_kernel": rk_h,
                                "dst_kernel": cid,
                                "tensor_id": htid,
                                "fwd_tensor_id": htid,
                                "shape": list(by_id[hu].attrs.get("out_shape", ())),
                                "bytes": int(round(h_nb)),
                                "bytes_MB": round(h_nb / 1e6, 4),
                                "l2_resident": bool(l2_b > 0.0 and h_nb <= l2_b * 0.5),
                                "is_skip_bypass": False,
                                "fan_in_count": 1,
                                "grad_accum_fused": False,
                                "saved_hbm_passes": 0,
                                "saved_hbm_MB": 0.0,
                            }
                        )
                    _bind_bwd_read(cid, htid, h_nb)
                for anc in cl["anchors"]:
                    atid = anc["tensor_id"]
                    # Only attach anchors directly consumed by the Triton ops (not already consumed by heavy replay!)
                    anc_needed_by_triton = False
                    for tu in triton_ops:
                        tnd = by_id[tu]
                        if atid.startswith("t") and atid[1:].isdigit() and int(atid[1:]) in tnd.parents:
                            anc_needed_by_triton = True
                        elif any(_get_ext_tid(ext) == atid for ext in (tnd.attrs.get("external_inputs") or ()) if not ext.get("is_buffer")):
                            anc_needed_by_triton = True
                    if anc_needed_by_triton and atid in entry_by_tid and entry_by_tid[atid]["decision"] != "recompute_in_bwd":
                        if cid not in entry_by_tid[atid]["consumer_bwd_kernels"]:
                            entry_by_tid[atid]["consumer_bwd_kernels"].append(cid)
                        _bind_bwd_read(cid, atid, float(entry_by_tid[atid]["bytes"]))

    # Compute deduplicated inline replay FLOPs per consumer (counting shared replay ancestors ONCE per consumer!)
    for cid, op_set_i in inline_ops_by_cid.items():
        w_dedup = 0.0
        for u in op_set_i:
            und = by_id.get(u)
            if und is None:
                continue
            w_u = float(und.W_fwd)
            if w_u <= 0.0:
                w_u = max(1.0, _node_primary_out_bytes(und) / max(b_elem, 1.0))
            w_dedup += w_u
        bwd_recompute_flops[cid] = w_dedup
        p_in_m = inline_param_roots_by_cid.get(cid, {})
        if p_in_m:
            p_in_b = sum(p_in_m.values())
            _add_bwd_buffer_primal(cid, ("inline_replay_params", cid), f"W_replay ({_fmt_mb(p_in_b)})", p_in_b)

    # Recompute exact `extra_recompute_gflop` across inline + explicit replay kernels without double-counting shared ancestors
    tot_actual_remat_w = sum(bwd_recompute_flops.values()) + sum(
        float(rw["w_tc"] + rw["w_alu"]) for rw in replay_raw_work.values()
    )
    recomp_entries_list = [e for e in planned_entries if e["decision"] == "recompute_in_bwd"]
    if recomp_entries_list:
        raw_sum_e = sum(max(0.0, float(e["_recompute_w"]) * max(1, len(e["consumer_bwd_kernels"]))) for e in recomp_entries_list)
        if raw_sum_e > 0.0 and tot_actual_remat_w > 0.0:
            for e in recomp_entries_list:
                share_e = (max(0.0, float(e["_recompute_w"]) * max(1, len(e["consumer_bwd_kernels"]))) / raw_sum_e)
                e["extra_recompute_gflop"] = round((share_e * tot_actual_remat_w) / 1e9, 6)

    # Charge internal saved intermediate forward writes ONCE to the producing forward kernel!
    for e in planned_entries:
        if e["decision"] != "recompute_in_bwd" and e["_is_internal"] and e["_owner_fk_idx"] is not None:
            o_idx = int(e["_owner_fk_idx"])
            if 0 <= o_idx < n_fwd:
                fwd_extra_writes.setdefault(o_idx, []).append(
                    (f"{e['tensor_id']} {_fmt_shape(e['shape'])} ({_fmt_mb(e['bytes'])}) [saved]", float(e["bytes"]))
                )

    # Apply incremental forward save writes (LSE, PhiloxRNG, internal saved intermediates) to forward contracts
    for f_i, ex_list in fwd_extra_writes.items():
        fkc_u = contracts[f_i]
        extra_b = 0.0
        for lbl_ex, nb_ex in ex_list:
            if lbl_ex not in fkc_u.outputs:
                fkc_u.outputs.append(lbl_ex)
            extra_b += nb_ex
        if extra_b > 0.0:
            fkc_u.hbm_bytes_fused = float(fkc_u.hbm_bytes_fused) + extra_b
            fmeta_u = fwd_meta_list[f_i]
            if fmeta_u.get("g_kind") == "flash_attention" and str((fmeta_u.get("meta") or {}).get("source", "")) == "native_sdpa":
                fkc_u.hbm_bytes_unfused = float(fkc_u.hbm_bytes_unfused) + extra_b
                new_u_bw_us = (fkc_u.hbm_bytes_unfused / bw) * 1e6
                if new_u_bw_us > fkc_u.T_unfused_us:
                    fkc_u.T_unfused_us = round(new_u_bw_us, 3)
            new_bw_us = (fkc_u.hbm_bytes_fused / bw) * 1e6
            if new_bw_us > fkc_u.T_fused_us:
                fkc_u.T_fused_us = round(new_bw_us, 3)

    # Recompute forward totals (both fused AND unfused!) after adding forward save writes
    tot_hbm_after = float(sum(c.hbm_bytes_fused for c in contracts))
    tot_t_after = float(sum(c.T_fused_us for c in contracts))
    tot_t_before = float(sum(c.T_unfused_us for c in contracts))
    tot_hbm_before = float(sum(c.hbm_bytes_unfused for c in contracts)) + float(
        sum(float(by_id[i].Q_fwd) for i in eval_inv_ids)
    )

    # Step 4: Analyze grad-carrying forward cut edges ONLY to compute multi-branch residual fan-in counts!
    fwd_tensor_consumers: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ce in cut_edges:
        sf = str(ce["src_kernel"])
        df = str(ce["dst_kernel"])
        tf = str(ce["tensor_id"])
        if sf.startswith("K") and df.startswith("K") and tf.startswith("t") and tf[1:].isdigit():
            try:
                sk_i = int(sf[1:]) - 1
                dk_i = int(df[1:]) - 1
                p_i = int(tf[1:])
            except ValueError:
                continue
            if (sk_i, dk_i, p_i) in grad_cut_edge_keys:
                fwd_tensor_consumers.setdefault((sf, tf), []).append(ce)

    fwd_k_fanin_info: dict[int, list[tuple[str, int, float]]] = {}
    for (src_kid_str, tid_str), edges_for_t in fwd_tensor_consumers.items():
        if len(edges_for_t) >= 2 and src_kid_str.startswith("K"):
            try:
                src_idx = int(src_kid_str[1:]) - 1
            except ValueError:
                continue
            if 0 <= src_idx < n_fwd:
                ob_t = float(edges_for_t[0].get("bytes", float(edges_for_t[0]["bytes_MB"]) * 1e6))
                fwd_k_fanin_info.setdefault(src_idx, []).append((tid_str, len(edges_for_t), ob_t))

    # Helper to compute exact differentiable gradient output labels for a backward dX kernel
    def _dx_output_labels_for_knodes(k_nodes: list[OpNode], fkc_obj: KernelContract) -> tuple[list[str], float]:
        in_set_l = {nd.id for nd in k_nodes}
        out_lbls: list[str] = []
        seen_lbls: set[str] = set()
        grad_out_b = 0.0
        seen_pids_g: set[int] = set()
        seen_exts_g: set[tuple[Any, ...]] = set()
        for nd in k_nodes:
            in_ps = nd.attrs.get("input_parents") or ()
            op_cg = nd.attrs.get("operand_carries_grad") or ()
            op_ip = nd.attrs.get("operand_is_param") or ()
            op_ib = nd.attrs.get("operand_is_buffer") or ()
            op_id = nd.attrs.get("operand_is_diff_dtype") or ()
            op_rids = nd.attrs.get("operand_root_ids") or ()
            op_bs = nd.attrs.get("operand_bytes") or ()
            if in_ps and len(op_cg) == len(in_ps):
                for i_o, p_nid in enumerate(in_ps):
                    is_p = bool(op_ip[i_o]) if i_o < len(op_ip) else False
                    is_b = bool(op_ib[i_o]) if i_o < len(op_ib) else False
                    is_d = bool(op_id[i_o]) if i_o < len(op_id) else True
                    if is_p or is_b or (not is_d) or (not op_cg[i_o]):
                        continue
                    if p_nid is not None:
                        if p_nid in in_set_l or p_nid in eval_inv_ids or p_nid not in by_id:
                            continue
                        if p_nid not in seen_pids_g:
                            seen_pids_g.add(p_nid)
                            lbl = f"d_t{p_nid}"
                            if lbl not in seen_lbls:
                                seen_lbls.add(lbl)
                                out_lbls.append(lbl)
                            grad_out_b += _node_primary_out_bytes(by_id[p_nid])
                    else:
                        trid = op_rids[i_o] if i_o < len(op_rids) else None
                        m_ext = None
                        for ext in nd.attrs.get("external_inputs") or ():
                            if ext.get("is_buffer") or not ext.get("is_diff_dtype", True):
                                continue
                            if trid is not None and ext.get("root_id") == trid:
                                m_ext = ext
                                break
                        if m_ext is not None:
                            ek = (m_ext.get("root_id"), m_ext.get("byte_range"), m_ext.get("view_sig"))
                            if ek not in seen_exts_g:
                                seen_exts_g.add(ek)
                                etid = _get_ext_tid(m_ext)
                                lbl = f"d_{etid}"
                                if lbl not in seen_lbls:
                                    seen_lbls.add(lbl)
                                    out_lbls.append(lbl)
                                grad_out_b += float(m_ext.get("bytes", 0.0))
                        else:
                            nb_o = float(op_bs[i_o]) if i_o < len(op_bs) else 0.0
                            lbl = f"d_x{i_o}" if i_o > 0 else "d_x"
                            if lbl not in seen_lbls:
                                seen_lbls.add(lbl)
                                out_lbls.append(lbl)
                            grad_out_b += nb_o
        has_ext_grad_out = bool(out_lbls)
        if not out_lbls:
            out_lbls = [f"d_{i.split()[0]}" for i in fkc_obj.inputs]
        return out_lbls, grad_out_b, has_ext_grad_out

    # Step 5: Synthesize backward kernels in strict reverse topological order of forward contracts
    bwd_kernels: list[dict[str, Any]] = []
    bwd_cut_edges: list[dict[str, Any]] = []
    bwd_raw_work: dict[str, dict[str, float]] = {}
    dw_param_producers: dict[int, list[tuple[dict[str, Any], float]]] = {}
    dw_train_params_by_kid: dict[str, dict[int, float]] = {}
    dw_rolled_gated_only_fk: set[int] = set()

    # Include any explicit rematerialization replay kernels (`bwd_role="remat"`) and their edges
    if replay_kernels_map:
        bwd_kernels.extend(replay_kernels_map.values())
        bwd_cut_edges.extend(replay_edges)
        bwd_raw_work.update(replay_raw_work)

    for fk_idx in range(n_fwd - 1, -1, -1):
        fkc = contracts[fk_idx]
        fmeta = fwd_meta_list[fk_idx]
        g_kind = str(fmeta["g_kind"])
        knodes = live_knodes_of[fk_idx]
        dx_kid = dx_kid_of[fk_idx]
        dw_kid = dw_kid_of[fk_idx]
        if (dx_kid is None and dw_kid is None) or not knodes:
            continue

        if g_kind == "flash_attention":
            fa_bwd_list, fa_edges, fa_raw_w, fa_prods = _solve_flash_attention_backward_contracts(
                fkc,
                fmeta.get("meta") or {},
                device,
                b_elem,
                dtype,
                knodes,
                max_regs_per_thread=max_regs_per_thread,
            )
            bwd_kernels.extend(fa_bwd_list)
            bwd_cut_edges.extend(fa_edges)
            bwd_raw_work.update(fa_raw_w)
            fa_operand_prods_of[fk_idx] = fa_prods
            dx_terminal_kid_of[fk_idx] = fa_prods.get("terminal") or dx_kid
            continue

        kid = fkc.kernel_id
        op_ids = [nd.id for nd in knodes]
        op_names = [nd.name for nd in knodes]
        w_dx_raw = float(sum(nd.W_bwd_dx for nd in knodes))
        w_dw_raw = float(sum(nd.W_bwd_dw for nd in knodes))
        # Ensure pointwise ops with trainable params (e.g. `x ** p`) get nonzero compute work
        if dw_kid is not None and w_dw_raw <= 0.0:
            for nd in knodes:
                if _node_live_dw(nd):
                    w_dw_raw += max(float(nd.W_fwd), _node_primary_out_bytes(nd) / max(b_elem, 1.0))

        # Exact live differentiable cotangents & bytes (NEVER pull dead siblings or `[saved]` checkpoints!)
        live_cots, out_b_tot = _live_cotangents_for_kernel(fk_idx)

        # Separate parameter read bytes (all weights read by dX) vs trainable parameter write bytes (dW ONLY!)
        seen_in_b = 0.0
        seen_pids_k: set[int] = set()
        seen_exts_k: set[tuple[Any, ...]] = set()
        seen_all_params_k: dict[int, float] = {}
        seen_train_params_k: dict[int, float] = {}
        fallback_p_k = 0.0
        in_set_k = set(op_ids)
        for nd in knodes:
            for ext in nd.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    continue
                ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
                if ek not in seen_exts_k:
                    seen_exts_k.add(ek)
                    seen_in_b += float(ext.get("bytes", 0.0))
            for pid in nd.parents:
                if pid in in_set_k or pid in seen_pids_k or pid in eval_inv_ids or pid not in by_id:
                    continue
                seen_pids_k.add(pid)
                seen_in_b += _node_primary_out_bytes(by_id[pid])
            prm = nd.attrs.get("param_root_bytes")
            if isinstance(prm, dict) and prm:
                for prid, pnb in prm.items():
                    seen_all_params_k[int(prid)] = max(seen_all_params_k.get(int(prid), 0.0), float(pnb))
            else:
                fallback_p_k += float(nd.attrs.get("param_bytes", 0.0))
            tprm = nd.attrs.get("trainable_param_root_bytes")
            if isinstance(tprm, dict) and tprm:
                for prid, pnb in tprm.items():
                    seen_train_params_k[int(prid)] = max(seen_train_params_k.get(int(prid), 0.0), float(pnb))
        param_read_b = sum(seen_all_params_k.values()) + fallback_p_k
        grad_param_b = sum(seen_train_params_k.values()) if seen_train_params_k else (param_read_b if dw_kid is not None else 0.0)
        if seen_in_b <= 0.0 and knodes:
            seen_in_b = float(knodes[0].attrs.get("act_in_bytes", 0.0))

        # Exact differentiable dX output labels and bytes
        dx_out_labels, dx_grad_out_b, dx_has_ext_grad_out = _dx_output_labels_for_knodes(knodes, fkc)
        if dx_grad_out_b <= 0.0 and dx_has_ext_grad_out:
            dx_grad_out_b = seen_in_b

        # Fan-in residual gradient accumulation: fused consumer reads all k branches + performs (k-1)*N adds!
        fanin_items = fwd_k_fanin_info.get(fk_idx, [])
        fanin_fused_extra_hbm = sum(float(cnt - 1) * ob_t for _tid, cnt, ob_t in fanin_items)
        fanin_add_flops = sum(float(cnt - 1) * (ob_t / max(b_elem, 1.0)) for _tid, cnt, ob_t in fanin_items)
        fanin_unfused_extra_hbm = sum(3.0 * float(cnt - 1) * ob_t for _tid, cnt, ob_t in fanin_items)
        fanin_extra_launches = sum(cnt - 1 for _tid, cnt, _ob in fanin_items)

        # ---- Branch 1: cuBLAS / Linear / 1x1 Conv / Dense Conv / ActxAct GEMM Backward ----
        if g_kind == "cublas":
            is_horiz = len(knodes) >= 2
            is_act_act = all(
                (not nd.attrs.get("is_linear", False))
                and (
                    (isinstance(nd.attrs.get("act_gemm_operands"), (tuple, list)) and all(nd.attrs["act_gemm_operands"]))
                    or (not nd.attrs.get("param_root_ids"))
                )
                for nd in knodes
            )
            any_w_grad = any(bool(nd.attrs.get("weight_requires_grad", False)) for nd in knodes)
            any_b_grad = any(bool(nd.attrs.get("bias_requires_grad", False)) for nd in knodes)
            if not any_w_grad and not any_b_grad and dw_kid is not None:
                any_w_grad = any(_op_needs_input_for_dw(nd) for nd in knodes)
            is_bias_only_dw = bool(dw_kid is not None and (not any_w_grad) and any_b_grad)
            has_nonunit_alpha = any(abs(float(nd.attrs.get("kw_alpha", 1.0)) - 1.0) > 1e-12 for nd in knodes)
            has_nonunit_beta = any(abs(float(nd.attrs.get("kw_beta", 1.0)) - 1.0) > 1e-12 for nd in knodes)
            alpha_vals = sorted({float(nd.attrs.get("kw_alpha", 1.0)) for nd in knodes})
            beta_vals = sorted({float(nd.attrs.get("kw_beta", 1.0)) for nd in knodes})

            # Exact reduction length K for dX: dense Conv2d/Conv3d uses (c_out // groups) * prod(kernel_size)!
            def _cublas_dx_k(nd_c: OpNode) -> int:
                if nd_c.kind == "conv" and not nd_c.attrs.get("is_pointwise_1x1", False):
                    co = int(nd_c.attrs.get("c_out", 0) or 0)
                    gr = max(1, int(nd_c.attrs.get("groups", 1) or 1))
                    ks = nd_c.attrs.get("kernel_size") or ()
                    kp = int(math.prod(int(d) for d in ks)) if ks else (int(nd_c.attrs.get("kh", 1) or 1) * int(nd_c.attrs.get("kw", 1) or 1))
                    return (co // gr) * kp
                return int(nd_c.attrs.get("n", nd_c.attrs.get("c_out", 0)) or 0)

            n_sum = sum(_cublas_dx_k(nd) for nd in knodes)
            # Exact reduction length M for dW: Conv3d multiplies ALL spatial output dimensions (B * D_out * H_out * W_out)!
            m_red = 0
            if knodes:
                nd0 = knodes[0]
                if nd0.attrs.get("is_pointwise_1x1") or nd0.kind == "conv":
                    osh0 = nd0.attrs.get("out_shape") or ()
                    if len(osh0) >= 3:
                        m_red = int(osh0[0]) * int(math.prod(int(d) for d in osh0[2:]))
                    else:
                        m_red = (
                            int(nd0.attrs.get("batch", 1) or 1)
                            * int(nd0.attrs.get("d_out", 1) or 1)
                            * int(nd0.attrs.get("h_out", 1) or 1)
                            * int(nd0.attrs.get("w_out", 1) or 1)
                        )
                else:
                    m_red = int(nd0.attrs.get("batch", 1) or 1) * int(nd0.attrs.get("m", 1) or 1)

            # Hong-Kung fast-memory I/O lower bound per GEMM contraction
            def _gemm_hk_for_node(nd_g: OpNode, n_contractions: int) -> float:
                if n_contractions <= 0 or nd_g.kind != "gemm":
                    return 0.0
                b_g = int(nd_g.attrs.get("batch", 1) or 1)
                m_g = int(nd_g.attrs.get("m", 0) or 0)
                n_g = int(nd_g.attrs.get("n", 0) or 0)
                k_g = int(nd_g.attrs.get("k", 0) or 0)
                if m_g <= 0 or n_g <= 0 or k_g <= 0:
                    return 0.0
                return float(n_contractions) * _hong_kung_gemm_io(
                    m_g, n_g, k_g, b_g, int(max(1, round(b_elem))), 0.0, hbm_fast_bytes
                )

            if dx_kid is not None:
                remat_w_dx = bwd_recompute_flops.get(dx_kid, 0.0)
                w_dx_tot = w_dx_raw + remat_w_dx
                saved_read_dx = bwd_saved_read_bytes.get(dx_kid, 0.0)
                saved_lbls_dx = bwd_saved_input_labels.get(dx_kid, [])
                buf_read_dx = bwd_buf_read_bytes.get(dx_kid, 0.0)
                buf_lbls_dx = bwd_buf_input_labels.get(dx_kid, [])
                if is_act_act:
                    n_act_contractions = 0
                    for nd_a in knodes:
                        acg = nd_a.attrs.get("act_gemm_carries_grad")
                        if isinstance(acg, (tuple, list)):
                            n_act_contractions += sum(1 for v in acg if v)
                        else:
                            n_act_contractions += 2
                    q_hk_dx = sum(_gemm_hk_for_node(nd_a, 2 if not isinstance(nd_a.attrs.get("act_gemm_carries_grad"), (tuple, list)) else sum(1 for v in nd_a.attrs["act_gemm_carries_grad"] if v)) for nd_a in knodes)
                    comp_dx_hbm = out_b_tot + saved_read_dx + buf_read_dx + dx_grad_out_b + fanin_fused_extra_hbm
                    hbm_dx_fused = max(comp_dx_hbm, q_hk_dx)
                    hbm_dx_unfused = max(
                        out_b_tot * float(max(1, n_act_contractions)) + saved_read_dx + buf_read_dx + dx_grad_out_b + fanin_unfused_extra_hbm,
                        q_hk_dx,
                    )
                    dx_in_list = list(live_cots) + list(saved_lbls_dx) + list(buf_lbls_dx)
                    dx_title = f"{fkc.title.replace(' (cuBLAS)', '')} ActxAct dA,dB (cuBLAS)"
                    dx_notes = [
                        f"Activation-by-activation GEMM backward ({n_act_contractions} contraction(s): dA=dY@B^T, dB=A^T@dY) "
                        f"reading saved operands ({_fmt_mb(saved_read_dx)}) and writing gradients ({_fmt_mb(dx_grad_out_b)})."
                    ]
                else:
                    # Weight-bearing Linear / Conv dX = alpha * (dY @ W) (only weight bytes read, NOT bias!)
                    w_only_read_b = sum(
                        float(nd.attrs.get("weight_bytes", 0.0)) if "weight_bytes" in nd.attrs else float(nd.attrs.get("param_bytes", 0.0))
                        for nd in knodes
                    )
                    if w_only_read_b <= 0.0:
                        w_only_read_b = param_read_b
                    q_hk_dx = sum(_gemm_hk_for_node(nd_l, 1) for nd_l in knodes)
                    comp_dx_hbm = out_b_tot + w_only_read_b + buf_read_dx + dx_grad_out_b + fanin_fused_extra_hbm
                    hbm_dx_fused = max(comp_dx_hbm, q_hk_dx)
                    hbm_dx_unfused = max(
                        out_b_tot
                        + w_only_read_b
                        + buf_read_dx
                        + float(len(knodes)) * dx_grad_out_b
                        + (2.0 * float(len(knodes) - 1) * dx_grad_out_b if is_horiz else 0.0)
                        + fanin_unfused_extra_hbm,
                        q_hk_dx,
                    )
                    dx_in_list = list(live_cots) + [f"W ({_fmt_mb(w_only_read_b)})"]
                    if saved_lbls_dx:
                        dx_in_list.extend(saved_lbls_dx)
                    if buf_lbls_dx:
                        dx_in_list.extend(buf_lbls_dx)
                    dx_title = (
                        f"Fused {len(knodes)}x Sibling dX GEMM (cuBLAS)" if is_horiz
                        else (
                            f"{knodes[0].name} dX (cuBLAS)"
                            if len(fmeta["knodes"]) > len(knodes)
                            else f"{fkc.title.replace(' (cuBLAS)', '')} dX (cuBLAS)"
                        )
                    )
                    dx_notes = [
                        (
                            f"Fuses {len(knodes)} sibling backward gradients (e.g. [dQ,dK,dV]) into 1 cuBLAS dX GEMM, "
                            f"avoiding {len(knodes) - 1} redundant dX write+add passes."
                        )
                        if is_horiz
                        else "Critical-path activation gradient dX = dY @ W on cuBLAS/CUTLASS Tensor Cores (no X activation save required)."
                    ]

                t_dx_u = max(
                    w_dx_raw / f_tc,
                    fanin_add_flops / f_alu if fanin_add_flops > 0.0 else 0.0,
                    hbm_dx_unfused / bw,
                    float(len(knodes) + fanin_extra_launches) * tau_g,
                ) * 1e6
                t_dx_f = max(
                    w_dx_tot / f_tc,
                    (remat_w_dx + fanin_add_flops) / f_alu if (remat_w_dx + fanin_add_flops) > 0.0 else 0.0,
                    hbm_dx_fused / bw,
                    tau_g,
                ) * 1e6
                dx_regs = 72
                if has_nonunit_alpha:
                    dx_notes.append(f"Preserves non-unit GEMM alpha={alpha_vals[0]:g} scaling in dX = alpha * dY @ W.")
                if dw_kid is not None:
                    dx_notes.append(f"Overlappable with parallel parameter-gradient kernel {dw_kid} on an async stream.")
                for f_tid, f_cnt, f_ob in fanin_items:
                    dx_notes.append(
                        f"Fused residual gradient fan-in ({f_cnt} incoming branches for d_{f_tid}): "
                        f"reads all {f_cnt} branches, performs {f_cnt - 1} elementwise adds, and eliminates "
                        f"{2 * (f_cnt - 1)} HBM passes ({_fmt_mb(2 * (f_cnt - 1) * f_ob)})."
                    )
                dx_fp_bnd: dict[str, Any]
                if has_nonunit_alpha:
                    dx_fp_bnd = {
                        "status": "unavailable",
                        "kind": "gemm",
                        "dtype": safe_dt if safe_dt is not None else str(dtype),
                        "reduction_len": n_sum,
                        "reason": f"non-unit addmm/baddbmm alpha={alpha_vals[0]:g} requires scaled GEMM FP error template",
                    }
                elif fanin_items:
                    max_fi_dx = max(cnt for _t, cnt, _o in fanin_items)
                    dx_fp_bnd = {
                        "status": "unavailable",
                        "kind": "gemm",
                        "dtype": safe_dt if safe_dt is not None else str(dtype),
                        "reduction_len": n_sum,
                        "reason": f"residual gradient fan-in (x{max_fi_dx}) widens cotangent interval beyond [-6, 6] and adds pre-GEMM rounding",
                    }
                elif safe_dt is not None and n_sum > 0 and not is_act_act:
                    gb = infer_fp_error_bound("gemm", dtype=safe_dt, accum_dtype="fp32", reduction_len=n_sum, input_bound=6.0, atomic_writers=1)
                    dx_fp_bnd = {
                        "status": "available" if (gb["domain_valid"] and not gb["may_overflow"]) else "unavailable",
                        "kind": "gemm",
                        "dtype": gb["dtype"],
                        "accum_dtype": gb["accum_dtype"],
                        "reduction_len": n_sum,
                        "input_bound": 6.0,
                        "domain_valid": gb["domain_valid"],
                        "may_overflow": gb["may_overflow"],
                        "lo": gb["lo"],
                        "hi": gb["hi"],
                        "atol": gb["atol"],
                        "rtol": gb["rtol"],
                        "max_total_error": gb["max_total_error"],
                        "permutation_invariant": False,
                    }
                else:
                    dx_fp_bnd = {
                        "status": "unavailable",
                        "reason": "actxact dual-contraction or reduction length unavailable",
                        "dtype": str(dtype),
                    }

                dx_tile_cfg: dict[str, Any] = {
                    "backend": "cuBLAS/CUTLASS Tensor Core",
                    "horizontal_fused_dx": len(knodes),
                }
                if n_sum > 0:
                    dx_tile_cfg["K"] = n_sum
                if has_nonunit_alpha:
                    dx_tile_cfg["alpha"] = alpha_vals[0]
                if fanin_items:
                    dx_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in fanin_items]

                dx_kc = KernelContract(
                    kernel_id=dx_kid,
                    title=dx_title,
                    backend="cublas",
                    op_ids=op_ids,
                    op_names=[_backward_adjoint_op_name(nd, is_dw=False) for nd in knodes],
                    inputs=dx_in_list,
                    outputs=dx_out_labels,
                    on_the_fly_recompute=bwd_recompute_labels.get(dx_kid, []),
                    tile_config=dx_tile_cfg,
                    est_smem_kb=0.0,
                    smem_limit_kb=float(device.smem_per_sm_kb),
                    est_regs_per_thread=dx_regs,
                    est_occupancy_pct=50.0,
                    register_spill_risk="high" if dx_regs > int(max_regs_per_thread) else "low",
                    infeasible=False,
                    hbm_bytes_unfused=hbm_dx_unfused,
                    hbm_bytes_fused=hbm_dx_fused,
                    W_GFLOP=round((w_dx_tot + fanin_add_flops) / 1e9, 4),
                    T_unfused_us=round(t_dx_u, 3),
                    T_fused_us=round(t_dx_f, 3),
                    notes=dx_notes,
                    fp_error_bound=dx_fp_bnd,
                )
                bwd_kernels.append(
                    {
                        **asdict(dx_kc),
                        "pass_type": "backward",
                        "bwd_role": "dx",
                        "critical_path": True,
                        "overlappable_with": dw_kid,
                        "fwd_kernel_id": kid,
                    }
                )
                bwd_raw_work[dx_kid] = {
                    "w_tc": w_dx_raw,
                    "w_alu": remat_w_dx + fanin_add_flops,
                    "w_sfu": 0.0,
                    "w_tc_unfused": w_dx_raw,
                    "w_alu_unfused": fanin_add_flops,
                    "w_sfu_unfused": 0.0,
                    "hbm_fused": hbm_dx_fused,
                    "hbm_unfused": hbm_dx_unfused,
                    "t_fused_us": t_dx_f,
                    "t_unfused_us": t_dx_u,
                }

            if dw_kid is not None:
                remat_w_dw = bwd_recompute_flops.get(dw_kid, 0.0)
                saved_read_dw = bwd_saved_read_bytes.get(dw_kid, 0.0)
                saved_lbls_dw = bwd_saved_input_labels.get(dw_kid, [])
                buf_read_dw = bwd_buf_read_bytes.get(dw_kid, 0.0)
                buf_lbls_dw = bwd_buf_input_labels.get(dw_kid, [])
                # Parallel dW receives raw incoming branch edges directly, so it pays its own fan-in read + adds!
                fanin_dw_extra = fanin_fused_extra_hbm
                fanin_dw_adds = fanin_add_flops
                fanin_dw_unfused = fanin_unfused_extra_hbm

                if is_bias_only_dw:
                    # Per-bias reduction: `beta * sum_to_size(dY, bias_shape)` for EVERY trainable bias node!
                    bias_nodes = [nd for nd in knodes if bool(nd.attrs.get("bias_requires_grad", False))] or knodes
                    bias_red_specs: list[dict[str, Any]] = []
                    dw_out_list = []
                    red_lens_b: list[int] = []
                    for idx_bn, nd_b in enumerate(bias_nodes):
                        b_sh_i = tuple(int(s) for s in (nd_b.attrs.get("bias_shape") or ()))
                        b_nb_i = float(nd_b.attrs.get("bias_bytes", 0) or 0)
                        if b_nb_i <= 0.0:
                            b_nb_i = grad_param_b / float(max(1, len(bias_nodes)))
                        osh_b = tuple(int(s) for s in (nd_b.attrs.get("out_shape") or ()))
                        out_num_b = int(math.prod(osh_b)) if osh_b else max(1, m_red)
                        b_num_i = int(math.prod(b_sh_i)) if b_sh_i else 1
                        rlen_i = max(1, out_num_b // max(1, b_num_i))
                        beta_i = float(nd_b.attrs.get("kw_beta", 1.0))
                        red_lens_b.append(rlen_i)
                        sh_tag_i = _fmt_shape(b_sh_i) if b_sh_i else "[]"
                        out_tok_i = "dBias" if len(bias_nodes) == 1 else f"dBias_{idx_bn}"
                        out_lbl_i = f"{out_tok_i} {sh_tag_i} ({_fmt_mb(b_nb_i)})"
                        dw_out_list.append(out_lbl_i)
                        bias_red_specs.append(
                            {
                                "output": out_tok_i,
                                "cotangent": f"d_t{nd_b.id}",
                                "bias_shape": list(b_sh_i),
                                "bias_bytes": int(round(b_nb_i)),
                                "reduction_len": rlen_i,
                                "beta": beta_i,
                                "formula": f"{beta_i:g} * sum_to_size(d_t{nd_b.id}, {list(b_sh_i)})" if abs(beta_i - 1.0) > 1e-12 else f"sum_to_size(d_t{nd_b.id}, {list(b_sh_i)})",
                            }
                        )
                    eff_bias_red = max(red_lens_b) if red_lens_b else max(1, m_red)
                    w_dw_tot = w_dw_raw + remat_w_dw + fanin_dw_adds
                    hbm_dw_fused = out_b_tot + grad_param_b + buf_read_dw + fanin_dw_extra
                    hbm_dw_unfused = out_b_tot + grad_param_b + buf_read_dw + fanin_dw_unfused
                    t_dw_u = max((w_dw_raw + fanin_dw_adds) / f_alu, hbm_dw_unfused / bw, float(len(knodes) + fanin_extra_launches) * tau_g) * 1e6
                    t_dw_f = max(w_dw_tot / f_alu, hbm_dw_fused / bw, tau_g) * 1e6
                    dw_regs = 32
                    dw_backend_c = "triton_bias_reduce"
                    beta_tag = f"{beta_vals[0]:g} * " if has_nonunit_beta else ""
                    dw_title = f"Bias Gradient Reduction dBias = {beta_tag}sum_to_size(dY) ({kid})"
                    dw_op_names_c = ["bias_grad_sum"]
                    dw_in_list = list(live_cots) + list(buf_lbls_dw)
                    dw_notes = [
                        f"Frozen weight + trainable bias ({len(bias_nodes)} output(s)): computes {beta_tag}sum_to_size(dY, bias_shape) "
                        f"into {', '.join(dw_out_list)} without saving X or running a weight GEMM."
                    ]
                    if has_nonunit_beta:
                        dw_fp_bnd = {
                            "status": "unavailable",
                            "kind": "reduction",
                            "dtype": safe_dt if safe_dt is not None else str(dtype),
                            "reduction_len": eff_bias_red,
                            "reason": f"non-unit addmm/baddbmm beta={beta_vals[0]:g} requires scaled bias reduction FP template",
                        }
                    elif fanin_items:
                        dw_fp_bnd = {
                            "status": "unavailable",
                            "kind": "reduction",
                            "dtype": safe_dt if safe_dt is not None else str(dtype),
                            "reduction_len": eff_bias_red,
                            "reason": "residual gradient fan-in widens cotangent interval beyond [-6, 6]",
                        }
                    elif len(set(red_lens_b)) > 1:
                        dw_fp_bnd = {
                            "status": "unavailable",
                            "kind": "reduction",
                            "dtype": safe_dt if safe_dt is not None else str(dtype),
                            "reduction_len": eff_bias_red,
                            "reason": "heterogeneous fused bias reduction lengths",
                        }
                    elif safe_dt is not None and eff_bias_red > 0:
                        rb_b = infer_fp_error_bound("reduction", dtype=safe_dt, accum_dtype="fp32", reduction_len=eff_bias_red, input_bound=6.0, atomic_writers=1)
                        dw_fp_bnd = {
                            "status": "available" if (rb_b["domain_valid"] and not rb_b["may_overflow"]) else "unavailable",
                            "kind": "reduction",
                            "dtype": rb_b["dtype"],
                            "accum_dtype": rb_b["accum_dtype"],
                            "reduction_len": eff_bias_red,
                            "input_bound": 6.0,
                            "domain_valid": rb_b["domain_valid"],
                            "may_overflow": rb_b["may_overflow"],
                            "lo": rb_b["lo"],
                            "hi": rb_b["hi"],
                            "atol": rb_b["atol"],
                            "rtol": rb_b["rtol"],
                            "max_total_error": rb_b["max_total_error"],
                            "permutation_invariant": False,
                        }
                    else:
                        dw_fp_bnd = {"status": "unavailable", "reason": "reduction length M unavailable", "dtype": str(dtype)}
                    dw_tile_cfg: dict[str, Any] = {
                        "backend": "Triton bias reduction",
                        "reduction_len": eff_bias_red,
                        "bias_only": True,
                        "bias_reductions": bias_red_specs,
                    }
                    if has_nonunit_beta:
                        dw_tile_cfg["beta"] = beta_vals[0]
                    if fanin_items:
                        dw_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in fanin_items]
                    dw_raw_tc, dw_raw_alu = 0.0, w_dw_tot
                    dw_raw_tc_u, dw_raw_alu_u = 0.0, w_dw_raw + fanin_dw_adds
                else:
                    w_dw_tot = w_dw_raw + remat_w_dw
                    q_hk_dw = sum(_gemm_hk_for_node(nd_l, 1 if bool(nd_l.attrs.get("weight_requires_grad", True)) else 0) for nd_l in knodes)
                    comp_dw_hbm = out_b_tot + saved_read_dw + buf_read_dw + grad_param_b + fanin_dw_extra
                    hbm_dw_fused = max(comp_dw_hbm, q_hk_dw)
                    hbm_dw_unfused = max(
                        out_b_tot + float(len(knodes)) * seen_in_b + buf_read_dw + grad_param_b + fanin_dw_unfused,
                        q_hk_dw,
                    )
                    t_dw_u = max(
                        w_dw_raw / f_tc,
                        fanin_dw_adds / f_alu if fanin_dw_adds > 0.0 else 0.0,
                        hbm_dw_unfused / bw,
                        float(len(knodes) + fanin_extra_launches) * tau_g,
                    ) * 1e6
                    t_dw_f = max(
                        w_dw_raw / f_tc,
                        (remat_w_dw + fanin_dw_adds) / f_alu if (remat_w_dw + fanin_dw_adds) > 0.0 else 0.0,
                        hbm_dw_fused / bw,
                        tau_g,
                    ) * 1e6
                    dw_regs = 72
                    dw_backend_c = "cublas"
                    dw_title = (
                        f"Fused {len(knodes)}x Sibling dW GEMM (cuBLAS)" if is_horiz
                        else (
                            f"{knodes[0].name} dW (cuBLAS)"
                            if len(fmeta["knodes"]) > len(knodes)
                            else f"{fkc.title.replace(' (cuBLAS)', '')} dW (cuBLAS)"
                        )
                    )
                    dw_op_names_c = [_backward_adjoint_op_name(nd, is_dw=True) for nd in knodes]
                    dw_in_list = list(live_cots) + list(saved_lbls_dw) + list(buf_lbls_dw)
                    dw_out_list = [f"dW ({_fmt_mb(grad_param_b)})"]
                    dw_notes = [
                        "Parallel bypass weight gradient dW = dY^T @ X off the dX critical path (launch on async side stream)."
                    ]
                    if has_nonunit_alpha:
                        dw_notes.append(f"Preserves non-unit GEMM alpha={alpha_vals[0]:g} scaling in dW = alpha * dY^T @ X.")
                    if is_horiz:
                        dw_notes.append(f"Shares single saved input X across {len(knodes)} fused sibling dW projections.")
                    if dx_kid is not None:
                        dw_notes.append(f"Overlappable with critical-path kernel {dx_kid}.")
                    for f_tid, f_cnt, _f_ob in fanin_items:
                        dw_notes.append(
                            f"Independently sums {f_cnt} incoming residual gradient branches for d_{f_tid} before dW contraction."
                        )
                    if has_nonunit_alpha or (any_b_grad and has_nonunit_beta):
                        dw_fp_bnd = {
                            "status": "unavailable",
                            "kind": "gemm",
                            "dtype": safe_dt if safe_dt is not None else str(dtype),
                            "reduction_len": m_red,
                            "reason": "non-unit addmm/baddbmm alpha/beta scaling requires scaled GEMM FP error template",
                        }
                    elif fanin_items:
                        dw_fp_bnd = {
                            "status": "unavailable",
                            "kind": "gemm",
                            "dtype": safe_dt if safe_dt is not None else str(dtype),
                            "reduction_len": m_red,
                            "reason": "residual gradient fan-in widens cotangent interval beyond [-6, 6]",
                        }
                    elif safe_dt is not None and m_red > 0:
                        gbw = infer_fp_error_bound("gemm", dtype=safe_dt, accum_dtype="fp32", reduction_len=m_red, input_bound=6.0, atomic_writers=1)
                        dw_fp_bnd = {
                            "status": "available" if (gbw["domain_valid"] and not gbw["may_overflow"]) else "unavailable",
                            "kind": "gemm",
                            "dtype": gbw["dtype"],
                            "accum_dtype": gbw["accum_dtype"],
                            "reduction_len": m_red,
                            "input_bound": 6.0,
                            "domain_valid": gbw["domain_valid"],
                            "may_overflow": gbw["may_overflow"],
                            "lo": gbw["lo"],
                            "hi": gbw["hi"],
                            "atol": gbw["atol"],
                            "rtol": gbw["rtol"],
                            "max_total_error": gbw["max_total_error"],
                            "permutation_invariant": False,
                        }
                    else:
                        dw_fp_bnd = {"status": "unavailable", "reason": "reduction length M unavailable", "dtype": str(dtype)}
                    dw_tile_cfg = {"backend": "cuBLAS/CUTLASS Tensor Core", "horizontal_fused_dw": len(knodes)}
                    if m_red > 0:
                        dw_tile_cfg["K"] = m_red
                    if has_nonunit_alpha:
                        dw_tile_cfg["alpha"] = alpha_vals[0]
                    if any_b_grad and has_nonunit_beta:
                        dw_tile_cfg["beta"] = beta_vals[0]
                    if fanin_items:
                        dw_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in fanin_items]
                    dw_raw_tc, dw_raw_alu = w_dw_raw, remat_w_dw + fanin_dw_adds
                    dw_raw_tc_u, dw_raw_alu_u = w_dw_raw, fanin_dw_adds

                dw_kc = KernelContract(
                    kernel_id=dw_kid,
                    title=dw_title,
                    backend=dw_backend_c,
                    op_ids=op_ids,
                    op_names=dw_op_names_c,
                    inputs=dw_in_list,
                    outputs=dw_out_list,
                    on_the_fly_recompute=bwd_recompute_labels.get(dw_kid, []),
                    tile_config=dw_tile_cfg,
                    est_smem_kb=0.0,
                    smem_limit_kb=float(device.smem_per_sm_kb),
                    est_regs_per_thread=dw_regs,
                    est_occupancy_pct=50.0,
                    register_spill_risk="high" if dw_regs > int(max_regs_per_thread) else "low",
                    infeasible=False,
                    hbm_bytes_unfused=hbm_dw_unfused,
                    hbm_bytes_fused=hbm_dw_fused,
                    W_GFLOP=round((dw_raw_tc + dw_raw_alu) / 1e9, 4),
                    T_unfused_us=round(t_dw_u, 3),
                    T_fused_us=round(t_dw_f, 3),
                    notes=dw_notes,
                    fp_error_bound=dw_fp_bnd,
                )
                dw_dict = {
                    **asdict(dw_kc),
                    "pass_type": "backward",
                    "bwd_role": "dw",
                    "critical_path": False,
                    "overlappable_with": dx_kid,
                    "fwd_kernel_id": kid,
                }
                bwd_kernels.append(dw_dict)
                bwd_raw_work[dw_kid] = {
                    "w_tc": dw_raw_tc,
                    "w_alu": dw_raw_alu,
                    "w_sfu": 0.0,
                    "w_tc_unfused": dw_raw_tc_u,
                    "w_alu_unfused": dw_raw_alu_u,
                    "w_sfu_unfused": 0.0,
                    "hbm_fused": hbm_dw_fused,
                    "hbm_unfused": hbm_dw_unfused,
                    "t_fused_us": t_dw_f,
                    "t_unfused_us": t_dw_u,
                }
                dw_train_params_by_kid[dw_kid] = dict(seen_train_params_k)
                for prid, pnb in seen_train_params_k.items():
                    dw_param_producers.setdefault(prid, []).append((dw_dict, pnb))
            continue

        # ---- Branch 2: 2D Overlapped SRAM Halo / DWConv + Pointwise / Global FFT / Barrier / Triton Fused ----
        fwd_tile = fmeta.get("tile_info") or {}
        if g_kind == "triton_sram_2d_tile":
            bwd_tile = _solve_2d_sram_tile_backward(
                knodes, roles, device, b_elem, fwd_tile, max_regs_per_thread=max_regs_per_thread
            )
        else:
            fwd_smem_b = float(fkc.est_smem_kb) * 1024.0
            bwd_smem_b = fwd_smem_b * 1.65
            raw_bwd_regs = max(36, int(round(fkc.est_regs_per_thread * 1.5)) + 16)
            threads_b = 256
            max_c_reg = 0 if raw_bwd_regs > 255 else (reg_file_words // max(1, raw_bwd_regs * threads_b))
            max_c_smem = int(smem_limit_b // max(1.0, bwd_smem_b)) if bwd_smem_b > 0.0 else max_c_reg
            res_c = min(max_c_reg, max_c_smem)
            b_infeas = bool(bwd_smem_b > smem_limit_b or res_c <= 0 or raw_bwd_regs > 255)
            b_occ = 0.0 if b_infeas else min(100.0, 100.0 * float(res_c * (threads_b // 32)) / max_warps_sm)
            bwd_tile = {
                "has_spatial_2d": False,
                "tile_h": int(fwd_tile.get("tile_h", 1)),
                "tile_w": int(fwd_tile.get("tile_w", 1)),
                "tile_c": int(fwd_tile.get("tile_c", 256)),
                "req_in_h": int(fwd_tile.get("req_in_h", 1)),
                "req_in_w": int(fwd_tile.get("req_in_w", 1)),
                "halo_radius": int(fwd_tile.get("halo_radius", 0)),
                "rolled_loop_steps": int(fwd_tile.get("rolled_loop_steps", 1)),
                "halo_compute_overhead_pct": 0.0,
                "w_bwd_dx_eff": w_dx_raw,
                "est_smem_kb": round(bwd_smem_b / 1024.0, 2),
                "est_regs_per_thread": raw_bwd_regs,
                "est_occupancy_pct": round(b_occ, 1),
                "register_spill_risk": "high" if (raw_bwd_regs >= 160 or raw_bwd_regs > int(max_regs_per_thread)) else ("medium" if raw_bwd_regs >= 112 else "low"),
                "infeasible": b_infeas,
            }

        # Collect per-transform FFT adjoint descriptors (direction, dims, signal sizes, norm, parity, Hermitian weights)
        has_fft = any(_is_fft_op(nd) for nd in knodes)
        fft_nd_first = next((nd for nd in knodes if _is_fft_op(nd)), None)
        fft_ndim_k = int(fft_nd_first.attrs.get("fft_ndim", 2)) if fft_nd_first is not None else 2
        fft_norm_k = str(fft_nd_first.attrs.get("fft_norm", "backward")) if fft_nd_first is not None else "backward"
        fft_transforms_bwd: list[dict[str, Any]] = []
        for fnd in reversed(knodes):
            if _is_fft_op(fnd):
                fnm_l = fnd.name.lower()
                f_dir = str(
                    fnd.attrs.get(
                        "fft_direction",
                        "r2c" if ("r2c" in fnm_l or "rfft" in fnm_l) else ("c2r" if ("c2r" in fnm_l or "irfft" in fnm_l) else "c2c"),
                    )
                )
                f_dims = [int(d) for d in (fnd.attrs.get("fft_dims") or (-1,))]
                f_sig = [int(s) for s in (fnd.attrs.get("fft_signal_sizes") or ())]
                f_norm = str(fnd.attrs.get("fft_norm", "backward"))
                f_one = bool(fnd.attrs.get("fft_onesided", f_dir in ("r2c", "c2r")))
                f_even = bool(fnd.attrs.get("fft_last_dim_even", (f_sig[-1] % 2 == 0) if f_sig else True))
                adj_dir = "c2r" if f_dir == "r2c" else ("r2c" if f_dir == "c2r" else "c2c")
                if f_one:
                    bin_w_desc = (
                        "DC=1, interior=2, Nyquist=1 (even N_last)"
                        if f_even
                        else "DC=1, interior=2, last_bin=2 (odd N_last)"
                    )
                else:
                    bin_w_desc = "uniform=1 (two-sided)"
                fft_transforms_bwd.append(
                    {
                        "op_id": fnd.id,
                        "fwd_op": fnd.name,
                        "bwd_op": _backward_adjoint_op_name(fnd, is_dw=False),
                        "fwd_direction": f_dir,
                        "bwd_direction": adj_dir,
                        "dims": f_dims,
                        "signal_sizes": f_sig,
                        "norm": f_norm,
                        "onesided": f_one,
                        "last_dim_even": f_even,
                        "hermitian_bin_weights": bin_w_desc,
                    }
                )

        # Collect upsample/resample geometry descriptors (mode, ndim, align_corners, scale_factors, support_radius)
        has_norm = any(any(tok in nd.name.lower() for tok in _NORM_TOKENS) for nd in knodes)
        has_resample = any(roles[nd.id][0] in ("resample_up", "downsample_pool") for nd in knodes)
        resample_geom_list: list[dict[str, Any]] = []
        for rnd in knodes:
            if roles[rnd.id][0] == "resample_up":
                u_m = str(rnd.attrs.get("upsample_mode", "bilinear"))
                u_nd = int(rnd.attrs.get("upsample_ndim", 2))
                in_sp_r = list(rnd.attrs.get("upsample_in_spatial") or ())
                out_sp_r = list(rnd.attrs.get("upsample_out_spatial") or ())
                if not in_sp_r and rnd.attrs.get("in_shapes") and len(rnd.attrs["in_shapes"][0]) >= 3:
                    in_sp_r = [int(s) for s in rnd.attrs["in_shapes"][0][2:]]
                if not out_sp_r and rnd.attrs.get("out_shape") and len(rnd.attrs["out_shape"]) >= 3:
                    out_sp_r = [int(s) for s in rnd.attrs["out_shape"][2:]]
                supp_r = 0 if "nearest" in u_m else (2 if "bicubic" in u_m else 1)
                scales_r = [round(float(o) / float(max(1, i)), 4) for i, o in zip(in_sp_r, out_sp_r)]
                resample_geom_list.append(
                    {
                        "op_id": rnd.id,
                        "mode": u_m,
                        "ndim": u_nd,
                        "align_corners": rnd.attrs.get("align_corners", None),
                        "in_spatial": in_sp_r,
                        "out_spatial": out_sp_r,
                        "scale_factors": scales_r,
                        "support_radius": supp_r,
                    }
                )

        def _is_cotangent_modifying_trailing_op(tnd: OpNode) -> bool:
            nm_t = tnd.name.lower()
            if _is_fft_op(tnd):
                return False
            if nm_t in ("add", "add_", "radd", "sub", "sub_", "clone", "contiguous", "_to_copy", "to", "alias", "detach"):
                return False
            return True

        dw_nodes_pre = [nd for nd in knodes if _node_live_dw(nd)] if dw_kid is not None else []
        rolled_steps = int(bwd_tile.get("rolled_loop_steps", 1))
        needs_rolled_cotangents = bool(rolled_steps >= 2 and dx_kid is not None and dw_kid is not None)
        has_trailing_gate_after_conv = bool(
            needs_rolled_cotangents
            and dw_nodes_pre
            and any(_is_cotangent_modifying_trailing_op(tnd) for tnd in knodes if tnd.id > max(d.id for d in dw_nodes_pre))
        )
        single_gated_dw_nodes: list[OpNode] = (
            [
                d
                for d in dw_nodes_pre
                if any(_is_cotangent_modifying_trailing_op(tnd) for tnd in knodes if tnd.id > d.id)
            ]
            if (not needs_rolled_cotangents and dx_kid is not None and dw_kid is not None and dw_nodes_pre)
            else []
        )
        single_gated_items: list[tuple[str, str, list[int], float]] = [
            (
                f"d_t{gnd.id}",
                f"t{gnd.id}",
                list(gnd.attrs.get("out_shape", ())),
                max(0.0, _node_primary_out_bytes(gnd)),
            )
            for gnd in single_gated_dw_nodes
        ]
        all_dw_gated_single = bool(single_gated_items and len(single_gated_dw_nodes) == len(dw_nodes_pre))
        any_dw_depends_on_dx = bool(needs_rolled_cotangents or single_gated_items)
        all_dw_gated_from_dx = bool(has_trailing_gate_after_conv or all_dw_gated_single)

        rolled_cot_count = rolled_steps if has_trailing_gate_after_conv else (rolled_steps - 1 if needs_rolled_cotangents else 0)
        conv_step_sh = list(dw_nodes_pre[-1].attrs.get("out_shape", ())) if (needs_rolled_cotangents and dw_nodes_pre) else []
        rolled_cot_shape = [rolled_cot_count, *conv_step_sh] if needs_rolled_cotangents else []
        rolled_cot_bytes = (
            float(rolled_cot_count) * out_b_tot
            if needs_rolled_cotangents
            else float(sum(nb for _, _, _, nb in single_gated_items))
        )
        if all_dw_gated_from_dx:
            dw_rolled_gated_only_fk.add(fk_idx)

        if dx_kid is not None:
            if g_kind == "triton_sram_2d_tile":
                dx_backend = "triton_sram_2d_tile_bwd_dx"
            elif g_kind == "triton_global_fft" and has_fft:
                dx_backend = f"cuFFT_irfft{fft_ndim_k}"
            elif has_norm:
                dx_backend = "triton_norm_bwd"
            elif has_resample and not any(roles[nd.id][0] == "spatial_stencil" for nd in knodes):
                dx_backend = "triton_resample_bwd"
            elif g_kind == "triton_global_barrier":
                dx_backend = "triton_global_barrier_bwd"
            else:
                dx_backend = "triton_fused_bwd"

            remat_w_dx = bwd_recompute_flops.get(dx_kid, 0.0)
            w_dx_eff = float(bwd_tile["w_bwd_dx_eff"]) + remat_w_dx + fanin_add_flops
            saved_read_dx = bwd_saved_read_bytes.get(dx_kid, 0.0)
            saved_lbls_dx = bwd_saved_input_labels.get(dx_kid, [])
            buf_read_dx = bwd_buf_read_bytes.get(dx_kid, 0.0)
            buf_lbls_dx = bwd_buf_input_labels.get(dx_kid, [])
            is_gate_only_dx = bool((not dx_has_ext_grad_out) and all_dw_gated_single and not needs_rolled_cotangents)
            if is_gate_only_dx:
                min_gated_id = min(g.id for g in single_gated_dw_nodes)
                gate_p_roots: dict[int, float] = {}
                gate_p_fb = 0.0
                for gnd_t in knodes:
                    if gnd_t.id <= min_gated_id:
                        continue
                    prm_g = gnd_t.attrs.get("param_root_bytes")
                    if isinstance(prm_g, dict) and prm_g:
                        for prid_g, pnb_g in prm_g.items():
                            gate_p_roots[int(prid_g)] = max(gate_p_roots.get(int(prid_g), 0.0), float(pnb_g))
                    else:
                        gate_p_fb += float(gnd_t.attrs.get("param_bytes", 0.0))
                dx_param_read_b = sum(gate_p_roots.values()) + gate_p_fb
            else:
                dx_param_read_b = param_read_b
            # Internal saved forward writes are charged to the forward kernel, NEVER here!
            hbm_dx_fused = out_b_tot + dx_grad_out_b + dx_param_read_b + saved_read_dx + buf_read_dx + fanin_fused_extra_hbm + rolled_cot_bytes
            hbm_dx_unfused = float(sum(nd.Q_bwd_store for nd in knodes)) + buf_read_dx + fanin_unfused_extra_hbm
            hbm_dx_unfused = max(hbm_dx_unfused, out_b_tot + dx_grad_out_b + dx_param_read_b + buf_read_dx + bwd_store_all_read_bytes.get(dx_kid, 0.0))

            t_dx_u = max((w_dx_raw + fanin_add_flops) / f_alu, hbm_dx_unfused / bw, float(len(knodes) + fanin_extra_launches) * tau_g) * 1e6
            t_dx_f = max(w_dx_eff / f_alu, hbm_dx_fused / bw, tau_g) * 1e6

            adj_ops_uniq: list[str] = []
            for nd in reversed(knodes):
                anm = _backward_adjoint_op_name(nd, is_dw=False)
                if anm not in adj_ops_uniq:
                    adj_ops_uniq.append(anm)

            if dx_backend == "triton_sram_2d_tile_bwd_dx":
                loop_tag = f" k={rolled_steps - 1}..0" if rolled_steps >= 2 else ""
                dx_title = f"SRAM 2D-Tile Bwd dX{loop_tag} (r={bwd_tile['halo_radius']}): " + " + ".join(adj_ops_uniq[:4])
            elif dx_backend.startswith("cuFFT_"):
                dx_title = "Global/FFT Adjoint dX: " + " -> ".join(adj_ops_uniq[:4])
            elif dx_backend == "triton_norm_bwd":
                dx_title = "Norm Backward dX: " + " + ".join(adj_ops_uniq[:4])
            elif dx_backend == "triton_resample_bwd":
                dx_title = "Resample Adjoint dX: " + " + ".join(adj_ops_uniq[:4])
            else:
                dx_title = "Fused Triton Bwd dX: " + " + ".join(adj_ops_uniq[:4])

            dx_notes = []
            if bwd_tile["infeasible"]:
                dx_notes.append(
                    f"INFEASIBLE: backward tile requires {bwd_tile['est_smem_kb']:.1f} KB SMEM "
                    f"(limit {device.smem_per_sm_kb:.1f} KB/SM) / {bwd_tile['est_regs_per_thread']} regs/thread (0.0% occupancy)."
                )
            elif dx_backend == "triton_sram_2d_tile_bwd_dx":
                dx_notes.append(
                    f"Transposed 2D SRAM halo tile (dX={bwd_tile['tile_h']}x{bwd_tile['tile_w']}xC{bwd_tile['tile_c']}, "
                    f"dY_tile={bwd_tile['req_in_h']}x{bwd_tile['req_in_w']}, halo={bwd_tile['halo_radius']}, "
                    f"SMEM={bwd_tile['est_smem_kb']:.1f} KB) computes dX only."
                )
            if dw_kid is not None and dx_backend == "triton_sram_2d_tile_bwd_dx":
                dx_notes.append(
                    f"Spatial dW reduction is strictly isolated into separate 2-stage deterministic kernel {dw_kid} "
                    "(never executes full-spatial atomicAdd inside the 2D halo kernel)."
                )
            if needs_rolled_cotangents:
                gate_tag = "gated per-step convolution cotangents (including final activation gate)" if has_trailing_gate_after_conv else "reverse-time intermediate step cotangent(s)"
                dx_notes.append(
                    f"Emits {rolled_cot_count} {gate_tag} {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)}) "
                    f"to {dw_kid} for exact unrolled dW = sum_t (df_t/dW)^T g_t."
                )
            if has_resample:
                res_names = [anm for anm in adj_ops_uniq if "UpBwd" in anm or "pool" in anm]
                dx_notes.append(f"Linear resample/pool adjoint ({', '.join(res_names) or 'ResampleBwd'}) needs zero saved output activations.")
            if has_fft:
                dx_notes.append(
                    f"Linear {fft_ndim_k}D FFT adjoint (norm={fft_norm_k}, {len(fft_transforms_bwd)} transform(s)) preserves "
                    "per-transform dims/lengths/Hermitian bin multiplicities and Wirtinger conj(W) on complex multiplies."
                )
            if bwd_recompute_labels.get(dx_kid):
                dx_notes.append(
                    f"Recomputes cheap pointwise/halo intermediates in SRAM/regs: {', '.join(bwd_recompute_labels[dx_kid][:6])}."
                )
            for f_tid, f_cnt, f_ob in fanin_items:
                dx_notes.append(
                    f"Fused residual gradient fan-in ({f_cnt} incoming branches for d_{f_tid}): "
                    f"reads all {f_cnt} branches, performs {f_cnt - 1} adds, and eliminates "
                    f"{2 * (f_cnt - 1)} HBM passes ({_fmt_mb(2 * (f_cnt - 1) * f_ob)})."
                )

            dx_tile_cfg: dict[str, Any] = {
                "BLOCK_H": bwd_tile["tile_h"],
                "BLOCK_W": bwd_tile["tile_w"],
                "BLOCK_C": bwd_tile["tile_c"],
                "IN_TILE_H": bwd_tile["req_in_h"],
                "IN_TILE_W": bwd_tile["req_in_w"],
                "halo_radius": bwd_tile["halo_radius"],
                "halo_overhead_pct": bwd_tile["halo_compute_overhead_pct"],
                "transposed_halo": bool(dx_backend == "triton_sram_2d_tile_bwd_dx"),
                "uses_global_atomic_add": False,
            }
            if "tile_d" in bwd_tile:
                dx_tile_cfg["BLOCK_D"] = bwd_tile["tile_d"]
                dx_tile_cfg["IN_TILE_D"] = bwd_tile["req_in_d"]
            if has_fft:
                dx_tile_cfg["fft_ndim"] = fft_ndim_k
                dx_tile_cfg["fft_norm"] = fft_norm_k
                dx_tile_cfg["fft_transforms"] = fft_transforms_bwd
            if resample_geom_list:
                dx_tile_cfg["resample_geometry"] = resample_geom_list
                dx_tile_cfg["upsample_mode"] = resample_geom_list[0]["mode"]
                dx_tile_cfg["upsample_ndim"] = resample_geom_list[0]["ndim"]
                if resample_geom_list[0]["align_corners"] is not None:
                    dx_tile_cfg["align_corners"] = bool(resample_geom_list[0]["align_corners"])
            if fanin_items:
                dx_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in fanin_items]

            dx_inputs_b2 = list(live_cots)
            if dx_param_read_b > 0.0:
                dx_inputs_b2.append(f"W ({_fmt_mb(dx_param_read_b)})")
            if saved_lbls_dx:
                dx_inputs_b2.extend(saved_lbls_dx)
            if buf_lbls_dx:
                dx_inputs_b2.extend(buf_lbls_dx)
            dx_outputs_b2 = list(dx_out_labels) if (dx_has_ext_grad_out or not any_dw_depends_on_dx) else []
            if needs_rolled_cotangents:
                dx_tile_cfg["rolled_cotangent_steps"] = rolled_cot_count
                dx_tile_cfg["rolled_cotangent_gated"] = bool(has_trailing_gate_after_conv)
                dx_outputs_b2.append(
                    f"d_steps_{kid}[0..{rolled_cot_count - 1}] {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)})"
                )
            elif single_gated_items:
                dx_tile_cfg["rolled_cotangent_steps"] = 1
                dx_tile_cfg["rolled_cotangent_gated"] = True
                dx_tile_cfg["gated_dw_cotangent_ids"] = [g_tid for g_tid, _, _, _ in single_gated_items]
                for g_tid, _g_ftid, g_sh, g_nb in single_gated_items:
                    dx_outputs_b2.append(f"{g_tid} {_fmt_shape(g_sh)} ({_fmt_mb(g_nb)})")

            dx_kc = KernelContract(
                kernel_id=dx_kid,
                title=dx_title,
                backend=dx_backend,
                op_ids=op_ids,
                op_names=adj_ops_uniq,
                inputs=dx_inputs_b2,
                outputs=dx_outputs_b2,
                on_the_fly_recompute=bwd_recompute_labels.get(dx_kid, [])[:8],
                tile_config=dx_tile_cfg,
                est_smem_kb=bwd_tile["est_smem_kb"],
                smem_limit_kb=float(device.smem_per_sm_kb),
                est_regs_per_thread=bwd_tile["est_regs_per_thread"],
                est_occupancy_pct=bwd_tile["est_occupancy_pct"],
                register_spill_risk=bwd_tile["register_spill_risk"],
                infeasible=bwd_tile["infeasible"],
                hbm_bytes_unfused=hbm_dx_unfused,
                hbm_bytes_fused=hbm_dx_fused,
                W_GFLOP=round(w_dx_eff / 1e9, 4),
                T_unfused_us=round(t_dx_u, 3),
                T_fused_us=round(t_dx_f, 3),
                notes=dx_notes,
                fp_error_bound={"status": "unavailable", "reason": f"composite backward kernel ({dx_backend})", "dtype": str(dtype)},
            )
            bwd_kernels.append(
                {
                    **asdict(dx_kc),
                    "pass_type": "backward",
                    "bwd_role": "dx",
                    "critical_path": True,
                    "overlappable_with": None if any_dw_depends_on_dx else dw_kid,
                    "fwd_kernel_id": kid,
                }
            )
            bwd_raw_work[dx_kid] = {
                "w_tc": 0.0,
                "w_alu": w_dx_eff,
                "w_sfu": 0.0,
                "w_tc_unfused": 0.0,
                "w_alu_unfused": w_dx_raw + fanin_add_flops,
                "w_sfu_unfused": 0.0,
                "hbm_fused": hbm_dx_fused,
                "hbm_unfused": hbm_dx_unfused,
                "t_fused_us": t_dx_f,
                "t_unfused_us": t_dx_u,
            }

        if dw_kid is not None:
            dw_nodes = dw_nodes_pre or [nd for nd in knodes if _node_live_dw(nd)]
            is_spatial_dw = (
                g_kind == "triton_sram_2d_tile"
                or any(nd.attrs.get("is_depthwise", False) for nd in dw_nodes)
                or has_norm
            )
            has_1x1_dw = any(nd.attrs.get("is_pointwise_1x1", False) for nd in dw_nodes)
            if is_spatial_dw:
                dw_backend = "triton_spatial_dw_reduce"
            elif has_1x1_dw and not has_fft:
                dw_backend = "cublas"
            else:
                dw_backend = "triton_spatial_dw_reduce"

            # Check if FFT inverse transform lies downstream of complex weight multiply (`irfft(rfft(x) * W)`)
            max_dw_id = max((nd.id for nd in dw_nodes), default=-1)
            post_fft_nodes = [
                nd for nd in knodes if _is_fft_op(nd) and nd.id > max_dw_id
            ] if (has_fft and max_dw_id >= 0) else []
            post_fft_w = float(sum(max(float(nd.W_fwd), _node_primary_out_bytes(nd) / max(b_elem, 1.0)) for nd in post_fft_nodes))
            post_fft_descs = [ft for ft in fft_transforms_bwd if any(pfn.id == ft["op_id"] for pfn in post_fft_nodes)]

            # Check if dW requires reading the parameter primal `W` itself (e.g. `pow(x, p)`, `pow(p, x)`)
            dw_needs_param_primal = bool(any(_op_needs_param_for_dw(nd) for nd in dw_nodes) and param_read_b > 0.0)
            dw_param_read_b = param_read_b if dw_needs_param_primal else 0.0

            # Extract exact per-operator reduction length (respecting LayerNorm/RMSNorm normalized_shape_len!)
            sp_b, sp_c, sp_h, sp_w, kh_v, kw_v = 1, 1, 1, 1, 1, 1
            spatial_red_len = 1
            is_conv_spatial = False
            for nd in dw_nodes:
                nm_d = nd.name.lower()
                osh = nd.attrs.get("out_shape", ())
                out_numel_d = int(math.prod(int(s) for s in osh)) if osh else 1
                if nm_d in ("native_layer_norm", "rms_norm") and osh:
                    n_len_n = int(nd.attrs.get("normalized_shape_len", 1) or 1)
                    lead_dims = osh[:-n_len_n] if len(osh) > n_len_n else ()
                    red_n = int(math.prod(int(s) for s in lead_dims)) if lead_dims else 1
                    spatial_red_len = max(spatial_red_len, red_n)
                    sp_c = max(sp_c, int(math.prod(int(s) for s in osh[-n_len_n:])))
                elif nm_d in ("native_batch_norm", "native_group_norm") and len(osh) >= 2:
                    sp_b = int(osh[0])
                    sp_c = int(osh[1])
                    sp_rest = int(math.prod(int(s) for s in osh[2:])) if len(osh) > 2 else 1
                    spatial_red_len = max(spatial_red_len, sp_b * sp_rest)
                    if len(osh) == 4:
                        sp_h, sp_w = int(osh[2]), int(osh[3])
                        is_conv_spatial = True
                elif nd.kind == "conv" and len(osh) >= 3:
                    sp_b = int(osh[0])
                    sp_c = int(osh[1])
                    sp_rest = int(math.prod(int(s) for s in osh[2:]))
                    spatial_red_len = max(spatial_red_len, sp_b * sp_rest)
                    if len(osh) == 4:
                        sp_h, sp_w = int(osh[2]), int(osh[3])
                        is_conv_spatial = True
                else:
                    op_ip = nd.attrs.get("operand_is_param") or ()
                    op_cg_d = nd.attrs.get("operand_carries_grad") or ()
                    in_shs_d = nd.attrs.get("in_shapes") or ()
                    op_bs_d = nd.attrs.get("operand_bytes") or ()
                    matched_p_red = False
                    for idx_p, is_p_d in enumerate(op_ip):
                        if not is_p_d:
                            continue
                        if idx_p < len(op_cg_d) and not op_cg_d[idx_p]:
                            continue
                        if idx_p < len(in_shs_d):
                            p_sh_d = in_shs_d[idx_p]
                            p_numel_d = int(math.prod(int(s) for s in p_sh_d)) if p_sh_d else 1
                        elif idx_p < len(op_bs_d) and float(op_bs_d[idx_p]) > 0.0:
                            p_numel_d = max(1, int(round(float(op_bs_d[idx_p]) / max(b_elem, 1.0))))
                        else:
                            p_numel_d = 1
                        spatial_red_len = max(spatial_red_len, max(1, out_numel_d // max(1, p_numel_d)))
                        sp_c = max(sp_c, p_numel_d)
                        matched_p_red = True
                    if not matched_p_red and len(osh) >= 2:
                        sp_b = int(math.prod(int(s) for s in osh[:-1]))
                        sp_c = max(sp_c, int(osh[-1]))
                        spatial_red_len = max(spatial_red_len, sp_b)
                if nd.attrs.get("kh"):
                    kh_v = int(nd.attrs["kh"])
                    kw_v = int(nd.attrs.get("kw", kh_v))

            if is_conv_spatial:
                n_sp_tiles = max(1, sp_b * math.ceil(sp_h / 32.0) * math.ceil(sp_w / 32.0))
            else:
                n_sp_tiles = 1 if spatial_red_len <= 1024 else max(2, math.ceil(spatial_red_len / 1024.0))

            # Skip scratch round-trip when single tile suffices; add exact stage-2 merge FLOPs when n_sp_tiles > 1!
            param_elems_dw = max(1.0, grad_param_b / max(b_elem, 1.0))
            if n_sp_tiles > 1:
                partial_scratch_b = float(n_sp_tiles) * grad_param_b * (4.0 / max(b_elem, 1.0))
                merge_flops_dw = float(n_sp_tiles - 1) * param_elems_dw
                dw_launches = 2.0
            else:
                partial_scratch_b = 0.0
                merge_flops_dw = 0.0
                dw_launches = 1.0

            remat_w_dw = bwd_recompute_flops.get(dw_kid, 0.0)
            fanin_dw_extra = 0.0 if all_dw_gated_from_dx else fanin_fused_extra_hbm
            fanin_dw_adds = 0.0 if all_dw_gated_from_dx else fanin_add_flops
            fanin_dw_unfused = 0.0 if all_dw_gated_from_dx else fanin_unfused_extra_hbm
            w_dw_base = w_dw_raw + post_fft_w
            w_dw_tot = w_dw_base + remat_w_dw + merge_flops_dw + fanin_dw_adds
            saved_read_dw = bwd_saved_read_bytes.get(dw_kid, 0.0)
            saved_lbls_dw = bwd_saved_input_labels.get(dw_kid, [])
            buf_read_dw = bwd_buf_read_bytes.get(dw_kid, 0.0)
            buf_lbls_dw = bwd_buf_input_labels.get(dw_kid, [])
            cot_read_dw_b = rolled_cot_bytes if all_dw_gated_from_dx else (out_b_tot + rolled_cot_bytes)
            hbm_dw_fused = cot_read_dw_b + saved_read_dw + buf_read_dw + dw_param_read_b + 2.0 * partial_scratch_b + grad_param_b + fanin_dw_extra
            hbm_dw_unfused = out_b_tot + max(seen_in_b, bwd_store_all_read_bytes.get(dw_kid, 0.0)) + buf_read_dw + dw_param_read_b + 2.0 * grad_param_b + fanin_dw_unfused
            f_dw = f_tc if (has_1x1_dw and not is_spatial_dw) else f_alu
            t_dw_u = max((w_dw_base + fanin_dw_adds) / f_dw, hbm_dw_unfused / bw, float(max(1, len(dw_nodes)) + (0 if all_dw_gated_from_dx else fanin_extra_launches)) * tau_g) * 1e6
            t_dw_f = max(w_dw_tot / f_dw, hbm_dw_fused / bw, dw_launches * tau_g) * 1e6

            dw_regs = 64
            dw_threads = 256
            dw_smem_b = float(min(sp_c, 64) * max(1, kh_v * kw_v) * 4 * 4)
            dw_ctas_reg = reg_file_words // max(1, dw_regs * dw_threads)
            dw_ctas_smem = int(smem_limit_b // max(1.0, dw_smem_b)) if dw_smem_b > 0.0 else dw_ctas_reg
            dw_res = min(dw_ctas_reg, dw_ctas_smem)
            dw_infeas = bool(dw_smem_b > smem_limit_b or dw_res <= 0)
            dw_occ = 0.0 if dw_infeas else min(100.0, 100.0 * float(dw_res * (dw_threads // 32)) / max_warps_sm)

            dw_fp_bnd: dict[str, Any] = {
                "status": "unavailable",
                "kind": "spatial_dw_reduce",
                "dtype": safe_dt if safe_dt is not None else str(dtype),
                "accum_dtype": "fp32",
                "reduction_len": spatial_red_len,
                "reduction_strategy": "2_stage_deterministic_tree" if n_sp_tiles > 1 else "single_tile_deterministic",
                "atomic_writers": 1,
                "permutation_invariant": False,
                "reason": "spatial dW = sum(dY * X) requires a bilinear product-then-reduce FP error template",
            }

            dw_op_names = list(dict.fromkeys(_backward_adjoint_op_name(nd, is_dw=True) for nd in dw_nodes))
            if post_fft_nodes:
                fft_cot_ops = [_backward_adjoint_op_name(pfn, is_dw=False) for pfn in reversed(post_fft_nodes)]
                dw_op_names = [*fft_cot_ops, "hermitian_bin_scale", *dw_op_names]
            dw_title = f"2-Stage Spatial dW Reduce ({kid}): " + " + ".join(dw_op_names[:4])
            dw_notes = [
                f"Deterministic spatial reduction across {spatial_red_len} elements "
                f"({n_sp_tiles} tile(s), scratch={_fmt_mb(partial_scratch_b)}, merge_adds={int(merge_flops_dw)} -> final dW): "
                "zero global atomicAdd contention."
            ]
            if post_fft_nodes:
                dw_notes.append(
                    f"Transforms real output cotangent through adjoint {', '.join(_backward_adjoint_op_name(pfn, is_dw=False) for pfn in reversed(post_fft_nodes))} "
                    f"with Hermitian bin weights ({post_fft_descs[0]['hermitian_bin_weights'] if post_fft_descs else 'DC=1, interior=2'}) before conj_mul_dW."
                )
            if dw_needs_param_primal:
                dw_notes.append(f"Reads parameter primal W ({_fmt_mb(dw_param_read_b)}) required by non-linear parameter VJP.")
            if needs_rolled_cotangents:
                dw_notes.append(
                    f"Consumes {rolled_cot_count} {'gated ' if has_trailing_gate_after_conv else ''}per-step convolution cotangent(s) "
                    f"{_fmt_shape(rolled_cot_shape)} from {dx_kid} ({_fmt_mb(rolled_cot_bytes)})."
                )
            elif single_gated_items:
                dw_notes.append(
                    f"Consumes gated post-activation cotangent(s) {', '.join(g_tid for g_tid, _, _, _ in single_gated_items)} "
                    f"from {dx_kid} ({_fmt_mb(rolled_cot_bytes)}) before spatial dW reduction."
                )
            elif dx_kid is not None:
                dw_notes.append(f"Runs off the dX critical path; overlappable with {dx_kid} on a parallel stream.")
            if fanin_items and not all_dw_gated_from_dx:
                for f_tid, f_cnt, _f_ob in fanin_items:
                    dw_notes.append(f"Independently sums {f_cnt} incoming residual branches for d_{f_tid} before dW reduction.")

            if has_trailing_gate_after_conv:
                dw_in_b2 = [
                    f"d_steps_{kid}[0..{rolled_cot_count - 1}] {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)})"
                ]
            elif all_dw_gated_single:
                dw_in_b2 = [f"{g_tid} {_fmt_shape(g_sh)} ({_fmt_mb(g_nb)})" for g_tid, _, g_sh, g_nb in single_gated_items]
            else:
                dw_in_b2 = list(live_cots)
                if needs_rolled_cotangents:
                    dw_in_b2.append(
                        f"d_steps_{kid}[0..{rolled_cot_count - 1}] {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)})"
                    )
                elif single_gated_items:
                    for g_tid, _, g_sh, g_nb in single_gated_items:
                        dw_in_b2.append(f"{g_tid} {_fmt_shape(g_sh)} ({_fmt_mb(g_nb)})")
            if dw_needs_param_primal:
                dw_in_b2.append(f"W ({_fmt_mb(dw_param_read_b)})")
            if saved_lbls_dw:
                dw_in_b2.extend(saved_lbls_dw)
            if buf_lbls_dw:
                dw_in_b2.extend(buf_lbls_dw)

            dw_tile_b2: dict[str, Any] = {
                "reduction_strategy": "2_stage_deterministic_tree",
                "uses_global_atomic_add": False,
                "spatial_tiles": n_sp_tiles,
                "reduction_len": spatial_red_len,
                "merge_flops": int(merge_flops_dw),
                "kH": kh_v,
                "kW": kw_v,
                "C": sp_c,
            }
            if has_fft:
                dw_tile_b2["fft_transforms"] = fft_transforms_bwd
            if post_fft_descs:
                dw_tile_b2["cotangent_transform"] = post_fft_descs
            if needs_rolled_cotangents:
                dw_tile_b2["rolled_cotangent_steps"] = rolled_cot_count
                dw_tile_b2["rolled_cotangent_gated"] = bool(has_trailing_gate_after_conv)
            elif single_gated_items:
                dw_tile_b2["rolled_cotangent_steps"] = 1
                dw_tile_b2["rolled_cotangent_gated"] = True
                dw_tile_b2["gated_dw_cotangent_ids"] = [g_tid for g_tid, _, _, _ in single_gated_items]
            if fanin_items and not all_dw_gated_from_dx:
                dw_tile_b2["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in fanin_items]

            dw_kc = KernelContract(
                kernel_id=dw_kid,
                title=dw_title,
                backend=dw_backend,
                op_ids=[nd.id for nd in dw_nodes],
                op_names=dw_op_names,
                inputs=dw_in_b2,
                outputs=[f"dW ({_fmt_mb(grad_param_b)})"],
                on_the_fly_recompute=bwd_recompute_labels.get(dw_kid, [])[:6],
                tile_config=dw_tile_b2,
                est_smem_kb=round(dw_smem_b / 1024.0, 2),
                smem_limit_kb=float(device.smem_per_sm_kb),
                est_regs_per_thread=dw_regs,
                est_occupancy_pct=round(dw_occ, 1),
                register_spill_risk="high" if dw_regs > int(max_regs_per_thread) else "low",
                infeasible=dw_infeas,
                hbm_bytes_unfused=hbm_dw_unfused,
                hbm_bytes_fused=hbm_dw_fused,
                W_GFLOP=round(w_dw_tot / 1e9, 4),
                T_unfused_us=round(t_dw_u, 3),
                T_fused_us=round(t_dw_f, 3),
                notes=dw_notes,
                fp_error_bound=dw_fp_bnd,
            )
            dw_dict = {
                **asdict(dw_kc),
                "pass_type": "backward",
                "bwd_role": "dw",
                "critical_path": False,
                "overlappable_with": None if any_dw_depends_on_dx else dx_kid,
                "fwd_kernel_id": kid,
            }
            bwd_kernels.append(dw_dict)
            bwd_raw_work[dw_kid] = {
                "w_tc": w_dw_tot if f_dw == f_tc else 0.0,
                "w_alu": 0.0 if f_dw == f_tc else w_dw_tot,
                "w_sfu": 0.0,
                "w_tc_unfused": (w_dw_base + fanin_dw_adds) if f_dw == f_tc else 0.0,
                "w_alu_unfused": 0.0 if f_dw == f_tc else (w_dw_base + fanin_dw_adds),
                "w_sfu_unfused": 0.0,
                "hbm_fused": hbm_dw_fused,
                "hbm_unfused": hbm_dw_unfused,
                "t_fused_us": t_dw_f,
                "t_unfused_us": t_dw_u,
            }
            dw_train_params_by_kid[dw_kid] = dict(seen_train_params_k)
            for prid, pnb in seen_train_params_k.items():
                dw_param_producers.setdefault(prid, []).append((dw_dict, pnb))

            if needs_rolled_cotangents and dx_kid is not None:
                bwd_cut_edges.append(
                    {
                        "src_kernel": dx_kid,
                        "dst_kernel": dw_kid,
                        "tensor_id": f"d_steps_{kid}",
                        "fwd_tensor_id": f"{kid}_rolled_steps",
                        "shape": rolled_cot_shape,
                        "bytes": int(round(rolled_cot_bytes)),
                        "bytes_MB": round(rolled_cot_bytes / 1e6, 4),
                        "l2_resident": bool(l2_b > 0.0 and rolled_cot_bytes <= l2_b * 0.5),
                        "is_skip_bypass": False,
                        "fan_in_count": rolled_cot_count,
                        "grad_accum_fused": False,
                        "saved_hbm_passes": 0,
                        "saved_hbm_MB": 0.0,
                    }
                )
            elif single_gated_items and dx_kid is not None:
                for g_tid, g_ftid, g_sh, g_nb in single_gated_items:
                    bwd_cut_edges.append(
                        {
                            "src_kernel": dx_kid,
                            "dst_kernel": dw_kid,
                            "tensor_id": g_tid,
                            "fwd_tensor_id": g_ftid,
                            "shape": g_sh,
                            "bytes": int(round(g_nb)),
                            "bytes_MB": round(g_nb / 1e6, 4),
                            "l2_resident": bool(l2_b > 0.0 and g_nb <= l2_b * 0.5),
                            "is_skip_bypass": False,
                            "fan_in_count": 1,
                            "grad_accum_fused": False,
                            "saved_hbm_passes": 0,
                            "saved_hbm_MB": 0.0,
                        }
                    )

    # Step 5b: Emit explicit parameter-root gradient join kernels whenever >= 2 dW kernels share a trainable parameter!
    # Accumulate ALL per-root partial outputs without overwriting earlier roots or non-shared parameter gradients!
    shared_p_idx = 0
    shared_prid_set = {prid for prid, pl in dw_param_producers.items() if len(pl) >= 2}
    p_dict_by_kid: dict[str, dict[str, Any]] = {}
    p_shared_part_outs: dict[str, list[str]] = {}
    for prid, prod_list in dw_param_producers.items():
        if len(prod_list) < 2:
            continue
        shared_p_idx += 1
        acc_kid = f"B_grad_accum_P{shared_p_idx}"
        pr_bytes = max(pnb for _, pnb in prod_list)
        n_parts = len(prod_list)
        w_acc = float(n_parts - 1) * max(1.0, pr_bytes / max(b_elem, 1.0))
        hbm_acc = float(n_parts + 1) * pr_bytes
        t_acc_us = max(w_acc / f_alu, hbm_acc / bw, tau_g) * 1e6
        part_in_lbls: list[str] = []
        for idx_p, (p_dict, _pnb) in enumerate(prod_list):
            p_kid_str = str(p_dict["kernel_id"])
            p_dict_by_kid[p_kid_str] = p_dict
            part_name = f"dW_part_P{shared_p_idx}_{idx_p}"
            part_lbl = f"{part_name} ({_fmt_mb(pr_bytes)})"
            part_in_lbls.append(part_lbl)
            p_shared_part_outs.setdefault(p_kid_str, []).append(part_lbl)
            bwd_cut_edges.append(
                {
                    "src_kernel": p_kid_str,
                    "dst_kernel": acc_kid,
                    "tensor_id": part_name,
                    "fwd_tensor_id": f"param_P{shared_p_idx}",
                    "shape": [],
                    "bytes": int(round(pr_bytes)),
                    "bytes_MB": round(pr_bytes / 1e6, 4),
                    "l2_resident": bool(l2_b > 0.0 and pr_bytes <= l2_b * 0.5),
                    "is_skip_bypass": False,
                    "fan_in_count": n_parts,
                    "grad_accum_fused": False,
                    "saved_hbm_passes": 0,
                    "saved_hbm_MB": 0.0,
                }
            )
        acc_kc = KernelContract(
            kernel_id=acc_kid,
            title=f"Shared-Weight Gradient Accumulator (P{shared_p_idx}, {n_parts} uses)",
            backend="triton_grad_accum",
            op_ids=[],
            op_names=["shared_weight_grad_accum"],
            inputs=part_in_lbls,
            outputs=[f"dW_P{shared_p_idx} ({_fmt_mb(pr_bytes)})"],
            on_the_fly_recompute=[],
            tile_config={"n_partials": n_parts, "uses_global_atomic_add": False, "reduction_strategy": "deterministic_partial_sum"},
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=32,
            est_occupancy_pct=100.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=hbm_acc,
            hbm_bytes_fused=hbm_acc,
            W_GFLOP=round(w_acc / 1e9, 4),
            T_unfused_us=round(t_acc_us, 3),
            T_fused_us=round(t_acc_us, 3),
            notes=[f"Deterministically sums {n_parts} partial weight gradients for shared parameter root P{shared_p_idx} ({_fmt_mb(pr_bytes)})."],
            fp_error_bound={"status": "unavailable", "kind": "grad_accum", "dtype": str(dtype), "reduction_len": n_parts},
        )
        bwd_kernels.append(
            {
                **asdict(acc_kc),
                "pass_type": "backward",
                "bwd_role": "grad_accum",
                "critical_path": False,
                "overlappable_with": None,
                "fwd_kernel_id": str(prod_list[0][0]["fwd_kernel_id"]),
            }
        )
        bwd_raw_work[acc_kid] = {
            "w_tc": 0.0,
            "w_alu": w_acc,
            "w_sfu": 0.0,
            "w_tc_unfused": 0.0,
            "w_alu_unfused": w_acc,
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_acc,
            "hbm_unfused": hbm_acc,
            "t_fused_us": t_acc_us,
            "t_unfused_us": t_acc_us,
        }

    # Finalize multi-root shared parameter producer outputs (preserving every partial + any unshared parameter gradient!)
    for p_kid_str, part_outs in p_shared_part_outs.items():
        p_dict = p_dict_by_kid[p_kid_str]
        unshared_b = sum(
            pnb for prid, pnb in dw_train_params_by_kid.get(p_kid_str, {}).items() if prid not in shared_prid_set
        )
        final_outs = list(part_outs)
        if unshared_b > 0.0:
            final_outs.append(f"dW_unshared ({_fmt_mb(unshared_b)})")
        p_dict["outputs"] = final_outs

    # Step 6: Build reverse gradient `bwd_cut_edges` strictly from grad-carrying consumer edges + per-operand FA routing!
    bwd_out_tokens_by_kid: dict[str, set[str]] = {}
    for bk in bwd_kernels:
        toks_bk: set[str] = set()
        for o_s in bk.get("outputs") or ():
            head_o = str(o_s).strip().split()[0]
            toks_bk.add(head_o)
            toks_bk.add(head_o.split("[", 1)[0])
        bwd_out_tokens_by_kid[str(bk["kernel_id"])] = toks_bk

    def _fa_roles_for_parent(dst_idx_fa: int, target_pid: int) -> list[str]:
        fmeta_fa = fwd_meta_list[dst_idx_fa]
        attn_m = fmeta_fa.get("meta") or {}
        src_type = str(attn_m.get("source", ""))
        roles_hit: list[str] = []
        if src_type == "native_sdpa":
            anc_id = attn_m.get("anchor_id")
            anc_nd = by_id.get(int(anc_id)) if anc_id is not None else None
            dst_all_ids = {nd.id for nd in fmeta_fa["knodes"]}

            def _anc_reaches(start_p: int | None) -> bool:
                if start_p is None:
                    return False
                q_r = [int(start_p)]
                seen_r: set[int] = set()
                while q_r:
                    cp = q_r.pop()
                    if cp == target_pid:
                        return True
                    if cp in seen_r:
                        continue
                    seen_r.add(cp)
                    if cp in dst_all_ids and cp in by_id:
                        q_r.extend(by_id[cp].parents)
                return False

            if anc_nd is not None:
                in_ps_a = anc_nd.attrs.get("input_parents") or ()
                if str(attn_m.get("layout", "bhsd")) == "qkvpacked":
                    if len(in_ps_a) >= 1 and _anc_reaches(in_ps_a[0]):
                        return ["q", "k"]
                else:
                    slot_names = ("q", "k", "v", "mask")
                    for s_i, r_nm in enumerate(slot_names):
                        if s_i < len(in_ps_a) and _anc_reaches(in_ps_a[s_i]):
                            roles_hit.append(r_nm)
        else:
            if target_pid in (attn_m.get("q_parent_ids") or ()):
                roles_hit.append("q")
            if target_pid in (attn_m.get("k_parent_ids") or ()):
                roles_hit.append("k")
            if target_pid in (attn_m.get("v_parent_ids") or ()):
                roles_hit.append("v")
            if target_pid in (attn_m.get("mask_parent_ids") or ()):
                roles_hit.append("mask")
        return roles_hit

    seen_bwd_edges: set[tuple[str, str, str]] = set()
    credited_fanin: set[tuple[str, str]] = set()
    for ce in reversed(cut_edges):
        src_f = str(ce["src_kernel"])
        dst_f = str(ce["dst_kernel"])
        tid_f = str(ce["tensor_id"])
        if not (src_f.startswith("K") and dst_f.startswith("K")):
            continue
        try:
            src_idx = int(src_f[1:]) - 1
            dst_idx = int(dst_f[1:]) - 1
        except ValueError:
            continue
        if not (0 <= src_idx < n_fwd and 0 <= dst_idx < n_fwd):
            continue
        # Only emit reverse cotangent edge when `dst_idx` genuinely consumes `pid` on a grad-carrying operand edge!
        if tid_f.startswith("t") and tid_f[1:].isdigit():
            pid_int = int(tid_f[1:])
            if (src_idx, dst_idx, pid_int) not in grad_cut_edge_keys:
                continue
        else:
            pid_int = -1

        # Determine exact backward source kernel(s) that write `d_{tid_f}`!
        bwd_srcs: list[str] = []
        if str(fwd_meta_list[dst_idx]["g_kind"]) == "flash_attention" and dst_idx in fa_operand_prods_of:
            prods_fa = fa_operand_prods_of[dst_idx]
            hit_roles = _fa_roles_for_parent(dst_idx, pid_int) if pid_int >= 0 else []
            for r_nm in hit_roles:
                pk_r = prods_fa.get(r_nm, "")
                if pk_r and pk_r not in bwd_srcs:
                    bwd_srcs.append(pk_r)
            if not bwd_srcs and pid_int < 0:
                term_r = prods_fa.get("terminal", "")
                if term_r:
                    bwd_srcs.append(term_r)
        else:
            cand_src = dx_terminal_kid_of.get(dst_idx) or dx_kid_of.get(dst_idx)
            if cand_src is not None:
                # Verify `cand_src` actually emits `d_{tid_f}`!
                if f"d_{tid_f}" in bwd_out_tokens_by_kid.get(cand_src, set()):
                    bwd_srcs.append(cand_src)

        if not bwd_srcs:
            continue

        fan_in = len(fwd_tensor_consumers.get((src_f, tid_f), (ce,)))
        ob_e = float(ce.get("bytes", float(ce["bytes_MB"]) * 1e6))
        bwd_dsts: list[str] = []
        if prep_kid_of.get(src_idx):
            bwd_dsts.append(str(prep_kid_of[src_idx]))
        if dx_kid_of.get(src_idx):
            bwd_dsts.append(str(dx_kid_of[src_idx]))
        if dw_kid_of.get(src_idx) and src_idx not in dw_rolled_gated_only_fk:
            bwd_dsts.append(str(dw_kid_of[src_idx]))
        primary_fanin_dst = dx_kid_of.get(src_idx) or dw_kid_of.get(src_idx)
        fa_packed_slices = (
            fa_operand_prods_of[dst_idx].get("_packed_edge_slices")
            if (str(fwd_meta_list[dst_idx]["g_kind"]) == "flash_attention" and dst_idx in fa_operand_prods_of)
            else None
        )
        bwd_dict_by_kid_c = {bk["kernel_id"]: bk for bk in bwd_kernels}
        for bwd_src in bwd_srcs:
            if str(fwd_meta_list[dst_idx]["g_kind"]) == "flash_attention" and bwd_src in bwd_dict_by_kid_c:
                tc_src = bwd_dict_by_kid_c[bwd_src].setdefault("tile_config", {})
                em_list = tc_src.setdefault("emitted_cotangent_tids", [])
                if f"d_{tid_f}" not in em_list:
                    em_list.append(f"d_{tid_f}")
            slice_info = (
                fa_packed_slices.get(bwd_src)
                if (isinstance(fa_packed_slices, dict) and len(bwd_srcs) >= 2)
                else None
            )
            edge_b = float(slice_info["bytes"]) if isinstance(slice_info, dict) else ob_e
            edge_sh = list(slice_info["shape"]) if isinstance(slice_info, dict) else list(ce["shape"])
            edge_l2 = bool(l2_b > 0.0 and edge_b <= l2_b * 0.5) if isinstance(slice_info, dict) else bool(ce["l2_resident"])
            for bwd_dst in bwd_dsts:
                ek = (bwd_src, bwd_dst, f"d_{tid_f}")
                if ek in seen_bwd_edges:
                    continue
                seen_bwd_edges.add(ek)
                # Credit fan-in HBM savings strictly ONCE per (bwd_dst, fwd_tensor_id)!
                want_accum_credit = bool(
                    fan_in >= 2
                    and bwd_dst == primary_fanin_dst
                    and (bwd_dst, tid_f) not in credited_fanin
                )
                if want_accum_credit:
                    credited_fanin.add((bwd_dst, tid_f))
                edge_rec: dict[str, Any] = {
                    "src_kernel": bwd_src,
                    "dst_kernel": bwd_dst,
                    "tensor_id": f"d_{tid_f}",
                    "fwd_tensor_id": tid_f,
                    "shape": edge_sh,
                    "bytes": int(round(edge_b)),
                    "bytes_MB": round(edge_b / 1e6, 4),
                    "l2_resident": edge_l2,
                    "is_skip_bypass": bool(ce["is_skip_bypass"]),
                    "fan_in_count": int(fan_in),
                    "grad_accum_fused": want_accum_credit,
                    "saved_hbm_passes": int(2 * (fan_in - 1)) if want_accum_credit else 0,
                    "saved_hbm_MB": round((2.0 * (fan_in - 1) * ob_e) / 1e6, 4) if want_accum_credit else 0.0,
                }
                if isinstance(slice_info, dict):
                    edge_rec["packed_slice"] = str(slice_info["slice"])
                bwd_cut_edges.append(edge_rec)

    # Strip private helper fields from saved_activations
    saved_activations: list[dict[str, Any]] = [
        {
            "tensor_id": e["tensor_id"],
            "producer_kernel": e["producer_kernel"],
            "consumer_bwd_kernels": e["consumer_bwd_kernels"],
            "shape": e["shape"],
            "bytes": int(e["bytes"]),
            "decision": e["decision"],
            "hbm_saved_vs_store_all_bytes": int(e["hbm_saved_vs_store_all_bytes"]),
            "extra_recompute_gflop": float(e["extra_recompute_gflop"]),
            "reason": e["reason"],
        }
        for e in planned_entries
    ]

    # Step 7: Strict joint graph validation & Kahn acyclicity check over full Fwd+Bwd graph
    fwd_dicts = [asdict(c) for c in contracts]
    all_acyclic = _verify_joint_graph_acyclic(fwd_dicts, bwd_kernels, cut_edges, saved_activations, bwd_cut_edges)

    # Step 8: Aggregate strictly finite `training_step_summary` using UNROUNDED per-resource totals & DAG precedence!
    bwd_hbm_unfused_b = float(sum(bwd_raw_work.get(bk["kernel_id"], {}).get("hbm_unfused", float(bk["hbm_bytes_unfused"])) for bk in bwd_kernels))
    bwd_hbm_fused_b = float(sum(bwd_raw_work.get(bk["kernel_id"], {}).get("hbm_fused", float(bk["hbm_bytes_fused"])) for bk in bwd_kernels))
    tot_step_hbm_u = tot_hbm_before + bwd_hbm_unfused_b
    tot_step_hbm_f = tot_hbm_after + bwd_hbm_fused_b
    tot_hbm_red_x = round(tot_step_hbm_u / tot_step_hbm_f, 2) if (len(contracts) > 0 and tot_step_hbm_f > 0.0) else 0.0

    store_all_bytes = float(sum(sa["bytes"] for sa in saved_activations))
    planned_act_bytes = float(sum(sa["bytes"] for sa in saved_activations if sa["decision"] != "recompute_in_bwd"))
    act_saved_bytes = max(0.0, store_all_bytes - planned_act_bytes)
    recompute_extra_gf = float(sum(float(sa["extra_recompute_gflop"]) for sa in saved_activations))

    t_bwd_dx_crit_us = float(sum(bwd_raw_work.get(bk["kernel_id"], {}).get("t_fused_us", float(bk["T_fused_us"])) for bk in bwd_kernels if bk["critical_path"]))
    t_bwd_dw_par_us = float(sum(bwd_raw_work.get(bk["kernel_id"], {}).get("t_fused_us", float(bk["T_fused_us"])) for bk in bwd_kernels if not bk["critical_path"]))
    t_bwd_serial_us = t_bwd_dx_crit_us + t_bwd_dw_par_us

    # Exact Kahn earliest-finish DAG critical path over `bwd_cut_edges` + unrounded shared-HW resource floor
    def _dag_overlap_us(dur_by_kid: dict[str, float], w_tc_s: float, w_alu_s: float, w_sfu_s: float, hbm_s: float) -> float:
        b_ids_s = [str(bk["kernel_id"]) for bk in bwd_kernels]
        if not b_ids_s:
            return 0.0
        b_set_s = set(b_ids_s)
        preds_m: dict[str, list[str]] = {k: [] for k in b_ids_s}
        succs_m: dict[str, list[str]] = {k: [] for k in b_ids_s}
        indeg_m: dict[str, int] = {k: 0 for k in b_ids_s}
        for be in bwd_cut_edges:
            u = str(be["src_kernel"])
            v = str(be["dst_kernel"])
            if u in b_set_s and v in b_set_s and u != v and v not in succs_m[u]:
                succs_m[u].append(v)
                preds_m[v].append(u)
                indeg_m[v] += 1
        ef_m: dict[str, float] = {}
        q_m = [k for k in b_ids_s if indeg_m[k] == 0]
        while q_m:
            u = q_m.pop()
            start_u = max((ef_m[p] for p in preds_m[u]), default=0.0)
            ef_m[u] = start_u + dur_by_kid.get(u, 0.0)
            for v in succs_m[u]:
                indeg_m[v] -= 1
                if indeg_m[v] == 0:
                    q_m.append(v)
        dag_crit = max(ef_m.values(), default=0.0)
        # Also honor critical_path serial chain floor (all dX critical-path kernels execute sequentially)
        crit_chain_sum = sum(dur_by_kid.get(str(bk["kernel_id"]), 0.0) for bk in bwd_kernels if bk["critical_path"])
        shared_hw = max(
            w_tc_s / f_tc,
            w_alu_s / f_alu,
            w_sfu_s / f_sfu,
            hbm_s / bw,
        ) * 1e6
        return max(dag_crit, crit_chain_sum, shared_hw)

    fused_dur_map = {
        str(bk["kernel_id"]): bwd_raw_work.get(str(bk["kernel_id"]), {}).get("t_fused_us", float(bk["T_fused_us"]))
        for bk in bwd_kernels
    }
    unfused_dur_map = {
        str(bk["kernel_id"]): bwd_raw_work.get(str(bk["kernel_id"]), {}).get("t_unfused_us", float(bk["T_unfused_us"]))
        for bk in bwd_kernels
    }
    tot_w_tc_bwd = float(sum(bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_tc", 0.0) for bk in bwd_kernels))
    tot_w_alu_bwd = float(sum(bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_alu", 0.0) for bk in bwd_kernels))
    tot_w_sfu_bwd = float(sum(bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_sfu", 0.0) for bk in bwd_kernels))
    tot_w_tc_bwd_u = float(sum(bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_tc_unfused", bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_tc", 0.0)) for bk in bwd_kernels))
    tot_w_alu_bwd_u = float(sum(bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_alu_unfused", bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_alu", 0.0)) for bk in bwd_kernels))
    tot_w_sfu_bwd_u = float(sum(bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_sfu_unfused", bwd_raw_work.get(str(bk["kernel_id"]), {}).get("w_sfu", 0.0)) for bk in bwd_kernels))

    n_bwd_dx = sum(1 for bk in bwd_kernels if bk["critical_path"])
    n_bwd_dw = sum(1 for bk in bwd_kernels if bk["bwd_role"] == "dw")

    if n_bwd_dw > 0:
        t_bwd_overlapped_us = _dag_overlap_us(fused_dur_map, tot_w_tc_bwd, tot_w_alu_bwd, tot_w_sfu_bwd, bwd_hbm_fused_b)
        # Apples-to-apples baseline: apply the same overlap scheduling model using UN-REMAT unfused work!
        t_bwd_unfused_us = _dag_overlap_us(unfused_dur_map, tot_w_tc_bwd_u, tot_w_alu_bwd_u, tot_w_sfu_bwd_u, bwd_hbm_unfused_b)
    else:
        t_bwd_overlapped_us = t_bwd_serial_us
        t_bwd_unfused_us = float(sum(unfused_dur_map.values()))

    t_step_unfused_us = tot_t_before + t_bwd_unfused_us
    t_step_fused_us = tot_t_after + t_bwd_overlapped_us
    any_infeas = (
        (not all_acyclic)
        or any(c.infeasible for c in contracts)
        or any(bool(bk["infeasible"]) for bk in bwd_kernels)
    )
    if any_infeas or len(contracts) == 0 or t_step_fused_us <= 0.0:
        est_step_speedup_x = 0.0
    else:
        est_step_speedup_x = round(t_step_unfused_us / t_step_fused_us, 2)

    training_step_summary: dict[str, Any] = {
        "fwd_hbm_unfused_mb": round(tot_hbm_before / 1e6, 3),
        "fwd_hbm_fused_mb": round(tot_hbm_after / 1e6, 3),
        "bwd_hbm_unfused_mb": round(bwd_hbm_unfused_b / 1e6, 3),
        "bwd_hbm_fused_mb": round(bwd_hbm_fused_b / 1e6, 3),
        "total_hbm_unfused_mb": round(tot_step_hbm_u / 1e6, 3),
        "total_hbm_fused_mb": round(tot_step_hbm_f / 1e6, 3),
        "total_hbm_reduction_x": tot_hbm_red_x,
        "saved_activations_store_all_mb": round(store_all_bytes / 1e6, 4),
        "saved_activations_planned_mb": round(planned_act_bytes / 1e6, 4),
        "activation_memory_saved_mb": round(act_saved_bytes / 1e6, 4),
        "recompute_extra_gflop": round(recompute_extra_gf, 4),
        "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
        "memory_budget_exceeded": bool(memory_budget_exceeded),
        "t_fwd_fused_us": round(tot_t_after, 2),
        "t_bwd_dx_critical_us": round(t_bwd_dx_crit_us, 2),
        "t_bwd_dw_parallel_us": round(t_bwd_dw_par_us, 2),
        "t_bwd_fused_serial_us": round(t_bwd_serial_us, 2),
        "t_bwd_fused_overlapped_us": round(t_bwd_overlapped_us, 2),
        "t_step_unfused_us": round(t_step_unfused_us, 2),
        "t_step_fused_us": round(t_step_fused_us, 2),
        "est_step_speedup_x": est_step_speedup_x,
        "n_fwd_kernels": len(contracts),
        "n_bwd_kernels": len(bwd_kernels),
        "n_bwd_dx_kernels": n_bwd_dx,
        "n_bwd_dw_kernels": n_bwd_dw,
        "all_kernels_acyclic": bool(all_acyclic),
        "input_grad_policy": str(input_grad_policy),
    }
    return bwd_kernels, bwd_cut_edges, saved_activations, training_step_summary


def plan_fusion_blueprint(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    dtype: str = "bf16",
    eval_mode: bool = True,
    max_regs_per_thread: int = 128,
    max_halo_overhead_pct: float = 120.0,
    max_halo_radius: int | None = None,
    include_backward: bool = False,
    recompute_policy: str = "auto",
    memory_budget_mb: float | None = None,
    emit_tensorlean: bool = False,
    input_requires_grad: bool | Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Generate a zero-GPU Roofline-guided Multi-Kernel Fusion Blueprint (Mermaid + SM Contracts + D2K Prompt).

    Handles:
      - Unfused & native Attention -> Online-Softmax FlashAttention / FlashDecoding (Split-KV + LSE Reduce + GQA)
      - 2D Spatial Stencil & Weight-Shared Recurrent Chains -> SRAM 2D-Tile + Longest-Path Halo + Register Guard
      - Global Barriers (2D FFT / Pool / Spatial Reduction / Norm) + Acyclic Min-Cut Edges +
        Consumer-Fused Upsampling (`Bilinear Up` pulled into downstream kernel)
      - Pure deterministic eval-mode static weight subgraphs -> `eval_cached_subgraphs` (with per-step read accounting)
      - Inference-time local `on-the-fly` recomputation
      - Optional Joint Forward + Backward Blueprint & Checkmate Rematerialization Planning (`include_backward=True`)
    """
    if isinstance(gpu, str):
        try:
            device, _ = parse_device_spec(gpu)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
    elif gpu is None:
        device = GPU_PRESETS["rtx5090_measured"]
    elif isinstance(gpu, GPU):
        device = gpu
    else:
        raise ValueError(f"gpu must be a GPU preset name, GPU instance, or None; got {type(gpu).__name__}")

    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(
            f"recompute_policy must be one of ('auto', 'store_all', 'recompute_cheap'), got {recompute_policy!r}"
        )
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
    if not isinstance(emit_tensorlean, bool):
        raise ValueError(f"emit_tensorlean must be a bool, got {emit_tensorlean!r}")
    if input_requires_grad is not None:
        if isinstance(input_requires_grad, (tuple, list)):
            if not all(isinstance(v, bool) for v in input_requires_grad):
                raise ValueError(f"input_requires_grad sequence elements must be bool, got {input_requires_grad!r}")
        elif not isinstance(input_requires_grad, bool):
            raise ValueError(f"input_requires_grad must be a bool, sequence of bool, or None; got {input_requires_grad!r}")

    b_elem, f_tc, f_alu, _f_sfu, bw, tau_g, _tau_e, l2_b, _smem_kb = _validate_device_and_params(
        device, dtype, max_regs_per_thread, max_halo_overhead_pct, max_halo_radius
    )

    if include_backward:
        phase = "train_fwd_bwd" if (not eval_mode) else "eval_mode_fwd_bwd"
    else:
        phase = "forward_eval" if eval_mode else "forward_train"

    resolved_in_rg: bool | Sequence[bool] = (
        (True if include_backward else (not eval_mode)) if input_requires_grad is None else input_requires_grad
    )
    dag: ComputeDAG = dag_from_torch_module(
        model,
        example_input,
        dtype=dtype,
        gpu=device,
        input_requires_grad=resolved_in_rg,
        eval_mode=bool(eval_mode),
        enable_grad=(True if include_backward else None),
    )

    # Abort cleanly on any trace error — never return partial kernels or fake speedups!
    trace_err = dag.notes.get("trace_error")
    if trace_err:
        err_str = str(trace_err)
        safe_err = _sanitize_mermaid_label(err_str[:160])
        mermaid_err = f'flowchart LR\n    ERR["Trace Error: {safe_err}"]'
        d2k_err = (
            "### L1: Trace Failed (Blueprint Aborted)\n"
            f"- Model: `{dag.name}` on `{device.name}` (`{dtype}`, eval_mode={bool(eval_mode)})\n"
            "- Status: `trace_error` — partitioning aborted; no kernel contracts or speedup estimates emitted.\n"
            f"- Error: `{err_str}`\n\n"
            "### L2: Kernel Partition & SM Resource Contracts\n"
            "- None (resolve the tracing error above before synthesizing kernels).\n\n"
            "### L3: Low-Level Guardrails & Verification Gate\n"
            "- Fix input shapes, dtypes, or unsupported ops so meta/FakeTensor tracing succeeds.\n"
        )
        err_bp = _ensure_all_finite(
            {
                "status": "trace_error",
                "phase": phase,
                "model": dag.name,
                "device": device.name,
                "dtype": dtype,
                "eval_mode": bool(eval_mode),
                "n_ops_unfused": 0,
                "n_kernels_fused": 0,
                "n_flash_attention_kernels": 0,
                "n_sram_2d_tile_kernels": 0,
                "n_l2_resident_cut_edges": 0,
                "HBM_unfused_MB": 0.0,
                "HBM_fused_MB": 0.0,
                "HBM_reduction_x": 0.0,
                "T_unfused_est_us": 0.0,
                "T_fused_est_us": 0.0,
                "est_speedup_x": 0.0,
                "eval_cached_subgraphs": [],
                "warnings": [f"Trace error: {err_str}"],
                "trace_error": err_str,
                "kernels": [],
                "cut_edges": [],
                "backward_kernels": [],
                "bwd_cut_edges": [],
                "saved_activations": [],
                "training_step_summary": None,
                "mermaid": mermaid_err,
                "d2k_agent_prompt": d2k_err,
                "tensorlean_spec": None,
            }
        )
        if emit_tensorlean:
            from .ptx_verify import emit_tensorlean_spec

            err_bp["tensorlean_spec"] = emit_tensorlean_spec(err_bp)
        return err_bp

    nodes = list(dag.nodes)
    by_id = {n.id: n for n in nodes}
    roles: dict[int, tuple[str, int]] = {n.id: _node_role(n) for n in nodes}
    output_node_ids: set[int] = set(dag.notes.get("output_node_ids") or ())
    mutated_external_node_ids: set[int] = set(dag.notes.get("mutated_external_node_ids") or ())
    warnings_list: list[str] = list(dag.notes.get("warnings") or ())

    # 1. Pure deterministic eval-invariant static weight subgraph hoisting
    #    When include_backward=True, NEVER hoist any node touching/depending on a trainable parameter!
    eval_inv_ids = (
        _detect_eval_invariant_nodes(nodes, exclude_trainable_params=bool(include_backward))
        if eval_mode
        else set()
    )
    active_nodes = [n for n in nodes if n.id not in eval_inv_ids]
    active_by_id = {n.id: n for n in active_nodes}

    # Build convexity checker on active DAG
    is_convex = _make_convexity_checker(active_nodes)

    # Precompute use counts on active nodes
    active_use_cnt: dict[int, int] = {n.id: 0 for n in active_nodes}
    for n in active_nodes:
        for p in n.parents:
            if p in active_use_cnt:
                active_use_cnt[p] += 1

    # 2. Detect unfused manual Attention subgraphs -> FlashAttention / FlashDecoding
    manual_attns = _detect_manual_attention_groups(
        active_nodes, b_elem, output_node_ids, is_convex, by_id
    )
    attn_node_to_group: dict[int, dict[str, Any]] = {}
    for ag in manual_attns:
        for oid in ag["op_ids"]:
            attn_node_to_group[oid] = ag

    # 3. Partition remaining nodes with convexity & quotient-acyclicity guards
    raw_groups: list[tuple[str, list[OpNode], dict[str, Any] | None]] = []
    emitted_attn_anchors: set[int] = set()

    cur_kind = ""
    cur_nodes: list[OpNode] = []

    def _flush() -> None:
        nonlocal cur_kind, cur_nodes
        if cur_nodes:
            raw_groups.append((cur_kind, cur_nodes, None))
            cur_kind = ""
            cur_nodes = []

    def _can_merge_into_group(target_idx: int, extra_nodes: list[OpNode]) -> bool:
        existing_nodes = raw_groups[target_idx][1]
        cand_ids = [x.id for x in existing_nodes] + [x.id for x in extra_nodes]
        if not is_convex(cand_ids):
            return False
        trial_groups = list(raw_groups)
        gk, gns, gm = trial_groups[target_idx]
        trial_groups[target_idx] = (gk, [*gns, *extra_nodes], gm)
        if cur_nodes:
            trial_groups.append((cur_kind, cur_nodes, None))
        return _quotient_toposort(trial_groups, active_nodes) is not None

    def _can_append_cur(extra_node: OpNode) -> bool:
        if not cur_nodes:
            return True
        cand_ids = [x.id for x in cur_nodes] + [extra_node.id]
        if not is_convex(cand_ids):
            return False
        trial_groups = [*raw_groups, (cur_kind, [*cur_nodes, extra_node], None)]
        return _quotient_toposort(trial_groups, active_nodes) is not None

    for n in active_nodes:
        # Handle manual unfused attention cluster (verified convex & quotient-acyclic!)
        if n.id in attn_node_to_group:
            ag = attn_node_to_group[n.id]
            if ag["anchor_id"] not in emitted_attn_anchors:
                _flush()
                cand_nodes_attn = [by_id[i] for i in ag["op_ids"]]
                trial = [*raw_groups, ("flash_attention", cand_nodes_attn, ag)]
                if _quotient_toposort(trial, active_nodes) is not None:
                    emitted_attn_anchors.add(ag["anchor_id"])
                    raw_groups.append(("flash_attention", cand_nodes_attn, ag))
                else:
                    # Reject this manual attention cluster if interacting with existing groups would form a cycle
                    for oid in ag["op_ids"]:
                        attn_node_to_group.pop(oid, None)
                    # Fall through to partition `n` ordinarily
                    role, r_rad = roles[n.id]
                    raw_groups.append(("cublas" if role == "gemm_cublas" else "triton_fused", [n], None))
            continue

        role, r_rad = roles[n.id]

        # Native SDPA -> FlashAttention / FlashDecoding contract (including GQA repeat_interleave / HF expand+reshape!)
        if role == "sdpa_native":
            _flush()
            h_q_v = int(n.attrs.get("h_q", 1))
            h_kv_v = int(n.attrs.get("h_kv", h_q_v))
            h_k_v = int(n.attrs.get("h_k", h_kv_v))
            h_v_v = int(n.attrs.get("h_v", h_kv_v))
            batch_v = int(n.attrs.get("batch", 1))
            b_heads_v = int(n.attrs.get("b_heads", 1))
            kv_tot_v = int(n.attrs.get("kv_heads_total", batch_v * h_kv_v if h_kv_v > 0 else b_heads_v))
            k_tot_v = int(n.attrs.get("k_heads_total", kv_tot_v))
            v_tot_v = int(n.attrs.get("v_heads_total", kv_tot_v))
            gqa_parent_ids: list[int] = []
            cand_inf_h_kv: int | None = None

            # Provenance from autodiff_bounds (expand+clone / repeat_interleave / verified MQA repeat)
            inf_h_kv = n.attrs.get("inferred_h_kv")
            raw_exp_ids = list(n.attrs.get("gqa_expand_node_ids") or ())
            if inf_h_kv is not None and 0 < int(inf_h_kv) < h_q_v and (h_q_v % int(inf_h_kv) == 0):
                cand_inf_h_kv = int(inf_h_kv)
                for pid in raw_exp_ids:
                    if (
                        pid in active_by_id
                        and pid not in output_node_ids
                        and active_use_cnt.get(pid, 0) == 1
                        and pid not in gqa_parent_ids
                    ):
                        gqa_parent_ids.append(pid)

            # Direct repeat_interleave fallback (strictly requires BOTH K and V to agree; NEVER fold arbitrary index_select or repeat!)
            if cand_inf_h_kv is None:
                in_ps = n.attrs.get("input_parents") or ()
                k_pid = in_ps[1] if len(in_ps) > 1 else None
                v_pid = in_ps[2] if len(in_ps) > 2 else None
                kpnd = active_by_id.get(k_pid) if k_pid is not None else None
                vpnd = active_by_id.get(v_pid) if v_pid is not None else None
                if (
                    kpnd is not None
                    and vpnd is not None
                    and "repeat_interleave" in kpnd.name
                    and "repeat_interleave" in vpnd.name
                ):
                    kp_in = kpnd.attrs.get("in_shapes", ())
                    vp_in = vpnd.attrs.get("in_shapes", ())
                    if (
                        kp_in
                        and vp_in
                        and len(kp_in[0]) >= 4
                        and len(vp_in[0]) >= 4
                        and int(kp_in[0][-3]) == int(vp_in[0][-3])
                        and 0 < int(kp_in[0][-3]) < h_q_v
                        and (h_q_v % int(kp_in[0][-3]) == 0)
                    ):
                        cand_inf_h_kv = int(kp_in[0][-3])
                        for pid_g in (k_pid, v_pid):
                            if (
                                pid_g is not None
                                and pid_g not in output_node_ids
                                and active_use_cnt.get(pid_g, 0) == 1
                                and pid_g not in gqa_parent_ids
                            ):
                                gqa_parent_ids.append(pid_g)

            # Absorb standalone GQA expand groups only when convexity + acyclicity hold
            absorbed_gqa: list[int] = []
            if gqa_parent_ids:
                cand_ids = [n.id, *gqa_parent_ids]
                if is_convex(cand_ids):
                    trial_groups = [
                        (gk, [x for x in gns if x.id not in gqa_parent_ids], gm)
                        for gk, gns, gm in raw_groups
                        if any(x.id not in gqa_parent_ids for x in gns)
                    ]
                    trial_groups.append(("flash_attention", [n, *(by_id[p] for p in gqa_parent_ids)], None))
                    if _quotient_toposort(trial_groups, active_nodes) is not None:
                        raw_groups = [
                            (gk, [x for x in gns if x.id not in gqa_parent_ids], gm)
                            for gk, gns, gm in raw_groups
                            if any(x.id not in gqa_parent_ids for x in gns)
                        ]
                        absorbed_gqa = list(gqa_parent_ids)

            layout_nat = str(n.attrs.get("layout", "bhsd"))
            k_sh_nat = n.attrs.get("k_shape")
            v_sh_nat = n.attrs.get("v_shape")
            # Reconstruct pre-expand K/V shapes & head counts whenever GQA expansion is absorbed (or zero-copy)
            if cand_inf_h_kv is not None and (absorbed_gqa or not raw_exp_ids):
                h_kv_v = min(h_kv_v, cand_inf_h_kv)
                h_k_v = h_kv_v
                h_v_v = h_kv_v
                kv_tot_v = batch_v * h_kv_v if batch_v > 0 else h_kv_v
                k_tot_v = kv_tot_v
                v_tot_v = kv_tot_v
                head_ax = -2 if layout_nat == "bshd" else -3
                if k_sh_nat and len(k_sh_nat) >= abs(head_ax):
                    kl = list(k_sh_nat)
                    kl[head_ax] = h_kv_v
                    k_sh_nat = tuple(kl)
                if v_sh_nat and len(v_sh_nat) >= abs(head_ax):
                    vl = list(v_sh_nat)
                    vl[head_ax] = h_kv_v
                    v_sh_nat = tuple(vl)

            d_qk_v = int(n.attrs.get("d_qk", n.attrs.get("d_head", 64)))
            d_v_v = int(n.attrs.get("d_v", d_qk_v))
            ag_nat = {
                "op_ids": [n.id, *absorbed_gqa],
                "anchor_id": n.id,
                "batch": batch_v,
                "b_heads": b_heads_v,
                "kv_heads_total": kv_tot_v,
                "k_heads_total": k_tot_v,
                "v_heads_total": v_tot_v,
                "h_q": h_q_v,
                "h_k": h_k_v,
                "h_v": h_v_v,
                "h_kv": h_kv_v,
                "n_q": int(n.attrs.get("n_q", 0)),
                "n_kv": int(n.attrs.get("n_kv", 0)),
                "d_qk": d_qk_v,
                "d_v": d_v_v,
                "is_causal": bool(n.attrs.get("is_causal", False)),
                "causal_alignment": str(n.attrs.get("causal_alignment", "top_left")),
                "window_size": n.attrs.get("window_size", (-1, -1)),
                "has_window_mask": bool(n.attrs.get("has_window_mask", False)),
                "has_bias": False,
                "has_attn_mask": bool(n.attrs.get("has_attn_mask", False)),
                "attn_mask_bytes": float(n.attrs.get("attn_mask_bytes", 0.0)),
                "attn_mask_is_float": bool(n.attrs.get("attn_mask_is_float", False)),
                "attn_mask_is_bool": bool(n.attrs.get("attn_mask_is_bool", False)),
                "attn_mask_carries_grad": bool(n.attrs.get("attn_mask_carries_grad", False)),
                "attn_mask_shape": n.attrs.get("attn_mask_shape", ()),
                "q_carries_grad": bool(n.attrs.get("q_carries_grad", True)),
                "k_carries_grad": bool(n.attrs.get("k_carries_grad", True)),
                "v_carries_grad": bool(n.attrs.get("v_carries_grad", True)),
                "has_softcap": bool(n.attrs.get("has_softcap", False)),
                "softcap": n.attrs.get("softcap", None),
                "dropout_p": float(n.attrs.get("dropout_p", 0.0)),
                "scale": n.attrs.get("scale", None),
                "layout": layout_nat,
                "q_shape": n.attrs.get("q_shape"),
                "k_shape": k_sh_nat,
                "v_shape": v_sh_nat,
                "out_shape": n.attrs.get("out_shape"),
                "absorbed_gqa": bool(absorbed_gqa or (cand_inf_h_kv is not None and not raw_exp_ids)),
                "eliminated_hbm_bytes": sum(float(by_id[p].Q_fwd) for p in absorbed_gqa),
                "source": "native_sdpa",
            }
            raw_groups.append(("flash_attention", [n, *(by_id[p] for p in absorbed_gqa)], ag_nat))
            continue

        # Heavy cuBLAS 1x1 / Linear / Dense Conv / ConvTranspose anchor
        if role == "gemm_cublas":
            # Keep coarse-grid 1x1 projection (`W_post_acc`) inside a global FFT kernel if output is small (<= 4 MB)
            if (
                cur_kind == "triton_global_fft"
                and n.attrs.get("is_pointwise_1x1", False)
                and float(n.attrs.get("out_bytes", 1e9)) <= max(4e6, l2_b * 0.1)
                and _can_append_cur(n)
            ):
                cur_nodes.append(n)
                _flush()  # Cut right after coarse projection -> Min-Cut edge
                continue
            _flush()
            # Merge consecutive compatible sibling GEMMs sharing the EXACT same input view signature
            if (
                raw_groups
                and raw_groups[-1][0] == "cublas"
                and _compatible_cublas_siblings(raw_groups[-1][1][0], n)
                and all(p not in {x.id for x in raw_groups[-1][1]} for p in n.parents)
                and _can_merge_into_group(len(raw_groups) - 1, [n])
            ):
                raw_groups[-1][1].append(n)
                continue
            raw_groups.append(("cublas", [n], None))
            continue

        # Absorb trailing layout-copy (`clone`/`contiguous`/`to`) after FlashAttention ONLY when parent does NOT escape
        # (not a model output, single active use, not an in-place external write) and keep metadata `op_ids` synchronized!
        if (
            n.name in ("clone", "contiguous", "to", "_to_copy")
            and raw_groups
            and raw_groups[-1][0] == "flash_attention"
            and n.parents
            and n.id not in mutated_external_node_ids
            and all(
                p in {x.id for x in raw_groups[-1][1]}
                and p not in output_node_ids
                and active_use_cnt.get(p, 0) == 1
                for p in n.parents
            )
            and _can_merge_into_group(len(raw_groups) - 1, [n])
        ):
            raw_groups[-1][1].append(n)
            if raw_groups[-1][2] is not None:
                raw_groups[-1][2]["op_ids"] = [x.id for x in raw_groups[-1][1]]
            continue

        # Downsample pool starts the coarse-grid / FFT block so the high-res input enters once
        if role == "downsample_pool":
            _flush()
            cur_kind = "triton_global_fft"
            cur_nodes = [n]
            continue

        # Global barrier (FFT vs global reduction / BatchNorm / GroupNorm / spatial softmax / host sync)
        if role == "global_barrier":
            is_fft = _is_fft_op(n)
            small_fft = is_fft and float(n.attrs.get("out_bytes", 0.0)) <= max(4e6, l2_b * 0.1)
            if (
                small_fft
                and cur_kind == "triton_global_fft"
                and _can_append_cur(n)
            ):
                cur_nodes.append(n)
            else:
                _flush()
                if is_fft:
                    cur_kind = "triton_global_fft"
                    cur_nodes = [n]
                    if not small_fft:
                        _flush()
                else:
                    # Non-FFT global reduction / BatchNorm / GroupNorm / host sync: isolated barrier kernel!
                    raw_groups.append(("triton_global_barrier", [n], None))
            continue

        # Resample-up (Bilinear Up): hard cut BEFORE it, then pull `resample_up` INTO downstream consumer kernel
        if role == "resample_up":
            _flush()
            cur_kind = "triton_sram_2d_tile"
            cur_nodes = [n]
            continue

        # Coarse-scale pointwise right after FFT stays inside FFT kernel until upsample or large tensor
        if cur_kind == "triton_global_fft":
            out_b = float(n.attrs.get("out_bytes", 0.0))
            if out_b <= max(4e6, l2_b * 0.1) and role in ("pointwise", "norm") and _can_append_cur(n):
                cur_nodes.append(n)
                continue
            _flush()

        cand_nodes = [*cur_nodes, n]
        tile_check = _solve_2d_sram_tile(cand_nodes, roles, device, b_elem, max_regs_per_thread=max_regs_per_thread)
        exceeds_budget = (
            len(cur_nodes) > 0
            and (
                tile_check["infeasible"]
                or tile_check["est_smem_kb"] > float(device.smem_per_sm_kb) * 0.90
                or tile_check["est_regs_per_thread"] > int(max_regs_per_thread)
                or tile_check["halo_compute_overhead_pct"] > float(max_halo_overhead_pct)
                or (max_halo_radius is not None and tile_check["halo_radius"] > int(max_halo_radius))
                or (not _can_append_cur(n))
            )
        )
        # Separate initial large-kernel DWConv (e.g. 7x7 r=3) from subsequent multi-step 3x3 recurrent tile
        cur_has_big_stencil = any(roles[x.id][1] >= 3 for x in cur_nodes)
        if cur_has_big_stencil and role == "spatial_stencil" and r_rad >= 1 and len(cur_nodes) >= 2:
            exceeds_budget = True

        if exceeds_budget:
            _flush()
            cur_kind = "triton_sram_2d_tile" if role in ("spatial_stencil", "resample_up") else "triton_fused"
            cur_nodes = [n]
        else:
            if not cur_nodes:
                cur_kind = "triton_sram_2d_tile" if role in ("spatial_stencil", "resample_up") else "triton_fused"
            elif role in ("spatial_stencil", "resample_up"):
                cur_kind = "triton_sram_2d_tile"
            cur_nodes.append(n)

    _flush()

    # 4. Topologically sort emitted groups & guarantee strict quotient-DAG acyclicity!
    topo_order = _quotient_toposort(raw_groups, active_nodes)
    if topo_order is None:
        # Defensive fallback: split all non-singleton groups into singletons and re-sort
        warnings_list.append("Contracted graph cycle detected during fallback; split into acyclic single-op kernels.")
        raw_groups = [
            (
                "cublas" if roles[nd.id][0] == "gemm_cublas" else (
                    "triton_global_barrier" if roles[nd.id][0] == "global_barrier" else (
                        "triton_sram_2d_tile" if roles[nd.id][0] in ("spatial_stencil", "resample_up") else "triton_fused"
                    )
                ),
                [nd],
                None,
            )
            for nd in active_nodes
        ]
        topo_order = _quotient_toposort(raw_groups, active_nodes)
        assert topo_order is not None, "Original traced DAG must be acyclic"
    raw_groups = [raw_groups[i] for i in topo_order]

    # Map each active node to its final contract index (accounting for 2-kernel FlashDecoding expansion!)
    # First solve each raw_group to know exact contracts & contract-index mapping.
    # Notice: for a 2-kernel FlashDecoding group, incoming edges go to K_attn (first kernel),
    # and outgoing edges to downstream consumers leave from K_reduce (second kernel)!
    node_to_in_kidx: dict[int, int] = {}
    node_to_out_kidx: dict[int, int] = {}

    # Preliminary consumer lookup by raw_group index (for knowing which outputs escape each group)
    node_to_gidx: dict[int, int] = {}
    for gi, (_gk, gns, _gm) in enumerate(raw_groups):
        for nd in gns:
            node_to_gidx[nd.id] = gi

    group_consumers: dict[int, set[int]] = {n.id: set() for n in active_nodes}
    for nd in active_nodes:
        dst_g = node_to_gidx.get(nd.id)
        for pid in nd.parents:
            if pid in group_consumers and dst_g is not None and node_to_gidx.get(pid) != dst_g:
                group_consumers[pid].add(dst_g)

    # Track which eval_inv tensors are actually consumed by which kernels (and whether they contain FFT!)
    eval_inv_has_fft: dict[int, bool] = {}
    for nid in sorted(eval_inv_ids):
        nd = by_id[nid]
        eval_inv_has_fft[nid] = _is_fft_op(nd) or any(eval_inv_has_fft.get(p, False) for p in nd.parents)

    cache_consumer_edges: list[tuple[int, int]] = []  # (eval_inv_pid, contract_idx)
    seen_cache_edges: set[tuple[int, int]] = set()
    cache_read_bytes_total = 0.0

    contracts: list[KernelContract] = []
    fwd_meta_list: list[dict[str, Any]] = []
    extra_internal_cut_edges: list[dict[str, Any]] = []

    for gi, (g_kind, knodes, meta) in enumerate(raw_groups):
        base_k_idx = len(contracts)
        if g_kind == "flash_attention" and meta is not None:
            fa_kcs, split_edge = _solve_flash_attention_contracts(
                meta,
                device,
                b_elem,
                dtype,
                knodes,
                eval_mode=(bool(eval_mode) and not include_backward),
                max_regs_per_thread=int(max_regs_per_thread),
            )
            for offset, fkc in enumerate(fa_kcs):
                fkc.kernel_id = f"K{base_k_idx + offset + 1}"
                contracts.append(fkc)
                fwd_meta_list.append(
                    {
                        "g_kind": "flash_attention" if offset == 0 else "triton_fused",
                        "knodes": knodes if offset == 0 else [],
                        "meta": meta if offset == 0 else None,
                        "tile_info": None,
                    }
                )
            first_idx = base_k_idx
            last_idx = base_k_idx + len(fa_kcs) - 1
            for nd in knodes:
                node_to_in_kidx[nd.id] = first_idx
                node_to_out_kidx[nd.id] = last_idx
                for pid in nd.parents:
                    if pid in eval_inv_ids and (pid, first_idx) not in seen_cache_edges:
                        # On-the-fly causal FlashAttention does not read a cached triangular mask buffer
                        if meta.get("is_causal") and by_id[pid].attrs.get("is_triangular_mask", False):
                            continue
                        seen_cache_edges.add((pid, first_idx))
                        cache_consumer_edges.append((pid, first_idx))
                        cache_read_bytes_total += float(by_id[pid].attrs.get("out_bytes", 0.0))
            if split_edge is not None:
                extra_internal_cut_edges.append(
                    {
                        "src_kernel": f"K{first_idx + 1}",
                        "dst_kernel": f"K{last_idx + 1}",
                        **split_edge,
                    }
                )
            continue

        kid = f"K{base_k_idx + 1}"
        op_ids = [nd.id for nd in knodes]
        op_names = [nd.name for nd in knodes]
        in_set = set(op_ids)
        w_tot = float(sum(nd.W_fwd for nd in knodes))
        hbm_unfused = float(sum(nd.Q_fwd for nd in knodes))

        # Exact external input accounting: ALL external non-DAG inputs, ALL cross-kernel & cached parents,
        # and ALL deduplicated parameters read by this kernel.
        ext_in_bytes = 0.0
        ext_in_labels: list[str] = []
        seen_ext_keys: set[tuple[Any, ...]] = set()
        seen_parent_ids: set[int] = set()
        seen_param_roots: dict[int, float] = {}
        fallback_param_bytes = 0.0
        consumes_cached_fft = False

        for nd in knodes:
            ext_list = nd.attrs.get("external_inputs")
            if ext_list is not None:
                for ext in ext_list:
                    ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
                    if ek not in seen_ext_keys:
                        seen_ext_keys.add(ek)
                        ext_in_bytes += float(ext.get("bytes", 0.0))
                        idx_tag = "" if len(seen_ext_keys) == 1 else str(len(seen_ext_keys) - 1)
                        ext_in_labels.append(f"x{idx_tag} {_fmt_shape(ext.get('shape'))}")
            elif not nd.parents:
                # Fallback for synthetic OpNodes lacking `external_inputs`
                ext_in_bytes += float(nd.attrs.get("act_in_bytes", 0.0))
                act_sh = nd.attrs.get("input_act_shapes") or nd.attrs.get("in_shapes", ())
                sh0 = act_sh[0] if act_sh else ()
                ext_in_labels.append(f"x {_fmt_shape(sh0)}")

            for pid in nd.parents:
                if pid in in_set or pid in seen_parent_ids:
                    continue
                if pid in by_id:
                    seen_parent_ids.add(pid)
                    pnd = by_id[pid]
                    p_ob = _node_primary_out_bytes(pnd)
                    ext_in_bytes += p_ob
                    if pid in eval_inv_ids:
                        ext_in_labels.append(f"cache:t{pid} {_fmt_shape(pnd.attrs.get('out_shape'))}")
                        if (pid, base_k_idx) not in seen_cache_edges:
                            seen_cache_edges.add((pid, base_k_idx))
                            cache_consumer_edges.append((pid, base_k_idx))
                            cache_read_bytes_total += p_ob
                        if eval_inv_has_fft.get(pid, False):
                            consumes_cached_fft = True
                    else:
                        ext_in_labels.append(f"t{pid} {_fmt_shape(pnd.attrs.get('out_shape'))}")

            p_root_map = nd.attrs.get("param_root_bytes")
            if isinstance(p_root_map, dict) and p_root_map:
                for prid, pnb in p_root_map.items():
                    seen_param_roots[prid] = max(seen_param_roots.get(prid, 0.0), float(pnb))
            else:
                fallback_param_bytes += float(nd.attrs.get("param_bytes", 0.0))

        ext_in_bytes += sum(seen_param_roots.values()) + fallback_param_bytes

        # Exact external output accounting: ALL tensors consumed by another kernel, returned by the model,
        # OR written back in-place to an externally visible input/parameter/buffer storage!
        ext_out_bytes = 0.0
        ext_out_labels: list[str] = []
        last_id = op_ids[-1]
        for nd in knodes:
            is_ext_out = (
                bool(group_consumers.get(nd.id))
                or (nd.id in output_node_ids)
                or (nd.id in mutated_external_node_ids)
                or (
                    not output_node_ids
                    and not mutated_external_node_ids
                    and nd.id == last_id
                    and gi == len(raw_groups) - 1
                )
            )
            if is_ext_out:
                ob = _node_primary_out_bytes(nd)
                ext_out_bytes += ob
                mut_tag = " [in-place]" if (nd.id in mutated_external_node_ids and nd.id not in output_node_ids) else ""
                ext_out_labels.append(f"t{nd.id} {_fmt_shape(nd.attrs.get('out_shape'))} ({_fmt_mb(ob)}){mut_tag}")

        if len(knodes) == 1 and knodes[0].kind in ("embedding", "scatter_atomic", "custom", "ssm_scan", "deform_conv", "spatial_mem"):
            hbm_fused = float(knodes[0].Q_fwd)
        else:
            hbm_fused = ext_in_bytes + ext_out_bytes

        for nd in knodes:
            node_to_in_kidx[nd.id] = base_k_idx
            node_to_out_kidx[nd.id] = base_k_idx

        if g_kind == "cublas":
            nd0 = knodes[0]
            if len(knodes) >= 2:
                tag_sib = "QKV" if len(knodes) == 3 else f"{len(knodes)}x Sibling"
                lbl_short = f"Fused {tag_sib} GEMM (cuBLAS)"
            else:
                if nd0.attrs.get("is_pointwise_1x1"):
                    lbl_short = "1x1 (cuBLAS)"
                elif nd0.attrs.get("transposed"):
                    lbl_short = "ConvTranspose (cuDNN/cuBLAS)"
                else:
                    lbl_short = f"{nd0.name} (cuBLAS)"
            t_u = max(w_tot / f_tc, hbm_unfused / bw, float(len(knodes)) * tau_g) * 1e6
            t_f = max(w_tot / f_tc, hbm_fused / bw, tau_g) * 1e6
            cublas_regs = 64
            cublas_smem_kb = 0.0
            cublas_occ_pct = 50.0
            cublas_notes = [
                f"Concatenate {len(knodes)} sibling projections sharing exact input view into one combined cuBLAS GEMM."
                if len(knodes) >= 2
                else "Keep dense 1x1 / GEMM / Conv on cuBLAS/cuDNN Tensor Cores; fuse only adjacent bias/epilogue."
            ]
            cublas_tile_cfg: dict[str, Any] = {
                "backend": "cuBLAS/CUTLASS Tensor Core",
                "horizontal_fused_projections": len(knodes),
            }
            cublas_k = _extract_contract_reduction_len(knodes)
            if cublas_k is not None:
                cublas_tile_cfg["K"] = cublas_k

            # Solve real hardware-grounded GEMM schedule `(BM, BN, BK, warps, stages, split_k, group_m, swizzle)`
            gemm_m = int(nd0.attrs.get("m", 0) or 0)
            gemm_k = int(nd0.attrs.get("k", 0) or 0)
            gemm_n = sum(int(s.attrs.get("n", 0) or 0) for s in knodes)
            gemm_b = int(nd0.attrs.get("batch", 1) or 1)
            if (
                gemm_m <= 0
                and nd0.kind == "conv"
                and not nd0.attrs.get("is_depthwise", False)
                and int(nd0.attrs.get("groups", 1) or 1) == 1
                and all(k_c in nd0.attrs for k_c in ("batch", "h_out", "w_out", "c_out", "c_in"))
            ):
                gemm_b = 1
                gemm_m = int(nd0.attrs["batch"]) * int(nd0.attrs["h_out"]) * int(nd0.attrs["w_out"])
                gemm_n = sum(int(s.attrs.get("c_out", 0) or 0) for s in knodes)
                gemm_k = int(nd0.attrs["c_in"]) * int(nd0.attrs.get("kh", 1)) * int(nd0.attrs.get("kw", 1))
            if gemm_m > 0 and gemm_n > 0 and gemm_k > 0:
                from .schedule_solver import solve_gemm_schedule

                gs = solve_gemm_schedule(
                    gemm_m, gemm_n, gemm_k,
                    batch=gemm_b, dtype=dtype, device=device, top_k=2,
                    target_name=lbl_short, max_regs_per_thread=int(max_regs_per_thread),
                )
                best_gs = gs.get("best_schedule")
                if best_gs is not None:
                    cublas_regs = int(best_gs["est_regs_per_thread"])
                    cublas_smem_kb = float(best_gs["staged_smem_kb"])
                    cublas_occ_pct = float(best_gs["occupancy_pct"])
                    cublas_tile_cfg.update(
                        {
                            "M": gemm_m,
                            "N": gemm_n,
                            "K": gemm_k,
                            "BLOCK_M": best_gs["BLOCK_M"],
                            "BLOCK_N": best_gs["BLOCK_N"],
                            "BLOCK_K": best_gs["BLOCK_K"],
                            "num_warps": best_gs["num_warps"],
                            "num_stages": best_gs["num_stages"],
                            "split_k": best_gs["split_k"],
                            "group_m": best_gs["group_m"],
                            "schedule_kind": best_gs["schedule_kind"],
                            "mma_instruction": best_gs["mma_instruction"],
                            "smem_swizzle": best_gs["smem_swizzle"],
                            "ctas": best_gs["cta_count"],
                            "wave_efficiency": best_gs["wave_efficiency"],
                            "littles_law_hiding_ratio": best_gs["littles_law_hiding_ratio"],
                        }
                    )
                    cublas_notes.append(
                        f"Solved candidate schedule [{best_gs['schedule_kind']}]: "
                        f"tile {best_gs['BLOCK_M']}x{best_gs['BLOCK_N']}x{best_gs['BLOCK_K']}, "
                        f"warps={best_gs['num_warps']}, stages={best_gs['num_stages']}, "
                        f"split_k={best_gs['split_k']}, GROUP_M={best_gs['group_m']} "
                        f"({best_gs['cta_count']} CTAs, wave={best_gs['wave_efficiency']*100:.1f}%, "
                        f"SMEM={cublas_smem_kb:.1f} KiB, {best_gs['smem_swizzle']})."
                    )
            if cublas_regs > int(max_regs_per_thread):
                cublas_notes.append(
                    f"Register budget exceeded: est {cublas_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
                )
            contracts.append(
                KernelContract(
                    kernel_id=kid,
                    title=lbl_short,
                    backend="cublas",
                    op_ids=op_ids,
                    op_names=op_names,
                    inputs=list(dict.fromkeys(ext_in_labels))[:8],
                    outputs=list(dict.fromkeys(ext_out_labels)),
                    tile_config=cublas_tile_cfg,
                    est_smem_kb=cublas_smem_kb,
                    smem_limit_kb=float(device.smem_per_sm_kb),
                    est_regs_per_thread=cublas_regs,
                    est_occupancy_pct=cublas_occ_pct,
                    register_spill_risk="high" if cublas_regs > int(max_regs_per_thread) else "low",
                    infeasible=False,
                    hbm_bytes_unfused=hbm_unfused,
                    hbm_bytes_fused=hbm_fused,
                    W_GFLOP=round(w_tot / 1e9, 4),
                    T_unfused_us=round(t_u, 3),
                    T_fused_us=round(t_f, 3),
                    notes=cublas_notes,
                )
            )
            fwd_meta_list.append({"g_kind": "cublas", "knodes": knodes, "meta": None, "tile_info": None})
            continue

        tile_info = _solve_2d_sram_tile(knodes, roles, device, b_elem, max_regs_per_thread=max_regs_per_thread)
        remat_ops = _find_on_the_fly_recompute(knodes, roles, device)
        w_fused_eff = float(tile_info.get("w_fused_eff", w_tot))

        # Apples-to-apples launch baseline (`tau_g` on both unfused and fused sides);
        # repeated halo arithmetic applies ONLY to upstream ops actually recomputed (`w_fused_eff`)!
        t_unfused_us = max(w_tot / f_alu, hbm_unfused / bw, float(len(knodes)) * tau_g) * 1e6
        t_fused_us = max(w_fused_eff / f_alu, hbm_fused / bw, tau_g) * 1e6

        # Readable title summarizing key stages inside the fused kernel
        uniq_ops: list[str] = []
        for nd in knodes:
            short_nm = nd.name
            if "upsample_bilinear2d" in short_nm or (short_nm == "interpolate"):
                if roles[nd.id][0] == "resample_up":
                    short_nm = "BilinearUp"
                elif roles[nd.id][0] == "downsample_pool":
                    short_nm = "BilinearDown"
                else:
                    short_nm = "BilinearResample"
            elif short_nm == "convolution":
                short_nm = "DWConv" if nd.attrs.get("is_depthwise") else "Conv"
            if short_nm not in uniq_ops:
                uniq_ops.append(short_nm)

        if g_kind == "triton_global_fft":
            title = "Global/FFT: " + " -> ".join(uniq_ops[:4])
            if consumes_cached_fft:
                title += " (Cached Static FFT)"
        elif g_kind == "triton_global_barrier":
            title = "Global Barrier: " + " + ".join(uniq_ops[:4])
        elif tile_info["halo_radius"] > 0 and g_kind == "triton_sram_2d_tile":
            loop_tag = f" k=0..{tile_info['rolled_loop_steps'] - 1}" if tile_info.get("rolled_loop_steps", 1) >= 2 else ""
            title = f"SRAM 2D-Tile{loop_tag} (r={tile_info['halo_radius']}): " + " + ".join(uniq_ops[:5])
        else:
            title = "Fused Triton: " + " + ".join(uniq_ops[:5])

        knotes: list[str] = []
        if tile_info["infeasible"]:
            knotes.append(
                f"INFEASIBLE: minimum 2D tile requires {tile_info['est_smem_kb']:.1f} KB SMEM "
                f"(limit {device.smem_per_sm_kb:.1f} KB/SM, 0.0% occupancy)."
            )
        if tile_info["halo_radius"] > 0 and g_kind == "triton_sram_2d_tile":
            knotes.append(
                f"Overlapped 2D SRAM tile ({tile_info['tile_h']}x{tile_info['tile_w']}xC{tile_info['tile_c']}, "
                f"input {tile_info['req_in_h']}x{tile_info['req_in_w']}, halo={tile_info['halo_radius']}, "
                f"+{tile_info['halo_compute_overhead_pct']:.1f}% halo tile overlap) reduces HBM traffic by {_fmt_mb(max(0.0, hbm_unfused - hbm_fused))}."
            )
        if remat_ops:
            knotes.append(f"On-the-fly recompute candidates inside registers/SMEM: {', '.join(remat_ops)}.")
        # Only claim upsampling buffer avoidance when resample_up output is ACTUALLY consumed internally (not a cut edge!)
        resample_nodes = [nd for nd in knodes if roles[nd.id][0] == "resample_up"]
        if resample_nodes:
            any_resample_internal = any(
                not group_consumers.get(rnd.id) and rnd.id not in output_node_ids for rnd in resample_nodes
            )
            if any_resample_internal:
                knotes.append(
                    "Coarse-to-fine upsampling fused into consumer kernel to avoid materializing the full-resolution intermediate buffer in HBM."
                )
            else:
                knotes.append(
                    "Upsampled tensor crosses a kernel boundary (cut edge) and is materialized in HBM for the downstream consumer."
                )
        if any(nd.attrs.get("is_host_sync", False) for nd in knodes):
            knotes.append("Contains host-sync op (_local_scalar_dense / .item()); cannot be fused into a device-only Triton kernel.")
        if tile_info["est_regs_per_thread"] > int(max_regs_per_thread):
            knotes.append(
                f"Register budget exceeded: est {tile_info['est_regs_per_thread']} regs/thread > "
                f"max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
            )
        elif tile_info["register_spill_risk"] != "low":
            knotes.append(
                f"Register pressure caution (~{tile_info['est_regs_per_thread']} regs/thread, risk={tile_info['register_spill_risk']}): "
                "verify with ptxas/Triton num_warps to avoid local-memory spill."
            )
        if max_halo_radius is not None and tile_info["halo_radius"] > int(max_halo_radius):
            knotes.append(
                f"Halo radius {tile_info['halo_radius']} exceeds requested max_halo_radius={max_halo_radius}."
            )

        triton_tile_cfg: dict[str, Any] = {
            "BLOCK_H": tile_info["tile_h"],
            "BLOCK_W": tile_info["tile_w"],
            "BLOCK_C": tile_info["tile_c"],
            "IN_TILE_H": tile_info["req_in_h"],
            "IN_TILE_W": tile_info["req_in_w"],
            "halo_radius": tile_info["halo_radius"],
            "halo_overhead_pct": tile_info["halo_compute_overhead_pct"],
        }
        triton_red_k = _extract_contract_reduction_len(knodes)
        if triton_red_k is not None:
            triton_tile_cfg["reduction_len"] = triton_red_k
        contracts.append(
            KernelContract(
                kernel_id=kid,
                title=title,
                backend=g_kind,
                op_ids=op_ids,
                op_names=op_names,
                inputs=list(dict.fromkeys(ext_in_labels))[:8],
                outputs=list(dict.fromkeys(ext_out_labels)),
                on_the_fly_recompute=remat_ops,
                tile_config=triton_tile_cfg,
                est_smem_kb=tile_info["est_smem_kb"],
                smem_limit_kb=float(device.smem_per_sm_kb),
                est_regs_per_thread=tile_info["est_regs_per_thread"],
                est_occupancy_pct=tile_info["est_occupancy_pct"],
                register_spill_risk=tile_info["register_spill_risk"],
                infeasible=tile_info["infeasible"],
                hbm_bytes_unfused=hbm_unfused,
                hbm_bytes_fused=hbm_fused,
                W_GFLOP=round(w_tot / 1e9, 4),
                T_unfused_us=round(t_unfused_us, 3),
                T_fused_us=round(t_fused_us, 3),
                notes=knotes,
            )
        )
        fwd_meta_list.append({"g_kind": g_kind, "knodes": knodes, "meta": meta, "tile_info": tile_info})

    # Attach TensorLean Section 4.4 inductive FP round-off bounds to every emitted KernelContract
    for kc in contracts:
        kc_nodes = [by_id[oid] for oid in kc.op_ids if oid in by_id]
        _attach_contract_fp_bound(kc, dtype=dtype, arch=str(device.arch), knodes=kc_nodes)

    # 5. Build eval_cached_subgraphs with exact cache footprint, per-step read bytes, tensor versions & captured scalars
    eval_cached: list[dict[str, Any]] = []
    if eval_inv_ids:
        inv_nodes = [by_id[i] for i in sorted(eval_inv_ids)]
        consumed_inv_ids = {pid for pid, _ in cache_consumer_edges}
        escaped_inv_ids = sorted(consumed_inv_ids | (eval_inv_ids & output_node_ids))
        if not escaped_inv_ids:
            escaped_inv_ids = [inv_nodes[-1].id]
        cache_footprint_b = float(sum(float(by_id[i].attrs.get("out_bytes", 0.0)) for i in escaped_inv_ids))
        raw_hoisted_hbm_b = float(sum(n.Q_fwd for n in inv_nodes))

        m_src_ver = getattr(model, "_orig_mod", model)
        ver_parts = [f"p{idx}:v{int(getattr(p, '_version', 0))}" for idx, p in enumerate(m_src_ver.parameters())]
        ver_parts.extend(f"b{idx}:v{int(getattr(b, '_version', 0))}" for idx, b in enumerate(m_src_ver.buffers()))
        ver_sig = hashlib.blake2b(",".join(ver_parts).encode("utf-8"), digest_size=4).hexdigest() if ver_parts else "0"

        def _encode_scalar_exact(v: Any) -> str:
            if isinstance(v, bool):
                return f"bool:{v}"
            if isinstance(v, int):
                return f"int:{v}"
            if isinstance(v, float):
                if math.isnan(v):
                    return "float:nan"
                return f"float:{v.hex()}"
            return f"{type(v).__name__}:{repr(v)}"

        captured_scalars: list[str] = []
        for nd_inv in inv_nodes:
            s_args = nd_inv.attrs.get("scalar_args")
            if s_args:
                vals = ",".join(_encode_scalar_exact(v) for v in s_args)
                captured_scalars.append(f"{nd_inv.name}#{nd_inv.id}=({vals})")
        scalar_sig = (
            hashlib.blake2b("|".join(captured_scalars).encode("utf-8"), digest_size=8).hexdigest()
            if captured_scalars
            else "none"
        )
        cached_shapes_str = ",".join(_fmt_shape(by_id[i].attrs.get("out_shape")) for i in escaped_inv_ids)
        inv_key = f"weight/tensor_ver={ver_sig}/shape={cached_shapes_str}/dtype={dtype}/scalars_hash={scalar_sig}"

        eval_cached.append(
            {
                "op_ids": [n.id for n in inv_nodes],
                "op_names": [n.name for n in inv_nodes],
                "cached_tensor_ids": [f"t{i}" for i in escaped_inv_ids],
                "cache_footprint_bytes": int(cache_footprint_b),
                "cache_footprint_MB": round(cache_footprint_b / 1e6, 4),
                "per_step_read_bytes": int(cache_read_bytes_total),
                "per_step_read_MB": round(cache_read_bytes_total / 1e6, 4),
                "captured_scalars": captured_scalars,
                "scalar_digest": scalar_sig,
                "tensor_version_sig": ver_sig,
                "invalidation_key": inv_key,
                "saved_GFLOP": round(sum(n.W_fwd for n in inv_nodes) / 1e9, 4),
                "saved_HBM_MB": round(max(0.0, raw_hoisted_hbm_b - cache_read_bytes_total) / 1e6, 4),
                "raw_hoisted_HBM_MB": round(raw_hoisted_hbm_b / 1e6, 4),
                "action": "Precompute once at model.eval() / weight-load (invalidate on weight/tensor_version/shape/dtype/scalar change); consumers read cached buffer each step.",
            }
        )

    # 6. Record ALL inter-kernel cut edges keyed by (src_k, dst_k, pid) so parallel crossing tensors are never dropped!
    cut_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[int, int, int]] = set()
    for nd in active_nodes:
        dst_k = node_to_in_kidx.get(nd.id)
        dst_g = node_to_gidx.get(nd.id)
        if dst_k is None:
            continue
        for pid in nd.parents:
            if pid in eval_inv_ids:
                continue
            if node_to_gidx.get(pid) == dst_g:
                continue
            src_k = node_to_out_kidx.get(pid)
            if src_k is not None and src_k != dst_k and (src_k, dst_k, pid) not in seen_edges:
                assert src_k < dst_k, f"Non-topological kernel edge K{src_k + 1} -> K{dst_k + 1}"
                seen_edges.add((src_k, dst_k, pid))
                pnd = by_id[pid]
                ob = _node_primary_out_bytes(pnd)
                l2_fit = bool(l2_b > 0.0 and ob <= l2_b * 0.5)
                cut_edges.append(
                    {
                        "src_kernel": f"K{src_k + 1}",
                        "dst_kernel": f"K{dst_k + 1}",
                        "tensor_id": f"t{pid}",
                        "shape": list(pnd.attrs.get("out_shape", ())),
                        "bytes": int(round(ob)),
                        "bytes_MB": round(ob / 1e6, 4),
                        "l2_resident": l2_fit,
                        "l2_note": "single-tensor capacity estimate (<=50% L2)" if l2_fit else "exceeds 50% L2 estimate",
                        "is_skip_bypass": bool(dst_k - src_k > 1),
                    }
                )
    cut_edges.extend(extra_internal_cut_edges)

    # 7. Aggregate forward metrics & optionally synthesize Joint Backward Blueprint + Checkmate Rematerialization
    raw_hoisted_hbm_b = float(sum(float(by_id[i].Q_fwd) for i in eval_inv_ids))
    tot_hbm_before = float(sum(c.hbm_bytes_unfused for c in contracts)) + raw_hoisted_hbm_b
    tot_hbm_after = float(sum(c.hbm_bytes_fused for c in contracts))
    tot_t_before = float(sum(c.T_unfused_us for c in contracts))
    tot_t_after = float(sum(c.T_fused_us for c in contracts))

    backward_kernels: list[dict[str, Any]] = []
    bwd_cut_edges: list[dict[str, Any]] = []
    saved_activations: list[dict[str, Any]] = []
    training_step_summary: dict[str, Any] | None = None

    if include_backward:
        backward_kernels, bwd_cut_edges, saved_activations, training_step_summary = _synthesize_backward_blueprint(
            contracts=contracts,
            fwd_meta_list=fwd_meta_list,
            by_id=by_id,
            roles=roles,
            eval_inv_ids=eval_inv_ids,
            node_to_in_kidx=node_to_in_kidx,
            node_to_out_kidx=node_to_out_kidx,
            cut_edges=cut_edges,
            device=device,
            b_elem=b_elem,
            dtype=dtype,
            recompute_policy=recompute_policy,
            memory_budget_mb=memory_budget_mb,
            max_regs_per_thread=int(max_regs_per_thread),
            tot_hbm_before=tot_hbm_before,
            tot_hbm_after=tot_hbm_after,
            tot_t_before=tot_t_before,
            tot_t_after=tot_t_after,
            output_node_ids=output_node_ids,
            diff_output_node_ids=dag.notes.get("diff_output_node_ids"),
            input_grad_policy=str(dag.notes.get("input_grad_policy", "all_float_inputs")),
        )
        # Refresh forward totals (both fused AND unfused!) after incremental forward save writes (LSE / internal checkpoints)
        tot_hbm_before = float(sum(c.hbm_bytes_unfused for c in contracts)) + raw_hoisted_hbm_b
        tot_hbm_after = float(sum(c.hbm_bytes_fused for c in contracts))
        tot_t_before = float(sum(c.T_unfused_us for c in contracts))
        tot_t_after = float(sum(c.T_fused_us for c in contracts))

    joint_acyclic_ok = True if training_step_summary is None else bool(training_step_summary.get("all_kernels_acyclic", True))
    any_infeasible = (
        (not joint_acyclic_ok)
        or any(c.infeasible for c in contracts)
        or any(bool(bk["infeasible"]) for bk in backward_kernels)
    )
    if len(contracts) == 0 or tot_hbm_after <= 0.0:
        hbm_red_x = 0.0
    else:
        hbm_red_x = round(tot_hbm_before / tot_hbm_after, 2)

    if any_infeasible or len(contracts) == 0 or tot_t_after <= 0.0:
        est_speedup_x = 0.0
    else:
        est_speedup_x = round(tot_t_before / tot_t_after, 2)

    for kc in contracts:
        if kc.infeasible:
            warnings_list.append(
                f"{kc.kernel_id} ({kc.title}) is infeasible: est SMEM {kc.est_smem_kb:.1f}/{kc.smem_limit_kb:.1f} KB, "
                f"est regs {kc.est_regs_per_thread}/255 (0.0% occupancy)."
            )
        elif kc.est_regs_per_thread > int(max_regs_per_thread):
            warnings_list.append(
                f"{kc.kernel_id} ({kc.title}) exceeds max_regs_per_thread={max_regs_per_thread} (est {kc.est_regs_per_thread} regs/thread)."
            )
    for bk in backward_kernels:
        if bk["infeasible"]:
            warnings_list.append(
                f"{bk['kernel_id']} ({bk['title']}) is infeasible: est SMEM {bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.1f} KB, "
                f"est regs {bk['est_regs_per_thread']}/255 (0.0% occupancy)."
            )
        elif int(bk["est_regs_per_thread"]) > int(max_regs_per_thread):
            warnings_list.append(
                f"{bk['kernel_id']} ({bk['title']}) exceeds max_regs_per_thread={max_regs_per_thread} (est {bk['est_regs_per_thread']} regs/thread)."
            )
    if training_step_summary is not None and training_step_summary.get("memory_budget_exceeded"):
        mb_val = float(training_step_summary["memory_budget_mb"])
        mb_fmt = f"{mb_val:.3f}" if mb_val >= 1e-3 else f"{mb_val:g}"
        planned_b_warn = sum(int(sa["bytes"]) for sa in saved_activations if sa["decision"] != "recompute_in_bwd")
        planned_mb_warn = float(training_step_summary["saved_activations_planned_mb"])
        planned_fmt = f"{planned_mb_warn:.3f} MB" if planned_mb_warn >= 1e-3 else _fmt_mb(float(planned_b_warn))
        tail_msg = (
            "even after demoting recomputable tensors."
            if recompute_policy == "auto"
            else f"under recompute_policy={recompute_policy!r} (budget-driven demotion applies only under recompute_policy='auto')."
        )
        warnings_list.append(
            f"Saved-activation memory ({planned_fmt}) exceeds "
            f"memory_budget_mb={mb_fmt} MB {tail_msg}"
        )

    status = "infeasible" if any_infeasible else "ok"

    # 8. Build sanitized Mermaid `flowchart LR` diagram (every node & edge encoded via _sanitize_mermaid_label!)
    if not include_backward:
        m_lines = ["flowchart LR"]
        if eval_cached:
            ec0 = eval_cached[0]
            cache_lbl = _sanitize_mermaid_label(
                f"Eval Static Cache footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, "
                f"read {_fmt_mb(ec0['per_step_read_bytes'])}/step: "
                + ", ".join(ec0["op_names"][:3])
            )
            m_lines.append(f'    CACHE["{cache_lbl}"]')
        for kc in contracts:
            extra = ""
            if kc.backend == "flash_attention":
                tc = kc.tile_config
                extra = f" / Br={tc['B_r']},Bc={tc['B_c']}" + (f",splitKV={tc['split_kv']}" if tc.get("split_kv", 1) > 1 else "")
            elif kc.backend == "triton_sram_2d_tile" and kc.tile_config.get("halo_radius", 0) > 0:
                tc = kc.tile_config
                extra = f" / tile {tc['BLOCK_H']}x{tc['BLOCK_W']} r={tc['halo_radius']} {kc.est_smem_kb:.0f}KB SMEM"
            if kc.infeasible:
                extra += " INFEASIBLE"
            safe_node_lbl = _sanitize_mermaid_label(f"{kc.kernel_id}: {kc.title}{extra}")
            m_lines.append(f'    {kc.kernel_id}["{safe_node_lbl}"]')
        if eval_cached:
            for pid, dst_k in cache_consumer_edges:
                pnd = by_id[pid]
                ob = float(pnd.attrs.get("out_bytes", 0.0))
                sh_m = _fmt_shape_mermaid(pnd.attrs.get("out_shape"))
                edge_lbl = _sanitize_mermaid_label(f"t{pid} {sh_m}, {_fmt_mb(ob)}, cached")
                m_lines.append(f'    CACHE -.->|"{edge_lbl}"| K{dst_k + 1}')
        for ce in cut_edges:
            sh_m = _fmt_shape_mermaid(ce["shape"])
            l2_tag = ", L2 est" if ce["l2_resident"] else ""
            edge_lbl = _sanitize_mermaid_label(f"{ce['tensor_id']} {sh_m}, {_fmt_mb(ce.get('bytes', ce['bytes_MB'] * 1e6))}{l2_tag}")
            arrow = "-.->" if ce["is_skip_bypass"] else "-->"
            m_lines.append(f'    {ce["src_kernel"]} {arrow}|"{edge_lbl}"| {ce["dst_kernel"]}')
        mermaid_str = "\n".join(m_lines)
    else:
        m_lines = ["flowchart LR", "    subgraph Forward"]
        if eval_cached:
            ec0 = eval_cached[0]
            cache_lbl = _sanitize_mermaid_label(
                f"Eval Static Cache footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, "
                f"read {_fmt_mb(ec0['per_step_read_bytes'])}/step: "
                + ", ".join(ec0["op_names"][:3])
            )
            m_lines.append(f'        CACHE["{cache_lbl}"]')
        for kc in contracts:
            extra = ""
            if kc.backend == "flash_attention":
                tc = kc.tile_config
                extra = f" / Br={tc['B_r']},Bc={tc['B_c']}"
            elif kc.backend == "triton_sram_2d_tile" and kc.tile_config.get("halo_radius", 0) > 0:
                tc = kc.tile_config
                extra = f" / tile {tc['BLOCK_H']}x{tc['BLOCK_W']} r={tc['halo_radius']} {kc.est_smem_kb:.0f}KB SMEM"
            if kc.infeasible:
                extra += " INFEASIBLE"
            safe_node_lbl = _sanitize_mermaid_label(f"{kc.kernel_id}: {kc.title}{extra}")
            m_lines.append(f'        {kc.kernel_id}["{safe_node_lbl}"]')
        if eval_cached:
            for pid, dst_k in cache_consumer_edges:
                pnd = by_id[pid]
                ob = float(pnd.attrs.get("out_bytes", 0.0))
                sh_m = _fmt_shape_mermaid(pnd.attrs.get("out_shape"))
                edge_lbl = _sanitize_mermaid_label(f"t{pid} {sh_m}, {_fmt_mb(ob)}, cached")
                m_lines.append(f'        CACHE -.->|"{edge_lbl}"| K{dst_k + 1}')
        for ce in cut_edges:
            sh_m = _fmt_shape_mermaid(ce["shape"])
            l2_tag = ", L2 est" if ce["l2_resident"] else ""
            edge_lbl = _sanitize_mermaid_label(f"{ce['tensor_id']} {sh_m}, {_fmt_mb(ce.get('bytes', ce['bytes_MB'] * 1e6))}{l2_tag}")
            arrow = "-.->" if ce["is_skip_bypass"] else "-->"
            m_lines.append(f'        {ce["src_kernel"]} {arrow}|"{edge_lbl}"| {ce["dst_kernel"]}')
        m_lines.append("    end")
        m_lines.append("    subgraph Backward")
        for bk in backward_kernels:
            extra_b = f" {bk['bwd_role']}"
            if not bk["critical_path"]:
                extra_b += " parallel"
            if bk["infeasible"]:
                extra_b += " INFEASIBLE"
            safe_b_lbl = _sanitize_mermaid_label(f"{bk['kernel_id']}: {bk['title']} /{extra_b}")
            m_lines.append(f'        {bk["kernel_id"]}["{safe_b_lbl}"]')
        for be in bwd_cut_edges:
            sh_m = _fmt_shape_mermaid(be["shape"])
            acc_tag = f", +accum x{be['fan_in_count']}" if be.get("grad_accum_fused") else ""
            edge_lbl = _sanitize_mermaid_label(f"{be['tensor_id']} {sh_m}, {_fmt_mb(be.get('bytes', be['bytes_MB'] * 1e6))}{acc_tag}")
            arrow = "-.->" if be["is_skip_bypass"] else "-->"
            m_lines.append(f'        {be["src_kernel"]} {arrow}|"{edge_lbl}"| {be["dst_kernel"]}')
        m_lines.append("    end")
        emitted_input_node = False
        for sa in saved_activations:
            if sa["decision"] not in ("save_to_hbm", "lse_compact"):
                continue
            prod = str(sa["producer_kernel"])
            if prod == "INPUT" and not emitted_input_node:
                m_lines.append('    INPUT["Model Input"]')
                emitted_input_node = True
            sh_m = _fmt_shape_mermaid(sa["shape"])
            sa_lbl = _sanitize_mermaid_label(f"{sa['tensor_id']} {sh_m}, {_fmt_mb(sa['bytes'])}, {sa['decision']}")
            for dst_b in sa["consumer_bwd_kernels"]:
                m_lines.append(f'    {prod} -.->|"{sa_lbl}"| {dst_b}')
        mermaid_str = "\n".join(m_lines)

    # 9. Build D2K-Bench L1/L2/L3 Coding-Agent Prompt Spec (accurate traffic wording, zero overclaims!)
    if len(contracts) == 0:
        traffic_desc = "0 runtime kernels (view-only or all static ops hoisted into eval cache)."
    elif tot_hbm_after <= 0.0:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)}."
    elif tot_hbm_after < tot_hbm_before:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)} ({tot_hbm_before / tot_hbm_after:.2f}x traffic reduction)."
    elif tot_hbm_after > tot_hbm_before:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)} ({tot_hbm_after / max(tot_hbm_before, 1.0):.2f}x traffic overhead from scratch/split buffers)."
    else:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)} (1.00x, unchanged)."

    l1_lines = [
        f"- Model: `{dag.name}` on `{device.name}` (`{dtype}`, eval_mode={bool(eval_mode)}, phase={phase}, status={status})",
        f"- Heuristic partition: {len(nodes)} traced ops -> {len(contracts)} fused kernels; {traffic_desc}",
    ]
    if include_backward and training_step_summary is not None:
        ts = training_step_summary
        l1_lines.append(
            f"- Joint Fwd+Bwd plan (recompute_policy={recompute_policy}, acyclic={ts['all_kernels_acyclic']}): "
            f"{ts['n_fwd_kernels']} fwd + {ts['n_bwd_kernels']} bwd ({ts['n_bwd_dx_kernels']} dX critical, "
            f"{ts['n_bwd_dw_kernels']} dW parallel) | Total HBM {ts['total_hbm_unfused_mb']:.2f} -> "
            f"{ts['total_hbm_fused_mb']:.2f} MB ({ts['total_hbm_reduction_x']:.2f}x) | "
            f"Step {ts['t_step_unfused_us']:.1f} -> {ts['t_step_fused_us']:.1f} us ({ts['est_step_speedup_x']:.2f}x)."
        )
        l1_lines.append(
            f"- Activation rematerialization: store_all={ts['saved_activations_store_all_mb']:.3f} MB -> "
            f"planned={ts['saved_activations_planned_mb']:.3f} MB (saved={ts['activation_memory_saved_mb']:.3f} MB, "
            f"extra_recompute={ts['recompute_extra_gflop']:.4f} GFLOP, budget_exceeded={ts['memory_budget_exceeded']})."
        )
    elif not eval_mode:
        l1_lines.append(
            "- Phase scope: forward training graph only (`.train()`, grad enabled); "
            "backward-pass GEMMs and saved-activation traffic are evaluated separately via `autodiff_bounds`."
        )
    if any_infeasible:
        l1_lines.append(
            "- Feasibility gate: one or more kernels cannot fit SMEM/register residency limits; speedup estimate is suppressed to `0.0`."
        )
    if eval_cached:
        ec0 = eval_cached[0]
        l1_lines.append(
            f"- Eval-invariant precompute: hoist `{', '.join(ec0['op_names'])}` into cached static buffer "
            f"(footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, per-step read {_fmt_mb(ec0['per_step_read_bytes'])}, "
            f"invalidate on `{ec0['invalidation_key']}`)."
        )
    if warnings_list:
        for w_msg in warnings_list[:4]:
            l1_lines.append(f"- Warning: {w_msg}")

    l2_lines = []
    if include_backward:
        saved_names = [sa["tensor_id"] for sa in saved_activations if sa["decision"] != "recompute_in_bwd"]
        remat_names = [sa["tensor_id"] for sa in saved_activations if sa["decision"] == "recompute_in_bwd"]
        if len(contracts) == 0 and len(backward_kernels) == 0:
            l2_lines.append(
                "- Paired `torch.autograd.Function` contract: no runtime forward or backward compute kernels required "
                "(identity/view-only or non-differentiable graph)."
            )
        else:
            fwd_span = f"K1..K{len(contracts)}" if len(contracts) > 1 else ("K1" if len(contracts) == 1 else "none")
            replay_kids = [bk["kernel_id"] for bk in backward_kernels if bk.get("bwd_role") == "remat"]
            replay_kid_set = set(replay_kids)
            inline_remat_toks: list[str] = []
            for bk in backward_kernels:
                if bk.get("bwd_role") == "remat":
                    continue
                for tok in bk.get("on_the_fly_recompute") or ():
                    base_tok = str(tok).split("(", 1)[0]
                    if base_tok in remat_names and base_tok not in inline_remat_toks:
                        inline_remat_toks.append(base_tok)
            if replay_kids:
                dep_chain = [
                    f"{e['src_kernel']} -> {e['dst_kernel']} ({e['tensor_id']})"
                    for e in bwd_cut_edges
                    if e.get("src_kernel") in replay_kid_set
                ]
                remat_clause = (
                    f"launches standalone replay kernel(s) [{', '.join(replay_kids)}]"
                    + (f" ({'; '.join(dep_chain[:6])})" if dep_chain else "")
                    + (
                        f" plus inline on-the-fly recomputation of [{', '.join(inline_remat_toks)}]"
                        if inline_remat_toks
                        else ""
                    )
                )
            else:
                remat_clause = f"recomputes [{', '.join(remat_names) if remat_names else 'none'}] on the fly"
            dw_bks = [bk for bk in backward_kernels if bk.get("bwd_role") == "dw"]
            has_overlapped_dw = any(bk.get("overlappable_with") for bk in dw_bks)
            if dw_bks and not has_overlapped_dw:
                dispatch_clause = "and dispatches critical-path `dX` kernels followed by serialized `dW` handoff kernels."
            elif not dw_bks:
                dispatch_clause = "and dispatches critical-path `dX` backward kernels (no trainable `dW` kernels required)."
            else:
                dispatch_clause = "and dispatches critical-path `dX` kernels overlapped with parallel-stream `dW` kernels."
            l2_lines.append(
                f"- Paired `torch.autograd.Function` contract: `forward(ctx, ...)` runs {fwd_span} and calls "
                f"`ctx.save_for_backward({', '.join(saved_names) if saved_names else ''})`; "
                f"`backward(ctx, grad_out)` {remat_clause} {dispatch_clause}"
            )
    for kc in contracts:
        feas_tag = " | INFEASIBLE" if kc.infeasible else ""
        l2_lines.append(
            f"- {kc.kernel_id} [{kc.backend}] {kc.title} | tile={kc.tile_config} | "
            f"SMEM={kc.est_smem_kb:.1f}/{kc.smem_limit_kb:.0f} KB | est_regs={kc.est_regs_per_thread} | "
            f"est={kc.T_fused_us:.2f} us{feas_tag}"
        )
    if include_backward and backward_kernels:
        for bk in backward_kernels:
            feas_tag = " | INFEASIBLE" if bk["infeasible"] else ""
            ov_tag = f" | overlap={bk['overlappable_with']}" if bk.get("overlappable_with") else ""
            l2_lines.append(
                f"- {bk['kernel_id']} [{bk['backend']}] ({bk['bwd_role']}, crit={bk['critical_path']}{ov_tag}) "
                f"{bk['title']} | tile={bk['tile_config']} | SMEM={bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.0f} KB | "
                f"est_regs={bk['est_regs_per_thread']} | est={bk['T_fused_us']:.2f} us{feas_tag}"
            )
    if not l2_lines:
        l2_lines.append("- None (no runtime compute kernels required).")

    l3_lines = [
        f"- Guard register pressure <= {max_regs_per_thread} regs/thread (inspect ptxas / Triton compiler metadata; split or tune num_warps if spilling).",
        "- Widen block/stride index arithmetic to `int64` (`pid.to(tl.int64) * stride`) to prevent signed int32 offset wraparound and 32-bit loop non-termination.",
        "- Guard online-softmax rescaling (`m - m_new`) against `-inf - (-inf) = NaN` when an entire masked tile block is `-inf`.",
        "- On Hopper/Blackwell PTX, insert `fence.proxy.async.shared::cta` between generic `st.shared` and async engines (`wgmma`/`tcgen05`/TMA), and guard `mbarrier.init` with a CTA-unique leader (`tid==0` or warp-0 `elect.sync`) plus `__syncwarp()` after `mbarrier.try_wait` before predicated TMA.",
    ]
    if include_backward:
        l3_lines.extend(
            [
                "- Separate backward `dX` (critical path) from `dW` (parallel async stream) and skip `dW` / input `X` saving for frozen weights (`requires_grad=False`).",
                "- Enforce non-atomic `dQ`/`dW` guardrails: use deterministic `dQ` accumulation buffers for FlashAttention backward and separate 2-stage deterministic `triton_spatial_dw_reduce` for 2D spatial `dW` (never shove full-spatial `(B,H,W)` `atomicAdd` into 2D halo kernels).",
                "- Run PyTorch reference forward+backward numerical parity and `torch.autograd.gradcheck`, plus `proofline lint-triton` and `proofline verify-ptx` before GPU benchmarking.",
            ]
        )
    else:
        l3_lines.append(
            "- Run `proofline lint-triton` and `proofline verify-ptx` pre-flight, and enforce reference-vs-engine numerical parity (within dtype tolerance) before benchmarking."
        )
    l3_lines.append("- Measure wall-clock speedup on an idle GPU and decompose remaining gap with `proofline gap`.")

    d2k_prompt = (
        "### L1: Algorithmic & Memory Invariants\n"
        + "\n".join(l1_lines)
        + "\n\n### L2: Kernel Partition & SM Resource Contracts\n"
        + "\n".join(l2_lines)
        + "\n\n### L3: Low-Level Guardrails & Verification Gate\n"
        + "\n".join(l3_lines)
        + "\n\n### Topology Blueprint (Mermaid)\n```mermaid\n"
        + mermaid_str
        + "\n```\n"
    )

    result_payload: dict[str, Any] = {
        "status": status,
        "phase": phase,
        "model": dag.name,
        "device": device.name,
        "dtype": dtype,
        "eval_mode": bool(eval_mode),
        "n_ops_unfused": len(nodes),
        "n_kernels_fused": len(contracts),
        "n_flash_attention_kernels": sum(1 for c in contracts if c.backend == "flash_attention"),
        "n_sram_2d_tile_kernels": sum(1 for c in contracts if c.backend == "triton_sram_2d_tile"),
        "n_l2_resident_cut_edges": sum(1 for e in cut_edges if e["l2_resident"]),
        "HBM_unfused_MB": round(tot_hbm_before / 1e6, 3),
        "HBM_fused_MB": round(tot_hbm_after / 1e6, 3),
        "HBM_reduction_x": hbm_red_x,
        "T_unfused_est_us": round(tot_t_before, 2),
        "T_fused_est_us": round(tot_t_after, 2),
        "est_speedup_x": est_speedup_x,
        "eval_cached_subgraphs": eval_cached,
        "warnings": warnings_list,
        "trace_error": None,
        "kernels": [asdict(c) for c in contracts],
        "cut_edges": cut_edges,
        "backward_kernels": backward_kernels,
        "bwd_cut_edges": bwd_cut_edges,
        "saved_activations": saved_activations,
        "training_step_summary": training_step_summary,
        "mermaid": mermaid_str,
        "d2k_agent_prompt": d2k_prompt,
        "tensorlean_spec": None,
    }
    if emit_tensorlean:
        from .ptx_verify import emit_tensorlean_spec

        result_payload["tensorlean_spec"] = emit_tensorlean_spec(result_payload)

    return _ensure_all_finite(result_payload)
