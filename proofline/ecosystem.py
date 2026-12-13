"""
ecosystem -- Practical deployment emitters, non-PyTorch frontends, compiler/kernel linters,
             and Measured-vs-Roofline validation scorecards.

Includes:
  1. `emit_launch_configs`: concrete runnable `vllm`, `sglang`, `llama-server`, and `torchrun`
     launch commands derived directly from Proofline VRAM/SLO/MoE/parallelism models.
  2. `inspect_onnx_file` / `analyze_onnx_file`: pure-stdlib ONNX protobuf wire reader (zero `onnx`
     dependency) projecting ONNX graphs onto Proofline's unified `ComputeDAG` + microarch engine.
  3. `parse_inductor_code` / `analyze_inductor_gap`: parses TorchInductor generated `output_code.py`
     (or `TORCH_COMPILE_DEBUG` directory) and diffs realized fused kernels against canonical `G*`.
  4. `lint_triton_kernel`: pre-GPU static Roofline, SM-wave, SMEM/register, and coalescing audit
     for `@triton.jit` (or Triton-style Python) kernels reusing `auto_custom.py`'s AST parser.
  5. `get_validation_scorecard` / `format_profile_submission`: calibrated Predicted-vs-Measured
     scorecard and sanitized community hardware-profile submission helper.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import re
import textwrap
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .autodiff_bounds import ComputeDAG, OpNode, evaluate_dag_bounds
from .devices import GPU, GPU_PRESETS, dtype_bytes, parse_device_spec
from .microarch import evaluate_microarch_dag


# ---------------------------------------------------------------------------
# 1. Runnable Serving & Training Launch Config Emitter
# ---------------------------------------------------------------------------


def emit_launch_configs(
    cfg: Any,
    gpu: GPU | str | None = None,
    *,
    num_gpus: int = 1,
    quant: str = "w4a16",
    prompt_len: int = 4096,
    gen_len: int = 512,
    slo_report: dict[str, Any] | None = None,
    offload_report: dict[str, Any] | None = None,
    dist_strategy: Any = None,
    model_ref: str | None = None,
    host_ram_gb: float = 128.0,
    host_bw_gbs: float = 90.0,
) -> dict[str, Any]:
    """Emit ready-to-run `vllm`, `sglang`, `llama.cpp`, and `torchrun` commands from Proofline analysis."""
    from .llm_moe import analyze_llm_generation, analyze_moe_offload_placement, analyze_serving_slo

    if isinstance(gpu, str):
        device, parsed_n = parse_device_spec(gpu)
        n_gpu = max(1, int(num_gpus) if int(num_gpus) > 1 else parsed_n)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]
        n_gpu = max(1, int(num_gpus))

    ref = str(model_ref or getattr(cfg, "name", "model")).strip()
    ctx_len = int(prompt_len) + int(gen_len)
    q_low = str(quant).lower().strip()

    slo = slo_report or analyze_serving_slo(
        cfg,
        device,
        num_gpus=n_gpu,
        prompt_len=prompt_len,
        gen_len=gen_len,
        quant=q_low,
    )
    tp = int(getattr(dist_strategy, "tp", 0) or slo.get("tp_degree", 1))
    pp = int(getattr(dist_strategy, "pp", 1) or 1)
    ep = int(getattr(dist_strategy, "ep", 1) or 1)
    dp = int(getattr(dist_strategy, "dp", 0) or slo.get("dp_replicas", max(1, n_gpu // max(1, tp))))
    max_num_seqs = int((slo.get("colocated_best") or {}).get("batch_per_replica") or max(1, min(64, int(slo.get("max_kv_batch_per_replica", 1) or 1))))

    # vLLM command
    vllm_parts = [
        "vllm serve",
        ref,
        f"--tensor-parallel-size {tp}",
        f"--max-model-len {ctx_len}",
        f"--max-num-seqs {max_num_seqs}",
        "--gpu-memory-utilization 0.90",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
    ]
    if pp > 1:
        vllm_parts.append(f"--pipeline-parallel-size {pp}")
    if q_low == "fp8":
        vllm_parts.append("--quantization fp8")
        if device.supports_fp8:
            vllm_parts.append("--kv-cache-dtype fp8")
    elif q_low in ("w4a16", "int4", "awq", "gptq"):
        vllm_parts.append("--quantization awq_marlin")
    elif q_low in ("w8a16", "int8"):
        vllm_parts.append("--quantization fp8" if device.supports_fp8 else "--quantization bitsandbytes")
    if getattr(cfg, "is_moe", False) and (ep > 1 or tp * dp >= 4):
        vllm_parts.append("--enable-expert-parallel")

    # SGLang command
    sglang_parts = [
        "python -m sglang.launch_server",
        f"--model-path {ref}",
        f"--tp {tp}",
        f"--context-length {ctx_len}",
        "--mem-fraction-static 0.88",
        "--chunked-prefill-size 8192",
    ]
    if q_low == "fp8":
        sglang_parts.append("--quantization fp8")
        if device.supports_fp8:
            sglang_parts.append("--kv-cache-dtype fp8_e5m2")
    elif q_low in ("w4a16", "int4"):
        sglang_parts.append("--quantization awq_marlin")
    if getattr(cfg, "is_moe", False) and (ep > 1 or tp >= 4):
        sglang_parts.append(f"--ep-size {max(ep, tp)}")

    # llama.cpp command (handles local GPU + MoE host-RAM offload)
    off = offload_report
    if off is None and getattr(cfg, "is_moe", False) and n_gpu == 1 and not slo.get("fits_vram", True):
        off = analyze_moe_offload_placement(
            cfg,
            device,
            quant=q_low,
            prompt_len=prompt_len,
            gen_len=gen_len,
            host_ram_gb=host_ram_gb,
            host_bw_gbs=host_bw_gbs,
        )
    gguf_name = ref if ref.lower().endswith(".gguf") else f"{ref.replace('/', '_')}-{q_low.upper()}.gguf"
    llama_parts = [
        "llama-server",
        f"-m {gguf_name}",
        f"-c {ctx_len}",
        f"--parallel {min(max_num_seqs, 16)}",
        "-fa on",
    ]
    pinned_fits = bool(
        off is not None
        and off.get("fits_tiered_vram_plus_host", False)
        and int(off.get("host_offloaded_expert_layers", 0)) > 0
    )
    if slo.get("fits_vram", False):
        llama_parts.append("-ngl 999")
    elif pinned_fits and getattr(cfg, "is_moe", False):
        llama_parts.extend(["-ngl 999", '-ot ".ffn_.*_exps.=CPU"'])
    else:
        # Estimate partial layer offload fraction that fits inside usable VRAM
        probe = analyze_llm_generation(cfg, device, prompt_len=prompt_len, gen_len=gen_len, batch_size=1, quant=q_low)
        w_gib = max(0.1, float(probe["vram_weights_GB"]) * 1e9 / float(1024**3))
        u_gib = max(0.0, device.usable_vram_bytes(reserve_gib=1.5) / float(1024**3))
        ngl = max(0, min(int(getattr(cfg, "n_layers", 32)), int(math.floor(int(getattr(cfg, "n_layers", 32)) * (u_gib / w_gib)))))
        llama_parts.append(f"-ngl {ngl}")
    if q_low in ("fp8", "w8a16", "w4a16"):
        llama_parts.extend(["-ctk q8_0", "-ctv q8_0"])

    # torchrun FSDP2 / Megatron-style training template
    train_parts = [
        f"torchrun --nproc_per_node={n_gpu} train.py",
        f"--model {ref}",
        f"--tp {tp}",
        f"--pp {pp}",
        f"--dp {max(1, dp)}",
        "--bf16",
        "--activation-checkpointing",
    ]
    if n_gpu > 1 and dp > 1:
        train_parts.append("--fsdp2")
    if getattr(cfg, "is_moe", False) and ep > 1:
        train_parts.append(f"--ep {ep}")

    notes: list[str] = []
    if slo.get("recommended_mode") == "pd_disaggregated" and slo.get("pd_disaggregated_best"):
        pd = slo["pd_disaggregated_best"]
        notes.append(
            f"PD disaggregation recommended: dedicate {pd['prefill_gpus']} GPU(s) to Prefill and {pd['decode_gpus']} GPU(s) to Decode ({pd['output_tok_per_s']:.0f} out tok/s, ${pd['usd_per_1m_output_tokens']:.3f}/1M out tok)."
        )
    if off is not None and not slo.get("fits_vram", False) and pinned_fits:
        notes.append(
            f"MoE expert offload fits VRAM ({off['pinned_backbone_and_kv_GiB']:.1f} GiB pinned + {off['routed_expert_pool_GiB']:.1f} GiB experts on host RAM -> ceiling {off['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s)."
        )

    return {
        "model": ref,
        "device": f"{n_gpu}x{device.name}" if n_gpu > 1 else device.name,
        "quant": q_low,
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "ep": ep,
        "vllm": " ".join(vllm_parts),
        "sglang": " ".join(sglang_parts),
        "llama_cpp": " ".join(llama_parts),
        "torchrun": " ".join(train_parts),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib ONNX Protobuf Wire Reader & Roofline Analyzer
# ---------------------------------------------------------------------------


def _pb_read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
        if shift > 70:
            raise ValueError("malformed protobuf varint")
    raise ValueError("truncated protobuf varint")


def _pb_iter_fields(buf: memoryview) -> list[tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    out: list[tuple[int, int, Any]] = []
    while pos < n:
        tag, pos = _pb_read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _pb_read_varint(buf, pos)
            out.append((field_no, wire_type, val))
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("truncated 64-bit protobuf field")
            out.append((field_no, wire_type, bytes(buf[pos : pos + 8])))
            pos += 8
        elif wire_type == 2:
            ln, pos = _pb_read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("truncated length-delimited protobuf field")
            out.append((field_no, wire_type, buf[pos : pos + ln]))
            pos += ln
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("truncated 32-bit protobuf field")
            out.append((field_no, wire_type, bytes(buf[pos : pos + 4])))
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
    return out


_ONNX_DTYPE_BYTES = {
    1: 4.0,   # FLOAT
    2: 1.0,   # UINT8
    3: 1.0,   # INT8
    5: 2.0,   # INT16
    6: 4.0,   # INT32
    7: 8.0,   # INT64
    10: 2.0,  # FLOAT16
    11: 8.0,  # DOUBLE
    16: 2.0,  # BFLOAT16
    17: 1.0,  # FLOAT8E4M3FN
    19: 1.0,  # FLOAT8E5M2
}


def _pb_parse_tensor_shape(buf: memoryview, batch_fallback: int = 1) -> tuple[int, ...]:
    dims: list[int] = []
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:  # Dimension
            dim_v = batch_fallback if not dims else 1
            for dfno, dwtype, dval in _pb_iter_fields(val):
                if dfno == 1 and dwtype == 0:  # dim_value
                    dim_v = max(1, int(dval))
            dims.append(dim_v)
    return tuple(dims)


def _pb_parse_value_info(buf: memoryview, batch_fallback: int = 1) -> tuple[str, tuple[int, ...], float]:
    name = ""
    shape: tuple[int, ...] = ()
    elem_bytes = 4.0
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 2 and wtype == 2:  # TypeProto
            for tfno, twtype, tval in _pb_iter_fields(val):
                if tfno == 1 and twtype == 2:  # TensorTypeProto
                    for ttfno, ttwtype, ttval in _pb_iter_fields(tval):
                        if ttfno == 1 and ttwtype == 0:
                            elem_bytes = _ONNX_DTYPE_BYTES.get(int(ttval), 4.0)
                        elif ttfno == 2 and ttwtype == 2:
                            shape = _pb_parse_tensor_shape(ttval, batch_fallback=batch_fallback)
    return name, shape, elem_bytes


def _pb_parse_initializer(buf: memoryview) -> tuple[str, tuple[int, ...], float]:
    dims: list[int] = []
    dtype_id = 1
    name = ""
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 0:
            dims.append(max(1, int(val)))
        elif fno == 1 and wtype == 2:
            # Packed repeated int64 dims
            p = 0
            while p < len(val):
                d, p = _pb_read_varint(val, p)
                dims.append(max(1, int(d)))
        elif fno == 2 and wtype == 0:
            dtype_id = int(val)
        elif fno == 8 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
    return name, tuple(dims), _ONNX_DTYPE_BYTES.get(dtype_id, 4.0)


def _pb_parse_node(buf: memoryview) -> dict[str, Any]:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    attrs: dict[str, Any] = {}
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            inputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif fno == 2 and wtype == 2:
            outputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif fno == 3 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 4 and wtype == 2:
            op_type = bytes(val).decode("utf-8", errors="replace")
        elif fno == 5 and wtype == 2:
            a_name = ""
            a_int = None
            a_ints: list[int] = []
            for afno, awtype, aval in _pb_iter_fields(val):
                if afno == 1 and awtype == 2:
                    a_name = bytes(aval).decode("utf-8", errors="replace")
                elif afno == 3 and awtype == 0:
                    a_int = int(aval)
                elif afno == 7 and awtype == 0:
                    a_ints.append(int(aval))
                elif afno == 7 and awtype == 2:
                    p = 0
                    while p < len(aval):
                        iv, p = _pb_read_varint(aval, p)
                        a_ints.append(int(iv))
            if a_name:
                attrs[a_name] = a_ints if a_ints else a_int
    return {"name": name or op_type, "op_type": op_type, "inputs": inputs, "outputs": outputs, "attrs": attrs}


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for d in shape:
        out *= max(1, int(d))
    return out


def inspect_onnx_file(path: str | Path, *, batch_override: int = 1) -> dict[str, Any]:
    """Parse an `.onnx` model file with pure stdlib protobuf decoding (zero `onnx` package required)."""
    raw = Path(path).read_bytes()
    mv = memoryview(raw)
    ir_version = 0
    producer = ""
    graph_buf: memoryview | None = None
    for fno, wtype, val in _pb_iter_fields(mv):
        if fno == 1 and wtype == 0:
            ir_version = int(val)
        elif fno == 2 and wtype == 2:
            producer = bytes(val).decode("utf-8", errors="replace")
        elif fno == 7 and wtype == 2:
            graph_buf = val
    if graph_buf is None:
        raise ValueError(f"ONNX file {path} contains no GraphProto (field 7)")

    nodes: list[dict[str, Any]] = []
    graph_name = Path(path).stem
    initializers: dict[str, tuple[tuple[int, ...], float]] = {}
    inputs: dict[str, tuple[tuple[int, ...], float]] = {}
    outputs: dict[str, tuple[tuple[int, ...], float]] = {}
    value_infos: dict[str, tuple[tuple[int, ...], float]] = {}

    for fno, wtype, val in _pb_iter_fields(graph_buf):
        if fno == 1 and wtype == 2:
            nodes.append(_pb_parse_node(val))
        elif fno == 2 and wtype == 2:
            graph_name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 5 and wtype == 2:
            nm, sh, eb = _pb_parse_initializer(val)
            if nm:
                initializers[nm] = (sh, eb)
        elif fno == 11 and wtype == 2:
            nm, sh, eb = _pb_parse_value_info(val, batch_fallback=batch_override)
            if nm:
                inputs[nm] = (sh, eb)
        elif fno == 12 and wtype == 2:
            nm, sh, eb = _pb_parse_value_info(val, batch_fallback=batch_override)
            if nm:
                outputs[nm] = (sh, eb)
        elif fno == 13 and wtype == 2:
            nm, sh, eb = _pb_parse_value_info(val, batch_fallback=batch_override)
            if nm:
                value_infos[nm] = (sh, eb)

    # Remove initializers listed in graph inputs (legacy ONNX IR <= 3 style)
    act_inputs = {k: v for k, v in inputs.items() if k not in initializers}
    total_params = sum(_prod(sh) for sh, _ in initializers.values())
    total_param_bytes = sum(int(round(_prod(sh) * eb)) for sh, eb in initializers.values())
    op_hist: dict[str, int] = {}
    for nd in nodes:
        ot = nd["op_type"]
        op_hist[ot] = op_hist.get(ot, 0) + 1

    return {
        "path": str(path),
        "graph_name": graph_name,
        "ir_version": ir_version,
        "producer": producer,
        "n_nodes": len(nodes),
        "n_initializers": len(initializers),
        "total_params": total_params,
        "total_param_bytes": total_param_bytes,
        "inputs": {k: list(v[0]) for k, v in act_inputs.items()},
        "outputs": {k: list(v[0]) for k, v in outputs.items()},
        "op_histogram": op_hist,
        "_nodes": nodes,
        "_initializers": initializers,
        "_value_shapes": {**initializers, **inputs, **value_infos, **outputs},
    }


_ONNX_VIEW_OPS = frozenset({"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Identity", "Slice", "CastLike"})
_ONNX_NORM_OPS = frozenset({"LayerNormalization", "SimplifiedLayerNormalization", "BatchNormalization", "GroupNormalization", "RMSNormalization"})
_ONNX_SFU_OPS = frozenset({"Softmax", "Gelu", "FastGelu", "Sigmoid", "Tanh", "Exp", "Sqrt", "Erf", "Silu", "Swish"})


def analyze_onnx_file(
    path: str | Path,
    gpu: GPU | str | None = None,
    *,
    dtype: str = "bf16",
    batch_override: int = 1,
    phase: str = "forward",
) -> dict[str, Any]:
    """Trace an `.onnx` model into a `ComputeDAG` and compute Roofline + 5-wall microarch bounds (zero GPU)."""
    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    info = inspect_onnx_file(path, batch_override=batch_override)
    shapes: dict[str, tuple[tuple[int, ...], float]] = dict(info["_value_shapes"])
    inits = info["_initializers"]
    b_dt = float(dtype_bytes(dtype))

    op_nodes: list[OpNode] = []
    producer_of: dict[str, int] = {}
    n_views = 0

    for idx, nd in enumerate(info["_nodes"]):
        ot = str(nd["op_type"])
        in_names = [x for x in nd["inputs"] if x]
        out_names = [x for x in nd["outputs"] if x]
        attrs = nd["attrs"]

        if ot in _ONNX_VIEW_OPS:
            n_views += 1
            if in_names and in_names[0] in shapes and out_names:
                out_sh = shapes.get(out_names[0], shapes[in_names[0]])
                shapes[out_names[0]] = out_sh
                if in_names[0] in producer_of:
                    producer_of[out_names[0]] = producer_of[in_names[0]]
            continue

        in_shapes = [shapes.get(nm, ((1,), b_dt))[0] for nm in in_names]
        # Shape propagation fallback when intermediate ValueInfo is missing
        out_sh = shapes.get(out_names[0], ((), b_dt))[0] if out_names else ()
        flops = 0.0
        kind = "pointwise"
        op_meta: dict[str, Any] = {}

        if ot in ("Gemm", "MatMul", "MatMulInteger", "QLinearMatMul"):
            kind = "gemm"
            a_sh = in_shapes[0] if len(in_shapes) > 0 else (1, 1)
            b_sh = in_shapes[1] if len(in_shapes) > 1 else (1, 1)
            trans_a = bool(attrs.get("transA", 0))
            trans_b = bool(attrs.get("transB", 0))
            if len(a_sh) >= 2 and len(b_sh) >= 2:
                m_dim = a_sh[-1] if trans_a else _prod(a_sh[:-1])
                k_dim = a_sh[-2] if trans_a else a_sh[-1]
                n_dim = b_sh[-2] if trans_b else b_sh[-1]
                if not out_sh:
                    out_sh = (*a_sh[:-1], n_dim) if not trans_a else (m_dim, n_dim)
                flops = float(2 * m_dim * k_dim * n_dim)
                op_meta = {"M": int(m_dim), "K": int(k_dim), "N": int(n_dim)}
        elif ot in ("Conv", "ConvTranspose"):
            kind = "conv"
            x_sh = in_shapes[0] if len(in_shapes) > 0 else (1, 1, 1, 1)
            w_sh = in_shapes[1] if len(in_shapes) > 1 else (1, 1, 1, 1)
            groups = max(1, int(attrs.get("group", 1) or 1))
            strides = attrs.get("strides") or [1, 1]
            pads = attrs.get("pads") or [0, 0, 0, 0]
            if len(x_sh) >= 4 and len(w_sh) >= 4:
                bsz, c_in, h_in, w_in = x_sh[0], x_sh[1], x_sh[2], x_sh[3]
                c_out, k_h, k_w = (w_sh[0] if ot == "Conv" else w_sh[1] * groups), w_sh[2], w_sh[3]
                sh_s = strides[0] if isinstance(strides, list) and len(strides) >= 1 else 1
                sw_s = strides[1] if isinstance(strides, list) and len(strides) >= 2 else sh_s
                if not out_sh:
                    if ot == "Conv":
                        h_out = max(1, (h_in + (pads[0] + pads[2] if len(pads) >= 4 else 0) - k_h) // max(1, sh_s) + 1)
                        w_out = max(1, (w_in + (pads[1] + pads[3] if len(pads) >= 4 else 0) - k_w) // max(1, sw_s) + 1)
                    else:
                        h_out, w_out = h_in * sh_s, w_in * sw_s
                    out_sh = (bsz, c_out, h_out, w_out)
                flops = float(2 * _prod(out_sh) * (c_in // groups) * k_h * k_w)
                op_meta = {"M": int(_prod(out_sh) // max(1, c_out)), "N": int(c_out), "K": int((c_in // groups) * k_h * k_w)}
        elif ot in ("Attention", "MultiHeadAttention"):
            kind = "sdpa"
            x_sh = in_shapes[0] if in_shapes else (1, 128, 512)
            if not out_sh:
                out_sh = x_sh
            bsz = x_sh[0] if len(x_sh) >= 3 else 1
            seq = x_sh[1] if len(x_sh) >= 3 else (x_sh[0] if len(x_sh) >= 2 else 1)
            dim = x_sh[-1]
            flops = float(4 * bsz * seq * seq * dim)
        elif ot in _ONNX_NORM_OPS:
            kind = "norm"
            if not out_sh and in_shapes:
                out_sh = in_shapes[0]
            flops = float(6 * _prod(out_sh))
        elif ot in _ONNX_SFU_OPS:
            kind = "softmax" if ot == "Softmax" else "pointwise"
            if not out_sh and in_shapes:
                out_sh = in_shapes[0]
            flops = float((5 if ot == "Softmax" else 4) * _prod(out_sh))
        else:
            kind = "pointwise"
            if not out_sh and in_shapes:
                out_sh = in_shapes[0]
            flops = float(max(1, _prod(out_sh)))

        if out_names and out_sh:
            shapes[out_names[0]] = (out_sh, b_dt)

        in_bytes = 0.0
        param_bytes = 0.0
        for nm in in_names:
            sh_i, _eb = shapes.get(nm, ((1,), b_dt))
            nb = float(_prod(sh_i)) * b_dt
            if nm in inits:
                param_bytes += nb
            else:
                in_bytes += nb
        out_bytes = float(_prod(out_sh)) * b_dt if out_sh else 0.0

        preds = tuple(sorted({producer_of[nm] for nm in in_names if nm in producer_of}))
        node_id = len(op_nodes)
        q_fwd = in_bytes + param_bytes + out_bytes
        act_save = out_bytes if kind in ("gemm", "conv", "sdpa", "norm") else 0.0
        op_nodes.append(
            OpNode(
                id=node_id,
                name=f"onnx.{ot}",
                kind=kind,
                W_fwd=flops,
                W_bwd_dx=flops if kind in ("gemm", "conv", "sdpa") else flops * 0.5,
                W_bwd_dw=flops if (kind in ("gemm", "conv") and param_bytes > 0) else 0.0,
                Q_fwd=q_fwd,
                Q_bwd_store=q_fwd * 1.5,
                Q_bwd_remat=q_fwd * 2.0,
                act_save_bytes=act_save,
                parents=preds,
                attrs=op_meta,
            )
        )
        for nm in out_names:
            producer_of[nm] = node_id

    dag = ComputeDAG(
        name=info["graph_name"],
        dtype=dtype,
        nodes=op_nodes,
        input_bytes=sum(float(_prod(sh)) * b_dt for sh in info["inputs"].values()),
        output_bytes=sum(float(_prod(sh)) * b_dt for sh in info["outputs"].values()),
        param_bytes=float(info["total_params"]) * b_dt,
    )
    ev_phase = "forward" if phase in ("fwd", "forward") else phase
    bnds = evaluate_dag_bounds(dag, device, phase=ev_phase)
    uarch = evaluate_microarch_dag(dag, device, phase=ev_phase)
    return {
        "model": info["graph_name"],
        "format": "onnx",
        "device": device.name,
        "dtype": dtype,
        "n_nodes": info["n_nodes"],
        "n_compute_nodes": len(op_nodes),
        "n_view_nodes": n_views,
        "total_params": info["total_params"],
        "inputs": info["inputs"],
        "outputs": info["outputs"],
        "op_histogram": info["op_histogram"],
        "W_GFLOP": round(float(bnds["W_tot_GFLOP"]), 4),
        "Q_min_MB": round(float(bnds["Q_min_io_MB"]), 4),
        "T_abs_floor_us": round(float(bnds["T_abs_floor_us"]), 3),
        "T_microarch_us": round(float(uarch["T_microarch_floor_us"]), 3),
        "wave_efficiency": round(float(uarch["wave_efficiency"]), 4),
        "dominant_wall": uarch["dominant_wall"],
        "fits_vram": bool(uarch["fits_in_vram"]),
        "dag": dag,
    }


# ---------------------------------------------------------------------------
# 3. TorchInductor `output_code.py` Fusion-Break Diff vs. Canonical G*
# ---------------------------------------------------------------------------


_INDUCTOR_CALL_RE = re.compile(
    r"(?:^|\s)(triton_(?:poi|red|per|tem)_fused_[A-Za-z0-9_]+|extern_kernels\.[A-Za-z0-9_]+)(?:\.run)?\s*\("
)
_INDUCTOR_ALLOC_RE = re.compile(
    r"empty_strided(?:_cuda|_cpu)?\(\(([^)]+)\)\s*,\s*\([^)]*\)\s*,\s*torch\.([a-z0-9_]+)"
)


def parse_inductor_code(source_or_path: str | Path) -> dict[str, Any]:
    """Parse TorchInductor `output_code.py` (or a `TORCH_COMPILE_DEBUG` folder) to extract realized kernels and fusion breaks."""
    src_text = ""
    src_path = ""
    if isinstance(source_or_path, Path) or (isinstance(source_or_path, str) and os.path.exists(source_or_path)):
        p = Path(source_or_path)
        if p.is_dir():
            cands = sorted(p.rglob("output_code.py"))
            if not cands:
                raise FileNotFoundError(f"no output_code.py found under {p}")
            p = cands[0]
        src_path = str(p)
        src_text = p.read_text(encoding="utf-8", errors="replace")
    else:
        src_text = str(source_or_path)

    # Inspect `def call(args):` body if present, otherwise scan whole snippet
    call_start = src_text.find("def call(")
    body = src_text[call_start:] if call_start >= 0 else src_text

    kernels: list[dict[str, Any]] = []
    for ln_no, line in enumerate(body.splitlines(), start=1):
        m = _INDUCTOR_CALL_RE.search(line)
        if m:
            kname = m.group(1)
            ktype = "extern" if kname.startswith("extern_kernels.") else kname.split("_")[1]
            kernels.append({"line": ln_no, "kernel": kname, "kind": ktype})

    intermediate_bytes = 0.0
    n_allocs = 0
    for m in _INDUCTOR_ALLOC_RE.finditer(body):
        dims_str, dt_name = m.group(1), m.group(2)
        dims = [int(x.strip()) for x in dims_str.split(",") if x.strip().isdigit()]
        if dims:
            intermediate_bytes += float(_prod(dims)) * float(dtype_bytes(dt_name))
            n_allocs += 1

    # Detect consecutive Triton fusion breaks (backwards-compatible) + separate extern GEMM epilogue candidates
    fusion_breaks: list[dict[str, Any]] = []
    extern_epilogue_candidates: list[dict[str, Any]] = []
    for i in range(len(kernels) - 1):
        a, b = kernels[i], kernels[i + 1]
        if a["kind"] in ("poi", "red", "per") and b["kind"] in ("poi", "red", "per"):
            if a["kind"] == "poi" and b["kind"] in ("red", "per"):
                reason = "pointwise_to_reduction_axis_or_multi_consumer_break"
            elif a["kind"] in ("red", "per") and b["kind"] == "poi":
                reason = "reduction_epilogue_not_fused_into_producer"
            else:
                reason = "consecutive_triton_elementwise_or_reduction_unfused"
            fusion_breaks.append(
                {
                    "line": b["line"],
                    "prev_kernel": a["kernel"],
                    "next_kernel": b["kernel"],
                    "reason": reason,
                }
            )
        elif a["kind"] == "extern" and b["kind"] == "poi":
            extern_epilogue_candidates.append(
                {
                    "line": b["line"],
                    "prev_kernel": a["kernel"],
                    "next_kernel": b["kernel"],
                    "reason": "extern_gemm_epilogue_not_fused (candidate for cuBLASLt/CUTLASS EVT or Triton GEMM epilogue)",
                }
            )

    return {
        "source": src_path or "<inline>",
        "n_kernels": len(kernels),
        "n_triton_kernels": sum(1 for k in kernels if k["kind"] != "extern"),
        "n_extern_kernels": sum(1 for k in kernels if k["kind"] == "extern"),
        "n_intermediate_allocs": n_allocs,
        "intermediate_alloc_MB": round(intermediate_bytes / 1e6, 4),
        "n_fusion_breaks": len(fusion_breaks),
        "fusion_breaks": fusion_breaks,
        "extern_epilogue_candidates": extern_epilogue_candidates,
        "kernels": kernels,
    }


def analyze_inductor_gap(
    model: nn.Module,
    example_input: Any,
    inductor_source: str | Path,
    gpu: GPU | str | None = None,
    *,
    dtype: str = "bf16",
) -> dict[str, Any]:
    """Compare realized TorchInductor `output_code.py` kernels/spills against Proofline's canonical optimal `G*`."""
    from .canonical import canonical_report

    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    from .ptx_perf import inspect_inductor_kernels

    ind = parse_inductor_code(inductor_source)
    ind_kernels = inspect_inductor_kernels(inductor_source, device=device)
    canon = canonical_report(model, example_input, gpu=device, dtype=dtype, phase="fwd")
    canon_nodes = int(
        canon.get("n_canonical_nodes")
        or canon.get("canonical_nodes")
        or (canon.get("canonical_stats") or {}).get("canonical_nodes")
        or canon.get("n_nodes", 1)
    )
    extra_launches = max(0, int(ind["n_kernels"]) - canon_nodes)
    extra_launch_us = float(extra_launches) * float(device.tau_graph) * 1e6
    canon_q_mb = float(canon["Q_canonical_min_MB"])
    extra_spill_mb = max(0.0, float(ind["intermediate_alloc_MB"]) * 2.0 - canon_q_mb)
    extra_spill_us = (extra_spill_mb * 1e6 / max(float(device.BW), 1e-9)) * 1e6
    est_inductor_overhead_us = extra_launch_us + extra_spill_us
    t_canon_us = float(canon.get("T_canonical_abs_us", canon.get("T_canonical_stage_us", 0.0)))

    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "inductor_kernels": ind["n_kernels"],
        "canonical_optimal_nodes": canon_nodes,
        "extra_kernel_launches": extra_launches,
        "n_fusion_breaks": ind["n_fusion_breaks"],
        "fusion_breaks": ind["fusion_breaks"],
        "extern_epilogue_candidates": ind["extern_epilogue_candidates"],
        "inductor_intermediate_alloc_MB": ind["intermediate_alloc_MB"],
        "canonical_Q_min_MB": round(canon_q_mb, 4),
        "T_canonical_floor_us": round(t_canon_us, 3),
        "est_inductor_fusion_gap_us": round(est_inductor_overhead_us, 3),
        "breakdown_us": {
            "extra_launch_us": round(extra_launch_us, 3),
            "extra_hbm_spill_us": round(extra_spill_us, 3),
        },
        "triton_kernel_details": ind_kernels["kernels"],
    }


# ---------------------------------------------------------------------------
# 4. Pre-GPU `@triton.jit` Kernel Static Roofline & Occupancy Linter
# ---------------------------------------------------------------------------


def lint_triton_kernel(
    kernel_obj: Any,
    *,
    grid: int | tuple[int, ...] = (128,),
    block_sizes: dict[str, int] | None = None,
    tensor_bytes_read: float | None = None,
    tensor_bytes_written: float | None = None,
    dtype: str = "bf16",
    gpu: GPU | str | None = None,
    verify_symbolic: bool = True,
    max_dim: int = 131072,
) -> dict[str, Any]:
    """Static pre-GPU Roofline, SM-wave, SMEM-tile, coalescing, and optional Z3 symbolic safety audit for a `@triton.jit` kernel."""
    from .ptx_verify import _extract_triton_ast_unwrapped

    if not isinstance(verify_symbolic, bool):
        raise ValueError(f"verify_symbolic must be a bool, got {verify_symbolic!r}")
    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim <= 0:
        raise ValueError(f"max_dim must be a positive integer, got {max_dim!r}")

    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    # Always resolve source strictly from the unwrapped kernel `jf`, never an outer wrapper's `_src`! (#72 #6)
    jf, meta_defaults, fn_def, parsed_fn_name = _extract_triton_ast_unwrapped(kernel_obj)

    meta = dict(meta_defaults)
    if block_sizes:
        meta.update({str(k): int(v) for k, v in block_sizes.items()})

    # Count static AST ops inside kernel body
    n_loads = 0
    n_unmasked_loads = 0
    n_stores = 0
    n_dots = 0
    n_atomics = 0
    n_sfu = 0
    n_reduce = 0
    loop_mult = 1
    warnings: list[dict[str, str]] = []

    sfu_names = {"exp", "exp2", "log", "log2", "rsqrt", "sqrt", "sin", "cos", "sigmoid", "tanh", "erf"}
    if fn_def is not None:
        for node in ast.walk(fn_def):
            if isinstance(node, ast.For):
                loop_mult = max(loop_mult, 4)
            if isinstance(node, ast.Call):
                fn = node.func
                cname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if cname == "load":
                    n_loads += 1
                    has_mask = len(node.args) >= 2 or any(kw.arg == "mask" for kw in node.keywords)
                    if not has_mask:
                        n_unmasked_loads += 1
                elif cname == "store":
                    n_stores += 1
                elif cname == "dot":
                    n_dots += 1
                elif cname.startswith("atomic_"):
                    n_atomics += 1
                elif cname in sfu_names:
                    n_sfu += 1
                elif cname in ("sum", "max", "min"):
                    n_reduce += 1

    # Grid & SM wave quantization
    if isinstance(grid, int):
        n_programs = max(1, int(grid))
    else:
        n_programs = max(1, _prod(grid))
    n_sm = max(1, int(device.sm_count))
    waves = int(math.ceil(float(n_programs) / float(n_sm)))
    wave_eff = float(n_programs) / float(waves * n_sm)

    # Tile geometry & SMEM pressure estimate
    bm = int(meta.get("BLOCK_M", meta.get("BLOCK_SIZE_M", meta.get("BLOCK_SIZE", 128))))
    bn = int(meta.get("BLOCK_N", meta.get("BLOCK_SIZE_N", 128 if n_dots > 0 else 1)))
    bk = int(meta.get("BLOCK_K", meta.get("BLOCK_SIZE_K", 32 if n_dots > 0 else 1)))
    num_stages = int(meta.get("num_stages", 3 if n_dots > 0 else 1))
    b_dt = float(dtype_bytes(dtype))

    if n_dots > 0:
        est_smem_kb = (float(bm * bk + bk * bn) * b_dt * float(max(1, num_stages))) / 1024.0
        flops_per_prog = float(n_dots * loop_mult * 2 * bm * bn * bk)
        bytes_per_prog = float(max(1, n_loads) * (bm * bk + bk * bn) * loop_mult + max(1, n_stores) * bm * bn) * b_dt
    else:
        tile_elems = bm * max(1, bn)
        est_smem_kb = float(tile_elems) * b_dt / 1024.0
        flops_per_prog = float((n_sfu * 4 + n_reduce * 2 + max(1, n_loads)) * tile_elems * loop_mult)
        bytes_per_prog = float((max(1, n_loads) + max(1, n_stores)) * tile_elems) * b_dt

    total_flops = flops_per_prog * float(n_programs)
    total_bytes = (
        float(tensor_bytes_read or 0.0) + float(tensor_bytes_written or 0.0)
        if (tensor_bytes_read is not None or tensor_bytes_written is not None)
        else bytes_per_prog * float(n_programs)
    )
    ai = total_flops / max(total_bytes, 1.0)
    f_eff = float(device.peak_flops(dtype)) if n_dots > 0 else float(device.peak_flops("fp32"))
    ridge_ai = f_eff / max(float(device.BW), 1.0)

    t_comp_us = (total_flops / max(f_eff, 1e-9)) * 1e6
    t_sfu_us = (float(n_sfu * bm * max(1, bn) * loop_mult * n_programs) / max(device.sfu_flops(), 1e-9)) * 1e6
    t_mem_us = (total_bytes / max(float(device.BW), 1e-9)) * 1e6
    t_wave_us = max(t_comp_us, t_sfu_us) / max(wave_eff, 1e-6)
    t_floor_us = max(t_wave_us, t_mem_us, float(device.tau_graph) * 1e6)
    binding = max(
        {"compute_wave": t_wave_us, "memory": t_mem_us, "launch": float(device.tau_graph) * 1e6}.items(),
        key=lambda kv: kv[1],
    )[0]

    # Actionable pre-GPU lint checks
    if wave_eff < 0.75:
        warnings.append(
            {
                "code": "TRITON-WAVE",
                "severity": "high" if wave_eff < 0.5 else "medium",
                "message": f"Grid launches {n_programs} programs on {n_sm} SMs ({waves} wave(s), fill={wave_eff*100:.1f}%); tune BLOCK sizes or add split-K to lift wave fill above 85%.",
            }
        )
    if est_smem_kb > float(device.smem_per_sm_kb):
        warnings.append(
            {
                "code": "TRITON-SMEM",
                "severity": "high",
                "message": f"Estimated shared memory ({est_smem_kb:.1f} KB across num_stages={num_stages}) exceeds {device.name} per-SM limit ({device.smem_per_sm_kb:.0f} KB); lower BLOCK_K or num_stages.",
            }
        )
    for k, v in meta.items():
        if k.startswith("BLOCK") and isinstance(v, int) and v > 1 and (v & (v - 1)) != 0:
            warnings.append(
                {
                    "code": "TRITON-POW2",
                    "severity": "medium",
                    "message": f"{k}={v} is not a power of 2; Triton vector loads/MMA instructions require power-of-2 tile dims.",
                }
            )
    if n_atomics > 0:
        warnings.append(
            {
                "code": "TRITON-ATOMIC",
                "severity": "medium",
                "message": f"Kernel uses {n_atomics} global atomic op(s); serialize reduction in SRAM or use a two-stage split-K epilogue to avoid L2 atomic contention.",
            }
        )
    if n_unmasked_loads > 0:
        warnings.append(
            {
                "code": "TRITON-MASK",
                "severity": "low",
                "message": f"Found {n_unmasked_loads} `tl.load` call(s) without an explicit `mask=`; verify input dims are guaranteed multiples of BLOCK size.",
            }
        )

    kernel_name = parsed_fn_name or getattr(jf, "__name__", None) or getattr(kernel_obj, "__name__", "triton_kernel")
    symbolic_findings: list[dict[str, Any]] = []
    if not verify_symbolic:
        symbolic_status = "disabled"
    elif fn_def is None:
        symbolic_status = "unavailable"
        warnings.append(
            {
                "code": "TRITON-SYMBOLIC-UNAVAILABLE",
                "severity": "medium",
                "message": (
                    f"Requested symbolic safety audit could not run for '{kernel_name}': "
                    "Python AST source is unavailable."
                ),
            }
        )
    else:
        from .ptx_verify import _audit_triton_ast_symbolic

        symbolic_status = "checked"
        int_meta = {str(k): int(v) for k, v in meta.items() if isinstance(v, int) and not isinstance(v, bool)}
        symbolic_findings, _sym_solver, _sym_stats = _audit_triton_ast_symbolic(
            fn_def,
            kernel_name,
            meta=int_meta,
            max_dim=max_dim,
            use_z3=True,
            grid=grid,
        )
        seen_warn = {(w["code"], w["message"]) for w in warnings}
        for sf in symbolic_findings:
            if sf.get("severity") == "high":
                w_key = (str(sf["code"]), str(sf["message"]))
                if w_key not in seen_warn:
                    seen_warn.add(w_key)
                    warnings.append(
                        {
                            "code": str(sf["code"]),
                            "severity": str(sf["severity"]),
                            "message": str(sf["message"]),
                        }
                    )

    return {
        "kernel": kernel_name,
        "device": device.name,
        "dtype": dtype,
        "n_programs": n_programs,
        "sm_count": n_sm,
        "waves": waves,
        "wave_efficiency": round(wave_eff, 4),
        "ast_counts": {
            "loads": n_loads,
            "stores": n_stores,
            "dots": n_dots,
            "atomics": n_atomics,
            "sfu": n_sfu,
            "reduces": n_reduce,
        },
        "est_smem_kb": round(est_smem_kb, 2),
        "smem_limit_kb": float(device.smem_per_sm_kb),
        "arithmetic_intensity": round(ai, 2),
        "device_ridge_ai": round(ridge_ai, 2),
        "binding": binding,
        "T_floor_us": round(t_floor_us, 3),
        "warnings": warnings,
        "symbolic_status": symbolic_status,
        "symbolic_findings": symbolic_findings,
    }


# ---------------------------------------------------------------------------
# 5. Calibrated Predicted-vs-Measured Validation Scorecard & Profile Submit
# ---------------------------------------------------------------------------


_REFERENCE_MEASURED_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "workload": "GEMM (4096^3, bf16)",
        "spec_preset": "rtx5090",
        "cal_preset": "rtx5090_measured",
        "dtype": "bf16",
        "W_GFLOP": 137.439,
        "Q_MB": 100.663,
        "stages": 1,
        "measured_us": 702.3,
        "source": "RTX 5090 sm120 cuBLAS calibration",
    },
    {
        "workload": "GEMM (4096^3, fp32)",
        "spec_preset": "rtx5090",
        "cal_preset": "rtx5090_measured",
        "dtype": "fp32",
        "W_GFLOP": 137.439,
        "Q_MB": 201.327,
        "stages": 1,
        "measured_us": 1446.7,
        "source": "RTX 5090 sm120 FP32 calibration",
    },
    {
        "workload": "GDDR7 STREAM Copy (512 MB)",
        "spec_preset": "rtx5090",
        "cal_preset": "rtx5090_measured",
        "dtype": "bf16",
        "W_GFLOP": 0.0,
        "Q_MB": 1024.0,
        "stages": 1,
        "measured_us": 679.0,
        "source": "RTX 5090 sm120 GDDR7 calibration",
    },
    {
        "workload": "GEMM (4096^3, bf16)",
        "spec_preset": "apple_m4_pro",
        "cal_preset": "apple_m4_pro_measured",
        "dtype": "bf16",
        "W_GFLOP": 137.439,
        "Q_MB": 100.663,
        "stages": 1,
        "measured_us": 22956.0,
        "source": "profiles/apple-m4-pro.json (Issue #2, 16-core MPS)",
    },
    {
        "workload": "Unified Memory Copy (256 MB)",
        "spec_preset": "apple_m4_pro",
        "cal_preset": "apple_m4_pro_measured",
        "dtype": "bf16",
        "W_GFLOP": 0.0,
        "Q_MB": 512.0,
        "stages": 1,
        "measured_us": 2398.3,
        "source": "profiles/apple-m4-pro.json (Issue #2, 213.5 GB/s)",
    },
    {
        "workload": "GEMM (4096^3, bf16)",
        "spec_preset": "apple_m3",
        "cal_preset": "apple_m3_measured",
        "dtype": "bf16",
        "W_GFLOP": 137.439,
        "Q_MB": 100.663,
        "stages": 1,
        "measured_us": 54217.0,
        "source": "profiles/apple-m3.json (PR #1, 10-core MPS)",
    },
    {
        "workload": "Unified Memory Copy (256 MB)",
        "spec_preset": "apple_m3",
        "cal_preset": "apple_m3_measured",
        "dtype": "bf16",
        "W_GFLOP": 0.0,
        "Q_MB": 512.0,
        "stages": 1,
        "measured_us": 5967.4,
        "source": "profiles/apple-m3.json (PR #1, 85.8 GB/s)",
    },
)


def get_validation_scorecard() -> dict[str, Any]:
    """Compare vendor datasheet Roofline floors vs. real measured wall-clock across verified hardware profiles."""
    rows: list[dict[str, Any]] = []
    attain_list: list[float] = []
    spec_errs: list[float] = []
    for item in _REFERENCE_MEASURED_BENCHMARKS:
        spec_dev = GPU_PRESETS[item["spec_preset"]]
        cal_dev = GPU_PRESETS[item["cal_preset"]]
        dt = item["dtype"]
        t_spec_us = max(
            (float(item["W_GFLOP"]) * 1e9 / max(float(spec_dev.peak_flops(dt)), 1e-9)) * 1e6,
            (float(item["Q_MB"]) * 1e6 / max(float(spec_dev.BW), 1e-9)) * 1e6,
            float(item["stages"]) * float(spec_dev.tau_graph) * 1e6,
        )
        t_cal_us = max(
            (float(item["W_GFLOP"]) * 1e9 / max(float(cal_dev.peak_flops(dt)), 1e-9)) * 1e6,
            (float(item["Q_MB"]) * 1e6 / max(float(cal_dev.BW), 1e-9)) * 1e6,
            float(item["stages"]) * float(cal_dev.tau_graph) * 1e6,
        )
        t_meas_us = float(item["measured_us"])
        eff_pct = 100.0 * t_spec_us / max(t_meas_us, 1e-9)
        err_spec_pct = abs(t_spec_us - t_meas_us) / max(t_meas_us, 1e-9) * 100.0
        attain_list.append(eff_pct)
        spec_errs.append(err_spec_pct)
        rows.append(
            {
                "workload": item["workload"],
                "device": spec_dev.name,
                "T_spec_floor_us": round(t_spec_us, 2),
                "T_cal_floor_us": round(t_cal_us, 2),
                "T_measured_us": round(t_meas_us, 2),
                "roofline_attainment_pct": round(eff_pct, 1),
                "spec_gap_pct": round(err_spec_pct, 1),
                "source": item["source"],
            }
        )
    return {
        "n_benchmarks": len(rows),
        "mean_datasheet_attainment_pct": round(sum(attain_list) / max(1, len(attain_list)), 1),
        "mean_datasheet_gap_pct": round(sum(spec_errs) / max(1, len(spec_errs)), 1),
        "rows": rows,
    }


def format_profile_submission(profile_path: str | Path) -> dict[str, Any]:
    """Sanitize a calibrated profile JSON and generate a GitHub submission snippet for `profiles/`."""
    from .calibrate import load_profile

    p = Path(profile_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    gpu, a0, _ = load_profile(str(p))

    # Strip any local paths / hostnames from submission payload
    safe_keys = (
        "device_name",
        "backend",
        "vendor",
        "arch",
        "sm_count",
        "sram_bytes",
        "smem_per_sm_kb",
        "vram_gb",
        "vram_unit",
        "vram_detected",
        "usable_vram_gb",
        "unified_memory",
        "F",
        "F_bf16",
        "F_fp16",
        "F_fp32",
        "F_sfu",
        "BW",
        "bw_kernel",
        "tau_graph",
        "tau_eager",
        "tensor_gemm_dtype",
        "torch_version",
    )
    for req_k in ("F", "BW"):
        rv = raw.get(req_k)
        if rv is None or isinstance(rv, bool) or not math.isfinite(float(rv)):
            raise ValueError(f"profile {p!r} has invalid or non-finite required field {req_k!r}: {rv!r}")
    if "t" not in raw and "tau_eager" not in raw:
        raise ValueError(f"profile {p!r} missing required timing field 't' or 'tau_eager'")
    for tk in ("t", "tau_eager", "tau_graph"):
        if tk in raw:
            tv = raw[tk]
            if tv is None or isinstance(tv, bool) or not math.isfinite(float(tv)):
                raise ValueError(f"profile {p!r} has invalid or non-finite timing field {tk!r}: {tv!r}")

    def _sanitize_json_val(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: _sanitize_json_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_sanitize_json_val(val) for val in v]
        return v

    sanitized = {k: _sanitize_json_val(raw[k]) for k in safe_keys if k in raw}
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.name.lower()).strip("-") or "custom-device"
    suggested_file = f"profiles/{slug}.json"
    markdown = (
        f"### Hardware Calibration Profile: `{gpu.name}`\n\n"
        f"- Suggested path: `{suggested_file}`\n"
        f"- Summary: `{gpu}` | SMs/Cores={gpu.sm_count} | VRAM={gpu.vram_gb:.2f} GiB | unified={gpu.unified_memory}\n\n"
        f"```json\n{json.dumps(sanitized, indent=2, allow_nan=False)}\n```\n"
    )
    return {
        "suggested_file": suggested_file,
        "device": gpu.name,
        "sanitized_profile": sanitized,
        "github_markdown": markdown,
        "submit_url": "https://github.com/kongtou20070406/proofline/issues/new?title="
        + f"Hardware+profile:+{slug}",
    }
