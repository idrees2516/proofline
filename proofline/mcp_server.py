"""
mcp_server -- Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`proofline mcp`).

Exposes Proofline's core zero-GPU diagnostics to coding agents (Claude Code, Codex, Cursor,
Antigravity) without shelling out to fragile CLI text parsing:
  - `proofline_check`      : PyTorch module, HF config.json, GGUF, or ONNX unified diagnosis
  - `proofline_fit`        : Hardware fit, quant sweep, MoE offload, SLO Goodput, $/1M tok & launch commands
  - `proofline_diff`       : A/B model or hardware diff + regression gate
  - `proofline_advise`     : Ranked computation-graph optimization waterfall
  - `proofline_plan`       : Training saturation, LoRA/QLoRA, GRPO, and multi-GPU parallelism
  - `proofline_lint_triton`: Pre-GPU static Roofline & SM-wave audit for `@triton.jit` kernels
  - `proofline_blueprint`  : Zero-GPU Roofline kernel fusion partitioner & D2K prompt
  - `proofline_verify_ptx` : Static/symbolic PTX & Triton HB/race/deadlock, Z3, and FP error audit
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from typing import Any

from . import __version__


MCP_PROTOCOL_VERSION = "2024-11-05"


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "proofline_check",
        "description": (
            "Zero-GPU latency, VRAM, and bottleneck check for a PyTorch model spec ('file.py:Class(k=v)' or "
            "'torch.nn:Linear(4096,4096)'), local HuggingFace config.json/dir, LLM preset, .gguf, or .onnx file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Model spec, LLM preset, config.json, .gguf, or .onnx path"},
                "input_spec": {"type": "string", "description": "PyTorch input spec e.g. '1,256,512' or '1,512:long'"},
                "gpu": {"type": "string", "default": "rtx5090_measured", "description": "GPU preset (e.g. 'h200', '4xh100', 'rtx5090_measured') or profile .json"},
                "dtype": {"type": "string", "default": "bf16"},
                "prompt_len": {"type": "integer", "default": 4096},
                "gen_len": {"type": "integer", "default": 256},
                "quant": {"type": "string", "default": "w4a16"},
                "formal_z3": {"type": "boolean", "default": False},
            },
            "required": ["target"],
        },
    },
    {
        "name": "proofline_fit",
        "description": (
            "Check if an LLM/MoE (HF config.json, preset, or .gguf) fits target GPU(s), sweep quantizations, "
            "compute SLO Goodput & $/1M tokens, and emit ready-to-run vLLM / SGLang / llama.cpp launch commands."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "LLM preset (e.g. 'deepseek-v3', 'llama3-70b'), HF config.json, or .gguf"},
                "gpu": {"type": "string", "default": "rtx5090_measured", "description": "Single or Nx multi-GPU spec like '8xh200' or '2xrtx5090_measured'"},
                "compare_gpus": {"type": "array", "items": {"type": "string"}, "description": "Optional list of GPU/cluster specs to rank by $/1M tok"},
                "prompt_len": {"type": "integer", "default": 4096},
                "gen_len": {"type": "integer", "default": 512},
                "quant": {"type": "string", "default": "w4a16"},
                "ttft_slo_ms": {"type": "number", "default": 1000.0},
                "tpot_slo_ms": {"type": "number", "default": 50.0},
                "prefix_cache_hit_rate": {"type": "number", "default": 0.0},
            },
            "required": ["target"],
        },
    },
    {
        "name": "proofline_diff",
        "description": "Compare two PyTorch models, LLM configs, or two GPUs side by side and optionally check a regression budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_a": {"type": "string"},
                "target_b": {"type": "string"},
                "input_spec": {"type": "string"},
                "gpu_a": {"type": "string", "default": "rtx5090_measured"},
                "gpu_b": {"type": "string"},
                "dtype": {"type": "string", "default": "bf16"},
                "max_regression_pct": {"type": "number"},
            },
            "required": ["target_a", "target_b"],
        },
    },
    {
        "name": "proofline_advise",
        "description": "Run ranked computation-graph optimization waterfall (saved microseconds & concrete actions) on a PyTorch model or .gguf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "input_spec": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Required for PyTorch module targets (e.g. '1,256,512')",
                },
                "gpu": {"type": "string", "minLength": 1, "pattern": "\\S", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "minLength": 1, "pattern": "\\S", "default": "bf16"},
                "include_backward": {"type": "boolean", "default": False},
            },
            "required": ["target"],
            "if": {
                "properties": {
                    "target": {"not": {"pattern": "\\.[gG][gG][uU][fF]\\s*$"}},
                },
            },
            "then": {
                "required": ["target", "input_spec"],
            },
            "else": {
                "properties": {
                    "include_backward": {"const": False},
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_plan",
        "description": "Plan full fine-tuning saturation, LoRA/QLoRA, GRPO post-training, or multi-GPU parallelism.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["train_saturate", "lora", "grpo", "recommend_parallel"], "default": "lora"},
                "target": {"type": "string"},
                "input_spec": {"type": "string"},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
                "base_quant": {"type": "string", "default": "nf4"},
                "lora_rank": {"type": "integer", "default": 16},
                "world_size": {"type": "integer", "default": 4},
                "group_size": {"type": "integer", "default": 8},
            },
            "required": ["target"],
        },
    },
    {
        "name": "proofline_lint_triton",
        "description": "Static pre-GPU Roofline, SM-wave fill, SMEM limit, and coalescing linter for a @triton.jit kernel ('file.py:kernel_fn').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "'file.py:kernel_fn' or 'module:kernel_fn'"},
                "grid": {"type": "array", "items": {"type": "integer"}, "default": [128]},
                "block_sizes": {"type": "object"},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "proofline_blueprint",
        "description": (
            "Zero-GPU Roofline kernel fusion partitioner: synthesizes multi-kernel Mermaid blueprint, "
            "2D SRAM Halo tiles, FlashAttention/FlashDecoding online-softmax tiling, Min-Cut L2 edges, "
            "eval static caches, joint forward+backward & rematerialization planning, PipeLink SM resource contracts, "
            "and D2K-Bench L1/L2/L3 coding prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "'file.py:Class(k=v)' or 'module:factory'"},
                "input_spec": {"type": "string", "description": "Input shape/spec e.g. '2,64,128,128' or '1,1024,512'"},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
                "eval_mode": {"type": "boolean", "default": True},
                "include_backward": {"type": "boolean", "default": False},
                "recompute_policy": {
                    "type": "string",
                    "enum": ["auto", "store_all", "recompute_cheap"],
                    "description": "Allowed only when include_backward=true (defaults to 'auto')",
                },
                "memory_budget_mb": {"type": "number", "exclusiveMinimum": 0.0},
                "max_regs_per_thread": {"type": "integer", "default": 128, "minimum": 1},
                "max_halo_radius": {"type": "integer", "minimum": 0},
                "emit_tensorlean": {"type": "boolean", "default": False},
            },
            "required": ["target", "input_spec"],
            "if": {
                "properties": {"include_backward": {"const": True}},
                "required": ["include_backward"],
            },
            "else": {
                "not": {"anyOf": [{"required": ["recompute_policy"]}, {"required": ["memory_budget_mb"]}]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_verify_ptx",
        "description": (
            "Static and symbolic PTX / Triton kernel soundness audit: checks happens-before barriers, "
            "SMEM/TMA/wgmma races, warp divergence deadlocks, Z3 int32/loop/TMA counterexamples, "
            "and inductive FP round-off bounds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ptx_source": {"type": "string", "description": "Raw PTX source text or path to a .ptx file"},
                "target": {"type": "string", "description": "'file.py:kernel_fn' or 'module:kernel_fn' for a @triton.jit kernel"},
                "arch": {"type": "string", "description": "Target GPU arch (e.g. 'sm_90a', 'sm_100a', 'sm_120') or preset name"},
                "max_dim": {"type": "integer", "default": 131072, "minimum": 1},
                "dtype": {"type": "string", "default": "bf16"},
                "rtol": {"type": "number", "minimum": 0.0},
                "atol": {"type": "number", "minimum": 0.0},
                "tol_mode": {"type": "string", "enum": ["allclose", "scaled", "equal"], "default": "allclose"},
                "input_bound": {"type": "number", "default": 6.0, "exclusiveMinimum": 0.0},
                "use_z3": {"type": "boolean", "default": True},
            },
            "oneOf": [
                {"required": ["ptx_source"]},
                {"required": ["target"]},
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_optimize",
        "description": (
            "Multi-layer zero-GPU low-level optimization planner: tensor stride/layout/coalescing audit, "
            "SMEM 32-bank conflict & XOR-swizzle analysis, competitive GEMM tile/Split-K/Stream-K solver, "
            "independent counterfactual plan comparison, optional Z3 schedule certificates, PTX/ptxas/Inductor "
            "static audits, per-metric evidence provenance, and narrowed Triton autotune configs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "'file.py:Class(k=v)' or 'module:factory'"},
                "input_spec": {"type": "string", "description": "Input shape/spec e.g. '1,256,512' or '2,64,128,128'"},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
                "depth": {"type": "string", "enum": ["graph", "kernel", "warp", "instruction"], "default": "warp"},
                "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 20},
                "eval_mode": {"type": "boolean", "description": "Defaults to false when include_backward=true, else true"},
                "include_backward": {"type": "boolean", "default": False},
                "recompute_policy": {
                    "type": "string",
                    "enum": ["auto", "store_all", "recompute_cheap"],
                    "description": "Allowed only when include_backward=true (defaults to 'auto')",
                },
                "memory_budget_mb": {"type": "number", "exclusiveMinimum": 0.0},
                "max_regs_per_thread": {"type": "integer", "default": 128, "minimum": 1, "maximum": 255},
                "emit_triton": {"type": "boolean", "default": False},
                "use_z3": {"type": "boolean", "default": False},
                "ptx_source": {"type": "string"},
                "ptxas_log": {"type": "string"},
                "inductor_code": {"type": "string"},
                "trace_json": {"type": "string"},
            },
            "required": ["target", "input_spec"],
            "if": {
                "properties": {"include_backward": {"const": True}},
                "required": ["include_backward"],
            },
            "else": {
                "not": {"anyOf": [{"required": ["recompute_policy"]}, {"required": ["memory_budget_mb"]}]},
            },
            "additionalProperties": False,
        },
    },
]


def _is_llm_target(target: str) -> bool:
    import os

    low = target.strip().lower()
    if low.endswith((".gguf", ".json")) or (os.path.isdir(target) and os.path.isfile(os.path.join(target, "config.json"))):
        return True
    if low in ("qwen3.8-flash-next", "qwen3.5-122b-a10b", "llama3-8b", "llama3-70b", "deepseek-v3"):
        return True
    if "=" in target and ":" not in target:
        return True
    return False


def _run_target_check(args: dict[str, Any]) -> dict[str, Any]:
    from .cli import _instantiate_model, _resolve_llm_config, parse_input_spec
    from .devices import parse_device_spec
    from .ecosystem import analyze_onnx_file
    from .llm_moe import analyze_gguf_generation, analyze_llm_generation
    from .meter import analyze

    target = str(args["target"]).strip()
    gpu, _n_gpu = parse_device_spec(str(args.get("gpu", "rtx5090_measured")))
    dtype = str(args.get("dtype", "bf16"))

    if target.lower().endswith(".onnx"):
        rep = analyze_onnx_file(target, gpu=gpu, dtype=dtype)
        rep.pop("dag", None)
        return rep
    if target.lower().endswith(".gguf"):
        return analyze_gguf_generation(
            target,
            gpu=gpu,
            prompt_len=int(args.get("prompt_len", 4096)),
            gen_len=int(args.get("gen_len", 256)),
        )
    if _is_llm_target(target):
        cfg = _resolve_llm_config(target)
        return analyze_llm_generation(
            cfg,
            gpu=gpu,
            prompt_len=int(args.get("prompt_len", 4096)),
            gen_len=int(args.get("gen_len", 256)),
            quant=str(args.get("quant", "w4a16")),
        )

    input_spec = args.get("input_spec")
    if not input_spec:
        raise ValueError("input_spec is required for PyTorch module targets (e.g. '1,256,512')")
    _lbl, model = _instantiate_model(target, meta_init=True)
    inp = parse_input_spec(str(input_spec), default_dtype=dtype)
    rep = analyze(model, inp, gpu, dtype=dtype, quiet=True)
    out = {k: v for k, v in rep.items() if k not in ("rec", "stages")}
    if args.get("formal_z3"):
        from .autodiff_bounds import dag_from_torch_module
        from .formal_prover import prove_lower_bound_z3

        dag = dag_from_torch_module(model, inp, dtype=dtype, gpu=gpu)
        out["z3_certificate"] = prove_lower_bound_z3(dag, gpu, phase="fwd")
    return out


def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    from .advisor import advise_gguf_graph, advise_torch_graph
    from .cli import _instantiate_model, _resolve_llm_config, load_target, parse_input_spec
    from .devices import parse_device_spec
    from .distributed import recommend_optimal_parallelism
    from .ecosystem import emit_launch_configs, lint_triton_kernel
    from .llm_moe import analyze_moe_offload_placement, analyze_serving_slo, compare_serving_economics, llm_quantization_sweep
    from .reporting import diff_reports, format_diff_markdown
    from .training_and_concurrency import analyze_grpo_step, analyze_lora_training, analyze_training_saturation

    if name == "proofline_check":
        return _run_target_check(args)

    if name == "proofline_fit":
        target = str(args["target"]).strip()
        gpu_spec = str(args.get("gpu", "rtx5090_measured"))
        gpu, n_gpu = parse_device_spec(gpu_spec)
        prompt_len = int(args.get("prompt_len", 4096))
        gen_len = int(args.get("gen_len", 512))
        quant = str(args.get("quant", "w4a16"))
        ttft_slo = float(args.get("ttft_slo_ms", 1000.0))
        tpot_slo = float(args.get("tpot_slo_ms", 50.0))
        hit = float(args.get("prefix_cache_hit_rate", 0.0))

        cfg = _resolve_llm_config(target)
        slo = analyze_serving_slo(
            cfg,
            gpu,
            num_gpus=n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=quant,
            ttft_slo_ms=ttft_slo,
            tpot_slo_ms=tpot_slo,
            prefix_cache_hit_rate=hit,
        )
        sweep = llm_quantization_sweep(cfg, gpu, prompt_len=prompt_len, gen_len=gen_len)
        offload = (
            analyze_moe_offload_placement(cfg, gpu, quant=quant, prompt_len=prompt_len, gen_len=gen_len)
            if (cfg.is_moe and n_gpu == 1 and not slo["fits_vram"])
            else None
        )
        launch = emit_launch_configs(
            cfg,
            gpu,
            num_gpus=n_gpu,
            quant=quant,
            prompt_len=prompt_len,
            gen_len=gen_len,
            slo_report=slo,
            offload_report=offload,
            model_ref=target,
        )
        out: dict[str, Any] = {
            "slo": slo,
            "quant_sweep": sweep,
            "moe_offload": offload,
            "launch_configs": launch,
        }
        cmp_list = args.get("compare_gpus")
        if isinstance(cmp_list, list) and cmp_list:
            out["economics_comparison"] = compare_serving_economics(
                cfg,
                cmp_list,
                prompt_len=prompt_len,
                gen_len=gen_len,
                quant=quant,
                ttft_slo_ms=ttft_slo,
                tpot_slo_ms=tpot_slo,
                prefix_cache_hit_rate=hit,
            )
        return out

    if name == "proofline_diff":
        gpu_a = str(args.get("gpu_a", "rtx5090_measured"))
        gpu_b = str(args.get("gpu_b") or gpu_a)
        rep_a = _run_target_check(
            {
                "target": args["target_a"],
                "input_spec": args.get("input_spec"),
                "gpu": gpu_a,
                "dtype": args.get("dtype", "bf16"),
            }
        )
        rep_b = _run_target_check(
            {
                "target": args["target_b"],
                "input_spec": args.get("input_spec"),
                "gpu": gpu_b,
                "dtype": args.get("dtype", "bf16"),
            }
        )
        d = diff_reports(
            rep_a,
            rep_b,
            label_a=f"{args['target_a']}@{gpu_a}",
            label_b=f"{args['target_b']}@{gpu_b}",
            max_regression_pct=args.get("max_regression_pct"),
        )
        d["markdown"] = format_diff_markdown(d)
        return d

    if name == "proofline_advise":
        target, input_spec, gpu_spec, dtype, include_backward = _parse_advise_args(args)
        try:
            gpu, _ = parse_device_spec(gpu_spec)
        except KeyError as exc:
            raise ValueError(exc.args[0] if exc.args else str(exc)) from exc
        if target.lower().endswith(".gguf"):
            return advise_gguf_graph(target, gpu=gpu)
        assert input_spec is not None
        _lbl, model = _instantiate_model(target, meta_init=True)
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        return advise_torch_graph(model, inp, gpu=gpu, dtype=dtype, include_backward=include_backward)

    if name == "proofline_plan":
        mode = str(args.get("mode", "lora"))
        target = str(args["target"]).strip()
        gpu, n_gpu = parse_device_spec(str(args.get("gpu", "rtx5090_measured")))
        dtype = str(args.get("dtype", "bf16"))
        if mode == "lora":
            if _is_llm_target(target):
                cfg = _resolve_llm_config(target)
                return analyze_lora_training(
                    cfg,
                    gpu,
                    dtype=dtype,
                    base_quant=str(args.get("base_quant", "nf4")),
                    rank=int(args.get("lora_rank", 16)),
                )
            _lbl, model = _instantiate_model(target, meta_init=True)
            inp = parse_input_spec(str(args.get("input_spec", "4,128,512")), default_dtype=dtype)
            return analyze_lora_training(
                model,
                gpu,
                example_input=inp,
                dtype=dtype,
                base_quant=str(args.get("base_quant", "nf4")),
                rank=int(args.get("lora_rank", 16)),
            )
        if mode == "grpo":
            cfg = _resolve_llm_config(target)
            return analyze_grpo_step(
                cfg,
                gpu,
                num_gpus=n_gpu,
                group_size=int(args.get("group_size", 8)),
                lora_rank=int(args.get("lora_rank", 0)),
            )
        if mode == "recommend_parallel":
            ws = max(1, int(args.get("world_size", n_gpu if n_gpu > 1 else 4)))
            if _is_llm_target(target):
                cfg = _resolve_llm_config(target)
                return recommend_optimal_parallelism(cfg, gpu=gpu, world_size=ws, dtype=dtype, phase="train")
            _lbl, model = _instantiate_model(target, meta_init=True)
            inp = parse_input_spec(str(args.get("input_spec", "32,256,512")), default_dtype=dtype)
            return recommend_optimal_parallelism(model, inp, gpu=gpu, world_size=ws, dtype=dtype, phase="train")
        _lbl, model = _instantiate_model(target, meta_init=True)
        inp = parse_input_spec(str(args.get("input_spec", "8,256,512")), default_dtype=dtype)
        return analyze_training_saturation(model, inp, gpu=gpu, dtype=dtype)

    if name == "proofline_lint_triton":
        fn = load_target(str(args["target"]))
        gpu, _ = parse_device_spec(str(args.get("gpu", "rtx5090_measured")))
        grid = tuple(int(x) for x in (args.get("grid") or [128]))
        return lint_triton_kernel(
            fn,
            grid=grid,
            block_sizes=args.get("block_sizes"),
            dtype=str(args.get("dtype", "bf16")),
            gpu=gpu,
        )

    if name == "proofline_blueprint":
        from .fusion_blueprint import plan_fusion_blueprint

        (
            target,
            input_spec,
            gpu_spec,
            dtype,
            eval_mode,
            max_regs,
            max_halo_radius,
            emit_tensorlean,
            include_backward,
            recompute_policy,
            memory_budget_mb,
        ) = _parse_blueprint_args(args)
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        try:
            gpu, _ = parse_device_spec(gpu_spec)
        except KeyError as exc:
            raise ValueError(exc.args[0] if exc.args else str(exc)) from exc
        _lbl, model = _instantiate_model(target, meta_init=True)
        return plan_fusion_blueprint(
            model,
            inp,
            gpu=gpu,
            dtype=dtype,
            eval_mode=eval_mode,
            max_regs_per_thread=max_regs,
            max_halo_radius=max_halo_radius,
            include_backward=include_backward,
            recompute_policy=recompute_policy,
            memory_budget_mb=memory_budget_mb,
            emit_tensorlean=emit_tensorlean,
        )

    if name == "proofline_verify_ptx":
        from .devices import GPU_PRESETS
        from .ptx_verify import verify_ptx_kernel, verify_triton_kernel

        parsed = _parse_verify_ptx_args(args)
        arch_val = parsed["arch"]
        preset_by_low = {k.lower(): k for k in GPU_PRESETS}
        if parsed["ptx_source"] is not None:
            if arch_val is not None:
                p_key = preset_by_low.get(arch_val.strip().lower())
                if p_key is not None and str(GPU_PRESETS[p_key].arch).startswith("sm"):
                    arch_val = GPU_PRESETS[p_key].arch
            return verify_ptx_kernel(
                parsed["ptx_source"],
                arch=arch_val,
                spec_tol=parsed["spec_tol"],
                max_dim=parsed["max_dim"],
                use_z3=parsed["use_z3"],
                input_bound=parsed["input_bound"],
            )
        if arch_val is not None:
            sm_to_preset = {
                "sm_80": "a100",
                "sm80": "a100",
                "sm_89": "l40s",
                "sm89": "l40s",
                "sm_90": "h100",
                "sm90": "h100",
                "sm_90a": "h100",
                "sm90a": "h100",
                "sm_100": "b200",
                "sm100": "b200",
                "sm_100a": "b200",
                "sm100a": "b200",
                "sm_120": "rtx5090_measured",
                "sm120": "rtx5090_measured",
                "sm_120a": "rtx5090_measured",
                "sm120a": "rtx5090_measured",
            }
            low_arch = arch_val.strip().lower()
            if low_arch in sm_to_preset:
                arch_val = sm_to_preset[low_arch]
            elif low_arch in preset_by_low:
                arch_val = preset_by_low[low_arch]
        fn = load_target(parsed["target"])
        try:
            return verify_triton_kernel(
                fn,
                dtype=parsed["dtype"],
                gpu=arch_val,
                max_dim=parsed["max_dim"],
                use_z3=parsed["use_z3"],
                spec_tol=parsed["spec_tol"],
                input_bound=parsed["input_bound"],
            )
        except KeyError as exc:
            raise ValueError(exc.args[0] if exc.args else str(exc)) from exc

    if name == "proofline_optimize":
        import math
        from .meter import _parse_dtype
        from .optimizer import VALID_DEPTHS, optimize_module

        allowed = {
            "target", "input_spec", "gpu", "dtype", "depth", "top_k", "eval_mode",
            "include_backward", "recompute_policy", "memory_budget_mb",
            "max_regs_per_thread", "emit_triton", "use_z3",
            "ptx_source", "ptxas_log", "inductor_code", "trace_json",
        }
        unknown = set(args.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown argument(s) for proofline_optimize: {', '.join(sorted(unknown))}")
        target = args.get("target")
        input_spec = args.get("input_spec")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("proofline_optimize requires a non-empty string 'target'")
        if not isinstance(input_spec, str) or not input_spec.strip():
            raise ValueError("proofline_optimize requires a non-empty string 'input_spec'")
        gpu_spec = args.get("gpu", "rtx5090_measured")
        dtype = args.get("dtype", "bf16")
        depth = args.get("depth", "warp")
        top_k = args.get("top_k", 3)
        include_backward = args.get("include_backward", False)
        if not isinstance(include_backward, bool):
            raise ValueError("include_backward must be a boolean")
        eval_mode = args.get("eval_mode", not include_backward)
        if not isinstance(eval_mode, bool):
            raise ValueError("eval_mode must be a boolean")
        recompute_policy = args.get("recompute_policy")
        memory_budget_mb = args.get("memory_budget_mb")
        if not include_backward and (recompute_policy is not None or memory_budget_mb is not None):
            raise ValueError("recompute_policy and memory_budget_mb require include_backward=true")
        if recompute_policy is not None:
            if not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap"):
                raise ValueError("recompute_policy must be one of 'auto', 'store_all', 'recompute_cheap'")
        if memory_budget_mb is not None:
            if isinstance(memory_budget_mb, bool) or not isinstance(memory_budget_mb, (int, float)) or not math.isfinite(float(memory_budget_mb)) or float(memory_budget_mb) <= 0.0:
                raise ValueError("memory_budget_mb must be a finite number > 0")
        max_regs = args.get("max_regs_per_thread", 128)
        emit_triton = args.get("emit_triton", False)
        use_z3 = args.get("use_z3", False)
        if not isinstance(gpu_spec, str) or not gpu_spec.strip():
            raise ValueError("gpu must be a non-empty string")
        if not isinstance(dtype, str) or not dtype.strip():
            raise ValueError("dtype must be a non-empty string")
        _parse_dtype(dtype)
        if not isinstance(depth, str) or depth.strip().lower() not in VALID_DEPTHS:
            raise ValueError(f"depth must be one of {VALID_DEPTHS}")
        depth_norm = depth.strip().lower()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
            raise ValueError("top_k must be an integer in [1, 20]")
        if isinstance(max_regs, bool) or not isinstance(max_regs, int) or max_regs < 1 or max_regs > 255:
            raise ValueError("max_regs_per_thread must be an integer in [1, 255]")
        if not isinstance(emit_triton, bool):
            raise ValueError("emit_triton must be a boolean")
        if not isinstance(use_z3, bool):
            raise ValueError("use_z3 must be a boolean")
        opt_strs: dict[str, str | None] = {}
        for k_opt in ("ptx_source", "ptxas_log", "inductor_code", "trace_json"):
            if k_opt in args:
                val = args[k_opt]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{k_opt} must be a non-empty string when provided")
                opt_strs[k_opt] = val
            else:
                opt_strs[k_opt] = None
        try:
            gpu, _ = parse_device_spec(gpu_spec)
        except KeyError as exc:
            raise ValueError(exc.args[0] if exc.args else str(exc)) from exc
        inp = parse_input_spec(input_spec)
        _lbl, model = _instantiate_model(target, meta_init=True)
        return optimize_module(
            model,
            inp,
            gpu=gpu,
            dtype=dtype,
            depth=depth_norm,
            top_k=top_k,
            eval_mode=eval_mode,
            include_backward=include_backward,
            recompute_policy=recompute_policy or "auto",
            memory_budget_mb=float(memory_budget_mb) if memory_budget_mb is not None else None,
            max_regs_per_thread=max_regs,
            emit_triton=emit_triton,
            use_z3=use_z3,
            ptx_source=opt_strs["ptx_source"],
            ptxas_log=opt_strs["ptxas_log"],
            inductor_code=opt_strs["inductor_code"],
            trace_json=opt_strs["trace_json"],
        )

    raise KeyError(f"unknown tool: {name}")


def _parse_advise_args(args: dict[str, Any]) -> tuple[str, str | None, str, str, bool]:
    from .meter import _parse_dtype

    allowed_keys = {"target", "input_spec", "gpu", "dtype", "include_backward"}
    unknown = set(args.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"unknown argument(s) for proofline_advise: {', '.join(sorted(unknown))}")

    target = args.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("'target' must be a non-empty string")
    target = target.strip()

    gpu_spec = args.get("gpu", "rtx5090_measured")
    if not isinstance(gpu_spec, str) or not gpu_spec.strip():
        raise ValueError("'gpu' must be a non-empty string")

    dtype = args.get("dtype", "bf16")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("'dtype' must be a non-empty string")
    _parse_dtype(dtype.strip())

    include_backward = args.get("include_backward", False)
    if not isinstance(include_backward, bool):
        raise ValueError(
            f"'include_backward' must be a boolean, got {type(include_backward).__name__}: {include_backward!r}"
        )

    is_gguf = target.lower().endswith(".gguf")
    if is_gguf and include_backward:
        raise ValueError("'include_backward=True' is not supported for .gguf targets")

    input_spec: str | None = None
    if "input_spec" in args:
        raw_inp = args["input_spec"]
        if not isinstance(raw_inp, str) or not raw_inp.strip():
            raise ValueError("'input_spec' must be a non-empty string")
        input_spec = raw_inp.strip()

    if not is_gguf and not input_spec:
        raise ValueError("'input_spec' is required for PyTorch advise targets")

    return target, input_spec, gpu_spec.strip(), dtype.strip(), include_backward


def _parse_blueprint_args(
    args: dict[str, Any],
) -> tuple[str, str, str, str, bool, int, int | None, bool, bool, str, float | None]:
    from .meter import _parse_dtype

    allowed_keys = {
        "target",
        "input_spec",
        "gpu",
        "dtype",
        "eval_mode",
        "include_backward",
        "recompute_policy",
        "memory_budget_mb",
        "max_regs_per_thread",
        "max_halo_radius",
        "emit_tensorlean",
    }
    unknown = set(args.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"unknown argument(s) for proofline_blueprint: {', '.join(sorted(unknown))}")

    target = args.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("'target' must be a non-empty string")
    input_spec = args.get("input_spec")
    if not isinstance(input_spec, str) or not input_spec.strip():
        raise ValueError("'input_spec' must be a non-empty string")

    gpu_spec = args.get("gpu", "rtx5090_measured")
    if not isinstance(gpu_spec, str) or not gpu_spec.strip():
        raise ValueError("'gpu' must be a non-empty string")

    dtype = args.get("dtype", "bf16")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("'dtype' must be a non-empty string")
    _parse_dtype(dtype.strip())

    eval_mode = args.get("eval_mode", True)
    if not isinstance(eval_mode, bool):
        raise ValueError(f"'eval_mode' must be a boolean, got {type(eval_mode).__name__}: {eval_mode!r}")

    include_backward = args.get("include_backward", False)
    if not isinstance(include_backward, bool):
        raise ValueError(
            f"'include_backward' must be a boolean, got {type(include_backward).__name__}: {include_backward!r}"
        )

    recompute_policy = args.get("recompute_policy", "auto")
    if not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(
            f"'recompute_policy' must be one of 'auto', 'store_all', 'recompute_cheap', got {recompute_policy!r}"
        )

    memory_budget_mb: float | None = None
    if "memory_budget_mb" in args:
        raw_mem = args["memory_budget_mb"]
        if isinstance(raw_mem, bool) or not isinstance(raw_mem, (int, float)):
            raise ValueError(
                f"'memory_budget_mb' must be a number, got {type(raw_mem).__name__}: {raw_mem!r}"
            )
        memory_budget_mb = float(raw_mem)
        if not math.isfinite(memory_budget_mb) or memory_budget_mb <= 0.0:
            raise ValueError(f"'memory_budget_mb' must be finite and > 0, got {raw_mem!r}")

    if not include_backward and ("recompute_policy" in args or "memory_budget_mb" in args):
        raise ValueError("'recompute_policy' and 'memory_budget_mb' require 'include_backward=True'")

    max_regs = args.get("max_regs_per_thread", 128)
    if isinstance(max_regs, bool) or not isinstance(max_regs, int):
        raise ValueError(
            f"'max_regs_per_thread' must be an integer, got {type(max_regs).__name__}: {max_regs!r}"
        )
    if max_regs <= 0:
        raise ValueError(f"'max_regs_per_thread' must be > 0, got {max_regs}")

    max_halo_radius: int | None = None
    if "max_halo_radius" in args:
        raw_halo = args["max_halo_radius"]
        if isinstance(raw_halo, bool) or not isinstance(raw_halo, int):
            raise ValueError(
                f"'max_halo_radius' must be an integer, got {type(raw_halo).__name__}: {raw_halo!r}"
            )
        if raw_halo < 0:
            raise ValueError(f"'max_halo_radius' must be >= 0, got {raw_halo}")
        max_halo_radius = raw_halo

    emit_tensorlean = args.get("emit_tensorlean", False)
    if not isinstance(emit_tensorlean, bool):
        raise ValueError(
            f"'emit_tensorlean' must be a boolean, got {type(emit_tensorlean).__name__}: {emit_tensorlean!r}"
        )

    return (
        target.strip(),
        input_spec.strip(),
        gpu_spec.strip(),
        dtype.strip(),
        eval_mode,
        max_regs,
        max_halo_radius,
        emit_tensorlean,
        include_backward,
        recompute_policy,
        memory_budget_mb,
    )


def _parse_verify_ptx_args(args: dict[str, Any]) -> dict[str, Any]:
    from .ptx_verify import _normalize_fp_dtype, is_ptx_file_path

    allowed_keys = {
        "ptx_source",
        "target",
        "arch",
        "max_dim",
        "dtype",
        "rtol",
        "atol",
        "tol_mode",
        "input_bound",
        "use_z3",
    }
    unknown = set(args.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"unknown argument(s) for proofline_verify_ptx: {', '.join(sorted(unknown))}")

    has_ptx = "ptx_source" in args
    has_target = "target" in args
    if has_ptx and has_target:
        raise ValueError("pass either 'ptx_source' or 'target', not both")
    if not has_ptx and not has_target:
        raise ValueError("one of 'ptx_source' or 'target' is required")

    ptx_text: str | None = None
    target_str: str | None = None
    if has_ptx:
        raw_ptx = args["ptx_source"]
        if not isinstance(raw_ptx, str) or not raw_ptx.strip():
            raise ValueError("'ptx_source' must be a non-empty string")
        s_ptx = raw_ptx.strip()
        if is_ptx_file_path(s_ptx):
            if "\x00" in s_ptx:
                raise ValueError(f"invalid PTX file path: {s_ptx!r}")
            if not os.path.isfile(s_ptx):
                raise ValueError(f"PTX file not found: {s_ptx!r}")
            try:
                with open(s_ptx, "r", encoding="utf-8") as fh:
                    ptx_text = fh.read()
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"cannot read PTX file {s_ptx!r}: {exc}") from exc
        else:
            ptx_text = raw_ptx
    else:
        raw_target = args["target"]
        if not isinstance(raw_target, str) or not raw_target.strip():
            raise ValueError("'target' must be a non-empty string")
        target_str = raw_target.strip()

    arch: str | None = None
    if "arch" in args:
        raw_arch = args["arch"]
        if not isinstance(raw_arch, str) or not raw_arch.strip():
            raise ValueError("'arch' must be a non-empty string")
        arch = raw_arch.strip()

    max_dim = args.get("max_dim", 131072)
    if isinstance(max_dim, bool) or not isinstance(max_dim, int):
        raise ValueError(f"'max_dim' must be an integer, got {type(max_dim).__name__}: {max_dim!r}")
    if max_dim < 1:
        raise ValueError(f"'max_dim' must be >= 1, got {max_dim}")

    dtype = args.get("dtype", "bf16")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("'dtype' must be a non-empty string")
    dtype = dtype.strip()
    _normalize_fp_dtype(dtype, "dtype")

    rtol: float | None = None
    if "rtol" in args:
        raw_rtol = args["rtol"]
        if isinstance(raw_rtol, bool) or not isinstance(raw_rtol, (int, float)):
            raise ValueError(f"'rtol' must be a number, got {type(raw_rtol).__name__}: {raw_rtol!r}")
        rtol = float(raw_rtol)
        if not math.isfinite(rtol) or rtol < 0.0:
            raise ValueError(f"'rtol' must be finite and >= 0, got {raw_rtol!r}")

    atol: float | None = None
    if "atol" in args:
        raw_atol = args["atol"]
        if isinstance(raw_atol, bool) or not isinstance(raw_atol, (int, float)):
            raise ValueError(f"'atol' must be a number, got {type(raw_atol).__name__}: {raw_atol!r}")
        atol = float(raw_atol)
        if not math.isfinite(atol) or atol < 0.0:
            raise ValueError(f"'atol' must be finite and >= 0, got {raw_atol!r}")

    tol_mode: str | None = None
    if "tol_mode" in args:
        raw_tol_mode = args["tol_mode"]
        if not isinstance(raw_tol_mode, str) or raw_tol_mode not in ("allclose", "scaled", "equal"):
            raise ValueError(
                f"'tol_mode' must be one of 'allclose', 'scaled', 'equal', got {raw_tol_mode!r}"
            )
        tol_mode = raw_tol_mode

    spec_tol: dict[str, Any] | None = None
    if rtol is not None or atol is not None or tol_mode is not None:
        spec_tol = {}
        if tol_mode is not None:
            spec_tol["mode"] = tol_mode
        if rtol is not None:
            spec_tol["rtol"] = rtol
        if atol is not None:
            spec_tol["atol"] = atol

    input_bound = args.get("input_bound", 6.0)
    if isinstance(input_bound, bool) or not isinstance(input_bound, (int, float)):
        raise ValueError(f"'input_bound' must be a number, got {type(input_bound).__name__}: {input_bound!r}")
    input_bound_f = float(input_bound)
    if not math.isfinite(input_bound_f) or input_bound_f <= 0.0:
        raise ValueError(f"'input_bound' must be finite and > 0, got {input_bound!r}")

    use_z3 = args.get("use_z3", True)
    if not isinstance(use_z3, bool):
        raise ValueError(f"'use_z3' must be a boolean, got {type(use_z3).__name__}: {use_z3!r}")

    return {
        "ptx_source": ptx_text,
        "target": target_str,
        "arch": arch,
        "max_dim": max_dim,
        "dtype": dtype,
        "spec_tol": spec_tol,
        "input_bound": input_bound_f,
        "use_z3": use_z3,
    }


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _has_lone_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def handle_mcp_message(msg: Any) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request dict and return the response dict (or None for notifications)."""
    if not isinstance(msg, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }

    has_id = "id" in msg
    raw_id = msg.get("id")
    if has_id and raw_id is not None and (
        isinstance(raw_id, bool)
        or not isinstance(raw_id, (str, int))
        or (isinstance(raw_id, str) and _has_lone_surrogate(raw_id))
    ):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: invalid 'id'"},
        }
    req_id = raw_id if has_id else None

    if msg.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: 'jsonrpc' must be '2.0'"},
        }

    method = msg.get("method")
    if not isinstance(method, str) or not method or _has_lone_surrogate(method):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: 'method' must be a non-empty string"},
        }

    if not has_id or (req_id is None and method.startswith("notifications/")):
        return None

    if "params" in msg and not isinstance(msg["params"], dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params: dict[str, Any] = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "proofline", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        tname = params.get("name")
        if not isinstance(tname, str) or not tname.strip():
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string"},
            }
        if "arguments" in params and not isinstance(params["arguments"], dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
            }
        targs: dict[str, Any] = params.get("arguments") or {}
        try:
            with contextlib.redirect_stdout(sys.stderr):
                res = _execute_tool(tname, targs)
            is_err = bool(isinstance(res, dict) and res.get("trace_error"))
            text = json.dumps(res, indent=2, ensure_ascii=False, default=str, allow_nan=False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_err,
                },
            }
        except (Exception, SystemExit) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_mcp_stdio() -> None:
    """Run the Proofline MCP server over stdin/stdout (supports both NDJSON and Content-Length framing)."""
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    use_content_length = False

    def _send(obj: dict[str, Any]) -> None:
        try:
            raw = json.dumps(obj, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8")
        except UnicodeEncodeError:
            raw = json.dumps(obj, ensure_ascii=True, default=str, allow_nan=False).encode("ascii")
        if use_content_length:
            hdr = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
            stdout_buf.write(hdr + raw)
        else:
            stdout_buf.write(raw + b"\n")
        stdout_buf.flush()

    while True:
        line = stdin_buf.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                while True:
                    h = stdin_buf.readline()
                    if not h or h in (b"\r\n", b"\n"):
                        break
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
                continue
            # Drain remaining header lines until blank line
            while True:
                h = stdin_buf.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
            if length < 0:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": f"Invalid Request: negative Content-Length ({length})"},
                    }
                )
                continue
            body = stdin_buf.read(length)
            if not body:
                break
        else:
            body = stripped
        try:
            msg = json.loads(body.decode("utf-8"), parse_constant=_reject_nonfinite_json)
        except Exception as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        try:
            resp = handle_mcp_message(msg)
        except (Exception, SystemExit) as exc:
            safe_id = msg.get("id") if isinstance(msg, dict) and isinstance(msg.get("id"), (str, int)) else None
            resp = {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32603, "message": f"Internal error: {type(exc).__name__}: {exc}"},
            }
        if resp is not None:
            _send(resp)
