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
  - `proofline_optimize`   : Multi-layer low-level GPU optimization planner (+ non-GEMM & hw reconciliation)
  - `proofline_schedule`   : Direct discrete kernel schedule solver (Attention/MLA, MoE Grouped GEMM, Fused Reduction, GEMM)
  - `proofline_reconcile`  : Predicted-vs-Measured/Compiled reconciliation for NCU CSV, SASS, Inductor cache & ptxas logs
  - `proofline_bench`      : Optional interleaved paired benchmark + FP32 numerical parity & 95% CI gate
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
                "gpu": {"type": "string", "default": "rtx5090_measured", "description": "Single GPU preset (e.g. 'h200', 'rtx5090_measured') or profile .json"},
                "dtype": {"type": "string", "default": "bf16"},
                "prompt_len": {"type": "integer", "minimum": 1, "default": 4096},
                "gen_len": {"type": "integer", "minimum": 1, "default": 256},
                "quant": {"type": "string", "default": "w4a16"},
                "formal_z3": {"type": "boolean", "default": False},
            },
            "required": ["target"],
            "additionalProperties": False,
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
                "prompt_len": {"type": "integer", "minimum": 1, "default": 4096},
                "gen_len": {"type": "integer", "minimum": 1, "default": 512},
                "quant": {"type": "string", "default": "w4a16"},
                "ttft_slo_ms": {"type": "number", "exclusiveMinimum": 0.0, "default": 1000.0},
                "tpot_slo_ms": {"type": "number", "exclusiveMinimum": 0.0, "default": 50.0},
                "prefix_cache_hit_rate": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
            },
            "required": ["target"],
            "additionalProperties": False,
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
            "additionalProperties": False,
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
                "input_spec": {"type": "string", "description": "Required for PyTorch module targets (e.g. '4,128,512')"},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
                "base_quant": {"type": "string", "description": "Base weight quant for mode='lora' (default 'nf4') or rollout quant for mode='grpo' (default dtype)"},
                "lora_rank": {"type": "integer", "minimum": 0, "description": "LoRA rank (>=1 for mode='lora' default 16; >=0 for mode='grpo' default 0)"},
                "world_size": {"type": "integer", "minimum": 1, "description": "Cluster GPU count (only mode='grpo' or 'recommend_parallel')"},
                "group_size": {"type": "integer", "default": 8, "minimum": 1, "description": "GRPO group size (only mode='grpo')"},
                "batch_size": {"type": "integer", "minimum": 1, "description": "Batch size / prompts_per_batch (only mode='lora' or 'grpo', default 4)"},
                "seq_len": {"type": "integer", "minimum": 1, "description": "Sequence length (only mode='lora' default 2048, or mode='grpo' >=2 splitting prompt/gen)"},
                "prompt_len": {"type": "integer", "minimum": 1, "description": "Prompt length (only mode='grpo', default 512)"},
                "gen_len": {"type": "integer", "minimum": 1, "description": "Generation length (only mode='grpo', default 512)"},
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_lint_triton",
        "description": "Static pre-GPU Roofline, SM-wave fill, SMEM limit, and coalescing linter for a @triton.jit kernel ('file.py:kernel_fn').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "'file.py:kernel_fn' or 'module:kernel_fn'"},
                "grid": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 1}, "default": [128]},
                "block_sizes": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
            },
            "required": ["target"],
            "additionalProperties": False,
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
                "eval_mode": {"type": "boolean", "description": "Evaluate in inference mode (defaults to false when include_backward=true, else true)"},
                "include_backward": {"type": "boolean", "default": False},
                "recompute_policy": {
                    "type": "string",
                    "enum": ["auto", "store_all", "recompute_cheap"],
                    "description": "Allowed only when include_backward=true (defaults to 'auto')",
                },
                "memory_budget_mb": {"type": "number", "exclusiveMinimum": 0.0},
                "max_regs_per_thread": {"type": "integer", "default": 128, "minimum": 1, "maximum": 255},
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
                "ncu_csv": {"type": "string", "description": "Optional Nsight Compute CSV path or raw text for MEASURED counter reconciliation"},
                "sass_dump": {"type": "string", "description": "Optional cuobjdump/nvdisasm SASS path or raw text"},
                "inductor_cache": {"type": "string", "description": "Optional TorchInductor / .triton/cache directory path"},
                "target_kernel_name": {"type": "string", "description": "Optional kernel name to bind identity in NCU/SASS reconciliation"},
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
        "name": "proofline_schedule",
        "description": (
            "Direct zero-GPU discrete kernel schedule solver for Attention (FlashAttention/GQA/MLA/Paged-KV/split-KV), "
            "MoE Grouped GEMM (routing skew & persistent vs padded vs looped), Row-wise Fused Reductions "
            "(RMSNorm/LayerNorm/Softmax/CrossEntropy/RoPE crossover), or Dense GEMM."
        ),
        "inputSchema": {
            "type": "object",
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "family": {"const": "attention"},
                        "gpu": {"type": "string", "default": "rtx5090_measured"},
                        "dtype": {"type": "string", "default": "bf16"},
                        "kv_dtype": {"type": "string"},
                        "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 20},
                        "max_regs_per_thread": {"type": "integer", "default": 255, "minimum": 1, "maximum": 255},
                        "batch": {"type": "integer", "minimum": 1},
                        "num_q_heads": {"type": "integer", "minimum": 1},
                        "num_kv_heads": {"type": "integer", "minimum": 1},
                        "q_len": {"type": "integer", "minimum": 1},
                        "kv_len": {"type": "integer", "minimum": 1},
                        "head_dim": {"type": "integer", "minimum": 1},
                        "v_head_dim": {"type": "integer", "minimum": 1},
                        "causal": {"type": "boolean", "default": True},
                        "mla_kv_lora_rank": {"type": "integer", "minimum": 1},
                        "mla_rope_dim": {"type": "integer", "minimum": 1},
                        "paged_kv_block_size": {"type": "integer", "minimum": 1},
                    },
                    "required": ["family"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "family": {"const": "moe"},
                        "gpu": {"type": "string", "default": "rtx5090_measured"},
                        "dtype": {"type": "string", "default": "bf16"},
                        "weight_dtype": {"type": "string"},
                        "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 20},
                        "max_regs_per_thread": {"type": "integer", "default": 255, "minimum": 1, "maximum": 255},
                        "num_experts": {"type": "integer", "minimum": 1},
                        "total_tokens": {"type": "integer", "minimum": 1},
                        "top_k_experts": {"type": "integer", "minimum": 1},
                        "hidden_dim": {"type": "integer", "minimum": 1},
                        "ffn_dim": {"type": "integer", "minimum": 1},
                        "routing_counts": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                        "skew_factor": {"type": "number", "minimum": 1.0},
                        "gated_mlp": {"type": "boolean", "default": True},
                    },
                    "required": ["family"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "family": {"const": "reduction"},
                        "gpu": {"type": "string", "default": "rtx5090_measured"},
                        "dtype": {"type": "string", "default": "bf16"},
                        "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 20},
                        "max_regs_per_thread": {"type": "integer", "default": 255, "minimum": 1, "maximum": 255},
                        "op_kind": {"type": "string", "enum": ["rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"]},
                        "num_rows": {"type": "integer", "minimum": 1},
                        "hidden_dim": {"type": "integer", "minimum": 1},
                    },
                    "required": ["family"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "family": {"const": "gemm"},
                        "gpu": {"type": "string", "default": "rtx5090_measured"},
                        "dtype": {"type": "string", "default": "bf16"},
                        "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 20},
                        "max_regs_per_thread": {"type": "integer", "default": 255, "minimum": 1, "maximum": 255},
                        "batch": {"type": "integer", "minimum": 1},
                        "m": {"type": "integer", "minimum": 1},
                        "n": {"type": "integer", "minimum": 1},
                        "k": {"type": "integer", "minimum": 1},
                        "use_z3": {"type": "boolean", "default": False},
                    },
                    "required": ["family"],
                    "additionalProperties": False,
                },
            ],
        },
    },
    {
        "name": "proofline_reconcile",
        "description": (
            "Reconcile Proofline's static/estimated optimization predictions against real Nsight Compute (`ncu --csv`), "
            "SASS disassembly (`cuobjdump --dump-sass`), TorchInductor/Triton cache artifacts, or `ptxas --verbose` logs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Optional PyTorch module spec to generate predictions for reconciliation"},
                "input_spec": {"type": "string", "description": "Required when target is provided"},
                "gpu": {"type": "string", "default": "rtx5090_measured"},
                "dtype": {"type": "string", "default": "bf16"},
                "ncu_csv": {"type": "string", "description": "Path or raw text of Nsight Compute CSV"},
                "sass_dump": {"type": "string", "description": "Path or raw text of cuobjdump/nvdisasm SASS"},
                "inductor_cache": {"type": "string", "description": "Directory path for TorchInductor debug or .triton/cache"},
                "ptxas_log": {"type": "string", "description": "Path or raw text of ptxas --verbose output"},
                "target_kernel_name": {"type": "string", "description": "Optional kernel name to bind identity in NCU/SASS dumps"},
            },
            "anyOf": [
                {"required": ["ncu_csv"]},
                {"required": ["sass_dump"]},
                {"required": ["inductor_cache"]},
                {"required": ["ptxas_log"]},
            ],
            "dependentRequired": {
                "target": ["input_spec"],
                "input_spec": ["target"],
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_bench",
        "description": (
            "Optional paired idle-GPU (or CPU) benchmark with L2 flush, interleaved A/B-B/A 95% bootstrap CI, "
            "and FP32 numerical parity gate turning UNMEASURED speedups into MEASURED evidence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {"type": "string", "description": "Baseline PyTorch spec ('file.py:Class(k=v)')"},
                "candidate": {"type": "string", "description": "Candidate PyTorch spec ('file.py:Class(k=v)')"},
                "input_spec": {"type": "string", "description": "Input shape/spec e.g. '1,256,512'"},
                "dtype": {"type": "string", "default": "bf16"},
                "backend": {"type": "string", "enum": ["cuda", "cpu", "mps"]},
                "warmup": {"type": "integer", "default": 8, "minimum": 0},
                "iters": {"type": "integer", "default": 30, "minimum": 1},
                "flush_l2": {"type": "boolean", "default": True},
                "allow_shared_gpu": {"type": "boolean", "default": False},
                "check_parity": {"type": "boolean", "default": True},
                "rtol": {"type": "number", "minimum": 0.0},
                "atol": {"type": "number", "minimum": 0.0},
                "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 9223372036854775807},
                "max_regression_pct": {"type": "number"},
            },
            "required": ["baseline", "candidate", "input_spec"],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_autoloop",
        "description": (
            "General-purpose closed-loop optimization accelerator: zero-GPU candidate pruning & Pareto ranking, "
            "residual latency gap attribution & stopping oracle, and stateful optimization session management."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["prune", "diagnose", "session_init", "session_status", "session_eval"]},
                "state_path": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Path to OptimizationSession JSON file"},
                "baseline": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Baseline module/factory spec"},
                "candidate": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Single candidate module/factory spec (for session_eval)"},
                "candidate_id": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Candidate ID (for session_eval)"},
                "candidates": {
                    "type": "array",
                    "minItems": 1,
                    "description": "List of model specs or schedule candidate dicts for zero-GPU pruning",
                    "items": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                },
                "input_spec": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Input shape/spec e.g. '4,128,512'"},
                "gpu": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Target GPU preset or profile JSON path (defaults to 'rtx5090_measured' for init/prune/diagnose; optional in session_eval and if supplied must match session GPU)"},
                "dtype": {"type": "string", "minLength": 1, "pattern": "\\S", "description": "Target numeric precision (defaults to 'bf16' for init/prune/diagnose; inherits session dtype in session_eval)"},
                "eval_mode": {"type": "boolean", "description": "Eval mode flag (defaults to True for init/prune/diagnose; inherits session eval_mode in session_eval)"},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 200},
                "min_expected_speedup_x": {"type": "number", "default": 1.0, "exclusiveMinimum": 0.0},
                "memory_budget_mb": {"type": "number", "exclusiveMinimum": 0.0},
                "max_regs_per_thread": {"type": "integer", "default": 128, "minimum": 1, "maximum": 255},
                "prune_pareto_dominated": {"type": "boolean", "default": False},
                "measured_latency_us": {"type": "number", "exclusiveMinimum": 0.0},
                "target_efficiency": {"type": "number", "default": 0.9, "minimum": 1e-3, "maximum": 1.0},
                "patience_no_gain": {"type": "integer", "default": 2, "minimum": 1, "maximum": 100},
                "min_remaining_headroom_x": {"type": "number", "default": 1.05, "minimum": 1.0},
                "ptx_source": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "ptxas_log": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "ncu_csv": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                "sass_dump": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                "inductor_cache": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                "inductor_code": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "backend": {"type": "string", "pattern": "^(cuda|cpu|mps|cuda:[0-9]+)$"},
                "warmup": {"type": "integer", "default": 4, "minimum": 0},
                "iters": {"type": "integer", "default": 12, "minimum": 1},
                "flush_l2": {"type": "boolean", "default": True},
                "allow_shared_gpu": {"type": "boolean", "default": False},
                "check_parity": {"type": "boolean", "default": True},
                "skip_prune": {"type": "boolean", "default": False},
                "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 9223372036854775807},
                "notes": {"type": "string"},
            },
            "required": ["action"],
            "allOf": [
                {
                    "if": {"properties": {"action": {"const": "session_status"}}},
                    "then": {
                        "required": ["action", "state_path"],
                        "properties": {
                            "action": {"const": "session_status"},
                            "state_path": {"type": "string", "minLength": 1, "pattern": "\\S"},
                        },
                        "additionalProperties": False,
                    },
                },
                {
                    "if": {"properties": {"action": {"const": "session_init"}}},
                    "then": {
                        "required": ["action", "state_path", "baseline", "input_spec"],
                        "properties": {
                            "action": {"const": "session_init"},
                            "state_path": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "baseline": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "input_spec": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "gpu": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "dtype": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "eval_mode": {"type": "boolean"},
                            "memory_budget_mb": {"type": "number", "exclusiveMinimum": 0.0},
                            "max_regs_per_thread": {"type": "integer", "minimum": 1, "maximum": 255},
                            "target_efficiency": {"type": "number", "minimum": 1e-3, "maximum": 1.0},
                            "patience_no_gain": {"type": "integer", "minimum": 1, "maximum": 100},
                            "min_expected_speedup_x": {"type": "number", "exclusiveMinimum": 0.0},
                            "min_remaining_headroom_x": {"type": "number", "minimum": 1.0},
                        },
                        "additionalProperties": False,
                    },
                },
                {
                    "if": {"properties": {"action": {"const": "session_eval"}}},
                    "then": {
                        "required": ["action", "state_path", "candidate_id", "baseline", "candidate", "input_spec"],
                        "properties": {
                            "action": {"const": "session_eval"},
                            "state_path": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "candidate_id": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "baseline": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "candidate": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "input_spec": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "gpu": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "dtype": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "eval_mode": {"type": "boolean"},
                            "backend": {"type": "string", "pattern": "^(cuda|cpu|mps|cuda:[0-9]+)$"},
                            "warmup": {"type": "integer", "minimum": 0},
                            "iters": {"type": "integer", "minimum": 1},
                            "flush_l2": {"type": "boolean"},
                            "allow_shared_gpu": {"type": "boolean"},
                            "check_parity": {"type": "boolean"},
                            "seed": {"type": "integer", "minimum": 0, "maximum": 9223372036854775807},
                            "skip_prune": {"type": "boolean"},
                            "ptx_source": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "ptxas_log": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "ncu_csv": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            "sass_dump": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            "inductor_cache": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            "notes": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                {
                    "if": {"properties": {"action": {"const": "prune"}}},
                    "then": {
                        "required": ["action", "baseline", "candidates", "input_spec"],
                        "properties": {
                            "action": {"const": "prune"},
                            "baseline": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "candidates": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            },
                            "input_spec": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "gpu": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "dtype": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "eval_mode": {"type": "boolean"},
                            "top_k": {"type": "integer", "minimum": 1, "maximum": 200},
                            "min_expected_speedup_x": {"type": "number", "exclusiveMinimum": 0.0},
                            "memory_budget_mb": {"type": "number", "exclusiveMinimum": 0.0},
                            "max_regs_per_thread": {"type": "integer", "minimum": 1, "maximum": 255},
                            "prune_pareto_dominated": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    },
                },
                {
                    "if": {"properties": {"action": {"const": "diagnose"}}},
                    "then": {
                        "required": ["action", "baseline", "input_spec"],
                        "properties": {
                            "action": {"const": "diagnose"},
                            "baseline": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "input_spec": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "gpu": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "dtype": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "eval_mode": {"type": "boolean"},
                            "measured_latency_us": {"type": "number", "exclusiveMinimum": 0.0},
                            "ptx_source": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "ptxas_log": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "ncu_csv": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            "sass_dump": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            "inductor_cache": {"anyOf": [{"type": "string", "minLength": 1, "pattern": "\\S"}, {"type": "object", "minProperties": 1}]},
                            "inductor_code": {"type": "string", "minLength": 1, "pattern": "\\S"},
                            "target_efficiency": {"type": "number", "minimum": 1e-3, "maximum": 1.0},
                            "patience_no_gain": {"type": "integer", "minimum": 1, "maximum": 100},
                            "min_remaining_headroom_x": {"type": "number", "minimum": 1.0},
                        },
                        "additionalProperties": False,
                    },
                },
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_locate_error",
        "description": (
            "Locate which operator/layer and root cause (precision vs formula bug vs race/TF32) "
            "explains numerical discrepancy between candidate and baseline, with worst-element witness and causal substitution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "candidate": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "input_spec": {"type": "string", "minLength": 1, "pattern": "\\S"},
                "dtype": {"type": "string", "default": "bf16", "minLength": 1, "pattern": "\\S"},
                "backend": {"type": "string", "pattern": "^(cuda|cpu|mps|cuda:[0-9]+)$"},
                "rtol": {"type": "number", "minimum": 0.0},
                "atol": {"type": "number", "minimum": 0.0},
                "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 9223372036854775807},
                "eval_mode": {"type": "boolean", "default": True},
                "ptx_source": {"type": "string", "minLength": 1, "pattern": "\\S"},
            },
            "required": ["baseline", "candidate", "input_spec"],
            "additionalProperties": False,
        },
    },
]


def _req_nonempty_str(args: dict[str, Any], key: str, default: str | None = None) -> str:
    val = args.get(key, default) if key in args else default
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{key}' must be a non-empty string, got {val!r}")
    return val.strip()


def _req_strict_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    if key not in args:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise ValueError(f"'{key}' must be a boolean, got {type(val).__name__}: {val!r}")
    return val


def _req_strict_int(args: dict[str, Any], key: str, default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    val = args[key] if key in args else default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{key}' must be an integer, got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' must be <= {max_val}, got {val}")
    return val


def _req_strict_float(
    args: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    val = args[key] if key in args else default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"'{key}' must be a finite number, got {type(val).__name__}: {val!r}")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"'{key}' must be finite, got overflowing integer") from exc
    if not math.isfinite(fv):
        raise ValueError(f"'{key}' must be finite, got {val!r}")
    if min_val is not None and ((fv <= min_val) if exclusive_min else (fv < min_val)):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"'{key}' must be {op} {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"'{key}' must be <= {max_val}, got {fv}")
    return fv


def _is_llm_target(target: str) -> bool:
    from .subcommands import _is_llm_like

    return _is_llm_like(target)


def _reject_unknown_keys(args: dict[str, Any], allowed: set[str] | frozenset[str], tool_name: str) -> None:
    extra = sorted(k for k in args if k not in allowed)
    if extra:
        raise ValueError(f"{tool_name} received unsupported argument(s): {extra}")


def _run_target_check(args: dict[str, Any]) -> dict[str, Any]:
    from .cli import _instantiate_model, _resolve_llm_config, parse_input_spec
    from .ecosystem import analyze_onnx_file
    from .llm_moe import analyze_gguf_generation, analyze_llm_generation
    from .meter import analyze
    from .subcommands import _parse_single_gpu_spec

    _reject_unknown_keys(
        args,
        {"target", "input_spec", "gpu", "dtype", "prompt_len", "gen_len", "quant", "formal_z3"},
        "proofline_check",
    )
    target = _req_nonempty_str(args, "target")
    gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
    gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_check/proofline_diff")
    dtype = _req_nonempty_str(args, "dtype", "bf16")
    prompt_len = _req_strict_int(args, "prompt_len", 4096, min_val=1)
    gen_len = _req_strict_int(args, "gen_len", 256, min_val=1)
    quant = _req_nonempty_str(args, "quant", "w4a16")
    formal_z3 = _req_strict_bool(args, "formal_z3", False)

    if target.lower().endswith(".onnx"):
        if formal_z3:
            raise ValueError("formal_z3=True on proofline_check is only supported for PyTorch module targets, got .onnx")
        rep = analyze_onnx_file(target, gpu=gpu, dtype=dtype)
        rep.pop("dag", None)
        return rep
    if target.lower().endswith(".gguf"):
        if formal_z3:
            raise ValueError("formal_z3=True on proofline_check is only supported for PyTorch module targets, got .gguf")
        return analyze_gguf_generation(
            target,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
        )
    if _is_llm_target(target):
        if formal_z3:
            raise ValueError("formal_z3=True on proofline_check is only supported for PyTorch module targets, got LLM config/preset")
        cfg = _resolve_llm_config(target)
        return analyze_llm_generation(
            cfg,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=quant,
        )

    if "input_spec" not in args or args.get("input_spec") is None:
        raise ValueError("input_spec is required for PyTorch module targets (e.g. '1,256,512')")
    input_spec = _req_nonempty_str(args, "input_spec")
    _lbl, model = _instantiate_model(target, meta_init=True)
    inp = parse_input_spec(input_spec, default_dtype=dtype)
    rep = analyze(model, inp, gpu, dtype=dtype, quiet=True)
    out = {k: v for k, v in rep.items() if k not in ("rec", "stages")}
    if formal_z3:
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
    from .subcommands import _fit_quantization_sweep, _parse_gpu_spec, _parse_single_gpu_spec
    from .training_and_concurrency import analyze_grpo_step, analyze_lora_training, analyze_training_saturation

    if name == "proofline_check":
        return _run_target_check(args)

    if name == "proofline_fit":
        _reject_unknown_keys(
            args,
            {"target", "gpu", "compare_gpus", "prompt_len", "gen_len", "quant", "ttft_slo_ms", "tpot_slo_ms", "prefix_cache_hit_rate"},
            "proofline_fit",
        )
        target = _req_nonempty_str(args, "target")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        gpu, n_gpu = _parse_gpu_spec(gpu_spec)
        prompt_len = _req_strict_int(args, "prompt_len", 4096, min_val=1)
        gen_len = _req_strict_int(args, "gen_len", 512, min_val=1)
        quant = _req_nonempty_str(args, "quant", "w4a16")
        ttft_slo = _req_strict_float(args, "ttft_slo_ms", 1000.0, min_val=1e-9)
        tpot_slo = _req_strict_float(args, "tpot_slo_ms", 50.0, min_val=1e-9)
        hit = _req_strict_float(args, "prefix_cache_hit_rate", 0.0, min_val=0.0, max_val=1.0)
        if "compare_gpus" in args:
            cmp_raw = args["compare_gpus"]
            if not isinstance(cmp_raw, list) or not all(isinstance(x, str) and x.strip() for x in cmp_raw):
                raise ValueError("'compare_gpus' must be a list of non-empty GPU spec strings")
            cmp_list: list[str] | None = [x.strip() for x in cmp_raw]
        else:
            cmp_list = None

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
        sweep, sweep_scope = _fit_quantization_sweep(
            cfg,
            gpu,
            num_gpus=n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            ttft_slo_ms=ttft_slo,
            tpot_slo_ms=tpot_slo,
            prefix_cache_hit_rate=hit,
        )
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
            "quant_sweep_scope": sweep_scope,
            "quant_sweep_num_gpus": n_gpu,
            "moe_offload": offload,
            "launch_configs": launch,
        }
        if cmp_list:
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
        _reject_unknown_keys(
            args,
            {"target_a", "target_b", "input_spec", "gpu_a", "gpu_b", "dtype", "max_regression_pct"},
            "proofline_diff",
        )
        target_a = _req_nonempty_str(args, "target_a")
        target_b = _req_nonempty_str(args, "target_b")
        gpu_a = _req_nonempty_str(args, "gpu_a", "rtx5090_measured")
        gpu_b = _req_nonempty_str(args, "gpu_b") if "gpu_b" in args else gpu_a
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        max_reg = _req_strict_float(args, "max_regression_pct", 0.0) if "max_regression_pct" in args else None
        chk_a: dict[str, Any] = {"target": target_a, "gpu": gpu_a, "dtype": dtype}
        chk_b: dict[str, Any] = {"target": target_b, "gpu": gpu_b, "dtype": dtype}
        if "input_spec" in args:
            inp_s = _req_nonempty_str(args, "input_spec")
            chk_a["input_spec"] = inp_s
            chk_b["input_spec"] = inp_s
        rep_a = _run_target_check(chk_a)
        rep_b = _run_target_check(chk_b)
        d = diff_reports(
            rep_a,
            rep_b,
            label_a=f"{target_a}@{gpu_a}",
            label_b=f"{target_b}@{gpu_b}",
            max_regression_pct=max_reg,
        )
        d["markdown"] = format_diff_markdown(d)
        return d

    if name == "proofline_advise":
        target, input_spec, gpu_spec, dtype, include_backward = _parse_advise_args(args)
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_advise")
        if target.lower().endswith(".gguf"):
            return advise_gguf_graph(target, gpu=gpu)
        assert input_spec is not None
        _lbl, model = _instantiate_model(target, meta_init=True)
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        return advise_torch_graph(model, inp, gpu=gpu, dtype=dtype, include_backward=include_backward)

    if name == "proofline_plan":
        _reject_unknown_keys(
            args,
            {
                "mode", "target", "input_spec", "gpu", "dtype", "base_quant",
                "lora_rank", "world_size", "group_size", "batch_size", "seq_len", "prompt_len", "gen_len",
            },
            "proofline_plan",
        )
        for ak, av in args.items():
            if av is None:
                raise ValueError(f"'{ak}' must not be null (omit the field to use default)")
        mode = _req_nonempty_str(args, "mode", "lora")
        if mode not in ("train_saturate", "lora", "grpo", "recommend_parallel"):
            raise ValueError(f"'mode' must be one of 'train_saturate', 'lora', 'grpo', 'recommend_parallel', got {mode!r}")
        mode_allowed: dict[str, set[str]] = {
            "lora": {"mode", "target", "input_spec", "gpu", "dtype", "base_quant", "lora_rank", "batch_size", "seq_len"},
            "grpo": {"mode", "target", "gpu", "dtype", "base_quant", "lora_rank", "world_size", "group_size", "batch_size", "seq_len", "prompt_len", "gen_len"},
            "recommend_parallel": {"mode", "target", "input_spec", "gpu", "dtype", "world_size"},
            "train_saturate": {"mode", "target", "input_spec", "gpu", "dtype"},
        }
        disallowed = sorted(set(args.keys()) - mode_allowed[mode])
        if disallowed:
            raise ValueError(
                f"Argument(s) {disallowed} are not supported for proofline_plan mode={mode!r}"
            )
        target = _req_nonempty_str(args, "target")
        if target.strip().lower().endswith(".gguf"):
            raise ValueError("GGUF targets are supported by proofline_check/proofline_fit/proofline_advise, not proofline_plan")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        if mode in ("grpo", "recommend_parallel"):
            gpu, n_gpu = _parse_gpu_spec(gpu_spec)
        else:
            gpu = _parse_single_gpu_spec(gpu_spec, command=f"proofline_plan(mode={mode!r})")
            n_gpu = 1
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        if mode == "lora":
            base_quant = _req_nonempty_str(args, "base_quant", "nf4")
            lora_r = _req_strict_int(args, "lora_rank", 16, min_val=1)
            batch_sz = _req_strict_int(args, "batch_size", 4, min_val=1)
            seq_l = _req_strict_int(args, "seq_len", 2048, min_val=1)
            if _is_llm_target(target):
                cfg = _resolve_llm_config(target)
                return analyze_lora_training(
                    cfg,
                    gpu,
                    dtype=dtype,
                    base_quant=base_quant,
                    rank=lora_r,
                    batch_size=batch_sz,
                    seq_len=seq_l,
                )
            if "input_spec" not in args:
                raise ValueError("input_spec is required for PyTorch module LoRA planning")
            inp_s = _req_nonempty_str(args, "input_spec")
            _lbl, model = _instantiate_model(target, meta_init=True)
            inp = parse_input_spec(inp_s, default_dtype=dtype)
            return analyze_lora_training(
                model,
                gpu,
                example_input=inp,
                dtype=dtype,
                base_quant=base_quant,
                rank=lora_r,
                batch_size=batch_sz,
                seq_len=seq_l,
            )
        if mode == "grpo":
            cfg = _resolve_llm_config(target)
            ws_grpo = _req_strict_int(args, "world_size", n_gpu, min_val=1)
            grp_sz = _req_strict_int(args, "group_size", 8, min_val=1)
            grpo_r = _req_strict_int(args, "lora_rank", 0, min_val=0)
            batch_sz = _req_strict_int(args, "batch_size", 4, min_val=1)
            if "seq_len" in args and ("prompt_len" in args or "gen_len" in args):
                raise ValueError("'seq_len' cannot be combined with 'prompt_len' or 'gen_len' for mode='grpo'")
            if "seq_len" in args:
                sl_g = _req_strict_int(args, "seq_len", 1024, min_val=2)
                p_len = sl_g // 2
                g_len = sl_g - p_len
            else:
                p_len = _req_strict_int(args, "prompt_len", 512, min_val=1)
                g_len = _req_strict_int(args, "gen_len", 512, min_val=1)
            q_rollout = _req_nonempty_str(args, "base_quant", dtype)
            return analyze_grpo_step(
                cfg,
                gpu,
                num_gpus=ws_grpo,
                prompt_len=p_len,
                gen_len=g_len,
                group_size=grp_sz,
                prompts_per_batch=batch_sz,
                quant_rollout=q_rollout,
                train_dtype=dtype,
                lora_rank=grpo_r,
            )
        if mode == "recommend_parallel":
            ws = _req_strict_int(args, "world_size", n_gpu if n_gpu > 1 else 4, min_val=1)
            if _is_llm_target(target):
                cfg = _resolve_llm_config(target)
                return recommend_optimal_parallelism(cfg, gpu=gpu, world_size=ws, dtype=dtype, phase="train")
            if "input_spec" not in args:
                raise ValueError("input_spec is required for PyTorch module parallel recommendation")
            inp_s = _req_nonempty_str(args, "input_spec")
            _lbl, model = _instantiate_model(target, meta_init=True)
            inp = parse_input_spec(inp_s, default_dtype=dtype)
            return recommend_optimal_parallelism(model, inp, gpu=gpu, world_size=ws, dtype=dtype, phase="train")
        # mode == "train_saturate"
        if "input_spec" not in args:
            raise ValueError("input_spec is required for PyTorch module train_saturate planning")
        inp_s = _req_nonempty_str(args, "input_spec")
        _lbl, model = _instantiate_model(target, meta_init=True)
        inp = parse_input_spec(inp_s, default_dtype=dtype)
        return analyze_training_saturation(model, inp, gpu=gpu, dtype=dtype)

    if name == "proofline_lint_triton":
        _reject_unknown_keys(args, {"target", "grid", "block_sizes", "gpu", "dtype"}, "proofline_lint_triton")
        target = _req_nonempty_str(args, "target")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        if "grid" in args:
            raw_grid = args["grid"]
            if not isinstance(raw_grid, list) or len(raw_grid) == 0:
                raise ValueError("'grid' must be a non-empty list of positive integers")
            grid_vals: list[int] = []
            for gx in raw_grid:
                if isinstance(gx, bool) or not isinstance(gx, int) or gx <= 0:
                    raise ValueError(f"'grid' entries must be positive integers, got {gx!r}")
                grid_vals.append(gx)
            grid = tuple(grid_vals)
        else:
            grid = (128,)
        if "block_sizes" in args:
            block_sizes = args["block_sizes"]
            if not isinstance(block_sizes, dict):
                raise ValueError("'block_sizes' must be an object mapping block names to positive integers")
            clean_bs: dict[str, int] = {}
            for bk, bv in block_sizes.items():
                if not isinstance(bk, str) or not bk.strip():
                    raise ValueError(f"'block_sizes' keys must be non-empty strings, got {bk!r}")
                bk_s = bk.strip()
                if bk_s in clean_bs:
                    raise ValueError(f"Duplicate 'block_sizes' key after stripping whitespace: {bk_s!r}")
                if isinstance(bv, bool) or not isinstance(bv, int) or bv <= 0:
                    raise ValueError(f"'block_sizes[{bk!r}]' must be a positive integer, got {bv!r}")
                clean_bs[bk_s] = bv
            block_sizes = clean_bs
        else:
            block_sizes = None
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_lint_triton")
        fn = load_target(target)
        return lint_triton_kernel(
            fn,
            grid=grid,
            block_sizes=block_sizes,
            dtype=dtype,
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
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_blueprint")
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
                import re as _re

                low_pa = arch_val.strip().lower()
                p_key = preset_by_low.get(low_pa)
                if p_key is not None and str(GPU_PRESETS[p_key].arch).startswith("sm"):
                    arch_val = GPU_PRESETS[p_key].arch
                elif not _re.match(r"^sm_?\d+[a-z]?$", low_pa):
                    dev_pa = _parse_single_gpu_spec(arch_val, command="proofline_verify_ptx")
                    if str(dev_pa.arch).startswith("sm"):
                        arch_val = dev_pa.arch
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
            _parse_single_gpu_spec(arch_val, command="proofline_verify_ptx")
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
        from .meter import _parse_dtype
        from .optimizer import VALID_DEPTHS, optimize_module

        allowed = {
            "target", "input_spec", "gpu", "dtype", "depth", "top_k", "eval_mode",
            "include_backward", "recompute_policy", "memory_budget_mb",
            "max_regs_per_thread", "emit_triton", "use_z3",
            "ptx_source", "ptxas_log", "inductor_code", "trace_json",
            "ncu_csv", "sass_dump", "inductor_cache", "target_kernel_name",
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
        has_recompute = "recompute_policy" in args
        has_mem_budget = "memory_budget_mb" in args
        if not include_backward and (has_recompute or has_mem_budget):
            raise ValueError("recompute_policy and memory_budget_mb require include_backward=true")
        recompute_policy = args.get("recompute_policy")
        memory_budget_mb = args.get("memory_budget_mb")
        if has_recompute:
            if not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap"):
                raise ValueError("recompute_policy must be one of 'auto', 'store_all', 'recompute_cheap'")
        if has_mem_budget:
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
        for k_opt in ("ptx_source", "ptxas_log", "inductor_code", "trace_json", "ncu_csv", "sass_dump", "inductor_cache", "target_kernel_name"):
            if k_opt in args:
                val = args[k_opt]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{k_opt} must be a non-empty string when provided")
                opt_strs[k_opt] = val
            else:
                opt_strs[k_opt] = None
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_optimize")
        inp = parse_input_spec(input_spec, default_dtype=dtype)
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
            ncu_csv=opt_strs["ncu_csv"],
            sass_dump=opt_strs["sass_dump"],
            inductor_cache=opt_strs["inductor_cache"],
            target_kernel_name=opt_strs["target_kernel_name"],
        )

    if name == "proofline_schedule":
        from .non_gemm_solvers import (
            solve_attention_schedule,
            solve_fused_reduction_schedule,
            solve_moe_grouped_gemm_schedule,
        )
        from .schedule_solver import prove_schedule_z3, solve_gemm_schedule

        fam = args.get("family")
        if not isinstance(fam, str) or fam not in ("attention", "moe", "reduction", "gemm"):
            raise ValueError("family must be one of 'attention', 'moe', 'reduction', 'gemm'")

        common_keys = {"family", "gpu", "dtype", "top_k", "max_regs_per_thread"}
        family_allowed = {
            "attention": common_keys | {
                "batch", "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim",
                "v_head_dim", "causal", "kv_dtype", "mla_kv_lora_rank", "mla_rope_dim", "paged_kv_block_size",
            },
            "moe": common_keys | {
                "num_experts", "total_tokens", "top_k_experts", "hidden_dim", "ffn_dim",
                "routing_counts", "skew_factor", "gated_mlp", "weight_dtype",
            },
            "reduction": common_keys | {"op_kind", "num_rows", "hidden_dim"},
            "gemm": common_keys | {"batch", "m", "n", "k", "use_z3"},
        }
        unk_s = set(args.keys()) - family_allowed[fam]
        if unk_s:
            raise ValueError(f"unsupported argument(s) for proofline_schedule(family={fam!r}): {', '.join(sorted(unk_s))}")

        gpu_spec = args.get("gpu", "rtx5090_measured")
        dtype = args.get("dtype", "bf16")
        if not isinstance(gpu_spec, str) or not gpu_spec.strip():
            raise ValueError("gpu must be a non-empty string")
        if not isinstance(dtype, str) or not dtype.strip():
            raise ValueError("dtype must be a non-empty string")
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_schedule")

        top_k = args.get("top_k", 3)
        max_regs = args.get("max_regs_per_thread", 255)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
            raise ValueError("top_k must be an integer in [1, 20]")
        if isinstance(max_regs, bool) or not isinstance(max_regs, int) or max_regs < 1 or max_regs > 255:
            raise ValueError("max_regs_per_thread must be an integer in [1, 255]")

        def _mcp_opt_pos_int(key: str, default: int | None = None) -> int | None:
            if key not in args:
                return default
            v = args[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{key} must be a positive integer, got {v!r}")
            return int(v)

        if fam == "attention":
            causal_v = args.get("causal", True)
            if not isinstance(causal_v, bool):
                raise ValueError("causal must be a boolean")
            if "kv_dtype" in args and (not isinstance(args["kv_dtype"], str) or not args["kv_dtype"].strip()):
                raise ValueError("kv_dtype must be a non-empty string")
            return solve_attention_schedule(
                batch=_mcp_opt_pos_int("batch", 1),  # type: ignore[arg-type]
                num_q_heads=_mcp_opt_pos_int("num_q_heads", 32),  # type: ignore[arg-type]
                num_kv_heads=_mcp_opt_pos_int("num_kv_heads", None),
                q_len=_mcp_opt_pos_int("q_len", 1),  # type: ignore[arg-type]
                kv_len=_mcp_opt_pos_int("kv_len", 4096),  # type: ignore[arg-type]
                head_dim=_mcp_opt_pos_int("head_dim", 128),  # type: ignore[arg-type]
                v_head_dim=_mcp_opt_pos_int("v_head_dim", None),
                causal=causal_v,
                dtype=dtype,
                kv_dtype=args.get("kv_dtype"),
                device=gpu,
                mla_kv_lora_rank=_mcp_opt_pos_int("mla_kv_lora_rank", None),
                mla_rope_dim=_mcp_opt_pos_int("mla_rope_dim", 64),  # type: ignore[arg-type]
                paged_kv_block_size=_mcp_opt_pos_int("paged_kv_block_size", None),
                top_k=top_k,
                max_regs_per_thread=max_regs,
            )
        if fam == "moe":
            skew_v = args.get("skew_factor", 1.0)
            if isinstance(skew_v, bool) or not isinstance(skew_v, (int, float)) or not math.isfinite(float(skew_v)) or float(skew_v) < 1.0:
                raise ValueError("skew_factor must be a finite number >= 1.0")
            gated_v = args.get("gated_mlp", True)
            if not isinstance(gated_v, bool):
                raise ValueError("gated_mlp must be a boolean")
            if "weight_dtype" in args and (not isinstance(args["weight_dtype"], str) or not args["weight_dtype"].strip()):
                raise ValueError("weight_dtype must be a non-empty string")
            rc_arg = args.get("routing_counts") if "routing_counts" in args else None
            if "routing_counts" in args:
                if not isinstance(rc_arg, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in rc_arg):
                    raise ValueError("routing_counts must be a JSON array of non-negative integers")
            return solve_moe_grouped_gemm_schedule(
                num_experts=_mcp_opt_pos_int("num_experts", 64),  # type: ignore[arg-type]
                total_tokens=_mcp_opt_pos_int("total_tokens", 128),  # type: ignore[arg-type]
                top_k_experts=_mcp_opt_pos_int("top_k_experts", 8),  # type: ignore[arg-type]
                hidden_dim=_mcp_opt_pos_int("hidden_dim", 4096),  # type: ignore[arg-type]
                ffn_dim=_mcp_opt_pos_int("ffn_dim", 14336),  # type: ignore[arg-type]
                routing_counts=rc_arg,
                skew_factor=float(skew_v),
                gated_mlp=gated_v,
                dtype=dtype,
                weight_dtype=args.get("weight_dtype"),
                device=gpu,
                top_k=top_k,
                max_regs_per_thread=max_regs,
            )
        if fam == "reduction":
            op_k = args.get("op_kind", "rmsnorm")
            if not isinstance(op_k, str) or not op_k.strip():
                raise ValueError("op_kind must be a non-empty string")
            return solve_fused_reduction_schedule(
                num_rows=_mcp_opt_pos_int("num_rows", 256),  # type: ignore[arg-type]
                hidden_dim=_mcp_opt_pos_int("hidden_dim", 4096),  # type: ignore[arg-type]
                op_kind=op_k,
                dtype=dtype,
                device=gpu,
                top_k=top_k,
                max_regs_per_thread=max_regs,
            )
        use_z3_v = args.get("use_z3", False)
        if not isinstance(use_z3_v, bool):
            raise ValueError("use_z3 must be a boolean")
        m_g = _mcp_opt_pos_int("m", 128)
        n_g = _mcp_opt_pos_int("n", 4096)
        k_g = _mcp_opt_pos_int("k", 4096)
        b_g = _mcp_opt_pos_int("batch", 1)
        assert m_g is not None and n_g is not None and k_g is not None and b_g is not None
        rep_g = solve_gemm_schedule(
            m_g,
            n_g,
            k_g,
            batch=b_g,
            dtype=dtype,
            device=gpu,
            top_k=top_k,
            max_regs_per_thread=max_regs,
        )
        if use_z3_v:
            rep_g["z3_certificate"] = prove_schedule_z3(
                m_g,
                n_g,
                k_g,
                gpu,
                batch=b_g,
                dtype=dtype,
                max_regs_per_thread=max_regs,
            )
        return rep_g

    if name == "proofline_reconcile":
        from .hw_evidence import reconcile_hardware_evidence
        from .optimizer import optimize_module

        allowed_r = {"target", "input_spec", "gpu", "dtype", "ncu_csv", "sass_dump", "inductor_cache", "ptxas_log", "target_kernel_name"}
        unk_r = set(args.keys()) - allowed_r
        if unk_r:
            raise ValueError(f"unknown argument(s) for proofline_reconcile: {', '.join(sorted(unk_r))}")
        str_args: dict[str, str | None] = {}
        for k in allowed_r:
            if k in args:
                val = args[k]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{k} must be a non-empty string when provided")
                str_args[k] = val
            else:
                str_args[k] = None
        if not any(str_args[k] is not None for k in ("ncu_csv", "sass_dump", "inductor_cache", "ptxas_log")):
            raise ValueError("proofline_reconcile requires at least one of ncu_csv, sass_dump, inductor_cache, ptxas_log")
        if (str_args["target"] is None) != (str_args["input_spec"] is None):
            raise ValueError("target and input_spec must be provided together in proofline_reconcile")
        gpu_spec = str_args["gpu"] or "rtx5090_measured"
        dtype = str_args["dtype"] or "bf16"
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_reconcile")
        plan_opt: dict[str, Any] | None = None
        if str_args["target"] is not None:
            inp = parse_input_spec(str_args["input_spec"], default_dtype=dtype)
            _lbl, mod = _instantiate_model(str_args["target"], meta_init=True)
            plan_opt = optimize_module(mod, inp, gpu=gpu, dtype=dtype, depth="kernel")
        return reconcile_hardware_evidence(
            plan_opt,
            ncu_csv=str_args["ncu_csv"],
            sass_dump=str_args["sass_dump"],
            inductor_cache=str_args["inductor_cache"],
            ptxas_log=str_args["ptxas_log"],
            device=gpu,
            target_kernel_name=str_args["target_kernel_name"],
        )

    if name == "proofline_bench":
        import torch
        from .bench import _isolated_rng_context, benchmark_pair

        allowed_b = {
            "baseline", "candidate", "input_spec", "dtype", "backend", "warmup", "iters",
            "flush_l2", "allow_shared_gpu", "check_parity", "rtol", "atol", "seed", "max_regression_pct",
        }
        unk_b = set(args.keys()) - allowed_b
        if unk_b:
            raise ValueError(f"unknown argument(s) for proofline_bench: {', '.join(sorted(unk_b))}")
        for req_k in ("baseline", "candidate", "input_spec"):
            if not isinstance(args.get(req_k), str) or not str(args.get(req_k)).strip():
                raise ValueError(f"proofline_bench requires non-empty string '{req_k}'")
        seed_raw = args.get("seed", 0)
        if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or seed_raw < 0 or seed_raw > (2**63 - 1):
            raise ValueError("seed must be an integer in [0, 2^63-1]")
        dtype = args.get("dtype", "bf16")
        if not isinstance(dtype, str) or not dtype.strip():
            raise ValueError("dtype must be a non-empty string")
        if "backend" in args and (not isinstance(args["backend"], str) or args["backend"] not in ("cuda", "cpu", "mps")):
            raise ValueError("backend must be one of 'cuda', 'cpu', 'mps'")
        for bk in ("flush_l2", "allow_shared_gpu", "check_parity"):
            if bk in args and not isinstance(args[bk], bool):
                raise ValueError(f"{bk} must be a boolean")
        warmup_v = args.get("warmup", 8)
        iters_v = args.get("iters", 30)
        if isinstance(warmup_v, bool) or not isinstance(warmup_v, int) or warmup_v < 0:
            raise ValueError("warmup must be an integer >= 0")
        if isinstance(iters_v, bool) or not isinstance(iters_v, int) or iters_v < 1:
            raise ValueError("iters must be an integer >= 1")
        for fk in ("rtol", "atol", "max_regression_pct"):
            if fk in args:
                fv = args[fk]
                if isinstance(fv, bool) or not isinstance(fv, (int, float)) or not math.isfinite(float(fv)):
                    raise ValueError(f"{fk} must be a finite number")
                if fk in ("rtol", "atol") and float(fv) < 0.0:
                    raise ValueError(f"{fk} must be >= 0")
        # Isolate CPU + ALL initialized CUDA/MPS/Python/NumPy RNG across instantiation, input creation, AND benchmark!
        # Both baseline and candidate receive an IDENTICAL full RNG stream (Python random + NumPy + Torch CPU + CUDA/MPS).
        from .subcommands import _seed_all_rngs_for_init

        cpu_dev = torch.device("cpu")
        with _isolated_rng_context(cpu_dev, 0, seed=None):
            _seed_all_rngs_for_init(seed_raw)
            lb, base_mod = _instantiate_model(args["baseline"], meta_init=False)
            _seed_all_rngs_for_init(seed_raw)
            lc, cand_mod = _instantiate_model(args["candidate"], meta_init=False)
            _seed_all_rngs_for_init(seed_raw)
            inp = parse_input_spec(args["input_spec"], default_dtype=dtype)
            return benchmark_pair(
                base_mod,
                cand_mod,
                inp,
                dtype=dtype,
                backend=args.get("backend"),
                warmup=warmup_v,
                iters=iters_v,
                flush_l2=args.get("flush_l2", True),
                allow_shared_gpu=args.get("allow_shared_gpu", False),
                check_parity=args.get("check_parity", True),
                rtol=args.get("rtol"),
                atol=args.get("atol"),
                seed=seed_raw,
                max_regression_pct=args.get("max_regression_pct"),
                label_baseline=lb,
                label_candidate=lc,
            )

    if name == "proofline_autoloop":
        from .autoloop import OptimizationSession, diagnose_optimization_gap, prune_and_rank_candidates
        from .subcommands import (
            _baseline_spec_source_sha256,
            _isolated_rng_context_for_autoloop,
            _seed_all_rngs_for_init,
        )

        def _opt_str_arg(k: str) -> str | None:
            if k not in args:
                return None
            v = args[k]
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"{k} must be a non-empty string if provided")
            return v.strip()

        def _opt_raw_str_arg(k: str) -> str | None:
            if k not in args:
                return None
            v = args[k]
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"{k} must be a non-empty string if provided")
            v_strip = v.strip()
            if "\n" not in v and "\r" not in v and os.path.isfile(v_strip):
                return v_strip
            return v

        def _opt_str_or_map_arg(k: str) -> str | dict[str, Any] | None:
            if k not in args:
                return None
            v = args[k]
            if isinstance(v, dict):
                if not v:
                    raise ValueError(f"{k} must be a non-empty string or non-empty object if provided")
                return v
            if isinstance(v, str) and v.strip():
                return v.strip()
            raise ValueError(f"{k} must be a non-empty string or non-empty object if provided")

        def _opt_raw_str_or_map_arg(k: str) -> str | dict[str, Any] | None:
            if k not in args:
                return None
            v = args[k]
            if isinstance(v, dict):
                if not v:
                    raise ValueError(f"{k} must be a non-empty string or non-empty object if provided")
                return v
            if isinstance(v, str) and v.strip():
                v_strip = v.strip()
                if "\n" not in v and "\r" not in v and os.path.isfile(v_strip):
                    return v_strip
                return v
            raise ValueError(f"{k} must be a non-empty string or non-empty object if provided")

        def _opt_backend_arg() -> str | None:
            if "backend" not in args:
                return None
            bv = args["backend"]
            if not isinstance(bv, str):
                raise ValueError(f"backend must be 'cuda', 'cpu', 'mps', or 'cuda:<idx>', got {bv!r}")
            bs = bv.strip().lower()
            if bs in ("cuda", "cpu", "mps"):
                return bs
            if bs.startswith("cuda:") and bs.split(":", 1)[1].isdigit():
                return f"cuda:{int(bs.split(':', 1)[1])}"
            raise ValueError(f"backend must be 'cuda', 'cpu', 'mps', or 'cuda:<idx>', got {bv!r}")

        action_allowed = {
            "session_status": {"action", "state_path"},
            "session_init": {
                "action", "state_path", "baseline", "input_spec", "gpu", "dtype", "eval_mode",
                "memory_budget_mb", "max_regs_per_thread", "target_efficiency", "patience_no_gain",
                "min_expected_speedup_x", "min_remaining_headroom_x",
            },
            "prune": {
                "action", "baseline", "candidates", "input_spec", "gpu", "dtype", "eval_mode",
                "top_k", "min_expected_speedup_x", "memory_budget_mb", "max_regs_per_thread",
                "prune_pareto_dominated",
            },
            "diagnose": {
                "action", "baseline", "input_spec", "gpu", "dtype", "eval_mode",
                "measured_latency_us", "ptx_source", "ptxas_log", "ncu_csv", "sass_dump",
                "inductor_cache", "inductor_code", "target_efficiency", "patience_no_gain",
                "min_remaining_headroom_x",
            },
            "session_eval": {
                "action", "state_path", "candidate_id", "baseline", "candidate", "input_spec",
                "gpu", "dtype", "eval_mode", "backend", "warmup", "iters", "flush_l2",
                "allow_shared_gpu", "check_parity", "seed", "skip_prune", "ptx_source",
                "ptxas_log", "ncu_csv", "sass_dump", "inductor_cache", "notes",
            },
        }
        action = _req_nonempty_str(args, "action")
        if action not in action_allowed:
            raise ValueError(f"unsupported proofline_autoloop action={action!r}")
        unk_a = set(args.keys()) - action_allowed[action]
        if unk_a:
            raise ValueError(f"unknown argument(s) for proofline_autoloop action={action!r}: {', '.join(sorted(unk_a))}")

        if action == "session_status":
            sp = _req_nonempty_str(args, "state_path")
            return OptimizationSession.load(sp).summary()

        if action == "session_init":
            gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
            gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
            dtype_s = _req_nonempty_str(args, "dtype", "bf16")
            eval_m = _req_strict_bool(args, "eval_mode", True)
            sp = _req_nonempty_str(args, "state_path")
            base_spec = _req_nonempty_str(args, "baseline")
            inp_s = _req_nonempty_str(args, "input_spec")
            mem_b = _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True) if "memory_budget_mb" in args else None
            max_regs = _req_strict_int(args, "max_regs_per_thread", 128, min_val=1, max_val=255)
            targ_eff = _req_strict_float(args, "target_efficiency", 0.90, min_val=1e-3, max_val=1.0)
            pat_ng = _req_strict_int(args, "patience_no_gain", 2, min_val=1, max_val=100)
            min_sp = _req_strict_float(args, "min_expected_speedup_x", 1.0, min_val=0.0, exclusive_min=True)
            min_hr = _req_strict_float(args, "min_remaining_headroom_x", 1.05, min_val=1.0)
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            lb, bmod = _instantiate_model(base_spec, meta_init=True)
            sess = OptimizationSession.create(
                sp,
                baseline_model=bmod,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=eval_m,
                memory_budget_mb=mem_b,
                max_regs_per_thread=max_regs,
                target_efficiency=targ_eff,
                patience_no_gain=pat_ng,
                min_expected_speedup_x=min_sp,
                min_remaining_headroom_x=min_hr,
                baseline_label=lb,
                baseline_source_sha256=_baseline_spec_source_sha256(base_spec),
            )
            return sess.summary()

        if action == "prune":
            gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
            gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
            dtype_s = _req_nonempty_str(args, "dtype", "bf16")
            eval_m = _req_strict_bool(args, "eval_mode", True)
            base_spec = _req_nonempty_str(args, "baseline")
            inp_s = _req_nonempty_str(args, "input_spec")
            raw_cands = args.get("candidates")
            if not isinstance(raw_cands, list) or len(raw_cands) == 0:
                raise ValueError("proofline_autoloop action='prune' requires a non-empty 'candidates' list")
            for idx, item in enumerate(raw_cands):
                if not ((isinstance(item, str) and item.strip()) or (isinstance(item, dict) and len(item) > 0)):
                    raise ValueError(f"candidates[{idx}] must be a non-empty module spec string or non-empty schedule dict")
            mem_b = _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True) if "memory_budget_mb" in args else None
            top_k = _req_strict_int(args, "top_k", 5, min_val=1, max_val=200)
            min_sp = _req_strict_float(args, "min_expected_speedup_x", 1.0, min_val=0.0, exclusive_min=True)
            max_regs = _req_strict_int(args, "max_regs_per_thread", 128, min_val=1, max_val=255)
            prune_pareto = _req_strict_bool(args, "prune_pareto_dominated", False)
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            _lb, bmod = _instantiate_model(base_spec, meta_init=True)
            cand_objs: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_cands):
                if isinstance(item, str):
                    clbl, cmod = _instantiate_model(item.strip(), meta_init=True)
                    cand_objs.append({"id": f"{idx}:{clbl}", "model": cmod})
                else:
                    entry = dict(item)
                    if "id" in entry:
                        if not isinstance(entry["id"], str) or not entry["id"].strip():
                            raise ValueError(f"candidates[{idx}].id must be a non-empty string, got {entry['id']!r}")
                        entry["id"] = entry["id"].strip()
                    else:
                        entry["id"] = f"cand_{idx}"
                    cand_objs.append(entry)
            return prune_and_rank_candidates(
                bmod,
                cand_objs,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=eval_m,
                top_k=top_k,
                min_expected_speedup_x=min_sp,
                memory_budget_mb=mem_b,
                max_regs_per_thread=max_regs,
                prune_pareto_dominated=prune_pareto,
            )

        if action == "diagnose":
            gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
            gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
            dtype_s = _req_nonempty_str(args, "dtype", "bf16")
            eval_m = _req_strict_bool(args, "eval_mode", True)
            base_spec = _req_nonempty_str(args, "baseline")
            inp_s = _req_nonempty_str(args, "input_spec")
            meas_us = _req_strict_float(args, "measured_latency_us", 0.0, min_val=0.0, exclusive_min=True) if "measured_latency_us" in args else None
            ptx_s = _opt_raw_str_arg("ptx_source")
            ptxas_s = _opt_raw_str_arg("ptxas_log")
            ncu_v = _opt_raw_str_or_map_arg("ncu_csv")
            sass_v = _opt_raw_str_or_map_arg("sass_dump")
            ind_c = _opt_str_or_map_arg("inductor_cache")
            ind_code = _opt_raw_str_arg("inductor_code")
            targ_eff = _req_strict_float(args, "target_efficiency", 0.90, min_val=1e-3, max_val=1.0)
            pat_ng = _req_strict_int(args, "patience_no_gain", 2, min_val=1, max_val=100)
            min_hr = _req_strict_float(args, "min_remaining_headroom_x", 1.05, min_val=1.0)
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            _lb, bmod = _instantiate_model(base_spec, meta_init=True)
            return diagnose_optimization_gap(
                model=bmod,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=eval_m,
                measured_latency_us=meas_us,
                ptx_source=ptx_s,
                ptxas_log=ptxas_s,
                ncu_csv=ncu_v,
                sass_dump=sass_v,
                inductor_cache=ind_c,
                inductor_code=ind_code,
                target_efficiency=targ_eff,
                patience_no_gain=pat_ng,
                min_remaining_headroom_x=min_hr,
            )

        # session_eval
        sp = _req_nonempty_str(args, "state_path")
        cid = _req_nonempty_str(args, "candidate_id")
        base_spec = _req_nonempty_str(args, "baseline")
        cand_spec = _req_nonempty_str(args, "candidate")
        inp_s = _req_nonempty_str(args, "input_spec")
        seed_raw = _req_strict_int(args, "seed", 0, min_val=0, max_val=(2**63 - 1))
        warmup_v = _req_strict_int(args, "warmup", 4, min_val=0)
        iters_v = _req_strict_int(args, "iters", 12, min_val=1)
        flush_l2_v = _req_strict_bool(args, "flush_l2", True)
        allow_shared_v = _req_strict_bool(args, "allow_shared_gpu", False)
        check_parity_v = _req_strict_bool(args, "check_parity", True)
        skip_prune_v = _req_strict_bool(args, "skip_prune", False)
        backend_v = _opt_backend_arg()
        ptx_s = _opt_raw_str_arg("ptx_source")
        ptxas_s = _opt_raw_str_arg("ptxas_log")
        ncu_v = _opt_raw_str_or_map_arg("ncu_csv")
        sass_v = _opt_raw_str_or_map_arg("sass_dump")
        ind_c = _opt_str_or_map_arg("inductor_cache")
        if "notes" in args:
            if not isinstance(args["notes"], str):
                raise ValueError(f"'notes' must be a string, got {type(args['notes']).__name__}: {args['notes']!r}")
            notes_val = args["notes"]
        else:
            notes_val = ""
        gpu_override_obj = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu"), command="proofline_autoloop") if "gpu" in args else None
        req_dtype = _req_nonempty_str(args, "dtype") if "dtype" in args else None
        req_em = _req_strict_bool(args, "eval_mode", True) if "eval_mode" in args else None
        sess = OptimizationSession.load(sp)
        if gpu_override_obj is not None and gpu_override_obj != sess._gpu(None):
            raise ValueError(
                f"session_eval gpu {gpu_override_obj.name!r} conflicts with session gpu {sess._gpu(None).name!r}"
            )
        sess_dtype = str(sess.state["config"]["dtype"])
        sess_eval_mode = bool(sess.state["config"]["eval_mode"])
        if req_dtype is not None:
            from .bench import _parse_bench_dtype_strict as _p_dt

            if _p_dt(req_dtype)[1] != _p_dt(sess_dtype)[1]:
                raise ValueError(f"session_eval dtype {req_dtype!r} conflicts with session dtype {sess_dtype!r}")
        if req_em is not None and req_em is not sess_eval_mode:
            raise ValueError(f"session_eval eval_mode={req_em!r} conflicts with session eval_mode={sess_eval_mode!r}")
        with _isolated_rng_context_for_autoloop(seed_raw):
            inp = parse_input_spec(inp_s, default_dtype=sess_dtype)
            _seed_all_rngs_for_init(seed_raw)
            _lb, bmod = _instantiate_model(base_spec, meta_init=False)
            sess_base_lbl = str(sess.state["baseline"].get("label") or "")
            if sess_base_lbl and _lb != sess_base_lbl:
                raise ValueError(
                    f"session_eval baseline {_lb!r} conflicts with persisted session baseline {sess_base_lbl!r}"
                )
            _seed_all_rngs_for_init(seed_raw)
            _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
            return sess.evaluate_candidate(
                cid,
                cmod,
                baseline_model=bmod,
                example_input=inp,
                backend=backend_v,
                warmup=warmup_v,
                iters=iters_v,
                flush_l2=flush_l2_v,
                allow_shared_gpu=allow_shared_v,
                check_parity=check_parity_v,
                seed=seed_raw,
                ptx_source=ptx_s,
                ptxas_log=ptxas_s,
                ncu_csv=ncu_v,
                sass_dump=sass_v,
                inductor_cache=ind_c,
                notes=notes_val,
                force_skip_prune=skip_prune_v,
                gpu_override=gpu_override_obj,
                baseline_source_sha256=_baseline_spec_source_sha256(base_spec),
            )

    if name == "proofline_locate_error":
        from .error_locator import locate_operator_error
        from .subcommands import _isolated_rng_context_for_autoloop, _seed_all_rngs_for_init

        allowed_e = {"baseline", "candidate", "input_spec", "dtype", "backend", "rtol", "atol", "seed", "eval_mode", "ptx_source"}
        unk_e = set(args.keys()) - allowed_e
        if unk_e:
            raise ValueError(f"unknown argument(s) for proofline_locate_error: {', '.join(sorted(unk_e))}")
        base_spec = _req_nonempty_str(args, "baseline")
        cand_spec = _req_nonempty_str(args, "candidate")
        inp_s = _req_nonempty_str(args, "input_spec")
        dtype_s = _req_nonempty_str(args, "dtype", "bf16")
        seed_raw = _req_strict_int(args, "seed", 0, min_val=0, max_val=(2**63 - 1))
        eval_m = _req_strict_bool(args, "eval_mode", True)
        rtol_v = _req_strict_float(args, "rtol", 0.0, min_val=0.0) if "rtol" in args else None
        atol_v = _req_strict_float(args, "atol", 0.0, min_val=0.0) if "atol" in args else None
        if "backend" not in args:
            backend_v = None
        else:
            backend_raw = args["backend"]
            if not isinstance(backend_raw, str):
                raise ValueError("backend must be one of 'cuda', 'cpu', 'mps', or 'cuda:<idx>'")
            bs = backend_raw.strip().lower()
            if bs in ("cuda", "cpu", "mps"):
                backend_v = bs
            elif bs.startswith("cuda:") and bs.split(":", 1)[1].isdigit():
                backend_v = f"cuda:{int(bs.split(':', 1)[1])}"
            else:
                raise ValueError("backend must be one of 'cuda', 'cpu', 'mps', or 'cuda:<idx>'")
        if "ptx_source" not in args:
            ptx_e = None
        else:
            ptx_raw = args["ptx_source"]
            if not isinstance(ptx_raw, str) or not ptx_raw.strip():
                raise ValueError("ptx_source must be a non-empty string if provided")
            ptx_strip = ptx_raw.strip()
            ptx_e = ptx_strip if ("\n" not in ptx_raw and "\r" not in ptx_raw and os.path.isfile(ptx_strip)) else ptx_raw
        with _isolated_rng_context_for_autoloop(seed_raw):
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            _seed_all_rngs_for_init(seed_raw)
            _lb, bmod = _instantiate_model(base_spec, meta_init=False)
            _seed_all_rngs_for_init(seed_raw)
            _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
            return locate_operator_error(
                bmod,
                cmod,
                inp,
                dtype=dtype_s,
                backend=backend_v,
                rtol=rtol_v,
                atol=atol_v,
                eval_mode=eval_m,
                seed=seed_raw,
                ptx_source=ptx_e,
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

    include_backward = args.get("include_backward", False)
    if not isinstance(include_backward, bool):
        raise ValueError(
            f"'include_backward' must be a boolean, got {type(include_backward).__name__}: {include_backward!r}"
        )

    eval_mode = args.get("eval_mode", not include_backward)
    if not isinstance(eval_mode, bool):
        raise ValueError(f"'eval_mode' must be a boolean, got {type(eval_mode).__name__}: {eval_mode!r}")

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
    if max_regs < 1 or max_regs > 255:
        raise ValueError(f"'max_regs_per_thread' must be between 1 and 255, got {max_regs}")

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

    dtype_explicit = "dtype" in args
    if dtype_explicit and ptx_text is not None:
        raise ValueError(
            "'dtype' is only supported for Triton targets; PTX instructions encode operand types directly"
        )
    dtype = args["dtype"] if dtype_explicit else "bf16"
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

    is_notification = not has_id
    if method.startswith("notifications/") and (is_notification or req_id is None):
        return None

    if "params" in msg and not isinstance(msg["params"], dict):
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params: dict[str, Any] = msg.get("params") or {}

    if method == "initialize":
        if is_notification:
            return None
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
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        tname = params.get("name")
        if not isinstance(tname, str) or not tname.strip():
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string"},
            }
        if "arguments" in params and not isinstance(params["arguments"], dict):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
            }
        if tname not in {t["name"] for t in MCP_TOOLS}:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
            }
        targs: dict[str, Any] = params.get("arguments") or {}
        try:
            with contextlib.redirect_stdout(sys.stderr):
                res = _execute_tool(tname, targs)
            if is_notification:
                return None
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
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }

    if is_notification:
        return None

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

    max_content_length = 32 * 1024 * 1024
    max_header_line_bytes = 64 * 1024

    while True:
        line = stdin_buf.readline(max_content_length + 1)
        if not line:
            break
        if len(line) > max_content_length:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": f"Invalid Request: line exceeds maximum ({max_content_length} bytes); closing framing stream",
                    },
                }
            )
            break
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            if len(line) > max_header_line_bytes:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                        },
                    }
                )
                break
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                hdr_overflow = False
                while True:
                    h = stdin_buf.readline(max_header_line_bytes + 1)
                    if len(h) > max_header_line_bytes:
                        hdr_overflow = True
                        break
                    if not h or h in (b"\r\n", b"\n"):
                        break
                if hdr_overflow:
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                            },
                        }
                    )
                    break
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
                continue
            # Drain remaining header lines until blank line
            hdr_overflow = False
            while True:
                h = stdin_buf.readline(max_header_line_bytes + 1)
                if len(h) > max_header_line_bytes:
                    hdr_overflow = True
                    break
                if not h or h in (b"\r\n", b"\n"):
                    break
            if hdr_overflow:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                        },
                    }
                )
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
            if length == 0:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error: empty Content-Length body"},
                    }
                )
                continue
            if length > max_content_length:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: Content-Length ({length}) exceeds maximum ({max_content_length}); closing framing stream",
                        },
                    }
                )
                break
            try:
                body = stdin_buf.read(length)
            except (OverflowError, MemoryError, OSError) as exc:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": f"Invalid Request: failed reading body ({type(exc).__name__}: {exc})"},
                    }
                )
                continue
            if not body:
                break
        else:
            body = stripped
        def _parse_finite_json_float(tok: str) -> float:
            fv = float(tok)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite JSON float literal {tok!r} is not allowed")
            return fv

        try:
            msg = json.loads(
                body.decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
                parse_float=_parse_finite_json_float,
            )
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
