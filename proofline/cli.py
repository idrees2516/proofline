#!/usr/bin/env python3
"""CLI: compute hardware latency bounds of PyTorch models & LLMs without GPU memory."""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import importlib.util
import json
import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .distributed import ParallelStrategy
    from .llm_moe import LLMConfig


def _split_spec_and_call(spec: str) -> tuple[str, str, tuple[Any, ...], dict[str, Any], str]:
    """Parse `'module_or_file:symbol'` or `'module_or_file:Symbol(arg1, k=v)'` safely via `ast.literal_eval`."""
    def _is_valid_rhs(rhs_txt: str) -> bool:
        if not rhs_txt:
            return False
        if "(" not in rhs_txt:
            return all(part.isidentifier() for part in rhs_txt.split("."))
        try:
            node = ast.parse(rhs_txt, mode="eval").body
        except SyntaxError:
            return False
        return isinstance(node, ast.Call)

    # Validate callable RHS before treating `x:` as a Windows drive-relative prefix (`x:C(s="foo.py:bar")` vs `D:rel.py:fn`)
    is_drive_colon = False
    if len(spec) > 2 and spec[0].isalpha() and spec[1] == ":":
        if spec[2] in ("\\", "/"):
            is_drive_colon = True
        elif not _is_valid_rhs(spec[2:].strip()):
            for j in range(2, len(spec)):
                if spec[j] == ":" and not any(q in spec[2:j] for q in ('"', "'", "(", ")")) and spec[:j].casefold().endswith(".py"):
                    is_drive_colon = True
                    break
    start_idx = 2 if is_drive_colon else 0
    cand_indices = [i for i in range(start_idx, len(spec)) if spec[i] == ":"]
    if not cand_indices:
        raise ValueError("model spec must be 'module:factory', 'file.py:factory', or 'file.py:Class(k=v)'")

    split_idx = -1
    for i in cand_indices:
        if _is_valid_rhs(spec[i + 1 :].strip()):
            split_idx = i
            break
    if split_idx < 0:
        split_idx = cand_indices[-1]
    if split_idx <= 0:
        raise ValueError("model spec must be 'module:factory', 'file.py:factory', or 'file.py:Class(k=v)'")

    target = spec[:split_idx].strip()
    rhs = spec[split_idx + 1 :].strip()
    if not rhs:
        raise ValueError("model spec must include a symbol after ':'")

    if "(" not in rhs:
        return target, rhs, (), {}, rhs

    try:
        node = ast.parse(rhs, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"invalid model call expression {rhs!r}: {exc}") from exc
    if not isinstance(node, ast.Call):
        raise ValueError(f"model spec right-hand side must be a symbol or call, got {rhs!r}")

    # Resolve dotted function/class name (e.g. `nn.Linear` or `MyModel`)
    parts: list[str] = []
    cur: ast.AST = node.func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        raise ValueError(f"unsupported callable expression in model spec: {rhs!r}")
    parts.append(cur.id)
    sym_name = ".".join(reversed(parts))

    pos_args: list[Any] = []
    for arg in node.args:
        try:
            pos_args.append(ast.literal_eval(arg))
        except Exception as exc:
            raise ValueError(f"model spec positional args must be Python literals: {rhs!r}") from exc

    kw_args: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError(f"**kwargs unpacking is not supported in CLI model spec: {rhs!r}")
        try:
            kw_args[kw.arg] = ast.literal_eval(kw.value)
        except Exception as exc:
            raise ValueError(f"model spec keyword arg {kw.arg!r} must be a Python literal: {rhs!r}") from exc

    display = rhs.replace(" ", "")
    return target, sym_name, tuple(pos_args), kw_args, display


def load_target(spec: str):
    """Load `'pkg.module:factory'`, `'path/to/file.py:factory'`, or `'file.py:Class(d=512)'` as a zero-arg callable."""
    import importlib.machinery

    target, sym_name, pos_args, kw_args, _ = _split_spec_and_call(spec)
    if target.casefold().endswith(".py"):
        if not os.path.isfile(target):
            raise ValueError(f"cannot load module from file: {target!r} (file not found)")
        name = os.path.splitext(os.path.basename(target))[0]
        loader = importlib.machinery.SourceFileLoader(name, target)
        s = importlib.util.spec_from_file_location(name, target, loader=loader)
        if s is None or s.loader is None:
            raise ValueError(f"cannot load module from file: {target!r}")
        m = importlib.util.module_from_spec(s)
        try:
            s.loader.exec_module(m)
        except (ImportError, SyntaxError, OSError, KeyError, SystemExit) as exc:
            raise ValueError(f"cannot load module from file {target!r}: {type(exc).__name__}: {exc}") from exc
    else:
        try:
            m = importlib.import_module(target)
        except (ImportError, SyntaxError, OSError, KeyError, SystemExit) as exc:
            raise ValueError(f"cannot import module {target!r}: {type(exc).__name__}: {exc}") from exc

    obj: Any = m
    for attr in sym_name.split("."):
        try:
            obj = getattr(obj, attr)
        except AttributeError as exc:
            raise ValueError(f"symbol {sym_name!r} not found in {target!r}: {exc}") from exc
    if pos_args or kw_args:
        return lambda: obj(*pos_args, **kw_args)
    return obj


def _instantiate_model(spec: str, *, meta_init: bool = True):
    import torch

    _, _, _, _, display_name = _split_spec_and_call(spec)
    factory = load_target(spec)
    if not callable(factory):
        raise ValueError(f"model target {spec!r} is not callable")
    if meta_init:
        try:
            with torch.device("meta"):
                mod = factory()
            return display_name, mod
        except Exception:
            pass
    try:
        return display_name, factory()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"failed to instantiate model {spec!r}: {exc}") from exc


_CLI_DTYPE_MAP = {
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp64": "float64",
    "float64": "float64",
    "long": "int64",
    "int64": "int64",
    "int": "int32",
    "int32": "int32",
    "int16": "int16",
    "int8": "int8",
    "uint8": "uint8",
    "bool": "bool",
    "complex64": "complex64",
    "c64": "complex64",
    "complex128": "complex128",
    "c128": "complex128",
}


def parse_input_spec(spec: str, default_dtype: str = "fp32") -> Any:
    """Parse flexible CLI `--input` strings:

    - Single bare shape:      `1,256,512` -> `(1, 256, 512)`
    - Single typed shape:     `1,512:long` -> `meta Tensor(1, 512, dtype=int64)`
    - Multi positional args:  `1,40;1,24,6` or `1,512:long;1,512:bool`
    - Named keyword args:     `obs=1,40;act=1,24,6` or `input_ids=1,512:long;attention_mask=1,512:bool`
    - Mixed args + kwargs:    `1,512:long;attention_mask=1,512:bool`
    """
    import torch

    from .meter import _parse_dtype

    raw = spec.strip()
    if not raw:
        raise ValueError("--input cannot be empty")
    parts = [seg.strip() for seg in raw.split(";") if seg.strip()]
    if not parts:
        raise ValueError("--input cannot be empty")

    # Preserve exact tuple[int, ...] for the classic single bare shape case
    if len(parts) == 1 and "=" not in parts[0] and ":" not in parts[0]:
        try:
            dims = tuple(int(x.strip()) for x in parts[0].split(",") if x.strip())
        except ValueError as exc:
            raise ValueError(f"invalid --input shape {raw!r}: {exc}") from exc
        if not dims:
            raise ValueError(f"empty --input shape {raw!r}")
        if any(d < 0 for d in dims):
            raise ValueError(f"tensor shape dimensions must be >= 0, got {dims}")
        return dims

    def _build_tensor(shape_dtype: str) -> torch.Tensor:
        if ":" in shape_dtype:
            sh_str, dt_tok = shape_dtype.rsplit(":", 1)
            dt_norm = _CLI_DTYPE_MAP.get(dt_tok.strip().lower())
            if dt_norm is None:
                raise ValueError(
                    f"unknown input tensor dtype {dt_tok!r}; supported: {', '.join(sorted(_CLI_DTYPE_MAP))}"
                )
            dt = getattr(torch, dt_norm)
        else:
            sh_str = shape_dtype
            dt = _parse_dtype(default_dtype)
        try:
            dims = tuple(int(x.strip()) for x in sh_str.split(",") if x.strip())
        except ValueError as exc:
            raise ValueError(f"invalid tensor shape {sh_str!r} in --input") from exc
        if not dims:
            raise ValueError(f"empty tensor shape in --input segment {shape_dtype!r}")
        if any(d < 0 for d in dims):
            raise ValueError(f"tensor shape dimensions must be >= 0, got {dims} in {shape_dtype!r}")
        return torch.empty(dims, device="meta", dtype=dt)

    pos_items: list[torch.Tensor] = []
    kw_items: dict[str, torch.Tensor] = {}
    for seg in parts:
        if "=" in seg:
            k, v = seg.split("=", 1)
            key = k.strip()
            if not key:
                raise ValueError(f"empty kwarg name in --input segment {seg!r}")
            kw_items[key] = _build_tensor(v.strip())
        else:
            pos_items.append(_build_tensor(seg))

    if kw_items and not pos_items:
        return kw_items
    if pos_items and not kw_items:
        return pos_items[0] if len(pos_items) == 1 else tuple(pos_items)
    return (tuple(pos_items), kw_items)


def _infer_leading_batch(input_spec: Any) -> int:
    import torch

    if torch.is_tensor(input_spec) and input_spec.dim() >= 1:
        return max(1, int(input_spec.shape[0]))
    if isinstance(input_spec, dict) and input_spec:
        return _infer_leading_batch(next(iter(input_spec.values())))
    if isinstance(input_spec, (tuple, list)) and input_spec:
        if all(isinstance(x, int) and not isinstance(x, bool) for x in input_spec):
            return max(1, int(input_spec[0]))
        return _infer_leading_batch(input_spec[0])
    return 1


def _parse_parallel_strategy(spec: str) -> ParallelStrategy:
    from .distributed import ParallelStrategy

    aliases = {
        "zero": "zero_stage",
        "sp": "sequence_parallel",
        "protocol": "comm_protocol",
        "microbatches": "num_microbatches",
    }
    integers = {"dp", "tp", "pp", "cp", "ep", "zero_stage", "num_microbatches"}
    booleans = {"sequence_parallel", "async_tp_overlap"}
    truth = {"0": False, "1": True, "false": False, "true": True}
    values: dict[str, Any] = {}
    for entry in spec.split(","):
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        key = aliases.get(key, key)
        if not sep or not value or key in values:
            raise argparse.ArgumentTypeError(f"expected a unique key=value assignment, got {entry!r}")
        try:
            if key in integers:
                values[key] = int(value)
            elif key in booleans:
                values[key] = truth[value.lower()]
            elif key == "moe_skew_factor":
                values[key] = float(value)
            elif key == "comm_protocol":
                values[key] = value
            else:
                raise argparse.ArgumentTypeError(f"unknown distributed option {key!r}")
        except (KeyError, ValueError) as exc:
            raise argparse.ArgumentTypeError(f"invalid value for {key}: {value!r}") from exc
    try:
        return ParallelStrategy(**values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_llm_config(spec: str, *, allow_hub: bool = False) -> LLMConfig:
    from .llm_moe import (
        LLMConfig,
        deepseek_v3_config,
        load_hf_config,
        qwen3_5_122b_a10b_config,
        qwen3_8_flash_next_config,
    )

    raw_s = spec.strip()
    if os.path.isfile(raw_s) or (os.path.isdir(raw_s) and os.path.isfile(os.path.join(raw_s, "config.json"))):
        return load_hf_config(raw_s, allow_hub=allow_hub)

    key = raw_s.lower().replace("_", "-")
    presets = {
        "qwen3.8-flash-next": qwen3_8_flash_next_config,
        "qwen3.5-122b-a10b": qwen3_5_122b_a10b_config,
        "qwen3-235b-a22b": lambda: LLMConfig(
            name="Qwen3-235B-A22B",
            n_layers=94,
            d_model=4096,
            n_q_heads=64,
            n_kv_heads=4,
            d_head=128,
            d_ff=12288,
            vocab_size=151936,
            n_routed_experts=128,
            top_k=8,
            n_shared_experts=0,
            d_expert=1536,
        ),
        "llama3-8b": lambda: LLMConfig(
            name="Llama-3-8B", n_layers=32, d_model=4096, n_q_heads=32, n_kv_heads=8, d_ff=14336, vocab_size=128256
        ),
        "llama3-70b": lambda: LLMConfig(
            name="Llama-3-70B", n_layers=80, d_model=8192, n_q_heads=64, n_kv_heads=8, d_ff=28672, vocab_size=128256
        ),
        "deepseek-v3": deepseek_v3_config,
        "gemma3-27b": lambda: LLMConfig(
            name="Gemma-3-27B",
            n_layers=62,
            d_model=5376,
            n_q_heads=32,
            n_kv_heads=16,
            d_head=128,
            d_ff=21504,
            vocab_size=262208,
            sliding_window=1024,
            sliding_window_pattern=6,
        ),
    }
    if key in presets:
        return presets[key]()
    if "/" in raw_s and "=" not in raw_s:
        return load_hf_config(raw_s, allow_hub=allow_hub)
    if "=" in raw_s:
        aliases = {
            "layers": "n_layers",
            "d": "d_model",
            "hq": "n_q_heads",
            "hkv": "n_kv_heads",
            "dh": "d_head",
            "ff": "d_ff",
            "vocab": "vocab_size",
            "e": "n_routed_experts",
            "k": "top_k",
            "sh": "n_shared_experts",
            "de": "d_expert",
        }
        kwargs: dict[str, Any] = {"name": "Custom-LLM"}
        for part in raw_s.split(","):
            if not part.strip():
                continue
            rk, sep, rv = part.partition("=")
            if not sep:
                raise ValueError(f"invalid --llm spec {part!r}; use preset name, HF config.json, or key=val pairs")
            fk = aliases.get(rk.strip(), rk.strip())
            kwargs[fk] = rv.strip() if fk in ("name", "mlp_type") else int(rv.strip())
        try:
            return LLMConfig(**kwargs)
        except TypeError as exc:
            raise ValueError(f"invalid --llm option in {spec!r}: {exc}") from exc
    raise ValueError(
        f"unknown --llm preset {spec!r}; choose from: {', '.join(sorted(presets))}, pass a config.json / HF repo ID, or key=val pairs"
    )


def _print_train_saturation_summary(name: str, rep: dict[str, Any]) -> None:
    bd = rep["step_breakdown_fused_us"]
    pk = rep["multi_job_packing"]
    print(f"\n[Training Saturation] {name} on {rep['device']} ({rep['dtype']}, params={rep['trainable_params']:,})")
    print(
        f"  Batch      : current={rep['batch_size_current']} | B_sat={rep['B_saturation']} | "
        f"B_max(store)={rep['B_max_vram_store']} | B_max(remat)={rep['B_max_vram_remat']} "
        f"(remat={'RECOMMEND' if rep['recommend_activation_checkpointing'] else 'no'})"
    )
    print(
        f"  Step/MFU   : eager={rep['T_step_current_eager_us']:.1f} us ({rep['mfu_current_ceiling_pct']:.1f}% MFU) -> "
        f"fused={rep['T_step_compiled_fused_us']:.1f} us ({rep['mfu_compiled_fused_ceiling_pct']:.1f}% MFU) | "
        f"{rep['samples_per_sec_compiled_fused_ceiling']:.1f} samples/s"
    )
    print(
        f"  Breakdown  : fwd={bd['1_fwd_us']:.1f} | bwd={bd['2_bwd_us']:.1f} | "
        f"clip={bd['3_grad_clip_amortized_us']:.1f} | opt={bd['4_optimizer_amortized_us']:.1f} | "
        f"h2d={bd['5_pinned_h2d_us']:.1f} us"
    )
    print(
        f"  VRAM/Data  : current={rep['vram_current_total_GiB']:.3f} GiB "
        f"(static={rep['vram_static_weights_grads_opt_GiB']:.3f} GiB, act={rep['vram_saved_act_per_sample_MB']:.2f} MB/sample) | "
        f"min_grad_accum={rep['min_grad_accum_for_5pct_opt_overhead']} | min_loader={rep['min_dataloader_samples_per_sec']:.1f} sps"
    )
    print(
        f"  Multi-Seed : multiprocess P*={pk['optimal_multiprocess_P']} ({pk['multiprocess_gain_vs_solo_x']:.2f}x) | "
        f"packed vmap P*={pk['optimal_packed_vmap_P']} ({pk['packed_gain_vs_solo_x']:.2f}x)"
    )
    for i, pr in enumerate(rep["prescriptions"], 1):
        print(f"  #{i} [{pr['action']}] {pr['detail']}")


def _print_pack_jobs_summary(mp_c: dict[str, Any], pk_c: dict[str, Any]) -> None:
    print(f"\n[Concurrent Multi-Program Bounds] on {mp_c['device']} (N={mp_c['n_workloads']} workloads)")
    print(
        "%-22s %11s %11s %8s %10s %15s %8s %18s"
        % ("Mode", "T_serial", "T_conc", "Speedup", "Samples/s", "VRAM(Peak/Use)", "Cliffs", "Bottleneck")
    )
    print("-" * 110)
    for label, r in (("multiprocess", mp_c), ("shared_process_packed", pk_c)):
        cliffs = []
        if r["l2_thrashing_cliff_triggered"]:
            cliffs.append("L2")
        if r["vram_spill_cliff_triggered"]:
            cliffs.append("VRAM")
        c_str = "+".join(cliffs) if cliffs else "none"
        print(
            "%-22s %9.1fus %9.1fus %7.2fx %10.1f %6.2f/%5.2fG %8s %18s"
            % (
                label,
                r["T_serial_queue_us"],
                r["T_concurrent_floor_us"],
                r["speedup_vs_serial_x"],
                r["aggregate_samples_per_sec_ceiling"],
                r["total_peak_vram_GiB"],
                r["usable_vram_GiB"],
                c_str,
                r["dominant_shared_bottleneck"],
            )
        )


def _fmt_strategy(s: dict[str, Any]) -> str:
    parts = [f"DP={s['dp']}", f"TP={s['tp']}", f"PP={s['pp']}"]
    if s.get("cp", 1) > 1:
        parts.append(f"CP={s['cp']}")
    if s.get("ep", 1) > 1:
        parts.append(f"EP={s['ep']}")
    if s.get("zero_stage", 0) > 0:
        parts.append(f"ZeRO-{s['zero_stage']}")
    if s.get("sequence_parallel"):
        parts.append("SP")
    return " ".join(parts)


def _print_distributed_summary(name: str, rep: dict[str, Any], is_recommend: bool) -> None:
    if is_recommend:
        best = rep.get("best")
        print(
            f"\n[Parallelism Recommender] {name} | world_size={rep['world_size']} | "
            f"gpu={rep['device']} | fabric={rep['interconnect']} | candidates={rep['num_candidates']}"
        )
        if best is None:
            print("  No fitting strategy found within per-GPU VRAM budget.")
        else:
            s_str = _fmt_strategy(best["strategy"])
            lat_key = "TPOT_mean_ms" if "TPOT_mean_ms" in best else "T_step_ms"
            lat_lbl = "TPOT" if "TPOT_mean_ms" in best else "T_step"
            tps_key = "decode_tokens_per_sec" if "decode_tokens_per_sec" in best else "throughput_samples_per_sec"
            print(
                f"  Best      : {s_str} ({best['strategy']['comm_protocol']}) | "
                f"{lat_lbl}={best[lat_key]:.3f} ms | throughput={best[tps_key]:.1f}/s | "
                f"VRAM={best['peak_vram_per_gpu_GiB']:.2f}/{best['usable_vram_per_gpu_GiB']:.2f} GiB"
            )
        for adv in rep.get("advice", [])[:5]:
            print(f"  -> {adv}")
        frontier = rep.get("pareto_frontier", [])
        if frontier:
            print("  Pareto frontier:")
            for c in frontier[:6]:
                lat = c.get("TPOT_mean_ms", c.get("T_step_ms", 0.0))
                tps = c.get("decode_tokens_per_sec", c.get("throughput_samples_per_sec", 0.0))
                print(
                    f"    - {_fmt_strategy(c['strategy']):28s} | {lat:8.3f} ms | {tps:9.1f}/s | "
                    f"VRAM {c['peak_vram_per_gpu_GiB']:5.2f} GiB"
                )
        return

    s = rep["strategy"]
    print(f"\n[Distributed Bounds] {name} | {_fmt_strategy(s)} | protocol={s['comm_protocol']} | fabric={rep['interconnect']}")
    if "TPOT_mean_ms" in rep:
        print(
            f"  Decode    : TPOT={rep['TPOT_mean_ms']:.3f} ms ({rep['decode_tokens_per_sec']:.1f} tok/s) | "
            f"TTFT={rep['TTFT_ms']:.2f} ms | comm={rep['comm_exposed_per_tok_ms']:.3f} ms/tok"
        )
    else:
        print(
            f"  Step      : T_step={rep['T_step_ms']:.3f} ms ({rep['throughput_samples_per_sec']:.1f} samples/s) | "
            f"comm_exposed={rep['comm_exposed_ms']:.3f} ms | comm_overlapped={rep['comm_overlapped_ms']:.3f} ms | "
            f"bubble={rep['pipeline_bubble_fraction']*100:.1f}%"
        )
    print(
        f"  Memory    : peak={rep['peak_vram_per_gpu_GiB']:.2f} GiB / usable={rep['usable_vram_per_gpu_GiB']:.2f} GiB "
        f"({'FIT' if rep['fits_vram_per_gpu'] else 'OOM'}) | SM avail={rep['sm_avail_ratio']*100:.1f}%"
    )
    if "z3" in rep:
        z = rep["z3"]
        print(f"  [Z3] proven={z['proven']} core={z['unsat_core']}")
    if "lean" in rep:
        ln = rep["lean"]
        print(f"  [Lean4] certified={ln['certified_ns']}ns verified={ln.get('verified')}")


def _print_llm_summary(rep: dict[str, Any], offload: dict[str, Any] | None = None, sweep: list[dict[str, Any]] | None = None) -> None:
    print(
        f"\n[LLM Prefill + Decode Floor] {rep['model']} on {rep['device']} "
        f"(quant={rep['quant_label']}, B={rep['batch_size']}, L0={rep['prompt_len']}, gen={rep['gen_len']})"
    )
    print(
        f"  Params    : backbone={rep['backbone_params_B']:.2f}B | active/tok={rep['active_params_B']:.2f}B | "
        f"ngram_host={rep['ngram_params_B']:.2f}B | full_attn={rep['n_full_attn_layers']} ssm={rep['n_ssm_layers']}"
    )
    print(
        f"  Prefill   : TTFT={rep['TTFT_ms']:.2f} ms ({rep['prefill_bound_by']}) | W={rep['W_prefill_GFLOP']:.1f} GF"
    )
    print(
        f"  Decode    : TPOT_mean={rep['TPOT_mean_ms']:.3f} ms ({rep['decode_tokens_per_sec']:.1f} tok/s, {rep['decode_bound_by']}) | "
        f"weights/step={rep['Q_weights_per_step_MB']:.1f} MB"
    )
    print(
        f"  VRAM      : min={rep['vram_total_min_GiB']:.2f} GiB / usable={rep['usable_vram_GiB']:.2f} GiB "
        f"({'FIT' if rep['fits_vram'] else 'OVERFLOW'})"
    )
    if offload is not None:
        print(
            f"\n[Tiered VRAM + Host Offload] gpu_exp_layers={offload['gpu_expert_layers']}/{offload['n_layers']} | "
            f"pinned={offload['pinned_backbone_and_kv_GiB']:.2f} GiB | host_req={offload['host_ram_required_GiB']:.2f} GiB "
            f"({'FIT' if offload['fits_tiered_vram_plus_host'] else 'OOM'})"
        )
        print(
            f"  Ceilings  : CPU-expert hybrid={offload['ceiling_cpu_expert_hybrid_tok_per_s']:.2f} tok/s "
            f"(TPOT={offload['TPOT_cpu_expert_hybrid_ms']:.2f} ms) | "
            f"PCIe stream={offload['ceiling_pcie_active_stream_tok_per_s']:.2f} tok/s | "
            f"Naive swap={offload['ceiling_naive_layer_swap_tok_per_s']:.2f} tok/s "
            f"({offload['speedup_hybrid_vs_naive_swap_x']:.1f}x)"
        )
    if sweep:
        print("\n[LLM Quantization Sweep]")
        print("%-18s %10s %11s %10s %10s %6s" % ("Format", "TTFT(ms)", "TPOT(ms)", "Tok/s", "VRAM(GiB)", "Fit?"))
        print("-" * 70)
        for row in sweep:
            print(
                "%-18s %10.2f %11.3f %10.1f %10.2f %6s"
                % (
                    row["quant_label"],
                    row["TTFT_ms"],
                    row["TPOT_mean_ms"],
                    row["decode_tokens_per_sec"],
                    row["vram_total_min_GiB"],
                    "yes" if row["fits_vram"] else "NO",
                )
            )


def _main_impl(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    from .subcommands import run_subcommand

    if run_subcommand(raw_argv):
        return

    from . import __version__

    p = argparse.ArgumentParser(
        description=(
            "Zero-GPU PyTorch, LLM, GGUF, and ONNX Roofline profiler & low-level GPU optimization planner. "
            "Subcommands: check | fit | diff | gap | plan | blueprint | optimize | schedule | bench | autoloop | locate-error | verify-ptx | calibrate | lint-triton | mcp"
        )
    )
    p.add_argument("--version", action="version", version=f"proofline {__version__}")
    p.add_argument("--model", nargs="+", default=None, help="one or more 'module:factory' or 'file.py:Class(k=v)' specs")
    p.add_argument(
        "--input",
        default=None,
        help="shape or multi-tensor spec, e.g. '1,256,512', '1,512:long', or 'obs=1,40;act=1,24,6'",
    )
    p.add_argument("--gpu", default="rtx5090_measured", help="preset name (--list-gpus), bundled profile, or .json path")
    p.add_argument(
        "--dtype",
        choices=("fp32", "bf16", "fp16", "tf32", "fp8", "int8", "w8a16", "w4a16"),
        default="fp32",
    )
    p.add_argument("--phase", choices=("forward", "train", "both", "decode", "prefill"), default="both")
    p.add_argument("--use", choices=("stage_fwd", "stage_train", "abs_floor", "eager"), default="stage_fwd")
    p.add_argument("--profile", default=None, help="calibrated profile json")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    p.add_argument("--no-meta-init", action="store_true", help="instantiate --model on CPU instead of zero-RAM meta device")
    p.add_argument("--list-gpus", action="store_true")
    p.add_argument("--formal-z3", action="store_true", help="run Z3 SMT lower-bound certificate check")
    p.add_argument("--emit-lean", default=None, help="emit and check Lean 4 idealized-model lower-bound certificate file")
    p.add_argument("--symbolic", default=None, help="print SymPy symbolic bounds for op (gemm|sdpa|recurrent_wm)")
    p.add_argument("--precision-sweep", action="store_true", help="sweep FP32/TF32/BF16/FP8/INT8/INT4 and 2:4 sparsity bounds")
    p.add_argument("--rewrite-opt", action="store_true", help="run exact algebraic rewrite family (R_exact) Z3 optimization & prescriptions")
    p.add_argument("--compare-gpus", default=None, help="comma-separated list of GPU/TPU/Apple presets or profile .json paths to compare")
    p.add_argument("--microarch", action="store_true", help="include 5-wall microarchitecture breakdown and advice")
    p.add_argument("--kv-cache-gb", type=float, default=0.0, help="KV cache size in GiB for VRAM capacity / offload check")
    p.add_argument(
        "--custom-ops",
        nargs="*",
        default=None,
        help="optional 'module_or_file.py[:setup_fn]' hooks registering custom CUDA/Triton op handlers",
    )
    p.add_argument(
        "--canonical",
        action="store_true",
        help="build optimal canonical ComputeDAG G* (zero/identity + CSE + assoc DP + sibling fusion) and report invariant floor",
    )
    p.add_argument(
        "--emit-canonical-lean",
        default=None,
        help="emit and verify implementation-invariant Lean 4 lower-bound certificate for canonical G* under the explicit roofline model",
    )
    p.add_argument(
        "--advise",
        action="store_true",
        help="emit ranked Computation-Graph Optimization Waterfall (saved us & concrete graph actions)",
    )
    p.add_argument(
        "--backward",
        action="store_true",
        help="include backward-pass & activation rematerialization recommendations with --advise",
    )
    p.add_argument(
        "--advise-gguf",
        default=None,
        help="inspect a .gguf model file directly (0 MB weight load) and print ranked graph & speculative optimizations",
    )
    p.add_argument("--draft-gguf", default=None, help="optional speculative draft .gguf file for --advise-gguf")
    p.add_argument("--spec-tokens", type=int, default=0, help="speculative draft token count K_spec for --advise-gguf / --llm")
    p.add_argument(
        "--llm",
        default=None,
        help="analytical LLM preset (qwen3.8-flash-next|qwen3.5-122b-a10b|llama3-8b|llama3-70b|deepseek-v3) or layers=...,d=...",
    )
    p.add_argument("--prompt-len", type=int, default=4096, help="prompt sequence length L0 for --llm")
    p.add_argument("--gen-len", type=int, default=256, help="decode generation length for --llm")
    p.add_argument("--batch-size", type=int, default=1, help="batch size for --llm")
    p.add_argument("--quant", default="w4a16", help="quantization format for --llm (bf16|fp8|w8a16|w4a16)")
    p.add_argument("--llm-sweep", action="store_true", help="sweep BF16/W8A16/W4A16/FP8 quantization on --llm")
    p.add_argument("--moe-offload", action="store_true", help="evaluate tiered VRAM + Host-DDR5 MoE placement on --llm")
    p.add_argument("--host-ram-gb", type=float, default=128.0, help="host RAM capacity in GiB for --moe-offload")
    p.add_argument("--host-bw-gbs", type=float, default=90.0, help="host DRAM bandwidth in GB/s for --moe-offload")
    p.add_argument(
        "--recurrent-rollout",
        action="store_true",
        help="analyze weight-shared recurrent L2 residency, CUDAGraph gain, and free planning batch size B_free",
    )
    p.add_argument(
        "--from-trace",
        default=None,
        help="path to offline torch.profiler Chrome trace JSON for 4-bucket Measured-vs-Roofline attribution",
    )
    p.add_argument(
        "--profile-gap",
        action="store_true",
        help="run idle-gated live Eager vs CUDAGraph timing and decompose gap into 4 Roofline buckets",
    )
    p.add_argument(
        "--train-saturate",
        action="store_true",
        help="run full 6-stage training saturation planner (B_max, B_sat, remat test, AdamW fused, and multi-job P*)",
    )
    p.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps for --train-saturate")
    p.add_argument("--fused-opt", action="store_true", help="assume fused=True optimizer for --train-saturate")
    p.add_argument(
        "--lock-batch",
        action="store_true",
        help="treat input batch_size as scientifically locked during --train-saturate and focus on multi-seed packing",
    )
    p.add_argument(
        "--pack-jobs",
        type=int,
        default=0,
        help="evaluate concurrent co-scheduling makespan & throughput across P jobs (or all --model specs if P=1)",
    )
    p.add_argument("--bg-vram-gb", type=float, default=0.0, help="background occupied VRAM in GiB for residual envelope")
    p.add_argument("--bg-tc-util-pct", type=float, default=0.0, help="background Tensor/ALU utilization %% (0..98)")
    p.add_argument("--bg-bw-util-pct", type=float, default=0.0, help="background HBM bandwidth utilization %% (0..98)")
    dist = p.add_mutually_exclusive_group()
    dist.add_argument("--dist", type=_parse_parallel_strategy, help="parallel layout, e.g. tp=2,dp=2,zero=1,sp=1")
    dist.add_argument(
        "--recommend-parallel",
        type=int,
        default=0,
        metavar="WORLD_SIZE",
        help="search parallel layouts using --input's leading dimension (or --batch-size for --llm) as global batch size",
    )
    p.add_argument("--interconnect", default=None, help="fabric preset for distributed analysis")
    a = p.parse_args(raw_argv)
    if a.recommend_parallel < 0:
        p.error("--recommend-parallel requires a positive world size")
    if a.backward and (not a.advise or a.llm or a.advise_gguf or not a.model):
        raise ValueError("--backward in legacy CLI is only supported with --model ... --advise")

    from .calibrate import load_profile
    from .devices import GPU_PRESETS, parse_device_spec
    from .meter import compare_models, print_compare

    info_stream = sys.stderr if a.json else sys.stdout

    if a.symbolic:
        from . import formal_prover

        print(json.dumps(formal_prover.derive_symbolic_bounds(a.symbolic), indent=2, ensure_ascii=False, allow_nan=False))
        return

    if a.list_gpus:
        if a.json:
            print(json.dumps({k: str(v) for k, v in GPU_PRESETS.items()}, indent=2, allow_nan=False))
        else:
            for k, v in GPU_PRESETS.items():
                print("%-22s -> %s" % (k, v))
        return

    try:
        gpu, _parsed_n = parse_device_spec(a.gpu)
        if a.gpu.endswith(".json") or os.path.isfile(a.gpu):
            print("using calibrated profile: %s" % gpu, file=info_stream)
    except KeyError as exc:
        raise ValueError("unknown gpu %r; pass a preset (--list-gpus) or path to a profile .json" % a.gpu) from exc
    if a.profile:
        gpu, a0, _ = load_profile(a.profile)
        print("using calibrated profile: %s  a0=%.3fms" % (gpu, a0 * 1e3), file=info_stream)
    if a.bg_vram_gb > 0.0 or a.bg_tc_util_pct > 0.0 or a.bg_bw_util_pct > 0.0:
        from .training_and_concurrency import residual_gpu_envelope

        gpu = residual_gpu_envelope(
            gpu,
            used_vram_gb=a.bg_vram_gb,
            tc_util_pct=a.bg_tc_util_pct,
            bw_util_pct=a.bg_bw_util_pct,
        )
        print("using residual GPU envelope: %s" % gpu, file=info_stream)

    if a.advise_gguf:
        from .advisor import advise_gguf_graph, print_graph_advice

        rep_g = advise_gguf_graph(
            a.advise_gguf,
            gpu,
            draft_gguf_path=a.draft_gguf,
            spec_tokens=a.spec_tokens,
        )
        if a.json:
            print(json.dumps(rep_g, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print_graph_advice(rep_g)
        return

    if a.llm:
        from .llm_moe import analyze_llm_generation, analyze_moe_offload_placement, llm_quantization_sweep

        cfg = _resolve_llm_config(a.llm)
        if a.dist or a.recommend_parallel:
            from .distributed import analyze_distributed_llm, infer_interconnect, recommend_optimal_parallelism

            try:
                fabric = infer_interconnect(gpu, a.interconnect)
            except ValueError as exc:
                p.error(str(exc))
            l_phase = a.phase if a.phase in ("decode", "prefill", "train") else "decode"
            if a.recommend_parallel:
                rep_d = recommend_optimal_parallelism(
                    world_size=a.recommend_parallel,
                    gpu=gpu,
                    llm_config=cfg,
                    interconnect=fabric,
                    dtype=a.quant,
                    phase=l_phase,
                    global_batch_size=max(1, a.batch_size),
                    prompt_len=a.prompt_len,
                    gen_len=a.gen_len,
                )
            else:
                rep_d = analyze_distributed_llm(
                    cfg,
                    gpu,
                    a.dist,
                    interconnect=fabric,
                    prompt_len=a.prompt_len,
                    gen_len=a.gen_len,
                    batch_size=max(1, a.batch_size),
                    quant=a.quant,
                )
            if a.json:
                print(json.dumps(rep_d, indent=2, ensure_ascii=False, allow_nan=False))
            else:
                _print_distributed_summary(cfg.name, rep_d, is_recommend=bool(a.recommend_parallel))
            return

        gen_rep = analyze_llm_generation(
            cfg, gpu, prompt_len=a.prompt_len, gen_len=a.gen_len, batch_size=max(1, a.batch_size), quant=a.quant
        )
        off_rep = (
            analyze_moe_offload_placement(
                cfg,
                gpu,
                quant=a.quant,
                prompt_len=a.prompt_len,
                gen_len=a.gen_len,
                batch_size=max(1, a.batch_size),
                host_ram_gb=a.host_ram_gb,
                host_bw_gbs=a.host_bw_gbs,
                spec_tokens=a.spec_tokens,
            )
            if a.moe_offload
            else None
        )
        sw_rep = (
            llm_quantization_sweep(
                cfg, gpu, prompt_len=a.prompt_len, gen_len=a.gen_len, batch_size=max(1, a.batch_size)
            )
            if a.llm_sweep
            else None
        )
        if a.json:
            payload: dict[str, Any] = {"generation": gen_rep}
            if off_rep is not None:
                payload["moe_offload"] = off_rep
            if sw_rep is not None:
                payload["quantization_sweep"] = sw_rep
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            _print_llm_summary(gen_rep, offload=off_rep, sweep=sw_rep)
        return

    if a.from_trace and not a.model and not a.input:
        from .recurrent_and_gap import attribute_from_profiler_trace

        print(json.dumps(attribute_from_profiler_trace(a.from_trace, gpu=gpu, dtype=a.dtype), indent=2, ensure_ascii=False, allow_nan=False))
        return
    if a.from_trace and bool(a.model) != bool(a.input):
        raise ValueError("--from-trace requires BOTH --model and --input when providing a model baseline, or NEITHER for trace-only mode")
    if not a.model or not a.input:
        raise ValueError("--model and --input are required (or use --list-gpus / --llm / --symbolic / --advise-gguf / --from-trace)")

    json_out = sys.stdout
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        if a.custom_ops:
            for hook_spec in a.custom_ops:
                if ":" in os.path.basename(hook_spec) or (not hook_spec.endswith(".py") and ":" in hook_spec):
                    hook_fn = load_target(hook_spec)
                    hook_fn()
                elif hook_spec.endswith(".py"):
                    name = os.path.splitext(os.path.basename(hook_spec))[0]
                    s = importlib.util.spec_from_file_location(name, hook_spec)
                    if s is None or s.loader is None:
                        raise ValueError(f"cannot load custom op hook: {hook_spec!r}")
                    m = importlib.util.module_from_spec(s)
                    s.loader.exec_module(m)
                else:
                    importlib.import_module(hook_spec)

        input_spec = parse_input_spec(a.input, default_dtype=a.dtype)
        lead_batch = _infer_leading_batch(input_spec)
        use_meta_init = (not a.no_meta_init) and (not a.profile_gap)

        models: dict[str, Any] = {}
        for spec in a.model:
            name, mod = _instantiate_model(spec, meta_init=use_meta_init)
            uniq = name
            suffix = 2
            while uniq in models:
                uniq = f"{name}#{suffix}"
                suffix += 1
            models[uniq] = mod

        if a.dist or a.recommend_parallel:
            from .distributed import (
                analyze_distributed_module,
                emit_distributed_lean4_certificate,
                infer_interconnect,
                prove_distributed_step_z3,
                recommend_optimal_parallelism,
            )

            try:
                fabric = infer_interconnect(gpu, a.interconnect)
            except ValueError as exc:
                p.error(str(exc))
            phase = "forward" if a.phase == "forward" else "train"
            options = {"interconnect": fabric, "phase": phase, "dtype": a.dtype}
            reports = {}
            for name, model in models.items():
                if a.recommend_parallel:
                    report = recommend_optimal_parallelism(
                        world_size=a.recommend_parallel,
                        gpu=gpu,
                        model=model,
                        example_input=input_spec,
                        global_batch_size=lead_batch,
                        **options,
                    )
                else:
                    report = analyze_distributed_module(model, input_spec, gpu, a.dist, **options)
                    if a.formal_z3:
                        report["z3"] = prove_distributed_step_z3(model, input_spec, gpu, a.dist, **options)
                    if a.emit_lean:
                        output = a.emit_lean if len(models) == 1 else f"{a.emit_lean}.{name}.lean"
                        report["lean"] = emit_distributed_lean4_certificate(
                            model, input_spec, gpu, a.dist, output, verify=True, **options
                        )
                reports[name] = report
            if a.json:
                print(
                    json.dumps(
                        next(iter(reports.values())) if len(reports) == 1 else reports,
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    file=json_out,
                )
            else:
                for name, rep in reports.items():
                    _print_distributed_summary(name, rep, is_recommend=bool(a.recommend_parallel))
            return

        _run_model_analyses(a, models, input_spec, gpu, json_out)


def _run_model_analyses(a: argparse.Namespace, models: dict[str, Any], input_spec: Any, gpu: Any, json_out: Any) -> None:
    from .meter import compare_models, print_compare

    json_bundle: dict[str, Any] = {}
    all_failed = False

    if a.compare_gpus:
        from .microarch import compare_hardware, print_hardware_compare

        gpu_keys = [k.strip() for k in a.compare_gpus.split(",") if k.strip()]
        target_phase = "fwd" if a.phase in ("forward", "both") else "train"
        comp_out = {}
        for mname, mod in models.items():
            rows = compare_hardware(mod, input_spec, gpus=gpu_keys, dtype=a.dtype, phase=target_phase, kv_cache_gb=a.kv_cache_gb)
            comp_out[mname] = rows
            if not a.json:
                print_hardware_compare(
                    rows,
                    title=f"\n[Microarch Hardware Compare] {mname} (input={a.input}, dtype={a.dtype}, phase={target_phase})",
                    show_advice=a.microarch,
                )
        if a.json:
            json_bundle["compare_gpus"] = comp_out
    else:
        if a.json:
            rows = compare_models(models, input_spec, gpu, use=a.use, dtype=a.dtype)
            json_bundle["compare"] = [
                {k: v for k, v in r.items() if k not in ("rec", "stages")} for r in rows
            ]
        else:
            rows = print_compare(models, input_spec, gpu, use=a.use, dtype=a.dtype, phase=a.phase)
        all_failed = bool(rows) and all(not r["ok"] for r in rows)

    if a.microarch:
        from .microarch import microarch_report

        target_phase = "fwd" if a.phase in ("forward", "both") else "train"
        u_out = {}
        for mname, mod in models.items():
            rep = microarch_report(mod, input_spec, gpu=gpu, dtype=a.dtype, phase=target_phase, kv_cache_gb=a.kv_cache_gb)
            u_out[mname] = rep
            if not a.json:
                print(
                    "\n[Microarch] %-16s T_uArch=%.2fus dominant=%s wave_eff=%.1f%% "
                    "(TC=%.2fus ALU=%.2fus SFU=%.2fus Mem=%.2fus Sync=%.2fus grid_sync=%d l2=%s)"
                    % (
                        mname,
                        rep["T_microarch_floor_us"],
                        rep["dominant_wall"],
                        rep["wave_efficiency"] * 100.0,
                        rep["T_tc_us"],
                        rep["T_alu_us"],
                        rep["T_sfu_us"],
                        rep["T_mem_us"],
                        rep["T_sync_and_serial_us"],
                        rep["grid_sync_stages"],
                        rep["l2_resident"],
                    )
                )
                for adv in rep["advice"]:
                    print("  -> %s" % adv)
        if a.json:
            json_bundle["microarch"] = u_out

    if a.formal_z3 or a.emit_lean:
        from . import autodiff_bounds, formal_prover

        target_phase = "forward" if a.phase == "forward" else "train_store"
        z_out: dict[str, Any] = {}
        for mname, mod in models.items():
            dag = autodiff_bounds.dag_from_torch_module(mod, input_spec, dtype=a.dtype, gpu=gpu)
            z_entry: dict[str, Any] = {}
            if a.formal_z3:
                cert = formal_prover.prove_lower_bound_z3(dag, gpu, phase=target_phase)
                z_entry["z3"] = cert
                if not a.json:
                    print(
                        "[Z3] %-16s T_abs=%.2fus binding=%s proven=%s core=%s"
                        % (mname, cert["T_abs_floor_us"], cert["binding"], cert["proven"], cert["unsat_core"])
                    )
            if a.emit_lean:
                out_p = a.emit_lean if len(models) == 1 else f"{a.emit_lean}.{mname}.lean"
                lres = formal_prover.emit_lean4_certificate(dag, gpu, out_p, phase=target_phase, verify=True)
                z_entry["lean"] = lres
                if not a.json:
                    print("[Lean4] %-14s certified=%dns exit=%s" % (mname, lres["certified_ns"], lres["exit_code"]))
            z_out[mname] = z_entry
        if a.json:
            json_bundle["formal"] = z_out

    if a.precision_sweep:
        from .precision import precision_sweep, print_precision_sweep

        p_out = {}
        for mname, mod in models.items():
            res_sw = precision_sweep(mod, input_spec, gpu)
            p_out[mname] = res_sw
            if not a.json:
                print_precision_sweep(res_sw, title=f"\n[Precision Sweep] {mname} on {gpu.name} (input={a.input})")
        if a.json:
            json_bundle["precision_sweep"] = p_out

    if a.rewrite_opt:
        from . import autodiff_bounds, formal_prover

        target_phase = "fwd" if a.phase == "forward" else "train"
        r_out = {}
        for mname, mod in models.items():
            dag = autodiff_bounds.dag_from_torch_module(mod, input_spec, dtype=a.dtype, gpu=gpu)
            rcert = formal_prover.prove_rewrite_family_z3(dag, gpu, phase=target_phase)
            r_out[mname] = rcert
            if not a.json:
                print(
                    "\n[RewriteOpt] %-14s T_base=%.2fus -> T_rewrite=%.2fus (%.2fx) proven=%s groups=%d"
                    % (
                        mname,
                        rcert["T_baseline_us"],
                        rcert["T_rewrite_floor_us"],
                        rcert["speedup_vs_baseline"],
                        rcert["proven"],
                        rcert["n_rewrite_groups"],
                    )
                )
                for pr in rcert["prescriptions"]:
                    print("  - [%s] %s -> %s (save %.2fus): %s" % (pr["rule"], pr["op"], pr["variant"], pr["delta_us"], pr["reason"]))
        if a.json:
            json_bundle["rewrite_opt"] = r_out

    if a.canonical or a.emit_canonical_lean:
        from .canonical import canonical_report

        target_phase = "forward" if a.phase in ("forward", "both") else "train"
        c_out = {}
        for mname, mod in models.items():
            crep = canonical_report(mod, input_spec, gpu=gpu, dtype=a.dtype, phase=target_phase)
            c_clean = {k: v for k, v in crep.items() if k != "canonical_dag"}
            if not a.json:
                print(
                    "\n[Canonical G*] %-14s W_raw=%.3fGF -> W*=%.3fGF (elim=%.3fGF) | "
                    "stages: %d -> %d | T_stage*: %.2fus | T_abs*(invariant): %.2fus (%s)"
                    % (
                        mname,
                        crep["W_raw_GFLOP"],
                        crep["W_canonical_GFLOP"],
                        crep["W_eliminated_GFLOP"],
                        crep["raw_stages"],
                        crep["n_canonical_stages"],
                        crep["T_canonical_stage_us"],
                        crep["T_canonical_abs_us"],
                        crep["binding"],
                    )
                )
            if a.formal_z3:
                from . import formal_prover

                cz3 = formal_prover.prove_canonical_bound_z3(crep["canonical_dag"], gpu, phase=target_phase)
                c_clean["z3"] = cz3
                if not a.json:
                    print(
                        "  [Canonical Z3] T_abs*=%.2fus proven=%s core=%s"
                        % (cz3["T_canonical_abs_us"], cz3["proven"], cz3["unsat_core"])
                    )
            if a.emit_canonical_lean:
                from . import formal_prover

                out_p = a.emit_canonical_lean if len(models) == 1 else f"{a.emit_canonical_lean}.{mname}.lean"
                clres = formal_prover.emit_canonical_lean4_certificate(
                    crep["canonical_dag"], gpu, out_p, phase=target_phase, verify=True
                )
                c_clean["lean"] = clres
                if not a.json:
                    print(
                        "  [Canonical Lean4] certified=%dns work=%d io=%d exit=%s"
                        % (clres["certified_ns"], clres["work_flops"], clres["compulsory_bytes"], clres["exit_code"])
                    )
            c_out[mname] = c_clean
        if a.json:
            json_bundle["canonical"] = c_out

    if a.advise:
        from .advisor import advise_torch_graph, print_graph_advice

        a_out = {}
        inc_bwd = bool(a.backward)
        for mname, mod in models.items():
            adv_rep = advise_torch_graph(mod, input_spec, gpu=gpu, dtype=a.dtype, include_backward=inc_bwd)
            a_out[mname] = adv_rep
            if not a.json:
                print_graph_advice(adv_rep)
        if a.json:
            json_bundle["advise"] = a_out

    if a.recurrent_rollout:
        from .recurrent_and_gap import analyze_recurrent_rollout

        rr_out = {}
        for mname, mod in models.items():
            rrep = analyze_recurrent_rollout(mod, input_spec, gpu=gpu, dtype=a.dtype)
            rr_out[mname] = rrep
            if not a.json:
                print(
                    "\n[Recurrent Rollout & Planning] %-14s reuse_steps=%d L2_resident=%s CUDAGraph_ok=%s "
                    "T_eager=%.1fus -> T_graph_L2=%.1fus (%.2fx) | B_free=%d"
                    % (
                        mname,
                        rrep["max_param_reuse_steps"],
                        rrep["l2_recurrent_resident_b1"],
                        rrep["cudagraph_compatible"],
                        rrep["T_eager_b1_us"],
                        rrep["T_cudagraph_l2_b1_us"],
                        rrep["cudagraph_speedup_vs_eager_x"],
                        rrep["free_planning_batch_size"],
                    )
                )
        if a.json:
            json_bundle["recurrent_rollout"] = rr_out

    if a.from_trace:
        from .recurrent_and_gap import attribute_from_profiler_trace

        tr_out = {}
        for mname, mod in models.items():
            trep = attribute_from_profiler_trace(a.from_trace, model=mod, example_input=input_spec, gpu=gpu, dtype=a.dtype)
            tr_out[mname] = trep
            if not a.json:
                print(f"\n[Offline Trace Attribution] {mname}:")
                print(json.dumps(trep, indent=2, ensure_ascii=False, allow_nan=False))
        if a.json:
            json_bundle["from_trace"] = tr_out

    if a.profile_gap:
        from .recurrent_and_gap import profile_live_gap

        gp_out = {}
        for mname, mod in models.items():
            grep = profile_live_gap(mod, input_spec, gpu=gpu, dtype=a.dtype)
            gp_out[mname] = grep
            if not a.json:
                print(f"\n[Live Gap Attribution] {mname}:")
                print(json.dumps(grep, indent=2, ensure_ascii=False, allow_nan=False))
        if a.json:
            json_bundle["profile_gap"] = gp_out

    if a.train_saturate:
        from .training_and_concurrency import analyze_training_saturation

        ts_out = {}
        for mname, mod in models.items():
            srep = analyze_training_saturation(
                mod,
                input_spec,
                gpu=gpu,
                dtype=a.dtype,
                grad_accum_steps=max(1, a.grad_accum),
                fused_optimizer=bool(a.fused_opt),
                lock_batch_size=a.lock_batch,
            )
            ts_out[mname] = srep
            if not a.json:
                _print_train_saturation_summary(mname, srep)
        if a.json:
            json_bundle["train_saturate"] = ts_out

    if a.pack_jobs > 0:
        from .training_and_concurrency import analyze_concurrent_workloads, workload_from_module

        t_phase = "forward" if a.phase == "forward" else "train"
        wls = []
        for mname, mod in models.items():
            w = workload_from_module(mod, input_spec, gpu=gpu, name=mname, dtype=a.dtype, phase=t_phase)
            wls.extend([w] * (a.pack_jobs if len(models) == 1 else 1))
        mp_c = analyze_concurrent_workloads(wls, gpu=gpu, mode="multiprocess")
        pk_c = analyze_concurrent_workloads(wls, gpu=gpu, mode="shared_process_packed")
        if a.json:
            json_bundle["pack_jobs"] = {"multiprocess": mp_c, "shared_process_packed": pk_c}
        else:
            _print_pack_jobs_summary(mp_c, pk_c)

    if a.json:
        print(json.dumps(json_bundle, indent=2, ensure_ascii=False, allow_nan=False), file=json_out)

    if all_failed:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    try:
        _main_impl(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
