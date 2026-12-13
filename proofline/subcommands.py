"""
subcommands -- Task-oriented verb CLI subcommands for Proofline (`check`, `fit`, `diff`,
               `gap`, `plan`, `blueprint`, `verify-ptx`, `calibrate`, `lint-triton`, `mcp`).

Dispatched seamlessly from `proofline.cli:main` whenever argv[0] is a known verb while
preserving 100% backwards compatibility with all legacy flat `--flag` invocations.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
from typing import Any


@contextlib.contextmanager
def _suppress_faketensor_logs():
    """Suppress verbose PyTorch FakeTensor stack traces during guarded CLI tracing."""
    logger = logging.getLogger("torch._subclasses.fake_tensor")
    prev_disabled = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = prev_disabled

KNOWN_SUBCOMMANDS = frozenset(
    {"check", "fit", "diff", "gap", "plan", "blueprint", "optimize", "verify-ptx", "calibrate", "lint-triton", "mcp"}
)


def _parse_gpu_spec(spec: str):
    from .devices import parse_device_spec

    try:
        return parse_device_spec(spec)
    except KeyError as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from exc


def _is_llm_like(target: str) -> bool:
    low = target.strip().lower()
    if low.endswith(".json"):
        return True
    if low in (
        "qwen3.8-flash-next",
        "qwen3.5-122b-a10b",
        "qwen3-235b-a22b",
        "llama3-8b",
        "llama3-70b",
        "deepseek-v3",
        "gemma3-27b",
    ):
        return True
    if os.path.isdir(target) and os.path.isfile(os.path.join(target, "config.json")):
        return True
    if "=" in target and ":" not in target:
        return True
    if "/" in target and ":" not in target and not target.endswith((".py", ".onnx", ".gguf")):
        return True
    return False


def _evaluate_any_target(
    target: str,
    *,
    gpu_spec: str,
    input_spec: str | None,
    dtype: str,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    quant: str,
    online: bool = False,
    meta_init: bool = True,
) -> tuple[dict[str, Any], str]:
    """Auto-detect target format (ONNX / GGUF / HF config or LLM preset / PyTorch module) and evaluate."""
    from .cli import _instantiate_model, _resolve_llm_config, parse_input_spec
    from .ecosystem import analyze_onnx_file
    from .llm_moe import analyze_gguf_generation, analyze_llm_generation
    from .meter import analyze

    gpu, _n_gpu = _parse_gpu_spec(gpu_spec)
    low = target.strip().lower()

    if low.endswith(".onnx"):
        rep = analyze_onnx_file(target, gpu=gpu, dtype=dtype)
        rep.pop("dag", None)
        return rep, "onnx"

    if low.endswith(".gguf"):
        rep = analyze_gguf_generation(
            target, gpu=gpu, prompt_len=prompt_len, gen_len=gen_len, batch_size=batch_size
        )
        return rep, "gguf"

    if _is_llm_like(target):
        cfg = _resolve_llm_config(target, allow_hub=online)
        rep = analyze_llm_generation(
            cfg,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch_size,
            quant=quant,
        )
        return rep, "llm"

    if not input_spec:
        raise ValueError(
            f"target {target!r} looks like a PyTorch module; pass --input (e.g. --input 1,256,512)"
        )
    _lbl, mod = _instantiate_model(target, meta_init=meta_init)
    inp = parse_input_spec(input_spec, default_dtype=dtype)
    rep = analyze(mod, inp, gpu, dtype=dtype, quiet=True)
    return rep, "torch"


def _cmd_check(argv: list[str]) -> None:
    from .advisor import advise_gguf_graph, advise_torch_graph, print_graph_advice
    from .cli import _instantiate_model, _print_llm_summary, parse_input_spec
    from .reporting import render_html_report

    p = argparse.ArgumentParser(prog="proofline check", description="One-shot zero-GPU bottleneck check.")
    p.add_argument("target", help="PyTorch spec ('file.py:Model'), HF config.json/repo, LLM preset, .gguf, or .onnx")
    p.add_argument("--input", default=None, help="Input shape/spec for PyTorch models (e.g. '1,256,512')")
    p.add_argument("--gpu", default="rtx5090_measured", help="GPU preset, NxGPU ('4xh200'), or profile .json")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--quant", default="w4a16")
    p.add_argument("--advise", action="store_true", help="include ranked optimization waterfall")
    p.add_argument("--backward", action="store_true", help="include backward-pass and rematerialization advice with --advise")
    p.add_argument("--formal-z3", action="store_true", help="verify lower bound with Z3 SMT")
    p.add_argument("--online", action="store_true", help="allow fetching config.json from HuggingFace Hub")
    p.add_argument("--html", default=None, help="write standalone interactive HTML report to path")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.backward:
        if not a.advise:
            raise ValueError("--backward on 'proofline check' requires --advise")
        low_t = a.target.strip().lower()
        if low_t.endswith((".onnx", ".gguf")) or _is_llm_like(a.target):
            raise ValueError(
                "--backward on 'proofline check --advise' is only supported for PyTorch modules"
            )

    gpu, _ = _parse_gpu_spec(a.gpu)
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()), _suppress_faketensor_logs():
        rep, kind = _evaluate_any_target(
            a.target,
            gpu_spec=a.gpu,
            input_spec=a.input,
            dtype=a.dtype,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=a.batch_size,
            quant=a.quant,
            online=a.online,
        )
        if a.backward and kind != "torch":
            raise ValueError(f"--backward on 'proofline check --advise' is only supported for PyTorch modules, got {kind}")

        advice_rep = None
        if a.advise:
            if kind == "torch":
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                advice_rep = advise_torch_graph(
                    mod,
                    inp,
                    gpu=gpu,
                    dtype=a.dtype,
                    include_backward=bool(a.backward),
                )
            elif kind == "gguf":
                advice_rep = advise_gguf_graph(a.target, gpu=gpu)

        z3_rep = None
        if a.formal_z3 and kind == "torch":
            from .autodiff_bounds import dag_from_torch_module
            from .formal_prover import prove_lower_bound_z3

            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            dag = dag_from_torch_module(mod, inp, dtype=a.dtype, gpu=gpu)
            z3_rep = prove_lower_bound_z3(dag, gpu, phase="fwd")

        payload = {k: v for k, v in rep.items() if k not in ("rec",)}
        if advice_rep is not None:
            payload["prescriptions"] = advice_rep.get("prescriptions", [])
            if advice_rep.get("backward_summary") is not None:
                payload["backward_summary"] = advice_rep["backward_summary"]
        if z3_rep is not None:
            payload["z3_certificate"] = z3_rep

        if a.html:
            render_html_report(
                payload,
                out_path=a.html,
                peak_tflops=float(gpu.peak_flops(a.dtype)) / 1e12,
                bw_gbs=float(gpu.BW) / 1e9,
            )

    if a.json:
        out_json = {k: v for k, v in payload.items() if k != "stages"}
        print(json.dumps(out_json, indent=2, ensure_ascii=False, default=str, allow_nan=False))
        return

    if kind in ("llm", "gguf"):
        _print_llm_summary(rep)
    elif kind == "onnx":
        print(
            f"[ONNX] {rep['model']} on {rep['device']} ({rep['dtype']}): "
            f"nodes={rep['n_compute_nodes']} (+{rep['n_view_nodes']} views) | params={rep['total_params']/1e6:.2f}M"
        )
        print(
            f"  W={rep['W_GFLOP']:.3f} GF | Q_min={rep['Q_min_MB']:.2f} MB | "
            f"T_abs={rep['T_abs_floor_us']:.2f} us | T_uArch={rep['T_microarch_us']:.2f} us | "
            f"WaveEff={rep['wave_efficiency']*100:.1f}% | wall={rep['dominant_wall']}"
        )
    else:
        print(
            f"[Check] {a.target} on {gpu.name} ({a.dtype}): "
            f"T_fwd={rep['T_stage_fwd_us']:.2f} us | T_trn={rep['T_stage_train_us']:.2f} us | "
            f"T_abs={rep['T_abs_floor_fwd_us']:.2f} us | T_eag={rep['T_eager_us']:.2f} us | "
            f"binding={rep['binding']}"
        )
        print(
            f"  W={rep['W_GFLOP']:.3f} GF | Q_fused={rep['Q_fused_MB']:.2f} MB | "
            f"AI={rep['arithmetic_intensity']:.1f} FLOP/B | stages={rep['n_stages']}"
        )
    for note in rep.get("runtime_caveats", []):
        print(f"  Note: {note}")
    if advice_rep is not None:
        print_graph_advice(advice_rep)
    if z3_rep is not None:
        print(f"[Z3] proven={z3_rep['proven']} T_abs={z3_rep['T_abs_floor_us']:.2f} us core={z3_rep['unsat_core']}")
    if a.html:
        print(f"[HTML] wrote interactive report to {a.html}")


def _cmd_fit(argv: list[str]) -> None:
    from .cli import _resolve_llm_config
    from .devices import parse_device_spec
    from .ecosystem import emit_launch_configs
    from .llm_moe import (
        analyze_moe_offload_placement,
        analyze_serving_slo,
        compare_serving_economics,
        llm_quantization_sweep,
    )
    from .reporting import render_html_report

    p = argparse.ArgumentParser(
        prog="proofline fit",
        description="Size GPUs, quantizations, MoE offload, SLO Goodput, $/1M tok, and emit vLLM/SGLang/llama.cpp commands.",
    )
    p.add_argument("target", help="LLM preset, HF config.json/dir, repo ID (with --online), or key=val spec")
    p.add_argument("--gpu", default="rtx5090_measured", help="Single or Nx GPU spec, e.g. 'rtx5090_measured', '8xh200'")
    p.add_argument("--compare-gpus", default=None, help="Comma-separated device/cluster specs to rank by $/1M tok")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=512)
    p.add_argument("--quant", default="w4a16")
    p.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    p.add_argument("--tpot-slo-ms", type=float, default=50.0)
    p.add_argument("--prefix-hit", type=float, default=0.0, help="Prefix/Radix cache hit rate 0.0..0.99")
    p.add_argument("--host-ram-gb", type=float, default=128.0)
    p.add_argument("--host-bw-gbs", type=float, default=90.0)
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    cfg = _resolve_llm_config(a.target, allow_hub=a.online)
    gpu, n_gpu = _parse_gpu_spec(a.gpu)
    slo = analyze_serving_slo(
        cfg,
        gpu,
        num_gpus=n_gpu,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        quant=a.quant,
        ttft_slo_ms=a.ttft_slo_ms,
        tpot_slo_ms=a.tpot_slo_ms,
        prefix_cache_hit_rate=a.prefix_hit,
    )
    sweep = llm_quantization_sweep(cfg, gpu, prompt_len=a.prompt_len, gen_len=a.gen_len)
    offload = (
        analyze_moe_offload_placement(
            cfg,
            gpu,
            quant=a.quant,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            host_ram_gb=a.host_ram_gb,
            host_bw_gbs=a.host_bw_gbs,
        )
        if (cfg.is_moe and n_gpu == 1 and not slo["fits_vram"])
        else None
    )
    launch = emit_launch_configs(
        cfg,
        gpu,
        num_gpus=n_gpu,
        quant=a.quant,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        slo_report=slo,
        offload_report=offload,
        model_ref=a.target,
        host_ram_gb=a.host_ram_gb,
        host_bw_gbs=a.host_bw_gbs,
    )
    econ = None
    if a.compare_gpus:
        specs = [s.strip() for s in a.compare_gpus.split(",") if s.strip()]
        econ = compare_serving_economics(
            cfg,
            specs,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            quant=a.quant,
            ttft_slo_ms=a.ttft_slo_ms,
            tpot_slo_ms=a.tpot_slo_ms,
            prefix_cache_hit_rate=a.prefix_hit,
        )

    bundle: dict[str, Any] = {
        **slo,
        "sweep": sweep,
        "moe_offload": offload,
        "launch_configs": launch,
    }
    if econ is not None:
        bundle["economics"] = econ

    if a.html:
        render_html_report(
            bundle,
            out_path=a.html,
            title=f"Proofline Fit — {cfg.name} on {n_gpu}x{gpu.name}",
            peak_tflops=float(gpu.peak_flops("bf16")) * n_gpu / 1e12,
            bw_gbs=float(gpu.BW) * n_gpu / 1e9,
        )

    if a.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False, default=str, allow_nan=False))
        return

    print(
        f"[Fit] {cfg.name} on {n_gpu}x{gpu.name} ({slo['quant_label']}, "
        f"L0={a.prompt_len}, gen={a.gen_len}, SLO: TTFT<={a.ttft_slo_ms:.0f}ms, TPOT<={a.tpot_slo_ms:.0f}ms)"
    )
    print(
        f"  VRAM weights={slo['vram_weights_GiB']:.2f} GiB | KV/seq={slo['kv_per_seq_MiB']:.2f} MiB | "
        f"TP={slo['tp_degree']} DP={slo['dp_replicas']} | fits={slo['fits_vram']} | mode={slo['recommended_mode']}"
    )
    if slo["meets_slo"]:
        print(
            f"  Goodput={slo['best_output_tok_per_s']:.1f} out tok/s | "
            f"Cost=${slo['best_usd_per_1m_output_tokens']:.4f}/1M out tok "
            f"(fleet ${slo['fleet_hourly_usd']:.2f}/hr)"
        )
    if slo.get("pd_disaggregated_best"):
        pd = slo["pd_disaggregated_best"]
        print(
            f"  PD Split: {pd['prefill_gpus']}P + {pd['decode_gpus']}D -> "
            f"{pd['output_tok_per_s']:.1f} out tok/s (${pd['usd_per_1m_output_tokens']:.4f}/1M out tok)"
        )
    if offload is not None:
        print(
            f"  MoE Offload: pinned={offload['pinned_backbone_and_kv_GiB']:.1f} GiB | "
            f"experts={offload['routed_expert_pool_GiB']:.1f} GiB | "
            f"DDR5 ceiling={offload['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s"
        )
    if econ is not None:
        print("\n[Serving Economics Ranking]")
        print("%-20s %4s %6s %10s %12s %12s" % ("Device", "GPUs", "SLO?", "Mode", "Out(tok/s)", "$/1M out"))
        print("-" * 70)
        for row in econ:
            print(
                "%-20s %4d %6s %10s %10.1f %12.4f"
                % (
                    row["device"][:20],
                    row["num_gpus"],
                    "yes" if row["meets_slo"] else "NO",
                    row["recommended_mode"][:10],
                    row["best_output_tok_per_s"],
                    row["best_usd_per_1m_output_tokens"],
                )
            )
    print("\n[Ready-to-Run Commands]")
    print(f"  vLLM     : {launch['vllm']}")
    print(f"  SGLang   : {launch['sglang']}")
    print(f"  llama.cpp: {launch['llama_cpp']}")
    if a.html:
        print(f"\n[HTML] wrote interactive report to {a.html}")


def _cmd_diff(argv: list[str]) -> None:
    from .devices import parse_device_spec
    from .reporting import diff_reports, format_diff_markdown, render_html_report

    p = argparse.ArgumentParser(
        prog="proofline diff",
        description="Compare two models or GPUs and optionally fail CI on latency regressions.",
    )
    p.add_argument("target_a", help="Baseline target")
    p.add_argument("target_b", help="Candidate target")
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--gpu-b", default=None, help="Optional second GPU to compare hardware A vs B")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=256)
    p.add_argument("--quant", default="w4a16")
    p.add_argument("--fail-on-regression", type=float, default=None, metavar="PCT")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    gpu_b_spec = a.gpu_b or a.gpu
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        rep_a, _ = _evaluate_any_target(
            a.target_a,
            gpu_spec=a.gpu,
            input_spec=a.input,
            dtype=a.dtype,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=1,
            quant=a.quant,
            online=a.online,
        )
        rep_b, _ = _evaluate_any_target(
            a.target_b,
            gpu_spec=gpu_b_spec,
            input_spec=a.input,
            dtype=a.dtype,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=1,
            quant=a.quant,
            online=a.online,
        )
        la = f"{a.target_a}@{a.gpu}" if a.gpu_b else a.target_a
        lb = f"{a.target_b}@{gpu_b_spec}" if a.gpu_b else a.target_b
        d = diff_reports(rep_a, rep_b, label_a=la, label_b=lb, max_regression_pct=a.fail_on_regression)

        if a.html:
            gpu_obj, _ = _parse_gpu_spec(gpu_b_spec)
            render_html_report(
                {**rep_b, "metrics": d["metrics"], "runtime_caveats": d["runtime_caveats"]},
                out_path=a.html,
                title=f"Proofline Diff — {la} vs {lb}",
                peak_tflops=float(gpu_obj.peak_flops(a.dtype)) / 1e12,
                bw_gbs=float(gpu_obj.BW) / 1e9,
            )

    if a.json:
        print(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False))
    elif a.markdown:
        print(format_diff_markdown(d), end="")
    else:
        print(f"[Diff] {la} vs {lb} | gate={'PASS' if d['gate_passed'] else 'FAIL'}")
        print("%-24s %12s %12s %10s" % ("Metric", "Baseline", "Candidate", "Delta"))
        print("-" * 62)
        for r in d["metrics"]:
            print("%-24s %12.3g %12.3g %+9.2f%%" % (f"{r['metric']} ({r['unit']})", r["baseline"], r["candidate"], r["delta_pct"]))
        for note in d["runtime_caveats"]:
            print(f"  Note: {note}")

    if not d["gate_passed"]:
        raise SystemExit(1)


def _cmd_gap(argv: list[str]) -> None:
    from .cli import _instantiate_model, parse_input_spec
    from .ecosystem import analyze_inductor_gap, get_validation_scorecard
    from .recurrent_and_gap import attribute_from_profiler_trace

    p = argparse.ArgumentParser(
        prog="proofline gap",
        description="Measured-vs-Roofline attribution, TorchInductor fusion diff, or calibration scorecard.",
    )
    p.add_argument("target", nargs="?", default=None, help="Optional PyTorch model spec for Inductor/trace diff")
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--from-trace", default=None, help="Offline torch.profiler Chrome trace JSON")
    p.add_argument("--inductor-code", default=None, help="Path to TorchInductor output_code.py or debug dir")
    p.add_argument("--scorecard", action="store_true", help="Print calibrated Predicted-vs-Measured validation scorecard")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    gpu, _ = _parse_gpu_spec(a.gpu)
    if a.scorecard or (not a.from_trace and not a.inductor_code):
        sc = get_validation_scorecard()
        if a.json:
            print(json.dumps(sc, indent=2, ensure_ascii=False, allow_nan=False))
            return
        print(
            f"[Calibration Validation Scorecard] n={sc['n_benchmarks']} | "
            f"mean datasheet attainment={sc['mean_datasheet_attainment_pct']:.1f}% "
            f"(datasheet gap={sc['mean_datasheet_gap_pct']:.1f}%, closed by 15s calibrate)"
        )
        print("%-30s %-14s %10s %10s %10s %8s" % ("Workload", "Device", "Spec(us)", "Cal(us)", "Meas(us)", "Attain"))
        print("-" * 88)
        for r in sc["rows"]:
            print(
                "%-30s %-14s %10.1f %10.1f %10.1f %7.1f%%"
                % (
                    r["workload"][:30],
                    r["device"][:14],
                    r["T_spec_floor_us"],
                    r["T_cal_floor_us"],
                    r["T_measured_us"],
                    r["roofline_attainment_pct"],
                )
            )
        return

    if a.inductor_code:
        if not a.target or not a.input:
            raise ValueError("proofline gap --inductor-code requires <target> and --input")
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = analyze_inductor_gap(mod, inp, a.inductor_code, gpu=gpu, dtype=a.dtype)
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"[Inductor Gap] {rep['model']} on {rep['device']}: "
                f"Inductor kernels={rep['inductor_kernels']} vs Canonical G*={rep['canonical_optimal_nodes']} "
                f"(fusion breaks={rep['n_fusion_breaks']}, est gap=+{rep['est_inductor_fusion_gap_us']:.2f} us)"
            )
        return

    if a.from_trace:
        rep = attribute_from_profiler_trace(a.from_trace, gpu=gpu)
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))


def _cmd_plan(argv: list[str]) -> None:
    from .cli import _instantiate_model, _print_distributed_summary, _print_train_saturation_summary, _resolve_llm_config, parse_input_spec
    from .distributed import recommend_optimal_parallelism
    from .training_and_concurrency import (
        analyze_diffusion_generation,
        analyze_grpo_step,
        analyze_lora_training,
        analyze_training_saturation,
    )

    p = argparse.ArgumentParser(
        prog="proofline plan",
        description="Plan full training saturation, LoRA/QLoRA, GRPO post-training, Diffusion, or multi-GPU parallelism.",
    )
    p.add_argument("target", help="Model spec or LLM preset / HF config.json")
    p.add_argument("--mode", choices=("lora", "grpo", "train", "diffusion", "parallel", "fuse"), default="lora")
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--base-quant", default="nf4")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=28, help="Denoising steps for --mode diffusion")
    p.add_argument("--world-size", type=int, default=0)
    p.add_argument("--train", action="store_true", help="plan in training mode for --mode fuse")
    p.add_argument("--backward", action="store_true", help="include joint forward+backward blueprint for --mode fuse")
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --mode fuse --backward",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --mode fuse --backward",
    )
    p.add_argument("--max-regs", type=int, default=128, help="per-thread register ceiling for --mode fuse")
    p.add_argument("--emit-tensorlean", action="store_true", help="emit Lean 4 KernelSpec skeleton for --mode fuse")
    p.add_argument("--online", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    _validate_mem_budget_mb(a.mem_budget_mb)
    if a.mode != "fuse" and (a.backward or a.recompute is not None or a.mem_budget_mb is not None):
        raise ValueError("--backward, --recompute, and --mem-budget-mb are only supported with --mode fuse")

    gpu, n_gpu = _parse_gpu_spec(a.gpu)
    if a.mode == "fuse":
        if not a.input:
            raise ValueError("--input required for --mode fuse")
        fwd_args = [
            a.target,
            "--input", a.input,
            "--gpu", a.gpu,
            "--dtype", a.dtype,
            "--max-regs", str(a.max_regs),
        ]
        if a.train:
            fwd_args.append("--train")
        if a.backward:
            fwd_args.append("--backward")
        if a.recompute is not None:
            fwd_args.extend(["--recompute", a.recompute])
        if a.mem_budget_mb is not None:
            fwd_args.append(f"--mem-budget-mb={a.mem_budget_mb}")
        if a.emit_tensorlean:
            fwd_args.append("--emit-tensorlean")
        if a.json:
            fwd_args.append("--json")
        _cmd_blueprint(fwd_args)
        return

    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        if a.mode == "lora":
            if _is_llm_like(a.target):
                cfg = _resolve_llm_config(a.target, allow_hub=a.online)
                rep = analyze_lora_training(
                    cfg, gpu, dtype=a.dtype, base_quant=a.base_quant, rank=a.lora_rank, batch_size=a.batch_size, seq_len=a.seq_len
                )
            else:
                if not a.input:
                    raise ValueError("--input required for PyTorch module LoRA planning")
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                rep = analyze_lora_training(
                    mod, gpu, example_input=inp, dtype=a.dtype, base_quant=a.base_quant, rank=a.lora_rank, batch_size=a.batch_size, seq_len=a.seq_len
                )
        elif a.mode == "grpo":
            cfg = _resolve_llm_config(a.target, allow_hub=a.online)
            rep = analyze_grpo_step(
                cfg,
                gpu,
                num_gpus=max(1, a.world_size or n_gpu),
                group_size=a.group_size,
                prompts_per_batch=a.batch_size,
                lora_rank=a.lora_rank if a.lora_rank != 16 else 0,
            )
        elif a.mode == "diffusion":
            if not a.input:
                raise ValueError("--input required for --mode diffusion")
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = analyze_diffusion_generation(mod, inp, gpu=gpu, num_steps=a.steps, dtype=a.dtype)
        elif a.mode == "parallel":
            ws = max(1, a.world_size or (n_gpu if n_gpu > 1 else 4))
            if _is_llm_like(a.target):
                cfg = _resolve_llm_config(a.target, allow_hub=a.online)
                rep = recommend_optimal_parallelism(cfg, gpu=gpu, world_size=ws, dtype=a.dtype, phase="train")
            else:
                if not a.input:
                    raise ValueError("--input required for PyTorch module parallel recommendation")
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                rep = recommend_optimal_parallelism(mod, inp, gpu=gpu, world_size=ws, dtype=a.dtype, phase="train")
        else:
            if not a.input:
                raise ValueError("--input required for --mode train")
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = analyze_training_saturation(mod, inp, gpu=gpu, dtype=a.dtype)

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return

    if a.mode == "lora":
        print(
            f"[{rep['mode']}] {rep['model']} on {rep['device']} (rank={rep['lora_rank']}, base={rep['base_quant']}): "
            f"trainable={rep['trainable_params_M']:.2f}M ({rep['trainable_ratio_pct']:.3f}%)"
        )
        print(
            f"  VRAM={rep['vram_total_GiB']:.2f} GiB vs Full-FT={rep['vram_full_ft_GiB']:.1f} GiB "
            f"({rep['vram_savings_vs_full_ft_x']:.1f}x smaller) | fits={rep['fits_vram']} | "
            f"step={rep['T_step_ms']:.2f} ms ({rep['tokens_per_sec_ceiling']:.0f} tok/s, {rep['binding']})"
        )
    elif a.mode == "grpo":
        pb = rep["phase_breakdown_ms"]
        print(
            f"[GRPO] {rep['model']} on {rep['num_gpus']}x{rep['device']} (B={rep['prompts_per_batch']}xG={rep['group_size']}): "
            f"step={rep['T_step_total_ms']:.1f} ms | rollout={pb['rollout_gen_ms']:.1f}ms ({rep['rollout_share_pct']:.1f}%) | "
            f"ref={pb['ref_logprob_fwd_ms']:.1f}ms | train={pb['policy_train_ms']:.1f}ms"
        )
        print(f"  Peak VRAM={rep['vram_peak_cluster_GiB']:.1f}/{rep['usable_vram_cluster_GiB']:.1f} GiB | fits={rep['fits_vram']}")
        for tip in rep["advice"]:
            print(f"  -> {tip}")
    elif a.mode == "diffusion":
        print(
            f"[Diffusion] {rep['model']} on {rep['device']} ({rep['num_steps']} steps x CFG={rep['cfg_multiplier']}): "
            f"E2E={rep['T_e2e_stage_ms']:.2f} ms (abs={rep['T_e2e_abs_ms']:.2f} ms) | "
            f"per_step={rep['T_per_step_stage_ms']:.2f} ms | binding={rep['step_binding']}"
        )
    elif a.mode == "parallel":
        _print_distributed_summary(a.target, rep, is_recommend=True)
    else:
        _print_train_saturation_summary(a.target, rep)


def _validate_mem_budget_mb(val: float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"--mem-budget-mb must be finite and > 0, got {val}")
    return float(val)


def _cmd_blueprint(argv: list[str]) -> None:
    from .cli import _instantiate_model, parse_input_spec
    from .fusion_blueprint import plan_fusion_blueprint

    p = argparse.ArgumentParser(
        prog="proofline blueprint",
        description="Zero-GPU Roofline kernel fusion partitioner (2D SRAM Halo, FlashAttention/Decode, Min-Cut L2, Backward & Remat, Mermaid & D2K prompt).",
    )
    p.add_argument("target", help="PyTorch module spec ('file.py:Class(k=v)' or 'module:factory')")
    p.add_argument("--input", required=True, help="Input shape/spec, e.g. '2,64,128,128' or '1,1024,512'")
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--train", action="store_true", help="plan in training mode (disables eval-only static weight cache)")
    p.add_argument("--backward", action="store_true", help="include joint forward+backward blueprint and activation rematerialization plan")
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --backward (default: auto)",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --backward",
    )
    p.add_argument("--max-regs", type=int, default=128, help="per-thread register ceiling before cutting a fused kernel")
    p.add_argument("--mermaid", action="store_true", help="print only the Mermaid flowchart")
    p.add_argument("--d2k", action="store_true", help="print the D2K-Bench L1/L2/L3 coding-agent kernel prompt")
    p.add_argument("--emit-tensorlean", action="store_true", help="emit Lean 4 TensorLean-style KernelSpec skeleton")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.max_regs <= 0:
        raise ValueError(f"--max-regs must be > 0, got {a.max_regs}")
    mem_budget_mb = _validate_mem_budget_mb(a.mem_budget_mb)
    if not a.backward and (a.recompute is not None or mem_budget_mb is not None):
        raise ValueError("--recompute and --mem-budget-mb require --backward")
    fmt_flags = [nm for nm, flag in (("--json", a.json), ("--mermaid", a.mermaid), ("--d2k", a.d2k)) if flag]
    if len(fmt_flags) > 1:
        raise ValueError(f"conflicting output format flags: {', '.join(fmt_flags)}")
    if a.emit_tensorlean and (a.mermaid or a.d2k):
        which = "--mermaid" if a.mermaid else "--d2k"
        raise ValueError(f"--emit-tensorlean cannot be combined with {which} (use --json or default human-readable output)")

    recompute_policy = a.recompute or "auto"
    gpu, _ = _parse_gpu_spec(a.gpu)
    inp = parse_input_spec(a.input, default_dtype=a.dtype)
    with contextlib.redirect_stdout(sys.stderr), _suppress_faketensor_logs():
        _lbl, mod = _instantiate_model(a.target, meta_init=True)
        bp = plan_fusion_blueprint(
            mod,
            inp,
            gpu=gpu,
            dtype=a.dtype,
            eval_mode=(not a.train),
            max_regs_per_thread=a.max_regs,
            include_backward=bool(a.backward),
            recompute_policy=recompute_policy,
            memory_budget_mb=mem_budget_mb,
            emit_tensorlean=bool(a.emit_tensorlean),
        )
    if bp.get("trace_error"):
        print(f"error: fusion blueprint trace failed: {bp['trace_error']}", file=sys.stderr)
        raise SystemExit(2)
    if a.json:
        print(json.dumps(bp, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if a.mermaid:
        print(bp["mermaid"])
        return
    if a.d2k:
        print(bp["d2k_agent_prompt"], end="")
        return
    print(
        f"[Fusion Blueprint] {bp['model']} on {bp['device']} ({bp['dtype']}, eval={bp['eval_mode']}): "
        f"{bp['n_ops_unfused']} ops -> {bp['n_kernels_fused']} kernels | "
        f"HBM {bp['HBM_unfused_MB']:.2f} -> {bp['HBM_fused_MB']:.2f} MB ({bp['HBM_reduction_x']:.2f}x) | "
        f"est {bp['T_unfused_est_us']:.1f} -> {bp['T_fused_est_us']:.1f} us ({bp['est_speedup_x']:.2f}x)"
    )
    if bp["eval_cached_subgraphs"]:
        ec = bp["eval_cached_subgraphs"][0]
        print(f"  [Eval Cache] hoist {', '.join(ec['op_names'])} (saves {ec['saved_HBM_MB']:.2f} MB/step)")
    for kc in bp["kernels"]:
        inf_tag = " [INFEASIBLE]" if kc.get("infeasible") else ""
        print(
            f"  {kc['kernel_id']:<4} [{kc['backend']:<19}] {kc['title']}{inf_tag} | "
            f"SMEM={kc['est_smem_kb']:.1f}/{kc['smem_limit_kb']:.0f}KB regs~{kc['est_regs_per_thread']} "
            f"occ~{kc['est_occupancy_pct']:.0f}% ({kc['register_spill_risk']}) | {kc['T_fused_us']:.1f} us"
        )
    if a.backward:
        bwd_kernels = bp.get("backward_kernels") or []
        saved_acts = bp.get("saved_activations") or []
        tsum = bp.get("training_step_summary")
        acyclic_flag = tsum.get("all_kernels_acyclic", True) if isinstance(tsum, dict) else True
        print(f"\n[Backward Blueprint] {len(bwd_kernels)} kernels (recompute={recompute_policy}, acyclic={acyclic_flag})")
        for bk in bwd_kernels:
            role = bk.get("bwd_role", "bwd")
            crit = "crit" if bk.get("critical_path", True) else "parallel"
            ov = f" || {bk['overlappable_with']}" if bk.get("overlappable_with") else ""
            inf_tag = " [INFEASIBLE]" if bk.get("infeasible") else ""
            print(
                f"  {bk['kernel_id']:<10} [{bk['backend']:<22}] {bk['title']} ({role}, {crit}{ov}){inf_tag} | "
                f"SMEM={bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.0f}KB regs~{bk['est_regs_per_thread']} "
                f"occ~{bk['est_occupancy_pct']:.0f}% ({bk['register_spill_risk']}) | {bk['T_fused_us']:.1f} us"
            )
        if isinstance(tsum, dict):
            budget_str = ""
            b_val = tsum.get("memory_budget_mb")
            if b_val is not None:
                b_fmt = f"{b_val:.2f}" if float(b_val) >= 0.01 else f"{float(b_val):.4g}"
                budget_str = f" | budget={b_fmt} MB (exceeded={tsum.get('memory_budget_exceeded', False)})"
            print(
                f"  [Saved Activations] store_all={tsum['saved_activations_store_all_mb']:.3f} MB -> "
                f"planned={tsum['saved_activations_planned_mb']:.3f} MB "
                f"(saved={tsum['activation_memory_saved_mb']:.3f} MB, extra_recompute={tsum['recompute_extra_gflop']:.4f} GF)"
                f"{budget_str}"
            )
            for sa in saved_acts:
                sh = "x".join(str(d) for d in (sa.get("shape") or ())) or "scalar"
                mb = float(sa.get("bytes", 0.0)) / 1e6
                print(f"    - {sa['tensor_id']} [{sh}] ({mb:.3f} MB): {sa['decision']} ({sa.get('reason', '')})")
            print(
                f"  [Joint Step Summary] HBM {tsum['total_hbm_unfused_mb']:.2f} -> {tsum['total_hbm_fused_mb']:.2f} MB "
                f"({tsum['total_hbm_reduction_x']:.2f}x) | "
                f"dX_crit={tsum['t_bwd_dx_critical_us']:.1f} us | dW_par={tsum['t_bwd_dw_parallel_us']:.1f} us | "
                f"bwd serial(dX+dW)={tsum['t_bwd_fused_serial_us']:.1f} us | "
                f"overlapped(dX||dW)={tsum['t_bwd_fused_overlapped_us']:.1f} us | "
                f"step {tsum['t_step_unfused_us']:.1f} -> {tsum['t_step_fused_us']:.1f} us ({tsum['est_step_speedup_x']:.2f}x)"
            )
    print("\n```mermaid\n" + bp["mermaid"] + "\n```")
    if a.emit_tensorlean:
        tl = bp.get("tensorlean_spec") or bp.get("tensorlean")
        if tl:
            print("\n```lean\n" + str(tl).rstrip() + "\n```")


def _cmd_verify_ptx(argv: list[str]) -> None:
    import math
    from pathlib import Path

    from .cli import load_target
    from .devices import GPU_PRESETS
    from .ptx_verify import _normalize_fp_dtype, is_ptx_file_path, verify_ptx_kernel, verify_triton_kernel

    p = argparse.ArgumentParser(
        prog="proofline verify-ptx",
        description="Static/symbolic PTX & Triton kernel verification (HB/sync/race/deadlock, Z3 bounds, FP round-off).",
    )
    p.add_argument("target", help="'.ptx' file path OR 'file.py:triton_kernel' / 'module:kernel'")
    p.add_argument("--arch", default=None, help="Target GPU arch (e.g. 'sm_90a', 'sm_100a', 'sm_120') or preset")
    p.add_argument("--max-dim", type=int, default=131072, help="Symbolic dimension bound for Z3 index/loop checks")
    p.add_argument("--dtype", default="bf16", help="Element dtype (bf16|fp16|fp32|fp8|tf32)")
    p.add_argument("--rtol", type=float, default=None, help="Relative numerical specification tolerance")
    p.add_argument("--atol", type=float, default=None, help="Absolute numerical specification tolerance")
    p.add_argument("--tol-mode", choices=("allclose", "scaled", "equal"), default=None, help="Tolerance comparison mode")
    p.add_argument("--input-bound", type=float, default=6.0, help="Bounded input magnitude [-B, B] for FP error bounds")
    p.add_argument("--no-z3", action="store_true", help="Disable Z3 symbolic offset/loop checks")
    p.add_argument("--perf", action="store_true", help="Also run static PTX performance/pipeline/spill audit")
    p.add_argument("--ptxas-log", default=None, help="Optional ptxas --verbose output file for COMPILED register/spill audit")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    p.add_argument("--strict", action="store_true", help="Exit 1 on high-severity findings or fail/parse_error status")
    a = p.parse_args(argv)

    if a.max_dim <= 0:
        raise ValueError(f"--max-dim must be > 0, got {a.max_dim}")
    _normalize_fp_dtype(str(a.dtype), "--dtype")
    if not math.isfinite(a.input_bound) or a.input_bound <= 0.0:
        raise ValueError(f"--input-bound must be finite and > 0, got {a.input_bound}")
    if a.rtol is not None and (not math.isfinite(a.rtol) or a.rtol < 0.0):
        raise ValueError(f"--rtol must be finite and >= 0, got {a.rtol}")
    if a.atol is not None and (not math.isfinite(a.atol) or a.atol < 0.0):
        raise ValueError(f"--atol must be finite and >= 0, got {a.atol}")

    spec_tol: dict[str, Any] | None = None
    if a.rtol is not None or a.atol is not None or a.tol_mode is not None:
        spec_tol = {}
        if a.tol_mode is not None:
            spec_tol["mode"] = a.tol_mode
        if a.rtol is not None:
            spec_tol["rtol"] = float(a.rtol)
        if a.atol is not None:
            spec_tol["atol"] = float(a.atol)

    target_str = str(a.target).strip()
    if not target_str or "\x00" in target_str:
        raise ValueError("target must be a non-empty '.ptx' path or 'file.py:kernel' spec")

    preset_by_low = {k.lower(): k for k in GPU_PRESETS}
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

    use_z3 = not a.no_z3
    is_ptx_file = is_ptx_file_path(target_str)
    s_ptx = target_str.lstrip()
    while True:
        if s_ptx.startswith("/*"):
            end_c = s_ptx.find("*/", 2)
            if end_c < 0:
                break
            s_ptx = s_ptx[end_c + 2 :].lstrip()
        elif s_ptx.startswith("//"):
            nl_c = s_ptx.find("\n")
            if nl_c < 0:
                s_ptx = ""
                break
            s_ptx = s_ptx[nl_c + 1 :].lstrip()
        else:
            break
    is_raw_ptx = (
        not is_ptx_file
        and (
            "\n" in target_str
            or "\r" in target_str
            or s_ptx.startswith((".version", ".target", ".entry", ".visible", ".func", ".address_size"))
        )
    )
    if is_ptx_file or is_raw_ptx:
        if is_ptx_file:
            if not os.path.isfile(target_str):
                raise ValueError(f"PTX file not found: {target_str!r}")
            try:
                ptx_src = Path(target_str).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"cannot read PTX file {target_str!r}: {exc}") from exc
        else:
            ptx_src = target_str
        ptx_arch = a.arch
        if ptx_arch is not None:
            p_key = preset_by_low.get(ptx_arch.strip().lower())
            if p_key is not None and str(GPU_PRESETS[p_key].arch).startswith("sm"):
                ptx_arch = GPU_PRESETS[p_key].arch
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            rep = verify_ptx_kernel(
                ptx_src,
                arch=ptx_arch,
                spec_tol=spec_tol,
                max_dim=a.max_dim,
                use_z3=use_z3,
                input_bound=a.input_bound,
            )
            if a.perf or a.ptxas_log:
                from .ptx_perf import audit_ptx_performance

                rep["perf_audit"] = audit_ptx_performance(
                    ptx_src, arch=ptx_arch, ptxas_log=a.ptxas_log
                )
    else:
        if a.perf or a.ptxas_log:
            raise ValueError("--perf and --ptxas-log currently require a '.ptx' file or raw PTX target (not a Python Triton target)")
        triton_gpu = a.arch
        if triton_gpu is not None:
            low_arch = triton_gpu.strip().lower()
            if low_arch in sm_to_preset:
                triton_gpu = sm_to_preset[low_arch]
            elif low_arch in preset_by_low:
                triton_gpu = preset_by_low[low_arch]
            _parse_gpu_spec(triton_gpu)
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            fn = load_target(target_str)
            rep = verify_triton_kernel(
                fn,
                dtype=a.dtype,
                gpu=triton_gpu,
                max_dim=a.max_dim,
                use_z3=use_z3,
                spec_tol=spec_tol,
                input_bound=a.input_bound,
            )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    else:
        status = rep.get("status", "unknown")
        arch_lbl = rep.get("target_arch") or rep.get("arch") or rep.get("device") or a.arch or "auto"
        findings = rep.get("findings") or rep.get("warnings") or []
        print(
            f"[Verify-PTX] {target_str} (arch={arch_lbl}) | status={status} | "
            f"findings={len(findings)} | z3={'on' if use_z3 else 'off'}"
        )
        for item in findings:
            if isinstance(item, dict):
                sev = str(item.get("severity", "info")).upper()
                code = str(item.get("code", item.get("bug_class", "CHECK")))
                msg = str(item.get("message", item.get("detail", "")))
                print(f"  [{sev} {code}] {msg}")
            else:
                print(f"  - {item}")
        perf_rep = rep.get("perf_audit")
        if isinstance(perf_rep, dict):
            print(
                f"[Perf-Audit] arch={perf_rep.get('target_arch')} | kernels={perf_rep.get('n_kernels')} | "
                f"findings={perf_rep.get('n_findings')} (high={perf_rep.get('high_severity_count')})"
            )
            for pf in perf_rep.get("findings") or []:
                print(f"  [{str(pf.get('severity', 'info')).upper()} {pf.get('code')}] {pf.get('message')}")
                if pf.get("fix"):
                    print(f"    Fix: {pf['fix']}")

    if a.strict:
        perf_rep = rep.get("perf_audit") if isinstance(rep.get("perf_audit"), dict) else {}
        findings = [
            *(rep.get("findings") or []),
            *(rep.get("warnings") or []),
            *(perf_rep.get("findings") or []),
        ]
        has_high = any(
            isinstance(f, dict) and str(f.get("severity", "")).lower() in ("high", "critical", "error")
            for f in findings
        )
        incomplete = (
            (rep.get("analysis_complete") is False)
            or (isinstance(rep.get("ptx_audit"), dict) and rep["ptx_audit"].get("analysis_complete") is False)
            or any(
                isinstance(k, dict) and k.get("analysis_complete") is False for k in (rep.get("kernels") or [])
            )
        )
        if rep.get("status") in ("fail", "parse_error", "inconclusive") or has_high or incomplete:
            raise SystemExit(1)


def _cmd_calibrate(argv: list[str]) -> None:
    from .calibrate import main as cal_main
    from .ecosystem import format_profile_submission

    if "--submit" in argv:
        p = argparse.ArgumentParser(prog="proofline calibrate", description="Format hardware profile for community submission.")
        p.add_argument("--submit", required=True, metavar="PROFILE_JSON")
        p.add_argument("--json", action="store_true")
        a = p.parse_args(argv)
        sub = format_profile_submission(a.submit)
        if a.json:
            print(json.dumps(sub, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(sub["github_markdown"])
            print(f"Submit URL: {sub['submit_url']}")
        return
    cal_main(argv)


def _cmd_lint_triton(argv: list[str]) -> None:
    from .cli import load_target
    from .ecosystem import lint_triton_kernel

    p = argparse.ArgumentParser(prog="proofline lint-triton", description="Static pre-GPU audit for a @triton.jit kernel.")
    p.add_argument("target", help="'file.py:kernel_fn' or 'module:kernel_fn'")
    p.add_argument("--grid", default="128", help="Comma-separated launch grid dims, e.g. '256' or '16,16'")
    p.add_argument("--block", default="", help="Comma-separated BLOCK overrides, e.g. 'BLOCK_M=128,BLOCK_N=128,BLOCK_K=32'")
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    gpu, _ = _parse_gpu_spec(a.gpu)
    grid_t = tuple(max(1, int(x.strip())) for x in a.grid.split(",") if x.strip())
    blocks: dict[str, int] = {}
    if a.block.strip():
        for part in a.block.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                blocks[k.strip()] = int(v.strip())
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        fn = load_target(a.target)
        rep = lint_triton_kernel(fn, grid=grid_t, block_sizes=blocks or None, dtype=a.dtype, gpu=gpu)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    print(
        f"[Triton Lint] {rep['kernel']} on {rep['device']} ({rep['dtype']}): "
        f"grid={rep['n_programs']} ({rep['waves']} waves, fill={rep['wave_efficiency']*100:.1f}%) | "
        f"SMEM={rep['est_smem_kb']:.1f}/{rep['smem_limit_kb']:.0f} KB | "
        f"AI={rep['arithmetic_intensity']:.1f} vs ridge={rep['device_ridge_ai']:.1f} | "
        f"floor={rep['T_floor_us']:.2f} us ({rep['binding']})"
    )
    for w in rep["warnings"]:
        print(f"  [{w['severity'].upper()} {w['code']}] {w['message']}")


def _cmd_optimize(argv: list[str]) -> None:
    from .cli import _instantiate_model, parse_input_spec
    from .optimizer import VALID_DEPTHS, format_optimization_plan, optimize_module

    p = argparse.ArgumentParser(
        prog="proofline optimize",
        description=(
            "Multi-layer zero-GPU low-level optimization planner: tensor layout/coalescing, "
            "SMEM bank-conflict swizzle, competitive tile/Split-K/Stream-K solver, counterfactual "
            "Pareto plans, optional Z3 schedule certificates, and narrowed Triton autotune configs."
        ),
    )
    p.add_argument("target", help="'file.py:Class(k=v)' or 'module:factory' for a PyTorch nn.Module")
    p.add_argument("--input", required=True, help="Input shape/spec e.g. '1,256,512' or '2,64,128,128'")
    p.add_argument("--gpu", default="rtx5090_measured", help="Target GPU preset or calibrated JSON")
    p.add_argument("--dtype", default="bf16", help="Element dtype (bf16|fp16|fp32|fp8|tf32)")
    p.add_argument("--depth", choices=VALID_DEPTHS, default="warp", help="Analysis depth (graph|kernel|warp|instruction)")
    p.add_argument("--top-k", type=int, default=3, help="Top-K candidate schedules per heavy GEMM/Conv")
    p.add_argument("--train", action="store_true", help="Analyze training forward graph (eval_mode=False)")
    p.add_argument("--backward", action="store_true", help="Include joint forward+backward blueprint & rematerialization")
    p.add_argument("--recompute", choices=("auto", "store_all", "recompute_cheap"), default=None, help="Activation rematerialization policy (requires --backward)")
    p.add_argument("--mem-budget-mb", type=float, default=None, help="Activation memory budget in MB (requires --backward)")
    p.add_argument("--max-regs", type=int, default=128, help="Register pressure guardrail (regs/thread, 1..255)")
    p.add_argument("--emit-triton", action="store_true", help="Emit narrowed @triton.autotune configs & parity/bench harness")
    p.add_argument("--z3", action="store_true", help="Run Z3 SMT discrete schedule feasibility certificate")
    p.add_argument("--ptx", default=None, help="Optional .ptx file to run static instruction/pipeline audit")
    p.add_argument("--ptxas-log", default=None, help="Optional ptxas --verbose output file for COMPILED register/spill audit")
    p.add_argument("--inductor-code", default=None, help="Optional TorchInductor output_code.py / debug dir")
    p.add_argument("--from-trace", default=None, help="Optional Chrome trace JSON for baseline profiler trace observations")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    a = p.parse_args(argv)

    if a.top_k <= 0 or a.top_k > 20:
        raise ValueError(f"--top-k must be in [1, 20], got {a.top_k}")
    if a.max_regs <= 0 or a.max_regs > 255:
        raise ValueError(f"--max-regs must be in [1, 255], got {a.max_regs}")
    if a.recompute is not None and not a.backward:
        raise ValueError("--recompute requires --backward")
    if a.mem_budget_mb is not None:
        if not math.isfinite(a.mem_budget_mb) or a.mem_budget_mb <= 0.0:
            raise ValueError(f"--mem-budget-mb must be finite and > 0, got {a.mem_budget_mb!r}")
        if not a.backward:
            raise ValueError("--mem-budget-mb requires --backward")

    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        gpu, _ = _parse_gpu_spec(a.gpu)
        inp = parse_input_spec(a.input)
        with _suppress_faketensor_logs():
            _lbl, model = _instantiate_model(a.target, meta_init=True)
            rep = optimize_module(
                model,
                inp,
                gpu=gpu,
                dtype=a.dtype,
                depth=a.depth,
                top_k=a.top_k,
                eval_mode=not (a.train or a.backward),
                include_backward=bool(a.backward),
                recompute_policy=a.recompute or "auto",
                memory_budget_mb=a.mem_budget_mb,
                max_regs_per_thread=a.max_regs,
                emit_triton=bool(a.emit_triton),
                use_z3=bool(a.z3),
                ptx_source=a.ptx,
                ptxas_log=a.ptxas_log,
                inductor_code=a.inductor_code,
                trace_json=a.from_trace,
            )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_optimization_plan(rep))


def run_subcommand(argv: list[str]) -> bool:
    """Dispatch `argv` if `argv[0]` is a known verb subcommand. Returns True if handled."""
    if not argv or argv[0] not in KNOWN_SUBCOMMANDS:
        return False
    cmd, rest = argv[0], argv[1:]
    if cmd == "check":
        _cmd_check(rest)
    elif cmd == "fit":
        _cmd_fit(rest)
    elif cmd == "diff":
        _cmd_diff(rest)
    elif cmd == "gap":
        _cmd_gap(rest)
    elif cmd == "plan":
        _cmd_plan(rest)
    elif cmd == "blueprint":
        _cmd_blueprint(rest)
    elif cmd == "optimize":
        _cmd_optimize(rest)
    elif cmd == "verify-ptx":
        _cmd_verify_ptx(rest)
    elif cmd == "calibrate":
        _cmd_calibrate(rest)
    elif cmd == "lint-triton":
        _cmd_lint_triton(rest)
    elif cmd == "mcp":
        from .mcp_server import serve_mcp_stdio

        serve_mcp_stdio()
    return True
