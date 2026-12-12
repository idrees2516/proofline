"""
recurrent_and_gap -- Weight-shared recurrent L2 residency + free planning batch budget,
                     2D parametric bottleneck phase surfaces, and offline/live Measured-vs-Roofline
                     4-bucket latency attribution bridge.

Designed for three practical workflows:
  1. Weight-shared recurrent world models & post-hoc trajectory planning (`analyze_recurrent_rollout`):
     Detects multi-step parameter reuse (`for k in range(T): z = step(z, c)`), separates cold step-0
     HBM weight load from steps `1..T-1` L2-cache resident streaming, quantifies `CUDAGraph` speedup
     over Python eager dispatch, and computes the **free planning candidate batch size `B_free`**
     (how many counterfactual trajectories can be evaluated in parallel within `latency_tolerance`
     of `B=1` before transitioning from launch/L2-bound to Tensor-Core compute-bound).
  2. 2D Parametric Bottleneck Phase Surface (`sweep_2d_phase_surface`):
     Evaluates `(T_stage_fwd_us, T_stage_l2_recurrent_us, binding, arithmetic_intensity)` across
     2D problem scales such as `(n_points, n_edges)` for 3D point-cloud graphs or `(steps_T, batch_B)`.
  3. 4-Bucket Measured-vs-Roofline Attribution Bridge (`attribute_from_profiler_trace`, `profile_live_gap`):
     Reads an offline `torch.profiler` Chrome trace JSON (e.g., exported from Colab `L4/T4` with zero
     local GPU) or runs a 5-second idle-gated local GPU check, decomposing real wall-clock latency into:
       (1) Python / Host Launch & Stream Sync Bubble (`T_wall - T_gpu_busy` or `T_eager - T_cudagraph`),
       (2) Unfused HBM Spill & Algebraic Redundancy (`T_stage_raw - T_canonical_stage`),
       (3) Kernel Micro-Efficiency Gap (`T_gpu_busy - T_stage_raw`, plus Top-5 slowest kernels),
       (4) Idealized Canonical Model Floor (`T_canonical_stage`).
"""

from __future__ import annotations

from bisect import bisect_right
import json
import numbers
import os
import pathlib
import re
import subprocess
import time
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .canonical import canonical_report
from .custom_ops import materialize_meta_inputs
from .devices import GPU, GPU_PRESETS
from .meter import _parse_dtype, analyze


def _scale_batch_spec(input_spec: Any, batch_size: int) -> Any:
    """Replace leading batch dimension `shape[0]` across tensor/shape specs."""
    if torch.is_tensor(input_spec):
        if input_spec.dim() == 0:
            return input_spec
        return torch.empty((int(batch_size), *input_spec.shape[1:]), device="meta", dtype=input_spec.dtype)
    if isinstance(input_spec, (tuple, list)) and input_spec and all(isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in input_spec):
        return (int(batch_size), *(int(d) for d in input_spec[1:]))
    if isinstance(input_spec, tuple):
        if len(input_spec) == 2 and isinstance(input_spec[0], (tuple, list)) and isinstance(input_spec[1], dict):
            return (
                tuple(_scale_batch_spec(v, batch_size) for v in input_spec[0]),
                {k: _scale_batch_spec(v, batch_size) for k, v in input_spec[1].items()},
            )
        return tuple(_scale_batch_spec(v, batch_size) for v in input_spec)
    if isinstance(input_spec, list):
        return [_scale_batch_spec(v, batch_size) for v in input_spec]
    if isinstance(input_spec, dict):
        return {k: _scale_batch_spec(v, batch_size) for k, v in input_spec.items()}
    return input_spec


class _UnrolledStepWrapper(nn.Module):
    """Unroll a single-step state module `steps` times, threading tensor/tuple/dict state."""

    def __init__(self, step_mod: nn.Module, steps: int) -> None:
        super().__init__()
        self.step_mod = step_mod
        self.steps = max(1, int(steps))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        state: Any = self.step_mod(*args, **kwargs)
        for _ in range(1, self.steps):
            if isinstance(state, tuple):
                state = self.step_mod(*state)
            elif isinstance(state, dict):
                state = self.step_mod(**state)
            else:
                state = self.step_mod(state)
        return state


def analyze_recurrent_rollout(
    model: nn.Module,
    input_spec_or_fn: Any,
    gpu: GPU | None = None,
    *,
    steps: int | None = None,
    dtype: Any = "bf16",
    batch_candidates: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    latency_tolerance: float = 1.25,
) -> dict[str, Any]:
    """Analyze weight-shared recurrent L2 reuse, `CUDAGraph` gain, and free planning batch size `B_free`.

    If `steps` (>1) is supplied, `model` is treated as a single-step transition cell and unrolled
    `steps` times automatically; otherwise `model` is assumed to already contain the rollout loop.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    eval_model = _UnrolledStepWrapper(model, steps) if (steps is not None and int(steps) > 1) else model
    cands = sorted({max(1, int(b_sz)) for b_sz in batch_candidates} | {1})
    curve: list[dict[str, Any]] = []
    raw_l2_by_b: dict[int, float] = {}

    for b in cands:
        spec_b = input_spec_or_fn(b) if callable(input_spec_or_fn) else _scale_batch_spec(input_spec_or_fn, b)
        rep = analyze(eval_model, spec_b, device, quiet=True, dtype=dtype)
        is_ok = bool(rep.get("ok", True))
        t_l2_raw = float(rep["T_stage_l2_recurrent_us"])
        if is_ok:
            raw_l2_by_b[b] = t_l2_raw
        curve.append(
            {
                "batch_size": b,
                "ok": is_ok,
                "error": rep.get("error"),
                "T_eager_us": round(float(rep["T_eager_us"]), 3),
                "T_stage_hbm_us": round(float(rep["T_stage_fwd_us"]), 3),
                "T_cudagraph_l2_us": round(t_l2_raw, 3),
                "W_GFLOP": round(float(rep["W_GFLOP"]), 4),
                "Q_fused_MB": round(float(rep["Q_fused_MB"]), 3),
                "l2_recurrent_resident": bool(rep["l2_recurrent_resident"]),
                "binding": rep["binding"],
                "observed_param_reuse_stages": int(rep["max_param_reuse_steps"]),
                "max_param_reuse_steps": int(steps) if (steps is not None and int(steps) > 1) else int(rep["max_param_reuse_steps"]),
                "repeated_param_MB": round(float(rep["repeated_param_MB"]), 3),
                "host_sync_ops": rep["host_sync_ops"],
                "dynamic_ops_used": rep.get("dynamic_ops_used", {}),
            }
        )

    b1 = next(r for r in curve if r["batch_size"] == 1)
    b1_ok = bool(b1["ok"])
    base_l2_raw = max(raw_l2_by_b.get(1, float(b1["T_cudagraph_l2_us"])), 1e-9)
    qualifying = [b for b, t_val in raw_l2_by_b.items() if t_val <= latency_tolerance * base_l2_raw]
    free_batch = max(qualifying) if qualifying else 1

    cudagraph_compatible: bool | None = (
        (len(b1["host_sync_ops"]) == 0 and len(b1["dynamic_ops_used"]) == 0) if b1_ok else None
    )
    return {
        "ok": b1_ok,
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": str(dtype),
        "explicit_rollout_steps": int(steps) if steps is not None else None,
        "max_param_reuse_steps": b1["max_param_reuse_steps"],
        "observed_param_reuse_stages": b1["observed_param_reuse_stages"],
        "l2_recurrent_resident_b1": b1["l2_recurrent_resident"],
        "repeated_param_saved_MB_b1": b1["repeated_param_MB"],
        "cudagraph_compatible": cudagraph_compatible,
        "cudagraph_blockers": {**b1["host_sync_ops"], **b1["dynamic_ops_used"]},
        "T_eager_b1_us": b1["T_eager_us"],
        "T_cudagraph_l2_b1_us": b1["T_cudagraph_l2_us"],
        "cudagraph_speedup_vs_eager_x": round(float(b1["T_eager_us"]) / base_l2_raw, 2) if b1_ok else None,
        "free_planning_batch_size": free_batch,
        "latency_tolerance_ratio": latency_tolerance,
        "batch_curve": [r for r in curve if r["batch_size"] in set(batch_candidates) or r["batch_size"] == 1],
    }


def sweep_2d_phase_surface(
    model: nn.Module,
    input_builder: Callable[[Any, Any], Any],
    *,
    x_name: str,
    x_vals: Sequence[Any],
    y_name: str,
    y_vals: Sequence[Any],
    gpu: GPU | None = None,
    dtype: Any = "bf16",
) -> dict[str, Any]:
    """Sweep a 2D parameter grid (e.g. `n_points` x `n_edges` or `steps_T` x `batch_B`) on zero GPUs."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    grid_rows: list[dict[str, Any]] = []
    transitions: list[str] = []

    prev_binding_by_y: dict[Any, tuple[Any, str]] = {}
    for xv in x_vals:
        row_prev_b: tuple[Any, str] | None = None
        for yv in y_vals:
            try:
                spec = input_builder(xv, yv)
                rep = analyze(model, spec, device, quiet=True, dtype=dtype)
                ok = bool(rep.get("ok", True))
                err = rep.get("error")
            except Exception as exc:
                rep = None
                ok = False
                err = repr(exc)[:240]

            if not ok or rep is None:
                grid_rows.append({x_name: xv, y_name: yv, "ok": False, "error": err, "binding": "error"})
                continue

            bnd = str(rep["binding"])
            if row_prev_b is not None and bnd != row_prev_b[1]:
                transitions.append(f"{x_name}={xv}: {row_prev_b[1]} -> {bnd} ({y_name}: {row_prev_b[0]} -> {yv})")
            row_prev_b = (yv, bnd)
            if yv in prev_binding_by_y and prev_binding_by_y[yv][1] != bnd:
                prev_x, prev_b = prev_binding_by_y[yv]
                transitions.append(f"{y_name}={yv}: {prev_b} -> {bnd} ({x_name}: {prev_x} -> {xv})")
            prev_binding_by_y[yv] = (xv, bnd)
            grid_rows.append(
                {
                    x_name: xv,
                    y_name: yv,
                    "ok": True,
                    "error": None,
                    "T_stage_fwd_us": round(float(rep["T_stage_fwd_us"]), 3),
                    "T_stage_l2_recurrent_us": round(float(rep["T_stage_l2_recurrent_us"]), 3),
                    "W_GFLOP": round(float(rep["W_GFLOP"]), 4),
                    "Q_fused_MB": round(float(rep["Q_fused_MB"]), 3),
                    "arithmetic_intensity": round(float(rep["arithmetic_intensity"]), 2),
                    "binding": bnd,
                }
            )

    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "x_name": x_name,
        "y_name": y_name,
        "grid": grid_rows,
        "regime_transitions": transitions,
    }


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    clean = sorted((float(s), float(e)) for s, e in intervals if e > s)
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


def _merge_intervals_us(intervals: list[tuple[float, float]]) -> tuple[float, float]:
    """Return `(total_union_busy_us, span_wall_us)` from `(start_us, end_us)` intervals."""
    merged = _merge_intervals(intervals)
    if not merged:
        return 0.0, 0.0
    busy = sum(e - s for s, e in merged)
    return busy, max(0.0, merged[-1][1] - merged[0][0])


def _intersect_intervals(a_ivs: list[tuple[float, float]], b_ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a_ivs) and j < len(b_ivs):
        s = max(a_ivs[i][0], b_ivs[j][0])
        e = min(a_ivs[i][1], b_ivs[j][1])
        if e > s:
            out.append((s, e))
        if a_ivs[i][1] < b_ivs[j][1]:
            i += 1
        else:
            j += 1
    return out


_DTOD_NAME = re.compile(r"\b(?:dtod|d2d|device\s*(?:->|to)\s*device)\b", re.IGNORECASE)


def _step_windows(events: list[Any]) -> list[tuple[float, float]]:
    """Keep adjacent iterations distinct for averaging. Merge only to clip events."""
    windows = []
    for ev in events:
        if (not isinstance(ev, dict) or ev.get("ph") != "X"
                or str(ev.get("cat", "")).lower() not in ("user_annotation", "cpu_op")
                or not str(ev.get("name", "")).startswith("ProfilerStep")):
            continue
        start, dur = float(ev.get("ts", 0)), float(ev.get("dur", 0))
        if dur > 0:
            windows.append((start, start + dur))
    return windows


def attribute_from_profiler_trace(
    trace_json_path: str | os.PathLike[str],
    model: nn.Module | None = None,
    example_input: Any = None,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    n_steps_in_trace: int | None = None,
) -> dict[str, Any]:
    """Offline zero-GPU 4-bucket latency attribution from a `torch.profiler` Chrome trace JSON."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    raw = json.loads(pathlib.Path(trace_json_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        events = raw
    elif isinstance(raw, dict):
        ev_cand = raw.get("traceEvents", [])
        events = ev_cand if isinstance(ev_cand, list) else []
    else:
        raise ValueError(f"Unsupported Chrome trace JSON root type {type(raw).__name__}")

    steps_raw = _step_windows(events)
    merged_steps = _merge_intervals(steps_raw)
    step_ends = [end for _, end in merged_steps]
    steps = max(1, int(n_steps_in_trace) if n_steps_in_trace is not None else len(steps_raw))
    has_step_markers = bool(merged_steps)
    gpu_intervals: list[tuple[float, float]] = []
    copy_intervals: list[tuple[float, float]] = []
    other_intervals: list[tuple[float, float]] = []
    copy_count = 0
    copy_bytes: int | None = 0
    kernel_totals: dict[str, dict[str, float]] = {}

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        if dur <= 0.0:
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", "unknown"))
        is_gpu_kernel = cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel") or (
            "stream" in str(ev.get("tid", "")).lower() and cat not in ("cpu_op", "user_annotation", "python_function")
        )
        if not is_gpu_kernel:
            continue
        spans = [(ts, ts + dur)]
        if has_step_markers:
            # CPU annotations and GPU streams can arrive in any order.
            spans = []
            index = bisect_right(step_ends, ts)
            while index < len(merged_steps) and merged_steps[index][0] < ts + dur:
                left, right = merged_steps[index]
                spans.append((max(left, ts), min(right, ts + dur)))
                index += 1
            if not spans:
                continue
        gpu_intervals.extend(spans)
        rec = kernel_totals.setdefault(name, {"count": 0.0, "total_us": 0.0})
        rec["count"] += 1.0
        rec["total_us"] += sum(e - s for s, e in spans)
        if cat == "gpu_memcpy" and _DTOD_NAME.search(name):
            copy_intervals.extend(spans)
            copy_count += 1
            args = ev.get("args")
            size = args.get("bytes") if isinstance(args, dict) else None
            # A partial time window gives no basis for prorating bytes.
            if spans != [(ts, ts + dur)] or type(size) is not int or size < 0:
                copy_bytes = None
            elif copy_bytes is not None:
                copy_bytes += size
        else:
            other_intervals.extend(spans)

    gpu_busy_tot, wall_tot = _merge_intervals_us(gpu_intervals)
    if has_step_markers:
        wall_tot = sum(e - s for s, e in merged_steps)
    # DtoD time is a subset of busy time, never a fifth additive bucket.
    copies = _merge_intervals(copy_intervals)
    copy_us = sum(e - s for s, e in copies)
    overlap_us = 0.0
    if copies:
        overlap_us = sum(e - s for s, e in _intersect_intervals(copies, _merge_intervals(other_intervals)))

    t_wall_us = wall_tot / steps
    t_gpu_busy_us = gpu_busy_tot / steps
    launch_and_sync_bubble_us = max(0.0, t_wall_us - t_gpu_busy_us)

    has_model = model is not None and example_input is not None
    model_discrepancy_us = 0.0
    if has_model:
        m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
        c_rep = canonical_report(model, example_input, gpu=device, dtype=dtype, phase="forward")
        t_stage_raw_us = float(m_rep["T_stage_l2_recurrent_us"])
        t_canon_raw_us = float(c_rep["T_canonical_stage_us"])
        if t_canon_raw_us > t_gpu_busy_us:
            model_discrepancy_us = t_canon_raw_us - t_gpu_busy_us
        t_canon_clamped = min(t_gpu_busy_us, t_canon_raw_us)
        unfused_and_redundancy_us: float | None = max(0.0, min(t_gpu_busy_us, t_stage_raw_us) - t_canon_clamped)
        kernel_suboptimality_us: float | None = max(0.0, t_gpu_busy_us - max(min(t_gpu_busy_us, t_stage_raw_us), t_canon_clamped))
        canon_bucket_us: float | None = t_canon_clamped
    else:
        t_canon_raw_us = 0.0
        unfused_and_redundancy_us = None
        kernel_suboptimality_us = None
        canon_bucket_us = None

    accum_stream_us = sum(v["total_us"] for v in kernel_totals.values())
    top_kernels = sorted(
        (
            {
                "kernel": k,
                "calls_per_step": round(v["count"] / steps, 2),
                "gpu_time_us_per_step": round(v["total_us"] / steps, 3),
                "share_of_gpu_busy_pct": round(100.0 * v["total_us"] / max(accum_stream_us, 1e-9), 1),
                "stream_concurrency_vs_union": round(v["total_us"] / max(gpu_busy_tot, 1e-9), 3),
            }
            for k, v in kernel_totals.items()
        ),
        key=lambda x: x["gpu_time_us_per_step"],
        reverse=True,
    )[:5]

    return {
        "trace_path": str(trace_json_path),
        "device_model": device.name,
        "has_step_markers": has_step_markers,
        "has_model_baseline": has_model,
        "steps_averaged": steps,
        "T_wall_measured_us": round(t_wall_us, 3),
        "T_gpu_busy_us": round(t_gpu_busy_us, 3),
        "device_to_device_copies": {
            "events_in_window": copy_count,
            "payload_bytes_in_window": copy_bytes,
            "busy_us_per_step": round(copy_us / steps, 3),
            "overlap_with_other_gpu_work_us_per_step": round(overlap_us / steps, 3),
            "exclusive_us_per_step": round(max(0.0, copy_us - overlap_us) / steps, 3),
        },
        "modeled_canonical_floor_unclamped_us": round(t_canon_raw_us, 3) if has_model else None,
        "model_exceeds_measurement_discrepancy_us": round(model_discrepancy_us, 3) if has_model else None,
        "buckets_us": {
            "1_host_launch_and_sync_bubble_us": round(launch_and_sync_bubble_us, 3) if has_step_markers else None,
            "1_intra_gpu_span_idle_us": round(launch_and_sync_bubble_us, 3),
            "2_unfused_spill_and_graph_redundancy_us": round(unfused_and_redundancy_us, 3) if unfused_and_redundancy_us is not None else None,
            "3_kernel_microefficiency_gap_us": round(kernel_suboptimality_us, 3) if kernel_suboptimality_us is not None else None,
            "4_canonical_model_floor_us": round(canon_bucket_us, 3) if canon_bucket_us is not None else None,
        },
        "top_gpu_kernels": top_kernels,
    }


def _check_cuda_idle_gate(device_index: int = 0) -> tuple[bool, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(max(0, int(device_index))),
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0]
        util_s, mem_s = [x.strip() for x in first_line.split(",")[:2]]
        util = int(util_s)
        used_mib = int(mem_s)
        if util > 10 or used_mib > 6500:
            return False, f"CUDA:{device_index} idle gate blocked measurement: util={util}%, used_memory={used_mib} MiB"
        return True, f"CUDA:{device_index} idle OK (util={util}%, used={used_mib} MiB)"
    except Exception as exc:
        return True, f"nvidia-smi check skipped ({exc})"


def _clone_meta_to_live(val: Any, dev: torch.device, tdt: torch.dtype) -> Any:
    if torch.is_tensor(val):
        if val.device.type == "meta":
            if val.is_floating_point():
                return torch.randn(tuple(val.shape), device=dev, dtype=tdt)
            if val.dtype == torch.bool:
                return torch.zeros(tuple(val.shape), device=dev, dtype=torch.bool)
            return torch.zeros(tuple(val.shape), device=dev, dtype=val.dtype)
        dt_use = tdt if val.is_floating_point() else val.dtype
        return val.detach().to(device=dev, dtype=dt_use).clone()
    if isinstance(val, tuple):
        return tuple(_clone_meta_to_live(v, dev, tdt) for v in val)
    if isinstance(val, list):
        return [_clone_meta_to_live(v, dev, tdt) for v in val]
    if isinstance(val, dict):
        return {k: _clone_meta_to_live(v, dev, tdt) for k, v in val.items()}
    return val


def profile_live_gap(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    backend: str | None = None,
    allow_shared_gpu: bool = False,
    iters: int = 25,
) -> dict[str, Any]:
    """Run an idle-gated live Eager vs CUDAGraph measurement and decompose into 4 Roofline buckets."""
    dev_str = backend or (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    dev_obj = torch.device(dev_str)
    dev_idx = int(dev_obj.index) if dev_obj.index is not None else 0
    device = gpu or GPU_PRESETS["rtx5090_measured"]

    if dev_obj.type == "cuda" and not allow_shared_gpu:
        ok, msg = _check_cuda_idle_gate(dev_idx)
        if not ok:
            return {"ok": False, "reason": msg}

    m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
    c_rep = canonical_report(model, example_input, gpu=device, dtype=dtype, phase="forward")
    t_stage_l2_us = float(m_rep["T_stage_l2_recurrent_us"])
    t_canon_raw_us = float(c_rep["T_canonical_stage_us"])

    tdt = _parse_dtype(dtype)
    import copy

    m_run = copy.deepcopy(model).eval().to(device=dev_obj, dtype=tdt)
    pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
    pos_live = _clone_meta_to_live(pos_meta, dev_obj, tdt)
    kw_live = _clone_meta_to_live(kw_meta, dev_obj, tdt)
    call_fn = lambda: m_run(*pos_live, **kw_live)

    def _sync() -> None:
        if dev_obj.type == "cuda":
            torch.cuda.synchronize(dev_obj)
        elif dev_obj.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(3):
            _ = call_fn()
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = call_fn()
        _sync()
        t_eager_us = ((time.perf_counter() - t0) / max(1, iters)) * 1e6

        t_graph_us: float | None = None
        cudagraph_ok = False
        cudagraph_err: str | None = None
        if dev_obj.type == "cuda":
            try:
                pos_g = _clone_meta_to_live(pos_meta, dev_obj, tdt)
                kw_g = _clone_meta_to_live(kw_meta, dev_obj, tdt)
                m_g = copy.deepcopy(model).eval().to(device=dev_obj, dtype=tdt)
                with torch.cuda.device(dev_obj):
                    cap_stream = torch.cuda.Stream(device=dev_obj)
                    cap_stream.wait_stream(torch.cuda.current_stream(dev_obj))
                    with torch.cuda.stream(cap_stream):
                        for _ in range(3):
                            _ = m_g(*pos_g, **kw_g)
                    torch.cuda.current_stream(dev_obj).wait_stream(cap_stream)
                    _sync()
                    g = torch.cuda.CUDAGraph()
                    try:
                        ctx = torch.cuda.graph(g, stream=cap_stream, capture_error_mode="thread_local")
                    except TypeError:
                        ctx = torch.cuda.graph(g, stream=cap_stream)
                    with ctx:
                        _ = m_g(*pos_g, **kw_g)
                    _sync()
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    for _ in range(iters * 2):
                        g.replay()
                    ev_e.record()
                    _sync()
                    t_graph_us = (float(ev_s.elapsed_time(ev_e)) * 1e3) / max(1, iters * 2)
                    cudagraph_ok = True
            except Exception as exc:
                cudagraph_err = repr(exc)[:200]

    ref_gpu_us = t_graph_us if t_graph_us is not None else t_eager_us
    t_canon_clamped = min(ref_gpu_us, t_canon_raw_us)
    b1_dispatch: float | None = max(0.0, t_eager_us - t_graph_us) if t_graph_us is not None else None
    b2_fusion = max(0.0, min(ref_gpu_us, t_stage_l2_us) - t_canon_clamped)
    b3_kernel = max(0.0, ref_gpu_us - max(min(ref_gpu_us, t_stage_l2_us), t_canon_clamped))

    return {
        "ok": True,
        "backend": str(dev_obj),
        "device_model": device.name,
        "cudagraph_captured": cudagraph_ok,
        "cudagraph_error": cudagraph_err,
        "T_eager_measured_us": round(t_eager_us, 3),
        "T_cudagraph_measured_us": round(t_graph_us, 3) if t_graph_us is not None else None,
        "modeled_canonical_floor_unclamped_us": round(t_canon_raw_us, 3),
        "buckets_us": {
            "1_eager_dispatch_overhead_us": round(b1_dispatch, 3) if b1_dispatch is not None else None,
            "2_fusion_and_redundancy_gap_us": round(b2_fusion, 3),
            "3_kernel_microefficiency_gap_us": round(b3_kernel, 3),
            "4_canonical_model_floor_us": round(t_canon_clamped, 3),
        },
    }
