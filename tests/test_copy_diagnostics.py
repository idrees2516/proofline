"""CPU-only controls for graph-level caveats and measured device copies."""
import json
from dataclasses import replace

import pytest
import torch

from examples.expert_roofline import estimate, expert_cost
from examples.mask_variants import MaskedFill, Where
from proofline import GPU_PRESETS, analyze, attribute_from_profiler_trace
from proofline.cli import main
from proofline.reporting import diff_reports, format_diff_markdown


def _event(cat, name, ts, dur, **args):
    return dict(ph="X", cat=cat, name=name, ts=ts, dur=dur, args=args)


def _copy(ts, dur, **args):
    return _event("gpu_memcpy", "Memcpy DtoD (Device -> Device)", ts, dur, **args)


def _read(tmp_path, events):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return attribute_from_profiler_trace(path)


def test_copies_are_a_subset_of_busy_time(tmp_path):
    # Two overlapping copies [1, 7] and [5, 9], with a kernel on [3, 6].
    rep = _read(tmp_path, [
        _copy(1, 6, bytes=256), _copy(5, 4, bytes=128),
        _event("kernel", "pointwise", 3, 3),
        _event("gpu_memcpy", "Memcpy HtoD", 9, 1, bytes=1024),
        _event("cuda_runtime", "cudaMemcpyDtoDAsync", 0, 12),
        _event("cpu_op", "Memcpy DtoD", 0, 14),
    ])
    assert rep["device_to_device_copies"] == {
        "events_in_window": 2, "payload_bytes_in_window": 384,
        "busy_us_per_step": 8, "overlap_with_other_gpu_work_us_per_step": 3,
        "exclusive_us_per_step": 5,
    }
    assert rep["T_gpu_busy_us"] == 9
    assert len(rep["buckets_us"]) == 5  # existing host/gap alternatives plus three model terms


def test_step_clipping_and_unknown_payload(tmp_path):
    steps = [_event("user_annotation", f"ProfilerStep#{i}", s, 10)
             for i, s in enumerate((0, 10, 40))]
    rep = _read(tmp_path, [_copy(15, 30, bytes=256), _copy(22, 6, bytes=2048), *steps])
    assert rep["steps_averaged"] == 3
    assert rep["T_wall_measured_us"] == 10
    assert rep["T_gpu_busy_us"] == 3.333
    info = rep["device_to_device_copies"]
    assert info["events_in_window"] == 1
    assert info["payload_bytes_in_window"] is None
    assert info["exclusive_us_per_step"] == 3.333
    assert rep["top_gpu_kernels"][0]["gpu_time_us_per_step"] == 3.333
    outside = _read(tmp_path, [_copy(25, 2), *steps])
    assert outside["T_gpu_busy_us"] == 0
    assert outside["device_to_device_copies"]["events_in_window"] == 0
    assert not outside["top_gpu_kernels"]


def test_trace_cli_does_not_guess_bytes(tmp_path, capsys):
    path = tmp_path / "trace.json"
    events = [_event("gpu_memcpy", "Memcpy D2D", 10, 334.044),
              _event("kernel", "fill", 350, 413.595)]
    path.write_text(json.dumps(events), encoding="utf-8")
    main(["gap", "--from-trace", str(path), "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["device_to_device_copies"]["payload_bytes_in_window"] is None
    assert rep["device_to_device_copies"]["busy_us_per_step"] == 334.044
    assert rep["T_gpu_busy_us"] == 747.639


def test_masked_fill_static_warning_does_not_charge_a_copy():
    class InPlace(MaskedFill):
        def forward(self, scores):
            return scores.masked_fill_(self.mask, -torch.inf)

    shape = (1, 2, 32, 32)
    x = torch.randn(shape)
    a, b = MaskedFill(32), Where(32)
    assert torch.equal(a(x), b(x))
    gpu = GPU_PRESETS["rtx5090_measured"]
    baseline, other, inplace = [analyze(mod, shape, gpu, dtype="bf16")
                                for mod in (a, b, InPlace(32))]
    assert all(r["ok"] for r in (baseline, other, inplace))
    assert not other["runtime_caveats"] and not inplace["runtime_caveats"]
    assert len(baseline["runtime_caveats"]) == 1
    # The warning must leave staged timing and gate arithmetic alone.
    d = diff_reports(baseline, other, max_regression_pct=5)
    assert d["gate_passed"]
    assert "masked_fill" in format_diff_markdown(d)
    assert diff_reports(baseline, baseline)["runtime_caveats"] == baseline["runtime_caveats"]


def test_same_expert_crosses_measured_ridges():
    cost = expert_cost(192, 5120, 2304)
    assert cost.W / cost.Q == pytest.approx(181.89473684)
    base = GPU_PRESETS["rtx_pro_6000"]
    mobile = estimate(cost, replace(base, F=269e12, BW=1641e9))
    server = estimate(cost, replace(base, F=335.5e12, BW=1530.5e9))
    assert (mobile["binding"], server["binding"]) == ("compute", "memory")
    assert mobile["floor_us"] == pytest.approx(50.52, abs=0.005)
    assert server["floor_us"] == pytest.approx(48.81, abs=0.005)
    with pytest.raises(ValueError):
        expert_cost(0, 5120, 2304)
