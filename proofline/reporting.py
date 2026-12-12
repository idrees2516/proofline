"""
reporting -- Zero-dependency single-file interactive HTML Roofline/Waterfall reports
             and GitHub-PR Markdown diff + CI regression gate.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Sequence


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _extract_roofline_points(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract scatter points `(label, ai, perf_tflops, time_us, kind)` from analyze/microarch/LLM dicts."""
    pts: list[dict[str, Any]] = []
    stages = payload.get("stages")
    if isinstance(stages, list) and stages:
        for i, st in enumerate(stages[:80]):
            if not isinstance(st, dict):
                continue
            w = float(st.get("W", st.get("flops", 0.0)) or 0.0)
            q = float(st.get("Q", st.get("bytes", 0.0)) or 0.0)
            t_us = float(st.get("T_us", st.get("time_us", st.get("t_stage_us", 0.0))) or 0.0)
            if t_us <= 0.0 and (w > 0.0 or q > 0.0):
                t_us = 1.0
            if q > 0.0 and w > 0.0:
                ai = w / q
                tf = (w / max(t_us * 1e-6, 1e-12)) / 1e12
                pts.append(
                    {
                        "label": str(st.get("name") or st.get("kind") or f"stage_{i}"),
                        "ai": round(ai, 3),
                        "tflops": round(tf, 3),
                        "time_us": round(t_us, 3),
                        "W_GFLOP": round(w / 1e9, 4),
                        "Q_MB": round(q / 1e6, 4),
                        "kind": str(st.get("kind", "stage")),
                    }
                )
    if not pts:
        # Fallback: single aggregate point or Prefill+Decode points
        if "W_prefill_GFLOP" in payload and "Q_prefill_MB" in payload:
            for tag, wk, qk, tk in (
                ("Prefill", "W_prefill_GFLOP", "Q_prefill_MB", "T_prefill_us"),
                ("Decode", "W_decode_total_GFLOP", "Q_decode_total_MB", "T_decode_total_ms"),
            ):
                w = float(payload.get(wk, 0.0) or 0.0) * 1e9
                q = float(payload.get(qk, 0.0) or 0.0) * 1e6
                t_s = (float(payload.get(tk, 0.0) or 0.0) * (1e-3 if tk.endswith("_ms") else 1e-6))
                if w > 0 and q > 0 and t_s > 0:
                    pts.append(
                        {
                            "label": tag,
                            "ai": round(w / q, 3),
                            "tflops": round((w / t_s) / 1e12, 3),
                            "time_us": round(t_s * 1e6, 2),
                            "W_GFLOP": round(w / 1e9, 3),
                            "Q_MB": round(q / 1e6, 3),
                            "kind": tag.lower(),
                        }
                    )
        elif "W_GFLOP" in payload:
            w = float(payload.get("W_GFLOP", 0.0) or 0.0) * 1e9
            q = float(payload.get("Q_fused_MB", payload.get("Q_MB", payload.get("Q_min_MB", 0.0))) or 0.0) * 1e6
            t_us = float(
                payload.get("T_stage_fwd_us", payload.get("T_microarch_us", payload.get("T_abs_floor_us", 1.0))) or 1.0
            )
            if w > 0 and q > 0:
                pts.append(
                    {
                        "label": str(payload.get("model", "model")),
                        "ai": round(w / q, 3),
                        "tflops": round((w / max(t_us * 1e-6, 1e-12)) / 1e12, 3),
                        "time_us": round(t_us, 3),
                        "W_GFLOP": round(w / 1e9, 4),
                        "Q_MB": round(q / 1e6, 4),
                        "kind": str(payload.get("binding", "aggregate")),
                    }
                )
    return pts


def _extract_waterfall_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    presc = payload.get("prescriptions") or payload.get("advice_items") or []
    if isinstance(presc, list):
        for p in presc[:12]:
            if isinstance(p, dict):
                saved = float(p.get("saved_us", p.get("est_saved_us", 0.0)) or 0.0)
                title = str(p.get("title") or p.get("code") or p.get("action") or "optimization")
                items.append(
                    {
                        "code": str(p.get("code", "")),
                        "title": title,
                        "saved_us": round(saved, 2),
                        "detail": str(p.get("detail") or p.get("rationale") or p.get("action") or ""),
                    }
                )
    return items


def render_html_report(
    payload: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
    peak_tflops: float = 195.7,
    bw_gbs: float = 1508.0,
) -> str:
    """Render a zero-dependency, offline interactive HTML Roofline + Waterfall + Table report."""
    rep_title = title or f"Proofline Report — {payload.get('model') or payload.get('device') or 'Analysis'}"
    pts = _extract_roofline_points(payload)
    wf = _extract_waterfall_items(payload)

    # Pick key scalar KPI cards cleanly
    kpi_specs = [
        ("Device", payload.get("device")),
        ("Binding / Wall", payload.get("binding") or payload.get("dominant_wall") or payload.get("decode_bound_by")),
        ("T_stage_fwd (us)", payload.get("T_stage_fwd_us")),
        ("T_abs_floor (us)", payload.get("T_abs_floor_fwd_us") or payload.get("T_abs_floor_us")),
        ("T_microarch (us)", payload.get("T_microarch_us") or payload.get("T_microarch_floor_us")),
        ("TTFT (ms)", payload.get("TTFT_ms")),
        ("TPOT (ms)", payload.get("TPOT_mean_ms")),
        ("Decode (tok/s)", payload.get("decode_tokens_per_sec") or payload.get("best_output_tok_per_s")),
        ("$/1M out tok", payload.get("best_usd_per_1m_output_tokens")),
        ("VRAM Min (GiB)", payload.get("vram_total_min_GiB") or payload.get("vram_total_GiB")),
        ("Fits VRAM?", payload.get("fits_vram")),
    ]
    kpis = []
    for k, v in kpi_specs:
        if v is not None and v != "":
            val_s = f"{v:.3g}" if isinstance(v, float) else str(v)
            kpis.append((k, val_s))

    # Build clean table rows if payload carries economics / sweep / diff rows
    table_rows = (
        payload.get("economics")
        or payload.get("sweep")
        or payload.get("rows")
        or payload.get("metrics")
        or []
    )
    table_html = ""
    if isinstance(table_rows, list) and table_rows and isinstance(table_rows[0], dict):
        cols = [
            c
            for c in table_rows[0].keys()
            if not isinstance(table_rows[0][c], (dict, list)) and not str(c).startswith("_")
        ][:9]
        th = "".join(f"<th>{_esc(c)}</th>" for c in cols)
        trs = []
        for row in table_rows[:40]:
            tds = []
            for c in cols:
                v = row.get(c, "")
                s = f"{v:.3f}" if isinstance(v, float) else str(v)
                tds.append(f"<td>{_esc(s)}</td>")
            trs.append("<tr>" + "".join(tds) + "</tr>")
        table_html = (
            '<section class="card"><h2>Comparison / Sweep Table</h2>'
            f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div></section>'
        )

    caveat_html = "".join(
        f'<p class="card">{_esc(note)}</p>' for note in payload.get("runtime_caveats", [])
    )
    launch_html = ""
    launch = payload.get("launch_configs")
    if isinstance(launch, dict):
        blocks = []
        for k in ("vllm", "sglang", "llama_cpp", "torchrun"):
            if launch.get(k):
                blocks.append(f"<div class='cmd-label'>{_esc(k)}</div><pre class='cmd'>{_esc(launch[k])}</pre>")
        if blocks:
            launch_html = f'<section class="card"><h2>Ready-to-Run Launch Commands</h2>{"".join(blocks)}</section>'

    def _sanitize_json_val(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: _sanitize_json_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_sanitize_json_val(val) for val in v]
        return v

    peak_tf = float(peak_tflops)
    bw_val = float(bw_gbs)
    safe_json = json.dumps(
        {
            "points": _sanitize_json_val(pts),
            "waterfall": _sanitize_json_val(wf),
            "peak_tflops": peak_tf if math.isfinite(peak_tf) else 0.0,
            "bw_gbs": bw_val if math.isfinite(bw_val) else 0.0,
        },
        ensure_ascii=False,
        allow_nan=False,
    ).replace("</", "<\\/")

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-k">{_esc(k)}</div><div class="kpi-v">{_esc(v)}</div></div>'
        for k, v in kpis[:8]
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{_esc(rep_title)}</title>
<style>
:root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --bad:#f85149; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.45; }}
.wrap {{ max-width:1160px; margin:0 auto; display:grid; gap:18px; }}
header {{ display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; border-bottom:1px solid var(--border); padding-bottom:12px; }}
h1 {{ margin:0; font-size:22px; }}
h2 {{ margin:0 0 12px 0; font-size:15px; color:var(--accent); text-transform:uppercase; letter-spacing:.04em; }}
.sub {{ color:var(--muted); font-size:13px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; }}
.kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }}
.kpi-k {{ font-size:12px; color:var(--muted); }}
.kpi-v {{ font-size:19px; font-weight:600; margin-top:4px; word-break:break-word; }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:18px; }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
svg {{ width:100%; height:auto; display:block; }}
#inspector {{ margin-top:10px; font-size:13px; color:var(--muted); min-height:22px; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th,td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--border); white-space:nowrap; }}
th {{ color:var(--muted); font-weight:600; }}
.cmd-label {{ font-size:12px; color:var(--muted); margin-top:10px; text-transform:uppercase; }}
pre.cmd {{ margin:4px 0 0 0; padding:10px 12px; background:#0b0f14; border:1px solid var(--border); border-radius:6px; overflow-x:auto; font-size:12px; color:#c9d1d9; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(rep_title)}</h1>
    <div class="sub">Generated offline by Proofline &middot; Zero-GPU Roofline Report</div>
  </header>
  <section class="kpis">{kpi_html}</section>
  {caveat_html}
  <div class="grid2">
    <section class="card">
      <h2>Interactive Log-Log Roofline</h2>
      <svg id="roofline" viewBox="0 0 560 320"></svg>
      <div id="inspector">Click or hover a point to inspect FLOPs, HBM traffic, and arithmetic intensity.</div>
    </section>
    <section class="card">
      <h2>Optimization Waterfall (Saved us)</h2>
      <svg id="waterfall" viewBox="0 0 560 320"></svg>
    </section>
  </div>
  {launch_html}
  {table_html}
</div>
<script>
const DATA = {safe_json};
(function renderRoofline() {{
  const svg = document.getElementById('roofline');
  const W=560, H=320, padL=54, padR=18, padT=18, padB=40;
  const peak = Math.max(0.1, DATA.peak_tflops);
  const bwTBs = Math.max(0.01, DATA.bw_gbs / 1000.0);
  const ridge = peak / bwTBs;
  const xMin = Math.log10(0.1), xMax = Math.log10(Math.max(1000, ridge * 16));
  const yMin = Math.log10(Math.max(0.01, peak / 1000)), yMax = Math.log10(peak * 2.0);
  const sx = x => padL + ((Math.log10(Math.max(x, 1e-4)) - xMin) / (xMax - xMin)) * (W - padL - padR);
  const sy = y => H - padB - ((Math.log10(Math.max(y, 1e-4)) - yMin) / (yMax - yMin)) * (H - padT - padB);
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, txt) => {{
    const n = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs||{{}})) n.setAttribute(k, v);
    if (txt !== undefined) n.textContent = txt;
    svg.appendChild(n);
    return n;
  }};
  el('rect', {{x:padL, y:padT, width:W-padL-padR, height:H-padT-padB, fill:'#0d1117', stroke:'#30363d'}});
  // Roofline polyline
  const p1x = 0.1, p1y = Math.min(peak, bwTBs * p1x);
  const p2x = ridge, p2y = peak;
  const p3x = Math.pow(10, xMax), p3y = peak;
  el('polyline', {{points:`${{sx(p1x)}},${{sy(p1y)}} ${{sx(p2x)}},${{sy(p2y)}} ${{sx(p3x)}},${{sy(p3y)}}`, fill:'none', stroke:'#58a6ff', 'stroke-width':2.4}});
  el('line', {{x1:sx(ridge), y1:padT, x2:sx(ridge), y2:H-padB, stroke:'#30363d', 'stroke-dasharray':'4,4'}});
  el('text', {{x:sx(ridge)+5, y:padT+14, fill:'#8b949e', 'font-size':11}}, `Ridge ${{ridge.toFixed(1)}} FLOP/B`);
  el('text', {{x:W/2, y:H-8, fill:'#8b949e', 'font-size':11, 'text-anchor':'middle'}}, 'Arithmetic Intensity (FLOP / Byte, log10)');
  el('text', {{x:14, y:H/2, fill:'#8b949e', 'font-size':11, transform:`rotate(-90 14 ${{H/2}})`, 'text-anchor':'middle'}}, 'Attained TFLOP/s (log10)');
  const insp = document.getElementById('inspector');
  (DATA.points || []).forEach(pt => {{
    const cx = Math.min(W-padR-4, Math.max(padL+4, sx(pt.ai)));
    const cy = Math.min(H-padB-4, Math.max(padT+4, sy(pt.tflops)));
    const col = pt.ai < ridge ? '#d29922' : '#3fb950';
    const c = el('circle', {{cx, cy, r:5.5, fill:col, stroke:'#0d1117', 'stroke-width':1.2, style:'cursor:pointer'}});
    const show = () => {{ insp.textContent = `${{pt.label}} | AI=${{pt.ai}} FLOP/B | ${{pt.tflops}} TF/s | ${{pt.time_us}} us | W=${{pt.W_GFLOP}} GF | Q=${{pt.Q_MB}} MB`; }};
    c.addEventListener('mouseenter', show);
    c.addEventListener('click', show);
  }});
}})();
(function renderWaterfall() {{
  const svg = document.getElementById('waterfall');
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, txt) => {{
    const n = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs||{{}})) n.setAttribute(k, v);
    if (txt !== undefined) n.textContent = txt;
    svg.appendChild(n);
    return n;
  }};
  const items = (DATA.waterfall || []).filter(x => x.saved_us > 0).slice(0, 8);
  if (!items.length) {{
    el('text', {{x:280, y:160, fill:'#8b949e', 'font-size':13, 'text-anchor':'middle'}}, 'No graph optimization prescriptions attached (run with --advise).');
    return;
  }}
  const maxV = Math.max(...items.map(x => x.saved_us), 1e-6);
  const barH = 26, gap = 10, left = 210, maxW = 280;
  items.forEach((it, idx) => {{
    const y = 16 + idx * (barH + gap);
    const w = Math.max(4, (it.saved_us / maxV) * maxW);
    const lbl = it.title.length > 28 ? it.title.slice(0, 27) + '…' : it.title;
    el('text', {{x:left-8, y:y+17, fill:'#e6edf3', 'font-size':11, 'text-anchor':'end'}}, lbl);
    el('rect', {{x:left, y, width:w, height:barH, rx:4, fill:'#3fb950'}});
    el('text', {{x:left+w+6, y:y+17, fill:'#8b949e', 'font-size':11}}, `-${{it.saved_us.toFixed(1)}} us`);
  }});
}})();
</script>
</body>
</html>
"""
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc, encoding="utf-8", newline="\n")
    return doc


# ---------------------------------------------------------------------------
# 2. A/B Model/Branch/Hardware Diff & CI Regression Gate
# ---------------------------------------------------------------------------


_DIFF_METRIC_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    # (key, label, unit, higher_is_better)
    ("T_stage_fwd_us", "Stage Fwd Floor", "us", False),
    ("T_stage_train_us", "Stage Train Floor", "us", False),
    ("T_abs_floor_fwd_us", "Abs Fwd Floor", "us", False),
    ("T_abs_floor_us", "Abs Floor", "us", False),
    ("T_microarch_us", "Microarch Floor", "us", False),
    ("T_microarch_floor_us", "Microarch Floor", "us", False),
    ("TTFT_ms", "Prefill TTFT", "ms", False),
    ("TPOT_mean_ms", "Decode TPOT", "ms", False),
    ("decode_tokens_per_sec", "Decode Ceiling", "tok/s", True),
    ("W_GFLOP", "Work (W)", "GFLOP", False),
    ("Q_fused_MB", "HBM Traffic (Q)", "MB", False),
    ("Q_min_MB", "Min HBM (Q_min)", "MB", False),
    ("vram_total_min_GiB", "Min VRAM", "GiB", False),
    ("wave_efficiency", "SM Wave Eff", "ratio", True),
)


def diff_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    max_regression_pct: float | None = None,
    primary_metric: str | None = None,
) -> dict[str, Any]:
    """Compare two Proofline report dicts (PyTorch, ONNX, or LLM) and evaluate an optional CI regression gate."""
    name_a = str(label_a or baseline.get("model") or "baseline")
    name_b = str(label_b or candidate.get("model") or "candidate")

    rows: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for key, label, unit, higher_better in _DIFF_METRIC_SPECS:
        if key in baseline and key in candidate and label not in seen_labels:
            va = baseline.get(key)
            vb = candidate.get(key)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
                fa, fb = float(va), float(vb)
                delta = fb - fa
                delta_pct = (delta / abs(fa) * 100.0) if abs(fa) > 1e-12 else (0.0 if abs(fb) <= 1e-12 else 100.0)
                # Positive `regression_pct` means worse performance
                reg_pct = (-delta_pct) if higher_better else delta_pct
                rows.append(
                    {
                        "key": key,
                        "metric": label,
                        "unit": unit,
                        "baseline": round(fa, 4),
                        "candidate": round(fb, 4),
                        "delta": round(delta, 4),
                        "delta_pct": round(delta_pct, 2),
                        "regression_pct": round(reg_pct, 2),
                        "higher_is_better": higher_better,
                    }
                )
                seen_labels.add(label)

    # Determine primary latency metric for gate check
    prim_row: dict[str, Any] | None = None
    if primary_metric:
        prim_row = next((r for r in rows if r["key"] == primary_metric), None)
    if prim_row is None:
        for pref in ("T_stage_fwd_us", "T_microarch_us", "T_microarch_floor_us", "TPOT_mean_ms", "T_abs_floor_us"):
            prim_row = next((r for r in rows if r["key"] == pref), None)
            if prim_row is not None:
                break
    if prim_row is None and rows:
        prim_row = rows[0]

    prim_reg_pct = float(prim_row["regression_pct"]) if prim_row else 0.0
    gate_passed = True
    if max_regression_pct is not None and prim_row is not None:
        gate_passed = prim_reg_pct <= float(max_regression_pct)

    bind_a = baseline.get("binding") or baseline.get("dominant_wall") or baseline.get("decode_bound_by") or ""
    bind_b = candidate.get("binding") or candidate.get("dominant_wall") or candidate.get("decode_bound_by") or ""

    return {
        "label_a": name_a,
        "label_b": name_b,
        "device_a": baseline.get("device", ""),
        "device_b": candidate.get("device", ""),
        "binding_a": bind_a,
        "binding_b": bind_b,
        "primary_metric": prim_row["key"] if prim_row else None,
        "primary_regression_pct": round(prim_reg_pct, 2),
        "max_regression_pct": float(max_regression_pct) if max_regression_pct is not None else None,
        "gate_passed": gate_passed,
        "runtime_caveats": list(dict.fromkeys(
            note for report in (baseline, candidate) for note in report.get("runtime_caveats", [])
        )),
        "metrics": rows,
    }


def format_diff_markdown(diff_res: dict[str, Any]) -> str:
    """Format a `diff_reports` output as a compact GitHub PR Markdown comment table."""
    la, lb = diff_res["label_a"], diff_res["label_b"]
    status = "PASS" if diff_res["gate_passed"] else "FAIL (Regression Exceeded)"
    lines = [
        f"### Proofline Performance Diff: `{la}` vs `{lb}`",
        "",
        f"- Gate: **{status}**"
        + (
            f" (primary `{diff_res['primary_metric']}` regression `{diff_res['primary_regression_pct']:+.2f}%`, limit `{diff_res['max_regression_pct']:.1f}%`)"
            if diff_res.get("max_regression_pct") is not None
            else ""
        ),
        f"- Bottleneck: `{diff_res['binding_a'] or 'n/a'}` -> `{diff_res['binding_b'] or 'n/a'}`",
        "",
        f"| Metric | `{la}` | `{lb}` | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in diff_res["metrics"]:
        sign = "+" if r["delta_pct"] > 0 else ""
        lines.append(
            f"| {r['metric']} ({r['unit']}) | {r['baseline']:.3g} | {r['candidate']:.3g} | {sign}{r['delta_pct']:.2f}% |"
        )
    for note in diff_res.get("runtime_caveats", []):
        lines.extend(["", f"> {note}"])
    return "\n".join(lines) + "\n"
