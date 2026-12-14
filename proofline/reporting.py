"""
reporting -- Zero-dependency single-file interactive HTML Roofline/Waterfall reports
             and GitHub-PR Markdown diff + CI regression gate.
"""

from __future__ import annotations

from decimal import Context, Decimal, ROUND_HALF_EVEN
from fractions import Fraction
import html
import json
import math
from pathlib import Path
from typing import Any, Sequence


def _exact_nonneg_fraction(val: Any) -> Fraction | None:
    """Convert non-negative finite int/float (never bool) into an exact rational `Fraction`."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, int):
        return Fraction(val) if val >= 0 else None
    if not math.isfinite(val) or val < 0.0:
        return None
    return Fraction(val)


def _exact_finite_fraction(val: Any) -> Fraction | None:
    """Convert any finite int/float (never bool) into an exact rational `Fraction`."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, int):
        return Fraction(val)
    if not math.isfinite(val):
        return None
    return Fraction(val)


def _esc(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return html.escape(_format_safe_int(val), quote=True)
    if isinstance(val, (dict, list, tuple)):
        return html.escape(str(_sanitize_html_json(val)), quote=True)
    return html.escape(str(val), quote=True)


def _finite_pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fv) or fv <= 0.0:
        return None
    return fv


def _finite_nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


def _first_present(payload: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in payload:
            v = payload.get(k)
            if v is not None and v != "":
                return v
    return None


_SUBNORMAL_MIN = 2.2250738585072014e-308


def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _as_list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else (list(v) if isinstance(v, tuple) else [])


def _safe_tflops(w_flops: float, t_us: float | None) -> float | None:
    """Compute TFLOP/s without intermediate overflow OR subnormal double-rounding (kills R9 P2-08 & R10 P2-02!)."""
    if t_us is None or not math.isfinite(t_us) or t_us <= 0.0 or not math.isfinite(w_flops) or w_flops <= 0.0:
        return None
    if 1e-290 <= w_flops <= 1e290 and 1e-290 <= t_us <= 1e290:
        q1 = (w_flops / t_us) if t_us >= 1.0 else (w_flops / 1e6)
        if math.isfinite(q1) and q1 >= _SUBNORMAL_MIN:
            tf = (q1 / 1e6) if t_us >= 1.0 else (q1 / t_us)
            if math.isfinite(tf) and tf >= _SUBNORMAL_MIN:
                return tf
    try:
        tf_ex = float(Fraction.from_float(w_flops) / (Fraction.from_float(t_us) * 1_000_000))
        return tf_ex if (math.isfinite(tf_ex) and tf_ex > 0.0) else None
    except (OverflowError, ZeroDivisionError):
        return None


def _safe_scaled_ratio(num: float, den: float, mult: float) -> float | None:
    """Compute `(num / den) * mult` without pre-scaling overflow or intermediate subnormal loss (kills R10 P2-01!)."""
    if not (math.isfinite(num) and math.isfinite(den) and math.isfinite(mult)) or num <= 0.0 or den <= 0.0 or mult <= 0.0:
        return None
    if 1e-290 <= num <= 1e290 and 1e-290 <= den <= 1e290 and 1e-290 <= mult <= 1e290:
        q1 = num / den
        if math.isfinite(q1) and q1 >= _SUBNORMAL_MIN:
            val = q1 * mult
            if math.isfinite(val) and val >= _SUBNORMAL_MIN:
                return val
    try:
        ex = float((Fraction.from_float(num) / Fraction.from_float(den)) * Fraction.from_float(mult))
        return ex if (math.isfinite(ex) and ex > 0.0) else None
    except (OverflowError, ZeroDivisionError):
        return None


def _resolve_raw_metric_val(d: dict[str, Any], key: str) -> Any:
    """Authoritative `{key}_raw` lookup for HTML Roofline/KPI consistency with `diff_reports` (kills R15 P2-08!)."""
    rk = f"{key}_raw"
    if rk in d:
        return d[rk]
    return d.get(key)


def _extract_roofline_points(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract scatter points `(label, ai, perf_tflops, time_us, kind, evidence_tier)` without fabricating runtimes or splicing mismatched models."""
    pts: list[dict[str, Any]] = []
    stages = payload.get("stages")
    if isinstance(stages, list) and stages:
        for i, st in enumerate(stages[:80]):
            if not isinstance(st, dict):
                continue
            w = _finite_pos_float(_resolve_raw_metric_val(st, "W") if ("W_raw" in st or st.get("W") is not None) else _resolve_raw_metric_val(st, "flops"))
            if "Q_raw" in st or st.get("Q") is not None:
                q_src = "Q"
                q = _finite_pos_float(_resolve_raw_metric_val(st, "Q"))
            else:
                q_src = "bytes"
                q = _finite_pos_float(_resolve_raw_metric_val(st, "bytes"))
            t_src = None
            raw_t = None
            for tk in ("T_us", "time_us", "t_stage_us"):
                if f"{tk}_raw" in st or (st.get(tk) is not None and st.get(tk) != ""):
                    raw_t = _resolve_raw_metric_val(st, tk)
                    t_src = tk
                    break
            t_us = _finite_pos_float(raw_t)
            if w is not None and q is not None:
                ai = w / q
                tf = _safe_tflops(w, t_us)
                ev_t = "MEASURED" if st.get("measured") is True else "THEORETICAL_BOUND"
                pts.append(
                    {
                        "label": _safe_cell_str(st.get("name") or st.get("kind") or f"stage_{i}"),
                        "ai": round(ai, 3) if math.isfinite(ai) else None,
                        "ai_raw": ai if math.isfinite(ai) else None,
                        "tflops": round(tf, 3) if tf is not None else None,
                        "tflops_raw": tf if tf is not None else None,
                        "time_us": round(t_us, 3) if t_us is not None else None,
                        "time_us_raw": t_us,
                        "W_GFLOP": round(w / 1e9, 4),
                        "W_GFLOP_raw": w / 1e9,
                        "Q_MB": round(q / 1e6, 4),
                        "Q_MB_raw": q / 1e6,
                        "kind": _safe_cell_str(st.get("kind", "stage")),
                        "time_source": t_src,
                        "traffic_source": q_src,
                        "evidence_tier": ev_t,
                    }
                )

    def _has_plottable(items: list[dict[str, Any]]) -> bool:
        return any(
            isinstance(p.get("ai_raw"), (int, float)) and p["ai_raw"] > 0.0
            and isinstance(p.get("tflops_raw"), (int, float)) and p["tflops_raw"] > 0.0
            for p in items
        )

    if not _has_plottable(pts):
        # Fallback: evaluate Prefill and Decode independently (handles decode-only reports!)
        pd_pts: list[dict[str, Any]] = []
        for tag, wk, qk, tk in (
            ("Prefill", "W_prefill_GFLOP", "Q_prefill_MB", "T_prefill_us"),
            ("Decode", "W_decode_total_GFLOP", "Q_decode_total_MB", "T_decode_total_ms"),
        ):
            w_gf = _finite_pos_float(_resolve_raw_metric_val(payload, wk))
            q_mb = _finite_pos_float(_resolve_raw_metric_val(payload, qk))
            t_raw = _finite_pos_float(_resolve_raw_metric_val(payload, tk))
            if w_gf is not None and q_mb is not None and t_raw is not None:
                is_ms = tk.endswith("_ms")
                ai = _safe_scaled_ratio(w_gf, q_mb, 1e3)
                tf = _safe_scaled_ratio(w_gf, t_raw, 1.0 if is_ms else 1e3)
                t_us_raw = t_raw * 1e3 if is_ms else t_raw
                t_us_disp = t_us_raw if math.isfinite(t_us_raw) else None
                if tf is not None and ai is not None:
                    pd_pts.append(
                        {
                            "label": tag,
                            "ai": round(ai, 3),
                            "ai_raw": ai,
                            "tflops": round(tf, 3),
                            "tflops_raw": tf,
                            "time_us": round(t_us_disp, 2) if t_us_disp is not None else None,
                            "time_us_raw": t_us_disp,
                            "W_GFLOP": round(w_gf, 3),
                            "W_GFLOP_raw": w_gf,
                            "Q_MB": round(q_mb, 3),
                            "Q_MB_raw": q_mb,
                            "kind": tag.lower(),
                            "time_source": tk,
                            "traffic_source": qk,
                            "evidence_tier": "THEORETICAL_BOUND",
                        }
                    )
        if pd_pts:
            pts = pd_pts
        elif "W_GFLOP_raw" in payload or "W_GFLOP" in payload:
            # Strictly pair matching traffic and time models (never splice `Q_fused_MB` with `T_abs_floor_us`!)
            w_gf = _finite_pos_float(_resolve_raw_metric_val(payload, "W_GFLOP"))
            matched_pair: tuple[str, float, str, float] | None = None
            for qk, tk in (
                ("Q_fused_MB", "T_stage_fwd_us"),
                ("Q_stage_MB", "T_stage_fwd_us"),
                ("Q_MB", "T_microarch_us"),
                ("Q_fused_MB", "T_microarch_us"),
                ("Q_min_io_MB", "T_abs_floor_us"),
                ("Q_min_MB", "T_abs_floor_us"),
                ("Q_unfused_MB", "T_eager_us"),
            ):
                qv = _finite_pos_float(_resolve_raw_metric_val(payload, qk))
                tv = _finite_pos_float(_resolve_raw_metric_val(payload, tk))
                if qv is not None and tv is not None:
                    matched_pair = (qk, qv, tk, tv)
                    break
            if w_gf is not None and matched_pair is not None:
                qk, q_mb, tk, t_us = matched_pair
                ai = _safe_scaled_ratio(w_gf, q_mb, 1e3)
                tf = _safe_scaled_ratio(w_gf, t_us, 1e3)
                pts = [
                    {
                        "label": _safe_cell_str(payload.get("model", "model")),
                        "ai": round(ai, 3) if ai is not None else None,
                        "ai_raw": ai,
                        "tflops": round(tf, 3) if tf is not None else None,
                        "tflops_raw": tf,
                        "time_us": round(t_us, 3),
                        "time_us_raw": t_us,
                        "W_GFLOP": round(w_gf, 4),
                        "W_GFLOP_raw": w_gf,
                        "Q_MB": round(q_mb, 4),
                        "Q_MB_raw": q_mb,
                        "kind": _safe_cell_str(payload.get("binding", "aggregate")),
                        "time_source": tk,
                        "traffic_source": qk,
                        "evidence_tier": "THEORETICAL_BOUND",
                    }
                ]
    return pts


def _extract_waterfall_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    presc = payload.get("prescriptions") or payload.get("advice_items") or []
    if isinstance(presc, list):
        for p in presc[:12]:
            if isinstance(p, dict):
                if "saved_us_raw" in p:
                    raw_val = p["saved_us_raw"]
                elif "saved_us" in p:
                    raw_val = p["saved_us"]
                elif "est_saved_us_raw" in p:
                    raw_val = p["est_saved_us_raw"]
                else:
                    raw_val = p.get("est_saved_us")
                saved_raw = _finite_pos_float(raw_val)
                if saved_raw is None:
                    continue
                title = _safe_cell_str(p.get("title") or p.get("code") or p.get("action") or "optimization")
                items.append(
                    {
                        "code": _safe_cell_str(p.get("code", "")),
                        "title": title,
                        "saved_us": round(saved_raw, 4),
                        "saved_us_raw": saved_raw,
                        "detail": _safe_cell_str(p.get("detail") or p.get("rationale") or p.get("action") or ""),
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
    rep_title = title or f"Proofline Report — {_safe_cell_str(payload.get('model') or payload.get('device') or 'Analysis')}"
    pts = _extract_roofline_points(payload)
    wf = _extract_waterfall_items(payload)

    def _kpi_raw(*keys: str) -> Any:
        for kk in keys:
            if f"{kk}_raw" in payload:
                return payload[f"{kk}_raw"]
            if kk in payload and payload[kk] is not None and payload[kk] != "":
                return payload[kk]
        return None

    # Pick key scalar KPI cards cleanly using authoritative raw fields without discarding legitimate numeric zeros
    kpi_specs = [
        ("Device", payload.get("device")),
        ("Binding / Wall", _first_present(payload, "binding", "dominant_wall", "decode_bound_by")),
        ("T_stage_fwd (us)", _kpi_raw("T_stage_fwd_us")),
        ("T_abs_floor (us)", _kpi_raw("T_abs_floor_fwd_us", "T_abs_floor_us")),
        ("T_microarch (us)", _kpi_raw("T_microarch_us", "T_microarch_floor_us")),
        ("TTFT (ms)", _kpi_raw("TTFT_ms")),
        ("TPOT (ms)", _kpi_raw("TPOT_mean_ms")),
        ("Decode (tok/s)", _kpi_raw("decode_tokens_per_sec", "best_output_tok_per_s")),
        ("$/1M out tok", _kpi_raw("best_usd_per_1m_output_tokens")),
        ("VRAM Min (GiB)", _kpi_raw("vram_total_min_GiB", "vram_total_GiB")),
        ("Fits VRAM?", payload.get("fits_vram")),
    ]
    kpis = []
    for k, v in kpi_specs:
        if v is not None and v != "":
            val_s = f"{v:.3g}" if isinstance(v, float) else _safe_cell_str(v)
            kpis.append((k, val_s))

    # Build clean table rows if payload carries economics / sweep / diff rows
    table_rows_raw = (
        payload.get("economics")
        or payload.get("sweep")
        or payload.get("rows")
        or payload.get("metrics")
        or []
    )
    table_rows = [r for r in table_rows_raw if isinstance(r, dict)] if isinstance(table_rows_raw, list) else []
    table_html = ""
    if table_rows:
        is_diff_metrics_tbl = bool(table_rows_raw is payload.get("metrics"))
        if is_diff_metrics_tbl:
            pref_cols = ["metric", "unit", "baseline", "candidate", "delta", "delta_pct", "derived_status"]
            cols = [c for c in pref_cols if c in table_rows[0]]
        else:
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
                if is_diff_metrics_tbl and c in ("baseline", "candidate", "delta", "delta_pct"):
                    raw_cand = _decode_json_safe_num(row.get(f"{c}_raw"))
                    disp_cand = raw_cand if raw_cand is not None else v
                    dp_frac_html = _parse_exact_frac_str(row.get("delta_pct_exact_fraction")) if c == "delta_pct" else None
                    if (
                        dp_frac_html is not None
                        and dp_frac_html != 0
                        and isinstance(disp_cand, (int, float))
                        and not isinstance(disp_cand, bool)
                        and disp_cand == 0
                    ):
                        s = f"{_fraction_to_decimal(dp_frac_html, prec=32):.2e}"
                    elif isinstance(disp_cand, int) and not isinstance(disp_cand, bool) and abs(disp_cand) > (1 << 53):
                        s = _format_safe_int(disp_cand)
                    elif isinstance(disp_cand, float):
                        s = f"{disp_cand:.4g}" if (disp_cand != 0.0 and abs(disp_cand) < 1e-3) else _fmt_num(disp_cand, ".3f")
                    else:
                        s = _safe_cell_str(disp_cand)
                else:
                    s = (f"{v:.4g}" if (v != 0.0 and abs(v) < 1e-3) else _fmt_num(v, ".3f")) if isinstance(v, float) else _safe_cell_str(v)
                tds.append(f"<td>{_esc(s)}</td>")
            trs.append("<tr>" + "".join(tds) + "</tr>")
        table_html = (
            '<section class="card"><h2>Comparison / Sweep Table</h2>'
            f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div></section>'
        )

    raw_caveats = payload.get("runtime_caveats")
    caveat_list = raw_caveats if isinstance(raw_caveats, list) else []
    caveat_html = "".join(
        f'<p class="card">{_esc(note)}</p>' for note in caveat_list if note is not None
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

    peak_tf = _finite_pos_float(peak_tflops)
    bw_val = _finite_pos_float(bw_gbs)
    safe_json = json.dumps(
        {
            "points": _sanitize_json_val(pts),
            "waterfall": _sanitize_json_val(wf),
            "peak_tflops": peak_tf,
            "bw_gbs": bw_val,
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
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, txt) => {{
    const n = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs||{{}})) n.setAttribute(k, v);
    if (txt !== undefined) n.textContent = txt;
    svg.appendChild(n);
    return n;
  }};
  if (!(typeof DATA.peak_tflops === 'number' && Number.isFinite(DATA.peak_tflops) && DATA.peak_tflops > 0
        && typeof DATA.bw_gbs === 'number' && Number.isFinite(DATA.bw_gbs) && DATA.bw_gbs > 0)) {{
    el('text', {{x:W/2, y:H/2, fill:'#8b949e', 'font-size':12, 'text-anchor':'middle'}}, 'Invalid hardware peak/BW parameters; Roofline ceiling unavailable.');
    return;
  }}
  const peak = DATA.peak_tflops;
  const logPeak = Math.log10(peak);
  const logBw = Math.log10(DATA.bw_gbs) - 3.0;
  const logRidge = logPeak - logBw;
  const ridge = Math.pow(10, logRidge);
  const ptAi = pt => (typeof pt.ai_raw === 'number' && Number.isFinite(pt.ai_raw)) ? pt.ai_raw : pt.ai;
  const ptTf = pt => (typeof pt.tflops_raw === 'number' && Number.isFinite(pt.tflops_raw)) ? pt.tflops_raw : pt.tflops;
  const ptRaw = (pt, rawK, dispK) => (typeof pt[rawK] === 'number' && Number.isFinite(pt[rawK])) ? pt[rawK] : pt[dispK];
  const plottable = (DATA.points || []).filter(pt => {{
    const a = ptAi(pt), t = ptTf(pt);
    return typeof a === 'number' && Number.isFinite(a) && a > 0 && typeof t === 'number' && Number.isFinite(t) && t > 0;
  }});
  let xMin = Math.min(-1.0, logRidge - 1.0), xMax = Math.max(3.0, logRidge + Math.log10(16));
  let yMin = Math.min(logPeak - 1.0, Math.max(-2.0, logPeak - 3.0)), yMax = logPeak + Math.log10(2.0);
  plottable.forEach(pt => {{
    const la = Math.log10(ptAi(pt)), lt = Math.log10(ptTf(pt));
    if (la < xMin) xMin = la - 0.30103;
    if (la > xMax) xMax = la + 0.30103;
    if (lt < yMin) yMin = lt - 0.30103;
    if (lt > yMax) yMax = lt + 0.30103;
  }});
  if (xMax <= xMin) {{ xMax = xMin + 1.0; }}
  if (yMax <= yMin) {{ yMax = yMin + 1.0; }}
  const sxLog = lx => padL + ((lx - xMin) / (xMax - xMin)) * (W - padL - padR);
  const syLog = ly => H - padB - ((ly - yMin) / (yMax - yMin)) * (H - padT - padB);
  const sx = x => sxLog(Math.log10(x));
  const sy = y => syLog(Math.log10(y));
  el('rect', {{x:padL, y:padT, width:W-padL-padR, height:H-padT-padB, fill:'#0d1117', stroke:'#30363d'}});
  // Roofline polyline computed purely in log10 space (immune to 1e308 overflow and 1e-12 clamping!)
  const p1yLog = Math.min(logPeak, logBw + xMin);
  el('polyline', {{points:`${{sxLog(xMin)}},${{syLog(p1yLog)}} ${{sxLog(logRidge)}},${{syLog(logPeak)}} ${{sxLog(xMax)}},${{syLog(logPeak)}}`, fill:'none', stroke:'#58a6ff', 'stroke-width':2.4}});
  const ridgeX = sxLog(logRidge);
  el('line', {{x1:ridgeX, y1:padT, x2:ridgeX, y2:H-padB, stroke:'#30363d', 'stroke-dasharray':'4,4'}});
  const ridgeLbl = (Number.isFinite(ridge) && ridge > 0) ? ((ridge < 0.1 || ridge >= 1e6) ? ridge.toExponential(2) : ridge.toFixed(1)) : `10^${{logRidge.toFixed(1)}}`;
  el('text', {{x:Math.min(W-110, Math.max(padL+4, ridgeX+5)), y:padT+14, fill:'#8b949e', 'font-size':11}}, `Ridge ${{ridgeLbl}} FLOP/B`);
  el('text', {{x:W/2, y:H-8, fill:'#8b949e', 'font-size':11, 'text-anchor':'middle'}}, 'Arithmetic Intensity (FLOP / Byte, log10)');
  const nMeasured = plottable.filter(pt => pt.evidence_tier === 'MEASURED').length;
  const nTheory = plottable.length - nMeasured;
  const yLbl = (nMeasured > 0 && nTheory === 0)
    ? 'Attained TFLOP/s (log10)'
    : ((nMeasured > 0 && nTheory > 0)
      ? 'Mixed: Attained (ring) & Bound (dot) TFLOP/s (log10)'
      : 'Roofline Bound TFLOP/s (log10, upper bound)');
  el('text', {{x:14, y:H/2, fill:'#8b949e', 'font-size':11, transform:`rotate(-90 14 ${{H/2}})`, 'text-anchor':'middle'}}, yLbl);
  const insp = document.getElementById('inspector');
  plottable.forEach(pt => {{
    const a = ptAi(pt), t = ptTf(pt);
    const cx = Math.min(W-padR-4, Math.max(padL+4, sx(a)));
    const cy = Math.min(H-padB-4, Math.max(padT+4, sy(t)));
    const col = Math.log10(a) < logRidge ? '#d29922' : '#3fb950';
    const isMeas = pt.evidence_tier === 'MEASURED';
    const c = el('circle', {{cx, cy, r:isMeas?6.2:5.0, fill:col, stroke:isMeas?'#ffffff':'#0d1117', 'stroke-width':isMeas?2.0:1.2, style:'cursor:pointer'}});
    const tierTag = pt.evidence_tier || 'THEORETICAL_BOUND';
    const fmtVal = v => (typeof v !== 'number' || !Number.isFinite(v)) ? 'n/a' : (((Math.abs(v) < 1e-2 || Math.abs(v) >= 1e6) && v !== 0) ? v.toExponential(2) : v.toFixed(3));
    const tDisp = ptRaw(pt, 'time_us_raw', 'time_us');
    const wDisp = ptRaw(pt, 'W_GFLOP_raw', 'W_GFLOP');
    const qDisp = ptRaw(pt, 'Q_MB_raw', 'Q_MB');
    const show = () => {{ insp.textContent = `${{pt.label}} [${{tierTag}}] | AI=${{fmtVal(a)}} FLOP/B | ${{fmtVal(t)}} TF/s | ${{fmtVal(tDisp)}} us (${{pt.time_source||'t'}}) | W=${{fmtVal(wDisp)}} GF | Q=${{fmtVal(qDisp)}} MB (${{pt.traffic_source||'Q'}})`; }};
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
  const wfVal = x => (typeof x.saved_us_raw === 'number' && Number.isFinite(x.saved_us_raw)) ? x.saved_us_raw : x.saved_us;
  const items = (DATA.waterfall || []).filter(x => typeof wfVal(x) === 'number' && Number.isFinite(wfVal(x)) && wfVal(x) > 0).slice(0, 8);
  if (!items.length) {{
    el('text', {{x:280, y:160, fill:'#8b949e', 'font-size':13, 'text-anchor':'middle'}}, 'No graph optimization prescriptions attached (run with --advise).');
    return;
  }}
  const maxV = Math.max(...items.map(wfVal));
  const barH = 26, gap = 10, left = 210, maxW = 280;
  const fmtSaved = v => (v < 0.1 || v >= 1e6) ? v.toExponential(2) : v.toFixed(1);
  items.forEach((it, idx) => {{
    const sv = wfVal(it);
    const y = 16 + idx * (barH + gap);
    const w = Math.max(4, (sv / maxV) * maxW);
    const lbl = it.title.length > 28 ? it.title.slice(0, 27) + '…' : it.title;
    el('text', {{x:left-8, y:y+17, fill:'#e6edf3', 'font-size':11, 'text-anchor':'end'}}, lbl);
    el('rect', {{x:left, y, width:w, height:barH, rx:4, fill:'#3fb950'}});
    el('text', {{x:left+w+6, y:y+17, fill:'#8b949e', 'font-size':11}}, `-${{fmtSaved(sv)}} us`);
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


def _resolve_diff_metric(report: dict[str, Any], key: str) -> tuple[bool, Any, str]:
    """Resolve metric with authoritative `f'{key}_raw'` precedence; fails closed if raw key is present and invalid (kills R12 P1-07!)."""
    raw_key = f"{key}_raw"
    if raw_key in report:
        return True, report[raw_key], raw_key
    if key in report:
        return True, report[key], key
    return False, None, key


_INT_STR_SAFE_BITS = 13000  # 2**13000 ~ 10**3913, safely below Python 3.11+ 4300-digit int->str limit


def _format_hex_int(iv: int) -> str:
    return f"-{hex(-iv)}" if iv < 0 else hex(iv)


def _format_safe_int(iv: int, *, sig_sci: int = 6) -> str:
    """Render arbitrary-precision Python int without hitting Python 3.11+ 4300-digit int->str ValueError (kills R13 P2-08!)."""
    if iv.bit_length() <= _INT_STR_SAFE_BITS:
        return str(iv)
    d_iv = _fraction_to_decimal(Fraction(iv), prec=max(18, sig_sci + 12))
    return f"{d_iv:.{sig_sci}e}"


def _safe_cell_str(v: Any) -> str:
    if isinstance(v, int) and not isinstance(v, bool):
        return _format_safe_int(v)
    if isinstance(v, dict) and v.get("encoding") == "hex_int" and isinstance(v.get("value"), str):
        try:
            return _format_safe_int(_parse_int_dec_or_hex(v["value"]))
        except ValueError:
            return str(v.get("value"))
    return str(v)


def _encode_json_safe_int(v: int | float | None) -> tuple[Any, bool]:
    """Keep normal ints intact; encode >3900-digit ints losslessly with hex_int metadata so json.dumps never raises ValueError (kills R13 P2-07!)."""
    if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > _INT_STR_SAFE_BITS:
        return {"encoding": "hex_int", "value": _format_hex_int(v)}, True
    return v, False


def _decode_json_safe_num(v: Any) -> int | float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, dict) and v.get("encoding") == "hex_int" and isinstance(v.get("value"), str):
        try:
            return _parse_int_dec_or_hex(v["value"])
        except ValueError:
            return None
    return None


def _format_exact_frac_str(fr: Fraction) -> str:
    """Serialize exact rational without hitting Python 3.11+ 4300-digit decimal conversion ValueError (kills R12 P2-11!)."""
    n, d = fr.numerator, fr.denominator
    if n.bit_length() <= _INT_STR_SAFE_BITS and d.bit_length() <= _INT_STR_SAFE_BITS:
        return f"{n}/{d}"
    return f"{_format_hex_int(n)}/{_format_hex_int(d)}"


def diff_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    max_regression_pct: float | None = None,
    primary_metric: str | None = None,
) -> dict[str, Any]:
    """Compare two Proofline report dicts (PyTorch, ONNX, or LLM) and evaluate an optional fail-closed CI gate."""
    if max_regression_pct is not None:
        max_reg_frac: Fraction | None = _exact_finite_fraction(max_regression_pct)
        if max_reg_frac is None:
            raise ValueError(f"max_regression_pct must be a finite number or None, got {max_regression_pct!r}")
        try:
            max_reg_f: float | None = float(max_reg_frac)
        except OverflowError as exc:
            raise ValueError(f"max_regression_pct overflowed float: {max_regression_pct!r}") from exc
        if not math.isfinite(max_reg_f):
            raise ValueError(f"max_regression_pct must be finite, got {max_regression_pct!r}")
    else:
        max_reg_frac = None
        max_reg_f = None

    name_a = _safe_cell_str(label_a or baseline.get("model") or "baseline")
    name_b = _safe_cell_str(label_b or candidate.get("model") or "candidate")

    # Determine baseline keys AND common present keys FIRST (before dropping invalid rows!):
    # When a CI gate is active (`max_reg_frac is not None`), default primary metric is anchored to `baseline`
    # so deleting the primary metric from `candidate` fails closed with `UNEVALUABLE_MISSING_PRIMARY_METRIC` (kills R6 P1-04!).
    baseline_keys: list[str] = [key for key, _lbl, _u, _hb in _DIFF_METRIC_SPECS if _resolve_diff_metric(baseline, key)[0]]
    baseline_key_set = set(baseline_keys)
    present_keys: list[str] = [key for key in baseline_keys if _resolve_diff_metric(candidate, key)[0]]
    present_key_set = set(present_keys)

    all_rows_by_key: dict[str, dict[str, Any]] = {}
    ordered_all_rows: list[dict[str, Any]] = []
    rejected_invalid_metrics: list[str] = []
    for key, label, unit, higher_better in _DIFF_METRIC_SPECS:
        has_a, va, src_a = _resolve_diff_metric(baseline, key)
        has_b, vb, src_b = _resolve_diff_metric(candidate, key)
        if has_a and has_b:
            fa_frac = _exact_nonneg_fraction(va)
            fb_frac = _exact_nonneg_fraction(vb)
            if fa_frac is None or fb_frac is None:
                rejected_invalid_metrics.append(key)
                continue
            fa = _finite_nonneg_float(va)
            fb = _finite_nonneg_float(vb)
            delta_frac = fb_frac - fa_frac
            try:
                delta_f = float(delta_frac)
            except OverflowError:
                delta_f = float("inf")
            nonfinite_derived = False
            zero_base_undef = False
            reg_frac: Fraction | None = None
            dp_frac_exact: Fraction | None = None
            if fa_frac == 0:
                if fb_frac == 0:
                    delta_pct: float | None = 0.0
                    reg_pct: float | None = 0.0
                    reg_frac = Fraction(0)
                    dp_frac_exact = Fraction(0)
                else:
                    delta_pct = None
                    reg_pct = None
                    zero_base_undef = True
            else:
                dp_frac = (delta_frac / fa_frac) * 100
                rp_frac = (-dp_frac) if higher_better else dp_frac
                try:
                    raw_dp = float(dp_frac)
                    raw_rp = float(rp_frac)
                except OverflowError:
                    raw_dp = float("inf")
                    raw_rp = float("inf")
                if not (math.isfinite(raw_dp) and math.isfinite(raw_rp)):
                    delta_pct = None
                    reg_pct = None
                    reg_frac = None
                    dp_frac_exact = None
                    nonfinite_derived = True
                else:
                    delta_pct = raw_dp
                    reg_pct = raw_rp
                    reg_frac = rp_frac
                    dp_frac_exact = dp_frac
            va_raw: int | float = va if (isinstance(va, int) and not isinstance(va, bool)) else (fa if fa is not None else 0.0)
            vb_raw: int | float = vb if (isinstance(vb, int) and not isinstance(vb, bool)) else (fb if fb is not None else 0.0)
            if math.isfinite(delta_f):
                delta_raw_v: Any = int(delta_frac) if delta_frac.denominator == 1 else delta_f
                delta_raw_pub, delta_over = _encode_json_safe_int(delta_raw_v)
                delta_disp: Any = 0.0 if delta_f == 0.0 else (float(delta_f) if abs(delta_f) < 1e-3 else round(delta_f, 4))
            elif delta_frac.denominator == 1:
                delta_raw_v = int(delta_frac)
                delta_raw_pub, delta_over = _encode_json_safe_int(delta_raw_v)
                delta_disp = _format_safe_int(delta_raw_v) if delta_over else delta_raw_pub
            else:
                delta_raw_pub = {"encoding": "exact_fraction", "value": _format_exact_frac_str(delta_frac)}
                delta_over = False
                d_dec = _fraction_to_decimal(delta_frac, prec=24)
                delta_disp = f"{d_dec:.6e}"
            va_raw_pub, va_over = _encode_json_safe_int(va_raw)
            vb_raw_pub, vb_over = _encode_json_safe_int(vb_raw)
            def _diff_disp_float(fv: float | None, raw_v: Any, is_over: bool, pub_v: Any) -> Any:
                if fv is not None:
                    if fv == 0.0:
                        return 0.0
                    return float(fv) if abs(fv) < 1e-3 else round(fv, 4)
                return _format_safe_int(raw_v) if is_over and isinstance(raw_v, int) else pub_v

            base_disp: Any = _diff_disp_float(fa, va_raw, va_over, va_raw_pub)
            cand_disp: Any = _diff_disp_float(fb, vb_raw, vb_over, vb_raw_pub)
            oversized_fields = [
                nm for nm, flg in (("baseline_raw", va_over), ("candidate_raw", vb_over), ("delta_raw", delta_over)) if flg
            ]
            row = {
                "key": key,
                "metric": label,
                "unit": unit,
                "source_key_baseline": src_a,
                "source_key_candidate": src_b,
                "baseline": base_disp,
                "baseline_raw": va_raw_pub,
                "candidate": cand_disp,
                "candidate_raw": vb_raw_pub,
                "delta": delta_disp,
                "delta_raw": delta_raw_pub,
                "delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
                "delta_pct_raw": delta_pct,
                "delta_pct_exact_fraction": (
                    _format_exact_frac_str(dp_frac_exact) if dp_frac_exact is not None else None
                ),
                "regression_pct": round(reg_pct, 2) if reg_pct is not None else None,
                "regression_pct_raw": reg_pct,
                "higher_is_better": higher_better,
                "derived_status": (
                    "nonfinite_derived_percentage"
                    if nonfinite_derived
                    else ("zero_baseline" if zero_base_undef else "ok")
                ),
                **({"oversized_int_encoding": "hex_int", "oversized_int_fields": oversized_fields} if oversized_fields else {}),
                "_raw_reg_pct": reg_pct,
                "_exact_reg_frac": reg_frac,
                "_zero_baseline_undefined": zero_base_undef,
                "_nonfinite_derived": nonfinite_derived,
            }
            all_rows_by_key[key] = row
            ordered_all_rows.append(row)

    # Resolve primary metric strictly BEFORE dropping invalid rows:
    # - Explicit `primary_metric` (including empty string "") NEVER falls back to auto-selection!
    # - Default selection picks the first present preferred key; if THAT key was rejected as NaN/Inf/invalid,
    #   fail closed with `UNEVALUABLE_INVALID_PRIMARY_METRIC` rather than silently switching metrics!
    rejected_set = set(rejected_invalid_metrics)
    selected_primary_key: str | None = None
    prim_row: dict[str, Any] | None = None
    explicit_primary_missing = False
    primary_metric_invalid = False

    if primary_metric is not None:
        if not isinstance(primary_metric, str) or not primary_metric.strip():
            explicit_primary_missing = True
        else:
            selected_primary_key = primary_metric
            if primary_metric in all_rows_by_key:
                prim_row = all_rows_by_key[primary_metric]
            elif primary_metric in rejected_set:
                primary_metric_invalid = True
            else:
                explicit_primary_missing = True
    else:
        # When CI gate is enabled, anchor default primary metric to baseline so candidate cannot drop it and pass!
        search_set = baseline_key_set if max_reg_frac is not None else present_key_set
        search_list = baseline_keys if max_reg_frac is not None else present_keys
        for pref in ("T_stage_fwd_us", "T_microarch_us", "T_microarch_floor_us", "TPOT_mean_ms", "T_abs_floor_us"):
            if pref in search_set:
                selected_primary_key = pref
                break
        if selected_primary_key is None and search_list:
            selected_primary_key = search_list[0]
        if selected_primary_key is not None:
            if selected_primary_key in all_rows_by_key:
                prim_row = all_rows_by_key[selected_primary_key]
            elif selected_primary_key in rejected_set:
                primary_metric_invalid = True
            elif max_reg_frac is not None:
                explicit_primary_missing = True

    # Deduplicate presentation rows by label, giving precedence to the selected primary_metric key!
    rows: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    if prim_row is not None:
        seen_labels.add(prim_row["metric"])
    for r in ordered_all_rows:
        if prim_row is not None and r["key"] == prim_row["key"]:
            rows.append({k: v for k, v in r.items() if not k.startswith("_")})
        elif r["metric"] not in seen_labels:
            seen_labels.add(r["metric"])
            rows.append({k: v for k, v in r.items() if not k.startswith("_")})

    # Exact rational fail-closed CI regression gate (immune to 2**53 float rounding AND overflow!)
    raw_prim_reg: float | None = prim_row["_raw_reg_pct"] if prim_row is not None else None
    exact_prim_reg: Fraction | None = prim_row["_exact_reg_frac"] if prim_row is not None else None
    prim_nonfinite = bool(prim_row is not None and prim_row.get("_nonfinite_derived"))
    if max_reg_frac is None:
        gate_passed = True
        if explicit_primary_missing:
            gate_status = "NO_GATE_MISSING_PRIMARY_METRIC"
        elif primary_metric_invalid:
            gate_status = "NO_GATE_INVALID_PRIMARY_METRIC"
        elif prim_row is None:
            gate_status = "NO_GATE_NO_COMPARABLE_METRICS"
        elif prim_nonfinite:
            gate_status = "NO_GATE_NONFINITE_DERIVED_METRIC"
        elif exact_prim_reg is None:
            gate_status = "NO_GATE_ZERO_BASELINE_UNDEFINED"
        else:
            gate_status = "NO_GATE"
    else:
        if explicit_primary_missing:
            gate_passed = False
            gate_status = "UNEVALUABLE_MISSING_PRIMARY_METRIC"
        elif primary_metric_invalid:
            gate_passed = False
            gate_status = "UNEVALUABLE_INVALID_PRIMARY_METRIC"
        elif prim_row is None:
            gate_passed = False
            gate_status = "UNEVALUABLE_NO_COMPARABLE_METRICS"
        elif prim_nonfinite:
            gate_passed = False
            gate_status = "UNEVALUABLE_NONFINITE_DERIVED_METRIC"
        elif exact_prim_reg is None or raw_prim_reg is None:
            gate_passed = False
            gate_status = "UNEVALUABLE_ZERO_BASELINE"
        elif not math.isfinite(raw_prim_reg):
            gate_passed = False
            gate_status = "UNEVALUABLE_NONFINITE_DERIVED_METRIC"
        elif exact_prim_reg <= max_reg_frac:
            gate_passed = True
            gate_status = "PASS"
        else:
            gate_passed = False
            gate_status = "FAIL_REGRESSION_EXCEEDED"

    bind_a = _safe_cell_str(baseline.get("binding") or baseline.get("dominant_wall") or baseline.get("decode_bound_by") or "")
    bind_b = _safe_cell_str(candidate.get("binding") or candidate.get("dominant_wall") or candidate.get("decode_bound_by") or "")

    exact_cmp: str | None = None
    if exact_prim_reg is not None and max_reg_frac is not None:
        exact_cmp = "<" if exact_prim_reg < max_reg_frac else ("=" if exact_prim_reg == max_reg_frac else ">")

    dedup_caveats: list[str] = []
    seen_cav_keys: set[str] = set()
    for report in (baseline, candidate):
        raw_c = report.get("runtime_caveats")
        if isinstance(raw_c, list):
            for note in raw_c:
                if note is None:
                    continue
                note_s = note if isinstance(note, str) else json.dumps(_sanitize_html_json(note), sort_keys=True, ensure_ascii=False)
                if note_s not in seen_cav_keys:
                    seen_cav_keys.add(note_s)
                    dedup_caveats.append(note_s)

    return {
        "label_a": name_a,
        "label_b": name_b,
        "device_a": _safe_cell_str(baseline.get("device", "")),
        "device_b": _safe_cell_str(candidate.get("device", "")),
        "binding_a": bind_a,
        "binding_b": bind_b,
        "primary_metric": selected_primary_key if (prim_row is not None or primary_metric_invalid or explicit_primary_missing) else None,
        "primary_regression_pct": round(raw_prim_reg, 2) if raw_prim_reg is not None else None,
        "primary_regression_pct_raw": raw_prim_reg,
        "primary_regression_exact_fraction": (
            _format_exact_frac_str(exact_prim_reg) if exact_prim_reg is not None else None
        ),
        "max_regression_exact_fraction": (
            _format_exact_frac_str(max_reg_frac) if max_reg_frac is not None else None
        ),
        "primary_regression_exact_cmp": exact_cmp,
        "max_regression_pct": max_reg_f,
        "gate_passed": gate_passed,
        "gate_status": gate_status,
        "rejected_invalid_metrics": rejected_invalid_metrics,
        "runtime_caveats": dedup_caveats,
        "metrics": rows,
    }


def _parse_int_dec_or_hex(s: str) -> int:
    s_st = s.strip()
    if s_st.startswith(("0x", "-0x", "+0x", "0X", "-0X", "+0X")):
        return int(s_st, 16)
    return int(s_st, 10)


def _parse_exact_frac_str(raw: Any) -> Fraction | None:
    if not isinstance(raw, str) or "/" not in raw:
        return None
    parts = raw.split("/", 1)
    try:
        return Fraction(_parse_int_dec_or_hex(parts[0]), _parse_int_dec_or_hex(parts[1]))
    except (ValueError, ZeroDivisionError):
        return None


def _fraction_to_decimal(fr: Fraction, prec: int = 50) -> Decimal:
    ctx = Context(prec=prec, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
    n, d = fr.numerator, fr.denominator
    if n == 0:
        return Decimal(0)
    if n.bit_length() <= _INT_STR_SAFE_BITS and d.bit_length() <= _INT_STR_SAFE_BITS:
        return ctx.divide(Decimal(n), Decimal(d))
    # Huge rational (>~3900 digits): scale via exact integer arithmetic into a small `prec+4`-digit quotient (no int->str limit hit!)
    an = abs(n)
    exp10 = int(math.floor((an.bit_length() - d.bit_length()) * math.log10(2.0)))
    shift = (prec + 4) - exp10
    if shift >= 0:
        q_int, rem = divmod(an * (10 ** shift), d)
    else:
        denom_s = d * (10 ** (-shift))
        q_int, rem = divmod(an, denom_s)
    # Round-to-nearest-even using exact remainder
    twice_rem = rem * 2
    denom_eff = d if shift >= 0 else (d * (10 ** (-shift)))
    if twice_rem > denom_eff or (twice_rem == denom_eff and (q_int & 1)):
        q_int += 1
    signed_q = -q_int if n < 0 else q_int
    # Scale inside private guard-digit Context so ambient 28-digit Decimal context NEVER truncates precision (kills R13 P2-06!)
    guard_ctx = Context(prec=prec + 16, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
    scaled = guard_ctx.scaleb(Decimal(signed_q), Decimal(-shift))
    return ctx.plus(scaled)


def _format_gate_pair_consistent(
    val_r: float,
    max_r: float,
    *,
    reg_frac: Fraction | None,
    lim_frac: Fraction | None,
    exact_cmp: str | None,
    gate_passed: bool,
) -> tuple[str, str, str]:
    """Format `(regression, limit)` with shared adaptive precision immune to huge magnitudes or tiny exact fractions (kills R9 P2-13/14, R10 P1-09 & R12 P2-10/P2-11!)."""
    rf = reg_frac if reg_frac is not None else Fraction.from_float(val_r)
    lf = lim_frac if lim_frac is not None else Fraction.from_float(max_r)
    cmp_rel = exact_cmp if exact_cmp in ("<", "=", ">") else ("<" if rf < lf else ("=" if rf == lf else ">"))

    def _frac_int_digits(fr: Fraction) -> int:
        q = abs(fr.numerator) // max(1, fr.denominator)
        if q <= 0:
            return 1
        return max(1, int(math.floor((q.bit_length() - 1) * math.log10(2.0))) + 1)

    max_int_d = max(_frac_int_digits(rf), _frac_int_digits(lf))
    dec_prec = max(64, min(max_int_d, 2000) + 48)

    def _order_ok(rd: Decimal, ld: Decimal) -> bool:
        # Never allow a true nonzero regression or nonzero limit to be erased to 0.00% (kills R12 P2-10!)
        if rf != 0 and rd == 0:
            return False
        if lf != 0 and ld == 0:
            return False
        if cmp_rel == "=":
            return rd == ld
        if cmp_rel == "<":
            return rd < ld
        return rd > ld

    # Scientific notation branch when values are huge (>=1e15%) OR either value is tiny non-zero (<1e-4%)
    tiny_nonzero = (
        (rf != 0 and abs(rf) < Fraction(1, 10000))
        or (lf != 0 and abs(lf) < Fraction(1, 10000))
    )
    if max_int_d >= 16 or tiny_nonzero:
        r_dec = _fraction_to_decimal(rf, prec=dec_prec)
        l_dec = _fraction_to_decimal(lf, prec=dec_prec)
        for sd in range(4, 36):
            ctx = Context(prec=sd + 1, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
            rq = ctx.plus(r_dec)
            lq = ctx.plus(l_dec)
            if _order_ok(rq, lq):
                reg_s = f"{rq:+.{sd}e}%"
                lim_s = f"{lq:.{sd}e}%"
                return reg_s, lim_s, ""
        reg_s = f"{r_dec:+.17e}%"
        lim_s = f"{l_dec:.17e}%"
        note = f" [exact {_format_exact_frac_str(rf)}% {cmp_rel} limit]" if cmp_rel != "=" else ""
        return reg_s, lim_s, note

    # Fixed-decimal shared precision branch with dynamically sized Context precision (NEVER hits Decimal InvalidOperation!)
    r_dec = _fraction_to_decimal(rf, prec=dec_prec)
    l_dec = _fraction_to_decimal(lf, prec=dec_prec)
    chosen_nd = 2
    for nd in range(2, 36):
        q = Decimal((0, (1,), -nd))
        ctx = Context(prec=max(64, max_int_d + nd + 12), rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
        rq = r_dec.quantize(q, context=ctx)
        lq = l_dec.quantize(q, context=ctx)
        if _order_ok(rq, lq):
            chosen_nd = nd
            reg_s = f"{rq:+.{nd}f}%"
            lim_s = f"{lq:.{nd}f}%"
            extra = (
                f" [exact {_format_exact_frac_str(rf)}% {cmp_rel} limit]"
                if (val_r == max_r and cmp_rel != "=")
                else ""
            )
            return reg_s, lim_s, extra

    # Fixed-decimal search exhausted (e.g. tiny difference beyond 35 decimals): use nonzero-preserving scientific fallback (kills R13 P2-05!)
    for sd in range(4, 36):
        ctx_s = Context(prec=sd + 1, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
        rq_s = ctx_s.plus(r_dec)
        lq_s = ctx_s.plus(l_dec)
        if _order_ok(rq_s, lq_s):
            return f"{rq_s:+.{sd}e}%", f"{lq_s:.{sd}e}%", ""
    reg_s = f"{r_dec:+.17e}%"
    lim_s = f"{l_dec:.17e}%"
    note = f" [exact {_format_exact_frac_str(rf)}% {cmp_rel} limit]" if cmp_rel != "=" else ""
    return reg_s, lim_s, note


def format_diff_markdown(diff_res: dict[str, Any]) -> str:
    """Format a `diff_reports` output as a compact GitHub PR Markdown comment table."""
    la, lb = _safe_cell_str(diff_res["label_a"]), _safe_cell_str(diff_res["label_b"])
    g_stat = str(diff_res.get("gate_status") or ("PASS" if diff_res.get("gate_passed") else "FAIL"))
    if diff_res.get("gate_passed"):
        status = "PASS" if diff_res.get("max_regression_pct") is not None else f"NO GATE ({g_stat})"
    else:
        status = f"FAIL ({g_stat})"
    prim_reg_raw = diff_res.get("primary_regression_pct_raw")
    prim_reg = prim_reg_raw if isinstance(prim_reg_raw, (int, float)) and not isinstance(prim_reg_raw, bool) else diff_res.get("primary_regression_pct")
    if diff_res.get("max_regression_pct") is not None:
        max_r = float(diff_res["max_regression_pct"])
        if prim_reg is not None and diff_res.get("primary_metric"):
            val_r = float(prim_reg)
            reg_str, lim_str, exact_note = _format_gate_pair_consistent(
                val_r,
                max_r,
                reg_frac=_parse_exact_frac_str(diff_res.get("primary_regression_exact_fraction")),
                lim_frac=_parse_exact_frac_str(diff_res.get("max_regression_exact_fraction")),
                exact_cmp=diff_res.get("primary_regression_exact_cmp"),
                gate_passed=bool(diff_res.get("gate_passed")),
            )
            gate_detail = f" (primary `{diff_res['primary_metric']}` regression `{reg_str}`, limit `{lim_str}`{exact_note})"
        else:
            gate_detail = f" (primary `{diff_res.get('primary_metric') or 'none'}` unevaluable, limit `{max_r:.4g}%`)"
    else:
        gate_detail = ""
    lines = [
        f"### Proofline Performance Diff: `{la}` vs `{lb}`",
        "",
        f"- Gate: **{status}**{gate_detail}",
        f"- Bottleneck: `{_safe_cell_str(diff_res.get('binding_a') or 'n/a')}` -> `{_safe_cell_str(diff_res.get('binding_b') or 'n/a')}`",
        "",
        f"| Metric | `{la}` | `{lb}` | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]

    def _fmt_diff_pair(va_raw: Any, va_disp: Any, vb_raw: Any, vb_disp: Any) -> tuple[str, str]:
        # Preserve exact big integers (> 2**53), mixed huge float/int exact Decimal order, and >4300-digit hex_int encodings (kills R9 P2-15, R11 P2-14, R12 P2-09/11 & R13 P2-07!)
        va_raw = _decode_json_safe_num(va_raw)
        va_disp = _decode_json_safe_num(va_disp)
        vb_raw = _decode_json_safe_num(vb_raw)
        vb_disp = _decode_json_safe_num(vb_disp)
        _safe_int_str = _format_safe_int

        def _exact_unbounded_dec_str(v: Any) -> str | None:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if isinstance(v, int):
                if v.bit_length() <= _INT_STR_SAFE_BITS:
                    return str(v)
                return None
            if math.isfinite(v):
                return format(Decimal.from_float(v), "f")
            return None

        def _single(vr: Any, vd: Any, sig: int = 3) -> str:
            v = vr if (isinstance(vr, (int, float)) and not isinstance(vr, bool)) else vd
            if isinstance(v, int) and not isinstance(v, bool):
                if abs(v) > (1 << 53):
                    return _safe_int_str(v)
                fv = float(v)
            elif isinstance(v, float) and math.isfinite(v):
                fv = v
            else:
                return "n/a"
            if not math.isfinite(fv):
                return "n/a"
            if fv != 0.0 and (abs(fv) < 1e-3 or abs(fv) >= 1e9):
                return f"{fv:.{sig}e}"
            return f"{fv:.{sig}g}"

        def _exact_frac(v: Any) -> Fraction | None:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if isinstance(v, int):
                return Fraction(v)
            return Fraction.from_float(v) if math.isfinite(v) else None

        def _order_ok(s1: str, s2: str, f1: Fraction | None, f2: Fraction | None) -> bool:
            if f1 is None or f2 is None:
                return True
            if f1 != f2 and s1 == s2:
                return False
            try:
                d1, d2 = Decimal(s1), Decimal(s2)
            except Exception:
                return s1 != s2 if f1 != f2 else True
            if f1 < f2:
                return d1 < d2
            if f1 > f2:
                return d1 > d2
            return d1 == d2

        v_a_eff = va_raw if (isinstance(va_raw, (int, float)) and not isinstance(va_raw, bool)) else va_disp
        v_b_eff = vb_raw if (isinstance(vb_raw, (int, float)) and not isinstance(vb_raw, bool)) else vb_disp
        fa_ex = _exact_frac(v_a_eff)
        fb_ex = _exact_frac(v_b_eff)
        sa, sb = _single(va_raw, va_disp, 3), _single(vb_raw, vb_disp, 3)
        if not _order_ok(sa, sb, fa_ex, fb_ex):
            if (
                isinstance(v_a_eff, int) and not isinstance(v_a_eff, bool)
                and isinstance(v_b_eff, int) and not isinstance(v_b_eff, bool)
                and v_a_eff.bit_length() <= _INT_STR_SAFE_BITS
                and v_b_eff.bit_length() <= _INT_STR_SAFE_BITS
            ):
                return str(v_a_eff), str(v_b_eff)
            for sig in (6, 9, 12, 16, 17):
                sa2, sb2 = _single(va_raw, va_disp, sig), _single(vb_raw, vb_disp, sig)
                if _order_ok(sa2, sb2, fa_ex, fb_ex):
                    return sa2, sb2
            # Exact unbounded Decimal fallback for mixed float/int (e.g. 1e40 vs int(1e40)-1; kills R12 P2-09!)
            ex_a = _exact_unbounded_dec_str(v_a_eff)
            ex_b = _exact_unbounded_dec_str(v_b_eff)
            if ex_a is not None and ex_b is not None and _order_ok(ex_a, ex_b, fa_ex, fb_ex):
                return ex_a, ex_b
            # Huge (>3900-digit) or asymmetric fallback: format BOTH sides monotonically in matching scientific notation, plus exact delta if equal!
            if fa_ex is not None and fb_ex is not None:
                def _fmt_frac_sci(fr: Fraction, sig_sc: int) -> str:
                    dv = _fraction_to_decimal(fr, prec=max(24, sig_sc + 14))
                    return f"{dv:.{sig_sc}e}"

                for sig_hi in (6, 12, 18, 30):
                    sa_h = _fmt_frac_sci(fa_ex, sig_hi)
                    sb_h = _fmt_frac_sci(fb_ex, sig_hi)
                    if sa_h != sb_h and _order_ok(sa_h, sb_h, fa_ex, fb_ex):
                        return sa_h, sb_h
                sa_h = _fmt_frac_sci(fa_ex, 6)
                sb_h = _fmt_frac_sci(fb_ex, 6)
                if fa_ex != fb_ex:
                    diff_ex = fb_ex - fa_ex
                    if diff_ex.denominator == 1 and abs(diff_ex.numerator).bit_length() <= _INT_STR_SAFE_BITS:
                        sb_h = f"{sb_h} ({'+' if diff_ex > 0 else ''}{diff_ex.numerator})"
                    else:
                        d_dec = _fraction_to_decimal(diff_ex, prec=12)
                        sb_h = f"{sb_h} ({'+' if diff_ex > 0 else ''}{d_dec:.3g})"
                return sa_h, sb_h
            return sa, sb
        return sa, sb

    for r in diff_res["metrics"]:
        dp_raw = r.get("delta_pct_raw")
        dp = dp_raw if (isinstance(dp_raw, (int, float)) and not isinstance(dp_raw, bool) and math.isfinite(float(dp_raw))) else r.get("delta_pct")
        dp_frac_row = _parse_exact_frac_str(r.get("delta_pct_exact_fraction"))
        if dp is None:
            dp_s = "n/a (overflow)" if r.get("derived_status") == "nonfinite_derived_percentage" else "n/a (0-base)"
        else:
            fdp = float(dp)
            # Preserve non-zero exact percentage even when float64 underflows to 0.0 (e.g. 10**400 vs 10**400+1 -> +1.00e-398%; kills R11 P2-13!)
            if dp_frac_row is not None and dp_frac_row != 0 and (fdp == 0.0 or round(fdp, 2) == 0.0):
                d_pct = _fraction_to_decimal(dp_frac_row, prec=32)
                sign = "+" if d_pct > 0 else ""
                dp_s = f"{sign}{d_pct:.2e}%"
            else:
                sign = "+" if fdp > 0 else ""
                if fdp != 0.0 and round(fdp, 2) == 0.0:
                    dp_s = f"{sign}{fdp:.2e}%"
                else:
                    dp_s = f"{sign}{fdp:.2f}%"
        b_s, c_s = _fmt_diff_pair(r.get("baseline_raw"), r.get("baseline"), r.get("candidate_raw"), r.get("candidate"))
        lines.append(
            f"| {r['metric']} ({r['unit']}) | {b_s} | {c_s} | {dp_s} |"
        )
    raw_diff_cav = diff_res.get("runtime_caveats")
    for note in (raw_diff_cav if isinstance(raw_diff_cav, list) else []):
        lines.extend(["", f"> {note}"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Interactive HTML Reports for `proofline optimize` & `proofline blueprint`
# ---------------------------------------------------------------------------

def _sanitize_html_json(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return _format_safe_int(v) if v.bit_length() > _INT_STR_SAFE_BITS else v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {_safe_cell_str(k): _sanitize_html_json(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_sanitize_html_json(val) for val in v]
    return _safe_cell_str(v)


def _badge_cls(val: str) -> str:
    u = str(val).upper()
    if u in ("MEASURED", "CONFIRMED", "FASTER", "PASS", "OK"):
        return "b-ok"
    if u in ("COMPILED", "DERIVED", "STATIC"):
        return "b-info"
    if u in ("ESTIMATED", "WARN", "INCONCLUSIVE_NOISE", "MEASURED_UNVERIFIED_PARITY"):
        return "b-warn"
    if u in ("REFUTED", "PARITY_FAILED", "MEASURED_PARITY_FAILED", "REGRESSION_EXCEEDED", "SLOWER", "INFEASIBLE", "FAIL"):
        return "b-bad"
    return "b-muted"


def _fmt_num(val: Any, fmt: str = ".2f", fallback: str = "n/a") -> str:
    if val is None or isinstance(val, bool):
        return fallback
    if isinstance(val, int) and val.bit_length() > _INT_STR_SAFE_BITS:
        return _format_safe_int(val)
    if isinstance(val, (int, float)):
        try:
            f = float(val)
            if not math.isfinite(f):
                return fallback
            s = format(f, fmt)
            if f != 0.0:
                try:
                    if float(s.strip()) == 0.0:
                        return f"{f:.2e}"
                except ValueError:
                    pass
            return s
        except (OverflowError, TypeError, ValueError):
            return fallback
    return _safe_cell_str(val)


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val):
        return int(round(val))
    return default


def _build_occupancy_cliff_series(plan: dict[str, Any]) -> dict[str, Any]:
    """Build exact integer-granularity register-occupancy step series without silent RTX 5090 substitution."""
    from .arch_specs import compute_sm_occupancy, get_arch_capability
    from .devices import GPU_PRESETS

    snap = plan.get("arch_capability_snapshot")
    # Match measured register overlay ONLY if NCU kernel was explicitly matched to this representative target!
    measured_regs: int | None = None
    matched_ncu_kernel: str | None = None
    ext = _as_dict(plan.get("external_evidence"))
    rec = _as_dict(ext.get("hardware_reconciliation"))
    if rec:
        ib = _as_dict(rec.get("identity_binding"))
        if ib.get("plan_to_ncu_bound") is True and ib.get("matched_ncu_kernel"):
            matched_ncu_kernel = str(ib["matched_ncu_kernel"])
            matched_seq = ib.get("matched_ncu_launch_seq")
            ncu_ks = _as_list(_as_dict(_as_dict(rec.get("artifacts")).get("ncu")).get("kernels"))
            matched_nks = [
                nk
                for nk in ncu_ks
                if isinstance(nk, dict)
                and nk.get("kernel_name") == matched_ncu_kernel
                and (matched_seq is None or nk.get("launch_seq") == matched_seq)
            ]
            if len(matched_nks) == 1:
                measured_regs = _safe_int(matched_nks[0].get("registers_per_thread"))
            elif len(matched_nks) > 1:
                cand_regs = [_safe_int(nk.get("registers_per_thread")) for nk in matched_nks]
                if all(r is not None for r in cand_regs) and len(set(cand_regs)) == 1:
                    measured_regs = cand_regs[0]

    if isinstance(snap, dict) and isinstance(snap.get("occupancy_curve_points"), list):
        max_hw_regs = _safe_int(snap.get("max_regs_per_thread_hw"), 255) or 255
        if max_hw_regs < 1 or max_hw_regs > 1024:
            max_hw_regs = 255
        snap_smem = _finite_nonneg_float(snap.get("representative_smem_kb"))
        pts = []
        if snap_smem is not None:
            for p in snap["occupancy_curve_points"]:
                if not isinstance(p, dict):
                    continue
                r_pt = _safe_int(p.get("regs"))
                o_pt = _finite_nonneg_float(p.get("occ_pct"))
                if r_pt is not None and 1 <= r_pt <= max_hw_regs and o_pt is not None and 0.0 <= o_pt <= 100.0:
                    pts.append(p)
        if not snap.get("occupancy_model_supported") or snap_smem is None or not pts:
            return {
                "supported": False,
                "unavailable_reason": "No feasible kernel schedule or occupancy model unavailable for this target/depth.",
                "arch": snap.get("arch") or plan.get("arch") or "unknown",
                "points": [],
                "cliffs": [],
            }
        rep_target = str(snap.get("representative_target") or "")
        # Only overlay measured_regs if plan had a bound target matching the representative curve
        overlay_regs = measured_regs if (matched_ncu_kernel and _as_dict(rec.get("identity_binding")).get("matched_plan_target") == rep_target) else None
        return {
            "supported": True,
            "arch": str(snap.get("arch") or ""),
            "min_regs": int(_safe_int(pts[0]["regs"], 8) or 8),
            "max_regs": int(_safe_int(pts[-1]["regs"], 255) or 255),
            "threads": _safe_int(snap.get("representative_threads"), 128),
            "smem_kb": snap.get("representative_smem_kb"),
            "label": f"{rep_target} ({snap.get('representative_threads')} thr/CTA, {_fmt_num(snap.get('representative_smem_kb'), '.1f')} KiB SMEM)",
            "est_regs": _safe_int(snap.get("representative_est_regs")),
            "next_cliff": _safe_int(snap.get("representative_next_cliff")),
            "measured_regs": overlay_regs,
            "measured_kernel": matched_ncu_kernel if overlay_regs is not None else None,
            "points": pts,
        }

    # Fallback ONLY when an exact preset matches `plan["device"]` AND a real feasible schedule exists (NEVER RTX 5090 default!)
    dev = None
    dev_name = str(plan.get("device") or "")
    for g in GPU_PRESETS.values():
        if g.name == dev_name:
            dev = g
            break
    if dev is None:
        return {
            "supported": False,
            "unavailable_reason": f"Device {dev_name!r} has no embedded capability snapshot and does not match a built-in preset.",
            "arch": str(plan.get("arch") or "unknown"),
            "points": [],
        }

    cap = get_arch_capability(dev)
    best_sched: dict[str, Any] | None = None
    sched_name = ""
    for ks in _as_list(plan.get("kernel_schedules")):
        if isinstance(ks, dict) and isinstance(ks.get("best_schedule"), dict):
            best_sched = ks["best_schedule"]
            sched_name = str(ks.get("target") or "GEMM")
            break
    if best_sched is None and isinstance(plan.get("non_gemm_schedules"), dict):
        for fam in ("attention", "reduction"):
            for item in _as_list(plan["non_gemm_schedules"].get(fam)):
                if isinstance(item, dict) and isinstance(item.get("best_schedule"), dict):
                    best_sched = item["best_schedule"]
                    sched_name = str(item.get("target") or fam)
                    break
            if best_sched is not None:
                break
    if best_sched is None or not cap.occupancy_model_supported:
        return {
            "supported": False,
            "unavailable_reason": "No feasible kernel schedule available to plot register-occupancy curve.",
            "arch": cap.arch,
            "points": [],
        }

    nw = _safe_int(best_sched.get("num_warps"), 4) or 4
    threads = _safe_int(best_sched.get("block_threads")) or max(cap.warp_size, nw * cap.warp_size)
    smem_f = _finite_nonneg_float(best_sched.get("staged_smem_kb"))
    if smem_f is None:
        return {
            "supported": False,
            "unavailable_reason": "Missing or invalid staged_smem_kb in kernel schedule.",
            "arch": cap.arch,
            "points": [],
        }
    smem_b_f = smem_f * 1024.0
    if not math.isfinite(smem_b_f) or smem_b_f > 1e12:
        return {
            "supported": False,
            "unavailable_reason": "Invalid or overflowing staged_smem_kb in kernel schedule.",
            "arch": cap.arch,
            "points": [],
        }
    smem_bytes = int(round(smem_b_f))
    pts = []
    for r in range(8, cap.max_regs_per_thread_hw + 1):
        occ = compute_sm_occupancy(
            regs_per_thread=r,
            threads_per_cta=threads,
            smem_bytes_per_cta=smem_bytes,
            device=dev,
        )
        pts.append(
            {
                "regs": r,
                "occ_pct": round(float(occ["occupancy_pct"]), 2),
                "ctas": int(occ["resident_ctas_per_sm"]),
                "limiter": str(occ["limiting_resource"]),
            }
        )
    return {
        "supported": True,
        "arch": cap.arch,
        "min_regs": 8,
        "max_regs": cap.max_regs_per_thread_hw,
        "threads": threads,
        "smem_kb": round(smem_bytes / 1024.0, 2),
        "label": f"{sched_name} ({threads} thr/CTA, {smem_f:.1f} KiB SMEM)",
        "est_regs": _safe_int(best_sched.get("est_regs_per_thread")),
        "next_cliff": _safe_int(best_sched.get("next_reg_cliff_down")),
        "measured_regs": None,
        "measured_kernel": None,
        "points": pts,
    }


def _build_bank_conflict_grid(plan: dict[str, Any]) -> dict[str, Any]:
    """Build SMEM bank-index comparison grid using canonical `_apply_cute_swizzle` without row overruns."""
    import re as _re
    from .devices import dtype_bytes
    from .layout_analyzer import _apply_cute_swizzle

    tile_cols: int | None = None
    elem_bytes = 2
    swizzle_tuple: tuple[int, int, int] | None = None
    swiz_label = "none"
    tile_label = ""

    for ks in _as_list(plan.get("kernel_schedules")):
        if isinstance(ks, dict) and isinstance(ks.get("best_schedule"), dict):
            b0 = ks["best_schedule"]
            tile_cols = _safe_int(b0.get("BLOCK_K"))
            pr = ks.get("problem") or {}
            if isinstance(pr, dict) and pr.get("dtype"):
                try:
                    elem_bytes = max(1, int(round(float(dtype_bytes(pr["dtype"])))))
                except Exception:
                    elem_bytes = 2
            sba = b0.get("smem_bank_audit") or {}
            if isinstance(sba, dict):
                if sba.get("elem_bytes") is not None:
                    elem_bytes = _safe_int(sba.get("elem_bytes"), elem_bytes) or elem_bytes
                cs = sba.get("cute_swizzle")
                if isinstance(cs, dict) and all(k in cs for k in ("B", "M", "S")):
                    sb, sm, ss = _safe_int(cs["B"], 0), _safe_int(cs["M"], 0), _safe_int(cs["S"], 0)
                    if sb is not None and sm is not None and ss is not None and sb >= 0 and sm >= 0 and ss >= sb:
                        swizzle_tuple = (sb, sm, ss)
                        swiz_label = f"Swizzle<{sb},{sm},{ss}>"
                if swizzle_tuple is None:
                    mode_str = str(b0.get("smem_swizzle") or sba.get("recommended_mode") or "")
                    m_sw = _re.search(r"Swizzle<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>", mode_str)
                    if m_sw:
                        sb, sm, ss = int(m_sw.group(1)), int(m_sw.group(2)), int(m_sw.group(3))
                        if ss >= sb:
                            swizzle_tuple = (sb, sm, ss)
                            swiz_label = f"Swizzle<{sb},{sm},{ss}>"
            tile_label = f"{ks.get('target', 'GEMM')} (cols={tile_cols}, {elem_bytes}B/elem)"
            break

    if tile_cols is None or tile_cols <= 0:
        return {
            "supported": False,
            "unavailable_reason": "No feasible SMEM-tiled GEMM schedule in plan to render 32-bank access grid.",
        }

    n_rows = 8
    row_stride_bytes = max(4, tile_cols * elem_bytes)
    # Clamp displayed word columns strictly to logical row width so cells NEVER overrun into the next row!
    n_word_cols = min(32, max(1, row_stride_bytes // 4))
    naive_banks: list[list[int]] = []
    swiz_banks: list[list[int]] = []
    naive_col0_hits = [0] * 32
    swiz_col0_hits = [0] * 32

    for r in range(32):
        addr = r * row_stride_bytes
        naive_col0_hits[(addr // 4) % 32] += 1
        addr_sw = _apply_cute_swizzle(addr, swizzle_tuple)
        swiz_col0_hits[(addr_sw // 4) % 32] += 1

    for r in range(n_rows):
        row_n: list[int] = []
        row_s: list[int] = []
        for c in range(n_word_cols):
            addr = r * row_stride_bytes + c * 4
            row_n.append((addr // 4) % 32)
            row_s.append((_apply_cute_swizzle(addr, swizzle_tuple) // 4) % 32)
        naive_banks.append(row_n)
        swiz_banks.append(row_s)

    return {
        "supported": True,
        "label": tile_label,
        "swizzle_label": swiz_label,
        "n_word_cols": n_word_cols,
        "naive_max_way": max(naive_col0_hits),
        "swizzled_max_way": max(swiz_col0_hits),
        "naive_col0_hits": naive_col0_hits,
        "swiz_col0_hits": swiz_col0_hits,
        "naive_grid": naive_banks,
        "swiz_grid": swiz_banks,
    }


def render_optimize_html_report(
    plan: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> str:
    """Render an offline interactive HTML report for `optimize_module` (Pareto, reg cliffs, SMEM swizzle, evidence)."""
    plan = _as_dict(plan)
    rep_title = title or f"Proofline Optimize — {plan.get('model', 'Model')} on {plan.get('device', 'GPU')}"
    b = _as_dict(plan.get("bounds_summary_us"))
    ec = _as_dict(plan.get("execution_contract"))
    ev_tiers = _as_dict(plan.get("evidence_tiers"))
    plans = [p for p in _as_list(plan.get("counterfactual_plans")) if isinstance(p, dict)]
    pareto_ids = [x for x in _as_list(plan.get("pareto_frontier")) if isinstance(x, str)]
    occ_data = _build_occupancy_cliff_series(plan)
    bank_data = _build_bank_conflict_grid(plan)

    # KPI strip (phase-aligned baseline!)
    cap_pct = b.get("compiler_captures_headroom_pct")
    cap_pct_str = _fmt_num(cap_pct, ".1f", fallback="")
    cap_kpi = f"{cap_pct_str}%" if (isinstance(cap_pct, (int, float)) and not isinstance(cap_pct, bool) and cap_pct_str) else str(b.get("headroom_status", "n/a"))
    ph_scope = str(ec.get("phase_scope") or "fwd")
    base_kpi_us = b.get("T_baseline_phase_us", b.get("T_eager_us"))
    base_kpi_lbl = f"Baseline Proxy ({ph_scope}, us)" if b.get("baseline_phase_is_proxy") else f"Baseline ({ph_scope}, us)"
    kpis = [
        ("Device / Arch", f"{plan.get('device', '')} ({plan.get('arch', '')})"),
        ("Depth / Phase", f"{plan.get('depth', '')} / {ph_scope} ({plan.get('dtype', '')})"),
        (base_kpi_lbl, base_kpi_us),
        ("Canonical Stage (us)", b.get("T_canonical_stage_us")),
        ("Abs Floor (us)", b.get("T_abs_floor_us")),
        ("Compiler Capture", cap_kpi),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-k">{_esc(k)}</div><div class="kpi-v">{_esc(_fmt_num(v, ".2f") if isinstance(v, float) else v)}</div></div>'
        for k, v in kpis
        if v is not None
    )

    inconsistent_banner_html = ""
    if b.get("inconsistent_bounds"):
        inc_ids = ", ".join(str(x) for x in _as_list(b.get("inconsistent_plan_ids"))) or "unknown"
        inc_rsn = b.get("inconsistent_bounds_reason")
        if b.get("dag_work_valid") is False or inc_rsn == "invalid_dag_work":
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">INVALID DAG WORK DETECTED:</strong> '
                f'DAG contains invalid/non-finite/negative node work; bounds for plan(s) <code>{_esc(inc_ids)}</code> '
                "cannot be certified and comparative speedups/Pareto rankings are withheld."
                "</section>"
            )
        elif inc_rsn == "upstream_bounds_veto":
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">UPSTREAM BOUNDS VETO:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> were rejected by an upstream bounds flag; '
                "certified Pareto rankings and comparative speedups for vetoed plans are withheld."
                "</section>"
            )
        elif inc_rsn == "blueprint_fwd_below_floor":
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">BLUEPRINT FORWARD BOUNDS VIOLATION:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> report blueprint forward cost below <code>T_abs_floor_fwd_us</code>; '
                "certified Pareto rankings and comparative speedups are withheld."
                "</section>"
            )
        elif inc_rsn == "mixed_bounds_violations":
            bf_ids = ", ".join(str(x) for x in _as_list(b.get("below_floor_plan_ids"))) or "none"
            uv_ids = ", ".join(str(x) for x in _as_list(b.get("upstream_veto_plan_ids"))) or "none"
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">INCONSISTENT BOUNDS DETECTED:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> failed bounds verification '
                f'(below_floor: <code>{_esc(bf_ids)}</code>, upstream_veto: <code>{_esc(uv_ids)}</code>); '
                "certified Pareto rankings and comparative speedups for violating plans are withheld."
                "</section>"
            )
        else:
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">INCONSISTENT BOUNDS DETECTED:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> fall below <code>T_abs_floor_us</code>; '
                "certified Pareto rankings and comparative speedups for violating plans are withheld."
                "</section>"
            )

    from .optimizer import _revalidate_plan_paired_benchmark

    ext = plan.get("external_evidence") if isinstance(plan.get("external_evidence"), dict) else {}
    bench = ext.get("paired_benchmark")
    bench_val = _revalidate_plan_paired_benchmark(plan)
    ev_tiers_eff = dict(ev_tiers)
    if isinstance(bench_val, dict) and (bench_val.get("valid") is not True or "paired_candidate_speedup" in ev_tiers_eff):
        ev_tiers_eff["paired_candidate_speedup"] = str(bench_val.get("derived_evidence_tier") or "UNMEASURED")
    elif bench_val is None and "paired_candidate_speedup" in ev_tiers_eff:
        ev_tiers_eff["paired_candidate_speedup"] = "UNMEASURED"

    ev_badges = "".join(
        f'<span class="badge {_badge_cls(str(v))}">{_esc(k)}: <strong>{_esc(v)}</strong></span>'
        for k, v in ev_tiers_eff.items()
    )

    # GEMM + Non-GEMM schedule rows
    sched_rows_html: list[str] = []
    for ks in _as_list(plan.get("kernel_schedules"))[:8]:
        if not isinstance(ks, dict):
            continue
        best = _as_dict(ks.get("best_schedule"))
        pr = _as_dict(ks.get("problem"))
        sched_rows_html.append(
            "<tr>"
            f"<td>{_esc(ks.get('target'))} (x{_esc(ks.get('instance_count', 1))})</td>"
            f"<td>GEMM [{_esc(pr.get('M'))}x{_esc(pr.get('K'))}]x[{_esc(pr.get('K'))}x{_esc(pr.get('N'))}]</td>"
            f"<td>{_esc(best.get('schedule_kind', 'n/a'))}</td>"
            f"<td>{_esc(best.get('BLOCK_M', '-'))}x{_esc(best.get('BLOCK_N', '-'))}x{_esc(best.get('BLOCK_K', '-'))} w={_esc(best.get('num_warps', '-'))} s={_esc(best.get('num_stages', '-'))}</td>"
            f"<td>{_esc(best.get('smem_swizzle', '-'))} ({_esc(best.get('staged_smem_kb', '-'))} KiB)</td>"
            f"<td>{_esc(best.get('occupancy_pct', '-'))}% (regs~{_esc(best.get('est_regs_per_thread', '-'))})</td>"
            f"<td>{_fmt_num(best.get('est_effective_us'), '.2f', '-')} us ({_esc(best.get('binding', '-'))})</td>"
            "</tr>"
        )
    ng = _as_dict(plan.get("non_gemm_schedules"))
    for att in _as_list(ng.get("attention"))[:6]:
        if not isinstance(att, dict):
            continue
        best = _as_dict(att.get("best_schedule"))
        pr = _as_dict(att.get("problem"))
        sched_rows_html.append(
            "<tr>"
            f"<td>{_esc(att.get('target'))}</td>"
            f"<td>Attn/{_esc(att.get('variant'))} B={_esc(pr.get('batch'))} H={_esc(pr.get('num_q_heads'))}/{_esc(pr.get('num_kv_heads'))} Q={_esc(pr.get('q_len'))} KV={_esc(pr.get('kv_len'))} D={_esc(pr.get('head_dim'))}</td>"
            f"<td>{_esc(best.get('schedule_kind', 'n/a'))}</td>"
            f"<td>Br={_esc(best.get('Br', '-'))} Bc={_esc(best.get('Bc', '-'))} skv={_esc(best.get('split_kv', '-'))} w={_esc(best.get('num_warps', '-'))}</td>"
            f"<td>{_esc(best.get('smem_swizzle', '-'))} ({_esc(best.get('staged_smem_kb', '-'))} KiB)</td>"
            f"<td>{_esc(best.get('occupancy_pct', '-'))}% (SFU/MMA={_esc(best.get('sfu_to_mma_ratio', '-'))}x)</td>"
            f"<td>{_fmt_num(best.get('est_effective_us'), '.2f', '-')} us ({_esc(best.get('binding', '-'))})</td>"
            "</tr>"
        )
    for red in _as_list(ng.get("reduction"))[:6]:
        if not isinstance(red, dict):
            continue
        best = red.get("best_schedule") if isinstance(red.get("best_schedule"), dict) else {}
        pr = red.get("problem") if isinstance(red.get("problem"), dict) else {}
        sched_rows_html.append(
            "<tr>"
            f"<td>{_esc(red.get('target'))}</td>"
            f"<td>{_esc(red.get('op_kind'))} rows={_esc(pr.get('num_rows'))} H={_esc(pr.get('hidden_dim'))}</td>"
            f"<td>{_esc(best.get('schedule_kind', 'n/a'))}</td>"
            f"<td>thr={_esc(best.get('block_threads', '-'))} vec={_esc(best.get('vector_load_bytes', '-'))}B pass={_esc(best.get('hbm_read_passes', '-'))}</td>"
            f"<td>SMEM {_esc(best.get('staged_smem_kb', '-'))} KiB</td>"
            f"<td>{_esc(best.get('occupancy_pct', '-'))}% (regs~{_esc(best.get('est_regs_per_thread', '-'))})</td>"
            f"<td>{_fmt_num(best.get('est_effective_us'), '.2f', '-')} us ({_esc(best.get('binding', '-'))})</td>"
            "</tr>"
        )

    sched_table_html = ""
    if sched_rows_html:
        sched_table_html = (
            '<section class="card"><h2>Solved Low-Level Kernel Schedules (GEMM &amp; Non-GEMM)</h2>'
            '<div class="tbl-wrap"><table><thead><tr>'
            "<th>Target</th><th>Problem</th><th>Strategy</th><th>Tile / Launch</th><th>SMEM / Swizzle</th><th>Occ / Pressure</th><th>Est Latency / Wall</th>"
            f'</tr></thead><tbody>{"".join(sched_rows_html)}</tbody></table></div></section>'
        )

    # Hardware Reconciliation & Paired Benchmark Section
    rec = ext.get("hardware_reconciliation")
    rec_html = ""
    if isinstance(rec, dict) and isinstance(rec.get("reconciliation_checks"), list):
        r_rows = []
        for chk in rec["reconciliation_checks"]:
            if not isinstance(chk, dict):
                continue
            r_rows.append(
                "<tr>"
                f"<td>{_esc(chk.get('check'))}</td>"
                f'<td><span class="badge {_badge_cls(str(chk.get("status")))}">{_esc(chk.get("status"))}</span></td>'
                f'<td><span class="badge {_badge_cls(str(chk.get("evidence_tier")))}">{_esc(chk.get("evidence_tier"))}</span></td>'
                f"<td>{_esc(chk.get('predicted'))}</td>"
                f"<td>{_esc(chk.get('observed'))}</td>"
                f"<td>{_esc(chk.get('action'))}</td>"
                "</tr>"
            )
        if r_rows:
            rec_html = (
                '<section class="card"><h2>Hardware Evidence Reconciliation (Predicted vs Compiled / Measured)</h2>'
                '<div class="tbl-wrap"><table><thead><tr>'
                "<th>Check</th><th>Verdict</th><th>Evidence</th><th>Predicted</th><th>Observed</th><th>Action</th>"
                f'</tr></thead><tbody>{"".join(r_rows)}</tbody></table></div></section>'
            )

    bench_html = ""
    if bench is not None or isinstance(bench_val, dict):
        if isinstance(bench_val, dict) and bench_val.get("valid") is True and isinstance(bench, dict):
            pc = bench.get("paired_comparison") if isinstance(bench.get("paired_comparison"), dict) else {}
            bu = bench.get("baseline_us") if isinstance(bench.get("baseline_us"), dict) else {}
            cu = bench.get("candidate_us") if isinstance(bench.get("candidate_us"), dict) else {}
            derived_tier = str(bench_val.get("derived_evidence_tier") or "UNMEASURED")
            bench_html = (
                '<section class="card"><h2>Paired Measured Benchmark &amp; Parity Gate</h2>'
                f'<p><span class="badge {_badge_cls(str(bench.get("verdict")))}">{_esc(bench.get("verdict"))}</span> '
                f'<span class="badge {_badge_cls(derived_tier)}">{_esc(derived_tier)}</span> '
                f"Baseline median={_esc(_fmt_num(bu.get('median_us'), '.2f'))} us vs Candidate median={_esc(_fmt_num(cu.get('median_us'), '.2f'))} us "
                f"| Speedup={_esc(_fmt_num(pc.get('speedup_median_x'), '.3f'))}x (95% CI {_esc(pc.get('speedup_ci95_x'))}) "
                f"| Parity passed={_esc(bench.get('parity_passed'))}</p></section>"
            )
        else:
            rej_tier = str(bench_val.get("derived_evidence_tier") if isinstance(bench_val, dict) else "UNMEASURED")
            rej_reason = str(bench_val.get("reason") if isinstance(bench_val, dict) else "missing_validation_record")
            bench_html = (
                '<section class="card"><h2>Paired Measured Benchmark &amp; Parity Gate</h2>'
                f'<p><span class="badge b-bad">REJECTED</span> '
                f'<span class="badge {_badge_cls(rej_tier)}">{_esc(rej_tier)}</span> '
                f"Attached benchmark rejected by validator ({_esc(rej_reason)}); speedup, CI, and parity claims withheld.</p></section>"
            )

    mk_raw = plan.get("inter_kernel_boundary_analysis")
    mk_html = ""
    mk_payload: dict[str, Any] = {}
    if isinstance(mk_raw, dict) and mk_raw.get("applicable") is True:
        from .optimizer import evaluate_megakernel_certification

        mk_bt = mk_raw.get("boundary_tax_breakdown_us") if isinstance(mk_raw.get("boundary_tax_breakdown_us"), dict) else {}
        mk_rw = mk_raw.get("resource_wall") if isinstance(mk_raw.get("resource_wall"), dict) else {}
        mk_ev = evaluate_megakernel_certification(mk_raw)
        mk_feas = mk_ev["feasible"]
        mk_certified = mk_ev["certified"]
        mk_regime = str(mk_raw.get("regime") or "unknown")
        mk_sp = mk_ev["speedup_vs_seq_graph_x"]
        mk_sp_txt = (
            f"{_fmt_num(mk_sp, '.2f')}x vs CUDA Graph" + ("" if mk_certified else " (uncertified)")
            if mk_sp is not None
            else "n/a"
        )
        mk_stages_list = [s for s in _as_list(mk_raw.get("timeline_stages")) if isinstance(s, dict)]
        mk_trunc = (
            f"Showing first {len(mk_stages_list)} of {mk_raw.get('timeline_total_stages')} stages."
            if mk_raw.get("timeline_truncated")
            else ""
        )
        mk_badge_txt = "FEASIBLE" if mk_certified else ("FEASIBLE (UNCERTIFIED)" if mk_feas else "INFEASIBLE")
        mk_badge_cls = _badge_cls("OK") if mk_certified else (_badge_cls("WARN") if mk_feas else _badge_cls("INFEASIBLE"))
        mk_badges = (
            f'<span class="badge {mk_badge_cls}">'
            f'{mk_badge_txt}</span> '
            f'<span class="badge {_badge_cls("ESTIMATED")}">ESTIMATED</span> '
            f'<span class="badge b-info">regime: {_esc(mk_regime)}</span> '
            f'<span class="badge b-muted">SMEM: {_esc(_fmt_num(mk_rw.get("unified_smem_kb"), ".1f"))}/{_esc(_fmt_num(mk_rw.get("smem_limit_per_cta_kb"), ".0f"))} KiB</span> '
            f'<span class="badge b-muted">Regs: {_esc(mk_rw.get("unified_regs_per_thread", "-"))}/{_esc(mk_rw.get("reg_budget_per_thread", "-"))}/thr</span> '
            f'<span class="badge b-muted">Tax: {_esc(_fmt_num(mk_raw.get("boundary_tax_share_pct"), ".1f"))}% ({_esc(mk_sp_txt)})</span>'
        )
        mk_breakdown_txt = (
            f"Seq CUDA Graph {_fmt_num(mk_ev['t_seq_graph_us'], '.2f')} us -> "
            f"Persistent Megakernel {_fmt_num(mk_ev['t_megakernel_est_us'], '.2f')} us "
            f"(floor {_fmt_num(mk_ev['t_abs_floor_us'], '.2f')} us) | "
            f"Launch {_fmt_num(mk_bt.get('graph_launch_overhead_us'), '.2f')} us · "
            f"Grid Drain {_fmt_num(mk_bt.get('grid_drain_and_sync_us'), '.2f')} us · "
            f"Tail Waves {_fmt_num(mk_bt.get('recoverable_tail_wave_bubble_us'), '.2f')} us · "
            f"Store||Load Overlap {_fmt_num(mk_bt.get('store_load_overlap_recoverable_us'), '.2f')} us · "
            f"Atomic Sync -{_fmt_num(mk_bt.get('megakernel_atomic_sync_overhead_us'), '.2f')} us"
        )
        mk_html = (
            '<section class="card">'
            '<h2>Inter-Kernel Boundaries: Sequential Kernels vs Persistent Megakernel Timeline</h2>'
            f'<div class="badges" style="margin-bottom:10px">{mk_badges}</div>'
            f'<div class="note" style="margin:0 0 8px 0">{_esc(mk_breakdown_txt)}</div>'
            '<svg id="megatimeline" viewBox="0 0 960 215"></svg>'
            '<div id="mega-info" class="note">Hover any stage bar to inspect sequential boundary bubbles vs persistent Store||Load overlap.</div>'
            + (f'<div class="note">{_esc(mk_trunc)}</div>' if mk_trunc else "")
            + (f'<div class="note">{_esc(mk_raw.get("recommendation"))}</div>' if mk_raw.get("recommendation") else "")
            + "</section>"
        )
        mk_payload = {
            "applicable": True,
            "t_seq_graph_us": mk_ev["t_seq_graph_us"],
            "t_megakernel_est_us": mk_ev["t_megakernel_est_us"],
            "t_abs_floor_us": mk_ev["t_abs_floor_us"],
            "feasible": mk_feas,
            "stages": mk_stages_list,
        }

    safe_json = json.dumps(
        _sanitize_html_json(
            {
                "plans": plans,
                "pareto": pareto_ids,
                "occ": occ_data,
                "bank": bank_data,
                "mega": mk_payload,
            }
        ),
        ensure_ascii=False,
        allow_nan=False,
    ).replace("</", "<\\/")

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
.wrap {{ max-width:1200px; margin:0 auto; display:grid; gap:18px; }}
header {{ display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; border-bottom:1px solid var(--border); padding-bottom:12px; }}
h1 {{ margin:0; font-size:21px; }}
h2 {{ margin:0 0 10px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:.04em; }}
.sub {{ color:var(--muted); font-size:13px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; }}
.kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }}
.kpi-k {{ font-size:12px; color:var(--muted); }}
.kpi-v {{ font-size:18px; font-weight:600; margin-top:4px; }}
.badges {{ display:flex; flex-wrap:wrap; gap:8px; }}
.badge {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:11px; border:1px solid var(--border); background:#0b0f14; }}
.b-ok {{ border-color:var(--ok); color:var(--ok); }}
.b-info {{ border-color:var(--accent); color:var(--accent); }}
.b-warn {{ border-color:var(--warn); color:var(--warn); }}
.b-bad {{ border-color:var(--bad); color:var(--bad); }}
.b-muted {{ color:var(--muted); }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:18px; }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
svg {{ width:100%; height:auto; display:block; }}
.note {{ margin-top:8px; font-size:12px; color:var(--muted); min-height:20px; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
th,td {{ text-align:left; padding:7px 9px; border-bottom:1px solid var(--border); }}
th {{ color:var(--muted); font-weight:600; white-space:nowrap; }}
.tabs {{ display:flex; gap:8px; margin-bottom:10px; }}
.tab-btn {{ background:#0b0f14; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; }}
.tab-btn.active {{ border-color:var(--accent); color:var(--accent); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(rep_title)}</h1>
    <div class="sub">Generated offline by Proofline &middot; Low-Level Optimization Report</div>
  </header>
  <section class="kpis">{kpi_html}</section>
  {inconsistent_banner_html}
  <section class="card"><h2>Evidence Provenance</h2><div class="badges">{ev_badges}</div></section>
  <div class="grid2">
    <section class="card">
      <h2>Counterfactual Plans (Effort vs Latency Pareto)</h2>
      <svg id="pareto" viewBox="0 0 560 300"></svg>
      <div id="pareto-info" class="note">Hover a bar to inspect latency, HBM traffic, and speedup.</div>
    </section>
    <section class="card">
      <h2>Register-Occupancy Cliff Curve</h2>
      <svg id="regcliff" viewBox="0 0 560 300"></svg>
      <div id="cliff-info" class="note">Hover curve to inspect active CTAs/SM and occupancy limiter.</div>
    </section>
  </div>
  <section class="card">
    <h2>32-Bank Shared Memory Conflict &amp; XOR-Swizzle Visualizer</h2>
    <div class="tabs">
      <button id="btn-naive" class="tab-btn active" type="button">Naive Unpadded</button>
      <button id="btn-swiz" class="tab-btn" type="button">CuTe XOR Swizzle</button>
      <span id="bank-summary" class="note" style="margin:4px 0 0 8px;"></span>
    </div>
    <svg id="bankgrid" viewBox="0 0 960 220"></svg>
  </section>
  {mk_html}
  {sched_table_html}
  {rec_html}
  {bench_html}
</div>
<script>
const OPT = {safe_json};
const NS = 'http://www.w3.org/2000/svg';
function mk(svg, tag, attrs, txt) {{
  const n = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attrs||{{}})) n.setAttribute(k, v);
  if (txt !== undefined) n.textContent = txt;
  svg.appendChild(n);
  return n;
}}
function fmtPos(v, dec) {{
  if (typeof v !== 'number' || !Number.isFinite(v)) return 'N/A';
  if (v === 0) return (0).toFixed(dec);
  const s = v.toFixed(dec);
  if (Number(s) === 0 || Math.abs(v) >= 1e9) return v.toExponential(2);
  return s;
}}
(function drawPareto() {{
  const svg = document.getElementById('pareto');
  const info = document.getElementById('pareto-info');
  const plans = (OPT.plans || []).filter(p => p && typeof p === 'object');
  const planNum = (p, rawK, dispK) => {{
    if (Object.prototype.hasOwnProperty.call(p, rawK)) {{
      return (typeof p[rawK] === 'number' && Number.isFinite(p[rawK]) && p[rawK] >= 0) ? p[rawK] : null;
    }}
    if (typeof p[dispK] === 'number' && Number.isFinite(p[dispK]) && p[dispK] >= 0) return p[dispK];
    return null;
  }};
  const validUs = plans.map(p => planNum(p, 'est_latency_us_raw', 'est_latency_us')).filter(v => v !== null);
  if (!plans.length || !validUs.length) {{ mk(svg,'text',{{x:280,y:150,fill:'#8b949e','text-anchor':'middle'}},'No finite counterfactual plans'); return; }}
  const posUs = validUs.filter(v => v > 0);
  const maxUs = posUs.length ? Math.max(...posUs) : 0;
  const left = 195, maxW = 290, barH = 34, gap = 16;
  const pset = new Set(OPT.pareto || []);
  plans.forEach((pl, i) => {{
    const y = 26 + i * (barH + gap);
    const us = planNum(pl, 'est_latency_us_raw', 'est_latency_us');
    const hbm = planNum(pl, 'est_hbm_mb_raw', 'est_hbm_mb');
    const spVal = planNum(pl, 'speedup_vs_baseline_x_raw', 'speedup_vs_baseline_x');
    const hasUs = us !== null;
    const hasSp = spVal !== null && spVal > 0;
    const w = (hasUs && maxUs > 0) ? ((us / maxUs) * maxW) : 0;
    const visW = (hasUs && us > 0 && w < 1.5) ? 1.5 : w;
    const bstat = pl.activation_budget_status || 'not_applicable';
    const budgetBad = pl.budget_verified === false || (bstat !== 'not_applicable' && bstat !== 'satisfied');
    const boundsBad = Boolean(pl.bounds_inconsistent) || pl.bounds_consistent === false;
    const certBad = pl.feasible !== true || pl.certified_feasible !== true || boundsBad || budgetBad;
    const col = certBad ? '#f85149' : (pset.has(pl.plan_id) ? '#3fb950' : '#58a6ff');
    const lbl = (pset.has(pl.plan_id) && !certBad ? '* ' : '') + pl.plan_id + (boundsBad ? ' [INCONSISTENT]' : (pl.feasible !== true ? ' [INFEASIBLE]' : (pl.certified_feasible !== true ? ' [UNCERTIFIED]' : '')));
    mk(svg,'text',{{x:left-8,y:y+21,fill:'#e6edf3','font-size':11.5,'text-anchor':'end'}},lbl);
    if (visW > 0) {{
      mk(svg,'rect',{{x:left,y,width:visW,height:barH,rx:3,fill:hasUs?col:'#30363d'}});
    }}
    const r = mk(svg,'rect',{{x:left,y,width:Math.max(12, visW),height:barH,fill:'transparent',style:'cursor:pointer'}});
    const usShort = hasUs ? ((us > 0 && us < 10) ? fmtPos(us, 4) : fmtPos(us, 2)) : 'N/A';
    const txtVal = hasUs ? `${{usShort}} us (${{(hasSp && !certBad) ? fmtPos(spVal, 2) + 'x' : 'N/A'}})` : 'N/A';
    mk(svg,'text',{{x:left+visW+7,y:y+21,fill:'#c9d1d9','font-size':11}},txtVal);
    r.addEventListener('mouseenter', () => {{
      const hbmTxt = hbm !== null ? `${{fmtPos(hbm, 3)}} MB` : 'N/A';
      info.textContent = `${{pl.title}} | ${{hasUs ? fmtPos(us, 4) + ' us' : 'N/A'}} | HBM=${{hbmTxt}} | effort=${{pl.effort}} | feasible=${{pl.feasible}} | budget=${{bstat}}`;
    }});
  }});
}})();
(function drawCliff() {{
  const svg = document.getElementById('regcliff');
  const info = document.getElementById('cliff-info');
  const occ = OPT.occ || {{}};
  const pts = occ.points || [];
  if (!occ.supported || !pts.length) {{
    mk(svg,'text',{{x:280,y:150,fill:'#8b949e','font-size':12,'text-anchor':'middle'}}, occ.unavailable_reason || 'Occupancy cliff curve unavailable');
    return;
  }}
  const W=560, H=300, pL=48, pR=18, pT=22, pB=38;
  const rMin = Number(occ.min_regs || pts[0].regs || 8);
  const rMax = Number(occ.max_regs || pts[pts.length-1].regs || 255);
  const sx = r => pL + ((r - rMin) / Math.max(1, rMax - rMin)) * (W - pL - pR);
  const sy = o => H - pB - (o / 100.0) * (H - pT - pB);
  mk(svg,'rect',{{x:pL,y:pT,width:W-pL-pR,height:H-pT-pB,fill:'#0d1117',stroke:'#30363d'}});
  [25,50,75,100].forEach(v => {{
    mk(svg,'line',{{x1:pL,y1:sy(v),x2:W-pR,y2:sy(v),stroke:'#21262d'}});
    mk(svg,'text',{{x:pL-6,y:sy(v)+4,fill:'#8b949e','font-size':10,'text-anchor':'end'}},`${{v}}%`);
  }});
  // True step-after SVG path (never diagonally interpolating discrete register allocation cliffs!)
  let dPath = `M${{sx(pts[0].regs).toFixed(1)}},${{sy(pts[0].occ_pct).toFixed(1)}}`;
  for (let i = 1; i < pts.length; i++) {{
    dPath += ` H${{sx(pts[i].regs).toFixed(1)}} V${{sy(pts[i].occ_pct).toFixed(1)}}`;
  }}
  mk(svg,'path',{{d:dPath,fill:'none',stroke:'#58a6ff','stroke-width':2.2}});
  if (typeof occ.est_regs === 'number' && Number.isFinite(occ.est_regs)) {{
    const x = sx(Math.min(rMax, Math.max(rMin, occ.est_regs)));
    mk(svg,'line',{{x1:x,y1:pT,x2:x,y2:H-pB,stroke:'#d29922','stroke-dasharray':'4,3','stroke-width':1.6}});
    mk(svg,'text',{{x:Math.min(W-80,x+4),y:pT+14,fill:'#d29922','font-size':10.5}},`est=${{occ.est_regs}}`);
  }}
  if (typeof occ.measured_regs === 'number' && Number.isFinite(occ.measured_regs)) {{
    const x = sx(Math.min(rMax, Math.max(rMin, occ.measured_regs)));
    mk(svg,'line',{{x1:x,y1:pT,x2:x,y2:H-pB,stroke:'#3fb950','stroke-width':1.8}});
    mk(svg,'text',{{x:Math.min(W-110,x+4),y:pT+28,fill:'#3fb950','font-size':10.5}},`matched meas=${{occ.measured_regs}}`);
  }}
  pts.forEach(p => {{
    const c = mk(svg,'circle',{{cx:sx(p.regs),cy:sy(p.occ_pct),r:3.2,fill:'transparent',style:'cursor:pointer'}});
    c.addEventListener('mouseenter', () => {{
      info.textContent = `${{occ.label}} | regs/thr=${{p.regs}} -> occ=${{p.occ_pct}}% (${{p.ctas}} CTAs/SM, limiter=${{p.limiter}})`;
    }});
  }});
  mk(svg,'text',{{x:W/2,y:H-8,fill:'#8b949e','font-size':11,'text-anchor':'middle'}},`Registers / Thread (${{occ.arch}}, ${{occ.threads}} thr/CTA, ${{occ.smem_kb}} KiB SMEM)`);
}})();
(function drawBanks() {{
  const svg = document.getElementById('bankgrid');
  const sum = document.getElementById('bank-summary');
  const bn = document.getElementById('btn-naive');
  const bs = document.getElementById('btn-swiz');
  const B = OPT.bank || {{}};
  if (!B.supported) {{
    bn.disabled = true; bs.disabled = true;
    sum.textContent = B.unavailable_reason || 'Bank grid unavailable';
    mk(svg,'text',{{x:480,y:110,fill:'#8b949e','font-size':12,'text-anchor':'middle'}}, B.unavailable_reason || 'No SMEM-tiled GEMM schedule to visualize.');
    return;
  }}
  function render(mode) {{
    svg.innerHTML = '';
    const grid = mode === 'swiz' ? (B.swiz_grid || []) : (B.naive_grid || []);
    const hits = mode === 'swiz' ? (B.swiz_col0_hits || []) : (B.naive_col0_hits || []);
    const way = mode === 'swiz' ? B.swizzled_max_way : B.naive_max_way;
    const nCols = Number(B.n_word_cols || 32);
    sum.textContent = `${{B.label}} | ${{mode==='swiz'?B.swizzle_label:'Unpadded'}} -> col-0 (32-lane stride) max ${{way}}-way bank access (cells show bank ID 0..31)`;
    const cw = 27, ch = 22, pL = 56, pT = 24;
    for (let c=0; c<nCols; c++) {{
      mk(svg,'text',{{x:pL+c*cw+cw/2,y:15,fill:'#8b949e','font-size':9,'text-anchor':'middle'}},`W${{c}}`);
    }}
    grid.forEach((row, r) => {{
      mk(svg,'text',{{x:pL-6,y:pT+r*ch+15,fill:'#8b949e','font-size':10,'text-anchor':'end'}},`Row ${{r}}`);
      row.forEach((bankId, c) => {{
        const h = hits[bankId] || 0;
        const fill = c===0 ? (h<=1?'#1f6f3b':(h<=4?'#8a5a10':'#8b2626')) : '#161b22';
        mk(svg,'rect',{{x:pL+c*cw,y:pT+r*ch,width:cw-2,height:ch-2,rx:3,fill,stroke:'#30363d'}});
        mk(svg,'text',{{x:pL+c*cw+cw/2-1,y:pT+r*ch+14,fill:'#e6edf3','font-size':9,'text-anchor':'middle'}},String(bankId));
      }});
    }});
  }}
  bn.addEventListener('click', () => {{ bn.classList.add('active'); bs.classList.remove('active'); render('naive'); }});
  bs.addEventListener('click', () => {{ bs.classList.add('active'); bn.classList.remove('active'); render('swiz'); }});
  render('naive');
}})();
(function drawMegakernel() {{
  const svg = document.getElementById('megatimeline');
  const info = document.getElementById('mega-info');
  if (!svg) return;
  const M = OPT.mega || {{}};
  const stages = (Array.isArray(M.stages) ? M.stages : []).filter(s => s && typeof s === 'object');
  const isFinNonNeg = v => typeof v === 'number' && Number.isFinite(v) && v >= 0;
  const maxT = Math.max(
    isFinNonNeg(M.t_seq_graph_us) ? M.t_seq_graph_us : 0,
    isFinNonNeg(M.t_megakernel_est_us) ? M.t_megakernel_est_us : 0,
    isFinNonNeg(M.t_abs_floor_us) ? M.t_abs_floor_us : 0
  );
  if (!M.applicable || !stages.length || !(maxT > 0)) {{
    mk(svg,'text',{{x:480,y:105,fill:'#8b949e','text-anchor':'middle'}},'No positive-duration multi-stage inter-kernel timeline available.');
    return;
  }}
  const W=960, pL=138, pR=24, trackW=W-pL-pR;
  const sx = t => pL + (t / maxT) * trackW;
  const defs = mk(svg,'defs',{{}});
  const pat = mk(defs,'pattern',{{id:'bubblehatch',width:6,height:6,patternUnits:'userSpaceOnUse',patternTransform:'rotate(45)'}});
  mk(pat,'rect',{{width:6,height:6,fill:'#4a2c0f'}});
  mk(pat,'line',{{x1:0,y1:0,x2:0,y2:6,stroke:'#d29922','stroke-width':2}});

  // Legend row
  const leg = [['#58a6ff','Compute'],['#39c5cf','Store Act'],['#a371f7','Load Weights'],['url(#bubblehatch)','Boundary Bubble'],['#3fb950','Megakernel Stage']];
  let lx = pL;
  leg.forEach(([col, txt]) => {{
    mk(svg,'rect',{{x:lx,y:10,width:12,height:10,rx:2,fill:col,stroke:'#30363d'}});
    mk(svg,'text',{{x:lx+16,y:19,fill:'#8b949e','font-size':10.5}},txt);
    lx += txt.length * 6.5 + 34;
  }});

  // Track backgrounds
  mk(svg,'text',{{x:pL-10,y:66,fill:'#e6edf3','font-size':11.5,'text-anchor':'end'}},'Sequential (Graph)');
  mk(svg,'rect',{{x:pL,y:44,width:trackW,height:36,rx:4,fill:'#0b0f14',stroke:'#30363d'}});
  mk(svg,'text',{{x:pL-10,y:134,fill:'#e6edf3','font-size':11.5,'text-anchor':'end'}},'Persistent Mega');
  mk(svg,'rect',{{x:pL,y:112,width:trackW,height:36,rx:4,fill:'#0b0f14',stroke:'#30363d'}});

  // Symmetric drawing rule: bound EACH track independently by its own total duration (maxT is ONLY for shared x-axis scaling; kills R12 P2-06!).
  const hasSeqT = isFinNonNeg(M.t_seq_graph_us) && M.t_seq_graph_us > 0;
  const hasMegaT = isFinNonNeg(M.t_megakernel_est_us) && M.t_megakernel_est_us > 0;
  const seqTrackLim = hasSeqT ? (M.t_seq_graph_us * (1 + 1e-6) + 1e-6) : -1;
  const megaTrackLim = hasMegaT ? (M.t_megakernel_est_us * (1 + 1e-6) + 1e-6) : -1;
  let prevSeqEnd = 0;
  stages.forEach(st => {{
    const seqSpanValid = (
      hasSeqT
      && isFinNonNeg(st.seq_start_us)
      && isFinNonNeg(st.seq_end_us)
      && st.seq_start_us + 1e-9 >= prevSeqEnd
      && st.seq_end_us >= st.seq_start_us
      && st.seq_end_us <= seqTrackLim
    );
    if (
      seqSpanValid
      && isFinNonNeg(st.seq_bubble_start_us)
      && st.seq_bubble_start_us + 1e-9 >= prevSeqEnd
      && st.seq_start_us > st.seq_bubble_start_us
    ) {{
      const bx0 = sx(st.seq_bubble_start_us), bx1 = sx(st.seq_start_us), bw = bx1 - bx0;
      if (bw > 0.25) {{
        mk(svg,'rect',{{x:bx0,y:46,width:bw,height:32,fill:'url(#bubblehatch)',stroke:'#d29922','stroke-width':0.6}});
      }}
      const bHit = mk(svg,'rect',{{x:bx0,y:44,width:Math.max(4,bw),height:36,fill:'transparent',style:'cursor:pointer'}});
      bHit.addEventListener('mouseenter', () => {{
        info.textContent = `Boundary before #${{st.stage_id}} (${{st.name}}): bubble=${{isFinNonNeg(st.boundary_bubble_us)?fmtPos(st.boundary_bubble_us,2):'N/A'}} us (launch + grid drain + tail wave)`;
      }});
    }}
    if (seqSpanValid) {{
      prevSeqEnd = st.seq_end_us;
      const sLoadRaw = isFinNonNeg(st.seq_load_end_us) ? st.seq_load_end_us : st.seq_start_us;
      const sCompRaw = isFinNonNeg(st.seq_compute_end_us) ? st.seq_compute_end_us : st.seq_end_us;
      const splitMono = (st.seq_start_us <= sLoadRaw && sLoadRaw <= sCompRaw && sCompRaw <= st.seq_end_us);
      const x0 = sx(st.seq_start_us), x1 = sx(st.seq_end_us);
      if (splitMono) {{
        const xl = sx(sLoadRaw), xc = sx(sCompRaw);
        [[x0, xl, '#a371f7'], [xl, xc, '#58a6ff'], [xc, x1, '#39c5cf']].forEach(([a, b, fill]) => {{
          if (b > a && (b - a) > 0.25) {{
            mk(svg,'rect',{{x:a,y:46,width:b-a,height:32,fill,stroke:'#0d1117','stroke-width':0.5}});
          }}
        }});
      }} else if ((x1 - x0) > 0.25) {{
        mk(svg,'rect',{{x:x0,y:46,width:x1-x0,height:32,fill:'#58a6ff',stroke:'#0d1117','stroke-width':0.5}});
      }}
      const sHit = mk(svg,'rect',{{x:x0,y:44,width:Math.max(4,x1-x0),height:36,fill:'transparent',style:'cursor:pointer'}});
      sHit.addEventListener('mouseenter', () => {{
        info.textContent = `Seq Stage #${{st.stage_id}} ${{st.name}} (${{st.family}}, ${{st.n_ctas}} CTAs): [${{fmtPos(st.seq_start_us,2)}}..${{fmtPos(st.seq_end_us,2)}} us] | load_wt=${{isFinNonNeg(st.load_wt_us)?fmtPos(st.load_wt_us,2):'N/A'}} us, store_act=${{isFinNonNeg(st.store_act_us)?fmtPos(st.store_act_us,2):'N/A'}} us`;
      }});
    }}
    if (hasMegaT && isFinNonNeg(st.mega_start_us) && isFinNonNeg(st.mega_end_us) && st.mega_end_us > st.mega_start_us && st.mega_end_us <= megaTrackLim) {{
      const mx0 = sx(st.mega_start_us), mx1 = sx(st.mega_end_us), mw = mx1 - mx0;
      const mFill = M.feasible ? '#2ea043' : '#6e7681';
      if (mw > 0.25) {{
        mk(svg,'rect',{{x:mx0,y:114,width:mw,height:32,rx:3,fill:mFill,opacity:0.86,stroke:'#0d1117','stroke-width':0.6}});
      }}
      const mHit = mk(svg,'rect',{{x:mx0,y:112,width:Math.max(4,mw),height:36,fill:'transparent',style:'cursor:pointer'}});
      mHit.addEventListener('mouseenter', () => {{
        info.textContent = `Megakernel Stage #${{st.stage_id}} ${{st.name}} (${{st.family}}): [${{fmtPos(st.mega_start_us,2)}}..${{fmtPos(st.mega_end_us,2)}} us] | Store||Load overlapped=${{isFinNonNeg(st.overlapped_us)?fmtPos(st.overlapped_us,2):'N/A'}} us`;
      }});
    }}
  }});

  // Roofline floor vertical marker
  if (typeof M.t_abs_floor_us === 'number' && Number.isFinite(M.t_abs_floor_us)) {{
    const fx = sx(M.t_abs_floor_us);
    mk(svg,'line',{{x1:fx,y1:36,x2:fx,y2:162,stroke:'#f85149','stroke-dasharray':'4,3','stroke-width':1.5}});
    mk(svg,'text',{{x:Math.min(W-135,fx+4),y:175,fill:'#f85149','font-size':10.5}},`T_abs_floor=${{fmtPos(M.t_abs_floor_us, 2)}} us`);
  }}

  // Axis ticks
  [0, 0.25, 0.5, 0.75, 1.0].forEach(frac => {{
    const tx = pL + frac * trackW;
    mk(svg,'line',{{x1:tx,y1:156,x2:tx,y2:162,stroke:'#8b949e'}});
    mk(svg,'text',{{x:tx,y:198,fill:'#8b949e','font-size':10,'text-anchor':'middle'}},`${{fmtPos(frac * maxT, 2)}} us`);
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


def render_blueprint_html_report(
    bp: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> str:
    """Render an offline interactive HTML report for `plan_fusion_blueprint` (kernel bars, backward & remat, Mermaid)."""
    from .optimizer import (
        _infer_blueprint_has_work_standalone,
        _raw_first,
        _validate_blueprint_completeness,
        evaluate_blueprint_step_certification,
    )

    bp = _as_dict(bp)
    rep_title = title or f"Proofline Blueprint — {bp.get('model', 'Model')} on {bp.get('device', 'GPU')}"
    raw_fwd_ks = bp.get("kernels") if isinstance(bp.get("kernels"), list) else []
    raw_bwd_ks = bp.get("backward_kernels") if isinstance(bp.get("backward_kernels"), list) else []
    fwd_ks = [k for k in raw_fwd_ks if isinstance(k, dict)]
    bwd_ks = [k for k in raw_bwd_ks if isinstance(k, dict)]
    raw_saved = bp.get("saved_activations")
    saved = [s for s in raw_saved if isinstance(s, dict)] if isinstance(raw_saved, list) else []
    tsum = bp.get("training_step_summary")

    # Share the EXACT canonical manifest validator & scope/step/budget certification gate with `optimizer.py` (kills R8, R10 & R15 P2-04!)
    from .optimizer import _infer_blueprint_scope

    bp_status = str(bp.get("status") or "unknown")
    inferred_bwd, inferred_eval = _infer_blueprint_scope(bp)
    has_work_bp = _infer_blueprint_has_work_standalone(bp)
    val_info = _validate_blueprint_completeness(
        bp,
        include_backward=inferred_bwd,
        raw_dag_has_work=has_work_bp,
        eval_mode=inferred_eval,
        required_dag_op_ids=None,
        all_dag_op_ids=None,
    )
    bp_cert_ev = evaluate_blueprint_step_certification(bp, val_info)
    bp_whole_feasible = bool(bp_cert_ev["whole_plan_feasible"])
    bp_certified = bool(bp_cert_ev["certified"])
    fwd_sp_v = bp_cert_ev["fwd_speedup_x"]
    if not bp_whole_feasible:
        fwd_sp_txt = "INFEASIBLE"
    elif fwd_sp_v is not None:
        fwd_sp_txt = f"{_fmt_num(fwd_sp_v, '.2f')}x" + ("" if bp_cert_ev["fwd_certified"] else " (uncertified)")
    elif bp_cert_ev.get("fwd_speedup_conflict"):
        fwd_sp_txt = "SPEEDUP CONFLICT"
    elif bp_cert_ev.get("fwd_speedup_withheld"):
        fwd_sp_txt = "SPEEDUP WITHHELD"
    elif not bp_cert_ev.get("fwd_bounds_consistent"):
        fwd_sp_txt = "BOUNDS INCONSISTENT"
    elif bp_certified:
        fwd_sp_txt = "SPEEDUP N/A"
    else:
        fwd_sp_txt = "UNCERTIFIED"

    hbm_red_v = bp_cert_ev.get("hbm_reduction_x")
    if not bp_whole_feasible:
        hbm_red_txt = "INFEASIBLE"
    elif hbm_red_v is not None:
        hbm_red_txt = f"{_fmt_num(hbm_red_v, '.2f')}x" + ("" if bp_cert_ev.get("hbm_reduction_verified") else " (uncertified)")
    else:
        hbm_red_txt = "UNCERTIFIED"
    status_suffix = "" if bp_certified else (" [UNCERTIFIED]" if bp_whole_feasible else " [INFEASIBLE/PARTIAL]")

    bp_hbm_u_v = _raw_first(bp, "HBM_unfused_MB_raw", "HBM_unfused_MB")
    bp_hbm_f_v = _raw_first(bp, "HBM_fused_MB_raw", "HBM_fused_MB")
    bp_t_u_v = _raw_first(bp, "T_unfused_est_us_raw", "T_unfused_est_us")
    bp_t_f_v = _raw_first(bp, "T_fused_est_us_raw", "T_fused_est_us")
    n_kf_decl = bp.get("n_kernels_fused")
    n_kf_disp: Any = n_kf_decl if (isinstance(n_kf_decl, int) and not isinstance(n_kf_decl, bool)) else (f"{len(fwd_ks)} (parsed)" if fwd_ks else 0)
    kpis = [
        ("Device / Dtype", f"{bp.get('device', '')} ({bp.get('dtype', '')})"),
        ("Status / Phase", f"{bp_status} / {bp.get('phase') or ('fwd_bwd' if inferred_bwd else 'fwd')}{status_suffix}"),
        ("Ops -> Kernels", f"{bp.get('n_ops_unfused', 0)} -> {n_kf_disp}"),
        ("HBM Reduction", f"{_fmt_num(bp_hbm_u_v, '.2f')} -> {_fmt_num(bp_hbm_f_v, '.2f')} MB ({hbm_red_txt})"),
        ("Est Fwd (us)", f"{_fmt_num(bp_t_u_v, '.1f')} -> {_fmt_num(bp_t_f_v, '.1f')} ({fwd_sp_txt})"),
    ]
    if isinstance(tsum, dict):
        step_sp_v = bp_cert_ev["step_speedup_x"]
        bud_st = str(bp_cert_ev.get("budget_status") or "")
        if not bp_whole_feasible:
            step_sp_txt = "INFEASIBLE"
        elif step_sp_v is not None:
            step_sp_txt = f"{_fmt_num(step_sp_v, '.2f')}x" + ("" if bp_cert_ev["step_certified"] else " (uncertified)")
        elif bud_st == "exceeded":
            step_sp_txt = "BUDGET EXCEEDED"
        elif bud_st in ("inconsistent_budget_report", "inconsistent_upstream_budget_report", "invalid_budget", "invalid_budget_flag"):
            step_sp_txt = "BUDGET INVALID"
        elif not bp_cert_ev.get("baseline_budget_ok"):
            step_sp_txt = "BASELINE UNVERIFIED"
        elif bp_cert_ev.get("step_speedup_conflict"):
            step_sp_txt = "SPEEDUP CONFLICT"
        elif bp_cert_ev.get("step_speedup_withheld"):
            step_sp_txt = "SPEEDUP WITHHELD"
        elif bp_certified:
            step_sp_txt = "SPEEDUP N/A"
        else:
            step_sp_txt = "UNCERTIFIED"
        ts_u_v = _raw_first(tsum, "t_step_unfused_us_raw", "t_step_unfused_us")
        ts_f_v = _raw_first(tsum, "t_step_fused_us_raw", "t_step_fused_us")
        kpis.append(
            ("Joint Step (us)", f"{_fmt_num(ts_u_v, '.1f')} -> {_fmt_num(ts_f_v, '.1f')} ({step_sp_txt})")
        )
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-k">{_esc(k)}</div><div class="kpi-v">{_esc(v)}</div></div>'
        for k, v in kpis
    )

    # Resolve ONE validated non-negative finite latency per kernel in Python matching optimizer rules (kills R12 P2-08, R16 P1-01 & R18 P0-01/P1-03!)
    def _resolve_kernel_lat(kd: dict[str, Any]) -> tuple[float | None, bool]:
        entries: list[tuple[float, bool]] = []
        had_decl = False
        any_null_raw = False
        for rk, dk in (("T_fused_us_raw", "T_fused_us"), ("t_est_us_raw", "t_est_us")):
            has_r = rk in kd
            has_d = dk in kd and kd.get(dk) is not None
            if has_r or has_d:
                had_decl = True
            if has_r and kd[rk] is None:
                any_null_raw = True
                if has_d:
                    return None, True
                continue
            if has_r and kd[rk] is not None:
                rv = _finite_nonneg_float(kd[rk])
                if rv is None:
                    return None, True
                if has_d:
                    dv_chk = _finite_nonneg_float(kd[dk])
                    if dv_chk is None:
                        return None, True
                    if (rv == 0.0) != (dv_chk == 0.0) or abs(rv - dv_chk) > max(0.015, 1e-3 * max(rv, dv_chk)):
                        return None, True
                entries.append((rv, True))
            elif has_d:
                dv = _finite_nonneg_float(kd[dk])
                if dv is None:
                    return None, True
                entries.append((dv, False))
        if any_null_raw:
            return None, True
        if len(entries) == 2:
            (v1, is_r1), (v2, is_r2) = entries
            if is_r1 and is_r2:
                if v1 != v2:
                    return None, True
            elif (v1 == 0.0) != (v2 == 0.0) or abs(v1 - v2) > max(0.015, 1e-3 * max(v1, v2)):
                return None, True
        for val_e, is_r_e in entries:
            if is_r_e:
                return val_e, False
        return (entries[0][0], False) if entries else (None, had_decl)

    # List membership (`kernels` vs `backward_kernels`) is authoritative over inner `phase` keys (kills R11 P2-10!)
    all_ks = []
    for k in fwd_ks:
        lat_k, lat_bad = _resolve_kernel_lat(k)
        all_ks.append({**k, "phase": "fwd", "validated_latency_us": lat_k, "latency_invalid": lat_bad})
    for k in bwd_ks:
        lat_k, lat_bad = _resolve_kernel_lat(k)
        all_ks.append({**k, "phase": "bwd", "validated_latency_us": lat_k, "latency_invalid": lat_bad})
    k_rows = []
    for kc in all_ks:
        role = (kc.get("bwd_role") or "bwd") if kc["phase"] == "bwd" else "fwd"
        inf = " [INFEASIBLE]" if kc.get("infeasible") else (" [LATENCY_INVALID]" if kc.get("latency_invalid") else "")
        k_t_v = kc["validated_latency_us"]
        lat_cell = f"{_fmt_num(k_t_v, '.2f')} us" if k_t_v is not None else "n/a"
        k_rows.append(
            "<tr>"
            f"<td>{_esc(kc.get('kernel_id'))}</td>"
            f"<td>{_esc(role)}</td>"
            f"<td>{_esc(kc.get('backend'))}</td>"
            f"<td>{_esc(kc.get('title'))}{inf}</td>"
            f"<td>{_fmt_num(kc.get('est_smem_kb'), '.1f')}/{_fmt_num(kc.get('smem_limit_kb'), '.0f')} KiB</td>"
            f"<td>~{_esc(kc.get('est_regs_per_thread', 'n/a'))} ({_esc(kc.get('register_spill_risk', '-'))})</td>"
            f"<td>{_fmt_num(kc.get('est_occupancy_pct'), '.0f')}%</td>"
            f"<td>{lat_cell}</td>"
            "</tr>"
        )

    saved_html = ""
    if saved:
        s_rows = []
        for sa in saved:
            raw_sh = sa.get("shape")
            if isinstance(raw_sh, (list, tuple)):
                sh = "x".join(str(d) for d in raw_sh) or "scalar"
            elif raw_sh is None:
                sh = "scalar"
            else:
                sh = str(raw_sh)
            raw_b = _finite_nonneg_float(sa.get("bytes"))
            if raw_b is None:
                sz_txt = "n/a"
            elif raw_b == 0.0:
                sz_txt = "0 B"
            elif raw_b < 1024.0:
                sz_txt = f"{int(raw_b)} B" if raw_b.is_integer() else f"{_fmt_num(raw_b, '.2f')} B"
            elif raw_b < 1e6:
                sz_txt = f"{_fmt_num(raw_b / 1024.0, '.2f')} KiB"
            else:
                sz_txt = f"{_fmt_num(raw_b / 1e6, '.3f')} MB"
            s_rows.append(
                "<tr>"
                f"<td>{_esc(sa.get('tensor_id'))}</td>"
                f"<td>{_esc(sh)}</td>"
                f"<td>{_esc(sz_txt)}</td>"
                f"<td>{_esc(sa.get('decision'))}</td>"
                f"<td>{_esc(sa.get('reason'))}</td>"
                "</tr>"
            )
        saved_html = (
            '<section class="card"><h2>Saved Activations &amp; Rematerialization Plan</h2>'
            '<div class="tbl-wrap"><table><thead><tr>'
            "<th>Tensor</th><th>Shape</th><th>Size</th><th>Decision</th><th>Reason</th>"
            f'</tr></thead><tbody>{"".join(s_rows)}</tbody></table></div></section>'
        )

    def _chart_kernel_entry(kd: dict[str, Any], phase_lbl: str) -> dict[str, Any]:
        lat_c, bad_c = _resolve_kernel_lat(kd)
        return {**kd, "phase": phase_lbl, "validated_latency_us": lat_c, "latency_invalid": bad_c}

    if bwd_ks:
        chart_ks = (
            [_chart_kernel_entry(k, "fwd") for k in fwd_ks[:5]]
            + [_chart_kernel_entry(k, "bwd") for k in bwd_ks[:5]]
        )
    else:
        chart_ks = [_chart_kernel_entry(k, "fwd") for k in fwd_ks[:10]]
    trunc_note = (
        f"Showing {len(chart_ks)} of {len(all_ks)} total kernels ({len(fwd_ks)} fwd, {len(bwd_ks)} bwd); full list in table below."
        if len(all_ks) > len(chart_ks)
        else ""
    )

    mermaid_src = str(bp.get("mermaid") or "")
    safe_json = json.dumps(
        _sanitize_html_json({"kernels": chart_ks, "truncation_note": trunc_note}),
        ensure_ascii=False,
        allow_nan=False,
    ).replace("</", "<\\/")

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
.wrap {{ max-width:1180px; margin:0 auto; display:grid; gap:18px; }}
header {{ display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; border-bottom:1px solid var(--border); padding-bottom:12px; }}
h1 {{ margin:0; font-size:21px; }}
h2 {{ margin:0 0 10px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:.04em; }}
.sub {{ color:var(--muted); font-size:13px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; }}
.kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }}
.kpi-k {{ font-size:12px; color:var(--muted); }}
.kpi-v {{ font-size:17px; font-weight:600; margin-top:4px; }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
svg {{ width:100%; height:auto; display:block; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
th,td {{ text-align:left; padding:7px 9px; border-bottom:1px solid var(--border); }}
th {{ color:var(--muted); font-weight:600; white-space:nowrap; }}
pre.code {{ margin:0; padding:12px; background:#0b0f14; border:1px solid var(--border); border-radius:6px; overflow-x:auto; font-size:12px; color:#c9d1d9; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(rep_title)}</h1>
    <div class="sub">Generated offline by Proofline &middot; Kernel Fusion Blueprint</div>
  </header>
  <section class="kpis">{kpi_html}</section>
  <section class="card">
    <h2>Fused Kernel Latency &amp; Resource Profile</h2>
    <svg id="kbarchart" viewBox="0 0 960 286"></svg>
    {f'<div class="sub" style="margin-top:8px">{_esc(trunc_note)}</div>' if trunc_note else ''}
  </section>
  <section class="card">
    <h2>Kernel Contracts</h2>
    <div class="tbl-wrap"><table><thead><tr>
      <th>ID</th><th>Role</th><th>Backend</th><th>Title</th><th>SMEM</th><th>Regs</th><th>Occ</th><th>Est Latency</th>
    </tr></thead><tbody>{"".join(k_rows)}</tbody></table></div>
  </section>
  {saved_html}
  <section class="card">
    <h2>Mermaid Dataflow Graph</h2>
    <pre class="code">{_esc(mermaid_src)}</pre>
  </section>
</div>
<script>
const BP = {safe_json};
(function drawBars() {{
  const svg = document.getElementById('kbarchart');
  const ns = 'http://www.w3.org/2000/svg';
  const mk = (tag, attrs, txt) => {{
    const n = document.createElementNS(ns, tag);
    for (const [k,v] of Object.entries(attrs||{{}})) n.setAttribute(k, v);
    if (txt !== undefined) n.textContent = txt;
    svg.appendChild(n);
    return n;
  }};
  const fmtPos = (v, dec) => {{
    if (typeof v !== 'number' || !Number.isFinite(v)) return 'N/A';
    if (v === 0) return (0).toFixed(dec);
    const s = v.toFixed(dec);
    return (Number(s) === 0 || Math.abs(v) >= 1e9) ? v.toExponential(2) : s;
  }};
  const ks = (Array.isArray(BP.kernels) ? BP.kernels : []).filter(k => k && typeof k === 'object').slice(0, 10);
  const kLat = k => (typeof k.validated_latency_us === 'number' && Number.isFinite(k.validated_latency_us) && k.validated_latency_us >= 0) ? k.validated_latency_us : null;
  const validT = ks.map(k => kLat(k)).filter(v => typeof v === 'number' && Number.isFinite(v) && v >= 0);
  if (!ks.length) {{ mk('text',{{x:480,y:140,fill:'#8b949e','text-anchor':'middle'}},'No kernel entries'); return; }}
  const posT = validT.filter(v => v > 0);
  const maxT = posT.length ? Math.max(...posT) : 0;
  const left = 240, maxW = 540, barH = 20, gap = 7;
  ks.forEach((k, i) => {{
    const y = 14 + i * (barH + gap);
    const kv = kLat(k);
    const hasT = typeof kv === 'number' && Number.isFinite(kv) && kv >= 0;
    const w = (hasT && maxT > 0) ? ((kv / maxT) * maxW) : 0;
    const visW = (hasT && kv > 0 && w < 1.5) ? 1.5 : w;
    const col = (k.infeasible || k.latency_invalid) ? '#f85149' : (k.phase === 'bwd' ? (k.critical_path === false ? '#d29922' : '#a371f7') : '#58a6ff');
    const roleLbl = k.phase === 'bwd' ? (k.bwd_role || 'bwd') : 'fwd';
    const lbl = `${{k.kernel_id}} (${{roleLbl}})`;
    const smemTxt = (typeof k.est_smem_kb === 'number' && Number.isFinite(k.est_smem_kb)) ? `${{fmtPos(k.est_smem_kb, 1)}} KiB` : 'N/A';
    const occTxt = (typeof k.est_occupancy_pct === 'number' && Number.isFinite(k.est_occupancy_pct)) ? `${{fmtPos(k.est_occupancy_pct, 0)}}%` : 'N/A';
    mk('text',{{x:left-8,y:y+14,fill:'#e6edf3','font-size':11,'text-anchor':'end'}},lbl);
    if (visW > 0) {{
      mk('rect',{{x:left,y,width:visW,height:barH,rx:3,fill:hasT?col:'#30363d'}});
    }}
    mk('text',{{x:left+visW+8,y:y+14,fill:'#8b949e','font-size':11}},`${{hasT ? fmtPos(kv, 2) + ' us' : 'N/A'}} | SMEM ${{smemTxt}} | occ ${{occTxt}}`);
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
