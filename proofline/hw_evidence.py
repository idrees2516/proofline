"""
hw_evidence -- Real-Hardware Artifact Parsers & Identity-Bound Reconciliation Loop.

Parses real compiled and measured GPU profiling artifacts strictly on CPU (zero-GPU CI safe):

  1. `parse_ncu_csv`: Parses Nsight Compute (`ncu --csv` default details AND `--page raw` wide
     tables, preserving multiline quoted CSV fields, BOM stripping, per-segment repeated header
     isolation, case-sensitive unit allowlists, conflicting-duplicate invalidation, separate SMEM
     requested vs allocated sizes, separate DRAM vs Memory Subsystem throughput, unrounded raw
     metrics for threshold checks, and discovered-vs-parsed coverage accounting).
  2. `parse_sass_dump`: Parses `cuobjdump --dump-sass` / `nvdisasm` disassembly into COMPILED
     facts with strict disassembly-context & syntax validation (rejecting uppercase prose),
     expanded opcode allowlist + unknown-opcode coverage accounting, operand-role-aware register
     spans (loads vs stores vs address operands), dual-issue `{ ; }` splitting, multi-arch fatbin
     partitioning, separated TMA load/store/copy counts, separated sync classes, and honest
     local-memory access reporting (`register_spill_status="UNKNOWN_FROM_SASS_ALONE"`).
  3. `inspect_inductor_cache`: Recursively inspects a TorchInductor debug directory and/or
     `.triton/cache` tree with `os.walk(onerror=...)`, symlink/escape guards, value-validated
     Triton JSON fingerprints, AST/tokenize source-map scoping (zero cross-graph leakage),
     multi-arch & duplicate-artifact variant preservation (never cross-splicing fields), per-kernel
     PTX finding scoping, and complete per-artifact scan/parse/spill coverage telemetry.
  4. `reconcile_hardware_evidence`: Unified cross-artifact identity-bound reconciliation. Never
     matches unrelated singletons, never uses list-order substring matches or first-launch-wins,
     validates pre-parsed dict evidence tiers & physical domains, binds spill checks to the exact
     matched kernel variant, requires explicit per-check predictions (never fabricating predictions
     from `best_schedule={}`), distinguishes TMA loads from stores, checks SMEM traffic before
     confirming XOR swizzle, and applies a strict Roofline binding taxonomy.
"""

from __future__ import annotations

import ast
import csv
import decimal
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tokenize
from fractions import Fraction
from pathlib import Path
from typing import Any

from .arch_specs import get_arch_capability
from .devices import GPU, GPU_PRESETS, parse_device_spec

_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        max_digits = getattr(sys, "get_int_max_str_digits", lambda: 4300)()
        if max_digits > 0:
            safe_bits = max(64, int((max_digits - 16) * 3.32))
            if obj.bit_length() > safe_bits:
                try:
                    str(obj)
                except ValueError:
                    return _fmt_int_safe(obj)
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, decimal.Decimal):
        try:
            f = float(obj)
            return f if math.isfinite(f) else None
        except OverflowError:
            return None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {
            (
                k
                if isinstance(k, str)
                else (_fmt_int_safe(k) if isinstance(k, int) and not isinstance(k, bool) else _fmt_val_safe(k))
            ): _sanitize_json(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, set):
        return [_sanitize_json(v) for v in sorted(obj, key=_fmt_val_safe)]
    return _fmt_val_safe(obj)


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            f = float(val)
        except OverflowError:
            return None
        return f if math.isfinite(f) else None
    return None


def _valid_pct_domain(val: Any, *, allow_above_100: bool = False) -> float | None:
    f = _finite_float_or_none(val)
    if f is None or f < 0.0:
        return None
    hi = 300.0 if allow_above_100 else 100.0
    return f if f <= hi else None


def _valid_regs_domain(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val) if 1 <= val <= 255 else None
    if isinstance(val, float):
        if not math.isfinite(val) or abs(val - round(val)) > 1e-6:
            return None
        iv = int(round(val))
        return iv if 1 <= iv <= 255 else None
    return None


def _strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return None
    return int(val)


def _valid_nonneg_domain(val: Any) -> float | None:
    f = _finite_float_or_none(val)
    return f if (f is not None and f >= 0.0) else None


def _looks_like_file_path(src: str) -> bool:
    s = src.strip()
    if not s or "\n" in s or "\r" in s or "\x00" in s or len(s) > 512:
        return False
    # Inline SASS address/comment prefixes (e.g. `/*0000*/ EXIT`) are disassembly text, never file paths!
    if s.lstrip().startswith("/*"):
        return False
    low = s.lower()
    if low.endswith((".csv", ".sass", ".asm", ".txt", ".log", ".ptx", ".cubin", ".json")):
        if "," in s or ";" in s:
            return False
        return True
    if os.path.sep in s or "/" in s:
        if "," in s or ";" in s:
            return False
        return True
    return False


def _load_text_source(source: str | Path, kind_label: str) -> tuple[str, str | None]:
    """Load text from a Path/file path or raw string; fail closed if an explicit path does not exist."""
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"{kind_label} file not found: {source}")
        return source.read_text(encoding="utf-8", errors="replace"), str(source)
    if not isinstance(source, str):
        raise TypeError(f"{kind_label} must be a file path or string, got {type(source).__name__}")
    s = source.strip()
    if not s:
        return "", None
    if "\n" not in s and "\r" not in s and "\x00" not in s and len(s) <= 4096:
        p = Path(s)
        is_existing = False
        try:
            is_existing = p.is_file()
        except OSError:
            is_existing = False
        if is_existing:
            return p.read_text(encoding="utf-8", errors="replace"), str(p)
        if _looks_like_file_path(s):
            raise FileNotFoundError(f"{kind_label} file not found: {s}")
    return source, None


def _norm_arch_exact(arch: str) -> str:
    """Normalize architecture tag preserving architecture-specific suffixes (`sm_90` != `sm_90a`, `sm_100` != `sm_100f`)."""
    return arch.strip().lower().replace("_", "")


_SCI_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")


def _fmt_int_safe(n: int) -> str:
    """Format arbitrary-precision Python ints safely respecting active `sys.get_int_max_str_digits()`."""
    if n < 0:
        return "-" + _fmt_int_safe(-n)
    max_digits = getattr(sys, "get_int_max_str_digits", lambda: 4300)()
    # 0 means unlimited; otherwise keep safe margin below max_digits (~3.3219 bits/digit)
    safe_bits = 3322 if max_digits == 0 else max(64, int((max_digits - 16) * 3.32))
    if n.bit_length() <= safe_bits:
        try:
            return str(n)
        except ValueError:
            pass
    shift = n.bit_length() - 53
    top = n >> shift
    log10_val = math.log10(top) + shift * math.log10(2.0)
    exp = int(math.floor(log10_val))
    mant = 10.0 ** (log10_val - exp)
    return f"~{mant:.3f}e+{exp}"


def _fmt_val_safe(v: Any) -> str:
    """Format arbitrary values safely in error messages/notes without triggering int-to-str digit limits."""
    if isinstance(v, bool) or v is None:
        return repr(v)
    if isinstance(v, int):
        return _fmt_int_safe(v)
    if isinstance(v, Fraction):
        return _fmt_frac_safe(v)
    if isinstance(v, (float, str)):
        return repr(v)
    try:
        return repr(v)
    except ValueError:
        return f"<{type(v).__name__}>"


def _fmt_frac_safe(val: Fraction, *, high_precision: bool = False) -> str:
    """Format Fraction safely without risking huge decimal string conversion errors."""
    try:
        f = float(val)
        if math.isfinite(f) and (val == 0 or f != 0.0):
            return f"{f:.17g}" if high_precision else f"{f:.6g}"
    except OverflowError:
        pass
    return f"{_fmt_int_safe(val.numerator)}/{_fmt_int_safe(val.denominator)}"


def _parse_number_strict(raw: Any) -> tuple[Fraction | None, bool]:
    """Parse strict US/POSIX numeric string into exact `Fraction` (zero float rounding drift, bounded exponent)."""
    if raw is None or isinstance(raw, bool):
        return None, False
    if isinstance(raw, int):
        try:
            f_i = float(raw)
        except OverflowError:
            return None, False
        if not math.isfinite(f_i):
            return None, False
        return Fraction(raw), False
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None, False
        return Fraction.from_float(raw), False
    s = str(raw).strip()
    if not s or len(s) > 256:
        return None, False
    low = s.lower()
    if low in ("n/a", "na", "nan", "inf", "-inf", "+inf", "none", "null", "-", "—"):
        return None, False
    had_pct = False
    if s.endswith("%"):
        had_pct = True
        s = s[:-1].strip()
    if _THOUSANDS_RE.match(s):
        s_clean = s.replace(",", "")
    elif _PLAIN_NUM_RE.match(s):
        s_clean = s
    else:
        return None, False
    # Reject extreme positive OR negative exponents (e.g. `1e-5000`, `1e999999`) before Fraction construction
    m_exp = _SCI_EXP_RE.search(s_clean)
    if m_exp is not None:
        try:
            if abs(int(m_exp.group(1))) > 300:
                return None, False
        except ValueError:
            return None, False
    try:
        f_chk = float(s_clean)
        if not math.isfinite(f_chk):
            return None, False
        frac = Fraction(s_clean)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None, False
    # Reject non-zero values that underflow to 0.0 in IEEE-754 float64 (e.g. `1e-400` masking positive counts)
    if frac != 0 and f_chk == 0.0:
        return None, False
    return frac, had_pct


_DURATION_NS_UNITS = frozenset({"ns", "nsecond", "nseconds", "nanosecond", "nanoseconds"})
_DURATION_US_UNITS = frozenset({"us", "usecond", "useconds", "microsecond", "microseconds", "µs", "μs"})
_DURATION_MS_UNITS = frozenset({"ms", "msecond", "mseconds", "millisecond", "milliseconds"})
_DURATION_S_UNITS = frozenset({"s", "sec", "second", "seconds"})


def _frac_to_finite_float(val: Fraction) -> float | None:
    try:
        f = float(val)
    except OverflowError:
        return None
    if not math.isfinite(f):
        return None
    if val != 0 and f == 0.0:
        return None
    return f


def _convert_time_to_us(val: Fraction, unit: str | None, had_pct_suffix: bool) -> tuple[Fraction | None, str | None]:
    """Case-sensitive exact-rational SI duration converter (distinguishes `ms` vs `Ms`)."""
    if had_pct_suffix:
        return None, f"invalid '%' suffix on duration value {_fmt_frac_safe(val)}"
    if val < 0:
        return None, f"invalid negative duration {_fmt_frac_safe(val)}"
    u = (unit or "").strip()
    if u in _DURATION_NS_UNITS:
        out = val / 1000
    elif u in _DURATION_US_UNITS:
        out = val
    elif u in _DURATION_MS_UNITS:
        out = val * 1000
    elif u in _DURATION_S_UNITS:
        out = val * 1_000_000
    else:
        return None, f"unrecognized or non-canonical case-sensitive duration unit {unit!r}"
    if _frac_to_finite_float(out) is None:
        return None, f"duration overflow/underflow after unit conversion ({_fmt_frac_safe(val)} {unit})"
    return out, None


def _convert_bytes_to_kib(val: Fraction, unit: str | None, had_pct_suffix: bool) -> tuple[Fraction | None, str | None]:
    """Case-sensitive exact-rational byte-per-block converter; rejects bits (`Mb`/`mb`/`Kib`/`b`) and wrong denominators."""
    if had_pct_suffix:
        return None, f"invalid '%' suffix on shared memory value {_fmt_frac_safe(val)}"
    if val < 0:
        return None, f"invalid negative memory size {_fmt_frac_safe(val)}"
    raw_u = (unit or "").strip()
    if not raw_u:
        return None, "missing shared memory unit"
    if "/" in raw_u:
        num_u, den_u = [x.strip() for x in raw_u.split("/", 1)]
        if den_u not in ("block", "Block", "cta", "CTA"):
            return None, f"incompatible shared memory denominator {unit!r} (expected per-block/CTA)"
    else:
        num_u = raw_u

    if num_u in ("B", "byte", "bytes", "Byte", "Bytes"):
        out = val / 1024
    elif num_u in ("KiB", "kibibyte", "kibibytes"):
        out = val
    elif num_u in ("kB", "KB", "Kbyte", "Kbytes", "kbyte", "kbytes", "kilobyte", "kilobytes"):
        out = (val * 1000) / 1024
    elif num_u in ("MiB", "mebibyte", "mebibytes"):
        out = val * 1024
    elif num_u in ("MB", "Mbyte", "Mbytes", "megabyte", "megabytes"):
        out = (val * 1_000_000) / 1024
    else:
        return None, f"unrecognized or bit-valued memory unit {unit!r}"
    if _frac_to_finite_float(out) is None:
        return None, f"memory size overflow/underflow after unit conversion ({_fmt_frac_safe(val)} {unit})"
    return out, None


_SCALED_COUNT_UNITS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "gmem_load_sectors": (
        frozenset({"", "sector", "sectors", "Sector", "Sectors", "1", "count"}),
        frozenset({"sector", "sectors"}),
    ),
    "gmem_load_requests": (
        frozenset({"", "request", "requests", "Request", "Requests", "1", "count"}),
        frozenset({"request", "requests"}),
    ),
    "smem_bank_conflicts_ld": (
        frozenset({"", "conflict", "conflicts", "Conflict", "Conflicts", "bank conflict", "bank conflicts", "1", "count"}),
        frozenset({"conflict", "conflicts"}),
    ),
    "smem_bank_conflicts_st": (
        frozenset({"", "conflict", "conflicts", "Conflict", "Conflicts", "bank conflict", "bank conflicts", "1", "count"}),
        frozenset({"conflict", "conflicts"}),
    ),
    "smem_ld_requests": (
        frozenset({"", "request", "requests", "Request", "Requests", "1", "count"}),
        frozenset({"request", "requests"}),
    ),
    "smem_st_requests": (
        frozenset({"", "request", "requests", "Request", "Requests", "1", "count"}),
        frozenset({"request", "requests"}),
    ),
    "smem_ld_wavefronts": (
        frozenset({"", "wavefront", "wavefronts", "Wavefront", "Wavefronts", "1", "count"}),
        frozenset({"wavefront", "wavefronts"}),
    ),
    "smem_st_wavefronts": (
        frozenset({"", "wavefront", "wavefronts", "Wavefront", "Wavefronts", "1", "count"}),
        frozenset({"wavefront", "wavefronts"}),
    ),
}
_SI_COUNT_MULT = {"k": 1_000, "K": 1_000, "M": 1_000_000, "G": 1_000_000_000}


def _convert_scaled_count(
    val: Fraction,
    unit: str | None,
    had_pct_suffix: bool,
    slot: str,
) -> tuple[Fraction | None, bool, str | None]:
    """Return `(exact_fraction, was_si_scaled, warning)` with strict case-sensitive per-slot base unit allowlists."""
    if had_pct_suffix:
        return None, False, f"invalid '%' suffix on counter {slot}"
    if val < 0:
        return None, False, f"invalid negative counter {_fmt_frac_safe(val)} for {slot}"
    u = (unit or "").strip()
    exact_bases, prefix_bases = _SCALED_COUNT_UNITS[slot]
    if u in exact_bases:
        if _frac_to_finite_float(val) is None:
            return None, False, f"counter overflow/underflow ({_fmt_frac_safe(val)} {unit}) for {slot}"
        return val, False, None
    if len(u) >= 2 and u[0] in _SI_COUNT_MULT and u[1:] in prefix_bases:
        out = val * _SI_COUNT_MULT[u[0]]
        if _frac_to_finite_float(out) is None:
            return None, True, f"counter overflow/underflow after SI conversion ({_fmt_frac_safe(val)} {unit})"
        return out, True, None
    return None, False, f"unrecognized or mismatched case-sensitive counter unit {unit!r} for {slot}"


_PCT_EXPLICIT_UNITS = frozenset({"%", "pct", "percent", "percentage", "Percent", "Percentage"})
_RATIO_EXPLICIT_UNITS = frozenset({"ratio", "Ratio", "1", "warp/warp", "fraction", "Fraction"})


def _convert_pct_metric(
    val: Fraction,
    unit: str | None,
    had_pct_suffix: bool,
    *,
    metric_name: str,
    allow_above_100: bool = False,
) -> tuple[Fraction | None, str | None]:
    """Convert explicit percentage or ratio unit to exact `[0, 100]` Fraction without scale guessing."""
    if val < 0:
        return None, f"invalid negative percentage {_fmt_frac_safe(val)} for {metric_name}"
    raw_u = (unit or "").strip()
    m_low = metric_name.strip().lower()
    if raw_u != "":
        if raw_u in _PCT_EXPLICIT_UNITS:
            pct = val
        elif raw_u in _RATIO_EXPLICIT_UNITS:
            if had_pct_suffix:
                return None, f"contradictory '%' suffix on ratio-unit metric {metric_name!r} (unit={unit!r})"
            pct = val * 100
        else:
            return None, f"incompatible unit {unit!r} for percentage metric {metric_name!r}"
    else:
        if had_pct_suffix:
            pct = val
        elif ".pct" in m_low or "pct_of_" in m_low or "_pct" in m_low or "(%)" in m_low:
            pct = val
        elif ".ratio" in m_low:
            pct = val * 100
        else:
            return None, f"missing percentage/ratio unit for display metric {metric_name!r} (refusing scale guess)"

    pct_f = _frac_to_finite_float(pct)
    if pct_f is None:
        return None, f"non-finite percentage after conversion for {metric_name!r}"
    if pct > 100:
        if allow_above_100 and pct <= 300:
            return pct, f"{metric_name} reported {pct_f:.2f}% (>100%, possible boost clock/nominal peak discrepancy)"
        return None, f"out-of-range percentage {pct_f:.2f}% (>100%) for {metric_name!r}"
    return pct, None


# Canonical Nsight Compute metric aliases (STRICTLY separating DRAM vs Memory Subsystem and SMEM requested vs allocated!)
_NCU_DURATION_NAMES = ("gpu__time_duration.sum", "duration")
_NCU_OCC_ACHIEVED_NAMES = (
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "achieved occupancy",
)
_NCU_OCC_THEORETICAL_NAMES = (
    "sm__maximum_warps_per_active_cycle_pct",
    "theoretical occupancy",
)
_NCU_REGS_NAMES = ("launch__registers_per_thread", "registers per thread")
_NCU_SMEM_REQUESTED_NAMES = (
    "launch__shared_mem_per_block",
    "shared memory per block",
)
_NCU_SMEM_ALLOCATED_NAMES = ("launch__shared_mem_per_block_allocated",)
_NCU_SMEM_STATIC_NAMES = (
    "launch__shared_mem_per_block_static",
    "static shared memory per block",
)
_NCU_SMEM_DYNAMIC_NAMES = (
    "launch__shared_mem_per_block_dynamic",
    "dynamic shared memory per block",
)
_NCU_COMPUTE_PCT_NAMES = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "compute (sm) throughput",
)
_NCU_DRAM_PCT_NAMES = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram throughput",
)
_NCU_MEM_SUBSYS_PCT_NAMES = (
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "memory throughput",
)
_NCU_L1_HIT_NAMES = ("l1tex__t_sector_hit_rate.pct", "l1/tex hit rate")
_NCU_L2_HIT_NAMES = ("lts__t_sector_hit_rate.pct", "l2 hit rate")
_NCU_GMEM_LD_SECTORS_NAMES = ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",)
_NCU_GMEM_LD_REQUESTS_NAMES = ("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",)
_NCU_GMEM_LD_EFF_NAMES = (
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
    "global load efficiency",
)
_NCU_SMEM_CONFLICT_LD_NAMES = ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",)
_NCU_SMEM_CONFLICT_ST_NAMES = ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",)
_NCU_SMEM_LD_REQ_NAMES = ("l1tex__t_requests_pipe_lsu_mem_shared_op_ld.sum",)
_NCU_SMEM_ST_REQ_NAMES = ("l1tex__t_requests_pipe_lsu_mem_shared_op_st.sum",)
_NCU_SMEM_LD_WF_NAMES = ("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",)
_NCU_SMEM_ST_WF_NAMES = ("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",)

_NCU_STALL_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("long_scoreboard", ("stalled_long_scoreboard", "stall long scoreboard")),
    ("short_scoreboard", ("stalled_short_scoreboard", "stall short scoreboard")),
    ("math_pipe_throttle", ("stalled_math_pipe_throttle", "stall math pipe throttle")),
    ("mio_throttle", ("stalled_mio_throttle", "stall mio throttle")),
    ("lg_throttle", ("stalled_lg_throttle", "stall lg throttle")),
    ("tex_throttle", ("stalled_tex_throttle", "stall tex throttle")),
    ("barrier", ("stalled_barrier", "stall barrier")),
    ("wait", ("stalled_wait", "stall wait")),
    ("drain", ("stalled_drain", "stall drain")),
    ("no_instruction", ("stalled_no_instruction", "stall no instruction")),
    ("not_selected", ("stalled_not_selected", "stall not selected")),
    ("selected", ("stalled_selected", "stall selected")),
)

_REGS_VALID_UNITS = frozenset(
    {
        "",
        "register/thread",
        "registers/thread",
        "Register/Thread",
        "Registers/Thread",
        "reg/thread",
        "regs/thread",
        "register",
        "registers",
        "Register",
        "Registers",
        "1",
    }
)
_STALL_CPI_VALID_UNITS = frozenset(
    {"", "inst", "Inst", "cycle/inst", "cycles/inst", "cycle", "cycles", "cycle/issued_inst", "warp", "Warp"}
)


def _classify_ncu_metric_name(metric_name: str) -> str | None:
    low = metric_name.strip().lower()
    if low in _NCU_DURATION_NAMES:
        return "duration"
    if low in _NCU_OCC_ACHIEVED_NAMES:
        return "achieved_occupancy_pct"
    if low in _NCU_OCC_THEORETICAL_NAMES:
        return "theoretical_occupancy_pct"
    if low in _NCU_REGS_NAMES:
        return "registers_per_thread"
    if low in _NCU_SMEM_REQUESTED_NAMES:
        return "smem_requested"
    if low in _NCU_SMEM_ALLOCATED_NAMES:
        return "smem_allocated"
    if low in _NCU_SMEM_STATIC_NAMES:
        return "smem_static"
    if low in _NCU_SMEM_DYNAMIC_NAMES:
        return "smem_dynamic"
    if low in _NCU_COMPUTE_PCT_NAMES:
        return "compute_throughput_pct"
    if low in _NCU_DRAM_PCT_NAMES:
        return "dram_throughput_pct"
    if low in _NCU_MEM_SUBSYS_PCT_NAMES:
        return "memory_subsystem_throughput_pct"
    if low in _NCU_L1_HIT_NAMES:
        return "l1_hit_rate_pct"
    if low in _NCU_L2_HIT_NAMES:
        return "l2_hit_rate_pct"
    if low in _NCU_GMEM_LD_SECTORS_NAMES:
        return "gmem_load_sectors"
    if low in _NCU_GMEM_LD_REQUESTS_NAMES:
        return "gmem_load_requests"
    if low in _NCU_GMEM_LD_EFF_NAMES:
        return "gmem_load_efficiency_pct"
    if low in _NCU_SMEM_CONFLICT_LD_NAMES:
        return "smem_bank_conflicts_ld"
    if low in _NCU_SMEM_CONFLICT_ST_NAMES:
        return "smem_bank_conflicts_st"
    if low in _NCU_SMEM_LD_REQ_NAMES:
        return "smem_ld_requests"
    if low in _NCU_SMEM_ST_REQ_NAMES:
        return "smem_st_requests"
    if low in _NCU_SMEM_LD_WF_NAMES:
        return "smem_ld_wavefronts"
    if low in _NCU_SMEM_ST_WF_NAMES:
        return "smem_st_wavefronts"
    for stall_key, pats in _NCU_STALL_PATTERNS:
        if any(p in low for p in pats):
            if "per_issue_active" in low or "per_instruction" in low:
                return f"stall_cpi:{stall_key}"
            if "per_warp_active" in low or low.startswith("stall "):
                return f"stall_pct:{stall_key}"
    return None


def _store_slot(
    rec: dict[str, Any],
    key: str,
    val: Fraction,
    warnings: list[str],
    metric_name: str,
    bucket: dict[str, float | None] | None = None,
    conflict_key: str | None = None,
) -> None:
    """Store a metric value using exact rational equality (`Fraction == Fraction`), 100% transitive & permutation-invariant (even alongside invalid rows; kills R12 P2-01!)."""
    ck = conflict_key or key
    conflicts: set[str] = rec.setdefault("_conflicting_slots", set())
    invalid_slots: set[str] = rec.setdefault("_invalid_slots", set())
    exact_map: dict[str, Fraction] = rec.setdefault("_exact_slots", {})
    conflict_vals: dict[str, set[Fraction]] = rec.setdefault("_conflict_values", {})
    conflict_metrics: dict[str, set[str]] = rec.setdefault("_conflict_metrics", {})
    all_valid_vals: set[Fraction] = rec.setdefault("_all_valid_slot_values", {}).setdefault(ck, set())
    all_valid_mets: set[str] = rec.setdefault("_all_valid_slot_metrics", {}).setdefault(ck, set())
    target = bucket if bucket is not None else rec
    fval = _frac_to_finite_float(val)
    if fval is None:
        _mark_ncu_slot_invalid(rec, ck)
        warnings.append(f"non-finite or underflowing numeric value for {ck} from {metric_name}")
        return
    all_valid_vals.add(val)
    all_valid_mets.add(metric_name)
    if len(all_valid_vals) > 1:
        conflicts.add(ck)
        if ck not in conflict_vals:
            conflict_vals[ck] = all_valid_vals
            conflict_metrics[ck] = all_valid_mets
        target[key] = None
        exact_map.pop(ck, None)
        return
    if ck in invalid_slots:
        target[key] = None
        exact_map.pop(ck, None)
        return
    if ck in exact_map:
        return
    exact_map[ck] = val
    target[key] = fval


def _mark_ncu_slot_invalid(rec: dict[str, Any], slot_key: str) -> None:
    """Mark an NCU slot invalid AND clear any previously stored value so parser output always passes validator (kills R9 P1-09!)."""
    inv_key = "duration_us" if slot_key == "duration" else slot_key
    rec.setdefault("_invalid_slots", set()).add(inv_key)
    exact_map: dict[str, Fraction] = rec.get("_exact_slots") or {}
    exact_map.pop(inv_key, None)
    if inv_key in ("smem_requested", "smem_allocated", "smem_static", "smem_dynamic"):
        rec[f"_{inv_key}_kib"] = None
    elif inv_key.startswith("stall_pct:"):
        sk = inv_key.split(":", 1)[1]
        if isinstance(rec.get("warp_stalls_pct"), dict):
            rec["warp_stalls_pct"].pop(sk, None)
    elif inv_key.startswith("stall_cpi:"):
        sk = inv_key.split(":", 1)[1]
        if isinstance(rec.get("warp_stalls_cycles_per_issue"), dict):
            rec["warp_stalls_cycles_per_issue"].pop(sk, None)
    else:
        rec[inv_key] = None


def _apply_ncu_slot(
    rec: dict[str, Any],
    slot: str,
    val: Fraction,
    unit: str | None,
    had_pct_suffix: bool,
    metric_name: str,
    warnings: list[str],
) -> None:
    if slot == "duration":
        us_val, warn = _convert_time_to_us(val, unit, had_pct_suffix)
        if us_val is not None:
            _store_slot(rec, "duration_us", us_val, warnings, metric_name)
        else:
            _mark_ncu_slot_invalid(rec, "duration_us")
            if warn:
                warnings.append(warn)
        return
    if slot in ("smem_requested", "smem_allocated", "smem_static", "smem_dynamic"):
        kib_val, warn = _convert_bytes_to_kib(val, unit, had_pct_suffix)
        if kib_val is not None:
            _store_slot(rec, f"_{slot}_kib", kib_val, warnings, metric_name, conflict_key=slot)
        else:
            _mark_ncu_slot_invalid(rec, slot)
            if warn:
                warnings.append(warn)
        return
    if slot == "registers_per_thread":
        if had_pct_suffix:
            _mark_ncu_slot_invalid(rec, "registers_per_thread")
            warnings.append(f"invalid '%' suffix on registers_per_thread {val!r}")
            return
        u_raw = (unit or "").strip()
        if u_raw not in _REGS_VALID_UNITS:
            _mark_ncu_slot_invalid(rec, "registers_per_thread")
            warnings.append(f"invalid unit {unit!r} for registers_per_thread")
            return
        if val.denominator != 1 or val < 1 or val > 255:
            _mark_ncu_slot_invalid(rec, "registers_per_thread")
            warnings.append(f"invalid out-of-range/non-integer registers_per_thread value {float(val)!r}")
            return
        _store_slot(rec, "registers_per_thread", val, warnings, metric_name)
        return
    if slot in _SCALED_COUNT_UNITS:
        cnt, scaled, warn = _convert_scaled_count(val, unit, had_pct_suffix, slot)
        if cnt is not None:
            _store_slot(rec, slot, cnt, warnings, metric_name)
            if scaled:
                rec.setdefault("_scaled_slots", set()).add(slot)
        else:
            _mark_ncu_slot_invalid(rec, slot)
            if warn:
                warnings.append(warn)
        return
    if slot in ("achieved_occupancy_pct", "theoretical_occupancy_pct", "l1_hit_rate_pct", "l2_hit_rate_pct", "gmem_load_efficiency_pct"):
        pct, warn = _convert_pct_metric(val, unit, had_pct_suffix, metric_name=metric_name, allow_above_100=False)
        if pct is not None:
            _store_slot(rec, slot, pct, warnings, metric_name)
        else:
            _mark_ncu_slot_invalid(rec, slot)
        if warn:
            warnings.append(warn)
        return
    if slot in ("compute_throughput_pct", "dram_throughput_pct", "memory_subsystem_throughput_pct"):
        pct, warn = _convert_pct_metric(val, unit, had_pct_suffix, metric_name=metric_name, allow_above_100=True)
        if pct is not None:
            _store_slot(rec, slot, pct, warnings, metric_name)
        else:
            _mark_ncu_slot_invalid(rec, slot)
        if warn:
            warnings.append(warn)
        return
    if slot.startswith("stall_pct:"):
        sk = slot.split(":", 1)[1]
        pct, warn = _convert_pct_metric(val, unit, had_pct_suffix, metric_name=metric_name, allow_above_100=False)
        if pct is not None:
            _store_slot(rec, sk, pct, warnings, metric_name, bucket=rec.setdefault("warp_stalls_pct", {}), conflict_key=slot)
        else:
            _mark_ncu_slot_invalid(rec, slot)
        if warn:
            warnings.append(warn)
        return
    if slot.startswith("stall_cpi:"):
        sk = slot.split(":", 1)[1]
        if had_pct_suffix:
            _mark_ncu_slot_invalid(rec, slot)
            warnings.append(f"invalid '%' suffix on stall_cpi metric {metric_name!r}")
            return
        u_raw = (unit or "").strip()
        if u_raw not in _STALL_CPI_VALID_UNITS:
            _mark_ncu_slot_invalid(rec, slot)
            warnings.append(f"incompatible unit {unit!r} for stall_cpi metric {metric_name!r}")
            return
        if val < 0:
            _mark_ncu_slot_invalid(rec, slot)
            warnings.append(f"invalid negative stall_cpi {float(val)!r} for {metric_name}")
            return
        _store_slot(rec, sk, val, warnings, metric_name, bucket=rec.setdefault("warp_stalls_cycles_per_issue", {}), conflict_key=slot)
        return


def _finalize_ncu_kernel(rec: dict[str, Any], warnings: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(public_dict, raw_unrounded_dict)` for one NCU kernel launch."""
    # Emit duplicate-slot conflict warnings in canonical sorted order (100% permutation-invariant!)
    c_vals_map: dict[str, set[Fraction]] = rec.get("_conflict_values") or {}
    c_mets_map: dict[str, set[str]] = rec.get("_conflict_metrics") or {}
    for ck in sorted(rec.get("_conflicting_slots") or ()):
        vals_sorted = sorted(c_vals_map.get(ck) or ())
        short_strs = [_fmt_frac_safe(v, high_precision=False) for v in vals_sorted]
        if len(set(short_strs)) < len(vals_sorted):
            hp_strs = [_fmt_frac_safe(v, high_precision=True) for v in vals_sorted]
            if len(set(hp_strs)) < len(vals_sorted):
                vals_str = ", ".join(f"{_fmt_int_safe(v.numerator)}/{_fmt_int_safe(v.denominator)}" for v in vals_sorted)
            else:
                vals_str = ", ".join(hp_strs)
        else:
            vals_str = ", ".join(short_strs)
        mets_sorted = sorted(c_mets_map.get(ck) or ())
        mets_str = ", ".join(mets_sorted) if mets_sorted else ck
        warnings.append(
            f"conflicting duplicate metric for {ck} (values=[{vals_str}] from {mets_str}); slot invalidated"
        )
    st_kib = rec.get("_smem_static_kib")
    dy_kib = rec.get("_smem_dynamic_kib")
    req_kib = rec.get("_smem_requested_kib")
    alloc_kib = rec.get("_smem_allocated_kib")
    smem_lower_kib: float | None = None

    def _safe_sum_pair(a: Any, b: Any, label: str) -> tuple[float | None, bool]:
        s = float(a) + float(b)
        if math.isfinite(s):
            return s, False
        warnings.append(f"NCU derived sum {label} overflowed float64 on {rec.get('kernel_name')}; total omitted.")
        return None, True

    if req_kib is not None and st_kib is not None and dy_kib is not None:
        st_dy_sum, st_dy_ovf = _safe_sum_pair(st_kib, dy_kib, "shared_mem_static+dynamic_kib")
        smem_mm_tol = (
            max(0.125, 1e-4 * max(1.0, abs(float(req_kib)), abs(st_dy_sum)))
            if (st_dy_sum is not None and math.isfinite(st_dy_sum))
            else 0.125
        )
        if st_dy_ovf or (st_dy_sum is not None and abs(float(req_kib) - st_dy_sum) > smem_mm_tol):
            sum_disp = "overflow" if st_dy_ovf else f"{st_dy_sum:.3f} KiB"
            warnings.append(
                f"NCU shared memory mismatch on {rec.get('kernel_name')}: requested={req_kib:.3f} KiB vs static+dynamic={sum_disp}; requested SMEM total invalidated."
            )
            rec.setdefault("_conflicting_slots", set()).add("smem_requested")
            req_kib = None

    # Physical SMEM monotonicity: allocated >= requested, static, dynamic; requested >= static, dynamic (kills R15 P1-06!)
    _sm_max_cmp = max(
        [abs(float(v)) for v in (req_kib, alloc_kib, st_kib, dy_kib) if v is not None] + [1.0]
    )
    _sm_mono_tol = max(0.15, 1e-4 * _sm_max_cmp)
    if req_kib is not None and alloc_kib is not None and float(req_kib) > float(alloc_kib) + _sm_mono_tol:
        warnings.append(
            f"NCU SMEM contradiction on {rec.get('kernel_name')}: requested={req_kib:.3f} KiB > allocated={alloc_kib:.3f} KiB; slots invalidated."
        )
        cs_sm = rec.setdefault("_conflicting_slots", set())
        cs_sm.update(("smem_requested", "smem_allocated"))
        req_kib = None
        alloc_kib = None
    for _part_slot, _part_v_name, _part_val in (("smem_static", "static", st_kib), ("smem_dynamic", "dynamic", dy_kib)):
        if _part_val is not None and req_kib is not None and float(_part_val) > float(req_kib) + _sm_mono_tol:
            warnings.append(
                f"NCU SMEM contradiction on {rec.get('kernel_name')}: {_part_v_name}={_part_val:.3f} KiB > requested={req_kib:.3f} KiB; slots invalidated."
            )
            cs_sm = rec.setdefault("_conflicting_slots", set())
            cs_sm.update((_part_slot, "smem_requested"))
            req_kib = None
            if _part_slot == "smem_static":
                st_kib = None
            else:
                dy_kib = None
        if _part_val is not None and alloc_kib is not None and float(_part_val) > float(alloc_kib) + _sm_mono_tol:
            warnings.append(
                f"NCU SMEM contradiction on {rec.get('kernel_name')}: {_part_v_name}={_part_val:.3f} KiB > allocated={alloc_kib:.3f} KiB; slots invalidated."
            )
            cs_sm = rec.setdefault("_conflicting_slots", set())
            cs_sm.update((_part_slot, "smem_allocated"))
            alloc_kib = None
            if _part_slot == "smem_static":
                st_kib = None
            else:
                dy_kib = None

    if req_kib is not None:
        tot_kib: float | None = float(req_kib)
        smem_cov = "complete_requested_direct"
    elif st_kib is not None and dy_kib is not None:
        tot_kib, smem_ovf = _safe_sum_pair(st_kib, dy_kib, "shared_mem_per_block_kib")
        if (not smem_ovf) and tot_kib is not None and alloc_kib is not None:
            _der_max = max(1.0, abs(float(tot_kib)), abs(float(alloc_kib)))
            _der_tol = max(0.15, 1e-4 * _der_max)
            if float(tot_kib) > float(alloc_kib) + _der_tol:
                warnings.append(
                    f"NCU SMEM contradiction on {rec.get('kernel_name')}: derived static+dynamic={tot_kib:.3f} KiB > allocated={alloc_kib:.3f} KiB; slots invalidated."
                )
                cs_sm = rec.setdefault("_conflicting_slots", set())
                cs_sm.update(("smem_static", "smem_dynamic", "smem_allocated"))
                st_kib = None
                dy_kib = None
                alloc_kib = None
                tot_kib = None
                smem_ovf = True
        smem_cov = "none" if smem_ovf else "complete_from_static_plus_dynamic"
    else:
        tot_kib = None
        if st_kib is not None:
            smem_lower_kib = float(st_kib)
            smem_cov = "partial_static_and_allocated" if alloc_kib is not None else "partial_static_only"
        elif dy_kib is not None:
            smem_lower_kib = float(dy_kib)
            smem_cov = "partial_dynamic_and_allocated" if alloc_kib is not None else "partial_dynamic_only"
        elif alloc_kib is not None:
            smem_cov = "allocated_only"
        else:
            smem_cov = "none"

    sec = rec.get("gmem_load_sectors")
    req = rec.get("gmem_load_requests")
    if sec is not None and req is not None and req == 0.0 and sec > 0.0:
        warnings.append(
            f"NCU contradictory gmem_load_requests=0 with positive gmem_load_sectors={sec} on {rec.get('kernel_name')}; slots invalidated"
        )
        inv_slots_g = rec.setdefault("_invalid_slots", set())
        inv_slots_g.add("gmem_load_sectors")
        inv_slots_g.add("gmem_load_requests")
        sec = None
        req = None
    sectors_per_req, spr_err = _safe_sectors_per_req(sec, req)
    if spr_err is not None:
        warnings.append(f"NCU gmem_load_sectors/gmem_load_requests {spr_err} on {rec.get('kernel_name')}")
    scaled_slots = rec.get("_scaled_slots") or set()
    sec_req_from_scaled = bool("gmem_load_sectors" in scaled_slots or "gmem_load_requests" in scaled_slots)

    bc_ld = rec.get("smem_bank_conflicts_ld")
    bc_st = rec.get("smem_bank_conflicts_st")
    smem_ld_req = rec.get("smem_ld_requests")
    smem_st_req = rec.get("smem_st_requests")
    smem_ld_wf = rec.get("smem_ld_wavefronts")
    smem_st_wf = rec.get("smem_st_wavefronts")
    if (
        (
            smem_ld_req is not None
            and smem_ld_wf is not None
            and ((smem_ld_req == 0.0 and smem_ld_wf > 0.0) or (smem_ld_req > 0.0 and smem_ld_wf == 0.0))
        )
        or (
            bc_ld is not None
            and bc_ld > 0.0
            and ((smem_ld_req is not None and smem_ld_req == 0.0) or (smem_ld_wf is not None and smem_ld_wf == 0.0))
        )
    ):
        warnings.append(
            f"NCU contradictory SMEM load traffic/bank-conflict counters on {rec.get('kernel_name')}; load SMEM slots invalidated"
        )
        inv_slots_ld = rec.setdefault("_invalid_slots", set())
        for sk_nm, sk_val in (("smem_ld_requests", smem_ld_req), ("smem_ld_wavefronts", smem_ld_wf), ("smem_bank_conflicts_ld", bc_ld)):
            if sk_val is not None:
                inv_slots_ld.add(sk_nm)
        smem_ld_req = None
        smem_ld_wf = None
        bc_ld = None
    if (
        (
            smem_st_req is not None
            and smem_st_wf is not None
            and ((smem_st_req == 0.0 and smem_st_wf > 0.0) or (smem_st_req > 0.0 and smem_st_wf == 0.0))
        )
        or (
            bc_st is not None
            and bc_st > 0.0
            and ((smem_st_req is not None and smem_st_req == 0.0) or (smem_st_wf is not None and smem_st_wf == 0.0))
        )
    ):
        warnings.append(
            f"NCU contradictory SMEM store traffic/bank-conflict counters on {rec.get('kernel_name')}; store SMEM slots invalidated"
        )
        inv_slots_st = rec.setdefault("_invalid_slots", set())
        for sk_nm, sk_val in (("smem_st_requests", smem_st_req), ("smem_st_wavefronts", smem_st_wf), ("smem_bank_conflicts_st", bc_st)):
            if sk_val is not None:
                inv_slots_st.add(sk_nm)
        smem_st_req = None
        smem_st_wf = None
        bc_st = None

    if bc_ld is not None and bc_st is not None:
        bc_tot, bc_ovf = _safe_sum_pair(bc_ld, bc_st, "smem_bank_conflicts_total")
        bc_cov = "none" if bc_ovf else "complete"
    elif bc_ld is not None:
        bc_tot = None
        bc_cov = "partial_ld_only"
    elif bc_st is not None:
        bc_tot = None
        bc_cov = "partial_st_only"
    else:
        bc_tot = None
        bc_cov = "none"

    if smem_ld_req is not None and smem_st_req is not None:
        smem_req_tot, req_ovf = _safe_sum_pair(smem_ld_req, smem_st_req, "smem_requests_total")
        smem_req_cov = "none" if req_ovf else "complete"
    elif smem_ld_req is not None:
        smem_req_tot = float(smem_ld_req)
        smem_req_cov = "partial_ld_only"
    elif smem_st_req is not None:
        smem_req_tot = float(smem_st_req)
        smem_req_cov = "partial_st_only"
    else:
        smem_req_tot = None
        smem_req_cov = "none"

    if smem_ld_wf is not None and smem_st_wf is not None:
        smem_wf_tot, wf_ovf = _safe_sum_pair(smem_ld_wf, smem_st_wf, "smem_wavefronts_total")
        smem_wf_cov = "none" if wf_ovf else "complete"
    elif smem_ld_wf is not None:
        smem_wf_tot = float(smem_ld_wf)
        smem_wf_cov = "partial_ld_only"
    elif smem_st_wf is not None:
        smem_wf_tot = float(smem_st_wf)
        smem_wf_cov = "partial_st_only"
    else:
        smem_wf_tot = None
        smem_wf_cov = "none"

    stalls_pct = {k: float(v) for k, v in (rec.get("warp_stalls_pct") or {}).items() if v is not None}
    stalls_cpi = {k: float(v) for k, v in (rec.get("warp_stalls_cycles_per_issue") or {}).items() if v is not None}
    actual_pct = {k: v for k, v in stalls_pct.items() if k != "selected" and v > 0.0}
    actual_cpi = {k: v for k, v in stalls_cpi.items() if k != "selected" and v > 0.0}
    dom_stall: str | None = None
    dom_tied: list[str] = []
    dom_scale: str | None = None
    if actual_pct:
        mx = max(actual_pct.values())
        dom_tied = sorted(k for k, v in actual_pct.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = "pct_of_active_warps"
    elif actual_cpi:
        mx = max(actual_cpi.values())
        dom_tied = sorted(k for k, v in actual_cpi.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = "cycles_per_issued_inst"

    exact_slots_map: dict[str, Fraction] = rec.get("_exact_slots") or {}
    comp = rec.get("compute_throughput_pct")
    dram = rec.get("dram_throughput_pct")
    mem_sub = rec.get("memory_subsystem_throughput_pct")
    inferred_wall = _derive_ncu_wall_from_counters(
        comp,
        dram,
        mem_sub,
        c_exact=exact_slots_map.get("compute_throughput_pct"),
        d_exact=exact_slots_map.get("dram_throughput_pct"),
        ms_exact=exact_slots_map.get("memory_subsystem_throughput_pct"),
    )

    raw = {
        "duration_us": rec.get("duration_us"),
        "achieved_occupancy_pct": rec.get("achieved_occupancy_pct"),
        "theoretical_occupancy_pct": rec.get("theoretical_occupancy_pct"),
        "registers_per_thread": int(round(rec["registers_per_thread"])) if rec.get("registers_per_thread") is not None else None,
        "shared_mem_per_block_kib": tot_kib,
        "shared_mem_allocated_kib": float(alloc_kib) if alloc_kib is not None else None,
        "compute_throughput_pct": comp,
        "dram_throughput_pct": dram,
        "memory_subsystem_throughput_pct": mem_sub,
        "l1_hit_rate_pct": rec.get("l1_hit_rate_pct"),
        "l2_hit_rate_pct": rec.get("l2_hit_rate_pct"),
        "gmem_load_sectors": sec,
        "gmem_load_requests": req,
        "gmem_load_sectors_per_req": sectors_per_req,
        "gmem_load_sectors_per_req_from_scaled_units": sec_req_from_scaled,
        "gmem_load_efficiency_pct": rec.get("gmem_load_efficiency_pct"),
        "smem_bank_conflicts_ld": bc_ld,
        "smem_bank_conflicts_st": bc_st,
        "smem_bank_conflicts_total": bc_tot,
        "bank_conflicts_coverage": bc_cov,
        "smem_requests_total": smem_req_tot,
        "smem_wavefronts_total": smem_wf_tot,
        "warp_stalls_pct": stalls_pct,
        "warp_stalls_cycles_per_issue": stalls_cpi,
        "inferred_wall_heuristic": inferred_wall,
        "conflicting_slots": sorted(rec.get("_conflicting_slots") or ()),
        "invalid_slots": sorted(rec.get("_invalid_slots") or ()),
    }

    def _r(v: Any, nd: int = 3) -> float | None:
        return round(float(v), nd) if v is not None else None

    # Count ONLY parsed source counters (never double-count derived `tot_kib = st_kib + dy_kib`!)
    valid_metric_count = sum(
        1
        for k_v in (
            raw["duration_us"],
            raw["achieved_occupancy_pct"],
            raw["theoretical_occupancy_pct"],
            raw["registers_per_thread"],
            req_kib,
            alloc_kib,
            st_kib,
            dy_kib,
            comp,
            dram,
            mem_sub,
            raw["l1_hit_rate_pct"],
            raw["l2_hit_rate_pct"],
            sec,
            req,
            raw["gmem_load_efficiency_pct"],
            bc_ld,
            bc_st,
            smem_ld_req,
            smem_st_req,
            smem_ld_wf,
            smem_st_wf,
        )
        if k_v is not None
    ) + len(stalls_pct) + len(stalls_cpi)

    pub = {
        "id": rec.get("id"),
        "report_segment": rec.get("report_segment", 0),
        "launch_seq": rec.get("launch_seq"),
        "kernel_name": str(rec.get("kernel_name") or ""),
        "parsed": bool(valid_metric_count > 0),
        "identity_ambiguous": bool(rec.get("_identity_ambiguous", False)),
        "host_name": rec.get("host_name"),
        "process_id": rec.get("process_id"),
        "device_id": rec.get("device_id"),
        "context_id": rec.get("context_id"),
        "stream_id": rec.get("stream_id"),
        "block_size": rec.get("block_size"),
        "grid_size": rec.get("grid_size"),
        "duration_us": _r(raw["duration_us"], 3),
        "achieved_occupancy_pct": _r(raw["achieved_occupancy_pct"], 2),
        "theoretical_occupancy_pct": _r(raw["theoretical_occupancy_pct"], 2),
        "registers_per_thread": raw["registers_per_thread"],
        "shared_mem_per_block_kib": _r(tot_kib, 3),
        "shared_mem_allocated_kib": _r(alloc_kib, 3),
        "shared_mem_static_kib": _r(st_kib, 3),
        "shared_mem_dynamic_kib": _r(dy_kib, 3),
        "shared_mem_lower_bound_kib": _r(smem_lower_kib, 3),
        "shared_mem_coverage": smem_cov,
        "compute_throughput_pct": _r(comp, 2),
        "dram_throughput_pct": _r(dram, 2),
        "memory_subsystem_throughput_pct": _r(mem_sub, 2),
        "l1_hit_rate_pct": _r(raw["l1_hit_rate_pct"], 2),
        "l2_hit_rate_pct": _r(raw["l2_hit_rate_pct"], 2),
        "gmem_load_sectors": _r(sec, 1),
        "gmem_load_requests": _r(req, 1),
        "gmem_load_sectors_per_req": _r(sectors_per_req, 3),
        "gmem_load_sectors_per_req_from_scaled_units": sec_req_from_scaled,
        "gmem_load_efficiency_pct": _r(raw["gmem_load_efficiency_pct"], 2),
        "smem_bank_conflicts_ld": _r(bc_ld, 1),
        "smem_bank_conflicts_st": _r(bc_st, 1),
        "smem_bank_conflicts_total": _r(bc_tot, 1),
        "bank_conflicts_coverage": bc_cov,
        "smem_ld_requests": _r(smem_ld_req, 1),
        "smem_st_requests": _r(smem_st_req, 1),
        "smem_requests_total": _r(smem_req_tot, 1),
        "smem_requests_coverage": smem_req_cov,
        "smem_ld_wavefronts": _r(smem_ld_wf, 1),
        "smem_st_wavefronts": _r(smem_st_wf, 1),
        "smem_wavefronts_total": _r(smem_wf_tot, 1),
        "smem_wavefronts_coverage": smem_wf_cov,
        "warp_stalls_pct": {k: round(v, 3) for k, v in stalls_pct.items()},
        "warp_stalls_cycles_per_issue": {k: round(v, 3) for k, v in stalls_cpi.items()},
        "dominant_stall": dom_stall,
        "dominant_stall_tied": dom_tied if len(dom_tied) > 1 else [],
        "dominant_stall_scale": dom_scale,
        "inferred_wall_heuristic": inferred_wall,
        "conflicting_slots": raw["conflicting_slots"],
        "invalid_slots": raw["invalid_slots"],
        "n_parsed_metrics": valid_metric_count,
        "raw_metrics": {
            "duration_us": raw["duration_us"],
            "registers_per_thread": raw["registers_per_thread"],
            "theoretical_occupancy_pct": raw["theoretical_occupancy_pct"],
            "achieved_occupancy_pct": raw["achieved_occupancy_pct"],
            "shared_mem_per_block_kib": tot_kib,
            "shared_mem_allocated_kib": float(alloc_kib) if alloc_kib is not None else None,
            "shared_mem_static_kib": float(st_kib) if st_kib is not None else None,
            "shared_mem_dynamic_kib": float(dy_kib) if dy_kib is not None else None,
            "gmem_load_sectors": raw["gmem_load_sectors"],
            "gmem_load_requests": raw["gmem_load_requests"],
            "gmem_load_efficiency_pct": raw["gmem_load_efficiency_pct"],
            "gmem_load_sectors_per_req": raw["gmem_load_sectors_per_req"],
            "gmem_load_sectors_per_req_from_scaled_units": raw["gmem_load_sectors_per_req_from_scaled_units"],
            "smem_bank_conflicts_ld": raw["smem_bank_conflicts_ld"],
            "smem_bank_conflicts_st": raw["smem_bank_conflicts_st"],
            "smem_bank_conflicts_total": raw["smem_bank_conflicts_total"],
            "smem_ld_requests": smem_ld_req,
            "smem_st_requests": smem_st_req,
            "smem_requests_total": raw["smem_requests_total"],
            "smem_ld_wavefronts": smem_ld_wf,
            "smem_st_wavefronts": smem_st_wf,
            "smem_wavefronts_total": raw["smem_wavefronts_total"],
            "compute_throughput_pct": raw["compute_throughput_pct"],
            "dram_throughput_pct": raw["dram_throughput_pct"],
            "memory_subsystem_throughput_pct": raw["memory_subsystem_throughput_pct"],
            "l1_hit_rate_pct": raw["l1_hit_rate_pct"],
            "l2_hit_rate_pct": raw["l2_hit_rate_pct"],
            "warp_stalls_pct": stalls_pct,
            "warp_stalls_cycles_per_issue": stalls_cpi,
            "exact_rationals": {
                ek: f"{exact_slots_map[ek].numerator}/{exact_slots_map[ek].denominator}"
                for ek in (
                    "gmem_load_efficiency_pct",
                    "compute_throughput_pct",
                    "dram_throughput_pct",
                    "memory_subsystem_throughput_pct",
                    "theoretical_occupancy_pct",
                    "achieved_occupancy_pct",
                    "l1_hit_rate_pct",
                    "l2_hit_rate_pct",
                )
                if ek in exact_slots_map
                and exact_slots_map[ek].numerator.bit_length() <= 2048
                and exact_slots_map[ek].denominator.bit_length() <= 2048
            },
        },
    }
    return pub, raw


_NCU_COMPANION_COLS = frozenset(
    {
        "id",
        "process id",
        "process name",
        "host name",
        "device",
        "context",
        "stream",
        "block size",
        "grid size",
        "metric name",
        "metric value",
        "metric unit",
        "section name",
        "duration",
    }
)


_NCU_NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?$")


def _safe_sectors_per_req(sec: Any, req: Any) -> tuple[float | None, str | None]:
    """Single shared sectors/request ratio helper catching BOTH float64 overflow AND positive-numerator underflow to 0.0 (kills R11 P1-05 & P2-01!)."""
    if sec is None or req is None:
        return None, None
    try:
        sf = float(sec)
        rf = float(req)
    except (TypeError, ValueError, OverflowError):
        return None, "invalid numeric operands"
    if not (math.isfinite(sf) and math.isfinite(rf)) or rf <= 0.0 or sf < 0.0:
        return None, None
    raw = sf / rf
    if not math.isfinite(raw):
        return None, "overflowed float64"
    if sf > 0.0 and raw == 0.0:
        return None, "underflowed to 0.0"
    return raw, None


def _is_ncu_header_row(row: list[str]) -> bool:
    cols = [c.lstrip("\ufeff").strip().lower() for c in row]
    if "kernel name" not in cols or len(cols) < 2:
        return False
    # Genuine NCU CSV headers never contain numeric data cells (including thousands-separated `"1,000"`; kills R11 P1-01 & R12 P1-01!)
    if any(_parse_number_strict(c)[0] is not None for c in cols if c):
        return False
    other = [c for c in cols if c != "kernel name"]
    is_explicit_long = ("metric name" in cols) and ("metric value" in cols)
    if (not is_explicit_long) and any(
        c in ("n/a", "na", "none", "null", "nan", "inf", "-inf", "+inf", "us", "ns", "ms", "s", "%", "byte", "kbyte", "mbyte", "gbyte", "ratio", "clock", "cycle", "warp", "sector", "request", "instruction")
        for c in cols
    ):
        return False
    return any((c in _NCU_COMPANION_COLS) or (_classify_ncu_metric_name(c) is not None) for c in other)


def _has_malformed_csv_quotes(text: str) -> str | None:
    """Detect truncated unclosed trailing quotes and stray unescaped quotes in CSV text."""
    in_quotes = False
    at_field_start = True
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if in_quotes:
            if ch == '"':
                if idx + 1 < n and text[idx + 1] == '"':
                    idx += 2
                    continue
                in_quotes = False
                at_field_start = False
                # After closing quote, next char (if any) must be delimiter or newline
                if idx + 1 < n and text[idx + 1] not in (",", "\r", "\n"):
                    return "unexpected character after closing CSV quote"
        else:
            if ch == '"':
                if not at_field_start:
                    return "unexpected quote inside unquoted CSV field"
                in_quotes = True
                at_field_start = False
            elif ch in (",", "\r", "\n"):
                at_field_start = True
            else:
                at_field_start = False
        idx += 1
    if in_quotes:
        return "unclosed trailing quote in truncated CSV input"
    return None


def _strip_concatenated_csv_boms(text: str) -> str:
    """Strip UTF-8 BOMs at segment line boundaries outside quoted CSV fields so repeated BOM headers parse cleanly (kills R20 P0-02!)."""
    if "\ufeff" not in text:
        return text
    out: list[str] = []
    in_quotes = False
    at_field_start = True
    at_line_start = True
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if not in_quotes and at_line_start and ch == "\ufeff":
            idx += 1
            continue
        if in_quotes:
            if ch == '"':
                if idx + 1 < n and text[idx + 1] == '"':
                    out.append('""')
                    idx += 2
                    continue
                in_quotes = False
                at_field_start = False
            at_line_start = False
            out.append(ch)
        else:
            if ch == '"' and at_field_start:
                in_quotes = True
                at_field_start = False
                at_line_start = False
            elif ch in ("\r", "\n"):
                at_field_start = True
                at_line_start = True
            elif ch == ",":
                at_field_start = True
                at_line_start = False
            else:
                at_field_start = False
                at_line_start = False
            out.append(ch)
        idx += 1
    return "".join(out)


def parse_ncu_csv(csv_source: str | Path) -> dict[str, Any]:
    """Parse Nsight Compute (`ncu --csv` details OR `--page raw`) CSV output into MEASURED kernel metrics."""
    text, src_path = _load_text_source(csv_source, "NCU CSV")
    text = _strip_concatenated_csv_boms(text.lstrip("\ufeff"))
    def _ncu_error_return(msg: str) -> dict[str, Any]:
        return _sanitize_json(
            {
                "status": "parse_error",
                "evidence": "UNPARSED",
                "source_path": src_path,
                "format": None,
                "n_kernels": 0,
                "n_kernels_parsed": 0,
                "n_kernels_discovered": 0,
                "identity_ambiguous": False,
                "identity_ambiguous_kernels": [],
                "identity_ambiguous_segments": [],
                "kernels": [],
                "aggregate": None,
                "warnings": [msg],
            }
        )

    if not text.strip():
        return _ncu_error_return("Empty Nsight Compute CSV input.")

    # Parse full CSV BEFORE filtering `==PROF==` rows so multiline quoted CSV fields stay intact!
    quote_err = _has_malformed_csv_quotes(text)
    if quote_err is not None:
        return _ncu_error_return(f"CSV parse error: {quote_err}")
    try:
        raw_csv_rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error as exc:
        return _ncu_error_return(f"CSV parse error: {exc}")
    parsed_rows = [
        r
        for r in raw_csv_rows
        if any(c.strip() for c in r) and not (len(r) == 1 and r[0].lstrip().startswith("=="))
    ]
    first_hdr_idx = next((i for i, r in enumerate(parsed_rows) if _is_ncu_header_row(r)), None)
    if first_hdr_idx is None:
        return _ncu_error_return("No valid Nsight Compute CSV header containing 'Kernel Name' + companion columns found.")

    warnings: list[str] = []
    formats_seen: set[str] = set()
    long_records: dict[tuple[Any, ...], dict[str, Any]] = {}
    long_id_records: dict[tuple[int, str], dict[tuple[Any, ...], dict[str, Any]]] = {}
    ordered_recs: list[dict[str, Any]] = []
    wide_id_records: dict[tuple[int, str], list[dict[str, Any]]] = {}
    launch_seq = 0
    report_segment = 0
    header_count = 0
    ambiguous_seg_kernels: set[tuple[int, str]] = set()
    dup_id_warnings: list[str] = []
    unnamed_launch_rows = 0
    unnamed_launch_keys: set[tuple[Any, ...]] = set()

    i = first_hdr_idx
    header: list[str] = []
    header_low: list[str] = []
    is_long = False
    col_slots: list[tuple[int, str, str, str]] = []
    col_map: dict[str, int | None] = {}

    def _setup_header(row: list[str], next_row: list[str] | None) -> int:
        nonlocal header, header_low, is_long, col_slots, col_map, report_segment, header_count
        header_count += 1
        if header_count > 1:
            report_segment += 1
            warnings.append(
                f"Repeated NCU CSV header detected (segment {report_segment}); isolating launch IDs per header segment."
            )
        header = [c.lstrip("\ufeff").strip() for c in row]
        header_low = [c.lower() for c in header]

        # Reject duplicate structural identity / details columns instead of silently picking column 0 (kills R9 P1-11!)
        structural_cols = (
            "id",
            "kernel name",
            "metric name",
            "metric value",
            "metric unit",
            "section name",
            "process id",
            "host name",
            "device",
            "context",
            "stream",
            "block size",
            "grid size",
        )
        dup_struct = [sc for sc in structural_cols if header_low.count(sc) > 1]
        if dup_struct:
            raise ValueError(f"Duplicate structural column(s) in NCU CSV header: {', '.join(dup_struct)}")

        def _idx(name: str) -> int | None:
            return header_low.index(name) if name in header_low else None

        col_map = {
            "id": _idx("id"),
            "kernel_name": _idx("kernel name"),
            "metric_name": _idx("metric name"),
            "metric_value": _idx("metric value"),
            "metric_unit": _idx("metric unit"),
            "section_name": _idx("section name"),
            "process_id": _idx("process id"),
            "host_name": _idx("host name"),
            "device": _idx("device"),
            "context": _idx("context"),
            "stream": _idx("stream"),
            "block_size": _idx("block size"),
            "grid_size": _idx("grid size"),
        }
        is_long = (
            col_map["kernel_name"] is not None
            and col_map["metric_name"] is not None
            and col_map["metric_value"] is not None
        )
        formats_seen.add("details_long" if is_long else "raw_wide")
        if is_long:
            col_slots = []
            return 1

        units_row = [""] * len(header)
        advance = 1
        mapped_header_slots = [
            (j, _classify_ncu_metric_name(hname))
            for j, hname in enumerate(header)
        ]
        mapped_header_slots = [(j, sl) for j, sl in mapped_header_slots if sl is not None]

        def _is_recognized_ncu_unit_token(slot: str, cell_raw: str) -> bool:
            u = cell_raw.strip()
            if not u:
                return False
            # Explicit NCU dimensionless unit `"1"` is valid ONLY for dimensionless scalar/register/ratio slots (kills R15 P1-01 & R16 P1-04!)
            if u == "1" and (
                slot == "registers_per_thread"
                or slot in _SCALED_COUNT_UNITS
                or slot
                in (
                    "achieved_occupancy_pct",
                    "theoretical_occupancy_pct",
                    "l1_hit_rate_pct",
                    "l2_hit_rate_pct",
                    "gmem_load_efficiency_pct",
                    "compute_throughput_pct",
                    "dram_throughput_pct",
                    "memory_subsystem_throughput_pct",
                )
                or slot.startswith("stall_pct:")
            ):
                return True
            if _parse_number_strict(u)[0] is not None:
                return False
            if slot == "duration":
                return _convert_time_to_us(Fraction(1), u, False)[0] is not None
            if slot in ("smem_requested", "smem_allocated", "smem_static", "smem_dynamic"):
                return _convert_bytes_to_kib(Fraction(1), u, False)[0] is not None
            if slot == "registers_per_thread":
                return u in _REGS_VALID_UNITS
            if slot in _SCALED_COUNT_UNITS:
                return _convert_scaled_count(Fraction(1), u, False, slot)[0] is not None
            if slot.startswith("stall_cpi:"):
                return u in _STALL_CPI_VALID_UNITS
            if (
                slot in (
                    "achieved_occupancy_pct",
                    "theoretical_occupancy_pct",
                    "l1_hit_rate_pct",
                    "l2_hit_rate_pct",
                    "gmem_load_efficiency_pct",
                    "compute_throughput_pct",
                    "dram_throughput_pct",
                    "memory_subsystem_throughput_pct",
                )
                or slot.startswith("stall_pct:")
            ):
                return u in (_PCT_EXPLICIT_UNITS | _RATIO_EXPLICIT_UNITS)
            return False

        if next_row is not None and not _is_ncu_header_row(next_row):
            ck = col_map["kernel_name"]
            cid = col_map["id"]
            nk = next_row[ck].strip() if (ck is not None and ck < len(next_row)) else ""
            nid = next_row[cid].strip() if (cid is not None and cid < len(next_row)) else ""
            # NCU units rows NEVER carry a launch ID value (such as `-0` or negative/hex IDs; kills R15 P1-02!)
            if nk == "" and nid == "":
                if len(next_row) > len(header):
                    raise ValueError(
                        f"Malformed NCU CSV units row with {len(next_row)} columns exceeding header width {len(header)}."
                    )
                def _is_unit_like_token(slot: str, cell_raw: str) -> bool:
                    if _is_recognized_ncu_unit_token(slot, cell_raw):
                        return True
                    u = cell_raw.strip()
                    if not u or u == "1" or len(u) > 64:
                        return False
                    if _parse_number_strict(u)[0] is not None:
                        return False
                    if u.lower() in ("nan", "inf", "-inf", "+inf", "n/a", "na", "none", "null", "true", "false"):
                        return False
                    return any(ch.isalpha() or ch in "%/" for ch in u)

                def _is_missing_unit_placeholder(tok: str) -> bool:
                    return tok.strip().lower() in ("", "n/a", "na", "none", "null", "-")

                # Positively verify wide units rows across mapped + unmapped metric columns, retaining explicit incompatible units (e.g. `bytes` on `%`; kills R19 P0-02!).
                mapped_idx_set = {idx_m for idx_m, _ in mapped_header_slots}
                id_cols_blank = (
                    (ck is None or ck >= len(next_row) or not next_row[ck].strip())
                    and (cid is None or cid >= len(next_row) or not next_row[cid].strip())
                )
                has_non_num_unit = any(
                    idx_m < len(next_row)
                    and _is_unit_like_token(sl_m, next_row[idx_m])
                    and _parse_number_strict(next_row[idx_m])[0] is None
                    for idx_m, sl_m in mapped_header_slots
                )
                has_numeric_mapped = any(
                    idx_m < len(next_row)
                    and not _is_recognized_ncu_unit_token(sl_m, next_row[idx_m])
                    and not (has_non_num_unit and next_row[idx_m].strip() == "1")
                    and _parse_number_strict(next_row[idx_m])[0] is not None
                    for idx_m, sl_m in mapped_header_slots
                )
                has_numeric_unmapped = any(
                    j not in (ck, cid)
                    and j not in mapped_idx_set
                    and j < len(next_row)
                    and next_row[j].strip() not in ("", "1")
                    and _parse_number_strict(next_row[j])[0] is not None
                    for j in range(len(header))
                )
                has_unit_like = any(
                    idx_m < len(next_row) and _is_unit_like_token(sl_m, next_row[idx_m])
                    for idx_m, sl_m in mapped_header_slots
                )
                all_cells_unit_like = bool(
                    mapped_header_slots
                    and all(
                        idx_m < len(next_row)
                        and (
                            not next_row[idx_m].strip()
                            or _is_unit_like_token(sl_m, next_row[idx_m])
                            or (has_non_num_unit and next_row[idx_m].strip() == "1")
                            or (has_unit_like and id_cols_blank and _is_missing_unit_placeholder(next_row[idx_m]))
                        )
                        for idx_m, sl_m in mapped_header_slots
                    )
                )
                all_cells_recognized_units = bool(
                    mapped_header_slots
                    and all(
                        idx_m < len(next_row)
                        and (
                            not next_row[idx_m].strip()
                            or _is_recognized_ncu_unit_token(sl_m, next_row[idx_m])
                            or (id_cols_blank and _is_missing_unit_placeholder(next_row[idx_m]))
                        )
                        for idx_m, sl_m in mapped_header_slots
                    )
                )
                if (not has_numeric_mapped) and (not has_numeric_unmapped) and has_unit_like and all_cells_unit_like and (has_non_num_unit or all_cells_recognized_units):
                    units_row = [
                        ("" if _is_missing_unit_placeholder(next_row[j]) else next_row[j].strip()) if j < len(next_row) else ""
                        for j in range(len(header))
                    ]
                    advance = 2
        col_slots = []
        for idx_c, hname in enumerate(header):
            slot = _classify_ncu_metric_name(hname)
            if slot is not None:
                col_slots.append((idx_c, slot, units_row[idx_c] if idx_c < len(units_row) else "", hname))
        return advance

    def _cell(row: list[str], key: str) -> str | None:
        ci = col_map.get(key)
        if ci is None or ci >= len(row):
            return None
        v = row[ci].strip()
        return v if v else None

    ambiguous_long_ids: set[tuple[int, str]] = set()
    ambiguous_wide_ids: set[tuple[int, str]] = set()
    while i < len(parsed_rows):
        row = parsed_rows[i]
        if _is_ncu_header_row(row):
            nxt = parsed_rows[i + 1] if i + 1 < len(parsed_rows) else None
            try:
                i += _setup_header(row, nxt)
            except ValueError as exc:
                return _ncu_error_return(str(exc))
            continue

        if header and len(row) > len(header):
            # Extra CSV columns (e.g. unquoted comma in numeric values like `1,234`) shift downstream fields; fail closed (kills R10 P1-09!)
            return _ncu_error_return(
                f"Malformed NCU CSV data row with {len(row)} columns exceeding header width {len(header)} (possible unquoted comma or delimiter shift)."
            )

        kname = _cell(row, "kernel_name")
        if not kname:
            # Non-empty structural data row missing Kernel Name MUST NOT be silently dropped (kills R12 P1-02!)
            has_struct_data = bool(
                _cell(row, "id") is not None
                or _cell(row, "metric_name") is not None
                or _cell(row, "metric_value") is not None
                or any(_parse_number_strict(c)[0] is not None for c in row if c.strip())
            )
            if has_struct_data:
                unnamed_launch_rows += 1
                u_id = _cell(row, "id")
                # In raw-wide format every row is a distinct kernel launch (never merge two unnamed wide rows sharing an ID; kills R13 P2-01!).
                if is_long and u_id is not None:
                    lid_canon_u = _canonical_launch_id_key(u_id)
                    lid_key_u = (report_segment, lid_canon_u)
                    u_key: tuple[Any, ...] = (report_segment, "id", lid_canon_u)
                    if "unnamed_long_ids" not in locals():
                        unnamed_long_ids: set[tuple[int, str]] = set()
                    unnamed_long_ids.add(lid_key_u)
                    if lid_key_u in long_id_records:
                        if lid_key_u not in ambiguous_long_ids:
                            ambiguous_long_ids.add(lid_key_u)
                            for prev_lu in long_id_records[lid_key_u].values():
                                prev_lu["_identity_ambiguous"] = True
                                if prev_lu.get("kernel_name"):
                                    ambiguous_seg_kernels.add((report_segment, str(prev_lu.get("kernel_name") or "")))
                        dup_id_warnings.append(
                            f"Duplicate NCU details-long launch ID {u_id!r} (including unnamed row) within segment {report_segment}; launch identity ambiguous."
                        )
                else:
                    u_key = (report_segment, "row", i)
                    if not is_long and u_id is not None:
                        wid_canon_u = _canonical_launch_id_key(u_id)
                        wid_key_u = (report_segment, wid_canon_u)
                        prev_wu = wide_id_records.setdefault(wid_key_u, [])
                        if prev_wu:
                            if wid_key_u not in ambiguous_wide_ids:
                                ambiguous_wide_ids.add(wid_key_u)
                                for pr_wu in prev_wu:
                                    pr_wu["_identity_ambiguous"] = True
                                    if pr_wu.get("kernel_name"):
                                        ambiguous_seg_kernels.add((report_segment, str(pr_wu.get("kernel_name") or "")))
                            dup_id_warnings.append(
                                f"Duplicate NCU raw-wide launch ID {u_id!r} (including unnamed row) within segment {report_segment}; launch identity ambiguous."
                            )
                        else:
                            prev_wu.append({"_identity_ambiguous": True, "kernel_name": ""})
                unnamed_launch_keys.add(u_key)
            i += 1
            continue

        if is_long:
            kid = _cell(row, "id")
            if kid is None:
                ambiguous_seg_kernels.add((report_segment, kname))
            pid = _cell(row, "process_id")
            host_id = _cell(row, "host_name")
            dev_id = _cell(row, "device")
            ctx_id = _cell(row, "context")
            str_id = _cell(row, "stream")
            blk = _cell(row, "block_size")
            grd = _cell(row, "grid_size")
            # Include report_segment, host_name & canonical launch ID key so `-0` vs `0` unify across hosts/parsers/validators (kills R11 P1-02 & R15 P1-04!)
            kid_canon = _canonical_launch_id_key(kid) if kid is not None else None
            comp_key = (report_segment, kid_canon, host_id or "", pid or "", dev_id or "", ctx_id or "", str_id or "", kname, blk or "", grd or "")
            rec = long_records.get(comp_key)
            if rec is None:
                rec = {
                    "id": kid,
                    "report_segment": report_segment,
                    "launch_seq": launch_seq,
                    "kernel_name": kname,
                    "host_name": host_id,
                    "process_id": pid,
                    "device_id": dev_id,
                    "context_id": ctx_id,
                    "stream_id": str_id,
                    "block_size": blk,
                    "grid_size": grd,
                    "_identity_ambiguous": kid is None,
                    "_long_missing_id": kid is None,
                }
                launch_seq += 1
                long_records[comp_key] = rec
                ordered_recs.append(rec)
                # Track `(report_segment, canonical_id)` across distinct kernels/configs AND unnamed details-long rows (kills R8 P1-07, R11 P1-02 & R14 P1-09!)
                if kid_canon is not None:
                    lid_key = (report_segment, kid_canon)
                    bucket = long_id_records.setdefault(lid_key, {})
                    if "unnamed_long_ids" in locals() and lid_key in unnamed_long_ids:
                        rec["_identity_ambiguous"] = True
                        ambiguous_seg_kernels.add((report_segment, kname))
                        dup_id_warnings.append(
                            f"Duplicate NCU details-long launch ID {kid!r} (sharing ID with unnamed row) within segment {report_segment}; launch identity ambiguous."
                        )
                    if bucket and comp_key not in bucket:
                        if lid_key not in ambiguous_long_ids:
                            ambiguous_long_ids.add(lid_key)
                            for prev_r in bucket.values():
                                prev_r["_identity_ambiguous"] = True
                                ambiguous_seg_kernels.add((report_segment, str(prev_r.get("kernel_name") or "")))
                        rec["_identity_ambiguous"] = True
                        ambiguous_seg_kernels.add((report_segment, kname))
                        dup_id_warnings.append(
                            f"Duplicate NCU details-long launch ID {kid!r} across distinct kernels/configs in segment {report_segment}; launch identity ambiguous."
                        )
                    bucket[comp_key] = rec
            mname = _cell(row, "metric_name") or ""
            mval_raw = _cell(row, "metric_value")
            munit = _cell(row, "metric_unit") or ""
            sec_name = (_cell(row, "section_name") or "").strip().lower()
            # Flag repeated identical metric names within the same `(segment, id, section)` launch as duplicate-launch ambiguity,
            # while allowing cross-Section display of the same launch metric (still value-checked by `_store_slot`; kills R12 P2-02!).
            mname_key = mname.strip().lower()
            if mname_key:
                seen_mnames = rec.setdefault("_seen_metric_names", set())
                dedup_mkey = (sec_name, mname_key) if sec_name else ("", mname_key)
                if dedup_mkey in seen_mnames:
                    rec["_identity_ambiguous"] = True
                    ambiguous_seg_kernels.add((report_segment, kname))
                    dup_id_warnings.append(
                        f"Duplicate metric {mname!r} for launch ID {kid!r} of {kname!r} in segment {report_segment}; launch identity ambiguous."
                    )
                else:
                    seen_mnames.add(dedup_mkey)
            slot = _classify_ncu_metric_name(mname)
            mval, had_pct = _parse_number_strict(mval_raw)
            if mval is not None:
                if slot is not None:
                    _apply_ncu_slot(rec, slot, mval, munit, had_pct, mname, warnings)
            elif slot is not None:
                inv_key = "duration_us" if slot == "duration" else slot
                _mark_ncu_slot_invalid(rec, inv_key)
                raw_disp = mval_raw if (mval_raw is not None and mval_raw.strip()) else "<empty>"
                warnings.append(f"invalid or missing numeric value {raw_disp!r} for NCU metric {mname!r} ({inv_key})")
        else:
            wide_id = _cell(row, "id")
            wide_missing_id = bool(col_map["id"] is not None and wide_id is None)
            rec = {
                "id": wide_id,
                "report_segment": report_segment,
                "launch_seq": launch_seq,
                "kernel_name": kname,
                "host_name": _cell(row, "host_name"),
                "process_id": _cell(row, "process_id"),
                "device_id": _cell(row, "device"),
                "context_id": _cell(row, "context"),
                "stream_id": _cell(row, "stream"),
                "block_size": _cell(row, "block_size"),
                "grid_size": _cell(row, "grid_size"),
                "_identity_ambiguous": wide_missing_id,
            }
            if wide_missing_id:
                ambiguous_seg_kernels.add((report_segment, kname))
            if wide_id is not None:
                wid_canon = _canonical_launch_id_key(wide_id)
                wid_key = (report_segment, wid_canon)
                prev_wide = wide_id_records.setdefault(wid_key, [])
                if prev_wide:
                    if wid_key not in ambiguous_wide_ids:
                        ambiguous_wide_ids.add(wid_key)
                        for pr_w in prev_wide:
                            pr_w["_identity_ambiguous"] = True
                            pr_kn = str(pr_w.get("kernel_name") or "").strip()
                            if pr_kn:
                                ambiguous_seg_kernels.add((report_segment, pr_kn))
                    rec["_identity_ambiguous"] = True
                    ambiguous_seg_kernels.add((report_segment, kname))
                    dup_id_warnings.append(
                        f"Duplicate NCU raw-wide launch ID {wide_id!r} within segment {report_segment}; launch identity ambiguous."
                    )
                else:
                    prev_wide.append(rec)
            launch_seq += 1
            for ci, slot, unit, hname in col_slots:
                if ci >= len(row):
                    inv_key = "duration_us" if slot == "duration" else slot
                    _mark_ncu_slot_invalid(rec, inv_key)
                    warnings.append(f"truncated row missing column for NCU metric {hname!r} ({inv_key})")
                    continue
                cell_raw = row[ci]
                mval, had_pct = _parse_number_strict(cell_raw)
                if mval is not None:
                    _apply_ncu_slot(rec, slot, mval, unit, had_pct, hname, warnings)
                else:
                    inv_key = "duration_us" if slot == "duration" else slot
                    _mark_ncu_slot_invalid(rec, inv_key)
                    raw_disp = cell_raw.strip() if (cell_raw is not None and cell_raw.strip()) else "<empty>"
                    warnings.append(f"invalid or empty numeric value {raw_disp!r} for NCU metric {hname!r} ({inv_key})")
            ordered_recs.append(rec)
        i += 1

    # Propagate per-(segment, kernel_name) missing/duplicate-ID ambiguity ONLY to launches of that kernel in that segment
    for r in ordered_recs:
        if (r.get("report_segment", 0), str(r.get("kernel_name") or "")) in ambiguous_seg_kernels:
            r["_identity_ambiguous"] = True
    identity_ambiguous = bool(ambiguous_seg_kernels)
    if dup_id_warnings:
        warnings.extend(list(dict.fromkeys(dup_id_warnings))[:8])
    elif identity_ambiguous:
        warnings.append(
            "NCU details CSV lacked an 'ID' value for kernel(s): "
            + ", ".join(sorted({kn for _, kn in ambiguous_seg_kernels})[:8])
            + "; distinct launches of those kernel(s) may have merged."
        )

    if unnamed_launch_keys:
        warnings.append(
            f"NCU CSV contained {unnamed_launch_rows} non-empty data row(s) across {len(unnamed_launch_keys)} "
            "launch(es) with missing Kernel Name; discovered launch & duration coverage marked incomplete."
        )

    finalized = [_finalize_ncu_kernel(r, warnings) for r in ordered_recs]
    n_discovered = len(finalized) + len(unnamed_launch_keys)
    all_pub_kernels = [p for p, _ in finalized]
    parsed_pairs = [(pub, raw) for pub, raw in finalized if pub["n_parsed_metrics"] > 0]
    fmt_label = "+".join(sorted(formats_seen)) if formats_seen else None
    if not parsed_pairs:
        return _sanitize_json(
            {
                "status": "parse_error",
                "evidence": "UNPARSED",
                "source_path": src_path,
                "format": fmt_label,
                "n_kernels": len(all_pub_kernels),
                "n_kernels_parsed": 0,
                "n_kernels_discovered": n_discovered,
                "identity_ambiguous": identity_ambiguous,
                "identity_ambiguous_kernels": sorted({kn for _, kn in ambiguous_seg_kernels}),
                "identity_ambiguous_segments": [
                    {"report_segment": seg, "kernel_name": kn}
                    for seg, kn in sorted(ambiguous_seg_kernels)
                ],
                "kernels": all_pub_kernels,
                "aggregate": None,
                "warnings": list(dict.fromkeys(warnings or ["Found kernel rows, but 0 valid Nsight Compute metric counters parsed."])),
            }
        )

    raw_kernels = [r for _, r in parsed_pairs]
    all_discovered_parsed = (len(parsed_pairs) == n_discovered)
    durs = [r["duration_us"] for r in raw_kernels]
    parsed_durs_present = bool(raw_kernels and all(d is not None and d > 0.0 for d in durs))
    all_durs_present = bool(all_discovered_parsed and parsed_durs_present)
    weights = [float(d) for d in durs] if parsed_durs_present else [1.0] * len(raw_kernels)
    agg_mode = (
        "duration_weighted_mean"
        if all_durs_present
        else ("duration_weighted_mean_parsed_subset" if parsed_durs_present else "unweighted_mean")
    )
    weight_prefix = "duration_weighted_mean" if parsed_durs_present else "unweighted_mean"
    has_long_missing_id = any(bool(r.get("_long_missing_id")) for r in ordered_recs)
    _raw_tot_dur = sum(float(d) for d in durs) if (all_durs_present and not has_long_missing_id) else None
    if _raw_tot_dur is not None and not math.isfinite(_raw_tot_dur):
        total_dur_us: float | None = None
        dur_cov_complete = False
        warnings.append("NCU aggregate total_duration_us overflowed float64; marked incomplete.")
    else:
        total_dur_us = _raw_tot_dur
        dur_cov_complete = bool(all_durs_present and not identity_ambiguous)
    _raw_obs_dur = sum(float(d) for d in durs if d is not None) if any(d is not None for d in durs) else None
    observed_dur_sum_us = _raw_obs_dur if (_raw_obs_dur is not None and math.isfinite(_raw_obs_dur)) else None

    # Scale-normalized weighted mean with exact Fraction fallback for extreme dynamic ranges (prevents `(1e300, 1e-100)` underflow! Kills R8 P1-12 & R11 P2-02!)
    def _scaled_weighted_mean(pairs: list[tuple[float, float]]) -> float | None:
        if not pairs:
            return None
        loc_max_w = max(w for _, w in pairs)
        loc_min_w = min(w for _, w in pairs)
        loc_max_v = max(abs(fv) for fv, _ in pairs)
        if loc_max_w <= 0.0 or not math.isfinite(loc_max_w):
            return None
        if loc_max_v == 0.0:
            return 0.0
        need_exact = (loc_min_w > 0.0 and (loc_max_w / loc_min_w) > 1e150) or loc_max_w > 1e150 or loc_min_w < 1e-150 or loc_max_v > 1e150
        if need_exact:
            try:
                num_fr = Fraction(0)
                den_fr = Fraction(0)
                for fv, w in pairs:
                    wf = Fraction.from_float(w)
                    num_fr += Fraction.from_float(fv) * wf
                    den_fr += wf
                if den_fr <= 0:
                    return None
                res_ex = float(num_fr / den_fr)
                return res_ex if math.isfinite(res_ex) else None
            except (OverflowError, ValueError):
                return None
        try:
            den = math.fsum(w / loc_max_w for _, w in pairs)
            if den <= 0.0 or not math.isfinite(den):
                return None
            num_s = math.fsum((fv / loc_max_v) * (w / loc_max_w) for fv, w in pairs)
            if not math.isfinite(num_s):
                return None
            res = (num_s / den) * loc_max_v
            return res if math.isfinite(res) else None
        except OverflowError:
            return None

    def _agg_mean_with_cov(field: str) -> tuple[float | None, dict[str, int]]:
        pairs: list[tuple[float, float]] = []
        for r, w in zip(raw_kernels, weights):
            v = r.get(field)
            if v is not None and math.isfinite(w) and w > 0.0:
                fv = float(v)
                if math.isfinite(fv):
                    pairs.append((fv, w))
        covered = len(pairs)
        cov_info = {"covered_launches": covered, "total_discovered_launches": n_discovered}
        res = _scaled_weighted_mean(pairs)
        return (round(res, 3) if res is not None else None), cov_info

    def _agg_mean(field: str) -> float | None:
        val, _ = _agg_mean_with_cov(field)
        return val

    # Scale-normalized pooled sectors/request with exact underflow guard matching per-kernel `_safe_sectors_per_req` (kills R11 P2-01!)
    sr_pairs: list[tuple[float, float]] = []
    for r in raw_kernels:
        if r.get("gmem_load_sectors") is not None and r.get("gmem_load_requests") is not None:
            sv = float(r["gmem_load_sectors"])
            rv = float(r["gmem_load_requests"])
            if math.isfinite(sv) and math.isfinite(rv) and rv > 0.0:
                sr_pairs.append((sv, rv))
    if sr_pairs:
        try:
            sec_fr = sum((Fraction.from_float(s) for s, _ in sr_pairs), Fraction(0))
            req_fr = sum((Fraction.from_float(r) for _, r in sr_pairs), Fraction(0))
            if req_fr > 0:
                ratio_fr = sec_fr / req_fr
                raw_pooled_ex = float(ratio_fr)
                if math.isfinite(raw_pooled_ex) and (raw_pooled_ex > 0.0 or sec_fr == 0):
                    raw_pooled: float | None = raw_pooled_ex
                else:
                    raw_pooled = None
            else:
                raw_pooled = None
        except (OverflowError, ValueError):
            raw_pooled = None
        pooled_sec_per_req = round(raw_pooled, 3) if raw_pooled is not None else None
    else:
        pooled_sec_per_req = None

    # Complete bank conflicts total ONLY if EVERY discovered kernel parsed, identity is unambiguous, and all have ld+st coverage (kills R15 P2-05!)
    all_bc_complete = bool(
        all_discovered_parsed
        and (not identity_ambiguous)
        and all(r.get("bank_conflicts_coverage") == "complete" for r in raw_kernels)
    )
    if all_bc_complete:
        _raw_bc = sum(float(r["smem_bank_conflicts_total"]) for r in raw_kernels)
        total_bc: float | None = round(_raw_bc, 1) if math.isfinite(_raw_bc) else None
        bc_agg_cov = "complete" if total_bc is not None else "overflow"
    else:
        obs_bc = [
            float(r["smem_bank_conflicts_ld"] or 0.0) + float(r["smem_bank_conflicts_st"] or 0.0)
            for r in raw_kernels
            if r.get("smem_bank_conflicts_ld") is not None or r.get("smem_bank_conflicts_st") is not None
        ]
        total_bc = None
        bc_agg_cov = "partial" if obs_bc else "none"
    any_bc_positive = any(
        (r.get("smem_bank_conflicts_ld") or 0.0) > 0.0 or (r.get("smem_bank_conflicts_st") or 0.0) > 0.0
        for r in raw_kernels
    )

    # Aggregate warp stalls using normalized weights (immune to 1e308 duration overflow!) + per-key coverage
    def _agg_stall_dict(dict_field: str) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, int]], bool]:
        slot_prefix = "stall_pct:" if dict_field == "warp_stalls_pct" else "stall_cpi:"
        bad_keys = {
            sl.split(":", 1)[1].strip()
            for r in raw_kernels
            for sl in ((r.get("invalid_slots") or []) + (r.get("conflicting_slots") or []))
            if isinstance(sl, str) and sl.startswith(slot_prefix) and sl.split(":", 1)[1].strip()
        }
        keys = sorted({sk for r in raw_kernels for sk in (r.get(dict_field) or {}).keys()} | bad_keys)
        if not keys:
            return {}, {}, {}, False
        raw_out: dict[str, float] = {}
        rounded_out: dict[str, float] = {}
        cov_out: dict[str, dict[str, int]] = {}
        complete_cov = all_discovered_parsed
        if bad_keys - {"selected"}:
            complete_cov = False
        for sk in keys:
            pairs_s: list[tuple[float, float]] = []
            for r, w in zip(raw_kernels, weights):
                v = (r.get(dict_field) or {}).get(sk)
                if v is not None and math.isfinite(w) and w > 0.0:
                    fv = float(v)
                    if math.isfinite(fv):
                        pairs_s.append((fv, w))
            covered = len(pairs_s)
            cov_out[sk] = {"covered_launches": covered, "total_discovered_launches": n_discovered}
            # `selected` is excluded from dominant stall competition and must not poison completeness (kills R8 P2-03!)
            if sk != "selected" and covered != len(raw_kernels):
                complete_cov = False
            if pairs_s:
                val_raw = _scaled_weighted_mean(pairs_s)
                if val_raw is not None:
                    raw_out[sk] = val_raw
                    rounded_out[sk] = round(val_raw, 3)
        return raw_out, rounded_out, cov_out, complete_cov

    raw_agg_stalls_pct, agg_stalls_pct, agg_stalls_pct_cov, pct_stall_complete = _agg_stall_dict("warp_stalls_pct")
    raw_agg_stalls_cpi, agg_stalls_cpi, agg_stalls_cpi_cov, cpi_stall_complete = _agg_stall_dict("warp_stalls_cycles_per_issue")
    pos_pct_raw = {k: v for k, v in raw_agg_stalls_pct.items() if k != "selected" and v > 0.0}
    pos_cpi_raw = {k: v for k, v in raw_agg_stalls_cpi.items() if k != "selected" and v > 0.0}
    dom_stall: str | None = None
    dom_tied: list[str] = []
    dom_scale: str | None = None
    dom_cov = "none"
    if pos_pct_raw and pct_stall_complete:
        mx = max(pos_pct_raw.values())
        dom_tied = sorted(k for k, v in pos_pct_raw.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = f"{weight_prefix}_pct_of_active_warps"
        dom_cov = "complete"
    elif pos_cpi_raw and cpi_stall_complete:
        mx = max(pos_cpi_raw.values())
        dom_tied = sorted(k for k, v in pos_cpi_raw.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = f"{weight_prefix}_cycles_per_issued_inst"
        dom_cov = "complete"
    elif pos_pct_raw or pos_cpi_raw:
        dom_cov = "incomplete_disjoint_kernel_coverage"

    all_have_sm_dram = bool(
        all_discovered_parsed
        and all(r.get("compute_throughput_pct") is not None and r.get("dram_throughput_pct") is not None for r in raw_kernels)
    )
    agg_ach_occ, cov_ach_occ = _agg_mean_with_cov("achieved_occupancy_pct")
    agg_theo_occ, cov_theo_occ = _agg_mean_with_cov("theoretical_occupancy_pct")
    agg_comp, cov_comp = _agg_mean_with_cov("compute_throughput_pct")
    agg_dram, cov_dram = _agg_mean_with_cov("dram_throughput_pct")
    agg_mem_sub, cov_mem_sub = _agg_mean_with_cov("memory_subsystem_throughput_pct")
    agg_l1, cov_l1 = _agg_mean_with_cov("l1_hit_rate_pct")
    agg_l2, cov_l2 = _agg_mean_with_cov("l2_hit_rate_pct")
    agg_sec_req, cov_sec_req = _agg_mean_with_cov("gmem_load_sectors_per_req")
    agg_gmem_eff, cov_gmem_eff = _agg_mean_with_cov("gmem_load_efficiency_pct")
    agg_wall: str | None = None
    if all_have_sm_dram and agg_comp is not None and agg_dram is not None:
        if len(raw_kernels) == 1:
            agg_wall = raw_kernels[0]["inferred_wall_heuristic"]
        else:
            unique_walls = {r["inferred_wall_heuristic"] for r in raw_kernels}
            agg_wall = next(iter(unique_walls)) if len(unique_walls) == 1 else "mixed_multi_kernel"

    max_regs = max((r["registers_per_thread"] for r in raw_kernels if r["registers_per_thread"] is not None), default=None)
    max_smem = max((r["shared_mem_per_block_kib"] for r in raw_kernels if r["shared_mem_per_block_kib"] is not None), default=None)

    def _round_dur_preserve_pos(val: float | None, ndigits: int = 3) -> float | None:
        if val is None or not math.isfinite(val):
            return None
        rv = round(float(val), ndigits)
        if val > 0.0 and rv == 0.0:
            return float(f"{float(val):.4g}")
        return rv

    aggregate = {
        "aggregation_mode": agg_mode,
        "all_discovered_kernels_parsed": all_discovered_parsed,
        "duration_coverage_complete": dur_cov_complete,
        "total_duration_us": _round_dur_preserve_pos(total_dur_us, 3),
        "observed_duration_sum_us": _round_dur_preserve_pos(observed_dur_sum_us, 3),
        "total_duration_us_raw": total_dur_us,
        "observed_duration_sum_us_raw": observed_dur_sum_us,
        "mean_achieved_occupancy_pct": agg_ach_occ,
        "mean_theoretical_occupancy_pct": agg_theo_occ,
        "max_registers_per_thread": max_regs,
        "max_shared_mem_per_block_kib": round(float(max_smem), 3) if max_smem is not None else None,
        "mean_compute_throughput_pct": agg_comp,
        "mean_dram_throughput_pct": agg_dram,
        "mean_memory_subsystem_throughput_pct": agg_mem_sub,
        "mean_l1_hit_rate_pct": agg_l1,
        "mean_l2_hit_rate_pct": agg_l2,
        "pooled_gmem_load_sectors_per_req": pooled_sec_per_req,
        "mean_gmem_load_sectors_per_req": agg_sec_req,
        "mean_gmem_load_efficiency_pct": agg_gmem_eff,
        "scalar_metric_coverage": {
            "achieved_occupancy_pct": cov_ach_occ,
            "theoretical_occupancy_pct": cov_theo_occ,
            "compute_throughput_pct": cov_comp,
            "dram_throughput_pct": cov_dram,
            "memory_subsystem_throughput_pct": cov_mem_sub,
            "l1_hit_rate_pct": cov_l1,
            "l2_hit_rate_pct": cov_l2,
            "gmem_load_sectors_per_req": cov_sec_req,
            "gmem_load_efficiency_pct": cov_gmem_eff,
        },
        "total_smem_bank_conflicts": total_bc,
        "bank_conflicts_coverage": bc_agg_cov,
        "any_smem_bank_conflict_observed": any_bc_positive,
        "warp_stalls_pct": agg_stalls_pct,
        "warp_stalls_pct_coverage": agg_stalls_pct_cov,
        "warp_stalls_cycles_per_issue": agg_stalls_cpi,
        "warp_stalls_cycles_per_issue_coverage": agg_stalls_cpi_cov,
        "dominant_stall": dom_stall,
        "dominant_stall_tied": dom_tied if len(dom_tied) > 1 else [],
        "dominant_stall_scale": dom_scale,
        "dominant_stall_coverage": dom_cov,
        "inferred_wall_heuristic": agg_wall,
    }

    return _sanitize_json(
        {
            "status": "ok",
            "evidence": "MEASURED",
            "source_path": src_path,
            "format": fmt_label,
            "n_kernels": len(all_pub_kernels),
            "n_kernels_parsed": len(parsed_pairs),
            "n_kernels_discovered": n_discovered,
            "identity_ambiguous": identity_ambiguous,
            "identity_ambiguous_kernels": sorted({kn for _, kn in ambiguous_seg_kernels}),
            "identity_ambiguous_segments": [
                {"report_segment": seg, "kernel_name": kn}
                for seg, kn in sorted(ambiguous_seg_kernels)
            ],
            "kernels": all_pub_kernels,
            "aggregate": aggregate,
            "warnings": list(dict.fromkeys(warnings)),
        }
    )


# ---------------------------------------------------------------------------
# 2. SASS Disassembly Parser (`cuobjdump --dump-sass` / `nvdisasm`)
# ---------------------------------------------------------------------------

_SASS_FUNC_HDR_RE = re.compile(
    r"^\s*(?:Function\s*:\s*(.*?)\s*$|//[-=]+\s*\.text\.([^\s]+?)(?:\s+[-=]+|[-=]{3,})?\s*$|\.section\s+\.text\.([^\s,]+)(?:\s*,[^\r\n]*)?\s*$)"
)
# Strictly match genuine cuobjdump/nvdisasm architecture header lines with full-line anchors (including multi-arch `.headerflags @"..."`)
_SASS_ARCH_RE = re.compile(
    r"^\s*(?:\.?headerflags\s*(?::|@?\s*\")[^\r\n]*?EF_CUDA_SM(\d+[a-z]?)(?![A-Za-z0-9_])[^\r\n]*$|(?:arch|code)\s*=\s*(sm_\d+[a-z]?)\s*$|code\s+for\s+(sm_\d+[a-z]?)\s*$)",
    re.IGNORECASE,
)
_SASS_HEADERFLAGS_SM_RE = re.compile(r"EF_CUDA_SM(\d+[a-z]?)(?![A-Za-z0-9_])", re.IGNORECASE)
_SASS_ADDR_PREFIX_RE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s*")
_SASS_INST_RE = re.compile(r"^\s*(?:@!?U?P[T0-7]\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)(?:\s+(.*)|)$")
# Capture full dotted modifier chain on R/UR so `.reuse.64` is ALWAYS detected for 64-bit pair bounds (kills R8 P1-03!)
_SASS_REG_RE = re.compile(r"(?<![A-Za-z0-9_.])R(\d{1,4})((?:\.[A-Za-z0-9_]+)*)\b")
_SASS_UREG_RE = re.compile(r"(?<![A-Za-z0-9_.])UR(\d{1,4})((?:\.[A-Za-z0-9_]+)*)\b")
_SASS_REG_TOKEN_PAT = r"(?<![A-Za-z0-9_.])(?:R\d{1,4}|RZ|UR\d{1,4}|URZ|P[0-7T]|UP[0-7T]|SR_\w+)\b"
_SASS_REG_OR_IMM_RE = re.compile(
    rf"(?:{_SASS_REG_TOKEN_PAT}|(?<![A-Za-z0-9_.])c\[0x[0-9a-fA-F]+\]|\b0x[0-9a-fA-F]+\b)"
)
_SASS_SYNTAX_EVIDENCE_RE = re.compile(
    rf"(?:{_SASS_REG_TOKEN_PAT}|(?<![A-Za-z0-9_.])c\[0x[0-9a-fA-F]+\]|\b0x[0-9a-fA-F]+\b|(?<![A-Za-z0-9_.])desc\[)"
)
_SASS_REG_DST_RE = re.compile(r"^[+-]?(?:!)?(?:R\d{1,4}|RZ|UR\d{1,4}|URZ|P[0-7T]|UP[0-7T])(?:\.[A-Za-z0-9_]+)*$")
_SASS_DATA_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)$")
_SASS_THREAD_DATA_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ)$")
_SASS_UNIFORM_DATA_REG_RE = re.compile(r"^(?:UR\d{1,4}|URZ)$")
_SASS_STORE_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)(?:\.reuse)?$")
_SASS_THREAD_STORE_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ)(?:\.reuse)?$")
_SASS_PRED_REG_RE = re.compile(r"^(?:!)?U?P[0-7T]\b")
_SASS_PRED_FULL_RE = re.compile(r"^(?:!)?U?P[0-7T]$")
_SASS_PLAIN_REG_OR_IMM_TOK_RE = re.compile(
    r"^(?:[+-]?(?:~|!)?(?:\|(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)(?:\.[A-Za-z0-9_]+)*\||(?:R\d{1,4}|RZ|UR\d{1,4}|URZ|P[0-7T]|UP[0-7T]|SR_\w+|SB\d+|B\d+|BAR\d+)(?:\.[A-Za-z0-9_]+)*)|"
    r"[+-]?0x[0-9a-fA-F]+|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:INF|QNAN|SNAN|NAN)|"
    r"`\([^\s)]+\)|`[A-Za-z0-9_.@$+-]+|\.L[A-Za-z0-9_.$]+|\{\s*(?:\d+(?:\s*,\s*\d+)*)?\s*\}|0x[0-9a-fA-F]+)$"
)
_SASS_VALID_INDEX_SCALES = frozenset({1, 2, 4, 8, 16})
_SASS_ADDR_TERM_PAT = r"(?:R\d{1,4}(?:\.(?:64|U32|S32|X(?:1|2|4|8|16)|reuse))*|RZ(?:\.reuse)?|UR\d{1,4}(?:\.(?:64|U32|S32|X(?:1|2|4|8|16)|reuse))*|URZ(?:\.reuse)?|0x[0-9a-fA-F]+|\d+)"
_SASS_ADDR_INNER_RE = re.compile(rf"^[+-]?{_SASS_ADDR_TERM_PAT}(?:\s*[+-]\s*{_SASS_ADDR_TERM_PAT})*$")
_SASS_CONST_ADDR_RE = re.compile(rf"^c\[0x[0-9a-fA-F]+\]\[([^\[\]]+)\]$")
_SASS_DESC_PREFIX_PAT = (
    rf"^desc\[(?:UR\d{{1,4}}|R\d{{1,4}}|URZ|RZ|c\[0x[0-9a-fA-F]+\]\[[+-]?{_SASS_ADDR_TERM_PAT}(?:\s*[+-]\s*{_SASS_ADDR_TERM_PAT})*\])"
    r"(?:\.(?:64|U32|S32|reuse))*\]"
)
_SASS_BARE_TMA_DESC_RE = re.compile(rf"{_SASS_DESC_PREFIX_PAT}$")
_SASS_DESC_MEM_ADDR_RE = re.compile(rf"{_SASS_DESC_PREFIX_PAT}\[([^\[\]]+)\]$")
_SASS_ZERO_OP_ROOTS = frozenset({"EXIT", "RET", "NOP", "YIELD", "KILL", "BPT", "MEMBAR", "ERRBAR", "CGAERRBAR"})
_SASS_OPT_ZERO_OP_ROOTS = frozenset(
    {"BAR", "BSYNC", "WARPSYNC", "DEPBAR", "LDGDEPBAR", "FENCE", "SYNCS", "LDSYNC", "ARRIVES", "WAIT", "UTCBAR", "WARPGROUP"}
)
_SASS_MEM_LOAD_ROOTS = frozenset({"LDG", "LDS", "LDL", "LDSM", "LD", "LDC", "LDCU", "ULDC", "LDSU", "LDMATRIX"})
_SASS_MEM_STORE_ROOTS = frozenset({"STG", "STS", "STL", "STSM", "ST", "STASYNC", "STMATRIX"})
_SASS_MEM_ASYNC_ROOTS = frozenset({"LDGSTS", "STGSTS"})
_SASS_MEM_ATOMIC_ROOTS = frozenset({"ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS", "REDAS"})
_SASS_TMA_DATA_ROOTS = frozenset({"UTMALDG", "UTMASTG", "UTMACP"})

_KNOWN_SASS_ROOTS = frozenset(
    {
        "LDG", "STG", "LDL", "STL", "LDS", "STS", "LDSU", "LDSM", "STSM", "LDMATRIX", "STMATRIX",
        "LDGSTS", "STGSTS", "STASYNC", "LDC", "LDCU", "ULDC", "LD", "ST",
        "UTMALDG", "UTMASTG", "UTMACP", "UTMACCTL", "UTMAPF", "UTCOMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCHMMA", "UTCSHIFT", "UTCBAR",
        "HMMA", "HGMMA", "IGMMA", "IMMA", "DMMA", "BMMA", "QMMA", "QGMMA", "GMMA", "WGMMA", "OMMA",
        "FFMA", "FFMA32I", "FADD", "FADD32I", "FMUL", "FMUL32I", "FSETP", "FSET", "FSEL", "FMNMX", "FCMP", "FCHK",
        "F2F", "F2FP", "F2I", "F2IP", "I2F", "I2FP", "I2I", "I2IP", "FRND", "HSET", "HSETP",
        "HFMA2", "HFMA2_MMA", "HADD2", "HMUL2", "HSETP2", "HSET2", "HMNMX2", "DFMA", "DADD", "DMUL", "DSETP", "DMNMX",
        "IMAD", "IMAD32I", "IADD", "IADD3", "IADD32I", "IMUL", "ISETP", "ISET", "IMNMX", "ICMP", "IABS", "IDP", "IDP4A", "ISCADD",
        "LEA", "LOP", "LOP3", "LOP32I", "SHF", "SHL", "SHR", "SHFL", "PRMT", "MOV", "MOV32I", "MOVM", "SEL", "CS2R", "S2R", "B2R",
        "MUFU", "BAR", "BSYNC", "BSSY", "WARPSYNC", "DEPBAR", "LDGDEPBAR", "MEMBAR", "ERRBAR", "CGAERRBAR", "FENCE", "SYNCS", "LDSYNC", "ARRIVES", "WAIT",
        "BRA", "BRX", "EXIT", "RET", "CALL", "CAL", "JMP", "JMX", "BREAK", "KILL", "NOP", "YIELD", "NANOSLEEP",
        "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS", "REDAS", "REDUX", "CREDUCE", "VOTE", "VOTEU", "ELECT", "MATCH",
        "PLOP3", "UPLOP3", "P2R", "R2P", "R2UR", "S2UR", "BFE", "BFI", "FLO", "POPC", "BREV", "SGXT", "CCTL", "CCTLL", "CCTLT",
        "UIADD3", "UIMAD", "UMOV", "USEL", "ULEA", "ULOP3", "USHF", "UP2UR", "UR2UP", "UISET", "UISETP", "UFLO",
        "UPOPC", "UBREV", "UBFE", "UBFI", "USGX", "UICMP", "UIABS", "UMNMX", "UFADD", "UFMUL", "UFFMA",
        "TEX", "TLD", "TLD4", "TXD", "TXQ", "SULD", "SUST", "SUATOM", "VIADD", "VABSDIFF", "VSHL", "VSHR", "VMAD", "VMNMX",
        "BMOV", "BPT", "SETCTAID", "SETMAXREG", "SETLMEMBASE", "GETLMEMBASE", "AL2P", "IPA", "OUT", "ISBERD", "WARPGROUP", "QSPC",
    }
)
_MMA_ROOTS = frozenset({"HMMA", "HGMMA", "IGMMA", "IMMA", "DMMA", "BMMA", "QMMA", "QGMMA", "GMMA", "WGMMA", "OMMA", "UTCOMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCHMMA"})
_WARP_MMA_ROOTS = frozenset({"HMMA", "IMMA", "DMMA", "BMMA", "QMMA", "OMMA"})
_ASYNC_DESC_MMA_ROOTS = _MMA_ROOTS - _WARP_MMA_ROOTS
_TMA_CTRL_ROOTS = frozenset({"UTMACCTL", "UTMAPF", "UTCBAR"})
_KNOWN_DEFAULT_32B_MODS = frozenset(
    {
        "E", "SYS", "CTA", "GPU", "CONSTANT", "STRONG", "WEAK", "RELAXED",
        "EF", "LU", "CV", "CI", "CS", "CA", "CG", "ZC", "PRIVATE", "NA", "NOINC",
        "U", "L1NOALLOCATE", "LTC32B", "LTC64B", "LTC128B", "LTC256B", "BYPASS", "ZFILL", "NOL1",
    }
)


_SASS_LTC_SIZE_MODS = frozenset({"LTC32B", "LTC64B", "LTC128B", "LTC256B"})
_SASS_CACHE_POLICY_MODS = frozenset({"EF", "LU", "CV", "CI", "CS", "CA", "CG", "NA", "BYPASS", "NOL1"})


def _sass_vec_width_bytes(opcode: str) -> tuple[int | None, str]:
    """Return `(bytes_or_none, width_kind)` scanning ALL modifiers and flagging conflicting widths, ordering, scopes, cache policies, or cache-line hints cleanly as `'conflict'` vs harmless `'unknown'` (kills R15-R18 P1-12!)."""
    parts = opcode.split(".")
    widths_found: list[int] = []
    mem_orders = 0
    scopes = 0
    ltc_sizes = 0
    cache_pols = 0
    unknown_mod = False
    for tok in parts[1:]:
        if tok in ("256", "B256"):
            widths_found.append(32)
        elif tok in ("128", "B128"):
            widths_found.append(16)
        elif tok in ("64", "B64"):
            widths_found.append(8)
        elif tok in ("U16", "S16", "16", "B16"):
            widths_found.append(2)
        elif tok in ("U8", "S8", "8", "B8"):
            widths_found.append(1)
        elif tok in ("32", "B32", "U32", "S32"):
            widths_found.append(4)
        elif tok in ("STRONG", "WEAK", "RELAXED"):
            mem_orders += 1
        elif tok in ("CTA", "CLUSTER", "GPU", "SYS"):
            scopes += 1
        elif tok in _SASS_LTC_SIZE_MODS:
            ltc_sizes += 1
        elif tok in _SASS_CACHE_POLICY_MODS:
            cache_pols += 1
        elif tok not in _KNOWN_DEFAULT_32B_MODS:
            unknown_mod = True
    if (
        len(widths_found) > 1
        or mem_orders > 1
        or scopes > 1
        or ltc_sizes > 1
        or cache_pols > 1
        or len(parts[1:]) != len(set(parts[1:]))
    ):
        return None, "conflict"
    if len(widths_found) == 1:
        return (None, "unknown") if unknown_mod else (widths_found[0], "explicit")
    if unknown_mod:
        return None, "unknown"
    return 4, "default_32b"


def _sass_ldgsts_width_bytes(opcode: str) -> tuple[int | None, str]:
    """Parse `LDGSTS` per-thread transfer width (4, 8, or 16 bytes; distinguishes conflict vs unknown modifier; kills R9 P1-12, R15 P1-08, R16 P0-06 & R17 P0-04!)."""
    parts = opcode.split(".")
    widths_found: list[int] = []
    mem_orders = 0
    scopes = 0
    ltc_sizes = 0
    cache_pols = 0
    unknown_mod = False
    for tok in parts[1:]:
        if tok in ("128", "B128"):
            widths_found.append(16)
        elif tok in ("64", "B64"):
            widths_found.append(8)
        elif tok in ("32", "B32"):
            widths_found.append(4)
        elif tok in ("STRONG", "WEAK", "RELAXED"):
            mem_orders += 1
        elif tok in ("CTA", "CLUSTER", "GPU", "SYS"):
            scopes += 1
        elif tok in _SASS_LTC_SIZE_MODS:
            ltc_sizes += 1
        elif tok in _SASS_CACHE_POLICY_MODS:
            cache_pols += 1
        elif tok not in _KNOWN_DEFAULT_32B_MODS:
            unknown_mod = True
    if (
        len(widths_found) > 1
        or mem_orders > 1
        or scopes > 1
        or ltc_sizes > 1
        or cache_pols > 1
        or len(parts[1:]) != len(set(parts[1:]))
    ):
        return None, "conflict"
    if unknown_mod:
        return None, "unknown_mod"
    if len(widths_found) == 1:
        return widths_found[0], "explicit"
    return 4, "default_32b"


def _sass_declared_width_bytes_for_bounds(opcode: str) -> int | None:
    """Extract max declared numeric width (bytes) for register-span bounds checking even with unknown modifiers (kills R8 P1-02!)."""
    widths: list[int] = []
    for tok in opcode.split(".")[1:]:
        if tok in ("256", "B256"):
            widths.append(32)
        elif tok in ("128", "B128"):
            widths.append(16)
        elif tok in ("64", "B64"):
            widths.append(8)
        elif tok in ("32", "B32", "U32", "S32"):
            widths.append(4)
    return max(widths) if widths else None


_SASS_TMA_ALLOWED_MODS = frozenset(
    {
        "1D", "2D", "3D", "4D", "5D",
        "E", "MULTICAST", "CLUSTER", "CTA", "GPU", "SYS", "STRONG", "RELAXED", "WEAK",
        "IM2COL", "IM2COL_W", "IM2COL_W_128", "IM2COL_C", "GATHER4", "SCATTER4",
        "TENSOR", "SHARED", "GLOBAL", "SYNC", "ASYNC", "TMA", "NOINC", "DESC",
        "G2S", "S2G", "S2S", "L1", "L2", "EF", "LU", "CV", "CI", "CS", "CA", "CG", "NA",
        "EVICT_FIRST", "EVICT_LAST", "EVICT_NORMAL", "EVICT_UNCHANGED",
        "L2_64B", "L2_128B", "L2_256B", "LTC32B", "LTC64B", "LTC128B", "LTC256B",
        "ZERO_FILL", "ZFILL", "RED", "ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR",
        "U32", "S32", "U64", "S64", "F16", "BF16", "F32", "F64", "B32", "B64", "B128", "32", "64", "128",
    }
)
_SASS_MIN_OP_COUNTS: dict[str, int] = {
    "MOV": 2, "MOV32I": 2, "UMOV": 2, "BMOV": 2, "MOVM": 2,
    "S2R": 2, "CS2R": 2, "S2UR": 2, "R2UR": 2, "P2R": 2, "R2P": 2, "UP2UR": 2, "UR2UP": 2,
    "MUFU": 2, "IABS": 2, "UIABS": 2, "POPC": 2, "UPOPC": 2, "BREV": 2, "UBREV": 2,
    "FLO": 2, "UFLO": 2, "SGXT": 2, "USGX": 2, "AL2P": 2, "IPA": 2,
    "F2F": 2, "F2FP": 2, "F2I": 2, "F2IP": 2, "I2F": 2, "I2FP": 2, "I2I": 2, "I2IP": 2, "FRND": 2,
    "FADD": 3, "FADD32I": 3, "FMUL": 3, "FMUL32I": 3, "FFMA": 3, "FFMA32I": 3,
    "HADD2": 3, "HMUL2": 3, "HFMA2": 3, "HFMA2_MMA": 3, "DADD": 3, "DMUL": 3, "DFMA": 3,
    "IADD": 3, "IADD3": 3, "IADD32I": 3, "IMUL": 3, "IMAD": 3, "IMAD32I": 3,
    "UIADD3": 3, "UIMAD": 3, "UFADD": 3, "UFMUL": 3, "UFFMA": 3,
    "SHL": 3, "SHR": 3, "SHF": 3, "USHF": 3, "LEA": 3, "ULEA": 3,
    "LOP": 3, "LOP3": 3, "LOP32I": 3, "ULOP3": 3, "SEL": 3, "USEL": 3, "FSEL": 3,
    "FMNMX": 3, "IMNMX": 3, "UMNMX": 3, "HMNMX2": 3, "DMNMX": 3,
    "FSETP": 3, "FSET": 3, "ISETP": 3, "ISET": 3, "DSETP": 3, "HSETP": 3, "HSET": 3,
    "HSETP2": 3, "HSET2": 3, "UISET": 3, "UISETP": 3, "PLOP3": 3, "UPLOP3": 3,
    "PRMT": 3, "BFE": 3, "BFI": 3, "UBFE": 3, "UBFI": 3, "ISCADD": 3, "IDP": 3, "IDP4A": 3, "SHFL": 3,
    "HMMA": 3, "HGMMA": 3, "IGMMA": 3, "IMMA": 3, "DMMA": 3, "BMMA": 3,
    "QMMA": 3, "QGMMA": 3, "GMMA": 3, "WGMMA": 3, "OMMA": 3,
    "UTCOMMA": 3, "UTCQMMA": 3, "UTCIMMA": 3, "UTCMMA": 3, "UTCHMMA": 3,
}


def _sass_ldsm_reg_multiplicity(opcode: str) -> int:
    """Return register count per thread for `LDSM`/`STSM`/`LDMATRIX`/`STMATRIX`; rejects duplicate, conflicting, or unknown numeric multiplicities."""
    parts = opcode.split(".")
    found: list[int] = []
    seen_m_shape = False
    for tok in parts[1:]:
        if tok.startswith("M") and len(tok) >= 2 and tok[1].isdigit():
            seen_m_shape = True
            continue
        if tok == "X4" or (tok == "4" and seen_m_shape):
            found.append(4)
        elif tok == "X2" or (tok == "2" and seen_m_shape):
            found.append(2)
        elif tok == "X1" or (tok == "1" and seen_m_shape):
            found.append(1)
        elif re.fullmatch(r"X\d+", tok) or (tok.isdigit() and (seen_m_shape or tok != "16")):
            return -1
    if len(found) > 1:
        return -1
    return found[0] if found else 1


def _brackets_balanced_and_nonempty(text: str) -> bool:
    depth = 0
    cur_inner_len = 0
    for ch in text:
        if ch == "[":
            if depth == 0:
                cur_inner_len = 0
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return False
            if depth == 0 and cur_inner_len == 0:
                return False
        elif depth > 0 and not ch.isspace():
            cur_inner_len += 1
    return depth == 0


def _split_sass_operands(operands: str) -> list[str]:
    """Split comma-separated SASS operands respecting `[...]` and `{...}` delimiters; PRESERVES empty segments for strict rejection (kills R6 P0-03 & R10 P2-07!)."""
    if not operands.strip():
        return []
    out: list[str] = []
    buf: list[str] = []
    sq_depth = 0
    brace_depth = 0
    for ch in operands:
        if ch == "[":
            sq_depth += 1
        elif ch == "]":
            sq_depth = max(0, sq_depth - 1)
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "," and sq_depth == 0 and brace_depth == 0:
            out.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    out.append("".join(buf).strip())
    return out


def _strip_sass_multiline_comments(text: str) -> tuple[list[str], bool]:
    """Stateful multiline `/* ... */` comment stripper preserving `/*hexaddr*/` prefixes and reporting unclosed block comments at EOF (kills R6 P1-05 & R10 P1-11!)."""
    out_lines: list[str] = []
    in_block_comment = False
    for raw_line in text.splitlines():
        if in_block_comment:
            end_idx = raw_line.find("*/")
            if end_idx < 0:
                out_lines.append("")
                continue
            in_block_comment = False
            rest = raw_line[end_idx + 2 :]
        else:
            rest = raw_line
        # Preserve leading `/*0000*/` hex address prefix before stripping remaining block comments
        prefix = ""
        if not in_block_comment:
            m_addr = _SASS_ADDR_PREFIX_RE.match(rest)
            if m_addr:
                prefix = m_addr.group(0)
                rest = rest[m_addr.end() :]
        # Strip inline/opening `/* ... */` comments on `rest`, ignoring `/*` inside `//` line comments
        buf: list[str] = [prefix]
        i = 0
        n = len(rest)
        while i < n:
            if not in_block_comment and rest[i : i + 2] == "//":
                # Keep `//--- .text.foo` headers intact; strip other `//` comments later in `_iter_sass_statements`
                buf.append(rest[i:])
                break
            if not in_block_comment and rest[i : i + 2] == "/*":
                close_i = rest.find("*/", i + 2)
                if close_i < 0:
                    in_block_comment = True
                    break
                i = close_i + 2
                buf.append(" ")
                continue
            buf.append(rest[i])
            i += 1
        out_lines.append("".join(buf))
    return out_lines, in_block_comment


def _sass_valid_register_indices(root: str, opcode: str, op_list: list[str]) -> bool:
    """Reject out-of-range physical registers (`R>=255`, `UR>=63`, or overflowing vector/64-bit register spans)."""
    is_matrix_mem = root in ("LDSM", "STSM", "LDMATRIX", "STMATRIX")
    is_vec_load = root in ("LDG", "LDS", "LDL", "LD", "LDC", "LDCU", "ULDC", "LDSU", "LDSM", "LDMATRIX")
    is_vec_store = root in ("STG", "STS", "STL", "ST", "STASYNC", "STSM", "STMATRIX")
    vec_regs = 1
    if is_matrix_mem:
        vec_regs = _sass_ldsm_reg_multiplicity(opcode)
        if vec_regs < 1:
            return False
    elif is_vec_load or is_vec_store:
        wb_d = _sass_declared_width_bytes_for_bounds(opcode)
        if wb_d is not None and wb_d > 4:
            vec_regs = wb_d // 4
    first_non_bracket_idx = next(
        (idx_o for idx_o, ot in enumerate(op_list) if "[" not in ot and not _SASS_PRED_REG_RE.match(ot.strip())),
        None,
    )
    first_store_data_idx = next((idx_o for idx_o, ot in enumerate(op_list) if idx_o >= 1 and "[" not in ot), None)
    for op_idx, op_tok in enumerate(op_list):
        if re.search(r"(?<![A-Za-z0-9_.])U?R\d{5,}\b", op_tok):
            return False
        is_bracketed = "[" in op_tok
        is_vec_data_op = (not is_bracketed) and (
            (is_vec_load and op_idx == first_non_bracket_idx)
            or (is_vec_store and op_idx == first_store_data_idx)
        )
        for rm in _SASS_REG_RE.finditer(op_tok):
            idx_r = int(rm.group(1))
            has_64 = "64" in (rm.group(2) or "").split(".")
            if idx_r >= 255:
                return False
            if is_vec_data_op and (idx_r + vec_regs - 1) >= 255:
                return False
            if is_bracketed and has_64 and (idx_r + 1) >= 255:
                return False
        for um in _SASS_UREG_RE.finditer(op_tok):
            idx_ur = int(um.group(1))
            has_ur_64 = "64" in (um.group(2) or "").split(".")
            if idx_ur >= 63:
                return False
            if is_vec_data_op and (idx_ur + vec_regs - 1) >= 63:
                return False
            if is_bracketed and has_ur_64 and (idx_ur + 1) >= 63:
                return False
    return True


def _iter_sass_statements(line: str) -> list[tuple[str, bool, bool]]:
    """Split a cuobjdump/nvdisasm line (including dual-issue `{ A ; B ; }`) into `(statement, has_addr_prefix, terminated)`."""
    clean = re.sub(r"//.*$", "", line).strip()
    if not clean:
        return []
    has_addr_prefix = bool(_SASS_ADDR_PREFIX_RE.match(clean))
    clean = _SASS_ADDR_PREFIX_RE.sub("", clean)
    clean = re.sub(r"/\*.*?\*/", "", clean).strip()
    if not clean:
        return []
    if clean.startswith("{"):
        clean = clean[1:].strip()
    if clean.endswith("}"):
        clean = clean[:-1].strip()
    if not clean:
        return []
    if ";" in clean:
        parts = clean.split(";")
        out_s: list[tuple[str, bool, bool]] = []
        first_emitted = False
        for p in parts[:-1]:
            ps = p.strip()
            if ps:
                # ONLY the first statement on a line owns its leading `/*addr*/` prefix (kills R9 P0-08 & P2-09!)
                stmt_has_addr = has_addr_prefix and (not first_emitted)
                first_emitted = True
                out_s.append((ps, stmt_has_addr, True))
        # Trailing text after `;` NEVER inherits the line's leading `/*addr*/` prefix and is strictly UNTERMINATED!
        tail = parts[-1].strip()
        if tail:
            out_s.append((tail, False, False))
        return out_s
    if has_addr_prefix:
        # Address-prefixed line without terminating `;` is truncated/unterminated (kills R10 P0-06!)
        return [(clean, True, False)]
    return []


_SASS_ADDR_MOD_REG_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)((?:\.[A-Za-z0-9_]+)+)"
)


def _has_valid_addr_modifiers(expr: str) -> bool:
    """Reject mutually exclusive, duplicate, or invalid-scale register address modifiers (`.64.U32`, `.X0`, `.reuse.reuse`)."""
    for m in _SASS_ADDR_MOD_REG_RE.finditer(expr):
        mods = [p for p in m.group(1).split(".") if p]
        if len(set(mods)) != len(mods):
            return False
        if sum(1 for p in mods if p in ("64", "U32", "S32")) > 1:
            return False
        x_mods = [p for p in mods if p.startswith("X") and p[1:].isdigit()]
        if len(x_mods) > 1 or any(int(xm[1:]) not in _SASS_VALID_INDEX_SCALES for xm in x_mods):
            return False
    return True


def _is_valid_bare_tma_desc(op_tok: str) -> bool:
    """Validate standalone bare descriptor token (`desc[UR4]`, `desc[c[0x0][0x160]]`) WITHOUT a memory address bracket."""
    t = op_tok.strip()
    return bool(_SASS_BARE_TMA_DESC_RE.match(t) and _has_valid_addr_modifiers(t))


def _is_valid_desc_mem_addr(op_tok: str) -> bool:
    """Validate descriptor-addressed memory operand REQUIRING non-empty second `[addr]` bracket (`desc[UR4][R2.64]`; kills R12 P0-04, P0-05 & R13 P0-09!)."""
    t = op_tok.strip()
    m = _SASS_DESC_MEM_ADDR_RE.match(t)
    if not m:
        return False
    i2 = m.group(1).strip()
    return bool(i2 and _SASS_ADDR_INNER_RE.match(i2) and _SASS_REG_OR_IMM_RE.search(i2) and _has_valid_addr_modifiers(t))


def _is_valid_tma_desc(op_tok: str) -> bool:
    """Validate Hopper/Blackwell TMA descriptor syntax (either bare `desc[UR4]` or descriptor-addressed `desc[UR4][R2.64]`)."""
    return _is_valid_bare_tma_desc(op_tok) or _is_valid_desc_mem_addr(op_tok)


def _has_valid_const_addr(op_tok: str) -> bool:
    t = op_tok.strip()
    mc = _SASS_CONST_ADDR_RE.match(t)
    if not mc:
        return False
    inner_c = mc.group(1).strip()
    return bool(inner_c and _SASS_ADDR_INNER_RE.match(inner_c) and _has_valid_addr_modifiers(inner_c))


def _has_valid_mem_bracket_addr(op_tok: str) -> bool:
    """Validate non-constant GMEM/SMEM/LMEM bracketed address `[...]` (`.64`/`.U32`/`.S32` belong inside `[...]` and are mutually exclusive; kills R10 P0-08, R11 P2-03 & R13 P0-09!)."""
    t = op_tok.strip()
    if "[" not in t or "]" not in t or t.startswith(("c[", "desc[")):
        return False
    m = re.match(r"^\[([^\[\]]+)\](?:\.reuse)?$", t)
    if not m:
        return False
    inner = m.group(1).strip()
    return bool(inner and _SASS_ADDR_INNER_RE.match(inner) and _SASS_REG_OR_IMM_RE.search(inner) and _has_valid_addr_modifiers(inner))


_SASS_ZERO_OP_ALLOWED_MODS: dict[str, frozenset[str]] = {
    "EXIT": frozenset({"KEEPREFCOUNT"}),
    "NOP": frozenset(),
    "YIELD": frozenset(),
    "KILL": frozenset(),
    "ERRBAR": frozenset(),
    "CGAERRBAR": frozenset(),
    "BPT": frozenset({"DRAIN", "PAUSE", "TRAP", "INT"}),
    "RET": frozenset({"REL", "ABS", "NODEC"}),
    "MEMBAR": frozenset({"CTA", "GL", "SYS", "GPU", "SC", "ACQ", "REL", "STRONG", "MMIO", "VC", "ALL", "CONSTANT"}),
}


def _has_valid_bracket_addr(op_tok: str) -> bool:
    return _has_valid_mem_bracket_addr(op_tok) or _has_valid_const_addr(op_tok)


def _is_valid_generic_sass_op(tok: str) -> bool:
    t = tok.strip()
    if not t:
        return False
    if _has_valid_mem_bracket_addr(t) or _has_valid_const_addr(t) or _is_valid_tma_desc(t):
        return True
    if _SASS_PLAIN_REG_OR_IMM_TOK_RE.match(t):
        return True
    return False


def _is_plausible_sass_operands(root: str, opcode: str, operands: str, has_addr_prefix: bool) -> bool:
    """Validate balanced brackets, non-empty operands, physical register bounds, and address-space-aware memory/TMA operand syntax."""
    ops = operands.strip()
    if "[" in ops or "]" in ops:
        if not _brackets_balanced_and_nonempty(ops):
            return False

    # Validate empty comma segments & physical register bounds BEFORE zero-op early return (kills `MEMBAR R9999,;`)
    op_list = _split_sass_operands(ops) if ops else []
    if any(o == "" for o in op_list):
        return False
    if op_list and not _sass_valid_register_indices(root, opcode, op_list):
        return False

    if root in _SASS_ZERO_OP_ROOTS:
        # Validate opcode modifiers on zero-op roots so `EXIT.NOT_A_REAL_MODIFIER;` / `NOP.GARBAGE;` fail closed (kills R11 P1-07!)
        z_mods = opcode.split(".")[1:]
        allowed_z = _SASS_ZERO_OP_ALLOWED_MODS.get(root, frozenset())
        if any(zm not in allowed_z for zm in z_mods):
            return False
        if not ops:
            return True
        if root in ("EXIT", "NOP", "YIELD", "KILL"):
            return False
        # Require EVERY operand on optional-arg zero-op roots (e.g. MEMBAR) to match SASS operand grammar (kills R10 P1-12!)
        return bool(_SASS_SYNTAX_EVIDENCE_RE.search(ops) and all(_is_valid_generic_sass_op(o) for o in op_list))

    # Verdict-bearing memory loads strictly enforce address-space & thread-vs-uniform register separation (kills R12 P0-05 & P1-09!):
    # Constant loads (`LDC`/`LDCU`/`ULDC`) accept `c[bank][offset]`; GMEM/SMEM/LMEM loads REJECT `c[...][...]` and bare `desc[UR4]`!
    if root in _SASS_MEM_LOAD_ROOTS:
        if _sass_vec_width_bytes(opcode)[1] == "conflict":
            return False
        if len(op_list) < 2:
            return False
        idx = 0
        if _SASS_PRED_FULL_RE.match(op_list[0]):
            idx = 1
        if idx + 1 >= len(op_list):
            return False
        if root in ("ULDC", "LDCU", "LDSU"):
            if not _SASS_UNIFORM_DATA_REG_RE.match(op_list[idx]):
                return False
        else:
            if not _SASS_THREAD_DATA_REG_RE.match(op_list[idx]):
                return False
        addr_op = op_list[idx + 1]
        primary_is_desc = False
        if root in ("LDC", "LDCU", "ULDC"):
            if not _has_valid_const_addr(addr_op):
                return False
        else:
            if _has_valid_mem_bracket_addr(addr_op):
                primary_is_desc = False
            elif root == "LDG" and _is_valid_desc_mem_addr(addr_op):
                primary_is_desc = True
            else:
                return False
        tail_ops = op_list[idx + 2 :]
        # Enforce strict whole-instruction descriptor/address/predicate role uniqueness (kills R9 P0-09 & R12 P0-05!)
        if len(tail_ops) > 2:
            return False
        n_tail_pred = 0
        n_tail_desc = 0
        for tail_op in tail_ops:
            if _SASS_PRED_FULL_RE.match(tail_op):
                n_tail_pred += 1
            elif root == "LDG" and (not primary_is_desc) and _is_valid_bare_tma_desc(tail_op):
                n_tail_desc += 1
            else:
                return False
        if n_tail_pred > 1 or n_tail_desc > 1:
            return False
        return True
    if root in _SASS_MEM_STORE_ROOTS:
        if _sass_vec_width_bytes(opcode)[1] == "conflict":
            return False
        if len(op_list) < 2:
            return False
        st_primary_is_desc = False
        if _has_valid_mem_bracket_addr(op_list[0]):
            st_primary_is_desc = False
        elif root in ("STG", "STASYNC") and _is_valid_desc_mem_addr(op_list[0]):
            st_primary_is_desc = True
        else:
            return False
        if not _SASS_THREAD_STORE_REG_RE.match(op_list[1]):
            return False
        tail_st = op_list[2:]
        if len(tail_st) > 2:
            return False
        n_st_pred = 0
        n_st_desc = 0
        for tail_op in tail_st:
            if _SASS_PRED_FULL_RE.match(tail_op):
                n_st_pred += 1
            elif root in ("STG", "STASYNC") and (not st_primary_is_desc) and _is_valid_bare_tma_desc(tail_op):
                n_st_desc += 1
            else:
                return False
        if n_st_pred > 1 or n_st_desc > 1:
            return False
        return True
    if root in _SASS_MEM_ASYNC_ROOTS:
        # Reject conflicting or unknown LDGSTS/STGSTS modifiers before certifying async loads (kills R9 P1-12 & R10 P1-13!)
        _wb_ls: int | None = None
        if root in ("LDGSTS", "STGSTS"):
            _wb_ls, _wk_ls = _sass_ldgsts_width_bytes(opcode)
            if _wk_ls in ("conflict", "unknown_mod"):
                return False
        # LDGSTS/STGSTS: 2..4 operands: SMEM `[...]`, GMEM `[...]` or descriptor-addressed `desc[...][...]` (NEVER bare `desc[UR4]`!; kills R12 P0-04!)
        if len(op_list) < 2 or len(op_list) > 4:
            return False
        if not _has_valid_mem_bracket_addr(op_list[0]):
            return False
        if not (_has_valid_mem_bracket_addr(op_list[1]) or _is_valid_desc_mem_addr(op_list[1])):
            return False
        n_async_pred = 0
        n_async_size = 0
        for tail_op in op_list[2:]:
            if _SASS_PRED_FULL_RE.match(tail_op):
                n_async_pred += 1
            elif _SASS_STORE_REG_RE.match(tail_op):
                n_async_size += 1
            elif re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", tail_op):
                if len(tail_op) > 6:
                    return False
                sz_imm = int(tail_op, 16) if tail_op.lower().startswith("0x") else int(tail_op)
                if _wb_ls is not None and (sz_imm < 0 or sz_imm > _wb_ls):
                    return False
                n_async_size += 1
            else:
                return False
        if n_async_pred > 1 or n_async_size > 1:
            return False
        return True
    if root in _SASS_MEM_ATOMIC_ROOTS:
        if len(op_list) < 2:
            return False
        allow_desc_at = root in ("ATOMG", "REDG")
        return any(_has_valid_mem_bracket_addr(o) or (allow_desc_at and _is_valid_desc_mem_addr(o)) for o in op_list) and all(
            _has_valid_mem_bracket_addr(o)
            or (allow_desc_at and _is_valid_desc_mem_addr(o))
            or _has_valid_const_addr(o)
            or _is_valid_tma_desc(o)
            or bool(_SASS_PLAIN_REG_OR_IMM_TOK_RE.match(o))
            for o in op_list
        )
    if root in _SASS_TMA_DATA_ROOTS:
        # Validate TMA opcode modifiers against allowlist and reject conflicting dimension/direction/eviction/prefetch tags (kills R10 P0-07 & R13 P0-10!)
        tma_mods = opcode.split(".")[1:]
        if any(m not in _SASS_TMA_ALLOWED_MODS for m in tma_mods):
            return False
        if len(set(tma_mods)) != len(tma_mods):
            return False
        if sum(1 for m in tma_mods if m in ("1D", "2D", "3D", "4D", "5D")) > 1:
            return False
        dir_mods = [m for m in tma_mods if m in ("G2S", "S2G", "S2S")]
        if len(dir_mods) > 1:
            return False
        if root == "UTMALDG" and any(m in ("S2G", "S2S") for m in dir_mods):
            return False
        if root == "UTMASTG" and any(m in ("G2S", "S2S") for m in dir_mods):
            return False
        if sum(1 for m in tma_mods if m in ("EVICT_FIRST", "EVICT_LAST", "EVICT_NORMAL", "EVICT_UNCHANGED")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("L2_64B", "L2_128B", "L2_256B")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("LTC32B", "LTC64B", "LTC128B", "LTC256B")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("SYNC", "ASYNC")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("U32", "S32", "U64", "S64", "F16", "BF16", "F32", "F64", "B32", "B64", "B128", "32", "64", "128")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("EF", "LU", "CV", "CI", "CS", "CA", "CG", "NA", "EVICT_FIRST", "EVICT_LAST", "EVICT_NORMAL", "EVICT_UNCHANGED")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("CTA", "CLUSTER", "GPU", "SYS")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("STRONG", "RELAXED", "WEAK")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("L1", "L2")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR")) > 1:
            return False
        if len(op_list) < 2 or len(op_list) > 6:
            return False
        # Enforce strict positional TMA operand signatures (reject arbitrary predicates like `P0, P1, P2, P3, desc[...], [...]`; kills R9 P1-13!)
        n_preds = sum(1 for o in op_list if _SASS_PRED_FULL_RE.match(o))
        if n_preds > 1:
            return False
        # Optional single predicate may appear only at index 0 (guard) or last index (trailing predicate)
        if n_preds == 1 and not (_SASS_PRED_FULL_RE.match(op_list[0]) or _SASS_PRED_FULL_RE.match(op_list[-1])):
            return False
        core_ops = [o for o in op_list if not _SASS_PRED_FULL_RE.match(o)]
        if len(core_ops) < 2:
            return False
        n_tma_descs = sum(1 for o in core_ops if _is_valid_tma_desc(o))
        n_mem_addrs = sum(1 for o in core_ops if _has_valid_mem_bracket_addr(o))
        if root in ("UTMALDG", "UTMASTG"):
            if not (n_tma_descs == 1 and 1 <= n_mem_addrs <= 2):
                return False
            # First two core operands must establish the `[smem]` / `desc[...]` pair
            c0, c1 = core_ops[0], core_ops[1]
            if not (
                (_has_valid_mem_bracket_addr(c0) and _is_valid_tma_desc(c1))
                or (_is_valid_tma_desc(c0) and _has_valid_mem_bracket_addr(c1))
            ):
                return False
        else:  # UTMACP bulk 1D copy requires (1 desc + 1..2 mem addrs) OR (0 desc + 2..3 non-constant mem addrs)
            if not ((n_tma_descs == 1 and 1 <= n_mem_addrs <= 2) or (n_tma_descs == 0 and 2 <= n_mem_addrs <= 3)):
                return False
            c0, c1 = core_ops[0], core_ops[1]
            if not (
                (_has_valid_mem_bracket_addr(c0) or _is_valid_tma_desc(c0))
                and (_has_valid_mem_bracket_addr(c1) or _is_valid_tma_desc(c1))
            ):
                return False
        return all(
            _has_valid_mem_bracket_addr(o)
            or _is_valid_tma_desc(o)
            or bool(_SASS_STORE_REG_RE.match(o))
            or bool(re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", o))
            for o in core_ops
        )

    if root in _MMA_ROOTS:
        # Dedicated Tensor Core MMA operand-role & arity grammar separating warp-level HMMA/IMMA/DMMA vs async descriptor WGMMA/GMMA/UTCMMA (kills R11 P1-08 & R12 P1-08!)
        if root in _WARP_MMA_ROOTS:
            is_sparse_mma = "SP" in opcode.split(".")[1:]
            if is_sparse_mma:
                if not (4 <= len(op_list) <= 6):
                    return False
            else:
                if len(op_list) != 4:
                    return False
            # Dest `op_list[0]` must be thread register; A, B, and accumulator C (`op_list[1..3]`) must be thread registers (NEVER hex immediate!)
            if not _SASS_THREAD_DATA_REG_RE.match(op_list[0]):
                return False
            if not all(_SASS_THREAD_STORE_REG_RE.match(o) for o in op_list[1:4]):
                return False
            # Optional sparse metadata register / selector immediate
            return all(
                bool(_SASS_THREAD_STORE_REG_RE.match(o)) or bool(re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", o))
                for o in op_list[4:]
            )
        # Async / descriptor Tensor Core MMA (`WGMMA`, `GMMA`, `HGMMA`, `UTCMMA`, etc.): strict operand roles & predicate cap (kills R13 P1-09!)
        if not (3 <= len(op_list) <= 6):
            return False
        def _is_async_mma_reg_or_desc(tok: str) -> bool:
            return bool(_SASS_STORE_REG_RE.match(tok) or _is_valid_tma_desc(tok))
        def _is_async_mma_desc_or_ureg(tok: str) -> bool:
            return bool(_is_valid_tma_desc(tok) or _SASS_UNIFORM_DATA_REG_RE.match(tok.split(".", 1)[0]))
        if root.startswith("UTC"):
            # Blackwell TCGen05: dest is tmem address bracket or data reg; inputs require at least one descriptor/UR and at most 1 predicate
            if not (_SASS_DATA_REG_RE.match(op_list[0]) or _has_valid_mem_bracket_addr(op_list[0])):
                return False
            if not any(_is_async_mma_desc_or_ureg(o) for o in op_list[1:]):
                return False
            n_mma_preds = sum(1 for o in op_list[1:] if _SASS_PRED_FULL_RE.match(o))
            if n_mma_preds > 1:
                return False
            return all(
                _is_async_mma_reg_or_desc(o)
                or _has_valid_mem_bracket_addr(o)
                or bool(_SASS_PRED_FULL_RE.match(o))
                or bool(re.match(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$", o))
                for o in op_list[1:]
            )
        # Hopper warpgroup MMA (`HGMMA`, `IGMMA`, `QGMMA`, `GMMA`, `WGMMA`): thread reg accumulator + register/descriptor inputs (NO plain `[R0]` brackets!)
        if not _SASS_THREAD_DATA_REG_RE.match(op_list[0]):
            return False
        if not (_is_async_mma_reg_or_desc(op_list[1]) and _is_async_mma_reg_or_desc(op_list[2])):
            return False
        if not any(_is_async_mma_desc_or_ureg(o) for o in op_list[1:]):
            return False
        n_mma_preds = sum(1 for o in op_list[3:] if _SASS_PRED_FULL_RE.match(o))
        if n_mma_preds > 1:
            return False
        return all(
            _is_async_mma_reg_or_desc(o)
            or bool(_SASS_PRED_FULL_RE.match(o))
            or bool(re.match(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$", o))
            for o in op_list[3:]
        )

    if not ops:
        return bool(has_addr_prefix and root in _SASS_OPT_ZERO_OP_ROOTS)

    # Require minimum operand arity and valid SASS operand grammar for generic instructions (kills R9 P1-15 & R10 P1-12!)
    min_ops_req = _SASS_MIN_OP_COUNTS.get(root, 1)
    if len(op_list) < min_ops_req:
        return False
    if _SASS_SYNTAX_EVIDENCE_RE.search(ops):
        return all(_is_valid_generic_sass_op(o) for o in op_list)
    if root in ("BRA", "BRX", "CALL", "CAL", "JMP", "JMX", "BSSY", "BAR", "WAIT", "WARPSYNC", "BSYNC", "SYNCS"):
        if re.match(r"^[`]?[A-Za-z0-9_.@$+-]+(?:\s*,\s*[A-Za-z0-9_.@$+-]+)*$", ops):
            return has_addr_prefix or ("," in ops) or ops.startswith((".L", "0x", "`")) or ops.isdigit()
    return False


def parse_sass_dump(
    sass_source: str | Path,
    *,
    device: GPU | str | None = None,
) -> dict[str, Any]:
    """Parse `cuobjdump --dump-sass` / `nvdisasm` output into COMPILED instruction & local-memory facts."""
    text, src_path = _load_text_source(sass_source, "SASS dump")
    if isinstance(device, str):
        dev_obj, _ = parse_device_spec(device)
    else:
        dev_obj = device

    kernels: list[dict[str, Any]] = []
    cur_name: str | None = None
    enclosing_arch: str | None = None
    enclosing_arch_conflict = False
    cur_fn_arch: str | None = None
    cur_fn_arch_conflict = False
    cur_has_header = False
    cur_hdr_kind: str | None = None
    in_unnamed_section = False
    empty_hdr_quarantined_statements = 0
    anon_preamble_quarantined_statements = 0
    anon_rejected_statements = 0
    anon_rejected_ldg_statements = 0
    anon_rejected_unclassified_statements = 0
    anon_unknown_opcode_count = 0
    anon_accepted_no_ctx_statements = 0
    cur_lines: list[str] = []
    detected_arches: list[str] = []
    parse_warnings: list[str] = []

    def _note_arch(a_str: str) -> None:
        nonlocal enclosing_arch, enclosing_arch_conflict, cur_fn_arch, cur_fn_arch_conflict
        a_low = a_str.lower()
        enclosing_arch = a_low
        enclosing_arch_conflict = False
        cur_fn_arch = a_low
        cur_fn_arch_conflict = False
        if a_low not in detected_arches:
            detected_arches.append(a_low)

    def _flush(*, truncated_by_unclosed_comment: bool = False) -> None:
        nonlocal anon_preamble_quarantined_statements, anon_rejected_statements, anon_rejected_ldg_statements, anon_rejected_unclassified_statements, anon_unknown_opcode_count, anon_accepted_no_ctx_statements
        if cur_name is None and not cur_lines:
            return
        name = cur_name or "<anonymous_sass>"
        counts: dict[str, int] = {
            "total_instructions": 0,
            "candidate_statements": 0,
            "rejected_statements": 0,
            "rejected_unclassified_statements": 0,
            "rejected_other_known_statements": 0,
            "rejected_ldg_statements": 0,
            "rejected_stg_statements": 0,
            "rejected_ldgsts_statements": 0,
            "rejected_stgsts_statements": 0,
            "rejected_tma_load_statements": 0,
            "rejected_local_mem_statements": 0,
            "unknown_opcode_count": 0,
            "ldg_total": 0,
            "ldg_256b": 0,
            "ldg_128b": 0,
            "ldg_64b": 0,
            "ldg_32b_or_smaller": 0,
            "ldg_unknown_width": 0,
            "stg_total": 0,
            "stg_256b": 0,
            "stg_128b": 0,
            "stg_64b": 0,
            "stg_32b_or_smaller": 0,
            "stg_unknown_width": 0,
            "ldgsts_async": 0,
            "ldgsts_128b": 0,
            "ldgsts_64b": 0,
            "ldgsts_32b": 0,
            "ldgsts_unknown_width": 0,
            "stgsts_async": 0,
            "tma_loads": 0,
            "tma_stores": 0,
            "tma_copies": 0,
            "tma_data_ops": 0,
            "tma_control_ops": 0,
            "ldl_local_loads": 0,
            "stl_local_stores": 0,
            "lds_shared": 0,
            "sts_shared": 0,
            "ldsm_stsm": 0,
            "tensor_core_mma": 0,
            "sfu_mufu": 0,
            "cta_barriers": 0,
            "cluster_or_async_syncs": 0,
            "warp_syncs": 0,
            "branch_reconverge_syncs": 0,
            "dep_barriers": 0,
            "mem_fences": 0,
            "warp_shuffles": 0,
            "warp_redux": 0,
            "memory_atomics_and_reds": 0,
        }
        max_r = -1
        max_ur = -1
        mma_families: set[str] = set()
        unknown_roots: set[str] = set()
        saw_disasm_evidence = bool(cur_has_header)

        def _is_unterminated_sass_candidate(raw_ln: str) -> str | None:
            rem = re.sub(r"//.*$", "", raw_ln).strip()
            rem = _SASS_ADDR_PREFIX_RE.sub("", rem).strip()
            rem = rem.lstrip("{").rstrip("}").strip()
            if (
                not rem
                or rem.startswith(".")
                or rem.endswith(":")
                or re.match(r"^[-=.*]+$", rem)
                or re.match(r"^[a-z][a-z0-9_ ]*\s*=", rem)
            ):
                return None
            return rem

        for ln in cur_lines:
            stmts_ln = _iter_sass_statements(ln)
            if not stmts_ln:
                rem_ln = _is_unterminated_sass_candidate(ln)
                if rem_ln is not None:
                    m_tr = _SASS_INST_RE.match(rem_ln)
                    tr_root = m_tr.group(1).upper().split(".", 1)[0] if m_tr else ""
                    # Count unterminated instruction lines in BOTH named functions AND anonymous dumps when line matches a known SASS root! (Kills R7 P0-02 & R11 P2-04!)
                    if cur_has_header or (tr_root in _KNOWN_SASS_ROOTS):
                        counts["candidate_statements"] += 1
                        counts["rejected_statements"] += 1
                        if tr_root == "LDG":
                            counts["rejected_ldg_statements"] += 1
                        elif tr_root == "STG":
                            counts["rejected_stg_statements"] += 1
                        elif tr_root == "LDGSTS":
                            counts["rejected_ldgsts_statements"] += 1
                        elif tr_root == "STGSTS":
                            counts["rejected_stgsts_statements"] += 1
                        elif tr_root == "UTMALDG":
                            counts["rejected_tma_load_statements"] += 1
                        elif tr_root in ("LDL", "STL"):
                            counts["rejected_local_mem_statements"] += 1
                        elif tr_root in _KNOWN_SASS_ROOTS:
                            counts["rejected_other_known_statements"] += 1
                        else:
                            counts["rejected_unclassified_statements"] += 1
                continue
            for stmt, has_addr, terminated in stmts_ln:
                counts["candidate_statements"] += 1
                if not terminated:
                    counts["rejected_statements"] += 1
                    m_ut = _SASS_INST_RE.match(stmt)
                    ut_root = m_ut.group(1).upper().split(".", 1)[0] if m_ut else ""
                    if ut_root == "LDG":
                        counts["rejected_ldg_statements"] += 1
                    elif ut_root == "STG":
                        counts["rejected_stg_statements"] += 1
                    elif ut_root == "LDGSTS":
                        counts["rejected_ldgsts_statements"] += 1
                    elif ut_root == "STGSTS":
                        counts["rejected_stgsts_statements"] += 1
                    elif ut_root == "UTMALDG":
                        counts["rejected_tma_load_statements"] += 1
                    elif ut_root in ("LDL", "STL"):
                        counts["rejected_local_mem_statements"] += 1
                    elif ut_root in _KNOWN_SASS_ROOTS:
                        counts["rejected_other_known_statements"] += 1
                    else:
                        counts["rejected_unclassified_statements"] += 1
                    continue
                m = _SASS_INST_RE.match(stmt)
                if not m:
                    counts["rejected_statements"] += 1
                    counts["rejected_unclassified_statements"] += 1
                    continue
                opcode = m.group(1).upper()
                operands = m.group(2) or ""
                root = opcode.split(".", 1)[0]
                if root not in _KNOWN_SASS_ROOTS:
                    if has_addr or cur_has_header:
                        counts["unknown_opcode_count"] += 1
                        unknown_roots.add(root)
                    else:
                        counts["rejected_statements"] += 1
                        counts["rejected_unclassified_statements"] += 1
                    continue
                if not _is_plausible_sass_operands(root, opcode, operands, has_addr):
                    counts["rejected_statements"] += 1
                    if root == "LDG":
                        counts["rejected_ldg_statements"] += 1
                    elif root == "STG":
                        counts["rejected_stg_statements"] += 1
                    elif root == "LDGSTS":
                        counts["rejected_ldgsts_statements"] += 1
                    elif root == "STGSTS":
                        counts["rejected_stgsts_statements"] += 1
                    elif root == "UTMALDG":
                        counts["rejected_tma_load_statements"] += 1
                    elif root in ("LDL", "STL"):
                        counts["rejected_local_mem_statements"] += 1
                    else:
                        counts["rejected_other_known_statements"] += 1
                    continue
                if has_addr or _SASS_SYNTAX_EVIDENCE_RE.search(operands):
                    saw_disasm_evidence = True

                counts["total_instructions"] += 1

                # Operand-position-aware register span extraction (includes LD/ST/LDCU/ULDC & UR .64 pairs!)
                op_list = _split_sass_operands(operands)
                is_matrix_mem = root in ("LDSM", "STSM", "LDMATRIX", "STMATRIX")
                is_vec_load = root in ("LDG", "LDS", "LDL", "LD", "LDC", "LDCU", "ULDC", "LDSU", "LDSM", "LDMATRIX")
                is_vec_store = root in ("STG", "STS", "STL", "ST", "STASYNC", "STSM", "STMATRIX")
                vec_regs = 1
                if is_matrix_mem:
                    vec_regs = max(1, _sass_ldsm_reg_multiplicity(opcode))
                elif is_vec_load or is_vec_store:
                    wb_d = _sass_declared_width_bytes_for_bounds(opcode)
                    if wb_d is not None and wb_d > 4:
                        vec_regs = wb_d // 4

                first_non_bracket_idx = next(
                    (idx_o for idx_o, ot in enumerate(op_list) if "[" not in ot and not _SASS_PRED_REG_RE.match(ot.strip())),
                    None,
                )
                first_store_data_idx = next((idx_o for idx_o, ot in enumerate(op_list) if idx_o >= 1 and "[" not in ot), None)
                for op_idx, op_tok in enumerate(op_list):
                    is_bracketed = "[" in op_tok
                    is_vec_data_op = (not is_bracketed) and (
                        (is_vec_load and op_idx == first_non_bracket_idx)
                        or (is_vec_store and op_idx == first_store_data_idx)
                    )
                    for rm in _SASS_REG_RE.finditer(op_tok):
                        idx_r = int(rm.group(1))
                        has_64_suffix = "64" in (rm.group(2) or "").split(".")
                        if idx_r < 255:
                            if is_vec_data_op:
                                hi_r = min(254, idx_r + vec_regs - 1)
                            elif is_bracketed and has_64_suffix:
                                hi_r = min(254, idx_r + 1)
                            else:
                                hi_r = idx_r
                            if hi_r > max_r:
                                max_r = hi_r
                    for um in _SASS_UREG_RE.finditer(op_tok):
                        idx_ur = int(um.group(1))
                        has_ur_64 = "64" in (um.group(2) or "").split(".")
                        if idx_ur < 63:
                            if is_vec_data_op:
                                hi_ur = min(62, idx_ur + vec_regs - 1)
                            elif is_bracketed and has_ur_64:
                                hi_ur = min(62, idx_ur + 1)
                            else:
                                hi_ur = idx_ur
                            if hi_ur > max_ur:
                                max_ur = hi_ur

                if root == "LDG":
                    counts["ldg_total"] += 1
                    wb, _wk = _sass_vec_width_bytes(opcode)
                    if wb == 32:
                        counts["ldg_256b"] += 1
                    elif wb == 16:
                        counts["ldg_128b"] += 1
                    elif wb == 8:
                        counts["ldg_64b"] += 1
                    elif wb is not None:
                        counts["ldg_32b_or_smaller"] += 1
                    else:
                        counts["ldg_unknown_width"] += 1
                elif root == "STG":
                    counts["stg_total"] += 1
                    wb, _wk = _sass_vec_width_bytes(opcode)
                    if wb == 32:
                        counts["stg_256b"] += 1
                    elif wb == 16:
                        counts["stg_128b"] += 1
                    elif wb == 8:
                        counts["stg_64b"] += 1
                    elif wb is not None:
                        counts["stg_32b_or_smaller"] += 1
                    else:
                        counts["stg_unknown_width"] += 1
                elif root == "LDGSTS":
                    counts["ldgsts_async"] += 1
                    wb_a, _wka = _sass_ldgsts_width_bytes(opcode)
                    if wb_a == 16:
                        counts["ldgsts_128b"] += 1
                    elif wb_a == 8:
                        counts["ldgsts_64b"] += 1
                    elif wb_a == 4:
                        counts["ldgsts_32b"] += 1
                    else:
                        counts["ldgsts_unknown_width"] += 1
                elif root == "STGSTS":
                    counts["stgsts_async"] += 1
                elif root == "UTMALDG":
                    counts["tma_loads"] += 1
                    counts["tma_data_ops"] += 1
                elif root == "UTMASTG":
                    counts["tma_stores"] += 1
                    counts["tma_data_ops"] += 1
                elif root == "UTMACP":
                    counts["tma_copies"] += 1
                    counts["tma_data_ops"] += 1
                elif root in _TMA_CTRL_ROOTS:
                    counts["tma_control_ops"] += 1
                elif root == "LDL":
                    counts["ldl_local_loads"] += 1
                elif root == "STL":
                    counts["stl_local_stores"] += 1
                elif root in ("LD", "ST"):
                    counts["generic_mem_ops"] = counts.get("generic_mem_ops", 0) + 1
                elif root in ("LDSM", "STSM", "LDMATRIX", "STMATRIX"):
                    counts["ldsm_stsm"] += 1
                elif root in ("LDS", "LDSU"):
                    counts["lds_shared"] += 1
                elif root == "STS":
                    counts["sts_shared"] += 1
                elif root in _MMA_ROOTS:
                    counts["tensor_core_mma"] += 1
                    mma_families.add(root)
                elif root == "MUFU":
                    counts["sfu_mufu"] += 1
                elif root == "BAR":
                    counts["cta_barriers"] += 1
                elif root in ("SYNCS", "LDSYNC", "ARRIVES"):
                    counts["cluster_or_async_syncs"] += 1
                elif root == "WARPSYNC":
                    counts["warp_syncs"] += 1
                elif root in ("BSYNC", "BSSY"):
                    counts["branch_reconverge_syncs"] += 1
                elif root in ("DEPBAR", "LDGDEPBAR"):
                    counts["dep_barriers"] += 1
                elif root in ("MEMBAR", "FENCE", "ERRBAR", "CGAERRBAR"):
                    counts["mem_fences"] += 1
                elif root == "SHFL":
                    counts["warp_shuffles"] += 1
                elif root == "REDUX":
                    counts["warp_redux"] += 1
                elif root in ("ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS", "REDAS", "SUATOM"):
                    counts["memory_atomics_and_reds"] += 1

        if truncated_by_unclosed_comment:
            counts["candidate_statements"] += 1
            counts["rejected_statements"] += 1
            counts["rejected_unclassified_statements"] += 1

        kernel_parsed_ok = bool(counts["total_instructions"] > 0 and saw_disasm_evidence)
        if not kernel_parsed_ok:
            # Preserve EVERY named Function header block (including non-EOF empty headers and EOF comment-only headers!)
            # Consecutive duplicate metadata headers for the exact same name were already collapsed in the scan loop.
            if cur_has_header:
                tot_seen_unp = counts["unknown_opcode_count"] + counts["rejected_statements"]
                parse_warnings.append(
                    f"SASS function {name!r} yielded 0 valid instructions ({counts['rejected_statements']} rejected, "
                    f"{counts['unknown_opcode_count']} unknown opcodes); preserved as parsed=False variant."
                )
                kernels.append(
                    {
                        "kernel_name": name,
                        "arch": cur_fn_arch,
                        "arch_conflict": bool(cur_fn_arch_conflict),
                        "parsed": False,
                        "instruction_coverage_truncated": bool(truncated_by_unclosed_comment),
                        "counts": counts,
                        "total_instructions_including_unknown": tot_seen_unp,
                        "instruction_recognition_pct": 0.0,
                        "unknown_opcodes_sample": sorted(unknown_roots)[:12],
                        "unknown_opcodes_total_distinct": len(unknown_roots),
                        "has_local_mem_access": None,
                        "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
                        "ldg_vector_128_plus_pct": None,
                        "ldg_vector_128_plus_pct_raw": None,
                        "ldg_vector_128_plus_pct_min": None,
                        "ldg_vector_128_plus_pct_min_raw": None,
                        "ldg_vector_128_plus_pct_max": None,
                        "ldg_vector_128_plus_pct_max_raw": None,
                        "stg_vector_128_plus_pct": None,
                        "stg_vector_128_plus_pct_min": None,
                        "stg_vector_128_plus_pct_max": None,
                        "ldgsts_vector_128_pct_min": None,
                        "ldgsts_vector_128_pct_max": None,
                        "has_async_global_loads": None,
                        "has_async_copy_or_tma": None,
                        "has_tensor_core_mma": None,
                        "mma_families": [],
                        "static_mufu_to_mma_ratio": None,
                        "min_registers_from_operands": None,
                        "min_uniform_regs_from_operands": None,
                        "register_count_note": "Unparsed SASS function block (0 valid instructions).",
                        "findings": [],
                    }
                )
            elif counts["candidate_statements"] > 0 or counts["rejected_statements"] > 0 or counts["unknown_opcode_count"] > 0 or counts["total_instructions"] > 0:
                # Preserve rejected, unknown, and no-context zero-op statements from unparsed anonymous regions into separate preamble quarantine & aggregate counts
                q_anon = max(counts["candidate_statements"], counts["total_instructions"] + counts["rejected_statements"] + counts["unknown_opcode_count"])
                anon_preamble_quarantined_statements += q_anon
                anon_rejected_statements += counts["rejected_statements"]
                anon_rejected_ldg_statements += counts["rejected_ldg_statements"]
                anon_rejected_unclassified_statements += counts["rejected_unclassified_statements"]
                anon_unknown_opcode_count += counts["unknown_opcode_count"]
                anon_accepted_no_ctx_statements += counts["total_instructions"]
            return

        # Include unclassified rejected statements AND unknown opcodes in conservative intervals consistently across kernel, aggregate, & reconciliation! (kills R10 P0-05!)
        rej_unclass = counts["rejected_unclassified_statements"]
        unk_op = counts["unknown_opcode_count"]
        ldg_tot = counts["ldg_total"]
        ldg_unk = counts["ldg_unknown_width"]
        rej_ldg = counts["rejected_ldg_statements"]
        ldg_vec = counts["ldg_128b"] + counts["ldg_256b"]
        ldg_known = ldg_tot - ldg_unk
        ldg_tot_eff = ldg_tot + rej_ldg + rej_unclass + unk_op
        ldg_unk_eff = ldg_unk + rej_ldg + rej_unclass + unk_op
        ldg_vec_raw = (100.0 * ldg_vec / float(ldg_known)) if ldg_known > 0 else None
        if truncated_by_unclosed_comment:
            # Unclosed `/*` block comment can swallow arbitrarily many subsequent instructions -> denominator is unbounded [0%, 100%] (kills R11 P0-04!)
            ldg_vec_min_raw: float | None = 0.0
            ldg_vec_max_raw: float | None = 100.0
        else:
            ldg_vec_min_raw = (100.0 * ldg_vec / float(ldg_tot_eff)) if ldg_tot_eff > 0 else None
            ldg_vec_max_raw = (100.0 * (ldg_vec + ldg_unk_eff) / float(ldg_tot_eff)) if ldg_tot_eff > 0 else None
        ldg_vec_pct = round(ldg_vec_raw, 2) if ldg_vec_raw is not None else None
        ldg_vec_min_pct = round(ldg_vec_min_raw, 2) if ldg_vec_min_raw is not None else None
        ldg_vec_max_pct = round(ldg_vec_max_raw, 2) if ldg_vec_max_raw is not None else None

        stg_tot = counts["stg_total"]
        stg_unk = counts["stg_unknown_width"]
        rej_stg = counts["rejected_stg_statements"]
        stg_vec = counts["stg_128b"] + counts["stg_256b"]
        stg_known = stg_tot - stg_unk
        stg_tot_eff = stg_tot + rej_stg + rej_unclass + unk_op
        stg_unk_eff = stg_unk + rej_stg + rej_unclass + unk_op
        stg_vec_raw = (100.0 * stg_vec / float(stg_known)) if stg_known > 0 else None
        stg_vec_min_pct = 0.0 if truncated_by_unclosed_comment else (round(100.0 * stg_vec / float(stg_tot_eff), 2) if stg_tot_eff > 0 else None)
        stg_vec_max_pct = 100.0 if truncated_by_unclosed_comment else (round(100.0 * (stg_vec + stg_unk_eff) / float(stg_tot_eff), 2) if stg_tot_eff > 0 else None)
        stg_vec_pct = round(stg_vec_raw, 2) if stg_vec_raw is not None else None

        async_tot = counts["ldgsts_async"]
        rej_async = counts["rejected_ldgsts_statements"]
        async_tot_eff = async_tot + rej_async + rej_unclass + unk_op
        async_unk_eff = counts["ldgsts_unknown_width"] + rej_async + rej_unclass + unk_op
        async_vec_min_pct = 0.0 if truncated_by_unclosed_comment else (round(100.0 * counts["ldgsts_128b"] / float(async_tot_eff), 2) if async_tot_eff > 0 else None)
        async_vec_max_pct = (
            100.0
            if truncated_by_unclosed_comment
            else (
                round(100.0 * (counts["ldgsts_128b"] + async_unk_eff) / float(async_tot_eff), 2)
                if async_tot_eff > 0
                else None
            )
        )

        # Preserve tri-state uncertainty when rejected local-mem / async / unclassified statements OR unbounded truncation exist (kills R9 P2-11 & R11 P1-09!)
        has_local_mem: bool | None = (
            True
            if (counts["ldl_local_loads"] > 0 or counts["stl_local_stores"] > 0)
            else (
                None
                if (truncated_by_unclosed_comment or counts["rejected_local_mem_statements"] > 0 or counts["rejected_unclassified_statements"] > 0 or counts["unknown_opcode_count"] > 0 or counts.get("generic_mem_ops", 0) > 0)
                else False
            )
        )
        has_async_global_loads: bool | None = (
            True
            if (counts["ldgsts_async"] > 0 or counts["tma_loads"] > 0)
            else (
                None
                if (
                    truncated_by_unclosed_comment
                    or counts["rejected_ldgsts_statements"] > 0
                    or counts["rejected_tma_load_statements"] > 0
                    or counts["rejected_unclassified_statements"] > 0
                    or counts["unknown_opcode_count"] > 0
                )
                else False
            )
        )
        has_async_data: bool | None = (
            True
            if (has_async_global_loads is True or counts["stgsts_async"] > 0 or counts["tma_stores"] > 0 or counts["tma_copies"] > 0)
            else (
                None
                if (truncated_by_unclosed_comment or has_async_global_loads is None or counts["rejected_stgsts_statements"] > 0 or counts["rejected_statements"] > 0 or counts["unknown_opcode_count"] > 0)
                else False
            )
        )
        tot_seen_insts = counts["total_instructions"] + counts["unknown_opcode_count"] + counts["rejected_statements"]
        recog_pct = round(100.0 * counts["total_instructions"] / float(max(1, tot_seen_insts)), 2)

        static_sfu_ratio = (
            round(counts["sfu_mufu"] / float(counts["tensor_core_mma"]), 3)
            if counts["tensor_core_mma"] > 0
            else None
        )

        k_findings: list[dict[str, Any]] = []
        if has_local_mem:
            k_findings.append(
                {
                    "severity": "medium",
                    "code": "SASS_LOCAL_MEM_ACCESS",
                    "kernel": name,
                    "message": (
                        f"Compiled SASS contains {counts['stl_local_stores']} STL and {counts['ldl_local_loads']} LDL "
                        f"local-memory instructions (may reflect register spills or non-registerized local arrays; "
                        f"confirm spill bytes via matched `ptxas --verbose`)."
                    ),
                    "fix": "Inspect `ptxas --verbose` spill bytes; reduce tile/accumulator footprint or avoid dynamic-indexed local arrays.",
                }
            )
        if ldg_tot_eff >= 4 and ldg_vec_max_raw is not None and ldg_vec_max_raw < 50.0 and counts["ldgsts_128b"] == 0 and counts["tma_loads"] == 0:
            k_findings.append(
                {
                    "severity": "medium",
                    "code": "SASS_SUB_128B_GMEM_LOADS",
                    "kernel": name,
                    "message": (
                        f"At most {ldg_vec_max_raw:.1f}% of {ldg_tot_eff} global LDG statement(s) are >=128b vectorized "
                        f"(>=128b={ldg_vec}, 64b={counts['ldg_64b']}, <=32b={counts['ldg_32b_or_smaller']}, unknown/rejected={ldg_unk_eff})."
                    ),
                    "fix": "Verify 16B pointer alignment, contiguous inner dimension, and `tl.multiple_of` / `float4` vectorization.",
                }
            )

        sorted_unknown_roots = sorted(unknown_roots)
        kernels.append(
            {
                "kernel_name": name,
                "arch": cur_fn_arch,
                "arch_conflict": bool(cur_fn_arch_conflict),
                "parsed": True,
                "instruction_coverage_truncated": bool(truncated_by_unclosed_comment),
                "counts": counts,
                "total_instructions_including_unknown": tot_seen_insts,
                "instruction_recognition_pct": recog_pct,
                "unknown_opcodes_sample": sorted_unknown_roots[:12],
                "unknown_opcodes_total_distinct": len(sorted_unknown_roots),
                "has_local_mem_access": has_local_mem,
                "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
                "ldg_vector_128_plus_pct": ldg_vec_pct,
                "ldg_vector_128_plus_pct_raw": ldg_vec_raw,
                "ldg_vector_128_plus_pct_min": ldg_vec_min_pct,
                "ldg_vector_128_plus_pct_min_raw": ldg_vec_min_raw,
                "ldg_vector_128_plus_pct_max": ldg_vec_max_pct,
                "ldg_vector_128_plus_pct_max_raw": ldg_vec_max_raw,
                "stg_vector_128_plus_pct": stg_vec_pct,
                "stg_vector_128_plus_pct_min": stg_vec_min_pct,
                "stg_vector_128_plus_pct_max": stg_vec_max_pct,
                "ldgsts_vector_128_pct_min": async_vec_min_pct,
                "ldgsts_vector_128_pct_max": async_vec_max_pct,
                "has_async_global_loads": has_async_global_loads,
                "has_async_copy_or_tma": has_async_data,
                "has_tensor_core_mma": (
                    True
                    if counts["tensor_core_mma"] > 0
                    else (None if (counts["unknown_opcode_count"] > 0 or counts["rejected_statements"] > 0) else False)
                ),
                "mma_families": sorted(mma_families),
                "static_mufu_to_mma_ratio": static_sfu_ratio,
                "min_registers_from_operands": (max_r + 1) if max_r >= 0 else None,
                "min_uniform_regs_from_operands": (max_ur + 1) if max_ur >= 0 else None,
                "register_count_note": "Lower bound from recognized SASS register operand roles (loads/stores/LDSM/STSM/explicit .64 pairs; ABI, predication, and unrecognized opcodes may allocate more).",
                "findings": k_findings,
            }
        )

    # Strip multiline `/* ... */` comments FIRST while preserving `/*hex*/` prefixes & detecting unclosed EOF comments (kills R6 P1-05, P1-06 & R10 P1-11!)
    stripped_lines, unclosed_block_comment = _strip_sass_multiline_comments(text)
    if unclosed_block_comment:
        parse_warnings.append("SASS dump ended inside an unclosed /* block comment (possible truncated disassembly); absence claims withheld.")
    in_non_text_section = False
    for line in stripped_lines:
        # Ignore comment-only lines for architecture header detection (e.g. `// comparison: code for sm_80`)
        no_line_cmt = re.sub(r"//.*$", "", line).strip()
        am = _SASS_ARCH_RE.match(no_line_cmt) if no_line_cmt else None
        if am:
            # Real `cuobjdump --dump-sass` emits `.headerflags @"EF_CUDA_SM..."` as a per-function prologue
            # IMMEDIATELY AFTER `Function : <name>` and BEFORE `/*0000*/`. Keep the active function open when
            # `.headerflags` arrives before any function body lines!
            is_fn_prologue_hdrflags = bool(
                am.group(1)
                and cur_has_header
                and not any(re.sub(r"//.*$", "", ln).strip() for ln in cur_lines)
            )
            if not is_fn_prologue_hdrflags:
                _flush()
                cur_name = None
                cur_has_header = False
                cur_hdr_kind = None
                in_unnamed_section = False
                in_non_text_section = False
                cur_lines = []
                if am.group(1):
                    hf_phys_txt = re.sub(r"EF_CUDA_VIRTUAL_SM\s*\([^)]*\)", "", no_line_cmt, flags=re.IGNORECASE)
                    hf_top_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(hf_phys_txt)]
                    if not hf_top_raw:
                        hf_top_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(no_line_cmt)]
                    hf_top = list(dict.fromkeys(hf_top_raw)) or [f"sm_{am.group(1).lower()}"]
                    if len(hf_top) > 1:
                        parse_warnings.append(
                            f"Conflicting multi-arch SASS headerflags {hf_top!r}; architecture marked conflicting."
                        )
                        for _ha in hf_top:
                            if _ha not in detected_arches:
                                detected_arches.append(_ha)
                        enclosing_arch = None
                        enclosing_arch_conflict = True
                        cur_fn_arch = None
                        cur_fn_arch_conflict = True
                    else:
                        _note_arch(hf_top[0])
                elif am.group(2):
                    _note_arch(am.group(2))
                elif am.group(3):
                    _note_arch(am.group(3))
            else:
                # Ignore EF_CUDA_VIRTUAL_SM(EF_CUDA_SMxx) when physical EF_CUDA_SMxx exists (real CUDA cuobjdump emits both).
                hf_phys_txt = re.sub(r"EF_CUDA_VIRTUAL_SM\s*\([^)]*\)", "", no_line_cmt, flags=re.IGNORECASE)
                hf_arches_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(hf_phys_txt)]
                if not hf_arches_raw:
                    hf_arches_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(no_line_cmt)]
                hf_arches = list(dict.fromkeys(hf_arches_raw)) or [f"sm_{am.group(1).lower()}"]
                if len(hf_arches) > 1:
                    parse_warnings.append(
                        f"Conflicting multi-arch SASS prologue headerflags {hf_arches!r} on {cur_name!r}; function arch marked conflicting."
                    )
                    for _ha in hf_arches:
                        if _ha not in detected_arches:
                            detected_arches.append(_ha)
                    cur_fn_arch = None
                    cur_fn_arch_conflict = True
                    continue
                hf_arch = hf_arches[0]
                if cur_fn_arch_conflict:
                    if hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                elif cur_fn_arch is None:
                    cur_fn_arch = hf_arch
                    if hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                elif cur_fn_arch == hf_arch:
                    pass
                elif cur_fn_arch.startswith(hf_arch) and cur_fn_arch[len(hf_arch) :].isalpha():
                    pass
                elif hf_arch.startswith(cur_fn_arch) and hf_arch[len(cur_fn_arch) :].isalpha():
                    prev_arch = cur_fn_arch
                    cur_fn_arch = hf_arch
                    if (
                        enclosing_arch is None
                        and not any(k.get("arch") == prev_arch for k in kernels)
                        and prev_arch in detected_arches
                    ):
                        detected_arches = list(dict.fromkeys(hf_arch if a == prev_arch else a for a in detected_arches))
                    elif enclosing_arch is None and hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                else:
                    parse_warnings.append(
                        f"Conflicting SASS prologue headerflags arch {hf_arch!r} vs enclosing arch {cur_fn_arch!r} on {cur_name!r}; function arch marked conflicting."
                    )
                    if hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                    cur_fn_arch = None
                    cur_fn_arch_conflict = True
            continue
        # Match `Function : ...` / `.section .text....` on comment-stripped text so `Function : K // cmt` strips comments (kills R9 P2-10!)
        # Keep `//--- .text.foo` comment headers matching raw `line`.
        hm = _SASS_FUNC_HDR_RE.match(no_line_cmt) if no_line_cmt else None
        if hm is None and line.lstrip().startswith("//"):
            hm = _SASS_FUNC_HDR_RE.match(line)
        if hm:
            matched_nm = next((g.strip() for g in hm.groups() if g and g.strip()), None)
            new_hdr_kind = "function" if hm.group(1) is not None else "section_meta"
            # Collapse duplicate metadata header ONLY when a `.section`/`//---` preamble precedes `Function : name` (never two distinct `Function : A` headers! Kills R8 P2-06!)
            if (
                cur_has_header
                and cur_hdr_kind == "section_meta"
                and matched_nm
                and matched_nm == cur_name
                and not any(re.sub(r"//.*$", "", ln).strip() for ln in cur_lines)
            ):
                cur_hdr_kind = new_hdr_kind
                continue
            # Always flush the preceding function BEFORE validating the new header so unnamed regions NEVER leak backward!
            _flush()
            cur_name = None
            cur_fn_arch = enclosing_arch
            cur_fn_arch_conflict = enclosing_arch_conflict
            cur_has_header = False
            cur_hdr_kind = None
            cur_lines = []
            in_non_text_section = False
            if not matched_nm:
                in_unnamed_section = True
                parse_warnings.append("Encountered empty SASS Function header; preceding kernel flushed and unnamed region quarantined.")
                continue
            in_unnamed_section = False
            cur_name = matched_nm
            cur_has_header = True
            cur_hdr_kind = new_hdr_kind
        elif no_line_cmt and re.match(r"^\.section\b", no_line_cmt, re.IGNORECASE):
            # Any non-`.text` `.section` directive (e.g. `.section .data.constants`) MUST terminate the active function (kills R9 P1-16!)
            _flush()
            cur_name = None
            cur_fn_arch = enclosing_arch
            cur_fn_arch_conflict = enclosing_arch_conflict
            cur_has_header = False
            cur_hdr_kind = None
            cur_lines = []
            in_unnamed_section = False
            in_non_text_section = True
        else:
            if in_non_text_section:
                continue
            if in_unnamed_section:
                q_stmts = _iter_sass_statements(line)
                if q_stmts:
                    empty_hdr_quarantined_statements += len(q_stmts)
                else:
                    # Also count unterminated address-less SASS lines in quarantined unnamed regions (kills R11 P2-05!)
                    rem_q = re.sub(r"//.*$", "", line).strip().lstrip("{").rstrip("}").strip()
                    if rem_q and not rem_q.startswith(".") and not rem_q.endswith(":") and not re.match(r"^[-=.*]+$", rem_q) and not re.match(r"^[a-z][a-z0-9_ ]*\s*=", rem_q):
                        empty_hdr_quarantined_statements += 1
            else:
                cur_lines.append(line)
    if unclosed_block_comment and cur_name is None and not cur_lines:
        empty_hdr_quarantined_statements += 1
    _flush(truncated_by_unclosed_comment=unclosed_block_comment)

    quarantined_unnamed_statements = empty_hdr_quarantined_statements + anon_preamble_quarantined_statements
    def _arch_refined_from(sub_a: str, base_a: str) -> bool:
        sa, ba = sub_a.strip().lower(), base_a.strip().lower()
        return sa == ba or (sa.startswith(ba) and sa[len(ba) :].isalpha())

    for _k_arch_chk in kernels:
        _ka_val = _k_arch_chk.get("arch")
        if isinstance(_ka_val, str) and _ka_val and not any(_arch_refined_from(_ka_val, da) for da in detected_arches):
            detected_arches.append(_ka_val)
    if kernels and anon_unknown_opcode_count == 0 and anon_preamble_quarantined_statements == 0:
        _used_k_arches = [k.get("arch") for k in kernels if isinstance(k.get("arch"), str) and k.get("arch")]
        _used_k_arch_set = set(_used_k_arches)
        _next_da: list[str] = []
        for da in detected_arches:
            if da not in _used_k_arch_set:
                _ref_subs = list(dict.fromkeys(ka for ka in _used_k_arches if _arch_refined_from(ka, da) and ka != da))
                if _ref_subs:
                    for rs in _ref_subs:
                        if rs not in _next_da:
                            _next_da.append(rs)
                    continue
            if da not in _next_da:
                _next_da.append(da)
        detected_arches = _next_da
    if empty_hdr_quarantined_statements > 0:
        parse_warnings.append(
            f"Quarantined {empty_hdr_quarantined_statements} SASS statement(s) following an empty Function header."
        )
    if anon_preamble_quarantined_statements > 0:
        parse_warnings.append(
            f"Quarantined {anon_preamble_quarantined_statements} SASS statement(s) in an anonymous preamble/unparsed unnamed region."
        )

    tot_inst_all = sum(k["counts"]["total_instructions"] for k in kernels)
    tot_unk_all = sum(k["counts"]["unknown_opcode_count"] for k in kernels) + anon_unknown_opcode_count
    tot_rej_all = sum(k["counts"]["rejected_statements"] for k in kernels) + anon_rejected_statements
    tot_rej_unclass_all = sum(k["counts"].get("rejected_unclassified_statements", 0) for k in kernels) + anon_rejected_unclassified_statements
    # Include empty-Function quarantined statements AND no-context anonymous accepted statements ONCE in recognition denominator without double-counting (kills R13 P1-06/07 & R14 P2-04!)
    tot_seen_all = tot_inst_all + tot_unk_all + tot_rej_all + empty_hdr_quarantined_statements + anon_accepted_no_ctx_statements
    agg_recog_pct = round(100.0 * tot_inst_all / float(tot_seen_all), 2) if tot_seen_all > 0 else 0.0
    distinct_base_arches = {re.sub(r"[a-z]+$", "", a.strip().lower()) for a in detected_arches}
    any_sass_arch_conflict = any(k.get("arch_conflict") is True for k in kernels)

    parsed_kernels = [k for k in kernels if k.get("parsed", True)]
    if not parsed_kernels:
        # Preserve discovered unparsed named blocks & aggregate recognition denominators!
        return _sanitize_json(
            {
                "status": "parse_error",
                "evidence": "UNPARSED",
                "source_path": src_path,
                "detected_arch": (detected_arches[0] if (len(detected_arches) == 1 and not any_sass_arch_conflict) else None),
                "detected_arches": detected_arches,
                "architecture_conflict": any_sass_arch_conflict,
                "multi_arch_fatbin": len(distinct_base_arches) > 1 or any_sass_arch_conflict,
                "n_kernels": len(kernels),
                "n_kernels_discovered": len(kernels),
                "n_kernels_parsed": 0,
                "n_unparsed_kernels": len(kernels),
                "quarantined_unnamed_statements": quarantined_unnamed_statements,
                "instruction_coverage_truncated": bool(unclosed_block_comment),
                "aggregate_total_instructions": tot_inst_all,
                "aggregate_unknown_opcode_count": tot_unk_all,
                "aggregate_rejected_statements": tot_rej_all,
                "aggregate_rejected_unclassified_statements": tot_rej_unclass_all,
                "aggregate_instruction_recognition_pct": agg_recog_pct,
                "any_local_mem_access": None,
                "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
                "total_stl_local_stores": 0,
                "total_ldl_local_loads": 0,
                "aggregate_ldg_vector_128_plus_pct": None,
                "aggregate_ldg_vector_128_plus_pct_min": None,
                "aggregate_ldg_vector_128_plus_pct_max": None,
                "any_tensor_core_mma": None,
                "any_async_global_loads": None,
                "any_async_copy_or_tma": None,
                "kernels": kernels,
                "findings": [],
                "high_severity_count": 0,
                "warnings": parse_warnings + ["No valid NVIDIA SASS instructions found (expected cuobjdump --dump-sass or nvdisasm output)."],
            }
        )

    all_findings = [f for k in kernels for f in k["findings"]]
    has_unparsed_k = len(parsed_kernels) < len(kernels)

    def _agg_tri_bool(field: str) -> bool | None:
        if any(k.get(field) is True for k in kernels):
            return True
        if has_unparsed_k or quarantined_unnamed_statements > 0 or unclosed_block_comment or any(k.get(field) is None for k in kernels):
            return None
        return False

    tot_ldg_all = sum(k["counts"]["ldg_total"] for k in kernels)
    tot_ldg_rej = sum(k["counts"].get("rejected_ldg_statements", 0) for k in kernels) + anon_rejected_ldg_statements
    tot_ldg_known = sum(k["counts"]["ldg_total"] - k["counts"]["ldg_unknown_width"] for k in kernels)
    tot_ldg_unk = sum(k["counts"]["ldg_unknown_width"] for k in kernels)
    tot_ldg_vec = sum(k["counts"]["ldg_128b"] + k["counts"]["ldg_256b"] for k in kernels)
    quar_extra = empty_hdr_quarantined_statements + max(
        0,
        anon_preamble_quarantined_statements
        - (anon_rejected_ldg_statements + anon_rejected_unclassified_statements + anon_unknown_opcode_count),
    )
    tot_ldg_eff = tot_ldg_all + tot_ldg_rej + tot_rej_unclass_all + tot_unk_all + quar_extra
    tot_ldg_unk_eff = tot_ldg_unk + tot_ldg_rej + tot_rej_unclass_all + tot_unk_all + quar_extra
    warnings: list[str] = list(parse_warnings)
    if len(distinct_base_arches) > 1:
        warnings.append(f"Multi-architecture fatbin detected ({', '.join(detected_arches)}); per-kernel `arch` tags preserve variant identity.")
    if dev_obj is not None and detected_arches:
        cap = get_arch_capability(dev_obj)
        norm_dev = _norm_arch_exact(cap.arch)
        if not any(_norm_arch_exact(a) == norm_dev for a in detected_arches):
            warnings.append(f"SASS target arch(es) {detected_arches} differ from device model {cap.arch}.")

    return _sanitize_json(
        {
            "status": "ok",
            "evidence": "COMPILED",
            "source_path": src_path,
            "detected_arch": (detected_arches[0] if (len(detected_arches) == 1 and not any_sass_arch_conflict) else None),
            "detected_arches": detected_arches,
            "architecture_conflict": any_sass_arch_conflict,
            "multi_arch_fatbin": len(distinct_base_arches) > 1 or any_sass_arch_conflict,
            "n_kernels": len(kernels),
            "n_kernels_discovered": len(kernels),
            "n_kernels_parsed": len(parsed_kernels),
            "n_unparsed_kernels": len(kernels) - len(parsed_kernels),
            "quarantined_unnamed_statements": quarantined_unnamed_statements,
            "instruction_coverage_truncated": bool(unclosed_block_comment),
            "aggregate_total_instructions": tot_inst_all,
            "aggregate_unknown_opcode_count": tot_unk_all,
            "aggregate_rejected_statements": tot_rej_all,
            "aggregate_rejected_unclassified_statements": tot_rej_unclass_all,
            "aggregate_instruction_recognition_pct": agg_recog_pct,
            "any_local_mem_access": _agg_tri_bool("has_local_mem_access"),
            "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
            "total_stl_local_stores": sum(k["counts"]["stl_local_stores"] for k in kernels),
            "total_ldl_local_loads": sum(k["counts"]["ldl_local_loads"] for k in kernels),
            "aggregate_ldg_vector_128_plus_pct": round(100.0 * tot_ldg_vec / tot_ldg_known, 2) if tot_ldg_known > 0 else None,
            "aggregate_ldg_vector_128_plus_pct_min": 0.0 if unclosed_block_comment else (round(100.0 * tot_ldg_vec / tot_ldg_eff, 2) if tot_ldg_eff > 0 else None),
            "aggregate_ldg_vector_128_plus_pct_max": 100.0 if unclosed_block_comment else (round(100.0 * (tot_ldg_vec + tot_ldg_unk_eff) / tot_ldg_eff, 2) if tot_ldg_eff > 0 else None),
            "any_tensor_core_mma": _agg_tri_bool("has_tensor_core_mma"),
            "any_async_global_loads": _agg_tri_bool("has_async_global_loads"),
            "any_async_copy_or_tma": _agg_tri_bool("has_async_copy_or_tma"),
            "kernels": kernels,
            "findings": all_findings,
            "high_severity_count": sum(1 for f in all_findings if f["severity"] == "high"),
            "warnings": warnings,
        }
    )


# ---------------------------------------------------------------------------
# 3. TorchInductor + Triton Cache Directory Inspector
# ---------------------------------------------------------------------------

_INDUCTOR_ORIG_LINE_RE = re.compile(
    r"#\s*(?:Original aten:\s*(.+)|Topologically Sorted Source Nodes:\s*(.+)|Source:\s*(.+)|File\s+\"([^\"]+)\",\s*line\s+(\d+)(?:,\s*in\s+(\S+))?)"
)


def _extract_comment_note(comment_text: str) -> str | None:
    m_orig = _INDUCTOR_ORIG_LINE_RE.search(comment_text)
    if not m_orig:
        return None
    if m_orig.group(4) and m_orig.group(5):
        p_orig = Path(m_orig.group(4))
        rel_hint = f"{p_orig.parent.name}/{p_orig.name}" if p_orig.parent.name else p_orig.name
        fn_part = f" in {m_orig.group(6)}" if m_orig.group(6) else ""
        return f"{rel_hint}:{m_orig.group(5)}{fn_part}"
    return next((g.strip() for g in m_orig.groups()[:3] if g), None)


def _tokenize_comment_notes(src_text: str) -> dict[int, str]:
    """Collect `{lineno: note}` strictly from Python COMMENT tokens (NEVER matching docstrings or string literals!)."""
    comments_by_line: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src_text).readline):
            if tok.type == tokenize.COMMENT:
                note = _extract_comment_note(tok.string)
                if note:
                    comments_by_line[tok.start[0]] = note
    except tokenize.TokenError:
        pass
    return comments_by_line


def _is_triton_def_ast(node: ast.FunctionDef) -> bool:
    from .ptx_perf import _is_triton_kernel_decorator

    return any(_is_triton_kernel_decorator(dec) for dec in node.decorator_list)


def _extract_inductor_source_map(py_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """AST + tokenize per-definition source provenance mapping (nested calls + per-def embedded comment scoping)."""
    records: list[dict[str, Any]] = []
    embedded_errors: list[str] = []

    def _preceding_notes(
        cmap: dict[int, str],
        stmt_lineno: int,
        prev_end_lineno: int,
        cap: int = 8,
        *,
        src_lines: list[str] | None = None,
        stmt_col: int | None = None,
    ) -> tuple[list[str], bool]:
        rev_notes: list[str] = []
        lo_ln = max(1, prev_end_lineno + 1)
        for ln_no in range(stmt_lineno - 1, lo_ln - 1, -1):
            if src_lines is not None and 1 <= ln_no <= len(src_lines):
                raw_ln = src_lines[ln_no - 1]
                stripped = raw_ln.lstrip(" \t")
                if stripped and not stripped.startswith("#") and not stripped.startswith("@"):
                    # Stop at intervening suite headers (`else:`, `except:`, `finally:`, etc.), allowing decorators above def
                    break
                if stripped.startswith("#") and stmt_col is not None:
                    ind = len(raw_ln[: len(raw_ln) - len(stripped)].expandtabs(8))
                    if ind > stmt_col:
                        # Stop at trailing comments indented inside an earlier closed suite
                        break
            if ln_no in cmap:
                rev_notes.append(cmap[ln_no])
        out: list[str] = []
        for n in reversed(rev_notes):
            if n not in out:
                out.append(n)
        truncated = len(out) > cap
        return out[-cap:], truncated

    def _walk_source(
        src_text: str,
        *,
        cur_origin: str,
        outer_pre_notes: list[str],
        outer_trunc: bool,
        explicit_eps: frozenset[str],
        wrapper_aliases: list[str],
    ) -> tuple[set[str], set[str]]:
        tree = ast.parse(src_text)
        cmap = _tokenize_comment_notes(src_text)
        src_lines = src_text.splitlines()

        # Reuse shared control-flow & name-binding helpers from `ptx_perf` so both AST walkers share identical semantics! (Kills R13 P1-14/15/16, P2-07/11 & R14 P1-12/13/14, P2-07!)
        from .ptx_perf import (
            _ast_assigned_name_ids,
            _ast_body_may_break,
            _ast_class_global_killed_names,
            _ast_class_global_killed_split,
            _ast_expr_walrus_names,
            _ast_expr_walrus_split,
            _ast_import_bound_names,
            _ast_iter_is_definitely_empty,
            _ast_iter_is_definitely_nonempty,
            _ast_match_pattern_is_irrefutable,
            _ast_match_pattern_names,
            _ast_scope_range_flags,
            _ast_scope_shadowed_eager,
            _ast_static_truth,
            _ast_stmts_exit_info,
            _comp_reachable_children,
            _iter_reachable_ast_nodes,
            _with_body_returns_cleanly,
        )
        allow_rng_mod, allow_tl_rng_mod = _ast_scope_range_flags(tree.body)
        shadowed_eager_mod = _ast_scope_shadowed_eager(tree.body)
        pending_alias_recs: dict[int, dict[str, Any]] = {}
        alias_id_seq = [-1]
        embedded_call_cache: dict[tuple[str, int], list[tuple[list[str], int]]] = {}

        def _scan_expr_embedded_calls(
            root_node: ast.AST,
            stmt_pre: list[str],
            stmt_trunc: bool,
            parent_orig: str,
            *,
            allow_rng: bool = allow_rng_mod,
            allow_tl_rng: bool = allow_tl_rng_mod,
            shadowed_eager: frozenset[str] = shadowed_eager_mod,
            uniq_stmt_pre: bool | None = None,
            parent_live_defs: dict[str, set[int]] | None = None,
            parent_exc_acc: list[Any] | None = None,
            cache_only: bool = False,
        ) -> None:
            emb_calls = [
                node
                for node in _iter_reachable_ast_nodes(root_node, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng, shadowed_eager=shadowed_eager)
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "triton"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "async_compile"
                )
            ]
            use_outer_pre = (len(emb_calls) == 1) if uniq_stmt_pre is None else bool(uniq_stmt_pre)
            for node in emb_calls:
                if True:
                    arg0_name: str | None = None
                    has_name_arg = bool(node.args) or any(kw.arg in ("kernel_name", "name") for kw in node.keywords)
                    has_star_kw = any(kw.arg is None for kw in node.keywords)
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value.strip():
                        arg0_name = node.args[0].value.strip()
                    else:
                        for kw in node.keywords:
                            if kw.arg in ("kernel_name", "name") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and kw.value.value.strip():
                                arg0_name = kw.value.value.strip()
                                break
                    src_str = None
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        src_str = node.args[1].value
                    else:
                        for kw in node.keywords:
                            if kw.arg == "source_code" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                src_str = kw.value.value
                                break
                    call_ln = int(getattr(node, "lineno", 0))
                    call_col = int(getattr(node, "col_offset", 0))
                    ep_tag = arg0_name or "unnamed"
                    child_origin = f"{parent_orig}->async_compile.triton:{ep_tag}@L{call_ln}C{call_col}"
                    w_aliases: list[str] = []
                    if isinstance(root_node, ast.Assign) and root_node.value is node:
                        for tgt in root_node.targets:
                            if isinstance(tgt, ast.Name) and tgt.id not in w_aliases:
                                w_aliases.append(tgt.id)
                    c_key = (parent_orig, id(node))
                    if cache_only:
                        if src_str is not None and c_key in embedded_call_cache:
                            for pwa_c, nid_c in embedded_call_cache[c_key]:
                                if w_aliases and parent_live_defs is not None and pwa_c:
                                    for wa_n in pwa_c:
                                        parent_live_defs.setdefault(wa_n, set()).add(nid_c)
                                        if parent_exc_acc is not None and parent_exc_acc[1] is not None:
                                            parent_exc_acc[1].setdefault(wa_n, set()).add(nid_c)
                        continue
                    if (has_name_arg or has_star_kw) and not arg0_name:
                        # Dynamic/non-literal kernel entrypoint name makes static entrypoint identification incomplete (kills R10 P1-15!)
                        embedded_errors.append(
                            f"dynamic or non-literal entrypoint name in {child_origin}; entrypoint inspection incomplete"
                        )
                    if src_str is not None:
                        if c_key in embedded_call_cache:
                            for pwa_c, nid_c in embedded_call_cache[c_key]:
                                if w_aliases and parent_live_defs is not None and pwa_c:
                                    for wa_n in pwa_c:
                                        parent_live_defs.setdefault(wa_n, set()).add(nid_c)
                                        if parent_exc_acc is not None and parent_exc_acc[1] is not None:
                                            parent_exc_acc[1].setdefault(wa_n, set()).add(nid_c)
                            continue
                        pre_recs_len = len(records)
                        created_c: list[tuple[list[str], int]] = []
                        try:
                            def_bound_child, maybe_bound_child = _walk_source(
                                src_str,
                                cur_origin=child_origin,
                                outer_pre_notes=(stmt_pre if use_outer_pre else []),
                                outer_trunc=(stmt_trunc if use_outer_pre else False),
                                explicit_eps=frozenset({arg0_name}) if arg0_name else frozenset(),
                                wrapper_aliases=w_aliases,
                            )
                            if w_aliases and parent_live_defs is not None:
                                for new_rec in records[pre_recs_len:]:
                                    pwa = new_rec.pop("_pending_wrapper_aliases", None)
                                    if pwa:
                                        nid_a = alias_id_seq[0]
                                        alias_id_seq[0] -= 1
                                        pending_alias_recs[nid_a] = new_rec
                                        created_c.append((list(pwa), nid_a))
                                        for wa_n in pwa:
                                            parent_live_defs.setdefault(wa_n, set()).add(nid_a)
                                            if parent_exc_acc is not None and parent_exc_acc[1] is not None:
                                                parent_exc_acc[1].setdefault(wa_n, set()).add(nid_a)
                            else:
                                for new_rec in records[pre_recs_len:]:
                                    new_rec.pop("_pending_wrapper_aliases", None)
                            embedded_call_cache[c_key] = created_c
                            # Verify explicitly named literal entrypoint is DEFINITELY bound in embedded source (kills R11 P1-12 & R12 P1-10!)
                            if arg0_name and arg0_name not in def_bound_child:
                                qual = "conditionally/ambiguously bound or unbound" if arg0_name in maybe_bound_child else "missing"
                                embedded_errors.append(
                                    f"{qual} explicit entrypoint {arg0_name!r} in embedded source at {child_origin}; entrypoint inspection incomplete"
                                )
                        except (SyntaxError, UnicodeEncodeError, ValueError) as exc:
                            embedded_call_cache[c_key] = created_c
                            emb_msg = f"{exc.msg} (line {exc.lineno})" if isinstance(exc, SyntaxError) else f"{type(exc).__name__}: {exc}"
                            embedded_errors.append(
                                f"embedded parse error in {child_origin}: {emb_msg}"
                            )
                    else:
                        # Dynamic/non-literal source cannot be statically inspected -> record embedded error (kills R9 P1-05!)
                        embedded_errors.append(
                            f"dynamic or non-literal embedded source in {child_origin}; source inspection incomplete"
                        )

        # Import control-flow helpers right above `_walk_stmt_list` already handled inside `_walk_source` top
        _try_types: tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)

        def _collect_nested_scope_lines(fn_body: list[ast.stmt], parent_hdr_ln: int = 1) -> set[int]:
            excl: set[int] = set()
            st_stack: list[ast.AST] = list(fn_body)
            while st_stack:
                cur_n = st_stack.pop()
                if isinstance(cur_n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    # Include decorator lines AND contiguous leading comment lines above nested defs/classes so nested `# Source:` notes never leak to parent! (Kills R13 P2-07 & R16 P2-07!)
                    dec_lns = [int(getattr(d, "lineno", getattr(cur_n, "lineno", 1))) for d in (getattr(cur_n, "decorator_list", None) or ())]
                    s_l = min([int(getattr(cur_n, "lineno", 1))] + dec_lns)
                    e_l = int(getattr(cur_n, "end_lineno", s_l))
                    excl.update(range(s_l, e_l + 1))
                    prev_ln = s_l - 1
                    while prev_ln > parent_hdr_ln and 1 <= prev_ln <= len(src_lines):
                        s_raw = src_lines[prev_ln - 1].strip()
                        if s_raw == "" or s_raw.startswith("#"):
                            excl.add(prev_ln)
                            prev_ln -= 1
                        else:
                            break
                    continue
                st_stack.extend(ast.iter_child_nodes(cur_n))
            return excl

        local_records: list[dict[str, Any]] = []
        rec_idx_by_id: dict[int, int] = {}

        def _copy_live_rec(ld: dict[str, set[int]] | None) -> dict[str, set[int]] | None:
            if ld is None:
                return None
            return {k: set(v) for k, v in ld.items() if v}

        def _merge_live_rec(dicts: list[dict[str, set[int]]]) -> dict[str, set[int]]:
            out_ld: dict[str, set[int]] = {}
            for d in dicts:
                for k, idxs in d.items():
                    if idxs:
                        out_ld.setdefault(k, set()).update(idxs)
            return out_ld

        def _merge_into_live_rec(dst: dict[str, set[int]], src: dict[str, set[int]]) -> None:
            for k, idxs in src.items():
                if idxs:
                    dst.setdefault(k, set()).update(idxs)

        def _exc_acc_new(b_defs: set[str], l_defs: dict[str, set[int]] | None) -> list[Any]:
            return [set(b_defs), _copy_live_rec(l_defs) if l_defs is not None else None]

        def _exc_acc_fold(dst: list[Any] | None, src: list[Any] | None) -> None:
            if dst is not None and src is not None:
                dst[0].intersection_update(src[0])
                if dst[1] is not None and src[1] is not None:
                    _merge_into_live_rec(dst[1], src[1])

        def _exc_acc_sync(acc: list[Any] | None, b_defs: set[str], l_defs: dict[str, set[int]] | None) -> None:
            if acc is not None:
                acc[0].intersection_update(b_defs)
                if acc[1] is not None and l_defs is not None:
                    _merge_into_live_rec(acc[1], l_defs)

        def _kill_rec_bound_and_live(
            b_defs: set[str],
            l_defs: dict[str, set[int]] | None,
            names: Any,
            exc_acc: list[Any] | None = None,
        ) -> None:
            if not names:
                return
            if isinstance(names, tuple):
                def_n, may_n = names
                if def_n:
                    b_defs.difference_update(def_n)
                    if l_defs is not None:
                        for _nm in def_n:
                            l_defs.pop(_nm, None)
                    if exc_acc is not None:
                        exc_acc[0].difference_update(def_n)
                if may_n:
                    b_defs.difference_update(may_n)
                    if exc_acc is not None:
                        exc_acc[0].difference_update(may_n)
                return
            b_defs.difference_update(names)
            if l_defs is not None:
                for _nm in names:
                    l_defs.pop(_nm, None)
            if exc_acc is not None:
                exc_acc[0].difference_update(names)

        def _walk_stmt_list(
            stmts: list[ast.stmt],
            *,
            initial_prev_end: int,
            is_module_top: bool,
            collect_findings: bool = True,
            bound_defs: set[str],
            maybe_defs: set[str],
            live_defs: dict[str, set[int]] | None = None,
            exc_acc: list[Any] | None = None,
            break_snaps: list[set[str]] | None = None,
            cont_snaps: list[set[str]] | None = None,
            break_lives: list[dict[str, set[int]]] | None = None,
            cont_lives: list[dict[str, set[int]]] | None = None,
            scope_allow_rng: bool = allow_rng_mod,
            scope_allow_tl_rng: bool = allow_tl_rng_mod,
            scope_shadowed_eager: frozenset[str] = shadowed_eager_mod,
            alias_cache_only: bool = False,
        ) -> bool:
            def _walrus(n: ast.AST | None, *, expand_gen: bool = False) -> tuple[set[str], set[str]]:
                return _ast_expr_walrus_split(
                    n,
                    allow_builtin_range=scope_allow_rng,
                    allow_tl_range=scope_allow_tl_rng,
                    expand_top_genexp=expand_gen,
                    shadowed_eager=scope_shadowed_eager,
                )

            def _nested_fn_flags(fn_st: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool, frozenset[str]]:
                p_nms = {
                    a.arg
                    for a in (
                        list(fn_st.args.posonlyargs)
                        + list(fn_st.args.args)
                        + list(fn_st.args.kwonlyargs)
                        + ([fn_st.args.vararg] if fn_st.args.vararg else [])
                        + ([fn_st.args.kwarg] if fn_st.args.kwarg else [])
                    )
                }
                fr, ftl = _ast_scope_range_flags(fn_st.body, extra_bound_names=p_nms)
                fse = scope_shadowed_eager | _ast_scope_shadowed_eager(fn_st.body, extra_bound_names=p_nms)
                return bool(scope_allow_rng and fr), bool(scope_allow_tl_rng and ftl), fse

            prev_end = initial_prev_end
            for stmt in stmts:
                start_ln = int(getattr(stmt, "lineno", 1))
                start_col = int(getattr(stmt, "col_offset", 0))
                end_ln = int(getattr(stmt, "end_lineno", start_ln))
                pre_notes, pre_trunc = _preceding_notes(cmap, start_ln, prev_end, src_lines=src_lines, stmt_col=start_col)
                prev_end = end_ln

                def _count_emb_in(e_n: ast.AST | None) -> int:
                    if e_n is None:
                        return 0
                    return sum(
                        1
                        for node in _iter_reachable_ast_nodes(e_n, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng, shadowed_eager=scope_shadowed_eager)
                        if (
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Attribute)
                            and node.func.attr == "triton"
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "async_compile"
                        )
                    )

                def _stmt_hdr_emb_count(st_n: ast.stmt) -> int:
                    if isinstance(st_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        return sum(_count_emb_in(d) for d in st_n.decorator_list) + _count_emb_in(st_n.args) + _count_emb_in(st_n.returns)
                    if isinstance(st_n, ast.ClassDef):
                        return sum(_count_emb_in(d) for d in st_n.decorator_list) + sum(_count_emb_in(b) for b in st_n.bases) + sum(_count_emb_in(kw) for kw in st_n.keywords)
                    if isinstance(st_n, ast.Assign):
                        return _count_emb_in(st_n.value) + sum(_count_emb_in(t) for t in st_n.targets)
                    if isinstance(st_n, ast.AnnAssign):
                        return _count_emb_in(st_n.annotation) + _count_emb_in(st_n.target) + (_count_emb_in(st_n.value) if st_n.value is not None else 0)
                    if isinstance(st_n, ast.Assert):
                        return _count_emb_in(st_n.test) + (_count_emb_in(st_n.msg) if _ast_static_truth(st_n.test) is not True else 0)
                    if isinstance(st_n, (ast.With, ast.AsyncWith)):
                        return sum(_count_emb_in(it.context_expr) + _count_emb_in(it.optional_vars) for it in st_n.items)
                    if isinstance(st_n, (ast.For, ast.AsyncFor)):
                        return _count_emb_in(st_n.iter) + (
                            _count_emb_in(st_n.target)
                            if not _ast_iter_is_definitely_empty(st_n.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng)
                            else 0
                        )
                    return _count_emb_in(st_n)

                stmt_uniq_pre = _stmt_hdr_emb_count(stmt) == 1 if collect_findings else False

                def _scan_e(n: ast.AST, *, cache_only: bool = False) -> None:
                    _scan_expr_embedded_calls(
                        n,
                        pre_notes,
                        pre_trunc,
                        cur_origin,
                        allow_rng=scope_allow_rng,
                        allow_tl_rng=scope_allow_tl_rng,
                        shadowed_eager=scope_shadowed_eager,
                        uniq_stmt_pre=stmt_uniq_pre,
                        parent_live_defs=live_defs if is_module_top else None,
                        parent_exc_acc=exc_acc if is_module_top else None,
                        cache_only=cache_only,
                    )

                if isinstance(stmt, ast.Break):
                    if is_module_top and break_snaps is not None:
                        break_snaps.append(set(bound_defs))
                    if is_module_top and break_lives is not None and live_defs is not None:
                        break_lives.append(_copy_live_rec(live_defs) or {})
                    return False
                if isinstance(stmt, ast.Continue):
                    if is_module_top and cont_snaps is not None:
                        cont_snaps.append(set(bound_defs))
                    if is_module_top and cont_lives is not None and live_defs is not None:
                        cont_lives.append(_copy_live_rec(live_defs) or {})
                    return False
                if isinstance(stmt, (ast.Return, ast.Raise)):
                    if isinstance(stmt, ast.Return):
                        if stmt.value is not None:
                            if is_module_top:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                            if collect_findings:
                                _scan_e(stmt.value)
                    else:
                        if stmt.exc is not None:
                            if is_module_top:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.exc), exc_acc)
                            if collect_findings:
                                _scan_e(stmt.exc)
                        if stmt.cause is not None:
                            if is_module_top:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.cause), exc_acc)
                            if collect_findings:
                                _scan_e(stmt.cause)
                    return False
                if isinstance(stmt, ast.Assert):
                    tv_a = _ast_static_truth(stmt.test)
                    if is_module_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.test), exc_acc)
                        if stmt.msg is not None and tv_a is not True:
                            w_msg_def, w_msg_may = _walrus(stmt.msg)
                            w_msg_all = w_msg_def | w_msg_may
                            if exc_acc is not None and w_msg_all:
                                exc_acc[0].difference_update(w_msg_all)
                    if collect_findings:
                        _scan_e(stmt.test)
                        if stmt.msg is not None and tv_a is not True:
                            _scan_e(stmt.msg)
                    if tv_a is False:
                        return False
                    continue

                if isinstance(stmt, ast.FunctionDef) and is_module_top:
                    for dec in stmt.decorator_list:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(dec), exc_acc)
                    _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.args), exc_acc)
                    if stmt.returns is not None:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.returns), exc_acc)
                    is_ep = _is_triton_def_ast(stmt) or (stmt.name in explicit_eps)
                    if is_ep:
                        bound_defs.add(stmt.name)
                        maybe_defs.add(stmt.name)
                        stmt_id = id(stmt)
                        if stmt_id not in rec_idx_by_id:
                            notes = list(outer_pre_notes) if (stmt.name in explicit_eps or not explicit_eps) else []
                            trunc = bool(outer_trunc) if notes else False
                            for n in pre_notes:
                                if n not in notes:
                                    notes.append(n)
                            trunc = trunc or pre_trunc
                            nested_excl = _collect_nested_scope_lines(stmt.body, int(getattr(stmt, "lineno", start_ln)))
                            for ln_no in range(start_ln, end_ln + 1):
                                if ln_no in nested_excl:
                                    continue
                                if ln_no in cmap and cmap[ln_no] not in notes:
                                    notes.append(cmap[ln_no])
                            if len(notes) > 16:
                                notes = notes[:16]
                                trunc = True
                            knames = [stmt.name]
                            pend_wa = [wa for wa in wrapper_aliases if wa not in knames] if (stmt.name in explicit_eps and wrapper_aliases) else []
                            rec_idx_by_id[stmt_id] = len(local_records)
                            rec_d: dict[str, Any] = {
                                "kernel_names": knames,
                                "primary_name": stmt.name,
                                "origin": f"{cur_origin}:{stmt.name}@L{start_ln}C{start_col}",
                                "notes": notes,
                                "notes_truncated": trunc,
                            }
                            if pend_wa:
                                rec_d["_pending_wrapper_aliases"] = pend_wa
                            local_records.append(rec_d)
                        if live_defs is not None:
                            idx_cur_r = rec_idx_by_id[stmt_id]
                            live_defs[stmt.name] = {idx_cur_r}
                            if exc_acc is not None and exc_acc[1] is not None:
                                exc_acc[1].setdefault(stmt.name, set()).add(idx_cur_r)
                    else:
                        # Non-Triton def shadows any prior Triton kernel definition of the same name (kills R15 P2-06!).
                        _kill_rec_bound_and_live(bound_defs, live_defs, {stmt.name}, exc_acc)
                    if collect_findings:
                        for dec in stmt.decorator_list:
                            _scan_e(dec)
                        _scan_e(stmt.args)
                        if stmt.returns is not None:
                            _scan_e(stmt.returns)
                        sub_rng, sub_tl, sub_se = _nested_fn_flags(stmt)
                        _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=False, collect_findings=True, bound_defs=set(), maybe_defs=set(), scope_allow_rng=sub_rng, scope_allow_tl_rng=sub_tl, scope_shadowed_eager=sub_se)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if is_module_top:
                        for dec in stmt.decorator_list:
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(dec), exc_acc)
                        if isinstance(stmt, ast.ClassDef):
                            for base_e in stmt.bases:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(base_e), exc_acc)
                            for kw_e in stmt.keywords:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(kw_e), exc_acc)
                        else:
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.args), exc_acc)
                            if stmt.returns is not None:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.returns), exc_acc)
                        _kill_rec_bound_and_live(bound_defs, live_defs, {stmt.name}, exc_acc)
                        if isinstance(stmt, ast.ClassDef):
                            _kill_rec_bound_and_live(
                                bound_defs,
                                live_defs,
                                _ast_class_global_killed_split(stmt, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng),
                                exc_acc,
                            )
                    if collect_findings:
                        for dec in stmt.decorator_list:
                            _scan_e(dec)
                        if isinstance(stmt, ast.ClassDef):
                            for base_e in stmt.bases:
                                _scan_e(base_e)
                            for kw_e in stmt.keywords:
                                _scan_e(kw_e)
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _scan_e(stmt.args)
                            if stmt.returns is not None:
                                _scan_e(stmt.returns)
                    if stmt.body and (collect_findings or isinstance(stmt, ast.ClassDef)):
                        if isinstance(stmt, ast.ClassDef):
                            cr, ctl = _ast_scope_range_flags(stmt.body)
                            sub_rng, sub_tl = bool(scope_allow_rng and cr), bool(scope_allow_tl_rng and ctl)
                            sub_se = scope_shadowed_eager | _ast_scope_shadowed_eager(stmt.body)
                        else:
                            sub_rng, sub_tl, sub_se = _nested_fn_flags(stmt)
                        ft_cls = _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=False, collect_findings=collect_findings, bound_defs=set(), maybe_defs=set(), scope_allow_rng=sub_rng, scope_allow_tl_rng=sub_tl, scope_shadowed_eager=sub_se)
                        if isinstance(stmt, ast.ClassDef) and not ft_cls:
                            return False
                elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    if is_module_top:
                        imp_names, is_star = _ast_import_bound_names(stmt)
                        if is_star:
                            bound_defs.clear()
                            if exc_acc is not None:
                                exc_acc[0].clear()
                            if live_defs is not None:
                                live_defs.clear()
                        else:
                            _kill_rec_bound_and_live(bound_defs, live_defs, imp_names, exc_acc)
                elif isinstance(stmt, ast.Delete):
                    if is_module_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt), exc_acc)
                        for dt in stmt.targets:
                            _kill_rec_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(dt), exc_acc)
                    if collect_findings:
                        _scan_e(stmt)
                elif isinstance(stmt, ast.Assign):
                    if is_module_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                        for tgt in stmt.targets:
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(tgt), exc_acc)
                            _kill_rec_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(tgt), exc_acc)
                    if collect_findings or (is_module_top and alias_cache_only):
                        _scan_e(stmt, cache_only=not collect_findings)
                elif isinstance(stmt, ast.AnnAssign):
                    if is_module_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.annotation), exc_acc)
                        if stmt.value is not None:
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.target), exc_acc)
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                            _kill_rec_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(stmt.target), exc_acc)
                        elif isinstance(stmt.target, ast.Attribute):
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.target.value), exc_acc)
                        elif isinstance(stmt.target, ast.Subscript):
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.target.value), exc_acc)
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.target.slice), exc_acc)
                    if collect_findings:
                        _scan_e(stmt)
                elif isinstance(stmt, ast.AugAssign):
                    if is_module_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.target), exc_acc)
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.value), exc_acc)
                        _kill_rec_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(stmt.target), exc_acc)
                    if collect_findings:
                        _scan_e(stmt)
                elif isinstance(stmt, ast.If):
                    keep_top = bool(is_module_top)
                    if keep_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.test), exc_acc)
                    if collect_findings:
                        _scan_e(stmt.test)
                    t_val = _ast_static_truth(stmt.test)
                    last_suite_end = int(getattr(stmt.body[-1], "end_lineno", start_ln)) if stmt.body else start_ln
                    if t_val is True:
                        if not _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bound_defs, maybe_defs=maybe_defs, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only):
                            return False
                    elif t_val is False:
                        if stmt.orelse and not _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bound_defs, maybe_defs=maybe_defs, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only):
                            return False
                    else:
                        b_then = set(bound_defs)
                        b_else = set(bound_defs)
                        l_then = _copy_live_rec(live_defs)
                        l_else = _copy_live_rec(live_defs)
                        ft_t = _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=b_then, maybe_defs=maybe_defs, live_defs=l_then, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        ft_e = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=b_else, maybe_defs=maybe_defs, live_defs=l_else, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only) if stmt.orelse else True
                        ft_exits = ([b_then] if ft_t else []) + ([b_else] if ft_e else [])
                        if not ft_exits:
                            return False
                        if keep_top:
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*ft_exits))
                            if live_defs is not None:
                                merged_if = _merge_live_rec(([l_then] if (ft_t and l_then is not None) else []) + ([l_else] if (ft_e and l_else is not None) else []))
                                live_defs.clear()
                                live_defs.update(merged_if)
                elif isinstance(stmt, ast.While):
                    keep_top = bool(is_module_top)
                    test_walrus = _walrus(stmt.test)
                    if keep_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, test_walrus, exc_acc)
                    if collect_findings:
                        _scan_e(stmt.test)
                    t_val = _ast_static_truth(stmt.test)
                    last_suite_end = int(getattr(stmt.body[-1], "end_lineno", start_ln)) if stmt.body else start_ln
                    if t_val is False:
                        if stmt.orelse and not _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bound_defs, maybe_defs=maybe_defs, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only):
                            return False
                    else:
                        if keep_top:
                            entry_b = set(bound_defs)
                            entry_l = _copy_live_rec(live_defs) if live_defs is not None else None
                            hdr_b = set(entry_b)
                            hdr_l = _copy_live_rec(entry_l)
                            pass_idx = 0
                            while True:
                                b_loop = set(hdr_b)
                                l_loop = _copy_live_rec(hdr_l)
                                l_brks: list[set[str]] = []
                                l_conts: list[set[str]] = []
                                l_brk_ls: list[dict[str, set[int]]] = []
                                l_cont_ls: list[dict[str, set[int]]] = []
                                pass_exc_acc = exc_acc if pass_idx == 0 else None
                                ft_l = _walk_stmt_list(
                                    stmt.body,
                                    initial_prev_end=start_ln,
                                    is_module_top=True,
                                    collect_findings=bool(collect_findings and pass_idx == 0),
                                    bound_defs=b_loop,
                                    maybe_defs=maybe_defs,
                                    live_defs=l_loop,
                                    exc_acc=pass_exc_acc,
                                    break_snaps=l_brks,
                                    cont_snaps=l_conts,
                                    break_lives=l_brk_ls,
                                    cont_lives=l_cont_ls,
                                    scope_allow_rng=scope_allow_rng,
                                    scope_allow_tl_rng=scope_allow_tl_rng,
                                    scope_shadowed_eager=scope_shadowed_eager,
                                    alias_cache_only=bool(alias_cache_only or pass_idx > 0),
                                )
                                back_b_pool = ([b_loop] if ft_l else []) + l_conts
                                next_hdr_b = set(hdr_b)
                                if back_b_pool:
                                    next_hdr_b = hdr_b & set.intersection(*([entry_b] + back_b_pool))
                                next_hdr_b.difference_update(test_walrus[0] | test_walrus[1])
                                next_hdr_l = _copy_live_rec(hdr_l)
                                if next_hdr_l is not None:
                                    back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + l_cont_ls
                                    if back_l_pool:
                                        next_hdr_l = _merge_live_rec(([entry_l] if entry_l is not None else []) + [next_hdr_l] + back_l_pool)
                                        for _wn in test_walrus[0]:
                                            next_hdr_l.pop(_wn, None)
                                if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                                    break
                                hdr_b = next_hdr_b
                                hdr_l = next_hdr_l
                                pass_idx += 1
                            if pass_idx > 0:
                                _exc_acc_sync(exc_acc, hdr_b, hdr_l)
                            normal_state = set(hdr_b)
                            exit_states = list(l_brks)
                            exit_lives = list(l_brk_ls)
                            if stmt.orelse and t_val is not True:
                                b_else = set(normal_state)
                                l_else = _copy_live_rec(hdr_l)
                                ft_e = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=True, collect_findings=collect_findings, bound_defs=b_else, maybe_defs=maybe_defs, live_defs=l_else, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                                if ft_e:
                                    exit_states.append(b_else)
                                    if l_else is not None:
                                        exit_lives.append(l_else)
                            elif t_val is not True:
                                exit_states.append(normal_state)
                                if hdr_l is not None:
                                    exit_lives.append(hdr_l)
                            if not exit_states:
                                return False
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*exit_states))
                            if live_defs is not None:
                                merged_w = _merge_live_rec(exit_lives)
                                live_defs.clear()
                                live_defs.update(merged_w)
                        else:
                            _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=False, collect_findings=collect_findings, bound_defs=set(), maybe_defs=maybe_defs, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                            ft_e = True
                            if stmt.orelse and t_val is not True:
                                ft_e = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=False, collect_findings=collect_findings, bound_defs=set(), maybe_defs=maybe_defs, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                            if (t_val is True or not ft_e) and not _ast_body_may_break(stmt.body, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng):
                                return False
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    keep_top = bool(is_module_top)
                    if keep_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.iter, expand_gen=True), exc_acc)
                    if collect_findings:
                        if isinstance(stmt.iter, ast.GeneratorExp):
                            for ch_g in _comp_reachable_children(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng, shadowed_eager=scope_shadowed_eager):
                                _scan_e(ch_g)
                        else:
                            _scan_e(stmt.iter)
                    last_suite_end = int(getattr(stmt.body[-1], "end_lineno", start_ln)) if stmt.body else start_ln
                    if _ast_iter_is_definitely_empty(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng):
                        if stmt.orelse and not _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bound_defs, maybe_defs=maybe_defs, live_defs=live_defs, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only):
                            return False
                        continue
                    if collect_findings:
                        _scan_e(stmt.target)
                    tgt_w_def, tgt_w_may = _walrus(stmt.target)
                    tgt_kill = (_ast_assigned_name_ids(stmt.target) | tgt_w_def, tgt_w_may)
                    tgt_kill_all = tgt_kill[0] | tgt_kill[1]
                    if keep_top:
                        entry_b = set(bound_defs)
                        entry_l = _copy_live_rec(live_defs) if live_defs is not None else None
                        iter_nonempty = _ast_iter_is_definitely_nonempty(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng)
                        if iter_nonempty:
                            b0 = set(entry_b)
                            l0 = _copy_live_rec(entry_l)
                            _kill_rec_bound_and_live(b0, l0, tgt_kill, exc_acc)
                            b0_start = set(b0)
                            l0_start = _copy_live_rec(l0)
                            l_brks = []
                            l_conts = []
                            l_brk_ls = []
                            l_cont_ls = []
                            ft0 = _walk_stmt_list(
                                stmt.body,
                                initial_prev_end=start_ln,
                                is_module_top=True,
                                collect_findings=collect_findings,
                                bound_defs=b0,
                                maybe_defs=maybe_defs,
                                live_defs=l0,
                                exc_acc=exc_acc,
                                break_snaps=l_brks,
                                cont_snaps=l_conts,
                                break_lives=l_brk_ls,
                                cont_lives=l_cont_ls,
                                scope_allow_rng=scope_allow_rng,
                                scope_allow_tl_rng=scope_allow_tl_rng,
                                scope_shadowed_eager=scope_shadowed_eager,
                                alias_cache_only=alias_cache_only,
                            )
                            b_step_pool = ([b0] if ft0 else []) + l_conts
                            l_step_pool = ([l0] if (ft0 and l0 is not None) else []) + l_cont_ls
                            normal_reached = bool(b_step_pool)
                            if b_step_pool:
                                seed_b = set.intersection(*b_step_pool)
                                seed_l = _merge_live_rec(l_step_pool) if entry_l is not None else None
                                hdr_b = set(seed_b)
                                hdr_l = _copy_live_rec(seed_l)
                                while True:
                                    b_loop = set(hdr_b)
                                    l_loop = _copy_live_rec(hdr_l)
                                    _kill_rec_bound_and_live(b_loop, l_loop, tgt_kill)
                                    if b_loop == b0_start and l_loop == l0_start:
                                        break
                                    pass_brks = []
                                    pass_conts = []
                                    pass_brk_ls = []
                                    pass_cont_ls = []
                                    ft_l = _walk_stmt_list(
                                        stmt.body,
                                        initial_prev_end=start_ln,
                                        is_module_top=True,
                                        collect_findings=False,
                                        bound_defs=b_loop,
                                        maybe_defs=maybe_defs,
                                        live_defs=l_loop,
                                        exc_acc=None,
                                        break_snaps=pass_brks,
                                        cont_snaps=pass_conts,
                                        break_lives=pass_brk_ls,
                                        cont_lives=pass_cont_ls,
                                        scope_allow_rng=scope_allow_rng,
                                        scope_allow_tl_rng=scope_allow_tl_rng,
                                        scope_shadowed_eager=scope_shadowed_eager,
                                        alias_cache_only=True,
                                    )
                                    l_brks.extend(pass_brks)
                                    l_brk_ls.extend(pass_brk_ls)
                                    back_b_pool = ([b_loop] if ft_l else []) + pass_conts
                                    next_hdr_b = hdr_b & set.intersection(*([seed_b] + back_b_pool)) if back_b_pool else set(hdr_b)
                                    next_hdr_l = _copy_live_rec(hdr_l)
                                    if next_hdr_l is not None:
                                        back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + pass_cont_ls
                                        if back_l_pool:
                                            next_hdr_l = _merge_live_rec(([seed_l] if seed_l is not None else []) + [next_hdr_l] + back_l_pool)
                                    if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                                        break
                                    hdr_b = next_hdr_b
                                    hdr_l = next_hdr_l
                            else:
                                hdr_b = set()
                                hdr_l = {} if entry_l is not None else None
                            normal_state = set(hdr_b)
                            exit_states = list(l_brks)
                            exit_lives = list(l_brk_ls)
                            if normal_reached:
                                if stmt.orelse:
                                    b_else = set(normal_state)
                                    l_else = _copy_live_rec(hdr_l)
                                    ft_e = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=True, collect_findings=collect_findings, bound_defs=b_else, maybe_defs=maybe_defs, live_defs=l_else, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                                    if ft_e:
                                        exit_states.append(b_else)
                                        if l_else is not None:
                                            exit_lives.append(l_else)
                                else:
                                    exit_states.append(normal_state)
                                    if hdr_l is not None:
                                        exit_lives.append(hdr_l)
                        else:
                            hdr_b = set(entry_b)
                            hdr_l = _copy_live_rec(entry_l)
                            pass_idx = 0
                            while True:
                                b_loop = set(hdr_b)
                                l_loop = _copy_live_rec(hdr_l)
                                pass_exc_acc = exc_acc if pass_idx == 0 else None
                                _kill_rec_bound_and_live(b_loop, l_loop, tgt_kill, pass_exc_acc)
                                l_brks = []
                                l_conts = []
                                l_brk_ls = []
                                l_cont_ls = []
                                ft_l = _walk_stmt_list(
                                    stmt.body,
                                    initial_prev_end=start_ln,
                                    is_module_top=True,
                                    collect_findings=bool(collect_findings and pass_idx == 0),
                                    bound_defs=b_loop,
                                    maybe_defs=maybe_defs,
                                    live_defs=l_loop,
                                    exc_acc=pass_exc_acc,
                                    break_snaps=l_brks,
                                    cont_snaps=l_conts,
                                    break_lives=l_brk_ls,
                                    cont_lives=l_cont_ls,
                                    scope_allow_rng=scope_allow_rng,
                                    scope_allow_tl_rng=scope_allow_tl_rng,
                                    scope_shadowed_eager=scope_shadowed_eager,
                                    alias_cache_only=bool(alias_cache_only or pass_idx > 0),
                                )
                                back_b_pool = ([b_loop] if ft_l else []) + l_conts
                                next_hdr_b = set(hdr_b)
                                if back_b_pool:
                                    next_hdr_b = hdr_b & set.intersection(*([entry_b] + back_b_pool))
                                next_hdr_l = _copy_live_rec(hdr_l)
                                if next_hdr_l is not None:
                                    back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + l_cont_ls
                                    if back_l_pool:
                                        next_hdr_l = _merge_live_rec(([entry_l] if entry_l is not None else []) + [next_hdr_l] + back_l_pool)
                                if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                                    break
                                hdr_b = next_hdr_b
                                hdr_l = next_hdr_l
                                pass_idx += 1
                            if pass_idx > 0:
                                _exc_acc_sync(exc_acc, set(hdr_b) - tgt_kill_all, hdr_l)
                            normal_state = set(hdr_b)
                            exit_states = list(l_brks)
                            exit_lives = list(l_brk_ls)
                            if stmt.orelse:
                                b_else = set(normal_state)
                                l_else = _copy_live_rec(hdr_l)
                                ft_e = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=True, collect_findings=collect_findings, bound_defs=b_else, maybe_defs=maybe_defs, live_defs=l_else, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                                if ft_e:
                                    exit_states.append(b_else)
                                    if l_else is not None:
                                        exit_lives.append(l_else)
                            else:
                                exit_states.append(normal_state)
                                if hdr_l is not None:
                                    exit_lives.append(hdr_l)
                        if not exit_states:
                            return False
                        bound_defs.clear()
                        bound_defs.update(set.intersection(*exit_states))
                        if live_defs is not None:
                            merged_f = _merge_live_rec(exit_lives)
                            live_defs.clear()
                            live_defs.update(merged_f)
                    else:
                        ft_b_else = _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=False, collect_findings=collect_findings, bound_defs=set(), maybe_defs=maybe_defs, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        may_brk_else, may_cont_else, _ = _ast_stmts_exit_info(stmt.body, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng)
                        body_adv_else = ft_b_else or may_cont_else
                        if _ast_iter_is_definitely_nonempty(stmt.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng) and not body_adv_else:
                            if not may_brk_else:
                                return False
                            continue
                        if stmt.orelse:
                            ft_e = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=False, collect_findings=collect_findings, bound_defs=set(), maybe_defs=maybe_defs, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                            if not ft_e and not may_brk_else:
                                return False
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    keep_top = bool(is_module_top)
                    for item in stmt.items:
                        if keep_top:
                            _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(item.context_expr), exc_acc)
                        if collect_findings:
                            _scan_e(item.context_expr)
                        if item.optional_vars is not None:
                            if collect_findings:
                                _scan_e(item.optional_vars)
                            if keep_top:
                                _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(item.optional_vars), exc_acc)
                                _kill_rec_bound_and_live(bound_defs, live_defs, _ast_assigned_name_ids(item.optional_vars), exc_acc)
                    if stmt.body:
                        w_acc = _exc_acc_new(bound_defs, live_defs) if keep_top else None
                        ft_w = _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bound_defs, maybe_defs=maybe_defs, live_defs=live_defs, exc_acc=w_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        if keep_top and w_acc is not None:
                            _exc_acc_fold(exc_acc, w_acc)
                            b_cands = ([set(bound_defs)] if ft_w else []) + [w_acc[0]]
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*b_cands))
                            if live_defs is not None and w_acc[1] is not None:
                                l_cands = ([_copy_live_rec(live_defs) or {}] if ft_w else []) + [w_acc[1]]
                                merged_wl = _merge_live_rec(l_cands)
                                live_defs.clear()
                                live_defs.update(merged_wl)
                        elif (not keep_top) and (not ft_w) and _with_body_returns_cleanly(stmt.body):
                            return False
                elif isinstance(stmt, _try_types):
                    keep_top = bool(is_module_top)
                    has_fin = bool(stmt.finalbody)
                    last_suite_end = int(getattr(stmt.body[-1], "end_lineno", start_ln)) if stmt.body else start_ln
                    inner_brks = [] if (keep_top and has_fin and break_snaps is not None) else (break_snaps if keep_top else None)
                    inner_conts = [] if (keep_top and has_fin and cont_snaps is not None) else (cont_snaps if keep_top else None)
                    inner_brk_ls = [] if (keep_top and has_fin and break_lives is not None) else (break_lives if keep_top else None)
                    inner_cont_ls = [] if (keep_top and has_fin and cont_lives is not None) else (cont_lives if keep_top else None)
                    b_try = set(bound_defs)
                    l_try = _copy_live_rec(live_defs)
                    local_acc = _exc_acc_new(bound_defs, live_defs) if keep_top else None
                    ft_try = (
                        _walk_stmt_list(stmt.body, initial_prev_end=start_ln, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=b_try, maybe_defs=maybe_defs, live_defs=l_try, exc_acc=local_acc, break_snaps=inner_brks, cont_snaps=inner_conts, break_lives=inner_brk_ls, cont_lives=inner_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        if stmt.body
                        else True
                    )
                    if keep_top and ft_try and local_acc is not None:
                        _exc_acc_sync(local_acc, b_try, l_try)
                    if keep_top and not has_fin:
                        _exc_acc_fold(exc_acc, local_acc)
                    exc_entry = set(local_acc[0]) if (keep_top and local_acc is not None) else set()
                    exc_live_entry = _copy_live_rec(local_acc[1]) if (keep_top and local_acc is not None) else None
                    h_acc = local_acc if (keep_top and has_fin) else (exc_acc if keep_top else None)
                    if stmt.handlers:
                        h_exits: list[set[str]] = []
                        h_exit_ls: list[dict[str, set[int]]] = []
                        any_h_ft = False
                        h_type_b = set(exc_entry)
                        h_type_l = _copy_live_rec(exc_live_entry)
                        for h in stmt.handlers:
                            h_ln = int(getattr(h, "lineno", last_suite_end))
                            if getattr(h, "type", None) is not None:
                                if keep_top:
                                    _kill_rec_bound_and_live(h_type_b, h_type_l, _walrus(h.type), h_acc)
                                if collect_findings:
                                    _scan_e(h.type)
                            bh = set(h_type_b)
                            lh = _copy_live_rec(h_type_l)
                            h_nm = getattr(h, "name", None)
                            if keep_top and isinstance(h_nm, str):
                                _kill_rec_bound_and_live(bh, lh, {h_nm}, h_acc)
                            h_brks: list[set[str]] | None = [] if (keep_top and inner_brks is not None) else None
                            h_conts: list[set[str]] | None = [] if (keep_top and inner_conts is not None) else None
                            h_brk_ls: list[dict[str, set[int]]] | None = [] if (keep_top and inner_brk_ls is not None) else None
                            h_cont_ls: list[dict[str, set[int]]] | None = [] if (keep_top and inner_cont_ls is not None) else None
                            ft_h = _walk_stmt_list(h.body, initial_prev_end=h_ln, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bh, maybe_defs=maybe_defs, live_defs=lh, exc_acc=h_acc, break_snaps=h_brks, cont_snaps=h_conts, break_lives=h_brk_ls, cont_lives=h_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                            if keep_top and isinstance(h_nm, str):
                                _kill_rec_bound_and_live(bh, lh, {h_nm}, h_acc)
                                if h_brks is not None:
                                    for hb in h_brks:
                                        hb.discard(h_nm)
                                if h_conts is not None:
                                    for hc in h_conts:
                                        hc.discard(h_nm)
                                if h_brk_ls is not None:
                                    for hbl in h_brk_ls:
                                        hbl.pop(h_nm, None)
                                if h_cont_ls is not None:
                                    for hcl in h_cont_ls:
                                        hcl.pop(h_nm, None)
                            if inner_brks is not None and h_brks is not None:
                                inner_brks.extend(h_brks)
                            if inner_conts is not None and h_conts is not None:
                                inner_conts.extend(h_conts)
                            if inner_brk_ls is not None and h_brk_ls is not None:
                                inner_brk_ls.extend(h_brk_ls)
                            if inner_cont_ls is not None and h_cont_ls is not None:
                                inner_cont_ls.extend(h_cont_ls)
                            if ft_h:
                                any_h_ft = True
                                if keep_top:
                                    h_exits.append(bh)
                                    if lh is not None:
                                        h_exit_ls.append(lh)
                            h_end = int(getattr(h.body[-1], "end_lineno", h_ln)) if h.body else h_ln
                            last_suite_end = max(last_suite_end, h_end)
                        ft_else = False
                        if stmt.orelse and ft_try:
                            ft_else = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=b_try, maybe_defs=maybe_defs, live_defs=l_try, exc_acc=h_acc, break_snaps=inner_brks, cont_snaps=inner_conts, break_lives=inner_brk_ls, cont_lives=inner_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        elif not stmt.orelse:
                            ft_else = ft_try
                        if stmt.orelse:
                            last_suite_end = max(last_suite_end, int(getattr(stmt.orelse[-1], "end_lineno", last_suite_end)))
                        if keep_top and ft_else:
                            h_exits.append(b_try)
                            if l_try is not None:
                                h_exit_ls.append(l_try)
                        ft_overall = bool(ft_else or any_h_ft)
                        if keep_top and h_exits:
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*h_exits))
                            if live_defs is not None:
                                merged_h = _merge_live_rec(h_exit_ls)
                                live_defs.clear()
                                live_defs.update(merged_h)
                    else:
                        ft_else = False
                        if stmt.orelse and ft_try:
                            ft_else = _walk_stmt_list(stmt.orelse, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=b_try, maybe_defs=maybe_defs, live_defs=l_try, exc_acc=h_acc, break_snaps=inner_brks, cont_snaps=inner_conts, break_lives=inner_brk_ls, cont_lives=inner_cont_ls, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        elif not stmt.orelse:
                            ft_else = ft_try
                        if stmt.orelse:
                            last_suite_end = max(last_suite_end, int(getattr(stmt.orelse[-1], "end_lineno", last_suite_end)))
                        ft_overall = ft_else
                        if keep_top and ft_overall:
                            bound_defs.clear()
                            bound_defs.update(b_try)
                            if live_defs is not None and l_try is not None:
                                live_defs.clear()
                                live_defs.update(l_try)
                    if stmt.finalbody:
                        fin_in = set(bound_defs) if (keep_top and ft_overall) else set(exc_entry)
                        fin_live = _copy_live_rec(live_defs) if (keep_top and ft_overall and live_defs is not None) else _copy_live_rec(exc_live_entry)
                        local_fin_snap = (
                            [set(local_acc[0]), _copy_live_rec(local_acc[1])]
                            if (keep_top and exc_acc is not None and local_acc is not None and (local_acc[0] != fin_in or local_acc[1] != fin_live))
                            else None
                        )
                        ft_fin = _walk_stmt_list(stmt.finalbody, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=fin_in, maybe_defs=maybe_defs, live_defs=fin_live, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                        if keep_top and ft_fin and exc_acc is not None:
                            _exc_acc_sync(exc_acc, fin_in, fin_live)
                        if keep_top:
                            def _run_rec_finally_pending(pending_b: list[set[str]] | None, out_b: list[set[str]] | None, out_l: list[dict[str, set[int]]] | None, pending_l: list[dict[str, set[int]]] | None = None, out_acc: list[Any] | None = None) -> None:
                                if not pending_b and not pending_l:
                                    return
                                n_items = max(len(pending_b or ()), len(pending_l or ()))
                                seen_p: set[frozenset[str]] = set()
                                for idx_p in range(n_items):
                                    sb = set(pending_b[idx_p]) if (pending_b is not None and idx_p < len(pending_b)) else set()
                                    sl = _copy_live_rec(pending_l[idx_p]) if (pending_l is not None and idx_p < len(pending_l)) else (_copy_live_rec(exc_live_entry) if live_defs is not None else None)
                                    sig_p = frozenset(sb)
                                    if sig_p in seen_p and sl is None:
                                        continue
                                    seen_p.add(sig_p)
                                    fb_out: list[set[str]] | None = [] if break_snaps is not None else None
                                    fc_out: list[set[str]] | None = [] if cont_snaps is not None else None
                                    fbl_out: list[dict[str, set[int]]] | None = [] if break_lives is not None else None
                                    fcl_out: list[dict[str, set[int]]] | None = [] if cont_lives is not None else None
                                    f_acc = _exc_acc_new(sb, sl) if out_acc is not None else None
                                    ft_p = _walk_stmt_list(stmt.finalbody, initial_prev_end=last_suite_end, is_module_top=True, collect_findings=False, bound_defs=sb, maybe_defs=maybe_defs, live_defs=sl, exc_acc=f_acc, break_snaps=fb_out, cont_snaps=fc_out, break_lives=fbl_out, cont_lives=fcl_out, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=True)
                                    if break_snaps is not None and fb_out:
                                        break_snaps.extend(fb_out)
                                    if cont_snaps is not None and fc_out:
                                        cont_snaps.extend(fc_out)
                                    if break_lives is not None and fbl_out:
                                        break_lives.extend(fbl_out)
                                    if cont_lives is not None and fcl_out:
                                        cont_lives.extend(fcl_out)
                                    if out_acc is not None:
                                        _exc_acc_fold(out_acc, f_acc)
                                    if ft_p:
                                        if out_b is not None:
                                            out_b.append(sb)
                                        if out_l is not None and sl is not None:
                                            out_l.append(sl)
                                        if out_acc is not None:
                                            _exc_acc_sync(out_acc, sb, sl)

                            _run_rec_finally_pending(inner_brks, break_snaps, break_lives, inner_brk_ls, out_acc=None)
                            _run_rec_finally_pending(inner_conts, cont_snaps, cont_lives, inner_cont_ls, out_acc=None)
                            if local_fin_snap is not None:
                                _run_rec_finally_pending([local_fin_snap[0]], None, None, [local_fin_snap[1]] if local_fin_snap[1] is not None else None, out_acc=exc_acc)
                        if not ft_fin or not ft_overall:
                            return False
                        if keep_top:
                            bound_defs.clear()
                            bound_defs.update(fin_in)
                            if live_defs is not None and fin_live is not None:
                                live_defs.clear()
                                live_defs.update(fin_live)
                    elif not ft_overall:
                        return False
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    keep_top = bool(is_module_top)
                    if keep_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt.subject), exc_acc)
                    if collect_findings:
                        _scan_e(stmt.subject)
                    last_suite_end = start_ln
                    cur_b = set(bound_defs)
                    cur_l = _copy_live_rec(live_defs)
                    c_bounds: list[set[str]] = []
                    c_lives: list[dict[str, set[int]]] = []
                    any_c_ft = False
                    has_irref = False
                    for mc in stmt.cases:
                        pat_names = _ast_match_pattern_names(mc.pattern) if keep_top else set()
                        guard_node = getattr(mc, "guard", None)
                        guard_walrus = _walrus(guard_node) if (keep_top and guard_node is not None) else (set(), set())
                        if guard_node is not None and collect_findings:
                            _scan_e(guard_node)
                        bc = set(cur_b)
                        lc = _copy_live_rec(cur_l)
                        if keep_top:
                            _kill_rec_bound_and_live(bc, lc, pat_names, exc_acc)
                            _kill_rec_bound_and_live(bc, lc, guard_walrus, exc_acc)
                        gtv = _ast_static_truth(guard_node)
                        if gtv is not False:
                            ft_c = _walk_stmt_list(mc.body, initial_prev_end=last_suite_end, is_module_top=keep_top, collect_findings=collect_findings, bound_defs=bc, maybe_defs=maybe_defs, live_defs=lc, exc_acc=exc_acc, break_snaps=break_snaps, cont_snaps=cont_snaps, break_lives=break_lives, cont_lives=cont_lives, scope_allow_rng=scope_allow_rng, scope_allow_tl_rng=scope_allow_tl_rng, scope_shadowed_eager=scope_shadowed_eager, alias_cache_only=alias_cache_only)
                            if ft_c:
                                any_c_ft = True
                                if keep_top:
                                    c_bounds.append(bc)
                                    if lc is not None:
                                        c_lives.append(lc)
                        is_irref_mc = _ast_match_pattern_is_irrefutable(mc.pattern)
                        if keep_top and guard_node is not None:
                            if is_irref_mc:
                                _kill_rec_bound_and_live(cur_b, cur_l, pat_names, exc_acc)
                                _kill_rec_bound_and_live(cur_b, cur_l, guard_walrus, exc_acc)
                            else:
                                b_miss_g = set(cur_b)
                                l_miss_g = _copy_live_rec(cur_l)
                                _kill_rec_bound_and_live(b_miss_g, l_miss_g, pat_names, exc_acc)
                                _kill_rec_bound_and_live(b_miss_g, l_miss_g, guard_walrus, exc_acc)
                                cur_b &= b_miss_g
                                if cur_l is not None and l_miss_g is not None:
                                    cur_l = _merge_live_rec([cur_l, l_miss_g])
                        if mc.body:
                            last_suite_end = max(last_suite_end, int(getattr(mc.body[-1], "end_lineno", last_suite_end)))
                        if is_irref_mc and (guard_node is None or gtv is True):
                            has_irref = True
                            break
                    if stmt.cases and has_irref and not any_c_ft:
                        return False
                    if keep_top:
                        if not has_irref:
                            c_bounds.append(cur_b)
                            if cur_l is not None:
                                c_lives.append(cur_l)
                        if c_bounds:
                            bound_defs.clear()
                            bound_defs.update(set.intersection(*c_bounds))
                        if live_defs is not None and c_lives:
                            merged_m = _merge_live_rec(c_lives)
                            live_defs.clear()
                            live_defs.update(merged_m)
                else:
                    if is_module_top:
                        _kill_rec_bound_and_live(bound_defs, live_defs, _walrus(stmt), exc_acc)
                    if collect_findings:
                        _scan_e(stmt)
            return True

        definitely_bound_defs: set[str] = set()
        maybe_bound_defs: set[str] = set()
        live_defs_top: dict[str, set[int]] = {}
        ft_mod = _walk_stmt_list(tree.body, initial_prev_end=0, is_module_top=True, collect_findings=True, bound_defs=definitely_bound_defs, maybe_defs=maybe_bound_defs, live_defs=live_defs_top)
        if not ft_mod:
            definitely_bound_defs.clear()
        live_indices = set().union(*live_defs_top.values()) if (ft_mod and live_defs_top) else set()
        if ft_mod and live_defs_top and pending_alias_recs:
            for wa_k, ids_v in live_defs_top.items():
                for aid_v in ids_v:
                    if aid_v < 0 and aid_v in pending_alias_recs:
                        t_rec = pending_alias_recs[aid_v]
                        if wa_k not in t_rec["kernel_names"]:
                            t_rec["kernel_names"].append(wa_k)
        for idx_r, rec_item in enumerate(local_records):
            if idx_r in live_indices:
                records.append(rec_item)
        return definitely_bound_defs, maybe_bound_defs

    try:
        _walk_source(
            py_text,
            cur_origin="top_level",
            outer_pre_notes=[],
            outer_trunc=False,
            explicit_eps=frozenset(),
            wrapper_aliases=[],
        )
    except SyntaxError as exc:
        return records, [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    return records, embedded_errors


def _parse_json_no_dup_keys(text: str) -> Any:
    """Strict JSON loader rejecting duplicate keys in any object (kills R15 P1-10!)."""
    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r}")
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=_no_dup_pairs)


def _parse_triton_meta_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly parse genuine Triton compiler metadata JSON — counts ONLY value-validated fingerprint fields!"""
    try:
        raw = _parse_json_no_dup_keys(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return None, f"malformed JSON {path.name}: {exc}"
    if not isinstance(raw, dict):
        return None, None

    raw_names_found: list[str] = []
    errs: list[str] = []
    for nk_key in ("kernel_name", "kernel", "name"):
        if nk_key in raw and raw[nk_key] is not None:
            nv = raw[nk_key]
            if not isinstance(nv, str) or not nv.strip():
                errs.append(f"invalid {nk_key}={nv!r} in {path.name}")
            else:
                raw_names_found.append(nv.strip())
    if len(set(raw_names_found)) > 1:
        errs.append(f"contradictory kernel names {raw_names_found!r} in {path.name}")
    raw_name: str | None = raw_names_found[0] if (len(set(raw_names_found)) == 1) else None
    name_valid = isinstance(raw_name, str) and bool(raw_name.strip()) and not any(
        e.startswith(("invalid kernel", "invalid name", "contradictory kernel names")) for e in errs
    )

    def _bounded_int(key: str, *, min_val: int = 0, max_val: int | None = None) -> tuple[int | None, str | None]:
        if key not in raw or raw[key] is None:
            return None, None
        v = raw[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < min_val or (max_val is not None and v > max_val):
            return None, f"invalid {key}={v!r} in {path.name}"
        return int(v), None

    num_warps, e1 = _bounded_int("num_warps", min_val=1)
    num_stages, e2 = _bounded_int("num_stages", min_val=1)
    shared, e3 = _resolve_nonneg_int_aliases(raw, "compiled_shared_bytes", "shared", f"{path.name} shared bytes")
    n_regs, e4 = _resolve_nonneg_int_aliases(raw, "compiled_regs", "n_regs", f"{path.name} registers")
    if n_regs is not None and (n_regs < 1 or n_regs > 255):
        e4 = f"invalid n_regs={n_regs!r} in {path.name}"
        n_regs = None
    n_spills, e5 = _resolve_nonneg_int_aliases(raw, "triton_n_spills", "n_spills", f"{path.name} spill count")
    for e in (e1, e2, e3, e4, e5):
        if e:
            errs.append(e)

    # Strictly validate ALL target/arch & hash aliases against shared nested rules before normalization (kills R16 P0-01, P0-02, P1-09!)
    target = raw.get("target")
    target_backend: str | None = None
    if isinstance(target, dict):
        tb_raw = target.get("backend")
        if "backend" in target and tb_raw is not None:
            if isinstance(tb_raw, str) and tb_raw.strip():
                target_backend = tb_raw.strip()
            else:
                errs.append(f"invalid target.backend={tb_raw!r} in {path.name}")
    parsed_arches, arch_err = _extract_nested_arch_values(raw, path.name)
    if arch_err:
        errs.append(arch_err)
    target_arch: str | None = parsed_arches[0] if (arch_err is None and parsed_arches) else None
    target_valid = bool((arch_err is None) and (target_arch is not None or target_backend is not None))

    hash_vals_found: list[str] = []
    hash_err = False
    for nh_key in ("compilation_hash", "hash"):
        if nh_key in raw and raw[nh_key] is not None:
            hv = raw[nh_key]
            if not isinstance(hv, str) or not hv.strip():
                errs.append(f"invalid {nh_key}={hv!r} in {path.name}")
                hash_err = True
            else:
                hash_vals_found.append(hv.strip())
    if len(set(hash_vals_found)) > 1:
        errs.append(f"contradictory compilation_hash {hash_vals_found!r} in {path.name}")
        hash_err = True
    hash_val: str | None = hash_vals_found[0] if (not hash_err and len(set(hash_vals_found)) == 1) else None
    hash_valid = isinstance(hash_val, str) and len(hash_val) >= 4

    cdims = raw.get("cluster_dims")
    cdims_valid = (
        isinstance(cdims, list)
        and len(cdims) == 3
        and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in cdims)
    )

    valid_core_fields = {
        k
        for k, present in (
            ("num_warps", num_warps is not None),
            ("num_stages", num_stages is not None),
            ("shared", shared is not None),
            ("n_regs", n_regs is not None),
            ("n_spills", n_spills is not None),
            ("target", target_valid),
            ("hash", hash_valid),
            ("cluster_dims", cdims_valid),
        )
        if present
    }
    _triton_indicator_keys = {
        "num_warps", "num_stages", "n_regs", "compiled_regs",
        "n_spills", "triton_n_spills", "shared", "compiled_shared_bytes",
    }
    # Require >=2 VALUE-VALIDATED Triton fields AND at least one core compiler field (never accepting null target / bool hash!)
    if len(valid_core_fields) < 2 or not ({"num_warps", "num_stages", "n_regs", "n_spills", "target"} & valid_core_fields):
        # If there were explicit errors on Triton compiler fields (or contradictory aliases alongside any Triton indicator), report parse error;
        # unrelated project JSON files (e.g. package.json / config.json) are cleanly ignored!
        if errs and (_triton_indicator_keys & set(raw.keys())):
            return None, "; ".join(errs)
        return None, None
    if errs:
        return None, "; ".join(errs)
    # Never silently ignore a Triton compile metadata JSON (with >=2 validated core fields) just because `name` is missing/empty! (Kills R13 P1-12!)
    if not name_valid:
        return None, (
            f"Triton metadata JSON {path.name} carries compiler metrics ({', '.join(sorted(valid_core_fields))}) "
            f"without valid kernel 'name' (n_spills={n_spills!r})"
        )

    assert isinstance(raw_name, str)
    return (
        {
            "kernel_name": raw_name.strip(),
            "json_path": str(path),
            "compilation_hash": hash_val if hash_valid else None,
            "target_backend": target_backend,
            "arch": target_arch,
            "num_warps": num_warps,
            "num_stages": num_stages,
            "compiled_shared_bytes": shared,
            "compiled_regs": n_regs,
            "triton_n_spills": n_spills,
        },
        None,
    )


def _is_within_root(path: Path, root_resolved: Path) -> bool:
    try:
        if path.is_symlink():
            return False
        path.resolve().relative_to(root_resolved)
        return True
    except Exception:
        return False


def _artifact_stem(path: Path) -> str:
    """Normalize artifact stem stripping compound suffixes like `.ptxas.log` / `.ptxas.txt`."""
    name = path.name
    low = name.lower()
    for suf in (".ptxas.log", ".ptxas.txt", ".json", ".ptx", ".sass", ".asm", ".cubin", ".py", ".log", ".txt"):
        if low.endswith(suf) and len(name) > len(suf):
            return name[: -len(suf)]
    return path.stem


def _format_variant_id(rdir: str, arch_tag: str, kname: str, seq_idx: int) -> str:
    vid = f"{rdir}/{kname}" if rdir else kname
    if arch_tag:
        vid = f"{vid}@{arch_tag}"
    if seq_idx > 0:
        vid = f"{vid}#dup{seq_idx}"
    return vid


def _normalize_ptxas_kernel_entry(pk: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize and validate a `ptxas` kernel entry supporting both `ptx_perf.parse_ptxas_log` keys and aliases."""
    if not isinstance(pk, dict):
        return None, "ptxas kernel entry is not a dict"
    nm_a = pk.get("kernel")
    nm_b = pk.get("kernel_name")
    if nm_a is not None and not isinstance(nm_a, str):
        return None, f"invalid ptxas kernel name {_fmt_val_safe(nm_a)}"
    if nm_b is not None and not isinstance(nm_b, str):
        return None, f"invalid ptxas kernel_name {_fmt_val_safe(nm_b)}"
    nm_a_s = nm_a.strip() if isinstance(nm_a, str) and nm_a.strip() else None
    nm_b_s = nm_b.strip() if isinstance(nm_b, str) and nm_b.strip() else None
    if nm_a_s and nm_b_s and nm_a_s != nm_b_s:
        return None, f"contradictory ptxas kernel names ({nm_a_s!r} vs {nm_b_s!r})"
    kname = nm_a_s or nm_b_s
    if not kname:
        return None, "ptxas kernel entry missing valid kernel identity"

    hash_a = pk.get("compilation_hash")
    hash_b = pk.get("hash")
    for hv in (hash_a, hash_b):
        if hv is not None and (not isinstance(hv, str) or not hv.strip()):
            return None, f"invalid ptxas compilation_hash {_fmt_val_safe(hv)}"
    hash_a_s = hash_a.strip() if isinstance(hash_a, str) and hash_a.strip() else None
    hash_b_s = hash_b.strip() if isinstance(hash_b, str) and hash_b.strip() else None
    if hash_a_s and hash_b_s and hash_a_s != hash_b_s:
        return None, f"contradictory ptxas compilation_hash ({hash_a_s!r} vs {hash_b_s!r})"
    comp_hash = hash_a_s or hash_b_s

    arch_a = pk.get("target_arch")
    arch_b = pk.get("arch")
    for av in (arch_a, arch_b):
        if av is not None and not isinstance(av, str):
            return None, f"invalid ptxas arch {_fmt_val_safe(av)}"
    arch_a_s = arch_a.strip() if isinstance(arch_a, str) and arch_a.strip() else None
    arch_b_s = arch_b.strip() if isinstance(arch_b, str) and arch_b.strip() else None
    if arch_a_s and arch_b_s and _norm_arch_exact(arch_a_s) != _norm_arch_exact(arch_b_s):
        return None, f"contradictory ptxas arch ({arch_a_s!r} vs {arch_b_s!r})"
    arch = arch_a_s or arch_b_s

    def _pair_int(k1: str, k2: str, *, min_v: int = 0, max_v: int | None = None) -> tuple[int | None, str | None]:
        has1 = k1 in pk
        has2 = k2 in pk
        v1 = pk.get(k1)
        v2 = pk.get(k2)
        if has1 and has2 and ((v1 is None) != (v2 is None)):
            return None, f"contradictory ptxas {k1}={_fmt_val_safe(v1)} vs {k2}={_fmt_val_safe(v2)}"
        parsed: list[int] = []
        for k_nm, raw_v in ((k1, v1), (k2, v2)):
            if raw_v is None:
                continue
            iv = _strict_nonneg_int(raw_v)
            if iv is None or iv < min_v or (max_v is not None and iv > max_v):
                return None, f"invalid ptxas {k_nm}={_fmt_val_safe(raw_v)}"
            parsed.append(iv)
        if len(parsed) == 2 and parsed[0] != parsed[1]:
            return None, f"contradictory ptxas {k1}={_fmt_int_safe(parsed[0])} vs {k2}={_fmt_int_safe(parsed[1])}"
        return (parsed[0] if parsed else None), None

    regs, e_r = _pair_int("registers", "registers_used", min_v=1, max_v=255)
    if e_r:
        return None, e_r
    st_b, e_st = _pair_int("spill_store_bytes", "spill_stores_bytes", min_v=0)
    if e_st:
        return None, e_st
    ld_b, e_ld = _pair_int("spill_load_bytes", "spill_loads_bytes", min_v=0)
    if e_ld:
        return None, e_ld

    # Reject contradictory explicit `has_register_spill` & preserve round-tripped `explicit_has_register_spill` (kills R10 P1-04!)
    raw_hrs = pk.get("has_register_spill")
    if raw_hrs is not None and not isinstance(raw_hrs, bool):
        return None, f"invalid ptxas has_register_spill={_fmt_val_safe(raw_hrs)}"
    raw_exp_hrs = pk.get("explicit_has_register_spill")
    if raw_exp_hrs is not None and not isinstance(raw_exp_hrs, bool):
        return None, f"invalid ptxas explicit_has_register_spill={_fmt_val_safe(raw_exp_hrs)}"
    if raw_hrs is not None and raw_exp_hrs is not None and raw_hrs != raw_exp_hrs:
        return None, f"contradictory ptxas has_register_spill={raw_hrs} vs explicit_has_register_spill={raw_exp_hrs}"
    hrs = raw_hrs if raw_hrs is not None else raw_exp_hrs
    any_pos = (st_b is not None and st_b > 0) or (ld_b is not None and ld_b > 0)
    both_zero = (st_b == 0 and ld_b == 0)
    if hrs is False and any_pos:
        return None, f"contradictory ptxas has_register_spill=False with spill bytes ({_fmt_val_safe(st_b)}, {_fmt_val_safe(ld_b)})"
    if hrs is True and both_zero:
        return None, "contradictory ptxas has_register_spill=True with 0 spill store/load bytes"

    return (
        {
            "kernel_name": kname,
            "arch": arch,
            "compilation_hash": comp_hash,
            "registers": regs,
            "spill_store_bytes": st_b,
            "spill_load_bytes": ld_b,
            "has_register_spill": True if (any_pos or hrs is True) else (False if both_zero else None),
            "explicit_has_register_spill": hrs,
        },
        None,
    )


def inspect_inductor_cache(
    cache_dir: str | Path,
    *,
    device: GPU | str | None = None,
    max_ptx_audits: int = 8,
    max_cubin_disassemblies: int = 4,
    disassemble_cubin: bool = False,
) -> dict[str, Any]:
    """Scan a TorchInductor debug dir / `.triton/cache` tree with strict compilation-identity & provenance isolation."""
    if isinstance(max_ptx_audits, bool) or not isinstance(max_ptx_audits, int) or max_ptx_audits < 0:
        raise ValueError(f"max_ptx_audits must be an integer >= 0, got {max_ptx_audits!r}")
    if isinstance(max_cubin_disassemblies, bool) or not isinstance(max_cubin_disassemblies, int) or max_cubin_disassemblies < 0:
        raise ValueError(f"max_cubin_disassemblies must be an integer >= 0, got {max_cubin_disassemblies!r}")
    if not isinstance(disassemble_cubin, bool):
        raise ValueError(f"disassemble_cubin must be a bool, got {disassemble_cubin!r}")
    root = Path(cache_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Inductor / Triton cache directory not found: {root}")
    root_resolved = root.resolve()

    if isinstance(device, str):
        dev_obj, _ = parse_device_spec(device)
    else:
        dev_obj = device

    from .ptx_perf import audit_ptx_performance, inspect_inductor_kernels, parse_ptxas_log

    output_code_files: list[Path] = []
    triton_jsons: list[dict[str, Any]] = []
    ptx_files: list[Path] = []
    sass_files: list[Path] = []
    cubin_files: list[Path] = []
    ptxas_files: list[Path] = []

    warnings: list[str] = []
    parse_errors: list[str] = []
    walk_errors = 0
    files_discovered = 0
    files_examined = 0
    files_skipped = 0
    dirs_skipped = 0
    files_failed = 0
    files_parsed = 0
    source_parse_failures = 0
    embedded_source_parse_failures = 0
    source_size_truncated = False
    scan_truncated = False
    max_scan = 5000
    max_py_scan_bytes = 16 * 1024 * 1024  # 16 MiB full-file marker probe (no 64 KiB blind spot!)

    # Allow parenthesized decorators AND inline `# comments\n` across line breaks (`@(triton\n # cmt\n .jit)`) so regex pre-filter never drops AST-supported Triton entrypoints (kills R12 P1-12 & R13 P2-08!)
    _ws_cmt = r"(?:\s+|#[^\n]*\n)*"
    _ws_rp_cmt = r"(?:[\s)]+|#[^\n]*\n)*"
    _ws_lp_cmt = r"(?:[\s(]+|#[^\n]*\n)*"
    _PY_TRITON_MARKER_RE = re.compile(
        rf"(?:\basync_compile{_ws_rp_cmt}\.{_ws_cmt}triton\b|"
        rf"@{_ws_lp_cmt}(?:(?:triton{_ws_rp_cmt}(?:\.{_ws_cmt}runtime{_ws_rp_cmt}(?:\.{_ws_cmt}(?:jit|autotuner))?)?|tl|triton_heuristics|inductor_heuristics|"
        rf"torch{_ws_rp_cmt}\.{_ws_cmt}_inductor(?:{_ws_rp_cmt}\.{_ws_cmt}runtime)?{_ws_rp_cmt}\.{_ws_cmt}triton_heuristics){_ws_rp_cmt}\.{_ws_cmt})?"
        r"(?:jit|autotune|heuristics|pointwise|reduction|persistent_reduction|cooperative_reduction|"
        r"template|foreach|grid|user_autotune|split_scan)\b|"
        r"\btriton_helpers\b)"
    )

    def _on_walk_error(exc: OSError) -> None:
        nonlocal walk_errors
        walk_errors += 1
        parse_errors.append(f"directory unreadable: {exc}")

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False, onerror=_on_walk_error):
        dirnames.sort()
        non_sym_dirs = []
        for d in dirnames:
            if (Path(dirpath) / d).is_symlink():
                dirs_skipped += 1
            else:
                non_sym_dirs.append(d)
        dirnames[:] = non_sym_dirs
        for fn in sorted(filenames):
            if files_discovered >= max_scan:
                scan_truncated = True
                break
            files_discovered += 1
            fp = Path(dirpath) / fn
            if not _is_within_root(fp, root_resolved):
                files_skipped += 1
                continue
            files_examined += 1
            low = fn.lower()
            if low == "output_code.py" or (low.endswith(".py") and low not in ("fx_graph_transformed.py", "fx_graph_readable.py")):
                try:
                    fsize = fp.stat().st_size
                    if fsize > max_py_scan_bytes:
                        source_size_truncated = True
                        files_skipped += 1
                        warnings.append(f"Python file {fp.name} exceeds {max_py_scan_bytes} bytes scan cap; source inspection incomplete.")
                        continue
                    py_probe = fp.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    files_failed += 1
                    source_parse_failures += 1
                    parse_errors.append(f"read failed {fp.name}: {exc}")
                    continue
                if low == "output_code.py" or _PY_TRITON_MARKER_RE.search(re.sub(r"\\\r?\n[ \t]*", "", py_probe)):
                    output_code_files.append(fp)
            elif low.endswith(".json"):
                meta, err = _parse_triton_meta_json(fp)
                if err:
                    files_failed += 1
                    parse_errors.append(err)
                elif meta is not None:
                    triton_jsons.append(meta)
                    files_parsed += 1
            elif low.endswith(".ptx"):
                ptx_files.append(fp)
            elif low.endswith((".sass", ".asm")):
                sass_files.append(fp)
            elif low.endswith(".cubin"):
                cubin_files.append(fp)
            elif "ptxas" in low and low.endswith((".log", ".txt")):
                ptxas_files.append(fp)
        if scan_truncated:
            break

    # Variant table keyed by `(rel_dir, arch, kernel_name, seq_idx)` with compilation-hash / stem verification!
    variants: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    variant_linking_ambiguous = False
    any_metadata_conflict = False

    def _rel_dir(p: Path) -> str:
        try:
            r = p.parent.resolve().relative_to(root_resolved)
            return str(r) if str(r) != "." else ""
        except Exception:
            return str(p.parent)

    def _new_variant(rdir: str, arch_tag: str, kname: str, seq_idx: int) -> dict[str, Any]:
        key = (rdir, arch_tag, kname, seq_idx)
        v = {
            "variant_id": _format_variant_id(rdir, arch_tag, kname, seq_idx),
            "cache_subdir": rdir,
            "arch": arch_tag or None,
            "kernel_name": kname,
            "duplicate_index": seq_idx,
            "compilation_hash": None,
            "source_stems": [],
            "compiled_stems": [],
            "artifact_stems": [],
            "artifact_paths": [],
            "attachment_ambiguous": False,
            "compiler_metadata_conflict": False,
            "pytorch_source_lines": [],
            "source_notes_truncated": False,
            "source_provenance_file": None,
            "source_provenance_scope": None,
            "inductor_ast": None,
            "triton_metadata": None,
            "ptx_audit": None,
            "sass_audit": None,
            "ptxas_entry": None,
            "compiled_regs": None,
            "compiled_shared_bytes": None,
            "triton_n_spills": None,
            "ptxas_spill_store_bytes": None,
            "ptxas_spill_load_bytes": None,
            "sass_local_mem_ops": None,
            "spill_evidence_status": None,
        }
        variants[key] = v
        return v

    def _record_artifact(
        v: dict[str, Any],
        path_str: str | None,
        stem: str | None,
        comp_hash: str | None,
        *,
        is_compiled: bool,
    ) -> None:
        if comp_hash and v.get("compilation_hash") is None:
            v["compilation_hash"] = comp_hash
        if stem:
            if stem not in v["artifact_stems"]:
                v["artifact_stems"].append(stem)
            target_stems = v["compiled_stems"] if is_compiled else v["source_stems"]
            if stem not in target_stems:
                target_stems.append(stem)
        if path_str and path_str not in v["artifact_paths"]:
            v["artifact_paths"].append(path_str)

    def _promote_stub(old_key: tuple[str, str, str, int], a_norm: str) -> dict[str, Any]:
        rdir, _, kname, old_seq = old_key
        v = variants.pop(old_key)
        new_seq = old_seq
        while (rdir, a_norm, kname, new_seq) in variants:
            new_seq += 1
        v["arch"] = a_norm
        v["duplicate_index"] = new_seq
        v["variant_id"] = _format_variant_id(rdir, a_norm, kname, new_seq)
        variants[(rdir, a_norm, kname, new_seq)] = v
        return v

    def _claim_variant(
        rdir: str,
        arch_tag: str | None,
        kname: str,
        field_to_set: str,
        *,
        comp_hash: str | None = None,
        artifact_stem: str | None = None,
        artifact_path: str | None = None,
        regs_hint: int | None = None,
        force_new: bool = False,
    ) -> dict[str, Any]:
        """Join artifacts ONLY via verified compilation hash, unique compiled stem, or unambiguous single variant."""
        nonlocal variant_linking_ambiguous
        # Canonicalize `sm90` / `sm_90` consistently during cache variant construction (kills R10 P1-01!)
        if arch_tag and str(arch_tag).strip():
            _na = _norm_arch_exact(str(arch_tag))
            _m_sm = re.fullmatch(r"sm(\d+[a-z]?)", _na)
            a_norm = f"sm_{_m_sm.group(1)}" if _m_sm else _na
        else:
            a_norm = ""
        is_compiled_field = field_to_set in ("triton_metadata", "ptx_audit", "sass_audit", "ptxas_entry")
        if force_new:
            seq_idx = 0
            while (rdir, a_norm, kname, seq_idx) in variants:
                seq_idx += 1
            v_new = _new_variant(rdir, a_norm, kname, seq_idx)
            _record_artifact(v_new, artifact_path, artifact_stem, comp_hash, is_compiled=is_compiled_field)
            return v_new

        # Collect existing variants for `(rdir, kname)` with compatible arch (exact arch or arch-less static-only stub)
        same_arch_all = sorted(k for k in variants.keys() if k[0] == rdir and k[2] == kname and k[1] == a_norm)
        stub_keys = sorted(
            k
            for k in variants.keys()
            if k[0] == rdir
            and k[2] == kname
            and a_norm
            and k[1] == ""
            and variants[k].get("triton_metadata") is None
            and variants[k].get("sass_audit") is None
            and variants[k].get("ptxas_entry") is None
        )
        same_scope_all = same_arch_all + stub_keys

        compat_keys: list[tuple[str, str, str, int]] = []
        for k in same_scope_all:
            v = variants[k]
            if v.get(field_to_set) is not None:
                continue
            if comp_hash and v.get("compilation_hash") and v["compilation_hash"] != comp_hash:
                continue
            compat_keys.append(k)

        chosen_key: tuple[str, str, str, int] | None = None
        matched_by_hash = False
        # Priority 1: exact compilation_hash match
        if comp_hash:
            hash_hits = [k for k in compat_keys if variants[k].get("compilation_hash") == comp_hash]
            if len(hash_hits) == 1:
                chosen_key = hash_hits[0]
                matched_by_hash = True
            elif len(hash_hits) > 1:
                variant_linking_ambiguous = True
                warnings.append(f"Ambiguous duplicate hash {comp_hash!r} for {kname} in {rdir or '.'}; keeping unlinked variant.")
                chosen_key = None
            elif len(same_scope_all) == 1 and len(compat_keys) == 1 and variants[compat_keys[0]].get("compilation_hash") is None:
                # Single hash-less static stub in dir -> safe to bind (still subject to unified compiled-identity check below)
                chosen_key = compat_keys[0]
        _GENERIC_STEMS = frozenset({"output_code", "ptxas", "sass", "dump", "kernel", "triton"})
        # Priority 2: unique NON-GENERIC compiled-stem match ONLY (generic stems NEVER prove identity! Kills R6 P1-07)
        if chosen_key is None and artifact_stem and not comp_hash:
            if (not is_compiled_field) or (artifact_stem.lower() not in _GENERIC_STEMS):
                stem_field = "compiled_stems" if is_compiled_field else "source_stems"
                stem_hits = [k for k in compat_keys if artifact_stem in variants[k].get(stem_field, ())]
                if len(stem_hits) == 1:
                    chosen_key = stem_hits[0]
                elif len(stem_hits) > 1:
                    variant_linking_ambiguous = True
                    warnings.append(f"Ambiguous artifact stem {artifact_stem!r} matching {len(stem_hits)} variants of {kname}; keeping unlinked.")

        # Priority 3: unambiguous single-variant directory (subject to unified compiled-identity gate below!)
        if chosen_key is None and not comp_hash and len(same_scope_all) == 1 and len(compat_keys) == 1:
            chosen_key = compat_keys[0]
        elif chosen_key is None and not comp_hash and len(same_scope_all) >= 2 and compat_keys:
            variant_linking_ambiguous = True
            warnings.append(
                f"Ambiguous attachment for {artifact_path or field_to_set} ({kname}@{a_norm or 'any'}): "
                f"{len(same_scope_all)} variants exist in {rdir or '.'} without matching hash/non-generic compiled stem; preserved as unlinked variant."
            )

        # Unified Post-Selection Compiled-Identity Gate across ALL priority tiers:
        # Joining TWO compiled artifacts without a matching compilation hash REQUIRES a shared non-generic stem!
        if chosen_key is not None and is_compiled_field and not matched_by_hash:
            cand_v = variants[chosen_key]
            regs_conflict = bool(
                regs_hint is not None
                and cand_v.get("compiled_regs") is not None
                and int(cand_v["compiled_regs"]) != int(regs_hint)
            )
            cand_has_compiled = any(
                cand_v.get(cf) is not None for cf in ("triton_metadata", "ptxas_entry", "sass_audit", "ptx_audit")
            )
            cand_compiled_stems = list(cand_v.get("compiled_stems") or ())
            specific_cand_stems = [str(cs) for cs in cand_compiled_stems if str(cs).lower() not in _GENERIC_STEMS]
            is_generic_incoming = (not artifact_stem) or (artifact_stem.lower() in _GENERIC_STEMS)
            stem_conflict = bool(
                cand_has_compiled
                and (
                    is_generic_incoming
                    or not specific_cand_stems
                    or artifact_stem not in specific_cand_stems
                )
            )
            if regs_conflict:
                variant_linking_ambiguous = True
                warnings.append(
                    f"Refused to attach {artifact_path or field_to_set} (regs={regs_hint}) to {cand_v['variant_id']} "
                    f"(compiled_regs={cand_v['compiled_regs']}): register mismatch indicates distinct compilation."
                )
                chosen_key = None
            elif stem_conflict:
                variant_linking_ambiguous = True
                warnings.append(
                    f"Refused to cross-splice compiled artifact {artifact_stem!r} with {cand_v['variant_id']} "
                    f"(compiled_stems={specific_cand_stems!r}) without matching hash or shared non-generic stem."
                )
                chosen_key = None

        if chosen_key is not None:
            if a_norm and chosen_key[1] == "":
                v_out = _promote_stub(chosen_key, a_norm)
            else:
                v_out = variants[chosen_key]
            _record_artifact(v_out, artifact_path, artifact_stem, comp_hash, is_compiled=is_compiled_field)
            return v_out

        seq_idx = 0
        while (rdir, a_norm, kname, seq_idx) in variants:
            seq_idx += 1
        v_new = _new_variant(rdir, a_norm, kname, seq_idx)
        if not comp_hash and len(same_scope_all) >= 1 and field_to_set in ("ptxas_entry", "sass_audit", "ptx_audit"):
            v_new["attachment_ambiguous"] = True
            variant_linking_ambiguous = True
        _record_artifact(v_new, artifact_path, artifact_stem, comp_hash, is_compiled=is_compiled_field)
        return v_new

    # 1. Inductor output_code.py AST + per-(file, def) PyTorch source provenance (ZERO cross-file merging in same dir!)
    source_defs_by_symbol: dict[str, list[dict[str, Any]]] = {}
    output_code_truncated = len(output_code_files) > 16
    if output_code_truncated:
        files_skipped += len(output_code_files) - 16
    for pyf in output_code_files[:16]:
        try:
            py_txt = pyf.read_text(encoding="utf-8", errors="replace")
            smap_records, smap_emb_errs = _extract_inductor_source_map(py_txt)
            ast_rep = inspect_inductor_kernels(py_txt, device=dev_obj)
            if ast_rep.get("parse_error"):
                files_failed += 1
                source_parse_failures += 1
                parse_errors.append(f"{pyf.name}: {ast_rep['parse_error']}")
                continue
            all_emb_errs = list(dict.fromkeys((ast_rep.get("embedded_parse_errors") or []) + smap_emb_errs))
            if all_emb_errs:
                files_failed += 1
                embedded_source_parse_failures += len(all_emb_errs)
                for ee in all_emb_errs:
                    parse_errors.append(f"{pyf.name}: {ee}")
            else:
                files_parsed += 1

            rdir = _rel_dir(pyf)
            py_stem = _artifact_stem(pyf)
            # Index source notes STRICTLY for this single file (never merging with sibling `.py` files!)
            file_notes_by_name: dict[str, list[dict[str, Any]]] = {}
            for srec in smap_records:
                for kn in srec["kernel_names"]:
                    entry = {
                        "file": str(pyf),
                        "rdir": rdir,
                        "origin": srec["origin"],
                        "notes": list(srec["notes"]),
                        "truncated": bool(srec["notes_truncated"]),
                    }
                    file_notes_by_name.setdefault(kn, []).append(entry)
                    source_defs_by_symbol.setdefault(kn, []).append(entry)

            seen_in_file: set[tuple[str, str]] = set()
            for kd in ast_rep.get("kernels") or []:
                kname = str(kd.get("kernel") or kd.get("name") or "").strip()
                if not kname:
                    continue
                kd_orig = str(kd.get("origin") or "")
                seen_in_file.add((kname, kd_orig))
                # Always isolate distinct `.py` definitions (force_new when another file already registered this name)
                existing_ast_for_name = any(
                    k[0] == rdir and k[2] == kname and variants[k].get("inductor_ast") is not None
                    for k in variants.keys()
                )
                v = _claim_variant(
                    rdir,
                    None,
                    kname,
                    "inductor_ast",
                    artifact_stem=py_stem,
                    artifact_path=str(pyf),
                    force_new=existing_ast_for_name,
                )
                v["inductor_ast"] = {**kd, "output_code_path": str(pyf)}
                # Match notes strictly from THIS file by EXACT definition origin; record terminal mismatch state so
                # later same-dir/tree provenance fallback NEVER re-attaches mismatched notes! (Kills R7 P1-12!)
                f_defs = file_notes_by_name.get(kname, [])
                chosen_def = next((d for d in f_defs if d["origin"] == kd_orig), None)
                if chosen_def is None and not kd_orig and len(f_defs) == 1:
                    chosen_def = f_defs[0]
                if chosen_def is not None:
                    if chosen_def["notes"]:
                        v["pytorch_source_lines"] = list(chosen_def["notes"])
                        v["source_notes_truncated"] = bool(chosen_def["truncated"])
                        v["source_provenance_file"] = chosen_def["file"]
                        v["source_provenance_scope"] = "same_file_definition"
                    else:
                        v["source_provenance_file"] = chosen_def["file"]
                        v["source_provenance_scope"] = "same_file_definition_no_notes"
                elif kd_orig and f_defs:
                    v["source_provenance_file"] = str(pyf)
                    v["source_provenance_scope"] = "origin_mismatch_unmatched"
                elif len(f_defs) > 1:
                    v["source_provenance_file"] = str(pyf)
                    v["source_provenance_scope"] = "ambiguous_multiple_definitions_same_file"

            for srec in smap_records:
                srec_orig = str(srec.get("origin") or "")
                for kn in srec["kernel_names"]:
                    if (kn, srec_orig) not in seen_in_file and srec["notes"]:
                        seen_in_file.add((kn, srec_orig))
                        v = _claim_variant(
                            rdir,
                            None,
                            kn,
                            "inductor_ast",
                            artifact_stem=py_stem,
                            artifact_path=str(pyf),
                            force_new=True,
                        )
                        v["pytorch_source_lines"] = list(srec["notes"])
                        v["source_notes_truncated"] = bool(srec["notes_truncated"])
                        v["source_provenance_file"] = str(pyf)
                        v["source_provenance_scope"] = "same_file_definition"
        except Exception as exc:
            files_failed += 1
            source_parse_failures += 1
            parse_errors.append(f"output_code parse failed {pyf.name}: {exc}")

    # 2. Triton metadata JSONs (each JSON carries compilation hash / file stem; NEVER cross-spliced!)
    for m in triton_jsons:
        jp = Path(m["json_path"])
        rdir = _rel_dir(jp)
        v = _claim_variant(
            rdir,
            m.get("arch"),
            m["kernel_name"],
            "triton_metadata",
            comp_hash=m.get("compilation_hash"),
            artifact_stem=_artifact_stem(jp),
            artifact_path=str(jp),
            regs_hint=m.get("compiled_regs"),
        )
        v["triton_metadata"] = m
        v["compiled_regs"] = m.get("compiled_regs")
        v["compiled_shared_bytes"] = m.get("compiled_shared_bytes")
        v["triton_n_spills"] = m.get("triton_n_spills")

    # 3. PTX files (bounded; per-kernel finding filtering + stem-aware linking)
    # Track non-Python artifact audit caps separately from Python source/dir-walk completeness (kills R11 P2-06 & P2-07!)
    dir_walk_and_source_files_skipped = files_skipped
    ptx_truncated = len(ptx_files) > max_ptx_audits
    if ptx_truncated:
        files_skipped += len(ptx_files) - max_ptx_audits
    for pf in ptx_files[:max_ptx_audits]:
        try:
            ptx_rep = audit_ptx_performance(pf, device=dev_obj)
        except Exception as exc:
            files_failed += 1
            parse_errors.append(f"PTX audit failed {pf.name}: {exc}")
            continue
        valid_ks = [str(k.get("kernel") or k.get("name")) for k in (ptx_rep.get("kernels") or []) if k.get("kernel") or k.get("name")]
        if not valid_ks or ptx_rep.get("status") == "parse_error":
            files_failed += 1
            parse_errors.append(f"PTX contained 0 valid entry kernels: {pf.name}")
            continue
        ptx_perrs = [str(e) for e in (ptx_rep.get("parse_errors") or []) if str(e).strip()]
        if ptx_perrs or ptx_rep.get("status") == "partial":
            files_failed += 1
            if ptx_perrs:
                for pe in ptx_perrs[:4]:
                    parse_errors.append(f"PTX partial parse in {pf.name}: {pe}")
            else:
                parse_errors.append(f"PTX partial parse in {pf.name}")
        else:
            files_parsed += 1
        rdir = _rel_dir(pf)
        all_ptx_findings = ptx_rep.get("findings") or []
        t_arch = ptx_rep.get("module_ptx_target") or ptx_rep.get("target_arch")
        if t_arch == "UNKNOWN":
            t_arch = None
        for nm in valid_ks:
            k_find = [f for f in all_ptx_findings if (not isinstance(f, dict)) or f.get("kernel") in (nm, None, "<file>")]
            v = _claim_variant(
                rdir,
                t_arch,
                nm,
                "ptx_audit",
                artifact_stem=_artifact_stem(pf),
                artifact_path=str(pf),
            )
            v["ptx_audit"] = {
                "scope": "kernel" if len(valid_ks) == 1 else "file_filtered_by_kernel",
                "ptx_path": str(pf),
                "target_arch": t_arch,
                "module_ptx_target": ptx_rep.get("module_ptx_target"),
                "n_findings": len(k_find),
                "high_severity_count": sum(1 for f in k_find if isinstance(f, dict) and f.get("severity") == "high"),
                "findings": k_find[:6],
            }

    # 4. SASS files (preserves multi-arch fatbin variants via `sk["arch"]` + stem-aware linking!)
    sass_truncated = len(sass_files) > 16
    # Exceeding the SASS audit file cap MUST mark `sass_inspection_incomplete=True` (kills R13 P2-06!)
    sass_inspection_incomplete = bool(sass_truncated)
    if sass_truncated:
        files_skipped += len(sass_files) - 16
    for sf in sass_files[:16]:
        try:
            s_rep = parse_sass_dump(sf, device=dev_obj)
        except Exception as exc:
            files_failed += 1
            sass_inspection_incomplete = True
            parse_errors.append(f"SASS parse failed {sf.name}: {exc}")
            continue
        if s_rep.get("status") != "ok":
            files_failed += 1
            sass_inspection_incomplete = True
            parse_errors.append(f"SASS unparsed: {sf.name}")
            continue
        # Propagate SASS-level truncation, quarantined unnamed statements, & warnings into cache completeness (kills R12 P1-06!)
        sf_trunc = bool(s_rep.get("instruction_coverage_truncated") is True)
        sf_quar = int(s_rep.get("quarantined_unnamed_statements") or 0)
        if sf_trunc or sf_quar > 0:
            sass_inspection_incomplete = True
        for sw in (s_rep.get("warnings") or []):
            if isinstance(sw, str) and sw.strip():
                warnings.append(f"{sf.name}: {sw.strip()}")
        rdir = _rel_dir(sf)
        sf_had_unparsed_block = False
        for sk in s_rep.get("kernels") or []:
            v = _claim_variant(
                rdir,
                sk.get("arch"),
                sk["kernel_name"],
                "sass_audit",
                artifact_stem=_artifact_stem(sf),
                artifact_path=str(sf),
            )
            v["sass_audit"] = {**sk, "sass_path": str(sf)}
            if sk.get("arch_conflict") is True:
                v["compiler_metadata_conflict"] = True
                any_metadata_conflict = True
                sass_inspection_incomplete = True
            if sk.get("instruction_coverage_truncated") is True:
                sass_inspection_incomplete = True
            sk_cnts = sk.get("counts") or {}
            if int(sk_cnts.get("unknown_opcode_count") or 0) > 0 or int(sk_cnts.get("rejected_statements") or 0) > 0:
                sass_inspection_incomplete = True
            if sk.get("parsed") is False:
                v["attachment_ambiguous"] = True
                variant_linking_ambiguous = True
                sass_inspection_incomplete = True
                sf_had_unparsed_block = True
            else:
                v["sass_local_mem_ops"] = (
                    None
                    if sk.get("has_local_mem_access") is None
                    else int(sk["counts"]["ldl_local_loads"] + sk["counts"]["stl_local_stores"])
                )
        if sf_had_unparsed_block:
            # Record file-level failure ONCE per `.sass` file (not per kernel! Kills R6 P2-09)
            files_failed += 1
        else:
            files_parsed += 1

    # 5. Optional cubin disassembly (strict completeness tracking!)
    cubin_truncated = False
    cubin_disassembly_incomplete = False
    cubins_parsed_ok = 0
    if disassemble_cubin and cubin_files:
        cuobj = shutil.which("cuobjdump")
        if cuobj is None:
            cubin_disassembly_incomplete = True
            sass_inspection_incomplete = True
            files_skipped += len(cubin_files)
            warnings.append("disassemble_cubin=True requested, but `cuobjdump` was not found on PATH.")
        elif max_cubin_disassemblies == 0:
            cubin_truncated = True
            cubin_disassembly_incomplete = True
            sass_inspection_incomplete = True
            files_skipped += len(cubin_files)
            warnings.append("disassemble_cubin=True with max_cubin_disassemblies=0 skipped all cubin files.")
        else:
            cubin_truncated = len(cubin_files) > max_cubin_disassemblies
            if cubin_truncated:
                cubin_disassembly_incomplete = True
                sass_inspection_incomplete = True
                files_skipped += len(cubin_files) - max_cubin_disassemblies
            for cf in cubin_files[:max_cubin_disassemblies]:
                try:
                    proc = subprocess.run(
                        [cuobj, "--dump-sass", str(cf)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        s_rep = parse_sass_dump(proc.stdout, device=dev_obj)
                        if s_rep.get("status") == "ok":
                            cf_sass_trunc = bool(
                                s_rep.get("instruction_coverage_truncated") is True
                                or int(s_rep.get("quarantined_unnamed_statements") or 0) > 0
                            )
                            if cf_sass_trunc:
                                sass_inspection_incomplete = True
                            for sw in (s_rep.get("warnings") or []):
                                if isinstance(sw, str) and sw.strip():
                                    warnings.append(f"{cf.name}: {sw.strip()}")
                            rdir = _rel_dir(cf)
                            cf_had_unparsed_block = False
                            for sk in s_rep.get("kernels") or []:
                                v = _claim_variant(
                                    rdir,
                                    sk.get("arch"),
                                    sk["kernel_name"],
                                    "sass_audit",
                                    artifact_stem=_artifact_stem(cf),
                                    artifact_path=str(cf),
                                )
                                v["sass_audit"] = {**sk, "cubin_path": str(cf)}
                                if sk.get("arch_conflict") is True:
                                    v["compiler_metadata_conflict"] = True
                                    any_metadata_conflict = True
                                    sass_inspection_incomplete = True
                                sk_cnts_cb = sk.get("counts") or {}
                                if int(sk_cnts_cb.get("unknown_opcode_count") or 0) > 0 or int(sk_cnts_cb.get("rejected_statements") or 0) > 0:
                                    sass_inspection_incomplete = True
                                    cubin_disassembly_incomplete = True
                                if sk.get("instruction_coverage_truncated") is True:
                                    sass_inspection_incomplete = True
                                    cf_sass_trunc = True
                                if sk.get("parsed") is False:
                                    v["attachment_ambiguous"] = True
                                    variant_linking_ambiguous = True
                                    cubin_disassembly_incomplete = True
                                    sass_inspection_incomplete = True
                                    cf_had_unparsed_block = True
                                else:
                                    v["sass_local_mem_ops"] = (
                                        None
                                        if sk.get("has_local_mem_access") is None
                                        else int(sk["counts"]["ldl_local_loads"] + sk["counts"]["stl_local_stores"])
                                    )
                            if cf_had_unparsed_block or cf_sass_trunc:
                                cubin_disassembly_incomplete = True
                                files_failed += 1
                            else:
                                files_parsed += 1
                                cubins_parsed_ok += 1
                        else:
                            files_failed += 1
                            cubin_disassembly_incomplete = True
                            sass_inspection_incomplete = True
                            parse_errors.append(f"cuobjdump SASS parse failed on {cf.name}")
                    else:
                        files_failed += 1
                        cubin_disassembly_incomplete = True
                        sass_inspection_incomplete = True
                        parse_errors.append(f"cuobjdump failed ({proc.returncode}) on {cf.name}")
                except Exception as exc:
                    files_failed += 1
                    cubin_disassembly_incomplete = True
                    sass_inspection_incomplete = True
                    parse_errors.append(f"cuobjdump error on {cf.name}: {exc}")

    # 6. ptxas logs (supports canonical `parse_ptxas_log` keys + aliases; stem-verified + contradiction-checked!)
    ptxas_truncated = len(ptxas_files) > 8
    if ptxas_truncated:
        files_skipped += len(ptxas_files) - 8
    for plf in ptxas_files[:8]:
        try:
            pl_rep = parse_ptxas_log(plf, device=dev_obj)
        except Exception as exc:
            files_failed += 1
            parse_errors.append(f"ptxas log parse failed {plf.name}: {exc}")
            continue
        raw_pks = pl_rep.get("kernels") or []
        norm_pks: list[dict[str, Any]] = []
        had_ptxas_entry_error = False
        # Do NOT filter falsy `parse_errors` elements — match standalone & preparsed ptxas validation (kills R12 P1-05!)
        raw_pl_errs = pl_rep.get("parse_errors")
        has_pl_errs = False
        if raw_pl_errs is not None:
            if not isinstance(raw_pl_errs, list):
                had_ptxas_entry_error = True
                has_pl_errs = True
                parse_errors.append(f"{plf.name}: invalid non-list parse_errors")
            elif len(raw_pl_errs) > 0:
                had_ptxas_entry_error = True
                has_pl_errs = True
                for pe_raw in raw_pl_errs:
                    pe_m = pe_raw.strip() if isinstance(pe_raw, str) and pe_raw.strip() else f"malformed parse_errors entry {_fmt_val_safe(pe_raw)}"
                    parse_errors.append(f"{plf.name}: {pe_m}")
        if pl_rep.get("status") == "partial" or pl_rep.get("evidence") == "PARTIAL":
            had_ptxas_entry_error = True
            if not has_pl_errs:
                parse_errors.append(f"ptxas log partially parsed: {plf.name}")
        for raw_pk in raw_pks:
            npk, nerr = _normalize_ptxas_kernel_entry(raw_pk)
            if nerr:
                had_ptxas_entry_error = True
                parse_errors.append(f"{plf.name}: {nerr}")
            elif npk is not None:
                norm_pks.append(npk)
        if pl_rep.get("status") in ("parse_error", "unparsed", "unavailable") or not norm_pks:
            files_failed += 1
            parse_errors.append(f"ptxas log contained 0 valid kernels: {plf.name}")
            continue
        if had_ptxas_entry_error:
            files_failed += 1
        else:
            files_parsed += 1
        rdir = _rel_dir(plf)
        p_stem = _artifact_stem(plf)
        for pk in norm_pks:
            kn = pk["kernel_name"]
            p_arch = pk.get("arch")
            p_regs = pk.get("registers")
            v = _claim_variant(
                rdir,
                p_arch,
                kn,
                "ptxas_entry",
                comp_hash=pk.get("compilation_hash"),
                artifact_stem=p_stem,
                artifact_path=str(plf),
                regs_hint=p_regs,
            )
            v["ptxas_entry"] = {**pk, "ptxas_path": str(plf)}
            if p_regs is not None:
                if v["compiled_regs"] is None:
                    v["compiled_regs"] = int(p_regs)
                elif int(v["compiled_regs"]) != int(p_regs):
                    v["compiler_metadata_conflict"] = True
                    any_metadata_conflict = True
                    warnings.append(
                        f"Register count contradiction on {v['variant_id']}: metadata={v['compiled_regs']} vs ptxas={p_regs}."
                    )
            if pk.get("spill_store_bytes") is not None:
                v["ptxas_spill_store_bytes"] = int(pk["spill_store_bytes"])
            if pk.get("spill_load_bytes") is not None:
                v["ptxas_spill_load_bytes"] = int(pk["spill_load_bytes"])

    # Compute source scan completeness separately from non-Python PTX/SASS/cubin/ptxas audit caps (kills R6 P1-08 & R11 P2-07!)
    dir_walk_complete = bool(walk_errors == 0 and not scan_truncated and dir_walk_and_source_files_skipped == 0 and dirs_skipped == 0)
    scan_complete = bool(dir_walk_complete and files_skipped == 0)
    source_inspection_complete = bool(
        dir_walk_complete
        and not output_code_truncated
        and not source_size_truncated
        and source_parse_failures == 0
        and embedded_source_parse_failures == 0
    )

    # Attach source lines to compiled-only variants ONLY when strictly 1 unique `(file, origin)` definition exists!
    any_compiled_evidence = False
    linked_kernels: list[dict[str, Any]] = []
    any_spill_true = False
    all_confirmed_zero_spill = True

    for key in sorted(variants.keys()):
        v = variants[key]
        kn = v["kernel_name"]
        if not v["pytorch_source_lines"] and v["source_provenance_scope"] is None:
            all_defs = source_defs_by_symbol.get(kn, [])
            same_dir_defs = [d for d in all_defs if d["rdir"] == v["cache_subdir"]]
            if len(same_dir_defs) == 1:
                if same_dir_defs[0]["notes"]:
                    if source_inspection_complete:
                        v["pytorch_source_lines"] = list(same_dir_defs[0]["notes"])
                        v["source_notes_truncated"] = bool(same_dir_defs[0]["truncated"])
                        v["source_provenance_file"] = same_dir_defs[0]["file"]
                        v["source_provenance_scope"] = "unique_same_dir_definition"
                    else:
                        v["source_provenance_scope"] = "unique_among_inspected_definitions"
            elif len(same_dir_defs) > 1:
                v["source_provenance_scope"] = "ambiguous_multiple_definitions_same_dir"
            elif len(all_defs) == 1:
                if all_defs[0]["notes"]:
                    if source_inspection_complete:
                        v["pytorch_source_lines"] = list(all_defs[0]["notes"])
                        v["source_notes_truncated"] = bool(all_defs[0]["truncated"])
                        v["source_provenance_file"] = all_defs[0]["file"]
                        v["source_provenance_scope"] = "unique_tree_definition"
                    else:
                        v["source_provenance_scope"] = "unique_among_inspected_definitions"
            elif len(all_defs) > 1:
                v["source_provenance_scope"] = "ambiguous_multiple_definitions_tree"

        has_valid_pe = isinstance(v["ptxas_entry"], dict) and any(
            v["ptxas_entry"].get(pk_f) is not None
            for pk_f in ("registers", "registers_used", "spill_store_bytes", "spill_stores_bytes", "spill_load_bytes", "spill_loads_bytes", "has_register_spill")
        )
        valid_sass_audit = isinstance(v["sass_audit"], dict) and v["sass_audit"].get("parsed") is not False
        has_compiled = any(
            x is not None
            for x in (
                v["compiled_regs"],
                v["compiled_shared_bytes"],
                v["triton_n_spills"],
                v["ptxas_spill_store_bytes"],
                v["ptxas_spill_load_bytes"],
            )
        ) or has_valid_pe or valid_sass_audit
        if has_compiled:
            any_compiled_evidence = True

        # Share ONE canonical spill status derivation across raw cache inspection & pre-parsed validation (kills R8 P0-04!)
        derived_sp, derived_err = _derive_cache_variant_spill_status(v)
        if derived_err is not None or derived_sp == "CONFLICTING":
            warnings.append(
                f"Spill contradiction on {v['variant_id']}: "
                + (derived_err if derived_err is not None else f"triton_n_spills={v['triton_n_spills']} vs ptxas=({v['ptxas_spill_store_bytes']}B st, {v['ptxas_spill_load_bytes']}B ld).")
            )
            v["compiler_metadata_conflict"] = True
            any_metadata_conflict = True
            v["spill_evidence_status"] = "CONFLICTING"
            all_confirmed_zero_spill = False
        elif derived_sp == "SPILL_DETECTED":
            v["spill_evidence_status"] = "SPILL_DETECTED"
            any_spill_true = True
            all_confirmed_zero_spill = False
        elif derived_sp == "CONFIRMED_ZERO_SPILL":
            v["spill_evidence_status"] = "CONFIRMED_ZERO_SPILL"
        else:
            v["spill_evidence_status"] = "UNVERIFIED"
            all_confirmed_zero_spill = False

        linked_kernels.append(v)

    any_truncated = bool(
        scan_truncated
        or output_code_truncated
        or ptx_truncated
        or sass_truncated
        or cubin_truncated
        or ptxas_truncated
        or source_size_truncated
    )
    uninspected_cubin_count = len(cubin_files) if not disassemble_cubin else max(0, len(cubin_files) - cubins_parsed_ok)
    variant_linking_complete = bool(not variant_linking_ambiguous and not any_metadata_conflict)
    all_variants_have_spill_evidence = bool(
        linked_kernels
        and all(v["spill_evidence_status"] in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED") for v in linked_kernels)
    )
    # Explicit set of incompleteness reasons so exemption ONLY applies when the sole reason is unrequested cubins (kills R6 P0-09!)
    incomplete_reasons: list[str] = []
    if not scan_complete:
        incomplete_reasons.append("scan_incomplete")
    if any_truncated:
        incomplete_reasons.append("scan_truncated")
    if cubin_disassembly_incomplete:
        incomplete_reasons.append("cubin_disassembly_failed_or_missing_tool")
    elif uninspected_cubin_count > 0 and not disassemble_cubin:
        incomplete_reasons.append("uninspected_cubins_not_requested")
    if files_failed > 0:
        incomplete_reasons.append("files_failed")
    if source_parse_failures > 0:
        incomplete_reasons.append("source_parse_failures")
    if embedded_source_parse_failures > 0:
        incomplete_reasons.append("embedded_source_parse_failures")
    if sass_inspection_incomplete:
        incomplete_reasons.append("sass_inspection_incomplete")
    if not variant_linking_complete:
        incomplete_reasons.append("variant_linking_incomplete")
    if linked_kernels and not all_variants_have_spill_evidence:
        incomplete_reasons.append("variants_missing_spill_evidence")

    sass_inspection_complete = not sass_inspection_incomplete
    # Align producer & validator completeness semantics: incomplete SASS blocks `spill_evidence_complete` so partial caches remain valid and preserve positive spill refutation! (Kills R13 P0-04!)
    spill_evidence_complete = bool(
        scan_complete
        and not any_truncated
        and not cubin_disassembly_incomplete
        and uninspected_cubin_count == 0
        and files_failed == 0
        and embedded_source_parse_failures == 0
        and sass_inspection_complete
        and variant_linking_complete
        and all_variants_have_spill_evidence
    )
    coverage_complete = bool(spill_evidence_complete and source_inspection_complete and sass_inspection_complete)

    if any_spill_true:
        any_compiled_spill: bool | None = True
    elif spill_evidence_complete and all_confirmed_zero_spill:
        any_compiled_spill = False
    else:
        any_compiled_spill = None

    if not linked_kernels:
        evidence = "UNPARSED"
        status = "parse_error" if (files_failed > 0 or walk_errors > 0 or embedded_source_parse_failures > 0) else "empty"
    elif any_compiled_evidence:
        evidence = "COMPILED"
        status = "partial" if not coverage_complete else "ok"
    else:
        evidence = "STATIC"
        status = "partial" if not coverage_complete else "ok"

    return _sanitize_json(
        {
            "status": status,
            "evidence": evidence,
            "cache_dir": str(root),
            "device": dev_obj.name if dev_obj is not None else None,
            "scan_telemetry": {
                "files_discovered": files_discovered,
                "files_examined": files_examined,
                "files_parsed": files_parsed,
                "files_skipped": files_skipped,
                "dirs_skipped": dirs_skipped,
                "files_failed": files_failed,
                "source_parse_failures": source_parse_failures,
                "embedded_source_parse_failures": embedded_source_parse_failures,
                "walk_errors": walk_errors,
                "disassemble_cubin_requested": bool(disassemble_cubin),
                "uninspected_cubin_count": uninspected_cubin_count,
                "cubin_disassembly_incomplete": cubin_disassembly_incomplete,
                "scan_truncated": scan_truncated,
                "any_truncated": any_truncated,
                "scan_complete": scan_complete,
                "source_inspection_complete": source_inspection_complete,
                "sass_inspection_complete": sass_inspection_complete,
                "variant_linking_complete": variant_linking_complete,
                "spill_evidence_complete": spill_evidence_complete,
                "coverage_complete": coverage_complete,
                "incomplete_reasons": incomplete_reasons,
            },
            "n_output_code_files": len(output_code_files),
            "n_triton_meta_jsons": len(triton_jsons),
            "n_ptx_files": len(ptx_files),
            "n_sass_files": len(sass_files),
            "n_cubin_files": len(cubin_files),
            "n_ptxas_logs": len(ptxas_files),
            "n_linked_kernels": len(linked_kernels),
            "any_compiled_spill": any_compiled_spill,
            "kernels": linked_kernels,
            "parse_errors": parse_errors[:20],
            "warnings": list(dict.fromkeys(warnings)),
        }
    )


# ---------------------------------------------------------------------------
# 4. Unified Identity-Bound Predicted-vs-Measured / Compiled Reconciliation
# ---------------------------------------------------------------------------

_METADATA_ID_SUFFIX_RE = re.compile(r"\s*\(\s*id\s*=\s*\d+\s*\)\s*$")


def _symbol_stem(name: str) -> str:
    """Case-sensitive symbol normalization: strips ONLY validated trailing `(id=<digits>)` metadata, preserving C++ overloads!"""
    s = name.strip()
    return _METADATA_ID_SUFFIX_RE.sub("", s).strip()


def _symbols_strictly_match(a: str, b: str) -> bool:
    """Strict case-sensitive, order-independent identity match (preserves `Gemm` vs `gemm` and `foo(float*)` vs `foo(double*)`)."""
    sa = a.strip()
    sb = b.strip()
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    return _symbol_stem(sa) == _symbol_stem(sb)


def _match_by_target(items: list[Any], name_fn: Any, target_name: str) -> tuple[list[Any], str]:
    """Case-sensitive, order-invariant symbol selector including all metadata `(id=...)` stem equivalents together."""
    t_exact = target_name.strip()
    t_stem = _symbol_stem(target_name)
    matched = [it for it in items if _symbol_stem(str(name_fn(it) or "")) == t_stem]
    if not matched:
        return [], "none"
    all_exact = all(str(name_fn(it) or "").strip() == t_exact for it in matched)
    return matched, ("exact" if all_exact else "stem")


def _resolve_plan_schedule(
    plan: dict[str, Any] | None,
    target_kernel_name: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """Select the single matching schedule prediction from `plan` without fabricating missing target identities."""
    if not isinstance(plan, dict):
        return None, "no_plan"
    candidates: list[dict[str, Any]] = []
    raw_ks = plan.get("kernel_schedules")
    if isinstance(raw_ks, list):
        for ks in raw_ks:
            if isinstance(ks, dict) and isinstance(ks.get("best_schedule"), dict):
                raw_t = ks.get("target")
                tgt = raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else None
                candidates.append({"family": "gemm", "target": tgt, "best": ks["best_schedule"]})
    ng = plan.get("non_gemm_schedules")
    if isinstance(ng, dict):
        for fam in ("attention", "reduction", "moe"):
            raw_fam = ng.get(fam)
            if isinstance(raw_fam, list):
                for item in raw_fam:
                    if isinstance(item, dict) and isinstance(item.get("best_schedule"), dict):
                        raw_t = item.get("target")
                        tgt = raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else None
                        candidates.append({"family": fam, "target": tgt, "best": item["best_schedule"]})

    if not candidates:
        return None, "no_feasible_schedule_in_plan"
    if target_kernel_name is not None:
        named_cands = [c for c in candidates if c["target"] is not None]
        matched, mode = _match_by_target(named_cands, lambda c: c["target"], target_kernel_name)
        if len(matched) == 1:
            return matched[0], f"matched_by_target_{mode}"
        if len(matched) > 1:
            return None, f"ambiguous_plan_match({len(matched)} schedules match {target_kernel_name!r})"
        return None, f"target_kernel_name {target_kernel_name!r} did not match any named schedule in plan"
    if len(candidates) == 1:
        if candidates[0]["target"] is None:
            return candidates[0], "single_schedule_plan_missing_target_identity"
        return candidates[0], "single_schedule_plan"
    return None, f"ambiguous_multi_schedule_plan({len(candidates)} schedules; pass target_kernel_name to bind identity)"


_NCU_DISPLAY_ROUND_TOL: dict[str, float] = {
    "duration_us": 0.0015,
    "registers_per_thread": 0.0,
    "theoretical_occupancy_pct": 0.015,
    "achieved_occupancy_pct": 0.015,
    "gmem_load_sectors": 0.15,
    "gmem_load_requests": 0.15,
    "gmem_load_efficiency_pct": 0.015,
    "gmem_load_sectors_per_req": 0.0015,
    "smem_bank_conflicts_ld": 0.15,
    "smem_bank_conflicts_st": 0.15,
    "smem_bank_conflicts_total": 0.15,
    "smem_ld_requests": 0.15,
    "smem_st_requests": 0.15,
    "smem_requests_total": 0.15,
    "smem_ld_wavefronts": 0.15,
    "smem_st_wavefronts": 0.15,
    "smem_wavefronts_total": 0.15,
    "compute_throughput_pct": 0.015,
    "dram_throughput_pct": 0.015,
    "memory_subsystem_throughput_pct": 0.015,
    "l1_hit_rate_pct": 0.015,
    "l2_hit_rate_pct": 0.015,
}

_NCU_DISPLAY_ROUND_DIGITS: dict[str, int] = {
    "duration_us": 3,
    "registers_per_thread": 0,
    "theoretical_occupancy_pct": 2,
    "achieved_occupancy_pct": 2,
    "gmem_load_sectors": 1,
    "gmem_load_requests": 1,
    "gmem_load_efficiency_pct": 2,
    "gmem_load_sectors_per_req": 3,
    "smem_bank_conflicts_ld": 1,
    "smem_bank_conflicts_st": 1,
    "smem_bank_conflicts_total": 1,
    "smem_ld_requests": 1,
    "smem_st_requests": 1,
    "smem_requests_total": 1,
    "smem_ld_wavefronts": 1,
    "smem_st_wavefronts": 1,
    "smem_wavefronts_total": 1,
    "compute_throughput_pct": 2,
    "dram_throughput_pct": 2,
    "memory_subsystem_throughput_pct": 2,
    "l1_hit_rate_pct": 2,
    "l2_hit_rate_pct": 2,
    "shared_mem_per_block_kib": 3,
    "shared_mem_allocated_kib": 3,
    "shared_mem_static_kib": 3,
    "shared_mem_dynamic_kib": 3,
}

_NCU_PCT_0_100_KEYS = frozenset(
    {
        "theoretical_occupancy_pct",
        "achieved_occupancy_pct",
        "gmem_load_efficiency_pct",
        "l1_hit_rate_pct",
        "l2_hit_rate_pct",
    }
)
_NCU_PCT_0_300_KEYS = frozenset(
    {
        "compute_throughput_pct",
        "dram_throughput_pct",
        "memory_subsystem_throughput_pct",
    }
)
_NCU_AUX_COUNTER_KEYS = (
    "shared_mem_per_block_kib",
    "shared_mem_allocated_kib",
    "shared_mem_static_kib",
    "shared_mem_dynamic_kib",
)
_NCU_AUX_ROUND_TOL: dict[str, float] = {k: 0.0015 for k in _NCU_AUX_COUNTER_KEYS}
_VALID_NCU_SMEM_COV = frozenset({"complete", "partial_ld_only", "partial_st_only", "none"})


_NCU_INTERNAL_SLOT_TO_PUBLIC: dict[str, tuple[str, ...]] = {
    "smem_static": ("shared_mem_static_kib",),
    "smem_dynamic": ("shared_mem_dynamic_kib",),
    "smem_requested": ("shared_mem_per_block_kib",),
    "smem_allocated": ("shared_mem_allocated_kib",),
    "duration": ("duration_us",),
}


def _canonical_launch_id_key(raw_kid: Any) -> Any:
    """Canonical hashable launch ID key unifying ASCII int and decimal str safely beyond int_max_str_digits (kills R9 P1-06, R10 P1-10 & R11 P1-02!)."""
    if raw_kid is None or isinstance(raw_kid, bool):
        return None
    if isinstance(raw_kid, int):
        return ("int", raw_kid)
    if isinstance(raw_kid, str):
        s = raw_kid.strip()
        if not s:
            return None
        if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", s):
            if s == "-0":
                return ("int", 0)
            try:
                return ("int", int(s))
            except ValueError:
                return ("big_int_str", s)
        return ("str", s)
    return ("other", _fmt_val_safe(raw_kid))


def _check_sum_identity(
    eff: dict[str, float | None],
    idx: int,
    tot_key: str,
    ld_key: str,
    st_key: str,
    *,
    is_raw: bool = False,
    coverage: str | None = None,
) -> str | None:
    tot = eff.get(tot_key)
    ld = eff.get(ld_key)
    st = eff.get(st_key)
    if tot is None:
        return None
    base_tol = 1e-6 if is_raw else 0.2
    # Strictly forbid zero-vs-positive fabrication regardless of rounding tolerance (kills R8 P0-06 & R9 P0-05!)
    if ld is not None and st is not None:
        if ld == 0.0 and st == 0.0 and tot > 0.0:
            return f"ncu kernels[{idx}] fabricated positive {tot_key}={tot} with 0 {ld_key} and 0 {st_key}"
        if tot == 0.0 and (ld > 0.0 or st > 0.0):
            return f"ncu kernels[{idx}] contradictory {tot_key}=0 with positive {ld_key}/{st_key}"
        s_ls = ld + st
        if not math.isfinite(s_ls):
            return f"ncu kernels[{idx}] {ld_key}+{st_key} overflowed float64 against finite {tot_key}={tot}"
        # Raw unrounded sums must agree to float64 ULP precision (never 1e-6 relative slack on exact integer counts! Kills R13 P1-03!).
        ulp_tol = 4.0 * math.ulp(max(1.0, abs(tot), abs(s_ls)))
        sum_tol = ulp_tol if is_raw else max(0.2, ulp_tol)
        if abs(tot - s_ls) > sum_tol:
            return f"ncu kernels[{idx}] contradictory {tot_key}={tot} vs {ld_key}+{st_key}={s_ls}"
    elif ld is not None:
        if ld > 0.0 and tot == 0.0:
            return f"ncu kernels[{idx}] contradictory {tot_key}=0 with positive {ld_key}={ld}"
        if coverage == "partial_ld_only":
            if ld == 0.0 and tot > 0.0:
                return f"ncu kernels[{idx}] fabricated positive {tot_key}={tot} with {ld_key}=0 under partial_ld_only coverage"
            # Parser copies single-direction partial totals directly (`tot == ld`), so enforce exact/display equality (no large relative slack! Kills R10 P1-07!)
            partial_tol = 0.0 if is_raw else 0.15
            if abs(tot - ld) > partial_tol:
                return f"ncu kernels[{idx}] partial_ld_only {tot_key}={tot} contradicts {ld_key}={ld}"
        # Uniform unlabeled (`coverage is None`) semantics: `total` is a superset `tot >= ld` regardless of whether `ld == 0` or `ld > 0` (kills R11 P1-04!)
        if tot + base_tol < ld:
            return f"ncu kernels[{idx}] {tot_key}={tot} < {ld_key}={ld}"
    elif st is not None:
        if st > 0.0 and tot == 0.0:
            return f"ncu kernels[{idx}] contradictory {tot_key}=0 with positive {st_key}={st}"
        if coverage == "partial_st_only":
            if st == 0.0 and tot > 0.0:
                return f"ncu kernels[{idx}] fabricated positive {tot_key}={tot} with {st_key}=0 under partial_st_only coverage"
            partial_tol = 0.0 if is_raw else 0.15
            if abs(tot - st) > partial_tol:
                return f"ncu kernels[{idx}] partial_st_only {tot_key}={tot} contradicts {st_key}={st}"
        if tot + base_tol < st:
            return f"ncu kernels[{idx}] {tot_key}={tot} < {st_key}={st}"
    return None


def _ncu_kernel_has_any_counter(k: dict[str, Any]) -> bool:
    rm = k.get("raw_metrics") if isinstance(k.get("raw_metrics"), dict) else {}
    for fkey in _NCU_DISPLAY_ROUND_TOL:
        if k.get(fkey) is not None or rm.get(fkey) is not None:
            return True
    for akey in _NCU_AUX_COUNTER_KEYS:
        if k.get(akey) is not None or rm.get(akey) is not None:
            return True
    for skey in ("warp_stalls_pct", "warp_stalls_cycles_per_issue"):
        for src in (k, rm):
            sv = src.get(skey)
            if isinstance(sv, dict) and any(v is not None for v in sv.values()):
                return True
    return False


def _validate_preparsed_ncu(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "ncu artifact is not a dict"
    if rep.get("status") != "ok" or rep.get("evidence") != "MEASURED":
        return False, f"ncu status/evidence not MEASURED ok ({_fmt_val_safe(rep.get('status'))}, {_fmt_val_safe(rep.get('evidence'))})"
    ks = rep.get("kernels")
    if not isinstance(ks, list) or len(ks) == 0:
        return False, "ncu kernels field is missing, empty, or not a list"
    if "identity_ambiguous" in rep and rep["identity_ambiguous"] is not None and not isinstance(rep["identity_ambiguous"], bool):
        return False, "ncu identity_ambiguous must be bool"
    amb_k_list = rep.get("identity_ambiguous_kernels")
    if amb_k_list is not None:
        if not isinstance(amb_k_list, list) or any(not isinstance(x, str) or not x.strip() for x in amb_k_list):
            return False, "ncu identity_ambiguous_kernels must be list[str]"
    amb_k_set = {x.strip() for x in (amb_k_list or [])}
    amb_seg_raw = rep.get("identity_ambiguous_segments")
    amb_seg_set: set[tuple[int, str]] | None = None
    if amb_seg_raw is not None:
        if not isinstance(amb_seg_raw, list):
            return False, "ncu identity_ambiguous_segments must be a list"
        amb_seg_set = set()
        for item in amb_seg_raw:
            if not isinstance(item, dict):
                return False, "ncu identity_ambiguous_segments entries must be dicts"
            seg_i = _strict_nonneg_int(item.get("report_segment"))
            kn_i = item.get("kernel_name")
            if seg_i is None or not isinstance(kn_i, str) or not kn_i.strip():
                return False, "ncu identity_ambiguous_segments entry has invalid report_segment/kernel_name"
            amb_seg_set.add((seg_i, kn_i.strip()))
    # Cross-validate artifact-level ambiguity lists so empty segment list NEVER masks kernel-level ambiguity (kills R10 P0-04!)
    if amb_seg_set is not None and amb_k_list is not None:
        if {kn_s for _, kn_s in amb_seg_set} != amb_k_set:
            return False, "ncu identity_ambiguous_segments contradicts identity_ambiguous_kernels"
    if rep.get("identity_ambiguous") is False and (amb_k_set or (amb_seg_set and len(amb_seg_set) > 0)):
        return False, "ncu identity_ambiguous=False contradicted by non-empty identity_ambiguous_kernels/segments"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None:
            if not isinstance(wv, list):
                return False, f"ncu {w_key} must be a list"
            if w_key == "parse_errors":
                if any((not isinstance(e, str)) or (not e.strip()) for e in wv):
                    return False, "ncu parse_errors entries must be non-empty strings"
                if len(wv) > 0:
                    return False, "ncu status='ok' contradicted by non-empty parse_errors"
    any_parsed_counter = False
    seen_launch_seqs: set[int] = set()
    seen_seg_ids: dict[tuple[int, Any], list[dict[str, Any]]] = {}
    for idx, k in enumerate(ks):
        if not isinstance(k, dict):
            return False, f"ncu kernels[{idx}] is not a dict"
        kn = k.get("kernel_name")
        if not isinstance(kn, str) or not kn.strip():
            return False, f"ncu kernels[{idx}].kernel_name invalid"
        for ikey in ("report_segment", "launch_seq"):
            if ikey in k and k[ikey] is not None:
                if _strict_nonneg_int(k[ikey]) is None:
                    return False, f"ncu kernels[{idx}].{ikey} must be a non-negative int, got {_fmt_val_safe(k[ikey])}"
        # Reject duplicate launch_seq across launches using safe big-int formatting (kills R8 P1-09 & R9 P1-07!)
        if k.get("launch_seq") is not None:
            lseq_v = int(k["launch_seq"])
            if lseq_v in seen_launch_seqs:
                return False, f"ncu kernels[{idx}] duplicate launch_seq={_fmt_int_safe(lseq_v)}"
            seen_launch_seqs.add(lseq_v)
        for bkey in ("parsed", "identity_ambiguous", "gmem_load_sectors_per_req_from_scaled_units"):
            bv = k.get(bkey)
            if bv is not None and not isinstance(bv, bool):
                return False, f"ncu kernels[{idx}].{bkey} must be bool"
        seg_v = int(k.get("report_segment") or 0)
        # Scope artifact-level ambiguity by `(report_segment, kernel_name)` ONLY when non-empty (kills R9 P1-08, R10 P0-04 & P2-05!)
        if amb_seg_set:
            if (seg_v, kn.strip()) in amb_seg_set and k.get("identity_ambiguous") is False:
                return False, f"ncu kernels[{idx}] ({kn!r}, segment={_fmt_int_safe(seg_v)}) claims identity_ambiguous=False contradicting identity_ambiguous_segments"
        elif amb_k_set and kn.strip() in amb_k_set and k.get("identity_ambiguous") is False:
            return False, f"ncu kernels[{idx}] ({kn!r}) claims identity_ambiguous=False contradicting identity_ambiguous_kernels"
        if rep.get("format") == "details_long" and _canonical_launch_id_key(k.get("id")) is None and k.get("identity_ambiguous") is not True:
            return False, f"ncu details_long kernels[{idx}] missing launch id must set identity_ambiguous=True"
        # Track duplicate `(report_segment, id)` safely without calling `str(10**5000)` (kills R9 P1-06!)
        raw_kid = k.get("id")
        kid_key = _canonical_launch_id_key(raw_kid)
        if kid_key is not None:
            seen_seg_ids.setdefault((seg_v, kid_key), []).append(k)
        cslots = k.get("conflicting_slots")
        if cslots is not None:
            if not isinstance(cslots, list) or any(not isinstance(s, str) for s in cslots):
                return False, f"ncu kernels[{idx}].conflicting_slots must be list[str]"
        islots = k.get("invalid_slots")
        if islots is not None:
            if not isinstance(islots, list) or any(not isinstance(s, str) for s in islots):
                return False, f"ncu kernels[{idx}].invalid_slots must be list[str]"
        rm = k.get("raw_metrics")
        if rm is not None and not isinstance(rm, dict):
            return False, f"ncu kernels[{idx}].raw_metrics must be dict"
        if isinstance(rm, dict) and "exact_rationals" in rm and rm["exact_rationals"] is not None:
            er_m = rm["exact_rationals"]
            if not isinstance(er_m, dict):
                return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals must be dict"
            for er_k, er_v in er_m.items():
                if not isinstance(er_k, str) or not isinstance(er_v, str) or "/" not in er_v or len(er_v) > 2048:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] malformed"
                try:
                    er_fr = Fraction(er_v)
                except Exception:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] invalid rational"
                er_flt = _frac_to_finite_float(er_fr)
                if er_flt is None:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] overflows float64"
                if er_fr < 0:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] negative: {er_v}"
                if er_k == "registers_per_thread" and (er_fr.denominator != 1 or _valid_regs_domain(int(er_fr)) is None):
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] out of physical domain [1..255]"
                if er_k in _NCU_PCT_0_100_KEYS and er_fr > 100:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] exceeds 100%"
                if er_k in _NCU_PCT_0_300_KEYS and er_fr > 300:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] exceeds 300%"
                if er_k in rm:
                    rm_cmp = rm[er_k]
                    if rm_cmp is None:
                        return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts raw_metrics.{er_k}=None"
                    rm_flt = _finite_float_or_none(rm_cmp)
                    if isinstance(rm_cmp, (int, float)) and not isinstance(rm_cmp, bool) and rm_flt is not None:
                        if er_flt != rm_flt:
                            return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts {rm_cmp}"
                if er_k in k:
                    k_cmp = k[er_k]
                    if k_cmp is None:
                        return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts top-level {er_k}=None"
                    k_flt = _finite_float_or_none(k_cmp)
                    if isinstance(k_cmp, (int, float)) and not isinstance(k_cmp, bool) and k_flt is not None:
                        disp_tol = _NCU_DISPLAY_ROUND_TOL.get(er_k, _NCU_AUX_ROUND_TOL.get(er_k, 0.0015))
                        eff_tol = min(disp_tol, 0.5 * (10.0 ** (-_NCU_DISPLAY_ROUND_DIGITS[er_k]))) if er_k in _NCU_DISPLAY_ROUND_DIGITS else disp_tol
                        if er_fr == 0 and k_flt > 0.0:
                            return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}]=0 contradicts top-level {k_cmp}"
                        if abs(er_flt - k_flt) > (eff_tol + 4.0 * math.ulp(max(1.0, abs(er_flt), abs(k_flt)))):
                            return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts top-level {k_cmp}"
        # Validate types, finiteness, non-negativity, AND physical domains on main AND auxiliary counters (kills R6 P1-11 & P1-01!)
        all_scalar_keys = tuple(_NCU_DISPLAY_ROUND_TOL.keys()) + _NCU_AUX_COUNTER_KEYS
        for src in (k, rm) if isinstance(rm, dict) else (k,):
            for fkey in all_scalar_keys:
                if fkey in src and src[fkey] is not None:
                    v = src[fkey]
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        return False, f"ncu kernels[{idx}].{fkey} has non-numeric value {_fmt_val_safe(v)}"
                    fv = _finite_float_or_none(v)
                    if fv is None or fv < 0.0:
                        return False, f"ncu kernels[{idx}].{fkey} has negative/non-finite value {_fmt_val_safe(v)}"
                    if fkey == "registers_per_thread" and _valid_regs_domain(v) is None:
                        return False, f"ncu kernels[{idx}].registers_per_thread out of physical domain [1..255]: {_fmt_val_safe(v)}"
                    if fkey in _NCU_PCT_0_100_KEYS and fv > 100.0:
                        return False, f"ncu kernels[{idx}].{fkey} exceeds 100%: {_fmt_val_safe(v)}"
                    if fkey in _NCU_PCT_0_300_KEYS and fv > 300.0:
                        return False, f"ncu kernels[{idx}].{fkey} exceeds 300%: {_fmt_val_safe(v)}"
        # Validate stall dictionaries on BOTH top-level AND raw_metrics + cross-check consistency (kills R6 P1-11 & R8 P1-11!)
        for skey, max_sval in (("warp_stalls_pct", 100.0), ("warp_stalls_cycles_per_issue", None)):
            for src_lbl, src in (("top-level", k), ("raw_metrics", rm)) if isinstance(rm, dict) else (("top-level", k),):
                if skey in src and src[skey] is not None:
                    sv = src[skey]
                    if not isinstance(sv, dict):
                        return False, f"ncu kernels[{idx}] {src_lbl} {skey} must be a dict"
                    seen_st_keys: set[str] = set()
                    for st_name, st_val in sv.items():
                        if not isinstance(st_name, str) or not st_name.strip():
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey} has invalid stall key {_fmt_val_safe(st_name)}"
                        st_clean = st_name.strip()
                        if st_clean in seen_st_keys:
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey} has duplicate stripped stall key {st_clean!r}"
                        seen_st_keys.add(st_clean)
                        if st_val is None:
                            continue
                        if isinstance(st_val, bool) or not isinstance(st_val, (int, float)):
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey}[{st_name!r}] has non-numeric value {_fmt_val_safe(st_val)}"
                        sfv = _finite_float_or_none(st_val)
                        if sfv is None or sfv < 0.0 or (max_sval is not None and sfv > max_sval):
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey}[{st_name!r}] out of domain: {_fmt_val_safe(st_val)}"
            if isinstance(rm, dict) and skey in k and skey in rm:
                k_sv = k[skey]
                r_sv = rm[skey]
                if (k_sv is None) != (r_sv is None):
                    return False, f"ncu kernels[{idx}] top-level {skey} contradicts raw_metrics.{skey}"
                if isinstance(k_sv, dict) and isinstance(r_sv, dict):
                    k_clean = {sk.strip(): float(sv) for sk, sv in k_sv.items() if sv is not None}
                    r_clean = {sk.strip(): float(sv) for sk, sv in r_sv.items() if sv is not None}
                    if set(k_clean.keys()) != set(r_clean.keys()):
                        return False, f"ncu kernels[{idx}] top-level {skey} keys contradict raw_metrics.{skey}"
                    for sk_c in k_clean:
                        # Directional zero/positive consistency + 3-decimal display rounding tolerance 0.0015 (kills R9 P2-05 & R13 P1-04!)
                        kv_st = k_clean[sk_c]
                        rv_st = r_clean[sk_c]
                        if rv_st == 0.0 and kv_st > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {skey}[{sk_c!r}]={kv_st} contradicts raw_metrics=0.0"
                        if rv_st > 0.0 and kv_st == 0.0 and round(rv_st, 3) > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {skey}[{sk_c!r}]=0.0 contradicts positive raw_metrics={rv_st}"
                        if abs(kv_st - rv_st) > max(0.0015, 1e-9 * max(1.0, abs(rv_st))):
                            return False, f"ncu kernels[{idx}] top-level {skey}[{sk_c!r}]={kv_st} contradicts raw_metrics={rv_st}"
        # Validate top-level vs raw_metrics consistency (including None vs non-None shadowing — kills P0-08 & R9 P2-05!)
        if isinstance(rm, dict):
            rm_scaled = rm.get("gmem_load_sectors_per_req_from_scaled_units")
            if rm_scaled is not None and not isinstance(rm_scaled, bool):
                return False, f"ncu kernels[{idx}].raw_metrics.gmem_load_sectors_per_req_from_scaled_units must be bool"
            if (
                "gmem_load_sectors_per_req_from_scaled_units" in k
                and "gmem_load_sectors_per_req_from_scaled_units" in rm
                and k["gmem_load_sectors_per_req_from_scaled_units"] is not None
                and rm_scaled is not None
                and k["gmem_load_sectors_per_req_from_scaled_units"] != rm_scaled
            ):
                return False, f"ncu kernels[{idx}] top-level gmem_load_sectors_per_req_from_scaled_units contradicts raw_metrics"
            for fkey in all_scalar_keys:
                rtol_v = _NCU_DISPLAY_ROUND_TOL.get(fkey, _NCU_AUX_ROUND_TOL.get(fkey, 0.0015))
                if fkey in k and fkey in rm:
                    if (k[fkey] is None) != (rm[fkey] is None):
                        return False, (
                            f"ncu kernels[{idx}] top-level {fkey}={_fmt_val_safe(k[fkey])} "
                            f"contradicts raw_metrics={_fmt_val_safe(rm[fkey])}"
                        )
                    if k[fkey] is not None and rm[fkey] is not None:
                        kv_f = float(k[fkey])
                        rv_f = float(rm[fkey])
                        # Directional zero/positive consistency: raw=0 NEVER rounds to positive display, and positive raw can display 0 ONLY if round(raw, digits) == 0 (kills R12 P0-06!)
                        if rv_f == 0.0 and kv_f > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {fkey}={kv_f} contradicts raw_metrics=0.0"
                        rdig = _NCU_DISPLAY_ROUND_DIGITS.get(fkey, 3)
                        if rv_f > 0.0 and kv_f == 0.0 and round(rv_f, rdig) > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {fkey}=0.0 contradicts positive raw_metrics={rv_f}"
                        if abs(kv_f - rv_f) > max(rtol_v, 1e-9 * max(1.0, abs(rv_f))):
                            return False, f"ncu kernels[{idx}] top-level {fkey}={kv_f} contradicts raw_metrics={rv_f}"
        # Construct ONE unified effective metric view and enforce ALL coverage enums, sum identities & physical invariants (kills R9 P0-05, P0-06, P0-07, P2-07!)
        eff: dict[str, float | None] = {}
        er_map_v = rm.get("exact_rationals") if (isinstance(rm, dict) and isinstance(rm.get("exact_rationals"), dict)) else {}
        for fkey in _NCU_DISPLAY_ROUND_TOL:
            rv = rm.get(fkey) if isinstance(rm, dict) else None
            tv = k.get(fkey)
            if rv is not None:
                val_eff: float | None = float(rv)
            elif isinstance(er_map_v.get(fkey), str):
                val_eff = float(Fraction(er_map_v[fkey]))
            else:
                val_eff = float(tv) if tv is not None else None
            eff[fkey] = val_eff
        for cov_k, tot_k, ld_k, st_k in (
            ("bank_conflicts_coverage", "smem_bank_conflicts_total", "smem_bank_conflicts_ld", "smem_bank_conflicts_st"),
            ("smem_requests_coverage", "smem_requests_total", "smem_ld_requests", "smem_st_requests"),
            ("smem_wavefronts_coverage", "smem_wavefronts_total", "smem_ld_wavefronts", "smem_st_wavefronts"),
        ):
            cov_v = k.get(cov_k)
            if cov_v is not None:
                if not isinstance(cov_v, str) or cov_v not in _VALID_NCU_SMEM_COV:
                    return False, f"ncu kernels[{idx}].{cov_k} has invalid coverage label {_fmt_val_safe(cov_v)}"
                ld_p = eff.get(ld_k) is not None
                st_p = eff.get(st_k) is not None
                if cov_v == "partial_ld_only" and (not ld_p or st_p):
                    return False, f"ncu kernels[{idx}].{cov_k}='partial_ld_only' requires {ld_k} present and {st_k} absent"
                if cov_v == "partial_st_only" and (not st_p or ld_p):
                    return False, f"ncu kernels[{idx}].{cov_k}='partial_st_only' requires {st_k} present and {ld_k} absent"
                if cov_v == "complete" and not (ld_p and st_p):
                    return False, f"ncu kernels[{idx}].{cov_k}='complete' requires both {ld_k} and {st_k} present"
                if cov_v == "none":
                    if eff.get(tot_k) is not None:
                        return False, f"ncu kernels[{idx}].{cov_k}='none' contradicted by present {tot_k}"
                    both_overflow = bool(ld_p and st_p and not math.isfinite(float(eff[ld_k]) + float(eff[st_k])))
                    if (ld_p or st_p) and not both_overflow:
                        return False, f"ncu kernels[{idx}].{cov_k}='none' contradicted by present directional counter ({ld_k}/{st_k})"
            present_trip_keys = [kk for kk in (tot_k, ld_k, st_k) if eff.get(kk) is not None]
            all_raw_trip = bool(
                isinstance(rm, dict) and present_trip_keys and all(rm.get(kk) is not None for kk in present_trip_keys)
            )
            sum_err = _check_sum_identity(eff, idx, tot_k, ld_k, st_k, is_raw=all_raw_trip, coverage=cov_v)
            if sum_err:
                return False, sum_err
        # Reject physically contradictory SMEM zero-requests vs positive-wavefronts per-direction, on totals, AND total-vs-direction (kills R9 P0-06, R10 P0-02 & P0-03!)
        for req_k, wf_k in (
            ("smem_ld_requests", "smem_ld_wavefronts"),
            ("smem_st_requests", "smem_st_wavefronts"),
        ):
            rv_sm = eff.get(req_k)
            wv_sm = eff.get(wf_k)
            if rv_sm is not None and wv_sm is not None:
                if (rv_sm == 0.0 and wv_sm > 0.0) or (rv_sm > 0.0 and wv_sm == 0.0):
                    return False, f"ncu kernels[{idx}] contradictory {req_k}={rv_sm} vs {wf_k}={wv_sm}"
        rv_tot_sm = eff.get("smem_requests_total")
        wv_tot_sm = eff.get("smem_wavefronts_total")
        req_cov = k.get("smem_requests_coverage")
        wf_cov = k.get("smem_wavefronts_coverage")
        # Compare totals directly ONLY when both totals declare the SAME coverage scope (complete + partial_ld_only is legal when only stores exist; kills R11 P1-03!)
        if rv_tot_sm is not None and wv_tot_sm is not None and req_cov == wf_cov:
            if (rv_tot_sm == 0.0 and wv_tot_sm > 0.0) or (rv_tot_sm > 0.0 and wv_tot_sm == 0.0):
                return False, f"ncu kernels[{idx}] contradictory smem_requests_total={rv_tot_sm} ({req_cov}) vs smem_wavefronts_total={wv_tot_sm} ({wf_cov})"
        # Derive per-direction zero-traffic facts FIRST across BOTH requests AND wavefronts (unlabeled total uses superset semantics: 0 implies BOTH ld=0 and st=0; kills R12 P0-03!)
        req_implies_zero_ld = bool(
            eff.get("smem_ld_requests") == 0.0
            or (rv_tot_sm == 0.0 and req_cov in ("complete", "partial_ld_only", None))
        )
        req_implies_zero_st = bool(
            eff.get("smem_st_requests") == 0.0
            or (rv_tot_sm == 0.0 and req_cov in ("complete", "partial_st_only", None))
        )
        wf_implies_zero_ld = bool(
            eff.get("smem_ld_wavefronts") == 0.0
            or (wv_tot_sm == 0.0 and wf_cov in ("complete", "partial_ld_only", None))
        )
        wf_implies_zero_st = bool(
            eff.get("smem_st_wavefronts") == 0.0
            or (wv_tot_sm == 0.0 and wf_cov in ("complete", "partial_st_only", None))
        )
        zero_ld = req_implies_zero_ld or wf_implies_zero_ld
        zero_st = req_implies_zero_st or wf_implies_zero_st
        zero_all = zero_ld and zero_st
        if zero_ld and (
            (eff.get("smem_ld_requests") or 0.0) > 0.0
            or (eff.get("smem_ld_wavefronts") or 0.0) > 0.0
            or (eff.get("smem_bank_conflicts_ld") or 0.0) > 0.0
        ):
            return False, f"ncu kernels[{idx}] positive SMEM load traffic/conflicts contradicts zero SMEM load evidence"
        if zero_st and (
            (eff.get("smem_st_requests") or 0.0) > 0.0
            or (eff.get("smem_st_wavefronts") or 0.0) > 0.0
            or (eff.get("smem_bank_conflicts_st") or 0.0) > 0.0
        ):
            return False, f"ncu kernels[{idx}] positive SMEM store traffic/conflicts contradicts zero SMEM store evidence"
        bc_tot_v = eff.get("smem_bank_conflicts_total")
        bc_cov_v = k.get("bank_conflicts_coverage")
        no_ld_bc = bool(zero_ld or (eff.get("smem_bank_conflicts_ld") == 0.0))
        no_st_bc = bool(zero_st or (eff.get("smem_bank_conflicts_st") == 0.0))
        for tot_nm, tot_v_sm, tot_cov_sm in (
            ("smem_requests_total", rv_tot_sm, req_cov),
            ("smem_wavefronts_total", wv_tot_sm, wf_cov),
            ("smem_bank_conflicts_total", bc_tot_v, bc_cov_v),
        ):
            if tot_v_sm is not None and tot_v_sm > 0.0:
                dir_zero_all = (no_ld_bc and no_st_bc) if tot_nm == "smem_bank_conflicts_total" else zero_all
                dir_zero_ld = no_ld_bc if tot_nm == "smem_bank_conflicts_total" else zero_ld
                dir_zero_st = no_st_bc if tot_nm == "smem_bank_conflicts_total" else zero_st
                if (
                    dir_zero_all
                    or (tot_cov_sm == "partial_ld_only" and dir_zero_ld)
                    or (tot_cov_sm == "partial_st_only" and dir_zero_st)
                ):
                    return False, f"ncu kernels[{idx}] positive {tot_nm}={tot_v_sm} ({tot_cov_sm}) contradicts zero SMEM traffic evidence"
        # Validate `gmem_load_sectors`, `gmem_load_requests`, and `gmem_load_sectors_per_req` (kills R9 P2-07 & R13 P1-03!)
        g_sec = eff.get("gmem_load_sectors")
        g_req = eff.get("gmem_load_requests")
        g_spr = eff.get("gmem_load_sectors_per_req")
        if g_sec is not None and g_req is not None and g_req == 0.0 and g_sec > 0.0:
            return False, f"ncu kernels[{idx}] contradictory gmem_load_requests=0 with positive gmem_load_sectors={g_sec}"
        if g_sec is not None and g_sec > 0.0 and g_spr is not None and g_spr == 0.0:
            return False, f"ncu kernels[{idx}] contradictory gmem_load_sectors_per_req=0 with positive gmem_load_sectors={g_sec}"
        if g_sec is not None and g_req is not None and g_spr is not None:
            if g_req == 0.0:
                if g_spr > 0.0:
                    return False, f"ncu kernels[{idx}] gmem_load_sectors_per_req={g_spr} contradicts gmem_load_requests=0"
            else:
                exp_spr, spr_err_v = _safe_sectors_per_req(g_sec, g_req)
                if spr_err_v is not None or exp_spr is None:
                    return False, f"ncu kernels[{idx}] gmem_load_sectors/gmem_load_requests {spr_err_v or 'invalid'} against gmem_load_sectors_per_req={g_spr}"
                all_raw_spr = bool(
                    isinstance(rm, dict)
                    and rm.get("gmem_load_sectors") is not None
                    and rm.get("gmem_load_requests") is not None
                    and rm.get("gmem_load_sectors_per_req") is not None
                )
                if _get_raw_ncu_metric(k, "gmem_load_sectors_per_req_from_scaled_units") is True:
                    spr_tol = max(0.05, 0.05 * max(1.0, exp_spr, g_spr))
                elif all_raw_spr:
                    spr_tol = max(1e-9, 8.0 * math.ulp(max(1.0, exp_spr, g_spr)))
                else:
                    spr_tol = max(0.002, 1e-5 * max(1.0, exp_spr, g_spr))
                if abs(g_spr - exp_spr) > spr_tol:
                    return False, (
                        f"ncu kernels[{idx}] gmem_load_sectors_per_req={g_spr} contradicts "
                        f"gmem_load_sectors/gmem_load_requests={exp_spr:.4f}"
                    )
        # Unconditional shared_mem_coverage & static+dynamic==total & SMEM monotonicity identity check (NOT gated on coverage! Kills R13 P1-02 & R15 P1-05/P1-06!)
        eff_st_sm0 = _get_raw_ncu_metric(k, "shared_mem_static_kib")
        eff_dy_sm0 = _get_raw_ncu_metric(k, "shared_mem_dynamic_kib")
        eff_tot_sm0 = _get_raw_ncu_metric(k, "shared_mem_per_block_kib")
        eff_al_sm0 = _get_raw_ncu_metric(k, "shared_mem_allocated_kib")
        _sm_vals0 = [float(v) for v in (eff_st_sm0, eff_dy_sm0, eff_tot_sm0, eff_al_sm0) if v is not None]
        if any(not math.isfinite(sv) or sv < 0.0 for sv in _sm_vals0):
            return False, f"ncu kernels[{idx}] non-finite or negative shared_mem value"
        _sm_max0 = max([abs(sv) for sv in _sm_vals0] + [1.0])
        _sm_all_raw0 = bool(
            isinstance(rm, dict)
            and all(
                (v is None or rm.get(f_k) is not None)
                for f_k, v in (
                    ("shared_mem_static_kib", eff_st_sm0),
                    ("shared_mem_dynamic_kib", eff_dy_sm0),
                    ("shared_mem_per_block_kib", eff_tot_sm0),
                    ("shared_mem_allocated_kib", eff_al_sm0),
                )
            )
        )
        _sm_tol0 = (max(1e-6, 8.0 * math.ulp(_sm_max0)) if _sm_all_raw0 else max(0.15, 1e-4 * _sm_max0))
        _sm_mono_tol0 = max(0.15, 1e-4 * _sm_max0)
        _sm_req_mm_tol0 = (
            max(0.125, 1e-4 * _sm_max0)
            if (k.get("shared_mem_coverage") in (None, "complete_requested_direct"))
            else _sm_tol0
        )
        if eff_tot_sm0 is not None and eff_st_sm0 is not None and eff_dy_sm0 is not None:
            sum_req_sd0 = float(eff_st_sm0) + float(eff_dy_sm0)
            if not math.isfinite(sum_req_sd0) or abs(float(eff_tot_sm0) - sum_req_sd0) > _sm_req_mm_tol0:
                return False, (
                    f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} contradicts "
                    f"static+dynamic={sum_req_sd0}"
                )
        if eff_tot_sm0 is not None and eff_al_sm0 is not None and float(eff_tot_sm0) > float(eff_al_sm0) + _sm_mono_tol0:
            return False, f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} exceeds allocated={eff_al_sm0}"
        for _pk_nm, _pk_v in (("shared_mem_static_kib", eff_st_sm0), ("shared_mem_dynamic_kib", eff_dy_sm0)):
            if _pk_v is not None and eff_tot_sm0 is not None and float(_pk_v) > float(eff_tot_sm0) + _sm_mono_tol0:
                return False, f"ncu kernels[{idx}] {_pk_nm}={_pk_v} exceeds requested={eff_tot_sm0}"
            if _pk_v is not None and eff_al_sm0 is not None and float(_pk_v) > float(eff_al_sm0) + _sm_mono_tol0:
                return False, f"ncu kernels[{idx}] {_pk_nm}={_pk_v} exceeds allocated={eff_al_sm0}"

        smem_cov_decl = k.get("shared_mem_coverage")
        _valid_smem_cov_labels = {
            "complete_requested_direct",
            "complete_from_static_plus_dynamic",
            "partial_static_and_allocated",
            "partial_static_only",
            "partial_dynamic_and_allocated",
            "partial_dynamic_only",
            "allocated_only",
            "none",
        }
        if smem_cov_decl is not None:
            if not isinstance(smem_cov_decl, str) or smem_cov_decl not in _valid_smem_cov_labels:
                return False, f"ncu kernels[{idx}].shared_mem_coverage has invalid label {_fmt_val_safe(smem_cov_decl)}"
            if smem_cov_decl == "complete_from_static_plus_dynamic":
                if eff_st_sm0 is None or eff_dy_sm0 is None or eff_tot_sm0 is None:
                    return False, (
                        f"ncu kernels[{idx}].shared_mem_coverage='complete_from_static_plus_dynamic' "
                        "requires shared_mem_static_kib, shared_mem_dynamic_kib, and shared_mem_per_block_kib"
                    )
                sum_sd0 = float(eff_st_sm0) + float(eff_dy_sm0)
                all_raw_sd0 = bool(
                    isinstance(rm, dict)
                    and rm.get("shared_mem_static_kib") is not None
                    and rm.get("shared_mem_dynamic_kib") is not None
                    and rm.get("shared_mem_per_block_kib") is not None
                )
                sd_tol0 = (
                    4.0 * math.ulp(max(1.0, abs(float(eff_tot_sm0)), abs(sum_sd0)))
                    if all_raw_sd0
                    else max(0.002, 1e-6 * max(1.0, abs(sum_sd0)))
                )
                if not math.isfinite(sum_sd0) or abs(float(eff_tot_sm0) - sum_sd0) > sd_tol0:
                    return False, (
                        f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} contradicts "
                        f"static+dynamic={sum_sd0} under complete_from_static_plus_dynamic"
                    )
            elif smem_cov_decl == "complete_requested_direct":
                if eff_tot_sm0 is None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='complete_requested_direct' requires shared_mem_per_block_kib"
                if eff_st_sm0 is not None and eff_dy_sm0 is not None:
                    sum_req_sd = float(eff_st_sm0) + float(eff_dy_sm0)
                    req_mm_tol = (
                        max(0.125, 1e-4 * max(1.0, abs(float(eff_tot_sm0)), abs(sum_req_sd)))
                        if math.isfinite(sum_req_sd)
                        else 0.125
                    )
                    if not math.isfinite(sum_req_sd) or abs(float(eff_tot_sm0) - sum_req_sd) > req_mm_tol:
                        return False, (
                            f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} contradicts "
                            f"static+dynamic={sum_req_sd} under complete_requested_direct"
                        )
            elif smem_cov_decl == "partial_static_and_allocated":
                if eff_st_sm0 is None or eff_al_sm0 is None or eff_dy_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "partial_static_only":
                if eff_st_sm0 is None or eff_al_sm0 is not None or eff_dy_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "partial_dynamic_and_allocated":
                if eff_dy_sm0 is None or eff_al_sm0 is None or eff_st_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "partial_dynamic_only":
                if eff_dy_sm0 is None or eff_al_sm0 is not None or eff_st_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "allocated_only":
                if eff_al_sm0 is None or eff_tot_sm0 is not None or eff_st_sm0 is not None or eff_dy_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='allocated_only' contradicted by SMEM counter presence"
            elif smem_cov_decl == "none":
                # Keep overflow exception when BOTH static and dynamic exist and sum to non-finite float64
                both_sd_ovf = (
                    eff_st_sm0 is not None
                    and eff_dy_sm0 is not None
                    and not math.isfinite(float(eff_st_sm0) + float(eff_dy_sm0))
                )
                if eff_tot_sm0 is not None or eff_al_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='none' contradicted by present total/allocated SMEM counter"
                if (eff_st_sm0 is not None or eff_dy_sm0 is not None) and not both_sd_ovf:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='none' contradicted by present static/dynamic SMEM counter"
        # Reject conflicting or invalid slots (including internal SMEM slot aliases & `stall_pct:*`/`stall_cpi:*`! Kills R10 P1-08 & R11 P1-06!)
        for list_nm, slot_list in (("conflicting_slots", cslots), ("invalid_slots", islots)):
            if isinstance(slot_list, list):
                for cs in slot_list:
                    if cs in _NCU_DISPLAY_ROUND_TOL or cs in _NCU_AUX_COUNTER_KEYS:
                        if k.get(cs) is not None or (isinstance(rm, dict) and rm.get(cs) is not None):
                            return False, f"ncu kernels[{idx}] slot {cs!r} listed in {list_nm} yet holds a value"
                    elif cs in _NCU_INTERNAL_SLOT_TO_PUBLIC:
                        for pub_k in _NCU_INTERNAL_SLOT_TO_PUBLIC[cs]:
                            has_pub_val = k.get(pub_k) is not None or (isinstance(rm, dict) and rm.get(pub_k) is not None)
                            if not has_pub_val:
                                continue
                            # `shared_mem_per_block_kib` may legitimately be derived from `static + dynamic` ONLY when
                            # `shared_mem_coverage == "complete_from_static_plus_dynamic"` AND `static + dynamic == effective total` (kills R12 P1-03!)
                            if cs == "smem_requested" and pub_k == "shared_mem_per_block_kib":
                                eff_st_sm = _get_raw_ncu_metric(k, "shared_mem_static_kib")
                                eff_dy_sm = _get_raw_ncu_metric(k, "shared_mem_dynamic_kib")
                                eff_tot_sm = _get_raw_ncu_metric(k, "shared_mem_per_block_kib")
                                if (
                                    k.get("shared_mem_coverage") == "complete_from_static_plus_dynamic"
                                    and eff_st_sm is not None
                                    and eff_dy_sm is not None
                                    and eff_tot_sm is not None
                                ):
                                    sum_sd = float(eff_st_sm) + float(eff_dy_sm)
                                    is_raw_sd = isinstance(rm, dict) and any(
                                        rm.get(sk_m) is not None
                                        for sk_m in ("shared_mem_static_kib", "shared_mem_dynamic_kib", "shared_mem_per_block_kib")
                                    )
                                    sd_tol = (1e-9 * max(1.0, abs(sum_sd))) if is_raw_sd else max(0.002, 1e-6 * max(1.0, abs(sum_sd)))
                                    if math.isfinite(sum_sd) and abs(float(eff_tot_sm) - sum_sd) <= sd_tol:
                                        continue
                            return False, f"ncu kernels[{idx}] internal slot {cs!r} listed in {list_nm} yet public field {pub_k!r} holds a value"
                    elif cs.startswith("stall_pct:") or cs.startswith("stall_cpi:"):
                        st_field = "warp_stalls_pct" if cs.startswith("stall_pct:") else "warp_stalls_cycles_per_issue"
                        st_sub = cs.split(":", 1)[1].strip()
                        for src_d in (k, rm) if isinstance(rm, dict) else (k,):
                            st_map = src_d.get(st_field)
                            if isinstance(st_map, dict):
                                for mk, mv in st_map.items():
                                    if isinstance(mk, str) and mk.strip() == st_sub and mv is not None:
                                        return False, f"ncu kernels[{idx}] stall slot {cs!r} listed in {list_nm} yet holds value {_fmt_val_safe(mv)}"
        if _ncu_kernel_has_any_counter(k):
            any_parsed_counter = True
    for (seg_v, kid_key), dup_ks in seen_seg_ids.items():
        if len(dup_ks) > 1 and not all(dk_i.get("identity_ambiguous") is True for dk_i in dup_ks):
            disp_id = kid_key[1] if isinstance(kid_key, tuple) and len(kid_key) == 2 else kid_key
            return False, f"ncu duplicate launch id={_fmt_val_safe(disp_id)} in segment {_fmt_int_safe(seg_v)} without identity_ambiguous=True"
    # Artifact-level identity_ambiguous=True with empty scoped lists cannot be contradicted by all kernels claiming False (kills R9 P1-10!)
    if rep.get("identity_ambiguous") is True and not amb_k_set and not (amb_seg_set or set()):
        if all(isinstance(k, dict) and k.get("identity_ambiguous") is False for k in ks):
            return False, "ncu artifact-level identity_ambiguous=True contradicted by all kernels claiming identity_ambiguous=False"
    if not any_parsed_counter:
        return False, "ncu artifact contains 0 parsed hardware counters across all kernels"
    for ckey in ("n_kernels", "n_kernels_parsed", "n_kernels_discovered"):
        if ckey in rep and rep[ckey] is not None:
            cv_nk = _strict_nonneg_int(rep[ckey])
            if cv_nk is None:
                return False, f"ncu {ckey} must be a non-negative int, got {_fmt_val_safe(rep[ckey])}"
            if ckey == "n_kernels" and cv_nk != len(ks):
                return False, f"ncu n_kernels={cv_nk} contradicts len(kernels)={len(ks)}"
            if ckey == "n_kernels_parsed" and cv_nk > len(ks):
                return False, f"ncu n_kernels_parsed={cv_nk} > len(kernels)={len(ks)}"
            if ckey == "n_kernels_discovered" and cv_nk < len(ks):
                return False, f"ncu n_kernels_discovered={cv_nk} < len(kernels)={len(ks)}"
    if "aggregate" in rep and rep["aggregate"] is not None:
        agg = rep["aggregate"]
        if not isinstance(agg, dict):
            return False, "ncu aggregate must be a dict"
        for bkey in ("all_discovered_kernels_parsed", "duration_coverage_complete"):
            if bkey in agg and agg[bkey] is not None and not isinstance(agg[bkey], bool):
                return False, f"ncu aggregate.{bkey} must be bool"
        if agg.get("all_discovered_kernels_parsed") is True:
            nk_disc = _strict_nonneg_int(rep.get("n_kernels_discovered"))
            if nk_disc is not None and nk_disc != len(ks):
                return False, f"ncu aggregate.all_discovered_kernels_parsed=True contradicted by n_kernels_discovered={nk_disc} != len(kernels)={len(ks)}"
        if agg.get("all_discovered_kernels_parsed") is False and agg.get("duration_coverage_complete") is True:
            return False, "ncu aggregate.duration_coverage_complete=True contradicted by all_discovered_kernels_parsed=False"
        for nkey in (
            "total_duration_us",
            "total_duration_us_raw",
            "observed_duration_sum_us",
            "observed_duration_sum_us_raw",
            "mean_achieved_occupancy_pct",
            "mean_theoretical_occupancy_pct",
            "max_registers_per_thread",
            "max_shared_mem_per_block_kib",
        ):
            if nkey in agg and agg[nkey] is not None:
                av = agg[nkey]
                if isinstance(av, bool) or not isinstance(av, (int, float)):
                    return False, f"ncu aggregate.{nkey} has non-numeric value {_fmt_val_safe(av)}"
                afv = _finite_float_or_none(av)
                if afv is None or afv < 0.0:
                    return False, f"ncu aggregate.{nkey} has negative/non-finite value {_fmt_val_safe(av)}"
                if nkey in ("mean_achieved_occupancy_pct", "mean_theoretical_occupancy_pct") and afv > 100.0:
                    return False, f"ncu aggregate.{nkey} exceeds 100%: {_fmt_val_safe(av)}"
                if nkey == "max_registers_per_thread" and _valid_regs_domain(av) is None:
                    return False, f"ncu aggregate.max_registers_per_thread out of domain [1..255]: {_fmt_val_safe(av)}"
        k_regs_v = [_get_raw_ncu_metric(k, "registers_per_thread") for k in ks]
        k_regs_pres = [int(round(r)) for r in k_regs_v if r is not None]
        if agg.get("max_registers_per_thread") is not None:
            if not k_regs_pres:
                return False, f"ncu aggregate.max_registers_per_thread={agg['max_registers_per_thread']} has no supporting kernel registers_per_thread"
            if all(r is not None for r in k_regs_v) and int(round(float(agg["max_registers_per_thread"]))) != max(k_regs_pres):
                return False, f"ncu aggregate.max_registers_per_thread={agg['max_registers_per_thread']} contradicts kernel max {max(k_regs_pres)}"
        if agg.get("max_shared_mem_per_block_kib") is not None:
            k_sm_pres = [float(v) for v in (_get_raw_ncu_metric(k, "shared_mem_per_block_kib") for k in ks) if v is not None]
            if not k_sm_pres:
                return False, f"ncu aggregate.max_shared_mem_per_block_kib={agg['max_shared_mem_per_block_kib']} has no supporting kernel shared_mem_per_block_kib"
            if abs(float(agg["max_shared_mem_per_block_kib"]) - max(k_sm_pres)) > max(0.002, 1e-4 * max(1.0, max(k_sm_pres))):
                return False, f"ncu aggregate.max_shared_mem_per_block_kib={agg['max_shared_mem_per_block_kib']} contradicts kernel max {max(k_sm_pres):.4f}"
        for occ_agg_k, occ_k_key in (
            ("mean_achieved_occupancy_pct", "achieved_occupancy_pct"),
            ("mean_theoretical_occupancy_pct", "theoretical_occupancy_pct"),
        ):
            if agg.get(occ_agg_k) is not None:
                k_occs = [float(v) for v in (_get_raw_ncu_metric(k, occ_k_key) for k in ks) if v is not None]
                if not k_occs:
                    return False, f"ncu aggregate.{occ_agg_k}={agg[occ_agg_k]} has no supporting kernel {occ_k_key}"
                ov_a = float(agg[occ_agg_k])
                if ov_a < min(k_occs) - 0.1 or ov_a > max(k_occs) + 0.1:
                    return False, f"ncu aggregate.{occ_agg_k}={ov_a} outside kernel {occ_k_key} range [{min(k_occs):.3f}, {max(k_occs):.3f}]"
        k_durs = [_get_raw_ncu_metric(k, "duration_us") for k in ks]
        all_k_durs_present = all(d is not None for d in k_durs)
        if agg.get("duration_coverage_complete") is True:
            if not all_k_durs_present:
                return False, "ncu aggregate.duration_coverage_complete=True contradicted by missing kernel duration_us"
            if rep.get("identity_ambiguous") is True:
                return False, "ncu aggregate.duration_coverage_complete=True contradicted by identity_ambiguous=True"
        if all_k_durs_present:
            exp_dur_sum = sum(float(d) for d in k_durs if d is not None)
            if math.isfinite(exp_dur_sum):
                for dkey in ("total_duration_us", "total_duration_us_raw"):
                    if agg.get(dkey) is not None:
                        dv_agg = float(agg[dkey])
                        tol_agg = max(0.002, 1e-4 * max(1.0, exp_dur_sum)) if dkey == "total_duration_us" else max(1e-9, 1e-6 * max(1.0, exp_dur_sum))
                        if abs(dv_agg - exp_dur_sum) > tol_agg:
                            return False, f"ncu aggregate.{dkey}={dv_agg} contradicts kernel duration sum {exp_dur_sum:.4f}"
    return True, None


_SASS_INT_COUNT_FIELDS = (
    "total_instructions",
    "candidate_statements",
    "rejected_statements",
    "rejected_unclassified_statements",
    "rejected_other_known_statements",
    "rejected_ldg_statements",
    "rejected_stg_statements",
    "rejected_ldgsts_statements",
    "rejected_stgsts_statements",
    "rejected_tma_load_statements",
    "rejected_local_mem_statements",
    "unknown_opcode_count",
    "ldg_total",
    "ldg_256b",
    "ldg_128b",
    "ldg_64b",
    "ldg_32b_or_smaller",
    "ldg_unknown_width",
    "stg_total",
    "stg_256b",
    "stg_128b",
    "stg_64b",
    "stg_32b_or_smaller",
    "stg_unknown_width",
    "ldgsts_async",
    "ldgsts_128b",
    "ldgsts_64b",
    "ldgsts_32b",
    "ldgsts_unknown_width",
    "stgsts_async",
    "tma_loads",
    "tma_stores",
    "tma_copies",
    "tma_data_ops",
    "tma_control_ops",
    "ldl_local_loads",
    "stl_local_stores",
    "lds_shared",
    "sts_shared",
    "ldsm_stsm",
    "tensor_core_mma",
    "sfu_mufu",
    "cta_barriers",
    "cluster_or_async_syncs",
    "warp_syncs",
    "branch_reconverge_syncs",
    "dep_barriers",
    "mem_fences",
    "warp_shuffles",
    "warp_redux",
    "memory_atomics_and_reds",
)

_SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS = (
    "ldg_total",
    "stg_total",
    "ldgsts_async",
    "stgsts_async",
    "tma_control_ops",
    "ldl_local_loads",
    "stl_local_stores",
    "ldsm_stsm",
    "lds_shared",
    "sts_shared",
    "tensor_core_mma",
    "sfu_mufu",
    "cta_barriers",
    "cluster_or_async_syncs",
    "warp_syncs",
    "branch_reconverge_syncs",
    "dep_barriers",
    "mem_fences",
    "warp_shuffles",
    "warp_redux",
    "memory_atomics_and_reds",
)
_SASS_TYPED_REJECTED_FIELDS = (
    "rejected_unclassified_statements",
    "rejected_ldg_statements",
    "rejected_stg_statements",
    "rejected_ldgsts_statements",
    "rejected_stgsts_statements",
    "rejected_tma_load_statements",
    "rejected_local_mem_statements",
)
_SASS_ALL_ACCOUNTED_REJECTED_FIELDS = _SASS_TYPED_REJECTED_FIELDS + ("rejected_other_known_statements",)

_LDG_SUB_FIELDS = ("ldg_256b", "ldg_128b", "ldg_64b", "ldg_32b_or_smaller", "ldg_unknown_width")
_STG_SUB_FIELDS = ("stg_256b", "stg_128b", "stg_64b", "stg_32b_or_smaller", "stg_unknown_width")
_LDGSTS_SUB_FIELDS = ("ldgsts_128b", "ldgsts_64b", "ldgsts_32b", "ldgsts_unknown_width")


def _validate_sass_kernel_dict(k: Any, label: str) -> tuple[bool, bool, str | None]:
    """Shared single-kernel SASS validator used by BOTH standalone SASS AND nested cache `sass_audit` (kills R11 P1-10!).

    Returns `(is_valid, is_parsed_compiled_kernel, error_message)`.
    """
    if not isinstance(k, dict):
        return False, False, f"{label} is not a dict"
    kn = k.get("kernel_name")
    if not isinstance(kn, str) or not kn.strip():
        return False, False, f"{label}.kernel_name invalid"
    arch_v = k.get("arch")
    if arch_v is not None and not isinstance(arch_v, str):
        return False, False, f"{label}.arch invalid"
    for bkey in ("parsed", "instruction_coverage_truncated", "arch_conflict", "has_local_mem_access", "has_async_global_loads", "has_async_copy_or_tma", "has_tensor_core_mma"):
        bv = k.get(bkey)
        if bv is not None and not isinstance(bv, bool):
            return False, False, f"{label}.{bkey} must be bool"
    if k.get("arch_conflict") is True and isinstance(arch_v, str) and arch_v.strip():
        return False, False, f"{label}.arch_conflict=True contradicts concrete arch={arch_v!r}"
    cnts = k.get("counts")
    if not isinstance(cnts, dict):
        return False, False, f"{label}.counts must be dict"
    for ck, cv in cnts.items():
        if ck in _SASS_INT_COUNT_FIELDS or cv is not None:
            if _strict_nonneg_int(cv) is None:
                return False, False, f"{label}.counts[{ck!r}] must be non-negative int, got {_fmt_val_safe(cv)}"
    cand_v = cnts.get("candidate_statements")
    tot_inst_v = cnts.get("total_instructions")
    unk_v = cnts.get("unknown_opcode_count")
    rej_v = cnts.get("rejected_statements")
    rej_sub_sum = sum(int(cnts[f]) for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS if f in cnts)
    tma_ld_v = cnts.get("tma_loads")
    tma_st_v = cnts.get("tma_stores")
    tma_cp_v = cnts.get("tma_copies")
    tma_data_v = cnts.get("tma_data_ops")
    tma_parts_sum = sum(int(v) for v in (tma_ld_v, tma_st_v, tma_cp_v) if v is not None)
    tma_excl = max(int(tma_data_v) if tma_data_v is not None else 0, tma_parts_sum)
    non_tma_excl = sum(int(cnts[f]) for f in _SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS if f in cnts)
    excl_total = non_tma_excl + tma_excl

    is_parsed_compiled = False
    if k.get("parsed") is not False:
        if not any(ck in _SASS_INT_COUNT_FIELDS for ck in cnts):
            return False, False, f"{label}.counts is empty (no compiled instruction counts)"
        if tot_inst_v is not None and int(tot_inst_v) == 0:
            return False, False, f"{label} declares parsed kernel with total_instructions=0"
        if tot_inst_v is None and excl_total == 0:
            return False, False, f"{label} declares parsed kernel with 0 positive instruction counts"
        is_parsed_compiled = True

    if rej_v is not None and rej_sub_sum > int(rej_v):
        return False, False, (
            f"{label} typed rejected counts ({_fmt_int_safe(rej_sub_sum)}) "
            f"exceed rejected_statements ({_fmt_int_safe(int(rej_v))})"
        )
    if rej_v is not None and all(f in cnts for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS) and rej_sub_sum != int(rej_v):
        return False, False, (
            f"{label} complete accounted rejected counts ({_fmt_int_safe(rej_sub_sum)}) "
            f"!= rejected_statements ({_fmt_int_safe(int(rej_v))})"
        )
    if tot_inst_v is not None and excl_total > int(tot_inst_v):
        return False, False, (
            f"{label} mutually exclusive opcode counts ({_fmt_int_safe(excl_total)}) "
            f"exceed total_instructions ({_fmt_int_safe(int(tot_inst_v))})"
        )
    if cand_v is not None:
        accepted_lower = max(int(tot_inst_v) if tot_inst_v is not None else 0, excl_total)
        rejected_lower = max(int(rej_v) if rej_v is not None else 0, rej_sub_sum)
        unk_lower = int(unk_v) if unk_v is not None else 0
        if (accepted_lower + unk_lower + rejected_lower) > int(cand_v):
            return False, False, f"{label} accepted/unknown/rejected statement lower bound exceeds candidate_statements"
        if tot_inst_v is not None and unk_v is not None and rej_v is not None:
            if (int(tot_inst_v) + int(unk_v) + int(rej_v)) != int(cand_v):
                return False, False, (
                    f"{label} candidate_statements ({_fmt_int_safe(int(cand_v))}) != "
                    f"total_instructions + unknown_opcode_count + rejected_statements"
                )
    for tot_key, sub_fields in (
        ("ldg_total", _LDG_SUB_FIELDS),
        ("stg_total", _STG_SUB_FIELDS),
        ("ldgsts_async", _LDGSTS_SUB_FIELDS),
    ):
        tot_v = cnts.get(tot_key)
        has_any_sub = any(f in cnts for f in sub_fields)
        if tot_v is None:
            if has_any_sub:
                return False, False, f"{label} provides {tot_key} sub-counts without {tot_key}"
        else:
            sub_sum = sum(int(cnts.get(f, 0)) for f in sub_fields)
            if sub_sum > int(tot_v):
                return False, False, (
                    f"{label} {tot_key} sub-counts ({_fmt_int_safe(sub_sum)}) "
                    f"exceed {tot_key} ({_fmt_int_safe(int(tot_v))})"
                )
            if all(f in cnts for f in sub_fields) and sub_sum != int(tot_v):
                return False, False, (
                    f"{label} complete {tot_key} sub-counts ({_fmt_int_safe(sub_sum)}) "
                    f"!= {tot_key} ({_fmt_int_safe(int(tot_v))})"
                )
    if tma_data_v is not None:
        present_tma = [int(v) for v in (tma_ld_v, tma_st_v, tma_cp_v) if v is not None]
        if sum(present_tma) > int(tma_data_v):
            return False, False, f"{label} tma sub-counts exceed tma_data_ops"
        if tma_ld_v is not None and tma_st_v is not None and tma_cp_v is not None:
            if (int(tma_ld_v) + int(tma_st_v) + int(tma_cp_v)) != int(tma_data_v):
                return False, False, f"{label} tma_data_ops contradicts tma_loads+tma_stores+tma_copies"
    ldl_v = cnts.get("ldl_local_loads")
    stl_v = cnts.get("stl_local_stores")
    l_ops = int(ldl_v or 0) + int(stl_v or 0)
    # Require BOTH LDL and STL present and 0 before contradicting has_local_mem_access=True (kills R12 P2-03!)
    if k.get("has_local_mem_access") is True and l_ops == 0 and ("ldl_local_loads" in cnts and "stl_local_stores" in cnts):
        return False, False, f"{label} has_local_mem_access=True contradicts 0 LDL/STL counts"
    if k.get("has_local_mem_access") is False and l_ops > 0:
        return False, False, f"{label} has_local_mem_access=False contradicts {_fmt_int_safe(l_ops)} LDL/STL counts"

    ls_v = cnts.get("ldgsts_async")
    ss_v = cnts.get("stgsts_async")
    h_async_ld = k.get("has_async_global_loads")
    h_async_any = k.get("has_async_copy_or_tma")
    if h_async_ld is True and h_async_any is False:
        return False, False, f"{label} has_async_global_loads=True contradicts has_async_copy_or_tma=False"
    if h_async_ld is False and ((ls_v is not None and ls_v > 0) or (tma_ld_v is not None and tma_ld_v > 0)):
        return False, False, f"{label} has_async_global_loads=False contradicts positive LDGSTS/UTMALDG counts"
    if h_async_ld is True and ls_v is not None and tma_ld_v is not None and (int(ls_v) + int(tma_ld_v)) == 0:
        return False, False, f"{label} has_async_global_loads=True contradicts 0 LDGSTS and 0 UTMALDG counts"
    if h_async_any is False and any((v is not None and v > 0) for v in (ls_v, ss_v, tma_ld_v, tma_st_v, tma_cp_v, tma_data_v)):
        return False, False, f"{label} has_async_copy_or_tma=False contradicts positive async/TMA counts"
    if h_async_any is True:
        ss_zero_or_absent = (ss_v is None) or (int(ss_v) == 0)
        if ls_v is not None and tma_data_v is not None and ss_zero_or_absent and (int(ls_v) + int(tma_data_v)) == 0:
            if "stgsts_async" in cnts or ss_v == 0:
                return False, False, f"{label} has_async_copy_or_tma=True contradicts 0 LDGSTS/STGSTS and 0 tma_data_ops"
        if (
            ls_v is not None
            and tma_ld_v is not None
            and tma_st_v is not None
            and tma_cp_v is not None
            and ss_zero_or_absent
            and (int(ls_v) + int(tma_ld_v) + int(tma_st_v) + int(tma_cp_v)) == 0
        ):
            if "stgsts_async" in cnts or ss_v == 0:
                return False, False, f"{label} has_async_copy_or_tma=True contradicts 0 async/TMA counts"
    mma_v = cnts.get("tensor_core_mma")
    if mma_v is not None:
        if k.get("has_tensor_core_mma") is True and mma_v == 0:
            return False, False, f"{label} has_tensor_core_mma=True contradicts 0 tensor_core_mma count"
        if k.get("has_tensor_core_mma") is False and mma_v > 0:
            return False, False, f"{label} has_tensor_core_mma=False contradicts positive tensor_core_mma count"
    return True, is_parsed_compiled, None


def _resolve_sass_artifact_arch(rep: dict[str, Any]) -> tuple[str | None, list[str], str | None]:
    """Validate artifact-level `detected_arch`/`detected_arches` vs kernel `arch`es and derive unique artifact arch (kills R13 P0-06!)."""
    det_a = rep.get("detected_arch")
    if det_a is not None and (not isinstance(det_a, str) or not det_a.strip()):
        return None, [], f"sass detected_arch invalid: {_fmt_val_safe(det_a)}"
    det_a_s = det_a.strip() if isinstance(det_a, str) else None
    det_list_raw = rep.get("detected_arches")
    det_list: list[str] = []
    if det_list_raw is not None:
        if not isinstance(det_list_raw, list) or any(not isinstance(a, str) or not a.strip() for a in det_list_raw):
            return None, [], "sass detected_arches must be list[non-empty str]"
        det_list = [a.strip() for a in det_list_raw]
    norm_det_list = {_norm_arch_exact(a) for a in det_list}
    if det_a_s is not None and det_list:
        if len(norm_det_list) > 1:
            return None, [], f"sass detected_arch={det_a_s!r} contradicts multi-arch detected_arches={det_list!r}"
        if len(norm_det_list) == 1 and _norm_arch_exact(det_a_s) not in norm_det_list:
            return None, [], f"sass detected_arch={det_a_s!r} contradicts detected_arches={det_list!r}"
    ks = rep.get("kernels") if isinstance(rep.get("kernels"), list) else []
    k_arches = [
        k["arch"].strip()
        for k in ks
        if isinstance(k, dict) and isinstance(k.get("arch"), str) and k["arch"].strip()
    ]
    if det_list:
        for ka in k_arches:
            n_ka = _norm_arch_exact(ka)
            if not any(n_ka == nda or (n_ka.startswith(nda) and n_ka[len(nda) :].isalpha()) for nda in norm_det_list):
                return None, [], f"sass kernel arch {ka!r} contradicts artifact detected_arches={det_list!r}"
    elif det_a_s is not None:
        for ka in k_arches:
            if _norm_arch_exact(ka) != _norm_arch_exact(det_a_s):
                return None, [], f"sass kernel arch {ka!r} contradicts artifact detected_arch={det_a_s!r}"
    if len(norm_det_list) == 1 and rep.get("architecture_conflict") is not True:
        unique_arch: str | None = det_list[0]
        eff_arches = det_list
    elif len(norm_det_list) > 1 or rep.get("architecture_conflict") is True:
        unique_arch = None
        eff_arches = det_list
    elif det_a_s is not None:
        unique_arch = det_a_s
        eff_arches = [det_a_s]
    else:
        unique_arch = None
        eff_arches = []
    return unique_arch, eff_arches, None


def _validate_preparsed_sass(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "sass artifact is not a dict"
    if rep.get("status") != "ok" or rep.get("evidence") != "COMPILED":
        return False, f"sass status/evidence not COMPILED ok ({_fmt_val_safe(rep.get('status'))}, {_fmt_val_safe(rep.get('evidence'))})"
    for bk_s in ("instruction_coverage_truncated", "architecture_conflict"):
        if bk_s in rep and rep[bk_s] is not None and not isinstance(rep[bk_s], bool):
            return False, f"sass {bk_s} must be bool"
    ks = rep.get("kernels")
    if not isinstance(ks, list) or len(ks) == 0:
        return False, "sass kernels field is missing, empty, or not a list"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None:
            if not isinstance(wv, list):
                return False, f"sass {w_key} must be a list"
            if w_key == "parse_errors":
                if any((not isinstance(e, str)) or (not e.strip()) for e in wv):
                    return False, "sass parse_errors entries must be non-empty strings"
                if len(wv) > 0:
                    return False, "sass status='ok' contradicted by non-empty parse_errors"
    any_parsed_kernel = False
    for idx, k in enumerate(ks):
        ok_k, parsed_k, err_k = _validate_sass_kernel_dict(k, f"sass kernels[{idx}]")
        if not ok_k:
            return False, err_k
        if parsed_k:
            any_parsed_kernel = True
    if not any_parsed_kernel:
        return False, "sass artifact contains 0 parsed compiled kernels"
    _, _, arch_err = _resolve_sass_artifact_arch(rep)
    if arch_err:
        return False, arch_err
    return True, None


def _validate_preparsed_ptxas(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "ptxas artifact is not a dict"
    if rep.get("status") not in ("ok", "partial"):
        return False, f"ptxas status must be 'ok' or 'partial', got {_fmt_val_safe(rep.get('status'))}"
    if rep.get("evidence") not in ("COMPILED", "PARTIAL"):
        return False, f"ptxas evidence must be 'COMPILED' or 'PARTIAL', got {_fmt_val_safe(rep.get('evidence'))}"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None and not isinstance(wv, list):
            return False, f"ptxas {w_key} must be a list"
    raw_pe_errs = rep.get("parse_errors")
    if isinstance(raw_pe_errs, list):
        for idx_e, pe_item in enumerate(raw_pe_errs):
            if not isinstance(pe_item, str):
                return False, f"ptxas parse_errors[{idx_e}] must be str, got {_fmt_val_safe(pe_item)}"
    has_parse_errs = isinstance(raw_pe_errs, list) and len(raw_pe_errs) > 0
    if (rep.get("evidence") == "PARTIAL" or has_parse_errs) and rep.get("status") != "partial":
        return False, "ptxas status='ok' contradicted by evidence='PARTIAL' or non-empty parse_errors"
    ks = rep.get("kernels")
    if ks is not None and not isinstance(ks, list):
        return False, "ptxas kernels must be a list"
    any_sp = rep.get("any_spill")
    if any_sp is not None and not isinstance(any_sp, bool):
        return False, f"ptxas any_spill must be bool or None, got {_fmt_val_safe(any_sp)}"
    norm_entries: list[dict[str, Any]] = []
    if isinstance(ks, list):
        for idx, pk in enumerate(ks):
            npk, err = _normalize_ptxas_kernel_entry(pk)
            if err:
                return False, f"ptxas kernels[{idx}]: {err}"
            if npk is not None:
                norm_entries.append(npk)
    has_compiled_kernel = any(
        (
            e.get("registers") is not None
            or e.get("spill_store_bytes") is not None
            or e.get("spill_load_bytes") is not None
            or isinstance(e.get("has_register_spill"), bool)
        )
        for e in norm_entries
    )
    if not has_compiled_kernel and any_sp is None:
        return False, "ptxas artifact contains neither compiled kernel metrics nor explicit boolean any_spill summary"
    if not norm_entries and any_sp is False:
        return False, "ptxas any_spill=False contradicted by 0 parsed kernel entries"
    ptxas_incomplete = bool(rep.get("status") == "partial" or rep.get("evidence") == "PARTIAL" or has_parse_errs)
    if any_sp is False and ptxas_incomplete:
        return False, "ptxas any_spill=False contradicted by partial status, PARTIAL evidence, or parse_errors"
    if norm_entries and any_sp is False and any(e.get("has_register_spill") is not False for e in norm_entries):
        return False, "ptxas any_spill=False contradicted by kernel entry with positive or unverified spill status"
    if norm_entries and any_sp is True and all(e.get("has_register_spill") is False for e in norm_entries):
        return False, "ptxas any_spill=True contradicted by all kernel entries reporting 0 spill bytes"
    return True, None


def _resolve_nonneg_int_aliases(
    d: dict[str, Any],
    key_a: str,
    key_b: str,
    label: str,
) -> tuple[int | None, str | None]:
    """Validate alias pair strictly: rejects type errors, None-vs-int contradictions, and distinct values (kills R8 P0-02!)."""
    has_a = key_a in d
    has_b = key_b in d
    va_raw = d.get(key_a)
    vb_raw = d.get(key_b)
    if has_a and has_b and ((va_raw is None) != (vb_raw is None)):
        return None, f"contradictory {label} aliases ({key_a}={_fmt_val_safe(va_raw)} vs {key_b}={_fmt_val_safe(vb_raw)})"
    vals: list[int] = []
    for kn, rv in ((key_a, va_raw), (key_b, vb_raw)):
        if rv is None:
            continue
        iv = _strict_nonneg_int(rv)
        if iv is None:
            return None, f"invalid {label} {kn}={_fmt_val_safe(rv)}"
        vals.append(iv)
    if len(vals) == 2 and vals[0] != vals[1]:
        return None, f"contradictory {label} ({key_a}={_fmt_int_safe(vals[0])} vs {key_b}={_fmt_int_safe(vals[1])})"
    return (vals[0] if vals else None), None


def _extract_nested_arch_values(nested: dict[str, Any], src_label: str) -> tuple[list[str], str | None]:
    """Extract & validate all arch indicators from `arch`, `target_arch`, AND native Triton `target` (kills R9 P1-01 & P2-03!)."""
    arches: list[str] = []
    for na_key in ("arch", "target_arch"):
        if na_key in nested and nested[na_key] is not None:
            av = nested[na_key]
            if not isinstance(av, str) or not av.strip():
                return [], f"invalid nested {src_label}.{na_key}={_fmt_val_safe(av)}"
            arches.append(av.strip())
    if "target" in nested and nested["target"] is not None:
        tv = nested["target"]
        if isinstance(tv, str):
            if tv.strip():
                arches.append(tv.strip())
            else:
                return [], f"invalid empty nested {src_label}.target"
        elif isinstance(tv, dict):
            tb = tv.get("backend")
            tb_s = tb.strip().lower() if isinstance(tb, str) else ""
            if "arch" in tv and tv["arch"] is not None:
                ta = tv["arch"]
                if isinstance(ta, int) and not isinstance(ta, bool) and ta > 0:
                    arches.append(f"sm_{ta}" if tb_s in ("cuda", "") else str(ta))
                elif isinstance(ta, str) and ta.strip():
                    arches.append(ta.strip())
                else:
                    return [], f"invalid nested {src_label}.target.arch={_fmt_val_safe(ta)}"
        else:
            return [], f"invalid nested {src_label}.target={_fmt_val_safe(tv)}"
    if len({_norm_arch_exact(a) for a in arches}) > 1:
        return [], f"contradictory nested {src_label} arch ({arches!r})"
    return arches, None


def _resolve_cache_variant_arch(vk: dict[str, Any]) -> str | None:
    """Resolve effective canonical arch across outer variant, nested triton_metadata, ptxas_entry, sass_audit, and ptx_audit (kills R9 P0-02, R10 P0-11 & R13 P1-11!)."""
    if isinstance(vk.get("arch"), str) and vk["arch"].strip():
        return vk["arch"].strip()
    for nkey in ("triton_metadata", "ptxas_entry", "sass_audit", "ptx_audit"):
        nv = vk.get(nkey)
        if isinstance(nv, dict):
            arches, err = _extract_nested_arch_values(nv, nkey)
            if err is None and arches:
                return arches[0]
    return None


def _derive_cache_variant_spill_status(vk: dict[str, Any]) -> tuple[str | None, str | None]:
    """Validate flat AND nested (`ptxas_entry`/`triton_metadata`) 3-way identity + merged spill evidence (kills R9 P0-02, P0-03, P0-04, P1-01..P1-03!)."""
    ts = vk.get("triton_n_spills")
    ps_st = vk.get("ptxas_spill_store_bytes")
    ps_ld = vk.get("ptxas_spill_load_bytes")
    for fname, raw_v in (("triton_n_spills", ts), ("ptxas_spill_store_bytes", ps_st), ("ptxas_spill_load_bytes", ps_ld)):
        if raw_v is not None and _strict_nonneg_int(raw_v) is None:
            return None, f"invalid {fname}={_fmt_val_safe(raw_v)}"
    sp_st = vk.get("spill_evidence_status")
    if sp_st is not None and (not isinstance(sp_st, str) or sp_st not in ("SPILL_DETECTED", "CONFIRMED_ZERO_SPILL", "UNVERIFIED", "CONFLICTING")):
        return None, f"invalid spill_evidence_status={_fmt_val_safe(sp_st)}"

    # Validate outer identity & register fields strictly (never silently cast invalid compilation_hash/regs to None; kills R9 P1-02 & P1-03!)
    out_kn = vk.get("kernel_name") if isinstance(vk.get("kernel_name"), str) and vk.get("kernel_name").strip() else None
    out_arch: str | None = None
    if "arch" in vk and vk["arch"] is not None:
        if not isinstance(vk["arch"], str) or not vk["arch"].strip():
            return None, f"invalid outer arch={_fmt_val_safe(vk['arch'])}"
        out_arch = vk["arch"].strip()
    out_hash: str | None = None
    if "compilation_hash" in vk and vk["compilation_hash"] is not None:
        if not isinstance(vk["compilation_hash"], str) or not vk["compilation_hash"].strip():
            return None, f"invalid outer compilation_hash={_fmt_val_safe(vk['compilation_hash'])}"
        out_hash = vk["compilation_hash"].strip()
    out_regs: int | None = None
    if "compiled_regs" in vk and vk["compiled_regs"] is not None:
        r_v = _valid_regs_domain(vk["compiled_regs"])
        if r_v is None:
            return None, f"invalid outer compiled_regs={_fmt_val_safe(vk['compiled_regs'])}"
        out_regs = r_v
    out_shared: int | None = None
    if "compiled_shared_bytes" in vk and vk["compiled_shared_bytes"] is not None:
        out_shared = _strict_nonneg_int(vk["compiled_shared_bytes"])
        if out_shared is None:
            return None, f"invalid outer compiled_shared_bytes={_fmt_val_safe(vk['compiled_shared_bytes'])}"

    # Unified 3-way identity accumulators across outer, triton_metadata, and ptxas_entry!
    all_arches: list[str] = [out_arch] if out_arch else []
    all_hashes: list[str] = [out_hash] if out_hash else []
    all_regs: list[int] = [out_regs] if out_regs is not None else []

    def _collect_nested_identity(nested: dict[str, Any], src_label: str) -> str | None:
        # Check kernel_name / kernel / name
        n_names: list[str] = []
        for nk_key in ("kernel_name", "kernel", "name"):
            if nk_key in nested and nested[nk_key] is not None:
                nv = nested[nk_key]
                if not isinstance(nv, str) or not nv.strip():
                    return f"invalid nested {src_label}.{nk_key}={_fmt_val_safe(nv)}"
                n_names.append(nv.strip())
        if len(set(n_names)) > 1:
            return f"contradictory nested {src_label} kernel names ({n_names!r})"
        if n_names and out_kn and not _symbols_strictly_match(out_kn, n_names[0]):
            return f"nested {src_label} kernel_name={n_names[0]!r} mismatches outer variant {out_kn!r}"
        # Check arch / target_arch / native target.arch
        n_arches, a_err = _extract_nested_arch_values(nested, src_label)
        if a_err:
            return a_err
        all_arches.extend(n_arches)
        # Check compilation_hash / hash
        n_hashes: list[str] = []
        for nh_key in ("compilation_hash", "hash"):
            if nh_key in nested and nested[nh_key] is not None:
                hv = nested[nh_key]
                if not isinstance(hv, str) or not hv.strip():
                    return f"invalid nested {src_label}.{nh_key}={_fmt_val_safe(hv)}"
                n_hashes.append(hv.strip())
        if len(set(n_hashes)) > 1:
            return f"contradictory nested {src_label} compilation_hash ({n_hashes!r})"
        all_hashes.extend(n_hashes)
        return None

    # Cross-check nested `triton_metadata` identity, regs & aliases against flat `triton_n_spills`
    eff_ts = ts
    raw_tm = vk.get("triton_metadata")
    if raw_tm is not None:
        if not isinstance(raw_tm, dict):
            return None, "invalid nested triton_metadata (must be dict)"
        id_err_tm = _collect_nested_identity(raw_tm, "triton_metadata")
        if id_err_tm:
            return None, id_err_tm
        tm_regs, tm_r_err = _resolve_nonneg_int_aliases(raw_tm, "compiled_regs", "n_regs", "nested triton_metadata registers")
        if tm_r_err:
            return None, tm_r_err
        if tm_regs is not None:
            if _valid_regs_domain(tm_regs) is None:
                return None, f"invalid nested triton_metadata registers={_fmt_int_safe(tm_regs)}"
            all_regs.append(tm_regs)
        tm_shared, tm_sh_err = _resolve_nonneg_int_aliases(raw_tm, "compiled_shared_bytes", "shared", "nested triton_metadata shared bytes")
        if tm_sh_err:
            return None, tm_sh_err
        if tm_shared is not None and out_shared is not None and tm_shared != out_shared:
            return None, f"contradictory flat compiled_shared_bytes={_fmt_int_safe(out_shared)} vs nested triton_metadata={_fmt_int_safe(tm_shared)}"
        tm_sp, tm_err = _resolve_nonneg_int_aliases(raw_tm, "triton_n_spills", "n_spills", "nested triton_metadata spill count")
        if tm_err:
            return None, tm_err
        if tm_sp is not None:
            if eff_ts is not None and eff_ts != tm_sp:
                return None, f"contradictory flat triton_n_spills={_fmt_int_safe(eff_ts)} vs nested triton_metadata={_fmt_int_safe(tm_sp)}"
            if eff_ts is None:
                eff_ts = tm_sp

    # Cross-check nested `ptxas_entry` identity, regs & raw explicit boolean against merged flat+nested spill bytes!
    eff_ps_st = ps_st
    eff_ps_ld = ps_ld
    raw_pe_explicit_hrs: bool | None = None
    raw_pe = vk.get("ptxas_entry")
    if raw_pe is not None:
        if not isinstance(raw_pe, dict):
            return None, "invalid nested ptxas_entry (must be dict)"
        id_err_pe = _collect_nested_identity(raw_pe, "ptxas_entry")
        if id_err_pe:
            return None, id_err_pe
        if "kernel_name" in raw_pe or "kernel" in raw_pe:
            norm_pe, pe_err = _normalize_ptxas_kernel_entry(raw_pe)
            if pe_err:
                return None, f"invalid nested ptxas_entry: {pe_err}"
            if norm_pe is None:
                return None, "invalid nested ptxas_entry: missing or empty kernel_name"
            pe_st = norm_pe.get("spill_store_bytes")
            pe_ld = norm_pe.get("spill_load_bytes")
            pe_regs = norm_pe.get("registers")
            raw_pe_explicit_hrs = norm_pe.get("explicit_has_register_spill")
        else:
            pe_regs, pr_err = _resolve_nonneg_int_aliases(raw_pe, "registers", "registers_used", "nested ptxas_entry registers")
            if pr_err:
                return None, pr_err
            if pe_regs is not None and _valid_regs_domain(pe_regs) is None:
                return None, f"invalid nested ptxas_entry registers={_fmt_int_safe(pe_regs)}"
            pe_st, st_err = _resolve_nonneg_int_aliases(raw_pe, "spill_store_bytes", "spill_stores_bytes", "nested ptxas_entry")
            if st_err:
                return None, st_err
            pe_ld, ld_err = _resolve_nonneg_int_aliases(raw_pe, "spill_load_bytes", "spill_loads_bytes", "nested ptxas_entry")
            if ld_err:
                return None, ld_err
            raw_hrs = raw_pe.get("has_register_spill")
            if raw_hrs is not None and not isinstance(raw_hrs, bool):
                return None, f"invalid nested ptxas_entry has_register_spill={_fmt_val_safe(raw_hrs)}"
            raw_exp_hrs = raw_pe.get("explicit_has_register_spill")
            if raw_exp_hrs is not None and not isinstance(raw_exp_hrs, bool):
                return None, f"invalid nested ptxas_entry explicit_has_register_spill={_fmt_val_safe(raw_exp_hrs)}"
            if raw_hrs is not None and raw_exp_hrs is not None and raw_hrs != raw_exp_hrs:
                return None, f"contradictory nested ptxas_entry has_register_spill={raw_hrs} vs explicit_has_register_spill={raw_exp_hrs}"
            eff_hrs = raw_hrs if raw_hrs is not None else raw_exp_hrs
            pe_any_pos = (pe_st is not None and pe_st > 0) or (pe_ld is not None and pe_ld > 0)
            pe_both_zero = (pe_st == 0 and pe_ld == 0)
            if eff_hrs is False and pe_any_pos:
                return None, "contradictory nested ptxas_entry has_register_spill=False with positive spill bytes"
            if eff_hrs is True and pe_both_zero:
                return None, "contradictory nested ptxas_entry has_register_spill=True with 0 spill bytes"
            raw_pe_explicit_hrs = eff_hrs
        if pe_regs is not None:
            all_regs.append(pe_regs)
        if pe_st is not None and eff_ps_st is not None and pe_st != eff_ps_st:
            return None, f"contradictory flat ptxas_spill_store_bytes={_fmt_int_safe(eff_ps_st)} vs nested ptxas_entry={_fmt_int_safe(pe_st)}"
        if pe_ld is not None and eff_ps_ld is not None and pe_ld != eff_ps_ld:
            return None, f"contradictory flat ptxas_spill_load_bytes={_fmt_int_safe(eff_ps_ld)} vs nested ptxas_entry={_fmt_int_safe(pe_ld)}"
        if eff_ps_st is None:
            eff_ps_st = pe_st
        if eff_ps_ld is None:
            eff_ps_ld = pe_ld

    # Cross-check nested `sass_audit` AND `ptx_audit` identity (`kernel_name`/`arch`/`target_arch`) into unified accumulators (kills R10 P0-11 & R13 P1-11!)
    raw_sa = vk.get("sass_audit")
    if raw_sa is not None:
        if not isinstance(raw_sa, dict):
            return None, "invalid nested sass_audit (must be dict)"
        id_err_sa = _collect_nested_identity(raw_sa, "sass_audit")
        if id_err_sa:
            return None, id_err_sa
    raw_pa = vk.get("ptx_audit")
    if raw_pa is not None:
        if not isinstance(raw_pa, dict):
            return None, "invalid nested ptx_audit (must be dict)"
        id_err_pa = _collect_nested_identity(raw_pa, "ptx_audit")
        if id_err_pa:
            return None, id_err_pa

    # Enforce 5-way identity agreement across outer, triton_metadata, ptxas_entry, sass_audit, and ptx_audit (kills R9 P0-02, P1-03, R10 P0-11 & R13 P1-11!)
    if len({_norm_arch_exact(a) for a in all_arches}) > 1:
        return None, f"contradictory arch across outer/triton_metadata/ptxas_entry/sass_audit/ptx_audit ({all_arches!r})"
    if len(set(all_hashes)) > 1:
        return None, f"contradictory compilation_hash across outer/triton_metadata/ptxas_entry ({all_hashes!r})"
    regs_conflict = len(set(all_regs)) > 1
    if regs_conflict and not (vk.get("compiler_metadata_conflict") is True and sp_st == "CONFLICTING"):
        return None, f"contradictory compiled registers across outer/triton_metadata/ptxas_entry ({all_regs!r})"

    # Re-validate explicit `has_register_spill` against MERGED flat + nested spill bytes (kills R9 P0-03!)
    merged_ptxas_pos_bytes = (eff_ps_st is not None and eff_ps_st > 0) or (eff_ps_ld is not None and eff_ps_ld > 0)
    merged_ptxas_both_zero = (eff_ps_st is not None and eff_ps_ld is not None and eff_ps_st == 0 and eff_ps_ld == 0)
    if raw_pe_explicit_hrs is False and merged_ptxas_pos_bytes:
        return None, "contradictory nested ptxas_entry has_register_spill=False with positive merged spill bytes"
    if raw_pe_explicit_hrs is True and merged_ptxas_both_zero:
        return None, "contradictory nested ptxas_entry has_register_spill=True with 0 merged spill bytes"

    # Unify with standalone ptxas rule: `has_register_spill=True` without positive byte counts blocks definitive REFUTED -> CONFLICTING! (kills R9 P0-04!)
    ptxas_unbacked_pos_flag = bool(raw_pe_explicit_hrs is True and not merged_ptxas_pos_bytes)
    ptxas_present_without_spill_proof = bool(
        (raw_pe is not None or eff_ps_st is not None or eff_ps_ld is not None)
        and not merged_ptxas_pos_bytes
        and not merged_ptxas_both_zero
    )
    triton_pos = eff_ts is not None and eff_ts > 0
    triton_zero = eff_ts is not None and eff_ts == 0
    ptxas_pos = merged_ptxas_pos_bytes
    ptxas_zero = bool(merged_ptxas_both_zero and raw_pe_explicit_hrs is not True)

    if (
        vk.get("compiler_metadata_conflict") is True
        or ptxas_unbacked_pos_flag
        or (triton_pos and ptxas_zero)
        or (triton_zero and ptxas_pos)
    ):
        derived = "CONFLICTING"
    elif triton_pos or ptxas_pos:
        derived = "SPILL_DETECTED"
    elif ptxas_zero:
        derived = "CONFIRMED_ZERO_SPILL"
    elif triton_zero and not ptxas_present_without_spill_proof:
        derived = "CONFIRMED_ZERO_SPILL"
    else:
        derived = "UNVERIFIED"

    # Explicit CONFLICTING ALWAYS retains highest priority (never silently downgraded to CONFIRMED_ZERO_SPILL! Kills P0-06)
    if sp_st == "CONFLICTING":
        return "CONFLICTING", None
    # Reject pre-parsed summary that contradicts raw/nested evidence (kills R8 P2-10 too!)
    if sp_st == "CONFIRMED_ZERO_SPILL" and derived != "CONFIRMED_ZERO_SPILL":
        return None, f"spill_evidence_status='CONFIRMED_ZERO_SPILL' contradicted by raw/nested counts (derived={derived})"
    if sp_st == "SPILL_DETECTED" and derived not in ("SPILL_DETECTED", "CONFLICTING"):
        return None, f"spill_evidence_status='SPILL_DETECTED' contradicted by raw/nested counts (derived={derived})"
    if sp_st == "UNVERIFIED":
        if derived == "CONFLICTING":
            return "CONFLICTING", None
        if derived == "SPILL_DETECTED":
            return None, "spill_evidence_status='UNVERIFIED' contradicted by positive raw/nested spill counts"
        # Explicit UNVERIFIED MUST NEVER be silently promoted to CONFIRMED_ZERO_SPILL!
        return "UNVERIFIED", None
    return derived, None


_CACHE_TELEMETRY_BOOL_KEYS = (
    "scan_truncated",
    "any_truncated",
    "scan_complete",
    "source_inspection_complete",
    "sass_inspection_complete",
    "variant_linking_complete",
    "spill_evidence_complete",
    "coverage_complete",
    "cubin_disassembly_incomplete",
    "disassemble_cubin_requested",
)
_CACHE_TELEMETRY_INT_KEYS = (
    "files_discovered",
    "files_examined",
    "files_parsed",
    "files_skipped",
    "dirs_skipped",
    "files_failed",
    "source_parse_failures",
    "embedded_source_parse_failures",
    "walk_errors",
    "uninspected_cubin_count",
)


def _validate_preparsed_cache(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "inductor_cache artifact is not a dict"
    if rep.get("status") not in ("ok", "partial"):
        return False, f"inductor_cache status invalid: {_fmt_val_safe(rep.get('status'))}"
    if rep.get("evidence") not in ("COMPILED", "STATIC"):
        return False, f"inductor_cache evidence invalid: {_fmt_val_safe(rep.get('evidence'))}"
    any_sp = rep.get("any_compiled_spill")
    if any_sp is not None and not isinstance(any_sp, bool):
        return False, f"inductor_cache any_compiled_spill must be bool or None, got {_fmt_val_safe(any_sp)}"
    ks = rep.get("kernels")
    if not isinstance(ks, list) or len(ks) == 0:
        return False, "inductor_cache kernels must be a non-empty list"
    if "n_linked_kernels" in rep and rep["n_linked_kernels"] is not None:
        nlk = _strict_nonneg_int(rep["n_linked_kernels"])
        if nlk is None or nlk != len(ks):
            return False, f"inductor_cache n_linked_kernels={_fmt_val_safe(rep['n_linked_kernels'])} != len(kernels)={len(ks)}"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None:
            if not isinstance(wv, list):
                return False, f"inductor_cache {w_key} must be a list"
            if w_key == "parse_errors" and any((not isinstance(e, str)) or (not e.strip()) for e in wv):
                # Reject falsy/empty/non-string parse_errors entries instead of filtering them out (kills R11 P0-06!)
                return False, "inductor_cache parse_errors entries must be non-empty strings"
    cache_parse_errs = list(rep.get("parse_errors") or [])
    st_tel = rep.get("scan_telemetry")
    if st_tel is not None:
        if not isinstance(st_tel, dict):
            return False, "inductor_cache scan_telemetry must be a dict"
        for tbk in _CACHE_TELEMETRY_BOOL_KEYS:
            if tbk in st_tel and st_tel[tbk] is not None and not isinstance(st_tel[tbk], bool):
                return False, f"inductor_cache scan_telemetry.{tbk} must be bool, got {_fmt_val_safe(st_tel[tbk])}"
        for tik in _CACHE_TELEMETRY_INT_KEYS:
            if tik in st_tel and st_tel[tik] is not None and _strict_nonneg_int(st_tel[tik]) is None:
                return False, f"inductor_cache scan_telemetry.{tik} must be non-negative int, got {_fmt_val_safe(st_tel[tik])}"
        if "incomplete_reasons" in st_tel and st_tel["incomplete_reasons"] is not None:
            ir = st_tel["incomplete_reasons"]
            if not isinstance(ir, list) or any(not isinstance(x, str) for x in ir):
                return False, "inductor_cache scan_telemetry.incomplete_reasons must be list[str]"
        # Enforce internal telemetry consistency so contradictory summary booleans NEVER override raw failure counters or parse_errors (kills R7 P0-05 & R10 P0-09!)
        t_wk = _strict_nonneg_int(st_tel.get("walk_errors")) or 0
        t_fdisc = _strict_nonneg_int(st_tel.get("files_discovered"))
        t_fexam = _strict_nonneg_int(st_tel.get("files_examined"))
        t_fskip = _strict_nonneg_int(st_tel.get("files_skipped")) or 0
        t_dskip = _strict_nonneg_int(st_tel.get("dirs_skipped")) or 0
        t_ffail = _strict_nonneg_int(st_tel.get("files_failed")) or 0
        t_sfail = _strict_nonneg_int(st_tel.get("source_parse_failures")) or 0
        t_efail = _strict_nonneg_int(st_tel.get("embedded_source_parse_failures")) or 0
        t_ucub = _strict_nonneg_int(st_tel.get("uninspected_cubin_count")) or 0
        t_walk_trunc = bool(st_tel.get("scan_truncated") is True)
        t_any_trunc = bool(t_walk_trunc or st_tel.get("any_truncated") is True)
        t_inv_bad = bool(
            (t_fdisc is not None and t_fexam is not None and (t_fexam > t_fdisc or (t_fexam + t_fskip) < t_fdisc))
            or (t_fexam is not None and t_ffail > t_fexam)
        )
        if t_inv_bad:
            return False, "inductor_cache scan_telemetry file inventory counts violate conservation"
        # Directory-walk `scan_complete` is distinct from per-artifact audit caps (`any_truncated`; kills R8 P1-13!)
        if st_tel.get("scan_complete") is True and (t_wk > 0 or t_walk_trunc or t_fskip > 0 or t_dskip > 0):
            return False, "inductor_cache scan_telemetry.scan_complete=True contradicted by walk_errors/scan_truncated/skipped entries"
        if st_tel.get("source_inspection_complete") is True and (t_walk_trunc or t_wk > 0 or t_dskip > 0 or t_sfail > 0 or t_efail > 0):
            return False, "inductor_cache scan_telemetry.source_inspection_complete=True contradicted by walk/parse failures or truncated walk"
        if st_tel.get("disassemble_cubin_requested") is True and t_ucub > 0 and st_tel.get("cubin_disassembly_incomplete") is False:
            return False, "inductor_cache scan_telemetry.cubin_disassembly_incomplete=False contradicted by uninspected_cubin_count>0 with disassemble_cubin_requested=True"
        if st_tel.get("spill_evidence_complete") is True and (
            st_tel.get("scan_complete") is False
            or t_any_trunc
            or st_tel.get("cubin_disassembly_incomplete") is True
            or t_ucub > 0
            or t_ffail > 0
            or t_efail > 0
            or st_tel.get("sass_inspection_complete") is False
            or len(cache_parse_errs) > 0
            or rep.get("status") != "ok"
            or st_tel.get("variant_linking_complete") is False
        ):
            return False, "inductor_cache scan_telemetry.spill_evidence_complete=True contradicted by failed/truncated/uninspected telemetry, incomplete SASS, partial status, or parse_errors"
        if st_tel.get("coverage_complete") is True and (
            st_tel.get("spill_evidence_complete") is False
            or st_tel.get("source_inspection_complete") is False
            or st_tel.get("sass_inspection_complete") is False
            or len(cache_parse_errs) > 0
            or rep.get("status") != "ok"
        ):
            return False, "inductor_cache scan_telemetry.coverage_complete=True contradicted by spill/source/sass completeness=False, partial status, or parse_errors"
    any_compiled_field = False
    variant_spill_statuses: list[str] = []
    for idx, vk in enumerate(ks):
        if not isinstance(vk, dict):
            return False, f"inductor_cache kernels[{idx}] is not a dict"
        kn = vk.get("kernel_name")
        if not isinstance(kn, str) or not kn.strip():
            return False, f"inductor_cache kernels[{idx}].kernel_name invalid"
        arch_v = vk.get("arch")
        if arch_v is not None and not isinstance(arch_v, str):
            return False, f"inductor_cache kernels[{idx}].arch invalid"
        for bkey in ("attachment_ambiguous", "compiler_metadata_conflict"):
            bv = vk.get(bkey)
            if bv is not None and not isinstance(bv, bool):
                return False, f"inductor_cache kernels[{idx}].{bkey} must be bool, got {_fmt_val_safe(bv)}"
        v_sp_st, sp_err = _derive_cache_variant_spill_status(vk)
        if sp_err or v_sp_st is None:
            return False, f"inductor_cache kernels[{idx}]: {sp_err or 'invalid spill status'}"
        variant_spill_statuses.append(v_sp_st)
        # Validate nested `sass_audit` with the EXACT same single-kernel SASS conservation validator as standalone SASS (kills R9 P1-04, R10 P1-02 & R11 P1-10!)
        if vk.get("sass_local_mem_ops") is not None and _strict_nonneg_int(vk.get("sass_local_mem_ops")) is None:
            return False, f"inductor_cache kernels[{idx}].sass_local_mem_ops invalid"
        sa_v = vk.get("sass_audit")
        valid_sass_audit = False
        if sa_v is not None:
            ok_sa, parsed_sa, err_sa = _validate_sass_kernel_dict(sa_v, f"inductor_cache kernels[{idx}].sass_audit")
            if not ok_sa:
                return False, err_sa
            valid_sass_audit = parsed_sa
            sa_cnts = sa_v.get("counts") if isinstance(sa_v.get("counts"), dict) else {}
            sa_rej_sub = sum(
                int(sa_cnts[f])
                for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS
                if f in sa_cnts and _strict_nonneg_int(sa_cnts[f]) is not None
            )
            sa_rej_tot = _strict_nonneg_int(sa_cnts.get("rejected_statements"))
            sa_cand = _strict_nonneg_int(sa_cnts.get("candidate_statements"))
            sa_tot_inst = _strict_nonneg_int(sa_cnts.get("total_instructions"))
            sa_unk_cnt = _strict_nonneg_int(sa_cnts.get("unknown_opcode_count"))
            sa_unaccounted_cand = bool(
                sa_cand is not None
                and (
                    sa_tot_inst is None
                    or sa_unk_cnt is None
                    or sa_rej_tot is None
                    or (sa_tot_inst + sa_unk_cnt + sa_rej_tot) != sa_cand
                )
            )
            sa_has_unrec = (
                (sa_unk_cnt or 0) > 0
                or (sa_rej_tot or 0) > 0
                or sa_rej_sub > 0
                or sa_unaccounted_cand
            )
            # Unparsed (`parsed=False`), truncated, arch-conflicting, or incomplete-opcode nested `sass_audit` MUST veto complete telemetry & cubin exemption (kills R13-R18 P0-04!)
            if isinstance(st_tel, dict) and (sa_v.get("instruction_coverage_truncated") is True or not parsed_sa or sa_v.get("arch_conflict") is True or sa_has_unrec):
                ir_st = st_tel.get("incomplete_reasons")
                cubin_only_exempt = (
                    st_tel.get("sass_inspection_complete") is not False
                    and st_tel.get("disassemble_cubin_requested") is False
                    and isinstance(ir_st, list)
                    and set(ir_st) == {"uninspected_cubins_not_requested"}
                )
                if (
                    st_tel.get("sass_inspection_complete") is True
                    or st_tel.get("coverage_complete") is True
                    or st_tel.get("spill_evidence_complete") is True
                    or cubin_only_exempt
                ):
                    return False, f"inductor_cache kernels[{idx}].sass_audit truncated/unparsed/arch_conflict contradicts complete telemetry"
            # Cross-check `sass_local_mem_ops == ldl + stl` against nested `sass_audit.counts` with big-int-safe formatting (kills R12 P2-04 & R13 P1-13!)
            if vk.get("sass_local_mem_ops") is not None and isinstance(sa_v.get("counts"), dict):
                s_cnts_c = sa_v["counts"]
                ldl_c = s_cnts_c.get("ldl_local_loads")
                stl_c = s_cnts_c.get("stl_local_stores")
                ops_c = int(vk["sass_local_mem_ops"])
                if ops_c == 0 and sa_v.get("has_local_mem_access") is None:
                    return False, f"inductor_cache kernels[{idx}].sass_local_mem_ops=0 contradicts incomplete sass_audit.has_local_mem_access=None"
                if ldl_c is not None and stl_c is not None:
                    if ops_c != (int(ldl_c) + int(stl_c)):
                        return False, (
                            f"inductor_cache kernels[{idx}].sass_local_mem_ops={_fmt_int_safe(ops_c)} "
                            f"contradicts sass_audit LDL+STL={_fmt_int_safe(int(ldl_c) + int(stl_c))}"
                        )
                elif ldl_c is not None or stl_c is not None:
                    if ops_c < (int(ldl_c or 0) + int(stl_c or 0)):
                        return False, (
                            f"inductor_cache kernels[{idx}].sass_local_mem_ops={_fmt_int_safe(ops_c)} "
                            "below sass_audit LDL/STL count"
                        )
        has_valid_pe = isinstance(vk.get("ptxas_entry"), dict) and any(
            vk["ptxas_entry"].get(pk_f) is not None
            for pk_f in ("registers", "registers_used", "spill_store_bytes", "spill_stores_bytes", "spill_load_bytes", "spill_loads_bytes", "has_register_spill")
        )
        has_valid_tm = isinstance(vk.get("triton_metadata"), dict) and any(
            vk["triton_metadata"].get(tm_f) is not None
            for tm_f in ("compiled_regs", "n_regs", "compiled_shared_bytes", "shared", "triton_n_spills", "n_spills")
        )
        if (
            _valid_regs_domain(vk.get("compiled_regs")) is not None
            or _strict_nonneg_int(vk.get("compiled_shared_bytes")) is not None
            or _strict_nonneg_int(vk.get("triton_n_spills")) is not None
            or _strict_nonneg_int(vk.get("ptxas_spill_store_bytes")) is not None
            or _strict_nonneg_int(vk.get("ptxas_spill_load_bytes")) is not None
            or has_valid_pe
            or has_valid_tm
            or valid_sass_audit
        ):
            any_compiled_field = True
    if rep.get("evidence") == "COMPILED" and not any_compiled_field and any_sp is None:
        return False, "inductor_cache declares evidence='COMPILED' yet contains 0 compiled kernel fields"
    if rep.get("evidence") != "COMPILED" and (any_compiled_field or any_sp is not None):
        return False, f"inductor_cache declares evidence={rep.get('evidence')!r} yet contains compiled spill/telemetry fields"
    # Recompute global spill completeness from ALL actual variant statuses & conflict/ambiguity flags (kills R11 P0-07 & R15 P0-04!)
    all_variants_have_clean_spill_ev = bool(
        variant_spill_statuses
        and all(st in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED") for st in variant_spill_statuses)
        and not any(
            vk.get("attachment_ambiguous") is True
            or vk.get("compiler_metadata_conflict") is True
            or (
                isinstance(vk.get("sass_audit"), dict)
                and (
                    vk["sass_audit"].get("arch_conflict") is True
                    or vk["sass_audit"].get("parsed") is False
                    or vk["sass_audit"].get("instruction_coverage_truncated") is True
                    or (
                        isinstance(vk["sass_audit"].get("counts"), dict)
                        and (
                            (_strict_nonneg_int(vk["sass_audit"]["counts"].get("unknown_opcode_count")) or 0) > 0
                            or (_strict_nonneg_int(vk["sass_audit"]["counts"].get("rejected_statements")) or 0) > 0
                        )
                    )
                )
            )
            for vk in ks
        )
    )
    if isinstance(st_tel, dict) and st_tel.get("spill_evidence_complete") is True and not all_variants_have_clean_spill_ev:
        return False, "inductor_cache scan_telemetry.spill_evidence_complete=True contradicted by unverified, conflicting, or ambiguous variant"
    # Cross-check cache-level `any_compiled_spill` against variant spill verdicts (kills R8 P0-03!)
    if any_sp is False:
        if any(st in ("SPILL_DETECTED", "CONFLICTING", "UNVERIFIED") for st in variant_spill_statuses):
            return False, "inductor_cache any_compiled_spill=False contradicted by spilled, conflicting, or unverified variant"
        if not isinstance(st_tel, dict) or st_tel.get("spill_evidence_complete") is not True:
            return False, "inductor_cache any_compiled_spill=False requires scan_telemetry.spill_evidence_complete=True"
    elif any_sp is True:
        # In a complete cache (no uninspected/truncated/failed artifacts), `any_compiled_spill=True` cannot coexist with ALL variants CONFIRMED_ZERO_SPILL
        all_zero = bool(variant_spill_statuses) and all(st == "CONFIRMED_ZERO_SPILL" for st in variant_spill_statuses)
        tel_claims_complete = bool(
            isinstance(st_tel, dict)
            and st_tel.get("spill_evidence_complete") is True
            and st_tel.get("scan_complete") is not False
            and st_tel.get("scan_truncated") is not True
            and st_tel.get("any_truncated") is not True
            and (_strict_nonneg_int(st_tel.get("files_failed")) or 0) == 0
        )
        if all_zero and (tel_claims_complete or st_tel is None):
            return False, "inductor_cache any_compiled_spill=True contradicted by all variants confirming 0 spills"
    return True, None


def _launch_id_equals(k: dict[str, Any], target_lid: str | int) -> bool:
    """Strictly match profiler `id` namespace using the EXACT same canonical key as duplicate-ID validation (kills R10 P1-10!)."""
    raw_key = _canonical_launch_id_key(k.get("id"))
    tgt_key = _canonical_launch_id_key(target_lid)
    return raw_key is not None and tgt_key is not None and raw_key == tgt_key


def _select_ncu_launches(
    ncu_rep: dict[str, Any] | None,
    ncu_valid: bool,
    target_kernel_name: str | None,
    *,
    launch_id: str | int | None = None,
    launch_seq: int | None = None,
    report_segment: int | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Return ALL matched NCU launches in canonical sorted order for permutation-invariant per-launch evaluation."""
    if not ncu_valid or not isinstance(ncu_rep, dict):
        return [], "unavailable_or_invalid_evidence"
    ks = [k for k in (ncu_rep.get("kernels") or []) if isinstance(k, dict)]
    if not ks:
        return [], "no_kernels"

    if report_segment is not None:
        ks = [k for k in ks if (0 if k.get("report_segment") is None else k.get("report_segment")) == report_segment]
        if not ks:
            return [], f"no_ncu_launch_matching_segment({_fmt_val_safe(report_segment)})"
    if launch_id is not None:
        ks = [k for k in ks if _launch_id_equals(k, launch_id)]
        if not ks:
            return [], f"no_ncu_launch_matching_id({_fmt_val_safe(launch_id)})"
    if launch_seq is not None:
        ks = [k for k in ks if not isinstance(k.get("launch_seq"), bool) and k.get("launch_seq") == launch_seq]
        if not ks:
            return [], f"no_ncu_launch_matching_seq({_fmt_val_safe(launch_seq)})"

    if target_kernel_name is not None:
        matched, mode = _match_by_target(ks, lambda k: k.get("kernel_name"), target_kernel_name)
        if not matched:
            return [], f"no_ncu_kernel_matching({target_kernel_name!r})"
        names = {_symbol_stem(str(k.get("kernel_name") or "")) for k in matched}
        if len(names) > 1:
            return [], f"ambiguous_ncu_match({len(names)} distinct kernels match {target_kernel_name!r})"
    else:
        unique_names = {_symbol_stem(str(k.get("kernel_name") or "")) for k in ks}
        if len(unique_names) != 1:
            return [], f"multi_kernel_ncu_unmatched({len(unique_names)} distinct kernels; pass target_kernel_name)"
        matched = ks
        mode = "single_symbol"

    # Reject if ANY matched launch has missing/duplicate-ID ambiguity (segment-scoped when available + unscoped artifact-level protection; kills R9 P1-08 & P1-10!)
    amb_k_names = {
        str(x).strip()
        for x in (ncu_rep.get("identity_ambiguous_kernels") or [])
        if isinstance(x, str) and x.strip()
    }
    amb_seg_raw = ncu_rep.get("identity_ambiguous_segments")
    amb_seg_pairs: set[tuple[int, str]] | None = None
    if isinstance(amb_seg_raw, list):
        amb_seg_pairs = {
            (int(it["report_segment"]), str(it["kernel_name"]).strip())
            for it in amb_seg_raw
            if isinstance(it, dict)
            and _strict_nonneg_int(it.get("report_segment")) is not None
            and isinstance(it.get("kernel_name"), str)
            and it["kernel_name"].strip()
        }
    if any(k.get("identity_ambiguous") is True for k in matched) or (
        ncu_rep.get("format") == "details_long" and any(_canonical_launch_id_key(k.get("id")) is None for k in matched)
    ):
        return [], "ambiguous_ncu_missing_launch_id"
    if amb_seg_pairs:
        if any(
            (int(k.get("report_segment") or 0), str(k.get("kernel_name") or "").strip()) in amb_seg_pairs
            or any(
                int(k.get("report_segment") or 0) == seg_a and _symbols_strictly_match(str(k.get("kernel_name") or ""), kn_a)
                for seg_a, kn_a in amb_seg_pairs
            )
            for k in matched
        ):
            return [], "ambiguous_ncu_missing_launch_id"
    elif amb_k_names and any(
        str(k.get("kernel_name") or "").strip() in amb_k_names
        or any(_symbols_strictly_match(str(k.get("kernel_name") or ""), ak) for ak in amb_k_names)
        for k in matched
    ):
        return [], "ambiguous_ncu_missing_launch_id"
    if ncu_rep.get("identity_ambiguous") is True and not amb_k_names and not (amb_seg_pairs or set()):
        # Unscoped artifact-level identity_ambiguous=True CANNOT be overridden by matched launches claiming False unless another launch carries the ambiguity!
        other_flagged = any(
            isinstance(ok, dict) and ok.get("identity_ambiguous") is True and ok not in matched
            for ok in (ncu_rep.get("kernels") or [])
        )
        if not other_flagged:
            return [], "ambiguous_ncu_missing_launch_id"

    # Reject if ANY matched launch failed to parse counters (fixes P1-04 & P2-06!)
    unparsed_n = sum(
        1
        for k in matched
        if k.get("parsed") is False or (k.get("n_parsed_metrics") == 0) or (not _ncu_kernel_has_any_counter(k))
    )
    if unparsed_n > 0:
        return [], f"incomplete_ncu_launches_unparsed({unparsed_n}/{len(matched)} unparsed)"

    # Canonical deterministic ordering for 100% permutation invariance (kills P2-04!)
    matched = sorted(
        matched,
        key=lambda k: (
            str(k.get("kernel_name") or ""),
            (k.get("report_segment") is None, k.get("report_segment") if k.get("report_segment") is not None else 0),
            _seq_sort_key(k.get("launch_seq")),
            _seq_sort_key(k.get("id") if k.get("id") is not None else ""),
        ),
    )

    # Require identical launch configuration across multi-launch groups
    if len(matched) > 1:
        cfg_fields = ("host_name", "grid_size", "block_size", "process_id", "device_id", "context_id", "stream_id")
        ref_cfg = tuple(matched[0].get(cf) for cf in cfg_fields)
        if any(tuple(k.get(cf) for cf in cfg_fields) != ref_cfg for k in matched[1:]):
            return [], f"ambiguous_multi_launch_config_differs({len(matched)} launches; pass launch_id/launch_seq/report_segment)"
        # Also detect repeated profiler IDs across distinct segments (handles mixed None & int safely — kills P1-01!)
        segs = {k.get("report_segment", 0) for k in matched}
        if len(segs) > 1 and launch_id is not None and report_segment is None and launch_seq is None:
            segs_sorted = sorted(segs, key=lambda x: (x is None, x if x is not None else 0))
            segs_disp = "[" + ", ".join(_fmt_val_safe(s) for s in segs_sorted) + "]"
            return [], f"ambiguous_repeated_id_across_segments(id={_fmt_val_safe(launch_id)} in segments={segs_disp}; pass report_segment or launch_seq)"
        return matched, f"matched_multi_launch_{mode}({len(matched)})"

    return matched, f"matched_single_launch_{mode}"


def _select_sass_kernel(
    sass_rep: dict[str, Any] | None,
    sass_valid: bool,
    target_kernel_name: str | None,
    expected_arch: str | None,
) -> tuple[dict[str, Any] | None, str]:
    if not sass_valid or not isinstance(sass_rep, dict):
        return None, "unavailable_or_invalid_evidence"
    ks = [k for k in (sass_rep.get("kernels") or []) if isinstance(k, dict)]
    if not ks:
        return None, "no_kernels"
    unique_art_arch, _, _ = _resolve_sass_artifact_arch(sass_rep)
    has_per_kernel_arch = any(isinstance(ok.get("arch"), str) and ok.get("arch").strip() for ok in ks)
    if expected_arch:
        norm_exp = _norm_arch_exact(expected_arch)
        def _eff_k_arch(k: dict[str, Any]) -> str | None:
            ka = k.get("arch")
            if isinstance(ka, str) and ka.strip():
                return ka.strip()
            return unique_art_arch if not has_per_kernel_arch else None
        scope_ks = ks
        if target_kernel_name is not None:
            m_t, _ = _match_by_target(ks, lambda k: k.get("kernel_name"), target_kernel_name)
            if m_t:
                scope_ks = m_t
        arches_present = [_norm_arch_exact(str(_eff_k_arch(k))) for k in scope_ks if _eff_k_arch(k)]
        if arches_present:
            exact_arch_ks = [k for k in scope_ks if _eff_k_arch(k) and _norm_arch_exact(str(_eff_k_arch(k))) == norm_exp]
            if not exact_arch_ks:
                return None, f"sass_arch_mismatch(expected={expected_arch}, observed={sorted(set(arches_present))})"
            # Retain arch-less (`_eff_k_arch is None`) variants alongside exact-arch matches so unparsed/ambiguous
            # same-name variants without arch tags are NEVER silently dropped (kills R7 P1-07 & R13 P0-06!)
            ks = [k for k in scope_ks if (not _eff_k_arch(k)) or _norm_arch_exact(str(_eff_k_arch(k))) == norm_exp]
    if target_kernel_name is not None:
        matched, mode = _match_by_target(ks, lambda k: k.get("kernel_name"), target_kernel_name)
        if any(k.get("arch_conflict") is True for k in matched):
            return None, f"sass_arch_conflict(conflicting architecture headers for {target_kernel_name!r})"
        if any(k.get("parsed") is False for k in matched):
            return None, f"incomplete_sass_variants_unparsed({len(matched)} matches for {target_kernel_name!r})"
        if len(matched) == 1:
            if sass_rep.get("architecture_conflict") is True:
                mk_arch = matched[0].get("arch")
                if not isinstance(mk_arch, str) or not mk_arch.strip():
                    return None, f"sass_arch_conflict(conflicting artifact architecture headers without independent arch on {target_kernel_name!r})"
            return matched[0], f"matched_single_kernel_{mode}"
        return None, f"sass_match_ambiguous_or_missing({len(matched)} matches for {target_kernel_name!r})"
    if sass_rep.get("architecture_conflict") is True or any(k.get("arch_conflict") is True for k in ks):
        return None, f"sass_arch_conflict(conflicting architecture headers across {len(ks)} kernels)"
    if any(k.get("parsed") is False for k in ks):
        return None, f"incomplete_sass_variants_unparsed({len(ks)} kernels)"
    if len(ks) == 1:
        return ks[0], "single_kernel"
    return None, f"multi_kernel_sass_unmatched({len(ks)} kernels; pass target_kernel_name)"


def _extract_cache_variant_hashes(vk: dict[str, Any]) -> set[str]:
    hashes: set[str] = set()
    if isinstance(vk.get("compilation_hash"), str) and vk["compilation_hash"].strip():
        hashes.add(vk["compilation_hash"].strip())
    for nkey in ("triton_metadata", "ptxas_entry", "sass_audit", "ptx_audit"):
        nv = vk.get(nkey)
        if isinstance(nv, dict):
            for hk in ("compilation_hash", "hash"):
                hv = nv.get(hk)
                if isinstance(hv, str) and hv.strip():
                    hashes.add(hv.strip())
    return hashes


def _select_compiler_spill_variant(
    ptxas_rep: dict[str, Any] | None,
    ptxas_valid: bool,
    cache_rep: dict[str, Any] | None,
    cache_valid: bool,
    bound_kernel_name: str | None,
    expected_arch: str | None,
    *,
    ptxas_err: str | None = None,
    cache_err: str | None = None,
) -> tuple[list[str], list[str], list[str], str, list[tuple[str, str]]]:
    """Extract spill verdicts strictly bound to `bound_kernel_name` (requires positive completeness proof & records observed arches!)."""
    refuted_srcs: list[str] = []
    confirmed_srcs: list[str] = []
    conflict_srcs: list[str] = []
    notes: list[str] = []
    observed_arches: list[tuple[str, str]] = []
    observed_ptxas_hashes: set[str] = set()
    observed_cache_hashes: set[str] = set()
    observed_ptxas_regs: set[int] = set()
    observed_cache_regs: set[int] = set()
    ptxas_variants_info: list[tuple[str | None, set[str], int | None]] = []
    cache_variants_info: list[tuple[str | None, set[str], int | None]] = []
    matched_p: list[dict[str, Any]] = []
    matched_c: list[dict[str, Any]] = []
    norm_exp = _norm_arch_exact(expected_arch) if expected_arch else None

    if ptxas_rep is not None and not ptxas_valid:
        matched_rej_p = False
        if isinstance(ptxas_rep, dict):
            if ptxas_rep.get("any_spill") is True:
                matched_rej_p = True
                conflict_srcs.append(
                    f"rejected ptxas summary (any_spill=True; {ptxas_err or 'failed artifact validation'})"
                )
            raw_ks = ptxas_rep.get("kernels")
            if isinstance(raw_ks, list):
                for raw_pk in raw_ks:
                    if not isinstance(raw_pk, dict):
                        continue
                    npk, nerr = _normalize_ptxas_kernel_entry(raw_pk)
                    k_cand = (
                        npk["kernel_name"]
                        if npk is not None
                        else (
                            raw_pk.get("kernel_name").strip()
                            if isinstance(raw_pk.get("kernel_name"), str) and raw_pk.get("kernel_name").strip()
                            else (
                                raw_pk.get("kernel").strip()
                                if isinstance(raw_pk.get("kernel"), str) and raw_pk.get("kernel").strip()
                                else None
                            )
                        )
                    )
                    if bound_kernel_name is not None and k_cand is not None:
                        m_cand, _ = _match_by_target([k_cand], lambda s: s, bound_kernel_name)
                        if not m_cand:
                            continue
                    matched_rej_p = True
                    st_raw = raw_pk.get("spill_store_bytes", raw_pk.get("spill_stores_bytes"))
                    ld_raw = raw_pk.get("spill_load_bytes", raw_pk.get("spill_loads_bytes"))
                    pos_sp = (
                        (isinstance(st_raw, int) and not isinstance(st_raw, bool) and st_raw > 0)
                        or (isinstance(ld_raw, int) and not isinstance(ld_raw, bool) and ld_raw > 0)
                        or (raw_pk.get("has_register_spill") is True)
                        or (npk is not None and npk.get("has_register_spill") is True)
                    )
                    if pos_sp or nerr:
                        conflict_srcs.append(
                            f"rejected ptxas[{k_cand or bound_kernel_name or 'entry'}] ({nerr or ptxas_err or 'spilled/contradictory'})"
                        )
                    else:
                        notes.append(
                            f"rejected_ptxas_variant({k_cand or bound_kernel_name or 'entry'}: {ptxas_err or 'rejected ptxas artifact'})"
                        )
        if not matched_rej_p:
            notes.append(f"rejected_ptxas_artifact({ptxas_err or 'invalid ptxas_log'})")

    if cache_rep is not None and not cache_valid:
        matched_rej_c = False
        if isinstance(cache_rep, dict):
            if cache_rep.get("any_compiled_spill") is True:
                matched_rej_c = True
                conflict_srcs.append(
                    f"rejected cache summary (any_compiled_spill=True; {cache_err or 'failed artifact validation'})"
                )
            raw_cks = cache_rep.get("kernels")
            if isinstance(raw_cks, list):
                for raw_vk in raw_cks:
                    if not isinstance(raw_vk, dict):
                        continue
                    k_cand = raw_vk.get("kernel_name") if isinstance(raw_vk.get("kernel_name"), str) else None
                    if bound_kernel_name is not None and k_cand is not None:
                        m_cand, _ = _match_by_target([k_cand], lambda s: s, bound_kernel_name)
                        if not m_cand:
                            continue
                    matched_rej_c = True
                    sp_v, sp_e = _derive_cache_variant_spill_status(raw_vk)
                    if sp_v in ("SPILL_DETECTED", "CONFLICTING") or sp_e is not None:
                        conflict_srcs.append(
                            f"rejected cache[{k_cand or bound_kernel_name or 'variant'}] ({sp_e or cache_err or sp_v})"
                        )
                    else:
                        notes.append(
                            f"rejected_cache_variant({k_cand or bound_kernel_name or 'variant'}: {cache_err or 'rejected cache artifact'})"
                        )
        if not matched_rej_c:
            notes.append(f"rejected_cache_artifact({cache_err or 'invalid inductor_cache'})")

    if ptxas_valid and isinstance(ptxas_rep, dict):
        ptxas_incomplete = bool(
            ptxas_rep.get("status") == "partial"
            or ptxas_rep.get("evidence") == "PARTIAL"
            or bool(ptxas_rep.get("parse_errors"))
        )
        norm_p_ks: list[dict[str, Any]] = []
        for raw_pk in (ptxas_rep.get("kernels") or []):
            npk, err = _normalize_ptxas_kernel_entry(raw_pk)
            if err is None and npk is not None:
                norm_p_ks.append(npk)
        if bound_kernel_name is not None and norm_p_ks:
            matched_p, _ = _match_by_target(norm_p_ks, lambda k: k["kernel_name"], bound_kernel_name)
            if norm_exp and any(k.get("arch") for k in matched_p):
                # Drop ONLY variants with a DIFFERENT explicit arch; retain arch-less variants to preserve ambiguity (kills R7 P1-07!)
                matched_p = [k for k in matched_p if (not k.get("arch")) or _norm_arch_exact(str(k.get("arch"))) == norm_exp]
            for pk_o in matched_p:
                pk_a = str(pk_o["arch"]) if pk_o.get("arch") else None
                if pk_a:
                    observed_arches.append(("ptxas", pk_a))
                pk_hs = {str(pk_o["compilation_hash"])} if pk_o.get("compilation_hash") else set()
                observed_ptxas_hashes.update(pk_hs)
                pk_r = _valid_regs_domain(pk_o.get("registers"))
                if pk_r is not None:
                    observed_ptxas_regs.add(pk_r)
                st_b_o = pk_o.get("spill_store_bytes")
                ld_b_o = pk_o.get("spill_load_bytes")
                if (st_b_o is not None and st_b_o > 0) or (ld_b_o is not None and ld_b_o > 0) or pk_o.get("has_register_spill") is True:
                    pk_sp_st = "SPILL_DETECTED"
                elif st_b_o == 0 and ld_b_o == 0:
                    pk_sp_st = "OBSERVED_ZERO_SPILL" if ptxas_incomplete else "CONFIRMED_ZERO_SPILL"
                else:
                    pk_sp_st = "OTHER"
                ptxas_variants_info.append((_norm_arch_exact(pk_a) if pk_a else None, pk_hs, pk_r, pk_sp_st))
            if len(matched_p) == 1:
                pk = matched_p[0]
                st_b = pk.get("spill_store_bytes")
                ld_b = pk.get("spill_load_bytes")
                if (st_b is not None and st_b > 0) or (ld_b is not None and ld_b > 0):
                    refuted_srcs.append(
                        f"ptxas[{pk['kernel_name']}] (spill stores={_fmt_val_safe(st_b)}B, loads={_fmt_val_safe(ld_b)}B)"
                    )
                elif st_b == 0 and ld_b == 0:
                    if ptxas_incomplete:
                        # Partial ptxas with parse errors CANNOT confirm zero spills (kills R9 P0-10!)
                        notes.append(f"partial_ptxas_cannot_confirm_zero_spill(ptxas[{pk['kernel_name']}])")
                    else:
                        confirmed_srcs.append(f"ptxas[{pk['kernel_name']}] (0 spill store/load bytes)")
                elif pk.get("has_register_spill") is True:
                    # Explicit `has_register_spill=True` without byte counts MUST block zero-spill confirmation (kills R7 P0-07!)
                    conflict_srcs.append(
                        f"ptxas[{pk['kernel_name']}] (explicit has_register_spill=True without spill byte counts)"
                    )
                else:
                    # Single matched ptxas entry lacking spill proof MUST block other sources from confirming zero spills (symmetric with cache & multi-entry ptxas; kills R13 P0-07!)
                    notes.append(f"unverified_ptxas_variant(ptxas[{pk['kernel_name']}])")
            elif len(matched_p) > 1:
                verdicts = {pk["has_register_spill"] for pk in matched_p}
                if verdicts == {True}:
                    if all(
                        (pk.get("spill_store_bytes") is not None and pk["spill_store_bytes"] > 0)
                        or (pk.get("spill_load_bytes") is not None and pk["spill_load_bytes"] > 0)
                        for pk in matched_p
                    ):
                        refuted_srcs.append(f"ptxas[{bound_kernel_name}] (all {len(matched_p)} entries spilled)")
                    else:
                        conflict_srcs.append(
                            f"ptxas[{bound_kernel_name}] ({len(matched_p)} entries report register spill without complete byte counts)"
                        )
                elif verdicts == {False}:
                    if ptxas_incomplete:
                        notes.append(f"partial_ptxas_cannot_confirm_zero_spill(ptxas[{bound_kernel_name}])")
                    else:
                        confirmed_srcs.append(f"ptxas[{bound_kernel_name}] (all {len(matched_p)} entries 0 spills)")
                elif True in verdicts:
                    # Preserves observed positive spill even when sibling variant is unverified (`{True, None}` — kills P1-11!)
                    conflict_srcs.append(
                        f"ptxas[{bound_kernel_name}] ({len(matched_p)} entries include observed register spill alongside disagreeing/unverified variants)"
                    )
                else:
                    notes.append(f"ambiguous_ptxas_variants({len(matched_p)} entries partially verified on spills)")
        elif bound_kernel_name is None and not norm_p_ks:
            sp_flag = ptxas_rep.get("any_spill")
            if sp_flag is True:
                refuted_srcs.append("ptxas log summary (any_spill=True)")
            elif sp_flag is False:
                if ptxas_incomplete:
                    notes.append("partial_ptxas_cannot_confirm_zero_spill(summary)")
                else:
                    confirmed_srcs.append("ptxas log summary (any_spill=False)")
        # Unresolved positive `any_spill=True` summary (not explained by any kernel entry reporting spill) MUST block cross-artifact zero-spill confirmation! (Kills R11 P0-08!)
        if ptxas_rep.get("any_spill") is True and not any(e.get("has_register_spill") is True for e in norm_p_ks) and not refuted_srcs:
            conflict_srcs.append("ptxas log summary (any_spill=True unresolved across kernel entries)")

    if cache_valid and isinstance(cache_rep, dict) and cache_rep.get("evidence") == "COMPILED":
        tel = cache_rep.get("scan_telemetry") if isinstance(cache_rep.get("scan_telemetry"), dict) else {}
        cache_status = cache_rep.get("status")
        cache_parse_errs = list(cache_rep.get("parse_errors") or [])
        c_ks = [k for k in (cache_rep.get("kernels") or []) if isinstance(k, dict) and k.get("kernel_name")]
        all_cache_variants_spill_clean = bool(
            c_ks
            and all(
                _derive_cache_variant_spill_status(vk)[0] in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED")
                and vk.get("attachment_ambiguous") is not True
                and vk.get("compiler_metadata_conflict") is not True
                and not (
                    isinstance(vk.get("sass_audit"), dict)
                    and (
                        vk["sass_audit"].get("parsed") is False
                        or vk["sass_audit"].get("instruction_coverage_truncated") is True
                        or vk["sass_audit"].get("arch_conflict") is True
                        or (
                            isinstance(vk["sass_audit"].get("counts"), dict)
                            and (
                                (_strict_nonneg_int(vk["sass_audit"]["counts"].get("unknown_opcode_count")) or 0) > 0
                                or (_strict_nonneg_int(vk["sass_audit"]["counts"].get("rejected_statements")) or 0) > 0
                            )
                        )
                    )
                )
                for vk in c_ks
            )
        )
        # Unresolved positive `any_compiled_spill=True` not explained by any variant MUST block cross-artifact zero-spill confirmation! (Kills R11 P0-08!)
        if (
            cache_rep.get("any_compiled_spill") is True
            and not any(_derive_cache_variant_spill_status(vk)[0] == "SPILL_DETECTED" for vk in c_ks)
        ):
            conflict_srcs.append("inductor_cache summary (any_compiled_spill=True unresolved across kernel variants)")
        files_failed_n = _strict_nonneg_int(tel.get("files_failed"))
        files_skipped_n = _strict_nonneg_int(tel.get("files_skipped"))
        dirs_skipped_n = _strict_nonneg_int(tel.get("dirs_skipped"))
        src_fail_n = _strict_nonneg_int(tel.get("source_parse_failures"))
        emb_fail_n = _strict_nonneg_int(tel.get("embedded_source_parse_failures"))
        walk_err_n = _strict_nonneg_int(tel.get("walk_errors"))
        uninsp_cubins_n = _strict_nonneg_int(tel.get("uninspected_cubin_count"))
        inc_reasons_raw = tel.get("incomplete_reasons")
        inc_reasons = set(inc_reasons_raw) if isinstance(inc_reasons_raw, list) else None

        files_discovered_n = _strict_nonneg_int(tel.get("files_discovered"))
        files_examined_n = _strict_nonneg_int(tel.get("files_examined"))
        n_linked_decl = _strict_nonneg_int(cache_rep.get("n_linked_kernels")) if "n_linked_kernels" in cache_rep else None
        inv_conserved = bool(
            (n_linked_decl is None or n_linked_decl == len(c_ks))
            and (files_discovered_n is None or files_examined_n is None or (files_examined_n <= files_discovered_n and (files_examined_n + (files_skipped_n or 0)) >= files_discovered_n))
            and (files_examined_n is None or files_failed_n is None or files_failed_n <= files_examined_n)
        )

        # Positive completeness proof REQUIRED with FULL telemetry check, explicit sass_inspection_complete veto, zero raw parse_errors, & ALL variants having clean spill evidence (kills R7 P0-05, R10 P0-09, R11 P0-06/07 & R13 P0-03/05 & R16 P0-05!)
        base_scan_complete = bool(
            tel
            and inv_conserved
            and len(cache_parse_errs) == 0
            and all_cache_variants_spill_clean
            and tel.get("scan_truncated") is False
            and tel.get("any_truncated") is not True
            and tel.get("scan_complete") is True
            and tel.get("source_inspection_complete") is not False
            and tel.get("sass_inspection_complete") is True
            and tel.get("variant_linking_complete") is True
            and files_failed_n == 0
            and (files_skipped_n is None or files_skipped_n == 0)
            and (dirs_skipped_n is None or dirs_skipped_n == 0)
            and (src_fail_n is None or src_fail_n == 0)
            and (walk_err_n is None or walk_err_n == 0)
            and (emb_fail_n is None or emb_fail_n == 0)
            and tel.get("cubin_disassembly_incomplete") is not True
        )
        full_complete_branch = bool(
            base_scan_complete
            and cache_status == "ok"
            and (uninsp_cubins_n is None or uninsp_cubins_n == 0)
            and tel.get("spill_evidence_complete") is True
            and tel.get("coverage_complete") is not False
            and (inc_reasons is None or len(inc_reasons) == 0)
        )
        only_uninspected_cubins = bool(
            base_scan_complete
            and cache_status in ("ok", "partial")
            and emb_fail_n == 0
            and tel.get("cubin_disassembly_incomplete") is False
            and tel.get("disassemble_cubin_requested") is False
            and (uninsp_cubins_n is not None and uninsp_cubins_n > 0)
            and inc_reasons is not None
            and inc_reasons == {"uninspected_cubins_not_requested"}
        )
        variant_spill_coverage_ok = bool(full_complete_branch or only_uninspected_cubins)
        cache_scan_incomplete = not variant_spill_coverage_ok

        if bound_kernel_name is not None and c_ks:
            matched_c, _ = _match_by_target(c_ks, lambda k: k.get("kernel_name"), bound_kernel_name)
            # Resolve arch across outer + nested triton_metadata/ptxas_entry so outer-arch-less variants cannot bypass arch filter (kills R9 P0-02!)
            if norm_exp and any(_resolve_cache_variant_arch(k) for k in matched_c):
                matched_c = [
                    k for k in matched_c
                    if (not _resolve_cache_variant_arch(k)) or _norm_arch_exact(str(_resolve_cache_variant_arch(k))) == norm_exp
                ]
            for vk_o in matched_c:
                resolved_a = _resolve_cache_variant_arch(vk_o)
                if resolved_a:
                    observed_arches.append(("inductor_cache", resolved_a))
                vk_hs = _extract_cache_variant_hashes(vk_o)
                observed_cache_hashes.update(vk_hs)
                vk_r = _valid_regs_domain(vk_o.get("compiled_regs"))
                if vk_r is None and isinstance(vk_o.get("ptxas_entry"), dict):
                    vk_r = _valid_regs_domain(vk_o["ptxas_entry"].get("registers", vk_o["ptxas_entry"].get("registers_used")))
                if vk_r is None and isinstance(vk_o.get("triton_metadata"), dict):
                    vk_r = _valid_regs_domain(vk_o["triton_metadata"].get("compiled_regs", vk_o["triton_metadata"].get("n_regs")))
                if vk_r is not None:
                    observed_cache_regs.add(vk_r)
                cache_variants_info.append((_norm_arch_exact(str(resolved_a)) if resolved_a else None, vk_hs, vk_r, _derive_cache_variant_spill_status(vk_o)[0]))
            if len(matched_c) == 1:
                vk = matched_c[0]
                vid_s = _fmt_val_safe(vk.get("variant_id"))
                sa_arch_c = isinstance(vk.get("sass_audit"), dict) and vk["sass_audit"].get("arch_conflict") is True
                if vk.get("compiler_metadata_conflict") is True or vk.get("attachment_ambiguous") is True or sa_arch_c:
                    conflict_srcs.append(
                        f"cache[{vid_s}] (compiler metadata conflict, sass arch_conflict, or ambiguous variant attachment)"
                    )
                else:
                    sp_st, _ = _derive_cache_variant_spill_status(vk)
                    if sp_st == "CONFLICTING":
                        conflict_srcs.append(f"cache[{vid_s}] (internal triton/ptxas spill conflict)")
                    elif sp_st == "SPILL_DETECTED":
                        refuted_srcs.append(f"cache[{vid_s}] (spill detected)")
                    elif sp_st == "CONFIRMED_ZERO_SPILL":
                        if cache_scan_incomplete:
                            notes.append(
                                f"incomplete_cache_scan_cannot_confirm_zero_spill(cache[{vid_s}]; scan telemetry missing or incomplete)"
                            )
                        else:
                            confirmed_srcs.append(f"cache[{vid_s}] (0 compiled spills)")
                    elif sp_st == "UNVERIFIED":
                        notes.append(f"unverified_cache_variant(cache[{vid_s}])")
            elif len(matched_c) > 1:
                if any(
                    vk.get("compiler_metadata_conflict") is True
                    or vk.get("attachment_ambiguous") is True
                    or (isinstance(vk.get("sass_audit"), dict) and vk["sass_audit"].get("arch_conflict") is True)
                    for vk in matched_c
                ):
                    conflict_srcs.append(
                        f"cache[{bound_kernel_name}] (one or more variants flagged metadata/arch conflict or ambiguous attachment)"
                    )
                else:
                    statuses = {_derive_cache_variant_spill_status(vk)[0] for vk in matched_c}
                    if statuses == {"SPILL_DETECTED"}:
                        refuted_srcs.append(f"cache[{bound_kernel_name}] (all {len(matched_c)} variants spilled)")
                    elif statuses == {"CONFIRMED_ZERO_SPILL"}:
                        if cache_scan_incomplete:
                            notes.append(
                                f"incomplete_cache_scan_cannot_confirm_zero_spill(cache[{bound_kernel_name}]; scan telemetry missing or incomplete)"
                            )
                        else:
                            confirmed_srcs.append(f"cache[{bound_kernel_name}] (all {len(matched_c)} variants confirmed 0 spills)")
                    elif "CONFLICTING" in statuses or "SPILL_DETECTED" in statuses:
                        conflict_srcs.append(
                            f"cache[{bound_kernel_name}] ({len(matched_c)} variants include spill/conflict alongside disagreeing or unverified variants)"
                        )
                    else:
                        notes.append(f"ambiguous_cache_variants({len(matched_c)} variants of {bound_kernel_name!r} partially verified)")
        elif bound_kernel_name is None:
            sp_c = cache_rep.get("any_compiled_spill")
            if sp_c is True:
                refuted_srcs.append("cache-level observation (any_compiled_spill=True)")
            elif sp_c is False and full_complete_branch:
                confirmed_srcs.append("cache-level observation (complete spill coverage, 0 spills)")

    if observed_ptxas_hashes and observed_cache_hashes and len(observed_ptxas_hashes | observed_cache_hashes) > 1:
        conflict_srcs.append(
            f"cross-artifact compilation_hash mismatch (ptxas={sorted(observed_ptxas_hashes)!r} vs cache={sorted(observed_cache_hashes)!r})"
        )
    shared_hashes = observed_ptxas_hashes & observed_cache_hashes
    has_unlinked_c_var = any((not vk_hs) or (observed_ptxas_hashes and not (vk_hs & observed_ptxas_hashes)) for _, vk_hs, _, _ in cache_variants_info)
    has_unlinked_p_var = any((not p_hs) or (observed_cache_hashes and not (p_hs & observed_cache_hashes)) for _, p_hs, _, _ in ptxas_variants_info)
    reg_mismatch_msgs: list[str] = []
    if observed_ptxas_regs and observed_cache_regs:
        if (len(matched_p) == 1 and len(matched_c) == 1 and observed_ptxas_regs != observed_cache_regs) or (
            not (observed_ptxas_regs & observed_cache_regs)
        ):
            reg_mismatch_msgs.append(
                f"ptxas={sorted(observed_ptxas_regs)!r} vs cache={sorted(observed_cache_regs)!r}"
            )
        elif shared_hashes:
            for p_a, p_hs, p_r, _ in ptxas_variants_info:
                if p_r is None or not p_hs:
                    continue
                for c_a, c_hs, c_r, _ in cache_variants_info:
                    if c_r is not None and (p_hs & c_hs) and (p_a is None or c_a is None or p_a == c_a) and p_r != c_r:
                        reg_mismatch_msgs.append(f"hash={sorted(p_hs & c_hs)!r}: ptxas={p_r} vs cache={c_r}")
    if shared_hashes:
        _p_zero_sts = ("CONFIRMED_ZERO_SPILL", "OBSERVED_ZERO_SPILL")
        for _, p_hs, _, p_sp_v in ptxas_variants_info:
            if p_sp_v not in ("CONFIRMED_ZERO_SPILL", "OBSERVED_ZERO_SPILL", "SPILL_DETECTED") or not p_hs:
                continue
            for _, c_hs, _, c_sp_v in cache_variants_info:
                if c_sp_v in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED") and (p_hs & c_hs):
                    if (p_sp_v in _p_zero_sts and c_sp_v == "SPILL_DETECTED") or (p_sp_v == "SPILL_DETECTED" and c_sp_v == "CONFIRMED_ZERO_SPILL"):
                        conflict_srcs.append(
                            f"cross-artifact spill contradiction on matching compilation_hash={sorted(p_hs & c_hs)!r} (ptxas={p_sp_v} vs cache={c_sp_v})"
                        )
    if reg_mismatch_msgs:
        conflict_srcs.append(f"cross-artifact compiled register count mismatch ({'; '.join(reg_mismatch_msgs)})")
    if refuted_srcs and notes and ((not shared_hashes) or has_unlinked_c_var or has_unlinked_p_var):
        conflict_srcs.append(
            f"positive spill accompanied by unverified/ambiguous variant without matching compilation_hash ({'; '.join(notes)})"
        )

    return refuted_srcs, confirmed_srcs, conflict_srcs, "; ".join(notes), observed_arches


def _get_raw_ncu_metric(ncu_k: dict[str, Any], key: str) -> Any:
    raw = ncu_k.get("raw_metrics")
    if isinstance(raw, dict) and key in raw and raw[key] is not None:
        return raw[key]
    return ncu_k.get(key)


def _get_exact_ncu_frac(ncu_k: dict[str, Any], key: str, fval: float | None) -> Fraction | None:
    if fval is None:
        return None
    raw = ncu_k.get("raw_metrics")
    if isinstance(raw, dict):
        er = raw.get("exact_rationals")
        if isinstance(er, dict) and isinstance(er.get(key), str):
            try:
                er_fr = Fraction(er[key])
                valid_er = True
                if key in raw:
                    rv_e = raw[key]
                    if rv_e is None or not isinstance(rv_e, (int, float)) or isinstance(rv_e, bool) or not math.isfinite(float(rv_e)):
                        valid_er = False
                    elif float(er_fr) != float(rv_e):
                        valid_er = False
                    elif abs(float(er_fr) - float(fval)) > 4.0 * math.ulp(max(1.0, abs(float(er_fr)), abs(float(fval)))):
                        valid_er = False
                else:
                    disp_tol = _NCU_DISPLAY_ROUND_TOL.get(key, _NCU_AUX_ROUND_TOL.get(key, 0.0015))
                    if (er_fr == 0 and float(fval) > 0.0) or abs(float(er_fr) - float(fval)) > max(disp_tol, 4.0 * math.ulp(max(1.0, abs(float(er_fr)), abs(float(fval))))):
                        valid_er = False
                if valid_er:
                    return er_fr
            except Exception:
                pass
    try:
        return Fraction(str(float(fval)))
    except Exception:
        return None


def _derive_ncu_wall_from_counters(
    c_pct: float | None,
    d_pct: float | None,
    ms_pct: float | None,
    *,
    c_exact: Fraction | None = None,
    d_exact: Fraction | None = None,
    ms_exact: Fraction | None = None,
) -> str | None:
    """Derive heuristic Roofline wall EXCLUSIVELY from validated numeric counters using exact threshold ordering when available (kills R16 P0-08!)."""
    ce = c_exact if c_exact is not None else (Fraction.from_float(float(c_pct)) if c_pct is not None else None)
    de = d_exact if d_exact is not None else (Fraction.from_float(float(d_pct)) if d_pct is not None else None)
    mse = ms_exact if ms_exact is not None else (Fraction.from_float(float(ms_pct)) if ms_pct is not None else None)
    if ce is not None and de is not None:
        if de >= Fraction(60) and de >= ce + Fraction(10):
            return "dram_bandwidth"
        if ce >= Fraction(60) and ce >= de + Fraction(10):
            return "compute"
        if max(ce, de) >= Fraction(60):
            return "balanced_compute_dram"
        if mse is not None and mse >= Fraction(60) and mse >= ce + Fraction(10):
            return "memory_subsystem_non_dram_or_cache"
        return "underutilized_or_stall"
    if ce is not None and mse is not None and mse >= Fraction(60) and mse >= ce + Fraction(10):
        return "memory_subsystem_unspecified_level"
    return None


def _classify_predicted_binding(pred_binding: str | None) -> str:
    """Strict bottleneck taxonomy separating compute, dram, memory_unspecified, cache_l1_l2, smem, launch, serial, unknown."""
    if not pred_binding or not isinstance(pred_binding, str):
        return "none"
    toks = set(re.split(r"[^a-z0-9]+", pred_binding.strip().lower())) - {""}
    if not toks:
        return "none"
    if "l2" in toks or "l1" in toks or "cache" in toks:
        return "cache_l1_l2"
    if "smem" in toks or "shared" in toks:
        return "smem"
    if toks & {"hbm", "dram"}:
        return "dram"
    if "serial" in toks:
        return "serial"
    if "launch" in toks:
        return "launch"
    if toks & {"compute", "mma", "tensor", "alu", "sfu", "exp2"}:
        return "compute"
    if toks & {"bandwidth", "memory"}:
        return "memory_unspecified"
    return "unknown"


def _derive_ncu_dominant_stall(nk: dict[str, Any]) -> str | None:
    """Derive dominant warp stall EXCLUSIVELY from validated untainted numeric stall counters (excluding `selected`; kills R10 P1-08!)."""
    raw_m = nk.get("raw_metrics") if isinstance(nk.get("raw_metrics"), dict) else {}
    tainted_slots = set(nk.get("conflicting_slots") or []) | set(nk.get("invalid_slots") or [])
    for skey, max_v, slot_prefix in (
        ("warp_stalls_pct", 100.0, "stall_pct:"),
        ("warp_stalls_cycles_per_issue", None, "stall_cpi:"),
    ):
        sv = raw_m.get(skey) if isinstance(raw_m.get(skey), dict) and raw_m.get(skey) else nk.get(skey)
        if not isinstance(sv, dict):
            continue
        valid_items: list[tuple[str, float]] = []
        for k_nm, raw_v in sv.items():
            if not isinstance(k_nm, str) or not k_nm.strip():
                continue
            k_clean = k_nm.strip()
            if k_clean.lower() == "selected":
                continue
            if f"{slot_prefix}{k_clean}" in tainted_slots:
                continue
            fv = _finite_float_or_none(raw_v)
            if fv is not None and fv > 0.0 and (max_v is None or fv <= max_v):
                valid_items.append((k_clean, fv))
        if valid_items:
            # Match parse_ncu_csv 1e-12 tie tolerance for deterministic alphabetical tie-breaking (kills R8 P2-04!)
            mx_st = max(v for _, v in valid_items)
            tied_st = sorted(k for k, v in valid_items if abs(v - mx_st) <= 1e-12)
            return tied_st[0]
    return None


def _seq_sort_key(x: Any) -> tuple[int, Any]:
    if isinstance(x, int) and not isinstance(x, bool):
        return (0, x)
    return (1, _fmt_val_safe(x))


def _combine_multi_launch_check(
    per_launch: list[tuple[dict[str, Any], Any]],
    *,
    check_name: str,
    ncu_kname: str | None,
    predicted: Any,
) -> dict[str, Any]:
    """Require EXACT unanimous `(status, evidence_tier, decision_signature)` across all launches (Gate A permutation-invariant!)."""
    if len(per_launch) == 1:
        return per_launch[0][0]

    sigs = {(chk["status"], chk["evidence_tier"], sig) for chk, sig in per_launch}
    seqs = sorted(
        (chk.get("launch_seq") for chk, _ in per_launch if chk.get("launch_seq") is not None),
        key=_seq_sort_key,
    )
    if len(sigs) == 1:
        # Strictly unanimous across all launches: canonicalize BOTH `observed` AND `action` for 100% permutation invariance!
        base = dict(per_launch[0][0])
        uniq_obs = sorted({str(chk.get("observed")) for chk, _ in per_launch if chk.get("observed") is not None})
        if not uniq_obs:
            base["observed"] = None
        elif len(uniq_obs) == 1:
            base["observed"] = uniq_obs[0]
        else:
            base["observed"] = f"unanimous across {len(per_launch)} launches: " + " | ".join(uniq_obs[:4])
        uniq_act = sorted({str(chk.get("action")) for chk, _ in per_launch if chk.get("action") is not None})
        if not uniq_act:
            base["action"] = None
        elif len(uniq_act) == 1:
            base["action"] = uniq_act[0]
        else:
            base["action"] = " | ".join(uniq_act[:4])
        base["n_launches_evaluated"] = len(per_launch)
        base["launch_seqs"] = seqs
        base.pop("launch_seq", None)
        if any("traffic_volume_verified" in chk for chk, _ in per_launch):
            base["traffic_volume_verified"] = all(bool(chk.get("traffic_volume_verified")) for chk, _ in per_launch)
        if "signed_error_pp" in base:
            errs = sorted(float(chk["signed_error_pp"]) for chk, _ in per_launch if chk.get("signed_error_pp") is not None)
            if errs:
                base["signed_error_pp"] = errs[0] if abs(errs[-1] - errs[0]) <= 1e-9 else None
                base["signed_error_pp_range"] = [errs[0], errs[-1]]
        return base

    # Disagreement across launches -> fail closed to UNVERIFIED while preserving check-specific scope/category metadata (kills R9 P2-17!)
    statuses_sorted = sorted({chk["status"] for chk, _ in per_launch})
    obs_sorted = sorted({f"{chk['status']}: {chk.get('observed')}" for chk, _ in per_launch})
    dis_res: dict[str, Any] = {
        "check": check_name,
        "status": "UNVERIFIED",
        "evidence_tier": "MEASURED",
        "matched_kernel": ncu_kname,
        "predicted": predicted,
        "multi_launch_disagreement": True,
        "n_launches_evaluated": len(per_launch),
        "launch_seqs": seqs,
        "per_launch_statuses": statuses_sorted,
        "observed": f"ambiguous multi-launch disagreement across {len(per_launch)} launches ({', '.join(statuses_sorted)}): "
        + " || ".join(obs_sorted[:4]),
        "action": "Multiple launches of this kernel disagree on this check; specify `launch_id`, `launch_seq`, or `report_segment` to isolate one launch.",
    }
    for meta_k in ("prediction_scope", "predicted_category"):
        vals_m = [chk[meta_k] for chk, _ in per_launch if meta_k in chk]
        if vals_m and all(v == vals_m[0] for v in vals_m):
            dis_res[meta_k] = vals_m[0]
    return dis_res


def reconcile_hardware_evidence(
    plan: dict[str, Any] | None = None,
    *,
    ncu_csv: str | Path | dict[str, Any] | None = None,
    sass_dump: str | Path | dict[str, Any] | None = None,
    inductor_cache: str | Path | dict[str, Any] | None = None,
    ptxas_log: str | Path | dict[str, Any] | None = None,
    device: GPU | str | None = None,
    target_kernel_name: str | None = None,
    launch_id: str | int | None = None,
    launch_seq: int | None = None,
    report_segment: int | None = None,
) -> dict[str, Any]:
    """Unified cross-artifact identity-bound reconciliation of Proofline predictions against NCU, SASS, cache, and ptxas."""
    if target_kernel_name is not None:
        if not isinstance(target_kernel_name, str) or not target_kernel_name.strip():
            raise ValueError(f"target_kernel_name must be a non-empty string or None, got {target_kernel_name!r}")
        target_kernel_name = target_kernel_name.strip()
    if launch_id is not None:
        if isinstance(launch_id, bool) or (isinstance(launch_id, str) and not launch_id.strip()) or not isinstance(launch_id, (str, int)):
            raise ValueError(f"launch_id must be a non-empty string or int, got {_fmt_val_safe(launch_id)}")
    if launch_seq is not None:
        if isinstance(launch_seq, bool) or not isinstance(launch_seq, int) or launch_seq < 0:
            raise ValueError(f"launch_seq must be a non-negative int, got {_fmt_val_safe(launch_seq)}")
    if report_segment is not None:
        if isinstance(report_segment, bool) or not isinstance(report_segment, int) or report_segment < 0:
            raise ValueError(f"report_segment must be a non-negative int, got {_fmt_val_safe(report_segment)}")

    dev_obj: GPU | None = None
    device_name_label: str | None = None
    explicit_dev_arch: str | None = None
    plan_dev_arch: str | None = None
    plan_decl_arch: str | None = (
        plan["arch"].strip()
        if (isinstance(plan, dict) and isinstance(plan.get("arch"), str) and plan["arch"].strip())
        else None
    )
    if isinstance(device, str):
        dev_obj, _ = parse_device_spec(device)
        device_name_label = dev_obj.name
        explicit_dev_arch = get_arch_capability(dev_obj).arch
    elif device is not None:
        dev_obj = device
        device_name_label = dev_obj.name
        explicit_dev_arch = get_arch_capability(dev_obj).arch

    if isinstance(plan, dict) and plan.get("device"):
        plan_dev_label = str(plan["device"]).strip()
        if device_name_label is None:
            device_name_label = plan_dev_label
        matched_plan_gpu: GPU | None = None
        for pk_g, g in GPU_PRESETS.items():
            if g.name == plan_dev_label or pk_g.lower() == plan_dev_label.lower():
                matched_plan_gpu = g
                break
        if matched_plan_gpu is not None:
            plan_dev_arch = get_arch_capability(matched_plan_gpu).arch
            if dev_obj is None:
                dev_obj = matched_plan_gpu

    # Independently compare explicit device arch, plan device arch, AND plan declared arch (kills R6 P1-14!)
    arch_anchors = [
        (src_nm, arch_s)
        for src_nm, arch_s in (
            ("explicit_device", explicit_dev_arch),
            ("plan_device", plan_dev_arch),
            ("plan_declared_arch", plan_decl_arch),
        )
        if arch_s is not None
    ]
    distinct_anchor_arches = {_norm_arch_exact(a) for _, a in arch_anchors}
    plan_arch_conflict = len(distinct_anchor_arches) > 1
    arch_conflict_warnings: list[str] = []
    if plan_arch_conflict:
        anchor_desc = ", ".join(f"{src}={a!r}" for src, a in arch_anchors)
        arch_conflict_warnings.append(
            f"Architecture mismatch across plan/device anchors ({anchor_desc}); "
            "blocking cross-architecture plan-to-hardware binding."
        )
    expected_arch: str | None = explicit_dev_arch or plan_decl_arch or plan_dev_arch

    supplied_count = sum(1 for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log) if x is not None)
    ncu_rep = ncu_csv if isinstance(ncu_csv, dict) else (parse_ncu_csv(ncu_csv) if ncu_csv is not None else None)
    sass_rep = sass_dump if isinstance(sass_dump, dict) else (parse_sass_dump(sass_dump, device=dev_obj) if sass_dump is not None else None)
    cache_rep = (
        inductor_cache
        if isinstance(inductor_cache, dict)
        else (inspect_inductor_cache(inductor_cache, device=dev_obj) if inductor_cache is not None else None)
    )
    if isinstance(ptxas_log, dict):
        ptxas_rep = ptxas_log
    elif ptxas_log is not None:
        from .ptx_perf import parse_ptxas_log

        ptxas_rep = parse_ptxas_log(ptxas_log, device=dev_obj)
    else:
        ptxas_rep = None

    # Validate pre-parsed / parsed artifacts deeply BEFORE any selection or tier reporting (Gate E + P2-10!)
    rejection_warnings: list[str] = list(arch_conflict_warnings)
    ncu_valid, ncu_err = _validate_preparsed_ncu(ncu_rep) if ncu_rep is not None else (False, None)
    if ncu_rep is not None and not ncu_valid and ncu_err:
        rejection_warnings.append(f"rejected ncu artifact: {ncu_err}")
    sass_valid, sass_err = _validate_preparsed_sass(sass_rep) if sass_rep is not None else (False, None)
    if sass_rep is not None and not sass_valid and sass_err:
        rejection_warnings.append(f"rejected sass artifact: {sass_err}")
    cache_valid, cache_err = _validate_preparsed_cache(cache_rep) if cache_rep is not None else (False, None)
    if cache_rep is not None and not cache_valid and cache_err:
        rejection_warnings.append(f"rejected inductor_cache artifact: {cache_err}")
    ptxas_valid, ptxas_err = _validate_preparsed_ptxas(ptxas_rep) if ptxas_rep is not None else (False, None)
    if ptxas_rep is not None and not ptxas_valid and ptxas_err:
        rejection_warnings.append(f"rejected ptxas artifact: {ptxas_err}")

    sched_entry, sched_match_status = _resolve_plan_schedule(plan, target_kernel_name)
    ncu_launches, ncu_match_status = _select_ncu_launches(
        ncu_rep,
        ncu_valid,
        target_kernel_name,
        launch_id=launch_id,
        launch_seq=launch_seq,
        report_segment=report_segment,
    )
    sass_k, sass_match_status = _select_sass_kernel(sass_rep, sass_valid, target_kernel_name, expected_arch)

    # UNIFIED CROSS-ARTIFACT IDENTITY BINDING (never fabricates plan target or folds symbol case!)
    plan_target = sched_entry["target"] if sched_entry is not None else None
    if ncu_launches:
        uniq_ncu_names = sorted({str(nk.get("kernel_name") or "") for nk in ncu_launches})
        ncu_kname: str | None = uniq_ncu_names[0] if len(uniq_ncu_names) == 1 else _symbol_stem(uniq_ncu_names[0])
    else:
        ncu_kname = None
    sass_kname = str(sass_k.get("kernel_name") or "") if sass_k is not None else None

    if target_kernel_name is not None:
        plan_to_ncu_bound = bool((not plan_arch_conflict) and plan_target is not None and ncu_kname is not None and _symbols_strictly_match(plan_target, ncu_kname))
        plan_to_sass_bound = bool((not plan_arch_conflict) and plan_target is not None and sass_kname is not None and _symbols_strictly_match(plan_target, sass_kname))
        bound_kernel_for_spill: str | None = target_kernel_name
    else:
        plan_to_ncu_bound = bool(
            (not plan_arch_conflict) and plan_target is not None and ncu_kname is not None and _symbols_strictly_match(plan_target, ncu_kname)
        )
        plan_to_sass_bound = bool(
            (not plan_arch_conflict) and plan_target is not None and sass_kname is not None and _symbols_strictly_match(plan_target, sass_kname)
        )
        bound_kernel_for_spill = plan_target if plan_target is not None else (ncu_kname or sass_kname)

    best = sched_entry["best"] if sched_entry is not None else None
    # Explicit per-check domain-validated independent tri-state predictions (Gate B: NEVER merge or drop explicit False!)
    pred_occ_pct = _valid_pct_domain(best.get("occupancy_pct"), allow_above_100=False) if best else None
    pred_regs = _valid_regs_domain(best.get("est_regs_per_thread")) if best else None
    pred_zero_spills: bool | None = (
        best["predicted_zero_spills"]
        if (best is not None and isinstance(best.get("predicted_zero_spills"), bool))
        else None
    )
    pred_vec_128: bool | None = None
    if best is not None:
        raw_vec_flag = best.get("predicted_gmem_vector_128_plus")
        has_vec_flag = isinstance(raw_vec_flag, bool)
        raw_vec_bytes = best.get("vector_load_bytes")
        has_vec_bytes = False
        vec_from_bytes: bool | None = None
        if raw_vec_bytes is not None:
            if isinstance(raw_vec_bytes, int) and not isinstance(raw_vec_bytes, bool) and raw_vec_bytes > 0:
                has_vec_bytes = True
                vec_from_bytes = bool(raw_vec_bytes >= 16)
            else:
                rejection_warnings.append(
                    f"invalid plan prediction vector_load_bytes={_fmt_val_safe(raw_vec_bytes)} (must be positive int); ignoring width prediction."
                )
        if has_vec_flag and has_vec_bytes:
            if raw_vec_flag != vec_from_bytes:
                rejection_warnings.append(
                    f"contradictory plan predictions: predicted_gmem_vector_128_plus={raw_vec_flag} vs vector_load_bytes={_fmt_val_safe(raw_vec_bytes)}; vectorization verdict withheld."
                )
                pred_vec_128 = None
            else:
                pred_vec_128 = raw_vec_flag
        elif has_vec_flag:
            pred_vec_128 = raw_vec_flag
        elif has_vec_bytes:
            pred_vec_128 = vec_from_bytes
    pred_tma_loads: bool | None = (
        best["predicted_tma_loads"]
        if (best is not None and isinstance(best.get("predicted_tma_loads"), bool))
        else None
    )
    pred_async_gmem_loads: bool | None = (
        best["predicted_async_gmem_loads"]
        if (best is not None and isinstance(best.get("predicted_async_gmem_loads"), bool))
        else None
    )
    pred_gmem_coalesced: bool | None = (
        best["predicted_gmem_coalesced"]
        if (best is not None and isinstance(best.get("predicted_gmem_coalesced"), bool))
        else None
    )
    pred_binding = (
        str(best.get("binding")).strip()
        if (best and isinstance(best.get("binding"), str) and best.get("binding").strip())
        else None
    )
    # Preserve SMEM bank-conflict scope & reject contradictory prediction aliases (kills R9 P1-21!)
    pred_smem_cf_kernel: bool | None = None
    pred_smem_swizzle_only: bool | None = None
    if best is not None:
        raw_sm1 = best.get("predicted_kernel_wide_smem_conflict_free")
        raw_sm2 = best.get("smem_bank_conflict_free")
        has_sm1 = isinstance(raw_sm1, bool)
        has_sm2 = isinstance(raw_sm2, bool)
        if has_sm1 and has_sm2:
            if raw_sm1 != raw_sm2:
                rejection_warnings.append(
                    f"contradictory plan predictions: predicted_kernel_wide_smem_conflict_free={raw_sm1} vs smem_bank_conflict_free={raw_sm2}; SMEM conflict verdict withheld."
                )
                pred_smem_cf_kernel = None
            else:
                pred_smem_cf_kernel = raw_sm1
        elif has_sm1:
            pred_smem_cf_kernel = raw_sm1
        elif has_sm2:
            pred_smem_cf_kernel = raw_sm2
        sba = best.get("smem_bank_audit")
        if isinstance(sba, dict) and isinstance(sba.get("xor_swizzle_conflict_free"), bool):
            pred_smem_swizzle_only = sba["xor_swizzle_conflict_free"]

    checks: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Check 1: Register Spills (variant-bound, tri-state prediction, explicit conflict & cross-artifact arch check!)
    # ------------------------------------------------------------------
    (
        spill_refuted_sources,
        spill_confirmed_sources,
        spill_conflict_sources,
        spill_bind_note,
        spill_observed_arches,
    ) = _select_compiler_spill_variant(
        ptxas_rep,
        ptxas_valid,
        cache_rep,
        cache_valid,
        bound_kernel_for_spill,
        expected_arch,
        ptxas_err=ptxas_err,
        cache_err=cache_err,
    )
    # Cross-artifact architecture conflict check ONLY across artifacts matching `bound_kernel_for_spill` (kills R7 P1-08!)
    observed_compiled_arches: list[tuple[str, str]] = list(spill_observed_arches)
    sass_symbol_matches_spill = bool(
        sass_k is not None
        and (bound_kernel_for_spill is None or (sass_kname is not None and _symbols_strictly_match(bound_kernel_for_spill, sass_kname)))
    )
    if sass_symbol_matches_spill and sass_k is not None:
        sass_has_per_k = bool(sass_valid and isinstance(sass_rep, dict) and any(isinstance(ok.get("arch"), str) and ok.get("arch").strip() for ok in (sass_rep.get("kernels") or []) if isinstance(ok, dict)))
        sass_eff_arch = (
            sass_k["arch"].strip()
            if (isinstance(sass_k.get("arch"), str) and sass_k["arch"].strip())
            else (_resolve_sass_artifact_arch(sass_rep)[0] if (sass_valid and isinstance(sass_rep, dict) and not sass_has_per_k) else None)
        )
        if sass_eff_arch:
            observed_compiled_arches.append(("sass", sass_eff_arch))
    elif sass_match_status.startswith("sass_arch_conflict") and sass_valid and isinstance(sass_rep, dict):
        sass_ks_raw = [k for k in (sass_rep.get("kernels") or []) if isinstance(k, dict)]
        if bound_kernel_for_spill is not None:
            m_ac, _ = _match_by_target(sass_ks_raw, lambda k: k.get("kernel_name"), bound_kernel_for_spill)
            sass_ks_ac = m_ac or sass_ks_raw
        else:
            sass_ks_ac = sass_ks_raw
        for k_ac in sass_ks_ac:
            if isinstance(k_ac.get("arch"), str) and k_ac["arch"].strip():
                observed_compiled_arches.append(("sass", k_ac["arch"].strip()))
            if isinstance(k_ac.get("architectures_observed"), list):
                for a_obs in k_ac["architectures_observed"]:
                    if isinstance(a_obs, str) and a_obs.strip():
                        observed_compiled_arches.append(("sass", a_obs.strip()))
    distinct_art_arches = {_norm_arch_exact(a) for _, a in observed_compiled_arches}
    matched_variant_arch_conflict = bool(
        sass_match_status.startswith("sass_arch_conflict")
        or (sass_k is not None and sass_k.get("arch_conflict") is True)
        or (
            cache_valid
            and isinstance(cache_rep, dict)
            and bound_kernel_for_spill is not None
            and any(
                isinstance(vk_ac, dict)
                and vk_ac.get("kernel_name")
                and _symbols_strictly_match(bound_kernel_for_spill, str(vk_ac["kernel_name"]))
                and isinstance(vk_ac.get("sass_audit"), dict)
                and vk_ac["sass_audit"].get("arch_conflict") is True
                for vk_ac in (cache_rep.get("kernels") or [])
            )
        )
    )
    cross_artifact_arch_conflict = len(distinct_art_arches) > 1 or matched_variant_arch_conflict
    if cross_artifact_arch_conflict:
        art_arch_desc = ", ".join(sorted({f"{src}={a!r}" for src, a in observed_compiled_arches}))
        if matched_variant_arch_conflict and len(distinct_art_arches) <= 1:
            rejection_warnings.append(
                "Matched SASS / Inductor cache variant reports `arch_conflict=True`; blocking cross-artifact binding."
            )
        else:
            rejection_warnings.append(
                f"Cross-artifact architecture conflict ({art_arch_desc}) without matching expected_arch; "
                "pass `device` or `plan['arch']` to select one architecture. Blocking cross-architecture binding."
            )
        plan_to_sass_bound = False

    spill_identity_bound = bool(
        (not plan_arch_conflict)
        and (not cross_artifact_arch_conflict)
        and bound_kernel_for_spill is not None
        and plan_target is not None
        and _symbols_strictly_match(plan_target, bound_kernel_for_spill)
    )
    can_judge_spill = bool(pred_zero_spills is not None and spill_identity_bound)
    spill_pred_label = (
        "0 register spills"
        if (can_judge_spill and pred_zero_spills is True)
        else ("register spills expected" if (can_judge_spill and pred_zero_spills is False) else None)
    )
    local_mem_notes: list[str] = []
    # Attach SASS local-mem observations ONLY when `sass_k` actually binds to `bound_kernel_for_spill`! (Fixes P1-04)
    sass_matches_spill_target = bool(
        (not cross_artifact_arch_conflict)
        and sass_k is not None
        and (bound_kernel_for_spill is None or (sass_kname is not None and _symbols_strictly_match(bound_kernel_for_spill, sass_kname)))
    )
    if sass_matches_spill_target and sass_k is not None:
        cnts_s_sp = sass_k.get("counts") or {}
        stl_n = int(cnts_s_sp.get("stl_local_stores", 0))
        ldl_n = int(cnts_s_sp.get("ldl_local_loads", 0))
        if stl_n > 0 or ldl_n > 0:
            local_mem_notes.append(
                f"SASS[{sass_kname}] observed {_fmt_int_safe(stl_n)} STL / {_fmt_int_safe(ldl_n)} LDL local-mem ops (confirm spill vs local array in ptxas)."
            )

    if cross_artifact_arch_conflict:
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN",
                "conflict_detected": True,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "CROSS-ARTIFACT ARCHITECTURE CONFLICT: "
                + ", ".join(sorted({f"{src}={a!r}" for src, a in observed_compiled_arches})),
                "action": "Compiled artifacts disagree on target architecture; pass explicit `device` or `plan['arch']` before attributing spill verdicts.",
            }
        )
    elif spill_conflict_sources or (spill_refuted_sources and spill_confirmed_sources):
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN",
                "conflict_detected": True,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "CONFLICTING COMPILER EVIDENCE: "
                + "; ".join(
                    spill_conflict_sources
                    + spill_refuted_sources
                    + spill_confirmed_sources
                    + local_mem_notes
                    + ([spill_bind_note] if spill_bind_note else [])
                ),
                "action": "Matched compiler artifacts disagree or contain unverified spill variants; verify build hash and artifact provenance before concluding.",
            }
        )
    elif spill_refuted_sources:
        if can_judge_spill and pred_zero_spills is True:
            sp_status = "REFUTED"
        elif can_judge_spill and pred_zero_spills is False:
            sp_status = "CONFIRMED"
        else:
            sp_status = "WARN"
        checks.append(
            {
                "check": "register_spills",
                "status": sp_status,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "; ".join(spill_refuted_sources + local_mem_notes + ([spill_bind_note] if spill_bind_note else [])),
                "action": "Reduce tile/accumulator footprint or `num_stages` to eliminate local-memory register spilling.",
            }
        )
    elif spill_confirmed_sources and not spill_bind_note:
        if can_judge_spill and pred_zero_spills is True:
            sp_status = "CONFIRMED"
        elif can_judge_spill and pred_zero_spills is False:
            sp_status = "WARN"
        else:
            sp_status = "OBSERVATION_ONLY"
        checks.append(
            {
                "check": "register_spills",
                "status": sp_status,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "; ".join(spill_confirmed_sources + local_mem_notes),
                "action": "Matched compiler artifacts report zero register spills.",
            }
        )
    elif spill_confirmed_sources and spill_bind_note:
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN" if (can_judge_spill and pred_zero_spills is False) else "UNVERIFIED",
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "; ".join(spill_confirmed_sources + [spill_bind_note] + local_mem_notes),
                "action": "Zero-spill evidence is accompanied by unverified/ambiguous variants or an incomplete cache scan; resolve missing variants before confirming zero spills.",
            }
        )
    else:
        obs_sp = "; ".join(local_mem_notes + ([spill_bind_note] if spill_bind_note else [])) or None
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN" if local_mem_notes else "UNVERIFIED",
                "evidence_tier": "COMPILED" if local_mem_notes else "UNAVAILABLE",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": obs_sp,
                "action": "Provide matched `ptxas --verbose` log or Triton compiler metadata JSON for this kernel variant.",
            }
        )

    # ------------------------------------------------------------------
    # Check 2A & 2B: Theoretical Occupancy & Registers/Thread (per-launch unanimous!)
    # ------------------------------------------------------------------
    def _eval_occ_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        theo_occ = _valid_pct_domain(_get_raw_ncu_metric(nk, "theoretical_occupancy_pct"), allow_above_100=False)
        ach_occ = _valid_pct_domain(_get_raw_ncu_metric(nk, "achieved_occupancy_pct"), allow_above_100=False)
        if plan_to_ncu_bound and pred_occ_pct is not None and theo_occ is not None:
            theo_occ_ex = _get_exact_ncu_frac(nk, "theoretical_occupancy_pct", theo_occ)
            pred_occ_ex = Fraction(pred_occ_pct) if (isinstance(pred_occ_pct, int) and not isinstance(pred_occ_pct, bool)) else Fraction(str(float(pred_occ_pct)))
            gap_exact = (theo_occ_ex - pred_occ_ex) if theo_occ_ex is not None else None
            gap_pp = theo_occ - pred_occ_pct
            tol_occ_ex = Fraction(25, 2)
            within_occ = (abs(gap_exact) <= tol_occ_ex) if gap_exact is not None else (abs(gap_pp) <= 12.5)
            below_occ = (gap_exact < -tol_occ_ex) if gap_exact is not None else (gap_pp < -12.5)
            if within_occ:
                st_occ = "CONFIRMED"
                act_occ = "Measured theoretical occupancy matches resource model within +/-12.5 pp."
            elif below_occ:
                st_occ = "REFUTED"
                act_occ = (
                    f"NCU theoretical occupancy ({theo_occ:.1f}%) is {abs(gap_pp):.1f} pp below predicted ({pred_occ_pct:.1f}%); "
                    "check real compiled registers/SMEM allocation."
                )
            else:
                st_occ = "WARN"
                act_occ = f"NCU theoretical occupancy ({theo_occ:.1f}%) exceeds prediction ({pred_occ_pct:.1f}%); static resource estimate was conservative."
            return (
                {
                    "check": "theoretical_occupancy",
                    "status": st_occ,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": f"{pred_occ_pct:.1f}%",
                    "observed": f"theoretical={theo_occ:.1f}%, achieved={ach_occ:.1f}%" if ach_occ is not None else f"theoretical={theo_occ:.1f}%",
                    "signed_error_pp": round(gap_pp, 2),
                    "action": act_occ,
                },
                st_occ,
            )
        if theo_occ is not None or ach_occ is not None:
            obs_parts_o = []
            if theo_occ is not None:
                obs_parts_o.append(f"theoretical={theo_occ:.1f}%")
            if ach_occ is not None:
                obs_parts_o.append(f"achieved={ach_occ:.1f}%")
            if theo_occ is None:
                obs_parts_o.append("(theoretical occupancy counter missing)")
            elif not plan_to_ncu_bound and pred_occ_pct is not None:
                obs_parts_o.append(f"(plan target {plan_target!r} not identity-bound to NCU kernel {ncu_kname!r})")
            st_o = "OBSERVATION_ONLY" if (theo_occ is not None or not plan_to_ncu_bound) else "UNVERIFIED"
            return (
                {
                    "check": "theoretical_occupancy",
                    "status": st_o,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": f"{pred_occ_pct:.1f}%" if (plan_to_ncu_bound and pred_occ_pct is not None) else None,
                    "observed": ", ".join(obs_parts_o),
                    "action": "Bind a matching plan schedule and collect `sm__maximum_warps_per_active_cycle_pct` to judge occupancy.",
                },
                (st_o, theo_occ is not None),
            )
        return (
            {
                "check": "theoretical_occupancy",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "matched_kernel": ncu_kname,
                "launch_seq": nk.get("launch_seq"),
                "predicted": f"{pred_occ_pct:.1f}%" if (plan_to_ncu_bound and pred_occ_pct is not None) else None,
                "observed": None,
                "action": "Collect NCU occupancy counters.",
            },
            "UNVERIFIED",
        )

    def _eval_regs_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        meas_regs_i = _valid_regs_domain(_get_raw_ncu_metric(nk, "registers_per_thread"))
        if plan_to_ncu_bound and pred_regs is not None and meas_regs_i is not None:
            reg_diff = meas_regs_i - pred_regs
            st_r = "CONFIRMED" if abs(reg_diff) <= 16 else ("REFUTED" if reg_diff > 16 else "WARN")
            return (
                {
                    "check": "registers_per_thread",
                    "status": st_r,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": f"~{pred_regs} regs/thread",
                    "observed": f"{meas_regs_i} regs/thread (delta={reg_diff:+d})",
                    "action": (
                        "Compiled register usage exceeds estimate by >16 regs/thread; inspect register-occupancy cliffs."
                        if reg_diff > 16
                        else "Observed register usage aligns with or beats estimate."
                    ),
                },
                st_r,
            )
        st_r = "OBSERVATION_ONLY" if meas_regs_i is not None else "UNVERIFIED"
        return (
            {
                "check": "registers_per_thread",
                "status": st_r,
                "evidence_tier": "MEASURED" if meas_regs_i is not None else "UNAVAILABLE",
                "matched_kernel": ncu_kname,
                "launch_seq": nk.get("launch_seq"),
                "predicted": f"~{pred_regs} regs/thread" if (plan_to_ncu_bound and pred_regs is not None) else None,
                "observed": f"{meas_regs_i} regs/thread" if meas_regs_i is not None else None,
                "action": "Provide an identity-bound schedule and `launch__registers_per_thread` to verify register estimate.",
            },
            st_r,
        )

    if ncu_launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_occ_one(nk) for nk in ncu_launches],
                check_name="theoretical_occupancy",
                ncu_kname=ncu_kname,
                predicted=f"{pred_occ_pct:.1f}%" if (plan_to_ncu_bound and pred_occ_pct is not None) else None,
            )
        )
        checks.append(
            _combine_multi_launch_check(
                [_eval_regs_one(nk) for nk in ncu_launches],
                check_name="registers_per_thread",
                ncu_kname=ncu_kname,
                predicted=f"~{pred_regs} regs/thread" if (plan_to_ncu_bound and pred_regs is not None) else None,
            )
        )
    else:
        checks.append(
            {
                "check": "theoretical_occupancy",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": f"{pred_occ_pct:.1f}%" if (plan_to_ncu_bound and pred_occ_pct is not None) else None,
                "observed": f"unmatched ({ncu_match_status})",
                "action": "Provide matched single-launch NCU CSV or specify `target_kernel_name` / `launch_id` / `launch_seq` / `report_segment`.",
            }
        )
        checks.append(
            {
                "check": "registers_per_thread",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": f"~{pred_regs} regs/thread" if (plan_to_ncu_bound and pred_regs is not None) else None,
                "observed": f"unmatched ({ncu_match_status})",
                "action": "Provide matched NCU CSV with `launch__registers_per_thread`.",
            }
        )

    # ------------------------------------------------------------------
    # Check 3A: Independent SASS Global Load Vectorization, Async GMEM Loads, & TMA Loads (Gate B + C!)
    # ------------------------------------------------------------------
    def _exact_pct_display(num: int, den: int) -> float:
        return float(Fraction(100 * num, den))

    can_judge_sass_vec = bool(plan_to_sass_bound and pred_vec_128 is not None)
    vec_pred_label = (
        ">=50% LDG >=128b vectorized"
        if (can_judge_sass_vec and pred_vec_128 is True)
        else ("<50% LDG >=128b vectorized" if (can_judge_sass_vec and pred_vec_128 is False) else None)
    )
    if sass_k is not None:
        cnts_s = sass_k["counts"]
        # Strict tri-state presence: None means UNKNOWN (NEVER defaulted to 0 for absence confirmation, denominators, or branch switching! Kills R6 P0-01 & P0-06)
        ldg_tot_opt: int | None = int(cnts_s["ldg_total"]) if "ldg_total" in cnts_s else None
        ldgsts_tot_opt: int | None = int(cnts_s["ldgsts_async"]) if "ldgsts_async" in cnts_s else None
        tma_ld_opt: int | None = int(cnts_s["tma_loads"]) if "tma_loads" in cnts_s else None
        unk_op_opt: int | None = int(cnts_s["unknown_opcode_count"]) if "unknown_opcode_count" in cnts_s else None
        rej_all_opt: int | None = int(cnts_s["rejected_statements"]) if "rejected_statements" in cnts_s else None
        rej_unclass_opt: int | None = (
            int(cnts_s["rejected_unclassified_statements"]) if "rejected_unclassified_statements" in cnts_s else None
        )
        rej_ldg_opt: int | None = int(cnts_s["rejected_ldg_statements"]) if "rejected_ldg_statements" in cnts_s else None
        rej_ldgsts_opt: int | None = (
            int(cnts_s["rejected_ldgsts_statements"]) if "rejected_ldgsts_statements" in cnts_s else None
        )
        rej_tma_ld_opt: int | None = (
            int(cnts_s["rejected_tma_load_statements"]) if "rejected_tma_load_statements" in cnts_s else None
        )

        # Full SASS conservation (`C = A + U + R`, `R = R_typed + R_other_known + R_unaccounted`):
        # NEVER assume unaccounted candidate balance or unaccounted rejection balance is zero (kills R12 P0-01 & P0-02!)
        sass_cov_truncated = bool(
            sass_k.get("instruction_coverage_truncated") is True
            or (isinstance(sass_rep, dict) and sass_rep.get("instruction_coverage_truncated") is True)
        )
        cand_s_opt: int | None = int(cnts_s["candidate_statements"]) if "candidate_statements" in cnts_s else None
        tot_inst_s_opt: int | None = int(cnts_s["total_instructions"]) if "total_instructions" in cnts_s else None
        tma_parts_s = sum(
            int(cnts_s[k_tp]) for k_tp in ("tma_loads", "tma_stores", "tma_copies") if k_tp in cnts_s
        )
        tma_excl_s = max(int(cnts_s["tma_data_ops"]) if "tma_data_ops" in cnts_s else 0, tma_parts_s)
        excl_total_s = sum(int(cnts_s[f]) for f in _SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS if f in cnts_s) + tma_excl_s
        rej_accounted_s = sum(int(cnts_s[f]) for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS if f in cnts_s)

        # Conservative upper bound on total rejected statements `R_ub` and unaccounted candidate balance when `total_instructions` is absent (kills R12-R13 & R15 P0-05!)
        unk_known = unk_op_opt if unk_op_opt is not None else 0
        unverified_cand_balance = (
            max(0, cand_s_opt - excl_total_s - unk_known - max(rej_all_opt or 0, rej_accounted_s))
            if (cand_s_opt is not None and tot_inst_s_opt is None)
            else 0
        )
        rej_total_ub: int | None = None
        if rej_all_opt is not None:
            rej_total_ub = rej_all_opt + unverified_cand_balance
        elif cand_s_opt is not None:
            acc_known = tot_inst_s_opt if tot_inst_s_opt is not None else excl_total_s
            rej_total_ub = max(rej_accounted_s, cand_s_opt - acc_known - unk_known)

        unaccounted_rej: int | None = (
            max(0, rej_total_ub - rej_accounted_s) if rej_total_ub is not None else None
        )

        # Conservative rejected upper bounds preserving ALL known class-specific rejected statements plus unaccounted balance (kills R13 P0-01!)
        if rej_total_ub == 0:
            rej_ldg_eff: int | None = 0
            rej_ldgsts_eff: int | None = 0
        elif rej_total_ub is not None and unaccounted_rej is not None:
            if rej_ldg_opt is not None and rej_unclass_opt is not None:
                rej_ldg_eff = rej_ldg_opt + rej_unclass_opt + unaccounted_rej
            elif rej_ldg_opt is not None:
                # `rejected_unclassified_statements` absent: NEVER drop known `rej_ldg_opt`; all `unaccounted_rej` may also be unclassified/LDG!
                rej_ldg_eff = rej_ldg_opt + unaccounted_rej
            else:
                rej_ldg_eff = rej_total_ub
            if rej_ldgsts_opt is not None and rej_unclass_opt is not None:
                rej_ldgsts_eff = rej_ldgsts_opt + rej_unclass_opt + unaccounted_rej
            elif rej_ldgsts_opt is not None:
                rej_ldgsts_eff = rej_ldgsts_opt + unaccounted_rej
            else:
                rej_ldgsts_eff = rej_total_ub
        else:
            rej_ldg_eff = None
            rej_ldgsts_eff = None

        sass_quarantined_n = (
            int(sass_rep["quarantined_unnamed_statements"])
            if (isinstance(sass_rep, dict) and _strict_nonneg_int(sass_rep.get("quarantined_unnamed_statements")) is not None)
            else 0
        )
        sass_anon_extra = 0
        if isinstance(sass_rep, dict) and isinstance(sass_rep.get("kernels"), list):
            sum_k_unk = sum(int((k_it.get("counts") or {}).get("unknown_opcode_count") or 0) for k_it in sass_rep["kernels"] if isinstance(k_it, dict))
            sum_k_rej = sum(int((k_it.get("counts") or {}).get("rejected_statements") or 0) for k_it in sass_rep["kernels"] if isinstance(k_it, dict))
            agg_unk_r = _strict_nonneg_int(sass_rep.get("aggregate_unknown_opcode_count"))
            agg_rej_r = _strict_nonneg_int(sass_rep.get("aggregate_rejected_statements"))
            sass_anon_extra = (
                (max(0, agg_unk_r - sum_k_unk) if agg_unk_r is not None else 0)
                + (max(0, agg_rej_r - sum_k_rej) if agg_rej_r is not None else 0)
            )
        sass_unattributed_n = max(sass_quarantined_n, sass_anon_extra)
        # Explicit zero-rejection proofs required for absence claims (blocked by truncation, quarantined unnamed code, unknown balance `None`, OR any `R_unaccounted > 0`; kills R12 P0-01/02, R13 P0-02 & R16 P1-08!)
        zero_async_rej_proven = bool(
            (not sass_cov_truncated)
            and (sass_unattributed_n == 0)
            and (unaccounted_rej == 0)
            and (
                rej_total_ub == 0
                or (rej_unclass_opt == 0 and rej_ldgsts_opt == 0 and rej_tma_ld_opt == 0)
            )
        )
        zero_tma_rej_proven = bool(
            (not sass_cov_truncated)
            and (sass_unattributed_n == 0)
            and (unaccounted_rej == 0)
            and (
                rej_total_ub == 0
                or (rej_unclass_opt == 0 and rej_tma_ld_opt == 0)
            )
        )

        ldg_vec = int(cnts_s.get("ldg_128b", 0)) + int(cnts_s.get("ldg_256b", 0))
        ldg_64 = int(cnts_s.get("ldg_64b", 0))
        ldg_32 = int(cnts_s.get("ldg_32b_or_smaller", 0))
        ldg_unk = int(cnts_s.get("ldg_unknown_width", 0))
        # Include `unknown_opcode_count` AND unattributed quarantined/anonymous SASS statements in conservative vectorization intervals! (kills R10 P0-05 & R18 P0-05!)
        ldg_tot_eff = (
            (ldg_tot_opt + rej_ldg_eff + unk_op_opt + sass_unattributed_n)
            if (ldg_tot_opt is not None and rej_ldg_eff is not None and unk_op_opt is not None)
            else 0
        )
        ldg_unclassified = max(0, ldg_tot_opt - (ldg_vec + ldg_64 + ldg_32 + ldg_unk)) if ldg_tot_opt is not None else 0
        ldg_unk_eff = (
            ldg_unk
            + ldg_unclassified
            + (rej_ldg_eff if rej_ldg_eff is not None else 0)
            + (unk_op_opt if unk_op_opt is not None else 0)
            + sass_unattributed_n
        )

        ldgsts_128 = int(cnts_s.get("ldgsts_128b", 0))
        ldgsts_64 = int(cnts_s.get("ldgsts_64b", 0))
        ldgsts_32 = int(cnts_s.get("ldgsts_32b", 0))
        ldgsts_unk = int(cnts_s.get("ldgsts_unknown_width", 0))
        ldgsts_tot_eff = (
            (ldgsts_tot_opt + rej_ldgsts_eff + unk_op_opt + sass_unattributed_n)
            if (ldgsts_tot_opt is not None and rej_ldgsts_eff is not None and unk_op_opt is not None)
            else 0
        )
        ldgsts_unclassified = (
            max(0, ldgsts_tot_opt - (ldgsts_128 + ldgsts_64 + ldgsts_32 + ldgsts_unk)) if ldgsts_tot_opt is not None else 0
        )
        ldgsts_unk_eff = (
            ldgsts_unk
            + ldgsts_unclassified
            + (rej_ldgsts_eff if rej_ldgsts_eff is not None else 0)
            + (unk_op_opt if unk_op_opt is not None else 0)
            + sass_unattributed_n
        )

        recog_note = ""
        recog_v = _valid_pct_domain(sass_k.get("instruction_recognition_pct"), allow_above_100=False)
        if recog_v is not None and recog_v < 95.0:
            recog_note = f" [warning: SASS instruction recognition={recog_v:.1f}%]"

        if sass_cov_truncated:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "UNVERIFIED",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": f"SASS disassembly truncated by unclosed /* block comment (missing instruction count unbounded -> conservative range [0.0%, 100.0%]){recog_note}",
                    "action": "Supply complete non-truncated SASS disassembly before certifying vectorization ratio.",
                }
            )
        elif ldg_tot_opt is None or rej_ldg_eff is None or unk_op_opt is None:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "UNVERIFIED",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": (
                        f"missing `ldg_total`, `unknown_opcode_count`, or rejected-statement coverage counts in matched SASS kernel "
                        f"(cannot bound vectorization denominator or confirm 0 sync LDG){recog_note}"
                    ),
                    "action": "Provide complete SASS instruction counts including `ldg_total`, `unknown_opcode_count`, and `rejected_statements`/`rejected_unclassified_statements`.",
                }
            )
        elif ldg_tot_eff > 0:
            # Exact integer threshold comparisons + bounded formatting (immune to float overflow & 10**5000 int-str limit!)
            ge_50_min = (2 * ldg_vec) >= ldg_tot_eff
            lt_50_max = (2 * (ldg_vec + ldg_unk_eff)) < ldg_tot_eff
            p_min = _exact_pct_display(ldg_vec, ldg_tot_eff)
            p_max = _exact_pct_display(ldg_vec + ldg_unk_eff, ldg_tot_eff)
            s_vec, s_unk, s_tot = _fmt_int_safe(ldg_vec), _fmt_int_safe(ldg_unk_eff), _fmt_int_safe(ldg_tot_eff)
            if ldg_unk_eff == ldg_tot_eff:
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": "UNVERIFIED",
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"all {s_tot} synchronous LDG / unclassified-rejected statement(s) have unknown transfer width (conservative range 0.0%..100.0%){recog_note}",
                        "action": "Inspect raw SASS LDG modifiers/syntax to resolve transfer width.",
                    }
                )
            elif ge_50_min:
                st_v = (
                    ("CONFIRMED" if pred_vec_128 is True else "REFUTED")
                    if can_judge_sass_vec
                    else "OBSERVATION_ONLY"
                )
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": st_v,
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"SASS LDG>=128b conservative range [{p_min:.1f}%, {p_max:.1f}%] ({s_vec} >=128b, {s_unk} unknown/rejected / {s_tot} LDG){recog_note}",
                        "action": "Compiled SASS emits >=50% vectorized >=128-bit synchronous global loads.",
                    }
                )
            elif lt_50_max:
                st_v = (
                    ("REFUTED" if pred_vec_128 is True else "CONFIRMED")
                    if can_judge_sass_vec
                    else "WARN"
                )
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": st_v,
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"SASS LDG>=128b conservative range [{p_min:.1f}%, {p_max:.1f}%] ({s_vec} >=128b, {s_unk} unknown/rejected / {s_tot} LDG){recog_note}",
                        "action": "Majority of synchronous global loads are <128b; verify 16B alignment and contiguous inner dimension.",
                    }
                )
            else:
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": "UNVERIFIED",
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"SASS LDG>=128b conservative range [{p_min:.1f}%, {p_max:.1f}%] spans 50% threshold ({s_vec} >=128b, {s_unk} unknown/rejected / {s_tot} LDG){recog_note}",
                        "action": "Too many unknown-width or rejected LDG/unclassified statements to resolve the 50% vectorization threshold.",
                    }
                )
        elif ldgsts_tot_opt is not None and rej_ldgsts_eff is not None and ldgsts_tot_eff > 0:
            # STRICTLY judges `pred_vec_128` ONLY (and only entered when `ldg_total == 0` AND `rej_ldg_eff == 0`!)
            a_ge_50_min = (2 * ldgsts_128) >= ldgsts_tot_eff
            a_lt_50_max = (2 * (ldgsts_128 + ldgsts_unk_eff)) < ldgsts_tot_eff
            a_min = _exact_pct_display(ldgsts_128, ldgsts_tot_eff)
            a_max = _exact_pct_display(ldgsts_128 + ldgsts_unk_eff, ldgsts_tot_eff)
            a_pred_lbl = (
                ">=50% 128b async LDGSTS"
                if (can_judge_sass_vec and pred_vec_128 is True)
                else ("<50% 128b async LDGSTS" if (can_judge_sass_vec and pred_vec_128 is False) else None)
            )
            if a_ge_50_min:
                st_a = ("CONFIRMED" if pred_vec_128 is True else "REFUTED") if can_judge_sass_vec else "OBSERVATION_ONLY"
                act_a = "Compiled SASS emits >=50% 128-bit asynchronous LDGSTS global-to-shared copies."
            elif a_lt_50_max:
                st_a = ("REFUTED" if pred_vec_128 is True else "CONFIRMED") if can_judge_sass_vec else "WARN"
                act_a = "Observed sub-128-bit asynchronous LDGSTS copies (e.g. 4B/8B); does not establish 16B per-thread vector width."
            else:
                st_a = "UNVERIFIED"
                act_a = "Asynchronous LDGSTS width range spans 50% threshold (unknown or rejected LDGSTS widths present)."
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": st_a,
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": a_pred_lbl,
                    "observed": (
                        f"0 sync LDG; LDGSTS>=128b range [{a_min:.1f}%, {a_max:.1f}%] "
                        f"(128b={_fmt_int_safe(ldgsts_128)}, 64b={_fmt_int_safe(ldgsts_64)}, 32b={_fmt_int_safe(ldgsts_32)}, unknown/rejected={_fmt_int_safe(ldgsts_unk_eff)}){recog_note}"
                    ),
                    "action": act_a,
                }
            )
        elif ldgsts_tot_opt == 0 and rej_ldgsts_eff == 0 and unk_op_opt == 0 and sass_unattributed_n == 0 and tma_ld_opt is not None and tma_ld_opt > 0:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "OBSERVATION_ONLY",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": f"0 sync LDG / 0 LDGSTS; uses {_fmt_int_safe(tma_ld_opt)} TMA bulk tensor load(s) (`UTMALDG`; descriptor transfer, distinct from per-thread 128b LDG){recog_note}",
                    "action": "Global loads lowered to hardware TMA bulk tensor transfers (`UTMALDG`); per-thread LDG width is not applicable.",
                }
            )
        else:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "UNVERIFIED",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": f"no synchronous LDG, async LDGSTS, or TMA global load instructions observed (or required counts missing) in matched SASS kernel{recog_note}",
                    "action": "Verify target kernel performs global reads and complete SASS counts are supplied.",
                }
            )

        # Independent Check 3A-async: Async global memory loads (`LDGSTS` or `UTMALDG`) — strict absence proof (kills R6 P0-01!)
        if pred_async_gmem_loads is not None:
            can_j_async = bool(plan_to_sass_bound)
            async_pred_lbl = "async global loads (LDGSTS or UTMALDG)" if pred_async_gmem_loads else "no async global loads"
            has_pos_async = bool((ldgsts_tot_opt is not None and ldgsts_tot_opt > 0) or (tma_ld_opt is not None and tma_ld_opt > 0))
            can_confirm_no_async = bool(
                ldgsts_tot_opt == 0
                and tma_ld_opt == 0
                and unk_op_opt == 0
                and zero_async_rej_proven
            )
            if has_pos_async:
                st_as = (
                    ("CONFIRMED" if pred_async_gmem_loads is True else "REFUTED")
                    if can_j_async
                    else "OBSERVATION_ONLY"
                )
            elif can_confirm_no_async:
                st_as = (
                    ("REFUTED" if pred_async_gmem_loads is True else "CONFIRMED")
                    if can_j_async
                    else "OBSERVATION_ONLY"
                )
            else:
                st_as = "UNVERIFIED"
            s_ls = _fmt_int_safe(ldgsts_tot_opt) if ldgsts_tot_opt is not None else "missing"
            s_tm = _fmt_int_safe(tma_ld_opt) if tma_ld_opt is not None else "missing"
            s_uk = _fmt_int_safe(unk_op_opt) if unk_op_opt is not None else "missing"
            s_ra = (
                _fmt_int_safe(rej_ldgsts_opt + rej_tma_ld_opt)
                if (rej_ldgsts_opt is not None and rej_tma_ld_opt is not None)
                else ("0" if rej_all_opt == 0 else "missing")
            )
            s_ru = (
                _fmt_int_safe(rej_unclass_opt)
                if rej_unclass_opt is not None
                else ("0" if rej_all_opt == 0 else "missing")
            )
            checks.append(
                {
                    "check": "sass_async_gmem_loads",
                    "status": st_as,
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": async_pred_lbl if can_j_async else None,
                    "observed": (
                        f"LDGSTS={s_ls}, UTMALDG={s_tm}, rejected_async={s_ra}, "
                        f"rejected_unclassified={s_ru}, unknown_opcodes={s_uk}{recog_note}"
                    ),
                    "action": "Async global-to-shared transfer check evaluated independently; absence confirmation requires explicit 0 counts and explicit 0 rejected/unknown statements.",
                }
            )

        # Independent Check 3A-tma: Hardware TMA bulk tensor loads (`UTMALDG` ONLY — strict absence proof! Kills R6 P0-01)
        if pred_tma_loads is not None:
            can_j_tma = bool(plan_to_sass_bound)
            tma_pred_lbl = "TMA bulk global loads (UTMALDG)" if pred_tma_loads else "no TMA bulk global loads"
            can_confirm_no_tma = bool(
                tma_ld_opt == 0
                and unk_op_opt == 0
                and zero_tma_rej_proven
            )
            if tma_ld_opt is not None and tma_ld_opt > 0:
                st_tm = (
                    ("CONFIRMED" if pred_tma_loads is True else "REFUTED")
                    if can_j_tma
                    else "OBSERVATION_ONLY"
                )
            elif can_confirm_no_tma:
                st_tm = (
                    ("REFUTED" if pred_tma_loads is True else "CONFIRMED")
                    if can_j_tma
                    else "OBSERVATION_ONLY"
                )
            else:
                st_tm = "UNVERIFIED"
            s_ls = _fmt_int_safe(ldgsts_tot_opt) if ldgsts_tot_opt is not None else "missing"
            s_tm = _fmt_int_safe(tma_ld_opt) if tma_ld_opt is not None else "missing"
            s_uk = _fmt_int_safe(unk_op_opt) if unk_op_opt is not None else "missing"
            s_rt = (
                _fmt_int_safe(rej_tma_ld_opt)
                if rej_tma_ld_opt is not None
                else ("0" if rej_all_opt == 0 else "missing")
            )
            s_ru = (
                _fmt_int_safe(rej_unclass_opt)
                if rej_unclass_opt is not None
                else ("0" if rej_all_opt == 0 else "missing")
            )
            checks.append(
                {
                    "check": "sass_tma_loads",
                    "status": st_tm,
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": tma_pred_lbl if can_j_tma else None,
                    "observed": (
                        f"UTMALDG={s_tm} (LDGSTS={s_ls} does not satisfy TMA), rejected_tma={s_rt}, "
                        f"rejected_unclassified={s_ru}, unknown_opcodes={s_uk}{recog_note}"
                    ),
                    "action": "TMA load prediction verified strictly against `UTMALDG`; absence confirmation requires explicit 0 counts and explicit 0 rejected/unknown statements.",
                }
            )
    else:
        checks.append(
            {
                "check": "sass_gmem_vectorization",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": vec_pred_label,
                "observed": f"unmatched ({sass_match_status})",
                "action": "Provide matched SASS disassembly for compiled vectorization audit.",
            }
        )
        if pred_async_gmem_loads is not None:
            checks.append(
                {
                    "check": "sass_async_gmem_loads",
                    "status": "UNVERIFIED",
                    "evidence_tier": "UNAVAILABLE",
                    "predicted": ("async global loads (LDGSTS or UTMALDG)" if pred_async_gmem_loads else "no async global loads") if plan_to_sass_bound else None,
                    "observed": f"unmatched ({sass_match_status})",
                    "action": "Provide matched SASS disassembly to verify async global load instructions.",
                }
            )
        if pred_tma_loads is not None:
            checks.append(
                {
                    "check": "sass_tma_loads",
                    "status": "UNVERIFIED",
                    "evidence_tier": "UNAVAILABLE",
                    "predicted": ("TMA bulk global loads (UTMALDG)" if pred_tma_loads else "no TMA bulk global loads") if plan_to_sass_bound else None,
                    "observed": f"unmatched ({sass_match_status})",
                    "action": "Provide matched SASS disassembly to verify TMA `UTMALDG` instructions.",
                }
            )

    # ------------------------------------------------------------------
    # Check 3B: NCU Global Memory Coalescing (tri-state coalescing prediction + zero-load guard + per-launch unanimity!)
    # ------------------------------------------------------------------
    can_judge_ncu_coal = bool(plan_to_ncu_bound and pred_gmem_coalesced is not None)
    coal_pred_label = (
        ">=75% global load sector byte efficiency"
        if (can_judge_ncu_coal and pred_gmem_coalesced is True)
        else ("<75% global load sector byte efficiency (uncoalesced)" if (can_judge_ncu_coal and pred_gmem_coalesced is False) else None)
    )

    def _eval_coal_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        eff_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "gmem_load_efficiency_pct"), allow_above_100=False)
        ld_reqs = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "gmem_load_requests"))
        ld_secs = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "gmem_load_sectors"))
        sec_req = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "gmem_load_sectors_per_req"))
        if ld_secs is not None and ld_reqs is not None and ld_reqs > 0.0:
            recomp_spr, _ = _safe_sectors_per_req(ld_secs, ld_reqs)
            sec_req = recomp_spr
        from_scaled = (_get_raw_ncu_metric(nk, "gmem_load_sectors_per_req_from_scaled_units") is True)
        cslots = set(nk.get("conflicting_slots") or [])
        islots = set(nk.get("invalid_slots") or [])
        coal_tainted = sorted((cslots | islots) & {"gmem_load_requests", "gmem_load_sectors", "gmem_load_efficiency_pct", "gmem_load_sectors_per_req"})
        if coal_tainted:
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": "UNVERIFIED",
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "observed": f"conflicting/invalid NCU global-load counters ({', '.join(coal_tainted)}); coalescing verdict blocked",
                    "action": "Resolve duplicate/corrupt NCU global-load counter entries or units before concluding coalescing status.",
                },
                ("conflict", tuple(coal_tainted)),
            )
        if (
            (ld_reqs is not None and ld_reqs == 0.0)
            or (ld_secs is not None and ld_secs == 0.0)
            or (sec_req is not None and sec_req == 0.0)
        ):
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": "OBSERVATION_ONLY",
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "observed": (
                        f"0 global load traffic observed (requests/sectors or sectors/req == 0; gmem_load_efficiency={eff_pct:.2f}% is vacuous on 0 traffic)"
                        if eff_pct is not None
                        else "0 global load requests/sectors/ratio observed"
                    ),
                    "action": "Zero dynamic global load requests/sectors (or 0 sectors/req) observed; coalescing access pattern cannot be confirmed or refuted without positive global load traffic.",
                },
                ("zero_reqs", "OBSERVATION_ONLY"),
            )
        if eff_pct is not None:
            traffic_pos_proven = bool(
                (ld_reqs is not None and ld_reqs > 0.0 and ld_secs is not None and ld_secs > 0.0)
                or (sec_req is not None and sec_req > 0.0)
            )
            eff_fr = _get_exact_ncu_frac(nk, "gmem_load_efficiency_pct", eff_pct)
            bad_eff = (eff_fr < Fraction(75)) if eff_fr is not None else (eff_pct < 75.0)
            if can_judge_ncu_coal and traffic_pos_proven:
                if pred_gmem_coalesced is True:
                    st_c = "REFUTED" if bad_eff else "CONFIRMED"
                else:
                    st_c = "CONFIRMED" if bad_eff else "REFUTED"
            elif can_judge_ncu_coal:
                # Without positive traffic proof (`requests`/`sectors` > 0), NEVER emit deterministic CONFIRMED or REFUTED! (kills R14 P0-04!)
                pred_mismatch = (pred_gmem_coalesced is True and bad_eff) or (pred_gmem_coalesced is False and not bad_eff)
                st_c = "WARN" if pred_mismatch else "OBSERVATION_ONLY"
            else:
                st_c = "WARN" if bad_eff else "OBSERVATION_ONLY"
            vol_note = (
                f" ({sec_req:.2f} sectors/req)"
                if sec_req is not None
                else (" (positive load traffic verified)" if traffic_pos_proven else " (traffic volume counters absent; zero-traffic vacuity not independently excluded)")
            )
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": st_c,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "traffic_volume_verified": traffic_pos_proven,
                    "observed": f"NCU global load efficiency={eff_pct:.2f}%{vol_note}",
                    "action": (
                        "Global load sector utilization is below 75% (collect positive request/sector counters if absent to confirm dynamic traffic)."
                        if bad_eff
                        else (
                            "Measured sector byte utilization indicates coalesced global loads (>=75%)."
                            if traffic_pos_proven
                            else "Measured sector byte utilization is >=75%, but traffic volume counters are absent; collect positive GMEM load requests/sectors before confirming or refuting coalescing."
                        )
                    ),
                },
                ("eff", st_c, traffic_pos_proven),
            )
        if sec_req is not None:
            high_sec = sec_req > 32.0
            scaled_note = "; computed from SI-scaled display counters" if from_scaled else ""
            st_c = "WARN" if high_sec else "OBSERVATION_ONLY"
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": st_c,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "observed": f"NCU {sec_req:.2f} sectors/req (coalesced aligned 32b=4, 64b=8, 128b=16, 256b=32{scaled_note})",
                    "action": (
                        "Observed >32 sectors/request (may indicate strided loads, unaligned 256-bit crossing, or SI-scaled rounding); verify with `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct`."
                        if high_sec
                        else "Collect `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` for width-invariant coalescing verification."
                    ),
                },
                ("sec_req", st_c, from_scaled),
            )
        return (
            {
                "check": "ncu_gmem_coalescing",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "matched_kernel": ncu_kname,
                "launch_seq": nk.get("launch_seq"),
                "predicted": coal_pred_label,
                "observed": None,
                "action": "Collect `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` in NCU.",
            },
            ("none", "UNVERIFIED"),
        )

    if ncu_launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_coal_one(nk) for nk in ncu_launches],
                check_name="ncu_gmem_coalescing",
                ncu_kname=ncu_kname,
                predicted=coal_pred_label,
            )
        )
    else:
        checks.append(
            {
                "check": "ncu_gmem_coalescing",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": coal_pred_label,
                "observed": f"unmatched ({ncu_match_status})",
                "action": "Provide matched NCU CSV with global load efficiency counters.",
            }
        )

    # ------------------------------------------------------------------
    # Check 4: SMEM Bank Conflicts (DYNAMIC NCU traffic proof ONLY + explicit kernel-wide vs tile-swizzle scope!)
    # ------------------------------------------------------------------
    can_judge_smem_kernel = bool(plan_to_ncu_bound and pred_smem_cf_kernel is not None)
    has_swizzle_diag_only = bool(plan_to_ncu_bound and pred_smem_cf_kernel is None and pred_smem_swizzle_only is not None)
    smem_pred_label = (
        "0 kernel-wide bank conflicts"
        if (can_judge_smem_kernel and pred_smem_cf_kernel is True)
        else (
            "kernel-wide conflicts possible"
            if (can_judge_smem_kernel and pred_smem_cf_kernel is False)
            else (
                ("tile-swizzle conflict-free (diagnostic scope only)" if pred_smem_swizzle_only is True else "tile-swizzle conflicts possible (diagnostic scope only)")
                if has_swizzle_diag_only
                else None
            )
        )
    )
    sass_static_smem_ops = 0
    if sass_k is not None and ncu_kname is not None and sass_kname is not None and _symbols_strictly_match(ncu_kname, sass_kname):
        sc_cnt = sass_k["counts"]
        sass_static_smem_ops = int(sc_cnt.get("lds_shared", 0)) + int(sc_cnt.get("sts_shared", 0)) + int(sc_cnt.get("ldsm_stsm", 0))

    def _eval_smem_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        bc_ld = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "smem_bank_conflicts_ld"))
        bc_st = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "smem_bank_conflicts_st"))
        bc_tot = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "smem_bank_conflicts_total"))
        explicit_bc_cov = nk.get("bank_conflicts_coverage")
        both_valid = (bc_ld is not None and bc_st is not None and explicit_bc_cov != "none")
        derived_bc_cov = (
            "none"
            if explicit_bc_cov == "none"
            else ("complete" if both_valid else ("partial_ld_only" if bc_ld is not None else ("partial_st_only" if bc_st is not None else ("total_only" if bc_tot is not None else "none"))))
        )
        any_pos = (
            (bc_ld is not None and bc_ld > 0.0)
            or (bc_st is not None and bc_st > 0.0)
            or (bc_tot is not None and bc_tot > 0.0)
        )

        cslots = set(nk.get("conflicting_slots") or [])
        islots = set(nk.get("invalid_slots") or [])
        smem_tainted = sorted(
            (cslots | islots)
            & {
                "smem_bank_conflicts_ld",
                "smem_bank_conflicts_st",
                "smem_bank_conflicts_total",
                "smem_ld_requests",
                "smem_st_requests",
                "smem_requests_total",
                "smem_ld_wavefronts",
                "smem_st_wavefronts",
                "smem_wavefronts_total",
            }
        )

        # Positive DYNAMIC SMEM execution proof requires >= 1 whole request/wavefront (consulting exact_rationals if present)
        ncu_smem_traffic_vals: list[float] = []
        for sk in (
            "smem_requests_total",
            "smem_ld_requests",
            "smem_st_requests",
            "smem_wavefronts_total",
            "smem_ld_wavefronts",
            "smem_st_wavefronts",
        ):
            v_sk = _valid_nonneg_domain(_get_raw_ncu_metric(nk, sk))
            er_sk = _get_exact_ncu_frac(nk, sk, v_sk)
            if er_sk is not None and v_sk is not None and er_sk >= 1 and v_sk >= 1.0:
                ncu_smem_traffic_vals.append(float(er_sk))
            elif er_sk is None and v_sk is not None and v_sk >= 1.0:
                ncu_smem_traffic_vals.append(v_sk)
        smem_dynamic_activity_proven = (not smem_tainted) and bool(ncu_smem_traffic_vals)
        static_note = f"; static_sass_smem_ops={_fmt_int_safe(sass_static_smem_ops)} (non-dynamic)" if sass_static_smem_ops > 0 else ""

        if smem_tainted:
            tot_note = f", total={bc_tot}" if bc_tot is not None else ""
            obs_extra = f" (observed ld={bc_ld}, st={bc_st}{tot_note})" if any_pos else ""
            return (
                {
                    "check": "smem_bank_conflicts",
                    "status": "UNVERIFIED",
                    "prediction_scope": "kernel_wide" if can_judge_smem_kernel else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": smem_pred_label,
                    "observed": f"conflicting/invalid NCU SMEM counters ({', '.join(smem_tainted)}){obs_extra}; deterministic verdict blocked",
                    "action": "Resolve conflicting or invalid NCU SMEM conflict/request/wavefront counters before confirming or refuting bank-conflict predictions.",
                },
                ("conflict", tuple(smem_tainted)),
            )
        if any_pos:
            if can_judge_smem_kernel and pred_smem_cf_kernel is True:
                st_bc = "REFUTED"
            elif can_judge_smem_kernel and pred_smem_cf_kernel is False:
                st_bc = "CONFIRMED"
            else:
                st_bc = "WARN"
            tot_note_pos = f", total={bc_tot}" if bc_tot is not None else ""
            return (
                {
                    "check": "smem_bank_conflicts",
                    "status": st_bc,
                    "prediction_scope": "kernel_wide" if can_judge_smem_kernel else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": smem_pred_label,
                    "observed": f"bank_conflicts ld={bc_ld}, st={bc_st}{tot_note_pos} (coverage={derived_bc_cov}{static_note})",
                    "action": (
                        "Non-zero kernel-wide SMEM bank conflicts observed; inspect whether conflicts originate in swizzled tile accesses or unrelated SMEM buffers."
                        if has_swizzle_diag_only
                        else "Non-zero SMEM bank conflicts observed; verify CuTe XOR swizzle or row padding lowered into LDS/STS."
                    ),
                },
                ("pos", st_bc, derived_bc_cov),
            )
        if both_valid and bc_ld == 0.0 and bc_st == 0.0:
            if can_judge_smem_kernel and pred_smem_cf_kernel is True and smem_dynamic_activity_proven:
                st_bc0 = "CONFIRMED"
                act_bc0 = "Complete load+store conflict counters with positive dynamic NCU SMEM traffic confirm 0 kernel-wide SMEM bank conflicts."
            else:
                st_bc0 = "OBSERVATION_ONLY"
                if has_swizzle_diag_only:
                    act_bc0 = (
                        "0 kernel-wide bank conflicts observed; tile-swizzle prediction is diagnostic-only unless kernel-wide conflict-free scope is declared and swizzled SMEM execution is established."
                    )
                elif not smem_dynamic_activity_proven:
                    act_bc0 = (
                        "0 load and 0 store bank conflicts observed, but positive dynamic SMEM traffic was NOT proven "
                        "(collect positive `l1tex__t_requests_pipe_lsu_mem_shared_op_{ld,st}.sum` or `wavefronts` in NCU; static SASS LDS/STS is insufficient)."
                    )
                else:
                    act_bc0 = "0 kernel-wide SMEM bank conflicts observed with positive dynamic SMEM traffic."
            return (
                {
                    "check": "smem_bank_conflicts",
                    "status": st_bc0,
                    "prediction_scope": "kernel_wide" if can_judge_smem_kernel else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": smem_pred_label,
                    "observed": f"bank_conflicts ld=0, st=0 (complete coverage; dynamic_smem_activity_proven={smem_dynamic_activity_proven}{static_note})",
                    "action": act_bc0,
                },
                ("zero", st_bc0, smem_dynamic_activity_proven),
            )
        return (
            {
                "check": "smem_bank_conflicts",
                "status": "UNVERIFIED",
                "prediction_scope": "kernel_wide" if can_judge_smem_kernel else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                "evidence_tier": "MEASURED" if derived_bc_cov != "none" else "UNAVAILABLE",
                "matched_kernel": ncu_kname,
                "launch_seq": nk.get("launch_seq"),
                "predicted": smem_pred_label,
                "observed": f"incomplete coverage ({derived_bc_cov}; ld={bc_ld}, st={bc_st})",
                "action": "Collect BOTH valid shared load and shared store bank-conflict counters before claiming zero conflicts.",
            },
            ("incomplete", derived_bc_cov),
        )

    if ncu_launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_smem_one(nk) for nk in ncu_launches],
                check_name="smem_bank_conflicts",
                ncu_kname=ncu_kname,
                predicted=smem_pred_label,
            )
        )
    else:
        checks.append(
            {
                "check": "smem_bank_conflicts",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": smem_pred_label,
                "observed": f"unmatched ({ncu_match_status})",
                "action": "Provide matched NCU CSV with shared load/store bank-conflict counters.",
            }
        )

    # ------------------------------------------------------------------
    # Check 5: Roofline Binding Heuristic vs NCU Throughput & Stalls (counter-only wall + strict taxonomy + per-launch unanimity!)
    # ------------------------------------------------------------------
    pred_cat = _classify_predicted_binding(pred_binding) if plan_to_ncu_bound else "none"

    def _eval_wall_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        c_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "compute_throughput_pct"), allow_above_100=True)
        d_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "dram_throughput_pct"), allow_above_100=True)
        ms_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "memory_subsystem_throughput_pct"), allow_above_100=True)
        # Recompute m_wall AND dom_st EXCLUSIVELY from validated numeric counters using exact threshold comparison when available (kills R6 P2-07 & R16 P0-08!)
        m_wall = _derive_ncu_wall_from_counters(
            c_pct,
            d_pct,
            ms_pct,
            c_exact=_get_exact_ncu_frac(nk, "compute_throughput_pct", c_pct),
            d_exact=_get_exact_ncu_frac(nk, "dram_throughput_pct", d_pct),
            ms_exact=_get_exact_ncu_frac(nk, "memory_subsystem_throughput_pct", ms_pct),
        )
        dom_st = _derive_ncu_dominant_stall(nk)
        supplied_unverified_wall = nk.get("inferred_wall_heuristic") if (m_wall is None and isinstance(nk.get("inferred_wall_heuristic"), str)) else None
        supplied_unverified_stall = nk.get("dominant_stall") if (dom_st is None and isinstance(nk.get("dominant_stall"), str) and nk["dominant_stall"].strip()) else None

        if m_wall is None and dom_st is None:
            ignored_labels = [
                lbl
                for lbl in (
                    f"wall={supplied_unverified_wall!r}" if supplied_unverified_wall is not None else None,
                    f"dominant_stall={supplied_unverified_stall!r}" if supplied_unverified_stall is not None else None,
                )
                if lbl is not None
            ]
            obs_u = (
                f"no validated throughput/stall counters (ignored unverified label(s): {', '.join(ignored_labels)})"
                if ignored_labels
                else None
            )
            return (
                {
                    "check": "bottleneck_wall_and_stalls",
                    "status": "UNVERIFIED",
                    "evidence_tier": "UNAVAILABLE",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": pred_binding if plan_to_ncu_bound else None,
                    "predicted_category": pred_cat,
                    "observed": obs_u,
                    "action": "Collect numeric NCU SM & DRAM throughput plus warp stall counters.",
                },
                ("unverified", None, None),
            )

        if plan_to_ncu_bound and pred_cat != "none" and m_wall is not None:
            if pred_cat in ("unknown", "launch", "serial"):
                # Kernel throughput counters alone NEVER measure host launch overhead or inter-kernel serial dependencies!
                st_wall = "UNVERIFIED"
            elif pred_cat in ("cache_l1_l2", "smem"):
                st_wall = "WARN" if m_wall in ("memory_subsystem_non_dram_or_cache", "memory_subsystem_unspecified_level") else "UNVERIFIED"
            elif pred_cat == "compute":
                if m_wall == "compute":
                    st_wall = "CONFIRMED"
                elif m_wall in ("balanced_compute_dram", "underutilized_or_stall"):
                    st_wall = "WARN"
                else:
                    st_wall = "REFUTED"
            elif pred_cat == "dram":
                if m_wall == "dram_bandwidth":
                    st_wall = "CONFIRMED"
                elif m_wall in ("balanced_compute_dram", "memory_subsystem_unspecified_level", "underutilized_or_stall"):
                    st_wall = "WARN"
                else:
                    st_wall = "REFUTED"
            elif pred_cat == "memory_unspecified":
                if m_wall in ("dram_bandwidth", "memory_subsystem_non_dram_or_cache", "memory_subsystem_unspecified_level"):
                    st_wall = "CONFIRMED"
                elif m_wall in ("balanced_compute_dram", "underutilized_or_stall"):
                    st_wall = "WARN"
                elif m_wall == "compute":
                    st_wall = "REFUTED"
                else:
                    st_wall = "UNVERIFIED"
            else:
                st_wall = "UNVERIFIED"
        else:
            st_wall = "OBSERVATION_ONLY"

        stall_advice = {
            "long_scoreboard": "Dominant `long_scoreboard` stall indicates L1TEX/L2/DRAM dependency latency; inspect async prefetch (`num_stages`), occupancy, or cache reuse.",
            "short_scoreboard": "Dominant `short_scoreboard` stall indicates SMEM/SFU/MIO dependency; unroll inner loop, check bank conflicts, or overlap SFU.",
            "math_pipe_throttle": "Dominant `math_pipe_throttle` indicates execution pipe contention; consider lower precision (if parity-safe) or algorithmic FLOP reduction.",
            "mio_throttle": "Dominant `mio_throttle` indicates SMEM/TMA/SFU queue pressure; widen LDS/STS or reduce redundant MUFU ops.",
            "barrier": "Dominant `barrier` stall indicates CTA sync imbalance; balance warp work or use async producer/consumer.",
        }.get(str(dom_st), "Compare NCU compute/DRAM/memory-subsystem throughput and stall profile against analytical Roofline.")
        if pred_cat in ("launch", "serial"):
            stall_advice = "Kernel throughput counters cannot confirm or refute host-side launch or serial dependency overhead; measure end-to-end host/device timeline."

        obs_parts = [f"heuristic_wall={m_wall}"]
        if c_pct is not None:
            obs_parts.append(f"SM={c_pct:.1f}%")
        if d_pct is not None:
            obs_parts.append(f"DRAM={d_pct:.1f}%")
        if ms_pct is not None:
            obs_parts.append(f"MemSubsys={ms_pct:.1f}%")
        if dom_st is not None:
            obs_parts.append(f"dominant_stall={dom_st}")
        return (
            {
                "check": "bottleneck_wall_and_stalls",
                "status": st_wall,
                "evidence_tier": "MEASURED",
                "matched_kernel": ncu_kname,
                "launch_seq": nk.get("launch_seq"),
                "predicted": pred_binding if plan_to_ncu_bound else None,
                "predicted_category": pred_cat,
                "observed": ", ".join(obs_parts),
                "action": stall_advice,
            },
            (st_wall, m_wall, dom_st),
        )

    if ncu_launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_wall_one(nk) for nk in ncu_launches],
                check_name="bottleneck_wall_and_stalls",
                ncu_kname=ncu_kname,
                predicted=pred_binding if plan_to_ncu_bound else None,
            )
        )
    else:
        checks.append(
            {
                "check": "bottleneck_wall_and_stalls",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": pred_binding if plan_to_ncu_bound else None,
                "predicted_category": pred_cat,
                "observed": f"unmatched ({ncu_match_status})",
                "action": "Collect NCU SM & DRAM throughput plus warp stall counters.",
            }
        )

    # ------------------------------------------------------------------
    # Check 6: L2 Cache Hit Rate (strictly OBSERVATION_ONLY / WARN + per-launch unanimity!)
    # ------------------------------------------------------------------
    def _eval_l2_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        l2_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "l2_hit_rate_pct"), allow_above_100=False)
        if l2_pct is not None:
            l2_ex = _get_exact_ncu_frac(nk, "l2_hit_rate_pct", l2_pct)
            low_l2 = bool((l2_ex < Fraction(40, 1)) if l2_ex is not None else (l2_pct < 40.0))
            st_l2 = "WARN" if low_l2 else "OBSERVATION_ONLY"
            return (
                {
                    "check": "l2_cache_reuse",
                    "status": st_l2,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": ncu_kname,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": None,
                    "observed": f"L2 sector hit rate = {l2_pct:.1f}%",
                    "action": (
                        "Low measured L2 hit rate (<40%); evaluate `GROUP_SIZE_M` CTA swizzling or reduce workspace eviction."
                        if low_l2
                        else "Measured L2 hit rate recorded."
                    ),
                },
                st_l2,
            )
        return (
            {
                "check": "l2_cache_reuse",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "matched_kernel": ncu_kname,
                "launch_seq": nk.get("launch_seq"),
                "predicted": None,
                "observed": None,
                "action": "Collect `lts__t_sector_hit_rate.pct` in NCU.",
            },
            "UNVERIFIED",
        )

    if ncu_launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_l2_one(nk) for nk in ncu_launches],
                check_name="l2_cache_reuse",
                ncu_kname=ncu_kname,
                predicted=None,
            )
        )
    else:
        checks.append(
            {
                "check": "l2_cache_reuse",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": None,
                "observed": f"unmatched ({ncu_match_status})",
                "action": "Collect `lts__t_sector_hit_rate.pct` in NCU.",
            }
        )

    summary = {
        "confirmed": sum(1 for c in checks if c["status"] == "CONFIRMED"),
        "refuted": sum(1 for c in checks if c["status"] == "REFUTED"),
        "warn": sum(1 for c in checks if c["status"] == "WARN"),
        "observation_only": sum(1 for c in checks if c["status"] == "OBSERVATION_ONLY"),
        "unverified": sum(1 for c in checks if c["status"] == "UNVERIFIED"),
    }

    # Rejected pre-parsed dicts NEVER retain self-declared MEASURED/COMPILED or ok status! (Fixes P2-10!)
    def _effective_tier(rep: Any, is_valid: bool, valid_default: str) -> str:
        if rep is None:
            return "UNAVAILABLE"
        if is_valid and isinstance(rep, dict):
            return str(rep.get("evidence") or valid_default)
        return "UNPARSED"

    def _effective_status(rep: Any, is_valid: bool) -> str | None:
        if rep is None:
            return None
        if is_valid and isinstance(rep, dict):
            return str(rep.get("status") or "ok")
        if isinstance(rep, dict) and rep.get("status") == "empty":
            return "empty"
        return "parse_error"

    evidence_tiers = {
        "ncu_hardware_counters": _effective_tier(ncu_rep, ncu_valid, "MEASURED"),
        "sass_disassembly": _effective_tier(sass_rep, sass_valid, "COMPILED"),
        "inductor_cache_artifacts": _effective_tier(cache_rep, cache_valid, "COMPILED"),
        "ptxas_log": _effective_tier(ptxas_rep, ptxas_valid, "COMPILED"),
    }

    artifact_statuses = [
        st
        for st in (
            _effective_status(ncu_rep, ncu_valid),
            _effective_status(sass_rep, sass_valid),
            _effective_status(cache_rep, cache_valid),
            _effective_status(ptxas_rep, ptxas_valid),
        )
        if st is not None
    ]
    if supplied_count == 0:
        top_status = "empty"
    elif all(s in ("parse_error", "empty") for s in artifact_statuses):
        top_status = "parse_error"
    elif any(s in ("parse_error", "partial", "empty") for s in artifact_statuses):
        top_status = "partial"
    else:
        top_status = "ok"

    all_warnings: list[str] = list(rejection_warnings)
    for r in (ncu_rep, sass_rep, cache_rep, ptxas_rep):
        if isinstance(r, dict):
            w_list = r.get("warnings")
            if isinstance(w_list, list):
                for w in w_list:
                    all_warnings.append(w if isinstance(w, str) else _fmt_val_safe(w))
            pe_list = r.get("parse_errors")
            if isinstance(pe_list, list):
                for pe in pe_list:
                    pe_s = pe if isinstance(pe, str) else _fmt_val_safe(pe)
                    all_warnings.append(f"parse_error: {pe_s}")

    matched_seqs = sorted(
        (nk.get("launch_seq") for nk in ncu_launches if nk.get("launch_seq") is not None),
        key=_seq_sort_key,
    )

    return _sanitize_json(
        {
            "status": top_status,
            "device": device_name_label,
            "expected_arch": expected_arch,
            "identity_binding": {
                "target_kernel_name": target_kernel_name,
                "launch_id": launch_id,
                "launch_seq": launch_seq,
                "report_segment": report_segment,
                "plan_arch_conflict": plan_arch_conflict,
                "cross_artifact_arch_conflict": cross_artifact_arch_conflict,
                "plan_schedule_match": sched_match_status,
                "matched_plan_target": plan_target,
                "ncu_match": ncu_match_status,
                "matched_ncu_kernel": ncu_kname,
                "matched_ncu_launch_seq": matched_seqs[0] if len(matched_seqs) == 1 else None,
                "matched_ncu_launch_seqs": matched_seqs,
                "sass_match": sass_match_status,
                "matched_sass_kernel": sass_kname,
                "plan_to_ncu_bound": plan_to_ncu_bound,
                "plan_to_sass_bound": plan_to_sass_bound,
            },
            "summary": summary,
            "reconciliation_checks": checks,
            "evidence_tiers": evidence_tiers,
            "warnings": list(dict.fromkeys(all_warnings)),
            "artifacts": {
                "ncu": ncu_rep,
                "sass": sass_rep,
                "inductor_cache": cache_rep,
                "ptxas": ptxas_rep,
            },
        }
    )


def format_reconciliation_report(rep: dict[str, Any]) -> str:
    """Format a `reconcile_hardware_evidence` dict into a concise human-readable text block."""
    s = rep.get("summary") or {}
    ib = rep.get("identity_binding") or {}
    lines = [
        f"[Hardware Evidence Reconciliation] status={rep.get('status')} device={rep.get('device')} (arch={rep.get('expected_arch')}) | "
        f"confirmed={s.get('confirmed', 0)} refuted={s.get('refuted', 0)} warn={s.get('warn', 0)} "
        f"obs={s.get('observation_only', 0)} unverified={s.get('unverified', 0)}",
        f"  Identity: plan={ib.get('matched_plan_target')} ({ib.get('plan_schedule_match')}) | "
        f"ncu={ib.get('matched_ncu_kernel')}#seq{_fmt_val_safe(ib.get('matched_ncu_launch_seq'))} ({ib.get('ncu_match')}, bound={ib.get('plan_to_ncu_bound')}) | "
        f"sass={ib.get('matched_sass_kernel')} ({ib.get('sass_match')}, bound={ib.get('plan_to_sass_bound')})",
    ]
    for chk in rep.get("reconciliation_checks") or []:
        pred_s = chk.get("predicted") if chk.get("predicted") is not None else "n/a"
        obs_s = chk.get("observed") if chk.get("observed") is not None else "n/a"
        lines.append(
            f"  [{chk['status']:16s} | {chk['evidence_tier']:11s}] {chk['check']}: pred={pred_s} | obs={obs_s}"
        )
        if chk.get("action"):
            lines.append(f"    -> {chk['action']}")
    for w in (rep.get("warnings") or [])[:5]:
        lines.append(f"  Warning: {w}")
    return "\n".join(lines)
