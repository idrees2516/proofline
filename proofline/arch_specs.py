"""
arch_specs -- Per-Architecture Microarchitecture, ISA Capability, Occupancy & Latency-Hiding Model.

Provides explicit, hardware-documented microarchitectural facts per target architecture
(NVIDIA sm75..sm120, AMD CDNA3/4, Apple Silicon, TPU, Huawei DaVinci, x86 CPU):

  - True per-SM vs per-CTA opt-in shared memory caps, per-CTA reserved SMEM (1 KiB on CC 8.0+),
    and SMEM allocation granularity (256 B on sm75, 128 B on sm80..sm120).
  - Exact Tensor Core / MMA instruction families and native atom shapes per arch & dtype,
    with ZERO silent fallback to BF16 or INT4 -> FP4 conflation:
      * sm80/sm86/sm89: `mma.sync.aligned` + `cp.async`
      * sm90 (Hopper):  `wgmma.mma_async` (`sm_90a`) + TMA + `setmaxnreg` + Cluster DSM
      * sm100 (B200):   `tcgen05.mma` (`sm_100a`) + 256 KiB TMEM + TMA + `setmaxnreg` + Cluster DSM
      * sm120 (RTX 50): `mma.sync.aligned` (incl. block-scaled FP8/NVFP4) + TMA + Cluster DSM,
                        explicitly NO `wgmma`, NO `tcgen05`, NO TMEM, 48 warps/SM, 24 CTAs/SM,
                        100 KiB/SM (99 KiB/CTA opt-in).
  - Step-function warp register allocation granularity (NVIDIA 256 regs/warp, including
    249..255 logical regs -> 8192 allocated regs/warp), 1024 threads/CTA hard cap, 4-subpartition
    occupancy, independent per-resource limit reporting, and exact register-cliff inversion.
  - Little's Law in-flight memory latency-hiding requirement per SM (`BW_SM * L_mem`).

All outputs are upper-bound analytical models under explicit assumptions and distinguish
hardware-derived formulas (`DERIVED`) from estimates (`ESTIMATED`) and unsupported backends (`UNAVAILABLE`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from .devices import GPU, _dtype_key


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _require_nonneg_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _require_pos_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _normalize_mma_dtype(dtype: Any) -> str:
    """Normalize dtype while strictly preserving NVFP4 vs MXFP4 vs INT4, E4M3 vs E5M2, and FP64 distinctions."""
    if dtype is None:
        raise ValueError("MMA dtype must be explicitly specified (got None)")
    s = str(dtype).lower().replace("torch.", "").strip()
    if s in ("nvfp4",):
        return "nvfp4"
    if s in ("mxfp4",):
        return "mxfp4"
    if s in ("fp4", "float4", "e2m1"):
        return "fp4"
    if s in ("int4", "uint4", "s4", "u4"):
        return "int4"
    if s in ("nf4",):
        return "nf4"
    if s in ("fp8_e4m3fnuz", "float8_e4m3fnuz", "e4m3fnuz"):
        return "fp8_e4m3fnuz"
    if s in ("fp8_e5m2fnuz", "float8_e5m2fnuz", "e5m2fnuz"):
        return "fp8_e5m2fnuz"
    if s in ("fp8_e4m3", "float8_e4m3fn", "e4m3", "e4m3fn"):
        return "fp8_e4m3"
    if s in ("fp8_e5m2", "float8_e5m2", "e5m2"):
        return "fp8_e5m2"
    if s in ("fp64", "float64", "double"):
        return "fp64"
    return _dtype_key(dtype)


@dataclass(frozen=True)
class ArchCapability:
    """Explicit microarchitectural and ISA capability profile for one hardware architecture."""

    arch: str
    vendor: str
    warp_size: int
    max_warps_per_sm: int
    max_ctas_per_sm: int
    max_threads_per_cta: int
    physical_smem_per_sm_kb: float
    max_smem_per_cta_kb: float
    smem_alloc_granularity_bytes: int
    smem_reserved_per_cta_bytes: int
    smem_banks: int
    smem_bank_width_bytes: int
    sector_bytes: int
    cacheline_bytes: int
    max_vec_load_bytes: int
    max_extended_vec_load_bytes: int
    reg_alloc_granularity_per_warp: int
    max_regs_per_thread_hw: int
    max_regs_per_cta_hw: int
    sm_subpartitions: int
    has_cp_async: bool
    has_async_copy: bool
    has_tma: bool
    has_wgmma: bool
    has_tcgen05: bool
    has_tmem: bool
    has_setmaxnreg: bool
    has_cluster_dsm: bool
    has_cluster_dsm_isa: bool
    has_l2_persisting_policy: bool
    requires_arch_suffix: str | None
    occupancy_model_supported: bool
    est_dram_latency_ns: float
    est_l2_latency_ns: float
    fp16_accum_peak_mult: float
    mma_atoms: Mapping[str, tuple[str, int, int, int]]

    @property
    def has_l2_persistent_pinning(self) -> bool:
        """Backward-compatible alias for L2 persisting access policy hint support."""
        return self.has_l2_persisting_policy

    @property
    def est_hbm_latency_ns(self) -> float:
        """Backward-compatible alias for estimated external DRAM/HBM/GDDR latency (ns)."""
        return self.est_dram_latency_ns

    def mma_atom_info(self, dtype: Any) -> dict[str, Any]:
        """Return explicit `(instruction_family, atom, status)` without silent BF16/FP4 fabrication."""
        dk = _normalize_mma_dtype(dtype)
        if dk in self.mma_atoms:
            isa, m, n, k = self.mma_atoms[dk]
            is_scalar = "scalar" in isa or "fma.rn." in isa
            return {
                "dtype": dk,
                "instruction_family": isa,
                "atom": (m, n, k),
                "status": "native_scalar" if is_scalar else "native",
            }
        if dk in ("w8a16", "w4a16"):
            # Weight-only quantization requires explicit dequantization to activation dtype
            for act_dt in ("bf16", "fp16"):
                if act_dt in self.mma_atoms:
                    isa, m, n, k = self.mma_atoms[act_dt]
                    return {
                        "dtype": dk,
                        "instruction_family": f"dequant_to_{act_dt} + {isa}",
                        "atom": (m, n, k),
                        "status": "emulated_dequant",
                    }
        if not self.mma_atoms:
            return {
                "dtype": dk,
                "instruction_family": "unknown_backend_mma",
                "atom": (1, 1, 1),
                "status": "unknown",
            }
        return {
            "dtype": dk,
            "instruction_family": f"unsupported_native_mma({self.arch}:{dk})",
            "atom": (1, 1, 1),
            "status": "unsupported",
        }

    def mma_atom(self, dtype: Any) -> tuple[str, int, int, int]:
        """Return `(instruction_family, atom_m, atom_n, atom_k)` for `dtype` (never silently fabricating BF16/FP4)."""
        info = self.mma_atom_info(dtype)
        m, n, k = info["atom"]
        return (str(info["instruction_family"]), int(m), int(n), int(k))


_MMA_SM75: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "fp16": ("mma.sync.aligned.m16n8k8.f32.f16", 16, 8, 8),
        "int8": ("mma.sync.aligned.m8n8k16.s32.s8", 8, 8, 16),
        "int4": ("mma.sync.aligned.m8n8k32.s32.s4", 8, 8, 32),
        "fp32": ("fma.rn.f32 (scalar FP32)", 1, 1, 1),
        "fp64": ("fma.rn.f64 (scalar FP64)", 1, 1, 1),
    }
)

_MMA_SM80: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("mma.sync.aligned.m16n8k16.f32.bf16", 16, 8, 16),
        "fp16": ("mma.sync.aligned.m16n8k16.f32.f16", 16, 8, 16),
        "tf32": ("mma.sync.aligned.m16n8k8.f32.tf32", 16, 8, 8),
        "int8": ("mma.sync.aligned.m16n8k32.s32.s8", 16, 8, 32),
        "int4": ("mma.sync.aligned.m16n8k64.s32.s4", 16, 8, 64),
        "fp32": ("fma.rn.f32 (scalar FP32)", 1, 1, 1),
        "fp64": ("mma.sync.aligned.m8n8k4.f64", 8, 8, 4),
    }
)

_MMA_SM86: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("mma.sync.aligned.m16n8k16.f32.bf16", 16, 8, 16),
        "fp16": ("mma.sync.aligned.m16n8k16.f32.f16", 16, 8, 16),
        "tf32": ("mma.sync.aligned.m16n8k8.f32.tf32", 16, 8, 8),
        "int8": ("mma.sync.aligned.m16n8k32.s32.s8", 16, 8, 32),
        "int4": ("mma.sync.aligned.m16n8k64.s32.s4", 16, 8, 64),
        "fp32": ("fma.rn.f32 (scalar FP32)", 1, 1, 1),
        "fp64": ("fma.rn.f64 (scalar FP64)", 1, 1, 1),
    }
)

_MMA_SM89: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        **_MMA_SM86,
        "fp8": ("mma.sync.aligned.m16n8k32.f32.e4m3/e5m2", 16, 8, 32),
        "fp8_e4m3": ("mma.sync.aligned.m16n8k32.f32.e4m3", 16, 8, 32),
        "fp8_e5m2": ("mma.sync.aligned.m16n8k32.f32.e5m2", 16, 8, 32),
    }
)

_MMA_SM90: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("wgmma.mma_async (sm_90a, repr m64n64k16 bf16->f32)", 64, 64, 16),
        "fp16": ("wgmma.mma_async (sm_90a, repr m64n64k16 f16->f32)", 64, 64, 16),
        "tf32": ("wgmma.mma_async (sm_90a, repr m64n64k8 tf32->f32)", 64, 64, 8),
        "fp8": ("wgmma.mma_async (sm_90a, repr m64n64k32 e4m3/e5m2->f32)", 64, 64, 32),
        "fp8_e4m3": ("wgmma.mma_async (sm_90a, repr m64n64k32 e4m3->f32)", 64, 64, 32),
        "fp8_e5m2": ("wgmma.mma_async (sm_90a, repr m64n64k32 e5m2->f32)", 64, 64, 32),
        "int8": ("wgmma.mma_async (sm_90a, repr m64n64k32 s8->s32)", 64, 64, 32),
        "fp32": ("fma.rn.f32 (scalar FP32)", 1, 1, 1),
        "fp64": ("mma.sync.aligned.m8n8k4.f64", 8, 8, 4),
    }
)

_MMA_SM100: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("tcgen05.mma family (sm_100a, repr m128n128k16 bf16)", 128, 128, 16),
        "fp16": ("tcgen05.mma family (sm_100a, repr m128n128k16 f16)", 128, 128, 16),
        "tf32": ("tcgen05.mma family (sm_100a, repr m128n128k8 tf32)", 128, 128, 8),
        "fp8": ("tcgen05.mma family (sm_100a, repr m128n128k32 e4m3/e5m2)", 128, 128, 32),
        "fp8_e4m3": ("tcgen05.mma family (sm_100a, repr m128n128k32 e4m3)", 128, 128, 32),
        "fp8_e5m2": ("tcgen05.mma family (sm_100a, repr m128n128k32 e5m2)", 128, 128, 32),
        "int8": ("tcgen05.mma family (sm_100a, repr m128n128k32 s8)", 128, 128, 32),
        "fp4": ("tcgen05.mma block-scaled family (sm_100a, repr m128n128k64 nvfp4/mxfp4)", 128, 128, 64),
        "nvfp4": ("tcgen05.mma block-scaled family (sm_100a, repr m128n128k64 nvfp4)", 128, 128, 64),
        "mxfp4": ("tcgen05.mma block-scaled family (sm_100a, repr m128n128k64 mxfp4)", 128, 128, 64),
        "fp32": ("fma.rn.f32 (scalar FP32)", 1, 1, 1),
        "fp64": ("mma.sync.aligned.m8n8k4.f64", 8, 8, 4),
    }
)

# Consumer Blackwell (sm120: RTX 5090/5080/PRO 6000) uses mma.sync (NO wgmma / tcgen05 / TMEM) + TMA
# Native block-scaled FP4 is NVFP4/MXFP4 (NOT arbitrary INT4!)
_MMA_SM120: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("mma.sync.aligned.m16n8k16.f32.bf16", 16, 8, 16),
        "fp16": ("mma.sync.aligned.m16n8k16.f32.f16", 16, 8, 16),
        "tf32": ("mma.sync.aligned.m16n8k8.f32.tf32", 16, 8, 8),
        "fp8": ("mma.sync.aligned.m16n8k32.f32.e4m3/e5m2", 16, 8, 32),
        "fp8_e4m3": ("mma.sync.aligned.m16n8k32.f32.e4m3", 16, 8, 32),
        "fp8_e5m2": ("mma.sync.aligned.m16n8k32.f32.e5m2", 16, 8, 32),
        "int8": ("mma.sync.aligned.m16n8k32.s32.s8", 16, 8, 32),
        "fp4": ("mma.sync.aligned.block_scale.m16n8k64 (nvfp4/mxfp4)", 16, 8, 64),
        "nvfp4": ("mma.sync.aligned.block_scale.m16n8k64.nvfp4", 16, 8, 64),
        "mxfp4": ("mma.sync.aligned.block_scale.m16n8k64.mxfp4", 16, 8, 64),
        "fp32": ("fma.rn.f32 (scalar FP32)", 1, 1, 1),
        "fp64": ("fma.rn.f64 (scalar FP64)", 1, 1, 1),
    }
)

# CDNA3 uses FNUZ FP8 encoding (different bias/NaN semantics from OCP E4M3FN / E5M2!)
_MMA_CDNA3: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("v_mfma_f32_16x16x16_bf16", 16, 16, 16),
        "fp16": ("v_mfma_f32_16x16x16_f16", 16, 16, 16),
        "fp8": ("v_mfma_f32_16x16x32_fp8_fp8 (CDNA3 FNUZ)", 16, 16, 32),
        "fp8_e4m3fnuz": ("v_mfma_f32_16x16x32_fp8_fp8 (CDNA3 E4M3-FNUZ)", 16, 16, 32),
        "fp8_e5m2fnuz": ("v_mfma_f32_16x16x32_bf8_bf8 (CDNA3 E5M2-FNUZ)", 16, 16, 32),
        "int8": ("v_mfma_i32_16x16x32_i8", 16, 16, 32),
        "fp32": ("v_mfma_f32_16x16x4_f32", 16, 16, 4),
        "fp64": ("v_mfma_f64_16x16x4_f64", 16, 16, 4),
    }
)

# CDNA4 supports OCP FP8 and MXFP4 (explicitly NOT NVFP4!)
_MMA_CDNA4: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("v_mfma_f32_16x16x32_bf16", 16, 16, 32),
        "fp16": ("v_mfma_f32_16x16x32_f16", 16, 16, 32),
        "fp8": ("v_mfma_f32_16x16x128_f8f6f4 (OCP FP8)", 16, 16, 128),
        "fp8_e4m3": ("v_mfma_f32_16x16x128_f8f6f4 (OCP E4M3)", 16, 16, 128),
        "fp8_e5m2": ("v_mfma_f32_16x16x128_f8f6f4 (OCP E5M2)", 16, 16, 128),
        "fp4": ("v_mfma_scale_f32_16x16x128_f8f6f4 (MXFP4)", 16, 16, 128),
        "mxfp4": ("v_mfma_scale_f32_16x16x128_f8f6f4 (MXFP4)", 16, 16, 128),
        "int8": ("v_mfma_i32_16x16x64_i8", 16, 16, 64),
        "fp32": ("v_mfma_f32_16x16x4_f32", 16, 16, 4),
        "fp64": ("v_mfma_f64_16x16x4_f64", 16, 16, 4),
    }
)

_MMA_APPLE: Mapping[str, tuple[str, int, int, int]] = MappingProxyType(
    {
        "bf16": ("simdgroup_multiply_accumulate.8x8 (Metal MSL >=3.1)", 8, 8, 8),
        "fp16": ("simdgroup_multiply_accumulate.8x8 (Metal)", 8, 8, 8),
        "fp32": ("simdgroup_multiply_accumulate.8x8 (Metal)", 8, 8, 8),
    }
)

_MMA_EMPTY: Mapping[str, tuple[str, int, int, int]] = MappingProxyType({})


def _effective_smem_kb(device: GPU, physical_default_kb: float) -> float:
    """Resolve effective per-SM SMEM cap: ONLY missing (`None`) uses arch default; invalid values raise."""
    raw = getattr(device, "smem_per_sm_kb", None)
    if raw is None:
        return physical_default_kb
    val = _require_pos_finite(raw, "smem_per_sm_kb")
    return min(val, physical_default_kb)


@functools.lru_cache(maxsize=256)
def get_arch_capability(device: GPU) -> ArchCapability:
    """Resolve explicit microarchitectural and ISA capability table for `device`.

    Memoized: `GPU` is an immutable frozen dataclass (hashable), and `ArchCapability`
    is frozen, so identical devices deterministically share one immutable capability
    instance. Profiling shows schedule search calls this tens of thousands of times
    with a constant device.
    """
    arch = str(getattr(device, "arch", "generic")).lower().strip()
    vendor = str(getattr(device, "vendor", "unknown")).lower().strip()
    cluster_ok = int(getattr(device, "cluster_max_sms", 1) or 1) > 1

    # Guard against ALL explicit vendor/arch conflicts (Fixes R2/R3 P1-07: never silently overwrite explicit vendor!)
    nv_arches = ("sm75", "sm80", "sm86", "sm89", "sm90", "sm90a", "sm100", "sm100a", "sm103", "sm120", "sm120a", "sm120f")
    amd_arches = ("cdna3", "cdna4")
    neutral_vendors = ("", "unknown", "generic")
    if arch in nv_arches and vendor not in (*neutral_vendors, "nvidia"):
        raise ValueError(f"Conflicting device vendor={vendor!r} and NVIDIA arch={arch!r}")
    if arch in amd_arches and vendor not in (*neutral_vendors, "amd"):
        raise ValueError(f"Conflicting device vendor={vendor!r} and AMD arch={arch!r}")
    if arch.startswith("apple_") and vendor not in (*neutral_vendors, "apple"):
        raise ValueError(f"Conflicting device vendor={vendor!r} and Apple arch={arch!r}")
    if ("ascend" in arch or "davinci" in arch) and vendor not in (*neutral_vendors, "huawei", "ascend"):
        raise ValueError(f"Conflicting device vendor={vendor!r} and Huawei/Ascend arch={arch!r}")
    if (arch.startswith("tpu") or int(getattr(device, "mxu_dim", 0) or 0) > 0) and vendor not in (*neutral_vendors, "google", "tpu"):
        raise ValueError(f"Conflicting device vendor={vendor!r} and TPU arch/mxu={arch!r}")
    if (arch.startswith("x86") or arch.startswith("cpu")) and vendor not in (*neutral_vendors, "amd_cpu", "intel", "cpu", "x86"):
        raise ValueError(f"Conflicting device vendor={vendor!r} and CPU arch={arch!r}")

    if arch == "sm75":
        smem_sm = _effective_smem_kb(device, 64.0)
        return ArchCapability(
            arch="sm75", vendor="nvidia", warp_size=32, max_warps_per_sm=32, max_ctas_per_sm=16,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=64.0, max_smem_per_cta_kb=min(smem_sm, 64.0),
            smem_alloc_granularity_bytes=256, smem_reserved_per_cta_bytes=0,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=False, has_async_copy=False, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
            requires_arch_suffix=None, occupancy_model_supported=True,
            est_dram_latency_ns=340.0, est_l2_latency_ns=110.0, fp16_accum_peak_mult=2.0, mma_atoms=_MMA_SM75,
        )
    if arch == "sm80":
        smem_sm = _effective_smem_kb(device, 164.0)
        return ArchCapability(
            arch="sm80", vendor="nvidia", warp_size=32, max_warps_per_sm=64, max_ctas_per_sm=32,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=164.0, max_smem_per_cta_kb=min(smem_sm, 163.0),
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=1024,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=True, has_async_copy=True, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=True,
            requires_arch_suffix=None, occupancy_model_supported=True,
            est_dram_latency_ns=310.0, est_l2_latency_ns=95.0, fp16_accum_peak_mult=1.0, mma_atoms=_MMA_SM80,
        )
    if arch == "sm86":
        smem_sm = _effective_smem_kb(device, 100.0)
        return ArchCapability(
            arch="sm86", vendor="nvidia", warp_size=32, max_warps_per_sm=48, max_ctas_per_sm=16,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=100.0, max_smem_per_cta_kb=min(smem_sm, 99.0),
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=1024,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=True, has_async_copy=True, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=True,
            requires_arch_suffix=None, occupancy_model_supported=True,
            est_dram_latency_ns=285.0, est_l2_latency_ns=90.0, fp16_accum_peak_mult=2.0, mma_atoms=_MMA_SM86,
        )
    if arch == "sm89":
        # CC 8.9 (Ada Lovelace: RTX 4090 / L4 / L40S): 48 warps/SM, 24 CTAs/SM, 100 KiB/SM (99 KiB opt-in/CTA)
        smem_sm = _effective_smem_kb(device, 100.0)
        return ArchCapability(
            arch="sm89", vendor="nvidia", warp_size=32, max_warps_per_sm=48, max_ctas_per_sm=24,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=100.0, max_smem_per_cta_kb=min(smem_sm, 99.0),
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=1024,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=True, has_async_copy=True, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=True,
            requires_arch_suffix=None, occupancy_model_supported=True,
            est_dram_latency_ns=280.0, est_l2_latency_ns=90.0, fp16_accum_peak_mult=2.0, mma_atoms=_MMA_SM89,
        )
    if arch in ("sm90", "sm90a"):
        smem_sm = _effective_smem_kb(device, 228.0)
        return ArchCapability(
            arch="sm90", vendor="nvidia", warp_size=32, max_warps_per_sm=64, max_ctas_per_sm=32,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=228.0, max_smem_per_cta_kb=min(smem_sm, 227.0),
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=1024,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=True, has_async_copy=True, has_tma=True,
            has_wgmma=True, has_tcgen05=False, has_tmem=False, has_setmaxnreg=True,
            has_cluster_dsm=cluster_ok, has_cluster_dsm_isa=True, has_l2_persisting_policy=True,
            requires_arch_suffix="sm_90a", occupancy_model_supported=True,
            est_dram_latency_ns=260.0, est_l2_latency_ns=85.0, fp16_accum_peak_mult=1.0, mma_atoms=_MMA_SM90,
        )
    if arch in ("sm100", "sm100a", "sm103"):
        smem_sm = _effective_smem_kb(device, 228.0)
        tmem_val = getattr(device, "tmem_per_sm_kb", None)
        has_tmem_hw = True if tmem_val is None else (float(tmem_val) > 0.0)
        return ArchCapability(
            arch="sm100", vendor="nvidia", warp_size=32, max_warps_per_sm=64, max_ctas_per_sm=32,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=228.0, max_smem_per_cta_kb=min(smem_sm, 227.0),
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=1024,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=32,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=True, has_async_copy=True, has_tma=True,
            has_wgmma=False, has_tcgen05=True, has_tmem=has_tmem_hw, has_setmaxnreg=True,
            has_cluster_dsm=cluster_ok, has_cluster_dsm_isa=True, has_l2_persisting_policy=True,
            requires_arch_suffix="sm_100a", occupancy_model_supported=True,
            est_dram_latency_ns=245.0, est_l2_latency_ns=80.0, fp16_accum_peak_mult=1.0, mma_atoms=_MMA_SM100,
        )
    if arch in ("sm120", "sm120a", "sm120f"):
        # GeForce / Workstation Blackwell (CC 12.0, NVIDIA Compute Capabilities Table):
        # 100 KiB SMEM/SM (99 KiB opt-in/CTA), 48 warps/SM, 24 CTAs/SM, TMA + Cluster DSM + mma.sync
        # (including block-scaled FP8/NVFP4), NO wgmma, NO tcgen05, NO TMEM.
        # PTX ISA exposes `setmaxnreg` on arch-accelerated `sm_120a`/`sm_120f` only.
        smem_sm = _effective_smem_kb(device, 100.0)
        return ArchCapability(
            arch="sm120", vendor="nvidia", warp_size=32, max_warps_per_sm=48, max_ctas_per_sm=24,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=100.0, max_smem_per_cta_kb=min(smem_sm, 99.0),
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=1024,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=32,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=True, has_async_copy=True, has_tma=True,
            has_wgmma=False, has_tcgen05=False, has_tmem=False,
            has_setmaxnreg=(arch in ("sm120a", "sm120f")),
            has_cluster_dsm=cluster_ok, has_cluster_dsm_isa=True, has_l2_persisting_policy=True,
            requires_arch_suffix="sm_120a" if arch in ("sm120a", "sm120f") else None,
            occupancy_model_supported=True,
            est_dram_latency_ns=240.0, est_l2_latency_ns=75.0, fp16_accum_peak_mult=2.0, mma_atoms=_MMA_SM120,
        )
    if arch in ("cdna3", "cdna4"):
        phys_lds = 64.0 if arch == "cdna3" else 160.0
        smem_sm = _effective_smem_kb(device, phys_lds)
        return ArchCapability(
            arch=arch, vendor="amd", warp_size=64, max_warps_per_sm=32, max_ctas_per_sm=16,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=phys_lds, max_smem_per_cta_kb=min(smem_sm, phys_lds),
            smem_alloc_granularity_bytes=256, smem_reserved_per_cta_bytes=0,
            smem_banks=64 if arch == "cdna4" else 32, smem_bank_width_bytes=4,
            sector_bytes=64, cacheline_bytes=128, max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=256, max_regs_per_cta_hw=65536,
            sm_subpartitions=4, has_cp_async=False, has_async_copy=True, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
            requires_arch_suffix=None, occupancy_model_supported=True,
            est_dram_latency_ns=280.0, est_l2_latency_ns=95.0, fp16_accum_peak_mult=1.0,
            mma_atoms=_MMA_CDNA4 if arch == "cdna4" else _MMA_CDNA3,
        )
    if vendor == "apple" or arch.startswith("apple_"):
        smem_sm = _effective_smem_kb(device, 32.0)
        return ArchCapability(
            arch=arch, vendor="apple", warp_size=32, max_warps_per_sm=32, max_ctas_per_sm=16,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=32.0, max_smem_per_cta_kb=min(smem_sm, 32.0),
            smem_alloc_granularity_bytes=16, smem_reserved_per_cta_bytes=0,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=64, cacheline_bytes=128,
            max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
            reg_alloc_granularity_per_warp=128, max_regs_per_thread_hw=128, max_regs_per_cta_hw=32768,
            sm_subpartitions=4, has_cp_async=False, has_async_copy=False, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
            requires_arch_suffix=None, occupancy_model_supported=False,
            est_dram_latency_ns=160.0, est_l2_latency_ns=45.0, fp16_accum_peak_mult=1.0, mma_atoms=_MMA_APPLE,
        )
    mxu = int(getattr(device, "mxu_dim", 0) or 0)
    if mxu > 0 or vendor in ("google", "tpu"):
        mxu_eff = max(128, mxu) if mxu > 0 else 128
        smem_sm = _effective_smem_kb(device, 16384.0)
        return ArchCapability(
            arch=arch, vendor="google", warp_size=32, max_warps_per_sm=32, max_ctas_per_sm=8,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=16384.0, max_smem_per_cta_kb=smem_sm,
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=0,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=128, cacheline_bytes=128,
            max_vec_load_bytes=32, max_extended_vec_load_bytes=32,
            reg_alloc_granularity_per_warp=128, max_regs_per_thread_hw=256, max_regs_per_cta_hw=65536,
            sm_subpartitions=2, has_cp_async=False, has_async_copy=True, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
            requires_arch_suffix=None, occupancy_model_supported=False,
            est_dram_latency_ns=220.0, est_l2_latency_ns=50.0, fp16_accum_peak_mult=1.0,
            mma_atoms=MappingProxyType(
                {
                    "bf16": (f"tpu_mxu_{mxu_eff}x{mxu_eff} (systolic array)", mxu_eff, mxu_eff, mxu_eff),
                    "fp8": (f"tpu_mxu_{mxu_eff}x{mxu_eff}_fp8 (systolic array)", mxu_eff, mxu_eff, mxu_eff),
                }
            ),
        )
    if vendor in ("huawei", "ascend") or "ascend" in arch or "davinci" in arch:
        smem_sm = _effective_smem_kb(device, 256.0)
        return ArchCapability(
            arch=arch, vendor="huawei", warp_size=32, max_warps_per_sm=32, max_ctas_per_sm=8,
            max_threads_per_cta=1024, physical_smem_per_sm_kb=256.0, max_smem_per_cta_kb=smem_sm,
            smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=0,
            smem_banks=32, smem_bank_width_bytes=4, sector_bytes=64, cacheline_bytes=128,
            max_vec_load_bytes=32, max_extended_vec_load_bytes=32,
            reg_alloc_granularity_per_warp=128, max_regs_per_thread_hw=256, max_regs_per_cta_hw=65536,
            sm_subpartitions=1, has_cp_async=False, has_async_copy=True, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
            requires_arch_suffix=None, occupancy_model_supported=False,
            est_dram_latency_ns=260.0, est_l2_latency_ns=70.0, fp16_accum_peak_mult=1.0,
            mma_atoms=MappingProxyType(
                {
                    "bf16": ("davinci_cube_16x16x16 (bf16)", 16, 16, 16),
                    "fp16": ("davinci_cube_16x16x16 (fp16)", 16, 16, 16),
                    "int8": ("davinci_cube_16x16x32 (int8)", 16, 16, 32),
                }
            ),
        )
    if vendor in ("amd_cpu", "intel", "cpu", "x86") or arch.startswith("x86") or arch.startswith("cpu"):
        smem_sm = _effective_smem_kb(device, 1024.0)
        return ArchCapability(
            arch=arch, vendor="cpu", warp_size=16, max_warps_per_sm=2, max_ctas_per_sm=2,
            max_threads_per_cta=64, physical_smem_per_sm_kb=1024.0, max_smem_per_cta_kb=smem_sm,
            smem_alloc_granularity_bytes=64, smem_reserved_per_cta_bytes=0,
            smem_banks=1, smem_bank_width_bytes=64, sector_bytes=64, cacheline_bytes=64,
            max_vec_load_bytes=64, max_extended_vec_load_bytes=64,
            reg_alloc_granularity_per_warp=32, max_regs_per_thread_hw=32, max_regs_per_cta_hw=64,
            sm_subpartitions=1, has_cp_async=False, has_async_copy=False, has_tma=False,
            has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
            has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
            requires_arch_suffix=None, occupancy_model_supported=False,
            est_dram_latency_ns=90.0, est_l2_latency_ns=12.0, fp16_accum_peak_mult=1.0,
            mma_atoms=_MMA_EMPTY,
        )
    # Unknown / generic device: NEVER fabricate NVIDIA Ampere Tensor Cores or CUDA occupancy!
    smem_sm = _effective_smem_kb(device, 64.0)
    return ArchCapability(
        arch=arch, vendor=vendor, warp_size=32, max_warps_per_sm=32, max_ctas_per_sm=8,
        max_threads_per_cta=1024, physical_smem_per_sm_kb=64.0, max_smem_per_cta_kb=smem_sm,
        smem_alloc_granularity_bytes=128, smem_reserved_per_cta_bytes=0,
        smem_banks=32, smem_bank_width_bytes=4, sector_bytes=32, cacheline_bytes=128,
        max_vec_load_bytes=16, max_extended_vec_load_bytes=16,
        reg_alloc_granularity_per_warp=256, max_regs_per_thread_hw=255, max_regs_per_cta_hw=65536,
        sm_subpartitions=1, has_cp_async=False, has_async_copy=False, has_tma=False,
        has_wgmma=False, has_tcgen05=False, has_tmem=False, has_setmaxnreg=False,
        has_cluster_dsm=False, has_cluster_dsm_isa=False, has_l2_persisting_policy=False,
        requires_arch_suffix=None, occupancy_model_supported=False,
        est_dram_latency_ns=300.0, est_l2_latency_ns=90.0, fp16_accum_peak_mult=1.0,
        mma_atoms=_MMA_EMPTY,
    )


def allocated_regs_per_warp(raw_regs: int, cap: ArchCapability) -> int:
    """Return physical 32-bit registers allocated per warp (exact ceiling to hardware granularity).

    Separates logical per-thread register limit (`<= 255` on NVIDIA) from physical warp allocation
    granularity (`256 regs/warp` on NVIDIA -> `249..255` regs/thread all allocate `8192` regs/warp!).
    """
    r = _require_pos_int(raw_regs, "raw_regs")
    if r > cap.max_regs_per_thread_hw:
        raise ValueError(f"raw_regs ({r}) exceeds hardware logical limit ({cap.max_regs_per_thread_hw})")
    g = _require_pos_int(cap.reg_alloc_granularity_per_warp, "reg_alloc_granularity_per_warp")
    return ((r * cap.warp_size + g - 1) // g) * g


def quantize_regs_per_thread(raw_regs: int, cap: ArchCapability) -> int:
    """Quantize logical per-thread registers upward to hardware warp granularity (display value capped at HW limit)."""
    r = _require_pos_int(raw_regs, "raw_regs")
    if r > cap.max_regs_per_thread_hw:
        return r
    alloc_warp = allocated_regs_per_warp(r, cap)
    equiv_per_thread = alloc_warp // max(1, cap.warp_size)
    return min(cap.max_regs_per_thread_hw, equiv_per_thread)


def _ctas_by_regs_for_logical(
    logical_regs: int,
    warps_per_cta: int,
    reg_file_words: int,
    cap: ArchCapability,
) -> int:
    """Independent per-SM CTA limit from register file ONLY (without mixing in max_warps_per_sm)."""
    if logical_regs <= 0 or logical_regs > cap.max_regs_per_thread_hw:
        return 0
    regs_per_warp = allocated_regs_per_warp(logical_regs, cap)
    if regs_per_warp * warps_per_cta > cap.max_regs_per_cta_hw:
        return 0
    if cap.vendor in ("nvidia", "amd") and cap.sm_subpartitions > 1:
        regs_per_subp = reg_file_words // cap.sm_subpartitions
        max_warps_per_subp = regs_per_subp // max(1, regs_per_warp)
        max_warps_by_regs = max_warps_per_subp * cap.sm_subpartitions
        return max_warps_by_regs // warps_per_cta
    return reg_file_words // max(1, regs_per_warp * warps_per_cta)


def compute_sm_occupancy(
    regs_per_thread: int,
    threads_per_cta: int,
    smem_bytes_per_cta: float,
    device: GPU,
) -> dict[str, Any]:
    """Compute hardware-granularity SM occupancy and exact register-cliff headroom.

    Enforces:
      - Strict input validation (positive ints for regs/threads; finite non-negative SMEM bytes).
      - Per-CTA thread ceiling (`max_threads_per_cta = 1024` on NVIDIA/AMD).
      - Exact warp register allocation (`256 regs/warp` on NVIDIA, `255 -> 8192 regs/warp`)
        and per-CTA register ceiling (`65536` regs/CTA).
      - Per-CTA opt-in SMEM ceiling (`user_smem <= max_smem_per_cta_kb * 1024`) AND physical
        SM allocation (`round_up(user_smem + reserved_per_cta, gran)`) against SM capacity.
      - Independent resource caps + complete list of tied limiting resources.
      - Exact register-cliff inversion verified against all other active limits.

    Caching: the result is memoized on `(regs, threads, smem, device)` (schedule search
    repeats identical combinations tens of thousands of times). Validation still runs on
    every call so error behavior is unchanged; the returned dict (and its nested lists)
    are always fresh objects safe for caller-side mutation.
    """
    r_in = _require_pos_int(regs_per_thread, "regs_per_thread")
    t_in = _require_pos_int(threads_per_cta, "threads_per_cta")
    user_smem_b = _require_nonneg_finite(smem_bytes_per_cta, "smem_bytes_per_cta")
    cached = _compute_sm_occupancy_cached(r_in, t_in, user_smem_b, device)
    out = dict(cached)
    out["limiting_resources"] = list(cached["limiting_resources"])
    out["assumptions"] = list(cached["assumptions"])
    return out


@functools.lru_cache(maxsize=8192)
def _compute_sm_occupancy_cached(
    regs_per_thread: int,
    threads_per_cta: int,
    user_smem_b: float,
    device: GPU,
) -> dict[str, Any]:
    # NOTE: validation of regs_per_thread/threads_per_cta/user_smem_b already happened
    # in the public wrapper; inputs here are canonicalized (int, int, finite float >= 0).

    cap = get_arch_capability(device)
    warps_per_cta = int(math.ceil(threads_per_cta / float(cap.warp_size)))
    smem_cta_limit_b = float(cap.max_smem_per_cta_kb) * 1024.0
    smem_sm_limit_kb = _effective_smem_kb(device, cap.physical_smem_per_sm_kb)
    smem_sm_limit_b = smem_sm_limit_kb * 1024.0
    regfile_kb = _require_pos_finite(getattr(device, "regfile_per_sm_kb", 256.0), "regfile_per_sm_kb")
    if cap.vendor == "nvidia" and regfile_kb > 256.0:
        raise ValueError(f"regfile_per_sm_kb ({regfile_kb}) exceeds NVIDIA {cap.arch} physical limit (256.0 KiB/SM)")
    reg_file_words = int(regfile_kb * 1024.0 / 4.0)

    # Physical SMEM allocation per CTA (user SMEM + architecture reserved SMEM, rounded to allocation granularity)
    gran_b = max(1, int(cap.smem_alloc_granularity_bytes))
    res_b = max(0, int(cap.smem_reserved_per_cta_bytes))
    user_smem_int = int(math.ceil(user_smem_b))
    if user_smem_int == 0 and res_b == 0:
        allocated_smem_b = 0
    else:
        raw_alloc = user_smem_int + res_b
        allocated_smem_b = ((raw_alloc + gran_b - 1) // gran_b) * gran_b

    # Non-CUDA / unsupported occupancy backends: never fabricate CUDA occupancy numbers!
    if not cap.occupancy_model_supported:
        smem_infeasible = bool(user_smem_b > smem_cta_limit_b or allocated_smem_b > smem_sm_limit_b)
        thread_infeasible = bool(threads_per_cta > cap.max_threads_per_cta)
        infeasible = smem_infeasible or thread_infeasible
        reason = None
        if thread_infeasible:
            reason = f"threads/CTA ({threads_per_cta}) > backend limit ({cap.max_threads_per_cta})"
        elif smem_infeasible:
            reason = f"CTA SRAM ({user_smem_b / 1024.0:.2f} KiB) > backend limit ({cap.max_smem_per_cta_kb:.1f} KiB)"
        return {
            "occupancy_model_supported": False,
            "occupancy_model": "unsupported_non_cuda_backend",
            "quantized_regs_per_thread": regs_per_thread,
            "allocated_regs_per_warp": None,
            "warps_per_cta": warps_per_cta,
            "smem_bytes_per_cta": user_smem_int,
            "allocated_smem_bytes_per_cta": allocated_smem_b,
            "smem_kb_per_cta": round(user_smem_b / 1024.0, 4),
            "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
            "smem_limit_per_sm_kb": round(smem_sm_limit_kb, 1),
            "max_ctas_by_warps": None,
            "max_ctas_by_regs": None,
            "max_ctas_by_smem": 0 if smem_infeasible else None,
            "max_ctas_by_hw_limit": cap.max_ctas_per_sm,
            "resident_ctas_per_sm": 0 if infeasible else None,
            "active_warps_per_sm": None,
            "max_warps_per_sm": cap.max_warps_per_sm,
            "occupancy_pct": None,
            "limiting_resource": "smem_cta_limit" if smem_infeasible else ("thread_hw_limit" if thread_infeasible else "unsupported_backend"),
            "limiting_resources": ["smem_cta_limit"] if smem_infeasible else (["thread_hw_limit"] if thread_infeasible else ["unsupported_backend"]),
            "next_reg_cliff_down": None,
            "infeasible": infeasible,
            "infeasible_reason": reason,
            "evidence": "UNAVAILABLE",
            "assumptions": [f"CUDA/CDNA SM occupancy model does not apply to vendor={cap.vendor!r}, arch={cap.arch!r}."],
        }

    # Compute every resource dimension independently first
    thread_over = threads_per_cta > cap.max_threads_per_cta
    reg_hw_over = regs_per_thread > cap.max_regs_per_thread_hw
    smem_cta_over = user_smem_b > smem_cta_limit_b

    max_ctas_by_warps = 0 if thread_over else (cap.max_warps_per_sm // max(1, warps_per_cta))
    max_ctas_by_hw = cap.max_ctas_per_sm

    if smem_cta_over:
        max_ctas_by_smem: int | None = 0
    elif allocated_smem_b == 0:
        max_ctas_by_smem = None
    else:
        max_ctas_by_smem = int(smem_sm_limit_b // allocated_smem_b)

    if reg_hw_over:
        q_regs = regs_per_thread
        alloc_regs_w: int | None = None
        max_ctas_by_regs = 0
    else:
        alloc_regs_w = allocated_regs_per_warp(regs_per_thread, cap)
        q_regs = min(cap.max_regs_per_thread_hw, alloc_regs_w // max(1, cap.warp_size))
        max_ctas_by_regs = _ctas_by_regs_for_logical(regs_per_thread, warps_per_cta, reg_file_words, cap)

    # Assemble active finite resource caps (never falsely blaming SMEM when user_smem == 0!)
    active_caps: dict[str, int] = {
        "warps": max_ctas_by_warps,
        "registers": max_ctas_by_regs,
        "cta_limit": max_ctas_by_hw,
    }
    if max_ctas_by_smem is not None:
        active_caps["smem"] = max_ctas_by_smem

    resident_ctas = min(active_caps.values())
    if thread_over or reg_hw_over or smem_cta_over:
        resident_ctas = 0

    # Determine primary and tied limiting resources cleanly
    hard_limiters: list[str] = []
    if thread_over:
        hard_limiters.append("thread_hw_limit")
    if reg_hw_over:
        hard_limiters.append("reg_hw_limit")
    if smem_cta_over:
        hard_limiters.append("smem_cta_limit")

    if hard_limiters:
        limiting_resources = hard_limiters
        limiting = hard_limiters[0]
    else:
        limiting_resources = [k for k, v in active_caps.items() if v == resident_ctas]
        limiting = limiting_resources[0]

    active_warps = resident_ctas * warps_per_cta
    occ_pct = min(100.0, 100.0 * float(active_warps) / float(max(1, cap.max_warps_per_sm)))

    # Exact next_reg_cliff_down: highest logical r in [1, min(regs_per_thread - 1, max_regs_hw)] unlocking >= resident_ctas + 1
    # ONLY if ALL non-register limits allow resident_ctas + 1!
    next_reg_cliff: int | None = None
    non_reg_caps = [max_ctas_by_warps, max_ctas_by_hw]
    if max_ctas_by_smem is not None:
        non_reg_caps.append(max_ctas_by_smem)
    other_cap = 0 if (thread_over or smem_cta_over) else min(non_reg_caps)
    target_ctas = resident_ctas + 1
    if other_cap >= target_ctas and max_ctas_by_regs == resident_ctas:
        upper_r = min(regs_per_thread - 1, cap.max_regs_per_thread_hw)
        for cand_r in range(upper_r, 0, -1):
            if _ctas_by_regs_for_logical(cand_r, warps_per_cta, reg_file_words, cap) >= target_ctas:
                next_reg_cliff = cand_r
                break

    infeasible = resident_ctas <= 0
    infeasible_reason: str | None = None
    if thread_over:
        infeasible_reason = f"threads/CTA ({threads_per_cta}) > {cap.arch} hardware limit ({cap.max_threads_per_cta})"
    elif reg_hw_over:
        infeasible_reason = f"regs/thread ({regs_per_thread}) > {cap.arch} hardware limit ({cap.max_regs_per_thread_hw})"
    elif smem_cta_over:
        infeasible_reason = (
            f"CTA SMEM ({user_smem_int} B = {user_smem_b / 1024.0:.2f} KiB) > "
            f"{cap.arch} per-CTA opt-in limit ({int(smem_cta_limit_b)} B = {cap.max_smem_per_cta_kb:.1f} KiB)"
        )
    elif infeasible:
        infeasible_reason = (
            f"0 resident CTAs/SM (limited by {', '.join(limiting_resources)}; "
            f"user_smem={user_smem_int} B, alloc_smem={allocated_smem_b} B, regs={q_regs})"
        )

    evidence = "DERIVED" if cap.vendor == "nvidia" else "ESTIMATED"
    assumptions = (
        [
            f"NVIDIA static homogeneous warp model ({cap.sm_subpartitions} subpartitions, {cap.reg_alloc_granularity_per_warp} regs/warp gran, "
            f"{res_b} B reserved SMEM/CTA, {gran_b} B SMEM gran, max carveout {smem_sm_limit_kb:.0f} KiB/SM).",
            "Does not model dynamic setmaxnreg reallocation, cluster co-scheduling, barriers, or TMEM allocation.",
        ]
        if cap.vendor == "nvidia"
        else [
            f"Approximate AMD {cap.arch} SIMD-level VGPR + LDS model (ignores SGPR/AGPR split and LDS bank/granularity details)."
        ]
    )

    return {
        "occupancy_model_supported": True,
        "occupancy_model": "nvidia_4subp_static" if cap.vendor == "nvidia" else "amd_cdna_approximate",
        "quantized_regs_per_thread": q_regs,
        "allocated_regs_per_warp": alloc_regs_w,
        "warps_per_cta": warps_per_cta,
        "smem_bytes_per_cta": user_smem_int,
        "allocated_smem_bytes_per_cta": allocated_smem_b,
        "smem_kb_per_cta": round(user_smem_b / 1024.0, 4),
        "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
        "smem_limit_per_sm_kb": round(smem_sm_limit_kb, 1),
        "max_ctas_by_warps": max_ctas_by_warps,
        "max_ctas_by_regs": max_ctas_by_regs,
        "max_ctas_by_smem": max_ctas_by_smem,
        "max_ctas_by_hw_limit": max_ctas_by_hw,
        "resident_ctas_per_sm": resident_ctas,
        "active_warps_per_sm": active_warps,
        "max_warps_per_sm": cap.max_warps_per_sm,
        "occupancy_pct": round(occ_pct, 1),
        "limiting_resource": limiting,
        "limiting_resources": limiting_resources,
        "next_reg_cliff_down": next_reg_cliff,
        "infeasible": infeasible,
        "infeasible_reason": infeasible_reason,
        "evidence": evidence,
        "assumptions": assumptions,
    }


def compute_littles_law_hiding(
    in_flight_bytes_per_sm: float,
    device: GPU,
    *,
    memory_tier: str = "hbm",
    active_sms: int | None = None,
) -> dict[str, Any]:
    """Check Little's Law necessary average in-flight byte condition per active SM.

    `Required_InFlight_Bytes_Per_SM = (BW_tier / N_active_SM) * Latency_tier`

    Note: Satisfying this average in-flight threshold is a *necessary* analytical condition
    for bandwidth saturation (`meets_estimated_inflight_requirement: bool | None`, where `None`
    indicates `available=False` / `UNAVAILABLE` tier bandwidth), NOT a guarantee of full latency
    hiding (`latency_hidden` is always `None` without stall/dependency evidence).

    Caching: memoized on `(inflight_bytes, device, tier, active_sms)` — schedule search
    repeats identical combinations thousands of times. Validation runs on every call;
    the returned dict is a fresh shallow copy (all values are immutable scalars).
    """
    inflight_b = _require_nonneg_finite(in_flight_bytes_per_sm, "in_flight_bytes_per_sm")
    tier = str(memory_tier).strip().lower()
    if tier not in ("hbm", "dram", "l2"):
        raise ValueError(f"memory_tier must be one of ('hbm', 'dram', 'l2'), got {memory_tier!r}")
    return dict(_compute_littles_law_hiding_cached(inflight_b, device, tier, active_sms))


@functools.lru_cache(maxsize=8192)
def _compute_littles_law_hiding_cached(
    inflight_b: float,
    device: GPU,
    tier: str,
    active_sms: int | None,
) -> dict[str, Any]:
    # NOTE: `inflight_b` and `tier` already validated by the public wrapper.
    sm_total = _require_pos_int(getattr(device, "sm_count", 0), "device.sm_count")
    n_sm = _require_pos_int(active_sms, "active_sms") if active_sms is not None else sm_total
    if n_sm > sm_total:
        raise ValueError(f"active_sms ({n_sm}) exceeds device.sm_count ({sm_total})")
    cap = get_arch_capability(device)

    if tier == "l2":
        raw_l2 = getattr(device, "l2_bw_gbs", None)
        l2_val: float | None = None
        if raw_l2 is not None and not isinstance(raw_l2, bool):
            try:
                cand_l2 = float(raw_l2)
                if math.isfinite(cand_l2) and cand_l2 > 0.0:
                    l2_val = cand_l2
            except (TypeError, ValueError):
                l2_val = None
        if l2_val is None:
            return {
                "memory_tier": "l2",
                "available": False,
                "bw_per_sm_gbs": None,
                "est_latency_ns": round(float(cap.est_l2_latency_ns), 1),
                "required_inflight_bytes_per_sm": None,
                "actual_inflight_bytes_per_sm": round(inflight_b, 1),
                "hiding_ratio": None,
                "raw_hiding_ratio": None,
                "meets_estimated_inflight_requirement": None,
                "latency_hidden": None,
                "evidence": "UNAVAILABLE",
                "note": "Device profile has no positive `l2_bw_gbs`; refusing to substitute DRAM bandwidth.",
            }
        bw_bps = l2_val * 1e9
        lat_s = _require_pos_finite(cap.est_l2_latency_ns, "est_l2_latency_ns") * 1e-9
    else:
        bw_bps = _require_pos_finite(getattr(device, "BW", None), "device.BW")
        lat_s = _require_pos_finite(cap.est_dram_latency_ns, "est_dram_latency_ns") * 1e-9

    bw_per_sm = bw_bps / float(n_sm)
    required_b = bw_per_sm * lat_s
    ratio = inflight_b / required_b
    meets_req = bool(ratio >= 1.0 or math.isclose(inflight_b, required_b, rel_tol=1e-12, abs_tol=0.0))
    return {
        "memory_tier": tier,
        "available": True,
        "active_sms": n_sm,
        "bw_per_sm_gbs": round(bw_per_sm / 1e9, 2),
        "est_latency_ns": round(lat_s * 1e9, 1),
        "required_inflight_bytes_per_sm": round(required_b, 2),
        "actual_inflight_bytes_per_sm": round(inflight_b, 2),
        "hiding_ratio": round(min(1.0, ratio), 3),
        "raw_hiding_ratio": round(ratio, 3),
        "meets_estimated_inflight_requirement": meets_req,
        "latency_hidden": None,
        "evidence": "ESTIMATED",
        "note": "Necessary Little's Law average in-flight condition using uncalibrated arch latency estimate; `latency_hidden` remains None because actual hiding depends on dependencies, MSHR slots, and skew.",
    }


def recommend_async_pipeline_note(device: GPU, num_stages: int, *, op_family: str = "attention") -> str:
    """Return a vendor- and ISA-accurate async pipeline note for `device.arch` and `op_family`."""
    stages = _require_pos_int(num_stages, "num_stages")
    cap = get_arch_capability(device)
    fam = str(op_family).strip().lower()
    l2_raw = getattr(device, "l2_bytes", 0.0)
    l2_str = f"{float(l2_raw) / 1e6:.0f} MB L2" if (isinstance(l2_raw, (int, float)) and math.isfinite(float(l2_raw)) and float(l2_raw) > 0.0) else "L2 cache"

    # Dispatch strictly by vendor first so AMD/TPU/Apple/CPU NEVER receive NVIDIA PTX notes!
    if cap.vendor == "nvidia":
        if cap.arch == "sm100":
            tmem_kb = float(getattr(device, "tmem_per_sm_kb", 256.0) or 256.0)
            tmem_txt = f"TMEM ({tmem_kb:.0f} KiB/SM)" if cap.has_tmem else "accumulator buffers"
            return (
                f"sm100 candidate warp specialization (`sm_100a`): {stages}-stage TMA async pipeline + "
                f"`tcgen05.mma` with {tmem_txt} and `setmaxnreg` producer/consumer split."
            )
        if cap.arch == "sm90":
            overlap_target = "SFU `exp2`/softmax" if fam == "attention" else "epilogue/TMA loads"
            return (
                f"sm90 candidate warp specialization (`sm_90a`): {stages}-stage TMA async pipeline + "
                f"`wgmma.mma_async` overlapped with {overlap_target} via `setmaxnreg` producer/consumer warpgroups."
            )
        if cap.arch == "sm120":
            return (
                f"sm120 async pipeline: {stages}-stage TMA (`cp.async.bulk.tensor`) + `mma.sync.aligned` "
                f"(no `wgmma`/`tcgen05`/TMEM on sm120; {cap.max_smem_per_cta_kb:.0f} KiB/CTA SMEM, "
                f"{cap.max_warps_per_sm} warps/SM, {cap.max_ctas_per_sm} CTAs/SM cap; exploit {l2_str})."
            )
        if cap.has_cp_async:
            overlap_target = "SFU/softmax" if fam == "attention" else "epilogue/accumulator"
            return (
                f"{cap.arch} software pipeline: {stages}-stage `cp.async.cg.shared.global` (16B) + "
                f"`mma.sync.aligned` overlapped with {overlap_target} work."
            )
        return (
            f"{cap.arch} pipeline: {stages}-stage shared-memory staging ({cap.max_smem_per_cta_kb:.0f} KiB/CTA cap) + "
            f"`{cap.mma_atom('fp16')[0]}` (no `cp.async` on {cap.arch})."
        )

    if cap.vendor == "amd":
        return (
            f"{cap.arch} (ROCm/HIP) pipeline: {stages}-stage global->LDS staging ({cap.smem_banks} LDS banks, "
            f"{cap.max_smem_per_cta_kb:.0f} KiB cap) + `{cap.mma_atom('bf16')[0]}` with `s_waitcnt` scheduling."
        )
    if cap.vendor == "google":
        return (
            f"{cap.arch} (TPU) pipeline: {stages}-stage DMA->VMEM double/multi-buffered tiling + "
            f"`{cap.mma_atom('bf16')[0]}`."
        )
    if cap.vendor == "apple":
        return (
            f"{cap.arch} (Metal) pipeline: {stages}-stage threadgroup memory tiling ({cap.max_smem_per_cta_kb:.0f} KiB cap) + "
            f"`{cap.mma_atom('bf16')[0]}`."
        )
    if cap.vendor == "huawei":
        return (
            f"{cap.arch} (DaVinci) pipeline: {stages}-stage MTE->L1/L0 staging + `{cap.mma_atom('bf16')[0]}`."
        )
    if cap.vendor == "cpu":
        return f"{cap.arch} (CPU) cache-blocked microkernel tiling (L1/L2 register blocking; no GPU async pipeline)."
    return f"{cap.arch} (unknown backend): {stages}-stage on-chip SRAM buffer ({cap.max_smem_per_cta_kb:.0f} KiB cap); backend ISA unknown."
