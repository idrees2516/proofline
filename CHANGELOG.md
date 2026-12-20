# Changelog

All notable changes to Proofline are documented here.

## Unreleased

### Added
- **Quantized module-level dtypes now work end-to-end in `check`/`optimize`/`diff`**: the CLI
  has always advertised `--dtype fp8|int8|w8a16|w4a16`, but `analyze` rejected them
  (`Unsupported dtype`) or, for `int8`, silently produced empty zero-op reports after the
  trace aborted on float-only ops (LayerNorm `mean`, softmax, SDPA). Now:
  - `fp8` traces at `torch.float8_e4m3fn` (1 B/elem, FP8 tensor-core rate),
  - `w4a16`/`w8a16` trace activations at FP16 (weight-only-quant semantics per `GPU.peak_flops`),
  - `uint8`/`qint8` aliases accepted, and non-float whole-module traces fail fast with an
    actionable message (module-level W4A8 rate modeling: use `--dtype fp8`, whose sm89
    `F_fp8 == F_int8` rate equals the INT8 tensor-core rate, or the LLM `--quant` flow)
    instead of emitting a bogus zero report,
  - integer/FP8 parameter re-priming (`custom_ops._prime_meta`) keeps `nn.Parameter`
    identity with `requires_grad` forced off for non-differentiable dtypes.
- **CPU-side profiling hot-path memoization**: `get_arch_capability`, `compute_sm_occupancy`,
  `compute_littles_law_hiding`, `_simulate_smem_bank_conflict_way`, `_simulate_l2_swizzle_reuse`,
  and `_simulate_stream_k_partitions` are now memoized on their immutable inputs (validation
  and error behavior unchanged; returned containers are fresh objects). `proofline optimize`
  on the quickstart transformer drops from ~2.7 s to ~1.0 s in-process (~2.7x) with identical
  output; schedule search sees the same device/object repeated tens of thousands of times.

## v2.1.0

### Added
- **General-Purpose Auto-Optimization Loop (`proofline/autoloop.py`, `proofline autoloop`, `proofline_autoloop` MCP)**:
  - `calibrate_for_autoloop`: Live single-GPU hardware calibration helper measuring sustained compute (`TFLOP/s`), memory bandwidth (`GB/s`), eager launch overhead (`tau_eager`), and CUDA Graph launch overhead (`tau_graph`) for closed-loop optimization.
  - `OnlineResidualCalibrator`: Online regime-bucketed / scale / affine residual calibrator with leave-one-out (LOO) error tracking that adapts zero-GPU analytical latency estimates to live measured workloads.
  - `prune_and_rank_candidates`: Zero-GPU feasibility pruning (SMEM/register/memory budget) and Pareto candidate ranking before spending GPU benchmark time.
  - `diagnose_optimization_gap`: Decomposes measured-vs-floor latency gaps across hardware/compiler evidence and evaluates patience-based stopping criteria (`target_efficiency`, `min_headroom`).
  - `OptimizationSession` & `format_autoloop_report`: Stateful multi-round hypothesis/verify/promote optimization controller (`init`, `prune`, `diagnose`, `eval`) integrating paired benchmarking, FP32 numerical parity gates, and 95% bootstrap confidence intervals.
- **Operator Numerical Error Locator (`proofline/error_locator.py`, `proofline locate-error`, `proofline_locate_error` MCP, plus callable/state isolation hardening in `proofline/bench.py`)**:
  - `locate_operator_error` & `format_error_localization_report`: Pinpoints which layer/operator and root cause drives numerical discrepancies between reference and candidate PyTorch modules or custom kernels.
  - Exact output witness comparison covering finite/nonfinite divergences, extended-precision `Fraction` tolerance checks (`longdouble`/`clongdouble`/`uint64`), structured NumPy padding views, storage aliasing, and C-primitive subclass guards.
  - Hook-based forward divergence tracing, causal FP32 layer substitution, counterfactual quantized-input controls (separating pure downstream precision amplification from genuine culprits), controlled root-cause probes (`TF32_MANTISSA_TRUNCATION`, `NONFINITE_NAN_OR_OVERFLOW`, `PRECISION_ACCUM_OR_DTYPE_LOSS`, `NONDETERMINISM_OR_RACE`, `SEMANTIC_OR_FORMULA_BUG`), and optional static PTX/ULP round-off cross-checks.
- **End-to-End Verification**:
  - Added comprehensive test coverage in `tests/test_v21_autoloop.py` (207/207 zero-GPU repository tests passing across Python 3.10–3.12) and live CUDA validation on NVIDIA A100-SXM4-80GB (`calibrate_for_autoloop`, `OptimizationSession` `1.55x` SDPA promotion, `OnlineResidualCalibrator` MAPE `96.88% -> 3.68%`, and `locate_operator_error` TF32/FP16 overflow/causal BF16 substitution).

### Changed
- Expanded CLI to 15 task-oriented subcommands (`+ autoloop`, `+ locate-error`) and MCP server to 14 tools (`+ proofline_autoloop`, `+ proofline_locate_error`).

## v2.0.0

### Added
- **Hardware Evidence Reconciliation Loop (`proofline/hw_evidence.py`, `proofline gap --ncu-csv/--sass/--inductor-cache`, `proofline_reconcile` MCP)**:
  - `parse_ncu_csv`: Parses Nsight Compute `ncu --csv` (both `--page details` long format and `--page raw` wide tables with unit normalization) into `MEASURED` duration, occupancy, registers, SMEM, SM/DRAM throughput, L1/L2 hit rates, global load sectors/req, SMEM bank conflicts, and warp stall distributions.
  - `parse_sass_dump`: Parses `cuobjdump --dump-sass` / `nvdisasm` disassembly into `COMPILED` local-memory spill (`LDL`/`STL`) detection, `LDG`/`STG` 128b/256b vectorization share, `LDGSTS`/TMA, Tensor Core MMA, SFU (`MUFU.*`), and operand register lower bounds.
  - `inspect_inductor_cache`: Recursively inspects TorchInductor debug directories and `.triton/cache` trees (zero-GPU file parsing by default; optional `cuobjdump` cubin disassembly), linking `output_code.py` kernels and PyTorch source lines to compiled Triton JSON metadata, `.ptx`, `.sass`, and `ptxas` logs.
  - `reconcile_hardware_evidence`: Cross-checks Proofline predictions against NCU/SASS/Inductor/`ptxas` evidence (`CONFIRMED`, `REFUTED`, `WARN`, `UNVERIFIED`).
- **Non-GEMM Low-Level Schedule Solvers (`proofline/non_gemm_solvers.py`, `proofline schedule`, `proofline_schedule` MCP, auto-wired in `optimize_module`)**:
  - `solve_attention_schedule`: FlashAttention / GQA / MQA / DeepSeek MLA / FlashDecoding `split_kv` / Paged KV solver modeling `(Br, Bc, num_warps, num_stages, split_kv)`, SMEM caps, XOR swizzle, register occupancy, SFU `exp2` (`MUFU.EX2`) vs MMA throughput ratio, and causal diagonal imbalance.
  - `solve_moe_grouped_gemm_schedule`: Compares `persistent_grouped_gemm`, `padded_batched_gemm`, and `per_expert_loop` under explicit or analytically skewed expert routing histograms.
  - `solve_fused_reduction_schedule`: Solves exact `persistent_register` vs `persistent_smem` vs `looped_two_pass` crossovers for `rmsnorm`, `layernorm`, `softmax`, `cross_entropy`, and `rmsnorm_residual_rope` with 16B vectorization and small-batch `split_row` support.
- **Paired Idle-GPU Benchmark & FP32 Parity Gate (`proofline/bench.py`, `proofline bench`, `proofline_bench` MCP)**:
  - Runs pre-timing same-dtype & FP32 numerical parity verification, idle-GPU checks, `2x L2` cache flushes on CUDA, interleaved A/B & B/A paired sampling, and deterministic 2000-resample paired 95% bootstrap CIs (`FASTER` / `SLOWER` / `INCONCLUSIVE_NOISE` / `PARITY_FAILED` / `REGRESSION_EXCEEDED`).
  - `attach_bench_to_plan` upgrades `optimize_module` provenance strictly from `UNMEASURED` to `MEASURED` when parity passes.
- **Interactive Offline HTML Visualizers (`render_optimize_html_report`, `render_blueprint_html_report`, `--html` on `optimize` & `blueprint`)**:
  - Zero-dependency interactive HTML/SVG reports featuring counterfactual effort-vs-latency Pareto bars, exact architecture register-occupancy cliff curves, 32-bank SMEM naive vs CuTe XOR-swizzle visualizers, Sequential-vs-Persistent-Megakernel boundary timelines, kernel latency/resource charts, and hardware reconciliation tables.
- **Inter-Kernel Boundary & Persistent Megakernel Analyzer (`proofline/megakernel.py`, wired into `optimize_module` & `render_optimize_html_report`)**:
  - `analyze_inter_kernel_boundaries` decomposes sequential inter-kernel boundary tax (CUDA Graph/eager launches, dependent grid-drain/L2 barriers, internal SM tail-wave bubbles, and Roofline-conserving `Store-activations || Load-next-weights` overlap & L2 handoff) against persistent megakernel atomic tile-sync overhead and falsifiable SMEM/register-union walls (`P4_persistent_megakernel`, strictly floored at `T_abs_floor_us`).
- **Layered Low-Level GPU Optimization Stack (`arch_specs.py`, `layout_analyzer.py`, `schedule_solver.py`, `ptx_perf.py`, `optimizer.py`)**:
  - Architecture-specific ISA & occupancy modeling (`sm75`–`sm120`, `cdna3`/`cdna4`, Apple, TPU, DaVinci, x86 CPU), including calibrated `sm120` RTX 5090 limits (`100 KiB/SM`, `99 KiB/CTA` opt-in, `48 warps/SM`, `24 CTAs/SM`, TMA + `mma.sync.aligned`, no `wgmma`/`tcgen05`/TMEM).
  - Exact 32-bank SMEM padding & CuTe `Swizzle<B,M,S>` verification, competitive GEMM/1x1-Conv schedule search (`data_parallel`, `split_k_two_stage`, exact $O(n_c)$ `stream_k_persistent`, `warp_specialized_persistent`), lossless rational Z3 schedule feasibility checks, and static PTX/ptxas/Inductor performance audits.

### Changed
- Standardized positioning around zero-GPU Roofline profiling, low-level kernel optimization, hardware evidence reconciliation, CPU CI PR gating, and practical Z3 constraint-conflict/counterexample checks (retaining `proofs/*.lean` as an optional algebraic-model reference).
- Expanded CLI to 13 task-oriented subcommands and MCP server to 12 tools.

## v1.9.0

- Added joint forward + backward fusion blueprints (`--backward`), activation rematerialization (`--recompute auto|store_all|recompute_cheap`, `--mem-budget-mb`), compact FlashAttention LSE saves, critical-path `dX` vs parallel `dW` scheduling, and `verify-ptx` static/symbolic PTX & Triton verification.
