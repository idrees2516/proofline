[English](README.md) · 简体中文

# Proofline

**零 GPU 的 PyTorch / HuggingFace 大模型 / GGUF / ONNX Roofline 性能分析与底层 GPU 优化规划工具——几秒内算清显存与 `$/1M tok` 多卡选型、综合分块/CuTe Swizzle/Split-K/Stream-K 调度方案、静态审计 PTX/`ptxas`，并在免费 CPU CI 上拦截延迟退化。**

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml/badge.svg)](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml)

在花几天手写 Triton/CUDA 核或上卡烧预算之前，**Proofline** 完全在 CPU 上解析 PyTorch `nn.Module`（`FakeTensorMode` + 零显存 `meta` 张量）、HuggingFace `config.json` / `safetensors` 头部、`.gguf` 头部与 `.onnx` 计算图，直接给出瓶颈归因、核函数/Warp/SMEM/PTX 分层优化方案、SLO 吞吐与硬件成本横评、可复制运行的 `vLLM`/`SGLang`/`llama.cpp` 启动命令、离线交互式 HTML 报告、PR 回归对比表，以及可选的 Z3 约束冲突与反例检索。

## 快速上手

**1. 零权重下载完成多卡选型、`$/1M tok` 排序，并生成直接可跑的部署命令：**

```bash
proofline fit deepseek-v3 --gpu 8xb200 --quant fp8 --compare-gpus 8xh200,8xb200,8xmi355x
```

实际输出（精确建模 MLA `kv_lora_rank=512+64` 与前 3 层 Dense + 58 层 MoE）：

```text
[Fit] DeepSeek-V3-671B on 8xB200 (FP8/KV-FP8, L0=4096, gen=512, SLO: TTFT<=1000ms, TPOT<=50ms)
  VRAM weights=624.94 GiB | KV/seq=154.41 MiB | TP=8 DP=1 | fits=True | mode=colocated
  Goodput=152649.7 out tok/s | Cost=$0.0801/1M out tok (fleet $44.00/hr)

[Serving Economics Ranking]
Device               GPUs   SLO?       Mode   Out(tok/s)     $/1M out
----------------------------------------------------------------------
MI355X                  8    yes  colocated   149150.4       0.0670
B200                    8    yes  colocated   152649.7       0.0801
H200                    8    yes  colocated    63492.8       0.1190

[Ready-to-Run Commands]
  vLLM     : vllm serve deepseek-v3 --tensor-parallel-size 8 --max-model-len 4608 --max-num-seqs 4446 --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-chunked-prefill --quantization fp8 --kv-cache-dtype fp8 --enable-expert-parallel
  SGLang   : python -m sglang.launch_server --model-path deepseek-v3 --tp 8 --context-length 4608 --mem-fraction-static 0.88 --chunked-prefill-size 8192 --quantization fp8 --kv-cache-dtype fp8_e5m2 --ep-size 8
  llama.cpp: llama-server -m deepseek-v3-FP8.gguf -c 4608 --parallel 16 -fa on -ngl 999 -ctk q8_0 -ctv q8_0
```

**2. 一键体检或底层优化 PyTorch 模块、HuggingFace `config.json`、`.gguf` 或 `.onnx`（支持 HTML 报告与 Triton 脚手架）：**

```bash
proofline check examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --advise --html report.html
proofline optimize examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --depth warp --emit-triton
proofline check ./my-model/config.json --gpu h200 --quant fp8
proofline check ./model.onnx --gpu rtx5090_measured
```

**3. 在免费 CPU CI 上做架构/算子 PR 性能门禁（延迟退化超 5% 自动 `exit 1`）：**

```bash
proofline diff examples/quickstart_models.py:mlp_block examples/quickstart_models.py:transformer_block \
  --input 1,256,512 --gpu rtx5090_measured --markdown --fail-on-regression 5
```

**在 CPU 上复现两个性能问题**

克隆仓库后，在根目录执行 `python -m pip install -e .`，然后运行以下示例。

```bash
python -m examples.expert_roofline --rows 144 192 800
proofline diff examples/mask_variants.py:MaskedFill examples/mask_variants.py:Where --input 1,32,2048,2048 --dtype bf16 --markdown
```

- **同一专家在两款卡上的瓶颈不同。** 假设权重从显存读入，[BF16 单专家示例](examples/expert_roofline.py) 在 192 行时的算术强度为 181.89 FLOP/B。代入[两款 RTX PRO 6000 的持续实测速率](https://github.com/EfficientMoE/MoE-Infinity/issues/307#issuecomment-6730700148)，Max-Q 的计算项较大，Server 的带宽项较大。这组估算不包括路由、启动开销和中间缓冲读写。
- **模型估时相同，实测可能不同。** [两种掩码写法](examples/mask_variants.py) 在阶段模型中耗时相近。部分 eager 后端执行非原地 `masked_fill` 时会额外复制输入，见 [PyTorch 实例](https://github.com/pytorch/pytorch/issues/207404)。check 和 diff 会提示这一风险，估算中不收取固定的复制开销。

已有 `torch.profiler` 导出的 Chrome trace 时，运行 `proofline gap --from-trace trace.json`。输出的 `device_to_device_copies` 只统计明确标注的 GPU 设备内复制。每步忙碌时间取复制区间的并集，独占时间再扣除与其他 GPU 活动重叠的部分。两者已包含在 GPU 忙碌时间内。事件数和载荷字节统计整个选定窗口，遇到截断或缺失大小时字节返回 null。具体来自哪个算子仍需核对时间线，由计算内核执行的复制可能没有独立的 memcpy 事件。

**Python API：**

```python
from proofline import (
    GPU_PRESETS,
    analyze,
    compare_serving_economics,
    dag_from_torch_module,
    deepseek_v3_config,
    emit_launch_configs,
    prove_lower_bound_z3,
)
from examples.quickstart_models import transformer_block

gpu = GPU_PRESETS["rtx5090_measured"]
rep = analyze(transformer_block(), (1, 256, 512), gpu, dtype="bf16")
z3_cert = prove_lower_bound_z3(dag_from_torch_module(transformer_block(), (1, 256, 512), dtype="bf16", gpu=gpu), gpu)
econ = compare_serving_economics(deepseek_v3_config(), ["8xh200", "8xb200", "8xmi355x"], quant="fp8")
cmds = emit_launch_configs(deepseek_v3_config(), "8xh200", quant="fp8")
```

## 实际项目优化

### CleanJepa · 哪些 token 需要跑最后一层 MLP？

在 [CleanJepa 的 I-JEPA 预测器](https://github.com/HappyFox001/CleanJepa/blob/97e4fd019b5c19a0cd86b15426fa566746a8821e/cleanjepa/models/masked_predictor.py#L186-L209)里，4 个目标块分别对同一组上下文做 attention。最后一次 attention 残差相加后，只有目标 token 参与损失计算。补丁让上下文 token 跳过最后的 MLP，同时省去拼接前的一次上下文复制。

| 测量范围 | 结果 |
| --- | --- |
| 预测器前向，Proofline 估算 | 1,108.2 → 1,030.5 GFLOP |
| 预测器前后向，RTX 5090 实测 | 配对耗时降幅的中位数为 4.61%（100 对，95% CI 2.69%–6.60%） |
| 完整训练步，RTX 5090 实测 | 正反两种运行顺序下，峰值显存分配均减少 309.4 MiB |

[PR #258 的基准测试](https://github.com/HappyFox001/CleanJepa/pull/258)使用 BF16 AMP，batch size 为 128，每个样本有 64 个上下文 token，每个目标块有 32 个 token。整步耗时受运行顺序影响，4.61% 只适用于预测器。

<details>
<summary>在 CPU 上复现前向计算量估算</summary>

安装 Proofline 和 CleanJepa 的依赖后，在 CleanJepa 仓库根目录分别用 [97e4fd0](https://github.com/HappyFox001/CleanJepa/commit/97e4fd019b5c19a0cd86b15426fa566746a8821e) 和 [56acea8](https://github.com/HappyFox001/CleanJepa/commit/56acea83009b092171c91e208c8393de5b07d950) 两个版本运行以下代码。

```python
import torch
from cleanjepa.models import MaskedPredictor
from proofline import GPU_PRESETS, analyze

model = MaskedPredictor(
    num_tokens=196, enc_dim=768, pred_dim=384, depth=6, heads=12,
    pos_embed_type="sincos", norm_eps=1e-6, independent_targets=True,
)
ctx = torch.empty(128, 64, 768)
ctx_idx = torch.arange(64).expand(128, -1)
targets = torch.arange(64, 192).reshape(1, 4, 32).expand(128, -1, -1)
report = analyze(model, (ctx, ctx_idx, targets), GPU_PRESETS["rtx5090_measured"], dtype="bf16")
assert report["ok"], report["error"]
print(round(report["W_GFLOP"], 1))
```

</details>

## 命令入口与多格式前端

Proofline 提供 15 个面向任务的动词子命令（同时 100% 向下兼容全部历史 `--model` / `--llm` 扁平参数）：

| 子命令 | 用途 | 支持对象 |
| --- | --- | --- |
| `proofline check <target>` | 一键诊断延迟下界、显存、瓶颈、`--advise`（仅 PyTorch 支持 `--backward`）、`--formal-z3` 与 `--html` | PyTorch `file.py:Class(k=v)`、HF `config.json`/目录/仓库（`--online`）、LLM 预设、`.gguf`、`.onnx` |
| `proofline fit <target>` | 算卡数（如 `4xh200`）、量化扫描、MoE 卸载、SLO 吞吐、`$/1M tok`、PD 分离与启动命令 | LLM 预设、HF `config.json`/目录/仓库、`.gguf` |
| `proofline diff <A> <B>` | 双模型或双硬件（`--gpu-b`）并排对比、PR Markdown 表格、`--fail-on-regression PCT` | 任意 `check` 对象 |
| `proofline gap [target]` | 实测校准记分卡（`--scorecard`）、TorchInductor 融合断层对比（`--inductor-code`）、Chrome Trace 归因（`--from-trace`），以及真实硬件证据对账（`--ncu-csv`、`--sass`、`--inductor-cache`、`--ptxas-log`） | PyTorch 模型 / profiler JSON / NCU CSV / SASS / Inductor 缓存 |
| `proofline plan <target>` | `--mode lora`（LoRA/QLoRA）、`grpo`（RLVR 后训练）、`diffusion`（多步去噪/CFG）、`train`（6 阶段训练饱和）、`parallel`（6D 并行推荐）、`fuse`（融合蓝图，`--backward`） | PyTorch 模块、LLM 预设、HF `config.json` |
| `proofline blueprint <target> --input SHAPE` | 零 GPU 启发式融合蓝图规划器：2D SRAM Halo 分块、Min-Cut L2 粗尺度割边、FlashAttention/FlashDecoding（`Br, Bc, split_kv, GQA`）、Eval 静态缓存（`Cached 2D FFT`）、`--backward` 前反向联合 `dX`/`dW` 拆解与激活重计算、`--html` 交互报告、Mermaid 拓扑与成对 `torch.autograd.Function` 任务单 | 可追踪 PyTorch `nn.Module`（`file.py:Class`） |
| `proofline optimize <target> --input SHAPE` | 分层底层 GPU 优化规划器（`--depth graph\|kernel\|warp\|instruction`）：张量步长/16B 向量化与 32B Warp 合并、32-bank SMEM 填充与 CuTe XOR Swizzle、GEMM/1x1-Conv + Attention/归约调度搜索、跨核边界与持久 Megakernel 分析（`P0..P4`）、寄存器悬崖 Occupancy、`--html` 交互图表、`--z3`、`--emit-triton`，以及 `--ptx` / `--ptxas-log` / `--ncu-csv` / `--sass` / `--inductor-cache` / `--from-trace` 对账 | 可追踪 PyTorch `nn.Module`（`file.py:Class`） |
| `proofline schedule <family>` | 独立零 GPU 底层调度求解器：支持 `attention`（FA/GQA/MLA/Paged-KV/split-KV + SFU `exp2` 占比）、`moe`（Grouped GEMM 路由偏斜）、`reduction`（RMSNorm/LayerNorm/Softmax/CE 持久驻留与两趟归约拐点）与 `gemm` | 独立算子形状与路由分布参数 |
| `proofline bench <A> <B> --input SHAPE` | 可选配对空卡（或 CPU）实测门禁：测前同精度与 FP32 数值对拍、`2x L2` 缓存刷新、交替 A/B-B/A 95% Bootstrap 置信区间（`--fail-on-regression PCT`） | 任意两个已实例化 PyTorch 模型/函数 |
| `proofline autoloop <init\|prune\|diagnose\|eval>` | 面向通用优化的自动闭环引擎：零 GPU 可行性剪枝与 Pareto 排序、在线残差延迟校准、Roofline 差距归因与早停判定、有状态配对实测晋级会话 | PyTorch 基线/候选模型或调度 JSON |
| `proofline locate-error <A> <B> --input SHAPE` | 算子数值误差定位器：精确见证对拍、逐层 Hook 偏差追踪、FP32 因果替换与量化输入反事实对照、TF32/非有限/非确定性/公式错误归因探针及可选 PTX ULP 复核 | 任意两个已实例化 PyTorch 模型/函数（可选 `--ptx`） |
| `proofline verify-ptx <target>` | 静态/符号 PTX 与 Triton 规则审计：HB 屏障顺序、SMEM/TMA/`wgmma` 数据竞争、分支死锁、Z3 `int32`/循环/TMA 反例与归纳浮点舍入界，以及 `--perf` 静态 PTX 性能与 `--ptxas-log` 编译期寄存器/溢写审计（`--strict`、`--json`） | `.ptx` 文件或 `@triton.jit`（`file.py:kernel`） |
| `proofline lint-triton <fn>` | 上卡前静态审计 `@triton.jit` 核的 Roofline、SM 波次填充、SMEM 上限、2 的幂、原子操作与掩码 | `@triton.jit` 核函数（`file.py:kernel`） |
| `proofline calibrate` | `--measure` 15 秒实机标定、`--inspect <json>` 核验、`--submit <json>` 生成社区脱敏提交片段 | 本地 CUDA / MPS / CPU |
| `proofline mcp` | 纯标准库实现的 JSON-RPC 2.0 stdio MCP 服务，向编码代理暴露 14 个零显存诊断、蓝图、底层优化、非 GEMM 调度、硬件对账、实测门禁、自动优化闭环、误差定位与 PTX 审计工具 | Claude Code、Codex、Cursor、Antigravity |

融合蓝图、分层优化、非 GEMM 调度、配对实测、自动优化闭环与算子误差定位运行示例：

```bash
proofline blueprint examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --html bp.html
proofline optimize examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --depth instruction --z3 --emit-triton --html opt.html
proofline schedule attention --batch 1 --heads 32 --kv-heads 8 --q-len 1 --kv-len 8192 --head-dim 128 --gpu rtx5090_measured
proofline schedule moe --experts 64 --tokens 128 --top-k-experts 8 --hidden 4096 --ffn 14336 --skew 2.5 --gpu h200
proofline gap --ncu-csv ncu.csv --sass kernel.sass --inductor-cache .triton/cache
proofline bench baseline.py:Model candidate.py:Model --input 1,256,512 --dtype bf16 --fail-on-regression 2
proofline autoloop prune --baseline baseline.py:Model --candidates cand1.py:Model cand2.py:Model --input 1,256,512 --gpu rtx5090_measured
proofline locate-error baseline.py:Model candidate.py:Model --input 4,128,512 --dtype bf16
proofline verify-ptx kernel.ptx --arch sm_120 --perf --ptxas-log ptxas.log --strict
```

纯标准库多格式前端无需额外依赖包：
- **HuggingFace `config.json` 与 `safetensors`**（`load_hf_config`、`inspect_safetensors_header`）：零权重加载读取本地 `config.json`、模型目录、本地 HF 缓存或远程仓库（`--online`），以及 `.safetensors` / `.index.json` 头信息，覆盖 Dense/GQA、**MLA**（DeepSeek-V2/V3/R1、Kimi-K2）、**混合 Dense+MoE**（`first_k_dense_replace`、`moe_layer_freq`）、**滑窗注意力**（Gemma 2/3、Mistral）、混合 SSM/DeltaNet 与 **多模态 VLM**（`vision_config` + `text_config`）。
- **纯 Python ONNX 读取器**（`inspect_onnx_file`、`analyze_onnx_file`）：零 `onnx` 依赖直接解码 ONNX 二进制 protobuf，投影到统一 `ComputeDAG` 并计算 Roofline 与微架构五项约束。
- **GGUF 读取器**（`inspect_gguf_header`、`analyze_gguf_generation`、`advise_gguf_graph`）：零显存读取 `.gguf` 头与逐张量 GGML 量化格式。

## 核心下界与瓶颈诊断

在保持数学定义与数值精度不变的前提下，Proofline 输出三档硬件延迟下界：

| 下界 | 公式 / 模型 | 对应的优化目标 |
| --- | --- | --- |
| `T_abs_floor` | $\max(W_{\text{tot}}/F_{\text{eff}},\, Q_{\min}/B,\, S_{\text{crit}}\tau_{\text{graph}})$ | 跨层持久核 / SRAM 驻留理论下界（Hong–Kung I/O + 关键路径），基于显式 `(F_eff, B, tau)` 屋顶线/调度公理与固定 `(W, Q)`（代数等价重写见 `--canonical` 与 `--rewrite-opt`）。 |
| `T_stage_fwd` / `T_stage_train` | $\sum_{\ell} \max(W_\ell/F_{\text{eff}},\, Q_\ell/B,\, \tau_{\text{graph}})$ | 良好调优的 Triton / `torch.compile` + CUDA Graph 执行，融合逐元素/残差链并尊重张量依赖。 |
| `T_eager` | 阶段时间 $+ N_{\text{kernels}} \cdot \tau_{\text{eager}}$ | 未融合的 Eager PyTorch 调度参考线；与 `T_stage` 的差值即算子融合的剩余空间。 |

纯元数据视图算子（`view`、`reshape`、`permute`、`transpose`、`slice`、`unfold`、`chunk`）计为 `0 FLOP`、`0 B`、`0` 次启动，非连续内存拷贝会自动识别。

每个瓶颈标签直接对应明确的工程抓手：
- **`compute`**：减少 FLOPs 或提高算术强度；升级 Tensor Core / 切 FP8 直接见效。
- **`memory`**：融合算子并在 SRAM 内分块；单纯删减 MAC 几乎不降耗时。
- **`serial`**：缩短串行深度或跨循环步融合；单纯堆 TFLOP/s 收益极小。

## 安装方式

核心分析引擎（纯 CPU 可运行，无需 GPU 或 NumPy）：

```bash
pip install git+https://github.com/kongtou20070406/proofline.git
```

安装可选 Z3 约束冲突/反例检索与 SymPy 符号公式扩展：

```bash
pip install "proofline[formal] @ git+https://github.com/kongtou20070406/proofline.git"
```

## 内置硬件预设与实测校准记分卡

内置 **34 档主流硬件预设**（支持 `4xh200`、`8xb200`、`2xrtx5090_measured` 多卡写法及任意校准 `.json` 路径）：

| 预设名 | 厂商 / 架构 | SMs/核数 | 显存/统一内存 | L2 / 缓存 | BF16 / FP32 峰值 | 显存带宽 | 状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `rtx5090_measured` | NVIDIA `sm120` | 170 | 32 GiB | 96 MB | 195.7 / 95.0 TF | 1,508 GB/s | **实测** |
| `rtx5090` | NVIDIA `sm120` | 170 | 32 GiB | 96 MB | 209.5\* / 104.8 TF | 1,792 GB/s | 规格书 |
| `rtx_pro_6000` / `rtx5080` | NVIDIA `sm120` | 188 / 84 | 96 / 16 GiB | 128 / 64 MB | 252.0 / 112.5 TF | 1,792 / 960 GB/s | 规格书 |
| `h200` / `h100` | NVIDIA `sm90` | 132 | 141 / 80 GiB | 50 MB | 989.4 / 67.0 TF | 4,800 / 3,350 GB/s | 规格书 |
| `b300` / `gb200` / `b200` | NVIDIA `sm100` | 160 / 148 | 288 / 192 GiB | 128 MB | 2,500 / 2,250 TF | 8,000 GB/s | 规格书 |
| `l40s` / `a100` / `l4` / `a10g` / `t4` | NVIDIA | 142–40 | 48–16 GiB | 96–4 MB | 362–65 TF | 2,039–300 GB/s | 规格书 |
| `mi355x` / `mi325x` / `mi300x` | AMD `cdna4`/`3` | 256 / 304 | 288 / 256 / 192 GiB | 256 MB | 2,500 / 1,307 TF | 8,000 / 6,000 / 5,300 GB/s | 规格书 |
| `ascend_910c` / `ascend_910b` | 华为达芬奇 | 48 / 24 | 128 / 64 GiB | 64 / 32 MB | 800 / 320 TF | 3,200 / 1,200 GB/s | 规格书 |
| `tpu_v6e` / `tpu_v5p` | Google TPU | 2 / 8 MXUs | 31.25 / 95 GiB | 64 / 128 MB | 918 / 459 TF | 1,638 / 2,765 GB/s | 规格书 |
| `apple_m4_pro_measured` | Apple `apple_m4` | 16 | 24 GiB | 24 MB | 5.99 / 5.26 TF | 213.5 GB/s | **实测**（[`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)） |
| `apple_m3_measured` | Apple `apple_m3` | 10 | 16 GiB | 8 MB | 2.53 / 2.32 TF | 85.8 GB/s | **实测**（[`profiles/apple-m3.json`](profiles/apple-m3.json)） |
| `m4_ultra` / `m3_ultra` / `m4_max` / `apple_m4` | Apple Silicon | 80 / 40 / 10 | 256–16 GiB | 96–12 MB | 33.2–4.1 TF | 819–120 GB/s | 规格书 |
| `cpu_epyc_9654` / `cpu_xeon_8592` | x86 AVX-512/AMX | 96 / 64 | 512 GiB | 384 / 320 MB | 5.5 / 4.8 TF | 460 / 307 GB/s | 规格书 |

> *\*RTX 5090 理论规格书峰值（`sm120`，170 SM @ 2.41 GHz，100 KiB SMEM/SM / 99 KiB opt-in/CTA，48 warps/SM，24 CTAs/SM，TMA + `mma.sync.aligned`，512-bit 28 Gbps GDDR7 = 1,792 GB/s）：FP32 累加下稠密 BF16/FP16 Tensor Core 为 **209.5 TF**（PyTorch/cuBLAS 默认路径；`rtx5090_measured` 实测 195.7 TF 达成 93.4%，FP32 95.0/104.8 TF 达成 90.6%，GDDR7 1,508/1,792 GB/s 达成 84.2%），FP16 累加或稠密 FP8 为 **419.0 TF**（稠密 NVFP4 / 2:4 稀疏 FP8 为 `838.0 TF`）。*

**规格书屋顶线 vs. 实机测量达成率记分卡**（`proofline gap --scorecard`，规格书平均达成率 **85.1%**，跑一次 15 秒 `proofline calibrate --measure` 即可消除其余 14.9% 规格书偏差）：

| 负载 | 设备 | 规格书下界 (us) | 标定后 (us) | 实测 (us) | 达成率 |
| --- | --- | ---: | ---: | ---: | ---: |
| GEMM（`4096^3`, bf16） | RTX5090 | 656.0 | 702.3 | 702.3 | 93.4% |
| GEMM（`4096^3`, fp32） | RTX5090 | 1,311.4 | 1,446.7 | 1,446.7 | 90.7% |
| GDDR7 STREAM 拷贝（512 MB） | RTX5090 | 571.4 | 679.0 | 679.0 | 84.2% |
| GEMM（`4096^3`, bf16） | Apple-M4-Pro | 21,144.5 | 22,956.2 | 22,956.0 | 92.1% |
| 统一内存拷贝（256 MB） | Apple-M4-Pro | 1,875.5 | 2,398.3 | 2,398.3 | 78.2% |
| GEMM（`4096^3`, bf16） | Apple-M3 | 38,715.2 | 54,216.6 | 54,217.0 | 71.4% |
| 统一内存拷贝（256 MB） | Apple-M3 | 5,120.0 | 5,967.4 | 5,967.4 | 85.8% |

两行命令标定并贡献你的设备档案：

```bash
proofline calibrate --measure --out profiles/my-gpu.json
proofline calibrate --submit profiles/my-gpu.json
```

## 大模型推理、MLA/MoE、SLO 成本与后训练规划

- **自回归 Prefill + Decode、MLA、滑窗与混合 MoE**（`proofline/llm_moe.py`）：支持常规 GQA/MQA/MHA、**MLA**（`kv_lora_rank + qk_rope_head_dim` 潜空间压缩，DeepSeek-V3 KV 显存较朴素 MHA 降低约 57 倍）、**滑窗注意力**（`Gemma-3` 交替全局/局部 KV 上限）、**混合 Dense+MoE 层**（`first_k_dense_replace`、`moe_layer_freq`）、3:1 Gated-DeltaNet + QSA 稀疏注意力（`Qwen3.8-Flash-Next`、`Qwen3.5-122B-A10B`）、多模态 VLM（`num_images`），以及 Top-$K$ 专家路由倾斜与 GPU+DDR5 分级卸载（`-ot ".ffn_.*_exps.=CPU"`）。
- **连续批处理、Prefix Cache、PD 分离与 `$/1M tok` 成本对比**（`analyze_serving_slo`、`compare_serving_economics`）：在 `(TTFT, TPOT)` SLO 约束和 KV 池利用率下搜索最优 `(TP, DP)` 与最大并发，计入前缀缓存命中率，对比混部与 Prefill/Decode 分离部署，按 `$/1M output tokens` 排硬件集群，并直接产出 `vllm`、`sglang`、`llama-server`、`torchrun` 启动命令（`emit_launch_configs`）。
- **LoRA / QLoRA、GRPO 后训练与多步扩散生成**（`proofline/training_and_concurrency.py`）：建模冻结量化基座（`nf4`/`fp8`/`bf16`）+ 低秩适配器的显存节省与步耗时（`analyze_lora_training`）、GRPO/RLVR 三阶段（`Rollout 采样 + Ref 前向 + 策略更新`，`analyze_grpo_step`），以及多步 CFG 扩散/视频生成（`analyze_diffusion_generation`）。

## CI 性能门禁、交互式 HTML 报告与 MCP 服务

- **零 GPU GitHub Actions PR 性能回归门禁**（[`.github/actions/proofline-gate/action.yml`](.github/actions/proofline-gate/action.yml)）：在免费 CPU runner 上几秒跑完基线与候选分支对比，自动输出 Markdown 表格至 `$GITHUB_STEP_SUMMARY`，延迟下界退化超过 `max-regression-pct` 即返回非零退出码。
- **单文件离线交互式 HTML 报告（`--html report.html`）**：已覆盖 `check`、`fit`、`diff`、`optimize` 与 `blueprint`，零外部 CDN 依赖，内嵌对数 Roofline 散点图、寄存器 Occupancy 悬崖曲线、32-bank SMEM 朴素 vs. CuTe XOR Swizzle 可视化、顺序核 vs. 持久 Megakernel 边界时间轴、反事实 Pareto 柱状图、核函数资源条与硬件证据对账表。
- **内置编码代理 MCP Server（`proofline mcp`）**：纯标准库实现的 JSON-RPC 2.0 stdio MCP 传输（无需额外安装 MCP SDK），向编码代理暴露 14 个工具（`proofline_check`、`proofline_fit`、`proofline_diff`、`proofline_advise`、`proofline_plan`、`proofline_lint_triton`、`proofline_blueprint`、`proofline_verify_ptx`、`proofline_optimize`、`proofline_schedule`、`proofline_reconcile`、`proofline_bench`、`proofline_autoloop`、`proofline_locate_error`）。
- **通用自动优化闭环与算子误差定位器（`proofline autoloop`、`proofline locate-error`，v2.1.0）**：将 Roofline 分析升级为可驱动自动优化的闭环底座（`proofline/autoloop.py`）——在 CPU 端完成可行性剪枝与 Pareto 候选排序，利用带留一误差（LOO）追踪的在线残差校准器（`OnlineResidualCalibrator`）实时贴合实测延迟，结合 Roofline 差距归因与早停判据（`diagnose_optimization_gap`）在有状态 `OptimizationSession` 中只晋级通过数值门禁与 95% 置信区间的真实加速；同时配套算子级数值误差定位器（`proofline/error_locator.py`），通过逐层前向 Hook 偏差追踪、FP32 因果替换与量化输入反事实对照（区分单纯放大上游误差的层与真正源头）、可控根因探针（TF32 截断、非有限溢出、精度/累加损失、非确定性竞争、公式缺陷）及可选静态 PTX/ULP 复核，直接给出罪魁祸首层与根因分类。
- **分层底层 GPU 优化与硬件证据闭环（`proofline optimize`、`proofline schedule`、`proofline bench`，v2.0.0）**：把图级下界下沉到核函数/Warp/指令四层——含分架构 ISA 与 Occupancy 模型（`proofline/arch_specs.py`）、张量步长/16B 对齐/32B Warp 扇区与 32-bank SMEM 填充及 CuTe XOR Swizzle（`proofline/layout_analyzer.py`）、GEMM/1x1-Conv（`proofline/schedule_solver.py`）以及 **Attention/GQA/MLA/Paged-KV**、**MoE Grouped GEMM** 与 **行融合归约** 求解器（`proofline/non_gemm_solvers.py`）、**跨核边界税与持久 Megakernel 分析**（`proofline/megakernel.py`——拆解核启动、Grid Drain、尾波气泡与 `Store || Load` 掩盖，并给出 SMEM/寄存器并集可行性墙）、真实 **Nsight Compute CSV + SASS 反汇编 + TorchInductor/Triton 缓存对账**（`proofline/hw_evidence.py`），以及可选的 **L2 清缓存交替配对实测 + FP32 数值门禁与 95% 置信区间**（`proofline/bench.py`）。所有输出均按条款标注证据等级（`STATIC` / `DERIVED` / `ESTIMATED` / `COMPILED` / `MEASURED`，成对候选加速在验证通过前严格保持 `UNMEASURED`）。
- **零 GPU 融合蓝图规划器（`proofline blueprint`、`plan_fusion_blueprint`，v1.9.0）**：自动把可追踪 PyTorch 计算图划分为启发式融合蓝图，输出 SM 资源合约（SMEM + 寄存器压力与 Occupancy 护栏）、2D 重叠 SRAM Halo 分块（识别循环步 `k=0..3` 寄存器复用）、Min-Cut 粗尺度 L2 驻留割边（自动将 `BilinearUp` 融进下游消费核）、`eval, no_grad` 静态权重缓存（`Cached 2D FFT`）、**Online-Softmax FlashAttention / Split-KV FlashDecoding + GQA** 分块方案（`Br, Bc, split_kv` 及 `causal/softcap/bias` 在线融合），以及 **前反向联合与激活重计算规划（`--backward`、`--recompute auto|store_all|recompute_cheap`，`auto` 下按 `--mem-budget-mb` 预算自动降级）**——权衡 `save_to_hbm` 与 `recompute_in_bwd`（注意力仅存紧凑 `LSE`、跳过 $N^2$ 分数矩阵），分离关键路径 `dX` 与并行旁路 `dW`（DWConv 拆为独立两阶段归约核），融合残差扇入梯度累加，直接产出含 `Forward`/`Backward` 子图的 Mermaid 流程图与成对 `torch.autograd.Function` 实现任务单。
- **TorchInductor 融合断层对比与 `@triton.jit` 静态体检**：`analyze_inductor_gap` 解析 TorchInductor `output_code.py` 与规范最优图 $G^*$ 对拍额外核启动与中间 HBM 溢写；`proofline lint-triton` 在上卡前静态检查 SM 波次填充率、SMEM 超限、非 2 次幂 `BLOCK_*`、全局原子操作与缺掩码加载。

### 上卡前 PTX 与 Triton 静态/符号审计（`proofline verify-ptx`）

`proofline/ptx_verify.py` 与 `proofline/ptx_perf.py`（`proofline verify-ptx` 与 MCP `proofline_verify_ptx`）对 `.ptx` 汇编与 `@triton.jit` 核执行**上卡前静态规则、符号反例与性能特征审计**：
- **能力边界**：覆盖静态 happens-before 屏障/同步/竞争/死锁规则（缺失 `bar.sync`、Hopper `mbarrier`/`wgmma`/`cp.async.bulk` 序关系、分支不一致屏障、循环相互等待）、Z3 符号反例搜索（`int32` 偏移溢出、循环回绕、非对齐 TMA 覆写；安装可选 `proofline[formal]` / `z3-solver` 时启用 Z3，未安装或 `--no-z3` 时自动回退到确定性纯 Python `static_fallback`）、归纳浮点舍入界（`infer_fp_error_bound`），以及 `--perf` / `--ptxas-log` 静态 PTX 指令分布、基本块级 RAW 依赖链和匹配 `ptxas --verbose` 寄存器/溢写/Occupancy 诊断。对 `file.py:kernel` 目标，Proofline 会导入受信任的 Python 模块并审计附带的 `.asm["ptx"]`。`pass` 仅表示所执行的规则集未报出问题——它**并非**全自动 PTX 定理证明器或硬件仿真器。

## 微架构约束、多精度改图、优化瀑布与多卡并行

- **五项微架构约束与跨芯片横评（`--compare-gpus --microarch`）**：建模 SM 波次量化 / TPU MXU 填充、三单元执行屋顶（`Tensor Core` / `FP32 ALU` / `SFU`）、三级存储层级（`SMEM+TMEM` / `L2` / `HBM`）、Grid/Cluster 同步开销与显存溢出 PCIe 卸载（`--kv-cache-gb`）。
- **多精度扫描、L2 驻留与等价改图（`--precision-sweep`、`--rewrite-opt`、`--canonical`）**：扫描 `FP32`/`BF16`/`FP8`/`INT8`/`INT4` 与 2:4 稀疏并保持归一化/Softmax 高精度；将计算图规范化为实现无关的最优图 $G^*$（零/恒等消除、CSE、矩阵链结合律 DP、同源投影合并、FlashAttention 折叠、`Conv+BN` 吸收），并通过 `optimize_fx_module` 输出可执行 `torch.fx.GraphModule`。
- **零配置自定义 CUDA/Triton 自动推断（`proofline/auto_custom.py`）**：无需手动注册即可静态解析未见过的 `@triton.jit` 核（Python AST + grid 推导）、`torch.autograd.Function`（自动搜寻同模块纯 PyTorch 参考实现或按签名综合）及 `TORCH_LIBRARY` 算子。
- **改图优化瀑布与训练/多卡规划（`--advise`、`--train-saturate`、`--pack-jobs`、`--dist`、`--recommend-parallel`）**：按节省微秒数排序图优化建议，检测循环权重 L2 复用（`B_free`），将离线 `torch.profiler` Chrome Trace 拆解为 4 个归因桶，规划 6 阶段训练饱和与多作业混部，并建模 6D 分布式并行（`DP`/`ZeRO`/`FSDP`、`TP+SP`、`CP`、`PP`、`EP`）与 Ring/Tree 及 NCCL 2.27/2.28 对称内存集合通信（[Every Microsecond Matters, arXiv:2607.16100](https://arxiv.org/abs/2607.16100)）。

## 显式模型假设与约束核验

Proofline 的所有下界与优化规划均建立在**显式理想化屋顶线与调度模型**之上。约束求解只验证模型公理下的算术与逻辑一致性，并不独立验证真实芯片微码、驱动行为或编译器通道。每条下界都依赖三层显式假设：
1. **DAG 追踪保真度**：`FakeTensorMode` / FX / ONNX / HF 配置解析准确捕获了运行时算子、张量形状与依赖关系（未追踪的 Python 副作用或数据相关动态控制流不在此列）。
2. **强制计算与访存量（$W, Q$）**：所统计的 FLOPs 与内存流量在固定算法、精度或声明的等价重写族 $\mathcal{R}_{\text{exact}}$ 下确实不可省略。
3. **理想化硬件模型**：抽象硬件常数（$F_{\text{eff}}, B, \text{L2}, N_{\text{SM}}, \tau$）及调度/缓存/融合公理与目标硬件及编译态一致。

在此显式模型下：
- **Z3 约束冲突与反例定位器（`prove_lower_bound_z3`、`prove_microarch_bound_z3`、`prove_schedule_z3`、`prove_rewrite_family_z3`、`prove_distributed_step_z3`、`prove_concurrent_makespan_z3`）**：编码分单元资源守恒、DAG 偏序依赖、有限离散 GEMM 调度域与显存鸽巢溢写约束；目标延迟不可达时通过最小 `unsat_core` 定位具体卡点（Tensor Core / HBM / 99 KiB SMEM / 寄存器 / Occupancy），可达时给出具体 `SAT` 调度见证（并在 `verify-ptx` 中搜索 `int32`/循环/TMA 越界反例）。
- **SymPy 符号公式（`derive_symbolic_bounds`）**：输出闭式 `W_fwd`、`W_train`、Hong–Kung 分块 `Q_hk` 与算术强度拐点（`F / BW`）。
- **可选模型代数参考（`proofs/`）**：仓库附带独立的 Lean 4 参考文件（[`proofs/`](proofs/OperationalBounds.lean)，运行期完全不需要安装 Lean 4），仅用于核对上述理想化 Roofline、缓存 I/O、MoE、并发与分布式不等式在抽象模型内的算术一致性。

## 参与贡献与开源协议

欢迎提交 Issue、PR 或实机硬件标定档案（`proofline calibrate --measure --out profiles/<device>.json`），详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CHANGELOG.md](CHANGELOG.md)。本项目基于 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）发布。
