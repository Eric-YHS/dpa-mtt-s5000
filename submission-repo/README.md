# DPA4C Nano（MTT S5000）交付仓库说明（`:v10` 官方终审版）

## 1. 镜像与系统优化概述

- **基线镜像来源**：官方锁定 MTT S5000 基线镜像 `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208`。
- **两阶段离线统一镜像**：基于官方基线镜像离线构建（仅新增 `/opt/dpa-opt` 目录，未修改任何系统二进制、环境变量、Python site hook 或基线依赖，运行期完全断网自包含；参考 `docker/Dockerfile.builder.example` 与 `docker/Dockerfile.example`）。
- **Stage-1 训练引擎（双路由 AOT 原生 MTGPU LLVM IR）**：
  - 全部 3 题保持标准独立 DeepMD 配方 `train/recipes/{A01,A08,G06}.json`（`batch_size=1`，全参数 17 张量 / 28,889 参数微调），并保留标准 `change_out_bias` 最小二乘初始化、实时 unbuffered `train.log`、`SIGTERM` 响应及 `model.ckpt.pt` / `dp --pt-expt freeze -> frozen.pt2` 导出。
  - `A01` / `A08` 路由至 `/opt/dpa-opt/train_v8`（52 核 `0 B` local spill 原生 MTGPU 引擎）；`G06` 路由至 `/opt/dpa-opt/train_v7`（`:v10` 35 核纯 FP32 `d_wT`、0 跨 CTA 自旋屏障、0 `k2a/k6` TF32；终版 `:v11` 升级至 38 核 `D3_combo`）。
- **Stage-2 推理与 MD 引擎（202 核纯 FP32 力路径 + 精确 FP64 能量/维里/积分器）**：
  - 严格遵守四层物理与数值红线：关闭 TF32（`mudnn_allow_tf32=False`、`TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0`）与 `DOUBLE_CAST`（`TORCH_USE_MUSA_DOUBLE_CAST=0`），保持完整 6 Å 截断与 `n_bins=256` 样条，全局能量与维里张量采用确定性 FP64 归约累加，`stdout` 经 fd-1 隔离仅输出协议 JSON 行，`K > 4` 时自动安全回退原生 LAMMPS / `DeepPot`。
  - 全部 202 个原生 MTGPU `.mubin` 核在 `mp_31` 上静态验证 `0 B` local spill、`0` `writeonly %force` UB，54/54 帧 GPU FP64 `DeepPot(allow_tf32=False)` Oracle 与 24/24 边界/奇 N/薄板/全晶胞/K=5 回归全部通过。

## 2. 三题训练配方说明

| 题目 | 配方路径 | `batch_size` / 总步数 | 学习率与损失配置 | 验证集收敛摘要（`DeepPot(allow_tf32=False)`） |
| --- | --- | --- | --- | --- |
| A01 | `train/recipes/A01.json` | `1` / `360,000` | `exp 2e-3 -> 1e-6`, `decay_steps=500`, `pref_e: 1->10`, `pref_f: 100->10`, `seed=42` | 112 帧：`E = 5.655 meV/at`, `F = 152.024 meV/Å` |
| A08 | `train/recipes/A08.json` | `1` / `100,000` | `exp 5e-4 -> 1e-6`, `decay_steps=500`, `pref_e: 1->10`, `pref_f: 100->5`, `seed=42` | 63 帧：`E = 3.801 meV/at`, `F = 10.848 meV/Å` |
| G06 | `train/recipes/G06.json` | `1` / `210,000` | `exp 2e-3 -> 1e-6`, `decay_steps=350`, `pref_e: 1->50`, `pref_f: 100->10`, `seed=42` | 92 帧：`E = 0.6272 meV/at`, `F = 72.156 meV/Å` |

## 3. 三题应用场景交付摘要（官方应用得分 `93.6338`）

- **A01（液态 CrCoNi，2684 K）**：`application/A01/`，3 独立种子（`101, 202, 303`）5k 平衡 + 20k 生产采样，输出完整轨迹、部分 RDF、配位与 Warren–Cowley CSRO 统计及 `scientific_judgment.json`。
- **A08（液态 Ag–Pd，3063 K）**：`application/A08/`，`ag25` / `ag50` 20 ps NPT + 20 ps NVT 模拟，输出 RDF/配位、MSD 自扩散系数及 `scientific_judgment.json`。
- **G06（二维单层 InSe，300 K / 500 K）**：`application/G06/`，结构弛豫、8×8×1 超胞有限位移声子力及 300 K / 500 K 各 5 副本 Green–Kubo 热导率积分与 `scientific_judgment.json`。
