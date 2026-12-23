# DPA × 摩尔线程 MTT S5000 加速材料科研专项赛 — 原生 MTGPU LLVM IR 训练与推理加速引擎

> **2026 DPA × Moore Threads MTT S5000 AI4S 专项赛（`dpa-mtt-s5000-400f6b3d`）公开主榜季军（第 3 名 · `157.9866×`）完整白盒源码仓库**，同步包含赛末终版迭代 **`:v11`（实机锚定约 `161.1×`）** 全套离线 AOT 源码、实机 5-Gate 验证日志与三道材料科学应用题复现证据。

---

## 一、核心成绩一览

| 版本 | 定位 | 综合加速比 | Stage-1 训练加速比 | Stage-2 推理加速比 | Stage-3 应用得分 | 原生 MTGPU 核数量（全部 `0 B` Local Spill） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`:v10`** | **官方终评提交（主榜第 3 名，Attempt `174118`）** | **`157.9866×`** | **`717.5323×`** | **`34.7856×`** | **`93.6338`** | **289 核**（`35 train_v7 + 52 train_v8 + 202 infer`） |
| **`:v11`** | **赛末冻结终版（MTT S5000 5-Gate 实机全过）** | **~`161.1×`** *(实机 ABBA 锚定)* | **~`743.5×`** *(G06 `+11.26%`)* | **~`34.90×`** *(零 4KB 页偏移)* | **`93.6338`** | **292 核**（`38 train_v7 + 52 train_v8 + 202 infer`） |

> 所有成绩均严格满足官方全部 12 项硬门槛：隐藏测试集训练 E/F 精度达标、Stage-2 零 TF32 / 零 AMP / 零 `DOUBLE_CAST` / 完整 6 Å 截断 / 全局 FP64 能量与维里累加、四层物理与动力学门禁全过、100% 离线白盒构建、运行期零外部依赖。

---

## 二、系统总体架构

本方案绕过 PyTorch/muBLAS 细粒度算子调度开销，针对摩尔线程 **MTT S5000（`mp_31` 架构，56 SM，32-lane Warp，256 regs/thread，96 KB SMEM）** 从零构建了 **100% 离线 CPU AOT 编译的原生 MTGPU LLVM IR + C++17 MUSA 驱动引擎**。

```mermaid
flowchart TB
    subgraph Build["离线 CPU AOT 构建（零 GPU 依赖，约 80 秒）"]
        IR1["v7_train / v8_train\nPython MTGPU LLVM IR 生成器"] --> LLC1["llc -march=mtgpu -mcpu=mp_31\n+ ld.lld -> .mubin"]
        IR2["infer\nPython MTGPU LLVM IR 生成器"] --> LLC2["llc -march=mtgpu -mcpu=mp_31\n+ ld.lld -> .mubin"]
        CPP1["dpa4c_train_engine.cpp"] --> SO1["libdpa4c_train.so"]
        CPP2["dpa4c_infer_engine.cpp"] --> SO2["libdpa4c_infer.so"]
    end

    subgraph Runtime["MTT S5000 运行期（断网自包含 /opt/dpa-opt）"]
        TR["train/run_train.sh -> train_fast.py"] -->|G06 K<=2| V7["train_v7 引擎\n(纯 FP32 d_wT, 0 跨CTA自旋, 0 k2a/k6 TF32)"]
        TR -->|A01 / A08| V8["train_v8 引擎\n(52 核全参数 Adam 训练)"]
        MD["infer/md.sh -> infer_md_fast.py"] --> INF["infer 引擎 (202 核)\nGPU 常驻 NVT/NVE + musaGraph"]
        SP["infer/predict.sh -> infer_predict_fast.py"] --> INF
    end

    LLC1 --> V7
    LLC1 --> V8
    SO1 --> V7
    SO1 --> V8
    LLC2 --> INF
    SO2 --> INF
```

---

## 三、核心技术亮点

### 1. Stage-1 全参数训练引擎（`v7_train` & `v8_train`）
- **端到端全参数（17 张量 / 28,889 参数）GPU 融合管线**：完整覆盖径向嵌入、对称环境矩阵 `M2`、原子力与损失反传 `K4`、`M4` 反向传播、`K6` 边级梯度归约及 `K57` 56-SM Fitting/Radial Adam 更新，彻底消除框架 Python/ATen 调度瓶颈。
- **双引擎精度-速度分层路由**：
  - `train_v8`（52 核，用于 `A01` 液态 CrCoNi 与 `A08` 液态 Ag–Pd）：包含 Buffer-Disjoint 单核全步与多阶段融合路径，官方实测 `A01 639×`、`A08 1012×`。
  - `train_v7`（`:v10` 35 核 `ek6_base` -> `:v11` 38 核 `D3_combo`，用于高精度 `G06` 二维 InSe）：
    - **全 FP32 Fitting 权重缓存（`d_wT`）**：根除 FP16 截断死区导致的能量偏置漂移；
    - **零跨 CTA 自旋屏障、零 `k2a/k6` TF32**：纯 IEEE FP32 前反向边核，Step-0 17 张量对拍 PyTorch FP32 Autograd 误差 `<= 2.19e-4`（Fitting 层 `<= 1.88e-5`）；
    - **`:v11` `D3_combo` 安全加速**：通过 `narrow_indices_v2` 索引窄化、SMEM 预载与向量化 `<4 x float>` 写回、单屏障纯 FP32 `fma.f.bst4` `tr_k6_fp32_bst4_h8`（`186r/0B`）、56-SM 拆分 `tr_k57_v19_k2_split56`（`89r/0B`，零死 `fptrunc`）以及 `tr_k4_no_sc_128`（`56r/0B`，完整跨步循环处理任意行度），在保持 `G06 210k` 验证集精度四位完全一致（`0.6272 meV/at` / `72.156 meV/Å`，`dV_rms = 0.010 meV/at`）的前提下，将 `G06` 单步实测从 `61.77 us` 压缩至 **`55.52 us`（`+11.26%`）**。
- **标准 DeepMD 生态无缝兼容**：严格保持 `change_out_bias` 最小二乘初始化、标准 `model.ckpt.pt` 保存及官方 `dp --pt-expt freeze -> frozen.pt2` 冻结导出。

### 2. Stage-2 零精度损失推理与 GPU 常驻 MD 引擎（`infer`, 202 核）
- **严格四层物理与数值红线**：纯 IEEE FP32 力计算路径（零 TF32、零 FP16/BF16 AMP、零 `DOUBLE_CAST`），完整 `r_cut = 6.0 Å` 与 `n_bins = 256` 样条查表，全局总能量、维里/应力张量与 Nosé–Hoover / Velocity-Verlet 积分器全程采用**零 fastmath 精确 FP64 算术**。
- **针对 S/M/L 全尺度定制的 MTGPU 算子族**：
  - **S/M 尺度单核融合超核（Superkernel）**：融合邻居构建、径向嵌入、环境矩阵、Fitting MLP 与反传（`sup_m4_5g` / `sup_m12_rot` / `v21_flex` / `v21_ks2_xrot`），采用寄存器驻留 + SMEM 奇偶行旋转（`ks2_rot`）与无冲突 XOR 权重排布（`P(x) = x ^ ((x & 4) >> 1)`）。
  - **L 尺度单满波三阶段管线（`N = 15,552 / 16,384`）**：1-Wave Pass-1 `p1_v21_l_a32l4`（`96–99r / 10 blocks/SM`，560 block 单波铺满 56 SM）+ 零溢出 `rfr` Fitting + `p2s_v16_trim` 高吞吐反传。
  - **GPU 常驻 MD 与零气泡 `musaGraph`**：内置 27-lane Warp-Mask 邻居表条件重建、多步宏图（Macro-Graph）回放、零计时开销的 warmup 后空间重排（`md_resort_inplace`）以及 fd-1 隔离的纯净 JSON 流式协议；当原子种类 `K > 4` 时自动无缝回退原生 LAMMPS / `DeepPot`。
  - **`:v11` 零 4KB 页偏移原位升级**：在实机 9 尺度 ABBA 中定位到新增 `.mubin` / 跨 4KB 页边界会导致 MTT S5000 L1I/VA 抖动，遂将 `G06-L`（`ks2_xrot` + `p2s_e8_nmin`）与 `A01-M`（`p2s_trim_e16_r32`）8 核改为严格 **202 核原位替换（`PAGE_DIFFS_4KB = 0`）** 与零额外 GPU 分配的流安全原位权重置换，实现 `G06-L -1.55 us (+2.43%)`、`A08-M -0.50 us (+0.72%)` 且其余尺度零回退。

### 3. Stage-3 材料科学应用研究（官方得分 `93.6338`）
全部基于自训微调模型独立完成端到端模拟与可复算物理分析（代码位于 `scripts/analysis/` 与 `scripts/app_*_pipeline.py`，成果位于 `submission-repo/application/`）：
- **A01 — 液态 CrCoNi 中熵合金（2684 K）**：3 独立随机种子平衡与生产 MD，量化部分径向分布函数 $g_{\alpha\beta}(r)$、第一配位数与 Warren–Cowley 化学短程序（CSRO）。
- **A08 — 液态 Ag–Pd 合金（3063 K）**：`ag25` / `ag50` 连续阻尼 NPT + NVT 模拟，提取结构配位与 Einstein MSD 自扩散系数。
- **G06 — 二维单层 InSe 晶格热导率（300 K / 500 K）**：结构弛豫、8×8×1 超胞有限位移声子谱与多副本 100 ps NVE Green–Kubo 热流自相关积分。

---

## 四、MTT S5000 实机 5-Gate 验证摘要（`:v11` 最终 292 核）

完整原始实机日志归档于 [v10_gates_verification.log](docker/releases/v10/v10_gates_verification.log) 与 [v11_gates_verification.log](docker/releases/v11/v11_gates_verification.log)：

- **Gate 1（离线 AOT 编译与溢出审计）**：`292/292` `.mubin` 静态校验 **`0 B` local spill**，Stage-2 **`PAGE_DIFFS_4KB = 0`**，禁用 `llc` 标志 `0` 命中，LLVM `writeonly %force` / `readonly %scalars` UB `0` 命中。
- **Gate 1B（17 张量梯度对拍）**：G06 `N=36/64/144` 对拍原生 PyTorch FP32 Autograd，`|dE|/N <= 3.71e-7 eV/at`，`max_rel_grad <= 2.186e-4`，Fitting 层 `<= 1.882e-5`。
- **Gate 2（官方 `selftest_s5000.py`）**：`--cases A01-S,A08-S,G06-S --train-tasks A01,A08,G06` 全量通过（`rc=0`, `"ok": true`, `stdout_pure_json: true`）。
- **Gate 3（端到端训练与 OOD 验证）**：G06 210k 完整 `run_train.sh` + `dp --pt-expt freeze` 实测 `val E = 0.6272 meV/at`, `F = 72.156 meV/Å`, `W3 = 2.08`，41/41 权重张量全有限；A08/A01 均确认路由至 `train_v8` 端到端通过。
- **Gate 4 & Gate 5（54/54 FP64 Oracle + 24/24 边界回归）**：
  - 9 尺度 × 6 帧 = **54/54 帧** GPU FP64 `DeepPot(allow_tf32=False)` 对拍全过：最差 `|dE|/N = 9.00e-7 eV/at`、`F_RMSE = 1.10e-5 eV/Å`、`dS = 2.80e-5 GPa`、梯形运动学误差 `trap = 2.14e-6 Å`。
  - 9/9 `short_nve` + 扰动重建、7/7 奇 N（`143, 253, 1941, 2045, 3455, 15535, 16381`）、薄板 `h = 8.1 Å < 2 r_cut` 自镜像保护、6/6 未旋转任意三斜晶胞 `full`-cell 回退与 `K = 5` 原生回退全部 `PASS`。

---

## 五、仓库目录结构

```text
dpa-mtt-s5000/
├── README.md                                  # 项目总览与架构说明
├── docker/
│   ├── Dockerfile.builder.example             # 离线两阶段构建示例（Stage-1 编译层）
│   ├── Dockerfile.example                     # 最小运行镜像示例（Stage-2 拷贝 /opt/dpa-opt）
│   └── releases/
│       ├── v10/
│       │   ├── src/{v7_train,v8_train,infer}/ # 官方第 3 名 (157.9866x) 289 核完整源码
│       │   └── v10_gates_verification.log     # :v10 实机 5-Gate 验证日志
│       └── v11/
│           ├── src/{v7_train,v8_train,infer}/ # 赛末终版 (~161.1x) 292 核完整源码
│           ├── freeze_audit_vs_v10.txt        # :v11 vs :v10 逐字节差异冻结审计
│           └── v11_gates_verification.log     # :v11 实机 5-Gate + 54/54 Oracle 日志
├── submission-repo/
│   ├── README.md                              # 交付说明
│   ├── train/
│   │   ├── run_train.sh                       # 训练统一入口（支持回退原生 DeepMD）
│   │   └── recipes/{A01,A08,G06}.json         # 三题独立微调配方
│   ├── infer/
│   │   ├── predict.sh                         # 单点流式推理入口（fd-1 协议隔离）
│   │   └── md.sh                              # 受控生产 MD / short_nve 入口
│   └── application/{A01,A08,G06}/             # 三题应用科学结果、轨迹与可复算证据
├── scripts/
│   ├── analysis/                              # A01/A08/G06 离线物理性质分析与绘图脚本
│   ├── app_{a01,a08,g06}_pipeline.py          # 三道应用题端到端运行与后处理脚本
│   ├── build_manifest.sh                      # 交付目录卫生检查与 manifest.sha256 生成
│   └── eval_val_rmse.py                       # 独立 DeepPot(allow_tf32=False) 验证脚本
└── docs/
    ├── technical-strategy.md                  # 三阶段优化策略设计文档
    ├── compliance-and-audit-checklist.md      # 合规红线与 72h 白盒复核清单
    └── task-spec-preview.md                   # 赛题规范参考
```

---

## 六、离线构建与复现说明

在官方 MTT S5000 基线镜像（含 `/opt/dpa-fast/musa/bin/{llc,ld.lld}` 与 `/opt/ub/bin/g++`）中，无需 GPU 即可离线完整编译全部 `.mubin` 与 `.so`：

```bash
# 1. 构建两阶段离线运行镜像（默认使用终版 v11；传入 --build-arg RELEASE=v10 可复现官方 157.9866x 镜像）
docker build -f docker/Dockerfile.builder.example --build-arg RELEASE=v11 -t dpa4-s5000-builder:v11 .
docker build -f docker/Dockerfile.example --build-arg BUILDER_IMAGE=dpa4-s5000-builder:v11 -t dpa4-s5000-opt:v11 .

# 2. 或在已有基线容器内直接单步编译至 /opt/dpa-opt
python3 docker/releases/v11/src/v7_train/build_train_engine.py --out-dir /opt/dpa-opt/train_v7
python3 docker/releases/v11/src/v8_train/build_train_engine.py --out-dir /opt/dpa-opt/train_v8
cp /opt/dpa-opt/train_v8/libdpa4c_train.so /opt/dpa-opt/libdpa4c_train.so
cp -a /opt/dpa-opt/train_v8/train_mubins /opt/dpa-opt/train_mubins
python3 docker/releases/v11/src/infer/build_infer_engine.py --out-dir /opt/dpa-opt
```

> **说明**：本开源仓库已按数据与隐私规范移除赛题原始预训练权重、公开/隐藏数据集、临时实验日志及个人平台账号凭据。
