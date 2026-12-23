# DPA × 摩尔线程 MTT S5000 加速材料科研专项赛 · 比赛任务书（赛前预览版归档）

> 来源：`https://play.bohrium.com/challenges`（`dpa-mtt-s5000-400f6b3d`）  
> 归档说明：赛前预览版正文摘要与关键参数索引；正式开赛后须以 `playground task download --challenge-id dpa-mtt-s5000-400f6b3d --out ./dpa-task` 下载到的最新版本 `task.md` 及 `asset/` 下全部细则文件为准。

---

## 一、核心目标与模型统一规格

- **硬件平台**：摩尔线程 MTT S5000（第四代 MUSA“平湖”架构 / PH100 芯片，80 GB 显存，1.6 TB/s 显存带宽，FP8–FP64 全精度支持，MTLink 784 GB/s）。
- **统一模型**：`DPA4C Nano`（官方起点权重 `DPA4C-Nano-OMat24-v20260819`，`models/pretrained-dev.pt`，描述符类型 `dpa4c`，**6 Å 物理截断**，覆盖 118 元素周期表 `type_map`）。
- **软件栈**：DeePMD-kit `pt-expt`、PyTorch-MUSA (`torch_musa`)、LAMMPS (`liblammps.so` + `/opt/app-runtime/musa_backend.py` + `lammps_graph_bridge.so`)。
- **官方锁定基线镜像**：
  `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208`
- **公开开发纯数据包**：
  `teams/cend-test/dpa-s5000-player-resources:rc4-8-20261208`

---

## 二、三道真实材料课题

| 题目 ID | 课题名称 | 材料体系与条件 | 核心科学问题 |
| :--- | :--- | :--- | :--- |
| **A01** | 液态多主元合金 CrCoNi 的近邻结构与化学有序 | 等原子比 Cr–Co–Ni 液态合金（2684 K） | 第一配位壳（主壳 3.5 Å，敏感性 3.3 / 3.7 Å）及第二近邻（3.50–5.66 Å）的元素对富集/回避与局部密度解耦特征 |
| **A08** | 液态二元合金 Ag–Pd 的组成响应与自扩散 | 25 at.% 与 50 at.% Ag 液态 Ag–Pd（3063 K） | 定量区分组成变化、数密度差与扩散拟合不确定性对原子体积、三对 RDF、首壳配位与 Ag/Pd 自扩散系数的影响 |
| **G06** | 二维单层 InSe 的面内热导温度响应与低频声子 | 二维单层 In–Se 周期晶胞（300 K / 500 K） | 多副本 Green–Kubo 热流积分与有限位移低频声子谱，判断面内热导 $\kappa_{xx}$ / $\kappa_{yy}$ 升温响应、各向异性与窗口敏感性 |

---

## 三、三阶段闭环与公开标定硬门槛

### 阶段一：训练场景（3 题，线上 S5000 现跑，AB+BA 结对）

- **时间硬门槛 $T_{\text{train},t}^{\max}$**：
  - A01：`3,655.54 s`
  - A08：`5,807.76 s`（含多尺度极小胞，推荐 `batch_size=1`）
  - G06：`1,583.79 s`
- **精度硬门槛**：隐藏集（`test-A` / `test-B`）能量 RMSE 与力 RMSE（官方隐藏阈值）。
- **配方 4 条静态硬门槛**：
  1. `numb_steps >= 2000`（短配方 `2,000–11,999` 步须为 100 的整数倍）
  2. `disp_freq >= 100` 且同时整除预热步数与窗口宽度（标准分支推荐 100 或 500，短配方推荐 100）
  3. `save_freq >= numb_steps`
  4. `validation_data.numb_btch <= 1`
- **双分支三段等长测速窗（$K=3$）**：
  - 标准分支（$N \ge 12,000$）：预热 6,000 步，测速窗 $(6000,8000], (8000,10000], (10000,12000]$（每段 $W=2000$）；Run2/3/4 满 12,000 步由评测器发 `SIGTERM` 截停。
  - 短配方分支（$2,000 \le N < 12,000$）：$W = \max(400, \lfloor 0.6N/300 \rfloor \times 100)$，$N_{\text{warmup}} = N - 3W$；跑满 $N$ 步不提前截停。
- **训练精度口径**：选手镜像（Run1/Run4）**允许** TF32 / BF16 / FP16 AMP（但注意 T4-r4 基线 `musa_runtime.py` 硬锁禁 TF32，且 S5000 上强开 TF32 对 DPA4C 窄通道矩阵**反向减速 55%–81%**）；Run2/Run3 基线对照轮由评测层强制禁 TF32。
- **加速比公式**：
  $$s_{\text{train},t} = \left(\prod_{k=1}^{3} \sqrt{\frac{T_{t,k}^{\text{base,AB}}}{T_{t,k}^{\text{cand,AB}}} \cdot \frac{T_{t,k}^{\text{base,BA}}}{T_{t,k}^{\text{cand,BA}}}}\right)^{1/3}, \quad S_{\text{train}} = \left(\prod_{t \in \{\text{A01,A08,G06}\}} s_{\text{train},t}\right)^{1/3}$$

### 阶段二：推理场景（3 题 × 3 规模 = 9 组，线上 S5000 现跑，AB+BA 结对）

统一使用官方固定权重 `models/pretrained-dev.pt`，严格禁用 TF32 与 `DOUBLE_CAST`，全局能量/维里归约须用 **FP64 累加器**。

- **四层物理/精度硬门槛**：
  - **Layer 1（准入与状态）**：权重/构象 SHA-256、MTT S5000、禁 TF32/DOUBLE_CAST、输出全有限。
  - **Layer 2（单点 + 几何不变性，`infer/predict.sh`）**：
    - $|\Delta E|/N \le 2 \times 10^{-5}\ \text{eV/atom}$
    - $F_{\text{RMSE}} \le 4 \times 10^{-5}\ \text{eV/\AA}$，$F_{\max} \le 5 \times 10^{-4}\ \text{eV/\AA}$
    - $\|\Delta \sigma\|_{\max} \le 4 \times 10^{-4}\ \text{GPa}$
    - 同进程加测 SO(3) 刚体旋转、原子置换、3% 三斜剪切变形及应力响应。
  - **Layer 3（延长版短程 NVE，`infer/md.sh --controlled-production`, `mode: short_nve`）**：
    - $\le 4,000$ 原子执行 256 步；$> 4,000$ 原子（A01-L / A08-L）执行 128 步。
    - Velocity Verlet 无量纲相对速度残差 $\le 1 \times 10^{-4}$；
    - 原子位移微扰后邻居表动态重建（`disp0 >= 0.80 Å` 且力响应 $\ge 1 \times 10^{-2}\ \text{eV/\AA}$）；
    - 第 32 步位置对齐（$\text{RMSD} \le 1 \times 10^{-3}\ \text{\AA}$，$\max \le 5 \times 10^{-3}\ \text{\AA}$）；
    - 全段 NVE 总能波动 $\le 5 \times 10^{-4}\ \text{eV/atom}$ 及冻结构象拒绝。
  - **Layer 4（正式长程 NVT 三窗均温 + 动态随机 6 帧 Oracle 回放审计）**：
    - 前/中/后三段窗口均温偏差 $\le \pm 15\%$；
    - 接收 `{"event":"start","audit_steps":[s1,s2,s3]}`，Run1/Run4 落盘 `production_audit.npz` 中 3 对连续步 `(t-1, t)` 共 6 帧完整结构，由独立 FP32 Oracle 核验能量/力/应力与恒温器无关梯形运动学。
- **9 组推理时间硬门槛（`ready_timeout_s = 600 s`，均含 2,000 步预热）**：

| 题目 | S 档 | M 档 | L 档 |
| :--- | :--- | :--- | :--- |
| **A01** | 576 原子 / 20,000 步 / **54.23 s** | 1,944 原子 / 20,000 步 / **67.00 s** | 15,552 原子 / 20,000 步 / **309.75 s** |
| **A08** | 256 原子 / 30,000 步 / **68.15 s** | 2,048 原子 / 30,000 步 / **78.69 s** | 16,384 原子 / 10,000 步 / **117.68 s** |
| **G06** | 144 原子 / 30,000 步 / **63.64 s** | 864 原子 / 30,000 步 / **63.68 s** | 3,456 原子 / 30,000 步 / **84.84 s** |

- **加速比公式**：
  $$s_{\text{infer},i} = \sqrt{\frac{T_i^{\text{base,AB}}}{T_i^{\text{cand,AB}}} \cdot \frac{T_i^{\text{base,BA}}}{T_i^{\text{cand,BA}}}}, \quad S_{\text{infer}} = \left(\prod_{i=1}^{9} s_{\text{infer},i}\right)^{1/9}$$

### 阶段三：应用场景（3 题，线下算完交结果，线上 Harbor 复算）

- 交付至 `application/{A01,A08,G06}/`（含 `asset_manifest.json`、`model_origin.json`（真实 64 位小写 hex `model_sha256`）、`run_summary.json`、`scientific_judgment.json`、原生轨迹/CSV/NPZ 等）。
- 单题满分 100 分，取 3 题算术平均：$A_{\text{avg}} = \frac{1}{3}(A_{\text{A01}} + A_{\text{A08}} + A_{\text{G06}})$。
- 赛后组织方保留使用选手提交镜像与自训权重重跑应用 MD（含 G06 热流与 A08 扩散）复核的权利。

---

## 四、总榜排序与结赛复核

- 严格 **Fail-Closed**：任一硬门槛未过则 `eligible = false` 不入榜。
- 有效提交（`eligible = true`）排序：
  1. **第一顺位**：`app_total_score` ($A_{\text{avg}} \in [0, 100]$) 降序
  2. **第二顺位**：`speedup_total` ($S_{\text{total}} = \sqrt{S_{\text{train}} \times S_{\text{infer}}}$) 降序
  3. **第三顺位**：`submitted_at` 升序
- 公开榜/终评前 10 名及获奖候选须在通知后 **72 小时内**补交：精确匹配 OCI digest 的 Dockerfile、全部自研源码与编译脚本、三道应用题端到端复算脚本与随机种子记录；重建复现加速比误差须在 **$\le \pm 10\%$** 内。
