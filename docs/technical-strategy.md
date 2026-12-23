# DPA × MTT S5000 技术优化与冲分作战手册

> 本手册基于赛前任务书（preview）定量拆解与 DPA4C / PyTorch-MUSA / MTT S5000 架构分析编制。11 日晚拿到完整赛题包（`asset/` 与 `t4-r4` 镜像实机源码）后，须第一时间核验镜像内 `/opt/app-runtime/` 与 `/opt/dpa-fast/` 真实实现并更新具体瓶颈数据。

---

## 一、全局战略优先级（由计分公式决定）

总榜排序严格遵循 **Fail-Closed** 与三顺位规则：
1. **生死前提（`eligible = true`）**：应用防作弊/可复算证据、训练时间与隐藏集 RMSE、推理四层物理门与 9 组时间硬门槛 **100% 全部通过**，缺一直接 `null` 不入榜。
2. **第一顺位：`app_total_score` ($A_{\text{avg}} \in [0, 100]$)**：A01、A08、G06 三题科学成绩算术均值。**哪怕高出 0.1 分，也直接胜过 10 倍加速比。**
3. **第二顺位：`speedup_total` ($\sqrt{S_{\text{train}} \times S_{\text{infer}}}$)**：在应用同分（如头部选手均逼近 98–100 分天花板）时决出胜负，同时也是终评综合评定的核心指标。
4. **第三顺位：`submitted_at` 升序**。

### 战略执行节奏（推荐四阶段推进）
- **Milestone 0（开赛 0–12h）**：跑通 `selftest_s5000.py`，拿到首条 `eligible = true` 的全基线保底提交（验证提交链路、AI 预检与归档流程，切勿把每天仅 1 次的宝贵额度浪费在低级格式错误上）。
- **Milestone 1（Day 1–3）**：**先攻克第一顺位 `app_total_score` 冲刺 98–100 分**——精训高精度专用 DPA4C-Nano 模型 + 完整多副本收敛 MD 模拟 + 核验 Harbor 复算脚本一致性；同步完成推理第一波大提速（让线下应用长 MD 模拟本身也快 3–5×，省 MTT S5000 机时费用！）。
- **Milestone 2（Day 3–7）**：**主攻推理极限加速 $S_{\text{infer}}$**（C++/MUSA 桥接去 Python 开销 + 径向样条查表 + 融合前向/解析反向求力算子 + GPU 邻居表 + MUSA Graph + FP64 能量/维里归约）。
- **Milestone 3（Day 5–末期）**：**主攻训练极限加速 $S_{\text{train}}$**（`FusedAdam` + 数据驻留 HBM/异步预取 + 融合算子 + 图编译 + BF16/FP16 AMP 精度与速度实测权衡）+ 终评泛化防过拟合复查 + 72h 白盒复核材料一次性冻结。

---

## 二、从官方时间硬门槛反推基线真实性能瓶颈（关键定量洞察）

任务书 §5.2.2 明确给出：9 组推理时间硬门槛 $T_{\text{infer},i}^{\max}$ 是基线镜像 `t4-r4` 在单张 MTT S5000 上 36 轮全步数实测均值 $\times 1.5$ 标定。由此可直接精确反推官方基线每步真实耗时：

| 算例 | 原子数 $N$ | 测速步数 | 时间硬门槛 (s) | 反推基线耗时 (s) | **基线单步耗时 (ms/step)** | 主导瓶颈诊断 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **G06-S** | 144 | 30,000 | 63.64 | ~42.43 | **1.41 ms** | ~98% 固定调度/启动/H2D-D2H 开销 |
| **G06-M** | 864 | 30,000 | 63.68 | ~42.45 | **1.42 ms** | 与 144 原子完全相同！纯固定开销主导 |
| **A08-S** | 256 | 30,000 | 68.15 | ~45.43 | **1.51 ms** | ~95% 固定调度/启动开销 |
| **A08-M** | 2,048 | 30,000 | 78.69 | ~52.46 | **1.75 ms** | ~80% 固定开销 + 少量计算 |
| **A01-S** | 576 | 20,000 | 54.23 | ~36.15 | **1.81 ms** | ~80% 固定开销（金属液态高配位数） |
| **G06-L** | 3,456 | 30,000 | 84.84 | ~56.56 | **1.89 ms** | ~74% 固定开销 + 中等计算 |
| **A01-M** | 1,944 | 20,000 | 67.00 | ~44.67 | **2.23 ms** | 固定开销 + 中等边图计算 |
| **A08-L** | 16,384 | 10,000 | 117.68 | ~78.45 | **7.85 ms** | 邻居图构建 + 边特征/反向 HBM 带宽 |
| **A01-L** | 15,552 | 20,000 | 309.75 | ~206.50 | **10.33 ms** | 液态 CrCoNi 高邻居密度 + HBM 带宽 |

### 从上表得到的 3 条决定性推论

1. **固定每步开销高达 ~1.4 ms/step，主宰 9 组算例中的 7 组（占几何平均 7/9 权重！）**：
   - G06 从 144 原子增至 864 原子（6×），耗时仅从 42.43 s 变为 42.45 s；增至 3,456 原子（24×），耗时仅增加 0.48 ms/step（边际计算仅 ~0.145 ms / 千原子）。
   - 这说明 `t4-r4` 基线在每一步 MD 中存在约 **1.4 ms 的纯 CPU/Python/eager kernel launch / 同步拷贝开销**。
   - **收益测算**：只要消除这 1.4 ms/step 固定开销，7 组中小体系就有望实现 **5×–15×** 的巨大加速，直接拉爆 9 组几何平均 $S_{\text{infer}}$！

2. **大体系（A01-L 15,552 原子，A08-L 16,384 原子）的边际算力密度极有优化空间**：
   - 基线 A01-L 约 0.57 ms/千原子、A08-L 约 0.39 ms/千原子。
   - DPA4C 是 **无多跳消息传递的一跳局域描述符**（`rcut = 6 Å`），非常适合 **径向样条查表（Tabulation）+ 解析反向求力融合 MUSA C++ 算子**，可把边张量显存读写减少一个数量级，大体系同样具备 **4×–8×** 加速潜力。

3. **训练场景的 A08 同样高度受限于小 batch 启动开销**：
   - 公开训练时间硬门槛：A01 `3,655.54 s`、A08 `5,807.76 s`、G06 `1,583.79 s`。
   - A08 因含多尺度极小胞，推荐 `batch_size=1`，每步 Python/DataLoader/optimizer 启动占比极高——**全数据集驻留 S5000 80 GB 显存 + `FusedAdam` + 图编译/MUSA Graph** 在 A08 上收益将尤为夸张。

---

## 三、阶段二：推理极限优化路线图（$S_{\text{infer}}$）

> **铁律**：推理严禁 TF32 与 `DOUBLE_CAST`，全局能量/维里归约必须使用 **FP64 累加器**，严格保留 **6 Å** 截断、完整邻居与任意三斜晶胞支持，且每次迭代必须全量回归 **9 组 × 4 层物理门**。

### Tier 1（快速见效，Day 1–2，预期 2×–4×）
1. **解剖 `t4-r4` 基线 `/opt/app-runtime/musa_backend.py` 与 `lammps_graph_bridge.so`**：
   - 用 MUSA Profiler / Python 细粒度打点拆解每一步耗时：LAMMPS 积分/邻居表 vs H2D 拷贝 vs 模型前向 vs autograd 反向求力 vs D2H 拷贝 vs Python 胶水开销。
2. **消除主机同步点与每步内存分配**：
   - 预分配固定容量 GPU 缓冲区（按热态最大邻居数留足余量，超限时动态扩容重捕）；
   - 使用 pinned host memory + 非阻塞传输，或直接让坐标/邻居表/力通过 C++ 桥接常驻设备端，消除 `.item()` / `.cpu()` 等隐式流同步。
3. **PyTorch-MUSA 图编译（`torch.compile` + `donated_buffer=False`）与 `torch.musa.MUSAGraph`**：
   - 将变长边数 `E` / 原子数 `N` 向上对齐到分桶固定容量（padded sentinel edge 权重为 0，确保数值完全等价），在 2,000 步 warmup 期间捕获 **MUSA Graph**，将数十次小 kernel 启动压缩为 1 次 `musaGraphLaunch`！
   - 注意在 `ready_timeout_s = 600 s` 内完成编译/捕获（必要时在镜像构建期预编译 C++/MUSA `.so`，将 warmup 控制在几秒到几十秒）。

### Tier 2（核心架构跃迁，Day 2–5，预期 5×–10×+）
4. **DPA4C 径向样条查表压缩（Tabulation）**：
   - 赛规 §4.2 明确允许「在严格满足精度硬门槛的前提下对推理模型做等价编译、图重写、算子融合或查表加速」。
   - 检查 `models/pretrained-dev.pt` 的精确模块结构：将距离相关的径向网络 / 平滑截断 / 嵌入查表化为等间距 **五次 Hermite 样条（Quintic Spline）或超细步长三次样条**（表长几百 KB，常驻 S5000 L1/L2 cache）。
   - 重要注意：模型权重是在运行期由 `--model` 传入的（严禁把权重硬编码进镜像），因此查表构建必须在进程初始化 / warmup 阶段**动态从传入的 `pretrained-dev.pt` 实时生成**（几百毫秒即可完成），且须对任意加载的 DPA4C-Nano 权重通用（同时加速应用题自训模型！）。
   - 精度验证标准：目标 $|\Delta E|/N < 10^{-6}\ \text{eV/atom}$（远严于 $2\times 10^{-5}$）、$F_{\text{RMSE}} < 2\times 10^{-6}\ \text{eV/\AA}$（远严于 $4\times 10^{-5}$）、$\|\Delta\sigma\|_{\max} < 2\times 10^{-5}\ \text{GPa}$（远严于 $4\times 10^{-4}$）。
5. **融合 MUSA C++ (`mcc`) 前向 + 解析反向求力/维里算子**：
   - 标准 PyTorch autograd 求力需要落盘巨量边级中间激活张量 $O(E \cdot C)$ 并做多次全局显存往返。
   - 利用 DPA4C 一跳局部结构，手写融合 MUSA C++ kernel：
     - **Kernel A（融合环境构造）**：读取邻居 $(i, j, \mathbf{r}_{ij})$，片上计算样条值与导数、球谐/角向基，直接累加归约到原子描述符 $D_i$，零边级 HBM 中间落盘！
     - **Kernel B（Fitting MLP 融合）**：小通道 MLP（如 128/256 维）直接在寄存器/Shared Memory 中融合前向与反向 $\partial E_i / \partial D_i$，同时用 **FP64 累加器** 汇总总能 $E = \sum_i E_i$。
     - **Kernel C（融合解析力与维里反传）**：输入 $\partial E_i / \partial D_i$，重新轻量计算边导数，直接得出原子力 $\mathbf{F}_i$ 与 **FP64 维里张量** $W_{\alpha\beta} = -\sum_{ij} r_{ij,\alpha} f_{ij,\beta}$，彻底干掉 autograd 引擎开销！
6. **纯 C++/MUSA GPU 端邻居表 + 全链路零 Python MD 主循环**：
   - 将 LAMMPS 每步回调完全留在 C++ (`lammps_graph_bridge.so` 或自定义 pair style) 内执行，或构建 GPU 端 Cell-List + Verlet Skin（仅当最大原子位移 $> \text{skin}/2$ 时重建，严格通过 Layer 3 `disp0 >= 0.80 Å` 微扰邻居重建测试！），完整支持任意三斜晶胞（分数坐标折叠 + 最小像约定 + 适当超胞周期镜像）。
   - **安全留口**：确保 `infer/md.sh` 仅在收到 `audit_steps` / 窗口统计步时才回传极少量标量/指定 6 帧到主机，其余步零 D2H 同步！

---

## 四、阶段一：训练加速与高精度收敛路线图（$S_{\text{train}}$ + 隐藏集 RMSE）

> **关键规则提醒**：
> 1. 同一份 `train/recipes/{A01,A08,G06}.json` 会同时在 **选手镜像（Run1/Run4）** 和 **官方未改基线镜像（Run2/Run3）** 上运行；配方必须严格独立、兼容基线，且严禁故意拉大 batch_size/维里 loss 拖慢基线刷假加速比。
> 2. 线上静态/AI 预检**放行** `train/` 的合法混合精度加速，但 **切勿盲开 TF32**（任务书 §4.1 明确警告：MTT S5000 上强开 TF32 对 DPA4C 窄通道矩阵**反向减速 55%–81%**，且基线 `musa_runtime.py` 带 forward hook 会报 `RuntimeError`）。
> 3. 配方 4 条静态硬门槛必须自动化校验：
>    - `numb_steps >= 2000`（若 `< 12000`，必须是 100 的整数倍）
>    - `disp_freq >= 100` 且同时整除 `N_warmup` 与 `W`（推荐 100）
>    - `save_freq >= numb_steps`
>    - `validation_data.numb_btch <= 1`

### 训练系统栈提速点（面向 Run1 / Run4）
1. **优化器融合**：替换默认 PyTorch Adam 为 `torch_musa.optim.FusedAdam`（或 multi-tensor fused Adam），显著降低参数更新 kernel 数量（A08 `batch_size=1` 受益极大）。
2. **数据流水线零等待（HBM 驻留 + 异步预取）**：
   - 检查 `training/dev/{A01,A08,G06}.tar.gz` 总大小——MTT S5000 有 **80 GB HBM**，若微调帧集在几十 MB 到几 GB 量级，可直接在训练初始化期将预处理好的坐标/元素/能量/力张量常驻 pinned RAM 甚至直接驻留 GPU 显存，彻底消除每步 CPU DataLoader 拷贝与 collate 开销！
   - 预计算或 GPU 端向量化邻居构建（训练帧构象固定！每帧的邻居图 `(nlist, r_ij)` 在整个训练期**完全不变**！！）——**杀手级洞察**：训练数据的原子坐标是不变的！只要在加载数据集时对每帧预先算好并缓存一次邻居索引（`nlist`），训练 10,000+ 步期间 **每一步都 0 次邻居搜索**，既 100% 数学等价，又能省去海量 CPU/GPU 邻居构图时间！
3. **解除无必要限制与图编译**：
   - 在我们自己的训练运行时中，解除基线 `musa_runtime.py` 强制的 `torch.use_deterministic_algorithms(True)`（在验证精度等价前提下），启用 `torch.compile(backend="inductor")`（设 `torch._functorch.config.donated_buffer = False`）。
4. **融合自定义 MUSA 算子（前向 + 反向训练态）**：
   - 将 DPA4C 描述符前向、对坐标求导（力）以及对参数的二阶反向（double backward）中的关键细粒度散射/归约算子用 Triton-MUSA 或 MUSA C++ 融合。
5. **BF16 / FP16 AMP 实测验证**：
   - 仅针对真正吃 Tensor Core 的稠密层谨慎测试 `bfloat16` autocast（保留坐标差、截断、力导数与 loss 归约为 FP32/FP64），**必须**以本地独立验证集 RMSE 无退化 + 实际步时确实变快（实测对比纯 FP32）作为准入条件，绝不凭猜测开启。

### 训练收敛与配方调优策略（过隐藏集 RMSE 门槛）
- 使用本地 **K 折 / 严格留出验证集**（特别是区分构象温度、组成与未见晶胞）评估 `E_RMSE` 与 `F_RMSE`，同时评估学习率调度（余弦退火 / 指数衰减 + warmup）、力/能损失权重退火（初期重 `pref_f` 快速塑形势能面，后期适度提升 `pref_e` 压低能量偏差）、EMA 权重平滑（若框架原生支持且兼容基线配方）。
- 关注测速分支选择：
  - 若能在 `< 12,000` 步（自适应短配方分支，如 6,000–10,000 步，100 整数倍）充分收敛且精度远超需求，既能大幅压低总墙钟时间远离时间硬门槛，又能把测速窗聚焦在高效稳态段；反之若需要 $\ge 12,000$ 步才能达到最佳泛化精度，则选标准分支（测速窗固定 `(6000, 12000]`），Run1 会跑完全部步数以保精度，Run2/3/4 满 12,000 步截停。务必先以 **验证集高精度** 为第一前提，绝不为省步数牺牲隐藏测试集 RMSE！

---

## 五、阶段三：三道应用课题科学冲分策略（`app_total_score` → 冲 98–100 分）

> 开赛后第一时间细读 `asset/tasks/{A01,A08,G06}.md` 与 `*-application-fields.md`，确认全部评分项权重、模拟协议、截断半径、窗口定义与字段 Schema。同时第一时间核实：**应用自训模型是否允许使用比 Stage 1 更长/全量重划分（`train + validation` 合并）的微调配方**（任务书 §4.2 已明示「仅限应用自训将公开微调数据的 train 与 validation 合并后自行重新划分」）。

### 1. A01：液态多主元合金 CrCoNi（2684 K）近邻结构与化学有序
- **核心观测量**：
  - 6 组偏径向分布函数（pRDF）：$g_{\text{Cr-Cr}}, g_{\text{Co-Co}}, g_{\text{Ni-Ni}}, g_{\text{Cr-Co}}, g_{\text{Cr-Ni}}, g_{\text{Co-Ni}}$；
  - 第一配位壳（主壳 $r_c = 3.5\ \text{\AA}$，敏感性窗口 $3.3\ \text{\AA}$ 与 $3.7\ \text{\AA}$）配位数 $Z_{\alpha\beta}$ 与 Warren–Cowley 化学短程序（CSRO）参数 $\alpha_{\alpha\beta}$；
  - 第二近邻壳层（$3.50\text{–}5.66\ \text{\AA}$）元素对富集/回避与局部密度解耦特征。
- **高分关键点**：
  - 液态多主元合金在 2684 K 下的化学短程序信号通常很微弱（量级 $10^{-2}$），**统计噪声是最大杀手**！
  - 用多独立种子（`runs/<seed>/`）+ 充分弛豫（舍弃前期未平衡态）+ 长时标生产采样压低标准误，确保 $3.3 / 3.5 / 3.7\ \text{\AA}$ 敏感性趋势与主/次壳层富集回避方向完全稳健一致。
  - 确保 `scientific_judgment.json` 中的每一项数值都直接由交付的原生轨迹脚本精确算得（与 Harbor 独立复算零误差）。

### 2. A08：液态二元合金 Ag–Pd（25 at.% & 50 at.% Ag，3063 K）组成响应与自扩散
- **核心观测量**：
  - 两种组成（25% Ag / 50% Ag）下的平衡原子体积 $\Omega$ 与数密度 $\rho$（NPT 平衡极其关键！密度偏差会直接联动 pRDF 首峰与扩散系数）；
  - 三对 pRDF（Ag–Ag, Ag–Pd, Pd–Pd）与首壳配位；
  - Ag 与 Pd 的自扩散系数 $D_{\text{Ag}}, D_{\text{Pd}}$（通过展开坐标 unwrapped coordinates 计算均方位移 $\text{MSD}(t) = \langle |\mathbf{r}_i(t+t_0)-\mathbf{r}_i(t_0)|^2\rangle$，在真实扩散线性区拟合 $D = \frac{1}{6}\frac{d\,\text{MSD}}{dt}$），并做**多时间窗/多副本块平均不确定度评估**，注意有限尺寸修正意识（若协议要求或对照特定晶胞尺寸，严格按官方 `A08.md` 规定的晶胞尺寸执行！）。
- **高分关键点**：
  - 微调数据包含多尺度极小胞，检查力/能量（及可能存在的体积-能量/应力状态方程）拟合精度，避免 NPT 密度漂移！
  - 轨迹输出必须保持 unwrapped 坐标或无跳变折叠（可由 `A08-application-fields.md` 规定格式无损展开），并严格遵守规定的采样步长与核验窗。

### 3. G06：二维单层 InSe（300 K / 500 K）面内热导温度响应与低频声子
- **核心观测量**：
  - 300 K 与 500 K 下的多副本 Green–Kubo 热流自相关函数（HCACF）积分：
    $$\kappa_{\alpha\alpha}(\tau) = \frac{1}{V k_B T^2} \int_0^{\tau} \langle J_\alpha(0)\,J_\alpha(t) \rangle\,dt, \quad \alpha \in \{x, y\}$$
    注意二维体系有效厚度 $h$ 与体积 $V = L_x L_y h$ 的约定，严格以 `G06.md` 为准！
  - 面内热导升温响应（$\kappa(500\text{ K}) < \kappa(300\text{ K})$，Umklapp 散射增强）、面内各向异性（$\kappa_{xx}$ vs $\kappa_{yy}$）与积分截断窗口敏感性；
  - 有限位移法（Finite Displacement）计算力常数矩阵与低频声子谱（`phonon_forces.npz`）。
- **高分关键点（最易翻车也最易拉开分差的题目！）**：
  - **热流公式与防退化**：LAMMPS `compute heat/flux` 对多体神经网络势的维里/质心项（centroid stress）需格外谨慎！必须先核验 `G06.md` 与基线镜像中规定的 LAMMPS 热流计算方式（`compute centroid/stress/atom` vs `stress/atom`），确保热流真实非退化、温度稳定、`heat_current.csv` 含合法 `step / temperature_K / status` 且非零方差。
  - **多副本收敛**：Green–Kubo 在 2D 材料（尤其含弯曲声学支 ZA 的单层 InSe）上长尾相关强、单条轨迹方差极大！务必运行协议允许的最大/充足独立副本数（并保证每条轨迹足够长，做好 NVE 生产段能量守恒验证，避免恒温器阻尼扭曲 HCACF），对平台积分窗做系统的敏感性分析。
  - **低频声子高精度**：有限位移法（微小位移 $\sim 0.01\text{–}0.02\ \text{\AA}$）对势能面二阶导数（力的小变化）极其敏感！必须先将超胞充分弛豫至残余力 $< 10^{-5}\ \text{eV/\AA}$ 再施加有限位移，且推理计算严格使用 FP32+FP64 归约（无噪声、精确保持平移声学求和规则 ASR），防止出现虚频！

---

## 六、关键风险点与开赛首日核查清单

1. **核查 `t4-r4` 镜像内幕**：进入 S5000 DevPod 后立刻读取 `/opt/app-runtime/musa_backend.py`、`/opt/dpa-fast/zero-router/musa_runtime.py`、`lammps_graph_bridge` 源码/符号表、`torch_musa` / `triton` / `mcc` / `deepmd` 版本。
2. **确认 `model_sha256` 绑定口径**：仔细阅读 `contract.md` 与 `*-application-fields.md`，确认应用场景自训模型权重与 Stage 1 线上训练模型的审计联动细则（特别是「阶段一产出模型后进行轻量单点力/能一致性审计留档」的具体逻辑）。
3. **控制机时预算**：MTT S5000 按量计费 17 CNY/h（单卡），4 卡上限（68 CNY/h）。日常开发、单测与 profiling 优先用 **1 卡 DevPod**；仅在最后大批量应用 MD 多副本跑数时短时开 2–4 卡，用完立刻释放并核验配额归零！
4. **每日 1 次有效提交的珍贵性**：本地零 GPU `check_submission.py` + S5000 `selftest_s5000.py` + 本地 9 组四门回归全部通过后再正式 `playground submit`，并且提交前先跑 `--dry-run`。
