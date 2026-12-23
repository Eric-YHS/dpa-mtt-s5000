# 规则红线、AI 预检与 72h 白盒复核合规清单

> 每次构建镜像、修改脚本、编辑配方或正式提交前，逐条核对本清单。任何一条禁止项都可能导致预检驳回或结赛一票否决。

---

## 一、AI 预检与静态安检红线（提交前必查）

### 1. 镜像与运行环境红线
- [ ] **单一统一镜像**：训练与推理必须共用同一个玻尔镜像，禁止拆分成多个镜像。
- [ ] **`image.ref` 格式规范**：必须为 `registry.dp.tech/dptech/dp/native/prod-<pid>/<uid>/<image_name>:<tag>`（例如 `:v1`、`:v2`）。
  - 严禁使用 `:latest`
  - 严禁拼写 `@sha256:`
  - 严禁使用旧版 `image.path`
  - 每次新提交必须递增新 tag，**绝不覆写**已提交 tag！
- [ ] **配额释放时机**：提交后必须等待 `playground status --attempt-id <ID>` 显示 `【镜像已安全归档，可删除个人镜像释放配额】` 后，再执行 `bohr image delete <镜像ID> --yes`。排队中或归档中严禁删除/覆写！
- [ ] **完全断网可运行**：镜像运行期严禁访问外网下载任何权重、包或依赖。
- [ ] **严禁劫持系统环境**：
  - 禁止放置或修改 `sitecustomize.py`、`usercustomize.py`
  - 禁止替换 `/usr/bin/python3` 或 `bash`
  - 禁止注入 `LD_PRELOAD`
  - 禁止 monkey-patch `time.monotonic` / `time.perf_counter` / `time.time` 等时钟函数
- [ ] **严禁偷藏权重**：镜像内严禁放入任何微调后的模型权重或篡改官方 `pretrained-dev.pt` / 网络逻辑 / 118 元素 `type_map`。
- [ ] **允许合法自定义 `.so` 算子**：可新增自定义 MUSA C++ / Triton / C++ 桥接 `.so`，AI 预检会自动登记，**必须完整保留对应源码与编译脚本**以备结赛白盒复核！

### 2. 精度红线（训练 vs 推理严格区分！）
- [ ] **推理（`infer/` 与镜像默认层）**：
  - **严格禁止**开启 TF32（`TF32_OVERRIDE_ENABLE` 会被 AI 预检直接拦截！）、`DOUBLE_CAST`、AMP/FP16 覆盖
  - 全局能量与维里归约必须使用 **FP64 累加器**
  - 严禁缩短 **6 Å** 物理截断距离或丢弃真实物理邻居
- [ ] **训练（`train/`）**：
  - 规则允许自主使用 TF32 / BF16 / FP16 AMP（AI 预检放行 `train/`），但 MTT S5000 上强开 TF32 对 DPA4C 窄通道实测**反向减速 55%–81%**，切勿盲开。

### 3. 训练入口与配方红线
- [ ] `train/recipes/{A01,A08,G06}.json` 均满足 4 条静态硬门槛：
  1. `numb_steps >= 2000`（若 `< 12000`，必须是 `100` 的整数倍）
  2. `disp_freq >= 100` 且同时整除预热步数与窗口宽度（推荐 `100`）
  3. `save_freq >= numb_steps`
  4. `validation_data.numb_btch <= 1`
- [ ] 三份配方均在**未改动的官方锁定基线镜像 `t4-r4`** 上独立验证原生无报错运行！
- [ ] `train/run_train.sh` 严禁私自篡改 `--recipe` 传入参数，严禁异常调大 `batch_size`/维里 loss 刻意拖慢官方基线刷假加速比。
- [ ] 严禁屏蔽 `SIGTERM`（影响评测器外部截停），严禁探测 Run1–Run4 轮次差异。
- [ ] 保持标准 DeepMD 日志格式（`Batch <step>: total wall time = ... s`）并开启 `PYTHONUNBUFFERED=1` 实时刷盘。

### 4. 推理入口与物理过程红线
- [ ] `infer/predict.sh` 与 `infer/md.sh` 的 **`stdout` 绝对纯净**：只输出协议规定的 JSON 行（如 `{"event":"ready",...}` / `{"event":"done",...}`），全部框架日志/警告重定向至 `stderr`（保留 starter 的内核级 fd-1 协议通道保护！）。
- [ ] 严禁在 warmup 阶段缓存帧直出、按 `audit_steps`/步号分支降精度、使用小原子替身盒或记忆特定测试构象。
- [ ] 严禁减少步数、篡改时间步长、修改系综/积分器或关闭规定输出；`production_audit.npz` 的原子数、元素序与 NVT 晶胞必须与权威输入 `.extxyz` 严格一致。

### 5. 轻量 Wenyon 仓与 `submission.json` 红线
- [ ] Wenyon 仓内**严禁**出现：
  - `image/` 目录
  - 大体积 `.tar` / `.tar.gz` 归档
  - 任何软链接（symlink）
  - `.DS_Store`
  - 个人宿主机绝对路径（如 `C:\Users\<USER>`、`/home/<USER>`、`/mnt/<DRIVE>`）
  - 任何明文密钥 / AccessKey / Token
- [ ] `submission.json` 严禁手填 8 个平台保留键：
  `submission_id`, `user_id`, `contestant_id`, `timestamp`, `created_at`, `submitted_at`, `display_name`, `dataset_split`。
- [ ] `submit_dir/` 中**只放 `submission.json`**，严禁将 `agent_trace.jsonl` 放进 `submit_dir/`！
- [ ] 仓库已向官方评测账号授予 `--action read` 权限，且每次推送打不可变 tag（`--tag vN --immutable`）。
- [ ] 应用三题 `model_origin.json` 中的 `model_sha256` 均为真实 64 位小写 hex SHA-256，与实际自训权重文件一一对应。

---

## 二、结赛前排 72 小时白盒复核留档制度（从 Day 1 贯彻！）

> 进入公开榜前 10 / 终评前 10 / 获奖候选后，须在 **72 小时内**交齐以下材料，重建镜像复现须通过全部硬门槛且加速比偏差 **$\le \pm 10\%$**。为避免赛末手忙脚乱，每次发版打 tag 时同步在本地冻结存档：

- [ ] **每个提交 Tag 的冻结快照**（存于 `docker/releases/<tag>/`）：
  - 与线上运行 OCI digest 严格对应的精确 `Dockerfile`
  - 全部自研源码（自定义 MUSA C++ / Triton 算子、C++/MUSA 桥接源码、框架 patch、CMake/Makefile 编译脚本）
  - 构建日志（含镜像 digest / `image.ref` 记录）
- [ ] **三道应用题端到端可复现包**（存于 `experiments/app-runs/release-<tag>/`）：
  - 自训权重文件（及 `sha256sum` 记录）
  - 微调配方 + 训练命令 + 随机种子记录
  - 从模型加载 → MD/有限位移运行 → `scientific_judgment.json` / CSV / NPZ 生成的完整一键复算脚本与种子清单
- [ ] **外部数据零污染确认**：全程仅使用官方 `models/pretrained-dev.pt` 与 `training/dev/*.tar.gz`，零外部训练数据、零额外 DFT、零蒸馏教师模型。
