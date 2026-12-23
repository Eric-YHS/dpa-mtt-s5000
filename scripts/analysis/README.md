# 应用题离线科学分析与交叉验算工具箱

> 本目录存放面向 **A01（CrCoNi 液体）**、**A08（Ag–Pd 液体）**、**G06（单层 InSe）** 的纯 NumPy 物理统计分析核心模块。
> 正式开赛下载 `asset/tasks/{A01,A08,G06}-application-fields.md` 后，仅需对接官方文件格式/字段名，即可与线上 Harbor 评分器做 100% 数值交叉校验。

## 模块列表

- `a01_prdf_csro.py`
  - 三斜晶胞最小像偏径向分布函数 $g_{\alpha\beta}(r)$（6 组元素对）
  - 第一配位壳（$3.3 / 3.5 / 3.7\ \text{\AA}$ 敏感性）与第二近邻壳层（$3.50\text{–}5.66\ \text{\AA}$）配位数 $Z_{\alpha\beta}$
  - Warren–Cowley 化学短程序（CSRO）参数 $\alpha_{\alpha\beta}$ 与多副本均值/标准误统计
- `a08_diffusion_rdf.py`
  - 平衡原子体积 $\Omega$ 与数密度 $\rho$ 统计
  - 二元液态三对 pRDF 与首壳配位
  - 基于 $O(T \log T)$ FFT 多时间原点均方位移 $\text{MSD}(t)$、Einstein 自扩散系数 $D_{\text{Ag}}, D_{\text{Pd}}$ 及多窗口敏感性/块平均误差棒
- `g06_gk_phonon.py`
  - 多副本 Green–Kubo 热流自相关函数（FFT-HCACF）与累积热导率积分 $\kappa_{xx}(\tau), \kappa_{yy}(\tau)$（精确 LAMMPS metal 单位换算至 $\text{W/(m}\cdot\text{K)}$）
  - 防退化自检（非零方差、温度稳定性、窗口敏感性、面内各向异性与 300 K / 500 K 升温响应比）
  - 有限位移力常数矩阵、声学求和规则（ASR）诊断、虚频检测与低频声子态密度（THz）
