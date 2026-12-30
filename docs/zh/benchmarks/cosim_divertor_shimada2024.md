# 专题 2：ITER 偏滤器多物理场滞留与在线步进协同（Shimada 2024 · FESTIM 2.0 / TMAP8）

本专题面向 ITER 三层异质铠装偏滤器单块（**5.5 mm W / 1.0 mm Cu / 1.5 mm CuCrZr**），在 `idaholab/tmap8:latest` 与 `ghcr.io/asipp-neutronics/tricys:latest`（**FESTIM 2.0 + DOLFINx 0.9.0**）中建立 **1D 与 2D 50 脉冲（$80,000\text{ s}$）** 瞬态热-氚耦合模型开展双代码验证，并接入 TRICYS V2.0 **`online_step`**（SSP/FMU + OMSimulator + `OnlineGlobalAuditor`）完成 **48 h（960 步）** 全厂多保真度在线锁步协同（维护于 `tricys_benchmarks/multiscale_cosim_benchmarks/topic2_divertor_shimada2024/`）：

> Shimada, M., Simon, P.-C. A., Icenhour, C. T., & Singh, G. (2024). *Toward a high-fidelity tritium transport modeling for retention and permeation experiments*. **Fusion Engineering and Design**, 203, 114438. DOI: `10.1016/j.fusengdes.2024.114438`

---

## 1. 瞬态不连续界面三项核心数值离散机制

跨 W/Cu 与 Cu/CuCrZr 界面存在 $10^3\text{–}10^4\times$ 的 Sievert 溶解度跳变（$\theta = C_{\text{mobile},i}/K_{S,i}(T)$ 连续）。针对 FESTIM 2.0 默认实现在强变温脉冲下的局限，本专题在 `TransientTDiscontinuousChangeVar` 中建立三项经多工况对照验证的数值机制：

1. **上一时间步温度快照 `T_prev_fn`**：严格离散为 $\frac{u^{n+1}K_S(T^{n+1}) - u^n K_S(T^n)}{\Delta t}$，消除脉冲降温时默认 `K_S(T^{n+1})` 引起的 `+2063%` 虚假质量误差；
2. **归属子域陷阱装配**：按陷阱归属子域 `owner_id` 装配时间导数、其余子域施加 $10^{-8}uv\,dx$ 正则项，有效消除 CG1 共享节点的跨层陷阱泄漏；
3. **溶解度无量纲缩放 $K_{\text{scale}} = 10^8$ + `incremental` 牛顿判据**：保持物理浓度 $c = \hat\theta\hat K$ 严格不变，解决低温强刚性工况（`5 MW/m²`, `809 K`）的牛顿不收敛问题。

---

## 2. 组件级双代码验证（TMAP8 vs FESTIM 2.0，50 脉冲 $80,000\text{ s}$）

主基准采用 **200/200 脉冲拐角精确对齐**的匹配剂量时间网格（解析注入量 `6.269124 mg/m²`，Table 2 脱陷能 `W = 0.85 eV, Cu = 0.50 eV, CuCrZr = 0.83 eV`）：

| 模型配置 | 网格 / 步数 / 并行 | 耗时 [s] | 累计核时 [core·s] | 峰值温度 $T_{\max}$ [K] | W 滞留 [$\text{mg/m}^2$] | Cu 滞留 [$\mu\text{g/m}^2$] | CuCrZr 滞留 [$\mu\text{g/m}^2$] | 三层总滞留 [$\text{mg/m}^2$] | 离散质量残差 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TMAP8 2D（匹配剂量）** | 12×38 / 2,799 步 (8 MPI) | 1,364.30 | 10,914.4 | **1,383.79** | **5.6462** | **89.36** | **536.58** | **6.2721** | **`+0.0001%`** |
| **FESTIM 2.0 2D（匹配剂量）** | 5,557 三角 / 2,050 步 (1 core) | **524.63** | **524.6** | **1,389.41** | **5.6543** | **89.21** | **525.57** | **6.2691** | **`-0.0005%`** |
| *2D 双代码偏差（FESTIM vs TMAP8）* | *主基准* | **2.6× 快** | **20.8× 省** | **+0.41%** | **`+0.14%`** | **`-0.17%`** | **`-2.05%`** | **`-0.05%`** | **均 `<0.001%`** |
| **TMAP8 1D（原网格）** | 160 单元 (1 core) | 77.49 | 77.5 | 1,071.75 | 6.5856 | 52.66 | 167.78 | 6.8061 | +8.57% (vs 解析) |
| **FESTIM 2.0 1D（原网格）** | 160 单元 (1 core) | **7.00** | **7.0** | 1,070.85 | 6.0704 | 54.46 | 176.45 | 6.3013 | +0.51% (vs 解析) |

- **双代码一致性与论文 Fig. 3 核查**：匹配剂量 2D 主基准下 FESTIM 与 TMAP8 在 W（`+0.14%`）、Cu（`-0.17%`）、CuCrZr（`-2.05%`）与总滞留（`-0.05%`）全部满足 $\pm 5\%$ 目标且节省核时 **`20.8×`**；核实论文 Fig. 3 纵轴 `ScInt` 换算（$1\ \text{ScInt} = 0.649474\text{ mg(T)/m}^2$）后，两套代码总滞留相对读图值 `6.684 mg/m²` 偏差约 `-6.2%`（满足 $\pm 10\%$）。
- **1D vs 2D 几何效应分离**：1D 对称轴因忽略 2D 拐角导热路径低估峰值温度 `318.6 K`，使 2D 的 Cu/CuCrZr 滞留分别是 1D 的 `1.64×` 和 `2.98×`；1D/2D 网格与 5 档时间步收敛验证证实该差异源于真实二维几何效应。

=== "早脉冲、50 脉冲验证、空间剖面与效率矩阵"

    ![早脉冲热-氚循环响应](../assets/images/benchmarks/cosim_topic2/Fig01_pulse_thermal_tritium_cycles.png)
    ![50 脉冲三层滞留双代码验证](../assets/images/benchmarks/cosim_topic2/Fig02_50pulse_retention_dual_code.png)
    ![对称轴浓度与温度剖面](../assets/images/benchmarks/cosim_topic2/Fig03_symmetry_axis_profiles.png)
    ![双代码验证矩阵与计算效率](../assets/images/benchmarks/cosim_topic2/Fig04_1d_vs_2d_and_performance.png)

---

## 3. TRICYS V2.0 `online_step` 48 h（960 步）全厂在线协同集成

在同一 14 子系统 Modelica / OMSimulator SSP/FMU 底座下开展 48 h 受控三保真度对比（$140\text{ m}^2$ 偏滤器，全幅值脉冲）：

| 对比维度（48 h 末态） | Case A：受控 0D 集总 | Case B：等温连续 1D FESTIM | Case C：Shimada-2024 三层热-氚 FEM | 工程物理意义 |
| :--- | ---: | ---: | ---: | :--- |
| **总耗时 [s]** | `53.02` | `66.41` | **`62.26`** | 完整三层热-氚锁步协同仍保持分钟级效率（单机纯 0D 基准 `8.25 s`） |
| **SDS 48 h 末态 [g]** | `1319.18` | `1319.18` | **`1319.18`** | 与单机纯 0D 基准（`1319.27 g`）偏差仅 `-0.006%` |
| **偏滤器滞留 `div` [g]** | `0.03334` | `1.2203` | **`1.3809`**（W `0.5602` / Cu `0.0279` / CZ `0.7927`） | 0D 集总低估壁面滞留 **`41.4×`**；等温连续近似低估 `11.6%` |
| **冷却水回路 `coolant_pipe.I[1]` [g]** | `5.3224` (**+33.1%**) | `4.1509` (+3.8%) | **`3.9979`**（高保真基准） | 微观陷阱“海绵效应”降低冷却水氚负担 **24.9%** |
| **960 步 `OnlineGlobalAuditor`（`max|R|` / 越阈）** | `0.0794 g` / **0 步** | `0.0849 g` / **0 步** | **`0.0793 g`（`-0.0026%`）/ 0 步** | 全部 960 步远低于 `0.5 g` 告警与 `50 g` 熔断阈值 |

![TRICYS 在线步进三方全厂协同对比](../assets/images/benchmarks/cosim_topic2/Fig05_0d_online_step_comparison.png)
