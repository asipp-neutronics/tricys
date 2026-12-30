# 专题 1：CFETR 低温蒸馏 ISS 复现与参数注入协同（Wang 2022 · `h2iso`）

本专题在统一 All-in-One Docker 容器内使用开源低温蒸馏 MESH 求解器 **`h2iso`**（CasADi / IPOPT）及自包含立方 EOS / 非 CMO 逐级焓衡算基准，复现了 CFETR 内循环四塔 **ISS-I** 与外循环三塔 **ISS-O** 流程，并通过 TRICYS V2.0 原生 **`parameter_injection`** 引擎完成 **240 h（10 天）** 6 组分分子级全厂协同验证（维护于独立伴随仓库 `tricys_benchmarks/multiscale_cosim_benchmarks/topic1_h2iso_wang2022/`）：

> Wang, X., Zeng, Q., Shi, W., & Chen, H. (2022). *Hydrogen isotope inventory evaluation of hydrogen isotopes separation system of CFETR using Aspen Plus simulator*. **Fusion Engineering and Design**, 177, 113078. DOI: `10.1016/j.fusengdes.2022.113078`

---

## 1. 物性、催化平衡与公开文献口径审计

1. **VLE 蒸气压对标**：在核心工作温度 `24.0 K` 下，`h2iso` Souers 关联式与 Wang (2022) Table 4 三常数关联式对 6 种氢同位素分子（$\text{H}_2, \text{HD}, \text{HT}, \text{D}_2, \text{DT}, \text{T}_2$）的相对误差控制在 `-1.60% ~ +2.71%`。
2. **定位 `K_eq(298 K)` 关键参数偏差**：`h2iso` 默认 `equilibrium.json` 中 `H2 + T2 ⇌ 2HT` 平衡常数取 `3.9806`，较论文 Table 3 标准吉布斯自由能导出的精确值 `2.5692` 偏高 `+54.9%`。修正后，`ISS-O CD1` 顶排气 `HT` 摩尔分数由超标的 `8.64×10⁻⁵` 压降至 **`1.69×10⁻¹⁴`**，`CD1` 滞留量暴降 **`2,719×`**（`6.5262 → 0.0024 mol`），`CD3` 釜 `T2` 纯度达 **`99.9583%`**（文献 `99.9632%`）。
3. **三项文献公开参数细节核查**：确认 Table 5 `ISS-I CD1` 进料 `TEP:500` 实为第 `50` 级；7 塔再沸器分项核对强支持有效再沸器容积 `V_N ≈ 1.0×10⁻⁴ m³`；Eq. (13) 填料液相体积因子与 Eq. (9) 自洽口径为 $V\varepsilon\varepsilon_j = 0.02V$。

![VLE 与 K_eq 根因对比](../assets/images/benchmarks/cosim_topic1/Fig01_vle_and_keq_root_cause.png)

---

## 2. 组件级复现：理想 VLE 基线 vs 立方 EOS + 非 CMO 受控对照

严格区分两层无级效率拟合（`E = 1.0`, $k_{ij} = 0$）、无填料体积乘数口径（单位：`mol T₂` 当量；论文第 6 节声明经验持液率参数引入约 `10%–15%` 估计不确定度）：

| 系统 / 算例（`E = 1.0`，无填料乘数） | EOS / 焓模型 | `V_N` [m³] | 总存量 [mol] | 相对文献偏差 | 关键分塔指标 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **ISS-I 文献参照** | Aspen Plus | — | `26.3239` | — | `CD1=4.865, CD2=1.439, CD3=19.967, CD4=0.053` |
| ISS-I 理想 VLE 基线（`K_eq` 修正，Souers；`PLXANT` 为 `17.0229 / -35.33%`） | `Souers` / CMO | `2.0e-4` | `16.8884` | `-35.84%` | `CD2=1.475 (+2.5%), CD3=14.266 (-28.6%)` |
| ISS-I 立方 EOS（CMO） | `wang2022-pr` | `1.0e-4` | **`22.4553`** | **`-14.70%`** | `CD2=1.418 (-1.5%), CD3=19.113 (-4.3%)` |
| **ISS-I 立方 EOS + 非 CMO（液/气）** | **`wang2022-pr` / `H-A`** | **`1.0e-4`** | **`22.5772–22.6367`** | **`-14.23% ~ -14.01%`** | 进入论文 `15%` 不确定度范围；`eb <= 4.3e-7 W` |
| **ISS-O 文献参照** | Aspen Plus | — | `2.4847` | — | `CD1=0.0014, CD2=1.2944, CD3=1.1889` |
| ISS-O 理想 VLE 基线（`K_eq` 修正，Souers；`PLXANT` 为 `4.6511 / +87.19%`） | `Souers` / CMO | `2.0e-4` | `4.6664` | `+87.81%` | `CD3` 釜 `T2=99.9583%`，总滞留偏高 |
| ISS-O 立方 EOS（§2.3 `HT-only`, CMO） | `wang2022-srk` | `1.0e-4` | **`2.7550`** | **`+10.88%`** | `6` 端温 `0.02–0.08 K`，`CD2 H_VP -1.5%` |
| **ISS-O 立方 EOS + 非 CMO（液/气）** | **`wang2022-srk` / `H-A`** | **`1.0e-4`** | **`2.7896 / 2.7958`** | **`+12.27% / +12.52%`** | 气相分支全部 `6` 项热负荷对齐至 **`0.6%–3.4%`**，`CD2 HT50% = 60.35` 级（Fig. 16 `60.37`） |

!!! note "口径边界说明"
    因 ISS-I 与 ISS-O 较优结果分别取自 `wang2022-pr` 与 `wang2022-srk`，不合称为单一 EOS 下的无校准预测精度；按停止条件不引入填料乘数或反拟合 $k_{ij}$。

=== "ISS-I / ISS-O 塔内分布与滞留量分解"

    ![ISS-I 塔内温度与组分分布](../assets/images/benchmarks/cosim_topic1/Fig02_issi_stage_profiles.png)
    ![ISS-O 塔内分布修正前后对比](../assets/images/benchmarks/cosim_topic1/Fig03_isso_stage_profiles.png)
    ![滞留量分解与热负荷 CMO 效应](../assets/images/benchmarks/cosim_topic1/Fig04_inventory_breakdown_and_physics.png)

---

## 3. TRICYS V2.0 `parameter_injection` 240 h 全厂协同验证

将组件级解算结果通过 `Generic_ISS_Adapters.ISS_I_Adapter` 与 `ISS_O_Adapter` 接入 `example_model.Cycle`，按纯氚进料基准 $\tau_{T,k} = H_{T,k}/\dot{m}_{T,\text{feed},k}$ 注入，在 24 个 10 h 脉冲周期（`240 h`）内对比四组对照实验：

| 工况 | 求解耗时 | `SDS` 最低存量 (g) | `SDS` 240 h 存量 (g) | `I-ISS` 240 h 滞留 (g) | `O-ISS` 240 h 滞留 (g) | `O-ISS` 排气漏氚 (g) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Case 0 (`0D Lumped`)** | `8.54 s` | `1,136.61` | `1,558.64` | `501.45` | `132.86` | — |
| **Case 1 (`ParamInject Default`)** | `7.90 s` | `1,084.64` | `1,516.81` | `657.52` | `19.79` | `1.55×10⁻⁵`（WDS 开启即泄露） |
| **Case 2 (`ParamInject Physics-Fixed`)** | **`7.64 s`** | **`1,545.86`** | **`1,958.40`** | **`179.30`** | `55.77` | **`0.0`（`<10⁻¹²`）** |
| **Case 3 (`ParamInject Wang2022 Ref`)** | `8.55 s` | **`1,427.21`** | **`1,859.19`** | **`311.00`** | `23.44` | **`0.0`（`<10⁻¹²`）** |

![0D 全厂参数注入协同仿真对比](../assets/images/benchmarks/cosim_topic1/Fig05_0d_param_inject_comparison.png)

- **闭环放大与安全边界传导**：`tau = 1.0 h` 的简化近似在 `ISS-I` 约 4 倍内循环中被显著放大，导致 `SDS` 最低存量被额外拉低 **`343–461 g`**；未修正 `K_eq` 会在 `t ≈ 215 h` `WDS` 开启瞬间触发 `O-ISS` 排气漏氚飙升 6 个量级，修正后完全归零。
- **高效长周期推演**：全厂 10 天 6 组分分子级协同仅需 **`7.64 s`**，优于纯 0D 集总模型（`8.54 s`）。
