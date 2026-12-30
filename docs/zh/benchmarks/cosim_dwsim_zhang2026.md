# 专题 3：CFEDR 三塔闭环 I-ISS 复现与离线查表协同（Zhang 2026 · DWSIM 9.0.5）

本专题在统一 All-in-One Docker 容器（原生集成 **`.NET 8 + DWSIM 9.0.5 + pythonnet`**）内构建 CFEDR 三塔 + 双催化平衡器 + 第 15 级液相侧线采出（`SR2`）闭环 I-ISS 流程，完成原生 DWSIM 9.0.5 与独立 MESH+Stichlmair 交叉验证、二维响应面构建、5-DOF 可行域寻优，并通过 TRICYS V2.0 **`offline_table`** 引擎开展 **120 h** 变工况全厂动态协同（维护于 `tricys_benchmarks/multiscale_cosim_benchmarks/topic3_dwsim_zhang2026/`）：

> Zhang, S., Lan, Y., Zhang, X., & Zheng, S. (2026). *Optimization of tritium inventory in an isotope separation system based on Aspen Plus*. **International Journal of Hydrogen Energy**, 277, 157600. DOI: `10.1016/j.ijhydene.2026.157600`

!!! important "核心复现口径与证据分层"
    **主要 `C1–C4` 已在文献锚定校准模型中复现**（严格 Table 7 印刷 `DF1=0.8280` 存量 `37.771 mol / -3.07%`、`C2=89.69%` 未达标；三位小数舍入边界 `DF1=0.8285` 存量 `38.318 mol / -1.67%`、`C1–C4` 全通过）；**`C5` 仅在当前自算水力模型下满足**；**`C6`（压降）与总热负荷（偏低 `5.9%–6.1%`）仍未复现**。Wang 2022 容器体积与 PR 偏心因子属于**文献锚定校准假设**，而非无拟合硬修复。

---

## 1. 原生 DWSIM 9.0.5 三塔闭环 vs Aspen Plus 定量对标

采用 **`Naphtali–Sandholm` (`tol=1e-6`) + Anderson (DIIS)** 闭环加速与 `PVF (VF=0)` 饱和液相进料，全厂氚元素残差收敛至 `1.01×10⁻⁹ ~ 1.87×10⁻⁶ mol T₂-eq/h`：

| 指标 | Base: Aspen | Base: **DWSIM NS** (`SR2=0.595`) | Base: **DWSIM NS** (`SR2=0.600`) | OPT: Aspen | OPT: **DWSIM NS** (`DF1=0.8280`) | OPT: **DWSIM NS** (`DF1=0.8285` 舍入边界) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **总热负荷 $Q_N$ [kW]** | `7.892` | `7.556 (-4.3%)` | `7.503 (-4.9%)` | `2.840` | `2.668 (-6.1%)` | `2.673 (-5.9%)` |
| **总氚滞留 $H_{\text{tot}}$ [mol]** | `100.155` | **`102.447 (+2.29%)`** | `103.728 (+3.57%)` | `38.969` | **`37.771 (-3.07%)`** | **`38.318 (-1.67%)`** |
| **`C1` WDS 含氚** (`<= 1e-7`) | `1.60e-7` | **`5.41e-8`** (✓) | **`6.49e-8`** (✓) | `1.04e-8` | **`1.92e-9`** (✓) | **`2.05e-9`** (✓) |
| **`C2` SDS-T₂ 纯度 [%]** (`>= 90%`) | `90.93` | `89.10` | **`91.28`** (✓) | `90.00` | `89.69` (✗) | **`90.02`** (✓) |
| **`C3` CD2 侧线 D₂ [%]** | `99.61` | **`99.82`** (✓) | **`99.82`** (✓) | `98.04` | **`98.62`** (✓) | **`98.62`** (✓) |
| **`C4` 氚回收率 [%]** (`>99.99%`) | `>99.99` | **`99.99702`** (✓) | **`99.99643`** (✓) | `>99.99` | **`99.99995`** (✓) | **`99.99994`** (✓) |

- **PR 偏心因子 $\omega$ 与 `HT/D2` 挥发度反转**：在真实 Souers 偏心因子下 $\text{HT}$ 比 $\text{D}_2$ 更易挥发，三塔无第 4 塔构型导致 `WDS` 含氚飙升至 `4.03×10⁻²`；锚定 Wang (2022) PR 体制后 `HT` 沉向 `CD2` 塔釜（与论文 Fig. 4(c) 一致），`WDS` 含氚降至 `1.92×10⁻⁹`。
- **水力与热负荷透明审计**：`C6` 在自算塔径（`2.81–4.44 mmH₂O/m`）及直接代入 Table 6 印刷塔径下均低于 `5.5 mmH₂O/m` 限值（缺失 Aspen 内置 `PALL` 填料常数），明确标为未通过；OPT 热负荷偏低 `5.9%–6.1%` 源于校准 PR 体制下 $\Delta H_{\text{vap}}(\text{D}_2)$ 偏低 `-5.01%`，不以热负荷反拟合 $\omega$。

=== "三塔剖面、HT 挥发度反转与灵敏度查表"

    ![DWSIM 三塔组分分布剖面](../assets/images/benchmarks/cosim_topic3/Fig01_dwsim_column_profiles.png)
    ![跨代码对标与 HT 挥发度反转](../assets/images/benchmarks/cosim_topic3/Fig02_holdup_duty_and_ht_reversal.png)
    ![灵敏度规律与二维离线查表](../assets/images/benchmarks/cosim_topic3/Fig03_sensitivity_and_lookup.png)

---

## 2. 敏感性规律、35 节点响应面与 5-DOF 可行域

- **TEP 流量（50–500 mol/h）与含氕比（1%–50%）扫描**：四档纯度（85%/90%/92%/95%）流量线性度 $R^2 = 1.0000$；含氕比全约束可行子集均满足严格负斜率且 $R^2 \in [0.9806, 0.9865]$（满足论文 `$R^2 > 0.97$`）。
- **35 节点二维响应面与 5-DOF 可行域**：优化查表（`iiss_lookup_optimized.csv`）达到 **`35/35`** 全约束可行（基线定参数查表仅 `1/35`）；5-DOF 寻优 5/5 测点全部收敛至 `CONVERGED_FEASIBLE`；动态变工况代理与离网直接 MESH 对账末态/周期平均存量误差均 **`<= 0.37%`**（`SDS_T` 分流差 `< 0.0001 pp`，`WDS_H` 分流差 `<= 2.03 pp`）。

---

## 3. TRICYS V2.0 `offline_table` 120 h 全厂动态协同

通过质量守恒隐式欧拉松弛处理器（`zhang2026_dwsim_handler.py`，支持 `bounds_policy` / `split_closure_policy` / `feasibility_policy` 策略门控）接入 `example_model.Cycle` 运行 `120 h`：

| 算例（120 h，初始 `SDS = 3,000 g`） | 总耗时 [s] | 最低储量 `SDS_min` [g] | 末态 `SDS_end` [g] | 末态 `I_ISS` 滞留 [g] | 末态 `SDS + I_ISS` [g] | 可行入口氚质量占比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Case A：纯 0D 集总基线** | `7.25` | `1,136.61` | `1,497.05` | `501.45` | `1,998.50` | 0D 参照 |
| **Case B：Base-case 查表** | `18.26` | `1,616.82` | `1,982.38` | `14.90` | `1,997.27` | `0.0%` (`diagnostic_only`) |
| **Case C：Optimized 查表** | **`16.89`** | **`1,564.63`** | **`1,904.57`** | **`92.70`** | **`1,997.27`** | **`98.07%`**（域内 `100%` 可行） |

![TRICYS 离线查表全厂协同对比](../assets/images/benchmarks/cosim_topic3/Fig04_0d_offline_table_4way.png)

- **Case C 全域内零违约**：全 120 h 纯度/WDS/回收率违约均为 `0.0 h`（仅 `t = 0` 启动爬坡前 `8.55 h` 低于 `20 mol/h` 查表下界，占累计入口氚质量 `1.93%`），代理内部元素残差上限 `T: 3.39×10⁻¹¹ g`、`D: 3.89×10⁻¹¹ g`。
- **非设计低负荷边界说明**：在 `example_model.Cycle` 低负荷区（`~35–40 mol/h`），定参数 Case B 完全失配（`feasible_mass_frac = 0.0%`）而持液塌缩至 `14.90 g`，因此不将不可行 Case B 与满足约束的 Case C 直接作差视作优化收益。
