# JIN2026_CFEDR 工程基准与 1:1 文献复现报告

TRICYS V2.0 的全厂工程级氚燃料循环建模与跨尺度多物理场协同仿真严密对标 **CFEDR**（中国聚变工程实验堆/示范堆）系统仿真基准文献：

> Jin, C., Zhang, X., Gui, L., Jiang, Y., & Zheng, S. (2026). *CFEDR tritium fuel cycle model and tritium self-sufficiency analysis*. **Fusion Engineering and Design**, 228, 115766. DOI: `10.1016/j.fusengdes.2026.115766`

---

## 1. 独立伴随仓库综合验证结论（`tricys_benchmarks/reference_paper_benchmarks/jin2026_cfedr/`）

在独立伴随仓库 `tricys_benchmarks`的 `reference_paper_benchmarks/jin2026_cfedr/` 目录下，托管了严格对齐 Jin et al. (2026) Fig. 1 与 Tables 1–3 的 **18 节点**纯 Modelica 模型（`models/JIN2026.mo`，`CFEDR.Cycle`）及 **10 份独立 Schema 2.0 配置文件**，通过原生 `python -m tricys run` 完整复现了论文 **Table 4 与全部 12 幅主体仿真图表（Fig. 2–Fig. 13）**：

- **全厂质量守恒与模型体检**：`tricys model review` 零异常通过（`status = PASS, findings = 0`，19 个存量观测量、128 个参数）；400 天基准瞬态全周期 18 节点全厂质量守恒残差峰值仅为 **`2.489e-07 g`**（末态 `2.481e-07 g`）。
- **27 项定量基准对标精度**（`data/jin2026_vs_literature_comparison.csv`）：
  - **平均相对误差（MRE）**：**`0.402%`**
  - **最大相对误差**：**`2.632%`**（出现在 `Fig. 6` `DF = 0.50` 工况：`2.638 kg` vs 文献 `2.57 kg`）

---

## 2. Table 4 与基准瞬态动力学复现（Fig. 2–Fig. 4）

### 2.1 Table 4 关键自持指标对照

| 核验指标 | 工况条件 | 文献报道值 | TRICYS / `JIN2026.mo` 实测值 | 相对误差 |
| :--- | :--- | :---: | :---: | :---: |
| 最小启动赤字 ($I_0 - I_{\min}$) | $P_{\text{fus}}=1.5\text{ GW}, \text{DF}=0.9, \Lambda=1.1$ | `3211.9 g` | **`3211.72 g`** | `0.0056%` |
| 存量拐点时刻 $t_m$ | 基准脉冲（`burn_T = 1.5 h`） | `171.5 h` | **`171.50 h`**（`7.15 d`） | **`0.000%`** |
| 存量倍增时间 $t_d$ | 400 天全厂基准（`sds -> 7000 g`） | `350.9 d` | **`350.42 d`**（`8410.0 h`） | `0.138%` |
| 5 年所需最低 $\text{TBR}_r = 1.039$ 储备量 $I_r$ | $\text{DF}=0.5, I_S^0 = 3726\text{ g}$ | `1150 g` | **`1150.17 g`**（$t_d = 4.94\text{ yr}$） | `0.015%` |

![Fig. 2 基准 SDS 存量演化](../assets/images/benchmarks/jin/Fig02_sds_evolution.png)

### 2.2 高滞留子系统排序与门槛溢出延迟（Fig. 3–Fig. 4）

在 `stepSize = 0.05 h`（3 分钟分辨率）的 15 天高分辨率仿真中，模型完整再现了 >50 g 主力滞留单元的分级结构以及从上游到下游的“门槛填满-溢出级联”延迟时序：

| 子系统节点 | 文献稳态滞留 (§3.1.2) | TRICYS 第 15 天实测值 (`g`) | 文献溢出开启时刻 (§3.1.3) | TRICYS 溢出时刻 (`h`) |
| :--- | :---: | :---: | :---: | :---: |
| **真空抽气系统 (`ps`)** | `~680 g` | `663.56 g`（停堆段波谷） | `~1.92 h` | **`1.95 h`** |
| **废气净化系统 (`tep`)** | `~660 g` | **`662.45 g`** | — | `1.95 h` |
| **内部同位素分离 (`i_iss`)** | `~597 g` | **`597.18 g`** | `~10.1 h` | **`10.05 h`** |
| **第一壁/偏滤器冷却净化 (`cps_pfc`)** | `~500 g` | `522.23 g` | `~54.0 h` | **`54.05 h`** |
| **氚提取系统 (`tes`)** | `~308 g` | **`308.19 g`** | `41.9 h` | **`41.95 h`** |
| **包层增殖区 (`bz`)** | `~228 g` | **`227.03 g`** | 即时流出 | `~0.00 h` |
| **外部同位素分离 (`o_iss`)** | `<150 g` | `118.01 g` | `50.4 h` | **`50.40 h`** |
| **水除氚系统 (`wds`)** | `<50 g` | `16.64 g` | `99.0 h` | **`99.00 h`** |

![Fig. 3 高滞留子系统存量演化](../assets/images/benchmarks/jin/Fig03_subsystems_inventory.png)
![Fig. 4 子系统门槛溢出对数曲线](../assets/images/benchmarks/jin/Fig04_subsystems_outflow.png)

---

## 3. 单因素参数敏感性 1:1 对标（Fig. 5–Fig. 13）

按照论文 §3.2.1 与 Eq. (3) 物理定义，基准工况（`1500 MW, DF = 0.9`）下的应急储备量为 **`200 g`**（基线启动总量为 `3211.7 + 200 = 3411.7 g = 3.41 kg`）；随堆芯有效聚变燃耗率（$P_{\text{fus}} \cdot \text{DF}$）变化时，应急储备按比例标度为 $I_r = 200 \cdot (P_{\text{fus}}/1500) \cdot (\text{DF}/0.9)$：

- **聚变功率（`Fig. 5`，`100–3000 MW`）**：`100 MW` 为 **`1.507 kg`**（文献 `1.52 kg`，误差 `0.87%`）、`1500 MW` 为 **`3.412 kg`**（文献 `3.41 kg`，误差 `0.05%`）、`3000 MW` 为 **`5.454 kg`**（文献 `5.44 kg`，误差 `0.26%`）；$t_m$ 由 `26.73 d` 降至 `6.59 d`。
- **单脉冲占空比与脉冲时长（`Fig. 6–7`）**：`DF = 0.50–0.99` 下启动库存从 `2.638 kg`（文献 `2.57 kg`）升至 `3.590 kg`（文献 `3.57 kg`），$t_m$ 由 `8.31 d` 缩短至 `7.07 d`；单脉冲时长从 `10 min` 拉长至 `3 h` 使启动需求从 `3.387 kg` 微升至 `3.434 kg`，Days 2–14 局部视野完整呈现锯齿振幅增长。
- **燃烧份额与加料效率（`Fig. 8–9`）**：$f_b = 2\% \to 10\%$ 使启动库存从 `5.824 kg`（文献 `5.82 kg`）大幅降至 `2.607 kg`（文献 `2.60 kg`）并再现 $>8\%$ 后的 $t_m$ 微弱回升；$\eta_f = 10\% \to 98\%$ 使启动库存从 `9.859 kg`（文献 `~9.8 kg`）陡降至 `2.632 kg`（文献 `~2.6 kg`）。
- **TBR 与 DIR（`Fig. 10–13`）**：`TBR = 1.05–1.20` 将 $t_m$ 从 `8.67 d` 提前至 `5.83 d`，并使第 8 天 BZ 存量由 `216.7 g` 增至 `247.7 g`（文献 `~215 -> ~245 g`）；`DIR = 10%–85%` 使启动库存从 `4.903 kg`（`4.90 kg`）降至 `3.416 kg`（`3.41 kg`），`I-ISS` 稳态存量由 `2083 g` 压低至 `597 g`。

=== "堆芯功率与脉冲参数（Fig. 5–8）"

    ![Fig. 5 聚变功率](../assets/images/benchmarks/jin/Fig05_startup_vs_power.png)
    ![Fig. 6 占空比](../assets/images/benchmarks/jin/Fig06_startup_vs_df.png)
    ![Fig. 7 脉冲时长](../assets/images/benchmarks/jin/Fig07_sds_vs_pulse_period.png)
    ![Fig. 8 燃烧份额](../assets/images/benchmarks/jin/Fig08_startup_vs_burn_fraction.png)

=== "加料、增殖与内循环（Fig. 9–13）"

    ![Fig. 9 加料效率](../assets/images/benchmarks/jin/Fig09_startup_vs_fueling_efficiency.png)
    ![Fig. 10 TBR 敏感性](../assets/images/benchmarks/jin/Fig10_startup_vs_tbr.png)
    ![Fig. 11 BZ 存量](../assets/images/benchmarks/jin/Fig11_bz_inventory_vs_tbr.png)
    ![Fig. 12 DIR 敏感性](../assets/images/benchmarks/jin/Fig12_startup_vs_dir.png)
    ![Fig. 13 I-ISS 存量](../assets/images/benchmarks/jin/Fig13_iiss_inventory_vs_dir.png)

---

## 4. 一键复现与延伸协同基准

```bash
# 在独立 tricys_benchmarks/ 根目录通过统一容器执行
RUN=./multiscale_cosim_benchmarks/docker/run_in_container.sh

# 1. 模型静态体检 + 10 份 Schema 2.0 复现配置校验与编译
$RUN "python3 reference_paper_benchmarks/jin2026_cfedr/scripts/run_all_vv.py --mode validate"

# 2. 一键执行全套 1:1 文献图表复现（批量仿真 + 误差比对 + 生成 12 张 300 DPI 图片）
$RUN "python3 reference_paper_benchmarks/jin2026_cfedr/scripts/run_all_vv.py --mode figures"
```

基于 CFEDR 燃料循环拓扑的多物理场跨尺度协同验证（含低温精馏 `I-ISS` 与偏滤器微观有限元滞留耦合）已独立沉淀于 Layer 3 协同基准：

- **CFEDR 三塔闭环 `I-ISS` 离线查表协同（DWSIM 9.0.5）**：参见 [专题 3：Zhang 2026 I-ISS](cosim_dwsim_zhang2026.md)；
- **CFETR / CFEDR 低温精馏参数注入协同（`h2iso`）**：参见 [专题 1：Wang 2022 ISS](cosim_h2iso_wang2022.md)；
- **偏滤器多物理场在线步进协同（FESTIM 2.0 / TMAP8）**：参见 [专题 2：Shimada 2024 偏滤器](cosim_divertor_shimada2024.md)。
