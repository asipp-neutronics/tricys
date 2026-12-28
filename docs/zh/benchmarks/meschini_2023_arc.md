# Meschini2023_ARC 液态 FLiBe 包层基准验证报告

TRICYS V2.0 在伴随子模块 `tricys_benchmarks`（托管于私有仓库，不随公开主仓分发）的 `reference_paper_benchmarks/meschini2023_arc/` 目录中，构建了 **ARC 级紧凑高场聚变堆 11 隔室纯 Modelica 模型**（`models/Meschini2023.mo`，`Meschini2023.Cycle`），面向液态 FLiBe 包层、氚分离膜（TSM）与直通内循环（DIR）拓扑开展三层证据链验证：

> Meschini, S., Ferry, S. E., Delaporte-Mathurin, R., & Whyte, D. G. (2023). *Modeling and analysis of the tritium fuel cycle for ARC- and STEP-class D-T fusion power plants*. **Nuclear Fusion**, 63(12), 126005. DOI: `10.1088/1741-4326/acf3fc`

---

## 1. 模型物理特征与核心结论

与 Abdou (2021) 3 GW 示范堆相比，Meschini et al. (2023) 的 ARC 级基准具有三项显著物理差异：

- **极短液态 FLiBe 包层滞留时间**：额定氚燃烧率 $\dot{N}_{\text{burn}} = 3.2364\ \text{g/h}$（`8.99e-7 kg/s`），液态 FLiBe 增殖区滞留时间仅 $\tau_1 = 4500\ \text{s} = 1.25\ \text{h}$（对照 DEMO 的 `24 h`），稳态包层存量仅 `~4.66 g`；
- **第 11 隔室 TSM 分离膜**：在提氚系统（TES, $\eta_2 = 0.70$）下游引入真空渗透膜（$\tau_{11} = 100\ \text{s}$）直返储罐，除氚系统（DS）滞留时间 $\tau_6 = 3600\ \text{s} = 1.0\ \text{h}$，并配置 `f_DIR = 0.50` 直通内循环；
- **脉冲-等效混合驱动**：前 20 天（`0–480 h`）以 `0.5 h` 周期、`AF = 0.75` 方波精确驱动（960 个脉冲），`480 h` 后切换至连续等效可用因子 `AF = 0.75` 以高效积分至 3 年（`26298 h`）。

### 核心验证结论
- **静态审查与配置校验**：`tricys model review` 零告警通过（`PASS`），全部 3 份 Schema 2.0 配置文件通过 `tricys validate`；
- **严格全局质量守恒**：20 天脉冲仿真最大闭合残差 **`4.070e-11 g`**；3 年演化最大闭合残差 **`1.727e-9 g`**（`< 1.9e-9 g`）。

---

## 2. 20 天脉冲启动与论文原数据核对（Fig. 1）

在 `stopTime = 480 h`、`stepSize = 0.1 h`、`DASSL tolerance = 1e-8` 下对标论文公开的 20 天高分辨数据集（`literature_paper_20days.csv`）：

| 核对项 | 论文参考值（Meschini 2023） | TRICYS V2.0 | 绝对误差 | 相对误差 | 全程轨迹 MRE（$t \ge 12\ \text{h}$） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 储罐终值 $I_{10}(20\ \text{d})$ (g) | `753.6135` | **`753.4192`** | `0.1943 g` | **`0.0258%`** | **`0.0119%`** |
| ISS 终值 $I_9(20\ \text{d})$ (g) | `333.5837` | **`333.5471`** | `0.0366 g` | **`0.0110%`** | **`0.00905%`** |
| TES 终值 $I_2(20\ \text{d})$ (g) | `89.4159` | **`89.4145`** | `0.00147 g` | **`0.00164%`** | **`0.000789%`** |
| 增殖区终值 $I_1(20\ \text{d})$ (g) | `4.5144` | **`4.5151`** | `0.00078 g` | **`0.0172%`** | **`0.0144%`** |
| 储罐谷底最小库存 $I_{\min}$ (g) | `697.3025` | **`697.2807`** | `0.0218 g` | **`0.00312%`** | — |
| 储罐自持拐点时间 $t_m$ (days) | `4.390625` | **`4.390625`** | `8.88e-12 d` | **`2.02e-10%`** | — |

![Meschini 2023 20 天脉冲启动四子系统验证](../assets/images/benchmarks/meschini/Fig01_arc_20day_vs_literature.png)

---

## 3. 3 年长期演化与官方 TMAP8 金标参考解对照（Fig. 2）

对照 INL TMAP8 官方验证算例 `fuel_cycle_Meschini` 归档参考解（`tmap8_3yr_reference.csv`，官方金标参考解对照，非本机独立重算）：

### 3.1 宏观自持指标

| 关键指标 | 官方 TMAP8 金标参考解 | TRICYS V2.0 | 绝对误差 | 相对误差 |
| :--- | ---: | ---: | ---: | ---: |
| 氚倍增时间 $t_d$ ($I_{10} = 2280\ \text{g}$) | `1.412651 yr` | **`1.411436 yr`** | `0.001215 yr` | **`0.0860%`** |
| Year-3 储罐终值 $I_{10}(3\ \text{yr})$ | `3928.8492 g` | **`3931.4613 g`** | `2.6121 g` | **`0.0665%`** |
| Year-3 全厂总存量 $I_{\text{total}}(3\ \text{yr})$ | `4385.3370 g` | **`4387.9492 g`** | `2.6122 g` | **`0.0596%`** |

### 3.2 11 隔室 Year-3 稳态库存对照

| 隔室编号与名称 | TRICYS V2.0 (g) | TMAP8 金标 (g) | 相对误差 |
| :--- | ---: | ---: | ---: |
| Comp 1: Breeding Zone (BZ) | `4.6579` | `4.6579` | **`0.0000%`** |
| Comp 2: Tritium Extraction System (TES) | `89.4093` | `89.4093` | **`0.0000%`** |
| Comp 3 / 4 / 5: FW / DIV / HX | `0.1051` / `0.1082` / `0.3104` | `0.1051` / `0.1082` / `0.3104` | **`0.0000%`** |
| Comp 6 / 7 / 8: DS / Vacuum Pump / FCU | `5.2557` / `15.7726` / `7.6884` | `5.2557` / `15.7726` / `7.6884` | **`0.0000%`** |
| Comp 9: Isotope Separation System (ISS) | `333.1077` | `333.1077` | **`0.0000%`** |
| Comp 11: Tritium Separation Membrane (TSM) | `0.0724` | `0.0724` | **`0.0000%`** |
| Comp 10: Storage（累积积分节点） | `3931.4613` | `3928.8492` | **`0.0665%`** |

![Meschini 2023 3 年演化与子系统稳态库存对标](../assets/images/benchmarks/meschini/Fig02_arc_3yr_evolution_vs_tmap8.png)

---

## 4. `TBR × f_DIR` 二维并行参数扫描（Fig. 3）

通过 TRICYS V2.0 原生 `task.type: "sweep"`（`parallel: true`，4 进程一次编译并发）完成 `TBR ∈ {1.04, 1.067, 1.10, 1.15}` × `f_DIR ∈ {0.00, 0.25, 0.50, 0.75}` 共 16 组 3 年演化扫描：

| `TBR` | `f_DIR = 0.00`（亏空 / $t_d$） | `f_DIR = 0.25`（亏空 / $t_d$） | `f_DIR = 0.50`（亏空 / $t_d$） | `f_DIR = 0.75`（亏空 / $t_d$） |
| ---: | :---: | :---: | :---: | :---: |
| **1.040** | `790.23 g` / `>3 yr` | `616.53 g` / `>3 yr` | `442.85 g` / `2.866 yr` | `269.18 g` / `2.339 yr` |
| **1.067**（基准） | `784.72 g` / `1.888 yr` | `611.15 g` / `1.638 yr` | **`437.59 g` / `1.411 yr`** | `264.04 g` / `1.204 yr` |
| **1.100** | `779.51 g` / `1.124 yr` | `606.03 g` / `0.995 yr` | `432.55 g` / `0.872 yr` | `259.08 g` / `0.757 yr` |
| **1.150** | `773.35 g` / `0.698 yr` | `599.95 g` / `0.624 yr` | `426.55 g` / `0.554 yr` | `253.15 g` / `0.485 yr` |

![Meschini 2023 TBR × DIR 敏感性扫描](../assets/images/benchmarks/meschini/Fig03_arc_tbr_dir_sensitivity.png)

- **启动亏空主要由 $f_{\text{DIR}}$ 决定**：提升 `f_DIR` 从 `0.00` 至 `0.75` 可将最小启动亏空由 `~785 g` 削减 **66%** 至 `~264 g`，而提高 `TBR` 对启动亏空的改善仅约 `16 g`。
- **低增殖边界恢复倍增能力**：在 `TBR = 1.04` 时，`f_DIR <= 0.25` 无法在 3 年内翻倍，而 `f_DIR >= 0.50` 可重新恢复 3 年内自持倍增。

---

## 5. 一键复现命令

```bash
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 tricys_benchmarks/reference_paper_benchmarks/meschini2023_arc/scripts/run_all_vv.py --mode full"
```
