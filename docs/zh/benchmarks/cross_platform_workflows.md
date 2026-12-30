# Layer 2.2：三大工程工作流对标（扫描 / 嵌套优化 / FOC 调度）

单次光滑求解无法反映真实聚变工程中的核心工作负载。本小节在**严格同物理方程、同初值（`same_physics = True`）**契约下（各平台采用各自标准生产求解容差，并辅以 `platform_scipy/` 的容器内 M7 同容差敏感性核验），对比 TRICYS V2.0、SciPy、PathSim 与 TMAP8 在三类高频工程工作流中的吞吐效率、跨平台物理一致性与代码维护成本（LOC）。

!!! note "运行批次与统计口径声明（独立本地工作流批次）"
    - **环境元数据**：`Windows 11`，`Python 3.13.7`，`16` 逻辑核（扫参统一 `max_workers = 4`），`TRICYS V2.0 (OpenModelica DASSL)`、`SciPy 1.16.1 (BDF)`、`PathSim 0.33.0 (GEAR52A)`、`TMAP8 (idaholab/tmap8:latest, Docker)`；数据归档于 `tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/data/`。
    - **外推与统计声明**：全部耗时均为**单次运行快照（`n = 1`）**；慢速平台大批量工况采用短批量实测并显式标注 `scaled` 或 `ideal_lower_bound`，严禁与实测混写。

---

## 1. Workflow 1：并行参数扫描扩展性（Jin 2026 脉冲 `0–400 h`，`N = 1, 8, 32, 64`）

### 1.1 实验设计
- **物理模型**：`Jin et al. (2026)` CFEDR 18 节点带门槛脉冲循环（`0–400 h`，240 个精确脉冲，`1.5 h` 燃烧 / `0.167 h` 停堆）。
- **扫描空间**：二维参数网格 `(Lambda, tep.DIR)`，批量规模 `N ∈ {1, 8, 32, 64}`，统一并发度 `max_workers = 4`。
- **实现方式**：TRICYS 仅需 23 行 YAML（一次 C 编译 + 4 进程并发 + HDF5 归档）；SciPy（148 LOC）与 PathSim（165 LOC）采用 `ProcessPoolExecutor(max_workers=4)` 封装（PathSim 实测 `N=1` 与 `N=4`，`N>=8` 按 4 核实测吞吐线性外推）；TMAP8 以单次实测 `121.313 s` 给出理想无损耗 4 核下界。

### 1.2 端到端耗时与编译摊销效果

| 批量规模 $N$ | TRICYS V2.0 (`measured`) | SciPy `1.16.1` (`measured`) | PathSim `0.33.0` (`N=1` 实测，余 `scaled`) | TMAP8 (`N=1` 实测，余 `ideal_lower_bound`) | TRICYS vs SciPy 加速比 |
| :---: | ---: | ---: | ---: | ---: | :---: |
| **`N = 1`** | `7.348 s` (`7.348 s/case`) | **`6.577 s`** (`6.577 s/case`) | `57.947 s` *(`measured`)* | `121.313 s` *(`measured`)* | `0.90×`（含 C 编译） |
| **`N = 8`** | **`7.460 s`** (`0.933 s/case`) | `14.488 s` (`1.811 s/case`) | `128.141 s` *(`scaled`)* | `242.626 s` *(`ideal_lower_bound`)* | **`1.94×`** |
| **`N = 32`** | **`11.815 s`** (`0.369 s/case`) | `57.311 s` (`1.791 s/case`) | `512.563 s` *(`scaled`)* | `970.504 s` *(`ideal_lower_bound`)* | **`4.85×`** |
| **`N = 64`** | **`18.910 s`** (`0.296 s/case`) | `113.274 s` (`1.770 s/case`) | `1025.126 s` *(`scaled`)* | `1941.008 s` *(`ideal_lower_bound`)* | **`5.99×`** |
| **配置 / 封装 LOC** | **23 行 YAML** | 148 行 Python | 165 行 Python | ~240 行 | 减少 **84%–90%** |

![Workflow 1 并行参数扫描扩展性与编译摊销](../assets/images/benchmarks/cross_platform/Fig01_sweep_scaling.png)

- **编译摊销拐点极早出现**：`N = 1` 时 C 编译占 `~7 s`，但自 `N = 8` 起 TRICYS 迅速反超；每新增一个 400 h 脉冲工况边际耗时仅 **`~0.18 s`**，在 `N = 64` 时均摊单工况成本骤降至 **`0.296 s/case`**（较 `N = 1` 降低 **`24.9×`**），且 `N = 8` 网格内三方启动亏空偏差严格为 **`0.000000%`**。

---

## 2. Workflow 2：双层嵌套自持优化（Abdou 2021 5 年双约束）

面向 `Abdou et al. (2021)` 3 GW DEMO 基准（`stopTime = 43830 h`），联合反演最小启动装填量 $I_{S,0}^*$（外层约束 $\min I_{11} \ge 30600\ \text{g}$，容差 `25 g`）与临界氚增殖比 $\text{TBR}_R^*$（内层约束 $t_d \le 43830\ \text{h}$，容差 `0.001`）：

| 平台与算法轨道 | 收敛 $I_{S,0}^*$ (g) | 收敛 $\text{TBR}_R^*$ | 谷底存量 (g) | `ode_evals` | 端到端总耗时 (s) | 测量类型 | LOC |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **TRICYS V2.0（原生 Track 1：`dual_basis`）** | **54546.020** | **1.213037** | `30601.72` | **2** | **7.532** | `measured` | **45 (YAML)** |
| **TRICYS V2.0（原生 Track 2：`nested_bisection`）** | **54545.898** | **1.213086** | `30601.66` | 88 | **32.831** | `measured` | **45 (YAML)** |
| **SciPy `1.16.1`（BDF + 手写嵌套二分）** | **54545.898** | **1.213086** | `30601.66` | 88 | **7.138** | `measured` | 175 (Python) |
| **PathSim `0.33.0`（GEAR52A + 手写嵌套二分）** | **54545.898** | **1.213086** | `30600.77` | 88 | **42.293** | `measured` | 182 (Python) |
| **TMAP8（Docker MOOSE + 外部脚本）** | `54545.898` | `1.213086` | — | 88 | `2346.432` | `scaled` (`88×26.664 s`) | ~265 |

![Workflow 2 双层嵌套优化收敛轨迹与端到端耗时](../assets/images/benchmarks/cross_platform/Fig02_nested_optimization.png)

- **双轨协同优势**：面对无门槛线性堆型，TRICYS **Track 1 (`dual_basis`)** 仅需 **2 次基解** 即可将 88 次候选反演压缩至 **`7.532 s`**（较 Track 2 提速 **`4.36×`**，偏差 `< 0.005%`）；面对含分段门槛或脉冲非线性堆型，**Track 2 (`nested_bisection`)** 无需手写优化器即可通用收敛（`32.831 s`，优于 PathSim 的 `42.293 s`）。在升级版容器消融中（`tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/scaling_and_uq/`），窄带热启动 + 保护割线进一步将严容差 Track 2 评估次数从 `120` 压降至 **`51`**（求解+复演 `2.312 s` vs `4.912 s`）。

---

## 3. Workflow 3：500 h 非周期四阶段混合脉冲调度（FOC DSL，295 段）

在 `CFEDR.Cycle` 上构造涵盖 **Phase 1 调试爬坡（`0–50 h`, 750 MW）$\to$ Phase 2 额定脉冲（`50–250 h`, 1500 MW）$\to$ Phase 3 计划检修（`250–370 h`, 120 h 停堆）$\to$ Phase 4 重启复合块（`370–500 h`, `REPEAT 2`）** 共 295 次功率跳变的真实电厂运行计划：

| 平台与调度实现 | 耗时 (s) | SDS 轨迹 MRE | BZ 轨迹 MRE | Phase 3 检修峰值 SDS (g) | Phase 4 重启谷底 SDS (g) | 500 h 终值 SDS (g) | 最大质量残差 (g) | 调度 LOC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TRICYS V2.0（原生 `.foc` DSL）** | **12.276** | 基准 (`0%`) | 基准 (`0%`) | **2196.971** | **319.259** | **1480.008** | **`5.048e-11`** | **16 (`.foc`)** |
| **SciPy `1.16.1`（手写分段 BDF）** | **4.312** | **0.001142%** | **0.002555%** | **2196.971** | **319.261** | **1480.010** | **`2.319e-11`** | 58 (Python) |
| **PathSim `0.33.0`（`ScheduleList`）** | `70.370` | **0.000591%** | **0.000754%** | **2196.971** | **319.259** | **1480.008** | `9.482e-08` | 64 (Python) |

![Workflow 3 500 h 四阶段 FOC 混合调度三方对比](../assets/images/benchmarks/cross_platform/Fig03_foc_mixed_schedule.png)

- 三平台在跨越 295 次功率跳变、120 h 检修回流峰值与重启安全谷底的复杂历程中高度一致（SDS MRE `<= 0.0011%`，极值偏差 `<= 0.002 g`）；
- TRICYS 原生 `FOCInjectorPlugin` 以 **16 行声明式 `.foc` 协议** 替代 58–64 行 Python 代码且不改动 `.mo` 源码，运行速度领先 PathSim **`5.73×`**，质量闭合精度高出 3 个数量级。

---

**下一小节**：查看四平台完整工程能力矩阵、选型决策指南与复现命令 → [Layer 2.3：工程能力矩阵与选型指南](cross_platform_selection.md)
