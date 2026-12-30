# 验证与基准体系总览（三层 V&V 架构）

TRICYS V2.0 构建了覆盖**权威文献 0D 1:1 复现**、**跨程序平台 0D 单次/工作流/强扩展与大规模 UQ 对标**以及**0D–1D/2D/化工流程全厂多尺度协同与零回滚弹性验证**的**三层验证与基准（Verification & Benchmarks）体系**，并配套 [V&V 分层规范与 SQA 需求可追溯矩阵](sqa_traceability.md) 实现从工程需求到源码、回归测试与 CI 门禁的全链路追溯。完整基准代码、模型、归档数据与自动化回归测试（`25` 项核心跨层基准测试 + `5` 项扩展归档与溯源守卫）维护于独立伴随仓库 `tricys_benchmarks`。

```mermaid
flowchart TB
    L1["Layer 1: 权威文献 0D 1:1 复现<br>Abdou 2021 (DEMO) · Jin 2026 (CFEDR) · Meschini 2023 (ARC)"]
    L2["Layer 2: 跨程序平台 0D、工作流、强扩展与大规模 UQ<br>TRICYS vs SciPy/PathSim/TMAP8 · N=128 强扩展 · 6,144 工况 Sobol GSA 与 ModelAuditor"]
    L3["Layer 3: 0D–1D/2D/流程全厂多尺度协同与在线弹性<br>Wang 2022 (h2iso) · Shimada 2024 (FESTIM/TMAP8) · Zhang 2026 (DWSIM 9.0.5) · 弹性验证栈"]
    QA["仓库级跨层回归与收敛验证套件<br>25 项跨层基准测试 + 5 项扩展归档与溯源守卫 + 13 项主仓协同/DWSIM 回归"]
    L1 --> L2 --> L3 --> QA
```

---

## 1. 三层基准矩阵与快速导航

### Layer 1：权威文献 0D 1:1 复现

| 基准专题 | 文献来源 | 核心拓扑与物理特性 | 核心定量验证指标 | 详细报告 |
| :--- | :--- | :--- | :--- | :--- |
| **Abdou 2021 DEMO** | *Nucl. Fusion* 61 (2021) 013001 | 12 隔室无门槛 DEMO 模型（双轨优化） | 292/292 离散点；TBR MRE `0.648%`（Track 1）/ `0.733%`（Track 2） | [Abdou2021_DEMO](abdou_2021_demo.md) |
| **Jin 2026 CFEDR** | *Fusion Eng. Des.* 228 (2026) 115766 | 19 节点（18 隔室 + 脉冲源）分级持留门槛 + DIR | 27 项指标 MRE **`0.402%`**；400 d 质量残差 `2.49e-7 g` | [JIN2026_CFEDR](jin_2026_cfedr.md) |
| **Meschini 2023 ARC** | *Nucl. Fusion* 63 (2023) 126005 | 11 隔室液态 FLiBe + TSM 分离膜 + DIR | 20 d 脉冲储存系统 MRE **`0.0119%`**；3 yr 10 子系统 vs TMAP8 金标 **`0.0000%`** | [Meschini2023_ARC](meschini_2023_arc.md) |

### Layer 2：跨程序平台 0D 单次与工作流对标

| 对标维度 | 参评平台 | 核心结论摘要 | 详细报告 |
| :--- | :--- | :--- | :--- |
| **2.1 四方单次 0D 综合矩阵** | TRICYS V2.0 (`DASSL`) · SciPy `1.18.1` (`BDF`) · PathSim `0.33.0` (`GEAR52A`) · TMAP8 (`BDF2/PJFNK`) | Abdou 5 yr 四方轨迹 MRE `<= 1.02e-5%`；Jin 9600 h 5,760 精确脉冲 TRICYS 实测 **`17.555 s`**（SciPy `174.045 s`） | [四方单次 0D 综合矩阵](cross_platform.md) |
| **2.2 三大工程工作流对标** | 同上（并行扫参 / 双层嵌套优化 / 500 h FOC 混合调度） | `N=64` 扫参 TRICYS **`18.910 s`**（23 LOC，较 SciPy 实测快 `5.99×`）；Track 1 双基优化仅需 `2` 次 ODE（`7.532 s`）；FOC 调度 16 行 `.foc` 质量残差 `5.05e-11 g` | [三大工程工作流对标](cross_platform_workflows.md) |
| **2.3 工程能力矩阵与选型** | 四平台全维度工程边界与场景选型建议 | 系统级设计首选 TRICYS；单次光滑原型可选 SciPy（`platform_scipy/` 含 M7 同容差敏感性核验）；1D–3D 材料 PDE 首选 TMAP8/FESTIM 并经 Layer 3 协同接入 | [工程能力矩阵与选型指南](cross_platform_selection.md) |
| **2.4 强扩展、WF2 消融与 6,144 工况 Sobol UQ** | $N=128$ 强扩展（$p=1..8$）、升级版双轨消融、6,144 工况 Sobol GSA 与 `ModelAuditor` 体检闭环 | $p=8$ 求解加速 **`5.79×`**（效率 `72.3%`，RSS `413.5 MB`）；Track 2 热启动+割线评估数 `120 -> 51`；6,144 工况 Sobol 端到端 **`321.9 s`**（HDF5 `38.8 MB`）；`19` 项注入缺陷补丁后 `0` 严重错误 | `tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/scaling_and_uq/` |

### Layer 3：0D–1D/2D/化工流程全厂多尺度协同

| 专题 | 文献与外部求解器 | TRICYS V2.0 协同引擎 | 核心验证结论 | 详细报告 |
| :--- | :--- | :--- | :--- | :--- |
| **专题 1：CFETR 低温精馏 ISS** | Wang et al. (*FED* 2022) · `h2iso` (CasADi MESH / PR & SRK) | `parameter_injection` | 定位 `K_eq(298 K)` 偏差使 `ISS-O CD1` 滞留降 `2,719×`；立方 EOS + 非 CMO 压缩总库存偏差至 `-14.0%`（ISS-I）/ `+10.9%–12.5%`（ISS-O）；240 h 6 组分全厂协同仅 **`7.64 s`** | [专题 1: h2iso 参数注入](cosim_h2iso_wang2022.md) |
| **专题 2：ITER 偏滤器多物理场滞留** | Shimada et al. (*FED* 2024) · `TMAP8` / `FESTIM 2.0` (DOLFINx 0.9.0) | `online_step` | 匹配剂量 2D 50 脉冲 FESTIM vs TMAP8 误差仅 **`+0.14%` (W)** / **`-0.05%` (总滞留)** 且省核时 `20.8×`；48 h 960 步全厂锁步协同 `OnlineGlobalAuditor` 最大残差 **`0.0793 g`（0 步越阈）** | [专题 2: FESTIM 在线步进](cosim_divertor_shimada2024.md) |
| **专题 3：CFEDR 三塔闭环 I-ISS 优化** | Zhang et al. (*IJHE* 2026) · 原生 **`DWSIM 9.0.5`** (`.NET 8`) | `offline_table` | 文献锚定校准模型复现主要 `C1–C4`（OPT 库存 `-3.07%` / 舍入边界 `-1.67%`）；35 点优化查表 `35/35` 全可行；120 h 变工况查表协同累计入口氚质量可行占比 **`98.07%`**（域内 `100%` 可行），代理残差 `<= 3.89e-11 g` | [专题 3: DWSIM 离线查表](cosim_dwsim_zhang2026.md) |
| **在线协同零回滚弹性验证** | 真实 FMI 2.0 FMU 故障注入与稳定界核验 | `online_step` 弹性包装栈 | 多速率 FOH 余步误差 `0.0%`；漏桶稳定界与非负钳位精确守恒；Shadow FMU 崩溃接管状态跳变缩小 **`251.2×`**（同步误差 `2.3e-8 g` vs 无同步 `5.523 g`） | `tricys_benchmarks/multiscale_cosim_benchmarks/resilience_verification/` |

---

## 2. 科学验收口径与可追溯性规范

TRICYS V2.0 基准报告严格遵守四项透明验收原则：

1. **区分四类验证状态**：① 已实测且满足预设阈值；② 已实测但未满足阈值；③ 仅估算/外推（显式标注 `scaled` 或 `ideal_lower_bound`）；④ 未验证。
2. **禁止混同不同运行批次与硬件环境**：单次 0D 跨平台严格同批（`BENCHMARK_RUN_ID=layer2_20261211_strict`，容器内 `SciPy 1.18.1`）与本地工程工作流批次（`Windows 11`，`SciPy 1.16.1`）严格分列；单次性能快照（`n = 1`）不表述为统计稳定吞吐。
3. **显式披露校准假设与未复现项**：例如专题 3 中明确区分严格 Table 7 印刷参数、`DF1=0.8285` 舍入边界、文献锚定物性假设以及未复现的压降 `C6` 与总热负荷偏差（`-5.9% ~ -6.1%`），不引入黑箱反拟合。
4. **统一容器可复现环境**：全部基准均在 `ghcr.io/asipp-neutronics/tricys:latest`（内置 `OpenModelica 1.27.2`、`OMSimulator`、`FESTIM 2.0 / DOLFINx 0.9.0`、`DWSIM 9.0.5 + .NET 8 + pythonnet`、`CasADi`、`FMPy`、`PathSim`、`SciPy`）中完成容器联调回归（共 **43 项 pytest 全通过**：`tricys_benchmarks/tests/` **25 项**核心测试 + 扩展归档与溯源守卫 **5 项** + 主仓协同/DWSIM 回归 **13 项**）。

---

## 3. 统一容器复现入口

在独立伴随仓库 `tricys_benchmarks` 根目录中，可通过跨平台容器封装脚本一键运行全量或分专题验证：

```bash
# Linux / macOS / WSL（在独立 tricys_benchmarks/ 根目录执行）
RUN=./multiscale_cosim_benchmarks/docker/run_in_container.sh

# 跨 Layer 2/3 统一时间步收敛检验
$RUN "python3 tests/convergence/run_timestep_convergence.py"

# 全仓库 25 项跨层基准回归测试 + 5 项扩展归档与溯源守卫
$RUN "python3 -m pytest -q --disable-warnings -p no:cacheprovider tests/ multiscale_cosim_benchmarks/resilience_verification/ cross_platform_benchmarks/workflow_benchmarks/scaling_and_uq/"
```
