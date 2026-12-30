# Layer 2.3：工程能力矩阵与选型指南

综合 [Layer 2.1：四方单次 0D 综合矩阵](cross_platform.md) 与 [Layer 2.2：三大工程工作流对标](cross_platform_workflows.md) 的全部实测结果，本小节汇总四类平台的能力边界，给出面向不同聚变研究与工程场景的客观选型建议及复现入口。

---

## 1. 四平台工程能力全景矩阵

| 工程能力维度 | TRICYS V2.0 (`OpenModelica`) | PathSim `0.33.0` | SciPy (`solve_ivp`) | INL TMAP8 (`MOOSE`) |
| :--- | :---: | :---: | :---: | :---: |
| **图形化 / 声明式组件建模** | **Native** (Modelica 4.0) | **Native** (Block/Connection) | N/A (手写矩阵/RHS) | Input File (Scalar/FEM) |
| **原生模型静态合规审查 (`model review`)** | **Native** | N/A | N/A | N/A |
| **全局质量守恒闭合精度** | **`1e-11 ~ 1e-7 g`** | `1e-11 ~ 1e-7 g` | **`1e-12 ~ 1e-10 g`** | `1e-9 ~ 1e-6 g` |
| **批量多核参数扫描 (`N=64`, 4 核)** | **Native (`18.910 s`, 23 LOC)** | Via Script (`1025.126 s`*, 165 LOC) | Via Script (`113.274 s`, 148 LOC) | Via Script (`1941.008 s`*, 240 LOC) |
| **单次编译跨批次摊销** | **Native (`24.9×` 摊销降本)** | N/A (纯 Python) | N/A (纯 Python) | 需复用 MOOSE 可执行文件 |
| **双层嵌套自持优化 (`I_S_0*`, `TBR_R*`)** | **Native (Track 1 `7.532 s` / Track 2 `32.831 s`)** | Via Script (`42.293 s`, 182 LOC) | Via Script (`7.138 s`, 175 LOC) | Via Script (`2346.432 s`*, 265 LOC) |
| **非周期混合脉冲调度 (FOC DSL)** | **Native (`.foc`, 16 LOC, `12.276 s`)** | Via `ScheduleList` (64 LOC, `70.370 s`) | Via 分段串行 (58 LOC, `4.312 s`) | Via `PiecewiseConstant` (无结构化嵌套) |
| **全局敏感性分析 (SALib Sobol/Morris)** | **Native** (`task.type: sensitivity`) | Via Script | Via Script | Via MOOSE Stochastic Tools |
| **HDF5 批量归档 + 自动可视化报告** | **Native** (HDF5 / MD / DOCX / PDF) | Via Script | Via Script | CSV / ExodusII |
| **1D–3D 部件级扩散/渗透 PDE 求解** | 通过 Layer 3 协同接口耦合 | 通过 Python 耦合 FESTIM | 有限 (1D MOL 需手写) | **Native (MOOSE FEM 强项)** |

> `*` 表示按同核实测基准线性外推估算值（PathSim 基于 `N=4` 实测、TMAP8 基于单工况实测），并非整批实测值，详见 [三大工程工作流对标](cross_platform_workflows.md)。

---

## 2. 面向场景的客观选型指南

| 研究 / 工程场景 | 首选工具 | 选型依据与互补协同方式 |
| :--- | :--- | :--- |
| **全厂 0D 燃料循环设计、高频长周期脉冲仿真、批量参数扫描、$\text{TBR}_R$ 反演与质量审计** | **TRICYS V2.0** | 声明式 Modelica 建模 + 一次编译跨批次摊销（`N=64` 仅 `18.9 s`，23 行 YAML）+ 原生双轨优化、FOC DSL、HDF5 归档与三格式自动报告 |
| **单次光滑无事件数学原型校验 / 解析参考解构建** | **SciPy (`solve_ivp BDF`)** | 零编译启动（单次连续解 `0.082–0.209 s`），适合轻量级纯数学基准对照，但缺乏工程模型复用与自动化治理体系 |
| **浏览器零安装教学演示（PathView）或纯 Python 框图原型** | **PathSim / PathView** | 开源因果框图生态轻量直观；在强耦合快循环场景建议采用向量 `ODE` 块 + 解析雅可比避免块间不动点迭代瓶颈 |
| **1D–3D 部件级材料扩散-俘获-热力学多物理场高保真仿真** | **TMAP8 (MOOSE) / FESTIM 2.0** | 部件级微观 PDE 黄金工具；推荐通过 TRICYS V2.0 的 `offline_table` / `online_step` / `parameter_injection` 与全厂 0D 循环联动（详见 [Layer 3 协同基准](cosim_divertor_shimada2024.md)） |

---

## 3. Layer 2 一键复现入口

在独立伴随仓库 `tricys_benchmarks` 根目录中，可在统一 All-in-One 容器内复现四方汇总矩阵与工作流脚本：

```bash
# 在独立 tricys_benchmarks/ 根目录执行（Linux / macOS / WSL）：
RUN=./multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 cross_platform_benchmarks/scripts/build_four_way_summary.py"

# 查看独立单平台与工作流详细脚本说明
# - tricys_benchmarks/cross_platform_benchmarks/platform_scipy/README.md
# - tricys_benchmarks/cross_platform_benchmarks/platform_pathsim/README.md
# - tricys_benchmarks/cross_platform_benchmarks/platform_tmap8/README.md
# - tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/README.md
```
