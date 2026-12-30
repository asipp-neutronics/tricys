# 开源生态耦合图谱与适用边界

TRICYS V2.0 并非旨在替代所有微观材料、化工流程或三维中子学专业软件，而是作为**全厂 0D 氚燃料循环骨架与多尺度编排中枢**，与上下游开源及商业专业求解器形成清晰互补。关于 2021–2026 年领域前沿脉络与核心工程痛点，请参阅 [领域前沿演进与核心痛点](field_landscape.md)。

---

## 1. 开源聚变软件生态耦合图谱

```mermaid
flowchart LR
    subgraph Up["上游概念设计与中子学"]
        OpenMC["OpenMC / MCNP<br>(3D 中子学 TBR_A)"]
        Blue["UKAEA BLUEMIRA<br>(总体概念设计)"]
    end

    subgraph Core["TRICYS V2.0 (Apache-2.0 · OpenModelica 1.27)"]
        Sys["全厂 0D DAE 拓扑<br>脉冲 / FOC / 双轨逆向优化 / SALib GSA"]
        Bus["多尺度协同引擎与语义总线<br>offline_table · online_step · param_inject"]
        Audit["四层质量守恒与安全防线<br>model review · Offline/Online Auditor"]
        Sys <--> Bus
        Sys --> Audit
    end

    subgraph Comp["部件级与流程级高保真求解器"]
        FEM["FESTIM 2.0 / INL TMAP8<br>(1D-3D 材料扩散/俘获 PDE)"]
        Chem["DWSIM 9.0.5 / h2iso<br>(6 组分低温精馏 MESH/VLE)"]
    end

    subgraph Down["下游与前沿演进"]
        Out["HDF5 归档 · MD/DOCX/PDF 报告<br>Vue3 / GoView / Dash 可视化"]
        Future["RAMI / 动态 PRA / 舰队氚经济"]
    end

    OpenMC -->|"TBR_A & 产氚分布"| Sys
    Blue -.->|"概念尺度和运行参数"| Sys
    Bus <-->|"online_step (SSP/FMU)"| FEM
    Bus <-->|"offline_table / param_inject"| Chem
    Audit --> Out
    Out -.-> Future
```

---

## 2. 国际主流工具横向定位对照

| 平台 / 工具 | 开源属性与底座 | 核心强项与定位 | 典型局限 | 与 TRICYS V2.0 的关系 |
| :--- | :--- | :--- | :--- | :--- |
| **TRICYS V2.0** | **开源**（Apache-2.0 · Python + OpenModelica 1.27） | **全厂声明式 0D 系统建模、高频精确脉冲、批量扫参、双轨逆向自持优化、三大标准化多尺度协同与质量守恒审计** | 非 3D 材料 PDE 或 3D 中子学原生求解器 | **全厂系统级骨架与多尺度编排中枢** |
| **PathSim / PathSim-Fusion** | **开源**（Python 因果框图 + PathView） | 轻量化 Python 框图原型、浏览器端交互演示、与 FESTIM 的三层多保真度脚本耦合 | 纯 Python 步进在数千脉冲与大规模批量扫参下开销较高；非声明式非因果建模 | 跨平台 0D 互验基准（[Layer 2](../benchmarks/cross_platform.md)）；轻量化原型互补 |
| **INL TMAP8 (MOOSE)** | **开源**（C++ MOOSE FEM · NQA-1） | **1D–3D 材料扩散/俘获/热力学多物理场黄金标准**；支持 MultiApp、GP 代理与 EMRALD PRA 耦合 | 0D 批量扫参/高频精确脉冲与全厂工艺流网配置较重 | Layer 1/2 跨代码互验 + [Layer 3 偏滤器双代码基准](../benchmarks/cosim_divertor_shimada2024.md) |
| **FESTIM 2.0** | **开源**（Python · DOLFINx 0.9.0） | 面向面向等离子体部件（PFC）与包层的多维氢同位素反应-输运有限元求解 | 专注部件级材料输运，不含全厂燃料循环工艺与自持优化编排 | **已原生集成于 TRICYS All-in-One 容器与 [`online_step`](cosim_online_step.md) 协同引擎** |
| **UKAEA BLUEMIRA** | **开源**（Python 总体设计框架） | 托卡马克总体概念设计与多学科几何/工程优化中的快速降阶燃料循环约束 | 偏重早期概念定型降阶模型，不面向详细化工流程或微观多物理场协同 | 上游总体概念设计与下游详细燃料循环评估互补 |
| **EcosimPro (TRITIUM)** | **商业闭源**（面向对象 DAE） | EUROfusion ITER TBM 与 EU-DEMO 详细工程热工水力及氚回路仿真事实标准 | 商业许可门槛高，难以纳入公开 CI 与跨机构开放复现 | TRICYS 提供基于开源 Modelica 4.0 的开放非因果 DAE 替代路径 |
| **Aspen Plus / DWSIM / `h2iso`** | 商业（Aspen）/ **开源**（DWSIM 9.0.5, `h2iso`） | 低温精馏多塔气液相平衡（VLE）、MESH 方程与严格水力/热负荷计算 | 偏重稳态化工单元，难以独立追踪长周期脉冲全厂库存动态 | **DWSIM 9.0.5 与 `h2iso` 已集成于 [`offline_table`](cosim_offline_table.md) / [`parameter_injection`](cosim_parameter_injection.md)** |
| **SciPy (`solve_ivp`)** | **开源**（纯 Python 数值库） | 零编译延迟，单次光滑 ODE 数学原型校验极快 | 缺乏组件库、图形化拓扑、脉冲 DSL、HDF5 归档与自动审计，工程脚本膨胀 | [Layer 2](../benchmarks/cross_platform.md) 数值真值参照基线 |

---

## 3. 诚实的适用边界与协作选型建议（Scope & Limitations）

为帮助研究团队快速选定最优工具组合，下表给出明确的工程适用边界与协作模式：

| 若您的核心研究任务是…… | 推荐工具与协作模式 |
| :--- | :--- |
| **全厂 0D 燃料循环设计、高频脉冲/FOC 调度、批量扫参、$(I_S^{0*}, \mathrm{TBR}_R)$ 反演、Sobol GSA 与多尺度编排** | **首选 TRICYS V2.0** |
| **1D–3D 面向等离子体部件/包层材料级氢同位素扩散、俘获与热力学 PDE** | **首选 FESTIM 2.0 或 INL TMAP8**；需要评估其对全厂储罐与冷却回路的反馈时，接入 TRICYS [`online_step`](cosim_online_step.md) |
| **低温精馏塔级严格相平衡、热负荷与水力设计** | **首选 DWSIM / `h2iso`（或商业 Aspen Plus）**；需要评估变工况动态滞留对全厂自持影响时，接入 TRICYS [`offline_table`](cosim_offline_table.md) 或 [`parameter_injection`](cosim_parameter_injection.md) |
| **3D 中子学输运与包层可达产氚比 $\mathrm{TBR}_A$ 计算** | **首选 OpenMC / MCNP**，将计算得到的 $\mathrm{TBR}_A$ 与增殖分布作为输入传入 TRICYS `blanket.TBR`（参见 [OpenMC 耦合教程](../guides/openmc_neutronics_coupling.md)） |
| **单次极简光滑 ODE 数学验证或浏览器端轻量因果框图教学** | 可直接选用 **SciPy (`solve_ivp`)** 或 **PathSim / PathView** |

### 明确的非目标范围（Out-of-Scope）
1. **不做原生 3D CFD / 3D 有限元结构热力求解**：三维热工水力与壁面材料输运须在外部专业求解器（FESTIM / TMAP8 / OpenFOAM）中求解，再通过 [多尺度联合仿真](cosim/index.md) 接入全厂回路。
2. **不做原生 3D 蒙特卡洛中子输运**：中子学产氚率与核热沉积由 OpenMC / MCNP 上游计算提供。
3. **不内建未公开的专有商业物性数据库**：所有物性参数与校准假设均开源透明溯源至 [物性参数溯源参考](../reference/material_properties.md)。
