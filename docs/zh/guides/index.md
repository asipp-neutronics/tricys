# 任务指南总览与选型决策树

本栏目按工程任务目标组织 TRICYS V2.0 的全部 12 个官方工业示例（位于 `tricys/example/example_data/v2_examples/`），每个指南均包含**物理场景、核心字段解析、完整可运行配置与预期产物**。

---

## 1. 任务选型决策树

```mermaid
flowchart TD
    Start{"您的聚变氚循环仿真目标是什么?"} --> Q1{"是否需要耦合外部求解器?<br>(DWSIM / FESTIM / h2iso)"}
    Q1 -- "是" --> C1["task.type: cosim"]
    C1 --> C1a["稳态流程离线查表 → 08 DWSIM"]
    C1 --> C1b["微观 FEM 在线锁步 → 09 FESTIM"]
    C1 --> C1c["强刚性精馏参数注入 → 10 h2iso"]
    Q1 -- "否" --> Q2{"是否同时优化 I_S_0* 与 Required_TBR?"}
    Q2 -- "是" --> O1["task.type: optimize / sweep+opt<br>11 双层嵌套优化 · 12 扫描内嵌优化"]
    Q2 -- "否" --> Q3{"需要全局不确定性/方差分解?"}
    Q3 -- "是" --> S1["task.type: sensitivity<br>03 Sobol 全局灵敏度"]
    Q3 -- "否" --> Q4{"单工况瞬态还是多工况扫描?"}
    Q4 -- "多工况" --> SW["task.type: sweep<br>01 多工况扫描 · 04 脉冲占空比 · 07 自定义插件"]
    Q4 -- "单工况" --> SI["task.type: simulate<br>02 二分 TBR · 05 FOC 脉冲 · 06 质量审计"]
```

---

## 2. 按工程领域分类的 12 大示例速查

!!! tip "开始编写自定义配置前"
    建议先阅读 [Schema 2.0 配置指南](schema_configuration.md) 掌握五大支柱结构，并始终先执行 `tricys model inspect <mo> <Model> --json` 确认真实变量名。

### 参数分析与脉冲调度

| 示例 | `task.type` | 适用场景 | 运行环境 |
| :--- | :--- | :--- | :--- |
| [01 多工况参数扫描](example_01.md) | `sweep` | 并行对比 `plasma.fb × blanket.TBR` 组合下的启动亏空与自持边界 | 本地 / Docker |
| [02 单堆瞬态与二分 TBR](example_02.md) | `simulate` | 单工况脉冲瞬态响应并闭环二分求解临界 `Required_TBR` | 本地 / Docker |
| [03 Sobol 全局灵敏度](example_03.md) | `sensitivity` | 高维参数空间 SALib Sobol 一阶/总效应方差分解 | 本地 / Docker |
| [04 脉冲占空比扫描](example_04.md) | `sweep` | 扫描脉冲宽度并耦合评估 `Required_TBR` 变化趋势 | 本地 / Docker |
| [05 FOC 动态脉冲调度](example_05.md) | `simulate` | 通过声明式 `.foc` DSL 定义多阶段非周期脉冲与检修计划 | 本地 / Docker |

### 质量审计与插件扩展

| 示例 | `task.type` | 适用场景 | 运行环境 |
| :--- | :--- | :--- | :--- |
| [06 全系统质量守恒审计](example_06.md) | `simulate` | 挂载 `task.auditor` 核查全厂存量、产氚、燃耗、衰变与泄漏闭合残差 | 本地 / Docker |
| [07 自定义插件与语义总线](example_07.md) | `sweep` | 挂载外部 Python 插件、接入 30 项物理语义总线并通过 AST 沙箱自检 | 本地 / Docker |

### 多尺度协同仿真

| 示例 | `task.mode` | 适用场景 | 运行环境 |
| :--- | :--- | :--- | :--- |
| [08 离线查表协同 (DWSIM)](example_08.md) | `offline_table` | 两阶段 Run-Process-Rerun 调用 **DWSIM 9.0.5** 替代 `I_ISS` | **All-in-One Docker** |
| [09 在线步进协同 (FESTIM)](example_09.md) | `online_step` | OMSimulator SSP/FMI 锁步耦合 **FESTIM 2.0 / DOLFINx** 偏滤器 FEM | **All-in-One Docker** |
| [10 参数注入协同 (h2iso)](example_10.md) | `parameter_injection` | 前置调用 **`h2iso`** 求解 Wang 2022 精馏塔并经 `-overrideFile` 注入 | **Docker + `h2iso`**（`file` 模式无需 `h2iso`） |

### 自持逆向优化

| 示例 | `task.type` | 适用场景 | 运行环境 |
| :--- | :--- | :--- | :--- |
| [11 双层嵌套二分优化](example_11.md) | `optimize` | 在储备谷底与倍增时间双约束下联合求最优 $(I_S^{0*}, \text{Required\_TBR}^*)$ | 本地 / Docker |
| [12 扫描内嵌双层优化](example_12.md) | `sweep` | 外层扫描燃烧份额 `plasma.fb`，内层逐点收敛最优自持解族 | 本地 / Docker |

### 可视化平台与 AgentSkill

| 专题手册 | 涵盖组件 / 资产 | 适用场景 | 运行环境 |
| :--- | :--- | :--- | :--- |
| [可视化平台总览](../platform/index.md) | [OMEdit](../platform/omedit.md) · [三维可视化平台](../platform/web_3d_platform.md) · [HDF5交互看板](../platform/hdf5_explorer.md) | 图形化 `.mo` 建模、Vue 3 + Three.js 3D 控制台、GoView 大屏与 Dash 核外切片 | **All-in-One Docker**（HDF5 可本地运行） |
| [AgentSkill 总览](../agent_skill/index.md) | [安装与接入](../agent_skill/setup_and_usage.md) · [八大纪律与七步闭环](../agent_skill/workflow_and_directives.md) · [手册与模板](../agent_skill/assets_and_templates.md) | 零幻觉 AI Coding Agent 模型自省、自主插件开发与 `--diagnose` 自动自愈 | 本地 IDE + Docker |

---

## 3. 多软件上下游耦合工作流（OpenMC / FESTIM / DWSIM / `h2iso`）

聚变全厂氚循环评估天然依赖上下游专业程序输入，TRICYS V2.0 通过标准参数接口与三大协同引擎完成无缝对接：

| 上下游专业程序 | 交换物理量与耦合方向 | TRICYS 接入方式 |
| :--- | :--- | :--- |
| **OpenMC / MCNP（3D 中子学）** | 上游输入：可达增殖比 $\text{TBR}_A$ 及其蒙特卡洛统计不确定度区间 | 直接映射至 `task.parameters`（完整脚本见 [OpenMC 中子学耦合教程](openmc_neutronics_coupling.md)） |
| **FESTIM 2.0 / TMAP8（材料 FEM）** | 双向锁步：表面入射通量/热负荷 $\leftrightarrow$ 壁面滞留与冷却侧渗透流 | `task.type: "cosim"`, `mode: "online_step"`（见 [09 在线步进协同](example_09.md)） |
| **DWSIM 9.0.5（化工流程）** | 离线查表：入口流股轨迹 $\to$ 精馏塔分离流股与变工况动态滞留 | `task.type: "cosim"`, `mode: "offline_table"`（见 [08 离线查表协同](example_08.md)） |
| **`h2iso`（低温精馏 MESH）** | 前置注入：6 组分分子平衡稳态解 $\to$ `-overrideFile` 注入 0-D 代理 | `task.type: "cosim"`, `mode: "parameter_injection"`（见 [10 参数注入协同](example_10.md)） |

??? example "示例：将 OpenMC 计算的 TBR 置信区间接入 TRICYS 自持扫描"
    假设 OpenMC 对某液态包层方案计算得 $\text{TBR}_A = 1.14 \pm 0.03$，可直接在 TRICYS `sweep` 或 `sensitivity` 配置中传入该区间以评估启动氚量敏感性：
    ```yaml
    task:
      type: "sweep"
      parallel: true
      parameters:
        - { name: "OpenMC_TBR_Low",  blanket.TBR: 1.11, plasma.fb: 0.05 }
        - { name: "OpenMC_TBR_Nom",  blanket.TBR: 1.14, plasma.fb: 0.05 }
        - { name: "OpenMC_TBR_High", blanket.TBR: 1.17, plasma.fb: 0.05 }
      metrics:
        startup_inventory: { source: "sds.I[1]", evaluate: "startup_inventory" }
        doubling_time:     { source: "sds.I[1]", evaluate: "doubling_time" }
    ```

---

## 4. 一键批量校验与运行

```bash
# 查看全部 12 个 V2.0 官方示例清单
tricys example --list

# 批量静态校验全部示例的 Schema 2.0 配置合法性
tricys example --validate

# 运行指定示例（例如示例 01，附加 --no-vis 跳过启动可视化）
tricys example --run 1 --no-vis
```
