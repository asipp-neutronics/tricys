# 多尺度联合仿真总览与范式选型

聚变堆氚燃料循环天然跨越多个物理域与时间尺度：面向等离子体部件（PFC）的离子注入、陷阱俘获与热扩散发生在**毫秒至秒级**，化工级低温精馏塔内 6 组分气液相平衡（VLE）涉及**强非线性相变迭代**，而全厂燃料库存演化与自持倍增则跨越**数千小时至数年**。

为在不牺牲全厂 DAE 收敛稳定性与计算效率的前提下引入高保真子系统机理模型，TRICYS V2.0 按**耦合强度与求解刚性特征**抽象出三大标准化异构协同仿真范式，并由同一套 Schema 2.0 引擎统一编排。

---

## 1. 跨尺度协同范式选型决策树

```mermaid
flowchart TB
    Start{"多尺度联合仿真选型"} --> Q1{"外部高保真模型与全厂是否存在<br>强双向瞬态场反馈?"}
    Q1 -- "是 (如偏滤器多物理场壁面滞留)" --> M2["3.2 在线步进协同 (online_step)<br>OMSimulator / SSP / FMI 锁步 + 三大韧性包装器"]
    Q1 -- "否 (单向/弱反馈或稳态解耦单元)" --> Q2{"外部单元是否以稳态参数映射为主<br>(可降维为 0-D 动态代理)?"}
    Q2 -- "否 (需追踪变工况出口时序/响应面)" --> M1["3.1 离线查表协同 (offline_table)<br>两阶段 Run-Process-Rerun 拦截查表"]
    Q2 -- "是 (前置严格求解并注入分离比/滞留时间)" --> M3["3.3 参数注入协同 (parameter_injection)<br>前置求解 + 0-D 代理替换 + -overrideFile 注入"]
```

---

## 2. 三大异构协同范式横向对照

| 维度 | [离线查表协同 (`offline_table`)](../cosim_offline_table.md) | [在线步进协同 (`online_step`)](../cosim_online_step.md) | [参数注入协同 (`parameter_injection`)](../cosim_parameter_injection.md) |
| :--- | :--- | :--- | :--- |
| **Schema 引擎标识** | `offline_table` | `online_step` | `param_inject` / `parameter_injection` |
| **物理耦合强度** | 弱双向反馈 / 变工况动态查表 | **强双向瞬态闭环反馈** | 稳态前置求解 + 动态参数化降阶 |
| **模型修改规则** | 自动生成 `<Submodel>_Interceptor`（`CombiTimeTable`） | **零 `.mo` 侵入**，直接驱动 `.ssp` / FMU 黑盒 | 隔离工作区显式替换为 0-D 动态代理适配器 |
| **`substitute_model`** | **严禁指定**（由拦截器自动生成） | **严禁指定**（通过 FMI 端口同步） | **必须显式声明**（唯一允许模式） |
| **核心质量与韧性机制** | 单调清洗、`bounds_policy`、Fail-Fast 契约 | 多速率时间协调、漏桶质量补偿、影子 FMU 热备、`OnlineGlobalAuditor` | 端口因果/维数强校验、NaN 拦截、5D↔6D 元素守恒桥接 |
| **代表外部物理引擎** | **DWSIM 9.0.5**（`.NET 8`）、代理响应面 | **FESTIM 2.0 (DOLFINx)**、**INL TMAP8** | **`h2iso`**（CasADi / IPOPT 低温精馏） |
| **配套实践指南** | [示例 08：离线查表协同 (DWSIM)](../../guides/example_08.md) | [示例 09：在线步进协同 (FESTIM)](../../guides/example_09.md) | [示例 10：参数注入协同 (h2iso)](../../guides/example_10.md) |
| **Layer 3 权威基准** | [专题 3：Zhang 2026 I-ISS](../../benchmarks/cosim_dwsim_zhang2026.md) | [专题 2：Shimada 2024 偏滤器](../../benchmarks/cosim_divertor_shimada2024.md) | [专题 1：Wang 2022 ISS](../../benchmarks/cosim_h2iso_wang2022.md) |

---

## 3. 分节导读

- **[离线查表协同（`offline_table`）](../cosim_offline_table.md)**：深入两阶段 Run–Process–Rerun 时序、`interceptor.py` 查表拦截、`bounds_policy` 与原生 DWSIM 9.0.5 化工流程 MESH/EOS 建模。
- **[在线步进协同（`online_step`）](../cosim_online_step.md)**：深入 OMSimulator/SSP/FMI 锁步循环、`AbstractTrackProcessor`、三大工程韧性包装器（`processor_wrappers.py`）、FESTIM 2.0 / TMAP8 偏滤器热-氚 PDE 及 `OnlineGlobalAuditor` 混合质量审计。
- **[参数注入协同（`parameter_injection`）](../cosim_parameter_injection.md)**：深入 `ParamInjectSimulationEngine` 前置求解与 `-overrideFile` 覆盖、`submodel_replacer.py` 端口强校验、`h2iso` 6 组分精馏方程及 5D 原子↔6D 分子守恒桥接。
