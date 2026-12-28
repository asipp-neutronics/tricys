# 离线查表协同（`offline_table`）

`offline_table` 面向**与全厂瞬态弱反馈、或可通过高保真响应面/批处理流程表征**的外部化工与物性子系统（典型应用为 [示例 08](../guides/example_08.md) 与 [Layer 3 专题 3：Zhang 2026 I-ISS](../benchmarks/cosim_dwsim_zhang2026.md)，基于原生 **DWSIM 9.0.5** 替代全厂内部同位素分离系统 `I_ISS`）。如需比较三大范式选型，请返回 [多尺度联合仿真总览](cosim/index.md)。

---

## 1. 两阶段 Run–Process–Rerun 调度时序

`OfflineTableEngine`（`tricys/simulation/engines/offline_table.py`）将高保真化工求解与全厂脉冲 DAE 积分在时间轴上显式解耦为三个确定性阶段，从而彻底避免在 DASSL 变步长迭代内频繁触发外部相平衡求解器：

```mermaid
sequenceDiagram
    participant Engine as OfflineTableEngine
    participant OMC as OpenModelica (全厂)
    participant Handler as 外部求解器 (DWSIM 9.0.5 / 响应面)
    participant Gen as interceptor.py
    Engine->>OMC: Stage 1: 运行基准全厂模型
    OMC-->>Engine: 导出目标子系统入口流股时序 CSV
    Engine->>Handler: Stage 2: 批处理求解出口响应与滞留 (Fail-Fast 契约)
    Handler-->>Engine: 输出标准化时间-出口响应表 CSV
    Engine->>Gen: Stage 3: 自省端口并生成 <Submodel>_Interceptor (CombiTimeTable)
    Gen-->>OMC: 隔离工作区重编译并执行高保真全厂闭环仿真
```

---

## 2. 拦截器自动生成与查表治理契约

### 2.1 `interceptor.py` 端口自省与直通透传
- **自动生成拦截壳**：前处理插件 `interceptor` 调用 `interceptor.py` 自省目标子模型（如 `i_iss`）的输入/输出端口维数、命名与因果方向，自动生成包裹组件 `<Submodel>_Interceptor`，并在内部嵌入 Modelica 标准库 `CombiTimeTable` 查表驱动外部输出信号。
- **单调时序清洗与未映射端口直通**：`OfflineTableEngine` 在写表前强制执行 `clean_monotonic_time_series` 消除 DASSL 事件重采样产生的重复时间戳（保证 $t_{k+1} > t_k$ 严格单调），对未由外部处理器接管的辅助端口保留原路径直通透传。
- **严禁指定 `substitute_model`**：在 `offline_table` 模式下，子模型替换由 `interceptor.py` 全自动生成并接管；在 Schema 2.0 中显式声明 `substitute_model` 属于非法配置，校验阶段将直接拦截。

### 2.2 越界策略（`bounds_policy`）与原生 DWSIM Fail-Fast 契约
- **显式查表域边界治理（`bounds_policy`）**：当变工况进料流率或同位素组成超出预建响应面网格范围时，平台严禁静默外推：默认采用 `bounds_policy: "error"` 立即报错终止；若工程分析需在域边界钳位近似，必须显式声明 `bounds_policy: "clamp"` 并在审计产物中如实记录越界步数与最大偏差。
- **原生 DWSIM 9.0.5 Fail-Fast 原则**：在 All-in-One 容器内通过 `.NET 8 + pythonnet` 驱动原生 DWSIM 9.0.5 执行流程计算时，任何流股写入失败、塔收敛失败或出口读取异常均立即抛出错误并中断任务，**绝不静默回退至经验近似或补零**。

---

## 3. 代表物理引擎：DWSIM 9.0.5 低温精馏 6 组分 MESH / EOS 建模

在 [Layer 3 专题 3（Zhang 2026 CFEDR 三塔闭环 I-ISS）](../benchmarks/cosim_dwsim_zhang2026.md) 中，外部化工引擎针对 6 种氢同位素分子（$\mathrm{H}_2, \mathrm{HD}, \mathrm{HT}, \mathrm{D}_2, \mathrm{DT}, \mathrm{T}_2$）在第 $j$ 理论级同时求解 **M**（物料平衡）、**E**（相平衡）、**S**（摩尔分数归一）与 **H**（级焓衡算）方程组：

$$y_{i,j} = K_{i,j}(T_j, P_j, \mathbf{x}_j, \mathbf{y}_j)\, x_{i,j}, \qquad K_{i,j} = \frac{\phi_i^L(T_j, P_j, \mathbf{x}_j)}{\phi_i^V(T_j, P_j, \mathbf{y}_j)}$$

- **非理想气液相平衡（EOS）**：支持理想 Raoult/Souers 基准以及全混合 **Peng–Robinson / SRK** 立方状态方程计算液相/气相逸度系数比 $K_i$，准确反映低温高压下的氢同位素非理想挥发度差异；
- **常温催化平衡器（298.15 K）**：在串联精馏塔之间通过催化反应 $\mathrm{H}_2 + \mathrm{T}_2 \rightleftharpoons 2\mathrm{HT}$、$\mathrm{D}_2 + \mathrm{T}_2 \rightleftharpoons 2\mathrm{DT}$ 与 $\mathrm{H}_2 + \mathrm{D}_2 \rightleftharpoons 2\mathrm{HD}$ 重分配分子形态，平衡常数遵循标准生成吉布斯自由能关系 $K_{\mathrm{eq}}(T) = \exp(-2\Delta G / RT)$；
- **填料塔持液与水力滞留**：基于 **Stichlmair 关联式** 与 80% 泛点塔径准则计算规整填料气液持液率，进而量化全厂级低温精馏实际滞留氚存量（对比简化 0D 常数假设可消除数百克级启动库存偏差）。

---

## 4. 适用假设与局限性声明（Scope & Limitations）

1. **弱双向瞬态反馈假设**：`offline_table` 假设子系统出口响应变化在当前时间窗内不会剧烈改写自身入口激励；若出口变化强烈反作用于入口并诱发闭环振荡，应改用 [`online_step`](cosim_online_step.md) 或增加外层迭代收敛检查。
2. **响应面采样维度与边界覆盖**：多维响应面精度取决于预采样节点密度（如专题 3 的 35 节点 2D 网格）与工况边界覆盖；越界工况须按 `bounds_policy` 显式审计。
3. **物性参数校准透明性**：部分文献低温精馏流程中未披露的偏心因子、再沸器死体积或填料几何系数均在 [物性参数溯源参考](../reference/material_properties.md) 与 [专题 3 报告](../benchmarks/cosim_dwsim_zhang2026.md) 中逐项公开标注。

> **实践延伸**：配置运行见 [示例 08：离线查表协同 (DWSIM)](../guides/example_08.md)；完整验证数据见 [Layer 3 专题 3：Zhang 2026 I-ISS](../benchmarks/cosim_dwsim_zhang2026.md)。
