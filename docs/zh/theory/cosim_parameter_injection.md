# 参数注入协同（`parameter_injection`）

`parameter_injection`（引擎内部标识 `param_inject`）专用于解决**单元内部含强非线性刚性相变迭代（如低温精馏 MESH 方程），无法与全厂高频脉冲 DAE 在同一时间步内直接联立**的建模难题（典型应用为 [示例 10](../guides/example_10.md) 与 [Layer 3 专题 1：Wang 2022 ISS](../benchmarks/cosim_h2iso_wang2022.md)，接入开源 **`h2iso`** 低温精馏求解器完成 240 h 6 组分分子级全厂协同）。如需比较三大范式选型，请返回 [多尺度联合仿真总览](cosim/index.md)。

---

## 1. 前置求解 → 代理替换 → `-overrideFile` 注入时序

`ParamInjectSimulationEngine` 通过“前置严格机理求解 → 0-D 动态代理静态替换 → OpenModelica `-overrideFile` 参数注入”三步闭环，将耗时数秒至分钟级的多塔 MESH 求解降维转化为可在数秒内完成 5,000 h 全厂脉冲推演的精准动力学代理：

```mermaid
sequenceDiagram
    participant Engine as ParamInjectSimulationEngine
    participant Solver as 外部 MESH 求解器 (h2iso / CasADi)
    participant Rep as submodel_replacer.py
    participant OMC as OpenModelica (-overrideFile)
    Engine->>Solver: Stage 1: 前置求解 (通过 TRICYS_HANDLER_PARAMS 传参)
    Solver-->>Engine: 生成 override_cycle.txt (SF_top[i], tau_T, 严格 NaN/Inf 校验)
    Engine->>Rep: Stage 2: 校验端口因果/维数并替换 I_ISS / O_ISS 为 0-D 适配器
    Rep-->>OMC: 隔离工作区编译并通过 -overrideFile 覆盖注入参数
    OMC-->>Engine: Stage 3: 秒级完成全厂长周期动态推演与质量审计
```

---

## 2. 静态拓扑替换与端口兼容性强校验

### 2.1 `submodel_replacer.py` 端口校验机制
在隔离工作区将原始子系统替换为 0-D 动态代理适配器（如多组分分离器适配器）之前，`submodel_replacer.py` 调用 `validate_port_and_connection_compatibility` 执行严格静态检查：

- **因果方向与维数一致**：逐一比对原模型与代理模型的 `input`/`output` 端口名、向量维数（如 5 维原子流 vs 6 维分子流）及顶层 `connect(...)` 网络连线，任何失配立即在编译前阻断；
- **可选端口自动零方程绑定**：对代理模型暴露但顶层未连接的可选输入端口自动绑定零方程，彻底杜绝 OpenModelica 欠定（under-determined）编译失败；
- **注入参数数值防线**：对外部处理器生成的 `override_cycle.txt` 强制执行有限数校验，拦截 `NaN`、`Inf` 或负滞留时间写入仿真内核。

### 2.2 全框架唯一的 `substitute_model` 显式替换规则
与 `offline_table`（拦截器自动包裹）及 `online_step`（零 `.mo` 侵入的 FMU/SSP 同步）不同，**`parameter_injection` 是 TRICYS V2.0 中唯一必须显式声明 `substitute_model` 与 `substitute_file` 的协同模式**。Schema 2.0 校验器会在运行前自动检查该约束，确保三类模式配置边界清晰不混淆。

---

## 3. 代表物理引擎：`h2iso` 6 组分精馏方程与 5D↔6D 守恒桥接

### 3.1 `h2iso`（CasADi / IPOPT）多塔低温精馏 MESH 建模
在 [Layer 3 专题 1（Wang 2022 CFETR 内循环四塔 ISS-I 与外循环三塔 ISS-O）](../benchmarks/cosim_h2iso_wang2022.md) 中，`h2iso` 基于自动微分优化器 CasADi / IPOPT 严格联立求解 6 种氢同位素分子（$\mathrm{H}_2, \mathrm{HD}, \mathrm{HT}, \mathrm{D}_2, \mathrm{DT}, \mathrm{T}_2$）的理论级 MESH 方程：

- 支持理想 Raoult/Souers 挥发度基准及立方状态方程（EOS）非理想相平衡基准与非等摩尔溢流（非 CMO）逐级焓衡算；
- 在串联精馏塔间耦合 298.15 K 催化平衡器 $K_{\mathrm{eq}}(T) = \exp(-2\Delta G / RT)$ 实现 $\mathrm{HT}/\mathrm{DT}$ 分子转化，最大化塔顶去氚纯度与塔底富集率；
- 依据 Stichlmair 关联式计算塔内液相/气相真实持液量 $H_{i,k}$，输出每座塔的组分分离因子 `SF_top[i]` 与总氚滞留量 $H_{\mathrm{T},k}$。

### 3.2 5 维原子流 $\leftrightarrow$ 6 维分子流元素守恒桥接
全厂 0D 主干通常追踪简化元素/组分流，而低温精馏塔在分子形态上分离 6 种同位素体。`parameter_injection` 适配器严格按氚元素原子数守恒执行 5D $\leftrightarrow$ 6D 映射，并导出可直接注入 0-D 动力学方程的**纯氚等效滞留时间 $\tau_{\mathrm{T},k}$**：

$$n_{\mathrm{T}} = 2 n_{\mathrm{T}_2} + n_{\mathrm{DT}} + n_{\mathrm{HT}}, \qquad \tau_{\mathrm{T},k} = \frac{H_{\mathrm{T},k}}{\dot{m}_{\mathrm{T,feed},k}}$$

将前置严格求解得到的各组分分流比 `SF_top[i]` 与 $\tau_{\mathrm{T},k}$ 经 `-overrideFile` 注入全厂模型后，既忠实保留了多塔低温精馏的真实高滞留与分离性能，又维持了全厂 DASSL 毫秒级单次脉冲积分速度。

---

## 4. 适用假设与局限性声明（Scope & Limitations）

1. **单次推演内的定常分流与滞留假设**：经 `-overrideFile` 注入的 `SF_top[i]` 与 $\tau_{\mathrm{T},k}$ 在单次全厂动态推演期间为常值参数，适用于围绕稳态设计点运行的变脉冲负荷评估；若进料组成或流量在推演中发生宽幅漂移（显著偏离前置求解设计点），应切换至 [`offline_table`](cosim_offline_table.md) 响应面查表或分段重算刷新。
2. **代理适配器拓扑保真度**：降阶 0-D 适配器聚焦于准确复现总氚滞留时间常数与进出口分流比，不解析单次启停瞬间精馏塔逐级温度波前传播过程。
3. **跨组分单位一致性**：5D/6D 桥接要求上游全厂模型与外部求解器严格遵循统一摩尔/质量基准，详细同位素换算约定见 [单位制与多同位素规范](../reference/units_and_nomenclature.md)。

> **实践延伸**：配置运行见 [示例 10：参数注入协同 (h2iso)](../guides/example_10.md)；240 h 6 组分验证与非 CMO 基准见 [Layer 3 专题 1：Wang 2022 ISS](../benchmarks/cosim_h2iso_wang2022.md)。
