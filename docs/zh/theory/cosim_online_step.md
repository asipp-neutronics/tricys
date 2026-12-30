# 在线步进协同（`online_step`）

`online_step` 面向**全厂库存演化与部件级微观瞬态输运场存在紧密双向因果反馈**的强耦合场景（典型应用为 [示例 09](../guides/example_09.md) 与 [Layer 3 专题 2：Shimada 2024 偏滤器](../benchmarks/cosim_divertor_shimada2024.md)，在 48 h / 960 宏观步内将 **FESTIM 2.0 / DOLFINx** 偏滤器有限元模型锁步接入全厂燃料循环）。如需比较三大范式选型，请返回 [多尺度联合仿真总览](cosim/index.md)。

---

## 1. OMSimulator / SSP / FMI 宏步长闭环时序

`OnlineStepEngine` 与 `OnlineCosimulationRunner` 基于 FMI 2.0 与 SSP（System Structure and Parameterization）标准直接调度编译后的全厂 FMU 资产，**完全不修改原始 `.mo` 源码**（且严禁声明 `substitute_model`），在每个宏观通信步 $\Delta t_{\mathrm{slow}}$ 内完成“边界提取 → 韧性包装器调度 → 微观 PDE 步进 → 回写闭合 → 实时质量审计”的强耦合闭环：

```mermaid
sequenceDiagram
    participant Runner as OnlineCosimulationRunner
    participant OMS as OMSimulator (SSP / FMU)
    participant Wrap as 三大韧性包装器栈 (processor_wrappers.py)
    participant FEM as 外部处理器 (FESTIM 2.0 / TMAP8)
    participant Aud as OnlineGlobalAuditor
    Runner->>Aud: initialize() 嗅探 FMU/SSP XML & 校验初始基线
    loop 每个宏观通信步 Δt_slow
        OMS-->>Runner: 读取边界入口通量 UnifiedStateVector
        Runner->>Wrap: process(request_vector)
        Wrap->>FEM: 多速率子步推进 (FOH 插值 + m 次微步 + 余数子步)
        FEM-->>Wrap: 返回再释放/渗透流率与微观壁面滞留量
        Wrap-->>OMS: 回写局部补偿后出口流率 & 执行 OMS doStep
        Runner->>Aud: execute_audit_step() 梯形积分 + 累积量闭合审计
    end
```

### 有状态处理器接口契约（`AbstractTrackProcessor`）
任意外部微观/部件求解器只需继承 `AbstractTrackProcessor`（`tricys/online_cosim/processor_base.py`）并实现四个标准生命周期方法即可零侵入接入：

- `initialize(TrackProcessorContext)`：加载网格、材料参数与初值场；
- `process(UnifiedStateVector) -> TrackResult`：接收当前宏观步入口通量并推进内部状态，返回出口流率与实时滞留量；
- `get_mass_inventory()`：向 `OnlineGlobalAuditor` 暴露子系统内部精确总氚存量（单位 `g`）；
- `finalize()`：安全释放有限元上下文与落盘场诊断数据。

---

## 2. 三大在线工程韧性包装器（`tricys/online_cosim/processor_wrappers.py`）

真实多尺度在线锁步面临**跨时间尺度步长失配、黑盒数值微漂移、以及极端瞬态下外部有限元发散崩溃**三大工程风险。TRICYS 在 `processor_wrappers.py`（701 行）中构建了可组合装饰器栈：

1. **`RuntimeTimeScaleCoordinatorWrapper`（双向多速率时间尺度协调器）**：
   - **主链慢、组件快（$\Delta t_{\mathrm{slow}} > \Delta t_{\mathrm{comp}}$）**：将主链输入按**一阶保持（FOH）线性插值**细分至 $m = \lfloor \Delta t_{\mathrm{slow}} / \Delta t_{\mathrm{comp}} \rfloor$ 个微观子步，并在存在非整除余量时自动追加**余数子步（`remainder_h`）**彻底消除时间舍入间隙，最终按时间加权积分平均（ZOH）回传主链；
   - **主链快、组件慢（$\Delta t_{\mathrm{slow}} < \Delta t_{\mathrm{comp}}$）**：在 $m$ 个主链快步内严格执行**入口质量流量时间积分累加**，满步触发慢速组件一次求解并以 FOH 平滑回馈。
2. **`LocalMassCompensatorWrapper`（多组分带死区漏桶局部质量补偿器）**：
   - 拦截黑盒 Processor 的白名单进出口质量流并计入内部衰变与释放项，采用带死区阈值（`deadband_g`）与松弛时间常数（`relaxation_time_h`）的**漏桶算法（Leaky Bucket）**对局部质量微漂移实施无振铃平滑补偿；发生影子 FMU 回退时自动挂起补偿并直通返回。
3. **`ShadowFMUFallbackWrapper`（影子 FMU 伴随热备与无扰降级器）**：
   - 通过 `fmpy` 在后台伴随步进一个与被替代子系统等价的**影子 FMU**，每个正常步后将高精度外部求解器的真实库存**强制状态同步（Force State Sync）**覆写回影子 FMU 以消除并行漂移；一旦外部求解器（如有限元牛顿迭代）在极端瞬态发散崩溃，立即无扰切换由影子 FMU 接管继续推演，确保长周期仿真不中断。

---

## 3. 代表物理引擎：FESTIM 2.0 / TMAP8 偏滤器热-氚多物理场 PDE

在 [Layer 3 专题 2（Shimada 2024 ITER 三层铠装偏滤器 5.5 mm W / 1.0 mm Cu / 1.5 mm CuCrZr）](../benchmarks/cosim_divertor_shimada2024.md) 中，组件级求解器同时求解瞬态热传导与 **Fick 扩散 + McNabb–Foster 多能级陷阱俘获**偏微分方程组：

$$\frac{\partial C_m}{\partial t} + \sum_k \frac{\partial C_{t,k}}{\partial t} = \nabla \cdot \bigl(D(T)\nabla C_m\bigr) - \lambda_{\mathrm{T}} C_m, \qquad \frac{\partial C_{t,k}}{\partial t} = \alpha_{t,k} C_m (C_{t0,k} - C_{t,k}) - \alpha_{r,k}(T) C_{t,k}$$

- **物理边界条件**：迎等离子体面采用 Neumann 注入通量 $-D\nabla C_m \cdot \mathbf{n} = \Phi_{\mathrm{imp}}(t)$（或 Robin 表面复合 $J_{\mathrm{rec}} = K_r C_m^2$）；冷却水道壁采用 Dirichlet $C_m = 0$ 或对流传质边界；
- **异质材料界面 Sievert 化学势连续性与离散守恒**：跨越 W / Cu / CuCrZr 界面时，溶解度 $K_S(T)$ 发生数量级跳变，须以化学势 $\theta = C_{m,1}/K_{S,1}(T) = C_{m,2}/K_{S,2}(T)$ 为连续未知量，并配合上步温度快照 `T_prev_fn`、归属子域（owner-subdomain）陷阱装配与无量纲缩放因子 $K_{\mathrm{scale}}$ 消除脉冲降温阶段的虚假质量源。

---

## 4. 在线跨尺度质量守恒闭合审计（`OnlineGlobalAuditor`）

每个宏观步完成后，`OnlineGlobalAuditor`（`tricys/plugins/auditor/online.py`）对 FMU 速率绑定执行**梯形数值积分**，并叠加 FMU 直接累积量变量与外部处理器实时滞留量 $M_{\mathrm{proc}}(t)$，实时核算全厂质量闭合残差（单位 `g`）：

$$E_{\mathrm{mass}}(t) = \bigl(M_{\mathrm{FMU}}(t) + M_{\mathrm{proc}}(t)\bigr) - \bigl(M_{\mathrm{init}} + Q_{\mathrm{src}}(t) - Q_{\mathrm{leak}}(t) - Q_{\mathrm{burn}}(t) - Q_{\mathrm{decay}}(t)\bigr)$$

关于初始基线信任门控（`AuditorInitializationError`）及审计未配置时的诚实状态上报（`status: "unconfigured"`），详见 [质量审计与物理语义本体](auditing_and_ontology.md)。

---

## 5. 适用假设与局限性声明（Scope & Limitations）

1. **宏步长显式耦合滞后**：显式锁步交换在高频脉冲边沿引入 $\mathcal{O}(\Delta t_{\mathrm{slow}})$ 耦合截断误差，须结合步长收敛检验与 `OnlineGlobalAuditor` 残差阈值约束确定 $\Delta t_{\mathrm{slow}}$。
2. **影子 FMU 降级的精度边界**：`ShadowFMUFallbackWrapper` 旨在保障极端崩溃下的系统可用性与连续性，一旦触发回退，后续步长将退化为降阶 0D 响应，审计日志会显式标记降级时段以防误当作全段高保真结果引用。
3. **跨进程/容器内存约束**：3D 高密度网格 FEM 求解开销随自由度显著增长，长周期全厂评估建议结合 1D/2D 代表截面模型或时间步协调器合理控制单步核时。

> **实践延伸**：配置运行见 [示例 09：在线步进协同 (FESTIM)](../guides/example_09.md)；双代码验证与 48 h 锁步实测见 [Layer 3 专题 2：Shimada 2024 偏滤器](../benchmarks/cosim_divertor_shimada2024.md)。
