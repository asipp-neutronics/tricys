# 质量安全防线与物理语义本体理论

在核聚变氚安全分析中，“数值跑通但悄悄漏氚”或“时基缩放差 3600 倍却绿灯通过”比求解器报错更具破坏性。TRICYS V2.0 在源码层面构筑了覆盖**建模期、仿真期与后处理期**的**四层质量与物理安全防线**，并通过**30 项标准化聚变物理语义本体**消解跨模型命名异构。

```mermaid
flowchart LR
    L1["防线 1: 建模期静态体检<br>ModelAuditor (model review)<br>4 维规则 + Unified Diff 补丁"] --> L2["防线 2: 在线锁步实时审计<br>OnlineGlobalAuditor<br>FMU/SSP 梯形积分 + 基线门控"]
    L2 --> L3["防线 3: 离线全厂积分审计<br>SafetyAuditorPlugin (offline.py)<br>全时程闭环残差核算"]
    L3 --> L4["防线 4: HDF5 静态安全告警<br>static_alarm.py<br>多工况 PyTables 红线巡检"]
    Bus["PhysicsSemanticResolver<br>30 项聚变物理概念语义本体"] -.-> L1 & L3
```

---

## 1. 防线一：Modelica 静态健康体检与 Abdou (1986) 物理修复准则

`ModelAuditor`（`tricys/core/model_auditor.py`，对应 CLI `tricys model review`）在编译与仿真启动前结合 `ModelicaASTParser`（`tricys/core/introspect.py`）对 `.mo` 源码执行**四维合规审计**，并自动生成标准 **Unified Diff** 修复补丁（`--patch-output` / `--apply-patch`）：

| 审计维度 | 源码检测项 (`Finding.code`) | 严重级别 | 预防的核工程典型事故 |
| :--- | :--- | :---: | :--- |
| **1. 时基一致性** | `TIME_SCALE_MISSING`、`TIME_SCALE_OUTER_MISSING`、`HARDCODED_TIME_CONSTANT`、`TIME_SCALE_UNUSED_IN_DERIVATIVE` | `CRITICAL` / `WARNING` | 防止硬编码 `/3600` 或缺失 `time_scale` 导致 **3600× 时间膨胀/压缩失真** |
| **2. 质量守恒流股完备性** | `MISSING_DECAY_RATE_STREAM`、`MISSING_LEAK_RATE_STREAM` | `WARNING` | 防止组件存在衰变/非放射性损耗但未暴露 `decay_rate` / `leak_rate`，导致全厂质量审计断链 |
| **3. 连续态初值安全性** | `MISSING_STATE_START_VALUE` | `WARNING` | 防止 `der(...)` 微分状态变量缺失显式 `(start = ...)` 导致初始化奇异或非确定性轨迹 |
| **4. 框架与可观测性兼容** | `NO_STORAGE_COMPONENT_FOUND` | `INFO` | 确认存在可识别的主储存节点（如 `sds`/`storage`）以支撑启动库存与倍增时间核算 |

### Abdou (1986) 五项物理建模与 Agent 修复准则
当静态脚本无法自动修补复杂非标准 `.mo` 模型时，`skills/tricys-agent/references/abdou_1986_mrt_remediation.md` 依据 **Abdou et al. (*Fusion Technology* 9, 1986, pp. 250–285)** 确立了 5 项物理硬红线：

1. **集中参数守恒结构**：微分方程导数项必须严格对应进出流股与衰变/损失的代数和，严禁丢弃衰变项；
2. **时基无硬编码归一化**：所有 `der(x)` 必须规范化除以 `time_scale`，所有时间比较乘以 `time_scale`；
3. **铺底门槛分段保护**：$I \le I_{\text{th}}$ 时强制 `outflow = 0`，杜绝负流出与负库存发散；
4. **全厂流股闭环无悬空**：分支分配系数之和 $\sum \eta_i = 1$，渗漏流股必须汇入包容/去氚节点，杜绝“幽灵质量”；
5. **初值确定且具启动安全裕度**：所有微分状态显式声明 `(start = ..., fixed = true)`，储罐初装满足 $I_0 > \Delta I_{\text{deficit}}$。

---

## 2. 防线二与三：离线与在线全厂质量守恒审计架构

TRICYS 通过统一配置契约 `AuditorConfig`（`warn_threshold_g` / `kill_threshold_g` 及 `fnmatch` 变量匹配模式）同时驱动离线与在线两套审计引擎，二者均支持**瞬时速率项（梯形数值积分）与 Modelica 直接累积量变量（`cumulative_*`）混合核算**：

### 2.1 离线全厂质量守恒审计（`tricys/plugins/auditor/offline.py`）
在后处理阶段（[示例 06](../guides/example_06.md)），`audit_dataframe_mass_balance` 对每个工况的完整时序 DataFrame 执行全厂闭环核对：

$$Q_k^{\text{tot}} = \int_{t_0}^{t_{\text{end}}} \dot{q}_k(t)\,\mathrm{d}t\ (\text{梯形积分}) + \Delta Q_{k,\text{direct}}, \qquad k \in \{\text{src}, \text{leak}, \text{burn}, \text{decay}\}$$

$$E_{\text{offline}} = I_{\text{end}} - \bigl(I_{\text{init}} + Q_{\text{src}}^{\text{tot}} - Q_{\text{leak}}^{\text{tot}} - Q_{\text{burn}}^{\text{tot}} - Q_{\text{decay}}^{\text{tot}}\bigr)$$

### 2.2 在线 FMU / SSP 混合质量守恒审计（`tricys/plugins/auditor/online.py`）
在 `online_step` 协同模式下，`OnlineGlobalAuditor` 在初始化阶段自动解析独立 `.fmu` 或 `.ssp` 压缩包内的 `SystemStructure.ssd` 与 `modelDescription.xml` 绑定变量，并执行三项核安全级硬保护：

1. **初始基线可信度门控（`AuditorInitializationError`）**：启动时若初始总存量出现 `NaN`、负值、变量不可读，或配置了匹配模式却命中零变量，立即抛出 `AuditorInitializationError` 阻断运行——绝不从错误基线开始伪报“零误差”；
2. **未配置显式透明状态**：若开启 `auditor.enabled: true` 但未提供 `patterns.inventory`，`to_report_dict()` 显式返回 `status: "unconfigured"`（`configured: false`），杜绝静默绿灯；
3. **跨界面双源叠加与两级熔断**：每个宏观步 $\Delta t$ 内同时叠加 FMU 内部库存 $M_{\text{FMU}}(t)$ 与外部处理器（如 FESTIM 偏滤器）微观滞留 $M_{\text{proc}}(t)$ 及其衰变率 `processor_decay_rate`，超过 `warn_threshold_g` 记录告警，超过 `kill_threshold_g` 触发熔断中断。

---

## 3. 防线四：HDF5 静态阈值安全告警（`tricys/plugins/static_alarm.py`）

面对数十至数百个批量扫描工况，`check_thresholds` 直接面向 HDF5 `/results` 数据表执行 **PyTables 原生条件查询（`where="{col} > {max_val}"` / `where="{col} < {min_val}"`）**，无需将 GB 级时序全部加载进内存即可毫秒级定位任意工况的储罐超限峰值或低谷越线点，生成机器可读的 `alarm_report.json` 并由 `SafetyAuditorPlugin` 汇总写入工程报告。

---

## 4. 30 项聚变物理概念语义本体总线（`tricys/core/semantic.py`）

不同机构与文献的 Modelica 模型命名差异极大（例如主储罐在 `example_model.mo` 中叫 `sds.I[1]`、在 `JIN2026.mo` 中叫 `sds.inventory`、在 `Abdou2021.mo` 中叫 `comp11_Storage.inventory`）。为使后处理插件、安全审计器与自定义扩展脚本实现**一次编写、跨模型通用**，`PhysicsSemanticResolver` 维护了覆盖 5 大子系统域的 **30 项标准化聚变物理概念本体（`DEFAULT_PHYSICS_ONTOLOGY`）**：

| 子系统语义域 | 典型标准概念键 (`concept`) | 自动消解的异构变量模式示例 |
| :--- | :--- | :--- |
| **1. 主储存与启动装料** | `sds_inventory`, `sds_decay_loss`, `startup_inventory` | `sds.I[1]`, `sds.inventory`, `storage.inventory` |
| **2. 包层增殖与提取** | `blanket_inventory`, `blanket_tbr`, `blanket_residence_time`, `blanket_to_tes_fraction`, `blanket_to_cl_fraction` | `blanket.I[1]`, `bz.inventory`, `blanket.TBR`, `TBR` |
| **3. 堆芯燃烧与脉冲可用率** | `plasma_burn_fraction`, `plasma_fueling_eff`, `pulse_amplitude`, `availability_factor` | `plasma.fb`, `plasma.f_b`, `plasma.nf`, `pulseSource.width` |
| **4. 排灰、抽气与内循环 ISS** | `divertor_inventory`, `pump_inventory`, `tep_fep_inventory`, `tep_fcu_inventory`, `tep_inventory`, `dir_ratio`, `i_iss_inventory`, `i_iss_threshold` | `div.I[1]`, `tep_fep.to_sds`, `dir_fraction`, `i_iss.I[1]` |
| **5. 外循环提取、去氚与冷却净化** | `tes_inventory`, `tes_threshold`, `o_iss_inventory`, `wds_inventory`, `cps_inventory`, `vds_inventory`, `fw_inventory` 等 | `tes.I[1]`, `o_iss.I[1]`, `wds.I[1]`, `cps_pfc.inventory` |

自定义插件仅需调用 `context.resolve_physics_variable(df, "sds_inventory")` 即可安全绑定目标物理列，彻底摆脱对单一模型硬编码变量名的脆弱依赖（实战示例见 [示例 07](../guides/example_07.md)）。

---

## 5. 适用假设与局限性声明（Scope & Limitations）

1. **静态体检的语法启发式边界**：`ModelAuditor` 基于正则与 AST 检查常见时基、守恒流股与初值规范，但无法替代对复杂非线性 Modelica 物理方程组本身的数学正确性证明或人工同行评审。
2. **审计闭合范围取决于配置模式完备性**：离线与在线审计器仅对 `auditor.patterns` 匹配到的变量求和；若模型存在未暴露为输出变量的隐蔽损耗项或 `variableFilter` 过滤掉了关键流股，审计无法自动发现“未观测流股”。因此必须先用 `tricys model review` 确认流股完备性，并保留 `fnmatch` 精确转义（如 `*.I?1?`）。
3. **梯形数值积分的步长截断误差**：当使用速率变量而非 Modelica 内部精确积分变量 `cumulative_*` 时，离线与在线梯形积分在脉冲跳变处存在 $\mathcal{O}(\Delta t^2)$ 局部截断误差；推荐在高精度核安全核算中优先绑定模型原生 `cumulative_*` 状态量。
4. **语义本体的命名匹配优先级**：`PhysicsSemanticResolver` 依赖 30 项正则本体模式；当自定义模型采用非常规缩写（如 `tank_a`）导致歧义时，应在配置或插件中显式传入具体列名覆盖自动解析。
