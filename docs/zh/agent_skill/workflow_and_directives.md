# 八大最高纪律与七步闭环工作流

`skills/tricys-agent/SKILL.md` 将核工程级可靠性要求编码为 **八大最高防幻觉纪律（Prime Directives）** 与 **七步法闭环工作流（The 7-Step Lifecycle）**，确保 AI Agent 在复杂聚变燃料循环任务中始终保持可验证、可追溯与可自愈。

---

## 1. 八大最高纪律（Prime Directives）

| 编号 | 纪律名称 | 核心约束与工程底线 |
| :---: | :--- | :--- |
| **1** | **模型中心与零幻觉** | 严禁脱离具体 `.mo` 源码臆造变量名或拓扑；YAML 中引用的全部 `source` / `variableFilter` / `patterns` 必须 100% 源自实测自省结果 |
| **2** | **无自省不配置，跨文件必带依赖** | 合成任何 Schema 2.0 配置前必须先执行 `tricys model inspect [--aux-file ...] --json`（支持目录型 `package.mo` 与 `extends` 继承展开），区分主干氚存量、非氚组分与并行诊断态 |
| **3** | **先门禁审查后仿真，尊重冻结基线** | 新模型或修改后的模型必须先运行 `tricys model review [--aux-file ...] [--profile ssp] [--omc-check] --json`；识别三轨 SI 秒制合规与集中/分布式守恒，严禁原地修改带 `FROZEN.md` 的冻结基线 |
| **4** | **闭环自愈原则** | 仿真遇异常必须挂载 `--diagnose`，依据 `diagnostics.json` 中的 `error_code` 与 `suggested_fix` 自主排查重试直至收敛 |
| **5** | **常识边界 vs 实测金标准** | Abdou 1986 / 2021 等文献作为聚变物理常识与 MRT 修补参考，严禁强求用户模型套用文献固定拓扑；以实测 `.mo` 与 `v2_examples` 为落地金标准 |
| **6** | **插件自治与 AST 安全红线** | 遇到未内置需求时主动编写外部插件；严格遵守 AST 沙箱黑名单（禁用 `subprocess`/`socket`/`eval`/`os.system` 等），使用 `PhysicsSemanticResolver` 解耦列名 |
| **7** | **协同范式边界与替换红线** | `offline_table` 与 `online_step` **严禁声明 `substitute_model`**；仅 `parameter_injection` 必须显式声明并通过 `submodel_replacer.py` 零悬空校验；严禁混接 5D 原子流与 6D 分子流 |
| **8** | **统一容器与双端热挂载** | 依托 `tricys_allinone` 单容器（OpenModelica 1.27.2 + FESTIM 2.0 + DWSIM 9.0.5 + `h2iso`），宿主机改码、容器 `-u appuser` 执行，严禁破坏宿主机属主 |

---

## 2. 适用模型三级边界契约（Tier 1 / Tier 2 / Tier 3）

| 适用层级 | 模型物理形态与工程特征 | `tricys-agent` 职责范围 | 明确边界 / 红线 |
| :--- | :--- | :--- | :--- |
| **Tier 1（原生全闭环）** | 0D 集中参数 / 多隔室 / 多层围包 / 多同位素 ODE/DAE 模型（单 `.mo`、目录型 `package.mo`、薄包装外部核、FMU/SSP 零方程拓扑） | 完整覆盖：模型修改 → 静态与 `--omc-check` 审查 → 自省 → 仿真/扫参/寻优 → 守恒审计 → 报告 | OpenModelica 1.27+ 可开源编译；显式表达存量与质量流 |
| **Tier 2（协同扩展适配）** | 含微观 1D/2D/3D PDE（FESTIM/FEniCSx）、严密多塔精馏 MESH（`h2iso`/DWSIM）或外部控制耦合的混合多尺度模型 | 主系统侧维护 0D/代理端口拓扑；微观求解通过 `offline_table` / `online_step` / `parameter_injection` 接入 | 严禁将 PDE 或黑盒微观迭代硬塞入主 `.mo` 源码 |
| **Tier 3（明确越界，仅交接）** | 纯三维 CFD、纯蒙特卡洛中子输运（OpenMC/MCNP）、闭源加密商业模型库、无物理质量流的纯黑盒拟合 | 主动拒接 MRT 自动修补与全厂守恒审计，仅可协助对接外部边界数据 | 严禁对 Tier 3 模型强行套用 `decay_rate` 或 `time_scale` 规则 |

---

## 3. 全生命周期七步闭环与改模六步安全协议

```mermaid
flowchart TD
    A["用户自然语言需求"] --> B["Step 1: Review<br>tricys model review --json"]
    B --> C{"存在缺陷?"}
    C -- "Warning / Critical" --> D["Step 2: Remediate<br>Agent 物理研判 + 源码 Diff 修补"]
    D --> B
    C -- "PASS" --> E["Step 3: Introspect<br>tricys model inspect --json"]
    E --> F["Step 4: Synthesize & Validate<br>模板合成 YAML + AST 插件 + validate"]
    F --> G["Step 5: Execute<br>tricys run -c cfg.yaml --diagnose"]
    G --> H{"退出码判断"}
    H -- "exit 1 (异常)" --> I["Step 6: Self-Heal<br>解析 diagnostics.json 四级故障树"]
    I --> F
    H -- "exit 0 (成功)" --> J["Step 7: Deliver<br>KPI 标定 + 物理洞察 + 三格式报告路径"]
```

### 各阶段故障自愈映射（Step 6）

当 `--diagnose` 捕获异常并在当前工作目录写出 `diagnostics.json` 时，Agent 按分级故障树执行确定性自愈（完整错误码详见 [四级自愈树与诊断屏障](../reference/self_healing_tree.md)）：

- **Level 1（`ERR_CONFIG_INVALID`）**：按 `suggested_fix` 修正 YAML 字段名、类型或缺失必填键；
- **Level 2（`ERR_MODELICA_COMPILE`）**：定位报错行号修补 `.mo` 语法、未定义符号或方程欠定；
- **Level 3（`ERR_SOLVER_STEP_UNDERFLOW` / `ERR_NEGATIVE_INVENTORY`）**：按诊断建议将 `scenario.method` 从 `dassl` 切换为 `ida`、放宽 `scenario.tolerance` 或抬高初始充料 $I_0$；
- **Level 4（`ERR_MASS_BALANCE_VIOLATION` / `ERR_MODEL_TERMINATE`）**：前者排查 `rate_time_unit`、`exclude_patterns` 与遗漏流股（离线 `kill_threshold_g` 超限即触发）；后者区分 Modelica `when/terminate()` 工程保护截断（如倍增达标或限值早停）与数值崩溃，按物理意图决定是否覆写保护参数；
- **插件异常（`ERR_PLUGIN_FAILURE` / `SecurityValidationError`）**：运行 `tricys plugin test <file.py> --json` 剔除违规导入或修复 `PipelineContext` 依赖顺序。

### Modelica 模型安全修改与重构六步协议

当直接修改或扩展 `.mo` 模型源码时，配套 Agent 强制执行以下六步工程协议：

1. **改动前门禁与基线锁存**：核查 `FROZEN.md` 与外部标定哈希脚本，先运行现有基线记录关键不变量（$I_{\min}$、$t_{\text{turning}}$、$\Delta M$、初始化告警数）；
2. **最小范围物理修改**：保持端口因果与默认向后兼容；新微分状态补齐 `fixed = true`；平行诊断 ODE 独立输出衰变率、不混入主干 `decay_rate`；
3. **静态审查 + 实编译门禁**：执行 `tricys model review <mo|package.mo> <Model> [--aux-file ...] [--profile ssp] --omc-check --json`，核验 `OMC_CHECK_PASSED`（方程数 = 变量数）；
4. **物理不变量回归**：挂载离线 `auditor` 验证全厂质量残差 $\Delta M$、分流之和 $\sum \eta_i = 1$ 与存量非负有界；
5. **新机制消融对照**：执行“默认态 vs 开启/关闭态”对照仿真，证明修改真实生效而非死代码；
6. **文档与回归断言同步**：同步更新模型文档、术语映射及回归测试断言。
