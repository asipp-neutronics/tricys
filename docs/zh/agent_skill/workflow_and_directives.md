# 八大最高纪律与七步闭环工作流

`skills/tricys-agent/SKILL.md` 将核工程级可靠性要求编码为 **八大最高防幻觉纪律（Prime Directives）** 与 **七步法闭环工作流（The 7-Step Lifecycle）**，确保 AI Agent 在复杂聚变燃料循环任务中始终保持可验证、可追溯与可自愈。

---

## 1. 八大最高纪律（Prime Directives）

| 编号 | 纪律名称 | 核心约束与工程底线 |
| :---: | :--- | :--- |
| **1** | **模型中心与零幻觉** | 严禁脱离具体 `.mo` 源码臆造变量名或拓扑；YAML 中引用的全部 `source` / `variableFilter` / `patterns` 必须 100% 源自实测自省结果 |
| **2** | **无自省不配置** | 合成任何 Schema 2.0 配置前必须先执行 `tricys model inspect --json` 提取真实参数、存量与流股树 |
| **3** | **先审查后仿真，智能介入修补** | 新模型或修改后的模型必须先运行 `tricys model review --json`；程序探针负责发现缺陷，Agent 通读源码上下文按物理机理完成认知修补并展示 Diff |
| **4** | **闭环自愈原则** | 仿真遇异常必须挂载 `--diagnose`，依据 `diagnostics.json` 中的 `error_code` 与 `suggested_fix` 自主排查重试直至收敛 |
| **5** | **常识边界 vs 实测金标准** | Abdou 1986 / 2021 等文献作为聚变物理常识与 MRT 修补参考，严禁强求用户模型套用文献固定拓扑；以实测 `.mo` 与 `v2_examples` 为落地金标准 |
| **6** | **插件自治与 AST 安全红线** | 遇到未内置需求时主动编写外部插件；严格遵守 AST 沙箱黑名单（禁用 `subprocess`/`socket`/`eval`/`os.system` 等），使用 `PhysicsSemanticResolver` 解耦列名 |
| **7** | **协同范式边界与替换红线** | `offline_table` 与 `online_step` **严禁声明 `substitute_model`**；仅 `parameter_injection` 必须显式声明并通过 `submodel_replacer.py` 零悬空校验；严禁混接 5D 原子流与 6D 分子流 |
| **8** | **统一容器与双端热挂载** | 依托 `tricys_allinone` 单容器（OpenModelica 1.27.1 + FESTIM 2.0 + DWSIM 9.0.5 + `h2iso`），宿主机改码、容器 `-u appuser` 执行，严禁破坏宿主机属主 |

---

## 2. 全生命周期七步闭环（The 7-Step Lifecycle）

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
- **Level 4（`ERR_MASS_BALANCE_VIOLATION`）**：排查遗漏的衰变/过程损失流股并收紧积分容差；
- **插件异常（`ERR_PLUGIN_FAILURE` / `SecurityValidationError`）**：运行 `tricys plugin test <file.py> --json` 剔除违规导入或修复 `PipelineContext` 依赖顺序。
