# 四级自愈树与诊断屏障

执行 `tricys run -c <config.yaml> --diagnose` 时，主入口将整个工作流包裹在 **`DiagnosticsBarrier`**（`tricys/core/diagnostics.py`）上下文管理器中。一旦发生异常，`DiagnosticsClassifier` 按固定优先级对异常进行四级归因，向 `stderr` 打印结构化诊断横幅，并将完整诊断报告持久化为 **`diagnostics.json`**，供工程师或 AI Coding Agent 自动执行自愈修复。

```mermaid
flowchart TD
    Run["tricys run -c case.yaml --diagnose"] --> Catch{"发生异常?"}
    Catch -- "否" --> OK["正常完成并交付 HDF5 / 工程报告"]
    Catch -- "是" --> C1{"Level 1: Pydantic / Schema / KeyError?"}
    C1 -- "是" --> E1["ERR_CONFIG_INVALID<br>action: modify_yaml"]
    C1 -- "否" --> C2{"Level 2: Modelica / loadFile / buildModel?"}
    C2 -- "是" --> E2["ERR_MODELICA_COMPILE<br>action: patch_modelica"]
    C2 -- "否" --> C3{"Level 3: DASSL / step size / negative inventory?"}
    C3 -- "是" --> E3["ERR_SOLVER_STEP_UNDERFLOW / ERR_NEGATIVE_INVENTORY<br>action: adjust_solver"]
    C3 -- "否" --> C4{"Level 4: mass balance / conservation / residual?"}
    C4 -- "是" --> E4["ERR_MASS_BALANCE_VIOLATION<br>action: check_streams"]
    C4 -- "否" --> E5["ERR_RUNTIME_EXECUTION / SecurityValidationError<br>action: inspect_logs"]
    E1 & E2 & E3 & E4 & E5 --> Out["写入 diagnostics.json & 退出码 1"]
```

---

## 1. 四级故障树错误码字典

| 层级 (`ErrorLevel`) | 错误码 (`error_code`) | `suggested_fix.action` | 触发判定特征 | 推荐自愈措施 |
| :--- | :--- | :--- | :--- | :--- |
| **`LEVEL_1_CONFIG`** | `ERR_CONFIG_INVALID` | `modify_yaml` | `ValidationError`、`ValueError`、`KeyError` 或配置校验异常 | 运行 `tricys validate -c <cfg>`，按 `root_cause` 字段定位修正 Schema 2.0 键名、类型或路径 |
| **`LEVEL_2_MODELICA`** | `ERR_MODELICA_COMPILE` | `patch_modelica` | `Modelica`、`CompilationFailed`、`CompilerError`、`loadFile`、`buildModel`、`syntax error` | 运行 `tricys model review <mo> <Model> --json`，按报错行号修补 `.mo` 语法或端口连线 |
| **`LEVEL_3_SOLVER`** | `ERR_SOLVER_STEP_UNDERFLOW` | `adjust_solver` | `dassl`、`step size`、`underflow`、`convergence`、`singularity` | 切换求解器（`dassl` ↔ `ida`）并放宽 `scenario.tolerance`（默认自动建议 `×10`） |
| **`LEVEL_3_SOLVER`** | `ERR_NEGATIVE_INVENTORY` | `adjust_solver` | 异常信息包含 `negative inventory` | 检查启动装填量 $I_S^0$、燃烧率或脉冲占空比，并收紧/切换刚性求解器防止下冲 |
| **`LEVEL_4_PHYSICS`** | `ERR_MODEL_TERMINATE` | `override_guard_parameter` | 异常信息包含 `terminate(`、`simulation terminated`、倍增停机或限值早停 | 区分工程保护达标截断与数值崩溃；确认长周期物理意图后按需覆写保护阈值或开关参数 |
| **`LEVEL_4_PHYSICS`** | `ERR_MASS_BALANCE_VIOLATION` | `check_streams` | 异常信息包含 `conservation`、`mass balance`、`residual`（含离线审计超 `kill_threshold_g`） | 核查 `rate_time_unit`、`exclude_patterns`、`decay_rate`/`leak_rate` 及子系统传质收率闭合性 |
| **`UNKNOWN` / Runtime** | `ERR_RUNTIME_EXECUTION` *(或插件 AST `SecurityValidationError`)* | `inspect_logs` | 其他未分类运行时异常或外部插件 AST 安全违规 | 检查 `traceback_summary`；若为外部插件，运行 `tricys plugin test <file.py> --json` 移除禁用导入/调用 |

---

## 2. `diagnostics.json` 数据结构规约

`DiagnosticRecord.to_json()` 输出的 JSON 文档严格遵循以下契约：

```json
{
  "status": "FAILED",
  "error_level": "LEVEL_3_SOLVER",
  "error_code": "ERR_SOLVER_STEP_UNDERFLOW",
  "message": "Numerical simulation kernel halted: DASSL step size underflow at t=142.5",
  "root_cause": "Solver integration failed to converge; step size dropped below minimum threshold.",
  "context_snapshot": {
    "config_path": "run_case.yaml",
    "task_type": "simulate",
    "solver": "dassl",
    "tolerance": 1e-06
  },
  "suggested_fix": {
    "action": "adjust_solver",
    "modifications": {
      "scenario.method": "ida",
      "scenario.tolerance": 1e-05
    },
    "explanation": "Switch solver from 'dassl' to 'ida' and relax tolerance to 1e-05 to overcome stiff numerical boundaries.",
    "patch_diff": null
  },
  "traceback_summary": [
    "Traceback (most recent call last):",
    "..."
  ]
}
```

### 字段说明
- **`error_level`**：枚举值 `LEVEL_1_CONFIG` / `LEVEL_2_MODELICA` / `LEVEL_3_SOLVER` / `LEVEL_4_PHYSICS` / `UNKNOWN`。
- **`context_snapshot`**：异常发生时的任务上下文快照（含 `config_path`、`task_type` 等）。
- **`suggested_fix.modifications`**：可直接程序化应用的 Schema 2.0 配置修改键值对（如 Level 3 自动给出 `scenario.method` 与 `scenario.tolerance`）。
- **`traceback_summary`**：自动截断保留最近 4 行核心调用栈，避免淹没 Agent 上下文窗口。

---

## 3. Agent 七步自愈闭环规范（`skills/tricys-agent`）

结合机器可读 CLI 与四级诊断屏障，AI Coding Agent 按以下闭环自主完成全周期仿真：

1. **Review**：执行 `tricys model review <mo> <Model> --json` 检查模型静态健康度；
2. **Remediate**：若存在时基或守恒流股缺失，按审查报告生成/应用补丁；
3. **Introspect**：执行 `tricys model inspect <mo> <Model> --json` 提取 100% 实测符号；
4. **Synthesize**：基于实测符号合成 Schema 2.0 YAML，并通过 `tricys validate -c <cfg>` 校验；
5. **Execute**：运行 `tricys run -c <cfg> --diagnose` 执行仿真；
6. **Self-Heal**：若退出码非 0，解析 `diagnostics.json` 的 `error_code` 与 `suggested_fix` 自动修补后重试；
7. **Deliver**：核验 HDF5 指标与质量守恒审计报告，交付 Markdown/DOCX/PDF 工程报告。
