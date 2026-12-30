# 发布说明与更新日志

本页汇总 TRICYS V2.0 系列正式版本的修复、行为变更、升级提示与质量验证记录（同步自仓库根目录 `RELEASE_NOTES.md`）。

---

## 2.0.2+（`main` 持续演进）

- **协同仿真与审计鲁棒性加固**：
  - `OnlineGlobalAuditor` 在启用但未配置 `patterns.inventory` 时，`to_report_dict()` 显式返回 `status: "unconfigured"`（`configured: false`），杜绝伪报通过；
  - DWSIM 9.0.5 原生模式写流、求解、读结果失败改为 **fail-fast**，不再静默回退至代理或补零；
  - `h2iso` 处理器在缺失库存/氚进料或出现 NaN 时严格校验抛错，零库存塔不编造默认停留时间；
  - 在线协同组件 modifier 经 OMC 读取或解析失败时输出显式 `WARNING`，不再静默退回 FMU 类默认值；
  - `tricys/analysis/dual_basis.py` 明确并修复解析衰变常数 `lambda_decay` 单位为 `1/h`；
- **容器底座升级**：All-in-One 镜像升级至 **DWSIM 9.0.5 + .NET 8 Runtime + pythonnet** 并瘦身优化；
- **三层 V&V 基准体系完整就绪**：独立伴随基准仓库升级为 `tricys_benchmarks`（覆盖 Layer 1 DEMO/CFEDR/ARC、Layer 2 四平台单次与工作流对标、Layer 3 三大多尺度协同专题，容器联调 38 项全通过）。

---

## 2.0.2 — 2026-11-18

修复 2.0.1 中的示例回归问题。

### 修复
- **示例 09（`09_cosim_online_step`）补齐审计模式**：补充 `patterns.inventory: ["*.I?1?"]`，匹配全部 14 个存量变量（100 h 本机验证：初始存量 `3000 g` → 末态 `2999.69 g`，质量误差 `−0.31 g`，`configured=true`）。

### 行为变更
- 审计器“启用但未配置 `patterns`”由报错降级为警告；**已配置 `patterns` 但匹配 0 个变量**仍保持严格报错。
- 修正库存绑定为空时的边界误判。

---

## 2.0.1 — 2026-11-16

基线：`v2.0.0`（2026-11-14）。无新增功能，包含 **3 项关键修复**与 **4 处行为收紧**。

### 关键修复
1. **多文件 Modelica 包（`package.mo`）兼容**：加载前将完整包目录暂存至与包名一致的隔离目录，解决 OMPython 4 分离 `package.mo` 导致的编译失败。
2. **在线质量审计初始基线校验**：初始存量出现 `NaN` / 无穷 / 负值、全部库存变量读取失败或模式零匹配时，初始化阶段直接抛出 `AuditorInitializationError`。
3. **作业失败严格传导至退出码**：批量扫描与协同仿真中任一作业失败即抛出 `JobExecutionError` 并返回非零退出码。

### 行为变更与适配指南

| 变更 | 影响 | 建议适配 |
| :--- | :--- | :--- |
| 任一作业失败 → 非零退出码 | 依赖“部分失败仍返回 0”的脚本/CI 会变红 | 检查退出码处理；需容忍部分失败时改为检查结果作业数 |
| 审计器拒绝不可信初始基线 | 漏配/错配变量模式会在启动阶段直接报错 | 核对 `task.auditor.patterns.inventory` 是否匹配实测变量 |
| V1 形状缺省时基告警 | 新增一条 `WARNING`，默认值仍为 `second` | 显式声明 `time_base` 即可消除告警 |
| `pyproject.toml` 协议声明修正 | 统一修正为 `Apache-2.0`，与 `LICENSE` 一致 | 无需动作 |

### 升级提示
- **1.0 时代按小时编写的模型**：务必显式设置 `time_base: "hour"`（V1 放 `simulation` 段，V2 放 `scenario` 段），否则将按秒换算导致时间跨度偏差 3600 倍；可用 `tricys model review <package.mo> <model>` 确认 `time_scale`。

---

## 2.0.0 — 2026-11-14

TRICYS V2.0 架构全面重构里程碑版本：

- 推出 **Schema 2.0 五大支柱 DSL**（`model` / `scenario` / `task` / `visualizer` / `plugins`）与 `tricys compile` 1:1 显式 DAG 编译，并保持 V1 JSON 100% 向后兼容；
- 引入三阶段微内核工作流（`Preprocess → SimulationEngine → Postprocess`）、Kahn DAG 拓扑排序、30 项物理语义总线与 AST 插件安全沙箱；
- 标准化三大跨尺度协同引擎（`offline_table` / `online_step` / `parameter_injection`）与双轨自持优化引擎（Track 1 `dual_basis` / Track 2 `nested_bisection`）；
- 推出 Agent 原生命令行协议（`model inspect/review`、`plugin scaffold/test`、`--diagnose` 四级自愈诊断屏障）与单容器全栈数字孪生底座。
