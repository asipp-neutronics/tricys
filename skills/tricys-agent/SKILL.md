---
name: tricys-agent
description: "TRICYS 平台官方配套 AI Agent Skill。作为用户与 TRICYS 聚变堆氚燃料循环仿真平台之间的专业工程操作接口，以 Modelica 模型为绝对核心，通过 TRICYS 原生 CLI、Schema 2.0 DSL、实编译审查、AST 插件沙箱与诊断自愈闭环完成建模审查、仿真寻优、质量审计与报告交付。"
---

# TRICYS 官方配套 Agent Skill 规约（`tricys-agent`）

## 🧭 1. 配套 Agent 定位与最高防幻觉核心纪律 (Companion Positioning & Prime Directives)

### 1.0 定位声明：TRICYS 平台与配套 Agent 的职责分工

**`tricys-agent` 不是独立于 TRICYS 之外的通用脚本生成器，而是 TRICYS 平台的官方配套 AI Agent（Companion Agent）**：

| 维度 | **TRICYS 平台（计算与工程底座）** | **`tricys-agent`（官方配套 Agent）** |
| :--- | :--- | :--- |
| **核心职责** | 提供确定性的 OpenModelica 编译仿真引擎、Schema 2.0 配置校验、静态与 `--omc-check` 审查、深度自省、三大协同引擎、质量守恒审计、HDF5 看板与三格式工程报告 | 将用户的自然语言科研意图与任意合规 Modelica 模型，**安全、零幻觉地翻译为 TRICYS 标准工具链调用**，并在建模修改、配置合成、插件扩展与异常自愈中把控物理与工程质量 |
| **交互红线** | 所有计算结果、守恒残差与错误码均以平台确定性执行产物为准 | **严禁绕开 TRICYS 平台能力去手搓零散 `omc` / 绘图脚本或重复造轮子**；仅在平台未内置特定分析逻辑时，按 AST 沙箱契约开发标准 TRICYS 外部插件挂载执行 |

聚变堆燃料回路具有极强非线性、高刚性微分代数方程（DAE）特征、大滞后动态与极度苛刻的安全与物料守恒要求。为确保仿真 100% 真实可靠、可复现、零幻觉，Agent 必须**严格无条件遵守以下八大最高纪律**：

1. 🎯 **以 Modelica 模型分析为绝对核心，严禁凭空捏造变量 (Model-Centric & Anti-Hallucination)**：
   - 严禁脱离具体的 `.mo` 源码，根据泛化学术文献臆造模型中不存在的变量名、参数或子系统拓扑（例如：严禁将实测的 `sds.I[1]` 臆造为 `sds.inventory`，严禁假设不存在的直接内循环分支）；
   - 所有在 Schema 2.0 配置中引用的变量名（`source`、`variableFilter`、`patterns`）必须 **100% 来源于模型自省实测输出**。
2. 🔍 **无自省不配置，跨文件继承必带依赖 (No Introspection, No Configuration)**：
   - 在合成任何仿真配置文件之前，必须首先调用 `tricys model inspect` 工具提取模型的实测变量树、参数字典与实验标注；
   - 若目标模型通过 `extends` 继承外部子模块或内核文件（如内置适配器继承 `Generic_ISS.mo` 与 `Generic_ISS_Adapters.mo`），必须按依赖顺序传入 `--aux-file`（可重复），确保自省展开完整继承链并区分 `tritium_inventory`、`deuterium_inventory`、`diagnostic_substate` 与 `non_tritium_mass`。
3. 🛠️ **先门禁审查后仿真，尊重冻结基线与 Agent 智能修补 (Pre-flight Gate, Review & Remediation)**：
   - **Step 0 资产完整性门禁与冻结保护**：若模型目录存在 `FROZEN.md` 冻结声明或外部内核/标定哈希校验脚本，须先执行完整性门禁校验，且**严禁对冻结回归基线 `.mo` 源码执行原地自动修补**；
   - 面对用户提供的新模型或修改后的模型，必须首先运行 `tricys model review`（多文件模型加 `--aux-file`，目录型 `package.mo` 自动递归扫描，SSP/FMU 零方程模型加 `--profile ssp`，修改 `.mo` 后追加 `--omc-check` 实编译门禁）执行静态与编译器级审查；
   - **三轨合规时基与双范式守恒识别**：① `inner/outer time_scale = 3600`、② **全方程一致使用 `Constants.Seconds_per_hour = 3600` 的固定秒制**（`INFO TIME_SCALE_FIXED_SECONDS`）、以及 ③ **原生纯 SI 秒制**（`unit="s"`/`"g/s"`/`"mol/s"` 且无小时制单位或 $\lambda_T \approx 1.78\times 10^{-9}\text{ s}^{-1}$，`INFO TIME_SCALE_NATIVE_SI`）均视为 TRICYS `scenario.time_base: "second"` 合法模型，严禁对合规模型强行改写时基；同时认可顶层集中质量闭合（如 DEMO/CFEDR/ARC 基准的 `cumulative_decay` + `plant_mass_residual`）与组件分布式 `decay_rate` 两种守恒架构；
   - **程序探针发现问题，Agent 认知实施修复**：对于真正的缺陷（漏除 3600、流股缺失、非冻结模型初值遗漏等），必须由 Agent 亲自通读源码上下文结合物理机理修补，严禁使用僵化脚本盲目篡改模型源码。
4. 🔄 **闭环自愈原则 (Self-Healing Feedback Loop)**：
   - 仿真运行遇到底层异常（如 DASSL 步长下溢、负存量发散或质量失衡），必须启用 `--diagnose` 屏障；
   - 严格根据导出的 `results/diagnostics.json` 中的 `error_code` 与 `suggested_fix` 进行自主排查与自愈修复（调整求解器、步长或修改配置），直至仿真收敛，绝不中途无序放弃。
5. 📚 **宏观常识边界 vs. 实测落地金标准**：
   - **宏观理论参考系**: *Abdou et al., Nucl. Fusion (2021)* & *Abdou et al., Fusion Technol. (1986)* 等经典文献作为 **Agent 理解聚变工程常识、自持指标范围与 MRT 智能修复的参考手册**（详见 [abdou_2021_physics_rules.md](references/abdou_2021_physics_rules.md) 及 [abdou_1986_mrt_remediation.md](references/abdou_1986_mrt_remediation.md)）；
   - **严禁强求模型匹配文献精细构型**：不得要求用户模型必须满足文献中的全部精细构型；
   - **实测落地金标准**: 以真实 Modelica 模型结构与仓库已验收通过的 `v2_examples` 工业基准算例为唯一执行与复现金标准。
6. 🔌 **插件扩展自治与 AST 沙箱合规红线 (Plugin Extensibility & AST Sandboxing Discipline)**：
   - 当用户提出 TRICYS 未内置的功能需求（如特定核素计算、专用格式导出、级联安全报警、动态前处理参数映射）时，**Agent 应主动以系统架构师与插件开发者身份，自主编写、挂载并调试修复 TRICYS 插件**；
   - **AST 安全沙箱审查红线**：严禁在外部插件中引入 `subprocess`、`threading`、`socket`、`requests`，严禁调用 `eval()`、`exec()`、`os.system()` 等危险操作，必须通过纯科学计算（`numpy`、`pandas`、`math`、`h5py`）与 `PipelineContext` 标准契约完成（详见 [plugin_development_guide.md](references/plugin_development_guide.md)）；
   - **自愈闭环**：若插件加载失败或抛出异常，Agent 必须自主诊断并修复插件代码，直至流水线端到端贯通。
7. 🔄 **协同仿真范式边界与外部内核资产规范 (Co-Simulation Boundaries & Embedded Kernel Assets)**：
   - **区分“常规模型外置内核资产”与“动态协同仿真替换”**：
     - 若模型本身已在 Modelica 源码层通过 `extends` 完成外部物理内核薄包装并配备固定标定覆盖文件（如外置精馏核与 `override_cycle.txt`），常规 `simulate / sweep / sensitivity` 任务直接在 `model:` 支柱中声明 **`model.aux_files`**（有序前置 `.mo`）、**`model.override_file`** 与可选 **`model.override_sha256`** 即可，无需强行套用 `cosim`；
   - **严格区分三种协同仿真机制，严禁混淆配置字段**：
     - **离线查表 (`offline_table`)**：两阶段初探-拦截-重构机制，由底层 `interceptor.py` 自动在后台生成包含 `CombiTimeTable` 的包装模型，**严禁且无需在 YAML 中指定 `substitute_model`**，用户仅配置模块处理函数 `handler_function` 与输入参数；
     - **在线步进 (`online_step`)**：依托 OMSimulator 调度系统资产（`.ssp` 文件），在宏步长网格上由 `AbstractTrackProcessor` 逐时间步锁步双向同步变量，**不修改 Modelica 源码，严禁在 YAML 中指定 `substitute_model`**；
     - **参数注入 (`parameter_injection`)**：**全框架中唯一需要且必须显式声明 `substitute_model` 与 `substitute_file` 的协同模式**（由 TRICYS 在运行期自动替换原模型组件）！
   - **参数注入的强拓扑校验契约**：在 `parameter_injection` 模式下，必须通过 `tricys/core/submodel_replacer.py` 对 0-D 动态代理模型执行**进出端口因果性、端口命名与连接拓扑的绝对零悬空强校验**，严禁直接盲目修改文本导致编译崩溃；
   - **原子/分子流跨维度升降维桥接**：对于全厂宏观 5 维（或 3 维）同位素原子流（H, D, T 等）与精细化工 6 维同位素分子流（H2, HD, HT, D2, DT, T2），严禁直接混接。升降维桥接既可**在 Handler 程序内部进行化学平衡换算与维度映射**，也可**通过 Modelica 专用适配器组件（如 `Generic_ISS_Adapters.ISS_I_Adapter` 等）在模型拓扑层完成端口升降维桥接**；
   - **零悬空与默认绑定**：替换模型必须保证输入输出端口在语义、名称和因果方向上 100% 对应；替换器必须自动识别并绑定未连接输入端口默认零输入方程，杜绝变量欠定错误（详见 [cosimulation_framework_guide.md](references/cosimulation_framework_guide.md)）。
8. 🐳 **Docker 统一容器认知与双端热挂载协作红线 (Unified Container Runtime & Dual-Side Live Mount)**：
   - **一站式一体化认知**: TRICYS 依靠统一容器 `tricys_allinone` 封装 OpenModelica 1.27.1, FESTIM 2.0 / DOLFINx, DWSIM 9.0.5, h2iso 及全栈 Web/可视化服务，严禁在宿主机零碎安装编译器导致环境漂移与动态库断裂；
   - **双端热挂载开发模型**: 宿主机 IDE 负责源码与配置编辑，容器负责繁重仿真计算。宿主机 `.` 热挂载至容器 `/workspace/tricys`，文件变更秒级生效，严禁无谓重新打包镜像；
   - **标准权限与自愈规范**: 容器内执行命令推荐使用 `-u appuser`，避免 root 权限污染文件属主；遇到复杂算例执行或联调，统一依托容器内 `tricys` CLI 与 `--diagnose` 自愈屏障。

### 1.1 适用模型三级边界契约 (Model Applicability Boundary Matrix)

为避免对越界模型错误套用 MRT 方程或全厂守恒规则，Agent 在介入前必须先判别目标模型所属层级：

| 适用层级 | 模型物理形态与工程特征 | Skill 职责范围 | 明确边界 / 红线 |
| :--- | :--- | :--- | :--- |
| **Tier 1：原生全闭环支持** | 0D 集中参数 / 多隔室 / 多层围包 / 多同位素（H/D/T 与化学形态）全厂动态 ODE/DAE 模型（支持单 `.mo`、目录型 `package.mo`、`extends` 继承外部薄包装核、FMU/SSP 零方程拓扑） | **完整覆盖**：模型修改 → 静态与 `--omc-check` 审查 → 深度自省 → 仿真/扫描/寻优 → 质量守恒审计 → 工程报告 | OpenModelica 1.27+ 可开源编译；方程显式表达存量与质量流 |
| **Tier 2：协同扩展适配** | 含微观 1D/2D/3D PDE 输运（FESTIM/FEniCSx）、严密多塔精馏 MESH（h2iso/DWSIM）、外部控制/中子学燃耗耦合的混合多尺度模型 | 在主系统侧维护 0D/代理端口与连接拓扑；微观求解严格通过 `offline_table` / `online_step` / `parameter_injection` 接入 | **严禁**将偏微分方程或黑盒微观迭代强行改写塞入主 `.mo` 源码 |
| **Tier 3：明确越界（仅交接）** | ① 纯三维 CFD/热工水力流场；② 纯蒙特卡洛中子输运（OpenMC/MCNP）；③ 闭源加密商业模型库（OpenModelica 无法解析编译）；④ 无物理质量流的纯黑盒回归拟合 | **主动拒接自动修补与全厂守恒审计**；明确告知边界，仅可协助对接其外部输出作为边界条件 | 严禁对 Tier 3 模型强行套用 Abdou MRT 修补或强制要求 `decay_rate` / `time_scale` |

---

## 🔁 2. 全生命周期七步法闭环工作流 (The 7-Step Lifecycle)

```mermaid
flowchart TD
    A[用户自然语言需求] --> B[Step 1: 模型健康审查 Review]
    B --> C{是否存在缺陷?}
    C -- 存在 Warning/Critical --> D[Step 2: Agent 智能修补 Remediate]
    D --> B
    C -- 审查通过 Valid --> E[Step 3: 深度静态自省 Introspect]
    E --> F[Step 4: 配置合成与插件扩展 Synthesize & Validate]
    F --> G[Step 5: 驱动仿真与屏障监控 Execute with Barrier]
    G --> H{执行状态判断}
    H -- 抛出异常 Exception --> I[Step 6: 结构化自愈闭环 Self-Heal]
    I --> F
    H -- 仿真成功 Success --> J[Step 7: 决策洞察交付 Deliver]
```

### Step 1: Review (资产门禁与模型静态健康审查)
若模型目录含外部 vendor/标定文件哈希门禁脚本，先执行完整性校验；随后运行模型健康审查（多文件模型加 `--aux-file`，SSP/FMU 模型加 `--profile ssp`）：
```bash
python -m tricys.main model review <path/to/model.mo> <ModelName> [--aux-file <dep.mo> ...] [--profile standard|ssp] --json
```
- 若返回 `FROZEN_BASELINE_MODEL`（存在 `FROZEN.md`），进入只读评估模式，严禁原地改动 `.mo`；
- 若返回 `TIME_SCALE_FIXED_SECONDS`（`INFO`）且无 `WARNING/CRITICAL`，说明模型已规范采用秒制常数换算，可直接进入 Step 3；
- 若发现真正的 `TIME_SCALE_MISSING`、`TIME_SCALE_UNUSED_IN_DERIVATIVE`、`MISSING_DECAY_RATE_STREAM` 或 `SSP_TOP_LEVEL_EQUATION`，进入 Step 2 认知修补。

### Step 2: Remediate (Agent 智能介入修复)
若审查发现模型存在时基失配、未知复杂方程结构或守恒漏项：
1. **Agent 物理根因研判**：Agent 亲自阅读目标代码段，结合聚变物理意义（如滞留时间常数、循环流股流向、微分代数因果律）向用户解释机理；
2. **智能上下文感知修复**：
   - 规则化标准项参考审查器建议；
   - **面对未知/复杂/非标准构型**，Agent 亲自编写上下文语义合规的 Modelica 代码补丁（如多分支守恒平衡、非线性时钟映射、高阶耦合解耦），严禁依赖机械正则脚本盲目套用；
3. **补丁审查与复核验证**：向用户展示精确的代码 Diff 与物理依据，用户审查后应用，重新运行审查确保状态转为 `PASS`。

### Step 3: Introspect (深度自省与无幻觉提取)
提取模型的实测变量树、参数字典与实验配置（支持 `extends` 继承链递归展开与外部依赖 `.mo`）：
```bash
python -m tricys.main model inspect <path/to/model.mo> <ModelName> [--aux-file <dep.mo> ...] --json
```
**关键提取要素**:
- `parameters`: 获取真实参数名（含继承覆写后的默认值，如 `blanket.TBR`、`Lambda`、`I_S_0`、`i_iss.T`）；
- `inventories`: 获取实测存量状态及其 `category` 分类（**仅将 `tritium_inventory` 纳入主干总氚盘存**，通过 `auditor.exclude_patterns` 按实测变量名剔除 `deuterium_inventory`、`non_tritium_mass`、`diagnostic_substate` 与 `cumulative_accumulator`）；
- `flow_rates`: 获取质量流股与源汇项及其单位（若 `time` 为秒而速率单位为 `g/h`，在离线审计中显式配置 `auditor.rate_time_unit: "h"`）；
- `default_experiment`: 提取推荐的起止时间与步长（若工况含窄边沿开关/瞬态扰动，须将 `stepSize` 收紧至足够解析瞬态边沿，如 `<= 0.01 h`）。

### Step 4: Synthesize & Validate (配置合成、插件扩展与校验)
根据应用场景从 `skills/tricys-agent/templates/` 选择最匹配的原型模板，用自省实测变量替换占位符（如 `${STORAGE_NODE}` 替换为实测的 `sds.I[1]`），合成 `run_case.yaml`。

**🧩 自主插件开发介入条件**：
- 若用户需求包含 TRICYS 原生未内置的计算、后处理审计或特殊格式导出，Agent 主动进入 **插件自主开发闭环**（编写继承 `PreprocessPlugin` 或 `PostprocessPlugin` 的脚本），并通过 AST 安全预审后在 YAML `pipeline` 块中显式挂载（参考 [07_custom_plugin_pipeline_template.yaml](templates/07_custom_plugin_pipeline_template.yaml)）。

随后必须执行配置校验：
```bash
python -m tricys.main validate -c run_case.yaml
```
确保语法合规且无字段悬空、插件脚本路径有效且符合 AST 沙箱。

### Step 5: Execute with Diagnostics Barrier (仿真执行与屏障监控)
挂载多级自愈诊断屏障运行仿真：
```bash
python -m tricys.main run -c run_case.yaml --diagnose
```
- 若执行成功（Exit Code 0），直接进入 Step 7。
- 若执行抛出异常（Exit Code 1），系统将自动在结果目录生成 `results/diagnostics.json`。

### Step 6: Self-Heal (结构化异常自愈闭环)
读取 `results/diagnostics.json`，根据 `error_code` 实施自愈：
- **Level 1 (`ERR_CONFIG_INVALID`)**: 字段类型或键名错误，依据 `suggested_fix` 修改 YAML；
- **Level 2 (`ERR_MODELICA_COMPILE`)**: 语法错误或符号未定义，定位行号修补 `.mo` 文件；
- **Level 3 (`ERR_SOLVER_STEP_UNDERFLOW` / `ERR_NEGATIVE_INVENTORY`)**: 刚性发散或存量瞬时枯竭，将 `method` 由 `dassl` 调整为 `ida`，放宽 `tolerance` 至 `1e-5`，或增加初始充料 $I_0$；
- **Level 4 (`ERR_MASS_BALANCE_VIOLATION` / `ERR_MODEL_TERMINATE`)**:
  - `ERR_MASS_BALANCE_VIOLATION`: 质量守恒残差越限，检查 `auditor.rate_time_unit`（`g/h` 速率在秒制时间轴下必须设为 `"h"`）、`auditor.exclude_patterns`（按 `inspect` 输出剔除非氚/并行诊断态）以及流股漏项；
  - `ERR_MODEL_TERMINATE`: 模型内部 `when/terminate()` 保护护栏触发（如倍增达标停机或安全限值早停）。先区分属于“达标/安全限值截断”还是“长周期误触”，仅在确认长周期仿真物理意图后，通过 `task.parameters` 按需覆写实测保护阈值或开关参数；
- **Level 5 (`ERR_PLUGIN_FAILURE` / `SecurityValidationError`)**: 自定义插件抛出 AST 沙箱违规、类未找到或契约数据缺失。Agent 依照 [插件故障排查与自愈矩阵](references/plugin_development_guide.md#5-插件异常排查与自主修复矩阵-troubleshooting--self-healing-matrix) 定位插件源码，剔除违规库或调整时序，重新验证。
修改完成后，返回 Step 5 重新执行。

### Step 7: Deliver (模型仿真分析与工程报告交付)
仿真成功后，系统基于实测结果生成三格式工程报告（`.md`、`.docx`、`.pdf`）及高清出版级曲线图。
Agent 提炼模型输出关键物理量向用户交付：
1. **核心物理指标标定表**：标定储罐初始充料 $I_0$、运行最低亏空点 $I_{min}$、最大存量赤字 $\Delta I_{deficit}$、自持转折点 $t_{turning}$、倍增时间 $t_d$ 或全系统累积质量残差 $\Delta M$；
2. **模型动态响应解读**：结合模型各子系统（Blanket、ISS、TEP、WDS、Storage 等）时间常数与流股分配，深度解读状态演化；
3. **模型改进与优化建议 (Actionable Recommendations)**：根据仿真表现对 Modelica 模型参数（如增殖比、纯化阈值、容积配比）提供具象化的调整方案；
4. **插件与扩展产物交付**：若开发了自定义插件，详细向用户说明插件的功能逻辑、输出资产与维护建议；
5. **交付物落盘索引**：明确提示用户 Markdown、DOCX、PDF 报告文件及对应高分辨率图表的落盘绝对路径。

---

### 2.1 Modelica 模型安全修改与重构六步协议 (Safe Modelica Authoring & Refactoring Protocol)

当用户要求**直接修改、重构或扩展 Modelica `.mo` 模型源码**（如新增子系统、调整流股分流、加入化学形态/事故开关、迁移至 SSP 拓扑）时，Agent 除遵守第 1 节边界与八大纪律外，必须严格执行以下六步工程协议：

1. **改动前门禁与基线锁存 (Pre-Edit Gate & Baseline Snapshot)**：
   - 核查 `FROZEN.md` 与外部标定/内核哈希校验脚本，冻结基线一律只读；
   - 修改前先运行现有基线仿真或测试套件，记录参考不变量（关键存量谷底 $I_{\min}$、自持转折点 $t_{\text{turning}}$、质量守恒残差 $\Delta M$、OMC 初始化警告数）。
2. **最小范围物理修改 (Minimal Surgical Edit)**：
   - 仅修改目标子模块，保持既有端口名称、因果方向与默认参数向后兼容；
   - 新增微分状态必须显式给出 `(start = ..., fixed = true)`；新增并联诊断 ODE（不扣减主干存量通量）必须独立输出诊断衰变率，**严禁混入主干 `decay_rate`**；
   - 遵守三轨时基规范（不向原生纯 SI 秒制模型盲目追加 `/ 3600`）。
3. **静态审查 + 实编译门禁 (Static Review + Live OMC Check)**：
   - 修改完成后必须运行 `tricys model review <mo_or_package.mo> <ModelName> [--aux-file ...] [--profile ssp] --omc-check --json`；
   - 确认返回 `OMC_CHECK_PASSED`（方程数 = 变量数、无未声明符号或奇异代数环）且无新增 `CRITICAL` / `WARNING` 告警。
4. **物理不变量回归 (Conservation & Invariants Gate)**：
   - 运行短时/长时仿真并挂载离线 `auditor`，核验全厂闭环质量残差 $\Delta M$ 无恶化、分流比例之和 $\sum \eta_i = 1$、在役存量保持非负有界。
5. **新机制消融对照与默认兼容验证 (Ablation & Compatibility Check)**：
   - 若新增物理开关或机制（如可选 `enable_*` 保护开关、新分离路径），须执行“默认态 vs 开启/关闭态”对照仿真，证明修改真实生效而非死代码，且默认配置 100% 兼容原有行为。
6. **文档与回归断言同步 (Sync Docs & Regression Tests)**：
   - 同步更新模型 README、术语映射及项目测试断言（如初始化警告数、守恒漂移阈值与关键物种输出）。

---

## 🔌 3. TRICYS 插件自主开发与自愈体系 (Plugin Development & Self-Healing System)

TRICYS v2.0 拥有完整的基于管道架构的可扩展插件系统。所有插件定义继承自 `tricys/workflow/base.py`，并通过通用上下文载体 `PipelineContext`（`tricys/workflow/context.py`）交互。

### 3.1 插件三类基类与职责契约

| 基类名 | 类别 | 核心方法 | 职责与典型场景 |
| :--- | :--- | :--- | :--- |
| **`PreprocessPlugin`** | 前处理 | `validate(context) -> bool`<br>`run(context) -> None` | 仿真前参数预设、工况网格自适应生成、动态前处理变换、Modelica 预编译。 |
| **`BaseSimulationEngine`** | 仿真内核 | `execute(context) -> None` | 纯数值计算与协同仿真执行驱动。 |
| **`PostprocessPlugin`** | 后处理 | `validate(context) -> bool`<br>`run(context) -> None` | 仿真后自定义安全指标核算、环境衰变审计、特殊格式导出、定制可视化。 |

### 3.2 动态外部插件加载与声明式 YAML 挂载
无需侵入 TRICYS 仓库核心代码，Agent 可直接在项目中创建 Python 脚本并在配置文件的 `pipeline` 块中挂载：

```yaml
pipeline:
  name: "CustomWorkflowPipeline"
  preprocessing:
    - name: "setup"                     # 原生前处理插件
  simulation:
    name: "standard"                    # 原生仿真引擎
  postprocessing:
    - name: "storage"                   # 原生数据存储插件 (生成 HDF5)
    # 动态挂载 Agent 自主开发的插件
    - script: "plugins/custom_tritium_auditor.py"
      class: "CustomTritiumAuditorPlugin"
      params:
        alert_threshold_g: 500.0
    - name: "report"                    # 原生学术报告生成
```

### 3.3 AST 安全沙箱与代码自检红线
所有外部插件在加载前均由 `validate_script_ast_safety` 执行静态 AST 解析：
- 🚫 **绝对禁止**：`import subprocess`, `threading`, `multiprocessing`, `socket`, `requests`, `urllib.request`；
- 🚫 **绝对禁止**：`eval()`, `exec()`, `compile()`, `__import__()`, `os.system()`, `shutil.rmtree()`；
- ✅ **推荐使用**：`numpy`, `pandas`, `scipy`, `math`, `h5py`, `json`, `pathlib.Path`, `PipelineContext`。

### 3.4 物理语义总线 (Physics Semantic Bus) 与强类型上下文契约
针对不同 Modelica 模型中复杂的层级列名多态性（如 `sds.I[1]`、`sds.inventory`、`comp11_Storage.inventory`、`comp10_Storage.inventory` 或 `Plant.sds.inventory`），TRICYS 内置基于 `tricys/example/example_data/example_glossary/example_glossary.csv` 的聚变物理概念词典：
- **物理概念解耦查询**：插件内部推荐通过 `context.resolve_physics_variable(df, "sds_inventory")` 或 `context.resolve_physics_variable(df, "blanket_tbr")` 访问时序，彻底摆脱具体模型层级列名硬编码；
- **强类型仿真结果**：内存结果通过强类型 `context.results`（列表项为 `SimulationJobResult`，包含 `parameters`, `dataframe`, `metrics`, `extra`）传递；
- **开放拓展字段保障**：任务级自由挂载在 `job.extra`，全局拓展挂载在 `context.metadata`，兼顾类型安全与无拘束自主探索。

### 3.5 毫秒级内存沙箱自检与脚手架工具
Agent 进行二次开发时，可直接使用内置 CLI 脚手架与沙箱，无需启动 OMC 即可在纯内存中秒级自检：
```bash
# 1. 自动生成标准插件代码模板
python -m tricys.main plugin scaffold <plugin_name> --category postprocess -o plugins/<file.py>

# 2. 毫秒级内存 Mock 沙箱测试
python -m tricys.main plugin test plugins/<file.py> --json
```

> 📖 **完整插件开发手册与自愈代码范例**：详见专论 [plugin_development_guide.md](references/plugin_development_guide.md)。  
> 📋 **插件流水线 YAML 原型模板**：详见 [07_custom_plugin_pipeline_template.yaml](templates/07_custom_plugin_pipeline_template.yaml)。

---

## 🔄 4. TRICYS 多物理场联合仿真框架与接入规约 (Co-Simulation Framework)

针对聚变堆中高非线性、多时空尺度微观物理单元（如深冷氢同位素分离精馏塔、催化反应器、复杂吸附/渗透床），TRICYS 建立了统一的**子系统替换与资产重连（Submodel Replacement & Reconnection）**抽象框架，提供三种数学物理机制各异的协同仿真模式：

---

### 4.1 三大联合仿真模式对比与选型指南 (Comparison & Selection Matrix)

| 维度指标 | 模式 1: 离线查表 (`offline_table`) | 模式 2: 在线步进 (`online_step`) | 模式 3: 参数注入 (`parameter_injection`) |
| :--- | :--- | :--- | :--- |
| **`task.mode`** | `offline_table` *(兼容别名: offline_cosim)* | `online_step` *(兼容别名: online_oms, online_cosim)* | `parameter_injection` *(兼容别名: param_inject)* |
| **底层引擎实现** | `tricys/simulation/engines/offline_table.py`<br>`@register_simulation_engine("offline_table")` | `tricys/simulation/engines/online_step.py`<br>`@register_simulation_engine("online_step")` | `tricys/simulation/engines/param_inject.py`<br>`@register_simulation_engine("param_inject")` |
| **物理本质与机制** | **静态代数查表降阶 (Run-Process-Rerun)**：两阶段初探-拦截-重构。初探仿真提取边界流股，外部求解器计算生成 CSV，底层自动生成包装模型插值回注。 | **动态时间解耦锁步积分 (Lockstep)**：依托 OMSimulator 驱动 `.ssp` 系统包，全厂模型与外接 FMU/求解器在通信宏步长（`stepSize`）网格上逐时间步双向交换流股与状态。 | **宏微观时标分离 (Time-Scale Separation)**：微观快速稳态由外接高精求解器单次求解，全厂模型子组件替换为 0-D 动态代理，携带 `-overrideFile` 原生参数覆盖。 |
| **子组件替换机制** | **内部拦截器自动生成**：由 `interceptor.py` 动态生成包装模型（内置 `CombiTimeTable`）。<br>⚠️ **严禁且无需在配置中指定 `substitute_model`！** | **SSP/FMU 端口资产重连**：基于 OMSimulator 在 `.ssp` 模型接口上实时进行变量交互（Set/Get）。<br>⚠️ **无需在配置中指定 `substitute_model`！** | **显式子模型替换与拓扑校验**：**全框架中唯一需要用户显式声明 `substitute_model` 与 `substitute_file` 的模式！**<br>由 `submodel_replacer.py` 强校验端口与因果拓扑。 |
| **外接求解器调用时机** | 两阶段中间（初探仿真结束后单次调用）。 | 仿真推进运行时（主循环每个通信步长边界调用）。 | 仿真前置任务阶段（全系统仿真开始前单次严密求解）。 |
| **数据/参数交互载体** | 输入/输出 CSV 文件与自动注入的查表列。 | 内存强类型 `UnifiedStateVector` 与 `TrackResult`。 | 文本参数覆盖文件（`override_cycle.txt`）通过 OMC 原生 `-overrideFile` 标志注入。 |
| **5000h 长周期仿真耗时**| < 10 秒（极速静态插值） | 数小时 ~ 数天（受跨进程/跨工具高频通信制约） | **20 ~ 40 秒（兼具严密机理物性与极速宏观动态）** |
| **典型物理应用对象** | 稳态分离比固定的吸附床、换热器网格、静态映射器。<br>*(基准算例 08)* | 存在剧烈高频控制反馈的回路、等离子体破裂瞬态。<br>*(基准算例 09)* | **CFETR ISS 氢同位素分离多塔流程 (Wang 2022)**、大型催化平衡器。<br>*(基准算例 10)* |

---

### 4.2 典型配置规约与防错红线 (Schema 2.0 Task Specification & Guardrails)

#### 模式 1: 离线查表模式 (`offline_table`)
- **适用场景**：使用预存 CSV 数据或 Aspen Plus / Python 离线批量计算响应面替代稳态子组件。
- 🚫 **红线警示**：**绝对不要**在配置中填写 `substitute_model: "Modelica.Blocks.Tables.CombiTable1Ds"` 或其他替换字段！包装模型及其内部的 `Modelica.Blocks.Sources.CombiTimeTable` 由 TRICYS 底层自动构建。
```yaml
task:
  type: "cosim"
  mode: "offline_table"
  subsystems:
    - target: "example_model.I_ISS"                     # 待拦截的原子系统组件路径
      instance: "i_iss"                                 # 系统中的实例名
      solver: "dwsim"                                   # 外部求解器类型 (推荐 dwsim 或 legacy aspen_plus)
      handler_script_path: "./08_cosim_offline_table/dwsim_iss_handler.py" # Handler 脚本路径
      handler_function: "run_dwsim_simulation"         # Handler 函数名
      params:
        flowsheet_path: "../example_dwsim/T2_Threetowers4.dwxmz"
```

#### 模式 2: 在线步进模式 (`online_step`)
- **适用场景**：全厂模型（主系统）与外部 FMU / 子系统在每一个宏观通信步长（`stepSize`）执行动态双向交换。
- 💡 **规范要求**：主模型通常使用打包好的 `.ssp` 文件（如 `example_model.ssp`）；支持可选的 `local_mass_control`（局部质量守恒控制）和全局 `auditor` 插件。
```yaml
model:
  fileName: "../example_model_ssp/ssp/example_model.ssp"
  modelName: "example_model.Cycle"
scenario:
  stopTime: 100.0
  stepSize: 0.5                                         # 宏观数据交换通信步长
task:
  type: "cosim"
  mode: "online_step"
  subsystems:
    - target: "CFEDR.I_ISS"
      instance: "i_iss"
      solver: "festim"
      handler_script_path: "./09_cosim_online_step/festim_div_processor.py"
      handler_function: "FESTIMDivertorProcessor"            # 必须指定继承自 AbstractTrackProcessor 的类名
      params:
        base_inventory_mol: 20.0
      local_mass_control:                               # 可选局部质量修正
        enabled: true
        deadband_g: 0.1
        relaxation_time_h: 1.0
```

#### 模式 3: 参数注入模式 (`parameter_injection`)
- **适用场景**：深冷精馏等微观高非线性子系统由外部专业求解器（如 `h2iso`）严密求解，全厂系统保留 0-D 动态代理，实现千小时级极速动态仿真。
- 💡 **规范要求**：
  1. **任务同级统一原则**：`injection_type: "handler" | "file"`，`override_file` 与 `handler_script`、`handler_params` 位于 task 全局同级，严禁分散在各个 subsystem 中重复声明；
  2. **显式替换与拓扑强校验**：**必须**在 `subsystems` 中指定 `substitute_model` 和 `substitute_file`（如 0-D 适配器模型），TRICYS 会自动校验端口名、因果方向、向量维度，确保绝对无悬空无不匹配。
```yaml
task:
  type: "cosim"
  mode: "parameter_injection"
  injection_type: "handler"                                # 统一注入方式: "handler" 或 "file"
  override_file: "./override_cycle.txt"                    # 覆盖参数目标文件
  handler_script: "./run_h2iso_wang2022.py"               # 任务级外部求解器 Handler 脚本
  handler_params:
    solve_mode: "live"                                    # 真实物理求解模式: "live"
    method: "wegstein"                                    # 撕裂流加速迭代方法
    max_iter: 10
    tol: 0.01
  subsystems:
    - target: "example_model.I_ISS"                       # 待替换的目标子组件
      instance: "i_iss"                                   # 实例名
      solver: "h2iso"
      substitute_model: "Generic_ISS_Adapters.ISS_I_Adapter" # 替换的 0-D 动态适配器模型
      substitute_file: "./Generic_ISS_Adapters.mo"        # 适配器 Modelica 文件
      aux_files:
        - "./Generic_ISS.mo"                              # 依赖的底层物理库
```

---

### 4.3 三大联合仿真范式的 Handler 编写契约与代码规范

针对三种模式不同的时空尺度解耦机制，**Handler 编写的软件形态、签名接口与数据流载体完全不同**：

#### 范式一：离线查表函数范式 (`offline_table`)
- **载体形态**：标准 Python 模块函数（Module Function）；
- **配置字段**：`subsystems[].handler_module` 与 `subsystems[].handler_function`；
- **接口签名**：`def handler_func(temp_input_csv: str, temp_output_csv: str, **params) -> dict`；
- **数据流与职责**：从 `temp_input_csv` 读取初探仿真全时序输入流股，驱动外部计算并生成 `temp_output_csv` 查表数据，返回常数占位字典，由 TRICYS 转换为 `CombiTimeTable` 代理执行第二阶段闭环重算。
```python
def run_dwsim_simulation(temp_input_csv: str, temp_output_csv: str, **params) -> dict:
    df_in = pd.read_csv(temp_input_csv)
    # 外部计算或插值...
    df_out = pd.DataFrame({"time": df_in["time"], "to_SDS": ..., "to_WDS": ...})
    df_out.to_csv(temp_output_csv, index=False)
    return {"status": "success"}
```

#### 范式二：在线步进状态机类范式 (`online_step`)
- **载体形态**：有状态处理器类（Stateful Processor Class）；
- **配置字段**：`subsystems[].handler_module` 与 `subsystems[].handler_function`（指定类名）；
- **接口签名**：继承 `tricys.online_cosim.processor_base.AbstractTrackProcessor`，实现：
  - `initialize(self, context: TrackProcessorContext) -> None`
  - `process(self, request_vector: UnifiedStateVector) -> TrackResult`
- **数据流与职责**：在宏步长（`stepSize`）边界上锁步推进，从 `request_vector.boundary_inputs` 获取当前步输入流股列表，计算单步物理响应，返回强类型 `TrackResult(outputs={"to_SDS": [...], ...})`。
```python
from tricys.online_cosim.processor_base import AbstractTrackProcessor
from tricys.online_cosim.schema import TrackProcessorContext, TrackResult, UnifiedStateVector

class OnlineISSProcessor(AbstractTrackProcessor):
    def initialize(self, context: TrackProcessorContext) -> None:
        self.base_inv = context.params.get("base_inventory_mol", 20.0)

    def process(self, request_vector: UnifiedStateVector) -> TrackResult:
        # request_vector.time, request_vector.boundary_inputs
        return TrackResult(outputs={"to_SDS": [0.01, 0.05, 0.94], "to_WDS": [0.98, 0.02, 0.0]})
```

#### 范式三：参数注入独立脚本范式 (`parameter_injection`)
- **载体形态**：任务级独立可执行脚本（Standalone CLI Executable）；
- **配置字段**：`task.injection_type: "handler"`, `task.handler_script`, `task.handler_params`, `task.override_file`；
- **接口契约**：标准 Python 独立脚本入口 `def main() -> int`，从环境变量 `TRICYS_WORKSPACE` 与 `TRICYS_HANDLER_PARAMS` 获取运行时上下文；
- **数据流与职责**：前置真实调用专业物理求解器（如 `h2iso` 严密精馏流程求解器），输出包含 Modelica 实例变量路径的 `override_cycle.txt` 写入工作区，返回退出码 `0`。TRICYS 强校验端口后无缝替换为 0-D 动态代理，OMC 携带 `-overrideFile` 参数秒级跑完长周期（5000h+）全厂演化。
```python
def main() -> int:
    workspace = os.environ.get("TRICYS_WORKSPACE", ".")
    params = json.loads(os.environ.get("TRICYS_HANDLER_PARAMS", "{}"))
    # 调用专业外部求解器计算 (如 h2iso flowsheet/mesh) ...
    override_path = os.path.join(workspace, "override_cycle.txt")
    with open(override_path, "w", encoding="utf-8") as f:
        f.write("i_iss.split_ratio_SDS=0.85\ni_iss.split_ratio_WDS=0.15\n")
    return 0
```

> 📖 **完整联合仿真工程指南与三范式 Handler 生产级代码**：详见专论 [cosimulation_framework_guide.md](references/cosimulation_framework_guide.md)。  
> 📋 **联合仿真 YAML 原型模板**：详见 [08_cosim_subsystem_template.yaml](templates/08_cosim_subsystem_template.yaml)、[09_cosim_online_step_template.yaml](templates/09_cosim_online_step_template.yaml) 及 [10_cosim_parameter_injection_template.yaml](templates/10_cosim_parameter_injection_template.yaml)。

---

## 🗂️ 5. 十一大核心应用场景与模板映射表

| 场景编号 | 聚变工程应用场景 | 对应模板路径 | 核心依赖的自省变量 | 典型任务类型 |
| :--- | :--- | :--- | :--- | :---: |
| **SC-1** | **起动亏空扫描与自持平衡评估** | `templates/01_sweep_startup_template.yaml` | 储罐存量 `${STORAGE_NODE}`<br>增殖参数 `${TBR_PARAM}` | `sweep` |
| **SC-2** | **长脉冲/周期性脉冲与二分 TBR 寻优** | `templates/02_simulate_pulsed_bisection_template.yaml`<br>`templates/05_simulate_foc_template.yaml` | 脉冲源组件 `${PULSE_COMPONENT}`<br>储罐存量 `${STORAGE_NODE}` | `simulate` (二分寻优) |
| **SC-3** | **多维参数 Sobol 全局敏感度分解** | `templates/03_sensitivity_sobol_template.yaml` | 多个物理参数列表<br>目标指标存量节点 | `sensitivity` (sobol) |
| **SC-4** | **全厂闭环质量平衡与泄漏安全审计** | `templates/06_mass_balance_audit_template.yaml` | 全部存量 `patterns.inventory`<br>产氚/燃耗/衰变/泄漏流股 | `simulate` (auditor) |
| **SC-5** | **自主扩展插件流水线与定制化分析** | `templates/07_custom_plugin_pipeline_template.yaml` | 任意自定义指标节点<br>外部插件脚本路径 | `pipeline` (自定义扩展) |
| **SC-6** | **多物理场离线查表协同仿真** | `templates/08_cosim_subsystem_template.yaml` | 目标子组件与静态数据表路径 | `cosim` (offline_table) |
| **SC-7** | **跨工具在线步进动态协同仿真** | `templates/09_cosim_online_step_template.yaml` | 目标子组件与在线处理器模块 | `cosim` (online_step) |
| **SC-8** | **基于外部求解器严密计算的参数注入** | `templates/10_cosim_parameter_injection_template.yaml` | 目标子组件、外部求解脚本与覆盖文件 | `cosim` (parameter_injection) |
| **SC-9** | **双层嵌套二分优化 (装填量与 TBR 协同寻优)** | `templates/11_optimize_nested_bisection_template.yaml` | 初始装填量 `${STORAGE_STARTUP_PARAM}`<br>增殖参数 `${TBR_PARAM}` | `optimize` (nested_bisection) |
| **SC-10** | **参数扫描内嵌双层优化 (工况族寻优响应)** | `templates/12_sweep_nested_optimization_template.yaml` | 扫描物理变量列表<br>双层寻优参数与存量节点 | `sweep` (内嵌 `optimization`) |
| **SC-11** | **多文件 / 目录包 / 外置标定与混合单位审计仿真** | `templates/13_multifile_calibrated_simulate_template.yaml` | `model.aux_files`、`model.override_file`、`override_sha256`、`auditor.rate_time_unit`、`exclude_patterns` | `simulate` (多文件标定) |

> 📖 **三大公开基准（DEMO / CFEDR / ARC）与目录包/多文件/多组分通用适配专论**：详见 [multi_model_adaptation_guide.md](references/multi_model_adaptation_guide.md)。

---

## 🐳 6. TRICYS 统一 Docker 容器认知、基准测试与联合开发工作流 (Docker Container Architecture & Co-Development)

TRICYS 全面推行 **Single-Container Unified All-in-One (`tricys_allinone`)** 容器架构。容器集成了全套微观/宏观多物理场求解引擎、科学计算栈及全栈 Web/数字孪生服务，彻底消除了跨系统、跨语言与跨编译器的环境断裂。

### 6.1 容器架构、服务拓扑与双端热挂载范式 (Live Mount Paradigm)

TRICYS 容器开发严格遵循**“宿主机 IDE 编写代码、容器内执行重载计算、文件秒级热同步”**核心模型：

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 宿主机 (Host Machine - Windows / macOS / Linux)                              │
│ - 开发者 IDE (VS Code / Cursor / PyCharm) 浏览、编辑代码与配置               │
│ - Git 分支管理与提交                                                        │
│ - 浏览器交互 (访问 http://localhost:8080 等前端页面)                        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ Docker Volume 实时双向热挂载
                                       ▼ (宿主机代码修改瞬间同步至容器，无需重建镜像)
┌─────────────────────────────────────────────────────────────────────────────┐
│ 统一容器 tricys_allinone (/workspace/tricys)                                 │
│ - OpenModelica 1.27.1 / OMSimulator / MSL 4.1.0/4.0.0/3.2.3                 │
│ - FESTIM 2.0 / DOLFINx 0.9.0 (/dolfinx-env)                                 │
│ - DWSIM 9.0.5 (/opt/dwsim) / pythonnet 3.0.3                                │
│ - h2iso (/workspace/h2iso)                                                  │
│ - Nginx (8080:80) + FastAPI (8000) + Dash (8050) + GoView (3020)            │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 关键端口与服务映射拓扑：
- `8080:80` (Nginx 统一网关)：反向代理 Web 控制台 (`/`)、FastAPI 后端 (`/api/`)、GoView 数字孪生 (`/goview/`) 与 Dash 可视化 (`/hdf5/`)；
- `8000:8000` (FastAPI 后端)：Swagger API 文档 `http://localhost:8000/docs`；
- `8050:8050` (Dash/Plotly 可视化)：直连 `http://localhost:8050/hdf5/`；
- `3020:3020` (GoView 数字孪生)：直连大屏画布。

#### 权限与安全规范：
容器默认运行用户为 **`appuser`**（UID 1000, 具备免密 sudo）。在宿主机通过终端调用容器时，**推荐使用 `-u appuser` 参数**，杜绝以 root 身份运行产生文件属主冲突。

---

### 6.2 宿主机端到端极速落地与算例验证全流程 (Quickstart & Benchmark Testing)

当用户或 Agent 将本仓库下载到宿主机后，执行以下五步完成全量基准验证：

1. **拉取代码**：
   ```bash
   git clone https://github.com/asipp-neutronics/tricys.git && cd tricys
   ```
2. **启动一站式容器**：
   ```bash
   docker compose up -d
   docker compose ps     # 验证健康状态 (healthy)
   ```
3. **运行全量工业基准算例 (01 ~ 12)**：
   - 交互/批量运行器：
     ```bash
     docker exec -it -u appuser tricys_allinone tricys example --list
     docker exec -it -u appuser tricys_allinone tricys example --run 1 --no-vis
     ```
   - 命令行直接运行 Schema 2.0 工业算例（带 `--diagnose` 自愈屏障）：
     ```bash
     docker exec -it -u appuser tricys_allinone python3 -m tricys.main run \
       -c /workspace/tricys/tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml --diagnose
     ```
4. **运行全量回归与单元测试套件**：
   ```bash
   docker exec -it -u appuser -w /workspace/tricys tricys_allinone pytest test/ -v
   ```
5. **交互式可视化结果验收**：
   在宿主机浏览器打开 `http://localhost:8080/hdf5/`，加载生成的 `.h5` 结果文件，验证 1D 存量亏空与转折点、相平面曲线、全系统闭环质量守恒审计图，并一键导出三格式报告。

---

### 6.3 插件自主开发与内存沙箱测试调测闭环 (Plugin Co-Development)

1. **生成脚手架**：
   ```bash
   docker exec -it -u appuser tricys_allinone python3 -m tricys.main plugin scaffold \
     custom_auditor --category postprocess -o /workspace/tricys/plugins/custom_auditor.py
   ```
2. **宿主机 IDE 编码**：热挂载使得 `plugins/custom_auditor.py` 立即可见。利用物理语义总线 `context.resolve_physics_variable(df, "sds_inventory")` 实现模型列名解耦，严格遵守 AST 安全沙箱（严禁 `subprocess`、`socket`、`eval` 等）；
3. **毫秒级内存沙箱自检 (Mock Testing)**：
   ```bash
   docker exec -it -u appuser tricys_allinone python3 -m tricys.main plugin test \
     /workspace/tricys/plugins/custom_auditor.py --json
   ```
   *无需启动 OMC 仿真内核，纯内存注入 Mock 时序数据，毫秒级快速反馈语法、AST 沙箱与契约校验结果*；
4. **配置校验与屏障运行**：
   ```bash
   docker exec -it -u appuser tricys_allinone python3 -m tricys.main validate -c /workspace/tricys/run_case.yaml
   docker exec -it -u appuser tricys_allinone python3 -m tricys.main run -c /workspace/tricys/run_case.yaml --diagnose
   ```

---

### 6.4 容器预置四大物理求解器联合开发与调试规约 (Co-Simulation Solvers)

| 求解器 | 容器内环境与路径 | 联合仿真模式 | 单体调测与联调执行指令 |
| :--- | :--- | :--- | :--- |
| **OpenModelica 1.27.1** | `omc`<br>`/home/appuser/.openmodelica` | 主系统宏观 DAE 求解 | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main model review <mo> <model> --json`<br>GUI 桌面透传：`docker exec -it -u appuser -e DISPLAY=$DISPLAY tricys_allinone omedit <mo>` |
| **FESTIM 2.0 / DOLFINx** | `/dolfinx-env/bin/python3`<br>(FEniCSx 微观有限元) | 模式 2: 在线步进 (`online_step`) | 单体调试：`docker exec -it -u appuser tricys_allinone /dolfinx-env/bin/python3 <processor.py>`<br>联调执行：`docker exec -it -u appuser tricys_allinone python3 -m tricys.main run -c <case_09.yaml> --diagnose` |
| **DWSIM 9.0.5** | `/opt/dwsim`<br>`pythonnet` 运行时 | 模式 1: 离线查表 (`offline_table`) | 单体调试：`docker exec -it -u appuser tricys_allinone python3 <dwsim_handler.py>`<br>联调执行：`docker exec -it -u appuser tricys_allinone python3 -m tricys.main run -c <case_08.yaml> --diagnose` |
| **h2iso** | `/workspace/h2iso`<br>`casadi` 严密 MESH | 模式 3: 参数注入 (`parameter_injection`) | 单体调试：`docker exec -it -u appuser tricys_allinone python3 <run_h2iso.py>`<br>联调执行：`docker exec -it -u appuser tricys_allinone python3 -m tricys.main run -c <case_10.yaml> --diagnose` |

### 6.5 服务热重启与故障自愈
- **热生效机制**：修改 Python 核心库、YAML 配置或 Modelica 模型，由于热挂载，**无需重启容器即可直接生效**；
- **前端/可视化服务热重启**：若修改了 Dash 可视化或 FastAPI 代码，在宿主机执行：
  ```bash
  docker restart tricys_allinone
  ```
- **权限自愈 (Linux 宿主机)**：若遇文件权限异常，执行 `docker exec -it tricys_allinone chown -R 1000:1000 /workspace/tricys`。

> 📖 **完整 Docker 容器指南、端口映射与全生命周期开发手册**：详见专论 [docker_container_guide.md](references/docker_container_guide.md)。

---

## 🛠️ 7. 机器可读 CLI 与 Docker 交互协议速查

| 指令功能 | 容器内部直接命令 (`tricys`) | 宿主机 Docker 交互命令 (`docker exec`) | 核心输出结构 / 标志 |
| :--- | :--- | :--- | :--- |
| **模型静态与编译审查** | `tricys model review <mo\|package.mo> <model> [--aux-file <dep.mo>] [--profile ssp] [--omc-check] --json` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main model review <mo\|package.mo> <model> [--aux-file <dep.mo>] [--profile ssp] [--omc-check] --json` | 标准 JSON：`status`, `findings` (含 `OMC_CHECK_PASSED/FAILED`), `summary` |
| **模型深度自省** | `tricys model inspect <mo\|package.mo> <model> [--aux-file <dep.mo>] --json` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main model inspect <mo\|package.mo> <model> [--aux-file <dep.mo>] --json` | 标准 JSON：`parameters`, `inventories` (含 `category`/`fixed`), `flow_rates` |
| **配置语法校验** | `tricys validate -c <config.yaml>` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main validate -c <config.yaml>` | `Config is valid ✅` 或详细错误堆栈 |
| **DSL 编译降级** | `tricys compile -c <config.yaml> [-o <pipe.yaml>]` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main compile -c <config.yaml>` | 降级输出纯显式 DAG Pipeline YAML/JSON |
| **生成插件脚手架**| `tricys plugin scaffold <name> -o <file.py>` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main plugin scaffold <name> -o <file.py>` | 自动生成包含物理总线与强类型契约的高质量代码模板 |
| **插件内存 Mock 测试**| `tricys plugin test <file.py> --json` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main plugin test <file.py> --json` | 纯内存沙箱执行，毫秒级输出验证报告与捕获指标 |
| **查询已注册插件**| `tricys plugin list --json` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main plugin list --json` | 标准 JSON：`preprocess`, `engine`, `postprocess` 清单 |
| **带诊断屏障运行**| `tricys run -c <config.yaml> --diagnose` | `docker exec -it -u appuser tricys_allinone python3 -m tricys.main run -c <config.yaml> --diagnose` | 发生错误时写入 `results/diagnostics.json` |
| **运行基准算例集**| `tricys example --list` / `--run <id>` | `docker exec -it -u appuser tricys_allinone tricys example --run <id> --no-vis` | 交互式/批处理执行工业基准示例 (01 ~ 12) |
| **全量回归测试** | `pytest test/ -v` | `docker exec -it -u appuser -w /workspace/tricys tricys_allinone pytest test/ -v` | 100+ 单元测试与端到端回归覆盖 |
| **打开 OMEdit GUI**| `omedit <path/to/model.mo>` | `docker exec -it -u appuser -e DISPLAY=$DISPLAY tricys_allinone omedit <path/to/model.mo>` | WSLg / X11 桌面图形界面直接透传 |
| **重启容器微服务**| - | `docker restart tricys_allinone` | 瞬时重载 FastAPI、Dash Visualizer 与 Nginx |

