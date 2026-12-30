# TRICYS 官方配套 AgentSkill（`skills/tricys-agent`）

**`skills/tricys-agent` 是 TRICYS V2.0 的官方配套 AI Agent（Companion Agent）技能包**——并非独立于平台之外的通用脚本生成器，而是连接科研人员与 TRICYS 平台的专业工程操作接口，将通用大模型（Antigravity、Claude Code、Cursor、Codex、Gemini CLI 等）约束在 TRICYS 原生 CLI、Schema 2.0 DSL、实编译审查、AST 沙箱插件与诊断自愈闭环之内。

| 角色 | 核心职责与交互红线 |
| :--- | :--- |
| **TRICYS 平台（计算与工程底座）** | 提供确定性的 OpenModelica 编译仿真引擎、Schema 2.0 校验、静态与 `--omc-check` 审查、深度自省、三大协同引擎、离线/在线质量守恒审计、HDF5 看板与三格式工程报告 |
| **`tricys-agent`（官方配套 Agent）** | 将自然语言科研意图与任意合规 Modelica 模型零幻觉地翻译为 TRICYS 标准工具链调用，把控建模修改、配置合成、插件扩展与异常自愈；**严禁绕开 TRICYS 平台手搓零散 `omc` 脚本** |

```mermaid
flowchart LR
    Prompt["自然语言科研需求"] --> Skill["tricys-agent 配套 Agent<br>(三级边界 + 八大纪律 + 6 份手册 + 13 份模板)"]
    Skill --> Rev["1-3. Review / Remediate / Introspect<br>tricys model review --omc-check & inspect --json"]
    Rev --> Syn["4. Synthesize & Validate<br>Schema 2.0 YAML + AST 沙箱插件"]
    Syn --> Run["5. Execute<br>tricys run --diagnose"]
    Run -->|"异常 (exit 1)"| Heal["6. Self-Heal<br>解析 diagnostics.json 自动修补重试"]
    Heal --> Syn
    Run -->|"收敛 (exit 0)"| Del["7. Deliver<br>质量审计 + MD/DOCX/PDF 工程报告"]
```

---

## 为什么为 TRICYS 设计专属 AgentSkill？

聚变堆氚燃料循环仿真属于高刚性 DAE、多时间尺度、强质量守恒约束的核工程计算，直接让通用大模型“裸写配置或脚本”极易触发四类典型失误：

| 通用 LLM 裸写常见失误 | `tricys-agent` Skill 治理机制 |
| :--- | :--- |
| **捏造不存在的 Modelica 变量名**（如把 `sds.I[1]` 写成 `sds.inventory`） | **无自省不配置**：强制先执行 `tricys model inspect --json`，100% 使用实测符号 |
| **混淆小时/秒时基或破坏质量守恒** | **先审查后仿真**：强制执行 `tricys model review [--omc-check] --json`（支持三轨 SI 时基、目录型 `package.mo` 与实编译门禁）+ Abdou 1986 MRT 物理修补 |
| **越界强改非适用模型或改坏原有物理基线** | **三级边界契约 + 改模六步安全协议**：显式区分 Tier 1/2/3 模型边界，修改 `.mo` 须过基线锁存、实编译门禁、守恒回归与开关消融 |
| **混用三大协同仿真 `substitute_model` 规则** | **协同红线契约**：强制区分 `offline_table` / `online_step`（禁填）与 `parameter_injection`（必填） |
| **仿真发散或插件违规后直接放弃或静默忽略** | **闭环自愈 + AST 沙箱**：强制挂载 `--diagnose` 解析 `diagnostics.json` 自动修补，插件走 `plugin test --json` 毫秒自检 |

---

## 技能包目录速览（共 20 个核心文件）

```text
skills/tricys-agent/
├── SKILL.md                  # 主规约：三级边界、八大纪律、七步闭环与改模六步协议
├── references/               # 6 份领域与工程参考手册（物理规则/MRT/多堆型通用适配/协同/容器/插件）
└── templates/                # 13 份通用 Schema 2.0 YAML 原型模板（全占位符驱动，覆盖 01–13 通用场景）
```

---

## 分节导读

<div class="grid cards" markdown>

-   :material-puzzle-plus-outline:{ .lg .middle } **安装与接入指南**

    ---

    如何在 Antigravity、Claude Code、Cursor 等 Agent 客户端载入 `skills/tricys-agent`，以及典型自然语言提示词范例。

    [:octicons-arrow-right-24: 阅读手册](setup_and_usage.md)

-   :material-shield-lock-outline:{ .lg .middle } **八大纪律与七步闭环**

    ---

    完整解析防幻觉最高纪律、Review → Remediate → Introspect → Synthesize → Execute → Self-Heal → Deliver 全流程。

    [:octicons-arrow-right-24: 阅读手册](workflow_and_directives.md)

-   :material-bookshelf:{ .lg .middle } **参考手册与模板资产**

    ---

    6 份内置物理/工程参考文档与 13 份通用 YAML 原型模板的索引清单及按需调用对照表。

    [:octicons-arrow-right-24: 阅读手册](assets_and_templates.md)

</div>
