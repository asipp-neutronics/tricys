# 插件安全沙箱与 Agent 自愈闭环

为了在开放科研扩展性与核工程级运行可靠性之间取得平衡，TRICYS V2.0 在软件工程顶层构建了**AST 静态插件安全沙箱**、**零 OpenModelica 内存自检测试框架**，以及面向 AI Coding Agent 的**防幻觉与四级自愈工程闭环**。

---

## 1. AST 静态安全沙箱（`tricys/workflow/registry.py`）

TRICYS 允许科研人员通过 `plugins` 块声明式挂载外部 `.py` 后处理或分析插件（[示例 07](../guides/example_07.md)）。但在动态导入任何外部脚本前，`validate_script_ast_safety` 强制执行抽象语法树（AST）静态扫描，阻断三类高危攻击面：

| 阻断类别 | 源码黑名单集合（`tricys/workflow/registry.py`） | 防护目标 |
| :--- | :--- | :--- |
| **禁用模块导入** (`FORBIDDEN_MODULES`) | `subprocess`、`pty`、`commands`、`multiprocessing`、`threading`、`socket`、`urllib.request`、`http.client`、`requests` | 防止外部插件私自拉起子进程、绕过防死锁并发锁或发起未授权外网请求 |
| **禁用内置执行** (`FORBIDDEN_CALLS`) | `eval()`、`exec()`、`compile()`、`__import__()` | 防止动态代码注入与字符串拼接绕过静态 AST 导入检查 |
| **禁用系统/破坏调用** (`FORBIDDEN_ATTR_CALLS`) | `os.system`、`os.popen`、`os.spawn*`、`os.exec*`、`os.remove`、`os.unlink`、`os.rmdir`、`shutil.rmtree` | 防止删除宿主机热挂载模型资产或执行任意 Shell 命令 |

---

## 2. 零 OpenModelica 内存沙箱测试框架（`tricys/workflow/testing.py`）

开发和回归测试自定义插件无需每次启动 OpenModelica 编译全厂仿真：

- **脚手架一键生成**：执行 `tricys plugin scaffold` 自动生成符合 `PluginMetadata` 契约与 AST 安全规范的标准插件骨架；
- **纯内存 Mock 上下文（`create_mock_context`）**：在内存中构造携带标准物理轨迹 DataFrame 与 HDF5 节点的模拟 `PipelineContext`，与真实 `PhysicsSemanticResolver` 语义总线无缝对接；
- **毫秒级 CI 离线自检**：执行 `tricys plugin test <file.py> --json` 即可在无头 CI 环境中一次性完成 AST 安全扫描、语义解析校验与产物契约断言，并以机器可读 JSON 输出测试结论。

---

## 3. 官方配套 Agent 防幻觉与四级自愈闭环（`skills/tricys-agent`）

TRICYS V2.0 在 CLI 协议层与官方配套技能包（`skills/tricys-agent/SKILL.md` + 6 份物理/多堆型适配/协同/容器/插件参考手册 + 13 份通用占位符 YAML 模板）层面，明确了 **TRICYS 平台（计算与工程底座）与 `tricys-agent`（官方配套操作 Agent）的职责分工**，并固化了三级模型适用边界（Tier 1/2/3）、七步仿真闭环与六步 Modelica 安全修改协议：

```mermaid
flowchart LR
    S1["1. Review<br>tricys model review --json"] --> S2["2. Remediate<br>自动应用 Diff 或按 Abdou 1986 修复"]
    S2 --> S3["3. Introspect<br>tricys model inspect --json<br>(100% 实测真实符号)"]
    S3 --> S4["4. Synthesize<br>生成 Schema 2.0 YAML & validate"]
    S4 --> S5["5. Execute<br>tricys run -c cfg.yaml --diagnose"]
    S5 -->|"失败 (exit 1)"| S6["6. Self-Heal<br>解析 diagnostics.json 四级故障树<br>应用 suggested_fix 重试"]
    S6 --> S4
    S5 -->|"成功 (exit 0)"| S7["7. Deliver<br>核验质量审计 & 输出三格式报告"]
```

- **零变量幻觉与实编译契约**：强制要求在合成 Schema 2.0 YAML 前先调用 `tricys model inspect [--aux-file ...] --json` 提取真实 `.mo` 参数与带语义分类的存量符号，修改 `.mo` 后通过 `tricys model review --omc-check --json` 核验方程变量平衡；
- **四级自愈诊断屏障（`DiagnosticsBarrier`）**：当启用 `--diagnose` 发生异常时，`tricys/core/diagnostics.py` 自动按配置校验（Level 1）、Modelica 编译（Level 2）、求解器发散/负库存（Level 3，直接给出 `"scenario.method"` 与 `"scenario.tolerance"` 修改建议）、模型主动终止护栏/质量守恒违背（Level 4：`ERR_MODEL_TERMINATE` 与 `ERR_MASS_BALANCE_VIOLATION`）四级归因，并在当前工作目录写出 `diagnostics.json` 供 Agent 自动修补重试（完整错误码与修复动作字典见 [四级自愈树与诊断屏障](../reference/self_healing_tree.md)）。
