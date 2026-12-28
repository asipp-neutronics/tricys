# CLI 机器可读协议字典

TRICYS V2.0 提供面向工程自动化与 AI Coding Agent 的统一命令行入口 `tricys`（等效于 `python -m tricys.main`）。在 Windows 平台启动之初，入口自动注入 `PYTHONUTF8=1` 与 `PYTHONIOENCODING=utf-8`，确保 OpenModelica 子进程、YAML/JSON 配置与多格式报告的跨平台一致性。

---

## 1. 核心命令总览

| 命令 | 用途 | 关键参数与机器可读输出 |
| :--- | :--- | :--- |
| `tricys run -c <cfg>` | 执行 Schema 2.0（或 V1 兼容）仿真/扫参/敏度/协同/优化任务 | `--diagnose`, `--enhanced`, `--turbo`, `--csv` |
| `tricys validate -c <cfg>` | 静态校验 Schema 2.0 语法、字段类型与插件安全 | 退出码 `0` 表示通过，失败输出结构化错误至 `stderr` |
| `tricys compile -c <cfg>` | 将声明式 Schema 2.0 1:1 编译展开为显式 DAG `pipeline` | `-o <file>`, `--json` |
| `tricys model review <mo> <Model>` | 静态体检（时基、守恒流股、初值与规范合规性） | `--json`, `--patch-output <file>`, `--apply-patch` |
| `tricys model inspect <mo> <Model>` | 深度自省模型真实参数、存量与流率符号（杜绝变量幻觉） | `--json`, `-o <file>` |
| `tricys parse <mo> <Model>` | 解析 Modelica 模型并输出参数 JSON | 兼容脚本化参数提取 |
| `tricys plugin list` | 查询所有已注册前处理、引擎、后处理插件与别名 | `--json`（返回能力清单字典） |
| `tricys plugin info <name>` | 查看单个插件元数据、输入需求、产物与参数 Schema | `--json` |
| `tricys plugin scaffold <name>` | 生成符合语义总线与 `PipelineContext` 契约的插件脚手架 | `--category postprocess\|preprocess`, `-o <file.py>` |
| `tricys plugin test <target>` | 在纯内存 Mock 沙箱内毫秒级自检插件（含 AST 安全校验） | `--class-name <Cls>`, `--json` |
| `tricys example` | 交互式/批处理运行 12 个 V2.0 官方任务示例 | `--list`, `--run <id>`, `--no-vis`, `--validate` |
| `tricys visualize` / `hdf5` | 启动 Dash/Plotly 交互式 HDF5 结果浏览器 | 支持透传结果路径、`--host`、`--port` |
| `tricys archive <timestamp>` | 将指定时间戳运行目录打包为便携 `.zip` 归档 | 归档仿真产物、配置与报告 |
| `tricys unarchive <zip>` | 恢复已归档的仿真运行记录 | 解压并还原目录结构 |
| `tricys basic` / `analysis` / `cosim` | V1.x 向后兼容命令入口 | 支持 `-c <cfg.json>`, `--csv`（`analysis retry <ts>` 支持重跑 AI 报告） |

---

## 2. 核心子命令详解

### 2.1 `tricys run`（主调度入口）

```bash
tricys run -c <config.yaml|yml|json> [--enhanced] [--turbo] [--csv] [--diagnose]
```

- **`-c, --config <path>`**：配置文件路径；若省略则按顺序自动探测当前目录的 `config.yaml`、`config.yml`、`config.json`。
- **`--enhanced`**：强制开启任务级并行（对 V2 配置设置 `task.parallel = true`；对 V1 设置 `execute_mode = "enhanced"`）。
- **`--turbo`**：开启并行并自动将 `task.max_workers` 设为 `os.cpu_count()`。
- **`--csv`**：仿真完成后额外导出标准 CSV 时序数据。
- **`--diagnose`**：挂载四级自愈诊断屏障（`DiagnosticsBarrier`），异常时自动归因并写出结构化 `diagnostics.json`，同时返回非零退出码（详见 [四级自愈树与诊断屏障](self_healing_tree.md)）。

!!! note "任务失败传播策略"
    任一仿真作业失败时，仿真引擎抛出 `JobExecutionError` 并导致 CLI 返回非零退出码，杜绝“部分工况静默丢失却绿灯通过”的假阳性。

### 2.2 `tricys model`（防幻觉自省与静态体检）

```bash
# 1. 静态健康审计（含自动修补补丁生成）
tricys model review path/to/model.mo MyPkg.Cycle --json
tricys model review path/to/model.mo MyPkg.Cycle --patch-output fix.patch
tricys model review path/to/model.mo MyPkg.Cycle --apply-patch

# 2. 深度自省真实变量符号（编写 YAML 前推荐必做）
tricys model inspect path/to/model.mo MyPkg.Cycle --json -o model_schema.json
```

- `model review --json` 返回 `model_name`、`status`（`PASS` / `WARN` / `FAIL`）、`summary` 与逐条 `findings`（含 `severity`、`code`、`component`、`message`、`suggestion`）。
- `model inspect --json` 返回实测 `parameters`、`inventories`、`flow_rates` 与 `default_experiment`，作为配置 `variableFilter` 与 `task.parameters` 的唯一真源。

### 2.3 `tricys plugin`（插件全生命周期工具链）

```bash
# 查询内置 4 个前处理、4 个仿真引擎、6 个后处理插件
tricys plugin list --json

# 查询单个插件参数 Schema 与产物契约
tricys plugin info safety --json

# 生成自定义后处理插件脚手架并毫秒级内存自测（无需 OpenModelica）
tricys plugin scaffold tritium_kpi --category postprocess -o plugins/tritium_kpi.py
tricys plugin test plugins/tritium_kpi.py --json
```

### 2.4 `tricys validate` 与 `tricys compile`

```bash
# 校验 Schema 2.0 语法与约束
tricys validate -c run_case.yaml

# 1:1 展开为显式 DAG Pipeline（支持 YAML 或 JSON）
tricys compile -c run_case.yaml -o compiled_pipeline.yaml
tricys compile -c run_case.yaml --json
```

---

## 3. 约定退出码

| 退出码 | 语义 | 典型触发场景 |
| :---: | :--- | :--- |
| **`0`** | 成功 | 校验通过、仿真与后处理全部成功、查询命令正常完成 |
| **`1`** | 失败 | 配置校验错误、插件 AST 沙箱阻断、编译/求解失败、`JobExecutionError` 或 `--diagnose` 拦截异常 |
