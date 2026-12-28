# 微内核流水线与 DAG 编译引擎

TRICYS V2.0 在软件工程层面聚焦解决多物理场聚变仿真长期面临的三大系统痛点：**异构求解器环境碎片化**、**多层级并发死锁与插件耦合脆性**、以及**大规模多工况结果难以统一索引与追溯**。本页详述单容器全栈底座、Schema 2.0 到 DAG 的降维编译推理与防死锁并发调度；关于 HDF5/SQLite 数据仓储、三端交互与自动报告管线，请继续阅读 [数据仓储、可视化与自动报告](data_storage_and_reporting.md)；关于 AST 插件安全沙箱与 AI Agent 自愈闭环，请参阅 [插件安全沙箱与 Agent 自愈闭环](platform_services_and_agent.md)。

---

## 1. 全栈分层与单容器融合架构（`tricys_allinone`）

V2.0 取代了早期跨容器 TCP Server 分布式架构，基于 `dolfinx/dolfinx:v0.9.0` 官方底层镜像构建了**单容器全栈科学计算与服务融合底座**（`docker/dockerfiles/Dockerfile`）：

```mermaid
flowchart TB
    subgraph Host["宿主机开发层 (IDE / Git)"]
        Code["源码 · .mo 模型 · Schema 2.0 YAML"]
    end

    subgraph Container["tricys_allinone 单容器运行层 (非特权 appuser UID 1000)"]
        subgraph Web["网关与交互服务层 (Nginx :8080 / :3020)"]
            UI["Vue 3 控制台 (/) · GoView 大屏 (/goview/) · Dash HDF5 (/hdf5/)"]
            API["FastAPI + Uvicorn + WebSocket (:8000)"]
        end
        subgraph Kernel["TRICYS V2.0 微内核引擎 (tricys/workflow/)"]
            Schema["Schema 2.0 Pydantic DTO + PipelineBuilder (Kahn DAG)"]
            Pre["前处理插件<br>(setup · foc · interceptor · compiler)"]
            Eng["四大仿真引擎<br>(standard · offline_table · online_step · param_inject)"]
            Post["后处理插件<br>(storage · safety · sensitivity · report)"]
            Schema --> Pre --> Eng --> Post
        end
        subgraph Solvers["预装物理求解内核层 (共享 Python/内存空间)"]
            OMC["OpenModelica 1.27 + OMSimulator<br>离线固化 MSL 3.2.3 / 4.0.0 / 4.1.0"]
            Multi["FESTIM 2.0 (DOLFINx 0.9.0) · DWSIM 9.0.5 (.NET 8)<br>CasADi / h2iso · FMPy · PathSim · SciPy"]
        end
        Store[("统一数据仓储<br>HDF5 (/config,/jobs,/results,/summary,/log) + SQLite")]
    end

    Code <-->|"双向热挂载 /workspace/tricys"| Kernel
    UI <--> API
    API --> Kernel
    Eng <--> Solvers
    Post --> Store
    Store --> UI
```

### 跨平台治理与隔离准则
- **双端热挂载与属主隔离**：宿主机 IDE 修改 Python 源码、Modelica `.mo` 或 YAML 配置后实时映射至容器 `/workspace/tricys`，无需重建镜像；规范统一使用 `-u appuser`（UID 1000）执行，避免 `root` 污染宿主机产物属主。
- **跨平台编码与作业沙箱**：`tricys/main.py` 在 Windows 启动之初强制注入 `PYTHONUTF8=1` 与 `PYTHONIOENCODING=utf-8`；并发仿真作业一律在独立 `temp/job_<id>` 副本中隔离执行，严禁修改用户原始 `.mo` 模型库。

---

## 2. Schema 2.0 声明式契约与显式 DAG 编译推理（`tricys/workflow/builder.py`）

`TricysV2Config`（`tricys/core/schema.py`，34 个 Pydantic DTO）将仿真声明收敛为 `version`、`model`、`scenario`、`task`（判别联合体区分 `simulate` / `sweep` / `sensitivity` / `cosim` / `optimize`）、`visualizer` 与可选 `plugins`。既支持 100% 向后兼容 V1 JSON（`is_v2_config()`），亦可通过 `tricys compile -c <cfg>` 确定性展开为显式 `pipeline` DAG。

### `PipelineBuilder._build_by_inference` 自动编译映射规则

| 声明式任务特征 | 自动挂载的前处理插件 | 路由的仿真引擎 | 自动挂载的后处理插件 |
| :--- | :--- | :--- | :--- |
| **`simulate` / `sweep`（串行）** | `setup`（+ 若配置 `pulse.foc_file` 则加 `foc`） | `standard` | `storage` $\to$ `metric` $\to$ `safety`（可选）$\to$ `report`（可选） |
| **`sweep` / `sensitivity`（并行）** | `setup` $\to$ `foc`（可选）$\to$ `compiler`（一次编译） | `standard`（预编译二进制并发池） | `storage` $\to$ `sensitivity_analysis`（如为敏度）$\to$ `safety` $\to$ `report` |
| **`cosim` (`offline_table`)** | `setup` $\to$ `interceptor` | `offline_table` | `storage` $\to$ `safety` $\to$ `report` |
| **`cosim` (`online_step`)** | `setup` | `online_step`（SSP/FMU + 韧性包装器） | `storage` $\to$ `safety` $\to$ `report` |
| **`cosim` (`parameter_injection`)** | `setup` | `param_inject`（前置求解 + 替换 + override） | `storage` $\to$ `safety` $\to$ `report` |
| **`optimize` (`track1`/`track2`/`auto`)** | `setup` $\to$ `compiler` | `OptimizationEngine`（Track 1/2 路由） | `storage` $\to$ `report` |

---

## 3. 三阶段微内核、稳定 Kahn 拓扑排序与防死锁并发

### 3.1 单向数据流上下文（`PipelineContext`）
`WorkflowPipeline`（`tricys/workflow/pipeline.py`）严格按 **Preprocessing $\to$ Simulation Engine $\to$ Postprocessing** 推进，各阶段通过强类型 `PipelineContext`（`tricys/workflow/context.py`）传递编译产物路径、作业参数矩阵 `jobs_df`、单作业结果列表 `SimulationJobResult` 及 HDF5 存储句柄 `results_store_path`，杜绝阶段间隐式全局状态耦合。

### 3.2 稳定 Kahn DAG 拓扑排序（`sort_plugins_by_dependency`）
`PipelineBuilder.sort_plugins_by_dependency` 解析每个插件的 `requires` / `produces` 与 `PluginMetadata.input_requirements` / `output_artifacts` 契约构建有向依赖图，并执行**保留原始声明序的稳定 Kahn 算法**：

- 自动确保 `storage`（产出 `results_store_path`、`hdf5`、`simulation_results`）恒定排在 `safety`、`sensitivity_analysis`、`report` 及自定义后处理插件之前；
- 若检测到循环依赖则发出告警并安全回退原声明序；
- 任一作业失败时由核心引擎抛出 `JobExecutionError`，CLI 强制返回非零退出码（`1`），杜绝部分工况丢失却绿灯通过的假阳性。

### 3.3 单层安全并发锁（Anti-Deadlock，`tricys/utils/concurrency_utils.py`）
当外层 `sweep` 或 `sensitivity` 启动多进程并发池时，`get_safe_max_workers` 自动将每个 Worker 内部的底层线程数与嵌套子进程深度锁定为 `1`，有效消除 Windows/Linux 跨平台多进程嵌套死锁、OpenModelica 临时目录竞争与内存爆仓风险。
