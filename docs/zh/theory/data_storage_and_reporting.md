# 数据仓储、可视化与自动报告

在 [微内核流水线与 DAG 编译引擎](software_engineering.md) 完成高并发仿真计算之后，TRICYS V2.0 通过**统一 HDF5 五节点分层仓储 + SQLite 参数目录库**、**三端解耦交互可视化体系**以及**四阶段任务感知自动报告管线**，打通“仿真执行 → 核外切片分析 → 工程交付文档”的完整数据链路。

---

## 1. 统一 HDF5 与 SQLite 数据仓储契约

### 1.1 HDF5 五节点分层仓储（`tricys/utils/hdf5_schema.py` & `storage_plugin.py`）
大规模参数扫描与灵敏度分析的全部产物统一落盘至单个便携 HDF5 文件（PyTables 表格格式），内部严格划分为五大标准键：

| HDF5 节点键 | 内容与数据结构 | 下游消费者 |
| :--- | :--- | :--- |
| **`/config`** | 规范化后的完整仿真配置快照（JSON 序列化） | 报告追溯、复现审计与 `archive`/`unarchive` |
| **`/jobs`** *(兼容旧 `/jobs_metadata`)* | 参数矩阵表（`job_id` 与各扫描参数列） | Dash 看板筛选、SALib 灵敏度索引、SQLite 同步 |
| **`/results`** | 按 `job_id` 索引的全工况多变量时序主表（支持 PyTables `where` 核外条件查询） | `static_alarm.py` 毫秒级越线巡检、Dash 交互切片、报告曲线绘制 |
| **`/summary`** | 各工况标量指标汇总表（经 `normalize_summary_df` 自动兼容长表/宽表归一化） | 优化收敛汇总、Sobol 目标指标提取、工程交付表 |
| **`/log`** | 捕获的运行日志与告警记录（`MemoryLogHandler`） | Web 控制台日志回溯与排错审计 |

### 1.2 SQLite 参数目录库（`tricys/utils/sqlite_utils.py`）
配合 `create_parameters_table` 与 `update_sweep_values_in_db`，TRICYS 同步维护模型全量参数元数据及扫描值索引，支撑 Web 控制台（`tricys_backend`）对多项目、历史批次参数的快速检索与表单化编辑。

---

## 2. 三端交互可视化与解耦上下文令牌

TRICYS All-in-One 容器通过 Nginx 网关统一暴露三套面向不同工程角色的交互界面：

| 交互端 | 核心模块与技术栈 | 网关路径 / 端口 | 工程职责 |
| :--- | :--- | :---: | :--- |
| **工业 Web 控制台** | `tricys_visual` (Vue 3 + Vite) + `tricys_backend` (FastAPI + SQLite + WebSocket) | `/` (`:8080`) · `/api/` (`:8000`) | 模型库管理、参数表单化编辑、WebSocket 实时仿真日志流与多项目生命周期管理 |
| **数字孪生大屏** | `tricys_goview` + `/api/v2/goview` 协议栈 | `/goview/` (`:8080`) · 独立 `:3020` | 低代码聚变堆运行监控可视化大屏，实时映射关键产氚、储罐与包层遥测状态 |
| **HDF5 科学分析看板** | `tricys/visualizer/` (`Dash + Plotly + PyTables`) | `/hdf5/` (`:8080`) · 独立 `:8050` | 大规模多工况 HDF5 轨迹动态叠加、切片筛选与交互式指标分析 |

- **解耦可视上下文令牌（`tricys/visualizer/context.py`）**：Web 后端通过 `create_context_reference` 与 `issue_context_token` 为指定 HDF5 产物签发短生命周期上下文令牌并持久化至 `/data/hdf5_contexts`，Dash 可视化服务据此按需挂载目标结果集，避免多用户或多任务切换时共享全局文件路径冲突。

---

## 3. 任务感知四阶段自动工程报告管线（`tricys/visualizer/report/`）

科研与工程项目需要将大规模仿真结果快速整理为结构一致、图表规范的评审文档。TRICYS 在 `tricys/visualizer/report/` 中构建了全自动四阶段报告管线：

```mermaid
flowchart LR
    H5[("HDF5 仓储<br>(/config,/jobs,/results,/summary)")] --> Fig["figures.py (1,701 行)<br>300 DPI 出版级自动绘图<br>时序/谷底/子系统/敏度图"]
    H5 --> Tpl["templates.py (1,570 行)<br>按 task.type 自动路由模板<br>simulate / sweep / gsa / cosim / opt"]
    Tpl --> AI["ai_insight.py (可选)<br>AIInsightConfig 提炼物理洞察"]
    Fig & Tpl & AI --> Exp["exporter.py (839 行)<br>同步导出 Markdown / DOCX / PDF"]
```

- **任务感知模板选择（`templates.py`）**：`get_recommended_template_for_task` 根据 `simulate`、`sweep`、`sensitivity`、`cosim`、`optimize` 自动匹配对应章节结构（含 FOC 调度摘要 `format_foc_scenario_overview`、安全审计表与节点流平衡矩阵）；
- **统一时标与出版级绘图（`figures.py`）**：`resolve_plot_time_scale` 自动对齐小时/天/年坐标轴，统一输出轨迹图、储罐谷底对比图、子系统滞留演化图与敏度柱状图；
- **三格式一键交付（`exporter.py`）**：`ReportExporter` 从同一份结构化数据同步生成 **Markdown**（版本控制友好）、**DOCX**（工程评审可编辑）与 **PDF**（归档交付）三格式文档，并可选启用 `AIInsightConfig`（`ai_insight.py`）自动撰写物理洞察结论。
