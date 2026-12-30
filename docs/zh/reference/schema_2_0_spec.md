# Schema 2.0 完整规约

TRICYS V2.0 的全部配置强类型契约（Pydantic v2 DTO）定义于 `tricys/core/schema.py`。系统支持 YAML（`.yaml` / `.yml`）与 JSON（`.json`）格式，并通过 `is_v2_config(data)` 自动区分 V2.0 与 V1.x 存量配置（规则：含 `version: "2..."` 或同时含 `model` 与 `scenario` 顶级键）。

!!! tip "零漂移自动生成字典"
    本页提供面向阅读的分层契约概览；由 `TricysV2Config.model_json_schema()` 自动提取的全量 21 个 Pydantic DTO 字段字典请参阅 [Schema 2.0 自动生成字段字典](schema_auto_dictionary.md)（可通过 `python tools/generate_docs_artifacts.py --check` 纳入 CI 门禁）。全部时间字段单位统一为 `[h]`（除显式注明 `[s]`），质量审计阈值单位统一为 `[g]`（详见 [单位制与多同位素规范](units_and_nomenclature.md)）。

---

## 1. 顶级结构（`TricysV2Config` 五大支柱）

| 顶级字段 | Pydantic 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- | :--- |
| `version` | `str` | 推荐 | `"2.0"` | 规约版本标识 |
| `model` | `ModelConfig` | **是** | — | 支柱 1：Modelica 源码、目标类与编译选项 |
| `scenario` | `ScenarioConfig` | **是** | — | 支柱 2：时间跨度、时基、求解器、脉冲调度与输出过滤 |
| `task` | `TaskTypeUnion` | **是** | — | 支柱 3：判别联合计算任务（按 `task.type` 路由），含 `task.auditor` |
| `visualizer` | `VisualizerConfig` | 否 | `None` | 支柱 4：Web 可视化服务与 `visualizer.report` 三格式报告引擎 |
| `plugins` | `PluginsConfig` | 否 | `None` | 支柱 5：前处理、自定义引擎与后处理生命周期扩展钩子 |
| `pipeline` | `dict` | 否 | `None` | 可选显式 DAG 轨道（由 `tricys compile` 1:1 生成） |

!!! note "规范归属自动归一"
    `TricysV2Config` 允许旧版根级 `auditor` 与 `report` 键，并自动双向同步至规范位置 `task.auditor` 与 `visualizer.report`。

---

## 2. `model`（`ModelConfig`）

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- | :--- |
| `fileName` | `str` | **是** | — | Modelica 源码文件路径（`.mo` 或 `package.mo`，相对配置文件目录解析） |
| `modelName` | `str` | **是** | — | 完整限定类名（如 `example_model.Cycle`） |
| `loadModel` | `List[LibraryDep]` | 否 | `[]` | 依赖库列表，元素支持 `{name: "Modelica", version: "4.0.0"}` 或简写字符串 `"Modelica"` |
| `cflags` | `str` | 否 | `""` | C 编译器优化标志（如 `"-O3"`） |
| `target` | `str` | 否 | `"gcc"` | 目标编译工具链（`gcc` / `msvc`） |

---

## 3. `scenario`（`ScenarioConfig` 与 `PulseConfig`）

| 字段 | 类型 | 必填 | 默认值 | 校验与说明 |
| :--- | :--- | :---: | :--- | :--- |
| `stopTime` | `float` | **是** | — | 仿真终止时间（**小时**，严格校验 `> 0.0`） |
| `startTime` | `float` | 否 | `0.0` | 仿真起始时间（小时） |
| `stepSize` | `float` | 否 | `1.0` | 通信步长（小时） |
| `time_base` | `"second" \| "hour"` | 否 | `"second"` | 模型内部时间基准：`"second"` 自动按 `×3600` 换算给 OMC；`"hour"` 1:1 透传 |
| `numberOfIntervals` | `int \| None` | 否 | `None` | 通信间隔总数（`stepSize` 的替代项） |
| `tolerance` | `float` | 否 | `1e-6` | 数值积分相对容差 |
| `method` | `str` | 否 | `"dassl"` | OpenModelica 求解器：`dassl` / `ida` / `cvode` / `rungekutta` |
| `outputFormat` | `str` | 否 | `"csv"` | 结果输出格式：`csv` / `mat` |
| `variableFilter` | `str` | 否 | `".*"` | 输出变量正则过滤器（如 `"time\|sds\\.I\\[1\\]"`） |
| `simflags` | `str` | 否 | `""` | 透传给编译后可执行文件的运行时标志 |
| `pulse` | `PulseConfig \| None` | 否 | `None` | FOC 动态脉冲调度注入配置 |

**`PulseConfig` 字段**：`foc_file`（别名 `foc_path`）、`target_component`（别名 `foc_component`）、`strategy`（`"table"` 或 `"array"`）、`variable_mapping`、`power_scale`（默认 `1.0`）、`params`。

---

## 4. `task` 五类判别联合体（`TaskTypeUnion`）

`task.type` 严格限定为以下 5 种科学计算原语（其余值如 `parse`、`visualize` 将被 Pydantic 直接拒绝）：

### 4.1 `simulate`（`SimulateTaskConfig`）
- `parameters: Dict[str, Any]` — 单点参数覆盖；
- `parallel: bool = False` — 并行开关；
- `optimization: Optional[NestedBisectionConfig]` — 可选内嵌双层优化；
- `metrics: Dict[str, MetricConfig]` — 特征提取或单参数 `bisection_search`；
- `auditor: Optional[SafetyAuditorConfig]` — 质量守恒审计配置。

### 4.2 `sweep`（`SweepTaskConfig`）
- `parameters`（工况列表 `List[Dict]` 或参数字典 `Dict[str, List]`）或 `grid: Dict[str, Any]`（笛卡尔积网格）——**二者至少定义其一**；
- `parallel: bool = False`、`max_workers: Optional[int]`；
- `optimization: Optional[NestedBisectionConfig]` — 支持扫描内嵌双层优化（示例 12）；
- `metrics`、`auditor`。

### 4.3 `sensitivity`（`SensitivityTaskConfig`）
- `method: "sobol" | "latin" | "morris"`（默认 `"sobol"`）；
- `samples: int = 128`（基础样本数 $N$）、`seed: Optional[int]`；
- `parallel: bool = False`、`max_workers: Optional[int]`；
- `parameters: Dict[str, Any]`（不确定性参数区间 `[min, max]` 或分布定义）；
- `metrics: Dict[str, MetricConfig]`（响应量 $Y$，支持嵌套 `bisection_search`）、`auditor`。

### 4.4 `cosim`（`CosimTaskConfig`）
- `mode: "offline_table" | "online_step" | "parameter_injection"`（默认 `"offline_table"`）；
- `exchange_step: Optional[float]` — 可选宏观交换步长（SI 秒）；
- `subsystems: List[SubsystemSpec]` — 外部耦合子系统列表，核心字段：
  - `target`（必填，Modelica 类名）、`instance`、`solver`（`dwsim` / `festim` / `h2iso` / `aspen_plus` / `fmu` / `python_script`）；
  - `handler_script_path` / `handler_module` / `handler_function`、`params`；
  - `substitute_model` / `substitute_file` / `aux_files`（**仅 `parameter_injection` 模式允许且必须声明**）；
  - `local_mass_control` / `shadow_fmu_fallback`（在线模式扩展）。
- 任务级参数注入字段：`injection_type`（`"file"` / `"handler"`）、`override_file`、`handler_script`、`handler_params`（或结构化 `injection: ParameterInjectionConfig`）；
- `parameters`、`metrics`、`auditor`。

### 4.5 `optimize`（`OptimizeTaskConfig` / `NestedBisectionConfig`）
- `track: "auto" | "track1_basis" | "track2_bisection"`（默认 `"auto"`）；
- `algorithm: str = "nested_bisection"`；
- `track1: Track1BasisConfig`：`mode`（`"direct"` / `"bisection"`）、`cache_basis`（`True`）、`sds_column`、`reserve_column`、`interpolation_method`（`"pchip"` / `"cubic"` / `"linear"`）、`subgrid_nadir_refinement`（`True`）、`relative_tolerance`（`1e-5`）；
- `outer: OuterBisectionConfig`：`parameter`（默认 `"I_S_0"`）、`search_bounds: [low, high]`（校验 `low < high`）、`tolerance`（`1.0`）、`max_iterations`（`15`）、`threshold_source` / `reserve_column`、`target_metric`；
- `inner: InnerBisectionConfig`：`parameter`（默认 `"Lambda"`）、`search_bounds: [low, high]`、`tolerance`（`0.001`）、`max_iterations`（`15`）、`metric_name`（`"Required_TBR"`）、`target_metric`。

---

## 5. `MetricConfig`、`SafetyAuditorConfig`、`visualizer` 与 `plugins`

### 5.1 `MetricConfig` 与 `TargetMetricConfig`
- **常用 `evaluate` 算子**：`peak_value`、`min`、`final_value`、`turning_point`、`doubling_time`、`startup_inventory`、`integral`、`mean`、`settling_time`、`bisection_search`。
- **平滑与插值**：`smooth_window`（别名 `cycle_period`）、`smooth_method`（`"mean"` / `"median"`）、`interpolate: bool = False`。
- **二分搜索字段**：`parameter_to_optimize`（别名 `parameter`）、`search_bounds`（别名 `search_range`）、`tolerance`、`max_iterations`（默认 `15`）、`target_metric: TargetMetricConfig`（含 `source`、`evaluate`/`operator`、`threshold`/`target_value`/`max_value`、`threshold_source`/`reserve_source`、`direction`）。

### 5.2 `SafetyAuditorConfig`（`task.auditor`）
- `enabled: bool = False`、`warn_threshold_g: float = 0.5`、`kill_threshold_g: float = 50.0`、`tolerance: float = 1e-4`、`patterns: Dict[str, List[str]]`、`subsystems: List[str]`。
- 注意：`fnmatch` 匹配带方括号的变量（如 `sds.I[1]`）时需写为 `"*.I?1?"`。启用但未配置 `patterns.inventory` 时，在线审计报告显式返回 `status: "unconfigured"`。

### 5.3 `VisualizerConfig` 与 `ReportConfig`
- `VisualizerConfig`：`enabled: bool = True`、`host: str = "127.0.0.1"`、`port: int = 8080`、`launch_on_finish: bool = False`、`report: Optional[ReportConfig]`。
- `ReportConfig`：`enabled: bool = True`、`template: str = "executive_summary"`（可选 `comprehensive_dossier`、`kpi_metrics`）、`title`、`formats: List[str]`（`markdown` / `docx` / `pdf` / `html`）、`output_dir: str = "reports"`、`sections`、`figures`、`ai_insight: Optional[AIInsightConfig]`（`enabled`, `focus_areas`, `provider`）。

### 5.4 `PluginsConfig`（`plugins`）
- `preprocess: List[PluginSpec]`、`simulation_engine: Optional[EngineSpec]`（`type`, `params`）、`postprocess: List[PluginSpec]`。
- `PluginSpec` 字段：`name`（缺省自动从 `plugin`/`class`/`script` 推导）、`plugin`（内置注册名）、`script`（外部 `.py` 路径）、`class`（`alias="class"`，外部插件类名）、`params: Dict[str, Any]`。
