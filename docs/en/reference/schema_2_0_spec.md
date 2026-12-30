# Schema 2.0 Specification

All Schema 2.0 strongly-typed Pydantic v2 DTOs are defined in `tricys/core/schema.py`. Both YAML (`.yaml` / `.yml`) and JSON (`.json`) files are supported; `is_v2_config(data)` automatically distinguishes V2.0 from legacy V1.x configs (by checking `version: "2..."` or the presence of both `model` and `scenario` root keys).

!!! tip "Auto-Generated Zero-Drift Dictionary"
    This page provides a curated conceptual specification; the complete machine-extracted dictionary of all Pydantic DTOs from `TricysV2Config.model_json_schema()` is available in [Auto-Generated Schema 2.0 Dictionary](schema_auto_dictionary.md) (verified in CI via `python tools/generate_docs_artifacts.py --check`). Time fields use `[h]` unless marked `[s]`, and mass thresholds use `[g]` (see [Units & Isotope Nomenclature](units_and_nomenclature.md)).

---

## 1. Root Structure (`TricysV2Config` Five Pillars)

| Root Field | Pydantic Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `version` | `str` | Recommended | `"2.0"` | Specification version string |
| `model` | `ModelConfig` | **Yes** | — | Pillar 1: Modelica source path, target class, and compiler flags |
| `scenario` | `ScenarioConfig` | **Yes** | — | Pillar 2: Time horizon, time base, solver, pulse schedule, and output filter |
| `task` | `TaskTypeUnion` | **Yes** | — | Pillar 3: Discriminated union dispatched by `task.type`, including `task.auditor` |
| `visualizer` | `VisualizerConfig` | No | `None` | Pillar 4: Web dashboard settings and `visualizer.report` delivery engine |
| `plugins` | `PluginsConfig` | No | `None` | Pillar 5: Preprocess, custom engine, and postprocess lifecycle hooks |
| `pipeline` | `dict` | No | `None` | Optional explicit DAG track (generated 1:1 by `tricys compile`) |

!!! note "Canonical Field Normalization"
    Legacy root-level `auditor` and `report` keys remain accepted and are automatically bidirectionally synchronized with canonical `task.auditor` and `visualizer.report`.

---

## 2. `model` (`ModelConfig`)

| Field | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `fileName` | `str` | **Yes** | — | Path to `.mo` or `package.mo` (resolved relative to config file directory) |
| `modelName` | `str` | **Yes** | — | Fully qualified Modelica class name (e.g. `example_model.Cycle`) |
| `loadModel` | `List[LibraryDep]` | No | `[]` | Library dependencies; accepts `{name: "Modelica", version: "4.0.0"}` or string `"Modelica"` |
| `cflags` | `str` | No | `""` | C compiler optimization flags (e.g. `"-O3"`) |
| `target` | `str` | No | `"gcc"` | Compiler toolchain (`gcc` / `msvc`) |

---

## 3. `scenario` (`ScenarioConfig` & `PulseConfig`)

| Field | Type | Required | Default | Validation & Semantics |
| :--- | :--- | :---: | :--- | :--- |
| `stopTime` | `float` | **Yes** | — | Simulation stop time in **hours** (validated strictly `> 0.0`) |
| `startTime` | `float` | No | `0.0` | Simulation start time in hours |
| `stepSize` | `float` | No | `1.0` | Communication step size in hours |
| `time_base` | `"second" \| "hour"` | No | `"second"` | Underlying model unit: `"second"` auto-scales hour inputs `×3600` for OMC; `"hour"` passes 1:1 |
| `numberOfIntervals` | `int \| None` | No | `None` | Total communication intervals (alternative to `stepSize`) |
| `tolerance` | `float` | No | `1e-6` | Numerical solver relative tolerance |
| `method` | `str` | No | `"dassl"` | OpenModelica solver: `dassl` / `ida` / `cvode` / `rungekutta` |
| `outputFormat` | `str` | No | `"csv"` | Output file format: `csv` / `mat` |
| `variableFilter` | `str` | No | `".*"` | Regex filter for logged variables (e.g. `"time\|sds\\.I\\[1\\]"`) |
| `simflags` | `str` | No | `""` | Additional runtime flags for compiled Modelica binary |
| `pulse` | `PulseConfig \| None` | No | `None` | Dynamic `.foc` pulse schedule injection |

**`PulseConfig` fields**: `foc_file` (alias `foc_path`), `target_component` (alias `foc_component`), `strategy` (`"table"` or `"array"`), `variable_mapping`, `power_scale` (`1.0`), `params`.

---

## 4. `task` Discriminated Union (`TaskTypeUnion`)

`task.type` strictly allows the 5 scientific primitives below (non-compute commands like `parse` or `visualize` are rejected):

### 4.1 `simulate` (`SimulateTaskConfig`)
- `parameters: Dict[str, Any]` — Single-point parameter overrides;
- `parallel: bool = False`;
- `optimization: Optional[NestedBisectionConfig]` — Optional embedded dual-track optimization;
- `metrics: Dict[str, MetricConfig]` — Feature operators or single-parameter `bisection_search`;
- `auditor: Optional[SafetyAuditorConfig]`.

### 4.2 `sweep` (`SweepTaskConfig`)
- `parameters` (`List[Dict]` case list or `Dict[str, List]` parameter grid) or `grid: Dict[str, Any]` — **at least one is required**;
- `parallel: bool = False`, `max_workers: Optional[int]`;
- `optimization: Optional[NestedBisectionConfig]` — Supports nested optimization per sweep point (Example 12);
- `metrics`, `auditor`.

### 4.3 `sensitivity` (`SensitivityTaskConfig`)
- `method: "sobol" | "latin" | "morris"` (default `"sobol"`);
- `samples: int = 128`, `seed: Optional[int]`;
- `parallel: bool = False`, `max_workers: Optional[int]`;
- `parameters: Dict[str, Any]` (uncertainty intervals `[min, max]` or distribution specs);
- `metrics: Dict[str, MetricConfig]` (target responses $Y$, supports nested `bisection_search`), `auditor`.

### 4.4 `cosim` (`CosimTaskConfig`)
- `mode: "offline_table" | "online_step" | "parameter_injection"` (default `"offline_table"`);
- `exchange_step: Optional[float]` — Macro exchange step in SI seconds;
- `subsystems: List[SubsystemSpec]`:
  - `target` (required Modelica class), `instance`, `solver` (`dwsim` / `festim` / `h2iso` / `aspen_plus` / `fmu` / `python_script`);
  - `handler_script_path` / `handler_module` / `handler_function`, `params`;
  - `substitute_model` / `substitute_file` / `aux_files` (**required exclusively in `parameter_injection` mode**);
  - `local_mass_control` / `shadow_fmu_fallback` (online mode controls).
- Task-level injection fields: `injection_type` (`"file"` / `"handler"`), `override_file`, `handler_script`, `handler_params` (or structured `injection: ParameterInjectionConfig`);
- `parameters`, `metrics`, `auditor`.

### 4.5 `optimize` (`OptimizeTaskConfig` / `NestedBisectionConfig`)
- `track: "auto" | "track1_basis" | "track2_bisection"` (default `"auto"`);
- `algorithm: str = "nested_bisection"`;
- `track1: Track1BasisConfig`: `mode` (`"direct"` / `"bisection"`), `cache_basis` (`True`), `sds_column`, `reserve_column`, `interpolation_method` (`"pchip"` / `"cubic"` / `"linear"`), `subgrid_nadir_refinement` (`True`), `relative_tolerance` (`1e-5`);
- `outer: OuterBisectionConfig`: `parameter` (`"I_S_0"`), `search_bounds: [low, high]` (`low < high`), `tolerance` (`1.0`), `max_iterations` (`15`), `threshold_source` / `reserve_column`, `target_metric`;
- `inner: InnerBisectionConfig`: `parameter` (`"Lambda"`), `search_bounds: [low, high]`, `tolerance` (`0.001`), `max_iterations` (`15`), `metric_name` (`"Required_TBR"`), `target_metric`.

---

## 5. `MetricConfig`, `SafetyAuditorConfig`, `visualizer` & `plugins`

### 5.1 `MetricConfig` & `TargetMetricConfig`
- **Core `evaluate` operators**: `peak_value`, `min`, `final_value`, `turning_point`, `doubling_time`, `startup_inventory`, `integral`, `mean`, `settling_time`, `bisection_search`.
- **Smoothing & Interpolation**: `smooth_window` (alias `cycle_period`), `smooth_method` (`"mean"` / `"median"`), `interpolate: bool = False`.
- **Bisection Fields**: `parameter_to_optimize` (alias `parameter`), `search_bounds` (alias `search_range`), `tolerance`, `max_iterations` (`15`), `target_metric: TargetMetricConfig` (`source`, `evaluate`/`operator`, `threshold`/`target_value`/`max_value`, `threshold_source`/`reserve_source`, `direction`).

### 5.2 `SafetyAuditorConfig` (`task.auditor`)
- `enabled: bool = False`, `warn_threshold_g: float = 0.5`, `kill_threshold_g: float = 50.0`, `tolerance: float = 1e-4`, `patterns: Dict[str, List[str]]`, `subsystems: List[str]`.
- Note: Use `"*.I?1?"` in `fnmatch` patterns to match bracketed Modelica arrays such as `sds.I[1]`. If enabled without `patterns.inventory`, the online auditor explicitly reports `status: "unconfigured"`.

### 5.3 `VisualizerConfig` & `ReportConfig`
- `VisualizerConfig`: `enabled: bool = True`, `host: str = "127.0.0.1"`, `port: int = 8080`, `launch_on_finish: bool = False`, `report: Optional[ReportConfig]`.
- `ReportConfig`: `enabled: bool = True`, `template: str = "executive_summary"` (`comprehensive_dossier`, `kpi_metrics`), `title`, `formats: List[str]` (`markdown` / `docx` / `pdf` / `html`), `output_dir: str = "reports"`, `sections`, `figures`, `ai_insight: Optional[AIInsightConfig]`.

### 5.4 `PluginsConfig` (`plugins`)
- `preprocess: List[PluginSpec]`, `simulation_engine: Optional[EngineSpec]` (`type`, `params`), `postprocess: List[PluginSpec]`.
- `PluginSpec`: `name` (auto-derived if omitted), `plugin` (built-in registry name), `script` (external `.py` file), `class` (`alias="class"`), `params: Dict[str, Any]`.
