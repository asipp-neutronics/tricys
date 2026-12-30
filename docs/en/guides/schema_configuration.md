# Schema 2.0 Configuration Guide

TRICYS V2.0 uses a declarative **Five-Pillar Schema 2.0** specification (`TricysV2Config` in `tricys/core/schema.py`) supporting both YAML and JSON, and deterministically compiles into an explicit three-stage execution graph (`compiled_pipeline.yaml`) via `tricys compile`. To pick an example by engineering goal, see the [Task Guides & Selection Overview](index.md); for the complete auto-generated Pydantic field catalog, see the [Auto-Generated Schema Dictionary](../reference/schema_auto_dictionary.md).

---

## 1. Overview of the Five Core Pillars

Schema 2.0 separates every simulation specification cleanly into five top-level pillars—**`model`**, **`scenario`**, **`task`**, **`plugins`**, and **`visualizer`**:

```yaml
version: "2.0"

model:
  fileName: "../example_model_single/example_model.mo"
  modelName: "example_model.Cycle"
  loadModel:
    - name: "Modelica"
      version: "4.0.0"
  cflags: "-O3"
  target: "gcc"

scenario:
  time_base: "second"         # Modelica model time unit: "second" or "hour"
  startTime: 0.0              # Start time (hours)
  stopTime: 2000.0            # Stop time (hours)
  stepSize: 0.5               # Output step (hours)
  method: "dassl"             # dassl | ida | cvode | rungekutta
  tolerance: 1.0e-6
  outputFormat: "csv"
  variableFilter: "time|sds.I[1]|blanket.I[1]"

task:
  type: "simulate"            # simulate | sweep | sensitivity | cosim | optimize
  parameters: {}
  metrics: {}

plugins:
  preprocess: []
  postprocess: []

visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    formats: ["markdown", "docx", "pdf"]
```

---

## 2. Detailed Field Reference for the Five Pillars

### 2.1 `model`: Physical Model & Compiler Toolchain (`ModelConfig`)

Defines the Modelica source entry, top-level class, library dependencies, and C compiler flags:

| Field | Type | Default | Required | Description |
| :--- | :---: | :--- | :---: | :--- |
| `fileName` | `str` | — | Yes | Path to `.mo` source file or `package.mo` (relative to config or absolute) |
| `modelName` | `str` | — | Yes | Fully qualified Modelica class name (e.g., `example_model.Cycle`) |
| `loadModel` | `list` | `[]` | No | Library dependencies, as `{ name: "Modelica", version: "4.0.0" }` or shorthand `"Modelica"` |
| `cflags` | `str` | `""` | No | C compiler optimization flags (e.g., `"-O3"`) |
| `target` | `str` | `"gcc"` | No | Target compiler toolchain (`"gcc"` or `"msvc"`) |

---

### 2.2 `scenario`: Simulation Horizon, Time Base & Solver (`ScenarioConfig`)

Controls simulation horizon, explicit time-base governance, numerical solver settings, and dynamic `.foc` pulse injection:

| Field | Type | Default | Required | Description |
| :--- | :---: | :--- | :---: | :--- |
| `stopTime` | `float` | — | Yes | Stop time (**always in hours `h`**, must be `> 0`) |
| `startTime` | `float` | `0.0` | No | Start time (hours `h`) |
| `stepSize` | `float` | `1.0` | No | Communication output step (hours `h`); alternative to `numberOfIntervals` |
| `time_base` | `enum` | `"second"` | Recommended | Modelica authoring unit: `"second"` (auto-scales hour inputs ×3600 for OMC) or `"hour"` (legacy 1:1 pass-through) |
| `numberOfIntervals` | `int` | `null` | No | Total communication intervals (alternative to `stepSize`) |
| `method` | `str` | `"dassl"` | No | OpenModelica solver: `dassl` (default stiff BDF), `ida`, `cvode`, `rungekutta` |
| `tolerance` | `float` | `1.0e-6` | No | Relative integration tolerance (tighten to `1e-8–1e-10` for high-precision verification) |
| `outputFormat` | `str` | `"csv"` | No | Per-job solver output format (`csv` or `mat`) |
| `variableFilter` | `str` | `".*"` | Recommended | Signal filter reducing I/O footprint (e.g., `"time|sds.I[1]|blanket.I[1]"`) |
| `simflags` | `str` | `""` | No | Additional runtime flags passed to compiled Modelica executables |
| `pulse` | `PulseConfig` | `null` | No | Dynamic pulse schedule block: `foc_file`, `target_component`, `strategy` (`"table"` / `"array"`), `power_scale`, `variable_mapping` |

---

### 2.3 `task`: Scientific Computation Task (`TaskTypeUnion`)

`task.type` is a strict discriminated union accepting only five scientific task types (non-computation actions such as `parse` or `visualize` are rejected at validation time):

| `task.type` | Role | Common Fields | Task-Specific Key Fields |
| :--- | :--- | :--- | :--- |
| **`simulate`** | Single-run transient or single-point bisection | `parameters`, `metrics`, `auditor`, `parallel` | Optional `optimization` (nested dual-track optimization block) |
| **`sweep`** | Multi-case list or Cartesian grid batch sweep | `parameters`, `metrics`, `auditor`, `parallel`, `max_workers` | `parameters` (list of case dicts or param lists) or `grid`, plus optional per-case `optimization` |
| **`sensitivity`** | SALib global sensitivity & uncertainty quantification | `parameters` (bounds/distributions), `metrics`, `auditor`, `parallel`, `max_workers` | `method` (`sobol` / `latin` / `morris`), `samples` (base `N`, default `128`), `seed` |
| **`cosim`** | Heterogeneous multi-scale co-simulation | `parameters`, `metrics`, `auditor` | `mode` (`offline_table` / `online_step` / `parameter_injection`), `subsystems[]` (`target`, `instance`, `solver`, `handler_script_path`, `handler_function`, `local_mass_control`, `shadow_fmu_fallback`; `substitute_model` & `substitute_file` mandatory **only** in `parameter_injection`) |
| **`optimize`** | Standalone dual-track inverse self-sufficiency | `parameters`, `metrics`, `auditor`, `parallel` | `track` (`auto` / `track1_basis` / `track2_bisection`), `algorithm` (`nested_bisection`), `track1`, `outer`, `inner` |

!!! note "Task-Level Mass Auditing (`task.auditor`)"
    Every task type supports `task.auditor` (`SafetyAuditorConfig`) for offline or online mass-conservation auditing; see [06 Mass Conservation Audit](example_06.md) and [Auditing & Ontology](../theory/auditing_and_ontology.md).

---

### 2.4 `plugins`: Microkernel Lifecycle Hooks (`PluginsConfig`)

Mounts built-in or custom external Python plugins declaratively without modifying TRICYS core code (see [07 Custom Plugins & Semantic Bus](example_07.md)):

| Field | Type | Default | Description |
| :--- | :---: | :--- | :--- |
| `preprocess` | `list[PluginSpec]` | `[]` | Preprocessing hooks executed prior to simulation |
| `simulation_engine` | `EngineSpec` | `null` | Override default simulation engine (`type`: `standard` / `slurm_cluster`, plus `params`) |
| `postprocess` | `list[PluginSpec]` | `[]` | Postprocessing hooks executed after simulation (custom alarms, exporters) |

Each `PluginSpec` accepts `name` (auto-inferred if omitted), `plugin` (built-in name such as `mass_conservation`), `script` (external `.py` script path validated by the AST sandbox), `class` (plugin class name), and `params` (key-value dictionary).

---

### 2.5 `visualizer`: Interactive Explorer & Report Engine (`VisualizerConfig`)

Controls post-run HDF5 dashboard launching and automated multi-format report delivery (see [HDF5 Explorer](../platform/hdf5_explorer.md)):

| Field | Type | Default | Description |
| :--- | :---: | :--- | :--- |
| `enabled` | `bool` | `true` | Enable visualization and report pillar |
| `host` / `port` | `str` / `int` | `"127.0.0.1"` / `8080` | Dashboard bind host and port |
| `launch_on_finish` | `bool` | `false` | Auto-open tokenized HDF5 Explorer URL upon completion (keep `false` in headless batch runs) |
| `report` | `ReportConfig` | `null` | Embedded report generator: `enabled`, `template` (`executive_summary` / `comprehensive_dossier` / `kpi_metrics`), `title`, `formats` (`markdown` / `docx` / `pdf` / `html`), `output_dir`, `sections`, `figures`, `ai_insight` (`enabled` / `focus_areas` / `provider`) |

---

## 3. Built-in `task.metrics` Operators & Smoothing Options

Declare each metric using block-style YAML under `task.metrics` (`MetricConfig`):

- **Core Operators (`evaluate`)**:
  - `peak_value` / `max` / `min_value`: Maximum or minimum inventory over the horizon;
  - `final_value`: End-of-horizon value at `stopTime`;
  - `startup_inventory`: Minimum startup tritium loading required to avoid depletion;
  - `turning_point`: Time at which SDS transitions from net depletion to net accumulation;
  - `doubling_time`: Time required to double the initial tritium inventory;
  - `integral` / `mean` / `settling_time`: Integrated accumulation, time average, and settling horizon;
  - `bisection_search`: Closed-loop root-finding over a target parameter (e.g., `blanket.TBR`) to satisfy `target_metric`.
- **Pulse Smoothing & Threshold Options**:
  - `smooth_window` (alias `cycle_period`) & `smooth_method` (`mean` / `median`): Smooths high-frequency pulse sawtooth curves before detecting minima or doubling times;
  - `threshold` / `threshold_source`: Constant reserve floor or Modelica dynamic threshold signal;
  - `interpolate` (`bool`): Enables sub-step linear interpolation for threshold crossings.

---

## 4. Dual-Track Validation & `compiled_pipeline.yaml` Format

TRICYS lowers declarative Schema 2.0 configs into an explicit three-stage `pipeline` DAG via `tricys compile`:

```bash
# 1. Validate Schema 2.0 types, co-sim guardrails & plugin paths
tricys validate -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml

# 2. Lower the Five Pillars into an explicit compiled_pipeline.yaml DAG
tricys compile \
  -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml \
  -o compiled_pipeline.yaml
```

### 4.1 Real `compiled_pipeline.yaml` Output (Compiled from Example 01)

Running `tricys compile` on Example 01 produces a canonical four-key `pipeline` document (`name`, `preprocessing`, `simulation`, `postprocessing`):

```yaml
pipeline:
  name: CompiledExplicitPipeline

  # Stage 1: Preprocessing chain (isolated workspace, job matrix & compile-once binary)
  preprocessing:
    - name: setup
      params:
        package_path: ../example_model_single/example_model.mo
        model_name: example_model.Cycle
        parameters:
          - name: Case_1_Direct_DT_Baseline
            blanket.TBR: 1.1
            plasma.fb: 0.05
          - name: Case_2_LowBurnup_Conservative
            blanket.TBR: 1.08
            plasma.fb: 0.03
          - name: Case_3_Advanced_High_Breeding
            blanket.TBR: 1.22
            plasma.fb: 0.08
        task_type: sweep
    - name: compiler
      params:
        package_path: ../example_model_single/example_model.mo
        model_name: example_model.Cycle

  # Stage 2: Simulation execution engine (standard / offline_table / online_step / param_inject)
  simulation:
    name: standard
    params:
      stop_time: 2000.0
      step_size: 0.5
      time_base: second
      solver: dassl
      variable_filter: time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]|i_iss.I[1]
      parallel: true
      max_workers: 8

  # Stage 3: Postprocessing chain (Kahn-sorted so storage always precedes downstream consumers)
  postprocessing:
    - name: storage
      params:
        metrics_definition:
          peak_inventory:
            source: sds.I[1]
            evaluate: peak_value
          final_inventory:
            source: sds.I[1]
            evaluate: final_value
          startup_inventory:
            source: sds.I[1]
            evaluate: startup_inventory
    - name: report
      params:
        report_config:
          enabled: true
          title: TRICYS Multi-Case Parameter Sweep & Tritium Self-Sufficiency Report
          formats:
            - markdown
            - docx
            - pdf
```

### 4.2 Mapping from the Five Pillars to `compiled_pipeline.yaml`

| `compiled_pipeline.yaml` Section | Source Pillars | Automatic Inference Rules |
| :--- | :--- | :--- |
| `pipeline.preprocessing` | `model` + `task.parameters` + `scenario.pulse` + `plugins.preprocess` | Always mounts `setup`; inserts `foc` when `.foc` is configured; appends `compiler` for parallel `sweep`/`sensitivity`/`optimize`; appends `interceptor` for `offline_table` |
| `pipeline.simulation` | `scenario` + `task.type` / `task.mode` + `plugins.simulation_engine` | Dispatches hour-based scenario settings & `time_base` to `standard`, `offline_table`, `online_step`, `param_inject`, or `OptimizationEngine` |
| `pipeline.postprocessing` | `task.metrics` + `task.auditor` + `visualizer.report` + `plugins.postprocess` | Mounts `storage` (HDF5 persistence + metric extraction), then Kahn-sorts `sensitivity_analysis`, `safety`, custom `script` plugins, and `report` |

- **When to edit `compiled_pipeline.yaml` directly**: Maintain concise Five-Pillar YAML for everyday workflows; use `tricys run -c compiled_pipeline.yaml` when you need **explicit fine-grained ordering between `storage`, custom plugins, and `report`, per-plugin debug parameters, or a frozen execution graph for archival peer review**.

!!! tip "Always Introspect Before Configuring"
    Before writing `variableFilter` or `task.parameters`, run `tricys model inspect <mo> <ModelName> --json` to extract exact variable names from the Modelica source.
