# Microkernel Pipeline & DAG Compiler

From a software engineering perspective, TRICYS V2.0 addresses three structural bottlenecks in multi-physics fusion simulation: **fragmented solver environments**, **nested concurrency deadlocks and brittle plugin coupling**, and **unindexed multi-case output sprawl**. This page details the unified container base, declarative Schema 2.0-to-DAG compilation, and deadlock-free parallel execution. Continue to [Data Storage, Visualization & Reporting](data_storage_and_reporting.md) for HDF5/SQLite storage, dashboards, and automated report generation, or [Plugin Sandbox & Agent Self-Healing](platform_services_and_agent.md) for AST security and AI Agent closed-loop tooling.

---

## 1. Layered Full-Stack All-in-One Container Architecture (`tricys_allinone`)

Replacing legacy cross-container TCP server setups, V2.0 packages the entire scientific stack onto the official `dolfinx/dolfinx:v0.9.0` base image (`docker/dockerfiles/Dockerfile`):

```mermaid
flowchart TB
    subgraph Host["Host Development Layer (IDE / Git)"]
        Code["Source Code · .mo Models · Schema 2.0 YAML"]
    end

    subgraph Container["tricys_allinone Unified Container (Non-Root appuser UID 1000)"]
        subgraph Web["Gateway & Interactive Services (Nginx :8080 / :3020)"]
            UI["Vue 3 Console (/) · GoView Dashboard (/goview/) · Dash HDF5 (/hdf5/)"]
            API["FastAPI + Uvicorn + WebSocket (:8000)"]
        end
        subgraph Kernel["TRICYS V2.0 Microkernel (tricys/workflow/)"]
            Schema["Schema 2.0 Pydantic DTOs + PipelineBuilder (Kahn DAG)"]
            Pre["Preprocessing Plugins<br>(setup · foc · interceptor · compiler)"]
            Eng["4 Simulation Engines<br>(standard · offline_table · online_step · param_inject)"]
            Post["Postprocessing Plugins<br>(storage · safety · sensitivity · report)"]
            Schema --> Pre --> Eng --> Post
        end
        subgraph Solvers["Pre-Installed Physics Kernels (Shared Python / Memory Space)"]
            OMC["OpenModelica 1.27 + OMSimulator<br>Offline MSL 3.2.3 / 4.0.0 / 4.1.0"]
            Multi["FESTIM 2.0 (DOLFINx 0.9.0) · DWSIM 9.0.5 (.NET 8)<br>CasADi / h2iso · FMPy · PathSim · SciPy"]
        end
        Store[("Unified Data Storage<br>HDF5 (/config,/jobs,/results,/summary,/log) + SQLite")]
    end

    Code <-->|"Live Bind-Mount /workspace/tricys"| Kernel
    UI <--> API
    API --> Kernel
    Eng <--> Solvers
    Post --> Store
    Store --> UI
```

### Cross-Platform Governance & Isolation
- **Live Bind-Mount & Non-Root Ownership**: Edits to Python code, `.mo` libraries, or YAML configs on the host immediately propagate into `/workspace/tricys` without rebuilding; running as `-u appuser` (UID 1000) prevents root-owned artifact pollution on the host filesystem.
- **Cross-Platform Encoding & Job Sandboxing**: `tricys/main.py` enforces `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` on Windows startup; concurrent jobs execute inside isolated `temp/job_<id>` copies and never mutate user source `.mo` models.

---

## 2. Schema 2.0 Declarative Contract & DAG Inference (`tricys/workflow/builder.py`)

`TricysV2Config` (`tricys/core/schema.py`, 34 Pydantic DTOs) distills simulation intent into `version`, `model`, `scenario`, `task` (discriminated union across `simulate` / `sweep` / `sensitivity` / `cosim` / `optimize`), `visualizer`, and optional `plugins`. It retains 100% V1 JSON compatibility (`is_v2_config()`) while deterministically lowering to explicit `pipeline` DAGs via `tricys compile -c <cfg>`.

### `PipelineBuilder._build_by_inference` Lowering Rules

| Declarative Task Pattern | Auto-Attached Preprocessing | Routed Simulation Engine | Auto-Attached Postprocessing |
| :--- | :--- | :--- | :--- |
| **`simulate` / `sweep` (serial)** | `setup` (+ `foc` if `pulse.foc_file` is set) | `standard` | `storage` $\to$ `metric` $\to$ `safety` (opt.) $\to$ `report` (opt.) |
| **`sweep` / `sensitivity` (parallel)** | `setup` $\to$ `foc` (opt.) $\to$ `compiler` (compile once) | `standard` (precompiled worker pool) | `storage` $\to$ `sensitivity_analysis` (if GSA) $\to$ `safety` $\to$ `report` |
| **`cosim` (`offline_table`)** | `setup` $\to$ `interceptor` | `offline_table` | `storage` $\to$ `safety` $\to$ `report` |
| **`cosim` (`online_step`)** | `setup` | `online_step` (SSP/FMU + resilience wrappers) | `storage` $\to$ `safety` $\to$ `report` |
| **`cosim` (`parameter_injection`)** | `setup` | `param_inject` (pre-solve + swap + override) | `storage` $\to$ `safety` $\to$ `report` |
| **`optimize` (`track1`/`track2`/`auto`)** | `setup` $\to$ `compiler` | `OptimizationEngine` (Track 1/2 router) | `storage` $\to$ `report` |

---

## 3. Three-Stage Microkernel, Stable Kahn Sort & Anti-Deadlock Concurrency

### 3.1 Unidirectional State Context (`PipelineContext`)
`WorkflowPipeline` (`tricys/workflow/pipeline.py`) advances strictly through **Preprocessing $\to$ Simulation Engine $\to$ Postprocessing**, passing compiled binaries, parameter matrices (`jobs_df`), per-case `SimulationJobResult` objects, and the HDF5 path (`results_store_path`) via strongly typed `PipelineContext` (`tricys/workflow/context.py`), eliminating hidden global state.

### 3.2 Stable Kahn DAG Topological Sort (`sort_plugins_by_dependency`)
`PipelineBuilder.sort_plugins_by_dependency` inspects every plugin's `requires` / `produces` and `PluginMetadata.input_requirements` / `output_artifacts` to build a directed dependency graph sorted via a **declaration-order-preserving Kahn algorithm**:

- Guarantees `storage` (producing `results_store_path`, `hdf5`, `simulation_results`) always executes ahead of `safety`, `sensitivity_analysis`, `report`, and custom user postprocessors;
- Logs a warning and safely falls back to original order if a cycle is detected;
- Any job failure raises `JobExecutionError`, forcing a non-zero CLI exit code (`1`) so partial sweep losses never pass silently.

### 3.3 Single-Layer Anti-Deadlock Concurrency (`tricys/utils/concurrency_utils.py`)
Whenever outer `sweep` or `sensitivity` tasks spawn worker pools, `get_safe_max_workers` caps inner thread counts and nested subprocess depth to `1`, eliminating cross-platform Windows/Linux nested multiprocessing deadlocks, OpenModelica temp-dir races, and memory exhaustion.
