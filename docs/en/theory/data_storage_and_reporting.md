# Data Storage, Visualization & Reporting

Downstream of the [Microkernel Pipeline & DAG Compiler](software_engineering.md), TRICYS V2.0 unifies the post-simulation lifecycle through a **5-key HDF5 hierarchical store + SQLite parameter catalog**, a **three-client interactive visualization stack**, and a **four-stage task-aware automated engineering report pipeline**.

---

## 1. Unified HDF5 & SQLite Data Storage Contracts

### 1.1 Five-Key HDF5 Hierarchical Schema (`tricys/utils/hdf5_schema.py` & `storage_plugin.py`)
All multi-case sweep and sensitivity outputs persist into a single portable PyTables HDF5 store organized under five standardized keys:

| HDF5 Key | Schema & Payload | Downstream Consumers |
| :--- | :--- | :--- |
| **`/config`** | Normalized full simulation config snapshot (JSON-serialized) | Report traceability, reproducibility audit, `archive`/`unarchive` |
| **`/jobs`** *(backward-compatible `/jobs_metadata`)* | Parameter matrix (`job_id` and swept parameter columns) | Dash filters, SALib sensitivity indexing, SQLite sync |
| **`/results`** | `job_id`-indexed multi-variable trajectory table (PyTables out-of-core `where` queries) | Millisecond `static_alarm.py` scans, Dash slicing, report plots |
| **`/summary`** | Per-case scalar metrics table (auto-normalized via `normalize_summary_df` for long/wide formats) | Optimization summaries, Sobol targets, engineering deliverables |
| **`/log`** | Captured run logs and warnings (`MemoryLogHandler`) | Web console log replay & troubleshooting |

### 1.2 SQLite Parameter Catalog (`tricys/utils/sqlite_utils.py`)
Via `create_parameters_table` and `update_sweep_values_in_db`, TRICYS maintains model-wide parameter metadata and sweep indices powering rapid search and form-based editing in the Web backend (`tricys_backend`).

---

## 2. Three-Client Interactive Visualization & Decoupled Context Tokens

The All-in-One container exposes three specialized interfaces behind its Nginx gateway:

| Client Interface | Modules & Stack | Gateway Path / Port | Engineering Role |
| :--- | :--- | :---: | :--- |
| **Industrial Web Console** | `tricys_visual` (Vue 3 + Vite) + `tricys_backend` (FastAPI + SQLite + WebSocket) | `/` (`:8080`) · `/api/` (`:8000`) | Model library management, parameter forms, live WebSocket logs, and multi-project lifecycle |
| **Digital Twin Dashboard** | `tricys_goview` + `/api/v2/goview` protocol | `/goview/` (`:8080`) · standalone `:3020` | Low-code reactor telemetry screens mapping live breeding, storage, and blanket status |
| **HDF5 Scientific Explorer** | `tricys/visualizer/` (`Dash + Plotly + PyTables`) | `/hdf5/` (`:8080`) · standalone `:8050` | Interactive multi-case HDF5 trajectory overlays, slicing, and metric inspection |

- **Decoupled Context Tokens (`tricys/visualizer/context.py`)**: The Web backend issues short-lived context tokens (`create_context_reference` / `issue_context_token`, persisted under `/data/hdf5_contexts`) so Dash mounts specific HDF5 datasets on demand without global file-path collisions across concurrent users or runs.

---

## 3. Task-Aware Four-Stage Automated Report Pipeline (`tricys/visualizer/report/`)

To turn large simulation campaigns into review-ready deliverables automatically, `tricys/visualizer/report/` implements a four-stage report generator:

```mermaid
flowchart LR
    H5[("HDF5 Store<br>(/config,/jobs,/results,/summary)")] --> Fig["figures.py (1,701 lines)<br>300 DPI Publication Plots<br>Trajectories / Minima / Subsystems / GSA"]
    H5 --> Tpl["templates.py (1,570 lines)<br>Task-Aware Template Router<br>simulate / sweep / gsa / cosim / opt"]
    Tpl --> AI["ai_insight.py (Optional)<br>AIInsightConfig Physical Synthesis"]
    Fig & Tpl & AI --> Exp["exporter.py (839 lines)<br>Export Markdown / DOCX / PDF"]
```

- **Task-Aware Template Routing (`templates.py`)**: `get_recommended_template_for_task` selects structured templates tailored to `simulate`, `sweep`, `sensitivity`, `cosim`, and `optimize` (including FOC summaries via `format_foc_scenario_overview`, safety audit tables, and node flow-balance matrices);
- **Unified Time Scaling & Publication Plotting (`figures.py`)**: `resolve_plot_time_scale` aligns hour/day/year axes consistently across trajectory plots, storage-minimum comparisons, subsystem holdup charts, and sensitivity bar charts;
- **Tri-Format Delivery (`exporter.py`)**: `ReportExporter` emits **Markdown** (version-control friendly), **DOCX** (editable review draft), and **PDF** (archival deliverable) from a single structured dataset, with optional physical-insight synthesis via `AIInsightConfig` (`ai_insight.py`).
