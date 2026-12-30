# CLI Protocol Reference

TRICYS V2.0 provides a unified, machine-readable command-line interface `tricys` (equivalent to `python -m tricys.main`) built for both human engineers and AI Coding Agents. On Windows, the CLI enforces `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` on startup to guarantee consistent encoding across OpenModelica subprocesses, configs, and generated reports.

---

## 1. Command Reference Overview

| Command | Purpose | Key Flags & Machine-Readable Output |
| :--- | :--- | :--- |
| `tricys run -c <cfg>` | Execute a Schema 2.0 (or V1-compatible) task (`simulate`, `sweep`, `sensitivity`, `cosim`, `optimize`) | `--diagnose`, `--enhanced`, `--turbo`, `--csv` |
| `tricys validate -c <cfg>` | Statically validate Schema 2.0 syntax, field types, and plugin safety | Exit `0` on valid config; structured error on `stderr` |
| `tricys compile -c <cfg>` | Compile declarative Schema 2.0 1:1 into an explicit DAG `pipeline` | `-o <file>`, `--json` |
| `tricys model review <mo\|package.mo> <Model>` | Static & live compiler audit (3-track SI time base, conservation, init, SSP, `checkModel`) | `--aux-file <dep.mo>`, `--profile standard\|ssp`, `--omc-check`, `--json`, `--patch-output <file>`, `--apply-patch` |
| `tricys model inspect <mo\|package.mo> <Model>` | Multi-file & `extends` deep introspection of parameters, categorized inventories & flows | `--aux-file <dep.mo>`, `--json`, `-o <file>` |
| `tricys parse <mo> <Model>` | Parse a Modelica model and emit parameter metadata as JSON | Scriptable parameter extraction |
| `tricys plugin list` | List all registered preprocess, engine, and postprocess plugins & aliases | `--json` (capability manifest) |
| `tricys plugin info <name>` | Inspect metadata, input requirements, artifacts, and parameter schema | `--json` |
| `tricys plugin scaffold <name>` | Generate a compliant plugin template using Semantic Bus & `PipelineContext` | `--category postprocess\|preprocess`, `-o <file.py>` |
| `tricys plugin test <target>` | Millisecond in-memory mock sandbox test (including AST security check) | `--class-name <Cls>`, `--json` |
| `tricys example` | Interactive/headless runner for the 12 official V2.0 examples | `--list`, `--run <id>`, `--no-vis`, `--validate` |
| `tricys visualize` / `hdf5` | Launch the interactive Dash/Plotly HDF5 results explorer | Accepts store path, `--host`, `--port` |
| `tricys archive <timestamp>` | Pack a simulation run directory into a portable `.zip` archive | Archives outputs, configs, and reports |
| `tricys unarchive <zip>` | Restore an archived simulation run | Extracts run directory cleanly |
| `tricys basic` / `analysis` / `cosim` | Legacy V1.x backward-compatible commands | `-c <cfg.json>`, `--csv` (`analysis retry <ts>` retries AI insights) |

---

## 2. Core Subcommands in Detail

### 2.1 `tricys run` (Unified Execution Entrypoint)

```bash
tricys run -c <config.yaml|yml|json> [--enhanced] [--turbo] [--csv] [--diagnose]
```

- **`-c, --config <path>`**: Path to configuration file; if omitted, probes `config.yaml`, `config.yml`, and `config.json` in the current directory.
- **`--enhanced`**: Enables parallel execution (`task.parallel = true` for V2; `execute_mode = "enhanced"` for V1).
- **`--turbo`**: Enables parallel execution and sets `task.max_workers` to `os.cpu_count()`.
- **`--csv`**: Exports simulation trajectories to CSV after execution.
- **`--diagnose`**: Wraps execution inside `DiagnosticsBarrier`, classifying failures into structured `diagnostics.json` and exiting non-zero (see [4-Tier Self-Healing & Diagnostics](self_healing_tree.md)).

!!! note "Strict Failure Propagation"
    If any job in a run, sweep, or co-simulation fails, the engine raises `JobExecutionError` and exits non-zero, preventing silent partial-result false greens.

### 2.2 `tricys model` (Anti-Hallucination Introspection & Live Compiler Review)

```bash
# 1. Static + live compiler audit (supports directory package.mo, --aux-file, --profile ssp, --omc-check)
tricys model review path/to/model.mo MyPkg.Cycle --omc-check --json
tricys model review path/to/pkg/package.mo MyPkg.Cycle --aux-file dep.mo --profile ssp --omc-check --json
tricys model review path/to/model.mo MyPkg.Cycle --patch-output fix.patch
tricys model review path/to/model.mo MyPkg.Cycle --apply-patch

# 2. Deep multi-file symbol introspection (recommended before authoring YAML configs)
tricys model inspect path/to/model.mo MyPkg.Cycle [--aux-file dep.mo] --json -o model_schema.json
```

- `model review --json` emits `model_name`, `status` (`PASS` / `WARNING` / `FAIL`), `summary`, and `findings` (covering 3-track SI time base, `FROZEN_BASELINE_MODEL` notices, and `--omc-check` equation/variable balance `OMC_CHECK_PASSED/FAILED`).
- `model inspect --json` recursively resolves `extends` chains and emits verified `parameters`, `inventories` (with `category` and `fixed` metadata), `flow_rates`, and `experiment`.

### 2.3 `tricys plugin` (Plugin Lifecycle Toolchain)

```bash
# Query built-in 4 preprocess plugins, 4 engines, and 6 postprocess plugins
tricys plugin list --json

# Inspect parameter schema and artifacts of a specific plugin
tricys plugin info safety --json

# Scaffold and mock-test a custom plugin in milliseconds (no OpenModelica needed)
tricys plugin scaffold tritium_kpi --category postprocess -o plugins/tritium_kpi.py
tricys plugin test plugins/tritium_kpi.py --json
```

### 2.4 `tricys validate` & `tricys compile`

```bash
# Validate Schema 2.0 syntax and constraints
tricys validate -c run_case.yaml

# Lower Schema 2.0 1:1 into an explicit DAG pipeline (YAML or JSON)
tricys compile -c run_case.yaml -o compiled_pipeline.yaml
tricys compile -c run_case.yaml --json
```

---

## 3. Exit Code Contract

| Exit Code | Meaning | Typical Conditions |
| :---: | :--- | :--- |
| **`0`** | Success | Validation passed, all jobs & postprocessing succeeded, or query command completed |
| **`1`** | Failure | Schema validation failure, AST security violation, compile/solver error, `JobExecutionError`, or `--diagnose` interception |
