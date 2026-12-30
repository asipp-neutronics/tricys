---
hide:
  - navigation
---

# Getting Started

This guide covers TRICYS V2.0 **environment deployment**, your **first closed-loop plant simulation**, **result inspection & web dashboards**, and **backward-compatible V1-to-V2 migration**. Every core workflow runs cleanly in headless terminals (`OMEdit` GUI is optional).

---

## 1. Environment Setup & Deployment Paths {#setup}

TRICYS V2.0 supports containerized, local, and HPC batch deployments. The **All-in-One Docker container** (`tricys_allinone`) is strongly recommended to eliminate cross-platform C compiler, Modelica Standard Library (MSL), and external solver dependency drift.

| Deployment Path | Best For | Bundled Multi-Physics Solvers | GUI (`OMEdit` / Web) | Recommendation |
| :--- | :--- | :--- | :--- | :---: |
| **Docker All-in-One** | Most researchers, co-simulation (DWSIM/FESTIM), full-stack UI | All pre-installed (`h2iso` mounted on demand) | Native (WSLg/X11 + Web `:8080`) | **Primary** |
| **HPC Apptainer / Singularity** | Rootless Linux clusters & large batch parameter sweeps | Full solver stack from the same OCI image | Headless batch (`--no-vis`) | HPC / Batch |
| **Local Python + OpenModelica** | Pure 0D modeling, unit tests, lightweight development | OpenModelica only (no DWSIM/FESTIM) | Local `OMEdit` | Local Dev |

=== "Docker All-in-One (Recommended)"

    **Prerequisites**: Docker Engine + Docker Compose v2 *(optional for `OMEdit` GUI: Windows 11 WSLg or Linux X11)*.

    ```bash
    # 1. Clone the repository (companion benchmarks live in the standalone sibling tricys_benchmarks repo)
    git clone https://github.com/asipp-neutronics/tricys.git
    cd tricys

    # 2. Pull the official image and start the full stack; wait until status is healthy
    docker pull ghcr.io/asipp-neutronics/tricys:latest
    docker compose up -d
    docker compose ps

    # 3. Always enter as non-root appuser (UID 1000) to keep host file ownership clean
    docker exec -it -u appuser tricys_allinone bash
    ```

    !!! tip "Live Bind-Mount & Pre-Installed Multi-Physics Stack"
        The host workspace is live-mounted at `/workspace/tricys` so edits to `.py`/`.mo`/`.yaml` take effect immediately. The image bundles **OpenModelica 1.27.2** (offline MSL `3.2.3/4.0.0/4.1.0`), **FESTIM 2.0 / DOLFINx 0.9.0** (`/dolfinx-env/bin/python3`), **DWSIM 9.0.5 + .NET 8** (`/usr/local/lib/dwsim`), and **FMPy / PathSim / SciPy**; optional **`h2iso`** can be placed at `../h2iso` (mounted read-only via `H2ISO_PATH` in `docker-compose.yml`, or `H2ISO_ROOT` in `tricys_benchmarks` scripts).

=== "Local Python + OpenModelica"

    For native unit tests or pure-0D OpenModelica workflows (requires **Python `>= 3.10`** and **OpenModelica `>= 1.27`** with `OMPython >= 4.0.0` and `OMSimulator`):

    ```bash
    pip install -e ".[dev,docs]"
    tricys --help
    ```

    !!! note "External Co-Simulation Solvers"
        **FESTIM 2.0/DOLFINx** and **DWSIM 9.0.5 (.NET 8)** are pre-integrated in `tricys_allinone` and are not installed automatically by `pip install -e .`.

=== "HPC Cluster (Apptainer + Slurm)"

    On rootless Linux HPC clusters, convert the official OCI image into a read-only `.sif` container and submit headless batch sweeps:

    ```bash
    # Pull and convert on a login node
    apptainer pull tricys_latest.sif docker://ghcr.io/asipp-neutronics/tricys:latest
    ```

    ```bash title="submit_tricys_sweep.sbatch"
    #!/bin/bash
    #SBATCH --job-name=tricys_sweep
    #SBATCH --nodes=1
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=16
    #SBATCH --time=02:00:00
    #SBATCH --output=logs/%x_%j.out

    module purge
    module load apptainer/1.3   # Adjust to your cluster's module name

    export TMPDIR="${SLURM_TMPDIR:-/tmp}"
    mkdir -p logs "$TMPDIR/tricys_run"

    apptainer exec \
      --bind "$PWD:/workspace/tricys" \
      --bind "$TMPDIR/tricys_run:/tmp" \
      "$PWD/tricys_latest.sif" \
      tricys run -c /workspace/tricys/my_sweep.yaml --turbo --diagnose
    ```

    !!! tip "Cluster I/O Recommendation"
        Stage `temp/` and intermediate directories on fast node-local scratch (`$SLURM_TMPDIR`) and narrow `scenario.variableFilter` to required signals to avoid shared-filesystem bottlenecks.

---

## 2. 5-Minute Quick Start (Minimal Example & Built-In Cases) {#quickstart}

### 2.1 Minimal Closed-Loop Example

Save this Schema 2.0 configuration as `quickstart_cycle.yaml` at the repository root to simulate a 2,000-hour closed-loop tritium fuel cycle in under 10 seconds:

```yaml
version: "2.0"
model:
  fileName: "tricys/example/example_data/example_model_single/example_model.mo"
  modelName: "example_model.Cycle"
scenario:
  time_base: "second"         # Modelica model uses SI seconds; YAML inputs are in hours (h)
  stopTime: 2000.0            # 2,000 h (~83.3 days)
  stepSize: 0.5               # 0.5 h output step
  method: "dassl"
  variableFilter: "time|sds.I[1]|blanket.I[1]"
task:
  type: "simulate"
  parameters:
    blanket.TBR: 1.10         # Tritium Breeding Ratio
    plasma.fb: 0.05           # Plasma burn fraction
  metrics:
    peak_inventory:
      source: "sds.I[1]"
      evaluate: "peak_value"
    final_inventory:
      source: "sds.I[1]"
      evaluate: "final_value"
    startup_inventory:
      source: "sds.I[1]"
      evaluate: "startup_inventory"
visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    formats: ["markdown"]
```

```bash
# 1. Statically validate Schema 2.0 syntax & types (exit code 0)
tricys validate -c quickstart_cycle.yaml

# 2. Execute with the 4-tier self-healing diagnostics barrier
tricys run -c quickstart_cycle.yaml --diagnose
```

#### Expected Outputs & Numerical Sanity Check

Verify your environment against these measured reference outputs on `example_model.Cycle` (exit code `0`):

| Verification Metric (`results/summary_metrics.csv`) | Reference Value | Unit | Physical Meaning |
| :--- | ---: | :---: | :--- |
| `peak_inventory` (`sds.I[1]` peak) | **`3000.00`** | `g` | Initial storage loading $I_S^0$ |
| `SDS` Nadir $I_{\min}$ | **`986.84`** | `g` | Reached at turning point $t_m = 109.0\ \text{h}$ |
| `startup_inventory` (startup deficit $I_0 - I_{\min}$) | **`2013.16`** | `g` | Dynamic start-up depletion to avoid exhaustion |
| `final_inventory` (at $2000\ \text{h}$) | **`2566.14`** | `g` | Net accumulation recovery past turning point |
| `blanket.I[1]` (at $2000\ \text{h}$) | **`235.17`** | `g` | Breeding blanket dynamic holdup equilibrium |

![2000 h Minimal Example Plant Tritium Inventory Trajectory](../assets/images/mwe_cycle_output.png)

### 2.2 Run the 12 Built-In Industrial Examples

```bash
# List and validate all 12 official V2.0 examples
tricys example --list
tricys example --validate

# Run Example 01 (multi-case sweep; prints an interactive visualizer URL on completion)
tricys example --run 1
```

=== "Headless / Batch Mode"

    ```bash
    # Skip interactive visualizer; emit HDF5, CSV, and tri-format reports only
    tricys example --run 1 --no-vis
    ```

=== "Direct CLI + Self-Healing Diagnostics"

    ```bash
    tricys run \
      -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml \
      --diagnose
    ```

---

## 3. Outputs, Reports & Full-Stack Web Services {#outputs}

Each completed run writes:

- **HDF5 Store & Summary CSV**: Parameter matrix under `/jobs`, trajectories under `/results`, and extracted KPIs (`peak_inventory`, `final_inventory`, `startup_inventory`) under `/summary`;
- **Three-Format Engineering Reports**: Comparative reports in **Markdown (`.md`)**, **Word (`.docx`)**, and **PDF (`.pdf`)**;
- **Authenticated Visualizer Link**: Direct URL (`http://localhost:8050/hdf5/?token=...`) for interactive curve overlays;
- **Structured Diagnostics** (on failure with `--diagnose`): Emits `diagnostics.json` in the current working directory with `error_code` and `suggested_fix`.

| Bundled Web Service | Host URL | Role |
| :--- | :--- | :--- |
| **Unified Web Console (Nginx)** | `http://localhost:8080` | Vue 3 workbench & reverse proxy for `/`, `/api/`, `/goview/`, `/hdf5/` |
| **Digital Twin Dashboard (GoView)** | `http://localhost:8080/goview/` *(or `:3020`)* | Plant-wide tritium telemetry dashboard |
| **HDF5 Interactive Explorer (Dash)** | `http://localhost:8080/hdf5/` *(or `:8050`)* | Multi-case trajectory overlays & self-sufficiency slicing |
| **FastAPI Docs** | `http://localhost:8000/docs` | OpenAPI / Swagger interactive REST testing |

??? tip "Optional: Launch Graphical Modeler `OMEdit`"
    On Windows 11 (WSLg) or Linux desktops with X11 forwarding, run `OMEdit &` inside the container to inspect or edit `.mo` diagrams visually with the preloaded `example_model` library.

---

## 4. Backward-Compatible V1-to-V2 Migration {#migration}

TRICYS V2.0 detects configuration versions automatically via `is_v2_config(data)` (`tricys/core/schema.py`) and maintains **100% backward compatibility** with existing V1 JSON configs (`tricys run -c old_config.json`, or legacy `tricys basic` / `tricys analysis`). Historical V1 examples are archived in `tricys/example/example_data/v1_examples_legacy/`.

| Aspect | V1.x | V2.0 |
| :--- | :--- | :--- |
| **Config Format** | Flat JSON (`paths`, `simulation`, `analysis_case`) | Five-Pillar Schema 2.0 YAML/JSON (`model`, `scenario`, `task`, `visualizer`, `plugins`) |
| **CLI Entry** | `tricys basic` / `tricys analysis` | Unified `tricys run -c <cfg> --diagnose`, `tricys validate`, `tricys compile` |
| **Time Unit Governance** | Implicit hour assumptions (`/ 24`, `/ 8760`) | User inputs in hours; `scenario.time_base` (`second` / `hour`) decouples model unit from solver SI seconds |
| **Postprocessing** | Could spawn sub-simulations during metric extraction | Strictly read-only consumer; bisection search runs inside simulation engine |

=== "V1 JSON (Legacy)"

    ```json
    {
      "paths": { "package_path": "example_model.mo" },
      "simulation": {
        "model_name": "example_model.Cycle",
        "stop_time": 2000.0,
        "step_size": 0.5,
        "method": "dassl"
      },
      "simulation_parameters": { "blanket.TBR": 1.15 }
    }
    ```

=== "V2 YAML (Schema 2.0)"

    ```yaml
    version: "2.0"
    model:
      fileName: "example_model.mo"
      modelName: "example_model.Cycle"
    scenario:
      time_base: "hour"   # "hour" for legacy hour-authored models, "second" for SI-second models
      stopTime: 2000.0
      stepSize: 0.5
      method: "dassl"
    task:
      type: "simulate"
      parameters:
        blanket.TBR: 1.15
    ```

**Recommended 4-Step Upgrade Workflow**:

1. Review and introspect your Modelica model: `tricys model review path/to/model.mo ModelName --json` and `tricys model inspect path/to/model.mo ModelName --json`;
2. Explicitly declare `scenario.time_base` (`"hour"` for legacy hour models, `"second"` for SI-second models);
3. Port to Schema 2.0 YAML using `v2_examples/` and run `tricys validate -c my_v2_case.yaml`;
4. Execute with diagnostics enabled: `tricys run -c my_v2_case.yaml --diagnose`.

---

## Next Steps

<div class="grid cards" markdown>

-   :material-map-marker-path:{ .lg .middle } **Pick a Workflow**

    ---

    Use the [Task Selection Decision Tree](../guides/index.md) to jump directly to sweeps, Sobol GSA, FOC, co-sim, or nested optimization.

-   :material-file-code-outline:{ .lg .middle } **Master Schema 2.0**

    ---

    Explore the [Schema 2.0 Configuration Guide](../guides/schema_configuration.md) and [Full Specification](../reference/schema_2_0_spec.md).

-   :material-lifebuoy:{ .lg .middle } **Troubleshooting**

    ---

    Hit a time-base, permission, or solver snag? Check [FAQ & Troubleshooting](../reference/troubleshooting.md).

</div>
