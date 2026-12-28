# Task Guides & Selection Overview

This section organizes all 12 official TRICYS V2.0 industrial examples (`tricys/example/example_data/v2_examples/`) by engineering goal. Every guide includes the **physical scenario, field-by-field breakdown, full runnable YAML, and expected artifacts**.

---

## 1. Task Selection Decision Tree

```mermaid
flowchart TD
    Start{"What is your simulation goal?"} --> Q1{"Coupling an external physics solver?<br>(DWSIM / FESTIM / h2iso)"}
    Q1 -- "Yes" --> C1["task.type: cosim"]
    C1 --> C1a["Steady flowsheet lookup → 08 DWSIM"]
    C1 --> C1b["Component FEM lockstep → 09 FESTIM"]
    C1 --> C1c["Stiff distillation pre-solve → 10 h2iso"]
    Q1 -- "No" --> Q2{"Co-optimizing I_S_0* and Required_TBR?"}
    Q2 -- "Yes" --> O1["task.type: optimize / sweep+opt<br>11 Nested Bisection · 12 Sweep + Nested Opt"]
    Q2 -- "No" --> Q3{"Global variance-based sensitivity?"}
    Q3 -- "Yes" --> S1["task.type: sensitivity<br>03 Sobol GSA"]
    Q3 -- "No" --> Q4{"Single operating point or multi-case?"}
    Q4 -- "Multi-case" --> SW["task.type: sweep<br>01 Sweep · 04 Pulse Width · 07 Custom Plugins"]
    Q4 -- "Single point" --> SI["task.type: simulate<br>02 Bisection TBR · 05 FOC Pulse · 06 Mass Audit"]
```

---

## 2. Example Catalog by Engineering Domain

!!! tip "Before Authoring Custom Configs"
    Read the [Schema 2.0 Configuration Guide](schema_configuration.md) first, and always run `tricys model inspect <mo> <Model> --json` to verify exact Modelica variable names.

### Sweeps, Sensitivity & Pulsing

| Guide | `task.type` | Engineering Use Case | Environment |
| :--- | :--- | :--- | :--- |
| [01 Multi-Case Sweep](example_01.md) | `sweep` | Parallel sweep across `plasma.fb × blanket.TBR` self-sufficiency margins | Local / Docker |
| [02 Transient & Bisection TBR](example_02.md) | `simulate` | Pulsed transient response with closed-loop bisection for `Required_TBR` | Local / Docker |
| [03 Sobol Global Sensitivity](example_03.md) | `sensitivity` | High-dimensional SALib Sobol first-order and total-effect indices | Local / Docker |
| [04 Pulse Width Sweep](example_04.md) | `sweep` | Sweeps duty factor / pulse width coupled with `Required_TBR` evaluation | Local / Docker |
| [05 FOC Pulsed Schedule](example_05.md) | `simulate` | Declarative `.foc` DSL for multi-phase non-periodic pulsing and maintenance | Local / Docker |

### Auditing & Plugins

| Guide | `task.type` | Engineering Use Case | Environment |
| :--- | :--- | :--- | :--- |
| [06 Mass Conservation Audit](example_06.md) | `simulate` | Plant-wide inventory, breeding, burn, decay, and leak balance closure | Local / Docker |
| [07 Custom Plugins & Semantic Bus](example_07.md) | `sweep` | External Python postprocessing plugins with Semantic Bus & AST sandbox | Local / Docker |

### Multi-Scale Co-Simulation

| Guide | `task.mode` | Engineering Use Case | Environment |
| :--- | :--- | :--- | :--- |
| [08 Offline Table (DWSIM)](example_08.md) | `offline_table` | Two-stage Run-Process-Rerun with **DWSIM 9.0.5** replacing `I_ISS` | **All-in-One Docker** |
| [09 Online Step (FESTIM)](example_09.md) | `online_step` | OMSimulator SSP/FMI lockstep with **FESTIM 2.0 / DOLFINx** divertor FEM | **All-in-One Docker** |
| [10 Parameter Injection (h2iso)](example_10.md) | `parameter_injection` | Pre-solve Wang 2022 distillation with **`h2iso`** and inject via `-overrideFile` | **Docker + `h2iso`** (`file` mode needs no `h2iso`) |

### Inverse Self-Sufficiency Optimization

| Guide | `task.type` | Engineering Use Case | Environment |
| :--- | :--- | :--- | :--- |
| [11 Nested Bisection Optimization](example_11.md) | `optimize` | Jointly solves $(I_S^{0*}, \text{Required\_TBR}^*)$ under reserve + doubling bounds | Local / Docker |
| [12 Sweep + Nested Optimization](example_12.md) | `sweep` | Sweeps `plasma.fb` externally while converging optimal self-sufficiency per point | Local / Docker |

### Visualization Platform & AgentSkill

| Manual | Modules / Assets | Engineering Use Case | Environment |
| :--- | :--- | :--- | :--- |
| [Visualization Platform](../platform/index.md) | [OMEdit](../platform/omedit.md) · [3D Platform](../platform/web_3d_platform.md) · [HDF5 Explorer](../platform/hdf5_explorer.md) | Graphical `.mo` editing, Vue 3 + Three.js 3D console, GoView dashboard & Dash HDF5 slicing | **All-in-One Docker** (HDF5 also local) |
| [AgentSkill](../agent_skill/index.md) | [Setup](../agent_skill/setup_and_usage.md) · [Directives & Loop](../agent_skill/workflow_and_directives.md) · [Templates](../agent_skill/assets_and_templates.md) | Zero-hallucination AI Coding Agent introspection, AST-safe plugins & `--diagnose` self-healing | Host IDE + Docker |

---

## 3. Multi-Software Coupling Workflows (OpenMC / FESTIM / DWSIM / `h2iso`)

Fusion fuel cycle design relies on upstream and component-scale inputs. TRICYS V2.0 integrates with specialist codes through standard parameter interfaces and three co-simulation engines:

| External Code | Exchanged Quantities & Direction | TRICYS Integration Path |
| :--- | :--- | :--- |
| **OpenMC / MCNP (3D Neutronics)** | Upstream input: achievable $\text{TBR}_A$ and Monte Carlo uncertainty bounds | Map directly into `task.parameters` (full script in [OpenMC Neutronics Coupling](openmc_neutronics_coupling.md)) |
| **FESTIM 2.0 / TMAP8 (Material FEM)** | Bidirectional lockstep: implantation/heat flux $\leftrightarrow$ wall retention & coolant permeation | `task.type: "cosim"`, `mode: "online_step"` (see [09 Online Step](example_09.md)) |
| **DWSIM 9.0.5 (Process Flowsheet)** | Offline lookup: inlet stream trajectories $\to$ column splits & variable-state holdup | `task.type: "cosim"`, `mode: "offline_table"` (see [08 Offline Table](example_08.md)) |
| **`h2iso` (Cryogenic MESH)** | Pre-solve injection: 6-species steady equilibrium $\to$ `-overrideFile` 0-D adapters | `task.type: "cosim"`, `mode: "parameter_injection"` (see [10 Param Inject](example_10.md)) |

??? example "Recipe: Propagating OpenMC TBR Uncertainty into a TRICYS Sweep"
    Given an OpenMC blanket calculation $\text{TBR}_A = 1.14 \pm 0.03$, propagate the lower, nominal, and upper bounds directly into TRICYS:
    ```yaml
    task:
      type: "sweep"
      parallel: true
      parameters:
        - { name: "OpenMC_TBR_Low",  blanket.TBR: 1.11, plasma.fb: 0.05 }
        - { name: "OpenMC_TBR_Nom",  blanket.TBR: 1.14, plasma.fb: 0.05 }
        - { name: "OpenMC_TBR_High", blanket.TBR: 1.17, plasma.fb: 0.05 }
      metrics:
        startup_inventory: { source: "sds.I[1]", evaluate: "startup_inventory" }
        doubling_time:     { source: "sds.I[1]", evaluate: "doubling_time" }
    ```

---

## 4. Batch Validation & Execution

```bash
# List all 12 official V2.0 examples
tricys example --list

# Validate Schema 2.0 compliance across all examples
tricys example --validate

# Run a specific example (pass --no-vis for headless batch execution)
tricys example --run 1 --no-vis
```
