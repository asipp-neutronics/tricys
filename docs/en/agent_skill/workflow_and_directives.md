# Eight Prime Directives & 7-Step Lifecycle

`skills/tricys-agent/SKILL.md` encodes nuclear-grade engineering reliability into **Eight Prime Directives** and a **Seven-Step Closed-Loop Lifecycle**, ensuring AI Coding Agents stay verifiable, traceable, and self-healing across complex fusion fuel cycle tasks.

---

## 1. The Eight Prime Directives

| # | Directive | Core Engineering Guardrail |
| :---: | :--- | :--- |
| **1** | **Model-Centric & Anti-Hallucination** | Never invent variable names or topology from memory; every `source`, `variableFilter`, and `patterns` symbol in YAML must come 100% from live model introspection |
| **2** | **No Introspection, No Configuration** | Always run `tricys model inspect [--aux-file ...] --json` (supporting directory `package.mo` and recursive `extends`) before authoring any YAML, separating tritium inventories from non-tritium and diagnostic substates |
| **3** | **Pre-flight Gate, Review & Frozen Protection** | Always run `tricys model review [--aux-file ...] [--profile ssp] [--omc-check] --json`; recognizes three-track SI compliance and centralized/distributed closure while strictly respecting `FROZEN.md` baselines |
| **4** | **Self-Healing Feedback Loop** | Always run with `--diagnose` and iterate autonomously using `diagnostics.json` (`error_code` + `suggested_fix`) until converged |
| **5** | **Physics Reference vs. Ground Truth** | Use Abdou 1986 / 2021 literature for engineering sanity and MRT remediation without forcing user models into rigid textbook topologies; treat live `.mo` and `v2_examples` as ground truth |
| **6** | **Plugin Autonomy & AST Sandbox** | Author custom plugins when requirements exceed built-ins while strictly obeying the AST denylist (no `subprocess`/`socket`/`eval`/`os.system`) and resolving columns via `PhysicsSemanticResolver` |
| **7** | **Co-Simulation Boundaries & Swap Rules** | Forbid `substitute_model` in `offline_table` and `online_step`; mandate it only in `parameter_injection` with `submodel_replacer.py` port checks; never mix 5D atomic and 6D molecular streams directly |
| **8** | **Unified Container & Dual-Side Live Mount** | Use `tricys_allinone` (OpenModelica 1.27.2 + FESTIM 2.0 + DWSIM 9.0.5 + `h2iso`); edit on host, execute inside container as `-u appuser` |

---

## 2. Three-Tier Model Applicability Boundary Matrix

| Tier | Model Architecture & Characteristics | `tricys-agent` Scope | Hard Boundary / Guardrail |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Native Full Loop)** | 0D lumped / multi-compartment / multi-level confinement / multi-isotope ODE/DAE models (single `.mo`, directory `package.mo`, thin-wrapped external kernels, zero-equation FMU/SSP) | Full lifecycle: model editing → static & `--omc-check` review → introspection → simulate/sweep/optimize → mass audit → reports | Must compile in OpenModelica 1.27+ with explicit inventory and flow conservation |
| **Tier 2 (Co-Sim Extended)** | Multi-scale models combining 1D–3D PDE transport (FESTIM/FEniCSx), rigorous MESH distillation (`h2iso`/DWSIM), or external control/neutronics | Maintain 0D/proxy ports on the plant side; couple micro solvers via `offline_table`, `online_step`, or `parameter_injection` | Never force PDEs or black-box micro iterations directly into the main `.mo` source |
| **Tier 3 (Out-of-Scope Handoff)** | Pure 3D CFD, Monte Carlo neutronics (OpenMC/MCNP), encrypted proprietary libraries, or non-conservative black-box fits | Decline automatic MRT patching and plant mass auditing; assist only with external boundary-data handoff | Never force `decay_rate` or `time_scale` remediation onto Tier 3 models |

---

## 3. 7-Step Lifecycle & 6-Step Safe Model Edit Protocol

```mermaid
flowchart TD
    A["Natural-Language Goal"] --> B["Step 1: Review<br>tricys model review --json"]
    B --> C{"Defects Found?"}
    C -- "Warning / Critical" --> D["Step 2: Remediate<br>Physics Analysis + .mo Diff Patch"]
    D --> B
    C -- "PASS" --> E["Step 3: Introspect<br>tricys model inspect --json"]
    E --> F["Step 4: Synthesize & Validate<br>YAML Template + AST Plugin + validate"]
    F --> G["Step 5: Execute<br>tricys run -c cfg.yaml --diagnose"]
    G --> H{"Exit Code"}
    H -- "exit 1 (Error)" --> I["Step 6: Self-Heal<br>Parse diagnostics.json 4-Tier Tree"]
    I --> F
    H -- "exit 0 (Success)" --> J["Step 7: Deliver<br>KPI Summary + Physics Insights + Reports"]
```

### Structured Self-Healing Map (Step 6)

When `--diagnose` writes `diagnostics.json` in the working directory, the agent applies deterministic fixes by tier (see [4-Tier Self-Healing & Diagnostics](../reference/self_healing_tree.md)):

- **Level 1 (`ERR_CONFIG_INVALID`)**: Patch YAML keys, types, or required fields per `suggested_fix`;
- **Level 2 (`ERR_MODELICA_COMPILE`)**: Fix `.mo` syntax, missing symbols, or under-determined equations at the reported line;
- **Level 3 (`ERR_SOLVER_STEP_UNDERFLOW` / `ERR_NEGATIVE_INVENTORY`)**: Switch `scenario.method` from `dassl` to `ida`, relax `scenario.tolerance`, or increase startup loading $I_0$;
- **Level 4 (`ERR_MASS_BALANCE_VIOLATION` / `ERR_MODEL_TERMINATE`)**: For conservation violations (triggered when offline `kill_threshold_g` is exceeded), audit `rate_time_unit`, `exclude_patterns`, and missing streams; for `ERR_MODEL_TERMINATE`, distinguish intentional Modelica `when/terminate()` guards (doubling/release limits) from crashes and override guard parameters only when physically intended;
- **Plugin Failures (`ERR_PLUGIN_FAILURE` / `SecurityValidationError`)**: Run `tricys plugin test <file.py> --json` to remove forbidden imports or fix `PipelineContext` ordering.

### 6-Step Safe Modelica Authoring & Refactoring Protocol

When directly editing or extending `.mo` source files, the companion agent follows a strict six-step engineering gate:

1. **Pre-Edit Gate & Baseline Snapshot**: Respect `FROZEN.md` and integrity hash scripts; capture baseline invariants ($I_{\min}$, $t_{\text{turning}}$, $\Delta M$, init warning count) before editing;
2. **Minimal Surgical Edit**: Preserve port causality and backward-compatible defaults; declare `fixed = true` on new differential states; isolate parallel diagnostic ODE decay rates from trunk `decay_rate`;
3. **Static Review + Live Compiler Gate**: Run `tricys model review <mo|package.mo> <Model> [--aux-file ...] [--profile ssp] --omc-check --json` and verify `OMC_CHECK_PASSED` (equations == variables);
4. **Conservation & Invariants Regression**: Run with offline `auditor` to verify $|\Delta M|$, branch split sums $\sum \eta_i = 1$, and non-negative bounded inventories;
5. **Ablation & Compatibility Check**: Compare default vs. toggled states for any newly added switch/mechanism to prove it is active and backward-compatible;
6. **Sync Docs & Regression Tests**: Update model documentation, glossary mappings, and regression assertions.
