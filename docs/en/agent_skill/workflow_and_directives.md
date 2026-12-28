# Eight Prime Directives & 7-Step Lifecycle

`skills/tricys-agent/SKILL.md` encodes nuclear-grade engineering reliability into **Eight Prime Directives** and a **Seven-Step Closed-Loop Lifecycle**, ensuring AI Coding Agents stay verifiable, traceable, and self-healing across complex fusion fuel cycle tasks.

---

## 1. The Eight Prime Directives

| # | Directive | Core Engineering Guardrail |
| :---: | :--- | :--- |
| **1** | **Model-Centric & Anti-Hallucination** | Never invent variable names or topology from memory; every `source`, `variableFilter`, and `patterns` symbol in YAML must come 100% from live model introspection |
| **2** | **No Introspection, No Configuration** | Always execute `tricys model inspect --json` before authoring any Schema 2.0 configuration |
| **3** | **Review Before Simulate & Cognitive Remediation** | Always run `tricys model review --json` on new or modified models; static probes surface findings while the agent reads `.mo` context to craft physics-sound diffs |
| **4** | **Self-Healing Feedback Loop** | Always run with `--diagnose` and iterate autonomously using `diagnostics.json` (`error_code` + `suggested_fix`) until converged |
| **5** | **Physics Reference vs. Ground Truth** | Use Abdou 1986 / 2021 literature for engineering sanity and MRT remediation without forcing user models into rigid textbook topologies; treat live `.mo` and `v2_examples` as ground truth |
| **6** | **Plugin Autonomy & AST Sandbox** | Author custom plugins when requirements exceed built-ins while strictly obeying the AST denylist (no `subprocess`/`socket`/`eval`/`os.system`) and resolving columns via `PhysicsSemanticResolver` |
| **7** | **Co-Simulation Boundaries & Swap Rules** | Forbid `substitute_model` in `offline_table` and `online_step`; mandate it only in `parameter_injection` with `submodel_replacer.py` port checks; never mix 5D atomic and 6D molecular streams directly |
| **8** | **Unified Container & Dual-Side Live Mount** | Use `tricys_allinone` (OpenModelica 1.27.1 + FESTIM 2.0 + DWSIM 9.0.5 + `h2iso`); edit on host, execute inside container as `-u appuser` |

---

## 2. The 7-Step Closed-Loop Lifecycle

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
- **Level 4 (`ERR_MASS_BALANCE_VIOLATION`)**: Audit missing decay/loss terms and tighten solver tolerance;
- **Plugin Failures (`ERR_PLUGIN_FAILURE` / `SecurityValidationError`)**: Run `tricys plugin test <file.py> --json` to remove forbidden imports or fix `PipelineContext` ordering.
