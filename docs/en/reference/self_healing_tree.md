# 4-Tier Self-Healing & Diagnostics Tree

Running `tricys run -c <config.yaml> --diagnose` wraps workflow execution inside **`DiagnosticsBarrier`** (`tricys/core/diagnostics.py`). On any unhandled exception, `DiagnosticsClassifier` categorizes the failure across four ordered diagnostic tiers, prints a structured summary banner to `stderr`, and writes **`diagnostics.json`** with actionable `suggested_fix` payloads for engineers and AI Coding Agents.

```mermaid
flowchart TD
    Run["tricys run -c case.yaml --diagnose"] --> Catch{"Exception Raised?"}
    Catch -- "No" --> OK["Complete & Deliver HDF5 / Reports"]
    Catch -- "Yes" --> C1{"Level 1: Pydantic / Schema / KeyError?"}
    C1 -- "Yes" --> E1["ERR_CONFIG_INVALID<br>action: modify_yaml"]
    C1 -- "No" --> C2{"Level 2: Modelica / loadFile / buildModel?"}
    C2 -- "Yes" --> E2["ERR_MODELICA_COMPILE<br>action: patch_modelica"]
    C2 -- "No" --> C3{"Level 3: DASSL / step size / negative inventory?"}
    C3 -- "Yes" --> E3["ERR_SOLVER_STEP_UNDERFLOW / ERR_NEGATIVE_INVENTORY<br>action: adjust_solver"]
    C3 -- "No" --> C4{"Level 4: mass balance / conservation / residual?"}
    C4 -- "Yes" --> E4["ERR_MASS_BALANCE_VIOLATION<br>action: check_streams"]
    C4 -- "No" --> E5["ERR_RUNTIME_EXECUTION / SecurityValidationError<br>action: inspect_logs"]
    E1 & E2 & E3 & E4 & E5 --> Out["Write diagnostics.json & Exit 1"]
```

---

## 1. Error-Code Dictionary

| Tier (`ErrorLevel`) | Error Code (`error_code`) | `suggested_fix.action` | Classification Triggers | Recommended Remediation |
| :--- | :--- | :--- | :--- | :--- |
| **`LEVEL_1_CONFIG`** | `ERR_CONFIG_INVALID` | `modify_yaml` | `ValidationError`, `ValueError`, `KeyError`, schema/config validation messages | Run `tricys validate -c <cfg>` and fix invalid keys, types, or paths reported in `root_cause` |
| **`LEVEL_2_MODELICA`** | `ERR_MODELICA_COMPILE` | `patch_modelica` | `Modelica`, `CompilationFailed`, `CompilerError`, `loadFile`, `buildModel`, `syntax error` | Run `tricys model review <mo> <Model> --json` and patch `.mo` syntax or port connections at the reported line |
| **`LEVEL_3_SOLVER`** | `ERR_SOLVER_STEP_UNDERFLOW` | `adjust_solver` | `dassl`, `step size`, `underflow`, `convergence`, `singularity` | Switch solver (`dassl` ↔ `ida`) and relax `scenario.tolerance` (default auto-suggestion `×10`) |
| **`LEVEL_3_SOLVER`** | `ERR_NEGATIVE_INVENTORY` | `adjust_solver` | Message contains `negative inventory` | Increase startup inventory $I_S^0$, verify burn rate / duty factor, or switch stiff solver |
| **`LEVEL_4_PHYSICS`** | `ERR_MODEL_TERMINATE` | `override_guard_parameter` | Message contains `terminate(`, `simulation terminated`, or model guard stop | Distinguish intentional `when/terminate()` safety/doubling guards from solver crashes; override guard parameters only when physically intended |
| **`LEVEL_4_PHYSICS`** | `ERR_MASS_BALANCE_VIOLATION` | `check_streams` | Message contains `conservation`, `mass balance`, `residual` (including offline `kill_threshold_g` breaches) | Audit `rate_time_unit`, `exclude_patterns`, `decay_rate`/`leak_rate`, and `task.auditor.patterns` |
| **`UNKNOWN` / Runtime** | `ERR_RUNTIME_EXECUTION` *(or `SecurityValidationError`)* | `inspect_logs` | Unclassified runtime exceptions or plugin AST sandbox violations | Inspect `traceback_summary`; for external plugins, run `tricys plugin test <file.py> --json` and remove forbidden imports/calls |

---

## 2. `diagnostics.json` Schema & Example

`DiagnosticRecord.to_json()` emits a stable machine-readable payload:

```json
{
  "status": "FAILED",
  "error_level": "LEVEL_3_SOLVER",
  "error_code": "ERR_SOLVER_STEP_UNDERFLOW",
  "message": "Numerical simulation kernel halted: DASSL step size underflow at t=142.5",
  "root_cause": "Solver integration failed to converge; step size dropped below minimum threshold.",
  "context_snapshot": {
    "config_path": "run_case.yaml",
    "task_type": "simulate",
    "solver": "dassl",
    "tolerance": 1e-06
  },
  "suggested_fix": {
    "action": "adjust_solver",
    "modifications": {
      "scenario.method": "ida",
      "scenario.tolerance": 1e-05
    },
    "explanation": "Switch solver from 'dassl' to 'ida' and relax tolerance to 1e-05 to overcome stiff numerical boundaries.",
    "patch_diff": null
  },
  "traceback_summary": [
    "Traceback (most recent call last):",
    "..."
  ]
}
```

### Field Notes
- **`error_level`**: One of `LEVEL_1_CONFIG`, `LEVEL_2_MODELICA`, `LEVEL_3_SOLVER`, `LEVEL_4_PHYSICS`, or `UNKNOWN`.
- **`context_snapshot`**: Execution metadata captured at barrier entry (`config_path`, `task_type`, etc.).
- **`suggested_fix.modifications`**: Structured Schema 2.0 key-value patch suggestions (e.g., `scenario.method` and `scenario.tolerance` for Level 3 solver failures).
- **`traceback_summary`**: Last 4 concise traceback lines to keep AI Agent context windows clean.

---

## 3. 7-Step Agent Self-Healing Loop (`skills/tricys-agent`)

Combining the machine-readable CLI with `DiagnosticsBarrier`, AI Coding Agents execute a closed-loop workflow:

1. **Review**: Run `tricys model review <mo> <Model> --json` to check static model health.
2. **Remediate**: Apply generated remediation patches if time-base or conservation streams are incomplete.
3. **Introspect**: Run `tricys model inspect <mo> <Model> --json` to ground every variable name in verified `.mo` symbols.
4. **Synthesize**: Author Schema 2.0 YAML and verify with `tricys validate -c <cfg>`.
5. **Execute**: Launch `tricys run -c <cfg> --diagnose`.
6. **Self-Heal**: On non-zero exit, read `diagnostics.json`, apply `suggested_fix`, and re-run.
7. **Deliver**: Verify HDF5 metrics, mass-balance audit status, and Markdown/DOCX/PDF engineering reports.
