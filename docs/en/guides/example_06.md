# 06 Mass Conservation Audit

- **Config**: `tricys/example/example_data/v2_examples/06_simulate_mass_conservation_audit.yaml`
- **Task Mode**: `task.type: "simulate"` + `task.auditor`

## 1. Engineering Goal

Verify closed-loop plant-wide tritium mass continuity across inventories, breeding sources, decay, leaks, and plasma burn whenever onboarding or modifying a Modelica fuel cycle model.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example centers on **full-ledger signal capture** and **`task.auditor` wildcard aggregation**:

```yaml
scenario:
  variableFilter: "time|.*\\.I.*|.*\\.cumulative_.*|.*_rate.*"

task:
  auditor:
    enabled: true
    warn_threshold_g: 0.5      # Warning residual threshold (g)
    kill_threshold_g: 50.0     # Abort threshold (g) -> ERR_MASS_BALANCE_VIOLATION
    patterns:
      inventory:          ["*.I?1?"]
      cumulative_sources: ["*blanket.cumulative_breed?1?"]
      leak:               ["*.leak_rate?1?"]
      decay:              ["*.decay_rate?1?"]
      cumulative_burn:    ["*plasma.cumulative_burn?1?"]
```

- **Complete Ledger Requirement**: `variableFilter` must log every inventory (`I`), cumulative source/sink (`cumulative_*`), and loss rate (`*_rate`) for exact closure;
- **`fnmatch` Bracket Escaping**: Because `[` opens a character class in `fnmatch`, match Modelica array indices like `I[1]` using `*.I?1?` (see [Auditing & Ontology](../theory/auditing_and_ontology.md)).

??? example "Expand Full Configuration (`06_simulate_mass_conservation_audit.yaml`)"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "second"
      stopTime: 2000.0
      stepSize: 0.5
      method: "dassl"
      variableFilter: "time|.*\\.I.*|.*\\.cumulative_.*|.*_rate.*"

    task:
      type: "simulate"
      parallel: true
      parameters:
        blanket.TBR: 1.10
        plasma.fb: 0.05
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"
      auditor:
        enabled: true
        warn_threshold_g: 0.5
        kill_threshold_g: 50.0
        patterns:
          inventory:
            - "*.I?1?"
          cumulative_sources:
            - "*blanket.cumulative_breed?1?"
          leak:
            - "*.leak_rate?1?"
          decay:
            - "*.decay_rate?1?"
          cumulative_burn:
            - "*plasma.cumulative_burn?1?"

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Plant-Wide Closed-Loop Mass Conservation Audit Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 6
tricys run -c tricys/example/example_data/v2_examples/06_simulate_mass_conservation_audit.yaml --diagnose
```

| Metric | Measured Reference | Unit |
| :--- | ---: | :---: |
| `peak_inventory` | `3000.00` | `g` |
| `final_inventory` | `2566.14` | `g` |
| Audit thresholds | Warn `0.5 g` / Kill `50.0 g` (passed with 0 warnings) | `g` |

![Example 06 Plant-Wide Mass Conservation Audit Trajectories](../assets/images/guides/example_06_output.png)
