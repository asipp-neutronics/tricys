# 02 Transient & Bisection TBR

- **Config**: `tricys/example/example_data/v2_examples/02_simulate_pulsed_transient.yaml`
- **Task Mode**: `task.type: "simulate"` (with embedded `bisection_search`)

## 1. Engineering Goal

Track transient subsystem inventories (`SDS`, `Blanket`, `WDS`, `TEP`, `I-ISS`) at a nominal burn fraction (`plasma.fb: 0.05`) while solving for the critical tritium breeding ratio `Required_TBR` achieving a **2-year doubling time** (`63072000.0 s`).

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example centers on the **`bisection_search` operator inside `task.metrics`**:

```yaml
  metrics:
    Required_TBR:
      evaluate: "bisection_search"
      parameter: "blanket.TBR"
      search_bounds: [1.0, 1.4]
      tolerance: 0.001
      max_iterations: 15
      target_metric:
        source: "sds.I[1]"
        evaluate: "doubling_time"
        threshold: 63072000.0  # 2 years in SI seconds (2 * 365 * 86400 s)
```

- **Execution-Layer Root Finding**: `bisection_search` iterates `blanket.TBR` inside the simulation engine until `doubling_time` meets `threshold` or bracket width falls below `tolerance` (`0.001`);
- **Time-Unit Alignment**: Under `time_base: "second"`, doubling-time thresholds are specified in SI seconds (`63072000.0 s`); align `threshold` units if using hour- or year-authored models.

??? example "Expand Full Configuration (`02_simulate_pulsed_transient.yaml`)"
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
      variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]|i_iss.I[1]"

    task:
      type: "simulate"
      parallel: true
      parameters:
        blanket.TBR: 1.12
        plasma.fb: 0.05
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"
        Required_TBR:
          evaluate: "bisection_search"
          parameter: "blanket.TBR"
          search_bounds: [1.0, 1.4]
          tolerance: 0.001
          max_iterations: 15
          target_metric:
            source: "sds.I[1]"
            evaluate: "doubling_time"
            threshold: 63072000.0

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Single-Reactor Transient Response & Bisection TBR Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 2
tricys run -c tricys/example/example_data/v2_examples/02_simulate_pulsed_transient.yaml --diagnose
```

| Metric | Measured Reference | Unit |
| :--- | ---: | :---: |
| `peak_inventory` | `3000.00` | `g` |
| `final_inventory` | `2898.64` | `g` |
| **`Required_TBR`** (converged) | **`1.0234`** | `—` |
| `Doubling_Time_for_Required_TBR` | `2691.56` | `h` |

![Example 02 Single-Reactor Transient Response](../assets/images/guides/example_02_output.png)
