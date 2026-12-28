# 03 Sobol Global Sensitivity

- **Config**: `tricys/example/example_data/v2_examples/03_sensitivity_sobol_gsa.yaml`
- **Task Mode**: `task.type: "sensitivity"` (`method: "sobol"`)

## 1. Engineering Goal

Quantify first-order main effects ($S_1$) and total-order interaction effects ($S_T$) of uncertain design parameters (`blanket.TBR ∈ [1.05, 1.25]`, `plasma.fb ∈ [0.02, 0.08]`) on end-of-horizon storage inventory via **SALib Sobol variance decomposition**.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example focuses on **Saltelli sampling settings and parameter uncertainty intervals**:

```yaml
task:
  type: "sensitivity"
  method: "sobol"       # Supports sobol | latin | morris
  samples: 8            # Base N -> total runs = N * (2D + 2) = 32
  seed: 42              # Deterministic reproducible sampling matrix
  parallel: true
  max_workers: 8
  parameters:
    blanket.TBR: [1.05, 1.25]
    plasma.fb: [0.02, 0.08]
```

- **Throughput Tuning**: Narrowing `variableFilter` to `"time|sds.I[1]"` with `stopTime: 500.0` and `stepSize: 1.0` minimizes I/O overhead across large sample matrices;
- **Sample-Size Guidance**: The default `samples: 8` (32 runs) enables rapid verification; raise `samples` to `64–256` for converged production confidence intervals (see [Pulsing & Sensitivity Theory](../theory/foc_and_sensitivity.md)).

??? example "Expand Full Configuration (`03_sensitivity_sobol_gsa.yaml`)"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "second"
      stopTime: 500.0
      stepSize: 1.0
      method: "dassl"
      variableFilter: "time|sds.I[1]"

    task:
      type: "sensitivity"
      method: "sobol"
      samples: 8
      seed: 42
      parallel: true
      max_workers: 8
      parameters:
        blanket.TBR: [1.05, 1.25]
        plasma.fb: [0.02, 0.08]
      metrics:
        final_storage:
          source: "sds.I[1]"
          evaluate: "final_value"

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Global Sensitivity & Variance Decomposition Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 3
tricys run -c tricys/example/example_data/v2_examples/03_sensitivity_sobol_gsa.yaml --diagnose
```

![Example 03 Sobol Variance Decomposition & Response Surface](../assets/images/guides/example_03_sobol.png)

| Parameter | Interval | First-Order $S_1$ (± 95% CI) | Total-Order $S_T$ (± 95% CI) | 500 h Final Storage Spread |
| :--- | :---: | :---: | :---: | :---: |
| **`plasma.fb`** | `[0.02, 0.08]` | `0.086 ± 0.747` | **`0.618 ± 1.118`** | `986.57 – 2206.96 g`<br>(mean `1704.92 g`, std `335.88 g`) |
| **`blanket.TBR`** | `[1.05, 1.25]` | `-0.134 ± 0.272` | **`0.170 ± 0.266`** | Same sample set |

!!! note "Small-Sample Variance Note"
    `samples: 8` (32 Saltelli runs) is sized for fast demonstrations, so confidence intervals remain wide and $S_1$ can show minor negative sampling noise; use `samples: 64–256` for quantitative publication rankings.
