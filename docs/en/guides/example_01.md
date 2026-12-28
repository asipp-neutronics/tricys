# 01 Multi-Case Parameter Sweep

- **Config**: `tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml`
- **Task Mode**: `task.type: "sweep"` (named-case parallel sweep)

## 1. Engineering Goal

Compare plant-wide startup tritium deficits and self-sufficiency trajectories across combinations of **plasma burn fraction** (`plasma.fb`: `3%–8%`) and **tritium breeding ratio** (`blanket.TBR`: `1.08–1.22`).

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example focuses on **named sweep cases (`task.parameters`)** executed in parallel:

```yaml
task:
  type: "sweep"
  parallel: true
  max_workers: 8
  parameters:
    - name: "Case_1_Direct_DT_Baseline"
      blanket.TBR: 1.10
      plasma.fb: 0.05
    - name: "Case_2_LowBurnup_Conservative"
      blanket.TBR: 1.08
      plasma.fb: 0.03
    - name: "Case_3_Advanced_High_Breeding"
      blanket.TBR: 1.22
      plasma.fb: 0.08
```

- **Named Case Grouping**: Each case `name` serves as the HDF5 `/jobs` index key, legend label, and comparative report column header;
- **Compile-Once Amortization**: With `parallel: true`, `example_model.Cycle` compiles once into a native binary shared across all 3 isolated worker sandboxes (inner workers automatically lock to single-threaded execution to prevent deadlocks).

??? example "Expand Full Configuration (`01_sweep_startup_self_sufficiency.yaml`)"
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
      type: "sweep"
      parallel: true
      max_workers: 8
      parameters:
        - name: "Case_1_Direct_DT_Baseline"
          blanket.TBR: 1.10
          plasma.fb: 0.05
        - name: "Case_2_LowBurnup_Conservative"
          blanket.TBR: 1.08
          plasma.fb: 0.03
        - name: "Case_3_Advanced_High_Breeding"
          blanket.TBR: 1.22
          plasma.fb: 0.08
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
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Multi-Case Parameter Sweep & Tritium Self-Sufficiency Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 1
tricys run -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml --diagnose
```

| Case Name | `blanket.TBR` | `plasma.fb` | `peak_inventory` [`g`] | `final_inventory` [`g`] | `startup_inventory` [`g`] |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `Case_1_Direct_DT_Baseline` | `1.10` | `0.05` | `3000.00` | `2566.14` | `2013.16` |
| `Case_2_LowBurnup_Conservative` | `1.08` | `0.03` | `3000.00` | `1732.10` | `2621.71` |
| `Case_3_Advanced_High_Breeding` | `1.22` | `0.08` | `4847.28` | `4847.28` | `1623.23` |

![Example 01 Multi-Case SDS Inventory Trajectories](../assets/images/guides/example_01_output.png)
