# 04 Pulse Width Sweep

- **Config**: `tricys/example/example_data/v2_examples/04_sweep_pulse_width_required_tbr.yaml`
- **Task Mode**: `task.type: "sweep"` (outer sweep + per-case `bisection_search`)

## 1. Engineering Goal

Evaluate how varying pulse duty factor (`pulseSource.width`: `100%` continuous, `80%` pulsed, `60%` pulsed) impacts startup inventory deficits and drives up the critical `Required_TBR` needed to meet a 1500 h doubling horizon.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example combines **outer `sweep` cases with inner per-case `bisection_search`**:

```yaml
task:
  type: "sweep"
  parallel: true
  max_workers: 8
  parameters:
    - name: "Width_100_Continuous"
      pulseSource.width: 100.0
    - name: "Width_80_Pulsed"
      pulseSource.width: 80.0
    - name: "Width_60_Pulsed"
      pulseSource.width: 60.0
  metrics:
    Required_TBR:
      evaluate: "bisection_search"
      parameter: "blanket.TBR"
      search_bounds: [1.0, 1.5]
      tolerance: 0.001
      max_iterations: 15
      target_metric:
        source: "sds.I[1]"
        evaluate: "doubling_time"
        threshold: 1500.0
```

- **Independent Per-Case Root Finding**: Each outer `pulseSource.width` launches its own inner `bisection_search` to converge `Required_TBR`;
- **Explicit Infeasibility Reporting**: When a low duty factor makes the 1500 h target unachievable within `search_bounds: [1.0, 1.5]`, TRICYS reports `inf` honestly rather than clipping silently.

??? example "Expand Full Configuration (`04_sweep_pulse_width_required_tbr.yaml`)"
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
        - name: "Width_100_Continuous"
          pulseSource.width: 100.0
        - name: "Width_80_Pulsed"
          pulseSource.width: 80.0
        - name: "Width_60_Pulsed"
          pulseSource.width: 60.0
      metrics:
        startup_inventory:
          source: "sds.I[1]"
          evaluate: "startup_inventory"
          unit: "g"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"
          unit: "g"
        Required_TBR:
          evaluate: "bisection_search"
          parameter: "blanket.TBR"
          search_bounds: [1.0, 1.5]
          tolerance: 0.001
          max_iterations: 15
          target_metric:
            source: "sds.I[1]"
            evaluate: "doubling_time"
            threshold: 1500.0

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Pulse Duty-Factor Sweep & Required TBR Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 4
tricys run -c tricys/example/example_data/v2_examples/04_sweep_pulse_width_required_tbr.yaml --diagnose
```

![Example 04 Pulse Width Sweep Trajectories & Required TBR](../assets/images/guides/example_04_pulse_width.png)

| Case Name | `pulseSource.width` | `startup_inventory` (`g`) | 2000 h Final Inventory (`g`) | `Required_TBR` ($t_d \le 1500\text{ h}$) |
| :--- | :---: | ---: | ---: | :---: |
| **`Width_100_Continuous`** | `100%` | `1907.07` | `2427.67` | **`1.3877`** |
| **`Width_80_Pulsed`** | `80%` | `1816.34` | `2721.44` | **`1.4258`** |
| **`Width_60_Pulsed`** | `60%` | `1711.79` | `2588.70` | **`> 1.50` (`inf`, exceeds upper bound)** |

- **Physical Takeaway**: Reducing pulse duty factor (`100% → 80% → 60%`) slightly eases initial startup depletion, but sharply reduces effective breeding uptime—pushing `Required_TBR` past the `[1.0, 1.5]` upper bound at `60%` duty.
