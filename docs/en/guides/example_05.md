# 05 FOC Pulsed Schedule

- **Config**: `tricys/example/example_data/v2_examples/05_simulate_foc_pulsed_scenario.yaml`
- **Schedule DSL**: `tricys/example/example_data/example_foc/example_scenario_mix.foc`
- **Task Mode**: `task.type: "simulate"` + `scenario.pulse`

## 1. Engineering Goal

Simulate realistic non-periodic fusion operating campaigns combining alternating burn pulses, maintenance dwells, and nested cycles (`PULSE` / `DWELL` / `REPEAT`) via the declarative `.foc` DSL.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example focuses on **dynamic `.foc` injection under `scenario.pulse`**:

```yaml
scenario:
  variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]|i_iss.I[1]|plasma.I[1]|pulseSource.y"
  pulse:
    foc_file: "../example_foc/example_scenario_mix.foc"
    foc_component: "pulseSource"
    strategy: "table"  # "table" (FOC_TablePulse) or "array" (FOC_ArrayPulse)
```

- **Dual Injection Strategies**: `strategy: "table"` compiles an external lookup table suited for long multi-thousand-pulse schedules, while `strategy: "array"` embeds inline arrays (see [Pulsing & Sensitivity Theory](../theory/foc_and_sensitivity.md));
- **Waveform Traceability**: Including `pulseSource.y` in `variableFilter` plots the exact driving schedule alongside SDS inventory swings;
- **Explicit `.foc` Time Headers**: Declare `TIME_UNIT` and `TIME_CONVERSION` (`NONE` or `hour_to_second`) at the top of `.foc` files so `FOCInjectorPlugin` aligns units automatically.

??? example "Expand Full Configuration (`05_simulate_foc_pulsed_scenario.yaml`)"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "second"
      stopTime: 1200.0
      stepSize: 0.5
      method: "dassl"
      variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]|i_iss.I[1]|plasma.I[1]|pulseSource.y"
      pulse:
        foc_file: "../example_foc/example_scenario_mix.foc"
        foc_component: "pulseSource"
        strategy: "table"

    task:
      type: "simulate"
      parameters:
        blanket.TBR: 1.15
        plasma.fb: 0.05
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
        title: "TRICYS FOC Dynamic Mixed Pulsed Schedule Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 5
tricys run -c tricys/example/example_data/v2_examples/05_simulate_foc_pulsed_scenario.yaml --diagnose
```

| Metric | Measured Reference | Unit |
| :--- | ---: | :---: |
| `peak_inventory` | `3051.98` | `g` |
| `final_inventory` | `3051.98` | `g` |
| `startup_inventory` | `2057.77` | `g` |

![Example 05 FOC Non-Periodic Pulsed Schedule Response](../assets/images/guides/example_05_output.png)
