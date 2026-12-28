# 08 Offline Table Co-Simulation (DWSIM)

- **Config**: `tricys/example/example_data/v2_examples/08_cosim_offline_table.yaml`
- **Handler Script**: `08_cosim_offline_table/dwsim_iss_handler.py` (`run_dwsim_simulation`)
- **Flowsheet**: `tricys/example/example_data/example_dwsim/T2_Threetowers4.dwxmz`
- **Task Mode**: `task.type: "cosim"`, `mode: "offline_table"`

!!! info "Environment Requirement"
    Calls native **DWSIM 9.0.5** (`.NET 8 + pythonnet`); run inside `ghcr.io/asipp-neutronics/tricys:latest` as `-u appuser`.

## 1. Engineering Goal

Replace the lumped isotope separation system (`example_model.I_ISS`) with open-source **DWSIM 9.0.5** cryogenic distillation via the two-stage **Run–Process–Rerun** offline table interception paradigm inside a Linux container.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md), and coupling theory in [Offline Table Co-Simulation](../theory/cosim_offline_table.md); this example focuses on **`offline_table` subsystem interception and DWSIM handler parameters**:

```yaml
task:
  type: "cosim"
  mode: "offline_table"
  subsystems:
    - target: "example_model.I_ISS"
      instance: "i_iss"
      solver: "dwsim"
      handler_script_path: "./08_cosim_offline_table/dwsim_iss_handler.py"
      handler_function: "run_dwsim_simulation"
      params:
        flowsheet_path: "../example_dwsim/T2_Threetowers4.dwxmz"
        base: 20.0
        retime: 60
        time_step: 3
        min_stable_steps: 100
        stable_threshold: 1.0e-6
```

- **Handler Contract**: `run_dwsim_simulation(temp_in_csv, temp_out_csv, **params) -> dict` consumes Stage-1 inlet streams, runs DWSIM 9.0.5 via `pythonnet` on `T2_Threetowers4.dwxmz`, and writes the Stage-2 outlet table under a strict fail-fast contract;
- **`substitute_model` Forbidden**: `interceptor.py` synthesizes the `CombiTimeTable` wrapper automatically—never set `substitute_model` in `offline_table` mode;
- **Stream Verification**: `variableFilter` includes `i_iss.to_SDS[1]` and `i_iss.to_WDS[1]` to audit Stage-2 table replay fidelity.

??? example "Expand Full Configuration (`08_cosim_offline_table.yaml`)"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "second"
      startTime: 0.0
      stopTime: 100.0
      stepSize: 0.5
      variableFilter: "time|sds.I[1]|i_iss.to_SDS[1]|i_iss.to_WDS[1]"

    task:
      type: "cosim"
      mode: "offline_table"
      subsystems:
        - target: "example_model.I_ISS"
          instance: "i_iss"
          solver: "dwsim"
          handler_script_path: "./08_cosim_offline_table/dwsim_iss_handler.py"
          handler_function: "run_dwsim_simulation"
          params:
            flowsheet_path: "../example_dwsim/T2_Threetowers4.dwxmz"
            base: 20.0
            retime: 60
            time_step: 3
            min_stable_steps: 100
            stable_threshold: 1.0e-6
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Offline-Table Co-Simulation Report (Native DWSIM 9.0.5)"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Expected Deliverables

```bash
tricys example --run 8
tricys run -c tricys/example/example_data/v2_examples/08_cosim_offline_table.yaml --diagnose
```

- Automates Stage-1 baseline run, DWSIM 9.0.5 table generation, and Stage-2 closed-loop rerun with comparative stream plots and tri-format reports (for the full 120 h benchmark, see [Layer 3 Topic 3: Zhang 2026 I-ISS](../benchmarks/cosim_dwsim_zhang2026.md)).
