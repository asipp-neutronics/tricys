# 10 Parameter Injection Co-Simulation (h2iso)

- **Config**: `tricys/example/example_data/v2_examples/10_cosim_parameter_injection.yaml`
- **Pre-Solve Script**: `10_cosim_parameter_injection/run_h2iso_wang2022.py`
- **Adapter Library**: `10_cosim_parameter_injection/Generic_ISS_Adapters.mo` (depends on `Generic_ISS.mo`)
- **Task Mode**: `task.type: "cosim"`, `mode: "parameter_injection"`

!!! info "Environment Requirement"
    Live `injection_type: "handler"` solving requires optional **`h2iso`** mounted at `../h2iso` (`H2ISO_PATH` in `docker-compose.yml` or `H2ISO_ROOT` in `tricys_benchmarks` scripts); set `injection_type: "file"` to test surrogate swapping directly with the bundled `override_cycle.txt`.

## 1. Engineering Goal

Pre-solve the **Wang (2022)** CFETR multi-column cryogenic distillation flowsheets (4-column ISS-I and 3-column ISS-O) with `h2iso`, swap in 0-D surrogate adapters, and inject split ratios and effective residence times via OpenModelica `-overrideFile` for fast **5,000-hour** plant transients.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md), and 5D↔6D bridging in [Parameter Injection Co-Simulation](../theory/cosim_parameter_injection.md); this example centers on **task-level pre-solve settings** and **mandatory `substitute_model` declarations**:

```yaml
task:
  type: "cosim"
  mode: "parameter_injection"
  injection_type: "handler"      # "handler" runs live solver | "file" reuses existing override
  override_file: "./10_cosim_parameter_injection/override_cycle.txt"
  handler_script: "./10_cosim_parameter_injection/run_h2iso_wang2022.py"
  handler_params:
    wang2022_config_issi: "./10_cosim_parameter_injection/wang2022_issi.json"
    wang2022_config_isso: "./10_cosim_parameter_injection/wang2022_isso.json"
    solve_mode: "live"
    method: "wegstein"
  subsystems:
    - target: "example_model.I_ISS"
      instance: "i_iss"
      solver: "h2iso"
      substitute_model: "Generic_ISS_Adapters.ISS_I_Adapter"
      substitute_file: "./10_cosim_parameter_injection/Generic_ISS_Adapters.mo"
      aux_files: ["./10_cosim_parameter_injection/Generic_ISS.mo"]
```

- **Unique Mandatory Swap Rule**: `parameter_injection` is the **only** mode requiring explicit `substitute_model` and `substitute_file`; `submodel_replacer.py` validates exact port causality and zero dangling connections prior to compilation;
- **5D↔6D Elemental Bridging**: Both `I_ISS` and `O_ISS` are swapped via `Generic_ISS_Adapters.mo`, bridging 5D plant atomic streams and 6D molecular distillation streams while passing parameters via `TRICYS_HANDLER_PARAMS`.

??? example "Expand Full Configuration (`10_cosim_parameter_injection.yaml`)"
    ```yaml
    version: "2.0"

    model:
      fileName: "./10_cosim_parameter_injection/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "second"
      stopTime: 5000.0
      stepSize: 1.0
      method: "dassl"
      variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|i_iss.to_SDS[1]|o_iss.to_SDS[1]"

    task:
      type: "cosim"
      mode: "parameter_injection"
      injection_type: "handler"
      override_file: "./10_cosim_parameter_injection/override_cycle.txt"
      handler_script: "./10_cosim_parameter_injection/run_h2iso_wang2022.py"
      handler_params:
        wang2022_config_issi: "./10_cosim_parameter_injection/wang2022_issi.json"
        wang2022_config_isso: "./10_cosim_parameter_injection/wang2022_isso.json"
        solve_mode: "live"
        method: "wegstein"
        max_iter: 10
        tol: 0.01
        continuation_substeps: 2
      subsystems:
        - target: "example_model.I_ISS"
          instance: "i_iss"
          solver: "h2iso"
          substitute_model: "Generic_ISS_Adapters.ISS_I_Adapter"
          substitute_file: "./10_cosim_parameter_injection/Generic_ISS_Adapters.mo"
          aux_files:
            - "./10_cosim_parameter_injection/Generic_ISS.mo"
        - target: "example_model.O_ISS"
          instance: "o_iss"
          solver: "h2iso"
          substitute_model: "Generic_ISS_Adapters.ISS_O_Adapter"
          substitute_file: "./10_cosim_parameter_injection/Generic_ISS_Adapters.mo"
          aux_files:
            - "./10_cosim_parameter_injection/Generic_ISS.mo"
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
        title: "TRICYS Parameter-Injection Co-Simulation Report (Wang 2022 h2iso)"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Expected Deliverables

```bash
tricys example --run 10
tricys run -c tricys/example/example_data/v2_examples/10_cosim_parameter_injection.yaml --diagnose
```

- Runs `h2iso` pre-solve, writes `override_cycle.txt`, swaps 0-D adapters, and completes a 5,000 h plant transient in seconds (for the full 240 h 6-species benchmark, see [Layer 3 Topic 1: Wang 2022 ISS](../benchmarks/cosim_h2iso_wang2022.md)).
