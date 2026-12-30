# 09 Online Step Co-Simulation (FESTIM)

- **Config**: `tricys/example/example_data/v2_examples/09_cosim_online_step.yaml`
- **Processor Class**: `09_cosim_online_step/festim_div_processor.py` (`FESTIMDivertorProcessor`)
- **Task Mode**: `task.type: "cosim"`, `mode: "online_step"`

!!! info "Environment Requirement"
    Requires **FESTIM 2.0 / DOLFINx 0.9.0** and **OMSimulator**; run inside `ghcr.io/asipp-neutronics/tricys:latest`.

## 1. Engineering Goal

Couple an in-process **FESTIM 2.0 / DOLFINx** divertor FEM solver with the plant fuel cycle in bidirectional lockstep over SSP/FMI—resolving W/Cu/CuCrZr trapping and permeation lag into coolant and SDS loops with real-time global mass auditing.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md), and resilience wrappers in [Online Step Co-Simulation](../theory/cosim_online_step.md); this example highlights **multi-rate time coordination** and **online cross-scale mass auditing**:

```yaml
scenario:
  time_base: "hour"
  stopTime: 100.0
  stepSize: 0.01              # Macro exchange step 0.01 h (36 s)

task:
  type: "cosim"
  mode: "online_step"
  auditor:
    enabled: true
    warn_threshold_g: 50.0
    kill_threshold_g: 1000.0
    patterns:
      inventory: ["*.I?1?"]   # fnmatch '?' avoids '[' char-class parsing for I[1]
  subsystems:
    - target: "example_model.DIV"
      instance: "div"
      solver: "festim"
      handler_script_path: "./09_cosim_online_step/festim_div_processor.py"
      handler_function: "FESTIMDivertorProcessor"
      params:
        area_m2: 140.0
        T_K: 600.0
        decay_const_per_h: 6.4e-6
      time_scale_coordination:
        mode: "runtime_coordinated"
        component_step_size_h: 0.00555   # Micro FEM sub-step ~20 s
```

- **Stateful Processor Contract**: `FESTIMDivertorProcessor` subclasses `AbstractTrackProcessor` (`initialize`, `process`, `get_mass_inventory`, `finalize`) with zero `.mo` source edits; `substitute_model` is forbidden;
- **Multi-Rate Coordination**: When macro (`36 s`) and micro (`~20 s`) steps are non-divisible, `RuntimeTimeScaleCoordinatorWrapper` applies FOH interpolation and an exact `remainder_h` sub-step to eliminate rounding drift.

??? example "Expand Full Configuration (`09_cosim_online_step.yaml`)"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "hour"
      startTime: 0.0
      stopTime: 100.0
      stepSize: 0.01
      variableFilter: "time|sds.I[1]|div.I[1]|coolant_pipe.I[1]|plasma.I[1]|blanket.I[1]"

    task:
      type: "cosim"
      mode: "online_step"
      auditor:
        enabled: true
        warn_threshold_g: 50.0
        kill_threshold_g: 1000.0
        patterns:
          inventory: ["*.I?1?"]
      subsystems:
        - target: "example_model.DIV"
          instance: "div"
          solver: "festim"
          handler_script_path: "./09_cosim_online_step/festim_div_processor.py"
          handler_function: "FESTIMDivertorProcessor"
          params:
            area_m2: 140.0
            T_K: 600.0
            decay_const_per_h: 6.4e-6
          time_scale_coordination:
            mode: "runtime_coordinated"
            component_step_size_h: 0.00555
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
        title: "TRICYS-FESTIM Divertor Multi-Rate Online Co-Simulation Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Expected Deliverables

```bash
tricys example --run 9
tricys run -c tricys/example/example_data/v2_examples/09_cosim_online_step.yaml --diagnose
```

- Runs bidirectional multi-rate lockstep (`0.01 h` macro / `0.00555 h` micro) with real-time `OnlineGlobalAuditor` closure tracking and tri-format reports (for the 48 h / 960-step dual-code benchmark, see [Layer 3 Topic 2: Shimada 2024 Divertor](../benchmarks/cosim_divertor_shimada2024.md)).
