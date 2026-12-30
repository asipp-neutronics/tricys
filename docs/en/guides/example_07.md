# 07 Custom Plugins & Semantic Bus

- **Config**: `tricys/example/example_data/v2_examples/07_custom_plugin_pipeline.yaml`
- **Plugin Script**: `tricys/example/example_data/v2_examples/plugins/tritium_reserve_auditor.py`
- **Task Mode**: `task.type: "sweep"` + `plugins.postprocess`

## 1. Engineering Goal

Mount a custom external Python postprocessor without modifying TRICYS core code—checking whether active storage minima drop below a `1000.0 g` safety redline relative to a `6100.0 g` baseline loading.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example highlights **`plugins.postprocess` mounting**, the **30-concept Physics Semantic Bus**, and **in-memory sandbox testing**:

```yaml
plugins:
  postprocess:
    - name: "tritium_reserve_auditor"
      script: "plugins/tritium_reserve_auditor.py"
      class: "TritiumReserveAuditorPlugin"
      params:
        baseline_loading_g: 6100.0
        safety_valley_redline_g: 1000.0
```

- **Semantic Bus & Kahn DAG Sort**: `TritiumReserveAuditorPlugin` subclasses `PostprocessPlugin`, declares `requires` / `produces` for automatic Kahn ordering, and queries `context.resolve_physics_variable(df, "sds_inventory")` instead of hardcoding model-specific column names;
- **Zero-OpenModelica Testing**: Generate starters via `tricys plugin scaffold` and validate AST safety plus mock trajectories in milliseconds using `tricys plugin test <file.py> --json`;
- **AST Security Denylist**: External plugins cannot import `subprocess`, `pty`, `commands`, `multiprocessing`, `threading`, `socket`, `urllib.request`, `http.client`, or `requests`, nor invoke `eval()`, `exec()`, `compile()`, `__import__()`, `os.system`, `os.popen`, `os.spawn*`, `os.exec*`, `os.remove`, `os.unlink`, `os.rmdir`, or `shutil.rmtree` (see [Sandbox & Agent Loop](../theory/platform_services_and_agent.md)).

??? example "Expand Full Configuration (`07_custom_plugin_pipeline.yaml`)"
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
      variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]"

    task:
      type: "sweep"
      parallel: true
      max_workers: 8
      parameters:
        - name: "Conservative_LowBurnup_TBR_1.10"
          blanket.TBR: 1.10
          plasma.fb: 0.03
        - name: "High_Breeding_Nominal_TBR_1.18"
          blanket.TBR: 1.18
          plasma.fb: 0.06
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"

    plugins:
      postprocess:
        - name: "tritium_reserve_auditor"
          script: "plugins/tritium_reserve_auditor.py"
          class: "TritiumReserveAuditorPlugin"
          params:
            baseline_loading_g: 6100.0
            safety_valley_redline_g: 1000.0

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS Custom Plugin & Active Storage Safety Margin Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys plugin test tricys/example/example_data/v2_examples/plugins/tritium_reserve_auditor.py --json
tricys example --run 7
tricys run -c tricys/example/example_data/v2_examples/07_custom_plugin_pipeline.yaml --diagnose
```

![Example 07 Custom Plugin Active Storage Safety Redline Audit](../assets/images/guides/example_07_reserve_audit.png)

| Case Name | `blanket.TBR` / `plasma.fb` | Nadir $I_{\min}$ (`g`) | Time $t_{\min}$ (`h`) | Margin vs. `1000 g` (`g`) | 2000 h Final (`g`) | Audit Verdict |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`Conservative_LowBurnup_TBR_1.10`** | `1.10` / `0.03` | **`391.06`** | `119.0` | **`-608.94`** | `2064.60` | **`VIOLATION`** |
| **`High_Breeding_Nominal_TBR_1.18`** | `1.18` / `0.06` | **`1173.94`** | `99.0` | **`+173.94`** | `4022.62` | **`PASS`** |
