# 10 参数注入协同 (h2iso)

- **配置文件**：`tricys/example/example_data/v2_examples/10_cosim_parameter_injection.yaml`
- **外部求解脚本**：`10_cosim_parameter_injection/run_h2iso_wang2022.py`
- **代理适配库**：`10_cosim_parameter_injection/Generic_ISS_Adapters.mo`（依赖 `Generic_ISS.mo`）
- **任务模式**：`task.type: "cosim"`，`mode: "parameter_injection"`

!!! info "运行环境要求"
    `injection_type: "handler"` 实时求解模式需挂载可选依赖 **`h2iso`**（置于同级 `../h2iso`；`docker compose` 通过 `H2ISO_PATH` 覆盖，`tricys_benchmarks` 脚本通过 `H2ISO_ROOT` 指定）；若仅测试代理替换与 `-overrideFile` 注入，可将 `injection_type` 设为 `"file"` 直接复用内置 `override_cycle.txt`。

## 1. 工程问题与物理目标

针对 **Wang (2022)** CFETR 多塔低温精馏流程（ISS-I 四塔与 ISS-O 三塔），在全厂仿真前由 `h2iso` 严密求解 6 组分 MESH 稳态分配，再通过 0-D 动态代理适配器与 `-overrideFile` 实现 **5000 小时**长周期秒级动态推演。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)，5D↔6D 元素守恒桥接推导见 [参数注入协同](../theory/cosim_parameter_injection.md)；本例核心在于**任务级前置求解配置**与**显式 `substitute_model` 子模型替换**：

```yaml
task:
  type: "cosim"
  mode: "parameter_injection"
  injection_type: "handler"      # "handler" 实时调用脚本求解 | "file" 复用已有覆盖文件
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

- **唯一显式替换模式**：`parameter_injection` 是全框架**唯一必须显式声明 `substitute_model` 与 `substitute_file`** 的协同模式，替换前由 `submodel_replacer.py` 强制校验端口因果与零悬空连接；
- **多塔联合替换与 5D↔6D 桥接**：`subsystems` 同时替换 `I_ISS` 与 `O_ISS`，由 `Generic_ISS_Adapters.mo` 完成全厂 5 维原子流与化工 6 维分子流的守恒升降维，并通过 `TRICYS_HANDLER_PARAMS` 向脚本传参。

??? example "展开完整配置文件（`10_cosim_parameter_injection.yaml`）"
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
        title: "TRICYS 聚变堆多物理场协同仿真报告 (基于 Wang 2022 真实求解的参数注入)"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与预期产出

```bash
tricys example --run 10
tricys run -c tricys/example/example_data/v2_examples/10_cosim_parameter_injection.yaml --diagnose
```

- 前置求解生成 `override_cycle.txt` 并注入 0-D 代理模型，数十秒内完成 5000 h 全厂动态演化（完整 240 h 6 组分基准见 [Layer 3 专题 1：Wang 2022 ISS](../benchmarks/cosim_h2iso_wang2022.md)）。
