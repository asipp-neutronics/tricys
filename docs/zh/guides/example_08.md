# 08 离线查表协同 (DWSIM)

- **配置文件**：`tricys/example/example_data/v2_examples/08_cosim_offline_table.yaml`
- **Handler 脚本**：`08_cosim_offline_table/dwsim_iss_handler.py`（`run_dwsim_simulation`）
- **流程资产**：`tricys/example/example_data/example_dwsim/T2_Threetowers4.dwxmz`
- **任务模式**：`task.type: "cosim"`，`mode: "offline_table"`

!!! info "运行环境要求"
    本示例调用原生 **DWSIM 9.0.5**（`.NET 8 + pythonnet`），推荐在 `ghcr.io/asipp-neutronics/tricys:latest` All-in-One Docker 容器内以 `-u appuser` 运行。

## 1. 工程问题与物理目标

针对同位素分离系统（`example_model.I_ISS`）多塔低温精馏流程，以全开源 **DWSIM 9.0.5** 替代商业 Aspen Plus，通过两阶段 **Run–Process–Rerun** 离线查表协同机制完成 Linux 容器内闭环耦合求解。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)，底层原理详见 [离线查表协同](../theory/cosim_offline_table.md)；本例核心在于 **`offline_table` 子系统拦截声明与 DWSIM Handler 参数**：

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

- **Handler 契约**：`run_dwsim_simulation(temp_in_csv, temp_out_csv, **params) -> dict` 读取第一阶段全厂入口流股，通过 `pythonnet` 驱动 DWSIM 9.0.5 求解 `T2_Threetowers4.dwxmz` 并写出出口响应表（严格 Fail-Fast，失败绝不静默回退）；
- **严禁指定 `substitute_model`**：`offline_table` 模式下子系统包裹模型（含 `CombiTimeTable`）由底层 `interceptor.py` 自动生成，配置中严禁显式填写 `substitute_model`；
- **流股观测校验**：`variableFilter` 额外捕获 `i_iss.to_SDS[1]`、`i_iss.to_WDS[1]` 用于核验第二阶段查表回注精度。

??? example "展开完整配置文件（`08_cosim_offline_table.yaml`）"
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
        title: "TRICYS 聚变堆多物理场协同仿真报告 (基于开源 DWSIM 的离线两阶段替代模式)"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与预期产出

```bash
tricys example --run 8
tricys run -c tricys/example/example_data/v2_examples/08_cosim_offline_table.yaml --diagnose
```

- 自动完成第一阶段初探仿真、DWSIM 9.0.5 响应表生成与第二阶段闭环重算，产出分离流股对比曲线与三格式工程报告（完整 120 h 变工况基准验证见 [Layer 3 专题 3：Zhang 2026 I-ISS](../benchmarks/cosim_dwsim_zhang2026.md)）。
