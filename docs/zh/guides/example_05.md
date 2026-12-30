# 05 FOC 动态脉冲调度

- **配置文件**：`tricys/example/example_data/v2_examples/05_simulate_foc_pulsed_scenario.yaml`
- **调度协议**：`tricys/example/example_data/example_foc/example_scenario_mix.foc`
- **任务模式**：`task.type: "simulate"` + `scenario.pulse`

## 1. 工程问题与物理目标

模拟包含多阶段燃烧、停堆检修与嵌套重复周期（`PULSE` / `DWELL` / `REPEAT`）的非周期聚变堆运行计划，验证复杂动态调度对储罐峰谷波动与启动亏空的真实影响。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例核心在于 **`scenario.pulse` 动态注入 `.foc` 协议**：

```yaml
scenario:
  variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]|i_iss.I[1]|plasma.I[1]|pulseSource.y"
  pulse:
    foc_file: "../example_foc/example_scenario_mix.foc"
    foc_component: "pulseSource"
    strategy: "table"  # 可选 "table" (FOC_TablePulse) 或 "array" (FOC_ArrayPulse)
```

- **双编译策略**：`strategy: "table"` 生成外部查表型脉冲源（适合超长周期、千级事件），`strategy: "array"` 生成内置数组脉冲源（详见 [脉冲调度与全局敏度](../theory/foc_and_sensitivity.md)）；
- **波形联动观测**：将 `pulseSource.y` 纳入 `variableFilter`，便于报告同步对照输入脉冲包络与 SDS 储罐响应；
- **FOC 时基头规范**：`.foc` 文件头须显式声明 `TIME_UNIT` 与 `TIME_CONVERSION`（`NONE` 或 `hour_to_second`），由 `FOCInjectorPlugin` 自动对齐模型时基，杜绝 3600 倍失真。

??? example "展开完整配置文件（`05_simulate_foc_pulsed_scenario.yaml`）"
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
        title: "TRICYS 聚变运行周期 (FOC) 动态脉冲混合工况仿真审查报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 5
tricys run -c tricys/example/example_data/v2_examples/05_simulate_foc_pulsed_scenario.yaml --diagnose
```

| 指标 | 实测基准值 | 单位 |
| :--- | ---: | :---: |
| `peak_inventory` | `3051.98` | `g` |
| `final_inventory` | `3051.98` | `g` |
| `startup_inventory` | `2057.77` | `g` |

![示例 05 FOC 非周期脉冲调度响应实测图](../assets/images/guides/example_05_output.png)
