# 06 全系统质量守恒审计

- **配置文件**：`tricys/example/example_data/v2_examples/06_simulate_mass_conservation_audit.yaml`
- **任务模式**：`task.type: "simulate"` + `task.auditor`

## 1. 工程问题与物理目标

在新 Modelica 燃料循环模型接入或拓扑修改后，对全厂各子系统存量、产氚、滞留、泄漏、衰变与燃烧流股开展**闭环质量连续性审计**，及时排查建模漏项或数值积分漂移。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例核心在于**全账本变量捕获**与 **`task.auditor` 通配符归集**：

```yaml
scenario:
  variableFilter: "time|.*\\.I.*|.*\\.cumulative_.*|.*_rate.*"

task:
  auditor:
    enabled: true
    warn_threshold_g: 0.5      # 残差告警阈值（g）
    kill_threshold_g: 50.0     # 残差熔断阈值（g），超限触发 ERR_MASS_BALANCE_VIOLATION
    patterns:
      inventory:          ["*.I?1?"]
      cumulative_sources: ["*blanket.cumulative_breed?1?"]
      leak:               ["*.leak_rate?1?"]
      decay:              ["*.decay_rate?1?"]
      cumulative_burn:    ["*plasma.cumulative_burn?1?"]
```

- **完整账本前提**：`variableFilter` 须覆盖所有存量（`I`）、累积源汇（`cumulative_*`）与速率项（`*_rate`），否则审计器无法闭合全厂账本；
- **`fnmatch` 通配符技巧**：由于 `[` 在 `fnmatch` 中表示字符类，匹配 Modelica 数组下标 `I[1]` 时须写为 `*.I?1?`（详参 [质量审计与语义本体](../theory/auditing_and_ontology.md)）。

??? example "展开完整配置文件（`06_simulate_mass_conservation_audit.yaml`）"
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
      variableFilter: "time|.*\\.I.*|.*\\.cumulative_.*|.*_rate.*"

    task:
      type: "simulate"
      parallel: true
      parameters:
        blanket.TBR: 1.10
        plasma.fb: 0.05
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"
      auditor:
        enabled: true
        warn_threshold_g: 0.5
        kill_threshold_g: 50.0
        patterns:
          inventory:
            - "*.I?1?"
          cumulative_sources:
            - "*blanket.cumulative_breed?1?"
          leak:
            - "*.leak_rate?1?"
          decay:
            - "*.decay_rate?1?"
          cumulative_burn:
            - "*plasma.cumulative_burn?1?"

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS 全厂动态物料平衡与闭环质量守恒审计工况报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 6
tricys run -c tricys/example/example_data/v2_examples/06_simulate_mass_conservation_audit.yaml --diagnose
```

| 指标 | 实测基准值 | 单位 |
| :--- | ---: | :---: |
| `peak_inventory` | `3000.00` | `g` |
| `final_inventory` | `2566.14` | `g` |
| 审计残差阈值 | 告警 `0.5 g` / 熔断 `50.0 g`（零告警通过） | `g` |

![示例 06 全厂质量守恒审计轨迹实测图](../assets/images/guides/example_06_output.png)
