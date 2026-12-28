# 02 单堆瞬态与二分 TBR

- **配置文件**：`tricys/example/example_data/v2_examples/02_simulate_pulsed_transient.yaml`
- **任务模式**：`task.type: "simulate"`（内嵌 `bisection_search`）

## 1. 工程问题与物理目标

在给定基准燃烧工况（`plasma.fb: 0.05`）下，同步观察全厂各子系统（SDS、Blanket、WDS、TEP、I-ISS）的瞬态存量演化，并自动二分反求满足 **2 年倍增时间**（`63072000.0 s`）的临界氚增殖比 `Required_TBR`。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例核心在于 `task.metrics` 中挂载的 **`bisection_search` 闭环二分算子**：

```yaml
  metrics:
    Required_TBR:
      evaluate: "bisection_search"
      parameter: "blanket.TBR"
      search_bounds: [1.0, 1.4]
      tolerance: 0.001
      max_iterations: 15
      target_metric:
        source: "sds.I[1]"
        evaluate: "doubling_time"
        threshold: 63072000.0  # 2 年（秒: 2 * 365 * 86400 s）
```

- **执行层闭环寻优**：`bisection_search` 在仿真执行阶段自动迭代 `blanket.TBR`，直至 `doubling_time` 逼近 `threshold` 或区间宽度小于 `tolerance`（`0.001`）；
- **时间单位对齐**：底层 `time_base: "second"` 下倍增时间阈值采用 SI 秒（`63072000.0 s`），若模型以年或小时为单位须同步匹配 `threshold` 口径。

??? example "展开完整配置文件（`02_simulate_pulsed_transient.yaml`）"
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
      type: "simulate"
      parallel: true
      parameters:
        blanket.TBR: 1.12
        plasma.fb: 0.05
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"
        Required_TBR:
          evaluate: "bisection_search"
          parameter: "blanket.TBR"
          search_bounds: [1.0, 1.4]
          tolerance: 0.001
          max_iterations: 15
          target_metric:
            source: "sds.I[1]"
            evaluate: "doubling_time"
            threshold: 63072000.0

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS 单堆瞬态脉冲响应与全系统质量平衡审查报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 2
tricys run -c tricys/example/example_data/v2_examples/02_simulate_pulsed_transient.yaml --diagnose
```

| 指标 | 实测基准值 | 单位 |
| :--- | ---: | :---: |
| `peak_inventory` | `3000.00` | `g` |
| `final_inventory` | `2898.64` | `g` |
| **`Required_TBR`**（二分收敛） | **`1.0234`** | `—` |
| `Doubling_Time_for_Required_TBR` | `2691.56` | `h` |

![示例 02 单堆瞬态响应实测图](../assets/images/guides/example_02_output.png)
