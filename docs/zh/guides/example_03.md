# 03 Sobol 全局灵敏度

- **配置文件**：`tricys/example/example_data/v2_examples/03_sensitivity_sobol_gsa.yaml`
- **任务模式**：`task.type: "sensitivity"`（`method: "sobol"`）

## 1. 工程问题与物理目标

面对全厂关键设计参数的不确定性（`blanket.TBR ∈ [1.05, 1.25]`、`plasma.fb ∈ [0.02, 0.08]`），通过 **SALib Sobol 拟随机采样与方差分解** 定量辨识各参数对末态储罐存量的一阶主效应（$S_1$）与总阶交互效应（$S_T$）。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例重点配置 **Saltelli 采样参数与不确定性区间**：

```yaml
task:
  type: "sensitivity"
  method: "sobol"       # 支持 sobol | latin | morris
  samples: 8            # 基础样本数 N，总仿真次数 = N * (2D + 2) = 32
  seed: 42              # 固定随机种子确保可复现
  parallel: true
  max_workers: 8
  parameters:
    blanket.TBR: [1.05, 1.25]
    plasma.fb: [0.02, 0.08]
```

- **轻量化采样提速**：灵敏度任务需批量运行大量样本，将 `variableFilter` 精简为 `"time|sds.I[1]"` 并缩短 `stopTime: 500.0`、`stepSize: 1.0`，显著降低磁盘与内存开销；
- **采样规模权衡**：官方示例默认 `samples: 8`（32 次仿真）便于秒级体验；正式科研排序建议提升至 `64–256` 以收窄置信区间（详见 [脉冲调度与全局敏度](../theory/foc_and_sensitivity.md)）。

??? example "展开完整配置文件（`03_sensitivity_sobol_gsa.yaml`）"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "second"
      stopTime: 500.0
      stepSize: 1.0
      method: "dassl"
      variableFilter: "time|sds.I[1]"

    task:
      type: "sensitivity"
      method: "sobol"
      samples: 8
      seed: 42
      parallel: true
      max_workers: 8
      parameters:
        blanket.TBR: [1.05, 1.25]
        plasma.fb: [0.02, 0.08]
      metrics:
        final_storage:
          source: "sds.I[1]"
          evaluate: "final_value"

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS 高维参数全局灵敏度与方差分解专题报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 3
tricys run -c tricys/example/example_data/v2_examples/03_sensitivity_sobol_gsa.yaml --diagnose
```

![示例 03 Sobol 方差分解与响应面实测结果](../assets/images/guides/example_03_sobol.png)

| 参数 | 取值区间 | 一阶主效应 $S_1$ (± 95% CI) | 总效应指数 $S_T$ (± 95% CI) | 500 h 末态存量响应范围 |
| :--- | :---: | :---: | :---: | :---: |
| **`plasma.fb`** | `[0.02, 0.08]` | `0.086 ± 0.747` | **`0.618 ± 1.118`** | 全域 `986.57 – 2206.96 g`<br>（均值 `1704.92 g`，标准差 `335.88 g`） |
| **`blanket.TBR`** | `[1.05, 1.25]` | `-0.134 ± 0.272` | **`0.170 ± 0.266`** | 同上 |

!!! note "小样本统计噪声说明"
    `samples: 8`（32 次样本）仅用于快速流程演示，小样本下置信区间较宽且一阶指标可能出现微小负值统计噪声；生产级定量排序请提升 `samples` 至 `64–256`。
