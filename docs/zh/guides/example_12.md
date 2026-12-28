# 12 扫描内嵌双层优化

- **配置文件**：`tricys/example/example_data/v2_examples/12_sweep_nested_optimization.yaml`
- **任务模式**：`task.type: "sweep"` + 内嵌 `task.optimization`

## 1. 工程问题与物理目标

外层扫描不同**等离子体燃烧份额**（`plasma.fb`：`3%` 保守 / `5%` 基准 / `8%` 先进），在每个工况点自动执行双层嵌套二分优化，求解满足 $I_{\min} \ge 1000\text{ g}$ 与 $t_d \le 2500\text{ h}$ 的最优设计窗口解族 $(I_S^{0*}, \text{Required\_TBR}^*)$。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例将**示例 01 的并行 `sweep`** 与**示例 11 的 `optimization`** 直接组合：

```yaml
task:
  type: "sweep"
  parallel: true
  max_workers: 4
  parameters:
    - name: "Burnup_3pct_Conservative"
      plasma.fb: 0.03
    - name: "Burnup_5pct_Baseline"
      plasma.fb: 0.05
    - name: "Burnup_8pct_Advanced"
      plasma.fb: 0.08
  optimization:
    track: "track2_bisection"
    algorithm: "nested_bisection"
    outer:
      parameter: "sds.I_S_0"
      search_bounds: [1000.0, 5000.0]
    inner:
      parameter: "blanket.TBR"
      search_bounds: [1.05, 1.25]
```

- **逐点并行优化**：每个外层 `plasma.fb` 工况自动继承同一 `optimization` 块并独立求解，最终将各工况的 $(I_S^{0*}, \text{Required\_TBR}^*)$ 汇总入单张对比表；
- **多阈值列表支持**：`inner.target_metric.threshold` 除单值标量（如 `2500.0`）外，亦支持多值列表（如 `[2200.0, 2500.0]`）一次性扫描多档倍增目标。

??? example "展开完整配置文件（`12_sweep_nested_optimization.yaml`）"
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
      variableFilter: "time|sds.I[1]|blanket.I[1]|blanket.TBR|wds.I[1]"

    task:
      type: "sweep"
      parallel: true
      max_workers: 4
      parameters:
        - name: "Burnup_3pct_Conservative"
          plasma.fb: 0.03
        - name: "Burnup_5pct_Baseline"
          plasma.fb: 0.05
        - name: "Burnup_8pct_Advanced"
          plasma.fb: 0.08
      optimization:
        track: "track2_bisection"
        algorithm: "nested_bisection"
        outer:
          parameter: "sds.I_S_0"
          search_bounds: [1000.0, 5000.0]
          tolerance: 20.0
          max_iterations: 10
          target_metric:
            source: "sds.I[1]"
            evaluate: "min_value"
            threshold: 1000.0
            comparator: ">="
        inner:
          metric_name: "Required_TBR"
          parameter: "blanket.TBR"
          search_bounds: [1.05, 1.25]
          tolerance: 0.005
          max_iterations: 10
          target_metric:
            source: "sds.I[1]"
            evaluate: "doubling_time"
            threshold: 2500.0
            comparator: "<="

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS 多工况参数扫描内嵌双层优化工程分析报告 (Sweep with Nested Optimization)"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 12
tricys run -c tricys/example/example_data/v2_examples/12_sweep_nested_optimization.yaml --diagnose
```

![示例 12 多燃烧份额扫参内嵌双层优化实测结果](../assets/images/guides/example_12_sweep_opt.png)

| 工况名称 | `plasma.fb` | 最优启动装填 $I_{S,0}^*$ (`g`) | 临界增殖比 $\text{TBR}_R^*$ | 实测储罐谷底 $I_{\min}$ (`g`) | 实测倍增时间 $t_d$ (`h`) | 收敛状态 |
| :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| **`Burnup_3pct_Conservative`** | `3%` | `> 5000.0` *(触达上界)* | `> 1.25` *(触达上界)* | `inf` | `inf` | **触达搜索上界**（需放宽区间） |
| **`Burnup_5pct_Baseline`** | `5%` | **`2968.75`** | **`1.2313`** | `1012.29` | `2486.60` | **可行收敛** |
| **`Burnup_8pct_Advanced`** | `8%` | **`2640.63`** | **`1.2062`** | `1012.72` | `2491.21` | **可行收敛** |

- **工程洞察**：燃烧份额从 `5%` 提升至 `8%` 可同步将最小启动存量降低 `328 g`（`-11.1%`）并将所需增殖比下压 `0.025`；而在 `3%` 保守低燃烧份额下，原配置搜索上界 `[5000 g, 1.25]` 已不足以在 `2500 h` 内同时满足安全谷底与倍增约束，清晰暴露出低燃烧份额的工程设计红线。
