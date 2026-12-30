# 11 双层嵌套二分优化

- **配置文件**：`tricys/example/example_data/v2_examples/11_optimize_nested_bisection.yaml`
- **任务模式**：`task.type: "optimize"`（`track2_bisection` / `nested_bisection`）

## 1. 工程问题与物理目标

面向 `plasma.fb: 0.05` 标称工况，联合反演**最小启动装填量**（`sds.I_S_0`）与**临界氚增殖比**（`blanket.TBR`），同时满足两项工程硬约束：

1. **外层储备红线**：全过程 `min(sds.I[1]) >= 1000.0 g`；
2. **内层倍增目标**：`doubling_time(sds.I[1]) <= 2500.0 h`。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)，双轨逆向算法原理见 [刚性求解与逆向优化](../theory/inverse_optimization.md)；本例核心在于 **`task.optimization` 的 `outer` / `inner` 嵌套约束声明**：

```yaml
task:
  type: "optimize"
  track: "track2_bisection"
  algorithm: "nested_bisection"
  optimization:
    track: "track2_bisection"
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
      parameter: "blanket.TBR"
      metric_name: "Required_TBR"
      search_bounds: [1.05, 1.25]
      tolerance: 0.005
      max_iterations: 10
      target_metric:
        source: "sds.I[1]"
        evaluate: "doubling_time"
        threshold: 2500.0
        comparator: "<="
```

- **嵌套热启动加速**：外层每试探一个 `sds.I_S_0`，内层即收敛对应 `Required_TBR`，后续外层迭代自动继承上一轮内层根作为窄带热启动区间以减少仿真次数；
- **精简观测提速**：嵌套搜索会连续调用预编译二进制数十次，收紧 `variableFilter` 可将整轮优化压缩至数十秒。

??? example "展开完整配置文件（`11_optimize_nested_bisection.yaml`）"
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
      type: "optimize"
      track: "track2_bisection"
      algorithm: "nested_bisection"
      parallel: false
      parameters:
        plasma.fb: 0.05
      optimization:
        track: "track2_bisection"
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
          parameter: "blanket.TBR"
          metric_name: "Required_TBR"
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
        title: "TRICYS 双层嵌套二分优化 (自持启动库存与 TBR 协同求解报告)"
        formats: ["markdown"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 11
tricys run -c tricys/example/example_data/v2_examples/11_optimize_nested_bisection.yaml --diagnose
```

| 收敛指标 | 实测值 | 单位 | 约束校核 |
| :--- | ---: | :---: | :--- |
| 最优最小启动存量 `sds.I_S_0*` | **`2968.75`** | `g` | 外层收敛（容差 `20 g`） |
| 最优临界增殖比 `Required_TBR*` | **`1.2313`** | `—` | 内层收敛（容差 `0.005`） |
| 实测谷底存量 `Min_Value_for_sds.I_S_0` | **`1012.29`** | `g` | 满足 `>= 1000.0 g` ✓ |
| 实测倍增时间 `Doubling_Time` | **`2486.60`** | `h` | 满足 `<= 2500.0 h` ✓ |

![示例 11 双层嵌套二分优化收敛最优轨迹](../assets/images/guides/example_11_output.png)
