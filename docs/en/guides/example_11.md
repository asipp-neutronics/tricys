# 11 Nested Bisection Optimization

- **Config**: `tricys/example/example_data/v2_examples/11_optimize_nested_bisection.yaml`
- **Task Mode**: `task.type: "optimize"` (`track2_bisection` / `nested_bisection`)

## 1. Engineering Goal

At `plasma.fb: 0.05`, jointly invert **minimum startup inventory** (`sds.I_S_0`) and **critical breeding ratio** (`blanket.TBR`) satisfying two hard engineering bounds simultaneously:

1. **Outer reserve floor**: `min(sds.I[1]) >= 1000.0 g`;
2. **Inner doubling target**: `doubling_time(sds.I[1]) <= 2500.0 h`.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md), and dual-track theory in [Stiff Solvers & Optimization](../theory/inverse_optimization.md); this example focuses on **`task.optimization` nested `outer` / `inner` blocks**:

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

- **Warm-Start Bracketing**: For each outer `sds.I_S_0` trial, the inner loop converges `Required_TBR`, and subsequent outer iterations warm-start from the prior inner root to cut solver calls;
- **Signal Narrowing**: Keeping `variableFilter` focused on five signals allows dozens of precompiled binary evaluations to converge in tens of seconds.

??? example "Expand Full Configuration (`11_optimize_nested_bisection.yaml`)"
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
        title: "TRICYS Nested Bisection Self-Sufficiency Optimization Report"
        formats: ["markdown"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 11
tricys run -c tricys/example/example_data/v2_examples/11_optimize_nested_bisection.yaml --diagnose
```

| Converged Metric | Value | Unit | Constraint Check |
| :--- | ---: | :---: | :--- |
| Optimal startup loading `sds.I_S_0*` | **`2968.75`** | `g` | Outer converged (`tol 20 g`) |
| Optimal critical breeding ratio `Required_TBR*` | **`1.2313`** | `—` | Inner converged (`tol 0.005`) |
| Measured nadir `Min_Value_for_sds.I_S_0` | **`1012.29`** | `g` | Satisfies `>= 1000.0 g` ✓ |
| Measured doubling time `Doubling_Time` | **`2486.60`** | `h` | Satisfies `<= 2500.0 h` ✓ |

![Example 11 Nested Bisection Optimal Converged Trajectory](../assets/images/guides/example_11_output.png)
