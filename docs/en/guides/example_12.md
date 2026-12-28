# 12 Sweep + Nested Optimization

- **Config**: `tricys/example/example_data/v2_examples/12_sweep_nested_optimization.yaml`
- **Task Mode**: `task.type: "sweep"` + embedded `task.optimization`

## 1. Engineering Goal

Sweep **plasma burn fraction** (`plasma.fb`: `3%` conservative, `5%` baseline, `8%` advanced) externally while running nested bisection optimization at each operating point to map the feasible design envelope $(I_S^{0*}, \text{Required\_TBR}^*)$ satisfying $I_{\min} \ge 1000\text{ g}$ and $t_d \le 2500\text{ h}$.

## 2. Key Configuration Focus

Common Five-Pillar fields are covered in the [Schema 2.0 Configuration Guide](schema_configuration.md); this example composes **Example 01's parallel `sweep`** directly with **Example 11's `optimization` block**:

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

- **Per-Case Parallel Inversion**: Each outer `plasma.fb` point inherits `optimization` independently in parallel workers and aggregates all converged $(I_S^{0*}, \text{Required\_TBR}^*)$ solutions into a single comparative summary table;
- **Multi-Threshold Support**: `inner.target_metric.threshold` accepts either a scalar (e.g., `2500.0`) or a list (e.g., `[2200.0, 2500.0]`) to evaluate multiple doubling targets in one sweep.

??? example "Expand Full Configuration (`12_sweep_nested_optimization.yaml`)"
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
        title: "TRICYS Sweep with Embedded Nested Optimization Report"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. Execution & Measured Reference Output

```bash
tricys example --run 12
tricys run -c tricys/example/example_data/v2_examples/12_sweep_nested_optimization.yaml --diagnose
```

![Example 12 Sweep + Embedded Nested Optimization Across Burn Fractions](../assets/images/guides/example_12_sweep_opt.png)

| Case Name | `plasma.fb` | Optimal $I_{S,0}^*$ (`g`) | Critical $\text{TBR}_R^*$ | Measured Nadir $I_{\min}$ (`g`) | Measured $t_d$ (`h`) | Status |
| :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| **`Burnup_3pct_Conservative`** | `3%` | `> 5000.0` *(upper bound)* | `> 1.25` *(upper bound)* | `inf` | `inf` | **Bound-clipped** (widen bounds) |
| **`Burnup_5pct_Baseline`** | `5%` | **`2968.75`** | **`1.2313`** | `1012.29` | `2486.60` | **Converged** |
| **`Burnup_8pct_Advanced`** | `8%` | **`2640.63`** | **`1.2062`** | `1012.72` | `2491.21` | **Converged** |

- **Engineering Insight**: Raising burn fraction from `5%` to `8%` reduces minimum startup inventory by `328 g` (`-11.1%`) and required breeding ratio by `0.025`; at `3%`, the `[5000 g, 1.25]` bounds cannot satisfy both constraints within `2500 h`, exposing the low-burnup feasibility boundary.
