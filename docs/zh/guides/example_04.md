# 04 脉冲占空比扫描

- **配置文件**：`tricys/example/example_data/v2_examples/04_sweep_pulse_width_required_tbr.yaml`
- **任务模式**：`task.type: "sweep"`（外层扫描 + 逐点内嵌 `bisection_search`）

## 1. 工程问题与物理目标

针对聚变电厂不同脉冲占空比（`pulseSource.width`：`100%` 连续、`80%` 脉冲、`60%` 脉冲），量化停堆间歇对启动存量亏空及满足 1500 h 倍增约束所需临界增殖比 `Required_TBR` 的惩罚效应。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例演示**外层 `sweep` 与内层 `bisection_search` 组合调用**：

```yaml
task:
  type: "sweep"
  parallel: true
  max_workers: 8
  parameters:
    - name: "Width_100_Continuous"
      pulseSource.width: 100.0
    - name: "Width_80_Pulsed"
      pulseSource.width: 80.0
    - name: "Width_60_Pulsed"
      pulseSource.width: 60.0
  metrics:
    Required_TBR:
      evaluate: "bisection_search"
      parameter: "blanket.TBR"
      search_bounds: [1.0, 1.5]
      tolerance: 0.001
      max_iterations: 15
      target_metric:
        source: "sds.I[1]"
        evaluate: "doubling_time"
        threshold: 1500.0
```

- **逐工况独立二分**：外层每切换一个 `pulseSource.width`，内层自动执行独立的 `bisection_search` 收敛对应的 `Required_TBR`；
- **不可行边界透明披露**：当低占空比导致目标约束在 `search_bounds: [1.0, 1.5]` 内无解时，引擎诚实返回 `inf` 而非静默截断，直接揭示工程可行域边界。

??? example "展开完整配置文件（`04_sweep_pulse_width_required_tbr.yaml`）"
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
      type: "sweep"
      parallel: true
      max_workers: 8
      parameters:
        - name: "Width_100_Continuous"
          pulseSource.width: 100.0
        - name: "Width_80_Pulsed"
          pulseSource.width: 80.0
        - name: "Width_60_Pulsed"
          pulseSource.width: 60.0
      metrics:
        startup_inventory:
          source: "sds.I[1]"
          evaluate: "startup_inventory"
          unit: "g"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"
          unit: "g"
        Required_TBR:
          evaluate: "bisection_search"
          parameter: "blanket.TBR"
          search_bounds: [1.0, 1.5]
          tolerance: 0.001
          max_iterations: 15
          target_metric:
            source: "sds.I[1]"
            evaluate: "doubling_time"
            threshold: 1500.0

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS 脉冲占空比变工况自持启动亏空与临界产氚比分析报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 4
tricys run -c tricys/example/example_data/v2_examples/04_sweep_pulse_width_required_tbr.yaml --diagnose
```

![示例 04 脉冲占空比扫描轨迹与临界产氚比实测结果](../assets/images/guides/example_04_pulse_width.png)

| 工况名称 | `pulseSource.width` | 启动存量 `startup_inventory` (`g`) | 2000 h 末态存量 (`g`) | 临界增殖比 `Required_TBR`（$t_d \le 1500\text{ h}$） |
| :--- | :---: | ---: | ---: | :---: |
| **`Width_100_Continuous`** | `100%` | `1907.07` | `2427.67` | **`1.3877`** |
| **`Width_80_Pulsed`** | `80%` | `1816.34` | `2721.44` | **`1.4258`** |
| **`Width_60_Pulsed`** | `60%` | `1711.79` | `2588.70` | **`> 1.50`（`inf`，超出搜索上界）** |

- **物理结论**：降低脉冲占空比（`100% → 80% → 60%`）虽略微缓和初期启动亏空，但有效产氚时间占比下降导致 `Required_TBR` 急剧抬升，在 `60%` 占空比下已突破 `[1.0, 1.5]` 预设工程搜索上限。
