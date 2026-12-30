# 01 多工况参数扫描

- **配置文件**：`tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml`
- **任务模式**：`task.type: "sweep"`（命名工况并行扫描）

## 1. 工程问题与物理目标

在聚变堆概念设计与运行工况评估阶段，横向对比不同**等离子体燃烧份额**（`plasma.fb`：`3%–8%`）与**包层氚增殖比**（`blanket.TBR`：`1.08–1.22`）组合下，全厂启动氚存量亏空与自持边界演化。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例重点演示**命名工况列表（`task.parameters`）**与三项自持核心指标的批量并行提取：

```yaml
task:
  type: "sweep"
  parallel: true
  max_workers: 8
  parameters:
    - name: "Case_1_Direct_DT_Baseline"
      blanket.TBR: 1.10
      plasma.fb: 0.05
    - name: "Case_2_LowBurnup_Conservative"
      blanket.TBR: 1.08
      plasma.fb: 0.03
    - name: "Case_3_Advanced_High_Breeding"
      blanket.TBR: 1.22
      plasma.fb: 0.08
```

- **命名工况分组**：每条记录中的 `name` 自动作为 HDF5 `/jobs` 索引键、多曲线图例及对比报告表头；
- **一次编译摊销**：开启 `parallel: true` 后，编译器仅构建一次 `example_model.Cycle` 原生二进制，3 个工况在隔离沙箱并发执行（内层 Worker 自动锁定单核防死锁）。

??? example "展开完整配置文件（`01_sweep_startup_self_sufficiency.yaml`）"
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
        - name: "Case_1_Direct_DT_Baseline"
          blanket.TBR: 1.10
          plasma.fb: 0.05
        - name: "Case_2_LowBurnup_Conservative"
          blanket.TBR: 1.08
          plasma.fb: 0.03
        - name: "Case_3_Advanced_High_Breeding"
          blanket.TBR: 1.22
          plasma.fb: 0.08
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
        title: "TRICYS 聚变堆多工况参数扫描与氚自持评估工程报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys example --run 1
tricys run -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml --diagnose
```

| 工况名称 | `blanket.TBR` | `plasma.fb` | `peak_inventory` [`g`] | `final_inventory` [`g`] | `startup_inventory` [`g`] |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `Case_1_Direct_DT_Baseline` | `1.10` | `0.05` | `3000.00` | `2566.14` | `2013.16` |
| `Case_2_LowBurnup_Conservative` | `1.08` | `0.03` | `3000.00` | `1732.10` | `2621.71` |
| `Case_3_Advanced_High_Breeding` | `1.22` | `0.08` | `4847.28` | `4847.28` | `1623.23` |

![示例 01 多工况 SDS 存量演化实测图](../assets/images/guides/example_01_output.png)
