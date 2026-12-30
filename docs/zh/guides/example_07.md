# 07 自定义插件与语义总线

- **配置文件**：`tricys/example/example_data/v2_examples/07_custom_plugin_pipeline.yaml`
- **插件脚本**：`tricys/example/example_data/v2_examples/plugins/tritium_reserve_auditor.py`
- **任务模式**：`task.type: "sweep"` + `plugins.postprocess`

## 1. 工程问题与物理目标

当内置算子无法覆盖定制化安全核算需求——例如评估在役储罐相对基准装填量（`6100.0 g`）的最低谷底是否跌破安全红线（`1000.0 g`）时，在不修改 TRICYS 核心源码的前提下声明式挂载外部 Python 后处理插件。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)；本例重点演示 **`plugins.postprocess` 外部插件挂载**、**物理语义总线解耦**与**毫秒级内存沙箱自检**：

```yaml
plugins:
  postprocess:
    - name: "tritium_reserve_auditor"
      script: "plugins/tritium_reserve_auditor.py"
      class: "TritiumReserveAuditorPlugin"
      params:
        baseline_loading_g: 6100.0
        safety_valley_redline_g: 1000.0
```

- **物理语义总线与 DAG 自动排序**：`TritiumReserveAuditorPlugin` 继承 `PostprocessPlugin`，声明 `requires` / `produces` 参与 Kahn 拓扑排序，并通过 `context.resolve_physics_variable(df, "sds_inventory")` 自动匹配存量列，避免硬编码特定模型符号；
- **零 OpenModelica 内存自检**：使用 `tricys plugin scaffold` 生成骨架、运行 `tricys plugin test <file.py> --json` 可在毫秒级完成 Mock 轨迹校验与 AST 安全扫描；
- **AST 安全沙箱红线**：外部插件严禁导入 `subprocess` / `pty` / `commands` / `multiprocessing` / `threading` / `socket` / `urllib.request` / `http.client` / `requests`，严禁调用 `eval()` / `exec()` / `compile()` / `__import__()` 及 `os.system` / `os.popen` / `os.spawn*` / `os.exec*` / `os.remove` / `os.unlink` / `os.rmdir` / `shutil.rmtree`（见 [安全沙箱与 Agent 闭环](../theory/platform_services_and_agent.md)）。

??? example "展开完整配置文件（`07_custom_plugin_pipeline.yaml`）"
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
      variableFilter: "time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]"

    task:
      type: "sweep"
      parallel: true
      max_workers: 8
      parameters:
        - name: "Conservative_LowBurnup_TBR_1.10"
          blanket.TBR: 1.10
          plasma.fb: 0.03
        - name: "High_Breeding_Nominal_TBR_1.18"
          blanket.TBR: 1.18
          plasma.fb: 0.06
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"

    plugins:
      postprocess:
        - name: "tritium_reserve_auditor"
          script: "plugins/tritium_reserve_auditor.py"
          class: "TritiumReserveAuditorPlugin"
          params:
            baseline_loading_g: 6100.0
            safety_valley_redline_g: 1000.0

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS 聚变堆自定义插件扩展与在役储罐安全裕度评估报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与实测参考输出

```bash
tricys plugin test tricys/example/example_data/v2_examples/plugins/tritium_reserve_auditor.py --json
tricys example --run 7
tricys run -c tricys/example/example_data/v2_examples/07_custom_plugin_pipeline.yaml --diagnose
```

![示例 07 自定义插件在役储罐安全谷底红线审计实测结果](../assets/images/guides/example_07_reserve_audit.png)

| 工况名称 | `blanket.TBR` / `plasma.fb` | 谷底最低存量 $I_{\min}$ (`g`) | 达谷时刻 $t_{\min}$ (`h`) | 相对 `1000 g` 红线裕度 (`g`) | 2000 h 末态 (`g`) | 插件审计判定 |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`Conservative_LowBurnup_TBR_1.10`** | `1.10` / `0.03` | **`391.06`** | `119.0` | **`-608.94`** | `2064.60` | **`VIOLATION`** |
| **`High_Breeding_Nominal_TBR_1.18`** | `1.18` / `0.06` | **`1173.94`** | `99.0` | **`+173.94`** | `4022.62` | **`PASS`** |
