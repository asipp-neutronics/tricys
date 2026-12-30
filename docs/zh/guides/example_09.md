# 09 在线步进协同 (FESTIM)

- **配置文件**：`tricys/example/example_data/v2_examples/09_cosim_online_step.yaml`
- **处理器类**：`09_cosim_online_step/festim_div_processor.py`（`FESTIMDivertorProcessor`）
- **任务模式**：`task.type: "cosim"`，`mode: "online_step"`

!!! info "运行环境要求"
    本示例依赖 **FESTIM 2.0 / DOLFINx 0.9.0** 与 **OMSimulator**，推荐在 `ghcr.io/asipp-neutronics/tricys:latest` All-in-One Docker 容器内运行。

## 1. 工程问题与物理目标

基于 SSP/FMI 宏步长锁步协议，将 **FESTIM 2.0 / DOLFINx** 偏滤器有限元求解器与全厂宏观模型双向实时耦合，解析 W/Cu/CuCrZr 多层铠装内的陷阱俘获与渗透时滞对冷却回路及 SDS 供料的动态反馈，并同步执行在线跨尺度质量守恒审计。

## 2. 本例关键配置聚焦

通用五大支柱字段详见 [Schema 2.0 配置指南](schema_configuration.md)，底层原理与三大韧性包装器详见 [在线步进协同](../theory/cosim_online_step.md)；本例重点配置**多速率时间协调**与**在线跨尺度审计**：

```yaml
scenario:
  time_base: "hour"
  stopTime: 100.0
  stepSize: 0.01              # 宏观通信步长 0.01 h (36 s)

task:
  type: "cosim"
  mode: "online_step"
  auditor:
    enabled: true
    warn_threshold_g: 50.0
    kill_threshold_g: 1000.0
    patterns:
      inventory: ["*.I?1?"]   # fnmatch 用 ? 避开 [ 字符类匹配 I[1]
  subsystems:
    - target: "example_model.DIV"
      instance: "div"
      solver: "festim"
      handler_script_path: "./09_cosim_online_step/festim_div_processor.py"
      handler_function: "FESTIMDivertorProcessor"
      params:
        area_m2: 140.0
        T_K: 600.0
        decay_const_per_h: 6.4e-6
      time_scale_coordination:
        mode: "runtime_coordinated"
        component_step_size_h: 0.00555   # 微观有限元子步长 ~20 s
```

- **有状态处理器契约**：`FESTIMDivertorProcessor` 继承 `AbstractTrackProcessor`，零 `.mo` 侵入实现 `initialize` / `process` / `get_mass_inventory` / `finalize`；**严禁**配置 `substitute_model`；
- **多速率协调**：当宏观步长（`36 s`）与微观有限元步长（`~20 s`）非整数倍时，`RuntimeTimeScaleCoordinatorWrapper` 自动使用 FOH 插值与余数子步（`remainder_h`）消除时间舍入误差。

??? example "展开完整配置文件（`09_cosim_online_step.yaml`）"
    ```yaml
    version: "2.0"

    model:
      fileName: "../example_model_single/example_model.mo"
      modelName: "example_model.Cycle"

    scenario:
      time_base: "hour"
      startTime: 0.0
      stopTime: 100.0
      stepSize: 0.01
      variableFilter: "time|sds.I[1]|div.I[1]|coolant_pipe.I[1]|plasma.I[1]|blanket.I[1]"

    task:
      type: "cosim"
      mode: "online_step"
      auditor:
        enabled: true
        warn_threshold_g: 50.0
        kill_threshold_g: 1000.0
        patterns:
          inventory: ["*.I?1?"]
      subsystems:
        - target: "example_model.DIV"
          instance: "div"
          solver: "festim"
          handler_script_path: "./09_cosim_online_step/festim_div_processor.py"
          handler_function: "FESTIMDivertorProcessor"
          params:
            area_m2: 140.0
            T_K: 600.0
            decay_const_per_h: 6.4e-6
          time_scale_coordination:
            mode: "runtime_coordinated"
            component_step_size_h: 0.00555
      metrics:
        peak_inventory:
          source: "sds.I[1]"
          evaluate: "peak_value"
        final_inventory:
          source: "sds.I[1]"
          evaluate: "final_value"

    visualizer:
      enabled: true
      launch_on_finish: true
      report:
        enabled: true
        title: "TRICYS-FESTIM 偏滤器材料输运微观有限元在线步进多速率协同仿真评估报告"
        formats: ["markdown", "docx", "pdf"]
    ```

## 3. 运行与预期产出

```bash
tricys example --run 9
tricys run -c tricys/example/example_data/v2_examples/09_cosim_online_step.yaml --diagnose
```

- 在 `0.01 h` 宏观步长与 `0.00555 h` 微观子步长下完成双向锁步推演，实时输出 `OnlineGlobalAuditor` 质量闭合轨迹与工程报告（完整 48 h / 960 步双代码验证见 [Layer 3 专题 2：Shimada 2024 偏滤器](../benchmarks/cosim_divertor_shimada2024.md)）。
