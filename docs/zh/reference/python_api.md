# Python API 参考

TRICYS V2.0 采用清晰分层的模块化 Python 包结构，支持以库模式嵌入科学计算脚本、自定义工作流插件与外部多物理场协同处理器。

---

## 1. 核心包架构一览

| 包路径 | 核心模块与关键类 / 函数 | 核心职责 |
| :--- | :--- | :--- |
| **`tricys.core`** | `schema.py` (`TricysV2Config`, `TricysConfig`, `is_v2_config`), `modelica.py`, `jobs.py`, `interceptor.py`, `submodel_replacer.py`, `introspect.py` (`introspect_model`), `model_auditor.py` (`ModelAuditor`), `diagnostics.py` (`DiagnosticsBarrier`, `DiagnosticsClassifier`), `semantic.py` (`PhysicsSemanticResolver`), `foc.py`, `sampling.py` | Schema 2.0 强类型 DTO、OMC 底层桥接、模型自省/审计、四级诊断屏障与 30 项物理语义总线 |
| **`tricys.workflow`** | `base.py` (`PreprocessPlugin`, `PostprocessPlugin`, `PluginMetadata`, `JobExecutionError`, `SecurityValidationError`), `context.py` (`PipelineContext`, `SimulationJobResult`), `builder.py` (`PipelineBuilder`), `pipeline.py` (`WorkflowPipeline`), `registry.py` (`PluginRegistry`), `cli_helper.py`, `testing.py` (`create_mock_context`) | 三阶段微内核流水线、Kahn DAG 拓扑排序、插件注册与 AST 安全沙箱、零 OMC 内存 Mock 测试 |
| **`tricys.simulation`** | `simulation.py` (`main`), `engines/standard.py`, `engines/offline_table.py`, `engines/online_step.py`, `engines/param_inject.py` | 仿真编排入口与 4 大标准化执行引擎 |
| **`tricys.online_cosim`** | `processor_base.py` (`AbstractTrackProcessor`), `processor_wrappers.py` (`RuntimeTimeScaleCoordinatorWrapper`, `LocalMassCompensatorWrapper`, `ShadowFMUFallbackWrapper`), `schema.py` (`UnifiedStateVector`, `TrackResult`, `TrackProcessorContext`), `oms_runtime.py`, `runtime.py`, `topology.py` | OMSimulator / SSP / FMI 宏步长锁步在线协同运行时与三大工程韧性包装器 |
| **`tricys.analysis`** | `metric.py`, `optimizer.py` (`OptimizationEngine`, `NestedBisectionOptimizer`, `BisectionOptimizer`), `dual_basis.py` (`DualBasisOptimizer`), `salib.py`, `tritium_cycle.py`, `hdf5_support.py` | 特征算子、双轨自持优化（Track 1 / Track 2）、Sobol 全局灵敏度与 HDF5 后处理 |
| **`tricys.plugins`** | `storage_plugin.py`, `safety_plugin.py`, `sensitivity_plugin.py`, `report_plugin.py`, `static_alarm.py`, `auditor/offline.py`, `auditor/online.py` (`OnlineGlobalAuditor`) | 内置存储、离线/在线质量守恒审计、灵敏度与报告后处理插件 |
| **`tricys.visualizer`** | `main.py`, `report/templates.py`, `report/figures.py` | Dash/Plotly HDF5 交互看板与 Markdown/DOCX/PDF 三格式报告生成引擎 |

---

## 2. 已注册内置插件与引擎清单

通过 `tricys plugin list --json` 可在运行时动态查询全部注册组件：

- **前处理插件（`preprocess`，4 项）**：`compiler`（别名 `modelica_compiler`）、`foc`（`foc_injector`）、`interceptor`（`interceptor_builder`）、`setup`（`isolation`, `job_generator`, `modelica_setup`, `simulation_setup`）。
- **仿真引擎（`engine`，4 项）**：`standard`、`offline_table`（`offline_cosim`）、`online_step`（`fmi_online`, `online_cosim`, `online_oms`）、`param_inject`（`parameter_injection`）。
- **后处理插件（`postprocess`，6 项）**：`storage`（`hdf5_storage` 等）、`safety`（`audit`, `auditor`, `mass_conservation`, `offline_auditor`, `safety_auditor`, `static_alarm`）、`sensitivity_analysis`（`sensitivity`）、`report`（`analysis_report`, `baseline_plot` 等）、`csv_export`、`metric`。

---

## 3. 核心扩展契约源码文档（Auto-Generated）

### 3.1 工作流上下文与结果契约（`tricys.workflow.context`）

::: tricys.workflow.context.SimulationJobResult
    options:
      show_root_heading: true
      show_source: false

::: tricys.workflow.context.PipelineContext
    options:
      show_root_heading: true
      show_source: false

### 3.2 插件基类与异常契约（`tricys.workflow.base`）

::: tricys.workflow.base.PreprocessPlugin
    options:
      show_root_heading: true
      show_source: false

::: tricys.workflow.base.PostprocessPlugin
    options:
      show_root_heading: true
      show_source: false

::: tricys.workflow.base.JobExecutionError
    options:
      show_root_heading: true
      show_source: false

### 3.3 在线协同处理器契约（`tricys.online_cosim.processor_base`）

::: tricys.online_cosim.processor_base.AbstractTrackProcessor
    options:
      show_root_heading: true
      show_source: false

### 3.4 强类型配置、语义总线与优化审计契约（`tricys.core` / `tricys.analysis` / `tricys.plugins`）

::: tricys.core.schema.TricysV2Config
    options:
      show_root_heading: true
      show_source: false
      members:
        - from_dict
        - to_dict

::: tricys.core.semantic.PhysicsSemanticResolver
    options:
      show_root_heading: true
      show_source: false
      members:
        - resolve_variable
        - match_column

::: tricys.core.diagnostics.DiagnosticsBarrier
    options:
      show_root_heading: true
      show_source: false

::: tricys.analysis.dual_basis.DualBasisOptimizer
    options:
      show_root_heading: true
      show_source: false
      members:
        - solve

::: tricys.analysis.optimizer.NestedBisectionOptimizer
    options:
      show_root_heading: true
      show_source: false

::: tricys.plugins.safety_plugin.SafetyAuditorPlugin
    options:
      show_root_heading: true
      show_source: false
      show_bases: false
      members:
        - run

::: tricys.plugins.auditor.online.OnlineGlobalAuditor
    options:
      show_root_heading: true
      show_source: false
      members:
        - to_report_dict
