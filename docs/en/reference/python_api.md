# Python API Reference

TRICYS V2.0 is organized into cleanly layered Python packages supporting scriptable workflows, custom lifecycle plugins, and stateful multi-physics co-simulation processors.

---

## 1. Package Architecture Overview

| Package | Key Modules, Classes & Functions | Responsibility |
| :--- | :--- | :--- |
| **`tricys.core`** | `schema.py` (`TricysV2Config`, `TricysConfig`, `is_v2_config`), `modelica.py`, `jobs.py`, `interceptor.py`, `submodel_replacer.py`, `introspect.py` (`introspect_model`), `model_auditor.py` (`ModelAuditor`), `diagnostics.py` (`DiagnosticsBarrier`, `DiagnosticsClassifier`), `semantic.py` (`PhysicsSemanticResolver`), `foc.py`, `sampling.py` | Schema 2.0 Pydantic DTOs, OMC bridge, model introspection/auditing, 4-tier diagnostics barrier, and 30-concept Semantic Bus |
| **`tricys.workflow`** | `base.py` (`PreprocessPlugin`, `PostprocessPlugin`, `PluginMetadata`, `JobExecutionError`, `SecurityValidationError`), `context.py` (`PipelineContext`, `SimulationJobResult`), `builder.py` (`PipelineBuilder`), `pipeline.py` (`WorkflowPipeline`), `registry.py` (`PluginRegistry`), `cli_helper.py`, `testing.py` (`create_mock_context`) | Three-stage microkernel pipeline, Kahn DAG sorting, plugin registry with AST sandbox, and zero-OMC mock testing |
| **`tricys.simulation`** | `simulation.py` (`main`), `engines/standard.py`, `engines/offline_table.py`, `engines/online_step.py`, `engines/param_inject.py` | Simulation orchestration and 4 standardized execution engines |
| **`tricys.online_cosim`** | `processor_base.py` (`AbstractTrackProcessor`), `processor_wrappers.py` (`RuntimeTimeScaleCoordinatorWrapper`, `LocalMassCompensatorWrapper`, `ShadowFMUFallbackWrapper`), `schema.py` (`UnifiedStateVector`, `TrackResult`, `TrackProcessorContext`), `oms_runtime.py`, `runtime.py`, `topology.py` | OMSimulator / SSP / FMI lockstep online co-simulation runtime and 3 resilience wrappers |
| **`tricys.analysis`** | `metric.py`, `optimizer.py` (`OptimizationEngine`, `NestedBisectionOptimizer`, `BisectionOptimizer`), `dual_basis.py` (`DualBasisOptimizer`), `salib.py`, `tritium_cycle.py`, `hdf5_support.py` | Feature metrics, dual-track optimization (Track 1 / Track 2), Sobol GSA, and HDF5 post-processing |
| **`tricys.plugins`** | `storage_plugin.py`, `safety_plugin.py`, `sensitivity_plugin.py`, `report_plugin.py`, `static_alarm.py`, `auditor/offline.py`, `auditor/online.py` (`OnlineGlobalAuditor`) | Built-in storage, offline/online mass-balance auditing, sensitivity, and reporting plugins |
| **`tricys.visualizer`** | `main.py`, `report/templates.py`, `report/figures.py` | Dash/Plotly HDF5 explorer and Markdown/DOCX/PDF engineering report engine |

---

## 2. Built-In Registered Plugins & Engines

Run `tricys plugin list --json` to query the live capability registry:

- **Preprocess (`preprocess`, 4)**: `compiler` (`modelica_compiler`), `foc` (`foc_injector`), `interceptor` (`interceptor_builder`), `setup` (`isolation`, `job_generator`, `modelica_setup`, `simulation_setup`).
- **Engines (`engine`, 4)**: `standard`, `offline_table` (`offline_cosim`), `online_step` (`fmi_online`, `online_cosim`, `online_oms`), `param_inject` (`parameter_injection`).
- **Postprocess (`postprocess`, 6)**: `storage` (`hdf5_storage`, etc.), `safety` (`audit`, `auditor`, `mass_conservation`, `offline_auditor`, `safety_auditor`, `static_alarm`), `sensitivity_analysis` (`sensitivity`), `report` (`analysis_report`, `baseline_plot`, etc.), `csv_export`, `metric`.

---

## 3. Core Extension Contracts (Auto-Generated API Docs)

### 3.1 Workflow Context & Job Result (`tricys.workflow.context`)

::: tricys.workflow.context.SimulationJobResult
    options:
      show_root_heading: true
      show_source: false

::: tricys.workflow.context.PipelineContext
    options:
      show_root_heading: true
      show_source: false

### 3.2 Plugin Base Classes & Exceptions (`tricys.workflow.base`)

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

### 3.3 Online Co-Simulation Processor Contract (`tricys.online_cosim.processor_base`)

::: tricys.online_cosim.processor_base.AbstractTrackProcessor
    options:
      show_root_heading: true
      show_source: false

### 3.4 Configuration, Semantic Bus, Optimizer & Auditor Contracts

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
