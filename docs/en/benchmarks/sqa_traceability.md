# V&V Taxonomy & SQA Traceability Matrix

Aligned with nuclear software quality assurance principles (**ASME V&V / NQA-1** and **INL TMAP8** practice), TRICYS V2.0 separates **Verification**, **Validation**, and **Benchmarking** evidence and maintains an explicit requirement-to-code-to-test-to-CI traceability matrix.

---

## 1. Verification vs. Validation vs. Benchmarking Taxonomy

| Evidence Class | Nuclear SQA Definition | Current TRICYS V2.0 Coverage | Transparent Scope Boundaries |
| :--- | :--- | :--- | :--- |
| **Verification (Mathematical & Numerical)** | Confirms the solver accurately solves the specified mathematical equations (analytical solutions, convergence order, conservation) | • Track 1 closed-form analytical vs. Track 2 stiff DAE parity (`Abdou 2021` 292 markers; `dual_basis` hour/second invariance tests);<br>• Cross-layer timestep convergence suite (`run_timestep_convergence.py`);<br>• Topic 2 FESTIM 1D 5-level timestep convergence (observed orders `1.33–1.46`) and 1D/2D mesh refinement;<br>• Plant-wide mass closure residuals `10⁻¹¹ ~ 10⁻⁷ g` (`OnlineGlobalAuditor` 960/960 steps clean). | Topic 2 2D 10-pulse trace `CuCrZr` breakthrough still varies by `8.52%` between medium and fine meshes and is explicitly disclosed. |
| **Benchmarking (Cross-Code & Literature)** | Quantitative cross-comparison against peer simulation codes or published reactor benchmarks | • **Layer 1**: Abdou 2021 DEMO (292 markers, TBR MRE `0.65%–0.73%`), Jin 2026 CFEDR (27-metric MRE `0.402%`), Meschini 2023 ARC (20-d MRE `0.0119%`, 3-yr vs. TMAP8 gold `0.0000%`);<br>• **Layer 2**: Four-way TRICYS vs. SciPy / PathSim / TMAP8 single-run & workflow suites;<br>• **Layer 3**: Matched-dose 2D FESTIM vs. TMAP8 (`+0.14%` W), `h2iso` / DWSIM 9.0.5 vs. Aspen Plus. | Cross-code benchmarks disclose all undisclosed commercial parameters (e.g., Topic 3 hydraulic `C6`) across 4 explicit evidence tiers. |
| **Validation (Experimental Comparison)** | Direct quantitative comparison against physical facility measurements | • Component transport/VLE parameters inherit experimentally anchored literature datasets (Shimada 2024 divertor retention/permeation framework; Wang/Zhang cryogenic distillation datasets);<br>• **Full-plant 0D closed loops**: No continuous D-T demonstration power-plant dataset yet exists globally; system-level assurance therefore relies on Verification + Benchmarking. | Cross-code benchmark agreement is never conflated with full-plant experimental validation. |

---

## 2. SQA Requirement-to-Test Traceability Matrix

All core requirements are version-controlled in the main repository and continuously gated by `.github/workflows/build_test.yml` and `.github/workflows/deploy_docs.yml`:

| Req ID | Engineering / Safety Requirement | Core Source Modules | Automated Pytest Suites (`test/`) | Collected Tests | CI Gate / V&V Link |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **`REQ-01`** | **Explicit Time-Base Governance**: Strictly align user hours with SI seconds without 3600× drift | `tricys/core/schema.py`<br>`tricys/analysis/dual_basis.py` | `test/core/test_time_base_crosscheck.py`<br>`test/core/test_time_unit_governance.py`<br>`test/test_dual_basis_decay_units.py` | **7** | `build_test` + Layer 1 |
| **`REQ-02`** | **Plant-Wide Mass-Conservation Auditing**: Reject untrusted baselines; emit `status: "unconfigured"` if unpatterned | `tricys/plugins/auditor/offline.py`<br>`tricys/plugins/auditor/online.py`<br>`tricys/plugins/safety_plugin.py` | `test/core/test_auditor_initial_mass.py`<br>`test/core/test_model_auditor.py`<br>`test/analysis/test_static_alarm.py` | **24** | `build_test` + Ex 06/09 + Layer 3 Topic 2 |
| **`REQ-03`** | **Strict Job-Failure Propagation**: Any failed job exits non-zero (`JobExecutionError`) | `tricys/workflow/base.py`<br>`tricys/simulation/engines/*.py` | `test/core/test_job_failure_propagation.py` | **6** | `build_test` |
| **`REQ-04`** | **Dual-Track Inverse Optimization**: Auto-route linear plants to Track 1 and thresholded plants to Track 2 | `tricys/analysis/dual_basis.py`<br>`tricys/analysis/optimizer.py` | `test/analysis/test_optimization_engine.py`<br>`test/analysis/test_metric_v2.py` | **19** | `build_test` + Ex 11/12 + Layer 1/2 |
| **`REQ-05`** | **Three Standardized Co-Sim Engines**: `offline_table` (fail-fast), `online_step` (lockstep), `parameter_injection` (port checks) | `tricys/simulation/engines/`<br>`tricys/online_cosim/runtime.py`<br>`tricys/core/interceptor.py`<br>`tricys/core/submodel_replacer.py` | `test/core/test_cosim_bugfix_regressions.py`<br>`test/test_dwsim_handler.py`<br>`test/core/test_interceptor.py`<br>`test/core/test_submodel_replacer.py` | **31** | `build_test` + Ex 08–10 + Layer 3 All Topics |
| **`REQ-06`** | **Microkernel DAG & AST Plugin Sandbox**: Kahn topological ordering and static blocking of unsafe imports/calls | `tricys/workflow/builder.py`<br>`tricys/workflow/pipeline.py`<br>`tricys/workflow/registry.py` | `test/workflow/test_builder.py`<br>`test/workflow/test_pipeline.py`<br>`test/workflow/test_registry.py` | **10** | `build_test` + Ex 07 |
| **`REQ-07`** | **FOC Non-Periodic Pulse Schedule Compilation**: `PULSE`/`DWELL`/`REPEAT` injection with unit alignment | `tricys/core/foc.py` | `test/core/test_foc_compiler.py`<br>`test/core/test_foc_time_base.py` | **43** | `build_test` + Ex 05 + Layer 2 Workflow 3 |
| **`REQ-08`** | **4-Tier Self-Healing & Anti-Hallucination CLI**: `--diagnose` `diagnostics.json` and `model inspect/review` | `tricys/core/diagnostics.py`<br>`tricys/core/introspect.py`<br>`tricys/main.py` | `test/core/test_diagnostics.py`<br>`test/core/test_introspect.py`<br>`test/test_v2_cli.py`<br>`test/workflow/test_agent_native_v3.py` | **46** | `build_test` |
| **`REQ-09`** | **Schema 2.0 Validation, V1 Compatibility & Multi-File `package.mo` Staging** | `tricys/core/schema.py`<br>`tricys/core/modelica.py` | `test/core/test_schema_v2.py`<br>`test/core/test_multifile_package_staging.py`<br>`test/test_example_runner.py` | **28** | `build_test` + Container Job 2 |
| **Total** | **9 Core Engineering & Safety Requirements** | — | Collected via `python tools/generate_docs_artifacts.py` and executed via `pytest` (`214 passed, 0 failed`) | **214** | See [Verification & Convergence](verification_convergence.md) |

---

## 3. Continuous Integration & Regression Baseline

- **Public Repository CI (`.github/workflows/build_test.yml`)**: Every push and PR runs:
  1. `Core Unit Tests & V2 Examples DAG Validation`: Executes `pytest -v -m build_test test` (**161 passed** out of `459` total tests in `test/`) plus `pytest test/test_example_runner.py` across all 12 official examples;
  2. `Container Multi-Physics Environment Validation`: Runs Example 01 end-to-end inside `ghcr.io/asipp-neutronics/tricys:latest` as non-root `appuser`.
- **Containerized Cross-Layer Regression Baseline**: **43/43 passing checks** inside the unified All-in-One image (`25` core benchmark integrity, boundary-contract, and timestep-convergence tests in `tricys_benchmarks/tests/` + `5` extended archive & traceability guards + `13` core co-sim/DWSIM regressions).
- **Documentation Gate (`.github/workflows/deploy_docs.yml`)**: Enforces `mkdocs build --strict` so broken links or markup warnings block deployment.
