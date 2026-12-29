# Reference Manuals & YAML Template Catalog

`skills/tricys-agent/` uses **progressive disclosure**: `SKILL.md` holds core directives and routing while 6 specialized manuals and 13 universal placeholder-driven Schema 2.0 templates are loaded on demand so agent context stays lean and accurate.

---

## 1. Six Bundled Reference Manuals (`skills/tricys-agent/references/`)

| File | Core Content | When the Agent Loads It |
| :--- | :--- | :--- |
| `abdou_1986_mrt_remediation.md` | Abdou 1986 Mean Residence Time (MRT) methodology, three-track SI seconds compliance, and 6 remediation rules | Step 1/2 when `model review` flags model defects |
| `abdou_2021_physics_rules.md` | Fusion fuel self-sufficiency sanity bounds ($\mathrm{TBR}_R$, $I_S^{0*}$, $t_d$, $f_b$, $\eta_f$) | Step 7 engineering interpretation and sanity checking |
| `cosimulation_framework_guide.md` | Full `offline_table` / `online_step` / `parameter_injection` contracts, port checks & 5D↔6D bridging | Configuring or debugging any multi-scale co-simulation |
| `docker_container_guide.md` | `tricys_allinone` runtime, dual-side live mount, `appuser` conventions & solver paths | Executing container runs or invoking FESTIM / DWSIM / `h2iso` |
| `plugin_development_guide.md` | `PreprocessPlugin` / `PostprocessPlugin` patterns, semantic bus queries & plugin troubleshooting matrix | Authoring, testing, or debugging custom Python plugins |
| `multi_model_adaptation_guide.md` | Public benchmarks (DEMO/CFEDR/ARC), directory `package.mo`, multi-file `aux_files`, exclusion auditing, and `terminate()` guardrails | Adapting multi-file libraries, multi-species models, or directory packages |

---

## 2. Thirteen Universal Schema 2.0 Templates (`skills/tricys-agent/templates/`)

All templates are **model-agnostic placeholder skeletons** usable by any third-party or benchmark Modelica model. During Step 4 (Synthesize), the agent selects the closest template below and replaces placeholders with live symbols from `tricys model inspect --json`:

| Template File | Workflow Category | Matching Task Guide |
| :--- | :--- | :--- |
| `01_sweep_startup_template.yaml` | Multi-case parameter sweep & startup inventory | [01 Multi-Case Sweep](../guides/example_01.md) |
| `02_simulate_pulsed_bisection_template.yaml` | Pulsed transient & bisection `Required_TBR` | [02 Transient & Bisection TBR](../guides/example_02.md) |
| `03_sensitivity_sobol_template.yaml` | SALib Sobol global sensitivity analysis | [03 Sobol Global Sensitivity](../guides/example_03.md) |
| `04_pulse_width_sweep_template.yaml` | Pulse duty-factor sweep & feasibility boundary | [04 Pulse Width Sweep](../guides/example_04.md) |
| `05_simulate_foc_template.yaml` | Declarative `.foc` multi-phase pulsed schedule | [05 FOC Pulsed Schedule](../guides/example_05.md) |
| `06_mass_balance_audit_template.yaml` | Plant-wide closed-loop mass conservation audit | [06 Mass Conservation Audit](../guides/example_06.md) |
| `07_custom_plugin_pipeline_template.yaml` | Custom AST-safe plugin & semantic bus pipeline | [07 Custom Plugins & Semantic Bus](../guides/example_07.md) |
| `08_cosim_subsystem_template.yaml` | `offline_table` co-simulation (DWSIM) | [08 Offline Table (DWSIM)](../guides/example_08.md) |
| `09_cosim_online_step_template.yaml` | `online_step` co-simulation (FESTIM / SSP) | [09 Online Step (FESTIM)](../guides/example_09.md) |
| `10_cosim_parameter_injection_template.yaml` | `parameter_injection` co-simulation (`h2iso`) | [10 Parameter Injection (h2iso)](../guides/example_10.md) |
| `11_optimize_nested_bisection_template.yaml` | Nested bisection inverse self-sufficiency | [11 Nested Bisection Optimization](../guides/example_11.md) |
| `12_sweep_nested_optimization_template.yaml` | Sweep-embedded nested optimization design window | [12 Sweep + Nested Optimization](../guides/example_12.md) |
| `13_multifile_calibrated_simulate_template.yaml` | Multi-file / `package.mo` / external calibration (`aux_files` + `override_file`/`SHA-256` + mixed-unit audit) | [Schema 2.0 Configuration](../guides/schema_configuration.md) |
