<div align="center">

<img src="./tricys_v2_banner.png" alt="TRICYS V2.0 — Fusion Reactor Tritium Fuel Cycle Simulation Platform" width="100%" />

# TRICYS

**TR**itium **I**ntegrated **CY**cle **S**imulation — An Open-Source, Modular, Multi-Scale Fusion Reactor Tritium Fuel Cycle Platform

[![CI](https://github.com/asipp-neutronics/tricys/actions/workflows/build_test.yml/badge.svg)](https://github.com/asipp-neutronics/tricys/actions/workflows/build_test.yml)
[![Version](https://img.shields.io/badge/version-2.0.2-blue.svg)](./pyproject.toml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![OpenModelica](https://img.shields.io/badge/OpenModelica-1.27%2B-E31E24.svg)](https://openmodelica.org/)
[![Docker](https://img.shields.io/badge/Docker-All--in--One-2496ED.svg?logo=docker&logoColor=white)](https://github.com/asipp-neutronics/tricys/pkgs/container/tricys)
[![Docs](https://img.shields.io/badge/Docs-Online-FF6F00.svg)](https://asipp-neutronics.github.io/tricys/)
[![License](https://img.shields.io/badge/License-Apache--2.0-2EA44F.svg)](./LICENSE)

**English** · [简体中文](README_zh.md) · [Documentation](https://asipp-neutronics.github.io/tricys/) · [Quick Start](#quick-start) · [Benchmarks](#verification--benchmarks) · [AgentSkill](#ai-coding-agent-skill)

</div>

---

## Overview

**TRICYS V2.0** is an open-source, declarative, multi-scale simulation platform for **plant-wide magnetic-confinement fusion tritium fuel cycles**. Built on **Python 3.10+** and **OpenModelica 1.27+ (Modelica 4.0 acausal DAEs)**, TRICYS acts as the plant-wide system backbone and multi-scale orchestrator—bridging stiff 0D fuel cycle dynamics with specialist open-source solvers (**FESTIM 2.0 / DOLFINx**, **DWSIM 9.0.5**, **`h2iso`**, and **OpenMC**) under strict nuclear-grade mass conservation.

### Key Capabilities

| Capability | Highlights |
| :--- | :--- |
| **Plant-Wide 0D Dynamics** | Acausal Modelica 4.0 (OpenModelica) stiff DAE modeling with exact pulse event localization, staged holdup thresholds, and declarative `.foc` schedules |
| **Self-Sufficiency & Global UQ** | Dual-track joint inversion of required TBR (`TBR_R`) and minimum SDS startup inventory (Track 1 analytical / Track 2 nested bisection), plus SALib GSA |
| **Multi-Scale Co-Simulation** | Three standardized paradigms: `offline_table` (DWSIM 9.0.5), `online_step` (FESTIM 2.0 / SSP-FMI), and `parameter_injection` (`h2iso`) |
| **Mass Auditing & Safety** | Explicit `time_base` governance, static `model review`, offline/online mass closure auditing, AST plugin sandboxing, and `--diagnose` self-healing |
| **Visualization & Reports** | Single-container OMEdit, Vue 3 + Three.js 3D console, GoView digital twin, Dash HDF5 explorer, and automated MD/DOCX/PDF engineering reports |
| **Native AI `AgentSkill`** | Bundled [`skills/tricys-agent/`](./skills/tricys-agent/SKILL.md) for zero-hallucination introspection, autonomous plugin authoring, and self-healing runs |

---

## Quick Start

### Option A: Docker All-in-One (Recommended)

Includes **OpenModelica 1.27.1**, **FESTIM 2.0 / DOLFINx 0.9.0**, **DWSIM 9.0.5 (.NET 8)**, **FMPy / PathSim / SciPy**, and the full web/3D/HDF5 stack in one reproducible image (with automatic Windows 11 WSLg and Linux X11 GUI forwarding):

```bash
# 1. Clone and start the All-in-One container
git clone https://github.com/asipp-neutronics/tricys.git
cd tricys
docker pull ghcr.io/asipp-neutronics/tricys:latest
docker compose up -d

# 2. Enter as non-root appuser (UID 1000) and run Example 01 (multi-case sweep)
docker exec -it -u appuser tricys_allinone bash
tricys example --run 1
```

Once started, open the bundled services directly in your host browser (or run `OMEdit &` inside the container for graphical modeling):

| Service | Host URL | Purpose |
| :--- | :--- | :--- |
| **3D Web Console (Nginx Gateway)** | http://localhost:8080 | Vue 3 + Three.js studio, job queue & live WebSocket monitor |
| **GoView Digital Twin** | http://localhost:8080/goview/ *(or `:3020`)* | Low-code plant telemetry dashboard & 3D scene widgets |
| **HDF5 Interactive Explorer** | http://localhost:8080/hdf5/ *(or `:8050`)* | Dash/Plotly multi-case trajectory overlays & CSV export |
| **FastAPI Interactive Docs** | http://localhost:8000/docs | RESTful API & Swagger UI (`/api/v1/health`) |

### Option B: Local Python + OpenModelica (Pure 0D & Development)

Requires **Python ≥ 3.10** and **OpenModelica ≥ 1.27** (`OMPython >= 4.0.0`, `OMSimulator`):

```bash
pip install -e ".[dev,docs]"
tricys example --validate
tricys run -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml --diagnose
```

<details>
<summary><b>Minimal Closed-Loop Example (Schema 2.0 YAML &amp; Reference Sanity Values)</b></summary>

Save as `quickstart_cycle.yaml` at the repository root and run `tricys validate -c quickstart_cycle.yaml && tricys run -c quickstart_cycle.yaml --diagnose`:

```yaml
version: "2.0"
model:
  fileName: "tricys/example/example_data/example_model_single/example_model.mo"
  modelName: "example_model.Cycle"
scenario:
  time_base: "second"
  stopTime: 2000.0
  stepSize: 0.5
  method: "dassl"
  variableFilter: "time|sds.I[1]|blanket.I[1]"
task:
  type: "simulate"
  parameters:
    blanket.TBR: 1.10
    plasma.fb: 0.05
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
  launch_on_finish: false
  report:
    enabled: true
    formats: ["markdown"]
```

Expected reference metrics on `example_model.Cycle`: `peak_inventory = 3000.00 g`, SDS nadir `986.84 g` at `t = 109.0 h`, `startup_inventory = 2013.16 g`, `final_inventory = 2566.14 g`, `blanket.I[1](2000 h) = 235.17 g`.

</details>

---

## Verification & Benchmarks

TRICYS V2.0 maintains a **three-layer V&V architecture** (with full companion suites in the standalone companion `tricys_benchmarks` repository and `214` SQA-tracked regression tests across 9 requirements in `test/`):

| Layer | Benchmark Suite | Key Verified Outcome |
| :--- | :--- | :--- |
| **Layer 1: Reference 0D V&V** | **Abdou 2021 DEMO** (292 points) · **Jin 2026 CFEDR** (27 metrics) · **Meschini 2023 ARC** (20 d & 3 yr) | DEMO TBR MRE **`0.65%–0.73%`**; CFEDR MRE **`0.402%`** (mass residual `2.489e-07 g`); ARC 20 d MRE **`0.0119%`** & 3 yr vs. TMAP8 **`0.0000%`** |
| **Layer 2: Cross-Platform 0D** | **TRICYS** vs. **SciPy** / **PathSim** / **INL TMAP8** (single-run + 3 workflows) | `24.9×` compile amortization; 5,760 exact pulses in **`17.56 s`** (vs. `174.05 s` SciPy); `N=64` sweep in **`18.91 s`** (**`5.99×`** faster than SciPy, 23-line YAML) |
| **Layer 3: Multi-Scale Co-Sim** | **Wang 2022 ISS (`h2iso`)** · **Shimada 2024 Divertor (FESTIM/TMAP8)** · **Zhang 2026 I-ISS (DWSIM 9.0.5)** | FESTIM vs. TMAP8 2D W retention **`+0.14%`**; corrects `41.4×` 0D divertor underprediction & `343–461 g` ISS startup distortion; `OnlineGlobalAuditor` residual `10⁻¹¹ g` |

---

## AI Coding Agent Skill (Official Companion Agent)

TRICYS ships its official companion AI Agent skill at [`skills/tricys-agent/`](./skills/tricys-agent/SKILL.md), compatible with Antigravity, Claude Code, Cursor, Codex, and Gemini CLI. Rather than replacing TRICYS with ad-hoc scripts, **`tricys-agent` operates strictly through TRICYS's deterministic toolchain**:

- **Explicit Scope & Safe Model Editing**: Defines a **3-tier model applicability boundary** (Tier 1 native 0D/multi-compartment/SSP, Tier 2 co-simulation extended, Tier 3 out-of-scope handoff) and a **6-step safe Modelica modification protocol** (baseline snapshot, minimal edit, live `--omc-check` compiler gate, conservation regression, ablation check, doc/test sync).
- **Zero-Hallucination & Multi-File Introspection**: Enforces `tricys model review [--aux-file ...] [--profile ssp] [--omc-check] --json` and `tricys model inspect --json` (supporting directory `package.mo`, recursive `extends`, 3-track SI time bases, and state semantic categorization) before synthesizing any YAML config.
- **Autonomous Plugin & Self-Healing Loop**: Scaffolds and verifies AST-sandboxed plugins in milliseconds (`tricys plugin test --json`), enforces offline `warn_threshold_g` / `kill_threshold_g` mass audits, and iterates automatically on `diagnostics.json` (`--diagnose`, including `ERR_MODEL_TERMINATE`).
- **Universal Progressive Assets**: Bundles **6 domain reference manuals** (`skills/tricys-agent/references/`) and **13 model-agnostic placeholder Schema 2.0 templates** (`skills/tricys-agent/templates/`, including multi-file `aux_files` + `override_file`/`SHA-256` calibration).

---

## Documentation & Ecosystem

| Documentation Section | Direct Topic Links | Best For |
| :--- | :--- | :--- |
| **[Getting Started](https://asipp-neutronics.github.io/tricys/tutorials/quickstart.html)** | [Environment Setup](https://asipp-neutronics.github.io/tricys/tutorials/quickstart.html#setup) · [5-Minute Example](https://asipp-neutronics.github.io/tricys/tutorials/quickstart.html#quickstart) · [V1→V2 Migration](https://asipp-neutronics.github.io/tricys/tutorials/quickstart.html#migration) | Docker / Local / HPC deployment & first closed-loop run |
| **[Guides](https://asipp-neutronics.github.io/tricys/guides/index.html)** | [Schema 2.0 Guide](https://asipp-neutronics.github.io/tricys/guides/schema_configuration.html) · [12 Examples](https://asipp-neutronics.github.io/tricys/guides/index.html) · [Visualization Platform](https://asipp-neutronics.github.io/tricys/platform/index.html) · [AgentSkill](https://asipp-neutronics.github.io/tricys/agent_skill/index.html) | Sweeps, Sobol, FOC, co-simulation, 3D platform & AI agents |
| **[Theory & Architecture](https://asipp-neutronics.github.io/tricys/theory/field_landscape.html)** | [Ecosystem & Scope](https://asipp-neutronics.github.io/tricys/theory/ecosystem_and_positioning.html) · [Fuel Cycle Dynamics](https://asipp-neutronics.github.io/tricys/theory/fuel_cycle_modeling.html) · [Co-Simulation](https://asipp-neutronics.github.io/tricys/theory/cosim/index.html) · [Software Architecture](https://asipp-neutronics.github.io/tricys/theory/software_engineering.html) | Governing equations, dual-track inversion, 3 co-sim paradigms & microkernel |
| **[Benchmarks](https://asipp-neutronics.github.io/tricys/benchmarks/overview.html)** | [Convergence & SQA](https://asipp-neutronics.github.io/tricys/benchmarks/sqa_traceability.html) · [Layer 1 Papers](https://asipp-neutronics.github.io/tricys/benchmarks/abdou_2021_demo.html) · [Layer 2 Cross-Platform](https://asipp-neutronics.github.io/tricys/benchmarks/cross_platform.html) · [Layer 3 Co-Sim](https://asipp-neutronics.github.io/tricys/benchmarks/cosim_divertor_shimada2024.html) | Literature reproduction, cross-code speedups & audit evidence |
| **[Reference & Community](https://asipp-neutronics.github.io/tricys/reference/cli_reference.html)** | [CLI Reference](https://asipp-neutronics.github.io/tricys/reference/cli_reference.html) · [Schema 2.0 Spec](https://asipp-neutronics.github.io/tricys/reference/schema_2_0_spec.html) · [Python API](https://asipp-neutronics.github.io/tricys/reference/python_api.html) · [Material Properties](https://asipp-neutronics.github.io/tricys/reference/material_properties.html) · [Troubleshooting](https://asipp-neutronics.github.io/tricys/reference/troubleshooting.html) | Parameter lookup, API integration, 4-tier self-healing & citations |

TRICYS is designed to interoperate cleanly with the wider open-source fusion ecosystem: **OpenMC / MCNP** (upstream 3D neutronics $\mathrm{TBR}_A$), **FESTIM 2.0 / INL TMAP8** (1D–3D material PDEs), **DWSIM 9.0.5 / `h2iso`** (cryogenic distillation MESH/VLE), **UKAEA BLUEMIRA** (conceptual sizing), and **PathSim / SciPy** (0D cross-verification).

---

## Citation

If TRICYS contributes to your research, please cite the platform software and relevant benchmark papers:

```bibtex
@software{tricys2026,
  title   = {TRICYS: A Multi-Scale Integrated Simulation Platform for Fusion Reactor Tritium Fuel Cycle},
  author  = {{TRICYS Development Team (ASIPP)}},
  version = {2.0.2},
  year    = {2026},
  url     = {https://github.com/asipp-neutronics/tricys}
}
```

<details>
<summary><b>V&amp;V &amp; Multi-Scale Benchmark References (6 BibTeX Entries)</b></summary>

```bibtex
@article{abdou2021physics,
  title   = {Physics and technology considerations for the deuterium--tritium fuel cycle and conditions for tritium fuel self-sufficiency},
  author  = {Abdou, M. A. and Riva, M. and Ying, A. and Day, C. and Loarte, A. and Baylor, L. R. and Humrickhouse, P. and Fuerst, T. F. and Cho, S.},
  journal = {Nuclear Fusion},
  volume  = {61},
  number  = {1},
  pages   = {013001},
  year    = {2021},
  doi     = {10.1088/1741-4326/abbf35}
}

@article{jin2026cfedr,
  title   = {CFEDR tritium fuel cycle model and tritium self-sufficiency analysis},
  author  = {Jin, Chuan and Zhang, Xiaokang and Gui, Long and Jiang, Yingwu and Zheng, Shanliang},
  journal = {Fusion Engineering and Design},
  volume  = {228},
  pages   = {115766},
  year    = {2026},
  doi     = {10.1016/j.fusengdes.2026.115766}
}

@article{meschini2023arc,
  title   = {Modeling and analysis of the tritium fuel cycle for ARC- and STEP-class D-T fusion power plants},
  author  = {Meschini, Samuele and Ferry, Sara E. and Delaporte-Mathurin, R{\'e}mi and Whyte, Dennis G.},
  journal = {Nuclear Fusion},
  volume  = {63},
  number  = {12},
  pages   = {126005},
  year    = {2023},
  doi     = {10.1088/1741-4326/acf3fc}
}

@article{wang2022cfetr_iss,
  title   = {Hydrogen isotope inventory evaluation of hydrogen isotopes separation system of CFETR using Aspen Plus simulator},
  author  = {Wang, X. and Zeng, Q. and Shi, W. and Chen, H.},
  journal = {Fusion Engineering and Design},
  volume  = {177},
  pages   = {113078},
  year    = {2022},
  doi     = {10.1016/j.fusengdes.2022.113078}
}

@article{shimada2024tritium,
  title   = {Toward a high-fidelity tritium transport modeling for retention and permeation experiments},
  author  = {Shimada, M. and Simon, P.-C. A. and Icenhour, C. T. and Singh, G.},
  journal = {Fusion Engineering and Design},
  volume  = {203},
  pages   = {114438},
  year    = {2024},
  doi     = {10.1016/j.fusengdes.2024.114438}
}

@article{zhang2026iiss,
  title   = {Optimization of tritium inventory in an isotope separation system based on Aspen Plus},
  author  = {Zhang, S. and Lan, Y. and Zhang, X. and Zheng, S.},
  journal = {International Journal of Hydrogen Energy},
  volume  = {277},
  pages   = {157600},
  year    = {2026},
  doi     = {10.1016/j.ijhydene.2026.157600}
}
```

</details>

---

## Contributing & License

- **Issues & PRs**: Welcome via [GitHub Issues](https://github.com/asipp-neutronics/tricys/issues). Before opening a PR, please run:
  ```bash
  ruff check tricys test
  pytest -m build_test test
  tricys example --validate
  ```
- **License**: Released under the [Apache-2.0 License](./LICENSE) (Copyright © 2024–2026 ASIPP). The bundled GoView digital twin frontend (`tricys_goview`) retains its upstream **MIT License**.
