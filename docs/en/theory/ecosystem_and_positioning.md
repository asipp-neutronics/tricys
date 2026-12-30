# Open-Source Ecosystem & Scope

TRICYS V2.0 is not designed to replace specialized 3D material-transport, process-chemistry, or neutronics solvers. Instead, it serves as the **plant-wide 0D tritium fuel cycle backbone and multi-scale orchestration hub**, complementing upstream and downstream open-source and commercial solvers. For the 2021–2026 research landscape and core industry bottlenecks, see [Field Landscape & Core Bottlenecks](field_landscape.md).

---

## 1. Open-Source Fusion Ecosystem Coupling Map

```mermaid
flowchart LR
    subgraph Up["Upstream Conceptual Design & Neutronics"]
        OpenMC["OpenMC / MCNP<br>(3D Neutronics TBR_A)"]
        Blue["UKAEA BLUEMIRA<br>(Systems Conceptual Design)"]
    end

    subgraph Core["TRICYS V2.0 (Apache-2.0 · OpenModelica 1.27)"]
        Sys["Plant-Wide 0D DAE Topology<br>Pulsing / FOC / Dual-Track Opt / SALib GSA"]
        Bus["Co-Sim Engines & Semantic Bus<br>offline_table · online_step · param_inject"]
        Audit["4-Layer Mass & Safety Defense<br>model review · Offline/Online Auditor"]
        Sys <--> Bus
        Sys --> Audit
    end

    subgraph Comp["Component & Process-Level High-Fidelity Solvers"]
        FEM["FESTIM 2.0 / INL TMAP8<br>(1D-3D Diffusion/Trapping PDE)"]
        Chem["DWSIM 9.0.5 / h2iso<br>(6-Species Cryo-Distillation MESH/VLE)"]
    end

    subgraph Down["Downstream & Frontier Extensions"]
        Out["HDF5 Archive · MD/DOCX/PDF Reports<br>Vue3 / GoView / Dash Visualization"]
        Future["RAMI / Dynamic PRA / Fleet Tritium Economics"]
    end

    OpenMC -->|"TBR_A & breeding profile"| Sys
    Blue -.->|"Reactor sizing & operating specs"| Sys
    Bus <-->|"online_step (SSP/FMU)"| FEM
    Bus <-->|"offline_table / param_inject"| Chem
    Audit --> Out
    Out -.-> Future
```

---

## 2. International Tooling Landscape Comparison

| Platform / Tool | License & Core Stack | Core Strengths & Positioning | Typical Limitations | Relationship to TRICYS V2.0 |
| :--- | :--- | :--- | :--- | :--- |
| **TRICYS V2.0** | **Open-Source** (Apache-2.0 · Python + OpenModelica 1.27) | **Declarative plant-wide 0D DAE modeling, exact high-frequency pulsing, batch sweeps, dual-track inverse optimization, 3 standardized co-sim engines & mass auditing** | Not a native 3D material PDE or 3D neutronics solver | **Plant-wide systems backbone & multi-scale orchestrator** |
| **PathSim / PathSim-Fusion** | **Open-Source** (Python causal block diagrams + PathView) | Lightweight Python block prototyping, browser interactive demos, 3-tier multi-fidelity scripts with FESTIM | Pure-Python stepping incurs higher overhead on thousands of pulses & large batch sweeps; causal rather than declarative acausal | Cross-platform 0D verification benchmark ([Layer 2](../benchmarks/cross_platform.md)); complementary lightweight prototyping |
| **INL TMAP8 (MOOSE)** | **Open-Source** (C++ MOOSE FEM · NQA-1) | **Gold standard for 1D–3D material diffusion, trapping & thermal multi-physics**; supports MultiApp, GP surrogates & EMRALD PRA | Heavy configuration for 0D batch sweeps, exact high-frequency pulsing & full-plant process networks | Layer 1/2 cross-code verification + [Layer 3 divertor dual-code benchmark](../benchmarks/cosim_divertor_shimada2024.md) |
| **FESTIM 2.0** | **Open-Source** (Python · DOLFINx 0.9.0) | Multi-dimensional hydrogen-isotope reaction-transport FEM for PFCs and blankets | Component-level focus; no plant-wide fuel cycle topology or self-sufficiency inversion | **Natively integrated in TRICYS All-in-One container & [`online_step`](cosim_online_step.md) engine** |
| **UKAEA BLUEMIRA** | **Open-Source** (Python reactor design framework) | Fast reduced-order fuel cycle constraints inside multidisciplinary conceptual tokamak sizing | Tailored to early conceptual sizing rather than detailed process engineering or multi-physics co-sim | Complementary upstream conceptual design & downstream detailed cycle evaluation |
| **EcosimPro (TRITIUM)** | **Commercial Closed-Source** (OO DAE) | De facto industrial standard for EUROfusion ITER TBM and EU-DEMO detailed thermal-hydraulic & tritium loops | Commercial license barrier; difficult to run in open CI or cross-institution reproducible benchmarks | TRICYS provides an open Modelica 4.0 acausal DAE alternative |
| **Aspen Plus / DWSIM / `h2iso`** | Commercial (Aspen) / **Open-Source** (DWSIM 9.0.5, `h2iso`) | Rigorous multi-column cryogenic VLE, MESH equations, hydraulics & heat duties | Steady-state unit focus; cannot independently track long-horizon pulsed plant inventory dynamics | **DWSIM 9.0.5 & `h2iso` integrated into [`offline_table`](cosim_offline_table.md) / [`parameter_injection`](cosim_parameter_injection.md)** |
| **SciPy (`solve_ivp`)** | **Open-Source** (Pure Python numerical library) | Zero compile latency; rapid single-run smooth ODE mathematical verification | No component library, graphical topology, pulse DSL, HDF5 catalog, or automated audit; large glue scripts | [Layer 2](../benchmarks/cross_platform.md) numerical ground-truth baseline |

---

## 3. Honest Tool-Selection & Collaboration Guide (Scope & Limitations)

| If your primary research goal is… | Recommended Tooling & Workflow |
| :--- | :--- |
| **Plant-wide 0D fuel cycle design, exact pulsing / FOC schedules, batch sweeps, $(I_S^{0*}, \mathrm{TBR}_R)$ inversion, Sobol GSA & multi-scale orchestration** | **Start with TRICYS V2.0** |
| **1D–3D PFC or blanket material-scale hydrogen diffusion, trapping & thermal PDEs** | **Start with FESTIM 2.0 or INL TMAP8**; couple into TRICYS [`online_step`](cosim_online_step.md) to evaluate plant storage & coolant feedback |
| **Column-level cryogenic distillation VLE, heat duty & hydraulic sizing** | **Start with DWSIM / `h2iso` (or Aspen Plus)**; couple into TRICYS [`offline_table`](cosim_offline_table.md) or [`parameter_injection`](cosim_parameter_injection.md) for transient self-sufficiency impact |
| **3D Monte Carlo neutronics & achievable breeding ratio $\mathrm{TBR}_A$** | **Start with OpenMC / MCNP**, passing $\mathrm{TBR}_A$ and breeding profiles into TRICYS `blanket.TBR` (see [OpenMC Coupling Guide](../guides/openmc_neutronics_coupling.md)) |
| **Single-run minimal smooth ODE verification or lightweight browser block demos** | Use **SciPy (`solve_ivp`)** or **PathSim / PathView** directly |

### Explicit Non-Goals (Out-of-Scope)
1. **No native 3D CFD / 3D finite-element thermo-mechanics**: 3D thermal-hydraulics and wall transport must be solved in specialized external codes (FESTIM / TMAP8 / OpenFOAM) and coupled via [Multi-Scale Co-Simulation](cosim/index.md).
2. **No native 3D Monte Carlo neutron transport**: Achievable breeding profiles and nuclear heating come from upstream OpenMC / MCNP calculations.
3. **No undisclosed proprietary property databases**: All physical constants and calibration assumptions are transparently traced in the [Material Properties Reference](../reference/material_properties.md).
