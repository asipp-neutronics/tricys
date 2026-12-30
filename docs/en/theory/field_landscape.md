# Research Landscape & Core Bottlenecks

Between 2021 and 2026, magnetic-confinement fusion tritium fuel cycle research shifted decisively from **static breeding checks ($\mathrm{TBR} > 1$)** to **dynamic self-sufficiency inversion, Direct Internal Recycling (DIR) optimization, and multi-scale, multi-physics co-simulation**. This page distills those international research frontiers and the five structural modeling bottlenecks motivating TRICYS V2.0; for tool-by-tool comparisons and scope boundaries, continue to [Ecosystem & Scope](ecosystem_and_positioning.md).

---

## 1. International Research Frontiers (2021–2026)

Studies targeting **EU-DEMO**, **STEP**, **ARC**, **ITER**, and **CFEDR** converge along five technical trajectories:

| Frontier Trajectory | Core Scientific Question | Representative Literature & Platforms |
| :--- | :--- | :--- |
| **Dynamic Fuel Self-Sufficiency** | Jointly determine minimum startup inventory $I_S^{0*}$, required breeding ratio $\mathrm{TBR}_R$, and doubling time $t_d$ under finite availability, pulsing, staged holdup thresholds, and decay | Abdou et al. (*Nucl. Fusion* 61, 2021, `10.1088/1741-4326/abbf35`); Meschini et al. (*Nucl. Fusion* 63, 2023, `10.1088/1741-4326/acf3fc`); Jin et al. (*FED* 228, 2026, `10.1016/j.fusengdes.2026.115766`) |
| **DIR & Outer-Loop Simplification** | Bypass high-holdup cryogenic isotope separation columns (`ISS`) via super-permeable membranes, liquid FLiBe + TSM (`f_DIR = 50%`), or high-DIR architectures (`85%`) to keep active plant inventory at the few-kg scale | EU-DEMO 3-loop DIR; ARC FLiBe–TSM; CFEDR 19-node staged-threshold topology |
| **Component Material Co-Simulation** | Quantify bidirectional feedback from transient PFC heat–tritium trapping and permeation lag onto plant storage deficits and coolant water loads | Shimada et al. (*FED* 203, 2024, `10.1016/j.fusengdes.2024.114438`); Delaporte-Mathurin et al. (PathSim-Fusion + FESTIM 2.0, *arXiv:2603.25751*, 2026); INL TMAP8 |
| **Cryogenic Process Coupling** | Resolve 6-species non-ideal VLE, catalytic equilibration, and hydraulic holdup in multi-column distillation while overcoming the inability of steady-state process tools to track long pulsed transients | Wang et al. (*FED* 177, 2022, `10.1016/j.fusengdes.2022.113078`); Zhang et al. (*IJHE* 277, 2026, `10.1016/j.ijhydene.2026.157600`) |
| **Systems Sizing & Fleet Economics** | Integrate fuel-cycle constraints into conceptual reactor sizing, stochastic RAMI/PRA risk assessment, and multi-reactor fleet tritium balancing under scarce startup supply | UKAEA **BLUEMIRA**; INL **TMAP8–EMRALD** dynamic PRA; fusion fleet tritium models |

---

## 2. Five Structural Bottlenecks & TRICYS Architectural Responses

| Structural Bottleneck | Engineering Consequence | TRICYS V2.0 Architectural Response |
| :--- | :--- | :--- |
| **1. Proprietary Lock-In & Setup Drift** | Dependence on MATLAB/Simulink, EcosimPro, or Windows-COM Aspen Plus blocks open reproduction and automated CI | Built on **OpenModelica 1.27 (Modelica 4.0)** with **FESTIM 2.0 / DOLFINx**, **DWSIM 9.0.5 (.NET 8)**, and **`h2iso`** in one open-source container |
| **2. Pulsing & Batch-Sweep Cost** | Continuous availability averaging smears pulse peaks; pure-Python stepping slows steeply across thousands of pulses and sweeps | Compile-once native C amortization (**`24.9×`**) + DASSL exact event localization + `.foc` DSL: 5,760 exact pulses in **`17.56 s`**, `N=64` sweep in **`18.91 s`** (**`5.99×`** vs. SciPy) |
| **3. 0D Lumping Bias vs. Stiffness Collapse** | [Layer 3 benchmarks](../benchmarks/overview.md) show pure 0D underpredicts divertor retention by **`41.4×`** and skews ISS startup inventory by **`343–461 g`**, yet monolithic 3D PDE/MESH coupling is intractable | Three standardized paradigms by coupling strength: [`offline_table`](cosim_offline_table.md) (DWSIM), [`online_step`](cosim_online_step.md) (SSP/FMI + FESTIM), and [`parameter_injection`](cosim_parameter_injection.md) (`h2iso`) |
| **4. Ad-Hoc Inversion & Global UQ** | Joint $(I_S^{0*}, \mathrm{TBR}_R)$ inversion and Sobol GSA typically require 150–260 lines of fragile outer-loop glue code | Built-in [dual-track optimization](inverse_optimization.md) (Track 1 analytical in 2 basis runs / Track 2 nested bisection + secant), `sweep + optimize`, and native **SALib** primitives |
| **5. Silent Drift & Weak Traceability** | Hour/second mismatches (3600× error), silent black-box leaks, partial batch losses exiting cleanly, and hallucinated AI symbols | Explicit `scenario.time_base`, [`OnlineGlobalAuditor`](auditing_and_ontology.md) (`10⁻¹¹ g` residual), fail-closed `JobExecutionError`, `model inspect/review`, and `--diagnose` 4-tier self-healing |

---

## 3. Forward Extensibility

Backed by its microkernel plugin bus and 30-concept physical semantic ontology, TRICYS V2.0 is designed for three natural research extensions:

- **Dynamic PRA & RAMI**: Integrating stochastic equipment-failure and unscheduled-outage plugins to bound self-sufficiency margins probabilistically;
- **Learned Component Surrogates**: Wrapping high-dimensional FEM or distillation datasets as online surrogate processors balancing fidelity and horizon throughput;
- **Fusion Fleet Tritium Economics**: Extending single-plant conservation ledgers to multi-reactor breeder–power-plant startup supply balancing.
