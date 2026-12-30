# Layer 2.3: Capability Matrix & Platform Selection Guide

Synthesizing all evidence from [Layer 2.1: Four-Way Single-Run 0D Matrix](cross_platform.md) and [Layer 2.2: Engineering Workflow Benchmarks](cross_platform_workflows.md), this page summarizes the engineering capabilities of all four platforms, provides objective scenario-based selection guidance, and lists Layer 2 reproduction entry points.

---

## 1. Four-Platform Engineering Capability Matrix

| Engineering Capability | TRICYS V2.0 (`OpenModelica`) | PathSim `0.33.0` | SciPy (`solve_ivp`) | INL TMAP8 (`MOOSE`) |
| :--- | :---: | :---: | :---: | :---: |
| **Declarative / Graphical Component Modeling** | **Native** (Modelica 4.0) | **Native** (Block/Connection) | N/A (manual RHS/matrices) | Input File (Scalar/FEM) |
| **Native Static Model Compliance Audit (`model review`)** | **Native** | N/A | N/A | N/A |
| **Global Mass Conservation Precision** | **`1e-11 ~ 1e-7 g`** | `1e-11 ~ 1e-7 g` | **`1e-12 ~ 1e-10 g`** | `1e-9 ~ 1e-6 g` |
| **Parallel Parameter Sweep (`N=64`, 4 Workers)** | **Native (`18.910 s`, 23 LOC)** | Via Script (`1025.126 s`*, 165 LOC) | Via Script (`113.274 s`, 148 LOC) | Via Script (`1941.008 s`*, 240 LOC) |
| **Compile-Once Batch Amortization** | **Native (`24.9×` cost reduction)** | N/A (pure Python) | N/A (pure Python) | Requires reusing MOOSE binary |
| **Nested Self-Sufficiency Optimization (`I_S_0*`, `TBR_R*`)** | **Native (Track 1 `7.532 s` / Track 2 `32.831 s`)** | Via Script (`42.293 s`, 182 LOC) | Via Script (`7.138 s`, 175 LOC) | Via Script (`2346.432 s`*, 265 LOC) |
| **Non-Periodic Mixed Pulse Schedule (FOC DSL)** | **Native (`.foc`, 16 LOC, `12.276 s`)** | Via `ScheduleList` (64 LOC, `70.370 s`) | Piecewise loop (58 LOC, `4.312 s`) | `PiecewiseConstant` (no nested blocks) |
| **Global Sensitivity Analysis (SALib Sobol/Morris)** | **Native** (`task.type: sensitivity`) | Via Script | Via Script | Via MOOSE Stochastic Tools |
| **HDF5 Archiving + Automated Reports** | **Native** (HDF5 / MD / DOCX / PDF) | Via Script | Via Script | CSV / ExodusII |
| **1D–3D Component Diffusion / Permeation PDEs** | Via Layer 3 Co-Simulation | Via Python FESTIM coupling | Limited (manual 1D MOL) | **Native (MOOSE FEM Core)** |

> `*` Denotes linear extrapolation from measured baseline runs (PathSim from `N=4`, TMAP8 from single-case runs); see [Engineering Workflow Benchmarks](cross_platform_workflows.md) for exact scaling formulas.

---

## 2. Scenario-Based Selection Guide

| Research / Engineering Scenario | Recommended Platform | Rationale & Interoperability |
| :--- | :--- | :--- |
| **Plant-wide 0D fuel cycle design, high-frequency long-horizon pulsing, batch sweeps, $\text{TBR}_R$ inversion, and mass auditing** | **TRICYS V2.0** | Declarative Modelica modeling + compile-once amortization (`18.9 s` at `N=64`, 23 LOC YAML) + native dual-track optimization, FOC DSL, HDF5 storage, and automated reports |
| **Single-run smooth mathematical prototyping & reference ODE checks** | **SciPy (`solve_ivp BDF`)** | Zero compile startup (`0.082–0.209 s` continuous runs), ideal as a lightweight mathematical baseline without full workflow infrastructure |
| **Zero-install browser teaching demos (PathView) or pure-Python block prototyping** | **PathSim / PathView** | Lightweight causal block-diagram ecosystem; use vectorized `ODE` blocks + analytical Jacobians on stiff fast loops to avoid inter-block FPI overhead |
| **1D–3D component-level tritium diffusion, trapping, and thermo-mechanics** | **TMAP8 (MOOSE) / FESTIM 2.0** | Gold-standard component PDE solvers; couple into plant-wide loops via TRICYS V2.0's `offline_table`, `online_step`, or `parameter_injection` engines (see [Layer 3 Benchmarks](cosim_divertor_shimada2024.md)) |

---

## 3. Layer 2 Reproduction Entry Points

Using the standalone companion `tricys_benchmarks` repository, regenerate the four-way summary matrix and inspect individual platform/workflow runners:

```bash
# From tricys_benchmarks/ root (Linux / macOS / WSL):
RUN=./multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 cross_platform_benchmarks/scripts/build_four_way_summary.py"

# Individual platform and workflow benchmark documentation:
# - tricys_benchmarks/cross_platform_benchmarks/platform_scipy/README.md
# - tricys_benchmarks/cross_platform_benchmarks/platform_pathsim/README.md
# - tricys_benchmarks/cross_platform_benchmarks/platform_tmap8/README.md
# - tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/README.md
```
