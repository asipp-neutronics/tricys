# Layer 2.2: Engineering Workflow Benchmarks (Sweeps / Optimization / FOC)

Single-run smooth ODE benchmarks do not reflect production fusion engineering workloads. Under strict **same-physics and same-initial-condition (`same_physics = True`)** contracts (with each platform running its production accuracy solver tolerances disclosed below, supplemented by the containerized M7 equal-tolerance sensitivity check in `platform_scipy/`), this section compares TRICYS V2.0, SciPy, PathSim, and TMAP8 across three realistic engineering workflows: parallel sweeps, nested self-sufficiency optimization, and non-periodic FOC operational schedules.

!!! note "Batch Separation & Statistical Scope (Local Workstation Workflow Batch)"
    - **Environment**: `Windows 11`, `Python 3.13.7`, `16` logical CPUs (`max_workers = 4` for sweeps), `TRICYS V2.0 (OpenModelica DASSL)`, `SciPy 1.16.1 (BDF)`, `PathSim 0.33.0 (GEAR52A)`, and `TMAP8 (idaholab/tmap8:latest, Docker)`. Data archived in `tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/data/`.
    - **Extrapolation & Snapshot Rules**: All timings are **single-run snapshots (`n = 1`)**; extrapolated entries for slow platforms are explicitly marked `scaled` or `ideal_lower_bound` and never mixed with measured results.

---

## 1. Workflow 1: Parallel Parameter Sweep Scaling (Jin 2026 Pulsed `0–400 h`, `N = 1, 8, 32, 64`)

### 1.1 Experiment Contract
- **Physical Model**: `Jin et al. (2026)` CFEDR 18-node thresholded pulsed cycle (`0–400 h`, 240 exact pulses, `1.5 h` burn / `0.167 h` dwell).
- **Sweep Grid**: 2D grid over `(Lambda, tep.DIR)` at batch sizes `N ∈ {1, 8, 32, 64}` with `max_workers = 4`.
- **Implementation**: TRICYS requires 23 lines of YAML (compile-once C binary + 4-worker pool + HDF5 archiving); SciPy (148 LOC) and PathSim (165 LOC) use `ProcessPoolExecutor(max_workers=4)` (PathSim measured at `N=1` and `N=4`, linearly scaled for `N>=8`); TMAP8 scales its measured `N=1` runtime (`121.313 s`) as an ideal 4-worker lower bound.

### 1.2 End-to-End Runtime & Compile Amortization

| Batch Size $N$ | TRICYS V2.0 (`measured`) | SciPy `1.16.1` (`measured`) | PathSim `0.33.0` (`N=1` measured, rest `scaled`) | TMAP8 (`N=1` measured, rest `ideal_lower_bound`) | TRICYS vs. SciPy Speedup |
| :---: | ---: | ---: | ---: | ---: | :---: |
| **`N = 1`** | `7.348 s` (`7.348 s/case`) | **`6.577 s`** (`6.577 s/case`) | `57.947 s` *(`measured`)* | `121.313 s` *(`measured`)* | `0.90×` (C compile) |
| **`N = 8`** | **`7.460 s`** (`0.933 s/case`) | `14.488 s` (`1.811 s/case`) | `128.141 s` *(`scaled`)* | `242.626 s` *(`ideal_lower_bound`)* | **`1.94×`** |
| **`N = 32`** | **`11.815 s`** (`0.369 s/case`) | `57.311 s` (`1.791 s/case`) | `512.563 s` *(`scaled`)* | `970.504 s` *(`ideal_lower_bound`)* | **`4.85×`** |
| **`N = 64`** | **`18.910 s`** (`0.296 s/case`) | `113.274 s` (`1.770 s/case`) | `1025.126 s` *(`scaled`)* | `1941.008 s` *(`ideal_lower_bound`)* | **`5.99×`** |
| **Config / Wrapper LOC** | **23 lines YAML** | 148 lines Python | 165 lines Python | ~240 lines | **84%–90% less code** |

![Workflow 1 Parallel Sweep Scaling & Compile Amortization](../assets/images/benchmarks/cross_platform/Fig01_sweep_scaling.png)

- **Early Amortization Crossover**: Although C compilation takes `~7 s` at `N = 1`, TRICYS overtakes SciPy by `N = 8` with a marginal cost of only **`~0.18 s/case`**, cutting amortized cost **`24.9×`** to **`0.296 s/case`** at `N = 64` while maintaining **`0.000000%`** startup-deficit discrepancy across the `N = 8` cross-platform verification grid.

---

## 2. Workflow 2: Nested Bisection Self-Sufficiency Optimization (Abdou 2021 5-Year)

Jointly solves minimum start-up inventory $I_{S,0}^*$ (outer constraint $\min I_{11} \ge 30600\ \text{g}$, tol `25 g`) and required breeding ratio $\text{TBR}_R^*$ (inner constraint $t_d \le 43830\ \text{h}$, tol `0.001`) on the 3 GW DEMO benchmark:

| Platform & Track | Converged $I_{S,0}^*$ (g) | Converged $\text{TBR}_R^*$ | Nadir Inv. (g) | `ode_evals` | End-to-End Time (s) | Type | LOC |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **TRICYS V2.0 (Native Track 1: `dual_basis`)** | **54546.020** | **1.213037** | `30601.72` | **2** | **7.532** | `measured` | **45 (YAML)** |
| **TRICYS V2.0 (Native Track 2: `nested_bisection`)** | **54545.898** | **1.213086** | `30601.66` | 88 | **32.831** | `measured` | **45 (YAML)** |
| **SciPy `1.16.1` (BDF + Custom Nested Bisection)** | **54545.898** | **1.213086** | `30601.66` | 88 | **7.138** | `measured` | 175 (Python) |
| **PathSim `0.33.0` (GEAR52A + Custom Nested Bisection)** | **54545.898** | **1.213086** | `30600.77` | 88 | **42.293** | `measured` | 182 (Python) |
| **TMAP8 (Docker MOOSE + External Script)** | `54545.898` | `1.213086` | — | 88 | `2346.432` | `scaled` (`88×26.664 s`) | ~265 |

![Workflow 2 Nested Optimization Convergence & Runtime](../assets/images/benchmarks/cross_platform/Fig02_nested_optimization.png)

- **Dual-Track Synergy**: On threshold-free linear plants, TRICYS **Track 1 (`dual_basis`)** compresses 88 candidate evaluations into **2 basis runs** (`7.532 s`, **`4.36×`** faster than Track 2, `< 0.005%` error); on nonlinear thresholded/pulsed plants, **Track 2 (`nested_bisection`)** converges out of the box (`32.831 s` vs. PathSim's `42.293 s`) with zero custom optimizer code. In the upgraded containerized WF2 ablation (`tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/scaling_and_uq/`), narrow-band hot-start + safeguarded secant further reduces tight-tolerance Track 2 evaluations from `120` to **`51`** (`2.312 s` vs. `4.912 s` solve+replay).

---

## 3. Workflow 3: 500 h Non-Periodic 4-Phase FOC Mixed Schedule (295 Segments)

Models a realistic 4-phase plant schedule on `CFEDR.Cycle`: **Phase 1 Commissioning (`0–50 h`, 750 MW) $\to$ Phase 2 Rated Pulsing (`50–250 h`, 1500 MW) $\to$ Phase 3 Planned Maintenance (`250–370 h`, 120 h dwell) $\to$ Phase 4 Compound Restart (`370–500 h`, `REPEAT 2`)** spanning 295 power transitions:

| Platform & Schedule Implementation | Runtime (s) | SDS MRE | BZ MRE | Phase 3 Peak SDS (g) | Phase 4 Nadir SDS (g) | 500 h Final SDS (g) | Peak Mass Residual (g) | Schedule LOC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TRICYS V2.0 (Native `.foc` DSL)** | **12.276** | Baseline (`0%`) | Baseline (`0%`) | **2196.971** | **319.259** | **1480.008** | **`5.048e-11`** | **16 (`.foc`)** |
| **SciPy `1.16.1` (Piecewise BDF)** | **4.312** | **0.001142%** | **0.002555%** | **2196.971** | **319.261** | **1480.010** | **`2.319e-11`** | 58 (Python) |
| **PathSim `0.33.0` (`ScheduleList`)** | `70.370` | **0.000591%** | **0.000754%** | **2196.971** | **319.259** | **1480.008** | `9.482e-08` | 64 (Python) |

![Workflow 3 500 h 4-Phase FOC Mixed Schedule Comparison](../assets/images/benchmarks/cross_platform/Fig03_foc_mixed_schedule.png)

- All three platforms agree tightly across all 295 power transitions, maintenance reflow peaks, and restart nadirs (SDS MRE `<= 0.0011%`, extrema within `<= 0.002 g`).
- TRICYS's native `FOCInjectorPlugin` replaces 58–64 lines of Python scheduling code with a **16-line `.foc` file** without touching `.mo` source files, running **`5.73×`** faster than PathSim with 3 orders of magnitude tighter mass conservation.

---

**Next Section**: Review the complete platform capability matrix, selection guide, and reproduction commands → [Layer 2.3: Capability Matrix & Selection Guide](cross_platform_selection.md)
