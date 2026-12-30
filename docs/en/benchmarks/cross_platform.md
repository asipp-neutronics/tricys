# Layer 2.1: Four-Way Single-Run 0D Matrix (TRICYS vs. SciPy vs. PathSim vs. TMAP8)

This section benchmarks **TRICYS V2.0 (`OpenModelica DASSL`)**, **SciPy (`solve_ivp BDF`)**, **PathSim (`GEAR52A`)**, and **INL TMAP8 (`MOOSE BDF2/PJFNK`)** across single-run 0D numerical accuracy, global mass conservation, discrete pulse-event handling, and wall-clock runtime.

- For parallel sweeps, nested optimization, and FOC mixed schedules, see [Engineering Workflow Benchmarks](cross_platform_workflows.md).
- For the full platform capability matrix and selection guidance, see [Capability Matrix & Selection Guide](cross_platform_selection.md).

!!! note "Batch Separation & Statistical Scope (Strict Container Batch)"
    - **Archived Batch**: `run_id = layer2_20261211_strict` (`tricys_benchmarks/cross_platform_benchmarks/data/`), executed inside the All-in-One Docker container (`Linux WSL2`, `Python 3.12.3`, `16` logical CPUs, `OpenModelica 1.27.2`, `SciPy 1.18.1`, `PathSim 0.33.0`) plus external `idaholab/tmap8:latest`.
    - **Hardware Isolation**: This containerized single-run batch is reported separately from the local workstation workflow batch (`Windows 11`, `SciPy 1.16.1`); do not compare absolute wall times across different hardware batches.
    - **Single-Run Snapshots**: All timings are **single-run snapshots (`n = 1`)**; extrapolated figures are explicitly marked `scaled` and never mixed with measured timings.

---

## 1. Platform Architectures & Event-Handling Paradigms

| Platform | Version / Solver | Underlying Paradigm | Pulse & Threshold Event Handling |
| :--- | :--- | :--- | :--- |
| **TRICYS V2.0** | `OpenModelica 1.27.2` (`DASSL`) | Declarative acausal Modelica DAE $\to$ compiled native C | Native exact time events & state zero-crossings |
| **SciPy** | `1.18.1` (`solve_ivp BDF`) | Handwritten framework-free Python ODE + analytical Jacobian | No native pulse scheduler (manual piecewise chaining) |
| **PathSim** | `0.33.0` (`GEAR52A`) | Pure-Python causal block-diagram framework (with PathView) | Native `PulseSource` timed events & zero-crossings |
| **INL TMAP8** | `idaholab/tmap8:latest` (`BDF2/PJFNK`) | C++ MOOSE FEM framework + 0D `SCALAR` ODE kernel | No native pulse events (fixed timestep or continuous DF) |

---

## 2. Four-Way Accuracy & Global Mass Conservation Matrix

![Four-Way Trajectory Error & Global Mass Conservation Residual](../assets/images/benchmarks/cross_platform/Fig02_four_way_accuracy_comparison.png)

### 2.1 Abdou et al. (2021) DEMO 5-Year Continuous Benchmark (`43830 h`, `same_physics = True`)

| Metric (`continuous_vs_continuous`) | TRICYS (`DASSL`) | SciPy `1.18.1` (`BDF`) | PathSim `0.33.0` (`GEAR52A`) | TMAP8 (`BDF2/PJFNK`) |
| :--- | :---: | :---: | :---: | :---: |
| Start-Up Deficit $I_0 - I_{\min}$ (g) | `23960.59` | `23960.59` | `23960.58` | `23969.63` |
| Doubling Time $t_d$ (d) | `1041.416` | `1041.416` | `1041.416` | `1041.416` |
| Year-5 Storage $I_{11}$ (g) | `54891.18` | `54891.18` | `54891.18` | `54891.19` |
| Plant Trajectory MRE vs. TRICYS | `0.00%` | **`6.56e-07%`** | **`9.57e-07%`** | **`1.02e-05%`** |
| Peak Mass Closure Residual (g) | `2.94e-08` | `3.15e-08` | `9.01e-07` | `4.42e-06` |

### 2.2 Jin et al. (2026) CFEDR 18-Node Staged-Threshold Pulsed Benchmark (`400 h` & `9600 h`)

| Metric | `same_physics` | TRICYS (`DASSL`) | SciPy `1.18.1` (`BDF`) | PathSim `0.33.0` (`GEAR52A`) | TMAP8 (`BDF2/PJFNK`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Start-Up Deficit (`0–400 h` pulsed) (g) | **`True`** | `3211.719` | `3211.719` | `3211.719` | `3208.998` (`0.085%`) |
| Turning-Point Time $t_m$ (`0–400 h`) (h) | **`True`** | `171.500` | `171.500` | `171.500` | `171.500` |
| SDS Trajectory MRE (`0–400 h`) | **`True`** | `0.00%` | **`0.00066%`** | **`0.00058%`** | **`1.08%`** *(fixed `dt=1/6 h`)* |
| Peak Mass Residual (`0–400 h`) (g) | **`True`** | `2.49e-07` | `4.64e-11` | `3.74e-08` | `2.13e-08` |
| Doubling Time $t_d$ (`0–9600 h`) (d) | **`False`** *(mixed)* | `350.417` *(5,760 exact pulses)* | `350.417` *(5,760 exact pulses)* | `351.997` *(continuous `DF=0.9`)* | `351.995` *(continuous `DF=0.9`)* |
| Day-400 SDS (`9600 h`) (g) | **`False`** *(mixed)* | `7939.223` *(exact pulses)* | `7939.223` *(exact pulses)* | `7908.146` *(continuous)* | `7908.186` *(continuous)* |

!!! info "TMAP8 400 h Discretization & Jin 9600 h `same_physics` Disclosure"
    1. TMAP8's `1.08%` SDS trajectory MRE at `400 h` stems primarily from fixed-step (`dt = 1/6 h`) pulse-edge discretization rather than equation inaccuracy (on smooth Abdou 5-yr runs, TMAP8 achieves `1.02e-05%` MRE).
    2. `Jin 9600 h` is not a four-way identical-physics comparison: only TRICYS and SciPy executed all 5,760 exact pulses (`same_physics = True`, doubling time difference `0.143 s`), whereas PathSim and TMAP8 ran continuous `DF = 0.9` equivalents (`same_physics = False`, ~`0.45%` shift in $t_d$).

---

## 3. Four-Way Performance Matrix (`layer2_20261211_strict`, `n = 1` Snapshot)

![Four-Way End-to-End Runtime & 5,760-Pulse Scaling Comparison](../assets/images/benchmarks/cross_platform/Fig01_four_way_performance_comparison.png)

| Platform & Solver | Abdou 5-yr Continuous (`measured`) | Jin 400 h 240 Pulses (`measured`) | Jin 9600 h Continuous `DF=0.9` (`measured`) | Jin 9600 h 5,760 Exact Pulses (`same_physics=True`) | Per-Step Cost (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TRICYS V2.0 (`DASSL`)** | `10.647 s` *(incl. compile)* | `7.568 s` *(incl. compile)* | — *(direct exact pulses)* | **`17.555 s`** *(`measured`)* | `0.415–0.842` |
| **SciPy `1.18.1` (`BDF`)** | **`0.082 s`** | **`7.714 s`** | **`0.209 s`** | `174.045 s` *(`measured`)* | `0.087–0.201` |
| **PathSim `0.33.0` (`GEAR52A`)** | `0.643 s` | `70.824 s` | `0.928 s` | `~28.3 min` *(`scaled`: `24×70.824 s`)* | `0.623–0.842` |
| **TMAP8 (`BDF2/PJFNK`)** | `14.471 s` *(solve `13.434 s`)* | `103.249 s` *(fixed dt)* | `8.759 s` *(solve `8.155 s`)* | `~41.0 min` *(`scaled`: `0.697 + 24×102.552 s`)* | `19.01–42.73` |

- **Smooth single-run ODEs**: Handwritten `SciPy` (`0.082–0.209 s`) and `PathSim` (`0.643–0.928 s`) avoid C compilation startup and finish fastest.
- **High-frequency long-horizon pulsed operation (5,760 pulses)**: TRICYS completes in **`17.555 s`** (**`9.9×`** faster than measured SciPy) with exact pulse-edge and 14-threshold event localization.

---

**Next Section**: See how compile-once amortization scales across batch sweeps, nested optimization, and FOC scheduling → [Layer 2.2: Engineering Workflow Benchmarks](cross_platform_workflows.md)
