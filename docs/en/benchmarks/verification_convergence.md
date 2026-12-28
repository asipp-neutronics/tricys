# Mathematical Verification & Convergence Order Report

Under nuclear SQA standards (ASME V&V / NQA-1), **Verification** proves that numerical solvers accurately integrate the governing equations and conservation laws independent of experimental facility data. This page compiles TRICYS V2.0's **analytical closed-form checks**, **cross-track mathematical parity**, and **cross-layer timestep and mesh convergence orders** (archived in `tricys_benchmarks/tests/convergence/timestep_convergence.json`).

![Analytical Verification & Cross-Layer Timestep Convergence Orders](../assets/images/benchmarks/verification_convergence.png)

---

## 1. Analytical Closed-Form Verification

### 1.1 Single-Compartment Breeding–Extraction–Decay ODE (Measured TRICYS / OMC `DASSL`)
For a linear compartment (`SingleCompartment.DecayBalance`, `time_base: "hour"`) with constant source $S = 10.0\ \text{g/h}$, residence time $\tau = 24.0\ \text{h}$, decay constant $\lambda_{\text{T}} = 6.417924 \times 10^{-6}\ \text{h}^{-1}$, and $I(0) = 0$:

$$\frac{\mathrm{d}I}{\mathrm{d}t} = S - \left(\frac{1}{\tau} + \lambda_{\text{T}}\right) I(t), \qquad I_{\text{exact}}(t) = \frac{S}{1/\tau + \lambda_{\text{T}}}\left[1 - e^{-(1/\tau + \lambda_{\text{T}})t}\right]$$

At $t = 240\ \text{h}$, the exact analytical inventory is $I_{\text{exact}}(240\ \text{h}) = 239.95216091\ \text{g}$. Direct execution through `python -m tricys.main run` (OpenModelica `DASSL`) across five solver tolerances confirms strict monotonic convergence (Panel A above):

| `scenario.tolerance` | Measured OMC `DASSL` $I(240\ \text{h})$ [`g`] | Exact Analytical [`g`] | Final Abs. Error [`g`] | Max Trajectory Rel. Error ($t \ge 1\ \text{h}$) |
| :---: | ---: | ---: | ---: | ---: |
| `1e-3` | `239.97517439` | `239.95216091` | `2.301e-2` | `2.562e-4` |
| `1e-4` | `239.94717209` | `239.95216091` | `4.989e-3` | `4.228e-5` |
| `1e-5` | `239.95230963` | `239.95216091` | `1.487e-4` | `1.314e-5` |
| `1e-6` | `239.95220321` | `239.95216091` | `4.230e-5` | **`6.536e-7`** |
| `1e-8` | **`239.95216016`** | `239.95216091` | **`7.46e-7`** | **`1.257e-8`** |

Measured trajectory errors track solver tolerance cleanly down to `6.54e-7` at default `1e-6` and `1.26e-8` at `1e-8`.

### 1.2 Dual-Basis Analytical (Track 1) vs. Stiff DAE (Track 2) Parity
On the threshold-free linear DEMO system (`Abdou 2021`, 12 compartments, 292 markers), `DualBasisOptimizer` agrees closely with `NestedBisectionOptimizer` (cross-track $I_S^0$ difference `0.155%–0.703%`), and `test/test_dual_basis_decay_units.py` automatically verifies second-base vs. hour-base analytical invariance.

---

## 2. Cross-Layer Observed Timestep Convergence Table (Layer 2 & Layer 3)

Synchronized from `tricys_benchmarks/tests/convergence/timestep_convergence.json` using three refined timesteps ($\Delta t \to \Delta t/2 \to \Delta t/4$) and Richardson observed order $p = \log_2 \frac{|u_{\Delta t} - u_{\Delta t/2}|}{|u_{\Delta t/2} - u_{\Delta t/4}|}$:

| Domain | Metric & Unit | Timestep Triad | Coarse ($u_{\Delta t}$) | Medium ($u_{\Delta t/2}$) | Fine ($u_{\Delta t/4}$) | Observed Order $p$ | Med → Fine Rel. Change |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| **Layer 2 (0D Pulsed ODE)** | `SDS_min` [`g`] | `0.333 / 0.167 / 0.083 h` | `2975.8906` | `2975.4995` | **`2975.4996`** | Solver-tol plateau | **`4.0e-6%`** |
| **Layer 2 (0D Pulsed ODE)** | `SDS_end` [`g`] | `0.333 / 0.167 / 0.083 h` | `3026.4233` | `3026.4231` | **`3026.4237`** | Solver-tol plateau | **`1.7e-5%`** |
| **Layer 3 Topic 3 (Variable-State)** | `I_ISS_end` [`g`] | `0.20 / 0.10 / 0.05 h` | `212.45705` | `212.45697` | **`212.45694`** | **`1.66`** | **`1.3e-5%`** |
| **Layer 3 Topic 3 (Variable-State)** | `cum_to_SDS_T` [`g`] | `0.20 / 0.10 / 0.05 h` | `6688.7208` | `6675.2090` | **`6668.4531`** | **`1.00`** | **`0.101%`** |
| **Layer 3 Topic 2 (FESTIM 1D 25 p)** | `peak_T` [`K`] | `0.5x / 0.25x / 0.125x` | `1097.3499` | `1097.3499` | **`1097.3499`** | Converged | **`0.000%`** |
| **Layer 3 Topic 2 (FESTIM 1D 25 p)** | `W` retention [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `3.125441` | `3.125823` | **`3.125969`** | **`1.39`** | **`0.0047%`** |
| **Layer 3 Topic 2 (FESTIM 1D 25 p)** | `Cu` retention [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `0.004512` | `0.004374` | **`0.004324`** | **`1.46`** | **`1.156%`** |
| **Layer 3 Topic 2 (FESTIM 1D 25 p)** | `CuCrZr` retention [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `0.004609` | `0.004365` | **`0.004268`** | **`1.33`** | **`2.273%`** |
| **Layer 3 Topic 2 (FESTIM 1D 25 p)** | Total retention [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `3.134562` | `3.134562` | **`3.134562`** | Exact closure | **`0.000%`** |

---

## 3. Spatial Mesh Convergence (Layer 3 Topic 2)

- **1D Refinement** (`80 → 160 → 320` cells, 25 pulses): medium-to-fine shifts are `peak_T: 0.0000%`, `W: 0.0019%`, and `CuCrZr: 0.0756%`, confirming full 1D spatial convergence.
- **2D Half-Monoblock Refinement** (`1,624 → 3,200 → 6,173` triangles, 10 pulses): `peak_T` changes **`0.0106%`**, `W` retention **`0.0092%`**, and `Cu` `2.24%`; trace `CuCrZr` breakthrough (`0.00214 → 0.00197 mg/m²`) still shifts **`8.52%`** and is transparently disclosed as not yet mesh-converged at 10 pulses.

---

## 4. Reproduction Command

```bash
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 tricys_benchmarks/tests/convergence/run_timestep_convergence.py"
pytest -q --disable-warnings -p no:cacheprovider tricys_benchmarks/tests/test_convergence_and_boundaries.py
```
