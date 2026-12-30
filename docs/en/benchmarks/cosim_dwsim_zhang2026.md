# Topic 3: CFEDR 3-Column I-ISS & Offline-Table Co-Sim (Zhang 2026 · DWSIM 9.0.5)

Inside the unified All-in-One Docker container (with native **`.NET 8 + DWSIM 9.0.5 + pythonnet`**), this Layer 3 benchmark reproduces the CFEDR 3-column closed-loop I-ISS with two catalytic equilibrators and Stage-15 liquid sidedraw (`SR2`), cross-checks against an independent vectorized MESH + Stichlmair solver, constructs 35-node 2D response surfaces with 5-DOF feasibility optimization, and executes a **120 h** dynamic plant co-simulation via TRICYS V2.0's **`offline_table`** engine (`tricys_benchmarks/multiscale_cosim_benchmarks/topic3_dwsim_zhang2026/`):

> Zhang, S., Lan, Y., Zhang, X., & Zheng, S. (2026). *Optimization of tritium inventory in an isotope separation system based on Aspen Plus*. **International Journal of Hydrogen Energy**, 277, 157600. DOI: `10.1016/j.ijhydene.2026.157600`

!!! important "Reproduction Scope & Evidence Layering"
    **Primary constraints `C1–C4` are reproduced under the literature-anchored calibrated model** (strict Table 7 `DF1=0.8280`: holdup `37.771 mol / -3.07%`, `C2=89.69%` misses `>= 90%`; 3-decimal rounding edge `DF1=0.8285`: holdup `38.318 mol / -1.67%`, `C1–C4` all pass). **`C5` is satisfied only under our self-computed hydraulic model**; **`C6` (pressure drop) and total reboiler duty (`-5.9% ~ -6.1%`) remain unreproduced**. Wang 2022 vessel volumes and PR acentric factors are explicitly disclosed as **literature-anchored calibrated assumptions**, not uncalibrated fixes.

---

## 1. Native DWSIM 9.0.5 vs. Aspen Plus Quantitative Benchmark

Solved with **`Naphtali–Sandholm` (`tol=1e-6`) + Anderson (DIIS)** recycle acceleration and `PVF (VF=0)` saturated-liquid feeds; plant elemental tritium residuals converge to `1.01×10⁻⁹ ~ 1.87×10⁻⁶ mol T₂-eq/h`:

| Metric | Base: Aspen | Base: **DWSIM NS** (`SR2=0.595`) | Base: **DWSIM NS** (`SR2=0.600`) | OPT: Aspen | OPT: **DWSIM NS** (`DF1=0.8280`) | OPT: **DWSIM NS** (`DF1=0.8285` edge) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total Duty $Q_N$ [kW]** | `7.892` | `7.556 (-4.3%)` | `7.503 (-4.9%)` | `2.840` | `2.668 (-6.1%)` | `2.673 (-5.9%)` |
| **Total Holdup $H_{\text{tot}}$ [mol]** | `100.155` | **`102.447 (+2.29%)`** | `103.728 (+3.57%)` | `38.969` | **`37.771 (-3.07%)`** | **`38.318 (-1.67%)`** |
| **`C1` WDS Tritium** (`<= 1e-7`) | `1.60e-7` | **`5.41e-8`** (✓) | **`6.49e-8`** (✓) | `1.04e-8` | **`1.92e-9`** (✓) | **`2.05e-9`** (✓) |
| **`C2` SDS-T₂ Purity [%]** (`>= 90%`) | `90.93` | `89.10` | **`91.28`** (✓) | `90.00` | `89.69` (✗) | **`90.02`** (✓) |
| **`C3` CD2 Sidedraw D₂ [%]** | `99.61` | **`99.82`** (✓) | **`99.82`** (✓) | `98.04` | **`98.62`** (✓) | **`98.62`** (✓) |
| **`C4` Recovery [%]** (`>99.99%`) | `>99.99` | **`99.99702`** (✓) | **`99.99643`** (✓) | `>99.99` | **`99.99995`** (✓) | **`99.99994`** (✓) |

- **PR Acentric Factor $\omega$ & `HT/D2` Volatility Reversal**: Under physical Souers $\omega$, $\text{HT}$ is more volatile than $\text{D}_2$ and escapes to `CD2` overhead (`WDS = 4.03×10⁻²`); under the Wang 2022 PR regime ($\omega_{\text{HT}} > \omega_{\text{D2}}$), `HT` sinks toward `CD2` bottoms (matching Fig. 4(c)) and `WDS` drops to `1.92×10⁻⁹`.
- **Transparent Hydraulic & Duty Audit**: `C6` fails (`2.81–4.44 < 5.5 mmH₂O/m`) due to undisclosed Aspen `PALL` packing constants; the `-5.9% ~ -6.1%` duty shortfall stems from `-5.01%` lower $\Delta H_{\text{vap}}(\text{D}_2)$ under the calibrated PR regime and is left unadjusted without back-fitting.

=== "Column Profiles, HT Reversal & Lookup Surfaces"

    ![DWSIM 3-Column Profiles](../assets/images/benchmarks/cosim_topic3/Fig01_dwsim_column_profiles.png)
    ![Holdup, Duty & HT Volatility Reversal](../assets/images/benchmarks/cosim_topic3/Fig02_holdup_duty_and_ht_reversal.png)
    ![Sensitivity Scaling & 2D Lookup Tables](../assets/images/benchmarks/cosim_topic3/Fig03_sensitivity_and_lookup.png)

---

## 2. Sensitivity Trends, 35-Node Lookup & 5-DOF Feasibility

- **TEP Flow (`50–500 mol/h`) & Protium Fraction (`1%–50%`)**: Across all four purity targets (`85% / 90% / 92% / 95%`), flow linearity achieves $R^2 = 1.0000$, and feasible protium sweeps achieve strictly negative slopes with $R^2 \in [0.9806, 0.9865]$ (meeting the paper's $R^2 > 0.97$).
- **35-Node Tables & Off-Grid Direct MESH Reconciliation**: `iiss_lookup_optimized.csv` achieves **`35/35`** full constraint feasibility (vs. `1/35` for fixed-parameter Base); 5-DOF optimization converges `5/5` (`CONVERGED_FEASIBLE`); off-grid terminal/cycle-average holdup errors against direct MESH stay within **`<= 0.37%`** (`SDS_T` split diff `< 0.0001 pp`, `WDS_H` diff `<= 2.03 pp`).

---

## 3. TRICYS V2.0 `offline_table` 120 h Dynamic Plant Co-Simulation

Coupled into `example_model.Cycle` via the mass-conserving implicit-Euler handler (`zhang2026_dwsim_handler.py`, enforcing `bounds_policy`, `split_closure_policy`, and `feasibility_policy`):

| Case (120 h Plant Run, Initial `SDS = 3,000 g`) | Wall [s] | `SDS_min` [g] | `SDS_end` [g] | Final `I_ISS` [g] | Final `SDS + I_ISS` [g] | Feasible Inlet T-Mass Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Case A: Pure 0D Lumped Baseline** | `7.25` | `1,136.61` | `1,497.05` | `501.45` | `1,998.50` | 0D Reference |
| **Case B: Base-Case Table (Variable-State)** | `18.26` | `1,616.82` | `1,982.38` | `14.90` | `1,997.27` | `0.0%` (`diagnostic_only`) |
| **Case C: Optimized Table (Variable-State)** | **`16.89`** | **`1,564.63`** | **`1,904.57`** | **`92.70`** | **`1,997.27`** | **`98.07%`** (`100%` in-domain) |

![TRICYS Offline-Table 4-Way Plant Comparison](../assets/images/benchmarks/cosim_topic3/Fig04_0d_offline_table_4way.png)

- **100% In-Domain Compliance in Case C**: Zero purity, WDS, or recovery violations over 120 h (only the initial `8.55 h` startup ramp falls below the `20 mol/h` table lower bound, accounting for `1.93%` of cumulative inlet tritium), with surrogate elemental mass closure `<= 3.89×10⁻¹¹ g`.
- **Off-Design Low-Load Caveat**: At `example_model.Cycle`'s low-load regime (`~35–40 mol/h`), fixed-parameter Case B violates purity/recovery (`feasible_mass_frac = 0.0%`) and its holdup collapses to `14.90 g`; accordingly, Case C vs. infeasible Case B differences are not treated as an optimization delta.
