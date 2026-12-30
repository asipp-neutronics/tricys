# Topic 1: CFETR Cryogenic ISS & Parameter Injection Co-Sim (Wang 2022 · `h2iso`)

Inside the unified All-in-One Docker container, this Layer 3 benchmark reproduces the CFETR inner 4-column **ISS-I** and outer 3-column **ISS-O** cryogenic distillation flowsheets using the open-source **`h2iso`** (CasADi / IPOPT) MESH solver and self-contained cubic-EOS / non-CMO enthalpy benchmarks, then couples them into a **240 h (10-day)** 6-species full-plant simulation via TRICYS V2.0's **`parameter_injection`** engine (`tricys_benchmarks/multiscale_cosim_benchmarks/topic1_h2iso_wang2022/`):

> Wang, X., Zeng, Q., Shi, W., & Chen, H. (2022). *Hydrogen isotope inventory evaluation of hydrogen isotopes separation system of CFETR using Aspen Plus simulator*. **Fusion Engineering and Design**, 177, 113078. DOI: `10.1016/j.fusengdes.2022.113078`

---

## 1. Property, Catalytic Equilibrium & Literature Audit

1. **VLE Vapor-Pressure Comparison**: At `24.0 K`, `h2iso`'s Souers correlation agrees with Wang (2022) Table 4 within `-1.60%` to `+2.71%` across all 6 molecular species ($\text{H}_2, \text{HD}, \text{HT}, \text{D}_2, \text{DT}, \text{T}_2$).
2. **`K_eq(298 K)` Root-Cause Identification**: `h2iso`'s default `equilibrium.json` used `K_HT(298 K) = 3.9806`, `+54.9%` above the Table 3 Gibbs free-energy value (`2.5692`). Correcting this parameter drops `ISS-O CD1` overhead `HT` mole fraction from `8.64×10⁻⁵` to **`1.69×10⁻¹⁴`**, slashes `CD1` holdup by **`2,719×`** (`6.5262 → 0.0024 mol`), and brings `CD3` bottoms `T2` purity to **`99.9583%`** (vs. `99.9632%`).
3. **Three Published-Parameter Checks**: Confirmed Table 5 `TEP:500` typo corresponds to Stage `50`; 7-column reboiler decomposition strongly supports effective reboiler volume `V_N ≈ 1.0×10⁻⁴ m³`; packing liquid factor consistent with Eq. (9) is $V\varepsilon\varepsilon_j = 0.02V$.

![VLE & K_eq Root-Cause Comparison](../assets/images/benchmarks/cosim_topic1/Fig01_vle_and_keq_root_cause.png)

---

## 2. Component-Level Reproduction: Ideal VLE vs. Cubic EOS + Non-CMO

Reported strictly without stage-efficiency fitting (`E = 1.0`, $k_{ij} = 0$) or packing multipliers (units: `mol T₂`-eq; Section 6 of Wang et al. notes ~`10%–15%` empirical holdup uncertainty):

| System / Case (`E = 1.0`, no packing multiplier) | EOS / Enthalpy | `V_N` [m³] | Total Holdup [mol] | Diff vs. Paper | Key Column Metrics |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **ISS-I Literature Reference** | Aspen Plus | — | `26.3239` | — | `CD1=4.865, CD2=1.439, CD3=19.967, CD4=0.053` |
| ISS-I Ideal VLE Baseline (`K_eq` fixed, Souers; `PLXANT` yields `17.0229 / -35.33%`) | `Souers` / CMO | `2.0e-4` | `16.8884` | `-35.84%` | `CD2=1.475 (+2.5%), CD3=14.266 (-28.6%)` |
| ISS-I Cubic EOS (CMO) | `wang2022-pr` | `1.0e-4` | **`22.4553`** | **`-14.70%`** | `CD2=1.418 (-1.5%), CD3=19.113 (-4.3%)` |
| **ISS-I Cubic EOS + Non-CMO (liq/vap)** | **`wang2022-pr` / `H-A`** | **`1.0e-4`** | **`22.5772–22.6367`** | **`-14.23% ~ -14.01%`** | Within paper's `15%` uncertainty band; `eb <= 4.3e-7 W` |
| **ISS-O Literature Reference** | Aspen Plus | — | `2.4847` | — | `CD1=0.0014, CD2=1.2944, CD3=1.1889` |
| ISS-O Ideal VLE Baseline (`K_eq` fixed, Souers; `PLXANT` yields `4.6511 / +87.19%`) | `Souers` / CMO | `2.0e-4` | `4.6664` | `+87.81%` | `CD3` bottoms `T2=99.9583%`, holdup high |
| ISS-O Cubic EOS (§2.3 `HT-only`, CMO) | `wang2022-srk` | `1.0e-4` | **`2.7550`** | **`+10.88%`** | All 6 end-stage temps within `0.02–0.08 K` |
| **ISS-O Cubic EOS + Non-CMO (liq/vap)** | **`wang2022-srk` / `H-A`** | **`1.0e-4`** | **`2.7896 / 2.7958`** | **`+12.27% / +12.52%`** | Vapor branch matches all 6 duties within **`0.6%–3.4%`**, `CD2 HT50% = 60.35` (Fig. 16: `60.37`) |

!!! note "Model-Selection Boundary"
    Because ISS-I and ISS-O best matches come from `wang2022-pr` and `wang2022-srk` respectively, they are not combined as a single-EOS uncalibrated prediction; no packing multiplier or $k_{ij}$ back-fitting is introduced.

=== "Column Profiles & Holdup Breakdown"

    ![ISS-I Column Profiles](../assets/images/benchmarks/cosim_topic1/Fig02_issi_stage_profiles.png)
    ![ISS-O Column Profiles](../assets/images/benchmarks/cosim_topic1/Fig03_isso_stage_profiles.png)
    ![Inventory Breakdown & CMO Physics](../assets/images/benchmarks/cosim_topic1/Fig04_inventory_breakdown_and_physics.png)

---

## 3. TRICYS V2.0 `parameter_injection` 240 h Full-Plant Co-Simulation

Coupled into `example_model.Cycle` via `Generic_ISS_Adapters.ISS_I_Adapter` and `ISS_O_Adapter` using tritium-feed-normalized residence times $\tau_{T,k} = H_{T,k}/\dot{m}_{T,\text{feed},k}$ across 24 ten-hour pulses (`240 h`):

| Case | Wall Time | `SDS` Min Inventory (g) | `SDS` 240 h (g) | `I-ISS` 240 h Holdup (g) | `O-ISS` 240 h Holdup (g) | `O-ISS` Exhaust Leak (g) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Case 0 (`0D Lumped`)** | `8.54 s` | `1,136.61` | `1,558.64` | `501.45` | `132.86` | — |
| **Case 1 (`ParamInject Default`)** | `7.90 s` | `1,084.64` | `1,516.81` | `657.52` | `19.79` | `1.55×10⁻⁵` (leaks on WDS onset) |
| **Case 2 (`ParamInject Physics-Fixed`)** | **`7.64 s`** | **`1,545.86`** | **`1,958.40`** | **`179.30`** | `55.77` | **`0.0` (`<10⁻¹²`)** |
| **Case 3 (`ParamInject Wang2022 Ref`)** | `8.55 s` | **`1,427.21`** | **`1,859.19`** | **`311.00`** | `23.44` | **`0.0` (`<10⁻¹²`)** |

![0D Full-Plant Parameter Injection Comparison](../assets/images/benchmarks/cosim_topic1/Fig05_0d_param_inject_comparison.png)

- **Closed-Loop Amplification**: Uniform `tau = 1.0 h` assumptions are magnified by `~4×` internal recycle in `ISS-I`, artificially depressing minimum `SDS` inventory by **`343–461 g`**, while uncorrected `K_eq` triggers a 6-order-of-magnitude `O-ISS` exhaust spike once `WDS` activates around `t ≈ 215 h`.
- **High-Throughput Execution**: Full 10-day 6-species molecular co-simulation completes in **`7.64 s`**—faster than the threshold-switching 0D lumped baseline (`8.54 s`).
