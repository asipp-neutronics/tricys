# Topic 2: ITER Divertor Retention & Online-Step Co-Sim (Shimada 2024 · FESTIM 2.0 / TMAP8)

This Layer 3 benchmark models the three-layer ITER divertor monoblock (**5.5 mm W / 1.0 mm Cu / 1.5 mm CuCrZr**) over **50 transient heat-tritium pulses ($80,000\text{ s}$)** in both `idaholab/tmap8:latest` and `ghcr.io/asipp-neutronics/tricys:latest` (**FESTIM 2.0 + DOLFINx 0.9.0**) in 1D and 2D, then integrates the verified model into TRICYS V2.0's **`online_step`** (SSP/FMU + OMSimulator + `OnlineGlobalAuditor`) for a **48 h (960-step)** plant-wide co-simulation (`tricys_benchmarks/multiscale_cosim_benchmarks/topic2_divertor_shimada2024/`):

> Shimada, M., Simon, P.-C. A., Icenhour, C. T., & Singh, G. (2024). *Toward a high-fidelity tritium transport modeling for retention and permeation experiments*. **Fusion Engineering and Design**, 203, 114438. DOI: `10.1016/j.fusengdes.2024.114438`

---

## 1. Three Core Numerical Mechanisms for Transient Discontinuous Interfaces

Across W/Cu and Cu/CuCrZr boundaries, Sievert solubility jumps by $10^3\text{–}10^4\times$ under continuous chemical potential $\theta = C_{\text{mobile},i}/K_{S,i}(T)$. `TransientTDiscontinuousChangeVar` introduces three ablation-verified mechanisms:

1. **Previous-Step Temperature Snapshot (`T_prev_fn`)**: Discretizes $\frac{u^{n+1}K_S(T^{n+1}) - u^n K_S(T^n)}{\Delta t}$ strictly, eliminating the `+2063%` spurious mass gain caused by evaluating $c_n$ with $K_S(T^{n+1})$ during pulse cooldown.
2. **Owner-Subdomain Trap Assembly**: Assembles immobile trap time derivatives strictly on their `owner_id` subdomain with $10^{-8}uv\,dx$ regularization elsewhere, preventing cross-interface CG1 trap leakage.
3. **Solubility Preconditioning ($K_{\text{scale}} = 10^8$) + `incremental` Newton Criterion**: Preserves exact physical concentrations $c = \hat\theta\hat K$ while restoring convergence in stiff low-temperature regimes (`5 MW/m²`, `809 K`).

---

## 2. Component-Level Dual-Code Verification (TMAP8 vs. FESTIM 2.0, 50 Pulses)

The primary 2D benchmark aligns all **200/200 pulse corners** (`6.269124 mg/m²` analytical dose; Table 2 detrapping energies `W = 0.85 eV, Cu = 0.50 eV, CuCrZr = 0.83 eV`):

| Model Configuration | Mesh / Steps / Parallel | Wall [s] | Core-Time [core·s] | Peak $T_{\max}$ [K] | W [$\text{mg/m}^2$] | Cu [$\mu\text{g/m}^2$] | CuCrZr [$\mu\text{g/m}^2$] | Total [$\text{mg/m}^2$] | Discrete Mass Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TMAP8 2D (Matched-Dose)** | 12×38 / 2,799 steps (8 MPI) | 1,364.30 | 10,914.4 | **1,383.79** | **5.6462** | **89.36** | **536.58** | **6.2721** | **`+0.0001%`** |
| **FESTIM 2.0 2D (Matched-Dose)** | 5,557 tri / 2,050 steps (1 core) | **524.63** | **524.6** | **1,389.41** | **5.6543** | **89.21** | **525.57** | **6.2691** | **`-0.0005%`** |
| *2D Diff (FESTIM vs. TMAP8)* | *Primary Benchmark* | **2.6× faster** | **20.8× less** | **+0.41%** | **`+0.14%`** | **`-0.17%`** | **`-2.05%`** | **`-0.05%`** | **Both `<0.001%`** |
| **TMAP8 1D (Baseline)** | 160 cells (1 core) | 77.49 | 77.5 | 1,071.75 | 6.5856 | 52.66 | 167.78 | 6.8061 | +8.57% (vs. exact) |
| **FESTIM 2.0 1D (Baseline)** | 160 cells (1 core) | **7.00** | **7.0** | 1,070.85 | 6.0704 | 54.46 | 176.45 | 6.3013 | +0.51% (vs. exact) |

- **Dual-Code & Fig. 3 Audit**: On the matched-dose 2D benchmark, FESTIM 2.0 and TMAP8 agree within **`+0.14%` (W)**, **`-0.17%` (Cu)**, **`-2.05%` (CuCrZr)**, and **`-0.05%` (total)**—meeting the $\pm 5\%$ target at **`20.8×` lower core-time**. After resolving the `ScInt` scale factor ($1\ \text{ScInt} = 0.649474\text{ mg(T)/m}^2$), both codes agree with digitized Fig. 3 total retention (`6.684 mg/m²`) within `-6.2%` (meeting $\pm 10\%$).
- **1D vs. 2D Geometric Effect**: Ignoring the 2D monoblock corner conduction path underestimates peak temperature by `318.6 K`, making 2D Cu and CuCrZr retention `1.64×` and `2.98×` higher than 1D; 1D/2D mesh and 5-level timestep convergence studies confirm this is a true geometric effect.

=== "Pulse Cycles, 50-Pulse Retention, Spatial Profiles & Efficiency"

    ![Early Pulse Thermal-Tritium Cycles](../assets/images/benchmarks/cosim_topic2/Fig01_pulse_thermal_tritium_cycles.png)
    ![50-Pulse Dual-Code Retention Verification](../assets/images/benchmarks/cosim_topic2/Fig02_50pulse_retention_dual_code.png)
    ![Symmetry-Axis Profiles](../assets/images/benchmarks/cosim_topic2/Fig03_symmetry_axis_profiles.png)
    ![1D vs 2D & Computational Efficiency](../assets/images/benchmarks/cosim_topic2/Fig04_1d_vs_2d_and_performance.png)

---

## 3. TRICYS V2.0 `online_step` 48 h (960-Step) Full-Plant Integration

Controlled 3-way fidelity study on the identical 14-subsystem Modelica/OMSimulator SSP/FMU backbone ($140\text{ m}^2$ divertor, full-amplitude pulsing):

| Metric (at 48 h) | Case A: 0D Lumped | Case B: Isothermal 1D FESTIM | Case C: Shimada-2024 3-Layer Thermal-Tritium FEM | Engineering Significance |
| :--- | ---: | ---: | ---: | :--- |
| **Total Wall Time [s]** | `53.02` | `66.41` | **`62.26`** | Minute-scale lockstep even with 3-layer thermal-trapping FEM (monolithic 0D `8.25 s`) |
| **SDS 48 h Inventory [g]** | `1319.18` | `1319.18` | **`1319.18`** | Within `-0.006%` of monolithic 0D reference (`1319.27 g`) |
| **Divertor Retention `div` [g]** | `0.03334` | `1.2203` | **`1.3809`** (W `0.5602` / Cu `0.0279` / CZ `0.7927`) | 0D underestimates retention by **`41.4×`**; isothermal 1D by `11.6%` |
| **Coolant `coolant_pipe.I[1]` [g]** | `5.3224` (**+33.1%**) | `4.1509` (+3.8%) | **`3.9979`** (high-fidelity baseline) | Microscopic trap "sponge effect" lowers coolant burden by **24.9%** |
| **960-Step `OnlineGlobalAuditor` (`max|R|` / violations)** | `0.0794 g` / **0** | `0.0849 g` / **0** | **`0.0793 g` (`-0.0026%`) / 0** | Zero warnings (`0.5 g`) or kills (`50 g`) across all 960 steps |

![TRICYS Online-Step 3-Way Plant Comparison](../assets/images/benchmarks/cosim_topic2/Fig05_0d_online_step_comparison.png)
