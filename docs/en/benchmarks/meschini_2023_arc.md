# Meschini2023_ARC Liquid FLiBe Blanket Benchmark Report

Under `reference_paper_benchmarks/meschini2023_arc/` in the companion `tricys_benchmarks` submodule (maintained in a private repository and not distributed with the public repository), TRICYS V2.0 implements the **11-compartment ARC-class compact fusion plant model** (`models/Meschini2023.mo`, `Meschini2023.Cycle`) featuring a liquid FLiBe breeding blanket, Tritium Separation Membrane (TSM), and Direct Internal Recycling (DIR):

> Meschini, S., Ferry, S. E., Delaporte-Mathurin, R., & Whyte, D. G. (2023). *Modeling and analysis of the tritium fuel cycle for ARC- and STEP-class D-T fusion power plants*. **Nuclear Fusion**, 63(12), 126005. DOI: `10.1088/1741-4326/acf3fc`

---

## 1. Model Physics & Verification Summary

Compared against the 3 GW DEMO benchmark (Abdou 2021), the ARC-class formulation introduces three key physical distinctions:

- **Short Liquid FLiBe Residence Time**: Nominal burn rate $\dot{N}_{\text{burn}} = 3.2364\ \text{g/h}$ (`8.99e-7 kg/s`) and liquid FLiBe residence time $\tau_1 = 4500\ \text{s} = 1.25\ \text{h}$ (vs. `24 h` in DEMO), yielding a steady-state blanket inventory of only `~4.66 g`.
- **11th Compartment — TSM Membrane**: Adds a vacuum permeation membrane ($\tau_{11} = 100\ \text{s}$) downstream of TES ($\eta_2 = 0.70$) returning directly to Storage alongside DS ($\tau_6 = 3600\ \text{s} = 1.0\ \text{h}$) and `f_DIR = 0.50`.
- **Hybrid Pulsed-to-Continuous Schedule**: Uses exact square-wave pulses (`0.5 h` period, `AF = 0.75`, 960 pulses) over the first 20 days (`0–480 h`), then transitions to continuous equivalent `AF = 0.75` for 3-year (`26298 h`) doubling evaluation.

### Key Checks
- **Static Review & Config Validation**: `tricys model review` passes with `0` findings (`PASS`), and all 3 Schema 2.0 configs pass `tricys validate`.
- **Strict Global Mass Conservation**: Peak plant-wide mass residual is **`4.070e-11 g`** over the 20-day pulsed run and **`1.727e-9 g`** (`< 1.9e-9 g`) over the 3-year evolution.

---

## 2. 20-Day Pulsed Start-Up vs. Literature Dataset (Fig. 1)

Simulated with `stopTime = 480 h`, `stepSize = 0.1 h`, and `DASSL tolerance = 1e-8`, benchmarked directly against the published 20-day high-resolution dataset (`literature_paper_20days.csv`):

| Quantity | Published Reference (Meschini 2023) | TRICYS V2.0 | Abs. Error | Rel. Error | Full Trajectory MRE ($t \ge 12\ \text{h}$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Storage Final $I_{10}(20\ \text{d})$ (g) | `753.6135` | **`753.4192`** | `0.1943 g` | **`0.0258%`** | **`0.0119%`** |
| ISS Final $I_9(20\ \text{d})$ (g) | `333.5837` | **`333.5471`** | `0.0366 g` | **`0.0110%`** | **`0.00905%`** |
| TES Final $I_2(20\ \text{d})$ (g) | `89.4159` | **`89.4145`** | `0.00147 g` | **`0.00164%`** | **`0.000789%`** |
| Breeding Zone Final $I_1(20\ \text{d})$ (g) | `4.5144` | **`4.5151`** | `0.00078 g` | **`0.0172%`** | **`0.0144%`** |
| Storage Nadir $I_{\min}$ (g) | `697.3025` | **`697.2807`** | `0.0218 g` | **`0.00312%`** | — |
| Turning-Point Time $t_m$ (days) | `4.390625` | **`4.390625`** | `8.88e-12 d` | **`2.02e-10%`** | — |

![Meschini 2023 20-Day Pulsed Start-Up Verification](../assets/images/benchmarks/meschini/Fig01_arc_20day_vs_literature.png)

---

## 3. 3-Year Evolution vs. Official TMAP8 Golden Reference (Fig. 2)

Benchmarked against the archived INL TMAP8 official verification golden reference (`fuel_cycle_Meschini`, `tmap8_3yr_reference.csv`; official archived reference comparison rather than a local TMAP8 re-run):

### 3.1 Macro Self-Sufficiency Metrics

| Metric | Official TMAP8 Golden Ref | TRICYS V2.0 | Abs. Error | Rel. Error |
| :--- | ---: | ---: | ---: | ---: |
| Doubling Time $t_d$ ($I_{10} = 2280\ \text{g}$) | `1.412651 yr` | **`1.411436 yr`** | `0.001215 yr` | **`0.0860%`** |
| Year-3 Storage $I_{10}(3\ \text{yr})$ | `3928.8492 g` | **`3931.4613 g`** | `2.6121 g` | **`0.0665%`** |
| Year-3 Total Plant Inventory $I_{\text{total}}(3\ \text{yr})$ | `4385.3370 g` | **`4387.9492 g`** | `2.6122 g` | **`0.0596%`** |

### 3.2 All 11 Compartments at Year 3

| Compartment | TRICYS V2.0 (g) | TMAP8 Gold (g) | Rel. Error |
| :--- | ---: | ---: | ---: |
| Comp 1: Breeding Zone (BZ) | `4.6579` | `4.6579` | **`0.0000%`** |
| Comp 2: Tritium Extraction System (TES) | `89.4093` | `89.4093` | **`0.0000%`** |
| Comp 3 / 4 / 5: FW / DIV / HX | `0.1051` / `0.1082` / `0.3104` | `0.1051` / `0.1082` / `0.3104` | **`0.0000%`** |
| Comp 6 / 7 / 8: DS / Vacuum Pump / FCU | `5.2557` / `15.7726` / `7.6884` | `5.2557` / `15.7726` / `7.6884` | **`0.0000%`** |
| Comp 9: Isotope Separation System (ISS) | `333.1077` | `333.1077` | **`0.0000%`** |
| Comp 11: Tritium Separation Membrane (TSM) | `0.0724` | `0.0724` | **`0.0000%`** |
| Comp 10: Storage (cumulative integrator) | `3931.4613` | `3928.8492` | **`0.0665%`** |

![Meschini 2023 3-Year Evolution vs. TMAP8](../assets/images/benchmarks/meschini/Fig02_arc_3yr_evolution_vs_tmap8.png)

---

## 4. `TBR × f_DIR` 2D Parallel Parameter Sweep (Fig. 3)

Executed via native `task.type: "sweep"` (`parallel: true`, 4 workers, compile-once amortization) over 16 three-year cases (`TBR ∈ {1.04, 1.067, 1.10, 1.15}` × `f_DIR ∈ {0.00, 0.25, 0.50, 0.75}`):

| `TBR` | `f_DIR = 0.00` (Deficit / $t_d$) | `f_DIR = 0.25` (Deficit / $t_d$) | `f_DIR = 0.50` (Deficit / $t_d$) | `f_DIR = 0.75` (Deficit / $t_d$) |
| ---: | :---: | :---: | :---: | :---: |
| **1.040** | `790.23 g` / `>3 yr` | `616.53 g` / `>3 yr` | `442.85 g` / `2.866 yr` | `269.18 g` / `2.339 yr` |
| **1.067** (Baseline) | `784.72 g` / `1.888 yr` | `611.15 g` / `1.638 yr` | **`437.59 g` / `1.411 yr`** | `264.04 g` / `1.204 yr` |
| **1.100** | `779.51 g` / `1.124 yr` | `606.03 g` / `0.995 yr` | `432.55 g` / `0.872 yr` | `259.08 g` / `0.757 yr` |
| **1.150** | `773.35 g` / `0.698 yr` | `599.95 g` / `0.624 yr` | `426.55 g` / `0.554 yr` | `253.15 g` / `0.485 yr` |

![Meschini 2023 TBR × DIR Sensitivity Sweep](../assets/images/benchmarks/meschini/Fig03_arc_tbr_dir_sensitivity.png)

- **Start-up Deficit Governed by $f_{\text{DIR}}$**: Increasing `f_DIR` from `0.00` to `0.75` bypasses ISS holdup and cuts start-up deficit by **66%** (`~785 g` down to `~264 g`), whereas raising `TBR` shifts deficit by only `~16 g`.
- **Self-Sufficiency Recovery at Low TBR**: At `TBR = 1.04`, `f_DIR <= 0.25` fails to double within 3 years, while `f_DIR >= 0.50` restores 3-year doubling capability.

---

## 5. Reproduction Command

```bash
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 tricys_benchmarks/reference_paper_benchmarks/meschini2023_arc/scripts/run_all_vv.py --mode full"
```
