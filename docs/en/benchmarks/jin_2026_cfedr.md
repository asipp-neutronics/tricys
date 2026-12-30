# JIN2026_CFEDR Engineering Benchmark & 1:1 Reproduction Report

TRICYS V2.0 benchmarks plant-wide engineering tritium fuel cycle modeling and multi-scale co-simulation against the **CFEDR** (China Fusion Engineering Demo Reactor) reference study:

> Jin, C., Zhang, X., Gui, L., Jiang, Y., & Zheng, S. (2026). *CFEDR tritium fuel cycle model and tritium self-sufficiency analysis*. **Fusion Engineering and Design**, 228, 115766. DOI: `10.1016/j.fusengdes.2026.115766`

---

## 1. Executive Summary (`tricys_benchmarks/reference_paper_benchmarks/jin2026_cfedr/`)

The `reference_paper_benchmarks/jin2026_cfedr/` directory inside the standalone companion `tricys_benchmarks` repository hosts the **19-node (18 tritium compartments + pulse source)** pure-Modelica plant model (`models/JIN2026.mo`, `CFEDR.Cycle`) aligned with Jin et al. (2026) Fig. 1 and Tables 1–3, together with **10 dedicated Schema 2.0 configurations** reproducing **Table 4 and all 12 core simulation figures (`Fig. 2`–`Fig. 13`)**:

- **Model Health & Conservation**: Static model review passes with `0` findings (`19` inventory variables, `128` parameters); the 400-day baseline simulation maintains an 18-node plant-wide peak mass residual of **`2.489e-07 g`** (final `2.481e-07 g`).
- **27-Metric Quantitative Agreement** (`data/jin2026_vs_literature_comparison.csv`):
  - **Mean Relative Error (MRE)**: **`0.402%`**
  - **Maximum Relative Error**: **`2.632%`** (at `Fig. 6` `DF = 0.50`: `2.638 kg` vs `2.57 kg`)

---

## 2. Table 4 & Baseline Dynamic Signatures (`Fig. 2`–`Fig. 4`)

### 2.1 Table 4 Self-Sufficiency Metrics

| Metric | Operating Condition | Jin et al. (2026) | TRICYS / `JIN2026.mo` | Rel. Error |
| :--- | :--- | :---: | :---: | :---: |
| Minimum Start-up Deficit ($I_0 - I_{\min}$) | $P_{\text{fus}}=1.5\text{ GW}, \text{DF}=0.9, \Lambda=1.1$ | `3211.9 g` | **`3211.72 g`** | `0.0056%` |
| Turning-Point Time $t_m$ | Baseline (`burn_T = 1.5 h`) | `171.5 h` | **`171.50 h`** (`7.15 d`) | **`0.000%`** |
| Doubling Time $t_d$ | Baseline 400-day run (`sds -> 7000 g`) | `350.9 d` | **`350.42 d`** (`8410.0 h`) | `0.138%` |
| 5-Yr Reserve Inventory $I_r$ at $\text{TBR}_r = 1.039$ | $\text{DF}=0.5, I_S^0 = 3726\text{ g}$ | `1150 g` | **`1150.17 g`** ($t_d = 4.94\text{ yr}$) | `0.015%` |

![Fig. 2 Baseline SDS Evolution](../assets/images/benchmarks/jin/Fig02_sds_evolution.png)

### 2.2 High-Holdup Subsystem Ranking & Outflow Onset Cascade (`Fig. 3`–`Fig. 4`)

With `stepSize = 0.05 h` (3-min resolution) over 15 days, the simulation reproduces both the >50 g inventory ranking and sequential threshold-delay cascade:

| Subsystem | Paper Inventory (`§3.1.2`) | TRICYS Day 15 (`g`) | Paper Onset (`§3.1.3`) | TRICYS Onset (`h`) |
| :--- | :---: | :---: | :---: | :---: |
| **Pump System (`ps`)** | `~680 g` | `663.56 g` (pulsed trough) | `~1.92 h` | **`1.95 h`** |
| **TEP (`tep`)** | `~660 g` | **`662.45 g`** | — | `1.95 h` |
| **I-ISS (`i_iss`)** | `~597 g` | **`597.18 g`** | `~10.1 h` | **`10.05 h`** |
| **CPS of PFC (`cps_pfc`)** | `~500 g` | `522.23 g` | `~54.0 h` | **`54.05 h`** |
| **TES (`tes`)** | `~308 g` | **`308.19 g`** | `41.9 h` | **`41.95 h`** |
| **Breeding Zone (`bz`)** | `~228 g` | **`227.03 g`** | Immediate | `~0.00 h` |
| **O-ISS (`o_iss`)** | `<150 g` | `118.01 g` | `50.4 h` | **`50.40 h`** |
| **WDS (`wds`)** | `<50 g` | `16.64 g` | `99.0 h` | **`99.00 h`** |

![Fig. 3 High-Holdup Subsystems](../assets/images/benchmarks/jin/Fig03_subsystems_inventory.png)
![Fig. 4 Subsystem Outflow Delays](../assets/images/benchmarks/jin/Fig04_subsystems_outflow.png)

---

## 3. Parametric Sensitivity Reproduction (`Fig. 5`–`Fig. 13`)

Following §3.2.1 and Eq. (3), the baseline (`1500 MW, DF = 0.9`) safety reserve is **`200 g`** (baseline start-up total = `3211.7 + 200 = 3411.7 g = 3.41 kg`); across varying burn rates ($P_{\text{fus}} \cdot \text{DF}$), reserve scales proportionally as $I_r = 200 \cdot (P_{\text{fus}}/1500) \cdot (\text{DF}/0.9)$:

- **Fusion Power (`Fig. 5`, `100–3000 MW`)**: **`1.507 kg`** at `100 MW` (`1.52 kg`, `0.87%` err), **`3.412 kg`** at `1500 MW` (`3.41 kg`, `0.05%` err), **`5.454 kg`** at `3000 MW` (`5.44 kg`, `0.26%` err); $t_m$ drops from `26.73 d` to `6.59 d`.
- **Duty Factor & Pulse Period (`Fig. 6–7`)**: Increasing `DF` from `0.50` to `0.99` raises start-up inventory from `2.638 kg` (`2.57 kg`) to `3.590 kg` (`3.57 kg`) and shortens $t_m$ (`8.31 -> 7.07 d`); extending single-pulse burn from `10 min` to `3 h` raises start-up demand gently (`3.387 -> 3.434 kg`) with growing Day 2–14 sawtooth amplitude.
- **Burn Fraction & Fueling Efficiency (`Fig. 8–9`)**: $f_b = 2\% \to 10\%$ reduces start-up inventory from `5.824 kg` (`5.82 kg`) to `2.607 kg` (`2.60 kg`), reproducing the slight $t_m$ rebound above `8%`; $\eta_f = 10\% \to 98\%$ reduces start-up inventory from `9.859 kg` (`~9.8 kg`) to `2.632 kg` (`~2.6 kg`).
- **TBR & DIR (`Fig. 10–13`)**: Increasing `TBR` (`1.05–1.20`) accelerates $t_m$ (`8.67 -> 5.83 d`) and raises Day 8 BZ inventory (`216.7 -> 247.7 g` vs `~215 -> ~245 g`); increasing `DIR` (`10%–85%`) lowers start-up inventory (`4.903 -> 3.416 kg` vs `4.90 -> 3.41 kg`) as `I-ISS` holdup drops from `2083 g` to `597 g`.

=== "Core Power & Pulse Parameters (Fig. 5–8)"

    ![Fig. 5 Fusion Power](../assets/images/benchmarks/jin/Fig05_startup_vs_power.png)
    ![Fig. 6 Duty Factor](../assets/images/benchmarks/jin/Fig06_startup_vs_df.png)
    ![Fig. 7 Pulse Duration](../assets/images/benchmarks/jin/Fig07_sds_vs_pulse_period.png)
    ![Fig. 8 Burn Fraction](../assets/images/benchmarks/jin/Fig08_startup_vs_burn_fraction.png)

=== "Fueling, TBR & DIR Loops (Fig. 9–13)"

    ![Fig. 9 Fueling Efficiency](../assets/images/benchmarks/jin/Fig09_startup_vs_fueling_efficiency.png)
    ![Fig. 10 TBR Sensitivity](../assets/images/benchmarks/jin/Fig10_startup_vs_tbr.png)
    ![Fig. 11 BZ Inventory](../assets/images/benchmarks/jin/Fig11_bz_inventory_vs_tbr.png)
    ![Fig. 12 DIR Sensitivity](../assets/images/benchmarks/jin/Fig12_startup_vs_dir.png)
    ![Fig. 13 I-ISS Inventory](../assets/images/benchmarks/jin/Fig13_iiss_inventory_vs_dir.png)

---

## 4. Reproduction Commands & Related Multi-Scale Benchmarks

```bash
# From standalone tricys_benchmarks/ root (All-in-One Docker container)
RUN=./multiscale_cosim_benchmarks/docker/run_in_container.sh

# 1. Static model review + Schema 2.0 validation & compile across all 10 configs
$RUN "python3 reference_paper_benchmarks/jin2026_cfedr/scripts/run_all_vv.py --mode validate"

# 2. Full 1-to-1 figure reproduction (simulations + comparison CSV + 12 PNGs)
$RUN "python3 reference_paper_benchmarks/jin2026_cfedr/scripts/run_all_vv.py --mode figures"
```

Multi-scale co-simulation studies extending the CFEDR fuel cycle topology are documented in the Layer 3 benchmarks:

- **CFEDR 3-Column Closed-Loop `I-ISS` (`offline_table` + DWSIM 9.0.5)**: See [Topic 3: Zhang 2026 I-ISS](cosim_dwsim_zhang2026.md).
- **Cryogenic Distillation (`parameter_injection` + `h2iso`)**: See [Topic 1: Wang 2022 ISS](cosim_h2iso_wang2022.md).
- **Divertor Multi-Physics Retention (`online_step` + FESTIM 2.0 / TMAP8)**: See [Topic 2: Shimada 2024 Divertor](cosim_divertor_shimada2024.md).
