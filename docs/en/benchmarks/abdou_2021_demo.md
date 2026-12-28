# Abdou2021_DEMO Verification & Validation Benchmark

TRICYS V2.0 consolidates theoretical Verification & Validation (V&V) benchmarks under `reference_paper_benchmarks/abdou2021_demo/` inside the companion `tricys_benchmarks` submodule (maintained in a private repository and not distributed with the public repository), reproducing all 11 benchmark figures (**292 digitized calculation markers**) from the seminal DEMO tritium self-sufficiency study:

> Abdou, M. A., Riva, M., Ying, A., Day, C., Loarte, A., Baylor, L. R., Humrickhouse, P., Fuerst, T. F., & Cho, S. (2021). *Physics and technology considerations for the deuterium–tritium fuel cycle and conditions for tritium fuel self-sufficiency*. **Nuclear Fusion**, 61(1), 013001. DOI: `10.1088/1741-4326/abbf35`

---

## 1. Dual-Track Methodology & Core Model

- **Generic Modelica Model**: `tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/models/Abdou2021.mo` (clean-room 15-subsystem / 12-compartment zero-threshold D-T fuel cycle model).
- **Track 1 — Dual-Basis Closed-Form Direct Optimization** (`tricys.analysis.dual_basis`): Derives exact analytical response mappings via dual-basis pre-integration to solve minimum start-up inventory $I_S^0$ and required $\text{TBR}_R$ in milliseconds.
- **Track 2 — Rigid ODE Nested Bisection Optimization** (`nested_bisection`): Integrates full dynamic Modelica DAEs with OpenModelica DASSL; outer bisection on $I_S^0$ enforces the dynamic reserve lower bound while inner bisection on $\text{TBR}$ converges target doubling time $t_d = 5\text{ yr}$.
- **Distilled Physics Rules**: Operational bounds and MRT remediation rules are codified in `skills/tricys-agent/references/abdou_2021_physics_rules.md` and `abdou_1986_mrt_remediation.md`.

```mermaid
graph LR
    A[Abdou 2021 Formulation] --> B[Track 1: Dual-Basis Closed-Form]
    A --> C[Track 2: Rigid ODE Nested Bisection]
    B --> D[Cross-Track Parity Audit]
    C --> D
    D --> E[292 Sub-Pixel Literature Markers]
    E --> F[300 DPI Dual-Panel Visual Reports]
```

---

## 2. Quantitative Verification Dashboard (292 Discrete Markers)

Based on the automated CSV audit reports under `tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/data/reports/` (equal point weighting; zero-reference points require inspecting absolute error; match count reflects marker coverage):

| Optimization Track | Matched Markers | All-Point MRE | TBR-Only MAE | TBR-Only MRE |
| :--- | :---: | :---: | :---: | :---: |
| **Track 1** (Dual-Basis Closed-Form) | `292 / 292` | **`2.136%`** | **`0.007430`** | **`0.648%`** |
| **Track 2** (Nested Bisection ODE) | `292 / 292` | **`2.084%`** | **`0.008425`** | **`0.733%`** |

### Per-Figure Benchmark Matrix (Fig. 04 – Fig. 15)

| Figure | Physical Scenario & Metric | Markers | Track 1 MAE / MRE | Track 2 MAE / MRE | Cross-Track Mean Diff (TBR / $I_S^0$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fig 04** | Required $\text{TBR}_R$ vs $\eta_f f_b$ ($t_p=1,4,12\text{ h}$) | 27 | `0.0083` / `0.73%` | **`0.0021` / `0.18%`** | `0.754%` / `1.213%` |
| **Fig 05** | Required $\text{TBR}_R$ vs Availability $AF$ (`6.5%–100%`) | 22 | **`0.0088` / `0.76%`** | `0.0133` / `1.15%` | `0.505%` / `0.350%` |
| **Fig 06** | Required $\text{TBR}_R$ vs DIR Ratio $f_{\text{DIR}}$ (`10%–90%`) | 20 | `0.0019` / `0.17%` | **`0.0014` / `0.12%`** | `0.252%` / `0.496%` |
| **Fig 07** | Required $\text{TBR}_R$ vs Doubling Time (Near-Term $AF=30\%$) | 29 | `0.0169` / `1.44%` | **`0.0162` / `1.37%`** | `0.545%` / `0.345%` |
| **Fig 08** | Required $\text{TBR}_R$ vs Doubling Time (Commercial $AF=80\%$) | 32 | **`0.0057` / `0.52%`** | `0.0136` / `1.22%` | `1.870%` / `0.441%` |
| **Fig 10** | Start-up $I_S^0$ vs $\eta_f f_b$ ($t_p=1,4,12\text{ h}$) | 24 | `0.329 kg` / `2.37%` | **`0.307 kg` / `2.11%`** | `0.082%` / `0.268%` |
| **Fig 11** | Start-up $I_S^0$ vs DIR Ratio $f_{\text{DIR}}$ | 20 | **`0.260 kg` / `1.63%`** | `0.260 kg` / `1.68%` | `0.057%` / `0.177%` |
| **Fig 12** | Start-up $I_S^0$ vs Reserve Time $t_r$ (`0–48 h`) | 30 | `0.484 kg` / `3.80%` | **`0.434 kg` / `3.11%`** | `0.066%` / `0.703%` |
| **Fig 13** | Reserve $I_r$ vs Reserve Time $t_r$ (incl. $t_r=0$ origin) | 30 | `0.098 kg` / `7.97%` | `0.098 kg` / `7.97%` | — |
| **Fig 14** | Required $\text{TBR}_R$ vs Reserve Time $t_r$ (`0–48 h`) | 30 | **`0.0021` / `0.19%`** | `0.0023` / `0.21%` | `0.383%` / `0.608%` |
| **Fig 15** | Start-up $I_S^0$ Linear Scaling vs Power (`0.1–3 GW`) | 28 | `0.333 kg` / `2.76%` | **`0.332 kg` / `2.66%`** | `0.039%` / `0.155%` |

!!! note "Audit Scope & Standalone Table 5 Cases"
    - **Fig 13 Low-Reserve Sensitivity**: At $t_r = 2\text{ h}, \eta_f f_b = 3.0\%$, absolute deviation is ~`0.36 kg`, so the small denominator raises the figure-wide unweighted MRE (`7.97%`).
    - **Table 5 Cases** ($AF = 10\% \sim 100\%$, 6 cases excluded from the 292 markers): Per the latest `VERIFICATION_REPORT.md` audit, **Track 1** shows `1.37%–14.64%` relative error (`4.7342 vs 5.05`, `6.25%` at `AF=10%`; `3.0608 vs 2.67`, `14.64%` at `AF=30%`), while **Track 2**—after widening `Fig05` search bounds to `outer: [1000.0, 260000.0]` and `inner: [1.0, 8.0]`—converges to **`1.41%–6.19%`** relative error across all 6 cases (`4.7375 vs 5.05`, `6.19%` at `AF=10%`; `2.6321 vs 2.67`, `1.42%` at `AF=30%`).

---

## 3. Cross-Track Parity Verification

![Cross-Track TBR Parity](../assets/images/benchmarks/abdou/parity_plot_tbr.png)

![Cross-Track Start-up Inventory Parity](../assets/images/benchmarks/abdou/parity_plot_is0.png)

![Track 1 vs. Track 2 Required TBR Relative Difference Distribution (Mean 0.517%, Median 0.110%)](../assets/images/benchmarks/abdou/relative_error_distribution.png)

---

## 4. Figure-by-Figure Visual Audit

### 4.1 Required $\text{TBR}_R$ Boundaries (Fig. 04 – Fig. 08, Fig. 14)

=== "Track 2 (Nested ODE)"

    ![Fig 04 Track 2](../assets/images/benchmarks/abdou/Fig04_track2_vs_literature.png)
    ![Fig 05 Track 2](../assets/images/benchmarks/abdou/Fig05_track2_vs_literature.png)
    ![Fig 06 Track 2](../assets/images/benchmarks/abdou/Fig06_track2_vs_literature.png)
    ![Fig 07 Track 2](../assets/images/benchmarks/abdou/Fig07_track2_vs_literature.png)
    ![Fig 08 Track 2](../assets/images/benchmarks/abdou/Fig08_track2_vs_literature.png)
    ![Fig 14 Track 2](../assets/images/benchmarks/abdou/Fig14_track2_vs_literature.png)

=== "Track 1 (Dual-Basis Closed-Form)"

    ![Fig 04 Track 1](../assets/images/benchmarks/abdou/Fig04_track1_vs_literature.png)
    ![Fig 05 Track 1](../assets/images/benchmarks/abdou/Fig05_track1_vs_literature.png)
    ![Fig 06 Track 1](../assets/images/benchmarks/abdou/Fig06_track1_vs_literature.png)
    ![Fig 07 Track 1](../assets/images/benchmarks/abdou/Fig07_track1_vs_literature.png)
    ![Fig 08 Track 1](../assets/images/benchmarks/abdou/Fig08_track1_vs_literature.png)
    ![Fig 14 Track 1](../assets/images/benchmarks/abdou/Fig14_track1_vs_literature.png)

### 4.2 Start-up Inventory $I_S^0$ & Reserve $I_r$ Scaling (Fig. 10 – Fig. 13, Fig. 15)

=== "Track 2 (Nested ODE)"

    ![Fig 10 Track 2](../assets/images/benchmarks/abdou/Fig10_track2_vs_literature.png)
    ![Fig 11 Track 2](../assets/images/benchmarks/abdou/Fig11_track2_vs_literature.png)
    ![Fig 12 Track 2](../assets/images/benchmarks/abdou/Fig12_track2_vs_literature.png)
    ![Fig 13 Track 2](../assets/images/benchmarks/abdou/Fig13_track2_vs_literature.png)
    ![Fig 15 Track 2](../assets/images/benchmarks/abdou/Fig15_track2_vs_literature.png)

=== "Track 1 (Dual-Basis Closed-Form)"

    ![Fig 10 Track 1](../assets/images/benchmarks/abdou/Fig10_track1_vs_literature.png)
    ![Fig 11 Track 1](../assets/images/benchmarks/abdou/Fig11_track1_vs_literature.png)
    ![Fig 12 Track 1](../assets/images/benchmarks/abdou/Fig12_track1_vs_literature.png)
    ![Fig 13 Track 1](../assets/images/benchmarks/abdou/Fig13_track1_vs_literature.png)
    ![Fig 15 Track 1](../assets/images/benchmarks/abdou/Fig15_track1_vs_literature.png)

---

## 5. Reproduction Commands

```bash
# Recommended one-command containerized reproduction (All-in-One Docker)
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/run_all_vv.py"

# Or run Track 1 / Track 2 suites and audit/plotting scripts individually
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/run_track_suite.py --track track1
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/run_track_suite.py --track track2
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/compare_tracks_data.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/compare_track1_with_literature.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/compare_track_with_literature.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/plot_track1_vs_literature.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/plot_track2_vs_literature.py
```
