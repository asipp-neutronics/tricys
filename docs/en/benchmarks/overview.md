# Verification & Benchmarks Overview (3-Layer V&V Suite)

TRICYS V2.0 establishes a **three-layer Verification & Benchmarks architecture** spanning 1:1 0D reference-paper reproduction, cross-platform 0D single-run and workflow benchmarking, and 0D–1D/2D/flowsheet multi-scale co-simulation validation, backed by the [V&V Taxonomy & SQA Traceability Matrix](sqa_traceability.md) linking requirements to source code, pytest suites, and CI gates. All benchmark models, archived datasets, and 25 cross-layer automated regression tests are maintained in the companion `tricys_benchmarks` submodule (hosted in a private repository and not distributed with the public main repository).

```mermaid
flowchart TB
    L1["Layer 1: Reference Paper 0D 1:1 Reproduction<br>Abdou 2021 (DEMO) · Jin 2026 (CFEDR) · Meschini 2023 (ARC)"]
    L2["Layer 2: Cross-Platform 0D & Workflow Benchmarks<br>TRICYS V2.0 vs SciPy vs PathSim vs INL TMAP8 (MOOSE)"]
    L3["Layer 3: Multi-Scale Co-Simulation Benchmarks<br>Wang 2022 (h2iso) · Shimada 2024 (FESTIM/TMAP8) · Zhang 2026 (DWSIM 9.0.5)"]
    QA["Cross-Layer Convergence & Regression Suite<br>38 Containerized Checks Passing (25 Benchmark Integrity/Convergence + 13 Core Co-Sim/DWSIM)"]
    L1 --> L2 --> L3 --> QA
```

---

## 1. Three-Layer Benchmark Matrix

### Layer 1: Reference Paper 0D Reproduction

| Benchmark | Reference Publication | Model Topology & Physics | Headline Verification Metrics | Detailed Report |
| :--- | :--- | :--- | :--- | :--- |
| **Abdou 2021 DEMO** | *Nucl. Fusion* 61 (2021) 013001 | 12-compartment threshold-free DEMO (Dual-Track) | 292/292 markers; TBR MRE `0.648%` (Track 1) / `0.733%` (Track 2) | [Abdou2021_DEMO](abdou_2021_demo.md) |
| **Jin 2026 CFEDR** | *Fusion Eng. Des.* 228 (2026) 115766 | 18-node staged-threshold + pulsed + DIR | 27-metric MRE **`0.402%`**; 400-d mass residual `2.49e-7 g` | [JIN2026_CFEDR](jin_2026_cfedr.md) |
| **Meschini 2023 ARC** | *Nucl. Fusion* 63 (2023) 126005 | 11-compartment liquid FLiBe + TSM + DIR | 20-d pulsed storage MRE **`0.0119%`**; 3-yr 10 subsystems vs TMAP8 gold **`0.0000%`** | [Meschini2023_ARC](meschini_2023_arc.md) |

### Layer 2: Cross-Platform 0D & Engineering Workflow Benchmarks

| Scope | Platforms Compared | Headline Findings | Detailed Report |
| :--- | :--- | :--- | :--- |
| **2.1 Four-Way Single-Run 0D Matrix** | TRICYS V2.0 (`DASSL`) · SciPy `1.18.1` (`BDF`) · PathSim `0.33.0` (`GEAR52A`) · TMAP8 (`BDF2/PJFNK`) | Abdou 5-yr four-way trajectory MRE `<= 1.02e-5%`; Jin 9600 h (5,760 exact pulses) measured **`17.555 s`** in TRICYS vs `174.045 s` in SciPy | [Four-Way Single-Run 0D Matrix](cross_platform.md) |
| **2.2 Engineering Workflow Benchmarks** | Same 4 platforms (Parallel Sweep / Nested Optimization / 500 h FOC Schedule) | `N=64` sweep **`18.910 s`** in TRICYS (23 LOC, `5.99×` faster than measured SciPy); Track 1 dual-basis uses `2` ODE evals (`7.532 s`); 16-line `.foc` schedule mass residual `5.05e-11 g` | [Engineering Workflow Benchmarks](cross_platform_workflows.md) |
| **2.3 Capability Matrix & Selection** | Full cross-platform engineering capabilities and scenario guidance | TRICYS for plant-wide 0D/sweeps/optimization; SciPy for lightweight ODE prototyping; TMAP8/FESTIM for 1D–3D PDEs coupled via Layer 3 | [Capability Matrix & Selection Guide](cross_platform_selection.md) |

### Layer 3: Multi-Scale Co-Simulation Benchmarks

| Topic | Literature & External Solver | TRICYS V2.0 Engine | Headline Verification Findings | Detailed Report |
| :--- | :--- | :--- | :--- | :--- |
| **Topic 1: CFETR Cryogenic ISS** | Wang et al. (*FED* 2022) · `h2iso` (CasADi MESH / PR & SRK) | `parameter_injection` | Identified `K_eq(298 K)` bias cutting `ISS-O CD1` holdup `2,719×`; cubic EOS + non-CMO narrows total inventory gap to `-14.0%` (ISS-I) / `+10.9%–12.5%` (ISS-O); 240 h 6-species full-plant co-sim in **`7.4 s`** | [Topic 1: h2iso Param Inject](cosim_h2iso_wang2022.md) |
| **Topic 2: ITER Divertor Retention** | Shimada et al. (*FED* 2024) · `TMAP8` / `FESTIM 2.0` (DOLFINx 0.9.0) | `online_step` | Matched-dose 2D 50-pulse FESTIM vs TMAP8 agrees within **`+0.14%` (W)** and **`-0.05%` (total)** at `20.8×` lower core-time; 48 h 960-step lockstep co-sim max `OnlineGlobalAuditor` residual **`0.0793 g` (0 violations)** | [Topic 2: FESTIM Online Step](cosim_divertor_shimada2024.md) |
| **Topic 3: CFEDR 3-Column I-ISS** | Zhang et al. (*IJHE* 2026) · Native **`DWSIM 9.0.5`** (`.NET 8`) | `offline_table` | Literature-anchored calibrated model reproduces primary `C1–C4` (OPT holdup `-3.07%` / rounding edge `-1.67%`); 35-node optimized lookup `35/35` feasible; 120 h full-plant co-sim `100%` in-domain feasible with surrogate residual `<= 3.89e-11 g` | [Topic 3: DWSIM Offline Table](cosim_dwsim_zhang2026.md) |

---

## 2. Scientific Acceptance Criteria & Evidence Governance

Every benchmark report adheres to four strict reporting rules:

1. **Explicit Verification Taxonomy**: Results distinguish (i) measured & meeting threshold, (ii) measured & not meeting threshold, (iii) extrapolated/scaled (`scaled` or `ideal_lower_bound`), and (iv) unverified.
2. **Strict Batch & Hardware Separation**: The containerized single-run 0D strict batch (`BENCHMARK_RUN_ID=layer2_20261211_strict`, `SciPy 1.18.1`) and local workflow batch (`Windows 11`, `SciPy 1.16.1`) are reported separately; single-run snapshots (`n = 1`) are explicitly labeled and never generalized as steady-state throughput.
3. **Transparent Calibration & Unreproduced Items**: Calibrated assumptions (e.g., Topic 3 Wang 2022 vessel volumes and PR acentric factors) and unreproduced items (e.g., Topic 3 hydraulic pressure drop `C6` and `-5.9% ~ -6.1%` total duty gap) are explicitly documented without back-fitting.
4. **Unified Containerized Regression**: All layers are verified inside `ghcr.io/asipp-neutronics/tricys:latest` (`OpenModelica 1.27`, `OMSimulator`, `FESTIM 2.0 / DOLFINx 0.9.0`, `DWSIM 9.0.5 + .NET 8 + pythonnet`, `CasADi`, `FMPy`, `PathSim`, `SciPy`) with **38/38 automated tests passing** (`25` in `tricys_benchmarks/tests/` + `13` core co-sim/DWSIM regression tests).

---

## 3. Unified Containerized Reproduction

Where companion submodule access is available, use the cross-platform container wrapper to execute convergence checks and the full regression suite:

```bash
# Linux / macOS / WSL
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh

# Cross-layer Layer 2/3 timestep convergence audit
$RUN "python3 tricys_benchmarks/tests/convergence/run_timestep_convergence.py"

# Full 25-test benchmark integrity, boundary-contract, and convergence suite
pytest -q --disable-warnings -p no:cacheprovider tricys_benchmarks/tests
```
