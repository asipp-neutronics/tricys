# Verification & Benchmarks Overview (3-Layer V&V Suite)

TRICYS V2.0 establishes a **three-layer Verification & Benchmarks architecture** spanning 1:1 0D reference-paper reproduction, cross-platform 0D single-run/workflow/strong-scaling/Sobol-UQ benchmarking, and 0D–1D/2D/flowsheet multi-scale co-simulation & zero-rollback resilience validation—backed by the [V&V Taxonomy & SQA Traceability Matrix](sqa_traceability.md) linking requirements to source code, pytest suites, and CI gates. All benchmark models, archived datasets, and automated regression tests (`25` core cross-layer + `5` extended archive & traceability checks) are maintained in the standalone companion `tricys_benchmarks` repository.

```mermaid
flowchart TB
    L1["Layer 1: Reference Paper 0D 1:1 Reproduction<br>Abdou 2021 (DEMO) · Jin 2026 (CFEDR) · Meschini 2023 (ARC)"]
    L2["Layer 2: Cross-Platform 0D, Workflows, Scaling & UQ<br>TRICYS vs SciPy/PathSim/TMAP8 · N=128 Strong Scaling · 6,144-Run Sobol GSA & ModelAuditor"]
    L3["Layer 3: Multi-Scale Co-Simulation & Online Resilience<br>Wang 2022 (h2iso) · Shimada 2024 (FESTIM/TMAP8) · Zhang 2026 (DWSIM 9.0.5) · Resilience Stack"]
    QA["Cross-Layer Convergence & Regression Suite<br>25 Core Benchmark Tests + 5 Extended Archive/Traceability Checks + 13 Core Co-Sim/DWSIM Regressions"]
    L1 --> L2 --> L3 --> QA
```

---

## 1. Three-Layer Benchmark Matrix

### Layer 1: Reference Paper 0D Reproduction

| Benchmark | Reference Publication | Model Topology & Physics | Headline Verification Metrics | Detailed Report |
| :--- | :--- | :--- | :--- | :--- |
| **Abdou 2021 DEMO** | *Nucl. Fusion* 61 (2021) 013001 | 12-compartment threshold-free DEMO (Dual-Track) | 292/292 markers; TBR MRE `0.648%` (Track 1) / `0.733%` (Track 2) | [Abdou2021_DEMO](abdou_2021_demo.md) |
| **Jin 2026 CFEDR** | *Fusion Eng. Des.* 228 (2026) 115766 | 19-node (18 compartments + pulse) staged-threshold + DIR | 27-metric MRE **`0.402%`**; 400-d mass residual `2.49e-7 g` | [JIN2026_CFEDR](jin_2026_cfedr.md) |
| **Meschini 2023 ARC** | *Nucl. Fusion* 63 (2023) 126005 | 11-compartment liquid FLiBe + TSM + DIR | 20-d pulsed storage MRE **`0.0119%`**; 3-yr 10 subsystems vs TMAP8 gold **`0.0000%`** | [Meschini2023_ARC](meschini_2023_arc.md) |

### Layer 2: Cross-Platform 0D & Engineering Workflow Benchmarks

| Scope | Platforms Compared | Headline Findings | Detailed Report |
| :--- | :--- | :--- | :--- |
| **2.1 Four-Way Single-Run 0D Matrix** | TRICYS V2.0 (`DASSL`) · SciPy `1.18.1` (`BDF`) · PathSim `0.33.0` (`GEAR52A`) · TMAP8 (`BDF2/PJFNK`) | Abdou 5-yr four-way trajectory MRE `<= 1.02e-5%`; Jin 9600 h (5,760 exact pulses) measured **`17.555 s`** in TRICYS vs `174.045 s` in SciPy | [Four-Way Single-Run 0D Matrix](cross_platform.md) |
| **2.2 Engineering Workflow Benchmarks** | Same 4 platforms (Parallel Sweep / Nested Optimization / 500 h FOC Schedule) | `N=64` sweep **`18.910 s`** in TRICYS (23 LOC, `5.99×` faster than measured SciPy); Track 1 dual-basis uses `2` ODE evals (`7.532 s`); 16-line `.foc` schedule mass residual `5.05e-11 g` | [Engineering Workflow Benchmarks](cross_platform_workflows.md) |
| **2.3 Capability Matrix & Selection** | Full cross-platform engineering capabilities and scenario guidance | TRICYS for plant-wide 0D/sweeps/optimization; SciPy for lightweight ODE prototyping (with M7 equal-tolerance check in `platform_scipy/`); TMAP8/FESTIM for 1D–3D PDEs coupled via Layer 3 | [Capability Matrix & Selection Guide](cross_platform_selection.md) |
| **2.4 Strong Scaling, WF2 Ablation & 6,144-Run Sobol UQ** | $N=128$ scaling ($p=1..8$), upgraded dual-track ablation, 6,144-run Sobol GSA & `ModelAuditor` closure | $p=8$ solve speedup **`5.79×`** (`72.3%` eff., RSS `413.5 MB`); Track 2 hot-start+secant `120 -> 51` evals; 6,144-run Sobol in **`321.9 s`** (`38.8 MB` HDF5); `19` injected faults patched to `0` critical | `tricys_benchmarks/cross_platform_benchmarks/workflow_benchmarks/scaling_and_uq/` |

### Layer 3: Multi-Scale Co-Simulation Benchmarks

| Topic | Literature & External Solver | TRICYS V2.0 Engine | Headline Verification Findings | Detailed Report |
| :--- | :--- | :--- | :--- | :--- |
| **Topic 1: CFETR Cryogenic ISS** | Wang et al. (*FED* 2022) · `h2iso` (CasADi MESH / PR & SRK) | `parameter_injection` | Identified `K_eq(298 K)` bias cutting `ISS-O CD1` holdup `2,719×`; cubic EOS + non-CMO narrows total inventory gap to `-14.0%` (ISS-I) / `+10.9%–12.5%` (ISS-O); 240 h 6-species full-plant co-sim in **`7.64 s`** | [Topic 1: h2iso Param Inject](cosim_h2iso_wang2022.md) |
| **Topic 2: ITER Divertor Retention** | Shimada et al. (*FED* 2024) · `TMAP8` / `FESTIM 2.0` (DOLFINx 0.9.0) | `online_step` | Matched-dose 2D 50-pulse FESTIM vs TMAP8 agrees within **`+0.14%` (W)** and **`-0.05%` (total)** at `20.8×` lower core-time; 48 h 960-step lockstep co-sim max `OnlineGlobalAuditor` residual **`0.0793 g` (0 violations)** | [Topic 2: FESTIM Online Step](cosim_divertor_shimada2024.md) |
| **Topic 3: CFEDR 3-Column I-ISS** | Zhang et al. (*IJHE* 2026) · Native **`DWSIM 9.0.5`** (`.NET 8`) | `offline_table` | Literature-anchored calibrated model reproduces primary `C1–C4` (OPT holdup `-3.07%` / rounding edge `-1.67%`); 35-node optimized lookup `35/35` feasible; 120 h full-plant co-sim **`98.07%`** cumulative feed mass feasible (`100%` in-domain) with surrogate residual `<= 3.89e-11 g` | [Topic 3: DWSIM Offline Table](cosim_dwsim_zhang2026.md) |
| **Online Resilience Verification** | Real FMI 2.0 FMU fault injection & stability tests | `online_step` wrappers | Multi-rate FOH `0.0%` remainder timing error; leaky-bucket stability & non-negative clamping; Shadow FMU crash takeover reduces jump **`251.2×`** (`2.3e-8 g` vs `5.523 g` unsynced) | `tricys_benchmarks/multiscale_cosim_benchmarks/resilience_verification/` |

---

## 2. Scientific Acceptance Criteria & Evidence Governance

Every benchmark report adheres to four strict reporting rules:

1. **Explicit Verification Taxonomy**: Results distinguish (i) measured & meeting threshold, (ii) measured & not meeting threshold, (iii) extrapolated/scaled (`scaled` or `ideal_lower_bound`), and (iv) unverified.
2. **Strict Batch & Hardware Separation**: The containerized single-run 0D strict batch (`BENCHMARK_RUN_ID=layer2_20261211_strict`, `SciPy 1.18.1`) and local workflow batch (`Windows 11`, `SciPy 1.16.1`) are reported separately; single-run snapshots (`n = 1`) are explicitly labeled and never generalized as steady-state throughput.
3. **Transparent Calibration & Unreproduced Items**: Calibrated assumptions (e.g., Topic 3 Wang 2022 vessel volumes and PR acentric factors) and unreproduced items (e.g., Topic 3 hydraulic pressure drop `C6` and `-5.9% ~ -6.1%` total duty gap) are explicitly documented without back-fitting.
4. **Unified Containerized Regression**: All layers are verified inside `ghcr.io/asipp-neutronics/tricys:latest` (`OpenModelica 1.27.2`, `OMSimulator`, `FESTIM 2.0 / DOLFINx 0.9.0`, `DWSIM 9.0.5 + .NET 8 + pythonnet`, `CasADi`, `FMPy`, `PathSim`, `SciPy`) with **43/43 automated containerized checks passing** (`25` core + `5` extended archive/traceability checks in `tricys_benchmarks` + `13` core co-sim/DWSIM regression tests).

---

## 3. Unified Containerized Reproduction

From the root of the standalone `tricys_benchmarks` repository, use the cross-platform container wrapper to execute convergence checks and the full regression suite:

```bash
# Linux / macOS / WSL (inside standalone tricys_benchmarks/)
RUN=./multiscale_cosim_benchmarks/docker/run_in_container.sh

# Cross-layer Layer 2/3 timestep convergence audit
$RUN "python3 tests/convergence/run_timestep_convergence.py"

# Full 25 core + 5 extended archive & traceability benchmark integrity, boundary-contract, and convergence tests
$RUN "python3 -m pytest -q --disable-warnings -p no:cacheprovider tests/ multiscale_cosim_benchmarks/resilience_verification/ cross_platform_benchmarks/workflow_benchmarks/scaling_and_uq/"
```
