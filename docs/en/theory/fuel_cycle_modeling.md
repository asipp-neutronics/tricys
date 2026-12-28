# Unified State-Space & Reactor Topologies

TRICYS formulates the plant-wide fusion Tritium Fuel Cycle (TFC) as a coupled stiff Differential-Algebraic Equation (DAE) network spanning the **inner fuel cycle, outer fuel cycle, and water/ventilation detritiation loops**. This page details the Mean Residence Time (MRT) unified state-space formulation, explicit time-base governance, and the three benchmark reactor topologies (DEMO, CFEDR, and ARC). For stiff DASSL integration and dual-track inverse self-sufficiency optimization, continue to [Stiff Solvers & Dual-Track Optimization](inverse_optimization.md).

---

## 1. Unified State-Space & One-Way Decoupled Formulation

To handle both threshold-free linear reference models and engineering nonlinear models with staged holdup thresholds, TRICYS structures the plant dynamics in four progressive layers:

**1. Topological Partitioning & State Ordering**: Divide the plant into $N$ dynamic inventory compartments plus zero-holdup algebraic flow nodes. Assigning the Storage and Delivery System (SDS) to state $N$, $I_{\mathrm{SDS}}(t) \equiv I_N(t)$, the remaining $N-1$ upstream compartments with finite holdup form the upstream state vector:

$$\mathbf{x}(t) = [I_1(t), I_2(t), \ldots, I_{N-1}(t)]^{\mathrm T}$$

Ultra-fast units such as the Fueling System (FS) can be modeled as zero-holdup algebraic flow nodes (e.g., DEMO uses 12 process units plus an algebraic Plasma node giving $N=11$; CFEDR uses 19 nodes with algebraic FS and dynamic Plasma giving $N=18$). Because fueling demand is driven by the external operating schedule, **upstream state evolution is independent of instantaneous SDS inventory**, yielding a clean one-way "Upstream $\to$ SDS" coupling structure.

**2. Operating Modulation & Linear Source Separation**: Define the composite on/off operating function $u(t) = u_{\mathrm{pulse}}(t)\, u_{\mathrm{availability}}(t) \in \{0, 1\}$, capturing pulse duty factor $\mathrm{DF} = T_{\mathrm{on}} / (T_{\mathrm{on}} + T_{\mathrm{off}})$ and availability $\mathrm{AF} = \mathrm{MTBF} / (\mathrm{MTBF} + \mathrm{MTTR})$. Given nominal burn rate $\dot N_0^-$, fueling efficiency $\eta_f$, and burnup fraction $f_b$, the instantaneous burn, fueling demand, and breeding source are:

$$\dot N^-(t) = \dot N_0^- u(t), \qquad Q_{\mathrm{fuel}}(t) = \frac{\dot N_0^-}{\eta_f f_b} u(t), \qquad S_{\mathrm{breed}}(t) = \Lambda \dot N_0^- u(t)$$

where $\Lambda$ is the candidate tritium breeding ratio, separating external upstream forcing linearly as $S_i(t; \Lambda) = (\Lambda b_{\mathrm{breed},i} + b_{\mathrm{fuel},i}) u(t)$. During dwell or outage intervals ($u(t)=0$), external forcing drops to zero while existing inventories continue to transport, extract, and decay.

**3. Effective Transportable Threshold Operator & Dynamic Mass Balance**: Building on the lumped Mean Residence Time (MRT) methodology of **Abdou et al. (*Fusion Technology* 9, 1986, pp. 250–285)** and incorporating minimum working holdup thresholds ($I_{\mathrm{th},i} \ge 0$), define the unified truncated outflow operator:

$$\mathcal H_i(I_i) = \max(0,\, I_i - I_{\mathrm{th},i}), \qquad F_i(t) = \frac{\mathcal H_i(I_i(t))}{\tau_i}$$

When $I_{\mathrm{th},i} = 0$ and $I_i \ge 0$, this reduces to classical linear residence-time outflow $I_i / \tau_i$; when $I_{\mathrm{th},i} > 0$, it captures piecewise cold-start fill-before-outflow behavior. Including radioactive decay ($\lambda_i$), non-radioactive process losses $L_i(I_i)$, and recoverable loss streams $R_i(I_i) = \gamma_i \epsilon_i \mathcal H_i(I_i)/\tau_i$ routed to the Ventilation Detritiation System (VDS), the governing balances are:

$$\frac{\mathrm d I_i}{\mathrm dt} = \sum_{j=1}^{N-1} f_{j\to i} F_j + \sum_{j=1}^{N-1} r_{j\to i} R_j - F_i - L_i - \lambda_i I_i + S_i(t; \Lambda)$$

$$\frac{\mathrm d I_{\mathrm{SDS}}}{\mathrm dt} = F_{\mathrm{return}}(t) - Q_{\mathrm{SDS}}(t) - L_{\mathrm{SDS}}(t) - \lambda_{\mathrm{SDS}} I_{\mathrm{SDS}}(t)$$

With cold-start initial conditions $I_i(0) = 0\ (i=1,\ldots,N-1)$ and centralized startup inventory $I_{\mathrm{SDS}}(0) = I_S^0 > 0$, the plant transient is uniquely closed.

**4. Explicit Time-Base Governance (`scenario.time_base`)**: To eliminate 3600× unit-mismatch bugs between engineering hours (`h`) and SI seconds (`s`), V2.0 mandates **hours (`h`)** for user configuration (`startTime`, `stopTime`, `stepSize`) and **SI seconds (`s`)** for underlying solver integration and HDF5 storage, linked through an explicit model `time_scale` (`3600.0` for second-based models, `1.0` for hour-based models; cross-benchmark consistency $\mathrm{rtol} \le 10^{-6}$).

---

## 2. Three Reference Reactor Topologies

### 2.1 DEMO Theoretical Benchmark (Abdou2021)

For fuel self-sufficiency V&V, [`tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo`](../benchmarks/abdou_2021_demo.md) (`Abdou2021.mo`) implements the **12-component threshold-free DEMO fuel cycle** strictly following *Abdou et al., Nucl. Fusion 61 (2021) 013001* (DOI: `10.1088/1741-4326/abbf35`).

![DEMO 12-Component Plant-Wide Tritium Fuel Cycle Topology](../assets/images/demo_fuel_cycle_topology.jpg)

- **Three Coupled Loops ($N=11$ Dynamic States)**:
    - **Inner fuel cycle (514)**: `SDS` (511) $\to$ `FS` (512, algebraic) $\to$ `Plasma` (513, algebraic) $\to$ `VP` (507, $\tau_7 = 0.17\text{ h}$) $\to$ `FCU` (508, $\tau_8 = 0.33\text{ h}$) $\to$ `ISS` (509, $\tau_9 = 3.5\text{ h}$) $\to$ `SDS`, coupled with `EDS/WDS` (510, $\tau_{10} = 1\text{ h}$);
    - **Blanket extraction outer loop (515)**: Breeding Zone `BZ` (501, $\tau_1 = 24\text{ h}$) and `TES` (502, $\tau_2 = 24\text{ h}$, $\eta_2 = 0.95$) feeding `ISS`, with $1\%$ permeation split to the heat exchanger;
    - **Coolant purification outer loop (516)**: First Wall `FW` (503), Divertor `DIV` (504), Heat Exchanger `HX` (505), and Coolant Purification `CPS` (506, $\tau_6 = 240\text{ h}$);
    - **Availability modulation (`AvailabilitySwitch`)**: MTBF/MTTR availability factor $\mathrm{AF}$.
- **Mathematical Structure**: Pure linear residence outflows and proportional losses ($L_i = \epsilon_i I_i / \tau_i$, $R_i = 0$) with **zero upstream thresholds ($\mathbf{I}_{\mathrm{th}} = \mathbf{0} \in \mathbb{R}^{10}$)**; the state matrix $\mathbf{A}$ has non-negative off-diagonal entries (a standard **Metzler matrix**).
- **Nominal Continuous Case**: $P_{\mathrm{fus}} = 3000\text{ MW}$ ($\dot N_0^- \approx 19.125\text{ g/h}$), $f_b = 0.015$, $\eta_f = 0.25$ ($\eta_f f_b = 0.00375$, $Q_0 = 5100\text{ g/h}$), reserve threshold $I_r = 30600\text{ g}$ ($t_r = 24\text{ h}$, $q = 0.25$), doubling horizon $t_d = 43830\text{ h}$ (5 yr), and decay constant $\lambda_T = 6.422 \times 10^{-6}\text{ h}^{-1}$.
- **Continuous Closed-Loop Mass Balance**: Top-level integral states continuously audit plant-wide conservation residual:

$$R_{\mathrm{plant}}(t) = \left| I_{\mathrm{plant}}(t) - \left( I_S^0 + Q_{\mathrm{breed}}(t) - Q_{\mathrm{burn}}(t) - Q_{\mathrm{decay}}(t) - Q_{\mathrm{loss}}(t) \right) \right|$$

---

### 2.2 CFEDR Engineering Benchmark (Jin2026_CFEDR)

Targeting engineering DEMO-class transient assessment and self-sufficiency boundaries, TRICYS implements the **CFEDR 19-node staged-threshold dynamic model** following *Jin et al., Fusion Eng. Des. 228 (2026) 115766* (DOI: `10.1016/j.fusengdes.2026.115766`).

![CFEDR 19-Node Process Topology and Staged Holdup Thresholds](../assets/images/cfedr_19node_topology.jpg)

- **19-Node Topology & Staged Thresholds ($N=18$ Dynamic States)**:
    - Extends the 18 classical subsystems with a dedicated purge-gas loop **`TES_gas`** (node 619, $\tau = 21.6\text{ h}$); `FS` (601) is algebraic (drawing $(1+\epsilon_{\mathrm{FS}})Q$ from `SDS`), while `Plasma` (615, $\tau = 1/720\text{ h}$) remains dynamic, leaving 17 dynamic upstream states alongside `SDS` (612).
    - **Direct Internal Recycling (DIR)**: **85%** of effective `TEP` (603) outflow bypasses directly to `SDS` (612), routing only **15%** to `I-ISS` (611) and slashing inner-loop inventory.
    - **Staged Minimum Operating Thresholds**: Eight upstream components carry non-zero startup/adsorption thresholds ($\sum_{i=1}^{17} I_{\mathrm{th},i} = 1390\text{ g}$, infinity norm $h_{\max} = 640\text{ g}$; when `FS` threshold `32.5 g` is explicitly included in [JIN2026.mo](../benchmarks/jin_2026_cfedr.md), plant-wide threshold sum totals `1422.5 g`):

| Node ID & Instance | Process Unit | Residence Time $\tau_i$ ($\text{h}$) | Threshold $I_{\mathrm{th},i}$ ($\text{g}$) | Key Coupling / Loss Notes |
| :--- | :--- | ---: | ---: | :--- |
| `602 ps` | Pumping System (`PS`) | 0.17 | **640** | Largest plant threshold; dominates cold-start vacuum holdup |
| `611 i_iss` | Inner ISS (`I-ISS`) | 6.00 | **300** | Processes 15% `TEP` split via cryogenic distillation |
| `609 cps_pfc` | PFC Coolant Purification (`CPS_PFC`) | 48.00 | **200** | Collects FW & DIV cooling loops (`607`/`608`) |
| `610 tes` | Tritium Extraction (`TES`) | 12.00 | **200** | Coupled with `BZ` and purge-gas `TES_gas` |
| `613 o_iss` | Outer ISS (`O-ISS`) | 6.00 | **20** | Processes `CPS_PFC`, `CPS_BZ`, `TES`, and `WDS` streams |
| `604 fw` / `605 div` | First Wall (`FW`) / Divertor (`DIV`) | 0.28 | **10** / **10** | Wall retention and thermal permeation into coolant |
| `614 wds` | Water Detritiation (`WDS`) | 48.00 | **10** | Receives building leakage recovered by `VDS` (618) |

- **Nominal Pulsed Case**: $1500\text{ MW}$, $\mathrm{DF} = 0.90$ pulsed operation ($1.5\text{ h}$ burn, $1/6\text{ h}$ dwell, period $5/3\text{ h} = 6000\text{ s}$, $f_b = 0.05$, $\eta_f = 0.50$), yielding $\dot N_0^- = 9.59025\text{ g/h}$, $Q_0 \approx 383.6\text{ g/h}$, and reserve threshold $I_r \approx 2302\text{ g}$.

---

### 2.3 ARC Liquid-FLiBe & Membrane Benchmark (Meschini2023_ARC)

In sharp physical contrast to solid-blanket DEMO plants, [`tricys_benchmarks/reference_paper_benchmarks/meschini2023_arc`](../benchmarks/meschini_2023_arc.md) (`Meschini2023.mo`) implements the **11-compartment compact high-field ARC liquid-FLiBe fuel cycle** strictly following *Meschini et al., Nucl. Fusion 63 (2023) 126005* (DOI: `10.1088/1741-4326/acf3fc`).

![ARC 11-Compartment Liquid-FLiBe & Membrane Fuel Cycle Topology](../assets/images/arc_11node_topology.png)

- **Three Coupled Loops ($N=11$ Dynamic States + Algebraic Plasma/Pulse Driver)**:
    - **Inner fuel cycle with 50% DIR**: `Storage` (10) fuels the algebraic `Plasma` node directly at $q_{\mathrm{fuel}} = q_{\mathrm{burn}} / \mathrm{TBE}$; exhaust enters the `Vacuum Pump` (7, $\tau_7 = 600\text{ s}$), where **50%** (`f_DIR = 0.50`) bypasses directly back to `Storage` (skipping both `FCU` and `ISS`), while the remaining **50%** routes through `FCU` (8, $\tau_8 = 585\text{ s}$) into `ISS` (9, $\tau_9 = 22815\text{ s} \approx 6.34\text{ h}$); `ISS` returns 90% to `Storage` and exchanges 10% with the Detritiation System `DS` (6, $\tau_6 = 3600\text{ s} = 1.0\text{ h}$);
    - **Liquid-FLiBe blanket & membrane extraction loop**: Liquid FLiBe Breeding Zone `BZ` (1, $\tau_1 = 4500\text{ s} = 1.25\text{ h}$—nearly 20× shorter than DEMO's `24 h`) feeds `TES` (2, $\tau_2 = 24\text{ h}$, extraction efficiency $\eta_2 = 0.70$); the extracted `70%` stream passes through the 11th compartment—the **Tritium Separation Membrane (`11 TSM`, vacuum permeator, $\tau_{11} = 100\text{ s}$)**—and returns **100% directly to `Storage`**, bypassing the slower `ISS`;
    - **Liquid-FLiBe coolant & heat-exchanger loop**: Because molten FLiBe acts as both breeder and primary coolant in ARC, the unextracted `30%` stream leaving `TES` passes through the Heat Exchanger `HX` (5, $\tau_5 = 1000\text{ s}$) and splits (`33% / 33% / 33.99%`) back to `BZ`, First Wall `FW` (3, $\tau_3 = 1000\text{ s}$), and Divertor `DIV` (4, $\tau_4 = 1000\text{ s}$); `FW` and `DIV` (also receiving $10^{-4} q_{\mathrm{fuel}}$ implantation) merge straight back into `BZ`, while $f_{\mathrm{HX,DS}} = 10^{-4}$ bleeds via permeation to `DS`.
- **11-Compartment Reference Parameters (`Meschini2023.Baseline`)**:

| Compartment ID & Instance | Process Unit | Residence Time $\tau_i$ | Non-Radioactive Loss $\epsilon_i$ | Key Routing & Physical Role |
| :--- | :--- | ---: | ---: | :--- |
| `1 comp1_BZ` | Liquid FLiBe Breeding Zone (`BZ`) | `4500 s` (`1.25 h`) | $10^{-4}$ | Receives breeding, `FW`/`DIV` returns, and 33% `HX` flow; steady holdup `~4.66 g` |
| `2 comp2_TES` | Tritium Extraction System (`TES`) | `86400 s` (`24 h`) | $10^{-4}$ | Extracts $\eta_2 = 70\%$ to `TSM`; remaining `30%` passes to `HX` |
| `3 comp3_FW` / `4 comp4_DIV` | First Wall (`FW`) / Divertor (`DIV`) | `1000 s` (`0.28 h`) | `0` | Receive $10^{-4}$ plasma implantation & `HX` splits (`33%` / `33.99%`); return to `BZ` |
| `5 comp5_HX` | Heat Exchanger (`HX`) | `1000 s` (`0.28 h`) | $10^{-4}$ | Distributes FLiBe coolant to `BZ`/`FW`/`DIV`; $10^{-4}$ permeation bleed to `DS` |
| `6 comp6_DS` | Detritiation System (`DS`) | `3600 s` (`1.0 h`) | $10^{-4}$ | Processes 10% `ISS` recycle and $10^{-4}$ `HX` bleed; 100% return to `ISS` |
| `7 comp7_Vacuum` | Vacuum Pump (`VP`) | `600 s` (`0.17 h`) | $10^{-4}$ | 50% `DIR` direct bypass to `Storage`; 50% to `FCU` |
| `8 comp8_FCU` | Fuel Clean-Up (`FCU`) | `585 s` (`0.16 h`) | $10^{-4}$ | Purifies non-bypassed exhaust and routes 100% to `ISS` |
| `9 comp9_ISS` | Isotope Separation System (`ISS`) | `22815 s` (`6.34 h`) | $10^{-4}$ | Dominant upstream holdup (`~333.1 g` steady); 90% to `Storage`, 10% to `DS` |
| `10 comp10_Storage` | Storage & Management (`Storage`) | — (accumulator) | `0` | Startup charge $I_{10}(0) = 1140\text{ g}$; collects `ISS`, `DIR`, and `TSM` returns |
| `11 comp11_TSM` | Tritium Separation Membrane (`TSM`) | `100 s` (`0.028 h`) | $10^{-4}$ | Vacuum permeator routing 70% `TES` extraction directly to `Storage` |

- **Mathematical Structure & Hybrid Pulsed-to-Continuous Case**:
    - **Threshold-Free Linear System**: All 11 compartments carry `0 g` thresholds ($h_{\max} = 0$), enabling direct cross-checks between Track 1 analytical and Track 2 nested solvers; uniform radioactive decay $\lambda_T = 6.418 \times 10^{-6}\ \text{h}^{-1}$ and online mass-conservation residuals are tracked continuously.
    - **Nominal Parameters & Intra-Pulse Sawtooth**: Nominal burn rate $\dot N_0^- = 3.2364\ \text{g/h}$ (`8.99e-7 kg/s`), composite burn efficiency $\mathrm{TBE} = f_b \eta_f = 0.025$ (peak fueling demand $Q_0 = 129.46\ \text{g/h}$), $\mathrm{TBR} = 1.067$, and $\mathrm{AF} = 0.75$. The first 20 days (`0–480 h`) resolve 960 exact pulses ($T_{\mathrm{pulse}} = 0.5\ \text{h} = 1800\ \text{s}$, duty `0.75`)—capturing pronounced intra-pulse blanket sawtooth swings driven by the short $\tau_1 = 1.25\ \text{h}$ residence time (see [FOC Pulse Scheduling & Global Sensitivity](foc_and_sensitivity.md))—before switching to continuous equivalent $\mathrm{AF} = 0.75$ through Year 3 (`442.72 g` startup deficit, `4.39 d` turning point, `1.411 yr` doubling time).

### Cross-Reactor Topology Summary

| Reference Reactor | Blanket & Topology | Threshold Regime | Dominant Physical Characteristic | Recommended Inverse Track |
| :--- | :--- | :---: | :--- | :---: |
| **DEMO (Abdou 2021)** | Solid/generic 12-unit (`3 GW`) | Threshold-free ($h_{\max} = 0$) | Long `BZ/TES (24 h)`, `CPS (240 h)` holdups; Metzler linear system | **Track 1** (Dual-basis direct) |
| **CFEDR (Jin 2026)** | 19-node pulsed + 85% DIR (`1.5 GW`) | Staged thresholds ($h_{\max} = 640\text{ g}$) | Cascading fill-before-outflow lag + high-frequency pulse events | **Track 2** (Nested bisection + secant) |
| **ARC (Meschini 2023)** | Liquid FLiBe + TSM + 50% DIR (11-unit) | Threshold-free ($h_{\max} = 0$) | Short liquid-blanket holdup (`1.25 h`) + TSM bypass + hybrid pulsing | **Track 1 / Track 2** cross-check |

---

## 3. Scope & Limitations

1. **Lumped-Volume & Instantaneous-Mixing Assumption**: Each compartment uses an effective mean residence time $\tau_i$ assuming well-mixed inventories; **internal spatial gradients, deep material trapping, and multi-phase distillation hydraulics are not resolved in pure 0D** (use [Multi-Scale Co-Simulation](cosim/index.md) with FESTIM / DWSIM / `h2iso` when component fidelity matters).
2. **Isotope & Chemical Speciation Simplification**: Pure 0D atomic-stream models track elemental tritium mass conservation without resolving $\text{H}_2/\text{HD}/\text{HT}/\text{D}_2/\text{DT}/\text{T}_2$ molecular equilibria or isotope-dependent diffusion kinetics (full 6-species molecular chemistry requires [`parameter_injection` (`h2iso`)](cosim_parameter_injection.md) or [`offline_table` (DWSIM)](cosim_offline_table.md); see [Units & Isotope Nomenclature](../reference/units_and_nomenclature.md)).
3. **Irradiation Defect Evolution & Stochastic Outages**: Current 0D baselines assume deterministic operating schedules (periodic pulses or `.foc`) and constant component efficiencies rather than fluence-evolving trap densities or Monte Carlo stochastic equipment failures.
