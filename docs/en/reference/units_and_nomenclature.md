# Units, Physical Constants & Isotope Nomenclature

To eliminate dimensional and symbolic ambiguity across multi-institution studies and multi-scale coupling workflows, all TRICYS V2.0 documentation, schemas, and V&V benchmarks enforce the following unit and nomenclature standards.

---

## 1. Unit Governance & Reference Conversions

### 1.1 Platform Time-Base Contract (`scenario.time_base`)

| Layer | Mandatory Unit | Governance Rule |
| :--- | :---: | :--- |
| **User Configuration (Schema 2.0 YAML)** | **`h`** (hours) | `startTime`, `stopTime`, and `stepSize` are always entered in hours |
| **Solver & HDF5 Storage Layer** | **`s`** (SI seconds) | `time_base: "second"` auto-scales inputs `× 3600` for OMC; legacy hour models use `time_base: "hour"` (1:1) |
| **Analytical Dual-Basis Engine (`dual_basis.py`)** | **`h` / `1/h`** | Analytical time grid uses hours; `lambda_decay` is strictly in `1/h` |

### 1.2 Fusion-Specific Dimensions & Physical Constants

| Quantity | Symbol | Standard Value / Exact Conversion | Scope & Notes |
| :--- | :---: | :--- | :--- |
| **Time Scales** | $\text{s},\ \text{h},\ \text{d},\ \text{yr},\ \text{FPY}$ | $1\ \text{h} = 3600\ \text{s}$; $1\ \text{d} = 24\ \text{h} = 86400\ \text{s}$; $1\ \text{yr} = 365.25\ \text{d} = 8766\ \text{h}$; $\text{FPY} = \text{AF}\cdot\text{DF}\cdot\text{calendar yr}$ | Never conflate calendar years with Full-Power Years (FPY) |
| **Tritium Molar Mass** | $M_{\text{T}},\ M_{\text{T}_2}$ | $M_{\text{T}} = 3.016049\ \text{g/mol}$; $M_{\text{T}_2} = 6.032098\ \text{g/mol}$ | `1 mol T₂-eq = 6.0321 g(T)` |
| **Half-Life & Decay Constant** | $T_{1/2},\ \lambda_{\text{T}}$ | $T_{1/2} = 12.32\ \text{yr}$; $\lambda_{\text{T}} = 1.7828 \times 10^{-9}\ \text{s}^{-1} = 6.4179 \times 10^{-6}\ \text{h}^{-1}$ | Note: Abdou (2021) uses $6.422 \times 10^{-6}\ \text{h}^{-1}$ |
| **Specific Activity** | $a_{\text{T}}$ | $1\ \text{g(T)} = 9.619 \times 10^{3}\ \text{Ci} = 3.559 \times 10^{14}\ \text{Bq}$ | Used for radiological safety limits & release audits |
| **Fusion Burn Rate** | $\dot{N}_0^-$ | $\approx 55.8\ \text{kg/(GW}\cdot\text{FPY)} \approx 6.37\ \text{g/(GW}\cdot\text{h)}$ (at $17.58\ \text{MeV/reaction}$) | Benchmark models specify exact nominal $\dot{N}_0^-$ per reactor power |

---

## 2. Multi-Isotope & Chemical Species Naming Contract

When bridging 0D plant models, cryogenic distillation (`h2iso` / DWSIM), and component FEM (`FESTIM` / `TMAP8`), species representations are explicitly distinguished:

| Species Class | Standard Notation | Typical Subsystems & Solvers | Elemental Mass-Balance Bridge |
| :--- | :--- | :--- | :--- |
| **Atomic Streams (3D / 5D)** | `I[1]` = $\text{T}$; extended vector $\text{T, D, H, He, Imp}$ | 0D plant Modelica models (`example_model.Cycle`, `CFEDR.Cycle`) | Mass in `g`; rates in `g/s` (second-base) or `g/h` (hour-base) |
| **Diatomic Molecular Streams (6D)** | $\text{H}_2,\ \text{HD},\ \text{HT},\ \text{D}_2,\ \text{DT},\ \text{T}_2$ | Cryogenic distillation (`h2iso`, DWSIM 9.0.5, `Generic_ISS_Adapters`) | Elemental closure: $n_{\text{T}} = 2 n_{\text{T}_2} + n_{\text{DT}} + n_{\text{HT}}$ (`mol T₂-eq × M_{T2}` $\to$ `g`) |
| **Water / Oxide Forms** | $\text{H}_2\text{O},\ \text{HTO},\ \text{DTO},\ \text{T}_2\text{O}$ | Water Detritiation (WDS), Coolant Purification (CPS), Vent Detritiation (VDS) | Converted to elemental tritium mass `g(T)` in plant-wide audits |
| **Solid Mobile & Trapped States** | $C_{\text{mobile}},\ C_{\text{trapped},k}$ ($\text{at/m}^3$ or $N_W$-normalized `at.fr.`) | Plasma-facing components (FESTIM 2.0, TMAP8) | Mapped via surface area $A$ ($\text{m}^2$) and $N_W M_{\text{T}}/N_A$ to `g(T)` and `g(T)/s` |

---

## 3. System Topology & Stream Visualization Convention

Plant flow diagrams follow a consistent four-stream visual grammar mapping node indices to governing-equation subscripts $i$:

```mermaid
flowchart LR
    SDS["SDS Storage & Delivery (I_N)"] ==>|"Main D-T Fuel Loop"| Plasma["Core & Exhaust (Plasma/PS/TEP)"]
    Plasma ==>|"Direct Internal Recycling (DIR) / ISS"| SDS
    BZ["Breeding Blanket & TES (BZ/TES)"] ==>|"Bred Tritium Return"| SDS
    Plasma -.->|"Permeation & Wall Retention"| PFC["FW / DIV / Coolant Purif. (CPS)"]
    PFC -.->|"Tritiated Waste (HTO → WDS/VDS)"| WDS["Water / Vent Detritiation"]
    WDS -.->|"Recovered Return"| SDS
    BZ x--x|"β-Decay (-λ I_i) & Process Loss"| Sink(["Decay & Loss Sinks"])

    style SDS fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Plasma fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style BZ fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style PFC fill:#fff8e1,stroke:#f57f17,stroke-width:2px
    style WDS fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    style Sink fill:#f5f5f5,stroke:#616161,stroke-dasharray: 5 5
```

- **Bold Solid Arrows (`==>`)**: Primary fuel & breeding return streams (inner loop + outer breeding/TES loop);
- **Dashed Arrows (`-.->`)**: Permeation leakage and tritiated water/exhaust detritiation branches (`FW/DIV → CPS`, `VDS → WDS`);
- **Crossed Dashed Arrows (`x--x`)**: Radioactive $\beta$-decay sinks ($-\lambda_i I_i$) and unrecoverable process losses $L_i$.
