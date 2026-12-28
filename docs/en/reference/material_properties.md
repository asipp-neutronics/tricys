# Material & Process Property Provenance Reference

In accordance with nuclear-engineering provenance standards, every material transport parameter, cryogenic VLE correlation, and system residence time used in TRICYS V2.0 benchmarks is documented below with four mandatory metadata fields: **Material/System Spec, Valid Temperature/Regime, Uncertainty/Calibration Notes, and Primary Reference DOI**.

---

## 1. Plasma-Facing Component (PFC) Transport & Trapping Parameters

Used in Layer 3 Topic 2 (ITER divertor monoblock `W / Cu / CuCrZr`, `FESTIM 2.0 / TMAP8`). Shared atomic density normalization $N_W = 6.338 \times 10^{28}\ \text{m}^{-3}$, trapping rate $\alpha_t = 2.75 \times 10^{11}\ \text{s}^{-1}$ ($E_t = 0$), and detrapping prefactor $\alpha_r = 8.40 \times 10^{12}\ \text{s}^{-1}$:

| Material & Layer | Diffusivity $D_0$ [$\text{m}^2/\text{s}$], $E_D$ [eV] | Sievert Solubility $K_S$ [$N_W$-norm. $\text{Pa}^{-0.5}$] | Trap Density $C_{t0}$ [at.fr.] & $E_p$ [eV] | Valid Range | Uncertainty / Audit Notes | Primary Reference |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Tungsten Armour (`W`, `5.5 mm`)** | $2.40\times 10^{-7},\ 0.39$ | $2.95\times 10^{-5}e^{-1.04/k_BT} + 4.95\times 10^{-8}e^{-0.57/k_BT}$ | $1.0\times 10^{-4},\ 0.85\ \text{eV}$ | `300–1450 K` | Strictly follows Table 2 (`0.85 eV`; INL default script uses `1.00 eV`) | `10.1016/j.fusengdes.2024.114438` |
| **Copper Interlayer (`Cu`, `1.0 mm`)** | $6.60\times 10^{-7},\ 0.39$ | $4.95\times 10^{-5}e^{-0.57/k_BT}$ | $5.0\times 10^{-5},\ 0.50\ \text{eV}$ | `300–900 K` | Paper Table 3 swapped Cu $c_p(T)$ and $k_T(T)$ columns; corrected per official INL base input | Same as above |
| **CuCrZr Pipe (`1.5 mm`)** | $3.90\times 10^{-7},\ 0.42$ | $6.75\times 10^{-6}e^{-0.39/k_BT}$ | $5.0\times 10^{-5},\ 0.83\ \text{eV}$ | `300–750 K` | Strictly follows Table 2 (`0.83 eV`; INL default uses `0.50 eV`) | Same as above |

---

## 2. Cryogenic Distillation VLE & Catalytic Equilibrium Parameters

Used in Layer 3 Topic 1 (Wang 2022 · `h2iso`) and Topic 3 (Zhang 2026 · DWSIM 9.0.5):

| Property / System | Formulation & Values | Valid Regime | Uncertainty & Disclosure | Primary Reference DOI |
| :--- | :--- | :---: | :--- | :--- |
| **6-Species Vapor Pressure $P_{\text{sat}}(T)$** | $\ln(P/\text{Pa}) = A - B/T + C\ln(T)$ (at `24.0 K`: $\text{H}_2$ `260.1 kPa` $\to$ $\text{T}_2$ `74.0 kPa`) | `20–25 K`, `90–100 kPa` | Souers vs. Wang Table 4 agrees within `-1.60%` to `+2.71%` | `10.1016/j.fusengdes.2022.113078` |
| **Catalytic Equilibrium $K_{\text{eq}}(298\ \text{K})$** | `H2+D2⇌2HD`: **`3.2001`**; `H2+T2⇌2HT`: **`2.5692`**; `D2+T2⇌2DT`: **`3.8219`** | `298.15 K` equilibrators | Derived from Table 3 $\Delta G$ (corrects default `h2iso` `K_HT=3.9806`) | `10.1016/j.fusengdes.2022.113078` |
| **Peng–Robinson Acentric Factors $\omega$** | Calibrated regime: `H2=-0.220, HD=-0.180, D2=-0.185, HT=-0.060, DT=-0.130, T2=-0.125` | `20–26 K`, `100–130 kPa` | **Explicitly disclosed as literature-anchored calibration**; physical Souers $\omega$ sensitivity reported in Topic 3 | `10.1016/j.ijhydene.2026.157600` |
| **Packing & Reboiler Holdup Geometry** | Vapor void $1 - \varepsilon(1+\varepsilon_j) = 0.78$; consistent liquid factor $V\varepsilon\varepsilon_j = 0.02V$; $V_1 = 10^{-3}\ \text{m}^3$ | Cryogenic packed columns | Empirical holdup correlations introduce `~10%–15%` uncertainty (Wang §6) | `10.1016/j.fusengdes.2022.113078` |

---

## 3. Plant-Wide 0D Benchmark Subsystem Reference Parameters

| Reference Plant | Architecture | Nominal Burn $\dot{N}_0^-$ | Key Residence Times $\tau_i$ | Minimum Holdup $I_{\text{th}}$ | Primary Reference DOI |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **DEMO (Abdou 2021)** | 12-compartment threshold-free ($3\ \text{GW}$) | `19.125 g/h` | `BZ: 24 h`, `TES: 24 h`, `ISS: 3.5 h`, `CPS: 240 h` | All **`0 g`** (linear) | `10.1088/1741-4326/abbf35` |
| **ARC (Meschini 2023)** | 11-compartment liquid FLiBe + TSM + 50% DIR | `3.2364 g/h` | `BZ (FLiBe): 1.25 h`, `TSM: 100 s`, `DS: 1.0 h` | All **`0 g`** | `10.1088/1741-4326/acf3fc` |
| **CFEDR (Jin 2026)** | 18-node pulsed + 85% DIR + staged thresholds ($1.5\ \text{GW}$) | `9.59025 g/h` | `PS: 0.17 h`, `I-ISS: 6 h`, `TES: 12 h`, `CPS_PFC: 48 h` | Plant total **`1422.5 g`** (`PS: 640`, `I-ISS: 300`, `TES: 200`, `CPS_PFC: 200`, `FS: 32.5`, etc.) | `10.1016/j.fusengdes.2026.115766` |

---

## 4. Extended Fusion Material Reference Index (For Custom Models & Co-Simulation)

The table below compiles **literature-verified reference properties** for key structural, multiplier, breeder, and getter-bed materials (not hardcoded into default 0D examples; provided as traceable starting points for custom FESTIM / TMAP8 or Modelica submodels):

| Material & Role | Transport / Thermodynamic Parameters (Published Basis) | Valid Temperature Range | Uncertainty & Engineering Notes | Primary Reference DOI |
| :--- | :--- | :---: | :--- | :--- |
| **EUROFER'97** (RAFM structural steel) | $D_0 = 4.57 \times 10^{-7}\ \text{m}^2/\text{s},\; E_D = 22.3\ \text{kJ/mol}$;<br>$K_{S0} = 2.25 \times 10^{-2}\ \text{mol}\cdot\text{m}^{-3}\cdot\text{Pa}^{-1/2},\; E_S = 15.1\ \text{kJ/mol}$ | `376–724 K` (`103–451 °C`) | Low-temperature transport is trap-dominated; pair with trap parameters for effective diffusivity | `10.1016/j.jnucmat.2007.03.114` |
| **High-Purity Beryllium (Be)** (neutron multiplier, 99.8% / 99%) | 99.8% grade: $D_0 = 6.7 \times 10^{-9}\ \text{m}^2/\text{s},\; E_D = 28.4\ \text{kJ/mol}$;<br>99% grade: $D_0 = 8.0 \times 10^{-9}\ \text{m}^2/\text{s},\; E_D = 35.1\ \text{kJ/mol}$ | `573–884 K` (gas permeation) | Surface BeO films dominate raw permeation; bulk diffusivity extracted via multilayer permeation theory | `10.1016/0022-3115(90)90274-Q` |
| **Liquid Eutectic Pb–17Li** (liquid metal breeder) | Sieverts solubility & Arrhenius diffusivity correlations (Reiter dataset widely used as conservative lower solubility bound) | `508–700 K` | Published solubility datasets (Reiter vs. Aiello / Fukada) span wide dispersion; apply sensitivity envelopes in blanket designs | `10.1016/0920-3796(91)90003-9` |
| **Molten FLiBe ($2\text{LiF–BeF}_2$)** (molten-salt breeder) | $P_{\text{T}_2}^{1/2}$ permeation scaling with endothermic solubility trend; ARC system-level $\tau_1 = 4500\ \text{s}$ | `773–973 K` (`500–700 °C`) | Redox potential (TF vs. $\text{T}_2$ speciation) strongly governs effective solubility and wall corrosion | `10.1016/j.fusengdes.2008.05.016`<br>`10.1088/1741-4326/acf3fc` |
| **Zirconium-Cobalt (ZrCo)** (reversible getter-bed storage) | Reversible low-temperature absorption and mid-temperature desorption PCI plateaus for SDS beds | Typical desorption `573–673 K` | Prolonged cycling above ~`673 K` risks thermal disproportionation ($\text{ZrCoH}_x \to \text{ZrH}_2 + \text{ZrCo}_2$); enforce upper temperature limits | `10.1016/0920-3796(89)90077-X`<br>`10.1016/S0920-3796(00)00186-1` |

!!! note "Mandatory Provenance Standard"
    Whenever introducing additional material correlations into custom `online_step` processors or Modelica submodels, record all four provenance fields (grade, valid temperature range, uncertainty notes, and primary DOI) alongside the model.
