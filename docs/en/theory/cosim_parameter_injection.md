# Parameter Injection Co-Simulation (`parameter_injection`)

`parameter_injection` (engine key `param_inject`) addresses subsystems governed by **stiff nonlinear phase-equilibrium iterations (such as cryogenic distillation MESH equations)** that cannot be co-integrated monolithically with high-frequency pulsed plant DAEs (exemplified by [Example 10](../guides/example_10.md) and [Layer 3 Topic 1: Wang 2022 ISS](../benchmarks/cosim_h2iso_wang2022.md), coupling the open-source **`h2iso`** solver into a 240 h 6-species full-plant simulation). For cross-paradigm selection, return to the [Multi-Scale Co-Simulation Overview](cosim/index.md).

---

## 1. Pre-Solve → Surrogate Swap → `-overrideFile` Injection Sequence

`ParamInjectSimulationEngine` executes a three-stage workflow—rigorous external pre-solve, isolated 0-D dynamic surrogate replacement, and OpenModelica `-overrideFile` injection—converting multi-column MESH physics into an accurate 0-D dynamic surrogate capable of simulating 5,000 h pulsed plant runs in seconds:

```mermaid
sequenceDiagram
    participant Engine as ParamInjectSimulationEngine
    participant Solver as External MESH Solver (h2iso / CasADi)
    participant Rep as submodel_replacer.py
    participant OMC as OpenModelica (-overrideFile)
    Engine->>Solver: Stage 1: Pre-solve via TRICYS_HANDLER_PARAMS
    Solver-->>Engine: Emit override_cycle.txt (SF_top[i], tau_T, strict NaN/Inf guard)
    Engine->>Rep: Stage 2: Validate port causality/dims & swap I_ISS / O_ISS to 0-D adapter
    Rep-->>OMC: Compile in isolated workspace & inject parameters via -overrideFile
    OMC-->>Engine: Stage 3: Execute fast long-horizon plant transient & mass audit
```

---

## 2. Static Topological Swap & Strict Port Validation

### 2.1 Port Compatibility Verification (`submodel_replacer.py`)
Before swapping the original subsystem for a 0-D dynamic surrogate inside an isolated workspace, `submodel_replacer.py` executes `validate_port_and_connection_compatibility`:

- **Causality & Dimension Matching**: Verifies exact `input`/`output` port names, vector dimensions (e.g., 5D atomic vs. 6D molecular streams), and top-level `connect(...)` edges—blocking any mismatch prior to compilation;
- **Zero-Equation Binding for Optional Ports**: Automatically binds zero equations to unconnected optional inputs exposed by the surrogate, eliminating OpenModelica under-determined compilation errors;
- **Numeric Override Guard**: Rejects any `NaN`, `Inf`, or negative residence-time values in `override_cycle.txt` before launching the compiled plant binary.

### 2.2 Unique Mandatory `substitute_model` Rule
Unlike `offline_table` (auto-wrapped by `interceptor.py`) and `online_step` (zero `.mo` edits over FMU/SSP), **`parameter_injection` is the only co-simulation paradigm in TRICYS V2.0 that mandates explicit `substitute_model` and `substitute_file` declarations**. Schema 2.0 enforces this rule upfront so paradigm contracts never overlap ambiguously.

---

## 3. Representative Physics Engine: `h2iso` 6-Species MESH & 5D↔6D Bridging

### 3.1 `h2iso` (CasADi / IPOPT) Multi-Column Cryogenic Distillation
In [Layer 3 Topic 1 (Wang 2022 CFETR 4-column ISS-I & 3-column ISS-O)](../benchmarks/cosim_h2iso_wang2022.md), `h2iso` leverages automatic-differentiation NLP optimization (CasADi / IPOPT) to solve stage-wise MESH equations across all 6 hydrogen isotopologues ($\mathrm{H}_2, \mathrm{HD}, \mathrm{HT}, \mathrm{D}_2, \mathrm{DT}, \mathrm{T}_2$):

- Supports both ideal Raoult/Souers baselines and cubic-EOS / non-CMO stage-enthalpy benchmarks;
- Couples 298.15 K catalytic equilibrators governed by $K_{\mathrm{eq}}(T) = \exp(-2\Delta G / RT)$ between columns to convert $\mathrm{HT}/\mathrm{DT}$ and maximize top detritiation purity;
- Quantifies realistic packed-column liquid/vapor holdups $H_{i,k}$ via Stichlmair correlations, exporting component split ratios `SF_top[i]` and total tritium holdup $H_{\mathrm{T},k}$.

### 3.2 5D Atomic $\leftrightarrow$ 6D Molecular Elemental Conservation Bridge
While plant-wide 0D networks typically track atomic or lumped streams, cryogenic columns separate 6 molecular species. The surrogate adapter bridges 5D $\leftrightarrow$ 6D flows under exact elemental tritium conservation and derives the pure-tritium effective residence time $\tau_{\mathrm{T},k}$ injected into the plant ODE:

$$n_{\mathrm{T}} = 2 n_{\mathrm{T}_2} + n_{\mathrm{DT}} + n_{\mathrm{HT}}, \qquad \tau_{\mathrm{T},k} = \frac{H_{\mathrm{T},k}}{\dot{m}_{\mathrm{T,feed},k}}$$

Injecting `SF_top[i]` and $\tau_{\mathrm{T},k}$ via `-overrideFile` preserves rigorous multi-column holdup and separation fidelity while retaining millisecond-per-pulse DASSL plant throughput.

---

## 4. Scope & Limitations

1. **Constant Split & Residence-Time Assumption per Run**: Injected `SF_top[i]` and $\tau_{\mathrm{T},k}$ remain constant over a single plant transient, fitting pulsed operation around a nominal feed design point; wide feed-composition or flow-rate excursions require switching to [`offline_table`](cosim_offline_table.md) response surfaces or staged re-solves.
2. **Surrogate Internal Dynamics**: The 0-D dynamic adapter reproduces plant-scale holdup lag and steady split ratios rather than internal stage-by-stage thermal wave propagation during column startup.
3. **Cross-Species Unit Consistency**: 5D/6D bridging requires strict molar/mass convention alignment across plant and column solvers (see [Units & Isotope Nomenclature](../reference/units_and_nomenclature.md)).

> **Next Steps**: Run [Example 10: Parameter Injection (h2iso)](../guides/example_10.md) or inspect the 240 h 6-species and non-CMO verification results in [Layer 3 Topic 1: Wang 2022 ISS](../benchmarks/cosim_h2iso_wang2022.md).
