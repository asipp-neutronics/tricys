# Offline Table Co-Simulation (`offline_table`)

`offline_table` targets external chemical-process or surrogate subsystems that exhibit **weak transient feedback on the plant loop or can be represented via high-fidelity batch/response-surface tables** (exemplified by [Example 08](../guides/example_08.md) and [Layer 3 Topic 3: Zhang 2026 I-ISS](../benchmarks/cosim_dwsim_zhang2026.md), replacing `I_ISS` with native **DWSIM 9.0.5**). For cross-paradigm selection, return to the [Multi-Scale Co-Simulation Overview](cosim/index.md).

---

## 1. Two-Stage Run–Process–Rerun Sequence

`OfflineTableEngine` (`tricys/simulation/engines/offline_table.py`) decouples external phase-equilibrium solves from variable-step DASSL plant integration across three deterministic stages:

```mermaid
sequenceDiagram
    participant Engine as OfflineTableEngine
    participant OMC as OpenModelica (Plant)
    participant Handler as External Solver (DWSIM 9.0.5 / Surrogate)
    participant Gen as interceptor.py
    Engine->>OMC: Stage 1: Execute baseline plant simulation
    OMC-->>Engine: Export target subsystem inlet stream CSV
    Engine->>Handler: Stage 2: Batch-solve outlet response & holdup (Fail-Fast)
    Handler-->>Engine: Write standardized time-outlet response CSV
    Engine->>Gen: Stage 3: Introspect ports & generate <Submodel>_Interceptor (CombiTimeTable)
    Gen-->>OMC: Recompile in isolated workspace & run high-fidelity closed-loop plant
```

---

## 2. Interceptor Generation & Table Governance

### 2.1 Port Introspection & Passthrough (`interceptor.py`)
- **Automated Interceptor Wrapping**: The `interceptor` preprocessing plugin invokes `interceptor.py` to introspect input/output port names, dimensions, and causality on the target submodel (e.g., `i_iss`), generating `<Submodel>_Interceptor` driven internally by Modelica Standard Library `CombiTimeTable` blocks.
- **Monotonic Timestamp Cleaning & Passthrough**: Before writing tables, `OfflineTableEngine` runs `clean_monotonic_time_series` to eliminate duplicate event timestamps emitted by DASSL (guaranteeing strict $t_{k+1} > t_k$ monotonicity), while passing unmapped auxiliary ports straight through unmodified.
- **`substitute_model` Forbidden**: Because `interceptor.py` synthesizes the replacement wrapper automatically, explicitly setting `substitute_model` in Schema 2.0 under `offline_table` is forbidden and rejected at validation time.

### 2.2 Boundary Governance (`bounds_policy`) & Native DWSIM Fail-Fast Contract
- **Explicit Domain Bounds (`bounds_policy`)**: When transient feeds exit the pre-built response-surface domain, silent extrapolation is forbidden. The default `bounds_policy: "error"` aborts explicitly; engineering clamping requires explicit `bounds_policy: "clamp"` and logs every clamped step and excursion magnitude in the audit report.
- **Native DWSIM 9.0.5 Fail-Fast Contract**: Inside the All-in-One container (`.NET 8 + pythonnet`), any failure in stream write, column convergence, or outlet read immediately raises an error—**never silently falling back to empirical proxies or zero-fill**.

---

## 3. Representative Physics Engine: DWSIM 9.0.5 6-Species MESH / EOS Distillation

In [Layer 3 Topic 3 (Zhang 2026 CFEDR 3-column closed-loop I-ISS)](../benchmarks/cosim_dwsim_zhang2026.md), the process engine solves stage-wise **M**aterial, **E**quilibrium, **S**ummation, and **H**eat (MESH) equations across all 6 hydrogen isotopologues ($\mathrm{H}_2, \mathrm{HD}, \mathrm{HT}, \mathrm{D}_2, \mathrm{DT}, \mathrm{T}_2$):

$$y_{i,j} = K_{i,j}(T_j, P_j, \mathbf{x}_j, \mathbf{y}_j)\, x_{i,j}, \qquad K_{i,j} = \frac{\phi_i^L(T_j, P_j, \mathbf{x}_j)}{\phi_i^V(T_j, P_j, \mathbf{y}_j)}$$

- **Non-Ideal Cubic EOS VLE**: Supports both ideal Raoult/Souers baselines and full-mixture **Peng–Robinson / SRK** fugacity ratios $K_i$ capturing cryogenic vapor–liquid non-ideality;
- **Ambient Catalytic Equilibrators (298.15 K)**: Inter-column equilibrators redistribute molecular species via $\mathrm{H}_2 + \mathrm{T}_2 \rightleftharpoons 2\mathrm{HT}$, $\mathrm{D}_2 + \mathrm{T}_2 \rightleftharpoons 2\mathrm{DT}$, and $\mathrm{H}_2 + \mathrm{D}_2 \rightleftharpoons 2\mathrm{HD}$ governed by standard Gibbs free-energy constants $K_{\mathrm{eq}}(T) = \exp(-2\Delta G / RT)$;
- **Packed-Column Hydraulic Holdup**: **Stichlmair** packing correlations sized at 80% flooding quantify realistic liquid/vapor cryogenic holdups, eliminating hundreds of grams of startup-inventory distortion introduced by lumped constant-holdup assumptions.

---

## 4. Scope & Limitations

1. **Weak Bidirectional Feedback Assumption**: Assumes subsystem outlet changes do not strongly reshape its own inlet forcing within the same window; strongly closed-loop dynamic feedback should use [`online_step`](cosim_online_step.md) or outer fixed-point iteration.
2. **Response-Surface Grid Coverage**: Surrogate fidelity depends on sample density (e.g., the 35-node 2D grid in Topic 3) and operating envelope coverage; excursions are governed transparently by `bounds_policy`.
3. **Property Calibration Transparency**: Undisclosed literature acentric factors, reboiler dead volumes, or packing constants are explicitly documented in the [Material Properties Reference](../reference/material_properties.md) and [Topic 3 Benchmark](../benchmarks/cosim_dwsim_zhang2026.md).

> **Next Steps**: Run the workflow in [Example 08: Offline Table (DWSIM)](../guides/example_08.md) or inspect verification data in [Layer 3 Topic 3: Zhang 2026 I-ISS](../benchmarks/cosim_dwsim_zhang2026.md).
