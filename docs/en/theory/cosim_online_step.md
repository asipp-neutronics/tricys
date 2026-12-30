# Online Step Co-Simulation (`online_step`)

`online_step` targets **tightly coupled bidirectional transient feedback** between plant-wide fuel inventories and spatially resolved component transport fields (exemplified by [Example 09](../guides/example_09.md) and [Layer 3 Topic 2: Shimada 2024 Divertor](../benchmarks/cosim_divertor_shimada2024.md), coupling **FESTIM 2.0 / DOLFINx** in lock-step over 48 h / 960 macro-steps). For cross-paradigm selection, return to the [Multi-Scale Co-Simulation Overview](cosim/index.md).

---

## 1. OMSimulator / SSP / FMI Macro-Step Closed Loop

`OnlineStepEngine` and `OnlineCosimulationRunner` drive compiled plant FMUs directly via FMI 2.0 and SSP (System Structure and Parameterization) with **zero `.mo` source edits** (`substitute_model` forbidden). Each macro communication step $\Delta t_{\mathrm{slow}}$ closes a full bidirectional feedback and auditing loop:

```mermaid
sequenceDiagram
    participant Runner as OnlineCosimulationRunner
    participant OMS as OMSimulator (SSP / FMU)
    participant Wrap as 3 Resilience Wrappers (processor_wrappers.py)
    participant FEM as External Processor (FESTIM 2.0 / TMAP8)
    participant Aud as OnlineGlobalAuditor
    Runner->>Aud: initialize() inspect FMU/SSP XML & validate baseline
    loop Every macro communication step Δt_slow
        OMS-->>Runner: Read boundary inlet flux UnifiedStateVector
        Runner->>Wrap: process(request_vector)
        Wrap->>FEM: Multi-rate sub-stepping (FOH + m micro-steps + remainder)
        FEM-->>Wrap: Return re-emission/permeation flux & wall inventory
        Wrap-->>OMS: Write compensated outlet flux & call OMS doStep
        Runner->>Aud: execute_audit_step() trapezoidal + cumulative mass closure
    end
```

### Stateful Processor Contract (`AbstractTrackProcessor`)
External component codes integrate without intrusive source coupling by subclassing `AbstractTrackProcessor` (`tricys/online_cosim/processor_base.py`) and implementing four methods:

- `initialize(TrackProcessorContext)`: Load meshes, material parameters, and initial fields;
- `process(UnifiedStateVector) -> TrackResult`: Advance internal component state across the requested interval and return outlet fluxes plus current holdup;
- `get_mass_inventory()`: Report exact internal component tritium inventory (`g`) to `OnlineGlobalAuditor`;
- `finalize()`: Cleanly release FEM state and flush field diagnostics.

---

## 2. Three Online Engineering Resilience Wrappers (`tricys/online_cosim/processor_wrappers.py`)

To guard long-horizon multi-scale runs against **timescale mismatch, subtle black-box mass drift, and external nonlinear solver crashes**, `processor_wrappers.py` (701 lines) provides a composable decorator stack:

1. **`RuntimeTimeScaleCoordinatorWrapper` (Bidirectional Multi-Rate Coordinator)**:
   - **Slow plant, fast component ($\Delta t_{\mathrm{slow}} > \Delta t_{\mathrm{comp}}$)**: Applies **First-Order Hold (FOH)** linear interpolation across $m = \lfloor \Delta t_{\mathrm{slow}} / \Delta t_{\mathrm{comp}} \rfloor$ micro-steps, appends an exact **`remainder_h` sub-step** whenever non-divisible to eliminate time rounding gaps, and returns time-weighted ZOH averages;
   - **Fast plant, slow component ($\Delta t_{\mathrm{slow}} < \Delta t_{\mathrm{comp}}$)**: Strictly integrates inlet mass fluxes across $m$ fast plant steps, triggering one slow-component solve on completion with smooth FOH feedback.
2. **`LocalMassCompensatorWrapper` (Deadband Leaky-Bucket Mass Compensator)**:
   - Intercepts whitelisted inlet/outlet mass streams alongside internal decay and release terms, applying a **Leaky Bucket** compensator with deadband (`deadband_g`) and relaxation constant (`relaxation_time_h`) to remove minor numerical drift without ringing; automatically bypasses when FMU failover activates.
3. **`ShadowFMUFallbackWrapper` (Hot-Standby Shadow FMU & Bumpless Failover)**:
   - Co-advances an equivalent **shadow FMU** via `fmpy` in the background, enforcing **Force State Sync** after every healthy step to overwrite shadow inventory with the high-fidelity solver's true state; if the external PDE solver diverges under an extreme transient, control transfers bumplessly to the shadow FMU so multi-day plant runs complete cleanly.

---

## 3. Representative Physics Engine: FESTIM 2.0 / TMAP8 Divertor Heat–Tritium PDEs

In [Layer 3 Topic 2 (Shimada 2024 ITER 3-layer monoblock: 5.5 mm W / 1.0 mm Cu / 1.5 mm CuCrZr)](../benchmarks/cosim_divertor_shimada2024.md), the component solver couples transient heat conduction with **Fickian diffusion and McNabb–Foster multi-trap kinetics**:

$$\frac{\partial C_m}{\partial t} + \sum_k \frac{\partial C_{t,k}}{\partial t} = \nabla \cdot \bigl(D(T)\nabla C_m\bigr) - \lambda_{\mathrm{T}} C_m, \qquad \frac{\partial C_{t,k}}{\partial t} = \alpha_{t,k} C_m (C_{t0,k} - C_{t,k}) - \alpha_{r,k}(T) C_{t,k}$$

- **Boundary Conditions**: Plasma-facing surfaces enforce Neumann implantation flux $-D\nabla C_m \cdot \mathbf{n} = \Phi_{\mathrm{imp}}(t)$ (or Robin recombination $J_{\mathrm{rec}} = K_r C_m^2$); coolant walls apply Dirichlet $C_m = 0$ or convective extraction;
- **Heterogeneous Interface Sievert Continuity**: Across W / Cu / CuCrZr interfaces where solubility $K_S(T)$ jumps by orders of magnitude, solving in chemical potential $\theta = C_{m,1}/K_{S,1}(T) = C_{m,2}/K_{S,2}(T)$ with previous-step temperature snapshots (`T_prev_fn`), owner-subdomain trap assembly, and scaling $K_{\mathrm{scale}}$ eliminates spurious mass creation during pulse cool-down.

---

## 4. Real-Time Global Mass Closure (`OnlineGlobalAuditor`)

After every macro-step, `OnlineGlobalAuditor` (`tricys/plugins/auditor/online.py`) combines **trapezoidal integration of FMU rate bindings** with direct FMU cumulative variables and external processor inventory $M_{\mathrm{proc}}(t)$ to verify plant-wide conservation (`g`):

$$E_{\mathrm{mass}}(t) = \bigl(M_{\mathrm{FMU}}(t) + M_{\mathrm{proc}}(t)\bigr) - \bigl(M_{\mathrm{init}} + Q_{\mathrm{src}}(t) - Q_{\mathrm{leak}}(t) - Q_{\mathrm{burn}}(t) - Q_{\mathrm{decay}}(t)\bigr)$$

For initial-baseline trust gating (`AuditorInitializationError`) and honest `status: "unconfigured"` reporting, see [Mass Auditing & Physics Semantic Ontology](auditing_and_ontology.md).

---

## 5. Scope & Limitations

1. **Explicit Macro-Step Lag**: Lock-step exchange introduces $\mathcal{O}(\Delta t_{\mathrm{slow}})$ coupling error across sharp pulse edges; $\Delta t_{\mathrm{slow}}$ must be verified via timestep convergence and `OnlineGlobalAuditor` residual limits.
2. **Shadow FMU Failover Fidelity**: `ShadowFMUFallbackWrapper` preserves simulation continuity during solver crashes, but post-failover intervals revert to reduced-order 0D dynamics and are explicitly flagged in audit logs.
3. **3D Mesh Compute Scaling**: Dense 3D FEM meshes scale steeply with DOFs; multi-day plant campaigns should pair representative 1D/2D cross-sections with `RuntimeTimeScaleCoordinatorWrapper`.

> **Next Steps**: Follow [Example 09: Online Step (FESTIM)](../guides/example_09.md) or review the 1D/2D dual-code benchmark in [Layer 3 Topic 2: Shimada 2024 Divertor](../benchmarks/cosim_divertor_shimada2024.md).
