# Mass-Conservation Auditing & Physics Semantic Ontology

In nuclear fusion tritium safety analysis, a simulation that finishes cleanly while silently leaking mass or mis-scaling time by 3600× is far more dangerous than a solver crash. TRICYS V2.0 embeds a **four-layer mass and physics safety defense** spanning model authoring, runtime execution, and post-processing, unified by a **30-concept fusion physics semantic ontology** that decouples plugins from model-specific naming conventions.

```mermaid
flowchart LR
    L1["Layer 1: Static Model Review<br>ModelAuditor (model review)<br>4 Audit Dimensions + Unified Diff"] --> L2["Layer 2: Online Lock-Step Audit<br>OnlineGlobalAuditor<br>FMU/SSP Trapezoidal + Baseline Gate"]
    L2 --> L3["Layer 3: Offline Integral Audit<br>SafetyAuditorPlugin (offline.py)<br>Full-Horizon Closure Check"]
    L3 --> L4["Layer 4: HDF5 Static Alarms<br>static_alarm.py<br>PyTables Threshold Queries"]
    Bus["PhysicsSemanticResolver<br>30-Concept Fusion Tritium Ontology"] -.-> L1 & L3
```

---

## 1. Layer 1: Static Modelica Health Audit & Abdou (1986) Remediation Rules

Before compilation or execution, `ModelAuditor` (`tricys/core/model_auditor.py`, invoked via `tricys model review`) pairs with `ModelicaASTParser` (`tricys/core/introspect.py`) to inspect `.mo` source across **four compliance dimensions** and synthesize standard **Unified Diff** remediation patches (`--patch-output` / `--apply-patch`):

| Audit Dimension | Finding Codes (`Finding.code`) | Severity | Nuclear Engineering Defect Prevented |
| :--- | :--- | :---: | :--- |
| **1. Time-Scale Consistency** | `TIME_SCALE_MISSING`, `TIME_SCALE_OUTER_MISSING`, `HARDCODED_TIME_CONSTANT`, `TIME_SCALE_UNUSED_IN_DERIVATIVE` | `CRITICAL` / `WARNING` | Prevents hardcoded `/3600` or missing `time_scale` causing **3600× time dilation/compression** |
| **2. Conservation Stream Completeness** | `MISSING_DECAY_RATE_STREAM`, `MISSING_LEAK_RATE_STREAM` | `WARNING` | Prevents models with decay/non-radioactive losses from hiding `decay_rate` / `leak_rate` from plant audits |
| **3. State Initial Values** | `MISSING_STATE_START_VALUE` | `WARNING` | Prevents `der(...)` state variables without explicit `(start = ...)` causing initialization singularities |
| **4. Framework Compatibility** | `NO_STORAGE_COMPONENT_FOUND` | `INFO` | Confirms a recognizable storage node (e.g., `sds`/`storage`) exists for startup/doubling metrics |

### Five Abdou (1986) Physical Modeling & Agent Remediation Directives
For complex non-standard models requiring AI Agent remediation, `skills/tricys-agent/references/abdou_1986_mrt_remediation.md` codifies five physical laws grounded in **Abdou et al. (*Fusion Technology* 9, 1986, pp. 250–285)**:

1. **Lumped-Parameter Conservation**: Every dynamic state derivative equals inflows minus outflows, decay, and process losses—never omit decay terms.
2. **Parameterized Time-Scale Normalization**: Divide every `der(x)` by `time_scale` and scale time comparisons by `time_scale`; never hardcode `3600`.
3. **Piecewise Threshold Guard**: Enforce `outflow = 0` whenever $I \le I_{\text{th}}$ to eliminate negative outflow divergence.
4. **Closed-Loop Stream Continuity**: Branch split ratios sum strictly to $\sum \eta_i = 1$; all non-radioactive losses route explicitly to containment/detritiation nodes (zero phantom mass).
5. **Bounded Non-Negative Initialization**: Every continuous state declares `(start = ..., fixed = true)`, with storage loading exceeding startup deficit ($I_0 > \Delta I_{\text{deficit}}$).

---

## 2. Layers 2 & 3: Offline and Online Mass-Conservation Auditors

Controlled through one `AuditorConfig` contract (`warn_threshold_g`, `kill_threshold_g`, and `fnmatch` patterns), both offline and online auditors combine **trapezoidal integration of instantaneous rates** with **direct Modelica cumulative variables (`cumulative_*`)**:

### 2.1 Offline Plant-Wide Integral Auditor (`tricys/plugins/auditor/offline.py`)
During post-processing ([Example 06](../guides/example_06.md)), `audit_dataframe_mass_balance` audits full-horizon closure for every simulation trajectory:

$$Q_k^{\text{tot}} = \int_{t_0}^{t_{\text{end}}} \dot{q}_k(t)\,\mathrm{d}t\ (\text{trapezoidal}) + \Delta Q_{k,\text{direct}}, \qquad k \in \{\text{src}, \text{leak}, \text{burn}, \text{decay}\}$$

$$E_{\text{offline}} = I_{\text{end}} - \bigl(I_{\text{init}} + Q_{\text{src}}^{\text{tot}} - Q_{\text{leak}}^{\text{tot}} - Q_{\text{burn}}^{\text{tot}} - Q_{\text{decay}}^{\text{tot}}\bigr)$$

### 2.2 Online FMU / SSP Hybrid Mass Auditor (`tricys/plugins/auditor/online.py`)
Under `online_step` co-simulation, `OnlineGlobalAuditor` automatically introspects FMI 2.0 `modelDescription.xml` inside standalone `.fmu` files or `.ssp` archives (`SystemStructure.ssd`) and enforces three safety gates:

1. **Initial Baseline Trust Gate (`AuditorInitializationError`)**: Rejects `NaN`, negative, unreadable, or zero-match initial baselines at startup—preventing an auditor with a broken initial mass from falsely reporting clean balances later.
2. **Honest Unconfigured Reporting**: When `auditor.enabled: true` is set without `patterns.inventory`, `to_report_dict()` explicitly emits `status: "unconfigured"` (`configured: false`) instead of claiming success.
3. **Cross-Interface Aggregation & Dual Thresholds**: Sums FMU inventories $M_{\text{FMU}}(t)$ plus external processor retention $M_{\text{proc}}(t)$ and `processor_decay_rate` each macro step $\Delta t$, logging warnings above `warn_threshold_g` and aborting above `kill_threshold_g`.

---

## 3. Layer 4: HDF5 Static Threshold Safety Alarms (`tricys/plugins/static_alarm.py`)

Across large multi-case sweeps, `check_thresholds` queries the HDF5 `/results` table directly via **PyTables out-of-core `where` filters** (`where="{col} > {max_val}"` / `where="{col} < {min_val}"`), detecting safety-redline violations in milliseconds without loading multi-gigabyte trajectories into RAM and exporting structured `alarm_report.json` summaries for `SafetyAuditorPlugin`.

---

## 4. 30-Concept Physics Semantic Ontology (`tricys/core/semantic.py`)

Because Modelica naming conventions vary across institutions (`sds.I[1]` vs. `sds.inventory` vs. `comp11_Storage.inventory`), `PhysicsSemanticResolver` standardizes **30 fusion tritium ontology concepts (`DEFAULT_PHYSICS_ONTOLOGY`)** across five subsystem domains so built-in and custom plugins stay model-agnostic:

| Subsystem Domain | Representative Standard Concepts | Resolved Model Variable Patterns |
| :--- | :--- | :--- |
| **1. Storage & Startup** | `sds_inventory`, `sds_decay_loss`, `startup_inventory` | `sds.I[1]`, `sds.inventory`, `storage.inventory` |
| **2. Breeding Blanket** | `blanket_inventory`, `blanket_tbr`, `blanket_residence_time`, `blanket_to_tes_fraction`, `blanket_to_cl_fraction` | `blanket.I[1]`, `bz.inventory`, `blanket.TBR`, `TBR` |
| **3. Core Burn & Pulsing** | `plasma_burn_fraction`, `plasma_fueling_eff`, `pulse_amplitude`, `availability_factor` | `plasma.fb`, `plasma.f_b`, `plasma.nf`, `pulseSource.width` |
| **4. Exhaust & Inner ISS** | `divertor_inventory`, `pump_inventory`, `tep_fep_inventory`, `tep_fcu_inventory`, `tep_inventory`, `dir_ratio`, `i_iss_inventory`, `i_iss_threshold` | `div.I[1]`, `tep_fep.to_sds`, `dir_fraction`, `i_iss.I[1]` |
| **5. Outer Loop & Detritiation** | `tes_inventory`, `tes_threshold`, `o_iss_inventory`, `wds_inventory`, `cps_inventory`, `vds_inventory`, `fw_inventory`, etc. | `tes.I[1]`, `o_iss.I[1]`, `wds.I[1]`, `cps_pfc.inventory` |

Custom plugins call `context.resolve_physics_variable(df, "sds_inventory")` to bind physical columns reliably across any compliant Modelica plant model (see [Example 07](../guides/example_07.md)).

---

## 5. Scope, Assumptions & Limitations

1. **Heuristic Scope of Static Model Review**: `ModelAuditor` detects structural time-scale, conservation-stream, and initialization defects via AST/regex checks, but does not replace formal mathematical verification or peer review of nonlinear physics equations.
2. **Pattern-Bound Audit Coverage**: Both offline and online auditors sum only variables matched by `auditor.patterns`; unexposed internal sinks or columns dropped by `variableFilter` cannot be audited automatically. Run `tricys model review` first and verify escaped `fnmatch` patterns (e.g., `*.I?1?`).
3. **Trapezoidal Discretization Error**: Integrating instantaneous rates rather than reading Modelica-integrated `cumulative_*` states incurs $\mathcal{O}(\Delta t^2)$ local truncation error across sharp pulse edges; bind native `cumulative_*` states whenever strict gram-level closure is required.
4. **Semantic Ontology Precedence**: `PhysicsSemanticResolver` resolves names via 30 regex ontology rules; for non-standard abbreviations (e.g., `tank_a`), pass explicit column names to avoid ambiguous matches.
