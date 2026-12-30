# Pulse Scheduling, Global Sensitivity & Metric Post-Processing

Engineering tritium self-sufficiency evaluation extends beyond steady-state or simple periodic integration—it requires **non-periodic operational scheduling (FOC)**, **global variance-based sensitivity analysis (UQ/GSA)** across high-dimensional uncertain parameters, and **pulse-aware engineering metric extraction**. This chapter documents the mathematical and algorithmic foundations implemented in `tricys/core/foc.py`, `tricys/core/sampling.py`, `tricys/analysis/salib.py`, `tricys/analysis/metric.py`, and `tricys/analysis/tritium_cycle.py`.

---

## 1. FOC Non-Periodic Pulse Compilation Theory (`tricys/core/foc.py`)

### 1.1 Why Continuous Availability (`AF`) Fails on Fast Compartments

Classical 0D fuel cycle analyses often fold pulsing and maintenance into an average availability factor $\mathrm{AF} \in (0, 1]$ multiplying nominal burn rate. However, whenever an upstream compartment's residence time is comparable to or shorter than the pulse period ($\tau_i \lesssim T_{\text{pulse}}$)—such as the **ARC liquid FLiBe blanket** ($\tau_1 = 1.25\ \text{h}, T_{\text{pulse}} = 0.5\ \text{h}$) or **CFEDR vacuum pumping** ($\tau_{\text{PS}} = 0.17\ \text{h}, T_{\text{pulse}} = 1.67\ \text{h}$)—continuous averaging smears out sawtooth transients and biases startup deficits (in Layer 2 `Jin 9600 h`, continuous `DF = 0.9` shifts doubling time by ~`0.45%` and Day-400 SDS by `~31 g` relative to 5,760 exact pulses).

### 1.2 Declarative `.foc` DSL & Dual Compilation Strategies

To express multi-phase plant schedules (commissioning ramps, rated pulsing, multi-day maintenance dwells, and compound restarts) without editing `.mo` physics models, TRICYS provides the **FOC (Fusion Operation Cycle)** DSL (`TIME_UNIT`, `TIME_CONVERSION`, `POWER`, `BURN`, `DWELL`, `PULSE`, `BEGIN_SCHEDULE ... END_SCHEDULE REPEAT N`):

```mermaid
flowchart LR
    DSL[".foc Schedule<br>TIME_UNIT / PULSE / DWELL / REPEAT"] --> Parse["Lexing & Time-Unit Normalization<br>5 Units & Named Conversion Factors"]
    Parse --> S1["Strategy A: table (Default)<br>FOC_TablePulse + CombiTimeTable<br>Dual-Timestamp Exact Pulse Edges"]
    Parse --> S2["Strategy B: array<br>FOC_ArrayPulse<br>Inline amplitudes[] / durations[]"]
    S1 --> Inject["FOCInjectorPlugin Non-Intrusive Swap<br>source = table.y[1] * conversion_factor * amplitude_scale"]
    S2 --> Inject
```

| Strategy | Generated Modelica Block | Mathematical Implementation & Events | Best Fit |
| :--- | :--- | :--- | :--- |
| **`table`** *(default)* | `FOC_TablePulse` | Drives `Modelica.Blocks.Sources.CombiTimeTable` (`Smoothness.LinearSegments`), inserting dual timestamps $(t_k, P_{k-1})$ and $(t_k, P_k)$ at every transition to trigger exact DASSL time events and zero-closing non-zero endpoints | Long multi-hundred/thousand-segment schedules (e.g., Layer 2 Workflow 3's 295-segment 500 h run) with zero compile bloat |
| **`array`** | `FOC_ArrayPulse` | Inlines power and duration arrays directly into Modelica piecewise equations $\sum_i \mathbb{I}(t \in [T_i, T_{i+1}))\, P_i$ | Short schedules (`< 50` segments) requiring self-contained `.mo` artifacts without external table files |

- **Dimensional & Burn-Rate Contract**: Both blocks embed `conversion_factor = 6.3935e-3` (hourly tritium consumption per MW thermal, e.g., $1500\ \text{MW} \to 9.59025\ \text{g/h}$) and global `amplitude_scale`. Supported units span `second`, `hour`, `day`, `week`, and `year` with explicit named conversions (`hour_to_second`, etc.) cross-checked against `scenario.time_base` at compile time.

---

## 2. Unified Sampling Engine & Global Sensitivity Theory (UQ / GSA)

Because fusion design parameters (`TBR`, $f_b$, $\eta_f$, $f_{\text{DIR}}$, residence times $\tau_i$, and extraction efficiencies $\eta_i$) exhibit strong nonlinear interactions, `tricys/core/sampling.py` (`SamplingEngine`) and `tricys/analysis/salib.py` (`TricysSALibAnalyzer`) natively integrate four statistical exploration methods across **5 prior distributions** (`unif`, `triang`, `norm`, `truncnorm`, `lognorm`):

### 2.1 GSA / UQ Method Comparison & Selection Matrix

| Method (`task.method`) | Mathematical Basis | Primary Indices | Sample Cost ($D$ dims, base $N$) | Recommended Use Case |
| :--- | :--- | :--- | :---: | :--- |
| **Sobol** (`sobol` / `saltelli`) | Variance decomposition $V(Y) = \sum_i V_i + \sum_{i<j} V_{ij} + \cdots$ isolating main and interaction variance | First-order $S_1 = \frac{V_i}{V(Y)}$;<br>Total-effect $S_T = 1 - \frac{V_{\sim i}}{V(Y)}$ (with CIs) | $N(D+2)$ (1st order)<br>$N(2D+2)$ (with 2nd order $S_2$) | **Quantitative variance attribution & interaction ranking** (e.g., `TBR × f_b` coupling, [Example 03](../guides/example_03.md)) |
| **Morris** (`morris`) | Randomized OAT elementary-effect trajectories across parameter hypercube | Mean absolute effect $\mu^*$ (overall influence);<br>Std dev $\sigma$ (nonlinearity/interaction) | $N(D+1)$ | **High-dimensional screening** ($D > 10$) to prune negligible subsystem parameters |
| **FAST** (`fast`) | Fourier Amplitude Sensitivity Test via incommensurate-frequency search curves | First-order $S_1$ and total-effect $S_T$ | $N \cdot D$ ($N > 4M^2$) | Fast variance-based alternative for smooth medium-dimensional responses |
| **Latin Hypercube** (`latin` / `lhs`) | Stratified equiprobable hypercube sampling ensuring uniform marginal coverage | Output quantiles, confidence bands, and exceedance probabilities | $N$ | **Forward uncertainty propagation (UQ)** and safety-margin probability analysis |

- **Interaction Diagnostic**: Whenever $S_T - S_1 \gg 0$ in Sobol results, the parameter drives variance primarily through cross-parameter coupling (such as low burn fraction $f_b$ magnifying long ISS residence times), where one-factor-at-a-time (OFAT) sweeps would be misleading.

---

## 3. Pulse-Aware Metric Filtering & Self-Sufficiency Post-Processing

Extracting minima $I_{\min}$, doubling times $t_d$, or turning-point times $t_m$ directly from raw sawtooth pulsed curves can be sensitive to intra-pulse ripple. `tricys/analysis/metric.py` and `tricys/analysis/tritium_cycle.py` standardize engineering post-processing:

1. **Physical-Window Temporal Smoothing (`apply_series_smoothing`)**: Converts a physical `smooth_window` duration into discrete samples via the median step size $\Delta t_{\text{med}}$ and applies centered rolling `mean` or `median` filtering to isolate secular self-sufficiency trends from pulse ripple.
2. **Automatic Time-Operator Unit Scaling (`apply_metric_unit_scaling`)**: Scales 9 time-domain metrics (`doubling_time`, `time_of_turning_point`, `valley_time`, `settling_time`, etc.) consistently across `s`/`min`/`h`/`d`/`yr`.
3. **Fusion-Specific TFC Post-Processing (`tritium_cycle.py`)**:
   - **Subsystem Paving-Time Detection**: Identifies `95%` and `99%` steady-state holdup settling times to quantify threshold fill-and-spill delays;
   - **10-Node Closed-Loop Mass-Flow Proof Matrix (`F01–F10`)**: Tabulates `IN`, `OUT`, and `NET` balances across plant nodes for automated engineering reports;
   - **Self-Sufficiency Margin Extraction**: Derives dynamic deficit $\Delta I_V = I_S^0 - I_{\min}$, turning point $t_m$, doubling time $t_d$, and breeding margin $\text{TBR}_A - \text{TBR}_R$.

---

## 4. Scope, Assumptions & Limitations

1. **Deterministic FOC Scheduling**: The `.foc` compiler generates deterministic piecewise power schedules and does not internally sample stochastic unplanned outages (MTBF/MTTR); stochastic outage studies require outer sampling across multiple `.foc` realizations.
2. **Constant Power-to-Burn Conversion**: `FOC_TablePulse` / `FOC_ArrayPulse` use a fixed `conversion_factor = 6.3935e-3` (hourly tritium burn per MW thermal) without dynamic plasma-profile burn-rate drift.
3. **Independent Prior Assumption in GSA**: Native SALib `Sobol`, `Morris`, and `FAST` assume statistically independent input priors; strongly correlated engineering inputs require joint transformation or grouped sensitivity design.
4. **Smoothing Window Trade-Off**: Applying `apply_series_smoothing` suppresses intra-pulse ripple, but overly wide windows attenuate true transient nadirs $I_{\min}$; safety margin verification must always retain the unfiltered minimum as a conservative check.
