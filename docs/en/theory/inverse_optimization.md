# Stiff Solvers & Dual-Track Inverse Optimization

Building on the governing equations in [Unified State-Space & Reactor Topologies](fuel_cycle_modeling.md), this page details TRICYS V2.0's **stiff multi-scale DAE forward integration** and **dual-track adaptive inverse optimization engine** for joint $(I_S^{0*}, \mathrm{TBR}_R)$ determination.

---

## 1. DASSL Stiff Forward Integration & Precompiled Concurrency

Fusion tritium fuel cycles exhibit extreme **multi-timescale stiffness**: plasma residence time is $\tau_{\mathrm{plasma}} = 1/720\text{ h} \approx 5\text{ s}$, vacuum pumping is $\sim 0.17\text{ h}$, coolant purification spans $48\text{–}240\text{ h}$, and tritium decay spans $1.56 \times 10^5\text{ h}$ (nearly nine orders of magnitude). Simultaneously, high-frequency pulse switching $u_{\mathrm{pulse}}(t)$ and piecewise holdup thresholds $\mathcal H_i(I_i) = \max(0, I_i - I_{\mathrm{th},i})$ induce derivative discontinuities at every pulse edge and threshold crossing.

TRICYS achieves high-accuracy, high-throughput forward integration via two core mechanisms:

- **Adaptive Variable-Order Implicit BDF (DASSL)**: By default, OpenModelica-compiled executables integrate with **DASSL** (orders 1–5), combining adaptive step-size control with root-finding event indicators to localize pulse edges and threshold crossings exactly (search tolerance $10^{-8}$, high-precision verification tolerance $10^{-9}\text{–}10^{-10}$), with optional `ida`, `cvode`, or `rungekutta` selection.
- **Precompiled Binary Override Pool (`StandardSimulationEngine`)**: For `sweep`, `sensitivity`, and iterative optimization workloads, `.mo` models are compiled **once** into a native executable (`.exe` + `_init.xml`). Every subsequent case runs concurrently in an isolated sandbox via `-override` / `-overrideFile` and `variableFilter` (`run_fast_subprocess_job`), amortizing compile latency (**`24.9×`** measured amortization gain in [Layer 2 Workflow Benchmarks](../benchmarks/cross_platform_workflows.md)).

---

## 2. Dual-Track Adaptive Inverse Self-Sufficiency Architecture

Reactor design seeks the joint minimum of startup tritium inventory $I_S^0$ and candidate breeding ratio $\Lambda$:

$$\min_{(I_S^0,\, \Lambda) \in \mathcal F} \left( I_S^0,\ \Lambda \right)$$

subject to two engineering constraints and non-negative compartment inventories:

- **Continuous Reserve Constraint**: $\min_{t \in [0, t_d]} I_{\mathrm{SDS}}(t; I_S^0, \Lambda) \ge I_r$, with $I_r = \frac{\dot N_0^-}{\eta_f f_b} t_r q$ and outer residual $R_{\mathrm{out}} = I_{\mathrm{SDS}}^{\min} - I_r$;
- **Doubling Horizon Target**: $I_{\mathrm{SDS}}(t_d; I_S^0, \Lambda) = 2 I_S^0$ (preserving initial load while generating one net duplicate), with inner residual $R_{\mathrm{in}} = I_{\mathrm{SDS}}(t_d) - 2 I_S^0$;
- **Derived Engineering Quantity**: Net startup inventory excluding reserve margin, $I_{S,\mathrm{net}}^0 = I_S^{0*} - I_r$, for neutronics margin assessment ($\mathrm{TBR}_A \ge \mathrm{TBR}_R$).

### 2.1 Threshold Infinity-Norm Adaptive Routing

Within the one-way decoupled model class (upstream states independent of SDS inventory, $\Lambda$ entering breeding linearly), the engine constructs the upstream holdup threshold vector $\mathbf I_{\mathrm{th}} = [I_{\mathrm{th},1}, \ldots, I_{\mathrm{th},N-1}]^{\mathrm T}$ and branches on its **infinity norm**:

$$h_{\max} = \|\mathbf I_{\mathrm{th}}\|_\infty = \max_{1 \le i \le N-1} |I_{\mathrm{th},i}|$$

```mermaid
flowchart TD
    In["Inputs: model config, operating schedule, t_r / q / t_d"] --> Check["Compute reserve I_r & threshold infinity norm h_max"]
    Check --> Branch{"h_max == 0 ?<br>(within decoupled model class)"}
    Branch -- "Yes (linear threshold-free, e.g. DEMO)" --> T1["Track 1: Dual-Basis Pre-Integration + Closed-Form Map + Direct Extremum<br>(2 basis runs + 1 verification run)"]
    Branch -- "No (staged thresholds, e.g. CFEDR)" --> T2["Track 2: Threshold-Preserving Nested Bracketing<br>(outer inventory + warm-start inner match + secant)"]
    T1 --> Verify["High-precision independent verification run<br>(audit R_out, R_in & plant mass closure)"]
    T2 --> Verify
    Verify --> Out["Output (I_S^{0*}, TBR_R), I_S_net^0 & verification summary"]
```

In source (`tricys/analysis/optimizer.py`, `OptimizationEngine.execute_tasks`), `track: "auto"` inspects model linearity, thresholds, and CFEDR traits to route automatically between `DualBasisOptimizer` (Track 1) and `NestedBisectionOptimizer` (Track 2), while single-variable inversion (e.g., fixed $I_S^0$ solving for `Required_TBR`) uses `BisectionOptimizer`. When no feasible root exists within configured bounds, the engine explicitly reports infeasibility (`Required_TBR = inf` or boundary clipping; see [Example 04](../guides/example_04.md) and [Example 12](../guides/example_12.md)).

---

### 2.2 Track 1 Analytical Inversion: Dual-Basis Direct Solve (`DualBasisOptimizer`)

When $h_{\max} = 0$ (e.g., DEMO, ARC), the upstream system is linear time-invariant, $\frac{\mathrm d \mathbf x}{\mathrm dt} = \mathbf A \mathbf x + (\Lambda \mathbf b_{\mathrm{breed}} + \mathbf b_{\mathrm{fuel}}) u(t)$ ($\mathbf x(0)=\mathbf 0$, $\mathbf A$ a Metzler matrix), and SDS obeys $\frac{\mathrm d I_{\mathrm{SDS}}}{\mathrm dt} + \lambda_{\mathrm{eff}} I_{\mathrm{SDS}} = \mathbf c^{\mathrm T}\mathbf x - q_0 u(t)$. By linear superposition, `DualBasisOptimizer` (`tricys/analysis/dual_basis.py`) solves analytically in four deterministic steps:

**Step A1 — Two Basis Pre-Integrations**: Using exactly **2 forward DASSL runs** under identical operating schedules and zero upstream initial conditions, any SDS trajectory decomposes identically as:

$$I_{\mathrm{SDS}}(t; I_S^0, \Lambda) = I_S^0 e^{-\lambda_{\mathrm{eff}} t} + \Lambda\, \Phi_{\mathrm{breed}}(t) + \Phi_{\mathrm{burn}}(t)$$

- **Pure-burn basis $\Phi_{\mathrm{burn}}(t) = I_{\mathrm{SDS}}(t; 0, 0)$**: Run 1 with $I_S^0 = 0, \Lambda = 0$ captures the signed fueling-driven deficit trajectory;
- **Unit-breeding basis $\Phi_{\mathrm{breed}}(t) = I_{\mathrm{SDS}}(t; 0, 1) - I_{\mathrm{SDS}}(t; 0, 0)$**: Run 2 with $I_S^0 = 0, \Lambda = 1$, grid-aligned and differenced to isolate the unit-TBR plant return response.

**Step A2 — Closed-Form Doubling Map & Monotonicity**: Extracting horizon values at $t_d$ via shape-preserving cubic interpolation (`PchipInterpolator` / `CubicSpline`) and enforcing $I_{\mathrm{SDS}}(t_d) = 2 I_S^0$ for $\Phi_{\mathrm{breed}}(t_d) > 0$ yields:

$$\Lambda^*(I_S^0) = \frac{\left(2 - e^{-\lambda_{\mathrm{eff}} t_d}\right) I_S^0 - \Phi_{\mathrm{burn}}(t_d)}{\Phi_{\mathrm{breed}}(t_d)}, \qquad \frac{\mathrm d \Lambda^*}{\mathrm d I_S^0} = \frac{2 - e^{-\lambda_{\mathrm{eff}} t_d}}{\Phi_{\mathrm{breed}}(t_d)} > 0$$

Strictly positive slope proves that minimizing feasible startup inventory along the doubling branch simultaneously achieves the **global minimum** of $\mathrm{TBR}_R$.

**Step A3 — Elimination & Direct Time-Domain Extremum**: Substituting $\Lambda^*(I_S^0)$ yields an affine single-variable trajectory $I_{\mathrm{SDS}}\bigl(t; I_S^0, \Lambda^*(I_S^0)\bigr) = I_S^0 \Psi(t) + \Omega(t)$ with dimensionless kernel $\Psi(t)$ and offset $\Omega(t)$:

$$\Psi(t) = e^{-\lambda_{\mathrm{eff}} t} + \frac{2 - e^{-\lambda_{\mathrm{eff}} t_d}}{\Phi_{\mathrm{breed}}(t_d)} \Phi_{\mathrm{breed}}(t), \qquad \Omega(t) = \Phi_{\mathrm{burn}}(t) - \frac{\Phi_{\mathrm{burn}}(t_d)}{\Phi_{\mathrm{breed}}(t_d)} \Phi_{\mathrm{breed}}(t)$$

Because $\mathbf A$ is Metzler with non-negative forcing, $\Phi_{\mathrm{breed}}(t) \ge 0$, guaranteeing $\Psi(t) \ge e^{-\lambda_{\mathrm{eff}} t} > 0$ everywhere. Dividing the reserve inequality $I_S^0 \Psi(t) + \Omega(t) \ge I_r$ by positive $\Psi(t)$ directly yields the analytical lower bound:

$$I_{S,\mathrm{grid}}^0 = \max_{m=0,\ldots,M} \frac{I_r - \Omega(t_m)}{\Psi(t_m)}, \qquad m^* \in \arg\max_m \frac{I_r - \Omega(t_m)}{\Psi(t_m)}$$

Optional three-point local quadratic subgrid refinement removes grid-spacing error, alongside an in-memory vectorized 1D algebraic bisection option (`mode: "bisection"`).

**Step A4 — Independent High-Precision Verification**: Evaluating $\Lambda^*(I_S^0)$ gives $\Lambda_{\mathrm{candidate}}$, followed by 1 independent full-precision forward run auditing $R_{\mathrm{out}}$, $R_{\mathrm{in}}$, and plant mass closure.

---

### 2.3 Track 2 Numerical Inversion: Threshold-Preserving Nested Bracketing (`NestedBisectionOptimizer` & `BisectionOptimizer`)

When $h_{\max} > 0$ (e.g., CFEDR), staged thresholds make upstream dynamics nonlinear, yet SDS still separates into linear initial decay plus nonlinear upstream return:

$$I_{\mathrm{SDS}}(t; I_S^0, \Lambda) = e^{-\lambda_{\mathrm{eff}} t} I_S^0 + G(t; \Lambda)$$

Whenever $G(t_d; \Lambda)$ increases strictly in $\Lambda$ and $G(t; \Lambda)$ is non-decreasing, a unique monotone doubling branch $\Lambda^*(I_S^0)$ still exists, enabling exact **outer reserve bracketing + inner doubling matching** without linearizing thresholds (steps B1–B4a):

- **Physics-Informed Initial Bracket (B1)**: Lower bound anchored at $I_r$; upper bound estimated from threshold sum plus nominal residence holdup, $I_{\mathrm{high,est}}^0 = I_r + \sum_{i=1}^{N-1} I_{\mathrm{th},i} + \beta \sum_{i=1}^{N-1} \dot m_{i,\mathrm{nom}} \tau_i$, with pre-search sign-change validation.
- **Warm-Start Narrow Inner Bracketing (B3 & B4)**: For each outer trial $I_{\mathrm{trial}}^0$, the inner loop matches $R_{\mathrm{in}} = I_{\mathrm{SDS}}(t_d) - 2 I_{\mathrm{trial}}^0 = 0$; subsequent outer iterations warm-start from the previous root $\bigl[\Lambda^{*(k)} - \Delta\Lambda_k,\, \Lambda^{*(k)} + \Delta\Lambda_k\bigr] \cap \mathcal D_\Lambda$ (e.g., $\pm 0.01$) with adaptive expansion, slashing inner evaluations.
- **Bracketed Secant Acceleration (B4a)**: Once bracket width narrows below threshold with opposite endpoint signs, safeguarded secant interpolation with midpoint fallback delivers superlinear convergence.
- **Two-Stage Feasible-Side Verification**: Converged candidates undergo high-precision verification (`tol = 1e-10`), selecting the minimum-inventory feasible-side root with verified non-negativity across all 19 nodes and closed-loop mass balance.

---

### 2.4 Dual-Track Characteristic Comparison

| Dimension | Track 1 (Analytical Dual-Basis · DEMO) | Track 2 (Nested Threshold · CFEDR) |
| :--- | :--- | :--- |
| **Source Engine** | `DualBasisOptimizer` (`tricys/analysis/dual_basis.py`) | `NestedBisectionOptimizer` (`tricys/analysis/optimizer.py`) |
| **Dynamic States & Thresholds** | $N=11$ (10 upstream), $h_{\max} = 0\text{ g}$ | $N=18$ (17 upstream), $h_{\max} = 640\text{ g}$ (upstream sum $1390\text{ g}$) |
| **Operating Regime** | $3000\text{ MW}$ continuous ($\mathrm{AF}=1$, $I_r = 30600\text{ g}$) | $1500\text{ MW}$ pulsed ($\mathrm{DF}=0.90$, $I_r \approx 2302\text{ g}$) |
| **Algorithmic Core** | 2 basis pre-integrations + closed-form map + direct extremum | Nested bisection + warm-start bracket + safeguarded secant |
| **Forward Calls** | **Constant 3** (2 basis + 1 verification) | **61** (59 nested search + 2 verification) |
| **Sample Output** | $I_S^{0*} \approx 54.55\text{ kg}$, $I_{S,\mathrm{net}}^0 \approx 23.95\text{ kg}$, $\mathrm{TBR}_R \approx 1.213$ | $I_S^{0*} \approx 5.79\text{ kg}$, $I_{S,\mathrm{net}}^0 \approx 3.49\text{ kg}$, $\mathrm{TBR}_R \approx 1.033$ |
| **Verification Residuals** | Reserve/doubling $\sim 10^{-5}\text{ g}$; max mass residual $\approx 5.56 \times 10^{-8}\text{ g}$ | Feasible reserve margin $+4.31 \times 10^{-5}\text{ g}$; max mass residual $\approx 1.77 \times 10^{-5}\text{ g}$ |

!!! note "Benchmarking & Time-Unit Convention"
    The DEMO and CFEDR cases above differ in fusion power, DIR fraction (0% vs. 85%), and fueling efficiency; for matched same-model wall-time comparisons across platforms and algorithms, see [Engineering Workflow Benchmarks](../benchmarks/cross_platform_workflows.md). Internally, `tricys/analysis/dual_basis.py` operates strictly in **hours (`h`)**, with effective decay constant $\lambda_{\mathrm{eff}}$ in `1/h` (default `6.422e-6` $\text{h}^{-1}$).

---

## 3. Scope & Limitations

1. **Track 1 Preconditions**: `DualBasisOptimizer` strictly requires $\mathbf{I}_{\mathrm{th}} = \mathbf{0}$, SDS-independent upstream dynamics, and linear breeding entry; nonlinear threshold or feedback topologies must run on Track 2 (`track: "auto"` routes automatically).
2. **Track 2 Search-Bound Coverage**: If the true optimum lies outside configured `tbr_bounds` or `inventory_bounds`, bracketed search never extrapolates silently—it returns `inf` or boundary flags so users can widen search intervals explicitly (see [Abdou2021_DEMO Track 2 bound verification](../benchmarks/abdou_2021_demo.md)).
3. **Non-Monotone Feedback Loops**: Custom topologies introducing bidirectional nonlinear control (e.g., throttling fusion power when SDS drops low) break one-way decoupling and should use forward sweeps or surrogate optimization instead.
