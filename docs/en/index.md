---
hide:
  - navigation
  - toc
---

<div class="tricys-hero" markdown>

![TRICYS V2.0 Banner](assets/images/tricys_v2_banner.png)

# TRICYS V2.0

<p class="tricys-hero-lead">
An open-source, modular, multi-scale fusion reactor tritium fuel cycle simulation platform. Built on <strong>Python 3.10+</strong> and <strong>OpenModelica 1.27+</strong>, TRICYS acts as the plant-wide system backbone orchestrating specialist solvers—<strong>FESTIM 2.0</strong>, <strong>DWSIM 9.0.5</strong>, and <strong><code>h2iso</code></strong>—with strict mass conservation.
</p>

<div class="tricys-cta" markdown>
[:material-rocket-launch: 5-Minute Quick Start](tutorials/quickstart.md){ .md-button .md-button--primary }
[:material-scale-balance: Field Positioning](theory/ecosystem_and_positioning.md){ .md-button }
[:material-check-decagram-outline: 3-Layer V&V](benchmarks/overview.md){ .md-button }
</div>

</div>

---

## Choose Your Path by Role

<div class="grid cards" markdown>

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **Reactor Analyst / Designer**

    ---

    Configure parameter sweeps, FOC pulsed schedules, Sobol sensitivity, and $(I_S^{0*}, \text{TBR}_R)$ optimization purely through declarative Schema 2.0 YAML.

    [:octicons-arrow-right-24: 5-Minute Quick Start](tutorials/quickstart.md) · [Task Selection Tree](guides/index.md) · [Schema 2.0 Spec](reference/schema_2_0_spec.md)

-   :material-molecule:{ .lg .middle } **Physics & Multi-Scale Researcher**

    ---

    Audit governing equations, SI units, and provenance-tracked properties, or couple **FESTIM 2.0 / TMAP8 / DWSIM / `h2iso` / OpenMC** into the plant loop.

    [:octicons-arrow-right-24: Dynamics & Theory](theory/fuel_cycle_modeling.md) · [Material Properties](reference/material_properties.md) · [3-Layer V&V & SQA](benchmarks/overview.md)

-   :material-code-braces:{ .lg .middle } **Core & Plugin Developer**

    ---

    Extend the three-stage microkernel with custom Modelica subsystems, AST-sandboxed plugins, `AbstractTrackProcessor` couplers, or AI Agent workflows.

    [:octicons-arrow-right-24: AgentSkill](agent_skill/index.md) · [Developer Guide](about/developer_guide.md) · [Python API](reference/python_api.md) · [CLI Reference](reference/cli_reference.md)

</div>

---

## Why TRICYS? Core Domain Pain Points Solved

Compared with proprietary tools (EcosimPro, Aspen Plus, Simulink) or ad-hoc single-scale scripts, TRICYS V2.0 targets three critical bottlenecks in modern fusion fuel cycle engineering (see [Field Landscape & Bottlenecks](theory/field_landscape.md) and [Ecosystem & Scope](theory/ecosystem_and_positioning.md)):

<div class="grid cards" markdown>

-   :material-lock-open-variant-outline:{ .lg .middle } **Eliminates Proprietary Lock-In & Setup Drift**

    ---

    Combines open **Modelica 4.0 (`OpenModelica 1.27`)** with **DWSIM 9.0.5**, **`h2iso`**, and **FESTIM 2.0** inside one reproducible Linux container—no commercial licenses or Windows COM dependencies.

-   :material-speedometer:{ .lg .middle } **Scales Across Pulsing, Sweeps & Self-Sufficiency Inversion**

    ---

    Compile-once native C execution (`24.9×` amortization) + 16-line `.foc` pulse DSL; natively solves dual-track fuel self-sufficiency parameters (required breeding ratio $\mathrm{TBR}_R$ and minimum SDS startup inventory $I_S^{0*}$) alongside parallel batch sweeps.

-   :material-layers-triple-outline:{ .lg .middle } **Bridges 0D Simplification & Multi-Physics Stiffness**

    ---

    Standardizes `online_step` (FESTIM 2.0 lockstep), `offline_table` (DWSIM 9.0.5 lookup), and `parameter_injection` (`h2iso` surrogates)—correcting `41.4×` 0D divertor underestimation and ISS holdup skew.

</div>

---

## Documentation Hub

<div class="grid cards" markdown>

-   :material-school-outline:{ .lg .middle } **Getting Started**

    ---

    All-in-One Docker setup, 5-minute first simulation walkthrough, and zero-code V1-to-V2 migration guidance.

    [:octicons-arrow-right-24: Environment Setup](tutorials/quickstart.md#setup) · [Quick Start](tutorials/quickstart.md#quickstart) · [V1→V2 Migration](tutorials/quickstart.md#migration)

-   :material-map-marker-path:{ .lg .middle } **Task Guides (12 Industrial Examples)**

    ---

    Domain-grouped Schema 2.0 recipes covering sweeps, Sobol GSA, FOC pulsing, mass audits, custom plugins, co-sim, and nested optimization.

    [:octicons-arrow-right-24: Task Selection Tree](guides/index.md) · [Schema 2.0 Guide](guides/schema_configuration.md) · [Visualization Platform](platform/index.md) · [AgentSkill](agent_skill/index.md)

-   :material-atom:{ .lg .middle } **Theory & Architecture (4 Tracks, 12 Chapters)**

    ---

    Domain positioning & ecosystem scope, plant-wide dynamics & dual-track optimization, three multi-scale co-sim paradigms, and microkernel software engineering.

    [:octicons-arrow-right-24: Field Landscape](theory/field_landscape.md) · [Co-Simulation](theory/cosim/index.md) · [Software Architecture](theory/software_engineering.md)

-   :material-chart-timeline-variant-shimmer:{ .lg .middle } **3-Layer V&V Benchmarks**

    ---

    Layer 1 (DEMO / CFEDR / ARC 0D V&V), Layer 2 (4-Way Single-Run / 3 Workflows / Selection), and Layer 3 (h2iso / FESTIM / DWSIM co-sim).

    [:octicons-arrow-right-24: V&V Overview](benchmarks/overview.md) · [4-Way 0D Matrix](benchmarks/cross_platform.md) · [Workflow Benchmarks](benchmarks/cross_platform_workflows.md)

-   :material-book-open-page-variant-outline:{ .lg .middle } **Specifications & API**

    ---

    Machine-readable CLI protocol dictionary, complete Schema 2.0 Pydantic reference, auto-generated Python API, and 4-tier diagnostics tree.

    [:octicons-arrow-right-24: CLI Reference](reference/cli_reference.md) · [Schema 2.0 Spec](reference/schema_2_0_spec.md) · [Python API](reference/python_api.md)

-   :material-lifebuoy:{ .lg .middle } **Troubleshooting, Releases & Community**

    ---

    High-frequency troubleshooting recipes, release notes, complete BibTeX citation catalog, contribution workflow, and Apache-2.0 license.

    [:octicons-arrow-right-24: Troubleshooting](reference/troubleshooting.md) · [Changelog](about/changelog.md) · [Citation & License](about/community.md)

</div>

---

!!! info "Citation & License"
    TRICYS is open-sourced under **Apache-2.0** (Copyright © 2024–2026 ASIPP). Full BibTeX entries for the platform, all 6 V&V benchmarks, and related ecosystem literature are maintained in [Citation, Contributing & License](about/community.md).
