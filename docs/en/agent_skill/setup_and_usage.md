# Setup & Integration Guide

`skills/tricys-agent/` follows the standard **Agent Skill (`SKILL.md` + `references/` + `templates/`)** layout and works out of the box with major AI Coding Agents as soon as you clone TRICYS.

---

## 1. Loading the Skill in Your Agent Client

=== "Workspace Auto-Discovery (Recommended)"

    Open the cloned TRICYS repository as your workspace; agents supporting workspace skills (Antigravity, Claude Code, Codex, Cursor) discover `skills/tricys-agent/SKILL.md` directly:

    ```bash
    git clone https://github.com/asipp-neutronics/tricys.git
    cd tricys
    ls skills/tricys-agent/SKILL.md
    ```

=== "Global User Installation"

    To invoke `tricys-agent` from external Modelica repositories as well, copy or symlink the folder into your client's global skills directory:

    ```bash
    mkdir -p ~/.gemini/config/skills/tricys-agent
    cp -r skills/tricys-agent/* ~/.gemini/config/skills/tricys-agent/
    ```

=== "All-in-One Container Collaboration (Recommended)"

    Following Prime Directive 8 (dual-side live mount): **let your host IDE agent edit `.mo`, YAML, and plugin files while executing heavy simulations and co-simulations inside `tricys_allinone` as `-u appuser`**:

    ```bash
    docker compose up -d
    docker exec -u appuser tricys_allinone tricys run -c /workspace/tricys/run_case.yaml --diagnose
    ```

---

## 2. Example Natural-Language Prompts

With `tricys-agent` active, you can delegate end-to-end engineering campaigns directly:

### Scenario A: Model Health Review & Parameter Sweep
> "Using `tricys-agent`, review `models/my_demo.mo` (`my_demo.Cycle`) for time-base or mass-conservation defects, remediate any findings, then sweep `blanket.TBR` over `[1.05, 1.15, 1.25]` and export Markdown and PDF reports."

### Scenario B: Autonomous AST-Safe Plugin Authoring
> "Run a 2000 h simulation on `example_model.Cycle` and write an AST-safe custom postprocessing plugin that computes cumulative hours where `sds.I[1]` drops below 1200 g. Verify it with `tricys plugin test --json` before mounting it into the pipeline."

### Scenario C: Dual-Track Self-Sufficiency Inversion
> "Configure a nested bisection optimization for pulsed CFEDR operation to jointly invert minimum startup inventory $I_S^{0*}$ and required breeding ratio $\mathrm{TBR}_R$, running with `--diagnose` until converged."

### Scenario D: Multi-Scale Co-Simulation Setup
> "Wire `i_iss` into `parameter_injection` co-simulation with `h2iso`, validate strict port causality and Schema 2.0 rules, and run the coupled workflow."

### Scenario E: Safe Modelica Editing & Multi-File Calibrated Runs
> "Add a backward-compatible guard toggle to my directory package `MyReactor/package.mo`, verify equation/variable balance with `tricys model review --omc-check --json`, and run Template 13 with `aux_files`, `override_file` + SHA-256 verification, ablation checks, and mass-balance auditing."

---

## 3. Machine-Readable CLI Primitives

The skill relies on deterministic, JSON-first CLI contracts (see [CLI Protocol Reference](../reference/cli_reference.md) for all flags):

| Stage | Command | Machine-Readable Contract |
| :--- | :--- | :--- |
| **Static & Live Review** | `tricys model review <mo\|package.mo> <Model> [--aux-file <dep.mo>] [--profile ssp] [--omc-check] --json` | Structured findings for 3-track SI time base, conservation, init & `OMC_CHECK_PASSED/FAILED` |
| **Multi-File Introspection** | `tricys model inspect <mo\|package.mo> <Model> [--aux-file <dep.mo>] --json` | 100% live-extracted parameters, categorized (`category`/`fixed`) inventories & flow rates |
| **Validation** | `tricys validate -c run_case.yaml` | Schema 2.0 type checks & co-sim paradigm guardrails |
| **Plugin Sandbox** | `tricys plugin test plugins/my_plugin.py --json` | Millisecond in-memory mock harness + AST security scan |
| **Diagnosed Run** | `tricys run -c run_case.yaml --diagnose` | Non-zero exit (`1`) on failure with structured `diagnostics.json` |
