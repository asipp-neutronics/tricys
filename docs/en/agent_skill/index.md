# TRICYS AgentSkill (`skills/tricys-agent`)

TRICYS V2.0 ships an official AI Coding Agent skill package—**`skills/tricys-agent`**—turning general-purpose coding agents (Antigravity, Claude Code, Cursor, Codex, Gemini CLI, etc.) into **zero-hallucination fusion tritium fuel cycle engineers** capable of model introspection, autonomous plugin development, and multi-tier self-healing execution.

```mermaid
flowchart LR
    Prompt["Natural-Language Engineering Goal"] --> Skill["tricys-agent Skill<br>(8 Prime Directives + 5 Manuals + 12 Templates)"]
    Skill --> Rev["1-3. Review / Remediate / Introspect<br>tricys model review & inspect --json"]
    Rev --> Syn["4. Synthesize & Validate<br>Schema 2.0 YAML + AST-Safe Plugins"]
    Syn --> Run["5. Execute<br>tricys run --diagnose"]
    Run -->|"Error (exit 1)"| Heal["6. Self-Heal<br>Parse diagnostics.json & patch/retry"]
    Heal --> Syn
    Run -->|"Converged (exit 0)"| Del["7. Deliver<br>Mass Audit + MD/DOCX/PDF Report"]
```

---

## Why a Dedicated AgentSkill for Fusion Fuel Cycles?

Tritium fuel cycle modeling combines stiff DAEs, multi-scale transport, and strict nuclear mass-conservation gates. Prompting a raw LLM without domain guardrails routinely triggers four failure modes:

| Raw LLM Failure Mode | `tricys-agent` Guardrail |
| :--- | :--- |
| **Hallucinating Modelica symbols** (e.g., guessing `sds.inventory` instead of `sds.I[1]`) | **No Introspection, No Configuration**: mandates `tricys model inspect --json` before generating any YAML |
| **Mixing hour/second time bases or breaking mass closure** | **Review Before Simulate**: mandates `tricys model review --json` + Abdou 1986 MRT remediation |
| **Confusing co-simulation `substitute_model` rules** | **Paradigm Guardrails**: forbids `substitute_model` in `offline_table`/`online_step` and mandates it in `parameter_injection` |
| **Giving up on solver divergence or unsafe plugin imports** | **Self-Healing + AST Sandbox**: mandates `--diagnose` (`diagnostics.json`) retry loops and millisecond `plugin test --json` checks |

---

## Skill Package Layout (18 Bundled Files)

```text
skills/tricys-agent/
├── SKILL.md                  # Master spec: 8 Prime Directives, 7-step loop, plugin & co-sim guardrails
├── references/               # 5 domain & engineering manuals (physics, MRT, co-sim, container, plugins)
└── templates/                # 12 canonical Schema 2.0 YAML templates covering tasks 01–12
```

---

## Documentation Guide

<div class="grid cards" markdown>

-   :material-puzzle-plus-outline:{ .lg .middle } **Setup & Integration**

    ---

    Load `skills/tricys-agent` in Antigravity, Claude Code, or Cursor, with ready-to-use natural-language prompt recipes.

    [:octicons-arrow-right-24: Read Guide](setup_and_usage.md)

-   :material-shield-lock-outline:{ .lg .middle } **Directives & 7-Step Loop**

    ---

    Deep dive into the 8 Prime Directives and the full Review → Remediate → Introspect → Synthesize → Execute → Self-Heal → Deliver lifecycle.

    [:octicons-arrow-right-24: Read Guide](workflow_and_directives.md)

-   :material-bookshelf:{ .lg .middle } **References & Templates**

    ---

    Complete catalog of the 5 bundled reference manuals and 12 Schema 2.0 YAML templates mapped to engineering tasks.

    [:octicons-arrow-right-24: Read Guide](assets_and_templates.md)

</div>
