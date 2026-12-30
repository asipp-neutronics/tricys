# Plugin Sandbox & Agent Self-Healing

To balance open scientific extensibility with nuclear-grade operational reliability, TRICYS V2.0 enforces an **AST static plugin security sandbox**, a **zero-OpenModelica in-memory mock testing harness**, and a **seven-step anti-hallucination and self-healing engineering loop** purpose-built for AI Coding Agents.

---

## 1. AST Static Security Sandbox (`tricys/workflow/registry.py`)

TRICYS allows researchers to mount custom `.py` postprocessors declaratively via the `plugins` block ([Example 07](../guides/example_07.md)). Before dynamically importing any external script, `validate_script_ast_safety` scans its Abstract Syntax Tree (AST) to block three high-risk attack surfaces:

| Blocked Category | Source Denylist (`tricys/workflow/registry.py`) | Security Rationale |
| :--- | :--- | :--- |
| **Forbidden Modules** (`FORBIDDEN_MODULES`) | `subprocess`, `pty`, `commands`, `multiprocessing`, `threading`, `socket`, `urllib.request`, `http.client`, `requests` | Prevents plugins from spawning rogue subprocesses, bypassing concurrency locks, or making unauthorized network calls |
| **Forbidden Built-ins** (`FORBIDDEN_CALLS`) | `eval()`, `exec()`, `compile()`, `__import__()` | Blocks dynamic code injection and obfuscated imports evading static AST scans |
| **Forbidden OS / Destructive Calls** (`FORBIDDEN_ATTR_CALLS`) | `os.system`, `os.popen`, `os.spawn*`, `os.exec*`, `os.remove`, `os.unlink`, `os.rmdir`, `shutil.rmtree` | Protects bind-mounted host model repositories from destructive deletions or shell escapes |

---

## 2. Zero-OpenModelica In-Memory Plugin Harness (`tricys/workflow/testing.py`)

Developing and regression-testing custom plugins requires zero OpenModelica compilation cycles:

- **Compliant Scaffolding**: `tricys plugin scaffold` generates starter plugins adhering to `PluginMetadata` contracts and AST safety rules;
- **In-Memory Mock Context (`create_mock_context`)**: Synthesizes a realistic `PipelineContext` populated with trajectory DataFrames and HDF5 metadata wired directly to `PhysicsSemanticResolver`;
- **Millisecond Headless CI Verification**: `tricys plugin test <file.py> --json` validates AST safety, semantic resolution, and output artifact contracts in milliseconds, returning machine-readable JSON diagnostics.

---

## 3. Official Companion Agent Anti-Hallucination & Self-Healing Loop (`skills/tricys-agent`)

Across its machine-readable CLI protocol and official companion skill package (`skills/tricys-agent/SKILL.md` + 6 reference manuals covering physics, multi-model adaptation, co-sim, containers, and plugins + 13 universal placeholder-driven YAML templates), TRICYS V2.0 establishes a clear **TRICYS Platform vs. Companion Agent responsibility split**, a 3-tier model applicability boundary (Tier 1/2/3), a 7-step simulation loop, and a 6-step safe Modelica refactoring protocol:

```mermaid
flowchart LR
    S1["1. Review<br>tricys model review --json"] --> S2["2. Remediate<br>Apply diff or Abdou 1986 rules"]
    S2 --> S3["3. Introspect<br>tricys model inspect --json<br>(100% verified symbols)"]
    S3 --> S4["4. Synthesize<br>Emit Schema 2.0 YAML & validate"]
    S4 --> S5["5. Execute<br>tricys run -c cfg.yaml --diagnose"]
    S5 -->|"Failure (exit 1)"| S6["6. Self-Heal<br>Parse diagnostics.json 4-tier tree<br>apply suggested_fix & retry"]
    S6 --> S4
    S5 -->|"Success (exit 0)"| S7["7. Deliver<br>Verify mass audit & tri-format report"]
```

- **Zero-Hallucination & Live Compiler Gate**: Agents must run `tricys model inspect [--aux-file ...] --json` before authoring any Schema 2.0 YAML (extracting categorized states and inherited parameters) and `tricys model review --omc-check --json` after editing `.mo` files to verify equation/variable balance;
- **Four-Tier Diagnostics Barrier (`DiagnosticsBarrier`)**: When `--diagnose` captures an exception, `tricys/core/diagnostics.py` classifies failures across Level 1 (config validation), Level 2 (Modelica compilation), Level 3 (solver divergence/negative inventory—emitting actionable `"scenario.method"` and `"scenario.tolerance"` patches), and Level 4 (`ERR_MODEL_TERMINATE` guard stops and `ERR_MASS_BALANCE_VIOLATION` conservation breaches), writing `diagnostics.json` in the current working directory for automated patching and retry (see [4-Tier Self-Healing & Diagnostics](../reference/self_healing_tree.md)).
