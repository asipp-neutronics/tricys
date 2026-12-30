# Release Notes & Changelog

This page summarizes fixes, breaking/behavioral changes, upgrade notes, and validation milestones across TRICYS V2.0 releases (synchronized with `RELEASE_NOTES.md`).

---

## 2.0.2+ (`main` Hardening & Benchmarks)

- **Co-Simulation & Auditor Hardening**:
  - `OnlineGlobalAuditor.to_report_dict()` explicitly emits `status: "unconfigured"` (`configured: false`) when enabled without `patterns.inventory`, preventing false-green audit reports;
  - Native DWSIM 9.0.5 stream writes, solves, and reads now **fail fast** instead of silently falling back to surrogates or zero-filling outputs;
  - `h2iso` handler enforces strict validation on missing inventories, tritium feeds, and `NaN` values, without fabricating default residence times for zero-inventory columns;
  - Online co-simulation component modifier OMC read/parse failures emit explicit `WARNING` logs rather than silently reverting to FMU defaults;
  - Clarified and verified `lambda_decay` units (`1/h`) in `tricys/analysis/dual_basis.py`.
- **Container Runtime Upgrade**: Slimmed All-in-One Docker image upgraded to **DWSIM 9.0.5 + .NET 8 Runtime + pythonnet**.
- **3-Layer V&V Suite Complete**: Standalone companion `tricys_benchmarks` repository expanded to Layer 1 (DEMO / CFEDR / ARC), Layer 2 (4-way cross-platform & workflow benchmarks), and Layer 3 (h2iso / FESTIM / DWSIM co-sim), with 38/38 containerized regression tests passing.

---

## 2.0.2 — 2026-11-18

Hotfix addressing an example regression introduced in 2.0.1.

### Fixed
- **Example 09 (`09_cosim_online_step`) auditor patterns**: Added `patterns.inventory: ["*.I?1?"]` matching all 14 inventory variables (verified over 100 h: `3000 g → 2999.69 g`, mass residual `−0.31 g`, `configured=true`).

### Behavioral Changes
- Downgraded "auditor enabled without `patterns`" from hard error to warning; specifying `patterns` that match **zero** variables still fails fast.
- Fixed empty-binding edge-case detection.

---

## 2.0.1 — 2026-11-16

Baseline: `v2.0.0` (2026-11-14). Maintenance release with **3 key fixes** and **4 tightened safety contracts**.

### Key Fixes
1. **Multi-file Modelica packages (`package.mo`)**: Stages the full package directory under the package name before OMPython 4 loading so sibling `.mo` files stay intact.
2. **Online auditor initial-baseline validation**: Raises `AuditorInitializationError` if initial inventories are `NaN`/infinite/negative, unreadable, or match zero variables.
3. **Strict job-failure exit codes**: Any failed job in a run, sweep, or co-simulation raises `JobExecutionError` and exits non-zero.

### Behavioral Changes & Migration

| Change | Impact | Action Needed |
| :--- | :--- | :--- |
| Any failed job → non-zero exit code | CI/scripts expecting exit `0` on partial failure will fail | Check exit codes or inspect completed job counts explicitly |
| Auditor rejects untrusted initial baseline | Misconfigured `patterns` fail at startup instead of silently passing | Verify `task.auditor.patterns.inventory` matches model symbols |
| Default `time_base` warning for V1-shaped configs | Emits one `WARNING`; default remains `"second"` | Set `time_base` explicitly to silence warning |
| `pyproject.toml` license classifier | Aligned to `Apache-2.0` matching `LICENSE` | None |

### Upgrade Notice
- **Legacy V1 hour-authored models**: Explicitly set `time_base: "hour"` (`simulation` in V1, `scenario` in V2) to avoid a 3600× time-horizon mismatch. Run `tricys model review <package.mo> <model>` to confirm `time_scale`.

---

## 2.0.0 — 2026-11-14

Major architectural milestone release:

- **Five-Pillar Schema 2.0 DSL** (`model`, `scenario`, `task`, `visualizer`, `plugins`) with 1:1 `tricys compile` DAG lowering and 100% V1 JSON compatibility;
- Three-stage microkernel pipeline (`Preprocess → SimulationEngine → Postprocess`), Kahn DAG sorting, 30-concept Physics Semantic Bus, and AST plugin security sandbox;
- Three standardized co-simulation engines (`offline_table`, `online_step`, `parameter_injection`) and Dual-Track inverse optimization (Track 1 `dual_basis` / Track 2 `nested_bisection`);
- Agent-native CLI (`model inspect/review`, `plugin scaffold/test`, `--diagnose` 4-tier diagnostics barrier) and single-container full-stack digital twin runtime.
