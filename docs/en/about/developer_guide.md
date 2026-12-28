# Developer Guide, Extensions & Docs-as-Code Governance

This guide covers extending TRICYS V2.0 with custom Modelica subsystems, microkernel workflow plugins, and online multi-physics processors, alongside our Docs-as-Code engineering practices and public roadmap.

---

## 1. Extending TRICYS with Custom Modelica Subsystems

When authoring a new extraction unit (TES), membrane, or storage bed in Modelica, follow four contracts:

1. **Explicit Time Scaling**: Ensure your internal `time_scale` matches `scenario.time_base` (`3600.0` for SI-second models, `1.0` for hour-based models).
2. **Conservation Observables**: Expose inventory `I[1]` (`g`), `decay_rate[1]`, and `leak_rate[1]` so offline and online auditors track mass automatically.
3. **Port Compatibility**: If building a 0-D surrogate for `parameter_injection`, match port names, causality, and dimensions identically (`submodel_replacer.py` validates compatibility strictly before replacement).
4. **Static Compliance Check**: Run review and introspection prior to committing:
   ```bash
   tricys model review path/to/my_pkg.mo MyPkg.Cycle --json
   tricys model inspect path/to/my_pkg.mo MyPkg.Cycle --json
   ```

---

## 2. Authoring & Testing Microkernel Plugins

Extend preprocessing or postprocessing via `PreprocessPlugin` / `PostprocessPlugin` without modifying TRICYS core:

```bash
# 1. Scaffold a plugin wired to PipelineContext and the Physics Semantic Bus
tricys plugin scaffold my_kpis --category postprocess -o plugins/my_kpis.py

# 2. Validate in milliseconds in an in-memory mock sandbox (includes AST security scan)
tricys plugin test plugins/my_kpis.py --json
```

- Use `context.resolve_physics_variable(df, "sds_inventory")` to remain portable across heterogeneous Modelica naming schemes.
- Declare `requires` and `produces` metadata so Kahn DAG sorting orders your plugin deterministically.
- Remember that the AST sandbox (`tricys/workflow/registry.py`) blocks `subprocess`, `pty`, `commands`, `multiprocessing`, `threading`, `socket`, `urllib.request`, `http.client`, `requests`, built-ins `eval()`, `exec()`, `compile()`, `__import__()`, and destructive calls `os.system`, `os.popen`, `os.spawn*`, `os.exec*`, `os.remove`, `os.unlink`, `os.rmdir`, and `shutil.rmtree`.

---

## 3. Coupling a New Online Co-Simulation Solver (`AbstractTrackProcessor`)

To integrate a new component-level PDE or process solver under `online_step`, subclass `tricys.online_cosim.processor_base.AbstractTrackProcessor` and implement:

- `initialize(context: TrackProcessorContext)`: Initialize meshes, state fields, and solver parameters;
- `process(request_vector: UnifiedStateVector) -> TrackResult`: Advance internal micro-steps for one macro step and return outlet flows;
- `finalize()`: Release resources and persist snapshots;
- **Mass-Audit Hooks (Recommended)**: Override `get_mass_inventory()` (`g`), `get_decay_rate()` (`g/s`), and `get_release_rate()` (`g/s`) so `OnlineGlobalAuditor` enforces cross-scale closure automatically.

---

## 4. Docs-as-Code & Release Governance

TRICYS treats documentation as a first-class software engineering deliverable:

- **Single Source of Truth**: PRs modifying Schema fields, CLI flags, physical equations, or examples must update both `en/` and `zh/` docs alongside `test/` coverage.
- **Automated CI Gates**:
  - `.github/workflows/build_test.yml` runs `pytest -m build_test`, validates/compiles all 12 V2 examples, and runs Example 01 inside the All-in-One container;
  - `.github/workflows/deploy_docs.yml` runs `mkdocs build --strict` to block broken links or markup warnings.
- **Script-Generated V&V Figures**: All benchmark plots are generated deterministically from archived CSV/JSON runs by scripts in `tricys_benchmarks/` rather than manual screenshots.
- **Versioned Documentation Snapshots**: Future releases will adopt `mike` on GitHub Pages (`latest` / `stable` / `v2.0.x`) so historical engineering reports remain traceable to frozen doc snapshots.

---

## 5. Public Roadmap

- [x] **V2.0.0–2.0.2**: Five-Pillar Schema 2.0, three-stage microkernel, three co-simulation engines, Dual-Track optimization, 4-tier self-healing, and 3-Layer V&V suite;
- [ ] **Multi-Version Docs (`mike`) & Live CI Summary**: Version switcher on GitHub Pages with automated test/V&V badge synchronization;
- [ ] **Dynamic PRA & RAMI Plugin Interface**: Following the TMAP8–EMRALD paradigm, enable stochastic component failures and maintenance windows to couple dynamically with plant self-sufficiency;
- [ ] **Multi-Reactor Fusion Fleet Tritium Economy**: Fleet-level start-up tritium allocation and coordinated breeder/power-plant dynamic modeling.
