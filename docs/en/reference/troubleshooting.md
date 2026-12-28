# FAQ & Troubleshooting

This guide covers the most common issues encountered across Docker deployment, time-base alignment, mass-balance auditing, multi-scale co-simulation, and custom plugins in TRICYS V2.0.

!!! tip "First Step: Always Run with `--diagnose`"
    For most runtime failures, run `tricys run -c <cfg.yaml> --diagnose` to capture a classified `diagnostics.json` with an actionable `suggested_fix` (see [4-Tier Self-Healing & Diagnostics](self_healing_tree.md)).

---

## 1. Environment & Docker Deployment

??? question "Q1: Files generated in `results/` inside Docker are owned by `root` on the host?"
    Always enter the container as non-root **`appuser`** (UID 1000):
    ```bash
    docker exec -it -u appuser tricys_allinone bash
    ```
    If files were previously written as `root`, reclaim ownership on Linux/WSL via `chown -R $(id -u):$(id -g) results/`.

??? question "Q2: `tricys example --run 1` hangs or fails with browser/X11 errors on a headless server or CI?"
    - Pass `--no-vis` for headless batch runs: `tricys example --run 1 --no-vis`;
    - Or set `visualizer.launch_on_finish: false` in YAML;
    - `OMEdit &` is optional and only needed when visually editing `.mo` files (requires Windows 11 WSLg or Linux X11).

??? question "Q3: Examples 08 (DWSIM), 09 (FESTIM), or 10 (h2iso) fail with missing solver errors?"
    - **Example 08 (DWSIM 9.0.5 + .NET 8)** and **Example 09 (FESTIM 2.0 / DOLFINx + OMSimulator)** require the `ghcr.io/asipp-neutronics/tricys:latest` All-in-One Docker image and are not installed via `pip install -e .`.
    - **Example 10 (`h2iso`)** with `injection_type: "handler"` requires cloning `h2iso` to `../h2iso` (override via `H2ISO_PATH` in `docker-compose.yml`, or `H2ISO_ROOT` in `tricys_benchmarks` scripts). To test parameter injection without `h2iso`, set `injection_type: "file"` to reuse an existing `override_cycle.txt`.

---

## 2. Time Base, Modelica Packages & Solver Convergence

??? question "Q4: Simulation timescales appear 3600× too fast or too slow?"
    TRICYS V2.0 always takes `startTime`, `stopTime`, and `stepSize` in **hours (`h`)**, while underlying `.mo` models may be authored in seconds (`time_scale = 3600`) or hours (`time_scale = 1`):

    1. Run `tricys model review path/to/model.mo ModelName --json` to inspect `time_scale`.
    2. Keep `scenario.time_base: "second"` (default) for SI-second models; explicitly set `scenario.time_base: "hour"` for legacy V1 hour-based models.

??? question "Q5: Loading a multi-file Modelica package (`package.mo`) fails to locate submodels?"
    Upgrade to TRICYS **2.0.1 or newer**, which stages the entire package directory under the package name before OMPython 4 loads `package.mo`.

??? question "Q6: `ERR_SOLVER_STEP_UNDERFLOW` or stiff pulsed integration divergence?"
    - Switch `scenario.method` from `dassl` to `ida` or relax `scenario.tolerance` (e.g., `1e-5`);
    - Check whether initial startup inventory $I_S^0$ is too low, causing negative storage depletion (`ERR_NEGATIVE_INVENTORY`);
    - Narrow `scenario.variableFilter` instead of logging `".*"` to avoid I/O overhead.

---

## 3. Mass Auditing, Exit Codes & Co-Simulation

??? question "Q7: Why doesn't `patterns.inventory: ["*.I[1]"]` match `sds.I[1]`?"
    `auditor.patterns` uses Python `fnmatch`, where `[1]` is interpreted as a character class rather than literal brackets. Escape brackets with `?`:
    ```yaml
    auditor:
      enabled: true
      patterns:
        inventory: ["*.I?1?"]
    ```

??? question "Q8: What does `status: "unconfigured"` (`configured: false`) mean in the audit report?"
    `auditor.enabled: true` was set without `patterns.inventory`. Since 2.0.2+, TRICYS warns and explicitly marks the report `unconfigured` instead of falsely reporting success. If `patterns` are specified but match zero variables, initialization fails fast with `AuditorInitializationError`.

??? question "Q9: Why does the CLI exit non-zero when only one case in a sweep fails?"
    Since **2.0.1**, any failed job raises `JobExecutionError` and exits non-zero so CI and automation pipelines never mistake partial results for a clean run. Inspect the failing `job_id` in stderr or `diagnostics.json`.

??? question "Q10: Validation error when specifying `substitute_model` in `offline_table` or `online_step`?"
    Each co-simulation paradigm enforces strict replacement boundaries:
    - `offline_table` and `online_step` **forbid** `substitute_model`;
    - Only `parameter_injection` **requires** `substitute_model` and `substitute_file`.

---

## 4. Custom Plugins & AST Security Sandbox

??? question "Q11: Loading a custom plugin raises `SecurityValidationError`?"
    `PluginRegistry` (`tricys/workflow/registry.py`) statically audits external scripts via AST before import, blocking `subprocess`, `pty`, `commands`, `multiprocessing`, `threading`, `socket`, `urllib.request`, `http.client`, `requests`, built-ins `eval()`, `exec()`, `compile()`, `__import__()`, and destructive calls `os.system`, `os.popen`, `os.spawn*`, `os.exec*`, `os.remove`, `os.unlink`, `os.rmdir`, `shutil.rmtree`. Test plugins locally in milliseconds without OpenModelica via:
    ```bash
    tricys plugin test path/to/my_plugin.py --json
    ```
