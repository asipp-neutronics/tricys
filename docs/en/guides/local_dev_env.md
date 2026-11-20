# Local Development Environment (FESTIM)

## 1. Use case and prerequisites

This page documents how to run the **FESTIM (FEniCS solver) and TRICYS coupled example** locally. The procedure matches the environment first fully verified on 2026-11-18; adjust paths and versions for your machine as needed.

- micromamba 2.10, with `/home/gw/opt/micromamba` as an example installation path (replace it with your own path).
- Environment name `festim`; Python 3.12.16; FESTIM 2.2; dolfinx 0.11.0; io4dolfinx 1.5.1; scifem 0.27.1.
- TRICYS is installed in editable mode; OMSimulator and fmpy are installed and available in the same environment.
- Example used here: `tricys/example/example_data/v2_examples/09_cosim_online_step.yaml` (Example 9, run name `09_cosim_online_step`).

## 2. Build the environment

### a. Create the environment and pin Python

Always pin `python=3.12` when rebuilding the environment. If the environment resolves to Python 3.14, this set of pinned dependencies cannot be installed completely, so installation or the first run fails.

```shell
# /home/gw/opt/micromamba is an example path; replace it with your installation path
/home/gw/opt/micromamba/bin/micromamba create -n festim python=3.12
/home/gw/opt/micromamba/bin/micromamba install -n festim -c conda-forge \
  festim=2.2 fenics-dolfinx=0.11.0 io4dolfinx=1.5.1 scifem=0.27.1
```

The conda package is named `fenics-dolfinx`; the Python import name is still `dolfinx`.

From the repository root, install TRICYS into this environment (do not use the system Python):

```shell
# /home/gw/opt/micromamba is an example path; replace it with your installation path
/home/gw/opt/micromamba/envs/festim/bin/python -m pip install -e .
```

### b. Check versions

```shell
# /home/gw/opt/micromamba is an example path; replace it with your installation path
/home/gw/opt/micromamba/envs/festim/bin/python - <<'PY'
import sys
import festim
import dolfinx
print(sys.version)
print("festim", festim.__version__)
print("dolfinx", dolfinx.__version__)
PY
```

## 3. Environment variable required before running

FEniCS JIT compilation cannot write to the default read-only cache. Set the XDG cache directory to a writable location; setting only `FENICS_CACHE_DIR` is insufficient and still writes to `~/.cache/fenics` in practice.

```shell
export XDG_CACHE_HOME="$PWD/.cache"
mkdir -p "$XDG_CACHE_HOME"
```

## 4. Running example 9

Run the following from the repository root, using the interpreter inside the environment rather than `micromamba run`:

```shell
export XDG_CACHE_HOME="$PWD/.cache"
/home/gw/opt/micromamba/envs/festim/bin/python -m tricys.main run \
  -c tricys/example/example_data/v2_examples/09_cosim_online_step.yaml --diagnose
```

`--diagnose` writes `diagnostics.json` only when the run fails and exits with code 1 in that case; a successful run does not create the file. Omit it for a normal run.

## 5. Three known pitfalls and fixes

| Symptom | Root cause | Fix |
| --- | --- | --- |
| `micromamba run` hangs or reports a read-only `~/.cache/mamba/proc.lock` | `micromamba run` tries to lock the read-only mamba cache | Call `/home/gw/opt/micromamba/envs/festim/bin/python` directly (example path; replace it with your own), bypassing `micromamba run` |
| The first solve fails during JIT because `~/.cache/fenics` is read-only | FEniCS JIT defaults to the read-only user cache | Set `XDG_CACHE_HOME` to a writable directory in the repository; `FENICS_CACHE_DIR` alone does not fix it |
| The first solve resolves to Python 3.14 and the pinned dependencies cannot be installed completely on it | The environment was not pinned to a supported Python major version | Rebuild with `python=3.12`, then install FESTIM 2.2, fenics-dolfinx 0.11.0, io4dolfinx 1.5.1, and scifem 0.27.1 |

## 6. Pass criteria: Example 9

After setting `XDG_CACHE_HOME` and using `envs/festim/bin/python`, run `v2_examples/09_cosim_online_step.yaml`. The following baseline was measured on 2026-11-18; every number includes its operating condition, unit, and threshold.

| Item | Measured value and condition |
| --- | --- |
| Case and micro-step | Total operating time **100 h**; micro-step **0.00555 h** |
| Wall-clock time | **5409 s** wall-clock for this 100 h case |
| Output size | `sweep_results.h5` has **20000 rows**; time runs from **0 h** to **100 h** |
| Inventory | Initial **3000 g**; final **2999.69 g** |
| Mass-balance error | **−0.31 g**; warning threshold **50 g**, termination threshold **1000 g** |
| Auditor | `configured=true`; **14 inventory variables** matched |
| Auditor pattern | Example configuration uses `patterns.inventory: ["*.I?1?"]`; in `fnmatch`, `[` starts a character class, so `I[1]` must be written as `I?1?` |

If the output does not meet these conditions, first check the interpreter path and `XDG_CACHE_HOME`, then check time units and inventory-variable patterns in the input.

## 7. Related links

- [Quick Start](quickstart.md)
- [Upgrading from TRICYS 1.0 to 2.0](migration_v1_to_v2.md)
- [Repository home](../index.md)

