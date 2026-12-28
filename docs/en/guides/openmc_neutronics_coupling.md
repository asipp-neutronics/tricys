# OpenMC 3D Neutronics → TRICYS Fuel Cycle Coupling Tutorial

In fusion plant design, **achievable TBR ($\text{TBR}_A$)** is computed by 3D Monte Carlo neutronics codes such as **OpenMC**, while **required TBR ($\text{TBR}_R$)** and minimum start-up inventory ($I_S^{0*}$) are determined by **TRICYS V2.0**. This tutorial shows how to bridge OpenMC `statepoint.h5` tallies directly into TRICYS to verify the self-sufficiency margin ($\text{TBR}_A \ge \text{TBR}_R$) under neutronics uncertainty.

```mermaid
flowchart LR
    OM["OpenMC 3D Neutronics<br>(H3-production tally)<br>statepoint.h5"] -->|"Extract TBR_A ± σ_TBR"| PY["Python Bridge Script<br>Emit Schema 2.0 YAML"]
    PY -->|"blanket.TBR bounds"| TR["TRICYS V2.0<br>(sweep / sensitivity / optimize)"]
    TR -->|"I_S_0*, t_d, TBR_R"| DEC{"Verify Margin<br>TBR_A - 2σ >= TBR_R ?"}
```

---

## 1. Step 1: Extract $\text{TBR}_A \pm \sigma$ from OpenMC `statepoint.h5`

Assuming an OpenMC blanket tally scored with `scores = ["(n,Xt)"]` (or `H3-production`), extract the mean and statistical standard deviation and emit a runnable TRICYS Schema 2.0 sweep config:

```python
from pathlib import Path
import openmc
import yaml

# 1. Read TBR tally from OpenMC statepoint
with openmc.StatePoint("statepoint.100.h5") as sp:
    tally = sp.get_tally(name="tbr")
    tbr_mean = float(tally.mean.ravel()[0])
    tbr_std = float(tally.std_dev.ravel()[0])

# 2. Emit TRICYS Schema 2.0 sweep spanning ±2σ neutronics uncertainty
cfg = {
    "version": "2.0",
    "model": {
        "fileName": "tricys/example/example_data/example_model_single/example_model.mo",
        "modelName": "example_model.Cycle",
    },
    "scenario": {
        "time_base": "second",
        "stopTime": 2000.0,
        "stepSize": 0.5,
        "method": "dassl",
        "variableFilter": "time|sds\\.I\\[1\\]|blanket\\.I\\[1\\]",
    },
    "task": {
        "type": "sweep",
        "parallel": True,
        "parameters": [
            {"name": "OpenMC_Lower_2sigma", "blanket.TBR": round(tbr_mean - 2 * tbr_std, 4), "plasma.fb": 0.05},
            {"name": "OpenMC_Nominal",      "blanket.TBR": round(tbr_mean, 4),               "plasma.fb": 0.05},
            {"name": "OpenMC_Upper_2sigma", "blanket.TBR": round(tbr_mean + 2 * tbr_std, 4), "plasma.fb": 0.05},
        ],
        "metrics": {
            "startup_inventory": {"source": "sds.I[1]", "evaluate": "startup_inventory"},
            "doubling_time":     {"source": "sds.I[1]", "evaluate": "doubling_time"},
            "final_inventory":   {"source": "sds.I[1]", "evaluate": "final_value"},
        },
    },
    "visualizer": {
        "enabled": True,
        "launch_on_finish": False,
        "report": {"enabled": True, "formats": ["markdown", "pdf"]},
    },
}

Path("openmc_to_tricys_sweep.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"Exported TBR_A = {tbr_mean:.4f} ± {tbr_std:.4f} -> openmc_to_tricys_sweep.yaml")
```

---

## 2. Step 2: Validate, Execute & Audit Self-Sufficiency Margin

```bash
# 1. Validate generated Schema 2.0 config
tricys validate -c openmc_to_tricys_sweep.yaml

# 2. Execute parallel sweep with diagnostics barrier
tricys run -c openmc_to_tricys_sweep.yaml --diagnose
```

### Closing the Loop Against $\text{TBR}_R^*$
Run [11 Nested Bisection Optimization](example_11.md) to compute the plant's minimum required breeding ratio $\text{TBR}_R^*$ under reserve and doubling constraints, then compare directly against the conservative OpenMC lower bound $\text{TBR}_A - 2\sigma$:

- **$\text{TBR}_A - 2\sigma \ge \text{TBR}_R^*$**: Blanket neutronics satisfies fuel self-sufficiency at 95% statistical confidence.
- **$\text{TBR}_A - 2\sigma < \text{TBR}_R^*$**: Use [03 Sobol Global Sensitivity](example_03.md) to identify the highest-leverage fuel-cycle improvements (raising `DIR`, shortening `TES` residence time, or increasing burn fraction $f_b$).
