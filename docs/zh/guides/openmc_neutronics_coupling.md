# OpenMC 三维中子学 → TRICYS 燃料循环耦合教程

在聚变堆总体设计中，包层**可达产氚比（Achievable TBR, $\text{TBR}_A$）**由三维蒙特卡洛中子学程序（如 **OpenMC**）计算，而**所需产氚比（Required TBR, $\text{TBR}_R$）**与最小启动氚装填量（$I_S^{0*}$）由 **TRICYS V2.0** 动态燃料循环引擎反演。本教程演示如何将 OpenMC `statepoint.h5` 的产氚统计结果直接自动桥接至 TRICYS，量化核数据/几何不确定度对自持裕度（$\text{TBR}_A \ge \text{TBR}_R$）的影响。

```mermaid
flowchart LR
    OM["OpenMC 3D 中子学<br>(H3-production tally)<br>输出 statepoint.h5"] -->|"提取 TBR_A ± σ_TBR"| PY["Python 桥接脚本<br>生成 Schema 2.0 YAML"]
    PY -->|"blanket.TBR 区间/工况"| TR["TRICYS V2.0<br>(sweep / sensitivity / optimize)"]
    TR -->|"I_S_0*, t_d, TBR_R"| DEC{"核验自持判据<br>TBR_A - 2σ >= TBR_R ?"}
```

---

## 1. 步骤一：从 OpenMC `statepoint.h5` 提取 $\text{TBR}_A$ 与统计误差

在 OpenMC 中配置 `scores = ["(n,Xt)"]`（或 `H3-production`）全域包层计数后，通过以下 Python 桥接脚本提取均值 `tbr_mean` 与 1$\sigma$ 统计不确定度 `tbr_std`，并自动生成 TRICYS Schema 2.0 扫描配置：

```python
from pathlib import Path
import openmc
import yaml

# 1. 读取 OpenMC 状态点文件中的 TBR tally
with openmc.StatePoint("statepoint.100.h5") as sp:
    tally = sp.get_tally(name="tbr")
    tbr_mean = float(tally.mean.ravel()[0])
    tbr_std = float(tally.std_dev.ravel()[0])

# 2. 构造含 2σ 中子学不确定度包络的 TRICYS Schema 2.0 扫描配置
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

## 2. 步骤二：在 TRICYS 中校验、执行并校核自持裕度

```bash
# 1. 静态校验生成的 Schema 2.0 配置
tricys validate -c openmc_to_tricys_sweep.yaml

# 2. 执行并行扫描并挂载四级自愈诊断屏障
tricys run -c openmc_to_tricys_sweep.yaml --diagnose
```

### 结合逆向优化闭环校验 $\text{TBR}_A \ge \text{TBR}_R$
若需直接求解当前堆型参数（`plasma.fb`、`DIR`、储备时间 $t_r$、倍增时间 $t_d$）所需的临界 $\text{TBR}_R$，可运行 [11 双层嵌套二分优化](example_11.md)，将求得的 $\text{TBR}_R^*$ 与 OpenMC 算得的保守下界 $\text{TBR}_A - 2\sigma$ 直接比较：

- 若 $\text{TBR}_A - 2\sigma \ge \text{TBR}_R^*$：当前包层中子学设计在 `95%` 统计置信度下满足燃料自持；
- 若 $\text{TBR}_A - 2\sigma < \text{TBR}_R^*$：可借助 [03 Sobol 全局灵敏度](example_03.md) 识别削减 $\text{TBR}_R^*$ 最有效的燃料循环杠杆（如提升 `DIR` 比例、缩短 `TES` 滞留时间或提高燃烧份额 $f_b$）。
