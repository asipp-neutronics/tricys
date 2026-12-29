<div align="center">

<img src="./tricys_v2_banner.png" alt="TRICYS V2.0 — 聚变堆全厂氚循环集成仿真平台" width="100%" />

# TRICYS

**TR**itium **I**ntegrated **CY**cle **S**imulation — 开源、模块化、多尺度的聚变堆全厂氚燃料循环集成仿真平台

[![CI](https://github.com/asipp-neutronics/tricys/actions/workflows/build_test.yml/badge.svg)](https://github.com/asipp-neutronics/tricys/actions/workflows/build_test.yml)
[![Version](https://img.shields.io/badge/version-2.0.2-blue.svg)](./pyproject.toml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![OpenModelica](https://img.shields.io/badge/OpenModelica-1.27%2B-E31E24.svg)](https://openmodelica.org/)
[![Docker](https://img.shields.io/badge/Docker-All--in--One-2496ED.svg?logo=docker&logoColor=white)](https://github.com/asipp-neutronics/tricys/pkgs/container/tricys)
[![Docs](https://img.shields.io/badge/Docs-在线文档-FF6F00.svg)](https://asipp-neutronics.github.io/tricys/zh/)
[![License](https://img.shields.io/badge/License-Apache--2.0-2EA44F.svg)](./LICENSE)

[English](README.md) · **简体中文** · [在线文档](https://asipp-neutronics.github.io/tricys/zh/) · [快速开始](#快速开始) · [三层验证基准](#三层验证与基准) · [AgentSkill](#ai-coding-agent-技能包)

</div>

---

## 简介

**TRICYS V2.0** 是面向**磁约束聚变堆全厂氚燃料循环**的开源声明式多尺度仿真平台。平台以 **Python 3.10+** 与 **OpenModelica 1.27+（Modelica 4.0 非因果 DAE）** 为全厂系统级骨架，作为多尺度编排中枢无缝协同 **FESTIM 2.0 / DOLFINx**、**DWSIM 9.0.5**、**`h2iso`** 与 **OpenMC** 等开源专业求解器，在严格的核工程质量守恒约束下打通“动态自持设计 → 多尺度耦合 → 可视化报告交付”全闭环。

### 核心能力

| 能力模块 | 核心特性 |
| :--- | :--- |
| **全厂 0D 动力学与调度** | 基于 Modelica 4.0（OpenModelica）的非因果刚性 DAE 建模，支持高频精确脉冲、分级持留门槛与声明式 `.foc` 运行调度 |
| **双轨自持求解与敏度分析** | 联合反演临界需求增殖比（`TBR_R`）与 SDS 最小启动氚存量（Track 1 解析双基 / Track 2 嵌套二分），内置 SALib 全局灵敏度分析 |
| **三大异构多尺度协同** | 标准化支持 `offline_table`（DWSIM 9.0.5）、`online_step`（FESTIM 2.0 / SSP-FMI）与 `parameter_injection`（`h2iso`）三种协同范式 |
| **质量守恒与安全治理** | 显式时基治理、`model review` 静态审查、离线/在线质量闭合审计、AST 插件安全沙箱与 `--diagnose` 四级自愈 |
| **可视化平台与自动报告** | 单容器集成 OMEdit、Vue 3 + Three.js 三维控制台、GoView 数字孪生、Dash HDF5 看板及 MD/DOCX/PDF 自动报告 |
| **原生 AI `AgentSkill`** | 内置 [`skills/tricys-agent/`](./skills/tricys-agent/SKILL.md) 技能包，支持零幻觉模型自省、插件自主开发与异常闭环自愈 |

---

## 快速开始

### 方式一：Docker All-in-One 单容器（推荐）

预装 **OpenModelica 1.27.1**、**FESTIM 2.0 / DOLFINx 0.9.0**、**DWSIM 9.0.5（.NET 8）**、**FMPy / PathSim / SciPy** 及全套三维/HDF5 可视化服务，自动兼容 Windows 11（WSLg）与 Linux（X11）图形透传：

```bash
# 1. 克隆仓库并一键启动 All-in-One 全栈容器
git clone https://github.com/asipp-neutronics/tricys.git
cd tricys
docker pull ghcr.io/asipp-neutronics/tricys:latest
docker compose up -d

# 2. 以非特权 appuser (UID 1000) 进入容器并运行示例 01（多工况扫描）
docker exec -it -u appuser tricys_allinone bash
tricys example --run 1
```

启动后在宿主机浏览器直接访问全栈服务（如需图形化建模，可在容器内执行 `OMEdit &`）：

| 服务 | 宿主机访问地址 | 核心用途 |
| :--- | :--- | :--- |
| **三维 Web 控制台（Nginx 网关）** | http://localhost:8080 | Vue 3 + Three.js 工作台、FIFO 任务队列与 WebSocket 实时监控 |
| **GoView 数字孪生大屏** | http://localhost:8080/goview/ *（或 `:3020`）* | 低代码全厂氚循环遥测大屏与 3D 场景组件 |
| **HDF5 交互看板** | http://localhost:8080/hdf5/ *（或 `:8050`）* | Dash/Plotly 多工况曲线叠加与 CSV 导出 |
| **FastAPI 接口文档** | http://localhost:8000/docs | OpenAPI / Swagger 在线调试（`/api/v1/health`） |

### 方式二：本地 Python + OpenModelica（纯 0D 建模与开发）

需本机预装 **Python ≥ 3.10** 与 **OpenModelica ≥ 1.27**（含 `OMPython >= 4.0.0` 与 `OMSimulator`）：

```bash
pip install -e ".[dev,docs]"
tricys example --validate
tricys run -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml --diagnose
```

<details>
<summary><b>最小可运行示例（Schema 2.0 YAML 与实测基准核验值）</b></summary>

保存为仓库根目录下的 `quickstart_cycle.yaml`，执行 `tricys validate -c quickstart_cycle.yaml && tricys run -c quickstart_cycle.yaml --diagnose`：

```yaml
version: "2.0"
model:
  fileName: "tricys/example/example_data/example_model_single/example_model.mo"
  modelName: "example_model.Cycle"
scenario:
  time_base: "second"
  stopTime: 2000.0
  stepSize: 0.5
  method: "dassl"
  variableFilter: "time|sds.I[1]|blanket.I[1]"
task:
  type: "simulate"
  parameters:
    blanket.TBR: 1.10
    plasma.fb: 0.05
  metrics:
    peak_inventory:
      source: "sds.I[1]"
      evaluate: "peak_value"
    final_inventory:
      source: "sds.I[1]"
      evaluate: "final_value"
    startup_inventory:
      source: "sds.I[1]"
      evaluate: "startup_inventory"
visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    formats: ["markdown"]
```

在 `example_model.Cycle` 上实测核验参考值：`peak_inventory = 3000.00 g`，SDS 谷底 `986.84 g`（拐点 `109.0 h`），`startup_inventory = 2013.16 g`，`final_inventory = 2566.14 g`，`blanket.I[1](2000 h) = 235.17 g`。

</details>

---

## 三层验证与基准

TRICYS V2.0 构建了完整的 **三层 V&V 基准体系**（伴随基准套件维护于私有 `tricys_benchmarks` 子模块，公开主仓 `test/` 覆盖 9 大需求的 `211` 项 SQA 回归测试）：

| 验证层级 | 基准算例与对标对象 | 核心实测结果 |
| :--- | :--- | :--- |
| **Layer 1：权威文献 0D 复现** | **Abdou 2021 DEMO**（292 点）· **Jin 2026 CFEDR**（27 项）· **Meschini 2023 ARC**（20 d & 3 yr） | DEMO TBR MRE **`0.65%–0.73%`**；CFEDR MRE **`0.402%`**（质量残差 `2.489e-07 g`）；ARC 20 d MRE **`0.0119%`**，3 yr 对标 TMAP8 **`0.0000%`** |
| **Layer 2：跨平台 0D 对标** | **TRICYS** vs. **SciPy** / **PathSim** / **INL TMAP8**（单次 + 三大工程工作流） | `24.9×` 编译均摊降本；5,760 次精确脉冲仅 **`17.56 s`**（SciPy `174.05 s`）；`N=64` 扫参仅 **`18.91 s`**（领先 SciPy **`5.99×`**，仅 23 行 YAML） |
| **Layer 3：全厂多尺度协同** | **Wang 2022 ISS (`h2iso`)** · **Shimada 2024 偏滤器 (FESTIM/TMAP8)** · **Zhang 2026 I-ISS (DWSIM 9.0.5)** | FESTIM vs. TMAP8 2D 钨层滞留偏差 **`+0.14%`**；修正纯 0D 偏滤器 `41.4×` 低估与 `343–461 g` 精馏启动存量偏差；`OnlineGlobalAuditor` 残差 `10⁻¹¹ g` |

---

## AI Coding Agent 技能包（官方配套 Agent）

仓库原生随附 TRICYS 官方配套 AI Agent 技能包 [`skills/tricys-agent/`](./skills/tricys-agent/SKILL.md)，开箱适配 Antigravity、Claude Code、Cursor、Codex、Gemini CLI 等主流客户端。**`tricys-agent` 定位为 TRICYS 平台的官方操作接口，严格通过平台标准工具链完成任务，严禁绕开平台手搓零散脚本**：

- **明确边界与改模安全协议**：内置**三级模型适用边界契约**（Tier 1 原生全闭环 / Tier 2 协同扩展 / Tier 3 越界交接）与 **Modelica 安全修改六步协议**（基线锁存 → 最小修改 → `--omc-check` 实编译门禁 → 守恒回归 → 开关消融 → 文档与测试同步）。
- **零幻觉多文件自省与三轨时基审查**：强制先执行 `tricys model review [--aux-file ...] [--profile ssp] [--omc-check] --json` 与 `tricys model inspect --json`（支持目录型 `package.mo`、递归 `extends`、三轨 SI 秒制与状态语义分类），再基于实测符号合成 Schema 2.0 YAML。
- **插件自治、守恒熔断与自愈闭环**：毫秒级内存沙箱自检外部插件（`tricys plugin test --json`），支持离线 `warn_threshold_g` / `kill_threshold_g` 质量审计与 `--diagnose` 四级诊断自愈（含 `ERR_MODEL_TERMINATE` 主动终止识别）。
- **全通用渐进式资产包**：内置 **6 份领域参考手册**（`skills/tricys-agent/references/`）与 **13 份全占位符通用 Schema 2.0 模板**（`skills/tricys-agent/templates/`，含多文件 `aux_files` 与 `override_file`/`SHA-256` 标定模板）。

---

## 文档导航与开源生态

| 文档栏目 | 核心专题直达 | 适用场景 |
| :--- | :--- | :--- |
| **[快速入门](https://asipp-neutronics.github.io/tricys/zh/tutorials/quickstart.html)** | [环境部署](https://asipp-neutronics.github.io/tricys/zh/tutorials/quickstart.html#setup) · [5 分钟算例](https://asipp-neutronics.github.io/tricys/zh/tutorials/quickstart.html#quickstart) · [V1→V2 迁移](https://asipp-neutronics.github.io/tricys/zh/tutorials/quickstart.html#migration) | Docker / 本地 / HPC 快速部署与首个闭环算例 |
| **[任务指南](https://asipp-neutronics.github.io/tricys/zh/guides/index.html)** | [Schema 2.0 指南](https://asipp-neutronics.github.io/tricys/zh/guides/schema_configuration.html) · [12 大示例](https://asipp-neutronics.github.io/tricys/zh/guides/index.html) · [可视化平台](https://asipp-neutronics.github.io/tricys/zh/platform/index.html) · [AgentSkill](https://asipp-neutronics.github.io/tricys/zh/agent_skill/index.html) | 扫参、Sobol、FOC、多尺度协同、三维可视化与 AI 助手 |
| **[理论与架构](https://asipp-neutronics.github.io/tricys/zh/theory/field_landscape.html)** | [领域定位](https://asipp-neutronics.github.io/tricys/zh/theory/ecosystem_and_positioning.html) · [全厂动力学与优化](https://asipp-neutronics.github.io/tricys/zh/theory/fuel_cycle_modeling.html) · [多尺度协同](https://asipp-neutronics.github.io/tricys/zh/theory/cosim/index.html) · [软件工程设计](https://asipp-neutronics.github.io/tricys/zh/theory/software_engineering.html) | 数学方程、双轨自持算法、三大协同范式与微内核架构 |
| **[验证与基准](https://asipp-neutronics.github.io/tricys/zh/benchmarks/overview.html)** | [收敛阶与 SQA](https://asipp-neutronics.github.io/tricys/zh/benchmarks/sqa_traceability.html) · [Layer 1 文献 0D](https://asipp-neutronics.github.io/tricys/zh/benchmarks/abdou_2021_demo.html) · [Layer 2 跨平台](https://asipp-neutronics.github.io/tricys/zh/benchmarks/cross_platform.html) · [Layer 3 多尺度](https://asipp-neutronics.github.io/tricys/zh/benchmarks/cosim_divertor_shimada2024.html) | 文献复现精度核验、跨软件性能对比与质量审计证据 |
| **[参考与社区](https://asipp-neutronics.github.io/tricys/zh/reference/cli_reference.html)** | [CLI 字典](https://asipp-neutronics.github.io/tricys/zh/reference/cli_reference.html) · [Schema 规约](https://asipp-neutronics.github.io/tricys/zh/reference/schema_2_0_spec.html) · [Python API](https://asipp-neutronics.github.io/tricys/zh/reference/python_api.html) · [物性溯源](https://asipp-neutronics.github.io/tricys/zh/reference/material_properties.html) · [排错手册](https://asipp-neutronics.github.io/tricys/zh/reference/troubleshooting.html) | 参数查询、API 集成、四级自愈排错与学术引用 |

TRICYS 定位为聚变开源生态中的**全厂系统级骨架与协同中枢**，与 **OpenMC / MCNP**（上游三维中子学 $\mathrm{TBR}_A$）、**FESTIM 2.0 / INL TMAP8**（1D–3D 材料输运 PDE）、**DWSIM 9.0.5 / `h2iso`**（低温精馏 MESH/VLE）、**UKAEA BLUEMIRA**（总体概念设计）及 **PathSim / SciPy**（0D 互验基准）形成清晰互补。

---

## 学术引用

如果在科研工作或学术论文中使用了 TRICYS 平台，请引用平台软件条目及相应基准文献：

```bibtex
@software{tricys2026,
  title   = {TRICYS: A Multi-Scale Integrated Simulation Platform for Fusion Reactor Tritium Fuel Cycle},
  author  = {{TRICYS Development Team (ASIPP)}},
  version = {2.0.2},
  year    = {2026},
  url     = {https://github.com/asipp-neutronics/tricys}
}
```

<details>
<summary><b>三层 V&amp;V 基准文献引用（6 篇完整 BibTeX）</b></summary>

```bibtex
@article{abdou2021physics,
  title   = {Physics and technology considerations for the deuterium--tritium fuel cycle and conditions for tritium fuel self-sufficiency},
  author  = {Abdou, M. A. and Riva, M. and Ying, A. and Day, C. and Loarte, A. and Baylor, L. R. and Humrickhouse, P. and Fuerst, T. F. and Cho, S.},
  journal = {Nuclear Fusion},
  volume  = {61},
  number  = {1},
  pages   = {013001},
  year    = {2021},
  doi     = {10.1088/1741-4326/abbf35}
}

@article{jin2026cfedr,
  title   = {CFEDR tritium fuel cycle model and tritium self-sufficiency analysis},
  author  = {Jin, Chuan and Zhang, Xiaokang and Gui, Long and Jiang, Yingwu and Zheng, Shanliang},
  journal = {Fusion Engineering and Design},
  volume  = {228},
  pages   = {115766},
  year    = {2026},
  doi     = {10.1016/j.fusengdes.2026.115766}
}

@article{meschini2023arc,
  title   = {Modeling and analysis of the tritium fuel cycle for ARC- and STEP-class D-T fusion power plants},
  author  = {Meschini, Samuele and Ferry, Sara E. and Delaporte-Mathurin, R{\'e}mi and Whyte, Dennis G.},
  journal = {Nuclear Fusion},
  volume  = {63},
  number  = {12},
  pages   = {126005},
  year    = {2023},
  doi     = {10.1088/1741-4326/acf3fc}
}

@article{wang2022cfetr_iss,
  title   = {Hydrogen isotope inventory evaluation of hydrogen isotopes separation system of CFETR using Aspen Plus simulator},
  author  = {Wang, X. and Zeng, Q. and Shi, W. and Chen, H.},
  journal = {Fusion Engineering and Design},
  volume  = {177},
  pages   = {113078},
  year    = {2022},
  doi     = {10.1016/j.fusengdes.2022.113078}
}

@article{shimada2024tritium,
  title   = {Toward a high-fidelity tritium transport modeling for retention and permeation experiments},
  author  = {Shimada, M. and Simon, P.-C. A. and Icenhour, C. T. and Singh, G.},
  journal = {Fusion Engineering and Design},
  volume  = {203},
  pages   = {114438},
  year    = {2024},
  doi     = {10.1016/j.fusengdes.2024.114438}
}

@article{zhang2026iiss,
  title   = {Optimization of tritium inventory in an isotope separation system based on Aspen Plus},
  author  = {Zhang, S. and Lan, Y. and Zhang, X. and Zheng, S.},
  journal = {International Journal of Hydrogen Energy},
  volume  = {277},
  pages   = {157600},
  year    = {2026},
  doi     = {10.1016/j.ijhydene.2026.157600}
}
```

</details>

---

## 社区共建与开源协议

- **问题反馈与 PR**：欢迎通过 [GitHub Issues](https://github.com/asipp-neutronics/tricys/issues) 提交缺陷报告或功能建议。提交 PR 前请先运行：
  ```bash
  ruff check tricys test
  pytest -m build_test test
  tricys example --validate
  ```
- **开源协议**：本项目核心代码基于 [Apache-2.0 License](./LICENSE) 开源（Copyright © 2024–2026 ASIPP）；随仓集成的 GoView 数字孪生大屏前端（`tricys_goview`）沿用上游 **MIT License**。
