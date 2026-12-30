# 多堆型基准与异构 Modelica 模型通用适配指南

> **适用范围**：本手册面向所有 TRICYS 第三方与开源用户，覆盖聚变堆氚燃料循环的四类典型模型形态——① **无门槛连续 0D 基准（DEMO）**、② **分级门槛脉冲 0D 基准（CFEDR）**、③ **液态包层与膜分离混合脉冲基准（ARC）**、④ **任意用户自定义多文件 / 目录包 / 多组分 / 零方程 SSP 模型**。

---

## 1. 公开基准与通用模型适配矩阵

| 模型形态 | 物理与拓扑特征 | 典型公开储罐/关键入口（以 `inspect` 实测为准） | 推荐审查与求解策略 |
| :--- | :--- | :--- | :--- |
| **标准参考模型**（`example_model`） | 17 子系统分布式 `decay_rate` 闭环，向量态 `I[1]`，`inner/outer time_scale` | `sds.I[1]`、`blanket.TBR`、`plasma.fb` | `model review --omc-check` 直接 `PASS`；适配全部任务类型 |
| **无门槛连续 0D 基准**（DEMO `Abdou2021`） | $h_{\max} = 0$，线性 Metzler 状态矩阵，顶层集中核算 `cumulative_decay` + `plant_mass_residual` | `comp11_Storage.inventory`、`Lambda`、`I_S_0`、`AF`、`f_DIR`、`I_reserve_req` | `model review` 自动识别集中闭环与 `comp11_Storage`；逆向自持优先 **Track 1（`dual_basis` 解析直解）** |
| **分级门槛脉冲 0D 基准**（CFEDR `JIN2026`） | 8 单元非零持留门槛（$h_{\max} = 640\ \text{g}$），高频脉冲 / `.foc` 调度，顶层集中闭合 | `sds.inventory`、`Lambda`、`I_S_0`、`DF`、`burn_T`、`plant_mass_residual` | `model review` 自动识别集中闭环；逆向自持强制 **Track 2（`nested_bisection` 嵌套二分+割线）** |
| **液态包层混合脉冲基准**（ARC `Meschini2023`） | 液态 FLiBe 短滞留（$\tau_1 = 4500\ \text{s} = 1.25\ \text{h}$）、`TSM` 真空渗透膜、前 20 天脉冲 + 后续连续 `AF` 切换（`pulse_cutoff_h`） | `comp10_Storage.inventory`、`comp1_BZ.inventory`、`comp11_TSM.inventory`、`TBR`、`TBE`、`f_DIR`、`pulse_cutoff_h` | 短期（$\le 480\ \text{h}$）细步长解析脉内锯齿；长期借 `pulse_cutoff_h` 评估多年倍增时间 |
| **用户自定义多文件 / 目录包 / 多组分 / SSP 模型** | `package.mo` 目录树、`extends` 继承外部子模型、`override_file` 外部标定、多同位素或并行诊断态、零方程 SSP 顶层 | 100% 由 `tricys model inspect --json` 实测提取，严禁预设名称 | 多文件传 `--aux-file` 或目录 `package.mo`；SSP 传 `--profile ssp`；改模后加 `--omc-check` |

---

## 2. 前置资产门禁与多文件加载规范 (Pre-Flight Gates)

| 资产场景 | 识别标志 | Agent 强制纪律 |
| :--- | :--- | :--- |
| **冻结回归基线** | 模型同目录存在 `FROZEN.md` | **严格只读**：`tricys model review` 返回 `INFO FROZEN_BASELINE_MODEL`，严禁对 `.mo` 执行 `--apply-patch` 或原地修改 |
| **目录型 Modelica 包** | 目录包含 `package.mo`（及可选 `package.order`） | `model inspect` / `model review` 可直接传入目录路径或 `package.mo`，引擎自动递归加载全部子包与 `within` 命名空间 |
| **多文件外置库 + 标定覆盖文件** | 子组件通过 `extends` 继承外部 `.mo` 库，并配套参数标定 `.txt` 文件 | ① 若项目自带完整性校验脚本须先执行；② `inspect` / `review` 按依赖顺序传 `--aux-file`；③ YAML `model:` 支柱显式配置 `aux_files`、`override_file` 与 `override_sha256`（与 `task.parameters` 自动合并，不互相丢弃） |
| **零方程 SSP/FMU 拓扑** | 顶层模型面向 OMSimulator / FMU 切分 | 运行 `tricys model review <mo> <Model> --profile ssp --omc-check --json`，验证顶层仅含 `connect(...)` 且方程数 = 变量数 |

---

## 3. 多组分与诊断状态分类口径（离线质量审计防混算）

当用户的 Modelica 模型在同一包中并存**主干氚存量**、**非氚组分（如氘或其他化学/结构质量）**、**不扣减主干通量的并行诊断 ODE** 与**累计积分器**时，`tricys model inspect` 会自动为每个状态标注 `category`。配置 `task.auditor` 时必须按实测分类区分：

| `introspect` 分类 (`category`) | 物理含义 | 是否计入主干总氚存量 | 离线 Auditor 配置准则 |
| :--- | :--- | :---: | :--- |
| `tritium_inventory` | 主燃料循环与滞留/围包单元中的真实氚存量状态 | **是** | 写入 `auditor.patterns.inventory` |
| `deuterium_inventory` | 独立的氘（D）或其他非氚同位素存量状态 | **严禁** | 根据实测变量名写入 `auditor.exclude_patterns` |
| `non_tritium_mass` | 非氚载体/结构/颗粒物理质量状态 | **严禁** | 根据实测变量名写入 `auditor.exclude_patterns` |
| `diagnostic_substate` | 仅作观测或并行细分、不从主干账本重复扣减的诊断子态 | **严禁重复加总** | 将其存量与独立诊断衰变率写入 `auditor.exclude_patterns` |
| `cumulative_accumulator` | 单调累加的产氚/燃耗/排放/边界计量器 | 仅作累计源汇项 | 写入 `cumulative_sources` / `cumulative_burn` / `cumulative_leak`，严禁混入瞬时存量 |

### 时间轴与速率单位对齐规范
- 若 Modelica 仿真时间轴 `time` 为 **SI 秒（`s`）**，而模型导出的流率/衰变率单位为 **`g/h`**（非 `g/s`），必须在 `task.auditor` 中显式声明：
  ```yaml
  auditor:
    enabled: true
    time_unit: "s"
    rate_time_unit: "h"      # 梯形积分自动除以 3600，避免 3600 倍量纲偏差
    exclude_patterns: []     # 填入 inspect 实测的非氚/并行诊断态通配模式
  ```
- 若模型为**原生纯 SI 秒制**（`time` 为 `s`，流率为 `g/s` / `mol/s`），则保持 `time_unit: "s"` 与 `rate_time_unit: "s"`。

---

## 4. 外置多组分内核薄包装与 `when / terminate()` 护栏通则

1. **防静默未标定风险**：若外部薄包装内核依赖标定覆盖文件提供分离系数或稳态参数，生产配置应同时提供 `model.override_file` 与 `model.override_sha256` 实现加载前 fail-fast 校验；
2. **兼容占位参数核验**：继承自基类或旧接口的同名参数未必参与新内核方程，纳入参数扫描或灵敏度分析前必须对照源码核验其真实作用；
3. **投影变量与初值边界**：外置内核暴露的汇总存量可能是多组分向量加权投影，而非可直接指定 `start=` 的独立状态，修改初值前须先以 `inspect` 的 `is_state` 字段确认；
4. **瞬态细步长与内置 `terminate()` 护栏**：
   - 若工况包含窄时间窗开关/斜坡/扰动（边沿为数十秒量级），须将 `scenario.stepSize` 收紧至足够解析边沿（如 `<= 0.01 h`）；
   - 当仿真因模型内部 `when ... then terminate(...)` 工程保护条件提前停止时，诊断屏障会标记为 `ERR_MODEL_TERMINATE`（区别于数值崩溃）。Agent 应如实向用户说明触发时刻与触发条件，仅在确认长周期仿真物理意图后，才通过 `task.parameters` 按需覆写对应保护阈值或开关参数。
