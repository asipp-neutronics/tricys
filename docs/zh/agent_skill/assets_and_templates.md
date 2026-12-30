# 参考手册与 YAML 模板资产清单

`skills/tricys-agent/` 采用**渐进式按需加载**设计：主规约 `SKILL.md` 负责纪律与路由，6 份深度参考手册与 13 份全占位符通用 Schema 2.0 模板按具体任务场景由 Agent 按需读取，避免浪费上下文窗口。

---

## 1. 六份深度参考手册（`skills/tricys-agent/references/`）

| 文件名 | 核心内容 | Agent 触发阅读时机 |
| :--- | :--- | :--- |
| `abdou_1986_mrt_remediation.md` | Abdou 1986 广义平均停留时间（MRT）模型、三轨秒制合规与 6 类模型修复规则 | Step 1/2 `model review` 发现模型结构或质量守恒缺陷时 |
| `abdou_2021_physics_rules.md` | 聚变堆燃料自持物理常识边界（$\mathrm{TBR}_R$、$I_S^{0*}$、$t_d$、$f_b$、$\eta_f$ 合理区间） | Step 7 工程解读与物理合理性核验时 |
| `cosimulation_framework_guide.md` | `offline_table` / `online_step` / `parameter_injection` 完整契约、端口校验与 5D↔6D 桥接细节 | 配置或排错任意多尺度协同仿真任务时 |
| `docker_container_guide.md` | `tricys_allinone` 容器运行时、双端热挂载、`appuser` 权限与多物理场求解器调用路径 | 在容器内执行仿真、调用 FESTIM / DWSIM / `h2iso` 时 |
| `plugin_development_guide.md` | `PreprocessPlugin` / `PostprocessPlugin` 编写范例、物理语义总线查询与插件异常自愈矩阵 | 自主开发、测试或排错自定义 Python 插件时 |
| `multi_model_adaptation_guide.md` | 公开基准（DEMO/CFEDR/ARC）与目录型 `package.mo`、多文件 `aux_files`、多组分排除审计及 `terminate()` 通用适配指南 | 面对多堆型基准、目录型包、多文件外部核或混合单位审计时 |

---

## 2. 十三份通用 YAML 原型模板（`skills/tricys-agent/templates/`）

所有模板均为**零模型硬编码的占位符骨架**，适用于任意第三方与公开基准 Modelica 模型。Agent 在 Step 4（配置合成）时匹配对应模板，再将占位符替换为 `tricys model inspect --json` 实测符号：

| 模板文件 | 对应任务类型 | 配套在线文档指南 |
| :--- | :--- | :--- |
| `01_sweep_startup_template.yaml` | 多工况参数扫描与启动库存评估 | [01 多工况参数扫描](../guides/example_01.md) |
| `02_simulate_pulsed_bisection_template.yaml` | 单堆脉冲瞬态与二分反求 `Required_TBR` | [02 单堆瞬态与二分 TBR](../guides/example_02.md) |
| `03_sensitivity_sobol_template.yaml` | SALib Sobol 全局灵敏度分析 | [03 Sobol 全局灵敏度](../guides/example_03.md) |
| `04_pulse_width_sweep_template.yaml` | 脉冲占空比扫描与可行域边界 | [04 脉冲占空比扫描](../guides/example_04.md) |
| `05_simulate_foc_template.yaml` | FOC 声明式多阶段脉冲调度 | [05 FOC 动态脉冲调度](../guides/example_05.md) |
| `06_mass_balance_audit_template.yaml` | 全系统质量守恒闭环审计 | [06 全系统质量守恒审计](../guides/example_06.md) |
| `07_custom_plugin_pipeline_template.yaml` | 自定义 AST 安全插件与语义总线流水线 | [07 自定义插件与语义总线](../guides/example_07.md) |
| `08_cosim_subsystem_template.yaml` | `offline_table` 离线查表协同（DWSIM） | [08 离线查表协同 (DWSIM)](../guides/example_08.md) |
| `09_cosim_online_step_template.yaml` | `online_step` 在线步进协同（FESTIM / SSP） | [09 在线步进协同 (FESTIM)](../guides/example_09.md) |
| `10_cosim_parameter_injection_template.yaml` | `parameter_injection` 参数注入协同（`h2iso`） | [10 参数注入协同 (h2iso)](../guides/example_10.md) |
| `11_optimize_nested_bisection_template.yaml` | 双层嵌套二分自持逆向优化 | [11 双层嵌套二分优化](../guides/example_11.md) |
| `12_sweep_nested_optimization_template.yaml` | 参数扫描内嵌双层优化设计窗口绘制 | [12 扫描内嵌双层优化](../guides/example_12.md) |
| `13_multifile_calibrated_simulate_template.yaml` | 多文件 / 目录包 / 外置标定（`aux_files` + `override_file`/`SHA-256` + 混合单位审计） | [Schema 2.0 配置规范](../guides/schema_configuration.md) |
