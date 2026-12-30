# 研究前沿与核心痛点

2021–2026 年，磁约束聚变堆氚燃料循环研究完成了从**静态增殖判据（$\mathrm{TBR} > 1$）**向**动态燃料自持反演、直通内循环（DIR）优化与多尺度多物理场协同**的范式跃迁。本页凝练梳理国际研究演进主线与工程建模的五类结构性瓶颈，阐明 TRICYS V2.0 的架构设计动机；工具横向对比与适用边界请继续阅读 [开源生态与边界](ecosystem_and_positioning.md)。

---

## 1. 国际研究前沿演进（2021–2026）

围绕 **EU-DEMO**、**STEP**、**ARC**、**ITER** 与 **CFEDR** 的近期研究形成了五条明确的技术演进主线：

| 演进主线 | 核心科学问题 | 代表文献与代表平台 |
| :--- | :--- | :--- |
| **动态燃料自持反演** | 在有限可用率、脉冲运行、分级持留门槛与衰变约束下，联合确定最小启动氚存量 $I_S^{0*}$、临界需求增殖比 $\mathrm{TBR}_R$ 与倍增时间 $t_d$ | Abdou et al. (*Nucl. Fusion* 61, 2021, `10.1088/1741-4326/abbf35`)；Meschini et al. (*Nucl. Fusion* 63, 2023, `10.1088/1741-4326/acf3fc`)；Jin et al. (*FED* 228, 2026, `10.1016/j.fusengdes.2026.115766`) |
| **直通内循环与流程简化** | 通过超渗透膜、液态 FLiBe + TSM（`f_DIR = 50%`）或高比例 DIR（CFEDR `85%`）旁路高滞留低温精馏塔（ISS），将全厂在役氚存量压低至公斤级安全红线 | EU-DEMO 三回路 DIR；ARC FLiBe-TSM；CFEDR 19 节点分级门槛构型 |
| **部件级材料输运协同** | 量化面向等离子体部件（PFC）瞬态热-氚俘获与渗透时滞对全厂储罐亏空及冷却水负荷的双向反馈 | Shimada et al. (*FED* 203, 2024, `10.1016/j.fusengdes.2024.114438`)；Delaporte-Mathurin et al. (PathSim-Fusion + FESTIM 2.0, *arXiv:2603.25751*, 2026)；INL TMAP8 |
| **低温精馏流程耦合** | 解析多塔闭环 6 组分氢同位素精馏的非理想气液平衡（VLE）、催化平衡与水力持液，克服稳态商业流程软件无法独立追踪长周期脉冲动态的局限 | Wang et al. (*FED* 177, 2022, `10.1016/j.fusengdes.2022.113078`)；Zhang et al. (*IJHE* 277, 2026, `10.1016/j.ijhydene.2026.157600`) |
| **系统总体与舰队动态评估** | 将燃料循环约束前移至概念设计尺度和随机失效风险分析（PRA/RAMI），并由单堆自持拓展至稀缺启动氚约束下的多堆舰队协同供料 | UKAEA **BLUEMIRA**；INL **TMAP8–EMRALD** 动态 PRA；多堆舰队氚经济模型 |

---

## 2. 工程建模五大结构性瓶颈与 TRICYS 架构回应

| 结构性瓶颈 | 现有工程局限 | TRICYS V2.0 架构解法 |
| :--- | :--- | :--- |
| **1. 工具链闭源与环境碎片化** | 依赖 MATLAB/Simulink、EcosimPro 或 Windows COM 驱动的 Aspen Plus，跨机构难以复现与纳入开源 CI | 基于 **OpenModelica 1.27（Modelica 4.0）**，整合 **FESTIM 2.0 / DOLFINx**、**DWSIM 9.0.5（.NET 8）** 与 **`h2iso`** 构建纯开源单容器底座 |
| **2. 高频脉冲与批量扫参算力瓶颈** | 连续可用率近似会抹平脉冲峰谷；纯 Python 步进在千级脉冲、分段门槛与大批量扫参下耗时陡增 | 一次编译原生 C 摊销（**`24.9×`** 降本）+ DASSL 精确事件定位 + 声明式 `.foc` 调度；5,760 次精确脉冲 **`17.56 s`**，`N=64` 扫参 **`18.91 s`**（领先 SciPy **`5.99×`**） |
| **3. 0D 集总失真与多物理场刚性鸿沟** | [Layer 3 基准](../benchmarks/overview.md) 表明纯 0D 会低估偏滤器壁面滞留 **`41.4×`**、扭曲精馏启动存量 **`343–461 g`**，而整厂联立 3D PDE/MESH 难以收敛 | 按耦合强度分层提供三大标准范式：[`offline_table`](cosim_offline_table.md)（DWSIM 查表）、[`online_step`](cosim_online_step.md)（SSP/FMI + FESTIM 锁步）与 [`parameter_injection`](cosim_parameter_injection.md)（`h2iso` 代理注入） |
| **4. 逆向自持反演与全局敏度碎片化** | $(I_S^{0*}, \mathrm{TBR}_R)$ 联合反演与 Sobol 方差分解常需手写 150–260 行外围脚本，难以复用与审计 | 内置 [双轨逆向优化](inverse_optimization.md)（Track 1 双基解析仅 2 次基仿真 / Track 2 嵌套二分+割线）、`sweep + optimize` 及原生 **SALib** 全局灵敏度原语 |
| **5. 隐性质量漂移与复现治理缺失** | 小时/秒时基混用引发 3600 倍偏差、黑盒协同漏氚、部分工况失败静默绿灯、AI 建模编造变量名 | 显式 `scenario.time_base` 治理、[`OnlineGlobalAuditor`](auditing_and_ontology.md)（`10⁻¹¹ g` 级闭合残差）、`JobExecutionError` 严苛退出码、`model inspect/review` 与 `--diagnose` 四级自愈 |

---

## 3. 前沿演进方向

依托 TRICYS V2.0 的微内核插件总线与 30 概念物理语义本体，平台面向后续研究天然支持三项平滑扩展：

- **动态概率风险与 RAMI 耦合**：接入随机设备故障与非计划停堆模块，量化可用率扰动对自持裕度的统计包络；
- **数据驱动代理模型插件**：将高维组件 FEM/精馏计算封装为在线代理处理器，兼顾精度与长周期吞吐；
- **多堆舰队氚经济推演**：在统一质量守恒审计框架下扩展多堆并网供料与启动氚跨堆调配分析。
