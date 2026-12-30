---
hide:
  - navigation
  - toc
---

<div class="tricys-hero" markdown>

![TRICYS V2.0 Banner](assets/images/tricys_v2_banner.png)

# TRICYS V2.0

<p class="tricys-hero-lead">
面向聚变堆全厂氚燃料循环的开源、模块化、多尺度集成仿真平台。以 <strong>Python 3.10+</strong> 与 <strong>OpenModelica 1.27+</strong> 为全厂系统底座，与 <strong>FESTIM 2.0</strong>、<strong>DWSIM 9.0.5</strong>、<strong><code>h2iso</code></strong> 等专业求解器协同，打通从动态自持设计到全厂质量守恒审计的闭环。
</p>

<div class="tricys-cta" markdown>
[:material-rocket-launch: 5 分钟上手](tutorials/quickstart.md){ .md-button .md-button--primary }
[:material-scale-balance: 领域对比与定位](theory/ecosystem_and_positioning.md){ .md-button }
[:material-check-decagram-outline: 三层 V&V 基准](benchmarks/overview.md){ .md-button }
</div>

</div>

---

## 按角色快速进入

<div class="grid cards" markdown>

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **工程分析人员（Reactor Analyst）**

    ---

    无需修改源码，仅通过声明式 Schema 2.0 YAML 开展全厂参数扫描、FOC 脉冲调度、Sobol 灵敏度与 $(I_S^{0*}, \text{TBR}_R)$ 逆向优化。

    [:octicons-arrow-right-24: 5 分钟最小算例](tutorials/quickstart.md) · [任务选型决策树](guides/index.md) · [Schema 2.0 规约](reference/schema_2_0_spec.md)

-   :material-molecule:{ .lg .middle } **物理与多尺度研究人员（Physics Researcher）**

    ---

    审阅 1:1 对应的控制方程、单位与物性溯源表，或将 **FESTIM 2.0 / TMAP8 / DWSIM / `h2iso` / OpenMC** 耦合接入全厂闭环。

    [:octicons-arrow-right-24: 动力学与求解理论](theory/fuel_cycle_modeling.md) · [物性溯源库](reference/material_properties.md) · [三层 V&V 与 SQA](benchmarks/overview.md)

-   :material-code-braces:{ .lg .middle } **核心与插件开发者（Developer & Agent）**

    ---

    基于三阶段微内核与物理语义总线扩展自定义子系统、后处理插件、协同处理器，或对接 AI Coding Agent 自愈闭环。

    [:octicons-arrow-right-24: AgentSkill](agent_skill/index.md) · [开发者指南](about/developer_guide.md) · [Python API](reference/python_api.md) · [CLI 协议](reference/cli_reference.md)

</div>

---

## TRICYS 解决什么领域痛点？

相比商业闭源软件（EcosimPro、Aspen Plus、Simulink）或单尺度脚本，TRICYS V2.0 聚焦聚变堆燃料循环工程的核心瓶颈（详见 [领域前沿演进与核心痛点](theory/field_landscape.md) 与 [开源生态耦合图谱](theory/ecosystem_and_positioning.md)）：

<div class="grid cards" markdown>

-   :material-lock-open-variant-outline:{ .lg .middle } **打破闭源锁死与环境碎片化**

    ---

    以纯开源 **Modelica 4.0（OpenModelica 1.27）** 结合 **DWSIM 9.0.5 / `h2iso` / FESTIM 2.0** 打包为单一 Linux 容器，消除商业授权与 Windows COM 依赖，支持离线可复现。

-   :material-speedometer:{ .lg .middle } **攻克高频脉冲、大批量扫参与自持参数反演瓶颈**

    ---

    一次编译原生 C 跨工况摊销（`24.9×` 降本）+ 16 行 `.foc` 脉冲调度 DSL；原生支持双轨自持参数求解（联合反演临界需求增殖比 $\mathrm{TBR}_R$ 与 SDS 最小启动库存 $I_S^{0*}$）与大批量并行扫参。

-   :material-layers-triple-outline:{ .lg .middle } **桥接 0D 集总失真与多物理场刚性鸿沟**

    ---

    提供 `online_step`（FESTIM 2.0 锁步）、`offline_table`（DWSIM 9.0.5 查表）与 `parameter_injection`（`h2iso` 代理注入）三大引擎，修正 0D 偏滤器 `41.4×` 低估与精馏滞留失真。

</div>

---

## 文档导航中心

<div class="grid cards" markdown>

-   :material-school-outline:{ .lg .middle } **快速入门**

    ---

    All-in-One 容器部署、5 分钟跑通首个算例、以及 V1 JSON 存量配置的平滑迁移路径。

    [:octicons-arrow-right-24: 环境准备](tutorials/quickstart.md#setup) · [5 分钟上手](tutorials/quickstart.md#quickstart) · [V1→V2 迁移](tutorials/quickstart.md#migration)

-   :material-map-marker-path:{ .lg .middle } **任务指南（12 大工程示例）**

    ---

    按工程目标分组的 Schema 2.0 配置与可运行示例：扫参、Sobol、FOC 脉冲、审计、插件、三大协同与双层优化。

    [:octicons-arrow-right-24: 任务选型决策树](guides/index.md) · [Schema 2.0 配置](guides/schema_configuration.md) · [可视化平台](platform/index.md) · [AgentSkill](agent_skill/index.md)

-   :material-atom:{ .lg .middle } **理论与架构（四栏目 12 篇）**

    ---

    领域定位与生态边界、全厂动力学与双轨优化、三大异构多尺度协同范式、以及微内核与安全自愈工程设计。

    [:octicons-arrow-right-24: 领域前沿](theory/field_landscape.md) · [多尺度协同](theory/cosim/index.md) · [软件工程设计](theory/software_engineering.md)

-   :material-chart-timeline-variant-shimmer:{ .lg .middle } **三层验证与基准（V&V）**

    ---

    Layer 1（DEMO / CFEDR / ARC 文献复现）、Layer 2（四方单次 0D / 三大工作流 / 能力选型）、Layer 3（h2iso / FESTIM / DWSIM 全厂协同）。

    [:octicons-arrow-right-24: 三层 V&V 总览](benchmarks/overview.md) · [四方单次 0D](benchmarks/cross_platform.md) · [工程工作流对标](benchmarks/cross_platform_workflows.md)

-   :material-book-open-page-variant-outline:{ .lg .middle } **协议与 API 参考**

    ---

    机器可读 CLI 协议字典、Schema 2.0 Pydantic 完整规约、自动生成的 Python API 与四级自愈诊断树。

    [:octicons-arrow-right-24: CLI 字典](reference/cli_reference.md) · [Schema 规约](reference/schema_2_0_spec.md) · [Python API](reference/python_api.md)

-   :material-lifebuoy:{ .lg .middle } **排错、发布与社区**

    ---

    高频坑点排查清单、版本发布说明、完整学术 BibTeX 引用目录、PR 贡献规范与 Apache-2.0 开源协议。

    [:octicons-arrow-right-24: 排错手册](reference/troubleshooting.md) · [发布说明](about/changelog.md) · [引用与社区](about/community.md)

</div>

---

!!! info "学术引用与开源协议"
    TRICYS 基于 **Apache-2.0** 协议开源发布（Copyright © 2024–2026 ASIPP）。平台与全部 6 篇 V&V 基准文献的完整 BibTeX 条目及生态参考文献请参阅 [学术引用、贡献与协议](about/community.md)。
