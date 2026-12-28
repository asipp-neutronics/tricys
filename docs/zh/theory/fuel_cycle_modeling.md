# 统一状态空间与三大堆型拓扑

TRICYS 将聚变堆全厂氚燃料循环（Tritium Fuel Cycle, TFC）抽象为覆盖**内部燃料循环、外部燃料循环及水/通风去氚回路**的耦合刚性微分代数方程（DAE）网络。本页详述基于平均停留时间（MRT）的统一状态空间数学模型、显式时基治理契约以及 DEMO / CFEDR / ARC 三大权威堆型拓扑；关于 DASSL 刚性积分与双轨逆向自持优化算法，请继续阅读 [刚性求解与双轨自持逆向优化](inverse_optimization.md)。

---

## 1. 统一状态空间与单向解耦建模

为了同时兼容无持留门槛的线性理论模型与包含分级持留门槛的工程级非线性模型，TRICYS 建立如下四个递进层级的统一状态空间表达：

**1. 拓扑划分与状态空间重排**：将全厂单元划分为 $N$ 个动态库存节点与若干零库存代数流率节点。设储存与输配系统（SDS）独占第 $N$ 个状态 $I_{\mathrm{SDS}}(t) \equiv I_N(t)$，其余 $N-1$ 个具有累积滞留效应的工艺隔室构成前级动态状态向量：

$$\mathbf{x}(t) = [I_1(t), I_2(t), \ldots, I_{N-1}(t)]^{\mathrm T}$$

对加料系统（FS）等响应时间尺度极短的环节，可近似为零库存代数流率节点（如 DEMO 模型共 12 个工艺组件及另列 Plasma 代数节点，取 $N=11$；CFEDR 模型共 19 个节点、FS 为代数节点且 Plasma 保留动态库存，取 $N=18$）。在该解耦拓扑下，供料需求由外部运行计划驱动，**前级动态子系统状态演化不直接依赖 SDS 当前库存**，从而形成清晰的“前级 $\to$ SDS”单向状态依赖结构。

**2. 运行工况驱动与源项线性分离**：引入双开关运行调制函数 $u(t) = u_{\mathrm{pulse}}(t)\, u_{\mathrm{availability}}(t) \in \{0, 1\}$，综合刻画周期脉冲占空比 $\mathrm{DF} = T_{\mathrm{on}} / (T_{\mathrm{on}} + T_{\mathrm{off}})$ 与基于平均无故障/修复时间的可用率因子 $\mathrm{AF} = \mathrm{MTBF} / (\mathrm{MTBF} + \mathrm{MTTR})$。在给定额定燃耗率 $\dot N_0^-$、加料效率 $\eta_f$ 与燃烧份额 $f_b$ 下，瞬时燃耗率、加料供料需求及包层增殖源项可写为：

$$\dot N^-(t) = \dot N_0^- u(t), \qquad Q_{\mathrm{fuel}}(t) = \frac{\dot N_0^-}{\eta_f f_b} u(t), \qquad S_{\mathrm{breed}}(t) = \Lambda \dot N_0^- u(t)$$

其中 $\Lambda$ 为候选氚增殖比，前级外部驱动项按比例分离为 $S_i(t; \Lambda) = (\Lambda b_{\mathrm{breed},i} + b_{\mathrm{fuel},i}) u(t)$。当 $u(t)=0$（停歇或检修）时，外部驱动归零，前级既有库存继续按动力学方程输运、提取与衰变。

**3. 有效可传输库存门槛算子与动态物料衡算**：沿袭 **Abdou et al. (*Fusion Technology* 9, 1986, pp. 250–285)** 奠定的集中参数平均停留时间（Mean Residence Time, MRT）方法，并针对工程单元需维持最低工作持留量方可有效产出的物理机制，定义以最小运行持留库存（持留门槛 $I_{\mathrm{th},i} \ge 0$）为参数的统一截断流出算子：

$$\mathcal H_i(I_i) = \max(0,\, I_i - I_{\mathrm{th},i}), \qquad F_i(t) = \frac{\mathcal H_i(I_i(t))}{\tau_i}$$

当 $I_{\mathrm{th},i} = 0$ 且库存非负时，该关系退化为经典线性滞留时间流出 $I_i / \tau_i$；当 $I_{\mathrm{th},i} > 0$ 时，自然呈现出“冷启动先填充至门槛、越槛后开启有效流出”的分段非线性特征。计入放射性衰变（常数 $\lambda_i$）、非放射性过程损失 $L_i(I_i)$ 以及送往通风去氚系统（VDS）的可回收损失流 $R_i(I_i) = \gamma_i \epsilon_i \mathcal H_i(I_i)/\tau_i$，前级隔室与 SDS 的动力学物料衡算方程分别为：

$$\frac{\mathrm d I_i}{\mathrm dt} = \sum_{j=1}^{N-1} f_{j\to i} F_j + \sum_{j=1}^{N-1} r_{j\to i} R_j - F_i - L_i - \lambda_i I_i + S_i(t; \Lambda)$$

$$\frac{\mathrm d I_{\mathrm{SDS}}}{\mathrm dt} = F_{\mathrm{return}}(t) - Q_{\mathrm{SDS}}(t) - L_{\mathrm{SDS}}(t) - \lambda_{\mathrm{SDS}} I_{\mathrm{SDS}}(t)$$

配合冷启动零初值假设 $I_i(0) = 0\ (i=1,\ldots,N-1)$ 与集中装料初值 $I_{\mathrm{SDS}}(0) = I_S^0 > 0$，完整闭合全厂瞬态演化。

**4. 显式时基治理契约（`scenario.time_base`）**：为根除工程时间单位（小时 $\text{h}$）与国际单位制（秒 $\text{s}$）混用引起的 3600 倍失真，V2.0 规定用户配置界面输入（`startTime`、`stopTime`、`stepSize`）统一采用**小时（`h`）**，底层求解与 HDF5 数据仓储一律采用 **SI 秒（`s`）**，模型内部通过 `time_scale`（`3600.0` 对应秒基模型，`1.0` 对应小时基模型）保持严格量纲自洽（跨基准验证误差 $\mathrm{rtol} \le 10^{-6}$）。

---

## 2. 三大权威堆型物理拓扑

### 2.1 DEMO 理论基准模型（Abdou2021）

面向聚变燃料自持理论验证与确认（V&V），TRICYS 在伴随基准套件 [`tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo`](../benchmarks/abdou_2021_demo.md)（`Abdou2021.mo`）中实现了严格遵循 *Abdou et al., Nucl. Fusion 61 (2021) 013001*（DOI: `10.1088/1741-4326/abbf35`）的 **DEMO 全厂无门槛 12 组件动力学模型**。

![DEMO 12 组件全厂氚燃料循环拓扑结构](../assets/images/demo_fuel_cycle_topology.jpg)

- **12 组件三大循环拓扑（共 $N=11$ 动态库存状态）**：
    - **内部燃料循环主干（514）**：储存与输配系统（511 `SDS`）$\to$ 燃料加料系统（512 `FS`，代数节点）$\to$ 等离子体（513 `Plasma`，代数节点）$\to$ 真空泵组（507 `VP`，$\tau_7 = 0.17\text{ h}$）$\to$ 燃料净化（508 `FCU`，$\tau_8 = 0.33\text{ h}$）$\to$ 同位素分离（509 `ISS`，$\tau_9 = 3.5\text{ h}$）$\to$ 返回 `SDS`，并与废气水去氚单元（510 `EDS/WDS`，$\tau_{10} = 1\text{ h}$）构成往返支路；
    - **包层氚提取外循环（515）**：增殖区包层（501 `BZ`，$\tau_1 = 24\text{ h}$）与氚提取系统（502 `TES`，$\tau_2 = 24\text{ h}$，提取效率 $\eta_2 = 0.95$）双向耦合，提取流送入 `ISS`，另有 $1\%$ 渗透分流进入换热器；
    - **冷却净化外循环（516）**：第一壁（503 `FW`）、偏滤器（504 `DIV`）、换热器（505 `HX`）与冷却剂净化系统（506 `CPS`，$\tau_6 = 240\text{ h}$）构成闭环净化与提取支路；
    - **可用率开关（`AvailabilitySwitch`）**：基于 MTBF/MTTR 调制反应堆可用率因子 $\mathrm{AF}$。
- **核心数学特性**：前级全部采用纯线性滞留流出与比例过程损失（$L_i = \epsilon_i I_i / \tau_i$，$R_i = 0$），**前级持留门槛向量严格为零（$\mathbf{I}_{\mathrm{th}} = \mathbf{0} \in \mathbb{R}^{10}$）**；系统状态转移矩阵 $\mathbf{A}$ 具有非负非对角元，构成标准 **Metzler 矩阵**。
- **典型连续基准工况**：$P_{\mathrm{fus}} = 3000\text{ MW}$（$\dot N_0^- \approx 19.125\text{ g/h}$）、$f_b = 0.015$、$\eta_f = 0.25$（$\eta_f f_b = 0.00375$），对应额定供料需求 $Q_0 = 5100\text{ g/h}$；在储备时间 $t_r = 24\text{ h}$、故障份额 $q = 0.25$ 下应急储备阈值为 $I_r = 30600\text{ g}$，倍增目标 $t_d = 43830\text{ h}$（5 年），衰变常数 $\lambda_T = 6.422 \times 10^{-6}\text{ h}^{-1}$。
- **全局连续闭环质量守恒核验**：顶层模型内置积分状态实时计算全厂总存量 $I_{\mathrm{plant}}(t)$ 与守恒残差：

$$R_{\mathrm{plant}}(t) = \left| I_{\mathrm{plant}}(t) - \left( I_S^0 + Q_{\mathrm{breed}}(t) - Q_{\mathrm{burn}}(t) - Q_{\mathrm{decay}}(t) - Q_{\mathrm{loss}}(t) \right) \right|$$

---

### 2.2 CFEDR 工程基准模型（Jin2026_CFEDR）

面向聚变工程实验堆/示范堆的系统级动态评估与自持边界分析，TRICYS 基于 *Jin et al., Fusion Eng. Des. 228 (2026) 115766*（DOI: `10.1016/j.fusengdes.2026.115766`）构建了 **CFEDR 19 节点分级持留门槛动态模型**。

![CFEDR 19 节点工艺拓扑与分级持留门槛示意](../assets/images/cfedr_19node_topology.jpg)

- **19 节点拓扑与分级持留门槛体系（共 $N=18$ 动态库存状态）**：
    - 在 18 个传统燃料循环子系统基础上扩展吹扫气回路 **`TES_gas`**（节点 619，$\tau = 21.6\text{ h}$）；加料系统 `FS`（601）采用零库存代数关系（从 `SDS` 抽取 $(1+\epsilon_{\mathrm{FS}})Q$ 计入加料损耗），`Plasma`（615，$\tau = 1/720\text{ h}$）保留动态库存状态，分离 `SDS`（612）后前级动态状态共 17 个。
    - **直通内循环（DIR）**：`TEP`（603）有效流出的 **85%** 直接旁路返回 `SDS`（612），仅 **15%** 送往 `I-ISS`（611），极大削减了主循环滞留库存规模。
    - **分级最小运行持留门槛**：8 个前级工艺单元设置非零门槛以表征启动建压与吸附死区（前级 17 个动态态门槛总和 $\sum_{i=1}^{17} I_{\mathrm{th},i} = 1390\text{ g}$，无穷范数 $h_{\max} = 640\text{ g}$；在 [JIN2026.mo](../benchmarks/jin_2026_cfedr.md) 显式包含供料节点 `FS` 门槛 `32.5 g` 时全厂合计 `1422.5 g`）：

| 节点编号与实例 | 工艺单元名称 | 滞留时间 $\tau_i$ ($\text{h}$) | 持留门槛 $I_{\mathrm{th},i}$ ($\text{g}$) | 关键耦合/损失说明 |
| :--- | :--- | ---: | ---: | :--- |
| `602 ps` | 真空抽气系统 (`PS`) | 0.17 | **640** | 全厂最大持留门槛，主导冷启动抽气滞留 |
| `611 i_iss` | 内部同位素分离 (`I-ISS`) | 6.00 | **300** | 接收 `TEP` 15% 分流并进行同位素精馏 |
| `609 cps_pfc` | PFC 冷却净化 (`CPS_PFC`) | 48.00 | **200** | 汇集第一壁与偏滤器双冷却水回路（`607`/`608`） |
| `610 tes` | 氚提取系统 (`TES`) | 12.00 | **200** | 耦合包层增殖区 `BZ` 与吹扫气 `TES_gas` |
| `613 o_iss` | 外部同位素分离 (`O-ISS`) | 6.00 | **20** | 处理 `CPS_PFC`、`CPS_BZ`、`TES` 及 `WDS` 外循环 |
| `604 fw` / `605 div` | 第一壁 (`FW`) / 偏滤器 (`DIV`) | 0.28 | **10** / **10** | 含壁面滞留与热负荷向冷却回路传质 |
| `614 wds` | 水除氚系统 (`WDS`) | 48.00 | **10** | 接收来自 `VDS`（618）的厂房回收渗漏流 |

- **典型脉冲工程基准工况**：以 $1500\text{ MW}$、$\mathrm{DF} = 0.90$ 脉冲运行工况（单脉冲燃烧 $1.5\text{ h}$、停歇 $1/6\text{ h}$、周期 $5/3\text{ h} = 6000\text{ s}$，$f_b = 0.05$，$\eta_f = 0.50$）为例，标称燃耗率 $\dot N_0^- = 9.59025\text{ g/h}$，供料需求 $Q_0 \approx 383.6\text{ g/h}$，对应储备阈值 $I_r \approx 2302\text{ g}$。

---

### 2.3 ARC 液态 FLiBe 与膜分离基准模型（Meschini2023_ARC）

与上述固态包层示范堆形成鲜明物理对照，TRICYS 在伴随基准套件 [`tricys_benchmarks/reference_paper_benchmarks/meschini2023_arc`](../benchmarks/meschini_2023_arc.md)（`Meschini2023.mo`）中实现了严格遵循 *Meschini et al., Nucl. Fusion 63 (2023) 126005*（DOI: `10.1088/1741-4326/acf3fc`）的 **11 隔室紧凑高场 ARC 级液态 FLiBe 模型**。

![ARC 11 隔室液态 FLiBe 与膜分离燃料循环拓扑结构](../assets/images/arc_11node_topology.png)

- **11 隔室三大耦合回路（共 $N=11$ 动态库存状态 + 代数等离子体驱动节点）**：
    - **内部燃料循环与 50% 直通内循环（DIR）**：储存与输配系统（`10 Storage`）直接向代数等离子体节点（`Plasma`）供料 $q_{\mathrm{fuel}} = q_{\mathrm{burn}} / \mathrm{TBE}$，排灰气进入真空泵组（`7 Vacuum`，$\tau_7 = 600\text{ s}$）；其出流的 **50%**（`f_DIR = 0.50`）直接旁路返回 `Storage`（同时绕过 `FCU` 与 `ISS`），其余 **50%** 经燃料杂质净化（`8 FCU`，$\tau_8 = 585\text{ s}$）进入同位素分离系统（`9 ISS`，$\tau_9 = 22815\text{ s} \approx 6.34\text{ h}$），`ISS` 90% 返回 `Storage`、10% 与除氚系统（`6 DS`，$\tau_6 = 3600\text{ s} = 1.0\text{ h}$）构成往返支路；
    - **液态 FLiBe 增殖与膜提氚外循环**：液态 FLiBe 增殖区（`1 BZ`，$\tau_1 = 4500\text{ s} = 1.25\text{ h}$，较 DEMO 的 `24 h` 缩短近 20 倍）全部出流送入氚提取系统（`2 TES`，$\tau_2 = 24\text{ h}$，提取效率 $\eta_2 = 0.70$）；已提取的 `70%` 含氚气流进入第 11 隔室**氚分离膜（`11 TSM`，真空渗透膜，$\tau_{11} = 100\text{ s}$）**并 **100% 直接返回 `Storage`**，彻底绕过慢滞留的 `ISS`；
    - **液态 FLiBe 冷却与换热回路**：由于液态 FLiBe 在 ARC 中同时承担增殖剂与主冷却剂职能，离开 `TES` 的未提取 `30%` 含氚熔盐流经换热器（`5 HX`，$\tau_5 = 1000\text{ s}$）后按 `33% / 33% / 33.99%` 分流回注 `BZ`、第一壁（`3 FW`，$\tau_3 = 1000\text{ s}$）与偏滤器（`4 DIV`，$\tau_4 = 1000\text{ s}$）；`FW` 与 `DIV`（另接收 $10^{-4} q_{\mathrm{fuel}}$ 壁注入）出流直接汇回 `BZ`，仅 $f_{\mathrm{HX,DS}} = 10^{-4}$ 经换热器渗透分流至 `DS`。
- **11 个动态隔室核心参数（`Meschini2023.Baseline`）**：

| 隔室编号与实例 | 工艺单元名称 | 滞留时间 $\tau_i$ | 非放射性损失 $\epsilon_i$ | 关键分流与物理角色 |
| :--- | :--- | ---: | ---: | :--- |
| `1 comp1_BZ` | 液态 FLiBe 增殖区 (`BZ`) | `4500 s` (`1.25 h`) | $10^{-4}$ | 汇集中子增殖、FW/DIV 回流与 `HX` 33% 分流，稳态存量仅 `~4.66 g` |
| `2 comp2_TES` | 氚提取系统 (`TES`) | `86400 s` (`24 h`) | $10^{-4}$ | 提取效率 $\eta_2 = 70\%$ 送往 `TSM`，其余 `30%` 进入 `HX` |
| `3 comp3_FW` / `4 comp4_DIV` | 第一壁 (`FW`) / 偏滤器 (`DIV`) | `1000 s` (`0.28 h`) | `0` | 接收 $10^{-4}$ 壁注入与 `HX` 冷却分流（`33%` / `33.99%`），直回 `BZ` |
| `5 comp5_HX` | 换热器 (`HX`) | `1000 s` (`0.28 h`) | $10^{-4}$ | 向 `BZ`/`FW`/`DIV` 分配冷却熔盐，渗透分流 $10^{-4}$ 送往 `DS` |
| `6 comp6_DS` | 除氚系统 (`DS`) | `3600 s` (`1.0 h`) | $10^{-4}$ | 接收 `ISS` 10% 与 `HX` $10^{-4}$ 来流，处理后 100% 返回 `ISS` |
| `7 comp7_Vacuum` | 真空泵组 (`VP`) | `600 s` (`0.17 h`) | $10^{-4}$ | 50% 经 `DIR` 直返 `Storage`，50% 进入 `FCU` |
| `8 comp8_FCU` | 燃料杂质净化 (`FCU`) | `585 s` (`0.16 h`) | $10^{-4}$ | 净化非直通排灰气并全部送往 `ISS` |
| `9 comp9_ISS` | 同位素分离系统 (`ISS`) | `22815 s` (`6.34 h`) | $10^{-4}$ | 全厂主滞留节点（稳态 `~333.1 g`），90% 返回 `Storage`、10% 送 `DS` |
| `10 comp10_Storage` | 储存与输配系统 (`Storage`) | —（累积储罐） | `0` | 初始装填 $I_{10}(0) = 1140\text{ g}$，汇集 `ISS`、`DIR` 与 `TSM` 三路回流 |
| `11 comp11_TSM` | 氚分离膜 (`TSM`) | `100 s` (`0.028 h`) | $10^{-4}$ | 真空渗透膜，接收 `TES` 70% 提纯流并 100% 直返 `Storage` |

- **核心数学特性与脉冲-等效混合基准工况**：
    - **零门槛线性系统**：全厂 11 个隔室持留门槛均为 `0 g`（$h_{\max} = 0$），与 Track 1 双基解析法及 Track 2 嵌套二分法互验完全兼容；全厂含统一放射性衰变 $\lambda_T = 6.418 \times 10^{-6}\ \text{h}^{-1}$ 并实时校核质量守恒残差。
    - **标称参数与脉内锯齿耦合**：额定燃耗率 $\dot N_0^- = 3.2364\ \text{g/h}$（`8.99e-7 kg/s`），综合燃烧效率 $\mathrm{TBE} = f_b \eta_f = 0.025$（峰值供料需求 $Q_0 = 129.46\ \text{g/h}$），$\mathrm{TBR} = 1.067$，$\mathrm{AF} = 0.75$；前 20 天（`0–480 h`）以周期 $T_{\mathrm{pulse}} = 0.5\ \text{h}$（`1800 s`）、占空比 `0.75` 精确积分 960 个脉冲（因液态 FLiBe 滞留时间 $\tau_1 = 1.25\ \text{h}$ 与脉冲周期同量级，包层呈现显著脉内锯齿振荡，详见 [FOC 脉冲调度与全局灵敏度](foc_and_sensitivity.md)），`480 h` 后切换为等效连续 $\mathrm{AF} = 0.75$ 积分至 3 年（启动亏空 `442.72 g`、拐点 `4.39 d`、倍增时间 `1.411 yr`）。

### 三大权威堆型特征对照

| 典型堆型基准 | 包层介质与拓扑 | 门槛状态 | 关键物理主导特征 | 推荐逆向求解轨道 |
| :--- | :--- | :---: | :--- | :---: |
| **DEMO (Abdou 2021)** | 固态/通用 12 隔室（`3 GW`） | 无门槛（$h_{\max} = 0$） | 长滞留 `BZ/TES (24 h)`、`CPS (240 h)`，Metzler 线性系统 | **Track 1**（双基解析直解） |
| **CFEDR (Jin 2026)** | 19 节点脉冲 + 85% DIR（`1.5 GW`） | 分级门槛（$h_{\max} = 640\text{ g}$） | 门槛填满-溢出级联延迟 + 高频脉冲事件 | **Track 2**（嵌套二分+割线） |
| **ARC (Meschini 2023)** | 液态 FLiBe + TSM 膜 + 50% DIR（11 隔室） | 无门槛（$h_{\max} = 0$） | 短滞留液态包层（`1.25 h`）+ TSM 绕过 ISS + 脉冲-等效混合驱动 | **Track 1 / Track 2** 互验 |

---

## 3. 适用假设与局限性声明（Scope & Limitations）

1. **空间零维与瞬时混合假设**：各工艺隔室采用集总平均滞留时间 $\tau_i$ 表征，默认隔室内气体/液体瞬时均匀混合，**不直接分辨部件内部空间浓度梯度、壁面深层缺陷陷阱或两相传质阻滞**；若需高保真部件响应，须通过 [多尺度联合仿真](cosim/index.md) 耦合 FESTIM / DWSIM / `h2iso`。
2. **同位素效应与化学形态简化**：纯 0D 原子流模型默认按氚元素质量守恒追踪，不显式分辨 $\text{H}_2/\text{HD}/\text{HT}/\text{D}_2/\text{DT}/\text{T}_2$ 分子平衡或同位素扩散动力学差异（完整 6 组分分子平衡需接入 [`parameter_injection` (`h2iso`)](cosim_parameter_injection.md) 或 [`offline_table` (DWSIM)](cosim_offline_table.md)，详见 [单位制与多同位素规范](../reference/units_and_nomenclature.md)）。
3. **辐照缺陷动态演化与随机设备失效**：当前 0D 基准假设确定性运行计划（周期脉冲或 `.foc` 调度）与常值工艺效率，未内建随中子通量动态演化的辐照陷阱密度或蒙特卡洛随机故障停机模型。
