# 刚性求解与双轨自持逆向优化

在 [统一状态空间与三大堆型拓扑](fuel_cycle_modeling.md) 的物理方程基础上，本页深入解析 TRICYS V2.0 的**跨数量级刚性 DAE 正向积分机制**以及面向 $(I_S^{0*}, \mathrm{TBR}_R)$ 联合反演的**双轨自适应逆向优化引擎**。

---

## 1. DASSL 刚性正向求解与预编译并发机制

聚变氚燃料循环呈现出极强的**多时间尺度刚性（Stiffness）**：最快的等离子体特征时间仅 $\tau_{\mathrm{plasma}} = 1/720\text{ h} \approx 5\text{ s}$，真空泵约 $0.17\text{ h}$，冷却净化跨度达 $48\sim 240\text{ h}$，而氚衰变时间常数长达 $1.56 \times 10^5\text{ h}$（横跨近 9 个数量级）。同时，高频脉冲开关 $u_{\mathrm{pulse}}(t)$ 与分段门槛算子 $\mathcal H_i(I_i) = \max(0, I_i - I_{\mathrm{th},i})$ 在切换与越槛瞬间会引发流率导数跳变。

TRICYS 正向仿真引擎围绕以下两项机制实现高精度高吞吐求解：

- **自适应变阶隐式 BDF 求解（DASSL）**：默认调用 OpenModelica 编译内置 **DASSL**（1–5 阶向后差分公式微分代数方程求解器），通过自适应步长收缩与根寻找事件指示函数精确锁定脉冲边沿及跨门槛事件点（搜索级容差 $10^{-8}$，高精回代级容差可达 $10^{-9} \sim 10^{-10}$），并支持按需切换 `ida`、`cvode` 或 `rungekutta`。
- **预编译二进制并发覆盖（`StandardSimulationEngine`）**：在 `sweep`、`sensitivity` 及多轮逆向寻优任务中，仅需一次将 `.mo` 编译为本地二进制可执行程序（`.exe` + `_init.xml`），后续所有工况均在隔离沙箱内通过 `-override` / `-overrideFile` 与 `variableFilter` 并发调用预编译二进制（`run_fast_subprocess_job`），跨批量摊销编译耗时（[Layer 2 基准](../benchmarks/cross_platform_workflows.md) 实测 `24.9×` 均摊降本）。

---

## 2. 双轨自适应自持逆向求解架构

在聚变堆工程设计中，需要在给定工况下联合最小化初始启动装料量 $I_S^0$ 与候选氚增殖比 $\Lambda$：

$$\min_{(I_S^0,\, \Lambda) \in \mathcal F} \left( I_S^0,\ \Lambda \right)$$

其中可行集 $\mathcal F$ 严格受限于两项核心工程约束及各隔室非负物理边界：

- **全过程安全储备约束**：$\min_{t \in [0, t_d]} I_{\mathrm{SDS}}(t; I_S^0, \Lambda) \ge I_r$，其中 $I_r = \frac{\dot N_0^-}{\eta_f f_b} t_r q$，外层储备残差记为 $R_{\mathrm{out}} = I_{\mathrm{SDS}}^{\min} - I_r$；
- **终点倍增目标约束**：$I_{\mathrm{SDS}}(t_d; I_S^0, \Lambda) = 2 I_S^0$（保留初始装料并净倍增一倍），内层倍增残差记为 $R_{\mathrm{in}} = I_{\mathrm{SDS}}(t_d) - 2 I_S^0$；
- **工程参考衍生量**：同步输出扣除储备余量后的净启动装料量 $I_{S,\mathrm{net}}^0 = I_S^{0*} - I_r$，供中子学设计与充装校验评估 $\mathrm{TBR}_A \ge \mathrm{TBR}_R$。

### 2.1 门槛无穷范数双轨自适应分流机制

在建模确认适用类别（前级不依赖 SDS 当前库存、增殖比线性进入包层源项）后，引擎构造前级动态隔室的持留门槛向量 $\mathbf I_{\mathrm{th}} = [I_{\mathrm{th},1}, \ldots, I_{\mathrm{th},N-1}]^{\mathrm T}$，并以其**无穷范数**作为双轨分流判据：

$$h_{\max} = \|\mathbf I_{\mathrm{th}}\|_\infty = \max_{1 \le i \le N-1} |I_{\mathrm{th},i}|$$

```mermaid
flowchart TD
    In["输入模型配置、工况运行计划、t_r / q / t_d"] --> Check["计算储备阈值 I_r 与前级门槛向量无穷范数 h_max"]
    Check --> Branch{"h_max == 0 ?<br>(适用模型类别内)"}
    Branch -- "是 (无门槛线性系统, 如 DEMO)" --> T1["Track 1: 双基函数预积分 + 闭式映射 + 时域极值直解<br>(仅需 2 次预积分 + 1 次回代)"]
    Branch -- "否 (含分段持留门槛, 如 CFEDR)" --> T2["Track 2: 保留门槛动态嵌套区间搜索<br>(外层库存 + 内层热启动匹配 + 割线插值)"]
    T1 --> Verify["完整精度参数独立回代核验<br>(检查 R_out、R_in 与全厂质量平衡)"]
    T2 --> Verify
    Verify --> Out["输出 (I_S^{0*}, TBR_R)、I_S_net^0 及完整验证摘要"]
```

在源码实现（`tricys/analysis/optimizer.py` `OptimizationEngine.execute_tasks`）中，配置 `track: "auto"` 会自动检测模型线性度、持留门槛及 CFEDR 特征，在 `DualBasisOptimizer`（Track 1）与 `NestedBisectionOptimizer`（Track 2）之间智能路由；单一参数寻优（如固定 $I_S^0$ 反求 `Required_TBR`）则调用 `BisectionOptimizer`。当设定搜索上界内仍无法满足倍增或储备约束时，引擎诚实返回不可行标记（`Required_TBR = inf` 或区间边界截断，参见 [示例 04](../guides/example_04.md) 与 [示例 12](../guides/example_12.md)）。

---

### 2.2 Track 1 解析逆向求解：双基函数预积分—闭式映射—极值直解（`DualBasisOptimizer`）

当 $h_{\max} = 0$ 时（如 DEMO、ARC 基准模型），前级方程可写为线性定常矩阵驱动系统 $\frac{\mathrm d \mathbf x}{\mathrm dt} = \mathbf A \mathbf x + (\Lambda \mathbf b_{\mathrm{breed}} + \mathbf b_{\mathrm{fuel}}) u(t)$（$\mathbf x(0)=\mathbf 0$，且 $\mathbf A$ 为非负非对角元的 Metzler 矩阵），SDS 满足线性初值衰减与回流关系 $\frac{\mathrm d I_{\mathrm{SDS}}}{\mathrm dt} + \lambda_{\mathrm{eff}} I_{\mathrm{SDS}} = \mathbf c^{\mathrm T}\mathbf x - q_0 u(t)$。基于线性叠加定理，`DualBasisOptimizer`（`tricys/analysis/dual_basis.py`）通过四个确定性步骤解析求解：

**步骤 A1 — 两次基准预积分与双基响应剥离**：在保持工况与物理参数完全一致、前级零初值条件下仅调用 **2 次正向 DASSL 仿真**，将任意 $(I_S^0, \Lambda)$ 下的 SDS 轨迹精确分解为：

$$I_{\mathrm{SDS}}(t; I_S^0, \Lambda) = I_S^0 e^{-\lambda_{\mathrm{eff}} t} + \Lambda\, \Phi_{\mathrm{breed}}(t) + \Phi_{\mathrm{burn}}(t)$$

- **纯消耗基 $\Phi_{\mathrm{burn}}(t) = I_{\mathrm{SDS}}(t; 0, 0)$**：令 $I_S^0 = 0, \Lambda = 0$ 运行第 1 次仿真，捕捉零装料零增殖下由供料驱动引发的带符号基础亏缺轨迹；
- **单位增殖基 $\Phi_{\mathrm{breed}}(t) = I_{\mathrm{SDS}}(t; 0, 1) - I_{\mathrm{SDS}}(t; 0, 0)$**：令 $I_S^0 = 0, \Lambda = 1$ 运行第 2 次仿真，对齐时间网格后作差剥离单位 TBR 激励下的全厂循环滞留回流响应。

**步骤 A2 — 终点倍增闭式映射与单调性证明**：利用保形分段三次插值（`PchipInterpolator` / `CubicSpline`）提取终点 $t_d$ 处的响应值，代入 $I_{\mathrm{SDS}}(t_d) = 2 I_S^0$ 当 $\Phi_{\mathrm{breed}}(t_d) > 0$ 时得解析闭式映射：

$$\Lambda^*(I_S^0) = \frac{\left(2 - e^{-\lambda_{\mathrm{eff}} t_d}\right) I_S^0 - \Phi_{\mathrm{burn}}(t_d)}{\Phi_{\mathrm{breed}}(t_d)}, \qquad \frac{\mathrm d \Lambda^*}{\mathrm d I_S^0} = \frac{2 - e^{-\lambda_{\mathrm{eff}} t_d}}{\Phi_{\mathrm{breed}}(t_d)} > 0$$

严格正导数表明：沿倍增匹配分支缩小启动库存会同步严格降低需求增殖比，因此两项设计目标可同时通过最小化可行初始库存而**共同达到全局最小**。

**步骤 A3 — 消元降维与时域极值直解**：将 $\Lambda^*(I_S^0)$ 代回轨迹表达式消去增殖比，化为仅含单变量 $I_S^0$ 的时变仿射形式 $I_{\mathrm{SDS}}\bigl(t; I_S^0, \Lambda^*(I_S^0)\bigr) = I_S^0 \Psi(t) + \Omega(t)$，其中无量纲核函数 $\Psi(t)$ 与偏移项 $\Omega(t)$ 为：

$$\Psi(t) = e^{-\lambda_{\mathrm{eff}} t} + \frac{2 - e^{-\lambda_{\mathrm{eff}} t_d}}{\Phi_{\mathrm{breed}}(t_d)} \Phi_{\mathrm{breed}}(t), \qquad \Omega(t) = \Phi_{\mathrm{burn}}(t) - \frac{\Phi_{\mathrm{burn}}(t_d)}{\Phi_{\mathrm{breed}}(t_d)} \Phi_{\mathrm{breed}}(t)$$

由于 $\mathbf A$ 为 Metzler 矩阵且驱动非负，必然有 $\Phi_{\mathrm{breed}}(t) \ge 0$，进而保证了核函数的全时域严格正性 $\Psi(t) \ge e^{-\lambda_{\mathrm{eff}} t} > 0$。据此，全过程安全储备不等式 $I_S^0 \Psi(t) + \Omega(t) \ge I_r$ 可直接除过正核函数，转化为初始启动库存的全局逐时刻解析下界：

$$I_{S,\mathrm{grid}}^0 = \max_{m=0,\ldots,M} \frac{I_r - \Omega(t_m)}{\Psi(t_m)}, \qquad m^* \in \arg\max_m \frac{I_r - \Omega(t_m)}{\Psi(t_m)}$$

同时支持可选的三点局部二次顶点插值精修（Subgrid Refinement）消除步长离散误差，或采用内存向量化一维代数二分模式（`mode: "bisection"`，无任何外部进程开销）。

**步骤 A4 — 闭式回算与完整精度独立回代**：将候选库存回代 $\Lambda^*(I_S^0)$ 一步求得 $\Lambda_{\mathrm{candidate}}$，再以更高输出密度与更紧积分容差执行 1 次独立正向回代，精确验收储备残差、倍增残差及全厂质量平衡残差。

---

### 2.3 Track 2 数值逆向求解：含门槛嵌套区间搜索（`NestedBisectionOptimizer` & `BisectionOptimizer`）

当 $h_{\max} > 0$ 时（如 CFEDR 模型），分段门槛导致前级矩阵非线性，但只要前级不依赖 SDS 当前库存、SDS 自身初值响应呈线性衰减，SDS 轨迹仍可写为初值项与非线性前级回流项之和：

$$I_{\mathrm{SDS}}(t; I_S^0, \Lambda) = e^{-\lambda_{\mathrm{eff}} t} I_S^0 + G(t; \Lambda)$$

若 $G(t_d; \Lambda)$ 关于 $\Lambda$ 连续严格递增且 $G(t; \Lambda)$ 在时域内非递减，则仍存在唯一且随 $I_S^0$ 单调递增的倍增匹配分支 $\Lambda^*(I_S^0)$，从而在保留所有分段规则与脉冲事件的前提下，通过**外层储备搜索—内层倍增匹配**的嵌套机制联合求解（对应流程步骤 B1–B4a）：

- **物理感知初始搜索区间构建（B1）**：下界直接锚定应急储备阈值 $I_r$；上界可结合前级门槛总和及标称周转库存估计 $I_{\mathrm{high,est}}^0 = I_r + \sum_{i=1}^{N-1} I_{\mathrm{th},i} + \beta \sum_{i=1}^{N-1} \dot m_{i,\mathrm{nom}} \tau_i$，并在搜索启动前检查两端点的夹根有效性。
- **内层终点倍增匹配与窄带热启动（B3 & B4）**：对外层试探点 $I_{\mathrm{trial}}^0$，内层以 $R_{\mathrm{in}} = I_{\mathrm{SDS}}(t_d) - 2 I_{\mathrm{trial}}^0$ 为目标匹配增殖比；后续外层迭代自动继承上一轮收敛的 $\Lambda^{*(k)}$ 构造窄带热启动区间 $\bigl[\Lambda^{*(k)} - \Delta\Lambda_k,\, \Lambda^{*(k)} + \Delta\Lambda_k\bigr] \cap \mathcal D_\Lambda$（如 $\pm 0.01$）并按需局部扩张，显著削减内层重复试探次数。
- **区间内割线插值组合加速（B4a）**：当有效夹根区间宽度收窄至设定阈值且端点残差严格异号时，采用割线插值候选生成与二分中点回退相结合的策略实现超线性逼近。
- **两级独立回代与可行侧验收**：搜索收敛后对根候选执行高精回代，进一步从非负储备裕量集合中选择最小库存可行侧候选，以更紧积分容差（如 $10^{-10}$）与更密采样核验全厂 19 个节点库存非负性及闭环质量守恒。

---

### 2.4 双轨求解特性与典型基准对比实测

| 比较维度 | Track 1（解析双基轨道 · DEMO） | Track 2（含门槛嵌套轨道 · CFEDR） |
| :--- | :--- | :--- |
| **源码引擎** | `DualBasisOptimizer` (`tricys/analysis/dual_basis.py`) | `NestedBisectionOptimizer` (`tricys/analysis/optimizer.py`) |
| **动态状态与门槛** | $N=11$（前级 10），$h_{\max} = 0\text{ g}$ | $N=18$（前级 17），$h_{\max} = 640\text{ g}$（前级总门槛 $1390\text{ g}$） |
| **运行与工况特征** | $3000\text{ MW}$ 连续运行（$\mathrm{AF}=1$，$I_r = 30600\text{ g}$） | $1500\text{ MW}$ 脉冲运行（$\mathrm{DF}=0.90$，$I_r \approx 2302\text{ g}$） |
| **核心算法策略** | 2 次基准预积分 + 闭式映射 + 时域极值直解 | 嵌套区间二分 + 窄带热启动 + 区间内割线插值 |
| **正向仿真调用数** | **恒定 3 次**（2 次预积分 + 1 次独立回代） | **61 次**（59 次嵌套搜索 + 2 级独立回代） |
| **求解结果示例** | $I_S^{0*} \approx 54.55\text{ kg}$，$I_{S,\mathrm{net}}^0 \approx 23.95\text{ kg}$，$\mathrm{TBR}_R \approx 1.213$ | $I_S^{0*} \approx 5.79\text{ kg}$，$I_{S,\mathrm{net}}^0 \approx 3.49\text{ kg}$，$\mathrm{TBR}_R \approx 1.033$ |
| **独立回代验证精度** | 储备/倍增残差 $\sim 10^{-5}\text{ g}$，最大质量残差 $\approx 5.56 \times 10^{-8}\text{ g}$ | 可行侧储备裕量 $+4.31 \times 10^{-5}\text{ g}$，最大质量残差 $\approx 1.77 \times 10^{-5}\text{ g}$ |

!!! note "口径与时间单位提醒"
    上表 DEMO 与 CFEDR 两例对应不同功率规模、直通内循环配置（0% vs 85% DIR）与加料效率口径，各自数据用于说明对应轨道的计算过程与回代精度；跨算法公平耗时对照详见 [三大工程工作流对标](../benchmarks/cross_platform_workflows.md)。此外，`tricys/analysis/dual_basis.py` 解析部分的时间单位统一为**小时（`h`）**，衰变常数 $\lambda_{\mathrm{eff}}$ 单位严格为 `1/h`（默认 `6.422e-6` $\text{h}^{-1}$）。

---

## 3. 适用假设与局限性声明（Scope & Limitations）

1. **Track 1 双基解析轨道的前提条件**：`DualBasisOptimizer` 严格要求前级持留门槛向量 $\mathbf{I}_{\mathrm{th}} = \mathbf{0}$、前级动力学不依赖 SDS 当前库存且 $\Lambda$ 线性进入增殖源项；含非零持留门槛或非线性反馈的拓扑必须使用 Track 2（`track: "auto"` 将自动降级路由）。
2. **Track 2 搜索区间覆盖边界**：当实际最优解超出用户配置的 `tbr_bounds` 或 `inventory_bounds` 时，二分/割线搜索不会强行外推，而是显式返回 `inf` 或边界告警，需在配置中适当放宽边界后重算（参见 [Abdou2021_DEMO Track 2 边界验证](../benchmarks/abdou_2021_demo.md)）。
3. **非单调异常反馈拓扑**：若用户自定义模型引入了“SDS 库存越低则自动降功率或关停提氚”的双向非线性闭环控制，单向解耦假设不再成立，应改用常规正向扫参或代理优化。
