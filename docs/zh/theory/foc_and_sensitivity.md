# 脉冲调度、全局灵敏度与指标后处理理论

真实聚变电站的氚自持评估不仅需要求解稳态或周期脉冲方程，还需要刻画**非周期调试/检修/重启调度（FOC）**、**高维不确定参数空间的全局方差分解（UQ/GSA）**以及**高频脉冲噪声下的工程自持指标提取**。本页系统阐述 TRICYS V2.0 在 `tricys/core/foc.py`、`tricys/core/sampling.py`、`tricys/analysis/salib.py`、`tricys/analysis/metric.py` 与 `tricys/analysis/tritium_cycle.py` 中实现的数学与算法原理。

---

## 1. FOC 非周期脉冲调度编译理论（`tricys/core/foc.py`）

### 1.1 为何连续可用率近似（`AF`）在短滞留场景下会失效

在经典 0D 理论模型中，脉冲与停堆常被等效为平均可用因子 $\mathrm{AF} \in (0, 1]$ 乘以额定燃耗率。然而当任意上游子系统的特征滞留时间与脉冲周期同量级或更短（$\tau_i \lesssim T_{\text{pulse}}$）时——例如 **ARC 液态 FLiBe 包层**（$\tau_1 = 1.25\ \text{h}, T_{\text{pulse}} = 0.5\ \text{h}$）或 **CFEDR 真空抽气系统**（$\tau_{\text{PS}} = 0.17\ \text{h}, T_{\text{pulse}} = 1.67\ \text{h}$）——连续近似会彻底抹平锯齿状瞬态峰谷并低估启停期间的真实启动亏空（在 Layer 2 `Jin 9600 h` 对比中，连续等效近似相对 5,760 精确脉冲引入约 `0.45%` 的倍增时间系统偏移与 `~31 g` 末态偏差）。

### 1.2 声明式 `.foc` DSL 与双策略编译机制

为在不改动 `.mo` 物理模型源码的前提下表达复杂多阶段电厂运行计划（调试爬坡、满功率脉冲、数日计划检修与多轮重启），TRICYS 设计了领域专用调度语言 **FOC（Fusion Operation Cycle）**，支持 `TIME_UNIT`、`TIME_CONVERSION`、`POWER`、`BURN`、`DWELL`、`PULSE` 与嵌套循环 `BEGIN_SCHEDULE ... END_SCHEDULE REPEAT N`。

```mermaid
flowchart LR
    DSL[".foc 运行计划<br>TIME_UNIT / PULSE / DWELL / REPEAT"] --> Parse["词法与时基归一化<br>5 种时间单位 & 显式换算因子"]
    Parse --> S1["策略 A: table (默认)<br>生成 FOC_TablePulse + CombiTimeTable<br>跳变点双时间戳精确方波边沿"]
    Parse --> S2["策略 B: array<br>生成 FOC_ArrayPulse<br>内联 amplitudes[] / durations[] 分段方程"]
    S1 --> Inject["FOCInjectorPlugin 无侵入替换 pulseSource<br>source = table.y[1] * conversion_factor * amplitude_scale"]
    S2 --> Inject
```

| 编译策略 | 生成 Modelica 块 | 数学实现与事件机制 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`table`** *(默认)* | `FOC_TablePulse` | 调用 `Modelica.Blocks.Sources.CombiTimeTable`（`Smoothness.LinearSegments`），在每个相邻功率跳变时刻 $t_k$ 自动插入双行 $(t_k, P_{k-1})$ 与 $(t_k, P_k)$ 触发 DASSL 精确时间事件，并在末段非零时自动补零归位 | 数百至数千段长周期复杂调度（如 Layer 2 Workflow 3 的 295 段 500 h 调度），零编译膨胀 |
| **`array`** | `FOC_ArrayPulse` | 将功率与时长数组直接内联至 Modelica 方程 $\sum_i \mathbb{I}(t \in [T_i, T_{i+1}))\, P_i$ | 段数较少（`< 50` 段）、需完全自包含 `.mo` 归档且无外部表文件依赖的场景 |

- **量纲与燃耗换算契约**：`FOC_TablePulse` 与 `FOC_ArrayPulse` 均内置标准聚变燃耗换算系数 `conversion_factor = 6.3935e-3`（每 MW 聚变热功率对应小时氚燃耗率，即 $1500\ \text{MW} \to 9.59025\ \text{g/h}$）以及全局缩放因子 `amplitude_scale`；支持 `second`、`hour`、`day`、`week`、`year` 五种输入时间单位与命名换算（如 `hour_to_second`），在编译期与 `scenario.time_base` 自动交叉校核防止时基错配。

---

## 2. 统一采样引擎与全局灵敏度分析理论（UQ / GSA）

聚变堆设计参数（`TBR`、$f_b$、$\eta_f$、$f_{\text{DIR}}$、各子系统滞留时间 $\tau_i$ 与提取效率 $\eta_i$）存在显著工程不确定度与非线性交互效应。TRICYS 在 `tricys/core/sampling.py`（`SamplingEngine`）与 `tricys/analysis/salib.py`（`TricysSALibAnalyzer`）中原生集成了四大国际标准统计学采样与灵敏度分析方法，支持 **5 种概率先验分布**（`unif`、`triang`、`norm`、`truncnorm`、`lognorm`）：

### 2.1 四类 GSA / UQ 算法数学原理与选型矩阵

| 方法 (`task.method`) | 数学核心原理 | 输出核心指标 | 仿真采样规模（$D$ 维，基数 $N$） | 适用聚变工程场景 |
| :--- | :--- | :--- | :---: | :--- |
| **Sobol** (`sobol` / `saltelli`) | 基于高维函数方差分解 $V(Y) = \sum_i V_i + \sum_{i<j} V_{ij} + \cdots$，评估单参数主效应与高阶交互效应 | 一阶指数 $S_1 = \frac{V_i}{V(Y)}$；<br>总效应指数 $S_T = 1 - \frac{V_{\sim i}}{V(Y)}$（含置信区间） | $N(D+2)$（一阶）<br>$N(2D+2)$（含二阶 $S_2$） | **定量主效与交互排序**（如定量拆分 `TBR × f_b` 对启动库存的耦合贡献，见[示例 03](../guides/example_03.md)） |
| **Morris** (`morris`) | 一次性局部差分轨道（OAT Elementary Effects）随机遍历参数空间，低成本筛选主导因子 | 均值绝对值 $\mu^*$（总体影响力）；<br>标准差 $\sigma$（非线性与交互强度） | $N(D+1)$ | **高维参数初筛**（$D > 10$ 时快速剔除不敏感子系统参数） |
| **FAST** (`fast`) | 傅里叶振幅灵敏度检验，沿非公度频率空间搜索曲线做傅里叶谱分解 | 一阶主效应 $S_1$ 与总效应 $S_T$ | $N \cdot D$（要求 $N > 4M^2$） | 中高维光滑响应的快速方差分解替代方案 |
| **Latin Hypercube** (`latin` / `lhs`) | 分层等概率拉丁超立方抽样，保证各边际分布均匀覆盖 | 输出分布均值、分位数、置信包络与失效概率 | $N$ | **不确定性前向传播（UQ）**、安全红线超越概率评估 |

- **交互效应判据**：在 Sobol 分析中，若某参数满足 $S_T - S_1 \gg 0$，表明该参数通过与其他子系统参数的强耦合（例如低 $f_b$ 放大长 $\tau_{\text{ISS}}$ 的滞留效应）主导系统方差，此时单纯局部单因素扫参（OFAT）会得出误导性结论。

---

## 3. 脉冲指标滑窗滤波与自持后处理引擎

在脉冲运行下，直接对锯齿状原始曲线提取极小值 $I_{\min}$、倍增时间 $t_d$ 或拐点时间 $t_m$ 可能受到单脉冲高频波动干扰。`tricys/analysis/metric.py` 与 `tricys/analysis/tritium_cycle.py` 提供标准化聚变后处理算子：

1. **物理时窗滑窗平滑（`apply_series_smoothing`）**：允许按物理时间宽度 `smooth_window`（自动除以中位时间步长 $\Delta t_{\text{med}}$ 转换为离散窗口点数）执行居中滑动平均（`mean`）或中值滤波（`median`），在保留长期自持趋势的同时滤除单脉冲锯齿；
2. **时间算子自动量纲缩放（`apply_metric_unit_scaling`）**：对 `doubling_time`、`time_of_turning_point`、`valley_time`、`settling_time` 等 9 类时间算子自动按目标单位（`s`/`min`/`h`/`d`/`yr`）换算；
3. **聚变工程专有后处理体系（`tritium_cycle.py`）**：
   - **子系统达稳铺底时间检测**：识别各工艺单元达到稳态库存 `95%` 与 `99%` 的时间尺度，量化门槛级联延迟；
   - **十节点闭环流平衡证明矩阵（`F01–F10`）**：逐节点核算 `IN`、`OUT` 与 `NET` 平衡，作为工程报告的物理自洽证明表；
   - **关键自持指标提取**：自动导出最小启动赤字 $\Delta I_V = I_S^0 - I_{\min}$、拐点时刻 $t_m$、倍增时间 $t_d$ 与临界增殖裕度 $\text{TBR}_A - \text{TBR}_R$。

---

## 4. 适用假设与局限性声明（Scope & Limitations）

1. **FOC 确定性调度假设**：`.foc` 编译器生成确定性分段功率计划，不内建基于随机故障率（MTBF/MTTR）的蒙特卡洛非计划停机抽样；若需评估随机停机风险，应通过外层批量采样或自定义插件注入多组 `.foc` 场景。
2. **脉冲燃耗线性比例假设**：`FOC_TablePulse` / `FOC_ArrayPulse` 默认采用常值 `conversion_factor = 6.3935e-3`（每 MW 聚变热功率对应小时燃耗率），不动态耦合等离子体剖面变化引起的反应率漂移。
3. **GSA 独立参数先验假设**：SALib 原生 `Sobol`、`Morris` 与 `FAST` 算法假设输入不确定参数之间统计独立；若工程参数存在强相关性（如中子学包层构型同时制约 `TBR` 与热负荷），应在采样前引入联合分布变换或分组敏感性评估。
4. **滑窗滤波相位与极值权衡**：对脉冲曲线启用 `apply_series_smoothing` 可有效抑制单脉冲锯齿，但窗宽过大将削弱真实的短期启动谷底极值 $I_{\min}$；安全裕度验收必须始终保留原始未滤波极值作为保守对照。
