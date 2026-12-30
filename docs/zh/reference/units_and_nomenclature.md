# 单位制、物理常量与多同位素命名规范

为消除聚变堆氚燃料循环跨团队与跨尺度协同中的量纲与符号歧义，TRICYS V2.0 全站文档、配置契约与基准报告严格执行以下单位制、物理常量及化学形态命名规范。

---

## 1. 单位制与时间/氚量换算基准

### 1.1 平台层时间基准契约（`scenario.time_base`）

| 层次 | 强制单位 | 换算与治理规则 |
| :--- | :---: | :--- |
| **用户配置层（Schema 2.0 YAML）** | **`h`**（小时） | `startTime`、`stopTime`、`stepSize` 统一以小时输入 |
| **底层求解与 HDF5 存储层** | **`s`**（SI 秒） | `time_base: "second"` 时自动将配置时间 `× 3600` 传入 OMC；历史小时模型设 `time_base: "hour"` 1:1 透传 |
| **解析双基引擎（`dual_basis.py`）** | **`h` / `1/h`** | 内部解析时间轴统一为小时，`lambda_decay` 严格采用 `1/h` |

### 1.2 聚变领域特有量纲与标准物理常量

| 物理量 / 维度 | 符号 | 标准取值与精确换算关系 | 备注 / 溯源 |
| :--- | :---: | :--- | :--- |
| **时间尺度换算** | $\text{s},\ \text{h},\ \text{d},\ \text{yr},\ \text{FPY}$ | $1\ \text{h} = 3600\ \text{s}$；$1\ \text{d} = 24\ \text{h} = 86400\ \text{s}$；$1\ \text{yr} = 365.25\ \text{d} = 8766\ \text{h}$；$\text{FPY} = \text{AF}\cdot\text{DF}\cdot\text{calendar yr}$ | 严禁混用日历年（calendar yr）与满功率年（FPY） |
| **氚原子 / 分子摩尔质量** | $M_{\text{T}},\ M_{\text{T}_2}$ | $M_{\text{T}} = 3.016049\ \text{g/mol}$；$M_{\text{T}_2} = 6.032098\ \text{g/mol}$ | `1 mol T₂ 当量 = 6.0321 g(T)` |
| **氚半衰期与衰变常数** | $T_{1/2},\ \lambda_{\text{T}}$ | $T_{1/2} = 12.32\ \text{yr}$；$\lambda_{\text{T}} = 1.7828 \times 10^{-9}\ \text{s}^{-1} = 6.4179 \times 10^{-6}\ \text{h}^{-1}$ | 注：Abdou (2021) 基准采用 $6.422 \times 10^{-6}\ \text{h}^{-1}$ |
| **比活度（质量 $\leftrightarrow$ 活度）** | $a_{\text{T}}$ | $1\ \text{g(T)} = 9.619 \times 10^{3}\ \text{Ci} = 3.559 \times 10^{14}\ \text{Bq}$ | 适用于安全限值与环境释放合规换算 |
| **聚变热功率 $\leftrightarrow$ 燃耗率** | $\dot{N}_0^-$ | 约 $55.8\ \text{kg/(GW}\cdot\text{FPY)} \approx 6.37\ \text{g/(GW}\cdot\text{h)}$（按 $17.58\ \text{MeV/反应}$ 计） | 文献模型常按 $1.5\text{–}3.0\ \text{GW}$ 对应具体额定燃耗率标定 |

---

## 2. 多同位素与化学形态命名规范

跨 0D 系统模型、低温精馏塔（`h2iso` / DWSIM）与材料有限元（FESTIM / TMAP8）传递流股时，必须严格区分以下四类形态：

| 形态类别 | 标准符号表示 | 适用子系统与求解器 | 质量守恒桥接规则 |
| :--- | :--- | :--- | :--- |
| **原子态流股（3D / 5D 向量）** | `I[1]` = $\text{T}$，扩展向量含 $\text{T, D, H, He, Imp}$ | 0D 全厂 Modelica 模型（`example_model.Cycle`、`CFEDR.Cycle`） | 质量单位统一为 `g`，流率为 `g/s`（秒基）或 `g/h`（小时基） |
| **双原子分子流股（6D 向量）** | $\text{H}_2,\ \text{HD},\ \text{HT},\ \text{D}_2,\ \text{DT},\ \text{T}_2$ | 低温精馏（`h2iso`、DWSIM 9.0.5、`Generic_ISS_Adapters`） | 按元素守恒桥接：$n_{\text{T}} = 2 n_{\text{T}_2} + n_{\text{DT}} + n_{\text{HT}}$（`mol T₂-eq` 乘 $M_{\text{T}_2}$ 得克数） |
| **水 / 氧化物形态** | $\text{H}_2\text{O},\ \text{HTO},\ \text{DTO},\ \text{T}_2\text{O}$ | 水除氚系统（WDS）、冷却剂净化（CPS）、通风去氚（VDS） | 系统中统一折算为所含氚元素质量 `g(T)` 参与全厂闭合审计 |
| **固相移动态与陷阱捕获态** | $C_{\text{mobile}},\ C_{\text{trapped},k}$（单位 $\text{at/m}^3$ 或 $N_W$ 归一化 `at.fr.`） | 面向等离子体部件（FESTIM 2.0、TMAP8） | 经表面积 $A$（$\text{m}^2$）与 $N_W M_{\text{T}}/N_A$ 换算为 `g(T)` 与 `g(T)/s` 回注全厂 |

---

## 3. 全厂拓扑流向配色与图例规范

在 TRICYS 架构图与拓扑流程图中，统一采用四类流股语义配色，并保持节点编号与控制方程下标 $i$ 一一对应：

```mermaid
flowchart LR
    SDS["SDS 贮氚与输配 (I_N)"] ==>|"主燃料循环流 (D-T)"| Plasma["堆芯与排灰 (Plasma/PS/TEP)"]
    Plasma ==>|"直通内循环 (DIR) / ISS"| SDS
    BZ["增殖包层与提氚 (BZ/TES)"] ==>|"产氚回流"| SDS
    Plasma -.->|"渗透与壁面滞留流"| PFC["FW / DIV / 冷却剂净化 (CPS)"]
    PFC -.->|"含氚废物流 (HTO → WDS/VDS)"| WDS["水/通风去氚 (WDS/VDS)"]
    WDS -.->|"回收返厂"| SDS
    BZ x--x|"放射性 β 衰变 (-λ I_i) & 不可回收损失"| Sink(["衰变与过程损汇"])

    style SDS fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Plasma fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style BZ fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style PFC fill:#fff8e1,stroke:#f57f17,stroke-width:2px
    style WDS fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    style Sink fill:#f5f5f5,stroke:#616161,stroke-dasharray: 5 5
```

- **粗实线（`==>`）**：主燃料与增殖回流（内循环 `SDS → FS → Plasma → PS → TEP → DIR/I-ISS → SDS` 及外循环 `BZ → TES → O-ISS → SDS`）；
- **虚线（`-.->`）**：渗透损失流与含氚废水/废气净化支路（`FW/DIV → HX → CPS`、`VDS → WDS`）；
- **叉端虚线（`x--x`）**：放射性 $\beta$ 衰变汇（$-\lambda_i I_i$）与不可回收过程损失项 $L_i$。
