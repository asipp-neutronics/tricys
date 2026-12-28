# Abdou2021_DEMO 理论基准验证报告

TRICYS V2.0 将聚变燃料自持理论验证与确认（V&V）基准归口维护于伴随子模块 `tricys_benchmarks`（托管于私有仓库，不随公开主仓分发）的 `reference_paper_benchmarks/abdou2021_demo/` 目录，全面复现 DEMO 12 隔室聚变氚燃料循环里程碑文献的全部 11 幅关键图表（**292 个离散计算真值点**）：

> Abdou, M. A., Riva, M., Ying, A., Day, C., Loarte, A., Baylor, L. R., Humrickhouse, P., Fuerst, T. F., & Cho, S. (2021). *Physics and technology considerations for the deuterium–tritium fuel cycle and conditions for tritium fuel self-sufficiency*. **Nuclear Fusion**, 61(1), 013001. DOI: `10.1088/1741-4326/abbf35`

---

## 1. 双轨方法论与核心模型

- **核心 Modelica 模型**：`tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/models/Abdou2021.mo`（纯开源通用 15 子系统/12 隔室无门槛 D-T 燃料循环模型）。
- **Track 1 — 双基函数闭式直解优化**（`tricys.analysis.dual_basis`）：从全厂质量守恒 ODE 导出解析闭式响应，毫秒级直接求得最小启动装料 $I_S^0$ 与临界所需增殖比 $\text{TBR}_R$。
- **Track 2 — 刚性 DAE 嵌套二分数值优化**（`nested_bisection`）：调用 OpenModelica DASSL 求解器全耦合积分；外层二分 $I_S^0$ 约束谷底储备裕量，内层二分 $\text{TBR}$ 严格收敛目标倍增时间 $t_d = 5\text{ yr}$。
- **物理规则沉淀**：宏观工程边界与平均滞留时间修复法则同步沉淀于 `skills/tricys-agent/references/abdou_2021_physics_rules.md` 与 `abdou_1986_mrt_remediation.md`。

```mermaid
graph LR
    A[Abdou 2021 数学模型] --> B[Track 1: 双基函数解析直解]
    A --> C[Track 2: 刚性 ODE 嵌套二分]
    B --> D[跨轨道一致性交叉验证]
    C --> D
    D --> E[对标 292 个亚像素离散真值点]
    E --> F[300 DPI 双联对比与审计报告]
```

---

## 2. 定量验证综合看板（292 个离散参考点）

依据 `tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/data/reports/` 最新全套重跑归档审计报告（逐点等权统计；参考值接近零点时同步考察绝对误差；匹配率仅代表参考点覆盖数）：

| 求解轨道 | 匹配参考点数 | 全点平均相对误差（MRE） | 仅 TBR 指标 MAE | 仅 TBR 指标 MRE |
| :--- | :---: | :---: | :---: | :---: |
| **Track 1**（双基函数闭式直解） | `292 / 292` | **`2.136%`** | **`0.007430`** | **`0.648%`** |
| **Track 2**（刚性 ODE 嵌套二分） | `292 / 292` | **`2.084%`** | **`0.008425`** | **`0.733%`** |

### 逐图误差明细矩阵（Fig. 04 – Fig. 15）

| 图号 | 物理场景与对标量 | 参考点数 | Track 1 MAE / MRE | Track 2 MAE / MRE | 跨轨道 TBR / $I_S^0$ 平均偏差 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fig 04** | $\text{TBR}_R$ vs 燃烧率乘积 $\eta_f f_b$（$t_p=1,4,12\text{ h}$） | 27 | `0.0083` / `0.73%` | **`0.0021` / `0.18%`** | `0.754%` / `1.213%` |
| **Fig 05** | $\text{TBR}_R$ vs 可用率 $AF$（`6.5%–100%`） | 22 | **`0.0088` / `0.76%`** | `0.0133` / `1.15%` | `0.505%` / `0.350%` |
| **Fig 06** | $\text{TBR}_R$ vs 内循环比例 $f_{\text{DIR}}$（`10%–90%`） | 20 | `0.0019` / `0.17%` | **`0.0014` / `0.12%`** | `0.252%` / `0.496%` |
| **Fig 07** | $\text{TBR}_R$ vs 倍增时间（近中期 $AF=30\%$） | 29 | `0.0169` / `1.44%` | **`0.0162` / `1.37%`** | `0.545%` / `0.345%` |
| **Fig 08** | $\text{TBR}_R$ vs 倍增时间（商业堆 $AF=80\%$） | 32 | **`0.0057` / `0.52%`** | `0.0136` / `1.22%` | `1.870%` / `0.441%` |
| **Fig 10** | $I_S^0$ vs $\eta_f f_b$（$t_p=1,4,12\text{ h}$） | 24 | `0.329 kg` / `2.37%` | **`0.307 kg` / `2.11%`** | `0.082%` / `0.268%` |
| **Fig 11** | $I_S^0$ vs 内循环比例 $f_{\text{DIR}}$ | 20 | **`0.260 kg` / `1.63%`** | `0.260 kg` / `1.68%` | `0.057%` / `0.177%` |
| **Fig 12** | $I_S^0$ vs 储备供氚时长 $t_r$（`0–48 h`） | 30 | `0.484 kg` / `3.80%` | **`0.434 kg` / `3.11%`** | `0.066%` / `0.703%` |
| **Fig 13** | 储备库存 $I_r$ vs 储备时长 $t_r$（含 $t_r=0$ 零点） | 30 | `0.098 kg` / `7.97%` | `0.098 kg` / `7.97%` | — |
| **Fig 14** | $\text{TBR}_R$ vs 储备供氚时长 $t_r$（`0–48 h`） | 30 | **`0.0021` / `0.19%`** | `0.0023` / `0.21%` | `0.383%` / `0.608%` |
| **Fig 15** | $I_S^0$ vs 聚变功率 $P_{\text{fus}}$（`0.1–3 GW`） | 28 | `0.333 kg` / `2.76%` | **`0.332 kg` / `2.66%`** | `0.039%` / `0.155%` |

!!! note "审计边界与 Table 5 独立工况说明"
    - **Fig 13 近零点效应**：在 $t_r = 2\text{ h}, \eta_f f_b = 3.0\%$ 等低储量区间绝对偏差仅约 `0.36 kg`，但分母极小拉高了全点均分 MRE（`7.97%`）。
    - **Table 5 独立工况**（$AF = 10\% \sim 100\%$，共 6 组，未计入上述 292 点）：依据 `VERIFICATION_REPORT.md` 最新归档审计，**Track 1** 相对误差为 `1.37%–14.64%`（`AF=10%`: `4.7342 vs 5.05`, `6.25%`；`AF=30%`: `3.0608 vs 2.67`, `14.64%`）；**Track 2** 在 `Fig05` 将搜索区间放宽至 `outer: [1000.0, 260000.0]` / `inner: [1.0, 8.0]` 后，全部 6 组工况相对误差收敛至 **`1.41%–6.19%`**（`AF=10%`: `4.7375 vs 5.05`, `6.19%`；`AF=30%`: `2.6321 vs 2.67`, `1.42%`）。

---

## 3. 跨轨道一致性检验

![跨轨道 TBR 奇偶校验图](../assets/images/benchmarks/abdou/parity_plot_tbr.png)

![跨轨道启动库存 I_S_0 奇偶校验图](../assets/images/benchmarks/abdou/parity_plot_is0.png)

![Track 1 与 Track 2 需求增殖比 TBR 相对差异分布直方图（均值 0.517%、中位数 0.110%）](../assets/images/benchmarks/abdou/relative_error_distribution.png)

---

## 4. 逐图复现与误差可视化看板

### 4.1 临界产氚比 $\text{TBR}_R$ 边界（Fig. 04 – Fig. 08, Fig. 14）

=== "Track 2（刚性 ODE 嵌套二分）"

    ![Fig 04 Track 2](../assets/images/benchmarks/abdou/Fig04_track2_vs_literature.png)
    ![Fig 05 Track 2](../assets/images/benchmarks/abdou/Fig05_track2_vs_literature.png)
    ![Fig 06 Track 2](../assets/images/benchmarks/abdou/Fig06_track2_vs_literature.png)
    ![Fig 07 Track 2](../assets/images/benchmarks/abdou/Fig07_track2_vs_literature.png)
    ![Fig 08 Track 2](../assets/images/benchmarks/abdou/Fig08_track2_vs_literature.png)
    ![Fig 14 Track 2](../assets/images/benchmarks/abdou/Fig14_track2_vs_literature.png)

=== "Track 1（双基函数解析直解）"

    ![Fig 04 Track 1](../assets/images/benchmarks/abdou/Fig04_track1_vs_literature.png)
    ![Fig 05 Track 1](../assets/images/benchmarks/abdou/Fig05_track1_vs_literature.png)
    ![Fig 06 Track 1](../assets/images/benchmarks/abdou/Fig06_track1_vs_literature.png)
    ![Fig 07 Track 1](../assets/images/benchmarks/abdou/Fig07_track1_vs_literature.png)
    ![Fig 08 Track 1](../assets/images/benchmarks/abdou/Fig08_track1_vs_literature.png)
    ![Fig 14 Track 1](../assets/images/benchmarks/abdou/Fig14_track1_vs_literature.png)

### 4.2 最小启动库存 $I_S^0$ 与应急储备 $I_r$ 标度律（Fig. 10 – Fig. 13, Fig. 15）

=== "Track 2（刚性 ODE 嵌套二分）"

    ![Fig 10 Track 2](../assets/images/benchmarks/abdou/Fig10_track2_vs_literature.png)
    ![Fig 11 Track 2](../assets/images/benchmarks/abdou/Fig11_track2_vs_literature.png)
    ![Fig 12 Track 2](../assets/images/benchmarks/abdou/Fig12_track2_vs_literature.png)
    ![Fig 13 Track 2](../assets/images/benchmarks/abdou/Fig13_track2_vs_literature.png)
    ![Fig 15 Track 2](../assets/images/benchmarks/abdou/Fig15_track2_vs_literature.png)

=== "Track 1（双基函数解析直解）"

    ![Fig 10 Track 1](../assets/images/benchmarks/abdou/Fig10_track1_vs_literature.png)
    ![Fig 11 Track 1](../assets/images/benchmarks/abdou/Fig11_track1_vs_literature.png)
    ![Fig 12 Track 1](../assets/images/benchmarks/abdou/Fig12_track1_vs_literature.png)
    ![Fig 13 Track 1](../assets/images/benchmarks/abdou/Fig13_track1_vs_literature.png)
    ![Fig 15 Track 1](../assets/images/benchmarks/abdou/Fig15_track1_vs_literature.png)

---

## 5. 一键复现与审计命令

```bash
# 一键容器复现（推荐：统一 All-in-One Docker 封装）
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/run_all_vv.py"

# 或分步运行 Track 1 / Track 2 与审计绘图脚本
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/run_track_suite.py --track track1
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/run_track_suite.py --track track2
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/compare_tracks_data.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/compare_track1_with_literature.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/compare_track_with_literature.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/plot_track1_vs_literature.py
python tricys_benchmarks/reference_paper_benchmarks/abdou2021_demo/scripts/plot_track2_vs_literature.py
```
