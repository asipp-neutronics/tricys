# 数学验证与收敛阶报告（Analytical Verification & Convergence）

依据核软件质量保证规范（ASME V&V / NQA-1），**数学验证（Verification）** 旨在独立证明求解器精确求解了既定微分代数方程与守恒定律，不依赖外部实验装置数据。本页汇总 TRICYS V2.0 的**解析闭式校验**、**双轨数学等价性验证**以及**跨层时间步/网格收敛阶实测数据**（数据归档于 `tricys_benchmarks/tests/convergence/timestep_convergence.json`）。

![解析单隔室验证与跨层实测时间步收敛阶](../assets/images/benchmarks/verification_convergence.png)

---

## 1. 解析解验证（Analytical Closed-Form Checks）

### 1.1 单隔室产氚-提取-衰变解析解（OpenModelica `DASSL` 实测）
对恒定产氚源 $S = 10.0\ \text{g/h}$、滞留时间 $\tau = 24.0\ \text{h}$、衰变常数 $\lambda_{\text{T}} = 6.417924 \times 10^{-6}\ \text{h}^{-1}$、冷启动 $I(0)=0$ 的单隔室线性常微分方程（`SingleCompartment.DecayBalance`，`time_base: "hour"`）：

$$\frac{\mathrm{d}I}{\mathrm{d}t} = S - \left(\frac{1}{\tau} + \lambda_{\text{T}}\right) I(t), \qquad I_{\text{exact}}(t) = \frac{S}{1/\tau + \lambda_{\text{T}}}\left[1 - e^{-(1/\tau + \lambda_{\text{T}})t}\right]$$

在 $t = 240\ \text{h}$ 处精确解析解为 $I_{\text{exact}}(240\ \text{h}) = 239.95216091\ \text{g}$。通过原生 `python -m tricys.main run` 调用 OpenModelica `DASSL` 在 5 档容差下实测对标结果如下表（对应上图左面板）：

| `scenario.tolerance` | OMC `DASSL` 实测 $I(240\ \text{h})$ [`g`] | 解析精确解 [`g`] | 末态绝对误差 [`g`] | 全轨迹最大相对误差（$t \ge 1\ \text{h}$） |
| :---: | ---: | ---: | ---: | ---: |
| `1e-3` | `239.97517439` | `239.95216091` | `2.301e-2` | `2.562e-4` |
| `1e-4` | `239.94717209` | `239.95216091` | `4.989e-3` | `4.228e-5` |
| `1e-5` | `239.95230963` | `239.95216091` | `1.487e-4` | `1.314e-5` |
| `1e-6` | `239.95220321` | `239.95216091` | `4.230e-5` | **`6.536e-7`** |
| `1e-8` | **`239.95216016`** | `239.95216091` | **`7.46e-7`** | **`1.257e-8`** |

实测误差随 `DASSL` 设定容差严格单调收敛，在默认容差 `1e-6` 下最大相对误差低至 `6.54e-7`，在 `1e-8` 下收敛至 `1.26e-8`。

### 1.2 双基解析解（Track 1）vs 刚性 DAE（Track 2）跨轨验证
在无持留门槛线性系统（`Abdou 2021` 12 隔室模型）中，TRICYS V2.0 `DualBasisOptimizer` 从线性叠加定理导出闭式解析响应，与 `NestedBisectionOptimizer` 刚性 DAE 数值求解在全部 11 幅图（292 个参考点）中达成高度一致（跨轨 `I_S^0` 偏差低至 `0.155%–0.703%`），且 `test/test_dual_basis_decay_units.py` 自动化验证了秒基与小时基模型的解析等价性。

---

## 2. 跨层统一时间步收敛阶实测表（Layer 2 & Layer 3）

下表严格同步自仓库级收敛测试套件 `tricys_benchmarks/tests/convergence/timestep_convergence.json`（三档加密步长 $\Delta t \to \Delta t/2 \to \Delta t/4$，按 Richardson 外推计算观测收敛阶 $p = \log_2 \frac{|u_{\Delta t} - u_{\Delta t/2}|}{|u_{\Delta t/2} - u_{\Delta t/4}|}$）：

| 验证域 | 观测量与单位 | 三档时间步长 | 粗步长值 ($u_{\Delta t}$) | 中步长值 ($u_{\Delta t/2}$) | 细步长值 ($u_{\Delta t/4}$) | 观测收敛阶 $p$ | 中→细相对变化 |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| **Layer 2（0D 脉冲 ODE）** | `SDS_min` [`g`] | `0.333 / 0.167 / 0.083 h` | `2975.8906` | `2975.4995` | **`2975.4996`** | 已达容差平台 | **`4.0e-6%`** |
| **Layer 2（0D 脉冲 ODE）** | `SDS_end` [`g`] | `0.333 / 0.167 / 0.083 h` | `3026.4233` | `3026.4231` | **`3026.4237`** | 已达容差平台 | **`1.7e-5%`** |
| **Layer 3 专题 3（离线查表松弛）** | `I_ISS_end` [`g`] | `0.20 / 0.10 / 0.05 h` | `212.45705` | `212.45697` | **`212.45694`** | **`1.66`** | **`1.3e-5%`** |
| **Layer 3 专题 3（离线查表松弛）** | `cum_to_SDS_T` [`g`] | `0.20 / 0.10 / 0.05 h` | `6688.7208` | `6675.2090` | **`6668.4531`** | **`1.00`** | **`0.101%`** |
| **Layer 3 专题 2（FESTIM 1D 25 脉冲）** | `peak_T` [`K`] | `0.5x / 0.25x / 0.125x` | `1097.3499` | `1097.3499` | **`1097.3499`** | 完全收敛 | **`0.000%`** |
| **Layer 3 专题 2（FESTIM 1D 25 脉冲）** | `W` 滞留 [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `3.125441` | `3.125823` | **`3.125969`** | **`1.39`** | **`0.0047%`** |
| **Layer 3 专题 2（FESTIM 1D 25 脉冲）** | `Cu` 滞留 [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `0.004512` | `0.004374` | **`0.004324`** | **`1.46`** | **`1.156%`** |
| **Layer 3 专题 2（FESTIM 1D 25 脉冲）** | `CuCrZr` 滞留 [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `0.004609` | `0.004365` | **`0.004268`** | **`1.33`** | **`2.273%`** |
| **Layer 3 专题 2（FESTIM 1D 25 脉冲）** | 三层总滞留 [`mg/m²`] | `0.5x / 0.25x / 0.125x` | `3.134562` | `3.134562` | **`3.134562`** | 精确守恒 | **`0.000%`** |

---

## 3. 空间网格收敛检验（Layer 3 专题 2）

- **1D 网格加密**（`80 → 160 → 320` 单元，25 脉冲）：中→细相对变化为 `peak_T: 0.0000%`、`W: 0.0019%`、`CuCrZr: 0.0756%`，证实 1D 空间离散完全收敛。
- **2D 半单块网格加密**（`1,624 → 3,200 → 6,173` 三角单元，10 脉冲）：`peak_T` 变化 **`0.0106%`**、`W` 滞留变化 **`0.0092%`**、`Cu` 变化 `2.24%`；但微量 `CuCrZr` 渗透阶段（`0.00214 → 0.00197 mg/m²`）中→细仍变化 **`8.52%`**，按透明披露规范标明该微量局部项尚未完全网格收敛。

---

## 4. 一键复现命令

```bash
RUN=./tricys_benchmarks/multiscale_cosim_benchmarks/docker/run_in_container.sh
$RUN "python3 tricys_benchmarks/tests/convergence/run_timestep_convergence.py"
pytest -q --disable-warnings -p no:cacheprovider tricys_benchmarks/tests/test_convergence_and_boundaries.py
```
