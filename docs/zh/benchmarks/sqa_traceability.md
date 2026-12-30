# V&V 分层规范与 SQA 需求可追溯矩阵

参照核工程软件质量保证体系（**ASME V&V / NQA-1** 与 **TMAP8** 实践），TRICYS V2.0 严格区分**数学验证（Verification）**、**物理确认（Validation）**与**行业基准对标（Benchmarking）**三类证据，并建立从工程需求到源码实现、自动化测试、CI 门禁与基准报告的全链路可追溯矩阵。

---

## 1. Verification vs Validation vs Benchmarking 证据划分

| 证据类别 | 核软件定义 | TRICYS V2.0 当前覆盖内容与实测状态 | 透明边界说明 |
| :--- | :--- | :--- | :--- |
| **Verification（数学与数值验证）** | 检验求解器是否正确求解既定数学方程（含解析解、收敛阶与守恒律） | • Track 1 双基解析闭式解 vs Track 2 刚性 DAE 跨轨互验（`Abdou 2021` 292 点；`dual_basis` 小时/秒等价性回归）；<br>• 跨 Layer 2/3 统一时间步收敛检验（`run_timestep_convergence.py`）；<br>• 专题 2 FESTIM 1D 5 档时间步收敛（观测收敛阶 `1.33–1.46`）与 1D/2D 网格细化检验；<br>• 全厂闭环质量守恒闭合残差达 `10⁻¹¹ ~ 10⁻⁷ g`（`OnlineGlobalAuditor` 960 步 0 越阈）。 | 专题 2 2D 10 脉冲微量 `CuCrZr` 渗透阶段在中→细网格间仍变化 `8.52%`，已在报告中显式披露。 |
| **Benchmarking（行业跨代码/文献对标）** | 与同行权威代码或已发表基准算例进行定量交叉对标 | • **Layer 1**：Abdou 2021 DEMO（292 点，TBR MRE `0.65%–0.73%`）、Jin 2026 CFEDR（27 项 MRE `0.402%`）、Meschini 2023 ARC（20 d MRE `0.0119%`，3 yr vs TMAP8 金标 `0.0000%`）；<br>• **Layer 2**：TRICYS vs SciPy / PathSim / TMAP8 四方单次与三大工作流对标；<br>• **Layer 3**：FESTIM 2.0 vs TMAP8 匹配剂量 2D（W 层 `+0.14%`）、`h2iso` / DWSIM 9.0.5 vs Aspen Plus 流程对标。 | 跨代码对标受限于原论文未公开输入细节（如专题 3 填料压降 `C6`），均按四层证据独立报告。 |
| **Validation（物理实验确认）** | 直接对照聚变实验装置实测数据进行误差量化 | • 部件级物性与迁移参数承接自经实验标定的已发表基准体系（如 Shimada 2024 偏滤器滞留/渗透实验对标模型、Wang/Zhang 低温精馏物性体系）；<br>• **全厂级 0D 闭环**：当前全球尚无连续运行 D-T 示范堆全厂实测闭环数据集，因此系统级以 Verification + Benchmarking 为主。 | 明确区分“跨代码复现”与“装置实验确认”，不将基准对标夸大为全厂实验确认。 |

---

## 2. SQA 需求—源码—测试—CI 可追溯矩阵

所有核心需求均在公开主仓受 Git 版本控制，并由 `.github/workflows/build_test.yml`（核心单元测试 + 容器多物理场实测）与 `.github/workflows/deploy_docs.yml`（`mkdocs --strict` 文档门禁）持续验证：

| 需求编号 | 核心工程与安全需求 | 源码实现模块 | 自动化回归测试套件（`test/`） | 实测用例数 | CI 门禁 / V&V 关联 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **`REQ-01`** | **显式时基治理**：配置小时与底层 SI 秒双向严格对齐，避免 3600× 失真 | `tricys/core/schema.py`<br>`tricys/analysis/dual_basis.py` | `test/core/test_time_base_crosscheck.py`<br>`test/core/test_time_unit_governance.py`<br>`test/test_dual_basis_decay_units.py` | **7** | `build_test` + Layer 1 |
| **`REQ-02`** | **全厂离线/在线质量守恒审计**：拒绝不可信初始基线；未配模式显式返回 `unconfigured` | `tricys/plugins/auditor/offline.py`<br>`tricys/plugins/auditor/online.py`<br>`tricys/plugins/safety_plugin.py` | `test/core/test_auditor_initial_mass.py`<br>`test/core/test_model_auditor.py`<br>`test/analysis/test_static_alarm.py` | **24** | `build_test` + 例 06/09 + Layer 3 专题 2 |
| **`REQ-03`** | **严格作业失败传播**：批量扫描或协同中任一作业失败必须返回非零退出码 | `tricys/workflow/base.py`<br>`tricys/simulation/engines/*.py` | `test/core/test_job_failure_propagation.py` | **6** | `build_test` |
| **`REQ-04`** | **双轨自持逆向优化**：无门槛自动走 Track 1 双基直解，含门槛走 Track 2 嵌套二分 | `tricys/analysis/dual_basis.py`<br>`tricys/analysis/optimizer.py` | `test/analysis/test_optimization_engine.py`<br>`test/analysis/test_metric_v2.py` | **19** | `build_test` + 例 11/12 + Layer 1/2 |
| **`REQ-05`** | **三大标准化多尺度协同引擎**：`offline_table`（fail-fast）、`online_step`（锁步）、`parameter_injection`（端口强校验） | `tricys/simulation/engines/`<br>`tricys/online_cosim/runtime.py`<br>`tricys/core/interceptor.py`<br>`tricys/core/submodel_replacer.py` | `test/core/test_cosim_bugfix_regressions.py`<br>`test/test_dwsim_handler.py`<br>`test/core/test_interceptor.py`<br>`test/core/test_submodel_replacer.py` | **31** | `build_test` + 例 08–10 + Layer 3 全部专题 |
| **`REQ-06`** | **微内核 DAG 编排与 AST 插件安全沙箱**：Kahn 拓扑排序、阻断危险导入与系统调用 | `tricys/workflow/builder.py`<br>`tricys/workflow/pipeline.py`<br>`tricys/workflow/registry.py` | `test/workflow/test_builder.py`<br>`test/workflow/test_pipeline.py`<br>`test/workflow/test_registry.py` | **10** | `build_test` + 例 07 |
| **`REQ-07`** | **FOC 非周期脉冲调度编译与单位对齐**：支持 `PULSE`/`DWELL`/`REPEAT` 声明式注入 | `tricys/core/foc.py` | `test/core/test_foc_compiler.py`<br>`test/core/test_foc_time_base.py` | **43** | `build_test` + 例 05 + Layer 2 Workflow 3 |
| **`REQ-08`** | **四级自愈诊断与防幻觉自省**：`--diagnose` 输出 `diagnostics.json`，CLI 机器可读协议 | `tricys/core/diagnostics.py`<br>`tricys/core/introspect.py`<br>`tricys/main.py` | `test/core/test_diagnostics.py`<br>`test/core/test_introspect.py`<br>`test/test_v2_cli.py`<br>`test/workflow/test_agent_native_v3.py` | **46** | `build_test` |
| **`REQ-09`** | **Schema 2.0 强类型校验、V1 向后兼容与多文件 `package.mo` 暂存** | `tricys/core/schema.py`<br>`tricys/core/modelica.py` | `test/core/test_schema_v2.py`<br>`test/core/test_multifile_package_staging.py`<br>`test/test_example_runner.py` | **28** | `build_test` + 容器实跑 Job 2 |
| **合计** | **9 项核心工程与安全需求** | — | 由 `python tools/generate_docs_artifacts.py` 实时采集并经 `pytest` 全量实跑通过（`214 passed, 0 failed`） | **214** | 详见 [数学验证与收敛阶报告](verification_convergence.md) |

---

## 3. CI 持续集成与全量容器回归基线

- **公开主仓 CI（`.github/workflows/build_test.yml`）**：每次 Push / PR 自动执行两大作业：
  1. `Core Unit Tests & V2 Examples DAG Validation`：运行 `pytest -v -m build_test test`（实测 **161 passed**，主仓 `test/` 总计 `459` 项测试）与 `pytest test/test_example_runner.py`（全部 12 份官方示例的 Schema 校验与 DAG 编译）；
  2. `Container Multi-Physics Environment Validation`：在 `ghcr.io/asipp-neutronics/tricys:latest` 容器中以非 root `appuser` 实跑示例 01 验证端到端求解链路。
- **跨层容器联调基线**：在统一 All-in-One 镜像中完成 **43 项联调回归全通过**（`tricys_benchmarks/tests/` **25 项** 完整性/边界合同/时间步收敛测试 + 扩展归档与溯源守卫 **5 项** + 主仓协同与 DWSIM 回归 **13 项**）。
- **文档门禁（`.github/workflows/deploy_docs.yml`）**：强制执行 `mkdocs build --strict`，任何死链、缺失锚点或语法告警均会阻断部署。
