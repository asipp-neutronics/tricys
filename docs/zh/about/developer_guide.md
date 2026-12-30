# 开发者指南、扩展接口与 Docs-as-Code 治理

本页面向希望扩展 Modelica 子系统库、开发自定义微内核插件、接入新外部多物理场求解器或参与 TRICYS 核心维护的开发者。

---

## 1. 扩展路径一：新增自定义 Modelica 子系统模块

在新增提氚单元（TES）、分离膜或贮氚床 Modelica 组件时，请遵循以下四项契约：

1. **显式时间基准**：模型内部时间缩放因子 `time_scale` 必须与 `scenario.time_base` 一致（秒基 `3600.0`，小时基 `1.0`）；
2. **质量守恒变量规范**：显式暴露库存状态 `I[1]`（`g`）、衰变率 `decay_rate[1]` 与泄漏率 `leak_rate[1]`，确保离线/在线审计器自动归集；
3. **端口因果性兼容**：若作为 `parameter_injection` 0-D 代理替换旧组件，进出端口名与维度须与原类完全一致（`submodel_replacer.py` 会在替换前执行强校验）；
4. **静态合规体检**：提交前运行静态审核与自省：
   ```bash
   tricys model review path/to/my_pkg.mo MyPkg.Cycle --json
   tricys model inspect path/to/my_pkg.mo MyPkg.Cycle --json
   ```

---

## 2. 扩展路径二：开发与自检微内核插件

无需修改 TRICYS 核心源码，即可通过 `PreprocessPlugin` / `PostprocessPlugin` 扩展业务指标或自定义导出：

```bash
# 1. 生成符合 PipelineContext 与物理语义总线规范的插件脚手架
tricys plugin scaffold my_kpis --category postprocess -o plugins/my_kpis.py

# 2. 在纯内存 Mock 沙箱内毫秒级自检（同步执行 AST 安全扫描，无需 OpenModelica）
tricys plugin test plugins/my_kpis.py --json
```

- 通过 `context.resolve_physics_variable(df, "sds_inventory")` 接入 30 项物理语义总线，避免硬编码特定模型列名；
- 声明 `requires` / `produces` 元数据，由 Kahn DAG 算法自动确立无环执行顺序；
- AST 安全沙箱（`tricys/workflow/registry.py`）禁止外部插件导入 `subprocess`、`pty`、`commands`、`multiprocessing`、`threading`、`socket`、`urllib.request`、`http.client`、`requests`，或调用 `eval()`、`exec()`、`compile()`、`__import__()` 及 `os.system`、`os.popen`、`os.spawn*`、`os.exec*`、`os.remove`、`os.unlink`、`os.rmdir`、`shutil.rmtree`。

---

## 3. 扩展路径三：接入新的在线协同求解器（`AbstractTrackProcessor`）

面向 `online_step` 模式接入任意新部件级 PDE/流程求解器时，只需继承 `tricys.online_cosim.processor_base.AbstractTrackProcessor` 并实现：

- `initialize(context: TrackProcessorContext)`：初始化网格、初始场与配置参数；
- `process(request_vector: UnifiedStateVector) -> TrackResult`：接收宏观步长边界通量，推进微观子步并返回出口流股；
- `finalize()`：释放内存并保存微观场快照；
- **强烈建议重写质量审计钩子**：`get_mass_inventory()`（克）、`get_decay_rate()`（g/s）与 `get_release_rate()`（g/s），使 `OnlineGlobalAuditor` 能够实时闭合全厂-部件跨尺度质量账本。

---

## 4. Docs-as-Code 工程化与版本治理规范

TRICYS 采用**文档即代码（Docs-as-Code）**流水线，将文档纳入与求解器同等的软件工程门禁：

- **同库同审（Single Source of Truth）**：修改 Schema 字段、CLI 参数、物理方程或新增算例的 PR，须同步更新对应中英文文档及 `test/` 单元测试；
- **自动化验证与严格构建门禁**：
  - 核心 CI（`.github/workflows/build_test.yml`）运行 `pytest -m build_test`、12 份官方示例校验编译及容器端到端实跑；
  - 文档 CI（`.github/workflows/deploy_docs.yml`）执行 `mkdocs build --strict`，阻断死链、缺失锚点与语法告警；
- **V&V 图表脚本化复现**：全部验证图表均由 `tricys_benchmarks/` 中的 Python 自动化脚本基于同批归档 CSV/JSON 渲染导出，杜绝手工截图失真；
- **多版本文档快照规划**：后续正式发布将结合 `mike` 在 GitHub Pages 维护 `latest` / `stable` / `v2.0.x` 等历史版本切换器，保障工程论证报告对特定冻结版本的长期可追溯性。

---

## 5. 公开演进路线图（Roadmap）

- [x] **V2.0.0–2.0.2**：Schema 2.0 五大支柱、三阶段微内核、三大标准化协同引擎、双轨逆向优化、四级自愈诊断与三层 V&V 基准体系；
- [ ] **文档多版本快照（`mike`）与自动化回归看板**：在 GitHub Pages 上线多版本文档切换并关联 CI 测试状态摘要；
- [ ] **动态概率风险与 RAMI 插件接口**：借鉴 TMAP8–EMRALD 耦合范式，支持随机设备失效与检修窗口对自持裕度的动态影响评估；
- [ ] **多堆聚变舰队氚经济扩展**：支持增殖堆—发电堆协同调配与舰队级启动氚存量优化。
