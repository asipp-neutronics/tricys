# Schema 2.0 配置指南

TRICYS V2.0 采用基于五大核心支柱的 **Schema 2.0** 声明式配置规范（源码定义于 `tricys/core/schema.py` 的 `TricysV2Config`），同时支持 YAML 与 JSON 格式，并可通过 `tricys compile` 确定性降维展开为显式 `pipeline` 执行图（`compiled_pipeline.yaml`）。如需按工程目标直接查找可运行算例，请先查阅 [任务指南总览与选型决策树](index.md)；如需自动生成的完整 Pydantic 字段字典，请参阅 [Schema 2.0 自动生成字典](../reference/schema_auto_dictionary.md)。

---

## 1. 五大核心支柱全貌

Schema 2.0 将所有仿真意图清晰解耦为 **`model`**、**`scenario`**、**`task`**、**`plugins`**、**`visualizer`** 五个顶层支柱：

```yaml
version: "2.0"

model:
  fileName: "../example_model_single/example_model.mo"
  modelName: "example_model.Cycle"
  loadModel:
    - name: "Modelica"
      version: "4.0.0"
  cflags: "-O3"
  target: "gcc"

scenario:
  time_base: "second"         # 底层模型时间基准: "second" 或 "hour"
  startTime: 0.0              # 起始时间（小时）
  stopTime: 2000.0            # 终止时间（小时）
  stepSize: 0.5               # 通信步长（小时）
  method: "dassl"             # dassl | ida | cvode | rungekutta
  tolerance: 1.0e-6
  outputFormat: "csv"
  variableFilter: "time|sds.I[1]|blanket.I[1]"

task:
  type: "simulate"            # simulate | sweep | sensitivity | cosim | optimize
  parameters: {}
  metrics: {}

plugins:
  preprocess: []
  postprocess: []

visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    formats: ["markdown", "docx", "pdf"]
```

---

## 2. 五大核心支柱字段详解

### 2.1 `model`：物理模型与编译工具链（`ModelConfig`）

描述待仿真的 Modelica 物理模型路径、顶层类名、依赖标准库与 C 编译器选项：

| 字段 | 类型 | 默认值 | 必填 | 说明 |
| :--- | :---: | :--- | :---: | :--- |
| `fileName` | `str` | — | 是 | `.mo` 单文件或 `package.mo` 路径（支持相对配置文件路径） |
| `modelName` | `str` | — | 是 | Modelica 完整顶层类名（如 `example_model.Cycle`） |
| `loadModel` | `list` | `[]` | 否 | 显式加载的外部/标准库依赖，支持 `{ name: "Modelica", version: "4.0.0" }` 或简写字符串 `"Modelica"` |
| `cflags` | `str` | `""` | 否 | 透传给底层的 C 编译器优化标志（如 `"-O3"`） |
| `target` | `str` | `"gcc"` | 否 | 目标编译工具链（`"gcc"` 或 `"msvc"`） |

---

### 2.2 `scenario`：仿真工况、时基与数值求解器（`ScenarioConfig`）

控制时间范围、显式时基治理、数值积分器与动态脉冲注入（`.foc`）：

| 字段 | 类型 | 默认值 | 必填 | 说明 |
| :--- | :---: | :--- | :---: | :--- |
| `stopTime` | `float` | — | 是 | 仿真终止时间（**统一按小时 `h` 输入**，须 `> 0`） |
| `startTime` | `float` | `0.0` | 否 | 仿真起始时间（小时 `h`） |
| `stepSize` | `float` | `1.0` | 否 | 输出通信步长（小时 `h`）；与 `numberOfIntervals` 二选一 |
| `time_base` | `enum` | `"second"` | 推荐 | 底层 Modelica 模型书写时基：`"second"`（秒制模型，自动 ×3600 传给 OMC）或 `"hour"`（V1 小时制模型，1:1 透传） |
| `numberOfIntervals` | `int` | `null` | 否 | 总输出通信区间数（可替代 `stepSize`） |
| `method` | `str` | `"dassl"` | 否 | OpenModelica 数值求解器：`dassl`（默认刚性 BDF）、`ida`、`cvode`、`rungekutta` |
| `tolerance` | `float` | `1.0e-6` | 否 | 积分器相对收敛容差（高精度自持回代建议收紧至 `1e-8 ~ 1e-10`） |
| `outputFormat` | `str` | `"csv"` | 否 | 单工况底层结果格式（`csv` 或 `mat`） |
| `variableFilter` | `str` | `".*"` | 推荐 | 按名称/正则过滤输出变量以大幅降低磁盘 I/O（如 `"time|sds.I[1]|blanket.I[1]"`） |
| `simflags` | `str` | `""` | 否 | 透传给编译后 Modelica 可执行文件的额外运行时标志 |
| `pulse` | `PulseConfig` | `null` | 否 | 动态脉冲调度块：包含 `foc_file`（`.foc` 路径）、`target_component`（目标脉冲源实例）、`strategy`（`"table"` 或 `"array"`）、`power_scale`、`variable_mapping` |

---

### 2.3 `task`：科学计算任务（判别联合体 `TaskTypeUnion`）

`task.type` 为强校验判别字段，仅允许五类计算任务原语（非法值如 `parse`/`visualize` 将在校验期被直接拦截）：

| `task.type` | 核心职责 | 通用字段 | 专属核心字段说明 |
| :--- | :--- | :--- | :--- |
| **`simulate`** | 单工况瞬态追踪或单点二分寻优 | `parameters`、`metrics`、`auditor`、`parallel` | 可选 `optimization`（嵌入双轨逆向优化块） |
| **`sweep`** | 多工况离散列表或笛卡尔网格并行扫描 | `parameters`、`metrics`、`auditor`、`parallel`、`max_workers` | `parameters`（工况字典列表或参数值列表）或 `grid`（多维网格），可选逐点 `optimization` |
| **`sensitivity`** | SALib 全局灵敏度与不确定性量化 | `parameters`（参数区间/分布）、`metrics`、`auditor`、`parallel`、`max_workers` | `method`（`sobol` / `latin` / `morris`）、`samples`（基础样本数 `N`，默认 `128`）、`seed`（随机种子） |
| **`cosim`** | 多尺度异构协同仿真 | `parameters`、`metrics`、`auditor` | `mode`（`offline_table` / `online_step` / `parameter_injection`）、`subsystems[]`（含 `target`、`instance`、`solver`、`handler_script_path`、`handler_function`、`local_mass_control`、`shadow_fmu_fallback`；仅 `parameter_injection` 必须声明 `substitute_model` 与 `substitute_file`） |
| **`optimize`** | 独立双轨自持逆向优化 | `parameters`、`metrics`、`auditor`、`parallel` | `track`（`auto` / `track1_basis` / `track2_bisection`）、`algorithm`（`nested_bisection`）、`track1`、`outer`（外层库存区间）、`inner`（内层 TBR 区间） |

!!! note "任务级质量守恒审计（`task.auditor`）"
    所有五类任务均可挂载 `task.auditor`（`SafetyAuditorConfig`）启用离线或在线质量守恒闭环审计，详参 [06 全系统质量守恒审计](example_06.md) 与 [质量审计与语义本体](../theory/auditing_and_ontology.md)。

---

### 2.4 `plugins`：微内核生命周期扩展钩子（`PluginsConfig`）

用于在不侵入 TRICYS 核心源码的前提下，声明式挂载内置或外部自定义 Python 插件（详见 [07 自定义插件与语义总线](example_07.md)）：

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :---: | :--- | :--- |
| `preprocess` | `list[PluginSpec]` | `[]` | 仿真前执行的前处理插件列表（如自定义参数预处理） |
| `simulation_engine` | `EngineSpec` | `null` | 覆盖默认仿真调度引擎（`type`: `standard` / `slurm_cluster`，附 `params`） |
| `postprocess` | `list[PluginSpec]` | `[]` | 仿真后执行的后处理插件列表（自定义安全报警、专属导出等） |

每条 `PluginSpec` 支持以下字段：`name`（唯一标识，缺省时自动推导）、`plugin`（内置插件名，如 `mass_conservation`）、`script`（外部 `.py` 脚本路径，加载前强制过 AST 安全沙箱）、`class`（脚本内的插件类名）、`params`（传给插件的键值参数字典）。

---

### 2.5 `visualizer`：交互看板与自动工程报告（`VisualizerConfig`）

控制仿真完成后的 HDF5 交互看板拉起及多格式自动报告交付（详见 [HDF5 交互看板](../platform/hdf5_explorer.md)）：

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :---: | :--- | :--- |
| `enabled` | `bool` | `true` | 是否启用可视化与报告支柱 |
| `host` / `port` | `str` / `int` | `"127.0.0.1"` / `8080` | 看板服务绑定地址与端口 |
| `launch_on_finish` | `bool` | `false` | 仿真结束后是否自动打印并打开带鉴权 Token 的 HDF5 看板链接（无头批处理设为 `false`） |
| `report` | `ReportConfig` | `null` | 内嵌报告引擎：`enabled`、`template`（`executive_summary` / `comprehensive_dossier` / `kpi_metrics`）、`title`、`formats`（`markdown` / `docx` / `pdf` / `html`）、`output_dir`、`sections`、`figures`、`ai_insight`（`enabled` / `focus_areas` / `provider`） |

---

## 3. 常用 `task.metrics` 特征算子与平滑参数

在 `task.metrics` 下以标准块式 YAML 声明每个指标（对应 `MetricConfig`）：

- **核心算子（`evaluate`）**：
  - `peak_value` / `max` / `min_value`：提取仿真周期内的峰值或谷底存量；
  - `final_value`：提取 `stopTime` 时刻的终态值；
  - `startup_inventory`：计算维持系统不枯竭所需的最小启动氚装填量；
  - `turning_point`：识别储罐由净消耗转为净积累的自持拐点时刻；
  - `doubling_time`：核算净积累氚存量达到初始装填量两倍所需的倍增时间；
  - `integral` / `mean` / `settling_time`：积分累积量、时均值与稳态建立时间；
  - `bisection_search`：在仿真执行期闭环二分搜索目标参数（如 `blanket.TBR`），以满足 `target_metric` 阈值约束。
- **脉冲平滑与阈值扩展参数**：
  - `smooth_window`（别名 `cycle_period`）与 `smooth_method`（`mean` / `median`）：在高频脉冲锯齿曲线上施加滑动窗口平滑后再判定谷底或倍增点；
  - `threshold` / `threshold_source`：指定固定储备阈值或绑定模型内部动态计算阈值列；
  - `interpolate`（`bool`）：是否在过阈时刻启用亚步长线性插值。

---

## 4. 双轨校验与编译产物 `compiled_pipeline.yaml` 格式

TRICYS 内部采用**“声明式 Schema 2.0 → 显式三阶段 `pipeline` DAG”**双轨编译架构。执行校验与编译命令如下：

```bash
# 1. 静态校验 Schema 2.0 类型、协同红线与插件路径
tricys validate -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml

# 2. 将五大支柱声明确定性编译为显式执行流图 compiled_pipeline.yaml
tricys compile \
  -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml \
  -o compiled_pipeline.yaml
```

### 4.1 `compiled_pipeline.yaml` 实测标准格式（示例 01 编译产物）

对示例 01 执行 `tricys compile` 后，输出的 `compiled_pipeline.yaml` 具有严格的四段式顶层结构（`name` / `preprocessing` / `simulation` / `postprocessing`）：

```yaml
pipeline:
  name: CompiledExplicitPipeline

  # 阶段 1：前处理插件链（顺序准备隔离工作区、展开工况矩阵并一次编译原生二进制）
  preprocessing:
    - name: setup
      params:
        package_path: ../example_model_single/example_model.mo
        model_name: example_model.Cycle
        parameters:
          - name: Case_1_Direct_DT_Baseline
            blanket.TBR: 1.1
            plasma.fb: 0.05
          - name: Case_2_LowBurnup_Conservative
            blanket.TBR: 1.08
            plasma.fb: 0.03
          - name: Case_3_Advanced_High_Breeding
            blanket.TBR: 1.22
            plasma.fb: 0.08
        task_type: sweep
    - name: compiler
      params:
        package_path: ../example_model_single/example_model.mo
        model_name: example_model.Cycle

  # 阶段 2：核心仿真执行引擎（自动路由 standard / offline_table / online_step / param_inject）
  simulation:
    name: standard
    params:
      stop_time: 2000.0
      step_size: 0.5
      time_base: second
      solver: dassl
      variable_filter: time|sds.I[1]|blanket.I[1]|wds.I[1]|tep_fep.I[1]|i_iss.I[1]
      parallel: true
      max_workers: 8

  # 阶段 3：后处理插件链（经 Kahn 拓扑排序保障 storage 始终位于下游消费者之前）
  postprocessing:
    - name: storage
      params:
        metrics_definition:
          peak_inventory:
            source: sds.I[1]
            evaluate: peak_value
          final_inventory:
            source: sds.I[1]
            evaluate: final_value
          startup_inventory:
            source: sds.I[1]
            evaluate: startup_inventory
    - name: report
      params:
        report_config:
          enabled: true
          title: TRICYS 聚变堆多工况参数扫描与氚自持评估工程报告
          formats:
            - markdown
            - docx
            - pdf
```

### 4.2 五大支柱与 `compiled_pipeline.yaml` 映射对照

| `compiled_pipeline.yaml` 节点 | 源头五大支柱 | 引擎与插件自动推理行为 |
| :--- | :--- | :--- |
| `pipeline.preprocessing` | `model` + `task.parameters` + `scenario.pulse` + `plugins.preprocess` | 自动挂载 `setup`；若配置 `.foc` 则插入 `foc`；并行 `sweep`/`sensitivity`/`optimize` 自动追加 `compiler` 一次编译；`offline_table` 自动追加 `interceptor` |
| `pipeline.simulation` | `scenario` + `task.type` / `task.mode` + `plugins.simulation_engine` | 将 `scenario` 的小时配置与 `time_base` 下发至对应引擎（`standard`、`offline_table`、`online_step`、`param_inject` 或 `OptimizationEngine`） |
| `pipeline.postprocessing` | `task.metrics` + `task.auditor` + `visualizer.report` + `plugins.postprocess` | 自动挂载 `storage`（落盘 HDF5 与计算 `metrics`），再按 Kahn DAG 依赖排序挂载 `sensitivity_analysis`、`safety`、自定义 `script` 插件与 `report` |

- **何时直接编辑 `compiled_pipeline.yaml`**：日常科研只需维护简洁的五大支柱 YAML；当需要**精确控制自定义插件在 `storage` 与 `report` 之间的插入顺序、向特定内置插件注入调试参数、或将执行图冻结归档用于审稿复现**时，可直接通过 `tricys run -c compiled_pipeline.yaml` 驱动显式流水线执行。

!!! tip "无自省不配置"
    编写 `variableFilter` 或 `task.parameters` 前，建议先执行 `tricys model inspect <mo> <ModelName> --json`，确保引用的所有变量名均来自 Modelica 源码实测。
