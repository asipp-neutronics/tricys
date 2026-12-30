---
hide:
  - navigation
---

# 快速入门

本指南涵盖 TRICYS V2.0 的**环境部署**、**首个全厂闭环算例运行**、**结果与 Web 可视化查看**，以及 **V1 存量配置的无缝迁移**。所有核心流程均支持无头终端运行，`OMEdit` 图形界面为可选项。

---

## 1. 环境准备与部署路径 {#setup}

TRICYS V2.0 支持从单容器全栈部署到 HPC 集群批处理与本地开发的多种形态，优先推荐 **All-in-One 单容器方案**（`tricys_allinone`），一键消除 C 编译器、Modelica 标准库（MSL）与多物理场求解器的环境碎片化。

| 部署路径 | 适用人群与场景 | 内置多物理场求解器 | 图形界面 (`OMEdit` / Web) | 推荐度 |
| :--- | :--- | :--- | :--- | :---: |
| **Docker All-in-One** | 绝大多数科研人员、多尺度协同（DWSIM/FESTIM）、全栈可视化 | 全部预装（`h2iso` 按需挂载） | 原生支持（WSLg/X11 + Web `:8080`） | **首选** |
| **HPC Apptainer / Singularity** | 无 root 权限的高校/国家实验室 Linux 超算集群批量扫参 | 复用同一 OCI 镜像全套求解器 | 无头批处理（`--no-vis`） | 集群推荐 |
| **本地 Python + OpenModelica** | 纯 0D 建模、轻量单元测试、CI 快速验证 | 仅 OpenModelica（不含 DWSIM/FESTIM） | 本地 `OMEdit` | 轻量开发 |

=== "Docker All-in-One（推荐）"

    **前置条件**：Docker Engine + Docker Compose v2（如需 `OMEdit` GUI，可选 Windows 11 WSLg 或 Linux X11）。

    ```bash
    # 1. 克隆核心仓库（伴随基准套件托管于独立同级仓库 tricys_benchmarks）
    git clone https://github.com/asipp-neutronics/tricys.git
    cd tricys

    # 2. 拉取官方镜像并一键启动全栈服务，等待 status 为 healthy
    docker pull ghcr.io/asipp-neutronics/tricys:latest
    docker compose up -d
    docker compose ps

    # 3. 始终以非特权 appuser (UID 1000) 进入容器，避免宿主机文件属主冲突
    docker exec -it -u appuser tricys_allinone bash
    ```

    !!! tip "双向热挂载与内置多物理场栈"
        宿主机仓库已实时挂载至容器 `/workspace/tricys`，修改 `.py`/`.mo`/`.yaml` 秒级生效。容器预装 **OpenModelica 1.27.2**（离线 MSL `3.2.3/4.0.0/4.1.0`）、**FESTIM 2.0 / DOLFINx 0.9.0**（`/dolfinx-env/bin/python3`）、**DWSIM 9.0.5 + .NET 8**（`/usr/local/lib/dwsim`）、**FMPy / PathSim / SciPy**；可选 **`h2iso`** 置于 `../h2iso`（`docker-compose.yml` 通过 `H2ISO_PATH` 只读挂载至 `/workspace/h2iso`；伴随基准脚本通过 `H2ISO_ROOT` 指定）。

=== "本地 Python + OpenModelica"

    适用于宿主机单元测试或纯 0D OpenModelica 工作流（需本机预装 **Python `>= 3.10`** 与 **OpenModelica `>= 1.27`**，含 `OMPython >= 4.0.0` 与 `OMSimulator`）：

    ```bash
    pip install -e ".[dev,docs]"
    tricys --help
    ```

    !!! note "多物理场求解器说明"
        **FESTIM 2.0/DOLFINx** 与 **DWSIM 9.0.5（.NET 8）** 仅预装于 `tricys_allinone` 容器镜像，不会随 `pip install -e .` 自动安装。

=== "HPC 集群（Apptainer + Slurm）"

    在无 Docker 守护进程权限的 Linux 超算集群上，将官方 OCI 镜像转为只读 `.sif` 后提交无头批处理作业：

    ```bash
    # 在登录节点拉取并转换官方 All-in-One 镜像
    apptainer pull tricys_latest.sif docker://ghcr.io/asipp-neutronics/tricys:latest
    ```

    ```bash title="submit_tricys_sweep.sbatch"
    #!/bin/bash
    #SBATCH --job-name=tricys_sweep
    #SBATCH --nodes=1
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=16
    #SBATCH --time=02:00:00
    #SBATCH --output=logs/%x_%j.out

    module purge
    module load apptainer/1.3   # 按所在集群实际模块名调整

    export TMPDIR="${SLURM_TMPDIR:-/tmp}"
    mkdir -p logs "$TMPDIR/tricys_run"

    apptainer exec \
      --bind "$PWD:/workspace/tricys" \
      --bind "$TMPDIR/tricys_run:/tmp" \
      "$PWD/tricys_latest.sif" \
      tricys run -c /workspace/tricys/my_sweep.yaml --turbo --diagnose
    ```

    !!! tip "集群 I/O 优化建议"
        建议将 `temp/` 与中间产物挂载至计算节点高速本地暂存盘（`$SLURM_TMPDIR`），并在 `scenario.variableFilter` 中仅保留所需观测量，避免共享文件系统 I/O 成为瓶颈。

---

## 2. 5 分钟极速上手（最小示例与内置算例） {#quickstart}

### 2.1 最小可运行闭环示例

将以下 Schema 2.0 配置保存为仓库根目录下的 `quickstart_cycle.yaml`，10 秒内即可完成 2000 小时全厂氚循环动态仿真并提取核心自持指标：

```yaml
version: "2.0"
model:
  fileName: "tricys/example/example_data/example_model_single/example_model.mo"
  modelName: "example_model.Cycle"
scenario:
  time_base: "second"         # 底层模型为 SI 秒基准，配置输入统一用小时 (h)
  stopTime: 2000.0            # 仿真时长 2000 h (约 83.3 d)
  stepSize: 0.5               # 通信步长 0.5 h
  method: "dassl"
  variableFilter: "time|sds.I[1]|blanket.I[1]"
task:
  type: "simulate"
  parameters:
    blanket.TBR: 1.10         # 包层氚增殖比
    plasma.fb: 0.05           # 等离子体燃烧份额
  metrics:
    peak_inventory:
      source: "sds.I[1]"
      evaluate: "peak_value"
    final_inventory:
      source: "sds.I[1]"
      evaluate: "final_value"
    startup_inventory:
      source: "sds.I[1]"
      evaluate: "startup_inventory"
visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    formats: ["markdown"]
```

```bash
# 1. 静态校验配置语法与字段类型（预期退出码 0）
tricys validate -c quickstart_cycle.yaml

# 2. 执行仿真并挂载四级自愈诊断屏障
tricys run -c quickstart_cycle.yaml --diagnose
```

#### 预期输出与数值核验基准

运行完成后（退出码 `0`），可对照下表与曲线验证本地或容器环境计算精度：

| 核验指标（`results/summary_metrics.csv`） | 实测基准值 | 单位 | 物理含义 |
| :--- | ---: | :---: | :--- |
| `peak_inventory`（`sds.I[1]` 峰值） | **`3000.00`** | `g` | 初始装填量 $I_S^0$ |
| `SDS` 谷底存量 $I_{\min}$ | **`986.84`** | `g` | 出现在拐点时刻 $t_m = 109.0\ \text{h}$ |
| `startup_inventory`（最小启动亏空 $I_0 - I_{\min}$） | **`2013.16`** | `g` | 维持不枯竭所需的动态启动净亏空 |
| `final_inventory`（$2000\ \text{h}$ 终态） | **`2566.14`** | `g` | 越过拐点后稳步净积累回升 |
| `blanket.I[1]`（$2000\ \text{h}$ 包层终态） | **`235.17`** | `g` | 增殖包层动态滞留平衡 |

![2000 h 最小闭环示例全厂氚存量演化曲线](../assets/images/mwe_cycle_output.png)

### 2.2 一键运行 12 大内置任务示例

```bash
# 查看全部 12 个官方 V2.0 示例并批量静态校验
tricys example --list
tricys example --validate

# 运行示例 01（多工况参数扫描，默认结束后输出带 Token 的交互可视化链接）
tricys example --run 1
```

=== "无头服务器 / 批处理模式"

    ```bash
    # 跳过可视化服务启动，仅产出 HDF5、CSV 与三格式报告
    tricys example --run 1 --no-vis
    ```

=== "直接调用 CLI + 自愈诊断屏障"

    ```bash
    tricys run \
      -c tricys/example/example_data/v2_examples/01_sweep_startup_self_sufficiency.yaml \
      --diagnose
    ```

---

## 3. 仿真产物、自动报告与 Web 服务 {#outputs}

运行完成后，结果目录自动交付：

- **HDF5 仓储与汇总 CSV**：`/jobs` 存储参数矩阵，`/results` 保存全工况轨迹，`/summary` 汇集 `peak_inventory`、`final_inventory` 与 `startup_inventory`；
- **三格式工程报告**：同步导出 **Markdown（`.md`）**、**Word（`.docx`）** 与 **PDF（`.pdf`）** 工程对比报告；
- **带鉴权 Token 的交互链接**：终端打印如 `http://localhost:8050/hdf5/?token=...` 直达链接；
- **结构化诊断文件**（开启 `--diagnose` 且异常时）：在当前工作目录写出含 `error_code` 与 `suggested_fix` 的 `diagnostics.json`。

| All-in-One 内置 Web 服务 | 宿主机访问地址 | 核心用途 |
| :--- | :--- | :--- |
| **统一 Web 控制台（Nginx 网关）** | `http://localhost:8080` | Vue 3 工程工作台，反代 `/`、`/api/`、`/goview/`、`/hdf5/` |
| **数字孪生大屏（GoView）** | `http://localhost:8080/goview/` *（或 `:3020`）* | 全厂氚循环运行遥测监控看板 |
| **HDF5 科学交互图（Dash）** | `http://localhost:8080/hdf5/` *（或 `:8050`）* | 多工况轨迹叠加与自持边界交互切片 |
| **FastAPI 接口文档** | `http://localhost:8000/docs` | OpenAPI / Swagger 交互式 REST 调试 |

??? tip "可选：在容器内启动图形化建模工具 `OMEdit`"
    在 Windows 11（WSLg）或带 X11 的 Linux 桌面环境下，可在容器终端执行 `OMEdit &`，双轨透传桥接将直接显示图形化建模界面并默认载入 `example_model` 模型库。

---

## 4. 从 V1 无缝迁移至 V2 {#migration}

TRICYS V2.0 通过 `is_v2_config(data)`（`tricys/core/schema.py`）对存量 V1 JSON 配置与历史模型提供 **100% 向后兼容**——旧配置无需修改即可直接以 `tricys run -c old_config.json`（或兼容命令 `tricys basic` / `tricys analysis`）运行，历史算例完整归档于 `tricys/example/example_data/v1_examples_legacy/`。

| 维度 | V1.x | V2.0 |
| :--- | :--- | :--- |
| **配置规范** | 扁平 JSON（`paths`、`simulation`、`analysis_case`） | 五大支柱 Schema 2.0 YAML/JSON（`model`、`scenario`、`task`、`visualizer`、`plugins`） |
| **CLI 入口** | `tricys basic` / `tricys analysis` | 统一 `tricys run -c <cfg> --diagnose`、`tricys validate`、`tricys compile` |
| **时间量纲** | 隐式小时假设（硬编码 `/ 24`、`/ 8760`） | 用户默认输入小时；`scenario.time_base`（`second` / `hour`）显式解耦模型基准与底层 SI 秒 |
| **后处理职责** | 指标提取阶段可能反向拉起仿真 | 严格只读消费者；二分寻优闭环移至仿真执行层 |

=== "V1 JSON（存量格式）"

    ```json
    {
      "paths": { "package_path": "example_model.mo" },
      "simulation": {
        "model_name": "example_model.Cycle",
        "stop_time": 2000.0,
        "step_size": 0.5,
        "method": "dassl"
      },
      "simulation_parameters": { "blanket.TBR": 1.15 }
    }
    ```

=== "V2 YAML（Schema 2.0）"

    ```yaml
    version: "2.0"
    model:
      fileName: "example_model.mo"
      modelName: "example_model.Cycle"
    scenario:
      time_base: "hour"   # 历史小时制模型填 "hour"，最新 SI 秒制模型填 "second"
      stopTime: 2000.0
      stepSize: 0.5
      method: "dassl"
    task:
      type: "simulate"
      parameters:
        blanket.TBR: 1.15
    ```

**推荐四步升级流程**：

1. 静态审查与符号自省：`tricys model review path/to/model.mo ModelName --json` 与 `tricys model inspect path/to/model.mo ModelName --json`；
2. 显式声明 `scenario.time_base`（旧小时模型填 `"hour"`，SI 秒模型填 `"second"`）；
3. 参照 `v2_examples/` 改写为 Schema 2.0 YAML 并执行 `tricys validate -c my_v2_case.yaml`；
4. 挂载自愈屏障运行：`tricys run -c my_v2_case.yaml --diagnose`。

---

## 下一步

<div class="grid cards" markdown>

-   :material-map-marker-path:{ .lg .middle } **按工程目标选型**

    ---

    进入 [任务选型决策树](../guides/index.md) 快速定位扫参、Sobol、FOC、多尺度协同与双层优化示例。

-   :material-file-code-outline:{ .lg .middle } **掌握 Schema 2.0**

    ---

    阅读 [Schema 2.0 配置指南](../guides/schema_configuration.md) 与 [完整规约](../reference/schema_2_0_spec.md) 编写自定义任务。

-   :material-lifebuoy:{ .lg .middle } **排错与环境支持**

    ---

    遇到时基、权限或求解收敛问题，查阅 [常见问题与排错手册](../reference/troubleshooting.md)。

</div>
