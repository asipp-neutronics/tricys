# 常见问题与排错手册

本手册整理了 TRICYS V2.0 在容器部署、模型时基、质量守恒审计、多尺度协同与插件扩展中最常遇到的问题及标准排查路径。

!!! tip "第一步：优先开启 `--diagnose`"
    绝大多数运行期问题可通过 `tricys run -c <cfg.yaml> --diagnose` 自动归因并输出结构化 `diagnostics.json`（详见 [四级自愈树与诊断屏障](self_healing_tree.md)）。

---

## 1. 环境与容器部署

??? question "Q1: 容器内生成的 `results/` 或输出目录在宿主机无法写入或属主为 `root`？"
    始终使用非特权用户 **`-u appuser`**（UID 1000）进入容器：
    ```bash
    docker exec -it -u appuser tricys_allinone bash
    ```
    若此前误用 `root` 写入了目录，请在宿主机执行 `chown -R $(id -u):$(id -g) results/`（Linux/WSL）或在容器内修正权限。

??? question "Q2: 在无图形界面的 SSH 服务器或 CI 中运行 `tricys example --run 1` 时卡住或报浏览器/X11 错误？"
    - 批处理或无头环境请附加 `--no-vis` 参数跳过启动交互可视化：`tricys example --run 1 --no-vis`；
    - 或在配置文件中设置 `visualizer.launch_on_finish: false`；
    - `OMEdit &` 仅在需要图形化编辑 `.mo` 模型时按需使用（需 Windows 11 WSLg 或 Linux X11）。

??? question "Q3: 运行示例 08（DWSIM）、09（FESTIM）或 10（h2iso）时报外部求解器缺失？"
    - **示例 08（DWSIM 9.0.5 + .NET 8）** 与 **示例 09（FESTIM 2.0 / DOLFINx + OMSimulator）** 依赖 `ghcr.io/asipp-neutronics/tricys:latest` All-in-One 镜像，不随 `pip install -e .` 安装；
    - **示例 10（`h2iso`）** 的 `injection_type: "handler"` 实时求解模式需将 `h2iso` 仓库克隆至同级目录 `../h2iso`（`docker-compose.yml` 通过 `H2ISO_PATH` 控制挂载，伴随基准脚本通过 `H2ISO_ROOT` 指定）；若仅测试参数注入闭环，可将 `injection_type` 设为 `"file"` 直接复用既有 `override_cycle.txt`。

---

## 2. 时基、模型加载与求解器收敛

??? question "Q4: 仿真结果时间轴快/慢了 3600 倍？"
    TRICYS V2.0 规定配置中的 `startTime`、`stopTime`、`stepSize` 统一以**小时（`h`）**输入，而底层 Modelica 模型可能以秒（`time_scale = 3600`）或小时（`time_scale = 1`）编写：

    1. 运行 `tricys model review path/to/model.mo ModelName --json` 核查模型的实际 `time_scale`；
    2. 秒制模型设置 `scenario.time_base: "second"`（默认），历史 V1 小时制模型必须显式设置 `scenario.time_base: "hour"`。

??? question "Q5: 加载多文件 Modelica 包（`package.mo`）时 OMC 报找不到子模型？"
    请确保使用 TRICYS **2.0.1 及以上版本**（已在加载前自动将完整包目录暂存至与包名一致的隔离目录，避免 OMPython 4 将 `package.mo` 与同目录子 `.mo` 文件分离）。

??? question "Q6: 出现 `ERR_SOLVER_STEP_UNDERFLOW` 或刚性脉冲仿真发散？"
    - 在 `scenario` 中将 `method` 从 `dassl` 切换为 `ida` 或适当放宽 `tolerance`（如 `1e-5`）；
    - 检查初始启动装填量 $I_S^0$ 是否过小导致储罐库存下冲为负（`ERR_NEGATIVE_INVENTORY`）；
    - 精简 `scenario.variableFilter`（避免 `".*"` 写出巨量无用列导致磁盘 I/O 瓶颈）。

---

## 3. 质量守恒审计、退出码与协同仿真

??? question "Q7: `task.auditor.patterns.inventory` 写 `"*.I[1]"` 匹配不到 `sds.I[1]`？"
    `auditor.patterns` 底层使用 Python `fnmatch`，方括号 `[1]` 会被解析为字符类（匹配字符 `'1'` 而非字面量 `[1]`）。匹配带数组下标的 Modelica 变量时，必须用 `?` 转义方括号：
    ```yaml
    auditor:
      enabled: true
      patterns:
        inventory: ["*.I?1?"]
    ```

??? question "Q8: 审计报告出现 `status: "unconfigured"`（`configured: false`）是什么意思？"
    表示配置中开启了 `auditor.enabled: true`，但未提供 `patterns.inventory`。TRICYS 2.0.2+ 会降级为告警并在报告中显式标记 `unconfigured`，绝不伪报审计通过。若配置了 `patterns` 但未匹配到任何模型变量，初始化阶段将直接抛出 `AuditorInitializationError`。

??? question "Q9: 批量扫描中仅个别工况失败，为什么整个 CLI 返回非零退出码？"
    自 **2.0.1** 起，TRICYS 强制执行严格失败传播策略：任一仿真作业失败均抛出 `JobExecutionError` 并返回退出码 `1`，避免 CI 或自动化脚本在结果缺行时误判成功。请结合 `--diagnose` 或日志定位具体失败的 `job_id`。

??? question "Q10: `offline_table` / `online_step` 配置了 `substitute_model` 报错？"
    三大协同范式对模型替换有严格边界：
    - `offline_table` 与 `online_step` **严禁**指定 `substitute_model`；
    - 仅 `parameter_injection` 模式**必须**显式指定 `substitute_model` 与 `substitute_file`。

---

## 4. 自定义插件与 AST 安全沙箱

??? question "Q11: 加载外部 Python 插件时报 `SecurityValidationError`？"
    `PluginRegistry`（`tricys/workflow/registry.py`）在执行外部插件前会进行 AST 静态安全扫描，禁止导入 `subprocess`、`pty`、`commands`、`multiprocessing`、`threading`、`socket`、`urllib.request`、`http.client`、`requests`，以及调用 `eval()`、`exec()`、`compile()`、`__import__()` 和 `os.system`、`os.popen`、`os.spawn*`、`os.exec*`、`os.remove`、`os.unlink`、`os.rmdir`、`shutil.rmtree`。请先用纯内存测试命令快速自检：
    ```bash
    tricys plugin test path/to/my_plugin.py --json
    ```
