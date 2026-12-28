# HDF5 交互分析看板

TRICYS 内置基于 **Dash + Plotly + PyTables** 的科学级 HDF5 交互分析看板（`tricys/visualizer/`），面向大规模多工况参数扫描（`sweep`）、全局灵敏度（`sensitivity`）与自持优化（`optimize`）结果提供核外高速切片与曲线叠加分析。

---

## 1. 三种启动与使用模式

### 1.1 随仿真自动触发（默认体验）
当 Schema 2.0 配置中启用 `visualizer.enabled: true`（或运行 `tricys example --run 1`）时，仿真结束后终端自动打印带鉴权令牌的访问链接：

```text
http://localhost:8050/hdf5/?token=<HMAC-SHA256-signed-token>
```

在无头服务器或 HPC 批处理环境下，附加 `--no-vis` 或设置 `visualizer.launch_on_finish: false` 即可跳过浏览器拉起，仅落盘 HDF5 文件与报告。

### 1.2 本地打开任意 `.h5` 结果文件（共享端口模式）
直接对已有 HDF5 文件拉起可视化服务（默认监听 `:8050`，若该端口已有共享服务运行则自动复用并签发新会话令牌）：

```bash
# 打开指定 HDF5 文件并自动在浏览器打开
python -m tricys.visualizer.main results/sweep_results.h5

# 仅打印链接，不自动拉起浏览器（SSH/容器推荐）
python -m tricys.visualizer.main results/sweep_results.h5 --no-browser

# 指定自定义端口
python -m tricys.visualizer.main results/sweep_results.h5 --port 8055

# 强制关闭目标端口上正在运行的共享 HDF5 服务
python -m tricys.visualizer.main --close --port 8050
```

### 1.3 固定端口多会话服务端模式（`--server-mode`）
在 All-in-One 容器及 Nginx 反向代理（`/hdf5/`）背后，看板以固定端口多会话模式常驻运行，仅按签发的短生命周期令牌动态加载对应 `.h5` 文件：

```bash
python -m tricys.visualizer.main \
  --server-mode \
  --host 0.0.0.0 \
  --port 8050 \
  --base-pathname /hdf5/ \
  --context-dir /data/hdf5_contexts \
  --secret "$HDF5_VISUALIZER_SECRET"
```

---

## 2. 令牌鉴权与环境变量参考

`tricys/visualizer/context.py` 使用 **HMAC-SHA256** 对上下文 ID 签名并在服务端目录持久化不透明上下文 JSON，防止路径穿越与多用户文件冲突：

| 环境变量 / 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `HDF5_VISUALIZER_SECRET` | 回退 `SECRET_KEY` | HMAC-SHA256 令牌签名密钥（生产环境务必覆盖默认值） |
| `HDF5_VISUALIZER_TOKEN_TTL_SECONDS` | `900`（15 分钟） | 会话令牌有效期；过期后自动清理上下文文件并拒绝访问 |
| `HDF5_CONTEXTS_DIR` (`--context-dir`) | `~/.tricys/hdf5_contexts`（容器内 `/data/hdf5_contexts`） | 存放不透明上下文引用 JSON 的持久化目录 |
| `HDF5_VISUALIZER_BASE_URL` (`--base-pathname`) | `/`（容器网关 `/hdf5/`） | 反向代理 URL 前缀 |

- **服务健康探针**：访问 `http://localhost:8050/health`（或反向代理下 `http://localhost:8080/hdf5/health`）可查询服务运行状态与 `server_mode` 标识。

---

## 3. 看板核心分析操作

![HDF5 交互看板：多工况任务筛选表与 3 组脉冲 SDS 库存曲线叠加对比](../assets/images/platform/hdf5_explorer_curves.png)

打开对应 `.h5` 会话后，看板自动解析 HDF5 五大标准节点（`/config`、`/jobs`、`/results`、`/summary`、`/log`）：

1. **多工况参数筛选与切片**：按 `jobs` 表中的扫描参数（如 `blanket.TBR`、`plasma.fb`、脉冲占空比）动态过滤目标 `job_id` 集合，借助 PyTables `where` 核外条件查询避免全表加载爆内存；
2. **多变量时序叠加对比**：同步勾选 `sds.I[1]`、`blanket.I[1]`、`divertor` 等观测量，交互式缩放瞬态拐点、脉冲包络与倍增终点；
3. **汇总指标与日志回溯**：直接审阅 `/summary` 标量 KPI 表（如 `startup_inventory`、`Required_TBR`、`doubling_time`）及 `/log` 运行告警记录。

!!! warning "端口占用排查"
    若启动时报错 `Port 8050 is already occupied by a non-TRICYS-HDF5 service`，请改用 `--port <新端口>` 指定空闲端口，或使用 `--close` 清理残留旧会话。

---

## 4. 配套自动化工程报告（`visualizer.report`）

与 HDF5 交互看板共享同一套 `tricys/visualizer/` 数据底座，Schema 2.0 支持在仿真结束时从 HDF5 仓储自动绘制 300 DPI 图表并导出 **Markdown / DOCX / PDF / HTML** 工程报告（对应 `tricys/core/schema.py` 中的 `ReportConfig` 与 `AIInsightConfig`）：

```yaml
visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    template: "executive_summary"         # executive_summary / comprehensive_dossier / kpi_metrics
    title: "CFEDR 脉冲工况自持边界评估报告"
    formats: ["markdown", "docx", "pdf"]  # 支持 markdown, docx, pdf, html
    output_dir: "reports"
    sections: ["executive_summary", "kpi_metrics_table", "sensitivity_ranking", "safety_audit_summary", "custom_plots"]
    ai_insight:
      enabled: false                      # 可选启用 LLM 物理洞察提炼
      focus_areas: ["startup_inventory_sensitivity", "mass_conservation_audit"]
```

> 报告四阶段流水线（`figures.py` / `templates.py` / `ai_insight.py` / `exporter.py`）架构原理详见 [仓储、可视与报告](../theory/data_storage_and_reporting.md)。
