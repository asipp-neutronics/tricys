# 三维可视化平台使用手册

TRICYS 三维可视化平台由 **Vue 3 + Three.js Web 主控台（`tricys_visual`）**、**FastAPI 异步后端服务（`tricys_backend`）** 与 **GoView 数字孪生大屏（`tricys_goview`）** 三部分协同构成，为聚变堆燃料循环提供零命令行门槛的 3D 交互、实时监控与大屏展示能力。

---

## 1. 服务入口与健康检查

通过 `docker compose up -d` 启动 All-in-One 容器后，所有服务由 Nginx 网关统一聚合暴露：

| 服务入口 | 访问地址 | 工程职责 |
| :--- | :--- | :--- |
| **三维 Web 主控台** | `http://localhost:8080` | Vue 3 + Three.js 控制台，集成模型编辑、任务监控、3D 视图与结果浏览 |
| **GoView 数字孪生大屏** | `http://localhost:8080/goview/` *（或独立 `:3020`）* | 低代码聚变堆运行遥测大屏与定制 3D 模型组件展示 |
| **FastAPI 交互文档（Swagger）** | `http://localhost:8000/docs` | 在线浏览并调试全部 RESTful API 与 `/api/v2/goview` 适配接口 |
| **后端健康探针** | `http://localhost:8000/api/v1/health` | 返回服务存活状态（`curl http://localhost:8000/api/v1/health`） |

---

## 2. 核心功能体系

### 2.1 Three.js 3D 数字孪生与可视化组件编辑器（`tricys_visual`）

![TRICYS VIS Studio 三维数字孪生场景与 17 节点拓扑视口](../assets/images/platform/web_3d_workbench.png)

- **3D 数字孪生视口**：深度集成 Three.js 引擎，支持聚变堆氚燃料循环核心工艺单元的交互式三维呈现（支持 3D/2D 视图切换、节点树浏览与布局快照保存）；
- **可视化参数与拓扑编辑**：以表单与图形方式配置 Modelica 组件参数（如 `blanket.TBR`、`plasma.fb`、滞留时间与扫参矩阵）及网络连接；
- **内置结果分析器**：集成文件浏览器与解析器，支持实时渲染 Markdown 工程报告，并一键跳转至 [HDF5 交互看板](hdf5_explorer.md)。

### 2.2 异步 FIFO 调度与 WebSocket 实时监控（`tricys_backend`）

![TRICYS VIS Monitor 任务队列状态看板与 WebSocket 实时日志流](../assets/images/platform/web_task_monitor.png)

- **队列化任务生命周期管理**：后端基于 FastAPI + `SQLModel`（SQLite）+ `asyncio.Queue` 实现异步提交与 FIFO 排队调度，内置故障恢复、工作区自动清理与结果归档；
- **WebSocket 实时可观测性**：仿真运行期间实时推送求解日志流、进度百分比与关键 KPI 指标，前端动态刷新；
- **高性能 HDF5 切片接口**：面向多 Job 参数扫描提供后端按需切片与元数据查询 API。

### 2.3 GoView 低代码数字孪生大屏（`tricys_goview`）

![GoView 3D 数字孪生大屏：左侧可拖拽 TRICYS 3D 场景资产与右侧实时 SDS/ISS 库存折线、柱状及占比图](../assets/images/platform/goview_dashboard.png)

- **与主控台 iframe 深度联动**：无缝嵌入 `tricys_visual` 并通过消息通道（postMessage）注入当前项目与任务上下文；
- **`/api/v2/goview` 协议适配**：自动对接 `tricys_backend`，将包层产氚速率、SDS 储罐库存与审计指标映射至大屏仪表盘、时序折线及定制 3D 模型加载组件。

!!! note "许可证说明"
    `tricys_visual` 与 `tricys_backend` 采用 **Apache-2.0** 协议；`tricys_goview` 基于开源 GoView 定制并沿用 **MIT License**，二次分发时请保留上游版权声明及 `LICENSE` / `NOTICE` 文件。

---

## 3. 独立二次开发与环境变量

=== "后端服务（`tricys_backend`）"

    ```bash
    cd tricys_backend
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
    ```

=== "三维前端（`tricys_visual`，Node.js >= 16）"

    ```bash
    cd tricys_visual
    npm install
    npm run dev        # HMR 本地开发
    # npm run build    # 生产静态构建
    ```

=== "GoView 大屏（`tricys_goview`，Node.js >= 16.14）"

    ```bash
    cd tricys_goview
    pnpm install       # 或 npm install
    pnpm dev
    # pnpm build
    ```

`tricys_visual` 根目录 `.env` / `.env.local` 支持以下核心变量：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `VITE_API_URL` | `http://localhost:8000/api/v1` | `tricys_backend` REST API 地址 |
| `VITE_GOVIEW_URL` | 容器网关 `/goview/` | 嵌入式 GoView 大屏服务地址 |

> 底层数据仓储与服务分层架构详见 [仓储、可视与报告](../theory/data_storage_and_reporting.md)。
