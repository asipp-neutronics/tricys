# 可视化平台

除命令行与 Python API 外，TRICYS V2.0 在 All-in-One 容器内原生交付覆盖**建模、3D 实时监控与科学数据分析**三大环节的可视化平台：**OMEdit 图形化建模**、**三维可视化平台**（`tricys_visual` + `tricys_backend` + `tricys_goview`）以及 **HDF5 交互看板与自动报告引擎**（`tricys/visualizer/`）。

```mermaid
flowchart LR
    User["宿主机浏览器 / WSLg-X11"] -.->|"WSLg / X11"| OME["1. OMEdit<br>图形化 Modelica 拓扑建模"]
    User --> GW["Nginx 统一网关 (:8080)"]
    GW -->|"/"| VUE["2. 三维可视化平台<br>tricys_visual (Vue 3 + Three.js)<br>tricys_goview (/goview/) · FastAPI (:8000)"]
    GW -->|"/hdf5/"| DASH["3. HDF5 交互看板 (:8050)<br>tricys/visualizer (Dash + Plotly + 自动报告)"]
    OME -->|"双向热挂载 .mo"| Core["TRICYS V2.0 核心引擎"]
    VUE <-->|"WebSocket / FIFO 队列"| Core
    Core --> H5[("HDF5 仓储 + MD/DOCX/PDF 报告")]
    H5 --> DASH
    H5 --> VUE
```

---

## 一键启动与入口总览

```bash
docker pull ghcr.io/asipp-neutronics/tricys:latest
docker compose up -d
docker compose ps   # 等待 tricys_allinone 状态变为 healthy
```

| 模块 | 入口方式 / 地址 | 核心技术栈 | 适用环节 |
| :--- | :--- | :--- | :--- |
| **[1. OMEdit](omedit.md)** | 容器内 `OMEdit &`（WSLg / X11 透传） | OpenModelica 1.27.2 + 离线 MSL `3.2.3/4.0.0/4.1.0` | 图形化 `.mo` 拓扑搭建与组件连线编辑 |
| **[2. 三维可视化平台](web_3d_platform.md)** | `http://localhost:8080` *(大屏 `/goview/` · API `:8000/docs`)* | `tricys_visual` (Vue 3 + Three.js) + `tricys_backend` (FastAPI) + `tricys_goview` | 3D 数字孪生、参数表单、WebSocket 监控与低代码大屏 |
| **[3. HDF5 交互看板](hdf5_explorer.md)** | `http://localhost:8080/hdf5/` *(或 `:8050`)* | `tricys/visualizer/` (Dash + Plotly + PyTables + 报告引擎) | 多工况核外切片叠加、KPI 对比与三格式自动报告 |

---

## 分节使用手册

<div class="grid cards" markdown>

-   :material-vector-polyline-edit:{ .lg .middle } **1. OMEdit**

    ---

    WSLg/X11 图形界面透传、离线标准库加载与宿主机 `.mo` 模型双向热挂载建模流。

    [:octicons-arrow-right-24: 阅读手册](omedit.md)

-   :material-cube-scan:{ .lg .middle } **2. 三维可视化平台**

    ---

    Vue 3 + Three.js 3D 主控台、FastAPI 异步任务队列、WebSocket 实时监控与 GoView 数字孪生大屏。

    [:octicons-arrow-right-24: 阅读手册](web_3d_platform.md)

-   :material-chart-areaspline:{ .lg .middle } **3. HDF5 交互看板**

    ---

    Dash/Plotly 核外多工况曲线叠加、HMAC-SHA256 鉴权令牌与 `visualizer.report` 自动报告定制。

    [:octicons-arrow-right-24: 阅读手册](hdf5_explorer.md)

</div>
