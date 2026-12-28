# 3D Visualization Platform Manual

The TRICYS 3D Visualization Platform unifies the **Vue 3 + Three.js Web Console (`tricys_visual`)**, the **FastAPI Async Backend (`tricys_backend`)**, and the **GoView Digital Twin Dashboard (`tricys_goview`)**, delivering interactive 3D visualization, live run monitoring, and low-code telemetry screens without requiring CLI commands.

---

## 1. Service Endpoints & Health Check

Once the All-in-One container is running (`docker compose up -d`), Nginx exposes all endpoints under a unified gateway:

| Endpoint | URL | Role |
| :--- | :--- | :--- |
| **3D Web Console** | `http://localhost:8080` | Vue 3 + Three.js workbench for modeling, live monitoring, 3D views & results |
| **GoView Digital Twin** | `http://localhost:8080/goview/` *(or `:3020`)* | Low-code plant telemetry dashboard with custom 3D model widgets |
| **FastAPI Swagger Docs** | `http://localhost:8000/docs` | Interactive REST API & `/api/v2/goview` endpoint explorer |
| **Backend Health Probe** | `http://localhost:8000/api/v1/health` | Liveness endpoint (`curl http://localhost:8000/api/v1/health`) |

---

## 2. Core Capabilities

### 2.1 Three.js 3D Digital Twin & Visual Component Editor (`tricys_visual`)

![TRICYS VIS Studio Three.js 3D Digital Twin Scene & 17-Node Topology](../assets/images/platform/web_3d_workbench.png)

- **3D Digital Twin Viewport**: Powered by Three.js for interactive 3D inspection of fusion fuel cycle subsystems (supporting 3D/2D toggle, scene tree browsing, and layout snapshots);
- **Visual Parameter & Topology Editor**: Form-driven editing for Modelica parameters (`blanket.TBR`, `plasma.fb`, residence times, sweep matrices) and network links;
- **Integrated Results Analyzer**: Built-in artifact browser, live Markdown report preview, and one-click authenticated links into the [HDF5 Explorer](hdf5_explorer.md).

### 2.2 Async FIFO Queue & Live WebSocket Monitoring (`tricys_backend`)

![TRICYS VIS Monitor Task Queue Dashboard & Live WebSocket Log Stream](../assets/images/platform/web_task_monitor.png)

- **Managed Job Lifecycle**: Built on FastAPI + `SQLModel` (SQLite) + `asyncio.Queue` for FIFO scheduling, fault recovery, workspace cleanup, and archival;
- **Live WebSocket Streaming**: Streams solver logs, execution progress, and KPI updates in real time;
- **High-Throughput HDF5 API**: Serves on-demand HDF5 slicing and metadata queries for multi-job sweeps.

### 2.3 GoView Digital Twin Dashboard (`tricys_goview`)

![GoView 3D Digital Twin Dashboard: Draggable TRICYS 3D Scene Asset with Live SDS/ISS Trajectory, Bar & Share Charts](../assets/images/platform/goview_dashboard.png)

- **Iframe Context Bridge**: Embeds inside `tricys_visual` with runtime context injection and iframe message passing so selected projects and runs stay synchronized;
- **`/api/v2/goview` Adapter**: Binds HDF5 KPIs, blanket breeding rates, and SDS inventories to gauges, trend charts, and custom 3D model loading widgets.

!!! note "Licensing"
    `tricys_visual` and `tricys_backend` are licensed under **Apache-2.0**; `tricys_goview` is a TRICYS-customized fork of GoView released under the **MIT License** (preserve upstream copyright notices, `LICENSE`, and `NOTICE` when redistributing).

---

## 3. Standalone Development & Environment Variables

=== "Backend (`tricys_backend`)"

    ```bash
    cd tricys_backend
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
    ```

=== "3D Frontend (`tricys_visual`, Node.js >= 16)"

    ```bash
    cd tricys_visual
    npm install
    npm run dev        # Local HMR server
    # npm run build    # Production bundle
    ```

=== "GoView Dashboard (`tricys_goview`, Node.js >= 16.14)"

    ```bash
    cd tricys_goview
    pnpm install       # or npm install
    pnpm dev
    # pnpm build
    ```

Key environment variables in `tricys_visual` root `.env` / `.env.local`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VITE_API_URL` | `http://localhost:8000/api/v1` | Base URL for `tricys_backend` REST API |
| `VITE_GOVIEW_URL` | Gateway `/goview/` | Target URL for embedded GoView dashboard |

> For underlying storage and service architecture, see [Storage, Viz & Reports](../theory/data_storage_and_reporting.md).
