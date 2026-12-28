# Visualization Platform

Beyond its CLI and Python API, the TRICYS V2.0 All-in-One container delivers an integrated three-part visualization suite spanning **graphical modeling, 3D real-time monitoring, and scientific data exploration**: **OMEdit**, the **3D Visualization Platform** (`tricys_visual` + `tricys_backend` + `tricys_goview`), and the **HDF5 Explorer & Automated Report Engine** (`tricys/visualizer/`).

```mermaid
flowchart LR
    User["Host Browser / WSLg-X11"] -.->|"WSLg / X11"| OME["1. OMEdit<br>Graphical Modelica Modeling"]
    User --> GW["Nginx Unified Gateway (:8080)"]
    GW -->|"/"| VUE["2. 3D Visualization Platform<br>tricys_visual (Vue 3 + Three.js)<br>tricys_goview (/goview/) · FastAPI (:8000)"]
    GW -->|"/hdf5/"| DASH["3. HDF5 Explorer (:8050)<br>tricys/visualizer (Dash + Plotly + Reports)"]
    OME -->|"Live Bind-Mount .mo"| Core["TRICYS V2.0 Core Engine"]
    VUE <-->|"WebSocket / FIFO Queue"| Core
    Core --> H5[("HDF5 Store + MD/DOCX/PDF Reports")]
    H5 --> DASH
    H5 --> VUE
```

---

## One-Command Startup & Entry Points

```bash
docker pull ghcr.io/asipp-neutronics/tricys:latest
docker compose up -d
docker compose ps   # Wait until tricys_allinone reports healthy
```

| Module | Access Method / URL | Stack | Stage |
| :--- | :--- | :--- | :--- |
| **[1. OMEdit](omedit.md)** | `OMEdit &` inside container (WSLg / X11) | OpenModelica 1.27.1 + offline MSL `3.2.3/4.0.0/4.1.0` | Visual `.mo` topology & diagram authoring |
| **[2. 3D Visualization Platform](web_3d_platform.md)** | `http://localhost:8080` *(Dashboard `/goview/` · API `:8000/docs`)* | `tricys_visual` (Vue 3 + Three.js) + `tricys_backend` (FastAPI) + `tricys_goview` | 3D digital twin, parameter forms, WebSocket logs & GoView |
| **[3. HDF5 Explorer](hdf5_explorer.md)** | `http://localhost:8080/hdf5/` *(or `:8050`)* | `tricys/visualizer/` (Dash + Plotly + PyTables + Reports) | Multi-case out-of-core slicing, KPIs & automated reports |

---

## Module Manuals

<div class="grid cards" markdown>

-   :material-vector-polyline-edit:{ .lg .middle } **1. OMEdit**

    ---

    WSLg/X11 desktop forwarding, offline MSL libraries, and live bind-mounted `.mo` authoring workflow.

    [:octicons-arrow-right-24: Read Manual](omedit.md)

-   :material-cube-scan:{ .lg .middle } **2. 3D Visualization Platform**

    ---

    Vue 3 + Three.js 3D workbench, FastAPI FIFO queue, live WebSocket monitoring, and GoView digital twin dashboard.

    [:octicons-arrow-right-24: Read Manual](web_3d_platform.md)

-   :material-chart-areaspline:{ .lg .middle } **3. HDF5 Explorer**

    ---

    Dash/Plotly out-of-core trajectory overlays, HMAC-SHA256 tokens, and `visualizer.report` customization.

    [:octicons-arrow-right-24: Read Manual](hdf5_explorer.md)

</div>
