# HDF5 Interactive Explorer

TRICYS includes a scientific **Dash + Plotly + PyTables** HDF5 Explorer (`tricys/visualizer/`) built for out-of-core slicing, trajectory overlays, and KPI inspection across large parameter sweeps, global sensitivity campaigns, and optimization runs.

---

## 1. Three Launch Modes

### 1.1 Automatic Post-Run Link (Default)
When `visualizer.enabled: true` is configured in Schema 2.0 (or when running `tricys example --run 1`), TRICYS prints an authenticated session URL upon completion:

```text
http://localhost:8050/hdf5/?token=<HMAC-SHA256-signed-token>
```

On headless servers or HPC clusters, pass `--no-vis` or set `visualizer.launch_on_finish: false` to skip browser launching while preserving all HDF5 outputs and reports.

### 1.2 Open Any Local `.h5` File (Shared-Port Mode)
Inspect any existing HDF5 archive directly (defaults to port `:8050`; reuses an active shared service automatically and issues a fresh session token):

```bash
# Open a specific HDF5 file and launch browser
python -m tricys.visualizer.main results/sweep_results.h5

# Print the tokenized URL without opening a browser (recommended over SSH/Docker)
python -m tricys.visualizer.main results/sweep_results.h5 --no-browser

# Bind to a custom port
python -m tricys.visualizer.main results/sweep_results.h5 --port 8055

# Force-close the running shared HDF5 service on the target port
python -m tricys.visualizer.main --close --port 8050
```

### 1.3 Fixed-Port Multi-Session Server Mode (`--server-mode`)
Inside the All-in-One container behind Nginx (`/hdf5/`), the explorer runs as a persistent multi-session daemon resolving files strictly from signed context tokens:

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

## 2. Token Security & Environment Variables

`tricys/visualizer/context.py` signs opaque context IDs with **HMAC-SHA256** and stores short-lived context JSON records on disk, preventing arbitrary path traversal and multi-user file collisions:

| Environment Variable / Flag | Default | Description |
| :--- | :--- | :--- |
| `HDF5_VISUALIZER_SECRET` | Falls back to `SECRET_KEY` | HMAC-SHA256 signing secret (override in production) |
| `HDF5_VISUALIZER_TOKEN_TTL_SECONDS` | `900` (15 min) | Token lifetime; expired contexts are automatically purged |
| `HDF5_CONTEXTS_DIR` (`--context-dir`) | `~/.tricys/hdf5_contexts` (`/data/hdf5_contexts` in container) | Directory storing opaque context JSON references |
| `HDF5_VISUALIZER_BASE_URL` (`--base-pathname`) | `/` (`/hdf5/` behind Nginx) | Reverse-proxy URL prefix |

- **Health Check**: Query `http://localhost:8050/health` (or `http://localhost:8080/hdf5/health`) to check service health and `server_mode` status.

---

## 3. Interactive Analysis Workflow

![HDF5 Interactive Explorer: Multi-Case Job Filter Table & 3-Case Pulsed SDS Trajectory Overlay](../assets/images/platform/hdf5_explorer_curves.png)

Once opened, the explorer parses the five standardized HDF5 keys (`/config`, `/jobs`, `/results`, `/summary`, `/log`):

1. **Multi-Case Filtering**: Filter `job_id` subsets by swept parameters (`blanket.TBR`, `plasma.fb`, pulse duty factor) using PyTables out-of-core `where` queries without loading entire archives into RAM;
2. **Trajectory Overlays**: Plot `sds.I[1]`, `blanket.I[1]`, and subsystem holdups together to inspect turning points, pulse envelopes, and doubling horizons;
3. **KPI & Log Audit**: Review `/summary` scalar tables (`startup_inventory`, `Required_TBR`, `doubling_time`) alongside captured `/log` warnings.

!!! warning "Port Conflict Troubleshooting"
    If startup reports `Port 8050 is already occupied by a non-TRICYS-HDF5 service`, specify a free port with `--port <port>` or shut down a stale shared service with `--close`.

---

## 4. Companion Automated Engineering Reports (`visualizer.report`)

Sharing the same `tricys/visualizer/` HDF5 backend, Schema 2.0 can automatically render 300 DPI figures and export synchronized **Markdown, DOCX, PDF, and HTML** reports (`ReportConfig` & `AIInsightConfig` in `tricys/core/schema.py`):

```yaml
visualizer:
  enabled: true
  launch_on_finish: false
  report:
    enabled: true
    template: "executive_summary"         # executive_summary / comprehensive_dossier / kpi_metrics
    title: "CFEDR Pulsed Self-Sufficiency Assessment"
    formats: ["markdown", "docx", "pdf"]  # markdown, docx, pdf, html
    output_dir: "reports"
    sections: ["executive_summary", "kpi_metrics_table", "sensitivity_ranking", "safety_audit_summary", "custom_plots"]
    ai_insight:
      enabled: false                      # Optional LLM-assisted physical synthesis
      focus_areas: ["startup_inventory_sensitivity", "mass_conservation_audit"]
```

> For the internal four-stage pipeline (`figures.py`, `templates.py`, `ai_insight.py`, `exporter.py`), see [Storage, Viz & Reports](../theory/data_storage_and_reporting.md).
