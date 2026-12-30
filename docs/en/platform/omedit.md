# OMEdit Graphical Modeling Guide

When you prefer inspecting plant-wide tritium fuel cycle diagrams visually, wiring Modelica subsystems by drag-and-drop, or verifying port causality graphically, launch OpenModelica's official **`OMEdit`** directly inside the All-in-One container without installing OpenModelica on the host.

---

## 1. Desktop Forwarding Prerequisites

| Host OS | Display Backend | Requirement |
| :--- | :--- | :--- |
| **Windows 11** | **WSLg** | Built into modern WSL2 + Docker Desktop; no third-party X server required |
| **Linux Desktop** | **X11** | Active X11 session; `docker-compose.yml` mounts `/tmp/.X11-unix` and `DISPLAY` automatically |

---

## 2. Launch & Live Bind-Mounted Modeling Workflow

![OMEdit Graphical Diagram of example_model.Cycle Plant-Wide Tritium Loop](../assets/images/platform/omedit_model_topology.png)

```bash
# 1. Always enter as non-root appuser (UID 1000) to preserve host file ownership
docker exec -it -u appuser tricys_allinone bash

# 2. Launch OMEdit GUI
OMEdit &
```

### Recommended Modeling Loop
1. **Offline Libraries Preloaded**: The container ships **OpenModelica 1.27.2** with offline Modelica Standard Libraries (`3.2.3` / `4.0.0` / `4.1.0`) and preloads `example_model`, enabling full diagram and equation editing even in air-gapped networks;
2. **Instant Host Synchronization**: Because `/workspace/tricys` is live bind-mounted, saving `.mo` edits in `OMEdit` immediately updates your host Git workspace;
3. **Integrated CLI Audit & Execution**:
   ```bash
   # Static health review (residence, decay, time-base & Abdou 1986 conservation checks)
   tricys model review tricys/example/example_data/example_model_single/example_model.mo example_model.Cycle --json

   # Run full simulation with diagnostics
   tricys run -c my_case.yaml --diagnose
   ```

---

## 3. Troubleshooting & Headless Note

- **Window Does Not Appear (Linux X11)**: Run `xhost +local:docker` on the host and verify `echo $DISPLAY` is set inside the container;
- **Headless Servers / HPC Clusters**: Every simulation, sweep, co-simulation, mass audit, and report workflow is 100% headless-native; `OMEdit` is strictly optional for interactive diagram editing.
