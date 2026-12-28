# OMEdit 图形化建模指南

当需要以图形框图方式查看全厂氚燃料循环拓扑、拖拽连接 Modelica 子系统组件或检查端口因果方向时，可直接在 All-in-One 容器内启动 OpenModelica 官方图形化建模工具 **`OMEdit`**，无需在宿主机重复配置 OpenModelica 与标准库。

---

## 1. 桌面图形透传前置条件

| 宿主机操作系统 | 图形显示后端 | 配置要求 |
| :--- | :--- | :--- |
| **Windows 11** | **WSLg** | 默认随新版 WSL2 + Docker Desktop 内置，无需安装第三方 X Server |
| **Linux 桌面** | **X11** | 宿主机已运行 X11，`docker-compose.yml` 已自动挂载 `/tmp/.X11-unix` 与 `DISPLAY` |

---

## 2. 启动与双向热挂载建模流

![OMEdit 图形化编辑 example_model.Cycle 全厂氚循环拓扑](../assets/images/platform/omedit_model_topology.png)

```bash
# 1. 始终以非特权 appuser (UID 1000) 进入容器，确保宿主机文件属主一致
docker exec -it -u appuser tricys_allinone bash

# 2. 启动 OMEdit 图形化界面
OMEdit &
```

### 标准工程建模闭环
1. **离线标准库即开即用**：容器内置 **OpenModelica 1.27.1** 与离线固化的 Modelica 标准库（MSL `3.2.3` / `4.0.0` / `4.1.0`），启动后默认载入 `example_model` 示例库，内网无外网环境亦可完整展开组件图标与方程视图；
2. **图形拓扑修改实时同步宿主机**：容器 `/workspace/tricys` 与宿主机仓库实时双向热挂载，在 `OMEdit` 中保存的 `.mo` 文件直接落盘至宿主机工作区，可直接 `git diff` 审查变更；
3. **保存后无缝接入 CLI 静态审查与仿真**：
   ```bash
   # 静态健康审计（检查滞留、衰变、时基与 Abdou 1986 守恒规则）
   tricys model review tricys/example/example_data/example_model_single/example_model.mo example_model.Cycle --json

   # 符号自省并执行仿真
   tricys run -c my_case.yaml --diagnose
   ```

---

## 3. 常见问题与无头模式说明

- **窗口未弹出（Linux X11）**：在宿主机执行 `xhost +local:docker` 放行本地容器 X11 连接，并确认容器内 `echo $DISPLAY` 非空；
- **无头服务器 / HPC 集群无需 `OMEdit`**：所有正向仿真、批量扫参、多尺度协同、质量审计与报告生成均 100% 支持纯无头 CLI 运行，`OMEdit` 仅为可选的图形化建模辅助工具。
