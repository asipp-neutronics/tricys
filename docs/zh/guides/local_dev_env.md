# 本地开发环境（FESTIM）

## 1. 适用场景与前提

本页记录在本机运行 **FESTIM（FEniCS 求解器）与 TRICYS 耦合算例** 的环境做法。以下步骤对应 2026-11-18 首次完整验证通过的环境；路径和版本可按自己的机器调整。

- micromamba 2.10，示例安装路径为 `/home/gw/opt/micromamba`（按自己的安装位置替换）。
- 环境名：`festim`；Python 3.12.16；FESTIM 2.2；dolfinx 0.11.0；io4dolfinx 1.5.1；scifem 0.27.1。
- TRICYS 以 editable 方式安装；OMSimulator 与 fmpy 一并安装并可用。
- 本页示例算例：`tricys/example/example_data/v2_examples/09_cosim_online_step.yaml`（算例 9，运行名 `09_cosim_online_step`）。

## 2. 环境搭建

### a. 创建环境并固定 Python 版本

重建环境时请显式钉住 `python=3.12`。若环境解算落到 Python 3.14，这组钉版本依赖无法完整安装，安装或首次运行会失败。

```shell
# /home/gw/opt/micromamba 是示例路径，按自己的安装位置替换
/home/gw/opt/micromamba/bin/micromamba create -n festim python=3.12
/home/gw/opt/micromamba/bin/micromamba install -n festim -c conda-forge \
  festim=2.2 fenics-dolfinx=0.11.0 io4dolfinx=1.5.1 scifem=0.27.1
```

conda 包名是 `fenics-dolfinx`，Python 侧 `import` 名仍是 `dolfinx`。

在仓库根目录把 TRICYS 安装进该环境（不要改成系统 Python）：

```shell
# /home/gw/opt/micromamba 是示例路径，按自己的安装位置替换
/home/gw/opt/micromamba/envs/festim/bin/python -m pip install -e .
```

### b. 检查版本

```shell
# /home/gw/opt/micromamba 是示例路径，按自己的安装位置替换
/home/gw/opt/micromamba/envs/festim/bin/python - <<'PY'
import sys
import festim
import dolfinx
print(sys.version)
print("festim", festim.__version__)
print("dolfinx", dolfinx.__version__)
PY
```

## 3. 运行前必须设置的环境变量

FEniCS 的 JIT 编译缓存不能写入只读的默认目录。必须把 XDG 缓存目录指向可写位置；只设置 `FENICS_CACHE_DIR` 不够，实测仍会写入 `~/.cache/fenics`。

```shell
export XDG_CACHE_HOME="$PWD/.cache"
mkdir -p "$XDG_CACHE_HOME"
```

## 4. 运行算例 9

在仓库根目录执行下面的命令；用环境内的解释器，不要走 `micromamba run`：

```shell
export XDG_CACHE_HOME="$PWD/.cache"
/home/gw/opt/micromamba/envs/festim/bin/python -m tricys.main run \
  -c tricys/example/example_data/v2_examples/09_cosim_online_step.yaml --diagnose
```

`--diagnose` 只在运行出错时额外写出 `diagnostics.json` 并以退出码 1 结束；运行成功不产生该文件。去掉它即为常规运行。

## 5. 三个已知坑与解法

| 现象 | 根因 | 做法 |
| --- | --- | --- |
| `micromamba run` 卡住，或报 `~/.cache/mamba/proc.lock` 只读 | `micromamba run` 会尝试锁定只读的 mamba 缓存 | 直接调用 `/home/gw/opt/micromamba/envs/festim/bin/python`（示例路径，按自己的安装位置替换），绕开 `micromamba run` |
| 首次求解在 JIT 阶段因 `~/.cache/fenics` 只读失败 | FEniCS JIT 默认写入只读的用户缓存目录 | 设置 `XDG_CACHE_HOME` 为仓库内可写目录；只设 `FENICS_CACHE_DIR` 不足以解决 |
| 首次 solve 落到 Python 3.14，钉版本依赖在 3.14 下无法完整安装 | 环境未固定 Python 主版本 | 重建环境时使用 `python=3.12`，再安装 FESTIM 2.2、fenics-dolfinx 0.11.0、io4dolfinx 1.5.1、scifem 0.27.1 |

## 6. 跑通判据：算例 9

在设置 `XDG_CACHE_HOME`、并使用 `envs/festim/bin/python` 后运行 `v2_examples/09_cosim_online_step.yaml`。以下是 2026-11-18 的实测基线；数值均带工况、单位和阈值条件。

| 项目 | 实测值与条件 |
| --- | --- |
| 工况与微步 | 总工况时长 **100 h**；微步 **0.00555 h** |
| 墙钟时间 | 该 100 h 工况墙钟 **5409 s** |
| 输出规模 | `sweep_results.h5` 共 **20000 行**；时间列从 **0 h** 到 **100 h** |
| 存量 | 初始 **3000 g**；末态 **2999.69 g** |
| 质量平衡误差 | **−0.31 g**；告警阈值 **50 g**，终止阈值 **1000 g** |
| 审计器 | `configured=true`；匹配 **14 个**存量变量 |
| 审计器模式匹配 | 示例配置为 `patterns.inventory: ["*.I?1?"]`；`fnmatch` 中 `[` 表示字符类，因此 `I[1]` 应写成 `I?1?` |

若输出不满足上述条件，先检查解释器路径和 `XDG_CACHE_HOME`，再检查输入文件中的时间单位与存量变量模式。

## 7. 相关链接

- [快速开始](quickstart.md)
- [从 TRICYS 1.0 升级到 2.0](migration_v1_to_v2.md)
- [仓库主页](../index.md)

