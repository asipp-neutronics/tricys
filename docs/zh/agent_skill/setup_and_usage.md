# 安装与接入指南

`skills/tricys-agent/` 遵循通用 **Agent Skill (`SKILL.md` + `references/` + `templates/`)** 标准目录规范，克隆 TRICYS 主仓库后即可零改造接入主流 AI Coding Agent。

---

## 1. 在不同 Agent 客户端中载入技能

=== "仓库内直接发现（推荐）"

    直接将 TRICYS 仓库作为工作区打开后，支持工作区技能自动发现的客户端（如 Antigravity、Claude Code、Codex、Cursor）可直接读取 `skills/tricys-agent/SKILL.md`：

    ```bash
    git clone https://github.com/asipp-neutronics/tricys.git
    cd tricys
    ls skills/tricys-agent/SKILL.md
    ```

=== "全局安装至用户技能目录"

    若希望在任意外部 Modelica 项目目录中也能调用 `tricys-agent`，可将其复制或软链接至对应客户端的全局 skills 目录：

    ```bash
    # 示例：复制至通用个人技能目录（按所用 Agent 实际路径调整）
    mkdir -p ~/.gemini/config/skills/tricys-agent
    cp -r skills/tricys-agent/* ~/.gemini/config/skills/tricys-agent/
    ```

=== "All-in-One 容器协作模式（强烈推荐）"

    遵循技能第 8 条纪律（双端热挂载）：**宿主机 IDE 中的 Agent 负责阅读/编辑 `.mo`、YAML 与插件源码，重型仿真与多尺度协同命令在 `tricys_allinone` 容器内以 `-u appuser` 执行**：

    ```bash
    docker compose up -d
    docker exec -u appuser tricys_allinone tricys run -c /workspace/tricys/run_case.yaml --diagnose
    ```

---

## 2. 典型自然语言任务提示词范例

启用 `tricys-agent` 后，你可以直接用自然语言向 Agent 下达端到端核工程任务，Agent 会自动按七步法完成自省、配置、校验、执行、自愈与报告交付：

### 场景 A：新模型健康审查与多工况扫描
> “使用 `tricys-agent` 审查我的模型 `models/my_demo.mo`（`my_demo.Cycle`），先检查是否存在时基或质量守恒问题并修复，然后对 `blanket.TBR` 在 `[1.05, 1.15, 1.25]` 做参数扫描，计算最小启动库存并输出 Markdown 与 PDF 报告。”

### 场景 B：自主编写自定义后处理插件
> “基于 `example_model.Cycle` 运行 2000 小时仿真，并帮我写一个符合 AST 安全沙箱的自定义后处理插件，统计 `sds.I[1]` 低于 1200 g 的累计告警时长，先用 `tricys plugin test --json` 在内存验证通过后再接入流水线运行。”

### 场景 C：双轨自持逆向优化
> “针对 `cfedr` 脉冲工况，配置双层嵌套二分优化任务联合反演最小启动库存 $I_S^{0*}$ 与临界需求增殖比 $\mathrm{TBR}_R$，开启 `--diagnose` 确保收敛并整理对比结论。”

### 场景 D：多尺度协同仿真配置
> “将我的 `i_iss` 替换接入 `h2iso` 低温精馏参数注入协同（`parameter_injection`），按端口校验规约完成配置并校验通过后运行。”

### 场景 E：多文件标定模型与安全修改门禁
> “帮我在多文件目录包 `MyReactor/package.mo` 上新增一个可配置停机开关（默认保持向后兼容），先跑 `tricys model review --omc-check --json` 核验方程变量平衡，再用模板 13 携带 `aux_files` 与 `override_file` 校验 SHA-256，跑完对比消融与质量守恒审计。”

---

## 3. Agent 机器可读核心 CLI 协议

技能工作流依赖以下确定性、JSON 机器可读的 CLI 原语（完整参数字典见 [CLI 机器可读协议字典](../reference/cli_reference.md)）：

| 阶段 | 核心命令 | 机器可读契约 |
| :--- | :--- | :--- |
| **静态与实编译审查** | `tricys model review <mo\|package.mo> <Model> [--aux-file <dep.mo>] [--profile ssp] [--omc-check] --json` | 输出三轨时基/守恒/初值 Findings 及 `OMC_CHECK_PASSED/FAILED` 方程平衡门禁 |
| **跨文件符号自省** | `tricys model inspect <mo\|package.mo> <Model> [--aux-file <dep.mo>] --json` | 输出 100% 实测参数、带 `category`/`fixed` 分类的存量状态与流股字典 |
| **配置校验** | `tricys validate -c run_case.yaml` | 校验 Schema 2.0 语法、类型与协同模式红线 |
| **插件自检** | `tricys plugin test plugins/my_plugin.py --json` | 毫秒级内存 Mock 沙箱 + AST 安全扫描 |
| **屏障运行** | `tricys run -c run_case.yaml --diagnose` | 失败强制返回 `exit 1` 并写出 `diagnostics.json` |
