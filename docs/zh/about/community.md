# 学术引用、贡献指南与开源协议

---

## 1. 学术引用（BibTeX）

若您在学术论文、学位论文或工程技术报告中使用了 TRICYS 平台或其验证基准模型，请引用核心平台文献及相应的参考基准文献：

=== "TRICYS 平台"

    ```bibtex
    @software{tricys2026,
      title   = {TRICYS: A Multi-Scale Integrated Simulation Platform for Fusion Reactor Tritium Fuel Cycle},
      author  = {{TRICYS Development Team (ASIPP)}},
      version = {2.0.2},
      year    = {2026},
      url     = {https://github.com/asipp-neutronics/tricys}
    }
    ```
    *（注：待正式发布归档至 Zenodo / 期刊论文见刊后，将在对应发布版本补充永久 DOI。）*

=== "Abdou 2021 (DEMO)"

    ```bibtex
    @article{abdou2021physics,
      title   = {Physics and technology considerations for the deuterium--tritium fuel cycle and conditions for tritium fuel self-sufficiency},
      author  = {Abdou, M. A. and Riva, M. and Ying, A. and Day, C. and Loarte, A. and Baylor, L. R. and Humrickhouse, P. and Fuerst, T. F. and Cho, S.},
      journal = {Nuclear Fusion},
      volume  = {61},
      number  = {1},
      pages   = {013001},
      year    = {2021},
      doi     = {10.1088/1741-4326/abbf35}
    }
    ```

=== "Jin 2026 (CFEDR)"

    ```bibtex
    @article{jin2026cfedr,
      title   = {CFEDR tritium fuel cycle model and tritium self-sufficiency analysis},
      author  = {Jin, Chuan and Zhang, Xiaokang and Gui, Long and Jiang, Yingwu and Zheng, Shanliang},
      journal = {Fusion Engineering and Design},
      volume  = {228},
      pages   = {115766},
      year    = {2026},
      doi     = {10.1016/j.fusengdes.2026.115766}
    }
    ```

=== "Meschini 2023 (ARC)"

    ```bibtex
    @article{meschini2023arc,
      title   = {Modeling and analysis of the tritium fuel cycle for ARC- and STEP-class D-T fusion power plants},
      author  = {Meschini, Samuele and Ferry, Sara E. and Delaporte-Mathurin, R{\'e}mi and Whyte, Dennis G.},
      journal = {Nuclear Fusion},
      volume  = {63},
      number  = {12},
      pages   = {126005},
      year    = {2023},
      doi     = {10.1088/1741-4326/acf3fc}
    }
    ```

=== "Layer 3 协同基准文献"

    ```bibtex
    @article{wang2022cfetr_iss,
      title   = {Hydrogen isotope inventory evaluation of hydrogen isotopes separation system of CFETR using Aspen Plus simulator},
      author  = {Wang, X. and Zeng, Q. and Shi, W. and Chen, H.},
      journal = {Fusion Engineering and Design},
      volume  = {177},
      pages   = {113078},
      year    = {2022},
      doi     = {10.1016/j.fusengdes.2022.113078}
    }

    @article{shimada2024tritium,
      title   = {Toward a high-fidelity tritium transport modeling for retention and permeation experiments},
      author  = {Shimada, M. and Simon, P.-C. A. and Icenhour, C. T. and Singh, G.},
      journal = {Fusion Engineering and Design},
      volume  = {203},
      pages   = {114438},
      year    = {2024},
      doi     = {10.1016/j.fusengdes.2024.114438}
    }

    @article{zhang2026iiss,
      title   = {Optimization of tritium inventory in an isotope separation system based on Aspen Plus},
      author  = {Zhang, S. and Lan, Y. and Zhang, X. and Zheng, S.},
      journal = {International Journal of Hydrogen Energy},
      volume  = {277},
      pages   = {157600},
      year    = {2026},
      doi     = {10.1016/j.ijhydene.2026.157600}
    }
    ```

---

## 2. 相关开源聚变生态与延伸阅读

TRICYS 深度协同并受益于国际聚变能源开源仿真社区，推荐结合以下互补项目与前沿文献共同阅读：

- **FESTIM 2.0**（DOLFINx 氢同位素反应-输运有限元框架）与 **PathSim / PathSim-Fusion** 多保真度工作流：Delaporte-Mathurin, R., MacDonald, R., Dark, J., Rother, M., Zulfiqar, T., & Woller, K. B. (2026). *Physics-informed tritium fuel cycle modelling workflow for fusion reactors*, `arXiv:2603.25751`。
- **INL TMAP8 (MOOSE)**：面向材料级氚扩散/俘获/热力学多物理场仿真、组件代理模型与 EMRALD 动态概率风险评估耦合的开源平台。
- **UKAEA BLUEMIRA**：集成托卡马克总体概念设计框架（含早期快速降阶燃料循环约束）。
- **OpenModelica / DWSIM / `h2iso`**：TRICYS V2.0 全开源非因果 DAE 与低温精馏协同底座。

---

## 3. 参与贡献

欢迎通过 [GitHub Issues](https://github.com/asipp-neutronics/tricys/issues) 与 Pull Requests 参与 TRICYS 生态建设：

1. **Bug 反馈**：请在 Issue 中附带最小复现配置（YAML/JSON）、`tricys run --diagnose` 生成的 `diagnostics.json` 以及运行环境（All-in-One 镜像 Digest 或本地 Python / OpenModelica 版本）。
2. **代码与文档 PR 提交前检查**：
   ```bash
   # 代码格式与静态检查
   ruff check .
   black --check .

   # 核心快速回归测试与文档严格构建
   pytest -m build_test
   mkdocs build --strict
   ```
3. **贡献自定义插件或基准模型**：鼓励以 `PreprocessPlugin` / `PostprocessPlugin` 或 `AbstractTrackProcessor` 标准契约提交扩展模块，并通过 `tricys plugin test <file.py> --json` 自检。

---

## 4. 开源协议

TRICYS 采用 **Apache License 2.0** 协议开源发布（Copyright © 2024–2026 ASIPP）。您可以自由使用、修改、分发及用于商业与科研项目，但须保留原始版权声明与协议文本。完整协议条款请参阅仓库根目录 `LICENSE` 文件。
