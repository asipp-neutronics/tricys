# Citation, Contributing & License

---

## 1. Academic Citation (BibTeX)

If you use TRICYS or its V&V benchmarks in academic papers, theses, or engineering reports, please cite the platform and relevant benchmark studies:

=== "TRICYS Platform"

    ```bibtex
    @software{tricys2026,
      title   = {TRICYS: A Multi-Scale Integrated Simulation Platform for Fusion Reactor Tritium Fuel Cycle},
      author  = {{TRICYS Development Team (ASIPP)}},
      version = {2.0.2},
      year    = {2026},
      url     = {https://github.com/asipp-neutronics/tricys}
    }
    ```
    *(Note: A permanent Zenodo software archive DOI / journal publication DOI will be appended upon formal archival release.)*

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

=== "Layer 3 Co-Sim References"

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

## 2. Related Open-Source Fusion Ecosystem & Reading

TRICYS interoperates with and complements the broader open-source fusion modeling community:

- **FESTIM 2.0** (DOLFINx hydrogen reaction-transport FEM) & **PathSim / PathSim-Fusion** multi-fidelity workflow: Delaporte-Mathurin, R., MacDonald, R., Dark, J., Rother, M., Zulfiqar, T., & Woller, K. B. (2026). *Physics-informed tritium fuel cycle modelling workflow for fusion reactors*, `arXiv:2603.25751`.
- **INL TMAP8 (MOOSE)**: Open-source NQA-1 framework for 1D–3D tritium diffusion/trapping physics, component surrogates, and EMRALD dynamic PRA coupling.
- **UKAEA BLUEMIRA**: Integrated tokamak conceptual design framework incorporating reduced-order fuel cycle sizing.
- **OpenModelica / DWSIM / `h2iso`**: Core open-source acausal DAE and cryogenic distillation engines integrated with TRICYS V2.0.

---

## 3. Contributing

Contributions, bug reports, and feature proposals are welcome via [GitHub Issues](https://github.com/asipp-neutronics/tricys/issues) and Pull Requests:

1. **Bug Reports**: Include a minimal reproducing YAML/JSON config, the `diagnostics.json` output from `tricys run --diagnose`, and your runtime environment (All-in-One Docker image digest or local Python / OpenModelica versions).
2. **Pre-PR Verification Checklist**:
   ```bash
   # Linting and formatting
   ruff check .
   black --check .

   # Core regression tests and strict documentation build
   pytest -m build_test
   mkdocs build --strict
   ```
3. **Plugins & Benchmarks**: Implement custom extensions against `PreprocessPlugin`, `PostprocessPlugin`, or `AbstractTrackProcessor` and validate them with `tricys plugin test <file.py> --json`.

---

## 4. License

TRICYS is released under the **Apache License 2.0** (Copyright © 2024–2026 ASIPP). You are free to use, modify, and distribute the software in academic and industrial projects in accordance with the `LICENSE` file in the repository root.
