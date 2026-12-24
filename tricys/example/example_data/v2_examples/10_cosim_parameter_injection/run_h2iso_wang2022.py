"""h2iso Cryogenic Distillation Wang 2022 Solver & Parameter Injection Handler.

This script serves as the external solver handler for TRICYS parameter injection mode.
It loads Wang (2022) CFETR ISS-I and ISS-O flowsheet configurations, executes the
h2iso steady-state MESH sequential modular solver, extracts converged physical parameters
(separation factors, flow rates, temperature profiles, holdup residence times),
and generates the OpenModelica parameter override file (override_cycle.txt).

Compatible with:
- TRICYS Schema 2.0 Parameter Injection Engine (ParamInjectSimulationEngine)
- h2iso L1 (VLE) & L2 (Steady-State MESH Flowsheet) Solvers
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][h2iso_wang2022] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("h2iso_wang2022")

SCRIPT_DIR = Path(__file__).resolve().parent

# Tritium stoichiometry per diatomic molecule (mol T2 equivalent per mol species)
_TRITIUM_STOICH_T2: dict[str, float] = {
    "H2": 0.0,
    "HD": 0.0,
    "HT": 0.5,
    "D2": 0.0,
    "DT": 0.5,
    "T2": 1.0,
}
_TRITIUM_MOLAR_MASS_T2_G_PER_MOL = 6.03209856


def compute_tritium_residence_time_h(
    actual_results: dict[str, Any],
    *,
    min_tau_h: float = 0.005,
    max_tau_h: float = 20.0,
    default_tau_h: float = 0.05,
    allow_default: bool = False,
) -> float:
    """Compute physical tritium residence time ``tau_T = M_T_holdup / m_T_feed`` (h).

    Divides pure-tritium column inventory (g T) by the pure-tritium mass feed rate
    (g T / h) rather than total H+D+T mass flow, avoiding up to 67x dilution bias
    on tritium-lean columns (e.g. ISS-O CD1 / ISS-I CD4).

    When the inventory or the tritium feed is missing, a default value can hide a
    failed flowsheet solve behind a plausible-looking override file. Such cases
    raise ``ValueError`` unless the caller explicitly opts in with
    ``allow_default=True``.
    """
    inv_dict = actual_results.get("inventory") or {}
    inv_g = float(inv_dict.get("total_grams", 0.0) or 0.0)
    if not math.isfinite(inv_g) or inv_g <= 0.0:
        if not allow_default:
            raise ValueError(
                f"tritium inventory must be positive to derive tau_T (got {inv_g!r})"
            )
        logger.warning(
            "tritium inventory is missing (<= 0 or non-finite); using explicit default tau_T=%.6g h",
            default_tau_h,
        )
        return float(default_tau_h)

    top_flow = float(actual_results.get("top_flow_mol_h", 0.0) or 0.0)
    bot_flow = float(actual_results.get("bottom_flow_mol_h", 0.0) or 0.0)
    top_comp = actual_results.get("top_composition") or {}
    bot_comp = actual_results.get("bottom_composition") or {}

    n_t2_feed_mol_h = sum(
        (
            float(top_comp.get(sp, 0.0) or 0.0) * top_flow
            + float(bot_comp.get(sp, 0.0) or 0.0) * bot_flow
        )
        * alpha_t
        for sp, alpha_t in _TRITIUM_STOICH_T2.items()
    )
    m_t_feed_g_h = n_t2_feed_mol_h * _TRITIUM_MOLAR_MASS_T2_G_PER_MOL
    if not math.isfinite(m_t_feed_g_h) or m_t_feed_g_h <= 1e-12:
        if not allow_default:
            raise ValueError(
                "tritium feed rate must be positive to derive tau_T "
                f"(got {m_t_feed_g_h!r} g T/h)"
            )
        logger.warning(
            "tritium feed rate is zero or non-finite; using explicit default tau_T=%.6g h",
            default_tau_h,
        )
        return float(default_tau_h)

    tau_h = inv_g / m_t_feed_g_h
    return float(max(min_tau_h, min(tau_h, max_tau_h)))


def patch_override_tau_tritium(
    override_content: str,
    issi_data: dict[str, Any],
    isso_data: dict[str, Any],
    *,
    i_iss_prefix: str = "i_iss.core",
    o_iss_prefix: str = "o_iss.core",
) -> str:
    """Replace column ``*.tau=...`` entries in override text with tritium-basis ``tau_T``."""
    tau_map: dict[str, float] = {}
    for prefix, data in ((o_iss_prefix, isso_data), (i_iss_prefix, issi_data)):
        for col_name, col_entry in (data.get("columns") or {}).items():
            actual = col_entry.get("actual_results") or {}
            inv_g = float(
                (actual.get("inventory") or {}).get("total_grams", 0.0) or 0.0
            )
            if inv_g > 0.0:
                tau_map[f"{prefix}.{col_name}.tau"] = compute_tritium_residence_time_h(
                    actual
                )
            else:
                logger.warning(
                    "Column %s.%s has no tritium inventory; leaving its existing tau "
                    "override untouched.",
                    prefix,
                    col_name,
                )

    if not tau_map:
        return override_content

    patched_lines: list[str] = []
    seen: set[str] = set()
    for line in override_content.splitlines():
        m = re.match(r"^(\s*([A-Za-z0-9_.]+\.tau)\s*=\s*)([^/\s]+)(.*)$", line)
        if m and m.group(2) in tau_map:
            key = m.group(2)
            seen.add(key)
            patched_lines.append(f"{m.group(1)}{tau_map[key]:.6f}{m.group(4)}")
        else:
            patched_lines.append(line)

    missing = [k for k in tau_map if k not in seen]
    if missing:
        patched_lines.append("")
        patched_lines.append(
            "// Tritium-basis residence times (tau_T = M_T_holdup / m_T_feed)"
        )
        for key in missing:
            patched_lines.append(f"{key}={tau_map[key]:.6f}")

    return "\n".join(patched_lines) + ("\n" if override_content.endswith("\n") else "")


def extract_flowsheet_column_data(
    solver: Any, res: Any, cfg: Any | None = None
) -> dict[str, Any]:
    """Extract column results, stream properties, and converged tritium holdup."""
    from h2iso.species import SPECIES_ORDER

    inv_by_col: dict[str, tuple[float, float]] = {}
    if cfg is not None:
        try:
            from h2iso.inventory.calculator import evaluate_flowsheet_inventory

            fs_inv = evaluate_flowsheet_inventory(res, cfg)
        except Exception as exc:
            raise RuntimeError(
                f"Could not evaluate h2iso column inventory: {exc}"
            ) from exc
        for cname, cinv in (getattr(fs_inv, "columns", {}) or {}).items():
            inv_by_col[cname] = (
                float(getattr(cinv, "total_grams", 0.0)),
                float(getattr(cinv, "total_mol", 0.0)),
            )

    data: dict[str, Any] = {"columns": {}}
    for col_name, col_res in res.column_results.items():
        dist = solver.streams.get(f"{col_name}_distillate")
        bot = solver.streams.get(f"{col_name}_bottoms")

        top_flow = float(dist.flow) if dist else 1.0
        bot_flow = float(bot.flow) if bot else 1.0

        top_comp = (
            {sp: float(dist.composition[i]) for i, sp in enumerate(SPECIES_ORDER)}
            if dist
            else {}
        )
        bot_comp = (
            {sp: float(bot.composition[i]) for i, sp in enumerate(SPECIES_ORDER)}
            if bot
            else {}
        )

        T_top = float(col_res.T_profile[0]) if hasattr(col_res, "T_profile") else 20.0
        T_bottom = (
            float(col_res.T_profile[-1]) if hasattr(col_res, "T_profile") else 25.0
        )

        inv_grams, inv_mol = inv_by_col.get(col_name, (0.0, 0.0))
        actual_results: dict[str, Any] = {
            "top_flow_mol_h": top_flow,
            "bottom_flow_mol_h": bot_flow,
            "top_composition": top_comp,
            "bottom_composition": bot_comp,
            "temperatures": {
                "top_K": T_top,
                "bottom_K": T_bottom,
            },
            "inventory": {
                "total_grams": inv_grams,
                "total_mol": inv_mol,
            },
        }
        actual_results["tau_tritium_h"] = None
        try:
            actual_results["tau_tritium_h"] = compute_tritium_residence_time_h(
                actual_results
            )
        except ValueError as exc:
            logger.warning(
                "Column %s: %s; tau_tritium_h left unset (no default is fabricated).",
                col_name,
                exc,
            )
        data["columns"][col_name] = {"actual_results": actual_results}
    return data


def solve_wang2022_flowsheets(
    issi_path: Path,
    isso_path: Path,
    continuation_substeps: int = 2,
    max_iter: int = 25,
    tol: float = 1e-3,
    method: str = "wegstein",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Solve Wang 2022 ISS-I and ISS-O flowsheets using h2iso SequentialModularSolver."""
    from h2iso.flowsheet.schema import load_flowsheet
    from h2iso.flowsheet.solver import SequentialModularSolver

    logger.info("=" * 65)
    logger.info("Executing h2iso Rigorous MESH Sequential Modular Solver (Wang 2022)")
    logger.info("=" * 65)

    # 1. Solve ISS-O (Outer loop, 3 columns: CD1, CD2, CD3 + 1 equilibrator + 2 recycles)
    logger.info(f"[1/2] Loading ISS-O flowsheet configuration: {isso_path.name}")
    isso_cfg = load_flowsheet(isso_path)
    logger.info(
        f"      ISS-O structure: {len(isso_cfg.columns)} columns, {len(isso_cfg.feeds)} feeds, "
        f"{len(isso_cfg.tear_streams)} tear streams"
    )
    isso_solver = SequentialModularSolver(
        isso_cfg,
        method=method,
        continuation_substeps=continuation_substeps,
    )
    logger.info(
        f"      Solving ISS-O with {method} method (max_iter={max_iter}, tol={tol})..."
    )
    isso_res = isso_solver.solve(max_iter=max_iter, tol=tol)
    logger.info(
        f"      ISS-O solve finished: converged={isso_res.converged}, "
        f"iterations={isso_res.iterations}, residual={isso_res.tear_residual:.2e}"
    )
    isso_data = extract_flowsheet_column_data(isso_solver, isso_res, cfg=isso_cfg)

    # 2. Solve ISS-I (Inner loop, 4 columns: CD1, CD2, CD3, CD4 + 2 equilibrators)
    logger.info(f"[2/2] Loading ISS-I flowsheet configuration: {issi_path.name}")
    issi_cfg = load_flowsheet(issi_path)
    logger.info(
        f"      ISS-I structure: {len(issi_cfg.columns)} columns, {len(issi_cfg.feeds)} feeds, "
        f"{len(issi_cfg.tear_streams)} tear streams"
    )
    issi_solver = SequentialModularSolver(
        issi_cfg,
        method=method,
        continuation_substeps=continuation_substeps,
    )
    logger.info(
        f"      Solving ISS-I with {method} method (max_iter={max_iter}, tol={tol})..."
    )
    issi_res = issi_solver.solve(max_iter=max_iter, tol=tol)
    logger.info(
        f"      ISS-I solve finished: converged={issi_res.converged}, "
        f"iterations={issi_res.iterations}, residual={issi_res.tear_residual:.2e}"
    )
    issi_data = extract_flowsheet_column_data(issi_solver, issi_res, cfg=issi_cfg)

    return issi_data, isso_data


def _resolve_config_path(conf_str: str) -> Path:
    p = Path(conf_str)
    if p.is_absolute() and p.exists():
        return p
    # Candidate 1: relative to current working directory
    if (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    # Candidate 2: relative to script dir
    if (SCRIPT_DIR / p).exists():
        return (SCRIPT_DIR / p).resolve()
    # Candidate 3: filename directly inside script dir
    if (SCRIPT_DIR / p.name).exists():
        return (SCRIPT_DIR / p.name).resolve()
    # Candidate 4: h2iso fixtures fallback
    h2iso_fixture = (
        SCRIPT_DIR.parent.parent.parent.parent.parent
        / "h2iso"
        / "tests"
        / "fixtures"
        / "wang2022"
        / p.name
    )
    if h2iso_fixture.exists():
        return h2iso_fixture
    return (SCRIPT_DIR / p).resolve()


def generate_parameter_overrides(
    workspace: Path,
    params: dict[str, Any],
) -> Path:
    """Orchestrates h2iso flowsheet solve and generates override_cycle.txt."""
    # Resolve config files
    issi_conf = params.get("wang2022_config_issi", "wang2022_issi.json")
    isso_conf = params.get("wang2022_config_isso", "wang2022_isso.json")

    issi_path = _resolve_config_path(issi_conf)
    isso_path = _resolve_config_path(isso_conf)

    solve_mode = str(params.get("solve_mode", "live")).lower()
    continuation_substeps = int(params.get("continuation_substeps", 2))
    max_iter = int(params.get("max_iter", 20))
    tol = float(params.get("tol", 1e-3))
    method = str(params.get("method", "wegstein"))

    logger.info(f"Target workspace: {workspace}")
    logger.info(f"ISSI configuration: {issi_path}")
    logger.info(f"ISSO configuration: {isso_path}")
    logger.info(f"Execution mode: {solve_mode}")

    issi_data: dict[str, Any] = {}
    isso_data: dict[str, Any] = {}

    try:
        from h2iso.codegen.modelica_0d import (
            export_modelica_package,
            generate_cycle_override_file,
        )

        has_h2iso = True
    except ImportError:
        logger.warning("h2iso package is not installed in current environment.")
        has_h2iso = False

    if has_h2iso and solve_mode in ("live", "rigorous", "mesh"):
        logger.info("Executing live h2iso calculation...")
        issi_data, isso_data = solve_wang2022_flowsheets(
            issi_path=issi_path,
            isso_path=isso_path,
            continuation_substeps=continuation_substeps,
            max_iter=max_iter,
            tol=tol,
            method=method,
        )
        override_content = generate_cycle_override_file(
            issi_results=issi_data,
            isso_results=isso_data,
            o_iss_prefix="o_iss.core",
            i_iss_prefix="i_iss.core",
        )
        override_content = patch_override_tau_tritium(
            override_content,
            issi_data=issi_data,
            isso_data=isso_data,
            o_iss_prefix="o_iss.core",
            i_iss_prefix="i_iss.core",
        )
    elif has_h2iso:
        logger.info(
            f"Using standard h2iso export_modelica_package (mode={solve_mode})..."
        )
        pkg_paths = export_modelica_package(workspace)
        override_file_created = pkg_paths.get("override_cycle.txt")
        if override_file_created and override_file_created.exists():
            override_content = override_file_created.read_text(encoding="utf-8")
        else:
            override_content = ""
    else:
        # Fallback if h2iso unavailable: read pre-existing override_cycle.txt
        fallback_file = SCRIPT_DIR / "override_cycle.txt"
        if fallback_file.exists():
            logger.info("Using baseline override_cycle.txt from package assets.")
            override_content = fallback_file.read_text(encoding="utf-8")
        else:
            raise RuntimeError(
                "Cannot generate override parameters: h2iso missing and no baseline file found."
            )

    # Write override_cycle.txt into workspace
    out_override_path = workspace / "override_cycle.txt"
    if override_content:
        out_override_path.write_text(override_content, encoding="utf-8")
        logger.info(
            f"Generated override file: {out_override_path} ({len(override_content.splitlines())} lines)"
        )

    # Also update script directory's override_cycle.txt for consistency
    script_override_path = SCRIPT_DIR / "override_cycle.txt"
    if override_content and script_override_path != out_override_path:
        script_override_path.write_text(override_content, encoding="utf-8")

    # Ensure Generic_ISS.mo and Generic_ISS_Adapters.mo exist in workspace
    for mo_name in ["Generic_ISS.mo", "Generic_ISS_Adapters.mo"]:
        src_mo = SCRIPT_DIR / mo_name
        dst_mo = workspace / mo_name
        if src_mo.exists() and not dst_mo.exists():
            shutil.copy2(src_mo, dst_mo)
            logger.info(f"Copied Modelica asset to workspace: {mo_name}")

    return out_override_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="h2iso Wang 2022 Parameter Injection Handler"
    )
    parser.add_argument(
        "--workspace", type=str, default=None, help="Simulation workspace path"
    )
    parser.add_argument(
        "--mode", type=str, default=None, help="Solve mode: live or fixture"
    )
    parser.add_argument(
        "--max-iter", type=int, default=None, help="Max iterations for flowsheet solver"
    )
    parser.add_argument("--tol", type=float, default=None, help="Convergence tolerance")
    args = parser.parse_args()

    # Read from environment (set by TRICYS) or command line
    workspace_env = os.environ.get("TRICYS_WORKSPACE")
    workspace_dir = Path(args.workspace or workspace_env or SCRIPT_DIR).resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)

    params_json = os.environ.get("TRICYS_HANDLER_PARAMS", "{}")
    params: dict[str, Any] = json.loads(params_json) if params_json else {}

    if args.mode:
        params["solve_mode"] = args.mode
    if args.max_iter:
        params["max_iter"] = args.max_iter
    if args.tol:
        params["tol"] = args.tol

    logger.info("Initializing h2iso Wang 2022 Parameter Injection Handler")
    logger.info(f"Workspace: {workspace_dir}")
    logger.info(f"Handler parameters: {params}")

    try:
        override_file = generate_parameter_overrides(workspace_dir, params)
        logger.info(
            f"Parameter injection preparation completed successfully: {override_file}"
        )
        return 0
    except Exception as exc:
        logger.exception(
            f"Error during h2iso calculation or parameter generation: {exc}"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
