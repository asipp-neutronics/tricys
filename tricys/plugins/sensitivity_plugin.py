from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from tricys.analysis.metric import (
    extract_metrics,
    extract_metrics_from_hdf5,
    get_optimization_tasks,
)
from tricys.analysis.plot import generate_analysis_plots, plot_sweep_time_series
from tricys.utils.file_utils import get_unique_filename
from tricys.workflow.base import PostprocessPlugin
from tricys.workflow.context import PipelineContext
from tricys.workflow.registry import register_postprocess_plugin

logger = logging.getLogger(__name__)


def execute_sensitivity_analysis(
    config: Dict[str, Any],
    run_results_dir: str,
    jobs: Optional[List[Dict[str, Any]]] = None,
) -> Optional[pd.DataFrame]:
    """Core function executing sensitivity analysis, metric consolidation, and chart generation."""
    if not config.get("sensitivity_analysis", {}).get("enabled", False):
        return None

    logger.info("Starting automated sensitivity analysis.")
    jobs = jobs or []

    try:
        analysis_config = config.get("sensitivity_analysis", {})
        analysis_case = analysis_config.get("analysis_case")
        if analysis_case is None:
            cases = analysis_config.get("analysis_cases")
            if cases and isinstance(cases, list) and len(cases) > 0:
                analysis_case = cases[0]

        metrics_definition = analysis_config.get("metrics_definition", {})

        combined_csv_path = os.path.join(run_results_dir, "sweep_results.csv")
        single_result_path = os.path.join(run_results_dir, "simulation_result.csv")
        hdf_path = os.path.join(run_results_dir, "sweep_results.h5")

        summary_df: Optional[pd.DataFrame] = None
        results_df: Optional[pd.DataFrame] = None

        if os.path.exists(hdf_path):
            logger.info(f"Loading results from HDF5: {hdf_path}")
            try:
                summary_df = extract_metrics_from_hdf5(
                    hdf_path, metrics_definition, analysis_case
                )
            except Exception as e:
                logger.error(f"Failed to extract metrics from HDF5: {e}")
                summary_df = pd.DataFrame()
        elif len(jobs) == 1 and os.path.exists(single_result_path):
            results_df = pd.read_csv(single_result_path)
            logger.info(f"Loading single task result from: {single_result_path}")
        elif len(jobs) > 1 and os.path.exists(combined_csv_path):
            results_df = pd.read_csv(combined_csv_path)
            logger.info(f"Loading sweep results from: {combined_csv_path}")
        else:
            logger.warning("No result data file found for sensitivity analysis.")
            return None

        if analysis_case is None:
            logger.warning("No valid analysis_case found for sensitivity analysis.")
            return None

        if summary_df is None and results_df is not None:
            summary_df = extract_metrics(
                results_df,
                metrics_definition,
                analysis_case,
            )

        if summary_df is None:
            summary_df = pd.DataFrame()

        optimization_tasks = get_optimization_tasks(config)

        def _find_opt_df() -> Optional[pd.DataFrame]:
            for fname in ("required_tbr_summary.csv", "requierd_tbr_summary.csv"):
                p = os.path.join(run_results_dir, fname)
                if os.path.exists(p):
                    try:
                        return pd.read_csv(p)
                    except Exception:
                        pass
            return None

        opt_df = _find_opt_df() if optimization_tasks else None

        if summary_df.empty and not optimization_tasks:
            logger.warning("Sensitivity analysis did not produce any summary data.")
            return None
        elif not summary_df.empty and not optimization_tasks:
            df_to_save = summary_df
        elif summary_df.empty and optimization_tasks:
            if opt_df is None or opt_df.empty:
                logger.warning("Optimization summary not found.")
                return None
            df_to_save = opt_df
        else:
            if opt_df is None or opt_df.empty:
                logger.warning(
                    "Optimization summary not found, saving analysis summary only."
                )
                df_to_save = summary_df
            else:
                try:
                    optimization_df = opt_df
                    sweep_params = list(jobs[0].keys()) if jobs else []
                    if sweep_params:
                        df_to_save = pd.merge(
                            summary_df,
                            optimization_df,
                            on=sweep_params,
                            how="outer",
                        )
                    else:
                        df_to_save = pd.concat([summary_df, optimization_df], axis=1)
                    logger.info(
                        "Merged optimization and sensitivity analysis summaries."
                    )
                except Exception as e:
                    logger.error(
                        f"Failed to merge summaries: {e}. Saving analysis summary only."
                    )
                    df_to_save = summary_df

        summary_csv_path = get_unique_filename(
            run_results_dir, "sensitivity_analysis_summary.csv"
        )
        df_to_save.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"Sensitivity analysis summary saved to: {summary_csv_path}")

        # Update HDF5 summary store
        if os.path.exists(hdf_path):
            try:
                with pd.HDFStore(
                    hdf_path, mode="a", complib="blosc", complevel=9
                ) as store:
                    hdf_df = df_to_save.copy()
                    if "job_id" not in hdf_df.columns and jobs:
                        try:
                            job_map = [
                                dict(job, job_id=i + 1) for i, job in enumerate(jobs)
                            ]
                            job_map_df = pd.DataFrame(job_map)
                            merge_on = [
                                c
                                for c in job_map_df.columns
                                if c != "job_id" and c in hdf_df.columns
                            ]
                            if merge_on:
                                hdf_df = pd.merge(
                                    hdf_df, job_map_df, on=merge_on, how="left"
                                )
                        except Exception as merge_e:
                            logger.warning(
                                f"Failed to restore job_id for HDF5 summary: {merge_e}"
                            )

                    for col in hdf_df.select_dtypes(
                        include=["object", "string"]
                    ).columns:
                        hdf_df[col] = hdf_df[col].astype(object)

                    store.put("summary", hdf_df, format="table", data_columns=True)
                    logger.info(
                        f"Sensitivity analysis summary saved to HDF5: {hdf_path}"
                    )
            except Exception as e:
                logger.warning(
                    f"Failed to save sensitivity analysis summary to HDF5: {e}"
                )

        # Generate analysis plots
        unit_map = analysis_config.get("unit_map", {})
        glossary_path = analysis_config.get("glossary_path", "")
        generate_analysis_plots(
            df_to_save,
            analysis_case,
            run_results_dir,
            unit_map=unit_map,
            glossary_path=glossary_path,
        )

        # Generate sweep time series plots
        results_path = hdf_path if os.path.exists(hdf_path) else combined_csv_path
        if os.path.exists(results_path) and "independent_variable" in analysis_case:
            plot_sweep_time_series(
                results_path,
                run_results_dir,
                "sds.inventory",
                analysis_case["independent_variable"],
                default_params=analysis_case.get("default_simulation_values"),
                glossary_path=glossary_path,
            )

        return df_to_save
    except Exception as e:
        logger.error(f"Automated sensitivity analysis failed: {e}", exc_info=True)
        return None


@register_postprocess_plugin("sensitivity_analysis")
@register_postprocess_plugin("sensitivity")
class SensitivityAnalysisPlugin(PostprocessPlugin):
    """Functional postprocessing plugin for sensitivity analysis, metric extraction, and plotting."""

    name = "sensitivity_analysis"
    requires = ["simulation_results"]
    produces = ["sensitivity_summary", "salib_indices"]

    def __init__(
        self,
        enabled: bool = True,
        sensitivity_config: Optional[Any] = None,
        **params: Any,
    ) -> None:
        super().__init__(enabled=enabled, **params)
        self.enabled = enabled
        self.sensitivity_config = sensitivity_config

    def _resolve_sensitivity_config(self, context: PipelineContext) -> Dict[str, Any]:
        if self.sensitivity_config is not None:
            if hasattr(self.sensitivity_config, "model_dump"):
                return self.sensitivity_config.model_dump()
            elif isinstance(self.sensitivity_config, dict):
                return self.sensitivity_config
        return context.config.get("sensitivity_analysis", {})

    def _is_v2_sensitivity(self, context: PipelineContext, cfg: Dict[str, Any]) -> bool:
        task_cfg = context.config.get("task", {})
        return bool(
            cfg.get("type") == "sensitivity"
            or (isinstance(task_cfg, dict) and task_cfg.get("type") == "sensitivity")
        )

    def validate(self, context: PipelineContext) -> bool:
        cfg = self._resolve_sensitivity_config(context)
        if not self.enabled:
            return False
        if self._is_v2_sensitivity(context, cfg):
            return True
        return bool(cfg.get("enabled", False))

    @staticmethod
    def _evaluate_metric_series(series: pd.Series, eval_name: str) -> float:
        ev = str(eval_name or "final_value").strip().lower()
        arr = series.to_numpy(dtype=float)
        if len(arr) == 0:
            return float("nan")
        if ev in ("startup_inventory", "startup_drawdown"):
            return float(arr[0] - np.min(arr))
        if ev in ("min_value", "min", "nadir"):
            return float(np.min(arr))
        if ev in ("max_value", "max", "peak"):
            return float(np.max(arr))
        if ev in ("mean_value", "mean"):
            return float(np.mean(arr))
        return float(arr[-1])

    def _run_v2_salib_analysis(
        self, context: PipelineContext, cfg: Dict[str, Any], res_dir: str
    ) -> Optional[Dict[str, Any]]:
        """Execute native SALib global sensitivity analysis directly inside the workflow pipeline."""
        task_cfg = (
            cfg if cfg.get("type") == "sensitivity" else context.config.get("task", {})
        )
        method = str(task_cfg.get("method", "sobol")).strip().lower()
        params_spec = task_cfg.get("parameters", {})
        metrics_spec = task_cfg.get("metrics", {})
        if (
            not isinstance(params_spec, dict)
            or not params_spec
            or not isinstance(metrics_spec, dict)
            or not metrics_spec
        ):
            logger.warning(
                "SensitivityAnalysisPlugin: Missing parameters or metrics for V2 sensitivity task."
            )
            return None

        hdf_path = os.path.join(res_dir, "sweep_results.h5")
        csv_path = os.path.join(res_dir, "sweep_results.csv")
        if os.path.exists(hdf_path):
            with pd.HDFStore(hdf_path, mode="r") as store:
                jobs_df = store["/jobs"].sort_values("job_id").reset_index(drop=True)
                res_df = store["/results"]
        elif os.path.exists(csv_path):
            res_df = pd.read_csv(csv_path)
            jobs_df = pd.DataFrame(
                [dict(j, job_id=idx + 1) for idx, j in enumerate(context.jobs or [])]
            )
        else:
            logger.warning(
                "SensitivityAnalysisPlugin: Neither sweep_results.h5 nor sweep_results.csv found."
            )
            return None

        from tricys.core.sampling import build_salib_problem

        problem = build_salib_problem(params_spec)
        names: List[str] = problem["names"]
        if not names:
            logger.warning(
                "SensitivityAnalysisPlugin: No bounded parameters found for SALib problem."
            )
            return None

        calc_second_order = bool(task_cfg.get("calc_second_order", False))
        seed = task_cfg.get("seed")

        output_payload: Dict[str, Any] = {
            "method": method,
            "num_runs": int(len(jobs_df)),
            "calc_second_order": calc_second_order,
            "parameters": names,
            "dists": problem.get("dists", ["unif"] * len(names)),
            "metrics": {},
        }

        X_mat = (
            jobs_df[names].to_numpy(dtype=float)
            if all(n in jobs_df.columns for n in names)
            else None
        )

        for mname, mcfg in metrics_spec.items():
            if hasattr(mcfg, "model_dump"):
                mcfg = mcfg.model_dump()
            if not isinstance(mcfg, dict):
                continue
            src = mcfg.get("source")
            ev = mcfg.get("evaluate", "final_value")
            if not src or src not in res_df.columns or "job_id" not in res_df.columns:
                continue

            grouped = res_df.groupby("job_id")[src]
            y_series = grouped.apply(
                lambda s: self._evaluate_metric_series(s, ev)
            ).sort_index()
            Y = y_series.to_numpy(dtype=float)
            summary_stats = {
                "mean": float(np.nanmean(Y)),
                "std": float(np.nanstd(Y)),
                "min": float(np.nanmin(Y)),
                "max": float(np.nanmax(Y)),
            }

            indices_dict: Dict[str, Any] = {}
            s2_dict: Dict[str, Optional[float]] = {}
            s2_conf_dict: Dict[str, Optional[float]] = {}
            try:
                if method in ("sobol", "saltelli"):
                    from SALib.analyze import sobol as salib_sobol

                    sobol_kwargs: Dict[str, Any] = {
                        "calc_second_order": calc_second_order
                    }
                    if seed is not None:
                        sobol_kwargs["seed"] = int(seed)
                    si = salib_sobol.analyze(problem, Y, **sobol_kwargs)
                    for i, pname in enumerate(names):
                        indices_dict[pname] = {
                            "S1": float(si["S1"][i]),
                            "S1_conf": float(si["S1_conf"][i]),
                            "ST": float(si["ST"][i]),
                            "ST_conf": float(si["ST_conf"][i]),
                        }
                    if calc_second_order and "S2" in si:
                        s2_mat = si["S2"]
                        s2_conf_mat = si.get("S2_conf")
                        for i in range(len(names)):
                            for j in range(i + 1, len(names)):
                                pair_key = f"{names[i]}|{names[j]}"
                                val = float(s2_mat[i, j])
                                s2_dict[pair_key] = None if np.isnan(val) else val
                                if s2_conf_mat is not None:
                                    cval = float(s2_conf_mat[i, j])
                                    s2_conf_dict[pair_key] = (
                                        None if np.isnan(cval) else cval
                                    )
                elif method == "morris" and X_mat is not None:
                    from SALib.analyze import morris as salib_morris

                    morris_kwargs: Dict[str, Any] = {}
                    if seed is not None:
                        morris_kwargs["seed"] = int(seed)
                    si = salib_morris.analyze(problem, X_mat, Y, **morris_kwargs)
                    for i, pname in enumerate(names):
                        indices_dict[pname] = {
                            "mu": float(si["mu"][i]),
                            "mu_star": float(si["mu_star"][i]),
                            "mu_star_conf": float(si["mu_star_conf"][i]),
                            "sigma": float(si["sigma"][i]),
                        }
                elif method == "fast":
                    from SALib.analyze import fast as salib_fast

                    fast_kwargs: Dict[str, Any] = {}
                    if seed is not None:
                        fast_kwargs["seed"] = int(seed)
                    si = salib_fast.analyze(problem, Y, **fast_kwargs)
                    for i, pname in enumerate(names):
                        indices_dict[pname] = {
                            "S1": float(si["S1"][i]),
                            "S1_conf": float(si["S1_conf"][i]),
                            "ST": float(si["ST"][i]),
                            "ST_conf": float(si["ST_conf"][i]),
                        }
            except Exception as salib_exc:
                logger.warning(
                    f"SensitivityAnalysisPlugin: SALib '{method}' analysis failed for '{mname}': {salib_exc}"
                )

            metric_entry: Dict[str, Any] = {
                "summary": summary_stats,
                "indices": indices_dict,
            }
            if calc_second_order and s2_dict:
                metric_entry["S2"] = s2_dict
                if s2_conf_dict:
                    metric_entry["S2_conf"] = s2_conf_dict
            output_payload["metrics"][str(mname)] = metric_entry

        out_path = os.path.join(res_dir, "salib_sensitivity_indices.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(output_payload, fh, indent=2)
        logger.info(
            f"SensitivityAnalysisPlugin: Native SALib indices saved to {out_path}"
        )
        return output_payload

    def run(self, context: PipelineContext) -> None:
        if not self.enabled:
            return

        res_dir = context.results_dir
        if not res_dir:
            return

        cfg = self._resolve_sensitivity_config(context)
        if self._is_v2_sensitivity(context, cfg):
            salib_out = self._run_v2_salib_analysis(context, cfg, res_dir)
            if salib_out is not None:
                context.artifacts["salib_indices"] = salib_out
            return

        analysis_input = (
            context.config
            if "sensitivity_analysis" in context.config
            else {"sensitivity_analysis": cfg}
        )

        summary_df = execute_sensitivity_analysis(
            config=analysis_input,
            run_results_dir=res_dir,
            jobs=context.jobs,
        )
        if summary_df is not None:
            context.artifacts["sensitivity_summary"] = summary_df

    execute = run
