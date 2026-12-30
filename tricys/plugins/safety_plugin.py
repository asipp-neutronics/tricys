from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from tricys.plugins.auditor.offline import parse_auditor_config, perform_offline_audit
from tricys.plugins.static_alarm import check_thresholds
from tricys.workflow.base import PluginMetadata, PostprocessPlugin
from tricys.workflow.context import PipelineContext
from tricys.workflow.registry import register_postprocess_plugin

logger = logging.getLogger(__name__)


class MassBalanceViolationError(RuntimeError):
    """Raised when offline mass balance residual exceeds kill_threshold_g."""


@register_postprocess_plugin("safety")
@register_postprocess_plugin("safety_auditor")
@register_postprocess_plugin("audit")
@register_postprocess_plugin("auditor")
@register_postprocess_plugin("mass_conservation")
@register_postprocess_plugin("offline_auditor")
@register_postprocess_plugin("static_alarm")
class SafetyAuditorPlugin(PostprocessPlugin):
    """Functional plugin for plant-wide mass conservation auditing and safety threshold monitoring.

    Combines:
    1. Offline plant-wide mass balance conservation audit across tritium subsystems.
    2. Static safety threshold monitoring (inventory limits, release rates, concentration bounds).
    """

    name = "safety"

    @classmethod
    def get_metadata(cls) -> PluginMetadata:
        from tricys.workflow.base import PluginMetadata

        return PluginMetadata(
            name=cls.name,
            category="postprocess",
            description="Plant-wide mass conservation balance audit and safety threshold monitoring.",
            version="2.0.0",
            author="TRICYS Safety & Core Team",
            parameters_schema={
                "auditor_config": {
                    "type": "object",
                    "description": "AuditorConfig dictionary or model.",
                },
                "alarm_rules": {
                    "type": "array",
                    "description": "List of StaticAlarmRule definitions.",
                },
            },
            input_requirements=["simulation_results", "trajectory"],
            output_artifacts=[
                "audit_report.json",
                "mass_balance_summary.csv",
                "alarm_violations.json",
            ],
        )

    def __init__(
        self,
        auditor_config: Optional[Any] = None,
        alarm_rules: Optional[List[Dict[str, Any]]] = None,
        rules: Optional[List[Dict[str, Any]]] = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self.auditor_config = auditor_config
        self.alarm_rules = alarm_rules or rules

    def _resolve_auditor_config(self, context: PipelineContext) -> Dict[str, Any]:
        if self.auditor_config is not None:
            if hasattr(self.auditor_config, "model_dump"):
                return self.auditor_config.model_dump()
            elif isinstance(self.auditor_config, dict):
                return self.auditor_config
        return (
            self.params.get("auditor_config")
            or (
                context.config.get("task", {}).get("auditor")
                if isinstance(context.config.get("task"), dict)
                else None
            )
            or context.config.get("auditor", {})
        )

    def _resolve_rules(self, context: PipelineContext) -> List[Dict[str, Any]]:
        if self.alarm_rules is not None:
            return self.alarm_rules
        return (
            self.params.get("rules")
            or self.params.get("alarm_rules")
            or context.config.get("static_alarm", {}).get("rules", [])
        )

    def validate(self, context: PipelineContext) -> bool:
        auditor_cfg = self._resolve_auditor_config(context)
        rules = self._resolve_rules(context)
        auditor_enabled = bool(auditor_cfg.get("enabled", False))
        return auditor_enabled or bool(rules)

    def run(self, context: PipelineContext) -> None:
        has_store = bool(
            context.results_store_path and os.path.exists(context.results_store_path)
        )
        online_res = context.get_metadata("online_cosim_result")
        has_online_audit = bool(
            isinstance(online_res, dict)
            and isinstance(online_res.get("online_audit_report"), dict)
            and online_res["online_audit_report"].get("status") == "success"
        )
        if not has_store and not has_online_audit:
            logger.warning(
                "SafetyAuditorPlugin: No result store available for safety auditing"
            )
            return

        self._run_mass_balance_audit(context)
        if has_store:
            self._run_static_alarm_checks(context)

    def _run_mass_balance_audit(self, context: PipelineContext) -> None:
        auditor_cfg_raw = self._resolve_auditor_config(context)
        if not auditor_cfg_raw.get("enabled", False) and not self.params.get(
            "auditor_enabled", False
        ):
            return

        logger.info("SafetyAuditorPlugin: Running mass balance conservation audit...")
        try:
            online_res = context.get_metadata("online_cosim_result")
            online_report = (
                online_res.get("online_audit_report")
                if isinstance(online_res, dict)
                else None
            )
            if (
                isinstance(online_report, dict)
                and online_report.get("status") == "success"
            ):
                audit_result = dict(online_report)
                logger.info(
                    "SafetyAuditorPlugin: Using authoritative OnlineGlobalAuditor report "
                    f"(FMU={audit_result.get('fmu_final_inventory', 0.0):.4f} g, "
                    f"Processor={audit_result.get('processor_final_inventory', 0.0):.4f} g)."
                )
            else:
                cfg_for_parser = (
                    dict(auditor_cfg_raw)
                    if "auditor" in auditor_cfg_raw
                    else {"auditor": auditor_cfg_raw}
                )
                if "scenario" not in cfg_for_parser and isinstance(
                    context.config.get("scenario"), dict
                ):
                    cfg_for_parser["scenario"] = context.config["scenario"]
                if "simulation" not in cfg_for_parser and isinstance(
                    context.config.get("simulation"), dict
                ):
                    cfg_for_parser["simulation"] = context.config["simulation"]
                auditor_cfg = parse_auditor_config(cfg_for_parser)
                audit_result = perform_offline_audit(
                    context.results_store_path, auditor_cfg
                )

            if audit_result.get("status") == "success":
                err_val = float(audit_result.get("mass_balance_error", 0.0))
                abs_err = abs(err_val)
                warn_thr = float(audit_result.get("warn_threshold_g", 0.5))
                kill_thr = float(audit_result.get("kill_threshold_g", 50.0))
                if kill_thr > 0 and abs_err > kill_thr:
                    audit_result["threshold_status"] = "kill"
                elif warn_thr > 0 and abs_err > warn_thr:
                    audit_result["threshold_status"] = "warn"
                else:
                    audit_result["threshold_status"] = "ok"

            os.makedirs(context.results_dir, exist_ok=True)
            report_path = os.path.join(context.results_dir, "auditor_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(audit_result, f, indent=4)

            context.set_metadata("auditor_report", audit_result)

            if audit_result.get("status") == "success":
                err_val = float(audit_result.get("mass_balance_error", 0.0))
                abs_err = abs(err_val)
                warn_thr = float(audit_result.get("warn_threshold_g", 0.5))
                kill_thr = float(audit_result.get("kill_threshold_g", 50.0))
                if audit_result.get("threshold_status") == "kill":
                    msg = (
                        f"Mass balance conservation violation: |Delta M| = {abs_err:.6e} g "
                        f"exceeds kill_threshold_g = {kill_thr:.6g} g (Report: {report_path})"
                    )
                    logger.error(msg)
                    raise MassBalanceViolationError(msg)
                if audit_result.get("threshold_status") == "warn":
                    logger.warning(
                        f"Mass balance warning: |Delta M| = {abs_err:.6e} g exceeds "
                        f"warn_threshold_g = {warn_thr:.6g} g (Report: {report_path})"
                    )
                else:
                    logger.info(
                        f"Mass balance audit completed. Error: {err_val:.6e} g (Report: {report_path})"
                    )
            else:
                logger.warning(f"Auditor returned error: {audit_result.get('error')}")
        except MassBalanceViolationError:
            raise
        except Exception as exc:
            logger.error(f"Failed to run offline auditor: {exc}", exc_info=True)

    def _run_static_alarm_checks(self, context: PipelineContext) -> None:
        rules: List[Dict[str, Any]] = (
            self.params.get("rules")
            or self.params.get("alarm_rules")
            or context.config.get("static_alarm", {}).get("rules", [])
        )

        if not rules:
            return

        output_dir = os.path.join(context.results_dir, "post_processing")
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"SafetyAuditorPlugin: Checking {len(rules)} threshold rule(s)")
        try:
            check_thresholds(
                results_file_path=context.results_store_path,
                output_dir=output_dir,
                rules=rules,
                **self.params,
            )
        except Exception as exc:
            logger.error(
                f"SafetyAuditorPlugin alarm checks failed: {exc}", exc_info=True
            )


# Backwards compatibility shims
OfflineAuditorPlugin = SafetyAuditorPlugin
StaticAlarmPlugin = SafetyAuditorPlugin
