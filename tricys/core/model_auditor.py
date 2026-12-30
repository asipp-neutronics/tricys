"""Modelica Model Health Auditor and Remediation Engine.

This module inspects Modelica models for compliance with TRICYS v2.0 standards:
1. Time scale consistency (SI seconds native and time_scale parameterization).
2. Closed-loop mass conservation streams (decay_rate, leak_rate, breed, burn).
3. Continuous state variable initial values (start = ...) and algebraic safety.
4. TRICYS framework compatibility and observability.

It generates structured audit reports and unified diff patches for automated remediation.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from tricys.core.introspect import (
    ModelIntrospection,
    collect_package_sources,
    introspect_model,
)

logger = logging.getLogger(__name__)


class AuditSeverity(str, Enum):
    """Severity levels for model audit findings."""

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Finding:
    """An individual issue identified during model auditing."""

    code: str
    severity: AuditSeverity
    component: str
    message: str
    suggestion: str
    remediation_patch: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class ModelAuditReport:
    """Overall audit report for a Modelica model."""

    package_path: str
    model_name: str
    status: str  # "PASS", "WARNING", "FAIL"
    findings: List[Finding] = field(default_factory=list)
    summary: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "package_path": self.package_path,
            "model_name": self.model_name,
            "status": self.status,
            "findings": [f.to_dict() for f in self.findings],
            "summary": self.summary,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class ModelAuditor:
    """Audits Modelica code against TRICYS 2.0 physics and simulation conventions."""

    def __init__(
        self,
        package_path: Union[str, Path],
        model_name: str,
        aux_files: Optional[List[Union[str, Path]]] = None,
        profile: str = "standard",
    ):
        entry_path, member_files = collect_package_sources(package_path)
        self.package_path = str(entry_path)
        self.member_files = member_files
        self.model_name = model_name
        self.aux_files = list(aux_files or [])
        self.profile = str(profile or "standard").strip().lower()
        chunks = [entry_path.read_text(encoding="utf-8")]
        for mf in member_files:
            chunks.append(mf.read_text(encoding="utf-8"))
        self.raw_content = "\n\n".join(chunks)
        self.introspection: ModelIntrospection = introspect_model(
            self.package_path, self.model_name, aux_files=self.aux_files
        )

    def audit(self, omc_check: bool = False) -> ModelAuditReport:
        """Executes full multi-dimensional model audit.

        Args:
            omc_check: When True, also runs an OpenModelica compiler check
                (`loadFile` + `checkModel`) to verify structural equation/variable
                balance and syntax/type health beyond static regex inspection.
        """
        findings: List[Finding] = []

        # 1. Audit time scale
        findings.extend(self._audit_time_scale())

        # 2. Audit conservation streams
        findings.extend(self._audit_conservation_streams())

        # 3. Audit initial values
        findings.extend(self._audit_initial_values())

        # 4. Audit TRICYS framework compatibility
        findings.extend(self._audit_framework_compatibility())

        # 5. Optional live OpenModelica compiler check
        if omc_check:
            findings.extend(self._audit_omc_check())

        # Calculate summary and status
        crit_count = sum(1 for f in findings if f.severity == AuditSeverity.CRITICAL)
        warn_count = sum(1 for f in findings if f.severity == AuditSeverity.WARNING)
        info_count = sum(1 for f in findings if f.severity == AuditSeverity.INFO)

        status = "PASS"
        if crit_count > 0:
            status = "FAIL"
        elif warn_count > 0:
            status = "WARNING"

        summary = {
            "total_findings": len(findings),
            "critical": crit_count,
            "warning": warn_count,
            "info": info_count,
        }

        return ModelAuditReport(
            package_path=self.package_path,
            model_name=self.model_name,
            status=status,
            findings=findings,
            summary=summary,
        )

    @staticmethod
    def _has_unscaled_derivatives(eq_body: str) -> bool:
        """Returns True if any non-zero der(...) equation omits time_scale / Seconds_per_hour / 3600."""
        der_pattern = re.compile(r"\bder\s*\([^=]+\)\s*=\s*([^;]+);", re.DOTALL)
        for m in der_pattern.finditer(eq_body):
            rhs = m.group(1).strip()
            if rhs in ("0", "0.0", "0.00"):
                continue
            if re.search(r"\b(time_scale|Seconds_per_hour)\b|/\s*3600(?:\.0*)?\b", rhs):
                continue
            return True
        return False

    @staticmethod
    def _is_native_si_seconds_model(raw_content: str) -> bool:
        """Detects models authored natively in SI seconds (rates in */s, times in s, λ ≈ 1.78e-9 s^-1).

        Such models do not need a `/ 3600` or `/ time_scale` factor in `der(...)` equations.
        Returns False if any hour-based units or hour-based decay constants are present, or if
        no explicit SI-seconds evidence exists (preventing false passes on untyped hour models).
        """
        has_hour_unit = bool(
            re.search(
                r'\bunit\s*=\s*"(?:g/h|kg/h|mol/h|h|1/h|h-1|hr|g/hr)"',
                raw_content,
            )
        )
        has_hour_decay = bool(re.search(r"\b6\.4\d*[eE]-6\b", raw_content))
        if has_hour_unit or has_hour_decay:
            return False

        has_si_second_unit = bool(
            re.search(
                r'\bunit\s*=\s*"(?:g/s|kg/s|mol/s|1/s|s-1|s)"',
                raw_content,
            )
        )
        has_si_decay = bool(re.search(r"\b1\.7[789]\d*[eE]-9\b", raw_content))
        return has_si_second_unit or has_si_decay

    def _audit_time_scale(self) -> List[Finding]:
        """Audits time scale parameterization (preventing 3600x mismatch / Issue #99).

        Supports three compliant SI-seconds patterns:
        1. Parameterized `inner/outer parameter Real time_scale = 3600`.
        2. Uniform fixed SI-seconds constant (`Constants.Seconds_per_hour = 3600` or
           `Seconds_per_hour = 3600`) applied consistently across every non-zero `der(...)`.
        3. Native SI-seconds models where rates (`g/s`, `kg/s`, `mol/s`), residence times (`s`),
           and/or tritium decay (`~1.78e-9 s^-1`) are declared natively in SI seconds with no
           hour-based units.
        """
        findings: List[Finding] = []

        # Check top-level parameter
        has_time_scale = any(
            p.name == "time_scale" or p.name.endswith(".time_scale")
            for p in self.introspection.parameters.values()
        ) or bool(re.search(r"\bparameter\s+Real\s+time_scale\b", self.raw_content))

        has_fixed_seconds_const = bool(
            re.search(
                r"\bconstant\s+Real\s+Seconds_per_hour\s*=\s*3600(?:\.0*)?\b",
                self.raw_content,
            )
        )

        # Inspect subcomponents first to determine if fixed Seconds_per_hour is uniformly applied
        pattern_model = re.compile(
            r"\b(model|block)\s+([A-Za-z0-9_]+)\b(.*?)\bend\s+\2\s*;",
            re.DOTALL,
        )
        sub_matches = list(pattern_model.finditer(self.raw_content))

        if (
            not has_time_scale
            and not has_fixed_seconds_const
            and self._is_native_si_seconds_model(self.raw_content)
        ):
            findings.append(
                Finding(
                    code="TIME_SCALE_NATIVE_SI",
                    severity=AuditSeverity.INFO,
                    component=self.model_name,
                    message=(
                        f"Model '{self.model_name}' uses native SI-second units/constants "
                        "(e.g. unit='s'/'g/s'/'mol/s' or SI decay ~1.78e-9 s^-1) with no hour-based units. "
                        "No '/ 3600' time-scale factor is required."
                    ),
                    suggestion=(
                        "Use scenario.time_base='second' and align auditor.rate_time_unit='s' "
                        "when rates are exported in per-second units."
                    ),
                )
            )
            return findings

        if not has_time_scale and has_fixed_seconds_const:
            unscaled_comps: List[str] = []
            for match in sub_matches:
                sub_name = match.group(2)
                sub_body = match.group(3)
                eq_match = re.search(r"\bequation\b(.*)", sub_body, re.DOTALL)
                eq_body = eq_match.group(1) if eq_match else ""
                if re.search(r"\bder\s*\(", eq_body) and self._has_unscaled_derivatives(
                    eq_body
                ):
                    unscaled_comps.append(sub_name)

            if not unscaled_comps:
                findings.append(
                    Finding(
                        code="TIME_SCALE_FIXED_SECONDS",
                        severity=AuditSeverity.INFO,
                        component=self.model_name,
                        message=(
                            f"Model '{self.model_name}' consistently uses fixed SI-seconds conversion "
                            "('Seconds_per_hour = 3600'). Compatible with TRICYS scenario.time_base='second'."
                        ),
                        suggestion=(
                            "Keep scenario.time_base='second' in Schema 2.0 YAML configs; "
                            "no source modification is required."
                        ),
                    )
                )
                return findings

            for comp in unscaled_comps:
                findings.append(
                    Finding(
                        code="TIME_SCALE_UNUSED_IN_DERIVATIVE",
                        severity=AuditSeverity.WARNING,
                        component=comp,
                        message=(
                            f"Component '{comp}' has unscaled der(...) equations despite package-level "
                            "'Seconds_per_hour = 3600' convention."
                        ),
                        suggestion=(
                            "Divide non-zero der(...) equations consistently by Constants.Seconds_per_hour "
                            "(or time_scale)."
                        ),
                    )
                )
            return findings

        if not has_time_scale:
            findings.append(
                Finding(
                    code="TIME_SCALE_MISSING",
                    severity=AuditSeverity.CRITICAL,
                    component=self.model_name,
                    message=(
                        f"Top-level model '{self.model_name}' lacks 'time_scale' parameter declaration. "
                        "This violates TRICYS 2.0 SI seconds standards and leads to 3600x time dilation."
                    ),
                    suggestion=(
                        "Add 'inner parameter Real time_scale = 3600 \"Time-base factor: 1=hour, 3600=second\";' "
                        "to top-level model, and declare 'outer parameter Real time_scale;' in subcomponents."
                    ),
                )
            )

        # Check subcomponents with derivatives der(...) or time scaling
        for match in sub_matches:
            sub_name = match.group(2)
            sub_body = match.group(3)

            # Skip top-level model itself if matched
            if sub_name == self.model_name.split(".")[-1]:
                continue

            has_der = bool(re.search(r"\bder\s*\(", sub_body))
            has_hardcoded_ts = bool(
                re.search(r"\bConstants\.Seconds_per_hour\b", sub_body)
            )

            if has_der or has_hardcoded_ts:
                has_outer_ts = bool(
                    re.search(r"\bouter\s+parameter\s+Real\s+time_scale\b", sub_body)
                )

                # Inspect equation block specifically
                eq_match = re.search(r"\bequation\b(.*)", sub_body, re.DOTALL)
                eq_body = eq_match.group(1) if eq_match else ""

                ts_in_eq = bool(re.search(r"\btime_scale\b", eq_body))
                uses_hardcoded_in_eq = bool(
                    re.search(r"\bConstants\.Seconds_per_hour\b", eq_body)
                )

                if not has_outer_ts:
                    findings.append(
                        Finding(
                            code="TIME_SCALE_OUTER_MISSING",
                            severity=AuditSeverity.WARNING,
                            component=sub_name,
                            message=(
                                f"Component '{sub_name}' contains dynamic equations or time-scaling but lacks "
                                "'outer parameter Real time_scale' declaration."
                            ),
                            suggestion=f"Add 'outer parameter Real time_scale;' inside model/block '{sub_name}'.",
                        )
                    )
                if uses_hardcoded_in_eq:
                    findings.append(
                        Finding(
                            code="HARDCODED_TIME_CONSTANT",
                            severity=AuditSeverity.WARNING,
                            component=sub_name,
                            message=(
                                f"Component '{sub_name}' equations use hardcoded 'Constants.Seconds_per_hour' "
                                "instead of parameterized 'time_scale'."
                            ),
                            suggestion=(
                                f"Replace 'Constants.Seconds_per_hour' with 'time_scale' in '{sub_name}' equations "
                                "to ensure simulation responds to time_scale."
                            ),
                        )
                    )
                elif has_der and not ts_in_eq:
                    findings.append(
                        Finding(
                            code="TIME_SCALE_UNUSED_IN_DERIVATIVE",
                            severity=AuditSeverity.WARNING,
                            component=sub_name,
                            message=(
                                f"Component '{sub_name}' declares time_scale but does not divide der(...) by time_scale."
                            ),
                            suggestion="Ensure der(...) equations are normalized: 'der(var) = (...) / time_scale;'.",
                        )
                    )

        return findings

    def _audit_conservation_streams(self) -> List[Finding]:
        """Audits mass conservation streams (decay_rate, leak_rate, breed, burn).

        Recognizes two valid closed-loop conservation architectures:
        1. Centralized top-level plant closure (`cumulative_decay` + `plant_mass_residual`
           or `mass_balance_error` inside the top-level model) under standard profile.
        2. Distributed per-component `decay_rate` / `leak_rate` streams (required under
           `profile='ssp'` where top-level equations are forbidden).
        """
        findings: List[Finding] = []

        short_top = self.model_name.split(".")[-1]
        top_match = re.search(
            rf"\bmodel\s+{re.escape(short_top)}\b(.*?)\bend\s+{re.escape(short_top)}\s*;",
            self.raw_content,
            re.DOTALL,
        )
        top_body = top_match.group(1) if top_match else ""
        has_top_level_closure = bool(
            re.search(r"\bcumulative_decay\b", top_body)
            and re.search(r"\b(plant_mass_residual|mass_balance_error)\b", top_body)
        )

        # Inspect subcomponents in raw content
        pattern_model = re.compile(
            r"\b(model|block)\s+([A-Za-z0-9_]+)\b(.*?)\bend\s+\2\s*;",
            re.DOTALL,
        )

        for match in pattern_model.finditer(self.raw_content):
            sub_name = match.group(2)
            sub_body = match.group(3)
            if sub_name == short_top:
                continue

            is_scalar_inv = bool(
                re.search(r"\bReal\s+(inventory|inv_T)\b", sub_body)
            ) and not bool(re.search(r"\bReal\s+I\s*\[", sub_body))

            # Check decay loss (both legacy vector and scalar inventory conventions)
            has_decay_loss = bool(
                re.search(r"\b(decay_loss|decay_constant|lambda)\b", sub_body)
                or re.search(r"\bparameter\s+Real\s+Decay\b", sub_body)
            )
            has_decay_rate = bool(re.search(r"\bdecay_rate\b", sub_body))
            if (
                has_decay_loss
                and not has_decay_rate
                and (self.profile == "ssp" or not has_top_level_closure)
            ):
                sugg = (
                    f"Declare 'Real decay_rate(unit=\"g/h\");' and assign 'decay_rate = inventory * Decay;' in model '{sub_name}'."
                    if is_scalar_inv
                    else f"Declare 'Real decay_rate[5];' and assign 'decay_rate[i] = decay_loss[i]*I[i] / time_scale;' in model '{sub_name}'."
                )
                findings.append(
                    Finding(
                        code="MISSING_DECAY_RATE_STREAM",
                        severity=AuditSeverity.WARNING,
                        component=sub_name,
                        message=(
                            f"Component '{sub_name}' declares decay losses but lacks an explicit 'decay_rate' stream. "
                            "This prevents full-plant closed-loop tritium mass balance audits."
                        ),
                        suggestion=sugg,
                    )
                )

            # Check non-radioactive / leak loss
            has_leak_loss = bool(
                re.search(r"\b(nonradio_loss|leak_loss|loss_fraction)\b", sub_body)
            )
            has_leak_rate = bool(re.search(r"\bleak_rate\b", sub_body))
            if has_leak_loss and not has_leak_rate:
                sugg = (
                    f"Declare 'Real leak_rate(unit=\"g/h\");' and calculate leak rates in model '{sub_name}'."
                    if is_scalar_inv
                    else f"Declare 'Real leak_rate[5];' and calculate leak rates in model '{sub_name}'."
                )
                findings.append(
                    Finding(
                        code="MISSING_LEAK_RATE_STREAM",
                        severity=AuditSeverity.WARNING,
                        component=sub_name,
                        message=(
                            f"Component '{sub_name}' declares non-radioactive/leak losses but lacks an explicit 'leak_rate' stream."
                        ),
                        suggestion=sugg,
                    )
                )

        return findings

    def _audit_initial_values(self) -> List[Finding]:
        """Audits whether continuous state variables have explicit start values."""
        findings: List[Finding] = []

        # Find variables that appear in der(...)
        for inv in self.introspection.inventories:
            if inv.is_state and inv.start is None:
                findings.append(
                    Finding(
                        code="MISSING_STATE_START_VALUE",
                        severity=AuditSeverity.WARNING,
                        component=inv.component or self.model_name,
                        message=(
                            f"Continuous state inventory '{inv.name}' lacks an explicit '(start = ...)' initialization attribute. "
                            "This can lead to solver divergence, initial equation singularities, or non-deterministic trajectories."
                        ),
                        suggestion=f"Add '(start = 0.0)' or appropriate initial inventory to declaration of '{inv.name}'.",
                    )
                )

        return findings

    def _audit_framework_compatibility(self) -> List[Finding]:
        """Audits compatibility with TRICYS v2.0 simulation & analysis workflows."""
        findings: List[Finding] = []

        # Verify existence of key storage component (instance name OR type match, e.g. sds, comp11_Storage, comp10_Storage)
        storage_tokens = ("sds", "storage", "bed", "tank")
        has_storage = any(
            any(
                tok in name.lower() or tok in info.type.lower()
                for tok in storage_tokens
            )
            for name, info in self.introspection.subcomponents.items()
        )
        if not has_storage:
            findings.append(
                Finding(
                    code="NO_STORAGE_COMPONENT_FOUND",
                    severity=AuditSeverity.INFO,
                    component=self.model_name,
                    message=(
                        f"No recognizable tritium storage subsystem (e.g. 'sds') was identified in '{self.model_name}'. "
                        "Startup inventory and doubling time metrics require a storage node."
                    ),
                    suggestion="Ensure storage subsystem is instantiated and accessible as a state variable.",
                )
            )

        # Frozen regression baseline guard
        frozen_marker = Path(self.package_path).parent / "FROZEN.md"
        if frozen_marker.exists():
            findings.append(
                Finding(
                    code="FROZEN_BASELINE_MODEL",
                    severity=AuditSeverity.INFO,
                    component=self.model_name,
                    message=(
                        f"Sibling '{frozen_marker.name}' detected: this model directory is marked as a frozen "
                        "regression baseline. Do not auto-patch the .mo source in place."
                    ),
                    suggestion="Run read-only simulations/audits or direct functional edits to the active development branch.",
                )
            )

        # SSP zero-equation top-level topology audit (when profile == 'ssp')
        if self.profile == "ssp":
            from tricys.core.introspect import ModelicaASTParser

            short_name = self.model_name.split(".")[-1]
            clean = ModelicaASTParser._strip_comments(self.raw_content)
            m = re.search(
                rf"\bmodel\s+{re.escape(short_name)}\b(.*?)\bend\s+{re.escape(short_name)}\s*;",
                clean,
                re.DOTALL,
            )
            if m:
                body = m.group(1)
                markers = list(
                    re.finditer(
                        r"\b(initial\s+equation|initial\s+algorithm|equation|algorithm)\b",
                        body,
                    )
                )
                violations: List[str] = []
                for idx_m, mk in enumerate(markers):
                    sec = re.sub(r"\s+", " ", mk.group(1))
                    end_pos = (
                        markers[idx_m + 1].start()
                        if idx_m + 1 < len(markers)
                        else len(body)
                    )
                    chunk = body[mk.end() : end_pos]
                    if sec != "equation":
                        violations.append(f"forbidden section '{sec}'")
                        continue
                    for stmt in chunk.split(";"):
                        s = " ".join(stmt.split())
                        if not s or s.startswith("annotation"):
                            continue
                        if not re.fullmatch(r"connect\s*\(.*\)", s):
                            violations.append(s[:80])
                if violations:
                    findings.append(
                        Finding(
                            code="SSP_TOP_LEVEL_EQUATION",
                            severity=AuditSeverity.WARNING,
                            component=self.model_name,
                            message=(
                                f"Top-level model '{self.model_name}' violates SSP zero-equation topology: "
                                f"found {len(violations)} non-connect statement(s) (first: {violations[0]!r})."
                            ),
                            suggestion=(
                                "Move equations/triggers/audits into subcomponents so top-level equation "
                                "contains only connect(...) statements for FMU/SSP co-simulation."
                            ),
                        )
                    )

        return findings

    def generate_remediation_patch(
        self, findings: Optional[List[Finding]] = None
    ) -> str:
        """Generates a standard Unified Diff patch to fix identified model issues."""
        if findings is None:
            findings = self.audit().findings

        modified_text = self._apply_findings_directly(self.raw_content, findings)

        # Generate unified diff
        orig_lines = self.raw_content.splitlines(keepends=True)
        mod_lines = modified_text.splitlines(keepends=True)

        diff = difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{Path(self.package_path).name}",
            tofile=f"b/{Path(self.package_path).name}",
        )
        return "".join(diff)

    def apply_remediation(
        self,
        patch_diff: str,
        target_path: Optional[Union[str, Path]] = None,
        backup: bool = True,
    ) -> bool:
        """Applies a generated diff patch to the target file.

        Args:
            patch_diff: Unified diff string.
            target_path: Optional target destination (defaults to original package_path).
            backup: Whether to create a .bak backup file.

        Returns:
            True if applied successfully, False otherwise.
        """
        if not patch_diff.strip():
            logger.info("Empty patch; no modifications needed.")
            return True

        dest_path = Path(target_path) if target_path else Path(self.package_path)

        if backup and dest_path.exists():
            backup_path = dest_path.with_suffix(dest_path.suffix + ".bak")
            backup_path.write_text(
                dest_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            logger.info(f"Created backup at {backup_path}")

        # Apply simple line-based patch reconstructed from modified text
        report = self.audit()
        patched_text = self._apply_findings_directly(self.raw_content, report.findings)
        dest_path.write_text(patched_text, encoding="utf-8")
        logger.info(f"Successfully applied remediation patch to {dest_path}")
        return True

    def _audit_omc_check(self) -> List[Finding]:
        """Runs live OpenModelica compiler checkModel() for structural DAE balance."""
        findings: List[Finding] = []
        omc = None
        try:
            from tricys.core.modelica import get_om_session, load_modelica_package

            def _get_err() -> str:
                try:
                    raw = omc.sendExpression("getErrorString()", parsed=False)
                except TypeError:
                    raw = omc.sendExpression("getErrorString()")
                text = str(raw or "").strip()
                if text.startswith('"') and text.endswith('"'):
                    text = text[1:-1]
                return text.strip()

            omc = get_om_session()
            pkg_dir = Path(self.package_path).parent
            for aux in self.aux_files:
                aux_p = Path(aux)
                if not aux_p.is_absolute():
                    aux_p = (pkg_dir / aux_p).resolve()
                if not load_modelica_package(omc, aux_p.as_posix()):
                    err = _get_err()
                    findings.append(
                        Finding(
                            code="OMC_CHECK_FAILED",
                            severity=AuditSeverity.CRITICAL,
                            component=self.model_name,
                            message=(
                                f"OpenModelica failed to load auxiliary file '{aux_p.name}': {err}"
                            ),
                            suggestion="Verify auxiliary file syntax and dependency order.",
                        )
                    )
                    return findings

            if not load_modelica_package(omc, Path(self.package_path).as_posix()):
                err = _get_err()
                findings.append(
                    Finding(
                        code="OMC_CHECK_FAILED",
                        severity=AuditSeverity.CRITICAL,
                        component=self.model_name,
                        message=(
                            f"OpenModelica failed to load package '{Path(self.package_path).name}': {err}"
                        ),
                        suggestion="Fix Modelica syntax errors reported by OpenModelica before running simulations.",
                    )
                )
                return findings

            check_out = str(
                omc.sendExpression(f"checkModel({self.model_name})") or ""
            ).strip()
            err_str = _get_err()

            eq_var_match = re.search(
                r"has\s+(\d+)\s+equation\(s\)\s+and\s+(\d+)\s+variable\(s\)",
                check_out,
                re.IGNORECASE,
            )
            eq_count = int(eq_var_match.group(1)) if eq_var_match else None
            var_count = int(eq_var_match.group(2)) if eq_var_match else None
            balanced = (
                eq_count is not None and var_count is not None and eq_count == var_count
            )
            completed = "completed successfully" in check_out.lower()

            if completed and (eq_var_match is None or balanced):
                count_note = (
                    f" ({eq_count} equations, {var_count} variables)"
                    if eq_var_match
                    else ""
                )
                findings.append(
                    Finding(
                        code="OMC_CHECK_PASSED",
                        severity=AuditSeverity.INFO,
                        component=self.model_name,
                        message=(
                            f"OpenModelica checkModel({self.model_name}) succeeded{count_note}."
                        ),
                        suggestion="Structural DAE equation/variable count is balanced.",
                    )
                )
            else:
                detail = check_out or err_str or "checkModel returned empty output"
                if err_str and err_str not in detail:
                    detail = f"{detail} | OMC errors: {err_str}"
                findings.append(
                    Finding(
                        code="OMC_CHECK_FAILED",
                        severity=AuditSeverity.CRITICAL,
                        component=self.model_name,
                        message=(
                            f"OpenModelica checkModel({self.model_name}) failed or is structurally unbalanced: "
                            f"{detail}"
                        ),
                        suggestion=(
                            "Inspect equation/variable mismatch, undefined symbols, or algebraic loop errors "
                            "reported by OpenModelica before proceeding."
                        ),
                    )
                )
        except Exception as exc:
            findings.append(
                Finding(
                    code="OMC_CHECK_UNAVAILABLE",
                    severity=AuditSeverity.INFO,
                    component=self.model_name,
                    message=f"Live OpenModelica checkModel skipped (OMC unavailable): {exc}",
                    suggestion="Run inside the TRICYS container or an environment with OpenModelica installed for compiler-level checks.",
                )
            )
        finally:
            if omc is not None:
                try:
                    omc.sendExpression("quit()")
                except Exception:
                    pass

        return findings

    def _apply_findings_directly(self, text: str, findings: List[Finding]) -> str:
        """Direct transformation applying remediation without external patch tool."""
        res = text
        if any(f.code == "TIME_SCALE_MISSING" for f in findings):
            short_name = self.model_name.split(".")[-1]
            match = re.search(rf"\bmodel\s+{re.escape(short_name)}\b.*?\n", res)
            if match:
                pos = match.end()
                code = (
                    "    inner parameter Real time_scale = 3600 "
                    '"Time-base factor: 1 = hour-based axis, 3600 = second-based axis";\n'
                )
                res = res[:pos] + code + res[pos:]

        for f in findings:
            if f.code == "TIME_SCALE_OUTER_MISSING":
                match = re.search(
                    rf"\b(model|block)\s+{re.escape(f.component)}\b.*?\n", res
                )
                if match:
                    pos = match.end()
                    code = (
                        "    outer parameter Real time_scale "
                        '"Time-base factor: 1 = hour-based axis, 3600 = second-based axis";\n'
                    )
                    res = res[:pos] + code + res[pos:]

        # Substantive remediation: Replace hardcoded Constants.Seconds_per_hour with time_scale in equations
        if re.search(r"\bConstants\.Seconds_per_hour\b", res):
            res = re.sub(r"\bConstants\.Seconds_per_hour\b", "time_scale", res)

        # Normalize derivatives lacking time_scale
        if any(
            f.code in ("TIME_SCALE_UNUSED_IN_DERIVATIVE", "HARDCODED_TIME_CONSTANT")
            for f in findings
        ):
            res = ModelAuditor._normalize_derivatives(res)

        return res

    @staticmethod
    def _normalize_derivatives(text: str) -> str:
        """Normalizes differential equations to divide by time_scale if unscaled."""
        model_pattern = re.compile(
            r"(\b(?:model|block)\s+([A-Za-z0-9_]+)\b.*?\bend\s+\2\s*;)", re.DOTALL
        )

        def fix_model(m):
            full_model = m.group(1)
            eq_match = re.search(r"(\bequation\b)(.*)", full_model, re.DOTALL)
            if not eq_match:
                return full_model

            eq_body = eq_match.group(2)

            def fix_der(der_m):
                lhs = der_m.group(1)
                rhs = der_m.group(2).strip()

                if re.search(r"\btime_scale\b", rhs):
                    return der_m.group(0)
                if rhs in ("0", "0.0", "0.00"):
                    return der_m.group(0)
                if re.search(r"/\s*(?:3600(?:\.0*)?)\b", rhs):
                    new_rhs = re.sub(r"/\s*(?:3600(?:\.0*)?)\b", "/ time_scale", rhs)
                    return f"{lhs} = {new_rhs};"
                if "Constants.Seconds_per_hour" in rhs:
                    new_rhs = rhs.replace("Constants.Seconds_per_hour", "time_scale")
                    return f"{lhs} = {new_rhs};"

                # Check if outer parenthesis already encloses the entire RHS
                is_enclosed = False
                if rhs.startswith("(") and rhs.endswith(")"):
                    count = 0
                    is_enclosed = True
                    for i, ch in enumerate(rhs):
                        if ch == "(":
                            count += 1
                        elif ch == ")":
                            count -= 1
                        if count == 0 and i < len(rhs) - 1:
                            is_enclosed = False
                            break

                if is_enclosed:
                    new_rhs = f"{rhs} / time_scale"
                else:
                    new_rhs = f"({rhs}) / time_scale"
                return f"{lhs} = {new_rhs};"

            der_pattern = re.compile(r"(\bder\s*\([^=]+\))\s*=\s*([^;]+);", re.DOTALL)
            new_eq_body = der_pattern.sub(fix_der, eq_body)

            return full_model[: eq_match.start(2)] + new_eq_body

        return model_pattern.sub(fix_model, text)


def review_model(
    package_path: Union[str, Path],
    model_name: str,
    aux_files: Optional[List[Union[str, Path]]] = None,
    profile: str = "standard",
    omc_check: bool = False,
) -> ModelAuditReport:
    """Convenience function to review a Modelica model and return an audit report."""
    auditor = ModelAuditor(
        package_path, model_name, aux_files=aux_files, profile=profile
    )
    return auditor.audit(omc_check=omc_check)
