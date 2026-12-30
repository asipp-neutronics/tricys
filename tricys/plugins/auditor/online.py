import fnmatch
import logging
import math
import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from typing import Any

from tricys.online_cosim.oms_runtime import OmsSystemRuntime
from tricys.plugins.auditor.offline import AuditorConfig
from tricys.plugins.safety_plugin import MassBalanceViolationError


@dataclass(slots=True)
class AuditorState:
    time: float = 0.0
    initial_mass: float = 0.0
    current_mass: float = 0.0
    fmu_inventory: float = 0.0
    processor_inventory: float = 0.0
    cumulative_sources: float = 0.0
    cumulative_leak: float = 0.0
    cumulative_burn: float = 0.0
    cumulative_decay: float = 0.0
    mass_error: float = 0.0


logger = logging.getLogger(__name__)


class AuditorInitializationError(RuntimeError):
    """Raised when the online mass auditor cannot establish a trustworthy baseline.

    A mass auditor that silently starts from a wrong number (NaN, negative, or an
    unreadable variable set) reports every later balance as if it were valid, so the
    baseline is validated at initialization instead of being trusted.
    """


class OnlineGlobalAuditor:
    def __init__(self, config: AuditorConfig):
        self.config = config
        self.state = AuditorState()
        self.inv_bindings: list[tuple[str, str]] = []
        self.src_bindings: list[tuple[str, str]] = []
        self.leak_bindings: list[tuple[str, str]] = []
        self.burn_bindings: list[tuple[str, str]] = []
        self.decay_bindings: list[tuple[str, str]] = []
        self.cum_src_bindings: list[tuple[str, str]] = []
        self.cum_leak_bindings: list[tuple[str, str]] = []
        self.cum_burn_bindings: list[tuple[str, str]] = []
        self.cum_decay_bindings: list[tuple[str, str]] = []
        self._initialized = False
        self._configured = False
        self.degraded_intervals: list[dict[str, Any]] = []
        self.max_component_local_error_g: float = 0.0

    def record_degraded_step(
        self, time_h: float, dt_h: float, component_name: str = ""
    ) -> None:
        """Records a degraded shadow-FMU fallback macro-step in the structured audit trail."""
        self.degraded_intervals.append(
            {
                "component": component_name,
                "start_time_h": float(time_h),
                "end_time_h": float(time_h + dt_h),
            }
        )

    def record_component_local_error(self, local_error_g: float) -> None:
        """Tracks component-scale local mass residual alongside global plant closure."""
        self.max_component_local_error_g = max(
            self.max_component_local_error_g, abs(float(local_error_g))
        )

    def initialize(
        self,
        oms_runtime,
        fmu_dir: str,
        components: list[Any],
        system_name: str = "default",
        initial_processor_inventory: float = 0.0,
        package_path: str = "",
        ignored_instances: list[str] | None = None,
    ) -> None:
        """Initialize the auditor by sniffing variables from the FMU XML directly, supporting both standalone FMUs and SSPs."""
        if not self.config.enabled:
            return

        ignored_instances = ignored_instances or []

        # Handle explicit components (from .mo compilation)
        for comp in components:
            if comp.instance_name in ignored_instances:
                continue
            fmu_path = os.path.join(fmu_dir, f"{comp.class_name}.fmu")
            variables = self._get_component_variables(fmu_path)
            self._register_variables(comp.instance_name, variables)

        # Handle SSP components directly from the zip
        if not components and package_path and package_path.lower().endswith(".ssp"):
            import zipfile
            from io import BytesIO

            try:
                with zipfile.ZipFile(package_path, "r") as ssp_zip:
                    ssd_path = "SystemStructure.ssd"
                    if ssd_path in ssp_zip.namelist():
                        with ssp_zip.open(ssd_path) as ssd_f:
                            ssd_tree = ET.parse(ssd_f)
                            ssd_root = ssd_tree.getroot()
                            for comp_elem in ssd_root.iter():
                                if comp_elem.tag.endswith("Component"):
                                    comp_name = comp_elem.get("name")
                                    source = comp_elem.get("source")
                                    if comp_name and source and source.endswith(".fmu"):
                                        if source in ssp_zip.namelist():
                                            try:
                                                fmu_bytes = ssp_zip.read(source)
                                                with zipfile.ZipFile(
                                                    BytesIO(fmu_bytes), "r"
                                                ) as fmu_zip:
                                                    if (
                                                        "modelDescription.xml"
                                                        in fmu_zip.namelist()
                                                    ):
                                                        with fmu_zip.open(
                                                            "modelDescription.xml"
                                                        ) as md_f:
                                                            md_tree = ET.parse(md_f)
                                                            md_root = md_tree.getroot()
                                                            variables = []
                                                            model_vars = md_root.find(
                                                                ".//ModelVariables"
                                                            )
                                                            if model_vars is not None:
                                                                for (
                                                                    scalar_var
                                                                ) in model_vars.findall(
                                                                    ".//ScalarVariable"
                                                                ):
                                                                    var_name = (
                                                                        scalar_var.get(
                                                                            "name"
                                                                        )
                                                                    )
                                                                    if var_name:
                                                                        variables.append(
                                                                            var_name
                                                                        )
                                                            if (
                                                                comp_name
                                                                not in ignored_instances
                                                            ):
                                                                self._register_variables(
                                                                    comp_name, variables
                                                                )
                                            except Exception as e:
                                                logger.warning(
                                                    f"Failed to read variables from {source} inside SSP: {e}"
                                                )
            except Exception as e:
                logger.warning(
                    f"Failed to extract components from SSP {package_path}: {e}"
                )

        self._finalize_initialization(
            oms_runtime, system_name, initial_processor_inventory
        )

    def _register_variables(self, instance_name: str, variables: list[str]) -> None:
        for var_name in variables:
            full_name = f"{instance_name}.{var_name}"
            if any(
                fnmatch.fnmatch(full_name, ex) or fnmatch.fnmatch(var_name, ex)
                for ex in self.config.exclude_patterns
            ):
                continue

            if any(
                fnmatch.fnmatch(full_name, p) for p in self.config.inventory_patterns
            ):
                self.inv_bindings.append((instance_name, var_name))
            if any(fnmatch.fnmatch(full_name, p) for p in self.config.source_patterns):
                self.src_bindings.append((instance_name, var_name))
            if any(fnmatch.fnmatch(full_name, p) for p in self.config.leak_patterns):
                self.leak_bindings.append((instance_name, var_name))
            if any(fnmatch.fnmatch(full_name, p) for p in self.config.burn_patterns):
                self.burn_bindings.append((instance_name, var_name))
            if any(fnmatch.fnmatch(full_name, p) for p in self.config.decay_patterns):
                self.decay_bindings.append((instance_name, var_name))
            if any(
                fnmatch.fnmatch(full_name, p)
                for p in self.config.cumulative_source_patterns
            ):
                self.cum_src_bindings.append((instance_name, var_name))
            if any(
                fnmatch.fnmatch(full_name, p)
                for p in self.config.cumulative_leak_patterns
            ):
                self.cum_leak_bindings.append((instance_name, var_name))
            if any(
                fnmatch.fnmatch(full_name, p)
                for p in self.config.cumulative_burn_patterns
            ):
                self.cum_burn_bindings.append((instance_name, var_name))
            if any(
                fnmatch.fnmatch(full_name, p)
                for p in self.config.cumulative_decay_patterns
            ):
                self.cum_decay_bindings.append((instance_name, var_name))

    def _finalize_initialization(
        self, oms_runtime, system_name: str, initial_processor_inventory: float
    ) -> None:
        if not self.inv_bindings:
            if self.config.inventory_patterns:
                # Patterns were given but nothing matched: the user asked for an audit and
                # silently got none, which is the dangerous case.
                raise AuditorInitializationError(
                    "auditor.patterns.inventory was configured but matched no variable; "
                    "check the patterns against the model's variable names "
                    f"(configured: {self.config.inventory_patterns!r})"
                )
            # Enabled without any pattern is an unconfigured auditor: say so loudly, but do
            # not fail a run that never asked for an audit (preserves 2.0.0 behaviour).
            logger.warning(
                "auditor is enabled but no inventory patterns are configured; the mass "
                "audit is inert for this run. Set auditor.patterns.inventory to enable it."
            )

        # Capture initial mass. Every value that enters the baseline is validated:
        # a NaN or negative inventory would silently poison every later balance.
        masses = []
        total_fmu = 0.0
        unreadable = []
        for comp_name, var_name in self.inv_bindings:
            try:
                val = float(oms_runtime.get_value(system_name, comp_name, var_name))
            except Exception as e:
                logger.warning(f"Failed to read init {comp_name}.{var_name}: {e}")
                unreadable.append(f"{comp_name}.{var_name}")
                continue
            if not math.isfinite(val):
                raise AuditorInitializationError(
                    f"initial inventory {comp_name}.{var_name} is not finite ({val!r}); "
                    "refusing to audit against a non-numeric baseline"
                )
            if val < 0:
                raise AuditorInitializationError(
                    f"initial inventory {comp_name}.{var_name} is negative ({val!r}); "
                    "a mass inventory cannot be below zero"
                )
            total_fmu += val
            if val > 0:
                masses.append(f"{comp_name}.{var_name}={val:.4f}")

        if self.inv_bindings and len(unreadable) == len(self.inv_bindings):
            raise AuditorInitializationError(
                "none of the "
                f"{len(self.inv_bindings)} inventory variable(s) could be read "
                f"({', '.join(unreadable[:5])}); no baseline to audit against"
            )

        processor_inventory = float(initial_processor_inventory)
        if not math.isfinite(processor_inventory) or processor_inventory < 0:
            raise AuditorInitializationError(
                f"initial processor inventory is invalid ({initial_processor_inventory!r})"
            )

        current_mass = total_fmu + processor_inventory
        if not math.isfinite(current_mass) or current_mass < 0:
            raise AuditorInitializationError(
                f"initial total inventory is invalid ({current_mass!r})"
            )
        if current_mass == 0:
            logger.warning(
                "Initial total inventory is exactly 0; the audit will measure absolute "
                "changes only. Verify the inventory patterns if this is unexpected."
            )

        self.state.fmu_inventory = total_fmu
        self.state.processor_inventory = processor_inventory
        self.state.current_mass = current_mass
        self.state.initial_mass = current_mass
        self.state.time = 0.0
        self._configured = bool(self.inv_bindings)
        self._initialized = True
        logger.info(
            f"Global Auditor initialized. Initial mass: {self.state.initial_mass} (FMU: {total_fmu}, Proc: {initial_processor_inventory})"
        )
        logger.info(f"Initial FMU masses: {', '.join(masses)}")
        logger.info(
            f"Discovered bounds: inv={len(self.inv_bindings)}, src={len(self.src_bindings)}, leak={len(self.leak_bindings)}, burn={len(self.burn_bindings)}, decay={len(self.decay_bindings)}"
        )
        logger.info(
            f"Discovered cum bounds: c_src={len(self.cum_src_bindings)}, c_leak={len(self.cum_leak_bindings)}, c_burn={len(self.cum_burn_bindings)}, c_decay={len(self.cum_decay_bindings)}"
        )

    def _get_component_variables(self, fmu_path: str) -> list[str]:
        variables = []
        if not os.path.exists(fmu_path):
            return variables

        try:
            with zipfile.ZipFile(fmu_path, "r") as z:
                with z.open("modelDescription.xml") as f:
                    tree = ET.parse(f)
                    root = tree.getroot()

                    # Extract variables from FMI 2.0 structure
                    model_vars = root.find("ModelVariables")
                    if model_vars is not None:
                        for scalar_var in model_vars.findall("ScalarVariable"):
                            name = scalar_var.get("name")
                            if name:
                                variables.append(name)
        except Exception as e:
            logger.warning(f"Failed to parse variables from {fmu_path}: {e}")

        return variables

    def _sum_bindings(
        self,
        oms_runtime: OmsSystemRuntime,
        system_name: str,
        bindings: list[tuple[str, str]],
    ) -> float:
        total = 0.0
        for comp_name, var_name in bindings:
            try:
                total += float(oms_runtime.get_value(system_name, comp_name, var_name))
            except Exception as e:
                logger.warning(f"Failed to read {comp_name}.{var_name}: {e}")
        return total

    def execute_audit_step(
        self,
        oms_runtime,
        dt: float,
        system_name: str = "default",
        processor_inventory: float = 0.0,
        processor_decay_rate: float = 0.0,
        processor_release_rate: float = 0.0,
    ) -> None:
        """Run the mass balance tracking for one step.

        All processor_decay_rate / processor_release_rate inputs follow the online
        g/h contract; FMU rate bindings are scaled explicitly according to
        ``config.time_unit`` vs ``config.rate_time_unit`` (matching offline.py).
        """
        if not self.config.enabled or not self._configured:
            return

        # OnlineGlobalAuditor integrates over dt in hours (dt_slow_h).
        # Convert FMU rate bindings to g/h according to config.rate_time_unit;
        # processor_decay_rate / processor_release_rate are already normalized to g/h.
        rate_u = str(getattr(self.config, "rate_time_unit", "h") or "h").strip().lower()
        fmu_rate_scale = 3600.0 if rate_u in ("s", "sec", "second", "seconds") else 1.0

        src_rate = (
            self._sum_bindings(oms_runtime, system_name, self.src_bindings)
            * fmu_rate_scale
        )
        burn_rate = (
            self._sum_bindings(oms_runtime, system_name, self.burn_bindings)
            * fmu_rate_scale
        )
        leak_rate = self._sum_bindings(
            oms_runtime, system_name, self.leak_bindings
        ) * fmu_rate_scale + float(processor_release_rate)
        decay_rate = self._sum_bindings(
            oms_runtime, system_name, self.decay_bindings
        ) * fmu_rate_scale + float(processor_decay_rate)

        # Trapezoidal integration
        if hasattr(self, "_prev_rates"):
            p_src, p_burn, p_leak, p_decay = self._prev_rates
            self.state.cumulative_sources += (p_src + src_rate) / 2.0 * dt
            self.state.cumulative_burn += (p_burn + burn_rate) / 2.0 * dt
            self.state.cumulative_leak += (p_leak + leak_rate) / 2.0 * dt
            self.state.cumulative_decay += (p_decay + decay_rate) / 2.0 * dt
        else:
            self.state.cumulative_sources += src_rate * dt
            self.state.cumulative_burn += burn_rate * dt
            self.state.cumulative_leak += leak_rate * dt
            self.state.cumulative_decay += decay_rate * dt

        self._prev_rates = (src_rate, burn_rate, leak_rate, decay_rate)

        current_inventory = self._sum_bindings(
            oms_runtime, system_name, self.inv_bindings
        )
        self.state.fmu_inventory = current_inventory
        self.state.processor_inventory = float(processor_inventory)
        self.state.current_mass = current_inventory + float(processor_inventory)
        self.state.time += dt

        # Read exact cumulative variables directly
        cum_src_direct = self._sum_bindings(
            oms_runtime, system_name, self.cum_src_bindings
        )
        cum_burn_direct = self._sum_bindings(
            oms_runtime, system_name, self.cum_burn_bindings
        )
        cum_leak_direct = self._sum_bindings(
            oms_runtime, system_name, self.cum_leak_bindings
        )
        cum_decay_direct = self._sum_bindings(
            oms_runtime, system_name, self.cum_decay_bindings
        )

        total_sources = self.state.cumulative_sources + cum_src_direct
        total_burn = self.state.cumulative_burn + cum_burn_direct
        total_leak = self.state.cumulative_leak + cum_leak_direct
        total_decay = self.state.cumulative_decay + cum_decay_direct

        expected_mass = (
            self.state.initial_mass
            + total_sources
            - total_leak
            - total_burn
            - total_decay
        )
        self._last_totals = (
            total_sources,
            total_leak,
            total_burn,
            total_decay,
            expected_mass,
        )
        self.state.mass_error = self.state.current_mass - expected_mass

        logger.info(
            f"Audit Step (dt={dt}h): TotalSources={total_sources:.3f}, CurrentMass={self.state.current_mass:.3f}, MassError={self.state.mass_error:.2e}"
        )

        if self.config.warn_threshold_g == 0:
            logger.info(
                f"Audit [t={self.state.time:.2f}]: Mass error = {self.state.mass_error:.4f} g"
            )
            logger.info(
                f"  -> Details: expected={expected_mass:.4f}, current={self.state.current_mass:.4f} | init={self.state.initial_mass:.4f}, +src={total_sources:.4f}, -leak={total_leak:.4f}, -burn={total_burn:.4f}, -decay={total_decay:.4f} | fmu={current_inventory:.4f}, proc={processor_inventory:.4f}"
            )
        elif (
            self.config.warn_threshold_g > 0
            and abs(self.state.mass_error) > self.config.warn_threshold_g
        ):
            logger.warning(
                f"Global mass balance error is drifting: {self.state.mass_error:.4f} g"
            )
            logger.warning(
                f"DEBUG: expected={expected_mass:.4f}, current={self.state.current_mass:.4f} | init={self.state.initial_mass:.4f}, +src={total_sources:.4f}, -leak={total_leak:.4f}, -burn={total_burn:.4f}, -decay={total_decay:.4f} | fmu={current_inventory:.4f}, proc={processor_inventory:.4f}"
            )

        if (
            self.config.kill_threshold_g > 0
            and abs(self.state.mass_error) > self.config.kill_threshold_g
        ):
            logger.error(
                f"Global mass balance error exceeds {self.config.kill_threshold_g:.1f} g safety threshold: {self.state.mass_error:.4f} g"
            )
            # Log exact components for debug
            logger.debug(
                f"AUDIT FAIL DETAILS: current_mass={self.state.current_mass:.4f}, expected={expected_mass:.4f}"
            )
            logger.debug(
                f"AUDIT FAIL DETAILS: FMU_inv={current_inventory:.4f}, Processor_inv={processor_inventory:.4f}"
            )
            logger.debug(
                f"AUDIT FAIL DETAILS: sum_sources={self.state.cumulative_sources:.4f}, sum_burn={self.state.cumulative_burn:.4f}"
            )
            raise MassBalanceViolationError(
                f"Global mass balance error ({self.state.mass_error:.4f} g) exceeds safety threshold of {self.config.kill_threshold_g:.1f} g. Simulation terminated."
            )

    def to_report_dict(self) -> dict[str, Any]:
        """Serialize the latest online audit state into a standard auditor_report dict.

        Preserves external processor inventory (e.g. FESTIM divertor retention) and
        decay contributions so SafetyAuditorPlugin reports the true closed-loop balance.
        """
        if not self._initialized:
            return {
                "status": "uninitialized",
                "configured": bool(self.config.enabled),
                "source": "online_global_auditor",
            }

        if not self._configured:
            # Enabled but no inventory pattern matched anything: the auditor is inert.
            # Reporting "success" here would make "nothing was audited" look like a pass.
            return {
                "status": "unconfigured",
                "configured": False,
                "source": "online_global_auditor",
                "error": (
                    "auditor is enabled but no inventory patterns are configured; "
                    "the mass audit is inert for this run"
                ),
            }

        if hasattr(self, "_last_totals"):
            total_sources, total_leak, total_burn, total_decay, expected_mass = (
                self._last_totals
            )
        else:
            total_sources = self.state.cumulative_sources
            total_leak = self.state.cumulative_leak
            total_burn = self.state.cumulative_burn
            total_decay = self.state.cumulative_decay
            expected_mass = (
                self.state.initial_mass
                + total_sources
                - total_leak
                - total_burn
                - total_decay
            )

        return {
            "status": "success",
            "configured": True,
            "source": "online_global_auditor",
            "warn_threshold_g": float(self.config.warn_threshold_g),
            "kill_threshold_g": float(self.config.kill_threshold_g),
            "final_time": float(self.state.time),
            "initial_inventory": float(self.state.initial_mass),
            "final_inventory": float(self.state.current_mass),
            "fmu_final_inventory": float(self.state.fmu_inventory),
            "processor_final_inventory": float(self.state.processor_inventory),
            "cumulative_sources": float(total_sources),
            "cumulative_leak": float(total_leak),
            "cumulative_burn": float(total_burn),
            "cumulative_decay": float(total_decay),
            "expected_final_mass": float(expected_mass),
            "mass_balance_error": float(self.state.mass_error),
            "max_component_local_error_g": float(self.max_component_local_error_g),
            "degraded_intervals": list(self.degraded_intervals),
            "degraded_step_count": len(self.degraded_intervals),
            "discovered_inventory_vars": [
                f"{comp}.{var}" for comp, var in self.inv_bindings
            ],
            "discovered_source_vars": [
                f"{comp}.{var}"
                for comp, var in (self.src_bindings + self.cum_src_bindings)
            ],
            "discovered_leak_vars": [
                f"{comp}.{var}"
                for comp, var in (self.leak_bindings + self.cum_leak_bindings)
            ],
            "discovered_burn_vars": [
                f"{comp}.{var}"
                for comp, var in (self.burn_bindings + self.cum_burn_bindings)
            ],
            "discovered_decay_vars": [
                f"{comp}.{var}"
                for comp, var in (self.decay_bindings + self.cum_decay_bindings)
            ],
        }
