"""Modelica Model Deep Introspection Engine.

This module provides comprehensive, zero-hallucination model introspection for
arbitrary Modelica models used in TRICYS fusion fuel cycle simulations.
It parses parameters, inventories, flow rates, subcomponents, and experiment
annotations via pure-python AST analysis and optional OMC verification.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class ParameterInfo:
    """Detailed metadata for a Modelica parameter."""

    name: str
    type: str = "Real"
    default: Any = None
    unit: str = "1"
    comment: str = ""
    min: Optional[float] = None
    max: Optional[float] = None
    is_inner: bool = False
    is_outer: bool = False
    component: Optional[str] = None


@dataclass
class InventoryInfo:
    """Metadata for continuous state inventory nodes (e.g. sds.I[1], tes.I)."""

    name: str
    type: str = "Real"
    start: Any = None
    unit: str = "g"
    comment: str = ""
    component: Optional[str] = None
    dimensions: Optional[int] = None
    is_state: bool = True
    fixed: bool = False
    category: str = "tritium_inventory"


@dataclass
class FlowRateInfo:
    """Metadata for mass flow rates, loss sinks, or production sources."""

    name: str
    type: str = "Real"
    unit: str = "g/s"
    category: str = "transfer"  # decay, leak, breed, burn, transfer, input, output
    comment: str = ""
    component: Optional[str] = None


@dataclass
class SubcomponentInfo:
    """Metadata for instantiated subcomponents within a model."""

    name: str
    type: str
    comment: str = ""


@dataclass
class ExperimentInfo:
    """Simulation experiment configuration annotation."""

    startTime: float = 0.0
    stopTime: float = 86400.0
    stepSize: float = 100.0
    tolerance: float = 1e-6
    solver: str = "dassl"


@dataclass
class ModelIntrospection:
    """Complete introspection artifact for a Modelica model."""

    package_path: str
    model_name: str
    parameters: Dict[str, ParameterInfo] = field(default_factory=dict)
    inventories: List[InventoryInfo] = field(default_factory=list)
    flow_rates: List[FlowRateInfo] = field(default_factory=list)
    subcomponents: Dict[str, SubcomponentInfo] = field(default_factory=dict)
    experiment: ExperimentInfo = field(default_factory=ExperimentInfo)

    def to_dict(self) -> Dict[str, Any]:
        """Converts introspection artifact to a serializable dictionary."""
        return {
            "package_path": self.package_path,
            "model_name": self.model_name,
            "parameters": {k: asdict(v) for k, v in self.parameters.items()},
            "inventories": [asdict(v) for v in self.inventories],
            "flow_rates": [asdict(v) for v in self.flow_rates],
            "subcomponents": {k: asdict(v) for k, v in self.subcomponents.items()},
            "experiment": asdict(self.experiment),
        }

    def to_json(self, indent: int = 2) -> str:
        """Converts to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class ModelicaASTParser:
    """High-speed static parser for Modelica code (.mo) without requiring OMC daemon."""

    def __init__(
        self,
        content: str,
        package_path: str = "",
        aux_contents: Optional[List[str]] = None,
    ):
        self.raw_content = content
        self.package_path = package_path
        self.clean_content = self._strip_comments(content)
        self.models: Dict[str, str] = {}
        # Load auxiliary/prerequisite files first so target definitions take precedence
        for aux_code in aux_contents or []:
            clean_aux = self._strip_comments(aux_code)
            self.models.update(self._extract_models(clean_aux))
        self.models.update(self._extract_models(self.clean_content))

    @staticmethod
    def _strip_comments(code: str) -> str:
        """Strips single-line (//...) and multi-line (/*...*/) comments while preserving string literals."""

        # Simple robust regex for Modelica
        def replacer(match):
            s = match.group(0)
            if s.startswith("/"):
                return " "
            return s

        pattern = re.compile(
            r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
            re.DOTALL | re.MULTILINE,
        )
        return re.sub(pattern, replacer, code)

    def _extract_models(self, code: str) -> Dict[str, str]:
        """Extracts top-level and inner model/block/package bodies by short and qualified names."""
        models: Dict[str, str] = {}
        within_match = re.search(r"\bwithin\s+([A-Za-z0-9_.]+)\s*;", code)
        within_pkg = within_match.group(1) if within_match else None
        pkg_match = re.search(r"\bpackage\s+([A-Za-z0-9_]+)\b", code)
        pkg_name = pkg_match.group(1) if pkg_match else None

        # Pattern to capture: (model|block|record|class) <Name> ... end <Name>;
        model_pattern = re.compile(
            r"\b(model|block|record|class)\s+([A-Za-z0-9_]+)\b(.*?)\bend\s+\2\s*;",
            re.DOTALL,
        )
        for match in model_pattern.finditer(code):
            name = match.group(2)
            body = match.group(3)
            models[name] = body
            if within_pkg:
                models[f"{within_pkg}.{name}"] = body
            if pkg_name:
                models[f"{pkg_name}.{name}"] = body
                if within_pkg and not within_pkg.endswith(f".{pkg_name}"):
                    models[f"{within_pkg}.{pkg_name}.{name}"] = body
        return models

    def _lookup_model_body(self, name: str) -> Optional[str]:
        """Looks up a model body by qualified or short name."""
        if name in self.models:
            return self.models[name]
        short = name.split(".")[-1]
        if short in self.models:
            return self.models[short]
        for m_name, body in self.models.items():
            if m_name == short or name.endswith(f".{m_name}"):
                return body
        return None

    @staticmethod
    def _extract_extends(body: str) -> List[tuple[str, Dict[str, Any]]]:
        """Extracts `extends BaseClass(param=val, ...);` clauses from a model body."""
        decl_part = re.split(r"\b(equation|algorithm)\b", body)[0]
        clauses: List[tuple[str, Dict[str, Any]]] = []
        idx = 0
        pattern = re.compile(r"\bextends\s+([A-Za-z0-9_.]+)\s*")
        while True:
            m = pattern.search(decl_part, idx)
            if not m:
                break
            base_name = m.group(1).strip()
            pos = m.end()
            overrides: Dict[str, Any] = {}
            if pos < len(decl_part) and decl_part[pos] == "(":
                depth = 0
                start_args = pos + 1
                end_args = pos
                in_str = False
                for i in range(pos, len(decl_part)):
                    ch = decl_part[i]
                    if ch == '"' and (i == 0 or decl_part[i - 1] != "\\"):
                        in_str = not in_str
                    elif not in_str:
                        if ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                            if depth == 0:
                                end_args = i
                                break
                if end_args > start_args:
                    args_str = decl_part[start_args:end_args]
                    # Parse top-level comma-separated `key = value` assignments
                    cur = []
                    p_depth = 0
                    b_depth = 0
                    in_s = False
                    for ch in args_str:
                        if ch == '"':
                            in_s = not in_s
                            cur.append(ch)
                        elif not in_s and ch == "(":
                            p_depth += 1
                            cur.append(ch)
                        elif not in_s and ch == ")":
                            p_depth -= 1
                            cur.append(ch)
                        elif not in_s and ch == "{":
                            b_depth += 1
                            cur.append(ch)
                        elif not in_s and ch == "}":
                            b_depth -= 1
                            cur.append(ch)
                        elif not in_s and ch == "," and p_depth == 0 and b_depth == 0:
                            part = "".join(cur).strip()
                            if "=" in part:
                                k, v = part.split("=", 1)
                                k = k.strip().split("(")[0].strip()
                                if re.fullmatch(r"[A-Za-z0-9_.]+", k):
                                    overrides[k] = (
                                        ModelicaASTParser._parse_literal_value(
                                            v.strip()
                                        )
                                    )
                            cur = []
                        else:
                            cur.append(ch)
                    if cur:
                        part = "".join(cur).strip()
                        if "=" in part:
                            k, v = part.split("=", 1)
                            k = k.strip().split("(")[0].strip()
                            if re.fullmatch(r"[A-Za-z0-9_.]+", k):
                                overrides[k] = ModelicaASTParser._parse_literal_value(
                                    v.strip()
                                )
                idx = end_args + 1
            else:
                idx = pos
            clauses.append((base_name, overrides))
        return clauses

    def _collect_members(
        self,
        body: str,
        prefix: str = "",
        visited: Optional[set[str]] = None,
    ) -> tuple[
        Dict[str, SubcomponentInfo],
        Dict[str, ParameterInfo],
        List[InventoryInfo],
        List[FlowRateInfo],
    ]:
        """Recursively collects subcomponents, parameters, inventories, and flows including `extends`."""
        seen = set(visited or ())
        subcomps: Dict[str, SubcomponentInfo] = {}
        params: Dict[str, ParameterInfo] = {}
        invs_by_name: Dict[str, InventoryInfo] = {}
        flows_by_name: Dict[str, FlowRateInfo] = {}

        # 1. Resolve inherited base classes first
        for base_name, overrides in self._extract_extends(body):
            base_key = base_name.split(".")[-1]
            if base_key in seen:
                continue
            base_body = self._lookup_model_body(base_name)
            if base_body is None:
                continue
            b_subs, b_params, b_invs, b_flows = self._collect_members(
                base_body, prefix=prefix, visited=seen | {base_key}
            )
            subcomps.update(b_subs)
            for p_name, p_info in b_params.items():
                params[p_name] = ParameterInfo(**asdict(p_info))
            for inv in b_invs:
                invs_by_name[inv.name] = InventoryInfo(**asdict(inv))
            for fl in b_flows:
                flows_by_name[fl.name] = FlowRateInfo(**asdict(fl))
            # Apply child `extends Base(k = v)` default overrides
            for k, val in overrides.items():
                full_k = f"{prefix}.{k}" if prefix else k
                if full_k in params:
                    params[full_k].default = val

        # 2. Merge own declarations
        own_subs = self._parse_subcomponents(body)
        subcomps.update(own_subs)
        for p in self._parse_parameters(body, prefix=prefix):
            params[p.name] = p
        own_invs, own_flows = self._parse_variables_and_equations(body, prefix=prefix)
        for inv in own_invs:
            invs_by_name[inv.name] = inv
        for fl in own_flows:
            flows_by_name[fl.name] = fl

        return (
            subcomps,
            params,
            list(invs_by_name.values()),
            list(flows_by_name.values()),
        )

    def parse_model(self, target_model_name: str) -> ModelIntrospection:
        """Parses target model hierarchy (e.g. example_model.Cycle or Cycle)."""
        model_body = self._lookup_model_body(target_model_name)
        if model_body is None:
            # If not found in split models, treat entire content as body
            model_body = self.clean_content

        result = ModelIntrospection(
            package_path=self.package_path,
            model_name=target_model_name,
        )

        # 1. Parse experiment annotation in target model or package
        result.experiment = self._parse_experiment(self.raw_content)

        # 2. Collect top-level members (resolving `extends` inheritance chains)
        short_name = target_model_name.split(".")[-1]
        subcomps, top_params, top_invs, top_flows = self._collect_members(
            model_body, prefix="", visited={short_name}
        )
        result.subcomponents = subcomps
        result.parameters.update(top_params)
        inv_map: Dict[str, InventoryInfo] = {inv.name: inv for inv in top_invs}
        flow_map: Dict[str, FlowRateInfo] = {fl.name: fl for fl in top_flows}

        # 3. Parse child component models (including inherited members of each child)
        for comp_name, comp_info in subcomps.items():
            child_body = self._lookup_model_body(comp_info.type)
            if child_body:
                _, child_params, child_invs, child_flows = self._collect_members(
                    child_body,
                    prefix=comp_name,
                    visited={comp_info.type.split(".")[-1]},
                )
                result.parameters.update(child_params)
                for inv in child_invs:
                    inv_map[inv.name] = inv
                for fl in child_flows:
                    flow_map[fl.name] = fl

        result.inventories = list(inv_map.values())
        result.flow_rates = list(flow_map.values())
        return result

    def _parse_experiment(self, code: str) -> ExperimentInfo:
        """Parses experiment(...) annotation."""
        exp = ExperimentInfo()
        # Look for experiment(startTime = 0, stopTime = 86400, ...)
        exp_match = re.search(
            r"experiment\s*\(\s*([^)]+)\)",
            code,
            re.IGNORECASE,
        )
        if exp_match:
            args_str = exp_match.group(1)
            for part in args_str.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    try:
                        if k == "startTime":
                            exp.startTime = float(v)
                        elif k == "stopTime":
                            exp.stopTime = float(v)
                        elif k == "stepSize":
                            exp.stepSize = float(v)
                        elif k == "tolerance":
                            exp.tolerance = float(v)
                        elif k == "solver":
                            exp.solver = v
                    except ValueError:
                        pass
        return exp

    def _parse_parameters(self, body: str, prefix: str = "") -> List[ParameterInfo]:
        """Extracts all parameter declarations from a model body."""
        params: List[ParameterInfo] = []

        # Remove equation and algorithm sections to only search declarations
        decl_part = re.split(r"\b(equation|algorithm)\b", body)[0]

        param_pattern = re.compile(
            r'\b(inner\s+|outer\s+)?parameter\s+([A-Za-z0-9_.]+)\s+([A-Za-z0-9_]+)(\[[^\]]*\])?(?:\s*\(([^)]*)\))?(?:\s*=\s*([^;"]+))?(?:\s*"([^"]*)")?\s*;',
            re.MULTILINE,
        )

        for match in param_pattern.finditer(decl_part):
            modifier = (match.group(1) or "").strip()
            type_name = match.group(2).strip()
            var_name = match.group(3).strip()
            array_dim = match.group(4)
            attr_part = match.group(5) or ""
            val_part = match.group(6)
            comment_part = match.group(7) or ""

            full_name = f"{prefix}.{var_name}" if prefix else var_name

            # Parse value
            parsed_val = self._parse_literal_value(val_part)

            # Parse unit, min, max from attributes like (min=0, max=10, unit="1/h")
            unit = "1"
            min_val = None
            max_val = None
            if attr_part:
                unit_match = re.search(r"unit\s*=\s*\"([^\"]*)\"", attr_part)
                if unit_match:
                    unit = unit_match.group(1)
                min_match = re.search(r"min\s*=\s*([0-9.eE+-]+)", attr_part)
                if min_match:
                    try:
                        min_val = float(min_match.group(1))
                    except ValueError:
                        pass
                max_match = re.search(r"max\s*=\s*([0-9.eE+-]+)", attr_part)
                if max_match:
                    try:
                        max_val = float(max_match.group(1))
                    except ValueError:
                        pass

            params.append(
                ParameterInfo(
                    name=full_name,
                    type=type_name if not array_dim else f"{type_name}{array_dim}",
                    default=parsed_val,
                    unit=unit,
                    comment=comment_part,
                    min=min_val,
                    max=max_val,
                    is_inner=("inner" in modifier),
                    is_outer=("outer" in modifier),
                    component=prefix or None,
                )
            )

        return params

    def _parse_subcomponents(self, body: str) -> Dict[str, SubcomponentInfo]:
        """Extracts component instances (e.g. SDS sds annotation(...))."""
        subcomps: Dict[str, SubcomponentInfo] = {}

        decl_part = re.split(r"\b(equation|algorithm)\b", body)[0]

        # Ignore standard keywords
        keywords = {
            "parameter",
            "constant",
            "Real",
            "Integer",
            "Boolean",
            "String",
            "input",
            "output",
            "import",
            "extends",
            "outer",
            "inner",
        }

        # Pattern: Type instance_name [args]? ["comment"]? annotation(...);
        inst_pattern = re.compile(
            r"^\s*([A-Za-z0-9_.]+)\s+([A-Za-z0-9_]+)(?:\s*\([^;]*\))?(?:\s*\"([^\"]*)\")?(?:\s*annotation\s*\([^;]*\))?\s*;",
            re.MULTILINE,
        )

        for match in inst_pattern.finditer(decl_part):
            comp_type = match.group(1).strip()
            comp_name = match.group(2).strip()
            comment = match.group(3) or ""

            first_tok = comp_type.split()[0]
            if (
                first_tok in keywords
                or first_tok.endswith("Input")
                or first_tok.endswith("Output")
            ):
                continue

            subcomps[comp_name] = SubcomponentInfo(
                name=comp_name,
                type=comp_type.split(".")[-1],
                comment=comment,
            )

        return subcomps

    def _parse_variables_and_equations(
        self, body: str, prefix: str = ""
    ) -> tuple[List[InventoryInfo], List[FlowRateInfo]]:
        """Identifies state variables, inventories, and mass flow rates."""
        inventories: List[InventoryInfo] = []
        flow_rates: List[FlowRateInfo] = []

        # 1. Inspect equation section to detect continuous derivative variables der(var)
        der_vars = set()
        eq_parts = re.split(r"\bequation\b", body)
        eq_part = eq_parts[1] if len(eq_parts) > 1 else ""

        der_matches = re.finditer(
            r"\bder\s*\(\s*([A-Za-z0-9_]+)(?:\[[^\]]+\])?\s*\)", eq_part
        )
        for m in der_matches:
            der_vars.add(m.group(1))

        # 2. Parse variable declarations in declaration section
        decl_part = eq_parts[0]
        var_pattern = re.compile(
            r"^\s*(?:Real|Integer)\s+([A-Za-z0-9_]+)(\[[^\]]*\])?(?:\s*\(([^)]*)\))?(?:\s*\"([^\"]*)\")?\s*;",
            re.MULTILINE,
        )

        for match in var_pattern.finditer(decl_part):
            var_name = match.group(1).strip()
            dim_str = match.group(2)
            attrs = match.group(3) or ""
            comment = match.group(4) or ""

            full_name = f"{prefix}.{var_name}" if prefix else var_name

            # Parse start value and fixed flag (supports both scalar and array literals {...})
            start_val = None
            start_match = re.search(r"start\s*=\s*(\{[^}]*\}|[^,)]+)", attrs)
            if start_match:
                start_val = self._parse_literal_value(start_match.group(1).strip())
            is_fixed = bool(re.search(r"\bfixed\s*=\s*true\b", attrs))

            unit = "1"
            unit_match = re.search(r"unit\s*=\s*\"([^\"]*)\"", attrs)
            if unit_match:
                unit = unit_match.group(1)

            # Heuristics:
            # A. Is it an inventory state? (e.g. name is I, inventory, storage, holdup or appears in der(...))
            is_inv = (
                var_name in der_vars
                or var_name
                in ("I", "inventory", "inv_T", "storage", "holdup", "cumulative_breed")
                or "存量" in comment
                or "储存" in comment
                or "滞留" in comment
            )

            # B. Is it a flow rate / loss rate / breed rate?
            is_flow = (
                var_name.endswith("_rate")
                or var_name.startswith("outflow")
                or var_name.startswith("inflow")
                or "rate" in var_name.lower()
                or "leak" in var_name.lower()
                or "decay" in var_name.lower()
                or "burn" in var_name.lower()
                or "流" in comment
                or "速率" in comment
            )

            if is_inv:
                inv_unit = unit if unit != "1" else "g"
                # If array like I[5], register base array info
                dim_count = None
                if dim_str:
                    clean_dim = dim_str.strip("[]")
                    if clean_dim.isdigit():
                        dim_count = int(clean_dim)

                comment_lower = comment.lower()
                if var_name.startswith(
                    ("cumulative_", "cumul_", "cumIn_", "cumOut_", "cumcheck_")
                ):
                    inv_category = "cumulative_accumulator"
                elif (
                    var_name == "inv_D"
                    or var_name.endswith("_D")
                    or "deuterium" in comment_lower
                    or "氘" in comment
                ):
                    inv_category = "deuterium_inventory"
                elif (
                    var_name == "dust_mass"
                    or "dust mass" in comment_lower
                    or "w dust" in comment_lower
                    or "粉尘质量" in comment
                ):
                    inv_category = "non_tritium_mass"
                elif var_name in (
                    "inv_W_mobile",
                    "inv_W_trapped",
                    "inv_W_total",
                    "inv_HT",
                    "inv_HTO",
                ) or var_name.startswith(("closure_", "defect_")):
                    inv_category = "diagnostic_substate"
                else:
                    inv_category = "tritium_inventory"

                inventories.append(
                    InventoryInfo(
                        name=full_name,
                        start=start_val,
                        unit=inv_unit,
                        comment=comment,
                        component=prefix or None,
                        dimensions=dim_count,
                        is_state=(var_name in der_vars),
                        fixed=is_fixed,
                        category=inv_category,
                    )
                )

            if is_flow and not (is_inv and not var_name.endswith("_rate")):
                flow_unit = unit if unit != "1" else "g/s"
                cat = "transfer"
                if "decay" in var_name.lower():
                    cat = "decay"
                elif "leak" in var_name.lower() or "loss" in var_name.lower():
                    cat = "leak"
                elif "breed" in var_name.lower():
                    cat = "breed"
                elif "burn" in var_name.lower():
                    cat = "burn"

                flow_rates.append(
                    FlowRateInfo(
                        name=full_name,
                        unit=flow_unit,
                        category=cat,
                        comment=comment,
                        component=prefix or None,
                    )
                )

        return inventories, flow_rates

    @staticmethod
    def _parse_literal_value(raw: Optional[str]) -> Any:
        """Parses a Modelica literal expression into a Python primitive."""
        if raw is None:
            return None
        val_str = raw.strip()

        # Handle Modelica array {1, 2, 3}
        if val_str.startswith("{") and val_str.endswith("}"):
            inner = val_str[1:-1].strip()
            if not inner:
                return []
            parts = [p.strip() for p in inner.split(",")]
            return [ModelicaASTParser._parse_literal_value(p) for p in parts]

        # Handle booleans
        if val_str.lower() == "true":
            return True
        if val_str.lower() == "false":
            return False

        # Handle quoted strings
        if (val_str.startswith('"') and val_str.endswith('"')) or (
            val_str.startswith("'") and val_str.endswith("'")
        ):
            return val_str[1:-1]

        # Handle numbers
        try:
            if "." in val_str or "e" in val_str.lower():
                return float(val_str)
            return int(val_str)
        except ValueError:
            return val_str


def collect_package_sources(
    package_path: Union[str, Path],
) -> tuple[Path, List[Path]]:
    """Resolves a single .mo file or directory-structured Modelica package (`package.mo`).

    If `package_path` points to a directory containing `package.mo` or directly to a
    `package.mo` file, recursively collects all sibling/subpackage `.mo` files (respecting
    `package.order` when present) so static introspection and auditing can traverse the
    entire multi-file Modelica package.

    Returns:
        Tuple of (resolved_entry_path, ordered_member_mo_files_excluding_entry).
    """
    path_obj = Path(package_path).resolve()
    if path_obj.is_dir():
        candidate = path_obj / "package.mo"
        if not candidate.exists():
            raise FileNotFoundError(
                f"Directory does not contain package.mo: {path_obj}"
            )
        path_obj = candidate
    elif not path_obj.exists():
        raise FileNotFoundError(f"Modelica file not found at: {path_obj}")

    member_files: List[Path] = []
    if path_obj.name.lower() == "package.mo":
        visited: set[Path] = {path_obj}

        def _walk_pkg_dir(pkg_dir: Path) -> None:
            ordered_entries: List[str] = []
            order_file = pkg_dir / "package.order"
            if order_file.is_file():
                ordered_entries = [
                    line.strip()
                    for line in order_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]

            def _visit_entry(name: str) -> None:
                mo_file = (pkg_dir / f"{name}.mo").resolve()
                sub_dir = (pkg_dir / name).resolve()
                if mo_file.is_file() and mo_file not in visited:
                    visited.add(mo_file)
                    member_files.append(mo_file)
                if sub_dir.is_dir() and (sub_dir / "package.mo").is_file():
                    sub_pkg_mo = (sub_dir / "package.mo").resolve()
                    if sub_pkg_mo not in visited:
                        visited.add(sub_pkg_mo)
                        member_files.append(sub_pkg_mo)
                    _walk_pkg_dir(sub_dir)

            for entry in ordered_entries:
                _visit_entry(entry)

            for child in sorted(pkg_dir.iterdir(), key=lambda p: p.name.lower()):
                resolved = child.resolve()
                if child.is_file() and child.suffix.lower() == ".mo":
                    if resolved not in visited:
                        visited.add(resolved)
                        member_files.append(resolved)
                elif child.is_dir() and (child / "package.mo").is_file():
                    sub_pkg_mo = (child / "package.mo").resolve()
                    if sub_pkg_mo not in visited:
                        visited.add(sub_pkg_mo)
                        member_files.append(sub_pkg_mo)
                    _walk_pkg_dir(child)

        _walk_pkg_dir(path_obj.parent)

    return path_obj, member_files


def introspect_model(
    package_path: Union[str, Path],
    model_name: str,
    prefer_omc: bool = False,
    aux_files: Optional[List[Union[str, Path]]] = None,
) -> ModelIntrospection:
    """Introspects a Modelica model and returns full structured metadata.

    Args:
        package_path: Path to the .mo file, `package.mo`, or package directory.
        model_name: Qualified model name (e.g. 'example_model.Cycle').
        prefer_omc: Whether to attempt live OMC introspection first.
        aux_files: Optional ordered list of prerequisite/auxiliary .mo files
            (e.g. external vendor kernels extended by subcomponents).

    Returns:
        ModelIntrospection instance containing parameters, inventories, and flows.
    """
    path_obj, member_files = collect_package_sources(package_path)

    aux_contents: List[str] = []
    resolved_aux: List[Path] = []
    for aux in aux_files or []:
        aux_path = Path(aux)
        if not aux_path.is_absolute():
            aux_path = (path_obj.parent / aux_path).resolve()
        if not aux_path.exists():
            raise FileNotFoundError(f"Auxiliary Modelica file not found at: {aux_path}")
        resolved_aux.append(aux_path)
        aux_contents.append(aux_path.read_text(encoding="utf-8"))

    for member_file in member_files:
        aux_contents.append(member_file.read_text(encoding="utf-8"))

    # Read content
    content = path_obj.read_text(encoding="utf-8")
    parser = ModelicaASTParser(
        content, package_path=str(path_obj), aux_contents=aux_contents
    )
    introspection = parser.parse_model(model_name)

    # Optional dynamic OMC enhancement if requested
    if prefer_omc:
        try:
            from tricys.core.modelica import (
                get_all_parameters_details,
                get_om_session,
                load_modelica_package,
            )

            omc = get_om_session()
            for aux_p in resolved_aux:
                load_modelica_package(omc, aux_p.as_posix())
            if load_modelica_package(omc, path_obj.as_posix()):
                details = get_all_parameters_details(omc, model_name)
                for item in details:
                    p_name = item.get("name")
                    if p_name and p_name in introspection.parameters:
                        introspection.parameters[p_name].default = item.get(
                            "defaultValue"
                        )
        except Exception as exc:
            logger.debug(f"OMC live introspection fallback used static result: {exc}")

    return introspection
