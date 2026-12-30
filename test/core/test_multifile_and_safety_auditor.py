"""Unit tests for multi-file models, centralized closure review, and safety auditor scaling/exclusions."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from tricys.core.model_auditor import review_model
from tricys.core.schema import TricysV2Config
from tricys.plugins.auditor.offline import (
    audit_dataframe_mass_balance,
    parse_auditor_config,
)
from tricys.utils.config_utils import basic_prepare_config


def test_offline_auditor_rate_unit_hours_and_exclude_patterns():
    """Verifies seconds-axis integration of g/h rates and exclusion of non-tritium/diagnostic substates."""
    # 1 hour = 3600 s; initial T = 100 g, source = 10 g/h, decay = 2 g/h, leak = 3 g/h => final T = 105 g
    df = pd.DataFrame(
        {
            "time": [0.0, 1800.0, 3600.0],
            "sds.inventory": [100.0, 102.5, 105.0],
            "pump.inv_D": [685.0, 680.0, 675.0],
            "carrier.dust_mass": [0.0, 50.0, 100.0],
            "wall.inv_W_mobile": [0.0, 0.2, 0.4],
            "blanket.inflow": [10.0, 10.0, 10.0],
            "sds.decay_rate": [2.0, 2.0, 2.0],
            "wall.decay_rate_diag": [0.5, 0.5, 0.5],
            "exhaust.release_rate": [3.0, 3.0, 3.0],
        }
    )

    cfg = parse_auditor_config(
        {
            "auditor": {
                "enabled": True,
                "time_unit": "s",
                "rate_time_unit": "h",
                "patterns": {
                    "inventory": ["*.inventory", "*inv_*", "*dust_mass*"],
                    "sources": ["blanket.inflow"],
                    "decay": ["*.decay_rate*"],
                    "leak": ["exhaust.release_rate"],
                },
                "exclude_patterns": [
                    "*.inv_D",
                    "*dust_mass*",
                    "*.inv_W_*",
                    "*.decay_rate_diag",
                ],
            }
        }
    )

    res = audit_dataframe_mass_balance(df, cfg)
    assert res["status"] == "success"
    assert res["discovered_inventory_vars"] == ["sds.inventory"]
    assert res["discovered_decay_vars"] == ["sds.decay_rate"]
    assert res["cumulative_sources"] == pytest.approx(10.0, abs=1e-9)
    assert res["cumulative_decay"] == pytest.approx(2.0, abs=1e-9)
    assert res["cumulative_leak"] == pytest.approx(3.0, abs=1e-9)
    assert res["mass_balance_error"] == pytest.approx(0.0, abs=1e-9)


def test_schema_and_config_utils_aux_files_and_override_sha256(tmp_path: Path):
    """Tests model.aux_files, model.override_file, and override_sha256 verification."""
    mo_file = tmp_path / "Model.mo"
    aux_file = tmp_path / "Aux.mo"
    ovr_file = tmp_path / "override.txt"
    mo_file.write_text("package P end P;", encoding="utf-8")
    aux_file.write_text("package A end A;", encoding="utf-8")
    ovr_file.write_text("i_iss.T=6.0\n", encoding="utf-8")
    good_sha = hashlib.sha256(ovr_file.read_bytes()).hexdigest()

    cfg_dict = {
        "version": "2.0",
        "model": {
            "fileName": "Model.mo",
            "modelName": "P.Cycle",
            "aux_files": ["Aux.mo"],
            "override_file": "override.txt",
            "override_sha256": good_sha,
        },
        "scenario": {"stopTime": 1.0, "stepSize": 0.1, "time_base": "second"},
        "task": {"type": "simulate"},
    }
    validated = TricysV2Config.model_validate(cfg_dict)
    assert validated.model.aux_files == ["Aux.mo"]
    assert validated.model.override_sha256 == good_sha

    runtime_cfg, _ = basic_prepare_config(cfg_dict, base_dir=str(tmp_path))
    assert runtime_cfg["paths"]["aux_files"] == [str(aux_file.resolve())]
    assert runtime_cfg["simulation"]["override_file"] == str(ovr_file.resolve())

    # Mismatched SHA must raise ValueError immediately
    bad_cfg = dict(cfg_dict)
    bad_cfg["model"] = dict(cfg_dict["model"], override_sha256="0" * 64)
    with pytest.raises(ValueError, match="override_sha256 mismatch"):
        basic_prepare_config(bad_cfg, base_dir=str(tmp_path))


def test_auditor_recognizes_centralized_benchmark_closure_and_named_storage(
    tmp_path: Path,
):
    """Verifies DEMO/CFEDR/ARC-style centralized top-level closure and comp11_Storage recognition."""
    bench_mo = tmp_path / "BenchmarkPlant.mo"
    bench_mo.write_text(
        """package BenchmarkPlant
  model Storage
    outer parameter Real time_scale;
    parameter Real lambda_decay = 6.42e-6;
    Real inventory(unit="g", start=1000.0, fixed=true);
  equation
    der(inventory) = (-lambda_decay * inventory) / time_scale;
  end Storage;

  model Cycle
    inner parameter Real time_scale = 3600.0;
    Storage comp11_Storage;
    Real cumulative_decay(unit="g", start=0.0, fixed=true);
    Real plant_mass_residual(unit="g");
  equation
    der(cumulative_decay) = (comp11_Storage.lambda_decay * comp11_Storage.inventory) / time_scale;
    plant_mass_residual = abs(comp11_Storage.inventory - (1000.0 - cumulative_decay));
  end Cycle;
end BenchmarkPlant;
""",
        encoding="utf-8",
    )

    rep = review_model(bench_mo, "BenchmarkPlant.Cycle", profile="standard")
    assert rep.status == "PASS"
    assert len(rep.findings) == 0


def test_auditor_recognizes_native_si_seconds_model(tmp_path: Path):
    """Native SI-seconds models (unit='s'/'g/s', lambda ~ 1.78e-9 s^-1) must not trigger TIME_SCALE_MISSING."""
    native_si = tmp_path / "NativeSI.mo"
    native_si.write_text(
        """package NativeSI
  model Storage
    parameter Real tau(unit="s") = 7200.0;
    parameter Real lambda_T(unit="1/s") = 1.78e-9;
    Real inventory(unit="g", start=1000.0, fixed=true);
    Real outflow(unit="g/s");
    Real decay_rate(unit="g/s");
  equation
    outflow = inventory / tau;
    decay_rate = lambda_T * inventory;
    der(inventory) = -outflow - decay_rate;
  end Storage;

  model Cycle
    Storage sds;
  end Cycle;
end NativeSI;
""",
        encoding="utf-8",
    )
    rep = review_model(native_si, "NativeSI.Cycle")
    assert rep.status == "PASS"
    assert rep.summary["critical"] == 0
    assert rep.summary["warning"] == 0
    assert any(f.code == "TIME_SCALE_NATIVE_SI" for f in rep.findings)

    # Hour-based units without time_scale must still fail
    mixed_hr = tmp_path / "UnscaledHour.mo"
    mixed_hr.write_text(
        """package UnscaledHour
  model Storage
    parameter Real tau(unit="h") = 2.0;
    parameter Real lambda_T(unit="1/h") = 6.42e-6;
    Real inventory(unit="g", start=1000.0, fixed=true);
    Real decay_rate(unit="g/h");
  equation
    decay_rate = lambda_T * inventory;
    der(inventory) = -inventory / tau - decay_rate;
  end Storage;

  model Cycle
    Storage sds;
  end Cycle;
end UnscaledHour;
""",
        encoding="utf-8",
    )
    rep_bad = review_model(mixed_hr, "UnscaledHour.Cycle")
    assert rep_bad.status == "FAIL"
    assert any(f.code == "TIME_SCALE_MISSING" for f in rep_bad.findings)


def test_introspect_and_review_directory_package_mo(tmp_path: Path):
    """Supports directory-structured Modelica packages (package.mo + package.order + within)."""
    from tricys.core.introspect import introspect_model

    pkg_dir = tmp_path / "DirPkg"
    comp_dir = pkg_dir / "Components"
    comp_dir.mkdir(parents=True)

    (pkg_dir / "package.mo").write_text(
        "package DirPkg\nend DirPkg;\n", encoding="utf-8"
    )
    (pkg_dir / "package.order").write_text("Components\nCycle\n", encoding="utf-8")
    (comp_dir / "package.mo").write_text(
        "within DirPkg;\npackage Components\nend Components;\n", encoding="utf-8"
    )
    (comp_dir / "SDS.mo").write_text(
        """within DirPkg.Components;
model SDS
  outer parameter Real time_scale;
  parameter Real tau = 2.0;
  Real inventory(unit="g", start=500.0, fixed=true);
  Real decay_rate(unit="g/h");
equation
  decay_rate = 6.42e-6 * inventory;
  der(inventory) = (-decay_rate) / time_scale;
end SDS;
""",
        encoding="utf-8",
    )
    (pkg_dir / "Cycle.mo").write_text(
        """within DirPkg;
model Cycle
  inner parameter Real time_scale = 3600.0;
  DirPkg.Components.SDS sds;
end Cycle;
""",
        encoding="utf-8",
    )

    # Works both with directory path and explicit package.mo path
    info_dir = introspect_model(pkg_dir, "DirPkg.Cycle")
    info_mo = introspect_model(pkg_dir / "package.mo", "DirPkg.Cycle")
    assert "sds.tau" in info_dir.parameters
    assert "sds.tau" in info_mo.parameters
    assert any(inv.name == "sds.inventory" for inv in info_dir.inventories)

    rep = review_model(pkg_dir / "package.mo", "DirPkg.Cycle")
    assert rep.status == "PASS"
    assert rep.summary["critical"] == 0
    assert rep.summary["warning"] == 0


def test_auditor_omc_check_mocked_pass_and_fail(tmp_path: Path, monkeypatch):
    """Verifies --omc-check parses balanced success vs structurally unbalanced failure."""
    mo = tmp_path / "Simple.mo"
    mo.write_text(
        """package Simple
  model Storage
    outer parameter Real time_scale;
    Real inventory(unit="g", start=100.0, fixed=true);
    Real decay_rate(unit="g/h");
  equation
    decay_rate = 6.42e-6 * inventory;
    der(inventory) = (-decay_rate) / time_scale;
  end Storage;

  model Cycle
    inner parameter Real time_scale = 3600.0;
    Storage sds;
  end Cycle;
end Simple;
""",
        encoding="utf-8",
    )

    class _FakeOMC:
        def __init__(self, check_reply: str, err_reply: str = ""):
            self._check_reply = check_reply
            self._err_reply = err_reply

        def sendExpression(self, expr: str):
            if expr.startswith("loadFile"):
                return True
            if expr.startswith("checkModel"):
                return self._check_reply
            if expr == "getErrorString()":
                return self._err_reply
            return True

    import tricys.core.modelica as modelica_mod

    monkeypatch.setattr(
        modelica_mod,
        "get_om_session",
        lambda: _FakeOMC(
            "Check of Simple.Cycle completed successfully.\n"
            "Class Simple.Cycle has 2 equation(s) and 2 variable(s)."
        ),
    )
    rep_ok = review_model(mo, "Simple.Cycle", omc_check=True)
    assert rep_ok.status == "PASS"
    assert any(f.code == "OMC_CHECK_PASSED" for f in rep_ok.findings)

    monkeypatch.setattr(
        modelica_mod,
        "get_om_session",
        lambda: _FakeOMC(
            "Check of Simple.Cycle completed successfully.\n"
            "Class Simple.Cycle has 2 equation(s) and 3 variable(s)."
        ),
    )
    rep_unbalanced = review_model(mo, "Simple.Cycle", omc_check=True)
    assert rep_unbalanced.status == "FAIL"
    assert any(f.code == "OMC_CHECK_FAILED" for f in rep_unbalanced.findings)


def test_safety_auditor_plugin_enforces_warn_and_kill_thresholds(tmp_path: Path):
    """SafetyAuditorPlugin must emit warn status and raise MassBalanceViolationError on kill."""
    import json

    from tricys.core.diagnostics import DiagnosticsClassifier
    from tricys.plugins.safety_plugin import (
        MassBalanceViolationError,
        SafetyAuditorPlugin,
    )
    from tricys.workflow.context import PipelineContext

    # 10 g unexplained discrepancy
    csv_path = tmp_path / "sim.csv"
    pd.DataFrame(
        {
            "time": [0.0, 3600.0],
            "sds.inventory": [100.0, 110.0],
            "blanket.inflow": [0.0, 0.0],
        }
    ).to_csv(csv_path, index=False)

    base_auditor = {
        "enabled": True,
        "time_unit": "s",
        "rate_time_unit": "s",
        "patterns": {"inventory": ["*.inventory"], "sources": ["blanket.inflow"]},
    }

    # Case 1: exceeds warn (1.0) but below kill (50.0) -> succeeds with threshold_status == "warn"
    res_dir_warn = tmp_path / "out_warn"
    ctx_warn = PipelineContext(
        config={
            "task": {
                "auditor": {
                    **base_auditor,
                    "warn_threshold_g": 1.0,
                    "kill_threshold_g": 50.0,
                }
            }
        },
        results_dir=str(res_dir_warn),
        results_store_path=str(csv_path),
    )
    SafetyAuditorPlugin().run(ctx_warn)
    rep_warn = json.loads(
        (res_dir_warn / "auditor_report.json").read_text(encoding="utf-8")
    )
    assert rep_warn["threshold_status"] == "warn"

    # Case 2: exceeds kill (5.0) -> persists report with "kill" and raises MassBalanceViolationError
    res_dir_kill = tmp_path / "out_kill"
    ctx_kill = PipelineContext(
        config={
            "task": {
                "auditor": {
                    **base_auditor,
                    "warn_threshold_g": 1.0,
                    "kill_threshold_g": 5.0,
                }
            }
        },
        results_dir=str(res_dir_kill),
        results_store_path=str(csv_path),
    )
    with pytest.raises(MassBalanceViolationError) as exc_info:
        SafetyAuditorPlugin().run(ctx_kill)

    rep_kill = json.loads(
        (res_dir_kill / "auditor_report.json").read_text(encoding="utf-8")
    )
    assert rep_kill["threshold_status"] == "kill"
    diag = DiagnosticsClassifier.classify(exc_info.value)
    assert diag.error_code == "ERR_MASS_BALANCE_VIOLATION"


def test_all_agent_skill_templates_match_declared_schema_fields():
    """Every key in skills/tricys-agent/templates/*.yaml must exist on explicit Schema 2.0 fields."""
    import re
    from typing import get_args, get_origin

    import yaml
    from pydantic import BaseModel

    from tricys.core.schema import (
        CosimTaskConfig,
        OptimizeTaskConfig,
        SensitivityTaskConfig,
        SimulateTaskConfig,
        SweepTaskConfig,
        TricysV2Config,
    )

    task_models = {
        "simulate": SimulateTaskConfig,
        "sweep": SweepTaskConfig,
        "sensitivity": SensitivityTaskConfig,
        "optimize": OptimizeTaskConfig,
        "cosim": CosimTaskConfig,
    }

    def unwrap(ann):
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return ann
        origin = get_origin(ann)
        args = get_args(ann)
        if origin is list and args:
            return ("list", unwrap(args[0]))
        if origin is dict and len(args) == 2:
            return ("dict", unwrap(args[1]))
        sub = [a for a in args if isinstance(a, type) and issubclass(a, BaseModel)]
        return sub[0] if len(sub) == 1 else None

    def check_strict(obj, model_cls, path):
        errs = []
        if not isinstance(obj, dict) or not (
            isinstance(model_cls, type) and issubclass(model_cls, BaseModel)
        ):
            return errs
        alias_map = {}
        for k, f in model_cls.model_fields.items():
            alias_map[k] = f
            if f.alias:
                alias_map[f.alias] = f
        for k, v in obj.items():
            if k not in alias_map:
                errs.append(f"{path}.{k} not declared on {model_cls.__name__}")
                continue
            if k == "task" and isinstance(v, dict) and v.get("type") in task_models:
                errs.extend(check_strict(v, task_models[v["type"]], f"{path}.task"))
                continue
            target = unwrap(alias_map[k].annotation)
            if (
                isinstance(target, type)
                and issubclass(target, BaseModel)
                and isinstance(v, dict)
            ):
                errs.extend(check_strict(v, target, f"{path}.{k}"))
            elif (
                isinstance(target, tuple)
                and target[0] == "list"
                and isinstance(v, list)
            ):
                if isinstance(target[1], type) and issubclass(target[1], BaseModel):
                    for idx, item in enumerate(v):
                        if isinstance(item, dict):
                            errs.extend(
                                check_strict(item, target[1], f"{path}.{k}[{idx}]")
                            )
            elif (
                isinstance(target, tuple)
                and target[0] == "dict"
                and isinstance(v, dict)
            ):
                if isinstance(target[1], type) and issubclass(target[1], BaseModel):
                    for dk, dv in v.items():
                        if isinstance(dv, dict):
                            errs.extend(check_strict(dv, target[1], f"{path}.{k}.{dk}"))
        return errs

    templates = sorted(Path("skills/tricys-agent/templates").glob("*.yaml"))
    assert len(templates) == 13
    all_errors = []
    for tf in templates:
        lines = []
        for line in tf.read_text(encoding="utf-8").splitlines():
            line = re.sub(r"(?<=:\s)\$\{([A-Za-z0-9_]+)\}", r'"PH_\1"', line)
            line = re.sub(r"(?<=-\s)\$\{([A-Za-z0-9_]+)\}", r'"PH_\1"', line)
            line = re.sub(r"^(\s*)\$\{([A-Za-z0-9_]+)\}:", r'\1"PH_\2":', line)
            lines.append(line)
        data = yaml.safe_load("\n".join(lines))
        all_errors.extend(check_strict(data, TricysV2Config, tf.name))
        if (data.get("task") or {}).get("type") == "cosim":
            vis = data.get("visualizer") or {}
            if vis.get("report"):
                all_errors.append(
                    f"{tf.name}: cosim template must not enable visualizer.report (skipped at runtime)"
                )

    assert not all_errors, "Template schema drift detected:\n" + "\n".join(all_errors)
